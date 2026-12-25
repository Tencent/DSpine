"""Exercise the Qwen4 worker's proposal and commit broadcasts on real GPUs."""

import json
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_WIDTHS = (2, 4, 8)
_TIMEOUT = timedelta(minutes=3)


class _Group:
    """SGLang's broadcast source is a rank within the TP group."""

    def __init__(self, group):
        self.group = group
        self.calls = 0

    @property
    def rank_in_group(self):
        return dist.get_rank(self.group)

    @property
    def world_size(self):
        return dist.get_world_size(self.group)

    def all_gather_into_tensor(self, output, part):
        dist.all_gather_into_tensor(output, part, group=self.group)

    def broadcast(self, tensor, src):
        self.calls += 1
        leader = dist.get_global_rank(self.group, src)
        dist.broadcast(tensor, src=leader, group=self.group)


def _exercise(group):
    from sglang_dspine.qwen4.worker import _sync_accept_bonus, _sync_decision

    rank = dist.get_rank(group)
    tp = _Group(group)
    failures = []
    for bs in (1, 8, 32):
        rows = torch.arange(bs, device="cuda")
        # Exercise prefill, seven draft IDs, and eight greedy target IDs.
        for width in (1, 7, 8):
            expected = torch.arange(bs * width, device="cuda").view(bs, width)
            if width == 1:
                expected = expected.flatten()
            tokens = expected + rank
            _sync_decision(tp, tokens)
            if not torch.equal(tokens, expected):
                failures.append(f"bs={bs} width={width} token mismatch")

        held = []
        accepted = torch.empty_like(rows, dtype=torch.int32)
        bonus = torch.empty_like(rows)
        for step in (0, 1):
            lengths = (rows + step).remainder(8).int()
            ids = 248319 - rows - 100 * step
            # Every non-leader proposes a different but legal answer. Reuse
            # the inputs to simulate the next iteration of a captured sampler.
            accepted.copy_((lengths + rank).remainder(8))
            bonus.copy_(ids - rank)
            before = tp.calls
            got_lengths, got_ids = _sync_accept_bonus(tp, accepted, bonus)
            if tp.calls != before + 1:
                failures.append(f"bs={bs} step={step} expected one joint broadcast")
            if got_lengths.dtype != lengths.dtype or not torch.equal(
                got_lengths, lengths
            ):
                failures.append(f"bs={bs} step={step} acceptance mismatch")
            held.append((got_ids, ids))

        # The scheduler can retain both bonus tensors beyond sampler reuse.
        bonus.fill_(-1)
        for step, (got, expected) in enumerate(held):
            if got.dtype != expected.dtype or not torch.equal(got, expected):
                failures.append(f"bs={bs} step={step} bonus mismatch or alias")
        if not _check_sharded_candidates(tp, bs):
            failures.append(f"bs={bs} sharded shortlist mismatch")
    return failures


def _check_sharded_candidates(tp, bs):
    from sglang_dspine.qwen4.parallel_tail import sync_projection_inputs
    from sglang_dspine.qwen4.proposal_topk import _run, shard_range, sharded_topk

    # Local rows deliberately disagree. The graph must broadcast the leader's
    # original bits before any rank projects a vocabulary slice.
    hidden = torch.full(
        (bs, 7, 2048), 1.0 + tp.rank_in_group, device="cuda", dtype=torch.bfloat16
    )
    scales = torch.full((bs * 7,), 2.0 + tp.rank_in_group, device="cuda")
    xq = hidden.reshape(-1, 2048).to(torch.uint8).view(torch.float8_e4m3fn)
    rows = sync_projection_inputs(tp, hidden, hidden, xq, scales, scales.view(bs, 7))
    sync_ok = all(
        torch.all(t == 1) for t in (rows[0], rows[1], rows[2].view(torch.uint8))
    )
    sync_ok = sync_ok and torch.all(rows[3] == 2) and torch.all(rows[4] == 2)

    first, count = shard_range(tp.rank_in_group, tp.world_size)
    g = torch.Generator(device="cuda").manual_seed(714 + bs)
    full = torch.randn(
        (bs * 7, 248832), generator=g, device="cuda", dtype=torch.bfloat16
    )
    # Stress tied scores and invalid padding. All ranks start from identical inputs.
    full[::2].round_()
    word = torch.arange(full.size(1), device="cuda")
    logical = ((word % 1024 // 4) * 243 + word // 1024) * 4 + word % 4
    full[:, logical >= 248320] = torch.inf
    shard = full[:, first * 1024 : (first + count) * 1024].contiguous()
    values = torch.empty(bs * 7, 1944, device="cuda")
    ids = torch.empty_like(values, dtype=torch.int32)
    expected = _run(full, 1024, values, ids, 7, 1, packed=True)
    actual = sharded_topk(shard, 1024, tp)
    return bool(sync_ok) and torch.equal(expected, actual)


def _worker(rank, directory, widths):
    world = max(widths)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=(directory / "rendezvous").as_uri(),
        rank=rank,
        world_size=world,
        timeout=_TIMEOUT,
    )
    try:
        for width in widths:
            # A smaller TP group's leader deliberately has a nonzero global rank.
            ranks = list(range(world - width, world))
            group = dist.new_group(ranks, timeout=_TIMEOUT)
            if rank in ranks:
                try:
                    failures = _exercise(group)
                    path = directory / f"{width}-{rank}.json"
                    path.write_text(json.dumps(failures))
                finally:
                    dist.destroy_process_group(group)
            dist.barrier(device_ids=[rank])
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def tp_results(tmp_path_factory):
    if not torch.version.cuda or not (dist.is_available() and dist.is_nccl_available()):
        pytest.skip("CUDA and NCCL required")
    widths = tuple(w for w in _WIDTHS if torch.cuda.device_count() >= w)
    if not widths:
        pytest.skip("At least two CUDA devices required")
    directory = tmp_path_factory.mktemp("qwen4_decisions")
    # Import SGLang once per worker for the whole TP matrix.
    mp.spawn(_worker, args=(directory, widths), nprocs=max(widths), join=True)
    return directory, max(widths)


@pytest.mark.parametrize("width", _WIDTHS, ids=lambda w: f"tp{w}")
def test_qwen4_tp_decisions(tp_results, width):
    directory, world = tp_results
    if width > world:
        pytest.skip(f"{width} CUDA devices required")
    for rank in range(world - width, world):
        failures = json.loads((directory / f"{width}-{rank}.json").read_text())
        assert not failures, f"TP{width} global rank {rank}: {failures}"
