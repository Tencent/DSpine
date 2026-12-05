"""CPU tests for worker and graph-runner integration with DFlashWorkerV2.
Stand-ins verify proposal routing and sampled execution after graph replay."""

import math
import types
from unittest import mock

import pytest
import torch
from ref_utils import sampling_info
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)

from sglang_dspine.models.dspine import DSpineCodeBridge
from sglang_dspine.runtime.graph_runner import DSpineDraftCudaGraphRunner
from sglang_dspine.runtime.worker import DSpineDraftSampler, DSpineWorkerV2


def test_real_verify_caps_constructor_reads_resolved_tp_backend_metadata():
    from sglang_dspine.verification import caps, policy

    worker = types.SimpleNamespace(
        block_size=16,
        device="cpu",
        _dspine_tp=types.SimpleNamespace(group=types.SimpleNamespace(world_size=2)),
        draft_model_runner=types.SimpleNamespace(draft_attention_backend="triton"),
    )
    stop = RuntimeError("stop before GPU initialization")
    with (
        mock.patch(
            "sglang.srt.runtime_context.get_exec",
            return_value=types.SimpleNamespace(
                kernel=types.SimpleNamespace(attention_backend="fa3")
            ),
        ),
        mock.patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=types.SimpleNamespace(pp_size=1, attn_dp_enabled=False),
        ),
        mock.patch(
            "sglang.srt.runtime_context.get_spec",
            return_value=types.SimpleNamespace(
                speculative_dspark_sps_table_path="profile.json"
            ),
        ),
        mock.patch.object(policy, "hardware_identity", return_value={"gpu": "test"}),
        mock.patch.object(
            policy.SpsPolicy, "load_with_modes", side_effect=stop
        ) as load,
        pytest.raises(RuntimeError, match="stop before GPU initialization") as raised,
    ):
        caps.VerifyCaps(worker)
    assert raised.value is stop
    assert load.call_args.kwargs["execution"] == {
        "tp_size": 2,
        "draft_tp_size": 2,
        "attention_backend": "fa3",
        "draft_attention_backend": "triton",
    }


def _graph_runner(sampler):
    runner = object.__new__(DSpineDraftCudaGraphRunner)
    runner.model_runner = types.SimpleNamespace(
        model=types.SimpleNamespace(dspine_sampler=sampler)
    )
    return runner


def test_execute_replays_then_hands_the_batch_to_the_sampler():
    events = []
    output, batch = object(), types.SimpleNamespace(batch_size=2)

    def base_execute(self, forward_batch, pp_proxy_tensors=None):
        events.append(("replay", forward_batch, pp_proxy_tensors))
        return output

    sampler = types.SimpleNamespace(
        after_graph_replay=lambda forward_batch: events.append(
            ("sample", forward_batch)
        )
    )
    with mock.patch.object(DecodeCudaGraphRunner, "execute", base_execute):
        assert _graph_runner(sampler).execute(batch, pp_proxy_tensors="pp") is output
        assert events == [("replay", batch, "pp"), ("sample", batch)]
        with pytest.raises(RuntimeError):
            _graph_runner(None).execute(batch)


def _cpu_sampler(T=4, H=512, C=64, R=128, L=2, V=300, k=8, max_bs=4):
    cfg = types.SimpleNamespace(
        hidden_size=H,
        num_hidden_layers=L,
        block_size=T,
        vocab_size=V,
        dflash_config={
            "selected_prefix_terminal": False,
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_feature_writes": True,
            "draft_block_causal": True,
            "selected_prefix_feature_layers": list(range(1, L + 1)),
            "selected_prefix_code_bridge": {"code_size": C, "rank": R, "eps": 1e-6},
        },
    )
    bridge = DSpineCodeBridge(cfg).to(torch.bfloat16)
    g = torch.Generator().manual_seed(0)
    for name, t in list(bridge.named_parameters()) + list(bridge.named_buffers()):
        if name == "packed_weight":
            continue
        if name.endswith("_version"):
            value = torch.ones((), dtype=torch.int64)
        elif name == "out.weight":
            value = torch.zeros(t.shape)
        else:
            value = torch.randn(t.shape, generator=g) / math.sqrt(t.shape[-1])
        bridge.load_weight(name, value.to(t.dtype))
    bridge.prepare()
    draft_model = types.SimpleNamespace(
        selected_prefix_bridge=bridge,
        head_topk=k,
        layers=[None] * L,
        norm=types.SimpleNamespace(
            weight=torch.ones(H, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        last_write_stash=None,
    )
    lm = (torch.randn(V, H, generator=g) / math.sqrt(H)).to(torch.bfloat16)
    return DSpineDraftSampler(
        draft_model=draft_model,
        lm_head_weight=lm,
        block_size=T,
        max_bs=max_bs,
        device="cpu",
    )


def test_sampled_step_runs_after_a_replay_only_in_a_round_with_a_sampled_request():
    sampler = _cpu_sampler()
    drawn = []

    def fake_sample(bs):  # the real step is covered by the CUDA tests
        drawn.append(bs)
        sampler._round_sampled = True

    sampler.sample = fake_sample
    replay = types.SimpleNamespace(batch_size=3)
    # all-greedy round: the replay's greedy chain is the proposal
    sampler.stage_sampling_params(bs=3, sampling_info=None)
    sampler.after_graph_replay(replay)
    assert drawn == [] and not sampler.round_sampled
    # a round with a sampled request samples after every replay of it
    info = sampling_info(3, temperature=0.5, top_k=20, top_p=0.9, min_p=0.05)
    info.top_ks[1] = 1  # a greedy request in the same batch
    sampler.stage_sampling_params(bs=3, sampling_info=info)
    assert not sampler.round_sampled
    sampler.after_graph_replay(replay)
    assert drawn == [3] and sampler.round_sampled
    sampler.after_graph_replay(replay)
    assert drawn == [3, 3]
    # staged per request: 1 / 0.5 = 2; top_k 20 caps at K = 8; top_k 1 marks the greedy row
    assert sampler.inv_temp[:3].tolist() == [2.0, 2.0, 2.0]
    assert sampler.top_k[:3].tolist() == [8, 1, 8]
    assert sampler.greedy[:3].tolist() == [0, 1, 0]
    # a replay of another batch than the staged one is refused
    with pytest.raises(RuntimeError):
        sampler.after_graph_replay(types.SimpleNamespace(batch_size=2))
    # the next round starts unsampled
    sampler.stage_sampling_params(bs=3, sampling_info=info)
    assert not sampler.round_sampled


class _RecordingSampler:
    """Stand-in for DSpineDraftSampler that records what the worker asks of it."""

    def __init__(self, bs, gamma, k):
        self.calls = []
        self.out = torch.arange(bs * gamma, dtype=torch.int64)
        self.candidate_out = torch.zeros((bs, gamma, k), dtype=torch.int64)
        self.q_out = torch.zeros((bs, gamma, k))
        self.round_sampled = False

    def stage_sampling_params(self, *, bs, sampling_info):
        self.calls.append(("stage", bs, sampling_info))

    def __call__(self, hidden_states, input_ids):
        self.calls.append(("tail", tuple(hidden_states.shape), input_ids.clone()))

    def sample(self, bs):
        self.calls.append(("sample", bs))
        self.round_sampled = True


def _worker(sampler, block_size):
    worker = object.__new__(DSpineWorkerV2)
    worker._dspine_sampler = sampler
    worker._dspine_tp = mock.Mock()
    worker.block_size = block_size
    worker._selector_sample = None
    worker.target_distribution = None
    worker._target_tp_rank = 0
    worker.dspine_round_counts = {"staged": 0, "sampled": 0, "eager": 0}
    return worker


def test_eager_path_stages_runs_the_tail_and_samples_only_a_sampled_round():
    bs, T, H, k = 2, 4, 8, 8
    sampler = _RecordingSampler(bs, T - 1, k)
    worker = _worker(sampler, T)
    draft = types.SimpleNamespace(hidden_states=torch.zeros(bs * T, H))
    anchors = torch.tensor([7, 9])

    proposal = worker._propose_selector_block(
        draft_logits_output=draft,
        bs=bs,
        lm_head=None,
        anchor_token_ids=anchors,
        sampling_info=None,
    )
    assert [c[0] for c in sampler.calls] == ["stage", "tail"]
    block_ids = sampler.calls[1][2].view(bs, T)
    assert block_ids[:, 0].tolist() == [7, 9]  # the tail reads only the anchors
    assert worker._selector_sample is None
    assert torch.equal(proposal, sampler.out.view(bs, T - 1))

    sampler.calls.clear()
    info = sampling_info(bs, temperature=1.0)
    proposal = worker._propose_selector_block(
        draft_logits_output=draft,
        bs=bs,
        lm_head=None,
        anchor_token_ids=anchors,
        sampling_info=info,
    )
    assert [c[0] for c in sampler.calls] == ["stage", "tail", "sample"]
    assert sampler.calls[0][1:] == (bs, info) and sampler.calls[2][1] == bs
    candidate_ids, q_rows = worker._selector_sample
    assert candidate_ids.data_ptr() == sampler.candidate_out.data_ptr()
    assert q_rows.data_ptr() == sampler.q_out.data_ptr()
    assert torch.equal(proposal, sampler.out.view(bs, T - 1))


def test_request_seeds_and_positions_are_staged_before_the_draft():
    from sglang_dspine.sampling.random import RequestRNG

    sampler = _RecordingSampler(2, 3, 8)
    sampler.random = RequestRNG()
    worker = _worker(sampler, 4)
    info = types.SimpleNamespace(
        is_all_greedy=False, sampling_seed=torch.tensor([7, 19])
    )
    positions = torch.tensor([31, 211], dtype=torch.int32)
    batch = types.SimpleNamespace(
        sampling_info=info,
        seq_lens=positions,
        forward_mode=types.SimpleNamespace(
            is_extend=lambda: False, is_idle=lambda: False
        ),
        is_extend_in_batch=False,
    )
    worker._validate_phase1_sampling_support(batch)
    assert sampler.random.seeds is info.sampling_seed
    positions.add_(1)
    assert sampler.random.positions.tolist() == [31, 211]
    assert sampler.calls == [("stage", 2, info)]


def test_sampled_verify_refuses_a_round_whose_sampled_chain_did_not_run():
    worker = _worker(types.SimpleNamespace(round_sampled=False), 4)
    with pytest.raises(RuntimeError, match="sampled draft chain"):
        worker._selector_sampling_accept(
            candidates=torch.zeros((1, 4), dtype=torch.int64),
            next_token_logits=torch.zeros((4, 16)),
            candidate_ids=torch.zeros((1, 3, 8), dtype=torch.int64),
            q_rows=torch.full((1, 3, 8), 1 / 8),
            sampling_info=sampling_info(1, temperature=1.0),
            draft_input=None,
        )


@pytest.mark.parametrize("fail", [False, True])
def test_sampling_memory_witness_stages_synthetic_q_and_restores_live_state(fail):
    bs, width, k = 9, 16, 2
    sampler = types.SimpleNamespace(k=k, _round_bs=3, _round_sampled=False,
        candidate_out=torch.full((bs, width - 1, k), 7, dtype=torch.int64),
        q_out=torch.full((bs, width - 1, k), .25))
    saved_ids, saved_q = sampler.candidate_out.clone(), sampler.q_out.clone()
    def verify(**kwargs):
        assert sampler._round_bs == bs and sampler._round_sampled
        assert torch.equal(sampler.candidate_out, kwargs["candidate_ids"])
        assert torch.equal(sampler.q_out, kwargs["q_rows"])
        assert torch.equal(sampler.q_out[..., 0], torch.ones(bs, width - 1))
        if fail: raise RuntimeError("synthetic verifier failure")
    worker = types.SimpleNamespace(
        _dspine_sampler=sampler, _dspine_verify=verify, target_distribution=None
    )
    with mock.patch("torch.cuda.synchronize"), mock.patch("torch.cuda.reset_peak_memory_stats"), \
         mock.patch("torch.cuda.memory_stats", return_value={"allocated_bytes.all.current":0, "allocated_bytes.all.peak":0}):
        if fail:
            with pytest.raises(RuntimeError, match="synthetic verifier failure"):
                DSpineWorkerV2._measure_sampling_peak(worker, candidates=torch.zeros(bs, width), target_logits=torch.zeros(bs * width, 3), sampling_info=None)
        else:
            assert DSpineWorkerV2._measure_sampling_peak(worker, candidates=torch.zeros(bs, width), target_logits=torch.zeros(bs * width, 3), sampling_info=None)==0
    assert sampler._round_bs == 3 and not sampler._round_sampled
    assert torch.equal(sampler.candidate_out, saved_ids) and torch.equal(sampler.q_out, saved_q)


@pytest.mark.parametrize("with_caps", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_forward_batch_generation_clears_premature_shared_read_done_event(
    with_caps, fail
):
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    events = []
    runner = types.SimpleNamespace(shared_read_done_event=None)
    worker = _worker(types.SimpleNamespace(optimized=False), 8)
    worker._target_worker = types.SimpleNamespace(model_runner=runner)
    worker._dspine_tp = None
    assert worker.last_shared_read_runner is runner
    if with_caps:
        worker.verify_caps = types.SimpleNamespace(
            begin=lambda batch: events.append(("begin", batch)),
            finish=lambda: events.append(("finish", runner.shared_read_done_event)),
        )
    sentinel_event = object()
    sentinel_result = object()
    batch = types.SimpleNamespace(
        sampling_info=None,
        forward_mode=types.SimpleNamespace(is_decode=lambda: True),
    )

    def fake_super_forward(self, *args, **kwargs):
        # Target verify graph replay publishes in_graph_metadata_prep_done before
        # post-verify ReplaySSM commit and draft KV append run on forward_stream.
        runner.shared_read_done_event = sentinel_event
        if fail:
            raise RuntimeError("boom")
        return sentinel_result

    with mock.patch.object(
        DFlashWorkerV2, "forward_batch_generation", fake_super_forward
    ):
        if fail:
            with pytest.raises(RuntimeError, match="boom"):
                worker.forward_batch_generation(batch)
        else:
            assert worker.forward_batch_generation(batch) is sentinel_result

    assert runner.shared_read_done_event is None
    if with_caps:
        assert [tag for tag, _ in events] == ["begin", "finish"]
