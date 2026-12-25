"""Check Qwen4 rejection graph replay against the eager sampler."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def sampler(monkeypatch):
    monkeypatch.delenv("SGLANG_DSPINE2_SAMPLING_GRAPH", raising=False)
    if not torch.cuda.is_available() or not torch.version.cuda:
        pytest.skip("CUDA required")
    if not all(
        callable(getattr(torch.cuda.CUDAGraph, name, None))
        for name in ("begin_capture_to_if_node", "end_capture_to_conditional_node")
    ):
        pytest.skip("CUDA graph conditional nodes required")
    from sglang_dspine.qwen4.sampling_graph import ExactSampler

    return ExactSampler()


def _inputs(bs, dtype, top_k=20):
    with torch.device("cuda"):
        logits = torch.full((bs * 8, 248320), -60.0, dtype=dtype)
        logits[:, 1:33] = 0
        logits[:, 0] = 10
        ids = torch.arange(1024, dtype=torch.int32).expand(bs, 7, -1).contiguous()
        q = torch.zeros_like(ids, dtype=torch.float32)
        q[:, :, :2] = 0.5
        return dict(
            candidates=torch.zeros((bs, 8), dtype=torch.int64),
            target_logits=logits,
            cand_ids=ids,
            q_cand=q,
            temps=torch.full((bs,), 0.6),
            top_ks=torch.full((bs,), top_k, dtype=torch.int32),
            top_ps=torch.full((bs,), 0.95),
            min_ps=torch.zeros(bs),
            is_greedy=torch.zeros(bs, dtype=torch.bool),
            max_req_top_k=top_k,
            stage1_vals_buf=torch.empty(bs * 8 * 2048),
            stage1_ids_buf=torch.empty(bs * 8 * 2048, dtype=torch.int32),
        )


def _check(sampler, inputs, eager_rng, graph_rng):
    from sglang_dspine.qwen4.tail_and_commit import lossless_sparse_rejection_sample

    expected = lossless_sparse_rejection_sample(**inputs, rng=eager_rng)
    actual = sampler(**inputs, rng=graph_rng)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert torch.equal(graph_rng.get_state(), eager_rng.get_state())
    return actual


@pytest.mark.parametrize("bs,dtype", [(1, torch.float32), (8, torch.bfloat16)])
@torch.inference_mode()
def test_replay_switches_between_certified_and_full_vocab(sampler, bs, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    eager_rng = torch.Generator(device="cuda").manual_seed(1729)
    graph_rng = torch.Generator(device="cuda").manual_seed(1729)
    inputs = _inputs(bs, dtype)
    first, bonus = _check(sampler, inputs, eager_rng, graph_rng)
    (graph,) = sampler.cache.values()
    assert graph.covered.item()
    assert (first == 7).all() and (bonus == 0).all()

    # One tie spanning the shortlist boundary forces a full-batch fallback.
    inputs["target_logits"][0, 1:161] = 20
    lengths, _ = _check(sampler, inputs, eager_rng, graph_rng)
    assert not graph.covered.item()
    assert lengths[0].item() == 0

    # Replay the same graph with new storage and a rejection at position 3.
    inputs = _inputs(bs, dtype)
    inputs["target_logits"][3::8, 0] = -60
    lengths, _ = _check(sampler, inputs, eager_rng, graph_rng)
    assert list(sampler.cache.values()) == [graph]
    assert graph.covered.item()
    assert (lengths == 3).all()
    assert (first == 7).all() and (bonus == 0).all()


@torch.inference_mode()
def test_unsupported_top_k_uses_eager_sampler(sampler):
    inputs = _inputs(1, torch.float32, top_k=65)
    eager_rng = torch.Generator(device="cuda").manual_seed(123)
    graph_rng = torch.Generator(device="cuda").manual_seed(123)
    _check(sampler, inputs, eager_rng, graph_rng)
    assert not sampler.cache
    assert not sampler.disabled


def test_missing_conditional_nodes_disable_graphs(monkeypatch):
    from sglang_dspine.qwen4.sampling_graph import ExactSampler

    monkeypatch.delenv("SGLANG_DSPINE2_SAMPLING_GRAPH", raising=False)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    assert ExactSampler().disabled


@pytest.mark.parametrize(
    "temperature, top_k, eligible",
    [
        (0.6, 20, True),
        (1e-4, 64, True),
        (0.0, 20, False),
        (0.6, 1, False),
        (0.6, 65, False),
        (0.6, -1, False),
        (0.6, None, False),
        (None, 2, False),
    ],
)
def test_sampling_batch_requires_every_row_to_be_supported(
    temperature, top_k, eligible
):
    from sglang_dspine.qwen4.worker import _supports_sampling_batch

    info = SimpleNamespace(is_all_greedy=False, temperatures=object(), top_ks=object())
    first = SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.6, top_k=20))
    second = SimpleNamespace(
        sampling_params=SimpleNamespace(temperature=temperature, top_k=top_k)
    )
    batch = SimpleNamespace(sampling_info=info, reqs=[first, second])
    assert _supports_sampling_batch(batch, 2) is eligible
    assert not _supports_sampling_batch(batch, 1)
    batch.reqs = [first] * 9
    assert not _supports_sampling_batch(batch, 9)


@torch.inference_mode()
def test_explicit_opt_out_uses_eager_sampler(sampler, monkeypatch):
    from sglang_dspine.qwen4.sampling_graph import ExactSampler

    assert not sampler.disabled
    monkeypatch.setenv("SGLANG_DSPINE2_SAMPLING_GRAPH", "0")
    off = ExactSampler()
    assert off.disabled
    _check(
        off,
        _inputs(1, torch.float32),
        torch.Generator(device="cuda").manual_seed(12),
        torch.Generator(device="cuda").manual_seed(12),
    )
    assert not off.cache


@pytest.mark.parametrize("failure", ["capture", "unsupported_replay"])
@torch.inference_mode()
def test_graph_failure_falls_back_once_without_extra_draws(
    sampler, monkeypatch, failure
):
    from sglang_dspine.qwen4 import sampling_graph

    eager_rng = torch.Generator(device="cuda").manual_seed(17)
    graph_rng = torch.Generator(device="cuda").manual_seed(17)
    inputs = _inputs(1, torch.float32)
    _check(sampler, inputs, eager_rng, graph_rng)
    (cached,) = sampler.cache.values()
    if failure == "capture":
        fail = Mock(side_effect=torch.cuda.OutOfMemoryError("capture failed"))
        monkeypatch.setattr(sampling_graph, "_Replay", fail)
        inputs = _inputs(2, torch.float32)
    else:
        fail = Mock(side_effect=RuntimeError("CUDA error: operation not supported"))
        monkeypatch.setattr(cached, "graph", SimpleNamespace(replay=fail))
    _check(sampler, inputs, eager_rng, graph_rng)
    assert sampler.disabled and not sampler.cache
    _check(sampler, inputs, eager_rng, graph_rng)
    fail.assert_called_once()


@torch.inference_mode()
def test_unrelated_replay_errors_propagate(sampler, monkeypatch):
    inputs = _inputs(1, torch.float32)
    rng = torch.Generator(device="cuda").manual_seed(91)
    sampler(**inputs, rng=rng)
    (cached,) = sampler.cache.values()
    fail = Mock(side_effect=RuntimeError("illegal memory access"))
    monkeypatch.setattr(cached, "graph", SimpleNamespace(replay=fail))
    with pytest.raises(RuntimeError, match="illegal memory access"):
        sampler(**inputs, rng=rng)
    fail.assert_called_once()


@torch.inference_mode()
def test_torch_graph_is_specialized_by_batch_k(sampler):
    eager_rng = torch.Generator(device="cuda").manual_seed(182)
    graph_rng = torch.Generator(device="cuda").manual_seed(182)
    for k in (2, 20, 2):
        inputs = _inputs(2, torch.float32, k)
        inputs["_torch_backend"] = True
        inputs["target_logits"][:, :96] = 3.0
        _check(sampler, inputs, eager_rng, graph_rng)
    assert len(sampler.cache) == 2


@pytest.mark.parametrize("k", [2, 20, 65, 513, -1])
@torch.inference_mode()
def test_pytorch_rejection_keeps_native_k_and_ties(sampler, k):
    from sglang_dspine.qwen4.tail_and_commit import lossless_sparse_rejection_sample
    from sglang_dspine.qwen4.torch_filter import dense_torch

    inputs = _inputs(2, torch.float32, k)
    inputs["target_logits"].fill_(-torch.inf)
    inputs["target_logits"][:, 2:99] = 4.0
    inputs["top_ks"][0] = 1
    inputs["is_greedy"][0] = True
    expected = dense_torch(
        inputs["target_logits"][::8],
        inputs["temps"],
        inputs["top_ks"],
        inputs["top_ps"],
        inputs["min_ps"],
        max_top_k=k if k > 0 else None,
    )
    # All proposals have zero mass, so the next token must follow p.
    for v in (0.1253, 0.5007, 0.895):
        coins = (
            torch.full((2, 7), 0.5, device="cuda"),
            torch.full((2, 1), v, device="cuda"),
        )
        accepted, bonus = lossless_sparse_rejection_sample(
            **inputs, _torch_backend=True, _coins=coins
        )
        assert not accepted.any()
        assert torch.equal(bonus, (expected.cumsum(-1) > v).int().argmax(-1))


@torch.inference_mode()
def test_min_p_graph_uses_native_order_and_distinct_cache_keys(sampler):
    eager_rng = torch.Generator(device="cuda").manual_seed(194)
    graph_rng = torch.Generator(device="cuda").manual_seed(194)
    args = _inputs(1, torch.float32, top_k=2)
    args["_joint"] = True
    args["target_logits"].fill_(-torch.inf)
    args["target_logits"][:, :3] = args["temps"].new_tensor([0, -0.015625, -0.546875])
    args["temps"].fill_(1)
    args["top_ps"].fill_(1)
    for use_min_p, deterministic in (
        (False, False),
        (True, False),
        (True, True),
        (False, False),
    ):
        args["min_ps"].fill_(0.98449645 if use_min_p else 0.0)
        args["_need_min_p"] = use_min_p
        args["_deterministic"] = deterministic
        _check(sampler, args, eager_rng, graph_rng)
    assert len(sampler.cache) == 3
