"""Check Qwen4 rejection graph replay against the eager sampler."""

import pytest
import torch


@pytest.fixture
def sampler():
    if not torch.cuda.is_available() or not torch.version.cuda:
        pytest.skip("CUDA required")
    if not all(
        hasattr(torch.cuda.CUDAGraph, name)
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
