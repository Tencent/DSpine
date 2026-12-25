"""Differential tests for FlashInfer verification against SGLang's sampler."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda, reason="Requires CUDA"
)

_VOCAB = 248320
_WIDTH = 8


def _native_min_p(rows, temps, ks, ps, ms, deterministic):
    """Reconstruct the weights passed to min_p_sampling_from_probs.

    Match SGLang Sampler._sample_from_probs for the *whole* batch. The
    scheduler enables this path when even one request needs min-p.
    """
    pytest.importorskip("flashinfer.sampling")
    from sglang.kernels.ops.sampling import softmax
    from sglang.srt.layers.sampling_renorm import top_k_renorm_prob, top_p_renorm_prob

    probs = rows.clone(memory_format=torch.contiguous_format)
    softmax(probs, temps[:, None], out=probs)
    probs = top_p_renorm_prob(probs, ps, deterministic=deterministic)
    probs = top_k_renorm_prob(probs, ks, deterministic=deterministic)
    threshold = probs.amax(-1, keepdim=True) * ms[:, None]
    probs = probs.masked_fill(probs < threshold, 0.0)
    return probs / probs.sum(-1, keepdim=True)


def _check_dense(rows, temps, ks, ps, ms, deterministic):
    from sglang_dspine.qwen4.joint_filter import dense_joint

    saved = rows.clone()
    expected = _native_min_p(rows, temps, ks, ps, ms, deterministic)
    actual = dense_joint(
        rows,
        temps,
        ks,
        ps,
        ms,
        torch.zeros_like(ks, dtype=torch.bool),
        need_min_p=True,
        deterministic=deterministic,
    )
    assert torch.equal(rows, saved)
    # Even a small floating-point discrepancy at the threshold can change
    # the support. A tolerance on the weights alone would miss that bug.
    assert torch.equal(actual > 0, expected > 0)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=0)
    return expected


@pytest.mark.parametrize("deterministic", [False, True])
@torch.inference_mode()
def test_min_p_applied_after_renormalization(deterministic):
    # Depending on the device's parallel softmax reduction order, the middle
    # threshold sits on the ULP boundary where only token 0 survives renormalization.
    # Use the device's native result across the ULP neighborhood: different
    # softmax reductions can move this transition by one representable value.
    x = torch.full((3, _VOCAB), -torch.inf, device="cuda", dtype=torch.float32)
    x[:, :3] = x.new_tensor([0.0, -0.015625, -0.546875])
    m = x.new_tensor([0.98449645])
    ms = torch.cat([m.nextafter(m * 0), m, m.nextafter(m + 1)])
    temps = x.new_ones((3,))
    ks = x.new_full((3,), 2, dtype=torch.int32)
    expected = _check_dense(x, temps, ks, x.new_ones((3,)), ms, deterministic)
    assert (expected[:, 0] > 0).all()
    assert not expected[:, 2:].any()


def _mixed_rows(neighbor_k):
    from sglang.srt.sampling.sampling_params import TOP_K_ALL

    # Keep the real stride of one position in a [batch, width, vocab] block.
    block = torch.full(
        (5, _WIDTH, _VOCAB), -torch.inf, dtype=torch.float32, device="cuda"
    )
    block[0, :, :3] = block.new_tensor([0.0, -0.015625, -0.546875])
    block[1, :, :4] = 0.0  # mixed K=1 follows the native probability tie rule
    block[2, :, :3] = block.new_tensor([0.0, -5e-6, -10e-6])
    block[3, :, :4] = block.new_tensor([0.0, -0.3, -0.5, -2.0])
    block[4, :, :4] = block.new_tensor([0.0, 0.0, -1.0, -1.0])
    temps = block.new_tensor([1.0, 1.0, 5e-6, 0.6, 1.0])
    ks = block.new_tensor([2, 1, 3, neighbor_k or TOP_K_ALL, 4], dtype=torch.int32)
    ps = block.new_tensor([1.0, 1.0, 1.0, 0.75, 1.0])
    ms = block.new_tensor([0.98449645, 0.0, 0.2, 0.0, 1.0])
    return block, temps, ks, ps, ms


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("neighbor_k", [20, 65, None])
@torch.inference_mode()
def test_min_p_mixed_verify_decisions(deterministic, neighbor_k):
    from sglang_dspine.qwen4.tail_and_commit import lossless_sparse_rejection_sample

    block, t, k, p, m = _mixed_rows(neighbor_k)
    target = _check_dense(block[:, 0], t, k, p, m, deterministic)
    assert (target[2] > 0).sum().item() == 2  # 5e-6 must not be raised to 1e-5
    assert (target[4] > 0).sum().item() == 2  # exact min-p equality survives

    # The proposal has unit mass on one token. At each position the acceptance
    # probability is therefore the target probability of that token. Use the
    # same conditional target for all positions and vary the rejection step.
    bs = block.shape[0]
    proposed = k.new_tensor([0, 7, 0, 1, 0], dtype=torch.long)
    u = t.new_full((bs, _WIDTH - 1), 0.75)
    u[2, :2] = 0.0
    u[3, :4] = 0.0
    u[4] = 0.0
    v = t.new_tensor([[0.9], [0.62], [0.42], [0.6], [0.8]])
    mass = target.gather(1, proposed[:, None])
    expected_len = (u < mass).int().cumprod(-1).sum(-1)
    # Subtracting the point mass removes the proposed token on rejection.
    # After a full block acceptance the bonus uses the unmodified target.
    residual = target.clone()
    residual.scatter_(1, proposed[:, None], 0.0)
    residual = torch.where((expected_len == 7)[:, None], target, residual)
    residual /= residual.sum(-1, keepdim=True)
    expected_bonus = torch.searchsorted(residual.cumsum(-1), v, right=True)[:, 0]

    before = torch.cuda.get_rng_state()
    accepted, bonus = lossless_sparse_rejection_sample(
        candidates=proposed[:, None].expand(-1, _WIDTH).contiguous(),
        target_logits=block.flatten(0, 1),
        cand_ids=proposed.int()[:, None, None].expand(-1, _WIDTH - 1, 1).contiguous(),
        q_cand=t.new_ones((bs, _WIDTH - 1, 1)),
        temps=t,
        top_ks=k,
        top_ps=p,
        min_ps=m,
        is_greedy=torch.zeros_like(k, dtype=torch.bool),
        max_req_top_k=neighbor_k or -1,
        stage1_vals_buf=t.new_empty((0,)),
        stage1_ids_buf=k.new_empty((0,)),
        _joint=True,
        _need_min_p=True,
        _deterministic=deterministic,
        _coins=(u, v),
    )
    assert torch.equal(torch.cuda.get_rng_state(), before)
    assert torch.equal(accepted.long(), expected_len)
    assert torch.equal(bonus, expected_bonus)
