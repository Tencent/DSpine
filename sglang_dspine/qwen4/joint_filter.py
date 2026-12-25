"""Joint top-k/top-p for unseeded FlashInfer verification, including ties."""

import torch
import triton
import triton.language as tl


@triton.jit
def _joint_mask(
    raw, strict, ks, ps, ms, greedy, lse, output, safe, logits, temps, boundary
):
    row = tl.program_id(0)
    req = row // 8
    col = tl.arange(0, 64)
    p = tl.load(raw + row * 64 + col)
    valid = tl.load(strict + row * 64 + col).to(tl.int1)
    k = tl.load(ks + req)
    top_p = tl.load(ps + req)
    min_p = tl.load(ms + req)
    is_greedy = tl.load(greedy + req).to(tl.int1)
    maximum = tl.load(raw + row * 64)
    log_z = tl.load(lse + row)
    # FlashInfer accepts a pivot iff the count and mass strictly above
    # that pivot are both below the requested cutoffs. Keep whole ties.
    above = p[None, :] > p[:, None]
    rank = tl.sum(above.to(tl.int32), 1)
    mass = tl.sum(tl.where(above, p[None, :], 0.0), 1)
    within_k = (k <= 0) | (rank < k)
    within_p = (top_p >= 1.0) | (mass < top_p)
    within_m = p >= min_p * maximum
    keep = valid & within_k & within_p & within_m
    keep = tl.where(is_greedy, col == 0, keep)
    tl.store(output + row * 64 + col, tl.where(keep, p, 0.0))
    # At a floating-point boundary use the native, dense filtering path.
    slack = 4.0e-6 + 2.4e-7 * tl.abs(log_z)
    near_p = (top_p < 1.0) & (tl.abs(mass - top_p) <= slack)
    near_m = (min_p > 0.0) & (tl.abs(p - min_p * maximum) <= slack * maximum)
    suspicious = (tl.abs(log_z) > 512.0) | (maximum > 1.00001) | (maximum <= 0.0)
    risk = valid & within_k & (near_p | near_m)
    if logits is not None:
        # Mirror verify_row.cu. FP32 softmax may merge distinct logits
        # into one probability tie at or inside the shortlist boundary.
        score = tl.load(logits + row * 64 + col)
        neighbor = tl.load(
            logits + row * 64 + col + 1, mask=col < 63, other=-float("inf")
        )
        has_neighbor = tl.load(
            strict + row * 64 + col + 1, mask=col < 63, other=False
        ).to(tl.int1)
        gap = score - tl.where(has_neighbor, neighbor, tl.load(boundary + row))
        temp = tl.maximum(tl.load(temps + req), 1.0e-5)
        near_tie = (gap <= slack * temp) | ((p > 0.0) & (p < 1.0e-35))
        risk = risk | (keep & (gap > 0.0) & near_tie)
    near = tl.sum(risk.to(tl.int32), 0)
    tl.store(safe + row, is_greedy | ((near == 0) & (~suspicious)))


def filter_shortlist(
    raw, strict, ks, ps, ms, greedy, lse, *, logits=None, temps=None, boundary=None
):
    out = torch.empty_like(raw)
    safe = torch.empty(raw.shape[:2], dtype=torch.bool, device=raw.device)
    _joint_mask[(raw.shape[0] * 8,)](
        raw,
        strict,
        ks,
        ps,
        ms,
        greedy,
        lse,
        out,
        safe,
        logits,
        temps,
        boundary,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out, safe


def dense_joint(
    logits, temps, ks, ps, ms, greedy, *, need_min_p=None, deterministic=False
):
    """Mirror the native FlashInfer filtering order, including batch-wide min-p."""
    from sglang.srt.layers.sampling_renorm import top_k_renorm_prob, top_p_renorm_prob

    from .torch_filter import native_probabilities

    batch, vocab = logits.shape
    # The worker supplies a host flag. Direct eager callers may omit it.
    if need_min_p is None:
        need_min_p = bool((ms > 0).any())
    prob = native_probabilities(logits, temps.clamp_min(1.0e-6))
    k = torch.where(ks > 0, ks, vocab).view(-1).int().contiguous()
    p = ps.view(-1).float().contiguous()
    nucleus = top_p_renorm_prob(prob, p, deterministic=deterministic)
    if need_min_p:
        # Comparing against the original softmax can change the support by
        # one ULP. Use the same two rounded renormalizations as Sampler.
        prob = top_k_renorm_prob(nucleus, k, deterministic=deterministic)
        threshold = ms.view(batch, 1) * prob.amax(-1, keepdim=True)
        filtered = prob.masked_fill(prob < threshold, 0.0)
    else:
        top = top_k_renorm_prob(prob, k, deterministic=deterministic)
        filtered = torch.where((top > 0) & (nucleus > 0), prob, 0.0)
    normalized = filtered / filtered.sum(-1, keepdim=True).clamp_min(1.0e-20)
    onehot = torch.zeros_like(prob).scatter_(1, logits.argmax(-1, keepdim=True), 1.0)
    return torch.where(greedy.view(batch, 1), onehot, normalized)
