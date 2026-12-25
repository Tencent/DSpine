"""Top-16 Spine Readout, Single-Vocab `E` Tail Walk, RadixCache-Safe Commit, and Lossless Sampler.

Includes:
  1. Two-Stage L2-Resident `Core-8192` Top-16 Sharp Soft-Token Readout + Anchor Prepend + `emb_norm` +
     Direct FP8 Quant (`_qsp_core8k_tile_top16_kernel`, `_qsp_top16_gather_emb_and_norm_fp8_kernel`) and
     Fused Pre-MLP RMS-Writeback + Post-Attn RMSNorm (`_qsp_rms_writeback_ctx_rmsnorm_kernel`).
  2. Two-Stage Triton Fast Full-248K Vocab Top-K (`triton_fast_vocab_topk`) + Fused Full-Vocab LSE.
  3. L2-Resident Single-Vocab `E` `CausalTailCorrector` Walk (`_tail_single_e_prep_fp8_kernel`,
     `_pfx7_kv_store_attn_fp8_kernel`, `_gather_dot_2d_fp8_or_bf16_kernel`) supporting direct FP8
     `lm_head` row reads (eliminating ~970 MB duplicate BF16 `lm_head` retention on FP8 GPUs) and
     exact `(temperature, top_k, top_p, min_p)` per-request candidate sampling.
  4. Zero-Sync GPU Commit Kernels for both EXTEND (with RadixCache fresh-slot isolation and
     chunked-prefill continuation) and TARGET_VERIFY (shifting `bnd_val` accurately).
  5. Zero-Sync, Mixed-Batch-Exact `lossless_sparse_rejection_sample` covering `top_k=-1`,
     `top_p`, `min_p`, and mixed `greedy + stochastic` batches without 248K multi-row sorts.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

# ============================================================================
# 1. Pre-MLP Top-16 Sharp Soft-Token Readout & Fused RMS-Writeback
# ============================================================================


@triton.jit
def _qsp_core8k_tile_top16_kernel(
    logits_ptr,  # [N_snd, K_CORE] bf16/fp32
    top_vals_ptr,  # [N_snd, N_TILES_CORE * TOP_M] fp32
    top_ids_ptr,  # [N_snd, N_TILES_CORE * TOP_M] int32
    K_CORE: int,
    stride_lm: int,
    N_TILES_CORE: tl.constexpr,
    BLOCK_CORE: tl.constexpr,
    TOP_M: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_t = tl.program_id(1)
    loc = tl.arange(0, BLOCK_CORE)
    g_idx = pid_t * BLOCK_CORE + loc
    mk = g_idx < K_CORE

    vals = tl.load(logits_ptr + pid_n * stride_lm + g_idx, mask=mk, other=-1.0e30).to(
        tl.float32
    )
    out_v = top_vals_ptr + (pid_n * N_TILES_CORE + pid_t) * TOP_M
    out_i = top_ids_ptr + (pid_n * N_TILES_CORE + pid_t) * TOP_M

    for t in tl.static_range(TOP_M):
        best_loc = tl.argmax(vals, axis=0)
        best_val = tl.max(vals, axis=0)
        best_id = pid_t * BLOCK_CORE + best_loc
        tl.store(out_v + t, best_val)
        tl.store(out_i + t, best_id)
        vals = tl.where(loc == best_loc, -1.0e30, vals)


@triton.jit
def _qsp_top16_gather_emb_and_norm_fp8_kernel(
    ea_ptr,  # [M, D] bf16 (raw E[x_a] for slot 0)
    top_vals_ptr,  # [M*(B-1), CAND_CAP] fp32
    top_ids_ptr,  # [M*(B-1), CAND_CAP] int32
    emb_core_ptr,  # [K_CORE, D] bf16
    emb_norm_w_ptr,  # [D] bf16
    en_bf16_ptr,  # [M*B, D] bf16 (written iff not WRITE_FP8)
    en_fp8_ptr,  # [M*B, D] fp8e4nv (written iff WRITE_FP8; pass bf16 dummy when False)
    en_sc_ptr,  # [M*B, 1] fp32 (written iff WRITE_FP8)
    beta: float,
    eps: float,
    K_CORE: int,
    B: tl.constexpr,
    TOP_M: tl.constexpr,
    CAND_CAP: tl.constexpr,
    PAD_CAND: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
    GROUP128: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    row_out = pid_m * B + pid_s
    d = tl.arange(0, D)

    if pid_s == 0:
        e_vec = tl.load(ea_ptr + pid_m * D + d).to(tl.float32)
    else:
        snd_row = pid_m * (B - 1) + (pid_s - 1)
        c_offs = tl.arange(0, PAD_CAND)
        c_mk = c_offs < CAND_CAP
        c_vals = tl.load(
            top_vals_ptr + snd_row * CAND_CAP + c_offs, mask=c_mk, other=-1.0e30
        )
        c_ids = tl.load(top_ids_ptr + snd_row * CAND_CAP + c_offs, mask=c_mk, other=0)

        max_v = tl.max(c_vals, axis=0)
        rem_vals = c_vals
        sel_mask = c_offs < 0
        for _ in tl.static_range(TOP_M):
            bp = tl.argmax(rem_vals, axis=0)
            sel_mask = sel_mask | (c_offs == bp)
            rem_vals = tl.where(c_offs == bp, -1.0e30, rem_vals)

        w_vec = tl.where(sel_mask, tl.exp((c_vals - max_v) * beta), 0.0)
        inv_w = 1.0 / tl.maximum(tl.sum(w_vec, axis=0), 1.0e-30)
        p_vec = (w_vec * inv_w).to(tl.bfloat16).to(tl.float32)

        acc_d = tl.zeros([D], dtype=tl.float32)
        rem_sel = sel_mask
        for _ in tl.static_range(TOP_M):
            bp = tl.argmax(tl.where(rem_sel, c_vals, -1.0e30), axis=0)
            is_bp = c_offs == bp
            p_t = tl.sum(p_vec * is_bp.to(tl.float32), axis=0)
            id_t = tl.sum(c_ids * is_bp.to(tl.int32), axis=0).to(tl.int64)
            id_t = tl.minimum(tl.maximum(id_t, 0), K_CORE - 1)
            acc_d += p_t * tl.load(emb_core_ptr + id_t * D + d).to(tl.float32)
            rem_sel = rem_sel & (~is_bp)
        e_vec = acc_d.to(tl.bfloat16).to(tl.float32)

    nw = tl.load(emb_norm_w_ptr + d).to(tl.float32)
    inv_e = tl.rsqrt(tl.sum(e_vec * e_vec, axis=0) / D + eps)
    en_bf = (e_vec * inv_e * nw).to(tl.bfloat16)

    if not WRITE_FP8:
        tl.store(en_bf16_ptr + row_out * D + d, en_bf)
    elif GROUP128:
        N_G: tl.constexpr = D // 128
        enf_g = tl.reshape(en_bf.to(tl.float32), [N_G, 128])
        sc_g = tl.maximum(tl.max(tl.abs(enf_g), axis=1) / 448.0, 1.0e-12)
        tl.store(en_sc_ptr + row_out * N_G + tl.arange(0, N_G), sc_g)
        tl.store(
            en_fp8_ptr + row_out * D + d,
            tl.reshape(
                tl.minimum(tl.maximum(enf_g / sc_g[:, None], -448.0), 448.0), [D]
            ).to(tl.float8e4nv),
        )
    else:
        enf = en_bf.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(enf), axis=0) / 448.0, 1.0e-12)
        tl.store(en_sc_ptr + row_out, sc)
        tl.store(
            en_fp8_ptr + row_out * D + d,
            tl.minimum(tl.maximum(enf / sc, -448.0), 448.0).to(tl.float8e4nv),
        )


@triton.jit
def _qsp_rms_writeback_ctx_rmsnorm_kernel(
    h_ptr,  # [M, B, D] bf16
    wproj_ptr,  # [M, B, D] bf16
    ctx_next_ptr,  # [M, D] bf16 (next layer's ctx_delta, added iff HAS_CTX_NEXT)
    valid_ptr,  # [M] bool
    norm_w_ptr,  # [D] bf16 (post_attention_layernorm or next input_layernorm weight, applied iff DO_NORM)
    h_out_ptr,  # [M, B, D] bf16
    hn_out_ptr,  # [M, B, D] bf16
    w_scale: float,
    eps: float,
    B: tl.constexpr,
    HAS_CTX_NEXT: tl.constexpr,
    DO_NORM: tl.constexpr,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    row = pid_m * B + pid_b
    d = tl.arange(0, D)

    hf = tl.load(h_ptr + row * D + d).to(tl.float32)
    pf = tl.load(wproj_ptr + row * D + d).to(tl.float32)
    rms = tl.sqrt(tl.maximum(tl.sum(hf * hf, axis=0) / D, 1.0e-30))
    h_wb = (hf + rms * w_scale * pf).to(tl.bfloat16)

    if HAS_CTX_NEXT:
        vp = tl.load(valid_ptr + pid_m).to(tl.int1)
        if vp:
            cx = tl.load(ctx_next_ptr + pid_m * D + d)
            h_wb = (h_wb + cx).to(tl.bfloat16)

    tl.store(h_out_ptr + row * D + d, h_wb)
    if DO_NORM:
        hwf = h_wb.to(tl.float32)
        nw = tl.load(norm_w_ptr + d).to(tl.float32)
        inv = tl.rsqrt(tl.sum(hwf * hwf, axis=0) / D + eps)
        tl.store(hn_out_ptr + row * D + d, (hwf * inv * nw).to(tl.bfloat16))


# ============================================================================
# 2. Two-Stage Triton Fast Full-248K Vocab Top-K + Fused Full-Vocab LSE
# ============================================================================


@triton.jit
def _vocab_tile_top16_kernel(
    logits_ptr,  # [N_rows, V] bf16/fp32
    out_vals_ptr,  # [N_rows, N_TILES * TOP_T] fp32
    out_ids_ptr,  # [N_rows, N_TILES * TOP_T] int32
    V: int,
    stride_lm: int,
    N_TILES: tl.constexpr,
    BLOCK_V: tl.constexpr,
    TOP_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)
    offs = tl.arange(0, BLOCK_V)
    sub_grp = offs >> 2
    lane_4 = offs & 3
    g_idx = (sub_grp * N_TILES + pid_t) * 4 + lane_4
    mk = g_idx < V

    row_ptr = logits_ptr + pid_m.to(tl.int64) * stride_lm
    vals = tl.load(row_ptr + g_idx, mask=mk, other=-1.0e30).to(tl.float32)
    out_base_v = out_vals_ptr + (pid_m * N_TILES + pid_t) * TOP_T
    out_base_i = out_ids_ptr + (pid_m * N_TILES + pid_t) * TOP_T

    for t in tl.static_range(TOP_T):
        best_loc = tl.argmax(vals, axis=0)
        best_val = tl.max(vals, axis=0)
        best_id = ((best_loc >> 2) * N_TILES + pid_t) * 4 + (best_loc & 3)
        tl.store(out_base_v + t, best_val)
        tl.store(out_base_i + t, tl.minimum(best_id, V - 1))
        vals = tl.where(offs == best_loc, -1.0e30, vals)


@triton.jit
def _vocab_tile_topk_and_lse_kernel(
    logits_ptr,  # [N_rows, V] bf16/fp32
    temps_ptr,  # [bs] fp32
    out_vals_ptr,  # [N_rows, N_TILES * TOP_T] fp32 (raw unscaled top logits)
    out_ids_ptr,  # [N_rows, N_TILES * TOP_T] int32
    tile_lse_ptr,  # [N_rows, N_TILES] fp32 (tile log-sum-exp of logits / temp)
    tile_rem_max_ptr,  # [N_rows, N_TILES] fp32 (exact max raw logit among remaining items in tile)
    V: int,
    stride_lm: int,
    B_VER: tl.constexpr,
    N_TILES: tl.constexpr,
    BLOCK_V: tl.constexpr,
    TOP_T: tl.constexpr,
):
    """Single-pass HBM scan extracting top-TOP_T candidates per tile, exact dropped-logit bound, and exact full-vocab tile LSE."""
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)
    offs = tl.arange(0, BLOCK_V)
    sub_grp = offs >> 2
    lane_4 = offs & 3
    g_idx = (sub_grp * N_TILES + pid_t) * 4 + lane_4
    mk = g_idx < V

    neg_inf = -float("inf")
    row_ptr = logits_ptr + pid_m.to(tl.int64) * stride_lm
    raw_vals = tl.load(row_ptr + g_idx, mask=mk, other=neg_inf).to(tl.float32)

    req_b = pid_m // B_VER
    temp = tl.maximum(tl.load(temps_ptr + req_b), 1.0e-5)
    scaled = tl.where(mk, raw_vals / temp, neg_inf)
    t_max = tl.max(scaled, axis=0)
    safe_max = tl.where(t_max > neg_inf, t_max, 0.0)
    t_sum = tl.sum(tl.where(mk, tl.exp(scaled - safe_max), 0.0), axis=0)
    t_lse = tl.where(t_sum > 0.0, safe_max + tl.log(t_sum), neg_inf)
    tl.store(tile_lse_ptr + pid_m * N_TILES + pid_t, t_lse)

    avail = mk
    search_vals = tl.where(avail, tl.maximum(raw_vals, -3.4028235e38), neg_inf)
    out_base_v = out_vals_ptr + (pid_m * N_TILES + pid_t) * TOP_T
    out_base_i = out_ids_ptr + (pid_m * N_TILES + pid_t) * TOP_T
    for t in tl.static_range(TOP_T):
        best_loc = tl.argmax(search_vals, axis=0)
        has_avail = tl.max(avail.to(tl.int32), axis=0) > 0
        best_val = tl.max(tl.where(avail, raw_vals, neg_inf), axis=0)
        raw_id = ((best_loc >> 2) * N_TILES + pid_t) * 4 + (best_loc & 3)
        best_id = tl.where(has_avail, raw_id, tl.minimum(pid_t, V - 1))
        tl.store(out_base_v + t, best_val)
        tl.store(out_base_i + t, best_id)
        avail = avail & (offs != best_loc)
        search_vals = tl.where(avail, search_vals, neg_inf)
    rem_max = tl.max(tl.where(avail, raw_vals, neg_inf), axis=0)
    tl.store(tile_rem_max_ptr + pid_m * N_TILES + pid_t, rem_max)


_vocab_tile_top4_and_lse_kernel = _vocab_tile_topk_and_lse_kernel


def triton_fast_vocab_topk(
    logits_bf16: torch.Tensor,  # [M * 7, 248320] bf16
    k_cand: int,  # e.g. 512, 1024, 2048
    stage1_vals_buf: torch.Tensor,  # [max_rows, >= 2916] fp32 scratch
    stage1_ids_buf: torch.Tensor,  # [max_rows, >= 2916] int32 scratch
    *,
    num_proposals: int = 7,
) -> torch.Tensor:
    """Returns `[7, M, k_cand]` contiguous `int32` candidate token IDs."""
    N_rows, V = logits_bf16.shape
    M = N_rows // num_proposals
    BLOCK_V = 1024
    N_TILES = (V + BLOCK_V - 1) // BLOCK_V
    if k_cand <= 512:
        TOP_T = 6
        warps = 2
    elif k_cand <= 1024:
        TOP_T = 8
        warps = 4
    else:
        TOP_T = 12
        warps = 4

    if (
        k_cand > N_TILES * TOP_T
        or min(stage1_vals_buf.numel(), stage1_ids_buf.numel())
        < N_rows * N_TILES * TOP_T
    ):
        return (
            logits_bf16.topk(k_cand, dim=-1)
            .indices.to(torch.int32)
            .view(M, num_proposals, k_cand)
            .transpose(0, 1)
            .contiguous()
        )

    s1_v = stage1_vals_buf.view(-1)[: N_rows * N_TILES * TOP_T].view(
        N_rows, N_TILES * TOP_T
    )
    s1_i = stage1_ids_buf.view(-1)[: N_rows * N_TILES * TOP_T].view(
        N_rows, N_TILES * TOP_T
    )
    _vocab_tile_top16_kernel[(N_rows, N_TILES)](
        logits_bf16,
        s1_v,
        s1_i,
        V,
        logits_bf16.stride(0),
        N_TILES=N_TILES,
        BLOCK_V=BLOCK_V,
        TOP_T=TOP_T,
        num_warps=warps,
    )
    rel_idx = s1_v.topk(k_cand, dim=-1).indices
    cand_2d = s1_i.gather(1, rel_idx)
    return cand_2d.view(M, num_proposals, k_cand).transpose(0, 1).contiguous()


# ============================================================================
# 3. Single-Vocab `E` L2-Resident `CausalTailCorrector` & Stochastic Sampler
# ============================================================================


@triton.jit
def _tail_single_e_prep_fp8_kernel(
    tok_ptr,  # [C] int64
    hn_pre_ptr,  # [C, B_MAX, D] bf16 (pre-computed tail_corrector.h_norm(h_raw))
    hn_amax_ptr,  # [C, B_MAX] fp32 (pre-computed max(|hn_pre|) per row)
    emb_ptr,  # [V, D] bf16
    en_w_ptr,  # [D] bf16
    cat_bf16_ptr,  # [C, 2 * D] bf16 (written iff not WRITE_FP8)
    cat_fp8_ptr,  # [C, 2 * D] fp8e4nv (written iff WRITE_FP8; pass bf16 dummy when False)
    cat_sc_ptr,  # [C, 1] fp32 (written iff WRITE_FP8)
    V: int,
    STEP_S: int,
    eps: float,
    B_MAX: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
    GROUP128: tl.constexpr = False,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)

    tid = tl.load(tok_ptr + pid).to(tl.int64)
    tid = tl.minimum(tl.maximum(tid, 0), V - 1)

    e = tl.load(emb_ptr + tid * D + d).to(tl.float32)
    ew = tl.load(en_w_ptr + d).to(tl.float32)
    en = (e * tl.rsqrt(tl.sum(e * e, axis=0) / D + eps) * ew).to(tl.bfloat16)

    hn_row = pid * B_MAX + STEP_S
    hn = tl.load(hn_pre_ptr + hn_row * D + d)

    if not WRITE_FP8:
        base_out = cat_bf16_ptr + pid * (2 * D)
        tl.store(base_out + d, hn)
        tl.store(base_out + D + d, en)
    elif GROUP128:
        N_G: tl.constexpr = D // 128
        g_offs = tl.arange(0, N_G)
        hnf_g = tl.reshape(hn.to(tl.float32), [N_G, 128])
        enf_g = tl.reshape(en.to(tl.float32), [N_G, 128])
        sc_h = tl.maximum(tl.max(tl.abs(hnf_g), axis=1) / 448.0, 1.0e-12)
        sc_e = tl.maximum(tl.max(tl.abs(enf_g), axis=1) / 448.0, 1.0e-12)
        tl.store(cat_sc_ptr + pid * (2 * N_G) + g_offs, sc_h)
        tl.store(cat_sc_ptr + pid * (2 * N_G) + N_G + g_offs, sc_e)
        base_q = cat_fp8_ptr + pid * (2 * D)
        tl.store(
            base_q + d,
            tl.reshape(
                tl.minimum(tl.maximum(hnf_g / sc_h[:, None], -448.0), 448.0), [D]
            ).to(tl.float8e4nv),
        )
        tl.store(
            base_q + D + d,
            tl.reshape(
                tl.minimum(tl.maximum(enf_g / sc_e[:, None], -448.0), 448.0), [D]
            ).to(tl.float8e4nv),
        )
    else:
        hnf = hn.to(tl.float32)
        enf = en.to(tl.float32)
        hn_amax = tl.load(hn_amax_ptr + hn_row)
        amax = tl.maximum(hn_amax, tl.max(tl.abs(enf), axis=0))
        sc = tl.maximum(amax / 448.0, 1.0e-12)
        tl.store(cat_sc_ptr + pid, sc)
        base_q = cat_fp8_ptr + pid * (2 * D)
        tl.store(
            base_q + d,
            tl.minimum(tl.maximum(hnf / sc, -448.0), 448.0).to(tl.float8e4nv),
        )
        tl.store(
            base_q + D + d,
            tl.minimum(tl.maximum(enf / sc, -448.0), 448.0).to(tl.float8e4nv),
        )


@triton.jit
def _add_and_rmsnorm_fp8_kernel(
    a_ptr,  # [C, D] bf16 (stride_ac)
    b_ptr,  # [C, D] bf16 (stride_bc)
    nw_ptr,  # [D] bf16
    sum_out_ptr,  # [C, D] bf16
    norm_bf16_ptr,  # [C, D] bf16 (written iff not WRITE_FP8)
    norm_fp8_ptr,  # [C, D] fp8e4nv (written iff WRITE_FP8; pass bf16 dummy when False)
    norm_sc_ptr,  # [C, 1] fp32 (written iff WRITE_FP8)
    stride_ac: int,
    stride_bc: int,
    eps: float,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
    GROUP128: tl.constexpr = False,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    a = tl.load(a_ptr + pid * stride_ac + d)
    b = tl.load(b_ptr + pid * stride_bc + d)
    s = (a + b).to(tl.bfloat16)
    tl.store(sum_out_ptr + pid * D + d, s)

    sf = s.to(tl.float32)
    nw = tl.load(nw_ptr + d).to(tl.float32)
    yn = (sf * tl.rsqrt(tl.sum(sf * sf, axis=0) / D + eps) * nw).to(tl.bfloat16)
    if not WRITE_FP8:
        tl.store(norm_bf16_ptr + pid * D + d, yn)
    elif GROUP128:
        N_G: tl.constexpr = D // 128
        ynf_g = tl.reshape(yn.to(tl.float32), [N_G, 128])
        sc_g = tl.maximum(tl.max(tl.abs(ynf_g), axis=1) / 448.0, 1.0e-12)
        tl.store(norm_sc_ptr + pid * N_G + tl.arange(0, N_G), sc_g)
        tl.store(
            norm_fp8_ptr + pid * D + d,
            tl.reshape(
                tl.minimum(tl.maximum(ynf_g / sc_g[:, None], -448.0), 448.0), [D]
            ).to(tl.float8e4nv),
        )
    else:
        ynf = yn.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(ynf), axis=0) / 448.0, 1.0e-12)
        tl.store(norm_sc_ptr + pid, sc)
        tl.store(
            norm_fp8_ptr + pid * D + d,
            tl.minimum(tl.maximum(ynf / sc, -448.0), 448.0).to(tl.float8e4nv),
        )


@triton.jit
def _pfx7_kv_store_attn_fp8_kernel(
    qkv_ptr,  # [C, 3 * D] bf16 (q: 0..D, k: D..2D, v: 2D..3D)
    k_buf_ptr,  # [C, B_MAX, D] fp32
    v_buf_ptr,  # [C, B_MAX, D] fp32
    alibi_ptr,  # [NH, B_MAX, B_MAX] fp32
    ao_bf16_ptr,  # [C, D] bf16 (written iff not WRITE_FP8)
    ao_fp8_ptr,  # [C, D] fp8e4nv (written iff WRITE_FP8; pass bf16 dummy when False)
    ao_sc_ptr,  # [C, 1] fp32 (written iff WRITE_FP8)
    STEP_S: tl.constexpr,
    NH: tl.constexpr,
    B_MAX: tl.constexpr,
    HD: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    GROUP128: tl.constexpr = False,
):
    pid_c = tl.program_id(0)
    D: tl.constexpr = NH * HD
    d = tl.arange(0, D)

    base_qkv = pid_c * (3 * D)
    k_cur = tl.load(qkv_ptr + base_qkv + D + d).to(tl.float32)
    v_cur = tl.load(qkv_ptr + base_qkv + 2 * D + d).to(tl.float32)

    kv_row = (pid_c * B_MAX + STEP_S) * D
    tl.store(k_buf_ptr + kv_row + d, k_cur)
    tl.store(v_buf_ptr + kv_row + d, v_cur)

    if STEP_S == 0:
        ao_bf = v_cur.to(tl.bfloat16)
    else:
        q_2d = tl.reshape(tl.load(qkv_ptr + base_qkv + d).to(tl.float32), [NH, HD])
        scale: tl.constexpr = HD**-0.5
        m_val = tl.full([NH], -1.0e30, dtype=tl.float32)
        l_sum = tl.zeros([NH], dtype=tl.float32)
        acc_2d = tl.zeros([NH, HD], dtype=tl.float32)
        h_offs = tl.arange(0, NH) * (B_MAX * B_MAX) + STEP_S * B_MAX
        kv_base = pid_c * B_MAX * D
        for j in tl.static_range(0, STEP_S + 1):
            kj_2d = tl.reshape(tl.load(k_buf_ptr + kv_base + j * D + d), [NH, HD])
            vj_2d = tl.reshape(tl.load(v_buf_ptr + kv_base + j * D + d), [NH, HD])
            ab = tl.load(alibi_ptr + h_offs + j)
            sc = tl.sum(q_2d * kj_2d, axis=1) * scale + ab
            m_new = tl.maximum(m_val, sc)
            alpha = tl.exp(m_val - m_new)
            p_j = tl.exp(sc - m_new)
            l_sum = l_sum * alpha + p_j
            acc_2d = acc_2d * alpha[:, None] + p_j[:, None] * vj_2d
            m_val = m_new
        ao_bf = tl.reshape(acc_2d / l_sum[:, None], [D]).to(tl.bfloat16)

    if not WRITE_FP8:
        tl.store(ao_bf16_ptr + pid_c * D + d, ao_bf)
    elif GROUP128:
        N_G: tl.constexpr = D // 128
        aof_g = tl.reshape(ao_bf.to(tl.float32), [N_G, 128])
        sc_g = tl.maximum(tl.max(tl.abs(aof_g), axis=1) / 448.0, 1.0e-12)
        tl.store(ao_sc_ptr + pid_c * N_G + tl.arange(0, N_G), sc_g)
        tl.store(
            ao_fp8_ptr + pid_c * D + d,
            tl.reshape(
                tl.minimum(tl.maximum(aof_g / sc_g[:, None], -448.0), 448.0), [D]
            ).to(tl.float8e4nv),
        )
    else:
        aof = ao_bf.to(tl.float32)
        sc_a = tl.maximum(tl.max(tl.abs(aof), axis=0) / 448.0, 1.0e-12)
        tl.store(ao_sc_ptr + pid_c, sc_a)
        tl.store(
            ao_fp8_ptr + pid_c * D + d,
            tl.minimum(tl.maximum(aof / sc_a, -448.0), 448.0).to(tl.float8e4nv),
        )


@triton.jit
def _gather_dot_2d_fp8_or_bf16_kernel(
    x_ptr,  # [N, D] bf16
    x2_ptr,  # [N, D] bf16 (optional residual added to x iff HAS_X2)
    w_bf16_ptr,  # [V, D] bf16 (used iff not USE_FP8_W)
    w_fp8_ptr,  # [V, D] fp8e4nv (used iff USE_FP8_W; pass bf16 dummy when False)
    w_sc_ptr,  # [V] fp32 (used iff USE_FP8_W)
    ids_ptr,  # [N, K] int32 or int64
    mask_ptr,  # [N, K] bool (used iff HAS_MASK)
    out_ptr,  # [N, K] fp32
    tmax_val_ptr,  # [N, n_tiles] fp32 (written iff WRITE_TILEMAX)
    tmax_tok_ptr,  # [N, n_tiles] int64 (written iff WRITE_TILEMAX)
    V: int,
    K: int,
    n_tiles: int,
    stride_x_n: int,
    stride_ids_n: int,
    stride_mask_n: int,
    NEG_FILL: float,
    USE_FP8_W: tl.constexpr,
    HAS_MASK: tl.constexpr,
    WRITE_TILEMAX: tl.constexpr,
    HAS_X2: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PACKED_VOCAB: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K

    raw_ids = tl.load(ids_ptr + pid_n * stride_ids_n + offs_k, mask=k_mask, other=0)
    tok_ids = raw_ids.to(tl.int64)
    tok_ids = tl.minimum(tl.maximum(tok_ids, 0), V - 1)

    if PACKED_VOCAB:
        i = tok_ids.to(tl.int32)
        weight_ids = (((i // 4) % 243) * 1024 + (i // 972) * 4 + (i & 3)).to(tl.int64)
    else:
        weight_ids = tok_ids
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    x_row_ptr = x_ptr + pid_n * stride_x_n
    for d_st in range(0, D, BLOCK_D):
        offs_d = d_st + tl.arange(0, BLOCK_D)
        xb = tl.load(x_row_ptr + offs_d)
        if HAS_X2:
            xb = (xb + tl.load(x2_ptr + pid_n * D + offs_d)).to(tl.bfloat16)
        x_vec = xb.to(tl.float32)
        if USE_FP8_W:
            w_tile = tl.load(
                w_fp8_ptr + weight_ids[:, None] * D + offs_d[None, :],
                mask=k_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            w_tile = tl.load(
                w_bf16_ptr + weight_ids[:, None] * D + offs_d[None, :],
                mask=k_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        acc += tl.sum(w_tile * x_vec[None, :], axis=1)

    if USE_FP8_W:
        w_sc = tl.load(w_sc_ptr + weight_ids, mask=k_mask, other=1.0)
        acc = acc * w_sc

    if HAS_MASK:
        mv = tl.load(
            mask_ptr + pid_n * stride_mask_n + offs_k, mask=k_mask, other=False
        )
        acc = tl.where(mv, acc, NEG_FILL)

    acc_masked = tl.where(k_mask, acc, -1.0e30)
    tl.store(out_ptr + pid_n * K + offs_k, acc, mask=k_mask)

    if WRITE_TILEMAX:
        best_pos = tl.argmax(acc_masked, axis=0)
        best_val = tl.max(acc_masked, axis=0)
        best_tok = tl.sum(
            tok_ids * (tl.arange(0, BLOCK_K) == best_pos).to(tl.int64), axis=0
        )
        tl.store(tmax_val_ptr + pid_n * n_tiles + pid_k, best_val)
        tl.store(tmax_tok_ptr + pid_n * n_tiles + pid_k, best_tok)


@triton.jit
def _reduce_tile_argmax_kernel(
    tmax_val_ptr,  # [C, N_TILES] fp32
    tmax_tok_ptr,  # [C, N_TILES] int64
    cur_tok_ptr,  # [C] int64
    out_toks_ptr,  # [C, B_MAX] int64
    STEP_S: int,
    B_MAX: tl.constexpr,
    N_TILES: tl.constexpr,
    PAD_TILES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, PAD_TILES)
    mk = offs < N_TILES
    vals = tl.load(tmax_val_ptr + pid * N_TILES + offs, mask=mk, other=-1.0e30)
    toks = tl.load(tmax_tok_ptr + pid * N_TILES + offs, mask=mk, other=0)
    best_i = tl.argmax(vals, axis=0)
    best_tok = tl.sum(toks * (offs == best_i).to(tl.int64), axis=0)
    tl.store(cur_tok_ptr + pid, best_tok)
    tl.store(out_toks_ptr + pid * B_MAX + STEP_S, best_tok)


@triton.jit
def _cand_topk_topp_sample_kernel(
    scores_ptr,  # [C, K_CAND] fp32
    cids_ptr,  # [C, K_CAND] int32
    temps_ptr,  # [C] fp32
    top_ks_ptr,  # [C] int32
    top_ps_ptr,  # [C] fp32
    min_ps_ptr,  # [C] fp32
    is_greedy_ptr,  # [C] bool
    u_rand_ptr,  # [C, B_MAX] fp32 uniform in [0, 1)
    q_probs_out_ptr,  # [C, B_MAX, K_CAND] fp32
    cur_tok_ptr,  # [C] int64
    out_toks_ptr,  # [C, B_MAX] int64
    STEP_S: int,
    B_MAX: tl.constexpr,
    K_CAND: tl.constexpr,
):
    """Exact CUDA-Graph-safe per-request greedy / (temp, top_k, top_p, min_p) sampler over K_CAND."""
    pid = tl.program_id(0)
    offs = tl.arange(0, K_CAND)

    sc = tl.load(scores_ptr + pid * K_CAND + offs)
    cids = tl.load(cids_ptr + pid * K_CAND + offs).to(tl.int64)
    greedy = tl.load(is_greedy_ptr + pid).to(tl.int1)
    temp = tl.load(temps_ptr + pid)

    q_base = q_probs_out_ptr + (pid * B_MAX + STEP_S) * K_CAND
    if greedy | (temp <= 1.0e-5):
        best_i = tl.argmax(sc, axis=0)
        best_tok = tl.sum(cids * (offs == best_i).to(tl.int64), axis=0)
        q_one = (offs == best_i).to(tl.float32)
        tl.store(q_base + offs, q_one)
        tl.store(cur_tok_ptr + pid, best_tok)
        tl.store(out_toks_ptr + pid * B_MAX + STEP_S, best_tok)
        return

    inv_t = 1.0 / temp
    logits = sc * inv_t
    tk = tl.load(top_ks_ptr + pid)
    tp = tl.load(top_ps_ptr + pid)
    mp = tl.load(min_ps_ptr + pid)

    m_max = tl.max(logits, axis=0)
    probs = tl.where(logits > -1.0e20, tl.exp(logits - m_max), 0.0)
    p_sum = tl.sum(probs, axis=0)
    # A degenerate draft must emit a point mass, never an all-zero q.
    probs = tl.where(
        (p_sum > 0.0) & (p_sum < 1.0e20),
        probs / tl.maximum(p_sum, 1.0e-20),
        (offs == 0).to(tl.float32),
    )
    p_top1 = tl.max(probs, axis=0)
    top1_idx = tl.argmax(probs, axis=0)

    if (tk > 0) & (tk < K_CAND):
        hi = m_max
        lo_k = hi - 40.0
        hi_k = hi
        for _ in tl.static_range(24):
            mid = 0.5 * (lo_k + hi_k)
            cnt = tl.sum((logits >= mid).to(tl.int32), axis=0)
            lo_k = tl.where(cnt > tk, mid, lo_k)
            hi_k = tl.where(cnt > tk, hi_k, mid)
        strict_above = logits > hi_k
        n_strict = tl.sum(strict_above.to(tl.int32), axis=0)
        rem_ties = tk - n_strict
        is_tie = logits == hi_k
        tie_rank = tl.cumsum(is_tie.to(tl.int32), axis=0)
        keep_k = strict_above | (is_tie & (tie_rank <= rem_ties))
    else:
        keep_k = offs < K_CAND

    if (tp > 0.0) & (tp < 0.999999):
        p_hi = p_top1
        p_lo = 0.0
        for _ in tl.static_range(24):
            pmid = 0.5 * (p_lo + p_hi)
            mass = tl.sum(tl.where(probs >= pmid, probs, 0.0), axis=0)
            p_lo = tl.where(mass >= tp, pmid, p_lo)
            p_hi = tl.where(mass >= tp, p_hi, pmid)
        keep_p = (probs >= p_lo) | (offs == top1_idx)
    else:
        keep_p = offs < K_CAND

    if mp > 0.0:
        keep_mp = (probs >= (mp * p_top1)) | (offs == top1_idx)
    else:
        keep_mp = offs < K_CAND

    keep = (keep_k & keep_p & keep_mp) | (offs == top1_idx)
    probs = tl.where(keep, probs, 0.0)
    probs = probs / tl.maximum(tl.sum(probs, axis=0), 1.0e-20)
    tl.store(q_base + offs, probs)

    u = tl.load(u_rand_ptr + pid * B_MAX + STEP_S)
    cdf = tl.cumsum(probs, axis=0)
    hit = (cdf > u) & (probs > 0.0)
    any_hit = tl.sum(hit.to(tl.int32), axis=0) > 0
    chosen_idx = tl.where(
        any_hit,
        tl.min(tl.where(hit, offs, K_CAND), axis=0),
        tl.argmax(probs, axis=0),
    )
    chosen_tok = tl.sum(cids * (offs == chosen_idx).to(tl.int64), axis=0)
    tl.store(cur_tok_ptr + pid, chosen_tok)
    tl.store(out_toks_ptr + pid * B_MAX + STEP_S, chosen_tok)


# ============================================================================
# 4. Zero-Sync Target State & QSA Physical-Slot Commit Kernels (Live SGLang)
# ============================================================================


@triton.jit
def _clear_gdn_boundary(b34_base, b38_base, bv_base, D: tl.constexpr):
    # Both layers share one validity mask. Never pair a new tap with the
    # previous request's data, even if a single layer skipped this forward.
    d = tl.arange(0, D)
    for i in tl.static_range(3):
        tl.store(b34_base + i * D + d, 0.0)
        tl.store(b38_base + i * D + d, 0.0)
        tl.store(bv_base + i, False)


@triton.jit
def _commit_extend_states_kernel(
    final_hid_ptr,  # [total_ext_tokens, D] bf16
    aux_hid_ptr,  # [total_ext_tokens, 5 * D] bf16
    gdn34_x_ptr,  # [total_ext_tokens, D] bf16 (dummy if not HAS_GDN)
    gdn38_x_ptr,  # [total_ext_tokens, D] bf16 (dummy if not HAS_GDN)
    req_idx_ptr,  # [nv] int64
    end_rows_ptr,  # [nv] int64 (`cum_end - 1` for each request)
    ext_lens_ptr,  # [nv] int32 (`el >= 1`)
    is_cont_ptr,  # [nv] bool (`True` iff continuing same request across chunked prefill; `False` on new req / RadixCache hit!)
    h_prev_pool_ptr,  # [max_reqs, D] bf16
    aux_pool_ptr,  # [max_reqs, 5, D] bf16
    bnd34_pool_ptr,  # [max_reqs, 3, D] bf16
    bnd38_pool_ptr,  # [max_reqs, 3, D] bf16
    bnd_val_pool_ptr,  # [max_reqs, 3] bool
    HAS_GDN: tl.constexpr,
    D: tl.constexpr,
):
    """Zero-sync batched EXTEND commit with RadixCache fresh-slot isolation."""
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)  # 0 = h_prev + gdn_bnd, 1..5 = aux_prev[0..4]
    d = tl.arange(0, D)

    req = tl.load(req_idx_ptr + pid_b).to(tl.int64)
    end_row = tl.load(end_rows_ptr + pid_b).to(tl.int64)
    el = tl.load(ext_lens_ptr + pid_b)
    if (req < 0) | (el <= 0):
        return

    if pid_t >= 1:
        tap = pid_t - 1
        av = tl.load(aux_hid_ptr + end_row * (5 * D) + tap * D + d)
        tl.store(aux_pool_ptr + (req * 5 + tap) * D + d, av)
        return

    hv = tl.load(final_hid_ptr + end_row * D + d)
    tl.store(h_prev_pool_ptr + req * D + d, hv)

    b34_base = bnd34_pool_ptr + req * (3 * D)
    b38_base = bnd38_pool_ptr + req * (3 * D)
    bv_base = bnd_val_pool_ptr + req * 3
    if not HAS_GDN:
        _clear_gdn_boundary(b34_base, b38_base, bv_base, D)
        return

    is_cont = tl.load(is_cont_ptr + pid_b).to(tl.int1)
    zero_d = tl.zeros([D], dtype=tl.bfloat16)
    old_bv1 = tl.where(is_cont, tl.load(bv_base + 1).to(tl.int1), False)
    old_bv2 = tl.where(is_cont, tl.load(bv_base + 2).to(tl.int1), False)
    old34_1 = tl.where(is_cont & old_bv1, tl.load(b34_base + 1 * D + d), zero_d)
    old34_2 = tl.where(is_cont & old_bv2, tl.load(b34_base + 2 * D + d), zero_d)
    old38_1 = tl.where(is_cont & old_bv1, tl.load(b38_base + 1 * D + d), zero_d)
    old38_2 = tl.where(is_cont & old_bv2, tl.load(b38_base + 2 * D + d), zero_d)

    if el == 1:
        n34_0, n34_1 = old34_1, old34_2
        n34_2 = tl.load(gdn34_x_ptr + end_row * D + d)
        n38_0, n38_1 = old38_1, old38_2
        n38_2 = tl.load(gdn38_x_ptr + end_row * D + d)
        nbv0, nbv1, nbv2 = old_bv1, old_bv2, True
    elif el == 2:
        n34_0 = old34_2
        n34_1 = tl.load(gdn34_x_ptr + (end_row - 1) * D + d)
        n34_2 = tl.load(gdn34_x_ptr + end_row * D + d)
        n38_0 = old38_2
        n38_1 = tl.load(gdn38_x_ptr + (end_row - 1) * D + d)
        n38_2 = tl.load(gdn38_x_ptr + end_row * D + d)
        nbv0, nbv1, nbv2 = old_bv2, True, True
    else:
        n34_0 = tl.load(gdn34_x_ptr + (end_row - 2) * D + d)
        n34_1 = tl.load(gdn34_x_ptr + (end_row - 1) * D + d)
        n34_2 = tl.load(gdn34_x_ptr + end_row * D + d)
        n38_0 = tl.load(gdn38_x_ptr + (end_row - 2) * D + d)
        n38_1 = tl.load(gdn38_x_ptr + (end_row - 1) * D + d)
        n38_2 = tl.load(gdn38_x_ptr + end_row * D + d)
        nbv0, nbv1, nbv2 = True, True, True

    tl.store(b34_base + 0 * D + d, n34_0)
    tl.store(b34_base + 1 * D + d, n34_1)
    tl.store(b34_base + 2 * D + d, n34_2)
    tl.store(b38_base + 0 * D + d, n38_0)
    tl.store(b38_base + 1 * D + d, n38_1)
    tl.store(b38_base + 2 * D + d, n38_2)
    tl.store(bv_base + 0, nbv0)
    tl.store(bv_base + 1, nbv1)
    tl.store(bv_base + 2, nbv2)


@triton.jit
def _commit_verify_states_kernel(
    final_hid_ptr,  # [bs * B_VER, D] bf16 (captured post-mixer hidden states)
    aux_hid_ptr,  # [bs * B_VER, 5 * D] bf16 (logits_output.hidden_states)
    gdn34_x_ptr,  # [bs * B_VER, D] bf16 (captured layer 34 linear_attn input)
    gdn38_x_ptr,  # [bs * B_VER, D] bf16 (captured layer 38 linear_attn input)
    req_idx_ptr,  # [bs] int32/int64
    commit_lens_ptr,  # [bs] int32 (number of newly committed tokens in 1..B_VER)
    new_seqlens_ptr,  # [bs] int64 (post-verify committed seq_lens = a')
    h_prev_pool_ptr,  # [max_reqs, D] bf16
    aux_pool_ptr,  # [max_reqs, 5, D] bf16
    bnd34_pool_ptr,  # [max_reqs, 3, D] bf16
    bnd38_pool_ptr,  # [max_reqs, 3, D] bf16
    bnd_val_pool_ptr,  # [max_reqs, 3] bool
    B_VER: tl.constexpr,
    D: tl.constexpr,
    gdn_rows_ptr=None,  # [2] rows written by each hook on this verify forward
):
    pid_b = tl.program_id(0)  # 0..bs-1
    pid_t = tl.program_id(1)  # 0 = h_prev + gdn_bnd, 1..5 = aux_prev[0..4]
    d = tl.arange(0, D)

    req = tl.load(req_idx_ptr + pid_b).to(tl.int64)
    commit_len = tl.load(commit_lens_ptr + pid_b)
    if (req < 0) | (commit_len <= 0):
        return
    last_off = tl.minimum(commit_len - 1, B_VER - 1)
    win_row = pid_b * B_VER + last_off

    if pid_t >= 1:
        tap = pid_t - 1
        av = tl.load(aux_hid_ptr + win_row * (5 * D) + tap * D + d)
        tl.store(aux_pool_ptr + (req * 5 + tap) * D + d, av)
        return

    hv = tl.load(final_hid_ptr + win_row * D + d)
    tl.store(h_prev_pool_ptr + req * D + d, hv)

    b34_base = bnd34_pool_ptr + req * (3 * D)
    b38_base = bnd38_pool_ptr + req * (3 * D)
    bv_base = bnd_val_pool_ptr + req * 3
    if gdn_rows_ptr is not None:
        covered = tl.minimum(tl.load(gdn_rows_ptr), tl.load(gdn_rows_ptr + 1))
        if win_row >= covered:
            _clear_gdn_boundary(b34_base, b38_base, bv_base, D)
            return

    seq_len = tl.load(new_seqlens_ptr + pid_b)
    old_bv1 = tl.load(bv_base + 1).to(tl.int1)
    old_bv2 = tl.load(bv_base + 2).to(tl.int1)

    old34_1 = tl.load(b34_base + 1 * D + d)
    old34_2 = tl.load(b34_base + 2 * D + d)
    old38_1 = tl.load(b38_base + 1 * D + d)
    old38_2 = tl.load(b38_base + 2 * D + d)

    if commit_len == 1:
        n34_0 = old34_1
        n34_1 = old34_2
        n34_2 = tl.load(gdn34_x_ptr + (pid_b * B_VER + 0) * D + d)
        n38_0 = old38_1
        n38_1 = old38_2
        n38_2 = tl.load(gdn38_x_ptr + (pid_b * B_VER + 0) * D + d)
        nbv0 = old_bv1 & (seq_len >= 3)
        nbv1 = old_bv2 & (seq_len >= 2)
        nbv2 = seq_len >= 1
    elif commit_len == 2:
        n34_0 = old34_2
        n34_1 = tl.load(gdn34_x_ptr + (pid_b * B_VER + 0) * D + d)
        n34_2 = tl.load(gdn34_x_ptr + (pid_b * B_VER + 1) * D + d)
        n38_0 = old38_2
        n38_1 = tl.load(gdn38_x_ptr + (pid_b * B_VER + 0) * D + d)
        n38_2 = tl.load(gdn38_x_ptr + (pid_b * B_VER + 1) * D + d)
        nbv0 = old_bv2 & (seq_len >= 3)
        nbv1 = seq_len >= 2
        nbv2 = seq_len >= 1
    else:
        r0 = pid_b * B_VER + (last_off - 2)
        r1 = pid_b * B_VER + (last_off - 1)
        r2 = pid_b * B_VER + last_off
        n34_0 = tl.load(gdn34_x_ptr + r0 * D + d)
        n34_1 = tl.load(gdn34_x_ptr + r1 * D + d)
        n34_2 = tl.load(gdn34_x_ptr + r2 * D + d)
        n38_0 = tl.load(gdn38_x_ptr + r0 * D + d)
        n38_1 = tl.load(gdn38_x_ptr + r1 * D + d)
        n38_2 = tl.load(gdn38_x_ptr + r2 * D + d)
        nbv0 = seq_len >= 3
        nbv1 = seq_len >= 2
        nbv2 = seq_len >= 1

    tl.store(b34_base + 0 * D + d, tl.where(nbv0, n34_0, 0.0))
    tl.store(b34_base + 1 * D + d, tl.where(nbv1, n34_1, 0.0))
    tl.store(b34_base + 2 * D + d, tl.where(nbv2, n34_2, 0.0))
    tl.store(b38_base + 0 * D + d, tl.where(nbv0, n38_0, 0.0))
    tl.store(b38_base + 1 * D + d, tl.where(nbv1, n38_1, 0.0))
    tl.store(b38_base + 2 * D + d, tl.where(nbv2, n38_2, 0.0))
    tl.store(bv_base + 0, nbv0)
    tl.store(bv_base + 1, nbv1)
    tl.store(bv_base + 2, nbv2)


@triton.jit
def _normalize_qsa_phys_slots_kernel(
    raw_idx_ptr,  # [total_rows, K_RAW] int32
    win_rows_ptr,  # [bs] int64
    req_idx_ptr,  # [bs] int32/int64
    seq_lens_ptr,  # [bs] int64 (`L_c = a'`)
    req_to_tok_ptr,  # [max_reqs, stride_rtt] int32
    phys_pool_ptr,  # [max_reqs, K_SEL] int32
    cnt_pool_ptr,  # [max_reqs] int32
    stride_raw_r: int,
    stride_rtt: int,
    K_RAW: tl.constexpr,
    K_SEL: tl.constexpr,
    W_LOC: tl.constexpr,
    IS_BLOCK_IDX: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    """Zero-sync GPU normalization of QSA indices at `a'-1` -> physical KV pool slots `[0..cnt)`."""
    pid = tl.program_id(0)
    req = tl.load(req_idx_ptr + pid).to(tl.int64)
    if req < 0:
        return
    L_c = tl.load(seq_lens_ptr + pid).to(tl.int32)
    offs_k = tl.arange(0, K_SEL)
    out_row = phys_pool_ptr + req * K_SEL
    rtt_row = req_to_tok_ptr + req * stride_rtt

    if L_c <= 0:
        tl.store(out_row + offs_k, -1)
        tl.store(cnt_pool_ptr + req, 0)
        return

    if L_c <= K_SEL:
        valid = offs_k < L_c
        safe_pos = tl.where(valid, offs_k, 0)
        slots = tl.load(rtt_row + safe_pos, mask=valid, other=-1)
        tl.store(out_row + offs_k, tl.where(valid, slots, -1))
        tl.store(cnt_pool_ptr + req, L_c)
        return

    tail_start = L_c - W_LOC
    n_sparse_cap = K_SEL - W_LOC
    wrow = tl.load(win_rows_ptr + pid).to(tl.int64)
    raw_base = raw_idx_ptr + wrow * stride_raw_r

    offs_raw = tl.arange(0, 4096)
    if IS_BLOCK_IDX:
        blk_col = offs_raw // COMPRESS_RATIO
        sub_off = offs_raw % COMPRESS_RATIO
        in_raw = (offs_raw < K_SEL) & (blk_col < K_RAW)
        blk = tl.load(raw_base + blk_col, mask=in_raw, other=-1)
        cand_pos = tl.where(blk >= 0, blk * COMPRESS_RATIO + sub_off, -1)
        dup_sink = tl.zeros([4096], dtype=tl.int1)
    else:
        in_raw = offs_raw < K_RAW
        cand_pos = tl.load(raw_base + offs_raw, mask=in_raw, other=-1)
        s0 = tl.load(raw_base + 0, mask=0 < K_RAW, other=-2)
        s1 = tl.load(raw_base + 1, mask=1 < K_RAW, other=-2)
        s2 = tl.load(raw_base + 2, mask=2 < K_RAW, other=-2)
        dup_sink = (offs_raw >= 3) & (
            (cand_pos == s0) | (cand_pos == s1) | (cand_pos == s2)
        )

    sp_ok = (cand_pos >= 0) & (cand_pos < tail_start) & (~dup_sink)
    sp_rank = tl.cumsum(sp_ok.to(tl.int32), axis=0) - 1
    sp_keep = sp_ok & (sp_rank < n_sparse_cap)
    n_sp = tl.minimum(tl.sum(sp_ok.to(tl.int32), axis=0), n_sparse_cap)

    tl.store(out_row + offs_k, -1)
    tl.debug_barrier()
    safe_sp_pos = tl.where(sp_keep, cand_pos, 0)
    sp_phys = tl.load(rtt_row + safe_sp_pos, mask=sp_keep, other=-1)
    tl.store(out_row + tl.where(sp_keep, sp_rank, 0), sp_phys, mask=sp_keep)
    tl.debug_barrier()

    offs_w = tl.arange(0, W_LOC)
    tail_pos = tail_start + offs_w
    tail_phys = tl.load(rtt_row + tail_pos)
    tl.store(out_row + n_sp + offs_w, tail_phys)
    tl.store(cnt_pool_ptr + req, n_sp + W_LOC)


@triton.jit
def _normalize_qsa_phys_slots_5layer_kernel(
    raw_idx_5_ptr,  # [5, max_ver_rows, 2056] int32
    commit_lens_ptr,  # [bs] int32
    req_idx_ptr,  # [bs] int32/int64
    seq_lens_ptr,  # [bs] int64 (`L_c = a'`)
    req_to_tok_ptr,  # [max_reqs, stride_rtt] int32
    phys_pool_5_ptr,  # [5, max_reqs, K_SEL] int32
    cnt_pool_5_ptr,  # [5, max_reqs] int32
    stride_raw_s: int,
    stride_raw_r: int,
    stride_rtt: int,
    max_reqs: int,
    k_raw: int,
    B_VER: tl.constexpr,
    K_SEL: tl.constexpr,
    W_LOC: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    """Fused 5-layer x bs QSA physical-slot commit."""
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    req = tl.load(req_idx_ptr + pid_b).to(tl.int64)
    if req < 0:
        return
    L_c = tl.load(seq_lens_ptr + pid_b).to(tl.int32)
    offs_k = tl.arange(0, K_SEL)
    out_row = phys_pool_5_ptr + (pid_s * max_reqs + req) * K_SEL
    cnt_ptr = cnt_pool_5_ptr + pid_s * max_reqs + req
    rtt_row = req_to_tok_ptr + req * stride_rtt

    if L_c <= 0:
        tl.store(out_row + offs_k, -1)
        tl.store(cnt_ptr, 0)
        return

    if L_c <= K_SEL:
        valid = offs_k < L_c
        safe_pos = tl.where(valid, offs_k, 0)
        slots = tl.load(rtt_row + safe_pos, mask=valid, other=-1)
        tl.store(out_row + offs_k, tl.where(valid, slots, -1))
        tl.store(cnt_ptr, L_c)
        return

    tail_start = L_c - W_LOC
    n_sparse_cap = K_SEL - W_LOC
    commit_len = tl.load(commit_lens_ptr + pid_b)
    last_off = tl.minimum(tl.maximum(commit_len - 1, 0), B_VER - 1)
    wrow = pid_b * B_VER + last_off
    raw_base = raw_idx_5_ptr + pid_s * stride_raw_s + wrow * stride_raw_r

    offs_raw = tl.arange(0, 4096)
    is_blk = k_raw == 512
    if is_blk:
        blk_col = offs_raw // COMPRESS_RATIO
        sub_off = offs_raw % COMPRESS_RATIO
        in_raw = (offs_raw < K_SEL) & (blk_col < k_raw)
        blk = tl.load(raw_base + blk_col, mask=in_raw, other=-1)
        cand_pos = tl.where(blk >= 0, blk * COMPRESS_RATIO + sub_off, -1)
        dup_sink = tl.zeros([4096], dtype=tl.int1)
    else:
        in_raw = offs_raw < k_raw
        cand_pos = tl.load(raw_base + offs_raw, mask=in_raw, other=-1)
        s0 = tl.load(raw_base + 0, mask=0 < k_raw, other=-2)
        s1 = tl.load(raw_base + 1, mask=1 < k_raw, other=-2)
        s2 = tl.load(raw_base + 2, mask=2 < k_raw, other=-2)
        dup_sink = (offs_raw >= 3) & (
            (cand_pos == s0) | (cand_pos == s1) | (cand_pos == s2)
        )

    sp_ok = (cand_pos >= 0) & (cand_pos < tail_start) & (~dup_sink)
    sp_rank = tl.cumsum(sp_ok.to(tl.int32), axis=0) - 1
    sp_keep = sp_ok & (sp_rank < n_sparse_cap)
    n_sp = tl.minimum(tl.sum(sp_ok.to(tl.int32), axis=0), n_sparse_cap)

    tl.store(out_row + offs_k, -1)
    tl.debug_barrier()
    safe_sp_pos = tl.where(sp_keep, cand_pos, 0)
    sp_phys = tl.load(rtt_row + safe_sp_pos, mask=sp_keep, other=-1)
    tl.store(out_row + tl.where(sp_keep, sp_rank, 0), sp_phys, mask=sp_keep)
    tl.debug_barrier()

    offs_w = tl.arange(0, W_LOC)
    tail_pos = tail_start + offs_w
    tail_phys = tl.load(rtt_row + tail_pos)
    tl.store(out_row + n_sp + offs_w, tail_phys)
    tl.store(cnt_ptr, n_sp + W_LOC)


@triton.jit
def _stage_draft_graph_inputs_kernel(
    req_idx_ptr,  # [bs] int32/int64
    prefix_lens_ptr,  # [bs] int64 (`a`)
    mrope_delta_ptr,  # [max_reqs] int64
    h_prev_pool_ptr,  # [max_reqs, D] bf16
    aux_pool_ptr,  # [max_reqs, 5, D] bf16
    bnd34_pool_ptr,  # [max_reqs, 3, D] bf16
    bnd38_pool_ptr,  # [max_reqs, 3, D] bf16
    bnd_val_pool_ptr,  # [max_reqs, 3] bool
    qsa_phys_pool_ptr,  # [5, max_reqs, K_SEL] int32
    qsa_cnt_pool_ptr,  # [5, max_reqs] int32
    anc_pos_out_ptr,  # [bs] int64
    valid_prev_out_ptr,  # [bs] bool
    h_prev_out_ptr,  # [bs, D] bf16
    aux_out_ptr,  # [bs, 5, D] bf16
    bnd34_out_ptr,  # [bs, 3, D] bf16
    bnd38_out_ptr,  # [bs, 3, D] bf16
    bnd_val_out_ptr,  # [bs, 3] bool
    qsa_sel_out_ptr,  # [5, bs, K_SEL] int32
    qsa_cnt_out_ptr,  # [5, bs] int32
    bs: int,
    max_reqs: int,
    max_bs_buf: int,
    D: tl.constexpr,
    K_SEL: tl.constexpr,
):
    """Single-launch in-graph gather of all per-request Draft inputs."""
    pid_b = tl.program_id(0)  # 0 .. bs - 1
    pid_p = tl.program_id(
        1
    )  # 0..4 = aux[0..4], 5..9 = qsa[0..4], 10 = h_prev + bnd + scalars

    raw_req = tl.load(req_idx_ptr + pid_b).to(tl.int64)
    plen = tl.load(prefix_lens_ptr + pid_b).to(tl.int64)
    is_real = (pid_b < bs) & (raw_req >= 0) & (raw_req < max_reqs) & (plen > 0)
    req = tl.where(is_real, raw_req, 0)

    if pid_p < 5:
        d = tl.arange(0, D)
        av = tl.load(aux_pool_ptr + (req * 5 + pid_p) * D + d, mask=is_real, other=0.0)
        tl.store(aux_out_ptr + (pid_b * 5 + pid_p) * D + d, av)
    elif pid_p < 10:
        ql = pid_p - 5
        ks = tl.arange(0, K_SEL)
        sv = tl.load(
            qsa_phys_pool_ptr + (ql * max_reqs + req) * K_SEL + ks,
            mask=is_real,
            other=-1,
        )
        cv = tl.load(qsa_cnt_pool_ptr + ql * max_reqs + req, mask=is_real, other=0)
        tl.store(
            qsa_sel_out_ptr + (ql * max_bs_buf + pid_b) * K_SEL + ks,
            tl.where(is_real, sv, -1),
        )
        tl.store(qsa_cnt_out_ptr + ql * max_bs_buf + pid_b, tl.where(is_real, cv, 0))
    else:
        d = tl.arange(0, D)
        hv = tl.load(h_prev_pool_ptr + req * D + d, mask=is_real, other=0.0)
        tl.store(h_prev_out_ptr + pid_b * D + d, hv)

        mdelta = tl.load(mrope_delta_ptr + req, mask=is_real, other=0)
        tl.store(anc_pos_out_ptr + pid_b, tl.where(is_real, plen + mdelta, 1))
        tl.store(valid_prev_out_ptr + pid_b, is_real)

        for t in tl.static_range(3):
            b34 = tl.load(
                bnd34_pool_ptr + (req * 3 + t) * D + d, mask=is_real, other=0.0
            )
            b38 = tl.load(
                bnd38_pool_ptr + (req * 3 + t) * D + d, mask=is_real, other=0.0
            )
            bv = tl.load(bnd_val_pool_ptr + req * 3 + t, mask=is_real, other=False)
            tl.store(bnd34_out_ptr + (pid_b * 3 + t) * D + d, b34)
            tl.store(bnd38_out_ptr + (pid_b * 3 + t) * D + d, b38)
            tl.store(bnd_val_out_ptr + pid_b * 3 + t, is_real & bv)


# ============================================================================
# 5. Zero-Sync, Mixed-Batch-Exact Lossless Sparse & Full-Vocab Rejection Sampler
# ============================================================================


def _sample_categorical_from_cdf(
    probs: torch.Tensor, u_rand: torch.Tensor
) -> torch.Tensor:
    """Deterministic-RNG inverse-CDF categorical sampler over `[bs, K]` normalized probabilities."""
    K = probs.shape[-1]
    cdf = probs.cumsum(dim=-1)
    hit = (cdf > u_rand) & (probs > 0.0)
    any_hit = hit.any(dim=-1)
    first_hit = torch.where(
        hit, torch.arange(K, device=probs.device).unsqueeze(0), K
    ).amin(dim=-1)
    return torch.where(any_hit, first_hit, probs.argmax(dim=-1))


def _filter_full_vocab_row_step(
    lg_step: torch.Tensor,  # [bs, V] bf16/fp32
    temps: torch.Tensor,  # [bs] fp32
    top_ks: torch.Tensor,  # [bs] int32
    top_ps: torch.Tensor,  # [bs] fp32
    min_ps: torch.Tensor,  # [bs] fp32
    is_greedy: torch.Tensor,  # [bs] bool
    *,
    need_sort: bool,
    always_mask: bool = False,
) -> torch.Tensor:
    """Exact SGLang-compatible `[bs, V]` filtered target distribution for rare >512-support rows (1/8th memory of 3D sort)."""
    bs, V = lg_step.shape
    dev = lg_step.device
    scaled = lg_step.float() / temps.view(bs, 1).clamp_min(1.0e-5)
    p = torch.softmax(scaled - scaled.amax(dim=-1, keepdim=True), dim=-1)

    if need_sort:
        _, sidx = lg_step.sort(dim=-1, descending=True, stable=True)
        sp = p.gather(-1, sidx)
        ranks = torch.arange(V, device=dev, dtype=torch.int32).view(1, V)
        tk_eff = torch.where(top_ks > 0, top_ks, V).view(bs, 1)
        cum_p = sp.cumsum(dim=-1)
        rm_k = ranks >= tk_eff
        rm_p = (cum_p - sp) > top_ps.view(bs, 1)
        rm_mp = sp < (sp[:, :1] * min_ps.view(bs, 1))
        rm = rm_k | rm_p | rm_mp
        rm[:, 0] = False
        sp = sp.masked_fill(rm, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1.0e-20)
        p.zero_().scatter_(-1, sidx, sp)
    elif bool((min_ps > 0.0).any()):
        p_max = p.amax(dim=-1, keepdim=True)
        top1 = p.argmax(dim=-1, keepdim=True)
        rm_mp = p < (p_max * min_ps.view(bs, 1))
        rm_mp.scatter_(1, top1, False)
        p = p.masked_fill(rm_mp, 0.0)
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1.0e-20)

    if always_mask or bool(is_greedy.any()):
        top1 = lg_step.argmax(dim=-1, keepdim=True)
        one_hot = torch.zeros_like(p).scatter_(1, top1, 1.0)
        p = torch.where(is_greedy.view(bs, 1), one_hot, p)
    return p


# Explicit opt-in for benchmarking. The standard implementation stays the default.
_verify_backend = os.environ.get("SGLANG_DSPINE2_VERIFY_TOPK", "stock")
_verify_topk = None
if _verify_backend in ("flashinfer", "fused") and torch.version.cuda:
    try:
        from flashinfer.topk import top_k as _flashinfer_topk

        def _verify_topk(logits):
            return _flashinfer_topk(logits, 65, sorted=True, dsa_graph_safe=True)

    except (ImportError, OSError):
        logging.getLogger(__name__).warning(
            "FlashInfer top_k unavailable, using the DSpine tile sampler"
        )
elif _verify_backend == "torch" and torch.version.cuda:

    def _verify_topk(logits):
        return logits.topk(65, dim=-1, largest=True, sorted=True)


@triton.jit
def _sparse_verify_bound_kernel(
    values, ids, out, stride_v, stride_i, N_TILES: tl.constexpr
):
    # The old bound is max(rank 65 among tile survivors, best discarded value).
    # If a tile loses a token above global rank 65, its ninth element is in
    # the global top 64. Otherwise global rank 65 is the bound. Ties exactly
    # on the boundary are excluded by the existing strict coverage test.
    row = tl.program_id(0)
    col = tl.arange(0, 64)
    token = tl.load(ids + row * stride_i + col).to(tl.int32)
    tile = (token // 4) % N_TILES  # same interleave as the original tile kernel
    prior = (tile[:, None] == tile[None, :]) & (col[:, None] > col[None, :])
    discarded = tl.sum(prior.to(tl.int32), axis=1) >= 8
    logits = tl.load(values + row * stride_v + col)
    cutoff = tl.load(values + row * stride_v + 64)
    bound = tl.max(tl.where(discarded, logits, -float("inf")), axis=0)
    tl.store(out + row, tl.maximum(cutoff, bound))


def _reject_shortlist(tgt_ids, p_tgt, y_prop, c_ids64, q_cand, u_acc, u_bon):
    """Apply the acceptance ratio and sample the residual on a known support."""
    bs, gamma, K_cand = c_ids64.shape
    K_t = tgt_ids.shape[-1]
    p_y = (
        p_tgt[:, :gamma, :] * (tgt_ids[:, :gamma, :] == y_prop.unsqueeze(-1)).float()
    ).sum(dim=-1)
    q_y = (q_cand * (c_ids64 == y_prop.unsqueeze(-1)).float()).sum(dim=-1)

    acc_ok = u_acc < (p_y / q_y.clamp_min(1.0e-20)).clamp_max(1.0)
    accept_len = acc_ok.to(torch.int32).cumprod(dim=1).sum(dim=1).to(torch.int32)

    s_b = accept_len.to(torch.int64)
    p_b = p_tgt.gather(1, s_b.view(bs, 1, 1).expand(bs, 1, K_t)).squeeze(1)
    ids_b = tgt_ids.gather(1, s_b.view(bs, 1, 1).expand(bs, 1, K_t)).squeeze(1)

    s_clamped = s_b.clamp_max(gamma - 1)
    c_b = c_ids64.gather(1, s_clamped.view(bs, 1, 1).expand(bs, 1, K_cand)).squeeze(1)
    q_b = q_cand.gather(1, s_clamped.view(bs, 1, 1).expand(bs, 1, K_cand)).squeeze(1)

    # Do not let the global matmul precision setting round the subtracted q.
    match = ids_b.unsqueeze(2) == c_b.unsqueeze(1)
    q_supp = torch.where(match, q_b.unsqueeze(1), 0.0).sum(-1, dtype=torch.float32)
    q_supp = torch.where((s_b < gamma).unsqueeze(1), q_supp, torch.zeros_like(q_supp))

    res_p = (p_b - q_supp).clamp_min(0.0)
    res_sum = res_p.sum(dim=-1, keepdim=True)
    res_norm = torch.where(res_sum > 1.0e-12, res_p / res_sum.clamp_min(1.0e-20), p_b)
    bon_id_order = ids_b.argsort(dim=-1)
    ids_b = ids_b.gather(1, bon_id_order)
    res_norm = res_norm.gather(1, bon_id_order)
    chosen_col = _sample_categorical_from_cdf(res_norm, u_bon)
    bonus = ids_b.gather(1, chosen_col.unsqueeze(1)).squeeze(1)
    return accept_len, bonus


def lossless_sparse_rejection_sample(
    *,
    candidates: torch.Tensor,  # [bs, B_ver=8] int64 ([x_a, y_0..y_6])
    target_logits: torch.Tensor,  # [bs * B_ver, V] bf16/fp32 (post-penalties, pre-temp)
    cand_ids: torch.Tensor,  # [bs, 7, K_cand] int32/int64
    q_cand: torch.Tensor,  # [bs, 7, K_cand] fp32
    temps: torch.Tensor,  # [bs] fp32
    top_ks: torch.Tensor,  # [bs] int32
    top_ps: torch.Tensor,  # [bs] fp32
    is_greedy: torch.Tensor,  # [bs] bool
    max_req_top_k: int,  # max top_k across non-greedy requests (<=0 if any request has top_k <= 0)
    stage1_vals_buf: torch.Tensor,  # [max_rows, >= 972] fp32 scratch
    stage1_ids_buf: torch.Tensor,  # [max_rows, >= 972] int32 scratch
    min_ps: Optional[torch.Tensor] = None,  # [bs] fp32
    rng: Optional[torch.Generator] = None,
    _coins: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    _graph: Optional[torch.cuda.CUDAGraph] = None,
    _covered_out: Optional[torch.Tensor] = None,
    _joint: bool = False,
    _torch_backend: bool = False,
    _torch_simple: bool = False,
    _need_min_p: Optional[bool] = None,
    _deterministic: bool = False,
    _mask_capture=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Blockwise rejection sampling with a certified shortlist and dense fallback."""
    bs, B_ver = candidates.shape
    gamma = B_ver - 1
    V = target_logits.shape[-1]
    dev = candidates.device
    if min_ps is None:
        min_ps = torch.zeros_like(temps)
        _need_min_p = False
    if _joint and _need_min_p is None:
        # Only direct eager callers lack SamplingBatchInfo's host flag.
        _need_min_p = bool((min_ps > 0).any())

    N_ver = bs * B_ver
    # The tile kernels advance one row per verification position. A 3-D
    # [bs, width, vocab] input would use a stride that is width times too large.
    if target_logits.ndim != 2 or target_logits.shape[0] != N_ver or V == 0:
        raise ValueError("target_logits must have shape [bs * width, vocab]")
    if target_logits.stride(1) != 1:
        target_logits = target_logits.contiguous()
    BLOCK_V = 1024
    TOP_T = 8
    N_TILES = (V + BLOCK_V - 1) // BLOCK_V  # 243 -> 1944 candidates for V=248320

    bounded_512 = 0 < max_req_top_k <= 512
    desired_k_t = (
        min(512, max(64, triton.next_power_of_2(max_req_top_k))) if bounded_512 else 512
    )
    max_shortlist = N_TILES * TOP_T
    K_t = min(desired_k_t, V, max_shortlist - 1) if V > TOP_T else 0

    # A large/unbounded k in a mixed batch must not silently change the
    # tie policy of the other requests. Only a bounded homogeneous layout
    # may enter the fast sampler; otherwise use the same dense joint law.
    # FlashInfer's min-p mode first renormalizes top-p, then top-k for the
    # entire batch. The shortlist cannot reproduce these FP32 boundaries.
    # A mask also needs the actual target probabilities before rejection.
    if (
        _mask_capture is not None
        or _torch_backend
        or (_joint and _need_min_p)
        or (
            _joint
            and not (
                0 < max_req_top_k <= 64
                and K_t == 64
                and B_ver == 8
                and V == 248320
                and target_logits.dtype == torch.float32
                and target_logits.is_contiguous()
                and all(
                    t.device == dev and t.is_contiguous() and t.numel() == bs
                    for t in (top_ks, top_ps, temps, min_ps, is_greedy)
                )
            )
        )
    ):
        if _covered_out is not None:
            _covered_out.fill_(False)
        if _coins is not None:
            u_acc, u_bon = _coins
        else:
            u_acc = torch.empty((bs, gamma), device=dev).uniform_(generator=rng)
            u_bon = torch.empty((bs, 1), device=dev).uniform_(generator=rng)
        if (
            _torch_backend
            and _mask_capture is None
            and 0 < max_req_top_k <= min(V, 512)
        ):
            # Use the native batch width and K at each step. Changing them
            # may change the selected IDs at a tied top-k boundary.
            from .torch_filter import torch_support

            steps = target_logits.view(bs, B_ver, V).unbind(1)
            support = [
                torch_support(
                    row, temps, top_ks, top_ps, min_ps, max_top_k=max_req_top_k
                )
                for row in steps
            ]
            ids, weights = (torch.stack(cols, 1) for cols in zip(*support))
            weights.div_(weights.sum(-1, keepdim=True))
            return _reject_shortlist(
                ids, weights, candidates[:, 1:], cand_ids.long(), q_cand, u_acc, u_bon
            )
        return _full_vocab(
            target_logits.contiguous(),
            candidates,
            temps,
            top_ks,
            top_ps,
            min_ps,
            is_greedy,
            None,
            q_cand,
            cand_ids.long(),
            candidates[:, 1:],
            u_acc,
            u_bon,
            bounded=True,
            joint=_joint,
            native_min_p=_need_min_p,
            deterministic=_deterministic,
            mask_capture=_mask_capture,
            torch_backend=_torch_backend,
            torch_simple=_torch_simple,
            torch_max_top_k=max_req_top_k if max_req_top_k > 0 else None,
        )

    global_topk = (
        _verify_topk is not None
        and 0 < max_req_top_k <= 64
        and K_t == 64
        and B_ver == 8
        and V == 248320
        and target_logits.is_cuda
        and target_logits.dtype == torch.float32
        and target_logits.is_contiguous()
    )
    fused_result = None
    if (
        _verify_backend == "fused"
        and 0 < max_req_top_k <= 64
        and K_t == 64
        and B_ver == 8
        and V == 248320
        and target_logits.is_cuda
        and target_logits.dtype == torch.float32
        and target_logits.is_contiguous()
        and target_logits.data_ptr() % 16 == 0
        and torch.version.cuda
    ):
        from .verify_cuda import dispatch

        fused_result = dispatch(
            target_logits, temps, top_ks, top_ps, min_ps, is_greedy, _joint
        )
    if fused_result is not None:
        tgt_ids, p_raw, counts, lse_full, _, _, _, joint_weights, covered = fused_result
        if not _joint:
            strict_gt = torch.arange(64, device=dev)[None, None, :] < counts[..., None]
    else:
        if global_topk:
            # LSE only. No scratch reads/writes with TOP_T=0.
            s1_v, s1_i = stage1_vals_buf, stage1_ids_buf
        elif (
            min(stage1_vals_buf.numel(), stage1_ids_buf.numel()) < N_ver * max_shortlist
        ):
            s1_v = torch.empty((N_ver, max_shortlist), device=dev, dtype=torch.float32)
            s1_i = torch.empty((N_ver, max_shortlist), device=dev, dtype=torch.int32)
        else:
            s1_v = stage1_vals_buf.view(-1)[: N_ver * max_shortlist].view(
                N_ver, max_shortlist
            )
            s1_i = stage1_ids_buf.view(-1)[: N_ver * max_shortlist].view(
                N_ver, max_shortlist
            )
        tile_lse = torch.empty((N_ver, N_TILES), device=dev, dtype=torch.float32)
        tile_rem_max = torch.empty((N_ver, N_TILES), device=dev, dtype=torch.float32)

        lg_in = (
            target_logits
            if target_logits.dtype in (torch.bfloat16, torch.float32)
            else target_logits.to(torch.bfloat16)
        )
        _vocab_tile_topk_and_lse_kernel[(N_ver, N_TILES)](
            lg_in,
            temps,
            s1_v,
            s1_i,
            tile_lse,
            tile_rem_max,
            V,
            lg_in.stride(0),
            B_VER=B_ver,
            N_TILES=N_TILES,
            BLOCK_V=BLOCK_V,
            TOP_T=0 if global_topk else TOP_T,
            num_warps=4,
        )

        lse_max = tile_lse.amax(dim=-1, keepdim=True)
        safe_lse_max = torch.where(
            torch.isfinite(lse_max), lse_max, torch.zeros_like(lse_max)
        )
        lse_full = (
            safe_lse_max
            + torch.log(
                torch.exp(tile_lse - safe_lse_max)
                .sum(dim=-1, keepdim=True)
                .clamp_min(1.0e-30)
            )
        ).view(bs, B_ver, 1)

        if K_t >= 1:
            if global_topk:
                top_v, top_i = _verify_topk(target_logits)
                m_outside = torch.empty((bs, B_ver), device=dev, dtype=torch.float32)
                _sparse_verify_bound_kernel[(N_ver,)](
                    top_v,
                    top_i,
                    m_outside,
                    top_v.stride(0),
                    top_i.stride(0),
                    N_TILES=N_TILES,
                    num_warps=4,
                )
                tgt_vals = top_v[:, :K_t].view(bs, B_ver, K_t)
                tgt_ids = top_i[:, :K_t].to(torch.int64).view(bs, B_ver, K_t)
            else:
                top_v_plus1, rel_i_plus1 = s1_v.topk(
                    K_t + 1, dim=-1, largest=True, sorted=True
                )
                s1_k_plus_1 = top_v_plus1[:, K_t].view(bs, B_ver)
                rem_global_max = tile_rem_max.amax(dim=-1).view(bs, B_ver)
                m_outside = torch.maximum(rem_global_max, s1_k_plus_1)

                tgt_vals = top_v_plus1[:, :K_t].view(bs, B_ver, K_t)
                tgt_ids = (
                    s1_i.gather(1, rel_i_plus1[:, :K_t])
                    .to(torch.int64)
                    .view(bs, B_ver, K_t)
                )

            id_order = tgt_ids.argsort(dim=-1)
            tgt_ids = tgt_ids.gather(-1, id_order)
            tgt_vals = tgt_vals.gather(-1, id_order)
            val_order = tgt_vals.argsort(dim=-1, descending=True, stable=True)
            tgt_vals = tgt_vals.gather(-1, val_order)
            tgt_ids = tgt_ids.gather(-1, val_order)

            temps_3d = temps.view(bs, 1, 1).clamp_min(1.0e-5)
            scaled = tgt_vals / temps_3d
            p_raw = torch.exp(scaled - lse_full)

            strict_gt = tgt_vals > m_outside.unsqueeze(-1)
            n_gt = strict_gt.to(torch.int32).sum(dim=-1)
            p_gt = (p_raw * strict_gt.to(torch.float32)).sum(dim=-1)
            p_out = torch.exp(
                m_outside / temps.view(bs, 1).clamp_min(1.0e-5) - lse_full.squeeze(-1)
            )

            gr_cov = is_greedy.view(bs, 1) & (n_gt >= 1)
            tk_2d = top_ks.view(bs, 1)
            tp_2d = top_ps.view(bs, 1)
            mp_2d = min_ps.view(bs, 1)
            tk_cov = (tk_2d > 0) & (tk_2d <= n_gt)
            margin = (
                (4.0e-6 + 2.4e-7 * lse_full.squeeze(-1).abs()).clamp_min(1.0e-5)
                if _joint
                else 1.0e-5
            )
            tp_cov = (n_gt >= 1) & (tp_2d < 0.999999) & (p_gt > (tp_2d + margin))
            mp_cov = (
                (n_gt >= 1)
                & (mp_2d > 0.0)
                & (p_out < (p_raw[..., 0] * mp_2d * (1.0 - margin)))
            )
            zero_tail_cov = (n_gt >= 1) & (p_out == 0.0)
            covered = (gr_cov | tk_cov | tp_cov | mp_cov | zero_tail_cov).all()

    use_joint = _joint
    if use_joint and fused_result is None:
        from .joint_filter import filter_shortlist

        joint_weights, safe_rows = filter_shortlist(
            p_raw,
            strict_gt,
            top_ks,
            top_ps,
            min_ps,
            is_greedy,
            lse_full,
            logits=tgt_vals,
            temps=temps,
            boundary=m_outside,
        )
        covered = covered & safe_rows.all()

    if K_t >= 1:
        if _covered_out is not None:
            _covered_out.copy_(covered)
        # During capture always record the shortlist computation. The device
        # predicate below selects whether to overwrite its result.
        use_shortlist = _graph is not None or bool(covered)
    else:
        use_shortlist = False

    if _coins is not None:
        u_acc, u_bon = _coins
    else:
        u_acc = torch.empty((bs, gamma), device=dev, dtype=torch.float32).uniform_(
            generator=rng
        )
        u_bon = torch.empty((bs, 1), device=dev, dtype=torch.float32).uniform_(
            generator=rng
        )
    y_prop = candidates[:, 1:]  # [bs, 7]
    c_ids64 = cand_ids.to(torch.int64)
    if use_shortlist:
        ranks = torch.arange(K_t, device=dev, dtype=torch.int32).view(1, 1, K_t)
        if use_joint:
            p_tgt = joint_weights
        else:
            tk_eff = torch.where(top_ks > 0, top_ks, K_t + 1).view(bs, 1, 1)
            cum_p = p_raw.cumsum(dim=-1)
            rm_k = ranks >= tk_eff
            rm_p = (cum_p - p_raw) > top_ps.view(bs, 1, 1)
            rm_mp = p_raw < (p_raw[..., :1] * min_ps.view(bs, 1, 1))
            rm = rm_k | rm_p | rm_mp | (~strict_gt)
            rm[..., 0] = False

            p_tgt = p_raw.masked_fill(rm, 0.0)
        p_tgt = p_tgt / p_tgt.sum(dim=-1, keepdim=True).clamp_min(1.0e-20)

        gr_m = is_greedy.view(bs, 1, 1)
        one_hot0 = (ranks == 0).to(torch.float32).expand_as(p_tgt)
        p_tgt = torch.where(gr_m, one_hot0, p_tgt)

        accept_len, bonus = _reject_shortlist(
            tgt_ids, p_tgt, y_prop, c_ids64, q_cand, u_acc, u_bon
        )
        if _graph is not None:
            # A failed certificate invalidates the *whole batch*. Keep exactly
            # the upstream full-vocabulary fallback and reuse both RNG tensors.
            # The conditional body runs on device and overwrites both results.
            _graph.begin_capture_to_if_node(~covered)
            try:
                full_len, full_bonus = _full_vocab(
                    target_logits,
                    candidates,
                    temps,
                    top_ks,
                    top_ps,
                    min_ps,
                    is_greedy,
                    lse_full,
                    q_cand,
                    c_ids64,
                    y_prop,
                    u_acc,
                    u_bon,
                    bounded=True,
                    joint=use_joint,
                    deterministic=_deterministic,
                )
                accept_len.copy_(full_len)
                bonus.copy_(full_bonus)
            finally:
                _graph.end_capture_to_conditional_node()
        return accept_len, bonus

    return _full_vocab(
        target_logits,
        candidates,
        temps,
        top_ks,
        top_ps,
        min_ps,
        is_greedy,
        lse_full,
        q_cand,
        c_ids64,
        y_prop,
        u_acc,
        u_bon,
        bounded=False,
        joint=use_joint,
        deterministic=_deterministic,
    )


def _full_vocab(
    target_logits,
    candidates,
    temps,
    top_ks,
    top_ps,
    min_ps,
    is_greedy,
    lse_full,
    q_cand,
    c_ids64,
    y_prop,
    u_acc,
    u_bon,
    *,
    bounded,
    joint=False,
    torch_backend=False,
    torch_simple=False,
    torch_max_top_k=None,
    native_min_p=False,
    deterministic=False,
    mask_capture=None,
):
    bs, B_ver = candidates.shape
    V, gamma, K_cand = target_logits.shape[-1], B_ver - 1, c_ids64.shape[-1]
    dev = candidates.device
    # Fast Path B: Pure untruncated full-vocab temperature sampling (no top_k, no top_p < 1, no min_p > 0)
    lg_3d = target_logits.view(bs, B_ver, V)
    need_sort = bounded or joint or bool(((top_ks > 0) | (top_ps < 0.999999)).any())
    need_min_p = not need_sort and bool((min_ps > 0.0).any())

    if not need_sort and not need_min_p:
        y_lg = lg_3d[:, :gamma, :].gather(-1, y_prop.unsqueeze(-1)).squeeze(-1).float()
        p_y = torch.exp(
            y_lg / temps.view(bs, 1).clamp_min(1.0e-5) - lse_full[:, :gamma, 0]
        )
        if bool(is_greedy.any()):
            top1_ids = lg_3d[:, :gamma, :].argmax(dim=-1)
            p_y_greedy = (top1_ids == y_prop).float()
            p_y = torch.where(is_greedy.view(bs, 1), p_y_greedy, p_y)

        q_y = (q_cand * (c_ids64 == y_prop.unsqueeze(-1)).float()).sum(dim=-1)
        acc_ok = u_acc < (p_y / q_y.clamp_min(1.0e-20)).clamp_max(1.0)
        accept_len = acc_ok.to(torch.int32).cumprod(dim=1).sum(dim=1).to(torch.int32)

        s_b = accept_len.to(torch.int64)
        lg_bon = lg_3d.gather(1, s_b.view(bs, 1, 1).expand(bs, 1, V)).squeeze(1)
        lse_bon = lse_full.gather(1, s_b.view(bs, 1, 1)).squeeze(1)
        p_b = torch.exp(lg_bon.float() / temps.view(bs, 1).clamp_min(1.0e-5) - lse_bon)
        if bool(is_greedy.any()):
            top1_bon = lg_bon.argmax(dim=-1, keepdim=True)
            one_hot_b = torch.zeros_like(p_b).scatter_(1, top1_bon, 1.0)
            p_b = torch.where(is_greedy.view(bs, 1), one_hot_b, p_b)
    else:
        p_y_cols = []
        p_steps = []
        for s in range(B_ver):
            if torch_backend:
                from .torch_filter import dense_torch

                p_s = dense_torch(
                    lg_3d[:, s, :],
                    temps,
                    top_ks,
                    top_ps,
                    min_ps,
                    max_top_k=torch_max_top_k,
                    simple=torch_simple,
                )
            elif joint:
                from .joint_filter import dense_joint

                p_s = dense_joint(
                    lg_3d[:, s, :],
                    temps,
                    top_ks,
                    top_ps,
                    min_ps,
                    is_greedy,
                    need_min_p=native_min_p,
                    deterministic=deterministic,
                )
            else:
                p_s = _filter_full_vocab_row_step(
                    lg_3d[:, s, :],
                    temps,
                    top_ks,
                    top_ps,
                    min_ps,
                    is_greedy,
                    need_sort=need_sort,
                    always_mask=bounded,
                )
            if mask_capture is not None:
                mask_capture.record(p_s)
            p_steps.append(p_s)
            if s < gamma:
                p_y_cols.append(p_s.gather(1, y_prop[:, s : s + 1]).squeeze(1))
        p_y = torch.stack(p_y_cols, dim=1)
        q_y = (q_cand * (c_ids64 == y_prop.unsqueeze(-1)).float()).sum(dim=-1)
        acc_ok = u_acc < (p_y / q_y.clamp_min(1.0e-20)).clamp_max(1.0)
        accept_len = acc_ok.to(torch.int32).cumprod(dim=1).sum(dim=1).to(torch.int32)

        s_b = accept_len.to(torch.int64)
        p_b = torch.zeros((bs, V), device=dev, dtype=torch.float32)
        for s in range(B_ver):
            p_b = torch.where((s_b == s).unsqueeze(1), p_steps[s], p_b)

    s_clamped = s_b.clamp_max(gamma - 1)
    c_b = c_ids64.gather(1, s_clamped.view(bs, 1, 1).expand(bs, 1, K_cand)).squeeze(1)
    q_b = q_cand.gather(1, s_clamped.view(bs, 1, 1).expand(bs, 1, K_cand)).squeeze(1)
    q_b_active = torch.where((s_b < gamma).unsqueeze(1), q_b, torch.zeros_like(q_b))
    p_res = p_b.clone()
    p_res.scatter_add_(1, c_b, -q_b_active)
    p_res.clamp_min_(0.0)
    r_sum = p_res.sum(dim=-1, keepdim=True)
    p_res = torch.where(r_sum > 1.0e-12, p_res / r_sum.clamp_min(1.0e-20), p_b)
    bonus = _sample_categorical_from_cdf(p_res, u_bon)
    return accept_len, bonus


@triton.jit
def _commit_dflash_block_kernel(
    candidates_ptr,
    num_correct_drafts_ptr,
    bonus_tokens_ptr,
    prefix_lens_ptr,
    out_tokens_ptr,
    num_accept_tokens_out_ptr,
    new_seq_lens_out_ptr,
    candidates_row_stride,
    candidates_col_stride,
    num_correct_stride,
    bonus_stride,
    prefix_lens_stride,
    out_tokens_row_stride,
    num_accept_stride,
    new_seq_lens_stride,
    block_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    num_correct = tl.load(num_correct_drafts_ptr + row * num_correct_stride)
    bonus_token = tl.load(bonus_tokens_ptr + row * bonus_stride).to(tl.int64)
    num_accept = num_correct.to(tl.int32) + 1
    prefix_len = tl.load(prefix_lens_ptr + row * prefix_lens_stride)
    tl.store(num_accept_tokens_out_ptr + row * num_accept_stride, num_accept)
    tl.store(new_seq_lens_out_ptr + row * new_seq_lens_stride, prefix_len + num_accept)
    drafts = tl.load(
        candidates_ptr
        + row * candidates_row_stride
        + (cols + 1) * candidates_col_stride,
        mask=cols < block_size - 1,
        other=0,
    ).to(tl.int64)
    tl.store(
        out_tokens_ptr + row * out_tokens_row_stride + cols,
        tl.where(cols == num_correct, bonus_token, drafts),
        mask=cols < block_size,
    )


def commit_dflash_block(
    *,
    candidates: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    bonus_tokens: torch.Tensor,
    prefix_lens: torch.Tensor,
    out_tokens: torch.Tensor,
    num_accept_tokens_out: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
) -> None:
    """Zero-sync single-launch block commit compatible with SGLang 1.0.0."""
    batch_size, block_size = candidates.shape
    if batch_size == 0:
        return
    block = triton.next_power_of_2(block_size)
    _commit_dflash_block_kernel[(batch_size,)](
        candidates,
        num_correct_drafts,
        bonus_tokens,
        prefix_lens,
        out_tokens,
        num_accept_tokens_out,
        new_seq_lens_out,
        candidates.stride(0),
        candidates.stride(1),
        num_correct_drafts.stride(0),
        bonus_tokens.stride(0),
        prefix_lens.stride(0),
        out_tokens.stride(0),
        num_accept_tokens_out.stride(0),
        new_seq_lens_out.stride(0),
        block_size=block_size,
        BLOCK=block,
    )
