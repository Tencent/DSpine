"""Generalized CUDA-Graph & Sparse Gumbel-Max Rejection Samplers for GLM-5.3-Flash DSpine2.

Supports:
  1. `glm53_sparse_prob_rejection_sample`: Zero-sync, zero-sort, zero-cumsum 4-kernel Triton
     Gumbel-Max exact rejection sampler for pure temperature (`T > 0`, `top_k = -1`, `top_p = 1.0`,
     `min_p = 0.0`) and mixed `greedy + temperature` batches across arbitrary `vocab_size`
     (e.g. `154880`), arbitrary `block_size >= 2`, arbitrary `bs >= 1`, and `TP = 1, 2, 4, 8, 16`.
  2. `Glm53ExactSampler`: Generalized per-worker CUDA-Graph rejection sampler for truncated
     `top_k` / `top_p` / `min_p` and mixed sampling batches up to `max_bs`.
"""

from __future__ import annotations

import gc
import logging
import os
from contextlib import contextmanager
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang_dspine.qwen4.tail_and_commit import lossless_sparse_rejection_sample

logger = logging.getLogger(__name__)
_FIELDS = (
    "candidates",
    "target_logits",
    "cand_ids",
    "q_cand",
    "temps",
    "top_ks",
    "top_ps",
    "is_greedy",
    "min_ps",
)

# ============================================================================
# 1. Zero-Sync 4-Kernel Triton Gumbel-Max Sparse Prob Rejection Sampler
# ============================================================================

_STATS_BLOCK = 2048
_RESAMPLE_BLOCK = 1024
_PERSISTENT_PROB_LOG_Q_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}
_PERSISTENT_PROB_SCRATCH_CACHE: Dict[
    Tuple[int, int, int],
    Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
] = {}


def _get_persistent_prob_log_q(
    bs: int, target_vocab: int, device: torch.device
) -> torch.Tensor:
    dev_idx = -1 if device.index is None else int(device.index)
    key = (dev_idx, int(target_vocab))
    buf = _PERSISTENT_PROB_LOG_Q_CACHE.get(key)
    if buf is None or buf.shape[0] < bs or buf.device != device:
        alloc_rows = max(64, int(bs))
        buf = torch.full(
            (alloc_rows, int(target_vocab)),
            float("-inf"),
            dtype=torch.float32,
            device=device,
        )
        _PERSISTENT_PROB_LOG_Q_CACHE[key] = buf
    return buf


def _get_persistent_prob_scratch(
    bs: int, stride: int, target_vocab: int, device: torch.device
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    dev_idx = -1 if device.index is None else int(device.index)
    key = (dev_idx, int(target_vocab), int(stride))
    entry = _PERSISTENT_PROB_SCRATCH_CACHE.get(key)
    num_blocks = triton.cdiv(target_vocab, _STATS_BLOCK)
    res_blocks = triton.cdiv(target_vocab, _RESAMPLE_BLOCK)
    if entry is None or entry[4].shape[0] < bs or entry[0].device != device:
        cap_bs = max(64, int(bs))
        t_max = torch.empty(
            (cap_bs * stride, num_blocks), dtype=torch.float32, device=device
        )
        t_sumexp = torch.empty(
            (cap_bs * stride, num_blocks), dtype=torch.float32, device=device
        )
        t_top1_val = torch.empty(
            (cap_bs * stride, num_blocks), dtype=torch.float32, device=device
        )
        t_top1_id = torch.empty(
            (cap_bs * stride, num_blocks), dtype=torch.int32, device=device
        )
        rej_t_lse = torch.empty((cap_bs,), dtype=torch.float32, device=device)
        res_max = torch.empty((cap_bs, res_blocks), dtype=torch.float32, device=device)
        res_arg = torch.empty((cap_bs, res_blocks), dtype=torch.int64, device=device)
        acc_out = torch.empty((cap_bs,), dtype=torch.int32, device=device)
        bon_out = torch.empty((cap_bs,), dtype=torch.int64, device=device)
        entry = (
            t_max,
            t_sumexp,
            t_top1_val,
            t_top1_id,
            rej_t_lse,
            res_max,
            res_arg,
            acc_out,
            bon_out,
        )
        _PERSISTENT_PROB_SCRATCH_CACHE[key] = entry
    return entry


@triton.jit
def _reduce_row_lse(
    max_ptr, sumexp_ptr, row, NUM_BLOCKS: tl.constexpr, PADDED: tl.constexpr
):
    blks = tl.arange(0, PADDED)
    mk = blks < NUM_BLOCKS
    maxes = tl.load(max_ptr + row * NUM_BLOCKS + blks, mask=mk, other=float("-inf"))
    sums = tl.load(sumexp_ptr + row * NUM_BLOCKS + blks, mask=mk, other=0.0)
    g_max = tl.max(maxes, axis=0)
    safe_g = tl.where(g_max > float("-inf"), g_max, 0.0)
    tot = tl.sum(tl.where(mk, sums * tl.exp(maxes - safe_g), 0.0), axis=0)
    return tl.where(tot > 0.0, safe_g + tl.log(tot), float("-inf"))


@triton.jit
def _reduce_row_top1(
    top1_val_ptr, top1_id_ptr, row, NUM_BLOCKS: tl.constexpr, PADDED: tl.constexpr
):
    blks = tl.arange(0, PADDED)
    mk = blks < NUM_BLOCKS
    vals = tl.load(
        top1_val_ptr + row * NUM_BLOCKS + blks, mask=mk, other=float("-inf")
    )
    best_blk = tl.argmax(vals, axis=0)
    return tl.load(top1_id_ptr + row * NUM_BLOCKS + best_blk).to(tl.int64)


@triton.jit
def _glm53_target_lse_top1_kernel(
    t_max_ptr,
    t_sumexp_ptr,
    t_top1_val_ptr,
    t_top1_id_ptr,
    target_logits_ptr,
    stride_tl: int,
    temps_ptr,
    is_greedy_ptr,
    V: int,
    B_VER: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    req = row // B_VER
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mk = offs < V
    neg_inf = float("-inf")

    raw = tl.load(
        target_logits_ptr + row * stride_tl + offs,
        mask=mk,
        other=neg_inf,
    ).to(tl.float32)

    raw_max = tl.max(raw, axis=0)
    raw_arg = blk * BLOCK + tl.argmax(raw, axis=0)
    out_slot = row * NUM_BLOCKS + blk
    tl.store(t_top1_val_ptr + out_slot, raw_max)
    tl.store(t_top1_id_ptr + out_slot, tl.minimum(raw_arg, V - 1))

    gr = tl.load(is_greedy_ptr + req).to(tl.int1)
    temp = tl.load(temps_ptr + req).to(tl.float32)
    if gr | (temp <= 1.0e-5):
        tl.store(t_max_ptr + out_slot, neg_inf)
        tl.store(t_sumexp_ptr + out_slot, 0.0)
        return

    inv_t = 1.0 / tl.maximum(temp, 1.0e-5)
    scaled = tl.where(mk, raw * inv_t, neg_inf)
    s_max = tl.max(scaled, axis=0)
    safe_max = tl.where(s_max > neg_inf, s_max, 0.0)
    s_sum = tl.sum(tl.where(mk, tl.exp(scaled - safe_max), 0.0), axis=0)
    tl.store(t_max_ptr + out_slot, s_max)
    tl.store(t_sumexp_ptr + out_slot, s_sum)


@triton.jit
def _glm53_prob_rejection_kernel(
    accept_len_ptr,
    rej_t_lse_ptr,
    rej_vocab_log_q_ptr,
    candidates_ptr,
    cand_stride: int,
    t_max_ptr,
    t_sumexp_ptr,
    t_top1_val_ptr,
    t_top1_id_ptr,
    target_logits_ptr,
    stride_tl: int,
    cand_ids_ptr,
    ids_s0: int,
    ids_s1: int,
    q_cand_ptr,
    q_s0: int,
    q_s1: int,
    temps_ptr,
    is_greedy_ptr,
    u_acc_ptr,
    u_s0: int,
    V: int,
    B_VER: tl.constexpr,
    K_CAND: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    gr = tl.load(is_greedy_ptr + req).to(tl.int1)
    temp = tl.load(temps_ptr + req).to(tl.float32)
    neg_inf = float("-inf")

    if gr | (temp <= 1.0e-5):
        acc_g = tl.zeros((), tl.int32)
        ver_g = True
        for i in range(B_VER - 1):
            if ver_g:
                row_i = req * B_VER + i
                tok_i = tl.load(candidates_ptr + req * cand_stride + i + 1).to(
                    tl.int64
                )
                top1_i = _reduce_row_top1(
                    t_top1_val_ptr, t_top1_id_ptr, row_i, NUM_BLOCKS, PADDED_BLOCKS
                )
                ok_g = tok_i == top1_i
                ver_g = ok_g
                acc_g += ok_g.to(tl.int32)
        tl.store(accept_len_ptr + req, acc_g)
        tl.store(rej_t_lse_ptr + req, 0.0)
        return

    inv_t = 1.0 / tl.maximum(temp, 1.0e-5)
    offs_k = tl.arange(0, BLOCK_K)
    k_mk = offs_k < K_CAND

    accepted = tl.zeros((), tl.int32)
    verifying = True
    for i in range(B_VER - 1):
        if verifying:
            row_i = req * B_VER + i
            tok = tl.load(candidates_ptr + req * cand_stride + i + 1).to(tl.int64)
            valid_tok = (tok >= 0) & (tok < V)
            safe_tok = tl.minimum(tl.maximum(tok, 0), V - 1)
            t_lse = _reduce_row_lse(
                t_max_ptr, t_sumexp_ptr, row_i, NUM_BLOCKS, PADDED_BLOCKS
            )
            log_p = (
                tl.load(target_logits_ptr + row_i * stride_tl + safe_tok).to(
                    tl.float32
                )
                * inv_t
                - t_lse
            )

            c_ids = tl.load(
                cand_ids_ptr + req * ids_s0 + i * ids_s1 + offs_k,
                mask=k_mk,
                other=-1,
            ).to(tl.int64)
            q_vals = tl.load(
                q_cand_ptr + req * q_s0 + i * q_s1 + offs_k,
                mask=k_mk,
                other=0.0,
            ).to(tl.float32)

            q_tok = tl.sum(tl.where(k_mk & (c_ids == tok), q_vals, 0.0), axis=0)
            has_q = q_tok > 0.0
            log_q = tl.where(
                has_q, tl.log(tl.maximum(q_tok, 1.1754944e-38)), neg_inf
            )
            u = tl.maximum(
                tl.load(u_acc_ptr + req * u_s0 + i).to(tl.float32), 1.1754944e-38
            )
            ok = valid_tok & has_q & (log_p >= (tl.log(u) + log_q))
            verifying = ok
            accepted += ok.to(tl.int32)

    tl.store(accept_len_ptr + req, accepted)

    t_lse_rej = 0.0
    if accepted < (B_VER - 1):
        rej_row = req * B_VER + accepted
        t_lse_rej = _reduce_row_lse(
            t_max_ptr, t_sumexp_ptr, rej_row, NUM_BLOCKS, PADDED_BLOCKS
        )
        c_ids_r = tl.load(
            cand_ids_ptr + req * ids_s0 + accepted * ids_s1 + offs_k,
            mask=k_mk,
            other=-1,
        ).to(tl.int64)
        q_vals_r = tl.load(
            q_cand_ptr + req * q_s0 + accepted * q_s1 + offs_k,
            mask=k_mk,
            other=0.0,
        ).to(tl.float32)
        pos_q = q_vals_r > 0.0
        log_q_r = tl.where(
            pos_q, tl.log(tl.maximum(q_vals_r, 1.1754944e-38)), neg_inf
        )
        valid_c = k_mk & (c_ids_r >= 0) & (c_ids_r < V) & pos_q
        safe_c = tl.minimum(tl.maximum(c_ids_r, 0), V - 1)
        tl.store(
            rej_vocab_log_q_ptr + req * V + safe_c,
            log_q_r,
            mask=valid_c,
        )
    tl.store(rej_t_lse_ptr + req, t_lse_rej)


@triton.jit
def _glm53_gumbel_resample_kernel(
    res_max_ptr,
    res_arg_ptr,
    accept_len_ptr,
    rej_t_lse_ptr,
    rej_vocab_log_q_ptr,
    target_logits_ptr,
    stride_tl: int,
    temps_ptr,
    is_greedy_ptr,
    V: int,
    seed: int,
    B_VER: tl.constexpr,
    RES_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    gr = tl.load(is_greedy_ptr + req).to(tl.int1)
    temp = tl.load(temps_ptr + req).to(tl.float32)
    if gr | (temp <= 1.0e-5):
        return

    blk = tl.program_id(1)
    r = tl.load(accept_len_ptr + req).to(tl.int64)
    row = req * B_VER + r
    is_bonus_all = r == (B_VER - 1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mk = offs < V
    neg_inf = float("-inf")

    inv_t = 1.0 / tl.maximum(temp, 1.0e-5)
    t_scaled = (
        tl.load(
            target_logits_ptr + row * stride_tl + offs,
            mask=mk,
            other=neg_inf,
        ).to(tl.float32)
        * inv_t
    )
    if is_bonus_all:
        residual = t_scaled
    else:
        log_p = t_scaled - tl.load(rej_t_lse_ptr + req)
        log_q = tl.load(
            rej_vocab_log_q_ptr + req * V + offs,
            mask=mk,
            other=neg_inf,
        ).to(tl.float32)
        has_q = log_q > neg_inf
        p_gt_q = log_p > log_q
        safe_diff = tl.where(has_q & p_gt_q, log_q - log_p, -1.0)
        rem_q = log_p + libdevice.log1p(-tl.exp(safe_diff))
        residual = tl.where(has_q, tl.where(p_gt_q, rem_q, neg_inf), log_p)

    row_seed = (seed ^ (req.to(tl.int32) * 747796405)) & 0x7FFFFFFF
    u = tl.minimum(
        tl.maximum(tl.rand(row_seed, offs.to(tl.int32)), 1.1754944e-38), 0.99999994
    )
    gumbel = -tl.log(-tl.log(u))
    noised = tl.where(mk & (residual > neg_inf), residual + gumbel, neg_inf)
    best_loc = tl.argmax(noised, axis=0)
    best_val = tl.max(noised, axis=0)
    tl.store(res_max_ptr + req * RES_BLOCKS + blk, best_val)
    tl.store(res_arg_ptr + req * RES_BLOCKS + blk, (blk * BLOCK + best_loc).to(tl.int64))


@triton.jit
def _glm53_finalize_and_cleanup_kernel(
    bonus_ptr,
    accept_len_ptr,
    res_max_ptr,
    res_arg_ptr,
    t_top1_val_ptr,
    t_top1_id_ptr,
    rej_vocab_log_q_ptr,
    cand_ids_ptr,
    ids_s0: int,
    ids_s1: int,
    temps_ptr,
    is_greedy_ptr,
    V: int,
    B_VER: tl.constexpr,
    K_CAND: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_STATS: tl.constexpr,
    RES_BLOCKS: tl.constexpr,
    PADDED_RES: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    r = tl.load(accept_len_ptr + req).to(tl.int64)
    gr = tl.load(is_greedy_ptr + req).to(tl.int1)
    temp = tl.load(temps_ptr + req).to(tl.float32)
    neg_inf = float("-inf")

    if gr | (temp <= 1.0e-5):
        bonus_g = _reduce_row_top1(
            t_top1_val_ptr, t_top1_id_ptr, req * B_VER + r, NUM_BLOCKS, PADDED_STATS
        )
        tl.store(bonus_ptr + req, bonus_g)
        return

    if r < (B_VER - 1):
        offs_k = tl.arange(0, BLOCK_K)
        k_mk = offs_k < K_CAND
        c_ids_r = tl.load(
            cand_ids_ptr + req * ids_s0 + r * ids_s1 + offs_k,
            mask=k_mk,
            other=-1,
        ).to(tl.int64)
        valid_c = k_mk & (c_ids_r >= 0) & (c_ids_r < V)
        safe_c = tl.minimum(tl.maximum(c_ids_r, 0), V - 1)
        tl.store(
            rej_vocab_log_q_ptr + req * V + safe_c,
            neg_inf,
            mask=valid_c,
        )

    r_blks = tl.arange(0, PADDED_RES)
    r_mk = r_blks < RES_BLOCKS
    lmax = tl.load(
        res_max_ptr + req * RES_BLOCKS + r_blks,
        mask=r_mk,
        other=neg_inf,
    )
    lmax = tl.where(lmax != lmax, neg_inf, lmax)
    best_val = tl.max(lmax, axis=0)
    best_blk = tl.argmax(lmax, axis=0)
    sampled_bon = tl.load(res_arg_ptr + req * RES_BLOCKS + best_blk)
    fallback_bon = _reduce_row_top1(
        t_top1_val_ptr, t_top1_id_ptr, req * B_VER + r, NUM_BLOCKS, PADDED_STATS
    )
    tl.store(bonus_ptr + req, tl.where(best_val > neg_inf, sampled_bon, fallback_bon))


def glm53_sparse_prob_rejection_sample(
    *,
    candidates: torch.Tensor,  # [bs, B_ver] int64
    target_logits: torch.Tensor,  # [bs * B_ver, V] bf16/fp32
    cand_ids: torch.Tensor,  # [bs, B_ver - 1, K_cand] int32/int64
    q_cand: torch.Tensor,  # [bs, B_ver - 1, K_cand] fp32 (normalized probabilities)
    temps: torch.Tensor,  # [bs] fp32
    is_greedy: torch.Tensor,  # [bs] bool
    rng: Optional[torch.Generator] = None,
    step_seed: int = 20260401,
    u_acc_buf: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync exact Gumbel-Max rejection sampler for pure temperature & mixed greedy+temperature batches."""
    bs, b_ver = candidates.shape
    gamma = b_ver - 1
    v_size = int(target_logits.shape[-1])
    if not target_logits.is_cuda:
        top_ks = torch.full((bs,), -1, dtype=torch.int32, device=candidates.device)
        top_ps = torch.ones((bs,), dtype=torch.float32, device=candidates.device)
        min_ps = torch.zeros((bs,), dtype=torch.float32, device=candidates.device)
        empty_f = torch.empty((0,), dtype=torch.float32, device=candidates.device)
        empty_i = torch.empty((0,), dtype=torch.int32, device=candidates.device)
        return lossless_sparse_rejection_sample(
            candidates=candidates,
            target_logits=target_logits,
            cand_ids=cand_ids,
            q_cand=q_cand,
            temps=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            min_ps=min_ps,
            is_greedy=is_greedy,
            max_req_top_k=-1,
            stage1_vals_buf=empty_f,
            stage1_ids_buf=empty_i,
            rng=rng,
        )

    if target_logits.stride(-1) != 1:
        target_logits = target_logits.contiguous()
    if cand_ids.stride(-1) != 1:
        cand_ids = cand_ids.contiguous()
    if q_cand.stride(-1) != 1:
        q_cand = q_cand.contiguous()

    dev = candidates.device
    k_cand = int(cand_ids.shape[-1])
    block_k = triton.next_power_of_2(max(16, k_cand))
    num_blocks = triton.cdiv(v_size, _STATS_BLOCK)
    padded_stats = triton.next_power_of_2(max(16, num_blocks))
    res_blocks = triton.cdiv(v_size, _RESAMPLE_BLOCK)
    padded_res = triton.next_power_of_2(max(16, res_blocks))

    (
        t_max,
        t_sumexp,
        t_top1_val,
        t_top1_id,
        rej_t_lse,
        res_max,
        res_arg,
        acc_out,
        bon_out,
    ) = _get_persistent_prob_scratch(bs, b_ver, v_size, dev)
    rej_vocab_log_q = _get_persistent_prob_log_q(bs, v_size, dev)

    if u_acc_buf is not None and u_acc_buf.shape[0] >= bs and u_acc_buf.shape[1] >= gamma:
        u_acc = u_acc_buf[:bs, :gamma]
        u_acc.uniform_(generator=rng)
    else:
        u_acc = torch.empty((bs, gamma), device=dev, dtype=torch.float32).uniform_(
            generator=rng
        )

    _glm53_target_lse_top1_kernel[(bs * b_ver, num_blocks)](
        t_max,
        t_sumexp,
        t_top1_val,
        t_top1_id,
        target_logits,
        target_logits.stride(0),
        temps,
        is_greedy,
        v_size,
        B_VER=b_ver,
        NUM_BLOCKS=num_blocks,
        BLOCK=_STATS_BLOCK,
        num_warps=4,
    )

    _glm53_prob_rejection_kernel[(bs,)](
        acc_out,
        rej_t_lse,
        rej_vocab_log_q,
        candidates,
        candidates.stride(0),
        t_max,
        t_sumexp,
        t_top1_val,
        t_top1_id,
        target_logits,
        target_logits.stride(0),
        cand_ids,
        cand_ids.stride(0),
        cand_ids.stride(1),
        q_cand,
        q_cand.stride(0),
        q_cand.stride(1),
        temps,
        is_greedy,
        u_acc,
        u_acc.stride(0),
        v_size,
        B_VER=b_ver,
        K_CAND=k_cand,
        BLOCK_K=block_k,
        NUM_BLOCKS=num_blocks,
        PADDED_BLOCKS=padded_stats,
        num_warps=2 if block_k <= 256 else 4,
    )

    _glm53_gumbel_resample_kernel[(bs, res_blocks)](
        res_max,
        res_arg,
        acc_out,
        rej_t_lse,
        rej_vocab_log_q,
        target_logits,
        target_logits.stride(0),
        temps,
        is_greedy,
        v_size,
        int(step_seed) & 0x7FFFFFFF,
        B_VER=b_ver,
        RES_BLOCKS=res_blocks,
        BLOCK=_RESAMPLE_BLOCK,
        num_warps=4,
    )

    _glm53_finalize_and_cleanup_kernel[(bs,)](
        bon_out,
        acc_out,
        res_max,
        res_arg,
        t_top1_val,
        t_top1_id,
        rej_vocab_log_q,
        cand_ids,
        cand_ids.stride(0),
        cand_ids.stride(1),
        temps,
        is_greedy,
        v_size,
        B_VER=b_ver,
        K_CAND=k_cand,
        BLOCK_K=block_k,
        NUM_BLOCKS=num_blocks,
        PADDED_STATS=padded_stats,
        RES_BLOCKS=res_blocks,
        PADDED_RES=padded_res,
        num_warps=4,
    )
    return acc_out[:bs], bon_out[:bs]


# ============================================================================
# 2. Generalized CUDA-Graph Rejection Sampler for Truncated Top-K/Top-P/Min-P
# ============================================================================


@contextmanager
def _capture(graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream):
    was_enabled = gc.isenabled()
    try:
        if was_enabled:
            gc.disable()
        with torch.cuda.graph(graph, stream=stream):
            yield
    finally:
        if was_enabled:
            gc.enable()


def _uses_min_p(inputs: dict) -> bool:
    if not inputs.get("_joint", False):
        return False
    flag = inputs.get("_need_min_p")
    return flag if flag is not None else bool((inputs["min_ps"] > 0).any())


def _bucket_top_k(max_req_top_k: int) -> int:
    if 0 < max_req_top_k <= 512:
        return min(512, max(64, triton.next_power_of_2(max_req_top_k)))
    return 512


class _Glm53SamplingReplay:
    def __init__(self, inputs: dict) -> None:
        self.inputs = {
            k: torch.empty_like(inputs[k], memory_format=torch.contiguous_format)
            for k in _FIELDS
        }
        self.stage(inputs)
        bs, width = inputs["candidates"].shape
        dev = inputs["target_logits"].device
        self.accept_coins = torch.full(
            (bs, width - 1), 0.5, device=dev, dtype=torch.float32
        )
        self.bonus_coins = torch.full((bs, 1), 0.5, device=dev, dtype=torch.float32)
        self.covered = torch.zeros((), device=dev, dtype=torch.bool)
        self.graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))

        vals = torch.empty(0, device=dev, dtype=torch.float32)
        ids = torch.empty(0, device=dev, dtype=torch.int32)

        use_torch = inputs.get("_torch_backend", False)
        need_min_p = _uses_min_p(inputs)
        deterministic = inputs.get("_deterministic", False)
        eff_max_k = (
            inputs["max_req_top_k"]
            if use_torch
            else _bucket_top_k(int(inputs["max_req_top_k"]))
        )

        def call(graph):
            return lossless_sparse_rejection_sample(
                **self.inputs,
                stage1_vals_buf=vals,
                stage1_ids_buf=ids,
                max_req_top_k=eff_max_k,
                _torch_backend=use_torch,
                _need_min_p=need_min_p,
                _deterministic=deterministic,
                _coins=(self.accept_coins, self.bonus_coins),
                _graph=graph,
                _joint=inputs.get("_joint", False),
                _covered_out=self.covered,
            )

        with torch.cuda.stream(s):
            call(None)
            dummy = self.inputs["target_logits"].view(bs, width, -1)[:, 0, :]
            dummy.sort(dim=-1, descending=True, stable=True)
            if inputs.get("_joint", False):
                from sglang_dspine.qwen4.joint_filter import dense_joint

                dense_joint(
                    dummy,
                    self.inputs["temps"],
                    self.inputs["top_ks"],
                    self.inputs["top_ps"],
                    self.inputs["min_ps"],
                    self.inputs["is_greedy"],
                    need_min_p=need_min_p,
                    deterministic=deterministic,
                )
            s.synchronize()
            with _capture(self.graph, s):
                self.result = call(self.graph)
        torch.cuda.current_stream(dev).wait_stream(s)
        logger.info(
            "GLM-5.3 exact rejection graph ready: bs=%d width=%d max_k=%d dtype=%s",
            bs,
            width,
            eff_max_k,
            inputs["target_logits"].dtype,
        )

    def stage(self, inputs: dict) -> None:
        for k, t in self.inputs.items():
            t.copy_(inputs[k])

    def prepare(self, inputs: dict) -> None:
        self.stage(inputs)
        self.accept_coins.uniform_(generator=inputs.get("rng"))
        self.bonus_coins.uniform_(generator=inputs.get("rng"))


class Glm53ExactSampler:
    """Generalized per-worker sampling graph cache supporting arbitrary vocab, block_size, and TP."""

    def __init__(self, max_bs: int = 64, max_cached_graphs: int = 24) -> None:
        self.cache: Dict[Tuple, _Glm53SamplingReplay] = {}
        self.max_bs = max(8, int(max_bs))
        self.max_cached_graphs = max(8, int(max_cached_graphs))
        graph = getattr(torch.cuda, "CUDAGraph", None)
        self.disabled = (
            os.getenv("SGLANG_DSPINE2_SAMPLING_GRAPH", "1") != "1"
            or not torch.version.cuda
            or not callable(getattr(graph, "begin_capture_to_if_node", None))
            or not callable(getattr(graph, "end_capture_to_conditional_node", None))
        )

    def _disable(self, exc: Exception) -> None:
        self.disabled = True
        self.cache.clear()
        logger.warning(
            "Disabling GLM-5.3 DSpine2 sampling graphs for this worker: %s", exc
        )

    def __call__(self, **args):
        x = args["target_logits"]
        bs, width = args["candidates"].shape
        cand_ids = args["cand_ids"]
        max_req_tk = int(args["max_req_top_k"])
        if self.disabled or not (
            x.is_cuda
            and 1 <= bs <= self.max_bs
            and width >= 2
            and x.ndim == 2
            and x.shape[0] == width * bs
            and x.shape[1] >= 16
            and x.dtype in (torch.bfloat16, torch.float32)
            and cand_ids.ndim == 3
            and cand_ids.shape[0] == bs
            and cand_ids.shape[1] == width - 1
            and max_req_tk <= 512
            and args.get("min_ps") is not None
            and args.get("_mask_capture") is None
            and not torch.cuda.is_current_stream_capturing()
        ):
            return lossless_sparse_rejection_sample(**args)

        eff_k = (
            max_req_tk
            if args.get("_torch_backend", False)
            else _bucket_top_k(max_req_tk)
        )
        key = (
            x.device,
            args.get("_joint", False),
            _uses_min_p(args),
            args.get("_deterministic", False),
            eff_k,
            torch.cuda.current_stream(x.device).cuda_stream,
            tuple((args[k].shape, args[k].dtype) for k in _FIELDS),
        )
        obj = self.cache.get(key)
        if obj is None:
            if len(self.cache) >= self.max_cached_graphs:
                return lossless_sparse_rejection_sample(**args)
            try:
                obj = _Glm53SamplingReplay(args)
            except RuntimeError as exc:
                if torch.cuda.is_current_stream_capturing():
                    raise
                if not isinstance(
                    exc, (torch.cuda.OutOfMemoryError, NotImplementedError)
                ) and not any(
                    marker in str(exc).lower()
                    for marker in ("not supported", "out of memory")
                ):
                    raise
                self._disable(exc)
            if self.disabled or obj is None:
                return lossless_sparse_rejection_sample(**args)
            self.cache[key] = obj

        obj.prepare(args)
        try:
            obj.graph.replay()
        except RuntimeError as exc:
            if (
                not isinstance(exc, NotImplementedError)
                and "not supported" not in str(exc).lower()
            ):
                raise
            self._disable(exc)
            return lossless_sparse_rejection_sample(
                **args, _coins=(obj.accept_coins, obj.bonus_coins)
            )
        return tuple(t.clone() for t in obj.result)
