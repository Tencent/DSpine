"""Fused Triton & SM90 FP8 Tensor-Core Kernels for DeepSeek-V4.1 DSpine2 Serving.

All kernels are 100% CUDA-Graph-capture safe (zero host-device syncs, static buffer friendly)
and engineered for TP=1..8 / EP=1..8 on NVIDIA Hopper/Blackwell GPUs:
  1. `triton_dequant_v41_paged_kv`: 1-launch paged NVFP4 (`v41_fp4`, `v41_fp4_new`), FP8
     (`v41`, `v41_new`, `uniform_fp8`), and SM90 `v4` gather + dequant + validity masking.
  2. `triton_fused_kv_norm_rope_fp8`: 1-launch Draft KV RMSNorm + 160K YaRN RoPE + exact
     bitwise ceiling UE8M0 block-32 E4M3 cache quantization.
  3. `triton_shared_kv_flash_mqa_fused`: Zero-spill (`BLOCK_M=32, num_warps=8`) Flash-MQA
     fusing indirect `draft_swa_kv_pool` Window-128 gather + Global-768 + causal Block-8 +
     `attn_sink` + static Split-K + in-register Inverse YaRN RoPE.
  4. `fused_slot0_ctx_init_and_expand`: TP-sharded Rowwise-FP8 Slot-0 MTPFusion +
     SlotEmbedOnly + ContextAwareSlotInit + 4-stream mHC expansion.
  5. `fused_dsv4_qsp_spine_hop`: Zero-AllReduce Pre-MoE 2-hop Top-16 sharp soft-token
     Spine translator + Core-8192 FP8 shortlist + causal ALiBi recurrence + mHC stream lift.
  6. `tp_local_lm_head_topk_and_lse` & `execute_fused_dsv4_tail_walk`: Distributed TP
     shard-local Top-K + hoisted Single-Vocab `E` 1-Hop SwiGLU Tail walk + Rowwise-FP8
     Top-1024 candidate gather-dot & Murmur3-Gumbel stochastic/greedy selection.
  7. `fused_multi_layer_hidden_fusion_forward`, `triton_stage_static_context_direct`,
     `triton_union_l32_l36_indices`, `triton_record_verify_fused`,
     `triton_fused_hybrid_swa_commit_3stage`, `triton_fused_hybrid_swa_commit_compact_3stage`,
     and `blockwise_rejection_sparse_topk`.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
from sglang_dspine.deepseek_v4.fp8_gemm import scaled_fp8_skinny_mm
from sglang_dspine.deepseek_v4.hw_profile import get_draft_hw_profile
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

KV_HEAD_DIM = 512
_DSPINE2_MQA_SKIP = os.getenv("SGLANG_DSPINE2_MQA_SKIP", "1") == "1"
_DSPINE2_FAST_QSP = os.getenv("SGLANG_DSPINE2_FAST_QSP", "1") == "1"
WINDOW_KV_LAYERS = (37, 38, 39)
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_TABLE_CACHE: dict[torch.device, torch.Tensor] = {}


def _e2m1_table(device: torch.device) -> torch.Tensor:
    table = _E2M1_TABLE_CACHE.get(device)
    if table is None:
        table = torch.tensor(_E2M1_MAGNITUDES, dtype=torch.float32, device=device)
        _E2M1_TABLE_CACHE[device] = table
    return table


def _dequantize_e2m1_codes(codes: torch.Tensor) -> torch.Tensor:
    mags = _e2m1_table(codes.device)
    val = mags[(codes & 7).long()]
    return torch.where((codes & 8) != 0, -val, val)


def dequantize_v41_paged_kv(
    quant_k_cache: torch.Tensor,
    locs: torch.Tensor,
    page_size: int,
    layout: object,
) -> torch.Tensor:
    """Bit-exact pure-PyTorch dequantizer for SGLang V4.1 paged KV cache slots."""
    layout_name = str(getattr(layout, "value", layout)).lower()
    locs = locs.to(device=quant_k_cache.device, dtype=torch.long)
    num_tokens = locs.numel()
    if num_tokens == 0:
        return torch.empty(
            (0, KV_HEAD_DIM), dtype=torch.bfloat16, device=quant_k_cache.device
        )

    if layout_name == "uniform_fp8":
        flat = quant_k_cache.view(torch.float8_e4m3fn).reshape(-1, KV_HEAD_DIM)
        safe_locs = locs.clamp(0, max(flat.shape[0] - 1, 0))
        return flat.index_select(0, safe_locs).to(torch.bfloat16)

    pages_u8 = quant_k_cache.view(torch.uint8)
    if pages_u8.ndim > 2:
        pages_u8 = pages_u8.reshape(pages_u8.shape[0], -1)
    num_pages = pages_u8.shape[0]
    safe_locs = locs.clamp(0, max(num_pages * page_size - 1, 0))
    page_idx = safe_locs // page_size
    in_page = safe_locs % page_size

    if layout_name in ("v41", "v41_new"):
        data_bytes, scale_bytes, tile_size = 512, 16, 32
        if layout_name == "v41_new":
            tok_bytes = data_bytes + scale_bytes
            tok_view = pages_u8[:, : page_size * tok_bytes].view(
                num_pages, page_size, tok_bytes
            )
            tok_raw = tok_view[page_idx, in_page]
            data_u8 = tok_raw[:, :data_bytes].contiguous()
            scale_u8 = tok_raw[:, data_bytes : data_bytes + scale_bytes].contiguous()
        else:
            data_view = pages_u8[:, : page_size * data_bytes].view(
                num_pages, page_size, data_bytes
            )
            scale_view = pages_u8[
                :, page_size * data_bytes : page_size * (data_bytes + scale_bytes)
            ].view(num_pages, page_size, scale_bytes)
            data_u8 = data_view[page_idx, in_page].contiguous()
            scale_u8 = scale_view[page_idx, in_page].contiguous()
        vals = (
            data_u8.view(torch.float8_e4m3fn)
            .to(torch.bfloat16)
            .view(num_tokens, scale_bytes, tile_size)
        )
        scales = scale_u8.view(torch.float8_e8m0fnu).to(torch.bfloat16).unsqueeze(-1)
        return (vals * scales).reshape(num_tokens, KV_HEAD_DIM)

    if layout_name in ("v41_fp4", "v41_fp4_new"):
        data_bytes, scale_bytes, tile_size = 256, 32, 16
        if layout_name == "v41_fp4_new":
            tok_bytes = data_bytes + scale_bytes
            tok_view = pages_u8[:, : page_size * tok_bytes].view(
                num_pages, page_size, tok_bytes
            )
            tok_raw = tok_view[page_idx, in_page]
            data_u8 = tok_raw[:, :data_bytes]
            scale_u8 = tok_raw[:, data_bytes : data_bytes + scale_bytes].contiguous()
        else:
            data_view = pages_u8[:, : page_size * data_bytes].view(
                num_pages, page_size, data_bytes
            )
            scale_view = pages_u8[
                :, page_size * data_bytes : page_size * (data_bytes + scale_bytes)
            ].view(num_pages, page_size, scale_bytes)
            data_u8 = data_view[page_idx, in_page]
            scale_u8 = scale_view[page_idx, in_page].contiguous()
        codes = torch.empty(
            (num_tokens, KV_HEAD_DIM), dtype=torch.uint8, device=locs.device
        )
        codes[:, 0::2] = data_u8 & 0xF
        codes[:, 1::2] = data_u8 >> 4
        vals = _dequantize_e2m1_codes(codes).view(num_tokens, scale_bytes, tile_size)
        scales = scale_u8.view(torch.float8_e4m3fn).float().unsqueeze(-1)
        return (vals * scales).reshape(num_tokens, KV_HEAD_DIM).to(torch.bfloat16)

    if layout_name == "v4":
        nope_rope_bytes = 448 + 64 * 2
        padded_scale = 8
        data_view = pages_u8[:, : page_size * nope_rope_bytes].view(
            num_pages, page_size, nope_rope_bytes
        )
        scale_view = pages_u8[
            :,
            page_size * nope_rope_bytes : page_size * (nope_rope_bytes + padded_scale),
        ].view(num_pages, page_size, padded_scale)
        tok_raw = data_view[page_idx, in_page]
        tok_scale = scale_view[page_idx, in_page, :7]
        nope = (
            tok_raw[:, :448]
            .contiguous()
            .view(torch.float8_e4m3fn)
            .float()
            .view(num_tokens, 7, 64)
        )
        scales = torch.exp2((tok_scale.to(torch.int32) - 127).float()).unsqueeze(-1)
        nope_bf16 = (nope * scales).reshape(num_tokens, 448).to(torch.bfloat16)
        rope_bf16 = tok_raw[:, 448:576].contiguous().view(torch.bfloat16)
        return torch.cat((nope_bf16, rope_bf16), dim=-1)

    raise ValueError(f"Unsupported DeepSeek V4.1 KV cache layout: {layout_name!r}")


# ============================================================================
# 1. Single-Launch V4.1 Paged NVFP4 / FP8 KV Gather + Dequant + Mask Kernel
# ============================================================================


@triton.jit
def _dequant_v41_fp4_paged_kernel(
    pages_u8_ptr,
    pages_fp8_ptr,
    locs_ptr,
    anchor_pos_ptr,
    out_ptr,
    page_stride: tl.constexpr,
    page_size: tl.constexpr,
    num_pages,
    k_per_req: tl.constexpr,
    IS_NEW_LAYOUT: tl.constexpr,
    HAS_ANCHOR_POS: tl.constexpr,
):
    pid = tl.program_id(0)
    loc = tl.load(locs_ptr + pid).to(tl.int64)
    max_tok = num_pages * page_size

    valid = (loc >= 0) & (loc < max_tok)
    if HAS_ANCHOR_POS:
        req_i = pid // k_per_req
        apos = tl.load(anchor_pos_ptr + req_i)
        valid = valid & (apos > 0)

    offs_512 = tl.arange(0, 512)
    out_row_ptr = out_ptr + pid.to(tl.int64) * 512
    if not valid:
        tl.store(out_row_ptr + offs_512, tl.zeros([512], dtype=tl.bfloat16))
        return

    page_idx = loc // page_size
    in_page = loc - page_idx * page_size
    page_base = page_idx * page_stride

    if IS_NEW_LAYOUT:
        data_base = page_base + in_page * 288
        scale_base = data_base + 256
    else:
        data_base = page_base + in_page * 256
        scale_base = page_base + page_size * 256 + in_page * 32

    offs_b = tl.arange(0, 256)
    offs_s = tl.arange(0, 32)
    b_u8 = tl.load(pages_u8_ptr + data_base + offs_b).to(tl.int32)
    sc = tl.load(pages_fp8_ptr + scale_base + offs_s).to(tl.float32)

    low = b_u8 & 0x0F
    high = (b_u8 >> 4) & 0x0F

    m_lo = low & 0x07
    s_lo = (low & 0x08) != 0
    v_lo = tl.where(
        m_lo <= 4,
        m_lo.to(tl.float32) * 0.5,
        tl.where(m_lo == 5, 3.0, tl.where(m_lo == 6, 4.0, 6.0)),
    )
    v_lo = tl.where(s_lo, -v_lo, v_lo)

    m_hi = high & 0x07
    s_hi = (high & 0x08) != 0
    v_hi = tl.where(
        m_hi <= 4,
        m_hi.to(tl.float32) * 0.5,
        tl.where(m_hi == 5, 3.0, tl.where(m_hi == 6, 4.0, 6.0)),
    )
    v_hi = tl.where(s_hi, -v_hi, v_hi)

    sc_2d = tl.reshape(sc, [32, 1])
    v_lo_2d = tl.reshape(v_lo, [32, 8]) * sc_2d
    v_hi_2d = tl.reshape(v_hi, [32, 8]) * sc_2d
    out_vals = tl.reshape(tl.join(v_lo_2d, v_hi_2d), [512]).to(tl.bfloat16)
    tl.store(out_row_ptr + offs_512, out_vals)


@triton.jit
def _dequant_v41_fp8_paged_kernel(
    pages_u8_ptr,
    pages_fp8_ptr,
    locs_ptr,
    valid_mask_ptr,
    out_ptr,
    page_stride: tl.constexpr,
    page_size: tl.constexpr,
    num_pages,
    IS_NEW_LAYOUT: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    loc = tl.load(locs_ptr + pid).to(tl.int64)
    max_tok = num_pages * page_size
    valid = (loc >= 0) & (loc < max_tok)
    if HAS_VALID_MASK:
        vm = tl.load(valid_mask_ptr + pid).to(tl.int1)
        valid = valid & vm

    offs_512 = tl.arange(0, 512)
    out_row_ptr = out_ptr + pid.to(tl.int64) * 512
    if not valid:
        tl.store(out_row_ptr + offs_512, tl.zeros([512], dtype=tl.bfloat16))
        return

    page_idx = loc // page_size
    in_page = loc - page_idx * page_size
    page_base = page_idx * page_stride

    if IS_NEW_LAYOUT:
        data_base = page_base + in_page * 528
        scale_base = data_base + 512
    else:
        data_base = page_base + in_page * 512
        scale_base = page_base + page_size * 512 + in_page * 16

    vals = tl.load(pages_fp8_ptr + data_base + offs_512).to(tl.bfloat16).to(tl.float32)
    e_u8 = tl.load(pages_u8_ptr + scale_base + tl.arange(0, 16)).to(tl.int32)
    sc = (
        tl.where(
            (e_u8 > 0) & (e_u8 < 255),
            (e_u8 << 23).to(tl.float32, bitcast=True),
            0.0,
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    out_vals = tl.reshape(
        tl.reshape(vals, [16, 32]) * tl.reshape(sc, [16, 1]), [512]
    ).to(tl.bfloat16)
    tl.store(out_row_ptr + offs_512, out_vals)


@triton.jit
def _dequant_v4_paged_kernel(
    pages_u8_ptr,
    pages_fp8_ptr,
    locs_ptr,
    anchor_pos_ptr,
    valid_mask_ptr,
    out_ptr,
    page_stride: tl.constexpr,
    page_size: tl.constexpr,
    num_pages,
    k_per_req: tl.constexpr,
    HAS_ANCHOR_POS: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    loc = tl.load(locs_ptr + pid).to(tl.int64)
    max_tok = num_pages * page_size
    valid = (loc >= 0) & (loc < max_tok)
    if HAS_VALID_MASK:
        vm = tl.load(valid_mask_ptr + pid).to(tl.int1)
        valid = valid & vm
    elif HAS_ANCHOR_POS:
        req_i = pid // k_per_req
        apos = tl.load(anchor_pos_ptr + req_i)
        valid = valid & (apos > 0)

    offs_512 = tl.arange(0, 512)
    out_row_ptr = out_ptr + pid * 512
    if not valid:
        tl.store(out_row_ptr + offs_512, tl.zeros([512], dtype=tl.bfloat16))
        return

    page_idx = loc // page_size
    in_page = loc - page_idx * page_size
    page_base = page_idx * page_stride
    data_base = page_base + in_page * 576
    scale_base = page_base + page_size * 576 + in_page * 8

    is_nope = offs_512 < 448
    is_rope = offs_512 >= 448
    nope_f = tl.load(pages_fp8_ptr + data_base + offs_512, mask=is_nope, other=0.0).to(
        tl.float32
    )
    grp = tl.minimum(offs_512 // 64, 6)
    s_u8 = tl.load(pages_u8_ptr + scale_base + grp, mask=is_nope, other=127).to(
        tl.int32
    )
    sc = tl.math.exp2((s_u8 - 127).to(tl.float32))
    nope_bf16 = (nope_f * sc).to(tl.bfloat16)

    rope_byte_off = data_base + 448 + tl.maximum(offs_512 - 448, 0) * 2
    lo_b = tl.load(pages_u8_ptr + rope_byte_off, mask=is_rope, other=0).to(tl.uint16)
    hi_b = tl.load(pages_u8_ptr + rope_byte_off + 1, mask=is_rope, other=0).to(
        tl.uint16
    )
    rope_bf16 = (lo_b | (hi_b << 8)).to(tl.bfloat16, bitcast=True)

    tl.store(out_row_ptr + offs_512, tl.where(is_nope, nope_bf16, rope_bf16))


def triton_dequant_v41_paged_kv(
    quant_k_cache: torch.Tensor,
    locs: torch.Tensor,
    page_size: int,
    layout: object,
    *,
    anchor_positions: Optional[torch.Tensor] = None,
    k_per_req: int = 0,
    valid_mask: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-launch Triton paged KV gather + dequantization + validity masking."""
    layout_name = str(getattr(layout, "value", layout)).lower()
    num_tokens = locs.numel()
    if out is None:
        out = torch.empty(
            (num_tokens, 512), dtype=torch.bfloat16, device=quant_k_cache.device
        )
    if num_tokens == 0:
        return out

    pages_u8 = quant_k_cache.view(torch.uint8)
    if pages_u8.ndim > 2:
        pages_u8 = pages_u8.reshape(pages_u8.shape[0], -1)
    assert pages_u8.stride(1) == 1
    num_pages = int(pages_u8.shape[0])
    page_stride = int(pages_u8.stride(0))
    pages_fp8 = pages_u8.view(torch.float8_e4m3fn)
    locs_1d = locs.reshape(-1)

    if layout_name in ("v41_fp4", "v41_fp4_new"):
        has_apos = anchor_positions is not None and k_per_req > 0
        _dequant_v41_fp4_paged_kernel[(num_tokens,)](
            pages_u8,
            pages_fp8,
            locs_1d,
            anchor_positions if has_apos else locs_1d,
            out,
            page_stride=page_stride,
            page_size=int(page_size),
            num_pages=num_pages,
            k_per_req=int(k_per_req) if has_apos else 1,
            IS_NEW_LAYOUT=(layout_name == "v41_fp4_new"),
            HAS_ANCHOR_POS=has_apos,
            num_warps=4,
        )
        return out

    if layout_name in ("v41", "v41_new"):
        has_vm = valid_mask is not None
        _dequant_v41_fp8_paged_kernel[(num_tokens,)](
            pages_u8,
            pages_fp8,
            locs_1d,
            valid_mask.reshape(-1) if has_vm else locs_1d,
            out,
            page_stride=page_stride,
            page_size=int(page_size),
            num_pages=num_pages,
            IS_NEW_LAYOUT=(layout_name == "v41_new"),
            HAS_VALID_MASK=has_vm,
            num_warps=4,
        )
        return out

    if layout_name == "v4":
        has_vm = valid_mask is not None
        has_apos = (not has_vm) and (anchor_positions is not None and k_per_req > 0)
        _dequant_v4_paged_kernel[(num_tokens,)](
            pages_u8,
            pages_fp8,
            locs_1d,
            anchor_positions if has_apos else locs_1d,
            valid_mask.reshape(-1) if has_vm else locs_1d,
            out,
            page_stride=page_stride,
            page_size=int(page_size),
            num_pages=num_pages,
            k_per_req=int(k_per_req) if has_apos else 1,
            HAS_ANCHOR_POS=has_apos,
            HAS_VALID_MASK=has_vm,
            num_warps=4,
        )
        return out

    res = dequantize_v41_paged_kv(
        quant_k_cache, locs_1d.clamp_min(0), page_size, layout_name
    )
    if valid_mask is not None:
        res = res * valid_mask.reshape(-1, 1).to(res.dtype)
    elif anchor_positions is not None and k_per_req > 0:
        vis = (
            (anchor_positions > 0)[:, None] & (locs.view(-1, k_per_req) >= 0)
        ).reshape(-1, 1)
        res = res * vis.to(res.dtype)
    out.copy_(res)
    return out


# ============================================================================
# 2. Fused Draft KV RMSNorm + 160K YaRN RoPE + Bit-Exact Block-32 UE8M0 FP8
# ============================================================================

_FREQS_REAL_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def get_freqs_real_fp32(freqs_cis: torch.Tensor) -> torch.Tensor:
    """Return cached contiguous `[max_pos, 64]` float32 `(cos0, sin0, ...)` view."""
    key = (id(freqs_cis), freqs_cis.device)
    cached = _FREQS_REAL_CACHE.get(key)
    if cached is None or cached.shape[0] != freqs_cis.shape[0]:
        cached = (
            torch.view_as_real(freqs_cis)
            .float()
            .reshape(freqs_cis.shape[0], -1)
            .contiguous()
        )
        _FREQS_REAL_CACHE[key] = cached
    return cached


@triton.jit
def _fused_kv_norm_rope_fp8_kernel(
    kv_in_ptr,
    norm_w_ptr,
    freqs_real_ptr,
    positions_ptr,
    out_ptr,
    stride_in: tl.constexpr,
    max_pos,
    eps: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_512 = tl.arange(0, 512)
    x = tl.load(kv_in_ptr + pid.to(tl.int64) * stride_in + offs_512).to(tl.float32)
    w = tl.load(norm_w_ptr + offs_512).to(tl.float32)

    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 512.0) + eps)
    x = (x * rstd * w).to(tl.bfloat16).to(tl.float32)

    pos = tl.load(positions_ptr + pid).to(tl.int64)
    pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)

    offs_256 = tl.arange(0, 256)
    is_rope = offs_256 >= 224
    rope_idx = tl.maximum(offs_256 - 224, 0)
    f_base = freqs_real_ptr + pos * 64
    cos = tl.load(f_base + rope_idx * 2, mask=is_rope, other=1.0)
    sin = tl.load(f_base + rope_idx * 2 + 1, mask=is_rope, other=0.0)

    xe, xo = tl.split(tl.reshape(x, [256, 2]))
    ye = (xe * cos - xo * sin).to(tl.bfloat16).to(tl.float32)
    yo = (xe * sin + xo * cos).to(tl.bfloat16).to(tl.float32)
    x_rot = tl.reshape(tl.join(ye, yo), [16, 32])

    amax = tl.max(tl.abs(x_rot), axis=1)
    val = tl.maximum(amax, 1e-4) * (1.0 / 448.0)
    bits = val.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 255
    inc = tl.where((bits & 0x7FFFFF) != 0, 1, 0)
    scale = ((exponent + inc) << 23).to(tl.float32, bitcast=True)

    scaled = tl.clamp(x_rot / scale[:, None], -448.0, 448.0)
    rounded = scaled.to(tl.float8e4nv).to(tl.float32) * scale[:, None]
    tl.store(
        out_ptr + pid.to(tl.int64) * 512 + offs_512,
        tl.reshape(rounded, [512]).to(tl.bfloat16),
    )


def triton_fused_kv_norm_rope_fp8(
    kv_raw: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """1-launch replacement for `kv_norm` + `apply_rotary_emb` + `quantize_cache_fp8`."""
    n = kv_raw.shape[0]
    out = torch.empty((n, 512), dtype=torch.bfloat16, device=kv_raw.device)
    if n == 0:
        return out
    freqs_real = get_freqs_real_fp32(freqs_cis)
    _fused_kv_norm_rope_fp8_kernel[(n,)](
        kv_raw,
        kv_norm_weight,
        freqs_real,
        positions,
        out,
        stride_in=int(kv_raw.stride(0)),
        max_pos=int(freqs_real.shape[0]),
        eps=float(eps),
        num_warps=4,
    )
    return out


# ============================================================================
# 3. Fused Indirect-Window + Global + Causal-Block + Sink Flash-MQA + InvRoPE
# ============================================================================


@triton.jit
def _resolve_swa_locs_masked_kernel(
    req_idx_ptr,
    anchor_pos_ptr,
    req_to_tok_ptr,
    full_to_swa_map_ptr,
    out_swa_locs_ptr,
    r2t_stride_req,
    max_pos_col,
    swa_pool_size,
    rw_capacity,
    map_size,
    WIN_W: tl.constexpr,
    SWA_MODE: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(req_idx_ptr + b).to(tl.int64)
    apos = tl.load(anchor_pos_ptr + b).to(tl.int64)
    offs = tl.arange(0, WIN_W).to(tl.int64) - WIN_W
    wpos = apos + offs
    vis = (wpos >= 0) & (wpos <= max_pos_col)
    safe_pos = tl.minimum(tl.maximum(wpos, 0), max_pos_col)
    full_loc = tl.load(
        req_to_tok_ptr + req * r2t_stride_req + safe_pos, mask=vis, other=-1
    ).to(tl.int64)
    valid = vis & (full_loc >= 0)
    if SWA_MODE == 0:
        swa_loc = req * rw_capacity + (safe_pos % rw_capacity)
    elif SWA_MODE == 1:
        in_map = valid & (full_loc < map_size)
        safe_fl = tl.minimum(tl.maximum(full_loc, 0), tl.maximum(map_size - 1, 0))
        swa_loc = tl.load(full_to_swa_map_ptr + safe_fl, mask=in_map, other=-1).to(
            tl.int64
        )
        valid = in_map
    else:
        swa_loc = full_loc % swa_pool_size
    valid = valid & (swa_loc >= 0) & (swa_loc < swa_pool_size)
    out = tl.where(valid, swa_loc, -1).to(tl.int32)
    tl.store(out_swa_locs_ptr + b * WIN_W + tl.arange(0, WIN_W), out)


def triton_resolve_swa_locs_masked(
    *,
    req_pool_indices: torch.Tensor,
    anchor_positions: torch.Tensor,
    target_req_to_token: torch.Tensor,
    target_pool: object,
    swa_pool_size: int,
    window_size: int = 128,
) -> torch.Tensor:
    """Resolve `[bs, window_size]` int32 SWA physical slot indices (`-1` invalid) in 1 launch."""
    bs = int(req_pool_indices.shape[0])
    out = torch.empty(
        (bs, window_size), dtype=torch.int32, device=anchor_positions.device
    )
    if bs == 0:
        return out
    rw = getattr(target_pool, "request_window", None)
    f2s_map = getattr(target_pool, "full_to_swa_index_mapping", None)
    if rw is not None:
        swa_mode = 0
        rw_cap = int(rw.capacity)
        map_ptr = req_pool_indices
        map_sz = 1
    elif f2s_map is not None:
        swa_mode = 1
        rw_cap = 1
        map_ptr = f2s_map
        map_sz = int(f2s_map.numel())
    else:
        swa_mode = 2
        rw_cap = 1
        map_ptr = req_pool_indices
        map_sz = 1
    _resolve_swa_locs_masked_kernel[(bs,)](
        req_pool_indices,
        anchor_positions,
        target_req_to_token,
        map_ptr,
        out,
        r2t_stride_req=int(target_req_to_token.stride(0)),
        max_pos_col=int(target_req_to_token.shape[1]) - 1,
        swa_pool_size=int(swa_pool_size),
        rw_capacity=rw_cap,
        map_size=map_sz,
        WIN_W=int(window_size),
        SWA_MODE=swa_mode,
        num_warps=4,
    )
    return out


@triton.jit
def _shared_kv_flash_mqa_split_kernel(
    q_ptr,
    swa_pool_stage_ptr,
    swa_locs_or_vis_ptr,
    glob_kv_ptr,
    glob_slots_ptr,
    anchor_pos_ptr,
    draft_kv_ptr,
    sinks_ptr,
    freqs_real_ptr,
    positions_ptr,
    out_ptr,
    lse_m_ptr,
    lse_l_ptr,
    bs,
    max_pos,
    BLOCK_SIZE: tl.constexpr,
    H_LOCAL: tl.constexpr,
    WIN_W: tl.constexpr,
    GLOB_W: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    CAUSAL_BLOCK: tl.constexpr,
    USE_INDIRECT_WIN: tl.constexpr,
    GLOB_MASK_IS_BOOL: tl.constexpr,
    FUSE_INV_ROPE: tl.constexpr,
    SKIP_EMPTY: tl.constexpr = False,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_s = tl.program_id(2)

    Q_PER_ANC: tl.constexpr = BLOCK_SIZE * H_LOCAL
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    q_valid = offs_m < Q_PER_ANC
    slot_idx = offs_m // H_LOCAL
    head_idx = offs_m % H_LOCAL

    q_global_row = pid_b.to(tl.int64) * Q_PER_ANC + offs_m
    if SKIP_EMPTY:
        # No assumptions on where invalid indices occur. Atomically ruled out
        # by one CTA-wide max over the entire split. No partial O to store.
        if pid_s > 0:
            cols = (pid_s - 1) * 128 + tl.arange(0, 128)
            slots = tl.load(glob_slots_ptr + pid_b * GLOB_W + cols)
            empty = (tl.max(slots, axis=0) < 0) | (tl.load(anchor_pos_ptr + pid_b) <= 0)
            if empty:
                split_row = pid_s.to(tl.int64) * (bs * Q_PER_ANC) + q_global_row
                tl.store(lse_m_ptr + split_row, -1.0e30, mask=q_valid)
                tl.store(lse_l_ptr + split_row, 0.0, mask=q_valid)
                return

    offs_d = tl.arange(0, 512)
    q = tl.load(
        q_ptr + q_global_row[:, None] * 512 + offs_d[None, :],
        mask=q_valid[:, None],
        other=0.0,
    )

    LOG2E: tl.constexpr = 1.4426950408889634
    sm_scale_log2: tl.constexpr = 0.06375872172453284  # (512 ** -0.5) * LOG2E

    if pid_s == 0:
        sink_v = (
            tl.load(sinks_ptr + head_idx, mask=q_valid, other=0.0).to(tl.float32)
            * LOG2E
        )
        m_i = sink_v
        l_i = tl.where(q_valid, 1.0, 0.0)
    else:
        m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_o = tl.zeros([BLOCK_M, 512], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)

    if pid_s == 0:
        for w_start in range(0, WIN_W, BLOCK_N):
            col_n = w_start + offs_n
            in_w = col_n < WIN_W
            if USE_INDIRECT_WIN:
                sloc = tl.load(
                    swa_locs_or_vis_ptr + pid_b * WIN_W + col_n,
                    mask=in_w,
                    other=-1,
                ).to(tl.int64)
                k_vis = in_w & (sloc >= 0)
                safe_sloc = tl.maximum(sloc, 0)
                kv_tile = tl.load(
                    swa_pool_stage_ptr + safe_sloc[:, None] * 512 + offs_d[None, :],
                    mask=k_vis[:, None],
                    other=0.0,
                )
            else:
                vis_b = tl.load(
                    swa_locs_or_vis_ptr + pid_b * WIN_W + col_n,
                    mask=in_w,
                    other=0,
                ).to(tl.int1)
                k_vis = in_w & vis_b
                kv_tile = tl.load(
                    swa_pool_stage_ptr
                    + (pid_b.to(tl.int64) * WIN_W + col_n[:, None]) * 512
                    + offs_d[None, :],
                    mask=k_vis[:, None],
                    other=0.0,
                )

            qk = tl.dot(q, tl.trans(kv_tile)) * sm_scale_log2
            qk = tl.where(k_vis[None, :], qk, -1.0e30)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_tile)
            m_i = m_ij

        offs_b16 = tl.arange(0, 16)
        b_in = offs_b16 < BLOCK_SIZE
        bkv = tl.load(
            draft_kv_ptr
            + (pid_b.to(tl.int64) * BLOCK_SIZE + offs_b16[:, None]) * 512
            + offs_d[None, :],
            mask=b_in[:, None],
            other=0.0,
        )
        qk_b = tl.dot(q, tl.trans(bkv)) * sm_scale_log2
        if CAUSAL_BLOCK:
            b_mask = b_in[None, :] & (offs_b16[None, :] <= slot_idx[:, None])
        else:
            b_mask = b_in[None, :]
        qk_b = tl.where(b_mask, qk_b, -1.0e30)
        m_ij = tl.maximum(m_i, tl.max(qk_b, axis=1))
        p_b = tl.math.exp2(qk_b - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p_b, axis=1)
        acc_o = acc_o * alpha[:, None] + tl.dot(p_b.to(tl.bfloat16), bkv)
        m_i = m_ij

    if NUM_SPLITS == 1:
        g_begin = 0
        g_end = GLOB_W
    else:
        if pid_s == 0:
            g_begin = 0
            g_end = 0
        else:
            CHUNK_G: tl.constexpr = (GLOB_W + (NUM_SPLITS - 1) - 1) // (NUM_SPLITS - 1)
            CHUNK_G_ALIGNED: tl.constexpr = (
                (CHUNK_G + BLOCK_N - 1) // BLOCK_N
            ) * BLOCK_N
            g_begin = (pid_s - 1) * CHUNK_G_ALIGNED
            g_end = tl.minimum(GLOB_W, g_begin + CHUNK_G_ALIGNED)

    if g_end > g_begin:
        apos_b = tl.load(anchor_pos_ptr + pid_b)
        has_prev = apos_b > 0
        for g_start in range(g_begin, g_end, BLOCK_N):
            col_g = g_start + offs_n
            in_g = col_g < g_end
            if GLOB_MASK_IS_BOOL:
                gv = tl.load(
                    glob_slots_ptr + pid_b * GLOB_W + col_g, mask=in_g, other=0
                ).to(tl.int1)
                g_vis = in_g & gv
            else:
                gs = tl.load(
                    glob_slots_ptr + pid_b * GLOB_W + col_g, mask=in_g, other=-1
                )
                g_vis = in_g & has_prev & (gs >= 0)

            gkv_tile = tl.load(
                glob_kv_ptr
                + (pid_b.to(tl.int64) * GLOB_W + col_g[:, None]) * 512
                + offs_d[None, :],
                mask=g_vis[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(gkv_tile)) * sm_scale_log2
            qk = tl.where(g_vis[None, :], qk, -1.0e30)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            m_safe = tl.where(m_ij <= -1.0e29, 0.0, m_ij)
            p = tl.where(g_vis[None, :], tl.math.exp2(qk - m_safe[:, None]), 0.0)
            alpha = tl.where(m_i <= -1.0e29, 0.0, tl.math.exp2(m_i - m_safe))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), gkv_tile)
            m_i = m_ij

    if NUM_SPLITS == 1:
        inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
        o_f = acc_o * inv_l[:, None]
        if FUSE_INV_ROPE:
            tok_idx = pid_b.to(tl.int64) * BLOCK_SIZE + slot_idx
            pos = tl.load(positions_ptr + tok_idx, mask=q_valid, other=0).to(tl.int64)
            pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)
            offs_256 = tl.arange(0, 256)
            is_rope = offs_256 >= 224
            r_idx = tl.maximum(offs_256 - 224, 0)
            cos = tl.load(
                freqs_real_ptr + pos[:, None] * 64 + r_idx[None, :] * 2,
                mask=q_valid[:, None] & is_rope[None, :],
                other=1.0,
            )
            sin = tl.load(
                freqs_real_ptr + pos[:, None] * 64 + r_idx[None, :] * 2 + 1,
                mask=q_valid[:, None] & is_rope[None, :],
                other=0.0,
            )
            oe, oo = tl.split(tl.reshape(o_f, [BLOCK_M, 256, 2]))
            ye = oe * cos + oo * sin
            yo = -oe * sin + oo * cos
            o_f = tl.reshape(tl.join(ye, yo), [BLOCK_M, 512])
        tl.store(
            out_ptr + q_global_row[:, None] * 512 + offs_d[None, :],
            o_f.to(tl.bfloat16),
            mask=q_valid[:, None],
        )
    else:
        total_q = bs * Q_PER_ANC
        split_row = pid_s.to(tl.int64) * total_q + q_global_row
        tl.store(lse_m_ptr + split_row, m_i, mask=q_valid)
        tl.store(lse_l_ptr + split_row, l_i, mask=q_valid)
        tl.store(
            out_ptr + split_row[:, None] * 512 + offs_d[None, :],
            acc_o,
            mask=q_valid[:, None],
        )


@triton.jit
def _splitk_combine_and_invrope_kernel(
    part_o_ptr,
    lse_m_ptr,
    lse_l_ptr,
    freqs_real_ptr,
    positions_ptr,
    out_ptr,
    total_q,
    max_pos,
    H_LOCAL: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    FUSE_INV_ROPE: tl.constexpr,
):
    q_row = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, 512)

    m_max = tl.load(lse_m_ptr + q_row)
    for s in tl.static_range(1, NUM_SPLITS):
        ms = tl.load(lse_m_ptr + s * total_q + q_row)
        m_max = tl.maximum(m_max, ms)

    l_sum = tl.zeros([], dtype=tl.float32)
    acc = tl.zeros([512], dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        ms = tl.load(lse_m_ptr + s * total_q + q_row)
        ls = tl.load(lse_l_ptr + s * total_q + q_row)
        w = tl.where((ls > 0.0) & (ms > -1.0e29), tl.math.exp2(ms - m_max), 0.0)
        l_sum += ls * w
        po = tl.load(part_o_ptr + (s * total_q + q_row) * 512 + offs_d)
        acc += po * w

    o_f = acc / tl.maximum(l_sum, 1.0e-30)

    if FUSE_INV_ROPE:
        tok_idx = q_row // H_LOCAL
        pos = tl.load(positions_ptr + tok_idx).to(tl.int64)
        pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)
        offs_256 = tl.arange(0, 256)
        is_rope = offs_256 >= 224
        r_idx = tl.maximum(offs_256 - 224, 0)
        f_base = freqs_real_ptr + pos * 64
        cos = tl.load(f_base + r_idx * 2, mask=is_rope, other=1.0)
        sin = tl.load(f_base + r_idx * 2 + 1, mask=is_rope, other=0.0)
        oe, oo = tl.split(tl.reshape(o_f, [256, 2]))
        ye = oe * cos + oo * sin
        yo = -oe * sin + oo * cos
        o_f = tl.reshape(tl.join(ye, yo), [512])

    tl.store(out_ptr + q_row * 512 + offs_d, o_f.to(tl.bfloat16))


_SPLITK_WS_CACHE: dict[
    tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _get_splitk_workspace(device: torch.device, max_splits: int, max_q_rows: int):
    key = (device, max_splits)
    ws = _SPLITK_WS_CACHE.get(key)
    if ws is None or ws[0].shape[1] < max_q_rows:
        cap_q = max(max_q_rows, 32 * 64)
        part_o = torch.empty(
            (max_splits, cap_q, 512), dtype=torch.float32, device=device
        )
        lse_m = torch.empty((max_splits, cap_q), dtype=torch.float32, device=device)
        lse_l = torch.empty((max_splits, cap_q), dtype=torch.float32, device=device)
        ws = (part_o, lse_m, lse_l)
        _SPLITK_WS_CACHE[key] = ws
    return ws


def triton_shared_kv_flash_mqa_fused(
    query: torch.Tensor,
    *,
    swa_pool_or_win_kv: torch.Tensor,
    swa_locs_or_vis: torch.Tensor,
    use_indirect_win: bool,
    glob_kv: torch.Tensor,
    glob_slots_or_vis: torch.Tensor,
    anchor_positions: torch.Tensor,
    draft_kv: torch.Tensor,
    sinks: torch.Tensor,
    block_size: int,
    causal_block: bool,
    freqs_cis: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Indirect-Win + Global + Causal-Block + Sink Flash-MQA (+ Inverse RoPE)."""
    total_tok, h_local, _ = query.shape
    bs = total_tok // block_size
    out = torch.empty_like(query)
    if bs == 0:
        return out

    win_w = (
        int(swa_locs_or_vis.shape[-1])
        if swa_locs_or_vis.ndim == 2
        else int(swa_locs_or_vis.numel() // bs)
    )
    glob_w = int(glob_kv.shape[1])
    q_per_anc = block_size * h_local
    block_m = 32
    num_m_tiles = (q_per_anc + block_m - 1) // block_m
    fuse_inv = freqs_cis is not None and positions is not None
    freqs_real = get_freqs_real_fp32(freqs_cis) if fuse_inv else sinks
    max_pos = int(freqs_real.shape[0]) if fuse_inv else 1
    glob_is_bool = glob_slots_or_vis.dtype == torch.bool

    if bs <= 32 and glob_w > 256 and (glob_w % 128 == 0):
        num_splits = 1 + (glob_w // 128)
    else:
        num_splits = 1

    total_q = bs * q_per_anc
    if num_splits == 1:
        _shared_kv_flash_mqa_split_kernel[(bs, num_m_tiles, 1)](
            query,
            swa_pool_or_win_kv,
            swa_locs_or_vis,
            glob_kv,
            glob_slots_or_vis,
            anchor_positions,
            draft_kv,
            sinks,
            freqs_real,
            positions if fuse_inv else anchor_positions,
            out,
            sinks,
            sinks,
            bs=bs,
            max_pos=max_pos,
            BLOCK_SIZE=block_size,
            H_LOCAL=h_local,
            WIN_W=win_w,
            GLOB_W=glob_w,
            BLOCK_M=block_m,
            BLOCK_N=64,
            NUM_SPLITS=1,
            CAUSAL_BLOCK=causal_block,
            USE_INDIRECT_WIN=use_indirect_win,
            GLOB_MASK_IS_BOOL=glob_is_bool,
            FUSE_INV_ROPE=fuse_inv,
            num_warps=8,
            num_stages=2,
        )
        return out

    part_o, lse_m, lse_l = _get_splitk_workspace(query.device, num_splits, total_q)
    fast_mqa = (
        _DSPINE2_MQA_SKIP
        and query.is_contiguous()
        and query.shape[-1] == 512
        and block_size <= 32
        and not glob_is_bool
        and h_local % 4 == 0
        and glob_w == 128 * (num_splits - 1)
    )
    _shared_kv_flash_mqa_split_kernel[(bs, num_m_tiles, num_splits)](
        query,
        swa_pool_or_win_kv,
        swa_locs_or_vis,
        glob_kv,
        glob_slots_or_vis,
        anchor_positions,
        draft_kv,
        sinks,
        freqs_real,
        positions if fuse_inv else anchor_positions,
        part_o[:, :total_q, :],
        lse_m[:, :total_q],
        lse_l[:, :total_q],
        bs=bs,
        max_pos=max_pos,
        BLOCK_SIZE=block_size,
        H_LOCAL=h_local,
        WIN_W=win_w,
        GLOB_W=glob_w,
        BLOCK_M=block_m,
        BLOCK_N=64,
        NUM_SPLITS=num_splits,
        CAUSAL_BLOCK=causal_block,
        USE_INDIRECT_WIN=use_indirect_win,
        GLOB_MASK_IS_BOOL=glob_is_bool,
        FUSE_INV_ROPE=False,
        SKIP_EMPTY=fast_mqa,
        num_warps=8,
        num_stages=2,
    )
    if fast_mqa:
        from .fp8_attn import _draft_splitk_combine_4h_kernel

        _draft_splitk_combine_4h_kernel[(total_tok, h_local // 4)](
            part_o[:, :total_q, :], lse_m[:, :total_q], lse_l[:, :total_q],
            freqs_real, positions if fuse_inv else anchor_positions, out,
            total_q=total_q, max_pos=max_pos, H_LOCAL=h_local, H_PER_CTA=4,
            NUM_SPLITS=num_splits, FUSE_INV_ROPE=fuse_inv, num_warps=4,
        )
        return out
    _splitk_combine_and_invrope_kernel[(total_q,)](
        part_o[:, :total_q, :],
        lse_m[:, :total_q],
        lse_l[:, :total_q],
        freqs_real,
        positions if fuse_inv else anchor_positions,
        out,
        total_q=total_q,
        max_pos=max_pos,
        H_LOCAL=h_local,
        NUM_SPLITS=num_splits,
        FUSE_INV_ROPE=fuse_inv,
        num_warps=4,
    )
    return out


# ============================================================================
# 4. Dynamic Rowwise-FP8 GEMM Helpers & Fused Slot-0 Entry Expansion
# ============================================================================


def quantize_weight_fp8_colmajor(
    w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` weight to SM90 `_scaled_mm` `(q_w_t [K, N] fp8, w_scale_row [1, N] fp32)`."""
    wf = w.float()
    w_scale = (
        wf.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-12) * (1.0 / 448.0)
    ).to(torch.float32)
    q_w = (wf / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q_w.t(), w_scale.view(1, -1).contiguous()


@triton.jit
def _rmsnorm_dynamic_fp8_kernel(
    x_ptr,
    norm_w_ptr,
    q_out_ptr,
    scale_out_ptr,
    bf16_out_ptr,
    n_rows,
    STRIDE_X: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    eps: tl.constexpr,
    DO_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WRITE_NORM_BF16: tl.constexpr,
    SENDERS: tl.constexpr = 0,
):
    row = tl.program_id(0).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    q_base = q_out_ptr + row * D

    if row >= n_rows:
        tl.store(scale_out_ptr + row, 1.0)
        for c0 in tl.static_range(0, D, BLOCK_K):
            idx = c0 + offs_k
            m = idx < D
            tl.store(
                q_base + idx,
                tl.zeros([BLOCK_K], dtype=tl.float32).to(tl.float8e4nv),
                mask=m,
            )
        return

    source_row = row + row // SENDERS if SENDERS else row
    x_base = x_ptr + source_row * STRIDE_X
    rstd = 1.0
    if DO_NORM:
        sum_sq = tl.zeros([], dtype=tl.float32)
        for c0 in tl.static_range(0, D, BLOCK_K):
            idx = c0 + offs_k
            m = idx < D
            v = tl.load(x_base + idx, mask=m, other=0.0).to(tl.float32)
            sum_sq += tl.sum(v * v, axis=0)
        rstd = tl.math.rsqrt(sum_sq * (1.0 / D) + eps)

    amax = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, D, BLOCK_K):
        idx = c0 + offs_k
        m = idx < D
        v = tl.load(x_base + idx, mask=m, other=0.0).to(tl.float32)
        if DO_NORM:
            if HAS_WEIGHT:
                w = tl.load(norm_w_ptr + idx, mask=m, other=0.0).to(tl.float32)
                v = (v * rstd * w).to(tl.bfloat16).to(tl.float32)
            else:
                v = (v * rstd).to(tl.bfloat16).to(tl.float32)
            if WRITE_NORM_BF16:
                tl.store(bf16_out_ptr + row * D + idx, v.to(tl.bfloat16), mask=m)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))

    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    tl.store(scale_out_ptr + row, sc)

    for c0 in tl.static_range(0, D, BLOCK_K):
        idx = c0 + offs_k
        m = idx < D
        v = tl.load(x_base + idx, mask=m, other=0.0).to(tl.float32)
        if DO_NORM:
            if HAS_WEIGHT:
                w = tl.load(norm_w_ptr + idx, mask=m, other=0.0).to(tl.float32)
                v = (v * rstd * w).to(tl.bfloat16).to(tl.float32)
            else:
                v = (v * rstd).to(tl.bfloat16).to(tl.float32)
        q = tl.clamp(v * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_base + idx, q, mask=m)


def triton_rmsnorm_dynamic_fp8_quant(
    x: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1.0e-6,
    *,
    do_norm: bool = True,
    write_norm_bf16: bool = False,
    senders: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Single-launch (optional RMSNorm +) per-row dynamic FP8 quant padded to M % 16 == 0."""
    n_rows, dim = x.shape
    m_pad = max(16, ((n_rows + 15) // 16) * 16)
    q_out = torch.empty((m_pad, dim), dtype=torch.float8_e4m3fn, device=x.device)
    s_out = torch.empty((m_pad, 1), dtype=torch.float32, device=x.device)
    bf16_out = (
        torch.empty((n_rows, dim), dtype=torch.bfloat16, device=x.device)
        if (do_norm and write_norm_bf16)
        else None
    )
    if n_rows == 0:
        q_out.zero_()
        s_out.fill_(1.0)
        return q_out, s_out, bf16_out
    block_k = 512 if dim <= 512 else 1024
    n_warps = 4 if dim <= 1024 else 8
    has_w = do_norm and (norm_weight is not None)
    _rmsnorm_dynamic_fp8_kernel[(m_pad,)](
        x,
        norm_weight if has_w else x,
        q_out,
        s_out,
        bf16_out if bf16_out is not None else x,
        n_rows=n_rows,
        STRIDE_X=int(x.stride(0)),
        D=dim,
        BLOCK_K=block_k,
        eps=float(eps),
        DO_NORM=do_norm,
        HAS_WEIGHT=has_w,
        WRITE_NORM_BF16=bool(bf16_out is not None),
        SENDERS=senders,
        num_warps=n_warps,
    )
    return q_out, s_out, bf16_out


def fp8_linear_dynamic(
    x_2d: torch.Tensor,
    fp8_cache: Tuple[torch.Tensor, torch.Tensor],
    *,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1.0e-6,
    do_norm: bool = False,
) -> torch.Tensor:
    """2-launch dynamic W8A8 FP8 linear (`1` Triton norm+quant + `1` SM90 `_scaled_mm`)."""
    n_rows = x_2d.shape[0]
    q_w_t, w_scale_row = fp8_cache
    if n_rows == 0:
        return torch.empty(
            (0, q_w_t.shape[1]), dtype=torch.bfloat16, device=x_2d.device
        )
    q_x, s_x, _ = triton_rmsnorm_dynamic_fp8_quant(
        x_2d, norm_weight, eps, do_norm=do_norm, write_norm_bf16=False
    )
    out_pad = scaled_fp8_skinny_mm(
        q_x,
        q_w_t,
        scale_a=s_x,
        scale_b=w_scale_row,
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )
    return out_pad[:n_rows]


@triton.jit
def _unit_norm_concat_eh_kernel(
    x3d_ptr,
    prev_h_ptr,
    anchor_pos_ptr,
    eh_out_ptr,
    raw_rms_out_ptr,
    B: tl.constexpr,
    H: tl.constexpr,
    eps_e: tl.constexpr,
    eps_h: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    apos = tl.load(anchor_pos_ptr + b)
    has_prev = apos > 0

    sum_e2 = tl.zeros([], dtype=tl.float32)
    sum_h2 = tl.zeros([], dtype=tl.float32)
    offs_k = tl.arange(0, 1024)
    e_base = x3d_ptr + b * (B * H)
    h_base = prev_h_ptr + b * H
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        ev = tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32)
        sum_e2 += tl.sum(ev * ev, axis=0)
        hv = tl.load(h_base + idx, mask=m & has_prev, other=0.0).to(tl.float32)
        sum_h2 += tl.sum(hv * hv, axis=0)

    mean_e2 = sum_e2 * (1.0 / H)
    raw_rms = tl.math.sqrt(tl.maximum(mean_e2, 1.0e-6))
    tl.store(raw_rms_out_ptr + b, raw_rms)

    rstd_e = tl.math.rsqrt(mean_e2 + eps_e)
    rstd_h = tl.where(has_prev, tl.math.rsqrt(sum_h2 * (1.0 / H) + eps_h), 0.0)

    out_base = eh_out_ptr + b * (2 * H)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        ev = tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32) * rstd_e
        tl.store(out_base + idx, ev.to(tl.bfloat16), mask=m)
        hv = tl.load(h_base + idx, mask=m & has_prev, other=0.0).to(tl.float32) * rstd_h
        tl.store(out_base + H + idx, hv.to(tl.bfloat16), mask=m)


@triton.jit
def _assemble_slots_and_expand_streams_kernel(
    x3d_ptr,
    mtp_delta_ptr,
    anchor_pos_ptr,
    raw_rms_ptr,
    slot_embed_ptr,
    ctx_deltas_ptr,
    out_streams_ptr,
    bs,
    MTP_STRIDE: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    HC_MULT: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    apos = tl.load(anchor_pos_ptr + b)
    valid_f = tl.where(apos > 0, 1.0, 0.0)
    raw_rms = tl.load(raw_rms_ptr + b)

    offs_k = tl.arange(0, 1024)
    e_base = x3d_ptr + b * (B * H)
    m_base = mtp_delta_ptr + b * MTP_STRIDE

    sum_s0_sq = tl.zeros([], dtype=tl.float32)
    s0_out_base = out_streams_ptr + (b * B) * (HC_MULT * H)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        e0 = tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32)
        dm = tl.load(m_base + idx, mask=m, other=0.0).to(tl.float32) * valid_f
        s0_bf16 = (e0 + dm).to(tl.bfloat16)
        s0_f = s0_bf16.to(tl.float32)
        sum_s0_sq += tl.sum(s0_f * s0_f, axis=0)
        for st in tl.static_range(0, HC_MULT):
            tl.store(s0_out_base + st * H + idx, s0_bf16, mask=m)

    fused_rms = tl.math.sqrt(tl.maximum(sum_s0_sq * (1.0 / H), 1.0e-6))

    for j in tl.static_range(1, B):
        sj_in = e_base + j * H
        cj_in = ctx_deltas_ptr + ((j - 1) * bs + b) * H
        sj_out = out_streams_ptr + (b * B + j) * (HC_MULT * H)
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            xj = tl.load(sj_in + idx, mask=m, other=0.0).to(tl.float32)
            se = tl.load(
                slot_embed_ptr + idx * (B - 1) + (j - 1), mask=m, other=0.0
            ).to(tl.float32)
            cd = tl.load(cj_in + idx, mask=m, other=0.0).to(tl.float32)
            val_bf16 = (xj + fused_rms * se + raw_rms * cd).to(tl.bfloat16)
            for st in tl.static_range(0, HC_MULT):
                tl.store(sj_out + st * H + idx, val_bf16, mask=m)


@triton.jit
def _unit_norm_concat_eh_fp8_kernel(
    x3d_ptr,
    prev_h_ptr,
    anchor_pos_ptr,
    q_eh_out_ptr,
    s_eh_out_ptr,
    raw_rms_out_ptr,
    bs,
    B: tl.constexpr,
    H: tl.constexpr,
    eps_e: tl.constexpr,
    eps_h: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    offs_k = tl.arange(0, 1024)
    out_base = q_eh_out_ptr + b * (2 * H)

    if b >= bs:
        tl.store(s_eh_out_ptr + b, 1.0)
        z = tl.zeros([1024], dtype=tl.float32).to(tl.float8e4nv)
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            tl.store(out_base + idx, z, mask=m)
            tl.store(out_base + H + idx, z, mask=m)
        return

    apos = tl.load(anchor_pos_ptr + b)
    has_prev = apos > 0

    sum_e2 = tl.zeros([], dtype=tl.float32)
    sum_h2 = tl.zeros([], dtype=tl.float32)
    e_base = x3d_ptr + b * (B * H)
    h_base = prev_h_ptr + b * H
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        ev = tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32)
        sum_e2 += tl.sum(ev * ev, axis=0)
        hv = tl.load(h_base + idx, mask=m & has_prev, other=0.0).to(tl.float32)
        sum_h2 += tl.sum(hv * hv, axis=0)

    mean_e2 = sum_e2 * (1.0 / H)
    raw_rms = tl.math.sqrt(tl.maximum(mean_e2, 1.0e-6))
    tl.store(raw_rms_out_ptr + b, raw_rms)

    rstd_e = tl.math.rsqrt(mean_e2 + eps_e)
    rstd_h = tl.where(has_prev, tl.math.rsqrt(sum_h2 * (1.0 / H) + eps_h), 0.0)

    amax = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        ev = (
            (tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32) * rstd_e)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        hv = (
            (
                tl.load(h_base + idx, mask=m & has_prev, other=0.0).to(tl.float32)
                * rstd_h
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        amax = tl.maximum(amax, tl.max(tl.maximum(tl.abs(ev), tl.abs(hv)), axis=0))

    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    tl.store(s_eh_out_ptr + b, sc)

    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        ev = (
            (tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32) * rstd_e)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        hv = (
            (
                tl.load(h_base + idx, mask=m & has_prev, other=0.0).to(tl.float32)
                * rstd_h
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        tl.store(
            out_base + idx,
            tl.clamp(ev * inv_sc, -448.0, 448.0).to(tl.float8e4nv),
            mask=m,
        )
        tl.store(
            out_base + H + idx,
            tl.clamp(hv * inv_sc, -448.0, 448.0).to(tl.float8e4nv),
            mask=m,
        )


@triton.jit
def _silu_transpose_gathered_latents_kernel(
    gathered_ptr,
    latents_t_ptr,
    bs,
    H: tl.constexpr,
    RANK: tl.constexpr,
    SHARD_ROWS: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    offs_r = tl.arange(0, RANK)
    col = H + j * RANK + offs_r
    tp_idx = col // SHARD_ROWS
    in_shard = col - tp_idx * SHARD_ROWS
    v = tl.load(gathered_ptr + (tp_idx * bs + b) * SHARD_ROWS + in_shard).to(tl.float32)
    sv = (v * tl.sigmoid(v)).to(tl.bfloat16)
    tl.store(latents_t_ptr + (j * bs + b) * RANK + offs_r, sv)


@triton.jit
def _assemble_slots_and_expand_streams_tp_kernel(
    x3d_ptr,
    gathered_ptr,
    anchor_pos_ptr,
    raw_rms_ptr,
    slot_embed_ptr,
    ctx_deltas_ptr,
    out_streams_ptr,
    bs,
    SHARD_ROWS: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    HC_MULT: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    apos = tl.load(anchor_pos_ptr + b)
    valid_f = tl.where(apos > 0, 1.0, 0.0)
    raw_rms = tl.load(raw_rms_ptr + b)

    offs_k = tl.arange(0, 1024)
    e_base = x3d_ptr + b * (B * H)

    sum_s0_sq = tl.zeros([], dtype=tl.float32)
    s0_out_base = out_streams_ptr + (b * B) * (HC_MULT * H)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        e0 = tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32)
        tp_i = idx // SHARD_ROWS
        sh_i = idx - tp_i * SHARD_ROWS
        dm = (
            tl.load(
                gathered_ptr + (tp_i * bs + b) * SHARD_ROWS + sh_i, mask=m, other=0.0
            ).to(tl.float32)
            * valid_f
        )
        s0_bf16 = (e0 + dm).to(tl.bfloat16)
        s0_f = s0_bf16.to(tl.float32)
        sum_s0_sq += tl.sum(s0_f * s0_f, axis=0)
        for st in tl.static_range(0, HC_MULT):
            tl.store(s0_out_base + st * H + idx, s0_bf16, mask=m)

    fused_rms = tl.math.sqrt(tl.maximum(sum_s0_sq * (1.0 / H), 1.0e-6))

    for j in tl.static_range(1, B):
        sj_in = e_base + j * H
        cj_in = ctx_deltas_ptr + ((j - 1) * bs + b) * H
        sj_out = out_streams_ptr + (b * B + j) * (HC_MULT * H)
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            xj = tl.load(sj_in + idx, mask=m, other=0.0).to(tl.float32)
            se = tl.load(
                slot_embed_ptr + idx * (B - 1) + (j - 1), mask=m, other=0.0
            ).to(tl.float32)
            cd = tl.load(cj_in + idx, mask=m, other=0.0).to(tl.float32)
            val_bf16 = (xj + fused_rms * se + raw_rms * cd).to(tl.bfloat16)
            for st in tl.static_range(0, HC_MULT):
                tl.store(sj_out + st * H + idx, val_bf16, mask=m)


def fused_slot0_ctx_init_and_expand(
    x: torch.Tensor,
    anchor_prev_hidden: torch.Tensor,
    anchor_positions: torch.Tensor,
    *,
    w_slot0_ctx_folded: Optional[torch.Tensor] = None,
    slot0_tp_fp8_cache: Optional[
        Tuple[torch.Tensor, torch.Tensor, int, int, object]
    ] = None,
    up_bmm: torch.Tensor,
    slot_embed: torch.Tensor,
    block_size: int,
    rank: int,
    hc_mult: int,
    eps_e: float,
    eps_h: float,
) -> torch.Tensor:
    """TP-sharded Rowwise-FP8 Slot-0 fusion + ContextAwareSlotInit + 4-stream mHC expansion."""
    total_tok, hidden = x.shape
    bs = total_tok // block_size
    out_streams = torch.empty(
        (total_tok, hc_mult, hidden), dtype=x.dtype, device=x.device
    )
    if bs == 0:
        return out_streams

    raw_rms = torch.empty((bs,), dtype=torch.float32, device=x.device)

    if slot0_tp_fp8_cache is not None:
        q_w_t, w_scale_row, tp_size, shard_rows, tp_group = slot0_tp_fp8_cache
        m_pad = max(16, ((bs + 15) // 16) * 16)
        q_eh = torch.empty(
            (m_pad, 2 * hidden), dtype=torch.float8_e4m3fn, device=x.device
        )
        s_eh = torch.empty((m_pad, 1), dtype=torch.float32, device=x.device)
        _unit_norm_concat_eh_fp8_kernel[(m_pad,)](
            x,
            anchor_prev_hidden,
            anchor_positions,
            q_eh,
            s_eh,
            raw_rms,
            bs=bs,
            B=block_size,
            H=hidden,
            eps_e=float(eps_e),
            eps_h=float(eps_h),
            num_warps=8,
        )
        loc_proj = scaled_fp8_skinny_mm(
            q_eh,
            q_w_t,
            scale_a=s_eh,
            scale_b=w_scale_row,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )[:bs].contiguous()
        if tp_size > 1 and tp_group is not None:
            gathered = torch.empty(
                (tp_size * bs, shard_rows), dtype=torch.bfloat16, device=x.device
            )
            tp_group.all_gather_into_tensor(gathered, loc_proj)
        else:
            gathered = loc_proj

        latents_t = torch.empty(
            (block_size - 1, bs, rank), dtype=up_bmm.dtype, device=x.device
        )
        _silu_transpose_gathered_latents_kernel[(bs, block_size - 1)](
            gathered,
            latents_t,
            bs=bs,
            H=hidden,
            RANK=rank,
            SHARD_ROWS=shard_rows,
            num_warps=4,
        )
        ctx_deltas_t = torch.bmm(latents_t, up_bmm)
        _assemble_slots_and_expand_streams_tp_kernel[(bs,)](
            x,
            gathered,
            anchor_positions,
            raw_rms,
            slot_embed,
            ctx_deltas_t,
            out_streams,
            bs=bs,
            SHARD_ROWS=shard_rows,
            B=block_size,
            H=hidden,
            HC_MULT=hc_mult,
            num_warps=8,
        )
        return out_streams

    eh_unit = torch.empty((bs, 2 * hidden), dtype=x.dtype, device=x.device)
    _unit_norm_concat_eh_kernel[(bs,)](
        x,
        anchor_prev_hidden,
        anchor_positions,
        eh_unit,
        raw_rms,
        B=block_size,
        H=hidden,
        eps_e=float(eps_e),
        eps_h=float(eps_h),
        num_warps=8,
    )

    proj = F.linear(eh_unit, w_slot0_ctx_folded)
    mtp_delta = proj[:, :hidden]
    latents_raw = proj[:, hidden:].view(bs, block_size - 1, rank)
    latents_t = (
        F.silu(latents_raw.float()).to(up_bmm.dtype).transpose(0, 1).contiguous()
    )
    ctx_deltas_t = torch.bmm(latents_t, up_bmm)

    _assemble_slots_and_expand_streams_kernel[(bs,)](
        x,
        mtp_delta,
        anchor_positions,
        raw_rms,
        slot_embed,
        ctx_deltas_t,
        out_streams,
        bs=bs,
        MTP_STRIDE=int(mtp_delta.stride(0)),
        B=block_size,
        H=hidden,
        HC_MULT=hc_mult,
        num_warps=8,
    )
    return out_streams


# ============================================================================
# 5. Pillar 2: Fused Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine Kernels
# ============================================================================


@triton.jit
def _swiglu_split_bf16_kernel(
    gd_ptr,  # [n_rows, 2 * R] bf16
    out_act_ptr,  # [n_rows, R] bf16
    R: tl.constexpr,  # 512
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, R)
    base = gd_ptr + row * (2 * R)
    g = tl.load(base + offs).to(tl.float32)
    d = tl.load(base + R + offs).to(tl.float32)
    act = (g * tl.sigmoid(g)) * d
    tl.store(out_act_ptr + row * R + offs, act.to(tl.bfloat16))


@triton.jit
def _scaled_res_add_fp8_quant_kernel(
    hn_ptr,  # [n_rows, H] bf16
    up_ptr,  # [n_rows, H] bf16
    res_scale_ptr,  # [1] fp32
    q_out_ptr,  # [m_pad, H] float8_e4m3fn
    s_out_ptr,  # [m_pad, 1] fp32
    n_rows,
    H: tl.constexpr,  # 5120
):
    """Fuses `h_q = (hn.float() + res_scale * up.float()).to(bfloat16)` + dynamic FP8 quant into 1 launch."""
    row = tl.program_id(0).to(tl.int64)
    offs_k = tl.arange(0, 1024)
    q_base = q_out_ptr + row * H

    if row >= n_rows:
        tl.store(s_out_ptr + row, 1.0)
        z = tl.zeros([1024], dtype=tl.float32).to(tl.float8e4nv)
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            tl.store(q_base + idx, z, mask=m)
        return

    alpha = tl.load(res_scale_ptr).to(tl.float32)
    hn_base = hn_ptr + row * H
    up_base = up_ptr + row * H

    amax = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        hn = tl.load(hn_base + idx, mask=m, other=0.0).to(tl.float32)
        up = tl.load(up_base + idx, mask=m, other=0.0).to(tl.float32)
        hq = (hn + alpha * up).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(hq), axis=0))

    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    tl.store(s_out_ptr + row, sc)

    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        hn = tl.load(hn_base + idx, mask=m, other=0.0).to(tl.float32)
        up = tl.load(up_base + idx, mask=m, other=0.0).to(tl.float32)
        hq = (hn + alpha * up).to(tl.bfloat16).to(tl.float32)
        tl.store(
            q_base + idx,
            tl.clamp(hq * inv_sc, -448.0, 448.0).to(tl.float8e4nv),
            mask=m,
        )


@triton.jit
def _qsp_topm_embed_and_norm_kernel(
    anchor_ids_ptr,  # [bs] int64 (stride = ANC_STRIDE)
    top_vals_ptr,  # [bs * (B - 1), TOP_M] bf16/fp32
    top_idx_ptr,  # [bs * (B - 1), TOP_M] int64
    raw_inv_temp_ptr,  # [1] fp32
    full_embed_ptr,  # [vocab_size, H] bf16
    emb_core_ptr,  # [core_k, H] bf16
    emb_norm_w_ptr,  # [H] bf16
    en_out_ptr,  # [bs * B, H] bf16
    vocab_size,
    core_k,
    ANC_STRIDE: tl.constexpr,
    B: tl.constexpr,  # 8
    H: tl.constexpr,  # 5120
    TOP_M: tl.constexpr,  # 16
    BLOCK_D: tl.constexpr,  # 256
    EPS: tl.constexpr,  # 1e-6
):
    """
    1-launch zero-intermediate replacement for:
      - `beta = 0.5 + 11.5 * sigmoid(raw_inv_temp)`
      - `p_top = softmax(top_vals.float() * beta).to(bfloat16)`
      - `e_pred = sum_m p_top[m] * emb_core[top_idx[m]]`
      - `e_in_b = cat([E[x_a][:, None, :], e_pred], dim=1)`
      - `en_b = emb_norms[hop](e_in_b)`!
    """
    tok = tl.program_id(0).to(tl.int64)
    b = tok // B
    j = tok - b * B
    out_base = en_out_ptr + tok * H

    if j == 0:
        aid = tl.load(anchor_ids_ptr + b * ANC_STRIDE).to(tl.int64)
        aid = tl.minimum(tl.maximum(aid, 0), vocab_size - 1)
        e_base = full_embed_ptr + aid * H
        offs_k = tl.arange(0, 1024)
        sum_sq = tl.zeros([], dtype=tl.float32)
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            ev = tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32)
            sum_sq += tl.sum(ev * ev, axis=0)
        rstd = tl.math.rsqrt(sum_sq * (1.0 / H) + EPS)
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            ev = tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32)
            nw = tl.load(emb_norm_w_ptr + idx, mask=m, other=0.0).to(tl.float32)
            tl.store(out_base + idx, (ev * rstd * nw).to(tl.bfloat16), mask=m)
        return

    snd_row = b * (B - 1) + (j - 1)
    offs_m = tl.arange(0, TOP_M)
    tv = tl.load(top_vals_ptr + snd_row * TOP_M + offs_m).to(tl.float32)
    ti = tl.load(top_idx_ptr + snd_row * TOP_M + offs_m).to(tl.int64)
    ti = tl.minimum(tl.maximum(ti, 0), core_k - 1)

    raw_t = tl.load(raw_inv_temp_ptr).to(tl.float32)
    beta = 0.5 + 11.5 * tl.sigmoid(raw_t)
    sc = tv * beta
    sc_max = tl.max(sc, axis=0)
    exp_s = tl.exp(sc - sc_max)
    p_bf16 = (exp_s / tl.maximum(tl.sum(exp_s, axis=0), 1.0e-30)).to(tl.bfloat16)
    p_f32 = p_bf16.to(tl.float32)

    offs_d = tl.arange(0, BLOCK_D)
    sum_sq = tl.zeros([], dtype=tl.float32)
    # Pass 1: write unnormalized BF16 `e_pred` to `out_base` while accumulating exact `sum_sq`!
    for d0 in range(0, H, BLOCK_D):
        d_idx = d0 + offs_d
        dm = d_idx < H
        emb_tile = tl.load(
            emb_core_ptr + ti[:, None] * H + d_idx[None, :],
            mask=dm[None, :],
            other=0.0,
        ).to(tl.float32)  # [TOP_M=16, BLOCK_D=256]
        ep = tl.sum(emb_tile * p_f32[:, None], axis=0).to(tl.bfloat16)
        tl.store(out_base + d_idx, ep, mask=dm)
        ep_f = ep.to(tl.float32)
        sum_sq += tl.sum(tl.where(dm, ep_f * ep_f, 0.0), axis=0)

    rstd = tl.math.rsqrt(sum_sq * (1.0 / H) + EPS)
    offs_k = tl.arange(0, 1024)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        ep_f = tl.load(out_base + idx, mask=m, other=0.0).to(tl.float32)
        nw = tl.load(emb_norm_w_ptr + idx, mask=m, other=0.0).to(tl.float32)
        tl.store(out_base + idx, (ep_f * rstd * nw).to(tl.bfloat16), mask=m)


@triton.jit
def _qsp_minimal_spine_alibi_recur_kernel(
    q_ptr,  # [bs, B, RANK] bf16
    kv_ptr,  # [bs, B, 2 * RANK] bf16 ([K | V])
    alibi_slopes_ptr,  # [HEADS] fp32
    rec_gate_bias_ptr,  # [RANK] fp32 (used when IS_HOP1)
    u_state_ptr,  # [max_bs, B, RANK] fp32 (written at hop=0, read at hop=1)
    u_tail_out_ptr,  # [bs, B - 1, RANK] bf16 (slots 1..B-1 output to `write_projs[hop]`)
    B: tl.constexpr,
    PAD_B: tl.constexpr,
    RANK: tl.constexpr,  # 512
    HEADS: tl.constexpr,  # 8
    HDIM: tl.constexpr,  # 64
    IS_HOP1: tl.constexpr,
):
    """
    Grid: `(bs, HEADS)`!
    Computes 8-head causal ALiBi prefix attention over `0 <= j <= i < B=8` in exact FP32,
    applies recurrent gate `u_1 = sigmoid(rec_gate_biases[0]) * u_0 + msg` on `hop=1`,
    and emits `u_next[:, 1:, :]` in BF16 for `write_projs[hop]`.
    """
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)

    slope = tl.load(alibi_slopes_ptr + h).to(tl.float32)
    offs_d = tl.arange(0, HDIM)
    h_off = h * HDIM + offs_d
    offs_b = tl.arange(0, PAD_B)
    valid = offs_b < B

    q_base = q_ptr + b * (B * RANK) + offs_b[:, None] * RANK + h_off[None, :]
    kv_base = kv_ptr + b * (B * 2 * RANK) + offs_b[:, None] * (2 * RANK)

    q_mat = tl.load(q_base, mask=valid[:, None], other=0.0).to(tl.float32)  # [8, 64]
    k_mat = tl.load(kv_base + h_off[None, :], mask=valid[:, None], other=0.0).to(tl.float32)  # [8, 64]
    v_mat = tl.load(kv_base + RANK + h_off[None, :], mask=valid[:, None], other=0.0).to(tl.float32)  # [8, 64]

    scale: tl.constexpr = HDIM**-0.5
    scores = tl.dot(q_mat, tl.trans(k_mat), allow_tf32=False) * scale
    dist = offs_b[:, None] - offs_b[None, :]
    causal = (dist >= 0) & valid[None, :]
    alibi = -slope * tl.maximum(dist, 0).to(tl.float32)
    scores = tl.where(causal, scores + alibi, -1.0e30)

    m_row = tl.max(scores, axis=1)
    exp_s = tl.where(causal, tl.exp(scores - m_row[:, None]), 0.0)
    attn = exp_s / tl.maximum(tl.sum(exp_s, axis=1)[:, None], 1.0e-30)
    msg = tl.dot(attn, v_mat, allow_tf32=False)  # [8, 64] fp32

    u_ptr_bh = u_state_ptr + b * (B * RANK) + offs_b[:, None] * RANK + h_off[None, :]
    if IS_HOP1:
        u_prev = tl.load(u_ptr_bh, mask=valid[:, None], other=0.0).to(tl.float32)
        rg = tl.sigmoid(tl.load(rec_gate_bias_ptr + h_off).to(tl.float32))
        u_next = rg[None, :] * u_prev + msg
    else:
        u_next = msg
        tl.store(u_ptr_bh, u_next, mask=valid[:, None])

    is_tail = (offs_b > 0) & valid
    tail_idx = tl.maximum(offs_b - 1, 0)
    out_ptr_bh = (
        u_tail_out_ptr
        + b * ((B - 1) * RANK)
        + tail_idx[:, None] * RANK
        + h_off[None, :]
    )
    tl.store(out_ptr_bh, u_next.to(tl.bfloat16), mask=is_tail[:, None])


@triton.jit
def _qsp_rms_write_and_lift_streams_kernel(
    h_pre_ptr,  # [bs, B, H] bf16
    write_out_ptr,  # [bs, B - 1, H] bf16
    write_scale_ptr,  # [1] fp32
    streams_ptr,  # [bs * B, HC_MULT, H] bf16 (mutated in-place when LIFT_STREAMS)
    pre_mix_ptr,  # [bs * B, HC_MULT] fp32
    h_post_out_ptr,  # [bs, B, H] bf16 (written when not LIFT_STREAMS)
    B: tl.constexpr,
    H: tl.constexpr,
    HC_MULT: tl.constexpr,
    LIFT_STREAMS: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    b = tok // B
    j = tok - b * B
    offs_k = tl.arange(0, 1024)

    if j == 0:
        if not LIFT_STREAMS:
            in_b = h_pre_ptr + tok * H
            out_b = h_post_out_ptr + tok * H
            for c0 in tl.static_range(0, H, 1024):
                idx = c0 + offs_k
                m = idx < H
                tl.store(out_b + idx, tl.load(in_b + idx, mask=m, other=0.0), mask=m)
        return

    h_base = h_pre_ptr + tok * H
    sum_sq = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        hv = tl.load(h_base + idx, mask=m, other=0.0).to(tl.float32)
        sum_sq += tl.sum(hv * hv, axis=0)
    rms_h = tl.math.sqrt(tl.maximum(sum_sq * (1.0 / H), 1.0e-6))
    w_scale = tl.load(write_scale_ptr).to(tl.float32)
    eff_scale = rms_h * w_scale

    w_base = write_out_ptr + (b * (B - 1) + (j - 1)) * H
    if LIFT_STREAMS:
        denom = tl.zeros([], dtype=tl.float32)
        for st in tl.static_range(0, HC_MULT):
            denom += tl.load(pre_mix_ptr + tok * HC_MULT + st).to(tl.float32)
        # Match `(rms_h * w_scale * write_out).to(bf16).float() / max(sum(pre_mix), 1e-6)` bit-for-bit!
        inv_denom = 1.0 / tl.maximum(denom, 1.0e-6)
        s_base = streams_ptr + tok * (HC_MULT * H)
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            wv = tl.load(w_base + idx, mask=m, other=0.0).to(tl.float32)
            delta_bf16 = (eff_scale * wv).to(tl.bfloat16)
            lift = delta_bf16.to(tl.float32) * inv_denom
            for st in tl.static_range(0, HC_MULT):
                sv = tl.load(s_base + st * H + idx, mask=m, other=0.0).to(tl.float32)
                tl.store(s_base + st * H + idx, (sv + lift).to(tl.bfloat16), mask=m)
    else:
        out_b = h_post_out_ptr + tok * H
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            hv = tl.load(h_base + idx, mask=m, other=0.0).to(tl.float32)
            wv = tl.load(w_base + idx, mask=m, other=0.0).to(tl.float32)
            delta_bf16 = (eff_scale * wv).to(tl.bfloat16)
            tl.store(
                out_b + idx,
                (hv + delta_bf16.to(tl.float32)).to(tl.bfloat16),
                mask=m,
            )


@triton.jit
def _qsp_rms_write_lift_and_next_norm_kernel(
    h_pre_ptr,       # [bs, B, H] bf16
    write_out_ptr,   # [bs, B - 1, H] bf16
    write_scale_ptr, # [1] fp32
    streams_ptr,     # [bs * B, 4, H] bf16 (mutated in-place)
    pre_mix_ptr,     # [bs * B, 4] fp32
    next_norm_w_ptr, # [H] bf16
    h_next_out_ptr,  # [bs * B, H] bf16
    s_s0: tl.constexpr,
    s_s1: tl.constexpr,
    pre_s0: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEXT_EPS: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    b = tok // B
    j = tok - b * B
    offs_k = tl.arange(0, BLOCK_H)
    inv_h: tl.constexpr = 1.0 / H

    p_base = pre_mix_ptr + tok * pre_s0
    p0 = tl.load(p_base + 0).to(tl.float32)
    p1 = tl.load(p_base + 1).to(tl.float32)
    p2 = tl.load(p_base + 2).to(tl.float32)
    p3 = tl.load(p_base + 3).to(tl.float32)
    s_base = streams_ptr + tok * s_s0

    if j > 0:
        h_base = h_pre_ptr + tok * H
        sum_sq_h = tl.zeros([], dtype=tl.float32)
        for c0 in tl.static_range(0, H, BLOCK_H):
            idx = c0 + offs_k
            hv = tl.load(h_base + idx).to(tl.float32)
            sum_sq_h += tl.sum(hv * hv, axis=0)
        rms_h = tl.math.sqrt(tl.maximum(sum_sq_h * inv_h, 1.0e-6))
        eff_scale = rms_h * tl.load(write_scale_ptr).to(tl.float32)
        inv_denom = 1.0 / tl.maximum(p0 + p1 + p2 + p3, 1.0e-6)
        w_base = write_out_ptr + (b * (B - 1) + (j - 1)) * H
    else:
        eff_scale = 0.0
        inv_denom = 0.0
        w_base = h_pre_ptr

    sum_sq_c = tl.zeros([], dtype=tl.float32)
    out_base = h_next_out_ptr + tok * H
    for c0 in tl.static_range(0, H, BLOCK_H):
        idx = c0 + offs_k
        s0 = tl.load(s_base + 0 * s_s1 + idx).to(tl.float32)
        s1 = tl.load(s_base + 1 * s_s1 + idx).to(tl.float32)
        s2 = tl.load(s_base + 2 * s_s1 + idx).to(tl.float32)
        s3 = tl.load(s_base + 3 * s_s1 + idx).to(tl.float32)
        if j > 0:
            wv = tl.load(w_base + idx).to(tl.float32)
            lift = (eff_scale * wv).to(tl.bfloat16).to(tl.float32) * inv_denom
            n0 = (s0 + lift).to(tl.bfloat16)
            n1 = (s1 + lift).to(tl.bfloat16)
            n2 = (s2 + lift).to(tl.bfloat16)
            n3 = (s3 + lift).to(tl.bfloat16)
            tl.store(s_base + 0 * s_s1 + idx, n0)
            tl.store(s_base + 1 * s_s1 + idx, n1)
            tl.store(s_base + 2 * s_s1 + idx, n2)
            tl.store(s_base + 3 * s_s1 + idx, n3)
            s0 = n0.to(tl.float32)
            s1 = n1.to(tl.float32)
            s2 = n2.to(tl.float32)
            s3 = n3.to(tl.float32)
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc = tl.fma(p0, s0, acc)
        acc = tl.fma(p1, s1, acc)
        acc = tl.fma(p2, s2, acc)
        acc = tl.fma(p3, s3, acc)
        comb_bf16 = acc.to(tl.bfloat16)
        tl.store(out_base + idx, comb_bf16)
        cv = comb_bf16.to(tl.float32)
        sum_sq_c += tl.sum(cv * cv, axis=0)

    rstd = tl.math.rsqrt(sum_sq_c * inv_h + NEXT_EPS)
    for c0 in tl.static_range(0, H, BLOCK_H):
        idx = c0 + offs_k
        cv = tl.load(out_base + idx).to(tl.float32)
        nw = tl.load(next_norm_w_ptr + idx).to(tl.float32)
        tl.store(out_base + idx, (cv * rstd * nw).to(tl.bfloat16))


@triton.jit
def _fused_mhc_post_combine_kernel(
    x_ptr,          # [n_rows, H] bf16
    streams_ptr,    # [n_rows, 4, H] bf16
    post_ptr,       # [n_rows, 4] fp32
    comb_ptr,       # [n_rows, 4, 4] fp32
    pre_ptr,        # [n_rows, 4] fp32
    h_out_ptr,      # [n_rows, H] bf16
    x_s0: tl.constexpr,
    s_s0: tl.constexpr,
    s_s1: tl.constexpr,
    pre_s0: tl.constexpr,
    H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WRITE_STREAMS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)

    p_base = pre_ptr + row * pre_s0
    p0 = tl.load(p_base + 0).to(tl.float32)
    p1 = tl.load(p_base + 1).to(tl.float32)
    p2 = tl.load(p_base + 2).to(tl.float32)
    p3 = tl.load(p_base + 3).to(tl.float32)

    pm_base = post_ptr + row * 4
    pm0 = tl.load(pm_base + 0).to(tl.float32)
    pm1 = tl.load(pm_base + 1).to(tl.float32)
    pm2 = tl.load(pm_base + 2).to(tl.float32)
    pm3 = tl.load(pm_base + 3).to(tl.float32)

    cb = comb_ptr + row * 16
    c00 = tl.load(cb + 0); c01 = tl.load(cb + 1); c02 = tl.load(cb + 2); c03 = tl.load(cb + 3)
    c10 = tl.load(cb + 4); c11 = tl.load(cb + 5); c12 = tl.load(cb + 6); c13 = tl.load(cb + 7)
    c20 = tl.load(cb + 8); c21 = tl.load(cb + 9); c22 = tl.load(cb + 10); c23 = tl.load(cb + 11)
    c30 = tl.load(cb + 12); c31 = tl.load(cb + 13); c32 = tl.load(cb + 14); c33 = tl.load(cb + 15)

    x_base = x_ptr + row * x_s0
    s_base = streams_ptr + row * s_s0
    xv = tl.load(x_base + offs).to(tl.float32)
    r0 = tl.load(s_base + 0 * s_s1 + offs).to(tl.float32)
    r1 = tl.load(s_base + 1 * s_s1 + offs).to(tl.float32)
    r2 = tl.load(s_base + 2 * s_s1 + offs).to(tl.float32)
    r3 = tl.load(s_base + 3 * s_s1 + offs).to(tl.float32)

    y0 = tl.fma(c30, r3, tl.fma(c20, r2, tl.fma(c10, r1, tl.fma(c00, r0, pm0 * xv)))).to(tl.bfloat16)
    y1 = tl.fma(c31, r3, tl.fma(c21, r2, tl.fma(c11, r1, tl.fma(c01, r0, pm1 * xv)))).to(tl.bfloat16)
    y2 = tl.fma(c32, r3, tl.fma(c22, r2, tl.fma(c12, r1, tl.fma(c02, r0, pm2 * xv)))).to(tl.bfloat16)
    y3 = tl.fma(c33, r3, tl.fma(c23, r2, tl.fma(c13, r1, tl.fma(c03, r0, pm3 * xv)))).to(tl.bfloat16)

    if WRITE_STREAMS:
        tl.store(s_base + 0 * s_s1 + offs, y0)
        tl.store(s_base + 1 * s_s1 + offs, y1)
        tl.store(s_base + 2 * s_s1 + offs, y2)
        tl.store(s_base + 3 * s_s1 + offs, y3)

    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc = tl.fma(p0, y0.to(tl.float32), acc)
    acc = tl.fma(p1, y1.to(tl.float32), acc)
    acc = tl.fma(p2, y2.to(tl.float32), acc)
    acc = tl.fma(p3, y3.to(tl.float32), acc)
    tl.store(h_out_ptr + row * H + offs, acc.to(tl.bfloat16))


def fused_mhc_post_combine(
    x_sublayer_out: torch.Tensor,
    streams: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    *,
    write_streams: bool = False,
) -> Optional[torch.Tensor]:
    if streams.ndim != 3:
        return None
    total_tok, n_streams, hidden = (
        int(streams.shape[0]),
        int(streams.shape[1]),
        int(streams.shape[2]),
    )
    if total_tok == 0:
        return torch.empty((0, hidden), dtype=torch.bfloat16, device=streams.device)
    pm_2d = post_mix.squeeze(-1) if post_mix.ndim == 3 and post_mix.shape[-1] == 1 else post_mix
    pr_2d = pre_mix.squeeze(-1) if pre_mix.ndim == 3 and pre_mix.shape[-1] == 1 else pre_mix
    if (
        n_streams != 4
        or hidden < 256
        or (hidden % 256) != 0
        or tuple(x_sublayer_out.shape) != (total_tok, hidden)
        or streams.dtype != torch.bfloat16
        or x_sublayer_out.dtype != torch.bfloat16
        or pm_2d.dtype != torch.float32
        or comb_mix.dtype != torch.float32
        or pr_2d.dtype != torch.float32
        or tuple(pm_2d.shape) != (total_tok, 4)
        or tuple(comb_mix.shape) != (total_tok, 4, 4)
        or tuple(pr_2d.shape) != (total_tok, 4)
        or int(streams.stride(2)) != 1
        or int(x_sublayer_out.stride(1)) != 1
        or int(pr_2d.stride(1)) != 1
        or not pm_2d.is_contiguous()
        or not comb_mix.is_contiguous()
    ):
        return None
    block_d = 1024 if (hidden % 1024 == 0) else 256
    h_out = torch.empty((total_tok, hidden), dtype=torch.bfloat16, device=streams.device)
    _fused_mhc_post_combine_kernel[(total_tok, hidden // block_d)](
        x_sublayer_out,
        streams,
        pm_2d,
        comb_mix,
        pr_2d,
        h_out,
        x_s0=int(x_sublayer_out.stride(0)),
        s_s0=int(streams.stride(0)),
        s_s1=int(streams.stride(1)),
        pre_s0=int(pr_2d.stride(0)),
        H=hidden,
        BLOCK_D=block_d,
        WRITE_STREAMS=bool(write_streams),
        num_warps=4,
    )
    return h_out


def ensure_qsp_bridge_fp8_bundle(
    bridge,
    full_embed_weight: torch.Tensor,
    full_lm_head_weight: torch.Tensor,
) -> dict:
    """Materialize all static FP8 / folded weights & persistent recurrence buffers before CUDA Graph capture."""
    bundle = getattr(bridge, "_fast_qsp_bundle", None)
    if bundle is not None:
        return bundle

    device = full_embed_weight.device
    core_ids = bridge.core_ids.to(device=device, dtype=torch.long)
    emb_core = (
        full_embed_weight.index_select(0, core_ids).to(torch.bfloat16).contiguous()
    )
    lm_core = (
        full_lm_head_weight.index_select(0, core_ids).to(torch.bfloat16).contiguous()
    )
    lm_core_fp8 = quantize_weight_fp8_colmajor(lm_core)

    rgd_fp8 = []
    for hop in range(bridge.num_hops):
        w_rgd = torch.cat(
            (bridge.read_gate[hop].weight, bridge.read_down[hop].weight), dim=0
        ).contiguous()
        rgd_fp8.append(quantize_weight_fp8_colmajor(w_rgd))

    w_spine_kv = torch.cat(
        (bridge.spine_pfx_k.weight, bridge.spine_pfx_v.weight), dim=0
    ).contiguous()

    w_tail_gu = torch.cat(
        (bridge.tail_gate_proj.weight, bridge.tail_up_proj.weight), dim=0
    ).contiguous()
    hidden = int(bridge.hidden_size)
    w_gu_h = w_tail_gu[:, :hidden].contiguous()
    w_gu_e = w_tail_gu[:, hidden:].contiguous()
    tail_gu_h_fp8 = quantize_weight_fp8_colmajor(w_gu_h)
    tail_gu_e_fp8 = quantize_weight_fp8_colmajor(w_gu_e)
    tail_down_fp8 = quantize_weight_fp8_colmajor(bridge.tail_down_proj.weight)

    u_state_buf = torch.zeros(
        (256, int(bridge.block_size), int(bridge.spine_dim)),
        dtype=torch.float32,
        device=device,
    )

    bundle = {
        "full_embed": full_embed_weight.to(torch.bfloat16).contiguous(),
        "emb_core": emb_core,
        "lm_core_fp8": lm_core_fp8,
        "rgd_fp8": rgd_fp8,
        "w_spine_q_fp8": quantize_weight_fp8_colmajor(bridge.spine_pfx_q.weight),
        "w_spine_kv_fp8": quantize_weight_fp8_colmajor(w_spine_kv),
        "tail_gu_h_fp8": tail_gu_h_fp8,
        "tail_gu_e_fp8": tail_gu_e_fp8,
        "tail_down_fp8": tail_down_fp8,
        "u_state_buf": u_state_buf,
    }
    bridge._fast_qsp_bundle = bundle
    return bundle



# One packed 29-bit key per Core-8192 entry. For equal BF16 scores the
# smaller global shortlist index wins, including ties at the cutoff.
_DSPINE2_TOP16_MODE = os.getenv("SGLANG_DSPINE2_TOP16_MODE", "topk_512")


@triton.jit
def _top16_core_tiles(X, P, N: tl.constexpr, NT: tl.constexpr, USE_TOPK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    off = tl.arange(0, N)
    col = tile * N + off
    bits = tl.load(X + row * 8192 + col).to(tl.uint16, bitcast=True).to(tl.int32)
    # BF16 radix mapping also distinguishes +0 and -0 as in CUDA radixSelect.
    order = tl.where((bits & 32768) == 0, bits + 32768, 65535 - bits)
    order = tl.where((bits & 32767) > 32640, 65535, order)
    key = (order << 13) | (8191 - col)
    dst = P + (row * NT + tile) * 16
    if USE_TOPK:
        winners = tl.topk(key, 16)
        tl.store(dst + tl.arange(0, 16), winners)
    else:
        winners = tl.sort(key, dim=0, descending=True)
        tl.store(dst + off, winners, mask=off < 16)


@triton.jit
def _top16_core_final(X, P, V, I, NT: tl.constexpr, USE_TOPK: tl.constexpr):
    row = tl.program_id(0)
    off = tl.arange(0, 16 * NT)
    key = tl.load(P + row * (16 * NT) + off)
    if USE_TOPK:
        w = tl.topk(key, 16)
        i = 8191 - (w & 8191)
        v = tl.load(X + row * 8192 + i)
        tl.store(I + row * 16 + tl.arange(0, 16), i)
        tl.store(V + row * 16 + tl.arange(0, 16), v)
    else:
        w = tl.sort(key, dim=0, descending=True)
        i = 8191 - (w & 8191)
        v = tl.load(X + row * 8192 + i, mask=off < 16, other=0.)
        tl.store(I + row * 16 + off, i, mask=off < 16)
        tl.store(V + row * 16 + off, v, mask=off < 16)


@triton.jit
def _top16_restore(X, I, V2, I2):
    # Reconstruct unsorted CUDA topk's typical strictly-greater set, followed
    # by the boundary ties, each subset in original column order.
    row = tl.program_id(0)
    offs = row * 16 + tl.arange(0, 16)
    ids = tl.load(I + offs)
    vals = tl.load(X + row * 8192 + ids)
    threshold = tl.min(vals.to(tl.float32), 0)
    key = ids + tl.where(vals.to(tl.float32) > threshold, 0, 8192)
    cols = tl.sort(key, dim=0) & 8191
    tl.store(I2 + offs, cols)
    tl.store(V2 + offs, tl.load(X + row * 8192 + cols))


def _core_top16(x, top_m, mode):
    if not (mode != "off" and top_m == 16 and x.is_cuda and x.dtype == torch.bfloat16
            and x.is_contiguous() and x.ndim == 2 and x.shape[1] == 8192 and x.shape[0]):
        return x.topk(top_m, dim=-1)
    n = int(mode.split("_")[-1])
    assert n in (128, 256, 512, 1024)
    nt = 8192 // n
    rows = x.shape[0]
    use_topk = "topk" in mode and hasattr(tl, "topk")
    p = torch.empty((rows, nt, 16), device=x.device, dtype=torch.int32)
    vals = torch.empty((rows, 16), device=x.device, dtype=x.dtype)
    ids = torch.empty((rows, 16), device=x.device, dtype=torch.int32)
    _top16_core_tiles[(rows, nt)](x, p, n, nt, use_topk, num_warps=1 if n <= 256 else 2)
    _top16_core_final[(rows,)](x, p, vals, ids, nt, use_topk, num_warps=1 if nt <= 16 else 2)
    if mode.startswith("restore"):
        v2, i2 = torch.empty_like(vals), torch.empty_like(ids)
        _top16_restore[(rows,)](x, ids, v2, i2, num_warps=1)
        scores, ranks = v2.sort(dim=1, descending=True)
        return scores, i2.gather(1, ranks)
    return vals, ids


def fused_dsv4_qsp_spine_hop(
    bridge,
    h_pre_3d: torch.Tensor,  # [bs, B, H] bf16
    anchor_token_ids: torch.Tensor,  # [bs] int64
    hop: int,  # 0 (Stage 1) or 1 (Stage 2)
    *,
    full_embed_weight: torch.Tensor,
    full_lm_head_weight: torch.Tensor,
    streams: Optional[torch.Tensor] = None,
    pre_mix: Optional[torch.Tensor] = None,
    next_norm: Optional[torch.nn.Module] = None,
    return_next_norm: bool = False,
):
    """Zero-AllReduce CUDA-Graph-safe Pre-MoE Top-16 Sharp Soft-Token Spine hop."""
    bs, b_slots, hidden = h_pre_3d.shape
    if bs == 0:
        out_empty = streams if streams is not None else h_pre_3d
        return (out_empty, None) if return_next_norm else out_empty

    bundle = ensure_qsp_bridge_fp8_bundle(
        bridge, full_embed_weight, full_lm_head_weight
    )
    if bs > bundle["u_state_buf"].shape[0]:
        bundle["u_state_buf"] = torch.zeros(
            (max(256, bs), b_slots, int(bridge.spine_dim)),
            dtype=torch.float32,
            device=h_pre_3d.device,
        )

    n_snd = bs * (b_slots - 1)
    fast_qsp = (
        _DSPINE2_FAST_QSP
        and hidden >= 256
        and b_slots > 1
        and 1 <= int(bridge.top_m) <= 64
        and h_pre_3d.is_contiguous()
    )
    h_snd_2d = (
        h_pre_3d.view(-1, hidden)[:n_snd]
        if fast_qsp
        else h_pre_3d[:, :-1, :].reshape(n_snd, hidden)
    )
    r_tr = int(bridge.translator_rank)
    eps = float(bridge.eps)

    # 1. Fused read_norms[hop] + dynamic FP8 quant (keeping `hn_s` BF16!) + `[read_gate; read_down]` GEMM
    q_s, s_s, hn_s = triton_rmsnorm_dynamic_fp8_quant(
        h_snd_2d,
        bridge.read_norms[hop].weight,
        eps,
        do_norm=True,
        write_norm_bf16=True,
        senders=b_slots - 1 if fast_qsp else 0,
    )
    q_rgd_t, sc_rgd = bundle["rgd_fp8"][hop]
    gd = scaled_fp8_skinny_mm(
        q_s,
        q_rgd_t,
        scale_a=s_s,
        scale_b=sc_rgd,
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )[:n_snd]

    v_act = torch.empty((n_snd, r_tr), dtype=torch.bfloat16, device=h_pre_3d.device)
    _swiglu_split_bf16_kernel[(n_snd,)](gd, v_act, R=r_tr, num_warps=2)
    up_out = F.linear(v_act, bridge.read_up[hop].weight)

    # 2. Fused `h_q = (hn_s + read_res_scales[hop] * up_out).to(bf16)` + dynamic FP8 quant + Core-8192 GEMM
    m_pad_snd = max(16, ((n_snd + 15) // 16) * 16)
    q_hq = torch.empty(
        (m_pad_snd, hidden), dtype=torch.float8_e4m3fn, device=h_pre_3d.device
    )
    s_hq = torch.empty((m_pad_snd, 1), dtype=torch.float32, device=h_pre_3d.device)
    _scaled_res_add_fp8_quant_kernel[(m_pad_snd,)](
        hn_s,
        up_out,
        bridge.read_res_scales_1d[hop : hop + 1],
        q_hq,
        s_hq,
        n_rows=n_snd,
        H=hidden,
        num_warps=8,
    )
    q_lm_t, sc_lm = bundle["lm_core_fp8"]
    logits_core = scaled_fp8_skinny_mm(
        q_hq,
        q_lm_t,
        scale_a=s_hq,
        scale_b=sc_lm,
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )[:n_snd]

    top_m = int(bridge.top_m)
    top_vals, top_idx = _core_top16(logits_core, top_m, _DSPINE2_TOP16_MODE)

    # 3. Fused Top-16 sharp soft-token gather + anchor slot-0 assembly + `emb_norms[hop]`
    total_tok = bs * b_slots
    en_b_2d = torch.empty(
        (total_tok, hidden), dtype=torch.bfloat16, device=h_pre_3d.device
    )
    full_emb = bundle["full_embed"]
    emb_core = bundle["emb_core"]
    if fast_qsp:
        from .fp8_attn import _qsp_topm_embed_parallel_kernel

        _qsp_topm_embed_parallel_kernel[(total_tok, triton.cdiv(hidden, 256))](
            anchor_token_ids,
            top_vals.contiguous(),
            top_idx.contiguous(),
            bridge.raw_inv_temp_1d[hop : hop + 1],
            full_emb,
            emb_core,
            en_b_2d,
            vocab_size=int(full_emb.shape[0]),
            core_k=int(emb_core.shape[0]),
            ANC_STRIDE=int(anchor_token_ids.stride(0)),
            B=b_slots,
            H=hidden,
            TOP_M=top_m,
            PAD_M=max(16, triton.next_power_of_2(top_m)),
            BLOCK_D=256,
            EVEN_H=(hidden % 256 == 0),
            num_warps=8,
        )
    else:
        _qsp_topm_embed_and_norm_kernel[(total_tok,)](
            anchor_token_ids,
            top_vals.contiguous(),
            top_idx.contiguous(),
            bridge.raw_inv_temp_1d[hop : hop + 1],
            full_emb,
            emb_core,
            bridge.emb_norms[hop].weight,
            en_b_2d,
            vocab_size=int(full_emb.shape[0]),
            core_k=int(emb_core.shape[0]),
            ANC_STRIDE=int(anchor_token_ids.stride(0)),
            B=b_slots,
            H=hidden,
            TOP_M=top_m,
            BLOCK_D=256,
            EPS=eps,
            num_warps=8,
        )

    # 4. Shared Minimal Spine Q/K/V projections + 1-launch causal ALiBi prefix attention & recurrence
    q_p = fp8_linear_dynamic(
        h_pre_3d.reshape(total_tok, hidden),
        bundle["w_spine_q_fp8"],
        norm_weight=bridge.state_norms[hop].weight,
        eps=eps,
        do_norm=True,
    )
    kv_p = fp8_linear_dynamic(
        en_b_2d,
        bundle["w_spine_kv_fp8"],
        norm_weight=bridge.emb_norms[hop].weight if fast_qsp else None,
        eps=eps,
        do_norm=fast_qsp,
    )

    spine_dim = int(bridge.spine_dim)
    heads = int(bridge.spine_heads)
    hdim = spine_dim // heads
    u_tail = torch.empty(
        (bs, b_slots - 1, spine_dim), dtype=torch.bfloat16, device=h_pre_3d.device
    )
    _qsp_minimal_spine_alibi_recur_kernel[(bs, heads)](
        q_p,
        kv_p,
        bridge.alibi_slopes_1d,
        bridge.rec_gate_bias_1d,
        bundle["u_state_buf"],
        u_tail,
        B=b_slots,
        PAD_B=max(8, triton.next_power_of_2(b_slots)),
        RANK=spine_dim,
        HEADS=heads,
        HDIM=hdim,
        IS_HOP1=(hop == 1),
        num_warps=2,
    )

    # 5. Write projection on slots 1..7 + 1-launch `rms_h * write_scales[hop]` scaling & 4-stream mHC lift
    write_out = F.linear(
        u_tail.reshape(n_snd, spine_dim), bridge.write_projs[hop].weight
    )
    if streams is not None and pre_mix is not None:
        pr_2d = pre_mix.squeeze(-1) if pre_mix.ndim == 3 and pre_mix.shape[-1] == 1 else pre_mix
        can_fuse_next_norm = (
            return_next_norm
            and next_norm is not None
            and hidden >= 256
            and (hidden % 256) == 0
            and int(streams.shape[1]) == 4
            and int(streams.stride(2)) == 1
            and tuple(pr_2d.shape) == (total_tok, 4)
            and int(pr_2d.stride(1)) == 1
            and getattr(next_norm, "weight", None) is not None
            and next_norm.weight.dtype == torch.bfloat16
            and next_norm.weight.is_contiguous()
            and int(next_norm.weight.numel()) == hidden
            and not bool(getattr(next_norm, "cast_x_before_out_mul", False))
            and getattr(next_norm, "variance_size_override", None) is None
        )
        if can_fuse_next_norm:
            next_eps = float(
                getattr(next_norm, "variance_epsilon", getattr(next_norm, "eps", 1.0e-20))
            )
            block_h = 1024 if (hidden % 1024 == 0) else 256
            h_next_normed = torch.empty(
                (total_tok, hidden), dtype=torch.bfloat16, device=streams.device
            )
            _qsp_rms_write_lift_and_next_norm_kernel[(total_tok,)](
                h_pre_3d,
                write_out,
                bridge.write_scales_1d[hop : hop + 1],
                streams,
                pr_2d,
                next_norm.weight,
                h_next_normed,
                s_s0=int(streams.stride(0)),
                s_s1=int(streams.stride(1)),
                pre_s0=int(pr_2d.stride(0)),
                B=b_slots,
                H=hidden,
                BLOCK_H=block_h,
                NEXT_EPS=next_eps,
                num_warps=8,
            )
            return streams, h_next_normed
        _qsp_rms_write_and_lift_streams_kernel[(total_tok,)](
            h_pre_3d,
            write_out,
            bridge.write_scales_1d[hop : hop + 1],
            streams,
            pre_mix,
            h_pre_3d,
            B=b_slots,
            H=hidden,
            HC_MULT=int(streams.shape[1]),
            LIFT_STREAMS=True,
            num_warps=8,
        )
        return (streams, None) if return_next_norm else streams

    h_post = torch.empty_like(h_pre_3d)
    _qsp_rms_write_and_lift_streams_kernel[(total_tok,)](
        h_pre_3d,
        write_out,
        bridge.write_scales_1d[hop : hop + 1],
        h_pre_3d,
        h_pre_3d,
        h_post,
        B=b_slots,
        H=hidden,
        HC_MULT=1,
        LIFT_STREAMS=False,
        num_warps=8,
    )
    return (h_post, None) if return_next_norm else h_post


# ============================================================================
# 6. Distributed TP Shard-Local `topk(K)` + Hoisted Single-Vocab `E` 1-Hop Tail
# ============================================================================


@triton.jit
def _pack_local_topk_packet_kernel(
    vals_ptr,
    idx_ptr,
    lse_ptr,
    packet_f32_ptr,
    packet_i32_ptr,
    vocab_start: tl.constexpr,
    K: tl.constexpr,
    PKT_W: tl.constexpr,
    HAS_LSE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, K)
    v = tl.load(vals_ptr + row * K + offs).to(tl.float32)
    i = tl.load(idx_ptr + row * K + offs).to(tl.int32) + vocab_start
    base = row * PKT_W
    tl.store(packet_f32_ptr + base + offs, v)
    tl.store(packet_i32_ptr + base + K + offs, i)
    if HAS_LSE:
        loc_lse = tl.load(lse_ptr + row).to(tl.float32)
        tl.store(packet_f32_ptr + base + 2 * K, loc_lse)


@triton.jit
def _merge_tp_topk_nols_kernel(
    gathered_f32_ptr,
    gathered_i32_ptr,
    best_vals_ptr,
    best_idx_ptr,
    out_lse_ptr,
    n_rows,
    TP_SIZE: tl.constexpr,
    TP_PAD: tl.constexpr,
    K: tl.constexpr,
    PKT_W: tl.constexpr,
    TP_K: tl.constexpr,
    HAS_LSE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, TP_K)
    tp_r = offs // K
    in_k = offs - tp_r * K
    pkt_off = (tp_r.to(tl.int64) * n_rows + row) * PKT_W

    vals = tl.load(gathered_f32_ptr + pkt_off + in_k)
    idxs = tl.load(gathered_i32_ptr + pkt_off + K + in_k).to(tl.int64)

    if HAS_LSE:
        offs_tp = tl.arange(0, TP_PAD)
        m_tp = offs_tp < TP_SIZE
        r_lse = tl.load(
            gathered_f32_ptr + (offs_tp.to(tl.int64) * n_rows + row) * PKT_W + 2 * K,
            mask=m_tp,
            other=-1.0e38,
        ).to(tl.float32)
        max_lse = tl.max(r_lse, axis=0)
        g_lse = max_lse + tl.log(
            tl.sum(tl.where(m_tp, tl.exp(r_lse - max_lse), 0.0), axis=0)
        )
        tl.store(out_lse_ptr + row, g_lse)

    out_v_base = best_vals_ptr + row * K
    out_i_base = best_idx_ptr + row * K
    neg_inf = tl.full([TP_K], -1.0e38, dtype=tl.float32)
    zero_i64 = tl.zeros([TP_K], dtype=tl.int64)
    for t in range(0, K):
        best_pos = tl.argmax(vals, axis=0)
        is_best = offs == best_pos
        b_val = tl.max(tl.where(is_best, vals, neg_inf), axis=0)
        b_idx = tl.sum(tl.where(is_best, idxs, zero_i64), axis=0)
        tl.store(out_v_base + t, b_val.to(tl.bfloat16))
        tl.store(out_i_base + t, b_idx)
        vals = tl.where(is_best, neg_inf, vals)



@triton.jit
def _dspine2_pack_bf16_topk(V, I, P, VSTART: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, K)
    value = tl.load(V + row * K + col).to(tl.uint16, bitcast=True).to(tl.uint32)
    idx = tl.load(I + row * K + col).to(tl.uint32)
    tl.store(P + row * (K + 4) + col, ((value << 16) | idx).to(tl.int32))
    tl.store(P + row * (K + 4) + K + tl.arange(0, 4), VSTART)


@triton.jit
def _dspine2_merge_512(P, V, I, N, K: tl.constexpr, TP_K: tl.constexpr):
    # One CTA per row. Same ordering as the old repeated argmax:
    # decreasing BF16 value and increasing (rank, local topk position) for ties.
    row = tl.program_id(0)
    col = tl.arange(0, TP_K)
    base = (col // K * N + row) * (K + 4)
    packed = tl.load(P + base + col % K).to(tl.uint32)
    bits = (packed >> 16).to(tl.int32)
    mag = bits & 32767
    canonical = tl.where(mag == 0, 0, bits)
    order = tl.where((canonical & 32768) == 0, canonical + 32768, 65535 - canonical)
    key = order * TP_K + (TP_K - 1 - col)
    winners = tl.sort(key, dim=0, descending=True)
    pos = TP_K - 1 - (winners & (TP_K - 1))
    winner_base = (pos // K * N + row) * (K + 4)
    win = tl.load(P + winner_base + pos % K, mask=col < K, other=0).to(tl.uint32)
    start = tl.load(P + winner_base + K, mask=col < K, other=0)
    val = (win >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    idx = start.to(tl.int32) + (win & 65535).to(tl.int32)
    tl.store(V + row * K + col, val, mask=col < K)
    tl.store(I + row * K + col, idx.to(tl.int64), mask=col < K)


@triton.jit
def _dspine2_unpack_scores(P, V, N, K: tl.constexpr, TP: tl.constexpr):
    row = tl.program_id(0)
    rank = tl.program_id(1)
    col = tl.arange(0, K)
    base = (rank * N + row) * (K + 4)
    packed = tl.load(P + base + col).to(tl.uint32)
    val = (packed >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(V + (row * TP + rank) * K + col, val.to(tl.float32))


@triton.jit
def _dspine2_winner_ids(P, POS, I, N, K: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, K)
    pos = tl.load(POS + row * K + col).to(tl.int32)
    winner_base = (pos // K * N + row) * (K + 4)
    win = tl.load(P + winner_base + pos % K).to(tl.uint32)
    start = tl.load(P + winner_base + K)
    idx = start.to(tl.int32) + (win & 65535).to(tl.int32)
    tl.store(I + row * K + col, idx.to(tl.int64))


@triton.jit
def _local_topk_tiles_u32(
    X, P, stride_x, valid_cols, TILE_N: tl.constexpr, NT: tl.constexpr, K: tl.constexpr
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * TILE_N + tl.arange(0, TILE_N)
    m = col < valid_cols
    bits = (
        tl.load(X + row * stride_x + col, mask=m, other=float("-inf"))
        .to(tl.uint16, bitcast=True)
        .to(tl.uint32)
    )
    order = tl.where((bits & 32768) == 0, bits + 32768, 65535 - bits)
    key = tl.where(m, (order << 16) | (65535 - col.to(tl.uint32)), 0).to(tl.uint32)
    winners = tl.topk(key, K)
    tl.store(P + (row * NT + tile) * K + tl.arange(0, K), winners)


@triton.jit
def _local_topk_final_pack_u32(
    P, OUT_PKT, VSTART: tl.constexpr, NT: tl.constexpr, K: tl.constexpr
):
    row = tl.program_id(0)
    off = tl.arange(0, K * NT)
    key = tl.load(P + row * (K * NT) + off)
    w = tl.topk(key, K)
    order = w >> 16
    bits = tl.where(order >= 32768, order - 32768, 65535 - order)
    col = 65535 - (w & 65535)
    packed = ((bits << 16) | col).to(tl.int32)
    rk = tl.arange(0, K)
    tl.store(OUT_PKT + row * (K + 4) + rk, packed)
    tl.store(OUT_PKT + row * (K + 4) + K + tl.arange(0, 4), VSTART)


def _local_topk_and_pack(
    local_logits: torch.Tensor, valid_cols: int, start: int, k: int
) -> torch.Tensor:
    rows = int(local_logits.shape[0])
    tile_n = 512
    nt = triton.next_power_of_2(triton.cdiv(int(valid_cols), tile_n))
    pbuf = torch.empty((rows, nt, k), device=local_logits.device, dtype=torch.uint32)
    pkt = torch.empty((rows, k + 4), device=local_logits.device, dtype=torch.int32)
    _local_topk_tiles_u32[(rows, nt)](
        local_logits,
        pbuf,
        int(local_logits.stride(0)),
        int(valid_cols),
        TILE_N=tile_n,
        NT=nt,
        K=k,
        num_warps=1 if k <= 64 else 2,
    )
    _local_topk_final_pack_u32[(rows,)](
        pbuf,
        pkt,
        VSTART=int(start),
        NT=nt,
        K=k,
        num_warps=2 if k * nt <= 2048 else 4,
    )
    return pkt


def _dspine2_fast_topk_compact(
    local_logits: torch.Tensor, valid_cols: int, group, tp: int, start: int, k: int
):
    n = int(local_logits.shape[0])
    p = _local_topk_and_pack(local_logits, valid_cols, start, k)
    packets = torch.empty((tp * n, k + 4), device=p.device, dtype=p.dtype)
    group.all_gather_into_tensor(packets, p)
    return _dspine2_merge_packets(packets, n, tp, k)


def _dspine2_compact_topk(local_topk, group, tp, start):
    # Local indices use at most 16 bits, scores are already BF16.
    values, indices = local_topk
    n, k = values.shape
    p = torch.empty((n, k + 4), device=values.device, dtype=torch.int32)
    _dspine2_pack_bf16_topk[(n,)](
        values, indices, p, int(start), k, num_warps=1 if k <= 128 else 4
    )
    packets = torch.empty((tp * n, k + 4), device=p.device, dtype=p.dtype)
    group.all_gather_into_tensor(packets, p)
    return _dspine2_merge_packets(packets, n, tp, k)


def _dspine2_merge_packets(packets, n, tp, k):
    out_ids = torch.empty((n, k), device=packets.device, dtype=torch.long)
    tp_k = tp * k
    is_pow2_tpk = (tp_k > 0) and ((tp_k & (tp_k - 1)) == 0)
    if is_pow2_tpk and tp_k <= 1024:
        out_vals = torch.empty((n, k), device=packets.device, dtype=torch.bfloat16)
        _dspine2_merge_512[(n,)](
            packets,
            out_vals,
            out_ids,
            n,
            k,
            tp_k,
            num_warps=8 if tp_k >= 1024 else (4 if tp_k >= 128 else 2),
        )
    else:
        # Preserve the original PyTorch topk tie breaking and Gumbel positions.
        scores = torch.empty((n, tp_k), device=packets.device, dtype=torch.float32)
        _dspine2_unpack_scores[(n, tp)](
            packets, scores, n, k, tp, num_warps=1 if k <= 128 else 4
        )
        vals, pos = scores.topk(k, dim=-1)
        _dspine2_winner_ids[(n,)](
            packets, pos, out_ids, n, k, num_warps=2 if k <= 128 else 4
        )
        out_vals = vals.to(torch.bfloat16)
    return out_vals, out_ids


@torch.no_grad()
def _dspine2_cache_tail_gu_e(bridge, bundle):
    """Precompute static embedding-side GU row-by-row for arbitrary vocab/hidden shapes."""
    emb = bundle["full_embed"]
    v, h = emb.shape
    if not emb.is_cuda or v <= 0 or h < 128 or (h % 64) != 0:
        return None
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Build the DSpine2 Tail GU cache before graph capture")
    w, sc = bundle["tail_gu_e_fp8"]
    ids = torch.arange(v, dtype=torch.int64, device=emb.device)
    q = torch.empty((16, h), dtype=torch.float8_e4m3fn, device=emb.device)
    scale = torch.empty((16, 1), dtype=torch.float32, device=emb.device)
    table = torch.empty((v, w.shape[1]), dtype=torch.bfloat16, device=emb.device)
    for base in range(0, v, 16):
        chunk_n = min(16, v - base)
        _gather_embed_rmsnorm_fp8_kernel[(16,)](
            ids[base : base + chunk_n],
            emb,
            bridge.tail_embed_norm.weight,
            q,
            scale,
            bs=chunk_n,
            vocab_size=v,
            H=h,
            EPS=float(bridge.eps),
            num_warps=8,
        )
        r = scaled_fp8_skinny_mm(
            q, w, scale_a=scale, scale_b=sc, out_dtype=torch.bfloat16, use_fast_accum=True
        )
        table[base : base + chunk_n].copy_(r[:chunk_n])
    return table


def tp_local_lm_head_topk_and_hbase(
    x_post_hc: torch.Tensor,  # [bs * B, H] bf16
    exit_norm: torch.nn.Module,
    lm_head: torch.nn.Module,
    head_topk: int,
    *,
    need_lse: bool = False,
    fp8_lm_head_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Compute `(h_base [N, H] bf16, topk_values [N, K], topk_indices [N, K], global_lse [N])`
    in a single fused RMSNorm + FP8 quant pass without All-Gathering `[N, 129280]` logits!
    """
    from sglang.srt.models.dspark import gather_and_crop_vocab, project_through_lm_head
    from sglang.srt.runtime_context import get_parallel

    tp_size = int(getattr(lm_head, "tp_size", 1) or 1)
    n_in = x_post_hc.shape[0]

    if fp8_lm_head_cache is not None and x_post_hc.is_cuda and n_in > 0:
        norm_eps = float(
            getattr(exit_norm, "variance_epsilon", getattr(exit_norm, "eps", 1e-20))
        )
        q_x, s_x, h_base = triton_rmsnorm_dynamic_fp8_quant(
            x_post_hc,
            exit_norm.weight,
            norm_eps,
            do_norm=True,
            write_norm_bf16=True,
        )
        q_w_t, w_scale_row = fp8_lm_head_cache
        local_logits = scaled_fp8_skinny_mm(
            q_x,
            q_w_t,
            scale_a=s_x,
            scale_b=w_scale_row,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )[:n_in]
    else:
        h_base = exit_norm(x_post_hc)
        local_logits = project_through_lm_head(h_base, lm_head)

    if tp_size <= 1 or not hasattr(lm_head, "shard_indices"):
        full_logits = gather_and_crop_vocab(local_logits, lm_head)
        k_eff = min(head_topk, full_logits.shape[-1])
        tk = full_logits.topk(k_eff, dim=-1)
        lse = torch.logsumexp(full_logits, dim=-1).float() if need_lse else None
        return h_base, tk.values, tk.indices, lse

    start = int(lm_head.shard_indices.org_vocab_start_index)
    end = int(lm_head.shard_indices.org_vocab_end_index)
    org_vocab = int(getattr(lm_head, "org_vocab_size", end))
    valid_end = min(end, org_vocab)
    local_valid_n = max(0, valid_end - start)

    local_valid = (
        local_logits[:, :local_valid_n]
        if local_valid_n < local_logits.shape[-1]
        else local_logits
    )

    n_rows = local_valid.shape[0]
    k_loc = min(head_topk, local_valid_n)

    parallel = get_parallel()
    group = (
        parallel.attn_tp_group
        if getattr(lm_head, "use_attn_tp_group", False)
        else parallel.tp_group
    )

    if (
        os.environ.get("SGLANG_DSPINE2_COMPACT_TOPK", "1") == "1"
        and os.environ.get("SGLANG_DSPINE2_FAST_TOPK", "1") == "1"
        and hasattr(tl, "topk")
        and not need_lse
        and local_logits.dtype == torch.bfloat16
        and n_rows > 0
        and head_topk in (16, 32, 64, 128)
        and k_loc == head_topk
        and local_valid_n >= head_topk
        and tp_size in (2, 4, 8, 16)
        and local_logits.shape[-1] <= 65535
        and org_vocab - (tp_size - 1) * local_logits.shape[-1] >= head_topk
    ):
        best_vals, best_idx = _dspine2_fast_topk_compact(
            local_logits, local_valid_n, group, tp_size, int(start), head_topk
        )
        return h_base, best_vals, best_idx, None

    tk_loc = local_valid.topk(k_loc, dim=-1)

    tp_k = tp_size * k_loc
    is_pow2_k = (k_loc > 0) and ((k_loc & (k_loc - 1)) == 0)
    is_pow2_tpk = (tp_k > 0) and ((tp_k & (tp_k - 1)) == 0) and (tp_k <= 512)

    if (
        os.environ.get("SGLANG_DSPINE2_COMPACT_TOPK", "1") == "1"
        and not need_lse and local_logits.dtype == torch.bfloat16
        and n_rows > 0 and k_loc == head_topk and is_pow2_k and 16 <= k_loc <= 1024
        and tp_size in (2, 4, 8) and local_logits.shape[-1] <= 65535
        and org_vocab - (tp_size - 1) * local_logits.shape[-1] >= k_loc
    ):
        best_vals, best_idx = _dspine2_compact_topk(tk_loc, group, tp_size, start)
        return h_base, best_vals, best_idx, None

    if is_pow2_k and is_pow2_tpk and n_rows > 0:
        has_lse = bool(need_lse)
        pkt_w = (2 * k_loc + 4) if has_lse else (2 * k_loc)
        loc_lse_1d = torch.logsumexp(local_valid, dim=-1) if has_lse else None
        packet = torch.empty(
            (n_rows, pkt_w), dtype=torch.float32, device=local_valid.device
        )
        _pack_local_topk_packet_kernel[(n_rows,)](
            tk_loc.values.contiguous(),
            tk_loc.indices.contiguous(),
            loc_lse_1d if has_lse else packet,
            packet,
            packet.view(torch.int32),
            vocab_start=int(start),
            K=k_loc,
            PKT_W=pkt_w,
            HAS_LSE=has_lse,
            num_warps=2 if k_loc >= 64 else 1,
        )
        gathered = torch.empty(
            (tp_size * n_rows, pkt_w), dtype=torch.float32, device=packet.device
        )
        group.all_gather_into_tensor(gathered, packet)

        best_vals = torch.empty(
            (n_rows, k_loc), dtype=local_logits.dtype, device=packet.device
        )
        best_idx = torch.empty((n_rows, k_loc), dtype=torch.long, device=packet.device)
        global_lse_out = (
            torch.empty((n_rows,), dtype=torch.float32, device=packet.device)
            if has_lse
            else None
        )
        tp_pad = triton.next_power_of_2(max(2, int(tp_size)))
        _merge_tp_topk_nols_kernel[(n_rows,)](
            gathered,
            gathered.view(torch.int32),
            best_vals,
            best_idx,
            global_lse_out if has_lse else gathered,
            n_rows=n_rows,
            TP_SIZE=tp_size,
            TP_PAD=tp_pad,
            K=k_loc,
            PKT_W=pkt_w,
            TP_K=tp_k,
            HAS_LSE=has_lse,
            num_warps=4 if tp_k >= 128 else 2,
        )
        return h_base, best_vals, best_idx, global_lse_out

    if is_pow2_k and k_loc <= 1024 and n_rows > 0:
        has_lse = bool(need_lse)
        pkt_w = (2 * k_loc + 1) if has_lse else (2 * k_loc)
        loc_lse_1d = torch.logsumexp(local_valid, dim=-1) if has_lse else None
        packet = torch.empty(
            (n_rows, pkt_w), dtype=torch.float32, device=local_valid.device
        )
        _pack_local_topk_packet_kernel[(n_rows,)](
            tk_loc.values.contiguous(),
            tk_loc.indices.contiguous(),
            loc_lse_1d if has_lse else packet,
            packet,
            packet.view(torch.int32),
            vocab_start=int(start),
            K=k_loc,
            PKT_W=pkt_w,
            HAS_LSE=has_lse,
            num_warps=4 if k_loc >= 256 else 2,
        )
    else:
        loc_vals = tk_loc.values.float()
        loc_idx_f32 = (tk_loc.indices.to(torch.int32) + int(start)).view(torch.float32)
        if need_lse:
            loc_lse = torch.logsumexp(local_valid, dim=-1, keepdim=True).float()
            packet = torch.cat((loc_vals, loc_idx_f32, loc_lse), dim=-1).contiguous()
        else:
            packet = torch.cat((loc_vals, loc_idx_f32), dim=-1).contiguous()

    gathered = torch.empty(
        (tp_size * n_rows, packet.shape[-1]),
        dtype=packet.dtype,
        device=packet.device,
    )
    group.all_gather_into_tensor(gathered, packet)
    gathered_3d = gathered.view(tp_size, n_rows, packet.shape[-1])

    all_vals = (
        gathered_3d[:, :, :k_loc].permute(1, 0, 2).reshape(n_rows, tp_size * k_loc)
    )
    all_idx = (
        gathered_3d[:, :, k_loc : 2 * k_loc]
        .contiguous()
        .view(torch.int32)
        .permute(1, 0, 2)
        .reshape(n_rows, tp_size * k_loc)
    )

    best_vals, rel_pos = all_vals.topk(head_topk, dim=-1)
    best_idx = all_idx.gather(-1, rel_pos).to(torch.long)
    global_lse = (
        torch.logsumexp(gathered_3d[:, :, 2 * k_loc], dim=0) if need_lse else None
    )
    return h_base, best_vals.to(local_logits.dtype), best_idx, global_lse


@triton.jit
def _init_tail_slot0_and_rms_kernel(
    h_base_ptr,  # [bs, B, H] bf16
    in_d0_ptr,  # [bs] int64 (stride = D0_STRIDE)
    anchor_ptr,  # [bs] int64 (stride = ANC_STRIDE, used when HAS_VERIFY_IDS)
    rms_out_ptr,  # [bs, B - 1] fp32
    dp_out_ptr,  # [bs] int64
    out_toks_ptr,  # [bs, B] int64 (stride = OUT_TOKS_STRIDE)
    verify_ids_ptr,  # [bs, B + 1] int64 (stride = VERIFY_STRIDE)
    D0_STRIDE: tl.constexpr,
    ANC_STRIDE: tl.constexpr,
    OUT_TOKS_STRIDE: tl.constexpr,
    VERIFY_STRIDE: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    HAS_VERIFY_IDS: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    j_m1 = tl.program_id(1).to(tl.int64)  # 0 .. B - 2 -> slot j = j_m1 + 1
    offs_k = tl.arange(0, 1024)

    if j_m1 == 0:
        d0 = tl.load(in_d0_ptr + b * D0_STRIDE).to(tl.int64)
        tl.store(dp_out_ptr + b, d0)
        tl.store(out_toks_ptr + b * OUT_TOKS_STRIDE, d0)
        if HAS_VERIFY_IDS:
            anc = tl.load(anchor_ptr + b * ANC_STRIDE).to(tl.int64)
            v_base = verify_ids_ptr + b * VERIFY_STRIDE
            tl.store(v_base, anc)
            tl.store(v_base + 1, d0)

    hb = h_base_ptr + (b * B + (j_m1 + 1)) * H
    sum_sq = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        v = tl.load(hb + idx, mask=m, other=0.0).to(tl.float32)
        sum_sq += tl.sum(v * v, axis=0)
    rms = tl.math.sqrt(tl.maximum(sum_sq * (1.0 / H), 1.0e-8))
    tl.store(rms_out_ptr + b * (B - 1) + j_m1, rms)


@triton.jit
def _gather_embed_rmsnorm_fp8_kernel(
    tok_ptr,  # [bs] int64
    full_embed_ptr,  # [vocab_size, H] bf16
    norm_w_ptr,  # [H] bf16
    q_out_ptr,  # [m_pad, H] float8_e4m3fn
    s_out_ptr,  # [m_pad, 1] fp32
    bs,
    vocab_size,
    H: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_k = tl.arange(0, 1024)
    q_base = q_out_ptr + row * H

    if row >= bs:
        tl.store(s_out_ptr + row, 1.0)
        z = tl.zeros([1024], dtype=tl.float32).to(tl.float8e4nv)
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            tl.store(q_base + idx, z, mask=m)
        return

    tok = tl.load(tok_ptr + row).to(tl.int64)
    tok = tl.minimum(tl.maximum(tok, 0), vocab_size - 1)
    e_base = full_embed_ptr + tok * H

    sum_sq = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        v = tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32)
        sum_sq += tl.sum(v * v, axis=0)
    rstd = tl.math.rsqrt(sum_sq * (1.0 / H) + EPS)

    amax = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        v = tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32)
        nw = tl.load(norm_w_ptr + idx, mask=m, other=0.0).to(tl.float32)
        vn = (v * rstd * nw).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(vn), axis=0))

    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    tl.store(s_out_ptr + row, sc)

    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        m = idx < H
        v = tl.load(e_base + idx, mask=m, other=0.0).to(tl.float32)
        nw = tl.load(norm_w_ptr + idx, mask=m, other=0.0).to(tl.float32)
        vn = (v * rstd * nw).to(tl.bfloat16).to(tl.float32)
        tl.store(
            q_base + idx,
            tl.clamp(vn * inv_sc, -448.0, 448.0).to(tl.float8e4nv),
            mask=m,
        )


@triton.jit
def _fused_add_swiglu_fp8_kernel(
    gu_h_slot_ptr,  # [bs, 2 * D_FF] bf16 (stride = GU_H_STRIDE)
    gu_e_ptr,  # [bs, 2 * D_FF] bf16 (stride = 2 * D_FF)
    q_out_ptr,  # [m_pad, D_FF] float8_e4m3fn
    s_out_ptr,  # [m_pad, 1] fp32
    bs,
    tok_ptr,
    VOCAB_CACHED: tl.constexpr,
    GU_H_STRIDE: tl.constexpr,
    D_FF: tl.constexpr,  # 5120
):
    row = tl.program_id(0).to(tl.int64)
    offs_k = tl.arange(0, 1024)
    q_base = q_out_ptr + row * D_FF

    if row >= bs:
        tl.store(s_out_ptr + row, 1.0)
        z = tl.zeros([1024], dtype=tl.float32).to(tl.float8e4nv)
        for c0 in tl.static_range(0, D_FF, 1024):
            idx = c0 + offs_k
            m = idx < D_FF
            tl.store(q_base + idx, z, mask=m)
        return

    gh_b = gu_h_slot_ptr + row * GU_H_STRIDE
    e_row = row
    if VOCAB_CACHED > 0:
        tok = tl.load(tok_ptr + row).to(tl.int64)
        e_row = tl.minimum(tl.maximum(tok, 0), VOCAB_CACHED - 1)
    ge_b = gu_e_ptr + e_row * (2 * D_FF)

    amax = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, D_FF, 1024):
        idx = c0 + offs_k
        m = idx < D_FF
        g = (
            (
                tl.load(gh_b + idx, mask=m, other=0.0).to(tl.float32)
                + tl.load(ge_b + idx, mask=m, other=0.0).to(tl.float32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        u = (
            (
                tl.load(gh_b + D_FF + idx, mask=m, other=0.0).to(tl.float32)
                + tl.load(ge_b + D_FF + idx, mask=m, other=0.0).to(tl.float32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        act = ((g * tl.sigmoid(g)) * u).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(act), axis=0))

    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    tl.store(s_out_ptr + row, sc)

    for c0 in tl.static_range(0, D_FF, 1024):
        idx = c0 + offs_k
        m = idx < D_FF
        g = (
            (
                tl.load(gh_b + idx, mask=m, other=0.0).to(tl.float32)
                + tl.load(ge_b + idx, mask=m, other=0.0).to(tl.float32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        u = (
            (
                tl.load(gh_b + D_FF + idx, mask=m, other=0.0).to(tl.float32)
                + tl.load(ge_b + D_FF + idx, mask=m, other=0.0).to(tl.float32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        act = ((g * tl.sigmoid(g)) * u).to(tl.bfloat16).to(tl.float32)
        tl.store(
            q_base + idx,
            tl.clamp(act * inv_sc, -448.0, 448.0).to(tl.float8e4nv),
            mask=m,
        )


@triton.jit
def _tail_residual_rms_align_kernel(
    h_base_slot_ptr,  # [bs, H] bf16 (stride = H_BASE_STRIDE)
    down_out_ptr,  # [bs, H] bf16 (stride = H)
    rms_base_slot_ptr,  # [bs] fp32 (stride = RMS_STRIDE)
    tail_scale1_ptr,  # [1] fp32
    h_corr_out_ptr,  # [bs, H] bf16 (stride = OUT_STRIDE)
    H_BASE_STRIDE: tl.constexpr,
    RMS_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    H: tl.constexpr,
):
    """
    Bit-exact match to `DeepseekV4DSpine2BridgeModule.forward_tail_parallel_reference`:
      `m = (h_base.float() + tail_scales[1] * down_out.float()).to(bfloat16)`
      `rms_corr = sqrt(max(mean(m.float()^2), 1e-8))`
      `h_corr = (m.float() * (rms_base / rms_corr)).to(bfloat16)`
    """
    b = tl.program_id(0).to(tl.int64)
    rms_base = tl.load(rms_base_slot_ptr + b * RMS_STRIDE).to(tl.float32)
    ts1 = tl.load(tail_scale1_ptr).to(tl.float32)
    hb = h_base_slot_ptr + b * H_BASE_STRIDE
    do = down_out_ptr + b * H
    offs_k = tl.arange(0, 1024)

    sum_sq = tl.zeros([], dtype=tl.float32)
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        mask = idx < H
        hv = tl.load(hb + idx, mask=mask, other=0.0).to(tl.float32)
        dv = tl.load(do + idx, mask=mask, other=0.0).to(tl.float32)
        mv = (hv + ts1 * dv).to(tl.bfloat16).to(tl.float32)
        sum_sq += tl.sum(mv * mv, axis=0)

    rms_corr = tl.math.sqrt(tl.maximum(sum_sq * (1.0 / H), 1.0e-8))
    ratio = rms_base / rms_corr
    out_b = h_corr_out_ptr + b * OUT_STRIDE
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_k
        mask = idx < H
        hv = tl.load(hb + idx, mask=mask, other=0.0).to(tl.float32)
        dv = tl.load(do + idx, mask=mask, other=0.0).to(tl.float32)
        mv = (hv + ts1 * dv).to(tl.bfloat16).to(tl.float32)
        tl.store(out_b + idx, (mv * ratio).to(tl.bfloat16), mask=mask)


@triton.jit
def _fp8_cand_gather_dot_kernel(
    h_norm_ptr,
    cands_ptr,
    rep_w_fp8_ptr,
    rep_s_f32_ptr,
    scores_out_ptr,
    vocab_size,
    H_STRIDE: tl.constexpr,
    CAND_STRIDE_B: tl.constexpr,
    SCORE_STRIDE_B: tl.constexpr,
    H: tl.constexpr,
    K_CAND: tl.constexpr,
    TILE_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    offs_c = pid_t * TILE_K + tl.arange(0, TILE_K)
    c_mask = offs_c < K_CAND

    cids = tl.load(cands_ptr + pid_b * CAND_STRIDE_B + offs_c, mask=c_mask, other=0).to(
        tl.int64
    )
    cids = tl.minimum(tl.maximum(cids, 0), vocab_size - 1)
    w_scales = tl.load(rep_s_f32_ptr + cids, mask=c_mask, other=0.0).to(tl.float32)

    acc = tl.zeros([TILE_K], dtype=tl.float32)
    offs_d = tl.arange(0, BLOCK_D)
    h_base = h_norm_ptr + pid_b * H_STRIDE

    for d0 in range(0, H, BLOCK_D):
        d_idx = d0 + offs_d
        dm = d_idx < H
        hv = tl.load(h_base + d_idx, mask=dm, other=0.0).to(tl.float32)
        wv = tl.load(
            rep_w_fp8_ptr + cids[:, None] * H + d_idx[None, :],
            mask=c_mask[:, None] & dm[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wv * hv[None, :], axis=1)

    scores = acc * w_scales
    tl.store(scores_out_ptr + pid_b * SCORE_STRIDE_B + offs_c, scores, mask=c_mask)


_DSPINE_STEP_SEED_MULT = tl.constexpr(0x632BE59BD9B4E019)


@triton.jit
def _dspine_rotl32(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def _dspine_murmur3_mix(h, key):
    key *= 0xCC9E2D51
    key = _dspine_rotl32(key, 15)
    key *= 0x1B873593
    h ^= key
    h = _dspine_rotl32(h, 13)
    return h * 5 + 0xE6546B64


@triton.jit
def _dspine_murmur3_gumbel(seed, pos, offset):
    seed = seed.to(tl.int64)
    pos = pos.to(tl.int64)
    offset = offset.to(tl.uint32)
    h = (seed ^ seed).to(tl.uint32)
    h = _dspine_murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _dspine_murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _dspine_murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
    h = _dspine_murmur3_mix(h, offset)
    h ^= 16
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    h ^= h >> 16
    hi16 = (h >> 16).to(tl.int32)
    lo16 = (h & 0xFFFF).to(tl.int32)
    u = (
        hi16.to(tl.float32) * 1.52587890625e-05
        + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    )
    poly = 1.0 + u * (
        0.5
        + u
        * (
            (1.0 / 3.0)
            + u * (0.25 + u * (0.2 + u * ((1.0 / 6.0) + u * ((1.0 / 7.0) + u * 0.125))))
        )
    )
    neg_log1m_u = tl.where(
        u < 0.25, u * poly, -tl.log(tl.maximum(1.0 - u, 5.960464477539063e-08))
    )
    return -tl.log(tl.maximum(neg_log1m_u, 1.17549435e-38))


@triton.jit
def _dspine2_split_cand_dot(
    h_norm_ptr, cands_ptr, rep_w_fp8_ptr, partials_ptr, vocab_size,
    H_STRIDE: tl.constexpr, CAND_STRIDE_B: tl.constexpr,
    H: tl.constexpr, K_CAND: tl.constexpr, TILE_K: tl.constexpr,
    BLOCK_D: tl.constexpr, GROUP: tl.constexpr,
):
    # Keep exactly the same 256-wide dot product and FP32 summation order
    # as _fp8_cand_gather_dot_kernel. Increase CTA concurrency over D.
    pid_b = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_c = pid_t * TILE_K + tl.arange(0, TILE_K)
    c_mask = offs_c < K_CAND
    cids = tl.load(cands_ptr + pid_b * CAND_STRIDE_B + offs_c, mask=c_mask, other=0).to(
        tl.int64
    )
    cids = tl.minimum(tl.maximum(cids, 0), vocab_size - 1)
    offs_d = tl.arange(0, BLOCK_D)
    h_base = h_norm_ptr + pid_b * H_STRIDE
    out = partials_ptr + pid_b * ((H // BLOCK_D) * K_CAND)
    for k in tl.static_range(0, GROUP):
        part = pid_d * GROUP + k
        d_idx = part * BLOCK_D + offs_d
        dm = d_idx < H
        hv = tl.load(h_base + d_idx, mask=dm, other=0.0).to(tl.float32)
        wv = tl.load(
            rep_w_fp8_ptr + cids[:, None] * H + d_idx[None, :],
            mask=c_mask[:, None] & dm[None, :],
            other=0.0,
        ).to(tl.float32)
        partial = tl.sum(wv * hv[None, :], axis=1)
        tl.store(out + part * K_CAND + offs_c, partial, mask=c_mask)


@triton.jit
def _select_or_sample_cand_kernel(
    scores_ptr,
    partials_ptr,
    rep_scale_ptr,
    rep_vocab_size,
    N_PARTS: tl.constexpr,
    cands_ptr,
    step_temp_ptr,
    noise_offset_ptr,
    dp_out_ptr,
    out_toks_col_ptr,
    verify_col_ptr,
    out_ids_slot_ptr,
    out_sc_slot_ptr,
    noise_key,
    slot_idx,
    total_slots,
    SCORE_STRIDE_B: tl.constexpr,
    CAND_STRIDE_B: tl.constexpr,
    OUT_TOKS_STRIDE: tl.constexpr,
    VERIFY_STRIDE: tl.constexpr,
    OUT_IDS_STRIDE_B: tl.constexpr,
    OUT_SC_STRIDE_B: tl.constexpr,
    K_CAND: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SAMPLING: tl.constexpr,
    WRITE_OUT_TOKS: tl.constexpr,
    HAS_VERIFY_IDS: tl.constexpr,
    WRITE_TOPK_IDS: tl.constexpr,
    WRITE_TOPK_SCORES: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K_CAND
    cids = tl.load(cands_ptr + b * CAND_STRIDE_B + offs, mask=mask, other=0).to(
        tl.int64
    )
    if N_PARTS > 0:
        base = partials_ptr + b * (N_PARTS * K_CAND) + offs
        scales = tl.load(
            rep_scale_ptr + tl.minimum(tl.maximum(cids, 0), rep_vocab_size - 1),
            mask=mask,
            other=1.0,
        )
        sc = tl.zeros([BLOCK_K], dtype=tl.float32)
        for p in tl.static_range(0, N_PARTS):
            sc += tl.load(base + p * K_CAND, mask=mask, other=0.0)
        sc = tl.where(mask, sc * scales, float("-inf"))
    else:
        sc = tl.load(
            scores_ptr + b * SCORE_STRIDE_B + offs, mask=mask, other=float("-inf")
        ).to(tl.float32)
    if WRITE_TOPK_IDS:
        tl.store(out_ids_slot_ptr + b * OUT_IDS_STRIDE_B + offs, cids, mask=mask)
    if WRITE_TOPK_SCORES:
        tl.store(out_sc_slot_ptr + b * OUT_SC_STRIDE_B + offs, sc, mask=mask)

    eff_sc = sc
    if HAS_SAMPLING:
        temp = tl.load(step_temp_ptr + b).to(tl.float32)
        if temp > 0.0:
            seed = (
                noise_key.to(tl.int64)
                + tl.load(noise_offset_ptr).to(tl.int64) * _DSPINE_STEP_SEED_MULT
            )
            pos = b * total_slots + slot_idx
            gumbel = _dspine_murmur3_gumbel(seed, pos, offs).to(tl.float32)
            eff_sc = tl.where(mask, sc / temp + gumbel, float("-inf")).to(tl.float32)

    best_idx = tl.argmax(eff_sc, axis=0)
    tok = tl.sum(tl.where(offs == best_idx, cids, 0), axis=0)
    tl.store(dp_out_ptr + b, tok)
    if WRITE_OUT_TOKS:
        tl.store(out_toks_col_ptr + b * OUT_TOKS_STRIDE, tok)
    if HAS_VERIFY_IDS:
        tl.store(verify_col_ptr + b * VERIFY_STRIDE, tok)


def sample_topk_slot_triton(
    scores: torch.Tensor,
    cands: torch.Tensor,
    *,
    step_temperatures: Optional[torch.Tensor] = None,
    noise_key: int = 0,
    noise_offset: Optional[torch.Tensor] = None,
    slot_idx: int = 0,
    total_slots: int = 8,
    out_dp: Optional[torch.Tensor] = None,
    out_toks_col: Optional[torch.Tensor] = None,
    out_verify_col: Optional[torch.Tensor] = None,
    out_topk_ids_slot: Optional[torch.Tensor] = None,
    out_topk_sc_slot: Optional[torch.Tensor] = None,
    dot_partials: Optional[torch.Tensor] = None,
    dot_scales: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    bs, k_cand = scores.shape
    if out_dp is None:
        out_dp = torch.empty((bs,), dtype=torch.long, device=scores.device)
    if bs == 0:
        return out_dp
    block_k = triton.next_power_of_2(max(16, int(k_cand)))
    has_samp = (step_temperatures is not None) and (noise_offset is not None)
    w_toks = out_toks_col is not None
    w_ver = out_verify_col is not None
    w_ids = out_topk_ids_slot is not None
    w_sc = out_topk_sc_slot is not None
    n_dot_parts = 0
    if dot_partials is not None:
        assert dot_scales is not None and dot_partials.ndim == 3 and dot_partials.is_contiguous()
        assert dot_partials.shape[0] == bs and dot_partials.shape[2] == k_cand
        n_dot_parts = int(dot_partials.shape[1])
    _select_or_sample_cand_kernel[(bs,)](
        scores,
        dot_partials if dot_partials is not None else scores,
        dot_scales if dot_scales is not None else scores,
        int(dot_scales.shape[0]) if dot_scales is not None else 0,
        n_dot_parts,
        cands,
        step_temperatures if has_samp else scores,
        noise_offset if has_samp else cands,
        out_dp,
        out_toks_col if w_toks else out_dp,
        out_verify_col if w_ver else out_dp,
        out_topk_ids_slot if w_ids else cands,
        out_topk_sc_slot if w_sc else scores,
        int(noise_key),
        int(slot_idx),
        int(total_slots),
        SCORE_STRIDE_B=int(scores.stride(0)),
        CAND_STRIDE_B=int(cands.stride(0)),
        OUT_TOKS_STRIDE=int(out_toks_col.stride(0)) if w_toks else 1,
        VERIFY_STRIDE=int(out_verify_col.stride(0)) if w_ver else 1,
        OUT_IDS_STRIDE_B=int(out_topk_ids_slot.stride(0)) if w_ids else 1,
        OUT_SC_STRIDE_B=int(out_topk_sc_slot.stride(0)) if w_sc else 1,
        K_CAND=int(k_cand),
        BLOCK_K=int(block_k),
        HAS_SAMPLING=has_samp,
        WRITE_OUT_TOKS=w_toks,
        HAS_VERIFY_IDS=w_ver,
        WRITE_TOPK_IDS=w_ids,
        WRITE_TOPK_SCORES=w_sc,
        num_warps=2 if block_k <= 64 else 4,
    )
    return out_dp


def execute_fused_dsv4_tail_walk(
    *,
    bridge,
    h_base_3d: torch.Tensor,  # [bs, B, H] bf16 (ALREADY post-`stage2.norm`)
    p1_cands: torch.Tensor,  # [bs, B - 1, K] int64
    s0_cands: torch.Tensor,  # [bs, K] int64
    s0_vals: torch.Tensor,  # [bs, K] bf16/fp32
    full_embed_weight: torch.Tensor,  # [vocab_size, H] bf16
    full_lm_head_weight: torch.Tensor,  # [vocab_size, H] bf16
    rep_w_fp8: torch.Tensor,  # [vocab_size, H] float8_e4m3fn
    rep_s_f32: torch.Tensor,  # [vocab_size] fp32
    out_toks_buf: Optional[torch.Tensor] = None,  # [bs, B] int64
    out_verify_ids: Optional[torch.Tensor] = None,  # [bs, B + 1] int64
    verify_anchor_ids: Optional[torch.Tensor] = None,  # [bs] int64
    step_temperatures: Optional[torch.Tensor] = None,  # [bs] fp32
    noise_key: int = 0,
    noise_offset: Optional[torch.Tensor] = None,  # [1] int64
    out_topk_ids: Optional[torch.Tensor] = None,  # [bs, B, K] int64
    out_topk_logits: Optional[torch.Tensor] = None,  # [bs, B, K] fp32
) -> torch.Tensor:
    """
    Zero-AllReduce CUDA-Graph-captured Single-Vocab `E` 1-Hop SwiGLU Tail walk:
      - Hoists `gu_h = W_gu_h @ tail_h_norm(h_base[:, 1:8])` into 1 batched SM90 FP8 GEMM!
      - Walks `s = 1..7` with L2-resident FP8 `W_gu_e` & `tail_down_proj`, exact FP32 RMS
        alignment (`h_corr = m * (rms_base / rms(m))`), and Rowwise-FP8 Top-K scoring!
    """
    bs, b_slots, hidden = h_base_3d.shape
    head_topk = int(p1_cands.shape[-1])
    device = h_base_3d.device
    out_toks = (
        out_toks_buf
        if out_toks_buf is not None
        else torch.empty((bs, b_slots), dtype=torch.long, device=device)
    )
    if bs == 0:
        return out_toks

    bundle = ensure_qsp_bridge_fp8_bundle(
        bridge, full_embed_weight, full_lm_head_weight
    )
    full_emb = bundle["full_embed"]
    vocab_size = int(rep_w_fp8.shape[0])
    d_ff = int(bridge.tail_intermediate_size)
    eps = float(bridge.eps)

    has_verify_out = (out_verify_ids is not None) and (verify_anchor_ids is not None)
    has_sampling = (step_temperatures is not None) and (noise_offset is not None)
    want_topk_out = (out_topk_ids is not None) and (out_topk_logits is not None)

    # 1. Select / sample Slot-0 `y_0` directly from Pass-1 `(s0_vals, s0_cands)`
    if has_sampling or want_topk_out:
        eff_d0 = sample_topk_slot_triton(
            s0_vals,
            s0_cands,
            step_temperatures=step_temperatures if has_sampling else None,
            noise_key=noise_key,
            noise_offset=noise_offset if has_sampling else None,
            slot_idx=0,
            total_slots=b_slots,
            out_dp=None,
            out_topk_ids_slot=out_topk_ids[:bs, 0, :] if want_topk_out else None,
            out_topk_sc_slot=out_topk_logits[:bs, 0, :] if want_topk_out else None,
        )
    else:
        eff_d0 = s0_cands[:, 0]

    # 2. Hoist `gu_h` across all 7 proposal slots in 1 batched FP8 Tensor-Core GEMM!
    gu_h = fp8_linear_dynamic(
        h_base_3d[:, 1:, :].reshape(bs * (b_slots - 1), hidden),
        bundle["tail_gu_h_fp8"],
        norm_weight=bridge.tail_h_norm.weight,
        eps=eps,
        do_norm=True,
    ).view(bs, b_slots - 1, 2 * d_ff)

    rms_base = torch.empty((bs, b_slots - 1), dtype=torch.float32, device=device)
    dp_buf = torch.empty((bs,), dtype=torch.long, device=device)
    _init_tail_slot0_and_rms_kernel[(bs, b_slots - 1)](
        h_base_3d,
        eff_d0,
        verify_anchor_ids if has_verify_out else eff_d0,
        rms_base,
        dp_buf,
        out_toks,
        out_verify_ids if has_verify_out else out_toks,
        D0_STRIDE=int(eff_d0.stride(0)),
        ANC_STRIDE=int(verify_anchor_ids.stride(0)) if has_verify_out else 1,
        OUT_TOKS_STRIDE=int(out_toks.stride(0)),
        VERIFY_STRIDE=int(out_verify_ids.stride(0)) if has_verify_out else 1,
        B=b_slots,
        H=hidden,
        HAS_VERIFY_IDS=has_verify_out,
        num_warps=8,
    )

    # Pre-allocate static step scratch buffers reused across all 7 steps
    m_pad = max(16, ((bs + 15) // 16) * 16)
    q_e = torch.empty((m_pad, hidden), dtype=torch.float8_e4m3fn, device=device)
    s_e = torch.empty((m_pad, 1), dtype=torch.float32, device=device)
    q_act = torch.empty((m_pad, d_ff), dtype=torch.float8_e4m3fn, device=device)
    s_act = torch.empty((m_pad, 1), dtype=torch.float32, device=device)
    h_corr_step = torch.empty((bs, hidden), dtype=torch.bfloat16, device=device)

    q_gue_t, sc_gue = bundle["tail_gu_e_fp8"]
    q_dn_t, sc_dn = bundle["tail_down_fp8"]

    gu_cache = bundle.get("tail_gu_e_cache")
    hw_prof = get_draft_hw_profile(device)
    tile_k = hw_prof.cand_tile
    raw_group = os.environ.get("SGLANG_DSPINE2_DOT_GROUP", "").strip()
    dot_partials = None
    dot_group = 0
    n_d_blocks = hidden // 256
    if 1 <= head_topk <= 128 and hidden >= 256 and (hidden % 256) == 0:
        if raw_group:
            g_req = int(raw_group)
            if g_req > 0 and (n_d_blocks % g_req) == 0:
                dot_group = g_req
        else:
            target_splits = max(1, int(hw_prof.dot_target_splits))
            for cand_g in range(1, n_d_blocks + 1):
                if (n_d_blocks % cand_g) == 0 and (n_d_blocks // cand_g) <= target_splits:
                    dot_group = cand_g
                    break
        if dot_group > 0 and (n_d_blocks // dot_group) > 1:
            dot_partials = torch.empty(
                (bs, n_d_blocks // dot_group, head_topk),
                dtype=torch.float32,
                device=device,
            )
    num_k_tiles = (head_topk + tile_k - 1) // tile_k
    step_scores = (
        out_topk_logits[:bs, 1:, :]
        if want_topk_out
        else torch.empty((bs, head_topk), dtype=torch.float32, device=device)
    )

    for j in range(1, b_slots):
        if gu_cache is not None:
            gu_e = gu_cache
        else:
            _gather_embed_rmsnorm_fp8_kernel[(m_pad,)](
                dp_buf,
                full_emb,
                bridge.tail_embed_norm.weight,
                q_e,
                s_e,
                bs=bs,
                vocab_size=int(full_emb.shape[0]),
                H=hidden,
                EPS=eps,
                num_warps=8,
            )
            gu_e = scaled_fp8_skinny_mm(
                q_e,
                q_gue_t,
                scale_a=s_e,
                scale_b=sc_gue,
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            )[:bs]

        _fused_add_swiglu_fp8_kernel[(m_pad,)](
            gu_h[:, j - 1, :],
            gu_e,
            q_act,
            s_act,
            bs=bs,
            tok_ptr=dp_buf,
            VOCAB_CACHED=vocab_size if gu_cache is not None else 0,
            GU_H_STRIDE=int(gu_h.stride(0)),
            D_FF=d_ff,
            num_warps=8,
        )
        down_out = scaled_fp8_skinny_mm(
            q_act,
            q_dn_t,
            scale_a=s_act,
            scale_b=sc_dn,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )[:bs]

        _tail_residual_rms_align_kernel[(bs,)](
            h_base_3d[:, j, :],
            down_out,
            rms_base[:, j - 1],
            bridge.tail_scales_1d[1:2],
            h_corr_step,
            H_BASE_STRIDE=int(h_base_3d.stride(0)),
            RMS_STRIDE=int(rms_base.stride(0)),
            OUT_STRIDE=int(h_corr_step.stride(0)),
            H=hidden,
            num_warps=8,
        )

        cand_j = p1_cands[:, j - 1, :]
        sc_dst = step_scores[:, j - 1, :] if want_topk_out else step_scores
        if dot_partials is not None:
            _dspine2_split_cand_dot[(bs, num_k_tiles, n_d_blocks // dot_group)](
                h_corr_step,
                cand_j,
                rep_w_fp8,
                dot_partials,
                vocab_size,
                H_STRIDE=int(h_corr_step.stride(0)),
                CAND_STRIDE_B=int(cand_j.stride(0)),
                H=hidden,
                K_CAND=head_topk,
                TILE_K=tile_k,
                BLOCK_D=256,
                GROUP=dot_group,
                num_warps=max(1, tile_k // 4),
            )
        else:
            _fp8_cand_gather_dot_kernel[(bs, num_k_tiles)](
                h_corr_step,
                cand_j,
                rep_w_fp8,
                rep_s_f32,
                sc_dst,
                vocab_size=vocab_size,
                H_STRIDE=int(h_corr_step.stride(0)),
                CAND_STRIDE_B=int(cand_j.stride(0)),
                SCORE_STRIDE_B=int(sc_dst.stride(0)),
                H=hidden,
                K_CAND=head_topk,
                TILE_K=tile_k,
                BLOCK_D=256,
                num_warps=max(1, tile_k // 4),
            )

        sample_topk_slot_triton(
            sc_dst,
            cand_j,
            step_temperatures=step_temperatures if has_sampling else None,
            noise_key=noise_key,
            noise_offset=noise_offset if has_sampling else None,
            slot_idx=j,
            total_slots=b_slots,
            out_dp=dp_buf,
            out_toks_col=out_toks[:, j],
            out_verify_col=out_verify_ids[:, j + 1] if has_verify_out else None,
            out_topk_ids_slot=out_topk_ids[:bs, j, :] if want_topk_out else None,
            out_topk_sc_slot=sc_dst if dot_partials is not None and want_topk_out else None,
            dot_partials=dot_partials,
            dot_scales=rep_s_f32 if dot_partials is not None else None,
        )

    if has_sampling:
        noise_offset.add_(1)

    return out_toks


# ============================================================================
# 7. Target-Side 4-Aux Fusion, Static Context Staging, Verify & Hybrid SWA Commit
# ============================================================================


@triton.jit
def _aux_4way_rmsnorm_fp8_kernel(
    aux_ptr,
    norm_w4_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    n_rows,
    stride_aux_n,
    H: tl.constexpr,
    eps: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_k = tl.arange(0, 1024)
    out_b = out_fp8_ptr + row * (4 * H)

    if row >= n_rows:
        tl.store(out_scale_ptr + row, 1.0)
        z = tl.zeros([1024], dtype=tl.float32).to(tl.float8e4nv)
        for i in tl.static_range(0, 4):
            oi = out_b + i * H
            for c0 in tl.static_range(0, H, 1024):
                idx = c0 + offs_k
                m = idx < H
                tl.store(oi + idx, z, mask=m)
        return

    a_base = aux_ptr + row * stride_aux_n

    rstds0 = 0.0
    rstds1 = 0.0
    rstds2 = 0.0
    rstds3 = 0.0
    for i in tl.static_range(0, 4):
        s_sq = tl.zeros([], dtype=tl.float32)
        bi = a_base + i * H
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            v = tl.load(bi + idx, mask=m, other=0.0).to(tl.float32)
            s_sq += tl.sum(v * v, axis=0)
        rs = tl.math.rsqrt(s_sq * (1.0 / H) + eps)
        if i == 0:
            rstds0 = rs
        elif i == 1:
            rstds1 = rs
        elif i == 2:
            rstds2 = rs
        else:
            rstds3 = rs

    amax = tl.zeros([], dtype=tl.float32)
    for i in tl.static_range(0, 4):
        rs = (
            rstds0 if i == 0 else (rstds1 if i == 1 else (rstds2 if i == 2 else rstds3))
        )
        bi = a_base + i * H
        wi = norm_w4_ptr + i * H
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            v = tl.load(bi + idx, mask=m, other=0.0).to(tl.float32) * rs
            w = tl.load(wi + idx, mask=m, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(v * w), axis=0))

    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    tl.store(out_scale_ptr + row, sc)

    for i in tl.static_range(0, 4):
        rs = (
            rstds0 if i == 0 else (rstds1 if i == 1 else (rstds2 if i == 2 else rstds3))
        )
        bi = a_base + i * H
        wi = norm_w4_ptr + i * H
        oi = out_b + i * H
        for c0 in tl.static_range(0, H, 1024):
            idx = c0 + offs_k
            m = idx < H
            v = tl.load(bi + idx, mask=m, other=0.0).to(tl.float32) * rs
            w = tl.load(wi + idx, mask=m, other=0.0).to(tl.float32)
            q = tl.clamp((v * w) * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(oi + idx, q, mask=m)


@triton.jit
def _aux_rmsnorm_bf16(
    x, norm, out, stride_row, stride_layer, stride_col,
    H: tl.constexpr, N: tl.constexpr, EPS: tl.constexpr,
):
    row = tl.program_id(0)
    layer = tl.program_id(1)
    col = tl.arange(0, N)
    valid = col < H
    a = tl.load(x + row * stride_row + layer * stride_layer + col * stride_col,
                mask=valid, other=0.0).to(tl.float32)
    weight = tl.load(norm + layer * H + col, mask=valid, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a, axis=0) / H + EPS)
    tl.store(out + (4 * row + layer) * H + col, (a * inv) * weight, mask=valid)


def fused_multi_layer_hidden_fusion_forward(
    mod,
    h_l40: torch.Tensor,
    aux_hidden: torch.Tensor,
) -> torch.Tensor:
    """BF16 by default, opt-in FP8 for `MultiLayerHiddenFusionInference.forward` (`[N, 20480] -> [N, 1024] -> [N, 5120]`)."""
    n_rows, hidden = h_l40.shape
    if n_rows == 0:
        return h_l40

    if os.environ.get("SGLANG_DSPINE2_AUX_FP8", "0") != "1":
        # Normalize all four auxiliary layers in one launch, without FP8 rounding.
        weights = torch.stack([nm.weight for nm in mod.aux_norms]).contiguous()
        aux = aux_hidden.reshape(n_rows, 4, hidden)
        normalized = torch.empty((n_rows, 4 * hidden), device=h_l40.device,
                                 dtype=mod.down.weight.dtype)
        _aux_rmsnorm_bf16[(n_rows, 4)](
            aux, weights, normalized, *aux.stride(), H=hidden,
            N=triton.next_power_of_2(hidden), EPS=float(mod.aux_norms[0].eps),
            num_warps=8,
        )
        latent = F.silu(mod.down(normalized).float())
        gate = torch.sigmoid(mod.gate(mod.l40_norm(h_l40).to(mod.gate.weight.dtype)).float())
        delta = mod.up((latent * gate).to(mod.up.weight.dtype))
        return (h_l40.float() + delta.float()).to(h_l40.dtype)
    cache = getattr(mod, "_fast_fp8_down_cache", None)
    if cache is None:
        w4 = (
            torch.stack([nm.weight.data for nm in mod.aux_norms], dim=0)
            .to(torch.bfloat16)
            .contiguous()
        )
        q_down_t, w_scale_row = quantize_weight_fp8_colmajor(mod.down.weight.data)
        cache = (w4, q_down_t, w_scale_row)
        mod._fast_fp8_down_cache = cache

    w4, q_down_t, w_scale_row = cache
    aux_3d = aux_hidden if aux_hidden.stride(-2) == hidden else aux_hidden.contiguous()
    m_pad = max(16, ((n_rows + 15) // 16) * 16)
    q_aux = torch.empty(
        (m_pad, 4 * hidden), dtype=torch.float8_e4m3fn, device=h_l40.device
    )
    s_aux = torch.empty((m_pad, 1), dtype=torch.float32, device=h_l40.device)

    _aux_4way_rmsnorm_fp8_kernel[(m_pad,)](
        aux_3d,
        w4,
        q_aux,
        s_aux,
        n_rows=n_rows,
        stride_aux_n=int(aux_3d.stride(0)),
        H=hidden,
        eps=float(mod.aux_norms[0].eps),
        num_warps=8,
    )

    down_out = scaled_fp8_skinny_mm(
        q_aux,
        q_down_t,
        scale_a=s_aux,
        scale_b=w_scale_row,
        out_dtype=torch.float32,
        use_fast_accum=True,
    )[:n_rows]
    a_lat = F.silu(down_out)
    w_dtype = mod.gate.weight.dtype
    g = torch.sigmoid(mod.gate(mod.l40_norm(h_l40).to(w_dtype)).float())
    delta = mod.up((a_lat * g).to(mod.up.weight.dtype)).float()
    return (h_l40.float() + delta).to(h_l40.dtype)


@triton.jit
def _stage_ctx_direct_kernel(
    src_req_idx_ptr,
    src_anchor_pos_ptr,
    src_hidden_table_ptr,
    src_sparse_table_ptr,
    dst_req_idx_ptr,
    dst_anchor_pos_ptr,
    dst_prev_h_ptr,
    dst_sparse_ptr,
    bs,
    max_reqs,
    H: tl.constexpr,
    K_COPY: tl.constexpr,
    SRC_K_STRIDE: tl.constexpr,
    DST_K_STRIDE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INDIRECT_TABLES: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    if b >= bs:
        tl.store(dst_req_idx_ptr + b, 0)
        tl.store(dst_anchor_pos_ptr + b, 0)
        return

    r = tl.load(src_req_idx_ptr + b).to(tl.int64)
    apos = tl.load(src_anchor_pos_ptr + b).to(tl.int64)
    tl.store(dst_req_idx_ptr + b, r)
    tl.store(dst_anchor_pos_ptr + b, apos)

    tbl_row = tl.minimum(tl.maximum(r, 0), max_reqs - 1) if INDIRECT_TABLES else b
    offs_h = tl.arange(0, 1024)
    src_h = src_hidden_table_ptr + tbl_row * H
    dst_h = dst_prev_h_ptr + b * H
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_h
        m = idx < H
        tl.store(dst_h + idx, tl.load(src_h + idx, mask=m, other=0.0), mask=m)

    offs_s = tl.arange(0, BLOCK_K)
    src_s = src_sparse_table_ptr + tbl_row * SRC_K_STRIDE
    dst_s = dst_sparse_ptr + b * DST_K_STRIDE
    for s0 in tl.static_range(0, K_COPY, BLOCK_K):
        s_idx = s0 + offs_s
        sm = s_idx < K_COPY
        tl.store(dst_s + s_idx, tl.load(src_s + s_idx, mask=sm, other=-1), mask=sm)


def triton_stage_static_context_direct(
    *,
    req_pool_indices: torch.Tensor,
    anchor_positions: torch.Tensor,
    hidden_source: torch.Tensor,
    sparse_source: torch.Tensor,
    indirect_tables: bool,
    bufs: dict,
    bs: int,
    pad_bs: int,
) -> None:
    """Single-launch pre-graph staging of request context & zero-padding `[bs : pad_bs]`."""
    end_pad = min(max(int(pad_bs), int(bs)), int(bufs["cap_bs"]))
    if end_pad <= 0:
        return
    hidden = int(bufs["anchor_prev_hidden"].shape[1])
    dst_k_stride = int(bufs["anchor_sparse_slots"].shape[1])
    src_k_stride = int(sparse_source.shape[1])
    k_copy = min(dst_k_stride, src_k_stride, int(bufs["sparse_topk"]))
    block_k = 256 if k_copy <= 256 else 512
    _stage_ctx_direct_kernel[(end_pad,)](
        req_pool_indices,
        anchor_positions,
        hidden_source,
        sparse_source,
        bufs["req_pool_indices"],
        bufs["anchor_positions"],
        bufs["anchor_prev_hidden"],
        bufs["anchor_sparse_slots"],
        bs=int(bs),
        max_reqs=int(hidden_source.shape[0]),
        H=hidden,
        K_COPY=k_copy,
        SRC_K_STRIDE=src_k_stride,
        DST_K_STRIDE=dst_k_stride,
        BLOCK_K=block_k,
        INDIRECT_TABLES=bool(indirect_tables),
        num_warps=8,
    )


@triton.jit
def _union_l32_l36_512_kernel(
    l36_ptr,
    l32_ptr,
    out_ptr,
    L36_S0: tl.constexpr,
    L32_S0: tl.constexpr,
    OUT_S0: tl.constexpr,
    EXTRA_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 512)
    l36_base = l36_ptr + row * L36_S0
    l32_base = l32_ptr + row * L32_S0
    out_base = out_ptr + row * OUT_S0

    v36 = tl.load(l36_base + offs).to(tl.int32)
    tl.store(out_base + offs, v36)

    v32 = tl.load(l32_base + offs).to(tl.int32)
    novel = v32 >= 0
    offs_32 = tl.arange(0, 32)
    for c0 in tl.static_range(0, 512, 32):
        t36 = tl.load(l36_base + c0 + offs_32).to(tl.int32)
        hit = tl.sum((v32[:, None] == t36[None, :]).to(tl.int32), axis=1) > 0
        novel = novel & (~hit)

    tl.store(out_base + 512 + offs, -1, mask=offs < EXTRA_K)
    rank_1based = tl.cumsum(novel.to(tl.int32), axis=0)
    dst_off = rank_1based - 1
    write_m = novel & (dst_off < EXTRA_K)
    tl.store(out_base + 512 + dst_off, v32, mask=write_m)


def triton_union_l32_l36_indices(
    l36: torch.Tensor, l32: torch.Tensor, target_k: int
) -> torch.Tensor:
    """1-launch order-preserving union of L36 and novel L32 sparse KV indices."""
    n_rows = int(l36.shape[0])
    out_k = int(target_k)
    out = torch.empty((n_rows, out_k), dtype=torch.int32, device=l36.device)
    if n_rows == 0:
        return out
    extra_k = out_k - 512
    _union_l32_l36_512_kernel[(n_rows,)](
        l36,
        l32,
        out,
        L36_S0=int(l36.stride(0)),
        L32_S0=int(l32.stride(0)),
        OUT_S0=int(out.stride(0)),
        EXTRA_K=extra_k,
        num_warps=4,
    )
    return out


@triton.jit
def _record_verify_fused_kernel(
    req_idx_ptr,
    commit_lens_ptr,
    qo_indptr_ptr,
    final_hidden_ptr,
    l36_buf_ptr,
    l32_buf_ptr,
    dst_hidden_ptr,
    dst_sparse_ptr,
    VERIFY_W: tl.constexpr,
    H: tl.constexpr,
    HIDDEN_STRIDE: tl.constexpr,
    L36_STRIDE: tl.constexpr,
    L32_STRIDE: tl.constexpr,
    DST_SPARSE_STRIDE: tl.constexpr,
    SPARSE_TOPK: tl.constexpr,
    EXTRA_K: tl.constexpr,
    RUN_COMPACT: tl.constexpr,
    HIDDEN_IS_COMPACT: tl.constexpr,
    HAS_UNION_L32: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(req_idx_ptr + b).to(tl.int64)
    cl = tl.load(commit_lens_ptr + b).to(tl.int64)
    cl = tl.minimum(tl.maximum(cl, 1), VERIFY_W)

    strided_row = b * VERIFY_W + (cl - 1)
    if RUN_COMPACT:
        hook_row = tl.load(qo_indptr_ptr + b).to(tl.int64) + (cl - 1)
    else:
        hook_row = strided_row
    hidden_row = hook_row if HIDDEN_IS_COMPACT else strided_row

    offs_h = tl.arange(0, 1024)
    src_h = final_hidden_ptr + hidden_row * HIDDEN_STRIDE
    dst_h = dst_hidden_ptr + req * H
    for c0 in tl.static_range(0, H, 1024):
        idx = c0 + offs_h
        m = idx < H
        tl.store(
            dst_h + idx,
            tl.load(src_h + idx, mask=m, other=0.0).to(tl.bfloat16),
            mask=m,
        )

    offs_512 = tl.arange(0, 512)
    l36_base = l36_buf_ptr + hook_row * L36_STRIDE
    dst_s = dst_sparse_ptr + req * DST_SPARSE_STRIDE

    if HAS_UNION_L32:
        v36 = tl.load(l36_base + offs_512).to(tl.int32)
        tl.store(dst_s + offs_512, v36)

        l32_base = l32_buf_ptr + hook_row * L32_STRIDE
        v32 = tl.load(l32_base + offs_512).to(tl.int32)
        novel = v32 >= 0
        offs_32 = tl.arange(0, 32)
        for c0 in tl.static_range(0, 512, 32):
            t36 = tl.load(l36_base + c0 + offs_32).to(tl.int32)
            hit = tl.sum((v32[:, None] == t36[None, :]).to(tl.int32), axis=1) > 0
            novel = novel & (~hit)

        tl.store(dst_s + 512 + offs_512, -1, mask=offs_512 < EXTRA_K)
        rank_1based = tl.cumsum(novel.to(tl.int32), axis=0)
        dst_off = rank_1based - 1
        write_m = novel & (dst_off < EXTRA_K)
        tl.store(dst_s + 512 + dst_off, v32, mask=write_m)
    else:
        m_copy = offs_512 < SPARSE_TOPK
        v36 = tl.load(l36_base + offs_512, mask=m_copy, other=-1).to(tl.int32)
        tl.store(dst_s + offs_512, v36, mask=m_copy)


def triton_record_verify_fused(
    *,
    req_pool_indices: torch.Tensor,
    commit_lens: torch.Tensor,
    qo_indptr_device: Optional[torch.Tensor],
    final_hidden: torch.Tensor,
    hidden_is_compact: bool,
    verify_l36_buf: torch.Tensor,
    verify_l32_buf: Optional[torch.Tensor],
    dst_last_hidden: torch.Tensor,
    dst_last_sparse_slots: torch.Tensor,
    bs: int,
    verify_w: int,
    sparse_topk: int,
    run_compact: bool,
    has_union_l32: bool,
) -> None:
    """1-launch fused verify predecessor hidden & `union_l32_l36` sparse slot commit."""
    if bs <= 0:
        return
    extra_k = max(0, int(sparse_topk) - 512)
    _record_verify_fused_kernel[(bs,)](
        req_pool_indices,
        commit_lens,
        qo_indptr_device if run_compact else req_pool_indices,
        final_hidden,
        verify_l36_buf,
        verify_l32_buf if has_union_l32 else verify_l36_buf,
        dst_last_hidden,
        dst_last_sparse_slots,
        VERIFY_W=int(verify_w),
        H=int(dst_last_hidden.shape[1]),
        HIDDEN_STRIDE=int(final_hidden.stride(0)),
        L36_STRIDE=int(verify_l36_buf.stride(0)),
        L32_STRIDE=int(verify_l32_buf.stride(0)) if has_union_l32 else 1,
        DST_SPARSE_STRIDE=int(dst_last_sparse_slots.stride(0)),
        SPARSE_TOPK=int(sparse_topk),
        EXTRA_K=extra_k,
        RUN_COMPACT=bool(run_compact),
        HIDDEN_IS_COMPACT=bool(hidden_is_compact),
        HAS_UNION_L32=bool(has_union_l32),
        num_warps=4,
    )


@triton.jit
def _fused_3stage_swa_norm_rope_dequant_scatter_kernel(
    k_raw_ptr,
    kv_scale_ptr,
    freqs_real_ptr,
    positions_ptr,
    swa_locs_ptr,
    valid_mask_ptr,
    buf0_u8_ptr,
    buf0_fp8_ptr,
    buf1_u8_ptr,
    buf1_fp8_ptr,
    buf2_u8_ptr,
    buf2_fp8_ptr,
    swa_pool_ptr,
    max_pos,
    swa_pool_size,
    num_pages,
    page_stride: tl.constexpr,
    page_size: tl.constexpr,
    eps: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    IS_RESIDUAL: tl.constexpr,
    IS_NEW_LAYOUT: tl.constexpr,
    IS_UNIFORM_FP8: tl.constexpr,
    IS_V4_LAYOUT: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
):
    tok_i = tl.program_id(0).to(tl.int64)
    st_i = tl.program_id(1).to(tl.int64)

    if HAS_VALID_MASK:
        vm = tl.load(valid_mask_ptr + tok_i).to(tl.int1)
        if not vm:
            return

    s_loc = tl.load(swa_locs_ptr + tok_i).to(tl.int64)
    if (s_loc < 0) | (s_loc >= swa_pool_size):
        return

    offs_512 = tl.arange(0, 512)
    k = tl.load(k_raw_ptr + (tok_i * NUM_STAGES + st_i) * 512 + offs_512).to(tl.float32)
    sc_w = tl.load(kv_scale_ptr + st_i * 512 + offs_512).to(tl.bfloat16).to(tl.float32)

    rstd = tl.math.rsqrt(tl.sum(k * k, axis=0) * (1.0 / 512.0) + eps)
    k = (
        ((k * rstd).to(tl.bfloat16).to(tl.float32) * sc_w)
        .to(tl.bfloat16)
        .to(tl.float32)
    )

    pos = tl.load(positions_ptr + tok_i).to(tl.int64)
    pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)
    offs_256 = tl.arange(0, 256)
    is_rope = offs_256 >= 224
    r_idx = tl.maximum(offs_256 - 224, 0)
    f_base = freqs_real_ptr + pos * 64
    cos = tl.load(f_base + r_idx * 2, mask=is_rope, other=1.0)
    sin = tl.load(f_base + r_idx * 2 + 1, mask=is_rope, other=0.0)

    xe, xo = tl.split(tl.reshape(k, [256, 2]))
    ye = (xe * cos - xo * sin).to(tl.bfloat16).to(tl.float32)
    yo = (xe * sin + xo * cos).to(tl.bfloat16).to(tl.float32)
    proj = tl.reshape(tl.join(ye, yo), [512])

    if IS_RESIDUAL:
        if st_i == 0:
            pages_u8 = buf0_u8_ptr
            pages_fp8 = buf0_fp8_ptr
        elif st_i == 1:
            pages_u8 = buf1_u8_ptr
            pages_fp8 = buf1_fp8_ptr
        else:
            pages_u8 = buf2_u8_ptr
            pages_fp8 = buf2_fp8_ptr
        if IS_UNIFORM_FP8:
            tgt_kv = (
                tl.load(pages_fp8 + s_loc * 512 + offs_512)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
        else:
            page_idx = s_loc // page_size
            in_page = s_loc - page_idx * page_size
            if page_idx < num_pages:
                page_base = page_idx * page_stride
                if IS_V4_LAYOUT:
                    data_base = page_base + in_page * 576
                    scale_base = page_base + page_size * 576 + in_page * 8
                    is_nope = offs_512 < 448
                    is_rope_kv = offs_512 >= 448
                    nope_f = tl.load(
                        pages_fp8 + data_base + offs_512, mask=is_nope, other=0.0
                    ).to(tl.float32)
                    grp = tl.minimum(offs_512 // 64, 6)
                    s_u8 = tl.load(
                        pages_u8 + scale_base + grp, mask=is_nope, other=127
                    ).to(tl.int32)
                    sc_v4 = tl.math.exp2((s_u8 - 127).to(tl.float32))
                    nope_bf16 = (nope_f * sc_v4).to(tl.bfloat16)
                    rope_boff = data_base + 448 + tl.maximum(offs_512 - 448, 0) * 2
                    lo_b = tl.load(pages_u8 + rope_boff, mask=is_rope_kv, other=0).to(
                        tl.uint16
                    )
                    hi_b = tl.load(
                        pages_u8 + rope_boff + 1, mask=is_rope_kv, other=0
                    ).to(tl.uint16)
                    rope_bf16 = (lo_b | (hi_b << 8)).to(tl.bfloat16, bitcast=True)
                    tgt_kv = tl.where(is_nope, nope_bf16, rope_bf16).to(tl.float32)
                else:
                    if IS_NEW_LAYOUT:
                        data_base = page_base + in_page * 528
                        scale_base = data_base + 512
                    else:
                        data_base = page_base + in_page * 512
                        scale_base = page_base + page_size * 512 + in_page * 16
                    vals = (
                        tl.load(pages_fp8 + data_base + offs_512)
                        .to(tl.bfloat16)
                        .to(tl.float32)
                    )
                    e_u8 = tl.load(pages_u8 + scale_base + tl.arange(0, 16)).to(
                        tl.int32
                    )
                    sc_e = (
                        tl.where(
                            (e_u8 > 0) & (e_u8 < 255),
                            (e_u8 << 23).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        .to(tl.bfloat16)
                        .to(tl.float32)
                    )
                    tgt_kv = tl.reshape(
                        tl.reshape(vals, [16, 32]) * tl.reshape(sc_e, [16, 1]), [512]
                    )
            else:
                tgt_kv = tl.zeros([512], dtype=tl.float32)
        proj = proj + tgt_kv

    dst_ptr = swa_pool_ptr + (st_i * swa_pool_size + s_loc) * 512
    tl.store(dst_ptr + offs_512, proj.to(tl.bfloat16))


def triton_fused_hybrid_swa_commit_3stage(
    *,
    draft_model,
    final_hidden: torch.Tensor,
    positions: torch.Tensor,
    swa_locs: torch.Tensor,
    swa_kv_pool: torch.Tensor,
    raw_swa_buffers: Optional[list[torch.Tensor]],
    page_size: int,
    layout: object,
    valid_mask: Optional[torch.Tensor] = None,
) -> bool:
    """Zero-sync 3-launch Hybrid Own-SWA 3-stage projection + paged dequant + residual scatter."""
    n_tok, hidden = final_hidden.shape
    num_stages = int(swa_kv_pool.shape[0])
    if n_tok == 0 or num_stages != 3 or draft_model.hybrid_swa == "replace":
        return False

    layout_name = str(getattr(layout, "value", layout)).lower()
    is_res = draft_model.hybrid_swa == "residual"
    if is_res and layout_name not in ("v4", "v41", "v41_new", "uniform_fp8"):
        return False

    w_fused, kv_scale = draft_model._get_hybrid_swa_fused_weights()
    attn0 = draft_model.stages[0].self_attn
    freqs_real = get_freqs_real_fp32(attn0.freqs_cis)
    eps = float(attn0.eps)

    x_norm = F.rms_norm(final_hidden.to(w_fused.dtype), (hidden,), None, eps)
    k_raw = F.linear(x_norm, w_fused)

    if is_res and raw_swa_buffers is not None and len(raw_swa_buffers) == 3:
        b_u8 = []
        b_fp8 = []
        for rb in raw_swa_buffers:
            u8 = rb.view(torch.uint8)
            if u8.ndim > 2:
                u8 = u8.reshape(u8.shape[0], -1)
            b_u8.append(u8)
            b_fp8.append(u8.view(torch.float8_e4m3fn))
        num_pages = int(b_u8[0].shape[0])
        page_stride = int(b_u8[0].stride(0)) if b_u8[0].ndim >= 2 else 512
    else:
        dummy_u8 = swa_kv_pool.view(torch.uint8)
        dummy_fp8 = swa_kv_pool.view(torch.float8_e4m3fn)
        b_u8 = [dummy_u8, dummy_u8, dummy_u8]
        b_fp8 = [dummy_fp8, dummy_fp8, dummy_fp8]
        num_pages = 1
        page_stride = 512

    has_vm = valid_mask is not None
    _fused_3stage_swa_norm_rope_dequant_scatter_kernel[(n_tok, 3)](
        k_raw,
        kv_scale,
        freqs_real,
        positions.reshape(-1),
        swa_locs.reshape(-1),
        valid_mask.reshape(-1) if has_vm else swa_locs.reshape(-1),
        b_u8[0],
        b_fp8[0],
        b_u8[1],
        b_fp8[1],
        b_u8[2],
        b_fp8[2],
        swa_kv_pool,
        max_pos=int(freqs_real.shape[0]),
        swa_pool_size=int(swa_kv_pool.shape[1]),
        num_pages=num_pages,
        page_stride=page_stride,
        page_size=max(1, int(page_size)),
        eps=eps,
        NUM_STAGES=3,
        IS_RESIDUAL=is_res,
        IS_NEW_LAYOUT=(layout_name == "v41_new"),
        IS_UNIFORM_FP8=(layout_name == "uniform_fp8"),
        IS_V4_LAYOUT=(layout_name == "v4"),
        HAS_VALID_MASK=has_vm,
        num_warps=4,
    )
    return True


@triton.jit
def _fused_3stage_swa_compact_commit_kernel(
    k_raw_ptr,
    kv_scale_ptr,
    freqs_real_ptr,
    positions_ptr,
    full_locs_ptr,
    req_id_ptr,
    within_ptr,
    req_pool_idx_ptr,
    commit_lens_ptr,
    full_to_swa_ptr,
    buf0_u8_ptr,
    buf0_fp8_ptr,
    buf1_u8_ptr,
    buf1_fp8_ptr,
    buf2_u8_ptr,
    buf2_fp8_ptr,
    swa_pool_ptr,
    bs,
    max_pos,
    swa_pool_size,
    rw_capacity,
    map_size,
    num_pages,
    page_stride: tl.constexpr,
    page_size: tl.constexpr,
    eps: tl.constexpr,
    VERIFY_W: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    SWA_MODE: tl.constexpr,
    IS_RESIDUAL: tl.constexpr,
    IS_NEW_LAYOUT: tl.constexpr,
    IS_UNIFORM_FP8: tl.constexpr,
    IS_V4_LAYOUT: tl.constexpr,
):
    tok_i = tl.program_id(0).to(tl.int64)
    st_i = tl.program_id(1).to(tl.int64)

    req_local = tl.load(req_id_ptr + tok_i).to(tl.int32)
    if (req_local < 0) | (req_local >= bs):
        return
    within = tl.load(within_ptr + tok_i).to(tl.int32)
    cl = tl.load(commit_lens_ptr + req_local).to(tl.int32)
    cl = tl.minimum(tl.maximum(cl, 1), VERIFY_W)
    if within >= cl:
        return

    full_loc = tl.load(full_locs_ptr + tok_i).to(tl.int64)
    if full_loc < 0:
        return
    pos_raw = tl.load(positions_ptr + tok_i).to(tl.int64)

    if SWA_MODE == 0:
        pool_req = tl.load(req_pool_idx_ptr + req_local).to(tl.int64)
        s_loc = pool_req * rw_capacity + (pos_raw % rw_capacity)
    elif SWA_MODE == 1:
        if full_loc >= map_size:
            return
        s_loc = tl.load(full_to_swa_ptr + full_loc).to(tl.int64)
    elif SWA_MODE == 2:
        s_loc = tl.load(full_to_swa_ptr + tok_i).to(tl.int64)
    else:
        s_loc = full_loc % swa_pool_size

    if (s_loc < 0) | (s_loc >= swa_pool_size):
        return

    offs_512 = tl.arange(0, 512)
    k = tl.load(k_raw_ptr + (tok_i * NUM_STAGES + st_i) * 512 + offs_512).to(tl.float32)
    sc_w = tl.load(kv_scale_ptr + st_i * 512 + offs_512).to(tl.bfloat16).to(tl.float32)

    rstd = tl.math.rsqrt(tl.sum(k * k, axis=0) * (1.0 / 512.0) + eps)
    k = (
        ((k * rstd).to(tl.bfloat16).to(tl.float32) * sc_w)
        .to(tl.bfloat16)
        .to(tl.float32)
    )

    pos = tl.minimum(tl.maximum(pos_raw, 0), max_pos - 1)
    offs_256 = tl.arange(0, 256)
    is_rope = offs_256 >= 224
    r_idx = tl.maximum(offs_256 - 224, 0)
    f_base = freqs_real_ptr + pos * 64
    cos = tl.load(f_base + r_idx * 2, mask=is_rope, other=1.0)
    sin = tl.load(f_base + r_idx * 2 + 1, mask=is_rope, other=0.0)

    xe, xo = tl.split(tl.reshape(k, [256, 2]))
    ye = (xe * cos - xo * sin).to(tl.bfloat16).to(tl.float32)
    yo = (xe * sin + xo * cos).to(tl.bfloat16).to(tl.float32)
    proj = tl.reshape(tl.join(ye, yo), [512])

    if IS_RESIDUAL:
        if st_i == 0:
            pages_u8 = buf0_u8_ptr
            pages_fp8 = buf0_fp8_ptr
        elif st_i == 1:
            pages_u8 = buf1_u8_ptr
            pages_fp8 = buf1_fp8_ptr
        else:
            pages_u8 = buf2_u8_ptr
            pages_fp8 = buf2_fp8_ptr
        if IS_UNIFORM_FP8:
            tgt_kv = (
                tl.load(pages_fp8 + s_loc * 512 + offs_512)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
        else:
            page_idx = s_loc // page_size
            in_page = s_loc - page_idx * page_size
            if page_idx < num_pages:
                page_base = page_idx * page_stride
                if IS_V4_LAYOUT:
                    data_base = page_base + in_page * 576
                    scale_base = page_base + page_size * 576 + in_page * 8
                    is_nope = offs_512 < 448
                    is_rope_kv = offs_512 >= 448
                    nope_f = tl.load(
                        pages_fp8 + data_base + offs_512, mask=is_nope, other=0.0
                    ).to(tl.float32)
                    grp = tl.minimum(offs_512 // 64, 6)
                    s_u8 = tl.load(
                        pages_u8 + scale_base + grp, mask=is_nope, other=127
                    ).to(tl.int32)
                    sc_v4 = tl.math.exp2((s_u8 - 127).to(tl.float32))
                    nope_bf16 = (nope_f * sc_v4).to(tl.bfloat16)
                    rope_boff = data_base + 448 + tl.maximum(offs_512 - 448, 0) * 2
                    lo_b = tl.load(pages_u8 + rope_boff, mask=is_rope_kv, other=0).to(
                        tl.uint16
                    )
                    hi_b = tl.load(
                        pages_u8 + rope_boff + 1, mask=is_rope_kv, other=0
                    ).to(tl.uint16)
                    rope_bf16 = (lo_b | (hi_b << 8)).to(tl.bfloat16, bitcast=True)
                    tgt_kv = tl.where(is_nope, nope_bf16, rope_bf16).to(tl.float32)
                else:
                    if IS_NEW_LAYOUT:
                        data_base = page_base + in_page * 528
                        scale_base = data_base + 512
                    else:
                        data_base = page_base + in_page * 512
                        scale_base = page_base + page_size * 512 + in_page * 16
                    vals = (
                        tl.load(pages_fp8 + data_base + offs_512)
                        .to(tl.bfloat16)
                        .to(tl.float32)
                    )
                    e_u8 = tl.load(pages_u8 + scale_base + tl.arange(0, 16)).to(
                        tl.int32
                    )
                    sc_e = (
                        tl.where(
                            (e_u8 > 0) & (e_u8 < 255),
                            (e_u8 << 23).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        .to(tl.bfloat16)
                        .to(tl.float32)
                    )
                    tgt_kv = tl.reshape(
                        tl.reshape(vals, [16, 32]) * tl.reshape(sc_e, [16, 1]), [512]
                    )
            else:
                tgt_kv = tl.zeros([512], dtype=tl.float32)
        proj = proj + tgt_kv

    dst_ptr = swa_pool_ptr + (st_i * swa_pool_size + s_loc) * 512
    tl.store(dst_ptr + offs_512, proj.to(tl.bfloat16))


def triton_fused_hybrid_swa_commit_compact_3stage(
    *,
    draft_model,
    target_pool,
    compact_hidden: torch.Tensor,
    positions: torch.Tensor,
    full_locs: torch.Tensor,
    req_id: torch.Tensor,
    within: torch.Tensor,
    req_pool_indices: torch.Tensor,
    commit_lens: torch.Tensor,
    swa_kv_pool: torch.Tensor,
    bs: int,
    verify_w: int,
    n_active_rows: int,
) -> bool:
    """Zero-scatter compact Hybrid SWA commit on `n_active_rows`."""
    n_tok = min(int(n_active_rows), int(compact_hidden.shape[0]))
    num_stages = int(swa_kv_pool.shape[0])
    if n_tok <= 0 or bs <= 0 or num_stages != 3 or draft_model.hybrid_swa == "replace":
        return n_tok <= 0

    layout = (
        "uniform_fp8"
        if getattr(target_pool, "uniform_fp8", False)
        else target_pool.get_swa_key_layout()
    )
    layout_name = str(getattr(layout, "value", layout)).lower()
    is_res = draft_model.hybrid_swa == "residual"
    if is_res and layout_name not in ("v4", "v41", "v41_new", "uniform_fp8"):
        return False

    page_size = target_pool.get_swa_key_page_size()
    rw = getattr(target_pool, "request_window", None)
    f2s_map = getattr(target_pool, "full_to_swa_index_mapping", None)
    if rw is not None:
        swa_mode = 0
        rw_cap = int(rw.capacity)
        map_ptr = req_pool_indices
        map_sz = 1
    elif f2s_map is not None:
        swa_mode = 1
        rw_cap = 1
        map_ptr = f2s_map
        map_sz = int(f2s_map.numel())
    elif hasattr(target_pool, "translate_loc_from_full_to_swa"):
        swa_mode = 2
        rw_cap = 1
        map_ptr = target_pool.translate_loc_from_full_to_swa(
            full_locs[:n_tok].clamp_min(0)
        ).contiguous()
        map_sz = int(map_ptr.numel())
    else:
        return False

    w_fused, kv_scale = draft_model._get_hybrid_swa_fused_weights()
    attn0 = draft_model.stages[0].self_attn
    freqs_real = get_freqs_real_fp32(attn0.freqs_cis)
    eps = float(attn0.eps)
    hidden = int(compact_hidden.shape[1])

    x_norm = F.rms_norm(compact_hidden[:n_tok].to(w_fused.dtype), (hidden,), None, eps)
    k_raw = F.linear(x_norm, w_fused)

    if is_res:
        if rw is not None:
            raw_swa_buffers = [
                rw.state.kv_buffer[
                    target_pool._swa_local_layer_id(WINDOW_KV_LAYERS[st])
                ]
                for st in range(3)
            ]
        else:
            raw_swa_buffers = [
                target_pool.get_swa_raw_buffer(WINDOW_KV_LAYERS[st]) for st in range(3)
            ]
        b_u8 = []
        b_fp8 = []
        for rb in raw_swa_buffers:
            u8 = rb.view(torch.uint8)
            if u8.ndim > 2:
                u8 = u8.reshape(u8.shape[0], -1)
            b_u8.append(u8)
            b_fp8.append(u8.view(torch.float8_e4m3fn))
        num_pages = int(b_u8[0].shape[0])
        page_stride = int(b_u8[0].stride(0)) if b_u8[0].ndim >= 2 else 512
    else:
        dummy_u8 = swa_kv_pool.view(torch.uint8)
        dummy_fp8 = swa_kv_pool.view(torch.float8_e4m3fn)
        b_u8 = [dummy_u8, dummy_u8, dummy_u8]
        b_fp8 = [dummy_fp8, dummy_fp8, dummy_fp8]
        num_pages = 1
        page_stride = 512

    _fused_3stage_swa_compact_commit_kernel[(n_tok, 3)](
        k_raw,
        kv_scale,
        freqs_real,
        positions,
        full_locs,
        req_id,
        within,
        req_pool_indices,
        commit_lens,
        map_ptr,
        b_u8[0],
        b_fp8[0],
        b_u8[1],
        b_fp8[1],
        b_u8[2],
        b_fp8[2],
        swa_kv_pool,
        int(bs),
        max_pos=int(freqs_real.shape[0]),
        swa_pool_size=int(swa_kv_pool.shape[1]),
        rw_capacity=rw_cap,
        map_size=map_sz,
        num_pages=num_pages,
        page_stride=page_stride,
        page_size=max(1, int(page_size)),
        eps=eps,
        VERIFY_W=int(verify_w),
        NUM_STAGES=3,
        SWA_MODE=swa_mode,
        IS_RESIDUAL=is_res,
        IS_NEW_LAYOUT=(layout_name == "v41_new"),
        IS_UNIFORM_FP8=(layout_name == "uniform_fp8"),
        IS_V4_LAYOUT=(layout_name == "v4"),
        num_warps=4,
    )
    return True


# ============================================================================
# 8. Sparse Top-K Blockwise Rejection Sampling (Lossless q(x) on Top-K Candidates)
# ============================================================================

_REJ_STATS_BLOCK = 8192
_REJ_RESAMPLE_BLOCK = 1024
_REJ_TL_RAND_MIN = tl.constexpr(4.6566127342e-10)
_PERSISTENT_REJ_LOG_Q_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_PERSISTENT_REJ_SCRATCH_CACHE: dict[
    tuple[int, int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def _get_persistent_rej_log_q(
    bs: int, target_vocab: int, device: torch.device
) -> torch.Tensor:
    dev_idx = -1 if device.index is None else int(device.index)
    key = (dev_idx, int(target_vocab))
    buf = _PERSISTENT_REJ_LOG_Q_CACHE.get(key)
    if buf is None or buf.shape[0] < bs or buf.device != device:
        alloc_rows = max(256, int(bs))
        buf = torch.full(
            (alloc_rows, int(target_vocab)),
            float("-inf"),
            dtype=torch.float32,
            device=device,
        )
        _PERSISTENT_REJ_LOG_Q_CACHE[key] = buf
    return buf


def _get_persistent_rej_scratch(
    bs: int, stride: int, target_vocab: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = -1 if device.index is None else int(device.index)
    key = (dev_idx, int(target_vocab), int(stride))
    entry = _PERSISTENT_REJ_SCRATCH_CACHE.get(key)
    num_blocks = triton.cdiv(target_vocab, _REJ_STATS_BLOCK)
    res_blocks = triton.cdiv(target_vocab, _REJ_RESAMPLE_BLOCK)
    if entry is None or entry[1].shape[0] < bs or entry[0].device != device:
        cap_bs = max(256, int(bs))
        stats = torch.empty(
            (2, cap_bs * stride, num_blocks), dtype=torch.float32, device=device
        )
        rej_t_lse = torch.empty((cap_bs,), dtype=torch.float32, device=device)
        res_max = torch.empty((cap_bs, res_blocks), dtype=torch.float32, device=device)
        res_arg = torch.empty((cap_bs, res_blocks), dtype=torch.int64, device=device)
        entry = (stats, rej_t_lse, res_max, res_arg)
        _PERSISTENT_REJ_SCRATCH_CACHE[key] = entry
    return entry


@triton.jit
def _rej_global_lse(
    max_ptr, sumexp_ptr, row, NUM_BLOCKS: tl.constexpr, PADDED: tl.constexpr
):
    blocks = tl.arange(0, PADDED)
    mask = blocks < NUM_BLOCKS
    maxes = tl.load(max_ptr + row * NUM_BLOCKS + blocks, mask=mask, other=float("-inf"))
    sumexps = tl.load(sumexp_ptr + row * NUM_BLOCKS + blocks, mask=mask, other=0.0)
    global_max = tl.max(maxes, axis=0)
    return global_max + tl.log(tl.sum(sumexps * tl.exp(maxes - global_max), axis=0))


@triton.jit
def _sparse_target_stats_kernel(
    t_max_ptr,
    t_sumexp_ptr,
    target_logits_ptr,
    target_stride,
    target_temp_ptr,
    verify_lens_ptr,
    qo_indptr_ptr,
    target_vocab,
    STRIDE: tl.constexpr,
    GAMMA: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
    HAS_COMPACT_INDPTR: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64)
    req = idx // GAMMA
    step = idx - req * GAMMA
    if HAS_CUTOFF:
        v_len = tl.load(verify_lens_ptr + req).to(tl.int32)
        if step >= v_len:
            return
    if HAS_COMPACT_INDPTR:
        logit_row = tl.load(qo_indptr_ptr + req).to(tl.int64) + step
    else:
        logit_row = req * STRIDE + step
    stat_row = req * STRIDE + step
    block_idx = tl.program_id(1)
    offs = block_idx * BLOCK + tl.arange(0, BLOCK)
    t_temp = tl.load(target_temp_ptr + req).to(tl.float32)
    t = (
        tl.load(
            target_logits_ptr + logit_row * target_stride + offs,
            mask=offs < target_vocab,
            other=float("-inf"),
        ).to(tl.float32)
        / t_temp
    )
    t_max = tl.max(t, axis=0)
    tl.store(t_max_ptr + stat_row * NUM_BLOCKS + block_idx, t_max)
    tl.store(
        t_sumexp_ptr + stat_row * NUM_BLOCKS + block_idx,
        tl.where(t_max > float("-inf"), tl.sum(tl.exp(t - t_max), axis=0), 0.0),
    )


@triton.jit
def _sparse_topk_rejection_kernel(
    correct_len_ptr,
    raw_len_ptr,
    trim_ptr,
    rej_t_lse_ptr,
    rej_vocab_log_q_ptr,
    candidates_ptr,
    candidates_stride,
    verify_lens_ptr,
    qo_indptr_ptr,
    t_max_ptr,
    t_sumexp_ptr,
    target_logits_ptr,
    target_stride,
    topk_ids_ptr,
    ids_s0,
    ids_s1,
    topk_logits_ptr,
    log_s0,
    log_s1,
    target_temp_ptr,
    draft_temp_ptr,
    target_vocab,
    key,
    counter_ptr,
    STRIDE: tl.constexpr,
    K_CAND: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
    HAS_COMPACT_INDPTR: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    seed = key.to(tl.int64) + tl.load(counter_ptr).to(tl.int64) * _DSPINE_STEP_SEED_MULT
    t_temp = tl.load(target_temp_ptr + req).to(tl.float32)
    d_temp = tl.load(draft_temp_ptr + req).to(tl.float32)
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K_CAND

    v_len = STRIDE
    if HAS_CUTOFF:
        v_len = tl.load(verify_lens_ptr + req).to(tl.int32)
    q_start = req * STRIDE
    if HAS_COMPACT_INDPTR:
        q_start = tl.load(qo_indptr_ptr + req).to(tl.int64)

    accepted = tl.zeros((), tl.int32)
    verifying = True
    for i in range(STRIDE - 1):
        if verifying & (i < v_len):
            stat_row = req * STRIDE + i
            logit_row = q_start + i
            token = tl.load(candidates_ptr + req * candidates_stride + i + 1).to(
                tl.int64
            )
            valid = (token >= 0) & (token < target_vocab)
            safe_tok = tl.minimum(tl.maximum(token, 0), target_vocab - 1)
            t_lse = _rej_global_lse(
                t_max_ptr, t_sumexp_ptr, stat_row, NUM_BLOCKS, PADDED_BLOCKS
            )
            log_p = (
                tl.load(target_logits_ptr + logit_row * target_stride + safe_tok).to(
                    tl.float32
                )
                / t_temp
                - t_lse
            )

            c_ids = tl.load(
                topk_ids_ptr + req * ids_s0 + i * ids_s1 + offs_k,
                mask=k_mask,
                other=-1,
            ).to(tl.int64)
            c_raw = (
                tl.load(
                    topk_logits_ptr + req * log_s0 + i * log_s1 + offs_k,
                    mask=k_mask,
                    other=float("-inf"),
                ).to(tl.float32)
                / d_temp
            )
            c_max = tl.max(c_raw, axis=0)
            d_lse = c_max + tl.log(
                tl.sum(tl.where(k_mask, tl.exp(c_raw - c_max), 0.0), axis=0)
            )
            hit = k_mask & (c_ids == token)
            has_hit = tl.sum(hit.to(tl.int32), axis=0) > 0
            tok_c_logit = tl.max(tl.where(hit, c_raw, float("-inf")), axis=0)
            log_q = tl.where(
                has_hit & (c_max > float("-inf")), tok_c_logit - d_lse, float("-inf")
            )

            u = tl.maximum(
                tl.rand(seed, (req * STRIDE + i).to(tl.int32)), _REJ_TL_RAND_MIN
            )
            ok = valid & (log_q > float("-inf")) & (log_p > tl.log(u) + log_q)
            verifying = ok
            accepted += ok.to(tl.int32)

    tl.store(raw_len_ptr + req, accepted)
    capped = accepted
    if HAS_CUTOFF:
        cap = v_len - 1
        capped = tl.minimum(accepted, cap)
    tl.store(correct_len_ptr + req, capped)
    tl.store(trim_ptr + req, accepted - capped)

    t_lse_rej = 0.0
    if (accepted < STRIDE - 1) & (capped == accepted):
        rej_stat_row = req * STRIDE + accepted
        t_lse_rej = _rej_global_lse(
            t_max_ptr, t_sumexp_ptr, rej_stat_row, NUM_BLOCKS, PADDED_BLOCKS
        )
        c_ids_r = tl.load(
            topk_ids_ptr + req * ids_s0 + accepted * ids_s1 + offs_k,
            mask=k_mask,
            other=-1,
        ).to(tl.int64)
        c_raw_r = (
            tl.load(
                topk_logits_ptr + req * log_s0 + accepted * log_s1 + offs_k,
                mask=k_mask,
                other=float("-inf"),
            ).to(tl.float32)
            / d_temp
        )
        c_max_r = tl.max(c_raw_r, axis=0)
        d_lse_r = c_max_r + tl.log(
            tl.sum(tl.where(k_mask, tl.exp(c_raw_r - c_max_r), 0.0), axis=0)
        )
        log_q_r = tl.where(c_max_r > float("-inf"), c_raw_r - d_lse_r, float("-inf"))
        valid_c = k_mask & (c_ids_r >= 0) & (c_ids_r < target_vocab)
        safe_c = tl.minimum(tl.maximum(c_ids_r, 0), target_vocab - 1)
        tl.store(
            rej_vocab_log_q_ptr + req * target_vocab + safe_c, log_q_r, mask=valid_c
        )

    tl.store(rej_t_lse_ptr + req, t_lse_rej)


@triton.jit
def _sparse_resample_kernel(
    res_max_ptr,
    res_arg_ptr,
    correct_len_ptr,
    raw_len_ptr,
    rej_t_lse_ptr,
    rej_vocab_log_q_ptr,
    qo_indptr_ptr,
    target_logits_ptr,
    target_stride,
    target_temp_ptr,
    target_vocab,
    key,
    counter_ptr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_COMPACT_INDPTR: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    r = tl.load(raw_len_ptr + req).to(tl.int64)
    capped = tl.load(correct_len_ptr + req).to(tl.int64)
    if capped < r:
        return
    block_idx = tl.program_id(1)
    seed = key.to(tl.int64) + tl.load(counter_ptr).to(tl.int64) * _DSPINE_STEP_SEED_MULT
    if HAS_COMPACT_INDPTR:
        row = tl.load(qo_indptr_ptr + req).to(tl.int64) + r
    else:
        row = req * STRIDE + r
    is_bonus = r == STRIDE - 1
    offs = block_idx * BLOCK + tl.arange(0, BLOCK)
    mask = offs < target_vocab
    t_temp = tl.load(target_temp_ptr + req).to(tl.float32)
    t = (
        tl.load(
            target_logits_ptr + row * target_stride + offs,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        / t_temp
    )
    if is_bonus:
        residual = t
    else:
        log_p = t - tl.load(rej_t_lse_ptr + req)
        log_q = tl.load(
            rej_vocab_log_q_ptr + req * target_vocab + offs,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        has_q = log_q > float("-inf")
        p_gt_q = log_p > log_q
        safe_diff = tl.where(has_q & p_gt_q, log_q - log_p, -1.0)
        rem_q = log_p + libdevice.log1p(-tl.exp(safe_diff))
        residual = tl.where(has_q, tl.where(p_gt_q, rem_q, float("-inf")), log_p).to(
            tl.float32
        )

    gumbel = _dspine_murmur3_gumbel(seed, req, offs).to(tl.float32)
    noised = tl.where(mask, residual + gumbel, float("-inf")).to(tl.float32)
    value, idx = tl.max(noised, axis=0, return_indices=True)
    tl.store(res_max_ptr + req * NUM_BLOCKS + block_idx, value)
    tl.store(res_arg_ptr + req * NUM_BLOCKS + block_idx, block_idx * BLOCK + idx)


@triton.jit
def _sparse_insert_and_cleanup_kernel(
    bonus_ptr,
    correct_len_ptr,
    raw_len_ptr,
    res_max_ptr,
    res_arg_ptr,
    candidates_ptr,
    candidates_stride,
    rej_vocab_log_q_ptr,
    topk_ids_ptr,
    ids_s0,
    ids_s1,
    target_vocab,
    counter_ptr,
    STRIDE: tl.constexpr,
    K_CAND: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    capped = tl.load(correct_len_ptr + req)
    raw = tl.load(raw_len_ptr + req)

    if (raw < STRIDE - 1) & (capped == raw):
        offs_k = tl.arange(0, BLOCK_K)
        k_mask = offs_k < K_CAND
        c_ids_r = tl.load(
            topk_ids_ptr + req * ids_s0 + raw.to(tl.int64) * ids_s1 + offs_k,
            mask=k_mask,
            other=-1,
        ).to(tl.int64)
        valid_c = k_mask & (c_ids_r >= 0) & (c_ids_r < target_vocab)
        safe_c = tl.minimum(tl.maximum(c_ids_r, 0), target_vocab - 1)
        tl.store(
            rej_vocab_log_q_ptr + req * target_vocab + safe_c,
            float("-inf"),
            mask=valid_c,
        )

    if capped < raw:
        bonus = tl.load(candidates_ptr + req * candidates_stride + capped + 1).to(
            tl.int64
        )
    else:
        blocks = tl.arange(0, PADDED_BLOCKS)
        local_max = tl.load(
            res_max_ptr + req * NUM_BLOCKS + blocks,
            mask=blocks < NUM_BLOCKS,
            other=float("-inf"),
        )
        local_max = tl.where(local_max != local_max, float("-inf"), local_max)
        best = tl.argmax(local_max, axis=0)
        bonus = tl.load(res_arg_ptr + req * NUM_BLOCKS + best)
    tl.store(bonus_ptr + req, bonus)
    if req == 0:
        tl.store(counter_ptr, tl.load(counter_ptr) + 1)


def blockwise_rejection_sparse_topk(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_topk_ids: torch.Tensor,
    draft_topk_logits: torch.Tensor,
    target_temperatures: torch.Tensor,
    draft_temperatures: torch.Tensor,
    noise,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    qo_indptr_device: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact lossless block-wise rejection sampling for a sparse Top-K proposal."""
    bs, stride = candidates.shape
    gamma = stride - 1
    target_vocab = int(target_logits.shape[-1])
    has_compact_indptr = qo_indptr_device is not None
    assert target_logits.stride(-1) == 1
    if not has_compact_indptr:
        assert target_logits.shape[0] == bs * stride
    assert draft_topk_ids.shape[:2] == (bs, gamma)
    assert draft_topk_logits.shape == draft_topk_ids.shape
    assert draft_topk_ids.stride(-1) == 1 and draft_topk_logits.stride(-1) == 1

    if not target_logits.is_cuda:
        from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
            BlockwiseRejection,
        )

        if has_compact_indptr:
            from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
                scatter_compact_to_strided_into,
            )

            strided = torch.zeros(
                (bs * stride, target_vocab),
                dtype=target_logits.dtype,
                device=target_logits.device,
            )
            scatter_compact_to_strided_into(
                compact=target_logits,
                verify_lens=cutoff_verify_lens,
                out=strided,
                stride=stride,
                fill_value=0.0,
            )
            target_logits = strided
        dense_draft = torch.full(
            (bs, gamma, target_vocab),
            float("-inf"),
            dtype=torch.float32,
            device=target_logits.device,
        )
        dense_draft.scatter_(
            -1, draft_topk_ids.clamp(0, target_vocab - 1), draft_topk_logits.float()
        )
        return BlockwiseRejection.execute(
            candidates=candidates,
            target_logits=target_logits,
            draft_logits=dense_draft,
            target_temperatures=target_temperatures,
            draft_temperatures=draft_temperatures,
            noise=noise,
            cutoff_verify_lens=cutoff_verify_lens,
        )

    device = candidates.device
    k_cand = int(draft_topk_ids.shape[-1])
    block_k = triton.next_power_of_2(max(16, k_cand))
    t_temps = (
        target_temperatures.reshape(-1)
        if target_temperatures.is_contiguous()
        else target_temperatures.reshape(-1).contiguous()
    )
    d_temps = (
        draft_temperatures.reshape(-1)
        if draft_temperatures.is_contiguous()
        else draft_temperatures.reshape(-1).contiguous()
    )

    num_blocks = triton.cdiv(target_vocab, _REJ_STATS_BLOCK)
    padded_blocks = triton.next_power_of_2(num_blocks)
    res_blocks = triton.cdiv(target_vocab, _REJ_RESAMPLE_BLOCK)
    padded_res_blocks = triton.next_power_of_2(res_blocks)

    stats, rej_t_lse, res_max, res_arg = _get_persistent_rej_scratch(
        bs, stride, target_vocab, device
    )
    lens = torch.empty((3, bs), dtype=torch.int32, device=device)
    bonus = torch.empty((bs,), dtype=torch.int64, device=device)

    correct_len, raw_len, trim = lens[0], lens[1], lens[2]
    t_max, t_sumexp = stats[0], stats[1]
    rej_vocab_log_q = _get_persistent_rej_log_q(bs, target_vocab, device)

    has_cutoff = cutoff_verify_lens is not None
    if has_compact_indptr and not has_cutoff:
        raise ValueError("qo_indptr_device requires cutoff_verify_lens")
    verify_lens = (
        (
            cutoff_verify_lens
            if (
                cutoff_verify_lens.device == device
                and cutoff_verify_lens.is_contiguous()
            )
            else cutoff_verify_lens.to(device=device).contiguous()
        )
        if has_cutoff
        else correct_len
    )
    qo_indptr = (
        (
            qo_indptr_device
            if (qo_indptr_device.device == device and qo_indptr_device.is_contiguous())
            else qo_indptr_device.to(device=device).contiguous()
        )
        if has_compact_indptr
        else verify_lens
    )

    _sparse_target_stats_kernel[(bs * gamma, num_blocks)](
        t_max,
        t_sumexp,
        target_logits,
        target_logits.stride(0),
        t_temps,
        verify_lens,
        qo_indptr,
        target_vocab,
        STRIDE=stride,
        GAMMA=gamma,
        NUM_BLOCKS=num_blocks,
        BLOCK=_REJ_STATS_BLOCK,
        HAS_CUTOFF=has_cutoff,
        HAS_COMPACT_INDPTR=has_compact_indptr,
    )

    _sparse_topk_rejection_kernel[(bs,)](
        correct_len,
        raw_len,
        trim,
        rej_t_lse,
        rej_vocab_log_q,
        candidates,
        candidates.stride(0),
        verify_lens,
        qo_indptr,
        t_max,
        t_sumexp,
        target_logits,
        target_logits.stride(0),
        draft_topk_ids,
        draft_topk_ids.stride(0),
        draft_topk_ids.stride(1),
        draft_topk_logits,
        draft_topk_logits.stride(0),
        draft_topk_logits.stride(1),
        t_temps,
        d_temps,
        target_vocab,
        int(noise.key),
        noise.counter,
        STRIDE=stride,
        K_CAND=k_cand,
        BLOCK_K=block_k,
        NUM_BLOCKS=num_blocks,
        PADDED_BLOCKS=padded_blocks,
        HAS_CUTOFF=has_cutoff,
        HAS_COMPACT_INDPTR=has_compact_indptr,
        num_warps=2 if block_k <= 64 else 4,
    )

    _sparse_resample_kernel[(bs, res_blocks)](
        res_max,
        res_arg,
        correct_len,
        raw_len,
        rej_t_lse,
        rej_vocab_log_q,
        qo_indptr,
        target_logits,
        target_logits.stride(0),
        t_temps,
        target_vocab,
        int(noise.key),
        noise.counter,
        STRIDE=stride,
        NUM_BLOCKS=res_blocks,
        BLOCK=_REJ_RESAMPLE_BLOCK,
        HAS_COMPACT_INDPTR=has_compact_indptr,
    )

    _sparse_insert_and_cleanup_kernel[(bs,)](
        bonus,
        correct_len,
        raw_len,
        res_max,
        res_arg,
        candidates,
        candidates.stride(0),
        rej_vocab_log_q,
        draft_topk_ids,
        draft_topk_ids.stride(0),
        draft_topk_ids.stride(1),
        target_vocab,
        noise.counter,
        STRIDE=stride,
        K_CAND=k_cand,
        BLOCK_K=block_k,
        NUM_BLOCKS=res_blocks,
        PADDED_BLOCKS=padded_res_blocks,
        num_warps=4,
    )
    return correct_len, bonus, trim
