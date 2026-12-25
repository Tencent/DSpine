"""Draft-only attention combine, parallel soft-token aggregation, and SM90 column-major
block-FP8 activation quantization for DeepSeek-V4.1 DSpine2.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _draft_splitk_combine_4h_kernel(
    part_o_ptr,
    lse_m_ptr,
    lse_l_ptr,
    freqs_real_ptr,
    positions_ptr,
    out_ptr,
    total_q,
    max_pos,
    H_LOCAL: tl.constexpr,
    H_PER_CTA: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    FUSE_INV_ROPE: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    hg = tl.program_id(1)
    offs_h = hg * H_PER_CTA + tl.arange(0, H_PER_CTA)
    q_rows = tok_idx * H_LOCAL + offs_h
    offs_d = tl.arange(0, 512)

    m_max = tl.load(lse_m_ptr + q_rows)
    for s in tl.static_range(1, NUM_SPLITS):
        m_max = tl.maximum(m_max, tl.load(lse_m_ptr + s * total_q + q_rows))

    l_sum = tl.zeros([H_PER_CTA], dtype=tl.float32)
    acc = tl.zeros([H_PER_CTA, 512], dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        ms = tl.load(lse_m_ptr + s * total_q + q_rows)
        ls = tl.load(lse_l_ptr + s * total_q + q_rows)
        w = tl.where((ls > 0.0) & (ms > -1.0e29), tl.math.exp2(ms - m_max), 0.0)
        l_sum += ls * w
        po = tl.load(
            part_o_ptr + (s * total_q + q_rows[:, None]) * 512 + offs_d[None, :],
            mask=ls[:, None] > 0.0,
            other=0.0,
        )
        acc += po * w[:, None]

    o_f = acc / tl.maximum(l_sum[:, None], 1.0e-30)
    if FUSE_INV_ROPE:
        pos = tl.minimum(
            tl.maximum(tl.load(positions_ptr + tok_idx).to(tl.int64), 0), max_pos - 1
        )
        offs_256 = tl.arange(0, 256)
        is_rope = offs_256 >= 224
        r_idx = tl.maximum(offs_256 - 224, 0)
        f_base = freqs_real_ptr + pos * 64
        cos = tl.load(
            f_base + (offs_h[:, None] * 0) + r_idx[None, :] * 2,
            mask=is_rope[None, :],
            other=1.0,
        )
        sin = tl.load(
            f_base + (offs_h[:, None] * 0) + r_idx[None, :] * 2 + 1,
            mask=is_rope[None, :],
            other=0.0,
        )
        oe, oo = tl.split(tl.reshape(o_f, [H_PER_CTA, 256, 2]))
        ye = oe * cos + oo * sin
        yo = -oe * sin + oo * cos
        o_f = tl.reshape(tl.join(ye, yo), [H_PER_CTA, 512])

    tl.store(out_ptr + q_rows[:, None] * 512 + offs_d[None, :], o_f.to(tl.bfloat16))


@triton.jit
def _draft_quant_fp8_colmajor_ue8m0_f32_kernel(
    x_ptr,  # [M, K] bf16 contiguous
    q_ptr,  # [M, K] fp8e4nv contiguous
    s_ptr,  # [K//32, M_PAD] fp32 contiguous
    M,
    M_PAD: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
):
    m = tl.program_id(0)
    g_blk = tl.program_id(1)
    offs_g = g_blk * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    m_g = offs_g < NUM_GROUPS
    offs_32 = tl.arange(0, 32)
    col = offs_g[:, None] * 32 + offs_32[None, :]
    x = tl.load(
        x_ptr + m.to(tl.int64) * (NUM_GROUPS * 32) + col,
        mask=m_g[:, None],
        other=0.0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.to(tl.uint32, bitcast=True)
    exp_x = ((bits >> 23) & 0xFF).to(tl.int32)
    man_bits = bits & 0x7FFFFF
    exp_scale_inv = exp_x - 127 + tl.where(man_bits != 0, 1, 0)
    scale_inv = ((exp_scale_inv + 127).to(tl.uint32) << 23).to(
        tl.float32, bitcast=True
    )
    scale = (((-exp_scale_inv) + 127).to(tl.uint32) << 23).to(
        tl.float32, bitcast=True
    )
    q = tl.minimum(tl.maximum(x * scale[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + m.to(tl.int64) * (NUM_GROUPS * 32) + col, q, mask=m_g[:, None])
    tl.store(s_ptr + offs_g.to(tl.int64) * M_PAD + m, scale_inv, mask=m_g)


@triton.jit
def _draft_quant_fp8_colmajor_2d_kernel(
    x_ptr,  # [M, K] bf16 contiguous
    q_ptr,  # [M, K] fp8e4nv contiguous
    s_ptr,  # [K//32, M_PAD] fp32 contiguous
    M,
    M_PAD: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUPS_PER_CTA: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_g = pid_g * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    m_valid = offs_m < M
    g_valid = offs_g < NUM_GROUPS

    offs_32 = tl.arange(0, 32)
    col = offs_g[None, :, None] * 32 + offs_32[None, None, :]
    row_base = offs_m[:, None, None].to(tl.int64) * (NUM_GROUPS * 32)
    mask_3d = m_valid[:, None, None] & g_valid[None, :, None]

    x = tl.load(x_ptr + row_base + col, mask=mask_3d, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=2), 1e-10)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.to(tl.uint32, bitcast=True)
    exp_x = ((bits >> 23) & 0xFF).to(tl.int32)
    man_bits = bits & 0x7FFFFF
    exp_scale_inv = exp_x - 127 + tl.where(man_bits != 0, 1, 0)
    scale_inv = ((exp_scale_inv + 127).to(tl.uint32) << 23).to(
        tl.float32, bitcast=True
    )
    scale = (((-exp_scale_inv) + 127).to(tl.uint32) << 23).to(
        tl.float32, bitcast=True
    )
    q = tl.minimum(tl.maximum(x * scale[:, :, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + row_base + col, q, mask=mask_3d)

    scale_inv_t = tl.trans(scale_inv)
    s_mask = g_valid[:, None] & m_valid[None, :]
    tl.store(
        s_ptr + offs_g[:, None].to(tl.int64) * M_PAD + offs_m[None, :],
        scale_inv_t,
        mask=s_mask,
    )


def draft_quant_fp8_colmajor_ue8m0_f32(
    x_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x_2d.shape
    num_g = k // 32
    m_pad = ((m + 3) // 4) * 4
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x_2d.device)
    s_storage = torch.empty((num_g, m_pad), dtype=torch.float32, device=x_2d.device)
    g_per_cta = 16 if num_g >= 64 else 8
    if m >= 4 and x_2d.is_contiguous():
        _draft_quant_fp8_colmajor_2d_kernel[
            (triton.cdiv(m, 4), triton.cdiv(num_g, g_per_cta))
        ](
            x_2d,
            q,
            s_storage,
            m,
            M_PAD=m_pad,
            NUM_GROUPS=num_g,
            BLOCK_M=4,
            GROUPS_PER_CTA=g_per_cta,
            num_warps=4,
        )
        return q, s_storage.t()[:m, :]
    _draft_quant_fp8_colmajor_ue8m0_f32_kernel[(m, triton.cdiv(num_g, g_per_cta))](
        x_2d,
        q,
        s_storage,
        m,
        M_PAD=m_pad,
        NUM_GROUPS=num_g,
        GROUPS_PER_CTA=g_per_cta,
        num_warps=4,
    )
    return q, s_storage.t()[:m, :]


def install_draft_colmajor_fp8_quant(root_module: torch.nn.Module) -> int:
    """Wrap Draft-only `Fp8LinearMethod.w8a8_block_fp8_linear` instances on SM90 GPUs
    when `weight_block_size == [32, 32]` and `act_scale_ue8m0 == True`.
    Never modifies class attributes or any target-model linear module.
    """
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return 0
    try:
        import sglang.srt.layers.quantization.fp8_utils as _fp8_u
        from sglang.kernels.ops.gemm.fp8_kernel import (
            w8a8_block_fp8_matmul_deepgemm,
        )
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
        from sglang.srt.layers.quantization.fp8_utils import (
            _deepgemm_block_fp8_supported,
            _ue8m0_deepgemm_skips_block32,
            deepgemm_w8a8_block_fp8_linear_with_fallback,
        )
    except Exception:
        return 0
    _eligible_fp8_fns = {deepgemm_w8a8_block_fp8_linear_with_fallback}
    _fi_dg = getattr(
        _fp8_u, "flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback", None
    )
    if _fi_dg is not None:
        _eligible_fp8_fns.add(_fi_dg)

    seen_qms = set()
    patched = 0
    for mod in root_module.modules():
        qm = getattr(mod, "quant_method", None)
        if not isinstance(qm, Fp8LinearMethod) or id(qm) in seen_qms:
            continue
        seen_qms.add(id(qm))
        orig_fn = getattr(qm, "w8a8_block_fp8_linear", None)
        if orig_fn is None:
            continue
        base_fn = getattr(orig_fn, "func", orig_fn)
        orig_kw = getattr(orig_fn, "keywords", None) or {}
        is_ue8m0 = bool(orig_kw.get("act_scale_ue8m0", False)) or (
            getattr(getattr(qm, "quant_config", None), "scale_fmt", None) == "ue8m0"
        )
        if not (
            getattr(qm, "block_quant", False)
            and list(getattr(qm, "weight_block_size", None) or []) == [32, 32]
            and base_fn in _eligible_fp8_fns
            and is_ue8m0
            and not bool(getattr(qm, "_dspine2_draft_colmajor_fp8_patched", False))
        ):
            continue

        def _make_wrapped(fallback_fn):
            def _wrapped_draft_block32_fp8_linear(
                input: torch.Tensor,
                weight: torch.Tensor,
                block_size,
                weight_scale: torch.Tensor,
                input_scale: Optional[torch.Tensor] = None,
                bias: Optional[torch.Tensor] = None,
                **kwargs,
            ) -> torch.Tensor:
                if (
                    input_scale is not None
                    or input.dtype != torch.bfloat16
                    or not input.is_cuda
                    or weight.ndim != 2
                    or (int(weight.shape[1]) % 32) != 0
                    or list(block_size) != [32, 32]
                    or not _deepgemm_block_fp8_supported(
                        weight.shape, block_size, input.dtype
                    )
                    or _ue8m0_deepgemm_skips_block32(
                        block_size, weight_scale, input_scale
                    )
                ):
                    return fallback_fn(
                        input=input,
                        weight=weight,
                        block_size=block_size,
                        weight_scale=weight_scale,
                        input_scale=input_scale,
                        bias=bias,
                        **kwargs,
                    )
                input_2d = input.reshape(-1, input.shape[-1])
                if int(input_2d.shape[0]) <= 0 or not input_2d.is_contiguous():
                    return fallback_fn(
                        input=input,
                        weight=weight,
                        block_size=block_size,
                        weight_scale=weight_scale,
                        input_scale=input_scale,
                        bias=bias,
                        **kwargs,
                    )
                q_in, x_sc = draft_quant_fp8_colmajor_ue8m0_f32(input_2d)
                out = w8a8_block_fp8_matmul_deepgemm(
                    q_in,
                    weight,
                    x_sc,
                    weight_scale,
                    block_size,
                    output_dtype=input.dtype,
                )
                if bias is not None:
                    out += bias
                return out.to(dtype=input.dtype).view(*input.shape[:-1], weight.shape[0])

            _wrapped_draft_block32_fp8_linear.func = (
                deepgemm_w8a8_block_fp8_linear_with_fallback
            )
            return _wrapped_draft_block32_fp8_linear

        qm.w8a8_block_fp8_linear = _make_wrapped(orig_fn)
        qm._dspine2_draft_colmajor_fp8_patched = True
        patched += 1
    return patched


@triton.jit
def _qsp_topm_embed_parallel_kernel(
    anchor_ids_ptr,  # [bs] int64 (stride = ANC_STRIDE)
    top_vals_ptr,  # [bs * (B - 1), TOP_M] bf16/fp32
    top_idx_ptr,  # [bs * (B - 1), TOP_M] int32/int64
    raw_inv_temp_ptr,  # [1] fp32
    full_embed_ptr,  # [vocab_size, H] bf16
    emb_core_ptr,  # [core_k, H] bf16
    en_out_ptr,  # [bs * B, H] bf16
    vocab_size,
    core_k,
    ANC_STRIDE: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    TOP_M: tl.constexpr,
    PAD_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_H: tl.constexpr,
):
    """Tile hidden width `H` across CTAs for arbitrary `B`, `H`, and `TOP_M`;
    defer RMSNorm into the subsequent Spine Q/KV dynamic-FP8 quantizer.
    """
    tok = tl.program_id(0).to(tl.int64)
    b = tok // B
    j = tok - b * B
    out_base = en_out_ptr + tok * H
    d_idx = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_idx < H

    if j == 0:
        aid = tl.load(anchor_ids_ptr + b * ANC_STRIDE).to(tl.int64)
        aid = tl.minimum(tl.maximum(aid, 0), vocab_size - 1)
        if EVEN_H:
            tl.store(out_base + d_idx, tl.load(full_embed_ptr + aid * H + d_idx))
        else:
            tl.store(
                out_base + d_idx,
                tl.load(full_embed_ptr + aid * H + d_idx, mask=d_mask, other=0.0),
                mask=d_mask,
            )
        return

    snd_row = b * (B - 1) + (j - 1)
    offs_m = tl.arange(0, PAD_M)
    m_valid = offs_m < TOP_M
    tv = tl.load(
        top_vals_ptr + snd_row * TOP_M + offs_m,
        mask=m_valid,
        other=float("-inf"),
    ).to(tl.float32)
    ti = tl.load(
        top_idx_ptr + snd_row * TOP_M + offs_m,
        mask=m_valid,
        other=0,
    ).to(tl.int64)
    ti = tl.minimum(tl.maximum(ti, 0), core_k - 1)

    raw_t = tl.load(raw_inv_temp_ptr).to(tl.float32)
    beta = 0.5 + 11.5 * tl.sigmoid(raw_t)
    sc = tl.where(m_valid, tv * beta, float("-inf"))
    sc_max = tl.max(sc, axis=0)
    exp_s = tl.where(m_valid, tl.exp(sc - sc_max), 0.0)
    p_bf16 = (exp_s / tl.maximum(tl.sum(exp_s, axis=0), 1.0e-30)).to(tl.bfloat16)
    p_f32 = p_bf16.to(tl.float32)

    if EVEN_H:
        emb_tile = tl.load(
            emb_core_ptr + ti[:, None] * H + d_idx[None, :],
            mask=m_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        ep = tl.sum(emb_tile * p_f32[:, None], axis=0).to(tl.bfloat16)
        tl.store(out_base + d_idx, ep)
    else:
        emb_tile = tl.load(
            emb_core_ptr + ti[:, None] * H + d_idx[None, :],
            mask=m_valid[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        ep = tl.sum(emb_tile * p_f32[:, None], axis=0).to(tl.bfloat16)
        tl.store(out_base + d_idx, ep, mask=d_mask)
