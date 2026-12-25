"""Generalized SM90 rowwise-scaled FP8 skinny GEMM & adaptive dispatcher for DSpine2 draft projections.

Dispatched dynamically via `DraftHardwareProfile` (`GPUProfile`) without restricting concurrency,
batch size, or hardcoding specific `(M, N, K)` dimension tables.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from sglang_dspine.hw_profile import (
    GPU_CATEGORY_INFERENCE,
    DraftHardwareProfile,
    get_draft_hw_profile,
)

try:
    from sglang.kernels.ops.gemm import fp8_scaled_mm as _sglang_fp8_scaled_mm
except ImportError:
    _sglang_fp8_scaled_mm = None

try:
    import sgl_kernel as _sgl_kernel
except ImportError:
    _sgl_kernel = None


@triton.jit
def _skinny_fp8_fwd(
    A,
    B,
    SA,
    SB,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PREC: tl.constexpr,
    MASK_N: tl.constexpr,
):
    i = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    m = (i // num_n) * BM + tl.arange(0, BM)
    n = (i % num_n) * BN + tl.arange(0, BN)
    mm = (m % M).to(tl.int64)
    nn = (n % N if MASK_N else n).to(tl.int64)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for j in range(K // BK):
        k_off = j * BK + k
        x = tl.load(A + mm[:, None] * K + k_off[None, :])
        w = tl.load(B + nn[None, :] * K + k_off[:, None])
        acc = tl.dot(x, w, acc)
    sa = tl.load(SA + mm).to(tl.float32)
    sb = tl.load(SB + nn).to(tl.float32)
    if PREC == 1:
        acc = (acc * sa[:, None]) * sb[None, :]
    elif PREC == 2:
        acc = (acc * sb[None, :]) * sa[:, None]
    else:
        acc = acc * (sa[:, None] * sb[None, :])
    store_mask = (
        (m[:, None] < M) & (n[None, :] < N) if MASK_N else (m[:, None] < M)
    )
    tl.store(
        C + m[:, None].to(tl.int64) * N + n[None, :].to(tl.int64),
        acc,
        mask=store_mask,
    )


def _select_skinny_fp8_tile(
    m: int,
    n: int,
    k: int,
    profile: DraftHardwareProfile,
) -> tuple[int, int, int, int, int]:
    # SM90 WGMMA requires BM >= 64 to emit native m64n*k32 Tensor-Core instructions.
    bm = 64
    warps = 4
    max_st = profile.triton_max_stages
    can_bk128 = (k % 128 == 0) and (k >= 256)
    m_tiles = triton.cdiv(m, bm)
    num_sms = max(profile.num_sms, 1)

    if n <= 512:
        return bm, 16, (128 if can_bk128 else 64), warps, min(3, max_st)
    if n <= 1024:
        if m_tiles == 1 and k <= 5120:
            return bm, 16, (128 if can_bk128 else 64), warps, min(3, max_st)
        return bm, 32, (128 if can_bk128 else 64), warps, min(4, max_st)

    ctas_bn64 = m_tiles * triton.cdiv(n, 64)
    if ctas_bn64 >= 6 * num_sms:
        return bm, 64, (128 if can_bk128 else 64), warps, min(4, max_st)
    if m_tiles == 1 and k <= 1024 and ctas_bn64 >= num_sms and 4096 <= n < 16000:
        return bm, 64, 64, warps, min(4, max_st)
    return bm, 32, (128 if can_bk128 else 64), warps, min(4, max_st)


def launch_skinny_fp8_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    bm: int,
    bn: int,
    bk: int,
    warps: int,
    stages: int,
    prec: int = 2,
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    mask_n = (n % bn) != 0
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _skinny_fp8_fwd[grid](
        a,
        b,
        sa,
        sb,
        c,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        prec,
        mask_n,
        num_warps=warps,
        num_stages=stages,
    )
    return c


def scaled_fp8_skinny_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    use_fast_accum: bool,
) -> torch.Tensor:
    """Rowwise e4m3 GEMM accelerating small/medium-M draft projections on eligible GPUs."""
    m, k = a.shape
    n = b.shape[1]
    if (
        a.is_cuda
        and m > 0
        and k >= 128
        and (k % 64 == 0)
        and n >= 64
        and (n % 16 == 0)
        and out_dtype == torch.bfloat16
        and use_fast_accum
        and a.dtype == b.dtype == torch.float8_e4m3fn
        and a.is_contiguous()
        and b.stride() == (1, k)
        and scale_a.numel() == m
        and scale_b.numel() == n
        and scale_a.is_contiguous()
        and scale_b.is_contiguous()
    ):
        profile = get_draft_hw_profile(a.device)
        if profile.use_skinny_fp8_gemm and m <= profile.skinny_fp8_max_m:
            bm, bn, bk, warps, stages = _select_skinny_fp8_tile(m, n, k, profile)
            return launch_skinny_fp8_mm(
                a, b, scale_a, scale_b, bm, bn, bk, warps, stages, prec=2
            )
    sa_2d = scale_a.view(m, 1) if scale_a.ndim == 1 else scale_a
    sb_2d = scale_b.view(1, n) if scale_b.ndim == 1 else scale_b
    return torch._scaled_mm(
        a,
        b,
        scale_a=sa_2d,
        scale_b=sb_2d,
        out_dtype=out_dtype,
        use_fast_accum=use_fast_accum,
    )


def adaptive_rowwise_fp8_mm(
    a_fp8: torch.Tensor,
    b_col: torch.Tensor,
    scale_a_1d: torch.Tensor,
    scale_b_1d: torch.Tensor,
    scale_b_2d: torch.Tensor,
    *,
    backend: str = "sglang",
    profile: DraftHardwareProfile | None = None,
) -> torch.Tensor:
    """Hardware-profiled hybrid rowwise FP8 GEMM dispatcher.

    - `M <= 32` or large-M / large-N: routes to CUTLASS Split-K `sglang.kernels.ops.gemm.fp8_scaled_mm`.
    - `32 < M <= profile.skinny_fp8_max_m` on SM90a inference/compute tiers (for `N <= 16384`
      or `M <= 64`): routes to single-wave WGMMA `launch_skinny_fp8_mm`, eliminating cuBLASLt /
      CUTLASS medium-M wave scheduling overhead.
    """
    m, k = a_fp8.shape
    n = b_col.shape[1]
    prof = profile if profile is not None else get_draft_hw_profile(a_fp8.device)
    eff_max_m = prof.skinny_fp8_max_m
    if (
        prof.category == GPU_CATEGORY_INFERENCE
        and prof.use_skinny_fp8_gemm
        and eff_max_m == 160
        and not os.environ.get("SGLANG_DSPINE2_SKINNY_MAX_M", "").strip()
    ):
        # Dense multi-proposal drafters (e.g. bs=32 x B_prop=7 -> M=224..320) stay in the
        # BM=64 WGMMA regime where 4..5 M-tiles outpace BM=128 CUTLASS 2-tile quantization.
        eff_max_m = 320
    if (
        prof.use_skinny_fp8_gemm
        and 32 < m <= eff_max_m
        and k >= 128
        and (k % 64 == 0)
        and n >= 64
        and (n % 16 == 0)
        and (n <= 16384 or m <= 64)
        and a_fp8.is_contiguous()
        and b_col.stride() == (1, k)
    ):
        bm, bn, bk, warps, stages = _select_skinny_fp8_tile(m, n, k, prof)
        return launch_skinny_fp8_mm(
            a_fp8,
            b_col,
            scale_a_1d.view(-1)[:m].contiguous(),
            scale_b_1d,
            bm,
            bn,
            bk,
            warps,
            stages,
            prec=2,
        )

    sa_2d = scale_a_1d.view(-1)[:m].view(m, 1)
    if backend == "sglang" and _sglang_fp8_scaled_mm is not None:
        return _sglang_fp8_scaled_mm(
            a_fp8, b_col, sa_2d, scale_b_2d, torch.bfloat16
        )
    if _sgl_kernel is not None and hasattr(_sgl_kernel, "fp8_scaled_mm"):
        return _sgl_kernel.fp8_scaled_mm(
            a_fp8, b_col, sa_2d, scale_b_2d, torch.bfloat16
        )
    return torch._scaled_mm(
        a_fp8,
        b_col,
        scale_a=sa_2d,
        scale_b=scale_b_2d,
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )
