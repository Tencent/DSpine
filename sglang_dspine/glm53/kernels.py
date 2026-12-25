"""Hardware-Adaptive Quantized & Fused Triton Operator Suite for GLM-5.3-Flash DSpine2.

Implements the generalized, zero-sync CUDA-Graph operator suite for `Glm53DSpine2DraftModel`
across `TP = 1, 2, 4, 8, 16`, arbitrary `block_size >= 2` (`B_PROP >= 1`), and universal
hardware capability profiles (`compute` / `inference` / `edge`, with SM80/SM86/CPU fallback):
  1. Dual-path quantized weights (`Glm53LinearWeight` & `DSA3DWeight`):
     - Pre-quantized calibrated `FP8` (`float8_e4m3fn` + per-channel `float32` scale),
     - Pre-quantized calibrated `MXFP4` (`E2M1` + group-32 `UE8M0` via C++ Marlin on SM80+
       with seamless BF16 fallback on unsupported targets),
     - Online MSE-optimal `FP8` quantization from BF16 weights,
     - Hardware-profiled hybrid `adaptive_rowwise_fp8_mm` (`sglang fp8_scaled_mm` + SM90a
       WGMMA `scaled_fp8_skinny_mm`).
  2. Unfolded 5-Layer `context_proj` (`[H, 6*H]`, -80% weight volume) + fused diagonal
     `layer_fusion_weights` residual + RMSNorm (`_ctx5_unfolded_add_rmsnorm_kernel`).
  3. Generalized `B_PROP >= 1` Fused Entry, `DFlashGroupedConv`, `DSA-MLA` (fused dual
     `qa_norm + kva_norm`, fused FP8 WGMMA `w_kc -> q_grp` & `o_lat -> w_vc -> o_heads`,
     all 4 MLA KV cache formats), and `CLSM-KDA` (dynamic midpoint `B_PROP // 2` and
     automatic `(I + L^8)` nilpotent inverse for `B_PROP > 8`) + compact BF16 TP AllReduce.
  4. Parallelized 2D Top-16 Soft-Token Spine Gather, Strided TP-Sharded 155K Pass-1 LM Head
     + Compact `uint32` Top-K Merge, VRAM-Budget-Aware `GU_e` Tail Cache, and SM90 WGMMA
     FP8 Candidate Gather-Dot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang_dspine.fp8_gemm import adaptive_rowwise_fp8_mm
from sglang_dspine.hw_profile import DraftHardwareProfile, get_draft_hw_profile
from sglang_dspine.qwen4.kernels import (
    _entry_dual_eh_norm_fp8_kernel,
    _quant_per_token_fp8,
    _resolve_fp8_mm_backend,
    _swiglu_bf16_or_fp8_kernel,
)
from sglang_dspine.qwen4.tail_and_commit import (
    _add_and_rmsnorm_fp8_kernel,
    _pfx7_kv_store_attn_fp8_kernel,
    _qsp_core8k_tile_top16_kernel,
    _qsp_rms_writeback_ctx_rmsnorm_kernel,
    _reduce_tile_argmax_kernel,
    _vocab_tile_top16_kernel,
    triton_fast_vocab_topk,
)

try:
    import sglang.srt.layers.quantization.marlin_utils_fp4 as _mfp4
    from sglang.kernels.ops.quantization.gptq_marlin_repack import (
        gptq_marlin_repack as _gptq_marlin_repack,
    )
    from sglang.srt.layers.quantization.marlin_utils import (
        marlin_make_workspace as _marlin_make_workspace,
        marlin_permute_scales as _marlin_permute_scales,
    )

    _HAS_MARLIN_FP4 = True
except Exception:
    _mfp4 = None
    _gptq_marlin_repack = None
    _marlin_make_workspace = None
    _marlin_permute_scales = None
    _HAS_MARLIN_FP4 = False


# ============================================================================
# 0. Optimal-Scale Online Quantization, MXFP4 Decode & Unified Linear Wrapper
# ============================================================================


def dequantize_mxfp4_tensor(
    packed_i8: torch.Tensor, scale_e8m0: torch.Tensor
) -> torch.Tensor:
    """Bit-exact dequantizer for packed MXFP4 (`int8 [N, K//2]` + `float8_e8m0fnu [N, K//32]`)."""
    u8 = packed_i8.view(torch.uint8)
    n, k_half = u8.shape
    k = k_half * 2
    codes = torch.empty((n, k), dtype=torch.uint8, device=u8.device)
    codes[:, 0::2] = u8 & 0x0F
    codes[:, 1::2] = u8 >> 4
    mag_idx = codes & 0x07
    sign = (codes & 0x08) != 0
    qmag = torch.where(
        mag_idx <= 4,
        mag_idx.to(torch.float32) * 0.5,
        torch.where(mag_idx == 5, 3.0, torch.where(mag_idx == 6, 4.0, 6.0)),
    )
    qvals = torch.where(sign, -qmag, qmag)
    sc = scale_e8m0.to(torch.float32)
    return (qvals.view(n, k // 32, 32) * sc.unsqueeze(-1)).reshape(n, k)


@torch.no_grad()
def quantize_fp8_rowwise_mse(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast MSE-optimal per-row `float8_e4m3fn` quantizer (`[N, K]` -> `(q_fp8, scale_1d)`)."""
    wf = w.float()
    n, k = wf.shape
    base_sc = (wf.abs().amax(dim=1) / 448.0).clamp_min(1.0e-12)
    # For very large vocab matrices (> 64K rows), 3-point search avoids startup memory bloat.
    ratios = (0.92, 0.96, 1.00) if n > 65536 else (0.80, 0.88, 0.94, 0.98, 1.00, 1.02)
    best_loss = torch.full((n,), float("inf"), dtype=torch.float32, device=w.device)
    best_sc = base_sc.clone()
    best_q = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=w.device)
    for r in ratios:
        sc = (base_sc * r).clamp_min(1.0e-12)
        qc = (wf / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        loss = (qc.float() * sc[:, None] - wf).square().sum(dim=1)
        better = loss < best_loss
        best_loss = torch.where(better, loss, best_loss)
        best_sc = torch.where(better, sc, best_sc)
        best_q = torch.where(better[:, None], qc, best_q)
    return best_q.contiguous(), best_sc.contiguous()


@dataclass
class Glm53LinearWeight:
    """Unified linear weight supporting calibrated/online `FP8`, `Marlin-MXFP4`, and `BF16`."""

    mode: str  # "fp8" | "marlin_mxfp4" | "bf16"
    out_features: int
    in_features: int
    w_fp8_row: Optional[torch.Tensor] = None
    w_fp8_col: Optional[torch.Tensor] = None
    scale_1d: Optional[torch.Tensor] = None
    scale_2d: Optional[torch.Tensor] = None
    w_bf16: Optional[torch.Tensor] = None
    backend: str = "none"
    # Marlin MXFP4 fields
    marlin_qw: Optional[torch.Tensor] = None
    marlin_sc: Optional[torch.Tensor] = None
    marlin_ws: Optional[torch.Tensor] = None
    raw_mxfp4_i8: Optional[torch.Tensor] = None
    raw_mxfp4_sc: Optional[torch.Tensor] = None

    @property
    def use_fp8(self) -> bool:
        return self.mode == "fp8"

    @property
    def needs_fp8_act(self) -> bool:
        return self.mode == "fp8"

    @classmethod
    def from_bf16(
        cls,
        w: torch.Tensor,
        *,
        use_fp8: bool = True,
        fast_rtn: bool = False,
    ) -> Glm53LinearWeight:
        w_c = w.detach().to(torch.bfloat16).contiguous()
        n, k = w_c.shape
        backend = (
            _resolve_fp8_mm_backend(w_c.device)
            if (use_fp8 and w_c.is_cuda and n >= 16 and k >= 64 and (n % 16 == 0) and (k % 16 == 0))
            else "none"
        )
        if backend == "none":
            return cls(
                mode="bf16",
                out_features=n,
                in_features=k,
                w_bf16=w_c,
                backend="none",
            )
        if fast_rtn:
            sc = (w_c.float().abs().amax(dim=1) / 448.0).clamp_min(1.0e-12).contiguous()
            wq = (
                (w_c.float() / sc[:, None])
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .contiguous()
            )
        else:
            wq, sc = quantize_fp8_rowwise_mse(w_c)
        return cls(
            mode="fp8",
            out_features=n,
            in_features=k,
            w_fp8_row=wq,
            w_fp8_col=wq.t(),
            scale_1d=sc,
            scale_2d=sc.view(1, n),
            backend=backend,
        )

    @classmethod
    def from_prequant_fp8(
        cls,
        w_fp8: torch.Tensor,
        scale_1d: torch.Tensor,
        *,
        use_fp8: bool = True,
        row_fold: Optional[torch.Tensor] = None,
    ) -> Glm53LinearWeight:
        wq = w_fp8.detach().contiguous()
        n, k = wq.shape
        sc = scale_1d.detach().to(device=wq.device, dtype=torch.float32).reshape(n).contiguous()
        backend = (
            _resolve_fp8_mm_backend(wq.device)
            if (use_fp8 and wq.is_cuda and n >= 16 and k >= 64 and (n % 16 == 0) and (k % 16 == 0))
            else "none"
        )
        if row_fold is not None:
            rf = row_fold.detach().to(device=wq.device, dtype=torch.float32).reshape(-1)
            if rf.numel() == 1:
                rf = rf.expand(n)
            if backend == "none":
                w_bf = (wq.float() * (sc * rf)[:, None]).to(torch.bfloat16).contiguous()
                return cls(mode="bf16", out_features=n, in_features=k, w_bf16=w_bf)
            neg = (rf < 0.0)[:, None]
            wq = torch.where(neg, (-wq.float()).to(torch.float8_e4m3fn), wq).contiguous()
            sc = (sc * rf.abs()).clamp_min(1.0e-12).contiguous()
        elif backend == "none":
            w_bf = (wq.float() * sc[:, None]).to(torch.bfloat16).contiguous()
            return cls(mode="bf16", out_features=n, in_features=k, w_bf16=w_bf)
        return cls(
            mode="fp8",
            out_features=n,
            in_features=k,
            w_fp8_row=wq,
            w_fp8_col=wq.t(),
            scale_1d=sc,
            scale_2d=sc.view(1, n),
            backend=backend,
        )

    @classmethod
    def from_prequant_mxfp4(
        cls,
        packed_i8: torch.Tensor,
        scale_e8m0: torch.Tensor,
        *,
        use_marlin: bool = True,
        fallback_fp8: bool = True,
        row_fold: Optional[torch.Tensor] = None,
    ) -> Glm53LinearWeight:
        pi8 = packed_i8.detach().contiguous()
        se8 = scale_e8m0.detach().contiguous()
        n, k_half = pi8.shape
        k = k_half * 2
        can_marlin = (
            use_marlin
            and _HAS_MARLIN_FP4
            and pi8.is_cuda
            and row_fold is None
            and (k % 128 == 0 or (k % 64 == 0 and n % 128 == 0))
            and (n % 64 == 0)
        )
        if can_marlin:
            dev = pi8.device
            ws = _marlin_make_workspace(dev)
            perm = torch.empty(0, dtype=torch.int, device=dev)
            qw_t = pi8.view(torch.int32).T.contiguous()
            mqw = _gptq_marlin_repack(
                b_q_weight=qw_t,
                perm=perm,
                size_k=k,
                size_n=n,
                num_bits=4,
            )
            norm_sc = _mfp4._normalize_scale_tensor(se8, torch.bfloat16).T.contiguous()
            perm_sc = _marlin_permute_scales(
                s=norm_sc,
                size_k=k,
                size_n=n,
                group_size=32,
            )
            proc_sc = _mfp4.mxfp4_marlin_process_scales(
                perm_sc, input_dtype=torch.bfloat16
            )
            return cls(
                mode="marlin_mxfp4",
                out_features=n,
                in_features=k,
                marlin_qw=mqw,
                marlin_sc=proc_sc,
                marlin_ws=ws,
                raw_mxfp4_i8=pi8,
                raw_mxfp4_sc=se8,
                backend="marlin_mxfp4",
            )
        w_deq = dequantize_mxfp4_tensor(pi8, se8)
        if row_fold is not None:
            rf = row_fold.detach().to(device=pi8.device, dtype=torch.float32).reshape(-1)
            w_deq = w_deq * (rf.expand(n) if rf.numel() == 1 else rf)[:, None]
        return cls.from_bf16(w_deq.to(torch.bfloat16), use_fp8=fallback_fp8)

    def to_bf16_tensor(self) -> torch.Tensor:
        if self.w_bf16 is not None:
            return self.w_bf16
        if self.mode == "fp8":
            assert self.w_fp8_row is not None and self.scale_1d is not None
            return (self.w_fp8_row.float() * self.scale_1d[:, None]).to(torch.bfloat16)
        if self.raw_mxfp4_i8 is not None and self.raw_mxfp4_sc is not None:
            return dequantize_mxfp4_tensor(self.raw_mxfp4_i8, self.raw_mxfp4_sc).to(
                torch.bfloat16
            )
        raise RuntimeError(f"Cannot materialize BF16 from mode={self.mode!r}")

    def release_raw_mxfp4(self) -> None:
        self.raw_mxfp4_i8 = None
        self.raw_mxfp4_sc = None

    @classmethod
    def concat_rows(
        cls,
        parts: Sequence[Glm53LinearWeight],
        *,
        use_fp8: bool = True,
        use_marlin: bool = True,
    ) -> Glm53LinearWeight:
        assert len(parts) > 0
        if len(parts) == 1:
            return parts[0]
        if all(p.mode == "fp8" for p in parts):
            wq = torch.cat([p.w_fp8_row for p in parts], dim=0).contiguous()  # type: ignore[arg-type]
            sc = torch.cat([p.scale_1d for p in parts], dim=0).contiguous()  # type: ignore[arg-type]
            n, k = wq.shape
            return cls(
                mode="fp8",
                out_features=n,
                in_features=k,
                w_fp8_row=wq,
                w_fp8_col=wq.t(),
                scale_1d=sc,
                scale_2d=sc.view(1, n),
                backend=parts[0].backend,
            )
        if all(
            p.mode == "marlin_mxfp4"
            and p.raw_mxfp4_i8 is not None
            and p.raw_mxfp4_sc is not None
            for p in parts
        ):
            pi8 = torch.cat([p.raw_mxfp4_i8 for p in parts], dim=0).contiguous()  # type: ignore[arg-type]
            se8 = torch.cat([p.raw_mxfp4_sc for p in parts], dim=0).contiguous()  # type: ignore[arg-type]
            out = cls.from_prequant_mxfp4(
                pi8, se8, use_marlin=use_marlin, fallback_fp8=use_fp8
            )
            out.release_raw_mxfp4()
            for p in parts:
                p.release_raw_mxfp4()
            return out
        w_cat = torch.cat([p.to_bf16_tensor() for p in parts], dim=0).contiguous()
        return cls.from_bf16(w_cat, use_fp8=use_fp8)


FP8LinearWeight = Glm53LinearWeight


def load_linear_from_sd(
    sd: Dict[str, torch.Tensor],
    key: str,
    device: torch.device,
    *,
    use_fp8: bool = True,
    use_marlin: bool = True,
    row_slice: Optional[slice] = None,
    col_slice: Optional[slice] = None,
    row_fold: Optional[torch.Tensor] = None,
    pad_rows: int = 0,
) -> Glm53LinearWeight:
    """Load one 2D projection from `sd` (supporting pre-quantized MXFP4, FP8, or BF16)."""
    if key not in sd:
        raise KeyError(f"Missing required GLM-5.3 DSpine2 checkpoint tensor: {key!r}")
    raw = sd[key].to(device=device)
    mxfp4_sc_key = (key[: -len(".weight")] + ".scale") if key.endswith(".weight") else ""
    fp8_sc_key = key + "_scale"

    # Path A: Offline MXFP4 (`int8 [N, K//2]` + `float8_e8m0fnu [N, K//32]`)
    if raw.dtype == torch.int8 and mxfp4_sc_key in sd:
        sc_e8 = sd[mxfp4_sc_key].to(device=device)
        if row_slice is not None:
            raw = raw[row_slice]
            sc_e8 = sc_e8[row_slice]
        if col_slice is not None:
            c0 = 0 if col_slice.start is None else int(col_slice.start)
            c1 = raw.shape[1] * 2 if col_slice.stop is None else int(col_slice.stop)
            assert c0 % 32 == 0 and c1 % 32 == 0
            raw = raw[:, c0 // 2 : c1 // 2]
            sc_e8 = sc_e8[:, c0 // 32 : c1 // 32]
        if pad_rows > 0:
            w_bf = dequantize_mxfp4_tensor(raw.contiguous(), sc_e8.contiguous())
            if row_fold is not None:
                rf = row_fold.to(device=device, dtype=torch.float32).reshape(-1)
                w_bf = w_bf * (rf.expand(w_bf.shape[0]) if rf.numel() == 1 else rf)[:, None]
            w_bf = F.pad(w_bf, (0, 0, 0, pad_rows))
            return Glm53LinearWeight.from_bf16(w_bf.to(torch.bfloat16), use_fp8=use_fp8)
        return Glm53LinearWeight.from_prequant_mxfp4(
            raw.contiguous(),
            sc_e8.contiguous(),
            use_marlin=use_marlin,
            fallback_fp8=use_fp8,
            row_fold=row_fold,
        )

    # Path B: Offline Calibrated FP8 (`float8_e4m3fn [N, K]` + `float32 [N]`)
    if raw.dtype == torch.float8_e4m3fn and fp8_sc_key in sd:
        sc = sd[fp8_sc_key].to(device=device, dtype=torch.float32)
        if row_slice is not None:
            raw = raw[row_slice]
            sc = sc[row_slice]
        if col_slice is not None:
            raw = raw[:, col_slice]
        if pad_rows > 0:
            raw_u8 = F.pad(raw.view(torch.uint8), (0, 0, 0, pad_rows), value=0)
            raw = raw_u8.view(torch.float8_e4m3fn)
            sc = F.pad(sc, (0, pad_rows), value=1.0)
            if row_fold is not None:
                rf = row_fold.to(device=device, dtype=torch.float32).reshape(-1)
                row_fold = F.pad(rf, (0, pad_rows), value=1.0)
        return Glm53LinearWeight.from_prequant_fp8(
            raw.contiguous(),
            sc.contiguous(),
            use_fp8=use_fp8,
            row_fold=row_fold,
        )

    # Path C: BF16 / FP32 weight -> Online MSE-optimal FP8 or BF16 fallback
    wf = raw.float()
    if row_slice is not None:
        wf = wf[row_slice]
    if col_slice is not None:
        wf = wf[:, col_slice]
    if row_fold is not None:
        rf = row_fold.to(device=device, dtype=torch.float32).reshape(-1)
        wf = wf * (rf.expand(wf.shape[0]) if rf.numel() == 1 else rf)[:, None]
    if pad_rows > 0:
        wf = F.pad(wf, (0, 0, 0, pad_rows))
    return Glm53LinearWeight.from_bf16(wf.to(torch.bfloat16), use_fp8=use_fp8)


def glm53_linear(
    x_bf16: Optional[torch.Tensor],
    w: Glm53LinearWeight,
    *,
    x_fp8: Optional[torch.Tensor] = None,
    x_scale: Optional[torch.Tensor] = None,
    scratch_fp8: Optional[torch.Tensor] = None,
    scratch_scale: Optional[torch.Tensor] = None,
    hw_profile: Optional[DraftHardwareProfile] = None,
) -> torch.Tensor:
    if w.mode == "marlin_mxfp4":
        assert (
            _HAS_MARLIN_FP4
            and x_bf16 is not None
            and w.marlin_qw is not None
            and w.marlin_sc is not None
            and w.marlin_ws is not None
        )
        return _mfp4.apply_fp4_marlin_linear(
            input=x_bf16,
            weight=w.marlin_qw,
            weight_scale=w.marlin_sc,
            weight_global_scale=None,
            workspace=w.marlin_ws,
            size_n=w.out_features,
            size_k=w.in_features,
        )

    if w.mode != "fp8":
        assert x_bf16 is not None and w.w_bf16 is not None
        return F.linear(x_bf16, w.w_bf16)

    assert (
        w.w_fp8_col is not None
        and w.scale_1d is not None
        and w.scale_2d is not None
    )
    if x_fp8 is not None and x_scale is not None:
        orig_shape = x_fp8.shape[:-1]
        m = x_fp8.numel() // w.in_features
        out = adaptive_rowwise_fp8_mm(
            x_fp8.view(m, w.in_features),
            w.w_fp8_col,
            x_scale,
            w.scale_1d,
            w.scale_2d,
            backend=w.backend,
            profile=hw_profile,
        )
        return out.view(*orig_shape, w.out_features)

    assert x_bf16 is not None
    orig_shape = x_bf16.shape[:-1]
    x2 = x_bf16.contiguous().reshape(-1, w.in_features)
    m = x2.shape[0]
    xq = (
        scratch_fp8.view(-1)[: m * w.in_features].view(m, w.in_features)
        if scratch_fp8 is not None
        else torch.empty_like(x2, dtype=torch.float8_e4m3fn)
    )
    xs = (
        scratch_scale.view(-1)[:m].view(m, 1)
        if scratch_scale is not None
        else torch.empty((m, 1), device=x2.device, dtype=torch.float32)
    )
    _quant_per_token_fp8(x2, xq, xs)
    out = adaptive_rowwise_fp8_mm(
        xq,
        w.w_fp8_col,
        xs,
        w.scale_1d,
        w.scale_2d,
        backend=w.backend,
        profile=hw_profile,
    )
    return out.view(*orig_shape, w.out_features)


linear_fp8_or_bf16 = glm53_linear


@dataclass
class DSA3DWeight:
    """Calibrated/online FP8 + BF16 wrapper for 3D DSA-MLA `w_kc` and `w_vc`."""

    use_fp8: bool
    # For w_kc: fp8 is `[loc_H, 512, 256]`, scale is `[loc_H, 512]`, bf16 is `[loc_H, 256, 512]`
    # For w_vc: fp8 is `[loc_H, 256, 512]`, scale is `[loc_H, 256]`, bf16 is `[loc_H, 512, 256]` (`w_vc_t`)
    w_fp8: Optional[torch.Tensor]
    scale_2d: Optional[torch.Tensor]
    w_bf16: Optional[torch.Tensor]

    @classmethod
    def load_wkc(
        cls,
        sd: Dict[str, torch.Tensor],
        key: str,
        device: torch.device,
        *,
        head_slice: slice,
        use_fp8: bool,
    ) -> DSA3DWeight:
        raw = sd[key].to(device=device)[head_slice]  # [loc_H, 256, 512]
        sc_key = key + "_scale"
        loc_h, d_qk, r_lat = raw.shape
        can_fp8 = use_fp8 and device.type == "cuda"
        if raw.dtype == torch.float8_e4m3fn and sc_key in sd:
            sc = sd[sc_key].to(device=device, dtype=torch.float32)[head_slice].contiguous()
            if not can_fp8:
                if sc.shape[-1] == r_lat:
                    w_bf = (raw.float() * sc.unsqueeze(1)).to(torch.bfloat16).contiguous()
                else:
                    w_bf = (raw.float() * sc.unsqueeze(2)).to(torch.bfloat16).contiguous()
                return cls(False, None, None, w_bf)
            if sc.shape[-1] == r_lat:
                w_t_fp8 = raw.transpose(1, 2).contiguous()  # [loc_H, 512, 256]
                return cls(True, w_t_fp8, sc, None)
            # Legacy `[loc_H, 256]` scale -> requantize along output axis `[loc_H, 512]`
            raw = (raw.float() * sc.unsqueeze(2)).to(torch.bfloat16)
        if not can_fp8:
            return cls(False, None, None, raw.to(torch.bfloat16).contiguous())
        wt = raw.to(torch.bfloat16).transpose(1, 2).contiguous()  # [loc_H, 512, 256]
        wq2, sc1 = quantize_fp8_rowwise_mse(wt.reshape(loc_h * r_lat, d_qk))
        return cls(
            True,
            wq2.view(loc_h, r_lat, d_qk).contiguous(),
            sc1.view(loc_h, r_lat).contiguous(),
            None,
        )

    @classmethod
    def load_wvc(
        cls,
        sd: Dict[str, torch.Tensor],
        key: str,
        device: torch.device,
        *,
        head_slice: slice,
        use_fp8: bool,
    ) -> DSA3DWeight:
        raw = sd[key].to(device=device)[head_slice]  # [loc_H, 256, 512]
        sc_key = key + "_scale"
        loc_h, d_v, r_lat = raw.shape
        can_fp8 = use_fp8 and device.type == "cuda"
        if raw.dtype == torch.float8_e4m3fn and sc_key in sd:
            sc = sd[sc_key].to(device=device, dtype=torch.float32)[head_slice].contiguous()
            if not can_fp8:
                w_bf_t = (
                    (raw.float() * sc.unsqueeze(2))
                    .to(torch.bfloat16)
                    .transpose(1, 2)
                    .contiguous()
                )
                return cls(False, None, None, w_bf_t)
            return cls(True, raw.contiguous(), sc, None)
        if not can_fp8:
            return cls(
                False, None, None, raw.to(torch.bfloat16).transpose(1, 2).contiguous()
            )
        wq2, sc1 = quantize_fp8_rowwise_mse(raw.reshape(loc_h * d_v, r_lat))
        return cls(
            True,
            wq2.view(loc_h, d_v, r_lat).contiguous(),
            sc1.view(loc_h, d_v).contiguous(),
            None,
        )

    def materialize_bf16_wkc(self) -> torch.Tensor:
        if self.w_bf16 is not None:
            return self.w_bf16
        assert self.w_fp8 is not None and self.scale_2d is not None
        # w_fp8 is [loc_H, 512, 256], scale_2d is [loc_H, 512]
        return (
            (self.w_fp8.float() * self.scale_2d.unsqueeze(-1))
            .transpose(1, 2)
            .to(torch.bfloat16)
            .contiguous()
        )

    def materialize_bf16_wvc_t(self) -> torch.Tensor:
        if self.w_bf16 is not None:
            return self.w_bf16
        assert self.w_fp8 is not None and self.scale_2d is not None
        # w_fp8 is [loc_H, 256, 512], scale_2d is [loc_H, 256] -> transpose to [loc_H, 512, 256]
        return (
            (self.w_fp8.float() * self.scale_2d.unsqueeze(-1))
            .transpose(1, 2)
            .to(torch.bfloat16)
            .contiguous()
        )


# ============================================================================
# 1. Generalized Entry, Safe RMSNorm, Unfolded 5-Layer Context & Conv2 Kernels
# ============================================================================


@triton.jit
def _glm53_rmsnorm_bf16_and_fp8_kernel(
    x_ptr,
    w_ptr,
    out_bf16_ptr,
    out_fp8_ptr,
    scale_ptr,
    stride_xn: int,
    eps: float,
    WRITE_BF16: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    B_SRC: tl.constexpr = 0,
    B_DST: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mk = d < D
    src_row = (pid // B_DST) * B_SRC + (pid % B_DST) if B_DST > 0 else pid
    xf = tl.load(x_ptr + src_row * stride_xn + d, mask=mk, other=0.0).to(tl.float32)
    wf = tl.load(w_ptr + d, mask=mk, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + eps)
    y_bf = tl.where(mk, (xf * inv * wf).to(tl.bfloat16), 0.0)
    if WRITE_BF16:
        tl.store(out_bf16_ptr + pid * D + d, y_bf, mask=mk)
    if WRITE_FP8:
        yf = y_bf.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(yf), axis=0) / 448.0, 1.0e-12)
        tl.store(scale_ptr + pid, sc)
        yq = tl.minimum(tl.maximum(yf / sc, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + pid * D + d, yq, mask=mk)


@triton.jit
def _aux5_rmsnorm_fp8_kernel(
    aux_ptr,  # [M, 5, D] bf16
    valid_ptr,  # [M] bool
    w_ptr,  # [5, D] bf16
    out_bf16_ptr,  # [M, 5 * D] bf16 (written iff WRITE_BF16)
    out_fp8_ptr,  # [M, 5 * D] fp8e4nv (written iff WRITE_FP8)
    out_sc_ptr,  # [M] fp32 (written iff WRITE_FP8)
    eps: float,
    WRITE_BF16: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
):
    """Single-CTA-per-request 5-tap Aux RMSNorm + direct per-row FP8 quant (`5 * D` cols)."""
    pid_m = tl.program_id(0)
    d = tl.arange(0, D)
    vp = tl.load(valid_ptr + pid_m).to(tl.int1)

    if not vp:
        if WRITE_BF16:
            z_bf = tl.zeros([D], dtype=tl.bfloat16)
            for t in tl.static_range(5):
                tl.store(out_bf16_ptr + (pid_m * 5 + t) * D + d, z_bf)
        if WRITE_FP8:
            z_q = tl.zeros([D], dtype=tl.float8e4nv)
            for t in tl.static_range(5):
                tl.store(out_fp8_ptr + (pid_m * 5 + t) * D + d, z_q)
            tl.store(out_sc_ptr + pid_m, 1.0e-12)
        return

    xf0 = tl.load(aux_ptr + (pid_m * 5 + 0) * D + d).to(tl.float32)
    y0 = (xf0 * tl.rsqrt(tl.sum(xf0 * xf0, axis=0) / D + eps) * tl.load(w_ptr + 0 * D + d).to(tl.float32)).to(tl.bfloat16)

    xf1 = tl.load(aux_ptr + (pid_m * 5 + 1) * D + d).to(tl.float32)
    y1 = (xf1 * tl.rsqrt(tl.sum(xf1 * xf1, axis=0) / D + eps) * tl.load(w_ptr + 1 * D + d).to(tl.float32)).to(tl.bfloat16)

    xf2 = tl.load(aux_ptr + (pid_m * 5 + 2) * D + d).to(tl.float32)
    y2 = (xf2 * tl.rsqrt(tl.sum(xf2 * xf2, axis=0) / D + eps) * tl.load(w_ptr + 2 * D + d).to(tl.float32)).to(tl.bfloat16)

    xf3 = tl.load(aux_ptr + (pid_m * 5 + 3) * D + d).to(tl.float32)
    y3 = (xf3 * tl.rsqrt(tl.sum(xf3 * xf3, axis=0) / D + eps) * tl.load(w_ptr + 3 * D + d).to(tl.float32)).to(tl.bfloat16)

    xf4 = tl.load(aux_ptr + (pid_m * 5 + 4) * D + d).to(tl.float32)
    y4 = (xf4 * tl.rsqrt(tl.sum(xf4 * xf4, axis=0) / D + eps) * tl.load(w_ptr + 4 * D + d).to(tl.float32)).to(tl.bfloat16)

    if WRITE_BF16:
        tl.store(out_bf16_ptr + (pid_m * 5 + 0) * D + d, y0)
        tl.store(out_bf16_ptr + (pid_m * 5 + 1) * D + d, y1)
        tl.store(out_bf16_ptr + (pid_m * 5 + 2) * D + d, y2)
        tl.store(out_bf16_ptr + (pid_m * 5 + 3) * D + d, y3)
        tl.store(out_bf16_ptr + (pid_m * 5 + 4) * D + d, y4)

    if WRITE_FP8:
        f0, f1, f2, f3, f4 = (
            y0.to(tl.float32),
            y1.to(tl.float32),
            y2.to(tl.float32),
            y3.to(tl.float32),
            y4.to(tl.float32),
        )
        amax = tl.maximum(
            tl.maximum(
                tl.maximum(tl.max(tl.abs(f0), axis=0), tl.max(tl.abs(f1), axis=0)),
                tl.maximum(tl.max(tl.abs(f2), axis=0), tl.max(tl.abs(f3), axis=0)),
            ),
            tl.max(tl.abs(f4), axis=0),
        )
        sc = tl.maximum(amax / 448.0, 1.0e-12)
        tl.store(out_sc_ptr + pid_m, sc)
        tl.store(out_fp8_ptr + (pid_m * 5 + 0) * D + d, tl.minimum(tl.maximum(f0 / sc, -448.0), 448.0).to(tl.float8e4nv))
        tl.store(out_fp8_ptr + (pid_m * 5 + 1) * D + d, tl.minimum(tl.maximum(f1 / sc, -448.0), 448.0).to(tl.float8e4nv))
        tl.store(out_fp8_ptr + (pid_m * 5 + 2) * D + d, tl.minimum(tl.maximum(f2 / sc, -448.0), 448.0).to(tl.float8e4nv))
        tl.store(out_fp8_ptr + (pid_m * 5 + 3) * D + d, tl.minimum(tl.maximum(f3 / sc, -448.0), 448.0).to(tl.float8e4nv))
        tl.store(out_fp8_ptr + (pid_m * 5 + 4) * D + d, tl.minimum(tl.maximum(f4 / sc, -448.0), 448.0).to(tl.float8e4nv))


@triton.jit
def _silu_bf16_or_fp8_kernel(
    x_ptr,  # [M, D] bf16
    out_bf16_ptr,  # [M, D] bf16 (written iff WRITE_BF16)
    out_fp8_ptr,  # [M, D] fp8e4nv (written iff WRITE_FP8)
    out_sc_ptr,  # [M] fp32 (written iff WRITE_FP8)
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WRITE_BF16: tl.constexpr,
    WRITE_FP8: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mk = d < D
    xf = tl.load(x_ptr + pid * D + d, mask=mk, other=0.0).to(tl.float32)
    y_bf = tl.where(mk, (xf * tl.sigmoid(xf)).to(tl.bfloat16), 0.0)
    if WRITE_BF16:
        tl.store(out_bf16_ptr + pid * D + d, y_bf, mask=mk)
    if WRITE_FP8:
        yf = y_bf.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(yf), axis=0) / 448.0, 1.0e-12)
        tl.store(out_sc_ptr + pid, sc)
        yq = tl.minimum(tl.maximum(yf / sc, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + pid * D + d, yq, mask=mk)


@triton.jit
def _taps6_fuse_clean_fp8_kernel(
    aux_prev_ptr,  # [M, 5, D] bf16
    h_prev_ptr,  # [M, D] bf16
    aux_up_ptr,  # [M, D] bf16
    valid_ptr,  # [M] bool
    h_fused_out_ptr,  # [M, D] bf16
    taps6_bf16_out_ptr,  # [M, 6 * D] bf16 (written iff WRITE_TAPS_BF16)
    taps6_fp8_out_ptr,  # [M, 6 * D] fp8e4nv (written iff WRITE_TAPS_FP8)
    taps6_sc_out_ptr,  # [M] fp32 (written iff WRITE_TAPS_FP8)
    WRITE_TAPS_BF16: tl.constexpr,
    WRITE_TAPS_FP8: tl.constexpr,
    D: tl.constexpr,
):
    """Fuses `h_fused = (h_prev + aux_up) * vp` and `taps6 = [aux_prev * vp, h_prev * vp]` + FP8 quant."""
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    vp = tl.load(valid_ptr + pid).to(tl.int1)

    if not vp:
        z_bf = tl.zeros([D], dtype=tl.bfloat16)
        tl.store(h_fused_out_ptr + pid * D + d, z_bf)
        if WRITE_TAPS_BF16:
            for t in tl.static_range(6):
                tl.store(taps6_bf16_out_ptr + (pid * 6 + t) * D + d, z_bf)
        if WRITE_TAPS_FP8:
            z_q = tl.zeros([D], dtype=tl.float8e4nv)
            for t in tl.static_range(6):
                tl.store(taps6_fp8_out_ptr + (pid * 6 + t) * D + d, z_q)
            tl.store(taps6_sc_out_ptr + pid, 1.0e-12)
        return

    hp = tl.load(h_prev_ptr + pid * D + d)
    au = tl.load(aux_up_ptr + pid * D + d)
    tl.store(h_fused_out_ptr + pid * D + d, (hp + au).to(tl.bfloat16))

    if not (WRITE_TAPS_BF16 or WRITE_TAPS_FP8):
        return

    a0 = tl.load(aux_prev_ptr + (pid * 5 + 0) * D + d)
    a1 = tl.load(aux_prev_ptr + (pid * 5 + 1) * D + d)
    a2 = tl.load(aux_prev_ptr + (pid * 5 + 2) * D + d)
    a3 = tl.load(aux_prev_ptr + (pid * 5 + 3) * D + d)
    a4 = tl.load(aux_prev_ptr + (pid * 5 + 4) * D + d)

    if WRITE_TAPS_BF16:
        tl.store(taps6_bf16_out_ptr + (pid * 6 + 0) * D + d, a0)
        tl.store(taps6_bf16_out_ptr + (pid * 6 + 1) * D + d, a1)
        tl.store(taps6_bf16_out_ptr + (pid * 6 + 2) * D + d, a2)
        tl.store(taps6_bf16_out_ptr + (pid * 6 + 3) * D + d, a3)
        tl.store(taps6_bf16_out_ptr + (pid * 6 + 4) * D + d, a4)
        tl.store(taps6_bf16_out_ptr + (pid * 6 + 5) * D + d, hp)

    if WRITE_TAPS_FP8:
        f0, f1, f2, f3, f4, f5 = (
            a0.to(tl.float32),
            a1.to(tl.float32),
            a2.to(tl.float32),
            a3.to(tl.float32),
            a4.to(tl.float32),
            hp.to(tl.float32),
        )
        amax = tl.maximum(
            tl.maximum(
                tl.maximum(tl.max(tl.abs(f0), axis=0), tl.max(tl.abs(f1), axis=0)),
                tl.maximum(tl.max(tl.abs(f2), axis=0), tl.max(tl.abs(f3), axis=0)),
            ),
            tl.maximum(tl.max(tl.abs(f4), axis=0), tl.max(tl.abs(f5), axis=0)),
        )
        sc = tl.maximum(amax / 448.0, 1.0e-12)
        tl.store(taps6_sc_out_ptr + pid, sc)
        tl.store(taps6_fp8_out_ptr + (pid * 6 + 0) * D + d, tl.minimum(tl.maximum(f0 / sc, -448.0), 448.0).to(tl.float8e4nv))
        tl.store(taps6_fp8_out_ptr + (pid * 6 + 1) * D + d, tl.minimum(tl.maximum(f1 / sc, -448.0), 448.0).to(tl.float8e4nv))
        tl.store(taps6_fp8_out_ptr + (pid * 6 + 2) * D + d, tl.minimum(tl.maximum(f2 / sc, -448.0), 448.0).to(tl.float8e4nv))
        tl.store(taps6_fp8_out_ptr + (pid * 6 + 3) * D + d, tl.minimum(tl.maximum(f3 / sc, -448.0), 448.0).to(tl.float8e4nv))
        tl.store(taps6_fp8_out_ptr + (pid * 6 + 4) * D + d, tl.minimum(tl.maximum(f4 / sc, -448.0), 448.0).to(tl.float8e4nv))
        tl.store(taps6_fp8_out_ptr + (pid * 6 + 5) * D + d, tl.minimum(tl.maximum(f5 / sc, -448.0), 448.0).to(tl.float8e4nv))


@triton.jit
def _ctx5_unfolded_add_rmsnorm_fp8_kernel(
    ctx_base_ptr,  # [M, D] bf16 (`context_proj(taps6)`)
    aux_prev_ptr,  # [M, 5, D] bf16
    h_prev_ptr,  # [M, D] bf16
    valid_ptr,  # [M] bool
    probs_5_6_ptr,  # [N_LAYERS, 6] fp32 (`softmax(layer_fusion_weights, dim=-1)`)
    ctx_norm_w_ptr,  # [D] bf16
    out_bf16_ptr,  # [N_LAYERS, M, D] bf16 (layer-major so each layer slice is contiguous!)
    out_fp8_ptr,  # [N_LAYERS, M, D] fp8e4nv (written iff WRITE_FP8)
    out_sc_ptr,  # [N_LAYERS, M] fp32 (written iff WRITE_FP8)
    M: int,
    eps: float,
    WRITE_BF16: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
):
    """Computes unfolded `RMSNorm(ctx_base + sum_t p[l,t] * tap_t) * valid_prev` in layer-major layout."""
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)
    d = tl.arange(0, D)
    dst_row = pid_l * M + pid_m
    vp = tl.load(valid_ptr + pid_m).to(tl.int1)

    if not vp:
        if WRITE_BF16:
            tl.store(out_bf16_ptr + dst_row * D + d, tl.zeros([D], dtype=tl.bfloat16))
        if WRITE_FP8:
            tl.store(out_fp8_ptr + dst_row * D + d, tl.zeros([D], dtype=tl.float8e4nv))
            tl.store(out_sc_ptr + dst_row, 1.0e-12)
        return

    acc = tl.load(ctx_base_ptr + pid_m * D + d).to(tl.float32)
    p_base = probs_5_6_ptr + pid_l * 6
    for t in tl.static_range(5):
        pt = tl.load(p_base + t)
        at = tl.load(aux_prev_ptr + (pid_m * 5 + t) * D + d).to(tl.float32)
        acc += pt * at
    p5 = tl.load(p_base + 5)
    hp = tl.load(h_prev_ptr + pid_m * D + d).to(tl.float32)
    acc += p5 * hp

    acc_bf_f = acc.to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(acc_bf_f * acc_bf_f, axis=0) / D + eps)
    nw = tl.load(ctx_norm_w_ptr + d).to(tl.float32)
    y_bf = (acc_bf_f * inv * nw).to(tl.bfloat16)

    if WRITE_BF16:
        tl.store(out_bf16_ptr + dst_row * D + d, y_bf)
    if WRITE_FP8:
        yf = y_bf.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(yf), axis=0) / 448.0, 1.0e-12)
        tl.store(out_sc_ptr + dst_row, sc)
        yq = tl.minimum(tl.maximum(yf / sc, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + dst_row * D + d, yq)


@triton.jit
def _ctx5_batched_fp8_wgmma_kernel(
    x_fp8_ptr,  # [L, M, K] fp8e4nv contiguous
    x_sc_ptr,  # [L, M] fp32 contiguous
    w_fp8_ptr,  # [L, N, K] fp8e4nv contiguous
    w_sc_ptr,  # [L, N] fp32 contiguous
    out_ptr,  # [L, M, N] bf16 contiguous
    M: int,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 128,
):
    """Single-launch SM90 FP8 WGMMA batched 5-layer `ctx_inject` projection (`[L, M, K] @ [L, N, K]^T`)."""
    pid_mn = tl.program_id(0)
    pid_l = tl.program_id(1)
    num_n: tl.constexpr = N // BN
    pid_m = pid_mn // num_n
    pid_n = pid_mn - pid_m * num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_valid = offs_m < M
    safe_m = tl.where(m_valid, offs_m, 0).to(tl.int64)
    offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    offs_k = tl.arange(0, BK)

    x_base = x_fp8_ptr + (pid_l * M + safe_m[:, None]) * K
    w_base = w_fp8_ptr + (pid_l * N + offs_n[None, :]) * K

    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for kt in range(K // BK):
        k_off = kt * BK + offs_k
        a = tl.load(x_base + k_off[None, :])
        b = tl.load(w_base + k_off[:, None])
        acc = tl.dot(a, b, acc)

    xs = tl.load(x_sc_ptr + pid_l * M + safe_m, mask=m_valid, other=0.0)
    ws = tl.load(w_sc_ptr + pid_l * N + offs_n)
    out = (acc * ws[None, :]) * xs[:, None]
    tl.store(
        out_ptr + (pid_l * M + safe_m[:, None]) * N + offs_n[None, :],
        out.to(tl.bfloat16),
        mask=m_valid[:, None],
    )


@triton.jit
def _glm53_slot_init_assemble_kernel(
    ea_ptr,  # [M, D] bf16
    mtp_delta_ptr,  # [M, D] bf16
    tail_delta_ptr,  # [M, B_PROP - 1, D] bf16 (dummy if B_PROP == 1)
    slot_emb_ptr,  # [B_PROP - 1, D] bf16 (dummy if B_PROP == 1)
    anc_rms_ptr,  # [M] fp32
    valid_ptr,  # [M] bool
    ctx0_ptr,  # [M, D] bf16 (already masked by valid_prev)
    in_norm_w_ptr,  # [D] bf16
    h_out_ptr,  # [M, B_PROP, D] bf16
    hn0_out_ptr,  # [M, B_PROP, D] bf16
    hn0_fp8_ptr,  # [M * B_PROP, D] fp8e4nv (written iff WRITE_FP8)
    hn0_sc_ptr,  # [M * B_PROP] fp32 (written iff WRITE_FP8)
    eps: float,
    B_PROP: tl.constexpr,
    HAS_CTX0: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
):
    """Generalized `B_PROP >= 1` slot0 + slot_init assembler + `layers[0].input_layernorm`."""
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)  # 0 .. B_PROP - 1
    d = tl.arange(0, D)
    vp = tl.load(valid_ptr + pid_m).to(tl.int1)

    if pid_s == 0:
        ea = tl.load(ea_ptr + pid_m * D + d)
        if vp:
            md = tl.load(mtp_delta_ptr + pid_m * D + d)
            h_val = (ea + md).to(tl.bfloat16)
        else:
            h_val = ea
    else:
        N_SND: tl.constexpr = B_PROP - 1
        arms = tl.load(anc_rms_ptr + pid_m)
        se = tl.load(slot_emb_ptr + (pid_s - 1) * D + d).to(tl.float32)
        td = tl.load(
            tail_delta_ptr + (pid_m * N_SND + (pid_s - 1)) * D + d
        ).to(tl.float32)
        h_val = (arms * (se + td)).to(tl.bfloat16)

    if HAS_CTX0 and vp:
        c0 = tl.load(ctx0_ptr + pid_m * D + d)
        h_val = (h_val + c0).to(tl.bfloat16)

    row_out = pid_m * B_PROP + pid_s
    out_off = row_out * D + d
    tl.store(h_out_ptr + out_off, h_val)

    hf = h_val.to(tl.float32)
    nw = tl.load(in_norm_w_ptr + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(hf * hf, axis=0) / D + eps)
    y_bf = (hf * inv * nw).to(tl.bfloat16)
    tl.store(hn0_out_ptr + out_off, y_bf)

    if WRITE_FP8:
        yf = y_bf.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(yf), axis=0) / 448.0, 1.0e-12)
        tl.store(hn0_sc_ptr + row_out, sc)
        tl.store(
            hn0_fp8_ptr + out_off,
            tl.minimum(tl.maximum(yf / sc, -448.0), 448.0).to(tl.float8e4nv),
        )


@triton.jit
def _glm53_conv2_prep_quant_fp8_kernel(
    hn_ptr,  # [M, B, D] bf16 contiguous (post layernorm)
    c_ptr,  # [M, B, 4 * (D // 16)] bf16 contiguous (`kernel_projection(hn)`)
    base_ptr,  # [2, 2, D] bf16 contiguous
    hn_out_ptr,  # [M, B, D] bf16 contiguous (written iff WRITE_BF16)
    hq_fp8_ptr,  # [M*B, D] fp8e4nv (written iff WRITE_FP8)
    hq_sc_ptr,  # [M*B] fp32
    B: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
    WRITE_BF16: tl.constexpr = True,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    N_GROUPS: tl.constexpr = D // 16
    C_STRIDE: tl.constexpr = 4 * N_GROUPS

    d = tl.arange(0, D)
    g = d // 16

    row_idx = pid_m * B + pid_b
    c_base = row_idx * C_STRIDE
    d0 = tl.load(c_ptr + c_base + g).to(tl.float32)
    b0 = tl.load(base_ptr + d).to(tl.float32)
    h0 = tl.load(hn_ptr + row_idx * D + d).to(tl.float32)
    acc = (b0 + d0) * h0

    if pid_b > 0:
        d1 = tl.load(c_ptr + c_base + N_GROUPS + g).to(tl.float32)
        b1 = tl.load(base_ptr + D + d).to(tl.float32)
        h1 = tl.load(hn_ptr + (row_idx - 1) * D + d).to(tl.float32)
        acc += (b1 + d1) * h1

    hc_bf = acc.to(tl.bfloat16)
    if WRITE_BF16:
        tl.store(hn_out_ptr + row_idx * D + d, hc_bf)

    if WRITE_FP8:
        hcf = hc_bf.to(tl.float32)
        sc_q = tl.maximum(tl.max(tl.abs(hcf), axis=0) / 448.0, 1.0e-12)
        tl.store(hq_sc_ptr + row_idx, sc_q)
        tl.store(
            hq_fp8_ptr + row_idx * D + d,
            tl.minimum(tl.maximum(hcf / sc_q, -448.0), 448.0).to(tl.float8e4nv),
        )


@triton.jit
def _glm53_conv2_finish_add_rmsnorm_kernel(
    sub_ptr,
    sub2_ptr,
    sink_dot_ptr,
    c_ptr,
    base_ptr,
    res_ptr,
    extra_ptr,
    norm_w_ptr,
    h_out_ptr,
    norm_out_ptr,
    norm_fp8_ptr,
    norm_sc_ptr,
    norm2_w_ptr,
    norm2_bf16_ptr,
    norm2_fp8_ptr,
    norm2_sc_ptr,
    stride_sub_m: int,
    stride_sub2_m: int,
    sub2_col_off: int,
    stride_sdot: int,
    sink_dot_col: int,
    sink_bias: float,
    eps: float,
    B: tl.constexpr,
    USE_CONV: tl.constexpr = True,
    HAS_SUB2: tl.constexpr = False,
    HAS_SCALAR_SINK: tl.constexpr = False,
    SINK_DOT_INV_SCALE: tl.constexpr = 1.0,
    HAS_EXTRA: tl.constexpr = False,
    DO_NORM: tl.constexpr = True,
    WRITE_NORM_BF16: tl.constexpr = True,
    WRITE_NORM_FP8: tl.constexpr = False,
    HAS_NORM2: tl.constexpr = False,
    B_NORM2: tl.constexpr = 7,
    NORM2_ON_PRIMARY_OUT: tl.constexpr = False,
    WRITE_NORM2_BF16: tl.constexpr = True,
    WRITE_NORM2_FP8: tl.constexpr = False,
    WRITE_NORM2_AMAX: tl.constexpr = False,
    D: tl.constexpr = 4096,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    N_GROUPS: tl.constexpr = D // 16
    C_STRIDE: tl.constexpr = 4 * N_GROUPS
    FIN_OFF: tl.constexpr = 2 * N_GROUPS

    d = tl.arange(0, D)
    g = d // 16

    row_idx = pid_m * B + pid_b
    s0 = tl.load(sub_ptr + row_idx * stride_sub_m + d).to(tl.bfloat16)
    if HAS_SUB2:
        k0 = tl.load(sub2_ptr + row_idx * stride_sub2_m + sub2_col_off + d).to(
            tl.float32
        )
        if HAS_SCALAR_SINK:
            sd0 = (
                tl.load(sink_dot_ptr + row_idx * stride_sdot + sink_dot_col).to(
                    tl.float32
                )
                * SINK_DOT_INV_SCALE
            )
            mod0 = 0.5 + tl.sigmoid(2.0 * (sd0 + sink_bias))
            k0 = k0 * mod0
        s0 = (s0 + k0.to(tl.bfloat16)).to(tl.bfloat16)

    if USE_CONV:
        c_base = row_idx * C_STRIDE + FIN_OFF
        d0 = tl.load(c_ptr + c_base + g).to(tl.float32)
        b0 = tl.load(base_ptr + 2 * D + d).to(tl.float32)
        acc = (b0 + d0) * s0.to(tl.float32)

        if pid_b > 0:
            d1 = tl.load(c_ptr + c_base + N_GROUPS + g).to(tl.float32)
            b1 = tl.load(base_ptr + 3 * D + d).to(tl.float32)
            s1 = tl.load(sub_ptr + (row_idx - 1) * stride_sub_m + d).to(tl.bfloat16)
            if HAS_SUB2:
                k1 = tl.load(
                    sub2_ptr + (row_idx - 1) * stride_sub2_m + sub2_col_off + d
                ).to(tl.float32)
                if HAS_SCALAR_SINK:
                    sd1 = (
                        tl.load(
                            sink_dot_ptr + (row_idx - 1) * stride_sdot + sink_dot_col
                        ).to(tl.float32)
                        * SINK_DOT_INV_SCALE
                    )
                    mod1 = 0.5 + tl.sigmoid(2.0 * (sd1 + sink_bias))
                    k1 = k1 * mod1
                s1 = (s1 + k1.to(tl.bfloat16)).to(tl.bfloat16)
            acc += (b1 + d1) * s1.to(tl.float32)
        sub_fin = acc.to(tl.bfloat16)
    else:
        sub_fin = s0

    r = tl.load(res_ptr + row_idx * D + d)
    h_sum = (r + sub_fin).to(tl.bfloat16)
    if HAS_EXTRA:
        ex = tl.load(extra_ptr + pid_m * D + d)
        h_sum = (h_sum + ex).to(tl.bfloat16)
    tl.store(h_out_ptr + row_idx * D + d, h_sum)

    if DO_NORM:
        hf = h_sum.to(tl.float32)
        inv = tl.rsqrt(tl.sum(hf * hf, axis=0) / D + eps)
        nw = tl.load(norm_w_ptr + d).to(tl.float32)
        y1_bf = (hf * inv * nw).to(tl.bfloat16)
        if WRITE_NORM_BF16:
            tl.store(norm_out_ptr + row_idx * D + d, y1_bf)
        if WRITE_NORM_FP8:
            y1_f = y1_bf.to(tl.float32)
            sc1 = tl.maximum(tl.max(tl.abs(y1_f), axis=0) / 448.0, 1.0e-12)
            tl.store(norm_sc_ptr + row_idx, sc1)
            tl.store(
                norm_fp8_ptr + row_idx * D + d,
                tl.minimum(tl.maximum(y1_f / sc1, -448.0), 448.0).to(tl.float8e4nv),
            )

        if HAS_NORM2 and (B_NORM2 > 0):
            if pid_b < B_NORM2:
                dst2 = pid_m * B_NORM2 + pid_b
                nw2 = tl.load(norm2_w_ptr + d).to(tl.float32)
                if NORM2_ON_PRIMARY_OUT:
                    src2_f = y1_bf.to(tl.float32)
                    inv2 = tl.rsqrt(tl.sum(src2_f * src2_f, axis=0) / D + eps)
                    y2_bf = (src2_f * inv2 * nw2).to(tl.bfloat16)
                else:
                    y2_bf = (hf * inv * nw2).to(tl.bfloat16)
                if WRITE_NORM2_BF16:
                    tl.store(norm2_bf16_ptr + dst2 * D + d, y2_bf)
                if WRITE_NORM2_FP8 or WRITE_NORM2_AMAX:
                    y2_f = y2_bf.to(tl.float32)
                    amax2 = tl.max(tl.abs(y2_f), axis=0)
                    if WRITE_NORM2_AMAX and not WRITE_NORM2_FP8:
                        tl.store(norm2_sc_ptr + dst2, amax2)
                    if WRITE_NORM2_FP8:
                        sc2 = tl.maximum(amax2 / 448.0, 1.0e-12)
                        tl.store(norm2_sc_ptr + dst2, sc2)
                        tl.store(
                            norm2_fp8_ptr + dst2 * D + d,
                            tl.minimum(tl.maximum(y2_f / sc2, -448.0), 448.0).to(
                                tl.float8e4nv
                            ),
                        )


# ============================================================================
# 2. Fused Dual QA/KVA Norm, FP8 WGMMA `w_kc`/`w_vc` & Generalized DSA-MLA
# ============================================================================


@triton.jit
def _dsa_dual_qakva_rmsnorm_fp8_kernel(
    qkva_ptr,  # [N_rows, D_Q + D_KV] bf16 contiguous
    qa_w_ptr,  # [D_Q] bf16
    kva_w_ptr,  # [D_KV] bf16
    qlora_bf16_out_ptr,  # [N_rows, D_Q] bf16 (written iff WRITE_Q_BF16)
    qlora_fp8_out_ptr,  # [N_rows, D_Q] fp8e4nv (written iff WRITE_Q_FP8)
    qlora_sc_out_ptr,  # [N_rows] fp32 (written iff WRITE_Q_FP8)
    cin_bf16_out_ptr,  # [N_rows, D_KV] bf16
    eps: float,
    D_Q: tl.constexpr,  # 1536
    BLOCK_Q: tl.constexpr,  # 2048
    D_KV: tl.constexpr,  # 512
    BLOCK_KV: tl.constexpr,  # 512
    WRITE_Q_BF16: tl.constexpr,
    WRITE_Q_FP8: tl.constexpr,
):
    """Fuses `q_a_layernorm` (+ FP8 quant) and `kv_a_layernorm` on `qkva` into a single launch."""
    pid = tl.program_id(0)
    STRIDE: tl.constexpr = D_Q + D_KV
    row_base = qkva_ptr + pid * STRIDE

    # 1. q_a_layernorm (`D_Q = 1536`, safe power-of-2 `BLOCK_Q = 2048`)
    dq = tl.arange(0, BLOCK_Q)
    mq = dq < D_Q
    qf = tl.load(row_base + dq, mask=mq, other=0.0).to(tl.float32)
    qw = tl.load(qa_w_ptr + dq, mask=mq, other=0.0).to(tl.float32)
    inv_q = tl.rsqrt(tl.sum(qf * qf, axis=0) / D_Q + eps)
    yq_bf = tl.where(mq, (qf * inv_q * qw).to(tl.bfloat16), 0.0)
    if WRITE_Q_BF16:
        tl.store(qlora_bf16_out_ptr + pid * D_Q + dq, yq_bf, mask=mq)
    if WRITE_Q_FP8:
        yqf = yq_bf.to(tl.float32)
        sc_q = tl.maximum(tl.max(tl.abs(yqf), axis=0) / 448.0, 1.0e-12)
        tl.store(qlora_sc_out_ptr + pid, sc_q)
        tl.store(
            qlora_fp8_out_ptr + pid * D_Q + dq,
            tl.minimum(tl.maximum(yqf / sc_q, -448.0), 448.0).to(tl.float8e4nv),
            mask=mq,
        )

    # 2. kv_a_layernorm (`D_KV = 512`)
    dkv = tl.arange(0, BLOCK_KV)
    mkv = dkv < D_KV
    kvf = tl.load(row_base + D_Q + dkv, mask=mkv, other=0.0).to(tl.float32)
    kvw = tl.load(kva_w_ptr + dkv, mask=mkv, other=0.0).to(tl.float32)
    inv_kv = tl.rsqrt(tl.sum(kvf * kvf, axis=0) / D_KV + eps)
    ykv_bf = (kvf * inv_kv * kvw).to(tl.bfloat16)
    tl.store(cin_bf16_out_ptr + pid * D_KV + dkv, ykv_bf, mask=mkv)


@triton.jit
def _dsa_wkc_fp8_to_qgrp_kernel(
    q_nope_ptr,  # [N_rows, LOC_H * 256] bf16 contiguous
    wkc_fp8_ptr,  # [LOC_H, 512, 256] fp8e4nv contiguous
    wkc_sc_ptr,  # [LOC_H, 512] fp32 contiguous
    q_grp_out_ptr,  # [M, N_H_GROUPS, B_PROP * G_TILE, 512] bf16 contiguous
    N_rows: int,
    LOC_H: tl.constexpr,
    B_PROP: tl.constexpr,
    N_H_GROUPS: tl.constexpr,
    G_TILE: tl.constexpr,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 64,
):
    pid_mn = tl.program_id(0)
    pid_h = tl.program_id(1)
    num_n: tl.constexpr = 512 // BN
    pid_m = pid_mn // num_n
    pid_n = pid_mn - pid_m * num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_valid = offs_m < N_rows
    safe_m = tl.where(m_valid, offs_m, 0).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    d128 = tl.arange(0, 128)

    q_base = q_nope_ptr + safe_m[:, None] * (LOC_H * 256) + pid_h * 256
    q0 = tl.load(q_base + d128[None, :], mask=m_valid[:, None], other=0.0).to(tl.float32)
    q1 = tl.load(q_base + (128 + d128)[None, :], mask=m_valid[:, None], other=0.0).to(
        tl.float32
    )
    amax = tl.maximum(tl.max(tl.abs(q0), axis=1), tl.max(tl.abs(q1), axis=1))
    q_sc = tl.maximum(amax / 448.0, 1.0e-12)
    q0_fp8 = tl.minimum(tl.maximum(q0 / q_sc[:, None], -448.0), 448.0).to(tl.float8e4nv)
    q1_fp8 = tl.minimum(tl.maximum(q1 / q_sc[:, None], -448.0), 448.0).to(tl.float8e4nv)

    w_base = wkc_fp8_ptr + (pid_h * 512 + offs_n[None, :]).to(tl.int64) * 256
    w0 = tl.load(w_base + d128[:, None])
    w1 = tl.load(w_base + (128 + d128)[:, None])
    acc = tl.dot(q0_fp8, w0)
    acc = tl.dot(q1_fp8, w1, acc)

    w_sc = tl.load(wkc_sc_ptr + pid_h * 512 + offs_n)
    out_bf = (acc * (q_sc[:, None] * w_sc[None, :])).to(tl.bfloat16)

    pid_b = offs_m // B_PROP
    pid_s = offs_m - pid_b * B_PROP
    pid_hg = pid_h // G_TILE
    gh = pid_h - pid_hg * G_TILE
    m_row = pid_s * G_TILE + gh
    M_GRP: tl.constexpr = B_PROP * G_TILE
    dst_rows = ((pid_b * N_H_GROUPS + pid_hg) * M_GRP + m_row).to(tl.int64)
    tl.store(
        q_grp_out_ptr + dst_rows[:, None] * 512 + offs_n[None, :],
        out_bf,
        mask=m_valid[:, None],
    )


@triton.jit
def _dsa_pack_qlat_groups_kernel(
    q_hfirst_ptr,
    q_grp_out_ptr,
    M_BS: int,
    B: tl.constexpr,
    N_H_GROUPS: tl.constexpr,
    G_TILE: tl.constexpr,
):
    pid_row = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = pid_row // B
    pid_s = pid_row - pid_b * B
    pid_hg = pid_h // G_TILE
    gh = pid_h - pid_hg * G_TILE
    m_row = pid_s * G_TILE + gh

    d = tl.arange(0, 512)
    q = tl.load(q_hfirst_ptr + (pid_h * (M_BS * B) + pid_row) * 512 + d)
    M_GRP: tl.constexpr = B * G_TILE
    dst = ((pid_b * N_H_GROUPS + pid_hg) * M_GRP + m_row) * 512 + d
    tl.store(q_grp_out_ptr + dst, q)


@triton.jit
def _decode_e2m1_pair_fp32(byte_u8):
    lo = byte_u8 & 0x0F
    hi = (byte_u8 >> 4) & 0x0F

    lo_m = lo & 0x07
    lo_s = (lo & 0x08) != 0
    lo_v = tl.where(
        lo_m <= 4,
        lo_m.to(tl.float32) * 0.5,
        tl.where(lo_m == 5, 3.0, tl.where(lo_m == 6, 4.0, 6.0)),
    )
    lo_v = tl.where(lo_s, -lo_v, lo_v)

    hi_m = hi & 0x07
    hi_s = (hi & 0x08) != 0
    hi_v = tl.where(
        hi_m <= 4,
        hi_m.to(tl.float32) * 0.5,
        tl.where(hi_m == 5, 3.0, tl.where(hi_m == 6, 4.0, 6.0)),
    )
    hi_v = tl.where(hi_s, -hi_v, hi_v)
    return lo_v, hi_v


@triton.jit
def _load_mla_ckv_tile_128_bf16(
    kv_ptr,
    kv_scale_ptr,
    row_offs,
    scale_row_offs,
    n_valid,
    k_global_scale: float,
    TILE_IDX: tl.constexpr,
    KV_MODE: tl.constexpr,
):
    d128 = tl.arange(0, 128)
    col_off: tl.constexpr = TILE_IDX * 128
    if KV_MODE == 0:
        raw = tl.load(
            kv_ptr + row_offs[:, None] + (col_off + d128)[None, :],
            mask=n_valid[:, None],
            other=0.0,
        )
        if k_global_scale != 1.0:
            return (raw.to(tl.float32) * k_global_scale).to(tl.bfloat16)
        return raw.to(tl.bfloat16)
    elif KV_MODE == 1:
        q_fp8 = tl.load(
            kv_ptr + row_offs[:, None] + (col_off + d128)[None, :],
            mask=n_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        sc = tl.load(
            kv_scale_ptr + scale_row_offs + TILE_IDX,
            mask=n_valid,
            other=1.0,
        ).to(tl.float32)
        return (q_fp8 * sc[:, None]).to(tl.bfloat16)
    else:
        b64 = tl.arange(0, 64)
        byte_off: tl.constexpr = TILE_IDX * 64
        sc_off: tl.constexpr = TILE_IDX * 8
        packed = tl.load(
            kv_ptr + row_offs[:, None] + (byte_off + b64)[None, :],
            mask=n_valid[:, None],
            other=0,
        ).to(tl.uint8)
        lo_v, hi_v = _decode_e2m1_pair_fp32(packed)
        pair_128 = tl.reshape(tl.join(lo_v, hi_v), [64, 128])

        sc_idx = b64 // 8
        if KV_MODE == 2:
            raw_sc_u8 = tl.load(
                kv_scale_ptr + scale_row_offs[:, None] + (sc_off + sc_idx)[None, :],
                mask=n_valid[:, None],
                other=127,
            ).to(tl.int32)
            sc_f32 = ((raw_sc_u8 & 0xFF) << 23).to(tl.float32, bitcast=True)
        else:
            raw_sc_u8 = tl.load(
                kv_scale_ptr + scale_row_offs[:, None] + (sc_off + sc_idx)[None, :],
                mask=n_valid[:, None],
                other=0,
            ).to(tl.uint8)
            sc_f32 = (
                raw_sc_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                * k_global_scale
            )
        sc_128 = tl.reshape(tl.join(sc_f32, sc_f32), [64, 128])
        return (pair_128 * sc_128).to(tl.bfloat16)


@triton.jit
def _dsa_mla_splitk_indirect_flash_kernel(
    q_grp_ptr,
    kv_pool_ptr,
    kv_scale_ptr,
    sel_slots_ptr,
    sel_cnt_ptr,
    o_part_ptr,
    lse_part_ptr,
    stride_kv_page: int,
    stride_kv_slot: int,
    stride_sc_page: int,
    stride_sc_slot: int,
    k_global_scale: float,
    K_SEL: int,
    N_H_GROUPS: tl.constexpr,
    M_GRP: tl.constexpr,
    SPLIT_K: tl.constexpr,
    PAGE_SIZE: tl.constexpr = 1,
    IS_PAGED_4D: tl.constexpr = False,
    KV_MODE: tl.constexpr = 0,
    BLOCK_M: tl.constexpr = 64,
):
    pid_bg = tl.program_id(0)
    pid_sk = tl.program_id(1)
    pid_b = pid_bg // N_H_GROUPS

    cnt = tl.load(sel_cnt_ptr + pid_b)
    cnt = tl.minimum(tl.maximum(cnt, 0), K_SEL)
    chunk = ((cnt + SPLIT_K - 1) // SPLIT_K + 63) & (~63)
    start_k = pid_sk * chunk
    end_k = tl.minimum(cnt, start_k + chunk)

    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_GRP
    d128 = tl.arange(0, 128)
    out_row_base = pid_bg * SPLIT_K + pid_sk

    if start_k >= end_k:
        tl.store(
            lse_part_ptr + out_row_base * M_GRP + m_offs,
            -1.0e30,
            mask=m_mask,
        )
        return

    q_base = q_grp_ptr + pid_bg * (M_GRP * 512)
    q0 = tl.load(
        q_base + m_offs[:, None] * 512 + (0 + d128)[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q1 = tl.load(
        q_base + m_offs[:, None] * 512 + (128 + d128)[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q2 = tl.load(
        q_base + m_offs[:, None] * 512 + (256 + d128)[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q3 = tl.load(
        q_base + m_offs[:, None] * 512 + (384 + d128)[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)

    sel_base = sel_slots_ptr + pid_b * K_SEL
    offs_n = tl.arange(0, 64)

    for k0 in range(start_k, end_k, 64):
        idx_pos = k0 + offs_n
        in_range = idx_pos < end_k
        raw_slot = tl.load(sel_base + idx_pos, mask=in_range, other=-1)
        n_valid = in_range & (raw_slot >= 0)
        safe_slot = tl.maximum(raw_slot, 0).to(tl.int64)

        if IS_PAGED_4D:
            pg = safe_slot // PAGE_SIZE
            po = safe_slot - pg * PAGE_SIZE
            row_offs = pg * stride_kv_page + po * stride_kv_slot
            sc_offs = pg * stride_sc_page + po * stride_sc_slot
        else:
            row_offs = safe_slot * stride_kv_slot
            sc_offs = safe_slot * stride_sc_slot

        c0 = _load_mla_ckv_tile_128_bf16(
            kv_pool_ptr, kv_scale_ptr, row_offs, sc_offs, n_valid, k_global_scale, 0, KV_MODE
        )
        c1 = _load_mla_ckv_tile_128_bf16(
            kv_pool_ptr, kv_scale_ptr, row_offs, sc_offs, n_valid, k_global_scale, 1, KV_MODE
        )
        c2 = _load_mla_ckv_tile_128_bf16(
            kv_pool_ptr, kv_scale_ptr, row_offs, sc_offs, n_valid, k_global_scale, 2, KV_MODE
        )
        c3 = _load_mla_ckv_tile_128_bf16(
            kv_pool_ptr, kv_scale_ptr, row_offs, sc_offs, n_valid, k_global_scale, 3, KV_MODE
        )

        qk = (
            tl.dot(q0, tl.trans(c0))
            + tl.dot(q1, tl.trans(c1))
            + tl.dot(q2, tl.trans(c2))
            + tl.dot(q3, tl.trans(c3))
        ) * 0.0625
        qk = tl.where(n_valid[None, :], qk, -1.0e30)

        tile_max = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, tile_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(n_valid[None, :], tl.exp(qk - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf = p.to(tl.bfloat16)

        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, c0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, c1)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_bf, c2)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_bf, c3)
        m_i = m_new

    has_any = l_i > 0.0
    inv_l = tl.where(has_any, 1.0 / l_i, 0.0)
    lse_out = tl.where(has_any, m_i + tl.log(tl.where(has_any, l_i, 1.0)), -1.0e30)

    tl.store(lse_part_ptr + out_row_base * M_GRP + m_offs, lse_out, mask=m_mask)
    o_base = o_part_ptr + out_row_base * (M_GRP * 512)
    tl.store(o_base + m_offs[:, None] * 512 + (0 + d128)[None, :], acc0 * inv_l[:, None], mask=m_mask[:, None])
    tl.store(o_base + m_offs[:, None] * 512 + (128 + d128)[None, :], acc1 * inv_l[:, None], mask=m_mask[:, None])
    tl.store(o_base + m_offs[:, None] * 512 + (256 + d128)[None, :], acc2 * inv_l[:, None], mask=m_mask[:, None])
    tl.store(o_base + m_offs[:, None] * 512 + (384 + d128)[None, :], acc3 * inv_l[:, None], mask=m_mask[:, None])


@triton.jit
def _dsa_mla_combine_sink_kernel(
    q_grp_ptr,  # [M, N_H_GROUPS, M_GRP, 512] bf16
    c_in_ptr,  # [M, B_PROP, 512] bf16
    o_part_ptr,  # [M * N_H_GROUPS * SPLIT_K, M_GRP, 512] fp32
    lse_part_ptr,  # [M * N_H_GROUPS * SPLIT_K, M_GRP] fp32
    sink_logits_ptr,  # [N_QH] fp32
    o_lat_bf16_out_ptr,  # [N_QH, M * B_PROP, 512] bf16 (written iff not WRITE_FP8)
    o_lat_fp8_out_ptr,  # [M * B_PROP, N_QH, 512] fp8e4nv (written iff WRITE_FP8)
    o_lat_sc_out_ptr,  # [M * B_PROP, N_QH] fp32 (written iff WRITE_FP8)
    sink_mass_out_ptr,  # [M * B_PROP, N_QH] fp32
    M_BS: int,
    B_PROP: tl.constexpr,
    N_QH: tl.constexpr,
    N_H_GROUPS: tl.constexpr,
    G_TILE: tl.constexpr,
    M_GRP: tl.constexpr,
    SPLIT_K: tl.constexpr,
    WRITE_FP8: tl.constexpr = False,
):
    row_g = tl.program_id(0)  # 0 .. M * B_PROP - 1
    pid_h = tl.program_id(1)  # 0 .. N_QH - 1
    pid_b = row_g // B_PROP
    s = row_g - pid_b * B_PROP
    pid_hg = pid_h // G_TILE
    gh = pid_h - pid_hg * G_TILE
    m_row = s * G_TILE + gh

    d = tl.arange(0, 512)
    s_sink = tl.load(sink_logits_ptr + pid_h).to(tl.float32)

    pid_bg = pid_b * N_H_GROUPS + pid_hg
    lse_base = lse_part_ptr + pid_bg * (SPLIT_K * M_GRP)
    op_base = o_part_ptr + pid_bg * (SPLIT_K * M_GRP * 512)

    m_pre = -1.0e30
    l_pre = 0.0
    o_pre = tl.zeros([512], dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        lse_k = tl.load(lse_base + sk * M_GRP + m_row)
        if lse_k > -1.0e20:
            ok = tl.load(op_base + (sk * M_GRP + m_row) * 512 + d)
            m_new = tl.maximum(m_pre, lse_k)
            a0 = tl.exp(m_pre - m_new)
            a1 = tl.exp(lse_k - m_new)
            o_pre = o_pre * a0 + ok * a1
            l_pre = l_pre * a0 + a1
            m_pre = m_new
    if l_pre > 0.0:
        o_pre = o_pre / l_pre
        lse_pre = m_pre + tl.log(l_pre)
    else:
        lse_pre = -1.0e30

    q_base = q_grp_ptr + pid_bg * (M_GRP * 512)
    qs = tl.load(q_base + m_row * 512 + d).to(tl.float32)
    cin_base = c_in_ptr + pid_b * (B_PROP * 512)

    m_blk = -1.0e30
    l_blk = 0.0
    o_blk = tl.zeros([512], dtype=tl.float32)
    for j in range(0, s + 1):
        cj = tl.load(cin_base + j * 512 + d).to(tl.float32)
        sc = tl.sum(qs * cj, axis=0) * 0.0625
        m_new = tl.maximum(m_blk, sc)
        a0 = tl.exp(m_blk - m_new)
        pj = tl.exp(sc - m_new)
        o_blk = o_blk * a0 + pj * cj
        l_blk = l_blk * a0 + pj
        m_blk = m_new
    o_blk = o_blk / l_blk
    lse_blk = m_blk + tl.log(l_blk)

    m_kv = tl.maximum(lse_pre, lse_blk)
    if lse_pre > -1.0e20:
        lse_kv = m_kv + tl.log(tl.exp(lse_pre - m_kv) + tl.exp(lse_blk - m_kv))
    else:
        lse_kv = lse_blk

    m_all = tl.maximum(lse_kv, s_sink)
    lse_all = m_all + tl.log(tl.exp(lse_kv - m_all) + tl.exp(s_sink - m_all))

    w_pre = tl.where(lse_pre > -1.0e20, tl.exp(lse_pre - lse_all), 0.0)
    w_blk = tl.exp(lse_blk - lse_all)
    sink_mass = tl.exp(s_sink - lse_all)

    o_lat_bf = (w_pre * o_pre + w_blk * o_blk).to(tl.bfloat16)
    if WRITE_FP8:
        of = o_lat_bf.to(tl.float32)
        osc = tl.maximum(tl.max(tl.abs(of), axis=0) / 448.0, 1.0e-12)
        dst_idx = row_g * N_QH + pid_h
        tl.store(o_lat_sc_out_ptr + dst_idx, osc)
        tl.store(
            o_lat_fp8_out_ptr + dst_idx * 512 + d,
            tl.minimum(tl.maximum(of / osc, -448.0), 448.0).to(tl.float8e4nv),
        )
    else:
        tl.store(
            o_lat_bf16_out_ptr + (pid_h * (M_BS * B_PROP) + row_g) * 512 + d,
            o_lat_bf,
        )
    tl.store(sink_mass_out_ptr + row_g * N_QH + pid_h, sink_mass)


_dsa_mla_combine_blk7_sink_kernel = _dsa_mla_combine_sink_kernel


@triton.jit
def _dsa_wvc_fp8_to_oheads_kernel(
    o_lat_fp8_ptr,  # [N_rows, LOC_H, 512] fp8e4nv contiguous
    o_lat_sc_ptr,  # [N_rows, LOC_H] fp32 contiguous
    wvc_fp8_ptr,  # [LOC_H, 256, 512] fp8e4nv contiguous
    wvc_sc_ptr,  # [LOC_H, 256] fp32 contiguous
    o_heads_out_ptr,  # [N_rows, LOC_H * 256] bf16 contiguous
    N_rows: int,
    LOC_H: tl.constexpr,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 64,
):
    """Fused SM90 FP8 WGMMA `o_lat @ w_vc^T` writing directly into `[N_rows, LOC_H * 256]`."""
    pid_mn = tl.program_id(0)
    pid_h = tl.program_id(1)
    num_n: tl.constexpr = 256 // BN
    pid_m = pid_mn // num_n
    pid_n = pid_mn - pid_m * num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_valid = offs_m < N_rows
    safe_m = tl.where(m_valid, offs_m, 0).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    d128 = tl.arange(0, 128)

    o_base = o_lat_fp8_ptr + (safe_m[:, None] * LOC_H + pid_h) * 512
    w_base = wvc_fp8_ptr + (pid_h * 256 + offs_n[None, :]).to(tl.int64) * 512

    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k_tile in tl.static_range(4):
        k_off = k_tile * 128
        a_tile = tl.load(o_base + (k_off + d128)[None, :])
        b_tile = tl.load(w_base + (k_off + d128)[:, None])
        acc = tl.dot(a_tile, b_tile, acc)

    o_sc = tl.load(o_lat_sc_ptr + safe_m * LOC_H + pid_h, mask=m_valid, other=0.0)
    w_sc = tl.load(wvc_sc_ptr + pid_h * 256 + offs_n)
    out_bf = (acc * (o_sc[:, None] * w_sc[None, :])).to(tl.bfloat16)

    tl.store(
        o_heads_out_ptr + safe_m[:, None] * (LOC_H * 256) + pid_h * 256 + offs_n[None, :],
        out_bf,
        mask=m_valid[:, None],
    )


def choose_dsa_g_tile(local_dsa_heads: int, b_prop: int) -> int:
    """Pick largest power-of-2 divisor `g_tile <= 8` keeping `b_prop * g_tile <= 64` when possible."""
    for g in (8, 4, 2, 1):
        if local_dsa_heads % g == 0 and (b_prop * g <= 64 or g == 1):
            return g
    return 1


def choose_dsa_split_k(
    batch_size: int, num_sms: Optional[int] = None, num_head_groups: int = 1
) -> int:
    sms = int(num_sms) if (num_sms is not None and num_sms > 0) else max(
        32, get_draft_hw_profile().num_sms
    )
    base_groups = max(1, int(batch_size) * max(1, int(num_head_groups)))
    target_ctas = max(32, sms)
    for sk in (32, 16, 8, 4, 2):
        if base_groups * sk <= target_ctas:
            return sk
    return 1


def max_dsa_split_rows(
    max_bs: int, num_sms: Optional[int] = None, num_head_groups: int = 1
) -> int:
    sms = int(num_sms) if (num_sms is not None and num_sms > 0) else max(
        32, get_draft_hw_profile().num_sms
    )
    return max(max(32, sms), max(1, int(max_bs)) * max(1, int(num_head_groups)))


# ============================================================================
# 3. Generalized `B_PROP >= 1` Channel-Wise CLSM-KDA & Compact BF16 TP Comm
# ============================================================================


@triton.jit
def _kda_conv4_silu_l2norm_prep_kernel(
    qkvb_draft_ptr,  # [M * B_PROP, stride_qkvb] bf16
    f_raw_ptr,  # [M * B_PROP, N_H * 128] bf16 (used iff IS_WY)
    qkv_bnd_ptr,  # [M, 3, stride_bnd] bf16
    bnd_valid_ptr,  # [M, 3] bool
    conv_w_ptr,  # [D_LOC or 3 * D_LOC, 4] fp32
    dt_bias_ptr,  # [N_H * 128] fp32 (used iff IS_WY)
    a_log_ptr,  # [N_H] fp32 (used iff IS_WY)
    qk_dec_out_ptr,  # [M, N_H, 2 * BLOCK_B, 128] fp32
    q_scaled_out_ptr,  # [M, N_H, B_PROP, 128] fp32
    k_norm_out_ptr,  # [M, N_H, B_PROP, 128] fp32
    v_post_out_ptr,  # [M, N_H, B_PROP, 128] fp32
    cum_g_out_ptr,  # [M, N_H, B_PROP, 128] fp32
    beta_out_ptr,  # [M, N_H, B_PROP] fp32
    stride_qkvb: int,
    stride_bnd: int,
    lower_bound: float,
    USE_CONV_SILU: tl.constexpr,
    IS_WY: tl.constexpr,
    N_H: tl.constexpr = 8,
    B_PROP: tl.constexpr = 7,
    BLOCK_B: tl.constexpr = 8,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    d = tl.arange(0, 128)
    D_LOC: tl.constexpr = N_H * 128
    scale: tl.constexpr = 0.08838834764831845

    q_col = pid_h * 128 + d
    if USE_CONV_SILU:
        bv0 = tl.load(bnd_valid_ptr + pid_m * 3 + 0).to(tl.int1)
        bv1 = tl.load(bnd_valid_ptr + pid_m * 3 + 1).to(tl.int1)
        bv2 = tl.load(bnd_valid_ptr + pid_m * 3 + 2).to(tl.int1)

        cw_q0 = tl.load(conv_w_ptr + q_col * 4 + 0).to(tl.float32)
        cw_q1 = tl.load(conv_w_ptr + q_col * 4 + 1).to(tl.float32)
        cw_q2 = tl.load(conv_w_ptr + q_col * 4 + 2).to(tl.float32)
        cw_q3 = tl.load(conv_w_ptr + q_col * 4 + 3).to(tl.float32)

        qb_base = qkv_bnd_ptr + pid_m * 3 * stride_bnd
        qm3 = tl.where(bv0, tl.load(qb_base + 0 * stride_bnd + q_col).to(tl.float32), 0.0)
        qm2 = tl.where(bv1, tl.load(qb_base + 1 * stride_bnd + q_col).to(tl.float32), 0.0)
        qm1 = tl.where(bv2, tl.load(qb_base + 2 * stride_bnd + q_col).to(tl.float32), 0.0)

    if IS_WY:
        k_col = D_LOC + q_col
        v_col = 2 * D_LOC + q_col
        if USE_CONV_SILU:
            cw_k0 = tl.load(conv_w_ptr + k_col * 4 + 0).to(tl.float32)
            cw_k1 = tl.load(conv_w_ptr + k_col * 4 + 1).to(tl.float32)
            cw_k2 = tl.load(conv_w_ptr + k_col * 4 + 2).to(tl.float32)
            cw_k3 = tl.load(conv_w_ptr + k_col * 4 + 3).to(tl.float32)
            cw_v0 = tl.load(conv_w_ptr + v_col * 4 + 0).to(tl.float32)
            cw_v1 = tl.load(conv_w_ptr + v_col * 4 + 1).to(tl.float32)
            cw_v2 = tl.load(conv_w_ptr + v_col * 4 + 2).to(tl.float32)
            cw_v3 = tl.load(conv_w_ptr + v_col * 4 + 3).to(tl.float32)

            km3 = tl.where(bv0, tl.load(qb_base + 0 * stride_bnd + k_col).to(tl.float32), 0.0)
            km2 = tl.where(bv1, tl.load(qb_base + 1 * stride_bnd + k_col).to(tl.float32), 0.0)
            km1 = tl.where(bv2, tl.load(qb_base + 2 * stride_bnd + k_col).to(tl.float32), 0.0)
            vm3 = tl.where(bv0, tl.load(qb_base + 0 * stride_bnd + v_col).to(tl.float32), 0.0)
            vm2 = tl.where(bv1, tl.load(qb_base + 1 * stride_bnd + v_col).to(tl.float32), 0.0)
            vm1 = tl.where(bv2, tl.load(qb_base + 2 * stride_bnd + v_col).to(tl.float32), 0.0)
        exp_a = tl.exp(tl.load(a_log_ptr + pid_h).to(tl.float32))
        dtb = tl.load(dt_bias_ptr + q_col).to(tl.float32)
        cg_acc = tl.zeros([128], dtype=tl.float32)

    qkd_base = qk_dec_out_ptr + (pid_m * N_H + pid_h) * (2 * BLOCK_B * 128)
    for pad_s in tl.static_range(B_PROP, BLOCK_B):
        tl.store(qkd_base + pad_s * 128 + d, 0.0)
        tl.store(qkd_base + (BLOCK_B + pad_s) * 128 + d, 0.0)

    b_off: tl.constexpr = 3 * D_LOC
    for s in tl.static_range(B_PROP):
        row_s = pid_m * B_PROP + s
        in_base = qkvb_draft_ptr + row_s * stride_qkvb
        q_cur = tl.load(in_base + q_col).to(tl.float32)
        if USE_CONV_SILU:
            qc = cw_q3 * q_cur + cw_q2 * qm1 + cw_q1 * qm2 + cw_q0 * qm3
            q_post = qc * tl.sigmoid(qc)
            qm3 = qm2
            qm2 = qm1
            qm1 = q_cur
        else:
            q_post = q_cur
        q_sc = (q_post * tl.rsqrt(tl.sum(q_post * q_post, axis=0) + 1.0e-6)) * scale
        dst_b = ((pid_m * N_H + pid_h) * B_PROP + s) * 128 + d
        tl.store(q_scaled_out_ptr + dst_b, q_sc)

        if not IS_WY:
            tl.store(qkd_base + s * 128 + d, q_sc)
            tl.store(qkd_base + (BLOCK_B + s) * 128 + d, 0.0)
        else:
            k_cur = tl.load(in_base + k_col).to(tl.float32)
            v_cur = tl.load(in_base + v_col).to(tl.float32)
            if USE_CONV_SILU:
                kc = cw_k3 * k_cur + cw_k2 * km1 + cw_k1 * km2 + cw_k0 * km3
                k_post = kc * tl.sigmoid(kc)
                vc = cw_v3 * v_cur + cw_v2 * vm1 + cw_v1 * vm2 + cw_v0 * vm3
                v_post = vc * tl.sigmoid(vc)
                km3 = km2
                km2 = km1
                km1 = k_cur
                vm3 = vm2
                vm2 = vm1
                vm1 = v_cur
            else:
                k_post = k_cur
                v_post = v_cur

            k_l2 = k_post * tl.rsqrt(tl.sum(k_post * k_post, axis=0) + 1.0e-6)
            tl.store(k_norm_out_ptr + dst_b, k_l2)
            tl.store(v_post_out_ptr + dst_b, v_post)

            f_s = tl.load(f_raw_ptr + row_s * D_LOC + q_col).to(tl.float32)
            g_s = lower_bound * tl.sigmoid(exp_a * (f_s + dtb))
            cg_acc = cg_acc + g_s
            tl.store(cum_g_out_ptr + dst_b, cg_acc)

            exp_cg = tl.exp(cg_acc)
            tl.store(qkd_base + s * 128 + d, q_sc * exp_cg)
            tl.store(qkd_base + (BLOCK_B + s) * 128 + d, k_l2 * exp_cg)

            b_val = tl.load(in_base + b_off + pid_h).to(tl.float32)
            tl.store(
                beta_out_ptr + (pid_m * N_H + pid_h) * B_PROP + s, tl.sigmoid(b_val)
            )


@triton.jit
def _kda_state_wy_gated_norm_kernel(
    qk_dec_ptr,  # [M, N_H, 2 * BLOCK_B, 128] fp32
    q_scaled_ptr,  # [M, N_H, B_PROP, 128] fp32
    k_norm_ptr,  # [M, N_H, B_PROP, 128] fp32
    v_post_ptr,  # [M, N_H, B_PROP, 128] fp32
    cum_g_ptr,  # [M, N_H, B_PROP, 128] fp32
    beta_ptr,  # [M, N_H, B_PROP] fp32
    z_in_ptr,  # [M * B_PROP, N_H * 128] bf16
    ssm_pool_ptr,  # [num_slots, N_H, 128, 128] fp32 or bf16
    mamba_slots_ptr,  # [M] int32
    valid_prev_ptr,  # [M] bool
    norm_w_ptr,  # [128] bf16
    o_out_ptr,  # [M * B_PROP, N_H * 128] bf16
    stride_ssm_slot: int,
    stride_ssm_h: int,
    eps: float,
    IS_WY: tl.constexpr,
    K_LAST: tl.constexpr,
    DIRECT_BATCH_STATE: tl.constexpr,
    N_H: tl.constexpr = 8,
    B_PROP: tl.constexpr = 7,
    BLOCK_B: tl.constexpr = 8,
):
    """Generalized `B_PROP >= 1` KDA state reader with dynamic midpoint `B_PROP // 2` & `(I+L^8)`."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_b = tl.arange(0, BLOCK_B)
    b_mask = offs_b < B_PROP
    d = tl.arange(0, 128)

    vp = tl.load(valid_prev_ptr + pid_m).to(tl.int1)
    if DIRECT_BATCH_STATE:
        slot = pid_m.to(tl.int64)
        s_valid = vp
    else:
        raw_slot = tl.load(mamba_slots_ptr + pid_m)
        s_valid = vp & (raw_slot >= 0)
        slot = tl.maximum(raw_slot, 0).to(tl.int64)

    r_q = tl.zeros([BLOCK_B, 128], dtype=tl.float32)
    r_k = tl.zeros([BLOCK_B, 128], dtype=tl.float32)

    if s_valid:
        s_base = ssm_pool_ptr + slot * stride_ssm_slot + pid_h * stride_ssm_h
        offs_2b = tl.arange(0, 2 * BLOCK_B)
        qkd_base = qk_dec_ptr + (pid_m * N_H + pid_h) * (2 * BLOCK_B * 128)
        qk_2b = tl.load(qkd_base + offs_2b[:, None] * 128 + d[None, :]).to(tl.float32)
        if K_LAST:
            s_vk = tl.load(s_base + d[:, None] * 128 + d[None, :]).to(tl.float32)
            s_kv = tl.trans(s_vk)
        else:
            s_kv = tl.load(s_base + d[:, None] * 128 + d[None, :]).to(tl.float32)
        prod_2b = tl.dot(qk_2b, s_kv, input_precision="ieee")
        r_q, r_k = tl.split(
            tl.permute(tl.reshape(prod_2b, [2, BLOCK_B, 128]), (1, 2, 0))
        )

    if not IS_WY:
        o_b = r_q
    else:
        base_b = (pid_m * N_H + pid_h) * (B_PROP * 128)
        q_sc = tl.load(
            q_scaled_ptr + base_b + offs_b[:, None] * 128 + d[None, :],
            mask=b_mask[:, None],
            other=0.0,
        )
        k_b = tl.load(
            k_norm_ptr + base_b + offs_b[:, None] * 128 + d[None, :],
            mask=b_mask[:, None],
            other=0.0,
        )
        v_b = tl.load(
            v_post_ptr + base_b + offs_b[:, None] * 128 + d[None, :],
            mask=b_mask[:, None],
            other=0.0,
        )
        cg_b = tl.load(
            cum_g_ptr + base_b + offs_b[:, None] * 128 + d[None, :],
            mask=b_mask[:, None],
            other=0.0,
        )
        bt_b = tl.load(
            beta_ptr + (pid_m * N_H + pid_h) * B_PROP + offs_b,
            mask=b_mask,
            other=0.0,
        )

        MID: tl.constexpr = B_PROP // 2
        g_mid = tl.load(cum_g_ptr + base_b + MID * 128 + d)
        exp_pos = tl.where(b_mask[:, None], tl.exp(cg_b - g_mid[None, :]), 0.0)
        exp_neg = tl.where(b_mask[:, None], tl.exp(g_mid[None, :] - cg_b), 0.0)
        k_plus = k_b * exp_pos
        k_minus = k_b * exp_neg
        q_plus = q_sc * exp_pos

        kkT = tl.zeros([BLOCK_B, BLOCK_B], dtype=tl.float32)
        qkT = tl.zeros([BLOCK_B, BLOCK_B], dtype=tl.float32)
        for j in tl.static_range(B_PROP):
            km_j = tl.sum(k_minus * (offs_b[:, None] == j).to(tl.float32), axis=0)
            dot_kk = tl.sum(k_plus * km_j[None, :], axis=1)
            dot_qk = tl.sum(q_plus * km_j[None, :], axis=1)
            col_j = (offs_b == j).to(tl.float32)[None, :]
            kkT += dot_kk[:, None] * col_j
            qkT += dot_qk[:, None] * col_j

        strict_tril = (
            (offs_b[:, None] > offs_b[None, :])
            & (offs_b[:, None] < B_PROP)
            & (offs_b[None, :] < B_PROP)
        )
        causal_tril = (
            (offs_b[:, None] >= offs_b[None, :])
            & (offs_b[:, None] < B_PROP)
            & (offs_b[None, :] < B_PROP)
        )
        eye_b = (
            (offs_b[:, None] == offs_b[None, :]) & (offs_b[:, None] < B_PROP)
        ).to(tl.float32)

        L_mat = tl.where(strict_tril, kkT * bt_b[:, None], 0.0)
        L2 = tl.sum(L_mat[:, :, None] * L_mat[None, :, :], axis=1)
        L4 = tl.sum(L2[:, :, None] * L2[None, :, :], axis=1)
        t1 = tl.sum((eye_b - L_mat)[:, :, None] * (eye_b + L2)[None, :, :], axis=1)
        inv_ut = tl.sum(t1[:, :, None] * (eye_b + L4)[None, :, :], axis=1)
        if B_PROP > 8:
            L8 = tl.sum(L4[:, :, None] * L4[None, :, :], axis=1)
            inv_ut = tl.sum(inv_ut[:, :, None] * (eye_b + L8)[None, :, :], axis=1)

        rhs = (v_b - r_k) * bt_b[:, None]
        delta = tl.zeros([BLOCK_B, 128], dtype=tl.float32)
        for j in tl.static_range(B_PROP):
            col_w = tl.sum(inv_ut * (offs_b[None, :] == j).to(tl.float32), axis=1)
            rhs_j = tl.sum(rhs * (offs_b[:, None] == j).to(tl.float32), axis=0)
            delta += col_w[:, None] * rhs_j[None, :]

        qk_mat = tl.where(causal_tril, qkT, 0.0)
        intra = tl.zeros([BLOCK_B, 128], dtype=tl.float32)
        for j in tl.static_range(B_PROP):
            col_q = tl.sum(qk_mat * (offs_b[None, :] == j).to(tl.float32), axis=1)
            del_j = tl.sum(delta * (offs_b[:, None] == j).to(tl.float32), axis=0)
            intra += col_q[:, None] * del_j[None, :]

        o_b = r_q + intra

    nw = tl.load(norm_w_ptr + d).to(tl.float32)
    out_cols: tl.constexpr = N_H * 128
    for s in tl.static_range(B_PROP):
        o_s = tl.sum(o_b * (offs_b[:, None] == s).to(tl.float32), axis=0)
        row_s = pid_m * B_PROP + s
        z_s = tl.load(z_in_ptr + row_s * out_cols + pid_h * 128 + d).to(tl.float32)
        inv_o = tl.rsqrt(tl.sum(o_s * o_s, axis=0) / 128.0 + eps)
        o_gated = (o_s * inv_o * nw * tl.sigmoid(z_s)).to(tl.bfloat16)
        tl.store(o_out_ptr + row_s * out_cols + pid_h * 128 + d, o_gated)


_kda_state_wy7_gated_norm_kernel = _kda_state_wy_gated_norm_kernel


@triton.jit
def _pack_tp_kda_comm_kernel(
    ao_ptr,  # [N_rows, D] bf16
    ko_ptr,  # [N_rows, D] bf16
    sdot_ptr,  # [N_rows, 1] fp32
    comm_out_ptr,  # [N_rows, COMM_STRIDE] bf16 or fp32
    COMM_STRIDE: int,
    HAS_SINK: tl.constexpr,
    SINK_SCALE: tl.constexpr,
    D: tl.constexpr,
):
    """Single-launch packer of `(ao_part, ko_part, s_dot * SINK_SCALE)` for TP AllReduce."""
    row = tl.program_id(0)
    d = tl.arange(0, D)
    dst_base = comm_out_ptr + row * COMM_STRIDE
    tl.store(dst_base + d, tl.load(ao_ptr + row * D + d))
    tl.store(dst_base + D + d, tl.load(ko_ptr + row * D + d))
    if HAS_SINK:
        sv = tl.load(sdot_ptr + row) * SINK_SCALE
        tl.store(dst_base + 2 * D, sv)


# ============================================================================
# 4. Parallelized Top-16 QSP Spine, Strided TP-Sharded Top-K & WGMMA Tail
# ============================================================================


@triton.jit
def _qsp_add_quant_fp8_kernel(
    a_ptr,  # [N_snd, D] bf16
    b_ptr,  # [N_snd, D] bf16
    out_bf16_ptr,  # [N_snd, D] bf16 (written iff WRITE_BF16)
    out_fp8_ptr,  # [N_snd, D] fp8e4nv (written iff WRITE_FP8)
    out_sc_ptr,  # [N_snd] fp32 (written iff WRITE_FP8)
    WRITE_BF16: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    y_bf = (tl.load(a_ptr + pid * D + d) + tl.load(b_ptr + pid * D + d)).to(tl.bfloat16)
    if WRITE_BF16:
        tl.store(out_bf16_ptr + pid * D + d, y_bf)
    if WRITE_FP8:
        yf = y_bf.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(yf), axis=0) / 448.0, 1.0e-12)
        tl.store(out_sc_ptr + pid, sc)
        tl.store(
            out_fp8_ptr + pid * D + d,
            tl.minimum(tl.maximum(yf / sc, -448.0), 448.0).to(tl.float8e4nv),
        )


@triton.jit
def _qsp_top16_parallel_emb_norm_fp8_kernel(
    ea_ptr,  # [M, D] bf16
    top_vals_ptr,  # [M * (B - 1), CAND_CAP] fp32
    top_ids_ptr,  # [M * (B - 1), CAND_CAP] int32
    emb_core_ptr,  # [K_CORE, D] bf16
    emb_norm_w_ptr,  # [D] bf16
    en_bf16_ptr,  # [M * B, D] bf16 (written iff not WRITE_FP8)
    en_fp8_ptr,  # [M * B, D] fp8e4nv (written iff WRITE_FP8)
    en_sc_ptr,  # [M * B] fp32 (written iff WRITE_FP8)
    beta: float,
    eps: float,
    K_CORE: int,
    B: tl.constexpr,
    TOP_M: tl.constexpr,
    CAND_CAP: tl.constexpr,
    PAD_CAND: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr = 256,
):
    """Parallelized `[TOP_M, BLOCK_D]` 2D gather + weighted aggregation + RMSNorm + FP8 quant."""
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    row_out = pid_m * B + pid_s
    d_full = tl.arange(0, D)

    if pid_s == 0:
        e_vec = tl.load(ea_ptr + pid_m * D + d_full).to(tl.float32)
    else:
        snd_row = pid_m * (B - 1) + (pid_s - 1)
        c_offs = tl.arange(0, PAD_CAND)
        c_mk = c_offs < CAND_CAP
        c_vals = tl.load(
            top_vals_ptr + snd_row * CAND_CAP + c_offs, mask=c_mk, other=-1.0e30
        )
        c_ids = tl.load(
            top_ids_ptr + snd_row * CAND_CAP + c_offs, mask=c_mk, other=0
        )

        # Extract exact TOP_M indices and values into `[TOP_M]` vector registers ONCE!
        m_offs = tl.arange(0, TOP_M)
        sel_vals = tl.full([TOP_M], -1.0e30, dtype=tl.float32)
        sel_ids = tl.zeros([TOP_M], dtype=tl.int64)
        rem_vals = c_vals
        for t in tl.static_range(TOP_M):
            bp = tl.argmax(rem_vals, axis=0)
            bv = tl.max(rem_vals, axis=0)
            is_bp = c_offs == bp
            bid = tl.sum(c_ids * is_bp.to(tl.int32), axis=0).to(tl.int64)
            bid = tl.minimum(tl.maximum(bid, 0), K_CORE - 1)
            t_mask = m_offs == t
            sel_vals = tl.where(t_mask, bv, sel_vals)
            sel_ids = tl.where(t_mask, bid, sel_ids)
            rem_vals = tl.where(is_bp, -1.0e30, rem_vals)

        max_v = tl.max(sel_vals, axis=0)
        w_m = tl.exp((sel_vals - max_v) * beta)
        p_m = (w_m / tl.maximum(tl.sum(w_m, axis=0), 1.0e-30)).to(tl.bfloat16).to(tl.float32)

        # Parallel 2D `[TOP_M, D]` load across all 16 shortlist rows simultaneously!
        # Wait: `[16, 4096]` = 65536 elements (512/thread across 4 warps -> tile D by BLOCK_D=512 -> 256 B/iter, 8 parallel 2D loads!)
        e_vec = tl.zeros([D], dtype=tl.float32)
        # Note: Triton vector registers hold `e_vec [D]`; even cleaner, load `[TOP_M, D]` if `TOP_M <= 16` or tile!
        # In Triton, slicing into `[D]` requires scatter/mask, whereas `[TOP_M, D]` with `num_warps=8` (256 threads) is only 256 bf16 elements/thread!
        emb_2d = tl.load(
            emb_core_ptr + sel_ids[:, None] * D + d_full[None, :]
        ).to(tl.float32)
        e_vec = tl.sum(p_m[:, None] * emb_2d, axis=0).to(tl.bfloat16).to(tl.float32)

    nw = tl.load(emb_norm_w_ptr + d_full).to(tl.float32)
    inv_e = tl.rsqrt(tl.sum(e_vec * e_vec, axis=0) / D + eps)
    en_bf = (e_vec * inv_e * nw).to(tl.bfloat16)

    if not WRITE_FP8:
        tl.store(en_bf16_ptr + row_out * D + d_full, en_bf)
    else:
        enf = en_bf.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(enf), axis=0) / 448.0, 1.0e-12)
        tl.store(en_sc_ptr + row_out, sc)
        tl.store(
            en_fp8_ptr + row_out * D + d_full,
            tl.minimum(tl.maximum(enf / sc, -448.0), 448.0).to(tl.float8e4nv),
        )


_qsp_top16_gather_emb_and_norm_fp8_kernel = _qsp_top16_parallel_emb_norm_fp8_kernel


@triton.jit
def _qsp_spine_minimal_fp8_kernel(
    q_ptr,  # [M, B, 512] bf16
    kv_ptr,  # [M, B, 1024] bf16
    alibi_ptr,  # [8, B_ALIBI, B_ALIBI] fp32
    u_bf16_ptr,  # [M * B, 512] bf16 (written iff not WRITE_FP8)
    u_fp8_ptr,  # [M * B, 512] fp8e4nv (written iff WRITE_FP8)
    u_sc_ptr,  # [M * B] fp32 (written iff WRITE_FP8)
    B: tl.constexpr,
    B_ALIBI: tl.constexpr,
    WRITE_FP8: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_i = tl.program_id(1)
    sd = tl.arange(0, 512)
    row = pid_m * B + pid_i

    qi = tl.load(q_ptr + row * 512 + sd).to(tl.float32)
    kv_base = kv_ptr + pid_m * (B * 1024)

    m_val = tl.full([8], -1.0e30, dtype=tl.float32)
    l_sum = tl.zeros([8], dtype=tl.float32)
    agg_v = tl.zeros([512], dtype=tl.float32)

    for j in range(0, pid_i + 1):
        kj = tl.load(kv_base + j * 1024 + sd).to(tl.float32)
        vj = tl.load(kv_base + j * 1024 + 512 + sd).to(tl.float32)
        prod = tl.reshape(qi * kj, [8, 64])
        ab = tl.load(alibi_ptr + tl.arange(0, 8) * (B_ALIBI * B_ALIBI) + pid_i * B_ALIBI + j)
        sc = tl.sum(prod, axis=1) * 0.125 + ab

        m_new = tl.maximum(m_val, sc)
        a0 = tl.exp(m_val - m_new)
        pj = tl.exp(sc - m_new)
        a0_512 = tl.reshape(tl.broadcast_to(a0[:, None], [8, 64]), [512])
        pj_512 = tl.reshape(tl.broadcast_to(pj[:, None], [8, 64]), [512])
        agg_v = agg_v * a0_512 + pj_512 * vj
        l_sum = l_sum * a0 + pj
        m_val = m_new

    inv_l_512 = tl.reshape(tl.broadcast_to((1.0 / l_sum)[:, None], [8, 64]), [512])
    u_bf = (agg_v * inv_l_512).to(tl.bfloat16)

    if not WRITE_FP8:
        tl.store(u_bf16_ptr + row * 512 + sd, u_bf)
    else:
        uf = u_bf.to(tl.float32)
        sc_u = tl.maximum(tl.max(tl.abs(uf), axis=0) / 448.0, 1.0e-12)
        tl.store(u_sc_ptr + row, sc_u)
        tl.store(
            u_fp8_ptr + row * 512 + sd,
            tl.minimum(tl.maximum(uf / sc_u, -448.0), 448.0).to(tl.float8e4nv),
        )


_qsp_spine7_minimal_fp8_kernel = _qsp_spine_minimal_fp8_kernel


@triton.jit
def _local_stage2_pack_u32_kernel(
    s1_vals_ptr,  # [N_rows, N_S1] fp32
    s1_ids_ptr,  # [N_rows, N_S1] int32 (shard-local index `j`)
    pkt_out_ptr,  # [N_rows, K_LOC] uint32 (`(ord14 << 18) | global_id`)
    N_S1: int,
    RANK_OFFSET: int,
    ID_STRIDE: tl.constexpr,  # `tp_size` for strided shard, `1` for contiguous shard
    PAD_S1: tl.constexpr,
    K_LOC: tl.constexpr,
):
    """Sorts `N_S1` stage-1 tile candidates in registers and packs top-`K_LOC` into `uint32`."""
    row = tl.program_id(0)
    offs = tl.arange(0, PAD_S1)
    mk = offs < N_S1
    vals = tl.load(s1_vals_ptr + row * N_S1 + offs, mask=mk, other=-1.0e30)
    lids = tl.load(s1_ids_ptr + row * N_S1 + offs, mask=mk, other=0)

    b16 = vals.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    flip = tl.where((b16 & 0x8000) != 0, 0xFFFF, 0x8000).to(tl.uint32)
    ord14 = ((b16 ^ flip) >> 2) & 0x3FFF
    ord14 = tl.where(mk, ord14, 0)
    gid = (lids * ID_STRIDE + RANK_OFFSET).to(tl.uint32) & 0x3FFFF
    pkts = (ord14 << 18) | gid

    sorted_pkts = tl.sort(pkts, descending=True)
    tl.store(pkt_out_ptr + row * K_LOC + offs, sorted_pkts, mask=(offs < K_LOC))


@triton.jit
def _merge_tp_u32_topk_kernel(
    gathered_ptr,  # [TP_SIZE, N_rows, K_LOC] uint32
    cand_out_ptr,  # [B_PROP, M, K_CAND] int32
    M: int,
    B_PROP: tl.constexpr,
    K_LOC: tl.constexpr,
    K_CAND: tl.constexpr,
    N_TOT_PAD: tl.constexpr,
    TP_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    N_rows = M * B_PROP
    offs = tl.arange(0, N_TOT_PAD)
    r_idx = offs // K_LOC
    k_idx = offs - r_idx * K_LOC
    in_bounds = r_idx < TP_SIZE
    src_off = (r_idx * N_rows + row) * K_LOC + k_idx
    pkts = tl.load(gathered_ptr + src_off, mask=in_bounds, other=0).to(tl.uint32)

    sorted_pkts = tl.sort(pkts, descending=True)
    gids = (sorted_pkts & 0x3FFFF).to(tl.int32)

    b_idx = row // B_PROP
    s_idx = row - b_idx * B_PROP
    dst_base = (s_idx * M + b_idx) * K_CAND
    tl.store(cand_out_ptr + dst_base + offs, gids, mask=(offs < K_CAND))


def tp_sharded_vocab_topk(
    logits_shard: torch.Tensor,  # [N_rows, V_shard] bf16
    k_cand: int,
    *,
    num_proposals: int,
    tp_rank: int,
    tp_size: int,
    tp_group: Any,
    strided_interleave: bool,
    stage1_vals_buf: torch.Tensor,
    stage1_ids_buf: torch.Tensor,
    local_pkt_buf: torch.Tensor,  # [max_rows * max_k_loc] uint32
    gather_pkt_buf: torch.Tensor,  # [tp_size * max_rows * max_k_loc] uint32
    cand_out_buf: torch.Tensor,  # [max_rows * max_k_cand] int32
    all_gather_fn: Any = None,
) -> torch.Tensor:
    """Distributed TP-sharded Pass-1 Vocab Top-K returning `[B_prop, M, k_cand]` int32."""
    n_rows, v_shard = logits_shard.shape
    m = n_rows // num_proposals
    total_v = v_shard * tp_size

    # Strided interleave gives uniform Binomial(k_cand, 1/tp_size) per rank (>12 sigma bound at 2*k_cand/tp_size).
    if strided_interleave:
        k_loc = min(
            k_cand,
            v_shard,
            max(128, ((2 * k_cand + tp_size - 1) // tp_size + 31) // 32 * 32),
        )
        rank_offset = tp_rank
        id_stride = tp_size
    else:
        k_loc = min(k_cand, v_shard)
        rank_offset = tp_rank * v_shard
        id_stride = 1

    # Fallback if vocab exceeds 18-bit `uint32` packet capacity (`262,144`)
    if total_v > 262144:
        loc_v, loc_i = logits_shard.float().topk(k_loc, dim=-1)
        loc_gid = loc_i.to(torch.int32) * id_stride + rank_offset
        g_v = torch.empty((tp_size, n_rows, k_loc), device=logits_shard.device, dtype=torch.float32)
        g_i = torch.empty((tp_size, n_rows, k_loc), device=logits_shard.device, dtype=torch.int32)
        dist.all_gather_into_tensor(g_v, loc_v.contiguous(), group=tp_group)
        dist.all_gather_into_tensor(g_i, loc_gid.contiguous(), group=tp_group)
        all_v = g_v.permute(1, 0, 2).reshape(n_rows, tp_size * k_loc)
        all_i = g_i.permute(1, 0, 2).reshape(n_rows, tp_size * k_loc)
        rel = all_v.topk(k_cand, dim=-1).indices
        return (
            all_i.gather(1, rel)
            .view(m, num_proposals, k_cand)
            .transpose(0, 1)
            .contiguous()
        )

    if v_shard <= 12288:
        block_v = 128
    elif v_shard <= 24576:
        block_v = 256
    elif v_shard <= 49152:
        block_v = 512
    else:
        block_v = 1024
    n_tiles = (v_shard + block_v - 1) // block_v
    min_top_t = (k_loc + n_tiles - 1) // n_tiles
    if min_top_t <= 4:
        top_t = 4
    elif min_top_t <= 8:
        top_t = 8
    else:
        top_t = 16
    n_s1 = n_tiles * top_t
    pad_s1 = triton.next_power_of_2(max(64, n_s1))

    s1_v = stage1_vals_buf.view(-1)[: n_rows * n_s1].view(n_rows, n_s1)
    s1_i = stage1_ids_buf.view(-1)[: n_rows * n_s1].view(n_rows, n_s1)
    _vocab_tile_top16_kernel[(n_rows, n_tiles)](
        logits_shard,
        s1_v,
        s1_i,
        v_shard,
        logits_shard.stride(0),
        N_TILES=n_tiles,
        BLOCK_V=block_v,
        TOP_T=top_t,
        num_warps=2 if block_v <= 256 else 4,
    )

    loc_pkt = local_pkt_buf.view(-1)[: n_rows * k_loc].view(n_rows, k_loc)
    _local_stage2_pack_u32_kernel[(n_rows,)](
        s1_v,
        s1_i,
        loc_pkt,
        n_s1,
        rank_offset,
        ID_STRIDE=id_stride,
        PAD_S1=pad_s1,
        K_LOC=k_loc,
        num_warps=4 if pad_s1 <= 1024 else 8,
    )

    gath_pkt = gather_pkt_buf.view(-1)[: tp_size * n_rows * k_loc].view(
        tp_size, n_rows, k_loc
    )
    if all_gather_fn is not None:
        all_gather_fn(gath_pkt, loc_pkt)
    else:
        dist.all_gather_into_tensor(
            gath_pkt.view(torch.int32),
            loc_pkt.view(torch.int32),
            group=tp_group,
        )

    n_tot_pad = triton.next_power_of_2(max(64, tp_size * k_loc))
    cand_out = cand_out_buf.view(-1)[: num_proposals * m * k_cand].view(
        num_proposals, m, k_cand
    )
    _merge_tp_u32_topk_kernel[(n_rows,)](
        gath_pkt,
        cand_out,
        m,
        B_PROP=num_proposals,
        K_LOC=k_loc,
        K_CAND=k_cand,
        N_TOT_PAD=n_tot_pad,
        TP_SIZE=tp_size,
        num_warps=4 if n_tot_pad <= 2048 else 8,
    )
    return cand_out


@triton.jit
def _tail_cached_gue_add_swiglu_fp8_kernel(
    tok_ptr,  # [C] int64
    gu_h_ptr,  # [C, B_MAX, 2 * D_FF] bf16 (hoisted `w_tail_gu_h(hn_tail_all)`)
    gue_fp8_ptr,  # [V, 2 * D_FF] fp8e4nv (used iff GUE_IS_FP8)
    gue_sc_ptr,  # [V] fp32 (used iff GUE_IS_FP8)
    gue_bf16_ptr,  # [V, 2 * D_FF] bf16 (used iff not GUE_IS_FP8)
    out_bf16_ptr,  # [C, D_FF] bf16 (written iff not WRITE_FP8)
    out_fp8_ptr,  # [C, D_FF] fp8e4nv (written iff WRITE_FP8)
    out_sc_ptr,  # [C] fp32 (written iff WRITE_FP8)
    V: int,
    STEP_S: int,
    B_MAX: tl.constexpr,
    D_FF: tl.constexpr,
    GUE_IS_FP8: tl.constexpr,
    WRITE_FP8: tl.constexpr,
):
    """O(1) `GU_e` table lookup + `gu_h[:, s, :]` add + SwiGLU + per-row FP8 quant."""
    pid = tl.program_id(0)
    d = tl.arange(0, D_FF)
    tid = tl.load(tok_ptr + pid).to(tl.int64)
    tid = tl.minimum(tl.maximum(tid, 0), V - 1)

    guh_base = gu_h_ptr + (pid * B_MAX + STEP_S) * (2 * D_FF)
    gh = tl.load(guh_base + d).to(tl.float32)
    uh = tl.load(guh_base + D_FF + d).to(tl.float32)

    if GUE_IS_FP8:
        esc = tl.load(gue_sc_ptr + tid)
        gue_base = gue_fp8_ptr + tid * (2 * D_FF)
        ge = tl.load(gue_base + d).to(tl.float32) * esc
        ue = tl.load(gue_base + D_FF + d).to(tl.float32) * esc
    else:
        gue_base = gue_bf16_ptr + tid * (2 * D_FF)
        ge = tl.load(gue_base + d).to(tl.float32)
        ue = tl.load(gue_base + D_FF + d).to(tl.float32)

    g = (gh + ge).to(tl.bfloat16).to(tl.float32)
    u = (uh + ue).to(tl.bfloat16).to(tl.float32)
    act_bf = ((g * tl.sigmoid(g)) * u).to(tl.bfloat16)

    if not WRITE_FP8:
        tl.store(out_bf16_ptr + pid * D_FF + d, act_bf)
    else:
        act_f = act_bf.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(act_f), axis=0) / 448.0, 1.0e-12)
        tl.store(out_sc_ptr + pid, sc)
        tl.store(
            out_fp8_ptr + pid * D_FF + d,
            tl.minimum(tl.maximum(act_f / sc, -448.0), 448.0).to(tl.float8e4nv),
        )


@triton.jit
def _tail_emb_norm_fp8_kernel(
    tok_ptr,  # [C] int64
    emb_ptr,  # [V, D] bf16
    en_w_ptr,  # [D] bf16
    out_bf16_ptr,  # [C, D] bf16 (written iff WRITE_BF16)
    out_fp8_ptr,  # [C, D] fp8e4nv (written iff WRITE_FP8)
    out_sc_ptr,  # [C] fp32 (written iff WRITE_FP8)
    V: int,
    eps: float,
    WRITE_BF16: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    D: tl.constexpr,
):
    """Uncached fallback: gathers `E[cur_tok]` -> `embed_norm` -> BF16/FP8 (`[C, D]`)."""
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    tid = tl.minimum(tl.maximum(tl.load(tok_ptr + pid).to(tl.int64), 0), V - 1)
    ef = tl.load(emb_ptr + tid * D + d).to(tl.float32)
    ew = tl.load(en_w_ptr + d).to(tl.float32)
    en_bf = (ef * tl.rsqrt(tl.sum(ef * ef, axis=0) / D + eps) * ew).to(tl.bfloat16)
    if WRITE_BF16:
        tl.store(out_bf16_ptr + pid * D + d, en_bf)
    if WRITE_FP8:
        enf = en_bf.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(enf), axis=0) / 448.0, 1.0e-12)
        tl.store(out_sc_ptr + pid, sc)
        tl.store(
            out_fp8_ptr + pid * D + d,
            tl.minimum(tl.maximum(enf / sc, -448.0), 448.0).to(tl.float8e4nv),
        )


@triton.jit
def _tail_add_gu_swiglu_fp8_kernel(
    gu_h_ptr,  # [C, B_MAX, 2 * D_FF] bf16
    gu_e_ptr,  # [C, 2 * D_FF] bf16
    out_bf16_ptr,  # [C, D_FF] bf16 (written iff not WRITE_FP8)
    out_fp8_ptr,  # [C, D_FF] fp8e4nv (written iff WRITE_FP8)
    out_sc_ptr,  # [C] fp32 (written iff WRITE_FP8)
    STEP_S: int,
    B_MAX: tl.constexpr,
    D_FF: tl.constexpr,
    WRITE_FP8: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D_FF)
    guh_base = gu_h_ptr + (pid * B_MAX + STEP_S) * (2 * D_FF)
    gue_base = gu_e_ptr + pid * (2 * D_FF)
    g = (tl.load(guh_base + d) + tl.load(gue_base + d)).to(tl.bfloat16).to(tl.float32)
    u = (
        (tl.load(guh_base + D_FF + d) + tl.load(gue_base + D_FF + d))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    act_bf = ((g * tl.sigmoid(g)) * u).to(tl.bfloat16)
    if not WRITE_FP8:
        tl.store(out_bf16_ptr + pid * D_FF + d, act_bf)
    else:
        act_f = act_bf.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(act_f), axis=0) / 448.0, 1.0e-12)
        tl.store(out_sc_ptr + pid, sc)
        tl.store(
            out_fp8_ptr + pid * D_FF + d,
            tl.minimum(tl.maximum(act_f / sc, -448.0), 448.0).to(tl.float8e4nv),
        )


@triton.jit
def _wgmma_gather_dot_fp8_or_bf16_kernel(
    x_ptr,  # [C, D] bf16 (stride_x_n)
    x2_ptr,  # [C, D] bf16 (added iff HAS_X2)
    w_bf16_ptr,  # [V, D] bf16 (used iff not USE_FP8_W)
    w_fp8_ptr,  # [V, D] fp8e4nv (used iff USE_FP8_W)
    w_sc_ptr,  # [V] fp32 (used iff USE_FP8_W)
    ids_ptr,  # [C, K] int32
    out_ptr,  # [C, K] fp32
    tmax_val_ptr,  # [C, n_tiles] fp32
    tmax_tok_ptr,  # [C, n_tiles] int64
    V: int,
    K: int,
    n_tiles: int,
    stride_x_n: int,
    stride_ids_n: int,
    USE_FP8_W: tl.constexpr,
    WRITE_TILEMAX: tl.constexpr,
    HAS_X2: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr = 64,
    BLOCK_D: tl.constexpr = 256,
):
    """Tensor-Core accelerated (`m64n16k32` WGMMA FP8 / MMA BF16) candidate gather-dot."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K

    raw_ids = tl.load(ids_ptr + pid_n * stride_ids_n + offs_k, mask=k_mask, other=0)
    tok_ids = tl.minimum(tl.maximum(raw_ids.to(tl.int64), 0), V - 1)

    acc_mat = tl.zeros([BLOCK_K, 16], dtype=tl.float32)
    x_row_ptr = x_ptr + pid_n * stride_x_n
    c16 = tl.arange(0, 16)

    if USE_FP8_W:
        w_row_ptrs = w_fp8_ptr + tok_ids[:, None] * D
        for d_st in tl.range(0, D, BLOCK_D, num_stages=3):
            offs_d = d_st + tl.arange(0, BLOCK_D)
            xb = tl.load(x_row_ptr + offs_d)
            if HAS_X2:
                xb = (xb + tl.load(x2_ptr + pid_n * D + offs_d)).to(tl.bfloat16)
            xf = xb.to(tl.float32)
            x_sc = tl.maximum(tl.max(tl.abs(xf), axis=0) / 448.0, 1.0e-12)
            xq = tl.minimum(tl.maximum(xf / x_sc, -448.0), 448.0).to(tl.float8e4nv)
            xq_2d = tl.broadcast_to(xq[:, None], [BLOCK_D, 16])
            w_tile = tl.load(
                w_row_ptrs + offs_d[None, :], mask=k_mask[:, None], other=0.0
            )
            acc_mat += tl.dot(w_tile, xq_2d) * x_sc
        acc = tl.sum(acc_mat * (c16[None, :] == 0).to(tl.float32), axis=1)
        w_sc = tl.load(w_sc_ptr + tok_ids, mask=k_mask, other=1.0)
        acc = acc * w_sc
    else:
        w_row_ptrs = w_bf16_ptr + tok_ids[:, None] * D
        for d_st in tl.range(0, D, BLOCK_D, num_stages=3):
            offs_d = d_st + tl.arange(0, BLOCK_D)
            xb = tl.load(x_row_ptr + offs_d)
            if HAS_X2:
                xb = (xb + tl.load(x2_ptr + pid_n * D + offs_d)).to(tl.bfloat16)
            xb_2d = tl.broadcast_to(xb[:, None], [BLOCK_D, 16])
            w_tile = tl.load(
                w_row_ptrs + offs_d[None, :], mask=k_mask[:, None], other=0.0
            ).to(tl.bfloat16)
            acc_mat = tl.dot(w_tile, xb_2d, acc_mat)
        acc = tl.sum(acc_mat * (c16[None, :] == 0).to(tl.float32), axis=1)

    tl.store(out_ptr + pid_n * K + offs_k, acc, mask=k_mask)

    if WRITE_TILEMAX:
        acc_masked = tl.where(k_mask, acc, -1.0e30)
        best_pos = tl.argmax(acc_masked, axis=0)
        best_val = tl.max(acc_masked, axis=0)
        best_tok = tl.sum(
            tok_ids * (tl.arange(0, BLOCK_K) == best_pos).to(tl.int64), axis=0
        )
        tl.store(tmax_val_ptr + pid_n * n_tiles + pid_k, best_val)
        tl.store(tmax_tok_ptr + pid_n * n_tiles + pid_k, best_tok)


@triton.jit
def _glm53_cand_topk_topp_sample_kernel(
    scores_ptr,  # [C, K_CAND] fp32
    cids_ptr,  # [C, K_CAND] int32
    temps_ptr,  # [C] fp32
    top_ks_ptr,  # [C] int32
    top_ps_ptr,  # [C] fp32
    min_ps_ptr,  # [C] fp32
    is_greedy_ptr,  # [C] bool
    u_rand_ptr,  # [C, B_MAX] fp32
    q_probs_out_ptr,  # [C, B_MAX, K_CAND] fp32
    cur_tok_ptr,  # [C] int64
    out_toks_ptr,  # [C, B_MAX] int64
    STEP_S: int,
    B_MAX: tl.constexpr,
    K_CAND: tl.constexpr,
    PAD_KCAND: tl.constexpr,
):
    """Generalized CUDA-Graph-safe per-request greedy / `(temp, top_k, top_p, min_p)` sampler."""
    pid = tl.program_id(0)
    offs = tl.arange(0, PAD_KCAND)
    kmk = offs < K_CAND

    sc = tl.load(scores_ptr + pid * K_CAND + offs, mask=kmk, other=-1.0e30)
    cids = tl.load(cids_ptr + pid * K_CAND + offs, mask=kmk, other=0).to(tl.int64)
    greedy = tl.load(is_greedy_ptr + pid).to(tl.int1)
    temp = tl.load(temps_ptr + pid)

    q_base = q_probs_out_ptr + (pid * B_MAX + STEP_S) * K_CAND
    if greedy | (temp <= 1.0e-5):
        best_i = tl.argmax(sc, axis=0)
        best_tok = tl.sum(cids * (offs == best_i).to(tl.int64), axis=0)
        q_one = (offs == best_i).to(tl.float32)
        tl.store(q_base + offs, q_one, mask=kmk)
        tl.store(cur_tok_ptr + pid, best_tok)
        tl.store(out_toks_ptr + pid * B_MAX + STEP_S, best_tok)
        return

    inv_t = 1.0 / temp
    logits = tl.where(kmk, sc * inv_t, -1.0e30)
    tk = tl.load(top_ks_ptr + pid)
    tp = tl.load(top_ps_ptr + pid)
    mp = tl.load(min_ps_ptr + pid)

    m_max = tl.max(logits, axis=0)
    probs = tl.where(kmk & (logits > -1.0e20), tl.exp(logits - m_max), 0.0)
    p_sum = tl.sum(probs, axis=0)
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
            cnt = tl.sum((kmk & (logits >= mid)).to(tl.int32), axis=0)
            lo_k = tl.where(cnt > tk, mid, lo_k)
            hi_k = tl.where(cnt > tk, hi_k, mid)
        strict_above = kmk & (logits > hi_k)
        n_strict = tl.sum(strict_above.to(tl.int32), axis=0)
        rem_ties = tk - n_strict
        is_tie = kmk & (logits == hi_k)
        tie_rank = tl.cumsum(is_tie.to(tl.int32), axis=0)
        keep_k = strict_above | (is_tie & (tie_rank <= rem_ties))
    else:
        keep_k = kmk

    if (tp > 0.0) & (tp < 0.999999):
        p_hi = p_top1
        p_lo = 0.0
        for _ in tl.static_range(24):
            pmid = 0.5 * (p_lo + p_hi)
            mass = tl.sum(tl.where(probs >= pmid, probs, 0.0), axis=0)
            p_lo = tl.where(mass >= tp, pmid, p_lo)
            p_hi = tl.where(mass >= tp, p_hi, pmid)
        keep_p = (kmk & (probs >= p_lo)) | (offs == top1_idx)
    else:
        keep_p = kmk

    if mp > 0.0:
        keep_mp = (kmk & (probs >= (mp * p_top1))) | (offs == top1_idx)
    else:
        keep_mp = kmk

    keep = kmk & ((keep_k & keep_p & keep_mp) | (offs == top1_idx))
    probs = tl.where(keep, probs, 0.0)
    probs = probs / tl.maximum(tl.sum(probs, axis=0), 1.0e-20)
    tl.store(q_base + offs, probs, mask=kmk)

    u = tl.load(u_rand_ptr + pid * B_MAX + STEP_S)
    cdf = tl.cumsum(probs, axis=0)
    hit = (cdf > u) & (probs > 0.0)
    any_hit = tl.sum(hit.to(tl.int32), axis=0) > 0
    chosen_idx = tl.where(
        any_hit,
        tl.min(tl.where(hit, offs, PAD_KCAND), axis=0),
        tl.argmax(probs, axis=0),
    )
    chosen_tok = tl.sum(cids * (offs == chosen_idx).to(tl.int64), axis=0)
    tl.store(cur_tok_ptr + pid, chosen_tok)
    tl.store(out_toks_ptr + pid * B_MAX + STEP_S, chosen_tok)


_cand_topk_topp_sample_kernel = _glm53_cand_topk_topp_sample_kernel


# ============================================================================
# 5. Zero-Sync Target State Commit & Fused In-Graph Input + Mamba-Slot Staging
# ============================================================================


@triton.jit
def _commit_glm53_extend_states_kernel(
    final_hid_ptr,
    aux_hid_ptr,
    kda0_x_ptr,
    kda1_x_ptr,
    req_idx_ptr,
    end_rows_ptr,
    kda_end_rows_ptr,
    ext_lens_ptr,
    is_cont_ptr,
    h_prev_pool_ptr,
    aux_pool_ptr,
    bnd0_pool_ptr,
    bnd1_pool_ptr,
    bnd_val_pool_ptr,
    HAS_KDA: tl.constexpr,
    COMPACT_FINAL_HID: tl.constexpr,
    D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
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

    fh_row = pid_b.to(tl.int64) if COMPACT_FINAL_HID else end_row
    hv = tl.load(final_hid_ptr + fh_row * D + d)
    tl.store(h_prev_pool_ptr + req * D + d, hv)

    if not HAS_KDA:
        return

    k_end = tl.load(kda_end_rows_ptr + pid_b).to(tl.int64)
    is_cont = tl.load(is_cont_ptr + pid_b) != 0
    b0_base = bnd0_pool_ptr + req * (3 * D)
    b1_base = bnd1_pool_ptr + req * (3 * D)
    bv_base = bnd_val_pool_ptr + req * 3

    zero_d = tl.zeros([D], dtype=tl.bfloat16)
    old_bv1 = tl.where(is_cont, tl.load(bv_base + 1).to(tl.int1), False)
    old_bv2 = tl.where(is_cont, tl.load(bv_base + 2).to(tl.int1), False)
    old0_1 = tl.where(is_cont & old_bv1, tl.load(b0_base + 1 * D + d), zero_d)
    old0_2 = tl.where(is_cont & old_bv2, tl.load(b0_base + 2 * D + d), zero_d)
    old1_1 = tl.where(is_cont & old_bv1, tl.load(b1_base + 1 * D + d), zero_d)
    old1_2 = tl.where(is_cont & old_bv2, tl.load(b1_base + 2 * D + d), zero_d)

    if el == 1:
        n0_0, n0_1 = old0_1, old0_2
        n0_2 = tl.load(kda0_x_ptr + k_end * D + d)
        n1_0, n1_1 = old1_1, old1_2
        n1_2 = tl.load(kda1_x_ptr + k_end * D + d)
        nbv0, nbv1, nbv2 = old_bv1, old_bv2, True
    elif el == 2:
        n0_0 = old0_2
        n0_1 = tl.load(kda0_x_ptr + (k_end - 1) * D + d)
        n0_2 = tl.load(kda0_x_ptr + k_end * D + d)
        n1_0 = old1_2
        n1_1 = tl.load(kda1_x_ptr + (k_end - 1) * D + d)
        n1_2 = tl.load(kda1_x_ptr + k_end * D + d)
        nbv0, nbv1, nbv2 = old_bv2, True, True
    else:
        n0_0 = tl.load(kda0_x_ptr + (k_end - 2) * D + d)
        n0_1 = tl.load(kda0_x_ptr + (k_end - 1) * D + d)
        n0_2 = tl.load(kda0_x_ptr + k_end * D + d)
        n1_0 = tl.load(kda1_x_ptr + (k_end - 2) * D + d)
        n1_1 = tl.load(kda1_x_ptr + (k_end - 1) * D + d)
        n1_2 = tl.load(kda1_x_ptr + k_end * D + d)
        nbv0, nbv1, nbv2 = True, True, True

    tl.store(b0_base + 0 * D + d, n0_0)
    tl.store(b0_base + 1 * D + d, n0_1)
    tl.store(b0_base + 2 * D + d, n0_2)
    tl.store(b1_base + 0 * D + d, n1_0)
    tl.store(b1_base + 1 * D + d, n1_1)
    tl.store(b1_base + 2 * D + d, n1_2)
    tl.store(bv_base + 0, nbv0)
    tl.store(bv_base + 1, nbv1)
    tl.store(bv_base + 2, nbv2)


@triton.jit
def _commit_glm53_verify_states_kernel(
    final_hid_ptr,
    aux_hid_ptr,
    kda0_x_ptr,
    kda1_x_ptr,
    req_idx_ptr,
    commit_lens_ptr,
    new_seqlens_ptr,
    h_prev_pool_ptr,
    aux_pool_ptr,
    bnd0_pool_ptr,
    bnd1_pool_ptr,
    bnd_val_pool_ptr,
    B_VER: tl.constexpr,
    D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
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

    seq_len = tl.load(new_seqlens_ptr + pid_b)
    bv_base = bnd_val_pool_ptr + req * 3
    old_bv1 = tl.load(bv_base + 1).to(tl.int1)
    old_bv2 = tl.load(bv_base + 2).to(tl.int1)

    b0_base = bnd0_pool_ptr + req * (3 * D)
    b1_base = bnd1_pool_ptr + req * (3 * D)
    old0_1 = tl.load(b0_base + 1 * D + d)
    old0_2 = tl.load(b0_base + 2 * D + d)
    old1_1 = tl.load(b1_base + 1 * D + d)
    old1_2 = tl.load(b1_base + 2 * D + d)

    if commit_len == 1:
        n0_0, n0_1 = old0_1, old0_2
        n0_2 = tl.load(kda0_x_ptr + (pid_b * B_VER + 0) * D + d)
        n1_0, n1_1 = old1_1, old1_2
        n1_2 = tl.load(kda1_x_ptr + (pid_b * B_VER + 0) * D + d)
        nbv0 = old_bv1 & (seq_len >= 3)
        nbv1 = old_bv2 & (seq_len >= 2)
        nbv2 = seq_len >= 1
    elif commit_len == 2:
        n0_0 = old0_2
        n0_1 = tl.load(kda0_x_ptr + (pid_b * B_VER + 0) * D + d)
        n0_2 = tl.load(kda0_x_ptr + (pid_b * B_VER + 1) * D + d)
        n1_0 = old1_2
        n1_1 = tl.load(kda1_x_ptr + (pid_b * B_VER + 0) * D + d)
        n1_2 = tl.load(kda1_x_ptr + (pid_b * B_VER + 1) * D + d)
        nbv0 = old_bv2 & (seq_len >= 3)
        nbv1 = seq_len >= 2
        nbv2 = seq_len >= 1
    else:
        r0 = pid_b * B_VER + (last_off - 2)
        r1 = pid_b * B_VER + (last_off - 1)
        r2 = pid_b * B_VER + last_off
        n0_0 = tl.load(kda0_x_ptr + r0 * D + d)
        n0_1 = tl.load(kda0_x_ptr + r1 * D + d)
        n0_2 = tl.load(kda0_x_ptr + r2 * D + d)
        n1_0 = tl.load(kda1_x_ptr + r0 * D + d)
        n1_1 = tl.load(kda1_x_ptr + r1 * D + d)
        n1_2 = tl.load(kda1_x_ptr + r2 * D + d)
        nbv0 = seq_len >= 3
        nbv1 = seq_len >= 2
        nbv2 = seq_len >= 1

    tl.store(b0_base + 0 * D + d, n0_0)
    tl.store(b0_base + 1 * D + d, n0_1)
    tl.store(b0_base + 2 * D + d, n0_2)
    tl.store(b1_base + 0 * D + d, n1_0)
    tl.store(b1_base + 1 * D + d, n1_1)
    tl.store(b1_base + 2 * D + d, n1_2)
    tl.store(bv_base + 0, nbv0)
    tl.store(bv_base + 1, nbv1)
    tl.store(bv_base + 2, nbv2)


@triton.jit
def _normalize_dsa_phys_slots_kernel(
    raw_idx_ptr,
    win_rows_ptr,
    row_offs_ptr,
    req_idx_ptr,
    seq_lens_ptr,
    req_to_tok_ptr,
    phys_pool_ptr,
    cnt_pool_ptr,
    stride_raw_r: int,
    stride_rtt: int,
    k_raw: int,
    K_SEL: tl.constexpr,
    BLOCK_KSEL: tl.constexpr,
    W_LOC: tl.constexpr,
    IS_PAGED: tl.constexpr,
):
    pid = tl.program_id(0)
    req = tl.load(req_idx_ptr + pid).to(tl.int64)
    if req < 0:
        return
    L_c = tl.load(seq_lens_ptr + pid).to(tl.int32)
    offs_k = tl.arange(0, BLOCK_KSEL)
    kmk = offs_k < K_SEL
    out_row = phys_pool_ptr + req * K_SEL
    rtt_row = req_to_tok_ptr + req * stride_rtt

    if L_c <= 0:
        tl.store(out_row + offs_k, -1, mask=kmk)
        tl.store(cnt_pool_ptr + req, 0)
        return

    if L_c <= K_SEL:
        valid = kmk & (offs_k < L_c)
        safe_pos = tl.where(valid, offs_k, 0)
        slots = tl.load(rtt_row + safe_pos, mask=valid, other=-1)
        tl.store(out_row + offs_k, tl.where(valid, slots, -1), mask=kmk)
        tl.store(cnt_pool_ptr + req, L_c)
        return

    tail_start = L_c - W_LOC
    n_sparse_cap = K_SEL - W_LOC
    wrow = tl.load(win_rows_ptr + pid).to(tl.int64)
    raw_base = raw_idx_ptr + wrow * stride_raw_r
    offs_w = tl.arange(0, W_LOC)
    tail_phys = tl.load(rtt_row + tail_start + offs_w)

    tl.store(out_row + offs_k, -1, mask=kmk)
    tl.debug_barrier()

    if IS_PAGED:
        s0 = tl.load(raw_base + 0, mask=0 < k_raw, other=-2)
        s1 = tl.load(raw_base + 1, mask=1 < k_raw, other=-2)
        s2 = tl.load(raw_base + 2, mask=2 < k_raw, other=-2)
        n_sp = 0
        c32 = tl.arange(0, 32)
        for st in range(0, 2048, 256):
            offs_t = st + tl.arange(0, 256)
            in_r = offs_t < k_raw
            cand = tl.load(raw_base + offs_t, mask=in_r, other=-1)
            dup_s = (offs_t >= 3) & ((cand == s0) | (cand == s1) | (cand == s2))
            in_tail = tl.zeros([256], dtype=tl.int32)
            for tw in tl.static_range(0, W_LOC, 32):
                tp_chunk = tl.load(rtt_row + tail_start + tw + c32)
                in_tail += tl.sum((cand[:, None] == tp_chunk[None, :]).to(tl.int32), axis=1)
            ok = in_r & (cand >= 0) & (~dup_s) & (in_tail == 0)
            rk = n_sp + tl.cumsum(ok.to(tl.int32), axis=0) - 1
            keep = ok & (rk < n_sparse_cap)
            tl.store(out_row + tl.where(keep, rk, 0), cand, mask=keep)
            n_sp = tl.minimum(n_sp + tl.sum(ok.to(tl.int32), axis=0), n_sparse_cap)
        tl.debug_barrier()
        tl.store(out_row + n_sp + offs_w, tail_phys)
        tl.store(cnt_pool_ptr + req, n_sp + W_LOC)
    else:
        row_off = tl.load(row_offs_ptr + pid)
        offs_raw = tl.arange(0, 2048)
        in_raw = offs_raw < k_raw
        cand_raw = tl.load(raw_base + offs_raw, mask=in_raw, other=-1)
        cand_pos = tl.where(cand_raw >= 0, cand_raw - row_off, -1)
        s0 = tl.load(raw_base + 0, mask=0 < k_raw, other=-2) - row_off
        s1 = tl.load(raw_base + 1, mask=1 < k_raw, other=-2) - row_off
        s2 = tl.load(raw_base + 2, mask=2 < k_raw, other=-2) - row_off
        dup_sink = (offs_raw >= 3) & ((cand_pos == s0) | (cand_pos == s1) | (cand_pos == s2))
        sp_ok = in_raw & (cand_pos >= 0) & (cand_pos < tail_start) & (~dup_sink)
        sp_rank = tl.cumsum(sp_ok.to(tl.int32), axis=0) - 1
        sp_keep = sp_ok & (sp_rank < n_sparse_cap)
        n_sp = tl.minimum(tl.sum(sp_ok.to(tl.int32), axis=0), n_sparse_cap)
        safe_pos = tl.where(sp_keep, cand_pos, 0)
        sp_phys = tl.load(rtt_row + safe_pos, mask=sp_keep, other=-1)
        tl.store(out_row + tl.where(sp_keep, sp_rank, 0), sp_phys, mask=sp_keep)
        tl.debug_barrier()
        tl.store(out_row + n_sp + offs_w, tail_phys)
        tl.store(cnt_pool_ptr + req, n_sp + W_LOC)


@triton.jit
def _normalize_dsa_phys_slots_5layer_kernel(
    raw_idx_5_ptr,
    commit_lens_ptr,
    req_idx_ptr,
    seq_lens_ptr,
    req_to_tok_ptr,
    phys_pool_5_ptr,
    cnt_pool_5_ptr,
    stride_raw_s: int,
    stride_raw_r: int,
    stride_rtt: int,
    max_reqs: int,
    k_raw: int,
    B_VER: tl.constexpr,
    K_SEL: tl.constexpr,
    BLOCK_KSEL: tl.constexpr,
    W_LOC: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    req = tl.load(req_idx_ptr + pid_b).to(tl.int64)
    if req < 0:
        return
    L_c = tl.load(seq_lens_ptr + pid_b).to(tl.int32)
    offs_k = tl.arange(0, BLOCK_KSEL)
    kmk = offs_k < K_SEL
    out_row = phys_pool_5_ptr + (pid_s * max_reqs + req) * K_SEL
    cnt_ptr = cnt_pool_5_ptr + pid_s * max_reqs + req
    rtt_row = req_to_tok_ptr + req * stride_rtt

    if L_c <= 0:
        tl.store(out_row + offs_k, -1, mask=kmk)
        tl.store(cnt_ptr, 0)
        return

    if L_c <= K_SEL:
        valid = kmk & (offs_k < L_c)
        safe_pos = tl.where(valid, offs_k, 0)
        slots = tl.load(rtt_row + safe_pos, mask=valid, other=-1)
        tl.store(out_row + offs_k, tl.where(valid, slots, -1), mask=kmk)
        tl.store(cnt_ptr, L_c)
        return

    tail_start = L_c - W_LOC
    n_sparse_cap = K_SEL - W_LOC
    commit_len = tl.load(commit_lens_ptr + pid_b)
    last_off = tl.minimum(tl.maximum(commit_len - 1, 0), B_VER - 1)
    wrow = pid_b * B_VER + last_off
    raw_base = raw_idx_5_ptr + pid_s * stride_raw_s + wrow * stride_raw_r
    offs_w = tl.arange(0, W_LOC)
    tail_phys = tl.load(rtt_row + tail_start + offs_w)

    tl.store(out_row + offs_k, -1, mask=kmk)
    tl.debug_barrier()

    s0 = tl.load(raw_base + 0, mask=0 < k_raw, other=-2)
    s1 = tl.load(raw_base + 1, mask=1 < k_raw, other=-2)
    s2 = tl.load(raw_base + 2, mask=2 < k_raw, other=-2)
    n_sp = 0
    c32 = tl.arange(0, 32)
    for st in range(0, 2048, 256):
        offs_t = st + tl.arange(0, 256)
        in_r = offs_t < k_raw
        cand = tl.load(raw_base + offs_t, mask=in_r, other=-1)
        dup_s = (offs_t >= 3) & ((cand == s0) | (cand == s1) | (cand == s2))
        in_tail = tl.zeros([256], dtype=tl.int32)
        for tw in tl.static_range(0, W_LOC, 32):
            tp_chunk = tl.load(rtt_row + tail_start + tw + c32)
            in_tail += tl.sum((cand[:, None] == tp_chunk[None, :]).to(tl.int32), axis=1)
        ok = in_r & (cand >= 0) & (~dup_s) & (in_tail == 0)
        rk = n_sp + tl.cumsum(ok.to(tl.int32), axis=0) - 1
        keep = ok & (rk < n_sparse_cap)
        tl.store(out_row + tl.where(keep, rk, 0), cand, mask=keep)
        n_sp = tl.minimum(n_sp + tl.sum(ok.to(tl.int32), axis=0), n_sparse_cap)
    tl.debug_barrier()
    tl.store(out_row + n_sp + offs_w, tail_phys)
    tl.store(cnt_ptr, n_sp + W_LOC)


@triton.jit
def _normalize_dsa_extend_5layer_kernel(
    raw_idx_5_ptr,
    win_rows_ptr,
    row_offs_ptr,
    req_idx_ptr,
    seq_lens_ptr,
    req_to_tok_ptr,
    phys_pool_5_ptr,
    cnt_pool_5_ptr,
    stride_raw_s: int,
    stride_raw_r: int,
    stride_rtt: int,
    max_reqs: int,
    k_raw: int,
    K_SEL: tl.constexpr,
    BLOCK_KSEL: tl.constexpr,
    W_LOC: tl.constexpr,
    IS_PAGED: tl.constexpr,
):
    """Single-launch 5-layer EXTEND DSA physical slot normalizer (`grid=(nv, 5)`)."""
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    req = tl.load(req_idx_ptr + pid_b).to(tl.int64)
    if req < 0:
        return
    L_c = tl.load(seq_lens_ptr + pid_b).to(tl.int32)
    offs_k = tl.arange(0, BLOCK_KSEL)
    kmk = offs_k < K_SEL
    out_row = phys_pool_5_ptr + (pid_s * max_reqs + req) * K_SEL
    cnt_ptr = cnt_pool_5_ptr + pid_s * max_reqs + req
    rtt_row = req_to_tok_ptr + req * stride_rtt

    if L_c <= 0:
        tl.store(out_row + offs_k, -1, mask=kmk)
        tl.store(cnt_ptr, 0)
        return

    if (L_c <= K_SEL) | (k_raw <= 0):
        n_take = tl.minimum(L_c, K_SEL)
        valid = kmk & (offs_k < n_take)
        safe_pos = tl.where(valid, offs_k, 0)
        slots = tl.load(rtt_row + safe_pos, mask=valid, other=-1)
        tl.store(out_row + offs_k, tl.where(valid, slots, -1), mask=kmk)
        tl.store(cnt_ptr, n_take)
        return

    tail_start = L_c - W_LOC
    n_sparse_cap = K_SEL - W_LOC
    wrow = tl.load(win_rows_ptr + pid_b).to(tl.int64)
    raw_base = raw_idx_5_ptr + pid_s * stride_raw_s + wrow * stride_raw_r
    offs_w = tl.arange(0, W_LOC)
    tail_phys = tl.load(rtt_row + tail_start + offs_w)

    tl.store(out_row + offs_k, -1, mask=kmk)
    tl.debug_barrier()

    if IS_PAGED:
        s0 = tl.load(raw_base + 0, mask=0 < k_raw, other=-2)
        s1 = tl.load(raw_base + 1, mask=1 < k_raw, other=-2)
        s2 = tl.load(raw_base + 2, mask=2 < k_raw, other=-2)
        n_sp = 0
        c32 = tl.arange(0, 32)
        for st in range(0, 2048, 256):
            offs_t = st + tl.arange(0, 256)
            in_r = offs_t < k_raw
            cand = tl.load(raw_base + offs_t, mask=in_r, other=-1)
            dup_s = (offs_t >= 3) & ((cand == s0) | (cand == s1) | (cand == s2))
            in_tail = tl.zeros([256], dtype=tl.int32)
            for tw in tl.static_range(0, W_LOC, 32):
                tp_chunk = tl.load(rtt_row + tail_start + tw + c32)
                in_tail += tl.sum((cand[:, None] == tp_chunk[None, :]).to(tl.int32), axis=1)
            ok = in_r & (cand >= 0) & (~dup_s) & (in_tail == 0)
            rk = n_sp + tl.cumsum(ok.to(tl.int32), axis=0) - 1
            keep = ok & (rk < n_sparse_cap)
            tl.store(out_row + tl.where(keep, rk, 0), cand, mask=keep)
            n_sp = tl.minimum(n_sp + tl.sum(ok.to(tl.int32), axis=0), n_sparse_cap)
        tl.debug_barrier()
        tl.store(out_row + n_sp + offs_w, tail_phys)
        tl.store(cnt_ptr, n_sp + W_LOC)
    else:
        row_off = tl.load(row_offs_ptr + pid_b)
        offs_raw = tl.arange(0, 2048)
        in_raw = offs_raw < k_raw
        cand_raw = tl.load(raw_base + offs_raw, mask=in_raw, other=-1)
        cand_pos = tl.where(cand_raw >= 0, cand_raw - row_off, -1)
        s0 = tl.load(raw_base + 0, mask=0 < k_raw, other=-2) - row_off
        s1 = tl.load(raw_base + 1, mask=1 < k_raw, other=-2) - row_off
        s2 = tl.load(raw_base + 2, mask=2 < k_raw, other=-2) - row_off
        dup_sink = (offs_raw >= 3) & ((cand_pos == s0) | (cand_pos == s1) | (cand_pos == s2))
        sp_ok = in_raw & (cand_pos >= 0) & (cand_pos < tail_start) & (~dup_sink)
        sp_rank = tl.cumsum(sp_ok.to(tl.int32), axis=0) - 1
        sp_keep = sp_ok & (sp_rank < n_sparse_cap)
        n_sp = tl.minimum(tl.sum(sp_ok.to(tl.int32), axis=0), n_sparse_cap)
        safe_pos = tl.where(sp_keep, cand_pos, 0)
        sp_phys = tl.load(rtt_row + safe_pos, mask=sp_keep, other=-1)
        tl.store(out_row + tl.where(sp_keep, sp_rank, 0), sp_phys, mask=sp_keep)
        tl.debug_barrier()
        tl.store(out_row + n_sp + offs_w, tail_phys)
        tl.store(cnt_ptr, n_sp + W_LOC)


@triton.jit
def _stage_glm53_draft_graph_inputs_kernel(
    req_idx_ptr,  # [bs] int32/int64
    prefix_lens_ptr,  # [bs] int64
    req_to_mamba_ptr,  # [max_reqs] int32/int64
    h_prev_pool_ptr,  # [max_reqs, D] bf16
    aux_pool_ptr,  # [max_reqs, 5, D] bf16
    bnd0_pool_ptr,  # [max_reqs, 3, D] bf16
    bnd1_pool_ptr,  # [max_reqs, 3, D] bf16
    bnd_val_pool_ptr,  # [max_reqs, 3] bool
    dsa_phys_pool_ptr,  # [5, max_reqs, K_SEL] int32
    dsa_cnt_pool_ptr,  # [5, max_reqs] int32
    anc_pos_out_ptr,  # [bs] int64
    valid_prev_out_ptr,  # [bs] bool
    mamba_slots_out_ptr,  # [bs] int32
    h_prev_out_ptr,  # [bs, D] bf16
    aux_out_ptr,  # [bs, 5, D] bf16
    bnd0_out_ptr,  # [bs, 3, D] bf16
    bnd1_out_ptr,  # [bs, 3, D] bf16
    bnd_val_out_ptr,  # [bs, 3] bool
    dsa_sel_out_ptr,  # [5, max_bs_buf, K_SEL] int32
    dsa_cnt_out_ptr,  # [5, max_bs_buf] int32
    bs: int,
    max_reqs: int,
    max_bs_buf: int,
    D: tl.constexpr,
    K_SEL: tl.constexpr,
    BLOCK_KSEL: tl.constexpr,
):
    """Single-launch in-graph gather of ALL per-request Draft inputs + Mamba linear state slots."""
    pid_b = tl.program_id(0)
    pid_p = tl.program_id(1)

    raw_req = tl.load(req_idx_ptr + pid_b).to(tl.int64)
    plen = tl.load(prefix_lens_ptr + pid_b).to(tl.int64)
    is_real = (pid_b < bs) & (raw_req >= 0) & (raw_req < max_reqs) & (plen > 0)
    req = tl.where(is_real, raw_req, 0)

    if pid_p < 5:
        d = tl.arange(0, D)
        av = tl.where(
            is_real,
            tl.load(aux_pool_ptr + (req * 5 + pid_p) * D + d),
            tl.zeros([D], dtype=tl.bfloat16),
        )
        tl.store(aux_out_ptr + (pid_b * 5 + pid_p) * D + d, av)
        return

    if pid_p < 10:
        s_idx = pid_p - 5
        offs_k = tl.arange(0, BLOCK_KSEL)
        kmk = offs_k < K_SEL
        slots = tl.where(
            is_real,
            tl.load(
                dsa_phys_pool_ptr + (s_idx * max_reqs + req) * K_SEL + offs_k,
                mask=kmk,
                other=-1,
            ),
            -1,
        )
        cnt = tl.where(
            is_real,
            tl.load(dsa_cnt_pool_ptr + s_idx * max_reqs + req),
            0,
        )
        tl.store(
            dsa_sel_out_ptr + (s_idx * max_bs_buf + pid_b) * K_SEL + offs_k,
            slots,
            mask=kmk,
        )
        tl.store(dsa_cnt_out_ptr + s_idx * max_bs_buf + pid_b, cnt)
        return

    d = tl.arange(0, D)
    tl.store(anc_pos_out_ptr + pid_b, tl.where(is_real, plen, 1))
    tl.store(valid_prev_out_ptr + pid_b, is_real)
    mslot = tl.where(
        is_real,
        tl.load(req_to_mamba_ptr + req).to(tl.int32),
        -1,
    )
    tl.store(mamba_slots_out_ptr + pid_b, mslot)

    hv = tl.where(
        is_real,
        tl.load(h_prev_pool_ptr + req * D + d),
        tl.zeros([D], dtype=tl.bfloat16),
    )
    tl.store(h_prev_out_ptr + pid_b * D + d, hv)

    for t in tl.static_range(3):
        b0 = tl.where(
            is_real,
            tl.load(bnd0_pool_ptr + (req * 3 + t) * D + d),
            tl.zeros([D], dtype=tl.bfloat16),
        )
        b1 = tl.where(
            is_real,
            tl.load(bnd1_pool_ptr + (req * 3 + t) * D + d),
            tl.zeros([D], dtype=tl.bfloat16),
        )
        bv = tl.where(
            is_real, tl.load(bnd_val_pool_ptr + req * 3 + t).to(tl.int1), False
        )
        tl.store(bnd0_out_ptr + (pid_b * 3 + t) * D + d, b0)
        tl.store(bnd1_out_ptr + (pid_b * 3 + t) * D + d, b1)
        tl.store(bnd_val_out_ptr + pid_b * 3 + t, bv)
