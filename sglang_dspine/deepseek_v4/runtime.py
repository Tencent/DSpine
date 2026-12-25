"""Runtime building blocks for DeepSeek-V4.1 DSpine2 speculative decoding on SGLang 1.0.0.

Implements the finalized 3-pillar DeepSeek-V4.1 DSpine2 draft modules (`B = 8`, `0 B/tok`
dedicated persistent draft KV):
  1. Pillar 1 (`Shared Target MLA + Hybrid Own-SWA + Entry Fusion`):
     - Target `L37..L39` SWA-128 window + residual Own-SWA stage projections,
     - Target `L20` Global-768 KV selected via `union_l32_l36` sparse indices,
     - Slot-0 `MTPFusionSlot0` + `SlotEmbedOnlyInference` + `ContextAwareSlotInitInference`,
     - Target-side `MultiLayerHiddenFusionInference` (`[L21, L37, L38, L39] -> L40`).
  2. Pillar 2 (`Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine`):
     - Runs Post-Attention, Pre-MoE on Stage 1 (`hop=0`) and Stage 2 (`hop=1`),
     - SwiGLU layer-to-lexical translator -> `Core-8192` shortlist -> `Top-16` sharp
       softmax soft-token expectation `E_hat[y_0..y_6]` with exact `E[x_a]` at Slot 0,
     - Shared 8-head causal ALiBi prefix attention (`512-d`) + 2-hop gated recurrence +
       `rms_h * write_scales[hop]` residual lifted into 4-stream `mHC` (`protect_slot0=True`).
  3. Pillar 3 (`Single-Vocab E 1-Hop SwiGLU Tail`):
     - Operates on `h_base = stage2.norm(x_post_hc)` (`[bs, 8, 5120]`),
     - Hoists `tail_h_norm(h_base[:, 1:8])` once and walks `s = 1..7` with single-vocab
       `E[y_{s-1}]`, `1-hop` SwiGLU residual, exact FP32 RMS alignment, and Rowwise-FP8
       Pass-1 `Top-1024` candidate scoring (`tail_protect_slot0=True`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang_dspine.deepseek_v4.kernels import (
    KV_HEAD_DIM,
    WINDOW_KV_LAYERS,
    dequantize_v41_paged_kv,
    execute_fused_dsv4_tail_walk,
    fused_dsv4_qsp_spine_hop,
    fused_multi_layer_hidden_fusion_forward,
    triton_dequant_v41_paged_kv,
    triton_resolve_swa_locs_masked,
    triton_union_l32_l36_indices,
)

GLOBAL_KV_LAYER = 20
INDEX_LAYER = 36
AUX_INDEX_LAYER = 32
_ALIBI_8_SLOPES = (0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0)


def build_alibi_slopes(num_heads: int) -> torch.Tensor:
    """Deterministic multi-scale ALiBi slopes matching DSpine2 training."""
    nh = int(num_heads)
    if nh == 8:
        return torch.tensor(_ALIBI_8_SLOPES, dtype=torch.float32)
    if nh <= 1:
        return torch.tensor([0.5], dtype=torch.float32)
    return torch.linspace(0.0, 4.0, steps=nh, dtype=torch.float32)


def fast_kernels_enabled() -> bool:
    return os.environ.get("SGLANG_DSPINE2_FAST_KERNELS", "1").strip() != "0"


def quantize_cache_fp8(values: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Bit-exact block-32 E4M3 FP8 cache quantization with ceiling UE8M0 power-of-two scale."""
    channels = values.shape[-1]
    pad = -channels % block_size
    src = F.pad(values, (0, pad)) if pad else values
    grouped = src.float().unflatten(-1, (-1, block_size))
    maximum = grouped.abs().amax(-1, keepdim=True)
    val = maximum.clamp_min(1e-4) * (1.0 / 448.0)
    bits = val.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 255
    increment = (bits & ((1 << 23) - 1)) != 0
    scale = ((exponent + increment.to(torch.int32)) << 23).view(torch.float32)
    rounded = (grouped / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    out = (rounded * scale).flatten(-2).to(values.dtype)
    return out[..., :channels] if pad else out


def apply_rope_complex_2d(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply complex RoPE frequencies `[N, rope_dim // 2]` to trailing rotary channels."""
    rd = freqs_cis.shape[-1] * 2
    x_rope = x[..., -rd:]
    xc = torch.view_as_complex(x_rope.float().unflatten(-1, (-1, 2)))
    rot = torch.view_as_real(xc * freqs_cis).flatten(-2).to(x.dtype)
    return torch.cat((x[..., :-rd], rot), dim=-1)


def project_hybrid_swa_stage(
    final_hidden: torch.Tensor,
    positions: torch.Tensor,
    freqs_cis: torch.Tensor,
    *,
    swa_in_norm: nn.Module,
    swa_wkv: nn.Linear,
    swa_kv_norm: nn.Module,
    mode: str,
    swa_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference Hybrid Own-SWA-128 stage KV projection from Target L40 `final_hidden`."""
    safe_pos = positions.to(torch.long).clamp(0, freqs_cis.shape[0] - 1)
    w_dtype = swa_wkv.weight.dtype
    x = swa_in_norm(final_hidden).to(w_dtype)
    k = swa_kv_norm(swa_wkv(x))
    if mode == "residual":
        if swa_gate is None:
            raise ValueError("Hybrid SWA 'residual' mode requires swa_gate.")
        k = k * swa_gate.to(k.dtype)
    k = apply_rope_complex_2d(k, freqs_cis[safe_pos])
    if mode == "replace":
        k = quantize_cache_fp8(k, block_size=32)
    return k


def _fp32_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if x.is_cuda and fast_kernels_enabled():
        w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
        return F.rms_norm(x, (x.shape[-1],), w, eps)
    value = x.float()
    value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    return (weight.float() * value).to(x.dtype)


class _DSpine2RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.hidden_size, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _fp32_rms_norm(x, self.weight, self.eps)


class MTPFusionSlot0(nn.Module):
    """Slot-0 fusion of anchor embedding `E(x_a)` and Target `final_hidden` `h(a - 1)`."""

    def __init__(
        self,
        hidden_size: int,
        rms_norm_eps: float,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.enorm = _DSpine2RMSNorm(hidden_size, eps=rms_norm_eps, dtype=dtype)
        self.hnorm = _DSpine2RMSNorm(hidden_size, eps=rms_norm_eps, dtype=dtype)
        self.eh_proj = nn.Linear(hidden_size * 2, hidden_size, bias=False, dtype=dtype)
        self.gate = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))

    def forward(
        self,
        slot0_embed: torch.Tensor,
        anchor_prev_hidden: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        e = self.enorm(slot0_embed)
        h = self.hnorm(anchor_prev_hidden.to(slot0_embed.dtype))
        eh = torch.cat((e, h), dim=-1).to(self.eh_proj.weight.dtype)
        delta = self.eh_proj(eh) * self.gate.to(self.eh_proj.weight.dtype)
        if valid_mask is not None:
            delta = delta * valid_mask.unsqueeze(-1).to(delta.dtype)
        return slot0_embed + delta.to(slot0_embed.dtype)


class SlotEmbedOnlyInference(nn.Module):
    """Learned RMS-scaled slot vectors on proposal slots `1..B-1`."""

    def __init__(
        self,
        hidden_size: int,
        block_size: int = 8,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.block_size = int(block_size)
        self.slot_embed = nn.Parameter(
            torch.zeros((self.hidden_size, self.block_size - 1), dtype=dtype)
        )

    def forward(self, blocks: torch.Tensor) -> torch.Tensor:
        anchor_rms = (
            blocks[:, :1, :]
            .float()
            .square()
            .mean(-1, keepdim=True)
            .clamp_min(1e-6)
            .sqrt()
        )
        slot_delta = anchor_rms * self.slot_embed.transpose(0, 1).float().unsqueeze(0)
        return torch.cat(
            (
                blocks[:, :1, :],
                (blocks[:, 1:, :].float() + slot_delta).to(blocks.dtype),
            ),
            dim=1,
        )


class ContextAwareSlotInitInference(nn.Module):
    """Context-conditioned low-rank slot `1..B-1` priors from `[E(x_a); h(a - 1)]`."""

    def __init__(
        self,
        hidden_size: int,
        block_size: int = 8,
        *,
        rank: int = 512,
        rms_norm_eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.block_size = int(block_size)
        self.rank = int(rank)
        self.enorm = _DSpine2RMSNorm(self.hidden_size, eps=rms_norm_eps, dtype=dtype)
        self.hnorm = _DSpine2RMSNorm(self.hidden_size, eps=rms_norm_eps, dtype=dtype)
        self.down = nn.Linear(
            self.hidden_size * 2,
            (self.block_size - 1) * self.rank,
            bias=False,
            dtype=dtype,
        )
        self.up = nn.ModuleList(
            [
                nn.Linear(self.rank, self.hidden_size, bias=False, dtype=dtype)
                for _ in range(self.block_size - 1)
            ]
        )
        self._up_bmm: Optional[torch.Tensor] = None

    def invalidate_caches(self) -> None:
        self._up_bmm = None

    def _get_up_bmm(self) -> torch.Tensor:
        if self._up_bmm is None:
            self._up_bmm = torch.stack(
                [u.weight.t() for u in self.up], dim=0
            ).contiguous()
        return self._up_bmm

    def forward(
        self,
        blocks: torch.Tensor,
        raw_slot0_embed: torch.Tensor,
        anchor_prev_hidden: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz = blocks.shape[0]
        anchor_rms = (
            raw_slot0_embed.float()
            .square()
            .mean(-1, keepdim=True)
            .clamp_min(1e-6)
            .sqrt()
        )
        w_dtype = self.down.weight.dtype
        e = _fp32_rms_norm(
            raw_slot0_embed.to(w_dtype), self.enorm.weight, self.enorm.eps
        )
        h = _fp32_rms_norm(
            anchor_prev_hidden.to(w_dtype), self.hnorm.weight, self.hnorm.eps
        )
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        eh = torch.cat((e, h), dim=-1)
        latents = (
            F.silu(self.down(eh).float())
            .to(w_dtype)
            .view(bsz, self.block_size - 1, self.rank)
        )
        up_bmm = self._get_up_bmm()
        deltas = torch.bmm(latents.transpose(0, 1), up_bmm).transpose(0, 1).float()
        slot_prior = anchor_rms.unsqueeze(1) * deltas
        return torch.cat(
            (
                blocks[:, :1, :],
                (blocks[:, 1:, :].float() + slot_prior).to(blocks.dtype),
            ),
            dim=1,
        )


class MultiLayerHiddenFusionInference(nn.Module):
    """Gated fusion of Target `[L21, L37, L38, L39]` auxiliary states into `L40`."""

    def __init__(
        self,
        hidden_size: int,
        *,
        num_aux_layers: int = 4,
        rank: int = 1024,
        rms_norm_eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_aux_layers = int(num_aux_layers)
        self.rank = int(rank)
        self.l40_norm = _DSpine2RMSNorm(self.hidden_size, eps=rms_norm_eps, dtype=dtype)
        self.aux_norms = nn.ModuleList(
            [
                _DSpine2RMSNorm(self.hidden_size, eps=rms_norm_eps, dtype=dtype)
                for _ in range(self.num_aux_layers)
            ]
        )
        self.down = nn.Linear(
            self.num_aux_layers * self.hidden_size,
            self.rank,
            bias=False,
            dtype=dtype,
        )
        self.gate = nn.Linear(self.hidden_size, self.rank, bias=True, dtype=dtype)
        self.up = nn.Linear(self.rank, self.hidden_size, bias=False, dtype=dtype)
        self._fast_fp8_down_cache = None

    def invalidate_caches(self) -> None:
        self._fast_fp8_down_cache = None

    def forward(self, h_l40: torch.Tensor, aux_hidden: torch.Tensor) -> torch.Tensor:
        if h_l40.is_cuda and self.num_aux_layers == 4 and fast_kernels_enabled():
            return fused_multi_layer_hidden_fusion_forward(self, h_l40, aux_hidden)
        aux_cat = torch.cat(
            [
                self.aux_norms[i](aux_hidden[..., i, :].to(h_l40.dtype))
                for i in range(self.num_aux_layers)
            ],
            dim=-1,
        )
        w_dtype = self.down.weight.dtype
        a_lat = F.silu(self.down(aux_cat.to(w_dtype)).float())
        g = torch.sigmoid(self.gate(self.l40_norm(h_l40).to(w_dtype)).float())
        delta = self.up((a_lat * g).to(self.up.weight.dtype)).float()
        return (h_l40.float() + delta).to(h_l40.dtype)


def lift_delta_to_streams(
    streams: torch.Tensor,
    pre_mix: torch.Tensor,
    delta_full: torch.Tensor,
) -> torch.Tensor:
    """Lift collapsed-hidden residual `delta_full` into 4-stream `mHC` so collapse matches exactly."""
    delta_flat = delta_full.reshape(-1, streams.shape[-1]).float()
    denom = pre_mix.float().sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return (streams.float() + (delta_flat / denom).unsqueeze(1)).to(streams.dtype)


class DeepseekV4DSpine2FP32Controls(nn.Module):
    """FP32 scalar/vector controls for Spine & Tail (compatible with `[16, ...]` or folded 1D checkpoints)."""

    def __init__(self, num_hops: int = 2, spine_dim: int = 512, pad: int = 16) -> None:
        super().__init__()
        self.num_hops = int(num_hops)
        self.spine_dim = int(spine_dim)
        self.pad = int(pad)
        self.read_res_scales = nn.Parameter(
            torch.full((self.pad, self.num_hops), 0.25, dtype=torch.float32)
        )
        self.raw_inv_temp = nn.Parameter(
            torch.full((self.pad, self.num_hops), -1.897, dtype=torch.float32)
        )
        self.write_scales = nn.Parameter(
            torch.full((self.pad, self.num_hops), 0.10, dtype=torch.float32)
        )
        self.rec_gate_biases = nn.Parameter(
            torch.zeros(
                (self.pad, max(1, self.num_hops - 1), self.spine_dim),
                dtype=torch.float32,
            )
        )
        self.tail_scales = nn.Parameter(
            torch.full((self.pad, 3), 0.10, dtype=torch.float32)
        )

    @staticmethod
    def _collapse_pad(param: torch.Tensor, expected_ndim: int) -> torch.Tensor:
        t = param.float()
        if t.ndim == expected_ndim + 1:
            return t.mean(dim=0)
        return t

    def resolved(self) -> Dict[str, torch.Tensor]:
        return {
            "read_res_scales": self._collapse_pad(self.read_res_scales, 1).contiguous(),
            "raw_inv_temp": self._collapse_pad(self.raw_inv_temp, 1).contiguous(),
            "write_scales": self._collapse_pad(self.write_scales, 1).contiguous(),
            "rec_gate_biases": self._collapse_pad(self.rec_gate_biases, 2)
            .reshape(-1)
            .contiguous(),
            "tail_scales": self._collapse_pad(self.tail_scales, 1).contiguous(),
        }


class DeepseekV4DSpine2BridgeModule(nn.Module):
    """Finalized 3-Pillar DeepSeek-V4.1 DSpine2 Pre-MoE 2-Hop Spine + Single-Vocab `E` 1-Hop Tail."""

    def __init__(
        self,
        hidden_size: int = 5120,
        vocab_size: int = 129280,
        *,
        block_size: int = 8,
        num_hops: int = 2,
        core_k: int = 8192,
        top_m: int = 16,
        translator_rank: int = 512,
        spine_dim: int = 512,
        spine_heads: int = 8,
        tail_intermediate_size: int = 5120,
        protect_slot0: bool = True,
        tail_protect_slot0: bool = True,
        rms_norm_eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.block_size = int(block_size)
        self.num_hops = int(num_hops)
        self.core_k = int(core_k)
        self.top_m = int(top_m)
        self.translator_rank = int(translator_rank)
        self.spine_dim = int(spine_dim)
        self.spine_heads = int(spine_heads)
        self.spine_head_dim = self.spine_dim // self.spine_heads
        self.tail_intermediate_size = int(tail_intermediate_size)
        self.protect_slot0 = bool(protect_slot0)
        self.tail_protect_slot0 = bool(tail_protect_slot0)
        self.eps = float(rms_norm_eps)

        self.register_buffer(
            "core_ids",
            torch.arange(self.core_k, dtype=torch.int64),
            persistent=True,
        )
        self.register_buffer(
            "alibi_slopes_1d",
            build_alibi_slopes(self.spine_heads),
            persistent=False,
        )

        self.fp32_controls = DeepseekV4DSpine2FP32Controls(
            num_hops=self.num_hops,
            spine_dim=self.spine_dim,
        )

        # Pillar 2: Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine
        self.read_norms = nn.ModuleList(
            [
                _DSpine2RMSNorm(self.hidden_size, eps=self.eps, dtype=dtype)
                for _ in range(self.num_hops)
            ]
        )
        self.read_down = nn.ModuleList(
            [
                nn.Linear(
                    self.hidden_size, self.translator_rank, bias=False, dtype=dtype
                )
                for _ in range(self.num_hops)
            ]
        )
        self.read_gate = nn.ModuleList(
            [
                nn.Linear(
                    self.hidden_size, self.translator_rank, bias=False, dtype=dtype
                )
                for _ in range(self.num_hops)
            ]
        )
        self.read_up = nn.ModuleList(
            [
                nn.Linear(
                    self.translator_rank, self.hidden_size, bias=False, dtype=dtype
                )
                for _ in range(self.num_hops)
            ]
        )
        self.emb_norms = nn.ModuleList(
            [
                _DSpine2RMSNorm(self.hidden_size, eps=self.eps, dtype=dtype)
                for _ in range(self.num_hops)
            ]
        )
        self.state_norms = nn.ModuleList(
            [
                _DSpine2RMSNorm(self.hidden_size, eps=self.eps, dtype=dtype)
                for _ in range(self.num_hops)
            ]
        )
        self.spine_pfx_q = nn.Linear(
            self.hidden_size, self.spine_dim, bias=False, dtype=dtype
        )
        self.spine_pfx_k = nn.Linear(
            self.hidden_size, self.spine_dim, bias=False, dtype=dtype
        )
        self.spine_pfx_v = nn.Linear(
            self.hidden_size, self.spine_dim, bias=False, dtype=dtype
        )
        self.write_projs = nn.ModuleList(
            [
                nn.Linear(self.spine_dim, self.hidden_size, bias=False, dtype=dtype)
                for _ in range(self.num_hops)
            ]
        )

        # Pillar 3: Single-Vocab E 1-Hop SwiGLU Tail Corrector
        self.tail_h_norm = _DSpine2RMSNorm(self.hidden_size, eps=self.eps, dtype=dtype)
        self.tail_embed_norm = _DSpine2RMSNorm(
            self.hidden_size, eps=self.eps, dtype=dtype
        )
        self.tail_gate_proj = nn.Linear(
            self.hidden_size * 2,
            self.tail_intermediate_size,
            bias=False,
            dtype=dtype,
        )
        self.tail_up_proj = nn.Linear(
            self.hidden_size * 2,
            self.tail_intermediate_size,
            bias=False,
            dtype=dtype,
        )
        self.tail_down_proj = nn.Linear(
            self.tail_intermediate_size,
            self.hidden_size,
            bias=False,
            dtype=dtype,
        )

        self._resolved_controls_cache: Optional[Dict[str, torch.Tensor]] = None
        self._fast_qsp_bundle: Optional[dict] = None
        self._last_u_state_ref: Optional[torch.Tensor] = None

    def invalidate_caches(self) -> None:
        self._resolved_controls_cache = None
        self._fast_qsp_bundle = None
        self._last_u_state_ref = None

    def _controls(self) -> Dict[str, torch.Tensor]:
        if self._resolved_controls_cache is None:
            self._resolved_controls_cache = self.fp32_controls.resolved()
        return self._resolved_controls_cache

    @property
    def read_res_scales_1d(self) -> torch.Tensor:
        return self._controls()["read_res_scales"]

    @property
    def raw_inv_temp_1d(self) -> torch.Tensor:
        return self._controls()["raw_inv_temp"]

    @property
    def write_scales_1d(self) -> torch.Tensor:
        return self._controls()["write_scales"]

    @property
    def rec_gate_bias_1d(self) -> torch.Tensor:
        return self._controls()["rec_gate_biases"]

    @property
    def tail_scales_1d(self) -> torch.Tensor:
        return self._controls()["tail_scales"]

    def forward_hop_reference(
        self,
        h_pre_3d: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        hop: int,
        *,
        full_embed_weight: torch.Tensor,
        full_lm_head_weight: torch.Tensor,
        u_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact PyTorch reference of one Pre-MoE Top-16 Sharp Soft-Token Spine hop.

        Returns `(h_post_3d [bs, B, H], u_next [bs, B, spine_dim] fp32)`.
        """
        bs, b_slots, hidden = h_pre_3d.shape
        ctrls = self._controls()
        core_ids = self.core_ids.to(device=h_pre_3d.device, dtype=torch.long)
        emb_core = full_embed_weight.index_select(0, core_ids)
        lm_core = full_lm_head_weight.index_select(0, core_ids)

        # 1. Layer-to-lexical SwiGLU translator on sender slots 0..B-2
        h_snd = h_pre_3d[:, :-1, :]
        hn_s = self.read_norms[hop](h_snd)
        w_dtype = self.read_gate[hop].weight.dtype
        g = self.read_gate[hop](hn_s.to(w_dtype)).float()
        d = self.read_down[hop](hn_s.to(w_dtype)).float()
        act = (F.silu(g) * d).to(w_dtype)
        up_out = self.read_up[hop](act)
        res_scale = ctrls["read_res_scales"][hop]
        h_q = (hn_s.float() + res_scale * up_out.float()).to(h_pre_3d.dtype)

        # 2. Core-8192 shortlist projection + Top-16 sharp softmax expectation
        logits_core = F.linear(h_q.to(lm_core.dtype), lm_core)
        top_m = min(self.top_m, logits_core.shape[-1])
        top_vals, top_idx = logits_core.topk(top_m, dim=-1)
        beta = 0.5 + 11.5 * torch.sigmoid(ctrls["raw_inv_temp"][hop])
        p_top = torch.softmax(top_vals.float() * beta, dim=-1).to(emb_core.dtype)
        gathered_emb = emb_core[top_idx]  # [bs, B-1, top_m, H]
        e_pred = (
            (p_top.unsqueeze(-1).float() * gathered_emb.float())
            .sum(dim=-2)
            .to(h_pre_3d.dtype)
        )

        safe_anc = anchor_token_ids.to(torch.long).clamp(
            0, full_embed_weight.shape[0] - 1
        )
        e_slot0 = (
            F.embedding(safe_anc, full_embed_weight).to(h_pre_3d.dtype).unsqueeze(1)
        )
        e_in = torch.cat((e_slot0, e_pred), dim=1)
        en = self.emb_norms[hop](e_in)

        # 3. Shared 8-head causal ALiBi prefix attention + gated recurrence
        sn = self.state_norms[hop](h_pre_3d)
        sp_dtype = self.spine_pfx_q.weight.dtype
        q = (
            self.spine_pfx_q(sn.to(sp_dtype))
            .view(bs, b_slots, self.spine_heads, self.spine_head_dim)
            .transpose(1, 2)
            .float()
        )
        k = (
            self.spine_pfx_k(en.to(sp_dtype))
            .view(bs, b_slots, self.spine_heads, self.spine_head_dim)
            .transpose(1, 2)
            .float()
        )
        v = (
            self.spine_pfx_v(en.to(sp_dtype))
            .view(bs, b_slots, self.spine_heads, self.spine_head_dim)
            .transpose(1, 2)
            .float()
        )
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.spine_head_dim**-0.5)
        idx = torch.arange(b_slots, device=h_pre_3d.device)
        dist = idx[:, None] - idx[None, :]
        causal = dist >= 0
        slopes = self.alibi_slopes_1d.to(device=h_pre_3d.device, dtype=torch.float32)
        alibi = -slopes.view(1, self.spine_heads, 1, 1) * dist.clamp_min(
            0
        ).float().view(1, 1, b_slots, b_slots)
        scores = scores + alibi
        scores = scores.masked_fill(~causal.view(1, 1, b_slots, b_slots), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        msg = torch.matmul(attn, v).transpose(1, 2).reshape(bs, b_slots, self.spine_dim)

        if hop >= 1:
            if u_prev is None:
                u_prev = self._last_u_state_ref
            if u_prev is None:
                raise ValueError("Spine hop >= 1 requires u_prev from hop 0.")
            rg = torch.sigmoid(ctrls["rec_gate_biases"]).view(1, 1, self.spine_dim)
            u_next = rg * u_prev.float() + msg
        else:
            u_next = msg
        self._last_u_state_ref = u_next

        # 4. RMS-scaled write on proposal slots 1..B-1 (Slot 0 protected)
        if self.protect_slot0:
            u_write = u_next[:, 1:, :].to(self.write_projs[hop].weight.dtype)
            w_out = self.write_projs[hop](u_write).float()
            rms_h = (
                h_pre_3d[:, 1:, :]
                .float()
                .square()
                .mean(dim=-1, keepdim=True)
                .clamp_min(1e-6)
                .sqrt()
            )
            delta_bf16 = (rms_h * ctrls["write_scales"][hop] * w_out).to(h_pre_3d.dtype)
            h_tail = (h_pre_3d[:, 1:, :].float() + delta_bf16.float()).to(
                h_pre_3d.dtype
            )
            h_post = torch.cat((h_pre_3d[:, :1, :], h_tail), dim=1)
        else:
            w_out = self.write_projs[hop](
                u_next.to(self.write_projs[hop].weight.dtype)
            ).float()
            rms_h = (
                h_pre_3d.float()
                .square()
                .mean(dim=-1, keepdim=True)
                .clamp_min(1e-6)
                .sqrt()
            )
            delta_bf16 = (rms_h * ctrls["write_scales"][hop] * w_out).to(h_pre_3d.dtype)
            h_post = (h_pre_3d.float() + delta_bf16.float()).to(h_pre_3d.dtype)
        return h_post, u_next

    def forward_hop(
        self,
        h_pre_3d: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        hop: int,
        *,
        full_embed_weight: torch.Tensor,
        full_lm_head_weight: torch.Tensor,
        streams: Optional[torch.Tensor] = None,
        pre_mix: Optional[torch.Tensor] = None,
        next_norm: Optional[nn.Module] = None,
        return_next_norm: bool = False,
    ):
        if h_pre_3d.is_cuda and fast_kernels_enabled():
            return fused_dsv4_qsp_spine_hop(
                self,
                h_pre_3d,
                anchor_token_ids,
                hop,
                full_embed_weight=full_embed_weight,
                full_lm_head_weight=full_lm_head_weight,
                streams=streams,
                pre_mix=pre_mix,
                next_norm=next_norm,
                return_next_norm=return_next_norm,
            )
        h_post, _ = self.forward_hop_reference(
            h_pre_3d,
            anchor_token_ids,
            hop,
            full_embed_weight=full_embed_weight,
            full_lm_head_weight=full_lm_head_weight,
        )
        if streams is not None and pre_mix is not None:
            delta = h_post.float() - h_pre_3d.float()
            out_s = lift_delta_to_streams(streams, pre_mix, delta)
            return (out_s, None) if return_next_norm else out_s
        return (h_post, None) if return_next_norm else h_post

    def forward_tail_parallel_reference(
        self,
        h_base_3d: torch.Tensor,
        prev_token_ids: torch.Tensor,
        *,
        full_embed_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Parallel teacher-forced reference of Single-Vocab `E` `1-Hop` SwiGLU Tail.

        `h_base_3d`: `[bs, B, H]` (already post-`stage2.norm`).
        `prev_token_ids`: `[bs, B - 1]` int64 (`[y_0, y_1, ..., y_{B-2}]` feeding slots `1..B-1`).
        Returns `h_corr_3d [bs, B, H]`.
        """
        ctrls = self._controls()
        h_slots = h_base_3d[:, 1:, :]
        rms_base = (
            h_slots.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
        )
        hn = self.tail_h_norm(h_slots)
        safe_prev = prev_token_ids.to(torch.long).clamp(
            0, full_embed_weight.shape[0] - 1
        )
        e_prev = F.embedding(safe_prev, full_embed_weight).to(h_base_3d.dtype)
        en = self.tail_embed_norm(e_prev)

        w_dtype = self.tail_gate_proj.weight.dtype
        he = torch.cat((hn.to(w_dtype), en.to(w_dtype)), dim=-1)
        g = self.tail_gate_proj(he).float()
        u = self.tail_up_proj(he).float()
        act = (F.silu(g) * u).to(self.tail_down_proj.weight.dtype)
        down_out = self.tail_down_proj(act).float()

        ts1 = ctrls["tail_scales"][1]
        m = (h_slots.float() + ts1 * down_out).to(h_base_3d.dtype)
        rms_corr = m.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
        h_corr_tail = (m.float() * (rms_base / rms_corr)).to(h_base_3d.dtype)
        return torch.cat((h_base_3d[:, :1, :], h_corr_tail), dim=1)

    def walk_tail_reference(
        self,
        h_base_3d: torch.Tensor,
        p1_cands: torch.Tensor,
        s0_cands: torch.Tensor,
        s0_vals: torch.Tensor,
        *,
        full_embed_weight: torch.Tensor,
        full_lm_head_weight: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive 7-step hoisted Single-Vocab `E` `1-Hop` SwiGLU Tail walk (CPU/GPU reference).

        Returns `(draft_tokens [bs, B], topk_scores [bs, B, K] fp32)`.
        """
        bs, b_slots, hidden = h_base_3d.shape
        k_cand = p1_cands.shape[-1]
        ctrls = self._controls()
        ts1 = ctrls["tail_scales"][1]
        w_dtype = self.tail_gate_proj.weight.dtype

        out_toks = torch.empty((bs, b_slots), dtype=torch.long, device=h_base_3d.device)
        out_scores = torch.empty(
            (bs, b_slots, k_cand), dtype=torch.float32, device=h_base_3d.device
        )

        # Slot 0: direct Pass-1 selection (tail_protect_slot0 = True)
        out_scores[:, 0, :] = s0_vals.float()
        y_prev = s0_cands[:, 0]
        out_toks[:, 0] = y_prev

        # Hoist `h_base[:, 1:]` projections across all 7 proposal slots once
        h_slots = h_base_3d[:, 1:, :]
        rms_base = (
            h_slots.float().square().mean(dim=-1).clamp_min(1e-8).sqrt()
        )  # [bs, B-1]
        hn = self.tail_h_norm(h_slots).to(w_dtype)
        w_gate_h = self.tail_gate_proj.weight[:, :hidden]
        w_gate_e = self.tail_gate_proj.weight[:, hidden:]
        w_up_h = self.tail_up_proj.weight[:, :hidden]
        w_up_e = self.tail_up_proj.weight[:, hidden:]

        g_h_all = F.linear(hn, w_gate_h)
        u_h_all = F.linear(hn, w_up_h)

        for j in range(1, b_slots):
            safe_prev = y_prev.to(torch.long).clamp(0, full_embed_weight.shape[0] - 1)
            e_prev = F.embedding(safe_prev, full_embed_weight).to(h_base_3d.dtype)
            en = self.tail_embed_norm(e_prev).to(w_dtype)
            g = (g_h_all[:, j - 1, :].float() + F.linear(en, w_gate_e).float()).to(
                w_dtype
            )
            u = (u_h_all[:, j - 1, :].float() + F.linear(en, w_up_e).float()).to(
                w_dtype
            )
            act = (F.silu(g.float()) * u.float()).to(self.tail_down_proj.weight.dtype)
            down_out = self.tail_down_proj(act).float()

            m = (h_base_3d[:, j, :].float() + ts1 * down_out).to(h_base_3d.dtype)
            rms_corr = m.float().square().mean(dim=-1).clamp_min(1e-8).sqrt()
            h_corr = (m.float() * (rms_base[:, j - 1] / rms_corr).unsqueeze(-1)).to(
                h_base_3d.dtype
            )

            cand_j = p1_cands[:, j - 1, :]  # [bs, K]
            w_cand = full_lm_head_weight[cand_j]  # [bs, K, H]
            scores_j = (w_cand.float() * h_corr.float().unsqueeze(1)).sum(dim=-1)
            out_scores[:, j, :] = scores_j
            best_pos = scores_j.argmax(dim=-1, keepdim=True)
            y_prev = cand_j.gather(-1, best_pos).squeeze(-1)
            out_toks[:, j] = y_prev

        return out_toks, out_scores


def union_l32_l36_indices_gpu(
    l36: torch.Tensor, l32: torch.Tensor, target_k: int
) -> torch.Tensor:
    """Order-preserving GPU union of `L36` slots followed by novel `L32` slots up to `target_k`."""
    base_k = l36.shape[-1]
    out_k = int(target_k)
    if out_k <= base_k:
        return l36[:, :out_k].to(torch.int32)
    if (
        l36.is_cuda
        and base_k == 512
        and l32.shape[-1] == 512
        and out_k <= 1024
        and fast_kernels_enabled()
    ):
        return triton_union_l32_l36_indices(l36, l32, out_k)
    extra_k = out_k - base_k
    s36 = torch.sort(l36, dim=-1).values
    pos = torch.searchsorted(s36, l32).clamp(0, max(base_k - 1, 0))
    in_l36 = (s36.gather(1, pos) == l32) & (l32 >= 0)
    l32_novel = torch.where(in_l36 | (l32 < 0), torch.full_like(l32, -1), l32)
    order = (l32_novel < 0).to(torch.int8).argsort(dim=-1, stable=True)
    l32_comp = l32_novel.gather(1, order)
    if extra_k <= l32_comp.shape[-1]:
        l32_take = l32_comp[:, :extra_k]
    else:
        pad = torch.full(
            (l36.shape[0], extra_k - l32_comp.shape[-1]),
            -1,
            dtype=l36.dtype,
            device=l36.device,
        )
        l32_take = torch.cat((l32_comp, pad), dim=-1)
    return torch.cat((l36, l32_take), dim=-1).to(torch.int32)


@dataclass
class DSpine2RuntimeContext:
    """Per-step live references into Target's paged SWA + L20 KV pools and sparse indices."""

    target_pool: object
    target_req_to_token: torch.Tensor
    req_pool_indices: torch.Tensor
    anchor_positions: torch.Tensor
    anchor_prev_hidden: torch.Tensor
    anchor_sparse_slots: torch.Tensor
    causal_block: bool
    block_size: int = 8
    window_size: int = 128
    sparse_topk: int = 768
    draft_swa_kv_pool: Optional[torch.Tensor] = None
    _global_kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    _global_kv_fast_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
    _swa_locs_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    _swa_locs_masked_cache: Optional[torch.Tensor] = None

    def _gather_extra_kv_fast(
        self, slots_2d: torch.Tensor, layer_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bs, k = slots_2d.shape
        slots_c = slots_2d if slots_2d.is_contiguous() else slots_2d.contiguous()
        extra_buf = self.target_pool.get_extra_key_buffer(layer_id)
        layout = (
            "uniform_fp8"
            if getattr(self.target_pool, "uniform_fp8", False)
            else self.target_pool.get_extra_key_layout(layer_id)
        )
        page_size = self.target_pool.get_extra_key_page_size(layer_id)
        glob_kv = triton_dequant_v41_paged_kv(
            extra_buf,
            slots_c,
            page_size,
            layout,
            anchor_positions=self.anchor_positions,
            k_per_req=k,
        ).view(bs, k, KV_HEAD_DIM)
        return glob_kv, slots_c

    def get_global_kv_fast(
        self, stage_id: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del stage_id
        if self._global_kv_fast_cache is None:
            self._global_kv_fast_cache = {}
        cached = self._global_kv_fast_cache.get(GLOBAL_KV_LAYER)
        if cached is None:
            k = min(self.sparse_topk, self.anchor_sparse_slots.shape[1])
            cached = self._gather_extra_kv_fast(
                self.anchor_sparse_slots[:, :k], GLOBAL_KV_LAYER
            )
            self._global_kv_fast_cache[GLOBAL_KV_LAYER] = cached
        return cached

    def resolve_swa_locs_masked_2d(self, swa_pool_size: int) -> torch.Tensor:
        if self._swa_locs_masked_cache is not None:
            return self._swa_locs_masked_cache
        self._swa_locs_masked_cache = triton_resolve_swa_locs_masked(
            req_pool_indices=self.req_pool_indices,
            anchor_positions=self.anchor_positions,
            target_req_to_token=self.target_req_to_token,
            target_pool=self.target_pool,
            swa_pool_size=swa_pool_size,
            window_size=self.window_size,
        )
        return self._swa_locs_masked_cache

    def get_global_kv(self, stage_id: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        del stage_id
        if self._global_kv_cache is not None:
            return self._global_kv_cache
        k = min(self.sparse_topk, self.anchor_sparse_slots.shape[1])
        slots_2d = self.anchor_sparse_slots[:, :k]
        bs, k_eff = slots_2d.shape
        extra_buf = self.target_pool.get_extra_key_buffer(GLOBAL_KV_LAYER)
        if extra_buf.is_cuda and fast_kernels_enabled():
            glob_kv, slots_c = self._gather_extra_kv_fast(slots_2d, GLOBAL_KV_LAYER)
            glob_visible = (self.anchor_positions > 0)[:, None] & (slots_c >= 0)
            self._global_kv_cache = (glob_kv, glob_visible)
            return self._global_kv_cache
        glob_slots = slots_2d.to(torch.long)
        glob_visible = (self.anchor_positions > 0)[:, None] & (glob_slots >= 0)
        safe_slots = glob_slots.clamp_min(0).reshape(-1)
        layout = (
            "uniform_fp8"
            if getattr(self.target_pool, "uniform_fp8", False)
            else self.target_pool.get_extra_key_layout(GLOBAL_KV_LAYER)
        )
        page_size = self.target_pool.get_extra_key_page_size(GLOBAL_KV_LAYER)
        glob_kv = dequantize_v41_paged_kv(extra_buf, safe_slots, page_size, layout)
        glob_kv = glob_kv.view(bs, k_eff, KV_HEAD_DIM) * glob_visible.unsqueeze(-1).to(
            glob_kv.dtype
        )
        self._global_kv_cache = (glob_kv, glob_visible)
        return self._global_kv_cache

    def _resolve_swa_locs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._swa_locs_cache is not None:
            return self._swa_locs_cache
        bs = self.req_pool_indices.shape[0]
        w = self.window_size
        device = self.anchor_positions.device
        offsets = torch.arange(-w, 0, device=device, dtype=torch.long)
        win_pos = self.anchor_positions.to(torch.long)[:, None] + offsets[None, :]
        max_pos = self.target_req_to_token.shape[1] - 1
        win_visible = (win_pos >= 0) & (win_pos <= max_pos)
        safe_pos = win_pos.clamp(0, max_pos)
        full_locs = self.target_req_to_token[
            self.req_pool_indices.to(torch.long)[:, None], safe_pos
        ].to(torch.long)
        valid_full = win_visible & (full_locs >= 0)

        target_pool = self.target_pool
        if getattr(target_pool, "request_window", None) is not None:
            rw = target_pool.request_window
            swa_locs = (
                rw.row_loc(
                    self.req_pool_indices.to(torch.long)[:, None].expand(bs, w),
                    safe_pos,
                )
                .reshape(-1)
                .to(torch.long)
            )
            valid_swa = valid_full.reshape(-1)
        else:
            swa_locs = target_pool.translate_loc_from_full_to_swa(
                full_locs.clamp_min(0).reshape(-1)
            ).to(torch.long)
            valid_swa = valid_full.reshape(-1) & (swa_locs >= 0)
        self._swa_locs_cache = (swa_locs, valid_swa)
        return self._swa_locs_cache

    def get_window_kv(self, stage_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        bs = self.req_pool_indices.shape[0]
        w = self.window_size
        swa_locs, valid_swa = self._resolve_swa_locs()
        win_mask = valid_swa.view(bs, w)

        if self.draft_swa_kv_pool is not None:
            safe_locs = swa_locs.clamp(0, self.draft_swa_kv_pool.shape[1] - 1)
            win_kv = (
                self.draft_swa_kv_pool[stage_id]
                .index_select(0, safe_locs)
                .view(bs, w, KV_HEAD_DIM)
            )
            win_kv = win_kv * win_mask.unsqueeze(-1).to(win_kv.dtype)
            return win_kv, win_mask

        target_pool = self.target_pool
        target_layer_id = WINDOW_KV_LAYERS[stage_id]
        if getattr(target_pool, "request_window", None) is not None:
            buf = target_pool.request_window.state.kv_buffer[
                target_pool._swa_local_layer_id(target_layer_id)
            ]
        else:
            buf = target_pool.get_swa_raw_buffer(target_layer_id)

        layout = (
            "uniform_fp8"
            if getattr(target_pool, "uniform_fp8", False)
            else target_pool.get_swa_key_layout()
        )
        page_size = target_pool.get_swa_key_page_size()
        if buf.is_cuda and fast_kernels_enabled():
            win_kv = triton_dequant_v41_paged_kv(
                buf, swa_locs, page_size, layout, valid_mask=valid_swa
            ).view(bs, w, KV_HEAD_DIM)
            return win_kv, win_mask
        win_kv = dequantize_v41_paged_kv(buf, swa_locs.clamp_min(0), page_size, layout)
        win_kv = win_kv.view(bs, w, KV_HEAD_DIM) * win_mask.unsqueeze(-1).to(
            win_kv.dtype
        )
        return win_kv, win_mask


def attend_shared_kv_online(
    query: torch.Tensor,
    win_kv: torch.Tensor,
    win_visible: torch.Tensor,
    glob_kv: torch.Tensor,
    glob_visible: torch.Tensor,
    draft_kv: torch.Tensor,
    sinks: torch.Tensor,
    *,
    block_size: int,
    causal_block: bool,
) -> torch.Tensor:
    """Reference MQA attention over `[Win_128 | Global_K | Block_B | Sink_1]`."""
    bs, win_w, channels = win_kv.shape
    glob_w = glob_kv.shape[1]
    heads = query.shape[1]
    block_kv = draft_kv.view(bs, block_size, channels)
    total_keys = win_w + glob_w + block_size

    keys = torch.cat(
        (win_kv.to(query.dtype), glob_kv.to(query.dtype), block_kv.to(query.dtype)),
        dim=1,
    )
    q_flat = query.view(bs, block_size * heads, channels)
    scores = torch.bmm(q_flat, keys.transpose(1, 2)).float()
    scores = scores.view(bs, block_size, heads, total_keys).transpose(1, 2) * (
        channels**-0.5
    )

    win_scores = scores[..., :win_w].masked_fill(
        ~win_visible.view(bs, 1, 1, win_w), float("-inf")
    )
    glob_scores = scores[..., win_w : win_w + glob_w].masked_fill(
        ~glob_visible.view(bs, 1, 1, glob_w), float("-inf")
    )
    block_scores = scores[..., win_w + glob_w :]
    if causal_block:
        causal_mask = torch.triu(
            torch.ones((block_size, block_size), dtype=torch.bool, device=query.device),
            diagonal=1,
        )
        block_scores = block_scores.masked_fill(
            causal_mask.view(1, 1, block_size, block_size), float("-inf")
        )
    sink_scores = (
        sinks[:heads].float().view(1, heads, 1, 1).expand(bs, -1, block_size, -1)
    )
    probs = torch.cat(
        (win_scores, glob_scores, block_scores, sink_scores), dim=-1
    ).softmax(dim=-1)

    p_flat = (
        probs[..., :-1]
        .transpose(1, 2)
        .reshape(bs, block_size * heads, total_keys)
        .to(keys.dtype)
    )
    out = torch.bmm(p_flat, keys).view(bs * block_size, heads, channels)
    return out.to(query.dtype)


class DeepseekV4DSpine2DraftSampler:
    """In-graph Draft Decode CUDA Graph tail running Pass-1 Top-1024 + 7-step Tail walk."""

    def __init__(
        self,
        *,
        model: nn.Module,
        gamma: int,
        max_bs: int,
        topk_cand: int,
        device: torch.device,
        noise_key: int,
        tp_sync=None,
    ) -> None:
        self.model = model
        self.gamma = int(gamma)
        self.max_bs = int(max_bs)
        self.topk_cand = int(topk_cand)
        self.device = device
        self.noise_key = int(noise_key)
        self.tp_sync = tp_sync
        self.noise_offset = torch.zeros((1,), dtype=torch.int64, device=device)

        self.out = torch.zeros(
            (self.max_bs * self.gamma,), dtype=torch.int64, device=device
        )
        self.verify_ids = torch.zeros(
            (self.max_bs, self.gamma + 1), dtype=torch.int64, device=device
        )
        self.topk_ids = torch.zeros(
            (self.max_bs, self.gamma, self.topk_cand),
            dtype=torch.int64,
            device=device,
        )
        self.topk_logits = torch.full(
            (self.max_bs, self.gamma, self.topk_cand),
            -1.0e4,
            dtype=torch.float32,
            device=device,
        )
        self.step_temperatures = torch.zeros(
            (self.max_bs,), dtype=torch.float32, device=device
        )
        self.greedy_mask = torch.ones((self.max_bs,), dtype=torch.bool, device=device)
        self._staged_bs = 0

    def stage_sampling_params(self, *, bs: int, sampling_info) -> None:
        if sampling_info is None or getattr(sampling_info, "is_all_greedy", False):
            self.step_temperatures[:bs].zero_()
            self.greedy_mask[:bs].fill_(True)
        else:
            temps = sampling_info.temperatures[:bs].reshape(-1).to(torch.float32)
            g_mask = temps < 1.0e-5
            self.greedy_mask[:bs].copy_(g_mask)
            self.step_temperatures[:bs].copy_(
                torch.where(g_mask, torch.zeros_like(temps), temps)
            )
        if self._staged_bs > bs:
            self.step_temperatures[bs : self._staged_bs].zero_()
            self.greedy_mask[bs : self._staged_bs].fill_(True)
        self._staged_bs = int(bs)

    def __call__(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> None:
        bs = int(hidden_states.shape[0]) // self.gamma
        if bs <= 0:
            return
        anchor_ids = input_ids.view(bs, self.gamma)[:, 0]
        out_draft = self.out[: bs * self.gamma].view(bs, self.gamma)
        out_verify = self.verify_ids[:bs]
        self.model.sample_dspine2_tokens_in_graph(
            hidden_states=hidden_states,
            anchor_ids=anchor_ids,
            bs=bs,
            out_draft_tokens=out_draft,
            out_verify_ids=out_verify,
            step_temperatures=self.step_temperatures[:bs],
            noise_key=self.noise_key,
            noise_offset=self.noise_offset,
            out_topk_ids=self.topk_ids[:bs],
            out_topk_logits=self.topk_logits[:bs],
        )
        if self.tp_sync is not None:
            from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

            if self.tp_sync.enabled(SpecTpSyncSite.DSPARK_DRAFT):
                self.tp_sync.sync(SpecTpSyncSite.DSPARK_DRAFT, out_draft)
                out_verify[:, 1:].copy_(out_draft)


__all__ = [
    "AUX_INDEX_LAYER",
    "ContextAwareSlotInitInference",
    "DSpine2RuntimeContext",
    "DeepseekV4DSpine2BridgeModule",
    "DeepseekV4DSpine2DraftSampler",
    "DeepseekV4DSpine2FP32Controls",
    "GLOBAL_KV_LAYER",
    "INDEX_LAYER",
    "KV_HEAD_DIM",
    "MTPFusionSlot0",
    "MultiLayerHiddenFusionInference",
    "SlotEmbedOnlyInference",
    "WINDOW_KV_LAYERS",
    "_DSpine2RMSNorm",
    "apply_rope_complex_2d",
    "attend_shared_kv_online",
    "build_alibi_slopes",
    "execute_fused_dsv4_tail_walk",
    "fast_kernels_enabled",
    "lift_delta_to_streams",
    "project_hybrid_swa_stage",
    "quantize_cache_fp8",
    "union_l32_l36_indices_gpu",
]
