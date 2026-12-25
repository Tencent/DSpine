"""DeepSeek-V4.1 DSpine2 Draft Model (`DeepseekV4DSpine2DraftModel`) for SGLang 1.0.0.

Implements the finalized 3-pillar `DSpine2` parallel drafter (`B = 8`, `0 B/tok` persistent
draft KV) with native `MXFP4 + Block-[32, 32] UE8M0 FP8` execution on `TP = 1..8 / EP = 1..8`:
  1. Pillar 1 (`Shared Target MLA + Hybrid Own-SWA + Slot-0 Entry Fusion`):
     - 3-stage `128E` `MXFP4` routed MoE (`top-8`) + `FP8` shared expert + 4-stream `mHC`,
     - Fused `wq_a + wkv -> wqkv_a` & direct `TP=8` `FP8` `wo_a` without BF16 dequantization,
     - `triton_fused_kv_norm_rope_fp8` + `triton_shared_kv_flash_mqa_fused` over Target
       `L37..L39` SWA-128 (+ Own-SWA residual), Target `L20` Global-768 (`union_l32_l36`),
       causal Block-8, and `attn_sink`.
  2. Pillar 2 (`Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine`):
     - Injected Post-Attention, Pre-MoE on Stage 1 (`hop=0`) and Stage 2 (`hop=1`),
     - Zero-AllReduce replicated `Core-8192` FP8 shortlist + `Top-16` sharp soft-token gather +
       8-head causal ALiBi recurrence + 4-stream `mHC` lift (`protect_slot0=True`).
  3. Pillar 3 (`Single-Vocab E 1-Hop SwiGLU Tail`):
     - Distributed TP shard-local `tp_local_lm_head_topk_and_hbase` (`Top-1024`, zero full-vocab
       AllGather) + hoisted 7-step `execute_fused_dsv4_tail_walk` inside Draft CUDA Graphs.
"""

from __future__ import annotations

import copy
import logging
import os
from contextlib import nullcontext
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from sglang.kernels.ops.attention.dsv4 import fused_q_norm_rope, fused_rope_inplace
from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config
from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layer_boundary import layer_stack
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe.utils import get_num_fused_shared_experts
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models import deepseek_v4_boundary as hc_boundary
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models.deepseek_common.utils import _is_cuda
from sglang.srt.models.deepseek_v4 import (
    DEEPSEEK_V4_STACKED_PARAMS_MAPPING,
    DeepseekV4CudaDecoderLayer,
    DeepseekV4ForCausalLM,
    DeepseekV4PlatformDecoderLayer,
    MqaAttentionBase,
    _apply_wo_a_bf16_matmul,
    _dequant_fp8_wo_a_streaming,
    hc_head_torch,
    make_hc_head_params,
)
from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDSparkMixin
from sglang.srt.runtime_context import get_parallel

from sglang_dspine.deepseek_v4.config import DeepseekV4DSpine2Config
from sglang_dspine.deepseek_v4.kernels import (
    ensure_qsp_bridge_fp8_bundle,
    execute_fused_dsv4_tail_walk,
    fused_slot0_ctx_init_and_expand,
    quantize_weight_fp8_colmajor,
    fused_mhc_post_combine,
    tp_local_lm_head_topk_and_hbase,
    triton_fused_kv_norm_rope_fp8,
    triton_shared_kv_flash_mqa_fused,
    triton_stage_static_context_direct,
)
from sglang_dspine.deepseek_v4.runtime import (
    ContextAwareSlotInitInference,
    DSpine2RuntimeContext,
    DeepseekV4DSpine2BridgeModule,
    MTPFusionSlot0,
    MultiLayerHiddenFusionInference,
    SlotEmbedOnlyInference,
    _DSpine2RMSNorm,
    attend_shared_kv_online,
    fast_kernels_enabled,
    project_hybrid_swa_stage,
    quantize_cache_fp8,
)

logger = logging.getLogger(__name__)


def _apply_rotary_emb_inplace(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    y = x
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if xc.ndim == 3:
        freqs_cis = freqs_cis.view(xc.size(0), 1, xc.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, xc.size(1), 1, xc.size(-1))
    rot = torch.view_as_real(xc * freqs_cis).flatten(-2)
    y.copy_(rot)
    return y


def _build_dspine2_stage_config(
    config: DeepSeekV4Config, dspine2_cfg: DeepseekV4DSpine2Config
) -> DeepSeekV4Config:
    n_routed = int(getattr(config, "dspark_n_routed_experts", 0) or 0)
    n_active = int(getattr(config, "dspark_num_experts_per_tok", 0) or 0)
    has_vision = int(getattr(config, "vision_n_layers", 0) or 0) > 0
    stage_config = copy.copy(config)
    if n_routed:
        stage_config.n_routed_experts = n_routed
    if n_active:
        stage_config.num_experts_per_tok = n_active
    if has_vision:
        stage_config.vision_n_layers = 0
    stage_config.sliding_window = dspine2_cfg.sliding_window
    return stage_config


class DeepseekV4DSpine2Attention(MqaAttentionBase):
    """Shared Target MLA + Hybrid Own-SWA Draft Attention for DeepSeek-V4.1 DSpine2."""

    def __init__(
        self,
        config: DeepSeekV4Config,
        dspine2_cfg: DeepseekV4DSpine2Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        stage_id: int = 0,
    ) -> None:
        fast_k = dspine2_cfg.use_fp8_fast_kernels and fast_kernels_enabled()
        fuse_qkv = bool(fast_k and _is_cuda)
        tp8_direct_wo_a = bool(
            fast_k
            and _is_cuda
            and (get_parallel().attn_tp_size == int(config.o_groups))
        )
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            compress_ratio=0,
            fuse_wqa_wkv=fuse_qkv,
            wo_a_fp8=False,
            wo_a_keeps_quant_config=tp8_direct_wo_a,
            wo_b_reduce_results=True,
            rope_original_seq_len=0,
        )
        self._tp8_direct_wo_a = tp8_direct_wo_a
        self.stage_id = int(stage_id)
        self.dspine2_cfg = dspine2_cfg
        self.hybrid_swa = dspine2_cfg.hybrid_swa
        self._runtime_ctx: Optional[DSpine2RuntimeContext] = None

        from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis

        scaling = self.rope_scaling or {}
        self.rope_base = config.compress_rope_theta
        self.rope_kwargs = dict(
            dim=self.qk_rope_head_dim,
            seqlen=config.max_position_embeddings,
            original_seq_len=scaling["original_max_position_embeddings"],
            base=self.rope_base,
            factor=scaling.get("factor", 1.0),
            beta_fast=scaling.get("beta_fast", 32),
            beta_slow=scaling.get("beta_slow", 1),
        )
        self.freqs_cis = precompute_freqs_cis(**self.rope_kwargs).to(
            device=self.freqs_cis.device
        )

        if self.hybrid_swa != "none":
            self.swa_in_norm = _DSpine2RMSNorm(
                config.hidden_size, eps=self.eps, dtype=torch.bfloat16
            )
            self.swa_wkv = nn.Linear(
                config.hidden_size, self.head_dim, bias=False, dtype=torch.bfloat16
            )
            self.swa_kv_norm = _DSpine2RMSNorm(
                self.head_dim, eps=self.eps, dtype=torch.bfloat16
            )
            if self.hybrid_swa == "residual":
                self.swa_gate = nn.Parameter(
                    torch.zeros(self.head_dim, dtype=torch.bfloat16)
                )

        self.window_size = int(dspine2_cfg.sliding_window)
        self.attn = RadixAttention(
            self.n_local_heads,
            self.head_dim,
            self.softmax_scale,
            num_kv_heads=1,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.alt_streams = alt_streams

    def kv_proj_only(self, x: torch.Tensor) -> torch.Tensor:
        if self.fuse_wqa_wkv:
            qkv, _ = self.wqkv_a(x)
            return qkv[..., self.q_lora_rank :]
        kv, _ = self.wkv(x)
        return kv

    def project_hybrid_swa_kv(
        self, final_hidden: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        freqs = self.freqs_cis
        if freqs.device != positions.device:
            freqs = freqs.to(device=positions.device)
            self.freqs_cis = freqs
        return project_hybrid_swa_stage(
            final_hidden,
            positions,
            freqs,
            swa_in_norm=self.swa_in_norm,
            swa_wkv=self.swa_wkv,
            swa_kv_norm=self.swa_kv_norm,
            mode=self.hybrid_swa,
            swa_gate=getattr(self, "swa_gate", None),
        ).to(torch.bfloat16)

    def _compute_q_from_raw(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.q_norm(q)
        q, _ = self.wq_b(q)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        if not self.q_head_norm:
            if q_out is not None and q_out.dtype == torch.float8_e4m3fn:
                fused_q_norm_rope(q, q_out, None, self.freqs_cis, positions)
                return q_out
            if _is_cuda and q.is_cuda:
                fused_rope_inplace(
                    q[..., -self.rope_head_dim :],
                    None,
                    self.freqs_cis,
                    positions=positions,
                )
            else:
                _apply_rotary_emb_inplace(
                    q[..., -self.rope_head_dim :], self.freqs_cis[positions]
                )
            if q_out is None:
                return q
            q_out.copy_(q)
            return q_out
        if _is_cuda and q.is_cuda:
            if q_out is None:
                q_out = torch.empty_like(q)
            fused_q_norm_rope(q, q_out, self.eps, self.freqs_cis, positions)
            return q_out
        q = q * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + self.eps).to(
            q.dtype
        )
        _apply_rotary_emb_inplace(
            q[..., -self.rope_head_dim :], self.freqs_cis[positions]
        )
        if q_out is not None:
            q_out.copy_(q)
            return q_out
        return q

    def _compute_q(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.fuse_wqa_wkv:
            qkv, _ = self.wqkv_a(x)
            q = qkv[..., : self.q_lora_rank]
        else:
            q, _ = self.wq_a(x)
        return self._compute_q_from_raw(q, positions, q_out=q_out)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        defer_all_reduce: bool = False,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return torch.zeros_like(hidden_states)

        ctx = self._runtime_ctx
        if ctx is None:
            raise RuntimeError(
                "DeepseekV4DSpine2Attention called without active DSpine2RuntimeContext."
            )
        rd = self.rope_head_dim
        freqs = self.freqs_cis
        if freqs.device != positions.device:
            freqs = freqs.to(device=positions.device)
            self.freqs_cis = freqs

        if self.fuse_wqa_wkv:
            qkv, _ = self.wqkv_a(hidden_states)
            q = self._compute_q_from_raw(qkv[..., : self.q_lora_rank], positions)
            kv_raw = qkv[..., self.q_lora_rank :]
        else:
            q = self._compute_q(hidden_states, positions)
            kv_raw = self.kv_proj_only(hidden_states)

        use_triton_fast = (
            hidden_states.is_cuda
            and self.dspine2_cfg.use_fp8_fast_kernels
            and fast_kernels_enabled()
        )
        attn_sink = self._local_attn_sink()[: self.n_local_heads]

        if use_triton_fast:
            draft_kv = triton_fused_kv_norm_rope_fp8(
                kv_raw, self.kv_norm.weight.data, freqs, positions, self.eps
            )
            glob_kv, glob_slots = ctx.get_global_kv_fast(self.stage_id)
            if ctx.draft_swa_kv_pool is not None:
                swa_pool_stage = ctx.draft_swa_kv_pool[self.stage_id]
                swa_locs_2d = ctx.resolve_swa_locs_masked_2d(
                    int(swa_pool_stage.shape[0])
                )
                o = triton_shared_kv_flash_mqa_fused(
                    q,
                    swa_pool_or_win_kv=swa_pool_stage,
                    swa_locs_or_vis=swa_locs_2d,
                    use_indirect_win=True,
                    glob_kv=glob_kv,
                    glob_slots_or_vis=glob_slots,
                    anchor_positions=ctx.anchor_positions,
                    draft_kv=draft_kv,
                    sinks=attn_sink,
                    block_size=ctx.block_size,
                    causal_block=ctx.causal_block,
                    freqs_cis=freqs,
                    positions=positions,
                )
            else:
                win_kv, win_visible = ctx.get_window_kv(self.stage_id)
                o = triton_shared_kv_flash_mqa_fused(
                    q,
                    swa_pool_or_win_kv=win_kv,
                    swa_locs_or_vis=win_visible,
                    use_indirect_win=False,
                    glob_kv=glob_kv,
                    glob_slots_or_vis=glob_slots,
                    anchor_positions=ctx.anchor_positions,
                    draft_kv=draft_kv,
                    sinks=attn_sink,
                    block_size=ctx.block_size,
                    causal_block=ctx.causal_block,
                    freqs_cis=freqs,
                    positions=positions,
                )
        else:
            kv = self.kv_norm(kv_raw)
            safe_pos = positions.to(torch.long).clamp(0, freqs.shape[0] - 1)
            kv_rope = kv[..., -rd:].unsqueeze(1).contiguous()
            _apply_rotary_emb_inplace(kv_rope, freqs[safe_pos])
            kv = torch.cat((kv[..., :-rd], kv_rope.squeeze(1)), dim=-1)
            draft_kv = quantize_cache_fp8(kv, block_size=32)

            win_kv, win_visible = ctx.get_window_kv(self.stage_id)
            glob_kv, glob_visible = ctx.get_global_kv(self.stage_id)

            o = attend_shared_kv_online(
                q,
                win_kv,
                win_visible,
                glob_kv,
                glob_visible,
                draft_kv,
                attn_sink,
                block_size=ctx.block_size,
                causal_block=ctx.causal_block,
            )
            if _is_cuda and o.is_cuda:
                fused_rope_inplace(
                    o[..., -rd:], None, freqs, positions=positions, inverse=True
                )
            else:
                _apply_rotary_emb_inplace(o[..., -rd:], freqs[safe_pos], inverse=True)

        if self._tp8_direct_wo_a and self.n_local_groups == 1:
            value, _ = self.wo_a(o.reshape(o.shape[0], -1))
        else:
            o = o.view(
                o.shape[0],
                self.n_local_groups,
                o.shape[1] * o.shape[2] // self.n_local_groups,
            )
            wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
            if _is_cuda and o.is_cuda:
                o = _apply_wo_a_bf16_matmul(
                    o,
                    wo_a,
                    is_decode=forward_batch.forward_mode.is_decode(),
                    is_target_verify=forward_batch.forward_mode.is_target_verify(),
                    fast_path=self.is_dsv41,
                )
            else:
                o = torch.einsum("bgd,grd->bgr", o.float(), wo_a.float()).to(q.dtype)
            value = o.reshape(o.shape[0], o.shape[1] * o.shape[2])

        out, _ = self.wo_b(value, skip_all_reduce=defer_all_reduce)
        return (
            mhc.AttnOutput(out)
            if _is_cuda and defer_all_reduce and self.attn_tp_size > 1
            else out
        )

    @staticmethod
    def accepts_mxfp8_swizzled_input() -> bool:
        return False


class DeepseekV4DSpine2StageMixin:
    def __init__(
        self,
        config: DeepSeekV4Config,
        dspine2_cfg: DeepseekV4DSpine2Config,
        layer_id: int,
        stage_id: int,
        num_stages: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        hc_stats_stream: Optional[torch.cuda.Stream] = None,
        moe_routed_quant_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        self.stage_id = int(stage_id)
        self.dspine2_cfg = dspine2_cfg
        self.dim = int(config.hidden_size)

        stage_quant_config = quant_config
        if (
            stage_id in dspine2_cfg.fp8_expert_stages
            and quant_config is not None
            and getattr(quant_config, "is_fp4_experts", False)
        ):
            stage_quant_config = copy.copy(quant_config)
            stage_quant_config.is_fp4_experts = False
            stage_quant_config.is_dsv4_fp4_experts = False

        super().__init__(
            config=_build_dspine2_stage_config(config, dspine2_cfg),
            layer_id=layer_id,
            quant_config=stage_quant_config,
            prefix=prefix,
            is_nextn=True,
            boundary_pre_from_prev=config.hc_pre_from_prev_sublayer,
            boundary_mhc_fusions=False,
            alt_streams=alt_streams,
            hc_stats_stream=hc_stats_stream,
            moe_routed_quant_stream=moe_routed_quant_stream,
        )

        if stage_id in dspine2_cfg.fp8_expert_stages:
            exp_mod = getattr(self.mlp, "experts", None)
            qm = getattr(exp_mod, "quant_method", None)
            if (
                qm is not None
                and getattr(qm, "runner", None) is None
                and hasattr(qm, "moe_runner_config")
            ):
                from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend
                from sglang.srt.layers.moe.topk import TopKOutputFormat

                qm.runner = MoeRunner(MoeRunnerBackend.DEEP_GEMM, qm.moe_runner_config)
                qm._owns_moe_runner = True
                exp_mod.runner_backend = MoeRunnerBackend.DEEP_GEMM
                exp_mod.moe_runner_config.runner_backend = MoeRunnerBackend.DEEP_GEMM
                exp_mod._set_runner_flags()
                if hasattr(self.mlp, "topk") and hasattr(self.mlp.topk, "topk_config"):
                    self.mlp.topk.is_fp4_experts = True
                    self.mlp.topk.topk_config.output_format = TopKOutputFormat.STANDARD
                    self.mlp.topk.topk_config.fused_gate_packed_ids = False

        if stage_id == 0:
            if dspine2_cfg.mtp_fusion == "slot0":
                self.mtp_fusion = MTPFusionSlot0(
                    config.hidden_size, config.rms_norm_eps, dtype=torch.bfloat16
                )
            if dspine2_cfg.slot_embed_only:
                self.slot_conv = SlotEmbedOnlyInference(
                    config.hidden_size,
                    block_size=dspine2_cfg.block_size,
                    dtype=torch.bfloat16,
                )
            if dspine2_cfg.ctx_slot_init:
                self.ctx_slot_init = ContextAwareSlotInitInference(
                    config.hidden_size,
                    block_size=dspine2_cfg.block_size,
                    rank=dspine2_cfg.ctx_slot_rank,
                    rms_norm_eps=config.rms_norm_eps,
                    dtype=torch.bfloat16,
                )

        if stage_id == num_stages - 1:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if self.hc_pre_from_prev_sublayer:
                self.hc_head_fn = self.hc_head_base = self.hc_head_scale = None
            else:
                (
                    self.hc_head_fn,
                    self.hc_head_base,
                    self.hc_head_scale,
                ) = make_hc_head_params(config.hc_mult, config.hidden_size)

        self._dspine2_post_attn_callback = None

    def _build_self_attn(
        self,
        *,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        alt_streams: Optional[List[torch.cuda.Stream]],
        compress_ratio_override: Optional[int],
    ) -> nn.Module:
        del compress_ratio_override
        return DeepseekV4DSpine2Attention(
            config=config,
            dspine2_cfg=self.dspine2_cfg,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            alt_streams=alt_streams,
            stage_id=self.stage_id,
        )


class DeepseekV4DSpine2CudaStage(
    DeepseekV4DSpine2StageMixin, DeepseekV4CudaDecoderLayer
):
    def _run_boundary_attention(
        self, hidden_states, positions, forward_batch, quantized
    ):
        del quantized
        return self.self_attn(
            positions, hidden_states, forward_batch, defer_all_reduce=True
        )

    def _maybe_begin_hc_stats_overlap(self, hc_sub, forward_batch):
        stats_stream = getattr(self, "_dspine2_hc_stats_stream", None)
        fork_ev = getattr(self, "_dspine2_hc_fork_ev", None)
        done_ev = getattr(self, "_dspine2_hc_done_ev", None)
        if (
            stats_stream is None
            or fork_ev is None
            or done_ev is None
            or hc_sub is None
            or not getattr(self, "boundary_pre_from_prev", False)
            or forward_batch.forward_mode.is_idle()
        ):
            return None
        read_st = residual_batch.written_residual(forward_batch)
        if not (
            isinstance(read_st, hc_boundary.ReadState)
            and read_st.stats is None
            and read_st.stats_stream is None
            and isinstance(read_st.streams, torch.Tensor)
            and read_st.streams.is_cuda
            and int(read_st.streams.shape[0]) > 0
        ):
            return None
        streams = read_st.streams
        main_st = torch.cuda.current_stream(streams.device)
        capturing = torch.cuda.is_current_stream_capturing()
        fork_ev.record(main_st)
        stats_stream.wait_event(fork_ev)
        with torch.cuda.stream(stats_stream):
            coeffs = mhc._mix_stats_impl(hc_sub, streams)
            done_ev.record(stats_stream)
            if not capturing:
                streams.record_stream(stats_stream)
                for c_t in coeffs:
                    c_t.record_stream(main_st)
        read_st.stats = coeffs
        return (done_ev, streams, coeffs)

    @staticmethod
    def _maybe_finish_hc_stats_overlap(pending_hc, ref_tensor: torch.Tensor) -> None:
        if pending_hc is None:
            return
        done_ev, _streams_keep, _coeffs_keep = pending_hc
        torch.cuda.current_stream(ref_tensor.device).wait_event(done_ev)

    def forward(self, positions, hidden_states, forward_batch):
        call = hc_boundary.LayerCall(None, None, False)
        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, read_context=call
        )
        quantized = residual_batch.written_residual(forward_batch).quantized
        pending_attn_hc = self._maybe_begin_hc_stats_overlap(
            getattr(self, "attn_hc", None), forward_batch
        )
        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
            hidden_states = self._run_boundary_attention(
                hidden_states, positions, forward_batch, quantized
            )
            ref_t = (
                hidden_states.partial
                if isinstance(hidden_states, mhc.AttnOutput)
                else hidden_states
            )
            self._maybe_finish_hc_stats_overlap(pending_attn_hc, ref_t)
            del pending_attn_hc
            hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        if (
            self._dspine2_post_attn_callback is not None
            and not forward_batch.forward_mode.is_idle()
        ):
            hidden_states = self._dspine2_post_attn_callback(
                hidden_states, forward_batch, self.stage_id
            )
        hidden_states = self.ffn_boundary.prepare(
            hidden_states, forward_batch, read_context=call
        )
        pending_ffn_hc = (
            self._maybe_begin_hc_stats_overlap(
                getattr(self, "ffn_hc", None), forward_batch
            )
            if not getattr(self.mlp, "_enable_a2a_moe", False)
            else None
        )
        transport = self.ffn_boundary.transport_context(forward_batch)
        with self.ffn_boundary.exit(forward_batch) as output:
            hidden_states = self.mlp(
                hidden_states,
                forward_batch,
                input_ids=transport.input_ids,
                input_ids_global=transport.input_ids_global,
                skip_shared_experts=transport.do_shared_local,
                return_moe_output=transport.return_moe_output,
                leave_output_sum=True,
            )
            if pending_ffn_hc is not None:
                self._maybe_finish_hc_stats_overlap(
                    pending_ffn_hc, pending_ffn_hc[1]
                )
                del pending_ffn_hc
            return output.finish(hidden_states)


class DeepseekV4DSpine2PlatformStage(
    NonCudaDSparkMixin, DeepseekV4DSpine2StageMixin, DeepseekV4PlatformDecoderLayer
):
    """Non-CUDA fallback stage with platform mHC operations."""


DeepseekV4DSpine2Stage = (
    DeepseekV4DSpine2CudaStage if _is_cuda else DeepseekV4DSpine2PlatformStage
)


class DeepseekV4DSpine2DraftModel(nn.Module):
    """SGLang 1.0.0 Draft Model EntryClass for DeepSeek-V4.1 DSpine2 (`MXFP4 + FP8`)."""

    draft_parallel_spec = DraftParallelSpec(tp_execution=DraftTPExecution.TARGET_LAYOUT)
    uses_own_vocab_modules = False
    precompile_kernels_after_loading = (
        DeepseekV4ForCausalLM.precompile_kernels_after_loading
    )

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        return DeepseekV4ForCausalLM.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )

    @classmethod
    def num_fusable_shared_experts(cls, hf_config) -> int:
        return DeepseekV4ForCausalLM.num_fusable_shared_experts(hf_config)

    def __init__(
        self,
        config: DeepSeekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.dspine2_cfg = DeepseekV4DSpine2Config.from_hf_config(config)
        self.num_fused_shared_experts = get_num_fused_shared_experts()

        self.gamma = int(self.dspine2_cfg.gamma)
        self.block_size = int(self.dspine2_cfg.block_size)
        self.sample_from_anchor = bool(self.dspine2_cfg.sample_from_anchor)
        self.num_stages = int(self.dspine2_cfg.num_stages)
        self.hybrid_swa = self.dspine2_cfg.hybrid_swa
        self.pass1_topk_cand = int(self.dspine2_cfg.pass1_topk_cand)

        self.start_layer = 0
        self.end_layer = self.num_stages
        self.hc_mult = int(config.hc_mult)
        self.norm_eps = float(config.rms_norm_eps)
        self.hc_eps = float(config.hc_eps)
        self.hc_pre_from_prev_sublayer = bool(
            getattr(config, "hc_pre_from_prev_sublayer", False)
        )

        from sglang_dspine.deepseek_v4.hw_profile import get_draft_hw_profile

        self._hw_profile = get_draft_hw_profile()
        self._use_local_embed = os.getenv("SGLANG_DSPINE2_LOCAL_EMBED", "1") == "1"
        self._fuse_mhc_boundaries = os.getenv("SGLANG_DSPINE2_FUSE_MHC", "1") == "1"
        self.alt_streams: Optional[List[torch.cuda.Stream]] = None
        self.moe_routed_quant_stream: Optional[torch.cuda.Stream] = None
        self.hc_stats_stream: Optional[torch.cuda.Stream] = None
        self._dspine2_hc_stats_stream: Optional[torch.cuda.Stream] = None
        self._dspine2_hc_fork_ev: Optional[torch.cuda.Event] = None
        self._dspine2_hc_done_ev: Optional[torch.cuda.Event] = None
        if _is_cuda and torch.cuda.is_available() and torch.version.cuda is not None:
            default_stream_flag = "1" if self._hw_profile.use_aux_streams else "0"
            if os.getenv("SGLANG_DSPINE2_MOE_STREAM", default_stream_flag) == "1":
                self.alt_streams = [torch.cuda.Stream()]
                if self.hc_pre_from_prev_sublayer:
                    self.moe_routed_quant_stream = torch.cuda.Stream()
            if (
                self.hc_pre_from_prev_sublayer
                and os.getenv("SGLANG_DSPINE2_HC_OVERLAP", default_stream_flag) == "1"
            ):
                self._dspine2_hc_stats_stream = torch.cuda.Stream()
                self._dspine2_hc_fork_ev = torch.cuda.Event()
                self._dspine2_hc_done_ev = torch.cuda.Event()

        with (
            layer_stack(final_read=hc_boundary.FinalRead())
            if _is_cuda
            else nullcontext()
        ):
            self.stages = nn.ModuleList(
                [
                    DeepseekV4DSpine2Stage(
                        config=config,
                        dspine2_cfg=self.dspine2_cfg,
                        layer_id=stage_id,
                        stage_id=stage_id,
                        num_stages=self.num_stages,
                        quant_config=quant_config,
                        prefix=add_prefix(f"stages.{stage_id}", prefix),
                        alt_streams=self.alt_streams,
                        hc_stats_stream=self.hc_stats_stream,
                        moe_routed_quant_stream=self.moe_routed_quant_stream,
                    )
                    for stage_id in range(self.num_stages)
                ]
            )

        if self.dspine2_cfg.aux_hidden_fusion:
            self.aux_hidden_fusion: Optional[MultiLayerHiddenFusionInference] = (
                MultiLayerHiddenFusionInference(
                    hidden_size=int(config.hidden_size),
                    num_aux_layers=len(self.dspine2_cfg.target_layer_ids),
                    rank=self.dspine2_cfg.aux_fusion_rank,
                    rms_norm_eps=float(config.rms_norm_eps),
                    dtype=torch.bfloat16,
                )
            )
        else:
            self.aux_hidden_fusion = None

        self.selected_prefix_bridge = DeepseekV4DSpine2BridgeModule(
            hidden_size=int(config.hidden_size),
            vocab_size=int(config.vocab_size),
            block_size=self.block_size,
            num_hops=self.dspine2_cfg.qsp_num_hops,
            core_k=self.dspine2_cfg.qsp_core_k,
            top_m=self.dspine2_cfg.qsp_top_m,
            translator_rank=self.dspine2_cfg.qsp_translator_rank,
            spine_dim=self.dspine2_cfg.qsp_spine_dim,
            spine_heads=self.dspine2_cfg.qsp_spine_heads,
            tail_intermediate_size=self.dspine2_cfg.tail_intermediate_size,
            protect_slot0=self.dspine2_cfg.protect_slot0,
            tail_protect_slot0=self.dspine2_cfg.tail_protect_slot0,
            rms_norm_eps=self.dspine2_cfg.bridge_rms_norm_eps,
            dtype=torch.bfloat16,
        )

        # Register Pre-MoE 2-Hop Spine callbacks ONLY on configured hop stages (Stages 1 & 2)
        self._stage_to_hop: Dict[int, int] = {
            int(st): hop_idx
            for hop_idx, st in enumerate(self.dspine2_cfg.qsp_hop_stages)
        }
        if _is_cuda:
            if self._dspine2_hc_stats_stream is not None:
                for st_mod in self.stages:
                    st_mod._dspine2_hc_stats_stream = self._dspine2_hc_stats_stream
                    st_mod._dspine2_hc_fork_ev = self._dspine2_hc_fork_ev
                    st_mod._dspine2_hc_done_ev = self._dspine2_hc_done_ev
            for st_idx, hop_idx in self._stage_to_hop.items():
                if 0 <= st_idx < len(self.stages):
                    self.stages[
                        st_idx
                    ]._dspine2_post_attn_callback = self._apply_pre_moe_spine_hop

        self.embed_tokens: Optional[nn.Module] = None
        self.lm_head: Optional[nn.Module] = None
        self.confidence_head = None
        self.markov_head = None
        self.logits_mup_width_multiplier: Optional[float] = None

        self._last_anchor_token_ids: Optional[torch.Tensor] = None
        self._runtime_ctx: Optional[DSpine2RuntimeContext] = None
        self._static_graph_bufs: Optional[dict] = None
        self._hybrid_swa_fused_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._slot0_ctx_folded_cache: Optional[torch.Tensor] = None
        self._slot0_tp_fp8_cache: Optional[tuple] = None
        self._replicated_embed_weight: Optional[torch.Tensor] = None
        self._replicated_lm_head_weight: Optional[torch.Tensor] = None
        self._rep_lm_head_fp8_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._local_lm_head_fp8_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = (
            None
        )

    @property
    def enable_confidence_head(self) -> bool:
        return False

    def _invalidate_runtime_caches(self) -> None:
        self._hybrid_swa_fused_cache = None
        self._slot0_ctx_folded_cache = None
        self._slot0_tp_fp8_cache = None
        self._replicated_embed_weight = None
        self._replicated_lm_head_weight = None
        self._rep_lm_head_fp8_cache = None
        self._local_lm_head_fp8_cache = None
        self.selected_prefix_bridge.invalidate_caches()
        if self.aux_hidden_fusion is not None:
            self.aux_hidden_fusion.invalidate_caches()
        if hasattr(self.stages[0], "ctx_slot_init"):
            self.stages[0].ctx_slot_init.invalidate_caches()

    def attach_shared_modules(
        self, *, embed_tokens: nn.Module, lm_head: nn.Module
    ) -> None:
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self._invalidate_runtime_caches()

    @torch.no_grad()
    def _gather_full_vocab_weight(self, module: nn.Module) -> torch.Tensor:
        weight = module.weight
        vocab_size = int(self.config.vocab_size)
        hidden_size = int(self.config.hidden_size)
        tp_size = int(getattr(module, "tp_size", 1) or 1)
        if tp_size <= 1 or not hasattr(module, "shard_indices"):
            return weight[:vocab_size].to(torch.bfloat16).contiguous()

        start = int(module.shard_indices.org_vocab_start_index)
        end = min(int(module.shard_indices.org_vocab_end_index), vocab_size)
        local_n = max(0, end - start)
        full = torch.zeros(
            (vocab_size, hidden_size),
            dtype=torch.bfloat16,
            device=weight.device,
        )
        if local_n > 0:
            full[start:end].copy_(weight[:local_n].to(torch.bfloat16))
        tp_group = getattr(module, "tp_group", None)
        if tp_group is None:
            parallel = get_parallel()
            tp_group = (
                parallel.attn_tp_group
                if getattr(module, "use_attn_tp_group", False)
                else parallel.tp_group
            )
        if tp_group is not None and int(tp_group.world_size) > 1:
            full = tp_group.all_reduce(full)
        return full.contiguous()

    @torch.no_grad()
    def ensure_vocab_and_fp8_caches(self) -> None:
        """Materialize all static replicated vocab & FP8 caches BEFORE CUDA Graph capture."""
        if self.embed_tokens is None or self.lm_head is None:
            raise RuntimeError(
                "DeepseekV4DSpine2DraftModel requires attach_shared_modules() before prewarming."
            )
        if self._replicated_embed_weight is None:
            self._replicated_embed_weight = self._gather_full_vocab_weight(
                self.embed_tokens
            )
        # The replicated BF16 head is a staging tensor. The fast path consumes
        # only the replicated row-FP8 head, local shard and QSP core tables.
        have_fast_head = (
            self._rep_lm_head_fp8_cache is not None
            and getattr(self.selected_prefix_bridge, "_fast_qsp_bundle", None) is not None
            and fast_kernels_enabled()
        )
        if self._replicated_lm_head_weight is None and not have_fast_head:
            w_lm = self._gather_full_vocab_weight(self.lm_head)
            mult = self.logits_mup_width_multiplier
            if mult is not None and float(mult) not in (0.0, 1.0):
                w_lm = (w_lm.float() / float(mult)).to(torch.bfloat16).contiguous()
            self._replicated_lm_head_weight = w_lm

        if (
            self._rep_lm_head_fp8_cache is None
            and self._replicated_lm_head_weight.is_cuda
        ):
            # Each vocabulary row is independent. Bound FP32 workspace after KV allocation.
            w = self._replicated_lm_head_weight
            qw = torch.empty(w.shape, device=w.device, dtype=torch.float8_e4m3fn)
            sc = torch.empty((w.size(0), 1), device=w.device, dtype=torch.float32)
            for start in range(0, w.size(0), 2048):
                rows = slice(start, start + 2048)
                wf = w[rows].float()
                scale = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-12) * (1.0 / 448.0)
                sc[rows].copy_(scale)
                qw[rows].copy_((wf / scale).clamp(-448.0, 448.0).to(qw.dtype))
            del wf, scale
            self._rep_lm_head_fp8_cache = (qw, sc.view(-1).contiguous())

        if (
            self._local_lm_head_fp8_cache is None
            and self.lm_head.weight.is_cuda
            and self.dspine2_cfg.use_fp8_fast_kernels
            and fast_kernels_enabled()
        ):
            w_loc = self.lm_head.weight
            mult = self.logits_mup_width_multiplier
            if mult is not None and float(mult) not in (0.0, 1.0):
                w_loc = (w_loc.float() / float(mult)).to(torch.bfloat16)
            if w_loc.shape[0] % 16 == 0 and w_loc.shape[1] % 16 == 0:
                self._local_lm_head_fp8_cache = quantize_weight_fp8_colmajor(w_loc)

        if self._replicated_embed_weight.is_cuda:
            bundle = ensure_qsp_bridge_fp8_bundle(
                self.selected_prefix_bridge,
                self._replicated_embed_weight,
                self._replicated_lm_head_weight,
            )
            from sglang_dspine.deepseek_v4.hw_profile import (
                get_draft_hw_profile,
                should_build_gue_cache,
            )

            hw_prof = get_draft_hw_profile(self._replicated_embed_weight.device)
            if (
                self._replicated_lm_head_weight is not None
                and self._rep_lm_head_fp8_cache is not None
                and fast_kernels_enabled()
                and hw_prof.trim_staging_lm_head
            ):
                # The two temporaries in this method also hold the storage.
                nbytes = self._replicated_lm_head_weight.nbytes
                self._replicated_lm_head_weight = None
                w_lm = w = None
                logger.info(
                    "DSpine2 released staging BF16 LM head (%.1f MiB)", nbytes / 2**20
                )
            if "tail_gu_e_cache" not in bundle:
                est_gue_bytes = (
                    int(self._replicated_embed_weight.shape[0])
                    * int(bundle["tail_gu_e_fp8"][0].shape[1])
                    * 2
                )
                can_cache_gue, avail_bytes = should_build_gue_cache(
                    self._replicated_embed_weight.device, est_gue_bytes, hw_prof
                )
                if can_cache_gue:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "DSpine2 Tail GU table must be initialized before graph capture"
                        )
                    from sglang_dspine.deepseek_v4.kernels import (
                        _dspine2_cache_tail_gu_e,
                    )

                    cache = _dspine2_cache_tail_gu_e(self.selected_prefix_bridge, bundle)
                    bundle["tail_gu_e_cache"] = cache
                    if cache is not None:
                        logger.info(
                            "DSpine2 precomputed Tail GU_e (%.1f MiB, profile=%s, avail=%.1f GiB)",
                            cache.nbytes / 2**20,
                            hw_prof.category,
                            avail_bytes / 2**30,
                        )
                else:
                    bundle["tail_gu_e_cache"] = None
                    logger.info(
                        "DSpine2 skipped Tail GU_e precompute (need=%.1f MiB, avail=%.1f GiB, profile=%s)",
                        est_gue_bytes / 2**20,
                        avail_bytes / 2**30,
                        hw_prof.category,
                    )
            if (
                hasattr(self.stages[0], "mtp_fusion")
                and hasattr(self.stages[0], "ctx_slot_init")
                and self.dspine2_cfg.use_fp8_fast_kernels
                and fast_kernels_enabled()
            ):
                self._get_slot0_tp_fp8_cache()

    def set_runtime_context(self, ctx: Optional[DSpine2RuntimeContext]) -> None:
        self._runtime_ctx = ctx
        for stage in self.stages:
            stage.self_attn._runtime_ctx = ctx

    def enable_static_graph_context(
        self, template_ctx: DSpine2RuntimeContext, max_bs: Optional[int] = None
    ) -> None:
        device = template_ctx.anchor_positions.device
        cap_bs = max(int(max_bs or 128), int(template_ctx.req_pool_indices.shape[0]))
        hidden = int(template_ctx.anchor_prev_hidden.shape[-1])
        k_sp = int(template_ctx.anchor_sparse_slots.shape[-1])

        req_idx = torch.zeros((cap_bs,), dtype=torch.long, device=device)
        anc_pos = torch.zeros((cap_bs,), dtype=torch.long, device=device)
        prev_h = torch.zeros(
            (cap_bs, hidden),
            dtype=template_ctx.anchor_prev_hidden.dtype,
            device=device,
        )
        sparse = torch.full((cap_bs, k_sp), -1, dtype=torch.int32, device=device)

        n_init = min(cap_bs, int(template_ctx.req_pool_indices.shape[0]))
        if n_init > 0:
            req_idx[:n_init].copy_(template_ctx.req_pool_indices[:n_init])
            anc_pos[:n_init].copy_(template_ctx.anchor_positions[:n_init])
            prev_h[:n_init].copy_(template_ctx.anchor_prev_hidden[:n_init])
            sparse[:n_init].copy_(template_ctx.anchor_sparse_slots[:n_init])

        self._static_graph_bufs = {
            "cap_bs": cap_bs,
            "target_pool": template_ctx.target_pool,
            "target_req_to_token": template_ctx.target_req_to_token,
            "req_pool_indices": req_idx,
            "anchor_positions": anc_pos,
            "anchor_prev_hidden": prev_h,
            "anchor_sparse_slots": sparse,
            "causal_block": template_ctx.causal_block,
            "block_size": int(template_ctx.block_size),
            "window_size": int(template_ctx.window_size),
            "sparse_topk": int(template_ctx.sparse_topk),
            "draft_swa_kv_pool": template_ctx.draft_swa_kv_pool,
        }
        self.set_runtime_context(None)

    def stage_static_graph_context_direct(
        self,
        *,
        target_pool,
        target_req_to_token: torch.Tensor,
        draft_swa_kv_pool: Optional[torch.Tensor],
        req_pool_indices: torch.Tensor,
        anchor_positions: torch.Tensor,
        hidden_source: torch.Tensor,
        sparse_source: torch.Tensor,
        indirect_tables: bool,
        bs: int,
        pad_bs: Optional[int] = None,
    ) -> None:
        bufs = self._static_graph_bufs
        if bufs is None or bs > bufs["cap_bs"]:
            return
        bufs["target_pool"] = target_pool
        bufs["target_req_to_token"] = target_req_to_token
        bufs["draft_swa_kv_pool"] = draft_swa_kv_pool
        end_pad = min(
            int(pad_bs) if pad_bs is not None else bufs["cap_bs"], bufs["cap_bs"]
        )
        triton_stage_static_context_direct(
            req_pool_indices=req_pool_indices,
            anchor_positions=anchor_positions,
            hidden_source=hidden_source,
            sparse_source=sparse_source,
            indirect_tables=indirect_tables,
            bufs=bufs,
            bs=bs,
            pad_bs=end_pad,
        )
        self.set_runtime_context(None)

    def _build_static_slice_ctx(self, cur_bs: int) -> DSpine2RuntimeContext:
        bufs = self._static_graph_bufs
        return DSpine2RuntimeContext(
            target_pool=bufs["target_pool"],
            target_req_to_token=bufs["target_req_to_token"],
            req_pool_indices=bufs["req_pool_indices"][:cur_bs],
            anchor_positions=bufs["anchor_positions"][:cur_bs],
            anchor_prev_hidden=bufs["anchor_prev_hidden"][:cur_bs],
            anchor_sparse_slots=bufs["anchor_sparse_slots"][:cur_bs],
            causal_block=bufs["causal_block"],
            block_size=bufs["block_size"],
            window_size=bufs["window_size"],
            sparse_topk=bufs["sparse_topk"],
            draft_swa_kv_pool=bufs["draft_swa_kv_pool"],
        )

    def _get_hybrid_swa_fused_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._hybrid_swa_fused_cache is None:
            w_dtype = self.stages[0].self_attn.swa_wkv.weight.dtype
            w_list = []
            s_list = []
            for st in self.stages:
                attn = st.self_attn
                w_fused = (
                    attn.swa_wkv.weight.float()
                    * attn.swa_in_norm.weight.float().unsqueeze(0)
                ).to(w_dtype)
                w_list.append(w_fused)
                if self.hybrid_swa == "residual":
                    s_fused = (
                        attn.swa_kv_norm.weight.float() * attn.swa_gate.float()
                    ).to(w_dtype)
                else:
                    s_fused = attn.swa_kv_norm.weight.to(w_dtype)
                s_list.append(s_fused)
            self._hybrid_swa_fused_cache = (
                torch.cat(w_list, dim=0).contiguous(),
                torch.stack(s_list, dim=0).contiguous(),
            )
        return self._hybrid_swa_fused_cache

    def project_hybrid_swa_all_stages(
        self, final_hidden: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        w_fused, kv_scale = self._get_hybrid_swa_fused_weights()
        attn0 = self.stages[0].self_attn
        freqs = attn0.freqs_cis
        if freqs.device != positions.device:
            freqs = freqs.to(device=positions.device)
            attn0.freqs_cis = freqs
        w_dtype = w_fused.dtype
        n_tok, hidden = final_hidden.shape
        num_stages = len(self.stages)
        head_dim = attn0.head_dim
        rd = attn0.rope_head_dim
        eps = float(attn0.eps)
        safe_pos = positions.to(torch.long).clamp(0, freqs.shape[0] - 1)

        x_norm = F.rms_norm(final_hidden.to(w_dtype), (hidden,), None, eps)
        k = F.linear(x_norm, w_fused).view(n_tok, num_stages, head_dim)
        k = F.rms_norm(k, (head_dim,), None, eps) * kv_scale.unsqueeze(0)
        kc = torch.view_as_complex(k[..., -rd:].float().unflatten(-1, (-1, 2)))
        rot = (
            torch.view_as_real(kc * freqs[safe_pos].unsqueeze(1))
            .flatten(-2)
            .to(k.dtype)
        )
        k = torch.cat((k[..., :-rd], rot), dim=-1)
        if self.hybrid_swa == "replace":
            k = quantize_cache_fp8(k, block_size=32)
        return k.transpose(0, 1).contiguous().to(torch.bfloat16)

    def _get_slot0_ctx_folded_weight(self) -> torch.Tensor:
        if self._slot0_ctx_folded_cache is None:
            mtp = self.stages[0].mtp_fusion
            ctx_init = self.stages[0].ctx_slot_init
            w_dtype = mtp.eh_proj.weight.dtype
            mtp_in_scale = torch.cat(
                (mtp.enorm.weight.float(), mtp.hnorm.weight.float()), dim=0
            )
            w_mtp = (
                mtp.eh_proj.weight.float()
                * mtp.gate.float().unsqueeze(1)
                * mtp_in_scale.unsqueeze(0)
            ).to(w_dtype)
            ctx_in_scale = torch.cat(
                (ctx_init.enorm.weight.float(), ctx_init.hnorm.weight.float()), dim=0
            )
            w_ctx = (ctx_init.down.weight.float() * ctx_in_scale.unsqueeze(0)).to(
                w_dtype
            )
            self._slot0_ctx_folded_cache = torch.cat((w_mtp, w_ctx), dim=0).contiguous()
        return self._slot0_ctx_folded_cache

    def _get_slot0_tp_fp8_cache(self) -> Optional[tuple]:
        if not (self.dspine2_cfg.use_fp8_fast_kernels and fast_kernels_enabled()):
            return None
        if self._slot0_tp_fp8_cache is not None:
            return self._slot0_tp_fp8_cache
        w_full = self._get_slot0_ctx_folded_weight()
        if not w_full.is_cuda:
            return None
        parallel = get_parallel()
        tp_group = (
            parallel.attn_tp_group if is_dp_attention_enabled() else parallel.tp_group
        )
        tp_size = int(tp_group.world_size) if tp_group is not None else 1
        tp_rank = int(tp_group.rank_in_group) if tp_group is not None else 0
        total_rows = int(w_full.shape[0])
        if total_rows % tp_size != 0:
            tp_size = 1
            tp_rank = 0
            tp_group = None
        shard_rows = total_rows // tp_size
        if shard_rows % 16 != 0 or int(w_full.shape[1]) % 16 != 0:
            return None
        w_shard = w_full[tp_rank * shard_rows : (tp_rank + 1) * shard_rows].contiguous()
        q_w_t, w_scale_row = quantize_weight_fp8_colmajor(w_shard)
        self._slot0_tp_fp8_cache = (q_w_t, w_scale_row, tp_size, shard_rows, tp_group)
        self._slot0_ctx_folded_cache = None
        return self._slot0_tp_fp8_cache

    def _apply_slot0_fusion_and_expand(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] > 0:
            has_mtp = (
                self.dspine2_cfg.mtp_fusion == "slot0"
                and self._runtime_ctx is not None
                and hasattr(self.stages[0], "mtp_fusion")
            )
            has_slot_conv = hasattr(self.stages[0], "slot_conv")
            has_ctx_slot = self._runtime_ctx is not None and hasattr(
                self.stages[0], "ctx_slot_init"
            )
            if (
                x.is_cuda
                and self.dspine2_cfg.use_fp8_fast_kernels
                and fast_kernels_enabled()
                and has_mtp
                and has_slot_conv
                and isinstance(self.stages[0].slot_conv, SlotEmbedOnlyInference)
                and has_ctx_slot
            ):
                ctx = self._runtime_ctx
                mtp = self.stages[0].mtp_fusion
                ctx_init = self.stages[0].ctx_slot_init
                s0_fp8_cache = self._get_slot0_tp_fp8_cache()
                return fused_slot0_ctx_init_and_expand(
                    x,
                    ctx.anchor_prev_hidden,
                    ctx.anchor_positions,
                    w_slot0_ctx_folded=(
                        None
                        if s0_fp8_cache is not None
                        else self._get_slot0_ctx_folded_weight()
                    ),
                    slot0_tp_fp8_cache=s0_fp8_cache,
                    up_bmm=ctx_init._get_up_bmm(),
                    slot_embed=self.stages[0].slot_conv.slot_embed,
                    block_size=self.block_size,
                    rank=ctx_init.rank,
                    hc_mult=self.hc_mult,
                    eps_e=mtp.enorm.eps,
                    eps_h=mtp.hnorm.eps,
                )
            if has_mtp or has_slot_conv or has_ctx_slot:
                bs = x.shape[0] // self.block_size
                x_3d = x.view(bs, self.block_size, -1)
                raw_slot0 = x_3d[:, 0, :]
                if has_mtp:
                    ctx = self._runtime_ctx
                    valid_mask = ctx.anchor_positions > 0
                    slot0_fused = self.stages[0].mtp_fusion(
                        raw_slot0, ctx.anchor_prev_hidden, valid_mask=valid_mask
                    )
                    x_3d = torch.cat((slot0_fused.unsqueeze(1), x_3d[:, 1:, :]), dim=1)
                if has_slot_conv:
                    x_3d = self.stages[0].slot_conv(x_3d)
                if has_ctx_slot:
                    ctx = self._runtime_ctx
                    valid_mask = ctx.anchor_positions > 0
                    x_3d = self.stages[0].ctx_slot_init(
                        x_3d,
                        raw_slot0,
                        ctx.anchor_prev_hidden,
                        valid_mask=valid_mask,
                    )
                x = x_3d.reshape(-1, x.shape[-1])
        return x.unsqueeze(1).repeat(1, self.hc_mult, 1)

    def _try_extract_pending_hc(self, hidden_handle, forward_batch: ForwardBatch):
        if not (
            self._fuse_mhc_boundaries
            and self.hc_pre_from_prev_sublayer
            and self.dspine2_cfg.use_fp8_fast_kernels
            and fast_kernels_enabled()
        ):
            return None
        stream = residual_batch.stream_of(forward_batch)
        stream.check(hidden_handle)
        pending = stream.pending
        read_st = stream.residual
        if not (
            pending is not None
            and isinstance(pending.update, hc_boundary.HcUpdate)
            and pending.update.layer.boundary_pre_from_prev
            and isinstance(read_st, hc_boundary.ReadState)
            and isinstance(read_st.streams, torch.Tensor)
            and read_st.streams.is_cuda
            and read_st.streams.dtype == torch.bfloat16
            and read_st.streams.ndim == 3
            and int(read_st.streams.shape[0]) > 0
            and int(read_st.streams.shape[1]) == 4
            and int(read_st.streams.shape[2]) >= 256
            and (int(read_st.streams.shape[2]) % 256) == 0
            and int(read_st.streams.stride(2)) == 1
        ):
            return None
        bval = pending.for_boundary()
        if isinstance(bval, hc_boundary.UnreducedOutput) or (
            isinstance(bval, hc_boundary.MoeFinalize)
            and bval.pieces is not None
            and mhc.is_deferred_finalize(bval.pieces.routed)
        ):
            return None
        sub_out = pending.complete()
        hc_sub = (
            pending.update.layer.attn_hc
            if pending.update.attention
            else pending.update.layer.ffn_hc
        )
        coeffs = mhc._compute_triplet(
            hc_sub, read_st.streams, read_st.stats_stream, read_st.stats
        )
        read_st.stats = coeffs
        read_st.stats_stream = None
        return sub_out, read_st.streams, coeffs

    def _try_fused_pending_post_exit(
        self, hidden_handle, forward_batch: ForwardBatch
    ):
        extracted = self._try_extract_pending_hc(hidden_handle, forward_batch)
        if extracted is None:
            return False, hidden_handle
        sub_out, streams, (pre_mix, post_mix, comb_mix) = extracted
        h_out = fused_mhc_post_combine(
            sub_out, streams, post_mix, comb_mix, pre_mix, write_streams=False
        )
        if h_out is None:
            from sglang.kernels.ops.layernorm.mhc import mhc_combine, mhc_post

            s_upd = mhc_post(sub_out, streams, post_mix, comb_mix)
            h_out = mhc_combine(s_upd.flatten(1), pre_mix, self.hc_mult, s_upd.dtype)
        residual_batch.clear(forward_batch)
        return True, h_out

    def _apply_pre_moe_spine_hop(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch, stage_id: int
    ) -> torch.Tensor:
        """Execute Pre-MoE Top-16 Sharp Soft-Token Spine hop on Stage 1 (`hop=0`) & Stage 2 (`hop=1`)."""
        hop = self._stage_to_hop.get(int(stage_id))
        if hop is None or self._last_anchor_token_ids is None:
            return hidden_states
        self.ensure_vocab_and_fp8_caches()

        extracted = self._try_extract_pending_hc(hidden_states, forward_batch)
        if extracted is not None:
            sub_out, streams, (pre_mix, post_mix, comb_mix) = extracted
            h_pre = fused_mhc_post_combine(
                sub_out, streams, post_mix, comb_mix, pre_mix, write_streams=True
            )
            if h_pre is None:
                from sglang.kernels.ops.layernorm.mhc import mhc_combine, mhc_post

                streams = mhc_post(sub_out, streams, post_mix, comb_mix)
                h_pre = mhc_combine(streams.flatten(1), pre_mix, self.hc_mult, streams.dtype)
            state = None
        else:
            state = hc_boundary.materialize(hidden_states, forward_batch)
            streams, pre_mix = state.residual, state.pre
            from sglang.kernels.ops.layernorm.mhc import mhc_combine

            h_pre = mhc_combine(streams.flatten(1), pre_mix, self.hc_mult, streams.dtype)

        bs = h_pre.shape[0] // self.block_size
        if bs <= 0:
            out_state = state if state is not None else mhc.HcState(streams, pre_mix)
            return residual_batch.set_written(out_state, forward_batch)

        next_norm = (
            getattr(self.stages[stage_id], "post_attention_layernorm", None)
            if self._fuse_mhc_boundaries
            else None
        )
        h_pre_3d = h_pre.view(bs, self.block_size, -1)
        new_streams, h_next_normed = self.selected_prefix_bridge.forward_hop(
            h_pre_3d,
            self._last_anchor_token_ids,
            hop,
            full_embed_weight=self._replicated_embed_weight,
            full_lm_head_weight=self._replicated_lm_head_weight,
            streams=streams,
            pre_mix=pre_mix,
            next_norm=next_norm,
            return_next_norm=True,
        )
        if h_next_normed is not None:
            out_state = mhc.HcState(new_streams, pre_mix, input=mhc.HcNormed(h_next_normed))
        elif state is not None:
            out_state = state.with_residual(new_streams)
        else:
            out_state = mhc.HcState(new_streams, pre_mix)
        return residual_batch.set_written(out_state, forward_batch)

    def forward_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.embed_tokens is None:
            raise ValueError(
                "DeepseekV4DSpine2DraftModel requires target embed_tokens "
                "(call attach_shared_modules first)."
            )
        # Static plain-BF16 serving only. The QSP bridge already built an
        # unpadded, TP-replicated copy, so there is no need to mask + all-reduce.
        local = self._replicated_embed_weight
        if (self._use_local_embed and local is not None and input_ids.is_cuda
                and local.dtype == torch.bfloat16
                and getattr(self.embed_tokens, "tp_size", 1) > 1
                and self.embed_tokens.weight.dtype == torch.bfloat16
                and local.shape == (self.config.vocab_size, self.config.hidden_size)):
            x = F.embedding(input_ids, local)
        else:
            x = self.embed_tokens(input_ids)
        return self._apply_slot0_fusion_and_expand(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ) -> LogitsProcessorOutput:
        del get_embedding, pp_proxy_tensors
        bind_static_ctx = (
            self._runtime_ctx is None
            and self._static_graph_bufs is not None
            and input_ids is not None
            and not forward_batch.forward_mode.is_idle()
        )
        if bind_static_ctx:
            cur_bs = int(input_ids.shape[0]) // self.block_size
            self.set_runtime_context(self._build_static_slice_ctx(cur_bs))
        try:
            if not _is_cuda:
                return self._forward_impl(
                    input_ids, positions, forward_batch, input_embeds
                )
            from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope

            try:
                with mega_gate_forward_scope(forward_batch):
                    return self._forward_impl(
                        input_ids, positions, forward_batch, input_embeds
                    )
            finally:
                residual_batch.clear(forward_batch)
        finally:
            if bind_static_ctx:
                self.set_runtime_context(None)

    def _forward_impl(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
    ) -> LogitsProcessorOutput:
        if input_ids is not None and input_ids.numel() >= self.block_size:
            self._last_anchor_token_ids = input_ids.view(-1, self.block_size)[:, 0]
        else:
            self._last_anchor_token_ids = None

        if input_embeds is None:
            input_embeds = self.forward_embed(input_ids)
        elif input_embeds.dim() == 2:
            input_embeds = self._apply_slot0_fusion_and_expand(input_embeds)

        x = input_embeds
        pre = None
        if _is_cuda:
            residual_batch.start(forward_batch)
        with get_global_expert_distribution_recorder().disable_this_region():
            for stage in self.stages:
                if _is_cuda:
                    x = stage(positions, x, forward_batch)
                else:
                    x, pre = stage(positions, x, forward_batch, pre)
        if _is_cuda:
            did_fuse_exit, x = self._try_fused_pending_post_exit(x, forward_batch)
            if did_fuse_exit:
                return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)
            x = residual_batch.read_output(
                x, forward_batch, hc_boundary.FinalRead(), None
            )
            if self.hc_pre_from_prev_sublayer:
                pre, x = x.pre, x.residual
        if self.hc_pre_from_prev_sublayer:
            from sglang.kernels.ops.layernorm.mhc import mhc_combine

            x = mhc_combine(x.flatten(1), pre, self.hc_mult, x.dtype)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)

    def collapse_hc_head(self, x: torch.Tensor) -> torch.Tensor:
        if self.hc_pre_from_prev_sublayer:
            return x
        last = self.stages[-1]
        return hc_head_torch(
            x,
            last.hc_head_fn,
            last.hc_head_scale,
            last.hc_head_base,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
        )

    def sample_dspine2_tokens_in_graph(
        self,
        *,
        hidden_states: torch.Tensor,
        anchor_ids: torch.Tensor,
        bs: int,
        out_draft_tokens: torch.Tensor,
        out_verify_ids: Optional[torch.Tensor] = None,
        step_temperatures: Optional[torch.Tensor] = None,
        noise_key: int = 0,
        noise_offset: Optional[torch.Tensor] = None,
        out_topk_ids: Optional[torch.Tensor] = None,
        out_topk_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Graph-safe Pass-1 distributed Top-1024 + hoisted 7-step Single-Vocab `E` Tail walk."""
        if bs <= 0:
            return out_draft_tokens
        self.ensure_vocab_and_fp8_caches()
        x_post_hc = self.collapse_hc_head(hidden_states)
        exit_norm = self.stages[-1].norm
        head_topk = int(self.pass1_topk_cand)

        h_base, topk_vals, topk_ids, _ = tp_local_lm_head_topk_and_hbase(
            x_post_hc,
            exit_norm,
            self.lm_head,
            head_topk,
            need_lse=False,
            fp8_lm_head_cache=self._local_lm_head_fp8_cache,
        )
        h_base_3d = h_base.view(bs, self.block_size, -1)
        topk_vals_3d = topk_vals.view(bs, self.block_size, -1)
        topk_ids_3d = topk_ids.view(bs, self.block_size, -1)
        s0_vals = topk_vals_3d[:, 0, :]
        s0_cands = topk_ids_3d[:, 0, :]
        p1_cands = topk_ids_3d[:, 1:, :]

        rep_w_fp8, rep_s_f32 = self._rep_lm_head_fp8_cache
        return execute_fused_dsv4_tail_walk(
            bridge=self.selected_prefix_bridge,
            h_base_3d=h_base_3d,
            p1_cands=p1_cands,
            s0_cands=s0_cands,
            s0_vals=s0_vals,
            full_embed_weight=self._replicated_embed_weight,
            full_lm_head_weight=self._replicated_lm_head_weight,
            rep_w_fp8=rep_w_fp8,
            rep_s_f32=rep_s_f32,
            out_toks_buf=out_draft_tokens,
            out_verify_ids=out_verify_ids,
            verify_anchor_ids=anchor_ids,
            step_temperatures=step_temperatures,
            noise_key=noise_key,
            noise_offset=noise_offset,
            out_topk_ids=out_topk_ids,
            out_topk_logits=out_topk_logits,
        )

    def sample_dspine2_tokens_eager(
        self,
        *,
        hidden_states: torch.Tensor,
        anchor_ids: torch.Tensor,
        step_temperatures: Optional[torch.Tensor] = None,
        noise_key: int = 0,
        noise_offset: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Eager fallback proposal returning `(draft_tokens, verify_ids, topk_ids, topk_logits)`."""
        bs = int(hidden_states.shape[0]) // self.block_size
        device = hidden_states.device
        k_cand = int(self.pass1_topk_cand)
        out_draft = torch.empty((bs, self.block_size), dtype=torch.int64, device=device)
        out_verify = torch.empty(
            (bs, self.block_size + 1), dtype=torch.int64, device=device
        )
        out_topk_ids = torch.empty(
            (bs, self.block_size, k_cand), dtype=torch.int64, device=device
        )
        out_topk_logits = torch.empty(
            (bs, self.block_size, k_cand), dtype=torch.float32, device=device
        )
        if bs > 0:
            self.sample_dspine2_tokens_in_graph(
                hidden_states=hidden_states,
                anchor_ids=anchor_ids,
                bs=bs,
                out_draft_tokens=out_draft,
                out_verify_ids=out_verify,
                step_temperatures=step_temperatures,
                noise_key=noise_key,
                noise_offset=noise_offset,
                out_topk_ids=out_topk_ids,
                out_topk_logits=out_topk_logits,
            )
        return out_draft, out_verify, out_topk_ids, out_topk_logits

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        params_dict = dict(self.named_parameters())
        buffers_dict = dict(self.named_buffers())
        loaded_params = set()

        tp8_direct_wo_a = bool(
            self.stages and getattr(self.stages[0].self_attn, "_tp8_direct_wo_a", False)
        )
        fuse_wqa_wkv = bool(
            self.stages and getattr(self.stages[0].self_attn, "fuse_wqa_wkv", False)
        )
        if not tp8_direct_wo_a:
            weights = _dequant_fp8_wo_a_streaming(weights)

        n_routed_experts = _build_dspine2_stage_config(
            self.config, self.dspine2_cfg
        ).n_routed_experts
        cache_wqkv_a_weight: Dict[str, Dict[str, torch.Tensor]] = {}
        stacked_params_mapping = DEEPSEEK_V4_STACKED_PARAMS_MAPPING
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=(n_routed_experts + self.num_fused_shared_experts),
        )

        for name, loaded_weight in weights:
            mapped = self._remap_weight_name(name)
            if mapped is None:
                continue
            if self.num_fused_shared_experts > 0 and ".mlp.shared_experts." in mapped:
                mapped = mapped.replace(
                    ".mlp.shared_experts.",
                    f".mlp.experts.{n_routed_experts}.",
                )
            if fuse_wqa_wkv and (
                mapped.endswith(".self_attn.wq_a.weight")
                or mapped.endswith(".self_attn.wq_a.weight_scale_inv")
                or mapped.endswith(".self_attn.wkv.weight")
                or mapped.endswith(".self_attn.wkv.weight_scale_inv")
            ):
                is_q = ".wq_a." in mapped
                param_name = mapped.replace(".wq_a." if is_q else ".wkv.", ".wqkv_a.")
                bucket = cache_wqkv_a_weight.setdefault(param_name, {})
                shard_key = "q" if is_q else "kv"
                bucket[shard_key] = loaded_weight.clone().detach()
                if len(bucket) == 2:
                    fused_weight = torch.cat([bucket["q"], bucket["kv"]], dim=0)
                    param = params_dict[param_name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, fused_weight)
                    loaded_params.add(param_name)
                    cache_wqkv_a_weight.pop(param_name)
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in mapped:
                    continue
                candidate = mapped.replace(weight_name, param_name)
                if candidate not in params_dict:
                    continue
                param = params_dict[candidate]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(candidate)
                break
            else:
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    shard_id,
                ) in expert_params_mapping:
                    if weight_name not in mapped:
                        continue
                    candidate = mapped.replace(weight_name, param_name)
                    if candidate not in params_dict:
                        continue
                    param = params_dict[candidate]
                    param.weight_loader(
                        param,
                        loaded_weight,
                        candidate,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    loaded_params.add(candidate)
                    break
                else:
                    if mapped in buffers_dict:
                        buf = buffers_dict[mapped]
                        buf.copy_(loaded_weight.to(device=buf.device, dtype=buf.dtype))
                        loaded_params.add(mapped)
                        continue
                    if mapped not in params_dict:
                        logger.debug(
                            "DeepseekV4DSpine2DraftModel ignoring unused weight %r -> %r",
                            name,
                            mapped,
                        )
                        continue
                    param = params_dict[mapped]
                    if (
                        mapped.startswith("selected_prefix_bridge.fp32_controls.")
                        and loaded_weight.shape != param.shape
                    ):
                        expanded = self._adapt_fp32_control_shape(
                            loaded_weight, param.shape
                        )
                        param.data.copy_(
                            expanded.to(device=param.device, dtype=param.dtype)
                        )
                        loaded_params.add(mapped)
                        continue
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(mapped)

        self._assert_required_weights_loaded(
            params_dict=params_dict,
            buffers_dict=buffers_dict,
            loaded_params=loaded_params,
        )
        self.post_load_weights()

    @staticmethod
    def _adapt_fp32_control_shape(
        loaded_weight: torch.Tensor, target_shape: torch.Size
    ) -> torch.Tensor:
        w = loaded_weight.float()
        if w.ndim == len(target_shape) - 1:
            return w.unsqueeze(0).expand(target_shape).contiguous()
        if w.ndim == 1 and len(target_shape) == 3 and target_shape[1] == 1:
            return w.view(1, 1, -1).expand(target_shape).contiguous()
        raise ValueError(
            f"Cannot adapt fp32_controls tensor of shape {tuple(w.shape)} to {tuple(target_shape)}."
        )

    def _assert_required_weights_loaded(
        self, *, params_dict: dict, buffers_dict: dict, loaded_params: set
    ) -> None:
        required = set()
        for prefix in (
            "stages.0.mtp_fusion.",
            "stages.0.slot_conv.",
            "stages.0.ctx_slot_init.",
            "selected_prefix_bridge.",
        ):
            required.update(n for n in params_dict if n.startswith(prefix))
        if "selected_prefix_bridge.core_ids" in buffers_dict:
            required.add("selected_prefix_bridge.core_ids")
        if self.aux_hidden_fusion is not None:
            required.update(
                n for n in params_dict if n.startswith("aux_hidden_fusion.")
            )
        if self.hybrid_swa != "none":
            required.update(
                n
                for n in params_dict
                if any(
                    tok in n
                    for tok in (
                        ".self_attn.swa_in_norm.",
                        ".self_attn.swa_wkv.",
                        ".self_attn.swa_kv_norm.",
                        ".self_attn.swa_gate",
                    )
                )
            )
        missing = required - loaded_params
        if missing:
            raise ValueError(
                f"DeepseekV4DSpine2DraftModel missing required checkpoint tensors: {sorted(missing)}"
            )

    def post_load_weights(self, is_nextn: bool = False, weight_names=None) -> None:
        del is_nextn, weight_names
        for stage in self.stages:
            stage.refresh_mhc_norm_weight_cache()
        if _is_cuda:
            from sglang_dspine.deepseek_v4.hw_profile import get_draft_hw_profile

            hw_prof = get_draft_hw_profile()
            if hw_prof.use_sm90_colmajor_fp8:
                from sglang_dspine.deepseek_v4.fp8_attn import (
                    install_draft_colmajor_fp8_quant,
                )

                count = install_draft_colmajor_fp8_quant(self.stages)
                logger.info(
                    "DSpine2 draft SM90 colmajor FP8 quant installed on %d modules (profile=%s)",
                    count,
                    hw_prof.category,
                )
        self._invalidate_runtime_caches()

    def _remap_weight_name(self, name: str) -> Optional[str]:
        if name.startswith("model."):
            name = name[len("model.") :]
        if name.startswith(("embed.", "embed_tokens.", "head.", "lm_head.")):
            return None
        if "rotary_emb.inv_freq" in name:
            return None
        if name.startswith("selected_prefix_bridge."):
            if name.endswith(
                (
                    "fp32_controls.gate_biases",
                    "fp32_controls.steer_scales",
                )
            ):
                return None
            return name
        if name.startswith("aux_hidden_fusion."):
            return name if self.aux_hidden_fusion is not None else None
        if not name.startswith("mtp."):
            return None

        parts = name.split(".", 2)
        if len(parts) < 3:
            return None
        stage_id, rest = parts[1], parts[2]
        if rest.startswith(("markov_head.", "confidence_head.")):
            return None
        if rest.startswith(("mtp_fusion.", "slot_conv.", "ctx_slot_init.")):
            return f"stages.{stage_id}.{rest}"

        mapped_rest = rest
        mapped_rest = mapped_rest.replace("attn.", "self_attn.", 1)
        mapped_rest = mapped_rest.replace("ffn.", "mlp.", 1)
        mapped_rest = mapped_rest.replace("attn_norm.", "input_layernorm.", 1)
        mapped_rest = mapped_rest.replace("ffn_norm.", "post_attention_layernorm.", 1)
        mapped_rest = mapped_rest.replace(".w1.", ".gate_proj.")
        mapped_rest = mapped_rest.replace(".w2.", ".down_proj.")
        mapped_rest = mapped_rest.replace(".w3.", ".up_proj.")
        mapped_rest = mapped_rest.replace(".gate.tid2eid", ".topk.tid2eid")
        if mapped_rest.endswith(".gate.bias_vl"):
            return None
        mapped_rest = mapped_rest.replace(".gate.bias", ".gate.e_score_correction_bias")
        mapped_rest = mapped_rest.replace(".scale", ".weight_scale_inv")
        return f"stages.{stage_id}.{mapped_rest}"


EntryClass = [DeepseekV4DSpine2DraftModel]
