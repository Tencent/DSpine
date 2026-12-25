"""GLM-5.3-Flash DSpine2 (`Scalar-Sink CLSM-KDA + Pre-MLP Top-16 Spine + Single-E Tail`) Draft Model for SGLang.

Self-contained draft model (`EntryClass = [Glm53DSpine2DraftModel]`) implementing the
generalized 3-pillar `GLM-5.3-Flash DSpine2` parallel drafter (`block_size >= 2`, `0 B/tok`
persistent draft KV) with hardware-adaptive quantization and CUDA-Graph kernel fusion:
  - Arbitrary `block_size >= 2` (`B_PROP = block_size - 1 >= 1`) with online causal cropping
    (`--speculative-num-draft-tokens K`, `2 <= K <= ckpt_block_size`) and dynamic KDA nilpotent
    inverse `(I - L)^{-1}` (`MID = B_PROP // 2`, automatic `(I + L^8)` for `B_PROP > 8`).
  - Universal `DraftHardwareProfile` (`GPUProfile`: `compute` / `inference` / `edge`) governing
    hybrid rowwise FP8 Skinny WGMMA GEMMs, Marlin `MXFP4` (`E2M1 + UE8M0` group-32) execution,
    VRAM-budget-aware `GU_e` Tail lookup caching, and SM80/SM86/CPU BF16 fallback.
  - Unfolded single-matrix `context_proj` (`[4096, 24576]`, -80% weight volume vs 5-layer folded)
    with fused diagonal `layer_fusion_weights` residual + RMSNorm + per-row FP8 quant.
  - `TP = 1, 2, 4, 8, 16` sharded `DSA-MLA` (`64H`, fused dual `qa/kva` RMSNorm, fused FP8 WGMMA
    `w_kc` & `w_vc`), sharded `CLSM-KDA` (`64H`) with compact BF16 AllReduce (-50% comm bytes),
    TP-sharded Dense-12288 SwiGLU FFN, and strided TP-sharded 155K Pass-1 LM Head + `uint32` Top-K merge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton
from sglang.srt.layers.logits_processor import LogitsProcessorOutput

from sglang_dspine.glm53.config import Glm53DSpine2Config
from sglang_dspine.glm53.kernels import (
    DSA3DWeight,
    Glm53LinearWeight,
    _add_and_rmsnorm_fp8_kernel,
    _aux5_rmsnorm_fp8_kernel,
    _ctx5_batched_fp8_wgmma_kernel,
    _ctx5_unfolded_add_rmsnorm_fp8_kernel,
    _dsa_dual_qakva_rmsnorm_fp8_kernel,
    _dsa_mla_combine_sink_kernel,
    _dsa_mla_splitk_indirect_flash_kernel,
    _dsa_pack_qlat_groups_kernel,
    _dsa_wkc_fp8_to_qgrp_kernel,
    _dsa_wvc_fp8_to_oheads_kernel,
    _entry_dual_eh_norm_fp8_kernel,
    _glm53_cand_topk_topp_sample_kernel,
    _glm53_conv2_finish_add_rmsnorm_kernel,
    _glm53_conv2_prep_quant_fp8_kernel,
    _glm53_rmsnorm_bf16_and_fp8_kernel,
    _glm53_slot_init_assemble_kernel,
    _kda_conv4_silu_l2norm_prep_kernel,
    _kda_state_wy_gated_norm_kernel,
    _pack_tp_kda_comm_kernel,
    _pfx7_kv_store_attn_fp8_kernel,
    _qsp_add_quant_fp8_kernel,
    _qsp_core8k_tile_top16_kernel,
    _qsp_rms_writeback_ctx_rmsnorm_kernel,
    _qsp_spine_minimal_fp8_kernel,
    _qsp_top16_parallel_emb_norm_fp8_kernel,
    _reduce_tile_argmax_kernel,
    _silu_bf16_or_fp8_kernel,
    _swiglu_bf16_or_fp8_kernel,
    _tail_add_gu_swiglu_fp8_kernel,
    _tail_cached_gue_add_swiglu_fp8_kernel,
    _tail_emb_norm_fp8_kernel,
    _taps6_fuse_clean_fp8_kernel,
    _wgmma_gather_dot_fp8_or_bf16_kernel,
    choose_dsa_g_tile,
    choose_dsa_split_k,
    glm53_linear,
    load_linear_from_sd,
    max_dsa_split_rows,
    tp_sharded_vocab_topk,
    triton_fast_vocab_topk,
)
from sglang_dspine.hw_profile import (
    DraftHardwareProfile,
    get_draft_hw_profile,
    should_build_gue_cache,
)


@dataclass
class DSAKVPoolDesc:
    """Static CUDA-Graph-safe descriptor for one Target DSA-MLA layer's KV cache pool."""

    kv_buf: torch.Tensor
    kv_scale_buf: torch.Tensor
    stride_kv_page: int = 0
    stride_kv_slot: int = 512
    stride_sc_page: int = 0
    stride_sc_slot: int = 0
    k_global_scale: float = 1.0
    page_size: int = 1
    is_paged_4d: bool = False
    # 0 = BF16/plain-FP8 (512), 1 = Packed 528B DSA FP8, 2 = FP4-MX-Block16, 3 = FP4-E4M3/NVFP4
    kv_quant_mode: int = 0

    @classmethod
    def from_mla_pool_buffer(
        cls,
        kv_buf: torch.Tensor,
        *,
        kv_scale_buf: Optional[torch.Tensor] = None,
        k_global_scale: float = 1.0,
        page_size: int = 1,
        quant_name: str = "unquantized",
    ) -> DSAKVPoolDesc:
        is_4d = kv_buf.ndim == 4
        eff_ps = int(kv_buf.shape[1]) if is_4d else max(1, int(page_size))
        last_dim = int(kv_buf.shape[-1])

        if kv_buf.dtype == torch.float8_e4m3fn and last_dim == 528:
            u8_all = kv_buf.view(torch.uint8)
            sc_f32 = u8_all[..., 512:528].view(torch.float32)
            return cls(
                kv_buf=kv_buf,
                kv_scale_buf=sc_f32,
                stride_kv_page=(kv_buf.stride(0) if is_4d else 0),
                stride_kv_slot=(kv_buf.stride(1) if is_4d else kv_buf.stride(0)),
                stride_sc_page=(sc_f32.stride(0) if is_4d else 0),
                stride_sc_slot=(sc_f32.stride(1) if is_4d else sc_f32.stride(0)),
                k_global_scale=1.0,
                page_size=eff_ps,
                is_paged_4d=is_4d,
                kv_quant_mode=1,
            )

        if kv_scale_buf is not None and last_dim == 256:
            kv_u8 = kv_buf.view(torch.uint8)
            sc_u8 = kv_scale_buf.view(torch.uint8)
            sc_4d = sc_u8.ndim == 4 or (is_4d and sc_u8.ndim == 3)
            mode = 3 if quant_name in ("fp4_e4m3_block16", "nvfp4") else 2
            return cls(
                kv_buf=kv_u8,
                kv_scale_buf=sc_u8,
                stride_kv_page=(kv_u8.stride(0) if is_4d else 0),
                stride_kv_slot=(kv_u8.stride(1) if is_4d else kv_u8.stride(0)),
                stride_sc_page=(sc_u8.stride(0) if sc_4d else 0),
                stride_sc_slot=(sc_u8.stride(1) if sc_4d else sc_u8.stride(0)),
                k_global_scale=float(k_global_scale),
                page_size=eff_ps,
                is_paged_4d=is_4d,
                kv_quant_mode=mode,
            )

        dummy_sc = torch.zeros((4,), device=kv_buf.device, dtype=torch.float32)
        return cls(
            kv_buf=kv_buf,
            kv_scale_buf=dummy_sc,
            stride_kv_page=(kv_buf.stride(0) if is_4d else 0),
            stride_kv_slot=(kv_buf.stride(1) if is_4d else kv_buf.stride(0)),
            stride_sc_page=0,
            stride_sc_slot=0,
            k_global_scale=float(k_global_scale),
            page_size=eff_ps,
            is_paged_4d=is_4d,
            kv_quant_mode=0,
        )


def _rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * w.float()
    ).to(x.dtype)


class Glm53DSpine2GraphWorkspace:
    """Static pre-allocated scratch buffers for zero-allocation CUDA-Graph draft execution."""

    def __init__(
        self,
        max_bs: int,
        cfg: Glm53DSpine2Config,
        device: torch.device,
        *,
        use_fp8: bool = True,
        hw_profile: DraftHardwareProfile,
        local_dsa_heads: int = 64,
        local_kda_heads: int = 64,
        local_d_ff: int = 12288,
        tp_size: int = 1,
        tp_sharded_lm_head: bool = False,
    ):
        B = cfg.num_proposals  # B_PROP >= 1
        H = cfg.hidden_size
        L = cfg.num_hidden_layers
        K_sel = cfg.k_sel
        K_cand_cap = max(2048, int(cfg.pass1_topk_cand))
        max_rows = max_bs * B
        max_snd = max(1, max_bs * max(0, B - 1))
        block_b_kda = max(8, triton.next_power_of_2(B))

        g_tile = choose_dsa_g_tile(local_dsa_heads, B)
        n_h_groups = local_dsa_heads // g_tile
        m_grp = B * g_tile
        dsa_block_m = max(64, triton.next_power_of_2(m_grp))

        n_tiles_core = triton.cdiv(int(cfg.qsp_core_k), 512)
        top_m = max(1, int(cfg.qsp_top_m))
        qsp_cand_cap = n_tiles_core * top_m

        self.max_bs = max_bs
        self.use_fp8 = use_fp8
        self.k_cand = min(int(cfg.pass1_topk_cand), int(cfg.vocab_size))
        self.block_b_kda = block_b_kda
        self.g_tile = g_tile
        self.n_h_groups = n_h_groups
        self.m_grp = m_grp
        self.dsa_block_m = dsa_block_m
        self.n_tiles_core = n_tiles_core
        self.top_m = top_m
        self.qsp_cand_cap = qsp_cand_cap
        self.qsp_pad_cand = triton.next_power_of_2(max(16, qsp_cand_cap))

        self.dummy_u8 = torch.zeros((16,), device=device, dtype=torch.uint8)
        self.dummy_bf16 = torch.zeros((16,), device=device, dtype=torch.bfloat16)
        self.dummy_f32 = torch.zeros((16,), device=device, dtype=torch.float32)
        self.zeros_bnd_x = torch.zeros((max_bs, 3, H), device=device, dtype=torch.bfloat16)
        self.zeros_bnd_val = torch.zeros((max_bs, 3), device=device, dtype=torch.bool)

        # Entry & Unfolded Context scratch
        self.aux_norm_cat = torch.empty((max_bs, 5 * H), device=device, dtype=torch.bfloat16)
        self.aux_norm_sc = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.aux_lat_bf = torch.empty(
            (max_bs, cfg.aux_fusion_rank), device=device, dtype=torch.bfloat16
        )
        self.aux_lat_sc = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.h_fused_bf = torch.empty((max_bs, H), device=device, dtype=torch.bfloat16)
        self.taps6_bf = (
            torch.empty((max_bs, 6 * H), device=device, dtype=torch.bfloat16)
            if (cfg.use_per_layer_ctx_inject and not use_fp8)
            else self.dummy_bf16
        )
        self.taps6_sc = torch.empty((max_bs,), device=device, dtype=torch.float32)

        self.mtp_cat = torch.empty((max_bs, 2 * H), device=device, dtype=torch.bfloat16)
        self.si_cat = torch.empty((max_bs, 2 * H), device=device, dtype=torch.bfloat16)
        self.mtp_sc = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.si_sc = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.anc_rms = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.si_lat_bf = (
            torch.empty(
                (max_bs, (B - 1) * cfg.ctx_slot_rank), device=device, dtype=torch.bfloat16
            )
            if B > 1
            else self.dummy_bf16
        )

        self.ctx5_norm = (
            torch.empty((L, max_bs, H), device=device, dtype=torch.bfloat16)
            if cfg.use_per_layer_ctx_inject
            else self.dummy_bf16
        )
        self.ctx5_sc = (
            torch.empty((L, max_bs), device=device, dtype=torch.float32)
            if cfg.use_per_layer_ctx_inject
            else self.dummy_f32
        )
        self.ctx5_deltas = (
            torch.empty((L, max_bs, H), device=device, dtype=torch.bfloat16)
            if cfg.use_per_layer_ctx_inject
            else self.dummy_bf16
        )

        self.h_buf = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.hn_buf = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.hn_conv = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)

        max_xq_cols = max(local_d_ff, H, local_dsa_heads * 256, local_kda_heads * 128)
        if use_fp8:
            self.aux_norm_fp8 = torch.empty(
                (max_bs, 5 * H), device=device, dtype=torch.float8_e4m3fn
            )
            self.aux_lat_fp8 = torch.empty(
                (max_bs, cfg.aux_fusion_rank), device=device, dtype=torch.float8_e4m3fn
            )
            self.taps6_fp8 = (
                torch.empty((max_bs, 6 * H), device=device, dtype=torch.float8_e4m3fn)
                if cfg.use_per_layer_ctx_inject
                else self.dummy_bf16
            )
            self.ctx5_fp8 = (
                torch.empty((L, max_bs, H), device=device, dtype=torch.float8_e4m3fn)
                if cfg.use_per_layer_ctx_inject
                else self.dummy_bf16
            )
            self.mtp_cat_fp8 = torch.empty(
                (max_bs, 2 * H), device=device, dtype=torch.float8_e4m3fn
            )
            self.si_cat_fp8 = torch.empty(
                (max_bs, 2 * H), device=device, dtype=torch.float8_e4m3fn
            )
            self.xq_fp8 = torch.empty(
                (max_rows, max_xq_cols), device=device, dtype=torch.float8_e4m3fn
            )
            self.qsp_snd_fp8 = torch.empty(
                (max_snd, H), device=device, dtype=torch.float8_e4m3fn
            )
            self.qsp_u_fp8 = torch.empty(
                (max_rows, cfg.qsp_spine_dim), device=device, dtype=torch.float8_e4m3fn
            )
            self.scratch_fp8 = torch.empty(
                (max_rows, max(6 * H, max_xq_cols)),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            self.qlora_fp8 = torch.empty(
                (max_rows, cfg.dsa_q_lora_rank),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            self.o_lat_fp8 = torch.empty(
                (max_rows, local_dsa_heads, 512),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            self.tail_hn_fp8 = torch.empty(
                (max_rows, H), device=device, dtype=torch.float8_e4m3fn
            )
            self.tail_en_fp8 = torch.empty(
                (max_bs, H), device=device, dtype=torch.float8_e4m3fn
            )
            self.tail_swiglu_fp8 = torch.empty(
                (max_bs, cfg.tail_intermediate_size),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            self.tail_mn_fp8 = (
                torch.empty((max_bs, H), device=device, dtype=torch.float8_e4m3fn)
                if cfg.tail_use_self_attn
                else self.dummy_bf16
            )
            self.tail_ao_fp8 = (
                torch.empty((max_bs, H), device=device, dtype=torch.float8_e4m3fn)
                if cfg.tail_use_self_attn
                else self.dummy_bf16
            )
        else:
            self.aux_norm_fp8 = self.dummy_bf16
            self.aux_lat_fp8 = self.dummy_bf16
            self.taps6_fp8 = self.dummy_bf16
            self.ctx5_fp8 = self.dummy_bf16
            self.mtp_cat_fp8 = self.dummy_bf16
            self.si_cat_fp8 = self.dummy_bf16
            self.xq_fp8 = self.dummy_bf16
            self.qsp_snd_fp8 = self.dummy_bf16
            self.qsp_u_fp8 = self.dummy_bf16
            self.scratch_fp8 = None
            self.qlora_fp8 = self.dummy_bf16
            self.o_lat_fp8 = self.dummy_bf16
            self.tail_hn_fp8 = self.dummy_bf16
            self.tail_en_fp8 = self.dummy_bf16
            self.tail_swiglu_fp8 = self.dummy_bf16
            self.tail_mn_fp8 = self.dummy_bf16
            self.tail_ao_fp8 = self.dummy_bf16

        self.xq_sc = torch.empty((max_rows * 4,), device=device, dtype=torch.float32)
        self.qlora_sc = torch.empty((max_rows,), device=device, dtype=torch.float32)
        self.qlora_bf16 = torch.empty(
            (max_rows, cfg.dsa_q_lora_rank), device=device, dtype=torch.bfloat16
        )
        self.c_in_bf16 = torch.empty(
            (max_bs, B, cfg.dsa_kv_lora_rank), device=device, dtype=torch.bfloat16
        )
        self.qsp_snd_sc = torch.empty((max_snd,), device=device, dtype=torch.float32)
        self.qsp_u_sc = torch.empty((max_rows,), device=device, dtype=torch.float32)
        self.scratch_sc = torch.empty(
            (max_rows * 4,), device=device, dtype=torch.float32
        )

        # DSA-MLA scratch
        split_rows = max_dsa_split_rows(max_bs, hw_profile.num_sms, n_h_groups)
        self.q_grp = torch.empty(
            (max_bs, n_h_groups, m_grp, 512), device=device, dtype=torch.bfloat16
        )
        self.o_part = torch.empty(
            (split_rows, m_grp, 512), device=device, dtype=torch.float32
        )
        self.lse_part = torch.empty(
            (split_rows, m_grp), device=device, dtype=torch.float32
        )
        self.o_lat_hfirst = (
            torch.empty(
                (local_dsa_heads * max_rows, 512), device=device, dtype=torch.bfloat16
            )
            if not use_fp8
            else self.dummy_bf16
        )
        self.o_lat_sc = torch.empty(
            (max_rows, local_dsa_heads), device=device, dtype=torch.float32
        )
        self.o_heads_bf16 = torch.empty(
            (max_rows, local_dsa_heads * 256), device=device, dtype=torch.bfloat16
        )
        self.sink_mass = torch.empty(
            (max_rows, local_dsa_heads), device=device, dtype=torch.float32
        )
        self.sink_dot_local = torch.empty(
            (max_rows, 1), device=device, dtype=torch.float32
        )
        self.mlp_act_bf = torch.empty(
            (max_rows, local_d_ff), device=device, dtype=torch.bfloat16
        )

        # Channel-Wise CLSM-KDA scratch
        self.kda_fg_in = torch.empty(
            (2, max_rows, 128), device=device, dtype=torch.bfloat16
        )
        self.kda_qk_dec = torch.empty(
            (max_bs, local_kda_heads, 2 * block_b_kda, 128),
            device=device,
            dtype=torch.float32,
        )
        self.kda_q_sc = torch.empty(
            (max_bs, local_kda_heads, B, 128), device=device, dtype=torch.float32
        )
        self.kda_k = torch.empty(
            (max_bs, local_kda_heads, B, 128), device=device, dtype=torch.float32
        )
        self.kda_v = torch.empty(
            (max_bs, local_kda_heads, B, 128), device=device, dtype=torch.float32
        )
        self.kda_cg = torch.empty(
            (max_bs, local_kda_heads, B, 128), device=device, dtype=torch.float32
        )
        self.kda_beta = torch.empty(
            (max_bs, local_kda_heads, B), device=device, dtype=torch.float32
        )
        self.kda_ogated = torch.empty(
            (max_rows, local_kda_heads * 128), device=device, dtype=torch.bfloat16
        )

        # Compact BF16 / FP32 TP AllReduce scratch
        if tp_size > 1:
            if cfg.bf16_tp_comm:
                self.tp_comm_bf16: Optional[torch.Tensor] = torch.zeros(
                    (max_rows, 2 * H + 2), device=device, dtype=torch.bfloat16
                )
                self.tp_comm_f32: Optional[torch.Tensor] = None
            else:
                self.tp_comm_bf16 = None
                self.tp_comm_f32 = torch.zeros(
                    (max_rows, 2 * H + 1), device=device, dtype=torch.float32
                )
        else:
            self.tp_comm_bf16 = None
            self.tp_comm_f32 = None

        # Pre-MLP Top-16 Minimal Spine scratch
        self.qsp_hq_n = torch.empty((max_snd, H), device=device, dtype=torch.bfloat16)
        self.qsp_hq_flat = (
            torch.empty((max_snd, H), device=device, dtype=torch.bfloat16)
            if not use_fp8
            else self.dummy_bf16
        )
        self.qsp_vact = torch.empty(
            (max_snd, cfg.qsp_translator_rank), device=device, dtype=torch.bfloat16
        )
        self.qsp_vact_fp8 = (
            torch.empty(
                (max_snd, cfg.qsp_translator_rank),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            if use_fp8
            else self.dummy_bf16
        )
        self.qsp_vact_sc = torch.empty((max_snd,), device=device, dtype=torch.float32)
        self.qsp_top_vals = torch.empty(
            (max_snd, qsp_cand_cap), device=device, dtype=torch.float32
        )
        self.qsp_top_ids = torch.empty(
            (max_snd, qsp_cand_cap), device=device, dtype=torch.int32
        )
        self.qsp_en_bf = (
            torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
            if not use_fp8
            else self.dummy_bf16
        )
        self.qsp_hn_bf = (
            torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
            if not use_fp8
            else self.dummy_bf16
        )
        self.qsp_u_bf = (
            torch.empty(
                (max_rows, cfg.qsp_spine_dim), device=device, dtype=torch.bfloat16
            )
            if not use_fp8
            else self.dummy_bf16
        )

        # Pass-1 Fast / TP-Sharded Top-K & Single-Vocab `E` Tail scratch
        self.stage1_vals = torch.empty(
            (max_rows, 3072), device=device, dtype=torch.float32
        )
        self.stage1_ids = torch.empty(
            (max_rows, 3072), device=device, dtype=torch.int32
        )
        if tp_sharded_lm_head and tp_size > 1:
            self.tp_local_pkt: Optional[torch.Tensor] = torch.empty(
                (max_rows * K_cand_cap,), device=device, dtype=torch.uint32
            )
            self.tp_gather_pkt: Optional[torch.Tensor] = torch.empty(
                (tp_size * max_rows * K_cand_cap,), device=device, dtype=torch.uint32
            )
            self.tp_cand_buf: Optional[torch.Tensor] = torch.empty(
                (max_rows * K_cand_cap,), device=device, dtype=torch.int32
            )
        else:
            self.tp_local_pkt = None
            self.tp_gather_pkt = None
            self.tp_cand_buf = None

        self.tail_hn_pre = torch.empty(
            (max_bs, B, H), device=device, dtype=torch.bfloat16
        )
        self.tail_hn_sc = torch.empty((max_rows,), device=device, dtype=torch.float32)
        self.tail_en_bf16 = torch.empty(
            (max_bs, H), device=device, dtype=torch.bfloat16
        )
        self.tail_en_sc = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.tail_swiglu_bf16 = torch.empty(
            (max_bs, cfg.tail_intermediate_size),
            device=device,
            dtype=torch.bfloat16,
        )
        self.tail_swiglu_sc = torch.empty((max_bs,), device=device, dtype=torch.float32)

        if cfg.tail_use_self_attn:
            self.tail_m = torch.empty((max_bs, H), device=device, dtype=torch.bfloat16)
            self.tail_mn_bf16 = torch.empty(
                (max_bs, H), device=device, dtype=torch.bfloat16
            )
            self.tail_mn_sc = torch.empty((max_bs,), device=device, dtype=torch.float32)
            self.tail_ao_bf16 = torch.empty(
                (max_bs, H), device=device, dtype=torch.bfloat16
            )
            self.tail_ao_sc = torch.empty((max_bs,), device=device, dtype=torch.float32)
            self.tail_k = torch.empty(
                (max_bs, B, H), device=device, dtype=torch.float32
            )
            self.tail_v = torch.empty(
                (max_bs, B, H), device=device, dtype=torch.float32
            )
        else:
            self.tail_m = self.dummy_bf16
            self.tail_mn_bf16 = self.dummy_bf16
            self.tail_mn_sc = self.dummy_f32
            self.tail_ao_bf16 = self.dummy_bf16
            self.tail_ao_sc = self.dummy_f32
            self.tail_k = self.dummy_f32
            self.tail_v = self.dummy_f32

        n_tiles_max = (K_cand_cap + 15) // 16
        self.cand_scores = torch.empty(
            (max_bs, K_cand_cap), device=device, dtype=torch.float32
        )
        self.tmax_val = torch.empty(
            (max_bs, n_tiles_max), device=device, dtype=torch.float32
        )
        self.tmax_tok = torch.empty(
            (max_bs, n_tiles_max), device=device, dtype=torch.int64
        )
        self.cur_tok = torch.empty((max_bs,), device=device, dtype=torch.int64)
        self.out_toks = torch.empty((max_bs, B), device=device, dtype=torch.int64)
        self.cand_ids_out = torch.empty(
            (max_bs, B, self.k_cand), device=device, dtype=torch.int32
        )
        self.cand_probs_out = torch.empty(
            (max_bs, B, self.k_cand), device=device, dtype=torch.float32
        )
        self.ones_cnt = torch.full((max_bs,), K_sel, device=device, dtype=torch.int32)
        self.zeros_min_p = torch.zeros((max_bs,), device=device, dtype=torch.float32)


class Glm53DSpine2DraftModel(nn.Module):
    """SGLang Draft Model for `GLM-5.3-Flash DSpine2`."""

    def __init__(
        self,
        config,
        quant_config=None,
        prefix: str = "",
        *,
        active_block_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.hf_config = config
        parsed = (
            config
            if isinstance(config, Glm53DSpine2Config)
            else Glm53DSpine2Config.from_hf_config(config)
        )
        if active_block_size is not None:
            parsed = parsed.with_active_block_size(active_block_size)
        self.cfg = parsed
        self.block_size = self.cfg.block_size
        self.num_proposals = self.cfg.num_proposals
        self._raw_state: Dict[str, torch.Tensor] = {}
        self._packed: bool = False
        self._ws: Optional[Glm53DSpine2GraphWorkspace] = None
        self._tp_rank: int = 0
        self._tp_size: int = 1
        self._tp_group: Any = None
        self._all_reduce_fn: Any = None
        self._all_gather_fn: Any = None
        self._local_dsa_heads: int = self.cfg.dsa_num_heads
        self._local_kda_heads: int = self.cfg.kda_num_heads
        self._local_d_ff: int = self.cfg.dense_intermediate_size
        self._tp_sharded_mlp: bool = False
        self._tp_sharded_lm_head: bool = False
        self._lm_head_strided: bool = False
        self._has_gue_cache: bool = False
        self._gue_is_fp8: bool = False
        self.tail_gue_fp8: Optional[torch.Tensor] = None
        self.tail_gue_sc: Optional[torch.Tensor] = None
        self.tail_gue_bf16: Optional[torch.Tensor] = None
        self.use_fp8: bool = False
        self.embed_w: Optional[torch.Tensor] = None
        self.lm_head_bf16: Optional[torch.Tensor] = None
        self.w_lm_head: Optional[Glm53LinearWeight] = None
        self.w_lm_head_shard: Optional[Glm53LinearWeight] = None
        self.w_ctx5_fp8_row: Optional[torch.Tensor] = None
        self.w_ctx5_sc: Optional[torch.Tensor] = None
        self._hw_profile: DraftHardwareProfile = get_draft_hw_profile()
        self.register_buffer(
            "_anchor_dummy", torch.zeros((1,), dtype=torch.bfloat16), persistent=False
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        for name, tensor in weights:
            clean = name[len("model.") :] if name.startswith("model.") else name
            self._raw_state[clean] = tensor.detach()

    def _build_tail_gue_cache_if_budget_allows(self, dev: torch.device) -> None:
        """Precompute `GU_e = w_tail_gu_e(embed_norm(embed_w))` when VRAM budget permits."""
        if (
            self.cfg.tail_mode != "causal_dual"
            or self.w_tail_gu_e is None
            or self.embed_w is None
        ):
            return
        V = self.cfg.vocab_size
        two_dt = 2 * self.cfg.tail_intermediate_size
        store_fp8 = bool(self.use_fp8 and dev.type == "cuda")
        cache_bytes = V * two_dt * (1 if store_fp8 else 2) + (V * 4 if store_fp8 else 0)

        if dev.type == "cuda":
            ok, _avail = should_build_gue_cache(dev, cache_bytes, self._hw_profile)
            if not ok:
                return
        elif self._hw_profile.gue_cache_mode != "on":
            return

        eps = self.cfg.rms_norm_eps
        chunk = 8192
        if store_fp8:
            gue_q = torch.empty((V, two_dt), device=dev, dtype=torch.float8_e4m3fn)
            gue_s = torch.empty((V,), device=dev, dtype=torch.float32)
            for i0 in range(0, V, chunk):
                i1 = min(V, i0 + chunk)
                en_c = _rmsnorm_ref(self.embed_w[i0:i1], self.tail_emb_norm_w, eps)
                gu_c = glm53_linear(
                    en_c, self.w_tail_gu_e, hw_profile=self._hw_profile
                )
                sc_c = (gu_c.float().abs().amax(dim=1) / 448.0).clamp_min(1.0e-12)
                gue_s[i0:i1] = sc_c
                gue_q[i0:i1] = (
                    (gu_c.float() / sc_c[:, None])
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                )
            self.tail_gue_fp8 = gue_q
            self.tail_gue_sc = gue_s
            self._gue_is_fp8 = True
            self._has_gue_cache = True
            self.w_tail_gu_e = None
        else:
            gue_bf = torch.empty((V, two_dt), device=dev, dtype=torch.bfloat16)
            for i0 in range(0, V, chunk):
                i1 = min(V, i0 + chunk)
                en_c = _rmsnorm_ref(self.embed_w[i0:i1], self.tail_emb_norm_w, eps)
                gue_bf[i0:i1] = glm53_linear(
                    en_c, self.w_tail_gu_e, hw_profile=self._hw_profile
                )
            self.tail_gue_bf16 = gue_bf
            self._gue_is_fp8 = False
            self._has_gue_cache = True
            self.w_tail_gu_e = None

    @torch.no_grad()
    def bind_target_vocab_and_pack(
        self,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        device: Optional[torch.device] = None,
        use_fp8: Optional[bool] = None,
        max_bs: int = 64,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group: Any = None,
        all_reduce_fn: Any = None,
        all_gather_fn: Any = None,
        hw_profile: Optional[DraftHardwareProfile] = None,
    ) -> None:
        if self._packed:
            return
        cfg = self.cfg
        dev = (
            device if device is not None else self._anchor_dummy.device
        ) or embed_weight.device
        self._device = dev
        self._hw_profile = (
            hw_profile if hw_profile is not None else get_draft_hw_profile(dev)
        )

        if tp_size not in (1, 2, 4, 8, 16):
            raise ValueError(
                f"Glm53DSpine2DraftModel supports tp_size in (1, 2, 4, 8, 16), got {tp_size}."
            )
        if cfg.dsa_num_heads % tp_size != 0 or cfg.kda_num_heads % tp_size != 0:
            raise ValueError(
                f"tp_size={tp_size} must divide dsa_num_heads={cfg.dsa_num_heads} and kda_num_heads={cfg.kda_num_heads}."
            )
        self._tp_rank = int(tp_rank)
        self._tp_size = int(tp_size)
        self._tp_group = tp_group
        self._all_reduce_fn = all_reduce_fn
        self._all_gather_fn = all_gather_fn
        self._local_dsa_heads = cfg.dsa_num_heads // tp_size
        self._local_kda_heads = cfg.kda_num_heads // tp_size

        want_fp8 = cfg.use_fp8_weights if use_fp8 is None else bool(use_fp8)
        probe_w = Glm53LinearWeight.from_bf16(
            torch.zeros((16, 64), device=dev, dtype=torch.bfloat16),
            use_fp8=want_fp8 and self._hw_profile.supports_fp8,
            fast_rtn=True,
        )
        self.use_fp8 = probe_w.use_fp8
        use_marlin = bool(dev.type == "cuda" and self._hw_profile.supports_marlin_fp4)

        H = cfg.hidden_size
        B = cfg.num_proposals
        sd = self._raw_state

        def _req(key: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            if key not in sd:
                raise KeyError(
                    f"Missing required GLM-5.3 DSpine2 checkpoint tensor: {key!r}"
                )
            return sd[key].to(device=dev, dtype=dtype).contiguous()

        self.embed_w = (
            embed_weight.detach()
            .to(device=dev, dtype=torch.bfloat16)[: cfg.vocab_size]
            .contiguous()
        )
        head_bf16 = (
            lm_head_weight.detach()
            .to(device=dev, dtype=torch.bfloat16)[: cfg.vocab_size]
            .contiguous()
        )
        self.w_lm_head = Glm53LinearWeight.from_bf16(
            head_bf16, use_fp8=self.use_fp8, fast_rtn=True
        )
        self.lm_head_bf16 = None if self.use_fp8 else head_bf16

        can_tp_lm = (
            tp_size > 1
            and cfg.tp_shard_lm_head
            and (tp_group is not None or all_gather_fn is not None)
            and (cfg.vocab_size % tp_size == 0)
            and ((not self.use_fp8) or ((cfg.vocab_size // tp_size) % 16 == 0))
        )
        self._tp_sharded_lm_head = can_tp_lm
        if can_tp_lm:
            v_shard = cfg.vocab_size // tp_size
            strided = (
                self._hw_profile.category != "edge" and cfg.vocab_size <= 262144
            )
            self._lm_head_strided = strided
            if self.w_lm_head.mode == "fp8":
                assert (
                    self.w_lm_head.w_fp8_row is not None
                    and self.w_lm_head.scale_1d is not None
                )
                if strided:
                    wq_s = self.w_lm_head.w_fp8_row[tp_rank::tp_size].contiguous()
                    sc_s = self.w_lm_head.scale_1d[tp_rank::tp_size].contiguous()
                else:
                    v0 = tp_rank * v_shard
                    v1 = v0 + v_shard
                    wq_s = self.w_lm_head.w_fp8_row[v0:v1]
                    sc_s = self.w_lm_head.scale_1d[v0:v1]
                self.w_lm_head_shard = Glm53LinearWeight(
                    mode="fp8",
                    out_features=v_shard,
                    in_features=H,
                    w_fp8_row=wq_s,
                    w_fp8_col=wq_s.t(),
                    scale_1d=sc_s,
                    scale_2d=sc_s.view(1, v_shard),
                    backend=self.w_lm_head.backend,
                )
            else:
                assert self.w_lm_head.w_bf16 is not None
                wb_s = (
                    self.w_lm_head.w_bf16[tp_rank::tp_size].contiguous()
                    if strided
                    else self.w_lm_head.w_bf16[
                        tp_rank * v_shard : (tp_rank + 1) * v_shard
                    ].contiguous()
                )
                self.w_lm_head_shard = Glm53LinearWeight(
                    mode="bf16",
                    out_features=v_shard,
                    in_features=H,
                    w_bf16=wb_s,
                )
        else:
            self.w_lm_head_shard = None

        # 1. Entry & Unfolded 5-Layer Target Context (`[H, 6*H]`, -80% weight volume!)
        self.aux_norm_w = torch.stack(
            [_req(f"aux_fusion.norms.{i}.weight") for i in range(5)], dim=0
        ).contiguous()
        self.w_aux_down = load_linear_from_sd(
            sd, "aux_fusion.down.weight", dev, use_fp8=self.use_fp8, use_marlin=use_marlin
        )
        self.w_aux_up = load_linear_from_sd(
            sd, "aux_fusion.up.weight", dev, use_fp8=self.use_fp8, use_marlin=use_marlin
        )

        self.mtp_enorm_w = _req("mtp_slot0.enorm.weight")
        self.mtp_hnorm_w = _req("mtp_slot0.hnorm.weight")
        self.w_mtp_eh_folded = load_linear_from_sd(
            sd,
            "mtp_slot0.eh_proj.weight",
            dev,
            use_fp8=self.use_fp8,
            use_marlin=use_marlin,
            row_fold=_req("mtp_slot0.gate", torch.float32),
        )

        if B > 1:
            n_snd = B - 1
            self.si_enorm_w = _req("slot_init.enorm.weight")
            self.si_hnorm_w = _req("slot_init.hnorm.weight")
            self.w_si_down: Optional[Glm53LinearWeight] = load_linear_from_sd(
                sd,
                "slot_init.down.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
                row_slice=slice(0, n_snd * cfg.ctx_slot_rank),
            )
            self.si_up_bmm: Optional[torch.Tensor] = (
                _req("slot_init.up")[:n_snd].contiguous()
            )
            self.si_slot_embed: Optional[torch.Tensor] = (
                _req("slot_init.slot_embed")[:n_snd].contiguous()
            )
        else:
            self.si_enorm_w = self.mtp_enorm_w
            self.si_hnorm_w = self.mtp_hnorm_w
            self.w_si_down = None
            self.si_up_bmm = None
            self.si_slot_embed = None

        if cfg.use_per_layer_ctx_inject:
            self.w_context_proj: Optional[Glm53LinearWeight] = load_linear_from_sd(
                sd,
                "context_proj.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
            )
            self.ctx_fusion_probs: Optional[torch.Tensor] = F.softmax(
                _req("layer_fusion_weights", torch.float32), dim=-1
            ).contiguous()
            self.context_norm_w: Optional[torch.Tensor] = _req("context_norm.weight")
        else:
            self.w_context_proj = None
            self.ctx_fusion_probs = None
            self.context_norm_w = None

        # 2. Backbone Layers (TP-sharded DSA-MLA + Channel-Wise CLSM-KDA + TP-sharded/replicated SwiGLU FFN)
        dh0 = self._tp_rank * self._local_dsa_heads
        dh1 = dh0 + self._local_dsa_heads
        kh0 = self._tp_rank * self._local_kda_heads
        kh1 = kh0 + self._local_kda_heads
        d_nope = cfg.dsa_qk_nope_head_dim
        d_v = cfg.dsa_v_head_dim
        kda_hd = cfg.kda_head_dim
        b_pad = ((self._local_kda_heads + 15) // 16) * 16

        can_shard_mlp = (
            tp_size > 1
            and cfg.tp_shard_mlp
            and (cfg.dense_intermediate_size % (tp_size * 64) == 0)
        )
        self._tp_sharded_mlp = can_shard_mlp
        self._local_d_ff = (
            cfg.dense_intermediate_size // tp_size
            if can_shard_mlp
            else cfg.dense_intermediate_size
        )
        mlp_slice = (
            slice(
                self._tp_rank * self._local_d_ff,
                (self._tp_rank + 1) * self._local_d_ff,
            )
            if can_shard_mlp
            else None
        )

        self.layer_packs: List[Dict[str, Any]] = []
        for li in range(cfg.num_hidden_layers):
            p = f"layers.{li}"
            lp: Dict[str, Any] = {
                "layer_idx": li,
                "dsa_target_layer": int(cfg.dsa_target_layers[li]),
                "in_norm_w": _req(f"{p}.input_layernorm.weight"),
                "post_norm_w": _req(f"{p}.post_attention_layernorm.weight"),
            }
            if cfg.use_per_layer_ctx_inject:
                lp["w_ctx_inject_folded"] = load_linear_from_sd(
                    sd,
                    f"{p}.ctx_inject_proj.weight",
                    dev,
                    use_fp8=self.use_fp8,
                    use_marlin=use_marlin,
                    row_fold=_req(f"{p}.ctx_inject_gate", torch.float32),
                )
            else:
                lp["w_ctx_inject_folded"] = None

            if cfg.use_sublayer_conv:
                lp["attn_conv_base"] = _req(f"{p}.attn_conv.base_kernel")
                lp["w_attn_conv_proj"] = load_linear_from_sd(
                    sd,
                    f"{p}.attn_conv.kernel_projection.weight",
                    dev,
                    use_fp8=self.use_fp8,
                    use_marlin=use_marlin,
                )
                lp["mlp_conv_base"] = _req(f"{p}.mlp_conv.base_kernel")
                lp["w_mlp_conv_proj"] = load_linear_from_sd(
                    sd,
                    f"{p}.mlp_conv.kernel_projection.weight",
                    dev,
                    use_fp8=self.use_fp8,
                    use_marlin=use_marlin,
                )
            else:
                lp["attn_conv_base"] = None
                lp["w_attn_conv_proj"] = None
                lp["mlp_conv_base"] = None
                lp["w_mlp_conv_proj"] = None

            q_a_w = load_linear_from_sd(
                sd, f"{p}.dsa_reader.q_a_proj.weight", dev, use_fp8=self.use_fp8, use_marlin=use_marlin
            )
            kv_a_w = load_linear_from_sd(
                sd, f"{p}.dsa_reader.kv_a_proj.weight", dev, use_fp8=self.use_fp8, use_marlin=use_marlin
            )
            lp["w_dsa_qkva"] = Glm53LinearWeight.concat_rows(
                [q_a_w, kv_a_w], use_fp8=self.use_fp8, use_marlin=use_marlin
            )
            lp["dsa_qa_norm_w"] = _req(f"{p}.dsa_reader.q_a_layernorm.weight")
            lp["dsa_kva_norm_w"] = _req(f"{p}.dsa_reader.kv_a_layernorm.weight")

            lp["w_dsa_qb"] = load_linear_from_sd(
                sd,
                f"{p}.dsa_reader.q_b_proj.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
                row_slice=slice(dh0 * d_nope, dh1 * d_nope),
            )
            lp["dsa_wkc"] = DSA3DWeight.load_wkc(
                sd,
                f"{p}.dsa_reader.w_kc",
                dev,
                head_slice=slice(dh0, dh1),
                use_fp8=self.use_fp8,
            )
            lp["dsa_wvc"] = DSA3DWeight.load_wvc(
                sd,
                f"{p}.dsa_reader.w_vc",
                dev,
                head_slice=slice(dh0, dh1),
                use_fp8=self.use_fp8,
            )
            sink_key = f"{p}.dsa_reader.sink_logits"
            lp["dsa_sink_logits"] = (
                _req(sink_key, torch.float32)[dh0:dh1].contiguous()
                if sink_key in sd
                else torch.zeros(
                    (self._local_dsa_heads,), device=dev, dtype=torch.float32
                )
            )
            lp["w_dsa_o"] = load_linear_from_sd(
                sd,
                f"{p}.dsa_reader.o_proj.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
                col_slice=slice(dh0 * d_v, dh1 * d_v),
            )

            # Channel-Wise CLSM-KDA reader (`layers.{3, 4}`)
            k_lid = (
                cfg.kda_layer_map[li]
                if (cfg.enable_clsm_kda and li < len(cfg.kda_layer_map))
                else None
            )
            k_mode = (
                cfg.kda_modes[li]
                if (cfg.enable_clsm_kda and li < len(cfg.kda_modes))
                else "none"
            )
            if (
                cfg.enable_clsm_kda
                and k_lid is not None
                and k_mode in ("readonly", "inblock_wy")
            ):
                is_wy = k_mode == "inblock_wy"
                lp["has_kda"] = True
                lp["kda_is_wy"] = is_wy
                lp["kda_target_layer"] = int(k_lid)
                q_s = slice(kh0 * kda_hd, kh1 * kda_hd)

                q_w = load_linear_from_sd(
                    sd, f"{p}.kda_reader.q_proj.weight", dev, use_fp8=self.use_fp8, row_slice=q_s
                )
                ga_w = load_linear_from_sd(
                    sd, f"{p}.kda_reader.g_a_proj.weight", dev, use_fp8=self.use_fp8
                )
                gb_w = _req(f"{p}.kda_reader.g_b_proj.weight")[q_s]

                if is_wy:
                    k_w = load_linear_from_sd(
                        sd, f"{p}.kda_reader.k_proj.weight", dev, use_fp8=self.use_fp8, row_slice=q_s
                    )
                    v_w = load_linear_from_sd(
                        sd, f"{p}.kda_reader.v_proj.weight", dev, use_fp8=self.use_fp8, row_slice=q_s
                    )
                    b_w = load_linear_from_sd(
                        sd,
                        f"{p}.kda_reader.b_proj.weight",
                        dev,
                        use_fp8=self.use_fp8,
                        row_slice=slice(kh0, kh1),
                        pad_rows=(b_pad - self._local_kda_heads),
                    )
                    fa_w = load_linear_from_sd(
                        sd, f"{p}.kda_reader.f_a_proj.weight", dev, use_fp8=self.use_fp8
                    )
                    fb_w = _req(f"{p}.kda_reader.f_b_proj.weight")[q_s]

                    lp["w_kda_main"] = Glm53LinearWeight.concat_rows(
                        [q_w, k_w, v_w, b_w, fa_w, ga_w], use_fp8=self.use_fp8
                    )
                    lp["kda_b_pad"] = b_pad
                    lp["kda_fg_b_bmm"] = torch.stack(
                        [fb_w.t(), gb_w.t()], dim=0
                    ).contiguous()
                    lp["w_kda_bnd"] = Glm53LinearWeight.concat_rows(
                        [q_w, k_w, v_w], use_fp8=self.use_fp8
                    )
                    if cfg.kda_use_conv_silu:
                        qcw = _req(
                            f"{p}.kda_reader.q_conv_weight", torch.float32
                        ).reshape(-1, 4)[q_s]
                        kcw = _req(
                            f"{p}.kda_reader.k_conv_weight", torch.float32
                        ).reshape(-1, 4)[q_s]
                        vcw = _req(
                            f"{p}.kda_reader.v_conv_weight", torch.float32
                        ).reshape(-1, 4)[q_s]
                        lp["kda_conv_w"] = torch.cat(
                            [qcw, kcw, vcw], dim=0
                        ).contiguous()
                    else:
                        lp["kda_conv_w"] = self._anchor_dummy
                    lp["kda_dt_bias"] = (
                        _req(f"{p}.kda_reader.dt_bias", torch.float32)
                        .reshape(-1)[q_s]
                        .contiguous()
                    )
                    lp["kda_a_log"] = (
                        _req(f"{p}.kda_reader.A_log", torch.float32)
                        .reshape(-1)[kh0:kh1]
                        .contiguous()
                    )
                else:
                    lp["w_kda_main"] = Glm53LinearWeight.concat_rows(
                        [q_w, ga_w], use_fp8=self.use_fp8
                    )
                    lp["kda_b_pad"] = 0
                    lp["kda_gb_t"] = gb_w.t().contiguous()
                    lp["w_kda_bnd"] = q_w
                    lp["kda_conv_w"] = (
                        _req(f"{p}.kda_reader.q_conv_weight", torch.float32)
                        .reshape(-1, 4)[q_s]
                        .contiguous()
                        if cfg.kda_use_conv_silu
                        else self._anchor_dummy
                    )
                    lp["kda_dt_bias"] = self._anchor_dummy
                    lp["kda_a_log"] = self._anchor_dummy

                lp["kda_o_norm_w"] = _req(f"{p}.kda_reader.o_norm.weight")
                lp["w_kda_o_folded"] = load_linear_from_sd(
                    sd,
                    f"{p}.kda_reader.o_proj.weight",
                    dev,
                    use_fp8=self.use_fp8,
                    use_marlin=use_marlin,
                    col_slice=q_s,
                    row_fold=_req(f"{p}.clsm_gate.base_scale", torch.float32),
                )

                if cfg.clsm_gate_mode == "scalar_sink":
                    sw_full = _req(
                        f"{p}.clsm_gate.sink_stat_proj.weight", torch.float32
                    )
                    sb_full = _req(
                        f"{p}.clsm_gate.sink_stat_proj.bias", torch.float32
                    )
                    lp["has_scalar_sink"] = True
                    lp["sink_stat_w_local"] = (
                        sw_full[:, dh0:dh1].t().contiguous()
                    )
                    lp["sink_stat_bias"] = float(sb_full.view(-1)[0].item())
                else:
                    lp["has_scalar_sink"] = False
                    lp["sink_stat_w_local"] = None
                    lp["sink_stat_bias"] = 0.0
            else:
                lp["has_kda"] = False
                lp["has_scalar_sink"] = False

            # Dense-12288 SwiGLU FFN (TP-sharded or replicated, FP8 or Marlin MXFP4!)
            w_gate = load_linear_from_sd(
                sd,
                f"{p}.mlp.gate_proj.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
                row_slice=mlp_slice,
            )
            w_up = load_linear_from_sd(
                sd,
                f"{p}.mlp.up_proj.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
                row_slice=mlp_slice,
            )
            lp["w_mlp_gu"] = Glm53LinearWeight.concat_rows(
                [w_gate, w_up], use_fp8=self.use_fp8, use_marlin=use_marlin
            )
            lp["w_mlp_down"] = load_linear_from_sd(
                sd,
                f"{p}.mlp.down_proj.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
                col_slice=mlp_slice,
            )
            lp["w_mlp_down"].release_raw_mxfp4()
            self.layer_packs.append(lp)

        if (
            cfg.use_per_layer_ctx_inject
            and self._hw_profile.use_skinny_fp8_gemm
            and H >= 128
            and (H % 128 == 0)
            and len(self.layer_packs) > 0
            and all(
                lp["w_ctx_inject_folded"] is not None
                and lp["w_ctx_inject_folded"].mode == "fp8"
                and lp["w_ctx_inject_folded"].w_fp8_row is not None
                and lp["w_ctx_inject_folded"].scale_1d is not None
                for lp in self.layer_packs
            )
        ):
            self.w_ctx5_fp8_row = torch.stack(
                [lp["w_ctx_inject_folded"].w_fp8_row for lp in self.layer_packs], dim=0
            ).contiguous()
            self.w_ctx5_sc = torch.stack(
                [lp["w_ctx_inject_folded"].scale_1d for lp in self.layer_packs], dim=0
            ).contiguous()
        else:
            self.w_ctx5_fp8_row = None
            self.w_ctx5_sc = None

        self.final_norm_w = _req("norm.weight")

        # 3. Pre-MLP 2-Hop Minimal Top-16 Sharp Soft-Token Spine
        self.hop_layers = (
            tuple(int(x) for x in cfg.qsp_hop_layers) if cfg.enable_qsp_bridge else ()
        )
        self.layer_to_hop: Dict[int, int] = {
            lid: hi for hi, lid in enumerate(self.hop_layers)
        }
        if cfg.enable_qsp_bridge and len(self.hop_layers) > 0:
            core_ids = sd["bridge.core_ids"].to(device=dev, dtype=torch.int64)[
                : cfg.qsp_core_k
            ]
            self.qsp_core_ids = core_ids.contiguous()
            self.w_qsp_lm_core = Glm53LinearWeight.from_bf16(
                head_bf16.index_select(0, core_ids), use_fp8=self.use_fp8
            )
            self.qsp_emb_core = self.embed_w.index_select(0, core_ids).contiguous()
            self.w_qsp_pfx_q = load_linear_from_sd(
                sd, "bridge.pfx_q.weight", dev, use_fp8=self.use_fp8, use_marlin=use_marlin
            )
            w_pk = load_linear_from_sd(
                sd, "bridge.pfx_k.weight", dev, use_fp8=self.use_fp8, use_marlin=use_marlin
            )
            w_pv = load_linear_from_sd(
                sd, "bridge.pfx_v.weight", dev, use_fp8=self.use_fp8, use_marlin=use_marlin
            )
            self.w_qsp_pfx_kv = Glm53LinearWeight.concat_rows(
                [w_pk, w_pv], use_fp8=self.use_fp8, use_marlin=use_marlin
            )
            nh = cfg.qsp_num_heads
            slopes = torch.tensor(
                [-0.25 * (2.0 ** (i / max(1, nh - 1))) for i in range(nh)],
                device=dev,
                dtype=torch.float32,
            )
            dist_mat = (
                (
                    torch.arange(B, device=dev)[:, None]
                    - torch.arange(B, device=dev)[None, :]
                )
                .clamp_min(0)
                .float()
            )
            self.qsp_alibi = (slopes[:, None, None] * dist_mat[None, :, :]).contiguous()

            read_scales = _req("bridge.read_res_scales", torch.float32)
            raw_inv_t = _req("bridge.raw_inv_temp", torch.float32)
            write_scales = _req("bridge.write_scales", torch.float32)
            self.hop_packs: List[Dict[str, Any]] = []
            for hi in range(len(self.hop_layers)):
                r_sc = read_scales[hi : hi + 1]
                beta_val = float((0.5 + 11.5 * torch.sigmoid(raw_inv_t[hi])).item())
                w_rg = load_linear_from_sd(
                    sd, f"bridge.read_gate.{hi}.weight", dev, use_fp8=self.use_fp8
                )
                w_rd = load_linear_from_sd(
                    sd, f"bridge.read_down.{hi}.weight", dev, use_fp8=self.use_fp8
                )
                self.hop_packs.append(
                    {
                        "read_norm_w": _req(f"bridge.read_norms.{hi}.weight"),
                        "w_read_gu": Glm53LinearWeight.concat_rows(
                            [w_rg, w_rd], use_fp8=self.use_fp8
                        ),
                        "w_read_up_scaled": load_linear_from_sd(
                            sd,
                            f"bridge.read_up.{hi}.weight",
                            dev,
                            use_fp8=self.use_fp8,
                            row_fold=r_sc,
                        ),
                        "read_res_scale": float(r_sc.item()),
                        "emb_norm_w": _req(f"bridge.emb_norms.{hi}.weight"),
                        "state_norm_w": _req(f"bridge.state_norms.{hi}.weight"),
                        "w_write_proj": load_linear_from_sd(
                            sd,
                            f"bridge.write_projs.{hi}.weight",
                            dev,
                            use_fp8=self.use_fp8,
                        ),
                        "beta": beta_val,
                        "write_scale": float(write_scales[hi].item()),
                    }
                )
        else:
            self.hop_packs = []

        # 4. Single-Vocab `E` 1-Hop SwiGLU Tail Corrector (Left-Half Hoist + `GU_e` Cache!)
        if cfg.tail_mode == "causal_dual":
            self.tail_h_norm_w = _req("tail_corrector.h_norm.weight")
            self.tail_emb_norm_w = _req("tail_corrector.embed_norm.weight")

            t_gh = load_linear_from_sd(
                sd,
                "tail_corrector.gate_proj.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
                col_slice=slice(0, H),
            )
            t_uh = load_linear_from_sd(
                sd,
                "tail_corrector.up_proj.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
                col_slice=slice(0, H),
            )
            self.w_tail_gu_h = Glm53LinearWeight.concat_rows(
                [t_gh, t_uh], use_fp8=self.use_fp8, use_marlin=use_marlin
            )

            t_ge = load_linear_from_sd(
                sd,
                "tail_corrector.gate_proj.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
                col_slice=slice(H, 2 * H),
            )
            t_ue = load_linear_from_sd(
                sd,
                "tail_corrector.up_proj.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
                col_slice=slice(H, 2 * H),
            )
            self.w_tail_gu_e: Optional[Glm53LinearWeight] = (
                Glm53LinearWeight.concat_rows(
                    [t_ge, t_ue], use_fp8=self.use_fp8, use_marlin=use_marlin
                )
            )
            self.w_tail_down = load_linear_from_sd(
                sd,
                "tail_corrector.down_proj.weight",
                dev,
                use_fp8=self.use_fp8,
                use_marlin=use_marlin,
            )
            self.w_tail_down.release_raw_mxfp4()

            if cfg.tail_use_self_attn:
                self.tail_pfx_norm_w = _req("tail_corrector.pfx_norm.weight")
                tq = load_linear_from_sd(
                    sd, "tail_corrector.pfx_q.weight", dev, use_fp8=self.use_fp8
                )
                tk = load_linear_from_sd(
                    sd, "tail_corrector.pfx_k.weight", dev, use_fp8=self.use_fp8
                )
                tv = load_linear_from_sd(
                    sd, "tail_corrector.pfx_v.weight", dev, use_fp8=self.use_fp8
                )
                self.w_tail_pfx_qkv = Glm53LinearWeight.concat_rows(
                    [tq, tk, tv], use_fp8=self.use_fp8
                )
                self.w_tail_pfx_o = load_linear_from_sd(
                    sd, "tail_corrector.pfx_o.weight", dev, use_fp8=self.use_fp8
                )
                t_nh = cfg.tail_num_heads
                t_slopes = torch.tensor(
                    [-0.25 * (2.0 ** (i / max(1, t_nh - 1))) for i in range(t_nh)],
                    device=dev,
                    dtype=torch.float32,
                )
                t_dist = (
                    (
                        torch.arange(B, device=dev)[:, None]
                        - torch.arange(B, device=dev)[None, :]
                    )
                    .clamp_min(0)
                    .float()
                )
                self.tail_alibi = (
                    t_slopes[:, None, None] * t_dist[None, :, :]
                ).contiguous()

            self._build_tail_gue_cache_if_budget_allows(dev)
        else:
            self.w_tail_gu_e = None

        self._raw_state.clear()
        self._packed = True
        if dev.type == "cuda":
            self.ensure_workspace(max_bs)

    def ensure_workspace(self, max_bs: int) -> Glm53DSpine2GraphWorkspace:
        if self._ws is None or self._ws.max_bs < max_bs:
            self._ws = Glm53DSpine2GraphWorkspace(
                max_bs=max_bs,
                cfg=self.cfg,
                device=self._device,
                use_fp8=self.use_fp8,
                hw_profile=self._hw_profile,
                local_dsa_heads=self._local_dsa_heads,
                local_kda_heads=self._local_kda_heads,
                local_d_ff=self._local_d_ff,
                tp_size=self._tp_size,
                tp_sharded_lm_head=self._tp_sharded_lm_head,
            )
        return self._ws

    def _tp_all_reduce_inplace(self, x: torch.Tensor) -> torch.Tensor:
        if self._tp_size <= 1:
            return x
        if self._all_reduce_fn is not None:
            self._all_reduce_fn(x)
        else:
            dist.all_reduce(x, op=dist.ReduceOp.SUM, group=self._tp_group)
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> LogitsProcessorOutput:
        return LogitsProcessorOutput(
            next_token_logits=torch.zeros(
                (input_ids.shape[0], self.cfg.vocab_size),
                device=input_ids.device,
                dtype=torch.bfloat16,
            )
        )

    @torch.no_grad()
    def forward_reference(
        self,
        *,
        anc_tok: torch.Tensor,
        valid_prev: torch.Tensor,
        h_prev: torch.Tensor,
        aux_prev: torch.Tensor,
        dsa_kv_descs: Dict[int, DSAKVPoolDesc],
        dsa_sel_slots: Dict[int, torch.Tensor],
        dsa_sel_cnts: Optional[Dict[int, torch.Tensor]] = None,
        kda_ssm_pools: Optional[Dict[int, torch.Tensor]] = None,
        kda_mamba_slots: Optional[torch.Tensor] = None,
        kda_bnd_x: Optional[Dict[int, torch.Tensor]] = None,
        kda_bnd_valid: Optional[torch.Tensor] = None,
        kda_k_last: bool = True,
        return_hidden: bool = False,
    ):
        """Pure-PyTorch reference path using packed/TP-sharded weights (CPU & CUDA, B_PROP>=1, TP=1..16)."""
        assert self._packed and self.embed_w is not None
        cfg = self.cfg
        c = int(anc_tok.shape[0])
        B = cfg.num_proposals
        H = cfg.hidden_size
        eps = cfg.rms_norm_eps
        dev = anc_tok.device

        def _lin(x: torch.Tensor, w: Glm53LinearWeight) -> torch.Tensor:
            return glm53_linear(x, w, hw_profile=self._hw_profile)

        def _tp_sum(x: torch.Tensor) -> torch.Tensor:
            if self._tp_size <= 1:
                return x
            xf = x.float().contiguous()
            self._tp_all_reduce_inplace(xf)
            return xf

        ea = F.embedding(anc_tok.clamp(0, cfg.vocab_size - 1), self.embed_w)
        vp = valid_prev.view(c, 1).to(torch.bfloat16)
        hp_clean = h_prev * vp
        aux_clean = aux_prev * vp.unsqueeze(-1)

        aux_parts = [
            _rmsnorm_ref(aux_clean[:, i, :], self.aux_norm_w[i], eps) for i in range(5)
        ]
        aux_cat = torch.cat(aux_parts, dim=-1)
        aux_delta = (
            _lin(
                F.silu(_lin(aux_cat, self.w_aux_down).float()).to(torch.bfloat16),
                self.w_aux_up,
            )
            * vp
        )
        h_fused = hp_clean + aux_delta

        mtp_eh = torch.cat(
            [
                _rmsnorm_ref(ea, self.mtp_enorm_w, eps),
                _rmsnorm_ref(h_fused, self.mtp_hnorm_w, eps) * vp,
            ],
            dim=-1,
        )
        slot0 = ea + _lin(mtp_eh, self.w_mtp_eh_folded) * vp

        if B > 1:
            assert (
                self.w_si_down is not None
                and self.si_up_bmm is not None
                and self.si_slot_embed is not None
            )
            anc_rms = (
                ea.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-6).sqrt()
            )
            si_eh = torch.cat(
                [
                    _rmsnorm_ref(ea, self.si_enorm_w, eps),
                    _rmsnorm_ref(h_fused, self.si_hnorm_w, eps) * vp,
                ],
                dim=-1,
            )
            si_lat = (
                F.silu(_lin(si_eh, self.w_si_down).float())
                .view(c, B - 1, cfg.ctx_slot_rank)
                .to(torch.bfloat16)
            )
            si_delta = torch.einsum("msr,srh->msh", si_lat, self.si_up_bmm).float()
            tail_init = (
                anc_rms.unsqueeze(1)
                * (self.si_slot_embed.float().unsqueeze(0) + si_delta)
            ).to(torch.bfloat16)
            h = torch.cat([slot0.unsqueeze(1), tail_init], dim=1)
        else:
            h = slot0.unsqueeze(1)

        if (
            self.w_context_proj is not None
            and self.ctx_fusion_probs is not None
            and self.context_norm_w is not None
        ):
            taps6_3d = torch.cat([aux_clean, hp_clean.unsqueeze(1)], dim=1)
            ctx_base = _lin(taps6_3d.reshape(c, 6 * H), self.w_context_proj)
            diag_res = torch.einsum(
                "lt,mth->mlh", self.ctx_fusion_probs, taps6_3d.float()
            )
            ctx5_raw = (ctx_base.float().unsqueeze(1) + diag_res).to(torch.bfloat16)
            ctx5 = _rmsnorm_ref(ctx5_raw, self.context_norm_w, eps)
        else:
            ctx5 = None

        def _conv_prep(
            hn_in: torch.Tensor, base_k: torch.Tensor, w_proj: Glm53LinearWeight
        ):
            n_g = H // 16
            coeff = _lin(hn_in, w_proj).view(c, B, 2, 2, n_g)
            blks = hn_in.view(c, B, n_g, 16).float()
            b0 = base_k[0].view(1, 1, 2, n_g, 16).float() + coeff[
                :, :, 0
            ].float().unsqueeze(-1)
            out = b0[:, :, 0] * blks
            if B > 1:
                out[:, 1:] = out[:, 1:] + b0[:, 1:, 1] * blks[:, :-1]
            return out.to(torch.bfloat16).reshape(c, B, H), coeff[:, :, 1]

        def _conv_fin(sub_in: torch.Tensor, fin_d: torch.Tensor, base_k: torch.Tensor):
            n_g = H // 16
            blks = sub_in.view(c, B, n_g, 16).float()
            b1 = base_k[1].view(1, 1, 2, n_g, 16).float() + fin_d.float().unsqueeze(-1)
            out = b1[:, :, 0] * blks
            if B > 1:
                out[:, 1:] = out[:, 1:] + b1[:, 1:, 1] * blks[:, :-1]
            return out.to(torch.bfloat16).reshape(c, B, H)

        loc_dsa_h = self._local_dsa_heads
        loc_kda_h = self._local_kda_heads
        loc_kda_d = loc_kda_h * 128
        causal_b = torch.ones((B, B), device=dev, dtype=torch.bool).tril(0)

        for li, lp in enumerate(self.layer_packs):
            if lp["w_ctx_inject_folded"] is not None and ctx5 is not None:
                h = h + (
                    _lin(ctx5[:, li, :], lp["w_ctx_inject_folded"]) * vp
                ).unsqueeze(1)

            res = h
            hn = _rmsnorm_ref(h, lp["in_norm_w"], eps)
            if lp["attn_conv_base"] is not None:
                hn_c, ak = _conv_prep(hn, lp["attn_conv_base"], lp["w_attn_conv_proj"])
            else:
                hn_c, ak = hn, None

            qkva = _lin(hn_c, lp["w_dsa_qkva"])
            q_lora = _rmsnorm_ref(
                qkva[..., : cfg.dsa_q_lora_rank], lp["dsa_qa_norm_w"], eps
            )
            c_in = _rmsnorm_ref(
                qkva[..., cfg.dsa_q_lora_rank :], lp["dsa_kva_norm_w"], eps
            )
            q_nope = _lin(q_lora, lp["w_dsa_qb"]).view(c, B, loc_dsa_h, 256)
            wkc_bf = lp["dsa_wkc"].materialize_bf16_wkc()
            q_lat = torch.einsum("mbhd,hdr->mbhr", q_nope, wkc_bf)

            sc_in = torch.einsum("mbhr,mjr->mbhj", q_lat.float(), c_in.float()) * 0.0625
            sc_in = sc_in.masked_fill(~causal_b.view(1, B, 1, B), float("-inf"))
            lse_in = torch.logsumexp(sc_in, dim=-1)
            w_in = torch.exp(sc_in - lse_in.unsqueeze(-1))
            o_lat_in = torch.einsum(
                "mbhj,mjr->mbhr", w_in.to(torch.bfloat16), c_in
            ).float()

            dlid = lp["dsa_target_layer"]
            kvd = dsa_kv_descs[dlid]
            sel = dsa_sel_slots[dlid]
            K_s = sel.shape[1]
            if dsa_sel_cnts is not None and dlid in dsa_sel_cnts:
                cnt_v = dsa_sel_cnts[dlid].view(c, 1)
                pos_m = torch.arange(K_s, device=dev).view(1, K_s) < cnt_v
                sel = torch.where(pos_m, sel, torch.full_like(sel, -1))
            valid_k = sel >= 0
            has_k = valid_k.any(dim=-1)
            flat_kv = kvd.kv_buf.reshape(-1, kvd.kv_buf.shape[-1])
            safe_s = sel.clamp(0, max(0, flat_kv.shape[0] - 1)).long()
            if kvd.kv_quant_mode == 1:
                raw_528 = flat_kv[safe_s]
                q_part = raw_528[..., :512].float().view(c, K_s, 4, 128)
                s_part = (
                    raw_528[..., 512:528].contiguous().view(torch.float32).unsqueeze(-1)
                )
                c_pre = (q_part * s_part).reshape(c, K_s, 512).to(torch.bfloat16)
            elif kvd.kv_quant_mode >= 2:
                flat_sc = kvd.kv_scale_buf.reshape(-1, kvd.kv_scale_buf.shape[-1])
                u8 = flat_kv[safe_s].view(torch.uint8)
                codes = torch.empty((c, K_s, 512), dtype=torch.uint8, device=dev)
                codes[..., 0::2] = u8 & 0x0F
                codes[..., 1::2] = u8 >> 4
                mag = codes & 0x07
                sgn = (codes & 0x08) != 0
                qmag = torch.where(
                    mag <= 4,
                    mag.float() * 0.5,
                    torch.where(mag == 5, 3.0, torch.where(mag == 6, 4.0, 6.0)),
                )
                qv = torch.where(sgn, -qmag, qmag).view(c, K_s, 32, 16)
                raw_sc = flat_sc[safe_s]
                if kvd.kv_quant_mode == 2:
                    sc_f = ((raw_sc.to(torch.int32) & 0xFF) << 23).view(torch.float32)
                else:
                    sc_f = (
                        raw_sc.view(torch.float8_e4m3fn).float() * kvd.k_global_scale
                    )
                c_pre = (qv * sc_f.unsqueeze(-1)).reshape(c, K_s, 512).to(torch.bfloat16)
            else:
                c_pre = (flat_kv[safe_s].float() * kvd.k_global_scale).to(
                    torch.bfloat16
                )
            sc_pre = (
                torch.einsum("mbhr,mkr->mbhk", q_lat.float(), c_pre.float()) * 0.0625
            )
            sc_pre = sc_pre.masked_fill(~valid_k[:, None, None, :], float("-inf"))
            lse_t = torch.logsumexp(sc_pre, dim=-1)
            lse_safe = torch.where(has_k[:, None, None], lse_t, torch.zeros_like(lse_t))
            w_pre_k = torch.where(
                has_k[:, None, None, None],
                torch.exp(sc_pre - lse_safe.unsqueeze(-1)),
                torch.zeros_like(sc_pre),
            )
            o_lat_pre = torch.einsum(
                "mbhk,mkr->mbhr", w_pre_k.to(torch.bfloat16), c_pre
            ).float()
            lse_pre = torch.where(
                has_k[:, None, None], lse_t, torch.full_like(lse_t, float("-inf"))
            )

            s_log = lp["dsa_sink_logits"].view(1, 1, loc_dsa_h).expand(c, B, loc_dsa_h)
            lse_tot = torch.logsumexp(
                torch.stack([lse_pre, lse_in, s_log], dim=-1), dim=-1
            )
            sink_mass = torch.exp(s_log - lse_tot)
            o_lat = (
                torch.exp(lse_pre - lse_tot).unsqueeze(-1) * o_lat_pre
                + torch.exp(lse_in - lse_tot).unsqueeze(-1) * o_lat_in
            ).to(torch.bfloat16)
            wvc_t_bf = lp["dsa_wvc"].materialize_bf16_wvc_t()
            o_heads = torch.einsum("mbhr,hrd->mbhd", o_lat, wvc_t_bf).reshape(
                c, B, loc_dsa_h * 256
            )
            ao_part = _lin(o_heads, lp["w_dsa_o"])

            if lp["has_kda"]:
                klid = lp["kda_target_layer"]
                is_wy = lp["kda_is_wy"]
                kmain = _lin(hn_c, lp["w_kda_main"])
                xb = (
                    kda_bnd_x[klid]
                    if (kda_bnd_x is not None and klid in kda_bnd_x)
                    else torch.zeros((c, 3, H), device=dev, dtype=torch.bfloat16)
                )
                bv = (
                    kda_bnd_valid.to(torch.bfloat16).unsqueeze(-1)
                    if kda_bnd_valid is not None
                    else torch.zeros((c, 3, 1), device=dev, dtype=torch.bfloat16)
                )

                def _bconv(bnd_3: torch.Tensor, dr_b: torch.Tensor, cw: torch.Tensor):
                    if not cfg.kda_use_conv_silu:
                        return dr_b.float()
                    cat_all = torch.cat([bnd_3.float(), dr_b.float()], dim=1)
                    acc_c = cat_all[:, 3:] * cw[:, 3]
                    acc_c = acc_c + cat_all[:, 2:-1] * cw[:, 2]
                    acc_c = acc_c + cat_all[:, 1:-2] * cw[:, 1]
                    acc_c = acc_c + cat_all[:, 0:-3] * cw[:, 0]
                    return F.silu(acc_c)

                q_bnd_all = _lin(xb, lp["w_kda_bnd"]) * bv
                if is_wy:
                    b_pad = lp["kda_b_pad"]
                    q_dr = kmain[..., :loc_kda_d]
                    k_dr = kmain[..., loc_kda_d : 2 * loc_kda_d]
                    v_dr = kmain[..., 2 * loc_kda_d : 3 * loc_kda_d]
                    b_dr = kmain[..., 3 * loc_kda_d : 3 * loc_kda_d + loc_kda_h]
                    fa_dr = kmain[
                        ..., 3 * loc_kda_d + b_pad : 3 * loc_kda_d + b_pad + 128
                    ]
                    ga_dr = kmain[..., 3 * loc_kda_d + b_pad + 128 :]
                    fg_in = torch.stack(
                        [fa_dr.reshape(c * B, 128), ga_dr.reshape(c * B, 128)], dim=0
                    )
                    fg_out = torch.bmm(fg_in, lp["kda_fg_b_bmm"])
                    f_raw = fg_out[0].view(c, B, loc_kda_h, 128)
                    z_gate = fg_out[1].view(c, B, loc_kda_h, 128)

                    cw = lp["kda_conv_w"]
                    q_p = _bconv(q_bnd_all[..., :loc_kda_d], q_dr, cw[:loc_kda_d])
                    k_p = _bconv(
                        q_bnd_all[..., loc_kda_d : 2 * loc_kda_d],
                        k_dr,
                        cw[loc_kda_d : 2 * loc_kda_d],
                    )
                    v_p = _bconv(
                        q_bnd_all[..., 2 * loc_kda_d :], v_dr, cw[2 * loc_kda_d :]
                    )

                    q_l2 = (
                        q_p.view(c, B, loc_kda_h, 128)
                        * torch.rsqrt(
                            q_p.view(c, B, loc_kda_h, 128)
                            .square()
                            .sum(-1, keepdim=True)
                            + 1e-6
                        )
                    ) * (128**-0.5)
                    k_l2 = k_p.view(c, B, loc_kda_h, 128) * torch.rsqrt(
                        k_p.view(c, B, loc_kda_h, 128).square().sum(-1, keepdim=True)
                        + 1e-6
                    )
                    v_4d = v_p.view(c, B, loc_kda_h, 128)
                    beta = torch.sigmoid(b_dr.float())
                    g_4d = cfg.kda_lower_bound * torch.sigmoid(
                        torch.exp(lp["kda_a_log"]).view(1, 1, loc_kda_h, 1)
                        * (f_raw.float() + lp["kda_dt_bias"].view(1, 1, loc_kda_h, 128))
                    )
                    cum_g = g_4d.cumsum(dim=1)
                    exp_cg = cum_g.exp()
                    q_dec = q_l2 * exp_cg
                    k_dec = k_l2 * exp_cg
                else:
                    q_dr = kmain[..., :loc_kda_d]
                    ga_dr = kmain[..., loc_kda_d:]
                    z_gate = (ga_dr.reshape(c * B, 128) @ lp["kda_gb_t"]).view(
                        c, B, loc_kda_h, 128
                    )
                    q_p = _bconv(q_bnd_all, q_dr, lp["kda_conv_w"])
                    q_l2 = (
                        q_p.view(c, B, loc_kda_h, 128)
                        * torch.rsqrt(
                            q_p.view(c, B, loc_kda_h, 128)
                            .square()
                            .sum(-1, keepdim=True)
                            + 1e-6
                        )
                    ) * (128**-0.5)
                    q_dec = q_l2

                r_q = torch.zeros(
                    (c, B, loc_kda_h, 128), device=dev, dtype=torch.float32
                )
                r_k = torch.zeros(
                    (c, B, loc_kda_h, 128), device=dev, dtype=torch.float32
                )
                if kda_ssm_pools is not None and klid in kda_ssm_pools:
                    pool_s = kda_ssm_pools[klid]
                    if kda_mamba_slots is None:
                        s_mat = pool_s[:c].float()
                        s_mask = valid_prev.view(c, 1, 1, 1).float()
                    else:
                        s_ok = valid_prev & (kda_mamba_slots >= 0)
                        s_mat = pool_s[kda_mamba_slots.clamp_min(0).long()].float()
                        s_mask = s_ok.view(c, 1, 1, 1).float()
                    if kda_k_last:
                        s_mat = s_mat.transpose(-1, -2)
                    r_q = torch.einsum("mbhk,mhkv->mbhv", q_dec, s_mat) * s_mask
                    if is_wy:
                        r_k = torch.einsum("mbhk,mhkv->mbhv", k_dec, s_mat) * s_mask

                if not is_wy:
                    o_kda = r_q
                else:
                    mid = B // 2
                    g_mid = cum_g[:, mid : mid + 1, :, :]
                    k_plus = (k_l2 * (cum_g - g_mid).exp()).permute(0, 2, 1, 3)
                    k_minus = (k_l2 * (g_mid - cum_g).exp()).permute(0, 2, 1, 3)
                    q_plus = (q_l2 * (cum_g - g_mid).exp()).permute(0, 2, 1, 3)
                    bf = beta.permute(0, 2, 1)
                    strict_l = torch.ones((B, B), device=dev, dtype=torch.bool).tril(-1)
                    A = -(
                        bf.unsqueeze(-1)
                        * torch.matmul(k_plus, k_minus.transpose(-1, -2))
                    ).masked_fill(~strict_l.view(1, 1, B, B), 0.0)
                    eye = torch.eye(B, device=dev, dtype=torch.float32).view(1, 1, B, B)
                    A2 = torch.matmul(A, A)
                    A4 = torch.matmul(A2, A2)
                    inv_u = torch.matmul(torch.matmul(eye + A, eye + A2), eye + A4)
                    if B > 8:
                        A8 = torch.matmul(A4, A4)
                        inv_u = torch.matmul(inv_u, eye + A8)
                    rhs = bf.unsqueeze(-1) * (
                        v_4d.permute(0, 2, 1, 3) - r_k.permute(0, 2, 1, 3)
                    )
                    delta = torch.matmul(inv_u, rhs)
                    qk_m = torch.matmul(q_plus, k_minus.transpose(-1, -2)).masked_fill(
                        ~causal_b.view(1, 1, B, B), 0.0
                    )
                    o_kda = (
                        r_q.permute(0, 2, 1, 3) + torch.matmul(qk_m, delta)
                    ).permute(0, 2, 1, 3)

                o_norm = (
                    o_kda
                    * torch.rsqrt(o_kda.square().mean(-1, keepdim=True) + eps)
                    * lp["kda_o_norm_w"].float()
                    * torch.sigmoid(z_gate.float())
                ).to(torch.bfloat16)
                ko_part = _lin(o_norm.reshape(c, B, loc_kda_d), lp["w_kda_o_folded"])

                if lp["has_scalar_sink"]:
                    s_part = (
                        sink_mass.reshape(c * B, loc_dsa_h) @ lp["sink_stat_w_local"]
                    ).view(c, B, 1)
                    packed_comm = torch.cat(
                        [ao_part.float(), ko_part.float(), s_part], dim=-1
                    )
                    red = _tp_sum(packed_comm)
                    ao_tot = red[..., :H].to(torch.bfloat16)
                    ko_tot = red[..., H : 2 * H].to(torch.bfloat16)
                    s_tot = red[..., 2 * H :]
                    mod = 0.5 + torch.sigmoid(2.0 * (s_tot + lp["sink_stat_bias"]))
                    ao = (ao_tot + (ko_tot.float() * mod).to(torch.bfloat16)).to(
                        torch.bfloat16
                    )
                else:
                    red = _tp_sum(torch.cat([ao_part.float(), ko_part.float()], dim=-1))
                    ao = (
                        red[..., :H].to(torch.bfloat16)
                        + red[..., H:].to(torch.bfloat16)
                    ).to(torch.bfloat16)
            else:
                ao = _tp_sum(ao_part).to(torch.bfloat16)

            if ak is not None:
                ao = _conv_fin(ao, ak, lp["attn_conv_base"])
            h = (res + ao).to(torch.bfloat16)

            # Pre-MLP Top-16 Sharp Soft-Token Spine
            if cfg.qsp_inject_pos == "pre_mlp" and li in self.layer_to_hop:
                hi = self.layer_to_hop[li]
                hp_q = self.hop_packs[hi]
                if B > 1:
                    hn_s = _rmsnorm_ref(h[:, : B - 1, :], hp_q["read_norm_w"], eps)
                    r_gu = _lin(hn_s, hp_q["w_read_gu"])
                    rg, rd = r_gu.chunk(2, dim=-1)
                    v_act = (F.silu(rg.float()) * rd.float()).to(torch.bfloat16)
                    h_q = (
                        hn_s.float() + _lin(v_act, hp_q["w_read_up_scaled"]).float()
                    ).to(torch.bfloat16)
                    lg_core = _lin(h_q.reshape(c * (B - 1), H), self.w_qsp_lm_core)
                    top_v, top_i = lg_core.float().topk(cfg.qsp_top_m, dim=-1)
                    p_top = torch.softmax(
                        (top_v - top_v.amax(dim=-1, keepdim=True)) * hp_q["beta"],
                        dim=-1,
                    ).to(torch.bfloat16)
                    emb_sel = F.embedding(top_i, self.qsp_emb_core)
                    e_pred = (
                        torch.bmm(p_top.unsqueeze(1), emb_sel)
                        .squeeze(1)
                        .view(c, B - 1, H)
                    )
                    e_in_b = torch.cat([ea.unsqueeze(1), e_pred], dim=1)
                else:
                    e_in_b = ea.unsqueeze(1)
                en_b = _rmsnorm_ref(e_in_b, hp_q["emb_norm_w"], eps)
                hn_b = _rmsnorm_ref(h, hp_q["state_norm_w"], eps)
                qp = (
                    _lin(hn_b, self.w_qsp_pfx_q)
                    .float()
                    .view(c, B, 8, 64)
                    .transpose(1, 2)
                )
                kvp = _lin(en_b, self.w_qsp_pfx_kv)
                kp, vp_s = kvp.chunk(2, dim=-1)
                kp = kp.float().view(c, B, 8, 64).transpose(1, 2)
                vp_s = vp_s.float().view(c, B, 8, 64).transpose(1, 2)
                scr = torch.matmul(
                    qp, kp.transpose(-1, -2)
                ) * 0.125 + self.qsp_alibi[:, :B, :B].unsqueeze(0)
                scr = scr.masked_fill(~causal_b.view(1, 1, B, B), float("-inf"))
                u_sp = (
                    torch.matmul(torch.softmax(scr, dim=-1), vp_s)
                    .transpose(1, 2)
                    .reshape(c, B, 512)
                    .to(torch.bfloat16)
                )
                rms_h = (
                    h.float()
                    .square()
                    .mean(dim=-1, keepdim=True)
                    .clamp_min(1e-30)
                    .sqrt()
                )
                h = (
                    h.float()
                    + rms_h
                    * hp_q["write_scale"]
                    * _lin(u_sp, hp_q["w_write_proj"]).float()
                ).to(torch.bfloat16)

            # SwiGLU FFN
            res_m = h
            hn_m = _rmsnorm_ref(h, lp["post_norm_w"], eps)
            if lp["mlp_conv_base"] is not None:
                hn_mc, mk = _conv_prep(hn_m, lp["mlp_conv_base"], lp["w_mlp_conv_proj"])
            else:
                hn_mc, mk = hn_m, None
            gu = _lin(hn_mc, lp["w_mlp_gu"])
            g_m, u_m = gu.chunk(2, dim=-1)
            mo = _lin(
                (F.silu(g_m.float()) * u_m.float()).to(torch.bfloat16), lp["w_mlp_down"]
            )
            if self._tp_sharded_mlp:
                mo = _tp_sum(mo).to(torch.bfloat16)
            if mk is not None:
                mo = _conv_fin(mo, mk, lp["mlp_conv_base"])
            h = (res_m + mo).to(torch.bfloat16)

        h_raw = _rmsnorm_ref(h, self.final_norm_w, eps)

        # Single-Vocab `E` 1-Hop SwiGLU Tail Walk
        assert self.w_lm_head is not None
        p1_logits = _lin(h_raw, self.w_lm_head)
        K_cand = min(cfg.pass1_topk_cand, cfg.vocab_size)
        cand_ids = (
            p1_logits.float().topk(K_cand, dim=-1).indices.to(torch.int32)
        )
        head_bf = self.w_lm_head.to_bf16_tensor()

        out_toks = torch.empty((c, B), device=dev, dtype=torch.int64)
        cur_tok = anc_tok.clone()
        gu_h_all = (
            _lin(_rmsnorm_ref(h_raw, self.tail_h_norm_w, eps), self.w_tail_gu_h)
            if cfg.tail_mode == "causal_dual"
            else None
        )
        for s in range(B):
            if cfg.tail_mode == "causal_dual":
                assert gu_h_all is not None
                safe_t = cur_tok.clamp(0, cfg.vocab_size - 1)
                if self._has_gue_cache:
                    if self._gue_is_fp8:
                        assert (
                            self.tail_gue_fp8 is not None
                            and self.tail_gue_sc is not None
                        )
                        gu_e = (
                            self.tail_gue_fp8[safe_t].float()
                            * self.tail_gue_sc[safe_t, None]
                        ).to(torch.bfloat16)
                    else:
                        assert self.tail_gue_bf16 is not None
                        gu_e = self.tail_gue_bf16[safe_t]
                else:
                    assert self.w_tail_gu_e is not None
                    es = F.embedding(safe_t, self.embed_w)
                    ens = _rmsnorm_ref(es, self.tail_emb_norm_w, eps)
                    gu_e = _lin(ens, self.w_tail_gu_e)
                t_gu = (gu_h_all[:, s, :] + gu_e).to(torch.bfloat16)
                tg, tu = t_gu.chunk(2, dim=-1)
                h_corr = (
                    h_raw[:, s, :]
                    + _lin(
                        (F.silu(tg.float()) * tu.float()).to(torch.bfloat16),
                        self.w_tail_down,
                    )
                ).to(torch.bfloat16)
            else:
                h_corr = h_raw[:, s, :]
            cids_s = cand_ids[:, s, :].long()
            w_s = F.embedding(cids_s, head_bf)
            sc_s = torch.bmm(w_s.float(), h_corr.float().unsqueeze(-1)).squeeze(-1)
            cur_tok = cids_s.gather(1, sc_s.argmax(dim=-1, keepdim=True)).squeeze(1)
            out_toks[:, s] = cur_tok
        if return_hidden:
            return out_toks, cand_ids, h_raw
        return out_toks, cand_ids

    @torch.no_grad()
    def forward_draft_step(
        self,
        *,
        anc_tok: torch.Tensor,
        anc_pos: torch.Tensor,
        valid_prev: torch.Tensor,
        h_prev: torch.Tensor,
        aux_prev: torch.Tensor,
        dsa_kv_descs: Dict[int, DSAKVPoolDesc],
        dsa_sel_slots: Dict[int, torch.Tensor],
        dsa_sel_cnts: Optional[Dict[int, torch.Tensor]] = None,
        kda_ssm_pools: Optional[Dict[int, torch.Tensor]] = None,
        kda_mamba_slots: Optional[torch.Tensor] = None,
        kda_bnd_x: Optional[Dict[int, torch.Tensor]] = None,
        kda_bnd_valid: Optional[torch.Tensor] = None,
        kda_k_last: bool = True,
        sampling_mode: str = "greedy",
        temps: Optional[torch.Tensor] = None,
        top_ks: Optional[torch.Tensor] = None,
        top_ps: Optional[torch.Tensor] = None,
        min_ps: Optional[torch.Tensor] = None,
        is_greedy_mask: Optional[torch.Tensor] = None,
        u_rand: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """CUDA-Graph-capturable fused 5-layer + Tail draft step returning `[c, B_PROP]` int64 proposals."""
        assert self._packed and self.embed_w is not None
        if anc_tok.device.type != "cuda":
            toks, _cids = self.forward_reference(
                anc_tok=anc_tok,
                valid_prev=valid_prev,
                h_prev=h_prev,
                aux_prev=aux_prev,
                dsa_kv_descs=dsa_kv_descs,
                dsa_sel_slots=dsa_sel_slots,
                dsa_sel_cnts=dsa_sel_cnts,
                kda_ssm_pools=kda_ssm_pools,
                kda_mamba_slots=kda_mamba_slots,
                kda_bnd_x=kda_bnd_x,
                kda_bnd_valid=kda_bnd_valid,
                kda_k_last=kda_k_last,
            )
            return toks

        cfg = self.cfg
        c = int(anc_tok.shape[0])
        B = cfg.num_proposals
        H = cfg.hidden_size
        L = cfg.num_hidden_layers
        D_FF = self._local_d_ff
        eps = cfg.rms_norm_eps
        N_rows = c * B
        N_snd = c * max(0, B - 1)
        ws = self.ensure_workspace(c)
        fp8 = self.use_fp8
        prof = self._hw_profile

        # ---- 1. Fused Entry + Unfolded 5-Layer `context_proj` ----
        ea = F.embedding(anc_tok.clamp(0, cfg.vocab_size - 1), self.embed_w)

        aux_down_fp8 = self.w_aux_down.needs_fp8_act
        _aux5_rmsnorm_fp8_kernel[(c,)](
            aux_prev,
            valid_prev,
            self.aux_norm_w,
            ws.aux_norm_cat[:c],
            ws.aux_norm_fp8[:c] if aux_down_fp8 else ws.dummy_bf16,
            ws.aux_norm_sc[:c],
            eps,
            WRITE_BF16=not aux_down_fp8,
            WRITE_FP8=aux_down_fp8,
            D=H,
            num_warps=8,
        )
        aux_down_raw = glm53_linear(
            None if aux_down_fp8 else ws.aux_norm_cat[:c],
            self.w_aux_down,
            x_fp8=ws.aux_norm_fp8[:c] if aux_down_fp8 else None,
            x_scale=ws.aux_norm_sc[:c] if aux_down_fp8 else None,
            hw_profile=prof,
        )
        aux_up_fp8 = self.w_aux_up.needs_fp8_act
        blk_aux_r = triton.next_power_of_2(cfg.aux_fusion_rank)
        _silu_bf16_or_fp8_kernel[(c,)](
            aux_down_raw,
            ws.aux_lat_bf[:c],
            ws.aux_lat_fp8[:c] if aux_up_fp8 else ws.dummy_bf16,
            ws.aux_lat_sc[:c],
            D=cfg.aux_fusion_rank,
            BLOCK_D=blk_aux_r,
            WRITE_BF16=not aux_up_fp8,
            WRITE_FP8=aux_up_fp8,
            num_warps=4,
        )
        aux_up = glm53_linear(
            None if aux_up_fp8 else ws.aux_lat_bf[:c],
            self.w_aux_up,
            x_fp8=ws.aux_lat_fp8[:c] if aux_up_fp8 else None,
            x_scale=ws.aux_lat_sc[:c] if aux_up_fp8 else None,
            hw_profile=prof,
        )

        has_ctx = (
            self.w_context_proj is not None
            and self.ctx_fusion_probs is not None
            and self.context_norm_w is not None
        )
        ctx_proj_fp8 = bool(has_ctx and self.w_context_proj.needs_fp8_act)  # type: ignore[union-attr]
        h_fused = ws.h_fused_bf[:c]
        _taps6_fuse_clean_fp8_kernel[(c,)](
            aux_prev,
            h_prev,
            aux_up,
            valid_prev,
            h_fused,
            ws.taps6_bf[:c] if (has_ctx and not ctx_proj_fp8) else ws.dummy_bf16,
            ws.taps6_fp8[:c] if ctx_proj_fp8 else ws.dummy_bf16,
            ws.taps6_sc[:c],
            WRITE_TAPS_BF16=bool(has_ctx and not ctx_proj_fp8),
            WRITE_TAPS_FP8=ctx_proj_fp8,
            D=H,
            num_warps=8,
        )

        mtp_fp8 = self.w_mtp_eh_folded.needs_fp8_act
        si_fp8 = bool(B > 1 and self.w_si_down is not None and self.w_si_down.needs_fp8_act)
        dual_fp8 = mtp_fp8 and (B == 1 or si_fp8)
        mtp_cat_bf = ws.mtp_cat[:c]
        si_cat_bf = ws.si_cat[:c]
        mtp_cat_q = ws.mtp_cat_fp8[:c] if dual_fp8 else ws.dummy_bf16
        si_cat_q = ws.si_cat_fp8[:c] if dual_fp8 else ws.dummy_bf16
        _entry_dual_eh_norm_fp8_kernel[(c,)](
            ea,
            h_fused,
            valid_prev,
            self.mtp_enorm_w,
            self.mtp_hnorm_w,
            self.si_enorm_w,
            self.si_hnorm_w,
            mtp_cat_bf,
            si_cat_bf,
            mtp_cat_q,
            ws.mtp_sc,
            si_cat_q,
            ws.si_sc,
            ws.anc_rms[:c],
            eps,
            WRITE_FP8=dual_fp8,
            D=H,
            GROUP128=False,
            num_warps=8,
        )
        mtp_delta = glm53_linear(
            None if dual_fp8 else mtp_cat_bf,
            self.w_mtp_eh_folded,
            x_fp8=mtp_cat_q if dual_fp8 else None,
            x_scale=ws.mtp_sc[:c] if dual_fp8 else None,
            scratch_fp8=ws.scratch_fp8,
            scratch_scale=ws.scratch_sc,
            hw_profile=prof,
        )

        if B > 1:
            assert (
                self.w_si_down is not None
                and self.si_up_bmm is not None
                and self.si_slot_embed is not None
            )
            si_raw = glm53_linear(
                None if dual_fp8 else si_cat_bf,
                self.w_si_down,
                x_fp8=si_cat_q if dual_fp8 else None,
                x_scale=ws.si_sc[:c] if dual_fp8 else None,
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
                hw_profile=prof,
            )
            si_dim = (B - 1) * cfg.ctx_slot_rank
            _silu_bf16_or_fp8_kernel[(c,)](
                si_raw,
                ws.si_lat_bf[:c],
                ws.dummy_bf16,
                ws.dummy_f32,
                D=si_dim,
                BLOCK_D=triton.next_power_of_2(si_dim),
                WRITE_BF16=True,
                WRITE_FP8=False,
                num_warps=4 if si_dim <= 2048 else 8,
            )
            si_lat_3d = ws.si_lat_bf[:c].view(c, B - 1, cfg.ctx_slot_rank)
            tail_delta = (
                torch.bmm(si_lat_3d.transpose(0, 1), self.si_up_bmm)
                .transpose(0, 1)
                .contiguous()
            )
        else:
            tail_delta = ws.dummy_bf16

        ctx_deltas: List[Optional[torch.Tensor]] = [None] * L
        if has_ctx:
            assert (
                self.w_context_proj is not None
                and self.ctx_fusion_probs is not None
                and self.context_norm_w is not None
            )
            ctx_base = glm53_linear(
                None if ctx_proj_fp8 else ws.taps6_bf[:c],
                self.w_context_proj,
                x_fp8=ws.taps6_fp8[:c] if ctx_proj_fp8 else None,
                x_scale=ws.taps6_sc[:c] if ctx_proj_fp8 else None,
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
                hw_profile=prof,
            )
            any_ci_fp8 = any(
                lp["w_ctx_inject_folded"] is not None
                and lp["w_ctx_inject_folded"].needs_fp8_act
                for lp in self.layer_packs
            )
            any_ci_bf16 = any(
                lp["w_ctx_inject_folded"] is not None
                and not lp["w_ctx_inject_folded"].needs_fp8_act
                for lp in self.layer_packs
            )
            ctx5_n_view = (
                ws.ctx5_norm.view(-1)[: L * c * H].view(L, c, H)
                if any_ci_bf16
                else ws.dummy_bf16
            )
            ctx5_q_view = (
                ws.ctx5_fp8.view(-1)[: L * c * H].view(L, c, H)
                if any_ci_fp8
                else ws.dummy_bf16
            )
            ctx5_s_view = (
                ws.ctx5_sc.view(-1)[: L * c].view(L, c)
                if any_ci_fp8
                else ws.dummy_f32
            )
            _ctx5_unfolded_add_rmsnorm_fp8_kernel[(c, L)](
                ctx_base,
                aux_prev,
                h_prev,
                valid_prev,
                self.ctx_fusion_probs,
                self.context_norm_w,
                ctx5_n_view,
                ctx5_q_view,
                ctx5_s_view,
                c,
                eps,
                WRITE_BF16=any_ci_bf16,
                WRITE_FP8=any_ci_fp8,
                D=H,
                num_warps=8,
            )
            if (
                self.w_ctx5_fp8_row is not None
                and self.w_ctx5_sc is not None
                and c <= 64
            ):
                ctx5_out = ws.ctx5_deltas.view(-1)[: L * c * H].view(L, c, H)
                grid_ctx5 = (triton.cdiv(c, 64) * (H // 64), L)
                _ctx5_batched_fp8_wgmma_kernel[grid_ctx5](
                    ctx5_q_view,
                    ctx5_s_view,
                    self.w_ctx5_fp8_row,
                    self.w_ctx5_sc,
                    ctx5_out,
                    c,
                    N=H,
                    K=H,
                    BM=64,
                    BN=64,
                    BK=128,
                    num_warps=4,
                    num_stages=min(4, prof.triton_max_stages),
                )
                for li in range(L):
                    ctx_deltas[li] = ctx5_out[li]
            else:
                for li in range(L):
                    w_ci = self.layer_packs[li]["w_ctx_inject_folded"]
                    if w_ci is not None:
                        ci_fp8 = w_ci.needs_fp8_act
                        ctx_deltas[li] = glm53_linear(
                            None if ci_fp8 else ctx5_n_view[li],
                            w_ci,
                            x_fp8=ctx5_q_view[li] if ci_fp8 else None,
                            x_scale=ctx5_s_view[li] if ci_fp8 else None,
                            hw_profile=prof,
                        )

        h_cur = ws.h_buf[:c]
        hn_cur = ws.hn_buf[:c]
        hn_conv = ws.hn_conv[:c]
        xq_h = (
            ws.xq_fp8.view(-1)[: N_rows * H].view(N_rows, H) if fp8 else ws.dummy_bf16
        )
        xq_ff = (
            ws.xq_fp8.view(-1)[: N_rows * D_FF].view(N_rows, D_FF)
            if fp8
            else ws.dummy_bf16
        )

        has_ctx0 = ctx_deltas[0] is not None
        l0_has_attn_conv = self.layer_packs[0]["w_attn_conv_proj"] is not None
        l0_conv_fp8 = bool(
            l0_has_attn_conv and self.layer_packs[0]["w_attn_conv_proj"].needs_fp8_act
        )
        l0_direct_fp8 = bool(
            not l0_has_attn_conv and self.layer_packs[0]["w_dsa_qkva"].needs_fp8_act
        )
        l0_write_fp8 = l0_conv_fp8 or l0_direct_fp8
        _glm53_slot_init_assemble_kernel[(c, B)](
            ea,
            mtp_delta,
            tail_delta,
            self.si_slot_embed if self.si_slot_embed is not None else ws.dummy_bf16,
            ws.anc_rms[:c],
            valid_prev,
            ctx_deltas[0] if has_ctx0 else ws.dummy_bf16,
            self.layer_packs[0]["in_norm_w"],
            h_cur,
            hn_cur,
            xq_h if l0_write_fp8 else ws.dummy_bf16,
            ws.xq_sc if l0_write_fp8 else ws.dummy_f32,
            eps,
            B_PROP=B,
            HAS_CTX0=has_ctx0,
            WRITE_FP8=l0_write_fp8,
            D=H,
            num_warps=8,
        )

        # ---- 2. 5-Layer Fused Backbone Loop ----
        loc_dsa_h = self._local_dsa_heads
        loc_kda_h = self._local_kda_heads
        loc_kda_d = loc_kda_h * 128
        split_k = choose_dsa_split_k(c, prof.num_sms, ws.n_h_groups)

        for li, lp in enumerate(self.layer_packs):
            qkva_fp8 = lp["w_dsa_qkva"].needs_fp8_act
            kmain_needs_bf16 = bool(
                lp["has_kda"] and not lp["w_kda_main"].needs_fp8_act
            )
            need_attn_bf16 = (not qkva_fp8) or kmain_needs_bf16

            # 2A. Attn DFlashConv2 prepare + producer-fused FP8 quant
            if lp["w_attn_conv_proj"] is not None:
                aconv_fp8 = lp["w_attn_conv_proj"].needs_fp8_act
                c_attn = glm53_linear(
                    None if aconv_fp8 else hn_cur,
                    lp["w_attn_conv_proj"],
                    x_fp8=xq_h if aconv_fp8 else None,
                    x_scale=ws.xq_sc[:N_rows] if aconv_fp8 else None,
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                    hw_profile=prof,
                )
                _glm53_conv2_prep_quant_fp8_kernel[(c, B)](
                    hn_cur,
                    c_attn,
                    lp["attn_conv_base"],
                    hn_conv,
                    xq_h if qkva_fp8 else ws.dummy_bf16,
                    ws.xq_sc,
                    B=B,
                    WRITE_FP8=qkva_fp8,
                    WRITE_BF16=need_attn_bf16,
                    D=H,
                    num_warps=8,
                )
                attn_in_bf = hn_conv
            else:
                c_attn = ws.dummy_bf16
                attn_in_bf = hn_cur

            # 2B. Fused Dual QA/KVA Norm + FP8 WGMMA `w_kc`/`w_vc` Indirect DSA-MLA
            qkva = glm53_linear(
                None if qkva_fp8 else attn_in_bf,
                lp["w_dsa_qkva"],
                x_fp8=xq_h if qkva_fp8 else None,
                x_scale=ws.xq_sc[:N_rows] if qkva_fp8 else None,
                hw_profile=prof,
            ).view(N_rows, cfg.dsa_q_lora_rank + cfg.dsa_kv_lora_rank)

            qb_fp8 = lp["w_dsa_qb"].needs_fp8_act
            qlora_bf = ws.qlora_bf16[:N_rows]
            qlora_q = ws.qlora_fp8[:N_rows] if qb_fp8 else ws.dummy_bf16
            c_in = ws.c_in_bf16[:c]
            _dsa_dual_qakva_rmsnorm_fp8_kernel[(N_rows,)](
                qkva,
                lp["dsa_qa_norm_w"],
                lp["dsa_kva_norm_w"],
                qlora_bf,
                qlora_q,
                ws.qlora_sc,
                c_in.view(N_rows, cfg.dsa_kv_lora_rank),
                eps,
                D_Q=cfg.dsa_q_lora_rank,
                BLOCK_Q=triton.next_power_of_2(cfg.dsa_q_lora_rank),
                D_KV=cfg.dsa_kv_lora_rank,
                BLOCK_KV=triton.next_power_of_2(cfg.dsa_kv_lora_rank),
                WRITE_Q_BF16=not qb_fp8,
                WRITE_Q_FP8=qb_fp8,
                num_warps=8,
            )

            q_nope = glm53_linear(
                None if qb_fp8 else qlora_bf,
                lp["w_dsa_qb"],
                x_fp8=qlora_q if qb_fp8 else None,
                x_scale=ws.qlora_sc[:N_rows] if qb_fp8 else None,
                hw_profile=prof,
            )
            wkc_obj: DSA3DWeight = lp["dsa_wkc"]
            if wkc_obj.use_fp8:
                assert wkc_obj.w_fp8 is not None and wkc_obj.scale_2d is not None
                grid_kc = (triton.cdiv(N_rows, 64) * (512 // 64), loc_dsa_h)
                _dsa_wkc_fp8_to_qgrp_kernel[grid_kc](
                    q_nope.view(N_rows, loc_dsa_h * 256),
                    wkc_obj.w_fp8,
                    wkc_obj.scale_2d,
                    ws.q_grp[:c],
                    N_rows,
                    LOC_H=loc_dsa_h,
                    B_PROP=B,
                    N_H_GROUPS=ws.n_h_groups,
                    G_TILE=ws.g_tile,
                    num_warps=4,
                )
            else:
                assert wkc_obj.w_bf16 is not None
                q_lat_hf = torch.bmm(
                    q_nope.view(N_rows, loc_dsa_h, 256).transpose(0, 1).contiguous(),
                    wkc_obj.w_bf16,
                )
                _dsa_pack_qlat_groups_kernel[(N_rows, loc_dsa_h)](
                    q_lat_hf,
                    ws.q_grp[:c],
                    c,
                    B=B,
                    N_H_GROUPS=ws.n_h_groups,
                    G_TILE=ws.g_tile,
                    num_warps=4,
                )

            dlid = lp["dsa_target_layer"]
            kvd = dsa_kv_descs[dlid]
            sel_s = dsa_sel_slots[dlid]
            cnt_s = (
                dsa_sel_cnts[dlid]
                if (dsa_sel_cnts is not None and dlid in dsa_sel_cnts)
                else ws.ones_cnt[:c]
            )
            _dsa_mla_splitk_indirect_flash_kernel[(c * ws.n_h_groups, split_k)](
                ws.q_grp[:c],
                kvd.kv_buf,
                kvd.kv_scale_buf,
                sel_s,
                cnt_s,
                ws.o_part,
                ws.lse_part,
                kvd.stride_kv_page,
                kvd.stride_kv_slot,
                kvd.stride_sc_page,
                kvd.stride_sc_slot,
                kvd.k_global_scale,
                sel_s.shape[1],
                N_H_GROUPS=ws.n_h_groups,
                M_GRP=ws.m_grp,
                SPLIT_K=split_k,
                PAGE_SIZE=kvd.page_size,
                IS_PAGED_4D=kvd.is_paged_4d,
                KV_MODE=kvd.kv_quant_mode,
                BLOCK_M=ws.dsa_block_m,
                num_warps=4,
            )

            wvc_obj: DSA3DWeight = lp["dsa_wvc"]
            sink_m = ws.sink_mass[:N_rows]
            _dsa_mla_combine_sink_kernel[(N_rows, loc_dsa_h)](
                ws.q_grp[:c],
                c_in,
                ws.o_part,
                ws.lse_part,
                lp["dsa_sink_logits"],
                ws.o_lat_hfirst[: loc_dsa_h * N_rows]
                if not wvc_obj.use_fp8
                else ws.dummy_bf16,
                ws.o_lat_fp8[:N_rows] if wvc_obj.use_fp8 else ws.dummy_bf16,
                ws.o_lat_sc[:N_rows] if wvc_obj.use_fp8 else ws.dummy_f32,
                sink_m,
                c,
                B_PROP=B,
                N_QH=loc_dsa_h,
                N_H_GROUPS=ws.n_h_groups,
                G_TILE=ws.g_tile,
                M_GRP=ws.m_grp,
                SPLIT_K=split_k,
                WRITE_FP8=wvc_obj.use_fp8,
                num_warps=4,
            )
            if wvc_obj.use_fp8:
                assert wvc_obj.w_fp8 is not None and wvc_obj.scale_2d is not None
                o_heads = ws.o_heads_bf16[:N_rows]
                grid_vc = (triton.cdiv(N_rows, 64) * (256 // 64), loc_dsa_h)
                _dsa_wvc_fp8_to_oheads_kernel[grid_vc](
                    ws.o_lat_fp8[:N_rows],
                    ws.o_lat_sc[:N_rows],
                    wvc_obj.w_fp8,
                    wvc_obj.scale_2d,
                    o_heads,
                    N_rows,
                    LOC_H=loc_dsa_h,
                    num_warps=4,
                )
            else:
                assert wvc_obj.w_bf16 is not None
                o_lat_hf = ws.o_lat_hfirst[: loc_dsa_h * N_rows].view(
                    loc_dsa_h, N_rows, 512
                )
                o_heads = (
                    torch.bmm(o_lat_hf, wvc_obj.w_bf16)
                    .transpose(0, 1)
                    .contiguous()
                    .view(N_rows, loc_dsa_h * 256)
                )
            ao_part = glm53_linear(
                o_heads,
                lp["w_dsa_o"],
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
                hw_profile=prof,
            )

            # 2C. Channel-Wise CLSM-KDA (`layers.{3, 4}`) + Compact BF16 / FP32 TP AllReduce
            has_kda = lp["has_kda"]
            has_sc_sink = lp["has_scalar_sink"]
            sink_inv_scale = 1.0
            if has_kda:
                klid = lp["kda_target_layer"]
                is_wy = lp["kda_is_wy"]
                kmain_fp8 = lp["w_kda_main"].needs_fp8_act
                kmain = glm53_linear(
                    None if kmain_fp8 else attn_in_bf,
                    lp["w_kda_main"],
                    x_fp8=xq_h if kmain_fp8 else None,
                    x_scale=ws.xq_sc[:N_rows] if kmain_fp8 else None,
                    hw_profile=prof,
                ).view(N_rows, -1)

                if cfg.kda_use_conv_silu and kda_bnd_x is not None and klid in kda_bnd_x:
                    qkv_bnd = glm53_linear(
                        kda_bnd_x[klid],
                        lp["w_kda_bnd"],
                        scratch_fp8=ws.scratch_fp8,
                        scratch_scale=ws.scratch_sc,
                        hw_profile=prof,
                    )
                    bnd_val = (
                        kda_bnd_valid
                        if kda_bnd_valid is not None
                        else ws.zeros_bnd_val[:c]
                    )
                else:
                    qkv_bnd = ws.dummy_bf16
                    bnd_val = ws.zeros_bnd_val[:c]

                if is_wy:
                    b_pad = lp["kda_b_pad"]
                    fg_buf = ws.kda_fg_in.view(-1)[: 2 * N_rows * 128].view(
                        2, N_rows, 128
                    )
                    fg_buf[0].copy_(
                        kmain[:, 3 * loc_kda_d + b_pad : 3 * loc_kda_d + b_pad + 128]
                    )
                    fg_buf[1].copy_(kmain[:, 3 * loc_kda_d + b_pad + 128 :])
                    fg_out = torch.bmm(fg_buf, lp["kda_fg_b_bmm"])
                    f_raw_2d = fg_out[0]
                    z_gate_2d = fg_out[1]
                else:
                    f_raw_2d = ws.dummy_bf16
                    z_gate_2d = kmain[:, loc_kda_d:] @ lp["kda_gb_t"]

                _kda_conv4_silu_l2norm_prep_kernel[(c, loc_kda_h)](
                    kmain,
                    f_raw_2d,
                    qkv_bnd,
                    bnd_val,
                    lp["kda_conv_w"],
                    lp["kda_dt_bias"],
                    lp["kda_a_log"],
                    ws.kda_qk_dec[:c],
                    ws.kda_q_sc[:c],
                    ws.kda_k[:c],
                    ws.kda_v[:c],
                    ws.kda_cg[:c],
                    ws.kda_beta[:c],
                    kmain.stride(0),
                    qkv_bnd.stride(1) if qkv_bnd.ndim == 3 else 0,
                    cfg.kda_lower_bound,
                    USE_CONV_SILU=cfg.kda_use_conv_silu,
                    IS_WY=is_wy,
                    N_H=loc_kda_h,
                    B_PROP=B,
                    BLOCK_B=ws.block_b_kda,
                    num_warps=4,
                )

                ssm_pool = (
                    kda_ssm_pools[klid]
                    if (kda_ssm_pools is not None and klid in kda_ssm_pools)
                    else ws.dummy_f32
                )
                direct_state = kda_mamba_slots is None
                _kda_state_wy_gated_norm_kernel[(c, loc_kda_h)](
                    ws.kda_qk_dec[:c],
                    ws.kda_q_sc[:c],
                    ws.kda_k[:c],
                    ws.kda_v[:c],
                    ws.kda_cg[:c],
                    ws.kda_beta[:c],
                    z_gate_2d,
                    ssm_pool,
                    kda_mamba_slots if not direct_state else ws.ones_cnt[:c],
                    valid_prev,
                    lp["kda_o_norm_w"],
                    ws.kda_ogated[:N_rows],
                    ssm_pool.stride(0) if ssm_pool.ndim == 4 else 0,
                    ssm_pool.stride(1) if ssm_pool.ndim == 4 else 0,
                    eps,
                    IS_WY=is_wy,
                    K_LAST=kda_k_last,
                    DIRECT_BATCH_STATE=direct_state,
                    N_H=loc_kda_h,
                    B_PROP=B,
                    BLOCK_B=ws.block_b_kda,
                    num_warps=4,
                )
                ko_part = glm53_linear(
                    ws.kda_ogated[:N_rows],
                    lp["w_kda_o_folded"],
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                    hw_profile=prof,
                )

                if has_sc_sink:
                    torch.mm(
                        sink_m, lp["sink_stat_w_local"], out=ws.sink_dot_local[:N_rows]
                    )

                if self._tp_size > 1:
                    if ws.tp_comm_bf16 is not None:
                        comm_bf = ws.tp_comm_bf16[:N_rows]
                        comm_stride = comm_bf.stride(0)
                        _pack_tp_kda_comm_kernel[(N_rows,)](
                            ao_part,
                            ko_part,
                            ws.sink_dot_local[:N_rows],
                            comm_bf,
                            comm_stride,
                            HAS_SINK=has_sc_sink,
                            SINK_SCALE=16.0,
                            D=H,
                            num_warps=8,
                        )
                        self._tp_all_reduce_inplace(comm_bf)
                        sub_main: torch.Tensor = comm_bf
                        sub_stride = comm_stride
                        sub2_buf: torch.Tensor = comm_bf
                        sub2_stride = comm_stride
                        sub2_col = H
                        sdot_buf: torch.Tensor = (
                            comm_bf if has_sc_sink else ws.dummy_f32
                        )
                        sdot_stride = comm_stride
                        sdot_col = 2 * H
                        sink_inv_scale = 0.0625
                    else:
                        assert ws.tp_comm_f32 is not None
                        comm_w = 2 * H + (1 if has_sc_sink else 0)
                        comm = ws.tp_comm_f32.view(-1)[: N_rows * comm_w].view(
                            N_rows, comm_w
                        )
                        comm[:, :H].copy_(ao_part)
                        comm[:, H : 2 * H].copy_(ko_part)
                        if has_sc_sink:
                            comm[:, 2 * H :].copy_(ws.sink_dot_local[:N_rows])
                        self._tp_all_reduce_inplace(comm)
                        sub_main = comm
                        sub_stride = comm.stride(0)
                        sub2_buf = comm
                        sub2_stride = comm.stride(0)
                        sub2_col = H
                        sdot_buf = comm if has_sc_sink else ws.dummy_f32
                        sdot_stride = comm.stride(0)
                        sdot_col = 2 * H
                else:
                    sub_main = ao_part
                    sub_stride = H
                    sub2_buf = ko_part
                    sub2_stride = H
                    sub2_col = 0
                    sdot_buf = (
                        ws.sink_dot_local[:N_rows] if has_sc_sink else ws.dummy_f32
                    )
                    sdot_stride = 1
                    sdot_col = 0
            else:
                if self._tp_size > 1:
                    if cfg.bf16_tp_comm:
                        self._tp_all_reduce_inplace(ao_part)
                        sub_main = ao_part
                        sub_stride = H
                    else:
                        assert ws.tp_comm_f32 is not None
                        comm1 = ws.tp_comm_f32.view(-1)[: N_rows * H].view(N_rows, H)
                        comm1.copy_(ao_part)
                        self._tp_all_reduce_inplace(comm1)
                        sub_main = comm1
                        sub_stride = comm1.stride(0)
                else:
                    sub_main = ao_part
                    sub_stride = H
                sub2_buf = ws.dummy_bf16
                sub2_stride = 0
                sub2_col = 0
                sdot_buf = ws.dummy_f32
                sdot_stride = 0
                sdot_col = 0

            # 2D. Attn DFlashConv2 finish + residual + post_norm (+ optional QSP read_norm!)
            is_pre_mlp_hop = (cfg.qsp_inject_pos == "pre_mlp") and (
                li in self.layer_to_hop
            )
            hi_pre = self.layer_to_hop[li] if is_pre_mlp_hop else -1
            hp_pre = self.hop_packs[hi_pre] if is_pre_mlp_hop else None
            use_attn_conv = lp["w_attn_conv_proj"] is not None
            use_mlp_conv = lp["w_mlp_conv_proj"] is not None
            mlp_conv_fp8 = bool(
                use_mlp_conv and lp["w_mlp_conv_proj"].needs_fp8_act
            )
            mlp_gu_fp8 = lp["w_mlp_gu"].needs_fp8_act

            if is_pre_mlp_hop:
                assert hp_pre is not None
                norm1_fp8 = self.w_qsp_pfx_q.needs_fp8_act
                norm1_bf16 = not norm1_fp8
                has_norm2 = B > 1
                norm2_fp8 = bool(has_norm2 and hp_pre["w_read_gu"].needs_fp8_act)
            else:
                norm1_fp8 = mlp_conv_fp8 or bool((not use_mlp_conv) and mlp_gu_fp8)
                norm1_bf16 = use_mlp_conv or (not mlp_gu_fp8)
                has_norm2 = False
                norm2_fp8 = False

            _glm53_conv2_finish_add_rmsnorm_kernel[(c, B)](
                sub_main,
                sub2_buf,
                sdot_buf,
                c_attn,
                lp["attn_conv_base"] if use_attn_conv else ws.dummy_bf16,
                h_cur,
                ws.dummy_bf16,
                lp["post_norm_w"] if not is_pre_mlp_hop else hp_pre["state_norm_w"],  # type: ignore[index]
                h_cur,
                hn_cur
                if not is_pre_mlp_hop
                else (ws.qsp_hn_bf[:c] if norm1_bf16 else hn_cur),
                xq_h if norm1_fp8 else ws.dummy_bf16,
                ws.xq_sc,
                hp_pre["read_norm_w"] if has_norm2 else ws.dummy_bf16,  # type: ignore[index]
                ws.qsp_hq_n[:N_snd] if has_norm2 else ws.dummy_bf16,
                ws.qsp_snd_fp8[:N_snd] if norm2_fp8 else ws.dummy_bf16,
                ws.qsp_snd_sc if has_norm2 else ws.dummy_f32,
                sub_stride,
                sub2_stride,
                sub2_col,
                sdot_stride,
                sdot_col,
                lp["sink_stat_bias"] if has_sc_sink else 0.0,
                eps,
                B=B,
                USE_CONV=use_attn_conv,
                HAS_SUB2=has_kda,
                HAS_SCALAR_SINK=has_sc_sink,
                SINK_DOT_INV_SCALE=sink_inv_scale,
                HAS_EXTRA=False,
                DO_NORM=True,
                WRITE_NORM_BF16=norm1_bf16,
                WRITE_NORM_FP8=norm1_fp8,
                HAS_NORM2=has_norm2,
                B_NORM2=max(0, B - 1),
                NORM2_ON_PRIMARY_OUT=False,
                WRITE_NORM2_BF16=has_norm2,
                WRITE_NORM2_FP8=norm2_fp8,
                WRITE_NORM2_AMAX=False,
                D=H,
                num_warps=8,
            )

            # 2E. Pre-MLP Top-16 Sharp Soft-Token Spine (`layers.{3, 4}`)
            if is_pre_mlp_hop:
                assert hp_pre is not None
                if B > 1:
                    rgu_fp8 = hp_pre["w_read_gu"].needs_fp8_act
                    r_gu = glm53_linear(
                        None if rgu_fp8 else ws.qsp_hq_n[:N_snd],
                        hp_pre["w_read_gu"],
                        x_fp8=ws.qsp_snd_fp8[:N_snd] if rgu_fp8 else None,
                        x_scale=ws.qsp_snd_sc[:N_snd] if rgu_fp8 else None,
                        hw_profile=prof,
                    )
                    rup_fp8 = hp_pre["w_read_up_scaled"].needs_fp8_act
                    _swiglu_bf16_or_fp8_kernel[(N_snd,)](
                        r_gu,
                        ws.qsp_vact[:N_snd] if not rup_fp8 else ws.dummy_bf16,
                        ws.qsp_vact_fp8[:N_snd] if rup_fp8 else ws.dummy_bf16,
                        ws.qsp_vact_sc[:N_snd],
                        WRITE_FP8=rup_fp8,
                        D_FF=cfg.qsp_translator_rank,
                        BLOCK_FF=triton.next_power_of_2(cfg.qsp_translator_rank),
                        num_warps=4,
                    )
                    hq_up = glm53_linear(
                        None if rup_fp8 else ws.qsp_vact[:N_snd],
                        hp_pre["w_read_up_scaled"],
                        x_fp8=ws.qsp_vact_fp8[:N_snd] if rup_fp8 else None,
                        x_scale=ws.qsp_vact_sc[:N_snd] if rup_fp8 else None,
                        hw_profile=prof,
                    )
                    lm_core_fp8 = self.w_qsp_lm_core.needs_fp8_act
                    _qsp_add_quant_fp8_kernel[(N_snd,)](
                        ws.qsp_hq_n[:N_snd],
                        hq_up,
                        ws.qsp_hq_flat[:N_snd] if not lm_core_fp8 else ws.dummy_bf16,
                        ws.qsp_snd_fp8[:N_snd] if lm_core_fp8 else ws.dummy_bf16,
                        ws.qsp_snd_sc[:N_snd],
                        WRITE_BF16=not lm_core_fp8,
                        WRITE_FP8=lm_core_fp8,
                        D=H,
                        num_warps=8,
                    )
                    lg_core = glm53_linear(
                        None if lm_core_fp8 else ws.qsp_hq_flat[:N_snd],
                        self.w_qsp_lm_core,
                        x_fp8=ws.qsp_snd_fp8[:N_snd] if lm_core_fp8 else None,
                        x_scale=ws.qsp_snd_sc[:N_snd] if lm_core_fp8 else None,
                        hw_profile=prof,
                    )
                    _qsp_core8k_tile_top16_kernel[(N_snd, ws.n_tiles_core)](
                        lg_core,
                        ws.qsp_top_vals[:N_snd],
                        ws.qsp_top_ids[:N_snd],
                        cfg.qsp_core_k,
                        lg_core.stride(0),
                        N_TILES_CORE=ws.n_tiles_core,
                        BLOCK_CORE=512,
                        TOP_M=ws.top_m,
                        num_warps=4,
                    )

                pfx_q_fp8 = self.w_qsp_pfx_q.needs_fp8_act
                q_pfx = glm53_linear(
                    None if pfx_q_fp8 else ws.qsp_hn_bf[:c],
                    self.w_qsp_pfx_q,
                    x_fp8=xq_h if pfx_q_fp8 else None,
                    x_scale=ws.xq_sc[:N_rows] if pfx_q_fp8 else None,
                    hw_profile=prof,
                )

                pfx_kv_fp8 = self.w_qsp_pfx_kv.needs_fp8_act
                _qsp_top16_parallel_emb_norm_fp8_kernel[(c, B)](
                    ea,
                    ws.qsp_top_vals[:N_snd] if B > 1 else ws.dummy_f32,
                    ws.qsp_top_ids[:N_snd] if B > 1 else ws.ones_cnt,
                    self.qsp_emb_core,
                    hp_pre["emb_norm_w"],
                    ws.qsp_en_bf[:c] if not pfx_kv_fp8 else ws.dummy_bf16,
                    xq_h if pfx_kv_fp8 else ws.dummy_bf16,
                    ws.xq_sc,
                    hp_pre["beta"],
                    eps,
                    cfg.qsp_core_k,
                    B=B,
                    TOP_M=ws.top_m,
                    CAND_CAP=ws.qsp_cand_cap,
                    PAD_CAND=ws.qsp_pad_cand,
                    WRITE_FP8=pfx_kv_fp8,
                    D=H,
                    num_warps=8,
                )
                kv_pfx = glm53_linear(
                    None if pfx_kv_fp8 else ws.qsp_en_bf[:c],
                    self.w_qsp_pfx_kv,
                    x_fp8=xq_h if pfx_kv_fp8 else None,
                    x_scale=ws.xq_sc[:N_rows] if pfx_kv_fp8 else None,
                    hw_profile=prof,
                )

                wproj_fp8 = hp_pre["w_write_proj"].needs_fp8_act
                _qsp_spine_minimal_fp8_kernel[(c, B)](
                    q_pfx,
                    kv_pfx,
                    self.qsp_alibi,
                    ws.qsp_u_bf[:N_rows] if not wproj_fp8 else ws.dummy_bf16,
                    ws.qsp_u_fp8[:N_rows] if wproj_fp8 else ws.dummy_bf16,
                    ws.qsp_u_sc,
                    B=B,
                    B_ALIBI=self.qsp_alibi.shape[1],
                    WRITE_FP8=wproj_fp8,
                    num_warps=4,
                )
                wproj = glm53_linear(
                    None if wproj_fp8 else ws.qsp_u_bf[:N_rows],
                    hp_pre["w_write_proj"],
                    x_fp8=ws.qsp_u_fp8[:N_rows] if wproj_fp8 else None,
                    x_scale=ws.qsp_u_sc[:N_rows] if wproj_fp8 else None,
                    hw_profile=prof,
                )
                _qsp_rms_writeback_ctx_rmsnorm_kernel[(c, B)](
                    h_cur,
                    wproj,
                    ws.dummy_bf16,
                    valid_prev,
                    lp["post_norm_w"],
                    h_cur,
                    hn_cur,
                    hp_pre["write_scale"],
                    eps,
                    B=B,
                    HAS_CTX_NEXT=False,
                    DO_NORM=True,
                    D=H,
                    num_warps=8,
                )
                if not use_mlp_conv and mlp_gu_fp8:
                    _glm53_rmsnorm_bf16_and_fp8_kernel[(N_rows,)](
                        h_cur.view(N_rows, H),
                        lp["post_norm_w"],
                        hn_cur.view(N_rows, H),
                        xq_h,
                        ws.xq_sc,
                        H,
                        eps,
                        WRITE_BF16=False,
                        WRITE_FP8=True,
                        D=H,
                        BLOCK_D=H,
                        num_warps=8,
                    )

            # 2F. Dense-12288 SwiGLU FFN + `mlp_conv` finish
            if use_mlp_conv:
                mconv_preq = (not is_pre_mlp_hop) and mlp_conv_fp8
                c_mlp = glm53_linear(
                    None if mconv_preq else hn_cur,
                    lp["w_mlp_conv_proj"],
                    x_fp8=xq_h if mconv_preq else None,
                    x_scale=ws.xq_sc[:N_rows] if mconv_preq else None,
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                    hw_profile=prof,
                )
                _glm53_conv2_prep_quant_fp8_kernel[(c, B)](
                    hn_cur,
                    c_mlp,
                    lp["mlp_conv_base"],
                    hn_conv,
                    xq_h if mlp_gu_fp8 else ws.dummy_bf16,
                    ws.xq_sc,
                    B=B,
                    WRITE_FP8=mlp_gu_fp8,
                    WRITE_BF16=not mlp_gu_fp8,
                    D=H,
                    num_warps=8,
                )
                mlp_in_bf = hn_conv
            else:
                c_mlp = ws.dummy_bf16
                mlp_in_bf = hn_cur

            gu = glm53_linear(
                None if mlp_gu_fp8 else mlp_in_bf,
                lp["w_mlp_gu"],
                x_fp8=xq_h if mlp_gu_fp8 else None,
                x_scale=ws.xq_sc[:N_rows] if mlp_gu_fp8 else None,
                hw_profile=prof,
            )
            mlp_dn_fp8 = lp["w_mlp_down"].needs_fp8_act
            blk_ff = min(2048, triton.next_power_of_2(D_FF))
            _swiglu_bf16_or_fp8_kernel[(N_rows,)](
                gu,
                ws.mlp_act_bf[:N_rows] if not mlp_dn_fp8 else ws.dummy_bf16,
                xq_ff if mlp_dn_fp8 else ws.dummy_bf16,
                ws.xq_sc,
                WRITE_FP8=mlp_dn_fp8,
                D_FF=D_FF,
                BLOCK_FF=blk_ff,
                num_warps=4 if blk_ff <= 1024 else 8,
            )
            mo = glm53_linear(
                None if mlp_dn_fp8 else ws.mlp_act_bf[:N_rows],
                lp["w_mlp_down"],
                x_fp8=xq_ff if mlp_dn_fp8 else None,
                x_scale=ws.xq_sc[:N_rows] if mlp_dn_fp8 else None,
                hw_profile=prof,
            )
            if self._tp_sharded_mlp:
                if cfg.bf16_tp_comm:
                    self._tp_all_reduce_inplace(mo)
                else:
                    assert ws.tp_comm_f32 is not None
                    comm_m = ws.tp_comm_f32.view(-1)[: N_rows * H].view(N_rows, H)
                    comm_m.copy_(mo)
                    self._tp_all_reduce_inplace(comm_m)
                    mo.copy_(comm_m)

            is_last = li == L - 1
            next_ctx = ctx_deltas[li + 1] if not is_last else None
            has_next_ctx = next_ctx is not None
            has_tail = is_last and (cfg.tail_mode == "causal_dual")
            if is_last:
                lm_target = (
                    self.w_lm_head_shard
                    if self.w_lm_head_shard is not None
                    else self.w_lm_head
                )
                assert lm_target is not None
                out_norm1_fp8 = lm_target.needs_fp8_act
                out_norm1_bf16 = True
            else:
                nxt_lp = self.layer_packs[li + 1]
                nxt_conv = nxt_lp["w_attn_conv_proj"] is not None
                nxt_conv_fp8 = bool(
                    nxt_conv and nxt_lp["w_attn_conv_proj"].needs_fp8_act
                )
                out_norm1_fp8 = nxt_conv_fp8 or bool(
                    (not nxt_conv) and nxt_lp["w_dsa_qkva"].needs_fp8_act
                )
                out_norm1_bf16 = nxt_conv or (not out_norm1_fp8)

            tail_guh_fp8 = bool(has_tail and self.w_tail_gu_h.needs_fp8_act)
            _glm53_conv2_finish_add_rmsnorm_kernel[(c, B)](
                mo,
                ws.dummy_bf16,
                ws.dummy_f32,
                c_mlp,
                lp["mlp_conv_base"] if use_mlp_conv else ws.dummy_bf16,
                h_cur,
                next_ctx if has_next_ctx else ws.dummy_bf16,
                self.final_norm_w if is_last else self.layer_packs[li + 1]["in_norm_w"],
                h_cur,
                hn_cur,
                xq_h if out_norm1_fp8 else ws.dummy_bf16,
                ws.xq_sc,
                self.tail_h_norm_w if has_tail else ws.dummy_bf16,
                ws.tail_hn_pre[:c] if (has_tail and not tail_guh_fp8) else ws.dummy_bf16,
                ws.tail_hn_fp8[:N_rows] if tail_guh_fp8 else ws.dummy_bf16,
                ws.tail_hn_sc[:N_rows] if tail_guh_fp8 else ws.dummy_f32,
                H,
                0,
                0,
                0,
                0,
                0.0,
                eps,
                B=B,
                USE_CONV=use_mlp_conv,
                HAS_SUB2=False,
                HAS_SCALAR_SINK=False,
                HAS_EXTRA=has_next_ctx,
                DO_NORM=True,
                WRITE_NORM_BF16=out_norm1_bf16,
                WRITE_NORM_FP8=out_norm1_fp8,
                HAS_NORM2=has_tail,
                B_NORM2=B,
                NORM2_ON_PRIMARY_OUT=True,
                WRITE_NORM2_BF16=has_tail and (not tail_guh_fp8),
                WRITE_NORM2_FP8=tail_guh_fp8,
                WRITE_NORM2_AMAX=False,
                D=H,
                num_warps=8,
            )

        # ---- 3. Pass-1 TP-Sharded / Full-Vocab Top-K + Hoisted Single-Vocab `E` Tail Walk ----
        h_raw = hn_cur  # [c, B, H]
        K_cand = min(ws.k_cand, cfg.vocab_size)
        if self._tp_sharded_lm_head and self.w_lm_head_shard is not None:
            lm_fp8 = self.w_lm_head_shard.needs_fp8_act
            p1_shard = glm53_linear(
                None if lm_fp8 else h_raw.view(N_rows, H),
                self.w_lm_head_shard,
                x_fp8=xq_h if lm_fp8 else None,
                x_scale=ws.xq_sc[:N_rows] if lm_fp8 else None,
                hw_profile=prof,
            )
            assert (
                ws.tp_local_pkt is not None
                and ws.tp_gather_pkt is not None
                and ws.tp_cand_buf is not None
            )
            cand_b_c_k = tp_sharded_vocab_topk(
                p1_shard,
                K_cand,
                num_proposals=B,
                tp_rank=self._tp_rank,
                tp_size=self._tp_size,
                tp_group=self._tp_group,
                strided_interleave=self._lm_head_strided,
                stage1_vals_buf=ws.stage1_vals,
                stage1_ids_buf=ws.stage1_ids,
                local_pkt_buf=ws.tp_local_pkt,
                gather_pkt_buf=ws.tp_gather_pkt,
                cand_out_buf=ws.tp_cand_buf,
                all_gather_fn=self._all_gather_fn,
            )
        else:
            assert self.w_lm_head is not None
            lm_fp8 = self.w_lm_head.needs_fp8_act
            p1_logits = glm53_linear(
                None if lm_fp8 else h_raw.view(N_rows, H),
                self.w_lm_head,
                x_fp8=xq_h if lm_fp8 else None,
                x_scale=ws.xq_sc[:N_rows] if lm_fp8 else None,
                hw_profile=prof,
            )
            cand_b_c_k = triton_fast_vocab_topk(
                p1_logits,
                K_cand,
                ws.stage1_vals,
                ws.stage1_ids,
                num_proposals=B,
            )

        is_stoch = sampling_mode == "stochastic"
        if is_stoch:
            ws.cand_ids_out.view(-1)[: c * B * K_cand].view(c, B, K_cand).copy_(
                cand_b_c_k.transpose(0, 1)
            )
            assert (
                temps is not None
                and top_ks is not None
                and top_ps is not None
                and is_greedy_mask is not None
                and u_rand is not None
            )
            eff_min_ps = min_ps if min_ps is not None else ws.zeros_min_p[:c]

        # Hoist left-half `w_tail_gu_h(hn_tail_all)` outside the `B_PROP` autoregressive loop!
        if cfg.tail_mode == "causal_dual":
            guh_fp8 = self.w_tail_gu_h.needs_fp8_act
            gu_h_all = glm53_linear(
                None if guh_fp8 else ws.tail_hn_pre[:c].view(N_rows, H),
                self.w_tail_gu_h,
                x_fp8=ws.tail_hn_fp8[:N_rows] if guh_fp8 else None,
                x_scale=ws.tail_hn_sc[:N_rows] if guh_fp8 else None,
                hw_profile=prof,
            ).view(c, B, 2 * cfg.tail_intermediate_size)
        else:
            gu_h_all = ws.dummy_bf16

        ws.cur_tok[:c].copy_(anc_tok)
        block_k_dot = 64 if K_cand >= 64 else 16
        n_tiles_cand = (K_cand + block_k_dot - 1) // block_k_dot
        pad_tiles_cand = triton.next_power_of_2(max(16, n_tiles_cand))
        pad_kcand = triton.next_power_of_2(max(16, K_cand))
        scores_c = ws.cand_scores.view(-1)[: c * K_cand].view(c, K_cand)
        tmax_v_c = ws.tmax_val.view(-1)[: c * n_tiles_cand].view(c, n_tiles_cand)
        tmax_t_c = ws.tmax_tok.view(-1)[: c * n_tiles_cand].view(c, n_tiles_cand)
        assert self.w_lm_head is not None
        head_is_fp8 = self.w_lm_head.mode == "fp8"

        for s in range(B):
            if cfg.tail_mode == "causal_dual":
                tdn_fp8 = self.w_tail_down.needs_fp8_act
                if self._has_gue_cache:
                    _tail_cached_gue_add_swiglu_fp8_kernel[(c,)](
                        ws.cur_tok[:c],
                        gu_h_all,
                        self.tail_gue_fp8 if self._gue_is_fp8 else ws.dummy_bf16,
                        self.tail_gue_sc if self._gue_is_fp8 else ws.dummy_f32,
                        self.tail_gue_bf16 if not self._gue_is_fp8 else ws.dummy_bf16,
                        ws.tail_swiglu_bf16[:c] if not tdn_fp8 else ws.dummy_bf16,
                        ws.tail_swiglu_fp8[:c] if tdn_fp8 else ws.dummy_bf16,
                        ws.tail_swiglu_sc,
                        cfg.vocab_size,
                        s,
                        B_MAX=B,
                        D_FF=cfg.tail_intermediate_size,
                        GUE_IS_FP8=self._gue_is_fp8,
                        WRITE_FP8=tdn_fp8,
                        num_warps=8,
                    )
                else:
                    assert self.w_tail_gu_e is not None
                    gue_fp8 = self.w_tail_gu_e.needs_fp8_act
                    _tail_emb_norm_fp8_kernel[(c,)](
                        ws.cur_tok[:c],
                        self.embed_w,
                        self.tail_emb_norm_w,
                        ws.tail_en_bf16[:c],
                        ws.tail_en_fp8[:c] if gue_fp8 else ws.dummy_bf16,
                        ws.tail_en_sc,
                        cfg.vocab_size,
                        eps,
                        WRITE_BF16=not gue_fp8,
                        WRITE_FP8=gue_fp8,
                        D=H,
                        num_warps=8,
                    )
                    gu_e = glm53_linear(
                        None if gue_fp8 else ws.tail_en_bf16[:c],
                        self.w_tail_gu_e,
                        x_fp8=ws.tail_en_fp8[:c] if gue_fp8 else None,
                        x_scale=ws.tail_en_sc[:c] if gue_fp8 else None,
                        hw_profile=prof,
                    )
                    _tail_add_gu_swiglu_fp8_kernel[(c,)](
                        gu_h_all,
                        gu_e,
                        ws.tail_swiglu_bf16[:c] if not tdn_fp8 else ws.dummy_bf16,
                        ws.tail_swiglu_fp8[:c] if tdn_fp8 else ws.dummy_bf16,
                        ws.tail_swiglu_sc,
                        s,
                        B_MAX=B,
                        D_FF=cfg.tail_intermediate_size,
                        WRITE_FP8=tdn_fp8,
                        num_warps=8,
                    )

                t_delta = glm53_linear(
                    None if tdn_fp8 else ws.tail_swiglu_bf16[:c],
                    self.w_tail_down,
                    x_fp8=ws.tail_swiglu_fp8[:c] if tdn_fp8 else None,
                    x_scale=ws.tail_swiglu_sc[:c] if tdn_fp8 else None,
                    hw_profile=prof,
                )

                if cfg.tail_use_self_attn:
                    tqkv_fp8 = self.w_tail_pfx_qkv.needs_fp8_act
                    _add_and_rmsnorm_fp8_kernel[(c,)](
                        h_raw[:, s, :],
                        t_delta,
                        self.tail_pfx_norm_w,
                        ws.tail_m[:c],
                        ws.tail_mn_bf16[:c] if not tqkv_fp8 else ws.dummy_bf16,
                        ws.tail_mn_fp8[:c] if tqkv_fp8 else ws.dummy_bf16,
                        ws.tail_mn_sc,
                        B * H,
                        H,
                        eps,
                        WRITE_FP8=tqkv_fp8,
                        D=H,
                        num_warps=8,
                    )
                    t_qkv = glm53_linear(
                        None if tqkv_fp8 else ws.tail_mn_bf16[:c],
                        self.w_tail_pfx_qkv,
                        x_fp8=ws.tail_mn_fp8[:c] if tqkv_fp8 else None,
                        x_scale=ws.tail_mn_sc[:c] if tqkv_fp8 else None,
                        hw_profile=prof,
                    )
                    to_fp8 = self.w_tail_pfx_o.needs_fp8_act
                    _pfx7_kv_store_attn_fp8_kernel[(c,)](
                        t_qkv,
                        ws.tail_k[:c],
                        ws.tail_v[:c],
                        self.tail_alibi,
                        ws.tail_ao_bf16[:c] if not to_fp8 else ws.dummy_bf16,
                        ws.tail_ao_fp8[:c] if to_fp8 else ws.dummy_bf16,
                        ws.tail_ao_sc,
                        STEP_S=s,
                        NH=cfg.tail_num_heads,
                        B_MAX=B,
                        HD=H // cfg.tail_num_heads,
                        WRITE_FP8=to_fp8,
                        num_warps=8,
                    )
                    x_base = ws.tail_m[:c]
                    x_stride = H
                    x2_add = glm53_linear(
                        None if to_fp8 else ws.tail_ao_bf16[:c],
                        self.w_tail_pfx_o,
                        x_fp8=ws.tail_ao_fp8[:c] if to_fp8 else None,
                        x_scale=ws.tail_ao_sc[:c] if to_fp8 else None,
                        hw_profile=prof,
                    )
                    has_x2 = True
                else:
                    x_base = h_raw[:, s, :]
                    x_stride = B * H
                    x2_add = t_delta
                    has_x2 = True
            else:
                x_base = h_raw[:, s, :]
                x_stride = B * H
                x2_add = ws.dummy_bf16
                has_x2 = False

            cids_s = cand_b_c_k[s]
            _wgmma_gather_dot_fp8_or_bf16_kernel[(c, n_tiles_cand)](
                x_base,
                x2_add,
                self.lm_head_bf16 if not head_is_fp8 else ws.dummy_bf16,
                self.w_lm_head.w_fp8_row if head_is_fp8 else ws.dummy_bf16,
                self.w_lm_head.scale_1d if head_is_fp8 else ws.dummy_f32,
                cids_s,
                scores_c,
                tmax_v_c,
                tmax_t_c,
                cfg.vocab_size,
                K_cand,
                n_tiles_cand,
                x_stride,
                cids_s.stride(0),
                USE_FP8_W=head_is_fp8,
                WRITE_TILEMAX=not is_stoch,
                HAS_X2=has_x2,
                D=H,
                BLOCK_K=block_k_dot,
                BLOCK_D=256,
                num_warps=4,
            )

            if is_stoch:
                _glm53_cand_topk_topp_sample_kernel[(c,)](
                    scores_c,
                    cids_s,
                    temps,
                    top_ks,
                    top_ps,
                    eff_min_ps,
                    is_greedy_mask,
                    u_rand,
                    ws.cand_probs_out.view(-1)[: c * B * K_cand],
                    ws.cur_tok[:c],
                    ws.out_toks[:c],
                    s,
                    B_MAX=B,
                    K_CAND=K_cand,
                    PAD_KCAND=pad_kcand,
                    num_warps=4 if pad_kcand <= 1024 else 8,
                )
            else:
                _reduce_tile_argmax_kernel[(c,)](
                    tmax_v_c,
                    tmax_t_c,
                    ws.cur_tok[:c],
                    ws.out_toks[:c],
                    s,
                    B_MAX=B,
                    N_TILES=n_tiles_cand,
                    PAD_TILES=pad_tiles_cand,
                    num_warps=2,
                )

        return ws.out_toks[:c]


EntryClass = [Glm53DSpine2DraftModel]
