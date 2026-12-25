"""Qwen4-DSpine2 (`Static-Gated CLSM + Pre-MLP Top-16 Spine + Single-E Tail`) Draft Model for SGLang.

Self-contained draft model (`EntryClass = [Qwen4DSpine2DraftModel]`) implementing the
3-pillar `Qwen4-DSpine2` architecture with CUDA-Graph kernel fusion:
  - `TP = 1, 2, 4, 8, 16` head-sharded QSA & GDN with single fused `[N_rows, 2*H]` `all_reduce`,
  - `SM80/SM86` BF16 fallback (zero `float8_e4m3fn` tensor allocation when `use_fp8=False`),
  - `SM89`, `SM90`, and `SM100/SM120` W8A8 FP8 execution with producer-fused quantization,
  - `NHD` & `HND` Target KV pools across `BF16`, scaled `FP8`, `FP4-E4M3`, `NVFP4`, and `FP4-MX`,
  - Pre-folded Static CLSM Gate + Pre-MLP 2-Hop L2-Resident `Core-8192` Top-16 Sharp Soft-Token Spine
    + Pre-Normalized Single-Vocab `E` Causal-Prefix Tail + Direct FP8 `lm_head` rescore.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton
from sglang.srt.batch_invariant_ops import (
    is_batch_invariant_mode_enabled,
    matmul_persistent,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput

from sglang_dspine.qwen4 import parallel_tail as pt
from sglang_dspine.qwen4.config import Qwen4DSpine2Config
from sglang_dspine.qwen4.kernels import (
    FP8LinearWeight,
    _aux5_rmsnorm_kernel,
    _dflash_conv2_finish_add_rmsnorm_kernel,
    _dflash_conv2_prep_quant_fp8_kernel,
    _entry_dual_eh_norm_fp8_kernel,
    _gdn_conv4_silu_l2norm_prep_kernel,
    _gdn_state_wy7_gated_norm_kernel,
    _qsa_combine_blk7_sink_gate_kernel,
    _qsa_qkv_exact_prep_kernel,
    _qsa_splitk_indirect_flash_kernel,
    _qsp_spine7_minimal_fp8_kernel,
    _rmsnorm_bf16_and_fp8_kernel,
    _slot_init_assemble_with_ctx0_kernel,
    _swiglu_bf16_or_fp8_kernel,
    choose_qsa_split_k,
    linear_fp8_or_bf16,
    max_qsa_split_rows,
)
from sglang_dspine.qwen4.tail_and_commit import (
    _add_and_rmsnorm_fp8_kernel,
    _cand_topk_topp_sample_kernel,
    _gather_dot_2d_fp8_or_bf16_kernel,
    _pfx7_kv_store_attn_fp8_kernel,
    _qsp_core8k_tile_top16_kernel,
    _qsp_rms_writeback_ctx_rmsnorm_kernel,
    _qsp_top16_gather_emb_and_norm_fp8_kernel,
    _reduce_tile_argmax_kernel,
    _tail_single_e_prep_fp8_kernel,
)


def _residual_addmm(
    residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Add a row-specific residual without using it as a 1-D linear bias."""
    if not is_batch_invariant_mode_enabled():
        return torch.addmm(residual, x, weight)
    # SGLang's batch-invariant addmm only supports a vector bias. Keep the
    # accumulator in FP32 through the residual add, then round once.
    product = matmul_persistent(x, weight, out_dtype=torch.float32)
    return product.add_(residual).to(residual.dtype)


@dataclass
class QSAKVPoolDesc:
    """Static CUDA-Graph-safe descriptor for one Target QSA layer's KV cache pool."""

    k_buf: torch.Tensor
    v_buf: torch.Tensor
    k_scale_buf: Optional[torch.Tensor] = None
    v_scale_buf: Optional[torch.Tensor] = None
    stride_ks: int = 0
    stride_kh: int = 0
    stride_kp: int = 0
    stride_vs: int = 0
    stride_vh: int = 0
    stride_vp: int = 0
    stride_kss: int = 0
    stride_ksh: int = 0
    stride_ksp: int = 0
    stride_vss: int = 0
    stride_vsh: int = 0
    stride_vsp: int = 0
    k_global_scale: float = 1.0
    v_global_scale: float = 1.0
    is_hnd: bool = False
    is_hnd_scale: bool = False
    page_size: int = 1
    kv_quant_mode: int = 0  # 0: BF16/FP8, 1: FP4-E4M3/NVFP4, 2: FP4-MX-Block16

    @classmethod
    def from_plain_tensors(
        cls,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        *,
        k_global_scale: float = 1.0,
        v_global_scale: float = 1.0,
        page_size: int = 1,
    ) -> QSAKVPoolDesc:
        is_hnd = k_buf.ndim == 4
        if is_hnd:
            ps = int(k_buf.shape[2])
            return cls(
                k_buf=k_buf,
                v_buf=v_buf,
                stride_ks=k_buf.stride(0),
                stride_kh=k_buf.stride(1),
                stride_kp=k_buf.stride(2),
                stride_vs=v_buf.stride(0),
                stride_vh=v_buf.stride(1),
                stride_vp=v_buf.stride(2),
                k_global_scale=float(k_global_scale),
                v_global_scale=float(v_global_scale),
                is_hnd=True,
                page_size=ps,
                kv_quant_mode=0,
            )
        return cls(
            k_buf=k_buf,
            v_buf=v_buf,
            stride_ks=k_buf.stride(0),
            stride_kh=k_buf.stride(1),
            stride_kp=0,
            stride_vs=v_buf.stride(0),
            stride_vh=v_buf.stride(1),
            stride_vp=0,
            k_global_scale=float(k_global_scale),
            v_global_scale=float(v_global_scale),
            is_hnd=False,
            page_size=max(1, int(page_size)),
            kv_quant_mode=0,
        )


class DSpine2GraphWorkspace:
    """Static pre-allocated scratch buffers for zero-allocation CUDA-Graph draft execution."""

    def __init__(
        self,
        max_bs: int,
        cfg: Qwen4DSpine2Config,
        device: torch.device,
        *,
        use_fp8: bool = True,
        num_sms: int = 78,
        local_q_heads: int = 16,
        local_kv_heads: int = 2,
        local_v_heads: int = 32,
        tp_size: int = 1,
    ):
        B = cfg.num_proposals  # 7
        H = cfg.hidden_size  # 2048
        D_FF = cfg.dense_intermediate_size
        K_sel = cfg.k_sel
        K_cand_cap = max(2048, int(cfg.pass1_topk_cand))
        max_rows = max_bs * B
        max_snd = max_bs * (B - 1)
        g_per_kv = local_q_heads // local_kv_heads
        m_grp = B * g_per_kv

        n_tiles_core = triton.cdiv(int(cfg.qsp_core_k), 512)
        top_m = max(1, int(cfg.qsp_top_m))
        qsp_cand_cap = n_tiles_core * top_m

        self.max_bs = max_bs
        self.use_fp8 = use_fp8
        self.k_cand = int(cfg.pass1_topk_cand)
        self.n_tiles_core = n_tiles_core
        self.top_m = top_m
        self.qsp_cand_cap = qsp_cand_cap
        self.qsp_pad_cand = triton.next_power_of_2(max(16, qsp_cand_cap))
        self.dummy_u8 = torch.zeros((16,), device=device, dtype=torch.uint8)
        self.dummy_bf16 = torch.zeros((16,), device=device, dtype=torch.bfloat16)
        self.dummy_f32 = torch.zeros((16,), device=device, dtype=torch.float32)

        max_grp = max(1, max(D_FF, 6 * H) // 128)
        n_grp_h = max(1, H // 128)
        n_grp_2h = max(1, (2 * H) // 128)
        n_grp_tail_ff = max(1, cfg.tail_intermediate_size // 128)

        # Entry scratch
        self.aux_norm_cat = torch.empty(
            (max_bs, 5 * H), device=device, dtype=torch.bfloat16
        )
        self.mtp_cat = torch.empty((max_bs, 2 * H), device=device, dtype=torch.bfloat16)
        self.si_cat = torch.empty((max_bs, 2 * H), device=device, dtype=torch.bfloat16)
        self.mtp_sc = torch.empty(
            (max_bs * n_grp_2h,), device=device, dtype=torch.float32
        )
        self.si_sc = torch.empty(
            (max_bs * n_grp_2h,), device=device, dtype=torch.float32
        )
        self.anc_rms = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.ctx5_norm = (
            torch.empty(
                (cfg.num_hidden_layers * max_bs, H), device=device, dtype=torch.bfloat16
            )
            if cfg.use_per_layer_ctx_inject
            else self.dummy_bf16
        )
        self.h_buf = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.hn_buf = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.hn_conv = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)

        # Shared FP8 activation + scale scratch (never allocate float8_e4m3fn on SM80/SM86!)
        if use_fp8:
            self.mtp_cat_fp8 = torch.empty(
                (max_bs, 2 * H), device=device, dtype=torch.float8_e4m3fn
            )
            self.si_cat_fp8 = torch.empty(
                (max_bs, 2 * H), device=device, dtype=torch.float8_e4m3fn
            )
            self.xq_fp8 = torch.empty(
                (max_rows, max(D_FF, H)), device=device, dtype=torch.float8_e4m3fn
            )
            self.qsp_snd_fp8 = torch.empty(
                (max_snd, H), device=device, dtype=torch.float8_e4m3fn
            )
            self.qsp_u_fp8 = torch.empty(
                (max_rows, cfg.qsp_spine_dim),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            self.scratch_fp8 = torch.empty(
                (max_rows, 6 * H), device=device, dtype=torch.float8_e4m3fn
            )
            self.tail_cat_fp8 = torch.empty(
                (max_bs, 2 * H), device=device, dtype=torch.float8_e4m3fn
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
            self.mtp_cat_fp8 = self.dummy_bf16
            self.si_cat_fp8 = self.dummy_bf16
            self.xq_fp8 = self.dummy_bf16
            self.qsp_snd_fp8 = self.dummy_bf16
            self.qsp_u_fp8 = self.dummy_bf16
            self.scratch_fp8 = None
            self.tail_cat_fp8 = self.dummy_bf16
            self.tail_swiglu_fp8 = self.dummy_bf16
            self.tail_mn_fp8 = self.dummy_bf16
            self.tail_ao_fp8 = self.dummy_bf16

        self.xq_sc = torch.empty(
            (max_rows * max_grp,), device=device, dtype=torch.float32
        )
        self.qsp_snd_sc = torch.empty(
            (max_snd * n_grp_h,), device=device, dtype=torch.float32
        )
        self.qsp_u_sc = torch.empty(
            (max_rows * max(1, cfg.qsp_spine_dim // 128),),
            device=device,
            dtype=torch.float32,
        )
        self.scratch_sc = torch.empty(
            (max_rows * max_grp,), device=device, dtype=torch.float32
        )

        # QSA scratch
        split_rows = max_qsa_split_rows(max_bs, num_sms, local_kv_heads)
        self.q_grp = torch.empty(
            (max_bs, local_kv_heads, m_grp, 256), device=device, dtype=torch.bfloat16
        )
        self.k_blk = torch.empty(
            (max_bs, local_kv_heads, B, 256), device=device, dtype=torch.bfloat16
        )
        self.v_blk = torch.empty(
            (max_bs, local_kv_heads, B, 256), device=device, dtype=torch.bfloat16
        )
        self.o_part = torch.empty(
            (split_rows, m_grp, 256), device=device, dtype=torch.float32
        )
        self.lse_part = torch.empty(
            (split_rows, m_grp), device=device, dtype=torch.float32
        )
        self.ao_heads = torch.empty(
            (max_bs, B, local_q_heads * 256), device=device, dtype=torch.bfloat16
        )
        self.mlp_act_bf = (
            torch.empty((max_rows, D_FF), device=device, dtype=torch.bfloat16)
            if not use_fp8
            else self.dummy_bf16
        )

        # GDN scratch
        self.gdn_q = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_k = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_v = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_g = torch.empty(
            (max_bs, local_v_heads, B), device=device, dtype=torch.float32
        )
        self.gdn_beta = torch.empty(
            (max_bs, local_v_heads, B), device=device, dtype=torch.float32
        )
        self.gdn_ogated = torch.empty(
            (max_rows, local_v_heads * 128), device=device, dtype=torch.bfloat16
        )

        # TP all-reduce scratch (`[N_rows, 2 * H]` fp32 — no `s_down` stats slice!)
        self.tp_comm_f32 = (
            torch.empty((max_rows, 2 * H), device=device, dtype=torch.float32)
            if tp_size > 1
            else None
        )

        # Pre-MLP Top-16 Minimal Spine scratch
        self.qsp_hq_n = torch.empty((max_snd, H), device=device, dtype=torch.bfloat16)
        self.qsp_vact = torch.empty(
            (max_snd, cfg.qsp_translator_rank), device=device, dtype=torch.bfloat16
        )
        self.qsp_top_vals = torch.empty(
            (max_snd, qsp_cand_cap), device=device, dtype=torch.float32
        )
        self.qsp_top_ids = torch.empty(
            (max_snd, qsp_cand_cap), device=device, dtype=torch.int32
        )
        self.qsp_en7 = (
            torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
            if not use_fp8
            else self.dummy_bf16
        )
        self.qsp_hn7 = (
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

        # Pass-1 Fast Top-K & Pre-Normalized Single-Vocab `E` Tail Corrector scratch
        self.stage1_vals = torch.empty(
            (max_rows, 2928), device=device, dtype=torch.float32
        )
        self.stage1_ids = torch.empty(
            (max_rows, 2928), device=device, dtype=torch.int32
        )
        self.tail_hn_pre = torch.empty(
            (max_bs, B, H), device=device, dtype=torch.bfloat16
        )
        self.tail_hn_amax = torch.empty((max_bs, B), device=device, dtype=torch.float32)
        self.tail_cat_bf16 = (
            torch.empty((max_bs, 2 * H), device=device, dtype=torch.bfloat16)
            if not use_fp8
            else self.dummy_bf16
        )
        self.tail_cat_sc = torch.empty(
            (max_bs * n_grp_2h,), device=device, dtype=torch.float32
        )
        self.tail_swiglu_bf16 = (
            torch.empty(
                (max_bs, cfg.tail_intermediate_size),
                device=device,
                dtype=torch.bfloat16,
            )
            if not use_fp8
            else self.dummy_bf16
        )
        self.tail_swiglu_sc = torch.empty(
            (max_bs * n_grp_tail_ff,), device=device, dtype=torch.float32
        )
        if cfg.tail_use_self_attn:
            self.tail_m = torch.empty((max_bs, H), device=device, dtype=torch.bfloat16)
            self.tail_mn_bf16 = (
                torch.empty((max_bs, H), device=device, dtype=torch.bfloat16)
                if not use_fp8
                else self.dummy_bf16
            )
            self.tail_mn_sc = torch.empty(
                (max_bs * n_grp_h,), device=device, dtype=torch.float32
            )
            self.tail_ao_bf16 = (
                torch.empty((max_bs, H), device=device, dtype=torch.bfloat16)
                if not use_fp8
                else self.dummy_bf16
            )
            self.tail_ao_sc = torch.empty(
                (max_bs * n_grp_h,), device=device, dtype=torch.float32
            )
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

        n_tiles = (K_cand_cap + 15) // 16
        self.cand_scores = torch.empty(
            (max_bs, K_cand_cap), device=device, dtype=torch.float32
        )
        self.tmax_val = torch.empty(
            (max_bs, n_tiles), device=device, dtype=torch.float32
        )
        self.tmax_tok = torch.empty((max_bs, n_tiles), device=device, dtype=torch.int64)
        self.cur_tok = torch.empty((max_bs,), device=device, dtype=torch.int64)
        self.out_toks = torch.empty((max_bs, B), device=device, dtype=torch.int64)
        self.cand_ids_out = torch.empty(
            (max_bs, B, K_cand_cap), device=device, dtype=torch.int32
        )
        self.cand_probs_out = torch.empty(
            (max_bs, B, K_cand_cap), device=device, dtype=torch.float32
        )
        self.ones_cnt = torch.full((max_bs,), K_sel, device=device, dtype=torch.int32)
        self.zeros_min_p = torch.zeros((max_bs,), device=device, dtype=torch.float32)


class Qwen4DSpine2DraftModel(nn.Module):
    """SGLang Draft Model for `Qwen4-35B-A3B-DSpine2`."""

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.hf_config = config
        self.cfg = Qwen4DSpine2Config.from_hf_config(config)
        self.block_size = self.cfg.block_size
        self.num_proposals = self.cfg.num_proposals
        self._raw_state: Dict[str, torch.Tensor] = {}
        self._packed: bool = False
        self._ws: Optional[DSpine2GraphWorkspace] = None
        self._tp_rank: int = 0
        self._tp_size: int = 1
        self._tp_group: Any = None
        self._all_reduce_fn: Any = None

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        loaded = set()
        for name, tensor in weights:
            clean = name[len("model.") :] if name.startswith("model.") else name
            if self._packed:
                raise RuntimeError(
                    "Reloading a packed DSpine2 worker requires a restart"
                )
            if clean in self._raw_state:
                raise ValueError(f"Duplicate draft parameter {clean!r}")
            self._raw_state[clean] = tensor.detach()
            loaded.add(name)
        return loaded

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        device: torch.device | str = "cuda:0",
        revision: str | None = None,
    ) -> Qwen4DSpine2DraftModel:
        import json
        from types import SimpleNamespace

        from sglang_dspine.qwen4.config import (
            load_dspine2_weights,
            resolve_dspine2_snapshot,
        )

        mdir = resolve_dspine2_snapshot(str(model_dir), revision)
        cfg_dict = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        hf_cfg = SimpleNamespace(**cfg_dict)
        model = cls(hf_cfg)
        sd = load_dspine2_weights(mdir, device)
        model.cfg.validate_weights(sd)
        model.load_weights(sd.items())
        return model.to(device)

    def _tp_all_reduce_inplace(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._tp_size <= 1:
            return tensor
        if self._all_reduce_fn is not None:
            return self._all_reduce_fn(tensor)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self._tp_group)
        return tensor

    @torch.no_grad()
    def bind_target_vocab_and_pack(
        self,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        device: Optional[torch.device] = None,
        use_fp8: Optional[bool] = None,
        max_bs: int = 32,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group: Any = None,
        all_reduce_fn: Any = None,
    ) -> None:
        """Pack projections, shard QSA/GDN across TP, pre-fold static scales/norms, and quantize to FP8."""
        if (
            self._packed
            and self._ws is not None
            and self._ws.max_bs >= max_bs
            and self._tp_size == tp_size
            and self._tp_rank == tp_rank
        ):
            return
        if self._packed:
            raise RuntimeError("Rebinding packed draft weights requires a fresh worker")
        dev = device or embed_weight.device
        cfg = self.cfg
        cfg.validate_weights(self._raw_state)
        for name, tensor in (("embedding", embed_weight), ("lm_head", lm_head_weight)):
            if (
                tensor.ndim != 2
                or tensor.shape[0] < cfg.vocab_size
                or tensor.shape[1] != cfg.hidden_size
            ):
                raise ValueError(
                    f"Target {name} has incompatible shape {tuple(tensor.shape)}"
                )
        if cfg.qsa_num_heads % tp_size != 0 or 32 % tp_size != 0 or 16 % tp_size != 0:
            raise ValueError(
                f"Qwen4-DSpine2 requires tp_size dividing 16 QSA heads and 16/32 GDN heads, got tp_size={tp_size}."
            )

        self._tp_rank = int(tp_rank)
        self._tp_size = int(tp_size)
        self._tp_group = tp_group
        self._all_reduce_fn = all_reduce_fn

        self._local_q_heads = cfg.qsa_num_heads // tp_size
        self._local_kv_heads = max(1, cfg.qsa_num_kv_heads // tp_size)
        self._g_per_kv = self._local_q_heads // self._local_kv_heads
        self._m_grp = cfg.num_proposals * self._g_per_kv
        self._m_pad = max(16, triton.next_power_of_2(self._m_grp))
        self._local_v_heads = 32 // tp_size
        self._local_k_heads = 16 // tp_size

        q_h0 = tp_rank * self._local_q_heads
        q_h1 = q_h0 + self._local_q_heads
        if cfg.qsa_num_kv_heads >= tp_size:
            kv_h0 = tp_rank * self._local_kv_heads
        else:
            kv_rep = tp_size // cfg.qsa_num_kv_heads
            kv_h0 = tp_rank // kv_rep
        kv_h1 = kv_h0 + self._local_kv_heads
        hv0 = tp_rank * self._local_v_heads
        hv1 = hv0 + self._local_v_heads
        hk0 = tp_rank * self._local_k_heads
        hk1 = hk0 + self._local_k_heads

        do_fp8 = cfg.use_fp8_weights if use_fp8 is None else bool(use_fp8)
        sd = {k: v.to(dev) for k, v in self._raw_state.items()}

        self.device = dev
        if dev.type == "cuda":
            props = torch.cuda.get_device_properties(dev)
            self._num_sms = int(props.multi_processor_count)
            self._qsa_num_stages = (
                2 if int(props.shared_memory_per_multiprocessor) >= 163840 else 1
            )
        else:
            self._num_sms = 78
            self._qsa_num_stages = 1

        self.embed_w = (
            embed_weight[: cfg.vocab_size]
            .detach()
            .to(device=dev, dtype=torch.bfloat16)
            .contiguous()
        )
        head_bf16_tmp = (
            lm_head_weight[: cfg.vocab_size]
            .detach()
            .to(device=dev, dtype=torch.bfloat16)
            .contiguous()
        )

        self.core_ids = sd["bridge.core_ids"].long().contiguous()
        lm_core_bf = head_bf16_tmp.index_select(0, self.core_ids).contiguous()

        # Single 485 MB rowwise FP8 tensor serves Pass-1 GEMM (`129 us`) AND Tail rescore!
        self.lm_head_pack = FP8LinearWeight.from_bf16(
            head_bf16_tmp, use_fp8=do_fp8, allow_block128=False
        )
        self.use_fp8 = bool(self.lm_head_pack.use_fp8)
        do_fp8 = self.use_fp8
        self.lm_head_bf16: Optional[torch.Tensor] = (
            None if self.use_fp8 else head_bf16_tmp
        )
        del head_bf16_tmp

        self.lm_core_pack = FP8LinearWeight.from_bf16(lm_core_bf, use_fp8=do_fp8)
        del lm_core_bf
        self.emb_core_bf = self.embed_w.index_select(0, self.core_ids).contiguous()

        # 1. Pre-folded Entry & 5-Layer Target Context Conditioning
        self.aux_norm_w5 = torch.stack(
            [sd[f"aux_fusion.norms.{i}.weight"] for i in range(5)], dim=0
        ).contiguous()
        self.aux_down = FP8LinearWeight.from_bf16(
            sd["aux_fusion.down.weight"], use_fp8=do_fp8
        )
        self.aux_up_w_t = sd["aux_fusion.up.weight"].to(torch.bfloat16).t().contiguous()

        self.mtp_ew = sd["mtp_slot0.enorm.weight"].to(torch.bfloat16).contiguous()
        self.mtp_hw = sd["mtp_slot0.hnorm.weight"].to(torch.bfloat16).contiguous()
        mtp_eh_gated = (
            sd["mtp_slot0.eh_proj.weight"].float()
            * sd["mtp_slot0.gate"].float()[:, None]
        )
        self.mtp_eh = FP8LinearWeight.from_bf16(
            mtp_eh_gated.to(torch.bfloat16), use_fp8=do_fp8
        )

        self.si_ew = sd["slot_init.enorm.weight"].to(torch.bfloat16).contiguous()
        self.si_hw = sd["slot_init.hnorm.weight"].to(torch.bfloat16).contiguous()
        self.si_down = FP8LinearWeight.from_bf16(
            sd["slot_init.down.weight"], use_fp8=do_fp8
        )
        self.si_up = sd["slot_init.up"].to(torch.bfloat16).contiguous()
        self.si_embed = sd["slot_init.slot_embed"].to(torch.bfloat16).contiguous()

        if cfg.use_per_layer_ctx_inject:
            self.ctx_proj: Optional[FP8LinearWeight] = FP8LinearWeight.from_bf16(
                sd["context_proj.weight"], use_fp8=do_fp8
            )
            self.ctx_norm_w: Optional[torch.Tensor] = (
                sd["context_norm.weight"].to(torch.bfloat16).contiguous()
            )
            probs_5x6 = (
                F.softmax(sd["layer_fusion_weights"].float(), dim=-1)
                .to(torch.bfloat16)
                .contiguous()
            )
            self.probs_5x6_t: Optional[torch.Tensor] = probs_5x6.t().contiguous()
            w_ci_list = []
            for li in range(cfg.num_hidden_layers):
                w_ci = (
                    sd[f"layers.{li}.ctx_inject_proj.weight"].float()
                    * sd[f"layers.{li}.ctx_inject_gate"].float()[:, None]
                )
                w_ci_list.append(w_ci.to(torch.bfloat16).t().contiguous())
            self.w_ctx_inject_5_t: Optional[torch.Tensor] = torch.stack(
                w_ci_list, dim=0
            ).contiguous()
        else:
            self.ctx_proj = None
            self.ctx_norm_w = None
            self.probs_5x6_t = None
            self.w_ctx_inject_5_t = None

        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (
                torch.arange(0, cfg.qsa_rotary_dim, 2, device=dev, dtype=torch.float32)
                / float(cfg.qsa_rotary_dim)
            )
        )
        self.rope_inv_freq = inv_freq.contiguous()

        # 2. Pack 5 Decoder Layers (`QSA` + Pre-Folded Static-Gated `CLSM GDN` + `DenseSwiGLU`)
        self.layers_pack: List[dict] = []
        gdn_bnd_cat_map: Dict[int, List[torch.Tensor]] = {}
        gdn_bnd_col_cursor: Dict[int, int] = {}

        for li in range(cfg.num_hidden_layers):
            p = f"layers.{li}"
            wq_full = sd[f"{p}.qsa_reader.q_proj.weight"]
            wk_full = sd[f"{p}.qsa_reader.k_proj.weight"]
            wv_full = sd[f"{p}.qsa_reader.v_proj.weight"]

            wq = wq_full[q_h0 * 512 : q_h1 * 512, :].contiguous()
            wk = wk_full[kv_h0 * 256 : kv_h1 * 256, :].contiguous()
            wv = wv_full[kv_h0 * 256 : kv_h1 * 256, :].contiguous()
            w_qkv = torch.cat((wq, wk, wv), dim=0).contiguous()
            o_proj_tp = sd[f"{p}.qsa_reader.o_proj.weight"][
                :, q_h0 * 256 : q_h1 * 256
            ].contiguous()
            w_gu = torch.cat(
                (sd[f"{p}.mlp.gate_proj.weight"], sd[f"{p}.mlp.up_proj.weight"]), dim=0
            ).contiguous()

            q_norm_1p = (1.0 + sd[f"{p}.qsa_reader.q_norm.weight"].float()).contiguous()
            k_norm_1p = (1.0 + sd[f"{p}.qsa_reader.k_norm.weight"].float()).contiguous()
            q_scale_1p = (
                (1.0 + sd[f"{p}.qsa_reader.q_scale"].float())
                .view(cfg.qsa_num_heads, 256)[q_h0:q_h1]
                .contiguous()
            )
            qsa_sink_tp = (
                sd[f"{p}.qsa_reader.sink_logits"].float()[q_h0:q_h1].contiguous()
            )

            g_mode = cfg.gdn_modes[li] if cfg.enable_clsm_gdn else "none"
            g_lid = cfg.gdn_layer_map[li] if cfg.enable_clsm_gdn else None
            gdn_d = None
            if (
                cfg.enable_clsm_gdn
                and g_lid is not None
                and g_mode in ("readonly", "inblock_wy")
            ):
                gp = f"{p}.gdn_reader"
                cp = f"{p}.clsm_gate"
                gl_int = int(g_lid)
                gq_tp = sd[f"{gp}.q_proj.weight"][hk0 * 128 : hk1 * 128, :].contiguous()
                gz_tp = sd[f"{gp}.in_proj_z.weight"][
                    hv0 * 128 : hv1 * 128, :
                ].contiguous()
                base_sc = sd[f"{cp}.base_scale"].float()
                gout_tp = sd[f"{gp}.out_proj.weight"][:, hv0 * 128 : hv1 * 128]
                # Pre-fold Static CLSM Gate `base_scale [2048]` directly into `out_proj` rows!
                gout_tp_scaled = (
                    (gout_tp.float() * base_sc[:, None]).to(torch.bfloat16).contiguous()
                )
                conv_q_tp = (
                    sd[f"{gp}.conv_q_weight"][hk0 * 128 : hk1 * 128, :]
                    .to(torch.bfloat16)
                    .contiguous()
                )

                bnd_off = gdn_bnd_col_cursor.get(gl_int, 0)
                if g_mode == "readonly":
                    w_qz = torch.cat((gq_tp, gz_tp), dim=0).contiguous()
                    gdn_bnd_cat_map.setdefault(gl_int, []).append(gq_tp)
                    gdn_bnd_col_cursor[gl_int] = bnd_off + gq_tp.shape[0]
                    gdn_d = {
                        "mode": "readonly",
                        "target_lid": gl_int,
                        "bnd_col_off": bnd_off,
                        "w_qz": FP8LinearWeight.from_bf16(w_qz, use_fp8=do_fp8),
                        "conv_w": conv_q_tp,
                        "norm_w": sd[f"{gp}.norm.weight"]
                        .to(torch.bfloat16)
                        .contiguous(),
                        "out_proj": FP8LinearWeight.from_bf16(
                            gout_tp_scaled, use_fp8=do_fp8
                        ),
                        "dummy_f32": torch.zeros(
                            (self._local_v_heads,), device=dev, dtype=torch.float32
                        ),
                    }
                else:
                    kv_full = sd[f"{gp}.kv_proj.weight"]
                    gk_tp = kv_full[hk0 * 128 : hk1 * 128, :]
                    gv_tp = kv_full[2048 + hv0 * 128 : 2048 + hv1 * 128, :]
                    gkv_tp = torch.cat((gk_tp, gv_tp), dim=0).contiguous()
                    ga_tp = sd[f"{gp}.in_proj_a.weight"][hv0:hv1, :].contiguous()
                    gb_tp = sd[f"{gp}.in_proj_b.weight"][hv0:hv1, :].contiguous()
                    # Pad `ab` rows to a multiple of 128 so `[128, 128]` blockwise FP8 remains active at TP=1..16!
                    ab_rows = 2 * self._local_v_heads
                    ab_pad = ((ab_rows + 127) // 128) * 128 - ab_rows
                    if ab_pad > 0:
                        pad_z = torch.zeros(
                            (ab_pad, cfg.hidden_size),
                            device=dev,
                            dtype=gq_tp.dtype,
                        )
                        w_qkvzab = torch.cat(
                            (gq_tp, gkv_tp, gz_tp, ga_tp, gb_tp, pad_z), dim=0
                        ).contiguous()
                    else:
                        w_qkvzab = torch.cat(
                            (gq_tp, gkv_tp, gz_tp, ga_tp, gb_tp), dim=0
                        ).contiguous()
                    w_qkv_bnd = torch.cat((gq_tp, gkv_tp), dim=0).contiguous()
                    gdn_bnd_cat_map.setdefault(gl_int, []).append(w_qkv_bnd)
                    gdn_bnd_col_cursor[gl_int] = bnd_off + w_qkv_bnd.shape[0]

                    ckv_full = sd[f"{gp}.conv_kv_weight"]
                    conv_qkv = torch.cat(
                        (
                            sd[f"{gp}.conv_q_weight"][hk0 * 128 : hk1 * 128, :],
                            ckv_full[hk0 * 128 : hk1 * 128, :],
                            ckv_full[2048 + hv0 * 128 : 2048 + hv1 * 128, :],
                        ),
                        dim=0,
                    )
                    gdn_d = {
                        "mode": "inblock_wy",
                        "target_lid": gl_int,
                        "bnd_col_off": bnd_off,
                        "qkvzab_cols": w_qkvzab.shape[0],
                        "w_qkvzab": FP8LinearWeight.from_bf16(w_qkvzab, use_fp8=do_fp8),
                        "conv_w": conv_qkv.to(torch.bfloat16).contiguous(),
                        "dt_bias": sd[f"{gp}.dt_bias"].float()[hv0:hv1].contiguous(),
                        "A_log": sd[f"{gp}.A_log"].float()[hv0:hv1].contiguous(),
                        "norm_w": sd[f"{gp}.norm.weight"]
                        .to(torch.bfloat16)
                        .contiguous(),
                        "out_proj": FP8LinearWeight.from_bf16(
                            gout_tp_scaled, use_fp8=do_fp8
                        ),
                    }

            oadapt_down = (
                sd[f"{p}.qsa_reader.o_adapt_down.weight"]
                .to(torch.bfloat16)
                .contiguous()
                if cfg.qsa_use_qo_adapter
                else None
            )
            oadapt_up_t = (
                sd[f"{p}.qsa_reader.o_adapt_up.weight"]
                .to(torch.bfloat16)
                .t()
                .contiguous()
                if cfg.qsa_use_qo_adapter
                else None
            )

            self.layers_pack.append(
                {
                    "qsa_lid": int(cfg.qsa_target_layers[li]),
                    "in_norm_w": sd[f"{p}.input_layernorm.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "post_norm_w": sd[f"{p}.post_attention_layernorm.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "attn_conv_base": sd[f"{p}.attn_conv.base_kernel"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "attn_conv_proj": sd[f"{p}.attn_conv.kernel_projection.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "mlp_conv_base": sd[f"{p}.mlp_conv.base_kernel"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "mlp_conv_proj": sd[f"{p}.mlp_conv.kernel_projection.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "qsa_w_qkv": FP8LinearWeight.from_bf16(w_qkv, use_fp8=do_fp8),
                    "qsa_o_proj": FP8LinearWeight.from_bf16(o_proj_tp, use_fp8=do_fp8),
                    "qsa_q_norm_1p": q_norm_1p,
                    "qsa_k_norm_1p": k_norm_1p,
                    "qsa_q_scale_1p": q_scale_1p,
                    "qsa_sink": qsa_sink_tp,
                    "qsa_oadapt_down": oadapt_down,
                    "qsa_oadapt_up_t": oadapt_up_t,
                    "gdn": gdn_d,
                    "mlp_w_gu": FP8LinearWeight.from_bf16(w_gu, use_fp8=do_fp8),
                    "mlp_down": FP8LinearWeight.from_bf16(
                        sd[f"{p}.mlp.down_proj.weight"], use_fp8=do_fp8
                    ),
                }
            )

        self.gdn_bnd_packs: Dict[int, FP8LinearWeight] = {
            gl_k: FP8LinearWeight.from_bf16(
                torch.cat(ws_list, dim=0).contiguous(), use_fp8=do_fp8
            )
            for gl_k, ws_list in gdn_bnd_cat_map.items()
        }
        self.final_norm_w = sd["norm.weight"].to(torch.bfloat16).contiguous()

        # 3. Pack Pre-MLP 2-Hop Minimal Top-16 Sharp Soft-Token Spine
        B = cfg.num_proposals
        nh_q = cfg.qsp_num_heads
        slopes_q = torch.tensor(
            [-0.25 * (2.0 ** (i / max(1, nh_q - 1))) for i in range(nh_q)],
            device=dev,
            dtype=torch.float32,
        )
        dist_q = (
            (
                torch.arange(B, device=dev).unsqueeze(1)
                - torch.arange(B, device=dev).unsqueeze(0)
            )
            .clamp_min(0)
            .float()
        )
        self.qsp_alibi = (slopes_q.view(nh_q, 1, 1) * dist_q.unsqueeze(0)).contiguous()

        self.hop_layers: Tuple[int, ...] = (
            tuple(int(x) for x in cfg.qsp_hop_layers) if cfg.enable_qsp_bridge else ()
        )
        self.layer_to_hop: Dict[int, int] = {
            lid: hi for hi, lid in enumerate(self.hop_layers)
        }
        self.qsp_hops: List[dict] = []
        if cfg.enable_qsp_bridge and len(self.hop_layers) > 0:
            w_q_spine = FP8LinearWeight.from_bf16(
                sd["bridge.pfx_q.weight"].contiguous(), use_fp8=do_fp8
            )
            w_kv_spine = FP8LinearWeight.from_bf16(
                torch.cat(
                    (sd["bridge.pfx_k.weight"], sd["bridge.pfx_v.weight"]), dim=0
                ).contiguous(),
                use_fp8=do_fp8,
            )
            for hop in range(len(self.hop_layers)):
                w_rgd = torch.cat(
                    (
                        sd[f"bridge.read_gate.{hop}.weight"],
                        sd[f"bridge.read_down.{hop}.weight"],
                    ),
                    dim=0,
                ).contiguous()
                beta_v = float(
                    (
                        0.5
                        + 11.5 * torch.sigmoid(sd["bridge.raw_inv_temp"][hop].float())
                    ).item()
                )
                w_sc_v = float(sd["bridge.write_scales"][hop].float().item())
                res_sc_v = float(sd["bridge.read_res_scales"][hop].float().item())
                read_up_scaled_t = (
                    (sd[f"bridge.read_up.{hop}.weight"].float() * res_sc_v)
                    .to(torch.bfloat16)
                    .t()
                    .contiguous()
                )
                self.qsp_hops.append(
                    {
                        "read_norm_w": sd[f"bridge.read_norms.{hop}.weight"]
                        .to(torch.bfloat16)
                        .contiguous(),
                        "w_read_gd": FP8LinearWeight.from_bf16(w_rgd, use_fp8=do_fp8),
                        "read_up_w_t": read_up_scaled_t,
                        "beta": beta_v,
                        "emb_norm_w": sd[f"bridge.emb_norms.{hop}.weight"]
                        .to(torch.bfloat16)
                        .contiguous(),
                        "state_norm_w": sd[f"bridge.state_norms.{hop}.weight"]
                        .to(torch.bfloat16)
                        .contiguous(),
                        "w_q_spine": w_q_spine,
                        "w_kv_spine": w_kv_spine,
                        "write_proj": FP8LinearWeight.from_bf16(
                            sd[f"bridge.write_projs.{hop}.weight"], use_fp8=do_fp8
                        ),
                        "write_scale": w_sc_v,
                    }
                )

        # 4. Pack Single-Vocab `E` L2-Resident `CausalTailCorrector`
        self.tail_hn_w = (
            sd["tail_corrector.h_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_en_w = (
            sd["tail_corrector.embed_norm.weight"].to(torch.bfloat16).contiguous()
        )
        t_gu = torch.cat(
            (
                sd["tail_corrector.gate_proj.weight"],
                sd["tail_corrector.up_proj.weight"],
            ),
            dim=0,
        ).contiguous()
        self.tail_w_gu = FP8LinearWeight.from_bf16(t_gu, use_fp8=do_fp8)
        self.tail_down = FP8LinearWeight.from_bf16(
            sd["tail_corrector.down_proj.weight"], use_fp8=do_fp8
        )
        if cfg.tail_use_self_attn:
            t_qkv = torch.cat(
                (
                    sd["tail_corrector.pfx_q.weight"],
                    sd["tail_corrector.pfx_k.weight"],
                    sd["tail_corrector.pfx_v.weight"],
                ),
                dim=0,
            ).contiguous()
            self.tail_pfx_norm_w: Optional[torch.Tensor] = (
                sd["tail_corrector.pfx_norm.weight"].to(torch.bfloat16).contiguous()
            )
            self.tail_w_qkv: Optional[FP8LinearWeight] = FP8LinearWeight.from_bf16(
                t_qkv, use_fp8=do_fp8
            )
            self.tail_pfx_o: Optional[FP8LinearWeight] = FP8LinearWeight.from_bf16(
                sd["tail_corrector.pfx_o.weight"], use_fp8=do_fp8
            )
            nh_t = cfg.tail_num_heads
            slopes_t = torch.tensor(
                [-0.25 * (2.0 ** (i / max(1, nh_t - 1))) for i in range(nh_t)],
                device=dev,
                dtype=torch.float32,
            )
            self.tail_alibi: Optional[torch.Tensor] = (
                slopes_t.view(nh_t, 1, 1) * dist_q.unsqueeze(0)
            ).contiguous()
        else:
            self.tail_pfx_norm_w = None
            self.tail_w_qkv = None
            self.tail_pfx_o = None
            self.tail_alibi = None

        self._ws = DSpine2GraphWorkspace(
            max_bs=max_bs,
            cfg=cfg,
            device=dev,
            use_fp8=self.use_fp8,
            num_sms=self._num_sms,
            local_q_heads=self._local_q_heads,
            local_kv_heads=self._local_kv_heads,
            local_v_heads=self._local_v_heads,
            tp_size=self._tp_size,
        )
        pt.setup(self)
        self._raw_state.clear()
        self._packed = True

    def ensure_workspace(self, max_bs: int) -> DSpine2GraphWorkspace:
        if self._ws is None or self._ws.max_bs < max_bs:
            self._ws = DSpine2GraphWorkspace(
                max_bs=max_bs,
                cfg=self.cfg,
                device=self.device,
                use_fp8=self.use_fp8,
                num_sms=self._num_sms,
                local_q_heads=self._local_q_heads,
                local_kv_heads=self._local_kv_heads,
                local_v_heads=self._local_v_heads,
                tp_size=self._tp_size,
            )
        return self._ws

    def _run_minimal_spine_hop(
        self,
        *,
        hop_idx: int,
        c: int,
        raw_e_a: torch.Tensor,
        valid_prev: torch.Tensor,
        h: torch.Tensor,
        hn: torch.Tensor,
        post_norm_w: torch.Tensor,
        has_ctx_next: bool,
        ctx_next: torch.Tensor,
        ws: DSpine2GraphWorkspace,
        xq_2048: torch.Tensor,
        xq_sc: torch.Tensor,
    ) -> None:
        cfg = self.cfg
        B = cfg.num_proposals
        H = cfg.hidden_size
        S_snd = B - 1
        N_snd = c * S_snd
        N_rows = c * B
        do_fp8 = self.use_fp8
        eps = cfg.rms_norm_eps
        hv = self.qsp_hops[hop_idx]

        hq_n = ws.qsp_hq_n[:N_snd]
        snd_fp8 = ws.qsp_snd_fp8[:N_snd] if do_fp8 else ws.dummy_bf16
        snd_sc = ws.qsp_snd_sc
        hn_7 = ws.qsp_hn7[:c] if not do_fp8 else ws.dummy_bf16

        # 1. `hn_7` (`xq_2048, xq_sc`) and `hq_n` (`snd_fp8, snd_sc`) are already pre-normalized & quantized!
        q_spine = linear_fp8_or_bf16(
            hn_7 if not do_fp8 else None,
            hv["w_q_spine"],
            x_fp8=(xq_2048 if do_fp8 else None),
            x_scale=(xq_sc if do_fp8 else None),
        ).view(c, B, cfg.qsp_spine_dim)

        gd_qsp = linear_fp8_or_bf16(
            hq_n if not do_fp8 else None,
            hv["w_read_gd"],
            x_fp8=(snd_fp8 if do_fp8 else None),
            x_scale=(snd_sc if do_fp8 else None),
        )
        v_act = ws.qsp_vact[:N_snd]
        _swiglu_bf16_or_fp8_kernel[(N_snd,)](
            gd_qsp,
            v_act,
            ws.dummy_bf16,
            snd_sc,
            WRITE_FP8=False,
            D_FF=cfg.qsp_translator_rank,
            BLOCK_FF=512,
            num_warps=4,
        )
        h_q = _residual_addmm(hq_n, v_act, hv["read_up_w_t"])
        logits_core = linear_fp8_or_bf16(
            h_q,
            self.lm_core_pack,
            scratch_fp8=ws.scratch_fp8,
            scratch_scale=ws.scratch_sc,
        )

        # 2. Two-Stage L2-Resident `Core-8192` Top-16 Sharp Soft-Token Readout + Anchor Prepend + `emb_norm` + FP8
        top_v_buf = ws.qsp_top_vals[:N_snd]
        top_i_buf = ws.qsp_top_ids[:N_snd]
        _qsp_core8k_tile_top16_kernel[(N_snd, ws.n_tiles_core)](
            logits_core,
            top_v_buf,
            top_i_buf,
            cfg.qsp_core_k,
            logits_core.stride(0),
            N_TILES_CORE=ws.n_tiles_core,
            BLOCK_CORE=512,
            TOP_M=ws.top_m,
            num_warps=4,
        )
        en_7 = ws.qsp_en7[:c] if not do_fp8 else ws.dummy_bf16
        kv_grp128 = bool(do_fp8 and hv["w_kv_spine"].block_fp8)
        _qsp_top16_gather_emb_and_norm_fp8_kernel[(c, B)](
            raw_e_a,
            top_v_buf,
            top_i_buf,
            self.emb_core_bf,
            hv["emb_norm_w"],
            en_7,
            xq_2048,
            xq_sc,
            hv["beta"],
            eps,
            cfg.qsp_core_k,
            B=B,
            TOP_M=ws.top_m,
            CAND_CAP=ws.qsp_cand_cap,
            PAD_CAND=ws.qsp_pad_cand,
            WRITE_FP8=do_fp8,
            D=H,
            GROUP128=kv_grp128,
            num_warps=8,
        )
        kv_spine = linear_fp8_or_bf16(
            en_7 if not do_fp8 else None,
            hv["w_kv_spine"],
            x_fp8=(xq_2048 if do_fp8 else None),
            x_scale=(xq_sc if do_fp8 else None),
        ).view(c, B, 2 * cfg.qsp_spine_dim)

        # 3. 8-Head 7x7 Causal ALiBi Minimal Spine + Direct FP8 Quant -> RMS-Writeback + Next Layernorm
        u_bf = ws.qsp_u_bf[:N_rows] if not do_fp8 else ws.dummy_bf16
        u_fp8 = ws.qsp_u_fp8[:N_rows] if do_fp8 else ws.dummy_bf16
        u_sc = ws.qsp_u_sc
        wp_grp128 = bool(do_fp8 and hv["write_proj"].block_fp8)
        _qsp_spine7_minimal_fp8_kernel[(c, B)](
            q_spine,
            kv_spine,
            self.qsp_alibi,
            u_bf,
            u_fp8,
            u_sc,
            B=B,
            WRITE_FP8=do_fp8,
            GROUP128=wp_grp128,
            num_warps=4,
        )
        wproj_out = linear_fp8_or_bf16(
            u_bf if not do_fp8 else None,
            hv["write_proj"],
            x_fp8=(u_fp8 if do_fp8 else None),
            x_scale=(u_sc if do_fp8 else None),
        )
        _qsp_rms_writeback_ctx_rmsnorm_kernel[(c, B)](
            h,
            wproj_out,
            ctx_next,
            valid_prev,
            post_norm_w,
            h,
            hn,
            hv["write_scale"],
            eps,
            B=B,
            HAS_CTX_NEXT=has_ctx_next,
            DO_NORM=True,
            D=H,
            num_warps=8,
        )

    @torch.no_grad()
    def forward_draft_step(
        self,
        *,
        anc_tok: torch.Tensor,  # [c] int64
        anc_pos: torch.Tensor,  # [c] int64 (RoPE base pos `a`)
        valid_prev: torch.Tensor,  # [c] bool
        h_prev: torch.Tensor,  # [c, 2048] bf16
        aux_prev: torch.Tensor,  # [c, 5, 2048] bf16
        qsa_k_pools: Dict[
            int, torch.Tensor
        ],  # lid -> KV tensor (ignored if qsa_kv_descs given)
        qsa_v_pools: Dict[
            int, torch.Tensor
        ],  # lid -> KV tensor (ignored if qsa_kv_descs given)
        qsa_sel_slots: Dict[int, torch.Tensor],  # lid -> [c, k_sel] int32
        qsa_sel_cnts: Optional[Dict[int, torch.Tensor]],  # lid -> [c] int32
        gdn_ssm_pools: Dict[int, torch.Tensor],  # lid -> [slots, N_HV, 128, 128]
        gdn_mamba_slots: Optional[
            torch.Tensor
        ],  # [c] int32 (None if direct batch state)
        gdn_bnd_x: Dict[int, torch.Tensor],  # lid -> [c, 3, 2048] bf16
        gdn_bnd_valid: torch.Tensor,  # [c, 3] bool
        qsa_kv_descs: Optional[Dict[int, QSAKVPoolDesc]] = None,
        gdn_k_last: bool = True,
        sampling_mode: str = "greedy",  # "greedy" | "stochastic"
        temps: Optional[torch.Tensor] = None,  # [c] fp32
        top_ks: Optional[torch.Tensor] = None,  # [c] int32
        top_ps: Optional[torch.Tensor] = None,  # [c] fp32
        min_ps: Optional[torch.Tensor] = None,  # [c] fp32
        is_greedy_mask: Optional[torch.Tensor] = None,  # [c] bool
        u_rand: Optional[torch.Tensor] = None,  # [c, 7] fp32
        pass1_topk_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Execute full 5-Layer Static-CLSM + Pre-MLP Top-16 Spine + Pass-1 Top-K + Single-E Tail Walk.

        Returns `(out_toks [c, 7], cand_ids [7, c, K] or [c, 7, K], cand_probs [c, 7, K] or None)`.
        100% CUDA-Graph safe (0 host-device syncs, 0 dynamic tensor allocations).
        """
        cfg = self.cfg
        c = anc_tok.shape[0]
        B = cfg.num_proposals  # 7
        H = cfg.hidden_size  # 2048
        S_snd = B - 1
        N_snd = c * S_snd
        eps = cfg.rms_norm_eps
        do_fp8 = self.use_fp8
        ws = self.ensure_workspace(c)
        N_rows = c * B

        n_qh = self._local_q_heads
        n_kvh = self._local_kv_heads
        g_per_kv = self._g_per_kv
        m_grp = self._m_grp
        m_pad = self._m_pad
        n_hv = self._local_v_heads
        n_hk = self._local_k_heads
        q_cols = n_qh * 512
        kv_cols = n_kvh * 512
        k_dim_gdn = n_hk * 128
        v_dim_gdn = n_hv * 128

        # --- 1. Fused Entry & Pre-Folded 5-Layer Target Context ---
        raw_e_a = F.embedding(anc_tok, self.embed_w)
        aux_cat = ws.aux_norm_cat[:c]
        _aux5_rmsnorm_kernel[(c, 5)](
            aux_prev, valid_prev, self.aux_norm_w5, aux_cat, eps, D=H, num_warps=8
        )
        aux_lat = F.silu(
            linear_fp8_or_bf16(
                aux_cat,
                self.aux_down,
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
            )
        )
        h_fused = _residual_addmm(h_prev, aux_lat, self.aux_up_w_t)

        mtp_cat = ws.mtp_cat[:c]
        si_cat = ws.si_cat[:c]
        mtp_fp8 = ws.mtp_cat_fp8[:c] if do_fp8 else ws.dummy_bf16
        si_fp8 = ws.si_cat_fp8[:c] if do_fp8 else ws.dummy_bf16
        mtp_sc = ws.mtp_sc
        si_sc = ws.si_sc
        anc_rms = ws.anc_rms[:c]
        entry_grp128 = bool(do_fp8 and self.mtp_eh.block_fp8 and self.si_down.block_fp8)
        _entry_dual_eh_norm_fp8_kernel[(c,)](
            raw_e_a,
            h_fused,
            valid_prev,
            self.mtp_ew,
            self.mtp_hw,
            self.si_ew,
            self.si_hw,
            mtp_cat,
            si_cat,
            mtp_fp8,
            mtp_sc,
            si_fp8,
            si_sc,
            anc_rms,
            eps,
            WRITE_FP8=do_fp8,
            D=H,
            GROUP128=entry_grp128,
            num_warps=8,
        )
        use_mtp_fp8 = do_fp8 and self.mtp_eh.use_fp8
        mtp_delta = linear_fp8_or_bf16(
            mtp_cat if not use_mtp_fp8 else None,
            self.mtp_eh,
            x_fp8=(mtp_fp8 if use_mtp_fp8 else None),
            x_scale=(mtp_sc if use_mtp_fp8 else None),
        )
        use_si_fp8 = do_fp8 and self.si_down.use_fp8
        si_lat = F.silu(
            linear_fp8_or_bf16(
                si_cat if not use_si_fp8 else None,
                self.si_down,
                x_fp8=(si_fp8 if use_si_fp8 else None),
                x_scale=(si_sc if use_si_fp8 else None),
            )
        )
        tail_delta = (
            torch.bmm(
                si_lat.view(c, S_snd, cfg.ctx_slot_rank).transpose(0, 1), self.si_up
            )
            .transpose(0, 1)
            .contiguous()
        )

        has_ctx = self.ctx_proj is not None
        if has_ctx:
            assert (
                self.ctx_norm_w is not None
                and self.probs_5x6_t is not None
                and self.w_ctx_inject_5_t is not None
            )
            L_cnt = cfg.num_hidden_layers
            vp_m = valid_prev.view(c, 1).to(torch.bfloat16)
            taps6 = torch.cat(
                (aux_prev * vp_m.unsqueeze(-1), (h_prev * vp_m).unsqueeze(1)), dim=1
            )
            base_ctx = linear_fp8_or_bf16(
                taps6.reshape(c, 6 * H),
                self.ctx_proj,
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
            )
            res_ctx_5 = torch.matmul(taps6.permute(0, 2, 1), self.probs_5x6_t).permute(
                2, 0, 1
            )
            raw_ctx_5 = (
                (base_ctx.unsqueeze(0) + res_ctx_5).contiguous().view(L_cnt * c, H)
            )
            ctx5_n = ws.ctx5_norm[: L_cnt * c]
            _rmsnorm_bf16_and_fp8_kernel[(L_cnt * c,)](
                raw_ctx_5,
                self.ctx_norm_w,
                ctx5_n,
                ws.dummy_bf16,
                ws.xq_sc,
                H,
                eps,
                WRITE_BF16=True,
                WRITE_FP8=False,
                D=H,
                num_warps=8,
            )
            all_ctx_deltas = torch.bmm(ctx5_n.view(L_cnt, c, H), self.w_ctx_inject_5_t)
            ctx0_arg = all_ctx_deltas[0]
        else:
            all_ctx_deltas = None
            ctx0_arg = ws.dummy_bf16

        h = ws.h_buf[:c]
        hn = ws.hn_buf[:c]
        _slot_init_assemble_with_ctx0_kernel[(c, B)](
            raw_e_a,
            mtp_delta,
            tail_delta,
            self.si_embed,
            anc_rms,
            valid_prev,
            ctx0_arg,
            self.layers_pack[0]["in_norm_w"],
            h,
            hn,
            eps,
            HAS_CTX0=has_ctx,
            D=H,
            num_warps=8,
        )

        # --- 2. Five-Layer Backbone (`QSA` + Static-Gated `CLSM` + Pre-MLP `Top-16` Spine + `DenseSwiGLU`) ---
        split_k = choose_qsa_split_k(c, self._num_sms, n_kvh)
        hn_conv = ws.hn_conv[:c]
        xq_2048 = (
            ws.xq_fp8.view(-1)[: N_rows * H].view(N_rows, H)
            if do_fp8
            else ws.dummy_bf16
        )
        xq_sc = ws.xq_sc

        # Single fused boundary projection per unique Target GDN layer (`L34` shared across `L2` & `L3`!)
        gdn_bnd_proj_cache: Dict[int, torch.Tensor] = {
            gl_k: linear_fp8_or_bf16(
                gdn_bnd_x[gl_k],
                w_bnd_pack,
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
            ).contiguous()
            for gl_k, w_bnd_pack in self.gdn_bnd_packs.items()
        }

        for li, lp in enumerate(self.layers_pack):
            res_attn = h
            ak = F.linear(hn, lp["attn_conv_proj"])
            attn_grp128 = bool(do_fp8 and lp["qsa_w_qkv"].block_fp8)
            _dflash_conv2_prep_quant_fp8_kernel[(c, B)](
                hn,
                ak,
                lp["attn_conv_base"],
                hn_conv,
                xq_2048,
                xq_sc,
                B=B,
                WRITE_FP8=do_fp8,
                D=H,
                GROUP128=attn_grp128,
                num_warps=8,
            )

            # 2A. Zero-Copy Split-K Indirect Paged QSA Flash-GQA
            use_qkv_fp8 = do_fp8 and lp["qsa_w_qkv"].use_fp8
            qkv_all = linear_fp8_or_bf16(
                hn_conv if not use_qkv_fp8 else None,
                lp["qsa_w_qkv"],
                x_fp8=(xq_2048 if use_qkv_fp8 else None),
                x_scale=(xq_sc if use_qkv_fp8 else None),
            )
            q_src = qkv_all.view(N_rows, q_cols + kv_cols)

            q_grp = ws.q_grp[:c]
            k_blk = ws.k_blk[:c]
            v_blk = ws.v_blk[:c]
            _qsa_qkv_exact_prep_kernel[(N_rows, n_qh + n_kvh)](
                q_src,
                q_src,
                anc_pos,
                self.rope_inv_freq,
                lp["qsa_q_norm_1p"],
                lp["qsa_q_scale_1p"],
                lp["qsa_k_norm_1p"],
                q_grp,
                k_blk,
                v_blk,
                q_src.stride(0),
                q_src.stride(0),
                q_cols,
                eps,
                N_QH=n_qh,
                N_KVH=n_kvh,
                G_PER_KV=g_per_kv,
                M_GRP=m_grp,
                num_warps=4,
            )

            tl_id = lp["qsa_lid"]
            if qsa_kv_descs is not None and tl_id in qsa_kv_descs:
                kvd = qsa_kv_descs[tl_id]
            else:
                kvd = QSAKVPoolDesc.from_plain_tensors(
                    qsa_k_pools[tl_id], qsa_v_pools[tl_id]
                )
            s_slots = qsa_sel_slots[tl_id]
            s_cnts = (
                qsa_sel_cnts[tl_id]
                if (qsa_sel_cnts is not None and tl_id in qsa_sel_cnts)
                else ws.ones_cnt[:c]
            )

            o_part = ws.o_part.view(-1)
            lse_part = ws.lse_part.view(-1)
            has_kv_gscale = (kvd.k_global_scale != 1.0) or (kvd.v_global_scale != 1.0)
            _qsa_splitk_indirect_flash_kernel[(c * n_kvh, split_k)](
                q_grp,
                kvd.k_buf,
                kvd.v_buf,
                kvd.k_scale_buf if kvd.k_scale_buf is not None else ws.dummy_u8,
                kvd.v_scale_buf if kvd.v_scale_buf is not None else ws.dummy_u8,
                s_slots,
                s_cnts,
                o_part,
                lse_part,
                kvd.stride_ks,
                kvd.stride_kh,
                kvd.stride_kp,
                kvd.stride_vs,
                kvd.stride_vh,
                kvd.stride_vp,
                kvd.stride_kss,
                kvd.stride_ksh,
                kvd.stride_ksp,
                kvd.stride_vss,
                kvd.stride_vsh,
                kvd.stride_vsp,
                s_slots.stride(0),
                kvd.k_global_scale,
                kvd.v_global_scale,
                K_SEL=s_slots.shape[1],
                SPLIT_K=split_k,
                BLOCK_N=64,
                N_KVH=n_kvh,
                M_GRP=m_grp,
                M_PAD=m_pad,
                IS_HND=kvd.is_hnd,
                IS_HND_SCALE=kvd.is_hnd_scale,
                PAGE_SIZE=max(1, kvd.page_size),
                KV_QUANT_MODE=kvd.kv_quant_mode,
                HAS_KV_GLOBAL_SCALE=has_kv_gscale,
                num_warps=4,
                num_stages=self._qsa_num_stages,
            )

            ao_heads = ws.ao_heads[:c]
            _qsa_combine_blk7_sink_gate_kernel[(N_rows, n_qh)](
                q_grp,
                k_blk,
                v_blk,
                q_src,
                o_part,
                lse_part,
                lp["qsa_sink"],
                ao_heads,
                q_src.stride(0),
                SPLIT_K=split_k,
                N_QH=n_qh,
                N_KVH=n_kvh,
                G_PER_KV=g_per_kv,
                M_GRP=m_grp,
                num_warps=4,
            )

            ao = linear_fp8_or_bf16(
                ao_heads,
                lp["qsa_o_proj"],
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
            )

            # 2B. Pre-Folded Static-Gated CLSM GDN Reader (`L2: readonly`, `L3, L4: single-GEMM inblock_wy`)
            gd = lp["gdn"]
            if gd is None:
                if self._tp_size > 1:
                    ao = self._tp_all_reduce_inplace(ao)
                if lp["qsa_oadapt_down"] is not None:
                    ao_2d = ao.view(N_rows, H)
                    ao = _residual_addmm(
                        ao_2d,
                        F.silu(F.linear(ao_2d, lp["qsa_oadapt_down"])),
                        lp["qsa_oadapt_up_t"],
                    ).view(c, B, H)
                go_scaled = ws.dummy_bf16
                has_go = False
            else:
                gl = gd["target_lid"]
                qkv_bnd = gdn_bnd_proj_cache[gl]
                ssm_pool = gdn_ssm_pools[gl]
                direct_st = gdn_mamba_slots is None
                mslots = anc_tok if direct_st else gdn_mamba_slots

                if gd["mode"] == "readonly":
                    use_qz_fp8 = do_fp8 and gd["w_qz"].use_fp8
                    qz = linear_fp8_or_bf16(
                        hn_conv if not use_qz_fp8 else None,
                        gd["w_qz"],
                        x_fp8=(xq_2048 if use_qz_fp8 else None),
                        x_scale=(xq_sc if use_qz_fp8 else None),
                    ).view(c, B, k_dim_gdn + v_dim_gdn)
                    z_src = qz.view(N_rows, k_dim_gdn + v_dim_gdn)
                    _gdn_conv4_silu_l2norm_prep_kernel[(c, n_hv)](
                        qz,
                        qz,
                        qkv_bnd,
                        gdn_bnd_valid,
                        gd["conv_w"],
                        gd["dummy_f32"],
                        gd["dummy_f32"],
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        qz.stride(1),
                        qz.stride(1),
                        qkv_bnd.stride(1),
                        0,
                        gd["bnd_col_off"],
                        IS_WY=False,
                        N_HV=n_hv,
                        N_HK=n_hk,
                        num_warps=4,
                    )
                    _gdn_state_wy7_gated_norm_kernel[(c, n_hv)](
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        z_src,
                        ssm_pool,
                        mslots,
                        valid_prev,
                        gd["norm_w"],
                        ws.gdn_ogated[:N_rows],
                        ssm_pool.stride(0),
                        ssm_pool.stride(1),
                        z_src.stride(0),
                        k_dim_gdn,
                        eps,
                        IS_WY=False,
                        K_LAST=gdn_k_last,
                        DIRECT_BATCH_STATE=direct_st,
                        N_HV=n_hv,
                        num_warps=4,
                    )
                else:
                    use_wy_fp8 = do_fp8 and gd["w_qkvzab"].use_fp8
                    qkvzab_cols = gd["qkvzab_cols"]
                    qkvzab = linear_fp8_or_bf16(
                        hn_conv if not use_wy_fp8 else None,
                        gd["w_qkvzab"],
                        x_fp8=(xq_2048 if use_wy_fp8 else None),
                        x_scale=(xq_sc if use_wy_fp8 else None),
                    ).view(c, B, qkvzab_cols)
                    _gdn_conv4_silu_l2norm_prep_kernel[(c, n_hv)](
                        qkvzab,
                        qkvzab,
                        qkv_bnd,
                        gdn_bnd_valid,
                        gd["conv_w"],
                        gd["dt_bias"],
                        gd["A_log"],
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        qkvzab.stride(1),
                        qkvzab.stride(1),
                        qkv_bnd.stride(1),
                        k_dim_gdn,
                        gd["bnd_col_off"],
                        IS_WY=True,
                        N_HV=n_hv,
                        N_HK=n_hk,
                        num_warps=4,
                    )
                    qkvzab_2d = qkvzab.view(N_rows, qkvzab_cols)
                    _gdn_state_wy7_gated_norm_kernel[(c, n_hv)](
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        qkvzab_2d,
                        ssm_pool,
                        mslots,
                        valid_prev,
                        gd["norm_w"],
                        ws.gdn_ogated[:N_rows],
                        ssm_pool.stride(0),
                        ssm_pool.stride(1),
                        qkvzab_2d.stride(0),
                        2 * k_dim_gdn + v_dim_gdn,
                        eps,
                        IS_WY=True,
                        K_LAST=gdn_k_last,
                        DIRECT_BATCH_STATE=direct_st,
                        N_HV=n_hv,
                        num_warps=4,
                    )

                go_scaled = linear_fp8_or_bf16(
                    ws.gdn_ogated[:N_rows],
                    gd["out_proj"],
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                )
                if self._tp_size > 1:
                    comm = ws.tp_comm_f32[:N_rows]
                    comm[:, :H].copy_(ao.view(N_rows, H))
                    comm[:, H : 2 * H].copy_(go_scaled)
                    comm = self._tp_all_reduce_inplace(comm)
                    ao = comm[:, :H].to(torch.bfloat16).view(c, B, H)
                    go_scaled = comm[:, H : 2 * H].to(torch.bfloat16)

                if lp["qsa_oadapt_down"] is not None:
                    ao_2d = ao.view(N_rows, H)
                    ao = _residual_addmm(
                        ao_2d,
                        F.silu(F.linear(ao_2d, lp["qsa_oadapt_down"])),
                        lp["qsa_oadapt_up_t"],
                    ).view(c, B, H)
                has_go = True

            # 2C. Attn-Conv Finish + Optional Pre-MLP Top-16 Minimal Spine Hop (`li in {3, 4}`)
            is_pre_mlp_hop = (
                cfg.enable_qsp_bridge
                and cfg.qsp_inject_pos == "pre_mlp"
                and (li in self.layer_to_hop)
            )
            if is_pre_mlp_hop:
                hop_idx = self.layer_to_hop[li]
                hv = self.qsp_hops[hop_idx]
                q_grp128 = bool(do_fp8 and hv["w_q_spine"].block_fp8)
                rg_grp128 = bool(do_fp8 and hv["w_read_gd"].block_fp8)
                _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                    ao,
                    go_scaled,
                    ak,
                    lp["attn_conv_base"],
                    res_attn,
                    res_attn,
                    hv["state_norm_w"],
                    h,
                    ws.qsp_hn7[:c] if not do_fp8 else ws.dummy_bf16,
                    xq_2048,
                    xq_sc,
                    hv["read_norm_w"],
                    ws.qsp_hq_n[:N_snd],
                    ws.qsp_snd_fp8[:N_snd] if do_fp8 else ws.dummy_bf16,
                    ws.qsp_snd_sc,
                    eps,
                    B=B,
                    HAS_SUB2=has_go,
                    HAS_EXTRA=False,
                    DO_NORM=True,
                    WRITE_NORM_BF16=(not do_fp8),
                    WRITE_NORM_FP8=do_fp8,
                    HAS_NORM2=True,
                    B_NORM2=S_snd,
                    NORM2_ON_PRIMARY_OUT=False,
                    WRITE_NORM2_FP8=do_fp8,
                    WRITE_NORM2_AMAX=False,
                    NORM1_GROUP128=q_grp128,
                    NORM2_GROUP128=rg_grp128,
                    D=H,
                    num_warps=8,
                )
                self._run_minimal_spine_hop(
                    hop_idx=hop_idx,
                    c=c,
                    raw_e_a=raw_e_a,
                    valid_prev=valid_prev,
                    h=h,
                    hn=hn,
                    post_norm_w=lp["post_norm_w"],
                    has_ctx_next=False,
                    ctx_next=ws.dummy_bf16,
                    ws=ws,
                    xq_2048=xq_2048,
                    xq_sc=xq_sc,
                )
            else:
                _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                    ao,
                    go_scaled,
                    ak,
                    lp["attn_conv_base"],
                    res_attn,
                    res_attn,
                    lp["post_norm_w"],
                    h,
                    hn,
                    ws.dummy_bf16,
                    xq_sc,
                    self.final_norm_w,
                    ws.dummy_bf16,
                    ws.dummy_bf16,
                    xq_sc,
                    eps,
                    B=B,
                    HAS_SUB2=has_go,
                    HAS_EXTRA=False,
                    DO_NORM=True,
                    WRITE_NORM_BF16=True,
                    WRITE_NORM_FP8=False,
                    HAS_NORM2=False,
                    D=H,
                    num_warps=8,
                )

            # 2D. MLP-Conv + Dense-6144 SwiGLU (+ Final Norm + Pre-Normalized Tail `h_norm` on Layer 4!)
            res_mlp = h
            mk = F.linear(hn, lp["mlp_conv_proj"])
            mlp_gu_grp128 = bool(do_fp8 and lp["mlp_w_gu"].block_fp8)
            _dflash_conv2_prep_quant_fp8_kernel[(c, B)](
                hn,
                mk,
                lp["mlp_conv_base"],
                hn_conv,
                xq_2048,
                xq_sc,
                B=B,
                WRITE_FP8=do_fp8,
                D=H,
                GROUP128=mlp_gu_grp128,
                num_warps=8,
            )
            use_gu_fp8 = do_fp8 and lp["mlp_w_gu"].use_fp8
            gu_mlp = linear_fp8_or_bf16(
                hn_conv if not use_gu_fp8 else None,
                lp["mlp_w_gu"],
                x_fp8=(xq_2048 if use_gu_fp8 else None),
                x_scale=(xq_sc if use_gu_fp8 else None),
            )
            D_FF = cfg.dense_intermediate_size
            use_down_fp8 = do_fp8 and lp["mlp_down"].use_fp8
            mlp_dn_grp128 = bool(use_down_fp8 and lp["mlp_down"].block_fp8)
            mlp_act_fp8 = (
                ws.xq_fp8.view(-1)[: N_rows * D_FF].view(N_rows, D_FF)
                if use_down_fp8
                else ws.dummy_bf16
            )
            mlp_act_bf = ws.mlp_act_bf[:N_rows] if not use_down_fp8 else ws.dummy_bf16
            _swiglu_bf16_or_fp8_kernel[(N_rows,)](
                gu_mlp,
                mlp_act_bf,
                mlp_act_fp8,
                xq_sc,
                WRITE_FP8=use_down_fp8,
                D_FF=D_FF,
                BLOCK_FF=2048,
                GROUP128=mlp_dn_grp128,
                num_warps=8,
            )
            mo = linear_fp8_or_bf16(
                mlp_act_bf if not use_down_fp8 else None,
                lp["mlp_down"],
                x_fp8=(mlp_act_fp8 if use_down_fp8 else None),
                x_scale=(xq_sc if use_down_fp8 else None),
            ).view(c, B, H)

            is_last_layer = li == (cfg.num_hidden_layers - 1)
            is_post_mlp_hop = (
                cfg.enable_qsp_bridge
                and cfg.qsp_inject_pos == "post_mlp"
                and (li in self.layer_to_hop)
            )
            if is_post_mlp_hop:
                hop_idx = self.layer_to_hop[li]
                hv = self.qsp_hops[hop_idx]
                q_grp128_p = bool(do_fp8 and hv["w_q_spine"].block_fp8)
                rg_grp128_p = bool(do_fp8 and hv["w_read_gd"].block_fp8)
                _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                    mo,
                    ws.dummy_bf16,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    res_mlp,
                    hv["state_norm_w"],
                    h,
                    ws.qsp_hn7[:c] if not do_fp8 else ws.dummy_bf16,
                    xq_2048,
                    xq_sc,
                    hv["read_norm_w"],
                    ws.qsp_hq_n[:N_snd],
                    ws.qsp_snd_fp8[:N_snd] if do_fp8 else ws.dummy_bf16,
                    ws.qsp_snd_sc,
                    eps,
                    B=B,
                    HAS_SUB2=False,
                    HAS_EXTRA=False,
                    DO_NORM=True,
                    WRITE_NORM_BF16=(not do_fp8),
                    WRITE_NORM_FP8=do_fp8,
                    HAS_NORM2=True,
                    B_NORM2=S_snd,
                    NORM2_ON_PRIMARY_OUT=False,
                    WRITE_NORM2_FP8=do_fp8,
                    WRITE_NORM2_AMAX=False,
                    NORM1_GROUP128=q_grp128_p,
                    NORM2_GROUP128=rg_grp128_p,
                    D=H,
                    num_warps=8,
                )
                next_norm_w = (
                    self.final_norm_w
                    if is_last_layer
                    else self.layers_pack[li + 1]["in_norm_w"]
                )
                ctx_next_arg = (
                    all_ctx_deltas[li + 1]
                    if (has_ctx and not is_last_layer and all_ctx_deltas is not None)
                    else ws.dummy_bf16
                )
                self._run_minimal_spine_hop(
                    hop_idx=hop_idx,
                    c=c,
                    raw_e_a=raw_e_a,
                    valid_prev=valid_prev,
                    h=h,
                    hn=hn,
                    post_norm_w=next_norm_w,
                    has_ctx_next=(has_ctx and not is_last_layer),
                    ctx_next=ctx_next_arg,
                    ws=ws,
                    xq_2048=xq_2048,
                    xq_sc=xq_sc,
                )
                if is_last_layer:
                    _rmsnorm_bf16_and_fp8_kernel[(N_rows,)](
                        hn,
                        self.tail_hn_w,
                        ws.tail_hn_pre[:c],
                        ws.dummy_bf16,
                        xq_sc,
                        H,
                        eps,
                        WRITE_BF16=True,
                        WRITE_FP8=False,
                        D=H,
                        num_warps=8,
                    )
                    if do_fp8:
                        ws.tail_hn_amax[:c].copy_(
                            ws.tail_hn_pre[:c].float().abs().amax(dim=-1)
                        )
            elif not is_last_layer:
                ctx_next_arg = (
                    all_ctx_deltas[li + 1]
                    if (has_ctx and all_ctx_deltas is not None)
                    else ws.dummy_bf16
                )
                _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                    mo,
                    ws.dummy_bf16,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    ctx_next_arg,
                    self.layers_pack[li + 1]["in_norm_w"],
                    h,
                    hn,
                    ws.dummy_bf16,
                    xq_sc,
                    self.final_norm_w,
                    ws.dummy_bf16,
                    ws.dummy_bf16,
                    xq_sc,
                    eps,
                    B=B,
                    HAS_SUB2=False,
                    HAS_EXTRA=has_ctx,
                    DO_NORM=True,
                    WRITE_NORM_BF16=True,
                    WRITE_NORM_FP8=False,
                    HAS_NORM2=False,
                    D=H,
                    num_warps=8,
                )
            else:
                # Final layer: fuse `h_raw = final_norm(h)` + rowwise `h_raw` FP8 quant + `tail_hn_pre = tail_h_norm(h_raw)`!
                lm_grp128 = bool(do_fp8 and self.lm_head_pack.block_fp8)
                tail_gu_grp128 = bool(do_fp8 and self.tail_w_gu.block_fp8)
                _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                    mo,
                    ws.dummy_bf16,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    res_mlp,
                    self.final_norm_w,
                    h,
                    hn,
                    xq_2048,
                    xq_sc,
                    self.tail_hn_w,
                    ws.tail_hn_pre[:c],
                    ws.dummy_bf16,
                    ws.tail_hn_amax[:c],
                    eps,
                    B=B,
                    HAS_SUB2=False,
                    HAS_EXTRA=False,
                    DO_NORM=True,
                    WRITE_NORM_BF16=True,
                    WRITE_NORM_FP8=do_fp8,
                    HAS_NORM2=True,
                    B_NORM2=B,
                    NORM2_ON_PRIMARY_OUT=True,
                    WRITE_NORM2_FP8=False,
                    WRITE_NORM2_AMAX=(do_fp8 and not tail_gu_grp128),
                    NORM1_GROUP128=lm_grp128,
                    D=H,
                    num_warps=8,
                )

        h_raw = hn

        # --- 3. Pass-1 Fast LM-Head (Consumes Pre-Quantized `xq_2048, xq_sc`) + 2-Stage Triton Top-K ---
        K_cand = (
            int(pass1_topk_override) if pass1_topk_override is not None else ws.k_cand
        )
        use_fp8_lm = (
            do_fp8
            and self.lm_head_pack.use_fp8
            and not (
                cfg.enable_qsp_bridge
                and cfg.qsp_inject_pos == "post_mlp"
                and ((cfg.num_hidden_layers - 1) in self.layer_to_hop)
            )
        )
        cur_tok = ws.cur_tok[:c]
        cur_tok.copy_(anc_tok)
        out_toks = ws.out_toks[:c]
        hn_pre = ws.tail_hn_pre[:c]
        hn_amax = ws.tail_hn_amax[:c]
        if self._vocab_group is not None:
            h_raw, hn_pre, xq_2048, xq_sc, hn_amax = pt.sync_projection_inputs(
                self._vocab_group, h_raw, hn_pre, xq_2048, xq_sc[:N_rows], hn_amax
            )
        cat_bf = ws.tail_cat_bf16[:c] if not do_fp8 else ws.dummy_bf16
        cat_fp8 = ws.tail_cat_fp8[:c] if do_fp8 else ws.dummy_bf16
        cat_sc = ws.tail_cat_sc
        sw_bf = ws.tail_swiglu_bf16[:c] if not do_fp8 else ws.dummy_bf16
        sw_fp8 = ws.tail_swiglu_fp8[:c] if do_fp8 else ws.dummy_bf16
        sw_sc = ws.tail_swiglu_sc
        m_buf = ws.tail_m[:c]
        mn_bf = ws.tail_mn_bf16[:c] if not do_fp8 else ws.dummy_bf16
        mn_fp8 = ws.tail_mn_fp8[:c] if do_fp8 else ws.dummy_bf16
        mn_sc = ws.tail_mn_sc
        ao_bf = ws.tail_ao_bf16[:c] if not do_fp8 else ws.dummy_bf16
        ao_fp8 = ws.tail_ao_fp8[:c] if do_fp8 else ws.dummy_bf16
        ao_sc = ws.tail_ao_sc
        k_t = ws.tail_k[:c]
        v_t = ws.tail_v[:c]
        n_tiles = (K_cand + 15) // 16
        pad_tiles = triton.next_power_of_2(max(n_tiles, 16))
        cand_sc = ws.cand_scores.view(-1)[: c * K_cand].view(c, K_cand)
        tmax_v = ws.tmax_val.view(-1)[: c * n_tiles].view(c, n_tiles)
        tmax_i = ws.tmax_tok.view(-1)[: c * n_tiles].view(c, n_tiles)

        use_fp8_w_lm = self.lm_head_pack.use_fp8
        lm_bf_arg = ws.dummy_bf16 if use_fp8_w_lm else self.lm_head_bf16
        lm_fp8_arg = self.lm_head_pack.w_fp8_row if use_fp8_w_lm else ws.dummy_bf16
        lm_sc_arg = self.lm_head_pack.scale_1d if use_fp8_w_lm else ws.dummy_f32
        min_ps_eff = min_ps if min_ps is not None else ws.zeros_min_p[:c]
        use_self_attn = cfg.tail_use_self_attn and (self.tail_w_qkv is not None)

        tail_gu_grp128 = bool(do_fp8 and self.tail_w_gu.block_fp8)
        tail_dn_grp128 = bool(do_fp8 and self.tail_down.block_fp8)
        tail_qkv_grp128 = bool(
            do_fp8 and self.tail_w_qkv is not None and self.tail_w_qkv.block_fp8
        )
        tail_o_grp128 = bool(
            do_fp8 and self.tail_pfx_o is not None and self.tail_pfx_o.block_fp8
        )

        def project_tail(s, cur_tok):
            _tail_single_e_prep_fp8_kernel[(c,)](
                cur_tok,
                hn_pre,
                hn_amax,
                self.embed_w,
                self.tail_en_w,
                cat_bf,
                cat_fp8,
                cat_sc,
                cfg.vocab_size,
                s,
                eps,
                B_MAX=B,
                WRITE_FP8=do_fp8,
                D=H,
                GROUP128=tail_gu_grp128,
                num_warps=8,
            )
            gu_t = linear_fp8_or_bf16(
                cat_bf if not do_fp8 else None,
                self.tail_w_gu,
                x_fp8=(cat_fp8 if do_fp8 else None),
                x_scale=(cat_sc if do_fp8 else None),
            )
            if strategy != "stock":
                pt.swiglu(self, gu_t, sw_fp8, sw_sc)
            else:
                _swiglu_bf16_or_fp8_kernel[(c,)](
                    gu_t,
                    sw_bf,
                    sw_fp8,
                    sw_sc,
                    WRITE_FP8=do_fp8,
                    D_FF=cfg.tail_intermediate_size,
                    BLOCK_FF=2048,
                    GROUP128=tail_dn_grp128,
                    num_warps=8,
                )
            sw_delta = linear_fp8_or_bf16(
                sw_bf if not do_fp8 else None,
                self.tail_down,
                x_fp8=(sw_fp8 if do_fp8 else None),
                x_scale=(sw_sc if do_fp8 else None),
            )

            return sw_delta

        strategy = self._tail_path

        stream = self._proposal_stream
        # The anchor token is already known. Its correction can be computed
        # alongside the full LM projection and shortlist. Capture the fork
        # and join in the graph; eager callers stay on their own stream.
        if stream is not None and torch.cuda.is_current_stream_capturing():
            main = torch.cuda.current_stream(self.device)
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                first_delta = project_tail(0, cur_tok)
        else:
            stream = None

        p1_logits = linear_fp8_or_bf16(
            h_raw if not use_fp8_lm else None,
            self._pass1_shard or self.lm_head_pack,
            x_fp8=(xq_2048 if use_fp8_lm else None),
            x_scale=(xq_sc if use_fp8_lm else None),
            scratch_fp8=(None if use_fp8_lm else ws.scratch_fp8),
            scratch_scale=(None if use_fp8_lm else ws.scratch_sc),
        ).view(N_rows, -1)
        p1_cand_ids = pt.shortlist(
            self, p1_logits, K_cand, ws.stage1_vals, ws.stage1_ids
        )

        is_stoch = sampling_mode == "stochastic"
        cand_ids_view = ws.cand_ids_out.view(-1)[: c * B * K_cand].view(c, B, K_cand)
        cand_probs_view = ws.cand_probs_out.view(-1)[: c * B * K_cand].view(
            c, B, K_cand
        )
        if is_stoch:
            cand_ids_view.copy_(p1_cand_ids.transpose(0, 1))

        # --- 4. Pre-Normalized Single-Vocab `E` L2-Resident `CausalTailCorrector` 7-Step Walk ---
        # Both the shortlist and the first correction are needed from here on.
        if stream is not None:
            main.wait_stream(stream)
        for s in range(B):
            hs_slice = h_raw[:, s, :]
            if s == 0 and stream is not None:
                sw_delta = first_delta
            else:
                sw_delta = project_tail(s, cur_tok)

            if use_self_attn:
                assert (
                    self.tail_pfx_norm_w is not None
                    and self.tail_w_qkv is not None
                    and self.tail_pfx_o is not None
                    and self.tail_alibi is not None
                )
                _add_and_rmsnorm_fp8_kernel[(c,)](
                    hs_slice,
                    sw_delta,
                    self.tail_pfx_norm_w,
                    m_buf,
                    mn_bf,
                    mn_fp8,
                    mn_sc,
                    hs_slice.stride(0),
                    sw_delta.stride(0),
                    eps,
                    WRITE_FP8=do_fp8,
                    D=H,
                    GROUP128=tail_qkv_grp128,
                    num_warps=8,
                )
                qkv_t = linear_fp8_or_bf16(
                    mn_bf if not do_fp8 else None,
                    self.tail_w_qkv,
                    x_fp8=(mn_fp8 if do_fp8 else None),
                    x_scale=(mn_sc if do_fp8 else None),
                )
                _pfx7_kv_store_attn_fp8_kernel[(c,)](
                    qkv_t,
                    k_t,
                    v_t,
                    self.tail_alibi,
                    ao_bf,
                    ao_fp8,
                    ao_sc,
                    STEP_S=s,
                    NH=cfg.tail_num_heads,
                    B_MAX=B,
                    HD=H // cfg.tail_num_heads,
                    WRITE_FP8=do_fp8,
                    GROUP128=tail_o_grp128,
                    num_warps=8,
                )
                pfx_delta = linear_fp8_or_bf16(
                    ao_bf if not do_fp8 else None,
                    self.tail_pfx_o,
                    x_fp8=(ao_fp8 if do_fp8 else None),
                    x_scale=(ao_sc if do_fp8 else None),
                )
                x1_arg = m_buf
                x2_arg = pfx_delta
            else:
                x1_arg = hs_slice
                x2_arg = sw_delta

            c_ids_s = p1_cand_ids[s]
            _gather_dot_2d_fp8_or_bf16_kernel[(c, n_tiles)](
                x1_arg,
                x2_arg,
                lm_bf_arg,
                lm_fp8_arg,
                lm_sc_arg,
                c_ids_s,
                c_ids_s,
                cand_sc,
                tmax_v,
                tmax_i,
                cfg.vocab_size,
                K_cand,
                n_tiles,
                x1_arg.stride(0),
                c_ids_s.stride(0),
                c_ids_s.stride(0),
                -1.0e30,
                USE_FP8_W=use_fp8_w_lm,
                HAS_MASK=False,
                WRITE_TILEMAX=(not is_stoch),
                PACKED_VOCAB=(self._vocab_path == "packed"),
                HAS_X2=True,
                D=H,
                BLOCK_K=16,
                BLOCK_D=128,
                num_warps=4,
            )

            if not is_stoch:
                _reduce_tile_argmax_kernel[(c,)](
                    tmax_v,
                    tmax_i,
                    cur_tok,
                    out_toks,
                    s,
                    B_MAX=B,
                    N_TILES=n_tiles,
                    PAD_TILES=pad_tiles,
                    num_warps=1,
                )
            else:
                _cand_topk_topp_sample_kernel[(c,)](
                    cand_sc,
                    c_ids_s,
                    temps,
                    top_ks,
                    top_ps,
                    min_ps_eff,
                    is_greedy_mask,
                    u_rand,
                    cand_probs_view,
                    cur_tok,
                    out_toks,
                    s,
                    B_MAX=B,
                    K_CAND=K_cand,
                    num_warps=8,
                )

        if is_stoch:
            return out_toks, cand_ids_view, cand_probs_view
        return out_toks, p1_cand_ids, None

    def forward(
        self, input_ids, positions, forward_batch, input_embeds=None
    ) -> LogitsProcessorOutput:
        return LogitsProcessorOutput(
            next_token_logits=torch.empty(0, device=input_ids.device)
        )


EntryClass = [Qwen4DSpine2DraftModel]
