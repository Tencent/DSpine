"""Configuration schema and architecture detection for DeepSeek-V4.1 DSpine2."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

DEEPSEEK_V4_DSPINE2_ARCH = "DeepseekV4DSpine2DraftModel"
DEEPSEEK_V4_DSPINE2_CONFIG_TAG = "deepseek_v4_dspine2"
DEEPSEEK_V4_SUPPORTED_TP_SIZES = (1, 2, 4, 8)


def _get_text_subconfig(hf_config: Any) -> Any:
    if hf_config is None:
        return None
    if isinstance(hf_config, dict):
        sub = hf_config.get("text_config")
        return sub if isinstance(sub, dict) else hf_config
    sub = getattr(hf_config, "text_config", None)
    return sub if sub is not None else hf_config


def _raw_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        val = obj.get(key, None)
    else:
        val = getattr(obj, key, None)
    return default if val is None else val


@dataclass(frozen=True)
class DeepseekV4DSpine2Config:
    hidden_size: int = 5120
    vocab_size: int = 129280
    num_stages: int = 3
    block_size: int = 8
    gamma: int = 8
    verify_num_draft_tokens: int = 9
    sample_from_anchor: bool = True
    rms_norm_eps: float = 1e-20
    bridge_rms_norm_eps: float = 1e-6
    # Pillar 1: Zero-KV Shared Target MLA + Hybrid Own-SWA
    target_layer_ids: Tuple[int, ...] = (21, 37, 38, 39)
    window_kv_layers: Tuple[int, ...] = (37, 38, 39)
    global_kv_layer: int = 20
    multi_index: str = "union_l32_l36"
    sliding_window: int = 128
    sparse_topk: int = 768
    block_attention_mode: str = "causal"
    hybrid_swa: str = "residual"
    mtp_fusion: str = "slot0"
    aux_hidden_fusion: bool = True
    aux_fusion_rank: int = 1024
    slot_embed_only: bool = True
    ctx_slot_init: bool = True
    ctx_slot_rank: int = 512
    # Pillar 2: Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine
    qsp_num_hops: int = 2
    qsp_hop_stages: Tuple[int, ...] = (1, 2)
    qsp_core_k: int = 8192
    qsp_top_m: int = 16
    qsp_translator_rank: int = 512
    qsp_spine_dim: int = 512
    qsp_spine_heads: int = 8
    protect_slot0: bool = True
    # Pillar 3: Single-Vocab E 1-Hop SwiGLU Tail Corrector
    tail_intermediate_size: int = 5120
    tail_protect_slot0: bool = True
    pass1_topk_cand: int = 1024
    # Quantization & runtime knobs
    fp8_expert_stages: Tuple[int, ...] = ()
    use_fp8_fast_kernels: bool = True
    mask_token_id: int = 128815

    @property
    def causal_block(self) -> bool:
        return self.block_attention_mode.lower() == "causal"

    @classmethod
    def from_hf_config(cls, hf_config: Any) -> DeepseekV4DSpine2Config:
        text_cfg = _get_text_subconfig(hf_config)
        raw = _raw_field(hf_config, "dspine2_config", None)
        if not isinstance(raw, dict):
            raw = _raw_field(text_cfg, "dspine2_config", None)
        if not isinstance(raw, dict):
            raw = {}
        dflash = _raw_field(hf_config, "dflash_config", None)
        if not isinstance(dflash, dict):
            dflash = _raw_field(text_cfg, "dflash_config", None)
        if not isinstance(dflash, dict):
            dflash = {}

        def _get(key: str, default: Any, *aliases: str) -> Any:
            for k in (key, *aliases):
                if k in raw and raw[k] is not None:
                    return raw[k]
            for k in (key, *aliases):
                if k in dflash and dflash[k] is not None:
                    return dflash[k]
            for k in (key, *aliases):
                v = _raw_field(text_cfg, k, None)
                if v is not None:
                    return v
                v = _raw_field(hf_config, k, None)
                if v is not None:
                    return v
            return default

        block_size = int(_get("block_size", 8, "dspark_block_size"))
        gamma = int(_get("gamma", block_size))
        sample_from_anchor = bool(_get("sample_from_anchor", True))
        verify_num_draft_tokens = gamma + 1
        num_stages = int(_get("num_stages", 3, "num_nextn_predict_layers"))

        raw_sp_k = int(_get("sparse_topk", 768))
        env_sp_k = os.environ.get("SGLANG_DSPINE2_SPARSE_TOPK", "").strip()
        if env_sp_k:
            sparse_topk = min(raw_sp_k, int(env_sp_k))
        else:
            sparse_topk = raw_sp_k

        raw_cand_k = int(_get("pass1_topk_cand", 1024, "dspine_head_topk"))
        env_cand_k = os.environ.get("SGLANG_DSPINE2_TOPK_CAND", "").strip()
        if env_cand_k:
            pass1_topk_cand = int(env_cand_k)
        else:
            pass1_topk_cand = raw_cand_k

        hop_stages_raw = _get("qsp_hop_stages", [1, 2])
        qsp_hop_stages = tuple(int(x) for x in hop_stages_raw)
        qsp_num_hops = int(_get("qsp_num_hops", len(qsp_hop_stages)))

        fp8_stages_raw = _get("fp8_expert_stages", [], "dspine_fp8_expert_stages")
        fp8_expert_stages = tuple(sorted(int(x) for x in fp8_stages_raw))

        return cls(
            hidden_size=int(_get("hidden_size", 5120)),
            vocab_size=int(_get("vocab_size", 129280)),
            num_stages=num_stages,
            block_size=block_size,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            sample_from_anchor=sample_from_anchor,
            rms_norm_eps=float(_get("rms_norm_eps", 1e-20)),
            bridge_rms_norm_eps=float(_get("bridge_rms_norm_eps", 1e-6)),
            target_layer_ids=tuple(
                int(x) for x in _get("target_layer_ids", [21, 37, 38, 39])
            ),
            window_kv_layers=tuple(
                int(x) for x in _get("window_kv_layers", [37, 38, 39])
            ),
            global_kv_layer=int(_get("global_kv_layer", 20)),
            multi_index=str(
                _get("multi_index", "union_l32_l36", "dspine_multi_index")
            ).lower(),
            sliding_window=int(_get("sliding_window", 128, "window_size")),
            sparse_topk=sparse_topk,
            block_attention_mode=str(
                _get("block_attention_mode", "causal")
            ).lower(),
            hybrid_swa=str(_get("hybrid_swa", "residual", "dspine_hybrid_swa")).lower(),
            mtp_fusion=str(_get("mtp_fusion", "slot0")).lower(),
            aux_hidden_fusion=bool(
                _get("aux_hidden_fusion", True, "dspine_aux_hidden_fusion")
            ),
            aux_fusion_rank=int(_get("aux_fusion_rank", 1024)),
            slot_embed_only=bool(
                _get("slot_embed_only", True, "dspine_slot_embed_only")
            ),
            ctx_slot_init=bool(_get("ctx_slot_init", True, "dspine_ctx_slot_init")),
            ctx_slot_rank=int(_get("ctx_slot_rank", 512, "dspine_ctx_slot_rank")),
            qsp_num_hops=qsp_num_hops,
            qsp_hop_stages=qsp_hop_stages,
            qsp_core_k=int(_get("qsp_core_k", 8192)),
            qsp_top_m=int(_get("qsp_top_m", 16)),
            qsp_translator_rank=int(_get("qsp_translator_rank", 512)),
            qsp_spine_dim=int(_get("qsp_spine_dim", 512)),
            qsp_spine_heads=int(_get("qsp_spine_heads", 8)),
            protect_slot0=bool(_get("protect_slot0", True)),
            tail_intermediate_size=int(_get("tail_intermediate_size", 5120)),
            tail_protect_slot0=bool(_get("tail_protect_slot0", True)),
            pass1_topk_cand=pass1_topk_cand,
            fp8_expert_stages=fp8_expert_stages,
            use_fp8_fast_kernels=bool(_get("use_fp8_fast_kernels", True)),
            mask_token_id=int(_get("mask_token_id", 128815, "dspark_noise_token_id")),
        )


def is_deepseek_v4_dspine2_draft_config(draft_hf_config: Any) -> bool:
    if draft_hf_config is None:
        return False
    text_cfg = _get_text_subconfig(draft_hf_config)
    archs = _raw_field(draft_hf_config, "architectures", None) or []
    if DEEPSEEK_V4_DSPINE2_ARCH in archs:
        return True
    if "Qwen4DSpine2DraftModel" in archs or "Glm53DSpine2DraftModel" in archs:
        return False
    dspine2_cfg = _raw_field(draft_hf_config, "dspine2_config", None)
    if not isinstance(dspine2_cfg, dict):
        dspine2_cfg = _raw_field(text_cfg, "dspine2_config", None)
    if isinstance(dspine2_cfg, dict):
        arch_tag = str(dspine2_cfg.get("arch", "")).lower()
        if arch_tag in (DEEPSEEK_V4_DSPINE2_CONFIG_TAG, "deepseek_v4"):
            return True
    model_type = str(
        _raw_field(
            draft_hf_config,
            "model_type",
            _raw_field(text_cfg, "model_type", ""),
        )
    ).lower()
    if model_type in ("deepseek_v4", "deepseek_v41") and isinstance(dspine2_cfg, dict):
        return True
    return False


def _load_draft_hf_config_from_server_args(server_args: Any) -> Optional[Any]:
    if server_args is None:
        return None
    try:
        from sglang.srt.arg_groups.overrides import resolved_view

        cfg = resolved_view(server_args)
    except Exception:
        cfg = server_args
    draft_path = getattr(cfg, "speculative_draft_model_path", None)
    if not draft_path:
        return None
    cfg_file = Path(str(draft_path)) / "config.json"
    if cfg_file.is_file():
        try:
            return json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    try:
        try:
            from sglang.srt.hf_transformers import get_config
        except ImportError:
            from sglang.srt.hf_transformers_utils import get_config

        return get_config(
            draft_path,
            trust_remote_code=bool(getattr(cfg, "trust_remote_code", False)),
            revision=getattr(cfg, "speculative_draft_model_revision", None),
        )
    except Exception:
        return None


def server_args_uses_deepseek_v4_dspine2(server_args: Any) -> bool:
    d_cfg = _load_draft_hf_config_from_server_args(server_args)
    return is_deepseek_v4_dspine2_draft_config(d_cfg)


_DSV4_ALIASES_REGISTERED = False


def register_deepseek_v4_config_aliases() -> None:
    """Register DeepseekV4DSpine2DraftModel in SGLang 1.0.0 architecture tables."""
    global _DSV4_ALIASES_REGISTERED
    if _DSV4_ALIASES_REGISTERED:
        return
    try:
        from sglang.srt.configs import model_config as sgl_model_config

        disabled_archs = getattr(
            sgl_model_config, "piecewise_cuda_graph_disabled_model_archs", None
        )
        if (
            isinstance(disabled_archs, list)
            and DEEPSEEK_V4_DSPINE2_ARCH not in disabled_archs
        ):
            disabled_archs.append(DEEPSEEK_V4_DSPINE2_ARCH)
    except Exception:
        pass
    try:
        from sglang.srt.layers.cp import cp_decode_attn_tp

        cp_archs = getattr(cp_decode_attn_tp, "_CP_DECODE_ATTN_TP_ARCHS", None)
        if isinstance(cp_archs, set):
            cp_archs.add(DEEPSEEK_V4_DSPINE2_ARCH)
    except Exception:
        pass
    _DSV4_ALIASES_REGISTERED = True
