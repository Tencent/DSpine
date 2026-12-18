"""Configuration schema for Qwen4-DSpine2 (`CLSM + QSP-Bridge + CausalTailCorrector`) speculative draft."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple


@dataclass(frozen=True)
class Qwen4DSpine2Config:
    hidden_size: int = 2048
    vocab_size: int = 248320
    num_hidden_layers: int = 5
    dense_intermediate_size: int = 6144
    num_proposals: int = 7
    block_size: int = 8
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    target_layer_ids: Tuple[int, ...] = (19, 23, 27, 31, 35)
    qsa_target_layers: Tuple[int, ...] = (23, 27, 31, 35, 39)
    qsa_head_dim: int = 256
    qsa_rotary_dim: int = 64
    qsa_num_heads: int = 16
    qsa_num_kv_heads: int = 2
    qsa_use_qo_adapter: bool = True
    lexval_layers: Tuple[int, ...] = ()
    use_sublayer_conv: bool = True
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    aux_fusion_rank: int = 512
    ctx_slot_rank: int = 512
    # CLSM Target Linear States
    enable_clsm_gdn: bool = True
    gdn_layer_map: Tuple[Optional[int], ...] = (None, None, 34, 34, 38)
    gdn_modes: Tuple[str, ...] = (
        "none",
        "none",
        "readonly",
        "inblock_wy",
        "inblock_wy",
    )
    gdn_use_conv_silu: bool = True
    clsm_use_sink_gate: bool = True
    clsm_gate_base_init: float = 0.15
    # QSP-Bridge
    enable_qsp_bridge: bool = True
    qsp_core_k: int = 8192
    qsp_num_clusters: int = 1024
    qsp_cluster_cap: int = 256
    qsp_top_clusters: int = 2
    qsp_translator_rank: int = 384
    qsp_spine_dim: int = 512
    qsp_num_heads: int = 8
    qsp_enable_dynamic_clusters: bool = True
    qsp_enable_query_steer: bool = True
    qsp_enable_tail_innovation: bool = True
    # Tail Corrector
    tail_mode: str = "causal_dual"
    tail_intermediate_size: int = 2048
    tail_num_heads: int = 16
    # Serving runtime knobs
    k_sel: int = 2048
    w_loc: int = 512
    pass1_topk_cand: int = 1024
    use_fp8_weights: bool = True
    mask_token_id: int = 248077

    @classmethod
    def from_hf_config(cls, hf_config: Any) -> Qwen4DSpine2Config:
        raw = getattr(hf_config, "dspine2_config", None)
        if not isinstance(raw, dict):
            raw = {}
        dflash = getattr(hf_config, "dflash_config", None)
        if not isinstance(dflash, dict):
            dflash = {}

        def _get(key: str, default: Any) -> Any:
            if key in raw and raw[key] is not None:
                return raw[key]
            val = getattr(hf_config, key, None)
            return default if val is None else val

        num_proposals = int(_get("num_proposals", 7))
        block_size = int(_get("block_size", num_proposals + 1))
        if block_size != num_proposals + 1:
            num_proposals = block_size - 1

        gdn_map_raw = _get("gdn_layer_map", [None, None, 34, 34, 38])
        gdn_layer_map = tuple(None if x is None else int(x) for x in gdn_map_raw)

        return cls(
            hidden_size=int(_get("hidden_size", 2048)),
            vocab_size=int(_get("vocab_size", 248320)),
            num_hidden_layers=int(_get("num_hidden_layers", 5)),
            dense_intermediate_size=int(
                _get("intermediate_size", _get("dense_intermediate_size", 6144))
            ),
            num_proposals=num_proposals,
            block_size=block_size,
            rms_norm_eps=float(_get("rms_norm_eps", 1e-6)),
            rope_theta=float(_get("rope_theta", 10_000_000.0)),
            target_layer_ids=tuple(
                int(x)
                for x in _get(
                    "target_layer_ids",
                    dflash.get("target_layer_ids", [19, 23, 27, 31, 35]),
                )
            ),
            qsa_target_layers=tuple(
                int(x) for x in _get("qsa_target_layers", [23, 27, 31, 35, 39])
            ),
            qsa_head_dim=int(_get("qsa_head_dim", 256)),
            qsa_rotary_dim=int(_get("qsa_rotary_dim", 64)),
            qsa_num_heads=int(_get("qsa_num_heads", 16)),
            qsa_num_kv_heads=int(_get("qsa_num_kv_heads", 2)),
            qsa_use_qo_adapter=bool(_get("qsa_use_qo_adapter", True)),
            lexval_layers=tuple(int(x) for x in _get("lexval_layers", [])),
            use_sublayer_conv=bool(_get("use_sublayer_conv", True)),
            conv_kernel_size=int(_get("conv_kernel_size", 2)),
            conv_group_size=int(_get("conv_group_size", 16)),
            aux_fusion_rank=int(_get("aux_fusion_rank", 512)),
            ctx_slot_rank=int(_get("ctx_slot_rank", 512)),
            enable_clsm_gdn=bool(_get("enable_clsm_gdn", True)),
            gdn_layer_map=gdn_layer_map,
            gdn_modes=tuple(
                str(x)
                for x in _get(
                    "gdn_modes",
                    ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
                )
            ),
            gdn_use_conv_silu=bool(_get("gdn_use_conv_silu", True)),
            clsm_use_sink_gate=bool(_get("clsm_use_sink_gate", True)),
            clsm_gate_base_init=float(_get("clsm_gate_base_init", 0.15)),
            enable_qsp_bridge=bool(_get("enable_qsp_bridge", True)),
            qsp_core_k=int(_get("qsp_core_k", 8192)),
            qsp_num_clusters=int(_get("qsp_num_clusters", 1024)),
            qsp_cluster_cap=int(_get("qsp_cluster_cap", 256)),
            qsp_top_clusters=int(_get("qsp_top_clusters", 2)),
            qsp_translator_rank=int(_get("qsp_translator_rank", 384)),
            qsp_spine_dim=int(_get("qsp_spine_dim", 512)),
            qsp_num_heads=int(_get("qsp_num_heads", 8)),
            qsp_enable_dynamic_clusters=bool(_get("qsp_enable_dynamic_clusters", True)),
            qsp_enable_query_steer=bool(_get("qsp_enable_query_steer", True)),
            qsp_enable_tail_innovation=bool(_get("qsp_enable_tail_innovation", True)),
            tail_mode=str(_get("tail_mode", "causal_dual")),
            tail_intermediate_size=int(_get("tail_intermediate_size", 2048)),
            tail_num_heads=int(_get("tail_num_heads", 16)),
            k_sel=int(_get("k_sel", 2048)),
            w_loc=int(_get("w_loc", 512)),
            pass1_topk_cand=int(_get("pass1_topk_cand", 1024)),
            use_fp8_weights=bool(_get("use_fp8_weights", True)),
            mask_token_id=int(dflash.get("mask_token_id", 248077)),
        )

    @property
    def required_qsa_layers(self) -> Tuple[int, ...]:
        return tuple(sorted(set(self.qsa_target_layers)))

    @property
    def required_gdn_layers(self) -> Tuple[int, ...]:
        if not self.enable_clsm_gdn:
            return ()
        return tuple(
            sorted(
                {
                    int(lid)
                    for lid, mode in zip(self.gdn_layer_map, self.gdn_modes)
                    if lid is not None and mode in ("readonly", "inblock_wy")
                }
            )
        )


def is_qwen4_dspine2_draft_config(draft_hf_config: Any) -> bool:
    if draft_hf_config is None:
        return False
    if isinstance(draft_hf_config, dict):
        archs = draft_hf_config.get("architectures") or []
        return "Qwen4DSpine2DraftModel" in archs or isinstance(
            draft_hf_config.get("dspine2_config"), dict
        )
    archs = getattr(draft_hf_config, "architectures", None) or []
    return "Qwen4DSpine2DraftModel" in archs or isinstance(
        getattr(draft_hf_config, "dspine2_config", None), dict
    )


def server_args_uses_qwen4_dspine2(server_args: Any) -> bool:
    if server_args is None:
        return False
    try:
        from sglang.srt.arg_groups.overrides import resolved_view

        cfg = resolved_view(server_args)
    except Exception:
        cfg = server_args
    draft_path = getattr(cfg, "speculative_draft_model_path", None)
    if not draft_path:
        return False
    cfg_file = Path(str(draft_path)) / "config.json"
    if cfg_file.is_file():
        try:
            return is_qwen4_dspine2_draft_config(
                json.loads(cfg_file.read_text(encoding="utf-8"))
            )
        except Exception:
            pass
    try:
        try:
            from sglang.srt.hf_transformers import get_config
        except ImportError:
            from sglang.srt.hf_transformers_utils import get_config

        d_cfg = get_config(
            draft_path,
            trust_remote_code=bool(getattr(cfg, "trust_remote_code", False)),
        )
        return is_qwen4_dspine2_draft_config(d_cfg)
    except Exception:
        return False


_QWEN4_ALIASES_REGISTERED = False
_QWEN4_ALIAS_MODEL_TYPES = ("qwen4_moe", "qwen4")
_QWEN4_ARCH_ALIASES = {
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4ForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
}


def normalize_qwen4_target_config_dict(config_dict: dict) -> Optional[dict]:
    from sglang.srt.configs.qwen4_exp import (
        Qwen4ExpConfig,
        Qwen4ExpTextConfig,
        Qwen4ExpVisionConfig,
    )

    model_type = config_dict.get("model_type")
    if model_type not in _QWEN4_ALIAS_MODEL_TYPES:
        return None
    normalized = copy.deepcopy(config_dict)
    normalized["model_type"] = Qwen4ExpConfig.model_type
    normalized["architectures"] = [
        _QWEN4_ARCH_ALIASES.get(arch, arch)
        for arch in (normalized.get("architectures") or [])
    ]
    text_config = normalized.get("text_config")
    if isinstance(text_config, dict):
        text_config["model_type"] = Qwen4ExpTextConfig.model_type
    else:
        text_config = normalized
    if model_type == "qwen4" and not text_config.get("num_experts"):
        text_config["num_experts"] = None
    vision_config = normalized.get("vision_config")
    if isinstance(vision_config, dict):
        vision_config["model_type"] = Qwen4ExpVisionConfig.model_type
    return normalized


def register_qwen4_config_aliases() -> None:
    """Register `qwen4_moe` / `qwen4` AutoConfig aliases on SGLang 1.0.0."""
    global _QWEN4_ALIASES_REGISTERED
    if _QWEN4_ALIASES_REGISTERED:
        return
    _QWEN4_ALIASES_REGISTERED = True
    try:
        from sglang.srt.configs import qwen4_exp as sgl_qwen4_cfg
        from transformers import AutoConfig
    except ImportError:
        return
    if hasattr(sgl_qwen4_cfg, "Qwen4MoeConfig"):
        return

    Qwen4ExpConfig = sgl_qwen4_cfg.Qwen4ExpConfig
    orig_from_dict = Qwen4ExpConfig.from_dict.__func__

    @classmethod
    def _from_dict_with_aliases(cls, config_dict, **kwargs):
        if isinstance(config_dict, dict):
            alias_type = config_dict.get("model_type")
            if alias_type is None and cls.model_type in _QWEN4_ALIAS_MODEL_TYPES:
                alias_type = cls.model_type
            if alias_type in _QWEN4_ALIAS_MODEL_TYPES:
                normalized = normalize_qwen4_target_config_dict(
                    {**config_dict, "model_type": alias_type}
                )
                if normalized is not None:
                    return orig_from_dict(Qwen4ExpConfig, normalized, **kwargs)
        return orig_from_dict(cls, config_dict, **kwargs)

    Qwen4ExpConfig.from_dict = _from_dict_with_aliases

    class Qwen4MoeConfig(Qwen4ExpConfig):
        model_type = "qwen4_moe"

    class Qwen4Config(Qwen4ExpConfig):
        model_type = "qwen4"

    for alias_cls in (Qwen4MoeConfig, Qwen4Config):
        try:
            AutoConfig.register(alias_cls.model_type, alias_cls)
        except ValueError:
            pass
