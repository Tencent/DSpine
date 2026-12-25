"""Configuration schema and architecture detection for GLM-5.3-Flash DSpine2."""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

GLM53_DSPINE2_ARCH = "Glm53DSpine2DraftModel"
GLM53_DSPINE2_CONFIG_TAG = "glm53_dspine2"
GLM53_SUPPORTED_TP_SIZES = (1, 2, 4, 8, 16)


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


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("", "auto"):
        return default
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    return default


@dataclass(frozen=True)
class Glm53DSpine2Config:
    hidden_size: int = 4096
    vocab_size: int = 154880
    num_hidden_layers: int = 5
    dense_intermediate_size: int = 12288
    num_proposals: int = 7
    block_size: int = 8
    ckpt_block_size: int = 8
    rms_norm_eps: float = 1e-5
    target_layer_ids: Tuple[int, ...] = (5, 14, 24, 33, 42)
    dsa_target_layers: Tuple[int, ...] = (27, 31, 35, 39, 43)
    dsa_num_heads: int = 64
    dsa_q_lora_rank: int = 1536
    dsa_kv_lora_rank: int = 512
    dsa_qk_nope_head_dim: int = 256
    dsa_v_head_dim: int = 256
    use_sublayer_conv: bool = True
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    aux_fusion_rank: int = 512
    ctx_slot_rank: int = 512
    use_per_layer_ctx_inject: bool = True
    # Pillar 1: Channel-Wise CLSM-KDA Target Linear States + Scalar Sink Gate
    enable_clsm_kda: bool = True
    kda_layer_map: Tuple[Optional[int], ...] = (None, None, None, 42, 44)
    kda_modes: Tuple[str, ...] = ("none", "none", "none", "inblock_wy", "inblock_wy")
    kda_num_heads: int = 64
    kda_head_dim: int = 128
    kda_conv_kernel: int = 4
    kda_lower_bound: float = -5.0
    kda_use_conv_silu: bool = True
    clsm_gate_mode: str = "scalar_sink"
    clsm_gate_base_init: float = 0.15
    # Pillar 2: Pre-MLP 2-Hop Minimal Top-16 Sharp Soft-Token Spine
    enable_qsp_bridge: bool = True
    qsp_core_k: int = 8192
    qsp_top_m: int = 16
    qsp_inject_pos: str = "pre_mlp"
    qsp_hop_layers: Tuple[int, ...] = (3, 4)
    qsp_translator_rank: int = 512
    qsp_spine_dim: int = 512
    qsp_num_heads: int = 8
    qsp_minimal_spine: bool = True
    # Pillar 3: Single-Vocab `E` 1-Hop SwiGLU Tail Corrector
    tail_mode: str = "causal_dual"
    tail_intermediate_size: int = 4096
    tail_num_heads: int = 16
    tail_use_self_attn: bool = False
    tail_use_lm_head_emb: bool = False
    # Serving & quantization runtime knobs
    k_sel: int = 2048
    w_loc: int = 512
    pass1_topk_cand: int = 1024
    use_fp8_weights: bool = True
    quant_recipe: str = "fp8"
    mxfp4_tail: bool = False
    tp_shard_mlp: bool = True
    tp_shard_lm_head: bool = True
    bf16_tp_comm: bool = True
    mask_token_id: int = 154856

    def with_active_block_size(self, active_block_size: int) -> Glm53DSpine2Config:
        """Return a config cropped online to `active_block_size` (`2 <= K <= ckpt_block_size`)."""
        k = int(active_block_size)
        if k < 2:
            raise ValueError(
                f"GLM-5.3 DSpine2 requires block_size >= 2, got {active_block_size}."
            )
        if k > self.ckpt_block_size:
            raise ValueError(
                f"Requested --speculative-num-draft-tokens={k} exceeds checkpoint "
                f"block_size={self.ckpt_block_size} (online causal cropping supports 2 <= K <= {self.ckpt_block_size})."
            )
        if k == self.block_size and self.num_proposals == k - 1:
            return self
        return dataclasses.replace(self, block_size=k, num_proposals=k - 1)

    @classmethod
    def from_hf_config(cls, hf_config: Any) -> Glm53DSpine2Config:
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
        qcfg = _raw_field(hf_config, "dspine2_quantization_config", None)
        if not isinstance(qcfg, dict):
            qcfg = {}

        def _get(key: str, default: Any) -> Any:
            if key in raw and raw[key] is not None:
                return raw[key]
            v = _raw_field(text_cfg, key, None)
            if v is not None:
                return v
            v = _raw_field(hf_config, key, None)
            return default if v is None else v

        num_proposals = int(_get("num_proposals", 7))
        block_size = int(_get("block_size", num_proposals + 1))
        if block_size < 2:
            raise ValueError(f"block_size must be >= 2, got {block_size}.")
        if block_size != num_proposals + 1:
            num_proposals = block_size - 1
        ckpt_block_size = int(_get("ckpt_block_size", block_size))
        if ckpt_block_size < block_size:
            ckpt_block_size = block_size

        num_hidden_layers = int(_get("num_hidden_layers", 5))
        kda_map_raw = _get("kda_layer_map", [None, None, None, 42, 44])
        kda_layer_map = tuple(None if x is None else int(x) for x in kda_map_raw)
        inject_pos = str(_get("qsp_inject_pos", "pre_mlp"))
        default_hops = (
            [3, 4]
            if (inject_pos == "pre_mlp" and num_hidden_layers == 5)
            else (
                list(range(1, num_hidden_layers))
                if inject_pos == "pre_mlp"
                else list(range(0, max(0, num_hidden_layers - 1)))
            )
        )
        hop_layers_raw = _get("qsp_hop_layers", default_hops)

        raw_cand_k = int(_get("pass1_topk_cand", 1024))
        env_cand_k = os.environ.get("SGLANG_DSPINE2_TOPK_CAND", "").strip()
        pass1_topk_cand = int(env_cand_k) if env_cand_k else raw_cand_k

        raw_k_sel = int(_get("k_sel", 2048))
        env_k_sel = os.environ.get("SGLANG_DSPINE2_K_SEL", "").strip()
        k_sel = min(raw_k_sel, int(env_k_sel)) if env_k_sel else raw_k_sel

        quant_recipe = str(
            qcfg.get("recipe", _get("quant_recipe", "fp8"))
        ).strip().lower()
        mxfp4_tail = bool(qcfg.get("mxfp4_tail", _get("mxfp4_tail", False)))
        use_fp8_weights = _env_bool(
            "SGLANG_DSPINE2_USE_FP8", bool(_get("use_fp8_weights", True))
        )
        tp_shard_mlp = _env_bool(
            "SGLANG_DSPINE2_TP_SHARD_MLP", bool(_get("tp_shard_mlp", True))
        )
        tp_shard_lm_head = _env_bool(
            "SGLANG_DSPINE2_TP_SHARD_LM_HEAD", bool(_get("tp_shard_lm_head", True))
        )
        bf16_tp_comm = _env_bool(
            "SGLANG_DSPINE2_BF16_COMM", bool(_get("bf16_tp_comm", True))
        )

        return cls(
            hidden_size=int(_get("hidden_size", 4096)),
            vocab_size=int(_get("vocab_size", 154880)),
            num_hidden_layers=num_hidden_layers,
            dense_intermediate_size=int(
                _get("intermediate_size", _get("dense_intermediate_size", 12288))
            ),
            num_proposals=num_proposals,
            block_size=block_size,
            ckpt_block_size=ckpt_block_size,
            rms_norm_eps=float(_get("rms_norm_eps", 1e-5)),
            target_layer_ids=tuple(
                int(x)
                for x in _get(
                    "target_layer_ids",
                    dflash.get("target_layer_ids", [5, 14, 24, 33, 42]),
                )
            ),
            dsa_target_layers=tuple(
                int(x) for x in _get("dsa_target_layers", [27, 31, 35, 39, 43])
            ),
            dsa_num_heads=int(_get("dsa_num_heads", 64)),
            dsa_q_lora_rank=int(_get("dsa_q_lora_rank", 1536)),
            dsa_kv_lora_rank=int(_get("dsa_kv_lora_rank", 512)),
            dsa_qk_nope_head_dim=int(_get("dsa_qk_nope_head_dim", 256)),
            dsa_v_head_dim=int(_get("dsa_v_head_dim", 256)),
            use_sublayer_conv=bool(_get("use_sublayer_conv", True)),
            conv_kernel_size=int(_get("conv_kernel_size", 2)),
            conv_group_size=int(_get("conv_group_size", 16)),
            aux_fusion_rank=int(_get("aux_fusion_rank", 512)),
            ctx_slot_rank=int(_get("ctx_slot_rank", 512)),
            use_per_layer_ctx_inject=bool(_get("use_per_layer_ctx_inject", True)),
            enable_clsm_kda=bool(_get("enable_clsm_kda", True)),
            kda_layer_map=kda_layer_map,
            kda_modes=tuple(
                str(x)
                for x in _get(
                    "kda_modes",
                    ["none", "none", "none", "inblock_wy", "inblock_wy"],
                )
            ),
            kda_num_heads=int(_get("kda_num_heads", 64)),
            kda_head_dim=int(_get("kda_head_dim", 128)),
            kda_conv_kernel=int(_get("kda_conv_kernel", 4)),
            kda_lower_bound=float(_get("kda_lower_bound", -5.0)),
            kda_use_conv_silu=bool(_get("kda_use_conv_silu", True)),
            clsm_gate_mode=str(_get("clsm_gate_mode", "scalar_sink")),
            clsm_gate_base_init=float(_get("clsm_gate_base_init", 0.15)),
            enable_qsp_bridge=bool(_get("enable_qsp_bridge", True)),
            qsp_core_k=int(_get("qsp_core_k", 8192)),
            qsp_top_m=int(_get("qsp_top_m", 16)),
            qsp_inject_pos=inject_pos,
            qsp_hop_layers=tuple(int(x) for x in hop_layers_raw),
            qsp_translator_rank=int(_get("qsp_translator_rank", 512)),
            qsp_spine_dim=int(_get("qsp_spine_dim", 512)),
            qsp_num_heads=int(_get("qsp_num_heads", 8)),
            qsp_minimal_spine=bool(_get("qsp_minimal_spine", True)),
            tail_mode=str(_get("tail_mode", "causal_dual")),
            tail_intermediate_size=int(_get("tail_intermediate_size", 4096)),
            tail_num_heads=int(_get("tail_num_heads", 16)),
            tail_use_self_attn=bool(_get("tail_use_self_attn", False)),
            tail_use_lm_head_emb=bool(_get("tail_use_lm_head_emb", False)),
            k_sel=k_sel,
            w_loc=int(_get("w_loc", 512)),
            pass1_topk_cand=pass1_topk_cand,
            use_fp8_weights=use_fp8_weights,
            quant_recipe=quant_recipe,
            mxfp4_tail=mxfp4_tail,
            tp_shard_mlp=tp_shard_mlp,
            tp_shard_lm_head=tp_shard_lm_head,
            bf16_tp_comm=bf16_tp_comm,
            mask_token_id=int(
                dflash.get("mask_token_id", _get("mask_token_id", 154856))
            ),
        )

    @property
    def required_dsa_layers(self) -> Tuple[int, ...]:
        return tuple(sorted(set(self.dsa_target_layers)))

    @property
    def required_kda_layers(self) -> Tuple[int, ...]:
        if not self.enable_clsm_kda:
            return ()
        return tuple(
            sorted(
                {
                    int(lid)
                    for lid, mode in zip(self.kda_layer_map, self.kda_modes)
                    if lid is not None and mode in ("readonly", "inblock_wy")
                }
            )
        )


def is_glm53_dspine2_draft_config(draft_hf_config: Any) -> bool:
    if draft_hf_config is None:
        return False
    text_cfg = _get_text_subconfig(draft_hf_config)
    archs = _raw_field(draft_hf_config, "architectures", None) or []
    if GLM53_DSPINE2_ARCH in archs:
        return True
    if "Qwen4DSpine2DraftModel" in archs or "DeepseekV4DSpine2DraftModel" in archs:
        return False
    dspine2_cfg = _raw_field(draft_hf_config, "dspine2_config", None)
    if not isinstance(dspine2_cfg, dict):
        dspine2_cfg = _raw_field(text_cfg, "dspine2_config", None)
    if isinstance(dspine2_cfg, dict):
        arch_tag = str(dspine2_cfg.get("arch", "")).lower()
        if arch_tag in (GLM53_DSPINE2_CONFIG_TAG, "glm53", "glm5_next"):
            return True
        if arch_tag.startswith("deepseek_v4") or arch_tag.startswith("qwen4"):
            return False
        if "dsa_target_layers" in dspine2_cfg or "kda_layer_map" in dspine2_cfg:
            return True
    model_type = str(
        _raw_field(
            draft_hf_config,
            "model_type",
            _raw_field(text_cfg, "model_type", ""),
        )
    ).lower()
    if model_type in ("glm5_next", "glm5_next_text") and isinstance(dspine2_cfg, dict):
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


def server_args_uses_glm53_dspine2(server_args: Any) -> bool:
    d_cfg = _load_draft_hf_config_from_server_args(server_args)
    return is_glm53_dspine2_draft_config(d_cfg)


_GLM53_ALIASES_REGISTERED = False


def register_glm53_config_aliases() -> None:
    """Register `Glm53DSpine2DraftModel` in SGLang 1.0.0 architecture tables if present."""
    global _GLM53_ALIASES_REGISTERED
    if _GLM53_ALIASES_REGISTERED:
        return
    try:
        from sglang.srt.configs import model_config as sgl_model_config

        disabled_archs = getattr(
            sgl_model_config, "piecewise_cuda_graph_disabled_model_archs", None
        )
        if (
            isinstance(disabled_archs, list)
            and GLM53_DSPINE2_ARCH not in disabled_archs
        ):
            disabled_archs.append(GLM53_DSPINE2_ARCH)
    except Exception:
        pass
    _GLM53_ALIASES_REGISTERED = True
