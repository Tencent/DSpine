"""Configuration schema for Qwen4-DSpine2 (`Static-Gated CLSM + Pre-MLP Top-16 Spine + Single-E Tail`)."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Tuple


def reject_legacy_features(raw: Mapping[str, Any]) -> None:
    """Both checkpoint layouts use version 2. Check the features before loading."""
    for key in (
        "clsm_use_sink_gate",
        "qsp_enable_dynamic_clusters",
        "qsp_enable_query_steer",
        "qsp_enable_tail_innovation",
    ):
        if raw.get(key):
            raise ValueError(
                f"Legacy feature {key} is unsupported by Qwen4 DSpine2. "
                "Use the matching plugin revision or a current DSpine2 checkpoint."
            )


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
    use_per_layer_ctx_inject: bool = True
    # Pillar 1: Static-Gated CLSM Target Linear States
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
    clsm_gate_mode: str = "static"
    clsm_gate_base_init: float = 0.15
    # Pillar 2: Pre-MLP 2-Hop Minimal Top-16 Sharp Soft-Token Spine
    enable_qsp_bridge: bool = True
    qsp_core_k: int = 8192
    qsp_top_m: int = 16
    qsp_inject_pos: str = "pre_mlp"
    qsp_hop_layers: Tuple[int, ...] = (3, 4)
    qsp_translator_rank: int = 384
    qsp_spine_dim: int = 512
    qsp_num_heads: int = 8
    qsp_minimal_spine: bool = True
    # Pillar 3: Single-Vocab `E` 1-Hop SwiGLU Tail Corrector
    tail_mode: str = "causal_dual"
    tail_intermediate_size: int = 4096
    tail_num_heads: int = 16
    tail_use_self_attn: bool = False
    tail_use_lm_head_emb: bool = False
    # Serving runtime knobs
    k_sel: int = 2048
    w_loc: int = 512
    pass1_topk_cand: int = 1024
    use_fp8_weights: bool = True
    mask_token_id: int = 248077

    @classmethod
    def from_hf_config(cls, hf_config: Any) -> Qwen4DSpine2Config:
        if isinstance(hf_config, dict):
            hf_config = SimpleNamespace(**hf_config)
        raw = getattr(hf_config, "dspine2_config", None)
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("Expected a dictionary for dspine2_config")
        reject_legacy_features(raw)
        if raw.get("version", 2) != 2:
            raise ValueError("Unsupported dspine2_config version")
        for field in fields(cls):
            if isinstance(field.default, bool) and field.name in raw:
                if not isinstance(raw[field.name], bool):
                    raise ValueError(
                        f"Expected a boolean for dspine2_config.{field.name}"
                    )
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
        if (block_size, num_proposals) != (8, 7):
            raise ValueError("Qwen4-DSpine2 requires block_size=8 and num_proposals=7")

        num_hidden_layers = int(_get("num_hidden_layers", 5))
        gdn_map_raw = _get("gdn_layer_map", [None, None, 34, 34, 38])
        gdn_layer_map = tuple(None if x is None else int(x) for x in gdn_map_raw)
        inject_pos = str(_get("qsp_inject_pos", "pre_mlp"))
        hop_layers_raw = _get("qsp_hop_layers", [3, 4])

        config = cls(
            hidden_size=int(_get("hidden_size", 2048)),
            vocab_size=int(_get("vocab_size", 248320)),
            num_hidden_layers=num_hidden_layers,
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
            use_per_layer_ctx_inject=bool(_get("use_per_layer_ctx_inject", True)),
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
            clsm_gate_mode=str(_get("clsm_gate_mode", "static")),
            clsm_gate_base_init=float(_get("clsm_gate_base_init", 0.15)),
            enable_qsp_bridge=bool(_get("enable_qsp_bridge", True)),
            qsp_core_k=int(_get("qsp_core_k", 8192)),
            qsp_top_m=int(_get("qsp_top_m", 16)),
            qsp_inject_pos=inject_pos,
            qsp_hop_layers=tuple(int(x) for x in hop_layers_raw),
            qsp_translator_rank=int(_get("qsp_translator_rank", 384)),
            qsp_spine_dim=int(_get("qsp_spine_dim", 512)),
            qsp_num_heads=int(_get("qsp_num_heads", 8)),
            qsp_minimal_spine=bool(_get("qsp_minimal_spine", True)),
            tail_mode=str(_get("tail_mode", "causal_dual")),
            tail_intermediate_size=int(_get("tail_intermediate_size", 4096)),
            tail_num_heads=int(_get("tail_num_heads", 16)),
            tail_use_self_attn=bool(_get("tail_use_self_attn", False)),
            tail_use_lm_head_emb=bool(_get("tail_use_lm_head_emb", False)),
            k_sel=int(_get("k_sel", 2048)),
            w_loc=int(_get("w_loc", 512)),
            pass1_topk_cand=int(_get("pass1_topk_cand", 1024)),
            use_fp8_weights=bool(_get("use_fp8_weights", True)),
            mask_token_id=int(dflash.get("mask_token_id", 248077)),
        )
        config._validate_layout()
        return config

    def _validate_layout(self) -> None:
        # Other fields are structural constants in the five-layer Qwen4 kernels.
        # Small synthetic vocabularies are useful for isolated kernel tests.
        defaults = type(self)()
        runtime_fields = {
            "use_fp8_weights",
            "pass1_topk_cand",
            "vocab_size",
            "mask_token_id",
            "k_sel",
            "w_loc",
            "clsm_gate_base_init",
        }
        for field in fields(self):
            name = field.name
            if name not in runtime_fields and getattr(self, name) != getattr(
                defaults, name
            ):
                raise ValueError(
                    f"Incompatible Qwen4-DSpine2 layout: {name}="
                    f"{getattr(self, name)!r}, expected {getattr(defaults, name)!r}"
                )
        if self.vocab_size < self.qsp_core_k:
            raise ValueError("The draft vocabulary is too small for bridge.core_ids")
        if self.pass1_topk_cand not in (64, 128, 256, 512, 1024, 2048):
            raise ValueError("pass1_topk_cand must be a power of two from 64 to 2048")
        if not 1 <= self.k_sel <= 4096 or self.k_sel & (self.k_sel - 1):
            raise ValueError("k_sel must be a power of two no greater than 4096")
        if not 1 <= self.w_loc <= self.k_sel or self.w_loc & (self.w_loc - 1):
            raise ValueError(
                "w_loc must be a positive power of two no greater than k_sel"
            )

    @classmethod
    def for_serving(cls, data: dict) -> Qwen4DSpine2Config:
        """Validate serialized fields before loading weights or launching kernels."""
        if not isinstance(data, dict) or not isinstance(
            data.get("dspine2_config"), dict
        ):
            raise ValueError("Expected a Qwen4-DSpine2 config.json with dspine2_config")
        cfg = cls.from_hf_config(data)
        raw = data["dspine2_config"]
        if data.get("architectures") != ["Qwen4DSpine2DraftModel"]:
            raise ValueError("Expected the Qwen4DSpine2DraftModel architecture")
        if (cfg.k_sel, cfg.w_loc) != (2048, 512):
            raise ValueError("Qwen4-DSpine2 serving requires k_sel=2048 and w_loc=512")
        for key in (
            "clsm_gate_mode",
            "qsp_minimal_spine",
            "qsp_hop_layers",
            "tail_intermediate_size",
            "tail_use_self_attn",
            "tail_use_lm_head_emb",
        ):
            if raw.get(key) is None:
                raise ValueError(
                    f"Missing DSpine2 field dspine2_config.{key}. Check the draft version."
                )
        if cfg.vocab_size != 248320 or cfg.mask_token_id != 248077:
            raise ValueError("Expected the Qwen4 vocabulary and mask token ID")
        dflash = data.get("dflash_config", {})
        if not isinstance(dflash, dict) or dflash.get("zero_draft_kv") is not True:
            raise ValueError("DSpine2 requires dflash_config.zero_draft_kv=true")
        if data.get("draft_vocab_size", cfg.vocab_size) != cfg.vocab_size:
            raise ValueError("Inconsistent draft_vocab_size in DSpine2 config.json")
        for obj in (data, dflash):
            for key in ("block_size", "num_proposals", "hidden_size", "vocab_size"):
                if key in obj and obj[key] != getattr(cfg, key):
                    raise ValueError(f"Inconsistent {key} in DSpine2 config.json")
        if tuple(dflash.get("target_layer_ids", ())) != cfg.target_layer_ids:
            raise ValueError("Inconsistent target_layer_ids in DSpine2 config.json")
        return cfg

    def validate_weights(self, weights: Mapping[str, Any]) -> None:
        """Check unsharded parameter shapes before any TP slicing or fused reads."""
        import torch

        expected = _dspine2_shapes(self)
        for key, shape in expected.items():
            tensor = weights.get(key)
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
                actual = getattr(tensor, "shape", None)
                raise ValueError(
                    f"Missing or incompatible Qwen4-DSpine2 tensor {key}: "
                    f"expected {shape}, got {actual}"
                )
            if key != "bridge.core_ids" and not tensor.is_floating_point():
                raise ValueError(f"Expected floating-point tensor {key}")
        ids = weights["bridge.core_ids"]
        if (
            ids.dtype not in (torch.int32, torch.int64)
            or not ((ids >= 0) & (ids < self.vocab_size)).all().item()
        ):
            raise ValueError("bridge.core_ids must contain in-vocabulary integer IDs")
        if ids.unique().numel() != self.qsp_core_k:
            raise ValueError("bridge.core_ids must contain distinct token IDs")
        extra = sorted(set(weights) - expected.keys())
        if extra:
            raise ValueError(f"Unexpected tensors in DSpine2 checkpoint: {extra[:5]}")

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


def _dspine2_shapes(cfg: Qwen4DSpine2Config) -> dict[str, tuple[int, ...]]:
    """Storage contract before packing. See bind_target_vocab_and_pack."""
    h, ff, tail = (
        cfg.hidden_size,
        cfg.dense_intermediate_size,
        cfg.tail_intermediate_size,
    )
    spine, rank, hops = (
        cfg.qsp_spine_dim,
        cfg.qsp_translator_rank,
        len(cfg.qsp_hop_layers),
    )
    shapes = {
        "aux_fusion.down.weight": (cfg.aux_fusion_rank, 5 * h),
        "aux_fusion.up.weight": (h, cfg.aux_fusion_rank),
        "mtp_slot0.enorm.weight": (h,),
        "mtp_slot0.hnorm.weight": (h,),
        "mtp_slot0.eh_proj.weight": (h, 2 * h),
        "mtp_slot0.gate": (h,),
        "slot_init.enorm.weight": (h,),
        "slot_init.hnorm.weight": (h,),
        "slot_init.down.weight": (6 * cfg.ctx_slot_rank, 2 * h),
        "slot_init.up": (6, cfg.ctx_slot_rank, h),
        "slot_init.slot_embed": (6, h),
        "context_proj.weight": (h, 6 * h),
        "context_norm.weight": (h,),
        "layer_fusion_weights": (5, 6),
        "norm.weight": (h,),
        "bridge.core_ids": (cfg.qsp_core_k,),
        "bridge.raw_inv_temp": (hops,),
        "bridge.write_scales": (hops,),
        "bridge.read_res_scales": (hops,),
        "tail_corrector.h_norm.weight": (h,),
        "tail_corrector.embed_norm.weight": (h,),
        "tail_corrector.gate_proj.weight": (tail, 2 * h),
        "tail_corrector.up_proj.weight": (tail, 2 * h),
        "tail_corrector.down_proj.weight": (h, tail),
    }
    for proj in ("q", "k", "v"):
        shapes[f"bridge.pfx_{proj}.weight"] = (spine, h)
    for i in range(hops):
        for norm in ("read_norms", "emb_norms", "state_norms"):
            shapes[f"bridge.{norm}.{i}.weight"] = (h,)
        shapes[f"bridge.read_gate.{i}.weight"] = (rank, h)
        shapes[f"bridge.read_down.{i}.weight"] = (rank, h)
        shapes[f"bridge.read_up.{i}.weight"] = (h, rank)
        shapes[f"bridge.write_projs.{i}.weight"] = (h, spine)
    for i, mode in enumerate(cfg.gdn_modes):
        shapes[f"aux_fusion.norms.{i}.weight"] = (h,)
        layer = {
            "ctx_inject_gate": (h,),
            "ctx_inject_proj.weight": (h, h),
            "input_layernorm.weight": (h,),
            "post_attention_layernorm.weight": (h,),
            "mlp.gate_proj.weight": (ff, h),
            "mlp.up_proj.weight": (ff, h),
            "mlp.down_proj.weight": (h, ff),
            "qsa_reader.q_proj.weight": (8192, h),
            "qsa_reader.k_proj.weight": (512, h),
            "qsa_reader.v_proj.weight": (512, h),
            "qsa_reader.o_proj.weight": (h, 4096),
            "qsa_reader.q_norm.weight": (256,),
            "qsa_reader.k_norm.weight": (256,),
            "qsa_reader.q_scale": (16, 256),
            "qsa_reader.sink_logits": (16,),
            "qsa_reader.o_adapt_down.weight": (256, h),
            "qsa_reader.o_adapt_up.weight": (h, 256),
        }
        for conv in ("attn_conv", "mlp_conv"):
            layer[f"{conv}.base_kernel"] = (2, 2, h)
            layer[f"{conv}.kernel_projection.weight"] = (512, h)
        if mode != "none":
            layer["clsm_gate.base_scale"] = (h,)
            layer["gdn_reader.q_proj.weight"] = (2048, h)
            layer["gdn_reader.in_proj_z.weight"] = (4096, h)
            layer["gdn_reader.conv_q_weight"] = (2048, 4)
            layer["gdn_reader.norm.weight"] = (128,)
            layer["gdn_reader.out_proj.weight"] = (h, 4096)
        if mode == "inblock_wy":
            layer["gdn_reader.kv_proj.weight"] = (6144, h)
            layer["gdn_reader.in_proj_a.weight"] = (32, h)
            layer["gdn_reader.in_proj_b.weight"] = (32, h)
            layer["gdn_reader.conv_kv_weight"] = (6144, 4)
            layer["gdn_reader.dt_bias"] = (32,)
            layer["gdn_reader.A_log"] = (32,)
        shapes.update({f"layers.{i}.{key}": shape for key, shape in layer.items()})
    return shapes


_DSPINE2_INDEX = "model.safetensors.index.json"


def _unique_json_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate key {key!r} in {_DSPINE2_INDEX}")
        obj[key] = value
    return obj


def _dspine2_weight_plan(root: Path, files: set[str]) -> dict[str, set[str] | None]:
    """Choose one checkpoint. Indexed shards must exactly match their raw keys."""
    if _DSPINE2_INDEX in files:
        index = json.loads(
            (root / _DSPINE2_INDEX).read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_keys,
        )
        mapping = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"Missing or invalid weight_map in {_DSPINE2_INDEX}")
        shards: dict[str, set[str]] = {}
        keys = set()
        for name, shard in mapping.items():
            if not isinstance(shard, str) or not re.fullmatch(
                r"[\w-][\w.-]*\.safetensors", shard
            ):
                raise ValueError(f"Invalid DSpine2 shard filename: {shard!r}")
            if shard not in files:
                raise FileNotFoundError(f"Missing DSpine2 shard: {shard}")
            key = name.removeprefix("model.")
            if key in keys:
                raise ValueError(
                    f"Duplicate draft parameter {key!r} in {_DSPINE2_INDEX}"
                )
            keys.add(key)
            shards.setdefault(shard, set()).add(name)
        if "model.safetensors" in files and "model.safetensors" not in shards:
            raise ValueError(
                "Ambiguous DSpine2 checkpoint: both single and sharded weights"
            )
        return shards

    if any(f.endswith((".safetensors.index.json", ".bin.index.json")) for f in files):
        raise ValueError(f"Unsupported weight index. Expected {_DSPINE2_INDEX}")
    candidates = sorted(f for f in files if f.endswith(".safetensors"))
    if not candidates:
        candidates = sorted(f for f in files if f.endswith((".pt", ".bin")))
    if not candidates:
        raise FileNotFoundError(f"No draft weights found under {root}")
    if len(candidates) != 1 or re.search(
        r"-\d+-of-\d+\.(safetensors|bin|pt)$", candidates[0]
    ):
        raise ValueError(
            f"Ambiguous DSpine2 checkpoint: expected one weight file or {_DSPINE2_INDEX}"
        )
    return {candidates[0]: None}


def _local_weights(root: Path) -> dict[str, set[str] | None]:
    return _dspine2_weight_plan(root, {p.name for p in root.iterdir() if p.is_file()})


def resolve_dspine2_snapshot(draft_path: str, revision: Optional[str] = None) -> Path:
    """Validate config first, then fetch only the weights of that exact commit."""
    root = Path(draft_path).expanduser()
    if root.is_dir():
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        Qwen4DSpine2Config.for_serving(cfg)
        _local_weights(root)
        return root
    if root.exists() or root.is_absolute() or str(draft_path).startswith("."):
        raise FileNotFoundError(f"Missing local draft directory: {draft_path}")

    from huggingface_hub import hf_hub_download, list_repo_files
    from huggingface_hub.constants import HF_HUB_OFFLINE

    repo = str(draft_path)
    config = Path(hf_hub_download(repo, "config.json", revision=revision))
    Qwen4DSpine2Config.for_serving(json.loads(config.read_text(encoding="utf-8")))
    # Cache entries are symlinks into blobs. Keep the snapshot parent.
    root = config.parent
    commit = root.name
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or (
        revision and re.fullmatch(r"[0-9a-f]{40}", revision) and revision != commit
    ):
        raise ValueError("Cannot pin the DSpine2 Hub snapshot to a commit")
    if HF_HUB_OFFLINE:
        _local_weights(root)
        return root
    files = {
        f
        for f in list_repo_files(repo, revision=commit)
        if "/" not in f and "\\" not in f
    }

    def fetch(name: str) -> None:
        path = Path(hf_hub_download(repo, name, revision=commit))
        if path != root / name:
            raise ValueError(f"Unexpected DSpine2 snapshot for {name!r}")

    if _DSPINE2_INDEX in files:
        fetch(_DSPINE2_INDEX)
    for name in _dspine2_weight_plan(root, files):
        fetch(name)
    return root


def load_dspine2_weights(root: Path, device) -> dict[str, Any]:
    """Read a resolved DSpine2 snapshot, preserving legacy single-file checkpoints."""
    import torch
    from safetensors import safe_open

    merged = {}
    for filename, expected in _local_weights(root).items():
        path = root / filename
        if path.suffix == ".safetensors":
            with safe_open(str(path), framework="pt", device=str(device)) as data:
                if expected is not None and set(data.keys()) != expected:
                    raise ValueError(
                        f"Shard {filename} does not match {_DSPINE2_INDEX}"
                    )
                tensors = {key: data.get_tensor(key) for key in data.keys()}
        else:
            ck = torch.load(str(path), map_location=device, weights_only=True)
            tensors = ck.get("model", ck) if isinstance(ck, dict) else ck
        if not isinstance(tensors, dict):
            raise ValueError(f"Expected a state dict in {filename}")
        for name, value in tensors.items():
            if not isinstance(name, str) or not isinstance(value, torch.Tensor):
                raise ValueError(f"Expected named tensors in {filename}")
            key = name.removeprefix("model.")
            if key in merged:
                raise ValueError(f"Duplicate draft parameter {key!r} in {filename}")
            merged[key] = value
    return merged


def is_qwen4_dspine2_draft_config(draft_hf_config: Any) -> bool:
    if draft_hf_config is None:
        return False
    if isinstance(draft_hf_config, dict):
        archs = draft_hf_config.get("architectures") or []
        dspine2_cfg = draft_hf_config.get("dspine2_config")
        model_type = draft_hf_config.get("model_type")
    else:
        archs = getattr(draft_hf_config, "architectures", None) or []
        dspine2_cfg = getattr(draft_hf_config, "dspine2_config", None)
        model_type = getattr(draft_hf_config, "model_type", None)
    if "Qwen4DSpine2DraftModel" in archs:
        return True
    if (
        "DeepseekV4DSpine2DraftModel" in archs
        or "Glm53DSpine2DraftModel" in archs
        or model_type
        in (
            "deepseek_v4",
            "deepseek_v41",
            "glm5_next",
            "glm5_next_text",
        )
    ):
        return False
    if isinstance(dspine2_cfg, dict):
        arch_tag = str(dspine2_cfg.get("arch", "")).lower()
        if arch_tag.startswith("deepseek_v4") or arch_tag.startswith("glm5"):
            return False
        if "dsa_target_layers" in dspine2_cfg or "kda_layer_map" in dspine2_cfg:
            return False
        return True
    return False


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
    if str(getattr(cfg, "speculative_algorithm", "")).upper() == "DSPINE2":
        # Let the DSpine2 loader report missing or incompatible configs instead
        # of silently falling back to the unrelated generic DSPINE worker.
        return True
    cfg_file = Path(str(draft_path)).expanduser() / "config.json"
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
            revision=getattr(cfg, "speculative_draft_model_revision", None),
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
