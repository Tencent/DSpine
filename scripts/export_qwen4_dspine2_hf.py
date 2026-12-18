#!/usr/bin/env python3
"""Export Qwen4-DSpine2 (`M3_clsm_qsp_nolex`) training checkpoint to HuggingFace format.

Produces a self-contained HuggingFace directory (`config.json` + `model.safetensors` +
optional tokenizer files) ready for SGLang `--speculative-draft-model-path`.
All QSP-Bridge dictionaries (`core_ids`, `centroids_unit`, `centroids_raw`,
`cluster_token_ids`, `cluster_valid_mask`, `cluster_is_novel`) are embedded
directly inside `model.safetensors`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import save_file


def build_hf_config(
    spec_obj: dict,
    *,
    base_model_name: str = "Qwen/Qwen4-35B-A3B",
    pass1_topk_cand: int = 1024,
    k_sel: int = 2048,
    w_loc: int = 512,
) -> dict:
    cfg = spec_obj.get("cfg", {})
    target_layer_ids = list(cfg.get("target_layer_ids", [19, 23, 27, 31, 35]))
    qsa_target_layers = list(cfg.get("qsa_target_layers", [23, 27, 31, 35, 39]))
    num_layers = int(cfg.get("num_hidden_layers", 5))
    num_proposals = 7
    block_size = num_proposals + 1

    return {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "model_type": "qwen3",
        "base_model_name_or_path": base_model_name,
        "hidden_size": 2048,
        "vocab_size": 248320,
        "draft_vocab_size": 248320,
        "max_position_embeddings": 1048576,
        "initializer_range": 0.02,
        "num_hidden_layers": num_layers,
        "intermediate_size": int(cfg.get("dense_intermediate_size", 6144)),
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "has_embed_tokens": False,
        "num_attention_heads": 16,
        # Qwen4-DSpine2 shares Target QSA KV and GDN recurrent states.
        "num_key_value_heads": 2,
        "head_dim": 256,
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "rope_scaling": {
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "rope_type": "default",
        },
        "rope_parameters": {
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "rope_type": "default",
        },
        "is_causal": True,
        "block_size": block_size,
        "num_proposals": num_proposals,
        "torch_dtype": "bfloat16",
        "dtype": "bfloat16",
        "dflash_config": {
            "block_size": block_size,
            "target_layer_ids": target_layer_ids,
            "num_target_layers": 40,
            "mask_token_id": 248077,
            "mask_token": "<|MASK|>",
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "zero_draft_kv": True,
        },
        "dspine2_config": {
            "version": 2,
            "source_arm": spec_obj.get("name", "M3_clsm_qsp_nolex"),
            "block_size": block_size,
            "num_proposals": num_proposals,
            "target_layer_ids": target_layer_ids,
            "qsa_target_layers": qsa_target_layers,
            "qsa_head_dim": 256,
            "qsa_rotary_dim": 64,
            "qsa_num_heads": 16,
            "qsa_num_kv_heads": 2,
            "qsa_use_qo_adapter": True,
            "lexval_layers": list(cfg.get("lexval_layers", [])),
            "use_sublayer_conv": bool(cfg.get("use_sublayer_conv", True)),
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "aux_fusion_rank": 512,
            "ctx_slot_rank": 512,
            "enable_clsm_gdn": bool(cfg.get("enable_clsm_gdn", True)),
            "gdn_layer_map": list(cfg.get("gdn_layer_map", [None, None, 34, 34, 38])),
            "gdn_modes": list(
                cfg.get(
                    "gdn_modes",
                    ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
                )
            ),
            "gdn_use_conv_silu": True,
            "clsm_use_sink_gate": True,
            "clsm_gate_base_init": float(cfg.get("clsm_gate_base_init", 0.15)),
            "enable_qsp_bridge": bool(cfg.get("enable_qsp_bridge", True)),
            "qsp_core_k": int(cfg.get("qsp_core_k", 8192)),
            "qsp_num_clusters": int(cfg.get("qsp_num_clusters", 1024)),
            "qsp_cluster_cap": int(cfg.get("qsp_cluster_cap", 256)),
            "qsp_top_clusters": int(cfg.get("qsp_top_clusters", 2)),
            "qsp_translator_rank": int(cfg.get("qsp_translator_rank", 384)),
            "qsp_spine_dim": int(cfg.get("qsp_spine_dim", 512)),
            "qsp_num_heads": 8,
            "qsp_enable_dynamic_clusters": True,
            "qsp_enable_query_steer": True,
            "qsp_enable_tail_innovation": True,
            "tail_mode": str(cfg.get("tail_mode", "causal_dual")),
            "tail_intermediate_size": int(cfg.get("tail_intermediate_size", 2048)),
            "tail_num_heads": int(cfg.get("tail_num_heads", 16)),
            "k_sel": int(k_sel),
            "w_loc": int(w_loc),
            "pass1_topk_cand": int(pass1_topk_cand),
            "use_fp8_weights": True,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export Qwen4-DSpine2 checkpoint to HuggingFace directory."
    )
    ap.add_argument("--ckpt", required=True, help="Path to learner weights_final.pt")
    ap.add_argument("--spec", required=True, help="Path to learner spec.json")
    ap.add_argument("--out-dir", required=True, help="Output HuggingFace directory")
    ap.add_argument(
        "--target-dir",
        default=None,
        help="Optional target model directory from which tokenizer files are copied",
    )
    ap.add_argument(
        "--base-model-name",
        default="Qwen/Qwen4-35B-A3B",
        help="Base model identifier recorded in config.json",
    )
    ap.add_argument("--pass1-topk-cand", type=int, default=1024)
    ap.add_argument("--k-sel", type=int, default=2048)
    ap.add_argument("--w-loc", type=int, default=512)
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    spec_path = Path(args.spec)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec_obj = json.loads(spec_path.read_text(encoding="utf-8"))
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd: Dict[str, torch.Tensor] = (
        ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    )

    clean_sd: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        # `token_to_cluster` is training-only (used exclusively inside compute_bridge_kl_loss)
        if k == "bridge.token_to_cluster":
            continue
        clean_sd[k] = v.detach().cpu().contiguous()

    for req_key in (
        "bridge.core_ids",
        "bridge.centroids_unit",
        "bridge.centroids_raw",
        "bridge.cluster_token_ids",
        "bridge.cluster_valid_mask",
        "bridge.cluster_is_novel",
    ):
        assert req_key in clean_sd, (
            f"Missing required QSP buffer {req_key} in {ckpt_path.name}"
        )
        assert clean_sd[req_key].float().abs().sum().item() > 0, (
            f"Buffer {req_key} is all zeros!"
        )

    hf_cfg = build_hf_config(
        spec_obj,
        base_model_name=args.base_model_name,
        pass1_topk_cand=args.pass1_topk_cand,
        k_sel=args.k_sel,
        w_loc=args.w_loc,
    )
    if isinstance(ck, dict):
        hf_cfg["dspine2_config"]["trained_steps"] = int(ck.get("step", 0))
        hf_cfg["dspine2_config"]["seen_tokens"] = int(ck.get("seen_tokens", 0))

    st_path = out_dir / "model.safetensors"
    save_file(
        clean_sd,
        str(st_path),
        metadata={"format": "pt", "arch": "Qwen4DSpine2DraftModel"},
    )
    (out_dir / "config.json").write_text(
        json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8"
    )

    if args.target_dir:
        tdir = Path(args.target_dir)
        if tdir.is_dir():
            for fname in (
                "tokenizer_config.json",
                "tokenizer.json",
                "vocab.json",
                "merges.txt",
                "special_tokens_map.json",
                "generation_config.json",
            ):
                src = tdir / fname
                dst = out_dir / fname
                if src.is_file() and not dst.exists():
                    shutil.copy2(src, dst)

    sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
    manifest = {
        "source_ckpt": ckpt_path.name,
        "safetensors_sha256": sha,
        "safetensors_bytes": st_path.stat().st_size,
        "num_tensors": len(clean_sd),
    }
    (out_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[export_qwen4_dspine2_hf] Exported {len(clean_sd)} tensors "
        f"({st_path.stat().st_size / 1e6:.2f} MB, sha256={sha[:16]}...) -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
