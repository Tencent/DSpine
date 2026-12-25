"""Comprehensive unit & generalization tests for GLM-5.3-Flash DSpine2 (`Glm53DSpine2DraftModel`)."""

from __future__ import annotations

import dataclasses
import gc
from pathlib import Path
from typing import Dict, List, Optional

import pytest
import torch
import torch.nn.functional as F

from sglang_dspine.glm53.config import (
    GLM53_DSPINE2_ARCH,
    GLM53_DSPINE2_CONFIG_TAG,
    GLM53_SUPPORTED_TP_SIZES,
    Glm53DSpine2Config,
)
from sglang_dspine.glm53.kernels import quantize_fp8_rowwise_mse
from sglang_dspine.glm53.sampling_graph import Glm53ExactSampler
from sglang_dspine.hw_profile import (
    build_profile_from_specs,
    clear_hw_profile_cache,
    get_draft_hw_profile,
)
from sglang_dspine.models.glm53_dspine2 import (
    DSAKVPoolDesc,
    Glm53DSpine2DraftModel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_test_hf_config(
    raw_cfg: dict,
    *,
    block_size_override: Optional[int] = None,
    quant_recipe: str = "bf16",
    mxfp4_tail: bool = False,
    pass1_topk_cand: int = 1024,
    k_sel: int = 2048,
    w_loc: int = 512,
) -> dict:
    b_sz = int(block_size_override or raw_cfg["block_size"])
    dspine2_cfg = {
        **raw_cfg,
        "arch": GLM53_DSPINE2_CONFIG_TAG,
        "version": 2,
        "block_size": b_sz,
        "num_proposals": b_sz - 1,
        "k_sel": int(k_sel),
        "w_loc": int(w_loc),
        "pass1_topk_cand": int(pass1_topk_cand),
        "use_fp8_weights": True,
        "quant_recipe": quant_recipe,
        "mxfp4_tail": bool(mxfp4_tail and quant_recipe in ("mxfp4", "gptq_mxfp4")),
    }
    cfg = {
        "architectures": [GLM53_DSPINE2_ARCH],
        "model_type": "qwen3",
        "hidden_size": raw_cfg["hidden_size"],
        "vocab_size": raw_cfg["vocab_size"],
        "draft_vocab_size": raw_cfg["vocab_size"],
        "num_hidden_layers": raw_cfg["num_hidden_layers"],
        "intermediate_size": raw_cfg["dense_intermediate_size"],
        "rms_norm_eps": raw_cfg["rms_norm_eps"],
        "block_size": b_sz,
        "num_proposals": b_sz - 1,
        "dflash_config": {
            "block_size": b_sz,
            "target_layer_ids": list(raw_cfg["target_layer_ids"]),
            "mask_token_id": raw_cfg["mask_token_id"],
            "zero_draft_kv": True,
        },
        "dspine2_config": dspine2_cfg,
    }
    if quant_recipe != "bf16":
        cfg["dspine2_quantization_config"] = {
            "quant_method": "dspine2_mixed" if quant_recipe == "mxfp4" else "fp8",
            "recipe": quant_recipe,
            "mxfp4_tail": bool(mxfp4_tail and quant_recipe == "mxfp4"),
        }
    return cfg


@pytest.fixture(autouse=True)
def _release_cuda_cache_between_tests():
    yield
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()


def _crop_test_bf16_state_dict(
    sd: Dict[str, torch.Tensor], raw_cfg: dict, *, block_size_override: int
) -> Dict[str, torch.Tensor]:
    b_new = int(block_size_override) - 1
    r_si = int(raw_cfg["ctx_slot_rank"])
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("slot_init."):
            if b_new <= 1:
                continue
            if k == "slot_init.down.weight":
                out[k] = v[: (b_new - 1) * r_si].contiguous()
                continue
            if k in ("slot_init.up", "slot_init.slot_embed"):
                out[k] = v[: b_new - 1].contiguous()
                continue
        out[k] = v.clone()
    return out


def _pack_synthetic_mxfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a synthetic 2D BF16 matrix into MXFP4 (`int8 [N, K//2]` + `float8_e8m0fnu [N, K//32]`) for loader testing."""
    wf = w.float()
    n, k = wf.shape
    assert k % 32 == 0
    g = wf.view(n, k // 32, 32)
    amax = g.abs().amax(dim=-1).clamp_min(2.0**-30)
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-126.0, 127.0)
    scale = (2.0**exp).to(torch.float32)
    scale_e8 = (exp.to(torch.int32) + 127).to(torch.uint8).view(torch.float8_e8m0fnu)
    norm = g / scale.unsqueeze(-1)
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w.device)
    mag_idx = (norm.abs().unsqueeze(-1) - grid).abs().argmin(dim=-1).to(torch.uint8)
    sign_bit = ((norm < 0) & (mag_idx > 0)).to(torch.uint8) << 3
    codes = (sign_bit | mag_idx).view(n, k)
    packed = ((codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)).view(torch.int8)
    return packed.contiguous(), scale_e8.contiguous()


def _build_synthetic_prequant_sd(
    sd_bf16: Dict[str, torch.Tensor],
    *,
    quant_recipe: str,
    mxfp4_tail: bool,
    device: torch.device,
) -> tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    out: Dict[str, torch.Tensor] = {}
    counts = {"mxfp4": 0, "fp8_2d": 0, "fp8_3d": 0}
    for k, v in sd_bf16.items():
        vt = v.to(device=device)
        is_mlp = ".mlp." in k and k.endswith(".weight")
        is_tail_lin = (
            k.startswith("tail_corrector.")
            and k.endswith(".weight")
            and not k.endswith("_norm.weight")
        )
        if quant_recipe == "mxfp4" and (is_mlp or (mxfp4_tail and is_tail_lin)):
            pi8, se8 = _pack_synthetic_mxfp4(vt)
            out[k] = pi8
            out[k[: -len(".weight")] + ".scale"] = se8
            counts["mxfp4"] += 1
        elif (
            k.endswith(".weight")
            and vt.ndim == 2
            and not k.endswith("sink_stat_proj.weight")
            and "kernel_projection" not in k
        ):
            wq, sc = quantize_fp8_rowwise_mse(vt)
            out[k] = wq
            out[k + "_scale"] = sc
            counts["fp8_2d"] += 1
        elif k.endswith(".dsa_reader.w_kc"):
            h, d_qk, r_lat = vt.shape
            wq, sc = quantize_fp8_rowwise_mse(vt.transpose(1, 2).reshape(h * r_lat, d_qk))
            out[k] = wq.view(h, r_lat, d_qk).transpose(1, 2).contiguous()
            out[k + "_scale"] = sc.view(h, r_lat).contiguous()
            counts["fp8_3d"] += 1
        elif k.endswith(".dsa_reader.w_vc"):
            h, d_v, r_lat = vt.shape
            wq, sc = quantize_fp8_rowwise_mse(vt.reshape(h * d_v, r_lat))
            out[k] = wq.view(h, d_v, r_lat).contiguous()
            out[k + "_scale"] = sc.view(h, d_v).contiguous()
            counts["fp8_3d"] += 1
        else:
            out[k] = vt.clone()
    return out, counts


def _make_mini_glm53_raw_cfg(block_size: int = 8) -> dict:
    """Builds a fast, architecture-complete miniature GLM-5.3 DSpine2 config (all dims valid for kernels)."""
    # Note: fused kernels use hidden_size=4096 / dsa_kv_lora_rank=512 / kda_head_dim=128 tile constants
    # on CUDA fast path, while CPU/reference supports arbitrary shapes; use 4096 with 2 layers & small vocab
    # so CUDA fused kernels execute their exact production code paths in milliseconds!
    return {
        "block_size": block_size,
        "num_proposals": block_size - 1,
        "hidden_size": 4096,
        "vocab_size": 4096,
        "num_hidden_layers": 2,
        "dense_intermediate_size": 2048,
        "rms_norm_eps": 1e-5,
        "target_layer_ids": [5, 14, 24, 33, 42],
        "dsa_target_layers": [27, 43],
        "dsa_num_heads": 16,
        "dsa_q_lora_rank": 1536,
        "dsa_kv_lora_rank": 512,
        "dsa_qk_nope_head_dim": 256,
        "dsa_v_head_dim": 256,
        "use_sublayer_conv": True,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "aux_fusion_rank": 256,
        "ctx_slot_rank": 256,
        "use_per_layer_ctx_inject": True,
        "enable_clsm_kda": True,
        "kda_layer_map": [None, 42],
        "kda_modes": ["none", "inblock_wy"],
        "kda_num_heads": 16,
        "kda_head_dim": 128,
        "kda_conv_kernel": 4,
        "kda_lower_bound": -5.0,
        "kda_use_conv_silu": True,
        "clsm_gate_mode": "scalar_sink",
        "enable_qsp_bridge": True,
        "qsp_core_k": 1024,
        "qsp_top_m": 16,
        "qsp_inject_pos": "pre_mlp",
        "qsp_hop_layers": [1],
        "qsp_translator_rank": 256,
        "qsp_spine_dim": 512,
        "qsp_num_heads": 8,
        "qsp_minimal_spine": True,
        "tail_mode": "causal_dual",
        "tail_intermediate_size": 4096,
        "tail_num_heads": 16,
        "tail_use_self_attn": False,
        "tail_use_lm_head_emb": False,
        "k_sel": 128,
        "w_loc": 64,
        "pass1_topk_cand": 256,
        "mask_token_id": 4090,
    }


def _make_mini_state_dict(raw_cfg: dict, seed: int = 42) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    H = raw_cfg["hidden_size"]
    B = raw_cfg["num_proposals"]
    L = raw_cfg["num_hidden_layers"]
    D_FF = raw_cfg["dense_intermediate_size"]
    NH_D = raw_cfg["dsa_num_heads"]
    NH_K = raw_cfg["kda_num_heads"]
    R_AUX = raw_cfg["aux_fusion_rank"]
    R_SI = raw_cfg["ctx_slot_rank"]
    R_QSP = raw_cfg["qsp_translator_rank"]
    D_TAIL = raw_cfg["tail_intermediate_size"]

    def _rn(*shape, scale: float = 0.02, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dtype).contiguous()

    def _ones(*shape, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (1.0 + torch.randn(shape, generator=g, dtype=torch.float32) * 0.05).to(dtype).contiguous()

    sd: Dict[str, torch.Tensor] = {}
    for i in range(5):
        sd[f"aux_fusion.norms.{i}.weight"] = _ones(H)
    sd["aux_fusion.down.weight"] = _rn(R_AUX, 5 * H)
    sd["aux_fusion.up.weight"] = _rn(H, R_AUX)

    sd["mtp_slot0.enorm.weight"] = _ones(H)
    sd["mtp_slot0.hnorm.weight"] = _ones(H)
    sd["mtp_slot0.eh_proj.weight"] = _rn(H, 2 * H)
    sd["mtp_slot0.gate"] = torch.full((H,), 0.25, dtype=torch.float32)

    if B > 1:
        sd["slot_init.enorm.weight"] = _ones(H)
        sd["slot_init.hnorm.weight"] = _ones(H)
        sd["slot_init.down.weight"] = _rn((B - 1) * R_SI, 2 * H)
        sd["slot_init.up"] = _rn(B - 1, R_SI, H)
        sd["slot_init.slot_embed"] = _rn(B - 1, H)

    sd["context_proj.weight"] = _rn(H, 6 * H)
    sd["layer_fusion_weights"] = _rn(L, 6, scale=0.3, dtype=torch.float32)
    sd["context_norm.weight"] = _ones(H)

    for li in range(L):
        p = f"layers.{li}"
        sd[f"{p}.input_layernorm.weight"] = _ones(H)
        sd[f"{p}.post_attention_layernorm.weight"] = _ones(H)
        sd[f"{p}.ctx_inject_proj.weight"] = _rn(H, H)
        sd[f"{p}.ctx_inject_gate"] = torch.full((H,), 0.2, dtype=torch.float32)

        sd[f"{p}.attn_conv.base_kernel"] = _rn(2, 2, H, scale=0.1)
        sd[f"{p}.attn_conv.kernel_projection.weight"] = _rn(4 * (H // 16), H)
        sd[f"{p}.mlp_conv.base_kernel"] = _rn(2, 2, H, scale=0.1)
        sd[f"{p}.mlp_conv.kernel_projection.weight"] = _rn(4 * (H // 16), H)

        sd[f"{p}.dsa_reader.q_a_proj.weight"] = _rn(1536, H)
        sd[f"{p}.dsa_reader.kv_a_proj.weight"] = _rn(512, H)
        sd[f"{p}.dsa_reader.q_a_layernorm.weight"] = _ones(1536)
        sd[f"{p}.dsa_reader.kv_a_layernorm.weight"] = _ones(512)
        sd[f"{p}.dsa_reader.q_b_proj.weight"] = _rn(NH_D * 256, 1536)
        sd[f"{p}.dsa_reader.w_kc"] = _rn(NH_D, 256, 512)
        sd[f"{p}.dsa_reader.w_vc"] = _rn(NH_D, 256, 512)
        sd[f"{p}.dsa_reader.sink_logits"] = _rn(NH_D, scale=0.5, dtype=torch.float32)
        sd[f"{p}.dsa_reader.o_proj.weight"] = _rn(H, NH_D * 256)

        if raw_cfg["kda_layer_map"][li] is not None:
            sd[f"{p}.kda_reader.q_proj.weight"] = _rn(NH_K * 128, H)
            sd[f"{p}.kda_reader.k_proj.weight"] = _rn(NH_K * 128, H)
            sd[f"{p}.kda_reader.v_proj.weight"] = _rn(NH_K * 128, H)
            sd[f"{p}.kda_reader.b_proj.weight"] = _rn(NH_K, H)
            sd[f"{p}.kda_reader.f_a_proj.weight"] = _rn(128, H)
            sd[f"{p}.kda_reader.f_b_proj.weight"] = _rn(NH_K * 128, 128)
            sd[f"{p}.kda_reader.g_a_proj.weight"] = _rn(128, H)
            sd[f"{p}.kda_reader.g_b_proj.weight"] = _rn(NH_K * 128, 128)
            sd[f"{p}.kda_reader.q_conv_weight"] = _rn(NH_K * 128, 4, scale=0.2)
            sd[f"{p}.kda_reader.k_conv_weight"] = _rn(NH_K * 128, 4, scale=0.2)
            sd[f"{p}.kda_reader.v_conv_weight"] = _rn(NH_K * 128, 4, scale=0.2)
            sd[f"{p}.kda_reader.dt_bias"] = _rn(NH_K * 128, scale=0.1, dtype=torch.float32)
            sd[f"{p}.kda_reader.A_log"] = torch.full((NH_K,), -1.5, dtype=torch.float32)
            sd[f"{p}.kda_reader.o_norm.weight"] = _ones(128)
            sd[f"{p}.kda_reader.o_proj.weight"] = _rn(H, NH_K * 128)
            sd[f"{p}.clsm_gate.base_scale"] = torch.full((H,), 0.15, dtype=torch.float32)
            sd[f"{p}.clsm_gate.sink_stat_proj.weight"] = _rn(1, NH_D, scale=0.2, dtype=torch.float32)
            sd[f"{p}.clsm_gate.sink_stat_proj.bias"] = torch.zeros((1,), dtype=torch.float32)

        sd[f"{p}.mlp.gate_proj.weight"] = _rn(D_FF, H)
        sd[f"{p}.mlp.up_proj.weight"] = _rn(D_FF, H)
        sd[f"{p}.mlp.down_proj.weight"] = _rn(H, D_FF)

    sd["norm.weight"] = _ones(H)

    n_hops = len(raw_cfg["qsp_hop_layers"])
    sd["bridge.core_ids"] = torch.arange(raw_cfg["qsp_core_k"], dtype=torch.int64)
    sd["bridge.pfx_q.weight"] = _rn(512, H)
    sd["bridge.pfx_k.weight"] = _rn(512, H)
    sd["bridge.pfx_v.weight"] = _rn(512, H)
    sd["bridge.read_res_scales"] = torch.full((n_hops,), 0.25, dtype=torch.float32)
    sd["bridge.raw_inv_temp"] = torch.full((n_hops,), -2.0, dtype=torch.float32)
    sd["bridge.write_scales"] = torch.full((n_hops,), 0.2, dtype=torch.float32)
    for hi in range(n_hops):
        sd[f"bridge.read_norms.{hi}.weight"] = _ones(H)
        sd[f"bridge.read_gate.{hi}.weight"] = _rn(R_QSP, H)
        sd[f"bridge.read_down.{hi}.weight"] = _rn(R_QSP, H)
        sd[f"bridge.read_up.{hi}.weight"] = _rn(H, R_QSP)
        sd[f"bridge.emb_norms.{hi}.weight"] = _ones(H)
        sd[f"bridge.state_norms.{hi}.weight"] = _ones(H)
        sd[f"bridge.write_projs.{hi}.weight"] = _rn(H, 512)

    sd["tail_corrector.h_norm.weight"] = _ones(H)
    sd["tail_corrector.embed_norm.weight"] = _ones(H)
    sd["tail_corrector.gate_proj.weight"] = _rn(D_TAIL, 2 * H)
    sd["tail_corrector.up_proj.weight"] = _rn(D_TAIL, 2 * H)
    sd["tail_corrector.down_proj.weight"] = _rn(H, D_TAIL)
    return sd


def _make_mini_inputs(
    cfg: Glm53DSpine2Config,
    bs: int,
    dev: torch.device,
    *,
    local_kda_heads: int = 16,
    tp_rank: int = 0,
    kv_mode: str = "packed_528_fp8",
    seed: int = 99,
):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    H = cfg.hidden_size
    K_sel = cfg.k_sel
    n_slots = 512

    descs = {}
    sels = {}
    cnts = {}
    keepalive = []
    for lid in cfg.dsa_target_layers:
        raw_f = torch.randn((n_slots, 512), generator=g, dtype=torch.float32) * 0.15
        if kv_mode == "bf16":
            buf = raw_f.to(dtype=torch.bfloat16, device=dev)
            descs[lid] = DSAKVPoolDesc.from_mla_pool_buffer(buf, page_size=1)
        elif kv_mode == "fp8_512_paged4d":
            gsc = 0.05
            buf = (raw_f / gsc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(n_slots // 16, 16, 1, 512).to(dev)
            descs[lid] = DSAKVPoolDesc.from_mla_pool_buffer(buf, k_global_scale=gsc, page_size=16, quant_name="fp8")
        elif kv_mode == "packed_528_fp8":
            r4 = raw_f.view(n_slots, 4, 128)
            sc = (r4.abs().amax(dim=-1) / 448.0).clamp_min(1e-6)
            qf = (r4 / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(n_slots, 512)
            u8 = torch.empty((n_slots, 1, 528), dtype=torch.uint8)
            u8[:, 0, :512] = qf.view(torch.uint8)
            u8[:, 0, 512:528] = sc.contiguous().view(torch.uint8).view(n_slots, 16)
            buf = u8.to(dev).view(torch.float8_e4m3fn)
            descs[lid] = DSAKVPoolDesc.from_mla_pool_buffer(buf, page_size=1, quant_name="fp8")
        elif kv_mode in ("mxfp4", "nvfp4"):
            # Pack 512 FP4 E2M1 codes -> 256 bytes + 32 block-16 scales
            u8_kv = torch.randint(0, 255, (n_slots, 1, 256), generator=g, dtype=torch.uint8).to(dev)
            if kv_mode == "mxfp4":
                sc_u8 = torch.full((n_slots, 1, 32), 124, dtype=torch.uint8, device=dev)  # 2^(124-127)=0.125
                descs[lid] = DSAKVPoolDesc.from_mla_pool_buffer(
                    u8_kv, kv_scale_buf=sc_u8, page_size=1, quant_name="fp4_mx_block16"
                )
            else:
                sc_f8 = torch.full((n_slots, 1, 32), 0.25, dtype=torch.float32, device=dev).to(torch.float8_e4m3fn)
                descs[lid] = DSAKVPoolDesc.from_mla_pool_buffer(
                    u8_kv, kv_scale_buf=sc_f8, k_global_scale=0.5, page_size=1, quant_name="nvfp4"
                )
            buf = (u8_kv, sc_u8 if kv_mode == "mxfp4" else sc_f8)
        else:
            raise ValueError(kv_mode)
        keepalive.append(buf)
        sel = torch.arange(bs * K_sel, device=dev, dtype=torch.int32).view(bs, K_sel) % (n_slots - 8)
        sels[lid] = sel
        cnts[lid] = torch.full((bs,), K_sel - 8, device=dev, dtype=torch.int32)

    kh0 = tp_rank * local_kda_heads
    kh1 = kh0 + local_kda_heads
    kda_pools = {}
    for lid in cfg.required_kda_layers:
        full_s = (torch.randn((bs + 4, cfg.kda_num_heads, 128, 128), generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        kda_pools[lid] = full_s[:, kh0:kh1].contiguous().to(dev)

    return {
        "anc_tok": torch.randint(10, cfg.vocab_size - 10, (bs,), generator=g, dtype=torch.int64).to(dev),
        "anc_pos": torch.full((bs,), 128, device=dev, dtype=torch.int64),
        "valid_prev": torch.ones((bs,), device=dev, dtype=torch.bool),
        "h_prev": (torch.randn((bs, H), generator=g) * 0.1).to(dtype=torch.bfloat16, device=dev),
        "aux_prev": (torch.randn((bs, 5, H), generator=g) * 0.1).to(dtype=torch.bfloat16, device=dev),
        "dsa_kv_descs": descs,
        "dsa_sel_slots": sels,
        "dsa_sel_cnts": cnts,
        "kda_ssm_pools": kda_pools,
        "kda_mamba_slots": torch.arange(bs, device=dev, dtype=torch.int32),
        "kda_bnd_x": {
            lid: (torch.randn((bs, 3, H), generator=g) * 0.1).to(dtype=torch.bfloat16, device=dev)
            for lid in cfg.required_kda_layers
        },
        "kda_bnd_valid": torch.ones((bs, 3), device=dev, dtype=torch.bool),
        "_keepalive": keepalive,
    }


# ============================================================================
# 1. Draft-Only Boundary Audit (Zero Target Model Intrusion)
# ============================================================================


def test_worker_preserves_target_logits_processor_boundary():
    targets = [
        REPO_ROOT / "sglang_dspine" / "glm53" / "config.py",
        REPO_ROOT / "sglang_dspine" / "glm53" / "kernels.py",
        REPO_ROOT / "sglang_dspine" / "glm53" / "sampling_graph.py",
        REPO_ROOT / "sglang_dspine" / "glm53" / "worker.py",
        REPO_ROOT / "sglang_dspine" / "models" / "glm53_dspine2.py",
        REPO_ROOT / "sglang_dspine" / "hw_profile.py",
        REPO_ROOT / "sglang_dspine" / "fp8_gemm.py",
    ]
    forbidden_target_hooks = (
        "defer_verify_gather",
        "deferred_argmax",
        "finish_deferred_gather",
    )

    for fp in targets:
        assert fp.is_file(), f"Expected source file missing: {fp}"
        txt = fp.read_text(encoding="utf-8")
        for intr in forbidden_target_hooks:
            assert intr not in txt, f"Target LogitsProcessor mutation {intr!r} found in {fp}"


# ============================================================================
# 2. Universal Hardware Capability Tiering (`GPUProfile`)
# ============================================================================


def test_hardware_profile_tiering_and_env_overrides(monkeypatch):
    gib = 1024 ** 3
    clear_hw_profile_cache()
    # High-SM Hopper -> compute tier
    p_comp = build_profile_from_specs(cc_major=9, cc_minor=0, num_sms=132, total_vram_bytes=80 * gib)
    assert p_comp.category == "compute" and p_comp.supports_fp8 and p_comp.use_sm90_colmajor_fp8

    # Bandwidth-oriented medium-SM Hopper -> inference tier (enables Skinny FP8 GEMM by default)
    p_inf = build_profile_from_specs(cc_major=9, cc_minor=0, num_sms=78, total_vram_bytes=96 * gib)
    assert p_inf.category == "inference" and p_inf.supports_fp8 and p_inf.use_skinny_fp8_gemm

    # Ampere SM80 -> supports_fp8 is False, Marlin FP4 remains supported
    p_amp = build_profile_from_specs(cc_major=8, cc_minor=0, num_sms=108, total_vram_bytes=80 * gib)
    assert not p_amp.supports_fp8 and not p_amp.use_skinny_fp8_gemm and p_amp.supports_marlin_fp4

    # Integrated / small-VRAM -> edge tier
    p_edge = build_profile_from_specs(cc_major=8, cc_minor=7, num_sms=16, total_vram_bytes=16 * gib, is_integrated=True)
    assert p_edge.category == "edge" and p_edge.gue_cache_mode == "off"

    # Environment variable override `SGLANG_DSPINE2_GPU_PROFILE`
    monkeypatch.setenv("SGLANG_DSPINE2_GPU_PROFILE", "compute")
    clear_hw_profile_cache()
    p_ov = get_draft_hw_profile(torch.device("cpu"))
    assert p_ov.category == "compute"
    clear_hw_profile_cache()


# ============================================================================
# 3. Arbitrary `block_size >= 2` (`B_PROP = 1..9`) & Online vs Static Cropping
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused Triton kernels")
@pytest.mark.parametrize("block_size", [2, 3, 5, 6, 8, 10])
def test_arbitrary_block_size_fused_vs_reference(block_size: int, monkeypatch):
    monkeypatch.setenv("SGLANG_DSPINE2_GUE_CACHE", "off")
    dev = torch.device("cuda:0")
    raw_cfg = _make_mini_glm53_raw_cfg(block_size=block_size)
    hf_cfg = _build_test_hf_config(raw_cfg)
    sd = _make_mini_state_dict(raw_cfg, seed=100 + block_size)

    g = torch.Generator(device="cpu").manual_seed(77)
    emb = (torch.randn((raw_cfg["vocab_size"], raw_cfg["hidden_size"]), generator=g) * 0.02).to(dtype=torch.bfloat16, device=dev)
    head = (torch.randn((raw_cfg["vocab_size"], raw_cfg["hidden_size"]), generator=g) * 0.04).to(dtype=torch.bfloat16, device=dev)

    m = Glm53DSpine2DraftModel(hf_cfg).to(dev)
    m.load_weights(sd.items())
    m.bind_target_vocab_and_pack(emb, head, device=dev, use_fp8=False, max_bs=4)
    inp = _make_mini_inputs(m.cfg, bs=3, dev=dev)

    ref_toks, _, ref_h = m.forward_reference(
        anc_tok=inp["anc_tok"],
        valid_prev=inp["valid_prev"],
        h_prev=inp["h_prev"],
        aux_prev=inp["aux_prev"],
        dsa_kv_descs=inp["dsa_kv_descs"],
        dsa_sel_slots=inp["dsa_sel_slots"],
        dsa_sel_cnts=inp["dsa_sel_cnts"],
        kda_ssm_pools=inp["kda_ssm_pools"],
        kda_mamba_slots=inp["kda_mamba_slots"],
        kda_bnd_x=inp["kda_bnd_x"],
        kda_bnd_valid=inp["kda_bnd_valid"],
        return_hidden=True,
    )
    fast_toks = m.forward_draft_step(
        anc_tok=inp["anc_tok"],
        anc_pos=inp["anc_pos"],
        valid_prev=inp["valid_prev"],
        h_prev=inp["h_prev"],
        aux_prev=inp["aux_prev"],
        dsa_kv_descs=inp["dsa_kv_descs"],
        dsa_sel_slots=inp["dsa_sel_slots"],
        dsa_sel_cnts=inp["dsa_sel_cnts"],
        kda_ssm_pools=inp["kda_ssm_pools"],
        kda_mamba_slots=inp["kda_mamba_slots"],
        kda_bnd_x=inp["kda_bnd_x"],
        kda_bnd_valid=inp["kda_bnd_valid"],
        sampling_mode="greedy",
    )
    assert fast_toks.shape == (3, block_size - 1)
    cos = F.cosine_similarity(ref_h.float().reshape(1, -1), m._ws.hn_buf[:3].float().reshape(1, -1)).item()
    assert cos > 0.9999, f"block_size={block_size} hidden cosine {cos} < 0.9999"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("crop_k", [2, 5, 6])
def test_online_causal_cropping_matches_static_cropped_export_bit_exact(crop_k: int, monkeypatch):
    monkeypatch.setenv("SGLANG_DSPINE2_GUE_CACHE", "off")
    dev = torch.device("cuda:0")
    raw_cfg8 = _make_mini_glm53_raw_cfg(block_size=8)
    hf_cfg8 = _build_test_hf_config(raw_cfg8)
    sd8 = _make_mini_state_dict(raw_cfg8, seed=2026)

    g = torch.Generator(device="cpu").manual_seed(88)
    emb = (torch.randn((raw_cfg8["vocab_size"], raw_cfg8["hidden_size"]), generator=g) * 0.02).to(dtype=torch.bfloat16, device=dev)
    head = (torch.randn((raw_cfg8["vocab_size"], raw_cfg8["hidden_size"]), generator=g) * 0.04).to(dtype=torch.bfloat16, device=dev)

    # Path 1: B=8 checkpoint loaded with online causal crop `active_block_size=crop_k`
    m_online = Glm53DSpine2DraftModel(hf_cfg8, active_block_size=crop_k).to(dev)
    m_online.load_weights((k, v.clone()) for k, v in sd8.items())
    m_online.bind_target_vocab_and_pack(emb, head, device=dev, use_fp8=True, max_bs=4)

    # Path 2: Static cropped export `--block-size crop_k`
    sd_static = _crop_test_bf16_state_dict(sd8, raw_cfg8, block_size_override=crop_k)
    hf_static = _build_test_hf_config(raw_cfg8, block_size_override=crop_k)
    m_static = Glm53DSpine2DraftModel(hf_static).to(dev)
    m_static.load_weights(sd_static.items())
    m_static.bind_target_vocab_and_pack(emb, head, device=dev, use_fp8=True, max_bs=4)

    inp = _make_mini_inputs(m_online.cfg, bs=3, dev=dev)
    kw = dict(
        anc_tok=inp["anc_tok"],
        anc_pos=inp["anc_pos"],
        valid_prev=inp["valid_prev"],
        h_prev=inp["h_prev"],
        aux_prev=inp["aux_prev"],
        dsa_kv_descs=inp["dsa_kv_descs"],
        dsa_sel_slots=inp["dsa_sel_slots"],
        dsa_sel_cnts=inp["dsa_sel_cnts"],
        kda_ssm_pools=inp["kda_ssm_pools"],
        kda_mamba_slots=inp["kda_mamba_slots"],
        kda_bnd_x=inp["kda_bnd_x"],
        kda_bnd_valid=inp["kda_bnd_valid"],
        sampling_mode="greedy",
    )
    out_on = m_online.forward_draft_step(**kw)
    out_st = m_static.forward_draft_step(**kw)
    assert torch.equal(out_on, out_st), f"Online vs static crop mismatch at K={crop_k}"


# ============================================================================
# 4. All 4 Target MLA / DSA KV Cache Formats
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kv_mode", ["bf16", "fp8_512_paged4d", "packed_528_fp8", "mxfp4", "nvfp4"])
def test_all_dsa_mla_kv_pool_formats_parity(kv_mode: str, monkeypatch):
    monkeypatch.setenv("SGLANG_DSPINE2_GUE_CACHE", "off")
    dev = torch.device("cuda:0")
    raw_cfg = _make_mini_glm53_raw_cfg(block_size=6)
    hf_cfg = _build_test_hf_config(raw_cfg)
    sd = _make_mini_state_dict(raw_cfg, seed=303)

    g = torch.Generator(device="cpu").manual_seed(304)
    emb = (torch.randn((raw_cfg["vocab_size"], raw_cfg["hidden_size"]), generator=g) * 0.02).to(dtype=torch.bfloat16, device=dev)
    head = (torch.randn((raw_cfg["vocab_size"], raw_cfg["hidden_size"]), generator=g) * 0.04).to(dtype=torch.bfloat16, device=dev)

    m = Glm53DSpine2DraftModel(hf_cfg).to(dev)
    m.load_weights(sd.items())
    m.bind_target_vocab_and_pack(emb, head, device=dev, use_fp8=False, max_bs=4)
    inp = _make_mini_inputs(m.cfg, bs=2, dev=dev, kv_mode=kv_mode)

    _, _, ref_h = m.forward_reference(
        anc_tok=inp["anc_tok"],
        valid_prev=inp["valid_prev"],
        h_prev=inp["h_prev"],
        aux_prev=inp["aux_prev"],
        dsa_kv_descs=inp["dsa_kv_descs"],
        dsa_sel_slots=inp["dsa_sel_slots"],
        dsa_sel_cnts=inp["dsa_sel_cnts"],
        kda_ssm_pools=inp["kda_ssm_pools"],
        kda_mamba_slots=inp["kda_mamba_slots"],
        kda_bnd_x=inp["kda_bnd_x"],
        kda_bnd_valid=inp["kda_bnd_valid"],
        return_hidden=True,
    )
    m.forward_draft_step(
        anc_tok=inp["anc_tok"],
        anc_pos=inp["anc_pos"],
        valid_prev=inp["valid_prev"],
        h_prev=inp["h_prev"],
        aux_prev=inp["aux_prev"],
        dsa_kv_descs=inp["dsa_kv_descs"],
        dsa_sel_slots=inp["dsa_sel_slots"],
        dsa_sel_cnts=inp["dsa_sel_cnts"],
        kda_ssm_pools=inp["kda_ssm_pools"],
        kda_mamba_slots=inp["kda_mamba_slots"],
        kda_bnd_x=inp["kda_bnd_x"],
        kda_bnd_valid=inp["kda_bnd_valid"],
        sampling_mode="greedy",
    )
    cos = F.cosine_similarity(ref_h.float().reshape(1, -1), m._ws.hn_buf[:2].float().reshape(1, -1)).item()
    assert cos > 0.9999, f"KV mode {kv_mode} hidden cosine {cos} < 0.9999"


# ============================================================================
# 5. Offline Quantized (`FP8` & `MXFP4`) + Online BF16 Dual Loading & Fallback
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("recipe,use_fp8_runtime", [("fp8", True), ("fp8", False), ("mxfp4", True), ("mxfp4", False)])
def test_offline_quantized_loading_and_bf16_fallback(recipe: str, use_fp8_runtime: bool, monkeypatch):
    monkeypatch.setenv("SGLANG_DSPINE2_GUE_CACHE", "on")
    dev = torch.device("cuda:0")
    raw_cfg = _make_mini_glm53_raw_cfg(block_size=6)
    sd_bf16 = _make_mini_state_dict(raw_cfg, seed=505)

    sd_q, counts = _build_synthetic_prequant_sd(
        sd_bf16, quant_recipe=recipe, mxfp4_tail=(recipe == "mxfp4"), device=dev
    )
    if recipe == "mxfp4":
        assert counts["mxfp4"] > 0
    assert counts["fp8_3d"] == 4  # 2 layers * (w_kc + w_vc)

    hf_q = _build_test_hf_config(raw_cfg, quant_recipe=recipe, mxfp4_tail=(recipe == "mxfp4"))
    g = torch.Generator(device="cpu").manual_seed(506)
    emb = (torch.randn((raw_cfg["vocab_size"], raw_cfg["hidden_size"]), generator=g) * 0.02).to(dtype=torch.bfloat16, device=dev)
    head = (torch.randn((raw_cfg["vocab_size"], raw_cfg["hidden_size"]), generator=g) * 0.04).to(dtype=torch.bfloat16, device=dev)

    # Simulate SM75/CPU-class BF16 fallback when `use_fp8_runtime=False` (disables both FP8 and Marlin)
    prof = get_draft_hw_profile(dev)
    if not use_fp8_runtime:
        prof = dataclasses.replace(prof, cc_major=7, cc_minor=5, use_skinny_fp8_gemm=False)
        assert not prof.supports_fp8 and not prof.supports_marlin_fp4

    m_q = Glm53DSpine2DraftModel(hf_q).to(dev)
    m_q.load_weights(sd_q.items())
    m_q.bind_target_vocab_and_pack(emb, head, device=dev, use_fp8=use_fp8_runtime, max_bs=4, hw_profile=prof)
    assert m_q._has_gue_cache

    m_ref = Glm53DSpine2DraftModel(_build_test_hf_config(raw_cfg)).to(dev)
    m_ref.load_weights(sd_bf16.items())
    m_ref.bind_target_vocab_and_pack(emb, head, device=dev, use_fp8=False, max_bs=4)

    inp = _make_mini_inputs(m_q.cfg, bs=2, dev=dev)
    _, _, h_bf16 = m_ref.forward_reference(
        anc_tok=inp["anc_tok"],
        valid_prev=inp["valid_prev"],
        h_prev=inp["h_prev"],
        aux_prev=inp["aux_prev"],
        dsa_kv_descs=inp["dsa_kv_descs"],
        dsa_sel_slots=inp["dsa_sel_slots"],
        dsa_sel_cnts=inp["dsa_sel_cnts"],
        kda_ssm_pools=inp["kda_ssm_pools"],
        kda_mamba_slots=inp["kda_mamba_slots"],
        kda_bnd_x=inp["kda_bnd_x"],
        kda_bnd_valid=inp["kda_bnd_valid"],
        return_hidden=True,
    )
    _, _, h_q_ref = m_q.forward_reference(
        anc_tok=inp["anc_tok"],
        valid_prev=inp["valid_prev"],
        h_prev=inp["h_prev"],
        aux_prev=inp["aux_prev"],
        dsa_kv_descs=inp["dsa_kv_descs"],
        dsa_sel_slots=inp["dsa_sel_slots"],
        dsa_sel_cnts=inp["dsa_sel_cnts"],
        kda_ssm_pools=inp["kda_ssm_pools"],
        kda_mamba_slots=inp["kda_mamba_slots"],
        kda_bnd_x=inp["kda_bnd_x"],
        kda_bnd_valid=inp["kda_bnd_valid"],
        return_hidden=True,
    )
    toks_q = m_q.forward_draft_step(
        anc_tok=inp["anc_tok"],
        anc_pos=inp["anc_pos"],
        valid_prev=inp["valid_prev"],
        h_prev=inp["h_prev"],
        aux_prev=inp["aux_prev"],
        dsa_kv_descs=inp["dsa_kv_descs"],
        dsa_sel_slots=inp["dsa_sel_slots"],
        dsa_sel_cnts=inp["dsa_sel_cnts"],
        kda_ssm_pools=inp["kda_ssm_pools"],
        kda_mamba_slots=inp["kda_mamba_slots"],
        kda_bnd_x=inp["kda_bnd_x"],
        kda_bnd_valid=inp["kda_bnd_valid"],
        sampling_mode="greedy",
    )
    assert toks_q.shape == (2, 5)
    cos_fast_vs_qref = F.cosine_similarity(h_q_ref.float().reshape(1, -1), m_q._ws.hn_buf[:2].float().reshape(1, -1)).item()
    min_qref_cos = 0.992 if use_fp8_runtime else 0.999
    assert cos_fast_vs_qref > min_qref_cos, (
        f"Recipe {recipe} (fp8_rt={use_fp8_runtime}) fast vs q_ref cosine = {cos_fast_vs_qref}"
    )
    cos_vs_bf16 = F.cosine_similarity(h_bf16.float().reshape(1, -1), m_q._ws.hn_buf[:2].float().reshape(1, -1)).item()
    min_bf16_cos = (0.95 if use_fp8_runtime else 0.98) if recipe == "fp8" else 0.90
    assert cos_vs_bf16 > min_bf16_cos, (
        f"Recipe {recipe} (fp8_rt={use_fp8_runtime}) cosine vs BF16 = {cos_vs_bf16}"
    )


# ============================================================================
# 6. Multi-Rank TP = 1, 2, 4, 8, 16 Lockstep Sharding & Mixed-Batch Sampling
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_tp_sharding_lockstep_and_strided_vocab_topk(tp_size: int, monkeypatch):
    assert tp_size in GLM53_SUPPORTED_TP_SIZES
    monkeypatch.setenv("SGLANG_DSPINE2_GUE_CACHE", "off")
    dev = torch.device("cuda:0")
    raw_cfg = _make_mini_glm53_raw_cfg(block_size=5)
    raw_cfg["tail_intermediate_size"] = 1024
    # 16 heads & d_ff=2048 & vocab=4096 are all cleanly divisible by tp_size up to 16!
    hf_cfg = _build_test_hf_config(
        raw_cfg,
        pass1_topk_cand=raw_cfg["pass1_topk_cand"],
        k_sel=raw_cfg["k_sel"],
        w_loc=raw_cfg["w_loc"],
    )
    sd = _make_mini_state_dict(raw_cfg, seed=707)

    g = torch.Generator(device="cpu").manual_seed(708)
    emb = (torch.randn((raw_cfg["vocab_size"], raw_cfg["hidden_size"]), generator=g) * 0.02).to(dtype=torch.bfloat16, device=dev)
    head = (torch.randn((raw_cfg["vocab_size"], raw_cfg["hidden_size"]), generator=g) * 0.05).to(dtype=torch.bfloat16, device=dev)

    # Single-rank reference
    m1 = Glm53DSpine2DraftModel(hf_cfg).to(dev)
    m1.load_weights((k, v.clone()) for k, v in sd.items())
    m1.bind_target_vocab_and_pack(emb, head, device=dev, use_fp8=False, max_bs=4, tp_rank=0, tp_size=1)
    inp1 = _make_mini_inputs(m1.cfg, bs=2, dev=dev, local_kda_heads=16, tp_rank=0)
    _, _, h1 = m1.forward_reference(
        anc_tok=inp1["anc_tok"],
        valid_prev=inp1["valid_prev"],
        h_prev=inp1["h_prev"],
        aux_prev=inp1["aux_prev"],
        dsa_kv_descs=inp1["dsa_kv_descs"],
        dsa_sel_slots=inp1["dsa_sel_slots"],
        dsa_sel_cnts=inp1["dsa_sel_cnts"],
        kda_ssm_pools=inp1["kda_ssm_pools"],
        kda_mamba_slots=inp1["kda_mamba_slots"],
        kda_bnd_x=inp1["kda_bnd_x"],
        kda_bnd_valid=inp1["kda_bnd_valid"],
        return_hidden=True,
    )

    if tp_size == 1:
        toks1 = m1.forward_draft_step(
            anc_tok=inp1["anc_tok"],
            anc_pos=inp1["anc_pos"],
            valid_prev=inp1["valid_prev"],
            h_prev=inp1["h_prev"],
            aux_prev=inp1["aux_prev"],
            dsa_kv_descs=inp1["dsa_kv_descs"],
            dsa_sel_slots=inp1["dsa_sel_slots"],
            dsa_sel_cnts=inp1["dsa_sel_cnts"],
            kda_ssm_pools=inp1["kda_ssm_pools"],
            kda_mamba_slots=inp1["kda_mamba_slots"],
            kda_bnd_x=inp1["kda_bnd_x"],
            kda_bnd_valid=inp1["kda_bnd_valid"],
            sampling_mode="greedy",
        )
        assert toks1.shape == (2, 4)
        return

    h1_ref = h1.detach().float().cpu()
    del m1, inp1, h1
    gc.collect()
    torch.cuda.empty_cache()

    # Run all `tp_size` rank models lockstep via Python threads + barrier collective!
    import threading

    bar = threading.Barrier(tp_size)
    init_lock = threading.Lock()
    ar_slots: List[Optional[torch.Tensor]] = [None] * tp_size
    ag_slots: List[Optional[torch.Tensor]] = [None] * tp_size
    rank_outs: List[Optional[torch.Tensor]] = [None] * tp_size
    rank_hs: List[Optional[torch.Tensor]] = [None] * tp_size
    errs: List[BaseException] = []

    n_devs = max(1, torch.cuda.device_count())

    def _run_rank(r: int):
        try:
            dev_r = torch.device(f"cuda:{r % n_devs}")
            torch.cuda.set_device(dev_r)
            s = torch.cuda.Stream(device=dev_r)
            with torch.cuda.stream(s):
                def _ar(x: torch.Tensor):
                    ar_slots[r] = x.detach().float().cpu()
                    s.synchronize()
                    bar.wait()
                    tot = sum(ar_slots)  # type: ignore[arg-type]
                    x.copy_(tot.to(device=dev_r, dtype=x.dtype))
                    s.synchronize()
                    bar.wait()

                def _ag(dst: torch.Tensor, src: torch.Tensor):
                    ag_slots[r] = src.detach().cpu()
                    s.synchronize()
                    bar.wait()
                    for src_r in range(tp_size):
                        dst[src_r].copy_(ag_slots[src_r].to(device=dev_r))  # type: ignore[union-attr]
                    s.synchronize()
                    bar.wait()

                with init_lock:
                    emb_r = emb.to(dev_r)
                    head_r = head.to(dev_r)
                    mr = Glm53DSpine2DraftModel(hf_cfg).to(dev_r)
                    mr.load_weights((k, v.clone()) for k, v in sd.items())
                    mr.bind_target_vocab_and_pack(
                        emb_r,
                        head_r,
                        device=dev_r,
                        use_fp8=False,
                        max_bs=2,
                        tp_rank=r,
                        tp_size=tp_size,
                        all_reduce_fn=_ar,
                        all_gather_fn=_ag,
                    )
                    inpr = _make_mini_inputs(mr.cfg, bs=2, dev=dev_r, local_kda_heads=16 // tp_size, tp_rank=r)
                bar.wait()
                out_r = mr.forward_draft_step(
                    anc_tok=inpr["anc_tok"],
                    anc_pos=inpr["anc_pos"],
                    valid_prev=inpr["valid_prev"],
                    h_prev=inpr["h_prev"],
                    aux_prev=inpr["aux_prev"],
                    dsa_kv_descs=inpr["dsa_kv_descs"],
                    dsa_sel_slots=inpr["dsa_sel_slots"],
                    dsa_sel_cnts=inpr["dsa_sel_cnts"],
                    kda_ssm_pools=inpr["kda_ssm_pools"],
                    kda_mamba_slots=inpr["kda_mamba_slots"],
                    kda_bnd_x=inpr["kda_bnd_x"],
                    kda_bnd_valid=inpr["kda_bnd_valid"],
                    sampling_mode="greedy",
                )
                s.synchronize()
                rank_outs[r] = out_r.detach().cpu()
                rank_hs[r] = mr._ws.hn_buf[:2].detach().float().cpu()
        except BaseException as exc:
            errs.append(exc)
            bar.abort()

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errs:
        raise errs[0]

    for r in range(1, tp_size):
        assert torch.equal(rank_outs[0], rank_outs[r]), f"TP={tp_size} rank {r} desynced from rank 0!"
    cos_tp = F.cosine_similarity(h1_ref.reshape(1, -1), rank_hs[0].reshape(1, -1)).item()
    assert cos_tp > 0.9995, f"TP={tp_size} hidden cosine vs TP=1 = {cos_tp}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mixed_batch_stochastic_sampling_and_exact_sampler_graph(monkeypatch):
    monkeypatch.setenv("SGLANG_DSPINE2_GUE_CACHE", "off")
    dev = torch.device("cuda:0")
    raw_cfg = _make_mini_glm53_raw_cfg(block_size=6)
    hf_cfg = _build_test_hf_config(raw_cfg)
    sd = _make_mini_state_dict(raw_cfg, seed=808)

    V = raw_cfg["vocab_size"]
    H = raw_cfg["hidden_size"]
    emb = (torch.randn((V, H), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
    head = (torch.randn((V, H), device=dev, dtype=torch.bfloat16) * 0.04).contiguous()

    m = Glm53DSpine2DraftModel(hf_cfg).to(dev)
    m.load_weights(sd.items())
    m.bind_target_vocab_and_pack(emb, head, device=dev, use_fp8=True, max_bs=8)
    inp = _make_mini_inputs(m.cfg, bs=4, dev=dev)

    # Row 0: greedy; Row 1: pure T=1; Row 2: top_k=12, top_p=0.85; Row 3: min_p=0.10
    temps = torch.tensor([0.0, 1.0, 0.7, 0.9], device=dev, dtype=torch.float32)
    top_ks = torch.tensor([1, -1, 12, 32], device=dev, dtype=torch.int32)
    top_ps = torch.tensor([1.0, 1.0, 0.85, 0.95], device=dev, dtype=torch.float32)
    min_ps = torch.tensor([0.0, 0.0, 0.0, 0.10], device=dev, dtype=torch.float32)
    is_greedy = torch.tensor([True, False, False, False], device=dev, dtype=torch.bool)
    u_rand = torch.full((4, 5), 0.37, device=dev, dtype=torch.float32)

    stoch_toks = m.forward_draft_step(
        anc_tok=inp["anc_tok"],
        anc_pos=inp["anc_pos"],
        valid_prev=inp["valid_prev"],
        h_prev=inp["h_prev"],
        aux_prev=inp["aux_prev"],
        dsa_kv_descs=inp["dsa_kv_descs"],
        dsa_sel_slots=inp["dsa_sel_slots"],
        dsa_sel_cnts=inp["dsa_sel_cnts"],
        kda_ssm_pools=inp["kda_ssm_pools"],
        kda_mamba_slots=inp["kda_mamba_slots"],
        kda_bnd_x=inp["kda_bnd_x"],
        kda_bnd_valid=inp["kda_bnd_valid"],
        sampling_mode="stochastic",
        temps=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        is_greedy_mask=is_greedy,
        u_rand=u_rand,
    ).clone()
    probs = m._ws.cand_probs_out[:4, :, : m._ws.k_cand].clone()
    cids = m._ws.cand_ids_out[:4, :, : m._ws.k_cand].clone()
    assert torch.allclose(probs.sum(dim=-1), torch.ones((4, 5), device=dev), atol=1e-3)
    # Row 0 is greedy -> one-hot probability distribution!
    assert torch.allclose(probs[0].amax(dim=-1), torch.ones((5,), device=dev), atol=1e-5)

    greedy_toks = m.forward_draft_step(
        anc_tok=inp["anc_tok"],
        anc_pos=inp["anc_pos"],
        valid_prev=inp["valid_prev"],
        h_prev=inp["h_prev"],
        aux_prev=inp["aux_prev"],
        dsa_kv_descs=inp["dsa_kv_descs"],
        dsa_sel_slots=inp["dsa_sel_slots"],
        dsa_sel_cnts=inp["dsa_sel_cnts"],
        kda_ssm_pools=inp["kda_ssm_pools"],
        kda_mamba_slots=inp["kda_mamba_slots"],
        kda_bnd_x=inp["kda_bnd_x"],
        kda_bnd_valid=inp["kda_bnd_valid"],
        sampling_mode="greedy",
    )
    assert torch.equal(stoch_toks[0], greedy_toks[0])

    # Exercise Glm53ExactSampler CUDA Graph capture & replay with arbitrary width=6 (`block_size=6`) and vocab_size=4096
    sampler = Glm53ExactSampler(max_bs=16)
    block_tokens = torch.cat([inp["anc_tok"][:, None], stoch_toks], dim=1)
    target_logits = torch.randn((4 * 6, V), device=dev, dtype=torch.bfloat16)
    rng = torch.Generator(device=dev).manual_seed(1234)
    for _ in range(2):
        accept_len, bonus = sampler(
            candidates=block_tokens,
            target_logits=target_logits,
            cand_ids=cids,
            q_cand=probs,
            temps=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            min_ps=min_ps,
            is_greedy=is_greedy,
            max_req_top_k=-1,
            stage1_vals_buf=m._ws.stage1_vals,
            stage1_ids_buf=m._ws.stage1_ids,
            rng=rng,
        )
        assert accept_len.shape == (4,) and bonus.shape == (4,)
        assert ((accept_len >= 0) & (accept_len <= 5)).all()
        assert ((bonus >= 0) & (bonus < V)).all()


# ============================================================================
# 7. Exact Sparse-Probability Rejection Sampler Stationary Distribution
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sparse_prob_rejection_sampler_exact_stationary_law_and_mixed_greedy():
    from sglang_dspine.glm53.sampling_graph import (
        _get_persistent_prob_log_q,
        glm53_sparse_prob_rejection_sample,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(2026)

    # 1. Mixed greedy + temperature parity check across arbitrary block_size=5, V=4096
    bs, b_ver, v_sz, k_cand = 6, 5, 4096, 64
    gamma = b_ver - 1
    t_logits = torch.randn((bs * b_ver, v_sz), device=dev, dtype=torch.float32) * 1.5
    top1_2d = t_logits.argmax(dim=-1).view(bs, b_ver)

    cands = torch.randint(0, v_sz, (bs, b_ver), device=dev, dtype=torch.int64)
    # Row 0 (greedy): force first 2 proposals to match target argmax, 3rd to mismatch
    cands[0, 1] = top1_2d[0, 0]
    cands[0, 2] = top1_2d[0, 1]
    cands[0, 3] = (top1_2d[0, 2] + 1) % v_sz
    # Row 2 (greedy): force all 4 proposals to match target argmax
    cands[2, 1:] = top1_2d[2, :gamma]

    cand_ids = torch.stack(
        [
            torch.randperm(v_sz, device=dev, dtype=torch.int32)[:k_cand]
            for _ in range(bs * gamma)
        ],
        dim=0,
    ).view(bs, gamma, k_cand)
    # Ensure proposed token is in cand_ids for stochastic rows
    cand_ids[:, :, 0] = cands[:, 1:].to(torch.int32)
    raw_q = torch.rand((bs, gamma, k_cand), device=dev, dtype=torch.float32) + 0.05
    q_cand = raw_q / raw_q.sum(dim=-1, keepdim=True)

    temps = torch.tensor([0.0, 1.0, 0.0, 0.8, 1.2, 0.6], device=dev, dtype=torch.float32)
    is_greedy = torch.tensor([True, False, True, False, False, False], device=dev, dtype=torch.bool)
    rng = torch.Generator(device=dev).manual_seed(999)

    acc_len, bonus = glm53_sparse_prob_rejection_sample(
        candidates=cands,
        target_logits=t_logits,
        cand_ids=cand_ids,
        q_cand=q_cand,
        temps=temps,
        is_greedy=is_greedy,
        rng=rng,
        step_seed=77777,
    )
    assert int(acc_len[0].item()) == 2
    assert int(bonus[0].item()) == int(top1_2d[0, 2].item())
    assert int(acc_len[2].item()) == gamma
    assert int(bonus[2].item()) == int(top1_2d[2, gamma].item())

    log_q_buf = _get_persistent_prob_log_q(bs, v_sz, dev)
    assert torch.isneginf(log_q_buf[:bs]).all(), "rej_vocab_log_q scratch must be cleaned back to -inf!"

    # 2. Exact first-token marginal distribution check (p_target preserved under skewed sparse q_cand)
    n_mc = 65536
    v_mc, k_mc = 64, 12
    p_logits_1 = torch.linspace(-2.0, 2.5, v_mc, device=dev, dtype=torch.float32)
    temp_mc = 0.85
    p_true = torch.softmax(p_logits_1 / temp_mc, dim=-1)

    c_ids_1 = torch.tensor([0, 3, 7, 15, 22, 31, 40, 48, 52, 58, 61, 63], device=dev, dtype=torch.int32)
    # Intentionally skewed draft proposal distribution on the 12 shortlist tokens
    q_1 = torch.softmax(torch.linspace(2.0, -1.5, k_mc, device=dev, dtype=torch.float32), dim=-1)

    c_ids_mc = c_ids_1.view(1, 1, k_mc).expand(n_mc, 1, k_mc).contiguous()
    q_mc = q_1.view(1, 1, k_mc).expand(n_mc, 1, k_mc).contiguous()
    sampled_idx = torch.multinomial(q_1, n_mc, replacement=True)
    y0_mc = c_ids_1[sampled_idx].to(torch.int64)
    cands_mc = torch.stack([torch.zeros_like(y0_mc), y0_mc], dim=1)  # [n_mc, 2]
    t_logits_mc = p_logits_1.view(1, v_mc).expand(n_mc * 2, v_mc).contiguous()
    temps_mc = torch.full((n_mc,), temp_mc, device=dev, dtype=torch.float32)
    gr_mc = torch.zeros((n_mc,), device=dev, dtype=torch.bool)

    acc_mc, bon_mc = glm53_sparse_prob_rejection_sample(
        candidates=cands_mc,
        target_logits=t_logits_mc,
        cand_ids=c_ids_mc,
        q_cand=q_mc,
        temps=temps_mc,
        is_greedy=gr_mc,
        rng=rng,
        step_seed=314159,
    )
    first_emitted = torch.where(acc_mc == 1, y0_mc, bon_mc)
    emp_counts = torch.bincount(first_emitted, minlength=v_mc).float() / float(n_mc)
    tv_dist = 0.5 * (emp_counts - p_true).abs().sum().item()
    assert tv_dist < 0.025, f"Rejection sampling marginal TV distance too large: {tv_dist:.4f}"


# ============================================================================
# 8. Cross-Model Routing, Plugin Registration, Exporter Roundtrip & CPU Parity
# ============================================================================


@pytest.fixture(scope="module")
def dspine_algo():
    from sglang.srt.plugins.hook_registry import HookRegistry
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang_dspine import plugin

    plugin.register()
    HookRegistry.apply_hooks()
    return SpeculativeAlgorithm.from_string("dspine")


def _make_compact_cpu_glm53_config_dict() -> dict:
    from sglang_dspine.glm53.config import GLM53_DSPINE2_CONFIG_TAG

    return {
        "architectures": [GLM53_DSPINE2_ARCH],
        "model_type": "glm5_next",
        "hidden_size": 128,
        "vocab_size": 512,
        "num_hidden_layers": 5,
        "intermediate_size": 256,
        "rms_norm_eps": 1e-5,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [5, 14, 24, 33, 42],
            "mask_token_id": 500,
            "zero_draft_kv": True,
        },
        "dspine2_config": {
            "arch": GLM53_DSPINE2_CONFIG_TAG,
            "block_size": 8,
            "num_proposals": 7,
            "target_layer_ids": [5, 14, 24, 33, 42],
            "dsa_target_layers": [27, 31, 35, 39, 43],
            "dsa_num_heads": 16,
            "dsa_q_lora_rank": 64,
            "dsa_kv_lora_rank": 512,
            "dsa_qk_nope_head_dim": 256,
            "dsa_v_head_dim": 256,
            "use_sublayer_conv": True,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "aux_fusion_rank": 32,
            "ctx_slot_rank": 32,
            "use_per_layer_ctx_inject": True,
            "enable_clsm_kda": True,
            "kda_layer_map": [None, None, None, 42, 44],
            "kda_modes": ["none", "none", "none", "inblock_wy", "inblock_wy"],
            "kda_num_heads": 16,
            "kda_head_dim": 128,
            "kda_conv_kernel": 4,
            "kda_lower_bound": -5.0,
            "kda_use_conv_silu": True,
            "clsm_gate_mode": "scalar_sink",
            "clsm_gate_base_init": 0.15,
            "enable_qsp_bridge": True,
            "qsp_core_k": 128,
            "qsp_top_m": 16,
            "qsp_inject_pos": "pre_mlp",
            "qsp_hop_layers": [3, 4],
            "qsp_translator_rank": 32,
            "qsp_spine_dim": 512,
            "qsp_num_heads": 8,
            "qsp_minimal_spine": True,
            "tail_mode": "causal_dual",
            "tail_intermediate_size": 128,
            "tail_num_heads": 8,
            "tail_use_self_attn": False,
            "tail_use_lm_head_emb": False,
            "k_sel": 64,
            "w_loc": 16,
            "pass1_topk_cand": 64,
            "use_fp8_weights": False,
        },
    }


def _build_compact_cpu_glm53_state_dict(
    cfg: Glm53DSpine2Config, *, include_legacy: bool = True
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(20261221)

    def _rn(*shape, dt=torch.bfloat16, scale=0.05):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dt)

    H = cfg.hidden_size
    B = cfg.num_proposals
    n_g = H // cfg.conv_group_size
    sd: dict[str, torch.Tensor] = {}

    for i in range(5):
        sd[f"aux_fusion.norms.{i}.weight"] = torch.ones(H, dtype=torch.bfloat16)
    sd["aux_fusion.down.weight"] = _rn(cfg.aux_fusion_rank, 5 * H)
    sd["aux_fusion.up.weight"] = _rn(H, cfg.aux_fusion_rank)

    sd["mtp_slot0.enorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    sd["mtp_slot0.hnorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    sd["mtp_slot0.eh_proj.weight"] = _rn(H, 2 * H)
    sd["mtp_slot0.gate"] = _rn(H, scale=0.2)

    sd["slot_init.slot_embed"] = _rn(B - 1, H)
    sd["slot_init.enorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    sd["slot_init.hnorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    sd["slot_init.down.weight"] = _rn((B - 1) * cfg.ctx_slot_rank, 2 * H)
    sd["slot_init.up"] = _rn(B - 1, cfg.ctx_slot_rank, H)

    sd["context_proj.weight"] = _rn(H, 6 * H)
    sd["layer_fusion_weights"] = _rn(5, 6, dt=torch.float32, scale=0.5)
    sd["context_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)

    kda_d = cfg.kda_num_heads * cfg.kda_head_dim
    for li in range(cfg.num_hidden_layers):
        p = f"layers.{li}"
        sd[f"{p}.ctx_inject_proj.weight"] = _rn(H, H)
        sd[f"{p}.ctx_inject_gate"] = _rn(H, scale=0.2)
        sd[f"{p}.input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        sd[f"{p}.post_attention_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)

        for cname in ("attn_conv", "mlp_conv"):
            base = torch.zeros(2, 2, H, dtype=torch.bfloat16)
            base[:, 0, :] = 1.0
            base[:, 1, :] = 0.05
            sd[f"{p}.{cname}.base_kernel"] = base
            sd[f"{p}.{cname}.kernel_projection.weight"] = _rn(4 * n_g, H, scale=0.02)

        sd[f"{p}.dsa_reader.q_a_proj.weight"] = _rn(cfg.dsa_q_lora_rank, H)
        sd[f"{p}.dsa_reader.q_a_layernorm.weight"] = torch.ones(
            cfg.dsa_q_lora_rank, dtype=torch.bfloat16
        )
        sd[f"{p}.dsa_reader.q_b_proj.weight"] = _rn(
            cfg.dsa_num_heads * cfg.dsa_qk_nope_head_dim, cfg.dsa_q_lora_rank
        )
        sd[f"{p}.dsa_reader.kv_a_proj.weight"] = _rn(cfg.dsa_kv_lora_rank, H)
        sd[f"{p}.dsa_reader.kv_a_layernorm.weight"] = torch.ones(
            cfg.dsa_kv_lora_rank, dtype=torch.bfloat16
        )
        sd[f"{p}.dsa_reader.w_kc"] = _rn(
            cfg.dsa_num_heads, cfg.dsa_qk_nope_head_dim, cfg.dsa_kv_lora_rank
        )
        sd[f"{p}.dsa_reader.w_vc"] = _rn(
            cfg.dsa_num_heads, cfg.dsa_v_head_dim, cfg.dsa_kv_lora_rank
        )
        sd[f"{p}.dsa_reader.o_proj.weight"] = _rn(
            H, cfg.dsa_num_heads * cfg.dsa_v_head_dim
        )
        sd[f"{p}.dsa_reader.sink_logits"] = _rn(
            cfg.dsa_num_heads, dt=torch.float32, scale=0.3
        )

        if cfg.kda_layer_map[li] is not None:
            sd[f"{p}.kda_reader.q_proj.weight"] = _rn(kda_d, H)
            sd[f"{p}.kda_reader.k_proj.weight"] = _rn(kda_d, H)
            sd[f"{p}.kda_reader.v_proj.weight"] = _rn(kda_d, H)
            sd[f"{p}.kda_reader.b_proj.weight"] = _rn(cfg.kda_num_heads, H)
            sd[f"{p}.kda_reader.f_a_proj.weight"] = _rn(cfg.kda_head_dim, H)
            sd[f"{p}.kda_reader.f_b_proj.weight"] = _rn(kda_d, cfg.kda_head_dim)
            sd[f"{p}.kda_reader.g_a_proj.weight"] = _rn(cfg.kda_head_dim, H)
            sd[f"{p}.kda_reader.g_b_proj.weight"] = _rn(kda_d, cfg.kda_head_dim)
            sd[f"{p}.kda_reader.q_conv_weight"] = _rn(kda_d, 1, 4, dt=torch.float32)
            sd[f"{p}.kda_reader.k_conv_weight"] = _rn(kda_d, 1, 4, dt=torch.float32)
            sd[f"{p}.kda_reader.v_conv_weight"] = _rn(kda_d, 1, 4, dt=torch.float32)
            sd[f"{p}.kda_reader.A_log"] = _rn(
                1, 1, cfg.kda_num_heads, 1, dt=torch.float32, scale=0.2
            )
            sd[f"{p}.kda_reader.dt_bias"] = _rn(kda_d, dt=torch.float32, scale=0.2)
            sd[f"{p}.kda_reader.o_norm.weight"] = torch.ones(
                cfg.kda_head_dim, dtype=torch.bfloat16
            )
            sd[f"{p}.kda_reader.o_proj.weight"] = _rn(H, kda_d)
            sd[f"{p}.clsm_gate.base_scale"] = torch.full(
                (H,), 0.18, dtype=torch.float32
            )
            sd[f"{p}.clsm_gate.sink_stat_proj.weight"] = _rn(
                1, cfg.dsa_num_heads, dt=torch.float32, scale=0.25
            )
            sd[f"{p}.clsm_gate.sink_stat_proj.bias"] = torch.tensor(
                [0.12], dtype=torch.float32
            )
            if include_legacy:
                sd[f"{p}.clsm_gate.h_down.weight"] = _rn(32, H)
                sd[f"{p}.clsm_gate.gate_up.weight"] = _rn(H, 32)

        sd[f"{p}.mlp.gate_proj.weight"] = _rn(cfg.dense_intermediate_size, H)
        sd[f"{p}.mlp.up_proj.weight"] = _rn(cfg.dense_intermediate_size, H)
        sd[f"{p}.mlp.down_proj.weight"] = _rn(H, cfg.dense_intermediate_size)

    sd["norm.weight"] = torch.ones(H, dtype=torch.bfloat16)

    n_hops = len(cfg.qsp_hop_layers)
    sd["bridge.core_ids"] = torch.arange(1, 1 + cfg.qsp_core_k, dtype=torch.int64)
    sd["bridge.pfx_q.weight"] = _rn(cfg.qsp_spine_dim, H)
    sd["bridge.pfx_k.weight"] = _rn(cfg.qsp_spine_dim, H)
    sd["bridge.pfx_v.weight"] = _rn(cfg.qsp_spine_dim, H)
    sd["bridge.read_res_scales"] = torch.full((n_hops,), 0.25, dtype=torch.float32)
    sd["bridge.raw_inv_temp"] = torch.full((n_hops,), -0.5, dtype=torch.float32)
    sd["bridge.write_scales"] = torch.full((n_hops,), 0.12, dtype=torch.float32)
    for hi in range(n_hops):
        sd[f"bridge.read_norms.{hi}.weight"] = torch.ones(H, dtype=torch.bfloat16)
        sd[f"bridge.read_gate.{hi}.weight"] = _rn(cfg.qsp_translator_rank, H)
        sd[f"bridge.read_down.{hi}.weight"] = _rn(cfg.qsp_translator_rank, H)
        sd[f"bridge.read_up.{hi}.weight"] = _rn(H, cfg.qsp_translator_rank)
        sd[f"bridge.emb_norms.{hi}.weight"] = torch.ones(H, dtype=torch.bfloat16)
        sd[f"bridge.state_norms.{hi}.weight"] = torch.ones(H, dtype=torch.bfloat16)
        sd[f"bridge.write_projs.{hi}.weight"] = _rn(H, cfg.qsp_spine_dim)
        if include_legacy:
            sd[f"bridge.cluster_routers.{hi}.weight"] = _rn(32, H)
            sd[f"bridge.ctx_mods.{hi}.weight"] = _rn(cfg.qsp_spine_dim, H)
            sd[f"bridge.steer_e_projs.{hi}.weight"] = _rn(cfg.qsp_spine_dim, H)
            sd[f"bridge.steer_out_projs.{hi}.weight"] = _rn(H, 2 * cfg.qsp_spine_dim)

    if include_legacy:
        sd["bridge.centroids_unit"] = _rn(32, H)
        sd["bridge.cluster_token_ids"] = torch.zeros((32, 16), dtype=torch.int32)
        sd["bridge.adj_v.weight"] = _rn(cfg.qsp_spine_dim, H)
        sd["bridge.gate_q.weight"] = _rn(cfg.qsp_spine_dim, H)
        sd["bridge.gate_e.weight"] = _rn(cfg.qsp_spine_dim, H)
        sd["bridge.gate_biases"] = torch.zeros(
            (n_hops, cfg.qsp_spine_dim), dtype=torch.float32
        )
        sd["bridge.innov_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        sd["bridge.innov_down.weight"] = _rn(
            cfg.qsp_translator_rank, H + cfg.qsp_spine_dim
        )
        sd["bridge.innov_up.weight"] = _rn(H, cfg.qsp_translator_rank)
        sd["tail_corrector.lm_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        sd["tail_corrector.pfx_q.weight"] = _rn(H, H)

    sd["tail_corrector.h_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    sd["tail_corrector.embed_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    sd["tail_corrector.gate_proj.weight"] = _rn(cfg.tail_intermediate_size, 2 * H)
    sd["tail_corrector.up_proj.weight"] = _rn(cfg.tail_intermediate_size, 2 * H)
    sd["tail_corrector.down_proj.weight"] = _rn(H, cfg.tail_intermediate_size)
    return sd


def test_three_way_config_detection_non_collision():
    from sglang_dspine.deepseek_v4.config import (
        DEEPSEEK_V4_DSPINE2_ARCH,
        is_deepseek_v4_dspine2_draft_config,
    )
    from sglang_dspine.glm53.config import (
        GLM53_DSPINE2_CONFIG_TAG,
        is_glm53_dspine2_draft_config,
    )
    from sglang_dspine.qwen4.config import is_qwen4_dspine2_draft_config

    glm_cfg = {
        "architectures": [GLM53_DSPINE2_ARCH],
        "model_type": "glm5_next",
        "dspine2_config": {
            "arch": GLM53_DSPINE2_CONFIG_TAG,
            "block_size": 8,
            "dsa_target_layers": [27, 31, 35, 39, 43],
            "kda_layer_map": [None, None, None, 42, 44],
        },
    }
    dsv4_cfg = {
        "architectures": [DEEPSEEK_V4_DSPINE2_ARCH],
        "model_type": "deepseek_v41",
        "dspine2_config": {"arch": "deepseek_v4_dspine2", "block_size": 8},
    }
    qwen4_cfg = {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "model_type": "qwen3",
        "dspine2_config": {"block_size": 8},
    }

    assert is_glm53_dspine2_draft_config(glm_cfg) is True
    assert is_deepseek_v4_dspine2_draft_config(glm_cfg) is False
    assert is_qwen4_dspine2_draft_config(glm_cfg) is False

    assert is_deepseek_v4_dspine2_draft_config(dsv4_cfg) is True
    assert is_glm53_dspine2_draft_config(dsv4_cfg) is False
    assert is_qwen4_dspine2_draft_config(dsv4_cfg) is False

    assert is_qwen4_dspine2_draft_config(qwen4_cfg) is True
    assert is_glm53_dspine2_draft_config(qwen4_cfg) is False
    assert is_deepseek_v4_dspine2_draft_config(qwen4_cfg) is False

    parsed = Glm53DSpine2Config.from_hf_config(glm_cfg)
    assert parsed.hidden_size == 4096
    assert parsed.vocab_size == 154880
    assert parsed.dense_intermediate_size == 12288
    assert parsed.required_dsa_layers == (27, 31, 35, 39, 43)
    assert parsed.required_kda_layers == (42, 44)
    assert parsed.clsm_gate_mode == "scalar_sink"
    assert parsed.qsp_hop_layers == (3, 4)
    assert parsed.qsp_top_m == 16
    assert parsed.tail_use_self_attn is False
    assert parsed.tail_use_lm_head_emb is False


def test_plugin_registration_and_server_args_routing(tmp_path: Path, dspine_algo):
    import json
    import types
    from unittest import mock

    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.models.registry import ModelRegistry
    from sglang_dspine import plugin
    from sglang_dspine.glm53.config import GLM53_DSPINE2_CONFIG_TAG
    from sglang_dspine.glm53.worker import Glm53DSpine2Worker
    from sglang_dspine.qwen4 import request_guard as q4_guard
    from sglang_dspine.spec import (
        handle_dspine_server_args,
        is_deepseek_v4_dspine2_active,
        map_dspine_draft_architecture,
        worker_factory,
    )

    assert ModelRegistry.models.get(GLM53_DSPINE2_ARCH) is Glm53DSpine2DraftModel

    draft_dir = tmp_path / "glm53_draft"
    draft_dir.mkdir()
    cfg_dict = _make_compact_cpu_glm53_config_dict()
    (draft_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    hf_ns = types.SimpleNamespace(**cfg_dict)
    assert plugin.around_draft_kv_ring_pool_rows(lambda *_: 999, hf_ns) == 0

    dummy_runner = types.SimpleNamespace(
        is_draft_worker=True,
        spec_algorithm=dspine_algo,
        model_config=types.SimpleNamespace(hf_config=hf_ns),
    )
    assert (
        plugin.around_decode_cuda_graph_runner_cls(
            lambda *_: DecodeCudaGraphRunner, dummy_runner
        )
        is DecodeCudaGraphRunner
    )
    assert hasattr(ModelRunner, "_decode_cuda_graph_runner_cls")

    mcfg_bad = types.SimpleNamespace(
        is_draft_model=True,
        speculative_algorithm="DFLASH",
        hf_config=types.SimpleNamespace(
            architectures=["DFlashDraftModel"],
            model_type="glm5_next",
            dspine2_config={"arch": GLM53_DSPINE2_CONFIG_TAG},
        ),
    )
    with pytest.raises(ValueError, match="GLM-5.3 DSpine2"):
        map_dspine_draft_architecture(mcfg_bad)

    mcfg_ok = types.SimpleNamespace(
        is_draft_model=True,
        speculative_algorithm="DSPINE",
        hf_config=types.SimpleNamespace(
            architectures=["DFlashDraftModel"],
            model_type="glm5_next",
            dspine2_config={"arch": GLM53_DSPINE2_CONFIG_TAG},
            is_causal=None,
        ),
    )
    map_dspine_draft_architecture(mcfg_ok)
    assert mcfg_ok.hf_config.architectures[0] == GLM53_DSPINE2_ARCH
    assert mcfg_ok.hf_config.is_causal is True

    sargs = types.SimpleNamespace(
        device="cuda",
        tp_size=8,
        pp_size=1,
        disaggregation_mode="null",
        speculative_algorithm="DSPINE",
        speculative_draft_model_path=str(draft_dir),
        speculative_num_draft_tokens=8,
    )
    assert worker_factory(sargs) is Glm53DSpine2Worker
    sargs_v2 = types.SimpleNamespace(
        **{**sargs.__dict__, "speculative_algorithm": "DSPINE2"}
    )
    assert worker_factory(sargs_v2) is Glm53DSpine2Worker
    with mock.patch("sglang.srt.arg_groups.speculative_hook._handle_dflash"):
        handle_dspine_server_args(sargs)
        handle_dspine_server_args(sargs_v2)
    assert is_deepseek_v4_dspine2_active() is False

    fake_rt = types.SimpleNamespace(
        get_spec=lambda: types.SimpleNamespace(
            speculative_algorithm="DSPINE2",
            speculative_draft_model_path=str(draft_dir),
            speculative_draft_model_revision=None,
        ),
        get_model=lambda: types.SimpleNamespace(trust_remote_code=False),
        get_exec=lambda: types.SimpleNamespace(
            deterministic=types.SimpleNamespace(enable_deterministic_inference=False),
            kernel=types.SimpleNamespace(sampling_backend="flashinfer"),
        ),
        get_serving=lambda: types.SimpleNamespace(preferred_sampling_params=None),
    )
    q4_guard._qwen4_draft.cache_clear()
    try:
        with mock.patch.object(q4_guard, "_runtime", return_value=fake_rt):
            assert (
                q4_guard.after_generate_contract_error(
                    None,
                    {
                        "sampling_params": {"min_new_tokens": 8},
                        "return_hidden_states": True,
                    },
                )
                is None
            )
    finally:
        q4_guard._qwen4_draft.cache_clear()

    sargs_bad_tp = types.SimpleNamespace(**{**sargs.__dict__, "tp_size": 3})
    with pytest.raises(ValueError, match="tp_size"):
        handle_dspine_server_args(sargs_bad_tp)


def test_cpu_reference_forward_and_legacy_weight_filtering():
    cfg_dict = _make_compact_cpu_glm53_config_dict()
    cfg = Glm53DSpine2Config.from_hf_config(cfg_dict)
    raw_sd = _build_compact_cpu_glm53_state_dict(cfg, include_legacy=True)

    model = Glm53DSpine2DraftModel(cfg_dict)
    model.load_weights(raw_sd.items())
    g = torch.Generator().manual_seed(7)
    embed_w = (torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g) * 0.05).to(
        torch.bfloat16
    )
    head_w = (torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g) * 0.05).to(
        torch.bfloat16
    )
    model.bind_target_vocab_and_pack(
        embed_w, head_w, device=torch.device("cpu"), use_fp8=False
    )

    bs = 2
    kv_descs = {
        lid: DSAKVPoolDesc.from_mla_pool_buffer(
            torch.randn(32, 1, 512, generator=g, dtype=torch.bfloat16) * 0.1
        )
        for lid in cfg.dsa_target_layers
    }
    sel_slots = {
        lid: torch.arange(cfg.k_sel, dtype=torch.int32)
        .remainder(32)
        .unsqueeze(0)
        .expand(bs, -1)
        .contiguous()
        for lid in cfg.dsa_target_layers
    }
    ssm_pools = {
        lid: torch.randn(
            4, cfg.kda_num_heads, 128, 128, generator=g, dtype=torch.float32
        )
        * 0.05
        for lid in (42, 44)
    }
    out_toks, cand_ids = model.forward_reference(
        anc_tok=torch.tensor([11, 29], dtype=torch.int64),
        valid_prev=torch.tensor([True, False]),
        h_prev=torch.randn(bs, cfg.hidden_size, generator=g, dtype=torch.bfloat16),
        aux_prev=torch.randn(bs, 5, cfg.hidden_size, generator=g, dtype=torch.bfloat16),
        dsa_kv_descs=kv_descs,
        dsa_sel_slots=sel_slots,
        kda_ssm_pools=ssm_pools,
        kda_mamba_slots=torch.tensor([1, 2], dtype=torch.int32),
        kda_bnd_x={
            42: torch.randn(bs, 3, cfg.hidden_size, generator=g, dtype=torch.bfloat16),
            44: torch.randn(bs, 3, cfg.hidden_size, generator=g, dtype=torch.bfloat16),
        },
        kda_bnd_valid=torch.tensor([[True, True, True], [False, False, False]]),
        kda_k_last=True,
    )
    assert out_toks.shape == (bs, 7)
    assert cand_ids.shape == (bs, 7, cfg.pass1_topk_cand)


def test_channel_wise_kda_nilpotent_wy_matches_sequential_recurrence():
    g_rng = torch.Generator().manual_seed(1234)
    M, B, H, D = 3, 7, 8, 128
    q = torch.randn(M, B, H, D, generator=g_rng, dtype=torch.float32)
    q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)) * (D**-0.5)
    k = torch.randn(M, B, H, D, generator=g_rng, dtype=torch.float32)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    v = torch.randn(M, B, H, D, generator=g_rng, dtype=torch.float32) * 0.5
    g_decay = -5.0 * torch.sigmoid(
        torch.randn(M, B, H, D, generator=g_rng, dtype=torch.float32) * 1.5
    )
    beta = torch.sigmoid(torch.randn(M, B, H, generator=g_rng, dtype=torch.float32))
    s_init_vk = torch.randn(M, H, D, D, generator=g_rng, dtype=torch.float32) * 0.2
    valid_prev = torch.tensor([True, False, True])

    o_seq = torch.empty((M, B, H, D), dtype=torch.float32)
    for m in range(M):
        state_kv = (
            s_init_vk[m].transpose(-1, -2).clone()
            if valid_prev[m]
            else torch.zeros((H, D, D), dtype=torch.float32)
        )
        for t in range(B):
            s_dec = torch.exp(g_decay[m, t]).unsqueeze(-1) * state_kv
            k_t = k[m, t]
            rk_t = torch.einsum("hk,hkv->hv", k_t, s_dec)
            delta_t = beta[m, t].unsqueeze(-1) * (v[m, t] - rk_t)
            state_kv = s_dec + k_t.unsqueeze(-1) * delta_t.unsqueeze(-2)
            o_seq[m, t] = torch.einsum("hk,hkv->hv", q[m, t], state_kv)

    cum_g = g_decay.cumsum(dim=1)
    exp_cg = cum_g.exp()
    s_kv_init = s_init_vk.transpose(-1, -2) * valid_prev.view(M, 1, 1, 1).float()
    r_q = torch.einsum("mbhk,mhkv->mbhv", q * exp_cg, s_kv_init)
    r_k = torch.einsum("mbhk,mhkv->mbhv", k * exp_cg, s_kv_init)

    g_mid = cum_g[:, 3:4, :, :]
    k_plus = (k * (cum_g - g_mid).exp()).permute(0, 2, 1, 3)
    k_minus = (k * (g_mid - cum_g).exp()).permute(0, 2, 1, 3)
    q_plus = (q * (cum_g - g_mid).exp()).permute(0, 2, 1, 3)
    bf = beta.permute(0, 2, 1)
    strict_l = torch.ones((B, B), dtype=torch.bool).tril(-1)
    causal_l = torch.ones((B, B), dtype=torch.bool).tril(0)
    A = -(
        bf.unsqueeze(-1) * torch.matmul(k_plus, k_minus.transpose(-1, -2))
    ).masked_fill(~strict_l.view(1, 1, B, B), 0.0)
    eye = torch.eye(B, dtype=torch.float32).view(1, 1, B, B)
    A2 = torch.matmul(A, A)
    A4 = torch.matmul(A2, A2)
    inv_u = torch.matmul(torch.matmul(eye + A, eye + A2), eye + A4)
    rhs = bf.unsqueeze(-1) * (v.permute(0, 2, 1, 3) - r_k.permute(0, 2, 1, 3))
    delta = torch.matmul(inv_u, rhs)
    qk_m = torch.matmul(q_plus, k_minus.transpose(-1, -2)).masked_fill(
        ~causal_l.view(1, 1, B, B), 0.0
    )
    o_wy = (r_q.permute(0, 2, 1, 3) + torch.matmul(qk_m, delta)).permute(0, 2, 1, 3)

    max_diff = (o_seq - o_wy).abs().max().item()
    assert max_diff < 1e-5, f"Expected < 1e-5 parity, got max_diff={max_diff}"


def test_packed_528b_dsa_kv_pool_desc_and_tp4_sharding_equivalence():
    import threading
    from typing import Optional

    cfg_dict = _make_compact_cpu_glm53_config_dict()
    cfg = Glm53DSpine2Config.from_hf_config(cfg_dict)
    sd = _build_compact_cpu_glm53_state_dict(cfg, include_legacy=False)

    g = torch.Generator().manual_seed(99)
    embed_w = (torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g) * 0.1).to(
        torch.bfloat16
    )
    head_w = (torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g) * 0.5).to(
        torch.bfloat16
    )

    num_slots = 40
    c_bf16 = (torch.randn(num_slots, 4, 128, generator=g) * 0.2).to(torch.bfloat16)
    sc_tile = (c_bf16.float().abs().amax(dim=-1) / 448.0).clamp_min(1e-6)
    q_tile = (
        (c_bf16.float() / sc_tile.unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(num_slots, 512)
    )
    packed_u8 = torch.cat(
        [q_tile.view(torch.uint8), sc_tile.contiguous().view(torch.uint8)], dim=-1
    )
    packed_528 = packed_u8.view(torch.float8_e4m3fn).unsqueeze(1)
    desc_528 = DSAKVPoolDesc.from_mla_pool_buffer(packed_528)
    assert desc_528.kv_quant_mode == 1
    assert desc_528.kv_scale_buf.dtype == torch.float32
    assert desc_528.kv_scale_buf.shape[-1] == 4

    m_tp1 = Glm53DSpine2DraftModel(cfg_dict)
    m_tp1.load_weights(sd.items())
    m_tp1.bind_target_vocab_and_pack(
        embed_w, head_w, device=torch.device("cpu"), use_fp8=False, tp_rank=0, tp_size=1
    )

    tp_size = 4
    tp_models = []
    for r in range(tp_size):
        mr = Glm53DSpine2DraftModel(cfg_dict)
        mr.load_weights(sd.items())
        mr.bind_target_vocab_and_pack(
            embed_w,
            head_w,
            device=torch.device("cpu"),
            use_fp8=False,
            tp_rank=r,
            tp_size=tp_size,
        )
        tp_models.append(mr)

    bs = 2
    kv_descs = {lid: desc_528 for lid in cfg.dsa_target_layers}
    sel_slots = {
        lid: torch.arange(cfg.k_sel, dtype=torch.int32)
        .remainder(num_slots)
        .unsqueeze(0)
        .expand(bs, -1)
        .contiguous()
        for lid in cfg.dsa_target_layers
    }
    sel_cnts = {
        lid: torch.tensor([24, 12], dtype=torch.int32) for lid in cfg.dsa_target_layers
    }
    ssm_full = {
        lid: torch.randn(
            4, cfg.kda_num_heads, 128, 128, generator=g, dtype=torch.float32
        )
        * 0.05
        for lid in (42, 44)
    }
    anc_tok = torch.tensor([17, 43], dtype=torch.int64)
    valid_prev = torch.tensor([True, True])
    h_prev = torch.randn(bs, cfg.hidden_size, generator=g, dtype=torch.bfloat16) * 0.1
    aux_prev = (
        torch.randn(bs, 5, cfg.hidden_size, generator=g, dtype=torch.bfloat16) * 0.1
    )
    bnd_x = {
        42: torch.randn(bs, 3, cfg.hidden_size, generator=g, dtype=torch.bfloat16)
        * 0.1,
        44: torch.randn(bs, 3, cfg.hidden_size, generator=g, dtype=torch.bfloat16)
        * 0.1,
    }
    bnd_val = torch.tensor([[True, True, True], [False, True, True]])
    m_slots = torch.tensor([0, 2], dtype=torch.int32)

    toks_1, _, h_raw_1 = m_tp1.forward_reference(
        anc_tok=anc_tok,
        valid_prev=valid_prev,
        h_prev=h_prev,
        aux_prev=aux_prev,
        dsa_kv_descs=kv_descs,
        dsa_sel_slots=sel_slots,
        dsa_sel_cnts=sel_cnts,
        kda_ssm_pools=ssm_full,
        kda_mamba_slots=m_slots,
        kda_bnd_x=bnd_x,
        kda_bnd_valid=bnd_val,
        return_hidden=True,
    )

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        barrier = threading.Barrier(tp_size)
        shared_slots: list[Optional[torch.Tensor]] = [None] * tp_size

        def _make_ar(rank_idx: int):
            def _ar(x: torch.Tensor) -> torch.Tensor:
                shared_slots[rank_idx] = x.clone()
                barrier.wait()
                total = sum(t for t in shared_slots if t is not None)
                x.copy_(total)
                barrier.wait()
                return x

            return _ar

        results_tp: list[Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = [
            None
        ] * tp_size
        loc_kda_h = cfg.kda_num_heads // tp_size

        def _run_rank(r: int):
            tp_models[r]._all_reduce_fn = _make_ar(r)
            ssm_r = {
                lid: pool[:, r * loc_kda_h : (r + 1) * loc_kda_h].contiguous()
                for lid, pool in ssm_full.items()
            }
            results_tp[r] = tp_models[r].forward_reference(
                anc_tok=anc_tok,
                valid_prev=valid_prev,
                h_prev=h_prev,
                aux_prev=aux_prev,
                dsa_kv_descs=kv_descs,
                dsa_sel_slots=sel_slots,
                dsa_sel_cnts=sel_cnts,
                kda_ssm_pools=ssm_r,
                kda_mamba_slots=m_slots,
                kda_bnd_x=bnd_x,
                kda_bnd_valid=bnd_val,
                return_hidden=True,
            )

        threads = [
            threading.Thread(target=_run_rank, args=(r,)) for r in range(tp_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        torch.set_num_threads(prev_threads)

    assert results_tp[0] is not None
    toks_0, _, h_raw_0 = results_tp[0]
    cos = torch.nn.functional.cosine_similarity(
        h_raw_0.float().reshape(-1), h_raw_1.float().reshape(-1), dim=0
    ).item()
    max_h_diff = (h_raw_0.float() - h_raw_1.float()).abs().max().item()
    assert cos > 0.9999, f"Expected cosine > 0.9999, got {cos}"
    assert max_h_diff < 5e-2, f"Expected max hidden diff < 5e-2, got {max_h_diff}"

    for r in range(tp_size):
        assert results_tp[r] is not None
        toks_r, _, h_raw_r = results_tp[r]
        assert torch.equal(h_raw_r, h_raw_0)
        assert torch.equal(toks_r, toks_0)
    match_frac = (toks_0 == toks_1).float().mean().item()
    assert match_frac >= 0.90, (
        f"Expected >=90% greedy token match under BF16 TP=4 rounding, got {match_frac:.3f} ({toks_0} vs {toks_1})"
    )

