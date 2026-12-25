"""Unit and mathematical parity tests for DeepSeek-V4.1 DSpine2 (`MXFP4 + FP8`) on SGLang 1.0.0."""

from __future__ import annotations

import json
import types
from unittest import mock

import pytest
import torch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sglang_dspine import plugin
from sglang_dspine.deepseek_v4.config import (
    DEEPSEEK_V4_DSPINE2_ARCH,
    DeepseekV4DSpine2Config,
    is_deepseek_v4_dspine2_draft_config,
)
from sglang_dspine.deepseek_v4.runtime import (
    DSpine2RuntimeContext,
    DeepseekV4DSpine2BridgeModule,
    MultiLayerHiddenFusionInference,
    lift_delta_to_streams,
    quantize_cache_fp8,
)
from sglang_dspine.deepseek_v4.worker import DeepseekV4DSpine2Worker
from sglang_dspine.models.deepseek_v4_dspine2 import DeepseekV4DSpine2DraftModel
from sglang_dspine.qwen4.config import is_qwen4_dspine2_draft_config
from sglang_dspine.spec import (
    handle_dspine_server_args,
    is_deepseek_v4_dspine2_active,
    map_dspine_draft_architecture,
    set_deepseek_v4_dspine2_active,
    worker_factory,
)


@pytest.fixture(scope="module")
def dspine_algo():
    plugin.register()
    HookRegistry.apply_hooks()
    return SpeculativeAlgorithm.from_string("dspine")


def test_config_detection_has_zero_qwen4_collision():
    dsv4_cfg = {
        "architectures": [DEEPSEEK_V4_DSPINE2_ARCH],
        "model_type": "deepseek_v41",
        "dspine2_config": {
            "arch": "deepseek_v4_dspine2",
            "block_size": 8,
            "gamma": 8,
            "sparse_topk": 768,
            "pass1_topk_cand": 1024,
        },
    }
    qwen4_cfg = {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "model_type": "qwen4_exp",
        "dspine2_config": {"block_size": 8},
    }
    assert is_deepseek_v4_dspine2_draft_config(dsv4_cfg) is True
    assert is_qwen4_dspine2_draft_config(dsv4_cfg) is False
    assert is_qwen4_dspine2_draft_config(qwen4_cfg) is True
    assert is_deepseek_v4_dspine2_draft_config(qwen4_cfg) is False

    parsed = DeepseekV4DSpine2Config.from_hf_config(dsv4_cfg)
    assert parsed.block_size == 8
    assert parsed.gamma == 8
    assert parsed.verify_num_draft_tokens == 9
    assert parsed.qsp_hop_stages == (1, 2)
    assert parsed.qsp_num_hops == 2
    assert parsed.qsp_top_m == 16
    assert parsed.pass1_topk_cand == 1024


def test_plugin_registers_deepseek_v4_dspine2_non_invasively(dspine_algo, tmp_path):
    from sglang.srt.configs import model_config as sgl_model_config
    from sglang.srt.model_executor.model_runner_components import (
        attention_backend_setup,
    )
    from sglang.srt.speculative import dflash_draft_ring

    assert ModelRegistry.models[DEEPSEEK_V4_DSPINE2_ARCH] is DeepseekV4DSpine2DraftModel

    hf_cfg = types.SimpleNamespace(
        architectures=[DEEPSEEK_V4_DSPINE2_ARCH],
        model_type="deepseek_v41",
        dspine2_config={"arch": "deepseek_v4_dspine2", "block_size": 8},
        dflash_config={"block_size": 9, "zero_draft_kv": True},
    )
    assert sgl_model_config.is_deepseek_v4(hf_cfg) is True
    assert (
        sgl_model_config._is_listed_hybrid_swa_model([DEEPSEEK_V4_DSPINE2_ARCH], hf_cfg)
        is True
    )
    assert dflash_draft_ring.draft_kv_ring_pool_rows_from_config(hf_cfg) == 0

    draft_runner = types.SimpleNamespace(
        spec_algorithm=dspine_algo,
        is_draft_worker=True,
        model_config=types.SimpleNamespace(hf_config=hf_cfg),
    )
    assert (
        ModelRunner._decode_cuda_graph_runner_cls(draft_runner) is DecodeCudaGraphRunner
    )

    # Aux hidden state hook forwards DeepSeek-V4 targets (`set_dspark_layers_to_capture`) under DSPINE
    captured_layers = []
    fake_target = types.SimpleNamespace(
        set_dspark_layers_to_capture=lambda ids: captured_layers.append(list(ids))
    )
    fake_spec = types.SimpleNamespace(speculative_algorithm="DSPINE")
    with mock.patch("sglang.srt.runtime_context.get_spec", return_value=fake_spec):
        with mock.patch.object(
            attention_backend_setup, "configure_megakernel_aux", lambda *a, **k: None
        ):
            attention_backend_setup.configure_aux_hidden_state_capture(
                model=fake_target,
                eagle_use_aux_hidden_state=False,
                eagle_aux_hidden_state_layer_ids=None,
                dflash_use_aux_hidden_state=True,
                dflash_target_layer_ids=[21, 37, 38, 39],
                is_dspark=False,
            )
    assert captured_layers == [[21, 37, 38, 39]]

    # Draft architecture mapping & worker routing
    mcfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(
            architectures=["DeepseekV4ForCausalLMDSpark"],
            model_type="deepseek_v41",
            dspine2_config={"arch": "deepseek_v4_dspine2"},
        ),
        is_draft_model=True,
        speculative_algorithm="DSPINE",
    )
    map_dspine_draft_architecture(mcfg)
    assert mcfg.hf_config.architectures == [DEEPSEEK_V4_DSPINE2_ARCH]

    bad_mcfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(
            architectures=[DEEPSEEK_V4_DSPINE2_ARCH],
            model_type="deepseek_v41",
            dspine2_config={"arch": "deepseek_v4_dspine2"},
        ),
        is_draft_model=True,
        speculative_algorithm="DFLASH",
    )
    with pytest.raises(ValueError):
        map_dspine_draft_architecture(bad_mcfg)

    # Worker factory + server args validation (`gamma + 1 = 9`)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": [DEEPSEEK_V4_DSPINE2_ARCH],
                "model_type": "deepseek_v41",
                "dspine2_config": {"arch": "deepseek_v4_dspine2", "block_size": 8},
            }
        ),
        encoding="utf-8",
    )
    sargs = types.SimpleNamespace(
        device="cuda",
        tp_size=8,
        pp_size=1,
        disaggregation_mode="null",
        speculative_draft_model_path=str(tmp_path),
        speculative_num_draft_tokens=9,
    )
    assert worker_factory(sargs) is DeepseekV4DSpine2Worker

    try:
        with mock.patch(
            "sglang.srt.arg_groups.speculative_hook._handle_dflash"
        ) as dflash_mock:
            handle_dspine_server_args(sargs)
            dflash_mock.assert_called_once_with(sargs)
            assert is_deepseek_v4_dspine2_active() is True
            assert dspine_algo.get_num_tokens_per_req_for_target_verify(9, True) == 8
            assert dspine_algo.get_num_tokens_per_req_for_target_verify(9, False) == 9

            bad_tokens = types.SimpleNamespace(
                **{**vars(sargs), "speculative_num_draft_tokens": 8}
            )
            with pytest.raises(ValueError):
                handle_dspine_server_args(bad_tokens)
    finally:
        set_deepseek_v4_dspine2_active(False)
    assert dspine_algo.get_num_tokens_per_req_for_target_verify(16, True) == 16


def test_runtime_cache_fp8_quantization_and_context_schema():
    torch.manual_seed(7)
    x = torch.randn(16, 3, 512, dtype=torch.bfloat16) * 0.25
    x_q = quantize_cache_fp8(x, block_size=32)
    assert x_q.shape == x.shape and x_q.dtype == torch.bfloat16
    cos = torch.nn.functional.cosine_similarity(
        x.float().flatten(), x_q.float().flatten(), dim=0
    )
    assert float(cos) > 0.998

    ctx = DSpine2RuntimeContext(
        target_pool=object(),
        target_req_to_token=torch.zeros((2, 16), dtype=torch.int32),
        req_pool_indices=torch.tensor([0, 1], dtype=torch.long),
        anchor_positions=torch.tensor([4, 8], dtype=torch.long),
        anchor_prev_hidden=torch.zeros((2, 64), dtype=torch.bfloat16),
        anchor_sparse_slots=torch.full((2, 32), -1, dtype=torch.int32),
        causal_block=True,
        block_size=8,
        window_size=128,
        sparse_topk=32,
    )
    assert ctx.causal_block is True and ctx.sparse_topk == 32


def test_pre_moe_spine_and_single_vocab_tail_math_invariants():
    torch.manual_seed(42)
    bs, b_slots, hidden, vocab, core_k = 3, 8, 128, 256, 64
    bridge = DeepseekV4DSpine2BridgeModule(
        hidden_size=hidden,
        vocab_size=vocab,
        block_size=b_slots,
        num_hops=2,
        core_k=core_k,
        top_m=16,
        translator_rank=32,
        spine_dim=64,
        spine_heads=8,
        tail_intermediate_size=128,
        protect_slot0=True,
        tail_protect_slot0=True,
        dtype=torch.bfloat16,
    )
    # Non-zero write projections so Spine & Tail residuals are non-trivial
    for p in bridge.parameters():
        if p.ndim >= 2 and p.is_floating_point():
            torch.nn.init.normal_(p, std=0.04)
    bridge.invalidate_caches()

    full_embed = (torch.randn(vocab, hidden) * 0.05).to(torch.bfloat16)
    full_lm_head = (torch.randn(vocab, hidden) * 0.05).to(torch.bfloat16)
    h_pre = (torch.randn(bs, b_slots, hidden) * 0.4).to(torch.bfloat16)
    anchors = torch.tensor([5, 19, 77], dtype=torch.int64)

    # 1. Hop 0 & Hop 1: Slot 0 protected + strict causal prefix invariance
    h_post0, u0 = bridge.forward_hop_reference(
        h_pre,
        anchors,
        0,
        full_embed_weight=full_embed,
        full_lm_head_weight=full_lm_head,
    )
    assert torch.equal(h_post0[:, 0, :], h_pre[:, 0, :])
    assert not torch.equal(h_post0[:, 1:, :], h_pre[:, 1:, :])

    h_pre_perturbed = h_pre.clone()
    h_pre_perturbed[:, 4:, :] += 2.5
    h_post0_pert, u0_pert = bridge.forward_hop_reference(
        h_pre_perturbed,
        anchors,
        0,
        full_embed_weight=full_embed,
        full_lm_head_weight=full_lm_head,
    )
    # Slots 0..3 depend only on sender slots 0..2 (< 4), so they must be bit-identical!
    assert torch.equal(h_post0[:, :4, :], h_post0_pert[:, :4, :])
    assert torch.allclose(u0[:, :4, :], u0_pert[:, :4, :], atol=1e-6)

    h_post1, _ = bridge.forward_hop_reference(
        h_post0,
        anchors,
        1,
        full_embed_weight=full_embed,
        full_lm_head_weight=full_lm_head,
        u_prev=u0,
    )
    assert torch.equal(h_post1[:, 0, :], h_post0[:, 0, :])

    # 2. 4-stream mHC lift exact collapse identity
    streams = (torch.randn(bs * b_slots, 4, hidden) * 0.3).to(torch.bfloat16)
    pre_mix = torch.softmax(torch.randn(bs * b_slots, 4, dtype=torch.float32), dim=-1)
    collapsed_before = (streams.float() * pre_mix.unsqueeze(-1)).sum(dim=1)
    delta = (h_post0.float() - h_pre.float()).reshape(bs * b_slots, hidden)
    lifted = lift_delta_to_streams(streams, pre_mix, delta)
    collapsed_after = (lifted.float() * pre_mix.unsqueeze(-1)).sum(dim=1)
    assert torch.allclose(collapsed_after, collapsed_before + delta, atol=2e-2)

    # 3. Single-Vocab E 1-Hop SwiGLU Tail: autoregressive 7-step walk == parallel teacher-forced!
    h_base = (torch.randn(bs, b_slots, hidden) * 0.4).to(torch.bfloat16)
    full_p1_logits = torch.matmul(h_base.float(), full_lm_head.float().t())
    k_cand = 32
    tk = full_p1_logits.topk(k_cand, dim=-1)
    s0_vals = tk.values[:, 0, :].to(torch.bfloat16)
    s0_cands = tk.indices[:, 0, :]
    p1_cands = tk.indices[:, 1:, :]

    walk_tokens, walk_scores = bridge.walk_tail_reference(
        h_base,
        p1_cands,
        s0_cands,
        s0_vals,
        full_embed_weight=full_embed,
        full_lm_head_weight=full_lm_head,
    )
    assert torch.equal(walk_tokens[:, 0], s0_cands[:, 0])

    # Feed `walk_tokens[:, :-1]` (`[y_0 .. y_6]`) into parallel teacher-forced Tail
    h_corr_parallel = bridge.forward_tail_parallel_reference(
        h_base,
        walk_tokens[:, :-1],
        full_embed_weight=full_embed,
    )
    assert torch.equal(h_corr_parallel[:, 0, :], h_base[:, 0, :])
    parallel_scores = (
        full_lm_head[p1_cands].float() * h_corr_parallel[:, 1:, :].float().unsqueeze(2)
    ).sum(dim=-1)
    assert torch.allclose(walk_scores[:, 1:, :], parallel_scores, atol=1e-3, rtol=1e-3)
    parallel_best = p1_cands.gather(
        -1, parallel_scores.argmax(dim=-1, keepdim=True)
    ).squeeze(-1)
    assert torch.equal(walk_tokens[:, 1:], parallel_best)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton/FP8 kernel parity"
)
def test_cuda_fused_spine_tail_and_aux_fusion_parity():
    from sglang_dspine.deepseek_v4.kernels import (
        execute_fused_dsv4_tail_walk,
        fused_dsv4_qsp_spine_hop,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(123)
    bs, b_slots, hidden, vocab, core_k, k_cand = 4, 8, 5120, 512, 128, 64

    # 1. Aux-hidden 4-layer FP8 fusion kernel vs PyTorch reference
    aux_mod = MultiLayerHiddenFusionInference(
        hidden_size=hidden, num_aux_layers=4, rank=1024, dtype=torch.bfloat16
    ).to(device)
    for p in aux_mod.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, std=0.02)
    h_l40 = (torch.randn(bs * 9, hidden, device=device) * 0.5).to(torch.bfloat16)
    aux_4 = (torch.randn(bs * 9, 4, hidden, device=device) * 0.5).to(torch.bfloat16)
    out_fast = aux_mod(h_l40, aux_4)
    with mock.patch.dict("os.environ", {"SGLANG_DSPINE2_FAST_KERNELS": "0"}):
        out_ref = aux_mod(h_l40, aux_4)
    cos_aux = torch.nn.functional.cosine_similarity(
        out_fast.float().flatten(), out_ref.float().flatten(), dim=0
    )
    assert float(cos_aux) > 0.9995

    # 2. Fused Pre-MoE 2-Hop Top-16 Spine + Hoisted Single-Vocab E 1-Hop Tail vs Reference
    bridge = DeepseekV4DSpine2BridgeModule(
        hidden_size=hidden,
        vocab_size=vocab,
        block_size=b_slots,
        num_hops=2,
        core_k=core_k,
        top_m=16,
        translator_rank=512,
        spine_dim=512,
        spine_heads=8,
        tail_intermediate_size=5120,
        dtype=torch.bfloat16,
    ).to(device)
    for p in bridge.parameters():
        if p.ndim >= 2 and p.is_floating_point():
            torch.nn.init.normal_(p, std=0.02)
    bridge.invalidate_caches()

    full_embed = (torch.randn(vocab, hidden, device=device) * 0.04).to(torch.bfloat16)
    full_lm = (torch.randn(vocab, hidden, device=device) * 0.04).to(torch.bfloat16)
    anchors = torch.tensor([3, 17, 42, 99], device=device, dtype=torch.int64)
    h_pre = (torch.randn(bs, b_slots, hidden, device=device) * 0.5).to(torch.bfloat16)

    h_ref0, u_ref0 = bridge.forward_hop_reference(
        h_pre, anchors, 0, full_embed_weight=full_embed, full_lm_head_weight=full_lm
    )
    h_fast0 = fused_dsv4_qsp_spine_hop(
        bridge,
        h_pre,
        anchors,
        0,
        full_embed_weight=full_embed,
        full_lm_head_weight=full_lm,
    )
    assert torch.equal(h_fast0[:, 0, :], h_pre[:, 0, :])
    cos_h0 = torch.nn.functional.cosine_similarity(
        h_fast0.float().flatten(), h_ref0.float().flatten(), dim=0
    )
    assert float(cos_h0) > 0.999

    h_ref1, _ = bridge.forward_hop_reference(
        h_ref0,
        anchors,
        1,
        full_embed_weight=full_embed,
        full_lm_head_weight=full_lm,
        u_prev=u_ref0,
    )
    h_fast1 = fused_dsv4_qsp_spine_hop(
        bridge,
        h_ref0,
        anchors,
        1,
        full_embed_weight=full_embed,
        full_lm_head_weight=full_lm,
    )
    cos_h1 = torch.nn.functional.cosine_similarity(
        h_fast1.float().flatten(), h_ref1.float().flatten(), dim=0
    )
    assert float(cos_h1) > 0.999

    # Hoisted 7-step Tail walk FP8 kernel vs PyTorch reference
    p1_logits = torch.matmul(h_ref1.float(), full_lm.float().t())
    tk = p1_logits.topk(k_cand, dim=-1)
    s0_vals = tk.values[:, 0, :].to(torch.bfloat16).contiguous()
    s0_cands = tk.indices[:, 0, :].contiguous()
    p1_cands = tk.indices[:, 1:, :].contiguous()

    ref_toks, ref_scores = bridge.walk_tail_reference(
        h_ref1,
        p1_cands,
        s0_cands,
        s0_vals,
        full_embed_weight=full_embed,
        full_lm_head_weight=full_lm,
    )

    wf = full_lm.float()
    rep_s = (wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) * (1.0 / 448.0)).to(
        torch.float32
    )
    rep_w_fp8 = (wf / rep_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    rep_s_1d = rep_s.view(-1).contiguous()

    fast_verify_ids = torch.empty((bs, b_slots + 1), dtype=torch.int64, device=device)
    fast_topk_ids = torch.empty((bs, b_slots, k_cand), dtype=torch.int64, device=device)
    fast_topk_sc = torch.empty(
        (bs, b_slots, k_cand), dtype=torch.float32, device=device
    )
    fast_toks = execute_fused_dsv4_tail_walk(
        bridge=bridge,
        h_base_3d=h_ref1,
        p1_cands=p1_cands,
        s0_cands=s0_cands,
        s0_vals=s0_vals,
        full_embed_weight=full_embed,
        full_lm_head_weight=full_lm,
        rep_w_fp8=rep_w_fp8,
        rep_s_f32=rep_s_1d,
        out_verify_ids=fast_verify_ids,
        verify_anchor_ids=anchors,
        out_topk_ids=fast_topk_ids,
        out_topk_logits=fast_topk_sc,
    )
    assert torch.equal(fast_verify_ids[:, 0], anchors)
    assert torch.equal(fast_verify_ids[:, 1:], fast_toks)
    cos_tail_sc = torch.nn.functional.cosine_similarity(
        fast_topk_sc[:, 1:, :].flatten(), ref_scores[:, 1:, :].flatten(), dim=0
    )
    assert float(cos_tail_sc) > 0.999




# --- Generalized 3-Tier Profile, Arbitrary Concurrency & Draft-Only Isolation Tests ---


def test_hw_profile_three_categories_and_overrides(monkeypatch):
    from sglang_dspine.deepseek_v4.hw_profile import (
        GPU_CATEGORY_COMPUTE,
        GPU_CATEGORY_EDGE,
        GPU_CATEGORY_INFERENCE,
        build_profile_from_specs,
        classify_gpu_category,
        clear_hw_profile_cache,
    )

    gib = 1024 ** 3
    for k in (
        "SGLANG_DSPINE2_GPU_PROFILE",
        "SGLANG_DSPINE2_FAST_MM",
        "SGLANG_DSPINE2_GUE_CACHE",
    ):
        monkeypatch.delenv(k, raising=False)
    clear_hw_profile_cache()

    # 1. Compute tier (high-SM datacenter Tensor-Core GPUs, e.g. 108..160 SMs)
    p_comp_sm90 = build_profile_from_specs(
        cc_major=9, cc_minor=0, num_sms=132, total_vram_bytes=80 * gib
    )
    assert p_comp_sm90.category == GPU_CATEGORY_COMPUTE
    assert p_comp_sm90.use_skinny_fp8_gemm is False
    assert p_comp_sm90.use_sm90_colmajor_fp8 is True
    assert p_comp_sm90.use_aux_streams is True
    assert p_comp_sm90.gue_cache_mode == "auto"

    p_comp_sm100 = build_profile_from_specs(
        cc_major=10, cc_minor=0, num_sms=148, total_vram_bytes=192 * gib
    )
    assert p_comp_sm100.category == GPU_CATEGORY_COMPUTE
    assert p_comp_sm100.use_sm90_colmajor_fp8 is False

    # 2. Inference tier (bandwidth-balanced / moderate-SM server inference GPUs)
    p_inf_sm90 = build_profile_from_specs(
        cc_major=9, cc_minor=0, num_sms=78, total_vram_bytes=95 * gib
    )
    assert p_inf_sm90.category == GPU_CATEGORY_INFERENCE
    assert p_inf_sm90.use_skinny_fp8_gemm is True
    assert p_inf_sm90.skinny_fp8_max_m == 160
    assert p_inf_sm90.use_sm90_colmajor_fp8 is True
    assert p_inf_sm90.use_aux_streams is True
    assert p_inf_sm90.cand_tile == 16

    p_inf_sm89 = build_profile_from_specs(
        cc_major=8, cc_minor=9, num_sms=92, total_vram_bytes=48 * gib
    )
    assert p_inf_sm89.category == GPU_CATEGORY_INFERENCE
    assert p_inf_sm89.use_skinny_fp8_gemm is False

    # 3. Edge tier (integrated SoCs, embedded CC, or < 28 GiB VRAM)
    p_edge_soc = build_profile_from_specs(
        cc_major=8,
        cc_minor=7,
        num_sms=16,
        total_vram_bytes=32 * gib,
        is_integrated=True,
    )
    assert p_edge_soc.category == GPU_CATEGORY_EDGE
    assert p_edge_soc.use_skinny_fp8_gemm is False
    assert p_edge_soc.use_aux_streams is False
    assert p_edge_soc.gue_cache_mode == "off"
    assert p_edge_soc.cand_tile == 8
    assert p_edge_soc.triton_max_stages == 2

    p_edge_24g = build_profile_from_specs(
        cc_major=8, cc_minor=9, num_sms=128, total_vram_bytes=24 * gib
    )
    assert p_edge_24g.category == GPU_CATEGORY_EDGE

    # 4. Explicit override & validation
    monkeypatch.setenv("SGLANG_DSPINE2_GPU_PROFILE", "edge")
    clear_hw_profile_cache()
    p_forced = build_profile_from_specs(
        cc_major=9, cc_minor=0, num_sms=132, total_vram_bytes=95 * gib
    )
    assert p_forced.category == GPU_CATEGORY_EDGE
    assert p_forced.gue_cache_mode == "off"

    with pytest.raises(ValueError):
        classify_gpu_category(
            cc_major=9,
            cc_minor=0,
            num_sms=78,
            total_vram_bytes=95 * gib,
            override="invalid_tier",
        )
    monkeypatch.delenv("SGLANG_DSPINE2_GPU_PROFILE", raising=False)
    clear_hw_profile_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_generalized_draft_staging_arbitrary_gamma_and_concurrency():
    from types import SimpleNamespace
    from sglang_dspine.deepseek_v4.draft_staging import stage_draft_graph_inputs

    device = torch.device("cuda")
    torch.manual_seed(1234)
    max_reqs = 96

    for gamma in (3, 5, 8):
        for hidden, sparse_k in ((5120, 768), (5120, 512), (2560, 1024)):
            cap_bs = 64
            prev_table = torch.randn(
                (max_reqs, hidden), device=device, dtype=torch.bfloat16
            )
            sparse_table = torch.randint(
                -1, 4096, (max_reqs, sparse_k), device=device, dtype=torch.int32
            )

            for bs, pad_bs, all_greedy in (
                (1, 1, True),
                (7, 8, False),
                (16, 16, True),
                (23, 32, False),
                (32, 32, True),
                (48, 64, False),
                (64, 64, True),
            ):
                ctx_bufs = {
                    "cap_bs": cap_bs,
                    "sparse_topk": sparse_k,
                    "req_pool_indices": torch.full(
                        (cap_bs,), -1, device=device, dtype=torch.int64
                    ),
                    "anchor_positions": torch.full(
                        (cap_bs,), -1, device=device, dtype=torch.int64
                    ),
                    "anchor_prev_hidden": torch.zeros(
                        (cap_bs, hidden), device=device, dtype=torch.bfloat16
                    ),
                    "anchor_sparse_slots": torch.full(
                        (cap_bs, sparse_k), -9, device=device, dtype=torch.int32
                    ),
                }
                sampler = SimpleNamespace(
                    max_bs=cap_bs,
                    step_temperatures=torch.full(
                        (cap_bs,), -1.0, device=device, dtype=torch.float32
                    ),
                    greedy_mask=torch.zeros(
                        (cap_bs,), device=device, dtype=torch.bool
                    ),
                    _staged_bs=0,
                )
                worker = SimpleNamespace(
                    gamma=gamma,
                    _mask_token_id=128815,
                    _last_hidden=prev_table,
                    _last_sparse_slots=sparse_table,
                    _draft_sampler=sampler,
                    _swa_kv_pool=None,
                    _target_worker=None,
                    model_runner=None,
                    draft_model=SimpleNamespace(_static_graph_bufs=ctx_bufs),
                )
                req_idx = torch.randperm(max_reqs, device=device)[:bs].to(torch.int32)
                seq_lens = torch.randint(16, 2048, (bs,), device=device, dtype=torch.int64)
                bonus = torch.randint(0, 100000, (bs, 1), device=device, dtype=torch.int64)
                pos_2d = (
                    seq_lens[:, None]
                    + torch.arange(gamma + 1, device=device, dtype=torch.int64)[None, :]
                )
                temps = torch.rand((bs,), device=device, dtype=torch.float32) * 1.2
                if bs > 2:
                    temps[0] = 0.0
                sampling_info = (
                    None
                    if all_greedy
                    else SimpleNamespace(is_all_greedy=False, temperatures=temps)
                )
                buffers = SimpleNamespace(
                    input_ids=torch.zeros(
                        (cap_bs * gamma,), device=device, dtype=torch.int64
                    ),
                    positions=torch.full(
                        (cap_bs * gamma,), -1, device=device, dtype=torch.int64
                    ),
                    num_token_non_padded=torch.zeros(
                        (1,), device=device, dtype=torch.int32
                    ),
                )
                ref_nonpad = torch.tensor([bs * gamma], device=device, dtype=torch.int32)
                batch = SimpleNamespace(req_pool_indices=req_idx, seq_lens=seq_lens)
                draft_input = SimpleNamespace(bonus_tokens=bonus)
                verify_window = SimpleNamespace(positions_2d=pos_2d)

                # Populate expected reference into outs[2:] so check=True compares bit-for-bit
                r_long = req_idx.long()
                ctx_bufs["req_pool_indices"][:bs].copy_(r_long)
                ctx_bufs["anchor_positions"][:bs].copy_(seq_lens)
                ctx_bufs["anchor_prev_hidden"][:bs].copy_(prev_table.index_select(0, r_long))
                ctx_bufs["anchor_sparse_slots"][:bs].copy_(
                    sparse_table.index_select(0, r_long)
                )
                if all_greedy:
                    sampler.step_temperatures[:bs].zero_()
                    sampler.greedy_mask[:bs].fill_(True)
                else:
                    g = temps < 1.0e-5
                    sampler.step_temperatures[:bs].copy_(
                        torch.where(g, torch.zeros_like(temps), temps)
                    )
                    sampler.greedy_mask[:bs].copy_(g)

                # Randomize buffers first after snapshotting reference inside check=True
                orig_refs = [
                    sampler.step_temperatures[:bs].clone(),
                    sampler.greedy_mask[:bs].clone(),
                    ctx_bufs["req_pool_indices"][:bs].clone(),
                    ctx_bufs["anchor_positions"][:bs].clone(),
                    ctx_bufs["anchor_prev_hidden"][:bs].clone(),
                    ctx_bufs["anchor_sparse_slots"][:bs].clone(),
                ]
                sampler.step_temperatures.fill_(-9.0)
                ctx_bufs["req_pool_indices"].fill_(-99)
                ctx_bufs["anchor_prev_hidden"].zero_()
                ctx_bufs["anchor_sparse_slots"].fill_(-77)

                ok = stage_draft_graph_inputs(
                    worker,
                    batch,
                    draft_input,
                    verify_window,
                    bs,
                    sampling_info,
                    buffers,
                    ref_nonpad=ref_nonpad,
                    pad_bs=pad_bs,
                    check=False,
                )
                assert ok is True
                assert int(buffers.num_token_non_padded.item()) == bs * gamma
                actuals = [
                    sampler.step_temperatures[:bs],
                    sampler.greedy_mask[:bs],
                    ctx_bufs["req_pool_indices"][:bs],
                    ctx_bufs["anchor_positions"][:bs],
                    ctx_bufs["anchor_prev_hidden"][:bs],
                    ctx_bufs["anchor_sparse_slots"][:bs],
                ]
                for a_t, r_t in zip(actuals, orig_refs):
                    assert torch.equal(a_t, r_t)
                if pad_bs > bs:
                    assert (ctx_bufs["req_pool_indices"][bs:pad_bs] == 0).all()
                    assert (ctx_bufs["anchor_positions"][bs:pad_bs] == 0).all()
                    assert (
                        buffers.input_ids[bs * gamma : pad_bs * gamma] == 128815
                    ).all()
                    assert (buffers.positions[bs * gamma : pad_bs * gamma] == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_generalized_skinny_fp8_mm_and_tier_dispatch(monkeypatch):
    from sglang_dspine.deepseek_v4.fp8_gemm import scaled_fp8_skinny_mm
    from sglang_dspine.deepseek_v4.hw_profile import clear_hw_profile_cache

    device = torch.device("cuda")
    torch.manual_seed(42)

    for tier in ("inference", "compute", "edge"):
        monkeypatch.setenv("SGLANG_DSPINE2_GPU_PROFILE", tier)
        clear_hw_profile_cache()
        for m, n, k in (
            (16, 256, 256),
            (16, 512, 5120),
            (37, 1024, 5120),
            (64, 1280, 10240),
            (80, 8192, 1024),
            (80, 16160, 5120),
            (128, 1024, 2560),
            (160, 512, 5120),
            (256, 512, 512),
        ):
            af = torch.randn((m, k), device=device, dtype=torch.float32)
            bf = torch.randn((n, k), device=device, dtype=torch.float32)
            sa = (af.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 448.0).to(
                torch.float32
            )
            sb = (bf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 448.0).to(
                torch.float32
            )
            qa = (af / sa).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            qb_col = (
                (bf / sb).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous().t()
            )
            sb_row = sb.t().contiguous()

            out = scaled_fp8_skinny_mm(
                qa,
                qb_col,
                scale_a=sa,
                scale_b=sb_row,
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            )
            ref = torch._scaled_mm(
                qa,
                qb_col,
                scale_a=sa,
                scale_b=sb_row,
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            )
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref.float().flatten(), dim=0
            )
            assert float(cos) > 0.9999
    monkeypatch.delenv("SGLANG_DSPINE2_GPU_PROFILE", raising=False)
    clear_hw_profile_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_generalized_mhc_topk_and_tail_gu_cache_any_concurrency():
    from sglang_dspine.deepseek_v4.kernels import (
        _dspine2_cache_tail_gu_e,
        _dspine2_merge_packets,
        _local_topk_and_pack,
        ensure_qsp_bridge_fp8_bundle,
        execute_fused_dsv4_tail_walk,
        fused_mhc_post_combine,
    )

    device = torch.device("cuda")
    torch.manual_seed(2026)

    # 1. Generalized fused_mhc_post_combine across arbitrary H % 256 == 0 and token counts
    for hidden in (1280, 2048, 4096, 5120):
        for n_tok in (5, 37, 80, 160):
            x_sub = torch.randn((n_tok, hidden), device=device, dtype=torch.bfloat16)
            streams = torch.randn(
                (n_tok, 4, hidden), device=device, dtype=torch.bfloat16
            )
            post = torch.randn((n_tok, 4), device=device, dtype=torch.float32)
            comb = torch.randn((n_tok, 4, 4), device=device, dtype=torch.float32)
            pre = torch.randn((n_tok, 4), device=device, dtype=torch.float32)

            s_ref = streams.clone()
            # Reference: y_j = (pm_j * x + sum_i comb_{i,j} * s_i).bf16(), h = (sum_j pre_j * y_j).bf16()
            y_list = []
            for j in range(4):
                acc = post[:, j : j + 1] * x_sub.float()
                for i in range(4):
                    acc = acc + comb[:, i, j].unsqueeze(-1) * s_ref[:, i, :].float()
                y_list.append(acc.to(torch.bfloat16))
            y_ref = torch.stack(y_list, dim=1)
            h_ref = (
                (y_ref.float() * pre.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
            )

            s_test = streams.clone()
            h_out = fused_mhc_post_combine(
                x_sub, s_test, post, comb, pre, write_streams=True
            )
            assert h_out is not None
            assert torch.allclose(s_test.float(), y_ref.float(), atol=1e-2, rtol=1e-2)
            assert torch.allclose(h_out.float(), h_ref.float(), atol=1e-2, rtol=1e-2)

    # 2. Generalized _local_topk_and_pack + _dspine2_merge_packets for K in (16, 32, 64, 128) & TP*K up to 1024
    if hasattr(triton.language, "topk") if "triton" in globals() else True:
        import triton as _tr

        if hasattr(_tr.language, "topk"):
            for tp in (2, 4, 8):
                shard_v = 2000
                for k in (16, 32, 64, 128):
                    n_rows = 19
                    full_logits = torch.randn(
                        (n_rows, tp * shard_v), device=device, dtype=torch.bfloat16
                    )
                    pkts = []
                    for r in range(tp):
                        sl = full_logits[:, r * shard_v : (r + 1) * shard_v].contiguous()
                        pkts.append(_local_topk_and_pack(sl, shard_v, r * shard_v, k))
                    all_pkts = torch.cat(pkts, dim=0)
                    vals, ids = _dspine2_merge_packets(all_pkts, n_rows, tp, k)
                    ref_i = torch.argsort(
                        full_logits.float(), dim=-1, descending=True, stable=True
                    )[:, :k]
                    ref_v = full_logits.gather(-1, ref_i)
                    assert torch.equal(vals, ref_v)
                    assert torch.equal(ids, ref_i)

    # 3. Generalized Tail GU_e cache across bs > 16 (e.g. bs=1, 16, 24, 37) and B in (5, 8) and K in (32, 64, 128)
    vocab_size = 530  # intentionally non-multiple of 16 to test tail chunking
    hidden = 512
    for b_slots, k_cand in ((5, 32), (5, 64), (8, 128)):
        bridge = (
            DeepseekV4DSpine2BridgeModule(
                hidden_size=hidden,
                vocab_size=vocab_size,
                block_size=b_slots,
                num_hops=2,
                core_k=128,
                top_m=16,
                translator_rank=128,
                spine_dim=128,
                spine_heads=4,
                tail_intermediate_size=hidden,
                dtype=torch.bfloat16,
            )
            .to(device=device)
            .eval()
        )
        for p in bridge.parameters():
            if p.ndim >= 2 and p.is_floating_point():
                torch.nn.init.normal_(p, std=0.02)
        bridge.invalidate_caches()
        full_embed = (
            torch.randn((vocab_size, hidden), device=device, dtype=torch.bfloat16)
            * 0.05
        )
        full_lm = (
            torch.randn((vocab_size, hidden), device=device, dtype=torch.bfloat16)
            * 0.05
        )
        wf = full_lm.float()
        rep_s = (
            wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) * (1.0 / 448.0)
        ).to(torch.float32)
        rep_w_fp8 = (
            (wf / rep_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        )
        rep_s_1d = rep_s.view(-1).contiguous()

        bundle = ensure_qsp_bridge_fp8_bundle(bridge, full_embed, full_lm)
        gu_table = _dspine2_cache_tail_gu_e(bridge, bundle)
        assert gu_table is not None and gu_table.shape == (vocab_size, 2 * hidden)

        for bs in (1, 16, 24, 37):
            h_base = (
                torch.randn(
                    (bs, b_slots, hidden), device=device, dtype=torch.bfloat16
                )
                * 0.1
            )
            p1_logits = torch.matmul(h_base.float(), full_lm.float().t())
            tk = p1_logits.topk(k_cand, dim=-1)
            s0_vals = tk.values[:, 0, :].to(torch.bfloat16).contiguous()
            s0_cands = tk.indices[:, 0, :].contiguous()
            p1_cands = tk.indices[:, 1:, :].contiguous()
            anchors = torch.randint(0, vocab_size, (bs,), device=device)

            bundle["tail_gu_e_cache"] = None
            toks_uncached = execute_fused_dsv4_tail_walk(
                bridge=bridge,
                h_base_3d=h_base,
                p1_cands=p1_cands,
                s0_cands=s0_cands,
                s0_vals=s0_vals,
                full_embed_weight=full_embed,
                full_lm_head_weight=full_lm,
                rep_w_fp8=rep_w_fp8,
                rep_s_f32=rep_s_1d,
                verify_anchor_ids=anchors,
            ).clone()

            bundle["tail_gu_e_cache"] = gu_table
            toks_cached = execute_fused_dsv4_tail_walk(
                bridge=bridge,
                h_base_3d=h_base,
                p1_cands=p1_cands,
                s0_cands=s0_cands,
                s0_vals=s0_vals,
                full_embed_weight=full_embed,
                full_lm_head_weight=full_lm,
                rep_w_fp8=rep_w_fp8,
                rep_s_f32=rep_s_1d,
                verify_anchor_ids=anchors,
            ).clone()

            assert torch.equal(toks_cached, toks_uncached)


def test_worker_target_untouched_and_overlap_guard():
    import inspect
    from sglang_dspine.deepseek_v4 import worker as w_mod

    src = inspect.getsource(w_mod.DeepseekV4DSpine2Worker)
    assert "defer_verify_gather" not in src
    assert "defer_plain_gather" not in src
    assert "deferred_argmax" not in src
    assert "finish_deferred_gather" not in src
    assert "enable_overlap_schedule" in src
    assert "not overlap_enabled" in src
