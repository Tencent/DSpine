"""Unit and CUDA kernel tests for Qwen4-DSpine2 plugin integration, TP sharding, KV formats, and sampler."""

import types
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang_dspine import plugin
from sglang_dspine.models.qwen4_dspine2 import QSAKVPoolDesc, Qwen4DSpine2DraftModel
from sglang_dspine.qwen4.config import (
    Qwen4DSpine2Config,
    is_qwen4_dspine2_draft_config,
    register_qwen4_config_aliases,
)
from sglang_dspine.qwen4.kernels import (
    _qsa_splitk_indirect_flash_kernel,
    choose_qsa_split_k,
    max_qsa_split_rows,
)
from sglang_dspine.qwen4.qsa_ring_compat import qsa_pending_ring_size
from sglang_dspine.qwen4.tail_and_commit import (
    _commit_extend_states_kernel,
    _commit_verify_states_kernel,
    commit_dflash_block,
    lossless_sparse_rejection_sample,
)
from sglang_dspine.spec import handle_dspine_server_args, map_dspine_draft_architecture


def _qwen4_hf_config():
    return types.SimpleNamespace(
        architectures=["Qwen4DSpine2DraftModel"],
        hidden_size=2048,
        vocab_size=248320,
        num_hidden_layers=5,
        intermediate_size=6144,
        block_size=8,
        num_proposals=7,
        dflash_config={"block_size": 8, "zero_draft_kv": True},
        dspine2_config={"version": 2, "block_size": 8, "num_proposals": 7},
    )


def test_qwen4_config_detection_and_arch_mapping():
    hf_cfg = _qwen4_hf_config()
    assert is_qwen4_dspine2_draft_config(hf_cfg)
    assert plugin.around_draft_kv_ring_pool_rows(lambda *a, **k: 999, hf_cfg) == 0

    for algo in ("DSPINE", "dspine", "DSPINE2"):
        mc = types.SimpleNamespace(
            hf_config=_qwen4_hf_config(),
            is_draft_model=True,
            speculative_algorithm=algo,
        )
        mc.hf_config.architectures = ["DFlashDraftModel"]
        map_dspine_draft_architecture(mc)
        assert mc.hf_config.architectures == ["Qwen4DSpine2DraftModel"]

    for bad_algo in ("DFLASH", "EAGLE"):
        mc = types.SimpleNamespace(
            hf_config=_qwen4_hf_config(),
            is_draft_model=True,
            speculative_algorithm=bad_algo,
        )
        with pytest.raises(ValueError):
            map_dspine_draft_architecture(mc)


def test_qwen4_server_args_allows_multi_tp_and_fp4_kv():
    with (
        mock.patch(
            "sglang_dspine.spec.server_args_uses_qwen4_dspine2", return_value=True
        ),
        mock.patch("sglang.srt.arg_groups.speculative_hook._handle_dflash") as dflash,
    ):
        for tp in (1, 2, 4, 8):
            for kv_dt in ("auto", "fp8_e4m3", "fp4_e4m3_block16", "nvfp4"):
                args = types.SimpleNamespace(
                    device="cuda",
                    tp_size=tp,
                    pp_size=1,
                    disaggregation_mode="null",
                    kv_cache_dtype=kv_dt,
                    speculative_draft_model_path="/tmp/mock-qwen4-dspine2",
                )
                handle_dspine_server_args(args)
        assert dflash.call_count == 16

        for bad in (
            dict(device="cpu", tp_size=1, pp_size=1, disaggregation_mode="null"),
            dict(device="cuda", tp_size=3, pp_size=1, disaggregation_mode="null"),
            dict(device="cuda", tp_size=1, pp_size=2, disaggregation_mode="null"),
            dict(device="cuda", tp_size=1, pp_size=1, disaggregation_mode="decode"),
        ):
            with pytest.raises(ValueError):
                handle_dspine_server_args(types.SimpleNamespace(**bad))


def test_qsa_split_k_scaling_and_compact_workspace_bound():
    # High-SM GPUs (132, 148 SMs) unlock SPLIT_K=32 at small BS
    assert choose_qsa_split_k(1, num_sms=132, num_kv_heads=2) == 32
    assert choose_qsa_split_k(2, num_sms=132, num_kv_heads=2) == 32
    assert choose_qsa_split_k(1, num_sms=148, num_kv_heads=2) == 32
    # Low/medium-SM GPUs stay within single-wave CTA bounds
    assert choose_qsa_split_k(1, num_sms=78, num_kv_heads=2) == 32
    assert choose_qsa_split_k(2, num_sms=78, num_kv_heads=2) == 16
    assert choose_qsa_split_k(1, num_sms=58, num_kv_heads=2) == 16

    for num_sms in (58, 78, 92, 132, 148):
        for n_kvh in (1, 2):
            bound = max_qsa_split_rows(64, num_sms, n_kvh)
            for bs in range(1, 65):
                sk = choose_qsa_split_k(bs, num_sms, n_kvh)
                assert bs * n_kvh * sk <= bound


def _pack_fp4_e2m1_test_buffers(x_bf16: torch.Tensor, *, mx_ue8m0: bool):
    """Reference FP4 E2M1 + block-16 (E4M3FN or UE8M0) quantizer for kernel testing."""
    slots, heads, dim = x_bf16.shape
    vb = x_bf16.float().view(slots, heads, dim // 16, 16)
    amax = vb.abs().amax(dim=-1)
    if mx_ue8m0:
        exp = torch.ceil(torch.log2(torch.clamp(amax / 6.0, min=1e-10)))
        sc_f = torch.exp2(exp)
        sc_u8 = (exp + 127.0).to(torch.uint8).view(slots, heads * (dim // 16))
    else:
        sc_fp8 = torch.clamp(amax / 6.0, min=2.0**-9, max=448.0).to(torch.float8_e4m3fn)
        sc_f = sc_fp8.float()
        sc_u8 = sc_fp8.view(torch.uint8)

    s = torch.clamp(vb / sc_f.unsqueeze(-1), -6.0, 6.0)
    bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x_bf16.device)
    mag_bits = (s.abs().unsqueeze(-1) >= bounds).sum(dim=-1).to(torch.uint8)
    sgn_bits = ((s < 0).to(torch.uint8)) << 3
    nibbles = (sgn_bits | mag_bits).view(slots, heads, dim)
    packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).contiguous()

    # Exact dequantized reference
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x_bf16.device)
    dq = lut[(nibbles & 7).long()] * torch.where(nibbles >= 8, -1.0, 1.0)
    dq = (dq.view(slots, heads, dim // 16, 16) * sc_f.unsqueeze(-1)).view(
        slots, heads, dim
    )
    return packed, sc_u8.contiguous(), dq.to(torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qsa_kernel_hnd_scaled_fp8_and_fp4_kv_formats():
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    M, n_kvh, m_grp, m_pad, k_sel, split_k = 2, 2, 56, 64, 256, 4
    num_pages, page_size = 32, 16
    num_slots = num_pages * page_size

    q_grp = torch.randn((M, n_kvh, m_grp, 256), device=dev, dtype=torch.bfloat16) * 0.3
    k_nhd = torch.randn((num_slots, n_kvh, 256), device=dev, dtype=torch.bfloat16) * 0.4
    v_nhd = torch.randn((num_slots, n_kvh, 256), device=dev, dtype=torch.bfloat16) * 0.4
    sel_slots = torch.randint(1, num_slots, (M, k_sel), device=dev, dtype=torch.int32)
    sel_cnt = torch.tensor([192, 256], device=dev, dtype=torch.int32)
    dummy_u8 = torch.zeros((16,), device=dev, dtype=torch.uint8)

    def run_flash(desc: QSAKVPoolDesc):
        o_part = torch.zeros(
            (M * n_kvh * split_k, m_grp, 256), device=dev, dtype=torch.float32
        )
        lse_part = torch.zeros(
            (M * n_kvh * split_k, m_grp), device=dev, dtype=torch.float32
        )
        _qsa_splitk_indirect_flash_kernel[(M * n_kvh, split_k)](
            q_grp,
            desc.k_buf,
            desc.v_buf,
            desc.k_scale_buf if desc.k_scale_buf is not None else dummy_u8,
            desc.v_scale_buf if desc.v_scale_buf is not None else dummy_u8,
            sel_slots,
            sel_cnt,
            o_part,
            lse_part,
            desc.stride_ks,
            desc.stride_kh,
            desc.stride_kp,
            desc.stride_vs,
            desc.stride_vh,
            desc.stride_vp,
            desc.stride_kss,
            desc.stride_ksh,
            desc.stride_ksp,
            desc.stride_vss,
            desc.stride_vsh,
            desc.stride_vsp,
            sel_slots.stride(0),
            desc.k_global_scale,
            desc.v_global_scale,
            K_SEL=k_sel,
            SPLIT_K=split_k,
            BLOCK_N=64,
            N_KVH=n_kvh,
            M_GRP=m_grp,
            M_PAD=m_pad,
            IS_HND=desc.is_hnd,
            IS_HND_SCALE=desc.is_hnd_scale,
            PAGE_SIZE=desc.page_size,
            KV_QUANT_MODE=desc.kv_quant_mode,
            HAS_KV_GLOBAL_SCALE=(
                desc.k_global_scale != 1.0 or desc.v_global_scale != 1.0
            ),
            num_warps=4,
            num_stages=1,
        )
        return o_part, lse_part

    # 1. NHD vs HND BF16 exact equivalence
    o_ref, lse_ref = run_flash(QSAKVPoolDesc.from_plain_tensors(k_nhd, v_nhd))
    k_hnd = (
        k_nhd.view(num_pages, page_size, n_kvh, 256).permute(0, 2, 1, 3).contiguous()
    )
    v_hnd = (
        v_nhd.view(num_pages, page_size, n_kvh, 256).permute(0, 2, 1, 3).contiguous()
    )
    o_hnd, lse_hnd = run_flash(QSAKVPoolDesc.from_plain_tensors(k_hnd, v_hnd))
    assert torch.allclose(o_ref, o_hnd, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lse_ref, lse_hnd, atol=1e-5, rtol=1e-5)

    # 2. Scaled FP8 KV pool (`k_scale != 1, v_scale != 1`)
    k_sc, v_sc = 0.35, 1.45
    k_fp8 = (k_nhd.float() / k_sc).clamp(-448, 448).to(torch.float8_e4m3fn)
    v_fp8 = (v_nhd.float() / v_sc).clamp(-448, 448).to(torch.float8_e4m3fn)
    o_fp8, _ = run_flash(
        QSAKVPoolDesc.from_plain_tensors(
            k_fp8, v_fp8, k_global_scale=k_sc, v_global_scale=v_sc
        )
    )
    o_fp8_ref, _ = run_flash(
        QSAKVPoolDesc.from_plain_tensors(
            (k_fp8.float() * k_sc).to(torch.bfloat16),
            (v_fp8.float() * v_sc).to(torch.bfloat16),
        )
    )
    assert (
        F.cosine_similarity(o_fp8.flatten(), o_fp8_ref.flatten(), dim=0).item() > 0.9999
    )

    # 3. FP4-E4M3-Block16 / NVFP4 & FP4-MX-Block16 exact dequant match
    for mode, is_mx, g_ks, g_vs in ((1, False, 0.75, 1.25), (2, True, 1.0, 1.0)):
        kp_u8, ks_u8, k_dq = _pack_fp4_e2m1_test_buffers(k_nhd, mx_ue8m0=is_mx)
        vp_u8, vs_u8, v_dq = _pack_fp4_e2m1_test_buffers(v_nhd, mx_ue8m0=is_mx)
        desc_fp4 = QSAKVPoolDesc(
            k_buf=kp_u8,
            v_buf=vp_u8,
            k_scale_buf=ks_u8,
            v_scale_buf=vs_u8,
            stride_ks=kp_u8.stride(0),
            stride_kh=kp_u8.stride(1),
            stride_vs=vp_u8.stride(0),
            stride_vh=vp_u8.stride(1),
            stride_kss=ks_u8.stride(0),
            stride_ksh=(ks_u8.stride(1) if ks_u8.ndim == 3 else 16),
            stride_vss=vs_u8.stride(0),
            stride_vsh=(vs_u8.stride(1) if vs_u8.ndim == 3 else 16),
            k_global_scale=g_ks,
            v_global_scale=g_vs,
            kv_quant_mode=mode,
        )
        o_fp4, lse_fp4 = run_flash(desc_fp4)
        o_dq_ref, lse_dq_ref = run_flash(
            QSAKVPoolDesc.from_plain_tensors(
                (k_dq.float() * g_ks).to(torch.bfloat16),
                (v_dq.float() * g_vs).to(torch.bfloat16),
            )
        )
        assert torch.allclose(o_fp4, o_dq_ref, atol=1e-3, rtol=1e-3)
        assert torch.allclose(lse_fp4, lse_dq_ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_radix_cache_extend_isolation_and_verify_shift():
    dev = torch.device("cuda:0")
    D = 2048
    max_reqs = 4
    h_pool = torch.zeros((max_reqs, D), device=dev, dtype=torch.bfloat16)
    aux_pool = torch.zeros((max_reqs, 5, D), device=dev, dtype=torch.bfloat16)
    b34_pool = torch.full((max_reqs, 3, D), 99.0, device=dev, dtype=torch.bfloat16)
    b38_pool = torch.full((max_reqs, 3, D), -99.0, device=dev, dtype=torch.bfloat16)
    bv_pool = torch.ones((max_reqs, 3), device=dev, dtype=torch.bool)

    # Fresh request lands in slot 1 with RadixCache hit (seq_len=500, extend_len=1, is_cont=False):
    # stale 99.0/-99.0 from previous evicted request MUST NOT leak into slots 0, 1!
    f_hid = torch.ones((1, D), device=dev, dtype=torch.bfloat16) * 3.0
    a_hid = torch.ones((1, 5 * D), device=dev, dtype=torch.bfloat16) * 2.0
    g34 = torch.ones((1, D), device=dev, dtype=torch.bfloat16) * 7.0
    g38 = torch.ones((1, D), device=dev, dtype=torch.bfloat16) * 8.0

    _commit_extend_states_kernel[(1, 6)](
        f_hid,
        a_hid,
        g34,
        g38,
        torch.tensor([1], device=dev, dtype=torch.int64),
        torch.tensor([0], device=dev, dtype=torch.int64),
        torch.tensor([1], device=dev, dtype=torch.int32),
        torch.tensor([False], device=dev, dtype=torch.bool),
        h_pool,
        aux_pool,
        b34_pool,
        b38_pool,
        bv_pool,
        HAS_GDN=True,
        D=D,
        num_warps=8,
    )
    assert bv_pool[1].tolist() == [False, False, True]
    assert b34_pool[1, 0].abs().max().item() == 0.0
    assert b34_pool[1, 1].abs().max().item() == 0.0
    assert b34_pool[1, 2].float().mean().item() == 7.0

    # Verify round commits 1 token (new_seq_len=501): bv_pool[1] must shift to [False, True, True], NOT [True, True, True]!
    vf = torch.ones((8, D), device=dev, dtype=torch.bfloat16) * 4.0
    va = torch.ones((8, 5 * D), device=dev, dtype=torch.bfloat16) * 5.0
    vg34 = torch.ones((8, D), device=dev, dtype=torch.bfloat16) * 11.0
    vg38 = torch.ones((8, D), device=dev, dtype=torch.bfloat16) * 12.0
    _commit_verify_states_kernel[(1, 6)](
        vf,
        va,
        vg34,
        vg38,
        torch.tensor([1], device=dev, dtype=torch.int64),
        torch.tensor([1], device=dev, dtype=torch.int32),
        torch.tensor([501], device=dev, dtype=torch.int64),
        h_pool,
        aux_pool,
        b34_pool,
        b38_pool,
        bv_pool,
        B_VER=8,
        D=D,
        num_warps=8,
    )
    assert bv_pool[1].tolist() == [False, True, True]
    assert b34_pool[1, 1].float().mean().item() == 7.0
    assert b34_pool[1, 2].float().mean().item() == 11.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lossless_sampler_mixed_batch_topk_neg1_and_minp():
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    bs, B_ver, gamma, V, K_cand = 4, 8, 7, 248320, 1024

    logits = torch.randn((bs * B_ver, V), device=dev, dtype=torch.bfloat16) * 2.5
    # Make top-1 dominant on row 0 (greedy) and give realistic peaks on rows 1..3
    top_peaks = torch.randint(0, V, (bs * B_ver, 8), device=dev)
    logits.scatter_(1, top_peaks, 12.0)

    cand_ids = torch.randint(0, V, (bs, gamma, K_cand), device=dev, dtype=torch.int32)
    cand_ids[:, :, 0] = (
        logits.view(bs, B_ver, V)[:, :gamma, :].argmax(dim=-1).to(torch.int32)
    )
    candidates = torch.zeros((bs, B_ver), device=dev, dtype=torch.int64)
    candidates[:, 1:] = cand_ids[:, :, 0].long()

    q_cand = torch.softmax(torch.randn((bs, gamma, K_cand), device=dev), dim=-1)
    q_cand[0].zero_()
    q_cand[0, :, 0] = 1.0  # Req 0 is greedy and matches argmax -> must accept all 7!

    # Mixed batch: [0]=greedy (top_k=-1), [1]=top_k=20, [2]=OpenAI default (top_k=-1, top_p=0.95), [3]=min_p=0.05
    temps = torch.tensor([0.0, 0.8, 0.7, 1.0], device=dev, dtype=torch.float32)
    top_ks = torch.tensor([-1, 20, -1, -1], device=dev, dtype=torch.int32)
    top_ps = torch.tensor([1.0, 0.95, 0.95, 1.0], device=dev, dtype=torch.float32)
    min_ps = torch.tensor([0.0, 0.0, 0.0, 0.05], device=dev, dtype=torch.float32)
    is_greedy = torch.tensor([True, False, False, False], device=dev, dtype=torch.bool)

    s1_v = torch.empty((bs * B_ver, 2928), device=dev, dtype=torch.float32)
    s1_i = torch.empty((bs * B_ver, 2928), device=dev, dtype=torch.int32)
    rng = torch.Generator(device=dev).manual_seed(1234)

    acc_len, bonus = lossless_sparse_rejection_sample(
        candidates=candidates,
        target_logits=logits,
        cand_ids=cand_ids,
        q_cand=q_cand,
        temps=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        is_greedy=is_greedy,
        max_req_top_k=-1,
        stage1_vals_buf=s1_v,
        stage1_ids_buf=s1_i,
        rng=rng,
    )
    assert int(acc_len[0].item()) == 7
    assert int(bonus[0].item()) == int(logits.view(bs, B_ver, V)[0, 7].argmax().item())
    assert bool(((bonus >= 0) & (bonus < V)).all().item())

    # Also test pure untruncated full-vocab temperature sampling (`top_k=-1, top_p=1.0, min_p=0.0`)
    acc_full, bon_full = lossless_sparse_rejection_sample(
        candidates=candidates,
        target_logits=logits,
        cand_ids=cand_ids,
        q_cand=q_cand,
        temps=torch.ones((bs,), device=dev),
        top_ks=torch.full((bs,), -1, device=dev, dtype=torch.int32),
        top_ps=torch.ones((bs,), device=dev),
        min_ps=torch.zeros((bs,), device=dev),
        is_greedy=torch.zeros((bs,), device=dev, dtype=torch.bool),
        max_req_top_k=-1,
        stage1_vals_buf=s1_v,
        stage1_ids_buf=s1_i,
        rng=rng,
    )
    assert acc_full.shape == (bs,) and bon_full.shape == (bs,)
    assert bool(((bon_full >= 0) & (bon_full < V)).all().item())


def _dense_full_vocab_oracle(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    cand_ids: torch.Tensor,
    q_cand: torch.Tensor,
    temps: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    is_greedy: torch.Tensor,
    seed: int,
):
    """Independent full-vocabulary dense rejection + residual sampler with identical RNG draws."""
    bs, B_ver = candidates.shape
    gamma = B_ver - 1
    V = target_logits.shape[-1]
    dev = candidates.device
    rng = torch.Generator(device=dev).manual_seed(seed)
    u_acc = torch.empty((bs, gamma), device=dev, dtype=torch.float32).uniform_(
        generator=rng
    )
    u_bon = torch.empty((bs, 1), device=dev, dtype=torch.float32).uniform_(
        generator=rng
    )

    lg_3d = target_logits.view(bs, B_ver, V)
    p_steps = []
    for s in range(B_ver):
        lg = lg_3d[:, s, :]
        scaled = lg.float() / temps.view(bs, 1).clamp_min(1.0e-5)
        p = torch.softmax(scaled - scaled.amax(dim=-1, keepdim=True), dim=-1)
        _, sidx = lg.sort(dim=-1, descending=True, stable=True)
        sp = p.gather(-1, sidx)
        ranks = torch.arange(V, device=dev, dtype=torch.int32).view(1, V)
        tk_eff = torch.where(top_ks > 0, top_ks, V).view(bs, 1)
        cum_p = sp.cumsum(dim=-1)
        rm = (
            (ranks >= tk_eff)
            | ((cum_p - sp) > top_ps.view(bs, 1))
            | (sp < (sp[:, :1] * min_ps.view(bs, 1)))
        )
        rm[:, 0] = False
        sp = sp.masked_fill(rm, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1.0e-20)
        p_filt = torch.zeros_like(p).scatter_(-1, sidx, sp)
        if bool(is_greedy.any()):
            top1 = lg.argmax(dim=-1, keepdim=True)
            one_hot = torch.zeros_like(p_filt).scatter_(1, top1, 1.0)
            p_filt = torch.where(is_greedy.view(bs, 1), one_hot, p_filt)
        p_steps.append(p_filt)

    p_all = torch.stack(p_steps, dim=1)  # [bs, B_ver, V]
    y_prop = candidates[:, 1:]
    c_ids64 = cand_ids.to(torch.int64)
    p_y = p_all[:, :gamma, :].gather(-1, y_prop.unsqueeze(-1)).squeeze(-1)
    q_y = (q_cand * (c_ids64 == y_prop.unsqueeze(-1)).float()).sum(dim=-1)
    acc_ok = u_acc < (p_y / q_y.clamp_min(1.0e-20)).clamp_max(1.0)
    accept_len = acc_ok.to(torch.int32).cumprod(dim=1).sum(dim=1).to(torch.int32)

    s_b = accept_len.to(torch.int64)
    p_b = p_all.gather(1, s_b.view(bs, 1, 1).expand(bs, 1, V)).squeeze(1)
    s_clamped = s_b.clamp_max(gamma - 1)
    K_cand = c_ids64.shape[-1]
    c_b = c_ids64.gather(1, s_clamped.view(bs, 1, 1).expand(bs, 1, K_cand)).squeeze(1)
    q_b = q_cand.gather(1, s_clamped.view(bs, 1, 1).expand(bs, 1, K_cand)).squeeze(1)
    q_b_active = torch.where((s_b < gamma).unsqueeze(1), q_b, torch.zeros_like(q_b))
    p_res = p_b.clone()
    p_res.scatter_add_(1, c_b, -q_b_active)
    p_res.clamp_min_(0.0)
    r_sum = p_res.sum(dim=-1, keepdim=True)
    p_res = torch.where(r_sum > 1.0e-12, p_res / r_sum.clamp_min(1.0e-20), p_b)
    cdf = p_res.cumsum(dim=-1)
    hit = (cdf > u_bon) & (p_res > 0.0)
    first_hit = torch.where(hit, torch.arange(V, device=dev).unsqueeze(0), V).amin(
        dim=-1
    )
    bonus = torch.where(hit.any(dim=-1), first_hit, p_res.argmax(dim=-1))
    return accept_len, bonus, p_all


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "case",
    [
        "pr28_5_peaks_same_tile",
        "12_peaks_same_tile_topk20",
        "12_peaks_same_tile_topp_decoy",
        "12_peaks_same_tile_minp",
        "bf16_cutoff_ties_and_grammar_inf",
        "flat_equal_logits",
    ],
)
def test_lossless_sampler_same_tile_peaks_and_boundary_cases(case: str):
    """Regression test for same-tile peak collisions (PR #28 counterexample) and BF16 boundary ties."""
    dev = torch.device("cuda:0")
    V = 248_320
    BLOCK = 1024
    TILES = (V + BLOCK - 1) // BLOCK  # 243
    B_ver, gamma, K_cand = 8, 7, 32

    bs = 16  # 16 independent Monte-Carlo rows sharing identical adversarial logits
    logits_1row = torch.full((V,), -30.0, device=dev, dtype=torch.bfloat16)
    temp_val, top_k_val, top_p_val, min_p_val, max_req_tk = 0.6, 20, 0.95, 0.0, 20

    def same_tile_ids(n_ids: int, tile: int = 0) -> list[int]:
        out = []
        grp = 0
        while len(out) < n_ids:
            for lane in range(4):
                tid = (grp * TILES + tile) * 4 + lane
                assert tid < V and ((tid // 4) % TILES) == tile
                out.append(tid)
                if len(out) == n_ids:
                    break
            grp += 1
        return out

    if case == "pr28_5_peaks_same_tile":
        peaks = [0, 1, 2, 3, 4 * TILES]
        for rank, tid in enumerate(peaks):
            logits_1row[tid] = 5.0 - rank / 32.0
        proposed_target = peaks[-1]
    elif case == "12_peaks_same_tile_topk20":
        # Exceeds TOP_T = 8 in a single tile; certificate must trigger Exact Fallback C.
        peaks = same_tile_ids(12, tile=0)
        for rank, tid in enumerate(peaks):
            logits_1row[tid] = 5.0 - rank / 32.0
        proposed_target = peaks[-1]
    elif case == "12_peaks_same_tile_topp_decoy":
        # 9 peaks in tile 0 where 9th peak (dropped by tile 0) exceeds decoy peaks in tiles 1..3,
        # while tile survivors alone would have summed >= top_p = 0.95 without strict M_outside certificate!
        peaks = same_tile_ids(9, tile=0)
        for tid in peaks[:8]:
            logits_1row[tid] = 4.0  # 8 equal high peaks
        logits_1row[peaks[8]] = 3.5  # 9th peak in tile 0 (belongs inside top_p=0.95!)
        for decoy_tile in (1, 2, 3):
            logits_1row[decoy_tile * 4] = 3.25  # smaller decoys in other tiles
        temp_val, top_k_val, top_p_val, max_req_tk = 0.5, -1, 0.95, -1
        proposed_target = peaks[8]
    elif case == "12_peaks_same_tile_minp":
        peaks = same_tile_ids(12, tile=7)
        for rank, tid in enumerate(peaks):
            logits_1row[tid] = 5.0 - rank / 16.0
        temp_val, top_k_val, top_p_val, min_p_val, max_req_tk = 1.0, -1, 1.0, 0.15, -1
        proposed_target = peaks[9]
    elif case == "bf16_cutoff_ties_and_grammar_inf":
        logits_1row.fill_(-float("inf"))
        peaks = same_tile_ids(10, tile=3) + same_tile_ids(15, tile=5)
        for tid in peaks:
            logits_1row[tid] = 2.5  # 25 tied BF16 tokens across 2 tiles with top_k=20
        temp_val, top_k_val, top_p_val, max_req_tk = 0.8, 20, 1.0, 20
        proposed_target = sorted(peaks)[19]
    else:  # flat_equal_logits
        logits_1row.zero_()
        temp_val, top_k_val, top_p_val, max_req_tk = 1.0, 12, 1.0, 12
        proposed_target = 11

    logits = logits_1row.view(1, 1, V).expand(bs, B_ver, V).contiguous().view(-1, V)

    # Draft proposes `proposed_target` with q = 0.5 (and another token with q = 0.5) so both
    # rejection acceptance `min(1, p(proposed_target)/0.5)` and residual bonus `(p - q)_+` test `proposed_target`.
    cand_ids = torch.zeros((bs, gamma, K_cand), device=dev, dtype=torch.int32)
    for k in range(K_cand):
        cand_ids[:, :, k] = k
    cand_ids[:, :, 0] = proposed_target
    cand_ids[:, :, 1] = (proposed_target + 1) % V
    q_cand = torch.zeros((bs, gamma, K_cand), device=dev, dtype=torch.float32)
    q_cand[:, :, 0] = 0.5
    q_cand[:, :, 1] = 0.5
    candidates = torch.zeros((bs, B_ver), device=dev, dtype=torch.int64)
    candidates[:, 1:] = proposed_target

    temps = torch.full((bs,), temp_val, device=dev, dtype=torch.float32)
    top_ks = torch.full((bs,), top_k_val, device=dev, dtype=torch.int32)
    top_ps = torch.full((bs,), top_p_val, device=dev, dtype=torch.float32)
    min_ps = torch.full((bs,), min_p_val, device=dev, dtype=torch.float32)
    is_greedy = torch.zeros((bs,), device=dev, dtype=torch.bool)
    s1_v = torch.empty((bs * B_ver, 2928), device=dev, dtype=torch.float32)
    s1_i = torch.empty((bs * B_ver, 2928), device=dev, dtype=torch.int32)

    for seed in (101, 202, 303, 404):
        exp_acc, exp_bon, p_all = _dense_full_vocab_oracle(
            candidates=candidates,
            target_logits=logits,
            cand_ids=cand_ids,
            q_cand=q_cand,
            temps=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            min_ps=min_ps,
            is_greedy=is_greedy,
            seed=seed,
        )
        if case == "pr28_5_peaks_same_tile":
            assert float(p_all[0, 0, proposed_target].item()) > 0.17

        act_acc, act_bon = lossless_sparse_rejection_sample(
            candidates=candidates,
            target_logits=logits,
            cand_ids=cand_ids,
            q_cand=q_cand,
            temps=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            min_ps=min_ps,
            is_greedy=is_greedy,
            max_req_top_k=max_req_tk,
            stage1_vals_buf=s1_v,
            stage1_ids_buf=s1_i,
            rng=torch.Generator(device=dev).manual_seed(seed),
        )
        assert torch.equal(act_acc, exp_acc), (case, seed, act_acc, exp_acc)
        assert torch.equal(act_bon, exp_bon), (case, seed, act_bon, exp_bon)


def _build_synthetic_draft_state(cfg: Qwen4DSpine2Config, dev: torch.device):
    H = cfg.hidden_size
    sd = {}
    for i in range(5):
        sd[f"aux_fusion.norms.{i}.weight"] = torch.ones(
            (H,), device=dev, dtype=torch.bfloat16
        )
    sd["aux_fusion.down.weight"] = (
        torch.randn((512, 5 * H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["aux_fusion.up.weight"] = (
        torch.randn((H, 512), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["mtp_slot0.enorm.weight"] = torch.ones((H,), device=dev, dtype=torch.bfloat16)
    sd["mtp_slot0.hnorm.weight"] = torch.ones((H,), device=dev, dtype=torch.bfloat16)
    sd["mtp_slot0.eh_proj.weight"] = (
        torch.randn((H, 2 * H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["mtp_slot0.gate"] = torch.ones((H,), device=dev, dtype=torch.bfloat16) * 0.1
    sd["slot_init.enorm.weight"] = torch.ones((H,), device=dev, dtype=torch.bfloat16)
    sd["slot_init.hnorm.weight"] = torch.ones((H,), device=dev, dtype=torch.bfloat16)
    sd["slot_init.down.weight"] = (
        torch.randn((6 * 512, 2 * H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["slot_init.up"] = (
        torch.randn((6, 512, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["slot_init.slot_embed"] = (
        torch.randn((6, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["context_proj.weight"] = (
        torch.randn((H, 6 * H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["context_norm.weight"] = torch.ones((H,), device=dev, dtype=torch.bfloat16)
    sd["layer_fusion_weights"] = torch.zeros((5, 6), device=dev, dtype=torch.bfloat16)

    for li in range(5):
        p = f"layers.{li}"
        sd[f"{p}.ctx_inject_proj.weight"] = (
            torch.randn((H, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"{p}.ctx_inject_gate"] = (
            torch.ones((H,), device=dev, dtype=torch.bfloat16) * 0.1
        )
        sd[f"{p}.input_layernorm.weight"] = torch.ones(
            (H,), device=dev, dtype=torch.bfloat16
        )
        sd[f"{p}.post_attention_layernorm.weight"] = torch.ones(
            (H,), device=dev, dtype=torch.bfloat16
        )
        sd[f"{p}.attn_conv.base_kernel"] = (
            torch.randn((2, 2, H), device=dev, dtype=torch.bfloat16) * 0.05
        )
        sd[f"{p}.attn_conv.kernel_projection.weight"] = (
            torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"{p}.mlp_conv.base_kernel"] = (
            torch.randn((2, 2, H), device=dev, dtype=torch.bfloat16) * 0.05
        )
        sd[f"{p}.mlp_conv.kernel_projection.weight"] = (
            torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"{p}.qsa_reader.q_proj.weight"] = (
            torch.randn((8192, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"{p}.qsa_reader.k_proj.weight"] = (
            torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"{p}.qsa_reader.v_proj.weight"] = (
            torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"{p}.qsa_reader.o_proj.weight"] = (
            torch.randn((H, 4096), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"{p}.qsa_reader.q_norm.weight"] = torch.zeros(
            (256,), device=dev, dtype=torch.bfloat16
        )
        sd[f"{p}.qsa_reader.k_norm.weight"] = torch.zeros(
            (256,), device=dev, dtype=torch.bfloat16
        )
        sd[f"{p}.qsa_reader.q_scale"] = torch.zeros(
            (16, 256), device=dev, dtype=torch.bfloat16
        )
        sd[f"{p}.qsa_reader.sink_logits"] = torch.zeros(
            (16,), device=dev, dtype=torch.float32
        )
        sd[f"{p}.qsa_reader.o_adapt_down.weight"] = (
            torch.randn((256, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"{p}.qsa_reader.o_adapt_up.weight"] = (
            torch.randn((H, 256), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"{p}.mlp.gate_proj.weight"] = (
            torch.randn((6144, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"{p}.mlp.up_proj.weight"] = (
            torch.randn((6144, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"{p}.mlp.down_proj.weight"] = (
            torch.randn((H, 6144), device=dev, dtype=torch.bfloat16) * 0.02
        )

        gmode = cfg.gdn_modes[li]
        if gmode != "none":
            gp, cp = f"{p}.gdn_reader", f"{p}.clsm_gate"
            sd[f"{gp}.q_proj.weight"] = (
                torch.randn((2048, H), device=dev, dtype=torch.bfloat16) * 0.02
            )
            sd[f"{gp}.in_proj_z.weight"] = (
                torch.randn((4096, H), device=dev, dtype=torch.bfloat16) * 0.02
            )
            sd[f"{gp}.conv_q_weight"] = (
                torch.randn((2048, 4), device=dev, dtype=torch.bfloat16) * 0.1
            )
            sd[f"{gp}.norm.weight"] = torch.ones(
                (128,), device=dev, dtype=torch.bfloat16
            )
            sd[f"{gp}.out_proj.weight"] = (
                torch.randn((H, 4096), device=dev, dtype=torch.bfloat16) * 0.02
            )
            if gmode == "inblock_wy":
                sd[f"{gp}.kv_proj.weight"] = (
                    torch.randn((6144, H), device=dev, dtype=torch.bfloat16) * 0.02
                )
                sd[f"{gp}.in_proj_a.weight"] = (
                    torch.randn((32, H), device=dev, dtype=torch.bfloat16) * 0.02
                )
                sd[f"{gp}.in_proj_b.weight"] = (
                    torch.randn((32, H), device=dev, dtype=torch.bfloat16) * 0.02
                )
                sd[f"{gp}.conv_kv_weight"] = (
                    torch.randn((6144, 4), device=dev, dtype=torch.bfloat16) * 0.1
                )
                sd[f"{gp}.dt_bias"] = torch.zeros(
                    (32,), device=dev, dtype=torch.float32
                )
                sd[f"{gp}.A_log"] = torch.zeros((32,), device=dev, dtype=torch.float32)
            sd[f"{cp}.base_scale"] = torch.full(
                (H,), 0.15, device=dev, dtype=torch.float32
            )
            sd[f"{cp}.h_down.weight"] = (
                torch.randn((128, H), device=dev, dtype=torch.bfloat16) * 0.02
            )
            sd[f"{cp}.s_down.weight"] = (
                torch.randn((128, 32), device=dev, dtype=torch.float32) * 0.05
            )
            sd[f"{cp}.s_down.bias"] = torch.zeros(
                (128,), device=dev, dtype=torch.float32
            )
            sd[f"{cp}.gate_up.weight"] = (
                torch.randn((H, 128), device=dev, dtype=torch.bfloat16) * 0.02
            )

    sd["norm.weight"] = torch.ones((H,), device=dev, dtype=torch.bfloat16)
    sd["bridge.core_ids"] = torch.arange(cfg.qsp_core_k, device=dev, dtype=torch.int64)
    sd["bridge.cluster_token_ids"] = torch.randint(
        0,
        cfg.vocab_size,
        (cfg.qsp_num_clusters, cfg.qsp_cluster_cap),
        device=dev,
        dtype=torch.int32,
    )
    sd["bridge.cluster_is_novel"] = torch.ones(
        (cfg.qsp_num_clusters, cfg.qsp_cluster_cap), device=dev, dtype=torch.bool
    )
    sd["bridge.pfx_q.weight"] = (
        torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["bridge.gate_q.weight"] = (
        torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["bridge.pfx_k.weight"] = (
        torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["bridge.pfx_v.weight"] = (
        torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["bridge.adj_v.weight"] = (
        torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["bridge.gate_e.weight"] = (
        torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["bridge.raw_inv_temp"] = torch.zeros((4,), device=dev, dtype=torch.float32)
    sd["bridge.write_scales"] = torch.full((4,), 0.1, device=dev, dtype=torch.float32)
    sd["bridge.steer_scales"] = torch.full((4,), 0.1, device=dev, dtype=torch.float32)
    sd["bridge.read_res_scales"] = torch.full(
        (4,), 0.1, device=dev, dtype=torch.float32
    )
    sd["bridge.gate_biases"] = torch.zeros((4, 512), device=dev, dtype=torch.float32)
    sd["bridge.rec_gate_biases"] = torch.zeros(
        (3, 512), device=dev, dtype=torch.float32
    )
    for hop in range(4):
        sd[f"bridge.read_norms.{hop}.weight"] = torch.ones(
            (H,), device=dev, dtype=torch.bfloat16
        )
        sd[f"bridge.read_gate.{hop}.weight"] = (
            torch.randn((384, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"bridge.read_down.{hop}.weight"] = (
            torch.randn((384, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"bridge.read_up.{hop}.weight"] = (
            torch.randn((H, 384), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"bridge.cluster_routers.{hop}.weight"] = (
            torch.randn((cfg.qsp_num_clusters, H), device=dev, dtype=torch.bfloat16)
            * 0.02
        )
        sd[f"bridge.emb_norms.{hop}.weight"] = torch.ones(
            (H,), device=dev, dtype=torch.bfloat16
        )
        sd[f"bridge.state_norms.{hop}.weight"] = torch.ones(
            (H,), device=dev, dtype=torch.bfloat16
        )
        sd[f"bridge.ctx_mods.{hop}.weight"] = (
            torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"bridge.steer_e_projs.{hop}.weight"] = (
            torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"bridge.write_projs.{hop}.weight"] = (
            torch.randn((H, 512), device=dev, dtype=torch.bfloat16) * 0.02
        )
        sd[f"bridge.steer_out_projs.{hop}.weight"] = (
            torch.randn((H, 1024), device=dev, dtype=torch.bfloat16) * 0.02
        )

    sd["bridge.innov_norm.weight"] = torch.ones((H,), device=dev, dtype=torch.bfloat16)
    sd["bridge.spine_norm.weight"] = torch.ones(
        (512,), device=dev, dtype=torch.bfloat16
    )
    sd["bridge.innov_down.weight"] = (
        torch.randn((512, H + 512), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["bridge.innov_up.weight"] = (
        torch.randn((H, 512), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["tail_corrector.h_norm.weight"] = torch.ones(
        (H,), device=dev, dtype=torch.bfloat16
    )
    sd["tail_corrector.embed_norm.weight"] = torch.ones(
        (H,), device=dev, dtype=torch.bfloat16
    )
    sd["tail_corrector.lm_norm.weight"] = torch.ones(
        (H,), device=dev, dtype=torch.bfloat16
    )
    sd["tail_corrector.gate_proj.weight"] = (
        torch.randn((2048, 3 * H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["tail_corrector.up_proj.weight"] = (
        torch.randn((2048, 3 * H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["tail_corrector.down_proj.weight"] = (
        torch.randn((H, 2048), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["tail_corrector.pfx_norm.weight"] = torch.ones(
        (H,), device=dev, dtype=torch.bfloat16
    )
    sd["tail_corrector.pfx_q.weight"] = (
        torch.randn((H, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["tail_corrector.pfx_k.weight"] = (
        torch.randn((H, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["tail_corrector.pfx_v.weight"] = (
        torch.randn((H, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    sd["tail_corrector.pfx_o.weight"] = (
        torch.randn((H, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    return sd


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sm80_bf16_fallback_allocates_zero_fp8_tensors_and_captures_graph():
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    hf_cfg = _qwen4_hf_config()
    hf_cfg.vocab_size = 16384
    hf_cfg.dspine2_config["vocab_size"] = 16384
    m = Qwen4DSpine2DraftModel(hf_cfg).to(dev)
    sd = _build_synthetic_draft_state(m.cfg, dev)
    m.load_weights(sd.items())

    embed_w = (
        torch.randn((m.cfg.vocab_size, 2048), device=dev, dtype=torch.bfloat16) * 0.02
    )
    head_w = (
        torch.randn((m.cfg.vocab_size, 2048), device=dev, dtype=torch.bfloat16) * 0.02
    )
    m.bind_target_vocab_and_pack(embed_w, head_w, device=dev, use_fp8=False, max_bs=4)
    assert m.use_fp8 is False

    # Verify ZERO float8_e4m3fn tensors exist anywhere on the model or workspace (SM80/SM86 safe!)
    for obj in (m, m._ws):
        for name, val in vars(obj).items():
            if isinstance(val, torch.Tensor):
                assert val.dtype != torch.float8_e4m3fn, (
                    f"Unexpected FP8 tensor {name} in BF16 mode"
                )

    cb = 2
    kp = {
        lid: torch.randn((512, 2, 256), device=dev, dtype=torch.bfloat16)
        for lid in (23, 27, 31, 35, 39)
    }
    vp = {
        lid: torch.randn((512, 2, 256), device=dev, dtype=torch.bfloat16)
        for lid in (23, 27, 31, 35, 39)
    }
    gp = {
        gl: torch.randn((8, 32, 128, 128), device=dev, dtype=torch.float32) * 0.02
        for gl in (34, 38)
    }
    anc_tok = torch.tensor([10, 20], device=dev, dtype=torch.int64)
    anc_pos = torch.tensor([128, 256], device=dev, dtype=torch.int64)
    vprev = torch.ones((cb,), device=dev, dtype=torch.bool)
    h_prev = torch.randn((cb, 2048), device=dev, dtype=torch.bfloat16)
    aux_prev = torch.randn((cb, 5, 2048), device=dev, dtype=torch.bfloat16)
    sel = {
        lid: torch.randint(1, 400, (cb, 2048), device=dev, dtype=torch.int32)
        for lid in (23, 27, 31, 35, 39)
    }
    cnt = {
        lid: torch.full((cb,), 128, device=dev, dtype=torch.int32)
        for lid in (23, 27, 31, 35, 39)
    }
    ms = torch.arange(cb, device=dev, dtype=torch.int32)
    bx = {
        gl: torch.randn((cb, 3, 2048), device=dev, dtype=torch.bfloat16)
        for gl in (34, 38)
    }
    bv = torch.ones((cb, 3), device=dev, dtype=torch.bool)

    def step():
        return m.forward_draft_step(
            anc_tok=anc_tok,
            anc_pos=anc_pos,
            valid_prev=vprev,
            h_prev=h_prev,
            aux_prev=aux_prev,
            qsa_k_pools=kp,
            qsa_v_pools=vp,
            qsa_sel_slots=sel,
            qsa_sel_cnts=cnt,
            gdn_ssm_pools=gp,
            gdn_mamba_slots=ms,
            gdn_bnd_x=bx,
            gdn_bnd_valid=bv,
            sampling_mode="greedy",
        )

    for _ in range(2):
        eager_toks, _, _ = step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(m._ws.out_toks[:cb], eager_toks)


def test_qwen4_sglang100_config_aliases_and_qsa_ring_sizing():
    from transformers import CONFIG_MAPPING

    from sglang_dspine.qwen4.config import normalize_qwen4_target_config_dict

    register_qwen4_config_aliases()
    assert "qwen4_moe" in CONFIG_MAPPING
    assert "qwen4" in CONFIG_MAPPING
    normalized = normalize_qwen4_target_config_dict(
        {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {"model_type": "qwen4_moe_text"},
        }
    )
    assert normalized is not None
    assert normalized["architectures"] == ["Qwen4ExpForConditionalGeneration"]
    assert qsa_pending_ring_size(4, 1) == 4
    assert qsa_pending_ring_size(4, 4) == 8
    assert qsa_pending_ring_size(4, 8) == 16
    assert qsa_pending_ring_size(4, 16) == 32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_commit_dflash_block_zero_sync_kernel():
    dev = torch.device("cuda:0")
    candidates = torch.tensor(
        [[10, 11, 12, 13, 14, 15, 16, 17], [20, 21, 22, 23, 24, 25, 26, 27]],
        device=dev,
        dtype=torch.int64,
    )
    accept_len = torch.tensor([3, 0], device=dev, dtype=torch.int32)
    bonus = torch.tensor([99, 88], device=dev, dtype=torch.int64)
    prefix_lens = torch.tensor([100, 50], device=dev, dtype=torch.int32)
    output_ids = torch.zeros_like(candidates)
    commit_lens = torch.zeros((2,), device=dev, dtype=torch.int32)
    new_seq_lens = torch.zeros((2,), device=dev, dtype=torch.int32)
    commit_dflash_block(
        candidates=candidates,
        num_correct_drafts=accept_len,
        bonus_tokens=bonus,
        prefix_lens=prefix_lens,
        out_tokens=output_ids,
        num_accept_tokens_out=commit_lens,
        new_seq_lens_out=new_seq_lens,
    )
    assert commit_lens.tolist() == [4, 1]
    assert new_seq_lens.tolist() == [104, 51]
    assert output_ids[0, :4].tolist() == [11, 12, 13, 99]
    assert output_ids[1, :1].tolist() == [88]
