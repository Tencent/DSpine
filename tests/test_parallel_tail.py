"""CUDA regression tests for the draft head and causal seven-position Tail."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda, reason="Requires CUDA"
)


@pytest.mark.parametrize("bs", [1, 8, 32])
@torch.inference_mode()
def test_swizzle_shortlist_and_replay(bs):
    from sglang_dspine.qwen4.proposal_topk import _run
    from sglang_dspine.qwen4.tail_and_commit import triton_fast_vocab_topk

    n = bs * 7
    raw = torch.empty(n, 248320, device="cuda", dtype=torch.bfloat16)
    packed = torch.empty(n, 248832, device="cuda", dtype=torch.bfloat16)

    def scratch():
        return (
            torch.empty(n, 2928, device="cuda"),
            torch.empty(n, 2928, device="cuda", dtype=torch.int32),
        )

    ref_scratch = scratch()
    scratch1 = scratch()
    index = torch.arange(248320, device="cuda")
    physical = ((index // 4) % 243) * 1024 + (index // 972) * 4 + index % 4
    assert physical.unique().numel() == 248320

    def fast(k):
        return _run(packed, k, *scratch1, 7, 1, packed=True)

    def check(got, k):
        target = triton_fast_vocab_topk(raw, k, *ref_scratch)
        assert torch.equal(target, got)
        assert ((got >= 0) & (got < 248320)).all()

    raw.normal_()
    packed.fill_(float("inf"))
    packed[:, physical] = raw
    check(fast(1024), 1024)
    check(fast(512), 512)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = fast(1024)
    for case in ("normal", "ties", "zero", "cluster", "negative", "masked"):
        raw.normal_()
        if case == "ties":
            raw.round_()
        if case == "zero":
            raw.zero_()
            raw[:, ::2] = -0.0
        if case == "cluster":
            raw[:, ::972] = 20.0
        if case == "negative":
            raw.uniform_(-15.0, -1.0)
        if case == "masked":
            raw.fill_(-torch.inf)
        packed[:, physical] = raw
        graph.replay()
        check(got, 1024)


@pytest.mark.parametrize("bs", [1, 8, 32])
@torch.inference_mode()
def test_swiglu_same_quantized_bytes(bs):
    from sglang_dspine.qwen4.kernels import _swiglu_bf16_or_fp8_kernel
    from sglang_dspine.qwen4.parallel_tail import _swiglu_once

    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Native E4M3 support required")
    g = torch.Generator(device="cuda").manual_seed(20261221)
    gu = torch.randn((bs, 8192), device="cuda", dtype=torch.bfloat16, generator=g)
    sc = torch.empty(bs, device="cuda")
    out = torch.empty((bs, 4096), device="cuda", dtype=torch.float8_e4m3fn)
    other = torch.empty_like(out)
    other_sc = torch.empty_like(sc)
    _swiglu_bf16_or_fp8_kernel[(bs,)](
        gu,
        gu,
        out,
        sc,
        WRITE_FP8=True,
        D_FF=4096,
        BLOCK_FF=2048,
        GROUP128=False,
        num_warps=8,
    )
    _swiglu_once[(bs,)](gu, other, other_sc, F=4096, num_warps=8)
    assert torch.equal(sc, other_sc)
    assert torch.equal(out.view(torch.uint8), other.view(torch.uint8))


@torch.inference_mode()
def test_degenerate_tail_proposal():
    from sglang_dspine.qwen4.tail_and_commit import _cand_topk_topp_sample_kernel

    K = 1024
    x = torch.full((3, K), -torch.inf, device="cuda")
    x[1].fill_(-1.0e21)
    x[2].fill_(torch.nan)
    ids = torch.arange(K, device="cuda", dtype=torch.int32).repeat(3, 1)
    q = torch.zeros((3, 7, K), device="cuda")
    cur = torch.empty(3, dtype=torch.long, device="cuda")
    out = torch.empty(3, 7, dtype=torch.long, device="cuda")
    f = lambda t: torch.full((3,), t, device="cuda")
    _cand_topk_topp_sample_kernel[(3,)](
        x,
        ids,
        f(0.6),
        f(20).int(),
        f(0.95),
        f(0.0),
        f(False),
        torch.rand(3, 7, device="cuda"),
        q,
        cur,
        out,
        0,
        B_MAX=7,
        K_CAND=K,
        num_warps=8,
    )
    assert (q[:, 0, :].sum(-1) == 1).all()
    assert (q[:, 0, 0] == 1).all() and (cur == out[:, 0]).all() and (cur == 0).all()


@torch.inference_mode()
def test_low_temperature_joint_target():
    """A point-mass proposal must not turn the target into argmax."""
    pytest.importorskip("flashinfer.sampling")
    from sglang_dspine.qwen4.tail_and_commit import lossless_sparse_rejection_sample

    bs = 4
    f = lambda value: torch.full((bs,), value, device="cuda")
    x = torch.full((bs * 8, 248320), -torch.inf, dtype=torch.float32, device="cuda")
    x[:, 0] = 0.0
    x[:, 1] = 5.0e-6
    # With T=5e-6 the lower ID has probability 1/(1+e) ~= .269.
    # A temperature clamped to 1e-5 would incorrectly give it .378.
    ids = torch.arange(64, device="cuda", dtype=torch.int32).repeat(bs, 7, 1)
    q = torch.zeros_like(ids, dtype=torch.float32)
    q[:, :, 63] = 1.0
    a, b = lossless_sparse_rejection_sample(
        candidates=torch.full((bs, 8), 63, device="cuda", dtype=torch.long),
        target_logits=x,
        cand_ids=ids,
        q_cand=q,
        temps=f(5.0e-6),
        top_ks=f(2).int(),
        top_ps=f(1.0),
        min_ps=f(0.0),
        is_greedy=f(False).bool(),
        max_req_top_k=-1,
        stage1_vals_buf=torch.empty(0, device="cuda"),
        stage1_ids_buf=torch.empty(0, device="cuda", dtype=torch.int32),
        _joint=True,
        _coins=(
            torch.full((bs, 7), 0.5, device="cuda"),
            torch.tensor([[0.1], [0.25], [0.30], [0.9]], device="cuda"),
        ),
    )
    assert a.tolist() == [0] * bs and b.tolist() == [0, 0, 1, 1]
