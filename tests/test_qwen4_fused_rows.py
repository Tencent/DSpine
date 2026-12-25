"""GPU smoke tests for the Qwen4 bounded-sampling fast path."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda, reason="Requires CUDA"
)


def _inputs(bs):
    from sglang_dspine.qwen4 import verify_cuda

    pytest.importorskip("cuda.bindings")
    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.full((bs * 8, 248320), -torch.inf, device=device, dtype=torch.float32)
    temps = torch.full((bs,), 0.6, device=device, dtype=torch.float32)
    ks = torch.full((bs,), 20, device=device, dtype=torch.int32)
    ps = torch.full_like(temps, 0.95)
    ms = torch.zeros_like(temps)
    gr = torch.zeros_like(temps, dtype=torch.bool)
    return verify_cuda, (x, temps, ks, ps, ms, gr)


@pytest.mark.parametrize("bs", [1, 8, 32])
@torch.inference_mode()
def test_top65_rows_and_replay(bs):
    backend, args = _inputs(bs)
    x, temps, ks, ps, _, _ = args
    x[:, :96] = torch.arange(96, device=x.device) * 0.125
    result = backend.dispatch(*args, joint=True)
    if result is None:
        pytest.skip("Compiler or numerical probe unavailable for this device")
    ids, _, count, _, flags, _, _, _, all_ok = result
    assert flags.bool().all() and all_ok
    assert (count >= 20).all()
    assert torch.equal(ids[..., 0], torch.full_like(ids[..., 0], 95))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = backend.fused_rows(*args, joint=True)
    torch.cuda.current_stream().wait_stream(stream)
    # Invalidating just one row must fail the whole batch. The next replay
    # must start from clean counters and accept a different valid support.
    x[-1, :100] = 5.0
    graph.replay()
    assert not result[-1].item()
    x.fill_(-torch.inf)
    x[:, :4] = 1.0
    ks.fill_(2)
    ps.fill_(1.0)
    graph.replay()
    assert result[-1].item()
    assert (result[7].gt(0).sum(-1) == 4).all()
    # A low-temperature, large-offset pivot cannot safely use an absolute
    # FP32 log normalizer. The native fallback handles this case.
    x[:, :4] = 32.0
    temps.fill_(0.0001)
    graph.replay()
    assert not result[-1].item()


@torch.inference_mode()
def test_bound_and_overflow():
    backend, args = _inputs(1)
    x, _, ks, ps, _, _ = args
    ks.fill_(20)
    ps.fill_(1.0)
    x[:, ::972] = 10.0 - torch.arange(x[:, ::972].shape[1], device=x.device)
    result = backend.dispatch(*args, joint=True)
    if result is None:
        pytest.skip("Compiler or numerical probe unavailable for this device")
    assert not result[-1].item()
    assert (result[2] == 8).all()
    x.fill_(-1.0)
    x[:, ::972] = 1.0
    x[:, 1::972] = 2.0
    assert not backend.fused_rows(*args, joint=True)[-1].item()


@pytest.mark.parametrize("neighbor", [2, 65, -1])
@pytest.mark.parametrize("k_first", [1, 2])
@torch.inference_mode()
def test_joint_tie_when_neighbor_changes(neighbor, k_first):
    pytest.importorskip("flashinfer.sampling")
    from sglang_dspine.qwen4.tail_and_commit import lossless_sparse_rejection_sample

    _, (logits, t, k, p, m, gr) = _inputs(2)
    logits[:, :4] = 0.0
    k[0], k[1] = k_first, neighbor
    p.fill_(1.0)
    device = logits.device
    ids = (
        torch.arange(64, device=device, dtype=torch.int32).expand(2, 7, -1).contiguous()
    )
    q = torch.zeros_like(ids, dtype=torch.float32)
    q[..., -1] = 1.0
    # Every proposal is outside the target support. Four equal logits imply
    # four equiprobable residual tokens, even with top_k=1.
    for token in range(4):
        a, y = lossless_sparse_rejection_sample(
            candidates=torch.full((2, 8), 63, device=device, dtype=torch.long),
            target_logits=logits,
            cand_ids=ids,
            q_cand=q,
            temps=t,
            top_ks=k,
            top_ps=p,
            min_ps=m,
            is_greedy=gr,
            max_req_top_k=neighbor,
            _joint=True,
            stage1_vals_buf=torch.empty(0, device=device),
            stage1_ids_buf=torch.empty(0, device=device, dtype=torch.int32),
            _coins=(
                torch.full((2, 7), 0.5, device=device),
                torch.full((2, 1), (token + 0.5) / 4, device=device),
            ),
        )
        assert a[0].item() == 0 and y[0].item() == token


@torch.inference_mode()
def test_invalid_tile_is_never_certified():
    backend, args = _inputs(1)
    logits = args[0]
    logits[:, :88] = torch.arange(88, device=logits.device) * 0.125
    for bad in (torch.nan, torch.inf):
        logits[0, 123] = bad
        result = backend.dispatch(*args, joint=True)
        if result is None:
            pytest.skip("Compiler or numerical probe unavailable for this device")
        assert not result[-1].item()
    logits[0].fill_(-torch.inf)
    assert not backend.fused_rows(*args, joint=True)[-1].item()


@pytest.mark.parametrize("backend_name", ["stock", "fused"])
@pytest.mark.parametrize("inside", [False, True])
@torch.inference_mode()
def test_joint_probability_tie_requires_dense(monkeypatch, backend_name, inside):
    """A tiny score gap can disappear after normalization in FP32."""
    pytest.importorskip("flashinfer.sampling")
    from sglang_dspine.qwen4 import tail_and_commit as tc
    from sglang_dspine.qwen4.joint_filter import dense_joint

    backend, args = _inputs(1)
    x, temps, ks, ps, ms, gr = args
    temps.fill_(1.0)
    ps.fill_(1.0)
    if inside:
        x[:, 0] = 0.1
        x[:, 1] = 0.0
        x[:, 2] = -1.0e-9
        ks.fill_(2)
        last_id = 2
    else:
        x[:, :64] = 0.0
        x[:, 64] = -1.0e-9
        ks.fill_(20)
        last_id = 64
    p = dense_joint(x[:1], temps, ks, ps, ms, gr)
    assert (p > 0).sum().item() == last_id + 1
    assert p[0, last_id - 1].item() == p[0, last_id].item()

    monkeypatch.setattr(tc, "_verify_backend", backend_name)
    monkeypatch.setattr(tc, "_verify_topk", None)
    if backend_name == "fused":
        result = backend.dispatch(*args, joint=True)
        if result is None:
            pytest.skip("Compiler or numerical probe unavailable for this device")
        assert not result[-1].item()

    # A proposal outside the target support always rejects. A draw above
    # the penultimate CDF value must still be able to select the last tie.
    dev = x.device
    covered = torch.ones((), device=dev, dtype=torch.bool)
    length, bonus = tc.lossless_sparse_rejection_sample(
        candidates=torch.full((1, 8), 100, device=dev, dtype=torch.long),
        target_logits=x,
        cand_ids=torch.full((1, 7, 1), 100, device=dev, dtype=torch.int32),
        q_cand=torch.ones((1, 7, 1), device=dev),
        temps=temps,
        top_ks=ks,
        top_ps=ps,
        is_greedy=gr,
        min_ps=ms,
        max_req_top_k=int(ks.item()),
        stage1_vals_buf=torch.empty(0, device=dev),
        stage1_ids_buf=torch.empty(0, device=dev, dtype=torch.int32),
        _joint=True,
        _covered_out=covered,
        _coins=(
            torch.full((1, 7), 0.5, device=dev),
            torch.full((1, 1), 0.995, device=dev),
        ),
    )
    assert not covered.item()
    assert length.item() == 0 and bonus.item() == last_id


@torch.inference_mode()
def test_invalid_verify_geometry_rejected_before_launch():
    from sglang_dspine.qwen4.tail_and_commit import lossless_sparse_rejection_sample

    backend, (x, *params) = _inputs(1)
    t, k, p, m, gr = params
    for bad in (x[:0], x[:-1], x.view(1, 8, -1), x.view(16, -1), x.bfloat16()):
        assert backend.dispatch(bad, *params) is None
        with pytest.raises(ValueError):
            backend.fused_rows(bad, *params)
    for bad in (x[:-1], x.view(1, 8, -1)):
        with pytest.raises(ValueError, match="target_logits"):
            lossless_sparse_rejection_sample(
                candidates=torch.zeros((1, 8), device=x.device, dtype=torch.long),
                target_logits=bad,
                cand_ids=torch.zeros((1, 7, 1), device=x.device, dtype=torch.int32),
                q_cand=torch.ones((1, 7, 1), device=x.device),
                temps=t,
                top_ks=k,
                top_ps=p,
                is_greedy=gr,
                min_ps=m,
                max_req_top_k=20,
                _joint=True,
                stage1_vals_buf=x,
                stage1_ids_buf=k,
            )


@pytest.mark.skipif(
    os.getenv("DSPINE_TEST_LARGE_VOCAB") != "1",
    reason="Set DSPINE_TEST_LARGE_VOCAB=1 to allocate just over 8 GiB of logits",
)
@torch.inference_mode()
def test_large_vocab_row_offsets():
    """Exercise the actual signed int32 overflow boundary on all three kernels."""
    from sglang_dspine.qwen4 import tail_and_commit as tc

    bs, width, vocab = 1082, 8, 248320
    n = bs * width
    assert 8648 * vocab < 2**31 < 8649 * vocab
    backend, args = _inputs(bs)
    x, temps, *_ = args
    dev = x.device
    x.fill_(-12.0)
    rows = torch.arange(n, device=dev)
    wanted = (rows * 37) % vocab
    x[rows, wanted] = 20.0
    vals = torch.empty((n, 243 * 8), device=dev, dtype=torch.float32)
    ids = torch.empty_like(vals, dtype=torch.int32)

    def check():
        actual = ids.gather(1, vals.argmax(-1, keepdim=True)).flatten()
        assert torch.equal(actual.long(), wanted)

    tc._vocab_tile_top16_kernel[(n, 243)](
        x,
        vals,
        ids,
        vocab,
        x.stride(0),
        N_TILES=243,
        BLOCK_V=1024,
        TOP_T=8,
        num_warps=4,
    )
    check()
    vals.fill_(-torch.inf)
    ids.fill_(-1)
    tile_lse = torch.empty((n, 243), device=dev)
    rem = torch.empty_like(tile_lse)
    tc._vocab_tile_topk_and_lse_kernel[(n, 243)](
        x,
        temps,
        vals,
        ids,
        tile_lse,
        rem,
        vocab,
        x.stride(0),
        B_VER=8,
        N_TILES=243,
        BLOCK_V=1024,
        TOP_T=8,
        num_warps=4,
    )
    check()
    result = backend.dispatch(*args, joint=True)
    if result is None:
        pytest.skip("Triton checked; fused CUDA unavailable on this device")
    assert result[-1].item()
    assert torch.equal(result[0][..., 0].flatten(), wanted)
