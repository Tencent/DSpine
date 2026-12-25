"""Safety checks that exercise the plugin without modifying SGLang or model weights."""

import gc
import json
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang_dspine.qwen4 import parallel_tail as proposals
from sglang_dspine.qwen4 import sampling_graph as sampling
from sglang_dspine.qwen4.worker import (
    _continue_slot,
    _load_draft_checkpoint_weights,
    _require_capacity,
    _sync_decision,
)
from sglang_dspine.spec import handle_qwen4_dspine2_server_args


class Request:
    rid = "reusable"
    retraction_count = 0


@pytest.mark.parametrize("enabled", [True, False])
def test_sampling_capture_defers_cyclic_finalizers(monkeypatch, enabled):
    from contextlib import contextmanager

    @contextmanager
    def graph(*args, **kwargs):
        assert not gc.isenabled()
        try:
            yield
        finally:
            assert not gc.isenabled()

    monkeypatch.setattr(torch.cuda, "graph", graph)
    original = gc.isenabled()
    try:
        (gc.enable if enabled else gc.disable)()
        with sampling._capture(None, None):
            assert not gc.isenabled()
        assert gc.isenabled() == enabled
        with pytest.raises(RuntimeError, match="capture failed"):
            with sampling._capture(None, None):
                raise RuntimeError("capture failed")
        assert gc.isenabled() == enabled
    finally:
        (gc.enable if original else gc.disable)()


def test_slot_reuse_and_retraction_do_not_retain_history():
    owners = {}
    a = Request()
    b = Request()
    assert not _continue_slot(owners, 2, a)
    assert _continue_slot(owners, 2, a)
    assert not _continue_slot(owners, 2, b)
    b.retraction_count += 1
    assert not _continue_slot(owners, 2, b)
    assert _continue_slot(owners, 2, b)
    ref = weakref.ref(b)
    del b
    gc.collect()
    assert ref() is None
    assert not _continue_slot(owners, 2, a)
    assert not _continue_slot(owners, 2, None)
    assert not owners


def test_dont_resize_captured_staging():
    _require_capacity(32, 32)
    with pytest.raises(RuntimeError, match="recapture"):
        _require_capacity(33, 32)


def test_tp_decisions_have_an_authoritative_source():
    group = Mock()
    decision = torch.tensor([4, 3])
    _sync_decision(None, decision)
    _sync_decision(group, torch.empty(0))
    _sync_decision(group, decision)
    group.broadcast.assert_called_once_with(decision, src=0)


def test_shard_aliases_fail(tmp_path):
    from safetensors.torch import save_file

    shards = {}
    for i, key in enumerate(["model.test", "test"]):
        shards[key] = f"model-{i}.safetensors"
        save_file({key: torch.arange(4)}, tmp_path / shards[key])
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": shards})
    )
    with pytest.raises(ValueError, match="Duplicate draft parameter"):
        _load_draft_checkpoint_weights(str(tmp_path), torch.device("cpu"))


@pytest.mark.parametrize(
    "bad",
    [
        {"speculative_num_draft_tokens": 4},
        {"enable_dp_attention": True},
        {"enable_linear_replayssm_spec": True},
        {"lora_paths": ["adapter"]},
        {"pp_size": 2},
        {"attn_cp_size": 2},
    ],
)
def test_exclude_incompatible_layouts(bad):
    args = SimpleNamespace(device="cuda", **bad)
    with pytest.raises(ValueError):
        handle_qwen4_dspine2_server_args(args)


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_default_exact_and_portable_fallback(monkeypatch, world):
    monkeypatch.delenv("SGLANG_DSPINE2_PROPOSAL", raising=False)
    for fp8, tp in ((False, 1), (False, 2)):
        model = SimpleNamespace(cfg=SimpleNamespace(), use_fp8=fp8, _tp_size=tp)
        proposals.setup(model)
        assert model._tail_path == "stock" and model._proposal_stream is None
    w = SimpleNamespace(use_fp8=True, block_fp8=False)
    cfg = SimpleNamespace(
        pass1_topk_cand=1024,
        num_proposals=7,
        hidden_size=2048,
        tail_intermediate_size=4096,
        vocab_size=248320,
        tail_use_self_attn=False,
        qsp_inject_pos="pre_mlp",
    )
    model = SimpleNamespace(
        cfg=cfg,
        use_fp8=True,
        _tp_size=world,
        device="cuda",
        embed_w=SimpleNamespace(is_cuda=True),
        lm_head_pack=w,
        tail_w_gu=w,
        tail_down=w,
        _ws=SimpleNamespace(max_bs=32),
    )
    with (
        patch.object(torch.version, "cuda", "13.0"),
        patch.object(torch.cuda, "mem_get_info", return_value=(10**10, 10**10)),
        patch.object(proposals, "pack", return_value=w),
        patch.object(proposals, "_probe", return_value=False),
    ):
        proposals.setup(model)
        assert model._tail_path == "stock" and model.lm_head_pack is w
        with (
            patch.object(proposals, "_probe", return_value=True),
            patch.object(torch.cuda, "Stream", return_value=object()),
        ):
            proposals.setup(model)
            assert model._tail_path == "exact" and model._vocab_path == "packed"
            monkeypatch.setenv("SGLANG_DSPINE2_TAIL_OVERLAP", "0")
            proposals.setup(model)
            assert model._tail_path == "exact" and model._proposal_stream is None
        with patch.object(torch.cuda, "mem_get_info", return_value=(0, 2**30)):
            proposals.setup(model)
            assert model._tail_path == "stock"
        with patch.object(
            proposals, "_probe", side_effect=RuntimeError("illegal memory access")
        ):
            with pytest.raises(RuntimeError, match="illegal memory"):
                proposals.setup(model)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fatal_capture_errors_are_not_retried(monkeypatch):
    obj = sampling.ExactSampler()
    obj.disabled = False
    monkeypatch.setattr(
        sampling, "_Replay", Mock(side_effect=RuntimeError("illegal memory access"))
    )
    x = torch.empty((8, 248320), device="cuda")
    samples = dict(
        candidates=torch.zeros(1, 8, device="cuda", dtype=torch.long),
        target_logits=x,
        cand_ids=torch.zeros(1, 7, 1024, device="cuda", dtype=torch.int32),
        q_cand=torch.zeros(1, 7, 1024, device="cuda"),
        temps=torch.ones(1, device="cuda"),
        top_ks=torch.tensor([20], device="cuda"),
        top_ps=torch.ones(1, device="cuda"),
        min_ps=torch.zeros(1, device="cuda"),
        is_greedy=torch.zeros(1, device="cuda", dtype=torch.bool),
        max_req_top_k=20,
    )
    with pytest.raises(RuntimeError, match="illegal memory"):
        obj(**samples)
    assert not obj.disabled


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("length", [77, 2048, 4097])
def test_absent_sparse_tap_uses_only_committed_kv(length):
    from sglang_dspine.qwen4.tail_and_commit import _normalize_qsa_phys_slots_kernel

    dev = "cuda"
    rtt = torch.arange(3 * 8192, dtype=torch.int32, device=dev).view(3, -1)
    ids = torch.full((3, 2048), -31, dtype=torch.int32, device=dev)
    cnt = torch.full((3,), -1, dtype=torch.int32, device=dev)
    raw = torch.full((2, 8), -1, device=dev, dtype=torch.int32)

    def t(i):
        return torch.tensor([i], device=dev, dtype=torch.long)

    _normalize_qsa_phys_slots_kernel[(1,)](
        raw,
        t(length - 1),
        t(1),
        t(length),
        rtt,
        ids,
        cnt,
        raw.stride(0),
        rtt.stride(0),
        K_RAW=0,
        K_SEL=2048,
        W_LOC=512,
        IS_BLOCK_IDX=False,
        COMPRESS_RATIO=4,
        num_warps=4,
    )
    actual = length if length <= 2048 else 512
    assert cnt.tolist() == [-1, actual, -1]
    assert torch.equal(ids[1, :actual], rtt[1, length - actual : length])
    assert (
        (ids[1, actual:] == -1).all()
        and (ids[0] == -31).all()
        and (ids[2] == -31).all()
    )
