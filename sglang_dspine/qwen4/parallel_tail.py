"""Optional Qwen4 DSpine2 proposal scheduling. No target layer or verifier writes."""

import dataclasses
import logging
import os

import torch
import triton
import triton.language as tl

from .kernels import linear_fp8_or_bf16
from .proposal_topk import _run as tile_select

log = logging.getLogger(__name__)


@triton.jit
def _swiglu_once(gu, out, scales, F: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, F)
    pos = row
    g = tl.load(gu + pos * (2 * F) + j).to(tl.float32)
    u = tl.load(gu + pos * (2 * F) + F + j).to(tl.float32)
    a = ((g * tl.sigmoid(g)) * u).to(tl.bfloat16).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(a), axis=0) / 448.0, 1.0e-12)
    tl.store(scales + row, scale)
    tl.store(
        out + row * F + j,
        tl.maximum(-448.0, tl.minimum(a / scale, 448.0)).to(tl.float8e4nv),
    )


def swiglu(model, gu, out, scales):
    _swiglu_once[(gu.shape[0],)](
        gu, out, scales, F=model.cfg.tail_intermediate_size, num_warps=8
    )


def pack(w):
    """Store contiguous tiles in the draft's private table, not the target head.

    Logical ID 4*(group*243 + tile) + lane maps to tile*1024 + 4*group + lane.
    Padded positions are masked by the selection kernel before any token is emitted.
    """
    n = 243 * 1024
    ids = torch.arange(n, dtype=torch.long, device=w.w_fp8_row.device)
    idx = ((ids % 1024 // 4) * 243 + ids // 1024) * 4 + ids % 4
    idx = idx.clamp_max(w.out_features - 1)
    y = w.w_fp8_row.view(torch.uint8).index_select(0, idx).view(w.w_fp8_row.dtype)
    sc = w.scale_1d.index_select(0, idx).contiguous()
    return dataclasses.replace(
        w,
        w_fp8_row=y,
        w_fp8_col=y.T,
        scale_1d=sc,
        scale_2d=sc.view(1, -1),
        out_features=n,
    )


def _probe(model, packed):
    """Require the same scores after unpermuting rows, and the same candidate order."""
    from .tail_and_commit import triton_fast_vocab_topk

    device = model.device
    gen = torch.Generator(device=device).manual_seed(531)
    ws = model._ws
    for bs in sorted({1, min(8, ws.max_bs), min(32, ws.max_bs)}):
        x = torch.randn(
            (7 * bs, 2048), device=device, generator=gen, dtype=torch.float32
        ).to(torch.float8_e4m3fn)
        scale = torch.full((7 * bs, 1), 0.125, device=device, dtype=torch.float32)
        ref = linear_fp8_or_bf16(None, model.lm_head_pack, x_fp8=x, x_scale=scale)
        got = linear_fp8_or_bf16(None, packed, x_fp8=x, x_scale=scale)
        restored = (
            got.view(7 * bs, 243, 256, 4)
            .transpose(1, 2)
            .reshape(7 * bs, -1)[:, : ref.size(1)]
        )
        if not torch.equal(ref, restored):
            return False
        a = triton_fast_vocab_topk(ref, 1024, ws.stage1_vals, ws.stage1_ids)
        b = tile_select(got, 1024, ws.stage1_vals, ws.stage1_ids, 7, 1, packed=True)
        if not torch.equal(a, b):
            return False
    return True


def setup(model):
    """Bind everything before graph capture. No stream creation, probing or host decisions on replay."""
    cfg = model.cfg
    method = os.getenv("SGLANG_DSPINE2_PROPOSAL", "exact")
    model._tail_path = "stock"
    model._vocab_path = "stock"
    model._pass1_shard = None
    model._vocab_group = None
    model._proposal_stream = None
    if method == "stock":
        return
    if method != "exact":
        raise ValueError("SGLANG_DSPINE2_PROPOSAL must be stock or exact")
    if (
        not model.use_fp8
        or not model.embed_w.is_cuda
        or cfg.pass1_topk_cand != 1024
        or cfg.num_proposals != 7
        or cfg.hidden_size != 2048
        or cfg.tail_intermediate_size != 4096
        or cfg.vocab_size != 248320
        or cfg.tail_use_self_attn
        or not torch.version.cuda
        or cfg.qsp_inject_pos != "pre_mlp"
        or not all(
            w.use_fp8 and not w.block_fp8
            for w in (model.lm_head_pack, model.tail_w_gu, model.tail_down)
        )
    ):
        log.info("DSpine2: keeping stock proposal path for this layout")
        return
    # A private packed copy and the numerical probe coexist at bind time.
    # If that transient peak does not fit, keep the existing head.
    free, _ = torch.cuda.mem_get_info(model.device)
    probe_rows = 7 * min(model._ws.max_bs, 32)
    transient_bytes = (243 * 1024) * (cfg.hidden_size + 4 + 6 * probe_rows)
    if free < transient_bytes:
        log.warning("DSpine2: insufficient memory for Exact probe; using stock")
        return
    try:
        packed = pack(model.lm_head_pack)
        if not _probe(model, packed):
            log.warning("DSpine2: projection parity probe failed; using stock proposal")
            return
        side = (
            torch.cuda.Stream(device=model.device)
            if os.getenv("SGLANG_DSPINE2_TAIL_OVERLAP", "1") == "1"
            else None
        )
    except (RuntimeError, NotImplementedError, ImportError, AttributeError) as exc:
        if any(
            message in str(exc).lower()
            for message in (
                "illegal memory access",
                "device-side assert",
                "misaligned address",
            )
        ):
            raise
        log.warning("DSpine2: proposal probe unavailable; using stock: %s", exc)
        return
    model.lm_head_pack = packed
    model._proposal_stream = side
    model._vocab_path = "packed"
    model._tail_path = "exact"
    log.info(
        "DSpine2 proposal: requested=%s active=%s vocab=%s",
        method,
        model._tail_path,
        model._vocab_path,
    )


def _probe_shard(model, group):
    from .proposal_topk import shard_range

    first, count = shard_range(group.rank_in_group, group.world_size)
    head = model.lm_head_pack
    rows = slice(first * 1024, (first + count) * 1024)
    w = head.w_fp8_row[rows]
    scales = head.scale_1d[rows]
    shard = dataclasses.replace(
        head,
        w_fp8_row=w,
        w_fp8_col=w.T,
        scale_1d=scales,
        scale_2d=scales.view(1, -1),
        out_features=w.size(0),
    )
    g = torch.Generator(device=model.device).manual_seed(420)
    for bs in sorted({1, min(8, model._ws.max_bs), min(32, model._ws.max_bs)}):
        x = torch.randn((7 * bs, 2048), device=model.device, generator=g).to(
            torch.float8_e4m3fn
        )
        scale = torch.full((7 * bs, 1), 0.125, device=model.device)
        full = linear_fp8_or_bf16(None, head, x_fp8=x, x_scale=scale)
        part = linear_fp8_or_bf16(None, shard, x_fp8=x, x_scale=scale)
        if not torch.equal(full[:, rows], part):
            return None
    return shard


def setup_tp_vocab(model, group):
    """All ranks must agree on collectives, even after a local fallback."""
    if group is None:
        return
    shard = None
    if (
        model._vocab_path == "packed"
        and group.world_size in (2, 4, 8, 16)
        and os.getenv("SGLANG_DSPINE2_TP_VOCAB", "1") == "1"
    ):
        try:
            shard = _probe_shard(model, group)
        except (torch.cuda.OutOfMemoryError, NotImplementedError):
            pass
    ready = torch.tensor([shard is not None], device=model.device, dtype=torch.int32)
    torch.distributed.all_reduce(
        ready, op=torch.distributed.ReduceOp.MIN, group=group.device_group
    )
    if ready.item():
        model._pass1_shard = shard
        model._vocab_group = group
        log.info("DSpine2 sharded proposal projection active on TP%d", group.world_size)
    else:
        log.info("DSpine2 using replicated proposal projection")


def sync_projection_inputs(group, hidden, normalized, quantized, scales, amax):
    """Use one rank's complete draft state for all vocabulary tiles and Tail.

    A collective on the preceding layers does not guarantee bit-identical
    hidden rows on every rank. Combining tiles from different rows would
    change the proposal. Pack the existing BF16, FP8 and FP32 bit patterns
    without requantizing. All five row sizes are multiples of four bytes.
    """
    inputs = (hidden, normalized, quantized, scales, amax)
    words = [t.view(torch.int32).flatten() for t in inputs]
    packed = torch.cat(words)
    group.broadcast(packed, src=0)
    parts = packed.split([t.numel() for t in words])
    return tuple(part.view(t.dtype).view_as(t) for part, t in zip(parts, inputs))


def shortlist(model, logits, k, vals, ids):
    if model._vocab_group is not None:
        from .proposal_topk import sharded_topk

        return sharded_topk(logits, k, model._vocab_group)
    if model._vocab_path == "packed":
        return tile_select(logits, k, vals, ids, 7, 1, packed=True)
    from .tail_and_commit import triton_fast_vocab_topk

    return triton_fast_vocab_topk(
        logits, k, vals, ids, num_proposals=model.cfg.num_proposals
    )
