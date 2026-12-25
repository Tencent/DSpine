"""Generalized single-launch fused input staging for the static DSpine2 draft CUDA graph.

Supports arbitrary draft block size `gamma >= 1` (`B=5`, `B=8`, etc.), arbitrary
batch size / concurrency `1 <= bs <= cap_bs`, arbitrary hidden size `H`, and
arbitrary sparse attention window `sparse_topk`.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _stage_draft_inputs_kernel(
    req,
    seq,
    bonus,
    pos,
    temps,
    prev,
    sparse,
    ids_out,
    pos_out,
    temp_out,
    greedy_out,
    req_out,
    seq_out,
    prev_out,
    sparse_out,
    nonpad,
    ref_nonpad,
    bs,
    max_reqs,
    mask_id,
    bs_stride,
    time_stride,
    bonus_stride,
    GAMMA: tl.constexpr,
    PAD_GAMMA: tl.constexpr,
    H: tl.constexpr,
    EVEN_H: tl.constexpr,
    K_COPY: tl.constexpr,
    SRC_K_STRIDE: tl.constexpr,
    DST_K_STRIDE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ALL_GREEDY: tl.constexpr,
    HAS_NONPAD: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, PAD_GAMMA)
    valid_col = col < GAMMA
    off = i * GAMMA + col

    if i >= bs:
        tl.store(req_out + i, 0)
        tl.store(seq_out + i, 0)
        tl.store(temp_out + i, 0.0)
        tl.store(greedy_out + i, 1)
        tl.store(ids_out + off, mask_id, mask=valid_col)
        tl.store(pos_out + off, 0, mask=valid_col)
        return

    if HAS_NONPAD:
        if i == 0:
            tl.store(nonpad, tl.load(ref_nonpad))

    r = tl.load(req + i).to(tl.int64)
    tl.store(req_out + i, r)
    tl.store(seq_out + i, tl.load(seq + i))

    tok = tl.load(bonus + i * bonus_stride).to(tl.int64)
    tl.store(ids_out + off, tl.where(col == 0, tok, mask_id), mask=valid_col)
    tl.store(
        pos_out + off,
        tl.load(pos + i * bs_stride + col * time_stride, mask=valid_col, other=0),
        mask=valid_col,
    )

    if ALL_GREEDY:
        tl.store(temp_out + i, 0.0)
        tl.store(greedy_out + i, 1)
    else:
        t = tl.load(temps + i).to(tl.float32)
        g = t < 1.0e-5
        tl.store(temp_out + i, tl.where(g, 0.0, t))
        tl.store(greedy_out + i, g)

    r_clamped = tl.minimum(tl.maximum(r, 0), max_reqs - 1)
    lane = tl.arange(0, 1024)
    src_h = prev + r_clamped * H
    dst_h = prev_out + i * H
    for c0 in tl.static_range(0, H, 1024):
        d = c0 + lane
        if EVEN_H:
            tl.store(dst_h + d, tl.load(src_h + d))
        else:
            hm = d < H
            tl.store(dst_h + d, tl.load(src_h + d, mask=hm, other=0.0), mask=hm)

    offs_s = tl.arange(0, BLOCK_K)
    src_s = sparse + r_clamped * SRC_K_STRIDE
    dst_s = sparse_out + i * DST_K_STRIDE
    for s0 in tl.static_range(0, K_COPY, BLOCK_K):
        s_idx = s0 + offs_s
        sm = s_idx < K_COPY
        tl.store(
            dst_s + s_idx,
            tl.load(src_s + s_idx, mask=sm, other=-1),
            mask=sm,
        )


def stage_draft_graph_inputs(
    worker,
    batch,
    draft_input,
    verify_window,
    bs: int,
    sampling_info,
    buffers,
    ref_nonpad=None,
    pad_bs: int = 0,
    check: bool = False,
) -> bool:
    """Populate all DSpine2 draft CUDA Graph input buffers in a single Triton launch."""
    ctx = worker.draft_model._static_graph_bufs
    sampler = worker._draft_sampler
    gamma = int(worker.gamma)
    if gamma < 1 or ctx is None or bs <= 0 or sampler is None:
        return False

    req = batch.req_pool_indices
    seq = batch.seq_lens
    bonus_flat = draft_input.bonus_tokens.view(-1)
    pos = verify_window.positions_2d
    prev = worker._last_hidden
    sparse = worker._last_sparse_slots
    ids, positions = buffers.input_ids, buffers.positions
    greedy = sampling_info is None or sampling_info.is_all_greedy
    temps = seq if greedy else sampling_info.temperatures.view(-1)
    nonpad = getattr(buffers, "num_token_non_padded", None)

    cap = min(int(ctx["cap_bs"]), int(sampler.max_bs))
    if bs > cap:
        return False
    launch_bs = max(bs, min(int(pad_bs) if pad_bs > 0 else cap, cap))

    hidden = int(prev.shape[1])
    src_k_stride = int(sparse.shape[1])
    dst_k_stride = int(ctx["anchor_sparse_slots"].shape[1])
    k_copy = min(dst_k_stride, src_k_stride, int(ctx["sparse_topk"]))

    if (
        hidden <= 0
        or k_copy < 0
        or not req.is_contiguous()
        or not seq.is_contiguous()
        or bonus_flat.numel() < bs
        or temps.numel() < bs
        or not ids.is_contiguous()
        or not positions.is_contiguous()
        or ids.numel() < launch_bs * gamma
        or positions.numel() < launch_bs * gamma
        or not temps.is_cuda
        or not prev.is_contiguous()
        or not sparse.is_contiguous()
        or int(ctx["anchor_prev_hidden"].shape[1]) != hidden
        or pos.ndim != 2
        or int(pos.shape[1]) < gamma
        or (
            torch.is_tensor(nonpad)
            and (nonpad.numel() != 1 or not nonpad.is_cuda or ref_nonpad is None)
        )
    ):
        return False

    # Keep runtime KV pool references aligned with `stage_static_graph_context_direct`.
    target_worker = getattr(worker, "_target_worker", None)
    if target_worker is not None:
        ctx["target_pool"] = target_worker.model_runner.token_to_kv_pool
    model_runner = getattr(worker, "model_runner", None)
    if model_runner is not None and getattr(model_runner, "req_to_token_pool", None) is not None:
        ctx["target_req_to_token"] = model_runner.req_to_token_pool.req_to_token
    ctx["draft_swa_kv_pool"] = getattr(worker, "_swa_kv_pool", None)
    if hasattr(worker.draft_model, "set_runtime_context"):
        worker.draft_model.set_runtime_context(None)

    outs = (
        ids,
        positions,
        sampler.step_temperatures,
        sampler.greedy_mask,
        ctx["req_pool_indices"],
        ctx["anchor_positions"],
        ctx["anchor_prev_hidden"],
        ctx["anchor_sparse_slots"],
    )
    if check:
        orig = [z[:bs].clone() for z in outs[2:]]

    pad_gamma = max(8, triton.next_power_of_2(gamma))
    block_k = 256 if k_copy <= 256 else (512 if k_copy <= 512 else 1024)

    _stage_draft_inputs_kernel[(launch_bs,)](
        req,
        seq,
        bonus_flat,
        pos,
        temps,
        prev,
        sparse,
        *outs,
        nonpad if torch.is_tensor(nonpad) else seq,
        ref_nonpad if torch.is_tensor(nonpad) else seq,
        bs,
        int(prev.shape[0]),
        int(worker._mask_token_id),
        int(pos.stride(0)),
        int(pos.stride(1)),
        int(bonus_flat.stride(0)),
        GAMMA=gamma,
        PAD_GAMMA=pad_gamma,
        H=hidden,
        EVEN_H=(hidden % 1024 == 0),
        K_COPY=max(k_copy, 1),
        SRC_K_STRIDE=src_k_stride,
        DST_K_STRIDE=dst_k_stride,
        BLOCK_K=block_k,
        ALL_GREEDY=bool(greedy),
        HAS_NONPAD=torch.is_tensor(nonpad),
        num_warps=8,
    )
    sampler._staged_bs = launch_bs

    if check:
        expected = torch.full(
            (bs, gamma),
            int(worker._mask_token_id),
            dtype=ids.dtype,
            device=ids.device,
        )
        expected[:, 0].copy_(bonus_flat[:bs])
        pairs = [
            (ids[: bs * gamma], expected.flatten()),
            (positions[: bs * gamma], pos[:bs, :gamma].reshape(-1)),
        ]
        pairs.extend(zip([t[:bs] for t in outs[2:]], orig))
        for idx, (v, target) in enumerate(pairs):
            if not torch.equal(v, target):
                raise RuntimeError(
                    f"Fused draft staging item {idx} differs from reference"
                )
        if launch_bs > bs:
            assert (
                ids[bs * gamma : launch_bs * gamma] == worker._mask_token_id
            ).all()
            assert (positions[bs * gamma : launch_bs * gamma] == 0).all()
    return True
