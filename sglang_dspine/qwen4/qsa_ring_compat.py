"""Zero-patch QSA pending-ring widening for Qwen4-DSpine2 (`B = 8`) on SGLang 1.0.0.

Stock SGLang 1.0.0 sized QSA's per-request pending index-key ring to a single
compression group (`compress_ratio = 4`), limiting `TARGET_VERIFY` windows to
`speculative_num_draft_tokens <= 4`. Newer SGLang releases added
`qsa_pending_ring_size(compress_ratio, speculative_num_draft_tokens)` (`16` slots
per request for `B = 8`). When running on SGLang 1.0.0 (where `qsa_pending_ring_size`
is not yet present), this module widens the QSA pending ring via `HookRegistry`
strictly when `--speculative-algorithm DSPINE` is active.
"""

from __future__ import annotations

import sys
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

_registered = False


def qsa_pending_ring_size(compress_ratio: int, max_rows_per_request: int = 1) -> int:
    span = int(compress_ratio) + max(int(max_rows_per_request), 1) - 1
    return 1 << (span - 1).bit_length()


def _active_dspine_ring_size(compress_ratio: int) -> int:
    try:
        from sglang.srt.runtime_context import get_spec

        from sglang_dspine.spec import is_dspine

        spec = get_spec()
        if is_dspine(getattr(spec, "speculative_algorithm", None) or ""):
            draft_tokens = max(
                1, int(getattr(spec, "speculative_num_draft_tokens", 1) or 1)
            )
            return qsa_pending_ring_size(compress_ratio, draft_tokens)
    except Exception:
        pass
    return int(compress_ratio)


@triton.jit
def _qsa_graph_row_metadata_ring_kernel(
    row_seq_lens_ptr,
    row_req_pool_ptr,
    compressed_lens_ptr,
    write_locs_ptr,
    page_table_ptr,
    logical_positions_ptr,
    state_slots_ptr,
    ring_locs_ptr,
    req_to_token_ptr,
    req_to_token_row_stride,
    max_pages,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
    FULL_PAGE: tl.constexpr,
    PAGE_BLOCK: tl.constexpr,
    seq_lens_ptr,
    req_pool_ptr,
    row_prefix_lens_ptr,
    bs,
    num_padding,
    extend_len,
    seq_offset,
    MODE: tl.constexpr,
):
    row = tl.program_id(0)
    if MODE == 0 or MODE == 1:
        req_row = row if MODE == 0 else row // extend_len
        real = req_row < bs - num_padding
        base = tl.load(seq_lens_ptr + req_row, real, other=0).to(tl.int32)
        req = tl.load(req_pool_ptr + req_row, real, other=0).to(tl.int64)
        if MODE == 0:
            seq_len = tl.where(real, base + seq_offset, 1)
            prefix = tl.maximum(seq_len - 1, 0)
        else:
            seq_len = tl.where(real, base + row % extend_len + 1, 1)
            prefix = tl.where(real, base, 0)
        if tl.program_id(1) == 0:
            tl.store(row_seq_lens_ptr + row, seq_len)
            tl.store(row_req_pool_ptr + row, req.to(tl.int32))
            tl.store(row_prefix_lens_ptr + row, prefix)
    else:
        seq_len = tl.load(row_seq_lens_ptr + row).to(tl.int32)
        req = tl.load(row_req_pool_ptr + row).to(tl.int64)
    token_row = req * req_to_token_row_stride
    if tl.program_id(1) == 0:
        current = tl.maximum(seq_len - 1, 0)
        last_loc = tl.load(req_to_token_ptr + token_row + current).to(tl.int32)

        compressed = seq_len // RATIO
        tl.store(compressed_lens_ptr + row, compressed)

        boundary = (seq_len > 0) & (seq_len % RATIO == 0)
        write_loc = tl.where(boundary, last_loc // RATIO, 0)
        tl.store(write_locs_ptr + row, write_loc)

        tl.store(logical_positions_ptr + row, current)
        tl.store(state_slots_ptr + row, req * RING + (current % RING).to(tl.int64))
        ring_base = row.to(tl.int64) * RATIO
        for k in tl.static_range(RATIO):
            member = tl.maximum(current - (RATIO - 1 - k), 0)
            slot = req * RING + (member % RING).to(tl.int64)
            tl.store(ring_locs_ptr + ring_base + k, slot.to(tl.int32))

    table_row = page_table_ptr + row.to(tl.int64) * max_pages
    offs = tl.arange(0, PAGE_BLOCK)
    row_width_pages = req_to_token_row_stride // FULL_PAGE
    idx = tl.program_id(1) * PAGE_BLOCK + offs
    valid = idx < tl.minimum(max_pages, row_width_pages)
    loc = tl.load(req_to_token_ptr + token_row + idx * FULL_PAGE, mask=valid, other=0)
    tl.store(table_row + idx, tl.maximum(loc // FULL_PAGE, 0), mask=valid)


def _sync_imported_ring_helpers() -> None:
    from sglang.srt.layers.attention.qsa import metadata as qsa_meta

    for mod_name in (
        "sglang.srt.layers.attention.qwen_sparse_attn_backend",
        "sglang.srt.layers.attention.qsa.qsa_indexer",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            if hasattr(mod, "build_pending_ring_slots"):
                mod.build_pending_ring_slots = qsa_meta.build_pending_ring_slots
            if hasattr(mod, "build_group_ring_slots"):
                mod.build_group_ring_slots = qsa_meta.build_group_ring_slots


def after_qsa_pool_init(result, pool, *args, **kwargs):
    ring_size = _active_dspine_ring_size(pool.qsa_compress_ratio)
    pool.qsa_ring_size = ring_size
    if ring_size <= pool.qsa_compress_ratio:
        return result

    _sync_imported_ring_helpers()
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
    from sglang.srt.mem_cache.memory_pool import GB

    ring_slots = pool.qsa_num_request_slots * ring_size
    device = pool.qsa_rope_position_buffer.device
    num_layers = len(pool.qsa_key_state_buffer_pool)
    allocation_pool = pool.full_kv_pool
    with (
        allocation_pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
        (
            torch.cuda.use_mem_pool(allocation_pool.custom_mem_pool)
            if allocation_pool.enable_custom_mem_pool
            else nullcontext()
        ),
    ):
        pool.qsa_key_state_buffer_pool = [
            torch.zeros(
                (
                    ring_slots,
                    pool.qsa_index_kv_heads,
                    pool.qsa_index_head_dim,
                ),
                dtype=pool.index_state_dtype,
                device=device,
            )
            for _ in range(num_layers)
        ]
        pool.qsa_rope_position_buffer = torch.zeros(
            (ring_slots, 3), dtype=torch.int64, device=device
        )
    k_size, v_size = pool.get_kv_size_bytes()
    pool.mem_usage = (k_size + v_size) / GB
    return result


def around_get_qsa_pending_state_buf_infos(original, pool, *args, **kwargs):
    ring_size = getattr(pool, "qsa_ring_size", pool.qsa_compress_ratio)
    if ring_size != pool.qsa_compress_ratio:
        if not pool.full_attention_layer_id_mapping:
            return [], [], []
        tensors = [*pool.qsa_key_state_buffer_pool, pool.qsa_rope_position_buffer]
        return pool._get_paged_state_buf_infos(tensors, ring_size)
    return original(pool, *args, **kwargs)


def around_require_chain_speculation(
    original, backend, forward_mode, spec_info, *args, **kwargs
):
    ring_size = getattr(
        getattr(backend, "token_to_kv_pool", None), "qsa_ring_size", None
    )
    if ring_size is None or ring_size <= backend.compress_ratio:
        return original(backend, forward_mode, spec_info, *args, **kwargs)
    if forward_mode is None or not forward_mode.is_target_verify():
        return None
    if int(getattr(spec_info, "topk", 1) or 1) != 1:
        raise NotImplementedError(
            "Qwen QSA target verification supports only speculative_eagle_topk=1"
        )
    rows = int(getattr(spec_info, "draft_token_num", 0) or 0)
    if backend.compress_ratio + rows - 1 > ring_size:
        raise NotImplementedError(
            f"Qwen QSA TARGET_VERIFY of {rows} rows needs ring >= "
            f"{backend.compress_ratio + rows - 1}, got {ring_size}"
        )
    return None


def around_build_pending_ring_slots(
    original,
    *,
    token_to_batch_idx: torch.Tensor,
    req_pool_indices: torch.Tensor,
    sequence_lengths: torch.Tensor,
    logical_positions: torch.Tensor,
    compress_ratio: int,
    is_extend: bool,
    **kwargs,
):
    ring_size = kwargs.get("ring_size") or _active_dspine_ring_size(compress_ratio)
    if ring_size <= compress_ratio:
        return original(
            token_to_batch_idx=token_to_batch_idx,
            req_pool_indices=req_pool_indices,
            sequence_lengths=sequence_lengths,
            logical_positions=logical_positions,
            compress_ratio=compress_ratio,
            is_extend=is_extend,
            **kwargs,
        )
    rows = token_to_batch_idx.long()[: logical_positions.numel()]
    requests = req_pool_indices.long()[rows]
    positions = logical_positions.long()
    slots = requests * ring_size + positions % ring_size
    if is_extend:
        lengths = sequence_lengths.long()[rows]
        pending = positions >= (lengths // compress_ratio) * compress_ratio
        slots = torch.where(pending, slots, positions % ring_size)
    return slots


def around_build_group_ring_slots(
    original,
    *,
    req_pool_indices: torch.Tensor,
    group_end_positions: torch.Tensor,
    sequence_ids: torch.Tensor,
    compress_ratio: int,
    **kwargs,
):
    ring_size = kwargs.get("ring_size") or _active_dspine_ring_size(compress_ratio)
    if ring_size <= compress_ratio:
        return original(
            req_pool_indices=req_pool_indices,
            group_end_positions=group_end_positions,
            sequence_ids=sequence_ids,
            compress_ratio=compress_ratio,
            **kwargs,
        )
    requests = req_pool_indices.long()[sequence_ids]
    offsets = torch.arange(
        compress_ratio - 1,
        -1,
        -1,
        device=group_end_positions.device,
        dtype=torch.long,
    )
    positions = (group_end_positions[:, None] - offsets[None, :]).clamp_min(0)
    return requests[:, None] * ring_size + positions % ring_size


def around_launch_graph_metadata(
    original,
    *,
    mode,
    bs,
    num_rows,
    seq_lens,
    req_pool_indices,
    extend_lens,
    extend_len,
    num_padding,
    metadata,
    req_to_token,
    pool,
    seq_offset=0,
    **kwargs,
):
    ring_size = getattr(pool, "qsa_ring_size", pool.qsa_compress_ratio)
    if ring_size <= pool.qsa_compress_ratio:
        return original(
            mode=mode,
            bs=bs,
            num_rows=num_rows,
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            extend_lens=extend_lens,
            extend_len=extend_len,
            num_padding=num_padding,
            metadata=metadata,
            req_to_token=req_to_token,
            pool=pool,
            seq_offset=seq_offset,
            **kwargs,
        )
    from sglang.srt.layers.attention.qsa.graph_metadata import _qsa_graph_layout_kernel

    indexer = metadata.indexer_metadata
    max_pages = indexer.graph_compressed_page_table.shape[1]
    row_seq_lens = metadata.sequence_lengths
    row_req_pool = metadata.row_req_pool_indices
    row_prefix_lens = indexer.graph_prefix_lengths
    if mode == 2:
        _qsa_graph_layout_kernel[(bs + 1,)](
            seq_lens,
            req_pool_indices,
            extend_lens if extend_lens is not None else row_seq_lens,
            row_seq_lens,
            row_prefix_lens,
            row_req_pool,
            bs,
            num_rows,
            num_padding,
            num_warps=1,
        )
    _qsa_graph_row_metadata_ring_kernel[(num_rows, triton.cdiv(max_pages, 128))](
        row_seq_lens,
        row_req_pool,
        indexer.graph_compressed_lengths,
        indexer.graph_write_locs,
        indexer.graph_compressed_page_table,
        indexer.decode_logical_positions,
        indexer.pending_ring_slots,
        indexer.graph_ring_group_locs,
        req_to_token,
        req_to_token.stride(0),
        max_pages,
        RATIO=indexer.compress_ratio,
        RING=ring_size,
        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,
        PAGE_BLOCK=128,
        seq_lens_ptr=seq_lens,
        req_pool_ptr=req_pool_indices,
        row_prefix_lens_ptr=row_prefix_lens,
        bs=bs,
        num_padding=num_padding,
        extend_len=extend_len,
        seq_offset=seq_offset,
        MODE=mode,
        num_warps=1,
    )
    return None


def register_qwen4_qsa_ring_hooks() -> None:
    global _registered
    if _registered:
        return
    _registered = True
    try:
        from sglang.srt.mem_cache import qsa_kv_pool
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    except ImportError:
        return
    if hasattr(qsa_kv_pool, "qsa_pending_ring_size"):
        return

    HookRegistry.register(
        "sglang.srt.mem_cache.qsa_kv_pool.QSATokenToKVPool.__init__",
        after_qsa_pool_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.qsa_kv_pool.QSATokenToKVPool.get_qsa_pending_state_buf_infos",
        around_get_qsa_pending_state_buf_infos,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._require_chain_speculation",
        around_require_chain_speculation,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.qsa.metadata.build_pending_ring_slots",
        around_build_pending_ring_slots,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.qsa.metadata.build_group_ring_slots",
        around_build_group_ring_slots,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.qsa.graph_metadata.launch_graph_metadata",
        around_launch_graph_metadata,
        HookType.AROUND,
    )
