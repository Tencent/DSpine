"""BF16 integer max with the same interleaved tiles and tie order as the draft.

The second-stage torch.topk still consumes the original logical layout.
Only the order in which the draft FP8 head stores its rows has changed.
"""

import torch
import triton
import triton.language as tl

from sglang_dspine.qwen4.tail_and_commit import triton_fast_vocab_topk as _stock


@triton.jit
def _tile8(
    x,
    sv,
    si,
    V: tl.constexpr,
    TILES: tl.constexpr,
    PACKED: tl.constexpr,
    FIRST: tl.constexpr = 0,
):
    # The packed layout keeps all 1024 logits of one original tile contiguous.
    local = tl.program_id(0)
    tile = local + FIRST
    row = tl.program_id(1).to(tl.int64)
    width = tl.num_programs(0)
    off = tl.arange(0, 1024)
    idx = ((off >> 2) * TILES + tile) * 4 + (off & 3)
    valid = idx < V
    if PACKED:
        src = (row * width + local) * 1024 + off
    else:
        src = row * V + idx
    b = tl.load(x + src, mask=valid, other=-1.0e30)
    u = b.to(tl.uint16, bitcast=True).to(tl.int32)
    mag = u & 32767
    neg = u >= 32768
    # A larger numeric score wins. The low ten bits implement tl.argmax's
    # leftmost tie convention within the original interleaved tile.
    rank = 32768 + tl.where(neg, -mag, mag)
    keys = tl.where(valid, (rank << 10) | (1023 - off), 0)
    # Use the original floating reductions in exceptional tiles. In particular,
    # a winner replaced by -1e30 can be selected again in a fully masked tile.
    # BF16(-1e30) has magnitude bits 0x714a. Keep the original signed-zero
    # handling, and do not let padding by itself send every tail tile here.
    exceptional = valid & ((mag > 32640) | (neg & ((mag == 0) | (mag >= 0x714A))))
    keys = tl.where(exceptional, 67108864, keys)
    best = tl.max(keys, axis=0)
    base = (row * width + local) * 8
    if best >= 67108864:
        scores = b.to(tl.float32)
        for j in tl.static_range(8):
            loc = tl.argmax(scores, axis=0)
            value = tl.max(scores, axis=0)
            tid = ((loc >> 2) * TILES + tile) * 4 + (loc & 3)
            tl.store(sv + base + j, value)
            tl.store(si + base + j, tl.minimum(tid, V - 1))
            scores = tl.where(off == loc, -1.0e30, scores)
    else:
        for j in tl.static_range(8):
            loc = 1023 - (best & 1023)
            signed = (best >> 10) - 32768
            raw = tl.where(signed < 0, 32768 - signed, signed)
            value = raw.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            tid = ((loc >> 2) * TILES + tile) * 4 + (loc & 3)
            tl.store(sv + base + j, value)
            tl.store(si + base + j, tl.minimum(tid, V - 1))
            if j < 7:
                keys = tl.where(keys == best, 0, keys)
                best = tl.max(keys, axis=0)


def _stage1(x, vals, ids, warps, packed=False):
    _tile8[(243, x.shape[0])](
        x, vals, ids, V=248320, TILES=243, PACKED=packed, num_warps=warps
    )


def _run(
    logits_bf16,
    k_cand,
    stage1_vals_buf,
    stage1_ids_buf,
    num_proposals,
    warps,
    packed=False,
):
    x = logits_bf16
    n, vocab = x.shape
    count = n * 1944
    # Rows are independent. Split exceptionally large batches before
    # computing physical offsets in 32-bit Triton arithmetic.
    if num_proposals == 7 and n % 7 == 0 and n > 7 * 1024:
        return torch.cat(
            [
                _run(
                    part,
                    k_cand,
                    stage1_vals_buf,
                    stage1_ids_buf,
                    num_proposals,
                    warps,
                    packed=packed,
                )
                for part in x.split(7 * 1024, dim=0)
            ],
            dim=1,
        )
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and vocab == (248832 if packed else 248320)
        and k_cand == 1024
        and num_proposals == 7
        and 0 < n <= 65535
        and n % 7 == 0
        and stage1_vals_buf.dtype == torch.float32
        and stage1_ids_buf.dtype == torch.int32
        and all(
            b.is_contiguous() and b.numel() >= count and b.device == x.device
            for b in (stage1_vals_buf, stage1_ids_buf)
        )
    ):
        if packed:
            x = (
                x.view(n, 243, 256, 4)
                .transpose(1, 2)
                .reshape(n, 248832)[:, :248320]
                .contiguous()
            )
        return _stock(
            x, k_cand, stage1_vals_buf, stage1_ids_buf, num_proposals=num_proposals
        )
    vals = stage1_vals_buf.view(-1)[:count].view(n, 1944)
    ids = stage1_ids_buf.view(-1)[:count].view(n, 1944)
    _stage1(x, vals, ids, warps, packed)
    rel_idx = vals.topk(k_cand, dim=-1).indices
    selected = ids.gather(1, rel_idx)
    return selected.view(n // 7, 7, k_cand).transpose(0, 1).contiguous()


def shard_range(rank, world):
    # Keep every GEMM the same size without changing the global tile count.
    # Only the last shard can overlap the preceding shard.
    count = triton.cdiv(243, world)
    return min(rank * count, 243 - count), count


def local_tiles(logits, first):
    rows, cols = logits.shape
    count = cols // 1024
    # Token IDs below 248320 are exactly representable as FP32. A single
    # gather carries both arrays, in their original per-tile order.
    part = torch.empty((2, rows, count * 8), device=logits.device, dtype=torch.float32)
    _tile8[(count, rows)](
        logits,
        part[0],
        part[1],
        V=248320,
        TILES=243,
        PACKED=True,
        FIRST=first,
        num_warps=1,
    )
    return part


def merge_tiles(parts, k):
    # Remove the overlap at the *start* of the last shard. Reconstruct the
    # exact 1944-entry row before topk, including the original tie order.
    world, _, rows, width = parts.shape
    prefix = parts[:-1].permute(1, 2, 0, 3).reshape(2, rows, -1)
    tail_width = 1944 - (world - 1) * width
    vals, ids = torch.cat((prefix, parts[-1, :, :, -tail_width:]), dim=-1)
    selected = ids.gather(1, vals.topk(k, dim=-1).indices).int()
    return selected.view(rows // 7, 7, k).transpose(0, 1).contiguous()


def sharded_topk(logits, k, group):
    if logits.size(0) > 7 * 1024:
        return torch.cat(
            [sharded_topk(x, k, group) for x in logits.split(7 * 1024)], dim=1
        )
    first, _ = shard_range(group.rank_in_group, group.world_size)
    part = local_tiles(logits, first)
    gathered = part.new_empty((2 * group.world_size, *part.shape[1:]))
    group.all_gather_into_tensor(gathered, part)
    return merge_tiles(gathered.view(group.world_size, *part.shape), k)
