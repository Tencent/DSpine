"""Choice of the target's K/V rows on long prompts."""

import importlib.util
import math
from types import SimpleNamespace

import mlx.core as mx
import pytest

if importlib.util.find_spec("omlx"):
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()
target = pytest.importorskip("dspine_mlx.qwen4.target")


class Indexer:
    n_heads, kv_heads, head_dim = 2, 1, 8

    def index_qk_proj(self, x):
        return x

    def q_layernorm(self, x):
        return x

    k_layernorm = q_layernorm

    def _apply_rope(self, x, pos):
        return x


def slow(scores, a, k_sel, w_loc, cr, topk):
    """The reference rule: best blocks first, skip the local tail, cap, then the tail."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:topk]
    pos = [b * cr + j for b in order for j in range(cr)]
    return [p for p in pos if p < a - w_loc][: k_sel - w_loc] + list(
        range(a - w_loc, a)
    )


@pytest.mark.parametrize(
    "a,topk", [(50, 8), (64, 8), (200, 16), (203, 16), (1000, 16), (1000, 5), (70, 16)]
)
def test_selected_rows_follow_the_reference_rule(a, topk):
    cfg = SimpleNamespace(k_sel=64, w_loc=16)
    ind, cr = Indexer(), 4
    t = target.Qwen4Target.__new__(target.Qwen4Target)
    t.cfg, t._blk, t.compress_ratio, t.block_topk = cfg, {}, cr, topk
    t.layers = {0: SimpleNamespace(self_attn=SimpleNamespace(indexer=ind))}
    keys = mx.random.normal((1, a, 8), key=mx.random.key(a))
    q = mx.random.normal((24,), key=mx.random.key(a + 1))
    got = t._select_positions(0, SimpleNamespace(index_keys=keys), a, q).tolist()
    if a <= cfg.k_sel:
        assert got == list(range(a))
        return
    nb = a // cr
    bk = keys[0, : nb * cr].reshape(nb, cr, 8).mean(axis=1)
    sc = mx.maximum(q[:16].reshape(2, 8) @ bk.T, 0).sum(axis=0) / math.sqrt(8)
    assert got == slow(sc.tolist(), a, 64, 16, cr, min(topk, nb))
