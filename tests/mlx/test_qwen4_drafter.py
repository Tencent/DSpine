import mlx.core as mx
from tiny_qwen4 import CFG, V, checkpoint, draft_inputs, make_drafter, tables

from dspine_mlx.qwen4.drafter import DSpine2Config, DSpine2Drafter


def test_draft_shape_and_determinism():
    d = make_drafter()
    a, b = d.draft(draft_inputs()), d.draft(draft_inputs())
    assert (
        a.tokens == b.tokens
        and len(a.tokens) == 7
        and all(0 <= t < V for t in a.tokens)
    )
    assert d.draft(draft_inputs(1)).tokens != a.tokens


def test_every_checkpoint_tensor_is_used():
    assert make_drafter().unused == []


def test_quantized_drafter_runs():
    d = make_drafter()
    assert d.quantize(4, min_mb=0.1) > 0
    assert len(d.draft(draft_inputs()).tokens) == 7


def test_config_reads_tencents_layout():
    c = DSpine2Config.from_dict(
        {
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "dspine2_config": {"block_size": 8, "k_sel": 1024},
        }
    )
    assert (c.num_proposals, c.block_size, c.k_sel, c.required_gdn_layers) == (
        7,
        8,
        1024,
        (34, 38),
    )
    assert c.aux_capture_layers == (20, 24, 28, 32, 36)


def test_padding_ids_in_cluster_table_are_safe():
    """The released checkpoint pads short clusters with -1 (cluster_is_novel is False there)."""
    w = checkpoint()
    ids = w["bridge.cluster_token_ids"]
    pad = mx.random.uniform(shape=ids.shape, key=mx.random.key(3)) < 0.25
    w["bridge.cluster_token_ids"] = mx.where(pad, -1, ids)
    w["bridge.cluster_is_novel"] = w["bridge.cluster_is_novel"] & ~pad
    d = DSpine2Drafter(CFG, dict(w), *tables())
    assert d.cluster_token_ids.min().item() >= 0
    tokens = d.draft(draft_inputs()).tokens
    assert len(tokens) == 7 and all(0 <= t < V for t in tokens)
    w["bridge.cluster_token_ids"] = mx.maximum(w["bridge.cluster_token_ids"], 0)
    assert tokens == DSpine2Drafter(CFG, dict(w), *tables()).draft(draft_inputs()).tokens
