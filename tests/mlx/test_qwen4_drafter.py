import mlx.core as mx
import pytest
from tiny_qwen4 import CFG, H, V, draft_inputs, make_drafter

from dspine_mlx.qwen4.drafter import DSpine2Config, _lin, _rms, _swiglu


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


def test_other_layouts_are_refused():
    """Both releases of the checkpoint say version 2, so the design is read from the features."""
    for old in (
        {"qsp_num_clusters": 1024},
        {"tail_use_self_attn": True},
        {"use_per_layer_ctx_inject": False},
    ):
        with pytest.raises(ValueError, match="DSpine2"):
            DSpine2Config.from_dict({"dspine2_config": {"version": 2, **old}})


def test_bridge_reads_the_top_of_the_shortlist():
    """Each row predicts the next token from its best core tokens; the anchor row is given."""
    d = make_drafter()
    h, e = mx.random.normal((7, H)).astype(mx.bfloat16), d.embed.rows(mx.array([5]))[0]
    base = d._bridge_hop(d.hops[0], h, e)
    hv = d.hops[0]
    hq = _rms(h[:6], hv["read_norm"], 1e-6)
    gd = _lin(hq, hv["w_read_gd"])
    h_q = hq + _lin(_swiglu(gd, gd.shape[-1] // 2), hv["read_up"])
    top = mx.argsort(-(h_q @ d.lm_core.T).astype(mx.float32), axis=-1)[:, :16]
    unused = sorted(set(range(CFG.qsp_core_k)) - set(top.reshape(-1).tolist()))
    d.emb_core[mx.array(unused)] = 9.0
    assert mx.array_equal(d._bridge_hop(hv, h, e), base).item()
    d.emb_core[top[0, 0]] = 9.0
    out = d._bridge_hop(hv, h, e)
    assert mx.array_equal(out[0], base[0]).item()  # causal: row 0 only sees the anchor
    assert not mx.array_equal(out[1:], base[1:]).item()
