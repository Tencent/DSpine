"""A tiny random DSpine2 drafter with every tensor of the real checkpoint, and fake targets."""

import mlx.core as mx

from dspine_mlx.qwen4.drafter import (
    DraftInputs,
    DraftOutput,
    DSpine2Config,
    DSpine2Drafter,
)

H, V = 256, 512
CFG = DSpine2Config(
    hidden_size=H,
    vocab_size=V,
    dense_intermediate_size=384,
    qsa_head_dim=64,
    qsa_rotary_dim=16,
    qsa_num_heads=4,
    qsa_num_kv_heads=2,
    gdn_k_heads=2,
    gdn_v_heads=4,
    gdn_head_dim=128,
    qsp_core_k=64,
    qsp_num_clusters=8,
    qsp_cluster_cap=16,
    qsp_spine_dim=64,
    tail_num_heads=4,
    k_sel=64,
    w_loc=16,
    pass1_topk_cand=32,
    mask_token_id=1,
)


def checkpoint(seed=0):
    """Random weights under the real checkpoint's tensor names."""
    mx.random.seed(seed)
    c, R, S = CFG, 32, CFG.qsp_spine_dim
    nh, kv, hd = c.qsa_num_heads, c.qsa_num_kv_heads, c.qsa_head_dim
    dk, dv = c.gdn_k_heads * c.gdn_head_dim, c.gdn_v_heads * c.gdn_head_dim
    sh = {
        "aux_fusion.down.weight": (R, 5 * H),
        "aux_fusion.up.weight": (H, R),
        "mtp_slot0.enorm.weight": (H,),
        "mtp_slot0.hnorm.weight": (H,),
        "mtp_slot0.gate": (H,),
        "mtp_slot0.eh_proj.weight": (H, 2 * H),
        "slot_init.enorm.weight": (H,),
        "slot_init.hnorm.weight": (H,),
        "slot_init.down.weight": (6 * R, 2 * H),
        "slot_init.up": (6, R, H),
        "slot_init.slot_embed": (6, H),
        "context_proj.weight": (H, 6 * H),
        "context_norm.weight": (H,),
        "layer_fusion_weights": (5, 6),
        "norm.weight": (H,),
        "bridge.raw_inv_temp": (4,),
        "bridge.write_scales": (4,),
        "bridge.steer_scales": (4,),
        "bridge.read_res_scales": (4,),
        "bridge.gate_biases": (4, S),
        "bridge.rec_gate_biases": (3, S),
        "bridge.innov_norm.weight": (H,),
        "bridge.spine_norm.weight": (S,),
        "bridge.innov_down.weight": (R, H + S),
        "bridge.innov_up.weight": (H, R),
        "tail_corrector.h_norm.weight": (H,),
        "tail_corrector.embed_norm.weight": (H,),
        "tail_corrector.lm_norm.weight": (H,),
        "tail_corrector.pfx_norm.weight": (H,),
        "tail_corrector.gate_proj.weight": (H, 3 * H),
        "tail_corrector.up_proj.weight": (H, 3 * H),
        "tail_corrector.down_proj.weight": (H, H),
        "tail_corrector.pfx_o.weight": (H, H),
        **{f"tail_corrector.pfx_{x}.weight": (H, H) for x in "qkv"},
        **{f"aux_fusion.norms.{i}.weight": (H,) for i in range(5)},
        **{
            f"bridge.{x}.weight": (S, H)
            for x in ("pfx_q", "gate_q", "pfx_k", "pfx_v", "adj_v", "gate_e")
        },
    }
    for i in range(4):
        sh.update(
            {
                f"bridge.read_norms.{i}.weight": (H,),
                f"bridge.read_gate.{i}.weight": (R, H),
                f"bridge.read_down.{i}.weight": (R, H),
                f"bridge.read_up.{i}.weight": (H, R),
                f"bridge.cluster_routers.{i}.weight": (c.qsp_num_clusters, H),
                f"bridge.emb_norms.{i}.weight": (H,),
                f"bridge.state_norms.{i}.weight": (H,),
                f"bridge.ctx_mods.{i}.weight": (S, H),
                f"bridge.steer_e_projs.{i}.weight": (S, H),
                f"bridge.write_projs.{i}.weight": (H, S),
                f"bridge.steer_out_projs.{i}.weight": (H, 2 * S),
            }
        )
    for i in range(5):
        p, q = f"layers.{i}", f"layers.{i}.qsa_reader"
        sh.update(
            {
                f"{p}.ctx_inject_gate": (H,),
                f"{p}.ctx_inject_proj.weight": (H, H),
                f"{p}.input_layernorm.weight": (H,),
                f"{p}.post_attention_layernorm.weight": (H,),
                f"{p}.mlp.down_proj.weight": (H, 384),
                f"{p}.mlp.gate_proj.weight": (384, H),
                f"{p}.mlp.up_proj.weight": (384, H),
                f"{q}.q_proj.weight": (2 * nh * hd, H),
                f"{q}.k_proj.weight": (kv * hd, H),
                f"{q}.v_proj.weight": (kv * hd, H),
                f"{q}.o_proj.weight": (H, nh * hd),
                f"{q}.q_norm.weight": (hd,),
                f"{q}.k_norm.weight": (hd,),
                f"{q}.q_scale": (nh, hd),
                f"{q}.sink_logits": (nh,),
                f"{q}.o_adapt_down.weight": (R, H),
                f"{q}.o_adapt_up.weight": (H, R),
            }
        )
        for m in ("attn_conv", "mlp_conv"):
            sh.update(
                {
                    f"{p}.{m}.base_kernel": (2, 2, H),
                    f"{p}.{m}.kernel_projection.weight": (512, H),
                }
            )
        if c.gdn_modes[i] != "none":
            g, k = f"{p}.gdn_reader", f"{p}.clsm_gate"
            sh.update(
                {
                    f"{g}.q_proj.weight": (dk, H),
                    f"{g}.in_proj_z.weight": (dv, H),
                    f"{g}.conv_q_weight": (dk, 4),
                    f"{g}.norm.weight": (c.gdn_head_dim,),
                    f"{g}.out_proj.weight": (H, dv),
                    f"{k}.base_scale": (H,),
                    f"{k}.h_down.weight": (R, H),
                    f"{k}.s_down.weight": (R, 2 * nh),
                    f"{k}.s_down.bias": (R,),
                    f"{k}.gate_up.weight": (H, R),
                }
            )
        if c.gdn_modes[i] == "inblock_wy":
            n = c.gdn_v_heads
            sh.update(
                {
                    f"{g}.kv_proj.weight": (dk + dv, H),
                    f"{g}.in_proj_a.weight": (n, H),
                    f"{g}.in_proj_b.weight": (n, H),
                    f"{g}.conv_kv_weight": (dk + dv, 4),
                    f"{g}.dt_bias": (n,),
                    f"{g}.A_log": (n,),
                }
            )
    w = {
        k: (
            mx.random.normal(s) * (0.5 if "norm" in k else 1.0) * s[-1] ** -0.5
            + (1.0 if "norm" in k else 0.0)
        ).astype(mx.bfloat16)
        for k, s in sh.items()
    }
    w["bridge.core_ids"] = mx.random.permutation(V)[: c.qsp_core_k].astype(mx.int64)
    w["bridge.cluster_token_ids"] = mx.random.randint(
        0, V, (c.qsp_num_clusters, c.qsp_cluster_cap)
    ).astype(mx.int32)
    w["bridge.cluster_is_novel"] = (
        mx.random.uniform(shape=(c.qsp_num_clusters, c.qsp_cluster_cap)) > 0.3
    )
    mx.eval(w)
    return w


def tables():
    k = mx.random.key(7)
    return (
        mx.random.normal((V, H), key=k) * 0.1,
        mx.random.normal((V, H), key=mx.random.key(8)) * 0.1,
    )


def make_drafter(seed=0):
    return DSpine2Drafter(CFG, checkpoint(seed), *tables())


def draft_inputs(seed=0, n=20):
    ks = iter(mx.random.split(mx.random.key(100 + seed), 64))

    def r(*s):
        return mx.random.normal(s, key=next(ks)).astype(mx.bfloat16)

    c = CFG
    g = c.required_gdn_layers
    return DraftInputs(
        anc_tok=3 + seed,
        anc_pos=n,
        valid=True,
        h_prev=r(H),
        aux_prev=r(5, H),
        qsa_kv=[
            (
                r(c.qsa_num_kv_heads, n, c.qsa_head_dim),
                r(c.qsa_num_kv_heads, n, c.qsa_head_dim),
            )
            for _ in range(5)
        ],
        gdn_state={
            i: r(c.gdn_v_heads, c.gdn_head_dim, c.gdn_head_dim) * 0.05 for i in g
        },
        gdn_bnd_x={i: r(3, H) for i in g},
    )


class FakeTarget:
    """Next-token logits are a fixed function of the last token and the length."""

    V = 32

    def __init__(self):
        self.table = mx.random.normal((self.V * 5, self.V), key=mx.random.key(5)) * 2

    def make_cache(self):
        self.n = 0
        return [None]

    def _rows(self, toks):
        ix = [int(t) + self.V * ((self.n + i) % 5) for i, t in enumerate(toks)]
        return self.table[mx.array(ix)]

    def prefill(self, prompt, cache):
        self.n = len(prompt) - 1
        out = self._rows(prompt[-1:])[0]
        self.n += 1
        return out

    def verify(self, block, cache):
        toks = block.tolist() if isinstance(block, mx.array) else list(block)
        return self._rows(toks), len(toks)

    def commit(self, txn, accepted):
        assert 0 <= accepted < txn
        self.n += accepted + 1

    def step(self, tok, cache):
        out = self._rows([int(tok.item()) if isinstance(tok, mx.array) else tok])[0]
        self.n += 1
        return out

    def draft_inputs(self, cache, anchor, bucket=0):
        return self.n, anchor


class FakeDrafter:
    """Follows the target, with a wrong token whenever ``wrong(position)`` says so."""

    cfg = CFG

    def __init__(self, target, wrong=lambda n: n % 4 == 0):
        self.t, self.wrong = target, wrong

    def draft_lazy(self, inp, *, temperature=0.0, key=None, **_):
        n, tok = inp
        toks, probs, conf = [], [], []
        keys = mx.random.split(key, 7) if temperature else [None] * 7
        for i in range(7):
            lg = self.t.table[tok + self.t.V * ((n + i) % 5)]
            if temperature:
                p = mx.softmax(lg * 0.5)  # not the target's distribution
                tok = int(mx.random.categorical(mx.log(p), key=keys[i]).item())
                probs.append(p)
            else:
                tok = int(mx.argmax(lg).item())
                if self.wrong(n + i):
                    tok = (tok + 1) % self.t.V
            toks.append(tok)
            conf.append(0.9)
        ids = mx.broadcast_to(mx.arange(self.t.V)[None], (7, self.t.V))
        return DraftOutput(
            mx.array(toks),
            ids,
            mx.stack(probs) if temperature else None,
            mx.array(conf),
        )

    def draft(self, inp, **kw):
        kw.pop("top_k", None), kw.pop("top_p", None), kw.pop("min_p", None)
        d = self.draft_lazy(inp, **kw)
        d.tokens = d.tokens.tolist()
        return d
