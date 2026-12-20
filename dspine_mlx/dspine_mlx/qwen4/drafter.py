"""DSpine2 drafter for Qwen4-35B-A3B on MLX.

A plain-MLX reading of Tencent's SGLang kernels for ``tencent/Qwen4-35B-A3B-DSpine2-b8``
(``sglang_dspine/models/qwen4_dspine2.py`` and ``sglang_dspine/qwen4/*.py`` at Tencent/DSpine
1cde622). One call drafts the 7 proposals of an 8-token block (anchor + 7):

  entry       target taps (final hidden + 5 mixer inputs) and the anchor embedding seed 7 rows
  5 layers    each: short conv -> attention over the target's own sparse-attention cache (plus the
              block itself and a learned sink) -> [gated reads of target DeltaNet states] -> conv MLP
  bridge      between layers: predicted next-token embeddings from a fixed 8,192-token shortlist plus
              two vocab clusters, an 8-head causal spine, and a steer for the next layer's queries
  tail        pass-1 top-K from the target LM head, then a 7-step causal walk that rescores the
              candidates one position at a time

Numerics follow the kernels' BF16 path (``use_fp8=False``): BF16 storage, FP32 reductions.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn

from . import kernels as _mk

BF16 = mx.bfloat16
F32 = mx.float32


# --------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------


@dataclass
class DSpine2Config:
    hidden_size: int = 2048
    vocab_size: int = 248320
    num_hidden_layers: int = 5
    dense_intermediate_size: int = 6144
    num_proposals: int = 7
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    target_layer_ids: Tuple[int, ...] = (19, 23, 27, 31, 35)
    qsa_target_layers: Tuple[int, ...] = (23, 27, 31, 35, 39)
    qsa_head_dim: int = 256
    qsa_rotary_dim: int = 64
    qsa_num_heads: int = 16
    qsa_num_kv_heads: int = 2
    gdn_layer_map: Tuple[Optional[int], ...] = (None, None, 34, 34, 38)
    gdn_modes: Tuple[str, ...] = (
        "none",
        "none",
        "readonly",
        "inblock_wy",
        "inblock_wy",
    )
    gdn_k_heads: int = 16
    gdn_v_heads: int = 32
    gdn_head_dim: int = 128
    enable_qsp_bridge: bool = True
    qsp_core_k: int = 8192
    qsp_num_clusters: int = 1024
    qsp_cluster_cap: int = 256
    qsp_top_clusters: int = 2
    qsp_spine_dim: int = 512
    qsp_num_heads: int = 8
    tail_num_heads: int = 16
    k_sel: int = 2048
    w_loc: int = 512
    pass1_topk_cand: int = 1024
    mask_token_id: int = 248077

    @property
    def block_size(self) -> int:
        return self.num_proposals + 1

    @property
    def required_gdn_layers(self) -> Tuple[int, ...]:
        return tuple(
            sorted(
                {
                    int(l)
                    for l, m in zip(self.gdn_layer_map, self.gdn_modes)
                    if l is not None and m in ("readonly", "inblock_wy")
                }
            )
        )

    @property
    def aux_capture_layers(self) -> Tuple[int, ...]:
        """Target layers whose mixer input is a tap (Tencent hooks layer ``id + 1``)."""
        return tuple(int(i) + 1 for i in self.target_layer_ids)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "DSpine2Config":
        d2 = raw.get("dspine2_config") or {}
        dfl = raw.get("dflash_config") or {}

        def g(key, default):
            if key in d2 and d2[key] is not None:
                return d2[key]
            v = raw.get(key)
            return default if v is None else v

        nprop = int(g("num_proposals", 7))
        bs = int(g("block_size", nprop + 1))
        if bs != nprop + 1:
            nprop = bs - 1
        return cls(
            hidden_size=int(g("hidden_size", 2048)),
            vocab_size=int(g("vocab_size", 248320)),
            num_hidden_layers=int(g("num_hidden_layers", 5)),
            dense_intermediate_size=int(
                raw.get("intermediate_size", d2.get("dense_intermediate_size", 6144))
            ),
            num_proposals=nprop,
            rms_norm_eps=float(g("rms_norm_eps", 1e-6)),
            rope_theta=float(g("rope_theta", 1e7)),
            target_layer_ids=tuple(
                int(x)
                for x in g(
                    "target_layer_ids",
                    dfl.get("target_layer_ids", [19, 23, 27, 31, 35]),
                )
            ),
            qsa_target_layers=tuple(
                int(x) for x in g("qsa_target_layers", [23, 27, 31, 35, 39])
            ),
            qsa_head_dim=int(g("qsa_head_dim", 256)),
            qsa_rotary_dim=int(g("qsa_rotary_dim", 64)),
            qsa_num_heads=int(g("qsa_num_heads", 16)),
            qsa_num_kv_heads=int(g("qsa_num_kv_heads", 2)),
            gdn_layer_map=tuple(
                None if x is None else int(x)
                for x in g("gdn_layer_map", [None, None, 34, 34, 38])
            ),
            gdn_modes=tuple(
                str(x)
                for x in g(
                    "gdn_modes",
                    ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
                )
            ),
            enable_qsp_bridge=bool(g("enable_qsp_bridge", True)),
            qsp_core_k=int(g("qsp_core_k", 8192)),
            qsp_num_clusters=int(g("qsp_num_clusters", 1024)),
            qsp_cluster_cap=int(g("qsp_cluster_cap", 256)),
            qsp_top_clusters=int(g("qsp_top_clusters", 2)),
            qsp_spine_dim=int(g("qsp_spine_dim", 512)),
            qsp_num_heads=int(g("qsp_num_heads", 8)),
            tail_num_heads=int(g("tail_num_heads", 16)),
            k_sel=int(g("k_sel", 2048)),
            w_loc=int(g("w_loc", 512)),
            pass1_topk_cand=int(g("pass1_topk_cand", 1024)),
            mask_token_id=int(dfl.get("mask_token_id", 248077)),
        )


# --------------------------------------------------------------------------------------------
# Target vocab tables (embedding + LM head), plain or quantized
# --------------------------------------------------------------------------------------------


class RowTable:
    """Row access to a [V, H] table that may be a plain array, nn.Linear/Embedding or quantized."""

    def __init__(self, module_or_array):
        self.q = None
        if isinstance(module_or_array, mx.array):
            self.w = module_or_array.astype(BF16)
            return
        m = module_or_array
        if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            self.q = dict(
                weight=m.weight,
                scales=m.scales,
                biases=getattr(m, "biases", None),
                group_size=m.group_size,
                bits=m.bits,
                mode=getattr(m, "mode", "affine"),
            )
            self.w = None
            self.module = m
        else:
            self.w = m.weight.astype(BF16)
        self.module = m

    @property
    def num_rows(self) -> int:
        return (self.w if self.w is not None else self.q["weight"]).shape[0]

    def rows(self, ids: mx.array) -> mx.array:
        """ids [...]-> [..., H] bf16."""
        if self.w is not None:
            return self.w[ids]
        q = self.q
        flat = ids.reshape(-1)
        kw = dict(group_size=q["group_size"], bits=q["bits"])
        if q["mode"] != "affine":
            kw["mode"] = q["mode"]
        out = mx.dequantize(
            q["weight"][flat],
            q["scales"][flat],
            None if q["biases"] is None else q["biases"][flat],
            **kw,
        )
        return out.astype(BF16).reshape(*ids.shape, -1)

    def dot(self, ids: mx.array, x: mx.array) -> mx.array:
        """ids [S, K], x [S, H] -> [S, K] fp32 dot products with the selected rows."""
        if _mk.supported(self.q, x.shape[-1]):
            return _mk.gather_dot(self.q, ids, x)
        return (self.rows(ids).astype(F32) @ x.astype(F32)[..., None])[..., 0]

    def mix(self, ids: mx.array, p: mx.array, hidden: int) -> mx.array:
        """ids, p [S, K] -> [S, H] fp32 weighted sum of the selected rows."""
        if _mk.supported(self.q, hidden):
            return _mk.gather_mix(self.q, ids, p, hidden)
        return mx.einsum("sk,skh->sh", p.astype(F32), self.rows(ids).astype(F32))

    def matmul_t(self, x: mx.array) -> mx.array:
        """x [..., H] -> x @ W^T [..., V] (bf16)."""
        if self.w is not None:
            return x @ self.w.T
        q = self.q
        kw = dict(transpose=True, group_size=q["group_size"], bits=q["bits"])
        if q["mode"] != "affine":
            kw["mode"] = q["mode"]
        return mx.quantized_matmul(x, q["weight"], q["scales"], q["biases"], **kw)


# --------------------------------------------------------------------------------------------
# Small helpers (kernel-faithful roundings)
# --------------------------------------------------------------------------------------------


def _rms(x: mx.array, w: Optional[mx.array], eps: float) -> mx.array:
    xf = x.astype(F32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv
    if w is not None:
        y = y * w.astype(F32)
    return y.astype(BF16)


class QWeight:
    """A quantized projection [N, M] used by ``_lin`` in place of the bf16 matrix."""

    def __init__(self, w: mx.array, bits: int, group_size: int = 64):
        self.bits, self.group_size, self.shape = bits, group_size, w.shape
        self.w, self.s, self.b = mx.quantize(
            w.astype(F32), group_size=group_size, bits=bits
        )
        self.s, self.b = self.s.astype(BF16), self.b.astype(BF16)
        mx.eval(self.w, self.s, self.b)


def _lin(x: mx.array, w) -> mx.array:
    if isinstance(w, QWeight):
        y = mx.quantized_matmul(
            x.astype(BF16).reshape(-1, w.shape[1]),
            w.w,
            w.s,
            w.b,
            transpose=True,
            group_size=w.group_size,
            bits=w.bits,
        )
        return y.reshape(*x.shape[:-1], w.shape[0])
    return (x.astype(BF16) @ w.T).astype(BF16)


def _silu_f32(x: mx.array) -> mx.array:
    xf = x.astype(F32)
    return xf * mx.sigmoid(xf)


def _swiglu(gu: mx.array, d_ff: int) -> mx.array:
    g = gu[..., :d_ff].astype(F32)
    u = gu[..., d_ff:].astype(F32)
    return ((g * mx.sigmoid(g)) * u).astype(BF16)


def _l2n(x: mx.array) -> mx.array:
    return x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-6)


def _alibi(nh: int, b: int) -> mx.array:
    slopes = mx.array(
        [-0.25 * (2.0 ** (i / max(1, nh - 1))) for i in range(nh)], dtype=F32
    )
    ar = mx.arange(b)
    dist = mx.maximum(ar[:, None] - ar[None, :], 0).astype(F32)
    return slopes[:, None, None] * dist[None]


def _causal_mask(b: int) -> mx.array:
    ar = mx.arange(b)
    return ar[None, :] <= ar[:, None]


# --------------------------------------------------------------------------------------------
# Draft inputs / outputs
# --------------------------------------------------------------------------------------------


@dataclass
class DraftInputs:
    anc_tok: int  # anchor token (bonus token of the last check)
    anc_pos: int  # its RoPE position (= committed length a)
    valid: bool  # a > 0
    h_prev: mx.array  # [H] target final hidden at a-1
    aux_prev: mx.array  # [5, H] target mixer inputs (layers id+1) at a-1
    qsa_kv: List[
        Tuple[mx.array, mx.array]
    ]  # per drafter layer: K, V [n_kv, n_sel, hd] (target cache rows)
    gdn_state: Dict[
        int, Optional[mx.array]
    ]  # target layer -> [Hv, Dv, Dk] recurrent state after a-1
    gdn_bnd_x: Dict[int, mx.array]  # target layer -> [3, H] mixer inputs at a-3..a-1
    gdn_bnd_valid: Sequence[bool] = (True, True, True)
    kv_len: Optional[mx.array] = (
        None  # valid rows of qsa_kv when it is padded to a bucket
    )


@dataclass
class DraftOutput:
    tokens: Any  # list of ints, or a lazy [7] array from draft_lazy
    cand_ids: mx.array  # [7, K]
    cand_probs: Optional[mx.array]  # [7, K] (sampled mode)
    conf: Optional[mx.array] = (
        None  # [7] top candidate probability at each position (independent of the token drawn there)
    )


# --------------------------------------------------------------------------------------------
# The drafter
# --------------------------------------------------------------------------------------------


class DSpine2Drafter:
    """Holds DSpine2 weights and runs one 7-proposal draft per call (one request)."""

    def __init__(
        self, cfg: DSpine2Config, weights: Dict[str, mx.array], embed, lm_head
    ):
        self._setup(cfg, embed, lm_head)
        self._pack(weights)

    def _setup(self, cfg: DSpine2Config, embed, lm_head) -> None:
        self.cfg = cfg
        self.embed = embed if isinstance(embed, RowTable) else RowTable(embed)
        self.lm_head = lm_head if isinstance(lm_head, RowTable) else RowTable(lm_head)
        self._compiled: Dict[Any, Any] = {}
        self.fast_shortlist = _mk.on_gpu()

    # ---------------- loading ----------------
    @classmethod
    def from_pretrained(
        cls, path: str | Path, embed, lm_head, *, strict: bool = True
    ) -> "DSpine2Drafter":
        p = Path(path)
        cfg = DSpine2Config.from_dict(json.loads((p / "config.json").read_text()))
        weights: Dict[str, mx.array] = {}
        for f in sorted(p.glob("*.safetensors")):
            for k, v in mx.load(str(f)).items():
                weights[k[len("model.") :] if k.startswith("model.") else k] = v
        d = cls(cfg, weights, embed, lm_head)
        if strict and d.unused:
            known_unused = {
                "bridge.centroids_unit",
                "bridge.centroids_raw",
                "bridge.cluster_valid_mask",
            }
            extra = sorted(set(d.unused) - known_unused)
            if extra:
                import warnings

                warnings.warn(
                    f"DSpine2: {len(extra)} checkpoint tensors not used: {extra[:12]}"
                )
        return d

    def _pack(self, sd: Dict[str, mx.array]) -> None:
        cfg = self.cfg
        used = set()

        def W(name, dtype=BF16):
            used.add(name)
            if name not in sd:
                raise KeyError(f"DSpine2 checkpoint is missing {name}")
            return sd[name].astype(dtype)

        self.aux_norm_w = [W(f"aux_fusion.norms.{i}.weight") for i in range(5)]
        self.aux_down = W("aux_fusion.down.weight")
        self.aux_up = W("aux_fusion.up.weight")
        self.mtp_ew = W("mtp_slot0.enorm.weight")
        self.mtp_hw = W("mtp_slot0.hnorm.weight")
        self.mtp_eh = (
            W("mtp_slot0.eh_proj.weight", F32) * W("mtp_slot0.gate", F32)[:, None]
        ).astype(BF16)
        self.si_ew = W("slot_init.enorm.weight")
        self.si_hw = W("slot_init.hnorm.weight")
        self.si_down = W("slot_init.down.weight")
        self.si_up = W("slot_init.up")  # [6, 512, H]
        self.si_embed = W("slot_init.slot_embed")  # [6, H]
        self.ctx_proj = W("context_proj.weight")  # [H, 6H]
        self.ctx_norm_w = W("context_norm.weight")
        self.probs_5x6 = mx.softmax(W("layer_fusion_weights", F32), axis=-1).astype(
            BF16
        )  # [5, 6]
        self.w_ctx_inject = [
            (
                W(f"layers.{li}.ctx_inject_proj.weight", F32)
                * W(f"layers.{li}.ctx_inject_gate", F32)[:, None]
            ).astype(BF16)
            for li in range(cfg.num_hidden_layers)
        ]
        rd = cfg.qsa_rotary_dim
        self.rope_inv_freq = 1.0 / (
            cfg.rope_theta ** (mx.arange(0, rd, 2, dtype=F32) / float(rd))
        )

        self.layers: List[Dict[str, Any]] = []
        for li in range(cfg.num_hidden_layers):
            p = f"layers.{li}"
            lp: Dict[str, Any] = dict(
                qsa_lid=int(cfg.qsa_target_layers[li]),
                in_norm=W(f"{p}.input_layernorm.weight"),
                post_norm=W(f"{p}.post_attention_layernorm.weight"),
                attn_base=W(f"{p}.attn_conv.base_kernel"),  # [2, 2, H]
                attn_proj=W(f"{p}.attn_conv.kernel_projection.weight"),
                mlp_base=W(f"{p}.mlp_conv.base_kernel"),
                mlp_proj=W(f"{p}.mlp_conv.kernel_projection.weight"),
                wq=W(f"{p}.qsa_reader.q_proj.weight"),
                wk=W(f"{p}.qsa_reader.k_proj.weight"),
                wv=W(f"{p}.qsa_reader.v_proj.weight"),
                wo=W(f"{p}.qsa_reader.o_proj.weight"),
                q_norm_1p=1.0 + W(f"{p}.qsa_reader.q_norm.weight", F32),
                k_norm_1p=1.0 + W(f"{p}.qsa_reader.k_norm.weight", F32),
                q_scale_1p=(1.0 + W(f"{p}.qsa_reader.q_scale", F32)).reshape(
                    cfg.qsa_num_heads, cfg.qsa_head_dim
                ),
                sink=W(f"{p}.qsa_reader.sink_logits", F32),
                oad_down=W(f"{p}.qsa_reader.o_adapt_down.weight"),
                oad_up=W(f"{p}.qsa_reader.o_adapt_up.weight"),
                w_gu=mx.concatenate(
                    [W(f"{p}.mlp.gate_proj.weight"), W(f"{p}.mlp.up_proj.weight")],
                    axis=0,
                ),
                w_down=W(f"{p}.mlp.down_proj.weight"),
                gdn=None,
            )
            mode = cfg.gdn_modes[li]
            glid = cfg.gdn_layer_map[li]
            if glid is not None and mode in ("readonly", "inblock_wy"):
                gp, cp = f"{p}.gdn_reader", f"{p}.clsm_gate"
                g: Dict[str, Any] = dict(
                    mode=mode,
                    target_lid=int(glid),
                    wq=W(f"{gp}.q_proj.weight"),
                    wz=W(f"{gp}.in_proj_z.weight"),
                    conv_q=W(f"{gp}.conv_q_weight", F32),  # [Hk*Dk, 4]
                    norm_w=W(f"{gp}.norm.weight", F32),
                    out_proj=W(f"{gp}.out_proj.weight"),
                    base_scale=W(f"{cp}.base_scale", F32),
                    h_down=W(f"{cp}.h_down.weight"),
                    s_down_w=W(f"{cp}.s_down.weight", F32),
                    s_down_b=W(f"{cp}.s_down.bias", F32),
                    gate_up=W(f"{cp}.gate_up.weight"),
                )
                if mode == "inblock_wy":
                    g.update(
                        wkv=W(f"{gp}.kv_proj.weight"),  # [Hk*Dk + Hv*Dv, H]
                        wa=W(f"{gp}.in_proj_a.weight"),
                        wb=W(f"{gp}.in_proj_b.weight"),
                        conv_kv=W(f"{gp}.conv_kv_weight", F32),  # [Hk*Dk + Hv*Dv, 4]
                        dt_bias=W(f"{gp}.dt_bias", F32),
                        A_log=W(f"{gp}.A_log", F32),
                    )
                lp["gdn"] = g
            self.layers.append(lp)
        self.final_norm = W("norm.weight")

        # QSP bridge
        self.core_ids = W("bridge.core_ids", mx.int32)
        # The checkpoint pads short clusters with -1. Clamp to a valid row once, as the reference
        # gather kernel does, so no gather reads out of bounds; padded slots stay masked by
        # cluster_is_novel.
        self.cluster_token_ids = mx.clip(
            W("bridge.cluster_token_ids", mx.int32), 0, cfg.vocab_size - 1
        )
        self.cluster_is_novel = W("bridge.cluster_is_novel", mx.bool_)
        self.emb_core = self.embed.rows(self.core_ids)  # [Kc, H]
        self.lm_core = self.lm_head.rows(self.core_ids)  # [Kc, H]
        self.qsp_alibi = _alibi(cfg.qsp_num_heads, cfg.num_proposals)
        self.tail_alibi = _alibi(cfg.tail_num_heads, cfg.num_proposals)
        raw_inv_temp = W("bridge.raw_inv_temp", F32)
        write_scales = W("bridge.write_scales", F32)
        steer_scales = W("bridge.steer_scales", F32)
        read_res_scales = W("bridge.read_res_scales", F32)
        gate_biases = W("bridge.gate_biases", F32)
        rec_biases = W("bridge.rec_gate_biases", F32)
        pfx_q, gate_q = W("bridge.pfx_q.weight"), W("bridge.gate_q.weight")
        pfx_k, pfx_v = W("bridge.pfx_k.weight"), W("bridge.pfx_v.weight")
        adj_v, gate_e = W("bridge.adj_v.weight"), W("bridge.gate_e.weight")
        self.hops: List[Dict[str, Any]] = []
        for hop in range(cfg.num_hidden_layers - 1):
            self.hops.append(
                dict(
                    read_norm=W(f"bridge.read_norms.{hop}.weight"),
                    w_read_gd=mx.concatenate(
                        [
                            W(f"bridge.read_gate.{hop}.weight"),
                            W(f"bridge.read_down.{hop}.weight"),
                        ],
                        axis=0,
                    ),
                    read_up=(
                        W(f"bridge.read_up.{hop}.weight", F32) * read_res_scales[hop]
                    ).astype(BF16),
                    router=W(f"bridge.cluster_routers.{hop}.weight"),
                    beta=float((0.5 + 11.5 * mx.sigmoid(raw_inv_temp[hop])).item()),
                    emb_norm=W(f"bridge.emb_norms.{hop}.weight"),
                    state_norm=W(f"bridge.state_norms.{hop}.weight"),
                    w_hn_all=mx.concatenate(
                        [pfx_q, gate_q, W(f"bridge.ctx_mods.{hop}.weight")], axis=0
                    ),
                    w_en_all=mx.concatenate(
                        [
                            pfx_k,
                            pfx_v,
                            adj_v,
                            gate_e,
                            W(f"bridge.steer_e_projs.{hop}.weight"),
                        ],
                        axis=0,
                    ),
                    gate_bias=gate_biases[hop],
                    rec_bias=rec_biases[max(0, hop - 1)],
                    write_proj=W(f"bridge.write_projs.{hop}.weight"),
                    write_scale=float(write_scales[hop].item()),
                    steer_out=(
                        W(f"bridge.steer_out_projs.{hop}.weight", F32)
                        * steer_scales[hop]
                    ).astype(BF16),
                )
            )
        self.innov_norm = W("bridge.innov_norm.weight")
        self.spine_norm = W("bridge.spine_norm.weight")
        self.innov_down = W("bridge.innov_down.weight")
        self.innov_up = W("bridge.innov_up.weight")
        self.tail_hn = W("tail_corrector.h_norm.weight")
        self.tail_en = W("tail_corrector.embed_norm.weight")
        self.tail_ln = W("tail_corrector.lm_norm.weight")
        self.tail_gu = mx.concatenate(
            [W("tail_corrector.gate_proj.weight"), W("tail_corrector.up_proj.weight")],
            axis=0,
        )
        self.tail_down = W("tail_corrector.down_proj.weight")
        self.tail_pfx_norm = W("tail_corrector.pfx_norm.weight")
        self.tail_qkv = mx.concatenate(
            [
                W("tail_corrector.pfx_q.weight"),
                W("tail_corrector.pfx_k.weight"),
                W("tail_corrector.pfx_v.weight"),
            ],
            axis=0,
        )
        self.tail_pfx_o = W("tail_corrector.pfx_o.weight")
        self.unused = sorted(set(sd) - used)
        mx.eval(
            {
                k: v
                for k, v in self.__dict__.items()
                if isinstance(v, (mx.array, list, dict))
            }
        )  # nested ones too

    def quantize(self, bits: int, *, min_mb: float = 4.0) -> float:
        """Quantize every large projection that only ``_lin`` uses; returns the GB replaced."""
        saved = 0.0
        skip = {
            "probs_5x6",
            "lm_core",
            "emb_core",
            "si_up",
            "si_embed",
            "router",
            "attn_base",
            "mlp_base",
        }

        def walk(d):
            nonlocal saved
            for k, v in list(d.items()):
                if k in ("layers", "hops", "w_ctx_inject"):
                    for i, e in enumerate(v):
                        if isinstance(e, dict):
                            walk(e)
                        elif isinstance(e, mx.array) and e.nbytes >= min_mb * 2**20:
                            v[i] = QWeight(e, bits)
                            saved += e.nbytes / 2**30
                elif k == "gdn" and v is not None:
                    if v["mode"] == "readonly":
                        walk(v)  # the other reader concatenates its weights
                elif (
                    isinstance(v, mx.array)
                    and v.ndim == 2
                    and v.dtype == BF16
                    and k not in skip
                    and v.nbytes >= min_mb * 2**20
                    and v.shape[1] % 64 == 0
                ):
                    d[k] = QWeight(v, bits)
                    saved += v.nbytes / 2**30

        walk(self.__dict__)
        self._compiled.clear()
        mx.clear_cache()
        return saved

    # ---------------- pieces ----------------
    def _conv_prep(self, hn, ak, base):
        """DFlashConv2 prepare: hn [B, H], ak [B, 512] -> [B, H] (two-tap causal conv over rows)."""
        return self._conv2(hn, ak[:, 0:128], ak[:, 128:256], base[0])

    def _conv_finish(self, sub, ak, base, res):
        return (res + self._conv2(sub, ak[:, 256:384], ak[:, 384:512], base[1])).astype(
            BF16
        )

    @staticmethod
    def _conv2(x, a0, a1, base):
        B, H = x.shape
        xb = x.reshape(B, 128, H // 128).astype(F32)
        prev = mx.concatenate([mx.zeros_like(xb[:1]), xb[:-1]], axis=0)
        b0, b1 = base[0].reshape(1, 128, -1).astype(F32), base[1].reshape(
            1, 128, -1
        ).astype(F32)
        y = (b0 + a0[..., None].astype(F32)) * xb + (
            b1 + a1[..., None].astype(F32)
        ) * prev
        return y.astype(BF16).reshape(B, H)

    def _rope_cs(self, anc_pos: int, n: int):
        pos = (anc_pos + mx.arange(n)).astype(F32)
        ang = pos[:, None] * self.rope_inv_freq[None, :]
        return mx.cos(ang), mx.sin(ang)  # [B, 32]

    def _qk_prep(self, x, norm_1p, scale_1p, cos, sin, eps):
        """x [B, nh, 256] -> normed, partially roped (rotate-half over 64 dims), optional q_scale."""
        xf = x.astype(F32)
        inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
        xn = (xf * inv * norm_1p).astype(BF16)
        half = cos.shape[-1]
        x1 = xn[..., :half].astype(F32)
        x2 = xn[..., half : 2 * half].astype(F32)
        c = cos[:, None, :]
        s = sin[:, None, :]
        r1 = (x1 * c - x2 * s).astype(BF16)
        r2 = (x2 * c + x1 * s).astype(BF16)
        rest = xn[..., 2 * half :]
        if scale_1p is not None:
            sc = scale_1p.astype(BF16)  # [nh, 256]
            r1 = (r1 * sc[None, :, :half]).astype(BF16)
            r2 = (r2 * sc[None, :, half : 2 * half]).astype(BF16)
            rest = (rest * sc[None, :, 2 * half :]).astype(BF16)
        return mx.concatenate([r1, r2, rest], axis=-1)

    def _qsa_reader(self, lp, hn_conv, q_steer, inp: DraftInputs, li: int, cos, sin):
        cfg = self.cfg
        B = hn_conv.shape[0]
        nq, nkv, hd = cfg.qsa_num_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim
        eps = cfg.rms_norm_eps
        if q_steer is None:
            hq = hkv = hn_conv
        else:
            hq = (hn_conv + q_steer).astype(BF16)
            hkv = (hn_conv + 0.5 * q_steer).astype(BF16)
        qg = _lin(hq, lp["wq"]).reshape(B, nq, 2 * hd)
        q_raw, gate = qg[..., :hd], qg[..., hd:]
        k_raw = _lin(hkv, lp["wk"]).reshape(B, nkv, hd)
        v_blk = _lin(hkv, lp["wv"]).reshape(B, nkv, hd)
        q = self._qk_prep(
            q_raw, lp["q_norm_1p"], lp["q_scale_1p"], cos, sin, eps
        )  # [B, nq, hd]
        k_blk = self._qk_prep(
            k_raw, lp["k_norm_1p"], None, cos, sin, eps
        )  # [B, nkv, hd]
        g = nq // nkv
        qf = q.astype(F32).reshape(B, nkv, g, hd)
        scale = 1.0 / math.sqrt(hd)
        # block (draft rows) attention, causal
        kb = k_blk.astype(F32)  # [B, nkv, hd]
        vb = v_blk.astype(F32)
        s_blk = mx.einsum("ikgd,jkd->kgij", qf, kb) * scale  # [nkv, g, B, B]
        s_blk = mx.where(_causal_mask(B)[None, None], s_blk, -mx.inf)
        lse_blk = mx.logsumexp(s_blk, axis=-1)  # [nkv, g, B]
        o_blk = mx.einsum(
            "kgij,jkd->kgid", mx.exp(s_blk - lse_blk[..., None]), vb
        )  # [nkv, g, B, hd]
        # prefix: target cache rows selected for this layer
        kp, vp = inp.qsa_kv[li]
        if kp is not None and kp.shape[1] > 0 and inp.valid:
            # Tencent scales q by 1/16*log2(e) in bf16 before the dot; keep fp32 here.
            qb = (q.astype(F32) * scale).astype(BF16).astype(F32).reshape(B, nkv, g, hd)
            s_pre = mx.einsum(
                "ikgd,knd->kgin", qb, kp.astype(BF16).astype(F32)
            )  # [nkv, g, B, n]
            if inp.kv_len is not None:
                s_pre = mx.where(mx.arange(kp.shape[1]) < inp.kv_len, s_pre, -mx.inf)
            lse_pre = mx.logsumexp(s_pre, axis=-1)
            p_pre = mx.exp(s_pre - lse_pre[..., None]).astype(BF16).astype(F32)
            o_pre = mx.einsum("kgin,knd->kgid", p_pre, vp.astype(BF16).astype(F32))
            lse_kv = mx.logaddexp(lse_pre, lse_blk)
            has_pre = True
        else:
            lse_kv = lse_blk
            has_pre = False
        sink = lp["sink"].reshape(nkv, g)[..., None]  # [nkv, g, 1]
        lse_all = mx.logaddexp(lse_kv, sink)
        w_blk = mx.exp(lse_blk - lse_all)[..., None]
        o = w_blk * o_blk
        if has_pre:
            o = o + mx.exp(lse_pre - lse_all)[..., None] * o_pre
        o = o.transpose(2, 0, 1, 3).reshape(B, nq, hd)  # [B, nq, hd]
        ao_heads = (o * mx.sigmoid(gate.astype(F32))).astype(BF16).reshape(B, nq * hd)
        p_sink = mx.sigmoid(sink - lse_kv).transpose(2, 0, 1).reshape(B, nq)
        tanh_lse = mx.tanh(0.1 * lse_kv).transpose(2, 0, 1).reshape(B, nq)
        stats = mx.concatenate([p_sink, tanh_lse], axis=-1)  # [B, 2nq] fp32
        ao = _lin(ao_heads, lp["wo"])
        return ao, stats

    def _gdn_conv(self, cur, bnd, bnd_valid, w):
        """Causal 4-tap conv over [bnd (3 rows), cur rows]; cur [B, C], bnd [3, C], w [C, 4] fp32."""
        bv = mx.array([bool(x) for x in bnd_valid])[:, None]
        bnd = mx.where(bv, bnd.astype(F32), 0.0)
        seq = mx.concatenate([bnd, cur.astype(F32)], axis=0)  # [3 + B, C]
        B = cur.shape[0]
        out = (
            w[:, 3] * seq[3 : 3 + B]
            + w[:, 2] * seq[2 : 2 + B]
            + w[:, 1] * seq[1 : 1 + B]
            + w[:, 0] * seq[0:B]
        )
        return out

    def _gdn_reader(self, g, hn_conv, q_steer, inp: DraftInputs):
        cfg = self.cfg
        B = hn_conv.shape[0]
        Hk, Hv, D = cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_head_dim
        rep = Hv // Hk
        kdim, vdim = Hk * D, Hv * D
        tl = g["target_lid"]
        bx = inp.gdn_bnd_x[tl]
        hq = hn_conv if q_steer is None else (hn_conv + q_steer).astype(BF16)
        q_d = _lin(hq, g["wq"])  # [B, kdim]
        z = _lin(hn_conv, g["wz"])  # [B, vdim]
        scale = D**-0.5
        S = inp.gdn_state.get(tl)
        s_valid = inp.valid and S is not None
        if g["mode"] == "readonly":
            q_bnd = _lin(bx, g["wq"])
            qc = self._gdn_conv(q_d, q_bnd, inp.gdn_bnd_valid, g["conv_q"])
            q = _l2n(_silu_f32(qc).reshape(B, Hk, D))
            q = mx.repeat(q, rep, axis=1)  # [B, Hv, D]
            if s_valid:
                Sb = S.astype(BF16).astype(F32)  # [Hv, Dv, Dk]
                o = mx.einsum("bhk,hvk->bhv", q.astype(BF16).astype(F32), Sb) * scale
            else:
                o = mx.zeros((B, Hv, D), dtype=F32)
        else:
            kvzab = _lin(hn_conv, g["wkv"])  # [B, kdim + vdim]
            a = _lin(hn_conv, g["wa"]).astype(F32)
            b = _lin(hn_conv, g["wb"]).astype(F32)
            bnd_qkv = _lin(
                bx, mx.concatenate([g["wq"], g["wkv"]], axis=0)
            )  # [3, kdim + kdim + vdim]
            conv_w = mx.concatenate(
                [g["conv_q"], g["conv_kv"]], axis=0
            )  # [2kdim + vdim, 4]
            cur = mx.concatenate([q_d, kvzab], axis=-1)
            c = self._gdn_conv(cur, bnd_qkv, inp.gdn_bnd_valid, conv_w)
            qc, kc, vc = c[:, :kdim], c[:, kdim : 2 * kdim], c[:, 2 * kdim :]
            q = mx.repeat(
                _l2n(_silu_f32(qc).reshape(B, Hk, D)), rep, axis=1
            )  # [B, Hv, D]
            k = mx.repeat(_l2n(_silu_f32(kc).reshape(B, Hk, D)), rep, axis=1)
            v = _silu_f32(vc).reshape(B, Hv, D)
            x_sp = a + g["dt_bias"]
            sp = mx.where(x_sp > 20.0, x_sp, mx.log1p(mx.exp(mx.minimum(x_sp, 20.0))))
            gg = -mx.exp(g["A_log"]) * sp  # [B, Hv]
            beta = mx.sigmoid(b)  # [B, Hv]
            # chunked gated delta rule over the B rows (Tencent's 7x7 WY form)
            qh = q.transpose(1, 0, 2)  # [Hv, B, D]
            kh = k.transpose(1, 0, 2)
            vh = v.transpose(1, 0, 2)
            gh = gg.T  # [Hv, B]
            bh = beta.T
            cg = mx.cumsum(gh, axis=-1)
            ar = mx.arange(B)
            strict = ar[:, None] > ar[None, :]
            pd = mx.where(strict[None], mx.exp(cg[:, :, None] - cg[:, None, :]), 0.0)
            eye = mx.eye(B, dtype=F32)[None]
            kkT = kh @ kh.transpose(0, 2, 1)
            qkT = (qh * scale) @ kh.transpose(0, 2, 1)
            L = kkT * bh[:, :, None] * pd
            L2 = L @ L
            L4 = L2 @ L2
            inv = ((eye - L) @ (eye + L2)) @ (eye + L4)
            if s_valid:
                Skv = S.astype(BF16).astype(F32).transpose(0, 2, 1)  # [Hv, Dk, Dv]
                r_q = qh.astype(BF16).astype(F32) @ Skv
                r_k = kh.astype(BF16).astype(F32) @ Skv
            else:
                r_q = mx.zeros_like(vh)
                r_k = mx.zeros_like(vh)
            ecg = mx.exp(cg)[..., None]
            rhs = (vh - r_k * ecg) * bh[..., None]
            delta = inv @ rhs
            intra = (qkT * (pd + eye)) @ delta
            o = (r_q * scale * ecg + intra).transpose(1, 0, 2)  # [B, Hv, D]
        inv_o = mx.rsqrt(mx.mean(o * o, axis=-1, keepdims=True) + cfg.rms_norm_eps)
        zf = z.astype(F32).reshape(B, Hv, D)
        og = (o * inv_o * g["norm_w"] * mx.sigmoid(zf)).astype(BF16).reshape(B, vdim)
        return _lin(og, g["out_proj"])

    def _bridge_hop(self, hv, h, raw_e, u_prev):
        """Returns e_in [B, H], u [B, 512] fp32, u_mod, steer_in."""
        cfg = self.cfg
        B = h.shape[0]
        S = B - 1
        eps = cfg.rms_norm_eps
        hq = _rms(h[:S], hv["read_norm"], eps)
        gd = _lin(hq, hv["w_read_gd"])
        v_act = _swiglu(gd, gd.shape[-1] // 2)
        h_q = (hq + _lin(v_act, hv["read_up"])).astype(BF16)
        logits_core = (h_q @ self.lm_core.T).astype(BF16).astype(F32)  # [S, Kc]
        c_logits = (h_q @ hv["router"].T).astype(BF16).astype(F32)
        kt = cfg.qsp_top_clusters
        top_c = mx.argpartition(-c_logits, kth=kt - 1, axis=-1)[:, :kt]
        dyn_ids = self.cluster_token_ids[top_c].reshape(S, -1)
        dyn_nov = self.cluster_is_novel[top_c].reshape(S, -1)
        logits_dyn = self.lm_head.dot(dyn_ids, h_q)  # [S, Kd]
        logits_dyn = mx.where(dyn_nov, logits_dyn, -1.0e9)
        beta = hv["beta"]
        allv = mx.concatenate([logits_core, logits_dyn], axis=-1) * beta
        p = mx.softmax(allv, axis=-1)
        kc = logits_core.shape[-1]
        p_core = p[:, :kc].astype(BF16)
        p_dyn = p[:, kc:].astype(BF16)
        e_pred = (p_core @ self.emb_core).astype(BF16).astype(F32)
        e_pred = (e_pred + self.embed.mix(dyn_ids, p_dyn, h.shape[-1])).astype(BF16)
        e_in = mx.concatenate([raw_e[None], e_pred], axis=0)  # [B, H]
        en_all = _lin(_rms(e_in, hv["emb_norm"], eps), hv["w_en_all"]).astype(
            F32
        )  # [B, 2560]
        hn_all = _lin(_rms(h, hv["state_norm"], eps), hv["w_hn_all"]).astype(
            F32
        )  # [B, 1536]
        sd = cfg.qsp_spine_dim
        nh = cfg.qsp_num_heads
        hd = sd // nh
        q_p, gq_p, cx = (
            hn_all[:, :sd],
            hn_all[:, sd : 2 * sd],
            hn_all[:, 2 * sd : 3 * sd],
        )
        k_p, v_p = en_all[:, :sd], en_all[:, sd : 2 * sd]
        adj, ge, e_lat = (
            en_all[:, 2 * sd : 3 * sd],
            en_all[:, 3 * sd : 4 * sd],
            en_all[:, 4 * sd : 5 * sd],
        )
        qh = q_p.reshape(B, nh, hd).transpose(1, 0, 2)
        kh = k_p.reshape(B, nh, hd).transpose(1, 0, 2)
        vh = v_p.reshape(B, nh, hd).transpose(1, 0, 2)
        sc = (qh @ kh.transpose(0, 2, 1)) * (hd**-0.5) + self.qsp_alibi
        sc = mx.where(_causal_mask(B)[None], sc, -mx.inf)
        agg = (mx.softmax(sc, axis=-1) @ vh).transpose(1, 0, 2).reshape(B, sd)
        gate = mx.sigmoid(gq_p + ge + hv["gate_bias"])
        msg = gate * (agg + adj)
        u = msg if u_prev is None else mx.sigmoid(hv["rec_bias"]) * u_prev + msg
        u_mod = (u * (1.0 + mx.tanh(cx))).astype(BF16)
        steer_in = mx.concatenate([e_lat.astype(BF16), u.astype(BF16)], axis=-1)
        return e_in, u, u_mod, steer_in

    # ---------------- forward ----------------
    def draft(
        self,
        inp: DraftInputs,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        key: Optional[mx.array] = None,
        k_cand: Optional[int] = None,
    ) -> DraftOutput:
        out = self._draft_graph(
            inp,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            key=key,
            k_cand=k_cand,
        )
        out.tokens = out.tokens.tolist()
        return out

    def draft_lazy(
        self,
        inp: DraftInputs,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        key: Optional[mx.array] = None,
    ) -> DraftOutput:
        """Same draft as one compiled graph that is not evaluated here: tokens come back as a lazy [7]
        array, so the target check can be queued behind it without a CPU round trip."""
        if (
            not inp.valid
            or not all(inp.gdn_bnd_valid)
            or any(v is None for v in inp.gdn_state.values())
        ):
            return self._draft_graph(
                inp,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                key=key,
            )
        gl = sorted(inp.gdn_state)
        sampled = temperature > 1e-5
        sig = (
            (float(temperature), int(top_k), float(top_p), float(min_p))
            if sampled
            else None
        )
        fn = self._compiled.get(sig)
        if fn is None:

            def core(tok, pos, n, h, aux, kv, st, bx, k):
                di = DraftInputs(
                    anc_tok=tok,
                    anc_pos=pos,
                    valid=True,
                    h_prev=h,
                    aux_prev=aux,
                    qsa_kv=kv,
                    gdn_state=dict(zip(gl, st)),
                    gdn_bnd_x=dict(zip(gl, bx)),
                    kv_len=n,
                )
                o = self._draft_graph(
                    di,
                    temperature=temperature if sampled else 0.0,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=min_p,
                    key=k if sampled else None,
                )
                return (o.tokens, o.cand_ids, o.conf) + (
                    (o.cand_probs,) if sampled else ()
                )

            fn = self._compiled[sig] = mx.compile(core)
        tok = (
            inp.anc_tok
            if isinstance(inp.anc_tok, mx.array)
            else mx.array(int(inp.anc_tok), dtype=mx.int32)
        )
        n = (
            inp.kv_len
            if inp.kv_len is not None
            else mx.array(inp.qsa_kv[0][0].shape[1], dtype=mx.int32)
        )
        r = fn(
            tok.astype(mx.int32),
            mx.array(int(inp.anc_pos), dtype=mx.int32),
            n,
            inp.h_prev,
            inp.aux_prev,
            [tuple(x) for x in inp.qsa_kv],
            [inp.gdn_state[l] for l in gl],
            [inp.gdn_bnd_x[l] for l in gl],
            key if sampled else mx.array(0),
        )
        return DraftOutput(
            tokens=r[0], cand_ids=r[1], conf=r[2], cand_probs=r[3] if sampled else None
        )

    def _draft_graph(
        self,
        inp: DraftInputs,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        key: Optional[mx.array] = None,
        k_cand: Optional[int] = None,
    ) -> DraftOutput:
        anc = (
            inp.anc_tok
            if isinstance(inp.anc_tok, mx.array)
            else mx.array(int(inp.anc_tok), dtype=mx.int32)
        )
        cfg = self.cfg
        H = cfg.hidden_size
        B = cfg.num_proposals
        eps = cfg.rms_norm_eps
        valid = bool(inp.valid)

        # 1. entry
        raw_e = self.embed.rows(anc.reshape(1))[0]  # [H] bf16
        h_prev = inp.h_prev.astype(BF16).reshape(H)
        aux = inp.aux_prev.astype(BF16).reshape(5, H)
        if valid:
            aux_cat = mx.concatenate(
                [_rms(aux[i], self.aux_norm_w[i], eps) for i in range(5)], axis=-1
            )
        else:
            aux_cat = mx.zeros((5 * H,), dtype=BF16)
        aux_lat = _silu_f32(_lin(aux_cat, self.aux_down)).astype(BF16)
        h_fused = (h_prev + _lin(aux_lat, self.aux_up)).astype(BF16)
        ef = raw_e.astype(F32)
        e_sq = mx.mean(ef * ef)
        anc_rms = mx.sqrt(mx.maximum(e_sq, 1e-6))
        e_n_mtp = (ef * mx.rsqrt(e_sq + eps) * self.mtp_ew.astype(F32)).astype(BF16)
        e_n_si = (ef * mx.rsqrt(e_sq + eps) * self.si_ew.astype(F32)).astype(BF16)
        if valid:
            h_n_mtp = _rms(h_fused, self.mtp_hw, eps)
            h_n_si = _rms(h_fused, self.si_hw, eps)
        else:
            h_n_mtp = h_n_si = mx.zeros((H,), dtype=BF16)
        mtp_delta = _lin(mx.concatenate([e_n_mtp, h_n_mtp]), self.mtp_eh)
        si_lat = (
            _silu_f32(_lin(mx.concatenate([e_n_si, h_n_si]), self.si_down))
            .astype(BF16)
            .reshape(6, -1)
        )
        tail_delta = mx.einsum(
            "jr,jrh->jh", si_lat.astype(F32), self.si_up.astype(F32)
        ).astype(
            BF16
        )  # [6, H]
        vp = 1.0 if valid else 0.0
        taps6 = mx.concatenate([aux * vp, (h_prev * vp)[None]], axis=0).astype(
            BF16
        )  # [6, H]
        base_ctx = _lin(taps6.reshape(6 * H), self.ctx_proj)  # [H]
        res_ctx = (self.probs_5x6.astype(F32) @ taps6.astype(F32)).astype(
            BF16
        )  # [5, H]
        raw_ctx = (base_ctx[None] + res_ctx).astype(BF16)
        ctx5 = _rms(raw_ctx, self.ctx_norm_w, eps)
        ctx_delta = [
            _lin(ctx5[l], self.w_ctx_inject[l]) for l in range(cfg.num_hidden_layers)
        ]
        if valid:
            h0 = (raw_e + mtp_delta).astype(BF16)
            hs = (
                anc_rms * (self.si_embed.astype(F32) + tail_delta.astype(F32))
            ).astype(BF16)
        else:
            h0 = raw_e
            hs = (anc_rms * self.si_embed.astype(F32)).astype(BF16)
        h = mx.concatenate([h0[None], hs], axis=0)
        if valid:
            h = (h + ctx_delta[0][None]).astype(BF16)
        hn = _rms(h, self.layers[0]["in_norm"], eps)
        trace = getattr(self, "_trace", None)
        if trace is not None:
            trace["h0"], trace["hn0"] = h, hn
            trace.update(
                h_fused=h_fused,
                mtp_cat=mx.concatenate([e_n_mtp, h_n_mtp]),
                si_cat=mx.concatenate([e_n_si, h_n_si]),
                anc_rms=anc_rms.reshape(1, 1),
                mtp_delta=mtp_delta,
                tail_delta=tail_delta,
                ctxd0=ctx_delta[0],
                raw_e=raw_e,
            )

        cos, sin = self._rope_cs(inp.anc_pos, B)
        q_steer = None
        u_spine = None
        e_in_last = None
        for li, lp in enumerate(self.layers):
            if trace is not None:
                trace[f"h_in{li}"], trace[f"hn_in{li}"] = h, hn
                if q_steer is not None:
                    trace[f"qs{li}"] = q_steer
            res_attn = h
            ak = _lin(hn, lp["attn_proj"])
            hn_conv = self._conv_prep(hn, ak, lp["attn_base"])
            ao, stats = self._qsa_reader(lp, hn_conv, q_steer, inp, li, cos, sin)
            if trace is not None:
                trace.update(
                    {
                        f"hnc_a{li}": hn_conv,
                        f"ak{li}": ak,
                        f"stats{li}": stats,
                        f"ao_raw{li}": ao,
                    }
                )
            g = lp["gdn"]
            ao = (
                ao
                + _lin(_silu_f32(_lin(ao, lp["oad_down"])).astype(BF16), lp["oad_up"])
            ).astype(BF16)
            if g is not None:
                go = self._gdn_reader(g, hn_conv, q_steer, inp)
                s_lat = stats @ g["s_down_w"].T + g["s_down_b"]
                lat = _silu_f32(_lin(hn_conv, g["h_down"]).astype(F32) + s_lat).astype(
                    BF16
                )
                dyn = _lin(lat, g["gate_up"]).astype(F32)
                ao = (
                    ao
                    + (go.astype(F32) * (g["base_scale"] + 0.5 * mx.tanh(dyn))).astype(
                        BF16
                    )
                ).astype(BF16)
            if trace is not None:
                trace[f"ao_fin{li}"] = ao
            h = self._conv_finish(ao, ak, lp["attn_base"], res_attn)
            hn = _rms(h, lp["post_norm"], eps)
            if trace is not None:
                trace[f"h_mid{li}"], trace[f"hn_mid{li}"] = h, hn
            res_mlp = h
            mk = _lin(hn, lp["mlp_proj"])
            hn_conv = self._conv_prep(hn, mk, lp["mlp_base"])
            mo = _lin(
                _swiglu(_lin(hn_conv, lp["w_gu"]), cfg.dense_intermediate_size),
                lp["w_down"],
            )
            h = self._conv_finish(mo, mk, lp["mlp_base"], res_mlp)
            if trace is not None:
                trace[f"mo{li}"], trace[f"h_mlp{li}"] = mo, h
            last = li == cfg.num_hidden_layers - 1
            if last:
                hn = _rms(h, self.final_norm, eps)
            elif not cfg.enable_qsp_bridge:
                h = (h + ctx_delta[li + 1][None]).astype(BF16)
                hn = _rms(h, self.layers[li + 1]["in_norm"], eps)
            else:
                hv = self.hops[li]
                e_in, u, u_mod, steer_in = self._bridge_hop(hv, h, raw_e, u_spine)
                u_spine, e_in_last = u, e_in
                wproj = _lin(u_mod, hv["write_proj"]).astype(F32)
                hf = h.astype(F32)
                rmsv = mx.sqrt(
                    mx.maximum(mx.mean(hf * hf, axis=-1, keepdims=True), 1e-30)
                )
                h = (hf + rmsv * hv["write_scale"] * wproj).astype(BF16)
                if valid:
                    h = (h + ctx_delta[li + 1][None]).astype(BF16)
                hn = _rms(h, self.layers[li + 1]["in_norm"], eps)
                q_steer = _lin(steer_in, hv["steer_out"])

        h_raw = hn  # [B, H]
        if trace is not None:
            trace["h_raw"], trace["h_end"] = hn, h
        # 3. pass-1 shortlist from the target LM head
        K = int(k_cand or cfg.pass1_topk_cand)
        p1 = self.lm_head.matmul_t(h_raw).astype(F32)  # [B, V]
        K = min(K, p1.shape[-1])
        if self.fast_shortlist:
            cand = _mk.shortlist(p1, K)
        else:
            cand = mx.argpartition(-p1, kth=K - 1, axis=-1)[:, :K].astype(
                mx.int32
            )  # [B, K]

        # 4. causal tail walk
        stoch = temperature > 1e-5
        nh = cfg.tail_num_heads
        hdt = H // nh
        ks: List[mx.array] = []
        vs: List[mx.array] = []
        toks: List[mx.array] = []
        probs_rows: List[mx.array] = []
        conf: List[mx.array] = []
        cur = anc
        use_innov = u_spine is not None and e_in_last is not None
        keys = None
        if stoch:
            key = key if key is not None else mx.random.key(0)
            keys = mx.random.split(key, B)
        for s in range(B):
            cur_arr = cur.reshape(1)
            e_cur = self.embed.rows(cur_arr)[0]
            w_cur = self.lm_head.rows(cur_arr)[0]
            if use_innov:
                diff = (e_cur.astype(F32) - e_in_last[s].astype(F32)).astype(BF16)
                innov_in = mx.concatenate(
                    [
                        _rms(diff, self.innov_norm, eps),
                        _rms(u_spine[s].astype(BF16), self.spine_norm, eps),
                    ]
                )
                in_lat = _silu_f32(_lin(innov_in, self.innov_down)).astype(BF16)
                m = (h_raw[s] + _lin(in_lat, self.innov_up)).astype(BF16)
            else:
                m = h_raw[s]
            cat = mx.concatenate(
                [
                    _rms(m, self.tail_hn, eps),
                    _rms(e_cur, self.tail_en, eps),
                    _rms(w_cur, self.tail_ln, eps),
                ]
            )
            gu = _lin(cat, self.tail_gu)
            sw = _lin(_swiglu(gu, gu.shape[-1] // 2), self.tail_down)
            m2 = (m + sw).astype(BF16)
            mn = _rms(m2, self.tail_pfx_norm, eps)
            qkv = _lin(mn, self.tail_qkv).astype(F32)
            q, k, v = (
                qkv[:H].reshape(nh, hdt),
                qkv[H : 2 * H].reshape(nh, hdt),
                qkv[2 * H :].reshape(nh, hdt),
            )
            ks.append(k)
            vs.append(v)
            if s == 0:
                ao = v.astype(BF16).reshape(H)
            else:
                kk = mx.stack(ks, axis=1)  # [nh, s+1, hd]
                vv = mx.stack(vs, axis=1)
                sc = (
                    mx.einsum("hd,hjd->hj", q, kk) * (hdt**-0.5)
                    + self.tail_alibi[:, s, : s + 1]
                )
                ao = (
                    mx.einsum("hj,hjd->hd", mx.softmax(sc, axis=-1), vv)
                    .astype(BF16)
                    .reshape(H)
                )
            x = (m2 + _lin(ao, self.tail_pfx_o)).astype(BF16)
            scores = self.lm_head.dot(cand[s][None], x[None])[0]  # [K]
            if trace is not None:
                trace[f"scores{s}"] = scores.reshape(1, -1)
                trace[f"cand{s}"] = cand[s].astype(F32).reshape(1, -1)
            conf.append(mx.max(mx.softmax(scores)) if not stoch else None)
            if not stoch:
                cur = cand[s][mx.argmax(scores)]
                probs_rows.append(None)
            else:
                pr = _filter_probs(scores / temperature, top_k, top_p, min_p)
                cur = cand[s][
                    mx.random.categorical(mx.log(mx.maximum(pr, 1e-30)), key=keys[s])
                ]
                probs_rows.append(pr)
                conf[-1] = mx.max(pr)
            toks.append(cur)
        cand_probs = mx.stack(probs_rows) if stoch else None
        return DraftOutput(
            tokens=mx.stack(toks),
            cand_ids=cand,
            cand_probs=cand_probs,
            conf=mx.stack(conf),
        )


def _filter_probs(logits: mx.array, top_k: int, top_p: float, min_p: float) -> mx.array:
    """Softmax with top-k / top-p / min-p (keeps the top-1), as Tencent's candidate sampler."""
    lf = logits.astype(F32)
    p = mx.softmax(lf, axis=-1)
    K = p.shape[-1]
    keep = mx.ones((K,), dtype=mx.bool_)
    order = mx.argsort(-p)
    ps = p[order]
    rank = mx.zeros((K,), dtype=mx.int32)
    rank = rank.at[order].add(mx.arange(K, dtype=mx.int32))
    if 0 < top_k < K:
        keep = keep & (rank < top_k)
    if 0.0 < top_p < 0.999999:
        csum = mx.cumsum(ps)
        # keep the smallest prefix whose mass reaches top_p
        cut_sorted = (csum - ps) < top_p
        keep = keep & cut_sorted[rank]
    if min_p > 0.0:
        keep = keep & (p >= min_p * mx.max(p))
    keep = keep | (rank == 0)
    p = mx.where(keep, p, 0.0)
    return p / mx.maximum(mx.sum(p), 1e-20)
