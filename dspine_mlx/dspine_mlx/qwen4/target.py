"""Qwen4-35B-A3B target side for the DSpine2 drafter (mlx-vlm ``qwen4_exp``).

The drafter reads, at the last committed position ``a - 1``:

  * ``h_prev``   the LM-head input (output of the final hyper-connection mixer)
  * ``aux``      the mixer input of target layers ``target_layer_ids + 1`` (20, 24, 28, 32, 36)
  * ``bnd``      the mixer inputs of the DeltaNet layers it reads (34, 38) at ``a-3 .. a-1``
  * GDN states   the recurrent state of those layers after ``a - 1``
  * QSA K/V      the target's own sparse-attention cache rows that the indexer picks for the
                 query at ``a - 1`` on layers 23, 27, 31, 35, 39, normalized the way Tencent's
                 worker does it (all positions up to ``k_sel``; else up to ``k_sel - w_loc``
                 sparse positions before the last ``w_loc``, then the last ``w_loc``)

All target forwards that the drafter depends on (prefill tail, verify blocks, plain decode) go
through one capturing subclass of mlx-vlm's batch-invariant Qwen4 forward, so that plain greedy
and speculative greedy see bit-identical target logits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import mlx.core as mx
from mlx_vlm.models.base import LanguageModelOutput

try:
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpBatchInvariantForward
except (
    ImportError
):  # oMLX's vendored qwen4_exp has no such class; only OmlxQwen4Target is usable then
    Qwen4ExpBatchInvariantForward = object
from mlx_vlm.speculative.cache_state import start_speculative_cache

from .drafter import DraftInputs, DSpine2Config, RowTable


class CapturingForward(Qwen4ExpBatchInvariantForward):
    """Batch-invariant Qwen4 forward that records chosen mixer inputs and the LM-head input."""

    def __init__(self, layer_index: Dict[int, int], capture: Sequence[int]):
        super().__init__()
        self.layer_index = layer_index  # id(layer module) -> layer number
        self.capture = set(int(i) for i in capture)
        self.mixed: Dict[int, mx.array] = {}
        self.logits_hidden: Optional[mx.array] = None

    def _layer(self, layer, hidden, input_ids, mask, cache, position_ids):
        if "ple" in layer:
            hidden = hidden + self._ple(layer.ple, hidden, input_ids, cache, mask)
        mixed, hyper_input, injection = self._hyper_connection(
            layer.attn_hyper_connection, hidden
        )
        li = self.layer_index.get(id(layer))
        if li in self.capture:
            self.mixed[li] = mixed
        if layer.is_linear:
            branch = self._gated_delta(layer.linear_attn, mixed, mask, cache)
        else:
            branch = self._qsa_attention(
                layer.self_attn, mixed, cache, position_ids, mask
            )
        hidden = self._inject(branch, hyper_input, injection)
        mixed, hyper_input, injection = self._hyper_connection(
            layer.mlp_hyper_connection, hidden
        )
        branch = self._feed_forward(layer.mlp, mixed)
        return self._inject(branch, hyper_input, injection)

    def __call__(
        self,
        language_model,
        inputs,
        *,
        cache=None,
        inputs_embeds=None,
        position_ids=None,
        skip_logits=False,
    ):
        self.mixed = {}
        hidden = self._model(
            language_model.model, inputs, cache, inputs_embeds, position_ids
        )
        logits_hidden = self._hyper_connection(
            language_model.model.hyper_connection_mixer, hidden
        )
        self.logits_hidden = logits_hidden
        if skip_logits:
            logits = None
        elif language_model.args.tie_word_embeddings:
            logits = self._embedding_as_linear(
                language_model.model.embed_tokens, logits_hidden
            )
        else:
            logits = self._linear(language_model.lm_head, logits_hidden)
        return LanguageModelOutput(
            logits=logits, hidden_states=[hidden], shared_kv_states={}
        )


@dataclass
class TargetTaps:
    """Per-position target features the next draft needs (all at the last committed position)."""

    h_prev: mx.array  # [H]
    aux: mx.array  # [5, H]
    qsa_query: Dict[int, mx.array]  # QSA layer -> [H] mixer input
    bnd_hist: Dict[
        int, List[mx.array]
    ]  # GDN layer -> last <=3 mixer-input rows (oldest first)


class Qwen4Target:
    """Wraps an mlx-vlm ``qwen4_exp`` LanguageModel for DSpine2 draft-and-check rounds."""

    def __init__(self, language_model, cfg: DSpine2Config):
        self.lm = language_model
        self.cfg = cfg
        self.layers = language_model.model.layers
        n = len(self.layers)
        self.aux_layers = list(cfg.aux_capture_layers)
        self.qsa_layers = list(cfg.qsa_target_layers)
        self.gdn_layers = list(cfg.required_gdn_layers)
        for l in self.qsa_layers:
            if not (0 <= l < n) or self.layers[l].is_linear:
                raise ValueError(
                    f"DSpine2 QSA layer {l} is not a sparse-attention layer of this target"
                )
        for l in self.gdn_layers:
            if not (0 <= l < n) or not self.layers[l].is_linear:
                raise ValueError(
                    f"DSpine2 GDN layer {l} is not a DeltaNet layer of this target"
                )
        for l in self.aux_layers:
            if not (0 <= l < n):
                raise ValueError(
                    f"DSpine2 tap layer {l} is outside the target ({n} layers)"
                )
        layer_index = {id(m): i for i, m in enumerate(self.layers)}
        self.fwd = CapturingForward(
            layer_index,
            set(self.aux_layers) | set(self.qsa_layers) | set(self.gdn_layers),
        )
        self.embed = RowTable(language_model.model.embed_tokens)
        self.lm_head = RowTable(
            language_model.model.embed_tokens
            if language_model.args.tie_word_embeddings
            else language_model.lm_head
        )
        att = self.layers[self.qsa_layers[0]].self_attn
        self.compress_ratio = int(att.indexer.compress_ratio)
        self.block_topk = int(att.indexer.block_topk)
        self._blk: Dict[int, mx.array] = (
            {}
        )  # per QSA layer: cached normalized+roped block keys

    # ---------------- cache ----------------
    def make_cache(self):
        self._blk = {}
        return self.lm.make_cache()

    @staticmethod
    def _offset(cache) -> int:
        for c in cache:
            off = getattr(c, "offset", None)
            if isinstance(off, int):
                return off
        raise RuntimeError("cannot read the cache length")

    # ---------------- forwards ----------------
    def _positions(self, start: int, n: int) -> mx.array:
        """Text positions as mlx-vlm's own speculative verifier builds them (rope deltas, MRoPE)."""
        pos = (start + mx.arange(n, dtype=mx.int64))[None]
        deltas = getattr(self.lm, "_rope_deltas", None)
        if deltas is not None:
            pos = pos + deltas[:1].reshape(-1, 1).astype(mx.int64)
        cur = getattr(self.lm, "_position_ids", None)
        if cur is not None and cur.ndim == 3:
            pos = mx.broadcast_to(pos[None], (3, 1, n))
        return pos

    def forward(self, tokens: mx.array, cache, *, start: int) -> mx.array:
        """Run tokens [1, L] at positions start.. through the capturing forward; returns logits [1, L, V]."""
        out = self.fwd(
            self.lm,
            tokens,
            cache=cache,
            position_ids=self._positions(start, tokens.shape[1]),
        )
        return out.logits

    def prefill(
        self, prompt: Sequence[int], cache, *, chunk: int = 2048, tail: int = 3
    ) -> mx.array:
        """Prefill the prompt; returns last-position logits [V]. The final ``tail`` tokens go through
        the capturing forward so their target taps are available."""
        ids = list(int(t) for t in prompt)
        n = len(ids)
        head = max(0, n - tail)
        pos = 0
        while pos < head:
            end = min(head, pos + chunk)
            self.lm(mx.array([ids[pos:end]]), cache=cache)
            mx.eval([c.state for c in cache])
            pos = end
        logits = self.forward(mx.array([ids[head:]]), cache, start=head)
        self._taps = self._taps_from_block(n - head - 1, prev=None)
        return logits[0, -1]

    # ---------------- taps ----------------
    def _taps_from_block(self, row: int, prev: Optional[TargetTaps]) -> TargetTaps:
        cap, H = self.fwd.mixed, self.cfg.hidden_size
        h_prev = self.fwd.logits_hidden[0, row].reshape(H)
        aux = mx.stack([cap[l][0, row].reshape(H) for l in self.aux_layers])
        qsa_query = {l: cap[l][0, row].reshape(H) for l in self.qsa_layers}
        bnd_hist = {}
        for l in self.gdn_layers:
            rows = [cap[l][0, j].reshape(H) for j in range(max(0, row - 2), row + 1)]
            if len(rows) < 3 and prev is not None:
                rows = prev.bnd_hist[l][-(3 - len(rows)) :] + rows
            bnd_hist[l] = rows[-3:]
        return TargetTaps(
            h_prev=h_prev, aux=aux, qsa_query=qsa_query, bnd_hist=bnd_hist
        )

    def _block_keys(self, lid: int, cache_entry, n_blocks: int) -> mx.array:
        """Normalized, roped indexer block keys [n_blocks, 128] for complete blocks (cached)."""
        ind = self.layers[lid].self_attn.indexer
        have = self._blk.get(lid)
        h = 0 if have is None else have.shape[0]
        if h > n_blocks:
            have = have[:n_blocks]
            h = n_blocks
        if h < n_blocks:
            cr = self.compress_ratio
            raw = cache_entry.index_keys[0, h * cr : n_blocks * cr]  # [nb*cr, 128]
            pooled = mx.mean(
                raw.reshape(n_blocks - h, cr, -1).astype(mx.float32), axis=1
            ).astype(raw.dtype)
            pooled = ind.k_layernorm(pooled)[None, None]  # [1, 1, nb, 128]
            pos = (mx.arange(h, n_blocks, dtype=mx.int32) * cr)[None]
            pooled = ind._apply_rope(pooled, pos)[0, 0]
            have = pooled if have is None else mx.concatenate([have, pooled], axis=0)
        self._blk[lid] = have
        return have

    def _select_positions(
        self, lid: int, cache_entry, a: int, q_hidden: mx.array
    ) -> mx.array:
        """Positions (int32 [n]) the drafter attends to on this layer, for the query at a-1."""
        cfg = self.cfg
        if a <= cfg.k_sel:
            return mx.arange(a, dtype=mx.int32)
        ind = self.layers[lid].self_attn.indexer
        cr = self.compress_ratio
        n_blocks = a // cr
        bk = self._block_keys(lid, cache_entry, n_blocks)  # [nb, 128]
        qk = ind.index_qk_proj(q_hidden.reshape(1, 1, -1)).reshape(
            1, 1, ind.n_heads + ind.kv_heads, ind.head_dim
        )
        q = ind.q_layernorm(qk[:, :, : ind.n_heads]).transpose(
            0, 2, 1, 3
        )  # [1, nh, 1, 128]
        q = ind._apply_rope(q, mx.array([[a - 1]], dtype=mx.int32))
        sc = q.astype(mx.float32) @ bk.astype(mx.float32).T  # [1, nh, 1, nb]
        sc = mx.sum(mx.maximum(sc, 0), axis=1)[0, 0] / math.sqrt(ind.head_dim)  # [nb]
        kb = min(self.block_topk, n_blocks)
        order = mx.argsort(-sc)[:kb]  # descending score
        pos = (order[:, None] * cr + mx.arange(cr)[None]).reshape(-1).astype(mx.int32)
        tail_start = a - cfg.w_loc
        cap = cfg.k_sel - cfg.w_loc
        n = pos.size
        if n - cfg.w_loc >= cap:
            # At most w_loc of the n positions fall in the local tail, so the first `cap` others always
            # exist: same rows in the same order as a Python filter, without waiting for the GPU.
            rank = mx.arange(n, dtype=mx.int32)
            sparse = pos[mx.argsort(mx.where(pos < tail_start, rank, rank + n))[:cap]]
        else:
            sparse = mx.array(
                [p for p in pos.tolist() if p < tail_start][:cap], dtype=mx.int32
            )
        return mx.concatenate([sparse, mx.arange(tail_start, a, dtype=mx.int32)])

    def draft_inputs(self, cache, anc_tok: int, *, bucket: int = 0) -> DraftInputs:
        """``bucket`` > 0 pads the K/V rows to a multiple of it (with ``kv_len`` valid rows), so a
        compiled draft sees few distinct shapes."""
        cfg = self.cfg
        a = self._offset(cache)
        t = self._taps
        qsa_kv = []
        kv_len = None
        pad_to = 0
        if bucket and a <= cfg.k_sel:
            pad_to = min(-(-a // bucket) * bucket, cfg.k_sel)
            kv_len = mx.array(a, dtype=mx.int32)
        for lid in self.qsa_layers:
            ce = cache[lid]
            if pad_to:
                k, v = ce.keys[0, :, :pad_to], ce.values[0, :, :pad_to]
                if k.shape[1] < pad_to:
                    w = [(0, 0), (0, pad_to - k.shape[1]), (0, 0)]
                    k, v = mx.pad(k, w), mx.pad(v, w)
                qsa_kv.append((k, v))
                continue
            sel = self._select_positions(lid, ce, a, t.qsa_query[lid])
            k = ce.keys[0, :, :a][:, sel]  # [n_kv, n, hd]
            v = ce.values[0, :, :a][:, sel]
            qsa_kv.append((k, v))
        gdn_state = {l: cache[l][1][0] for l in self.gdn_layers}
        H = cfg.hidden_size
        bnd_x, bnd_valid = {}, None
        for l in self.gdn_layers:
            rows = t.bnd_hist[l]
            pad = 3 - len(rows)
            bnd_x[l] = mx.stack([mx.zeros((H,), dtype=rows[0].dtype)] * pad + rows)
            bnd_valid = [False] * pad + [True] * len(rows)
        return DraftInputs(
            anc_tok=int(anc_tok),
            anc_pos=a,
            valid=a > 0,
            h_prev=t.h_prev,
            aux_prev=t.aux,
            qsa_kv=qsa_kv,
            gdn_state=gdn_state,
            gdn_bnd_x=bnd_x,
            gdn_bnd_valid=tuple(
                bnd_valid if bnd_valid is not None else (True, True, True)
            ),
            kv_len=kv_len,
        )

    # ---------------- verify / commit ----------------
    def verify(self, block: Sequence[int], cache):
        """Run [anchor, d0..d6] as one block; returns (logits [L, V], transaction)."""
        a = self._offset(cache)
        txn = start_speculative_cache(cache, len(block))
        try:
            logits = self.forward(mx.array([list(block)]), cache, start=a)
        except BaseException:
            txn.abort()
            raise
        return logits[0], txn

    def commit(self, txn, accepted: int):
        """Keep the anchor plus ``accepted`` drafts; refresh taps from the last kept row."""
        txn.commit(int(accepted) + 1)
        self._taps = self._taps_from_block(int(accepted), prev=self._taps)

    def step(self, token: int, cache) -> mx.array:
        """Plain one-token decode through the same forward (baseline); returns logits [V]."""
        a = self._offset(cache)
        logits = self.forward(mx.array([[int(token)]]), cache, start=a)
        self._taps = self._taps_from_block(0, prev=self._taps)
        return logits[0, -1]
