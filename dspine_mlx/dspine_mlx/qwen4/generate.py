"""Draft-and-check generation for Qwen4-35B-A3B with the DSpine2 drafter (one request)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence

import mlx.core as mx

from .drafter import DraftOutput, DSpine2Drafter

if TYPE_CHECKING:  # needs mlx-vlm
    from .target import Qwen4Target


@dataclass
class GenStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    emitted: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    draft_s: float = 0.0
    copy_rounds: int = 0
    copy_accepted: int = 0
    accept_hist: List[int] = field(default_factory=list)

    @property
    def tokens_per_round(self) -> float:
        """Accepted drafts + bonus per check (the card's 'accepted per check' counts the bonus)."""
        return (self.accepted + self.rounds) / max(1, self.rounds)

    @property
    def decode_tps(self) -> float:
        return self.emitted / max(1e-9, self.decode_s)


def _target_probs(
    logits: mx.array, temperature: float, top_k: int, top_p: float, min_p: float
) -> mx.array:
    """Softmax with top-k / top-p / min-p. Tokens are ranked by probability, equal ones by id."""
    p = mx.softmax(logits.astype(mx.float32) / max(temperature, 1e-6), axis=-1)
    V = p.shape[-1]
    by_k, by_p = 0 < top_k < V, 0.0 < top_p < 1.0
    if by_k or by_p:
        order = mx.argsort(-p, axis=-1)
        sp = mx.take_along_axis(p, order, axis=-1)
        keep = mx.arange(V) < (top_k if by_k else V)
        if by_p:
            keep = keep & (mx.cumsum(sp, axis=-1) - sp < top_p)
        p = mx.put_along_axis(mx.zeros_like(p), order, mx.where(keep, sp, 0.0), axis=-1)
    if min_p > 0.0:
        p = mx.where(p >= min_p * mx.max(p, axis=-1, keepdims=True), p, 0.0)
    return p / mx.sum(p, axis=-1, keepdims=True)


def plain_generate(
    target: Qwen4Target,
    prompt: Sequence[int],
    max_new: int,
    *,
    eos: Sequence[int] = (),
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    key: Optional[mx.array] = None,
    stats: Optional[GenStats] = None,
) -> List[int]:
    if max_new <= 0:
        return []
    stats = stats if stats is not None else GenStats()
    cache = target.make_cache()
    t0 = time.perf_counter()
    logits = target.prefill(prompt, cache)
    key = key if key is not None else mx.random.key(0)

    def pick(lg):
        nonlocal key
        if temperature <= 1e-5:
            return int(mx.argmax(lg).item())
        key, sub = mx.random.split(key)
        p = _target_probs(lg, temperature, top_k, top_p, min_p)
        return int(mx.random.categorical(mx.log(mx.maximum(p, 1e-30)), key=sub).item())

    tok = pick(logits)
    stats.prefill_s = time.perf_counter() - t0
    out = [tok]
    t1 = time.perf_counter()
    while len(out) < max_new and tok not in eos:
        logits = target.step(tok, cache)
        tok = pick(logits)
        out.append(tok)
    stats.decode_s = time.perf_counter() - t1
    stats.emitted = len(out) - 1
    return out


def _emitted_prefix(tokens: List[int], room: int, eos: set[int]) -> List[int]:
    """Limit the round before committing its cache rows and counting accepted drafts."""
    tokens = tokens[:room]
    for i, token in enumerate(tokens):
        if token in eos:
            return tokens[: i + 1]
    return tokens


def dspine2_generate(
    target: Qwen4Target,
    drafter: DSpine2Drafter,
    prompt: Sequence[int],
    max_new: int,
    *,
    eos: Sequence[int] = (),
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    key: Optional[mx.array] = None,
    stats: Optional[GenStats] = None,
    on_tokens: Optional[Callable[[List[int]], None]] = None,
) -> List[int]:
    """Lossless speculative decoding: greedy prefix match, or standard rejection sampling against
    the drafter's own candidate distribution when temperature > 0.

    ``on_tokens`` receives the first token after prefill and then each verified output
    chunk, including EOS. Concatenating the chunks gives the returned list."""
    if max_new <= 0:
        return []
    stats = stats if stats is not None else GenStats()
    eos = set(int(e) for e in eos)
    cache = target.make_cache()
    t0 = time.perf_counter()
    logits = target.prefill(prompt, cache)
    key = key if key is not None else mx.random.key(0)
    stoch = temperature > 1e-5
    if not stoch:
        anchor = int(mx.argmax(logits).item())
    else:
        key, sub = mx.random.split(key)
        p0 = _target_probs(logits, temperature, top_k, top_p, min_p)
        anchor = int(
            mx.random.categorical(mx.log(mx.maximum(p0, 1e-30)), key=sub).item()
        )
    stats.prefill_s = time.perf_counter() - t0
    out = [anchor]
    if on_tokens is not None:
        on_tokens([anchor])
    t1 = time.perf_counter()
    B = drafter.cfg.num_proposals
    while len(out) < max_new and anchor not in eos:
        td = time.perf_counter()
        inp = target.draft_inputs(cache, anchor)
        if stoch:
            key, dkey, vkey = mx.random.split(key, 3)
        else:
            dkey = vkey = None
        d = drafter.draft(
            inp,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            key=dkey,
        )
        stats.draft_s += time.perf_counter() - td
        logits, txn = target.verify([anchor] + d.tokens, cache)
        if not stoch:
            tgt = mx.argmax(logits, axis=-1).tolist()
            k = 0
            while k < B and d.tokens[k] == tgt[k]:
                k += 1
            new = d.tokens[:k] + [tgt[k]]
        else:
            P = _target_probs(logits, temperature, top_k, top_p, min_p)  # [B+1, V]
            V = P.shape[-1]
            keys = mx.random.split(vkey, 2 * (B + 1))
            k = 0
            bonus = None
            while k < B:
                dt = d.tokens[k]
                q_row = (
                    mx.zeros((V,), dtype=mx.float32)
                    .at[d.cand_ids[k]]
                    .add(d.cand_probs[k].astype(mx.float32))
                )
                pq = float(P[k, dt].item())
                qq = float(q_row[dt].item())
                u = float(mx.random.uniform(key=keys[2 * k]).item())
                if qq > 0 and u < min(1.0, pq / qq):
                    k += 1
                    continue
                resid = mx.maximum(P[k] - q_row, 0.0)
                s = float(mx.sum(resid).item())
                dist = resid / s if s > 0 else P[k]
                bonus = int(
                    mx.random.categorical(
                        mx.log(mx.maximum(dist, 1e-30)), key=keys[2 * k + 1]
                    ).item()
                )
                break
            if bonus is None:
                bonus = int(
                    mx.random.categorical(
                        mx.log(mx.maximum(P[B], 1e-30)), key=keys[2 * B]
                    ).item()
                )
            new = d.tokens[:k] + [bonus]
        new = _emitted_prefix(new, max_new - len(out), eos)
        target.commit(txn, len(new) - 1)
        stats.rounds += 1
        stats.drafted += B
        stats.accepted += len(new) - 1
        stats.accept_hist.append(len(new) - 1)
        out.extend(new)
        if on_tokens is not None:
            on_tokens(new.copy())
        anchor = new[-1]
    mx.eval(cache[0].state if hasattr(cache[0], "state") else [])
    stats.decode_s = time.perf_counter() - t1
    stats.emitted = len(out) - 1
    return out


def plain_generate_fast(
    target,
    prompt: Sequence[int],
    max_new: int,
    *,
    eos: Sequence[int] = (),
    stats: Optional[GenStats] = None,
) -> List[int]:
    """Greedy one-token decoding with the next step queued while the GPU finishes the current one."""
    if max_new <= 0:
        return []
    stats = stats if stats is not None else GenStats()
    cache = target.make_cache()
    t0 = time.perf_counter()
    tok = mx.argmax(target.prefill(prompt, cache))
    out = [int(tok.item())]
    stats.prefill_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    nxt = None
    while len(out) < max_new and out[-1] not in eos:
        if nxt is None:
            nxt = mx.argmax(target.step(tok, cache))
            mx.async_eval(nxt)
        tok = nxt
        nxt = mx.argmax(target.step(tok, cache)) if len(out) + 1 < max_new else None
        if nxt is not None:
            mx.async_eval(nxt)
        out.append(int(tok.item()))
    stats.decode_s = time.perf_counter() - t1
    stats.emitted = len(out) - 1
    return out


def dspine2_generate_fast(
    target,
    drafter: DSpine2Drafter,
    prompt: Sequence[int],
    max_new: int,
    *,
    eos: Sequence[int] = (),
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    key: Optional[mx.array] = None,
    stats: Optional[GenStats] = None,
    bucket: int = 256,
    min_conf: float = 0.0,
    copy_rows: int = 0,
    on_tokens: Optional[Callable[[List[int]], None]] = None,
) -> List[int]:
    """Same method as :func:`dspine2_generate` with one CPU/GPU round trip per round: the check is
    queued behind the unfinished draft, and tokens are read once, after the check.
    ``on_tokens`` follows the same callback contract as the regular path.

    ``min_conf`` > 0 checks only the leading drafts whose running confidence (product of the drafter's
    top candidate probabilities) stays above it. Each position is kept or cut before its own token is
    looked at, so sampled output keeps the target's distribution. It costs one extra round trip.

    ``copy_rows`` > 0 proposes up to that many tokens copied from the context when the last 12 or more
    tokens already occurred earlier; the drafter is skipped for that round."""
    if max_new <= 0:
        return []
    stats = stats if stats is not None else GenStats()
    eos = set(int(e) for e in eos)
    cache = target.make_cache()
    stoch = temperature > 1e-5
    key = key if key is not None else mx.random.key(0)
    t0 = time.perf_counter()
    logits = target.prefill(prompt, cache)
    if stoch:
        key, sub = mx.random.split(key)
        anchor = int(
            mx.random.categorical(
                mx.log(
                    mx.maximum(
                        _target_probs(logits, temperature, top_k, top_p, min_p), 1e-30
                    )
                ),
                key=sub,
            ).item()
        )
    else:
        anchor = int(mx.argmax(logits).item())
    stats.prefill_s = time.perf_counter() - t0
    out = [anchor]
    if on_tokens is not None:
        on_tokens([anchor])
    B = drafter.cfg.num_proposals
    copier = None
    if copy_rows > 0:
        from omlx.patches.mlx_lm_mtp.context_copy import ContextCopy

        copier = ContextCopy(wide_window=copy_rows > 7, wide_after_one_window=True)
        copier.extend([int(x) for x in prompt], [anchor])
    t1 = time.perf_counter()
    while len(out) < max_new and anchor not in eos:
        td = time.perf_counter()
        dkey = ukey = rkey = None
        if stoch:
            key, dkey, ukey, rkey = mx.random.split(key, 4)
        copied = (
            copier.propose(min(copy_rows, max_new - len(out)))
            if copier is not None
            else []
        )
        if copied:
            m = len(copied)
            ids = mx.array(copied, dtype=mx.int32)
            d = DraftOutput(
                tokens=ids,
                cand_ids=ids[:, None],
                cand_probs=mx.ones((m, 1), dtype=mx.float32),
            )
        else:
            inp = target.draft_inputs(cache, anchor, bucket=bucket)
            d = drafter.draft_lazy(
                inp,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                key=dkey,
            )
            m = B
            if min_conf > 0:
                mx.eval(d.tokens, d.conf)
                m, c = 1, 1.0
                for i, x in enumerate(d.conf.tolist()):
                    c *= x
                    if i and c < min_conf:
                        break
                    m = i + 1
            else:
                mx.async_eval(d.tokens)
        stats.draft_s += (
            time.perf_counter() - td
        )  # graph time only; the GPU work overlaps the check
        dt_ = d.tokens
        block = mx.concatenate(
            [mx.array([anchor], dtype=mx.int32), dt_[:m].astype(mx.int32)]
        )
        logits, txn = target.verify(block, cache)
        if not stoch:
            tgt = mx.argmax(logits, axis=-1)
            mx.eval(dt_[:m], tgt)
            dt, tg = dt_[:m].tolist(), tgt.tolist()
            k = 0
            while k < m and dt[k] == tg[k]:
                k += 1
            new = dt[:k] + [tg[k]]
        else:
            P = _target_probs(logits, temperature, top_k, top_p, min_p)  # [B+1, V]
            Q = (
                mx.zeros_like(P[:m])
                .at[mx.arange(m)[:, None], d.cand_ids[:m]]
                .add(d.cand_probs[:m].astype(P.dtype))
            )
            ix = dt_[:m][:, None].astype(mx.int32)
            pq = mx.take_along_axis(P[:m], ix, axis=-1)[:, 0]
            qq = mx.take_along_axis(Q, ix, axis=-1)[:, 0]
            ok = mx.random.uniform(shape=(m,), key=ukey) * qq < pq
            resid = mx.maximum(P[:m] - Q, 0.0)
            resid = mx.where(mx.sum(resid, axis=-1, keepdims=True) > 0, resid, P[:m])
            bonus = mx.random.categorical(
                mx.log(mx.maximum(mx.concatenate([resid, P[m:]]), 1e-30)), key=rkey
            )
            mx.eval(dt_[:m], ok, bonus)
            dt, okl, bl = dt_[:m].tolist(), ok.tolist(), bonus.tolist()
            k = 0
            while k < m and okl[k]:
                k += 1
            new = dt[:k] + [bl[k]]
        new = _emitted_prefix(new, max_new - len(out), eos)
        target.commit(txn, len(new) - 1)
        if copied:
            copier.observe(len(new) - 1, m)
            stats.copy_rounds += 1
            stats.copy_accepted += len(new) - 1
        if copier is not None:
            copier.extend(copier._ids, new)
        stats.rounds += 1
        stats.drafted += m
        stats.accepted += len(new) - 1
        stats.accept_hist.append(len(new) - 1)
        out.extend(new)
        if on_tokens is not None:
            on_tokens(new.copy())
        anchor = new[-1]
    stats.decode_s = time.perf_counter() - t1
    stats.emitted = len(out) - 1
    return out
