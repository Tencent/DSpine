"""``dspine2-generate``: one answer from the command line."""

from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stdout, suppress


def parser() -> argparse.ArgumentParser:
    from .loader import DRAFTER

    ap = argparse.ArgumentParser(prog="dspine2-generate", description=__doc__)
    ap.add_argument(
        "--prompt", required=True, help="the question, or @file to read it from a file"
    )
    ap.add_argument(
        "--target",
        required=True,
        help="an MLX build of Qwen4-35B-A3B: a folder or a Hugging Face id",
    )
    ap.add_argument("--drafter", default=DRAFTER)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument(
        "--stream",
        action="store_true",
        help="flush the answer as it is verified and send diagnostics to stderr",
    )
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--draft-bits",
        type=int,
        default=4,
        choices=[0, 4, 8],
        help="0 keeps the drafter in bf16",
    )
    ap.add_argument(
        "--min-conf",
        type=float,
        default=0.4,
        help="with --engine omlx: check only drafts above this running confidence",
    )
    ap.add_argument(
        "--copy-rows",
        type=int,
        default=0,
        help="with --engine omlx: copy up to N repeated tokens from the context (7 suits code edits)",
    )
    ap.add_argument(
        "--engine",
        choices=["omlx", "mlx-vlm"],
        help="default: omlx when oMLX 0.8.7 is installed, otherwise mlx-vlm",
    )
    ap.add_argument(
        "--baseline",
        action="store_true",
        help="also time plain greedy decoding and compare the tokens",
    )
    ap.add_argument("--memory-limit-gb", type=float, default=80.0)
    ap.add_argument("--cache-limit-gb", type=float, default=2.0)
    return ap


def _write_stream(text: str) -> None:
    try:
        print(text, end="", flush=True)
    except BrokenPipeError:
        # Stop decoding when the reader exits. Avoid another flush at shutdown.
        with suppress(BrokenPipeError):
            sys.stdout.close()
        raise SystemExit(1) from None


def main() -> None:
    ap = parser()
    a = ap.parse_args()
    from .loader import default_engine

    a.engine = a.engine or default_engine()
    if a.baseline and a.temperature > 0:
        ap.error("--baseline compares greedy output; use it with --temperature 0")
    if a.copy_rows and a.engine != "omlx":
        ap.error("--copy-rows needs --engine omlx")
    import mlx.core as mx

    from .loader import encode_chat, load_pair

    mx.set_memory_limit(int(a.memory_limit_gb * 2**30))
    mx.set_cache_limit(int(a.cache_limit_gb * 2**30))
    text = (
        open(a.prompt[1:], encoding="utf-8").read()
        if a.prompt.startswith("@")
        else a.prompt
    )
    report = sys.stderr if a.stream else sys.stdout
    # Optional oMLX patches can print diagnostics during loading.
    with redirect_stdout(report):
        p = load_pair(a.target, a.drafter, engine=a.engine, bits=a.draft_bits)
    from . import generate as g

    fast = a.engine == "omlx"
    draft = g.dspine2_generate_fast if fast else g.dspine2_generate
    plain = g.plain_generate_fast if fast else g.plain_generate
    extra = dict(min_conf=a.min_conf, copy_rows=a.copy_rows) if fast else {}
    ids = encode_chat(p.tokenizer, text, a.thinking)
    warm = encode_chat(p.tokenizer, "Hello!", a.thinking)
    draft(p.target, p.drafter, warm, 16, eos=p.eos, **extra)
    if a.stream:
        decoder = p.processor.detokenizer
        decoder.reset()
        written = 0

        def emit(tokens):
            nonlocal written
            for token in tokens:
                if token not in p.eos:
                    decoder.add_token(token)
            if text := decoder.last_segment:
                _write_stream(text)
                written += len(text)

        extra["on_tokens"] = emit

    st = g.GenStats()
    out = draft(
        p.target,
        p.drafter,
        ids,
        a.max_tokens,
        eos=p.eos,
        temperature=a.temperature,
        top_k=a.top_k,
        top_p=a.top_p,
        min_p=a.min_p,
        key=mx.random.key(a.seed),
        stats=st,
        **extra,
    )
    if a.stream:
        decoder.finalize()
        # The fallback decoder can withhold a segment ending in U+FFFD
        # even after finalize(). Its full text includes that pending suffix.
        _write_stream(decoder.text[written:] + "\n")
    else:
        print(p.tokenizer.decode([t for t in out if t not in p.eos]))
    print(
        f"\n[dspine2] engine {a.engine}, {len(out)} tokens, {st.decode_tps:.1f} tok/s, {st.tokens_per_round:.2f} tokens per check, "
        f"prompt {len(ids)} tokens in {st.prefill_s:.2f} s, peak {mx.get_peak_memory() / 1e9:.1f} GB",
        file=report,
    )
    if a.baseline:
        plain(p.target, warm, 8, eos=p.eos)
        sp = g.GenStats()
        ref = plain(p.target, ids, a.max_tokens, eos=p.eos, stats=sp)
        print(
            f"[plain]   {sp.decode_tps:.1f} tok/s; DSpine2 is {st.decode_tps / max(sp.decode_tps, 1e-9):.2f}x, "
            f"tokens {'identical' if ref == out else 'differ'}",
            file=report,
        )


if __name__ == "__main__":
    main()
