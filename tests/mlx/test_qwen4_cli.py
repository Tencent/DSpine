import sys
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer
from tiny_qwen4 import FakeDrafter, FakeTarget

from dspine_mlx.qwen4 import cli, loader


class ByteTokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, tokens):
        return bytes(tokens).decode(errors="replace")


@pytest.mark.parametrize("engine", ["omlx", "mlx-vlm"])
@pytest.mark.parametrize("stream", [True, False])
def test_cli_streams_only_the_answer(monkeypatch, capsys, engine, stream):
    tokenizer = ByteTokenizer()
    decoder = NaiveStreamingDetokenizer(tokenizer)
    # Output A, the three bytes of 中, then EOS. Reject every draft so
    # each byte arrives in a separate callback.
    target = FakeTarget()
    target.V = 256
    sequence = list("A中".encode()) + [0]
    target.table = mx.repeat(mx.eye(256)[mx.array(sequence)], 256, axis=0)

    def load(*args, **kwargs):
        print("load diagnostic")
        return SimpleNamespace(
            target=target,
            drafter=FakeDrafter(target, lambda _: True),
            tokenizer=tokenizer,
            processor=SimpleNamespace(detokenizer=decoder),
            eos={0},
        )

    monkeypatch.setattr(loader, "load_pair", load)
    monkeypatch.setattr(loader, "encode_chat", lambda *args: [1])
    monkeypatch.setattr(mx, "set_memory_limit", lambda *_: None)
    monkeypatch.setattr(mx, "set_cache_limit", lambda *_: None)
    args = [
        "dspine2-generate",
        "--target",
        "mock",
        "--prompt",
        "test",
        "--engine",
        engine,
        "--baseline",
    ]
    monkeypatch.setattr(sys, "argv", args + (["--stream"] if stream else []))
    cli.main()
    out, err = capsys.readouterr()
    if stream:
        assert out == "A中\n"
    else:
        assert out.startswith("load diagnostic\nA中\n")
        assert err == ""
    report = err if stream else out
    assert "load diagnostic" in report
    assert "[dspine2]" in report
    assert "[plain]" in report and "tokens identical" in report
