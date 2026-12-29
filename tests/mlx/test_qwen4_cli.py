import os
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


class BufferedDecoder:
    """The mlx-vlm fallback withholds a whole segment ending in U+FFFD."""

    def reset(self):
        self.data = bytearray()
        self.offset = 0

    def add_token(self, token):
        self.data.append(token)

    def finalize(self):
        self.text = self.data.decode(errors="replace")

    @property
    def last_segment(self):
        text = self.data.decode(errors="replace")
        if text.endswith("\ufffd"):
            return ""
        segment = text[self.offset :]
        self.offset = len(text)
        return segment


@pytest.mark.parametrize("engine", ["omlx", "mlx-vlm"])
@pytest.mark.parametrize("stream,cut", [(False, False), (True, False), (True, True)])
def test_cli_streams_only_the_answer(monkeypatch, capsys, engine, stream, cut):
    tokenizer = ByteTokenizer()
    decoder = BufferedDecoder() if cut else NaiveStreamingDetokenizer(tokenizer)
    # Reject each draft to split 中 across callbacks, or accept a single
    # chunk containing BC and the first byte of a truncated character.
    data = b"ABC\xe4" if cut else "A中".encode()
    target = FakeTarget()
    target.V = 256
    sequence = list(data) + [0]
    target.table = mx.repeat(mx.eye(256)[mx.array(sequence)], 256, axis=0)

    def load(*args, **kwargs):
        print("load diagnostic")
        return SimpleNamespace(
            target=target,
            drafter=FakeDrafter(target, lambda _: not cut),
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
    if cut:
        args.extend(["--max-tokens", str(len(data))])
    monkeypatch.setattr(sys, "argv", args + (["--stream"] if stream else []))
    cli.main()
    out, err = capsys.readouterr()
    if stream:
        assert out == tokenizer.decode(data) + "\n"
    else:
        assert out.startswith("load diagnostic\nA中\n")
        assert err == ""
    report = err if stream else out
    assert "load diagnostic" in report
    assert "[dspine2]" in report
    assert "[plain]" in report and "tokens identical" in report


def test_stream_stops_on_closed_pipe(monkeypatch):
    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, "w") as pipe, monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", pipe)
        with pytest.raises(SystemExit) as error:
            cli._write_stream("chunk")
        assert error.value.code == 1
        assert pipe.closed
