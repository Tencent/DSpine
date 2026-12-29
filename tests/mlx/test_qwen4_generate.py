import subprocess
import sys

import mlx.core as mx
import pytest
from tiny_qwen4 import FakeDrafter, FakeTarget

from dspine_mlx.qwen4 import generate as g

PROMPT = [1, 2, 3]


@pytest.mark.parametrize(
    "wrong", [lambda n: False, lambda n: True, lambda n: n % 4 == 0]
)
@pytest.mark.parametrize(
    "fn,kw",
    [
        (g.dspine2_generate, {}),
        (g.dspine2_generate_fast, {}),
        (g.dspine2_generate_fast, {"min_conf": 0.7}),
    ],
)
def test_greedy_equals_plain(fn, kw, wrong):
    t = FakeTarget()
    ref = g.plain_generate(t, PROMPT, 60)
    assert g.plain_generate_fast(t, PROMPT, 60) == ref
    st = g.GenStats()
    assert fn(t, FakeDrafter(t, wrong), PROMPT, 60, stats=st, **kw) == ref
    assert st.emitted == 59 and 1 <= st.tokens_per_round <= 8


@pytest.mark.parametrize("fn", [g.dspine2_generate, g.dspine2_generate_fast])
@pytest.mark.parametrize(
    "limit,stop", [(1, None), (2, None), (10, None), (12, 0), (12, 2)]
)
def test_stream_matches_output_at_budget_and_eos(fn, limit, stop):
    target = FakeTarget()
    ref = g.plain_generate(target, PROMPT, limit)
    eos = [] if stop is None else [ref[stop]]
    stats = g.GenStats()
    streamed = []

    def emit(chunk):
        streamed.extend(chunk)
        # Only the last emitted token remains to be fed as the next anchor.
        assert target.n == len(PROMPT) + len(streamed) - 1
        chunk.clear()

    out = fn(
        target,
        FakeDrafter(target, lambda _: False),
        PROMPT,
        limit,
        eos=eos,
        stats=stats,
        on_tokens=emit,
    )
    assert streamed == out == (ref[: ref.index(eos[0]) + 1] if eos else ref)
    assert stats.accepted == sum(stats.accept_hist)
    assert stats.accepted + stats.rounds == stats.emitted == len(out) - 1


def test_zero_budget_does_not_stream_the_prefill_token():
    t = FakeTarget()
    chunks = []
    for fn in (g.dspine2_generate, g.dspine2_generate_fast):
        assert fn(t, FakeDrafter(t), PROMPT, 0, on_tokens=chunks.extend) == []
    assert chunks == []
    assert g.plain_generate(t, PROMPT, 0) == []
    assert g.plain_generate_fast(t, PROMPT, 0) == []


def test_stops_at_eos():
    t = FakeTarget()
    ref = g.plain_generate(t, PROMPT, 60)
    eos = ref[17]
    want = ref[: ref.index(eos) + 1]
    for fn in (g.dspine2_generate, g.dspine2_generate_fast):
        assert fn(t, FakeDrafter(t), PROMPT, 60, eos=[eos]) == want


def test_sampling_keeps_the_target_distribution():
    """First drafted position, over many seeds, against the target's own probabilities."""
    t = FakeTarget()
    n, hits = 1500, mx.zeros((t.V, t.V))
    for s in range(n):
        o = g.dspine2_generate_fast(
            t, FakeDrafter(t), PROMPT, 3, temperature=1.0, key=mx.random.key(s)
        )
        hits = hits.at[o[0], o[1]].add(1)
    p0 = mx.softmax(t.table[PROMPT[-1] + t.V * 2])
    joint = p0[:, None] * mx.softmax(t.table[mx.arange(t.V) + t.V * 3], axis=-1)
    tv = 0.5 * mx.abs(hits.sum(0) / n - joint.sum(0)).sum().item()
    assert tv < 0.07


def test_top_k_and_top_p_keep_no_extra_tied_tokens():
    p = [0.1, 0.2, 0.2, 0.05, 0.2, 0.05, 0.1, 0.1]
    lg = mx.log(mx.array([p, p[::-1]]))

    def kept(x, k=0, top_p=1.0):
        out = g._target_probs(x, 1.0, k, top_p, 0.0)
        assert mx.allclose(out.sum(-1), mx.ones(out.shape[:-1])).item()
        return [
            [i for i, v in enumerate(r) if v > 0] for r in mx.atleast_2d(out).tolist()
        ]

    # three tokens share the top probability: the lower ids stay
    assert kept(lg, k=2) == [[1, 2], [3, 5]]
    assert kept(lg, k=4) == [[0, 1, 2, 4], [0, 3, 5, 6]]
    assert kept(lg[0], k=2) == [[1, 2]]
    assert kept(lg, top_p=0.3) == [[1, 2], [3, 5]]
    assert kept(lg, k=1, top_p=0.3) == [[1], [3]]
    assert kept(mx.zeros((1, 5000)), k=20) == [list(range(20))]


def test_runs_without_mlx_vlm():
    code = "import sys; sys.modules['mlx_vlm'] = None; import dspine_mlx.qwen4.generate"
    subprocess.run([sys.executable, "-c", code], check=True)
