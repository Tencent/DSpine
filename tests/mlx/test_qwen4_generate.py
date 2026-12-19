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
