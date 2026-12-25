"""Check Qwen4 verify weights against the unseeded SGLang PyTorch sampler."""

from unittest.mock import patch

import pytest
import torch

from sglang_dspine.qwen4.torch_filter import dense_torch, torch_support


def test_pytorch_boundary_equality():
    # At rank two the preceding mass is exactly 0.5. PyTorch keeps this
    # token, then drops rank three by K. All three satisfy min_p=1.
    x = torch.zeros(1, 4)
    t, k, p, m = torch.ones(1), torch.tensor([3]), torch.tensor([0.5]), torch.ones(1)
    ids, weights = torch_support(x, t, k, p, m, max_top_k=3)
    assert torch.equal(ids, x.topk(3, dim=-1).indices)
    assert torch.equal(weights, torch.full((1, 3), 0.25))
    expected = torch.zeros_like(x).scatter_(1, ids, 1.0 / 3.0)
    assert torch.equal(dense_torch(x, t, k, p, m, max_top_k=3), expected)


@pytest.mark.parametrize("max_top_k", [2, 5, None])
def test_probability_ties_in_mixed_batch(max_top_k):
    # Distinct logits can become equal probabilities. A mixed K=1 row
    # follows PyTorch's actual batch sort, including at an unstable tie.
    x = torch.zeros(2, 128)
    x[:, 0] = 1e-9
    t = torch.ones(2)
    k = torch.tensor([1, max_top_k or 1 << 30])
    p = torch.ones(2)
    m = torch.zeros(2)
    probs = x.softmax(-1)
    assert probs[0].unique().numel() == 1
    if max_top_k is not None:
        order = probs.topk(max_top_k, dim=-1).indices
    else:
        order = probs.sort(dim=-1, descending=True).indices
    out = dense_torch(x, t, k, p, m, max_top_k=max_top_k)
    assert out[0, order[0, 0]] == 1.0
    assert torch.equal(out[1].nonzero().flatten(), order[1].sort().values)


@pytest.mark.parametrize("temperature", [1e-6, 5e-6])
def test_low_temperature_min_p_and_mask(temperature):
    # SGLang normalizes temperatures strictly below 1e-6 to greedy.
    x = torch.tensor([[0.0, -1.5, -3.0, -torch.inf]]) * temperature
    t = torch.tensor([temperature])
    k = torch.tensor([3])
    p = torch.ones(1)
    m = torch.tensor([0.2])
    out = dense_torch(x, t, k, p, m, max_top_k=3)
    expected = torch.zeros_like(x)
    expected[:, :2] = torch.tensor([[0.0, -1.5]]).softmax(-1)
    torch.testing.assert_close(out, expected)


def test_simple_sampling_preserves_target_storage():
    x = torch.tensor([[0.0, 2.0, -torch.inf], [-torch.inf, -torch.inf, -torch.inf]])
    saved = x.clone()
    t = torch.tensor([0.5, 1.0])
    k = torch.full((2,), 1 << 30)
    out = dense_torch(
        x, t, k, torch.ones(2), torch.zeros(2), max_top_k=None, simple=True
    )
    assert torch.equal(x, saved)
    torch.testing.assert_close(out[0], (x[0] / 0.5).softmax(-1))
    torch.testing.assert_close(out[1], torch.full((3,), 1 / 3))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda, reason="Requires CUDA"
)
@pytest.mark.parametrize("max_top_k", [20, 65, None])
@torch.inference_mode()
def test_cuda_matches_native_pytorch_before_multinomial(max_top_k):
    from sglang.kernels.ops.sampling import softmax
    from sglang.srt.layers.sampler import top_k_top_p_min_p_sampling_from_probs_torch

    # Use the real token count and stride of one sliced verification step.
    blocks = torch.full((4, 8, 248320), -torch.inf, device="cuda")
    x = blocks[:, 3, :]
    x[0, :96] = 0.0
    x[0, 1] = 1e-9
    x[1, :96] = 1.0
    x[2, :96] = torch.arange(96, device=x.device) * -1.0e-6
    x[3, :96] = torch.arange(96, device=x.device) * -0.1
    saved = x.clone()
    t = x.new_tensor([1.0, 0.6, 5e-6, 0.6])
    k = x.new_tensor([1, 3, 8, max_top_k or 1 << 30], dtype=torch.int32)
    p = x.new_tensor([1.0, 1.0, 0.9, 0.95])
    m = x.new_tensor([0.0, 0.0, 0.3, 0.1])
    probs = x.clone()
    softmax(probs, t[:, None], out=probs)

    # Requesting filtered weights from SGLang forces a full sort. Capture
    # the actual multinomial input instead and return every column, so the
    # native gather exposes the token-ID permutation for bounded K too.
    def all_columns(weights, num_samples):
        assert num_samples == 1
        return torch.arange(weights.shape[1], device=x.device).expand_as(weights)

    with patch.object(torch, "multinomial", side_effect=all_columns) as draw:
        order = top_k_top_p_min_p_sampling_from_probs_torch(
            probs,
            k,
            p,
            m,
            need_min_p_sampling=True,
            sampling_seed=None,
            positions=torch.zeros_like(k),
            max_top_k=max_top_k,
        )
    reference = draw.call_args.args[0]
    ids, weights = torch_support(x, t, k, p, m, max_top_k=max_top_k)
    assert torch.equal(ids, order.long().view_as(ids))
    assert torch.equal(weights, reference)
    assert torch.equal(x, saved)
