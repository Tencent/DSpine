"""Verification weights for SGLang's unseeded PyTorch sampling backend."""

from __future__ import annotations

import torch


def native_probabilities(logits: torch.Tensor, temps: torch.Tensor) -> torch.Tensor:
    # Verification steps may be strided views of [batch, block, vocab].
    # The native sampler overwrites its input. Keep target logits intact for
    # returned logprobs, and give the CUDA kernel its usual contiguous rows.
    probs = torch.nan_to_num(
        logits.float(), nan=-torch.inf, posinf=1.0e30, neginf=-torch.inf
    ).contiguous()
    # Follow the plugin's dense joint fallback for a fully masked row.
    probs.masked_fill_(probs.amax(-1, keepdim=True) == -torch.inf, 0.0)
    temperatures = temps.reshape(-1, 1).contiguous()
    if probs.is_cuda:
        from sglang.kernels.ops.sampling import softmax

        softmax(probs, temperatures, out=probs)
        return probs
    return torch.softmax(probs / temperatures, dim=-1)


def torch_support(
    logits: torch.Tensor,
    temps: torch.Tensor,
    ks: torch.Tensor,
    ps: torch.Tensor,
    ms: torch.Tensor,
    *,
    max_top_k: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return token IDs and unnormalized SGLang weights for one verify step.

    Use the original SamplingBatchInfo.max_top_k. Pass None for a batch
    returning a sampling mask. Both the sort algorithm and the batch-wide K
    affect which tokens survive a tie. Match the sampler on probabilities,
    including distinct logits that round to the same softmax value.
    """
    probs = native_probabilities(logits, temps)
    vocab = probs.shape[-1]
    if max_top_k is not None and 0 < max_top_k < vocab:
        weights, ids = probs.topk(max_top_k, dim=-1, sorted=True)
    else:
        weights, ids = probs.sort(dim=-1, descending=True)
    ranks = torch.arange(weights.shape[-1], device=weights.device)
    limits = torch.where(ks > 0, ks, vocab).reshape(-1, 1)
    # SGLang computes the inclusive sum *before* masking and keeps rows
    # at exact top-p and min-p equality. A shifted cumsum rounds differently.
    remove = ranks >= limits
    remove |= weights.cumsum(-1) - weights > ps.reshape(-1, 1)
    remove |= weights < weights[:, :1] * ms.reshape(-1, 1)
    weights.masked_fill_(remove, 0.0)
    return ids, weights


def dense_torch(
    logits: torch.Tensor,
    temps: torch.Tensor,
    ks: torch.Tensor,
    ps: torch.Tensor,
    ms: torch.Tensor,
    *,
    max_top_k: int | None,
    simple: bool = False,
) -> torch.Tensor:
    """Return the normalized target distribution in vocabulary order.

    Inputs use SGLang's normalized temperature and K. Entirely greedy batches
    use the worker's argmax path. In a mixed batch the native PyTorch sampler
    applies K=1 using the same probability ordering as the stochastic rows.
    """
    if simple:
        return native_probabilities(logits, temps)
    ids, weights = torch_support(logits, temps, ks, ps, ms, max_top_k=max_top_k)
    weights.div_(weights.sum(dim=-1, keepdim=True))
    result = weights.new_zeros(logits.shape)
    return result.scatter_(1, ids, weights)
