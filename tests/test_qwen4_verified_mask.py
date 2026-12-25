"""Verify target masks on ties and rejection, including partial mask capture."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.logits_processor import SamplingMaskStatus

from sglang_dspine.qwen4.verified_mask import VerifiedMask


def _info(device="cpu"):
    return SimpleNamespace(
        sampling_mask_batch_indices=torch.tensor([0, 2], device=device),
        sampling_support_logprobs_capture_indices=torch.tensor([0], device=device),
    )


def test_packed_rows_and_overflow():
    mask = VerifiedMask(_info(), 2)
    mask.record(torch.tensor([[0.25, 0.75, 0], [1, 0, 0], [0.3, 0.4, 0.3]]))
    mask.record(torch.tensor([[0, 0, 1.0], [1, 0, 0], [1.0, 0, 0]]))
    result = mask.build_output(
        out_tokens=torch.tensor([[0, 2], [0, 0], [2, 1]]),
        commit_lens=torch.tensor([2, 1, 1]),
    )
    assert result.num_accept_tokens.tolist() == [2, 1]
    assert result.lengths.tolist() == [[2, 1], [2, 1]]
    assert result.statuses.tolist() == [
        [SamplingMaskStatus.OK, SamplingMaskStatus.OK],
        [SamplingMaskStatus.OVERFLOW, SamplingMaskStatus.INVALID],
    ]
    torch.testing.assert_close(
        result.support_logprobs.exp(), torch.tensor([[[0.75, 0.25], [1, 0]]])
    )
    torch.testing.assert_close(
        result.selected_logprobs[0].exp(), torch.tensor([0.25, 1.0])
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA required"
)
@pytest.mark.parametrize("use_torch", [False, True])
@torch.inference_mode()
def test_behavior_support_is_not_the_residual(use_torch):
    from sglang_dspine.qwen4.tail_and_commit import lossless_sparse_rejection_sample

    dev = "cuda"
    batch, width, vocab = 3, 8, 248320
    logits = torch.full((batch * width, vocab), -torch.inf, device=dev)
    logits[:, :4] = 0.0
    # The K=1 tie has four positive entries under native joint filtering.
    # Row 2 proposes token zero, forcing rejection even though p(0) > 0.
    k = torch.tensor([1, 20, 4], device=dev, dtype=torch.int32)
    p = torch.ones(batch, device=dev)
    draft = torch.tensor([6, 6, 0], device=dev)
    mask = VerifiedMask(_info(dev), 8)
    for coin in (0.1, 0.9):
        mask.steps.clear()
        lens, bonus = lossless_sparse_rejection_sample(
            candidates=draft[:, None].expand(-1, width),
            target_logits=logits,
            cand_ids=draft[:, None, None].expand(-1, 7, 1),
            q_cand=torch.ones((batch, 7, 1), device=dev),
            temps=p,
            top_ks=k,
            top_ps=p,
            min_ps=p * 0,
            is_greedy=torch.zeros(batch, device=dev, dtype=torch.bool),
            max_req_top_k=-1,
            stage1_vals_buf=p[:0],
            stage1_ids_buf=k[:0],
            _joint=not use_torch,
            _torch_backend=use_torch,
            _need_min_p=False,
            _mask_capture=mask,
            _coins=(p[:, None].expand(-1, 7) * 0.75, p[:, None] * coin),
        )
        assert (lens == 0).all() and bonus[2].item() != 0
        output = mask.build_output(
            out_tokens=bonus[:, None].expand(-1, 8),
            commit_lens=lens + 1,
        )
        assert (output.statuses == SamplingMaskStatus.OK).all()
        assert output.lengths[:, 0].tolist() == [1 if use_torch else 4, 4]
        assert sorted(output.token_ids[1, 0, :4].tolist()) == [0, 1, 2, 3]
        assert output.selected_logprobs[1, 0].exp().item() == pytest.approx(0.25)
        assert output.selected_logprobs[0, 0].exp().item() == pytest.approx(
            1.0 if use_torch else 0.25
        )
        assert output.support_logprobs[0, 0].exp().sum().item() == pytest.approx(1.0)
