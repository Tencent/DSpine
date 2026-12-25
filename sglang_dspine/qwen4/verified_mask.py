"""Report the target support used by Qwen4 rejection sampling."""

import torch
from sglang.srt.layers.logits_processor import SamplingMaskOutput, SamplingMaskStatus


class VerifiedMask:
    """Keep only requested rows and never reconstruct support from a strict K.

    FlashInfer can keep more than K entries at a tie, including a nominal
    K=1 row in a mixed batch. The transport limit is the server's mask cap.
    """

    def __init__(self, info, cap):
        self.indices = info.sampling_mask_batch_indices
        self.support_indices = info.sampling_support_logprobs_capture_indices
        self.cap = cap
        self.steps = []

    def record(self, probabilities):
        p = probabilities.index_select(0, self.indices)
        lengths = (p > 0).sum(-1, dtype=torch.int32)
        scores, ids = p.topk(min(self.cap, p.size(-1)), dim=-1)
        self.steps.append((scores, ids.int(), lengths))

    def build_output(self, *, out_tokens, commit_lens, group=None):
        scores, ids, lengths = (torch.stack(x, 1) for x in zip(*self.steps))
        tokens = out_tokens.index_select(0, self.indices)
        selected = torch.where(ids == tokens.unsqueeze(-1), scores, 0.0).sum(-1).log()
        status = torch.where(
            lengths > self.cap,
            int(SamplingMaskStatus.OVERFLOW),
            torch.where(
                torch.isfinite(selected),
                int(SamplingMaskStatus.OK),
                int(SamplingMaskStatus.INVALID),
            ),
        ).to(torch.int8)
        lengths.clamp_max_(self.cap)
        support = None
        if self.support_indices is not None:
            support = scores.index_select(0, self.support_indices).log()
        if group is not None:
            # Commit and the reported behavior policy must have the same owner.
            for tensor in (ids, lengths, selected, status, support):
                if tensor is not None and tensor.numel():
                    group.broadcast(tensor, src=0)
        return SamplingMaskOutput(
            token_ids=ids,
            lengths=lengths,
            selected_logprobs=selected,
            support_logprobs=support,
            statuses=status,
            num_accept_tokens=commit_lens.index_select(0, self.indices),
        )
