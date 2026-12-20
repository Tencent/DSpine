"""Replay the Qwen4 rejection sampler for bounded top-k.

Scope: TP1, standard stochastic rows, real batch sizes 1..8. A graph owns its
inputs and outputs; no references to request or KV state outlive a call.
"""

from __future__ import annotations

import logging

import torch

from sglang_dspine.qwen4.tail_and_commit import lossless_sparse_rejection_sample

logger = logging.getLogger(__name__)
_FIELDS = (
    "candidates",
    "target_logits",
    "cand_ids",
    "q_cand",
    "temps",
    "top_ks",
    "top_ps",
    "is_greedy",
    "min_ps",
)


class _Replay:
    def __init__(self, inputs):
        self.inputs = {
            k: torch.empty_like(inputs[k], memory_format=torch.contiguous_format)
            for k in _FIELDS
        }
        self.stage(inputs)
        bs, width = inputs["candidates"].shape
        dev = inputs["target_logits"].device
        # The two RNG draws are outside capture and use the original draw shapes.
        self.accept_coins = torch.full(
            (bs, width - 1), 0.5, device=dev, dtype=torch.float32
        )
        self.bonus_coins = torch.full((bs, 1), 0.5, device=dev, dtype=torch.float32)
        self.covered = torch.zeros((), device=dev, dtype=torch.bool)
        self.graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        # A zero-sized scratch buffer lets the sampler allocate its own
        # stage-1 workspace from the graph pool, independent of the draft.
        vals = torch.empty(0, device=dev, dtype=torch.float32)
        ids = torch.empty(0, device=dev, dtype=torch.int32)

        # All top_k in 1..64 give exactly the same K_t=64 in the original.
        # The per-row values are read from the actual GPU input.
        def call(graph):
            return lossless_sparse_rejection_sample(
                **self.inputs,
                stage1_vals_buf=vals,
                stage1_ids_buf=ids,
                max_req_top_k=64,
                _coins=(self.accept_coins, self.bonus_coins),
                _graph=graph,
                _covered_out=self.covered,
            )

        with torch.cuda.stream(s):
            call(None)  # input-dependent upstream warmup, using dummy coins
            # Warm up stable sort even if the input takes the certified path.
            dummy = self.inputs["target_logits"].view(bs, width, -1)[:, 0, :]
            dummy.sort(dim=-1, descending=True, stable=True)
            s.synchronize()
            with torch.cuda.graph(self.graph, stream=s):
                self.result = call(self.graph)
        torch.cuda.current_stream(dev).wait_stream(s)
        logger.info(
            "Exact rejection graph ready bs=%s dtype=%s",
            bs,
            inputs["target_logits"].dtype,
        )

    def stage(self, inputs):
        for k, t in self.inputs.items():
            t.copy_(inputs[k])

    def run(self, inputs):
        self.stage(inputs)
        self.accept_coins.uniform_(generator=inputs.get("rng"))
        self.bonus_coins.uniform_(generator=inputs.get("rng"))
        self.graph.replay()
        # Consumers can retain the results beyond the next replay.
        return tuple(t.clone() for t in self.result)


class ExactSampler:
    """Per-worker graph cache. Call only when all requests use bounded top-k."""

    def __init__(self):
        self.cache = {}
        self.disabled = False

    def __call__(self, **args):
        x = args["target_logits"]
        bs, width = args["candidates"].shape
        if self.disabled or not (
            x.is_cuda
            and torch.version.cuda
            and 1 <= bs <= 8
            and width == 8
            and x.shape == (8 * bs, 248320)
            and x.dtype in (torch.bfloat16, torch.float32)
            and args["cand_ids"].shape == (bs, 7, 1024)
            and 0 < args["max_req_top_k"] <= 64
            and args["min_ps"] is not None
            and hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node")
            and hasattr(torch.cuda.CUDAGraph, "end_capture_to_conditional_node")
            and not torch.cuda.is_current_stream_capturing()
        ):
            return lossless_sparse_rejection_sample(**args)
        key = (
            x.device,
            torch.cuda.current_stream(x.device).cuda_stream,
            tuple((args[k].shape, args[k].dtype) for k in _FIELDS),
        )
        obj = self.cache.get(key)
        if obj is None:
            # Limit resident storage even if the scheduler changes streams.
            if len(self.cache) >= 8:
                return lossless_sparse_rejection_sample(**args)
            try:
                obj = _Replay(args)
            except RuntimeError as exc:
                # Capture uses fixed coins. It is safe to fall back here, before
                # the first draw, but never retry a failed replay.
                self.disabled = True
                logger.warning(
                    "Disabling DSpine2 sampling graphs after capture failure: %s", exc
                )
            if self.disabled:
                return lossless_sparse_rejection_sample(**args)
            self.cache[key] = obj
        return obj.run(args)
