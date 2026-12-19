"""DSpine2 target on oMLX's vendored Qwen4 model (fast check path).

The stock target (:mod:`.target`) runs every block through mlx-vlm's
batch-invariant forward, which costs about 38 ms for an 8-token check on an
M5 Max. oMLX ships its own Qwen4 implementation (fused hyper-connection and
attention kernels, verify-shaped quantized matmuls) whose verify rows repeat
the arithmetic of a one-token decode step, so a greedy check commits exactly
the tokens plain decoding would.

This module reuses everything in :class:`.target.Qwen4Target` (indexer
selection, K/V gathering, DeltaNet state reads) and only swaps how blocks are
run and how the drafter's taps are captured:

* captures come from oMLX's own drafter hook: asking for layer ``l - 1``
  returns the mixed attention input of layer ``l`` (after its PLE), which is
  the same feature the stock target records;
* multi-row calls open oMLX's speculative cache transaction, which is
  committed with the model's ``rollback_speculative_cache`` (it also restores
  PLE state);
* checks run with oMLX's verify kernels armed in row-exact mode.

Requires the ``omlx`` package (same mlx / mlx-vlm pins as oMLX).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import List, Optional, Sequence

import mlx.core as mx

from .drafter import DSpine2Config
from .target import Qwen4Target, TargetTaps


def apply_omlx_patches() -> None:
    """Expose oMLX's Qwen4 model to ``mlx_vlm.load`` and install its verify kernels."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()
    for mod, fn in (
        ("m5_gather_qmm", "apply_m5_gather_qmm_workaround"),
        ("arrays_cache_extract", "apply_arrays_cache_extract_guard"),
        ("batched_decode_qmm", "apply_batched_decode_qmm_patch"),
    ):
        _try_patch(mod, fn)
    try:
        from omlx.patches.qwen35_verify_qmm import apply_verify_qmm_patch

        apply_verify_qmm_patch()
    except Exception:  # noqa: BLE001 - kernels are optional; checks still run unarmed
        pass


def _try_patch(mod: str, fn: str, *args) -> bool:
    """Install one of oMLX's optional kernels; the model runs without it if it is refused."""
    import importlib

    try:
        r = getattr(importlib.import_module(f"omlx.patches.{mod}"), fn)(*args)
    except Exception as e:  # noqa: BLE001
        print(f"oMLX patch {mod}.{fn} not applied: {type(e).__name__}: {e}", flush=True)
        return False
    PATCHES[f"{mod}.{fn}"] = r if isinstance(r, (bool, int, type(None))) else True
    return True


PATCHES: dict = {}


def apply_omlx_model_kernels(model) -> dict:
    """The kernels oMLX's engine installs on a loaded Qwen4 model, in its order (omlx/engine/vlm.py)."""
    _try_patch("moe_gate_up_fusion", "apply_moe_gate_up_fusion", model)
    for mod, fn in (
        ("sdpa256_attention", "apply_sdpa256_attention_patch"),
        ("qwen35_gdn_prework", "apply_qwen35_gdn_prework_patch"),
        ("qwen35_verify_sdpa_split", "apply_qwen35_verify_sdpa_split_patch"),
        ("qwen35_gdn_chunked", "apply_qwen35_gdn_prefill_patch"),
        ("qwen35_moe_router", "apply_qwen35_moe_router_patch"),
        ("qwen35_moe_routed_decode", "apply_qwen35_moe_routed_decode_patch"),
    ):
        _try_patch(mod, fn)
    return dict(PATCHES)


class _TapRequest:
    """Marker that turns on oMLX's drafter capture path; never drafts itself."""

    scope_uids = None

    def __init__(self, layer_ids: Sequence[int]):
        self.target_layer_ids = list(layer_ids)


class OmlxQwen4Target(Qwen4Target):
    """:class:`Qwen4Target` running blocks through oMLX's Qwen4 forward."""

    def __init__(self, language_model, cfg: DSpine2Config, *, arm_kernels: bool = True):
        super().__init__(language_model, cfg)
        if getattr(language_model.args, "model_type", None) != "qwen4_moe_text":
            raise ValueError("oMLX's tap hook only covers qwen4_moe_text targets")
        n = len(self.layers)
        self._needed = sorted(
            set(self.aux_layers) | set(self.qsa_layers) | set(self.gdn_layers)
        )
        if self._needed[0] < 1:
            raise ValueError("oMLX cannot tap the input of layer 0")
        # Layer ids name layer outputs: id l-1 yields layer l's mixer input; id n-1 adds the final
        # mixed state (LM-head input).
        self._capture_ids = [l - 1 for l in self._needed] + [n - 1]
        language_model._omlx_drafter = _TapRequest(self._capture_ids)
        self.arm_kernels = arm_kernels
        self._verify_qmm = None
        if arm_kernels:
            try:
                from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed

                self._verify_qmm = set_verify_qmm_armed
            except Exception:  # noqa: BLE001
                self._verify_qmm = None
        self._mixed = {}
        self._final: Optional[mx.array] = None

    # ---------------- forwards ----------------
    def _run(self, tokens: mx.array, cache, *, armed: bool):
        """One captured forward; returns (logits [1, L, V], transaction or None)."""
        if armed and self._verify_qmm is not None:
            self._verify_qmm(True, row_exact=True)
        try:
            out = self.lm(
                tokens,
                cache=cache,
                return_hidden=True,
                capture_layer_ids=list(self._capture_ids),
            )
        finally:
            if armed and self._verify_qmm is not None:
                self._verify_qmm(False)
        hs = out.hidden_states
        k = len(self._needed)
        if not isinstance(hs, list) or len(hs) < k + 1:
            raise RuntimeError(
                f"oMLX returned {0 if hs is None else len(hs)} captures, expected {k + 1}+"
            )
        self._mixed = {l: hs[i] for i, l in enumerate(self._needed)}
        self._final = hs[k]
        return out.logits, getattr(out, "gdn_states", None)

    def _keep(self, txn, accepted: int, block: int) -> None:
        if txn is not None:
            self.lm.rollback_speculative_cache(
                self._cache_ref, txn, [int(accepted)], int(block)
            )

    def forward(
        self, tokens: mx.array, cache, *, start: int
    ) -> mx.array:  # noqa: ARG002
        """Run tokens and keep all of them; returns logits [1, L, V]."""
        self._cache_ref = cache
        logits, txn = self._run(tokens, cache, armed=True)
        self._keep(txn, tokens.shape[1] - 1, tokens.shape[1])
        return logits

    def prefill(
        self, prompt: Sequence[int], cache, *, chunk: int = 2048, tail: int = 3
    ) -> mx.array:
        ids = [int(t) for t in prompt]
        n = len(ids)
        head = max(0, n - tail)
        pos = 0
        while pos < head:
            end = min(head, pos + chunk)
            self.lm(mx.array([ids[pos:end]]), cache=cache)
            mx.eval([c.state for c in cache if getattr(c, "state", None) is not None])
            pos = end
        logits = self.forward(mx.array([ids[head:]]), cache, start=head)
        self._taps = self._taps_from_block(n - head - 1, prev=None)
        return logits[0, -1]

    # ---------------- taps ----------------
    def _taps_from_block(self, row: int, prev: Optional[TargetTaps]) -> TargetTaps:
        cap, H = self._mixed, self.cfg.hidden_size
        h_prev = self._final[0, row].reshape(H)
        aux = mx.stack([cap[l][0, row].reshape(H) for l in self.aux_layers])
        qsa_query = {l: cap[l][0, row].reshape(H) for l in self.qsa_layers}
        bnd_hist = {}
        for l in self.gdn_layers:
            rows: List[mx.array] = [
                cap[l][0, j].reshape(H) for j in range(max(0, row - 2), row + 1)
            ]
            if len(rows) < 3 and prev is not None:
                rows = prev.bnd_hist[l][-(3 - len(rows)) :] + rows
            bnd_hist[l] = rows[-3:]
        return TargetTaps(
            h_prev=h_prev, aux=aux, qsa_query=qsa_query, bnd_hist=bnd_hist
        )

    # ---------------- verify / commit ----------------
    def verify(self, block, cache):
        """``block`` is a list of ints or a lazy [L] array (draft still running)."""
        self._cache_ref = cache
        toks = block if isinstance(block, mx.array) else mx.array(list(block))
        logits, txn = self._run(toks.reshape(1, -1), cache, armed=True)
        return logits[0], SimpleNamespace(txn=txn, block=toks.size)

    def commit(self, txn, accepted: int):
        self._keep(txn.txn, int(accepted), txn.block)
        self._taps = self._taps_from_block(int(accepted), prev=self._taps)

    def step(self, token, cache) -> mx.array:
        """Plain one-token decode (oMLX serial step); returns logits [V]."""
        self._cache_ref = cache
        logits, txn = self._run(
            (
                token.reshape(1, 1)
                if isinstance(token, mx.array)
                else mx.array([[int(token)]])
            ),
            cache,
            armed=False,
        )
        self._keep(txn, 0, 1)
        self._taps = self._taps_from_block(0, prev=self._taps)
        return logits[0, -1]
