"""Reject unsupported Qwen4 generation options before scheduler admission.

The native Python /generate endpoint starts its SSE response before the
tokenizer runs, so it also needs the HTTP contract hook. The normalized
request hook covers the engine and OpenAI routes and checks the whole batch
before any individual request, including a parallel sample, is dispatched.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from types import SimpleNamespace

from .config import server_args_uses_qwen4_dspine2


def _runtime():
    from sglang.srt import runtime_context

    return runtime_context


@lru_cache(maxsize=16)
def _qwen4_draft(path: str, revision: str | None, trust_remote_code: bool) -> bool:
    # Match the plugin's worker factory, without re-reading the checkpoint
    # config for every HTTP request and again in the tokenizer.
    return server_args_uses_qwen4_dspine2(
        SimpleNamespace(
            speculative_algorithm="DSPINE",
            speculative_draft_model_path=path,
            speculative_draft_model_revision=revision,
            trust_remote_code=trust_remote_code,
        )
    )


def _active() -> bool:
    try:
        spec = _runtime().get_spec()
    except ValueError:
        # Unbound request objects can be normalized without a running engine.
        return False
    algorithm = spec.speculative_algorithm
    name = str(getattr(algorithm, "name", algorithm)).upper()
    if name not in ("DSPINE", "DSPINE2"):
        return False
    path = spec.speculative_draft_model_path
    if not path:
        return False
    # Both aliases can select the DeepSeek worker. Use checkpoint detection
    # for either name so that Qwen4 request restrictions remain local.
    return _qwen4_draft(
        str(path),
        getattr(spec, "speculative_draft_model_revision", None),
        _runtime().get_model().trust_remote_code,
    )


def _unsupported(
    params: Mapping, deterministic: bool, sampling_mask: bool
) -> str | None:
    limit = params.get("max_new_tokens")
    if limit == 0:
        return None
    temp = params.get("temperature")
    temp = 1.0 if temp is None else temp
    # Leave malformed fields and out-of-range values to SGLang's validator.
    if not isinstance(temp, (int, float)) or temp < 0:
        return None
    greedy = temp < 1e-6 or params.get("top_k") == 1
    if not greedy and params.get("sampling_seed") is not None and not deterministic:
        # The spec path drops the seed before the prefill sampler sees it.
        return (
            "sampling_seed is ignored in speculative sampling. "
            "Omit it or use non-speculative decoding."
        )
    if limit == 1:
        # The target sampler produces the first token without block verification.
        return None
    if sampling_mask and (params.get("min_p") or 0.0) > 0.0:
        return (
            "SGLang speculative decoding does not support return_sampling_mask "
            "with min_p. Disable the mask or set min_p=0."
        )
    if not greedy and deterministic:
        # SGLang fills missing per-request seeds with 42 in this mode.
        return (
            "Random sampling with --enable-deterministic-inference requires "
            "per-request sampling_seed support during verification. Use greedy "
            "decoding (temperature=0) or non-speculative decoding."
        )
    if not greedy and _runtime().get_exec().kernel.sampling_backend not in (
        "flashinfer",
        "pytorch",
    ):
        return (
            "Random sampling at a positive temperature requires "
            "native FlashInfer or PyTorch filtering. Use a supported backend or non-speculative decoding."
        )
    for field, default in (
        ("frequency_penalty", 0.0),
        ("presence_penalty", 0.0),
        ("repetition_penalty", 1.0),
    ):
        if params.get(field) not in (None, default):
            return (
                f"{field} is not applied to speculative verification rows. "
                f"Set {field}={default} or use non-speculative decoding."
            )
    minimum = params.get("min_new_tokens")
    if isinstance(minimum, (int, float)) and minimum > 1:
        return (
            "min_new_tokens > 1 is not enforced after prefill. "
            "Use min_new_tokens <= 1 or non-speculative decoding."
        )
    return None


def _row(field, index):
    if isinstance(field, list):
        return field[index] if index < len(field) else None
    return field


def _request_error(sampling_params, hidden=False, mask=False) -> str | None:
    if not _active():
        return None
    runtime = _runtime()
    preferred = runtime.get_serving().preferred_sampling_params or {}
    deterministic = runtime.get_exec().deterministic.enable_deterministic_inference
    # Raw HTTP requests may mix a scalar parameter set with per-row flags.
    # GenerateReqInput expands those for the second hook.
    fields = (sampling_params, hidden, mask)
    count = max(len(v) if isinstance(v, list) else 1 for v in fields)
    for i in range(count):
        where = f" at batch index {i}" if count > 1 else ""
        if _row(hidden, i):
            return (
                f"Qwen4 DSpine2 request rejected{where}. return_hidden_states "
                "is unavailable because the draft consumes the hidden states. "
                "Disable return_hidden_states or use non-speculative decoding."
            )
        row = _row(sampling_params, i)
        if row is None:
            row = {}
        if not isinstance(row, Mapping):
            continue
        reason = _unsupported(
            {**preferred, **row} if preferred else row,
            deterministic,
            bool(_row(mask, i)),
        )
        if reason:
            return f"Qwen4 DSpine2 request rejected{where}. {reason}"
    return None


def after_generate_contract_error(result, body):
    if result is not None or not isinstance(body, Mapping):
        return result
    return _request_error(
        body.get("sampling_params"),
        body.get("return_hidden_states"),
        body.get("return_sampling_mask"),
    )


def after_normalize_generate_request(result, self):
    error = _request_error(
        self.sampling_params,
        getattr(self, "return_hidden_states", False),
        getattr(self, "return_sampling_mask", False),
    )
    if error:
        raise ValueError(error)
    return result
