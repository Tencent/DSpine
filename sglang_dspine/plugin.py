"""One plugin entry point for DSpine (Qwen3, Qwen3.8, Qwen4-DSpine2, DeepSeek-V4.1 DSpine2, and GLM-5.3-Flash DSpine2) on SGLang."""

import importlib

from sglang_dspine.deepseek_v4.config import (
    DEEPSEEK_V4_DSPINE2_ARCH,
    is_deepseek_v4_dspine2_draft_config,
    register_deepseek_v4_config_aliases,
)
from sglang_dspine.glm53.config import (
    GLM53_DSPINE2_ARCH,
    is_glm53_dspine2_draft_config,
    register_glm53_config_aliases,
)
from sglang_dspine.qwen4.config import (
    is_qwen4_dspine2_draft_config,
    register_qwen4_config_aliases,
)
from sglang_dspine.spec import (
    ALGORITHM,
    ALGORITHM_V2,
    DSpine2SpecAlgo,
    DSpineSpecAlgo,
    handle_dspine_server_args,
    is_dspine,
    map_dspine_draft_architecture,
    worker_factory,
)

HOOK_TARGETS = {
    "handle_speculative_decoding": "sglang.srt.arg_groups.speculative_hook.handle_speculative_decoding",
    "spec_need_hidden_states": "sglang.srt.speculative.spec_utils.spec_need_hidden_states",
    "decode_cuda_graph_runner_cls": "sglang.srt.model_executor.model_runner.ModelRunner._decode_cuda_graph_runner_cls",
    "config_draft_model": "sglang.srt.configs.model_config.ModelConfig._config_draft_model",
    "dflash_sampling_verify": "sglang.srt.speculative.dflash_worker_v2.compute_dflash_sampling_correct_drafts_and_bonus",
}
_DRAFT_KV_RING_TARGET = (
    "sglang.srt.speculative.dflash_draft_ring.draft_kv_ring_pool_rows_from_config"
)
_CONFIGURE_AUX_HIDDEN_TARGET = "sglang.srt.model_executor.model_runner_components.attention_backend_setup.configure_aux_hidden_state_capture"
_IS_LISTED_HYBRID_SWA_TARGET = (
    "sglang.srt.configs.model_config._is_listed_hybrid_swa_model"
)
_IS_DEEPSEEK_V4_TARGETS = (
    "sglang.srt.configs.model_config.is_deepseek_v4",
    "sglang.srt.model_executor.pool_configurator.is_deepseek_v4",
    "sglang.srt.managers.scheduler.is_deepseek_v4",
    "sglang.srt.arg_groups.hisparse_hook.is_deepseek_v4",
    "sglang.srt.mem_cache.kv_cache_configurator.is_deepseek_v4",
)
_registered = False


def _target_exists(dotted_target: str) -> bool:
    parts = dotted_target.split(".")
    for split in range(len(parts) - 1, 0, -1):
        mod_name = ".".join(parts[:split])
        try:
            obj = importlib.import_module(mod_name)
        except Exception:
            continue
        for attr in parts[split:]:
            if not hasattr(obj, attr):
                return False
            obj = getattr(obj, attr)
        return True
    return False


def after_handle_speculative_decoding(result, server_args, *args, **kwargs):
    from sglang.srt.arg_groups.overrides import resolved_view

    if is_dspine(resolved_view(server_args).speculative_algorithm or ""):
        handle_dspine_server_args(server_args)
    return result


def around_spec_need_hidden_states(original, *args, **kwargs):
    from sglang.srt.runtime_context import get_spec

    if is_dspine(get_spec().speculative_algorithm or ""):
        return False
    return original(*args, **kwargs)


def around_decode_cuda_graph_runner_cls(original, model_runner, *args, **kwargs):
    if model_runner.is_draft_worker and is_dspine(model_runner.spec_algorithm):
        model_cfg = getattr(model_runner, "model_config", None)
        hf_cfg = getattr(model_cfg, "hf_config", None)
        if not (
            is_qwen4_dspine2_draft_config(hf_cfg)
            or is_deepseek_v4_dspine2_draft_config(hf_cfg)
            or is_glm53_dspine2_draft_config(hf_cfg)
        ):
            from sglang_dspine.runtime.graph_runner import DSpineDraftCudaGraphRunner

            return DSpineDraftCudaGraphRunner
    return original(model_runner, *args, **kwargs)


def around_config_draft_model(original, model_config, *args, **kwargs):
    map_dspine_draft_architecture(model_config)
    return original(model_config, *args, **kwargs)


def around_dflash_sampling_verify(original, *args, **kwargs):
    from sglang.srt.runtime_context import get_spec

    if is_dspine(get_spec().speculative_algorithm or ""):
        from sglang_dspine.runtime.worker import accept_dspine_sampled_round

        return accept_dspine_sampled_round(*args, **kwargs)
    return original(*args, **kwargs)


def around_draft_kv_ring_pool_rows(original, draft_hf_config, *args, **kwargs):
    dflash_cfg = getattr(draft_hf_config, "dflash_config", None)
    if (
        is_qwen4_dspine2_draft_config(draft_hf_config)
        or is_deepseek_v4_dspine2_draft_config(draft_hf_config)
        or is_glm53_dspine2_draft_config(draft_hf_config)
        or (isinstance(dflash_cfg, dict) and dflash_cfg.get("zero_draft_kv"))
    ):
        return 0
    return original(draft_hf_config, *args, **kwargs)


def around_configure_aux_hidden_state_capture(original, *args, **kwargs):
    model = kwargs.get("model")
    dflash_use_aux = bool(kwargs.get("dflash_use_aux_hidden_state", False))
    is_dspark = bool(kwargs.get("is_dspark", False))
    if (
        dflash_use_aux
        and not is_dspark
        and model is not None
        and not hasattr(model, "set_dflash_layers_to_capture")
        and hasattr(model, "set_dspark_layers_to_capture")
    ):
        from sglang.srt.runtime_context import get_spec

        if is_dspine(get_spec().speculative_algorithm or ""):
            new_kwargs = dict(kwargs)
            new_kwargs["is_dspark"] = True
            return original(*args, **new_kwargs)
    return original(*args, **kwargs)


def around_is_deepseek_v4(original, config, *args, **kwargs):
    hf_cfg = getattr(config, "hf_config", config)
    archs = getattr(hf_cfg, "architectures", None) or ()
    if DEEPSEEK_V4_DSPINE2_ARCH in archs or is_deepseek_v4_dspine2_draft_config(hf_cfg):
        return True
    return original(config, *args, **kwargs)


def around_is_listed_hybrid_swa_model(
    original, model_architectures, hf_text_config=None, *args, **kwargs
):
    if DEEPSEEK_V4_DSPINE2_ARCH in (model_architectures or ()):
        return True
    return original(model_architectures, hf_text_config, *args, **kwargs)


def around_seeded_sampler(
    original, sampler, probs, sampling_info, positions, simple_sampling_case
):
    from sglang.srt.runtime_context import get_spec

    if (
        is_dspine(get_spec().speculative_algorithm or "")
        and sampling_info.sampling_seed is not None
    ):
        from sglang_dspine.sampling.random import sample_prefill

        return sample_prefill(probs, sampling_info, positions)
    return original(sampler, probs, sampling_info, positions, simple_sampling_case)


def around_dsv41_target_options(original, server_args, *args, **kwargs):
    """Apply SGLang's DeepSeek-V4 target speculative defaults and validation to DSpine2 drafts."""
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang_dspine.deepseek_v4.config import server_args_uses_deepseek_v4_dspine2

    cfg = resolving_view(server_args)
    algo = cfg.speculative_algorithm
    if not is_dspine(algo or "") or not server_args_uses_deepseek_v4_dspine2(server_args):
        return original(server_args, *args, **kwargs)
    declare_resolution(server_args, "dspine2_target_compat", speculative_algorithm="DSPARK")
    try:
        return original(server_args, *args, **kwargs)
    finally:
        declare_resolution(server_args, "dspine2_target_compat", speculative_algorithm=algo)


def register():
    global _registered
    if _registered:
        return
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import get_spec as registered_spec

    from sglang_dspine.layers import head
    from sglang_dspine.layers.gdn import register_ragged_gdn_hooks
    from sglang_dspine.layers.layout import register_bf16_layout_hook
    from sglang_dspine.qwen4.qsa_ring_compat import register_qwen4_qsa_ring_hooks
    from sglang_dspine.qwen4.request_guard import (
        after_generate_contract_error,
        after_normalize_generate_request,
    )
    from sglang_dspine.runtime.replayssm import hooks as replay
    from sglang_dspine.verification.caps import register_verify_cap_hooks
    from sglang_dspine.verification.mrope import around_spec_mrope_positions

    register_qwen4_config_aliases()
    register_deepseek_v4_config_aliases()
    register_glm53_config_aliases()
    if (
        "DSpineDraftModel" not in ModelRegistry.models
        or "Qwen4DSpine2DraftModel" not in ModelRegistry.models
        or DEEPSEEK_V4_DSPINE2_ARCH not in ModelRegistry.models
        or GLM53_DSPINE2_ARCH not in ModelRegistry.models
    ):
        ModelRegistry.register(
            "sglang_dspine.models",
            overwrite="DSpineDraftModel" in ModelRegistry.models,
            strict=True,
        )
    hooks = [
        (
            "sglang.srt.entrypoints.api_contract.generate_contract_error",
            after_generate_contract_error,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.io_struct.GenerateReqInput.normalize_batch_and_arguments",
            after_normalize_generate_request,
            HookType.AFTER,
        ),
        (
            "sglang.srt.model_executor.forward_batch_info.ForwardBatch.compute_spec_mrope_positions",
            around_spec_mrope_positions,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.sampler.Sampler._sample_from_probs",
            around_seeded_sampler,
            HookType.AROUND,
        ),
        (
            HOOK_TARGETS["handle_speculative_decoding"],
            after_handle_speculative_decoding,
            HookType.AFTER,
        ),
        (
            HOOK_TARGETS["spec_need_hidden_states"],
            around_spec_need_hidden_states,
            HookType.AROUND,
        ),
        (
            HOOK_TARGETS["decode_cuda_graph_runner_cls"],
            around_decode_cuda_graph_runner_cls,
            HookType.AROUND,
        ),
        (
            HOOK_TARGETS["config_draft_model"],
            around_config_draft_model,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend.FullCudaGraphBackend.capture_one",
            head.around_capture,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend.FullCudaGraphBackend.cleanup",
            head.around_cleanup,
            HookType.AROUND,
        ),
    ]
    if _target_exists(HOOK_TARGETS["dflash_sampling_verify"]):
        hooks.append(
            (
                HOOK_TARGETS["dflash_sampling_verify"],
                around_dflash_sampling_verify,
                HookType.AROUND,
            )
        )
    if _target_exists(_DRAFT_KV_RING_TARGET):
        hooks.append(
            (
                _DRAFT_KV_RING_TARGET,
                around_draft_kv_ring_pool_rows,
                HookType.AROUND,
            )
        )
    if _target_exists(_CONFIGURE_AUX_HIDDEN_TARGET):
        hooks.append(
            (
                _CONFIGURE_AUX_HIDDEN_TARGET,
                around_configure_aux_hidden_state_capture,
                HookType.AROUND,
            )
        )
    if _target_exists(_IS_LISTED_HYBRID_SWA_TARGET):
        hooks.append(
            (
                _IS_LISTED_HYBRID_SWA_TARGET,
                around_is_listed_hybrid_swa_model,
                HookType.AROUND,
            )
        )
    for dsv4_target in _IS_DEEPSEEK_V4_TARGETS:
        if _target_exists(dsv4_target):
            hooks.append((dsv4_target, around_is_deepseek_v4, HookType.AROUND))
    for target_name in ("apply_deepseek_v4_defaults", "validate_deepseek_v41_features"):
        hooks.append((
            "sglang.srt.arg_groups.deepseek_v4_hook." + target_name,
            around_dsv41_target_options,
            HookType.AROUND,
        ))
    for target, hook, kind in hooks:
        if _target_exists(target):
            HookRegistry.register(target, hook, kind)
    register_verify_cap_hooks()
    register_ragged_gdn_hooks()
    register_bf16_layout_hook()
    register_qwen4_qsa_ring_hooks()
    replay.register()
    if registered_spec(ALGORITHM) is None:
        SpeculativeAlgorithm.register(
            ALGORITHM, supports_overlap=True, spec_class=DSpineSpecAlgo
        )(worker_factory)
    if registered_spec(ALGORITHM_V2) is None:
        SpeculativeAlgorithm.register(
            ALGORITHM_V2, supports_overlap=True, spec_class=DSpine2SpecAlgo
        )(worker_factory)
    _registered = True
