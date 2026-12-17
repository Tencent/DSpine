"""DSpine speculative decoding registration and server-args validation for SGLang."""

from typing import Type

from sglang.srt.arg_groups.overrides import resolved_view
from sglang.srt.speculative.spec_registry import CustomSpecAlgo

from sglang_dspine.qwen4.config import (
    is_qwen4_dspine2_draft_config,
    server_args_uses_qwen4_dspine2,
)

ALGORITHM = "DSPINE"
ALGORITHM_V2 = "DSPINE2"
FP4_KV_CACHE_DTYPES = ("nvfp4", "fp4_mx_block16")
QWEN4_SUPPORTED_TP_SIZES = (1, 2, 4, 8, 16)


class DSpineSpecAlgo(CustomSpecAlgo):
    def supports_ragged_verify(self) -> bool:
        from sglang_dspine.verification.ragged import ragged_active

        return ragged_active()

    def is_dflash_family(self) -> bool:
        return True

    def supports_target_verify_for_draft(self) -> bool:
        return True

    def supports_grammar_overlap(self) -> bool:
        return True

    def need_topk(self) -> bool:
        return False

    def carries_draft_hidden_states(self) -> bool:
        return False

    def create_future_map(
        self,
        device,
        req_to_token_pool,
        needs_cpu_seq_lens: bool = True,
        needs_confidence_relay: bool = False,
    ):
        from sglang.srt.managers.overlap_utils import FutureMap

        return FutureMap(
            device, self, req_to_token_pool, needs_cpu_seq_lens, needs_confidence_relay
        )


class DSpine2SpecAlgo(DSpineSpecAlgo):
    def is_dflash(self) -> bool:
        return True

    def has_draft_kv(self) -> bool:
        return False

    def supports_ragged_verify(self) -> bool:
        return False

    def supports_prefill_shared_read_done(self) -> bool:
        return True


def worker_factory(server_args) -> Type:
    if server_args_uses_qwen4_dspine2(server_args):
        from sglang_dspine.qwen4.worker import Qwen4DSpine2Worker

        return Qwen4DSpine2Worker
    from sglang_dspine.runtime.worker import DSpineWorkerV2

    return DSpineWorkerV2


def is_dspine(algorithm) -> bool:
    """True for the DSPINE / DSPINE2 algorithm name or algorithm instance."""
    if isinstance(algorithm, str):
        return algorithm.upper() in (ALGORITHM, ALGORITHM_V2)
    return isinstance(algorithm, DSpineSpecAlgo)


def handle_qwen4_dspine2_server_args(server_args) -> None:
    from sglang.srt.arg_groups.speculative_hook import _handle_dflash

    cfg = resolved_view(server_args)
    if not str(cfg.device).startswith("cuda"):
        raise ValueError(
            f"Qwen4-DSpine2 speculative decoding requires CUDA, got device={cfg.device!r}."
        )
    tp_size = int(getattr(cfg, "tp_size", 1) or 1)
    if tp_size not in QWEN4_SUPPORTED_TP_SIZES:
        raise ValueError(
            f"Qwen4-DSpine2 supports tp_size in {QWEN4_SUPPORTED_TP_SIZES}, got tp_size={tp_size}."
        )
    if int(getattr(cfg, "pp_size", 1) or 1) != 1:
        raise ValueError("Qwen4-DSpine2 requires pp_size == 1.")
    if getattr(cfg, "disaggregation_mode", "null") != "null":
        raise ValueError(
            "Qwen4-DSpine2 does not support prefill/decode disaggregation."
        )

    _handle_dflash(server_args)
    try:
        from sglang.srt.arg_groups.overrides import declare_resolution

        resolutions = {"speculative_dflash_draft_kv_ring": True}
        try:
            from sglang.srt.model_executor.cuda_graph_config import (
                Backend,
                Phase,
                with_phase,
            )

            graph_cfg = getattr(resolved_view(server_args), "cuda_graph_config", None)
            if (
                graph_cfg is not None
                and getattr(graph_cfg.prefill, "backend", Backend.DISABLED)
                != Backend.DISABLED
            ):
                resolutions["cuda_graph_config"] = with_phase(
                    graph_cfg, Phase.PREFILL, backend=Backend.DISABLED
                )
        except ImportError:
            pass
        declare_resolution(
            server_args,
            "handle_qwen4_dspine2_server_args",
            **resolutions,
        )
    except Exception:
        pass


def handle_dspine_server_args(server_args) -> None:
    if server_args_uses_qwen4_dspine2(server_args):
        handle_qwen4_dspine2_server_args(server_args)
        return

    from sglang.srt.arg_groups.speculative_hook import _handle_dflash

    cfg = resolved_view(server_args)
    if not str(cfg.device).startswith("cuda"):
        raise ValueError(
            f"DSPINE speculative decoding requires CUDA, got device={cfg.device!r}."
        )
    if cfg.rl_on_policy_target is not None:
        raise ValueError("DSPINE does not support --rl-on-policy-target.")
    if cfg.speculative_draft_window_size is not None:
        raise ValueError("DSPINE does not support --speculative-draft-window-size.")
    if cfg.disaggregation_mode != "null":
        raise ValueError("DSPINE does not support prefill/decode disaggregation.")
    if cfg.kv_cache_dtype in FP4_KV_CACHE_DTYPES:
        raise ValueError(
            f"DSPINE does not support the {cfg.kv_cache_dtype} KV cache: its verify commits a prefix of a dense draft block, which is validated with the default KV cache only."
        )
    if cfg.enable_linear_replayssm_spec:
        if int(cfg.pp_size) != 1:
            raise ValueError("DSPine ReplaySSM port requires pp_size == 1.")
        if cfg.enable_unified_memory or cfg.enable_page_major_kv_layout:
            raise ValueError(
                "DSPINE ReplaySSM requires the standard non-unified Mamba pool."
            )
        if cfg.disable_radix_cache:
            raise ValueError("DSPINE prefix cache requires radix caching enabled.")
        if cfg.mamba_radix_cache_strategy != "extra_buffer":
            raise ValueError(
                "DSPINE ReplaySSM prefix caching requires extra_buffer checkpoints."
            )
        if cfg.mamba_ssm_dtype not in (None, "float32"):
            raise ValueError("DSPINE ReplaySSM requires --mamba-ssm-dtype float32.")
        if cfg.enable_linear_replayssm:
            raise ValueError(
                "DSPINE spec ReplaySSM cannot also enable decode ReplaySSM."
            )
        if cfg.linear_attn_backend != "triton":
            raise ValueError("DSPINE ReplaySSM requires --linear-attn-backend triton.")
        for name in (
            "linear_attn_prefill_backend",
            "linear_attn_decode_backend",
            "linear_attn_verify_backend",
        ):
            if getattr(cfg, name) not in (None, "triton"):
                raise ValueError(
                    "DSPINE ReplaySSM requires Triton linear-attention backends."
                )
    _handle_dflash(server_args)


def map_dspine_draft_architecture(model_config) -> None:
    hf_config = model_config.hf_config
    architectures = getattr(hf_config, "architectures", None)
    if not model_config.is_draft_model or not architectures:
        return
    if is_qwen4_dspine2_draft_config(hf_config):
        if not is_dspine(model_config.speculative_algorithm or ""):
            raise ValueError(
                "This draft checkpoint is a Qwen4-DSpine2 model; serve it with --speculative-algorithm DSPINE."
            )
        architectures[0] = "Qwen4DSpine2DraftModel"
        if getattr(hf_config, "is_causal", None) is None:
            hf_config.is_causal = True
        return
    if architectures[0] not in ("DFlashDraftModel", "DSpineDraftModel"):
        return
    dflash_config = getattr(hf_config, "dflash_config", None) or {}
    carries_bridge = bool(dict(dflash_config).get("selected_prefix_code_bridge"))
    if is_dspine(model_config.speculative_algorithm or ""):
        if not carries_bridge:
            raise ValueError(
                "--speculative-algorithm DSPINE needs a DSpine draft (dflash_config.selected_prefix_code_bridge is missing)."
            )
        architectures[0] = "DSpineDraftModel"
        is_causal = getattr(hf_config, "is_causal", None)
        if dict(dflash_config).get("draft_block_causal"):
            if is_causal is False:
                raise ValueError(
                    "DSpine draft config contradicts itself: dflash_config.draft_block_causal is true but is_causal is false."
                )
            if is_causal is None:
                hf_config.is_causal = True
    elif carries_bridge:
        raise ValueError(
            "This draft checkpoint carries a DSpine code bridge; serve it with --speculative-algorithm DSPINE."
        )
