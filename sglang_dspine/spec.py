"""DSpine speculative decoding registration and server-args validation for SGLang."""

from typing import Type

from sglang.srt.arg_groups.overrides import resolved_view
from sglang.srt.speculative.spec_registry import CustomSpecAlgo

from sglang_dspine.deepseek_v4.config import (
    DEEPSEEK_V4_DSPINE2_ARCH,
    DEEPSEEK_V4_SUPPORTED_TP_SIZES,
    DeepseekV4DSpine2Config,
    _load_draft_hf_config_from_server_args,
    is_deepseek_v4_dspine2_draft_config,
    server_args_uses_deepseek_v4_dspine2,
)
from sglang_dspine.glm53.config import (
    GLM53_DSPINE2_ARCH,
    GLM53_SUPPORTED_TP_SIZES,
    is_glm53_dspine2_draft_config,
    server_args_uses_glm53_dspine2,
)
from sglang_dspine.qwen4.config import (
    is_qwen4_dspine2_draft_config,
    server_args_uses_qwen4_dspine2,
)

ALGORITHM = "DSPINE"
ALGORITHM_V2 = "DSPINE2"
FP4_KV_CACHE_DTYPES = ("nvfp4", "fp4_mx_block16")
QWEN4_SUPPORTED_TP_SIZES = (1, 2, 4, 8, 16)

_ACTIVE_DEEPSEEK_V4_DSPINE2 = False


def set_deepseek_v4_dspine2_active(active: bool) -> None:
    global _ACTIVE_DEEPSEEK_V4_DSPINE2
    _ACTIVE_DEEPSEEK_V4_DSPINE2 = bool(active)


def is_deepseek_v4_dspine2_active() -> bool:
    return _ACTIVE_DEEPSEEK_V4_DSPINE2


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

    def get_num_tokens_per_req_for_target_verify(
        self, num_draft_tokens: int, is_draft_worker: bool = False
    ) -> int:
        if is_draft_worker and _ACTIVE_DEEPSEEK_V4_DSPINE2:
            return max(1, int(num_draft_tokens) - 1)
        return super().get_num_tokens_per_req_for_target_verify(
            num_draft_tokens, is_draft_worker
        )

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
    if server_args_uses_deepseek_v4_dspine2(server_args):
        from sglang_dspine.deepseek_v4.worker import DeepseekV4DSpine2Worker

        return DeepseekV4DSpine2Worker
    if server_args_uses_glm53_dspine2(server_args):
        from sglang_dspine.glm53.worker import Glm53DSpine2Worker

        return Glm53DSpine2Worker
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


def handle_deepseek_v4_dspine2_server_args(server_args) -> None:
    from sglang.srt.arg_groups.speculative_hook import _handle_dflash

    set_deepseek_v4_dspine2_active(True)
    cfg = resolved_view(server_args)
    if not str(cfg.device).startswith("cuda"):
        raise ValueError(
            f"DeepSeek-V4 DSpine2 speculative decoding requires CUDA, got device={cfg.device!r}."
        )
    tp_size = int(getattr(cfg, "tp_size", 1) or 1)
    if tp_size not in DEEPSEEK_V4_SUPPORTED_TP_SIZES:
        raise ValueError(
            f"DeepSeek-V4 DSpine2 supports tp_size in {DEEPSEEK_V4_SUPPORTED_TP_SIZES}, "
            f"got tp_size={tp_size}."
        )
    if int(getattr(cfg, "pp_size", 1) or 1) != 1:
        raise ValueError("DeepSeek-V4 DSpine2 requires pp_size == 1.")
    if getattr(cfg, "disaggregation_mode", "null") != "null":
        raise ValueError(
            "DeepSeek-V4 DSpine2 does not support prefill/decode disaggregation."
        )

    draft_hf_cfg = _load_draft_hf_config_from_server_args(server_args)
    ds_cfg = DeepseekV4DSpine2Config.from_hf_config(draft_hf_cfg)
    verify_window = int(ds_cfg.verify_num_draft_tokens)

    cur_draft_tokens = getattr(cfg, "speculative_num_draft_tokens", None)
    if cur_draft_tokens is not None and int(cur_draft_tokens) != verify_window:
        raise ValueError(
            "DeepSeek-V4 DSpine2 requires --speculative-num-draft-tokens == gamma + 1 "
            f"(= {verify_window} for gamma={ds_cfg.gamma}), got {cur_draft_tokens}."
        )

    try:
        from sglang.srt.arg_groups.overrides import declare_resolution

        if cur_draft_tokens is None:
            declare_resolution(
                server_args,
                "handle_deepseek_v4_dspine2_server_args",
                speculative_num_draft_tokens=verify_window,
            )
    except Exception:
        if cur_draft_tokens is None:
            server_args.speculative_num_draft_tokens = verify_window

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
            "handle_deepseek_v4_dspine2_server_args",
            **resolutions,
        )
    except Exception:
        pass


def handle_qwen4_dspine2_server_args(server_args) -> None:
    from sglang.srt.arg_groups.speculative_hook import _handle_dflash

    set_deepseek_v4_dspine2_active(False)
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

    if getattr(cfg, "enable_linear_replayssm_spec", False):
        raise ValueError("Qwen4-DSpine2 requires the standard intermediate GDN states.")
    if int(getattr(cfg, "attn_cp_size", 1) or 1) != 1:
        raise ValueError("Qwen4-DSpine2 does not support context parallel attention.")
    if getattr(cfg, "enable_dp_attention", False):
        raise ValueError("Qwen4-DSpine2 does not support DP attention.")
    if getattr(cfg, "speculative_num_draft_tokens", None) not in (None, 8):
        raise ValueError("Qwen4-DSpine2 requires an eight-token verification block.")
    if getattr(cfg, "enable_lora", False) or getattr(cfg, "lora_paths", None):
        raise ValueError("Qwen4-DSpine2 does not support per-request LoRA.")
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
    except ImportError:
        raise RuntimeError(
            "Qwen4-DSpine2 requires SGLang 1.0.0 graph configuration support"
        )


def handle_glm53_dspine2_server_args(server_args) -> None:
    from sglang.srt.arg_groups.speculative_hook import _handle_dflash

    set_deepseek_v4_dspine2_active(False)
    cfg = resolved_view(server_args)
    if not str(cfg.device).startswith("cuda"):
        raise ValueError(
            f"GLM-5.3 DSpine2 speculative decoding requires CUDA, got device={cfg.device!r}."
        )
    tp_size = int(getattr(cfg, "tp_size", 1) or 1)
    if tp_size not in GLM53_SUPPORTED_TP_SIZES:
        raise ValueError(
            f"GLM-5.3 DSpine2 supports tp_size in {GLM53_SUPPORTED_TP_SIZES}, got tp_size={tp_size}."
        )
    if int(getattr(cfg, "pp_size", 1) or 1) != 1:
        raise ValueError("GLM-5.3 DSpine2 requires pp_size == 1.")
    if getattr(cfg, "disaggregation_mode", "null") != "null":
        raise ValueError(
            "GLM-5.3 DSpine2 does not support prefill/decode disaggregation."
        )

    _handle_dflash(server_args)
    try:
        from sglang.srt.arg_groups.overrides import declare_resolution

        declare_resolution(
            server_args,
            "handle_glm53_dspine2_server_args",
            speculative_dflash_draft_kv_ring=True,
        )
    except Exception:
        pass


def handle_dspine_server_args(server_args) -> None:
    if server_args_uses_deepseek_v4_dspine2(server_args):
        handle_deepseek_v4_dspine2_server_args(server_args)
        return
    if server_args_uses_glm53_dspine2(server_args):
        handle_glm53_dspine2_server_args(server_args)
        return
    if server_args_uses_qwen4_dspine2(server_args):
        handle_qwen4_dspine2_server_args(server_args)
        return

    from sglang.srt.arg_groups.speculative_hook import _handle_dflash

    set_deepseek_v4_dspine2_active(False)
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
    if is_deepseek_v4_dspine2_draft_config(hf_config):
        if not is_dspine(model_config.speculative_algorithm or ""):
            raise ValueError(
                "This draft checkpoint is a DeepSeek-V4 DSpine2 model; serve it with --speculative-algorithm DSPINE."
            )
        architectures[0] = DEEPSEEK_V4_DSPINE2_ARCH
        if getattr(hf_config, "is_causal", None) is None:
            hf_config.is_causal = True
        return
    if is_glm53_dspine2_draft_config(hf_config):
        if not is_dspine(model_config.speculative_algorithm or ""):
            raise ValueError(
                "This draft checkpoint is a GLM-5.3 DSpine2 model; serve it with --speculative-algorithm DSPINE."
            )
        architectures[0] = GLM53_DSPINE2_ARCH
        if getattr(hf_config, "is_causal", None) is None:
            hf_config.is_causal = True
        return
    if is_qwen4_dspine2_draft_config(hf_config):
        if not is_dspine(model_config.speculative_algorithm or ""):
            raise ValueError(
                "This draft checkpoint is a Qwen4-DSpine2 model; serve it with --speculative-algorithm DSPINE2."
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
