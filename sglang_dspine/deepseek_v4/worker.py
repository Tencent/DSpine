"""DSpine2 Speculative Decoding Worker (`DeepseekV4DSpine2Worker`) for DeepSeek-V4.1 on SGLang 1.0.0.

Non-invasively pairs `DeepseekV4DSpine2DraftModel` (`MXFP4 + Block-[32, 32] UE8M0 FP8`, `B = 8`,
`verify_num_draft_tokens = 9`, `0 B/tok` persistent draft KV) with `DeepseekV4ForCausalLM`:
  - Zero edits to `DeepseekV4ForCausalLM` or SGLang 1.0.0 core: installs standard PyTorch
    forward hooks on Target `layers[36]` & `layers[32]` (`union_l32_l36` sparse indices) and
    `target_model.logits_processor` (`MultiLayerHiddenFusion` `[L21, L37, L38, L39] -> L40`)
    before Target CUDA Graph capture so both execute inside Target Verify CUDA Graphs.
  - Captures the entire 3-stage MoE + Pre-MoE 2-Hop `Top-16` Spine + distributed Pass-1
    `Top-1024` + hoisted 7-step Single-Vocab `E` Tail walk inside SGLang's Draft Decode CUDA
    Graph via `DeepseekV4DSpine2DraftSampler` (`make_draft_sampler_capture_hook`).
  - Supports lossless greedy (`AcceptGreedy`) and stochastic (`blockwise_rejection_sparse_topk`
    on `Top-1024` candidate scores + full-vocab adjustments fallback) verification across
    `TP = 1..8 / EP = 1..8`, Engram history updates, and Mamba/KDA state commits.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Tuple

import torch
from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
    make_rejection_noise,
)
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    AcceptGreedy,
    AcceptSampling,
    SelectMixedAccept,
    SoftmaxTemp,
)
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_loader.weight_utils import get_pp_stage_load_group
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_schedule,
    mamba_track_grid,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    apply_dflash_verify_logits_adjustments,
    build_speculative_verify_target_probs,
)
from sglang.srt.speculative.draft_parallel import (
    model_draft_parallel_spec,
    resolve_draft_parallel_layout,
)
from sglang.srt.speculative.draft_worker_common import (
    build_block_pos_offsets,
    build_draft_tp_worker,
    make_draft_block_spec_info,
    make_draft_input_v2,
    make_draft_sampler_capture_hook,
)
from sglang.srt.speculative.dspark_components.dspark_config import (
    DSV4_DRAFT_ATTENTION_BACKEND,
)
from sglang.srt.speculative.dspark_components.dspark_planner import (
    VerifyWindow,
    alloc_verify_window,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    AcceptOuts,
    TargetVerifyResult,
    build_accept_outs,
    candidate_request_length_bound,
    target_model_type,
    verify_logits_adjustments_are_noop,
)
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    GrammarTree,
    build_grammar_vocab_mask,
    draft_pp_context,
    draft_tp_context,
)
from sglang.srt.utils import is_cuda

from sglang_dspine.deepseek_v4.config import DeepseekV4DSpine2Config
from sglang_dspine.deepseek_v4.kernels import (
    KV_HEAD_DIM,
    WINDOW_KV_LAYERS,
    blockwise_rejection_sparse_topk,
    dequantize_v41_paged_kv,
    triton_dequant_v41_paged_kv,
    triton_fused_hybrid_swa_commit_3stage,
    triton_fused_hybrid_swa_commit_compact_3stage,
    triton_record_verify_fused,
)
from sglang_dspine.deepseek_v4.runtime import (
    AUX_INDEX_LAYER,
    INDEX_LAYER,
    DSpine2RuntimeContext,
    DeepseekV4DSpine2DraftSampler,
    fast_kernels_enabled,
    union_l32_l36_indices_gpu,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


class DeepseekV4DSpine2Worker(BaseSpecWorker):
    """SGLang 1.0.0 `SpecV2` worker for DeepSeek-V4.1 `DSpine2` (`MXFP4 + FP8`, `B = 8`)."""

    def weight_update_runners(self) -> list[tuple[str, "ModelRunner"]]:
        return [("draft", self.draft_model_runner)] if self._hosts_draft else []

    @property
    def target_worker(self) -> TpModelWorker:
        return self._target_worker

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
        draft_worker_cls: type[TpModelWorker] = TpModelWorker,
    ) -> None:
        super().__init__()
        from sglang_dspine.spec import set_deepseek_v4_dspine2_active

        set_deepseek_v4_dspine2_active(True)

        self.server_args = server_args
        self.gpu_id = gpu_id
        self.nccl_port = nccl_port
        self._target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.page_size = get_schedule().page_size
        self.device = target_worker.device
        self._draft_worker = None
        self.draft_kv_ring = None  # Zero persistent draft KV, no DFLASH ring to transfer.
        self._hosts_draft = get_parallel().pp_group.is_last_rank
        if not self._hosts_draft:
            return

        self.draft_parallel_layout = resolve_draft_parallel_layout(
            model_draft_parallel_spec(
                target_worker.model_runner.spec_aux_config.draft_model_config,
                spec_algorithm=target_worker.model_runner.spec_algorithm,
                dspark_is_moe=True,
            )
        )
        self._is_pd_prefill = get_disagg().disaggregation_mode == "prefill"
        self._decode_graph_allowed = (
            get_exec().graph.cuda_graph_config.decode.backend != Backend.DISABLED
            and not self._is_pd_prefill
        )

        self._target_tp_rank = get_parallel().tp_rank
        load_group = get_pp_stage_load_group()
        with draft_pp_context(), self._draft_context():
            bundle = build_draft_tp_worker(
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                target_model_config=target_worker.model_runner.model_config,
                algo_label="DSPINE2",
                attention_backend_override=DSV4_DRAFT_ATTENTION_BACKEND,
                draft_worker_cls=draft_worker_cls,
                random_seed=target_worker.random_seed,
                load_group=load_group,
            )
        self._draft_worker = bundle.draft_worker
        self.draft_model_runner = bundle.draft_model_runner
        self.draft_model = bundle.draft_model
        self.dspine2_cfg: DeepseekV4DSpine2Config = self.draft_model.dspine2_cfg

        target_model_config = self._target_worker.model_runner.model_config
        self.draft_model.logits_mup_width_multiplier = getattr(
            target_model_config.hf_text_config, "logits_mup_width_multiplier", None
        )

        self.gamma = int(self.dspine2_cfg.gamma)
        self.verify_num_draft_tokens = int(self.dspine2_cfg.verify_num_draft_tokens)
        self.sample_from_anchor = True
        self.query_token_num = self.gamma
        self.speculative_num_draft_tokens = self.verify_num_draft_tokens
        self._mask_token_id = int(self.dspine2_cfg.mask_token_id)

        parallel = get_parallel()
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._draft_graph_group = (
            self.draft_parallel_layout.tp_group or parallel.tp_group
        )

        self._block_pos_offsets = build_block_pos_offsets(
            length=self.verify_num_draft_tokens, device=self.device
        )
        from sglang.srt.model_executor.forward_batch_info import enable_num_token_non_padded
        import os as _batch_env
        self._fast_draft_batch = _batch_env.getenv("SGLANG_DSPINE2_FAST_BATCH", "1") == "1"
        self._draft_nonpad = torch.empty(1,dtype=torch.int32,device=self.device) if enable_num_token_non_padded() else None
        self._draft_last_n=0
        self._direct_proposals = {}
        self._allow_direct = _batch_env.getenv("SGLANG_DSPINE2_DIRECT_GRAPH", "1") == "1"
        self._direct_checks = int(_batch_env.getenv("SGLANG_DSPINE2_DIRECT_CHECKS", "0"))
        self._fuse_stage = _batch_env.getenv("SGLANG_DSPINE2_FUSE_STAGE", "1") == "1"
        self._stage_logged = False
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=int(self.query_token_num), device=self.device
        )

        target_model = self._target_worker.model_runner.model
        lm_head = unwrap_lora_layer(getattr(target_model, "lm_head", None))
        if lm_head is None or not hasattr(lm_head, "weight"):
            raise RuntimeError(
                "DeepSeek-V4 DSpine2 requires target model to expose `lm_head` with `weight`."
            )
        self.draft_model.attach_shared_modules(
            embed_tokens=unwrap_lora_layer(
                self._resolve_target_embed_tokens(target_model)
            ),
            lm_head=lm_head,
        )

        self._target_is_dsv41 = target_model_type(self._target_worker) == "deepseek_v41"
        self._rejection_noise = (
            make_rejection_noise(self._target_worker.random_seed, self.device)
            if is_cuda()
            else None
        )
        self._draft_noise_key = int(self._target_worker.random_seed or 0) ^ 0x5A17D592
        self._draft_noise_offset = torch.zeros(
            (1,), dtype=torch.int64, device=torch.device(self.device)
        )
        self._draft_sampler: Optional[DeepseekV4DSpine2DraftSampler] = None
        self._draft_block_ids_buf: Optional[torch.Tensor] = None

        # Non-invasive Target sparse-index & predecessor hidden buffers
        self._sparse_topk = int(self.dspine2_cfg.sparse_topk)
        self._multi_index = self.dspine2_cfg.multi_index
        self._hybrid_swa = self.dspine2_cfg.hybrid_swa
        self._prefill_l36_raw_idx: Optional[torch.Tensor] = None
        self._prefill_l32_raw_idx: Optional[torch.Tensor] = None
        self._verify_l36_buf: Optional[torch.Tensor] = None
        self._verify_l32_buf: Optional[torch.Tensor] = None
        self._last_hidden: Optional[torch.Tensor] = None
        self._last_sparse_slots: Optional[torch.Tensor] = None
        self._swa_kv_pool: Optional[torch.Tensor] = None
        self._target_hooks_installed = False
        self._need_mamba_verify_commit = False

        if get_parallel().tp_rank == 0:
            logger.info(
                "Initialized DeepseekV4DSpine2Worker: model=%s, gamma=%d, "
                "verify_num_draft_tokens=%d, sparse_topk=%d, multi_index=%s, "
                "hybrid_swa=%s, pass1_topk_cand=%d",
                self.draft_model.__class__.__name__,
                self.gamma,
                self.verify_num_draft_tokens,
                self._sparse_topk,
                self._multi_index,
                self._hybrid_swa,
                self.dspine2_cfg.pass1_topk_cand,
            )

    @staticmethod
    def _resolve_target_embed_tokens(target_model):
        if hasattr(target_model, "get_input_embeddings"):
            return target_model.get_input_embeddings()
        return target_model.model.get_input_embeddings()

    @property
    def spec_v2_attn_backends(self) -> tuple:
        if not self._hosts_draft:
            return super().spec_v2_attn_backends
        return (
            self._target_worker.model_runner.attn_backend,
            self.draft_model_runner.attn_backend,
        )

    def __getattr__(self, name: str):
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self._target_worker, name)

    def _draft_context(self):
        return draft_tp_context(self.draft_parallel_layout)

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ) -> None:
        if not self._hosts_draft:
            return
        self._draft_worker.alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )

    def _install_non_invasive_target_hooks(self) -> None:
        """Install PyTorch hooks on `target_model` BEFORE `tp_worker.init_cuda_graphs()`."""
        if self._target_hooks_installed:
            return
        target_model = self._target_worker.model_runner.model
        device = torch.device(self.device)
        index_k = int(getattr(target_model.config, "index_topk", 512) or 512)

        # 1. Enable Target `[L21, L37, L38, L39]` aux hidden capture via official API
        if self.draft_model.aux_hidden_fusion is not None:
            if not hasattr(target_model, "set_dspark_layers_to_capture"):
                raise RuntimeError(
                    f"Target model {target_model.__class__.__name__} lacks set_dspark_layers_to_capture."
                )
            target_model.set_dspark_layers_to_capture(
                list(self.dspine2_cfg.target_layer_ids)
            )
            # Prewarm FP8 down-projection cache on regular allocator BEFORE Target CUDA Graph capture!
            with torch.no_grad():
                dummy_h = torch.zeros(
                    (1, int(self.dspine2_cfg.hidden_size)),
                    dtype=torch.bfloat16,
                    device=device,
                )
                dummy_aux = torch.zeros(
                    (
                        1,
                        len(self.dspine2_cfg.target_layer_ids),
                        int(self.dspine2_cfg.hidden_size),
                    ),
                    dtype=torch.bfloat16,
                    device=device,
                )
                _ = self.draft_model.aux_hidden_fusion(dummy_h, dummy_aux)

            aux_fusion = self.draft_model.aux_hidden_fusion
            num_aux = len(self.dspine2_cfg.target_layer_ids)
            hidden_dim = int(self.dspine2_cfg.hidden_size)

            def _logits_pre_hook(module, args, kwargs):
                if len(args) >= 5:
                    aux = args[4]
                else:
                    aux = kwargs.get("aux_hidden_states", None)
                if aux is None:
                    return None
                hidden_l40 = args[1] if len(args) >= 2 else kwargs["hidden_states"]
                if isinstance(aux, (list, tuple)):
                    if len(aux) == 0:
                        return None
                    aux_3d = torch.stack([t for t in aux], dim=1)
                elif isinstance(aux, torch.Tensor):
                    if aux.ndim == 2:
                        aux_3d = aux.view(aux.shape[0], num_aux, hidden_dim)
                    else:
                        aux_3d = aux
                else:
                    return None

                fused_hidden = aux_fusion(hidden_l40, aux_3d)
                # Satisfy LogitsProcessor._check_aux_hidden_states guard when we replace
                # packed `aux_hidden_states` with `hidden_states_before_norm = fused_hidden`.
                module._aux_hidden_states_checked = True
                new_kwargs = dict(kwargs)
                new_kwargs["hidden_states_before_norm"] = fused_hidden
                if len(args) >= 5:
                    new_args = list(args)
                    new_args[4] = None
                    if len(new_args) >= 6:
                        new_args[5] = fused_hidden
                        new_kwargs.pop("hidden_states_before_norm", None)
                    return tuple(new_args), new_kwargs
                new_kwargs["aux_hidden_states"] = None
                return args, new_kwargs

            target_model.logits_processor.register_forward_pre_hook(
                _logits_pre_hook, with_kwargs=True
            )

        # 2. Register forward hooks on Target Layer 36 (and Layer 32 for `union_l32_l36`)
        self._verify_l36_buf = torch.full(
            (8192, index_k), -1, dtype=torch.int32, device=device
        )

        def _make_sparse_hook(is_l32: bool):
            def _hook(_module, _args, _out):
                backend = get_attn_backend()
                meta = getattr(backend, "forward_metadata", None)
                if meta is None:
                    return
                core = getattr(meta, "core_attn_metadata", None)
                if core is None:
                    return
                raw_idx = core.sparse_raw_indices(1)
                if raw_idx is not None:
                    clipped = raw_idx[:, :index_k].clone()
                    if is_l32:
                        self._prefill_l32_raw_idx = clipped
                    else:
                        self._prefill_l36_raw_idx = clipped
                    return
                page_idx = core.sparse_page_indices(1)
                if page_idx is not None:
                    vbuf = self._verify_l32_buf if is_l32 else self._verify_l36_buf
                    n = int(page_idx.shape[0])
                    if vbuf is not None and n <= vbuf.shape[0]:
                        vbuf[:n].copy_(page_idx[:, :index_k])

            return _hook

        target_model.model.layers[INDEX_LAYER].register_forward_hook(
            _make_sparse_hook(is_l32=False)
        )
        if self._multi_index == "union_l32_l36":
            self._verify_l32_buf = torch.full(
                (8192, index_k), -1, dtype=torch.int32, device=device
            )
            target_model.model.layers[AUX_INDEX_LAYER].register_forward_hook(
                _make_sparse_hook(is_l32=True)
            )

        self._target_hooks_installed = True

    def init_attention_backends(self) -> None:
        if not self._hosts_draft:
            return
        self._install_non_invasive_target_hooks()
        with draft_pp_context(), self._draft_context():
            self._draft_worker.init_attention_backends()
        self._need_mamba_verify_commit = mambaish_config(
            self.model_runner.model_config
        ) is not None and hasattr(
            self.model_runner.attn_backend,
            "update_mamba_state_after_mtp_verify",
        )

    def _ensure_runtime_tables(self) -> None:
        if self._last_hidden is None:
            max_reqs = int(self.model_runner.req_to_token_pool.req_to_token.shape[0])
            hidden_size = int(self.dspine2_cfg.hidden_size)
            self._last_hidden = torch.zeros(
                (max_reqs, hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._last_sparse_slots = torch.full(
                (max_reqs, self._sparse_topk),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
        if self._hybrid_swa != "none" and self._swa_kv_pool is None:
            target_pool = self._target_worker.model_runner.token_to_kv_pool
            if getattr(target_pool, "request_window", None) is not None:
                buf0 = target_pool.request_window.state.kv_buffer[
                    target_pool._swa_local_layer_id(WINDOW_KV_LAYERS[0])
                ]
            else:
                buf0 = target_pool.get_swa_raw_buffer(WINDOW_KV_LAYERS[0])
            if getattr(target_pool, "uniform_fp8", False):
                swa_pool_size = int(
                    buf0.view(torch.float8_e4m3fn).reshape(-1, KV_HEAD_DIM).shape[0]
                )
            else:
                page_size = int(target_pool.get_swa_key_page_size())
                swa_pool_size = int(buf0.shape[0]) * page_size
            num_stages = int(self.draft_model.num_stages)
            self._swa_kv_pool = torch.zeros(
                (num_stages, swa_pool_size, KV_HEAD_DIM),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if get_parallel().tp_rank == 0:
                logger.info(
                    "Allocated DeepSeek-V4 DSpine2 Hybrid Own-SWA pool (mode=%s): shape=%s (%.1f MiB)",
                    self._hybrid_swa,
                    tuple(self._swa_kv_pool.shape),
                    self._swa_kv_pool.nbytes / (1024.0 * 1024.0),
                )

    def init_cuda_graphs(self) -> None:
        if not self._hosts_draft:
            return
        capture_decode_cuda_graph = self._decode_graph_allowed
        if is_cuda() and capture_decode_cuda_graph:
            available_mem = self._tp_sync.available_memory_gb(
                SpecTpSyncSite.DSPARK_MEM,
                self.device,
                self.gpu_id,
                group=self._draft_graph_group,
            )
            if available_mem < 1.0:
                capture_decode_cuda_graph = False
                logger.warning(
                    "Disabling DeepSeek-V4 DSpine2 draft CUDA Graph because only %.2f GB "
                    "GPU memory remains after target initialization.",
                    available_mem,
                )

        self._ensure_runtime_tables()
        # With a static verify width, every batch is a prefix of the same row plan.
        # Allocate once, before CUDA graph capture. Both tensors are private and immutable.
        import os
        self._dspine2_swa_req = None
        self._dspine2_prefill_fast = os.environ.get("SGLANG_DSPINE2_PREFILL_FAST", "1") == "1"
        if (
            os.environ.get("SGLANG_DSPINE2_STATIC_COMMIT", "1") == "1"
            and self._swa_kv_pool is not None and fast_kernels_enabled()
        ):
            width = int(self.verify_num_draft_tokens)
            rows = torch.arange(
                int(self._last_hidden.shape[0]) * width, dtype=torch.int32, device=self.device
            )
            self._dspine2_swa_req = rows // width
            self._dspine2_swa_col = rows % width
        with draft_pp_context(), self._draft_context():
            self.draft_model.ensure_vocab_and_fp8_caches()
            if capture_decode_cuda_graph:
                max_graph_bs = int(max(get_exec().graph.cuda_graph_config.decode.bs))
                n_tpl = min(max_graph_bs, int(self._last_hidden.shape[0]))
                tpl_ctx = DSpine2RuntimeContext(
                    target_pool=self._target_worker.model_runner.token_to_kv_pool,
                    target_req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                    req_pool_indices=torch.zeros(
                        (n_tpl,), dtype=torch.long, device=self.device
                    ),
                    anchor_positions=torch.zeros(
                        (n_tpl,), dtype=torch.long, device=self.device
                    ),
                    anchor_prev_hidden=self._last_hidden[:n_tpl],
                    anchor_sparse_slots=self._last_sparse_slots[:n_tpl],
                    causal_block=self.dspine2_cfg.causal_block,
                    block_size=self.gamma,
                    window_size=self.dspine2_cfg.sliding_window,
                    sparse_topk=self._sparse_topk,
                    draft_swa_kv_pool=self._swa_kv_pool,
                )
                self.draft_model.enable_static_graph_context(
                    tpl_ctx, max_bs=max_graph_bs
                )
                self._draft_sampler = DeepseekV4DSpine2DraftSampler(
                    model=self.draft_model,
                    gamma=self.gamma,
                    max_bs=max_graph_bs,
                    topk_cand=self.dspine2_cfg.pass1_topk_cand,
                    device=torch.device(self.device),
                    noise_key=self._draft_noise_key,
                    tp_sync=self._tp_sync,
                )
                self.draft_model_runner.capture_tail_hooks.append(
                    make_draft_sampler_capture_hook(self._draft_sampler)
                )
                draft_attn = getattr(self.draft_model_runner, "attn_backend", None)
                if (
                    draft_attn is not None
                    and draft_attn is not self._target_worker.model_runner.attn_backend
                    and self.draft_model._static_graph_bufs is not None
                ):
                    def _noop_draft_attn_meta(*_a, **_kw):
                        return None

                    draft_attn.init_forward_metadata_in_graph = _noop_draft_attn_meta
                    draft_attn.init_forward_metadata_out_graph = _noop_draft_attn_meta
                    draft_attn.init_forward_metadata = _noop_draft_attn_meta
            self._draft_worker.init_cuda_graphs(
                capture_decode_cuda_graph=capture_decode_cuda_graph
            )

    def dump_info_records(self) -> Optional[dict]:
        # No DSpark-specific observer. Scheduler metrics are reported separately.
        return None

    def clear_info_records(self) -> None:
        return None

    def clear_cache_pool(self) -> None:
        return

    def _commit_hybrid_swa(
        self,
        *,
        full_locs: torch.Tensor,
        final_hidden: torch.Tensor,
        positions: torch.Tensor,
        req_idx_per_tok: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> None:
        if self._hybrid_swa == "none" or full_locs.numel() == 0:
            return
        self._ensure_runtime_tables()
        target_pool = self._target_worker.model_runner.token_to_kv_pool
        if getattr(target_pool, "request_window", None) is not None:
            swa_locs = target_pool.request_window.row_loc(
                req_idx_per_tok, positions
            ).to(torch.long)
        else:
            swa_locs = target_pool.translate_loc_from_full_to_swa(
                full_locs.clamp_min(0)
            ).to(torch.long)
        pool_cap = int(self._swa_kv_pool.shape[1])
        valid = (full_locs >= 0) & (swa_locs >= 0) & (swa_locs < pool_cap)
        if valid_mask is not None:
            valid = valid & valid_mask

        layout = (
            "uniform_fp8"
            if getattr(target_pool, "uniform_fp8", False)
            else target_pool.get_swa_key_layout()
        )
        page_size = target_pool.get_swa_key_page_size()
        num_stages = int(self._swa_kv_pool.shape[0])

        if (
            final_hidden.is_cuda
            and fast_kernels_enabled()
            and num_stages == 3
            and final_hidden.shape[0] <= 4096
        ):
            raw_bufs = None
            if self._hybrid_swa == "residual":
                if getattr(target_pool, "request_window", None) is not None:
                    raw_bufs = [
                        target_pool.request_window.state.kv_buffer[
                            target_pool._swa_local_layer_id(WINDOW_KV_LAYERS[st])
                        ]
                        for st in range(3)
                    ]
                else:
                    raw_bufs = [
                        target_pool.get_swa_raw_buffer(WINDOW_KV_LAYERS[st])
                        for st in range(3)
                    ]
            if triton_fused_hybrid_swa_commit_3stage(
                draft_model=self.draft_model,
                final_hidden=final_hidden,
                positions=positions,
                swa_locs=swa_locs,
                swa_kv_pool=self._swa_kv_pool,
                raw_swa_buffers=raw_bufs,
                page_size=page_size,
                layout=layout,
                valid_mask=valid,
            ):
                return

        idx = valid.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return
        chunk = 4096
        for start in range(0, idx.numel(), chunk):
            sub = idx[start : start + chunk]
            s_locs = swa_locs.index_select(0, sub)
            h_sel = final_hidden.index_select(0, sub)
            pos_sel = positions.index_select(0, sub)
            proj_all = self.draft_model.project_hybrid_swa_all_stages(h_sel, pos_sel)
            for st in range(num_stages):
                proj = proj_all[st]
                if self._hybrid_swa == "residual":
                    if getattr(target_pool, "request_window", None) is not None:
                        buf = target_pool.request_window.state.kv_buffer[
                            target_pool._swa_local_layer_id(WINDOW_KV_LAYERS[st])
                        ]
                    else:
                        buf = target_pool.get_swa_raw_buffer(WINDOW_KV_LAYERS[st])
                    if buf.is_cuda and fast_kernels_enabled():
                        tgt_kv = triton_dequant_v41_paged_kv(
                            buf, s_locs, page_size, layout
                        )
                    else:
                        tgt_kv = dequantize_v41_paged_kv(buf, s_locs, page_size, layout)
                    proj = (tgt_kv.to(proj.dtype) + proj).to(torch.bfloat16)
                self._swa_kv_pool[st].index_copy_(0, s_locs, proj)

    def _record_prefill_state(
        self,
        batch: ScheduleBatch,
        final_hidden: Optional[torch.Tensor],
        token_indices: Optional[torch.Tensor] = None,
    ) -> None:
        if final_hidden is None:
            raise RuntimeError(
                "DeepSeek-V4 DSpine2 prefill expected target hidden states, got None."
            )
        raw_l36 = self._prefill_l36_raw_idx
        if raw_l36 is None:
            raise RuntimeError(
                "DeepSeek-V4 DSpine2 prefill did not capture Target Layer-36 sparse_raw_indices."
            )
        self._ensure_runtime_tables()

        fast_prefill = (
            getattr(self, "_dspine2_prefill_fast", False) and final_hidden.is_cuda
            and fast_kernels_enabled()
        )

        def _length_tensor(values):
            if isinstance(values, torch.Tensor):
                return values.to(device=self.device, dtype=torch.long, non_blocking=fast_prefill)
            if fast_prefill:
                return torch.tensor(values, dtype=torch.long, device="cpu", pin_memory=True).to(
                    device=self.device, non_blocking=True
                )
            return torch.tensor(values, device=self.device, dtype=torch.long)

        extend_lens_val = getattr(batch, "extend_lens", None)
        if extend_lens_val is None:
            extend_lens_val = getattr(batch, "extend_seq_lens", None)
        if extend_lens_val is None:
            extend_lens = batch.seq_lens.to(device=self.device, dtype=torch.long)
        else:
            extend_lens = _length_tensor(extend_lens_val)

        ends = torch.cumsum(extend_lens, dim=0)
        last_rows = ends - 1
        req_idx = batch.req_pool_indices.to(device=self.device, dtype=torch.long)
        if token_indices is not None:
            t_idx_sorted = token_indices.to(device=self.device, dtype=torch.long)
            last_hidden_rows = torch.searchsorted(t_idx_sorted, last_rows).clamp(
                0, max(final_hidden.shape[0] - 1, 0)
            )
        else:
            last_hidden_rows = last_rows
        self._last_hidden[req_idx] = final_hidden.index_select(0, last_hidden_rows).to(
            self._last_hidden.dtype
        )

        seq_lens = batch.seq_lens.to(device=self.device, dtype=torch.long)
        req_to_token = self.model_runner.req_to_token_pool.req_to_token
        max_col = req_to_token.shape[1] - 1

        def _map_raw_to_phys(raw_tensor: torch.Tensor) -> torch.Tensor:
            last_raw = raw_tensor.index_select(0, last_rows).to(torch.long)
            valid = (
                (last_raw >= 0) & (last_raw < seq_lens[:, None]) & (last_raw <= max_col)
            )
            phys = req_to_token[req_idx[:, None], last_raw.clamp(0, max_col)].to(
                torch.int32
            )
            return torch.where(valid, phys, torch.full_like(phys, -1))

        phys_l36 = _map_raw_to_phys(raw_l36)
        self._prefill_l36_raw_idx = None

        if self._multi_index == "union_l32_l36":
            raw_l32 = self._prefill_l32_raw_idx
            if raw_l32 is None:
                raise RuntimeError(
                    "DeepSeek-V4 DSpine2 union_l32_l36 prefill missing Layer-32 sparse_raw_indices."
                )
            phys_l32 = _map_raw_to_phys(raw_l32)
            self._prefill_l32_raw_idx = None
            phys_slots = union_l32_l36_indices_gpu(
                phys_l36, phys_l32, self._sparse_topk
            )
        else:
            phys_slots = phys_l36

        if phys_slots.shape[1] == self._sparse_topk:
            self._last_sparse_slots[req_idx] = phys_slots
        else:
            k_copy = min(phys_slots.shape[1], self._sparse_topk)
            self._last_sparse_slots[req_idx] = -1
            self._last_sparse_slots[req_idx, :k_copy] = phys_slots[:, :k_copy]

        if self._hybrid_swa != "none":
            if batch.out_cache_loc is None:
                raise RuntimeError(
                    "DeepSeek-V4 DSpine2 Hybrid Own-SWA prefill expected batch.out_cache_loc."
                )
            prefix_lens_val = getattr(batch, "prefix_lens", None)
            if prefix_lens_val is None:
                prefix_lens_t = (seq_lens - extend_lens).clamp_min(0)
            else:
                prefix_lens_t = _length_tensor(prefix_lens_val)
            starts = ends - extend_lens
            win = int(self.dspine2_cfg.sliding_window)
            n = int(final_hidden.shape[0])
            full_n = int(batch.out_cache_loc.numel())
            if (
                fast_prefill and n > 0 and batch.out_cache_loc.ndim == 1
                and ((token_indices is None and full_n == n) or
                     (token_indices is not None and token_indices.ndim == 1 and token_indices.numel() == n))
                and (n <= 2 * win * req_idx.numel() or token_indices is not None)
            ):
                # Preserve packed row order. In contrast to repeat_interleave and
                # nonzero, each intermediate count is known to the host in advance.
                row = (
                    torch.arange(n, device=self.device, dtype=torch.long)
                    if token_indices is None else t_idx_sorted.contiguous()
                )
                req = torch.searchsorted(ends, row, right=True).clamp_max_(req_idx.numel() - 1)
                end = ends.index_select(0, req)
                locs = batch.out_cache_loc.to(device=self.device, dtype=torch.long)
                self._commit_hybrid_swa(
                    full_locs=locs if token_indices is None else locs.index_select(0, row),
                    final_hidden=final_hidden,
                    positions=prefix_lens_t.index_select(0, req) + (row - starts.index_select(0, req)),
                    req_idx_per_tok=req_idx.index_select(0, req),
                    valid_mask=(row >= end - win) & (row < end),
                )
                return
            req_for_tok = torch.repeat_interleave(
                torch.arange(extend_lens.numel(), device=self.device, dtype=torch.long),
                extend_lens,
            )
            offset_in_ext = (
                torch.arange(req_for_tok.numel(), device=self.device, dtype=torch.long)
                - starts[req_for_tok]
            )
            tok_pos = prefix_lens_t[req_for_tok] + offset_in_ext
            win_w = int(self.dspine2_cfg.sliding_window)
            swa_keep_mask = offset_in_ext >= (extend_lens[req_for_tok] - win_w)
            out_locs = batch.out_cache_loc.to(device=self.device, dtype=torch.long)
            req_idx_per_tok = req_idx[req_for_tok]
            if token_indices is not None:
                t_idx = token_indices.to(device=self.device, dtype=torch.long)
                out_locs = out_locs.index_select(0, t_idx)
                tok_pos = tok_pos.index_select(0, t_idx)
                req_idx_per_tok = req_idx_per_tok.index_select(0, t_idx)
                swa_keep_mask = swa_keep_mask.index_select(0, t_idx)
            keep_idx = swa_keep_mask.nonzero(as_tuple=True)[0]
            self._commit_hybrid_swa(
                full_locs=out_locs.index_select(0, keep_idx),
                final_hidden=final_hidden.index_select(0, keep_idx),
                positions=tok_pos.index_select(0, keep_idx),
                req_idx_per_tok=req_idx_per_tok.index_select(0, keep_idx),
            )

    def _record_verify_state(
        self,
        *,
        batch: ScheduleBatch,
        final_hidden: Optional[torch.Tensor],
        verify_window: VerifyWindow,
        commit_lens: torch.Tensor,
        bs: int,
    ) -> None:
        if final_hidden is None:
            raise RuntimeError(
                "DeepSeek-V4 DSpine2 verify expected target hidden states, got None."
            )
        if self._verify_l36_buf is None:
            raise RuntimeError(
                "DeepSeek-V4 DSpine2 verify missing Layer-36 sparse slot buffer."
            )
        self._ensure_runtime_tables()
        verify_w = int(self.verify_num_draft_tokens)
        has_union = self._multi_index == "union_l32_l36"

        if (
            final_hidden.is_cuda
            and fast_kernels_enabled()
            and int(self._verify_l36_buf.shape[1]) == 512
            and (
                not has_union
                or (
                    self._verify_l32_buf is not None
                    and int(self._verify_l32_buf.shape[1]) == 512
                    and self._sparse_topk <= 1024
                )
            )
        ):
            triton_record_verify_fused(
                req_pool_indices=batch.req_pool_indices[:bs],
                commit_lens=commit_lens[:bs],
                qo_indptr_device=None,
                final_hidden=final_hidden,
                hidden_is_compact=False,
                verify_l36_buf=self._verify_l36_buf,
                verify_l32_buf=self._verify_l32_buf if has_union else None,
                dst_last_hidden=self._last_hidden,
                dst_last_sparse_slots=self._last_sparse_slots,
                bs=bs,
                verify_w=verify_w,
                sparse_topk=self._sparse_topk,
                run_compact=False,
                has_union_l32=has_union,
            )
        else:
            req_idx = batch.req_pool_indices[:bs].to(
                device=self.device, dtype=torch.long
            )
            clamped = (
                commit_lens[:bs]
                .to(device=self.device, dtype=torch.long)
                .clamp(1, verify_w)
            )
            rows = torch.arange(bs, device=self.device, dtype=torch.long) * verify_w + (
                clamped - 1
            )
            self._last_hidden[req_idx] = final_hidden.index_select(0, rows).to(
                self._last_hidden.dtype
            )
            l36_slots = self._verify_l36_buf.index_select(0, rows).to(torch.int32)
            if has_union and self._verify_l32_buf is not None:
                l32_slots = self._verify_l32_buf.index_select(0, rows).to(torch.int32)
                self._last_sparse_slots[req_idx] = union_l32_l36_indices_gpu(
                    l36_slots, l32_slots, self._sparse_topk
                )
            else:
                k_copy = min(l36_slots.shape[1], self._sparse_topk)
                self._last_sparse_slots[req_idx, :k_copy] = l36_slots[:, :k_copy]

        if self._hybrid_swa != "none":
            n_active = bs * verify_w
            # Reuse the existing kernel even for a dense verify window. It resolves
            # rows, commit bounds and SWA addresses in the scatter itself, without
            # materializing a mask or converting request/length vectors on each step.
            plan = getattr(self, "_dspine2_swa_req", None)
            if plan is not None and n_active > plan.numel():
                rows = torch.arange(n_active, dtype=torch.int32, device=self.device)
                self._dspine2_swa_req = rows // verify_w
                self._dspine2_swa_col = rows % verify_w
                plan = self._dspine2_swa_req
            if (
                plan is not None and final_hidden.is_cuda and n_active <= plan.numel()
                and final_hidden.shape[0] >= n_active
                and verify_window.positions_2d.shape[1] == verify_w
                and verify_window.verify_cache_loc.numel() >= n_active
                and triton_fused_hybrid_swa_commit_compact_3stage(
                    draft_model=self.draft_model,
                    target_pool=self._target_worker.model_runner.token_to_kv_pool,
                    compact_hidden=final_hidden[:n_active],
                    positions=verify_window.positions_2d[:bs].reshape(-1).contiguous(),
                    full_locs=verify_window.verify_cache_loc[:n_active].contiguous(),
                    req_id=plan,
                    within=self._dspine2_swa_col,
                    req_pool_indices=batch.req_pool_indices[:bs].contiguous(),
                    commit_lens=commit_lens[:bs].contiguous(),
                    swa_kv_pool=self._swa_kv_pool,
                    bs=bs,
                    verify_w=verify_w,
                    n_active_rows=n_active,
                )
            ):
                return

            req_idx = batch.req_pool_indices[:bs].to(
                device=self.device, dtype=torch.long
            )
            clamped = (
                commit_lens[:bs]
                .to(device=self.device, dtype=torch.long)
                .clamp(1, verify_w)
            )
            commit_mask = (
                torch.arange(verify_w, device=self.device, dtype=torch.long)[None, :]
                < clamped[:, None]
            )
            n_active = bs * verify_w
            self._commit_hybrid_swa(
                full_locs=verify_window.verify_cache_loc[:n_active],
                final_hidden=final_hidden[:n_active],
                positions=verify_window.positions_2d[:bs].reshape(-1),
                req_idx_per_tok=req_idx[:, None].expand(bs, verify_w).reshape(-1),
                valid_mask=commit_mask.reshape(-1),
            )

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        *,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> GenerationBatchResult:
        if not self._hosts_draft:
            batch_output = self._target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
            batch_output.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)
            return batch_output
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            return self._forward_prefill(batch, on_publish, pp_proxy_tensors)
        return self._forward_decode(batch, on_publish, grammar_barrier)

    def _decode_idle_result(self, *, on_publish) -> GenerationBatchResult:
        next_draft_input = make_draft_input_v2(
            bonus_tokens=torch.empty((0,), device=self.device, dtype=torch.int64),
            new_seq_lens=torch.empty((0,), device=self.device, dtype=torch.int64),
        )
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.empty((0,), dtype=torch.int64, device=self.device),
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            block_accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            can_run_cuda_graph=False,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=next_draft_input.new_seq_lens,
        )

    def _forward_prefill(
        self,
        batch: ScheduleBatch,
        on_publish,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_idle():
            if get_parallel().attn_dp_enabled:
                self._target_worker.forward_batch_generation(
                    batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                    capture_hidden_mode=CaptureHiddenMode.FULL,
                )
            return self._decode_idle_result(on_publish=on_publish)

        batch_output = self._target_worker.forward_batch_generation(
            batch,
            pp_proxy_tensors=pp_proxy_tensors,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        logits_output = batch_output.logits_output
        next_token_ids = batch_output.next_token_ids
        self._tp_sync.sync(SpecTpSyncSite.DSPARK_TARGET, next_token_ids)
        new_seq_lens = batch.seq_lens
        batch_output.new_seq_lens = new_seq_lens
        if on_publish is not None:
            on_publish(batch_output.new_seq_lens)

        with self._draft_context():
            self._record_prefill_state(
                batch,
                final_hidden=logits_output.hidden_states,
                token_indices=getattr(
                    logits_output, "hidden_states_token_indices", None
                ),
            )
        logits_output.hidden_states = None
        if hasattr(logits_output, "hidden_states_token_indices"):
            logits_output.hidden_states_token_indices = None

        batch_output.next_draft_input = make_draft_input_v2(
            bonus_tokens=next_token_ids,
            new_seq_lens=new_seq_lens,
        )
        return batch_output

    def _ensure_draft_block_ids_buf(self, bs: int) -> torch.Tensor:
        if self._draft_block_ids_buf is None or self._draft_block_ids_buf.shape[0] < bs:
            cap = max(256, int(bs))
            self._draft_block_ids_buf = torch.full(
                (cap, self.gamma),
                self._mask_token_id,
                dtype=torch.int64,
                device=self.device,
            )
        buf = self._draft_block_ids_buf[:bs]
        if self.gamma > 1:
            buf[:, 1:].fill_(self._mask_token_id)
        return buf

    def _propose_draft_block(
        self,
        *,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        verify_window: VerifyWindow,
        bs: int,
        sampling_info,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 3-stage DSpine2 draft + Pass-1 Top-K + Tail walk (Direct CUDA Graph or eager)."""
        self._ensure_runtime_tables()
        sampler = self._draft_sampler
        runner = self.draft_model_runner
        graph_runner = getattr(runner, "decode_cuda_graph_runner", None)
        use_static_bufs = self.draft_model._static_graph_bufs is not None

        from sglang.srt.model_executor.runner_backend_utils.replay_hooks import has_replay_hooks

        is_all_greedy = bool(sampling_info is None or sampling_info.is_all_greedy)
        overlap_enabled = bool(
            getattr(getattr(runner, "server_args", None), "enable_overlap_schedule", False)
            or getattr(
                getattr(self._target_worker.model_runner, "server_args", None),
                "enable_overlap_schedule",
                False,
            )
        )
        cap_bs = (
            int(self.draft_model._static_graph_bufs["cap_bs"])
            if use_static_bufs
            else 0
        )
        direct_ok = (
            self._allow_direct
            and sampler is not None
            and use_static_bufs
            and graph_runner is not None
            and not overlap_enabled
            and not has_replay_hooks()
            and not get_parallel().attn_dp_enabled
            and self.gamma >= 1
            and 0 < bs <= cap_bs
            and type(graph_runner.backend).__name__ == "FullCudaGraphBackend"
            and not getattr(batch, "return_logprob", False)
            and not getattr(batch, "has_grammar", False)
        )
        token = (bs, is_all_greedy)
        state = self._direct_proposals.get(token) if direct_ok else None
        if state is not None and state[0] is not graph_runner:
            self._direct_proposals.clear()
            state = None
        validate = state is not None and state[2] < self._direct_checks

        # Fast Direct CUDA Graph Replay path (single Triton staging launch + direct replay)
        if state is not None:
            n = bs * self.gamma
            pad_bs = int(getattr(state[1], "size", bs))
            if validate:
                initial_offset = sampler.noise_offset.clone()
            fused_ok = False
            if self._fuse_stage:
                from .draft_staging import stage_draft_graph_inputs

                fused_ok = stage_draft_graph_inputs(
                    self,
                    batch,
                    draft_input,
                    verify_window,
                    bs,
                    sampling_info,
                    graph_runner.buffers,
                    ref_nonpad=state[3],
                    pad_bs=pad_bs,
                )
            if not fused_ok:
                draft_block_ids = self._ensure_draft_block_ids_buf(bs)
                bonus_1d = draft_input.bonus_tokens.view(-1)[:bs].to(
                    device=self.device, dtype=torch.int64
                )
                draft_block_ids[:, 0].copy_(bonus_1d)
                draft_positions = verify_window.positions_2d[:bs, : self.gamma].reshape(-1)
                self.draft_model.stage_static_graph_context_direct(
                    target_pool=self._target_worker.model_runner.token_to_kv_pool,
                    target_req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                    draft_swa_kv_pool=self._swa_kv_pool,
                    req_pool_indices=batch.req_pool_indices[:bs],
                    anchor_positions=batch.seq_lens[:bs],
                    hidden_source=self._last_hidden,
                    sparse_source=self._last_sparse_slots,
                    indirect_tables=True,
                    bs=bs,
                    pad_bs=pad_bs,
                )
                sampler.stage_sampling_params(bs=bs, sampling_info=sampling_info)
                buffers = graph_runner.buffers
                buffers.input_ids[:n].copy_(draft_block_ids.flatten())
                buffers.positions[:n].copy_(draft_positions)
                nonpad = getattr(buffers, "num_token_non_padded", None)
                if torch.is_tensor(nonpad) and state[3] is not None:
                    nonpad.copy_(state[3])
            elif not self._stage_logged:
                self._stage_logged = True
                if self._target_tp_rank == 0:
                    logger.info("DSpine2 fused draft staging + direct CUDA graph replay active (gamma=%d)", self.gamma)

            with graph_runner.model_context(), graph_runner.backend.replay_session():
                graph_runner.backend.replay(state[1], None)
            ran_graph = True

            if not validate:
                draft_tokens = sampler.out[:n].view(bs, self.gamma)
                verify_ids_2d = sampler.verify_ids[:bs]
                topk_ids = sampler.topk_ids[:bs]
                topk_logits = sampler.topk_logits[:bs]
                greedy_mask = sampler.greedy_mask[:bs]
                return draft_tokens, verify_ids_2d, topk_ids, topk_logits, greedy_mask

            ctx_bufs = self.draft_model._static_graph_bufs
            pad_n = pad_bs * self.gamma

            def _snap_inputs():
                inp = {
                    "in_ids": graph_runner.buffers.input_ids[:n].clone(),
                    "in_pos": graph_runner.buffers.positions[:pad_n].clone(),
                    "in_req": ctx_bufs["req_pool_indices"][:pad_bs].clone(),
                    "in_anc_pos": ctx_bufs["anchor_positions"][:pad_bs].clone(),
                    "in_prev_h": ctx_bufs["anchor_prev_hidden"][:bs].clone(),
                    "in_sparse": ctx_bufs["anchor_sparse_slots"][:bs].clone(),
                    "in_temp": sampler.step_temperatures[:bs].clone(),
                    "in_greedy": sampler.greedy_mask[:bs].clone(),
                }
                np_t = getattr(graph_runner.buffers, "num_token_non_padded", None)
                if torch.is_tensor(np_t):
                    inp["in_nonpad"] = np_t.clone()
                return inp

            def _snap_outputs():
                return {
                    "out": sampler.out[:n].clone(),
                    "verify": sampler.verify_ids[:bs].clone(),
                    "ids": sampler.topk_ids[:bs].clone(),
                    "logits": sampler.topk_logits[:bs].clone(),
                    "offset": sampler.noise_offset.clone(),
                }

            actual_in = _snap_inputs()
            actual = _snap_outputs()
            sampler.noise_offset.copy_(initial_offset)

        # Normal path (first encounter of shape, parity validation, or fallback)
        def _run_normal_proposal():
            draft_block_ids = self._ensure_draft_block_ids_buf(bs)
            b1d = draft_input.bonus_tokens.view(-1)[:bs].to(
                device=self.device, dtype=torch.int64
            )
            draft_block_ids[:, 0].copy_(b1d)
            draft_positions = verify_window.positions_2d[:bs, : self.gamma].reshape(-1)
            if use_static_bufs:
                pad_bs_loc = bs
                if graph_runner is not None:
                    if hasattr(graph_runner, "_pad_to_bucket") and hasattr(graph_runner, "capture_bs"):
                        pad_bs_loc = int(graph_runner._pad_to_bucket(bs, graph_runner.capture_bs))
                    elif hasattr(graph_runner, "pad_bs"):
                        pad_bs_loc = int(graph_runner.pad_bs(bs))
                self.draft_model.stage_static_graph_context_direct(
                    target_pool=self._target_worker.model_runner.token_to_kv_pool,
                    target_req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                    draft_swa_kv_pool=self._swa_kv_pool,
                    req_pool_indices=batch.req_pool_indices[:bs],
                    anchor_positions=batch.seq_lens[:bs],
                    hidden_source=self._last_hidden,
                    sparse_source=self._last_sparse_slots,
                    indirect_tables=True,
                    bs=bs,
                    pad_bs=pad_bs_loc,
                )
            else:
                req_idx = batch.req_pool_indices[:bs].to(
                    device=self.device, dtype=torch.long
                )
                live_ctx = DSpine2RuntimeContext(
                    target_pool=self._target_worker.model_runner.token_to_kv_pool,
                    target_req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                    req_pool_indices=req_idx,
                    anchor_positions=batch.seq_lens[:bs],
                    anchor_prev_hidden=self._last_hidden.index_select(0, req_idx),
                    anchor_sparse_slots=self._last_sparse_slots.index_select(0, req_idx),
                    causal_block=self.dspine2_cfg.causal_block,
                    block_size=self.gamma,
                    window_size=self.dspine2_cfg.sliding_window,
                    sparse_topk=self._sparse_topk,
                    draft_swa_kv_pool=self._swa_kv_pool,
                )
                self.draft_model.set_runtime_context(live_ctx)

            if sampler is not None:
                sampler.stage_sampling_params(bs=bs, sampling_info=sampling_info)

            from sglang.srt.model_executor.forward_batch_info import ForwardBatch
            from sglang.srt.model_executor.forward_mode import ForwardMode

            if (
                self._fast_draft_batch
                and use_static_bufs
                and not get_parallel().attn_dp_enabled
                and not runner.attn_backend.needs_cpu_seq_lens
                and sampler is not None
            ):
                n_loc = bs * self.gamma
                nonpad_loc = self._draft_nonpad
                if nonpad_loc is not None and n_loc != self._draft_last_n:
                    nonpad_loc.fill_(n_loc)
                    self._draft_last_n = n_loc
                draft_fb = ForwardBatch(
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    batch_size=bs,
                    input_ids=draft_block_ids.flatten(),
                    req_pool_indices=batch.req_pool_indices,
                    seq_lens=batch.seq_lens,
                    seq_lens_sum=None,
                    seq_lens_cpu=None,
                    max_seq_len_host=getattr(batch, "max_seq_len_host", None),
                    out_cache_loc=verify_window.verify_cache_loc[:n_loc],
                    positions=draft_positions,
                    spec_algorithm=runner.spec_algorithm,
                    spec_info=self._draft_block_spec_info,
                    capture_hidden_mode=CaptureHiddenMode.NULL,
                    global_num_token_non_padded=nonpad_loc,
                    global_num_token_non_padded_cpu=n_loc,
                )
                verify_window.iteration_ids.bind(
                    draft_fb, runner.runner_ids, cols=slice(0, self.gamma)
                )
                draft_fb.can_run_decode_cuda_graph = batch.can_run_decode_cuda_graph
                draft_fb.is_extend_in_batch = batch.is_extend_in_batch
                draft_fb.dp_spec_prefill_coordination_applied = (
                    batch.dp_spec_prefill_coordination_applied
                )
                draft_fb.num_token_non_padded = nonpad_loc
                draft_fb.num_token_non_padded_cpu = n_loc
                res = runner.forward(draft_fb)
                return res.logits_output, bool(res.can_run_graph), b1d

            orig_input_ids = batch.input_ids
            orig_out_cache_loc = batch.out_cache_loc
            orig_spec_info = batch.spec_info
            orig_forward_mode = batch.forward_mode
            try:
                batch.input_ids = draft_block_ids.reshape(-1)
                batch.out_cache_loc = verify_window.verify_cache_loc_2d[
                    :bs, : self.gamma
                ].reshape(-1)
                batch.spec_info = self._draft_block_spec_info
                batch.forward_mode = ForwardMode.TARGET_VERIFY
                batch.spec_info.positions = draft_positions
                draft_forward_batch = ForwardBatch.init_new(
                    batch,
                    runner,
                    capture_hidden_mode=CaptureHiddenMode.NULL,
                    return_hidden_states_before_norm=False,
                )
                worker_out = self._draft_worker.forward_batch_generation(
                    batch=None, forward_batch=draft_forward_batch, is_verify=True
                )
                if isinstance(worker_out, tuple):
                    lo, rg = worker_out[0], bool(worker_out[2])
                else:
                    lo = worker_out.logits_output
                    rg = bool(worker_out.can_run_cuda_graph)
                return lo, rg, b1d
            finally:
                batch.input_ids = orig_input_ids
                batch.out_cache_loc = orig_out_cache_loc
                batch.spec_info = orig_spec_info
                batch.forward_mode = orig_forward_mode
                if not use_static_bufs:
                    self.draft_model.set_runtime_context(None)

        logits_out, ran_graph, bonus_1d = _run_normal_proposal()

        if direct_ok and ran_graph:
            key = graph_runner._replay_graph_key
            if state is None:
                nonpad_src = getattr(graph_runner.buffers, "num_token_non_padded", None)
                self._direct_proposals[token] = [
                    graph_runner,
                    key,
                    0,
                    nonpad_src.clone() if torch.is_tensor(nonpad_src) else None,
                ]
                if self._direct_checks <= 0 and self._target_tp_rank == 0:
                    logger.info("Direct draft graph learned shape=%s", token)
            elif validate:
                ref_in = _snap_inputs()
                ref = _snap_outputs()
                control = None
                if state[2] == 0:
                    sampler.noise_offset.copy_(initial_offset)
                    _run_normal_proposal()
                    control = _snap_outputs()

                # 1. Require 100% bit-for-bit equality on ALL staged graph input buffers & RNG offset
                in_exact = torch.eq(actual["offset"], ref["offset"]).all()
                if actual_in is not None and ref_in is not None:
                    for ik in actual_in:
                        in_exact = in_exact & torch.eq(actual_in[ik], ref_in[ik]).all()

                # 2. Check output equivalence, accounting for any inherent in-graph splitK/AllReduce 1-ULP jitter.
                # Slots 1..gamma-1 are autoregressive (a 1-ULP BF16 tie swap at slot 0 or 1 changes the
                # conditioning token for subsequent Tail steps even between two normal replays), whereas
                # Slot-0 Top-1 score `logits[:, 0, 0]` is non-autoregressive and invariant up to 1-ULP jitter.
                dn_tok_mismatch = (actual["out"] != ref["out"]).sum()
                dn_s0_diff = (actual["logits"][:, 0, 0] - ref["logits"][:, 0, 0]).abs().max()
                if control is not None:
                    nn_tok_mismatch = (ref["out"] != control["out"]).sum()
                    nn_logit_diff = (ref["logits"] - control["logits"]).abs().max()
                    nn_s0_diff = (ref["logits"][:, 0, 0] - control["logits"][:, 0, 0]).abs().max()
                    state.append(int(nn_tok_mismatch.item() > 0 or nn_logit_diff.item() > 0.0))
                    state.append(float(nn_s0_diff.item()))
                    if self._target_tp_rank == 0:
                        logger.info(
                            "Direct draft calibration shape=%s in_exact=%s dn_tok_diff=%d nn_tok_diff=%d dn_s0_logit=%.4f nn_s0_logit=%.4f",
                            token,
                            bool(in_exact.item()),
                            int(dn_tok_mismatch.item()),
                            int(nn_tok_mismatch.item()),
                            float(dn_s0_diff.item()),
                            float(nn_s0_diff.item()),
                        )
                has_graph_jitter = bool(state[4]) if len(state) > 4 else False
                if not has_graph_jitter:
                    out_ok = (
                        torch.eq(actual["out"], ref["out"]).all()
                        & torch.eq(actual["verify"], ref["verify"]).all()
                    )
                else:
                    # IEEE BF16 has 7 mantissa bits (1 ULP <= |x| / 64); allow 8 BF16 ULPs
                    # relative to Slot-0 top-1 magnitude (or 6x calibrated normal-vs-normal jitter).
                    s0_mag = ref["logits"][:, 0, 0].abs().max().clamp_min(4.0)
                    base_tol = max(1.25, 6.0 * (float(state[5]) if len(state) > 5 else 0.25))
                    s0_tol = torch.maximum(s0_mag * 0.125, torch.tensor(base_tol, device=s0_mag.device))
                    jitter_ok = (dn_s0_diff <= s0_tol) & torch.isfinite(actual["logits"]).all()
                    out_ok = (
                        torch.eq(actual["verify"][:, 0], ref["verify"][:, 0]).all()
                        & torch.eq(actual["verify"][:, 1:], actual["out"].view(bs, self.gamma)).all()
                        & jitter_ok
                    )

                matched = in_exact & out_ok
                if state[1] != key:
                    matched.zero_()
                flag = matched.to(dtype=torch.int32)
                torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
                if not flag.item():
                    in_diffs = {}
                    if actual_in is not None and ref_in is not None:
                        for ik in actual_in:
                            dm = actual_in[ik] != ref_in[ik]
                            if dm.any().item():
                                in_diffs[ik] = int(dm.sum().item())
                    out_diffs = {}
                    for ok in ("out", "verify", "offset", "ids", "logits"):
                        dm = actual[ok] != ref[ok]
                        if dm.any().item():
                            out_diffs[ok] = (
                                int(dm.sum().item()),
                                float((actual[ok].float() - ref[ok].float()).abs().max().item()),
                            )
                    logger.warning(
                        "Disabling direct draft graph after parity mismatch rank=%d shape=%s key_eq=%s in_diffs=%s out_diffs=%s",
                        self._target_tp_rank,
                        token,
                        state[1] == key,
                        in_diffs,
                        out_diffs,
                    )
                    self._allow_direct = False
                else:
                    state[2] += 1
                    if state[2] == self._direct_checks and self._target_tp_rank == 0:
                        logger.info(
                            "Direct draft parity verified shape=%s steps=%d jitter=%s",
                            token,
                            state[2],
                            has_graph_jitter,
                        )

        if sampler is not None and ran_graph:
            draft_tokens = sampler.out[: bs * self.gamma].view(bs, self.gamma)
            verify_ids_2d = sampler.verify_ids[:bs]
            topk_ids = sampler.topk_ids[:bs]
            topk_logits = sampler.topk_logits[:bs]
            greedy_mask = sampler.greedy_mask[:bs]
            return draft_tokens, verify_ids_2d, topk_ids, topk_logits, greedy_mask

        # Eager proposal fallback
        if is_all_greedy:
            greedy_mask = torch.ones(
                (bs,), dtype=torch.bool, device=torch.device(self.device)
            )
            step_temps = None
        else:
            temps = sampling_info.temperatures[:bs].reshape(-1).to(torch.float32)
            greedy_mask = temps < 1.0e-5
            step_temps = torch.where(greedy_mask, torch.zeros_like(temps), temps)

        draft_tokens, verify_ids_2d, topk_ids, topk_logits = (
            self.draft_model.sample_dspine2_tokens_eager(
                hidden_states=logits_out.hidden_states,
                anchor_ids=bonus_1d,
                step_temperatures=step_temps,
                noise_key=self._draft_noise_key,
                noise_offset=self._draft_noise_offset
                if step_temps is not None
                else None,
            )
        )
        draft_tokens = self._tp_sync.sync(SpecTpSyncSite.DSPARK_DRAFT, draft_tokens)
        verify_ids_2d[:, 1:].copy_(draft_tokens)
        return draft_tokens, verify_ids_2d, topk_ids, topk_logits, greedy_mask

    def _run_target_verify(
        self,
        *,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        verify_ids_2d: torch.Tensor,
        verify_window: VerifyWindow,
        sampling_info,
    ) -> TargetVerifyResult:
        verify_w = self.verify_num_draft_tokens
        verify_input = DFlashVerifyInput(
            draft_token=verify_ids_2d.reshape(-1),
            positions=verify_window.positions_2d.reshape(-1),
            draft_token_num=verify_w,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            live_seq_lens_cpu=batch.seq_lens_cpu,
            iteration_ids=verify_window.iteration_ids,
        )
        batch.out_cache_loc = verify_window.verify_cache_loc
        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        if getattr(
            self._target_worker.model_runner.attn_backend, "needs_cpu_seq_lens", True
        ):
            if seq_lens_cpu_backup is not None:
                batch.seq_lens_cpu = seq_lens_cpu_backup + verify_w
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            elif draft_input.nxt_kv_lens_cpu is not None:
                batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
                batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)

        if verify_input.live_seq_lens_cpu is None and self._target_is_dsv41:
            verify_input.candidate_max_seq_len_upper_bound = (
                candidate_request_length_bound(batch.reqs, verify_w)
            )
        verify_forward_batch, _ = verify_input.prepare_for_verify(
            batch, self._target_worker
        )
        batch.seq_lens_cpu = seq_lens_cpu_backup
        batch.seq_lens_sum = seq_lens_sum_backup

        target_out = self._target_worker.forward_batch_generation(
            batch=None,
            forward_batch=verify_forward_batch,
            is_verify=True,
            skip_attn_backend_init=True,
        )
        if sampling_info is not None:
            apply_dflash_verify_logits_adjustments(
                next_token_logits=target_out.logits_output.next_token_logits,
                sampling_info=sampling_info,
                draft_token_num=verify_w,
            )
        return TargetVerifyResult(
            logits_output=target_out.logits_output,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
        )

    def _accept_verified_tokens(
        self,
        *,
        batch: ScheduleBatch,
        verify_ids_2d: torch.Tensor,
        target_logits: torch.Tensor,
        draft_tokens: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_logits: torch.Tensor,
        greedy_mask: torch.Tensor,
        prefix_lens: torch.Tensor,
        sampling_info,
    ) -> AcceptOuts:
        bs = int(verify_ids_2d.shape[0])
        verify_w = int(self.verify_num_draft_tokens)

        if sampling_info is None or sampling_info.is_all_greedy:
            correct_len, bonus, cap_trim_lens = AcceptGreedy.execute(
                candidates=verify_ids_2d,
                target_logits=target_logits,
                verify_num_draft_tokens=verify_w,
                cutoff_verify_lens=None,
            )
            return build_accept_outs(
                correct_len=correct_len,
                bonus=bonus,
                cap_trim_lens=cap_trim_lens,
                prefix_lens=prefix_lens,
                draft_tokens=draft_tokens,
                gamma=self.gamma,
                verify_num_draft_tokens=verify_w,
                tp_sync=self._tp_sync,
                sync_site=SpecTpSyncSite.DSPARK_ACCEPT_GREEDY,
            )

        pure_temp_sampling = (
            self._rejection_noise is not None
            and not sampling_info.is_any_greedy
            and not sampling_info.need_top_k_sampling
            and not sampling_info.need_top_p_sampling
            and not getattr(sampling_info, "need_min_p_sampling", False)
            and verify_logits_adjustments_are_noop(sampling_info)
            and not batch.has_grammar
        )
        if pure_temp_sampling:
            temps = sampling_info.temperatures[:bs].reshape(-1).to(torch.float32)
            correct_len, bonus, cap_trim_lens = blockwise_rejection_sparse_topk(
                candidates=verify_ids_2d,
                target_logits=target_logits,
                draft_topk_ids=topk_ids,
                draft_topk_logits=topk_logits,
                target_temperatures=temps,
                draft_temperatures=temps,
                noise=self._rejection_noise,
            )
            return build_accept_outs(
                correct_len=correct_len,
                bonus=bonus,
                cap_trim_lens=cap_trim_lens,
                prefix_lens=prefix_lens,
                draft_tokens=draft_tokens,
                gamma=self.gamma,
                verify_num_draft_tokens=verify_w,
                tp_sync=self._tp_sync,
                sync_site=SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
            )

        # General mixed greedy/top-k/top-p/min-p/penalties/grammar path
        target_vocab = int(target_logits.shape[-1])
        target_probs = build_speculative_verify_target_probs(
            next_token_logits=target_logits,
            sampling_info=sampling_info,
            draft_token_num=verify_w,
        ).view(bs, verify_w, target_vocab)

        temps = sampling_info.temperatures[:bs].reshape(-1).to(torch.float32)
        safe_temps = torch.where(greedy_mask, torch.ones_like(temps), temps)
        cand_probs = torch.softmax(
            topk_logits.float() / safe_temps.view(bs, 1, 1), dim=-1
        )
        draft_probs = torch.zeros(
            (bs, verify_w, target_vocab),
            dtype=torch.float32,
            device=target_logits.device,
        )
        draft_probs[:, : self.gamma, :].scatter_(
            -1, topk_ids.clamp(0, target_vocab - 1), cand_probs
        )
        s_correct, s_bonus, s_trim = AcceptSampling.execute(
            candidates=verify_ids_2d,
            target_probs=target_probs.view(bs * verify_w, target_vocab),
            draft_probs=draft_probs.view(bs * verify_w, target_vocab),
            verify_num_draft_tokens=verify_w,
        )
        if bool(greedy_mask.any()):
            g_correct, g_bonus, g_trim = AcceptGreedy.execute(
                candidates=verify_ids_2d,
                target_logits=target_logits,
                verify_num_draft_tokens=verify_w,
                cutoff_verify_lens=None,
            )
            correct_len, bonus, cap_trim_lens = SelectMixedAccept.execute(
                greedy_mask=greedy_mask,
                greedy_correct_len=g_correct,
                greedy_bonus=g_bonus,
                greedy_trim=g_trim,
                sampled_correct_len=s_correct,
                sampled_bonus=s_bonus,
                sampled_trim=s_trim,
            )
        else:
            correct_len, bonus, cap_trim_lens = s_correct, s_bonus, s_trim
        return build_accept_outs(
            correct_len=correct_len,
            bonus=bonus,
            cap_trim_lens=cap_trim_lens,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            gamma=self.gamma,
            verify_num_draft_tokens=verify_w,
            tp_sync=self._tp_sync,
            sync_site=SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
        )

    def _forward_decode(
        self,
        batch: ScheduleBatch,
        on_publish,
        grammar_barrier=None,
    ) -> GenerationBatchResult:
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError(
                "DeepseekV4DSpine2Worker expected DFlashDraftInputV2 state on decode batch."
            )

        if batch.forward_mode.is_idle():
            return self._decode_idle_result(on_publish=on_publish)

        batch.seq_lens.record_stream(
            torch.get_device_module(self.device).current_stream()
        )
        bs = len(batch.seq_lens)
        prefix_lens = batch.seq_lens
        window_seq_lens_cpu = (
            batch.seq_lens_cpu
            if batch.seq_lens_cpu is not None
            else draft_input.nxt_kv_lens_cpu
        )
        verify_window = alloc_verify_window(
            batch=batch,
            bs=bs,
            device=self.device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            block_pos_offsets=self._block_pos_offsets,
            model_runner=self.model_runner,
            seq_lens_cpu=window_seq_lens_cpu,
        )
        sampling_info = batch.sampling_info

        with self._draft_context():
            draft_tokens, verify_ids_2d, topk_ids, topk_logits, greedy_mask = (
                self._propose_draft_block(
                    batch=batch,
                    draft_input=draft_input,
                    verify_window=verify_window,
                    bs=bs,
                    sampling_info=sampling_info,
                )
            )

        grammar_tree = (
            GrammarTree.from_linear_chain(verify_ids_2d) if batch.has_grammar else None
        )
        target_verify = self._run_target_verify(
            batch=batch,
            draft_input=draft_input,
            verify_ids_2d=verify_ids_2d,
            verify_window=verify_window,
            sampling_info=sampling_info,
        )
        logits_output = target_verify.logits_output
        can_run_cuda_graph = target_verify.can_run_cuda_graph

        if batch.has_grammar:
            grammar_mask = build_grammar_vocab_mask(
                reqs=batch.reqs,
                tree=grammar_tree,
                sampling_info=sampling_info,
                device=logits_output.next_token_logits.device,
                barrier=grammar_barrier,
            )
            if grammar_mask is not None:
                grammar_mask.apply(logits_output.next_token_logits)

        accept = self._accept_verified_tokens(
            batch=batch,
            verify_ids_2d=verify_ids_2d,
            target_logits=logits_output.next_token_logits,
            draft_tokens=draft_tokens,
            topk_ids=topk_ids,
            topk_logits=topk_logits,
            greedy_mask=greedy_mask,
            prefix_lens=prefix_lens,
            sampling_info=sampling_info,
        )

        ngram_mgr = getattr(self.model_runner, "ngram_embedding_manager", None)
        if ngram_mgr is not None:
            ngram_mgr.update_after_verify(
                verify_ids_2d=verify_ids_2d,
                req_pool_indices=batch.req_pool_indices,
                commit_lens=accept.commit_lens,
            )

        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
            sampling_info,
            next_token_logits=logits_output.next_token_logits,
            draft_input=draft_input,
            draft_token_num=self.verify_num_draft_tokens,
            bs=bs,
            greedy_mask=greedy_mask,
        )
        if sampling_mask_capture is not None:
            logits_output.sampling_mask_output = sampling_mask_capture.build_output(
                out_tokens=accept.out_tokens,
                commit_lens=accept.commit_lens,
            )
        if batch.return_logprob:
            compute_spec_logprobs(
                batch,
                logits_output,
                accept.out_tokens.reshape(-1),
                chain_stride=self.verify_num_draft_tokens,
            )

        if on_publish is not None:
            on_publish(accept.new_seq_lens)

        self._commit_target_mamba_states_after_verify(
            batch=batch,
            seq_lens_pre_verify=prefix_lens,
            seq_lens_post_verify=accept.new_seq_lens,
            commit_lens=accept.commit_lens,
        )

        with self._draft_context():
            self._record_verify_state(
                batch=batch,
                final_hidden=logits_output.hidden_states,
                verify_window=verify_window,
                commit_lens=accept.commit_lens,
                bs=bs,
            )
        logits_output.hidden_states = None

        next_draft_input = make_draft_input_v2(
            bonus_tokens=accept.bonus,
            new_seq_lens=accept.new_seq_lens,
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept.out_tokens.reshape(-1),
            accept_lens=accept.commit_lens,
            block_accept_lens=accept.commit_lens + accept.cap_trim_lens,
            can_run_cuda_graph=can_run_cuda_graph,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=accept.new_seq_lens,
        )

    def _commit_target_mamba_states_after_verify(
        self,
        *,
        batch: ScheduleBatch,
        seq_lens_pre_verify: torch.Tensor,
        seq_lens_post_verify: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        if not self._need_mamba_verify_commit:
            return
        attn_backend = self._target_worker.model_runner.attn_backend
        last_correct_step_indices = commit_lens.to(torch.int64) - 1
        mamba_steps_to_track = None
        mamba_track_indices = batch.mamba_track_indices
        if mamba_track_indices is not None:
            mamba_track_interval = mamba_track_grid(batch.tree_cache.page_size)
            to_track_mask = (
                seq_lens_pre_verify // mamba_track_interval
                != seq_lens_post_verify // mamba_track_interval
            )
            tracking_point = (
                seq_lens_post_verify // mamba_track_interval * mamba_track_interval
            )
            to_track_ith = torch.clamp(tracking_point - seq_lens_pre_verify - 1, min=0)
            can_track_mask = to_track_mask & (
                to_track_ith < commit_lens.to(to_track_ith.dtype)
            )
            mamba_steps_to_track = torch.where(
                can_track_mask,
                to_track_ith.to(torch.int64),
                torch.full_like(to_track_ith, -1, dtype=torch.int64),
            )
        attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=self._target_worker.model_runner.model,
            req_pool_indices=batch.req_pool_indices,
        )


__all__ = ["DeepseekV4DSpine2Worker", "SoftmaxTemp"]
