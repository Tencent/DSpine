"""DSpine2 Speculative Decoding Worker (`Qwen4DSpine2Worker`) for SGLang (`SpecV2`).

Integrates `Qwen4DSpine2DraftModel` with `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration`:
  - Shared Target State Readers: reads Target's QSA KV pool (`BF16`, scaled `FP8`,
    `FP4-E4M3`, `NVFP4`, `FP4-MX`, in `NHD` or `HND` layout) + Target's GDN Mamba state pool.
  - Full `TP = 1, 2, 4, 8, 16` Multi-GPU Tensor Parallelism support (sharded QSA & GDN heads,
    startup vocab gather, collective Draft CUDA Graph capture, and lockstep deterministic RNG).
  - RadixCache & Chunked-Prefill safe per-slot boundary isolation via zero-sync GPU commit kernels.
  - Greedy and mixed-batch verification with backend-specific sampling rules.
"""

from __future__ import annotations

import inspect
import itertools
import logging
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.dflash import (
    _compute_dflash_accept_bonus_triton_unchecked,
    _prepare_dflash_draft_block_unchecked,
    _prepare_dflash_mamba_commit,
    compute_dflash_correct_drafts_and_bonus,
)

try:
    from sglang.kernels.ops.speculative.dflash import (
        dflash_commit_block as _dflash_commit_block,
    )
except ImportError:
    _dflash_commit_block = None
from sglang.srt.environ import envs

try:
    from sglang.srt.hf_transformers import get_config
except ImportError:
    from sglang.srt.hf_transformers_utils import get_config

from sglang.srt.layers.logits_processor import LogitsProcessor

try:
    from sglang.srt.lora.layers import unwrap_lora_layer
except ImportError:
    from sglang.srt.lora.utils import unwrap_lora_layer

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker

try:
    from sglang.srt.runtime_context import mamba_track_grid
except ImportError:
    from sglang.srt.mem_cache.common import mamba_track_grid

from sglang.srt.model_executor.cuda_graph_config import Backend

try:
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
except ImportError:
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info import DFlashVerifyInput

try:
    from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
except ImportError:
    from sglang.srt.speculative.dflash_info import DFlashDraftInputV2
try:
    from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
except ImportError:
    from sglang.srt.speculative.dflash_utils import make_draft_input_v2
try:
    from sglang.srt.managers.utils import GenerationBatchResult
except ImportError:
    from sglang.srt.speculative.spec_info import GenerationBatchResult

from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.speculative.dflash_utils import apply_dflash_verify_logits_adjustments
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture
from sglang.srt.speculative.spec_utils import GrammarTree, build_grammar_vocab_mask

try:
    from sglang.srt.sampling.verify_accept import VerifyAccept as _VerifyAccept
    from sglang.srt.speculative.target_verify import TargetVerify as _TargetVerify
    from sglang.srt.speculative.target_verify import (
        adjust_verify_logits as _adjust_verify_logits,
    )
except ImportError:
    _TargetVerify = None
    _adjust_verify_logits = None
    _VerifyAccept = None

try:
    from sglang.srt.sampling.sampling_batch_info import (
        adjusts_logits as _sgl_adjusts_logits,
    )
except ImportError:
    _sgl_adjusts_logits = None
from sglang.srt.utils import async_h2d, is_cuda, is_hip, is_xpu

try:
    from sglang.srt.configs.hybrid_arch import mambaish_config
except ImportError:
    from sglang.srt.utils import mambaish_config

from sglang_dspine.models.qwen4_dspine2 import QSAKVPoolDesc, Qwen4DSpine2DraftModel
from sglang_dspine.qwen4.config import Qwen4DSpine2Config, resolve_dspine2_snapshot
from sglang_dspine.qwen4.sampling_graph import ExactSampler
from sglang_dspine.qwen4.tail_and_commit import (
    _commit_extend_states_kernel,
    _commit_verify_states_kernel,
    _normalize_qsa_phys_slots_5layer_kernel,
    _normalize_qsa_phys_slots_kernel,
    _stage_draft_graph_inputs_kernel,
    commit_dflash_block,
    lossless_sparse_rejection_sample,
)
from sglang_dspine.qwen4.verified_mask import VerifiedMask

dflash_commit_block = _dflash_commit_block or commit_dflash_block


def _verify_logits_unadjusted(sampling_info, *, has_grammar: bool) -> bool:
    if has_grammar:
        return False
    if sampling_info is None:
        return True
    if _sgl_adjusts_logits is not None:
        return (
            not _sgl_adjusts_logits(sampling_info, has_grammar=has_grammar)
            and getattr(sampling_info, "sampling_mask_batch_indices", None) is None
        )
    penalizer = getattr(sampling_info, "penalizer_orchestrator", None)
    return not (
        getattr(sampling_info, "has_custom_logit_processor", False)
        or (penalizer is not None and getattr(penalizer, "is_required", False))
        or getattr(sampling_info, "grammar_mask", None) is not None
        or getattr(sampling_info, "logit_bias", None) is not None
        or getattr(sampling_info, "sampling_mask_batch_indices", None) is not None
    )


logger = logging.getLogger(__name__)


def _load_draft_checkpoint_weights(
    draft_path: str, device: torch.device
) -> Dict[str, torch.Tensor]:
    """Read an already-resolved local snapshot without silently merging aliases."""
    from sglang_dspine.qwen4.config import load_dspine2_weights

    return load_dspine2_weights(Path(draft_path), device)


def _supports_sampling_batch(batch: ScheduleBatch, bs: int) -> bool:
    # These CPU parameters populate SamplingBatchInfo. Only skip the device
    # greedy check if every row is known to use bounded stochastic sampling.
    info = batch.sampling_info
    reqs = getattr(batch, "reqs", None)
    if not (
        1 <= bs <= 8
        and reqs is not None
        and len(reqs) == bs
        and not getattr(info, "is_all_greedy", True)
        and getattr(info, "temperatures", None) is not None
        and getattr(info, "top_ks", None) is not None
    ):
        return False
    for req in reqs:
        params = getattr(req, "sampling_params", None)
        if not (
            (getattr(params, "temperature", None) or 0.0) >= 1e-4
            and 1 < (getattr(params, "top_k", None) or 0) <= 64
        ):
            return False
    return True


def _is_all_greedy(sampling_info) -> bool:
    # SGLang normalizes temperature < 1e-6 to top_k=1 before
    # computing this host flag. Avoid a blocking read of GPU temperatures.
    return sampling_info is None or sampling_info.is_all_greedy


def _dequant_vocab_shard_if_needed(
    module: Optional[torch.nn.Module], weight: torch.Tensor, device: torch.device
) -> torch.Tensor:
    w = weight.detach().to(device=device)
    if w.dtype == torch.bfloat16:
        return w.contiguous()
    if w.dtype == torch.float8_e4m3fn and module is not None:
        sc = getattr(module, "weight_scale_inv", None)
        if sc is None:
            sc = getattr(module, "weight_scale", None)
        if isinstance(sc, torch.Tensor):
            sc_f = sc.detach().to(device=device, dtype=torch.float32)
            wf = w.to(torch.float32)
            if sc_f.ndim == 0 or sc_f.numel() == 1:
                return (wf * sc_f).to(torch.bfloat16).contiguous()
            if sc_f.ndim == 1 and sc_f.shape[0] == wf.shape[0]:
                return (wf * sc_f[:, None]).to(torch.bfloat16).contiguous()
            if sc_f.ndim == 2:
                br = max(1, (wf.shape[0] + sc_f.shape[0] - 1) // sc_f.shape[0])
                bc = max(1, (wf.shape[1] + sc_f.shape[1] - 1) // sc_f.shape[1])
                sc_exp = sc_f.repeat_interleave(br, dim=0)[
                    : wf.shape[0]
                ].repeat_interleave(bc, dim=1)[:, : wf.shape[1]]
                return (wf * sc_exp).to(torch.bfloat16).contiguous()
    return w.to(torch.bfloat16).contiguous()


def _resolve_full_vocab_weight(
    module: Optional[torch.nn.Module],
    weight: torch.Tensor,
    *,
    vocab_size: int,
    device: torch.device,
    tp_size: int,
    tp_device_group: Any,
) -> torch.Tensor:
    """Reconstruct unsharded `[vocab_size, hidden_size]` BF16 weight across `TP >= 1`."""
    local_w = _dequant_vocab_shard_if_needed(module, weight, device)
    if tp_size <= 1 or local_w.shape[0] >= vocab_size:
        return local_w[:vocab_size].contiguous()

    H = local_w.shape[1]
    part_rows = local_w.shape[0]
    gathered = torch.empty((tp_size, part_rows, H), device=device, dtype=torch.bfloat16)
    dist.all_gather_into_tensor(gathered, local_w, group=tp_device_group)

    if (
        module is not None
        and hasattr(module, "_get_indices")
        and hasattr(module, "num_embeddings_padded")
    ):
        full = torch.zeros((vocab_size, H), device=device, dtype=torch.bfloat16)
        num_org_pad = int(module.org_vocab_size_padded)
        num_emb_pad = int(module.num_embeddings_padded)
        num_emb = int(module.num_embeddings)
        org_v = int(module.org_vocab_size)
        org_pad_per_rank = num_org_pad // tp_size
        for r in range(tp_size):
            si = module._get_indices(
                num_emb_pad, num_org_pad, num_emb, org_v, r, tp_size
            )
            n_org = int(si.org_vocab_end_index - si.org_vocab_start_index)
            if n_org > 0 and si.org_vocab_start_index < vocab_size:
                end_org = min(int(si.org_vocab_end_index), vocab_size)
                full[int(si.org_vocab_start_index) : end_org].copy_(
                    gathered[r, : end_org - int(si.org_vocab_start_index)]
                )
            n_add = int(si.added_vocab_end_index - si.added_vocab_start_index)
            if n_add > 0 and si.added_vocab_start_index < vocab_size:
                end_add = min(int(si.added_vocab_end_index), vocab_size)
                full[int(si.added_vocab_start_index) : end_add].copy_(
                    gathered[
                        r,
                        org_pad_per_rank : org_pad_per_rank
                        + (end_add - int(si.added_vocab_start_index)),
                    ]
                )
        return full

    return gathered.reshape(tp_size * part_rows, H)[:vocab_size].contiguous()


def _continue_slot(owners, slot, req):
    """Only a live request object may extend the history of its own slot.

    A request ID can be reused. A weak reference also avoids keeping completed
    prompts and image tensors alive until the slot is assigned again.
    """
    previous = owners.pop(slot, None)
    if req is None:
        return False
    try:
        generation = getattr(req, "retraction_count", 0)
        owners[slot] = (weakref.ref(req), generation)
    except TypeError:
        return False
    return previous is not None and previous[0]() is req and previous[1] == generation


def _sync_decision(group, decision):
    if group is not None and decision is not None and decision.numel():
        group.broadcast(decision, src=0)


def _sync_accept_bonus(group, accepted, bonus):
    if group is None:
        return accepted, bonus
    # Acceptance and bonus belong to the same decision. A fresh contiguous
    # buffer also lets the scheduler retain its bonus after this call.
    decision = torch.stack((accepted, bonus))
    _sync_decision(group, decision)
    return decision[0].to(accepted.dtype), decision[1].to(bonus.dtype)


def _require_capacity(bs, capacity):
    if bs > capacity:
        raise RuntimeError(
            f"Qwen4-DSpine2 batch {bs} exceeds the initialized capacity {capacity}. "
            "Reinitialize the worker and recapture graphs before resizing."
        )


class Qwen4DSpine2Worker(BaseSpecWorker):
    """SpecV2 speculative worker for Qwen4-DSpine2."""

    _hosts_draft: bool = True

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: Optional[int] = None,
        dp_rank: Optional[int] = None,
        moe_ep_rank: int = 0,
        nccl_port: int = 0,
        target_worker: Optional[TpModelWorker] = None,
    ):
        super().__init__()
        if target_worker is None:
            raise ValueError("Qwen4DSpine2Worker requires `target_worker`.")
        self._draft_worker = None
        self.draft_kv_ring = None
        self._target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.server_args = server_args
        self.gpu_id = gpu_id
        self.tp_rank = int(get_parallel().tp_rank) if tp_rank is None else int(tp_rank)
        self.dp_rank = dp_rank
        self.moe_ep_rank = moe_ep_rank
        self.nccl_port = nccl_port
        self.device = torch.device(target_worker.device)
        self._sampling_backend = get_exec().kernel.sampling_backend
        self._deterministic_renorm = (
            int(get_parallel().tp_size) > 1
            or get_exec().deterministic.enable_deterministic_inference
        )
        if self._sampling_backend not in ("flashinfer", "pytorch"):
            raise ValueError(
                "Qwen4 DSpine2 requires native FlashInfer or PyTorch sampling."
            )
        # Every rank verifies the same proposals and commits rank zero's decision.
        self._decision_group = (
            get_parallel().tp_group if int(get_parallel().tp_size) > 1 else None
        )

        spec_cfg = get_spec()
        draft_path = spec_cfg.speculative_draft_model_path
        if not draft_path:
            raise ValueError(
                "Qwen4DSpine2Worker requires `--speculative-draft-model-path`."
            )

        self._hosts_draft = int(get_parallel().pp_size) == 1
        draft_path = str(
            resolve_dspine2_snapshot(
                draft_path, getattr(spec_cfg, "speculative_draft_model_revision", None)
            )
        )
        self.draft_hf_config = get_config(draft_path, trust_remote_code=False)
        self.cfg = Qwen4DSpine2Config.from_hf_config(self.draft_hf_config)
        self.block_size = int(
            spec_cfg.speculative_num_draft_tokens or self.cfg.block_size
        )
        if self.block_size != self.cfg.block_size:
            raise ValueError(
                f"Qwen4-DSpine2 checkpoint trained with fixed block_size={self.cfg.block_size}, "
                f"got --speculative-num-draft-tokens={self.block_size}."
            )

        self._mask_token_id = int(self.cfg.mask_token_id)
        self._topk_cand = int(self.cfg.pass1_topk_cand)
        self._use_fp8 = bool(self.cfg.use_fp8_weights and is_cuda())
        if self._use_fp8:
            major, minor = torch.cuda.get_device_capability(self.device)
            if not (major >= 9 or (major == 8 and minor >= 9)):
                self._use_fp8 = False

        supports_triton = is_cuda() or is_hip() or is_xpu()
        self._use_triton_prepare_block = supports_triton
        self._use_triton_accept_bonus = supports_triton
        self._use_commit_metadata = (
            is_cuda() and envs.SGLANG_OPT_DFLASH_COMMIT_METADATA.get()
        )

        self._block_pos_offsets = torch.arange(
            self.block_size, dtype=torch.int64, device=self.device
        ).unsqueeze(0)
        # Lockstep deterministic RNG across all TP ranks so stochastic draft/verify stay identical
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(20260401)
        self._exact_sampler = ExactSampler() if is_cuda() else None

        self._accept_bonus_buffer_cap: int = 0
        self._accept_bonus_buffer_slot: int = 0
        self._accept_len_buf: Optional[torch.Tensor] = None
        self._commit_lens_bufs: List[torch.Tensor] = []
        self._bonus_id_bufs: List[torch.Tensor] = []
        self._out_tokens_bufs: List[torch.Tensor] = []
        self._new_seq_lens_bufs: List[torch.Tensor] = []
        self._mamba_commit_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._slot_owners: Dict[int, tuple[weakref.ReferenceType, int]] = {}

        self._draft_graphs: Dict[Tuple[int, str], torch.cuda.CUDAGraph] = {}
        self._capture_bs_list: List[int] = []
        self._graph_pool = None
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._in_eager_verify: bool = False

        if self._hosts_draft:
            self.draft_model = Qwen4DSpine2DraftModel(self.draft_hf_config).to(
                self.device
            )
            draft_sd = _load_draft_checkpoint_weights(draft_path, self.device)
            self.draft_model.load_weights(draft_sd.items())
            del draft_sd
            self.draft_model.eval()
            logger.info(
                "Loaded Qwen4DSpine2DraftModel from %s (block_size=%d, proposals=%d)",
                draft_path,
                self.block_size,
                self.cfg.num_proposals,
            )

    def __getattr__(self, name: str):
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self.target_worker, name)

    @property
    def preloaded_weights_bytes(self) -> int:
        # Existing pre-pool accounting. Later optional tables are budgeted at bind time.
        return int(1.45 * (1024**3)) if self._hosts_draft else 0

    @property
    def spec_v2_attn_backends(self) -> tuple:
        return (self.target_worker.model_runner.attn_backend,)

    def get_confidence_budget_prepare(self):
        return None

    def set_dspark_forced_budget_frac(self, frac: Optional[float]) -> None:
        return None

    def dump_info_records(self) -> Optional[dict]:
        return None

    def clear_info_records(self) -> None:
        return None

    def _build_qsa_kv_pool_descs(
        self, target_runner, target_model: torch.nn.Module
    ) -> Dict[int, QSAKVPoolDesc]:
        kv_pool = target_runner.token_to_kv_pool
        full_pool = getattr(kv_pool, "full_kv_pool", kv_pool)
        layer_map = getattr(kv_pool, "full_attention_layer_id_mapping", None)
        start_layer = int(getattr(full_pool, "start_layer", 0) or 0)
        page_size = max(1, int(getattr(full_pool, "page_size", 1) or 1))
        quant_method = getattr(full_pool, "quant_method", None)
        quant_name = str(getattr(quant_method, "name", "unquantized") or "unquantized")
        pool_cls_name = type(full_pool).__name__

        k_buf_list = getattr(full_pool, "k_buffer", None)
        v_buf_list = getattr(full_pool, "v_buffer", None)
        k_sc_list = getattr(full_pool, "k_scale_buffer", None)
        v_sc_list = getattr(full_pool, "v_scale_buffer", None)
        nat_k_sc_list = getattr(full_pool, "native_k_scale_buffer", None)
        nat_v_sc_list = getattr(full_pool, "native_v_scale_buffer", None)

        descs: Dict[int, QSAKVPoolDesc] = {}
        lm_layers = target_model.model.layers
        for lid in self._qsa_lids:
            local_idx = (
                int(layer_map[lid])
                if isinstance(layer_map, dict) and lid in layer_map
                else (lid - start_layer)
            )
            if isinstance(k_buf_list, list) and 0 <= local_idx < len(k_buf_list):
                k_buf = k_buf_list[local_idx]
                v_buf = v_buf_list[local_idx]
            else:
                k_buf = kv_pool.layer_router.read(lid).key()
                v_buf = kv_pool.layer_router.read(lid).value()

            is_hnd = bool(getattr(full_pool, "use_hnd", False)) or (k_buf.ndim == 4)
            eff_ps = int(k_buf.shape[2]) if k_buf.ndim == 4 else page_size

            layer_obj = lm_layers[lid]
            attn_mod = getattr(layer_obj, "attn", None)
            if attn_mod is None and hasattr(layer_obj, "self_attn"):
                attn_mod = getattr(layer_obj.self_attn, "attn", None)

            if quant_name in ("fp4_e4m3_block16", "nvfp4"):
                kv_mode = 1
                ks_b = (
                    k_sc_list[local_idx]
                    if isinstance(k_sc_list, list)
                    else nat_k_sc_list[local_idx]
                )
                vs_b = (
                    v_sc_list[local_idx]
                    if isinstance(v_sc_list, list)
                    else nat_v_sc_list[local_idx]
                )
                ks_u8 = ks_b.view(torch.uint8)
                vs_u8 = vs_b.view(torch.uint8)
                is_hnd_sc = ks_u8.ndim == 4
                k_gsc, v_gsc = 1.0, 1.0
                if quant_name == "nvfp4" and hasattr(quant_method, "get_bmm_scales"):
                    k_gsc, v_gsc = quant_method.get_bmm_scales(lid)
                descs[lid] = QSAKVPoolDesc(
                    k_buf=k_buf.view(torch.uint8),
                    v_buf=v_buf.view(torch.uint8),
                    k_scale_buf=ks_u8,
                    v_scale_buf=vs_u8,
                    stride_ks=k_buf.stride(0),
                    stride_kh=k_buf.stride(1),
                    stride_kp=(k_buf.stride(2) if is_hnd else 0),
                    stride_vs=v_buf.stride(0),
                    stride_vh=v_buf.stride(1),
                    stride_vp=(v_buf.stride(2) if is_hnd else 0),
                    stride_kss=ks_u8.stride(0),
                    stride_ksh=(ks_u8.stride(1) if ks_u8.ndim >= 3 else 16),
                    stride_ksp=(ks_u8.stride(2) if is_hnd_sc else 0),
                    stride_vss=vs_u8.stride(0),
                    stride_vsh=(vs_u8.stride(1) if vs_u8.ndim >= 3 else 16),
                    stride_vsp=(vs_u8.stride(2) if is_hnd_sc else 0),
                    k_global_scale=float(k_gsc),
                    v_global_scale=float(v_gsc),
                    is_hnd=is_hnd,
                    is_hnd_scale=is_hnd_sc,
                    page_size=eff_ps,
                    kv_quant_mode=kv_mode,
                )
            elif (
                quant_name == "fp4_mx_block16" or pool_cls_name == "MHATokenToKVPoolFP4"
            ):
                ks_u8 = k_sc_list[local_idx].view(torch.uint8)
                vs_u8 = v_sc_list[local_idx].view(torch.uint8)
                is_hnd_sc = ks_u8.ndim == 4
                descs[lid] = QSAKVPoolDesc(
                    k_buf=k_buf.view(torch.uint8),
                    v_buf=v_buf.view(torch.uint8),
                    k_scale_buf=ks_u8,
                    v_scale_buf=vs_u8,
                    stride_ks=k_buf.stride(0),
                    stride_kh=k_buf.stride(1),
                    stride_kp=(k_buf.stride(2) if is_hnd else 0),
                    stride_vs=v_buf.stride(0),
                    stride_vh=v_buf.stride(1),
                    stride_vp=(v_buf.stride(2) if is_hnd else 0),
                    stride_kss=ks_u8.stride(0),
                    stride_ksh=(ks_u8.stride(1) if ks_u8.ndim >= 3 else 16),
                    stride_ksp=(ks_u8.stride(2) if is_hnd_sc else 0),
                    stride_vss=vs_u8.stride(0),
                    stride_vsh=(vs_u8.stride(1) if vs_u8.ndim >= 3 else 16),
                    stride_vsp=(vs_u8.stride(2) if is_hnd_sc else 0),
                    k_global_scale=1.0,
                    v_global_scale=1.0,
                    is_hnd=is_hnd,
                    is_hnd_scale=is_hnd_sc,
                    page_size=eff_ps,
                    kv_quant_mode=2,
                )
            else:
                k_gsc, v_gsc = 1.0, 1.0
                if k_buf.dtype == torch.float8_e4m3fn and attn_mod is not None:
                    ks_val = getattr(attn_mod, "k_scale_float", None)
                    vs_val = getattr(attn_mod, "v_scale_float", None)
                    if isinstance(ks_val, (int, float)) and float(ks_val) > 0.0:
                        k_gsc = float(ks_val)
                    if isinstance(vs_val, (int, float)) and float(vs_val) > 0.0:
                        v_gsc = float(vs_val)
                descs[lid] = QSAKVPoolDesc.from_plain_tensors(
                    k_buf,
                    v_buf,
                    k_global_scale=k_gsc,
                    v_global_scale=v_gsc,
                    page_size=eff_ps,
                )
        return descs

    def init_attention_backends(self) -> None:
        if not self._hosts_draft:
            return

        target_runner = self.target_worker.model_runner
        target_model = target_runner.model
        lm_layers = target_model.model.layers
        prep_fn = (
            getattr(lm_layers[0], "_prepare_attn_stage", None) if lm_layers else None
        )
        native_aux_supported = (
            prep_fn is not None and "captured" in inspect.signature(prep_fn).parameters
        )
        self._use_hook_aux_capture = not native_aux_supported
        if self._use_hook_aux_capture:
            target_model.capture_aux_hidden_states = False
            inner_model = getattr(target_model, "model", None)
            if inner_model is not None:
                if hasattr(inner_model, "capture_aux_hidden_states"):
                    inner_model.capture_aux_hidden_states = False
                for layer in lm_layers:
                    if hasattr(layer, "_is_layer_to_capture"):
                        layer._is_layer_to_capture = False
        elif not getattr(target_model, "capture_aux_hidden_states", False):
            target_model.set_dflash_layers_to_capture(list(self.cfg.target_layer_ids))

        embed_mod = unwrap_lora_layer(getattr(target_model.model, "embed_tokens", None))
        head_mod = unwrap_lora_layer(getattr(target_model, "lm_head", None))
        if hasattr(target_model, "get_embed_and_head"):
            raw_embed_w, raw_head_w = target_model.get_embed_and_head()
        else:
            raw_embed_w = embed_mod.weight
            raw_head_w = head_mod.weight

        parallel = get_parallel()
        tp_size = int(parallel.tp_size)
        tp_rank = int(parallel.tp_rank)
        tp_group_coord = parallel.tp_group
        tp_device_group = getattr(tp_group_coord, "device_group", None)

        embed_w_full = _resolve_full_vocab_weight(
            embed_mod,
            raw_embed_w,
            vocab_size=self.cfg.vocab_size,
            device=self.device,
            tp_size=tp_size,
            tp_device_group=tp_device_group,
        )
        head_w_full = _resolve_full_vocab_weight(
            head_mod,
            raw_head_w,
            vocab_size=self.cfg.vocab_size,
            device=self.device,
            tp_size=tp_size,
            tp_device_group=tp_device_group,
        )

        decode_cfg = get_exec().graph.cuda_graph_config.decode
        max_graph_bs = (
            max(decode_cfg.bs)
            if (decode_cfg.backend != Backend.DISABLED and decode_cfg.bs)
            else 32
        )
        requested = get_schedule().max_running_requests
        actual = getattr(target_runner, "max_running_requests", None)
        max_sched_bs = int(actual or requested or 32)
        if (
            requested
            and actual
            and int(actual) < int(requested)
            and not parallel.attn_dp_enabled
        ):
            logger.warning(
                "Qwen4-DSpine2 effective maximum is %d requests (requested %d). "
                "Check the target state pool and per-request slot requirements.",
                actual,
                requested,
            )
        self._max_bs = max(max_graph_bs, max_sched_bs, 32)

        # Reuse the same communicator and device dispatch as the target.
        # GroupCoordinator.all_reduce may return an out-of-place result.
        self._draft_tp_group = tp_group_coord if tp_size > 1 else None

        self.draft_model.bind_target_vocab_and_pack(
            embed_w_full,
            head_w_full,
            device=self.device,
            use_fp8=self._use_fp8,
            max_bs=self._max_bs,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_device_group,
            all_reduce_fn=(tp_group_coord.all_reduce if tp_size > 1 else None),
        )
        del head_w_full
        from .parallel_tail import setup_tp_vocab

        setup_tp_vocab(self.draft_model, self._draft_tp_group)

        # Resolve shared Target QSA KV pools & GDN Mamba state pools
        self._qsa_lids = tuple(self.cfg.qsa_target_layers)  # (23, 27, 31, 35, 39)
        self._qsa_kv_descs = self._build_qsa_kv_pool_descs(target_runner, target_model)
        self._qsa_k_pools = {lid: d.k_buf for lid, d in self._qsa_kv_descs.items()}
        self._qsa_v_pools = {lid: d.v_buf for lid, d in self._qsa_kv_descs.items()}

        attn_backend = target_runner.attn_backend
        self._need_mamba_verify_commit = mambaish_config(
            target_runner.model_config
        ) is not None and hasattr(attn_backend, "update_mamba_state_after_mtp_verify")
        linear_backend = getattr(attn_backend, "linear_attn_backend", attn_backend)
        self._linear_backend = linear_backend
        self._gdn_ssm_pools = {
            lid: linear_backend.state_layer_cache(lid).temporal
            for lid in self.cfg.required_gdn_layers
        }

        processors = [
            m for m in target_model.modules() if isinstance(m, LogitsProcessor)
        ]
        self._target_logits_processor = processors[0] if len(processors) == 1 else None
        if self._target_logits_processor is not None:
            self._target_logits_processor.defer_verify_gather = True

        # Allocate compact per-request Draft state pools (`~18 MB` total for 64 requests!)
        req_pool = target_runner.req_to_token_pool
        self._max_reqs = int(req_pool.req_to_token.shape[0])
        H = self.cfg.hidden_size
        K_sel = self.cfg.k_sel
        self._req_h_prev = torch.zeros(
            (self._max_reqs, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_aux_prev = torch.zeros(
            (self._max_reqs, 5, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_bnd34 = torch.zeros(
            (self._max_reqs, 3, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_bnd38 = torch.zeros(
            (self._max_reqs, 3, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_bnd_val = torch.zeros(
            (self._max_reqs, 3), device=self.device, dtype=torch.bool
        )
        self._req_qsa_phys = torch.full(
            (5, self._max_reqs, K_sel), -1, device=self.device, dtype=torch.int32
        )
        self._req_qsa_cnt = torch.zeros(
            (5, self._max_reqs), device=self.device, dtype=torch.int32
        )
        self._req_mrope_delta = torch.zeros(
            (self._max_reqs,), device=self.device, dtype=torch.int64
        )
        self._dummy_gdn_ext = torch.zeros(
            (1, H), device=self.device, dtype=torch.bfloat16
        )

        # Static capture buffers populated inside Target's `TARGET_VERIFY` CUDA Graph
        max_ver_rows = (self._max_bs + 4) * self.block_size
        self._verify_cap_rows = max_ver_rows
        self._verify_final_hid = torch.zeros(
            (max_ver_rows, H), device=self.device, dtype=torch.bfloat16
        )
        self._verify_aux_hid = (
            torch.zeros((max_ver_rows, 5 * H), device=self.device, dtype=torch.bfloat16)
            if self._use_hook_aux_capture
            else None
        )
        # Graph replay reuses the storage without re-running Python hooks.
        # Keep the number of rows written per layer on the device as well.
        self._verify_gdn_rows = torch.zeros(2, device=self.device, dtype=torch.int32)
        self._verify_gdn_x = {
            34: torch.zeros(
                (max_ver_rows, H), device=self.device, dtype=torch.bfloat16
            ),
            38: torch.zeros(
                (max_ver_rows, H), device=self.device, dtype=torch.bfloat16
            ),
        }
        self._verify_qsa_idx = torch.full(
            (5, max_ver_rows, 2056), -1, device=self.device, dtype=torch.int32
        )
        self._verify_qsa_cols: Dict[int, int] = {lid: 512 for lid in self._qsa_lids}

        self._extend_final_hid: Optional[torch.Tensor] = None
        self._extend_aux_taps: Dict[int, torch.Tensor] = {}
        self._extend_gdn_x: Dict[int, torch.Tensor] = {}
        self._extend_qsa_idx: Dict[int, torch.Tensor] = {}

        self._install_target_hooks(target_model)
        self._alloc_step_staging_buffers(self._max_bs)

        first_kvd = self._qsa_kv_descs[self._qsa_lids[0]]
        logger.info(
            "Qwen4DSpine2Worker initialized: tp=%d/%d, fp8=%s, kv_mode=%d (hnd=%s, k_sc=%.4g), topk_cand=%d, k_sel=%d, max_bs=%d",
            tp_rank,
            tp_size,
            self.draft_model.use_fp8,
            first_kvd.kv_quant_mode,
            first_kvd.is_hnd,
            first_kvd.k_global_scale,
            self._topk_cand,
            K_sel,
            self._max_bs,
        )

    def _install_target_hooks(self, target_model: torch.nn.Module) -> None:
        """Non-invasive runtime pre-hooks (0 source edits to `qwen4_exp.py`)."""
        lm_model = target_model.model

        def _is_verify_call(fb) -> bool:
            if fb is not None and hasattr(fb, "forward_mode"):
                return bool(fb.forward_mode.is_target_verify())
            return bool(
                torch.cuda.is_current_stream_capturing() or self._in_eager_verify
            )

        def _lp_pre_hook(mod, args):
            if len(args) < 2 or not isinstance(args[1], torch.Tensor):
                return
            h = args[1]
            fb = args[3] if len(args) > 3 else None
            n = h.shape[0]
            if _is_verify_call(fb):
                _require_capacity(n, self._verify_cap_rows)
                self._verify_final_hid[:n].copy_(h)
            else:
                self._extend_final_hid = h

        self._hooks.append(
            target_model.logits_processor.register_forward_pre_hook(_lp_pre_hook)
        )

        for glid in (34, 38):
            lin_mod = lm_model.layers[glid].linear_attn

            def _make_gdn_hook(layer_id: int):
                def _gdn_pre(mod, args):
                    x_in = args[0][0] if isinstance(args[0], tuple) else args[0]
                    fb = args[1] if len(args) > 1 else None
                    n = x_in.shape[0]
                    if _is_verify_call(fb):
                        _require_capacity(n, self._verify_cap_rows)
                        self._verify_gdn_x[layer_id][:n].copy_(x_in)
                        self._verify_gdn_rows[0 if layer_id == 34 else 1].fill_(n)
                    else:
                        self._extend_gdn_x[layer_id] = x_in

                return _gdn_pre

            self._hooks.append(lin_mod.register_forward_pre_hook(_make_gdn_hook(glid)))

        for slot, qlid in enumerate(self._qsa_lids):
            attn_mod = lm_model.layers[qlid].attn

            def _make_qsa_hook(s_idx: int, layer_id: int):
                def _qsa_pre(mod, args, kwargs):
                    topk = kwargs.get("topk_indices", None)
                    fb = args[3] if len(args) > 3 else None
                    if topk is None:
                        if _is_verify_call(fb):
                            self._verify_qsa_idx[s_idx].fill_(-1)
                        else:
                            self._extend_qsa_idx.pop(layer_id, None)
                        return
                    n, cols = topk.shape
                    if _is_verify_call(fb) and n <= self._verify_cap_rows:
                        c_lim = min(cols, 2056)
                        self._verify_qsa_idx[s_idx, :n, :c_lim].copy_(topk[:, :c_lim])
                        self._verify_qsa_cols[layer_id] = c_lim
                    else:
                        self._extend_qsa_idx[layer_id] = topk

                return _qsa_pre

            self._hooks.append(
                attn_mod.register_forward_pre_hook(
                    _make_qsa_hook(slot, qlid), with_kwargs=True
                )
            )

        if self._use_hook_aux_capture:
            H = self.cfg.hidden_size
            for tap_idx, src_lid in enumerate(self.cfg.target_layer_ids):
                cap_lid = int(src_lid) + 1
                cap_layer = lm_model.layers[cap_lid]
                lin_sub = getattr(cap_layer, "linear_attn", None)
                attn_sub = getattr(cap_layer, "self_attention", None) or getattr(
                    cap_layer, "self_attn", None
                )
                if lin_sub is not None:

                    def _make_aux_lin_hook(t_idx: int):
                        c0, c1 = t_idx * H, (t_idx + 1) * H

                        def _aux_lin_pre(mod, args):
                            x_in = args[0][0] if isinstance(args[0], tuple) else args[0]
                            fb = args[1] if len(args) > 1 else None
                            n = x_in.shape[0]
                            if _is_verify_call(fb) and n <= self._verify_cap_rows:
                                self._verify_aux_hid[:n, c0:c1].copy_(x_in)
                            else:
                                self._extend_aux_taps[t_idx] = x_in

                        return _aux_lin_pre

                    self._hooks.append(
                        lin_sub.register_forward_pre_hook(_make_aux_lin_hook(tap_idx))
                    )
                elif attn_sub is not None:

                    def _make_aux_attn_hook(t_idx: int):
                        c0, c1 = t_idx * H, (t_idx + 1) * H

                        def _aux_attn_pre(mod, args, kwargs):
                            x_in = kwargs.get("hidden_states", None)
                            if x_in is None and len(args) > 1:
                                x_in = args[1]
                            if x_in is None:
                                return
                            fb = kwargs.get(
                                "forward_batch",
                                args[2] if len(args) > 2 else None,
                            )
                            n = x_in.shape[0]
                            if _is_verify_call(fb) and n <= self._verify_cap_rows:
                                self._verify_aux_hid[:n, c0:c1].copy_(x_in)
                            else:
                                self._extend_aux_taps[t_idx] = x_in

                        return _aux_attn_pre

                    self._hooks.append(
                        attn_sub.register_forward_pre_hook(
                            _make_aux_attn_hook(tap_idx), with_kwargs=True
                        )
                    )
                else:
                    raise RuntimeError(
                        f"Cannot locate attention submodule on layer {cap_lid} for DSpine2 aux tap {tap_idx}"
                    )

    def _alloc_step_staging_buffers(self, max_bs: int) -> None:
        H = self.cfg.hidden_size
        K_sel = self.cfg.k_sel
        B_prop = self.cfg.num_proposals
        dev = self.device

        self._g_req_idx = torch.full((max_bs,), -1, device=dev, dtype=torch.int32)
        self._g_prefix_lens = torch.zeros((max_bs,), device=dev, dtype=torch.int64)
        self._g_anc_tok = torch.zeros((max_bs,), device=dev, dtype=torch.int64)
        self._g_anc_pos = torch.ones((max_bs,), device=dev, dtype=torch.int64)
        self._g_valid_prev = torch.zeros((max_bs,), device=dev, dtype=torch.bool)
        self._g_h_prev = torch.zeros((max_bs, H), device=dev, dtype=torch.bfloat16)
        self._g_aux_prev = torch.zeros((max_bs, 5, H), device=dev, dtype=torch.bfloat16)
        self._g_bnd34 = torch.zeros((max_bs, 3, H), device=dev, dtype=torch.bfloat16)
        self._g_bnd38 = torch.zeros((max_bs, 3, H), device=dev, dtype=torch.bfloat16)
        self._g_bnd_val = torch.zeros((max_bs, 3), device=dev, dtype=torch.bool)
        self._g_qsa_sel = torch.full(
            (5, max_bs, K_sel), -1, device=dev, dtype=torch.int32
        )
        self._g_qsa_cnt = torch.zeros((5, max_bs), device=dev, dtype=torch.int32)
        self._g_mamba_slots = torch.full((max_bs,), -1, device=dev, dtype=torch.int32)

        self._g_temps = torch.ones((max_bs,), device=dev, dtype=torch.float32)
        self._g_top_ks = torch.full((max_bs,), -1, device=dev, dtype=torch.int32)
        self._g_top_ps = torch.ones((max_bs,), device=dev, dtype=torch.float32)
        self._g_min_ps = torch.zeros((max_bs,), device=dev, dtype=torch.float32)
        self._g_is_greedy = torch.ones((max_bs,), device=dev, dtype=torch.bool)
        self._g_u_rand = torch.zeros((max_bs, B_prop), device=dev, dtype=torch.float32)

        self._verify_block_ids_buf = torch.zeros(
            (max_bs, self.block_size), device=dev, dtype=torch.int64
        )
        self._verify_positions_buf = torch.zeros(
            (max_bs, self.block_size), device=dev, dtype=torch.int64
        )
        self._verify_cache_loc_buf = torch.zeros(
            (max_bs, self.block_size), device=dev, dtype=torch.int64
        )

    def _run_staged_draft_step(self, bs_g: int, mode: str) -> None:
        """Graph-capturable body: gathers per-request pools + Mamba slots + executes 5-Layer Draft + Tail!"""
        _stage_draft_graph_inputs_kernel[(bs_g, 11)](
            self._g_req_idx,
            self._g_prefix_lens,
            self._req_mrope_delta,
            self._req_h_prev,
            self._req_aux_prev,
            self._req_bnd34,
            self._req_bnd38,
            self._req_bnd_val,
            self._req_qsa_phys,
            self._req_qsa_cnt,
            self._g_anc_pos,
            self._g_valid_prev,
            self._g_h_prev,
            self._g_aux_prev,
            self._g_bnd34,
            self._g_bnd38,
            self._g_bnd_val,
            self._g_qsa_sel,
            self._g_qsa_cnt,
            bs_g,
            self._max_reqs,
            self._g_qsa_sel.shape[1],
            D=self.cfg.hidden_size,
            K_SEL=self.cfg.k_sel,
            num_warps=4,
        )

        req_pool = self.model_runner.req_to_token_pool
        req_to_mamba = getattr(req_pool, "req_index_to_mamba_index_mapping", None)
        if req_to_mamba is None:
            req_to_mamba = req_pool.req_to_mamba_index
        safe_req = self._g_req_idx[:bs_g].clamp(min=0, max=self._max_reqs - 1).long()
        raw_mslots = req_to_mamba.index_select(0, safe_req)
        # Match the target backend's mapping when the state allocator uses
        # virtual slots. The standard allocator uses the identity mapping.
        translate = getattr(self._linear_backend, "_translate_mamba_indices", None)
        if translate is not None:
            raw_mslots = translate(raw_mslots)
        raw_mslots = raw_mslots.to(torch.int32)
        self._g_mamba_slots[:bs_g].copy_(
            torch.where(
                self._g_req_idx[:bs_g] >= 0,
                raw_mslots,
                torch.full_like(raw_mslots, -1),
            )
        )

        qsa_sel_dict = {
            lid: self._g_qsa_sel[i, :bs_g] for i, lid in enumerate(self._qsa_lids)
        }
        qsa_cnt_dict = {
            lid: self._g_qsa_cnt[i, :bs_g] for i, lid in enumerate(self._qsa_lids)
        }
        gdn_bnd_dict = {
            34: self._g_bnd34[:bs_g],
            38: self._g_bnd38[:bs_g],
        }

        self.draft_model.forward_draft_step(
            anc_tok=self._g_anc_tok[:bs_g],
            anc_pos=self._g_anc_pos[:bs_g],
            valid_prev=self._g_valid_prev[:bs_g],
            h_prev=self._g_h_prev[:bs_g],
            aux_prev=self._g_aux_prev[:bs_g],
            qsa_k_pools=self._qsa_k_pools,
            qsa_v_pools=self._qsa_v_pools,
            qsa_kv_descs=self._qsa_kv_descs,
            qsa_sel_slots=qsa_sel_dict,
            qsa_sel_cnts=qsa_cnt_dict,
            gdn_ssm_pools=self._gdn_ssm_pools,
            gdn_mamba_slots=self._g_mamba_slots[:bs_g],
            gdn_bnd_x=gdn_bnd_dict,
            gdn_bnd_valid=self._g_bnd_val[:bs_g],
            gdn_k_last=True,
            sampling_mode=mode,
            temps=self._g_temps[:bs_g] if mode == "stochastic" else None,
            top_ks=self._g_top_ks[:bs_g] if mode == "stochastic" else None,
            top_ps=self._g_top_ps[:bs_g] if mode == "stochastic" else None,
            min_ps=self._g_min_ps[:bs_g] if mode == "stochastic" else None,
            is_greedy_mask=self._g_is_greedy[:bs_g] if mode == "stochastic" else None,
            u_rand=self._g_u_rand[:bs_g] if mode == "stochastic" else None,
        )

    def init_cuda_graphs(self) -> None:
        if not self._hosts_draft or not is_cuda():
            return
        decode_cfg = get_exec().graph.cuda_graph_config.decode
        if decode_cfg.backend == Backend.DISABLED:
            logger.info(
                "Qwen4DSpine2Worker: CUDA graph disabled by config; running Draft eager."
            )
            return

        target_runner = self.target_worker.model_runner
        t_graph_runner = getattr(target_runner, "decode_cuda_graph_runner", None)
        cand_bs = (
            list(getattr(t_graph_runner, "capture_bs", None) or [])
            if t_graph_runner is not None
            else []
        )
        if not cand_bs and decode_cfg.bs:
            cand_bs = list(decode_cfg.bs)
        if not cand_bs:
            cand_bs = [b for b in (1, 2, 4, 8, 12, 16, 24, 32) if b <= self._max_bs]

        max_cand = max(int(b) for b in cand_bs)
        _require_capacity(max_cand, self._max_bs)

        self._capture_bs_list = sorted({int(b) for b in cand_bs if int(b) > 0})
        if not self._capture_bs_list:
            return

        self._g_req_idx.fill_(-1)
        self._g_prefix_lens.zero_()
        self._g_anc_tok.zero_()
        self._g_temps.fill_(1.0)
        self._g_top_ks.fill_(20)
        self._g_top_ps.fill_(0.95)
        self._g_min_ps.fill_(0.0)
        self._g_is_greedy.fill_(False)

        if self.draft_model._tp_size > 1 and self.draft_model._tp_group is not None:
            # Ensure NCCL communicator on `tp_device_group` is eagerly initialized before stream capture
            warm = torch.zeros((1,), device=self.device, dtype=torch.float32)
            dist.all_reduce(
                warm, op=dist.ReduceOp.SUM, group=self.draft_model._tp_group
            )
            torch.cuda.synchronize(self.device)

        self._graph_pool = torch.cuda.graph_pool_handle()
        s_cap = torch.cuda.Stream(device=self.device)
        s_cap.wait_stream(torch.cuda.current_stream(self.device))
        capture = (
            self._draft_tp_group.graph_capture(stream=s_cap)
            if self._draft_tp_group is not None
            else torch.cuda.stream(s_cap)
        )
        with capture:
            for bs_g in self._capture_bs_list:
                for mode in ("greedy", "stochastic"):
                    for _ in range(2):
                        self._run_staged_draft_step(bs_g, mode)
                    torch.cuda.synchronize(self.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._graph_pool, stream=s_cap):
                        self._run_staged_draft_step(bs_g, mode)
                    self._draft_graphs[(bs_g, mode)] = g
        torch.cuda.current_stream(self.device).wait_stream(s_cap)
        logger.info(
            "Qwen4DSpine2Worker captured %d Draft CUDA Graphs (buckets=%s, greedy+stochastic)",
            len(self._draft_graphs),
            self._capture_bs_list,
        )

    def _commit_extend_states(
        self, batch: ScheduleBatch, aux_hid: torch.Tensor
    ) -> None:
        ext_lens = batch.extend_lens
        if not ext_lens:
            self._clear_extend_taps()
            return
        bs = len(ext_lens)
        req_idx = batch.req_pool_indices[:bs].to(torch.int64)
        new_seqlens = batch.seq_lens[:bs].to(torch.int64)

        req_pool_cpu = getattr(batch, "req_pool_indices_cpu", None)
        slots_cpu = (
            [int(x) for x in req_pool_cpu[:bs].tolist()]
            if req_pool_cpu is not None
            else [int(x) for x in req_idx.detach().cpu().tolist()]
        )

        # Record per-request M-RoPE position delta.
        deltas_cpu = []
        for req in batch.reqs[:bs]:
            mm = getattr(req, "multimodal_inputs", None)
            md = getattr(mm, "mrope_position_delta", None) if mm is not None else None
            deltas_cpu.append(
                int(md.flatten()[0].item()) if md is not None and md.numel() > 0 else 0
            )
        self._req_mrope_delta.index_copy_(
            0, req_idx, async_h2d(deltas_cpu, dtype=torch.int64, device=self.device)
        )

        cum_ends = list(itertools.accumulate(ext_lens))
        valid_rows = [i for i, el in enumerate(ext_lens) if int(el) > 0]
        if not valid_rows:
            self._clear_extend_taps()
            return

        # Track per-slot request ownership to isolate fresh RadixCache hits from stale evicted request data,
        # while preserving multi-chunk continuation across Chunked Prefill!
        is_cont_cpu: List[bool] = []
        for i in valid_rows:
            r_slot = slots_cpu[i]
            current = batch.reqs[i] if i < len(batch.reqs) else None
            is_cont_cpu.append(_continue_slot(self._slot_owners, r_slot, current))

        nv = len(valid_rows)
        v_req = req_idx[valid_rows]
        v_seqlens = new_seqlens[valid_rows]
        v_end_rows = async_h2d(
            [cum_ends[i] - 1 for i in valid_rows], dtype=torch.int64, device=self.device
        )
        v_ext_lens = async_h2d(
            [int(ext_lens[i]) for i in valid_rows],
            dtype=torch.int32,
            device=self.device,
        )
        v_is_cont = async_h2d(is_cont_cpu, dtype=torch.bool, device=self.device)

        assert self._extend_final_hid is not None, (
            "Missing captured L39 final_hidden during EXTEND"
        )
        g34 = self._extend_gdn_x.get(34)
        g38 = self._extend_gdn_x.get(38)
        has_gdn = all(
            tap is not None
            and tap.ndim == 2
            and tap.shape[0] >= cum_ends[-1]
            and tap.shape[1] == self.cfg.hidden_size
            for tap in (g34, g38)
        )

        _commit_extend_states_kernel[(nv, 6)](
            self._extend_final_hid,
            aux_hid,
            g34.contiguous() if has_gdn else self._dummy_gdn_ext,
            g38.contiguous() if has_gdn else self._dummy_gdn_ext,
            v_req,
            v_end_rows,
            v_ext_lens,
            v_is_cont,
            self._req_h_prev,
            self._req_aux_prev,
            self._req_bnd34,
            self._req_bnd38,
            self._req_bnd_val,
            HAS_GDN=has_gdn,
            D=self.cfg.hidden_size,
            num_warps=8,
        )

        rtt = self.model_runner.req_to_token_pool.req_to_token
        for s_idx, qlid in enumerate(self._qsa_lids):
            raw_idx = self._extend_qsa_idx.get(qlid)
            if raw_idx is None:
                # No sparse tap for this layer. Use only this request's
                # committed local window instead of stale physical KV slots.
                raw_idx = self._verify_qsa_idx[s_idx]
                k_raw = 0
            else:
                k_raw = raw_idx.shape[1]
            is_blk = k_raw == 512
            _normalize_qsa_phys_slots_kernel[(nv,)](
                raw_idx,
                v_end_rows,
                v_req,
                v_seqlens,
                rtt,
                self._req_qsa_phys[s_idx],
                self._req_qsa_cnt[s_idx],
                raw_idx.stride(0),
                rtt.stride(0),
                K_RAW=k_raw,
                K_SEL=self.cfg.k_sel,
                W_LOC=self.cfg.w_loc,
                IS_BLOCK_IDX=is_blk,
                COMPRESS_RATIO=4,
                num_warps=4,
            )

        self._clear_extend_taps()

    def _clear_extend_taps(self):
        self._extend_final_hid = None
        self._extend_aux_taps.clear()
        self._extend_gdn_x.clear()
        self._extend_qsa_idx.clear()

    def _commit_verify_states(
        self,
        *,
        req_pool_indices: torch.Tensor,
        commit_lens: torch.Tensor,
        new_seq_lens: torch.Tensor,
        aux_hid: torch.Tensor,
        bs: int,
    ) -> None:
        _commit_verify_states_kernel[(bs, 6)](
            self._verify_final_hid,
            aux_hid,
            self._verify_gdn_x[34],
            self._verify_gdn_x[38],
            req_pool_indices,
            commit_lens,
            new_seq_lens,
            self._req_h_prev,
            self._req_aux_prev,
            self._req_bnd34,
            self._req_bnd38,
            self._req_bnd_val,
            B_VER=self.block_size,
            D=self.cfg.hidden_size,
            gdn_rows_ptr=self._verify_gdn_rows,
            num_warps=8,
        )

        rtt = self.model_runner.req_to_token_pool.req_to_token
        k_raw = int(self._verify_qsa_cols.get(self._qsa_lids[0], 512))
        _normalize_qsa_phys_slots_5layer_kernel[(bs, 5)](
            self._verify_qsa_idx,
            commit_lens,
            req_pool_indices,
            new_seq_lens,
            rtt,
            self._req_qsa_phys,
            self._req_qsa_cnt,
            self._verify_qsa_idx.stride(0),
            self._verify_qsa_idx.stride(1),
            rtt.stride(0),
            self._max_reqs,
            k_raw,
            B_VER=self.block_size,
            K_SEL=self.cfg.k_sel,
            W_LOC=self.cfg.w_loc,
            COMPRESS_RATIO=4,
            num_warps=4,
        )

    def _ensure_accept_bonus_buffers(self, bs: int) -> None:
        if self._accept_bonus_buffer_cap >= int(bs):
            return
        new_cap = max(
            int(bs),
            self._accept_bonus_buffer_cap * 2
            if self._accept_bonus_buffer_cap > 0
            else 32,
        )
        dev = self.device
        self._accept_len_buf = torch.empty((new_cap,), dtype=torch.int32, device=dev)
        self._commit_lens_bufs = [
            torch.empty((new_cap,), dtype=torch.int32, device=dev) for _ in range(2)
        ]
        self._bonus_id_bufs = [
            torch.empty((new_cap,), dtype=torch.int64, device=dev) for _ in range(2)
        ]
        self._out_tokens_bufs = [
            torch.empty((new_cap, self.block_size), dtype=torch.int64, device=dev)
            for _ in range(2)
        ]
        self._new_seq_lens_bufs = [
            torch.empty((new_cap,), dtype=torch.int64, device=dev) for _ in range(2)
        ]
        self._accept_bonus_buffer_cap = new_cap

    def _update_target_mamba_state_after_verify(
        self,
        *,
        batch: ScheduleBatch,
        seq_lens_pre_verify: torch.Tensor,
        seq_lens_post_verify: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        if not self._need_mamba_verify_commit:
            return
        attn_backend = self.target_worker.model_runner.attn_backend
        mamba_steps_to_track = None
        if self._use_commit_metadata:
            bs = commit_lens.numel()
            if (
                self._mamba_commit_buffers is None
                or self._mamba_commit_buffers[0].numel() < bs
            ):
                self._mamba_commit_buffers = tuple(
                    torch.empty_like(commit_lens, dtype=torch.int64) for _ in range(2)
                )
            last_buf, track_buf = self._mamba_commit_buffers
            last_correct_step_indices = last_buf[:bs]
            has_track = batch.mamba_track_indices is not None
            _prepare_dflash_mamba_commit(
                seq_lens_pre_verify,
                commit_lens,
                last_correct_step_indices,
                track_buf[:bs],
                mamba_track_grid(batch.tree_cache.page_size) if has_track else 1,
                has_track,
            )
            if has_track:
                mamba_steps_to_track = track_buf[:bs]
        else:
            last_correct_step_indices = commit_lens.to(torch.int64) - 1
            if batch.mamba_track_indices is not None:
                mamba_track_interval = mamba_track_grid(batch.tree_cache.page_size)
                to_track_mask = (
                    seq_lens_pre_verify // mamba_track_interval
                    != seq_lens_post_verify // mamba_track_interval
                )
                tracking_point = (
                    seq_lens_post_verify // mamba_track_interval * mamba_track_interval
                )
                to_track_ith = torch.clamp(
                    tracking_point - seq_lens_pre_verify - 1, min=0
                )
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
            mamba_track_indices=batch.mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=self.target_worker.model_runner.model,
            req_pool_indices=batch.req_pool_indices[: commit_lens.shape[0]],
        )

    def _stage_sampling_info(self, bs: int, bs_g: int, sampling_info, reqs) -> None:
        self._g_temps[:bs_g].fill_(1.0)
        self._g_top_ks[:bs_g].fill_(-1)
        self._g_top_ps[:bs_g].fill_(1.0)
        self._g_min_ps[:bs_g].fill_(0.0)
        self._g_is_greedy[:bs_g].fill_(True)

        if sampling_info is None:
            return
        if getattr(sampling_info, "temperatures", None) is not None:
            t_src = sampling_info.temperatures.view(-1)[:bs]
            self._g_temps[:bs].copy_(t_src.to(torch.float32))
            self._g_is_greedy[:bs].copy_(t_src < 1e-6)
        else:
            self._g_is_greedy[:bs].fill_(bool(sampling_info.is_all_greedy))
        if getattr(sampling_info, "top_ks", None) is not None:
            self._g_top_ks[:bs].copy_(
                sampling_info.top_ks.view(-1)[:bs].to(torch.int32)
            )
            # SGLang normalizes temperature=0 to temperature=1, top_k=1.
            # Preserve the greedy row even when a neighbour is stochastic.
            if sampling_info.is_any_greedy:
                self._g_is_greedy[:bs].logical_or_(self._g_top_ks[:bs] == 1)
        if getattr(sampling_info, "top_ps", None) is not None:
            self._g_top_ps[:bs].copy_(
                sampling_info.top_ps.view(-1)[:bs].to(torch.float32)
            )
        if getattr(sampling_info, "min_ps", None) is not None:
            self._g_min_ps[:bs].copy_(
                sampling_info.min_ps.view(-1)[:bs].to(torch.float32)
            )
        elif reqs:
            min_ps_cpu = [
                float(getattr(r.sampling_params, "min_p", 0.0) or 0.0)
                for r in reqs[:bs]
            ]
            if any(mp > 0.0 for mp in min_ps_cpu):
                self._g_min_ps[:bs].copy_(
                    async_h2d(min_ps_cpu, dtype=torch.float32, device=self.device)
                )
        self._g_u_rand[:bs_g].uniform_(generator=self._rng)

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        pp_proxy_tensors=None,
    ) -> GenerationBatchResult:
        if not self._hosts_draft:
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
            batch_output.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)
            return batch_output

        # --- Phase A: Prefill / Extend ---
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            self._clear_extend_taps()
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                return_iteration_ids=True,
            )
            batch_output.iteration_ids = None
            logits_output, next_token_ids = (
                batch_output.logits_output,
                batch_output.next_token_ids,
            )
            _sync_decision(self._decision_group, next_token_ids)
            batch_output.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)

            if batch.forward_mode.is_idle():
                batch_output.next_draft_input = DFlashDraftInputV2.create_idle_input(
                    device=self.device
                )
                return batch_output

            if self._use_hook_aux_capture:
                if len(self._extend_aux_taps) != 5:
                    raise RuntimeError(
                        f"Qwen4DSpine2Worker hook aux capture expected 5 taps in EXTEND, got {sorted(self._extend_aux_taps)}."
                    )
                aux_ext = torch.cat(
                    [self._extend_aux_taps[t] for t in range(5)], dim=-1
                )
                self._extend_aux_taps.clear()
            else:
                aux_ext = logits_output.hidden_states
            if aux_ext is None or aux_ext.shape[-1] != 5 * self.cfg.hidden_size:
                raise RuntimeError(
                    f"Qwen4DSpine2Worker requires [N, {5 * self.cfg.hidden_size}] target aux hidden states in EXTEND, got {None if aux_ext is None else tuple(aux_ext.shape)}."
                )

            self._commit_extend_states(batch, aux_ext)
            logits_output.hidden_states = None
            batch_output.next_draft_input = make_draft_input_v2(
                bonus_tokens=next_token_ids, new_seq_lens=batch.seq_lens
            )
            return batch_output

        # --- Phase B: Idle Decode ---
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)
        draft_input: DFlashDraftInputV2 = batch.spec_info

        if batch.forward_mode.is_idle():
            idle_can_run_cuda_graph = False
            if get_parallel().attn_dp_enabled:
                idle_verify_input = DFlashVerifyInput(
                    draft_token=torch.empty((0,), dtype=torch.long, device=self.device),
                    positions=torch.empty((0,), dtype=torch.int64, device=self.device),
                    draft_token_num=self.block_size,
                    custom_mask=None,
                    capture_hidden_mode=CaptureHiddenMode.FULL,
                )
                idle_verify_fb, idle_can_run_cuda_graph = (
                    idle_verify_input.prepare_for_verify(
                        batch, self.target_worker, defer_metadata_init=True
                    )
                )
                self.target_worker.forward_batch_generation(
                    batch=None,
                    forward_batch=idle_verify_fb,
                    is_verify=True,
                )
            empty_i64 = torch.empty((0,), dtype=torch.int64, device=self.device)
            empty_i32 = torch.empty((0,), dtype=torch.int32, device=self.device)
            next_di = make_draft_input_v2(
                bonus_tokens=empty_i64, new_seq_lens=empty_i64
            )
            if on_publish is not None:
                on_publish(next_di.new_seq_lens)
            return GenerationBatchResult(
                logits_output=None,
                next_token_ids=empty_i64,
                accept_lens=empty_i32,
                next_draft_input=next_di,
                can_run_cuda_graph=idle_can_run_cuda_graph,
                speculative_num_draft_tokens=self.block_size,
                new_seq_lens=next_di.new_seq_lens,
            )

        # --- Phase C: Speculative Draft Proposal (`1` CUDA Graph Replay!) ---
        cur_stream = torch.cuda.current_stream(self.device)
        batch.seq_lens.record_stream(cur_stream)
        if draft_input.bonus_tokens is not None:
            draft_input.bonus_tokens.record_stream(cur_stream)

        bs = len(batch.seq_lens)
        # Replay uses captured addresses. Never replace the workspace behind
        # existing graphs when a larger batch arrives.
        _require_capacity(bs, self._g_req_idx.shape[0])

        prefix_lens = batch.seq_lens
        sampling_info = batch.sampling_info
        bs_g = None
        if self._capture_bs_list:
            for cand_b in self._capture_bs_list:
                if cand_b >= bs:
                    bs_g = cand_b
                    break

        sampling_backend = self._sampling_backend
        mask_requested = (
            getattr(sampling_info, "sampling_mask_batch_indices", None) is not None
        )
        use_exact_graph = (
            self._exact_sampler is not None
            and not self._exact_sampler.disabled
            and not mask_requested
            and bs_g is not None
            and (bs_g, "stochastic") in self._draft_graphs
            and _supports_sampling_batch(batch, bs)
        )
        all_greedy = False if use_exact_graph else _is_all_greedy(sampling_info)
        mode = "greedy" if all_greedy else "stochastic"

        run_bs = bs_g if bs_g is not None else bs
        if run_bs > bs:
            self._g_req_idx[bs:run_bs].fill_(-1)
        self._g_req_idx[:bs].copy_(batch.req_pool_indices[:bs])
        self._g_prefix_lens[:bs].copy_(prefix_lens[:bs])
        self._g_anc_tok[:bs].copy_(draft_input.bonus_tokens.view(-1)[:bs])

        if mode == "stochastic":
            self._stage_sampling_info(bs, run_bs, sampling_info, batch.reqs)

        graph_obj = self._draft_graphs.get((run_bs, mode)) if bs_g is not None else None
        if graph_obj is not None:
            graph_obj.replay()
        else:
            self._run_staged_draft_step(run_bs, mode)

        ws = self.draft_model._ws
        draft_next = ws.out_toks[:bs]  # [bs, 7] int64
        _sync_decision(self._decision_group, draft_next)

        # --- Phase D: Prepare & Run Target Block Verification (`B = 8`) ---
        block_size = self.block_size
        block_ids = self._verify_block_ids_buf[:bs]
        positions_2d = self._verify_positions_buf[:bs]
        verify_out_cache_loc_2d = self._verify_cache_loc_buf[:bs]

        if self._use_triton_prepare_block:
            _prepare_dflash_draft_block_unchecked(
                bonus_tokens=draft_input.bonus_tokens.view(-1)[:bs],
                prefix_lens=prefix_lens.view(-1)[:bs],
                req_pool_indices=batch.req_pool_indices.view(-1)[:bs],
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                block_ids_out=block_ids,
                positions_out=positions_2d,
                cache_loc_out=verify_out_cache_loc_2d,
                mask_token_id=self._mask_token_id,
            )
        else:
            block_ids[:, 0].copy_(draft_input.bonus_tokens.view(-1)[:bs])
            torch.add(
                prefix_lens[:bs].unsqueeze(1), self._block_pos_offsets, out=positions_2d
            )
            vloc = assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices[:bs],
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                start_offset=prefix_lens[:bs],
                end_offset=prefix_lens[:bs] + block_size,
                batch_size=bs,
                draft_token_num=block_size,
                device=self.device,
            )
            verify_out_cache_loc_2d.copy_(vloc.view(bs, block_size))

        block_ids[:, 1:].copy_(draft_next)
        draft_tokens = block_ids  # [bs, 8] = [x_a, y_1..y_7]
        positions = positions_2d.reshape(-1)
        verify_out_cache_loc = verify_out_cache_loc_2d.reshape(-1)

        iteration_ids = self.target_worker.model_runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices[:bs],
            seq_lens=prefix_lens[:bs],
            seq_lens_cpu=(
                batch.seq_lens_cpu
                if batch.seq_lens_cpu is not None
                else draft_input.nxt_kv_lens_cpu
            ),
            write_virtual=verify_out_cache_loc,
            read_extent=block_size,
        )

        grammar_tree = (
            GrammarTree.from_linear_chain(draft_tokens) if batch.has_grammar else None
        )
        verify_input = DFlashVerifyInput(
            draft_token=draft_tokens.reshape(-1),
            positions=positions,
            draft_token_num=block_size,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            iteration_ids=iteration_ids,
        )
        batch.out_cache_loc = verify_out_cache_loc

        seq_lens_pre_verify = (
            batch.seq_lens.clone() if self._need_mamba_verify_commit else None
        )
        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        if seq_lens_cpu_backup is not None:
            verify_host_seq_lens = seq_lens_cpu_backup + block_size
            batch.seq_lens_cpu = verify_host_seq_lens
            batch.seq_lens_sum = int(verify_host_seq_lens.sum())
        elif draft_input.nxt_kv_lens_cpu is not None:
            batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
            batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)

        verify_forward_batch, _ = verify_input.prepare_for_verify(
            batch,
            self.target_worker,
            defer_metadata_init=get_parallel().attn_dp_enabled,
        )
        batch.seq_lens_cpu = seq_lens_cpu_backup
        batch.seq_lens_sum = seq_lens_sum_backup
        if not get_parallel().attn_dp_enabled:
            verify_forward_batch.mark_forward_metadata_ready()

        # Reset before both eager verification and replay. Only a hook that
        # copies fresh activations can mark that layer's rows as present.
        self._verify_gdn_rows.zero_()
        self._in_eager_verify = True
        try:
            target_out = self.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                is_verify=True,
            )
        finally:
            self._in_eager_verify = False

        logits_output = target_out.logits_output
        can_run_cuda_graph = target_out.can_run_cuda_graph

        target_predict = None
        target_lp = self._target_logits_processor
        can_skip_logits = (
            all_greedy
            and not batch.return_logprob
            and _verify_logits_unadjusted(sampling_info, has_grammar=batch.has_grammar)
        )
        if target_lp is not None and target_lp.is_deferred_shard(
            logits_output.next_token_logits
        ):
            if can_skip_logits:
                target_predict = target_lp.deferred_argmax(
                    logits_output.next_token_logits
                )
                logits_output.next_token_logits = None
            else:
                logits_output.next_token_logits = target_lp.finish_deferred_gather(
                    logits_output.next_token_logits
                )

        verify = None
        if _TargetVerify is not None:
            verify = _TargetVerify.prepare(
                batch,
                logits_output=logits_output,
                grammar_tree=grammar_tree,
                grammar_barrier=grammar_barrier,
                watermark_engine=None,
                watermark_full_mask=False,
            )
            if sampling_info is not None and target_predict is None:
                _adjust_verify_logits(
                    logits_output.next_token_logits,
                    sampling_info=sampling_info,
                    grammar_mask=verify.grammar_mask,
                    draft_tokens=draft_tokens,
                    has_custom_logit_processor=sampling_info.has_custom_logit_processor,
                )
        else:
            grammar_mask = None
            if batch.has_grammar and grammar_tree is not None:
                grammar_mask = build_grammar_vocab_mask(
                    reqs=batch.reqs,
                    tree=grammar_tree,
                    sampling_info=batch.sampling_info,
                    device=logits_output.next_token_logits.device,
                    barrier=grammar_barrier,
                )
            if sampling_info is not None and target_predict is None:
                apply_dflash_verify_logits_adjustments(
                    next_token_logits=logits_output.next_token_logits,
                    sampling_info=sampling_info,
                    draft_token_num=block_size,
                )
            if grammar_mask is not None:
                grammar_mask.apply(logits_output.next_token_logits)

        # --- Phase E: Lossless Greedy / Zero-JIT Zero-Sync Stochastic Block Acceptance ---
        verified_mask = None
        if not all_greedy and target_predict is None:
            K_cand = self._topk_cand
            cand_ids = ws.cand_ids_out.view(-1)[
                : bs * self.cfg.num_proposals * K_cand
            ].view(bs, self.cfg.num_proposals, K_cand)
            q_rows = ws.cand_probs_out.view(-1)[
                : bs * self.cfg.num_proposals * K_cand
            ].view(bs, self.cfg.num_proposals, K_cand)
            # SamplingBatchInfo is normalized and kept current across
            # filter_batch and merge_batch. None denotes full support.
            max_req_tk = sampling_info.max_top_k or -1
            if (
                not use_exact_graph
                and any(
                    1e-6 <= float(r.sampling_params.temperature) <= 1e-5
                    for r in batch.reqs[:bs]
                )
                and sampling_backend != "pytorch"
            ):
                max_req_tk = -1
            if mask_requested:
                verified_mask = VerifiedMask(
                    sampling_info, get_exec().features.sampling_mask_max_tokens
                )
                max_req_tk = -1
            # In a mixed batch the native sampler applies its own top_k=1
            # tie rule. A greedy draft proposal remains a valid point mass.
            target_greedy = self._g_is_greedy[:bs]
            if sampling_info.is_any_greedy:
                target_greedy = self._g_temps[:bs] < 1e-6
            sample = (
                self._exact_sampler
                if use_exact_graph
                else lossless_sparse_rejection_sample
            )
            accept_len, bonus = sample(
                _joint=sampling_backend == "flashinfer",
                _need_min_p=sampling_info.need_min_p_sampling,
                _deterministic=self._deterministic_renorm,
                _mask_capture=verified_mask,
                _torch_backend=sampling_backend == "pytorch",
                _torch_simple=sampling_backend == "pytorch"
                and not (
                    sampling_info.need_top_k_sampling
                    or sampling_info.need_top_p_sampling
                    or sampling_info.need_min_p_sampling
                ),
                candidates=draft_tokens,
                target_logits=logits_output.next_token_logits,
                cand_ids=cand_ids,
                q_cand=q_rows,
                temps=self._g_temps[:bs],
                top_ks=self._g_top_ks[:bs],
                top_ps=self._g_top_ps[:bs],
                min_ps=self._g_min_ps[:bs],
                is_greedy=target_greedy,
                max_req_top_k=max_req_tk,
                stage1_vals_buf=ws.stage1_vals,
                stage1_ids_buf=ws.stage1_ids,
                rng=self._rng,
            )
            accept_len, bonus = _sync_accept_bonus(
                self._decision_group, accept_len, bonus
            )
            self._ensure_accept_bonus_buffers(bs)
            slot = self._accept_bonus_buffer_slot
            self._accept_bonus_buffer_slot = (slot + 1) % 2
            commit_lens = self._commit_lens_bufs[slot][:bs]
            out_tokens = self._out_tokens_bufs[slot][:bs]
            new_seq_lens = self._new_seq_lens_bufs[slot][:bs]
            dflash_commit_block(
                candidates=draft_tokens,
                num_correct_drafts=accept_len,
                bonus_tokens=bonus,
                prefix_lens=prefix_lens[:bs],
                out_tokens=out_tokens,
                num_accept_tokens_out=commit_lens,
                new_seq_lens_out=new_seq_lens,
            )
        else:
            if target_predict is None:
                target_predict = torch.argmax(logits_output.next_token_logits, dim=-1)
            target_predict = target_predict.view(bs, block_size)
            _sync_decision(self._decision_group, target_predict)
            self._ensure_accept_bonus_buffers(bs)
            slot = self._accept_bonus_buffer_slot
            self._accept_bonus_buffer_slot = (slot + 1) % 2
            accept_len = self._accept_len_buf[:bs]
            commit_lens = self._commit_lens_bufs[slot][:bs]
            bonus = self._bonus_id_bufs[slot][:bs]
            out_tokens = self._out_tokens_bufs[slot][:bs]
            new_seq_lens = self._new_seq_lens_bufs[slot][:bs]
            if self._use_triton_accept_bonus:
                _compute_dflash_accept_bonus_triton_unchecked(
                    candidates=draft_tokens,
                    target_top1=target_predict,
                    accept_lens_out=accept_len,
                    commit_lens_out=commit_lens,
                    bonus_ids_out=bonus,
                    out_tokens_out=out_tokens,
                    prefix_lens=prefix_lens[:bs],
                    new_seq_lens_out=new_seq_lens,
                )
            else:
                accept_len, bonus = compute_dflash_correct_drafts_and_bonus(
                    candidates=draft_tokens, target_predict=target_predict
                )
                dflash_commit_block(
                    candidates=draft_tokens,
                    num_correct_drafts=accept_len,
                    bonus_tokens=bonus,
                    prefix_lens=prefix_lens[:bs],
                    out_tokens=out_tokens,
                    num_accept_tokens_out=commit_lens,
                    new_seq_lens_out=new_seq_lens,
                )

        if verify is not None:
            verify.commit(
                batch,
                logits_output=logits_output,
                accept=_VerifyAccept(tokens=out_tokens, accept_lens=commit_lens),
            )
        elif batch.return_logprob and not batch.forward_mode.is_idle():
            compute_spec_logprobs(
                batch,
                logits_output,
                out_tokens.reshape(-1),
                chain_stride=block_size,
            )

        if verified_mask is not None:
            logits_output.sampling_mask_output = verified_mask.build_output(
                out_tokens=out_tokens,
                commit_lens=commit_lens,
                group=self._decision_group,
            )
        elif mask_requested:
            # In a wholly greedy batch the native policy is a point mass.
            sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
                sampling_info,
                next_token_logits=logits_output.next_token_logits,
                draft_input=draft_input,
                draft_token_num=block_size,
                bs=bs,
            )
            logits_output.sampling_mask_output = sampling_mask_capture.build_output(
                out_tokens=out_tokens, commit_lens=commit_lens
            )

        if self._need_mamba_verify_commit:
            assert seq_lens_pre_verify is not None
            self._update_target_mamba_state_after_verify(
                batch=batch,
                seq_lens_pre_verify=seq_lens_pre_verify,
                seq_lens_post_verify=new_seq_lens,
                commit_lens=commit_lens,
            )

        if on_publish is not None:
            on_publish(new_seq_lens)

        # --- Phase F: Zero-Sync GPU Commit of Draft Context (`h_prev`, `aux_prev`, `gdn_bnd`, `qsa_phys`) ---
        aux_hid = (
            self._verify_aux_hid[: bs * block_size]
            if self._use_hook_aux_capture
            else logits_output.hidden_states
        )
        if aux_hid is None or aux_hid.shape[-1] != 5 * self.cfg.hidden_size:
            raise RuntimeError(
                f"Qwen4DSpine2Worker verify requires [N, {5 * self.cfg.hidden_size}] target aux hidden states, got {None if aux_hid is None else tuple(aux_hid.shape)}."
            )
        self._commit_verify_states(
            req_pool_indices=batch.req_pool_indices[:bs],
            commit_lens=commit_lens,
            new_seq_lens=new_seq_lens,
            aux_hid=aux_hid,
            bs=bs,
        )
        logits_output.hidden_states = None

        next_draft_input = make_draft_input_v2(
            bonus_tokens=bonus, new_seq_lens=new_seq_lens
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens.reshape(-1),
            accept_lens=commit_lens,
            next_draft_input=next_draft_input,
            can_run_cuda_graph=can_run_cuda_graph,
            speculative_num_draft_tokens=block_size,
            new_seq_lens=new_seq_lens,
            routed_experts_output=target_out.routed_experts_output,
            indexer_topk_output=target_out.indexer_topk_output,
            kv_weight_version_record=target_out.kv_weight_version_record,
        )
