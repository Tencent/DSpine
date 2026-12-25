"""DSpine2 Speculative Decoding Worker (`Glm53DSpine2Worker`) for SGLang 1.0.0 (`SpecV2`).

Integrates `Glm53DSpine2DraftModel` with `zai-org/GLM-5.3-Flash` (`Glm5NextForConditionalGeneration`):
  - Strictly Draft-Side Boundary (Zero Target Model Intrusion):
    * 0 modifications to target model operators, verification paths, `LogitsProcessor` attributes,
      or generic speculative acceptance logic.
  - Shared Target State Readers (`0 B/tok` persistent draft KV):
    * Reads Target's `MLATokenToKVPool` / `DSATokenToKVPool` across `BF16`, scalar `FP8`,
      packed 528-byte DSA Block-128 `FP8`, and Block-16 `FP4`.
    * Reads Target's KDA linear state pool (`[slot, local_H, 128, 128]`) with boundary-aligned
      4-tap `Conv1d + SiLU` and `scalar_sink` complementary modulation.
  - Arbitrary `block_size >= 2` + Online Causal Cropping (`--speculative-num-draft-tokens K`).
  - Full `TP = 1, 2, 4, 8, 16` support with compact BF16 AllReduce, TP-sharded FFN & Pass-1 LM Head,
    generalized `Glm53ExactSampler` on all TP sizes, dynamic buffer expansion above max graph batch,
    and compact `EXTEND` hooks.
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import weakref

import torch
import torch.distributed as dist
import triton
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

from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.logprob_processor import compute_spec_logprobs

try:
    from sglang.srt.lora.layers import unwrap_lora_layer
except ImportError:
    from sglang.srt.lora.utils import unwrap_lora_layer

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker

try:
    from sglang.srt.managers.utils import GenerationBatchResult
except ImportError:
    from sglang.srt.speculative.spec_info import GenerationBatchResult

from sglang.srt.model_executor.cuda_graph_config import Backend

try:
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
except ImportError:
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardMode,
    )

try:
    from sglang.srt.runtime_context import mamba_track_grid
except ImportError:
    from sglang.srt.mem_cache.common import mamba_track_grid

from sglang.srt.runtime_context import (
    get_exec,
    get_model,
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

from sglang.srt.speculative.dflash_utils import apply_dflash_verify_logits_adjustments
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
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

from sglang.srt.utils import async_h2d, is_cuda, is_hip, is_xpu

try:
    from sglang.srt.configs.hybrid_arch import mambaish_config
except ImportError:
    from sglang.srt.utils import mambaish_config

from sglang_dspine.glm53.config import Glm53DSpine2Config
from sglang_dspine.glm53.kernels import (
    _commit_glm53_extend_states_kernel,
    _commit_glm53_verify_states_kernel,
    _normalize_dsa_extend_5layer_kernel,
    _normalize_dsa_phys_slots_5layer_kernel,
    _normalize_dsa_phys_slots_kernel,
    _stage_glm53_draft_graph_inputs_kernel,
)
from sglang_dspine.glm53.sampling_graph import (
    Glm53ExactSampler,
    glm53_sparse_prob_rejection_sample,
)
from sglang_dspine.hw_profile import get_draft_hw_profile
from sglang_dspine.models.glm53_dspine2 import DSAKVPoolDesc, Glm53DSpine2DraftModel
from sglang_dspine.qwen4.tail_and_commit import (
    commit_dflash_block,
    lossless_sparse_rejection_sample,
)
from sglang_dspine.qwen4.worker import (
    _continue_slot,
    _is_all_greedy,
    _resolve_full_vocab_weight,
    _sync_decision,
)

dflash_commit_block = _dflash_commit_block or commit_dflash_block
logger = logging.getLogger(__name__)


def _load_glm53_draft_checkpoint_weights(
    draft_path: str, device: torch.device, revision: Optional[str] = None
) -> Dict[str, torch.Tensor]:
    """Load GLM-5.3 DSpine2 weights from a local directory or HuggingFace Hub repo."""
    from safetensors.torch import load_file

    root = Path(draft_path).expanduser()
    if not root.is_dir():
        if root.exists() or root.is_absolute() or str(draft_path).startswith("."):
            raise FileNotFoundError(f"Missing local draft directory: {draft_path}")
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                str(draft_path),
                revision=revision,
                allow_patterns=["config.json", "*.safetensors", "*.bin", "*.pt"],
            )
        )

    files = sorted(root.glob("*.safetensors"))
    if not files:
        files = sorted(root.glob("*.bin")) + sorted(root.glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No draft weights found under {root}")

    merged: Dict[str, torch.Tensor] = {}
    for path in files:
        if path.suffix == ".safetensors":
            dev_arg = (
                f"cuda:{torch.cuda.current_device()}"
                if (device.type == "cuda" and device.index is None)
                else str(device)
            )
            tensors = load_file(str(path), device=dev_arg)
        else:
            ck = torch.load(str(path), map_location=device, weights_only=True)
            tensors = ck.get("model", ck) if isinstance(ck, dict) else ck
        if not isinstance(tensors, dict):
            raise ValueError(f"Expected a state dict in {path.name}")
        for name, value in tensors.items():
            key = name.removeprefix("model.")
            if key in merged:
                raise ValueError(f"Duplicate draft parameter {key!r} in {path.name}")
            merged[key] = value
    return merged


def _extract_extend_end_indices(fb: Any) -> Optional[List[int]]:
    """Return 0-based sequence-end row indices in a ragged EXTEND batch when metadata is ready."""
    if fb is None:
        return None
    ext_lens = getattr(fb, "extend_seq_lens_cpu", None)
    if ext_lens is None:
        return None
    try:
        vals = (
            [int(x) for x in ext_lens.tolist()]
            if isinstance(ext_lens, torch.Tensor)
            else [int(x) for x in ext_lens]
        )
    except Exception:
        return None
    if not vals or any(v <= 0 for v in vals):
        return None
    ends = []
    acc = 0
    for v in vals:
        acc += v
        ends.append(acc - 1)
    return ends


class Glm53DSpine2Worker(BaseSpecWorker):
    """SpecV2 speculative worker for `GLM-5.3-Flash DSpine2`."""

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
            raise ValueError("Glm53DSpine2Worker requires `target_worker`.")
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
        raw_dev = torch.device(target_worker.device)
        if raw_dev.type == "cuda" and raw_dev.index is None:
            self.device = torch.device("cuda", int(gpu_id))
        else:
            self.device = raw_dev
        self._hw_profile = get_draft_hw_profile(self.device)
        try:
            from sglang.srt.layers.dp_attention import get_dp_tp_group

            self._tp_sync = SpecTpSync(get_dp_tp_group())
        except TypeError:
            self._tp_sync = SpecTpSync()
        self._decision_group = (
            get_parallel().tp_group if int(get_parallel().tp_size) > 1 else None
        )

        spec_cfg = get_spec()
        draft_path = spec_cfg.speculative_draft_model_path
        if not draft_path:
            raise ValueError(
                "Glm53DSpine2Worker requires `--speculative-draft-model-path`."
            )

        self._hosts_draft = int(get_parallel().pp_size) == 1
        self.draft_hf_config = get_config(
            draft_path, trust_remote_code=get_model().trust_remote_code
        )
        base_cfg = Glm53DSpine2Config.from_hf_config(self.draft_hf_config)
        req_block_size = int(
            spec_cfg.speculative_num_draft_tokens or base_cfg.block_size
        )
        self.cfg = base_cfg.with_active_block_size(req_block_size)
        self.block_size = self.cfg.block_size

        self._mask_token_id = int(self.cfg.mask_token_id)
        self._topk_cand = int(self.cfg.pass1_topk_cand)
        self._use_fp8 = bool(
            self.cfg.use_fp8_weights and is_cuda() and self._hw_profile.supports_fp8
        )

        supports_triton = is_cuda() or is_hip() or is_xpu()
        self._use_triton_prepare_block = supports_triton
        self._use_triton_accept_bonus = supports_triton
        self._use_commit_metadata = (
            is_cuda() and envs.SGLANG_OPT_DFLASH_COMMIT_METADATA.get()
        )

        self._block_pos_offsets = torch.arange(
            self.block_size, dtype=torch.int64, device=self.device
        ).unsqueeze(0)
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(20260401)
        self._exact_sampler = Glm53ExactSampler() if is_cuda() else None
        self._rej_step_counter: int = 0
        self._rej_u_acc_buf: Optional[torch.Tensor] = None
        self._sync_ab_buf: Optional[torch.Tensor] = None

        self._accept_bonus_buffer_cap: int = 0
        self._accept_bonus_buffer_slot: int = 0
        self._accept_len_buf: Optional[torch.Tensor] = None
        self._commit_lens_bufs: List[torch.Tensor] = []
        self._bonus_id_bufs: List[torch.Tensor] = []
        self._out_tokens_bufs: List[torch.Tensor] = []
        self._new_seq_lens_bufs: List[torch.Tensor] = []
        self._mamba_commit_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._slot_req_owner: Dict[int, Tuple[weakref.ReferenceType[Any], int]] = {}

        self._draft_graphs: Dict[Tuple[int, str], torch.cuda.CUDAGraph] = {}
        self._capture_bs_list: List[int] = []
        self._graph_pool = None
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._in_eager_verify: bool = False

        if self._hosts_draft:
            self.draft_model = Glm53DSpine2DraftModel(
                self.cfg, active_block_size=self.block_size
            )
            draft_rev = getattr(spec_cfg, "speculative_draft_model_revision", None)
            draft_sd = _load_glm53_draft_checkpoint_weights(
                draft_path, torch.device("cpu"), revision=draft_rev
            )
            self.draft_model.load_weights(draft_sd.items())
            del draft_sd
            self.draft_model.to(self.device)
            self.draft_model.eval()
            logger.info(
                "Loaded Glm53DSpine2DraftModel from %s (block_size=%d/%d, proposals=%d, hw_tier=%s)",
                draft_path,
                self.block_size,
                self.cfg.ckpt_block_size,
                self.cfg.num_proposals,
                self._hw_profile.category,
            )

    def __getattr__(self, name: str):
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self.target_worker, name)

    @property
    def preloaded_weights_bytes(self) -> int:
        if not self._hosts_draft:
            return 0
        # Account for sharded/quantized draft weights + FP8 LM-Head + optional GU_e cache + hook/graph buffers
        base_gb = 5.1 if self._hw_profile.gue_cache_mode != "off" else 3.5
        return int(base_gb * (1024**3))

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

    def _build_dsa_kv_pool_descs(
        self, target_runner, target_model: torch.nn.Module
    ) -> Dict[int, DSAKVPoolDesc]:
        kv_pool = target_runner.token_to_kv_pool
        mla_pool = getattr(kv_pool, "full_kv_pool", kv_pool)
        layer_map = getattr(kv_pool, "full_attention_layer_id_mapping", None)
        start_layer = int(getattr(mla_pool, "start_layer", 0) or 0)
        page_size = max(1, int(getattr(mla_pool, "page_size", 1) or 1))
        quant_method = getattr(mla_pool, "quant_method", None)
        quant_name = str(getattr(quant_method, "name", "unquantized") or "unquantized")

        kv_buf_list = getattr(mla_pool, "kv_buffer", None)
        kv_sc_list = getattr(mla_pool, "kv_scale_buffer", None)
        if kv_sc_list is None:
            kv_sc_list = getattr(mla_pool, "native_k_scale_buffer", None)

        descs: Dict[int, DSAKVPoolDesc] = {}
        lm_layers = target_model.model.layers
        for lid in self._dsa_lids:
            local_idx = (
                int(layer_map[lid])
                if isinstance(layer_map, dict) and lid in layer_map
                else (lid - start_layer)
            )
            kv_buf = None
            if hasattr(mla_pool, "get_key_buffer"):
                try:
                    kv_buf = mla_pool.get_key_buffer(lid)
                except Exception:
                    kv_buf = None
            if (
                kv_buf is None
                and isinstance(kv_buf_list, list)
                and 0 <= local_idx < len(kv_buf_list)
            ):
                kv_buf = kv_buf_list[local_idx]
            if kv_buf is None and hasattr(kv_pool, "layer_router"):
                kv_buf = kv_pool.layer_router.read(lid).key()
            if kv_buf is None:
                raise RuntimeError(
                    f"Cannot resolve Target MLA kv_buffer for DSA layer {lid}."
                )

            sc_buf = (
                kv_sc_list[local_idx]
                if (isinstance(kv_sc_list, list) and 0 <= local_idx < len(kv_sc_list))
                else None
            )

            layer_obj = lm_layers[lid]
            sa_mod = getattr(layer_obj, "self_attn", None)
            attn_mod = getattr(sa_mod, "attn_mqa", None) or getattr(
                sa_mod, "attn", None
            )
            k_gsc = 1.0
            if quant_name == "nvfp4" and hasattr(quant_method, "get_bmm_scales"):
                k_gsc, _ = quant_method.get_bmm_scales(lid)
            elif (
                kv_buf.dtype == torch.float8_e4m3fn
                and int(kv_buf.shape[-1]) == 512
                and attn_mod is not None
            ):
                ks_val = getattr(attn_mod, "k_scale_float", None)
                if isinstance(ks_val, (int, float)) and float(ks_val) > 0.0:
                    k_gsc = float(ks_val)

            descs[lid] = DSAKVPoolDesc.from_mla_pool_buffer(
                kv_buf,
                kv_scale_buf=sc_buf,
                k_global_scale=float(k_gsc),
                page_size=page_size,
                quant_name=quant_name,
            )
        return descs

    def _ensure_verify_capture_capacity(self, needed_rows: int) -> None:
        """Dynamically expand verify hook capture buffers when eager batch exceeds max graph bs."""
        if needed_rows <= self._verify_cap_rows:
            return
        new_cap = max(int(needed_rows), self._verify_cap_rows * 2)
        H = self.cfg.hidden_size
        self._verify_final_hid = torch.zeros(
            (new_cap, H), device=self.device, dtype=torch.bfloat16
        )
        for klid in list(self._verify_kda_x.keys()):
            self._verify_kda_x[klid] = torch.zeros(
                (new_cap, H), device=self.device, dtype=torch.bfloat16
            )
        self._verify_dsa_idx = torch.full(
            (5, new_cap, 2056), -1, device=self.device, dtype=torch.int32
        )
        self._verify_cap_rows = new_cap

    def init_attention_backends(self) -> None:
        if not self._hosts_draft:
            return

        target_runner = self.target_worker.model_runner
        target_model = target_runner.model
        if hasattr(target_model, "set_dflash_layers_to_capture"):
            if not getattr(target_model, "capture_aux_hidden_states", False):
                target_model.set_dflash_layers_to_capture(
                    list(self.cfg.target_layer_ids)
                )
        else:
            raise RuntimeError(
                "Target GLM-5.3 model must implement `set_dflash_layers_to_capture`."
            )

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
        max_sched_bs = int(get_schedule().max_running_requests or 32)
        self._max_bs = max(max_graph_bs, max_sched_bs, 32)
        if self._exact_sampler is not None:
            self._exact_sampler.max_bs = max(64, self._max_bs)

        def _graph_safe_tp_all_reduce(x: torch.Tensor) -> torch.Tensor:
            dist.all_reduce(x, op=dist.ReduceOp.SUM, group=tp_device_group)
            return x

        def _graph_safe_tp_all_gather(
            dst_u32: torch.Tensor, src_u32: torch.Tensor
        ) -> None:
            dist.all_gather_into_tensor(
                dst_u32.view(torch.int32),
                src_u32.view(torch.int32),
                group=tp_device_group,
            )

        self.draft_model.bind_target_vocab_and_pack(
            embed_w_full,
            head_w_full,
            device=self.device,
            use_fp8=self._use_fp8,
            max_bs=self._max_bs,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_device_group,
            all_reduce_fn=(_graph_safe_tp_all_reduce if tp_size > 1 else None),
            all_gather_fn=(_graph_safe_tp_all_gather if tp_size > 1 else None),
            hw_profile=self._hw_profile,
        )
        del head_w_full

        # Resolve shared Target DSA-MLA KV pools & KDA linear state pools
        self._dsa_lids = tuple(self.cfg.dsa_target_layers)
        self._dsa_kv_descs = self._build_dsa_kv_pool_descs(target_runner, target_model)

        req_kda = list(self.cfg.required_kda_layers)
        if len(req_kda) == 0:
            self._kda_bnd_lids: Tuple[int, int] = (42, 44)
        elif len(req_kda) == 1:
            self._kda_bnd_lids = (req_kda[0], req_kda[0])
        else:
            self._kda_bnd_lids = (req_kda[0], req_kda[1])

        attn_backend = target_runner.attn_backend
        self._need_mamba_verify_commit = mambaish_config(
            target_runner.model_config
        ) is not None and hasattr(attn_backend, "update_mamba_state_after_mtp_verify")
        linear_backend = getattr(attn_backend, "linear_attn_backend", attn_backend)
        self._linear_backend = linear_backend
        self._kda_ssm_pools = {
            lid: linear_backend.state_layer_cache(lid).temporal
            for lid in self.cfg.required_kda_layers
        }

        # Compact per-request Draft state pools (zero Target LogitsProcessor mutation!)
        req_pool = target_runner.req_to_token_pool
        self._max_reqs = int(req_pool.req_to_token.shape[0])
        req_to_mamba = getattr(req_pool, "req_index_to_mamba_index_mapping", None)
        if req_to_mamba is None:
            req_to_mamba = getattr(req_pool, "req_to_mamba_index", None)
        self._req_to_mamba_buf = (
            req_to_mamba
            if req_to_mamba is not None
            else torch.full(
                (self._max_reqs,), -1, device=self.device, dtype=torch.int32
            )
        )

        H = self.cfg.hidden_size
        K_sel = self.cfg.k_sel
        self._block_ksel = triton.next_power_of_2(max(16, K_sel))
        self._req_h_prev = torch.zeros(
            (self._max_reqs, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_aux_prev = torch.zeros(
            (self._max_reqs, 5, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_bnd0 = torch.zeros(
            (self._max_reqs, 3, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_bnd1 = torch.zeros(
            (self._max_reqs, 3, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_bnd_val = torch.zeros(
            (self._max_reqs, 3), device=self.device, dtype=torch.bool
        )
        self._req_dsa_phys = torch.full(
            (5, self._max_reqs, K_sel), -1, device=self.device, dtype=torch.int32
        )
        self._req_dsa_cnt = torch.zeros(
            (5, self._max_reqs), device=self.device, dtype=torch.int32
        )
        self._dummy_kda_ext = torch.zeros(
            (1, H), device=self.device, dtype=torch.bfloat16
        )
        self._zero_row_offs = torch.zeros(
            (max(self._max_reqs, 256),), device=self.device, dtype=torch.int32
        )

        # Static capture buffers populated inside Target's `TARGET_VERIFY` CUDA Graph
        max_ver_rows = max(self._max_bs + 4, 256) * self.block_size
        self._verify_cap_rows = max_ver_rows
        self._verify_final_hid = torch.zeros(
            (max_ver_rows, H), device=self.device, dtype=torch.bfloat16
        )
        k0, k1 = self._kda_bnd_lids
        self._verify_kda_x: Dict[int, torch.Tensor] = {
            k0: torch.zeros(
                (max_ver_rows, H), device=self.device, dtype=torch.bfloat16
            ),
        }
        if k1 != k0:
            self._verify_kda_x[k1] = torch.zeros(
                (max_ver_rows, H), device=self.device, dtype=torch.bfloat16
            )
        self._verify_dsa_idx = torch.full(
            (5, max_ver_rows, 2056), -1, device=self.device, dtype=torch.int32
        )
        self._verify_dsa_cols: Dict[int, int] = {lid: 2048 for lid in self._dsa_lids}

        # Static capture buffers populated inside Target's `Phase.PREFILL` (`breakable` / `full`) CUDA Graph
        prefill_cfg = getattr(get_exec().graph.cuda_graph_config, "prefill", None)
        pcg_enabled = (
            prefill_cfg is not None
            and getattr(prefill_cfg, "backend", Backend.DISABLED) != Backend.DISABLED
        )
        if pcg_enabled:
            pcg_bs = list(getattr(prefill_cfg, "bs", None) or [4096])
            try:
                from sglang.srt.layers.dp_attention import get_cuda_graph_max_batch_size

                max_pcg_rows = max(
                    max(get_cuda_graph_max_batch_size(int(n)) for n in pcg_bs),
                    4096,
                )
            except Exception:
                max_pcg_rows = max(max(int(n) for n in pcg_bs), 4096)
        else:
            max_pcg_rows = 0
        self._pcg_cap_rows: int = max_pcg_rows
        if max_pcg_rows > 0:
            self._pcg_final_hid: Optional[torch.Tensor] = torch.zeros(
                (max_pcg_rows, H), device=self.device, dtype=torch.bfloat16
            )
            self._pcg_kda_x: Dict[int, torch.Tensor] = {
                k0: torch.zeros(
                    (max_pcg_rows, H), device=self.device, dtype=torch.bfloat16
                ),
            }
            if k1 != k0:
                self._pcg_kda_x[k1] = torch.zeros(
                    (max_pcg_rows, H), device=self.device, dtype=torch.bfloat16
                )
            self._pcg_dsa_idx: Optional[torch.Tensor] = torch.full(
                (5, max_pcg_rows, 2056), -1, device=self.device, dtype=torch.int32
            )
        else:
            self._pcg_final_hid = None
            self._pcg_kda_x = {}
            self._pcg_dsa_idx = None
        self._pcg_dsa_cols: Dict[int, int] = {lid: 2048 for lid in self._dsa_lids}

        self._extend_final_hid: Optional[torch.Tensor] = None
        self._extend_final_hid_is_compact: bool = False
        self._extend_kda_x: Dict[int, torch.Tensor] = {}
        self._extend_kda_end_rows: Dict[int, Optional[List[int]]] = {}
        self._extend_dsa_idx: Dict[int, torch.Tensor] = {}
        self._extend_dsa_is_compact: Dict[int, bool] = {}
        self._extend_dsa_is_paged: Dict[int, bool] = {}
        self._extend_dsa_row_offs: Dict[int, Optional[torch.Tensor]] = {}

        self._install_target_hooks(target_model, target_runner)
        self._alloc_step_staging_buffers(self._max_bs)

        first_kvd = self._dsa_kv_descs[self._dsa_lids[0]]
        logger.info(
            "Glm53DSpine2Worker initialized: tp=%d/%d, block=%d, fp8=%s, tp_mlp=%s, tp_lm=%s, gue_cache=%s, kv_mode=%d, hw_tier=%s, max_bs=%d",
            tp_rank,
            tp_size,
            self.block_size,
            self.draft_model.use_fp8,
            self.draft_model._tp_sharded_mlp,
            self.draft_model._tp_sharded_lm_head,
            self.draft_model._has_gue_cache,
            first_kvd.kv_quant_mode,
            self._hw_profile.category,
            self._max_bs,
        )

    def _clear_extend_eager_captures(self) -> None:
        self._extend_final_hid = None
        self._extend_final_hid_is_compact = False
        self._extend_kda_x.clear()
        self._extend_kda_end_rows.clear()
        self._extend_dsa_idx.clear()
        self._extend_dsa_is_compact.clear()
        self._extend_dsa_is_paged.clear()
        self._extend_dsa_row_offs.clear()

    def _install_target_hooks(
        self, target_model: torch.nn.Module, target_runner
    ) -> None:
        """Read-only runtime hooks capturing final_hid, KDA boundary inputs, and DSA indices."""
        lm_model = target_model.model
        try:
            from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
                get_breakable_capture_recorder as _get_bcg_recorder,
            )
        except ImportError:
            _get_bcg_recorder = None
        try:
            from sglang.srt.model_executor.forward_context import (
                get_forward_batch as _get_ctx_fb,
            )
        except ImportError:
            _get_ctx_fb = None

        def _resolve_fb(fb):
            if fb is not None:
                return fb
            if _get_ctx_fb is not None:
                try:
                    return _get_ctx_fb()
                except Exception:
                    return None
            return None

        def _is_verify_call(fb) -> bool:
            fb_r = _resolve_fb(fb)
            if fb_r is not None and hasattr(fb_r, "forward_mode"):
                return bool(fb_r.forward_mode.is_target_verify())
            return bool(self._in_eager_verify)

        def _is_prefill_capturing() -> bool:
            return bool(
                torch.cuda.is_current_stream_capturing()
                or (_get_bcg_recorder is not None and _get_bcg_recorder() is not None)
            )

        def _lp_pre_hook(mod, args):
            if len(args) < 2 or not isinstance(args[1], torch.Tensor):
                return
            h = args[1]
            fb = args[3] if len(args) > 3 else None
            n = h.shape[0]
            if _is_verify_call(fb):
                if n <= self._verify_cap_rows:
                    self._verify_final_hid[:n].copy_(h)
            elif _is_prefill_capturing():
                if self._pcg_final_hid is not None and n <= self._pcg_cap_rows:
                    self._pcg_final_hid[:n].copy_(h)
            else:
                # Compact EXTEND capture: keep only the 1 end token per request for long prefill batches
                ends = _extract_extend_end_indices(_resolve_fb(fb)) if n >= 256 else None
                if ends is not None and ends[-1] < n:
                    idx_t = async_h2d(ends, dtype=torch.int64, device=h.device)
                    self._extend_final_hid = h.index_select(0, idx_t)
                    self._extend_final_hid_is_compact = True
                else:
                    self._extend_final_hid = h
                    self._extend_final_hid_is_compact = False

        self._hooks.append(
            target_model.logits_processor.register_forward_pre_hook(_lp_pre_hook)
        )

        for klid in sorted(set(self._kda_bnd_lids)):
            sa_mod = lm_model.layers[klid].self_attn

            def _make_kda_hook(layer_id: int):
                def _kda_pre(mod, args, kwargs):
                    x_in = kwargs.get("hidden_states", None)
                    if x_in is None and len(args) >= 1:
                        x_in = args[0]
                    if isinstance(x_in, tuple):
                        x_in = x_in[0]
                    if x_in is None:
                        return
                    fb = kwargs.get("forward_batch", args[1] if len(args) > 1 else None)
                    n = x_in.shape[0]
                    if _is_verify_call(fb):
                        if n <= self._verify_cap_rows:
                            self._verify_kda_x[layer_id][:n].copy_(x_in)
                    elif _is_prefill_capturing():
                        if layer_id in self._pcg_kda_x and n <= self._pcg_cap_rows:
                            self._pcg_kda_x[layer_id][:n].copy_(x_in)
                    else:
                        # Compact EXTEND capture: keep at most the last 3 tokens per sequence
                        ends = (
                            _extract_extend_end_indices(_resolve_fb(fb))
                            if n >= 256
                            else None
                        )
                        if ends is not None and ends[-1] < n:
                            gather_rows: List[int] = []
                            compact_ends: List[int] = []
                            prev_end = -1
                            for e in ends:
                                el = e - prev_end
                                prev_end = e
                                take = min(3, el)
                                for off in range(take - 1, -1, -1):
                                    gather_rows.append(e - off)
                                compact_ends.append(len(gather_rows) - 1)
                            idx_t = async_h2d(
                                gather_rows, dtype=torch.int64, device=x_in.device
                            )
                            self._extend_kda_x[layer_id] = x_in.index_select(0, idx_t)
                            self._extend_kda_end_rows[layer_id] = compact_ends
                        else:
                            self._extend_kda_x[layer_id] = x_in
                            self._extend_kda_end_rows[layer_id] = None

                return _kda_pre

            self._hooks.append(
                sa_mod.register_forward_pre_hook(_make_kda_hook(klid), with_kwargs=True)
            )

        for slot, dlid in enumerate(self._dsa_lids):
            layer_mod = lm_model.layers[dlid]

            def _make_dsa_layer_hook(s_idx: int, layer_id: int):
                def _dsa_post(mod, args, output):
                    if not isinstance(output, tuple) or len(output) < 2:
                        return
                    topk = output[1]
                    if topk is None:
                        return
                    fb = args[2] if len(args) > 2 else None
                    n, cols = topk.shape
                    if _is_verify_call(fb):
                        if n <= self._verify_cap_rows:
                            c_lim = min(cols, 2056)
                            self._verify_dsa_idx[s_idx, :n, :c_lim].copy_(
                                topk[:, :c_lim]
                            )
                            self._verify_dsa_cols[layer_id] = c_lim
                    elif _is_prefill_capturing():
                        if self._pcg_dsa_idx is not None and n <= self._pcg_cap_rows:
                            c_lim = min(cols, 2056)
                            self._pcg_dsa_idx[s_idx, :n, :c_lim].copy_(
                                topk[:, :c_lim]
                            )
                            self._pcg_dsa_cols[layer_id] = c_lim
                    else:
                        is_paged = True
                        row_offs = None
                        fb_r = _resolve_fb(fb)
                        if fb_r is not None:
                            try:
                                attn_be = target_runner.attn_backend
                                dsa_be = getattr(attn_be, "attn_backend", attn_be)
                                if hasattr(dsa_be, "get_indexer_metadata"):
                                    meta = dsa_be.get_indexer_metadata(layer_id, fb_r)
                                    if meta is not None:
                                        tm = getattr(
                                            meta, "topk_transform_method", None
                                        )
                                        if tm == TopkTransformMethod.RAGGED:
                                            is_paged = False
                                            row_offs = getattr(
                                                meta.attn_metadata,
                                                "topk_indices_offset",
                                                None,
                                            )
                                        elif (
                                            tm is not None
                                            and tm != TopkTransformMethod.PAGED
                                        ):
                                            is_paged = False
                            except Exception:
                                pass
                        ends = (
                            _extract_extend_end_indices(fb_r) if n >= 256 else None
                        )
                        if ends is not None and ends[-1] < n:
                            idx_t = async_h2d(
                                ends, dtype=torch.int64, device=topk.device
                            )
                            self._extend_dsa_idx[layer_id] = topk.index_select(0, idx_t)
                            self._extend_dsa_is_compact[layer_id] = True
                            if (not is_paged) and isinstance(row_offs, torch.Tensor):
                                row_offs = row_offs.index_select(0, idx_t)
                        else:
                            self._extend_dsa_idx[layer_id] = topk
                            self._extend_dsa_is_compact[layer_id] = False
                        self._extend_dsa_is_paged[layer_id] = is_paged
                        self._extend_dsa_row_offs[layer_id] = row_offs

                return _dsa_post

            self._hooks.append(
                layer_mod.register_forward_hook(_make_dsa_layer_hook(slot, dlid))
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
        self._g_bnd0 = torch.zeros((max_bs, 3, H), device=dev, dtype=torch.bfloat16)
        self._g_bnd1 = torch.zeros((max_bs, 3, H), device=dev, dtype=torch.bfloat16)
        self._g_bnd_val = torch.zeros((max_bs, 3), device=dev, dtype=torch.bool)
        self._g_dsa_sel = torch.full(
            (5, max_bs, K_sel), -1, device=dev, dtype=torch.int32
        )
        self._g_dsa_cnt = torch.zeros((5, max_bs), device=dev, dtype=torch.int32)
        self._g_mamba_slots = torch.full((max_bs,), -1, device=dev, dtype=torch.int32)

        self._g_temps = torch.ones((max_bs,), device=dev, dtype=torch.float32)
        self._g_top_ks = torch.full((max_bs,), -1, device=dev, dtype=torch.int32)
        self._g_top_ps = torch.ones((max_bs,), device=dev, dtype=torch.float32)
        self._g_min_ps = torch.zeros((max_bs,), device=dev, dtype=torch.float32)
        self._g_is_greedy = torch.ones((max_bs,), device=dev, dtype=torch.bool)
        self._g_u_rand = torch.zeros((max_bs, B_prop), device=dev, dtype=torch.float32)
        self._rej_u_acc_buf = torch.zeros(
            (max_bs, B_prop), device=dev, dtype=torch.float32
        )
        self._sync_ab_buf = torch.zeros((max_bs, 2), device=dev, dtype=torch.int64)

        self._verify_block_ids_buf = torch.zeros(
            (max_bs, self.block_size), device=dev, dtype=torch.int64
        )
        self._verify_positions_buf = torch.zeros(
            (max_bs, self.block_size), device=dev, dtype=torch.int64
        )
        self._verify_cache_loc_buf = torch.zeros(
            (max_bs, self.block_size), device=dev, dtype=torch.int64
        )

        self._dsa_sel_views_cache: Dict[int, Dict[int, torch.Tensor]] = {}
        self._dsa_cnt_views_cache: Dict[int, Dict[int, torch.Tensor]] = {}
        self._kda_bnd_views_cache: Dict[int, Dict[int, torch.Tensor]] = {}

    def _get_staged_dict_views(
        self, bs_g: int
    ) -> Tuple[
        Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]
    ]:
        sel_d = self._dsa_sel_views_cache.get(bs_g)
        if sel_d is None:
            sel_d = {
                lid: self._g_dsa_sel[i, :bs_g] for i, lid in enumerate(self._dsa_lids)
            }
            cnt_d = {
                lid: self._g_dsa_cnt[i, :bs_g] for i, lid in enumerate(self._dsa_lids)
            }
            k0, k1 = self._kda_bnd_lids
            bnd_d = {k0: self._g_bnd0[:bs_g], k1: self._g_bnd1[:bs_g]}
            self._dsa_sel_views_cache[bs_g] = sel_d
            self._dsa_cnt_views_cache[bs_g] = cnt_d
            self._kda_bnd_views_cache[bs_g] = bnd_d
            return sel_d, cnt_d, bnd_d
        return (
            sel_d,
            self._dsa_cnt_views_cache[bs_g],
            self._kda_bnd_views_cache[bs_g],
        )

    def _run_staged_draft_step(self, bs_g: int, mode: str) -> None:
        """Graph-capturable body: single-launch input+mamba gather + 5-Layer Draft + Tail."""
        _stage_glm53_draft_graph_inputs_kernel[(bs_g, 11)](
            self._g_req_idx,
            self._g_prefix_lens,
            self._req_to_mamba_buf,
            self._req_h_prev,
            self._req_aux_prev,
            self._req_bnd0,
            self._req_bnd1,
            self._req_bnd_val,
            self._req_dsa_phys,
            self._req_dsa_cnt,
            self._g_anc_pos,
            self._g_valid_prev,
            self._g_mamba_slots,
            self._g_h_prev,
            self._g_aux_prev,
            self._g_bnd0,
            self._g_bnd1,
            self._g_bnd_val,
            self._g_dsa_sel,
            self._g_dsa_cnt,
            bs_g,
            self._max_reqs,
            self._g_dsa_sel.shape[1],
            D=self.cfg.hidden_size,
            K_SEL=self.cfg.k_sel,
            BLOCK_KSEL=self._block_ksel,
            num_warps=8,
        )

        dsa_sel_dict, dsa_cnt_dict, kda_bnd_dict = self._get_staged_dict_views(bs_g)
        self.draft_model.forward_draft_step(
            anc_tok=self._g_anc_tok[:bs_g],
            anc_pos=self._g_anc_pos[:bs_g],
            valid_prev=self._g_valid_prev[:bs_g],
            h_prev=self._g_h_prev[:bs_g],
            aux_prev=self._g_aux_prev[:bs_g],
            dsa_kv_descs=self._dsa_kv_descs,
            dsa_sel_slots=dsa_sel_dict,
            dsa_sel_cnts=dsa_cnt_dict,
            kda_ssm_pools=self._kda_ssm_pools,
            kda_mamba_slots=self._g_mamba_slots[:bs_g],
            kda_bnd_x=kda_bnd_dict,
            kda_bnd_valid=self._g_bnd_val[:bs_g],
            kda_k_last=True,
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
                "Glm53DSpine2Worker: CUDA graph disabled by config; running Draft eager."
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
        if max_cand > self._max_bs:
            self._max_bs = max_cand
            self._alloc_step_staging_buffers(self._max_bs)
            self.draft_model.ensure_workspace(self._max_bs)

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
            warm = torch.zeros((1,), device=self.device, dtype=torch.float32)
            dist.all_reduce(
                warm, op=dist.ReduceOp.SUM, group=self.draft_model._tp_group
            )
            torch.cuda.synchronize(self.device)

        self._graph_pool = torch.cuda.graph_pool_handle()
        s_cap = torch.cuda.Stream(device=self.device)
        s_cap.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s_cap):
            for bs_g in self._capture_bs_list:
                for mode in ("greedy", "stochastic"):
                    for _ in range(2):
                        self._run_staged_draft_step(bs_g, mode)
                    torch.cuda.synchronize(self.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._graph_pool):
                        self._run_staged_draft_step(bs_g, mode)
                    self._draft_graphs[(bs_g, mode)] = g
        torch.cuda.current_stream(self.device).wait_stream(s_cap)
        logger.info(
            "Glm53DSpine2Worker captured %d Draft CUDA Graphs (buckets=%s, greedy+stochastic)",
            len(self._draft_graphs),
            self._capture_bs_list,
        )

    def _commit_extend_states(
        self, batch: ScheduleBatch, aux_hid: torch.Tensor
    ) -> None:
        ext_lens = batch.extend_lens
        if not ext_lens:
            return
        bs = len(ext_lens)

        req_pool_cpu = getattr(batch, "req_pool_indices_cpu", None)
        if req_pool_cpu is not None:
            slots_cpu = [int(x) for x in req_pool_cpu[:bs].tolist()]
        elif (
            batch.reqs
            and len(batch.reqs) >= bs
            and hasattr(batch.reqs[0], "req_pool_idx")
        ):
            slots_cpu = [int(r.req_pool_idx) for r in batch.reqs[:bs]]
        else:
            slots_cpu = [
                int(x) for x in batch.req_pool_indices[:bs].detach().cpu().tolist()
            ]

        cum_ends = list(itertools.accumulate(ext_lens))
        valid_rows = [i for i, el in enumerate(ext_lens) if int(el) > 0]
        if not valid_rows:
            return

        is_cont_int_cpu: List[int] = []
        for i in valid_rows:
            r_slot = slots_cpu[i]
            req_obj = batch.reqs[i] if i < len(batch.reqs) else None
            is_cont_int_cpu.append(
                1 if _continue_slot(self._slot_req_owner, r_slot, req_obj) else 0
            )

        nv = len(valid_rows)
        all_valid = nv == bs
        v_rows_t: Optional[torch.Tensor] = None
        if all_valid:
            # Zero-sync contiguous slice: avoids unpinned fancy-index H2D stream stalls!
            v_req = batch.req_pool_indices[:bs]
            v_seqlens = batch.seq_lens[:bs]
        else:
            v_rows_t = async_h2d(valid_rows, dtype=torch.int64, device=self.device)
            v_req = batch.req_pool_indices[:bs].index_select(0, v_rows_t)
            v_seqlens = batch.seq_lens[:bs].index_select(0, v_rows_t)

        end_rows_cpu = [cum_ends[i] - 1 for i in valid_rows]
        ext_lens_valid_cpu = [int(ext_lens[i]) for i in valid_rows]

        raw_fh = self._extend_final_hid
        is_compact_raw_fh = self._extend_final_hid_is_compact
        if (
            raw_fh is None
            and self._pcg_final_hid is not None
            and end_rows_cpu[-1] < self._pcg_cap_rows
        ):
            raw_fh = self._pcg_final_hid
            is_compact_raw_fh = False
        assert raw_fh is not None, (
            "Missing captured L44 final_hidden during EXTEND"
        )
        compact_fh = bool(
            is_compact_raw_fh and raw_fh.shape[0] == bs and all_valid
        )
        if is_compact_raw_fh and not compact_fh:
            if v_rows_t is None:
                v_rows_t = async_h2d(valid_rows, dtype=torch.int64, device=self.device)
            fh_tensor = raw_fh.index_select(0, v_rows_t)
            compact_fh = True
        else:
            fh_tensor = raw_fh

        k0, k1 = self._kda_bnd_lids
        kx0 = self._extend_kda_x.get(k0)
        kx1 = self._extend_kda_x.get(k1)
        k_ends0 = self._extend_kda_end_rows.get(k0)
        if (
            (kx0 is None or kx1 is None)
            and self._pcg_cap_rows > 0
            and end_rows_cpu[-1] < self._pcg_cap_rows
        ):
            kx0 = self._pcg_kda_x.get(k0)
            kx1 = self._pcg_kda_x.get(k1)
            k_ends0 = None
        has_kda = (kx0 is not None) and (kx1 is not None)
        kda_ends_cpu = (
            [int(k_ends0[i]) for i in valid_rows]
            if (has_kda and k_ends0 is not None and len(k_ends0) == bs)
            else end_rows_cpu
        )

        # Single non-blocking pinned H2D copy for all 4 per-sequence metadata rows!
        meta_ext = async_h2d(
            [end_rows_cpu, kda_ends_cpu, ext_lens_valid_cpu, is_cont_int_cpu],
            dtype=torch.int32,
            device=self.device,
        )
        v_end_rows = meta_ext[0]
        v_kda_end_rows = meta_ext[1]
        v_ext_lens = meta_ext[2]
        v_is_cont = meta_ext[3]

        _commit_glm53_extend_states_kernel[(nv, 6)](
            fh_tensor,
            aux_hid,
            kx0 if has_kda else self._dummy_kda_ext,
            kx1 if has_kda else self._dummy_kda_ext,
            v_req,
            v_end_rows,
            v_kda_end_rows,
            v_ext_lens,
            v_is_cont,
            self._req_h_prev,
            self._req_aux_prev,
            self._req_bnd0,
            self._req_bnd1,
            self._req_bnd_val,
            HAS_KDA=has_kda,
            COMPACT_FINAL_HID=compact_fh,
            D=self.cfg.hidden_size,
            num_warps=8,
        )

        if nv > self._zero_row_offs.shape[0]:
            self._zero_row_offs = torch.zeros(
                (nv * 2,), device=self.device, dtype=torch.int32
            )

        rtt = self.model_runner.req_to_token_pool.req_to_token
        seq_lens_cpu = getattr(batch, "seq_lens_cpu", None)
        short_all_le_ksel = (
            seq_lens_cpu is not None
            and int(seq_lens_cpu[:bs].max()) <= self.cfg.k_sel
        )
        no_eager_dsa = len(self._extend_dsa_idx) == 0

        # Fast-path 1 (99.98%+ of prefills): single 5-layer launch when all seq_lens <= K_SEL
        # or when Prefill CUDA Graph populated contiguous `self._pcg_dsa_idx`!
        if short_all_le_ksel:
            _normalize_dsa_extend_5layer_kernel[(nv, 5)](
                self._verify_dsa_idx,
                v_end_rows,
                self._zero_row_offs[:nv],
                v_req,
                v_seqlens,
                rtt,
                self._req_dsa_phys,
                self._req_dsa_cnt,
                self._verify_dsa_idx.stride(0),
                self._verify_dsa_idx.stride(1),
                rtt.stride(0),
                self._max_reqs,
                0,
                K_SEL=self.cfg.k_sel,
                BLOCK_KSEL=self._block_ksel,
                W_LOC=self.cfg.w_loc,
                IS_PAGED=True,
                num_warps=4,
            )
            self._clear_extend_eager_captures()
            return

        if (
            no_eager_dsa
            and self._pcg_dsa_idx is not None
            and end_rows_cpu[-1] < self._pcg_cap_rows
        ):
            pcg_is_paged = True
            pcg_full_offs: Optional[torch.Tensor] = None
            try:
                attn_be = self.model_runner.attn_backend
                dsa_be = getattr(
                    attn_be,
                    "full_attn_backend",
                    getattr(attn_be, "attn_backend", attn_be),
                )
                if hasattr(dsa_be, "get_topk_transform_method"):
                    tm = dsa_be.get_topk_transform_method(ForwardMode.EXTEND)
                    if tm == TopkTransformMethod.RAGGED:
                        pcg_is_paged = False
                        fmeta = getattr(dsa_be, "forward_metadata", None)
                        pcg_full_offs = getattr(
                            fmeta, "topk_indices_offset", None
                        )
                    elif tm is not None and tm != TopkTransformMethod.PAGED:
                        pcg_is_paged = False
            except Exception:
                pass

            k_raw_pcg = int(self._pcg_dsa_cols.get(self._dsa_lids[0], 2048))
            if (not pcg_is_paged) and isinstance(pcg_full_offs, torch.Tensor):
                row_offs_pcg = pcg_full_offs.index_select(
                    0, v_end_rows.to(torch.int64)
                ).to(torch.int32)
            else:
                row_offs_pcg = self._zero_row_offs[:nv]

            _normalize_dsa_extend_5layer_kernel[(nv, 5)](
                self._pcg_dsa_idx,
                v_end_rows,
                row_offs_pcg,
                v_req,
                v_seqlens,
                rtt,
                self._req_dsa_phys,
                self._req_dsa_cnt,
                self._pcg_dsa_idx.stride(0),
                self._pcg_dsa_idx.stride(1),
                rtt.stride(0),
                self._max_reqs,
                k_raw_pcg,
                K_SEL=self.cfg.k_sel,
                BLOCK_KSEL=self._block_ksel,
                W_LOC=self.cfg.w_loc,
                IS_PAGED=pcg_is_paged,
                num_warps=4,
            )
            self._clear_extend_eager_captures()
            return

        # Fallback for eager long-context EXTEND (> 4096 ragged chunked prefill)
        v_end_rows_i64 = v_end_rows.to(torch.int64)
        v_compact_rows: Optional[torch.Tensor] = None
        for s_idx, dlid in enumerate(self._dsa_lids):
            raw_idx = self._extend_dsa_idx.get(dlid)
            if raw_idx is None:
                _normalize_dsa_phys_slots_kernel[(nv,)](
                    self._verify_dsa_idx[0],
                    self._zero_row_offs[:nv].to(torch.int64),
                    self._zero_row_offs[:nv],
                    v_req,
                    v_seqlens,
                    rtt,
                    self._req_dsa_phys[s_idx],
                    self._req_dsa_cnt[s_idx],
                    self._verify_dsa_idx.stride(1),
                    rtt.stride(0),
                    0,
                    K_SEL=self.cfg.k_sel,
                    BLOCK_KSEL=self._block_ksel,
                    W_LOC=self.cfg.w_loc,
                    IS_PAGED=True,
                    num_warps=4,
                )
                continue
            k_raw = int(raw_idx.shape[1])
            is_paged = bool(self._extend_dsa_is_paged.get(dlid, True))
            is_compact_dsa = bool(
                self._extend_dsa_is_compact.get(dlid, False)
                and raw_idx.shape[0] == bs
            )
            full_offs = self._extend_dsa_row_offs.get(dlid)
            if is_compact_dsa:
                if v_compact_rows is None:
                    v_compact_rows = (
                        v_rows_t
                        if v_rows_t is not None
                        else async_h2d(
                            valid_rows, dtype=torch.int64, device=self.device
                        )
                    )
                win_rows = v_compact_rows
            else:
                win_rows = v_end_rows_i64

            if (not is_paged) and isinstance(full_offs, torch.Tensor):
                row_offs = full_offs.index_select(0, win_rows).to(torch.int32)
            else:
                row_offs = self._zero_row_offs[:nv]
            _normalize_dsa_phys_slots_kernel[(nv,)](
                raw_idx,
                win_rows,
                row_offs,
                v_req,
                v_seqlens,
                rtt,
                self._req_dsa_phys[s_idx],
                self._req_dsa_cnt[s_idx],
                raw_idx.stride(0),
                rtt.stride(0),
                k_raw,
                K_SEL=self.cfg.k_sel,
                BLOCK_KSEL=self._block_ksel,
                W_LOC=self.cfg.w_loc,
                IS_PAGED=is_paged,
                num_warps=4,
            )

        self._clear_extend_eager_captures()

    def _commit_verify_states(
        self,
        *,
        req_pool_indices: torch.Tensor,
        commit_lens: torch.Tensor,
        new_seq_lens: torch.Tensor,
        aux_hid: torch.Tensor,
        bs: int,
    ) -> None:
        k0, k1 = self._kda_bnd_lids
        _commit_glm53_verify_states_kernel[(bs, 6)](
            self._verify_final_hid,
            aux_hid,
            self._verify_kda_x[k0],
            self._verify_kda_x[k1],
            req_pool_indices,
            commit_lens,
            new_seq_lens,
            self._req_h_prev,
            self._req_aux_prev,
            self._req_bnd0,
            self._req_bnd1,
            self._req_bnd_val,
            B_VER=self.block_size,
            D=self.cfg.hidden_size,
            num_warps=8,
        )

        rtt = self.model_runner.req_to_token_pool.req_to_token
        k_raw = int(self._verify_dsa_cols.get(self._dsa_lids[0], 2048))
        _normalize_dsa_phys_slots_5layer_kernel[(bs, 5)](
            self._verify_dsa_idx,
            commit_lens,
            req_pool_indices,
            new_seq_lens,
            rtt,
            self._req_dsa_phys,
            self._req_dsa_cnt,
            self._verify_dsa_idx.stride(0),
            self._verify_dsa_idx.stride(1),
            rtt.stride(0),
            self._max_reqs,
            k_raw,
            B_VER=self.block_size,
            K_SEL=self.cfg.k_sel,
            BLOCK_KSEL=self._block_ksel,
            W_LOC=self.cfg.w_loc,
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
            self._g_is_greedy[:bs].copy_(t_src <= 1e-5)
        else:
            self._g_is_greedy[:bs].fill_(bool(sampling_info.is_all_greedy))
        if getattr(sampling_info, "top_ks", None) is not None:
            self._g_top_ks[:bs].copy_(
                sampling_info.top_ks.view(-1)[:bs].to(torch.int32)
            )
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
            self._clear_extend_eager_captures()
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
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_TARGET, next_token_ids)
            _sync_decision(self._decision_group, next_token_ids)
            batch_output.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)

            if batch.forward_mode.is_idle():
                batch_output.next_draft_input = DFlashDraftInputV2.create_idle_input(
                    device=self.device
                )
                return batch_output

            aux_ext = logits_output.hidden_states
            if aux_ext is None or aux_ext.shape[-1] != 5 * self.cfg.hidden_size:
                raise RuntimeError(
                    f"Glm53DSpine2Worker requires [N, {5 * self.cfg.hidden_size}] target aux hidden states in EXTEND, got {None if aux_ext is None else tuple(aux_ext.shape)}."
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

        # --- Phase C: Speculative Draft Proposal (`1` CUDA Graph Replay) ---
        cur_stream = torch.cuda.current_stream(self.device)
        batch.seq_lens.record_stream(cur_stream)
        if draft_input.bonus_tokens is not None:
            draft_input.bonus_tokens.record_stream(cur_stream)

        bs = len(batch.seq_lens)
        if bs > self._g_req_idx.shape[0]:
            self._alloc_step_staging_buffers(bs)
            self.draft_model.ensure_workspace(bs)
        if bs * self.block_size > self._verify_cap_rows:
            self._ensure_verify_capture_capacity(bs * self.block_size)

        prefix_lens = batch.seq_lens
        sampling_info = batch.sampling_info
        bs_g = None
        if self._capture_bs_list:
            for cand_b in self._capture_bs_list:
                if cand_b >= bs:
                    bs_g = cand_b
                    break

        all_greedy = _is_all_greedy(sampling_info)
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
        assert ws is not None
        draft_next = ws.out_toks[:bs]
        _sync_decision(self._decision_group, draft_next)

        # --- Phase D: Prepare & Run Pure SGLang Native Target Block Verification ---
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
        draft_tokens = block_ids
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
            if sampling_info is not None:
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
            if sampling_info is not None:
                apply_dflash_verify_logits_adjustments(
                    next_token_logits=logits_output.next_token_logits,
                    sampling_info=sampling_info,
                    draft_token_num=block_size,
                )
            if grammar_mask is not None:
                grammar_mask.apply(logits_output.next_token_logits)

        # --- Phase E: Lossless Greedy / Zero-Sync Lockstep Stochastic Block Acceptance ---
        if not all_greedy:
            K_cand = min(self._topk_cand, self.cfg.vocab_size)
            cand_ids = ws.cand_ids_out.view(-1)[
                : bs * self.cfg.num_proposals * K_cand
            ].view(bs, self.cfg.num_proposals, K_cand)
            q_rows = ws.cand_probs_out.view(-1)[
                : bs * self.cfg.num_proposals * K_cand
            ].view(bs, self.cfg.num_proposals, K_cand)
            reqs_list = getattr(batch, "reqs", None)
            v_sz = int(logits_output.next_token_logits.shape[-1])
            is_untruncated_temp = True
            non_greedy_tks: List[int] = []
            if reqs_list is not None and len(reqs_list) >= bs:
                for r in reqs_list[:bs]:
                    sp = getattr(r, "sampling_params", None)
                    temp_r = float(getattr(sp, "temperature", 1.0) or 0.0)
                    tk_r = int(getattr(sp, "top_k", -1) or -1)
                    if temp_r <= 1.0e-5 or tk_r == 1:
                        continue
                    tp_raw = getattr(sp, "top_p", None)
                    tp_r = 1.0 if tp_raw is None else float(tp_raw)
                    mp_r = float(getattr(sp, "min_p", 0.0) or 0.0)
                    non_greedy_tks.append(tk_r)
                    if (0 < tk_r < v_sz) or (tp_r < 0.999999) or (mp_r > 0.0):
                        is_untruncated_temp = False
            elif sampling_info is not None:
                is_untruncated_temp = not bool(
                    getattr(sampling_info, "need_top_k_sampling", False)
                    or getattr(sampling_info, "need_top_p_sampling", False)
                    or getattr(sampling_info, "need_min_p_sampling", False)
                )

            if is_untruncated_temp:
                self._rej_step_counter += 1
                accept_len, bonus = glm53_sparse_prob_rejection_sample(
                    candidates=draft_tokens,
                    target_logits=logits_output.next_token_logits,
                    cand_ids=cand_ids,
                    q_cand=q_rows,
                    temps=self._g_temps[:bs],
                    is_greedy=self._g_is_greedy[:bs],
                    rng=self._rng,
                    step_seed=20260401 + self._rej_step_counter * 1000003,
                    u_acc_buf=self._rej_u_acc_buf,
                )
            else:
                max_req_tk = (
                    max(non_greedy_tks)
                    if (non_greedy_tks and all(k > 0 for k in non_greedy_tks))
                    else -1
                )
                use_exact_graph = (
                    self._exact_sampler is not None
                    and not self._exact_sampler.disabled
                    and 1 <= bs <= self._max_bs
                    and max_req_tk <= 512
                )
                sample = (
                    self._exact_sampler
                    if use_exact_graph
                    else lossless_sparse_rejection_sample
                )
                accept_len, bonus = sample(
                    candidates=draft_tokens,
                    target_logits=logits_output.next_token_logits,
                    cand_ids=cand_ids,
                    q_cand=q_rows,
                    temps=self._g_temps[:bs],
                    top_ks=self._g_top_ks[:bs],
                    top_ps=self._g_top_ps[:bs],
                    min_ps=self._g_min_ps[:bs],
                    is_greedy=self._g_is_greedy[:bs],
                    max_req_top_k=max_req_tk,
                    stage1_vals_buf=ws.stage1_vals,
                    stage1_ids_buf=ws.stage1_ids,
                    rng=self._rng,
                )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, accept_len)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, bonus)
            if self._decision_group is not None and bs > 0:
                if self._sync_ab_buf is None or self._sync_ab_buf.shape[0] < bs:
                    self._sync_ab_buf = torch.empty(
                        (max(bs, 64), 2), device=self.device, dtype=torch.int64
                    )
                ab_slice = self._sync_ab_buf[:bs]
                ab_slice[:, 0].copy_(accept_len)
                ab_slice[:, 1].copy_(bonus)
                _sync_decision(self._decision_group, ab_slice)
                accept_len.copy_(ab_slice[:, 0])
                bonus.copy_(ab_slice[:, 1])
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
            target_predict = torch.argmax(logits_output.next_token_logits, dim=-1).view(
                bs, block_size
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, target_predict)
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

        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
            sampling_info,
            next_token_logits=logits_output.next_token_logits,
            draft_input=draft_input,
            draft_token_num=block_size,
            bs=bs,
        )
        if sampling_mask_capture is not None:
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

        # --- Phase F: Zero-Sync GPU Commit of Draft Context (`h_prev`, `aux_prev`, `kda_bnd`, `dsa_phys`) ---
        aux_hid = logits_output.hidden_states
        if aux_hid is None or aux_hid.shape[-1] != 5 * self.cfg.hidden_size:
            raise RuntimeError(
                f"Glm53DSpine2Worker verify requires [N, {5 * self.cfg.hidden_size}] target aux hidden states, got {None if aux_hid is None else tuple(aux_hid.shape)}."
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
        )
