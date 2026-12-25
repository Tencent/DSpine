"""Hardware capability classification and tuning profiles for DSpine2 draft serving.

Classifies CUDA devices purely from physical hardware properties (compute capability,
SM count, total memory, and integrated-memory flags) into three general tiers:
  - `compute`: High-SM datacenter compute GPUs (high FLOPS-to-bandwidth ratio, >= 96 SMs).
  - `inference`: Server/workstation inference GPUs (bandwidth-balanced or < 96 SMs, >= 28 GiB).
  - `edge`: Integrated SoCs, embedded accelerators, or compact client GPUs (< 28 GiB).

An explicit tier can be selected via `SGLANG_DSPINE2_GPU_PROFILE=auto|compute|inference|edge`,
and individual knobs remain overridable via `SGLANG_DSPINE2_*` environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

import torch

_GIB = 1024 ** 3
_MIB = 1024 ** 2

GPU_CATEGORY_COMPUTE = "compute"
GPU_CATEGORY_INFERENCE = "inference"
GPU_CATEGORY_EDGE = "edge"
VALID_GPU_CATEGORIES = (
    GPU_CATEGORY_COMPUTE,
    GPU_CATEGORY_INFERENCE,
    GPU_CATEGORY_EDGE,
)


@dataclass(frozen=True)
class DraftHardwareProfile:
    category: str
    cc_major: int
    cc_minor: int
    num_sms: int
    total_vram_bytes: int
    use_skinny_fp8_gemm: bool
    skinny_fp8_max_m: int
    use_sm90_colmajor_fp8: bool
    use_aux_streams: bool
    gue_cache_mode: str  # "auto" | "on" | "off"
    gue_cache_min_free_bytes: int
    trim_staging_lm_head: bool
    cand_tile: int
    dot_target_splits: int
    triton_max_stages: int

    @property
    def supports_fp8(self) -> bool:
        return self.cc_major >= 9 or (self.cc_major == 8 and self.cc_minor >= 9)

    @property
    def supports_marlin_fp4(self) -> bool:
        return self.cc_major >= 8 and not (self.cc_major == 8 and self.cc_minor == 7)


GPUProfile = DraftHardwareProfile


_PROFILE_CACHE: Dict[Tuple[int, Tuple[str, ...]], DraftHardwareProfile] = {}


def clear_hw_profile_cache() -> None:
    _PROFILE_CACHE.clear()


def _env_signature() -> Tuple[str, ...]:
    keys = (
        "SGLANG_DSPINE2_GPU_PROFILE",
        "SGLANG_DSPINE2_FAST_MM",
        "SGLANG_DSPINE2_SKINNY_MAX_M",
        "SGLANG_DSPINE2_COLMAJOR",
        "SGLANG_DSPINE2_AUX_STREAMS",
        "SGLANG_DSPINE2_GUE_CACHE",
        "SGLANG_DSPINE2_GUE_MIN_FREE_GIB",
        "SGLANG_DSPINE2_TRIM_LM",
        "SGLANG_DSPINE2_CAND_TILE",
        "SGLANG_DSPINE2_DOT_SPLITS",
        "SGLANG_DSPINE2_MAX_STAGES",
    )
    return tuple(os.environ.get(k, "") for k in keys)


def _parse_tri_bool(env_name: str, default: bool) -> bool:
    raw = os.environ.get(env_name, "auto").strip().lower()
    if raw in ("", "auto"):
        return default
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    return default


def classify_gpu_category(
    *,
    cc_major: int,
    cc_minor: int,
    num_sms: int,
    total_vram_bytes: int,
    is_integrated: bool = False,
    override: str = "auto",
) -> str:
    mode = (override or "auto").strip().lower()
    if mode not in ("", "auto"):
        if mode not in VALID_GPU_CATEGORIES:
            raise ValueError(
                f"Invalid SGLANG_DSPINE2_GPU_PROFILE={override!r}; "
                f"expected 'auto' or one of {VALID_GPU_CATEGORIES}."
            )
        return mode

    if (
        is_integrated
        or (cc_major, cc_minor) in ((7, 2), (8, 7), (10, 1))
        or total_vram_bytes < 28 * _GIB
    ):
        return GPU_CATEGORY_EDGE

    if (
        cc_major >= 8
        and cc_minor in (0, 3)
        and num_sms >= 96
        and total_vram_bytes >= 40 * _GIB
    ):
        return GPU_CATEGORY_COMPUTE

    return GPU_CATEGORY_INFERENCE


def build_profile_from_specs(
    *,
    cc_major: int,
    cc_minor: int,
    num_sms: int,
    total_vram_bytes: int,
    is_integrated: bool = False,
) -> DraftHardwareProfile:
    category = classify_gpu_category(
        cc_major=cc_major,
        cc_minor=cc_minor,
        num_sms=num_sms,
        total_vram_bytes=total_vram_bytes,
        is_integrated=is_integrated,
        override=os.environ.get("SGLANG_DSPINE2_GPU_PROFILE", "auto"),
    )
    has_sm90a_wgmma = (cc_major, cc_minor) == (9, 0)
    has_sm90_tma = cc_major == 9

    if category == GPU_CATEGORY_COMPUTE:
        # High-SM compute flagships (100+ SMs, high Tensor-Core FLOPS/BW ratio):
        # small/medium-M GEMMs are memory-bandwidth-bound and prefer vendor split-K/TMA.
        default_fast_mm = False
        default_max_m = 64
        default_colmajor = has_sm90_tma
        default_aux_streams = True
        default_gue_mode = "auto"
        default_cand_tile = 16
        default_dot_splits = 20
        default_max_stages = 4
    elif category == GPU_CATEGORY_INFERENCE:
        # Bandwidth-balanced or moderate-SM (< 96 SMs) server inference GPUs:
        # small/medium-M GEMMs hit the compute ridge point early and avoid cuBLASLt small-M overhead.
        default_fast_mm = has_sm90a_wgmma
        default_max_m = 160
        default_colmajor = has_sm90_tma
        default_aux_streams = True
        default_gue_mode = "auto"
        default_cand_tile = 16
        default_dot_splits = 20
        default_max_stages = 4
    else:
        # Edge / compact VRAM GPUs: prioritize strict memory and SRAM conservation.
        default_fast_mm = False
        default_max_m = 0
        default_colmajor = False
        default_aux_streams = False
        default_gue_mode = "off"
        default_cand_tile = 8
        default_dot_splits = 4
        default_max_stages = 2

    use_skinny = has_sm90a_wgmma and _parse_tri_bool(
        "SGLANG_DSPINE2_FAST_MM", default_fast_mm
    )
    raw_max_m = os.environ.get("SGLANG_DSPINE2_SKINNY_MAX_M", "").strip()
    skinny_max_m = int(raw_max_m) if raw_max_m else default_max_m

    use_colmajor = has_sm90_tma and _parse_tri_bool(
        "SGLANG_DSPINE2_COLMAJOR", default_colmajor
    )
    use_aux_streams = _parse_tri_bool(
        "SGLANG_DSPINE2_AUX_STREAMS", default_aux_streams
    )

    raw_gue = os.environ.get("SGLANG_DSPINE2_GUE_CACHE", "auto").strip().lower()
    if raw_gue in ("", "auto"):
        gue_mode = default_gue_mode
    elif raw_gue in ("1", "true", "on", "yes"):
        gue_mode = "on"
    elif raw_gue in ("0", "false", "off", "no"):
        gue_mode = "off"
    else:
        gue_mode = default_gue_mode

    raw_min_free = os.environ.get("SGLANG_DSPINE2_GUE_MIN_FREE_GIB", "").strip()
    min_free_bytes = (
        int(float(raw_min_free) * _GIB) if raw_min_free else int(1.5 * _GIB)
    )

    trim_lm = _parse_tri_bool("SGLANG_DSPINE2_TRIM_LM", True)

    raw_tile = os.environ.get("SGLANG_DSPINE2_CAND_TILE", "").strip()
    cand_tile = int(raw_tile) if raw_tile else default_cand_tile
    if cand_tile not in (4, 8, 16):
        cand_tile = default_cand_tile

    raw_splits = os.environ.get("SGLANG_DSPINE2_DOT_SPLITS", "").strip()
    dot_splits = int(raw_splits) if raw_splits else default_dot_splits

    raw_stages = os.environ.get("SGLANG_DSPINE2_MAX_STAGES", "").strip()
    max_stages = max(1, int(raw_stages)) if raw_stages else default_max_stages

    return DraftHardwareProfile(
        category=category,
        cc_major=cc_major,
        cc_minor=cc_minor,
        num_sms=num_sms,
        total_vram_bytes=total_vram_bytes,
        use_skinny_fp8_gemm=use_skinny,
        skinny_fp8_max_m=skinny_max_m,
        use_sm90_colmajor_fp8=use_colmajor,
        use_aux_streams=use_aux_streams,
        gue_cache_mode=gue_mode,
        gue_cache_min_free_bytes=min_free_bytes,
        trim_staging_lm_head=trim_lm,
        cand_tile=cand_tile,
        dot_target_splits=dot_splits,
        triton_max_stages=max_stages,
    )


def get_draft_hw_profile(device=None) -> DraftHardwareProfile:
    if not torch.cuda.is_available() or torch.version.cuda is None:
        return build_profile_from_specs(
            cc_major=0,
            cc_minor=0,
            num_sms=0,
            total_vram_bytes=0,
            is_integrated=True,
        )
    if device is None:
        dev_idx = torch.cuda.current_device()
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            return build_profile_from_specs(
                cc_major=0,
                cc_minor=0,
                num_sms=0,
                total_vram_bytes=0,
                is_integrated=True,
            )
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()

    key = (int(dev_idx), _env_signature())
    cached = _PROFILE_CACHE.get(key)
    if cached is not None:
        return cached

    props = torch.cuda.get_device_properties(dev_idx)
    prof = build_profile_from_specs(
        cc_major=int(props.major),
        cc_minor=int(props.minor),
        num_sms=int(props.multi_processor_count),
        total_vram_bytes=int(props.total_memory),
        is_integrated=bool(getattr(props, "is_integrated", 0)),
    )
    _PROFILE_CACHE[key] = prof
    return prof


def available_cuda_memory_bytes(device) -> int:
    """Return driver-free VRAM plus reusable bytes inside PyTorch's caching allocator."""
    if not torch.cuda.is_available():
        return 0
    dev = torch.device(device)
    if dev.type != "cuda":
        return 0
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    free_driver, _total = torch.cuda.mem_get_info(dev_idx)
    reusable_pool = max(
        0,
        int(torch.cuda.memory_reserved(dev_idx))
        - int(torch.cuda.memory_allocated(dev_idx)),
    )
    return int(free_driver) + reusable_pool


def should_build_gue_cache(
    device,
    cache_bytes: int,
    profile: DraftHardwareProfile,
) -> Tuple[bool, int]:
    """Decide whether precomputing Tail `GU_e` fits safely in remaining VRAM."""
    if profile.gue_cache_mode == "off" or cache_bytes <= 0:
        return False, 0
    avail = available_cuda_memory_bytes(device)
    if profile.gue_cache_mode == "on":
        return avail >= cache_bytes + 512 * _MIB, avail
    return avail >= cache_bytes + profile.gue_cache_min_free_bytes, avail
