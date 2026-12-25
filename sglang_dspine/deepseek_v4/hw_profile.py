"""Backward-compatible re-export of shared DSpine2 hardware capability profiles."""

from sglang_dspine.hw_profile import (
    GPU_CATEGORY_COMPUTE,
    GPU_CATEGORY_EDGE,
    GPU_CATEGORY_INFERENCE,
    VALID_GPU_CATEGORIES,
    DraftHardwareProfile,
    GPUProfile,
    available_cuda_memory_bytes,
    build_profile_from_specs,
    classify_gpu_category,
    clear_hw_profile_cache,
    get_draft_hw_profile,
    should_build_gue_cache,
)

__all__ = [
    "GPU_CATEGORY_COMPUTE",
    "GPU_CATEGORY_INFERENCE",
    "GPU_CATEGORY_EDGE",
    "VALID_GPU_CATEGORIES",
    "DraftHardwareProfile",
    "GPUProfile",
    "clear_hw_profile_cache",
    "classify_gpu_category",
    "build_profile_from_specs",
    "get_draft_hw_profile",
    "available_cuda_memory_bytes",
    "should_build_gue_cache",
]
