"""Fused bounded Top-K, log normalizer and shortlist certificate for Qwen4."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


def checked(ret):
    if int(ret[0]):
        raise RuntimeError(str(ret[0]))
    return ret[1] if len(ret) > 1 else None


@lru_cache(None)
def compile_row(index):
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc as rtc

    major, minor = torch.cuda.get_device_capability(index)
    src = Path(__file__).with_name("verify_row.cu").read_bytes()
    prog = checked(rtc.nvrtcCreateProgram(src, b"verify_row.cu", 0, [], []))
    arch = f"--gpu-architecture=sm_{major}{minor}".encode()
    opts = [arch, b"--std=c++17"]
    try:
        code = rtc.nvrtcCompileProgram(prog, len(opts), opts)[0]
        if int(code):
            n = checked(rtc.nvrtcGetProgramLogSize(prog))
            log = b" " * n
            checked(rtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.decode())
        n = checked(rtc.nvrtcGetCUBINSize(prog))
        cubin = b" " * n
        checked(rtc.nvrtcGetCUBIN(prog, cubin))
    finally:
        checked(rtc.nvrtcDestroyProgram(prog))
    module = checked(cu.cuModuleLoadData(cubin))
    fn = checked(cu.cuModuleGetFunction(module, b"verify_row"))
    return cu, module, fn


def _supported(x, temps, top_ks, top_ps, min_ps, is_greedy):
    # The C ABI uses raw pointers. These checks must survive Python -O.
    if not (
        torch.version.cuda
        and x.is_cuda
        and x.ndim == 2
        and x.size(1) == 248320
        and 0 < x.size(0) <= 32768
        and x.size(0) % 8 == 0
        and x.is_contiguous()
        and x.dtype == torch.float32
        and x.data_ptr() % 16 == 0
    ):
        return False
    bs = x.size(0) // 8
    dev = x.device
    return all(
        t.device == dev and t.is_contiguous() and t.numel() == bs and t.dtype == dt
        for t, dt in [
            (temps, torch.float32),
            (top_ks, torch.int32),
            (top_ps, torch.float32),
            (min_ps, torch.float32),
            (is_greedy, torch.bool),
        ]
    )


def fused_rows(x, temps, top_ks, top_ps, min_ps, is_greedy, joint=False):
    if not _supported(x, temps, top_ks, top_ps, min_ps, is_greedy):
        raise ValueError("Unsupported fused verify tensor layout, dtype or device")
    n = x.size(0)
    bs = n // 8
    dev = x.device
    with torch.cuda.device(dev):
        cu, module, fn = compile_row(dev.index)
        tls = torch.empty((n, 243), dtype=torch.float32, device=dev)
        peaks = torch.empty((n, 243 * 8), dtype=torch.float32, device=dev)
        counter = torch.zeros(n + 1, dtype=torch.int32, device=dev)
        ids = torch.empty((bs, 8, 64), dtype=torch.long, device=dev)
        raw = torch.empty((bs, 8, 64), dtype=torch.float32, device=dev)
        count = torch.empty((bs, 8), dtype=torch.int32, device=dev)
        lse = torch.empty((bs, 8, 1), dtype=torch.float32, device=dev)
        cert = torch.empty(n + 1, dtype=torch.int32, device=dev)
        bound = torch.empty((bs, 8), dtype=torch.float32, device=dev)
        weights = torch.empty_like(raw) if joint else raw
        args = (
            x,
            temps,
            top_ks,
            top_ps,
            min_ps,
            is_greedy,
            tls,
            peaks,
            counter,
            ids,
            raw,
            count,
            lse,
            cert,
            bound,
            weights,
        )
        params = (
            tuple(t.data_ptr() for t in args) + (int(joint),),
            (ctypes.c_void_p,) * len(args) + (ctypes.c_int,),
        )
        checked(
            cu.cuLaunchKernel(
                fn,
                31,
                n,
                1,
                256,
                1,
                1,
                0,
                torch.cuda.current_stream(dev).cuda_stream,
                params,
                0,
            )
        )
    return (
        ids,
        raw,
        count,
        lse,
        cert[:n].view(bs, 8),
        bound,
        tls,
        weights,
        cert[n:].view(torch.bool)[0],
    )


_disabled = set()


def dispatch(x, temps, top_ks, top_ps, min_ps, is_greedy, joint=False):
    import logging

    dev = x.device
    if dev.index in _disabled or not _supported(
        x, temps, top_ks, top_ps, min_ps, is_greedy
    ):
        return None
    if dev.index not in _ready:
        try:
            with torch.cuda.device(dev):
                if torch.cuda.is_current_stream_capturing():
                    return None
                compile_row(dev.index)
                _check_device(dev)
            _ready.add(dev.index)
            logging.getLogger(__name__).info(
                "DSpine2 single-kernel verification enabled on %s", dev
            )
        except (
            ImportError,
            RuntimeError,
            OSError,
            AttributeError,
            TypeError,
            ValueError,
        ) as exc:
            if any(
                marker in str(exc).lower()
                for marker in (
                    "illegal memory access",
                    "device-side assert",
                    "misaligned address",
                    "cuda_error_illegal_address",
                    "cuda_error_assert",
                )
            ):
                raise
            logging.getLogger(__name__).warning(
                "DSpine2 verification using reference path: %s", exc
            )
            _disabled.add(dev.index)
            return None
    return fused_rows(x, temps, top_ks, top_ps, min_ps, is_greedy, joint)


_ready = set()


def _check_device(dev):
    """Fail closed on device/runtime combinations with a different reduction tree.

    No consumption of the service RNG. Runs once before the first capture.
    """
    from .joint_filter import filter_shortlist
    from .tail_and_commit import _vocab_tile_topk_and_lse_kernel

    n, v = 16, 248320
    t = torch.tensor([0.6, 0.97], device=dev, dtype=torch.float32)
    k = torch.tensor([20, 7], device=dev, dtype=torch.int32)
    p = torch.full_like(t, 0.95)
    m = torch.zeros_like(t)
    gr = torch.zeros_like(t, dtype=torch.bool)
    gen = torch.Generator(device=dev).manual_seed(8471)
    x = torch.randn(n, v, device=dev, generator=gen, dtype=torch.float32)
    x[:, :64] += 6.0
    ids, raw, count, lse, cert, bd, tls, weights, ok = fused_rows(
        x, t, k, p, m, gr, True
    )
    reference = torch.empty_like(tls)
    buf = torch.empty_like(tls)
    _vocab_tile_topk_and_lse_kernel[(n, 243)](
        x,
        t,
        buf,
        buf.int(),
        reference,
        buf,
        v,
        x.stride(0),
        B_VER=8,
        N_TILES=243,
        BLOCK_V=1024,
        TOP_T=0,
        num_warps=4,
    )
    big = reference.amax(-1, True)
    z = big + torch.exp(reference - big).sum(-1, True).log()
    high = torch.topk(x, 65, dim=-1).values
    gathered = x.gather(1, ids.view(n, 64))
    strict = torch.arange(64, device=dev)[None, None, :] < count[..., None]
    valid = strict.view(n, 64)
    exact = torch.exp(high[:, :64] / t.repeat_interleave(8)[:, None] - z)
    target, safe = filter_shortlist(
        raw,
        strict,
        k,
        p,
        m,
        gr,
        lse,
        logits=gathered.view(2, 8, 64),
        temps=t,
        boundary=bd,
    )
    if not (
        torch.equal(reference, tls)
        and torch.equal(z, lse.view(n, 1))
        and bool((count >= 20).logical_or(count >= k[:, None]).all())
        and bool(((gathered == high[:, :64]) | ~valid).all())
        and bool(((raw.view(n, 64) == exact) | ~valid).all())
        and torch.equal(target, weights)
        and torch.equal(safe, cert.bool())
        and torch.equal(ok, cert.bool().all())
    ):
        raise RuntimeError("Fused sampler numerical check failed")
