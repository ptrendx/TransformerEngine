# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Benchmark LayerNorm and RMSNorm backward across TE backends.

Backward variants share the same inputs and precomputed FP32 statistics.
NVTX labels name the requested backend preference. Verify the actual kernels and launch
dimensions in the Nsight Systems nvtx_kern_sum report before attributing a timing to a backend.
Each NVTX range contains one warmed-up call. Inputs rotate across buffers targeting four
times L2 capacity, capped by --iters. Divide logical bytes by the median projected GPU
duration in nanoseconds for effective bandwidth in GB/s.

Example:
  nsys profile --trace=cuda,nvtx -o norm_bwd python benchmarks/normalization/benchmark_norm_bwd.py \\
      --norms layernorm --ops bwd --hidden 4096 --tokens 8192 --variants cutedsl cudnn
  nsys stats --report nvtx_kern_sum,nvtx_gpu_proj_sum norm_bwd.nsys-rep
"""

# pylint: disable=wrong-import-position

import argparse
import contextlib
import ctypes
import os
import sys
import tempfile

# Reports why the CuTeDSL backend declines a call, so that a fallback is not timed as CuTeDSL.
os.environ.setdefault("NVTE_REPORT_IF_CUTEDSL_BACKEND_NOT_CHOSEN", "WARN")

import torch

import transformer_engine.pytorch  # pylint: disable=unused-import
import transformer_engine_torch as tex
from transformer_engine.common import _get_shared_object_file

CORE_LIB = ctypes.CDLL(str(_get_shared_object_file("core")))
CORE_LIB.nvte_reset_cudnn_norm_selection.argtypes = []
EPS = 1e-5
VARIANTS = ("default", "cutedsl", "te", "cudnn")
OPS = ("bwd", "bwd_add")
# Shape sets of --shapes: lists of (hidden sizes, token counts), each a cross product. "grid" is
# a set of power-of-two-like hidden sizes with large token counts; "off-grid" has other common
# hidden sizes and smaller token counts per GPU.
SHAPES = {
    "grid": [([1024, 2048, 2560, 4096, 5120, 7168, 8192, 16384], [8192, 32768])],
    "off-grid": [([1536, 3072, 4096, 6144, 8192, 12288], [2048, 4096, 16384])],
}
SHAPES["all"] = SHAPES["grid"] + SHAPES["off-grid"]
SHAPES["unaligned"] = [([1000, 2050, 4100, 5000, 8193], [4096, 16384])]
DTYPES = {
    "bf16": (torch.bfloat16, torch.bfloat16),
    "fp16": (torch.float16, torch.float16),
    "fp32": (torch.float32, torch.float32),
    "fp32-bf16": (torch.float32, torch.bfloat16),
    "fp32-fp16": (torch.float32, torch.float16),
}


@contextlib.contextmanager
def backend(variant):
    """Set the requested backend preference for one configuration."""
    key = "NVTE_NORM_BWD_USE_CUDNN"
    saved = os.environ.pop(key, None)
    try:
        if variant != "default":
            os.environ[key] = "1" if variant == "cudnn" else "0"
        CORE_LIB.nvte_reset_cudnn_norm_selection()
        CORE_LIB.nvte_set_cutedsl_backend(
            int(variant == "default" or variant.startswith("cutedsl"))
        )
        yield
    finally:
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved
        CORE_LIB.nvte_reset_cudnn_norm_selection()
        CORE_LIB.nvte_set_cutedsl_backend(int(os.getenv("NVTE_ENABLE_CUTEDSL_BACKEND", "1") != "0"))


@contextlib.contextmanager
def captured_stderr():
    """Capture the process's stderr (including C++ output) into the yielded list."""
    lines = []
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile(mode="w+") as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            yield lines
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            tmp.seek(0)
            lines.extend(tmp.read().splitlines())


def min_bytes(norm, op, tokens, hidden, isize=2, wsize=2):
    """Minimal DRAM traffic of the operation in bytes (FP32 statistics)."""
    n = tokens * hidden
    params = 2 if norm == "layernorm" else 1
    total = (2 * isize + wsize) * n  # dz, x read, dx written
    if op == "bwd_add":
        total += wsize * n
    total += wsize * hidden * (1 + params)  # gamma read; dgamma (dbeta) written
    total += 4 * tokens * params  # rsigma (mu)
    return total


def randn(shape, dtype, gen, offset=0):
    """Normal values of the given type, `offset` elements past the start of their allocation."""
    numel = 1
    for d in shape:
        numel *= d
    storage = torch.empty(numel + offset, device="cuda", dtype=dtype)
    t = storage[offset:].view(shape)
    t.copy_(torch.randn(shape, device="cuda", generator=gen))
    return t


def make_inputs(norm, tokens, hidden, num_buffers, gen, itype, wtype, offset):
    """num_buffers sets of (dz, x, mu, rsigma, add) with FP32 statistics."""
    gamma = (1 + 0.1 * torch.randn(hidden, device="cuda", generator=gen)).to(wtype)
    sets = []
    for _ in range(num_buffers):
        x = randn((tokens, hidden), itype, gen, offset)
        dz = randn((tokens, hidden), wtype, gen, offset)
        xf = x.float()
        mu = xf.mean(dim=1) if norm == "layernorm" else None
        if mu is not None:
            xf = xf - mu[:, None]
        rsigma = torch.rsqrt((xf * xf).mean(dim=1) + EPS)
        sets.append((dz, x, mu, rsigma))
    return gamma, sets


def make_call(norm, op, gamma, sm_margin=0):
    """A function running one backward on an input set."""
    if norm == "layernorm":
        return lambda s: tex.layernorm_bwd(s[0], s[1], s[2], s[3], gamma, sm_margin, False)
    if op == "bwd_add":
        return lambda s: tex.rmsnorm_bwd_add(s[0], s[1], s[4], s[3], gamma, sm_margin, False)
    return lambda s: tex.rmsnorm_bwd(s[0], s[1], s[3], gamma, sm_margin, False)


def check_variant(norm, variant, call, inputs, gamma):
    """Run the first calls (compiling CuTeDSL kernels); returns why the variant cannot be timed,
    or None."""
    tag = {"layernorm": "LayerNorm backward", "rmsnorm": "RMSNorm backward"}[norm]
    try:
        with captured_stderr() as err:
            grads = call(inputs)
            torch.cuda.synchronize()
    except Exception as e:  # pylint: disable=broad-except
        return f"not run ({str(e).splitlines()[0][:100]})"
    if variant == "cutedsl":
        declined = [line for line in err if "not chosen because" in line and tag in line]
        if declined:
            return "CuTeDSL declined: " + declined[0].split("because", 1)[1].strip()
    # Check a few complete rows against the normalization derivative before profiling.
    dz, x, mu, rsigma, *add = inputs
    y = x[:8].float()
    if mu is not None:
        y = y - mu[:8, None]
    y = y * rsigma[:8, None]
    dy = dz[:8].float() * gamma.float()
    dx = dy - (dy * y).mean(1, keepdim=True) * y
    if mu is not None:
        dx -= dy.mean(1, keepdim=True)
    dx *= rsigma[:8, None]
    if add:
        dx += add[0][:8]
    torch.testing.assert_close(grads[0][:8], dx.to(x.dtype), rtol=0.008, atol=0.002)
    return None


def profile_case(norm, op, variant, tokens, hidden, dtype_name, args):
    """Emit one NVTX range per call. Return the reason if the variant is skipped."""
    if op == "bwd_add" and norm != "rmsnorm":
        return "n/a"
    itype, wtype = DTYPES[dtype_name]
    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    isize, wsize = itype.itemsize, wtype.itemsize
    per_call = (isize + wsize * (2 if op == "bwd_add" else 1)) * tokens * hidden
    num_buffers = max(1, min(args.iters, -(-4 * l2_bytes // per_call)))
    gen = torch.Generator(device="cuda").manual_seed(0)
    gamma, sets = make_inputs(norm, tokens, hidden, num_buffers, gen, itype, wtype, args.misalign)
    if op == "bwd_add":
        sets = [s + (randn((tokens, hidden), wtype, gen, args.misalign),) for s in sets]
    with backend(variant):
        call = make_call(norm, op, gamma, args.sm_margin)
        problem = check_variant(norm, variant, call, sets[0], gamma)
        if problem is not None:
            return problem
        tag = f"{norm}_{op}_requested={variant}_{tokens}x{hidden}_{dtype_name}_offset{args.misalign}_margin{args.sm_margin}"
        for i in range(args.iters):
            with torch.cuda.nvtx.range(tag):
                call(sets[(i + 1) % num_buffers])
            torch.cuda.synchronize()
    return None


def main():
    """Profile the selected configurations."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--norms", nargs="+", default=["layernorm", "rmsnorm"])
    parser.add_argument("--ops", nargs="+", default=["bwd"], choices=OPS)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument(
        "--shapes",
        default="grid",
        choices=list(SHAPES),
        help="hidden sizes and token counts (a cross product each), unless given below",
    )
    parser.add_argument("--hidden", nargs="+", type=int, default=None)
    parser.add_argument(
        "--dtypes",
        nargs="+",
        default=["bf16"],
        choices=list(DTYPES),
        help="(input, weight) types: bf16, fp16, fp32, fp32-bf16, fp32-fp16",
    )
    parser.add_argument(
        "--misalign", type=int, default=0, help="elements by which x, dz and add are offset"
    )
    parser.add_argument("--sm-margin", type=int, default=0, help="SMs reserved (sm_margin)")
    parser.add_argument("--tokens", nargs="+", type=int, default=None)
    parser.add_argument("--profile", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--iters", type=int, default=20, help="profiled calls per configuration")
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("--iters must be positive")
    grids = SHAPES[args.shapes]
    hidden_tokens = [
        (h, t)
        for hidden, tokens in grids
        for h in (args.hidden or hidden)
        for t in (args.tokens or tokens)
    ]
    hidden_tokens = sorted(set(hidden_tokens), key=hidden_tokens.index)

    props = torch.cuda.get_device_properties(0)
    if not 0 <= args.sm_margin < props.multi_processor_count:
        parser.error("--sm-margin must be nonnegative and leave at least one SM")
    print(
        f"# {props.name}, {props.multi_processor_count} SMs, L2 {props.L2_cache_size >> 20} MiB,"
        f" torch {torch.__version__}, CUDA {torch.version.cuda}, cuDNN"
        f" {torch.backends.cudnn.version()}"
    )
    for norm in args.norms:
        for op in args.ops:
            if op == "bwd_add" and norm != "rmsnorm":
                continue
            for dtype_name in args.dtypes:
                itype, wtype = DTYPES[dtype_name]
                for hidden, tokens in hidden_tokens:
                    nbytes = min_bytes(norm, op, tokens, hidden, itype.itemsize, wtype.itemsize)
                    print(
                        f"{norm} {op} {dtype_name} {tokens}x{hidden}: {nbytes} logical bytes",
                        flush=True,
                    )
                    for variant in args.variants:
                        reason = profile_case(norm, op, variant, tokens, hidden, dtype_name, args)
                        if reason:
                            print(f"  requested={variant}: {reason}", flush=True)
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
