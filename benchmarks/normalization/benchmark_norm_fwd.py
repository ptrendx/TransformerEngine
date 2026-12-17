# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Benchmark LayerNorm and RMSNorm forward with BF16, FP8, MXFP8 and NVFP4 output across TE backends.

The unfused variants normalize into BF16 before separate quantization.
NVTX labels name the requested backend preference. Verify the actual kernels and launch
dimensions in the Nsight Systems nvtx_kern_sum report before attributing a timing to a backend.
Each NVTX range contains one warmed-up call. Inputs rotate across buffers targeting four
times L2 capacity, capped by --iters. Divide logical bytes by the median projected GPU
duration in nanoseconds for effective bandwidth in GB/s.

Example:
  nsys profile --trace=cuda,nvtx -o norm_fwd python benchmarks/normalization/benchmark_norm_fwd.py \\
      --norms rmsnorm --formats bf16 --hidden 4096 --tokens 8192 --variants cutedsl cudnn
  nsys stats --report nvtx_kern_sum,nvtx_gpu_proj_sum norm_fwd.nsys-rep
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
from transformer_engine.pytorch import (
    Float8CurrentScalingQuantizer,
    Float8Quantizer,
    MXFP8Quantizer,
    NVFP4Quantizer,
)

CORE_LIB = ctypes.CDLL(str(_get_shared_object_file("core")))
CORE_LIB.nvte_reset_cudnn_norm_selection.argtypes = []
EPS = 1e-5
ZERO_CENTERED_GAMMA = False  # set by --zero-centered-gamma
VARIANTS = ("default", "cutedsl", "te", "cudnn", "te_unfused", "cutedsl_unfused")
INPUT_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
FORMATS = (
    "bf16",
    "mxfp8",
    "mxfp8_rowwise",
    "nvfp4",
    "nvfp4_colwise",
    "nvfp4_rht",
    "fp8_delayed",
    "fp8_current",
)


@contextlib.contextmanager
def backend(variant):
    """Set the requested backend preference for one configuration."""
    key = "NVTE_NORM_FWD_USE_CUDNN"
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


def make_quantizer(fmt, swizzled):
    """The quantizer of an output format (None for BF16)."""
    if fmt == "bf16":
        return None
    if fmt.startswith("mxfp8"):
        q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=fmt == "mxfp8")
        q.optimize_for_gemm = swizzled
        return q
    if fmt == "nvfp4_rht":
        return NVFP4Quantizer(rowwise=True, columnwise=True, with_rht=True, with_post_rht_amax=True)
    if fmt.startswith("nvfp4"):
        # Without RHT, NVFP4 scales are compact.
        return NVFP4Quantizer(rowwise=True, columnwise=fmt == "nvfp4_colwise")
    if fmt == "fp8_delayed":
        scale = torch.ones(1, device="cuda")
        amax = torch.zeros(1, device="cuda")
        return Float8Quantizer(scale, amax, tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    if fmt == "fp8_current":
        return Float8CurrentScalingQuantizer(tex.DType.kFloat8E4M3, "cuda", columnwise=False)
    raise ValueError(fmt)


def min_bytes(norm, fmt, tokens, hidden, input_bytes=2):
    """Minimal DRAM traffic of the operation in bytes, including BF16 gamma and beta."""
    n = tokens * hidden
    params = 2 if norm == "layernorm" else 1
    # x, gamma (beta), rsigma (mu).
    total = input_bytes * n + 2 * hidden * params + 4 * tokens * params
    if fmt == "bf16":
        total += 2 * n
    elif fmt.startswith("mxfp8"):
        directions = 2 if fmt == "mxfp8" else 1
        total += directions * (n + n // 32)
    elif fmt.startswith("nvfp4"):
        directions = 1 if fmt == "nvfp4" else 2
        total += directions * (n // 2 + n // 16 + 4)
    elif fmt.startswith("fp8"):
        total += n + 4
    return total


class _NVTEShape(ctypes.Structure):
    _fields_ = [("data", ctypes.c_size_t * 15), ("ndim", ctypes.c_size_t)]


class _NVTEBasicTensor(ctypes.Structure):
    _fields_ = [("data_ptr", ctypes.c_void_p), ("dtype", ctypes.c_int), ("shape", _NVTEShape)]


CORE_LIB.nvte_create_tensor.restype = ctypes.c_void_p
CORE_LIB.nvte_create_tensor.argtypes = [ctypes.c_int]
CORE_LIB.nvte_destroy_tensor.argtypes = [ctypes.c_void_p]
CORE_LIB.nvte_set_tensor_param.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
]
CORE_LIB.nvte_tensor_size.restype = ctypes.c_size_t
CORE_LIB.nvte_tensor_size.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
CORE_LIB.nvte_quantize.argtypes = [ctypes.c_void_p] * 4
_P = ctypes.c_void_p
CORE_LIB.nvte_rmsnorm_fwd.argtypes = [
    _P,
    _P,
    ctypes.c_float,
    _P,
    _P,
    _P,
    ctypes.c_int,
    ctypes.c_bool,
    _P,
]
CORE_LIB.nvte_layernorm_fwd.argtypes = [
    _P,
    _P,
    _P,
    ctypes.c_float,
    _P,
    _P,
    _P,
    _P,
    ctypes.c_int,
    ctypes.c_bool,
    _P,
]
NVTE_BF16, NVTE_FP32, NVTE_FP4, NVTE_E4M3, NVTE_BYTE = 6, 4, 10, 7, 0
NVTE_DTYPE = {torch.bfloat16: NVTE_BF16, torch.float32: NVTE_FP32}
NVTE_NVFP4_1D_SCALING = 4


def capi_tensor(scaling_mode, params):
    """An NVTETensor with the given (param, tensor, NVTE dtype, shape) parameters."""
    tensor = CORE_LIB.nvte_create_tensor(scaling_mode)
    for param, t, nvte_dtype, shape in params:
        dims = _NVTEShape()
        dims.ndim = len(shape)
        for i, d in enumerate(shape):
            dims.data[i] = d
        data = _NVTEBasicTensor(ctypes.c_void_p(t.data_ptr()), nvte_dtype, dims)
        CORE_LIB.nvte_set_tensor_param(tensor, param, ctypes.byref(data), ctypes.sizeof(data))
    return tensor


def make_capi_unfused_call(norm, quantizer, gamma, beta, sm_margin):
    """The NVFP4 output through the C API in two steps: the normalization into a BF16 tensor with
    its amax (the CuTeDSL kernel, if the backend is enabled), then nvte_quantize.

    The C functions are called through ctypes, which cannot catch the C++ exception of an error:
    an error terminates the process. The errors that a valid call can raise are raised here first.
    """
    major, minor = torch.cuda.get_device_capability()
    if major < 10:
        raise RuntimeError(
            f"NVFP4 output is not supported on compute capability {major}.{minor}; it requires"
            " compute capability 10.0 or newer."
        )
    num_sm = torch.cuda.get_device_properties(0).multi_processor_count - sm_margin
    state = {}

    def tensors(inp):
        rows, cols = inp.shape
        if "hp" not in state or state["hp"].shape != inp.shape:
            state["hp"] = torch.empty_like(inp)
            state["out"] = quantizer.make_empty(inp.shape, dtype=inp.dtype, device="cuda")
            state["rsigma"] = torch.empty(rows, dtype=torch.float32, device="cuda")
            state["mu"] = torch.empty(rows, dtype=torch.float32, device="cuda")
            state["workspace"] = None
        out = state["out"]
        amax = out._amax_rowwise
        hp = capi_tensor(0, [(0, state["hp"], NVTE_BF16, [rows, cols]), (3, amax, NVTE_FP32, [1])])
        params = [
            (0, out._rowwise_data, NVTE_FP4, [rows, cols]),
            (4, out._rowwise_scale_inv, NVTE_E4M3, list(out._rowwise_scale_inv.shape)),
            (3, amax, NVTE_FP32, [1]),
        ]
        if out._columnwise_data is not None:
            params += [
                (1, out._columnwise_data, NVTE_FP4, [cols, rows]),
                (5, out._columnwise_scale_inv, NVTE_E4M3, list(out._columnwise_scale_inv.shape)),
                (6, amax, NVTE_FP32, [1]),
            ]
        q = capi_tensor(NVTE_NVFP4_1D_SCALING, params)
        return hp, q

    def run_norm(inp, hp, workspace):
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

        def plain(t):
            return capi_tensor(0, [(0, t, NVTE_DTYPE[t.dtype], list(t.shape))])

        x, g, rs = plain(inp), plain(gamma), plain(state["rsigma"])
        made = [x, g, rs]
        if norm == "layernorm":
            b, mu = plain(beta), plain(state["mu"])
            made += [b, mu]
            CORE_LIB.nvte_layernorm_fwd(
                x, g, b, EPS, hp, mu, rs, workspace, num_sm, ZERO_CENTERED_GAMMA, stream
            )
        else:
            CORE_LIB.nvte_rmsnorm_fwd(
                x, g, EPS, hp, rs, workspace, num_sm, ZERO_CENTERED_GAMMA, stream
            )
        for t in made:
            CORE_LIB.nvte_destroy_tensor(t)

    def call(inp):
        hp, q = tensors(inp)
        if state["workspace"] is None:
            query = CORE_LIB.nvte_create_tensor(0)
            run_norm(inp, hp, query)
            size = CORE_LIB.nvte_tensor_size(query, 0)
            CORE_LIB.nvte_destroy_tensor(query)
            state["workspace"] = torch.empty(max(size, 1), dtype=torch.uint8, device="cuda")
        ws = capi_tensor(0, [(0, state["workspace"], NVTE_BYTE, [state["workspace"].numel()])])
        state["out"]._amax_rowwise.zero_()
        run_norm(inp, hp, ws)
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        CORE_LIB.nvte_quantize(hp, q, None, stream)
        for t in (hp, q, ws):
            CORE_LIB.nvte_destroy_tensor(t)
        return state["out"], state["mu"], state["rsigma"]

    return call


def make_call(norm, fmt, variant, gamma, beta, swizzled, sm_margin=0):
    """A function running one forward of the variant on x, or None if the variant does not
    produce this output."""
    quantizer = make_quantizer(fmt, swizzled)
    if variant == "te_unfused" and quantizer is None:
        return None
    if variant == "cutedsl_unfused":
        if fmt not in ("nvfp4", "nvfp4_colwise"):
            return None
        return make_capi_unfused_call(norm, quantizer, gamma, beta, sm_margin)
    if variant == "cudnn" and fmt.startswith("mxfp8") and swizzled:
        return None  # cuDNN writes compact MXFP8 scales only

    def norm_fwd(inp, q):
        if norm == "layernorm":
            return tex.layernorm_fwd(
                inp,
                gamma,
                beta,
                EPS,
                None,
                q,
                tex.DType.kBFloat16,
                sm_margin,
                ZERO_CENTERED_GAMMA,
            )
        return tex.rmsnorm_fwd(
            inp, gamma, EPS, None, q, tex.DType.kBFloat16, sm_margin, ZERO_CENTERED_GAMMA
        )

    if variant == "te_unfused":

        def call(inp):
            out, mu, rsigma = norm_fwd(inp, None)
            return quantizer(out), mu, rsigma

        return call
    return lambda inp: norm_fwd(inp, quantizer)


def check_variant(norm, variant, call, x, swizzled, fmt):
    """Run the first calls (compiling CuTeDSL kernels); returns why the variant cannot be timed,
    or None."""
    tag = {"layernorm": "LayerNorm forward:", "rmsnorm": "RMSNorm forward:"}[norm]
    try:
        with captured_stderr() as err:
            out = call(x)
            torch.cuda.synchronize()
    except Exception as e:  # pylint: disable=broad-except
        return f"not run ({str(e).splitlines()[0][:100]})"
    if variant.startswith("cutedsl"):
        declined = [line for line in err if "not chosen because" in line and tag in line]
        if declined:
            return "CuTeDSL declined: " + declined[0].split("because", 1)[1].strip()
    out, mu, rsigma = out
    sample = x[:8].float()
    if norm == "layernorm":
        mean = sample.mean(1)
        torch.testing.assert_close(mu[:8], mean, rtol=1e-4, atol=1e-5)
        sample = sample - mean[:, None]
    expected = (sample.square().mean(1) + EPS).rsqrt()
    torch.testing.assert_close(rsigma[:8], expected, rtol=1e-4, atol=1e-6)
    if fmt.startswith("mxfp8") and out._with_gemm_swizzled_scales != swizzled:
        return "different scale layout"
    return None


def profile_case(norm, fmt, variant, tokens, hidden, args):
    """Emit one NVTX range per call. Return the reason if the variant is skipped."""
    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    input_dtype = INPUT_DTYPES[args.input_dtype]
    if variant == "cutedsl_unfused" and input_dtype != torch.bfloat16:
        return "n/a"  # The standalone ctypes reference is defined for BF16 tensors.
    num_buffers = max(
        1, min(args.iters, -(-4 * l2_bytes // (input_dtype.itemsize * tokens * hidden)))
    )
    gen = torch.Generator(device="cuda").manual_seed(0)
    xs = [
        torch.randn(tokens, hidden, device="cuda", generator=gen, dtype=input_dtype)
        for _ in range(num_buffers)
    ]
    gamma_offset = 0.0 if ZERO_CENTERED_GAMMA else 1.0  # the scale is 1 + gamma if zero-centered
    gamma = (gamma_offset + 0.1 * torch.randn(hidden, device="cuda", generator=gen)).to(
        torch.bfloat16
    )
    beta = (0.1 * torch.randn(hidden, device="cuda", generator=gen)).to(torch.bfloat16)
    with backend(variant):
        call = make_call(norm, fmt, variant, gamma, beta, args.swizzled, args.sm_margin)
        if call is None:
            return "n/a"
        problem = check_variant(norm, variant, call, xs[0], args.swizzled, fmt)
        if problem is not None:
            return problem
        tag = (
            f"{norm}_fwd_{fmt}_requested={variant}_{tokens}x{hidden}_{args.input_dtype}"
            f"_swizzled{args.swizzled}_margin{args.sm_margin}_zcg{int(ZERO_CENTERED_GAMMA)}"
        )
        for i in range(args.iters):
            with torch.cuda.nvtx.range(tag):
                call(xs[(i + 1) % num_buffers])
            torch.cuda.synchronize()
    return None


def main():
    """Profile the selected configurations."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--input-dtype", choices=INPUT_DTYPES, default="bf16")
    parser.add_argument("--norms", nargs="+", default=["layernorm", "rmsnorm"])
    parser.add_argument("--formats", nargs="+", default=list(FORMATS), choices=FORMATS)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--hidden", nargs="+", type=int, default=[2048, 2560, 4096, 5120, 8192])
    parser.add_argument("--tokens", nargs="+", type=int, default=[8192, 32768])
    parser.add_argument(
        "--swizzled", type=int, default=1, choices=[0, 1], help="GEMM-swizzled MXFP8 scales"
    )
    parser.add_argument("--sm-margin", type=int, default=0, help="SMs reserved (sm_margin)")
    parser.add_argument(
        "--zero-centered-gamma",
        action="store_true",
        help="zero-centered gamma (the normalization scales by 1 + gamma)",
    )
    parser.add_argument("--profile", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--iters", type=int, default=20, help="profiled calls per configuration")
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("--iters must be positive")
    global ZERO_CENTERED_GAMMA  # pylint: disable=global-statement
    ZERO_CENTERED_GAMMA = args.zero_centered_gamma

    props = torch.cuda.get_device_properties(0)
    if not 0 <= args.sm_margin < props.multi_processor_count:
        parser.error("--sm-margin must be nonnegative and leave at least one SM")
    print(
        f"# {props.name}, {args.input_dtype} input, BF16 weights,"
        f" {props.multi_processor_count} SMs, L2 {props.L2_cache_size >> 20} MiB, torch"
        f" {torch.__version__}, CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}"
        + f"; MXFP8 scales {'GEMM-swizzled' if args.swizzled else 'compact'}"
        + (f"; {args.sm_margin} SMs reserved" if args.sm_margin else "")
        + ("; zero-centered gamma" if ZERO_CENTERED_GAMMA else "")
    )
    for norm in args.norms:
        for fmt in args.formats:
            for hidden in args.hidden:
                for tokens in args.tokens:
                    nbytes = min_bytes(
                        norm, fmt, tokens, hidden, INPUT_DTYPES[args.input_dtype].itemsize
                    )
                    print(f"{norm} {fmt} {tokens}x{hidden}: {nbytes} logical bytes", flush=True)
                    for variant in args.variants:
                        reason = profile_case(norm, fmt, variant, tokens, hidden, args)
                        if reason:
                            print(f"  requested={variant}: {reason}", flush=True)
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
