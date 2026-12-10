# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Shared parts of the CuTeDSL normalization forward kernels (see norm_fwd.py): constants,
PTX helpers, the configuration and the layouts, tiles and architecture rules that choose the
work decomposition.
"""

import math
from typing import Callable, NamedTuple, Optional

import cutlass
from cutlass import cute
from cutlass import Float32, Int32, Int64, Uint16, Uint32
import tvm_ffi

from transformer_engine.common.CuTeDSL.utils import (
    str_to_cutlass_dtype,
    f32x2_ptx,
    pack_f32x2,
    target_arch_major,
)

VEC = 8  # elements per vector access (16 bytes of a 16-bit input)
WARP = 32
MXFP8_BLOCK = 32
NVFP4_BLOCK = 16
FLT_MAX = 3.4028234663852886e38
FP8E4M3_MAX = 448.0
FP4E2M1_MAX = 6.0
# Register-resident kernels keep x packed: 256 bytes take 64 registers per thread.
INPUT_BYTES_PER_THREAD = 256
MAX_CLUSTER_SIZE = 8  # the portable maximum
WIDE_THREADS = 1024  # threads per SM up to which few long rows take wider clusters (see WIDE)

NORMS = ("layernorm", "rmsnorm")
_FORMATS = ("high_precision", "mxfp8", "nvfp4", "fp8_delayed", "fp8_current")


def fake_tensor(dtype, shape, align):
    """A row-major global-memory tensor of the given shape (symbolic extents allowed) whose
    pointer is aligned to align bytes, for the compilation."""
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        shape,
        stride_order=tuple(range(len(shape) - 1, -1, -1)),
        memspace=cute.AddressSpace.gmem,
        assumed_align=align,
    )


def register_compiled(fn_name: str, compiled):
    """Register a function compiled with --enable-tvm-ffi in the TVM-FFI global registry."""
    native = getattr(compiled, "__tvm_ffi_object__", lambda: None)()
    tvm_ffi.register_global_func(fn_name, native if native is not None else compiled, override=True)


@cute.jit
def rsqrt_approx(x: Float32) -> Float32:
    """rsqrtf(x), as used by Transformer Engine's RMSNorm kernels."""
    return cute.arch.inline_ptx(
        "rsqrt.approx.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x]
    )


@cute.jit
def rcp_sqrt_rn(x: Float32) -> Float32:
    """1.0f / sqrtf(x) with IEEE rounding, as used by the MXFP8 RMSNorm kernel."""
    return cute.arch.inline_ptx(
        "{\n.reg.f32 s;\nsqrt.rn.f32 s, {$r0};\nrcp.rn.f32 {$w0}, s;\n}",
        write_only_types=[Float32],
        read_only_args=[x],
    )


@cute.jit
def div_rn(a: Float32, b: Float32) -> Float32:
    """IEEE division."""
    return cute.arch.inline_ptx(
        "div.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b]
    )


@cute.jit
def rcp_rn(a: Float32) -> Float32:
    """IEEE reciprocal."""
    return cute.arch.inline_ptx(
        "rcp.rn.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[a]
    )


@cute.jit
def nan_if_inf(value: Float32, sum_of_squares: Float32) -> Float32:
    """value, or NaN if sum_of_squares is +Inf (Transformer Engine's RMSNorm kernel computes its
    statistics around the mean, so an infinite input gives a NaN rsigma)."""
    return cute.arch.inline_ptx(
        "{\n.reg.pred p;\nsetp.equ.f32 p, {$r1}, 0f7F800000;\n"
        "selp.f32 {$w0}, 0f7FFFFFFF, {$r0}, p;\n}",
        write_only_types=[Float32],
        read_only_args=[value, sum_of_squares],
    )


@cute.jit
def flag_if_inf(x: Float32) -> Int32:
    """1 if x is +Inf, else 0."""
    return cute.arch.inline_ptx(
        "{\n.reg.pred p;\nsetp.equ.f32 p, {$r0}, 0f7F800000;\nselp.s32 {$w0}, 1, 0, p;\n}",
        write_only_types=[Int32],
        read_only_args=[x],
    )


@cute.jit
def keep_if_less(value: Float32, a: Int32, b: Int32) -> Float32:
    """value if a < b, else 0 (also if value is NaN)."""
    return cute.arch.inline_ptx(
        "{\n.reg.pred p;\nsetp.lt.s32 p, {$r1}, {$r2};\nselp.f32 {$w0}, {$r0}, 0f00000000, p;\n}",
        write_only_types=[Float32],
        read_only_args=[value, a, b],
    )


# Packed FP32 pairs (f32x2, an Int64 register pair, low element first): sm_100 executes one
# instruction for both elements, with the rounding of the scalar instruction on each; earlier
# architectures (sm_90) execute the scalar instruction twice (see f32x2_ptx).


@cute.jit
def add_f32x2(a: Int64, b: Int64) -> Int64:
    """a + b"""
    return cute.arch.inline_ptx(
        f32x2_ptx("add.rn", "{$w0}", ["{$r0}", "{$r1}"]),
        write_only_types=[Int64],
        read_only_args=[a, b],
    )


@cute.jit
def sub_f32x2(a: Int64, b: Int64) -> Int64:
    """a - b"""
    return cute.arch.inline_ptx(
        f32x2_ptx("sub.rn", "{$w0}", ["{$r0}", "{$r1}"]),
        write_only_types=[Int64],
        read_only_args=[a, b],
    )


@cute.jit
def mul_f32x2(a: Int64, b: Int64) -> Int64:
    """a * b"""
    return cute.arch.inline_ptx(
        f32x2_ptx("mul.rn", "{$w0}", ["{$r0}", "{$r1}"]),
        write_only_types=[Int64],
        read_only_args=[a, b],
    )


@cute.jit
def fma_f32x2(a: Int64, b: Int64, c: Int64) -> Int64:
    """a * b + c (one rounding)"""
    return cute.arch.inline_ptx(
        f32x2_ptx("fma.rn", "{$w0}", ["{$r0}", "{$r1}", "{$r2}"]),
        write_only_types=[Int64],
        read_only_args=[a, b, c],
    )


@cute.jit
def widen_x2(word: Int32, is_bf16: cutlass.Constexpr[bool]) -> Int64:
    """Two packed BF16 or FP16 values as an FP32 pair."""
    if cutlass.const_expr(is_bf16):
        return cute.arch.inline_ptx(
            "{\n.reg.b32 lo, hi;\nshl.b32 lo, {$r0}, 16;\nand.b32 hi, {$r0}, 0xFFFF0000;\n"
            "mov.b64 {$w0}, {lo, hi};\n}",
            write_only_types=[Int64],
            read_only_args=[word],
        )
    return cute.arch.inline_ptx(
        "{\n.reg.b16 a, b;\n.reg.f32 lo, hi;\nmov.b32 {a, b}, {$r0};\ncvt.f32.f16 lo, a;\n"
        "cvt.f32.f16 hi, b;\nmov.b64 {$w0}, {lo, hi};\n}",
        write_only_types=[Int64],
        read_only_args=[word],
    )


@cute.jit
def narrow_x2(pair: Int64, is_bf16: cutlass.Constexpr[bool]) -> Uint32:
    """An FP32 pair rounded (to nearest) to two packed BF16 or FP16 values."""
    fmt = "bf16x2" if is_bf16 else "f16x2"
    return cute.arch.inline_ptx(
        "{\n.reg.f32 lo, hi;\nmov.b64 {lo, hi}, {$r0};\n"
        f"cvt.rn.{fmt}.f32 {{$w0}}, hi, lo;\n}}",
        write_only_types=[Uint32],
        read_only_args=[pair],
    )


@cute.jit
def round_x2_to_16bit(pair: Int64, is_bf16: cutlass.Constexpr[bool]) -> Int64:
    """An FP32 pair rounded to BF16 or FP16 and widened back."""
    return widen_x2(Int32(narrow_x2(pair, is_bf16)), is_bf16)


@cute.jit
def splat_f32x2(v: Float32) -> Int64:
    """(v, v)"""
    return pack_f32x2(v, v)


@cute.jit
def unpack_f32x2(pair: Int64):
    """The two FP32 values of a pair (register aliasing, no instructions)."""
    return Int32(pair).bitcast(Float32), Int32(pair >> Int64(32)).bitcast(Float32)


@cute.jit
def sum_f32x2(pair: Int64) -> Float32:
    """The sum of the two values of a pair."""
    lo, hi = unpack_f32x2(pair)
    return lo + hi


@cute.jit
def pack_fp8_with_broadcast_scale(
    values, scale_2x: Int64, mul_cvt: cutlass.Constexpr[Callable[..., Uint32]]
):
    """Scale eight FP32 values by a broadcast scale and pack them in two FP8 words."""
    return [
        mul_cvt(values[0], values[1], values[2], values[3], scale_2x),
        mul_cvt(values[4], values[5], values[6], values[7], scale_2x),
    ]


@cute.jit
def pack_fp8_with_elementwise_scales(
    values, scales, mul_cvt: cutlass.Constexpr[Callable[..., Uint32]]
):
    """Scale eight FP32 values elementwise and pack them in two FP8 words."""
    return [
        mul_cvt(
            values[0], values[1], values[2], values[3], scales[0], scales[1], scales[2], scales[3]
        ),
        mul_cvt(
            values[4], values[5], values[6], values[7], scales[4], scales[5], scales[6], scales[7]
        ),
    ]


@cute.jit
def e4m3_bits_to_f32(bits: Uint16) -> Float32:
    """Widen an E4M3 value held in the low byte of a 16-bit register."""
    return cute.arch.inline_ptx(
        "{\n.reg.b32 h2;\n.reg.b16 lo, hi;\ncvt.rn.f16x2.e4m3x2 h2, {$r0};\n"
        "mov.b32 {lo, hi}, h2;\ncvt.f32.f16 {$w0}, lo;\n}",
        write_only_types=[Float32],
        read_only_args=[bits],
    )


@cute.jit
def warp_max_f32(x: Float32) -> Float32:
    """The maximum of x over the warp, ignoring NaNs as max.f32 does."""
    # FP32 redux.sync is available on SM10x, including SM103.
    if cutlass.const_expr(target_arch_major() == 10):
        return cute.arch.warp_redux_sync(x, kind="fmax")
    for offset in (16, 8, 4, 2, 1):
        x = cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, offset=offset))
    return x


@cute.jit
def ld_dsmem_f32(smem_ptr: cute.Pointer, cta_rank: Int32, index: Int32) -> Float32:
    """smem_ptr[index] in the shared memory of CTA cta_rank of the cluster."""
    base = Int32(cute.arch.map_dsmem_ptr(smem_ptr, cta_rank).toint())
    return cute.arch.inline_ptx(
        "ld.shared::cluster.f32 {$w0}, [{$r0}];",
        write_only_types=[Float32],
        read_only_args=[base + index * 4],
    )


@cute.jit
def mul_cvt_f32x8_to_e2m1x8(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
    s: Float32,
) -> Uint32:
    """Scale 8 values and convert them to FP4 E2M1 (round to nearest, saturating).

    Element i lands in bits [4i+3:4i], i.e. the earlier element in the low nibble."""
    return cute.arch.inline_ptx(
        "{\n.reg.b8 f0, f1, f2, f3;\n.reg.f32 a0, a1, a2, a3, a4, a5, a6, a7;\n"
        "mul.rn.f32 a0, {$r0}, {$r8};\nmul.rn.f32 a1, {$r1}, {$r8};\n"
        "mul.rn.f32 a2, {$r2}, {$r8};\nmul.rn.f32 a3, {$r3}, {$r8};\n"
        "mul.rn.f32 a4, {$r4}, {$r8};\nmul.rn.f32 a5, {$r5}, {$r8};\n"
        "mul.rn.f32 a6, {$r6}, {$r8};\nmul.rn.f32 a7, {$r7}, {$r8};\n"
        "cvt.rn.satfinite.e2m1x2.f32 f0, a1, a0;\ncvt.rn.satfinite.e2m1x2.f32 f1, a3, a2;\n"
        "cvt.rn.satfinite.e2m1x2.f32 f2, a5, a4;\ncvt.rn.satfinite.e2m1x2.f32 f3, a7, a6;\n"
        "mov.b32 {$w0}, {f0, f1, f2, f3};\n}",
        write_only_types=[Uint32],
        read_only_args=[v0, v1, v2, v3, v4, v5, v6, v7, s],
    )


class NormFwdConfig:
    """Compile-time configuration of the normalization forward kernel."""

    def __init__(
        self,
        norm: str,
        itype: str,
        wtype: str,
        otype: str,
        fmt: str,
        rowwise: bool,
        colwise: bool,
        swizzled: bool,
        with_amax: bool,
        zero_centered_gamma: bool,
        gamma_in_weight_dtype: bool,
        cols: int,
        row_loop: bool = False,
        scalar: bool = False,
    ):
        if norm not in NORMS:
            raise ValueError(f"unknown normalization {norm!r}")
        if fmt not in _FORMATS:
            raise ValueError(f"unknown output format {fmt!r}")
        if itype not in ("BFloat16", "Float16", "Float32"):
            raise ValueError(f"unsupported input type {itype!r}")
        if wtype not in ("BFloat16", "Float16", "Float32"):
            raise ValueError(f"unsupported weight type {wtype!r}")
        if cols <= 0:
            raise ValueError(f"hidden size {cols} must be positive")
        if scalar and fmt != "high_precision":
            raise ValueError("scalar normalization requires high-precision output")
        if not scalar and cols % VEC != 0:
            raise ValueError(f"vectorized normalization requires a hidden size divisible by {VEC}")
        if fmt == "high_precision":
            if otype not in ("BFloat16", "Float16", "Float32"):
                raise ValueError(f"unsupported output type {otype!r}")
            if colwise or not rowwise:
                raise ValueError("high-precision output is row-wise only")
        elif fmt in ("fp8_delayed", "fp8_current"):
            if otype not in ("Float8E4M3", "Float8E5M2"):
                raise ValueError(f"unsupported FP8 data type {otype!r}")
            if colwise or not rowwise or swizzled:
                raise ValueError("tensor-scaled FP8 output is row-wise only")
            if fmt == "fp8_current" and not with_amax:
                raise ValueError("FP8 output with current scaling needs an amax")
        elif fmt == "mxfp8":
            if otype not in ("Float8E4M3", "Float8E5M2"):
                raise ValueError(f"unsupported MXFP8 data type {otype!r}")
            if not (rowwise or colwise):
                raise ValueError("MXFP8 output needs row-wise or column-wise data")
        else:
            if otype != "Float4E2M1" or colwise or not rowwise or swizzled or not with_amax:
                raise ValueError("NVFP4 output is row-wise only, with compact scales and amax")
        self.NORM = norm
        self.IS_LAYERNORM = norm == "layernorm"
        self.ITYPE = str_to_cutlass_dtype(itype)
        self.WTYPE = str_to_cutlass_dtype(wtype)
        self.OTYPE = str_to_cutlass_dtype(otype)
        self.INPUT_BYTES = self.ITYPE.width // 8
        self.FMT = fmt
        self.ROWWISE = rowwise
        self.COLWISE = colwise
        self.SWIZZLED = swizzled
        self.WITH_AMAX = with_amax
        self.ZERO_CENTERED_GAMMA = zero_centered_gamma
        self.GAMMA_IN_WEIGHT_DTYPE = gamma_in_weight_dtype
        self.N = cols
        self.ROW_LOOP = row_loop
        self.SCALAR = scalar
        self._desc = (
            f"NormFwdConfig({norm}, {itype}, {wtype}, {otype}, {fmt}, "
            f"rowwise={rowwise}, colwise={colwise}, swizzled={swizzled}, amax={with_amax}, "
            f"zero_centered_gamma={zero_centered_gamma}/{gamma_in_weight_dtype}, N={cols}, "
            f"row_loop={row_loop}, scalar={scalar})"
        )

    def __str__(self):
        return self._desc

    __repr__ = __str__


class NormFwdLayout(NamedTuple):
    """Work decomposition of a CTA: TR row lanes per warp, RPT rows per thread, W warps per CTA
    and K CTAs per cluster along the hidden dimension."""

    tr: int
    rpt: int
    w: int
    k: int


class NormFwdTile(NamedTuple):
    """Work decomposition of the shared-memory kernel of MXFP8 output with column-wise data (see
    NormFwdKernel.TILE): each CTA of a cluster of K holds a 32-row block of COLS columns (a
    power of two times 256) in shared memory, with W warps."""

    cols: int
    w: int
    k: int


TILE_MIN_SM_ARCH = 100
TILE_MAX_SM_ARCH = 107
TILE_LAYERNORM_STREAM_ARCH = 107


def choose_tile(
    fmt: str,
    colwise: bool,
    cols: int,
    sm_arch: Optional[int] = None,
    norm: str = "rmsnorm",
    input_bytes: int = 2,
):
    """Choose a shared-memory tile for column-wise MXFP8, or None for the regular layout."""
    if (
        fmt != "mxfp8"
        or not colwise
        or sm_arch is None
        or not TILE_MIN_SM_ARCH <= sm_arch <= TILE_MAX_SM_ARCH
        or cols % VEC != 0
    ):
        return None
    if sm_arch >= TILE_LAYERNORM_STREAM_ARCH and norm == "layernorm" and cols % 128 == 0:
        return None
    padded = math.ceil(cols / 128) * 128
    # The CTA columns (a power of two times 256, so that the threads tile the block in both
    # phases) that cover the padded row with the fewest columns past it, preferring 1024.
    best = None
    for tile_cols in (1024, 512, 256):
        k = math.ceil(padded / tile_cols)
        w = max(4, min(16, tile_cols // 128))
        w = max(
            w, math.ceil(MXFP8_BLOCK * tile_cols * input_bytes / (WARP * INPUT_BYTES_PER_THREAD))
        )
        if w > 16 or tile_shared_memory_bytes(tile_cols, w, input_bytes) > 227 * 1024:
            continue
        if k <= MAX_CLUSTER_SIZE and (best is None or k * tile_cols < best[0] * best[1]):
            best = (k, tile_cols, w)
    if best is None:
        return None
    k, tile_cols, w = best
    return NormFwdTile(tile_cols, w, k)


def tile_shared_memory_bytes(cols: int, warps: int, input_bytes: int) -> int:
    """Shared memory for the input tile, column amaxes and row statistics."""
    groups = warps * WARP // (cols // VEC)
    return (
        MXFP8_BLOCK * cols * input_bytes
        + (4 * groups * cols if groups > 1 else 16)
        + 16 * MXFP8_BLOCK
        + 512
    )


# Fraction of the available SMs up to which the CTAs of the shared-memory kernel take the tile
# of few_rows_tile.
FEW_ROWS_TILE_SM_FRACTION = 4


def few_rows_tile(tile: NormFwdTile) -> Optional[NormFwdTile]:
    """The decomposition of the shared-memory kernel for few 32-row blocks (see
    NormFwdKernel.FEW_ROWS), or None: half the columns per CTA in clusters of twice the CTAs where
    the cluster allows it, otherwise 16 warps; fewer rows per thread in both phases."""
    cols, w, k = tile
    if 2 * k <= MAX_CLUSTER_SIZE and cols >= 512:
        return NormFwdTile(cols // 2, 16 if cols // 2 >= 512 else 8, 2 * k)
    if w < 16:
        return NormFwdTile(cols, 16, k)
    return None


def _largest_divisor(n: int, limit: int) -> int:
    """The largest divisor of n that does not exceed limit (at least 1)."""
    return max(d for d in range(1, max(1, min(n, limit)) + 1) if n % d == 0)


SM107_TUNED_FROM_ARCH = 107


def _sm107_layout(fmt: str, colwise: bool, cols: int, norm: str) -> Optional[NormFwdLayout]:
    """The sm_107 layout for high-precision, FP8 with delayed scaling and row-wise MXFP8 output,
    or None where the default layout applies. Short rows take more rows per CTA and long rows
    fewer values per thread than the default."""
    if fmt == "nvfp4" or fmt == "fp8_current" or (fmt == "mxfp8" and colwise):
        return None
    units = math.ceil(cols / 128)
    if units in (8, 12):
        return NormFwdLayout(2, 2, 4, 1)
    if units == 16 and norm == "rmsnorm":
        return NormFwdLayout(1, 4, 4, 1)
    if 4608 < cols <= 5120 and units % 4 == 0 and not (fmt == "mxfp8" and norm == "layernorm"):
        return NormFwdLayout(1, 2, 4, 1)
    if 7168 < cols <= 8192 and units % 4 == 0 and fmt in ("high_precision", "mxfp8"):
        return NormFwdLayout(1, 1, 4, 1)
    if 24576 < cols <= 28672 and units % 16 == 0 and fmt in ("high_precision", "mxfp8"):
        return NormFwdLayout(1, 1, 16, 1)
    if 28672 < cols <= 32768 and units % 16 == 0 and fmt == "mxfp8":
        return NormFwdLayout(1, 1, 16, 1)
    return None


PREFETCH_SM_ARCHS = (90, 100)
# Registers per thread that the prefetched gamma and beta may take.
PREFETCH_MAX_REGS = 32
# Largest hidden size with prefetched gamma and beta.
PREFETCH_MAX_COLS = 16384
# CTAs per available SM up to which a grid counts as few rows (see NormFwdKernel.FEW_ROWS).
FEW_ROWS_CTAS_PER_SM = 2


def prefetch_params(sm_arch: Optional[int], kernel) -> bool:
    """Prefetch weights for short grids when their register cost fits the per-thread budget."""
    cfg = kernel.cfg
    if sm_arch not in PREFETCH_SM_ARCHS or kernel.STREAM or kernel.TWO_PASS or kernel.ROW_LOOP:
        return False
    if (cfg.FMT == "mxfp8" and cfg.COLWISE) or cfg.N > PREFETCH_MAX_COLS:
        return False
    params = 2 if cfg.IS_LAYERNORM else 1
    regs = kernel.CPT * VEC * (4 if cfg.WTYPE is Float32 else 2) // 4 * params
    return regs <= PREFETCH_MAX_REGS


LARGE_N_MIN_SM_ARCH = 90
LARGE_N_MAX_SM_ARCH = 107


def _is_large_n_arch(sm_arch: Optional[int], fmt: str, cols: int) -> bool:
    """Whether the register kernel of a long row takes the layouts of _large_n_layout (and WIDE).
    On sm_107, FP8 output with delayed scaling above 32768 columns keeps the default layout and the
    register budget of the sm_107 rules."""
    if sm_arch is None or not LARGE_N_MIN_SM_ARCH <= sm_arch <= LARGE_N_MAX_SM_ARCH:
        return False
    return not (sm_arch >= SM107_TUNED_FROM_ARCH and fmt == "fp8_delayed" and cols > 32768)


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _large_n_layout(fmt: str, colwise: bool, cols: int, norm: str):
    """Return the register layout and minimum CTAs per SM for wide rows, or None for the default."""
    if colwise or cols <= 8192 or cols > 65536 or cols % VEC != 0:
        return None
    iters = _ceil_div(cols, 256)
    rms = norm == "rmsnorm"

    def layout(w, max_cpt, min_ctas=0):
        k = _ceil_div(iters, w * max_cpt)
        return NormFwdLayout(1, 1, w, k), min_ctas

    # a: the default layout of even multiples of 128 (8 warps, up to 128 values per thread);
    # c: a with 2 CTAs per SM; b: 16 warps; d: 4 warps of up to 64 values per thread.
    a, c, b, d = layout(8, 16), layout(8, 16, 2), layout(16, 16), layout(4, 8)
    odd = _ceil_div(cols, 128) % 2 == 1
    if fmt == "high_precision":
        if cols <= 16384:
            choice = (a if rms else b) if odd else None
        elif cols <= 28672:
            choice = b
        elif cols <= 32768:
            choice = b if odd else a
        else:
            choice = d
    elif fmt in ("nvfp4", "fp8_current"):
        last_default = 24576 if fmt == "nvfp4" else 28672
        if cols <= last_default or (rms and cols <= last_default + 4096):
            choice = a if odd else None
        else:
            choice = d
    elif fmt == "fp8_delayed" or (fmt == "mxfp8" and not rms):
        if cols <= 24576:
            choice = (b if fmt == "mxfp8" and cols > 16384 else a) if odd else None
        elif cols <= 32768 and (rms or fmt == "mxfp8" or cols <= 28672):
            choice = b if odd and not rms else c
        else:
            choice = b
    elif fmt == "mxfp8":
        if cols <= 28672:
            choice = a if odd else None
        else:
            choice = b if cols <= 40960 else d
    else:
        choice = None
    if choice is None or choice[0].k > MAX_CLUSTER_SIZE:
        return None
    return choice


def _choose_layout(
    fmt: str, colwise: bool, cols: int, norm: str = "rmsnorm", sm_arch: Optional[int] = None
) -> tuple[NormFwdLayout, int]:
    """Choose a layout and its minimum CTAs per SM (zero leaves occupancy unconstrained)."""
    if cols <= 0 or cols % VEC != 0:
        raise ValueError(f"hidden size {cols} is not a positive multiple of {VEC}")
    if _is_large_n_arch(sm_arch, fmt, cols):
        large = _large_n_layout(fmt, colwise, cols, norm)
        if large is not None:
            return large
    if sm_arch is not None and sm_arch >= SM107_TUNED_FROM_ARCH:
        layout = _sm107_layout(fmt, colwise, cols, norm)
        if layout is not None:
            return layout, 0
    units = _ceil_div(cols, 128)
    if fmt == "mxfp8" and colwise:
        # A 32-row column block streamed twice (see NormFwdKernel.STREAM): up to 4 warps of 2 row
        # lanes x 16 column lanes (a warp access covers 2 rows x 256 B, i.e. whole cache lines),
        # 16 rows per thread. A cluster splits the hidden dimension into about 2048 columns per
        # CTA, so that the block a CTA reads again is still in L2.
        # Without a divisor of 3 or 4 warps (or of more than one CTA where the size asks for a
        # cluster), the last iterations of a row are idle instead.
        w = _largest_divisor(units, 4)
        if w <= 2 and units >= 4:
            w = 4
        k_target = min(MAX_CLUSTER_SIZE, max(1, cols // 2048))
        k = _largest_divisor(_ceil_div(units, w), k_target)
        if k == 1 and k_target > 1:
            k = k_target
        return NormFwdLayout(2, 16, w, k), 0
    # A warp covers 256 columns of a row per iteration with TR = 1, or 128 columns of 2 rows
    # when the hidden size is an odd multiple of 128.
    tr = 1 if units % 2 == 0 else 2
    iters = units * tr // 2
    if fmt == "nvfp4" and cols <= 8192:
        # 2 rows per CTA (4 for N <= 2048), 4 vectors per row and thread.
        rows, target_cpt = (4 if cols <= 2048 else 2), 4
    elif cols <= 4096:
        # 2 rows per CTA; LayerNorm, which computes more per value, prefers 4 vectors per row
        # and thread above N = 2048 (RMSNorm above N = 3072).
        more_work = norm == "layernorm" or cols > 3072
        rows, target_cpt = 2, (4 if cols > 2048 and more_work else 2)
    else:
        # One row per CTA and up to 8 warps.
        rows, target_cpt = 1, 1
    rpt = max(1, rows // tr)
    max_warps = min(8, max(1, iters // target_cpt))

    vectors_per_thread = INPUT_BYTES_PER_THREAD // (rpt * VEC * 2)

    def cluster_size(w):
        return _ceil_div(iters, w * vectors_per_thread)

    w = _largest_divisor(iters, max_warps)
    if 2 * w <= max_warps or cluster_size(w) > MAX_CLUSTER_SIZE:
        # No divisor close to the warp count: leave the last iterations of a row idle instead.
        w = max_warps
    k = cluster_size(w)
    if k > MAX_CLUSTER_SIZE:
        raise ValueError(f"hidden size {cols} is too large")
    return NormFwdLayout(tr, rpt, w, k), 0


def choose_layout(
    fmt: str,
    colwise: bool,
    cols: int,
    norm: str = "rmsnorm",
    sm_arch: Optional[int] = None,
    input_bytes: int = 2,
) -> tuple[NormFwdLayout, int]:
    """Fit the default layout to the input fragment's register budget in bytes."""
    layout, min_ctas = _choose_layout(fmt, colwise, cols, norm, sm_arch)
    if input_bytes == 2 or (fmt == "mxfp8" and colwise):
        return layout, min_ctas
    tr, rpt, w, k = layout
    iters = _ceil_div(cols, VEC * (WARP // tr))
    vectors_per_thread = INPUT_BYTES_PER_THREAD // (input_bytes * VEC * rpt)
    if _ceil_div(iters, w * k) > vectors_per_thread:
        w = min(16, w * 2)
        k = max(k, _ceil_div(iters, w * vectors_per_thread))
        if k > MAX_CLUSTER_SIZE:
            return layout, min_ctas
    return NormFwdLayout(tr, rpt, w, k), min_ctas
