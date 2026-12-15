# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""CuTeDSL backward kernels for LayerNorm and RMSNorm.

The persistent kernel splits wide rows across CTAs and reuses each input tile for the row
reduction and input gradient. It uses shared-memory bulk copies when the layout permits
and direct global loads otherwise. Each cluster writes FP32 weight-gradient partials that
a second kernel reduces in a fixed order. See norm_bwd_wide.py for wide LayerNorm layouts.
"""

import logging
import math
from typing import NamedTuple, Optional

import cutlass
from cutlass import cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.memory import SmemAllocator
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module
import tvm_ffi

from transformer_engine.common.CuTeDSL.utils import (
    device_compute_capability,
    str_to_cutlass_dtype,
    pack_f32x2,
)
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_common import (
    VEC,
    WARP,
    MAX_CLUSTER_SIZE,
    NORMS,
    fake_tensor,
    register_compiled,
    add_f32x2,
    fma_f32x2,
    ld_dsmem_f32,
    mul_f32x2,
    narrow_x2,
    round_x2_to_16bit,
    splat_f32x2,
    sub_f32x2,
    sum_f32x2,
    unpack_f32x2,
    widen_x2,
)

logger = logging.getLogger("transformer_engine.cutedsl.normalization")

MAX_WARPS_N = 32
MAX_CPT = 4  # column vectors per thread and row
MAX_THREADS = 1024
MAX_SM_THREADS = 2048
MAX_STAGES = 8
SMEM_DATA_BYTES = 200 * 1024  # shared memory for the row blocks in flight
SMEM_LIMIT = 227 * 1024  # shared memory of a CTA on sm_90, sm_100 and sm_103
SMEM_SM_BYTES = 228 * 1024  # shared memory of an SM on sm_90, sm_100 and sm_103
FINAL_THREADS = 256  # threads of a CTA of the finalization kernel

# Sizes in bytes of the supported input, weight and gradient dtypes.
TYPE_SIZES = {"BFloat16": 2, "Float16": 2, "Float32": 4}


@cute.jit
def bulk_copy_g2s(dst: cute.Pointer, src: cute.Pointer, num_bytes: Int32, bar: cute.Pointer):
    """cp.async.bulk of num_bytes (a multiple of 16) from global to shared memory, completing
    on the mbarrier bar (TMA without a tensor map)."""
    cute.arch.inline_ptx(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[dst, src, num_bytes, bar],
    )


class NormBwdConfig:
    """Compile-time configuration of the normalization backward kernel.

    align: elements of the pieces in which global memory is accessed (1, 2, 4 or 8). The
    dispatcher guarantees that N is a multiple of it and that the pointers of all tensors are
    aligned to min(16, align * element size) bytes."""

    def __init__(
        self,
        norm: str,
        itype: str,
        wtype: str,
        zero_centered_gamma: bool,
        with_add: bool,
        cols: int,
        gamma_in_weight_dtype: bool = False,
        align: int = VEC,
        dztype: Optional[str] = None,
        addtype: Optional[str] = None,
    ):
        if norm not in NORMS:
            raise ValueError(f"unknown normalization {norm!r}")
        dztype = dztype or wtype
        addtype = (addtype or wtype) if with_add else None
        types = (itype, wtype, dztype) + ((addtype,) if with_add else ())
        if any(dtype not in TYPE_SIZES for dtype in types):
            raise ValueError(f"unsupported backward types {types!r}")
        if with_add and addtype not in (itype, wtype):
            raise ValueError("add must have the input or weight dtype")
        if cols <= 0:
            raise ValueError(f"invalid hidden size {cols}")
        if align not in (1, 2, 4, 8) or cols % align != 0:
            raise ValueError(f"invalid alignment {align} for hidden size {cols}")
        if with_add and norm != "rmsnorm":
            raise ValueError("the fused residual gradient exists for RMSNorm only")
        self.NORM = norm
        self.IS_LAYERNORM = norm == "layernorm"
        self.ITYPE = str_to_cutlass_dtype(itype)
        self.WTYPE = str_to_cutlass_dtype(wtype)
        self.DZTYPE = str_to_cutlass_dtype(dztype)
        self.ADDTYPE = str_to_cutlass_dtype(addtype) if with_add else None
        self.ISIZE = TYPE_SIZES[itype]
        self.WSIZE = TYPE_SIZES[wtype]
        self.DZSIZE = TYPE_SIZES[dztype]
        self.ADDSIZE = TYPE_SIZES[addtype] if with_add else 0
        self.ZERO_CENTERED_GAMMA = zero_centered_gamma
        self.GAMMA_IN_WEIGHT_DTYPE = zero_centered_gamma and gamma_in_weight_dtype
        self.WITH_ADD = with_add
        self.N = cols
        self.ALIGN = align
        # Whether the rows of all 2D tensors start at 16-byte boundaries (for bulk copies).
        self.BULK = align * min(self.ISIZE, self.DZSIZE, self.ADDSIZE or self.ISIZE) >= 16
        self._desc = (
            f"NormBwdConfig({norm}, {itype}, {wtype}, dz={dztype}, add={addtype}, "
            f"zero_centered_gamma={zero_centered_gamma}"
            f"{'/in weight type' if self.GAMMA_IN_WEIGHT_DTYPE else ''}, N={cols},"
            f" align={align})"
        )

    def __str__(self):
        return self._desc

    __repr__ = __str__


class NormBwdLayout(NamedTuple):
    """Work decomposition: TR row lanes per warp, RPT rows per thread, WN warps along the hidden
    dimension and WM warps along the rows per CTA, K CTAs per cluster along the hidden dimension,
    CPS CTAs per SM in the persistent grid, and STAGES row blocks in the shared memory pipeline
    (0: no pipeline, the threads load from global memory)."""

    tr: int
    rpt: int
    wn: int
    wm: int
    k: int
    cps: int
    stages: int

    def smem_bytes(self, data_bytes: int, cta_cols: int, stats: int) -> int:
        """CTA data, pipeline barriers, reduction scratch and padding, in bytes."""
        rows = self.wm * self.tr * self.rpt
        return (
            max(16, data_bytes)
            + 8 * max(1, self.stages)
            + 8 * stats * rows * (self.wn + 1)
            + (4 * cta_cols * stats if self.wm > 1 else 0)
            + 256
        )


def _cta_iters(iters: int, wn: int, k: int) -> int:
    """Column iterations of a CTA: the row's iterations spread over k CTAs of wn warps."""
    return math.ceil(iters / (wn * k)) * wn


def row_lanes(cols: int) -> int:
    """Row lanes per warp: 1 (a warp covers 256 columns of a row per iteration) if the hidden size
    rounded up to a multiple of 128 is an even multiple, 2 (128 columns of 2 rows) if it is odd,
    and up to 32 (8 columns of 32 rows) for hidden sizes up to 64."""
    if cols <= 64:
        tcl = 1
        while tcl * VEC < cols:
            tcl *= 2
        return WARP // tcl
    return 1 if math.ceil(cols / 128) % 2 == 0 else 2


def choose_layout(
    cols: int,
    norm: str = "rmsnorm",
    with_add: bool = False,
    isize: int = 2,
    wsize: int = 2,
    pipeline: bool = True,
    max_sm_warps: Optional[int] = None,
    dzsize: Optional[int] = None,
    addsize: Optional[int] = None,
    max_cluster_size: int = MAX_CLUSTER_SIZE,
    smem_limit: int = SMEM_LIMIT,
) -> NormBwdLayout:
    """Choose a layout, relaxing the warp limit if necessary. Raise ValueError if none fits."""
    if cols <= 0:
        raise ValueError(f"invalid hidden size {cols}")
    col_bytes = isize + (dzsize or wsize) + ((addsize or wsize) if with_add else 0)
    # Rows too long for 2 row lanes per warp get 1 (and up to 255 idle columns).
    for msw in [max_sm_warps] + ([None] if max_sm_warps is not None else []):
        for tr in [row_lanes(cols)] + ([1] if row_lanes(cols) == 2 else []):
            layout = _choose_layout(
                cols, tr, norm, col_bytes, pipeline, msw, max_cluster_size, smem_limit
            )
            if layout is not None:
                return layout
    raise ValueError(f"hidden size {cols} is too large")


def _choose_layout(
    cols, tr, norm, col_bytes, pipeline, max_sm_warps, max_cluster_size, smem_limit
) -> Optional[NormBwdLayout]:
    """The default layout with tr row lanes per warp (see choose_layout), or None."""
    iters = math.ceil(cols / (VEC * (WARP // tr)))
    stats = 2 if norm == "layernorm" else 1
    # LayerNorm keeps both dgamma and dbeta live. Limit its vectors per thread and
    # warps per CTA to avoid register spills.
    if cols <= 1024:
        target = 2
    elif norm == "layernorm" and 3072 <= cols <= 8192:
        target = 3
    else:
        target = MAX_CPT
    max_cpt = MAX_CPT if norm == "layernorm" else 2 * MAX_CPT - 2
    max_cps = 4 if cols <= 1024 else 2
    # Prefer double buffering and small clusters. More rows per thread reduce the number
    # of weight-gradient partials for the same number of rows in flight.
    options = []
    for max_wn in [16, MAX_WARPS_N] if norm == "layernorm" else [MAX_WARPS_N]:
        for k in range(1, max_cluster_size + 1):
            for wn in range(1, max_wn + 1):
                cpt = math.ceil(iters / (wn * k))
                idle = cpt * wn * k - iters
                if cpt > max_cpt or 8 * idle > iters:
                    continue
                wm = max(1, 4 // wn)
                cta_cols = _cta_iters(iters, wn, k) * VEC * (WARP // tr)
                row_bytes = cta_cols * col_bytes
                # On the direct pre-Hopper path, processing one row at a time limits
                # register pressure when each thread handles many columns.
                rows_per_thread = (1,) if max_cluster_size == 1 and cpt >= MAX_CPT else (1, 2)
                for rpt in rows_per_thread:
                    stage_bytes = wm * tr * rpt * row_bytes
                    stages = min(2, SMEM_DATA_BYTES // stage_bytes) if pipeline else 0
                    if pipeline and stages < 1:
                        continue
                    data_bytes = stages * stage_bytes
                    layout = NormBwdLayout(tr, rpt, wn, wm, k, 1, stages)
                    smem = layout.smem_bytes(data_bytes, cta_cols, stats)
                    if smem > smem_limit:
                        continue
                    # The opt-in block limit already excludes the driver reservation.
                    cta_bytes = smem + 1024
                    cps = max_cps
                    if data_bytes > 0:
                        cps = max(1, min(max_cps, SMEM_DATA_BYTES // data_bytes))
                    cps = min(cps, max(1, SMEM_SM_BYTES // cta_bytes))
                    cps = min(cps, max(1, MAX_SM_THREADS // (wn * wm * WARP)))
                    cps = 1 << (cps.bit_length() - 1)
                    if max_sm_warps is not None and wn * wm * cps > max_sm_warps:
                        continue
                    key = (-stages, k, wn * wm * cps < 8, abs(cpt - target), -rpt, idle, wn)
                    options.append((key, layout._replace(cps=cps)))
        if options:
            break
    return min(options)[1] if options else None


def _large_n_layout(cfg: NormBwdConfig, sm_arch: int, max_cluster_size: int, smem_limit: int):
    """Split wide 16-bit RMSNorm rows across CTAs to avoid spilling per-thread vectors."""
    if cfg.IS_LAYERNORM or cfg.WITH_ADD or cfg.ISIZE != 2 or cfg.DZSIZE != 2:
        return None
    blackwell_bf16 = (
        sm_arch in (100, 103)
        and cfg.ITYPE is cfg.DZTYPE is cfg.WTYPE is cutlass.BFloat16
        and not cfg.ZERO_CENTERED_GAMMA
    )
    # Above 49152 columns the two-CTA layout needs a seventh iteration per thread.
    # Keep the generic layout for partial 128-column tiles in that range.
    if cfg.N == 49152 or (
        blackwell_bf16 and 44032 <= cfg.N <= 51200 and (cfg.N <= 49152 or cfg.N % 128 == 0)
    ):
        k = 2
    elif cfg.N == 65536 or (blackwell_bf16 and 62464 <= cfg.N <= 66560):
        k = 4
    else:
        return None
    layout = NormBwdLayout(1, 1, 16, 1, k, 1, 2)
    cta_cols = _cta_iters(math.ceil(cfg.N / (VEC * WARP)), layout.wn, k) * VEC * WARP
    data_bytes = layout.stages * cta_cols * (cfg.ISIZE + cfg.DZSIZE)
    if k > max_cluster_size or layout.smem_bytes(data_bytes, cta_cols, stats=1) > smem_limit:
        return None
    return layout


def _device_cluster_limit() -> int:
    """Portable cluster size on the current device, or one for a non-clustered launch."""
    # pylint: disable=c-extension-no-member
    from cuda.bindings import runtime as cudart  # pylint: disable=no-name-in-module

    try:
        err, device = cudart.cudaGetDevice()
        if err != cudart.cudaError_t.cudaSuccess:
            return 1
        attr = cudart.cudaDeviceAttr
        err, enabled = cudart.cudaDeviceGetAttribute(attr.cudaDevAttrClusterLaunch, device)
        if err != cudart.cudaError_t.cudaSuccess or not enabled:
            return 1
        err, sms = cudart.cudaDeviceGetAttribute(attr.cudaDevAttrMultiProcessorCount, device)
        if err == cudart.cudaError_t.cudaSuccess and sms > 0:
            return min(MAX_CLUSTER_SIZE, sms)
    except (AttributeError, RuntimeError):
        pass
    return 1


# Hopper lowers each packed FP32 operation to two scalar instructions. Limiting warps
# per SM leaves enough registers per thread for wide rows.
HOPPER_SM_ARCH = 90
HOPPER_MAX_SM_WARPS = 12


def _hopper_max_sm_warps(sm_arch: Optional[int], cols: int, norm: str) -> Optional[int]:
    """Warp limit for register-intensive Hopper layouts, or None for unrestricted occupancy."""
    if sm_arch != HOPPER_SM_ARCH:
        return None
    if norm == "layernorm" and cols > 13312:
        return HOPPER_MAX_SM_WARPS
    if norm == "rmsnorm" and (12288 < cols <= 32768 or cols > 65536):
        return HOPPER_MAX_SM_WARPS
    return None


def choose_final_cols(cols: int) -> int:
    """Columns per CTA of the finalization kernel: 4 per thread and column lane, with at least
    256 CTAs while a CTA has fewer than 32 column lanes (the latency of the partial sums of a few
    CTAs per SM dominates for small hidden sizes)."""
    lanes = 1
    while lanes < 32 and (cols // 4) // (2 * lanes) >= 256:
        lanes *= 2
    return 4 * lanes


class NormBwdKernel:
    """Persistent backward kernel specialized for the target architecture and shared-memory limit."""

    def __init__(
        self,
        cfg: NormBwdConfig,
        smem_limit: int = SMEM_LIMIT,
        sm_arch: Optional[int] = None,
        layout: Optional[NormBwdLayout] = None,
        column_tile: Optional[int] = None,
        uses_weight_partials: bool = True,
    ):
        self.cfg = cfg
        self.LN = cfg.IS_LAYERNORM
        self.STATS = 2 if self.LN else 1
        # cp.async.bulk and cluster launches require SM90 or newer.
        self.CLUSTER_LAUNCH = sm_arch is None or sm_arch >= 90
        if layout is None:
            max_cluster_size = _device_cluster_limit() if self.CLUSTER_LAUNCH else 1
            self.CLUSTER_LAUNCH = max_cluster_size > 1
            if self.CLUSTER_LAUNCH and cfg.BULK and sm_arch is not None:
                layout = _large_n_layout(cfg, sm_arch, max_cluster_size, smem_limit)
        if layout is None:
            args = (cfg.N, cfg.NORM, cfg.WITH_ADD, cfg.ISIZE, cfg.WSIZE)
            msw = _hopper_max_sm_warps(sm_arch, cfg.N, cfg.NORM)
            layout_options = {
                "max_sm_warps": msw,
                "dzsize": cfg.DZSIZE,
                "addsize": cfg.ADDSIZE,
                "max_cluster_size": max_cluster_size,
                "smem_limit": smem_limit,
            }
            # On SM120, staging wide rows can exceed the per-block shared memory limit.
            if self.CLUSTER_LAUNCH and cfg.BULK and sm_arch != 120:
                try:
                    layout = choose_layout(*args, pipeline=True, **layout_options)
                except ValueError:
                    pass  # The rows do not fit in the shared-memory pipeline.
            if layout is None:
                layout = choose_layout(*args, pipeline=False, **layout_options)
        tr, rpt, wn, wm, k, cps, stages = layout
        if not self.CLUSTER_LAUNCH and (k != 1 or stages != 0):
            raise ValueError("this layout requires thread block clusters or bulk copies")
        self.TR, self.RPT, self.WN, self.WM, self.K, self.CPS = tr, rpt, wn, wm, k, cps
        self.STAGES = stages
        self.PIPELINE = stages > 0
        self.TCL = WARP // tr
        self.WROWS = tr * rpt  # rows of a warp row
        self.ROWS = wm * self.WROWS
        self.THREADS = wn * wm * WARP
        if self.THREADS > MAX_THREADS:
            raise ValueError(f"layout {layout} has too many threads")
        if k > MAX_CLUSTER_SIZE:
            raise ValueError(f"cluster of {k} CTAs is too large")
        self.ITER_COLS = VEC * self.TCL
        self.ITERS = math.ceil((column_tile or cfg.N) / self.ITER_COLS)
        self.CPT = math.ceil(self.ITERS / (wn * k))
        if self.CPT > 2 * MAX_CPT:
            raise ValueError(f"layout {layout} keeps too many values per thread")
        self.CTA_ITERS = self.CPT * wn
        # Iterations past the row (in the last CTAs of a cluster).
        self.PARTIAL = self.CTA_ITERS * k != self.ITERS
        # Vectors past N within the iterations of the row.
        self.COL_PRED = self.ITERS * self.ITER_COLS != cfg.N
        # A vector straddles N (its elements past N are zeros).
        self.SPLIT_VEC = cfg.N % VEC != 0
        self.NP = math.ceil(cfg.N / VEC) * VEC  # columns of a row of partial sums
        self.COLS_PER_ITER = self.ITER_COLS * wn
        self.CTA_COLS = self.CTA_ITERS * self.ITER_COLS
        # x, dz (and add) of a row block in each pipeline stage.
        self.TENSORS = 3 if cfg.WITH_ADD else 2
        self.TILE_SIZES = [cfg.ISIZE, cfg.DZSIZE] + ([cfg.ADDSIZE] if cfg.WITH_ADD else [])
        self.TILE_DTYPES = [cfg.ITYPE, cfg.DZTYPE] + ([cfg.ADDTYPE] if cfg.WITH_ADD else [])
        self.STAGE_BYTES = self.ROWS * self.CTA_COLS * sum(self.TILE_SIZES)
        self.DATA_BYTES = max(16, stages * self.STAGE_BYTES)
        self.SMEM_BYTES = layout.smem_bytes(self.DATA_BYTES, self.CTA_COLS, self.STATS)
        if self.SMEM_BYTES > smem_limit:
            raise ValueError(
                f"layout {layout} needs {self.SMEM_BYTES} bytes of shared memory, more than"
                f" {smem_limit}"
            )
        # The persistent LayerNorm kernel keeps both weight accumulators across row blocks.
        if uses_weight_partials and self.CPT > MAX_CPT and cfg.IS_LAYERNORM:
            raise ValueError(f"layout {layout} keeps too many accumulators per thread")
        final_cols = choose_final_cols(cfg.N)
        self.FC = final_cols // 4  # column lanes of the finalization kernel
        if final_cols % 4 != 0 or WARP % self.FC != 0:
            raise ValueError(f"invalid finalization width {final_cols}")
        self.FR = FINAL_THREADS // self.FC
        self.FINAL_CTAS = math.ceil(cfg.N / final_cols)
        self.FINAL_PRED = cfg.N % final_cols != 0
        self.FINAL_PIECE = min(cfg.ALIGN, 4)  # elements per store of dgamma and dbeta

    def __str__(self):
        return (
            f"{self.cfg} layout(TR={self.TR}, RPT={self.RPT}, WN={self.WN}, WM={self.WM},"
            f" K={self.K}, CPS={self.CPS}, STAGES={self.STAGES}, CPT={self.CPT}, ROWS={self.ROWS},"
            f" THREADS={self.THREADS}, PARTIAL={self.PARTIAL}, COL_PRED={self.COL_PRED},"
            f" FINAL_COLS={4 * self.FC})"
        )

    def launch_code(self) -> int:
        """What the dispatcher needs to size the grid and the workspace:
        ROWS << 16 | K << 8 | CPS."""
        return (self.ROWS << 16) | (self.K << 8) | self.CPS

    @cute.jit
    def __call__(
        self,
        mDz: cute.Tensor,
        mX: cute.Tensor,
        mMu: Optional[cute.Tensor],
        mRsigma: cute.Tensor,
        mGamma: cute.Tensor,
        mAdd: Optional[cute.Tensor],
        mDx: cute.Tensor,
        mDgamma: cute.Tensor,
        mDbeta: Optional[cute.Tensor],
        mDgPart: cute.Tensor,
        mDbPart: Optional[cute.Tensor],
        stream: CUstream,
    ):
        # One persistent cluster per row of partial sums, the CTAs of a cluster along y.
        # On Hopper and newer the finalization launch can overlap the main kernel's tail.
        num_partials = mDgPart.shape[0]
        config = {
            "grid": [num_partials, self.K, 1],
            "block": [self.THREADS, 1, 1],
            "smem": self.SMEM_BYTES,
            "stream": stream,
        }
        if cutlass.const_expr(self.CLUSTER_LAUNCH):
            config["cluster"] = [1, self.K, 1]
        self.kernel(mDz, mX, mMu, mRsigma, mGamma, mAdd, mDx, mDgPart, mDbPart).launch(**config)
        self.finalize_kernel(mDgPart, mDbPart, mDgamma, mDbeta).launch(
            grid=[self.FINAL_CTAS, 1, 1],
            block=[FINAL_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.CLUSTER_LAUNCH,
        )

    @cute.jit
    def _coords(self):
        """(row of the thread's first row within a row block, column of its first vector, warp
        column, warp row, row lane, column lane, rank in the cluster)."""
        tidx, _, _ = cute.arch.thread_idx()
        _, bidy, _ = cute.arch.block_idx()
        warp = tidx // WARP
        lane = tidx % WARP
        wn = warp % self.WN
        wm = warp // self.WN
        tr = lane % self.TR
        tcl = lane // self.TR
        lrow0 = wm * self.WROWS + tr
        col0 = bidy * self.CTA_COLS + (wn * self.TCL + tcl) * VEC
        return lrow0, col0, wn, wm, tr, tcl, bidy

    def _num_valid(self, wn, rank):
        """Number of the thread's CPT iterations that lie within the row, if the layout leaves the
        last iterations of a row idle (may be negative or exceed CPT)."""
        if cutlass.const_expr(not self.PARTIAL):
            return self.CPT
        first = rank * self.CTA_ITERS + wn
        return (Int32(self.ITERS) - first + (self.WN - 1)) // self.WN

    def _valid(self, j: int, nvalid):
        """Whether the thread's iteration j lies within the row."""
        if cutlass.const_expr(not self.PARTIAL):
            return True
        return Int32(j) < nvalid

    def _col_ok(self, col):
        """Whether the vector at column col starts before N."""
        if cutlass.const_expr(not self.COL_PRED):
            return True
        return col < Int32(self.cfg.N)

    @cute.jit
    def _rows_tile(self, t: cute.Tensor, block: Int32):
        """Row block `block` (ROWS rows) of the row-major (M, N) tensor t as a (ROWS, N) tensor.
        The base offset is computed in 64 bits, all other offsets are small."""
        n = self.cfg.N
        offset = cute.assume(Int64(block) * (self.ROWS * n), divby=self.ROWS * n)
        layout = cute.make_layout((self.ROWS, n), stride=(n, 1))
        return cute.make_tensor(t.iterator + offset, layout)

    @cute.jit
    def _pairs(self, frag: cute.Tensor, dtype: cutlass.Constexpr):
        """The 8 values of a register fragment of type dtype as 4 FP32 pairs."""
        if cutlass.const_expr(dtype is Float32):
            vals = cute.make_tensor(frag.iterator, cute.make_layout((VEC,)))
            return [pack_f32x2(vals[2 * i], vals[2 * i + 1]) for i in range(VEC // 2)]
        words = cute.make_tensor(
            cute.recast_ptr(frag.iterator, dtype=Int32), cute.make_layout((VEC // 2,))
        )
        return [widen_x2(words[i], dtype is cutlass.BFloat16) for i in range(VEC // 2)]

    @cute.jit
    def _gamma_pairs(self, frag: cute.Tensor):
        """g = gamma (or gamma + 1, in FP32 or in the weight type) of one vector as 4 FP32
        pairs."""
        gs = self._pairs(frag, self.cfg.WTYPE)
        if cutlass.const_expr(self.cfg.ZERO_CENTERED_GAMMA):
            one = splat_f32x2(Float32(1.0))
            gs = [add_f32x2(g, one) for g in gs]
            if cutlass.const_expr(self.cfg.GAMMA_IN_WEIGHT_DTYPE and self.cfg.WTYPE is not Float32):
                gs = [round_x2_to_16bit(g, self.cfg.WTYPE is cutlass.BFloat16) for g in gs]
        return gs

    @cute.jit
    def _y(self, x: Int64, mu2, rs2: Int64) -> Int64:
        """The normalized pair, as TE's kernels compute it: (x - mu) * rsigma or x * rsigma."""
        if cutlass.const_expr(self.LN):
            return mul_f32x2(sub_f32x2(x, mu2), rs2)
        return mul_f32x2(x, rs2)

    @cute.jit
    def _load_row_vector(self, tile: cute.Tensor, lrow, col, frag: cute.Tensor):
        """Load the vector at column col (a multiple of 8) of row lrow of a (rows, N) global tile
        into the (1, 8) register fragment frag, in pieces of ALIGN elements; the pieces past N are
        left unchanged."""
        a = self.cfg.ALIGN
        if cutlass.const_expr(a == VEC):
            cute.autovec_copy(cute.local_tile(tile, (1, VEC), (lrow, col // VEC)), frag)
        elif cutlass.const_expr(not self.SPLIT_VEC):
            for p in cutlass.range_constexpr(VEC // a):
                cute.autovec_copy(
                    cute.local_tile(tile, (1, a), (lrow, col // a + p)),
                    cute.local_tile(frag, (1, a), (0, p)),
                )
        else:
            for p in cutlass.range_constexpr(VEC // a):
                if col + p * a < Int32(self.cfg.N):
                    cute.autovec_copy(
                        cute.local_tile(tile, (1, a), (lrow, col // a + p)),
                        cute.local_tile(frag, (1, a), (0, p)),
                    )

    @cute.jit
    def _dx_view(self, mDx: cute.Tensor, block):
        """Row block `block` of dx, as (ROWS, N) elements if single 16-bit elements are stored,
        else as (ROWS, N / 2) or (ROWS, N) 32-bit words (see _store_dx)."""
        epw = 2 if self.cfg.ISIZE == 2 else 1  # elements per word
        if cutlass.const_expr(self.cfg.ALIGN < epw):
            return self._rows_tile(mDx, block)
        n = self.cfg.N // epw
        offset = cute.assume(Int64(block) * (self.ROWS * n), divby=self.ROWS * n)
        return cute.make_tensor(
            cute.recast_ptr(mDx.iterator, dtype=Uint32) + offset,
            cute.make_layout((self.ROWS, n), stride=(n, 1)),
        )

    @cute.jit
    def _dx_words(self, dx: Int64):
        """An FP32 pair of dx rounded to the input type, as 32-bit words: one with two 16-bit
        values, or two FP32 values."""
        if cutlass.const_expr(self.cfg.ISIZE == 2):
            return [narrow_x2(dx, self.cfg.ITYPE is cutlass.BFloat16)]
        lo, hi = unpack_f32x2(dx)
        return [lo.bitcast(Uint32), hi.bitcast(Uint32)]

    @cute.jit
    def _store_dx(self, dx_words, view: cute.Tensor, lrow, col):
        """Store the words of a vector of dx (see _dx_words) at column col of row lrow of a
        _dx_view, in pieces of ALIGN elements, but not past N. The values are stored as 32-bit
        words, which the compiler handles better than 16-bit register fragments."""
        dtype = self.cfg.ITYPE
        epw = 2 if self.cfg.ISIZE == 2 else 1  # elements per word
        nwords = VEC // epw
        words = cute.make_rmem_tensor(cute.make_layout((1, nwords)), dtype=Uint32)
        for i in cutlass.range_constexpr(nwords):
            words[0, i] = dx_words[i]
        a = self.cfg.ALIGN
        if cutlass.const_expr(a < epw):
            # Single 16-bit elements.
            vals = cute.make_tensor(
                cute.recast_ptr(words.iterator, dtype=dtype), cute.make_layout((1, VEC))
            )
            for e in cutlass.range_constexpr(VEC):
                if col + e < Int32(self.cfg.N):
                    view[lrow, col + e] = vals[0, e]
        else:
            pw = a // epw  # words per piece
            for p in cutlass.range_constexpr(nwords // pw):
                src = cute.local_tile(words, (1, pw), (0, p))
                dst = cute.local_tile(view, (1, pw), (lrow, col // a + p))
                if cutlass.const_expr(self.SPLIT_VEC):
                    if col + p * a < Int32(self.cfg.N):
                        cute.autovec_copy(src, dst)
                else:
                    cute.autovec_copy(src, dst)

    @cute.jit
    def _gmem_vector(self, tile: cute.Tensor, lrow, col, valid=None):
        """8 values of a row of a global tile (zeros past N), or zeros if valid is false."""
        frag = cute.make_rmem_tensor(cute.make_layout((1, VEC)), dtype=tile.element_type)
        if cutlass.const_expr(valid is None and not self.SPLIT_VEC):
            self._load_row_vector(tile, lrow, col, frag)
        else:
            frag.fill(0)
            if cutlass.const_expr(valid is None):
                self._load_row_vector(tile, lrow, col, frag)
            else:
                if valid:
                    self._load_row_vector(tile, lrow, col, frag)
        return frag

    @cute.jit
    def _vector(self, tile: cute.Tensor, lrow, lcol, col, valid=None):
        """8 values of a row of the stage tile (pipeline) or of the global tile of a row block,
        at column lcol of the CTA or col of the row, or zeros if valid is false."""
        if cutlass.const_expr(self.PIPELINE):
            return self._smem_vector(tile, lrow, lcol, valid)
        return self._gmem_vector(tile, lrow, col, valid)

    @cute.jit
    def _smem_vector(self, tile: cute.Tensor, lrow: Int32, lcol: Int32, valid=None):
        """8 values of a shared memory tile, or zeros if valid is false."""
        frag = cute.make_rmem_tensor(cute.make_layout((1, VEC)), dtype=tile.element_type)
        if cutlass.const_expr(valid is None):
            cute.autovec_copy(cute.local_tile(tile, (1, VEC), (lrow, lcol // VEC)), frag)
        else:
            frag.fill(0)
            if valid:
                cute.autovec_copy(cute.local_tile(tile, (1, VEC), (lrow, lcol // VEC)), frag)
        return frag

    @cute.jit
    def _smem(self):
        """Shared memory: the pipeline stages (x, dz and add of a row block each) and their
        mbarriers; the row sums, per buffer (alternating between row blocks), statistic, warp
        row, warp column and row of the warp row; the CTA sums exchanged within the cluster; the
        accumulators of the warp rows of a CTA."""
        red_size = 2 * self.STATS * self.WM * self.WN * self.WROWS if self.WN > 1 else 1
        part_size = 2 * self.STATS * self.WM * self.WROWS if self.K > 1 else 1
        acc_size = self.CTA_COLS * self.STATS if self.WM > 1 else 1

        @cute.struct
        class SharedStorage:  # pylint: disable=missing-class-docstring
            data: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.DATA_BYTES], 128]
            bars: cute.struct.Align[cute.struct.MemRange[Int64, max(1, self.STAGES)], 8]
            red: cute.struct.Align[cute.struct.MemRange[Float32, red_size], 16]
            part: cute.struct.Align[cute.struct.MemRange[Float32, part_size], 16]
            acc: cute.struct.Align[cute.struct.MemRange[Float32, acc_size], 16]

        storage = SmemAllocator().allocate(SharedStorage)
        sData = storage.data.get_tensor(cute.make_layout((self.DATA_BYTES,)))
        sBars = storage.bars.get_tensor(cute.make_layout((max(1, self.STAGES),)))
        sRed = storage.red.get_tensor(cute.make_layout((red_size,)))
        sPart = storage.part.get_tensor(cute.make_layout((part_size,)))
        sAcc = storage.acc.get_tensor(cute.make_layout((acc_size,)))
        return sData, sBars, sRed, sPart, sAcc

    def _tile_offset(self, tensor: int) -> int:
        """Byte offset of the tile of x (tensor 0), dz (1) or add (2) in a pipeline stage."""
        return sum(self.TILE_SIZES[:tensor]) * self.ROWS * self.CTA_COLS

    @cute.jit
    def _stage_tile(self, sData: cute.Tensor, stage, tensor: int):
        """The (ROWS, CTA_COLS) tile of x (tensor 0), dz (1) or add (2) in a pipeline stage."""
        dtype = self.TILE_DTYPES[tensor]
        offset = cute.assume(stage * self.STAGE_BYTES + self._tile_offset(tensor), divby=16)
        return cute.make_tensor(
            cute.recast_ptr(sData.iterator + offset, dtype=dtype),
            cute.make_layout((self.ROWS, self.CTA_COLS), stride=(self.CTA_COLS, 1)),
        )

    @cute.jit
    def _load_block(self, sData, sBars, stage, block, M, rank, sources):
        """Start the bulk copies (TMA) of the CTA's columns of the rows of a row block into a
        pipeline stage; its mbarrier completes when they have landed. Called by one thread."""
        row_base = block * self.ROWS
        col_base = rank * self.CTA_COLS
        ncols = Int32(self.CTA_COLS)
        if cutlass.const_expr(self.PARTIAL or self.COL_PRED):
            ncols = cutlass.min(ncols, Int32(self.cfg.N) - col_base)
        nrows = cutlass.min(Int32(self.ROWS), M - row_base)
        bar = sBars.iterator + stage
        col_bytes = sum(self.TILE_SIZES[: len(sources)])
        cute.arch.mbarrier_arrive_and_expect_tx(bar, nrows * ncols * col_bytes)
        for r in cutlass.range_constexpr(self.ROWS):
            if Int32(r) < nrows:
                offset = Int64(row_base + r) * self.cfg.N + Int64(col_base)
                for t, src in enumerate(sources):
                    size = self.TILE_SIZES[t]
                    dst = sData.iterator + (
                        stage * self.STAGE_BYTES + self._tile_offset(t) + r * self.CTA_COLS * size
                    )
                    bulk_copy_g2s(dst, src.iterator + offset, ncols * size, bar)

    @cute.jit
    def _zero_split_vector(self, sData, rank, tidx):
        """Zero the elements past N of the vector that straddles N, in every pipeline stage (the
        bulk copies stop at N and never write them)."""
        lo = Int32(self.cfg.N) - rank * self.CTA_COLS
        pad = VEC - self.cfg.N % VEC
        if lo < Int32(self.CTA_COLS):
            for t in cutlass.range_constexpr(self.TENSORS):
                for i in cutlass.range(tidx, self.STAGES * self.ROWS, self.THREADS, unroll=1):
                    tile = self._stage_tile(sData, i // self.ROWS, t)
                    for e in cutlass.range_constexpr(pad):
                        tile[i % self.ROWS, lo + e] = tile.element_type(0)

    @cute.jit
    def _reduce_row_sums(self, thread_sums, sRed, sPart, buf, wn, wm, tr, tcl):
        """Reduce per-thread sums over the CTA and the cluster: thread_sums[i][r] is the thread's
        sum of statistic i for its row r. The shared buffers alternate between row blocks (buf),
        so one barrier per row block suffices."""
        sums = [list(t) for t in thread_sums]
        for i in cutlass.range_constexpr(len(sums)):
            for r in cutlass.range_constexpr(self.RPT):
                s = sums[i][r]
                # Reduce over the column lanes of the warp (the lane bits above the row lanes).
                offset = self.TR
                while offset < WARP:
                    s = s + cute.arch.shuffle_sync_bfly(s, offset=offset)
                    offset *= 2
                sums[i][r] = s
        if cutlass.const_expr(self.WN > 1):
            # Layout [buf][stat][wm][wn][row of the warp row].
            if tcl == 0:
                for i in cutlass.range_constexpr(len(sums)):
                    for r in cutlass.range_constexpr(self.RPT):
                        slot = (((buf * self.STATS + i) * self.WM + wm) * self.WN + wn) * self.WROWS
                        sRed[slot + r * self.TR + tr] = sums[i][r]
            cute.arch.sync_threads()
            for i in cutlass.range_constexpr(len(sums)):
                for r in cutlass.range_constexpr(self.RPT):
                    index = ((buf * self.STATS + i) * self.WM + wm) * self.WN * self.WROWS
                    index = index + r * self.TR + tr
                    s = sRed[index]
                    for n in cutlass.range_constexpr(1, self.WN):
                        s = s + sRed[index + n * self.WROWS]
                    sums[i][r] = s
        if cutlass.const_expr(self.K > 1):
            # Exchange the CTA sums of the cluster through distributed shared memory, layout
            # [buf][stat][wm][row of the warp row].
            if wn == 0 and tcl == 0:
                for i in cutlass.range_constexpr(len(sums)):
                    for r in cutlass.range_constexpr(self.RPT):
                        pslot = ((buf * self.STATS + i) * self.WM + wm) * self.WROWS
                        sPart[pslot + r * self.TR + tr] = sums[i][r]
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            for i in cutlass.range_constexpr(len(sums)):
                for r in cutlass.range_constexpr(self.RPT):
                    index = ((buf * self.STATS + i) * self.WM + wm) * self.WROWS + r * self.TR + tr
                    s = Float32(0.0)
                    for k in cutlass.range_constexpr(self.K):
                        s = s + ld_dsmem_f32(sPart.iterator, k, index)
                    sums[i][r] = s
        return sums

    @cute.kernel
    def kernel(
        self,
        mDz: cute.Tensor,
        mX: cute.Tensor,
        mMu: Optional[cute.Tensor],
        mRsigma: cute.Tensor,
        mGamma: cute.Tensor,
        mAdd: Optional[cute.Tensor],
        mDx: cute.Tensor,
        mDgPart: cute.Tensor,
        mDbPart: Optional[cute.Tensor],
    ):
        """dx of the cluster's row blocks, and the CTA's partial sums of dgamma (and dbeta).

        With the pipeline, thread 0 keeps STAGES row blocks in flight: bulk copies of the CTA's
        columns of x, dz (and add) into shared memory, which all threads read twice (row sums,
        then dx). A stage is refilled once all threads have passed the barrier at the end of its
        row block. Without it, the threads load their vectors from global memory in both
        passes."""
        M = mX.shape[0]
        num_partials = mDgPart.shape[0]
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lrow0, col0, wn, wm, tr, tcl, rank = self._coords()
        nvalid = self._num_valid(wn, rank)
        sData, sBars, sRed, sPart, sAcc = self._smem()
        num_blocks = (M + (self.ROWS - 1)) // self.ROWS
        sources = [mX, mDz] + ([mAdd] if cutlass.const_expr(self.cfg.WITH_ADD) else [])

        if cutlass.const_expr(self.PIPELINE):
            if cutlass.const_expr(self.SPLIT_VEC):
                self._zero_split_vector(sData, rank, tidx)
            if tidx == 0:
                for stage in cutlass.range_constexpr(self.STAGES):
                    cute.arch.mbarrier_init(sBars.iterator + stage, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            if tidx == 0:
                for stage in cutlass.range_constexpr(self.STAGES):
                    first = bidx + stage * num_partials
                    if first < num_blocks:
                        self._load_block(sData, sBars, Int32(stage), first, M, rank, sources)

        # gamma of the thread's columns, packed, for all row blocks (zeros past N).
        gfrags = []
        for j in cutlass.range_constexpr(self.CPT):
            frag = cute.make_rmem_tensor(cute.make_layout((1, VEC)), dtype=self.cfg.WTYPE)
            frag.fill(0)
            if self._valid(j, nvalid):
                col = col0 + j * self.COLS_PER_ITER
                if self._col_ok(col):
                    gview = cute.make_tensor(
                        mGamma.iterator, cute.make_layout((1, self.cfg.N), stride=(0, 1))
                    )
                    self._load_row_vector(gview, 0, col, frag)
            gfrags.append(frag)

        # FP32 pair accumulators of dgamma (and dbeta): pair i of vector j at j * 4 + i.
        acc_g = cute.make_rmem_tensor(cute.make_layout((self.CPT * VEC // 2,)), dtype=Int64)
        acc_g.fill(0)
        acc_b = None
        if cutlass.const_expr(self.LN):
            acc_b = cute.make_rmem_tensor(cute.make_layout((self.CPT * VEC // 2,)), dtype=Int64)
            acc_b.fill(0)
        # Column of the thread's first vector within the CTA's columns.
        lcol0 = col0 - rank * self.CTA_COLS

        for block in cutlass.range(bidx, num_blocks, num_partials, unroll=1):
            it = (block - bidx) // num_partials
            row_base = block * self.ROWS
            tDx = self._dx_view(mDx, block)
            if cutlass.const_expr(self.PIPELINE):
                stage = it % self.STAGES
                tiles = [self._stage_tile(sData, stage, t) for t in range(self.TENSORS)]
            else:
                tiles = [self._rows_tile(src, block) for src in sources]
            buf = it % 2

            # Statistics of the thread's rows (rows past M have zero statistics and data).
            rs = []
            mus = []
            for r in cutlass.range_constexpr(self.RPT):
                row = row_base + lrow0 + r * self.TR
                v = Float32(0.0)
                mu = Float32(0.0)
                if row < M:
                    v = mRsigma[row]
                    if cutlass.const_expr(self.LN):
                        mu = mMu[row]
                rs.append(v)
                mus.append(mu)
            if cutlass.const_expr(self.PIPELINE):
                cute.arch.mbarrier_wait(sBars.iterator + stage, (it // self.STAGES) % 2)

            # First pass: row sums of dy * y (and dy), and the dgamma (dbeta) accumulators.
            gammas = [self._gamma_pairs(gfrags[j]) for j in range(self.CPT)]
            s_dyy = []
            s_dy = []
            for r in cutlass.range_constexpr(self.RPT):
                lrow = lrow0 + r * self.TR
                row = row_base + lrow
                rs2 = splat_f32x2(rs[r])
                mu2 = splat_f32x2(mus[r])
                s2 = splat_f32x2(Float32(0.0))
                s1 = splat_f32x2(Float32(0.0))
                for j in cutlass.range_constexpr(self.CPT):
                    if self._valid(j, nvalid):
                        lcol = lcol0 + j * self.COLS_PER_ITER
                        col = col0 + j * self.COLS_PER_ITER
                        if self._col_ok(col):
                            xf = self._vector(tiles[0], lrow, lcol, col, row < M)
                            dzf = self._vector(tiles[1], lrow, lcol, col, row < M)
                            gs = gammas[j]
                            x_pairs = self._pairs(xf, self.cfg.ITYPE)
                            dz_pairs = self._pairs(dzf, self.cfg.DZTYPE)
                            for i in cutlass.range_constexpr(VEC // 2):
                                y = self._y(x_pairs[i], mu2, rs2)
                                dy = mul_f32x2(gs[i], dz_pairs[i])
                                s2 = fma_f32x2(dy, y, s2)
                                if cutlass.const_expr(self.LN):
                                    s1 = add_f32x2(s1, dy)
                                    acc_b[j * 4 + i] = add_f32x2(acc_b[j * 4 + i], dz_pairs[i])
                                acc_g[j * 4 + i] = fma_f32x2(dz_pairs[i], y, acc_g[j * 4 + i])
                s_dyy.append(sum_f32x2(s2))
                s_dy.append(sum_f32x2(s1))
            thread_sums = [s_dyy, s_dy] if cutlass.const_expr(self.LN) else [s_dyy]
            sums = self._reduce_row_sums(thread_sums, sRed, sPart, buf, wn, wm, tr, tcl)

            # Second pass: dx.
            for r in cutlass.range_constexpr(self.RPT):
                lrow = lrow0 + r * self.TR
                row = row_base + lrow
                rs2 = splat_f32x2(rs[r])
                mu2 = splat_f32x2(mus[r])
                mdyy2 = splat_f32x2(sums[0][r] * Float32(1.0 / self.cfg.N))
                mdy2 = None
                if cutlass.const_expr(self.LN):
                    mdy2 = splat_f32x2(sums[1][r] * Float32(1.0 / self.cfg.N))
                if row < M:
                    for j in cutlass.range_constexpr(self.CPT):
                        if self._valid(j, nvalid):
                            lcol = lcol0 + j * self.COLS_PER_ITER
                            col = col0 + j * self.COLS_PER_ITER
                            if self._col_ok(col):
                                gs = gammas[j]
                                x_pairs = self._pairs(
                                    self._vector(tiles[0], lrow, lcol, col), self.cfg.ITYPE
                                )
                                dz_pairs = self._pairs(
                                    self._vector(tiles[1], lrow, lcol, col), self.cfg.DZTYPE
                                )
                                add_pairs = None
                                if cutlass.const_expr(self.cfg.WITH_ADD):
                                    add_pairs = self._pairs(
                                        self._vector(tiles[2], lrow, lcol, col), self.cfg.ADDTYPE
                                    )
                                words = []
                                for i in cutlass.range_constexpr(VEC // 2):
                                    y = self._y(x_pairs[i], mu2, rs2)
                                    dy = mul_f32x2(gs[i], dz_pairs[i])
                                    if cutlass.const_expr(self.LN):
                                        t = fma_f32x2(mdyy2, y, mdy2)
                                    else:
                                        t = mul_f32x2(mdyy2, y)
                                    dx = mul_f32x2(rs2, sub_f32x2(dy, t))
                                    if cutlass.const_expr(self.cfg.WITH_ADD):
                                        dx = add_f32x2(dx, add_pairs[i])
                                    words.extend(self._dx_words(dx))
                                self._store_dx(words, tDx, lrow, col)

            if cutlass.const_expr(self.PIPELINE):
                # All threads are done with the stage: refill it. The bulk copies write in the
                # async proxy, so each thread orders its reads of the stage before them with a
                # proxy fence (otherwise the write-after-read is a race).
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
                if tidx == 0:
                    following = block + self.STAGES * num_partials
                    if following < num_blocks:
                        self._load_block(sData, sBars, stage, following, M, rank, sources)

        # The finalization kernel may launch; it waits for this grid to complete.
        if cutlass.const_expr(self.CLUSTER_LAUNCH):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.K > 1):
            # No CTA may exit while the others read its partial row sums.
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        self._write_partials(acc_g, acc_b, sAcc, mDgPart, mDbPart, bidx, col0, wn, wm, tr, nvalid)

    @cute.jit
    def _write_partials(self, acc_g, acc_b, sAcc, mDgPart, mDbPart, bidx, col0, wn, wm, tr, nvalid):
        """Reduce the accumulators over the row lanes of the warp and the warp rows of the CTA in
        a fixed order, and write them to row bidx of the partial sums (the vectors that start
        before N)."""
        accs = [acc_g, acc_b] if cutlass.const_expr(self.LN) else [acc_g]
        n_pairs = self.CPT * VEC // 2
        # Row lanes: lanes that differ in the bits below TR.
        offset = 1
        while offset < self.TR:
            for acc in accs:
                for p in cutlass.range_constexpr(n_pairs):
                    lo, hi = unpack_f32x2(acc[p])
                    lo = lo + cute.arch.shuffle_sync_bfly(lo, offset=offset)
                    hi = hi + cute.arch.shuffle_sync_bfly(hi, offset=offset)
                    acc[p] = pack_f32x2(lo, hi)
            offset *= 2

        # Column of the thread's first vector within the CTA's columns.
        lcol0 = col0 % self.CTA_COLS
        if cutlass.const_expr(self.WM > 1):
            # Warp row m adds the sum of warp rows 0..m-1 from shared memory and passes it on.
            for m in cutlass.range_constexpr(self.WM):
                if wm == m and tr == 0:
                    for s, acc in enumerate(accs):
                        for j in cutlass.range_constexpr(self.CPT):
                            if self._valid(j, nvalid):
                                if self._col_ok(col0 + j * self.COLS_PER_ITER):
                                    base = s * self.CTA_COLS + lcol0 + j * self.COLS_PER_ITER
                                    for i in cutlass.range_constexpr(VEC // 2):
                                        if cutlass.const_expr(m > 0):
                                            prev = pack_f32x2(
                                                sAcc[base + 2 * i], sAcc[base + 2 * i + 1]
                                            )
                                            acc[j * 4 + i] = add_f32x2(prev, acc[j * 4 + i])
                                        if cutlass.const_expr(m < self.WM - 1):
                                            lo, hi = unpack_f32x2(acc[j * 4 + i])
                                            sAcc[base + 2 * i] = lo
                                            sAcc[base + 2 * i + 1] = hi
                if cutlass.const_expr(m < self.WM - 1):
                    cute.arch.sync_threads()

        if wm == self.WM - 1 and tr == 0:
            parts = [mDgPart, mDbPart] if cutlass.const_expr(self.LN) else [mDgPart]
            for s, acc in enumerate(accs):
                for j in cutlass.range_constexpr(self.CPT):
                    if self._valid(j, nvalid):
                        col = col0 + j * self.COLS_PER_ITER
                        if self._col_ok(col):
                            frag = cute.make_rmem_tensor(cute.make_layout((1, VEC)), dtype=Float32)
                            for i in cutlass.range_constexpr(VEC // 2):
                                lo, hi = unpack_f32x2(acc[j * 4 + i])
                                frag[0, 2 * i] = lo
                                frag[0, 2 * i + 1] = hi
                            cute.autovec_copy(
                                frag, cute.local_tile(parts[s], (1, VEC), (bidx, col // VEC))
                            )

    @cute.kernel
    def finalize_kernel(
        self,
        mDgPart: cute.Tensor,
        mDbPart: Optional[cute.Tensor],
        mDgamma: cute.Tensor,
        mDbeta: Optional[cute.Tensor],
    ):
        """Sum the partial sums of FC * 4 columns over the P rows in a fixed order: FR row lanes
        each add every FR-th row, then a tree over the row lanes."""
        num_partials = mDgPart.shape[0]
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        # Wait for the partial sums of the main kernel.
        if cutlass.const_expr(self.CLUSTER_LAUNCH):
            cute.arch.griddepcontrol_wait()
        fc = tidx % self.FC
        fr = tidx // self.FC
        width = 4 * self.FC
        col = bidx * width + fc * 4
        in_row = True
        if cutlass.const_expr(self.FINAL_PRED):
            in_row = col < Int32(self.cfg.N)

        parts = [mDgPart, mDbPart] if cutlass.const_expr(self.LN) else [mDgPart]
        outs = [mDgamma, mDbeta] if cutlass.const_expr(self.LN) else [mDgamma]

        @cute.struct
        class SharedStorage:  # pylint: disable=missing-class-docstring
            red: cute.struct.Align[
                cute.struct.MemRange[Float32, self.STATS * FINAL_THREADS * 4], 16
            ]

        storage = SmemAllocator().allocate(SharedStorage)
        sRed = storage.red.get_tensor(
            cute.make_layout((self.STATS, self.FR, width), stride=(self.FR * width, width, 1))
        )

        accs = []
        for s in cutlass.range_constexpr(self.STATS):
            acc = cute.make_rmem_tensor(cute.make_layout((2,)), dtype=Int64)
            acc.fill(0)
            accs.append(acc)
        if in_row:
            for p in cutlass.range(fr, num_partials, self.FR, unroll=4):
                for s in cutlass.range_constexpr(self.STATS):
                    frag = cute.make_rmem_tensor(cute.make_layout((1, 4)), dtype=Float32)
                    cute.autovec_copy(cute.local_tile(parts[s], (1, 4), (p, col // 4)), frag)
                    accs[s][0] = add_f32x2(accs[s][0], pack_f32x2(frag[0, 0], frag[0, 1]))
                    accs[s][1] = add_f32x2(accs[s][1], pack_f32x2(frag[0, 2], frag[0, 3]))

        # Tree over the row lanes.
        for s in cutlass.range_constexpr(self.STATS):
            for h in cutlass.range_constexpr(2):
                lo, hi = unpack_f32x2(accs[s][h])
                sRed[s, fr, fc * 4 + 2 * h] = lo
                sRed[s, fr, fc * 4 + 2 * h + 1] = hi
        half = self.FR // 2
        while half >= 1:
            cute.arch.sync_threads()
            if fr < half:
                for s in cutlass.range_constexpr(self.STATS):
                    for e in cutlass.range_constexpr(4):
                        v = sRed[s, fr, fc * 4 + e] + sRed[s, fr + half, fc * 4 + e]
                        sRed[s, fr, fc * 4 + e] = v
            half //= 2
        if fr == 0:
            if in_row:
                for s in cutlass.range_constexpr(self.STATS):
                    pairs = [
                        pack_f32x2(sRed[s, 0, fc * 4 + 2 * h], sRed[s, 0, fc * 4 + 2 * h + 1])
                        for h in range(2)
                    ]
                    self._store_final(pairs, outs[s], col)

    @cute.jit
    def _store_final(self, pairs, mOut: cute.Tensor, col):
        """Round 2 FP32 pairs of dgamma or dbeta to the weight type and store them at column col,
        in pieces of up to 4 elements, but not past N (as 32-bit words, see _store_dx)."""
        dtype = self.cfg.WTYPE
        epw = 2 if self.cfg.WSIZE == 2 else 1  # elements per word
        words = cute.make_rmem_tensor(cute.make_layout((4 // epw,)), dtype=Uint32)
        for h in cutlass.range_constexpr(2):
            if cutlass.const_expr(epw == 2):
                words[h] = narrow_x2(pairs[h], dtype is cutlass.BFloat16)
            else:
                lo, hi = unpack_f32x2(pairs[h])
                words[2 * h] = lo.bitcast(Uint32)
                words[2 * h + 1] = hi.bitcast(Uint32)
        b = self.FINAL_PIECE
        if cutlass.const_expr(b < epw):
            vals = cute.make_tensor(
                cute.recast_ptr(words.iterator, dtype=dtype), cute.make_layout((4,))
            )
            for e in cutlass.range_constexpr(4):
                if col + e < Int32(self.cfg.N):
                    mOut[col + e] = vals[e]
        else:
            view = cute.make_tensor(
                cute.recast_ptr(mOut.iterator, dtype=Uint32),
                cute.make_layout((self.cfg.N // epw,)),
            )
            pw = b // epw  # words per piece
            for q in cutlass.range_constexpr(4 // b):
                src = cute.local_tile(words, (pw,), (q,))
                dst = cute.local_tile(view, (pw,), (col // b + q,))
                if cutlass.const_expr(self.FINAL_PRED or self.SPLIT_VEC):
                    if col + q * b < Int32(self.cfg.N):
                        cute.autovec_copy(src, dst)
                else:
                    cute.autovec_copy(src, dst)


# Launch codes (see NormBwdKernel.launch_code) of the registered kernels, by registry name.
_LAUNCH_CODES = {}


def compile_norm_bwd(kernel_obj: NormBwdKernel, with_partials: bool = True, row_tiles: int = 0):
    """Compile the kernel with symbolic row and partial-sum counts; returns the TVM-FFI
    callable."""
    cfg = kernel_obj.cfg
    logger.debug("Compiling CuTeDSL normalization backward kernel: %s", kernel_obj)
    sym_m = cute.sym_int32()
    sym_p = cute.sym_int32()
    n = cfg.N
    # Alignment of the tensors in bytes, which the dispatcher guarantees.
    ialign = min(16, cfg.ALIGN * cfg.ISIZE)
    walign = min(16, cfg.ALIGN * cfg.WSIZE)
    dzalign = min(16, cfg.ALIGN * cfg.DZSIZE)
    addalign = min(16, cfg.ALIGN * cfg.ADDSIZE)

    fake = fake_tensor
    ln = cfg.IS_LAYERNORM
    np_ = kernel_obj.NP
    dg_partials = db_partials = None
    if row_tiles:
        dg_partials = fake(Float32, (sym_m, row_tiles, 2 if ln else 1), 16)
    elif with_partials:
        dg_partials = fake(Float32, (sym_p, np_), 16)
        db_partials = fake(Float32, (sym_p, np_), 16) if ln else None
    return cute.compile(
        kernel_obj,
        fake(cfg.DZTYPE, (sym_m, n), dzalign),  # dz
        fake(cfg.ITYPE, (sym_m, n), ialign),  # x
        fake(Float32, (sym_m,), 4) if ln else None,  # mu
        fake(Float32, (sym_m,), 4),  # rsigma
        fake(cfg.WTYPE, (n,), walign),  # gamma
        fake(cfg.ADDTYPE, (sym_m, n), addalign) if cfg.WITH_ADD else None,  # add
        fake(cfg.ITYPE, (sym_m, n), ialign),  # dx
        fake(cfg.WTYPE, (n,), walign),  # dgamma
        fake(cfg.WTYPE, (n,), walign) if ln else None,  # dbeta
        dg_partials,  # row or dgamma partial sums
        db_partials,  # dbeta partial sums
        cute.runtime.make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def get_norm_bwd_function(
    fn_name: str,
    norm: str,
    itype: str,
    wtype: str,
    zero_centered_gamma: bool,
    gamma_in_weight_dtype: bool,
    with_add: bool,
    cols: int,
    align: int,
    smem_limit: int = SMEM_LIMIT,
    dztype: Optional[str] = None,
    addtype: Optional[str] = None,
    short_grid: bool = False,
    global_partials: bool = False,
) -> int:
    """Register the backward kernel under fn_name. Zero indicates an unsupported configuration.

    The launch code packs CTAs per SM at bit 0, CTAs per cluster at bit 8, rows per CTA
    at bit 16 and row-partial tiles at bit 32. Bit 40 marks a shared-memory pipeline.
    """
    try:
        if fn_name in _LAUNCH_CODES and tvm_ffi.get_global_func(fn_name, allow_missing=True):
            return _LAUNCH_CODES[fn_name]
        major, minor = device_compute_capability()
        try:
            cfg = NormBwdConfig(
                norm,
                itype,
                wtype,
                zero_centered_gamma,
                with_add,
                int(cols),
                gamma_in_weight_dtype=gamma_in_weight_dtype,
                align=int(align),
                dztype=dztype,
                addtype=addtype,
            )
            # The architecture of the current device, which the dispatcher's registry key
            # (fn_name) includes.
            row_tiles = 0
            if global_partials:
                from .norm_bwd_wide import TwoGridNormBwdKernel

                kernel_obj = TwoGridNormBwdKernel(cfg, smem_limit=int(smem_limit))
                row_tiles = kernel_obj.ROW_TILES
            elif short_grid:
                from .norm_bwd_wide import SplitGradientsNormBwdKernel

                kernel_obj = SplitGradientsNormBwdKernel(cfg, smem_limit=int(smem_limit))
            else:
                kernel_obj = NormBwdKernel(
                    cfg, smem_limit=int(smem_limit), sm_arch=10 * major + minor
                )
        except ValueError as e:
            logger.warning("CuTeDSL normalization does not support this configuration: %s", e)
            return 0
        register_compiled(
            fn_name,
            compile_norm_bwd(kernel_obj, with_partials=not short_grid, row_tiles=row_tiles),
        )
        _LAUNCH_CODES[fn_name] = (
            kernel_obj.launch_code() | (row_tiles << 32) | (int(kernel_obj.PIPELINE) << 40)
        )
        return _LAUNCH_CODES[fn_name]
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error("CuTeDSL normalization kernel compilation failed, falling back: %s", e)
        return 0
