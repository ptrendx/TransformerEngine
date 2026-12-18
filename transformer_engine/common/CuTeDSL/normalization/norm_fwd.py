# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""CuTeDSL forward kernels for LayerNorm and RMSNorm.

The register kernel keeps each input tile live through the statistics reduction and affine
transform. Column-wise MXFP8 needs 32 rows for a block scale and can stage them in shared
memory or read them twice. Split MXFP8 output reuses the inverse RMS from the rowwise pass.
Current-scaled FP8 and two-level NVFP4 use a second pass after the global amax is available.
"""

import logging
import math
from enum import IntEnum
from typing import Optional

import cutlass
from cutlass import cute
from cutlass import Float32, Int32
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module
from packaging.version import Version
import tvm_ffi

from transformer_engine.common.CuTeDSL.utils import (
    device_compute_capability,
)
from transformer_engine.common.CuTeDSL.cast.mxfp8.quantize_mxfp8_common import (
    derive_swizzled_scale_layout,
)
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_common import (
    VEC,
    WARP,
    MXFP8_BLOCK,
    FP8E4M3_MAX,
    INPUT_BYTES_PER_THREAD,
    MAX_CLUSTER_SIZE,
    WIDE_THREADS,
    NormFwdConfig,
    NormFwdLayout,
    NormFwdTile,
    choose_tile,
    FEW_ROWS_TILE_SM_FRACTION,
    few_rows_tile,
    SM107_TUNED_FROM_ARCH,
    FEW_ROWS_CTAS_PER_SM,
    prefetch_params,
    _is_large_n_arch,
    choose_layout,
    fake_tensor,
    register_compiled,
    tile_shared_memory_bytes,
)
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_blocks import NormFwdBlocks
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_register import NormFwdRegisterKernel
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_mxfp8_stream import (
    NormFwdMxfp8StreamKernel,
)
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_mxfp8_tile import (
    NormFwdMxfp8TileKernel,
)
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_scalar import (
    NormFwdScalarKernel,
)
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_two_pass import NormFwdTwoPassKernel

logger = logging.getLogger("transformer_engine.cutedsl.normalization")
_LAUNCH_CODES = {}


# The layout selected by normalization/backend_selection.h, passed through TVM-FFI.
class NormFwdVariant(IntEnum):
    """Forward layouts selected by the common dispatcher."""

    DEFAULT = 0
    VECTOR4 = 1
    VECTOR8 = 2
    PREFETCH8 = 3
    TMA4 = 4
    TMA8 = 5
    EIGHT_WARP_ROW = 6
    INDEPENDENT_WARP_ROWS = 7
    SCALAR = 8
    MXFP8_SPLIT = 9


def _supports_staged_gamma(sm_arch: Optional[int]) -> bool:
    if sm_arch != 107:
        return sm_arch in (100, 103)
    # CuTeDSL's CUDA_VERSION omits the compiler build number.
    compiler_version = getattr(cutlass, "_get_cuda_version", None)
    return compiler_version is not None and Version(compiler_version()) >= Version("13.5.79")


def _narrow_layout(cfg: NormFwdConfig, sm_arch: Optional[int], layout: NormFwdLayout):
    """Choose independent warp rows for CTAs that process narrow rows."""
    if sm_arch not in (100, 107) or cfg.ROW_LOOP:
        return None
    fp8_current = (
        cfg.FMT == "fp8_current"
        and cfg.OTYPE is cutlass.Float8E4M3FN
        and (256 if sm_arch == 100 else 384) <= cfg.N <= 1024
    )
    nvfp4 = (
        cfg.FMT == "nvfp4"
        and sm_arch == 107
        and not cfg.IS_LAYERNORM
        and cfg.N <= 1024
        and cfg.N % 128 == 0
    )
    if (
        (fp8_current or nvfp4)
        and cfg.ITYPE is cfg.WTYPE is cutlass.BFloat16
        and (sm_arch == 100 or not cfg.ZERO_CENTERED_GAMMA)
    ):
        rows_per_warp = 4 if cfg.N <= 512 else 2
        row_warps = 8 if cfg.N == 256 or (cfg.N == 1024 and not cfg.IS_LAYERNORM) else 4
        return NormFwdLayout(layout.tr, rows_per_warp // layout.tr, 1, 1), row_warps
    if sm_arch == 107 and (
        cfg.ZERO_CENTERED_GAMMA
        or cfg.ITYPE is not cutlass.BFloat16
        or not (384 <= cfg.N <= 640 or 1280 <= cfg.N <= 1408)
    ):
        return None
    if cfg.FMT != "high_precision" or cfg.WITH_AMAX:
        return None
    if (
        cfg.ITYPE not in (cutlass.BFloat16, Float32)
        or cfg.WTYPE is not cutlass.BFloat16
        or cfg.OTYPE is not cutlass.BFloat16
    ):
        return None
    # Above 640 columns, a partial 128-column tile can favor the regular layout.
    max_cols = 1024 if cfg.ITYPE is Float32 else 1536
    if not 128 <= cfg.N <= max_cols or (cfg.N > 640 and cfg.N % 128):
        return None
    return _narrow_hp_layout(cfg)


def _narrow_hp_layout(cfg: NormFwdConfig):
    row_lanes = 2 if math.ceil(cfg.N / 128) % 2 else 1
    # More rows per thread reuse gamma and beta for narrow inputs. Keep fewer rows in
    # registers as their width grows.
    if cfg.N <= 256:
        rpt = 4
    elif cfg.N <= (1024 if cfg.IS_LAYERNORM else 768):
        rpt = 2
    else:
        rpt = 1
    return NormFwdLayout(row_lanes, rpt, 1, 1), 4


class NormFwdKernel(
    NormFwdRegisterKernel,
    NormFwdMxfp8StreamKernel,
    NormFwdMxfp8TileKernel,
    NormFwdTwoPassKernel,
    NormFwdBlocks,
):
    """Select and launch a forward kernel for the given configuration and GPU architecture."""

    def __init__(
        self,
        cfg: NormFwdConfig,
        sm_arch: Optional[int] = None,
        layout: Optional[NormFwdLayout] = None,
        tile: Optional[NormFwdTile] = None,
        few_rows: bool = False,
        row_warps: int = 1,
        async_row_sums: bool = False,
    ):
        self.cfg = cfg
        self.sm_arch = sm_arch
        tuning_arch = 100 if sm_arch == 103 else sm_arch
        if sm_arch is not None and sm_arch < 89 and cfg.FMT in ("fp8_delayed", "fp8_current"):
            raise ValueError("tensor-scaled FP8 output requires compute capability 8.9 or newer")
        rubin_hp = (
            sm_arch == 107
            and cfg.FMT == "high_precision"
            and cfg.ITYPE in (cutlass.BFloat16, Float32)
            and cfg.WTYPE is cfg.OTYPE is cutlass.BFloat16
            and not (cfg.WITH_AMAX or cfg.ZERO_CENTERED_GAMMA)
        )
        rubin_prefetch = rubin_hp and (384 <= cfg.N <= 640 or 4096 <= cfg.N <= 8320)
        prefetch_arch = 100 if rubin_prefetch else tuning_arch
        self.LN = cfg.IS_LAYERNORM
        # The register fragments of gamma and beta of the row block being traced, if prefetched
        # (see _prefetch_params).
        self._prefetched = None
        self.ASYNC_ROW_SUMS = async_row_sums
        self.PREFETCH_PARAMS = False
        self.SMALL_N = None
        self.ROW_WARPS = row_warps
        self.IS_BF16 = cfg.ITYPE is cutlass.BFloat16
        self.IS_F32_IN = cfg.ITYPE is Float32
        self.ROW_LOOP = cfg.ROW_LOOP
        self.CLUSTER_LAUNCH = sm_arch is None or sm_arch >= 90
        self.TUNE_PERSISTENT_GRID = False
        self.column_pass = None
        # Scaling factors are padded to 128 columns (four 32-column blocks) in both layouts.
        self.N_PADDED = math.ceil(cfg.N / 128) * 128
        # RMSNorm reduces the sums of squares scaled by 2^-k, 2^k >= 2N, so that the sum of a row
        # is finite whenever its mean square is. Each thread sums its squares in FP32 and scales
        # its sum; only if that overflows (|x| > 1.8e19 / sqrt(values per thread)) does it sum
        # the scaled squares instead. The scale is a power of two, so the result is that of the
        # plain sum unless a thread's scaled sum is subnormal (rows of values below about 2^-55,
        # whose rsigma epsilon decides) or the plain sum overflows.
        self.SSQ_SCALE = 2.0 ** -(math.ceil(math.log2(cfg.N)) + 1)
        self.FP8_MAX = FP8E4M3_MAX if cfg.OTYPE is cutlass.Float8E4M3FN else 57344.0
        self.MAX_NORM_RCP = 1.0 / self.FP8_MAX
        # Formats computed by two kernels: statistics and amax, then normalization and
        # quantization with a scale from the global amax.
        self.TWO_PASS = cfg.WITH_AMAX and cfg.FMT in ("nvfp4", "fp8_current")
        # CTAs per SM the kernels are compiled for (0: no bound, the compiler's choice).
        self.MIN_CTAS_PER_SM = 0
        self.GAMMA_CTAS = 0
        default_tile = layout is None and tile is None
        if default_tile:
            tile = choose_tile(cfg.FMT, cfg.COLWISE, cfg.N, tuning_arch, cfg.NORM, cfg.INPUT_BYTES)
        # TILE: MXFP8 with column-wise data from a 32-row block held in shared memory (see
        # mxfp8_tile_kernel), with the decomposition `tile`.
        self.TILE = tile is not None
        if self.TILE:
            self._init_tile(tile)
            self.INTERLEAVE_TILES = self._interleave_tiles()
            # FEW_ROWS: the default tile (without reserved SMs) is also compiled with the
            # decomposition of few_rows_tile, which __call__ launches for grids of at most one CTA
            # per FEW_ROWS_TILE_SM_FRACTION available SMs.
            self.FEW_ROWS = None
            few = few_rows_tile(tile) if default_tile and not cfg.ROW_LOOP else None
            if few is not None:
                try:
                    self.FEW_ROWS = NormFwdKernel(cfg, sm_arch, tile=few, few_rows=True)
                except ValueError:
                    self.FEW_ROWS = None
            return
        default_layout = layout is None
        layout_min_ctas = 0
        if default_layout:
            layout_arch = 100 if rubin_hp and cfg.ROW_LOOP and 7168 < cfg.N <= 8192 else tuning_arch
            layout, layout_min_ctas = choose_layout(
                cfg.FMT, cfg.COLWISE, cfg.N, cfg.NORM, layout_arch, cfg.INPUT_BYTES
            )
        tr, rpt, w, k = layout
        if not self.CLUSTER_LAUNCH and k != 1:
            raise ValueError(f"hidden size {cfg.N} requires a thread block cluster")
        self.TR, self.RPT, self.W, self.K = tr, rpt, w, k
        # These kernels mask a partial row block in the same launch as the full blocks.
        self.SINGLE_GRID = (
            tuning_arch in (100, 107)
            and k == 1
            and not cfg.ROW_LOOP
            and (
                (
                    cfg.FMT == "high_precision"
                    and not cfg.WITH_AMAX
                    and cfg.ITYPE is cfg.WTYPE is cfg.OTYPE is cutlass.BFloat16
                )
                or (cfg.FMT in ("fp8_current", "nvfp4") and row_warps > 1)
            )
        )
        if row_warps != 1 and (w != 1 or k != 1):
            raise ValueError("independent warp rows require one warp and one CTA per row group")
        self.TCL = WARP // tr
        self.ROWS = tr * rpt * row_warps
        self.THREADS = w * WARP * row_warps
        self.ITER_COLS = VEC * self.TCL  # columns of a warp iteration
        self.ITERS = math.ceil(cfg.N / self.ITER_COLS)  # warp iterations of a row
        self.CPT = math.ceil(self.ITERS / (w * k))  # iterations (vectors) per thread and row
        self.CTA_ITERS = self.CPT * w
        # IDLE: the layout leaves the last iterations of a row idle (whole warp iterations).
        # TAIL: the last iteration of a row is only partly within the row (N is not a multiple of
        # the iteration), so the vectors of some lanes are past the row. PARTIAL: either, so
        # that some of a thread's vectors are not in the row.
        self.IDLE = self.CTA_ITERS * k != self.ITERS
        self.TAIL = cfg.N % self.ITER_COLS != 0
        self.PARTIAL = self.IDLE or self.TAIL
        self.COLS_PER_ITER = self.ITER_COLS * w  # columns of one iteration of a CTA
        self.CTA_COLS = self.CTA_ITERS * self.ITER_COLS
        complete_row = self.ROWS == 1 and not self.PARTIAL and w == 8 and k in (4, 8)
        if async_row_sums and (cfg.FMT != "fp8_delayed" or cfg.ROW_LOOP or not complete_row):
            raise ValueError("asynchronous row sums require complete one-row tiles")
        if cfg.FMT == "mxfp8" and cfg.COLWISE and self.ROWS != MXFP8_BLOCK:
            raise ValueError("column-wise MXFP8 needs 32 rows per CTA")
        if self.TCL % 4 != 0:
            raise ValueError("a 32-column MXFP8 block must stay within a warp")
        if k > 16:
            raise ValueError(f"cluster of {k} CTAs is too large")
        # Column-wise MXFP8 streams the 32-row block twice (statistics, then quantization)
        # instead of keeping it in registers; the second read hits L2.
        self.STREAM = cfg.FMT == "mxfp8" and cfg.COLWISE
        # Lanes whose vectors may lie past the row need column masks: those of the last iteration
        # (TAIL), and in the streaming kernel, which does not skip idle iterations, those of idle
        # iterations too.
        self.COL_MASK = self.TAIL or (self.STREAM and self.IDLE)
        # With GEMM-swizzled MXFP8 scales, the padding of the scaling factors (to 128 rows and
        # 128 columns) is written as zero, like TE's quantization does: the grid covers the
        # padding rows, and the padding columns are within the iterations of a row.
        self.ZERO_PADDING = cfg.FMT == "mxfp8" and cfg.SWIZZLED
        use_row_tile = (
            cfg.FMT == "mxfp8"
            and (cfg.SWIZZLED or (tuning_arch == 107 and cfg.N >= 4096))
            and not (self.LN or self.STREAM or cfg.ROW_LOOP or cfg.ZERO_CENTERED_GAMMA)
            and cfg.ITYPE is cfg.WTYPE is cutlass.BFloat16
            and cfg.OTYPE is cutlass.Float8E4M3FN
            and tuning_arch in (100, 107)
            and 2048 <= cfg.N <= 8192
            and k == 1
        )
        swizzled_row_tile = use_row_tile and cfg.SWIZZLED
        compact_row_pair = use_row_tile and not cfg.SWIZZLED and rpt == 2
        self.MXFP8_ROW_TILE = swizzled_row_tile or compact_row_pair
        # Compact scales need no padding stores. Mask an odd final row in the same grid.
        if compact_row_pair:
            self.SINGLE_GRID = True
        if self.ZERO_PADDING and self.ITERS * self.ITER_COLS < self.N_PADDED:
            raise ValueError(f"layout {layout} does not cover the padded scaling factors")
        # Unroll factors of the two passes of the streaming kernel.
        self.UNROLL_A, self.UNROLL_B = 4, 1
        input_fragment_bytes = self.RPT * self.CPT * VEC * cfg.INPUT_BYTES
        if input_fragment_bytes > 2 * INPUT_BYTES_PER_THREAD and not self.STREAM:
            raise ValueError(f"{input_fragment_bytes} input bytes per thread is too many")
        # Persistent CTAs loop over row blocks within the available SM budget.
        self.CTAS_PER_SM = max(1, min(16, 65536 // (self.THREADS * (256 if self.STREAM else 128))))
        # From sm_107 on, the register kernel of FP8 output with delayed scaling of long rows,
        # in the grid of one row block per CTA, bounds the registers so that 2 or 3 CTAs fit per SM.
        if (
            tuning_arch is not None
            and tuning_arch >= SM107_TUNED_FROM_ARCH
            and cfg.FMT == "fp8_delayed"
            and not self.STREAM
            and not async_row_sums
            and cfg.N > 12288
        ):
            self.MIN_CTAS_PER_SM = 2 if input_fragment_bytes > INPUT_BYTES_PER_THREAD // 2 else 3
            self.MIN_CTAS_PER_SM = min(self.MIN_CTAS_PER_SM, 2048 // self.THREADS)
        if layout_min_ctas:
            self.MIN_CTAS_PER_SM = min(layout_min_ctas, 2048 // self.THREADS)
        # WIDE: the register kernel of long rows can compile a layout with more threads per
        # row, which __call__ launches for few rows (see WIDE_THREADS). Most of these layouts
        # use 2 to 4 times as many CTAs per cluster, choosing the fewest idle iterations and
        # then the most CTAs.
        self.WIDE = None
        use_wider_rms_cta = (
            default_layout
            and not (cfg.ROW_LOOP or cfg.WITH_AMAX)
            and (tuning_arch, cfg.FMT, cfg.NORM, cfg.N) == (100, "high_precision", "rmsnorm", 65536)
            and cfg.ITYPE in (cutlass.BFloat16, Float32)
            and cfg.WTYPE is cfg.OTYPE is cutlass.BFloat16
        )
        if use_wider_rms_cta:
            # With a short grid, split each row across more threads without adding cluster
            # CTAs. This halves the live input fragment from 64 to 32 elements per thread.
            self.WIDE = NormFwdKernel(cfg, sm_arch, NormFwdLayout(tr, rpt, 2 * w, k), few_rows=True)
        elif (
            default_layout
            and _is_large_n_arch(tuning_arch, cfg.FMT, cfg.N)
            and 8192 < cfg.N <= 65536
            and not cfg.COLWISE
            and not cfg.ROW_LOOP
            and cfg.FMT in ("high_precision", "fp8_delayed", "mxfp8")
            and 2 * k <= MAX_CLUSTER_SIZE
        ):
            k_wide = min(
                range(2 * k, min(MAX_CLUSTER_SIZE, 4 * k) + 1),
                key=lambda kw: (math.ceil(self.ITERS / (w * kw)) * w * kw - self.ITERS, -kw),
            )
            self.WIDE = NormFwdKernel(
                cfg, sm_arch, NormFwdLayout(tr, rpt, w, k_wide), few_rows=True
            )
            self.WIDE.MIN_CTAS_PER_SM = self.MIN_CTAS_PER_SM
        # The kernels launched for few rows (WIDE, FEW_ROWS) prefetch gamma and beta.
        self.PREFETCH_PARAMS = few_rows and prefetch_params(prefetch_arch, self)
        if (
            swizzled_row_tile
            and (self.TR, self.RPT) == (1, 2)
            and not (few_rows or self.PARTIAL)
            and self.CPT <= 5
            and _supports_staged_gamma(sm_arch)
        ):
            # Two vectors per thread per row leave room for more resident CTAs.
            if self.CPT == 2:
                self.GAMMA_CTAS = max(8, 40 // w)
            else:
                target_warps = 36 if self.CPT == 3 or w == 7 else 32
                self.GAMMA_CTAS = target_warps // w
        # FEW_ROWS: where gamma and beta would be prefetched and there is no WIDE kernel, the
        # same layout is also compiled with the prefetch, which __call__ launches for grids of at
        # most FEW_ROWS_CTAS_PER_SM CTAs per available SM.
        self.FEW_ROWS = None
        if default_layout and self.WIDE is None and not (few_rows or cfg.ROW_LOOP):
            few_rows_layout = layout
            if rubin_hp and 7168 < cfg.N <= 8192:
                # Use more warps per row so prefetching the affine parameters fits in registers.
                few_rows_layout, _ = choose_layout(
                    cfg.FMT, cfg.COLWISE, cfg.N, cfg.NORM, 100, cfg.INPUT_BYTES
                )
            if few_rows_layout != layout or prefetch_params(prefetch_arch, self):
                self.FEW_ROWS = NormFwdKernel(cfg, sm_arch, few_rows_layout, few_rows=True)
                self.FEW_ROWS.MIN_CTAS_PER_SM = self.MIN_CTAS_PER_SM

        if default_layout and (small_n := _narrow_layout(cfg, tuning_arch, layout)) is not None:
            small_layout, row_warps = small_n
            # Partial column iterations of ordinary normalization need more rows to pay off.
            self.SMALL_N_MIN_ROWS = (
                16384
                if not self.TWO_PASS and cfg.N > 384 and cfg.N % 128
                else (8192 if sm_arch == 107 and cfg.N >= 1280 else 4096)
            )
            self.SMALL_N = NormFwdKernel(cfg, sm_arch, layout=small_layout, row_warps=row_warps)
        elif default_layout and rubin_hp and self.IS_BF16 and not (self.LN or cfg.ROW_LOOP):
            self.SMALL_N_MIN_ROWS = 2048
            # Pair rows to reuse gamma. For nearby widths where a pair would cost
            # too many registers, use four warps on one row.
            if self.ROWS == 1 and cfg.N % 256 == 0 and 4352 <= cfg.N <= 6144:
                self.SMALL_N = NormFwdKernel(cfg, sm_arch, layout._replace(rpt=2))
            elif 6528 <= cfg.N <= 7296 and cfg.N % 128 == 0:
                self.SMALL_N = NormFwdKernel(cfg, sm_arch, NormFwdLayout(1, 1, 4, 1))
                # Four warps need a larger grid to beat an eight-warp single-row CTA.
                if self.ROWS == 1 and w == 8:
                    self.SMALL_N_MIN_ROWS = 8192
        elif default_layout and use_row_tile:
            # Two rows per thread amortize gamma loads and scale addressing on large grids.
            wide_blackwell = tuning_arch == 100 and cfg.N > 4096
            if self.ROWS == 1 or (wide_blackwell and tr == 2 and w == 8):
                if tuning_arch == 107:
                    self.SMALL_N_MIN_ROWS = 2048
                    # Six warps divide 30 iterations evenly, keeping five vectors per
                    # thread per row instead of eight.
                    if self.ITERS == 30:
                        w = 6
                else:
                    self.SMALL_N_MIN_ROWS = 5120 if wide_blackwell else 8192
                self.SMALL_N = NormFwdKernel(cfg, sm_arch, NormFwdLayout(1, 2, w, k))
        self.TUNE_PERSISTENT_GRID = self.tunes_persistent_grid(tuning_arch)
        self.INTERLEAVE_TILES = self._interleave_tiles()

    def _interleave_tiles(self):
        """Number of 128-row scale tiles to visit concurrently on Rubin."""
        cfg = self.cfg
        if self.sm_arch != 107 or not self.ZERO_PADDING or self.STREAM:
            return 0
        if (
            cfg.ZERO_CENTERED_GAMMA
            or cfg.ITYPE not in (cutlass.BFloat16, Float32)
            or cfg.WTYPE is not cutlass.BFloat16
            or cfg.OTYPE is not cutlass.Float8E4M3FN
        ):
            return 0
        if self.TILE:
            return 32 if self.IS_BF16 and not (self.LN or self.ROW_LOOP) and cfg.N >= 4096 else 0
        if self.K != 1 or cfg.N < 3072:
            return 0
        # CTAs 32 rows apart update the same scale sector. Separate these
        # stores by 1024 CTA indices for both single rows and RMSNorm pairs.
        if self.ROWS == 1:
            return 32
        return 64 if self.ROWS == 2 and not self.LN else 0

    def _init_tile(self, tile: NormFwdTile):
        """The attributes of the shared-memory kernel (see mxfp8_tile_kernel)."""
        cfg = self.cfg
        cols, w, k = tile
        self.TILE_LAYOUT = tile
        self.W, self.K = w, k
        self.THREADS = w * WARP
        self.ROWS = MXFP8_BLOCK
        self.TR = 1  # the row-wise block amax is exchanged between neighbouring lanes
        self.CTA_COLS = cols
        # Loading (phase 1): each warp reads ROWS_PER_WARP whole rows of the CTA's columns, each
        # lane VECS_PER_LANE vectors of a row, 32 vectors apart.
        self.ROWS_PER_WARP = self.ROWS // w
        self.VECS_PER_ROW = cols // VEC
        self.VECS_PER_LANE = self.VECS_PER_ROW // WARP
        if self.ROWS_PER_WARP * self.VECS_PER_LANE * VEC * cfg.INPUT_BYTES > INPUT_BYTES_PER_THREAD:
            raise ValueError(f"tile {tile} loads too many input bytes per thread")
        # Quantization (phase 2): one thread per vector column and row group.
        # Combine the column amaxes across groups in shared memory or within a warp.
        if self.THREADS % self.VECS_PER_ROW != 0:
            raise ValueError(f"tile {tile} has fewer threads than vectors in a row")
        self.GROUPS = self.THREADS // self.VECS_PER_ROW
        if self.ROWS % self.GROUPS != 0:
            raise ValueError(f"invalid tile {tile}")
        self.ROWS_PER_GROUP = self.ROWS // self.GROUPS
        if cols * k < self.N_PADDED:
            raise ValueError(f"tile {tile} does not cover the padded scaling factors")
        # The attributes the helpers shared with the other kernels read: one iteration of 128
        # columns per CTA_ITERS, vectors past the row masked.
        self.ITER_COLS = 128
        self.CTA_ITERS = cols // 128
        self.ITERS = self.CTA_ITERS * k
        self.CPT = self.RPT = 0
        self.TCL = WARP
        self.COLS_PER_ITER = 0
        self.IDLE = False
        self.TAIL = cols * k != cfg.N
        self.WARP_STATS = self.sm_arch == 107 and not self.LN and k > 1
        # Smaller tiles can lose occupancy when X stays live across the row reductions.
        self.OVERLAP_TILE_STORES = self.WARP_STATS and cols == 1024
        # Two half-warps can cover both row groups of a full dual MXFP8 tile.
        self.WARP_AMAX = (
            self.OVERLAP_TILE_STORES
            and w == 8
            and 4 <= k <= 8
            and self.IS_BF16
            and cfg.WTYPE is cutlass.BFloat16
            and cfg.OTYPE is cutlass.Float8E4M3FN
            and cfg.ROWWISE
            and cfg.COLWISE
            and not (self.TAIL or self.ROW_LOOP or cfg.ZERO_CENTERED_GAMMA or cfg.WITH_AMAX)
        )
        self.PARTIAL = self.TAIL
        self.COL_MASK = self.TAIL
        self.STREAM = False
        self.ZERO_PADDING = cfg.SWIZZLED
        self.SMEM_BYTES = tile_shared_memory_bytes(cols, w, cfg.INPUT_BYTES)
        # Per SM: 64K registers (128 per thread at most) and 228 KiB of shared memory (1 KiB of
        # it reserved per CTA).
        self.CTAS_PER_SM = max(
            1,
            min(16, 65536 // (self.THREADS * 128), (228 * 1024) // (self.SMEM_BYTES + 1024)),
        )

    def tunes_persistent_grid(self, sm_arch):
        """Whether the standalone layout and dtypes have been qualified for occupancy tuning."""
        cfg = self.cfg
        supports_occupancy = sm_arch == 100 or (sm_arch == 107 and cfg.FMT == "high_precision")
        if (
            not supports_occupancy
            or not cfg.ROW_LOOP
            or (self.K, self.ROW_WARPS) != (1, 1)
            or cfg.WTYPE is not cutlass.BFloat16
            or cfg.ZERO_CENTERED_GAMMA
        ):
            return False
        if cfg.FMT == "high_precision":
            return (
                cfg.ITYPE in (cutlass.BFloat16, Float32)
                and cfg.OTYPE is cutlass.BFloat16
                and not cfg.WITH_AMAX
            )
        if cfg.ITYPE is not cutlass.BFloat16 or cfg.COLWISE or (cfg.SWIZZLED and self.LN):
            return False
        return cfg.FMT == "nvfp4" or cfg.OTYPE is cutlass.Float8E4M3FN

    def __str__(self):
        if self.TILE:
            return (
                f"{self.cfg} tile(cols={self.CTA_COLS}, W={self.W}, K={self.K}, "
                f"GROUPS={self.GROUPS}, THREADS={self.THREADS}, TAIL={self.TAIL}, "
                f"ROW_LOOP={self.ROW_LOOP}, SMEM={self.SMEM_BYTES}"
                + (f", FEW_ROWS={self.FEW_ROWS.TILE_LAYOUT}" if self.FEW_ROWS is not None else "")
                + ")"
            )
        return (
            f"{self.cfg} layout(TR={self.TR}, RPT={self.RPT}, W={self.W}, K={self.K}, "
            f"CPT={self.CPT}, ROWS={self.ROWS}, THREADS={self.THREADS}, STREAM={self.STREAM}, "
            f"IDLE={self.IDLE}, TAIL={self.TAIL}, ROW_LOOP={self.ROW_LOOP}, "
            f"UNROLL={self.UNROLL_A},{self.UNROLL_B}"
            + (f", MIN_CTAS_PER_SM={self.MIN_CTAS_PER_SM}" if self.MIN_CTAS_PER_SM else "")
            + (f", K_WIDE={self.WIDE.K}" if self.WIDE is not None else "")
            + (", PREFETCH" if self.PREFETCH_PARAMS else "")
            + (", split MXFP8" if self.column_pass is not None else "")
            + (", FEW_ROWS" if self.FEW_ROWS is not None else "")
            + (f", ROW_WARPS={self.ROW_WARPS}" if self.ROW_WARPS > 1 else "")
            + (", asynchronous row sums" if self.ASYNC_ROW_SUMS else "")
            + (f", SMALL_N=({self.SMALL_N})" if self.SMALL_N is not None else "")
            + ")"
        )

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mGamma: cute.Tensor,
        mBeta: Optional[cute.Tensor],
        mZRow: Optional[cute.Tensor],
        mSRow: Optional[cute.Tensor],
        mZCol: Optional[cute.Tensor],
        mSCol: Optional[cute.Tensor],
        mMu: Optional[cute.Tensor],
        mRsigma: cute.Tensor,
        mAmax: Optional[cute.Tensor],
        epsilon: Float32,
        sm_count: Int32,
        stats_ctas_per_sm: Int32,
        quantize_ctas_per_sm: Int32,
        stream: CUstream,
    ):
        """Launch the kernels; sm_count is the number of SMs available (multiprocessorCount),
        which bounds the grid with ROW_LOOP and decides whether the kernels for few rows (WIDE,
        FEW_ROWS) run."""
        M = mX.shape[0]
        if cutlass.const_expr(self.cfg.FMT == "mxfp8" and self.cfg.SWIZZLED):
            mSRow, mSCol = derive_swizzled_scale_layout(
                M, self.cfg.N, self.cfg.ROWWISE, self.cfg.COLWISE, mSRow, mSCol
            )
        # Row blocks along x (no 65535 limit), the CTAs of a cluster along y.
        num_blocks = self._num_blocks(M)
        col = (None, None) if cutlass.const_expr(self.column_pass is not None) else (mZCol, mSCol)
        tensors = (mX, mGamma, mBeta, mZRow, mSRow, *col, mMu, mRsigma, mAmax, epsilon)
        if cutlass.const_expr(self.ROW_LOOP):
            # Each CTA loops over row blocks and masks the final partial block.
            grid_x = self._persistent_grid(num_blocks, sm_count, stats_ctas_per_sm)
            self._launch(tensors, stream, grid_x, Int32(0), True, False)
            if cutlass.const_expr(self.TWO_PASS):
                grid_x = self._persistent_grid(num_blocks, sm_count, quantize_ctas_per_sm)
                self._launch(tensors, stream, grid_x, Int32(0), True, True)
        elif cutlass.const_expr(self.TILE and self.FEW_ROWS is not None):
            if num_blocks * self.FEW_ROWS.K <= sm_count // FEW_ROWS_TILE_SM_FRACTION:
                self.FEW_ROWS._launch_tile_blocks(tensors, stream, M, num_blocks, sm_count)
            else:
                self._launch_tile_blocks(tensors, stream, M, num_blocks, sm_count)
        elif cutlass.const_expr(self.TILE):
            self._launch_tile_blocks(tensors, stream, M, num_blocks, sm_count)
        elif cutlass.const_expr(self.WIDE is not None):
            # Wider CTAs expose more parallelism per row when the grid underfills the device.
            max_blocks = sm_count * WIDE_THREADS // (self.WIDE.K * self.WIDE.THREADS)
            if cutlass.const_expr(self.WIDE.THREADS > self.THREADS):
                max_blocks = cutlass.min(max_blocks, Int32(64))
            if num_blocks <= max_blocks:
                self.WIDE._launch_blocks(tensors, stream, M, num_blocks)
            else:
                self._launch_blocks(tensors, stream, M, num_blocks)
        elif cutlass.const_expr(self.FEW_ROWS is not None):
            few_blocks = self.FEW_ROWS._num_blocks(M)
            if few_blocks * self.FEW_ROWS.K <= sm_count * FEW_ROWS_CTAS_PER_SM:
                self.FEW_ROWS._launch_blocks(tensors, stream, M, few_blocks)
            else:
                self._launch_many_rows(tensors, stream, M, num_blocks, sm_count)
        else:
            self._launch_many_rows(tensors, stream, M, num_blocks, sm_count)

        if cutlass.const_expr(self.column_pass is not None):
            self.column_pass(mX, mGamma, mZCol, mSCol, mRsigma, stream)

    @cute.jit
    def _persistent_grid(self, num_blocks, sm_count, ctas_per_sm):
        if cutlass.const_expr(not self.TUNE_PERSISTENT_GRID):
            # Independent warps can queue eight CTAs per available SM without forcing all
            # eight to be resident, which would halve the registers available per thread.
            ctas_per_sm = Int32(8 if self.ROW_WARPS > 1 else self.CTAS_PER_SM)
        elif ctas_per_sm <= 0:
            ctas_per_sm = Int32(self.CTAS_PER_SM)
        grid_x = sm_count * ctas_per_sm // self.K
        return cutlass.min(num_blocks, cutlass.max(grid_x, Int32(1)))

    @cute.jit
    def _launch_many_rows(self, tensors, stream, M, num_blocks, sm_count):
        """Use the larger row tile once there are enough rows to fill the grid."""
        if cutlass.const_expr(self.SMALL_N is not None):
            min_rows = Int32(self.SMALL_N_MIN_ROWS)
            if cutlass.const_expr(not self.TWO_PASS):
                min_rows = cutlass.max(min_rows, sm_count * self.SMALL_N.ROWS)
            if M >= min_rows:
                narrow_blocks = self.SMALL_N._num_blocks(M)
                self.SMALL_N._launch_blocks(tensors, stream, M, narrow_blocks)
            else:
                self._launch_blocks(tensors, stream, M, num_blocks)
        else:
            self._launch_blocks(tensors, stream, M, num_blocks)

    @cute.jit
    def _launch_tile_blocks(self, tensors, stream, M, num_blocks, sm_count):
        """Mask the whole grid for sub-wave tiles to avoid a separate tail launch."""
        full_blocks = M // self.ROWS
        if full_blocks < num_blocks and full_blocks * self.K < sm_count:
            self._launch(tensors, stream, num_blocks, Int32(0), True, False)
        else:
            if full_blocks > 0:
                args = (tensors, stream, full_blocks)
                if cutlass.const_expr(self.WARP_AMAX):
                    # Pair loads for at least 48 Mi elements. Compare rows to avoid M*N overflow.
                    if M >= (48 * 2**20 + self.cfg.N - 1) // self.cfg.N:
                        self._launch_full_tiles(*args, True)
                    else:
                        self._launch_full_tiles(*args, False)
                else:
                    self._launch_full_tiles(*args, False)
            if full_blocks < num_blocks:
                self._launch(tensors, stream, num_blocks - full_blocks, full_blocks, True, False)

    @cute.jit
    def _launch_full_tiles(self, tensors, stream, full_blocks, paired: cutlass.Constexpr[bool]):
        # Checking each cluster on the device slows down this kernel.
        # Select the unguarded permutation only for whole groups.
        args = (tensors, stream, full_blocks, Int32(0), False, False)
        if cutlass.const_expr(self.INTERLEAVE_TILES > 0):
            if full_blocks % ((128 // self.ROWS) * self.INTERLEAVE_TILES) == 0:
                self._launch(*args, interleave=True, paired=paired)
            else:
                self._launch(*args, paired=paired)
        else:
            self._launch(*args, paired=paired)

    @cute.jit
    def _launch_blocks(self, tensors, stream, M, num_blocks):
        """Launch the kernels for one row block per CTA, completing each pass before the next."""
        self._launch_pass(tensors, stream, M, num_blocks, False)
        if cutlass.const_expr(self.TWO_PASS):
            self._launch_pass(tensors, stream, M, num_blocks, True)

    @cute.jit
    def _launch_pass(self, tensors, stream, M, num_blocks, second: cutlass.Constexpr[bool]):
        if cutlass.const_expr(self.SINGLE_GRID):
            if M % self.ROWS != 0:
                self._launch(tensors, stream, num_blocks, Int32(0), True, second)
            else:
                self._launch(tensors, stream, num_blocks, Int32(0), False, second)
        else:
            # Keep the row masks in a separate launch for partial and padding blocks.
            full_blocks = M // self.ROWS
            if full_blocks > 0:
                args = (tensors, stream, full_blocks, Int32(0), False, second)
                if cutlass.const_expr(self.sm_arch == 107 and self.GAMMA_CTAS > 0):
                    # On Rubin, larger grids hide the latency of the direct gamma loads.
                    if M <= 16384:
                        self._launch(*args, stage_gamma=True)
                    else:
                        self._launch(*args)
                else:
                    self._launch(*args, stage_gamma=self.GAMMA_CTAS > 0)
            if full_blocks < num_blocks:
                self._launch(tensors, stream, num_blocks - full_blocks, full_blocks, True, second)

    def _launch(
        self,
        tensors,
        stream,
        grid_x,
        first_block,
        masked: bool,
        second: bool,
        stage_gamma: bool = False,
        interleave: bool = False,
        paired: bool = False,
    ):
        """Launch the kernel (the second kernel of a two-pass format if second) for grid_x row
        blocks from first_block, compiled with row masks if masked."""
        mX, mGamma, mBeta, mZRow, mSRow, mZCol, mSCol, mMu, mRsigma, mAmax, epsilon = tensors
        config = {
            "grid": [grid_x, self.K, 1],
            "block": [self.THREADS, 1, 1],
            "stream": stream,
            "min_blocks_per_mp": self.CTAS_PER_SM if self.ROW_LOOP else self.MIN_CTAS_PER_SM,
        }
        # SM107 supports at most 1024 resident threads per SM.
        if stage_gamma and (self.sm_arch != 107 or self.GAMMA_CTAS * self.THREADS <= 1024):
            config["min_blocks_per_mp"] = self.GAMMA_CTAS
        if self.CLUSTER_LAUNCH:
            config["cluster"] = [1, self.K, 1]
        if self.TILE:
            self.mxfp8_tile_kernel(
                mX,
                mGamma,
                mBeta,
                mZRow,
                mSRow,
                mZCol,
                mSCol,
                mMu,
                mRsigma,
                epsilon,
                first_block,
                masked,
                interleave,
                paired,
            ).launch(**config, smem=self.SMEM_BYTES)
        elif self.TWO_PASS and second:
            self.quantize_kernel(
                mX, mGamma, mBeta, mZRow, mSRow, mMu, mRsigma, mAmax, first_block, masked
            ).launch(**config)
        elif self.TWO_PASS:
            self.stats_kernel(
                mX, mGamma, mBeta, mMu, mRsigma, mAmax, epsilon, first_block, masked
            ).launch(**config)
        elif self.STREAM:
            self.mxfp8_stream_kernel(
                mX,
                mGamma,
                mBeta,
                mZRow,
                mSRow,
                mZCol,
                mSCol,
                mMu,
                mRsigma,
                epsilon,
                first_block,
                masked,
            ).launch(**config)
        else:
            self.kernel(
                mX,
                mGamma,
                mBeta,
                mZRow,
                mSRow,
                mZCol,
                mSCol,
                mMu,
                mRsigma,
                mAmax,
                epsilon,
                first_block,
                masked,
                stage_gamma,
            ).launch(**config)


def compile_norm_fwd(kernel_obj: NormFwdKernel | NormFwdScalarKernel):
    """Compile the launcher with a symbolic row count and return the TVM-FFI callable."""
    cfg = kernel_obj.cfg
    logger.debug("Compiling CuTeDSL normalization forward kernel: %s", kernel_obj)
    sym_m = cute.sym_int32()
    n = cfg.N

    def fake(dtype, shape, align=16):
        return fake_tensor(dtype, shape, align)

    x_align = cfg.ITYPE.width // 8 if cfg.SCALAR else 16
    weight_align = cfg.WTYPE.width // 8 if cfg.SCALAR else 16
    x_fake = fake(cfg.ITYPE, (sym_m, n), x_align)
    gamma_fake = fake(cfg.WTYPE, (n,), weight_align)
    beta_fake = fake(cfg.WTYPE, (n,), weight_align) if cfg.IS_LAYERNORM else None
    mu_fake = fake(Float32, (sym_m,), 4) if cfg.IS_LAYERNORM else None
    rsigma_fake = fake(Float32, (sym_m,), 4)
    z_row = s_row = z_col = s_col = amax = None
    if cfg.FMT == "high_precision":
        output_align = cfg.OTYPE.width // 8 if cfg.SCALAR else 16
        z_row = fake(cfg.OTYPE, (sym_m, n), output_align)
    elif cfg.FMT == "mxfp8":
        # TE pads scales to (roundup(M, 128), roundup(ceil(N / 32), 4)) and
        # (roundup(ceil(M / 32), 4), roundup(N, 128)).
        if cfg.ROWWISE:
            z_row = fake(cfg.OTYPE, (sym_m, n))
            s_row = fake(
                cutlass.Float8E8M0FNU,
                (cute.sym_int32(divisibility=128), cute.sym_int32(divisibility=4)),
                4,
            )
        if cfg.COLWISE or kernel_obj.column_pass is not None:
            z_col = fake(cfg.OTYPE, (sym_m, n))
            s_col = fake(
                cutlass.Float8E8M0FNU,
                (cute.sym_int32(divisibility=4), cute.sym_int32(divisibility=128)),
                4,
            )
    elif cfg.FMT in ("fp8_delayed", "fp8_current"):
        # Data, scale_inv and (delayed scaling) the scale, in s_col.
        z_row = fake(cfg.OTYPE, (sym_m, n))
        s_row = fake(Float32, (1,), 4)
        if cfg.FMT == "fp8_delayed":
            s_col = fake(Float32, (1,), 4)
    else:
        z_row = fake(cfg.OTYPE, (sym_m, n))
        s_row = fake(
            cutlass.Uint8,
            (cute.sym_int32(divisibility=128), cute.sym_int32(divisibility=4)),
            4,
        )
    if cfg.WITH_AMAX:
        amax = fake(Float32, (1,), 4)
    options = "--enable-tvm-ffi"
    if kernel_obj.sm_arch == 89 and cfg.FMT in ("fp8_delayed", "fp8_current"):
        options += " --gpu-arch=sm_89"
    return cute.compile(
        kernel_obj,
        x_fake,
        gamma_fake,
        beta_fake,
        z_row,
        s_row,
        z_col,
        s_col,
        mu_fake,
        rsigma_fake,
        amax,
        Float32(0.0),
        Int32(0),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(),
        options=options,
    )


def get_norm_fwd_function_v2(
    fn_name: str,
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
    row_loop: bool,
    variant: int = 0,
) -> int:
    """Register the forward launcher and return its launch code.

    Zero means unsupported. The low bit indicates successful registration. For a qualified
    persistent launch, the next seven bits hold the stock CTAs per SM and bit eight indicates
    a second pass. Other launches return one.
    """
    try:
        if fn_name in _LAUNCH_CODES and tvm_ffi.get_global_func(fn_name, allow_missing=True):
            return _LAUNCH_CODES[fn_name]
        major, minor = device_compute_capability()
        try:
            selection = NormFwdVariant(variant)
            cfg = NormFwdConfig(
                norm,
                itype,
                wtype,
                otype,
                fmt,
                rowwise,
                colwise and selection != NormFwdVariant.MXFP8_SPLIT,
                swizzled,
                with_amax,
                zero_centered_gamma,
                gamma_in_weight_dtype,
                int(cols),
                bool(row_loop),
                selection == NormFwdVariant.SCALAR,
            )
            # The architecture of the current device, which the dispatcher's registry key
            # (fn_name) includes.
            sm_arch = 10 * major + minor
            if cfg.SCALAR:
                kernel = NormFwdScalarKernel(cfg, sm_arch)
            elif selection in (NormFwdVariant.DEFAULT, NormFwdVariant.MXFP8_SPLIT):
                kernel = NormFwdKernel(cfg, sm_arch)
                if selection == NormFwdVariant.MXFP8_SPLIT:
                    from .norm_fwd_mxfp8_column import NormFwdMxfp8ColumnKernel

                    # Reread X with the inverse RMS saved by the ordinary rowwise launch.
                    kernel.column_pass = NormFwdMxfp8ColumnKernel(cfg)
            elif selection == NormFwdVariant.EIGHT_WARP_ROW:
                kernel = NormFwdKernel(cfg, sm_arch, NormFwdLayout(1, 1, 8, 1))
                kernel.PREFETCH_PARAMS = cfg.ROW_LOOP
            elif selection == NormFwdVariant.INDEPENDENT_WARP_ROWS:
                layout, row_warps = _narrow_hp_layout(cfg)
                kernel = NormFwdKernel(cfg, sm_arch, layout, row_warps=row_warps)
            elif selection in (NormFwdVariant.TMA4, NormFwdVariant.TMA8):
                from .norm_fwd_rms_tma import RmsTmaNormFwdKernel

                cluster_size = 4 if selection == NormFwdVariant.TMA4 else 8
                kernel = RmsTmaNormFwdKernel(cfg, sm_arch, cluster_size)
            else:
                cluster_size = 4 if selection == NormFwdVariant.VECTOR4 else 8
                kernel = NormFwdKernel(
                    cfg, sm_arch, NormFwdLayout(1, 1, 8, cluster_size), async_row_sums=True
                )
                kernel.PREFETCH_PARAMS = selection == NormFwdVariant.PREFETCH8
            compiled = compile_norm_fwd(kernel)
        except ValueError as e:
            logger.warning("CuTeDSL normalization does not support this configuration: %s", e)
            return 0
        register_compiled(fn_name, compiled)
        launch_code = 1
        if kernel.TUNE_PERSISTENT_GRID:
            launch_code |= kernel.CTAS_PER_SM << 1 | int(kernel.TWO_PASS) << 8
        _LAUNCH_CODES[fn_name] = launch_code
        return launch_code
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error("CuTeDSL normalization kernel compilation failed, falling back: %s", e)
        return 0
