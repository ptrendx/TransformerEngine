# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Column-wise MXFP8 quantization using the statistics of the RMSNorm row pass."""

import cutlass
from cutlass import cute, Float32, Uint8, Uint32
from cutlass.memory import SmemAllocator
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.utils import fabs_f32
from transformer_engine.common.CuTeDSL.utils_fp8 import quantize_fp8
from transformer_engine.common.CuTeDSL.cast.mxfp8.quantize_mxfp8_common import (
    FP8E4M3_MAX_NORM_RCP,
    scale_from_amax_f32,
)
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_common import (
    MXFP8_BLOCK,
    WARP,
    NormFwdConfig,
)


class NormFwdMxfp8ColumnKernel:
    """Quantize complete 128-column tiles using rsigma from the row pass.

    The dispatcher selects full 128 by 128 tiles of ordinary BF16 RMSNorm.
    Each pair of warps covers 32 rows. Compact scales use one such pair per CTA.
    With swizzled scales, four pairs collaborate to store aligned 32-bit words.
    """

    def __init__(self, cfg: NormFwdConfig):
        self.cfg = cfg
        self.WARPS = 8 if cfg.SWIZZLED else 2
        self.TILE_ROWS = 128 if cfg.SWIZZLED else MXFP8_BLOCK
        self.COL_TILES = cfg.N // 128
        # Target 24 warps per SM on Rubin, leaving room for 64 live FP32 values per lane.
        self.CTAS_PER_SM = 24 // self.WARPS

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mGamma: cute.Tensor,
        mZCol: cute.Tensor,
        mSCol: cute.Tensor,
        mRsigma: cute.Tensor,
        stream: CUstream,
    ):
        """Launch the column pass on a grid of complete tiles."""
        count = (mX.shape[0] // self.TILE_ROWS) * self.COL_TILES
        self.mxfp8_column_kernel(mX, mGamma, mZCol, mSCol, mRsigma).launch(
            grid=[count, 1, 1],
            block=[self.WARPS * WARP, 1, 1],
            min_blocks_per_mp=self.CTAS_PER_SM,
            stream=stream,
        )

    @cute.jit
    def _store_swizzled(self, scales, word, tid, first_half, slot, row, col_tile, M):
        """Transpose a 4 by 128 byte tile into 128 consecutive swizzled words."""
        shared = SmemAllocator().allocate_tensor(Uint32, cute.make_layout((4, 32), stride=(32, 1)))
        if first_half:
            shared[tid // 64, slot] = word
        cute.arch.sync_threads()
        if tid < 128:
            # Each lane gathers one column from all four 32-row groups. In the
            # GEMM layout adjacent lanes handle columns 32 apart.
            col = tid % 4 * 32 + tid // 4
            value = Uint32(0)
            for h in cutlass.range_constexpr(4):
                byte = (shared[h, col // 4] >> Uint32(8 * (col % 4))) & Uint32(255)
                value = value | (byte << Uint32(8 * h))
            scales[col_tile * M + row + tid] = value

    @cute.kernel
    def mxfp8_column_kernel(
        self,
        mX: cute.Tensor,
        mGamma: cute.Tensor,
        mZCol: cute.Tensor,
        mSCol: cute.Tensor,
        mRsigma: cute.Tensor,
    ):
        """Reduce each block of 32 rows within a warp and reuse its FP32 values."""
        block, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(not self.cfg.SWIZZLED):
            # The compact row pass visits rows in order. Read its newest rows first.
            count, _, _ = cute.arch.grid_dim()
            block = count - 1 - block
        tid, _, _ = cute.arch.thread_idx()
        row = block // self.COL_TILES * self.TILE_ROWS
        col_tile = block % self.COL_TILES
        # A lane keeps four columns of 16 rows in registers. The other half
        # of the warp handles the other 16 rows of the same columns.
        half = tid % WARP // 16
        slot = tid // WARP % 2 * 16 + tid % 16
        r0 = row + tid // 64 * MXFP8_BLOCK + half * 16
        v = col_tile * 32 + slot
        gamma = cute.make_rmem_tensor(cute.make_layout((4,)), dtype=self.cfg.WTYPE)
        cute.autovec_copy(cute.local_tile(mGamma, (4,), (v,)), gamma)
        g = [Float32(gamma[i]) for i in range(4)]
        maxima = [Float32(0.0)] * 4
        rows = []
        for j in cutlass.range_constexpr(16):
            x = cute.make_rmem_tensor(cute.make_layout((1, 4)), dtype=self.cfg.ITYPE)
            cute.autovec_copy(cute.local_tile(mX, (1, 4), (r0 + j, v)), x)
            rsigma = mRsigma[r0 + j]
            vals = [(Float32(x[0, i]) * rsigma) * g[i] for i in range(4)]
            maxima = [cute.arch.fmax(maxima[i], fabs_f32(vals[i])) for i in range(4)]
            rows.append(vals)

        word = Uint32(0)
        mults = []
        for i in cutlass.range_constexpr(4):
            amax = cute.arch.fmax(maxima[i], cute.arch.shuffle_sync_bfly(maxima[i], offset=16))
            scale, mult = scale_from_amax_f32(amax, FP8E4M3_MAX_NORM_RCP)
            word = word | (Uint32(scale.bitcast(Uint8)) << Uint32(i * 8))
            mults.append(mult)

        scales = cute.make_tensor(
            cute.recast_ptr(mSCol.iterator, dtype=Uint32),
            cute.make_layout((cute.size(mSCol) // 4,)),
        )
        if cutlass.const_expr(self.cfg.SWIZZLED):
            self._store_swizzled(scales, word, tid, half == 0, slot, row, col_tile, mX.shape[0])
        elif half == 0:
            scales[(row // MXFP8_BLOCK) * (self.cfg.N // 4) + v] = word

        nwords = self.cfg.N // 4
        output = cute.make_tensor(
            cute.recast_ptr(mZCol.iterator, dtype=Uint32),
            cute.make_layout((mX.shape[0], nwords), stride=(nwords, 1)),
        )
        for j in cutlass.range_constexpr(16):
            output[r0 + j, v] = quantize_fp8(rows[j], mults, self.cfg.OTYPE)[0]
