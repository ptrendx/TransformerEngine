# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""High-precision forward normalization for element-aligned rows of any supported width."""

from typing import Optional

import cutlass
from cutlass import cute, Float32, Float64, Int32, Int64
from cutlass.memory import SmemAllocator
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.normalization.norm_fwd_common import (
    WARP,
    warp_max_f32,
)
from transformer_engine.common.CuTeDSL.utils import fabs_f32


class NormFwdScalarKernel:
    """A CTA streams one row at a time, using scalar loads and stores for every operand."""

    TUNE_PERSISTENT_GRID = False

    def __init__(self, cfg, sm_arch):
        self.cfg = cfg
        self.sm_arch = sm_arch
        self.THREADS = WARP if cfg.N <= 256 else 4 * WARP
        self.WARPS = self.THREADS // WARP
        self.CTAS_PER_SM = 16 if self.WARPS == 1 else 8
        self.INV_N = 1.0 / cfg.N

    def __str__(self):
        return str(self.cfg)

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mGamma: cute.Tensor,
        mBeta: Optional[cute.Tensor],
        mZRow: cute.Tensor,
        mSRow: Optional[cute.Tensor],
        mZCol: Optional[cute.Tensor],
        mSCol: Optional[cute.Tensor],
        mMu: Optional[cute.Tensor],
        mRsigma: cute.Tensor,
        mAmax: Optional[cute.Tensor],
        epsilon: Float32,
        sms: Int32,
        ctas_per_sm: Int32,
        quant_ctas_per_sm: Int32,
        stream: CUstream,
    ):
        rows = mX.shape[0]
        grid = rows
        if cutlass.const_expr(self.cfg.ROW_LOOP):
            grid = cutlass.min(rows, sms * self.CTAS_PER_SM)
        self.kernel(mX, mGamma, mBeta, mZRow, mMu, mRsigma, mAmax, epsilon).launch(
            grid=[grid, 1, 1],
            block=[self.THREADS, 1, 1],
            smem=self.WARPS * 8 if self.WARPS > 1 else 0,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mX, mGamma, mBeta, mZ, mMu, mRsigma, mAmax, epsilon: Float32):
        """Normalize the rows assigned to this CTA and accumulate their optional amax."""
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        partials = None
        if cutlass.const_expr(self.WARPS > 1):
            smem = SmemAllocator()
            partials = smem.allocate_tensor(Float64, cute.make_layout(self.WARPS))

        args = (mX, mGamma, mBeta, mZ, mMu, mRsigma, epsilon, thread, partials)
        amax = Float32(0.0)
        if cutlass.const_expr(self.cfg.ROW_LOOP):
            grid, _, _ = cute.arch.grid_dim()
            row = Int64(block)
            while row < Int64(mX.shape[0]):
                amax = self._normalize_row(*args, row, amax)
                row += Int64(grid)
        else:
            amax = self._normalize_row(*args, block, amax)

        if cutlass.const_expr(self.cfg.WITH_AMAX):
            amax = warp_max_f32(amax)
            if cutlass.const_expr(self.WARPS > 1):
                if thread % WARP == 0:
                    partials[thread // WARP] = Float64(amax)
                cute.arch.sync_threads()
            if thread == 0:
                if cutlass.const_expr(self.WARPS > 1):
                    for warp in cutlass.range_constexpr(1, self.WARPS):
                        amax = cute.arch.fmax(amax, Float32(partials[warp]))
                cute.arch.atomic_max(
                    cute.recast_ptr(mAmax.iterator, dtype=Int32), amax.bitcast(Int32)
                )

    @cute.jit
    def _normalize_row(
        self, mX, mGamma, mBeta, mZ, mMu, mRsigma, epsilon, thread, partials, row, amax
    ):
        # A row offset can exceed the signed 32-bit range even when each extent fits.
        cols = self.cfg.N
        offset = cute.assume(Int64(row) * cols, divby=cols)
        x = cute.make_tensor(mX.iterator + offset, cute.make_layout(cols))
        z = cute.make_tensor(mZ.iterator + offset, cute.make_layout(cols))
        # Two passes compute LayerNorm's mean and centered variance. FP64 accumulation
        # preserves the mean of nearly constant FP32 rows and accommodates squared FP32
        # inputs without scaling or intermediate overflow.
        mean = Float64(0.0)
        if cutlass.const_expr(self.cfg.IS_LAYERNORM):
            total = Float64(0.0)
            for col in cutlass.range(thread, cols, self.THREADS):
                total += Float64(x[col])
            mean = self._sum(total, thread, partials) * Float64(self.INV_N)

        squares = Float64(0.0)
        for col in cutlass.range(thread, cols, self.THREADS):
            centered = Float64(x[col]) - mean
            squares = cute.math.fma(centered, centered, squares)
        mean_square = self._sum(squares, thread, partials) * Float64(self.INV_N)
        inverse = Float64(1.0) / cute.math.sqrt(mean_square + Float64(epsilon))
        if cutlass.const_expr(not self.cfg.IS_LAYERNORM):
            # As in the vector RMSNorm, an infinite input gives a NaN statistic.
            if mean_square == Float64(float("inf")):
                inverse = Float64(float("nan"))
        rsigma = Float32(inverse)
        saved_mean = Float32(mean)
        if thread == 0:
            mRsigma[row] = rsigma
            if cutlass.const_expr(self.cfg.IS_LAYERNORM):
                mMu[row] = saved_mean

        for col in cutlass.range(thread, cols, self.THREADS):
            gamma = Float32(mGamma[col])
            if cutlass.const_expr(self.cfg.ZERO_CENTERED_GAMMA):
                gamma += Float32(1.0)
                if cutlass.const_expr(self.cfg.GAMMA_IN_WEIGHT_DTYPE):
                    gamma = Float32(gamma.to(self.cfg.WTYPE))
            if cutlass.const_expr(self.cfg.IS_LAYERNORM):
                # Use the same FP32 statistics that the backward reads. Widen the subtraction
                # to avoid overflow when x and the saved mean have large opposite signs.
                centered = Float64(x[col]) - Float64(saved_mean)
                normalized = Float32(centered * Float64(rsigma))
                output = cute.math.fma(normalized, gamma, Float32(mBeta[col]))
            else:
                output = (Float32(x[col]) * rsigma) * gamma
            rounded = output.to(self.cfg.OTYPE)
            z[col] = rounded
            if cutlass.const_expr(self.cfg.WITH_AMAX):
                amax = cute.arch.fmax(amax, fabs_f32(Float32(rounded)))
        return amax

    @cute.jit
    def _sum(self, value, thread, partials):
        for offset in (16, 8, 4, 2, 1):
            value += cute.arch.shuffle_sync_bfly(value, offset=offset)
        if cutlass.const_expr(self.WARPS > 1):
            if thread % WARP == 0:
                partials[thread // WARP] = value
            cute.arch.sync_threads()
            value = partials[0]
            for warp in cutlass.range_constexpr(1, self.WARPS):
                value += partials[warp]
            # Every warp has read the partial sums before another reduction writes them.
            cute.arch.sync_threads()
        return value
