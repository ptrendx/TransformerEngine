# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Streaming kernel of the CuTeDSL normalization forward for MXFP8 output with column-wise data
(see norm_fwd.py).
"""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass import Float32, Int32

from transformer_engine.common.CuTeDSL.normalization.norm_fwd_common import (
    flag_if_inf,
    add_f32x2,
    sub_f32x2,
    fma_f32x2,
    splat_f32x2,
    sum_f32x2,
)


class NormFwdMxfp8StreamKernel:
    """The streaming kernel of NormFwdKernel for MXFP8 output with column-wise data (see
    NormFwdKernel.STREAM)."""

    @cute.jit
    def _stream_sum_of_squares(
        self, acc, tX, row0, lrow0, col0, M, masked: cutlass.Constexpr, scale: cutlass.Constexpr
    ):
        """Add the sums of the squares (multiplied by scale) of the thread's vectors of its rows
        to acc, streaming them from memory."""
        for j in cutlass.range(self.CPT, unroll=self.UNROLL_A):
            col = col0 + j * self.COLS_PER_ITER
            for r in cutlass.range_constexpr(self.RPT):
                x = self._load_vector(tX, lrow0 + r * self.TR, row0 + r * self.TR, col, M, masked)
                acc[r] = acc[r] + self._sum_of_squares([x], scale)

    @cute.jit
    def _stream_row_sum_of_squares(self, tX, row0, lrow0, col0, M, masked: cutlass.Constexpr, r):
        """The sum of the squares scaled by SSQ_SCALE of the thread's vectors of its row r."""
        s = Float32(0.0)
        for j in cutlass.range(self.CPT):
            col = col0 + j * self.COLS_PER_ITER
            x = self._load_vector(tX, lrow0 + r * self.TR, row0 + r * self.TR, col, M, masked)
            s = s + self._sum_of_squares([x], self.SSQ_SCALE)
        return s

    @cute.kernel
    def mxfp8_stream_kernel(
        self,
        mX: cute.Tensor,
        mGamma: cute.Tensor,
        mBeta: Optional[cute.Tensor],
        mZRow: Optional[cute.Tensor],
        mSRow: Optional[cute.Tensor],
        mZCol: cute.Tensor,
        mSCol: cute.Tensor,
        mMu: Optional[cute.Tensor],
        mRsigma: cute.Tensor,
        epsilon: Float32,
        first_block: Int32,
        masked: cutlass.Constexpr[bool],
    ):
        """Column-wise (and row-wise) MXFP8 with the 32-row block read twice: first for the
        statistics, then, from L2 and in reverse column order, for the quantization (row blocks
        as in kernel)."""
        M = mX.shape[0]
        smem = self._smem()
        bidx, _, _ = cute.arch.block_idx()
        args = (mX, mGamma, mBeta, mZRow, mSRow, mZCol, mSCol, mMu, mRsigma, epsilon, smem)
        if cutlass.const_expr(self.ROW_LOOP):
            gdim, _, _ = cute.arch.grid_dim()
            for blk in cutlass.range(bidx, self._num_blocks(M), gdim):
                self._stream_rows(blk, *args, masked)
                self._end_row_block()
        else:
            self._stream_rows(self._block(first_block, bidx, masked), *args, masked)
            self._end_row_block()

    @cute.jit
    def _stream_rows(
        self,
        blk,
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
        smem,
        masked: cutlass.Constexpr[bool],
    ):
        M = mX.shape[0]
        row0, lrow0, col0, warp, tr, tcl, rank = self._coords(blk)
        tX = self._rows_tile(mX, blk)
        tZRow = self._rows_tile(mZRow, blk, 4) if cutlass.const_expr(self.cfg.ROWWISE) else None
        tZCol = self._rows_tile(mZCol, blk, 4)

        acc = cute.make_rmem_tensor(cute.make_layout((self.RPT,)), dtype=Float32)
        acc.fill(0.0)
        if cutlass.const_expr(self.LN):
            pivots = self._ln_pivots(tX, lrow0, row0, M)
            acc2 = cute.make_rmem_tensor(cute.make_layout((self.RPT,)), dtype=Float32)
            acc2.fill(0.0)
            for j in cutlass.range(self.CPT, unroll=self.UNROLL_A):
                col = col0 + j * self.COLS_PER_ITER
                for r in cutlass.range_constexpr(self.RPT):
                    row = row0 + r * self.TR
                    c = splat_f32x2(pivots[r])
                    s1 = splat_f32x2(Float32(0.0))
                    s2 = splat_f32x2(Float32(0.0))
                    # Rows past M read as zero with a zero pivot, so they add zeros; vectors past
                    # the row are not values of it.
                    x = self._load_vector(tX, lrow0 + r * self.TR, row, col, M, masked)
                    if self._in_row(col):
                        for xp in self._x_pairs(x):
                            d = sub_f32x2(xp, c)
                            s1 = add_f32x2(s1, d)
                            s2 = fma_f32x2(d, d, s2)
                    acc[r] = acc[r] + sum_f32x2(s1)
                    acc2[r] = acc2[r] + sum_f32x2(s2)
            sums = self._reduce_row_sums(
                [[acc[r] for r in range(self.RPT)], [acc2[r] for r in range(self.RPT)]],
                smem,
                warp,
                tr,
                tcl,
            )
            mus, rs = self._ln_stats_from_sums(pivots, sums, epsilon)
        else:
            self._stream_sum_of_squares(acc, tX, row0, lrow0, col0, M, masked, 1.0)
            thread_sums = []
            for r in cutlass.range_constexpr(self.RPT):
                scaled = acc[r] * Float32(self.SSQ_SCALE)
                if flag_if_inf(acc[r]) != Int32(0):
                    # Read the thread's vectors a third time for the scaled squares (rare).
                    scaled = self._stream_row_sum_of_squares(tX, row0, lrow0, col0, M, masked, r)
                thread_sums.append(scaled)
            sums = self._reduce_row_sums([thread_sums], smem, warp, tr, tcl)
            mus = [None] * self.RPT
            rs = self._rsigma(sums[0], epsilon, True)
        self._store_stats(mMu, mus, mRsigma, rs, row0, warp, tcl, rank, M)

        for j in cutlass.range(self.CPT, unroll=self.UNROLL_B):
            col = col0 + (self.CPT - 1 - j) * self.COLS_PER_ITER
            xr = [
                self._load_vector(tX, lrow0 + r * self.TR, row0 + r * self.TR, col, M, masked)
                for r in range(self.RPT)
            ]
            self._mxfp8_vector(
                xr,
                mus,
                rs,
                mGamma,
                mBeta,
                tZRow,
                mSRow,
                tZCol,
                mSCol,
                row0,
                lrow0,
                col,
                M,
                masked,
            )
