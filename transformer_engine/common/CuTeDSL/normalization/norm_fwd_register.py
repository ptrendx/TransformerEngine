# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Register kernel of the CuTeDSL normalization forward (see norm_fwd.py): high-precision, FP8
with delayed scaling and row-wise MXFP8 output.
"""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass import Float32, Int32, Int64
from cutlass.memory import SmemAllocator

from transformer_engine.common.CuTeDSL.utils import (
    fabs_f32,
)
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_common import (
    VEC,
    MXFP8_BLOCK,
    widen_x2,
    narrow_x2,
    unpack_f32x2,
)


class NormFwdRegisterKernel:
    """The register kernel of NormFwdKernel: high-precision, FP8 with delayed scaling and
    row-wise MXFP8 output (see NormFwdKernel.kernel)."""

    @cute.jit
    def _stage_gamma(self, mGamma, col0):
        """Each thread issues and consumes its own 16-byte gamma copies."""
        sGamma = SmemAllocator().allocate_tensor(
            self.cfg.WTYPE, cute.make_layout((self.cfg.N,)), 16
        )
        copy = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(), self.cfg.WTYPE, num_bits_per_copy=128
        )
        for j in cutlass.range_constexpr(self.CPT):
            vec = (col0 + j * self.COLS_PER_ITER) // VEC
            cute.copy(
                copy,
                cute.local_tile(mGamma, (VEC,), (vec,)),
                cute.local_tile(sGamma, (VEC,), (vec,)),
            )
        cute.arch.cp_async_commit_group()
        return sGamma

    @cute.kernel
    def kernel(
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
        first_block: Int32,
        masked: cutlass.Constexpr[bool],
        stage_gamma: cutlass.Constexpr[bool],
    ):
        """High-precision or MXFP8 output of the CTA's row block first_block + blockIdx.x (or,
        with ROW_LOOP, of every gridDim.x-th row block), from registers, with row masks if
        masked."""
        M = mX.shape[0]
        smem = self._smem()
        if cutlass.const_expr(self.ASYNC_ROW_SUMS):
            self._init_async_row_sums(smem[6])
        bidx, _, _ = cute.arch.block_idx()
        scale = Float32(1.0)
        if cutlass.const_expr(self.cfg.FMT == "fp8_delayed"):
            # The tensor scale is in mSCol and its inverse goes to mSRow.
            scale = mSCol[0]
            self._store_scale_inv(mSRow, scale, first_block, masked)
        args = (mX, mGamma, mBeta, mZRow, mSRow, mZCol, mSCol, mMu, mRsigma, epsilon, smem)
        amax = Float32(0.0)
        if cutlass.const_expr(self.ROW_LOOP):
            gdim, _, _ = cute.arch.grid_dim()
            for blk in cutlass.range(bidx, self._num_blocks(M), gdim):
                amax = self._row_block(blk, *args, scale, amax, masked, stage_gamma)
        else:
            blk = self._block(first_block, bidx, masked)
            amax = self._row_block(blk, *args, scale, amax, masked, stage_gamma)
        if cutlass.const_expr(self.cfg.FMT != "mxfp8" and self.cfg.WITH_AMAX):
            self._cta_amax_to_global(amax, mAmax, smem[2])

    @cute.jit
    def _row_block(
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
        scale,
        amax,
        masked: cutlass.Constexpr[bool],
        stage_gamma: cutlass.Constexpr[bool],
    ):
        """Normalize row block blk from registers; returns amax updated with its output."""
        M = mX.shape[0]
        if cutlass.const_expr(self.INTERLEAVE_TILES > 0):
            # Remap the logical block after the persistent loop has chosen it.
            blk = self._interleave_cta_rows(blk, M // self.ROWS)
        row0, lrow0, col0, warp, tr, tcl, rank = self._coords(blk)
        nvalid = self._num_valid(warp, rank)
        tX = self._rows_tile(mX, blk)
        mask_input = masked or not self.MXFP8_ROW_TILE
        if cutlass.const_expr(stage_gamma):
            mGamma = self._stage_gamma(mGamma, col0)
        xs = self._load_x(tX, row0, lrow0, col0, nvalid, M, mask_input)
        self._prefetch_params(mGamma, mBeta, col0, nvalid)
        is_mxfp8 = self.cfg.FMT == "mxfp8"
        mus, rs = self._stats(
            xs, tX, nvalid, col0, smem, row0, lrow0, warp, tr, tcl, M, epsilon, is_mxfp8, mask_input
        )
        self._store_stats(mMu, mus, mRsigma, rs, row0, warp, tcl, rank, M)
        if cutlass.const_expr(stage_gamma):
            cute.arch.cp_async_wait_group(0)
        args = (xs, mus, rs, mGamma, mBeta, row0, lrow0, col0, nvalid, M, blk)
        if cutlass.const_expr(is_mxfp8):
            self._mxfp8(*args, mZRow, mSRow, mZCol, mSCol, masked)
        elif cutlass.const_expr(self.cfg.FMT == "nvfp4"):
            self._nvfp4_quantize(*args, mZRow, mSRow, None, masked)
        elif cutlass.const_expr(self.cfg.FMT == "fp8_delayed"):
            amax = self._fp8(*args, mZRow, scale, amax, masked)
        else:
            amax = self._high_precision(*args, mZRow, amax, masked)
        self._prefetched = None
        self._end_row_block()
        return amax

    @cute.jit
    def _high_precision(
        self,
        xs,
        mus,
        rs,
        mGamma,
        mBeta,
        row0,
        lrow0,
        col0,
        nvalid,
        M,
        blk,
        mZ,
        amax: Float32,
        masked: cutlass.Constexpr[bool],
    ):
        """High-precision output of the thread's vectors; returns amax updated with it."""
        # 16-bit outputs are stored as pairs of values (uint32 words).
        tZ = self._rows_tile(mZ, blk, 1 if self.cfg.OTYPE is Float32 else 2)
        for j in cutlass.range_constexpr(self.CPT):
            col = col0 + j * self.COLS_PER_ITER
            if self._valid(j, nvalid, col):
                g = self._load_gamma(mGamma, col, j=j)
                b = self._load_beta(mBeta, col, j=j)
                for r in cutlass.range_constexpr(self.RPT):
                    row = row0 + r * self.TR
                    lrow = lrow0 + r * self.TR
                    ys = self._normalize(xs[r][j], mus[r], rs[r], g, b)
                    # Rows past M are not written and do not count in the amax (a zero row of
                    # LayerNorm normalizes to beta).
                    if cutlass.const_expr(self.cfg.OTYPE is Float32):
                        frag = cute.make_rmem_tensor(cute.make_layout((1, VEC)), dtype=Float32)
                        for i in cutlass.range_constexpr(VEC // 2):
                            lo, hi = unpack_f32x2(ys[i])
                            frag[0, 2 * i] = lo
                            frag[0, 2 * i + 1] = hi
                        if self._row_ok(row, M, masked):
                            if cutlass.const_expr(self.cfg.WITH_AMAX):
                                for e in cutlass.range_constexpr(VEC):
                                    amax = cute.arch.fmax(amax, fabs_f32(frag[0, e]))
                            cute.autovec_copy(
                                frag, cute.local_tile(tZ, (1, VEC), (lrow, col // VEC))
                            )
                    else:
                        out_bf16 = self.cfg.OTYPE is cutlass.BFloat16
                        words = [narrow_x2(y, out_bf16) for y in ys]
                        if self._row_ok(row, M, masked):
                            if cutlass.const_expr(self.cfg.WITH_AMAX):
                                # The amax of the converted output.
                                for w in words:
                                    lo, hi = unpack_f32x2(widen_x2(Int32(w), out_bf16))
                                    amax = cute.arch.fmax(amax, fabs_f32(lo))
                                    amax = cute.arch.fmax(amax, fabs_f32(hi))
                            self._store_u32s(tZ, words, lrow, col // 2)
        return amax

    @cute.jit
    def _mxfp8(
        self,
        xs,
        mus,
        rs,
        mGamma,
        mBeta,
        row0,
        lrow0,
        col0,
        nvalid,
        M,
        blk,
        mZRow,
        mSRow,
        mZCol,
        mSCol,
        masked: cutlass.Constexpr[bool],
    ):
        """MXFP8 quantization of the thread's register-resident vectors."""
        tZRow = self._rows_tile(mZRow, blk, 4) if cutlass.const_expr(self.cfg.ROWWISE) else None
        tZCol = self._rows_tile(mZCol, blk, 4) if cutlass.const_expr(self.cfg.COLWISE) else None
        if cutlass.const_expr(self.MXFP8_ROW_TILE and self.cfg.SWIZZLED):
            # Within a 32-row group the swizzle is affine. Each column iteration
            # advances by whole 128-column tiles, so every store uses a constant offset.
            tidx, _, _ = cute.arch.thread_idx()
            lane = tidx // self.TR
            origin = ((row0 & 31, (row0 >> 5) & 3, Int64(row0 >> 7)), ((lane >> 2) & 3, lane >> 4))
            base = cute.domain_offset(origin, mSRow).iterator
            layout = cute.make_layout(
                (self.RPT, self.CPT), stride=(self.TR * 16, self.COLS_PER_ITER // 128 * 512)
            )
            tSRow = cute.make_tensor(base, layout)
        elif cutlass.const_expr(self.MXFP8_ROW_TILE):
            # Compact scales use the padded row stride. Each group of four
            # column lanes shares a scale and advances by whole blocks.
            tidx, _, _ = cute.arch.thread_idx()
            stride = mSRow.layout.stride[0]
            lane = tidx // self.TR
            base = mSRow.iterator + Int64(row0) * Int64(stride) + (lane >> 2)
            layout = cute.make_layout(
                (self.RPT, self.CPT), stride=(self.TR * stride, self.COLS_PER_ITER // MXFP8_BLOCK)
            )
            tSRow = cute.make_tensor(base, layout)
        else:
            tSRow = mSRow
        for j in cutlass.range_constexpr(self.CPT):
            # The lanes of a warp exchange block amaxes: skip only idle iterations, which are
            # the same for the whole warp.
            if self._active(j, nvalid):
                col = col0 + j * self.COLS_PER_ITER
                xr = [xs[r][j] for r in range(self.RPT)]
                self._mxfp8_vector(
                    xr,
                    mus,
                    rs,
                    mGamma,
                    mBeta,
                    tZRow,
                    tSRow,
                    tZCol,
                    mSCol,
                    row0,
                    lrow0,
                    col,
                    M,
                    masked,
                    j,
                )
