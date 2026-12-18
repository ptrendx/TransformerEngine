# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Two-kernel path of the CuTeDSL normalization forward for NVFP4 and FP8 current-scaling output
(statistics and amax, then quantization; see norm_fwd.py).
"""

import math
from typing import Optional

import cutlass
from cutlass import cute
from cutlass import Float32, Int32, Uint8
from cutlass.memory import SmemAllocator

from transformer_engine.common.CuTeDSL.utils import (
    fabs_f32,
)
from transformer_engine.common.CuTeDSL.utils_fp8 import cvt_f32x2_to_fp8e4m3x2
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_common import (
    VEC,
    WARP,
    NVFP4_BLOCK,
    FLT_MAX,
    FP8E4M3_MAX,
    FP4E2M1_MAX,
    div_rn,
    rcp_rn,
    e4m3_bits_to_f32,
    round_ue5m3_scale,
    mul_cvt_f32x8_to_e2m1x8,
    warp_max_f32,
)


class NormFwdTwoPassKernel:
    """The two kernels of NormFwdKernel for NVFP4 and FP8 current-scaling output (see
    NormFwdKernel.TWO_PASS)."""

    @cute.kernel
    def stats_kernel(
        self,
        mX: cute.Tensor,
        mGamma: cute.Tensor,
        mBeta: Optional[cute.Tensor],
        mMu: Optional[cute.Tensor],
        mRsigma: cute.Tensor,
        mAmax: cute.Tensor,
        epsilon: Float32,
        first_block: Int32,
        masked: cutlass.Constexpr[bool],
    ):
        """Statistics of the CTA's rows and the global amax of the FP32 normalized values."""
        M = mX.shape[0]
        smem = self._smem()
        bidx, _, _ = cute.arch.block_idx()
        args = (mX, mGamma, mBeta, mMu, mRsigma, epsilon, smem)
        amax = Float32(0.0)
        if cutlass.const_expr(self.ROW_LOOP):
            gdim, _, _ = cute.arch.grid_dim()
            for blk in cutlass.range(bidx, self._num_blocks(M), gdim):
                amax = self._stats_row_block(blk, *args, amax, masked)
        else:
            blk = self._block(first_block, bidx, masked)
            amax = self._stats_row_block(blk, *args, amax, masked)
        if cutlass.const_expr(self.ROW_WARPS > 1):
            self._current_amax_to_global(amax, mAmax)
        else:
            self._cta_amax_to_global(amax, mAmax, smem[2])

    @cute.jit
    def _current_amax_to_global(self, amax: Float32, mAmax: cute.Tensor):
        """Combine independent row warps before making one global update per CTA."""
        scratch = SmemAllocator().allocate_tensor(Float32, cute.make_layout((self.ROW_WARPS,)))
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // WARP
        lane = tidx % WARP
        warp_amax = warp_max_f32(amax)
        if lane == 0:
            scratch[warp] = warp_amax
        cute.arch.sync_threads()
        if warp == 0:
            value = Float32(0.0)
            if lane < self.ROW_WARPS:
                value = scratch[lane]
            cta_amax = warp_max_f32(value)
            if lane == 0:
                cute.arch.atomic_max(
                    cute.recast_ptr(mAmax.iterator, dtype=Int32), cta_amax.bitcast(Int32)
                )

    @cute.jit
    def _stats_row_block(
        self, blk, mX, mGamma, mBeta, mMu, mRsigma, epsilon, smem, amax, masked: cutlass.Constexpr
    ):
        M = mX.shape[0]
        row0, lrow0, col0, warp, tr, tcl, rank = self._coords(blk)
        nvalid = self._num_valid(warp, rank)
        tX = self._rows_tile(mX, blk)
        xs = self._load_x(tX, row0, lrow0, col0, nvalid, M)
        mus, rs = self._stats(
            xs, tX, nvalid, col0, smem, row0, lrow0, warp, tr, tcl, M, epsilon, False
        )
        self._store_stats(mMu, mus, mRsigma, rs, row0, warp, tcl, rank, M)
        amax = self._thread_amax(xs, mus, rs, mGamma, mBeta, row0, col0, nvalid, M, amax, masked)
        self._end_row_block()
        return amax

    @cute.jit
    def _thread_amax(
        self, xs, mus, rs, mGamma, mBeta, row0, col0, nvalid, M, amax, masked: cutlass.Constexpr
    ):
        """Update amax with the FP32 normalized values."""
        for j in cutlass.range_constexpr(self.CPT):
            col = col0 + j * self.COLS_PER_ITER
            if self._valid(j, nvalid, col):
                g = self._load_gamma(mGamma, col)
                b = self._load_beta(mBeta, col)
                for r in cutlass.range_constexpr(self.RPT):
                    ys = self._normalize_f32(xs[r][j], mus[r], rs[r], g, b)
                    # Rows past M do not count (a zero row of LayerNorm normalizes to beta).
                    if self._row_ok(row0 + r * self.TR, M, masked):
                        for y in ys:
                            amax = cute.arch.fmax(amax, fabs_f32(y))
        return amax

    @cute.kernel
    def quantize_kernel(
        self,
        mX: cute.Tensor,
        mGamma: cute.Tensor,
        mBeta: Optional[cute.Tensor],
        mZ: cute.Tensor,
        mS: cute.Tensor,
        mMu: Optional[cute.Tensor],
        mRsigma: cute.Tensor,
        mAmax: cute.Tensor,
        first_block: Int32,
        masked: cutlass.Constexpr[bool],
    ):
        """Normalization and NVFP4 or FP8 quantization of the CTA's rows with the global amax
        (row blocks as in kernel); mS holds the NVFP4 scales or the FP8 scale_inv."""
        M = mX.shape[0]
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.cfg.FMT == "fp8_current"):
            self._store_scale_inv(mS, self._scale_from_amax(mAmax[0]), first_block, masked)
        args = (mX, mGamma, mBeta, mZ, mS, mMu, mRsigma, mAmax, masked)
        if cutlass.const_expr(self.ROW_LOOP):
            gdim, _, _ = cute.arch.grid_dim()
            for blk in cutlass.range(bidx, self._num_blocks(M), gdim):
                self._quantize_row_block(blk, *args)
        else:
            self._quantize_row_block(self._block(first_block, bidx, masked), *args)

    @cute.jit
    def _quantize_row_block(
        self,
        blk,
        mX,
        mGamma,
        mBeta,
        mZ,
        mS,
        mMu,
        mRsigma,
        mAmax,
        masked: cutlass.Constexpr[bool],
    ):
        M = mX.shape[0]
        row0, lrow0, col0, warp, _, _, rank = self._coords(blk)
        nvalid = self._num_valid(warp, rank)
        xs = self._load_x(self._rows_tile(mX, blk), row0, lrow0, col0, nvalid, M)
        rs = []
        mus = []
        for r in cutlass.range_constexpr(self.RPT):
            row = row0 + r * self.TR
            v = Float32(0.0)
            mu = Float32(0.0) if cutlass.const_expr(self.LN) else None
            if row < M:
                v = mRsigma[row]
                if cutlass.const_expr(self.LN):
                    mu = mMu[row]
            rs.append(v)
            mus.append(mu)
        args = (xs, mus, rs, mGamma, mBeta, row0, lrow0, col0, nvalid, M, blk)
        if cutlass.const_expr(self.cfg.FMT == "fp8_current"):
            scale = self._scale_from_amax(mAmax[0])
            self._fp8(*args, mZ, scale, Float32(0.0), masked)
        else:
            self._nvfp4_quantize(*args, mZ, mS, mAmax, masked)

    @cute.jit
    def _scale_from_amax(self, amax: Float32) -> Float32:
        """The FP8 scale from the amax, like compute_scale_from_amax (recipe_common.cuh) with the
        default quantization config (no power-of-2 scales, no amax epsilon)."""
        scale = Float32(1.0)
        if amax != Float32(0.0) and amax == amax and amax != Float32(math.inf):
            scale = div_rn(Float32(self.FP8_MAX), amax)
            if scale == Float32(math.inf):
                scale = Float32(FLT_MAX)
        return scale

    @cute.jit
    def _nvfp4_quantize(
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
        mS,
        mAmax,
        masked: cutlass.Constexpr[bool],
    ):
        # Global scales, as in quantize_transpose_nvfp4_tuned_1D.cuh (without fast math), loaded
        # after x, so that the loads of x are issued first.
        s_enc = Float32(1.0)
        if cutlass.const_expr(self.cfg.WITH_AMAX):
            global_amax = mAmax[0]
            scale_max = 114688.0 if self.cfg.UE5M3 else FP8E4M3_MAX
            s_enc = cute.arch.fmin(div_rn(Float32(scale_max * FP4E2M1_MAX), global_amax), FLT_MAX)
            if global_amax == Float32(0.0) or s_enc == Float32(0.0):
                s_enc = Float32(1.0)
        s_dec = rcp_rn(s_enc)
        s_enc_over_fp4_max = s_enc * Float32(1.0 / FP4E2M1_MAX)
        args = (xs, mus, rs, mGamma, mBeta, mZ, mS, row0, lrow0, col0, nvalid, M, blk)
        self._nvfp4_vectors(*args, s_dec, s_enc_over_fp4_max, masked)

    @cute.jit
    def _nvfp4_vectors(
        self,
        xs,
        mus,
        rs,
        mGamma,
        mBeta,
        mZ,
        mS,
        row0,
        lrow0,
        col0,
        nvalid,
        M,
        blk,
        s_dec,
        s_enc_over_fp4_max,
        masked: cutlass.Constexpr[bool],
    ):
        tZ = self._rows_tile(mZ, blk, 8)
        for j in cutlass.range_constexpr(self.CPT):
            # The lanes of a warp exchange block amaxes: skip only idle iterations.
            if self._active(j, nvalid):
                col = col0 + j * self.COLS_PER_ITER
                in_row = self._in_row(col)
                g = self._load_gamma(mGamma, col, in_row)
                b = self._load_beta(mBeta, col, in_row)
                for r in cutlass.range_constexpr(self.RPT):
                    row = row0 + r * self.TR
                    y = self._normalize_f32(xs[r][j], mus[r], rs[r], g, b)
                    # Like the NVFP4 quantize kernel, the block amax ignores NaN (and vectors past
                    # the row, in a partial block, do not count).
                    amax = Float32(0.0)
                    for e in cutlass.range_constexpr(VEC):
                        amax = cute.arch.fmax(amax, fabs_f32(y[e]))
                    amax = self._mask_amax(amax, row, M, col, masked)
                    # The 16-element block spans 2 neighbouring column lanes.
                    amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=self.TR))
                    scale = cute.arch.fmin(amax * s_enc_over_fp4_max, FLT_MAX)
                    if cutlass.const_expr(self.cfg.UE5M3):
                        scale_bits, decoded = round_ue5m3_scale(scale)
                    else:
                        scale_bits = cvt_f32x2_to_fp8e4m3x2(Float32(0), scale)
                        decoded = e4m3_bits_to_f32(scale_bits)
                    coeff = cute.arch.fmin(rcp_rn(decoded * s_dec), FLT_MAX)
                    word = mul_cvt_f32x8_to_e2m1x8(
                        y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7], coeff
                    )
                    # The row test applies to full row blocks too.
                    if row < M:
                        if in_row:
                            self._store_u32s(tZ, [word], lrow0 + r * self.TR, col // 8)
                            if (col // VEC) % 2 == 0:
                                mS[row, col // NVFP4_BLOCK] = Uint8(scale_bits)
