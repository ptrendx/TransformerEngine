# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Shared-memory tile kernel of the CuTeDSL normalization forward for MXFP8 output with
column-wise data (see norm_fwd.py).
"""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass import Float32, Int32
from cutlass.memory import SmemAllocator

from transformer_engine.common.CuTeDSL.utils import fabs_f32
from transformer_engine.common.CuTeDSL.utils_fp8 import quantize_fp8
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_common import (
    VEC,
    WARP,
    MXFP8_BLOCK,
    flag_if_inf,
    add_f32x2,
    sub_f32x2,
    fma_f32x2,
    splat_f32x2,
    sum_f32x2,
    ld_dsmem_f32,
)


class NormFwdMxfp8TileKernel:
    """The shared-memory kernel of NormFwdKernel for MXFP8 output with column-wise data (see
    NormFwdKernel.TILE)."""

    @cute.jit
    def _tile_smem(self):
        """Shared memory of the TILE kernel: the CTA's block of x, the column amaxes of the row
        groups, the statistics of the rows (rsigma, then mu) and the CTA sums exchanged within
        the cluster (sum of squares or of d, then of d^2)."""
        amax_size = self.GROUPS * self.CTA_COLS if self.GROUPS > 1 else 4

        x_size = self.ROWS * self.CTA_COLS

        @cute.struct
        class SharedStorage:  # pylint: disable=missing-class-docstring
            x: cute.struct.Align[cute.struct.MemRange[self.cfg.ITYPE, x_size], 128]
            amax: cute.struct.Align[cute.struct.MemRange[Float32, amax_size], 16]
            stats: cute.struct.Align[cute.struct.MemRange[Float32, 2 * self.ROWS], 16]
            part: cute.struct.Align[cute.struct.MemRange[Float32, 2 * self.ROWS], 16]

        storage = SmemAllocator().allocate(SharedStorage)
        sX = storage.x.get_tensor(
            cute.make_layout((self.ROWS, self.CTA_COLS), stride=(self.CTA_COLS, 1))
        )
        if cutlass.const_expr(self.GROUPS == 1):
            amax_layout = cute.make_layout((4,))
        elif cutlass.const_expr(self.WARP_STATS):
            # Consecutive lanes access the same element of consecutive vectors.
            amax_layout = cute.make_layout(
                (self.GROUPS, (VEC, self.VECS_PER_ROW)),
                stride=(self.CTA_COLS, (self.VECS_PER_ROW, 1)),
            )
        else:
            amax_layout = cute.make_layout((self.GROUPS, self.CTA_COLS), stride=(self.CTA_COLS, 1))
        sAmax = storage.amax.get_tensor(amax_layout)
        sStats = storage.stats.get_tensor(cute.make_layout((2 * self.ROWS,)))
        sPart = storage.part.get_tensor(cute.make_layout((2 * self.ROWS,)))
        return sX, sAmax, sStats, sPart

    @cute.kernel
    def mxfp8_tile_kernel(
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
        interleave: cutlass.Constexpr[bool],
        paired: cutlass.Constexpr[bool],
    ):
        """MXFP8 output with column-wise data (row blocks as in kernel). The CTA reads its
        columns of the 32-row block once, into registers, computes the row sums from them and
        stores them in shared memory; after the reduction of the statistics, it quantizes the
        block from shared memory: each thread a column vector of a group of rows, twice (the
        column amaxes, with the row-wise data, then the column-wise data)."""
        M = mX.shape[0]
        smem = self._tile_smem()
        bidx, _, _ = cute.arch.block_idx()
        args = (mX, mGamma, mBeta, mZRow, mSRow, mZCol, mSCol, mMu, mRsigma, epsilon, smem)
        if cutlass.const_expr(self.ROW_LOOP):
            gdim, _, _ = cute.arch.grid_dim()
            for blk in cutlass.range(bidx, self._num_blocks(M), gdim):
                self._tile_rows(blk, *args, masked, paired)
                self._end_tile_block()
        else:
            blk = self._block(first_block, bidx, masked)
            if cutlass.const_expr(interleave):
                blk = self._interleave_cta_rows(blk)
            self._tile_rows(blk, *args, masked, paired)
            self._end_tile_block()

    @cute.jit
    def _end_tile_block(self):
        """After a row block: with a cluster, wait until no CTA reads this CTA's partial sums any
        more; looping over row blocks, also before the shared memory is reused."""
        if cutlass.const_expr(self.K > 1):
            cute.arch.cluster_wait()
        elif cutlass.const_expr(self.ROW_LOOP):
            cute.arch.sync_threads()

    @cute.jit
    def _tile_rows(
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
        paired: cutlass.Constexpr[bool],
    ):
        M = mX.shape[0]
        sX, sAmax, sStats, sPart = smem
        tidx, _, _ = cute.arch.thread_idx()
        _, rank, _ = cute.arch.block_idx()
        warp = tidx // WARP
        lane = tidx % WARP
        tX = self._rows_tile(mX, blk)
        col_base = rank * self.CTA_COLS

        warp_amax = cutlass.const_expr(self.WARP_AMAX and not masked)
        if cutlass.const_expr(warp_amax):
            # The two half-warps cover the same columns in different row groups.
            vcol = warp * 16 + lane % 16
            group = lane // 16
        else:
            vcol = tidx % self.VECS_PER_ROW
            group = tidx // self.VECS_PER_ROW
        in_row = self._in_row(col_base + vcol * VEC)
        g = None
        if cutlass.const_expr(not paired):
            g = self._load_gamma(mGamma, col_base + vcol * VEC, in_row)
        b = self._load_beta(mBeta, col_base + vcol * VEC, in_row)

        # Phase 1. Prefetch the second pair of rows while loading the first,
        # with one lane per 128-byte cache line.
        lrows = [warp * self.ROWS_PER_WARP + i for i in range(self.ROWS_PER_WARP)]
        if cutlass.const_expr(paired):
            line_row = lrows[2] + lane // 16
            line_col = col_base + (lane % 16) * 64
            src = cute.local_tile(tX, (1, VEC), (line_row, line_col // VEC))
            cute.arch.inline_ptx(
                "prefetch.global.L1 [{$r0}];", read_only_args=[src.iterator.toint()]
            )

        batch = 2 if cutlass.const_expr(paired) else self.ROWS_PER_WARP
        xs = []
        pivots = [None] * self.ROWS_PER_WARP
        sums1 = []
        sums2 = []
        for i in cutlass.range_constexpr(self.ROWS_PER_WARP):
            if cutlass.const_expr(i % batch == 0):
                for j in cutlass.range_constexpr(i, i + batch):
                    xr = []
                    for q in cutlass.range_constexpr(self.VECS_PER_LANE):
                        col = col_base + (q * WARP + lane) * VEC
                        row = blk * self.ROWS + lrows[j]
                        xr.append(self._load_vector(tX, lrows[j], row, col, M, masked))
                    xs.append(xr)
            if cutlass.const_expr(self.LN):
                # The pivot: the mean of the row's first 8 values (0 for rows past M).
                frag = cute.make_rmem_tensor(cute.make_layout((1, VEC)), dtype=self.cfg.ITYPE)
                frag.fill(0)
                if blk * self.ROWS + lrows[i] < M:
                    cute.autovec_copy(cute.local_tile(tX, (1, VEC), (lrows[i], 0)), frag)
                v = self._x_f32(frag)
                p = v[0]
                for e in cutlass.range_constexpr(1, VEC):
                    p = p + v[e]
                pivots[i] = p * Float32(1.0 / VEC)
                c = splat_f32x2(pivots[i])
                s1 = splat_f32x2(Float32(0.0))
                s2 = splat_f32x2(Float32(0.0))
                for q in cutlass.range_constexpr(self.VECS_PER_LANE):
                    # Vectors past the row hold zeros, which are not values of it.
                    if self._in_row(col_base + (q * WARP + lane) * VEC):
                        for xp in self._x_pairs(xs[i][q]):
                            d = sub_f32x2(xp, c)
                            s1 = add_f32x2(s1, d)
                            s2 = fma_f32x2(d, d, s2)
                sums1.append(sum_f32x2(s1))
                sums2.append(sum_f32x2(s2))
            elif cutlass.const_expr(paired):
                # Compute both independent sums before branching on overflow.
                if cutlass.const_expr(i % 2 == 0):
                    sum0 = self._sum_of_squares(xs[i], 1.0)
                    sum1 = self._sum_of_squares(xs[i + 1], 1.0)
                    inf0, inf1 = flag_if_inf(sum0), flag_if_inf(sum1)
                    scaled0 = sum0 * Float32(self.SSQ_SCALE)
                    scaled1 = sum1 * Float32(self.SSQ_SCALE)
                    if (inf0 | inf1) != Int32(0):
                        if inf0 != Int32(0):
                            scaled0 = self._sum_of_squares(xs[i], self.SSQ_SCALE)
                        if inf1 != Int32(0):
                            scaled1 = self._sum_of_squares(xs[i + 1], self.SSQ_SCALE)
                    sums1.append(scaled0)
                    sums1.append(scaled1)
            else:
                plain = self._sum_of_squares(xs[i], 1.0)
                scaled = plain * Float32(self.SSQ_SCALE)
                if flag_if_inf(plain) != Int32(0):
                    scaled = self._sum_of_squares(xs[i], self.SSQ_SCALE)
                sums1.append(scaled)
            # Release the first pair before loading the second.
            if cutlass.const_expr(paired and i == 1):
                for j in cutlass.range_constexpr(2):
                    self._stage_tile_row(sX, lrows[j], lane, xs[j])
            elif cutlass.const_expr(not self.OVERLAP_TILE_STORES):
                self._stage_tile_row(sX, lrows[i], lane, xs[i])
        stat_sums = [sums1, sums2] if cutlass.const_expr(self.LN) else [sums1]
        for t in cutlass.range_constexpr(len(stat_sums)):
            for i in cutlass.range_constexpr(self.ROWS_PER_WARP):
                s = stat_sums[t][i]
                offset = 1
                while offset < WARP:
                    s = s + cute.arch.shuffle_sync_bfly(s, offset=offset)
                    offset *= 2
                stat_sums[t][i] = s
        if cutlass.const_expr(self.K > 1):
            # Exchange the CTA sums of the cluster through distributed shared memory.
            if lane == 0:
                for t in cutlass.range_constexpr(len(stat_sums)):
                    for i in cutlass.range_constexpr(self.ROWS_PER_WARP):
                        sPart[t * self.ROWS + lrows[i]] = stat_sums[t][i]
            cute.arch.cluster_arrive()
            if cutlass.const_expr(paired):
                g = self._load_gamma(mGamma, col_base + vcol * VEC, in_row)
            if cutlass.const_expr(self.OVERLAP_TILE_STORES):
                # Stage the input for quantization while the cluster barrier completes.
                for i in cutlass.range_constexpr(self.ROWS_PER_WARP - batch, self.ROWS_PER_WARP):
                    self._stage_tile_row(sX, lrows[i], lane, xs[i])
            cute.arch.cluster_wait()
            # One warp can read all 32 partial sums from a rank with consecutive lanes.
            if cutlass.const_expr(self.WARP_STATS):
                lrows = [lane]
            reader = warp == 0 if cutlass.const_expr(self.WARP_STATS) else True
            for t in cutlass.range_constexpr(len(stat_sums)):
                for i in cutlass.range_constexpr(len(lrows)):
                    s = Float32(0.0)
                    if reader:
                        for k in cutlass.range_constexpr(self.K):
                            s = s + ld_dsmem_f32(sPart.iterator, k, t * self.ROWS + lrows[i])
                    stat_sums[t][i] = s
            # No CTA may exit while the others read its partial sums: wait at the end.
            cute.arch.cluster_arrive_relaxed()
        writer = warp == 0 if cutlass.const_expr(self.WARP_STATS) else lane == 0
        if writer:
            for i in cutlass.range_constexpr(len(lrows)):
                row = blk * self.ROWS + lrows[i]
                if cutlass.const_expr(self.LN):
                    mu, rs = self._ln_row_stats(
                        pivots[i], stat_sums[0][i], stat_sums[1][i], epsilon
                    )
                    sStats[self.ROWS + lrows[i]] = mu
                else:
                    rs = self._row_rsigma(stat_sums[0][i], epsilon, True)
                sStats[lrows[i]] = rs
                if rank == 0:
                    if row < M:
                        mRsigma[row] = rs
                        if cutlass.const_expr(self.LN):
                            mMu[row] = mu
        cute.arch.sync_threads()

        # Phase 2: the thread's vector column of its row group, from shared memory.
        col = col_base + vcol * VEC
        tZRow = self._rows_tile(mZRow, blk, 4) if cutlass.const_expr(self.cfg.ROWWISE) else None
        tZCol = self._rows_tile(mZCol, blk, 4)
        lrow0 = group * self.ROWS_PER_GROUP
        col_amax = cute.make_rmem_tensor(cute.make_layout((VEC,)), dtype=Float32)
        col_amax.fill(0.0)
        for i in cutlass.range(self.ROWS_PER_GROUP, unroll=2):
            lrow = lrow0 + i
            row = blk * self.ROWS + lrow
            y = self._tile_normalized(sX, sStats, lrow, vcol, g, b)
            row_ok = self._row_ok(row, M, masked)
            if row_ok:
                for e in cutlass.range_constexpr(VEC):
                    col_amax[e] = cute.arch.fmax(col_amax[e], fabs_f32(y[e]))
            if cutlass.const_expr(self.cfg.ROWWISE):
                e8m0, words = self._quantize_mxfp8_row(y, row, M, col, masked)
                if row_ok:
                    if in_row:
                        self._store_u32s(tZRow, words, lrow, col // 4)
                if vcol % 4 == 0:
                    self._store_scale(mSRow, row, col // MXFP8_BLOCK, e8m0, row_ok, col, in_row)
        amaxes = [col_amax[e] for e in range(VEC)]
        if cutlass.const_expr(warp_amax):
            for e in cutlass.range_constexpr(VEC):
                a = amaxes[e]
                amaxes[e] = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=16))
        elif cutlass.const_expr(self.GROUPS > 1):
            # Combine the column amaxes of the row groups.
            for e in cutlass.range_constexpr(VEC):
                sAmax[group, vcol * VEC + e] = amaxes[e]
            cute.arch.sync_threads()
            for e in cutlass.range_constexpr(VEC):
                a = sAmax[0, vcol * VEC + e]
                for h in cutlass.range_constexpr(1, self.GROUPS):
                    a = cute.arch.fmax(a, sAmax[h, vcol * VEC + e])
                amaxes[e] = a
        e8m0s, mults = self._mxfp8_column_scales(amaxes, col)
        if cutlass.const_expr(paired):
            # The two half-warps share the eight scale stores per vector.
            for e in cutlass.range_constexpr(VEC // 2):
                sf = e8m0s[e]
                if group == 1:
                    sf = e8m0s[e + VEC // 2]
                self._store_scale(mSCol, blk, col + group * (VEC // 2) + e, sf, True, col, in_row)
        elif cutlass.const_expr(warp_amax):
            self._store_tile_scales(mSCol, blk, col, group, e8m0s, in_row, M, masked)
        unroll = 4 if cutlass.const_expr(self.WARP_STATS) else 2
        for i in cutlass.range(self.ROWS_PER_GROUP, unroll=unroll):
            lrow = lrow0 + i
            y = self._tile_normalized(sX, sStats, lrow, vcol, g, b)
            words = quantize_fp8(y, mults, self.cfg.OTYPE)
            if self._row_ok(blk * self.ROWS + lrow, M, masked):
                if in_row:
                    self._store_u32s(tZCol, words, lrow, col // 4)
        if cutlass.const_expr(not warp_amax):
            self._store_tile_scales(mSCol, blk, col, group, e8m0s, in_row, M, masked)

    @cute.jit
    def _store_tile_scales(
        self, mSCol, blk, col, group, e8m0s, in_row, M, masked: cutlass.Constexpr[bool]
    ):
        if group == 0:
            # A partial block has the scales of its valid rows.
            row_ok = self._row_ok(blk * self.ROWS, M, masked)
            for e in cutlass.range_constexpr(VEC):
                self._store_scale(mSCol, blk, col + e, e8m0s[e], row_ok, col, in_row)

    @cute.jit
    def _stage_tile_row(self, sX, lrow, lane, fragments):
        for q in cutlass.range_constexpr(self.VECS_PER_LANE):
            cute.autovec_copy(fragments[q], cute.local_tile(sX, (1, VEC), (lrow, q * WARP + lane)))

    @cute.jit
    def _tile_normalized(self, sX, sStats, lrow, vcol, g, b):
        """The normalized FP32 values of the vector at (lrow, vcol) of the shared-memory block."""
        frag = cute.make_rmem_tensor(cute.make_layout((1, VEC)), dtype=self.cfg.ITYPE)
        cute.autovec_copy(cute.local_tile(sX, (1, VEC), (lrow, vcol)), frag)
        mu = sStats[self.ROWS + lrow] if cutlass.const_expr(self.LN) else None
        return self._normalize_f32(frag, mu, sStats[lrow], g, b)
