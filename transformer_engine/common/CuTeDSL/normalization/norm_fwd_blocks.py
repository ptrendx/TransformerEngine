# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Building blocks shared by the kernels of the CuTeDSL normalization forward (see norm_fwd.py)."""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.memory import SmemAllocator

from transformer_engine.common.CuTeDSL.utils import (
    fabs_f32,
    pack_f32x2,
    x2_lo_to_f32_bf16,
    x2_hi_to_f32_bf16,
    x2_lo_to_f32_f16,
    x2_hi_to_f32_f16,
)
from transformer_engine.common.CuTeDSL.utils_fp8 import quantize_fp8
from transformer_engine.common.CuTeDSL.cast.mxfp8.quantize_mxfp8_common import (
    scale_from_amax_f32,
)
from transformer_engine.common.CuTeDSL.normalization.norm_fwd_common import (
    VEC,
    WARP,
    MXFP8_BLOCK,
    rsqrt_approx,
    rcp_sqrt_rn,
    div_rn,
    rcp_rn,
    nan_if_inf,
    flag_if_inf,
    keep_if_less,
    add_f32x2,
    sub_f32x2,
    mul_f32x2,
    fma_f32x2,
    widen_x2,
    round_x2_to_16bit,
    splat_f32x2,
    unpack_f32x2,
    sum_f32x2,
    warp_max_f32,
    ld_dsmem_f32,
)


class NormFwdBlocks:
    """Building blocks shared by the kernels of NormFwdKernel: coordinates and masks, loads,
    normalization, statistics and reductions, MXFP8 and FP8 quantization of a vector. They read
    the attributes NormFwdKernel.__init__ sets."""

    def _num_blocks(self, M):
        """Number of row blocks: the rows of the tensor, and with zero padding those of the
        scaling factors' padding to 128 rows."""
        rows = M
        if cutlass.const_expr(self.ZERO_PADDING):
            rows = cute.ceil_div(M, 128) * 128
        return cute.ceil_div(rows, self.ROWS)

    def _block(self, first_block, bidx, masked: bool):
        """The row block of CTA bidx of a launch from row block first_block: the launch of the
        full row blocks (without masks) starts at the first one, which keeps the block index the
        CTA index."""
        if cutlass.const_expr(not masked):
            return bidx
        return first_block + bidx

    @cute.jit
    def _interleave_cta_rows(self, index, count=None):
        """Visit each 128-row tile before its next CTA updates the same scale sector.
        Leave incomplete groups in order. Omit count only for known complete groups."""
        tiles = self.INTERLEAVE_TILES
        blocks_per_tile = 128 // self.ROWS
        group = blocks_per_tile * tiles
        start = (index // group) * group
        mapped = start + (index % tiles) * blocks_per_tile + (index % group) // tiles
        if cutlass.const_expr(count is not None):
            if index // group >= count // group:
                mapped = index
        return mapped

    @cute.jit
    def _row_ok(self, row, M: Int32, masked: cutlass.Constexpr[bool]):
        """Whether a row is a row of the tensor (True if the row block is known to be full)."""
        if cutlass.const_expr(not masked):
            return True
        return row < M

    @cute.jit
    def _end_row_block(self):
        """After a row block: with a cluster, wait until no CTA reads this CTA's partial sums any
        more (see _reduce_row_sums); looping over row blocks, also before the shared memory of
        the reductions is reused."""
        if cutlass.const_expr(self.K > 1):
            cute.arch.cluster_wait()
        elif cutlass.const_expr(self.ROW_LOOP and self.W > 1):
            cute.arch.sync_threads()

    @cute.jit
    def _coords(self, blk):
        """(row of the thread's first row in row block blk, its index in the CTA's rows, column
        of its first vector, warp, row lane, column lane, rank in the cluster)."""
        tidx, _, _ = cute.arch.thread_idx()
        _, bidy, _ = cute.arch.block_idx()
        warp = tidx // WARP
        lane = tidx % WARP
        tr = lane % self.TR
        tcl = lane // self.TR
        lrow0 = tr
        if cutlass.const_expr(self.ROW_WARPS > 1):
            # Warps own disjoint rows, so the CTA reduction has one warp per row.
            lrow0 += warp * (self.TR * self.RPT)
            warp = Int32(0)
        row0 = blk * self.ROWS + lrow0
        col0 = bidy * self.CTA_COLS + (warp * self.TCL + tcl) * VEC
        return row0, lrow0, col0, warp, tr, tcl, bidy

    def _num_valid(self, warp, rank):
        """Number of the thread's CPT iterations that are not idle, if the layout leaves the last
        iterations of a row idle (may be negative or exceed CPT)."""
        if cutlass.const_expr(not self.IDLE):
            return self.CPT
        first = rank * self.CTA_ITERS + warp
        return (Int32(self.ITERS) - first + (self.W - 1)) // self.W

    def _active(self, j: int, nvalid):
        """Whether the thread's iteration j is not idle (the same for the lanes of a warp)."""
        if cutlass.const_expr(not self.IDLE):
            return True
        return Int32(j) < nvalid

    def _in_row(self, col):
        """Whether the vector at column col of an active iteration lies within the row (it may
        not in the last iteration of a row if N is not a multiple of the iteration, nor in the
        idle iterations the streaming kernel runs)."""
        if cutlass.const_expr(not self.COL_MASK):
            return True
        return col < Int32(self.cfg.N)

    def _valid(self, j: int, nvalid, col):
        """Whether the thread's vector j, at column col, lies within the row."""
        if cutlass.const_expr(not self.PARTIAL):
            return True
        if cutlass.const_expr(not self.TAIL):
            return Int32(j) < nvalid
        return col < Int32(self.cfg.N)

    @cute.jit
    def _rows_tile(self, t: cute.Tensor, blk, elems_per_word: cutlass.Constexpr[int] = 1):
        """The ROWS rows of row block blk of the row-major (M, N) tensor t as a (ROWS, N) tensor,
        or as a (ROWS, N / elems_per_word) tensor of uint32 words. The base offset is computed in
        64 bits, all other offsets are small."""
        bidx = blk
        cols = self.cfg.N // elems_per_word
        ptr = t.iterator
        if cutlass.const_expr(elems_per_word > 1):
            ptr = cute.recast_ptr(ptr, dtype=Uint32)
        offset = cute.assume(Int64(bidx) * (self.ROWS * cols), divby=self.ROWS * cols)
        return cute.make_tensor(ptr + offset, cute.make_layout((self.ROWS, cols), stride=(cols, 1)))

    @cute.jit
    def _load_x(
        self,
        tX: cute.Tensor,
        row0: Int32,
        lrow0: Int32,
        col0: Int32,
        nvalid,
        M: Int32,
        masked: cutlass.Constexpr[bool] = True,
    ):
        """Load the thread's vectors of x, kept packed: xs[r][j] is a (1, 8) register fragment.
        Rows past M and vectors past the row read as zero."""
        return [
            self._load_row(tX, row0 + r * self.TR, lrow0 + r * self.TR, col0, nvalid, M, masked)
            for r in range(self.RPT)
        ]

    @cute.jit
    def _load_row(
        self,
        tX: cute.Tensor,
        row,
        lrow,
        col0: Int32,
        nvalid,
        M: Int32,
        masked: cutlass.Constexpr[bool],
    ):
        """The thread's CPT vectors of one row (see _load_x)."""
        xr = []
        for j in cutlass.range_constexpr(self.CPT):
            frag = cute.make_rmem_tensor(cute.make_layout((1, VEC)), dtype=self.cfg.ITYPE)
            if cutlass.const_expr(masked or self.PARTIAL):
                frag.fill(0)
            if self._row_ok(row, M, masked):
                # The column is computed within the branch to keep it out of the live registers.
                col = col0 + j * self.COLS_PER_ITER
                if self._valid(j, nvalid, col):
                    cute.autovec_copy(cute.local_tile(tX, (1, VEC), (lrow, col // VEC)), frag)
            xr.append(frag)
        return xr

    @cute.jit
    def _x_f32(self, frag: cute.Tensor):
        """The 8 values of a packed fragment as FP32 (bit operations, free to rematerialize)."""
        if cutlass.const_expr(self.IS_F32_IN):
            return [frag[(0, e)] for e in range(VEC)]
        words = cute.make_tensor(
            cute.recast_ptr(frag.iterator, dtype=Int32), cute.make_layout((VEC // 2,))
        )
        lo = x2_lo_to_f32_bf16 if self.IS_BF16 else x2_lo_to_f32_f16
        hi = x2_hi_to_f32_bf16 if self.IS_BF16 else x2_hi_to_f32_f16
        values = []
        for i in cutlass.range_constexpr(VEC // 2):
            w = words[i]
            values.append(lo(w))
            values.append(hi(w))
        return values

    @cute.jit
    def _x_pairs(self, frag: cute.Tensor):
        """The 8 values of a packed fragment as 4 FP32 pairs."""
        if cutlass.const_expr(self.IS_F32_IN):
            return [pack_f32x2(frag[(0, 2 * i)], frag[(0, 2 * i + 1)]) for i in range(VEC // 2)]
        words = cute.make_tensor(
            cute.recast_ptr(frag.iterator, dtype=Int32), cute.make_layout((VEC // 2,))
        )
        return [widen_x2(words[i], self.IS_BF16) for i in range(VEC // 2)]

    @cute.jit
    def _load_param_frag(self, mParam: cute.Tensor, col: Int32, valid=True):
        """8 values of gamma or beta as a register fragment; zeros if valid (a predicate, or
        True) is false."""
        frag = cute.make_rmem_tensor(cute.make_layout((VEC,)), dtype=self.cfg.WTYPE)
        if cutlass.const_expr(isinstance(valid, bool)):
            cute.autovec_copy(cute.local_tile(mParam, (VEC,), (col // VEC,)), frag)
        else:
            frag.fill(0)
            if valid:
                cute.autovec_copy(cute.local_tile(mParam, (VEC,), (col // VEC,)), frag)
        return frag

    @cute.jit
    def _param_pairs(self, frag: cute.Tensor):
        """The 8 values of a fragment of gamma or beta as 4 FP32 pairs."""
        if cutlass.const_expr(self.cfg.WTYPE is Float32):
            return [pack_f32x2(frag[2 * i], frag[2 * i + 1]) for i in range(VEC // 2)]
        words = cute.make_tensor(
            cute.recast_ptr(frag.iterator, dtype=Int32), cute.make_layout((VEC // 2,))
        )
        return [widen_x2(words[i], self.cfg.WTYPE is cutlass.BFloat16) for i in range(VEC // 2)]

    @cute.jit
    def _load_param_pairs(self, mParam: cute.Tensor, col: Int32, valid=True, j=None, which=0):
        """8 values of gamma (which = 0) or beta (1) as 4 FP32 pairs; zeros if valid (a
        predicate, or True) is false. Vector j of the thread comes from the registers if the
        row block prefetched the parameters (see _prefetch_params)."""
        if cutlass.const_expr(j is not None and self._prefetched is not None):
            return self._param_pairs(self._prefetched[which][j])
        return self._param_pairs(self._load_param_frag(mParam, col, valid))

    @cute.jit
    def _prefetch_params(self, mGamma, mBeta, col0, nvalid):
        """With PREFETCH_PARAMS, load gamma (and beta) of all of the thread's vectors into
        registers together with x, before the statistics are reduced, so that the output does
        not wait for a second round trip to memory; vectors past the row read as zero. The
        fragments serve the _load_gamma and _load_beta calls of the row block that pass the
        vector index."""
        if cutlass.const_expr(self.PREFETCH_PARAMS):
            params = [mGamma, mBeta] if cutlass.const_expr(self.LN) else [mGamma]
            frags = []
            for mParam in params:
                frags.append(
                    [
                        self._load_param_frag(
                            mParam,
                            col0 + j * self.COLS_PER_ITER,
                            self._valid(j, nvalid, col0 + j * self.COLS_PER_ITER),
                        )
                        for j in range(self.CPT)
                    ]
                )
            self._prefetched = frags

    @cute.jit
    def _load_gamma(self, mGamma: cute.Tensor, col: Int32, valid=True, j=None):
        """Load four FP32 gamma pairs, applying the configured zero-centered gamma rounding."""
        gs = self._load_param_pairs(mGamma, col, valid, j, 0)
        if cutlass.const_expr(self.cfg.ZERO_CENTERED_GAMMA):
            one = splat_f32x2(Float32(1.0))
            gs = [add_f32x2(g, one) for g in gs]
            if cutlass.const_expr(self.cfg.GAMMA_IN_WEIGHT_DTYPE and self.cfg.WTYPE is not Float32):
                gs = [round_x2_to_16bit(g, self.cfg.WTYPE is cutlass.BFloat16) for g in gs]
        return gs

    @cute.jit
    def _load_beta(self, mBeta: Optional[cute.Tensor], col: Int32, valid=True, j=None):
        """Beta of one vector (the thread's vector j, if given) as 4 FP32 pairs (None for
        RMSNorm; zeros if valid is false)."""
        if cutlass.const_expr(not self.LN):
            return [None] * (VEC // 2)
        return self._load_param_pairs(mBeta, col, valid, j, 1)

    @cute.jit
    def _normalize(self, frag: cute.Tensor, mu, rs: Float32, gs, bs):
        """The normalized FP32 values of a fragment as 4 pairs, in the order of operations of
        the TE kernels: (x * rsigma) * gamma, or gamma * ((x - mu) * rsigma) + beta (one FMA)."""
        rs2 = splat_f32x2(rs)
        ys = []
        if cutlass.const_expr(self.LN):
            if cutlass.const_expr(self.ASYNC_ROW_SUMS):
                mean, correction = unpack_f32x2(mu)
                mu2 = splat_f32x2(mean)
                correction2 = splat_f32x2(correction)
            else:
                mu2 = splat_f32x2(mu)
            for i, x in enumerate(self._x_pairs(frag)):
                centered = sub_f32x2(x, mu2)
                if cutlass.const_expr(self.ASYNC_ROW_SUMS):
                    centered = sub_f32x2(centered, correction2)
                ys.append(fma_f32x2(gs[i], mul_f32x2(centered, rs2), bs[i]))
        else:
            for i, x in enumerate(self._x_pairs(frag)):
                ys.append(mul_f32x2(mul_f32x2(x, rs2), gs[i]))
        return ys

    @cute.jit
    def _normalize_f32(self, frag: cute.Tensor, mu, rs: Float32, gs, bs):
        """The normalized values of a fragment as 8 FP32 scalars."""
        ys = []
        for pair in self._normalize(frag, mu, rs, gs, bs):
            lo, hi = unpack_f32x2(pair)
            ys.append(lo)
            ys.append(hi)
        return ys

    @cute.jit
    def _reduce_row_sums(self, thread_sums, smem, warp, tr, tcl):
        """Reduce per-thread sums over the CTA and the cluster: thread_sums[i][r] is the thread's
        sum of statistic i (one for RMSNorm, two for LayerNorm) for its row r."""
        sReds = (smem[0], smem[3])[: len(thread_sums)]
        sParts = (smem[1], smem[4])[: len(thread_sums)]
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
        if cutlass.const_expr(self.W > 1):
            if tcl == 0:
                for i in cutlass.range_constexpr(len(sums)):
                    for r in cutlass.range_constexpr(self.RPT):
                        sReds[i][warp, r * self.TR + tr] = sums[i][r]
            cute.arch.sync_threads()
        if cutlass.const_expr(self.ASYNC_ROW_SUMS):
            return [[self._exchange_async_square_sum(sReds[0], smem[5], smem[6], warp, tcl)]]
        if cutlass.const_expr(self.W > 1):
            for i in cutlass.range_constexpr(len(sums)):
                for r in cutlass.range_constexpr(self.RPT):
                    s = sReds[i][0, r * self.TR + tr]
                    for w in cutlass.range_constexpr(1, self.W):
                        s = s + sReds[i][w, r * self.TR + tr]
                    sums[i][r] = s
        if cutlass.const_expr(self.K > 1):
            # Exchange the CTA sums of the cluster through distributed shared memory.
            if warp == 0 and tcl == 0:
                for i in cutlass.range_constexpr(len(sums)):
                    for r in cutlass.range_constexpr(self.RPT):
                        sParts[i][r * self.TR + tr] = sums[i][r]
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            for i in cutlass.range_constexpr(len(sums)):
                for r in cutlass.range_constexpr(self.RPT):
                    s = Float32(0.0)
                    for k in cutlass.range_constexpr(self.K):
                        s = s + ld_dsmem_f32(sParts[i].iterator, k, r * self.TR + tr)
                    sums[i][r] = s
            # No CTA may exit while the others read its partial sums: wait at the end.
            cute.arch.cluster_arrive_relaxed()
        return sums

    @cute.jit
    def _init_async_row_sums(self, barrier):
        """Initialize the DSM arrival while the CTAs load their inputs."""
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == 0:
            cute.arch.mbarrier_init(barrier, 1)
        cute.arch.mbarrier_init_fence()
        if tidx == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, self.K * (8 if self.LN else 4))
        cute.arch.cluster_arrive()

    @cute.jit
    def _exchange_async_square_sum(self, reduction, inbox, barrier, warp, lane):
        """Send each CTA's RMSNorm square sum to all its cluster peers."""
        cute.arch.cluster_wait()
        if warp == 0 and lane < self.K:
            partial = reduction[0, 0]
            for w in cutlass.range_constexpr(1, self.W):
                partial += reduction[w, 0]
            _, rank, _ = cute.arch.block_idx()
            cute.arch.store_async_dsmem(
                inbox.iterator + rank, partial.bitcast(Int32), barrier, lane
            )
        cute.arch.mbarrier_wait(barrier, 0)
        value = Float32(0.0)
        if lane < self.K:
            value = inbox[0, lane]
        offset = 1
        while offset < self.K:
            value += cute.arch.shuffle_sync_bfly(value, offset=offset)
            offset *= 2
        cute.arch.cluster_arrive_relaxed()
        return cute.arch.shuffle_sync(value, 0)

    @cute.jit
    def _merge_equal_moments(
        self, mean, m2, count: cutlass.Constexpr[int], groups: cutlass.Constexpr[int]
    ):
        """Combine equal-size groups using their means and squared deviations."""
        step = 1
        while step < groups:
            peer_mean = cute.arch.shuffle_sync_bfly(mean, offset=step)
            peer_m2 = cute.arch.shuffle_sync_bfly(m2, offset=step)
            delta = peer_mean - mean
            mean += delta * Float32(0.5)
            m2 += peer_m2 + Float32(count * step * 0.5) * delta * delta
            step *= 2
        return cute.arch.shuffle_sync(mean, 0), cute.arch.shuffle_sync(m2, 0)

    @cute.jit
    def _ln_cluster_moments(self, frags, smem, warp, lane, anchor, epsilon):
        """Reduce centered warp moments over the CTA and cluster."""
        first = self._x_f32(frags[0])
        # Sample separate tiles so one outlying vector cannot set the warp pivot.
        middle = self._x_f32(frags[len(frags) // 2])[0]
        last = self._x_f32(frags[-1])[0]
        low = cute.arch.fmin(first[0], middle)
        high = cute.arch.fmax(first[0], middle)
        pivot = cute.arch.shuffle_sync(cute.arch.fmax(low, cute.arch.fmin(high, last)), 0)
        center = splat_f32x2(pivot)
        s1 = splat_f32x2(Float32(0.0))
        s2 = splat_f32x2(Float32(0.0))
        for frag in frags:
            for x in self._x_pairs(frag):
                d = sub_f32x2(x, center)
                s1 = add_f32x2(s1, d)
                s2 = fma_f32x2(d, d, s2)
        sum_d, sum_d2 = sum_f32x2(s1), sum_f32x2(s2)
        step = 1
        while step < WARP:
            sum_d += cute.arch.shuffle_sync_bfly(sum_d, offset=step)
            sum_d2 += cute.arch.shuffle_sync_bfly(sum_d2, offset=step)
            step *= 2

        warp_cols = self.CPT * WARP * VEC
        means, moments, inbox, barrier = smem[0], smem[3], smem[5], smem[6]
        if lane == 0:
            mean_d = sum_d * Float32(1.0 / warp_cols)
            means[warp, 0] = (pivot - anchor) + mean_d
            moments[warp, 0] = cute.arch.fmax(sum_d2 - sum_d * mean_d, Float32(0.0), nan=True)
        cute.arch.sync_threads()
        cute.arch.cluster_wait()
        if warp == 0:
            mean = Float32(0.0)
            m2 = Float32(0.0)
            if lane < self.W:
                mean = means[lane, 0]
                m2 = moments[lane, 0]
            mean, m2 = self._merge_equal_moments(mean, m2, warp_cols, self.W)
            if lane < self.K:
                _, rank, _ = cute.arch.block_idx()
                slot = cute.assume(rank * 2, divby=2)
                cute.arch.store_async_dsmem(
                    inbox.iterator + slot, (mean.bitcast(Int32), m2.bitcast(Int32)), barrier, lane
                )
        cute.arch.mbarrier_wait(barrier, 0)
        offset = Float32(0.0)
        moment = Float32(0.0)
        if lane < self.K:
            offset = inbox[0, lane]
            moment = inbox[1, lane]
        offset, moment = self._merge_equal_moments(offset, moment, self.CTA_COLS, self.K)
        cute.arch.cluster_arrive_relaxed()

        # Keep the rounding correction so normalization can subtract both parts of the mean.
        mean = anchor + offset
        offset_part = mean - anchor
        anchor_part = mean - offset_part
        correction = (anchor - anchor_part) + (offset - offset_part)
        rsigma = rsqrt_approx(moment * Float32(1.0 / self.cfg.N) + epsilon)
        return [pack_f32x2(mean, correction)], [rsigma]

    # LayerNorm statistics are sums of the deviations d = x - c and of d^2 from a pivot c close to
    # the mean, the mean of the row's first 8 values, which every thread of the row computes the
    # same way: mu = c + sum(d) / N and N var = sum(d^2) - sum(d)^2 / N. As in a two-pass
    # algorithm, the rounding of c does not matter, and the cancellation is limited to the
    # factor (mu - c)^2 / var, which is 1/8 on average.

    @cute.jit
    def _ln_pivots(self, tX: cute.Tensor, lrow0: Int32, row0: Int32, M: Int32):
        """The pivot of each of the thread's rows (0 for rows past M)."""
        pivots = []
        for r in cutlass.range_constexpr(self.RPT):
            frag = cute.make_rmem_tensor(cute.make_layout((1, VEC)), dtype=self.cfg.ITYPE)
            frag.fill(0)
            if row0 + r * self.TR < M:
                cute.autovec_copy(cute.local_tile(tX, (1, VEC), (lrow0 + r * self.TR, 0)), frag)
            v = self._x_f32(frag)
            s = v[0]
            for e in cutlass.range_constexpr(1, VEC):
                s = s + v[e]
            pivots.append(s * Float32(1.0 / VEC))
        return pivots

    @cute.jit
    def _ln_stats_from_sums(self, pivots, sums, epsilon: Float32):
        """(mu, rsigma) of each row from the reduced sums of d and d^2."""
        mus = []
        rs = []
        for r in cutlass.range_constexpr(self.RPT):
            mu, rsigma = self._ln_row_stats(pivots[r], sums[0][r], sums[1][r], epsilon)
            mus.append(mu)
            rs.append(rsigma)
        return mus, rs

    @cute.jit
    def _ln_row_stats(self, pivot, sum_d, sum_d2, epsilon: Float32):
        """(mu, rsigma) of a row from its pivot and the sums of d and d^2."""
        mean_d = sum_d * Float32(1.0 / self.cfg.N)
        # Rounding may make it slightly negative; NaN propagates.
        m2 = cute.arch.fmax(sum_d2 - sum_d * mean_d, Float32(0.0), nan=True)
        return pivot + mean_d, rsqrt_approx(m2 * Float32(1.0 / self.cfg.N) + epsilon)

    @cute.jit
    def _stats(
        self,
        xs,
        tX,
        nvalid,
        col0,
        smem,
        row0,
        lrow0,
        warp,
        tr,
        tcl,
        M,
        epsilon: Float32,
        ieee,
        masked: cutlass.Constexpr[bool] = True,
    ):
        """(mu, rsigma) of each of the thread's rows from its registers; mu is [None] * RPT for
        RMSNorm. ieee selects the IEEE rsigma of RMSNorm."""
        if cutlass.const_expr(self.LN and self.ASYNC_ROW_SUMS):
            anchor = Float32(tX[lrow0, self.cfg.N // 2])
            return self._ln_cluster_moments(xs[0], smem, warp, tcl, anchor, epsilon)
        if cutlass.const_expr(self.LN):
            pivots = self._ln_pivots(tX, lrow0, row0, M)
            s1s = []
            s2s = []
            for r in cutlass.range_constexpr(self.RPT):
                c = splat_f32x2(pivots[r])
                s1 = splat_f32x2(Float32(0.0))
                s2 = splat_f32x2(Float32(0.0))
                for j in cutlass.range_constexpr(self.CPT):
                    # Vectors past the row hold zeros, which are not values of the row.
                    if self._valid(j, nvalid, col0 + j * self.COLS_PER_ITER):
                        for x in self._x_pairs(xs[r][j]):
                            d = sub_f32x2(x, c)
                            s1 = add_f32x2(s1, d)
                            s2 = fma_f32x2(d, d, s2)
                s1s.append(sum_f32x2(s1))
                s2s.append(sum_f32x2(s2))
            sums = self._reduce_row_sums([s1s, s2s], smem, warp, tr, tcl)
            return self._ln_stats_from_sums(pivots, sums, epsilon)
        # Sums of squares (idle iterations hold zeros), scaled (see SSQ_SCALE).
        thread_sums = []
        for r in cutlass.range_constexpr(self.RPT):
            plain = self._sum_of_squares([xs[r][j] for j in range(self.CPT)], 1.0)
            scaled = plain * Float32(self.SSQ_SCALE)
            if flag_if_inf(plain) != Int32(0):
                # Overflow of the scaled sum is rare: reload the row's vectors instead of keeping them.
                frags = self._load_row(
                    tX, row0 + r * self.TR, lrow0 + r * self.TR, col0, nvalid, M, masked
                )
                scaled = self._sum_of_squares(frags, self.SSQ_SCALE)
            thread_sums.append(scaled)
        sums = self._reduce_row_sums([thread_sums], smem, warp, tr, tcl)[0]
        return [None] * self.RPT, self._rsigma(sums, epsilon, ieee)

    @cute.jit
    def _sum_of_squares(self, frags, scale: cutlass.Constexpr[float]):
        """The sum of the squares of the values of the fragments, each multiplied by scale (a
        power of two; 1 for the plain sum)."""
        s = splat_f32x2(Float32(0.0))
        for frag in frags:
            for x in self._x_pairs(frag):
                if cutlass.const_expr(scale == 1.0):
                    s = fma_f32x2(x, x, s)
                else:
                    s = fma_f32x2(mul_f32x2(x, splat_f32x2(Float32(scale))), x, s)
        return sum_f32x2(s)

    @cute.jit
    def _rsigma(self, sums, epsilon: Float32, ieee: cutlass.Constexpr[bool]):
        """rsigma of each row from its sum of squares scaled by SSQ_SCALE."""
        return [self._row_rsigma(sums[r], epsilon, ieee) for r in range(self.RPT)]

    @cute.jit
    def _row_rsigma(self, s, epsilon: Float32, ieee: cutlass.Constexpr[bool]):
        """rsigma of a row from its sum of squares scaled by SSQ_SCALE."""
        if cutlass.const_expr(ieee):
            mean = div_rn(s, Float32(self.cfg.N))
        else:
            mean = s * Float32(1.0 / self.cfg.N)
        mean = mean * Float32(1.0 / self.SSQ_SCALE)
        if cutlass.const_expr(ieee):
            return rcp_sqrt_rn(mean + epsilon)
        return nan_if_inf(rsqrt_approx(mean + epsilon), s)

    @cute.jit
    def _store_stats(self, mMu, mus, mRsigma, rs, row0, warp, tcl, rank, M):
        if warp == 0 and tcl == 0 and rank == 0:
            for r in cutlass.range_constexpr(self.RPT):
                row = row0 + r * self.TR
                if row < M:
                    mRsigma[row] = rs[r]
                    if cutlass.const_expr(self.LN):
                        if cutlass.const_expr(self.ASYNC_ROW_SUMS):
                            mean, _ = unpack_f32x2(mus[r])
                            mMu[row] = mean
                        else:
                            mMu[row] = mus[r]

    @cute.jit
    def _cta_amax_to_global(self, amax: Float32, mAmax: cute.Tensor, sAmax: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        warp_amax = warp_max_f32(amax)
        if cutlass.const_expr(self.W > 1):
            if tidx % WARP == 0:
                sAmax[tidx // WARP] = warp_amax
            cute.arch.sync_threads()
            if tidx == 0:
                cta_amax = sAmax[0]
                for w in cutlass.range_constexpr(1, self.W):
                    cta_amax = cute.arch.fmax(cta_amax, sAmax[w])
                cute.arch.atomic_max(
                    cute.recast_ptr(mAmax.iterator, dtype=Int32), cta_amax.bitcast(Int32)
                )
        else:
            if tidx == 0:
                cute.arch.atomic_max(
                    cute.recast_ptr(mAmax.iterator, dtype=Int32), warp_amax.bitcast(Int32)
                )

    @cute.jit
    def _store_u32s(self, view: cute.Tensor, words, lrow: Int32, first_word: Int32):
        """Store consecutive uint32 words (one vector) of a row of a CTA's uint32 tile with one
        vector store."""
        n = len(words)
        frag = cute.make_rmem_tensor(cute.make_layout((1, n)), dtype=Uint32)
        for i in cutlass.range_constexpr(n):
            frag[0, i] = words[i]
        cute.autovec_copy(frag, cute.local_tile(view, (1, n), (lrow, first_word // n)))

    @cute.jit
    def _smem(self):
        # LayerNorm reduces a second statistic.
        red2_size = self.W * self.ROWS if self.LN else 1
        part2_size = self.ROWS if self.LN else 1

        @cute.struct
        class SharedStorage:  # pylint: disable=missing-class-docstring
            red: cute.struct.Align[cute.struct.MemRange[Float32, self.W * self.ROWS], 16]
            part: cute.struct.Align[cute.struct.MemRange[Float32, self.ROWS], 16]
            amax: cute.struct.Align[cute.struct.MemRange[Float32, self.W], 16]
            red2: cute.struct.Align[cute.struct.MemRange[Float32, red2_size], 16]
            part2: cute.struct.Align[cute.struct.MemRange[Float32, part2_size], 16]

        storage = SmemAllocator().allocate(SharedStorage)
        red_layout = cute.make_layout((self.W, self.ROWS), stride=(self.ROWS, 1))
        sRed = storage.red.get_tensor(red_layout)
        sPart = storage.part.get_tensor(cute.make_layout((self.ROWS,)))
        sAmax = storage.amax.get_tensor(cute.make_layout((self.W,)))
        sRed2 = sPart2 = None
        if cutlass.const_expr(self.LN):
            sRed2 = storage.red2.get_tensor(red_layout)
            sPart2 = storage.part2.get_tensor(cute.make_layout((self.ROWS,)))
        inbox = barrier = None
        if cutlass.const_expr(self.ASYNC_ROW_SUMS):
            allocator = SmemAllocator()
            count = 2 if self.LN else 1
            inbox = allocator.allocate_tensor(Float32, cute.make_layout((count, self.K)), 8)
            barrier = allocator.allocate_array(Int64, 1)
        return sRed, sPart, sAmax, sRed2, sPart2, inbox, barrier

    @cute.jit
    def _store_scale_inv(self, mScaleInv, scale, first_block, masked: cutlass.Constexpr[bool]):
        """scale_inv = 1 / scale, written by the first thread of the first CTA of the first
        launch (the IEEE reciprocal, as TE's kernels compute it)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        if tidx == 0 and bidx == 0 and bidy == 0 and first_block == 0:
            mScaleInv[0] = rcp_rn(scale)

    @cute.jit
    def _fp8(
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
        scale: Float32,
        amax: Float32,
        masked: cutlass.Constexpr[bool],
        param_offset=None,
    ):
        """Quantize FP32 y with a tensor scale; update amax for delayed scaling if requested."""
        scale2 = splat_f32x2(scale)
        delayed = self.cfg.FMT == "fp8_delayed"
        tZ = self._rows_tile(mZ, blk, 4)
        for j in cutlass.range_constexpr(self.CPT):
            col = col0 + j * self.COLS_PER_ITER
            if self._valid(j, nvalid, col):
                param_col = col if cutlass.const_expr(param_offset is None) else col - param_offset
                g = self._load_gamma(mGamma, param_col, j=j)
                b = self._load_beta(mBeta, param_col, j=j)
                for r in cutlass.range_constexpr(self.RPT):
                    row = row0 + r * self.TR
                    y = self._normalize_f32(xs[r][j], mus[r], rs[r], g, b)
                    words = quantize_fp8(y, scale2, self.cfg.OTYPE)
                    if row < M:
                        if cutlass.const_expr(delayed and self.cfg.WITH_AMAX):
                            for e in cutlass.range_constexpr(VEC):
                                amax = cute.arch.fmax(amax, fabs_f32(y[e]))
                        self._store_u32s(tZ, words, lrow0 + r * self.TR, col // 4)
        return amax

    @cute.jit
    def _mask_amax(self, amax: Float32, row, M: Int32, col, masked: cutlass.Constexpr[bool]):
        """The amax of a vector, or 0 if its row is past M or the vector past the row, so that
        those blocks get the zero scale of the padding and do not count in their blocks."""
        if cutlass.const_expr(masked):
            amax = keep_if_less(amax, row, M)
        if cutlass.const_expr(self.COL_MASK):
            amax = keep_if_less(amax, col, Int32(self.cfg.N))
        return amax

    @cute.jit
    def _quantize_mxfp8_row(self, y, row, M, col, masked: cutlass.Constexpr[bool]):
        """Four column lanes share the 32-element row block's scale."""
        amax = Float32(0.0)
        for e in cutlass.range_constexpr(VEC):
            amax = self._block_max(amax, fabs_f32(y[e]))
        amax = self._mask_amax(amax, row, M, col, masked)
        amax = self._block_max(amax, cute.arch.shuffle_sync_bfly(amax, offset=self.TR))
        amax = self._block_max(amax, cute.arch.shuffle_sync_bfly(amax, offset=2 * self.TR))
        e8m0, mult = scale_from_amax_f32(amax, self.MAX_NORM_RCP)
        return e8m0, quantize_fp8(y, splat_f32x2(mult), self.cfg.OTYPE)

    @cute.jit
    def _mxfp8_column_scales(self, amaxes, col):
        """Combine per-lane maxima across the row lanes of each column block."""
        e8m0s = []
        mults = []
        for e in cutlass.range_constexpr(VEC):
            amax = amaxes[e]
            if cutlass.const_expr(self.COL_MASK):
                amax = keep_if_less(amax, col, Int32(self.cfg.N))
            offset = 1
            while offset < self.TR:
                amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=offset))
                offset *= 2
            e8m0, mult = scale_from_amax_f32(amax, self.MAX_NORM_RCP)
            e8m0s.append(e8m0)
            mults.append(mult)
        return e8m0s, mults

    @cute.jit
    def _mxfp8_vector(
        self,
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
        masked: cutlass.Constexpr[bool],
        j=None,
    ):
        """MXFP8 quantization of one column vector of the thread's RPT rows, xr[r], into the
        CTA's uint32 tiles of the data. All lanes of a warp take part (the vector may lie past the
        row, or with masked, its rows past M): the data of such vectors is not written, and they
        count as zeros in the block amaxes. Their scaling factors are written as zero padding if
        the scales are GEMM-swizzled, and not at all if they are compact."""
        in_row = self._in_row(col)
        g = self._load_gamma(mGamma, col, in_row, j)
        b = self._load_beta(mBeta, col, in_row, j)
        col_amax = [Float32(0.0)] * VEC
        for r in cutlass.range_constexpr(self.RPT):
            row = row0 + r * self.TR
            lrow = lrow0 + r * self.TR
            y = self._normalize_f32(xr[r], mus[r], rs[r], g, b)
            if cutlass.const_expr(self.cfg.COLWISE):
                if cutlass.const_expr(masked):
                    col_amax = [
                        cute.arch.fmax(col_amax[e], keep_if_less(fabs_f32(y[e]), row, M))
                        for e in range(VEC)
                    ]
                else:
                    col_amax = [cute.arch.fmax(col_amax[e], fabs_f32(y[e])) for e in range(VEC)]
            if cutlass.const_expr(self.cfg.ROWWISE):
                e8m0, words = self._quantize_mxfp8_row(y, row, M, col, masked)
                row_ok = self._row_ok(row, M, masked)
                if row_ok:
                    if in_row:
                        self._store_u32s(tZRow, words, lrow, col // 4)
                if (col // VEC) % 4 == 0:
                    if cutlass.const_expr(self.SWIZZLED_ROW_TILE):
                        self._store_scale(mSRow, r, j, e8m0, row_ok, col, in_row)
                    else:
                        self._store_scale(mSRow, row, col // MXFP8_BLOCK, e8m0, row_ok, col, in_row)
        if cutlass.const_expr(self.cfg.COLWISE):
            e8m0s, mults = self._mxfp8_column_scales(col_amax, col)
            for r in cutlass.range_constexpr(self.RPT):
                y = self._normalize_f32(xr[r], mus[r], rs[r], g, b)
                words = quantize_fp8(y, mults, self.cfg.OTYPE)
                if self._row_ok(row0 + r * self.TR, M, masked):
                    if in_row:
                        self._store_u32s(tZCol, words, lrow0 + r * self.TR, col // 4)
            if lrow0 == 0:
                # The thread of the block's first row writes its scales (a partial block of rows
                # at the end of the tensor has the scales of its rows).
                row_block = row0 // MXFP8_BLOCK
                row_ok = self._row_ok(row0, M, masked)
                for e in cutlass.range_constexpr(VEC):
                    self._store_scale(mSCol, row_block, col + e, e8m0s[e], row_ok, col, in_row)

    @cute.jit
    def _store_scale(self, mS: cute.Tensor, i, j, value, row_ok, col, in_row):
        """Store the scaling factor mS[i, j] of the vector at column col: with compact scales,
        only for the tensor's blocks; with GEMM-swizzled ones, also as zero padding of the 128 x
        128 tiles."""
        if cutlass.const_expr(self.ZERO_PADDING):
            if cutlass.const_expr(self.CTA_ITERS * self.K * self.ITER_COLS > self.N_PADDED):
                if col < Int32(self.N_PADDED):
                    mS[i, j] = value
            else:
                mS[i, j] = value
        else:
            if row_ok:
                if in_row:
                    mS[i, j] = value

    @cute.jit
    def _block_max(self, a: Float32, b: Float32) -> Float32:
        """Row-wise MXFP8 block amax propagates NaN for LayerNorm and ignores it for RMSNorm."""
        return cute.arch.fmax(a, b, nan=self.LN)

    @cute.jit
    def _load_vector(
        self, tX: cute.Tensor, lrow, row, col, M: Int32, masked: cutlass.Constexpr[bool]
    ):
        """One vector of x, zero if (with masked) its row is past M or it lies past the row."""
        frag = cute.make_rmem_tensor(cute.make_layout((1, VEC)), dtype=self.cfg.ITYPE)
        if cutlass.const_expr(not masked and not self.COL_MASK):
            cute.autovec_copy(cute.local_tile(tX, (1, VEC), (lrow, col // VEC)), frag)
        else:
            frag.fill(0)
            if self._row_ok(row, M, masked):
                if self._in_row(col):
                    cute.autovec_copy(cute.local_tile(tX, (1, VEC), (lrow, col // VEC)), frag)
        return frag
