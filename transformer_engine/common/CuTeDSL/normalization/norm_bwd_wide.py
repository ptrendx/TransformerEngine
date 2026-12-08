# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Wide BF16 LayerNorm backward with independent input and weight-gradient tiles."""

import math
from typing import Optional

import cutlass
from cutlass import cute, Float32, Int32, Int64
from cutlass.memory import SmemAllocator
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from .norm_bwd import NormBwdKernel, NormBwdLayout
from .norm_fwd_common import (
    VEC,
    WARP,
    add_f32x2,
    fma_f32x2,
    ld_dsmem_f32,
    mul_f32x2,
    splat_f32x2,
    sub_f32x2,
    sum_f32x2,
)


class WideLayerNormBwdKernel(NormBwdKernel):
    """Share vectorized accesses and the weight reduction between the wide LayerNorm kernels."""

    def __init__(self, cfg, smem_limit, warps, cluster_size, weight_row_warps, column_tile=None):
        if (
            not cfg.IS_LAYERNORM
            or cfg.WITH_ADD
            or cfg.ALIGN != VEC
            or (cfg.ITYPE, cfg.DZTYPE, cfg.WTYPE) != (cutlass.BFloat16,) * 3
        ):
            raise ValueError("Wide LayerNorm backward requires aligned BF16 inputs and outputs")
        layout = NormBwdLayout(1, 1, warps, 1, cluster_size, 1, 0)
        super().__init__(
            cfg,
            smem_limit=smem_limit,
            layout=layout,
            column_tile=column_tile,
            uses_weight_partials=False,
        )
        self.WEIGHT_ROW_WARPS = weight_row_warps
        self.WEIGHT_COLS = (warps // weight_row_warps) * WARP * VEC
        self.WEIGHT_CLUSTERS = math.ceil(cfg.N / (self.WEIGHT_COLS * self.K))

    @cute.jit
    def _weight_gradients(self, mDz, mX, mMu, mRsigma, mDgamma, mDbeta, tile, rows):
        tidx, _, _ = cute.arch.thread_idx()
        row_warp = tidx // (self.WEIGHT_COLS // VEC)
        tile_col = (tidx % (self.WEIGHT_COLS // VEC)) * VEC
        col = tile * self.WEIGHT_COLS + tile_col
        zero = splat_f32x2(Float32(0.0))
        dg, db = [zero] * (VEC // 2), [zero] * (VEC // 2)
        if col < self.cfg.N:
            for row in cutlass.range(row_warp, rows, self.WEIGHT_ROW_WARPS, unroll=2):
                rs = splat_f32x2(mRsigma[row])
                mu = splat_f32x2(mMu[row]) if cutlass.const_expr(self.LN) else None
                # This reduction can read rows beyond a signed 32-bit element offset.
                x = self._rows_tile(mX, row)
                dz = self._rows_tile(mDz, row)
                xp = self._pairs(self._gmem_vector(x, 0, col), self.cfg.ITYPE)
                dzp = self._pairs(self._gmem_vector(dz, 0, col), self.cfg.DZTYPE)
                for i in cutlass.range_constexpr(VEC // 2):
                    dg[i] = fma_f32x2(dzp[i], self._y(xp[i], mu, rs), dg[i])
                    if cutlass.const_expr(self.LN):
                        db[i] = add_f32x2(db[i], dzp[i])
        dg, db = self._merge_weight_warps(dg, db, tile_col // 2, row_warp)
        if row_warp == 0 and col < self.cfg.N:
            self._store_weight(dg, mDgamma, col)
            if cutlass.const_expr(self.LN):
                self._store_weight(db, mDbeta, col)

    @cute.jit
    def _merge_weight_warps(self, dg, db, col, warp):
        shape = (self.WEIGHT_COLS // 2, self.WEIGHT_ROW_WARPS, self.STATS)
        shared = SmemAllocator().allocate_tensor(Int64, cute.make_layout(shape), 16)
        for i in cutlass.range_constexpr(VEC // 2):
            shared[col + i, warp, 0] = dg[i]
            if cutlass.const_expr(self.LN):
                shared[col + i, warp, 1] = db[i]
        cute.arch.sync_threads()
        if warp == 0:
            for w in cutlass.range_constexpr(1, self.WEIGHT_ROW_WARPS):
                for i in cutlass.range_constexpr(VEC // 2):
                    dg[i] = add_f32x2(dg[i], shared[col + i, w, 0])
                    if cutlass.const_expr(self.LN):
                        db[i] = add_f32x2(db[i], shared[col + i, w, 1])
        return dg, db

    @cute.jit
    def _store_weight(self, accumulators, out, col):
        # All three output types match for this specialization.
        words = []
        for pair in accumulators:
            words.extend(self._dx_words(pair))
        self._store_dx(words, self._dx_view(out, Int32(0)), 0, col)


class SplitGradientsNormBwdKernel(WideLayerNormBwdKernel):
    """Use a cluster for each input-gradient row and separate clusters for weight gradients."""

    def __init__(self, cfg, smem_limit):
        # Use more warps to distribute the wide rows and increase the weight tile.
        warps = 8
        if cfg.N >= 131072:
            warps = 16
        elif cfg.N >= 81920:
            warps = 12
        weight_row_warps = 4 if cfg.N >= 81920 else warps
        super().__init__(cfg, smem_limit, warps, cluster_size=8, weight_row_warps=weight_row_warps)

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
        mDgPart: Optional[cute.Tensor],
        mDbPart: Optional[cute.Tensor],
        stream: CUstream,
    ):
        self.short_grid_kernel(mDz, mX, mMu, mRsigma, mGamma, mDx, mDgamma, mDbeta).launch(
            grid=[mX.shape[0] + self.WEIGHT_CLUSTERS, self.K, 1],
            block=[self.THREADS, 1, 1],
            cluster=[1, self.K, 1],
            stream=stream,
        )

    @cute.kernel
    def short_grid_kernel(
        self,
        mDz: cute.Tensor,
        mX: cute.Tensor,
        mMu: Optional[cute.Tensor],
        mRsigma: cute.Tensor,
        mGamma: cute.Tensor,
        mDx: cute.Tensor,
        mDgamma: cute.Tensor,
        mDbeta: Optional[cute.Tensor],
    ):
        """Assign each cluster to an input-gradient row or a weight-gradient tile."""
        row, rank, _ = cute.arch.block_idx()
        rows = Int32(mX.shape[0])
        if row < rows:
            self._input_gradient(mDz, mX, mMu, mRsigma, mGamma, mDx, row)
        else:
            tile = (row - rows) * self.K + rank
            self._weight_gradients(mDz, mX, mMu, mRsigma, mDgamma, mDbeta, tile, rows)

    @cute.jit
    def _short_row_sums(self, s1, s2, warp, lane):
        stats = [sum_f32x2(s2), sum_f32x2(s1)] if cutlass.const_expr(self.LN) else [sum_f32x2(s2)]
        shared = SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((self.WN, self.STATS), stride=(1, self.WN)), 16
        )
        for i in cutlass.range_constexpr(self.STATS):
            s = stats[i]
            offset = 1
            while offset < WARP:
                s += cute.arch.shuffle_sync_bfly(s, offset=offset)
                offset *= 2
            if lane == 0:
                shared[warp, i] = s
        cute.arch.sync_threads()
        if warp == 0 and lane == 0:
            for i in cutlass.range_constexpr(self.STATS):
                s = shared[0, i]
                for w in cutlass.range_constexpr(1, self.WN):
                    s += shared[w, i]
                shared[0, i] = s
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        for i in cutlass.range_constexpr(self.STATS):
            s = Float32(0.0)
            if lane < self.K:
                s = ld_dsmem_f32(shared.iterator, lane, i * self.WN)
            offset = 1
            while offset < self.K:
                s += cute.arch.shuffle_sync_bfly(s, offset=offset)
                offset *= 2
            stats[i] = cute.arch.shuffle_sync(s, 0)
        cute.arch.cluster_arrive_relaxed()
        return stats

    @cute.jit
    def _input_gradient(self, mDz, mX, mMu, mRsigma, mGamma, mDx, row):
        _, col0, warp, _, _, lane, rank = self._coords()
        nvalid = self._num_valid(warp, rank)
        rs = splat_f32x2(mRsigma[row])
        mu = splat_f32x2(mMu[row]) if cutlass.const_expr(self.LN) else None
        dx = self._dx_view(mDx, row)
        x = self._rows_tile(mX, row)
        dz = self._rows_tile(mDz, row)
        g = cute.make_tensor(mGamma.iterator, cute.make_layout((1, self.cfg.N), stride=(0, 1)))
        s1 = splat_f32x2(Float32(0.0))
        s2 = splat_f32x2(Float32(0.0))
        ys, dys = [], []
        for j in cutlass.range_constexpr(self.CPT):
            col = col0 + j * self.COLS_PER_ITER
            valid = self._valid(j, nvalid) and self._col_ok(col)
            xp = self._pairs(self._gmem_vector(x, 0, col, valid), self.cfg.ITYPE)
            dzp = self._pairs(self._gmem_vector(dz, 0, col, valid), self.cfg.DZTYPE)
            gp = self._gamma_pairs(self._gmem_vector(g, 0, col, valid))
            normalized = [self._y(p, mu, rs) for p in xp]
            dy = [mul_f32x2(gv, dzv) for gv, dzv in zip(gp, dzp)]
            for i in cutlass.range_constexpr(VEC // 2):
                s2 = fma_f32x2(dy[i], normalized[i], s2)
                if cutlass.const_expr(self.LN):
                    s1 = add_f32x2(s1, dy[i])
            ys.append(normalized)
            dys.append(dy)
        sums = self._short_row_sums(s1, s2, warp, lane)
        mdyy = splat_f32x2(sums[0] * Float32(1.0 / self.cfg.N))
        mdy = (
            splat_f32x2(sums[1] * Float32(1.0 / self.cfg.N))
            if cutlass.const_expr(self.LN)
            else None
        )
        for j in cutlass.range_constexpr(self.CPT):
            col = col0 + j * self.COLS_PER_ITER
            if self._valid(j, nvalid) and self._col_ok(col):
                words = []
                for i in cutlass.range_constexpr(VEC // 2):
                    y_pair = ys[j][i]
                    if cutlass.const_expr(self.LN):
                        inner = fma_f32x2(mdyy, y_pair, mdy)
                    else:
                        inner = mul_f32x2(mdyy, y_pair)
                    words.extend(self._dx_words(mul_f32x2(rs, sub_f32x2(dys[j][i], inner))))
                self._store_dx(words, dx, 0, col)
        cute.arch.cluster_wait()


class TwoGridNormBwdKernel(WideLayerNormBwdKernel):
    """Write row partials in the first grid and compute all gradients in the second."""

    def __init__(self, cfg, smem_limit):
        warps, vectors_per_thread = 8, 4
        column_tile = warps * WARP * VEC * vectors_per_thread
        super().__init__(
            cfg, smem_limit, warps, cluster_size=1, weight_row_warps=warps, column_tile=column_tile
        )
        self.ROW_TILES = math.ceil(cfg.N / self.CTA_COLS)
        if self.ROW_TILES > WARP:
            raise ValueError("The layout allows at most one row partial per lane")

    @cute.jit
    def __call__(
        self,
        mDz: cute.Tensor,
        mX: cute.Tensor,
        mMu: cute.Tensor,
        mRsigma: cute.Tensor,
        mGamma: cute.Tensor,
        mAdd: Optional[cute.Tensor],
        mDx: cute.Tensor,
        mDgamma: cute.Tensor,
        mDbeta: cute.Tensor,
        mDgPart: cute.Tensor,
        mDbPart: Optional[cute.Tensor],
        stream: CUstream,
    ):
        rows = mX.shape[0]
        self.row_partials(mDz, mX, mMu, mRsigma, mGamma, mDgPart).launch(
            grid=[rows, self.ROW_TILES, 1], block=[self.THREADS, 1, 1], stream=stream
        )
        self.gradients(mDz, mX, mMu, mRsigma, mGamma, mDx, mDgamma, mDbeta, mDgPart).launch(
            grid=[rows * self.ROW_TILES + self.WEIGHT_CLUSTERS, 1, 1],
            block=[self.THREADS, 1, 1],
            stream=stream,
        )

    @cute.jit
    def _y_and_dy(self, x, dz, gamma, mu, rs, col, valid):
        xp = self._pairs(self._gmem_vector(x, 0, col, valid), self.cfg.ITYPE)
        dzp = self._pairs(self._gmem_vector(dz, 0, col, valid), self.cfg.DZTYPE)
        gp = self._gamma_pairs(self._gmem_vector(gamma, 0, col, valid))
        return [self._y(v, mu, rs) for v in xp], [mul_f32x2(g, d) for g, d in zip(gp, dzp)]

    @cute.jit
    def _sum_warp(self, s):
        step = 1
        while step < WARP:
            s += cute.arch.shuffle_sync_bfly(s, offset=step)
            step *= 2
        return s

    @cute.kernel
    def row_partials(
        self,
        mDz: cute.Tensor,
        mX: cute.Tensor,
        mMu: cute.Tensor,
        mRsigma: cute.Tensor,
        mGamma: cute.Tensor,
        mPartials: cute.Tensor,
    ):
        """Reduce each row tile to partial sums of dy and dy times the normalized input."""
        row, tile, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        lane, warp = tidx % WARP, tidx // WARP
        mu, rs = splat_f32x2(mMu[row]), splat_f32x2(mRsigma[row])
        x, dz = self._rows_tile(mX, row), self._rows_tile(mDz, row)
        gamma = cute.make_tensor(mGamma.iterator, cute.make_layout((1, self.cfg.N), stride=(0, 1)))
        col0 = tile * self.CTA_COLS + tidx * VEC
        sdy, sdyy = splat_f32x2(Float32(0.0)), splat_f32x2(Float32(0.0))
        for j in cutlass.range_constexpr(self.CPT):
            col = col0 + j * self.COLS_PER_ITER
            yp, dyp = self._y_and_dy(x, dz, gamma, mu, rs, col, col < self.cfg.N)
            for i in cutlass.range_constexpr(VEC // 2):
                sdy = add_f32x2(sdy, dyp[i])
                sdyy = fma_f32x2(dyp[i], yp[i], sdyy)
        sums = self._sum_warp(sum_f32x2(sdy)), self._sum_warp(sum_f32x2(sdyy))
        shared = SmemAllocator().allocate_tensor(Float32, cute.make_layout((self.WN, 2)), 16)
        if lane == 0:
            shared[warp, 0] = sums[0]
            shared[warp, 1] = sums[1]
        cute.arch.sync_threads()
        if tidx == 0:
            for stat in cutlass.range_constexpr(2):
                total = shared[0, stat]
                for w in cutlass.range_constexpr(1, self.WN):
                    total += shared[w, stat]
                mPartials[row, tile, stat] = total

    @cute.kernel
    def gradients(
        self,
        mDz: cute.Tensor,
        mX: cute.Tensor,
        mMu: cute.Tensor,
        mRsigma: cute.Tensor,
        mGamma: cute.Tensor,
        mDx: cute.Tensor,
        mDgamma: cute.Tensor,
        mDbeta: cute.Tensor,
        mPartials: cute.Tensor,
    ):
        """Combine row partials for dx and reduce the weight gradients in separate CTAs."""
        block, _, _ = cute.arch.block_idx()
        rows = Int32(mX.shape[0])
        input_tiles = rows * self.ROW_TILES
        if block < input_tiles:
            self._input_tile(
                mDz, mX, mMu, mRsigma, mGamma, mDx, mPartials, block % rows, block // rows
            )
        else:
            self._weight_gradients(
                mDz, mX, mMu, mRsigma, mDgamma, mDbeta, block - input_tiles, rows
            )

    @cute.jit
    def _input_tile(self, mDz, mX, mMu, mRsigma, mGamma, mDx, mPartials, row, tile):
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % WARP
        s1, s2 = Float32(0.0), Float32(0.0)
        if lane < self.ROW_TILES:
            s1, s2 = mPartials[row, lane, 0], mPartials[row, lane, 1]
        mdy = splat_f32x2(self._sum_warp(s1) * Float32(1.0 / self.cfg.N))
        mdyy = splat_f32x2(self._sum_warp(s2) * Float32(1.0 / self.cfg.N))
        mu, rs = splat_f32x2(mMu[row]), splat_f32x2(mRsigma[row])
        x, dz = self._rows_tile(mX, row), self._rows_tile(mDz, row)
        gamma = cute.make_tensor(mGamma.iterator, cute.make_layout((1, self.cfg.N), stride=(0, 1)))
        dx = self._dx_view(mDx, row)
        col0 = tile * self.CTA_COLS + tidx * VEC
        for j in cutlass.range_constexpr(self.CPT):
            col = col0 + j * self.COLS_PER_ITER
            if col < self.cfg.N:
                yp, dyp = self._y_and_dy(x, dz, gamma, mu, rs, col, None)
                words = []
                for y, dy in zip(yp, dyp):
                    correction = fma_f32x2(mdyy, y, mdy)
                    words.extend(self._dx_words(mul_f32x2(rs, sub_f32x2(dy, correction))))
                self._store_dx(words, dx, 0, col)
