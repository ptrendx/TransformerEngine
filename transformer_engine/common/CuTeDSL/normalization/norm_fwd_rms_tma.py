# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Wide delayed-FP8 RMSNorm with pipelined TMA loads and cluster reduction."""

import cutlass
from cutlass import Float32, Int32, Int64, cute
from cutlass.memory import SmemAllocator

from .norm_bwd import bulk_copy_g2s
from .norm_fwd import NormFwdKernel
from .norm_fwd_common import VEC, WARP, NormFwdLayout


class RmsTmaNormFwdKernel(NormFwdKernel):
    """Thread 0 refills each input slot while the CTA reduces and normalizes the row."""

    def __init__(self, cfg, sm_arch, cluster_size):
        super().__init__(cfg, sm_arch, NormFwdLayout(1, 1, 8, cluster_size))
        complete_tile = not self.PARTIAL and cfg.ITYPE is cfg.WTYPE
        if (
            cfg.IS_LAYERNORM
            or cfg.FMT != "fp8_delayed"
            or not cfg.WITH_AMAX
            or cfg.ROW_LOOP
            or not complete_tile
        ):
            raise ValueError("The RMSNorm TMA pipeline needs equal complete CTA tiles")
        self.CLUSTERS = 36 if self.K == 4 else 15
        self.TILE_BYTES = self.CTA_COLS * cfg.INPUT_BYTES

    def __str__(self):
        return f"{super().__str__()} TMA clusters={self.CLUSTERS}"

    @cute.jit
    def _launch_blocks(self, tensors, stream, M, num_blocks):  # pylint: disable=unused-argument
        x, gamma, _, z, scale_inv, _, scale, _, rsigma, amax, epsilon = tensors
        clusters = cutlass.min(num_blocks, Int32(self.CLUSTERS))
        self.tma_kernel(x, gamma, z, scale_inv, scale, rsigma, amax, epsilon).launch(
            grid=[clusters, self.K, 1],
            block=[self.THREADS, 1, 1],
            cluster=[1, self.K, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def tma_kernel(self, x, gamma, z, scale_inv, scale, rsigma, amax, epsilon):
        """Loop over a cluster's rows with two input and square-sum slots."""
        rows = Int32(x.shape[0])
        cluster, rank, _ = cute.arch.block_idx()
        clusters, _, _ = cute.arch.grid_dim()
        tidx, _, _ = cute.arch.thread_idx()
        rows_per_cluster = cute.ceil_div(rows, clusters)
        begin = cluster * rows_per_cluster
        end = cutlass.min(rows, begin + rows_per_cluster)
        col = rank * self.CTA_COLS

        smem = self._smem()
        allocator = SmemAllocator()
        ring = allocator.allocate_tensor(
            self.cfg.ITYPE,
            cute.make_layout((2, self.CTA_COLS), stride=(self.CTA_COLS, 1)),
            128,
        )
        s_gamma = allocator.allocate_tensor(self.cfg.WTYPE, cute.make_layout((self.CTA_COLS,)), 128)
        inbox = allocator.allocate_tensor(Float32, cute.make_layout((self.K, 2)), 16)
        full = allocator.allocate_array(Int64, 2)
        sums_ready = allocator.allocate_array(Int64, 2)
        gamma_ready = allocator.allocate_array(Int64, 1)
        if tidx == 0:
            for slot in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(full + slot, 1)
                cute.arch.mbarrier_init(sums_ready + slot, 1)
            cute.arch.mbarrier_init(gamma_ready, 1)
            # Bulk loads access the initialized barriers through the async proxy.
            cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.mbarrier_init_fence()
        if tidx == 0:
            for slot in cutlass.range_constexpr(2):
                if begin + slot < end:
                    cute.arch.mbarrier_arrive_and_expect_tx(sums_ready + slot, self.K * 4)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

        if tidx == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(gamma_ready, self.TILE_BYTES)
            bulk_copy_g2s(s_gamma.iterator, gamma.iterator + col, self.TILE_BYTES, gamma_ready)
            for slot in cutlass.range_constexpr(2):
                row = begin + slot
                if row < end:
                    self._prefetch_row(x, ring, full + slot, row, col, Int32(slot))
        self._consume(
            x,
            z,
            scale_inv,
            scale,
            rsigma,
            amax,
            epsilon,
            rows,
            begin,
            end,
            col,
            rank,
            tidx,
            smem,
            ring,
            full,
            inbox,
            sums_ready,
            s_gamma,
            gamma_ready,
        )

        # A peer may still be receiving the last asynchronously stored statistic.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

    @cute.jit
    def _prefetch_row(self, x, ring, barrier, row, col, slot):
        cute.arch.mbarrier_arrive_and_expect_tx(barrier, self.TILE_BYTES)
        offset = Int64(row) * self.cfg.N + Int64(col)
        bulk_copy_g2s(
            ring.iterator + slot * self.CTA_COLS, x.iterator + offset, self.TILE_BYTES, barrier
        )

    @cute.jit
    def _consume(
        self,
        x,
        z,
        scale_inv,
        scale,
        rsigma,
        amax,
        epsilon,
        rows,
        begin,
        end,
        col,
        rank,
        tidx,
        smem,
        ring,
        full,
        inbox,
        sums_ready,
        s_gamma,
        gamma_ready,
    ):
        warp, lane = tidx // WARP, tidx % WARP
        local_col = tidx * VEC
        global_col = col + local_col
        cute.arch.mbarrier_wait(gamma_ready, 0)
        scaling = scale[0]
        self._store_scale_inv(scale_inv, scaling, Int32(0), False)
        max_out = Float32(0.0)
        for row in cutlass.range(begin, end, unroll=1):
            step = row - begin
            slot, phase = step % 2, (step // 2) % 2
            cute.arch.mbarrier_wait(full + slot, phase)
            fragments = []
            for j in cutlass.range_constexpr(self.CPT):
                fragment = cute.make_rmem_tensor(cute.make_layout((1, VEC)), dtype=self.cfg.ITYPE)
                tile_col = local_col + j * self.COLS_PER_ITER
                tile = cute.local_tile(ring, (1, VEC), (slot, tile_col // VEC))
                cute.autovec_copy(tile, fragment)
                fragments.append(fragment)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            if tidx == 0 and row + 2 < end:
                self._prefetch_row(x, ring, full + slot, row + 2, col, slot)

            t_x = self._rows_tile(x, row)
            stats = (*smem, inbox, sums_ready + slot, slot, phase, row + 2 < end)
            means, inverse = self._stats(
                [fragments],
                t_x,
                self.CPT,
                global_col,
                stats,
                row,
                Int32(0),
                warp,
                Int32(0),
                lane,
                rows,
                epsilon,
                False,
            )
            self._store_stats(None, means, rsigma, inverse, row, warp, lane, rank, rows)
            args = (
                [fragments],
                means,
                inverse,
                s_gamma,
                None,
                row,
                Int32(0),
                global_col,
                self.CPT,
                rows,
                row,
            )
            max_out = self._fp8(*args, z, scaling, max_out, False, col)
        self._cta_amax_to_global(max_out, amax, smem[2])

    @cute.jit
    def _reduce_row_sums(self, thread_sums, smem, warp, tr, tcl):
        """Send the CTA's square sum to each peer and recycle the arrival slot."""
        lane = tcl
        inbox, barrier, slot, phase, rearm = smem[-5:]
        value = thread_sums[0][0]
        step = 1
        while step < WARP:
            value += cute.arch.shuffle_sync_bfly(value, offset=step)
            step *= 2
        if lane == 0:
            smem[0][warp, 0] = value
        cute.arch.sync_threads()
        if warp == 0 and lane < self.K:
            partial = smem[0][0, 0]
            for w in cutlass.range_constexpr(1, self.W):
                partial += smem[0][w, 0]
            _, rank, _ = cute.arch.block_idx()
            cute.arch.store_async_dsmem(
                inbox.iterator + slot * self.K + rank, partial.bitcast(Int32), barrier, lane
            )
        cute.arch.mbarrier_wait(barrier, phase)
        total = Float32(0.0)
        if lane < self.K:
            total = inbox[lane, slot]
        step = 1
        while step < self.K:
            total += cute.arch.shuffle_sync_bfly(total, offset=step)
            step *= 2
        if warp == 0 and lane == 0 and rearm:
            # A peer needs this CTA's intervening row before it can reuse our slot.
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, self.K * 4)
        return [[cute.arch.shuffle_sync(total, 0)]]
