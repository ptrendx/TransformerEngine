/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "../common.h"
#include "../utils.cuh"
#include "common.h"

namespace transformer_engine {
namespace normalization {

namespace {

__global__ void __launch_bounds__(1) reduce_amax_kernel(float *amax, const float *value) {
  atomicMaxFloat(amax, *value);
}

}  // namespace

void reduce_amax(float *amax, const float *value, cudaStream_t stream) {
  reduce_amax_kernel<<<1, 1, 0, stream>>>(amax, value);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace normalization
}  // namespace transformer_engine
