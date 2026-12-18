/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file backend_selection.h
 *  \brief Order the eligible backends for a LayerNorm or RMSNorm call.
 */

#ifndef TRANSFORMER_ENGINE_COMMON_NORMALIZATION_BACKEND_SELECTION_H_
#define TRANSFORMER_ENGINE_COMMON_NORMALIZATION_BACKEND_SELECTION_H_

#include <transformer_engine/transformer_engine.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../common.h"
#include "common.h"

namespace transformer_engine {
namespace normalization {

// The output formats of the forward that the decision tables distinguish.
enum class NormFwdFormat {
  kHighPrecision,      // FP32, BF16 or FP16
  kHighPrecisionAmax,  // FP32, BF16 or FP16 with its amax (the normalization of a two-step
                       // quantization, see norm_fwd_quantize.h)
  kFP8Delayed,         // FP8 with a given tensor scale
  kFP8Current,       // FP8 with a tensor scale computed from the amax (see is_fp8_current_scaling)
  kFP8Block,         // block-scaled FP8
  kMXFP8Rowwise,     // MXFP8, row-wise data only
  kMXFP8Columnwise,  // MXFP8 with column-wise data
  kNVFP4,            // NVFP4
};

enum class NormRoute { kCuTeDSL, kCudnn, kTeMXFP8, kTe, kTemporary };

NormFwdFormat norm_fwd_format(const Tensor &z);

// The routes of a forward, in the order in which they are tried. stats: whether the statistics
// are written; config: the quantization config (may be null).
std::vector<NormRoute> norm_fwd_routes(NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma,
                                       const Tensor &z, bool stats, bool zero_centered_gamma,
                                       int multiprocessorCount, NVTEQuantizationConfig config);

enum class NormFwdVariant : uint8_t {
  kDefault,
  kVector4,
  kVector8,
  kPrefetch8,
  kTma4,
  kTma8,
  kEightWarpRow,
  kIndependentWarpRows,
  kScalar,
  kMxfp8Split,
};

// The column pass requires complete 128 x 128 tiles and uses 32-bit offsets.
// Beyond 8192 columns the fused tile no longer fits. For narrower rows the
// split path pays off sooner when paired rows can reuse gamma.
inline bool use_split_mxfp8_shape(size_t rows, size_t cols) {
  const size_t min_rows = cols % 256 == 0 ? 4096 : 8192;
  return cols >= 4096 && cols <= 32768 && cols % 128 == 0 && rows % 128 == 0 &&
         rows <= INT32_MAX / cols && (cols > 8192 || rows >= min_rows);
}

NormFwdVariant bf16_fwd_variant(NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma,
                                const Tensor &z, int available_sms, bool zero_centered_gamma);

enum class NormBwdVariant { kDefault, kSplitGradients, kTwoGrid, kResident };

NormBwdVariant norm_bwd_variant(NVTE_Norm_Type norm, NVTE_Norm_Stage stage, const Tensor &x,
                                const Tensor &gamma, const Tensor &dz, int multiprocessorCount,
                                bool aligned, bool zero_centered_gamma);

// The routes of a backward (stage Backward or BackwardAdd), in the order in which they are tried.
std::vector<NormRoute> norm_bwd_routes(NVTE_Norm_Type norm, NVTE_Norm_Stage stage, const Tensor &x,
                                       const Tensor &gamma, const Tensor &dz, const Tensor *add,
                                       bool zero_centered_gamma, int multiprocessorCount,
                                       NormBwdVariant variant);

// LayerNorm (beta and mu given) or RMSNorm (beta and mu null) forward through the first route of
// norm_fwd_routes that runs, or its workspace query (empty workspace). The arguments are checked
// by the caller. Without statistics (empty rsigma), a route that writes them runs with scratch
// statistics in the workspace (see norm_fwd_scratch_stats).
void norm_fwd_dispatch(NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma,
                       const Tensor *beta, float epsilon, Tensor *z, Tensor *mu, Tensor *rsigma,
                       Tensor *workspace, int multiprocessorCount, bool zero_centered_gamma,
                       NVTEQuantizationConfig config, cudaStream_t stream);

// LayerNorm (mu and dbeta given) or RMSNorm (mu and dbeta null; add given for the stage
// BackwardAdd) backward through the first route of norm_bwd_routes that runs, or its workspace
// query (empty workspace). With unknown alignment the query also covers fallback routes.
void norm_bwd_dispatch(NVTE_Norm_Type norm, NVTE_Norm_Stage stage, const Tensor &dz,
                       const Tensor &x, const Tensor *add, const Tensor *mu, const Tensor &rsigma,
                       const Tensor &gamma, Tensor *dx, Tensor *dgamma, Tensor *dbeta,
                       Tensor *workspace, int multiprocessorCount, bool zero_centered_gamma,
                       cudaStream_t stream);

// The forward and backward of the C API: check the arguments (whose meaning is that of
// norm_fwd_dispatch and norm_bwd_dispatch), then dispatch.
void norm_fwd(NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma, const Tensor *beta,
              float epsilon, Tensor *z, Tensor *mu, Tensor *rsigma, Tensor *workspace,
              int multiprocessorCount, bool zero_centered_gamma, NVTEQuantizationConfig config,
              cudaStream_t stream);
void norm_bwd(NVTE_Norm_Type norm, NVTE_Norm_Stage stage, const Tensor &dz, const Tensor &x,
              const Tensor *add, const Tensor *mu, const Tensor &rsigma, const Tensor &gamma,
              Tensor *dx, Tensor *dgamma, Tensor *dbeta, Tensor *workspace, int multiprocessorCount,
              bool zero_centered_gamma, cudaStream_t stream);

}  // namespace normalization
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_NORMALIZATION_BACKEND_SELECTION_H_
