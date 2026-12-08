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

// A call, as the decision tables see it. The backward has no output format (kHighPrecision).
struct NormCase {
  NVTE_Norm_Type norm;
  NVTE_Norm_Stage stage;
  NormFwdFormat format;
  bool swizzled;  // MXFP8 scales in the GEMM-swizzled layout
  size_t rows;
  size_t cols;
  DType itype;        // input type
  DType wtype;        // weight type
  bool reserved_sms;  // the call may use fewer SMs than the device has (SM margin)
  DType otype;        // forward output or backward incoming gradient type
};

// The default selection (variables unset) on the current device: whether the CuTeDSL kernels are
// put before the other backends (when the CuTeDSL backend is enabled), and whether cuDNN is put
// before Transformer Engine's kernels. On an architecture without a decision table, the CuTeDSL
// kernels come first and Transformer Engine's kernels before cuDNN.
bool cutedsl_preferred(const NormCase &c, bool zero_centered_gamma);
bool cudnn_preferred(const NormCase &c);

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
};

NormFwdVariant gb200_delayed_fp8_variant(NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma,
                                         const Tensor &z, int available_sms,
                                         bool zero_centered_gamma);

enum class NormBwdVariant { kDefault, kSplitGradients, kTwoGrid, kResident };

NormBwdVariant norm_bwd_variant(NVTE_Norm_Type norm, NVTE_Norm_Stage stage, const Tensor &x,
                                const Tensor &gamma, const Tensor &dz, int multiprocessorCount,
                                bool aligned);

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
// query (empty workspace), which serves the CuTeDSL kernels and the route after them.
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
