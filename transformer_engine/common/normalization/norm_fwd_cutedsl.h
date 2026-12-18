/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file norm_fwd_cutedsl.h
 *  \brief Compile, cache and dispatch CuTeDSL normalization forward kernels through TVM-FFI.
 */

#ifndef TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_FWD_CUTEDSL_H_
#define TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_FWD_CUTEDSL_H_

#include <cuda_runtime.h>
#include <transformer_engine/transpose.h>
#include <tvm/ffi/any.h>
#include <tvm/ffi/function.h>

#include <cstdint>
#include <optional>
#include <string>

#include "../common.h"
#include "../tvm_ffi_bridge.h"
#include "../util/cuda_runtime.h"
#include "backend_selection.h"
#include "common.h"
#include "norm_fwd_occupancy.h"
#include "norm_fwd_quantize.h"

namespace transformer_engine {
namespace cutedsl_backend {

// FP8 with a tensor scale: delayed scaling (the scale is given) or current scaling (the scale is
// computed from the output's amax).
enum class NormOutputFormat : uint32_t {
  kHighPrecision = 0,
  kMXFP8 = 1,
  kNVFP4 = 2,
  kFP8Delayed = 3,
  kFP8Current = 4,
  kNVFP4UE5M3 = 5
};

inline const char *norm_output_format_to_str(NormOutputFormat format) {
  switch (format) {
    case NormOutputFormat::kMXFP8:
      return "mxfp8";
    case NormOutputFormat::kNVFP4:
      return "nvfp4";
    case NormOutputFormat::kNVFP4UE5M3:
      return "nvfp4_ue5m3";
    case NormOutputFormat::kFP8Delayed:
      return "fp8_delayed";
    case NormOutputFormat::kFP8Current:
      return "fp8_current";
    case NormOutputFormat::kHighPrecision:
    default:
      return "high_precision";
  }
}

inline const char *norm_type_to_str(NVTE_Norm_Type norm) {
  return norm == NVTE_Norm_Type::LayerNorm ? "layernorm" : "rmsnorm";
}

struct NormFwdKernel {
  tvm::ffi::Function function;
  NormFwdOccupancy occupancy;

  NormFwdKernel(const tvm::ffi::Function &fn, int64_t launch_code)
      : function(fn), occupancy(launch_code) {}
};

struct NormFwdConfig {
  static constexpr const char *kEntrypointName = "get_norm_fwd_function_v2";

  NVTE_Norm_Type norm;         // LayerNorm or RMSNorm
  DType itype;                 // Input type
  DType wtype;                 // Gamma (and beta) type
  DType otype;                 // Output data type (high precision, FP8 or FP4)
  NormOutputFormat format;     // Output format
  bool rowwise;                // Row-wise output (the only one for high precision)
  bool colwise;                // Column-wise output (quantized formats only)
  bool swizzled;               // Scaling factors in GEMM-swizzled layout
  bool with_amax;              // Amax of the output is written (high precision and NVFP4)
  bool zero_centered_gamma;    // Gamma is stored as gamma - 1
  bool gamma_in_weight_dtype;  // With zero-centered gamma, add 1 in the weight type
  uint32_t cols;               // Hidden size; kernels are specialized for it
  bool row_loop = false;       // Grid limited to the available SMs (reserved SMs)
  uint32_t sm_arch = static_cast<uint32_t>(cuda::sm_arch());
  normalization::NormFwdVariant variant = normalization::NormFwdVariant::kDefault;

  // Bit layout: itype [3:0], wtype [7:4], otype [11:8], format [14:12], flags [21:15],
  // SM architecture [30:22] (9 bits), normalization [31], hidden size [52:32],
  // variant [56:53].
  uint64_t to_id() const {
    static_assert(static_cast<uint32_t>(DType::kNumTypes) <= 16,
                  "DType no longer fits in the 4 bits to_id() gives it.");
    NVTE_CHECK(sm_arch < 512, "SM architecture no longer fits in the 9 bits to_id() gives it.");
    const uint64_t flags = static_cast<uint64_t>(rowwise) | (static_cast<uint64_t>(colwise) << 1) |
                           (static_cast<uint64_t>(swizzled) << 2) |
                           (static_cast<uint64_t>(with_amax) << 3) |
                           (static_cast<uint64_t>(zero_centered_gamma) << 4) |
                           (static_cast<uint64_t>(gamma_in_weight_dtype) << 5) |
                           (static_cast<uint64_t>(row_loop) << 6);
    const uint64_t is_layernorm = norm == NVTE_Norm_Type::LayerNorm;
    return static_cast<uint64_t>(itype) | (static_cast<uint64_t>(wtype) << 4) |
           (static_cast<uint64_t>(otype) << 8) | (static_cast<uint64_t>(format) << 12) |
           (flags << 15) | (static_cast<uint64_t>(sm_arch) << 22) | (is_layernorm << 31) |
           (static_cast<uint64_t>(cols) << 32) | (static_cast<uint64_t>(variant) << 53);
  }

  const NormFwdKernel *get_kernel() const {
    static auto &cache = tvm_ffi_bridge::TVMFFIKernelCache<NormFwdKernel>::create();
    return cache.get_or_load_with_metadata(
        *this, [](const tvm::ffi::Function &fn, int64_t code) { return NormFwdKernel(fn, code); });
  }

  // Globally unique TVM-FFI registry key of the compiled kernel.
  std::string to_key() const {
    std::string key;
    key.reserve(96);  // the longest key
    key.append("cutedsl_")
        .append(norm_type_to_str(norm))
        .append("_fwd_v3_sm")
        .append(std::to_string(sm_arch))
        .append("_")
        .append(to_string(itype))
        .append("_")
        .append(to_string(wtype))
        .append("_")
        .append(to_string(otype))
        .append("_")
        .append(norm_output_format_to_str(format))
        .append("_")
        .append(std::to_string(cols))
        .append("_")
        .append(rowwise ? "1" : "0")
        .append(colwise ? "1" : "0")
        .append(swizzled ? "1" : "0")
        .append(with_amax ? "1" : "0")
        .append(zero_centered_gamma ? "1" : "0")
        .append(gamma_in_weight_dtype ? "1" : "0")
        .append(row_loop ? "1" : "0");
    if (variant != normalization::NormFwdVariant::kDefault) {
      key.append("_variant").append(std::to_string(static_cast<int>(variant)));
    }
    return key;
  }

  int64_t retrieve_func_from_python(const std::string &fn_name) const {
    auto entrypoint = tvm::ffi::Function::GetGlobal(kEntrypointName);
    if (!entrypoint.has_value()) {
      return 0;
    }
    tvm::ffi::Any result = (*entrypoint)(
        tvm::ffi::String(fn_name), tvm::ffi::String(norm_type_to_str(norm)),
        tvm::ffi::String(to_string(itype)), tvm::ffi::String(to_string(wtype)),
        tvm::ffi::String(to_string(otype)), tvm::ffi::String(norm_output_format_to_str(format)),
        rowwise, colwise, swizzled, with_amax, zero_centered_gamma, gamma_in_weight_dtype,
        static_cast<int64_t>(cols), row_loop, static_cast<int64_t>(variant));
    return result.try_cast<int64_t>().value_or(0);
  }
};

// Shape, type and alignment requirements of the CuTeDSL kernels. Returns the configuration, or
// nothing with the reason in *reason if the CuTeDSL kernels cannot produce this output. beta and mu
// are null for RMSNorm, mu and rsigma may have null data (the workspace query).
inline std::optional<NormFwdConfig> make_norm_fwd_cutedsl_config(
    const NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma, const Tensor *beta,
    const Tensor &z, const Tensor *mu, const Tensor *rsigma, const int multiprocessorCount,
    const bool zero_centered_gamma, std::string *reason) {
  const auto [rows, cols] = x.flat_2d_dims();
  const int sm_arch = cuda::sm_arch();
  if (sm_arch != 80 && sm_arch != 86 && sm_arch != 89 && sm_arch != 90 && sm_arch < 100) {
    *reason = "it requires compute capability 8.0, 8.6, 8.9, 9.0 or 10.0 or newer.";
    return std::nullopt;
  }
  if (!is_high_precision_dtype(x.data.dtype)) {
    *reason = "the input must be FP32, BF16 or FP16.";
    return std::nullopt;
  }
  if (!is_high_precision_dtype(gamma.data.dtype)) {
    *reason = "gamma must be FP32, BF16 or FP16.";
    return std::nullopt;
  }
  if (rows == 0) {
    *reason = "the input has no rows.";
    return std::nullopt;
  }
  if (rows > static_cast<size_t>(INT32_MAX)) {
    *reason = "the input has 2^31 rows or more.";
    return std::nullopt;
  }
  if (cols == 0 || cols > (1u << 20)) {
    *reason = "the hidden size must be positive and at most 2^20.";
    return std::nullopt;
  }
  const bool high_precision =
      is_high_precision_dtype(z.data.dtype) && z.scaling_mode == NVTE_DELAYED_TENSOR_SCALING;
  const bool vector_aligned =
      cols % 8 == 0 && is_aligned_ptr(x.data.dptr, 16) && is_aligned_ptr(gamma.data.dptr, 16) &&
      (beta == nullptr || is_aligned_ptr(beta->data.dptr, 16)) && is_aligned_ptr(z.data.dptr, 16) &&
      is_aligned_ptr(z.columnwise_data.dptr, 16);
  if (!vector_aligned) {
    if (!high_precision) {
      *reason =
          "fused quantized output requires a hidden size divisible by 8 and 16-byte "
          "alignment of the input, affine parameters and output data.";
      return std::nullopt;
    }
    const auto element_aligned = [](const SimpleTensor &t) {
      return is_aligned_ptr(t.dptr, typeToSize(t.dtype));
    };
    if (!element_aligned(x.data) || !element_aligned(gamma.data) ||
        (beta != nullptr && !element_aligned(beta->data)) || !element_aligned(z.data)) {
      *reason = "the input, affine parameters and output data must be element-aligned.";
      return std::nullopt;
    }
  }
  // Statistics, scaling factors, scale and amax are compiled with 4-byte alignment.
  if ((mu != nullptr && !is_aligned_ptr(mu->data.dptr, 4)) ||
      (rsigma != nullptr && !is_aligned_ptr(rsigma->data.dptr, 4)) ||
      !is_aligned_ptr(z.scale_inv.dptr, 4) || !is_aligned_ptr(z.columnwise_scale_inv.dptr, 4) ||
      !is_aligned_ptr(z.scale.dptr, 4) || !is_aligned_ptr(z.amax.dptr, 4)) {
    *reason = "the statistics, scaling factors, scale and amax must be 4-byte aligned.";
    return std::nullopt;
  }
  NormFwdConfig config{};
  config.norm = norm;
  if (!vector_aligned) config.variant = normalization::NormFwdVariant::kScalar;
  config.itype = x.data.dtype;
  config.wtype = gamma.data.dtype;
  config.cols = static_cast<uint32_t>(cols);
  config.zero_centered_gamma = zero_centered_gamma;
  config.gamma_in_weight_dtype =
      zero_centered_gamma && normalization::use_zero_centered_gamma_in_weight_dtype();
  config.rowwise = z.has_data();
  config.colwise = z.has_columnwise_data();
  config.swizzled = z.with_gemm_swizzled_scales;
  // With reserved SMs, a bounded grid loops over row blocks.
  config.row_loop = multiprocessorCount > 0 && multiprocessorCount < cuda::sm_count();

  if (is_mxfp8_scaling(z.scaling_mode)) {
    config.format = NormOutputFormat::kMXFP8;
    config.otype = config.rowwise ? z.data.dtype : z.columnwise_data.dtype;
    config.with_amax = false;
    if ((!config.rowwise && !config.colwise) || !is_fp8_dtype(config.otype) ||
        (config.rowwise && config.colwise && z.data.dtype != z.columnwise_data.dtype)) {
      *reason = "the MXFP8 output needs FP8 data of one type, row-wise and/or column-wise.";
      return std::nullopt;
    }
    // The column pass packs scales for complete 128 x 128 tiles and uses 32-bit offsets.
    if (sm_arch == 107 && norm == NVTE_Norm_Type::RMSNorm && config.rowwise && config.colwise &&
        !config.row_loop && !zero_centered_gamma && config.itype == DType::kBFloat16 &&
        config.wtype == DType::kBFloat16 && config.otype == DType::kFloat8E4M3 && rows >= 8192 &&
        rows % 128 == 0 && cols >= 4096 && cols <= 32768 && cols % 128 == 0 &&
        rows <= INT32_MAX / cols) {
      config.variant = normalization::NormFwdVariant::kMxfp8Split;
    }
  } else if (is_nvfp4_scaling(z.scaling_mode)) {
    const bool ue5m3 = z.scale_inv.dtype == DType::kFloat8UE5M3;
    config.format = ue5m3 ? NormOutputFormat::kNVFP4UE5M3 : NormOutputFormat::kNVFP4;
    config.otype = DType::kFloat4E2M1;
    config.with_amax = z.amax.dptr != nullptr;
    if (!config.rowwise || config.colwise) {
      *reason =
          "NVFP4 output must be row-wise only (column-wise data is quantized from a temporary).";
      return std::nullopt;
    }
    if (ue5m3 && (sm_arch != 107 || CUDA_VERSION < 13040)) {
      *reason = "NVFP4 with UE5M3 scales requires compute capability 10.7 and CUDA 13.4 or newer.";
      return std::nullopt;
    }
    if (config.swizzled || z.row_scaled_nvfp4 ||
        (!ue5m3 && z.scale_inv.dtype != DType::kFloat8E4M3) ||
        z.get_nvfp4_scale_max() != (ue5m3 ? 114688 : 448)) {
      *reason = "NVFP4 output requires compact E4M3 or UE5M3 block scales with their full range.";
      return std::nullopt;
    }
    if (!config.with_amax && (!ue5m3 || z.columnwise_amax.dptr != nullptr)) {
      *reason = "Single-level NVFP4 requires UE5M3 scales and no global amax.";
      return std::nullopt;
    }
  } else if (is_fp8_dtype(z.data.dtype) && z.scaling_mode == NVTE_DELAYED_TENSOR_SCALING) {
    if (sm_arch < 89) {
      *reason = "tensor-scaled FP8 output requires compute capability 8.9 or newer.";
      return std::nullopt;
    }
    // Per-tensor FP8 uses the same scale for both views, so a transpose supplies column-wise data.
    config.otype = z.data.dtype;
    config.colwise = false;
    config.swizzled = false;
    if (z.scale_inv.dptr == nullptr) {
      *reason = "FP8 output with a tensor scale requires a scale_inv tensor.";
      return std::nullopt;
    }
    if (z.scale.dptr != nullptr) {
      config.format = NormOutputFormat::kFP8Delayed;
      config.with_amax = z.amax.dptr != nullptr;
    } else if (normalization::is_fp8_current_scaling(z)) {
      config.format = NormOutputFormat::kFP8Current;
      config.with_amax = true;
    } else {
      *reason = "FP8 output requires a scale (delayed scaling) or an amax (current scaling).";
      return std::nullopt;
    }
  } else if (high_precision) {
    config.format = NormOutputFormat::kHighPrecision;
    config.otype = z.data.dtype;
    config.with_amax = z.amax.dptr != nullptr;
    config.colwise = false;
    config.swizzled = false;
    if (vector_aligned && sm_arch == 107 && cols == 8192 && !config.row_loop && !config.with_amax &&
        config.itype == DType::kFloat32 && config.wtype == DType::kBFloat16 &&
        config.otype == DType::kBFloat16) {
      // Eight warps reduce register pressure once there are two waves of four CTAs per SM.
      const int sms = multiprocessorCount > 0 ? multiprocessorCount : cuda::sm_count();
      if (sms > 0 && rows >= 8 * static_cast<size_t>(sms)) {
        config.variant = normalization::NormFwdVariant::kEightWarpRow;
      }
    }
  } else {
    *reason = "the output must be FP32, BF16, FP16, FP8 with a tensor scale, MXFP8 or NVFP4.";
    return std::nullopt;
  }
  if (sm_arch < 100 &&
      (config.format == NormOutputFormat::kMXFP8 || config.format == NormOutputFormat::kNVFP4)) {
    *reason = "MXFP8 and NVFP4 outputs require compute capability 10.0 or newer.";
    return std::nullopt;
  }
  if (config.variant == normalization::NormFwdVariant::kDefault &&
      (config.format == NormOutputFormat::kHighPrecision ||
       config.format == NormOutputFormat::kFP8Delayed)) {
    config.variant = normalization::bf16_fwd_variant(norm, x, gamma, z, multiprocessorCount,
                                                     zero_centered_gamma);
  }
  return config;
}

// Fetch or compile the forward kernel. Unsupported arguments return no kernel and set *reason.
inline const NormFwdKernel *get_norm_fwd_cutedsl_kernel(
    const NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma, const Tensor *beta,
    const Tensor &z, const Tensor *mu, const Tensor *rsigma, const int multiprocessorCount,
    const bool zero_centered_gamma, std::optional<NormFwdConfig> *config, std::string *reason) {
  *config = make_norm_fwd_cutedsl_config(norm, x, gamma, beta, z, mu, rsigma, multiprocessorCount,
                                         zero_centered_gamma, reason);
  if (!config->has_value()) {
    return nullptr;
  }
  const NormFwdKernel *kernel = (*config)->get_kernel();
  using Variant = normalization::NormFwdVariant;
  if (kernel == nullptr && (*config)->variant != Variant::kDefault &&
      (*config)->variant != Variant::kScalar) {
    (*config)->variant = Variant::kDefault;
    kernel = (*config)->get_kernel();
  }
  if (kernel == nullptr && (*config)->format == NormOutputFormat::kHighPrecision &&
      (*config)->variant != Variant::kScalar) {
    // The vector layout cannot hold some wide rows, especially on pre-Hopper devices.
    (*config)->variant = Variant::kScalar;
    kernel = (*config)->get_kernel();
  }
  if (kernel == nullptr) {
    if (tvm_ffi_bridge::TVMFFICentral::getInstance().get_tvm_ffi_available()) {
      *reason = "no kernel could be compiled for configuration " + (*config)->to_key() +
                " (see the transformer_engine.cutedsl log).";
    } else {
      *reason = "the TVM-FFI library or the CuTeDSL Python package could not be loaded.";
    }
  }
  return kernel;
}

// The query compiles the kernel and checks whether the forward can run without workspace.
// Execute under the same configuration since a fallback can require a larger workspace.
inline bool norm_fwd_cutedsl_workspace_query(const NVTE_Norm_Type norm, const Tensor &x,
                                             const Tensor &gamma, const Tensor *beta,
                                             const Tensor &z, const Tensor *mu,
                                             const Tensor *rsigma, const int multiprocessorCount,
                                             const bool zero_centered_gamma, std::string *reason) {
  // Compilation and CUDA occupancy queries require a current CUDA context.
  checkCuDriverContext(nullptr);
  std::optional<NormFwdConfig> config;
  if (get_norm_fwd_cutedsl_kernel(norm, x, gamma, beta, z, mu, rsigma, multiprocessorCount,
                                  zero_centered_gamma, &config, reason)) {
    return true;
  }
  tvm_ffi_bridge::report_cutedsl_not_chosen(
      normalization::norm_op_name(norm, normalization::NVTE_Norm_Stage::Forward), ": ", *reason);
  return false;
}

// LayerNorm (with beta and mu) or RMSNorm (beta and mu null) forward with the CuTeDSL kernels,
// with any workspace (they use none). If CuTeDSL declines, report *reason and return false so the
// caller can fall back, unless reporting is configured to raise an error.
inline bool norm_fwd_cutedsl(const NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma,
                             const Tensor *beta, const float epsilon, Tensor *z, Tensor *mu,
                             Tensor *rsigma, const int multiprocessorCount,
                             const bool zero_centered_gamma, cudaStream_t stream,
                             std::string *reason) {
  using tvm_ffi_bridge::DLTensorWrapper;
  std::optional<NormFwdConfig> config;
  checkCuDriverContext(stream);
  const NormFwdKernel *kernel =
      get_norm_fwd_cutedsl_kernel(norm, x, gamma, beta, *z, mu, rsigma, multiprocessorCount,
                                  zero_centered_gamma, &config, reason);
  if (kernel == nullptr) {
    tvm_ffi_bridge::report_cutedsl_not_chosen(
        normalization::norm_op_name(norm, normalization::NVTE_Norm_Stage::Forward), ": ", *reason);
    return false;
  }

  const int32_t device = cuda::current_device();
  DLTensorWrapper mX(x.data, true, device);
  DLTensorWrapper mGamma(gamma.data, false, device);
  DLTensorWrapper mRsigma(rsigma->data, false, device);
  DLTensorWrapper mBeta, mMu, mZRow, mSRow, mZCol, mSCol, mAmax;
  if (norm == NVTE_Norm_Type::LayerNorm) {
    mBeta = DLTensorWrapper(beta->data, false, device);
    mMu = DLTensorWrapper(mu->data, false, device);
  }
  const bool tensor_scaled = config->format == NormOutputFormat::kFP8Delayed ||
                             config->format == NormOutputFormat::kFP8Current;
  // The single values of a tensor scale (whatever their shape) as (1,) tensors.
  const auto single = [](SimpleTensor t) {
    t.shape = {1};
    return t;
  };
  if (config->rowwise) {
    mZRow = DLTensorWrapper(z->data, true, device);
    if (tensor_scaled) {
      mSRow = DLTensorWrapper(single(z->scale_inv), false, device);
    } else if (config->format != NormOutputFormat::kHighPrecision) {
      // DLPack has no UE5M3 dtype. The compiled NVFP4 kernel stores scale bytes.
      NVTEBasicTensor scales = z->scale_inv;
      if (is_nvfp4_scaling(z->scaling_mode)) scales.dtype = kNVTEByte;
      mSRow = DLTensorWrapper(scales, true, device);
    }
  }
  if (config->colwise) {
    mZCol = DLTensorWrapper(z->columnwise_data, true, device);
    mSCol = DLTensorWrapper(z->columnwise_scale_inv, true, device);
  }
  if (config->format == NormOutputFormat::kFP8Delayed) {
    mSCol = DLTensorWrapper(single(z->scale), false, device);
  }
  if (config->with_amax) {
    mAmax = DLTensorWrapper(single(z->amax), false, device);
  }
  const bool nvfp4_amax = is_nvfp4_scaling(z->scaling_mode) && config->with_amax;
  if (nvfp4_amax || config->format == NormOutputFormat::kFP8Current) {
    // Delayed scaling accumulates into the caller's amax across calls.
    NVTE_CHECK_CUDA(cudaMemsetAsync(z->amax.dptr, 0, sizeof(float), stream));
  }
  const int32_t sm_count = multiprocessorCount > 0 ? multiprocessorCount : cuda::sm_count();
  kernel->occupancy.launch(device, stream, [&](NormFwdCtaBudgets budgets, CUstream launch_stream) {
    kernel->function(&mX, &mGamma, &mBeta, &mZRow, &mSRow, &mZCol, &mSCol, &mMu, &mRsigma, &mAmax,
                     epsilon, sm_count, budgets[0], budgets[1], static_cast<void *>(launch_stream));
  });
  if (nvfp4_amax && z->columnwise_amax.dptr != nullptr && z->columnwise_amax.dptr != z->amax.dptr) {
    NVTE_CHECK_CUDA(cudaMemcpyAsync(z->columnwise_amax.dptr, z->amax.dptr, sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
  }
  if (tensor_scaled && z->has_columnwise_data()) {
    normalization::norm_fwd_transpose_fp8(z, stream);
  }
  return true;
}

}  // namespace cutedsl_backend
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_FWD_CUTEDSL_H_
