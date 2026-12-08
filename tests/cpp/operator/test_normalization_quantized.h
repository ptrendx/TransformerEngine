/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#pragma once

#include <transformer_engine/cast.h>
#include <transformer_engine/recipe.h>

#include <stdexcept>

#include "test_normalization.h"
#include "test_quantization.h"

namespace test {
namespace {

enum class Format {
  kFP8Current,
  kFP8Delayed,
  kFP8Block1D,
  kFP8Block2D,
  kMXFP8,
  kMXFP8Swizzled,
  kNVFP4,
};

constexpr float kFp8DelayedScale = 64.f;  // Some values saturate with E4M3.
constexpr float kFp8DelayedAmax = 0.25f;

inline NVTEScalingMode scaling_mode(const Format format) {
  switch (format) {
    case Format::kFP8Current:
    case Format::kFP8Delayed:
      return NVTE_DELAYED_TENSOR_SCALING;
    case Format::kFP8Block1D:
      return NVTE_BLOCK_SCALING_1D;
    case Format::kFP8Block2D:
      return NVTE_BLOCK_SCALING_2D;
    case Format::kMXFP8:
    case Format::kMXFP8Swizzled:
      return NVTE_MXFP8_1D_SCALING;
    case Format::kNVFP4:
      return NVTE_NVFP4_1D_SCALING;
  }
  throw std::logic_error("Unexpected quantized format");
}

inline Tensor make_quantized_output(const std::string &name, const size_t rows, const size_t cols,
                                    const DType dtype, const Format format, const bool columnwise,
                                    const bool for_norm = true) {
  Tensor z(name, std::vector<size_t>{rows, cols}, dtype, true, columnwise, scaling_mode(format));
  if (format == Format::kFP8Delayed) {
    z.set_scale(kFp8DelayedScale);
    z.set_amax(kFp8DelayedAmax);
  } else if (format == Format::kFP8Current && for_norm) {
    z.set_tensor_scale_nullptr();
    z.set_amax(1e6f);  // Overwritten by normalization.
  } else if (format == Format::kMXFP8Swizzled) {
    z.set_with_gemm_swizzled_scales(true);
  }
  return z;
}

inline void set_nvfp4_amax(Tensor &out, const float amax) {
  out.set_amax(amax);
  if (out.columnwise()) {
    out.set_tensor_amax_columnwise(amax);
  }
}

template <typename T>
const uint8_t *bytes(const T *p) {
  return reinterpret_cast<const uint8_t *>(p);
}

template <typename T>
const T *quantized_cpu_data(Tensor &tensor, const bool columnwise) {
  return columnwise ? tensor.columnwise_cpu_dptr<T>() : tensor.rowwise_cpu_dptr<T>();
}

template <typename T>
void compare_quantized_data(const std::string &name, Tensor &out, Tensor &ref,
                            const bool columnwise) {
  const auto shape = columnwise ? out.columnwise_shape() : out.rowwise_shape();
  compareResults(name, bytes(quantized_cpu_data<T>(out, columnwise)),
                 bytes(quantized_cpu_data<T>(ref, columnwise)), test::bytes(shape, out.dtype()));
}

inline const uint8_t *quantized_cpu_scales(Tensor &tensor, const bool columnwise) {
  return columnwise ? tensor.columnwise_cpu_scale_inv_ptr<uint8_t>()
                    : tensor.rowwise_cpu_scale_inv_ptr<uint8_t>();
}

inline NVTEShape quantized_scale_shape(const Tensor &tensor, const bool columnwise) {
  return columnwise ? tensor.columnwise_scale_inv_shape() : tensor.rowwise_scale_inv_shape();
}

inline void expect_no_cuda_error() {
  const auto sync_err = cudaDeviceSynchronize();
  const auto launch_err = cudaGetLastError();
  const auto err = sync_err == cudaSuccess ? launch_err : sync_err;
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);
}

inline Tensor norm_fwd_high_precision(const NormType norm_type, Tensor &x, Tensor &gamma,
                                      Tensor &beta, const float epsilon, const DType hp_type,
                                      const bool zero_centered_gamma) {
  const size_t rows = x.rowwise_shape().data[0];
  Tensor out("hp", x.rowwise_shape(), hp_type);
  auto [mu, rsigma] = NormStats(norm_type, rows);
  run_norm_fwd(norm_type, x, gamma, beta, epsilon, out, mu, rsigma, sm_count(),
               zero_centered_gamma);
  return out;
}

inline float amax_of(Tensor &hp) {
  Tensor scratch("amax_scratch", std::vector<size_t>{1}, DType::kFloat8E4M3);
  nvte_compute_amax(hp.data(), scratch.data(), 0);
  return scratch.amax();
}

inline void quantize_reference(Tensor &hp, Tensor &out, const Format format,
                               const NVTEQuantizationConfig config = nullptr,
                               const bool row_scaled_nvfp4 = false) {
  if (format == Format::kFP8Current) {
    quantize_fp8_current_scaling(hp, out, config);
    return;
  }
  if (format == Format::kNVFP4 && !row_scaled_nvfp4) {
    set_nvfp4_amax(out, amax_of(hp));
  }
  nvte_quantize_v2(hp.data(), out.data(), config, 0);
}

}  // namespace
}  // namespace test
