/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "../test_common.h"

namespace test {

inline float reference_fp8_scale(float amax, float fp8_max, float epsilon = 0.f) {
  if (amax <= epsilon) {
    amax = epsilon;
  }
  if (std::isinf(amax) || amax == 0.f) {
    return 1.f;
  }
  const float scale = fp8_max / amax;
  if (std::isinf(scale)) {
    return std::numeric_limits<float>::max();
  }
  return std::isnan(scale) ? 1.f : scale;
}

template <typename InputType>
float reference_amax(const InputType *input, size_t count, float amax = 0.f) {
  for (size_t i = 0; i < count; ++i) {
    amax = fmaxf(amax, fabsf(static_cast<float>(input[i])));
  }
  return amax;
}

template <typename InputType, typename OutputType>
void reference_scale_and_cast(const InputType *input, OutputType *output, size_t count, float scale,
                              float *amax = nullptr) {
  float max_value = amax == nullptr ? 0.f : *amax;
  for (size_t i = 0; i < count; ++i) {
    const float value = static_cast<float>(input[i]);
    if (amax != nullptr) {
      max_value = fmaxf(max_value, fabsf(value));
    }
    output[i] = static_cast<OutputType>(value * scale);
  }
  if (amax != nullptr) {
    *amax = max_value;
  }
}

template <typename T>
std::vector<T> reference_transpose(const T *input, size_t rows, size_t cols) {
  std::vector<T> output(rows * cols);
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      output[j * rows + i] = input[i * cols + j];
    }
  }
  return output;
}

// GEMM's 128-by-4 tiled scale layout. i and j are in the logical scale matrix as read by GEMM.
inline size_t reference_swizzled_scale_index(size_t i, size_t j, size_t tiles_along_columns) {
  return ((i / 128) * tiles_along_columns + j / 4) * 512 + (i % 32) * 16 + ((i % 128) / 32) * 4 +
         j % 4;
}

inline size_t reference_mxfp8_scale_index(const NVTEShape &shape, bool columnwise, bool swizzled,
                                          size_t i, size_t j) {
  if (!swizzled) {
    return i * shape.data[1] + j;
  }
  // GEMM transposes the compact columnwise scale matrix.
  return columnwise ? reference_swizzled_scale_index(j, i, shape.data[0] / 4)
                    : reference_swizzled_scale_index(i, j, shape.data[1] / 4);
}

template <typename InputType, typename OutputType>
void reference_dequantize_mxfp8(const InputType *input, OutputType *output, const fp8e8m0 *scales,
                                size_t rows, size_t cols, size_t block_rows, size_t block_cols,
                                const NVTEShape &scale_shape, bool swizzled = false) {
  if (rows == 0 || cols == 0) {
    return;
  }
  std::vector<float> decoded(product(scale_shape));
  std::transform(scales, scales + decoded.size(), decoded.begin(), [](fp8e8m0 scale) {
    return exp2f(static_cast<float>(scale) - FP32_EXPONENT_BIAS);
  });
#pragma omp parallel for proc_bind(spread) schedule(static)
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      const size_t scale_idx = reference_mxfp8_scale_index(scale_shape, block_rows != 1, swizzled,
                                                           i / block_rows, j / block_cols);
      const size_t idx = i * cols + j;
      output[idx] = static_cast<OutputType>(static_cast<float>(input[idx]) * decoded[scale_idx]);
    }
  }
}

#if FP4_TYPE_SUPPORTED

inline float2 reference_decode_fp4_pair(uint8_t packed) {
  const __half2 pair(__nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1));
  return {static_cast<float>(pair.x), static_cast<float>(pair.y)};
}

template <typename OutputType>
void reference_dequantize_nvfp4_block(const uint8_t *data, size_t start, size_t count, float scale,
                                      OutputType *output) {
  // Packed data are a flat array. A partial block may start or end on a half-byte.
  for (size_t i = 0; i < count; ++i) {
    const size_t index = start + i;
    const auto pair = reference_decode_fp4_pair(data[index / 2]);
    output[i] = static_cast<OutputType>((index % 2 == 0 ? pair.x : pair.y) * scale);
  }
}

template <typename ScaleType>
constexpr float reference_nvfp4_scale_max(int scale_max = 0) {
  static_assert(std::is_same_v<ScaleType, fp8e4m3>
#if CUDA_VERSION >= 13040
                    || std::is_same_v<ScaleType, fp8ue5m3>
#endif
                ,
                "Unsupported NVFP4 scale type.");
  if (scale_max != 0) {
    return static_cast<float>(scale_max);
  }
  return std::is_same_v<ScaleType, fp8e4m3> ? 448.f : 114688.f;
}

#endif  // FP4_TYPE_SUPPORTED

}  // namespace test
