/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <type_traits>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#if FP4_TYPE_SUPPORTED
#include <cuda_fp4.h>
#endif

#include <transformer_engine/cast.h>
#include <transformer_engine/swizzle.h>
#include "test_quantization_reference.h"
#include "transformer_engine/transformer_engine.h"

using namespace transformer_engine;
using namespace test;

#if FP4_TYPE_SUPPORTED

namespace {

template <typename OType, typename ScaleType>
void compute_ref_dequantize_nvfp4(const uint8_t *packed_data,
                                  const ScaleType *scales,
                                  const std::vector<float> &amax,
                                  OType *output,
                                  size_t rows,
                                  size_t cols,
                                  size_t scale_stride,
                                  float scale_max) {
    const float factor_inv = 1.0f / (6.0f * scale_max);
    constexpr size_t BLOCK_SIZE = 16;
    const size_t Mread = cols / BLOCK_SIZE;

    for (size_t row = 0; row < rows; ++row) {
        for (size_t block = 0; block < Mread; ++block) {
            const ScaleType scale = scales[row * scale_stride + block];
            const float final_scale =
                static_cast<float>(scale) * (amax.size() == 1 ? amax[0] : amax[row]) * factor_inv;

            const size_t start = row * cols + block * BLOCK_SIZE;
            reference_dequantize_nvfp4_block(packed_data, start, BLOCK_SIZE, final_scale,
                                             output + start);
        }
    }
}

template <typename OutputType>
float compute_amax(test::Tensor &t, size_t rows, size_t cols) {
    t.to_cpu();
    const auto *data = t.rowwise_cpu_dptr<OutputType>();
    return reference_amax(data, rows * cols);
}

struct NVFP4DequantizeTestConfig {
  NVTENVFP44Over6Mode mode = kNVTENVFP44Over6Disabled;
  int scale_max = 0;
};

// Quantize a high-precision input to NVFP4, then dequantize and compare
// against a CPU reference computed from the quantized data.
template <typename OutputType, typename ScaleType = fp8e4m3>
void performTest_dequantize_nvfp4(const size_t rows, const size_t cols,
                                  const bool row_scaled_nvfp4,
                                  const NVTENVFP44Over6Mode mode,
                                  const int scale_max) {
    using namespace test;
    DType otype = TypeInfo<OutputType>::dtype;

    // Tensors
    Tensor input("input", std::vector<size_t>{rows, cols}, otype);
    Tensor quantized("quantized", std::vector<size_t>{rows, cols},
                     DType::kFloat4E2M1, true, false, NVTE_NVFP4_1D_SCALING,
                     TypeInfo<ScaleType>::dtype);
    Tensor output("output", std::vector<size_t>{rows, cols}, otype, true, false);

    // Fill input with random data
    fillCase<fp32>(&input, InputsFillCase::uniform);

    // Configure quantized tensor amax
    size_t amax_size = 1;
    if (scale_max != 0) {
      quantized.set_nvfp4_e4m3_max(scale_max);
      ASSERT_EQ(quantized.nvfp4_e4m3_max(), scale_max);
    }
    if (row_scaled_nvfp4) {
      quantized.set_row_scaled_nvfp4(true);
      amax_size = rows;
    } else if (rows > 0 && cols > 0) {
      quantized.set_amax(compute_amax<OutputType>(input, rows, cols));
    } else {
      quantized.set_amax(0.0f);
    }

    // Quantize
    if (rows > 0 && cols > 0) {
        QuantizationConfigWrapper quant_config;
        quant_config.set_nvfp4_4over6_mode(mode);
        nvte_quantize_v2(input.data(), quantized.data(), quant_config, 0);
        cudaDeviceSynchronize();
        auto err = cudaGetLastError();
        ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);
    }

    // Dequantize
    nvte_dequantize(quantized.data(), output.data(), 0);
    cudaDeviceSynchronize();
    auto err = cudaGetLastError();
    ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

    // Nothing to be done if tensor is empty
    if (rows == 0 && cols == 0) {
      return;
    }

    // Dequantize reference implementation
    quantized.to_cpu();
    const uint8_t *fp4_data =
      reinterpret_cast<const uint8_t *>(quantized.rowwise_cpu_dptr<fp4e2m1>());
    const ScaleType *scales = quantized.rowwise_cpu_scale_inv_ptr<ScaleType>();
    const auto *amax = quantized.cpu_rowwise_amax_ptr<float>();
    const std::vector<float> amax_vals(amax, amax + amax_size);
    const NVTEShape scale_shape = quantized.rowwise_scale_inv_shape();
    const size_t scale_stride = scale_shape.data[scale_shape.ndim - 1];
    std::unique_ptr<OutputType[]> ref_output =
      std::make_unique<OutputType[]>(rows * cols);
    compute_ref_dequantize_nvfp4<OutputType, ScaleType>(
      fp4_data, scales, amax_vals, ref_output.get(),
      rows, cols, scale_stride, reference_nvfp4_scale_max<ScaleType>(scale_max));

    // Compare results from TE and reference impls
    auto [atol, rtol] = getTolerances(otype);
    compareResults("output_nvfp4", output, ref_output.get(), true, atol, rtol);
}

// Dequantize NVFP4 with GEMM-swizzled scales and compare against compact path.
template <typename OutputType, typename ScaleType = fp8e4m3>
void performTest_dequantize_nvfp4_swizzled(const size_t rows, const size_t cols,
                                           const bool row_scaled_nvfp4,
                                           const NVTENVFP44Over6Mode mode,
                                           const int scale_max) {
    using namespace test;
    DType otype = TypeInfo<OutputType>::dtype;

    Tensor input("input", std::vector<size_t>{rows, cols}, otype);
    fillCase<fp32>(&input, InputsFillCase::uniform);

    Tensor quantized_compact("quantized_compact", std::vector<size_t>{rows, cols},
                             DType::kFloat4E2M1, true, false, NVTE_NVFP4_1D_SCALING,
                             TypeInfo<ScaleType>::dtype);
    if (scale_max != 0) {
      quantized_compact.set_nvfp4_e4m3_max(scale_max);
      ASSERT_EQ(quantized_compact.nvfp4_e4m3_max(), scale_max);
    }
    if (row_scaled_nvfp4) {
        quantized_compact.set_row_scaled_nvfp4(true);
    } else if (rows > 0 && cols > 0) {
        quantized_compact.set_amax(compute_amax<OutputType>(input, rows, cols));
    } else {
        quantized_compact.set_amax(0.0f);
    }

    if (rows > 0 && cols > 0) {
        QuantizationConfigWrapper quant_config;
        quant_config.set_nvfp4_4over6_mode(mode);
        nvte_quantize_v2(input.data(), quantized_compact.data(), quant_config, 0);
        cudaDeviceSynchronize();
    }

    // Dequantize with compact scales to get the reference output.
    Tensor output_compact("output_compact", std::vector<size_t>{rows, cols}, otype, true, false);
    nvte_dequantize(quantized_compact.data(), output_compact.data(), 0);
    cudaDeviceSynchronize();

    // Create tensor with same FP4 data but swizzled scales
    Tensor quantized_swizzled("quantized_swizzled", std::vector<size_t>{rows, cols},
                              DType::kFloat4E2M1, true, false, NVTE_NVFP4_1D_SCALING,
                              TypeInfo<ScaleType>::dtype);
    if (scale_max != 0) {
      quantized_swizzled.set_nvfp4_e4m3_max(scale_max);
      ASSERT_EQ(quantized_swizzled.nvfp4_e4m3_max(), scale_max);
    }
    if (row_scaled_nvfp4) {
        quantized_swizzled.set_row_scaled_nvfp4(true);
    } else {
        quantized_swizzled.set_amax(0.0f);
    }
    quantized_swizzled.set_with_gemm_swizzled_scales(true);

    // Copy amax and scale from compact to swizzled before FP4 data,
    // since from_cpu() uploads all CPU buffers (including zero-init data).
    quantized_compact.to_cpu();
    if (row_scaled_nvfp4) {
        const auto *src = quantized_compact.cpu_rowwise_amax_ptr<float>();
        auto *dst = quantized_swizzled.cpu_rowwise_amax_ptr<float>();
        std::copy(src, src + rows, dst);
        quantized_swizzled.from_cpu();
    } else {
        quantized_swizzled.set_amax(quantized_compact.amax());
    }

    // Copy FP4 data after from_cpu() to avoid being overwritten
    const size_t data_bytes = rows * cols / 2;
    if (data_bytes > 0) {
        cudaMemcpy(quantized_swizzled.rowwise_dptr(), quantized_compact.rowwise_dptr(),
                   data_bytes, cudaMemcpyDeviceToDevice);
    }

    // Swizzle scales
    if (data_bytes > 0) {
        nvte_swizzle_scaling_factors(quantized_compact.data(), quantized_swizzled.data(), 0);
    }

    // Dequantize with swizzled scales
    Tensor output_swizzled("output_swizzled", std::vector<size_t>{rows, cols}, otype, true, false);
    nvte_dequantize(quantized_swizzled.data(), output_swizzled.data(), 0);
    cudaDeviceSynchronize();

    auto err = cudaGetLastError();
    ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

    // Read compact output as reference
    const size_t num_elems = rows * cols;
    std::unique_ptr<OutputType[]> ref_output = std::make_unique<OutputType[]>(num_elems);
    if (num_elems > 0) {
        cudaMemcpy(ref_output.get(), output_compact.rowwise_dptr(),
                   num_elems * sizeof(OutputType), cudaMemcpyDeviceToHost);
    }

    auto [atol, rtol] = getTolerances(otype);
    if (num_elems > 0) {
        compareResults("output_nvfp4_swizzled", output_swizzled,
                       ref_output.get(), true, atol, rtol);
    }
}

std::vector<std::pair<size_t, size_t>> nvfp4_tensor_dims = {
    {0, 128},
    {0, 256},
    {32, 32},
    {32, 64},
    {64, 96},
    {128, 128},
    {128, 256},
    {256, 256},
    {256, 512},
    {512, 1024},
    {992, 512},
    {768, 1024},
};

}  // namespace

class DequantizeNVFP4TestSuite : public ::testing::TestWithParam
    <std::tuple<std::pair<size_t, size_t>,
                transformer_engine::DType,
                bool,
                NVFP4DequantizeTestConfig,
                transformer_engine::DType>> {
public:
  static std::string test_name(const testing::TestParamInfo<ParamType> &info) {
    const NVFP4DequantizeTestConfig config = std::get<3>(info.param);
    const bool use_4over6 = config.mode != kNVTENVFP44Over6Disabled;
    std::string name = std::to_string(std::get<0>(info.param).first) + "X" +
                       std::to_string(std::get<0>(info.param).second) + "X" +
                       test::typeName(std::get<1>(info.param)) + "X" +
                       (std::get<2>(info.param) ? "RowScaled" : "PerTensor") + "X" +
                       (use_4over6 ? "FourOverSix" : "Default") + "X" +
                       "ScaleMax" + std::to_string(config.scale_max) + "X" +
                       "Scale" + test::typeName(std::get<4>(info.param));
    return name;
  }
};

TEST_P(DequantizeNVFP4TestSuite, TestDequantizeNVFP4)
{
    if (getDeviceComputeCapability() < blackwellComputeCapability) {
        GTEST_SKIP();
    }

    const auto tensor_size = std::get<0>(GetParam());
    const DType output_type = std::get<1>(GetParam());
    const bool row_scaled_nvfp4 = std::get<2>(GetParam());
    const NVFP4DequantizeTestConfig config = std::get<3>(GetParam());
    const DType scale_type = std::get<4>(GetParam());

    TRANSFORMER_ENGINE_TYPE_SWITCH_FP16_FP32_ONLY(output_type, OutputType,
      switch (scale_type) {
      case transformer_engine::DType::kFloat8E4M3:
        performTest_dequantize_nvfp4<OutputType, fp8e4m3>(
            tensor_size.first, tensor_size.second, row_scaled_nvfp4, config.mode,
            config.scale_max);
        break;
#if CUDA_VERSION >= 13040
      case transformer_engine::DType::kFloat8UE5M3:
        performTest_dequantize_nvfp4<OutputType, fp8ue5m3>(
            tensor_size.first, tensor_size.second, row_scaled_nvfp4, config.mode,
            config.scale_max);
        break;
#endif  // CUDA_VERSION >= 13040
      default:
        NVTE_ERROR("Invalid scale type (", static_cast<int>(scale_type), ".");
      }
    );
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTest,
    DequantizeNVFP4TestSuite,
    ::testing::Combine(
        ::testing::ValuesIn(nvfp4_tensor_dims),
        ::testing::Values(DType::kFloat32, DType::kBFloat16, DType::kFloat16),
        ::testing::Bool(),
        ::testing::Values(NVFP4DequantizeTestConfig{},
                          NVFP4DequantizeTestConfig{kNVTENVFP44Over6MinMAE, 448},
                          NVFP4DequantizeTestConfig{kNVTENVFP44Over6MinMAE, 256}),
        ::testing::Values(DType::kFloat8E4M3)),
    DequantizeNVFP4TestSuite::test_name);

#if CUDA_VERSION >= 13040

INSTANTIATE_TEST_SUITE_P(
    OperatorTestUE5M3Scales,
    DequantizeNVFP4TestSuite,
    ::testing::Combine(
        ::testing::ValuesIn(nvfp4_tensor_dims),
        ::testing::Values(DType::kFloat32, DType::kBFloat16, DType::kFloat16),
        ::testing::Values(false),
        ::testing::Values(NVFP4DequantizeTestConfig{}),
        ::testing::Values(DType::kFloat8UE5M3)),
    DequantizeNVFP4TestSuite::test_name);
#endif

class DequantizeNVFP4SwizzledTestSuite : public ::testing::TestWithParam
    <std::tuple<std::pair<size_t, size_t>,
                transformer_engine::DType,
                bool,
                NVFP4DequantizeTestConfig>> {};

TEST_P(DequantizeNVFP4SwizzledTestSuite, TestDequantizeNVFP4Swizzled)
{
    if (getDeviceComputeCapability() < blackwellComputeCapability) {
        GTEST_SKIP();
    }

    const auto tensor_size = std::get<0>(GetParam());
    const DType output_type = std::get<1>(GetParam());
    const bool row_scaled_nvfp4 = std::get<2>(GetParam());
    const NVFP4DequantizeTestConfig config = std::get<3>(GetParam());

    TRANSFORMER_ENGINE_TYPE_SWITCH_FP16_FP32_ONLY(output_type, OutputType,
        performTest_dequantize_nvfp4_swizzled<OutputType>(
            tensor_size.first, tensor_size.second, row_scaled_nvfp4, config.mode,
            config.scale_max);
    );
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTest,
    DequantizeNVFP4SwizzledTestSuite,
    ::testing::Combine(
        ::testing::ValuesIn(nvfp4_tensor_dims),
        ::testing::Values(DType::kFloat32, DType::kBFloat16, DType::kFloat16),
        ::testing::Bool(),
        ::testing::Values(NVFP4DequantizeTestConfig{},
                          NVFP4DequantizeTestConfig{kNVTENVFP44Over6MinMAE, 448},
                          NVFP4DequantizeTestConfig{kNVTENVFP44Over6MinMAE, 256})),
    [](const testing::TestParamInfo<DequantizeNVFP4SwizzledTestSuite::ParamType>& info)
    {
        const NVFP4DequantizeTestConfig config = std::get<3>(info.param);
        const bool use_4over6 = config.mode != kNVTENVFP44Over6Disabled;
        std::string name = std::to_string(std::get<0>(info.param).first) + "X" +
                           std::to_string(std::get<0>(info.param).second) + "X" +
                           test::typeName(std::get<1>(info.param)) + "X" +
                           (std::get<2>(info.param) ? "RowScaled" : "PerTensor") + "X" +
                           (use_4over6 ? "FourOverSix" : "Default") + "X" +
                           "ScaleMax" + std::to_string(config.scale_max) + "X" +
                           "Swizzled";
        return name;
    }
);

#endif  // FP4_TYPE_SUPPORTED
