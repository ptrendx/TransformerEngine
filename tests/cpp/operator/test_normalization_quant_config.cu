/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

// Compare staged normalization and quantization against separate calls. The C entry points
// with omitted, null and default quantization configs must agree bit for bit.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <transformer_engine/cast.h>
#include <transformer_engine/normalization.h>
#include <transformer_engine/recipe.h>
#include <transformer_engine/transformer_engine.h>

#include <string>
#include <vector>

#include "../test_common.h"
#include "test_normalization_quantized.h"

using namespace transformer_engine;
using namespace test;

namespace {

enum class Option {
  None,
  Pow2,
  AmaxEpsilon,
  Pow2AndEpsilon,
  TwoDimensional,
  StochasticRounding,
  FourOverSixMAE,
  FourOverSixMSE,
  FastMath,
  Noop,
  NoopSet,  // a noop flag that skips the quantization
  RowScaled,
};

struct QuantCase {
  NormType norm;
  Format format;
  Option option;
  size_t rows;
  size_t cols;
  bool columnwise;   // row-wise and column-wise data (MXFP8 and NVFP4)
  bool empty_stats;  // no mu and rsigma
};

Tensor make_output(const QuantCase &c, const bool for_norm = true) {
  const bool nvfp4 = c.format == Format::kNVFP4;
  const auto dtype = nvfp4 ? DType::kFloat4E2M1 : DType::kFloat8E4M3;
  Tensor z = make_quantized_output("z", c.rows, c.cols, dtype, c.format, c.columnwise, for_norm);
  if (c.format == Format::kFP8Current && c.option == Option::None) {
    z.set_amax(0.f);
  }
  if (nvfp4) {
    if (c.option == Option::RowScaled) {
      z.set_row_scaled_nvfp4(true);
    } else if (c.option == Option::FourOverSixMAE || c.option == Option::FourOverSixMSE) {
      z.set_nvfp4_e4m3_max(256);
    } else if (c.option == Option::NoopSet || c.option == Option::None) {
      set_nvfp4_amax(z, c.option == Option::NoopSet ? 7.f : 0.f);
    }
  }
  return z;
}

// The quantization config of a case (rng_state and noop outlive it).
void set_config(const QuantCase &c, QuantizationConfigWrapper &config, Tensor &rng_state,
                Tensor &noop) {
  switch (c.option) {
    case Option::Pow2:
      config.set_force_pow_2_scales(true);
      break;
    case Option::AmaxEpsilon:
      config.set_amax_epsilon(4.f);
      break;
    case Option::Pow2AndEpsilon:
      config.set_force_pow_2_scales(true);
      config.set_amax_epsilon(4.f);
      break;
    case Option::TwoDimensional:
      if (c.format == Format::kNVFP4) {
        config.set_nvfp4_2d_quantization(true);
      } else {
        config.set_mxfp8_2d_quantization(true);
      }
      break;
    case Option::StochasticRounding:
      config.set_stochastic_rounding(true);
      config.set_rng_state(rng_state.data());
      break;
    case Option::FourOverSixMAE:
      config.set_nvfp4_4over6_mode(kNVTENVFP44Over6MinMAE);
      break;
    case Option::FourOverSixMSE:
      config.set_nvfp4_4over6_mode(kNVTENVFP44Over6MinMSE);
      break;
    case Option::FastMath:
      config.set_use_fast_math(true);
      break;
    case Option::Noop:
    case Option::NoopSet:
      config.set_noop_tensor(noop.data());
      break;
    case Option::None:
    case Option::RowScaled:
      break;
  }
}

Tensor make_rng_state() {
  Tensor rng_state("rng_state", std::vector<size_t>{2}, DType::kInt64);
  rng_state.rowwise_cpu_dptr<int64_t>()[0] = 123;  // rng_seed
  rng_state.rowwise_cpu_dptr<int64_t>()[1] = 321;  // rng_sequence
  rng_state.from_cpu();
  return rng_state;
}

// A noop flag that lets the quantization run (0) or skips it (1).
Tensor make_noop(const float value) {
  Tensor noop("noop", std::vector<size_t>{1}, DType::kFloat32);
  noop.rowwise_cpu_dptr<float>()[0] = value;
  noop.from_cpu();
  return noop;
}

// Data, inverse scales (including padding) and amax must match byte for byte.
template <typename T>
void expect_same_output(const std::string &what, Tensor &out, Tensor &ref) {
  out.to_cpu();
  ref.to_cpu();
  const auto mode = out.scaling_mode();
  const bool nvfp4 = mode == NVTE_NVFP4_1D_SCALING;
  const auto scale_type = nvfp4 || mode == NVTE_MXFP8_1D_SCALING ? DType::kByte : DType::kFloat32;
  for (const bool columnwise : {false, true}) {
    if (columnwise && !out.columnwise()) {
      break;
    }
    const std::string name = what + (columnwise ? " columnwise" : "");
    compare_quantized_data<T>(name + " data", out, ref, columnwise);
    compareResults(name + " scale_inv", quantized_cpu_scales(out, columnwise),
                   quantized_cpu_scales(ref, columnwise),
                   test::bytes(quantized_scale_shape(out, columnwise), scale_type));
  }
  if (nvfp4 || mode == NVTE_DELAYED_TENSOR_SCALING) {
    ASSERT_EQ(out.rowwise_amax_size(), ref.rowwise_amax_size()) << what << " amax size";
    compareResults(what + " amax", bytes(out.cpu_rowwise_amax_ptr<float>()),
                   bytes(ref.cpu_rowwise_amax_ptr<float>()),
                   out.rowwise_amax_size() * sizeof(float));
    if (nvfp4 && out.columnwise() && out.rowwise_amax_size() == 1) {
      EXPECT_EQ(out.amax_columnwise(), ref.amax_columnwise()) << what << " columnwise amax";
    }
  }
}

void expect_same(const std::string &what, Tensor &out, Tensor &ref) {
#if FP4_TYPE_SUPPORTED
  if (out.dtype() == DType::kFloat4E2M1) {
    expect_same_output<fp4e2m1>(what, out, ref);
    return;
  }
#endif
  expect_same_output<fp8e4m3>(what, out, ref);
}

void performQuantTest(const QuantCase &c) {
  if (getDeviceComputeCapability() < blackwellComputeCapability) {
    GTEST_SKIP() << "MXFP8 and NVFP4 need Blackwell";
  }
  // Both computations normalize with one backend (cuDNN disabled): backends round the normalized
  // values differently.
  const CudnnNormSelection cudnn_disabled(CudnnUse::kDisabled);
  // These formats decline CuTeDSL before reaching their normalization temporary.
  const bool expects_decline = c.format == Format::kFP8Block1D || c.format == Format::kFP8Block2D ||
                               (c.format == Format::kNVFP4 && c.option == Option::RowScaled);
  const DisableCuTeDSL disable_cutedsl(expects_decline && strict_cutedsl_diagnostics());
  const float epsilon = 1e-5f;
  const DType itype = DType::kBFloat16;
  auto [input, gamma, beta] = NormInputs(c.norm, c.rows, c.cols, itype);
  auto [mu, rsigma] = NormStats(c.norm, c.rows, !c.empty_stats);

  Tensor rng_state = make_rng_state();
  Tensor noop = make_noop(c.option == Option::NoopSet ? 1.f : 0.f);
  QuantizationConfigWrapper config;
  set_config(c, config, rng_state, noop);

  Tensor z = make_output(c);
  run_norm_fwd_v2(c.norm, input, gamma, beta, epsilon, z, mu, rsigma, sm_count(), false, config);
  ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());
  if (c.option == Option::NoopSet) {
    // The quantization is skipped: the output, its scales and its amaxes keep their values.
    Tensor untouched = make_output(c);
    expect_same("output", z, untouched);
    return;
  }

  Tensor hp = norm_fwd_high_precision(c.norm, input, gamma, beta, epsilon, itype, false);
  Tensor ref = make_output(c, false);
  quantize_reference(hp, ref, c.format, config, c.option == Option::RowScaled);
  ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());
  expect_same("output", z, ref);
}

std::vector<QuantCase> make_quant_cases() {
  std::vector<QuantCase> cases;
  const size_t rows = 256, cols = 1024;
  for (const NormType norm : {NormType::LayerNorm, NormType::RMSNorm}) {
    for (const Option option : {Option::Pow2, Option::AmaxEpsilon, Option::Pow2AndEpsilon,
                                Option::Noop, Option::NoopSet}) {
      cases.push_back({norm, Format::kFP8Current, option, rows, cols, false, false});
    }
    cases.push_back({norm, Format::kFP8Current, Option::Pow2AndEpsilon, 200, 2056, false, true});
    // Block-scaled FP8 (not written by the normalization kernels: through the temporary).
    for (const Format format : {Format::kFP8Block1D, Format::kFP8Block2D}) {
      // (On Blackwell the scales are those of MXFP8: powers of 2 are required.)
      for (const Option option : {Option::Pow2, Option::Pow2AndEpsilon}) {
        cases.push_back({norm, format, option, rows, cols, false, false});
      }
    }
    cases.push_back({norm, Format::kMXFP8, Option::TwoDimensional, rows, cols, false, false});
    cases.push_back({norm, Format::kMXFP8, Option::TwoDimensional, rows, cols, true, false});
    cases.push_back({norm, Format::kMXFP8, Option::Noop, rows, cols, true, false});
    cases.push_back({norm, Format::kMXFP8Swizzled, Option::Noop, rows, cols, false, false});
    for (const bool columnwise : {false, true}) {
      for (const Option option :
           {Option::TwoDimensional, Option::StochasticRounding, Option::FourOverSixMAE,
            Option::FourOverSixMSE, Option::FastMath, Option::Noop, Option::NoopSet}) {
        cases.push_back({norm, Format::kNVFP4, option, rows, cols, columnwise, false});
      }
    }
    cases.push_back({norm, Format::kNVFP4, Option::RowScaled, rows, cols, false, false});
    cases.push_back({norm, Format::kNVFP4, Option::StochasticRounding, 128, 2048, false, true});
  }
  return cases;
}

const char *format_name(const Format f) {
  static const char *const names[] = {"fp8_current", "fp8_delayed",    "fp8_block1d", "fp8_block2d",
                                      "mxfp8",       "mxfp8_swizzled", "nvfp4"};
  return names[static_cast<int>(f)];
}

const char *option_name(const Option o) {
  static const char *const names[] = {"default",           "pow2",
                                      "amax_epsilon",      "pow2_epsilon",
                                      "two_dimensional",   "stochastic_rounding",
                                      "four_over_six_mae", "four_over_six_mse",
                                      "fast_math",         "noop",
                                      "noop_set",          "row_scaled"};
  return names[static_cast<int>(o)];
}

std::string quant_case_name(const testing::TestParamInfo<QuantCase> &info) {
  const QuantCase &c = info.param;
  return normToString.at(c.norm) + "_" + format_name(c.format) + "X" + option_name(c.option) + "X" +
         std::to_string(c.rows) + "X" + std::to_string(c.cols) + (c.columnwise ? "Xrowcol" : "") +
         (c.empty_stats ? "Xempty_stats" : "");
}

// The same output from nvte_*_fwd, from the v2 function with a null config and with a default
// config, and with options that the format does not read.
void performEquivalenceTest(const QuantCase &c) {
  if (getDeviceComputeCapability() < blackwellComputeCapability) {
    GTEST_SKIP() << "MXFP8 and NVFP4 need Blackwell";
  }
  const DisableCuTeDSL disable_cutedsl(c.format == Format::kNVFP4 && c.columnwise &&
                                       strict_cutedsl_diagnostics());
  const float epsilon = 1e-5f;
  auto [input, gamma, beta] = NormInputs(c.norm, c.rows, c.cols, DType::kBFloat16);
  auto [mu, rsigma] = NormStats(c.norm, c.rows);
  Tensor z_old = make_output(c), z_null = make_output(c), z_default = make_output(c),
         z_ignored = make_output(c);
  run_norm_fwd(c.norm, input, gamma, beta, epsilon, z_old, mu, rsigma, sm_count(), false);
  run_norm_fwd_v2(c.norm, input, gamma, beta, epsilon, z_null, mu, rsigma, sm_count(), false,
                  nullptr);
  QuantizationConfigWrapper default_config;
  run_norm_fwd_v2(c.norm, input, gamma, beta, epsilon, z_default, mu, rsigma, sm_count(), false,
                  default_config);
  // Options that the quantization of the format does not read.
  QuantizationConfigWrapper ignored_config;
  if (c.format == Format::kMXFP8 || c.format == Format::kMXFP8Swizzled ||
      c.format == Format::kNVFP4) {
    ignored_config.set_force_pow_2_scales(true);
    ignored_config.set_amax_epsilon(4.f);
  } else if (c.format == Format::kFP8Delayed) {
    ignored_config.set_force_pow_2_scales(true);
    ignored_config.set_amax_epsilon(4.f);
    ignored_config.set_nvfp4_2d_quantization(true);
  } else {
    ignored_config.set_nvfp4_2d_quantization(true);
    ignored_config.set_mxfp8_2d_quantization(true);
  }
  run_norm_fwd_v2(c.norm, input, gamma, beta, epsilon, z_ignored, mu, rsigma, sm_count(), false,
                  ignored_config);
  ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());

  expect_same("null config", z_null, z_old);
  expect_same("default config", z_default, z_old);
  expect_same("unread options", z_ignored, z_old);
}

std::vector<QuantCase> make_equivalence_cases() {
  std::vector<QuantCase> cases;
  for (const NormType norm : {NormType::LayerNorm, NormType::RMSNorm}) {
    for (const Format format : {Format::kFP8Current, Format::kFP8Delayed, Format::kMXFP8,
                                Format::kMXFP8Swizzled, Format::kNVFP4}) {
      cases.push_back({norm, format, Option::None, 256, 1024, false, false});
    }
    cases.push_back({norm, Format::kMXFP8, Option::None, 256, 1024, true, false});
    cases.push_back({norm, Format::kNVFP4, Option::None, 256, 1024, true, false});
    cases.push_back({norm, Format::kNVFP4, Option::None, 129, 2056, false, false});
  }
  return cases;
}

}  // namespace

class NormQuantConfigTestSuite : public ::testing::TestWithParam<QuantCase> {};

TEST_P(NormQuantConfigTestSuite, TestNormQuantConfig) { performQuantTest(GetParam()); }

INSTANTIATE_TEST_SUITE_P(OperatorTest, NormQuantConfigTestSuite,
                         ::testing::ValuesIn(make_quant_cases()), quant_case_name);

class NormQuantConfigEquivalenceTestSuite : public ::testing::TestWithParam<QuantCase> {};

TEST_P(NormQuantConfigEquivalenceTestSuite, TestNormQuantConfigEquivalence) {
  performEquivalenceTest(GetParam());
}

INSTANTIATE_TEST_SUITE_P(OperatorTest, NormQuantConfigEquivalenceTestSuite,
                         ::testing::ValuesIn(make_equivalence_cases()), quant_case_name);
