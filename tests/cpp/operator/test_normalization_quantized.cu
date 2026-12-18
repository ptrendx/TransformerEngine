/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

// LayerNorm and RMSNorm forward with quantized output.
//
// Compare dequantized output to an independent CPU reference and check data, scales and amaxes
// against the standalone cast where both paths consume the same normalized values.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <gtest/gtest.h>
#include <transformer_engine/normalization.h>
#include <transformer_engine/transformer_engine.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "../test_common.h"
#include "test_normalization_quantized.h"
#include "test_quantization_reference.h"

using namespace transformer_engine;
using namespace test;

namespace {


struct QuantCase {
  NormType norm;
  DType itype;  // also the type of gamma and beta
  Format format;
  DType otype;
  size_t rows;
  size_t cols;
  bool columnwise;  // also the column-wise data (with FP8: the transposed data)
  bool zero_centered_gamma;
  bool empty_stats;  // no mu and rsigma tensors: an inference
  CudnnUse cudnn = CudnnUse::kDisabled;
  // MXFP8: also an output with GEMM-swizzled scaling factors, checked like the compact one.
  bool swizzled = false;
  bool zero_centered_gamma_in_weight_dtype = false;
  // Compared to the cast kernels where the kernel that runs writes what they write.
  bool vs_cast = true;
  // FP8 delayed scaling: the amax of the output tensor is set above the amax of the output, as
  // after an earlier call with larger values, and must be kept.
  bool amax_above_output = false;
};

struct Output {
  std::string name;
  bool swizzled;
  Tensor z;
  NormStats stats;
  DType normalized_type = DType::kFloat32;
};

constexpr float kLargeAmax = 1000.f;  // Greater than the output amax.

Tensor make_output(const std::string &name, const QuantCase &c, const bool swizzled = false,
                   const bool for_norm = true) {
  Tensor z =
      make_quantized_output(name, c.rows, c.cols, c.otype,
                            swizzled ? Format::kMXFP8Swizzled : c.format, c.columnwise, for_norm);
  if (c.amax_above_output) {
    z.set_amax(kLargeAmax);
  }
  return z;
}

float round_values(std::vector<float> *values, const DType dtype) {
  float amax = 0.f;
  for (float &v : *values) {
    if (dtype == DType::kBFloat16) {
      v = static_cast<float>(static_cast<bf16>(v));
    } else if (dtype == DType::kFloat16) {
      v = static_cast<float>(static_cast<fp16>(v));
    }
    amax = fmaxf(amax, fabsf(v));
  }
  return amax;
}

// Match the CuTeDSL affine operation order for bitwise cast comparisons. Reuse its saved
// statistics so differences in reduction order cannot change a quantization tie.
template <typename InputType>
std::vector<float> compute_normalized_fp32(const NormType norm_type, const InputType *data,
                                           const InputType *gamma, const InputType *beta,
                                           const float *mu, const float *rsigma, const size_t N,
                                           const size_t H, const bool zero_centered_gamma,
                                           const bool gamma_in_weight_dtype = false) {
  std::vector<float> y(N * H);
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < H; ++j) {
      const float x = static_cast<float>(data[i * H + j]);
      const float g = compute_gamma(gamma[j], zero_centered_gamma, gamma_in_weight_dtype);
      if (norm_type == LayerNorm) {
        y[i * H + j] = fmaf(g, (x - mu[i]) * rsigma[i], static_cast<float>(beta[j]));
      } else {
        y[i * H + j] = (x * rsigma[i]) * g;
      }
    }
  }
  return y;
}

template <typename T>
Tensor make_rounded_tensor(const std::string &name, const size_t N, const size_t H,
                           const std::vector<float> &values) {
  Tensor t(name, std::vector<size_t>{N, H}, TypeInfo<T>::dtype);
  T *data = t.rowwise_cpu_dptr<T>();
  for (size_t i = 0; i < N * H; ++i) {
    data[i] = static_cast<T>(values[i]);
  }
  t.from_cpu();
  return t;
}

// FP8 data equal byte for byte, except that -0 and +0 (0x80 and 0x00) are the same value.
inline void compare_fp8_bytes(const std::string &name, const uint8_t *test, const uint8_t *ref,
                              const size_t n) {
  size_t mismatches = 0, first = 0;
  for (size_t i = 0; i < n; ++i) {
    if (test[i] != ref[i] && !((test[i] & 0x7F) == 0 && (ref[i] & 0x7F) == 0)) {
      if (mismatches++ == 0) {
        first = i;
      }
    }
  }
  EXPECT_EQ(mismatches, 0u) << name << ": " << mismatches << " bytes differ, the first at " << first
                            << ": " << static_cast<int>(test[first]) << " vs "
                            << static_cast<int>(ref[first]);
}

template <typename OutputType>
void check_fp8_rows(Tensor &output, const std::vector<float> &expected, size_t rows) {
  const size_t cols = expected.size();
  std::vector<OutputType> encoded(cols);
  std::transform(expected.begin(), expected.end(), encoded.begin(),
                 [](float value) { return static_cast<OutputType>(value); });
  const auto *actual = bytes(output.rowwise_cpu_dptr<OutputType>());
  for (size_t row = 0; row < rows; ++row) {
    compare_fp8_bytes("output", actual + row * cols, bytes(encoded.data()), cols);
  }
  const auto transposed = reference_transpose(actual, rows, cols);
  compare_fp8_bytes("transposed", bytes(output.columnwise_cpu_dptr<OutputType>()),
                    transposed.data(), rows * cols);
}

Tensor make_hp_tensor(const DType dtype, const size_t N, const size_t H,
                      const std::vector<float> &values) {
  if (dtype == DType::kBFloat16) {
    return make_rounded_tensor<bf16>("hp", N, H, values);
  }
  if (dtype == DType::kFloat16) {
    return make_rounded_tensor<fp16>("hp", N, H, values);
  }
  return make_rounded_tensor<float>("hp", N, H, values);
}

// Alternating +/-1 with epsilon = 0 makes both normalizations' statistics exact.
std::tuple<Tensor, Tensor, Tensor> make_unit_norm_input(const size_t rows, const size_t cols,
                                                        const float maximum,
                                                        const float threshold) {
  std::vector<float> x(rows * cols);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = i % 2 == 0 ? 1.0f : -1.0f;
  }
  auto input = make_rounded_tensor<float>("input", rows, cols, x);
  Tensor gamma("gamma", std::vector<size_t>{cols}, DType::kFloat32);
  Tensor beta("beta", std::vector<size_t>{cols}, DType::kFloat32);
  std::fill_n(gamma.rowwise_cpu_dptr<float>(), cols, 0.0f);
  gamma.rowwise_cpu_dptr<float>()[0] = maximum;
  gamma.rowwise_cpu_dptr<float>()[1] = threshold;
  std::fill_n(beta.rowwise_cpu_dptr<float>(), cols, 0.0f);
  gamma.from_cpu();
  beta.from_cpu();
  return {std::move(input), std::move(gamma), std::move(beta)};
}

// Each format checks dequantized values against the CPU reference and eligible payloads
// against the standalone cast.

struct FormatDefaults {
  // Whether TE's kernels write what the cast kernels write, as the CuTeDSL kernels do.
  static constexpr bool kTeKernelsLikeCast = false;
  static const char *unsupported(const QuantCase &, const bool /*vs_cast*/) { return nullptr; }
};

struct Fp8Format : FormatDefaults {
  static constexpr int kMinComputeCapability = hopperComputeCapability;
  static constexpr const char *kRequirement = "FP8 needs Hopper or newer";

  static const char *unsupported(const QuantCase &c, const bool vs_cast) {
    return c.otype == DType::kFloat8E5M2 && !vs_cast
               ? "Only the CuTeDSL kernels write E5M2 (TE's normalization kernels write E4M3)"
               : nullptr;
  }

  template <typename OutputType>
  static void check_data(const QuantCase &c, Tensor &z, const OutputType *expected) {
    const auto [atol, rtol] = getTolerances(c.otype);
    compareResults("output", z, expected, true, atol, rtol);
    if (!c.columnwise) {
      return;
    }
    const size_t N = c.rows, H = c.cols;
    const uint8_t *rowwise = bytes(z.rowwise_cpu_dptr<OutputType>());
    const auto transposed = reference_transpose(rowwise, N, H);
    compareResults("transposed_data", bytes(z.columnwise_cpu_dptr<OutputType>()), transposed.data(),
                   N * H);
  }

  template <typename OutputType>
  static void check_vs_cast(const QuantCase &c, Output &o, Tensor &ref) {
    Tensor &z = o.z;
    EXPECT_EQ(z.amax(), ref.amax()) << "amax";
    EXPECT_EQ(z.rowwise_scale_inv(), ref.rowwise_scale_inv()) << "scale_inv";
    compare_quantized_data<OutputType>("data_vs_cast", z, ref, false);
    if (c.columnwise) {
      compare_quantized_data<OutputType>("transposed_data_vs_cast", z, ref, true);
    }
  }
};

// Delayed scaling accumulates the unscaled amax into the caller's existing value.
struct Fp8DelayedFormat : Fp8Format {
  template <typename OutputType>
  static void check_reference(const QuantCase &c, Output &o, const std::vector<float> &y) {
    std::vector<OutputType> expected(y.size());
    float amax = c.amax_above_output ? kLargeAmax : kFp8DelayedAmax;
    reference_scale_and_cast(y.data(), expected.data(), y.size(), kFp8DelayedScale, &amax);
    const auto [atol, rtol] = getTolerances(DType::kFloat32);
    compareResults("amax", o.z.amax(), amax, atol, rtol);
    compareResults("scale_inv", o.z.rowwise_scale_inv(), 1.f / kFp8DelayedScale, atol, 1e-5);
    check_data(c, o.z, expected.data());
  }
};

struct Fp8CurrentFormat : Fp8Format {
  // Check amax independently, then use the actual amax to isolate errors in scale and data.
  template <typename OutputType>
  static void check_reference(const QuantCase &c, Output &o, const std::vector<float> &y) {
    std::vector<float> hp = y;
    const float ref_amax = round_values(&hp, o.normalized_type);
    const float amax = o.z.amax();
    const auto [atol_hp, rtol_hp] = getTolerances(o.normalized_type);
    compareResults("amax", amax, ref_amax, atol_hp, rtol_hp);
    const float scale = reference_fp8_scale(amax, Quantized_Limits<OutputType>::max());
    std::vector<OutputType> expected(hp.size());
    reference_scale_and_cast(hp.data(), expected.data(), hp.size(), scale);
    const auto [atol, rtol] = getTolerances(DType::kFloat32);
    compareResults("scale_inv", o.z.rowwise_scale_inv(), 1.f / scale, atol, 1e-5);
    check_data(c, o.z, expected.data());
  }
};

std::vector<std::pair<size_t, size_t>> test_cases = {
    {32, 32},
    {768, 2304},
    {2048, 12288},
};

void compare_swizzled_scales(const std::string &name, Tensor &out, Tensor &ref,
                             const bool columnwise) {
  const auto shape = quantized_scale_shape(ref, columnwise);
  const auto *compact = quantized_cpu_scales(ref, columnwise);
  std::vector<uint8_t> expected(product(shape));
  for (size_t i = 0; i < shape.data[0]; ++i) {
    for (size_t j = 0; j < shape.data[1]; ++j) {
      expected[reference_mxfp8_scale_index(shape, columnwise, true, i, j)] =
          compact[i * shape.data[1] + j];
    }
  }
  compareResults(name, quantized_cpu_scales(out, columnwise), expected.data(), expected.size());
}

// Compact layouts may leave the padding unwritten, so compare only the real blocks.
void compare_compact_scales(const std::string &name, Tensor &out, Tensor &ref,
                            const bool columnwise, const size_t rows, const size_t cols) {
  const size_t stride = quantized_scale_shape(ref, columnwise).data[1];
  size_t mismatches = 0;
  compare_scaling_factors(name, quantized_cpu_scales(out, columnwise),
                          quantized_cpu_scales(ref, columnwise), rows, cols, stride, mismatches);
}

// The swizzled output uses a single SM, which launches the kernels over chunks of rows.
template <typename OutputType>
void performSwizzledScalesTest(const QuantCase &c) {
  if (getDeviceComputeCapability() < blackwellComputeCapability) {
    GTEST_SKIP();
  }
  const CudnnNormSelection cudnn_disabled(CudnnUse::kDisabled);
  auto [input, gamma, beta] = NormInputs(c.norm, c.rows, c.cols, c.itype);
  auto [mu, rsigma] = NormStats(c.norm, c.rows);
  auto [swizzled_mu, swizzled_rsigma] = NormStats(c.norm, c.rows);
  Tensor z = make_output("z", c), z_swizzled = make_output("z_swizzled", c, true);
  run_norm_fwd(c.norm, input, gamma, beta, 1e-5f, z, mu, rsigma, sm_count(), false);
  run_norm_fwd(c.norm, input, gamma, beta, 1e-5f, z_swizzled, swizzled_mu, swizzled_rsigma, 1,
               false);
  ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());
  z.to_cpu();
  z_swizzled.to_cpu();
  rsigma.to_cpu();
  compareResults("rsigma", swizzled_rsigma, rsigma.rowwise_cpu_dptr<float>(), true, 0, 0);
  for (const bool columnwise : {false, true}) {
    if (columnwise && !c.columnwise) {
      break;
    }
    const std::string name = columnwise ? "colwise" : "rowwise";
    compare_quantized_data<OutputType>(name + "_data", z_swizzled, z, columnwise);
    compare_swizzled_scales(name + "_scales", z_swizzled, z, columnwise);
  }
}

// MXFP8: blocks of 32 with E8M0 scaling factors, compact or GEMM-swizzled. Compare the
// dequantized output to an FP32 reference, allowing for rounding before quantization.
struct Mxfp8Format : FormatDefaults {
  static constexpr int kMinComputeCapability = blackwellComputeCapability;
  static constexpr const char *kRequirement = "MXFP8 needs Blackwell";

  template <typename OutputType>
  static void check_reference(const QuantCase &c, Output &o, const std::vector<float> &y) {
    const size_t N = c.rows, H = c.cols;
    float tolerance;
    if (c.otype == DType::kFloat8E5M2) {
      tolerance = 1.25e-1;
    } else {
      tolerance = (c.itype == DType::kBFloat16) ? 7e-2 : 6.25e-2;
    }
    Tensor dequantized("dequantized", std::vector<size_t>{N, H}, DType::kFloat32);
    for (const bool columnwise : {false, true}) {
      if (columnwise && !c.columnwise) {
        break;
      }
      reference_dequantize_mxfp8(
          quantized_cpu_data<OutputType>(o.z, columnwise), dequantized.rowwise_cpu_dptr<float>(),
          quantized_cpu_scales(o.z, columnwise), N, H, columnwise ? 32 : 1, columnwise ? 1 : 32,
          quantized_scale_shape(o.z, columnwise), o.swizzled);
      compareResults(o.name + (columnwise ? "_colwise" : "_rowwise"), dequantized, y.data(), true,
                     tolerance, tolerance, false);
    }
  }

  // The data (the signs of zeros may differ: the kernel's column-wise data has +0 where y = -0),
  // the compact scaling factors of real blocks, and the swizzled ones with their zero padding.
  template <typename OutputType>
  static void check_vs_cast(const QuantCase &c, Output &o, Tensor &ref) {
    const size_t N = c.rows, H = c.cols;
    for (const bool columnwise : {false, true}) {
      if (columnwise && !c.columnwise) {
        break;
      }
      const std::string name = o.name + (columnwise ? "_colwise" : "_rowwise");
      compare_fp8_bytes(name + "_data_vs_cast",
                        bytes(quantized_cpu_data<OutputType>(o.z, columnwise)),
                        bytes(quantized_cpu_data<OutputType>(ref, columnwise)), N * H);
      if (o.swizzled) {
        compare_swizzled_scales(name + "_scales_vs_cast", o.z, ref, columnwise);
      } else {
        compare_compact_scales(name + "_scales_vs_cast", o.z, ref, columnwise,
                               columnwise ? (N + 31) / 32 : N, columnwise ? H : (H + 31) / 32);
      }
    }
  }
};

#if FP4_TYPE_SUPPORTED

// The dequantized rows x cols matrix (blocks of 16 along the columns, two levels of scaling) is
// within the quantization error of ref(i, j): half the largest gap of E2M1 (the step from 4 to 6)
// of the block amax / 6, with the rounding of the block scale to E4M3.
template <typename Ref>
void check_dequantized(const std::string &name, const uint8_t *data, const fp8e4m3 *scales,
                       const size_t scale_stride, const size_t rows, const size_t cols,
                       const float global_amax, const Ref &ref) {
  const float global_decode = global_amax / (reference_nvfp4_scale_max<fp8e4m3>() * 6.f);
  size_t bad = 0;
  std::string first;
  for (size_t i = 0; i < rows && bad < 5; ++i) {
    for (size_t b = 0; b * 16 < cols; ++b) {
      const size_t begin = b * 16, end = std::min(cols, begin + 16);
      float block_amax = 0.f;
      for (size_t j = begin; j < end; ++j) {
        block_amax = std::max(block_amax, std::fabs(ref(i, j)));
      }
      const float scale = static_cast<float>(scales[i * scale_stride + b]) * global_decode;
      std::array<float, 16> dequantized;
      reference_dequantize_nvfp4_block(data, i * cols + begin, end - begin, scale,
                                       dequantized.data());
      const float tolerance = block_amax * (1.f / 6.f + 0.07f) + 1e-6f;
      for (size_t j = begin; j < end; ++j) {
        const float value = dequantized[j - begin];
        if (std::fabs(value - ref(i, j)) > tolerance) {
          if (bad++ == 0) {
            first = "(" + std::to_string(i) + ", " + std::to_string(j) +
                    "): " + std::to_string(value) + " vs " + std::to_string(ref(i, j));
          }
        }
      }
    }
  }
  EXPECT_EQ(bad, 0u) << name << ": dequantized values are off the normalized values, first at "
                     << first;
}

// NVFP4 uses 16-element blocks, E4M3 block scales and a global amax per orientation.
// Column-wise data is stored transposed.
struct Nvfp4Format : FormatDefaults {
  static constexpr int kMinComputeCapability = blackwellComputeCapability;
  static constexpr const char *kRequirement = "NVFP4 needs Blackwell";
  static constexpr bool kTeKernelsLikeCast = true;

  template <typename OutputType>
  static void check_reference(const QuantCase &c, Output &o, const std::vector<float> &y) {
    const size_t N = c.rows, H = c.cols;
    std::vector<float> values = y;
    const float ref_amax = round_values(&values, o.normalized_type);
    const auto [atol_hp, rtol_hp] = getTolerances(o.normalized_type);
    compareResults("amax", o.z.amax(), ref_amax, atol_hp, rtol_hp);
    const auto value = [&](const size_t i, const size_t j) { return values[i * H + j]; };
    check_dequantized("rowwise", bytes(o.z.rowwise_cpu_dptr<OutputType>()),
                      o.z.rowwise_cpu_scale_inv_ptr<fp8e4m3>(),
                      o.z.rowwise_scale_inv_shape().data[1], N, H, o.z.amax(), value);
    if (c.columnwise) {
      const auto transposed = [&](const size_t j, const size_t i) { return value(i, j); };
      check_dequantized("columnwise", bytes(o.z.columnwise_cpu_dptr<OutputType>()),
                        o.z.columnwise_cpu_scale_inv_ptr<fp8e4m3>(),
                        o.z.columnwise_scale_inv_shape().data[1], H, N, o.z.amax_columnwise(),
                        transposed);
    }
  }

  // The amaxes, the data and the scaling factors of real blocks (the padding is not written).
  template <typename OutputType>
  static void check_vs_cast(const QuantCase &c, Output &o, Tensor &ref) {
    EXPECT_EQ(o.z.amax(), ref.amax()) << "amax";
    if (c.columnwise) {
      EXPECT_EQ(o.z.amax_columnwise(), ref.amax_columnwise()) << "amax_columnwise";
    }
    for (const bool columnwise : {false, true}) {
      if (columnwise && !c.columnwise) {
        break;
      }
      // Rows and columns of the data, transposed if column-wise.
      const size_t rows = columnwise ? c.cols : c.rows, cols = columnwise ? c.rows : c.cols;
      const std::string name = columnwise ? "columnwise" : "rowwise";
      compare_quantized_data<OutputType>(name + "_data", o.z, ref, columnwise);
      compare_compact_scales(name + "_scales", o.z, ref, columnwise, rows, (cols + 15) / 16);
    }
  }
};

#endif  // FP4_TYPE_SUPPORTED


template <typename Policy, typename InputType, typename OutputType>
void performQuantizedTest(const QuantCase &c) {
  if (getDeviceComputeCapability() < Policy::kMinComputeCapability) {
    GTEST_SKIP() << Policy::kRequirement;
  }
  const CudnnNormSelection cudnn_selection(c.cudnn);
  const size_t N = c.rows, H = c.cols;
  const float epsilon = 1e-5f;
  const bool force_cuda =
      c.format == Format::kNVFP4 && c.columnwise && strict_cutedsl_diagnostics();
  const DisableCuTeDSL disable_cutedsl(force_cuda);
  const bool use_cutedsl = !force_cuda && cutedsl_runs_fwd(H);
  const bool vs_cast =
      c.vs_cast && c.cudnn == CudnnUse::kDisabled && (Policy::kTeKernelsLikeCast || use_cutedsl);
  if (const char *reason = Policy::unsupported(c, vs_cast)) {
    GTEST_SKIP() << reason;
  }

  auto [input, gamma, beta] = NormInputs(c.norm, N, H, c.itype);
  // Each scale layout gets its own statistics because the reduction order can differ.
  std::vector<Output> outputs;
  outputs.push_back({"compact", false, make_output("z", c), NormStats(c.norm, N, !c.empty_stats)});
  if (c.swizzled) {
    outputs.push_back({"swizzled", true, make_output("z_swizzled", c, true),
                       NormStats(c.norm, N, !c.empty_stats)});
  }

  {
    const GammaInWeightDtype gamma_mode(c.zero_centered_gamma_in_weight_dtype);
    for (Output &o : outputs) {
      const size_t workspace_bytes =
          run_norm_fwd_v2(c.norm, input, gamma, beta, epsilon, o.z, o.stats.mu, o.stats.rsigma,
                          sm_count(), c.zero_centered_gamma, nullptr);
      // For these formats, only CuTeDSL can avoid the activation temporary. Its workspace
      // is a byte with statistics, or scratch statistics and alignment padding in inference.
      if ((c.format == Format::kFP8Current || c.format == Format::kNVFP4) &&
          workspace_bytes >= N * H * sizeof(bf16)) {
        o.normalized_type = c.itype == DType::kFloat32 ? DType::kBFloat16 : c.itype;
      }
    }
  }
  ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());

  const auto *beta_data =
      c.norm == NormType::LayerNorm ? beta.rowwise_cpu_dptr<InputType>() : nullptr;
  for (Output &o : outputs) {
    const RefStats stats =
        check_stats<InputType>(c.norm, input, o.stats.mu, o.stats.rsigma, !c.empty_stats, epsilon);
    std::vector<float> y(N * H);
    compute_ref_output(c.norm, input.rowwise_cpu_dptr<InputType>(),
                       gamma.rowwise_cpu_dptr<InputType>(), beta_data, y.data(), stats.mu,
                       stats.rsigma, N, H, nullptr, 1.f, c.zero_centered_gamma,
                       c.zero_centered_gamma_in_weight_dtype);
    o.z.to_cpu();
    Policy::template check_reference<OutputType>(c, o, y);
    if (!vs_cast) {
      continue;
    }
    // Reconstruct the CuTeDSL affine result for an exact cast comparison when statistics exist.
    const DType hp_type = o.normalized_type;
    Tensor hp = (c.empty_stats || !use_cutedsl)
                    ? norm_fwd_high_precision(c.norm, input, gamma, beta, epsilon, hp_type,
                                              c.zero_centered_gamma)
                    : make_hp_tensor(hp_type, N, H,
                                     compute_normalized_fp32(
                                         c.norm, input.rowwise_cpu_dptr<InputType>(),
                                         gamma.rowwise_cpu_dptr<InputType>(), beta_data, stats.mu,
                                         stats.rsigma, N, H, c.zero_centered_gamma));
    Tensor ref = make_output("ref", c, /*swizzled=*/false, /*for_norm=*/false);
    quantize_reference(hp, ref, c.format);
    ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());
    ref.to_cpu();
    Policy::template check_vs_cast<OutputType>(c, o, ref);
  }
}

template <typename Policy, typename OutputType>
void run_format(const QuantCase &c) {
  TRANSFORMER_ENGINE_TYPE_SWITCH_FP16_FP32_ONLY(
      c.itype, InputType, performQuantizedTest<Policy, InputType, OutputType>(c););
}

void run_case(const QuantCase &c) {
  switch (c.format) {
    case Format::kFP8Delayed:
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8_ONLY(c.otype, OutputType,
                                              run_format<Fp8DelayedFormat, OutputType>(c););
      break;
    case Format::kFP8Current:
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8_ONLY(c.otype, OutputType,
                                              run_format<Fp8CurrentFormat, OutputType>(c););
      break;
    case Format::kMXFP8:
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8_ONLY(c.otype, OutputType,
                                              run_format<Mxfp8Format, OutputType>(c););
      break;
    case Format::kNVFP4:
#if FP4_TYPE_SUPPORTED
      run_format<Nvfp4Format, fp4e2m1>(c);
#endif
      break;
    default:
      FAIL() << "Unexpected quantized format";
  }
}


// Include native CUDA specializations, partial row blocks and non-tile-aligned widths.
const std::vector<std::pair<size_t, size_t>> kShapes = {
    {256, 1024}, {200, 4096}, {3, 2560}, {1000, 1040}, {129, 8200}};

std::vector<QuantCase> make_fp8_cases() {
  std::vector<QuantCase> cases;
  const DType bf16 = DType::kBFloat16, e4m3 = DType::kFloat8E4M3;
  for (const Format format : {Format::kFP8Delayed, Format::kFP8Current}) {
    for (const NormType norm : {NormType::LayerNorm, NormType::RMSNorm}) {
      for (const auto &[rows, cols] : kShapes) {
        // Transposed data on two shapes (one with a partial row block).
        const bool transposed = (rows == 256 && cols == 1024) || (rows == 129 && cols == 8200);
        cases.push_back({norm, bf16, format, e4m3, rows, cols, false, false, false});
        if (transposed) {
          cases.push_back({norm, bf16, format, e4m3, rows, cols, true, false, false});
        }
      }
      // Hidden sizes above 8192 with layouts that depend on the size and the number of rows: odd
      // multiples of 128, the longest rows, few rows, and multiples of 8 only.
      const std::vector<std::pair<size_t, size_t>> large =
          format == Format::kFP8Delayed ? std::vector<std::pair<size_t, size_t>>{{96, 20608},
                                                                                 {640, 32768},
                                                                                 {1, 65536},
                                                                                 {96, 30000}}
                                        : std::vector<std::pair<size_t, size_t>>{
                                              {96, 12416}, {640, 40960}, {1, 65536}, {96, 12296}};
      for (const auto &[rows, cols] : large) {
        cases.push_back({norm, bf16, format, e4m3, rows, cols, false, false, false});
      }
      cases.push_back({norm, DType::kFloat16, format, e4m3, 3, 2560, false, false, false});
      cases.push_back({norm, bf16, format, e4m3, 200, 4096, false, false, true});
      cases.push_back({norm, DType::kFloat32, format, e4m3, 37, 16384, true, false, false});
    }
  }
  // Current scaling reduces the amax across independent warps, including partial row blocks.
  for (const NormType norm : {NormType::LayerNorm, NormType::RMSNorm}) {
    cases.push_back({norm, bf16, Format::kFP8Current, e4m3, 4097, 520, false, false, false});
  }
  for (const CudnnUse cudnn : {CudnnUse::kForced, CudnnUse::kDefault}) {
    for (const Format format : {Format::kFP8Delayed, Format::kFP8Current}) {
      for (const NormType norm : {NormType::LayerNorm, NormType::RMSNorm}) {
        cases.push_back({norm, bf16, format, e4m3, 256, 1024, true, false, false, cudnn});
        cases.push_back({norm, bf16, format, e4m3, 1000, 1040, false, false, false, cudnn});
        cases.push_back({norm, bf16, format, e4m3, 200, 4096, false, false, true, cudnn});
      }
    }
  }
  // Delayed scaling must preserve an amax from an earlier call with larger values.
  for (const NormType norm : {NormType::LayerNorm, NormType::RMSNorm}) {
    for (const CudnnUse cudnn : {CudnnUse::kForced, CudnnUse::kDisabled}) {
      cases.push_back({norm, bf16, Format::kFP8Delayed, e4m3, 256, 1024, false, false, false, cudnn,
                       false, false, true, true});
    }
    cases.push_back({norm, bf16, Format::kFP8Delayed, e4m3,
                     norm == NormType::LayerNorm ? size_t{4096} : size_t{16512}, 1024, false, false,
                     false, CudnnUse::kDefault, false, false, true, true});
  }
  cases.push_back({NormType::LayerNorm, bf16, Format::kFP8Delayed, DType::kFloat8E5M2, 200, 4096,
                   false, false, false});
  return cases;
}

std::vector<QuantCase> make_mx_cases() {
  std::vector<QuantCase> cases;
  const DType bf16 = DType::kBFloat16, e4m3 = DType::kFloat8E4M3;
  const auto add = [&](const NormType norm, const DType itype, const DType otype, const size_t rows,
                       const size_t cols, const bool columnwise, const bool zero_centered_gamma) {
    cases.push_back({norm, itype, Format::kMXFP8, otype, rows, cols, columnwise,
                     zero_centered_gamma, false, CudnnUse::kDisabled, true});
  };
  // Include partial 32-element scale blocks, partial 128-element tiles and the shared-memory limit.
  const std::vector<std::pair<size_t, size_t>> shapes = {
      {1, 2048},   {31, 1040}, {33, 3104},  {129, 96},  {1000, 2048}, {4097, 1040},
      {224, 1056}, {96, 2080}, {200, 3008}, {66, 5152}, {130, 8192},  {70, 8320}};
  for (const NormType norm : {NormType::LayerNorm, NormType::RMSNorm}) {
    for (const auto &[rows, cols] : shapes) {
      for (const bool columnwise : {false, true}) {
        add(norm, bf16, e4m3, rows, cols, columnwise, false);
      }
    }
    // Hidden sizes above 8192 (row-wise data), whose layouts depend on the size and the number of
    // rows: odd multiples of 128, the longest rows, few rows.
    for (const auto &[rows, cols] : std::vector<std::pair<size_t, size_t>>{
             {32, 12416}, {96, 20608}, {640, 32768}, {32, 65536}, {96, 30080}, {640, 49152}}) {
      add(norm, bf16, e4m3, rows, cols, false, false);
    }
    add(norm, DType::kFloat16, DType::kFloat8E5M2, 129, 1040, true, false);
    add(norm, DType::kFloat32, e4m3, 129, 4096, true, false);
    add(norm, bf16, e4m3, 257, 3104, true, true);
  }
  // Swizzled row scales with two row lanes and with a pair of rows per thread.
  add(NormType::RMSNorm, bf16, e4m3, 257, 7200, false, false);
  add(NormType::RMSNorm, bf16, e4m3, 8193, 5120, false, false);
  return cases;
}

std::vector<std::pair<size_t, size_t>> swizzled_scales_test_cases = {
    {128, 128},
    {768, 2304},
    {256, 7168},
};

#if FP4_TYPE_SUPPORTED

// Hidden sizes that are multiples of 128, and that are not (multiples of 8 only, which the
// CuTeDSL kernel takes), rows that fill and that do not fill the tiles of 128 rows.
std::vector<QuantCase> make_nvfp4_cases() {
  std::vector<QuantCase> cases;
  const auto add = [&](const NormType norm, const DType itype, const size_t rows, const size_t cols,
                       const bool columnwise, const bool zero_centered_gamma,
                       const bool empty_stats) {
    cases.push_back({norm, itype, Format::kNVFP4, DType::kFloat4E2M1, rows, cols, columnwise,
                     zero_centered_gamma, empty_stats});
  };
  const DType bf16 = DType::kBFloat16;
  for (const NormType norm : {NormType::LayerNorm, NormType::RMSNorm}) {
    for (const size_t cols : {128, 1032, 1040, 2560, 3104, 4096, 9216}) {
      add(norm, bf16, 256, cols, false, false, false);
    }
    for (const size_t rows : {1, 33, 4097}) {
      add(norm, bf16, rows, 1040, false, false, false);
    }
    // Hidden sizes above 8192 with layouts that depend on the size and the number of rows.
    for (const auto &[rows, cols] : std::vector<std::pair<size_t, size_t>>{
             {16, 12416}, {96, 30080}, {640, 20608}, {16, 65536}}) {
      add(norm, bf16, rows, cols, false, false, false);
    }
    // Row-wise and column-wise data (quantized from the normalized temporary).
    add(norm, bf16, 256, 2560, true, false, false);
    add(norm, bf16, 130, 1040, true, false, false);
    add(norm, bf16, 258, 3104, true, false, false);
    add(norm, DType::kFloat16, 34, 1032, true, false, false);
    add(norm, DType::kFloat32, 128, 4096, false, false, false);
    add(norm, DType::kFloat32, 130, 4096, true, false, false);
    add(norm, bf16, 256, 2560, false, true, false);
    add(norm, bf16, 256, 1032, false, true, false);
    add(norm, bf16, 256, 1032, false, false, true);
  }
  return cases;
}

#endif  // FP4_TYPE_SUPPORTED

}  // namespace

class NormFP8TestSuite : public ::testing::TestWithParam<QuantCase> {};

TEST(NormAmaxTest, HighPrecisionAccumulation) {
  constexpr size_t rows = 128;
  for (const CudnnUse backend : {CudnnUse::kForced, CudnnUse::kDisabled}) {
    const bool cudnn = backend == CudnnUse::kForced;
    if (!cudnn && (!cutedsl_backend_enabled() || !cutedsl_runs_on_device())) continue;
    const DisableCuTeDSL disable_cutedsl(cudnn);
    const CudnnNormSelection selection(backend);
    const size_t cols = cudnn ? 4096 : 129;
    const DType input_dtype = cudnn ? DType::kBFloat16 : DType::kFloat32;
    for (const NormType norm : {NormType::LayerNorm, NormType::RMSNorm}) {
      SCOPED_TRACE(normToString.at(norm) + " width " + std::to_string(cols));
      auto [x, gamma, beta] = NormInputs(norm, rows, cols, input_dtype, DType::kBFloat16);
      auto [mu, rsigma] = NormStats(norm, rows);
      Tensor out("out", std::vector<size_t>{rows, cols}, DType::kBFloat16);
      Tensor amax("amax", std::vector<size_t>{1}, DType::kFloat32);
      const NVTEBasicTensor param = {amax.rowwise_dptr(), kNVTEFloat32, amax.shape()};
      nvte_set_tensor_param(out.data(), kNVTEAmax, &param, sizeof(param));

      for (const float previous : {0.f, kLargeAmax}) {
        *amax.rowwise_cpu_dptr<float>() = previous;
        amax.from_cpu();
        run_norm_fwd(norm, x, gamma, beta, 1e-5f, out, mu, rsigma, sm_count(), false);
        out.to_cpu();
        amax.to_cpu();
        const auto *values = out.rowwise_cpu_dptr<bf16>();
        float output_max = 0.f;
        for (size_t i = 0; i < rows * cols; ++i) {
          output_max = std::max(output_max, std::abs(static_cast<float>(values[i])));
        }
        ASSERT_GT(output_max, 0.f);
        ASSERT_LT(output_max, kLargeAmax);
        EXPECT_EQ(*amax.rowwise_cpu_dptr<float>(), std::max(previous, output_max));
      }
    }
  }
}

TEST(NormFP8Test, TensorScalingOnAda) {
  if (!cutedsl_backend_enabled() || getDeviceComputeCapability() != 89) {
    GTEST_SKIP() << "Requires CuTeDSL on compute capability 8.9";
  }
  const CudnnNormSelection cudnn_selection(CudnnUse::kDisabled);
  constexpr size_t rows = 17, cols = 128;
  constexpr float scale = 2.0f;
  for (const auto dtype : {DType::kFloat8E4M3, DType::kFloat8E5M2}) {
    const bool e4m3 = dtype == DType::kFloat8E4M3;
    const float max_value = e4m3 ? 448.0f : 57344.0f;
    const float min_subnormal = std::ldexp(1.0f, e4m3 ? -9 : -16);
    const float min_normal = std::ldexp(1.0f, e4m3 ? -6 : -14);
    const float midpoint = 1.0f + std::ldexp(1.0f, e4m3 ? -4 : -3);
    for (const auto format : {Format::kFP8Delayed, Format::kFP8Current}) {
      const float largest = format == Format::kFP8Delayed ? 2 * max_value : max_value;
      // Values around ties at zero, the normal/subnormal boundary and within a binade.
      const std::array<float, 11> scaled_values{
          0.0f,
          std::nextafter(min_subnormal / 2, 0.0f),
          min_subnormal / 2,
          std::nextafter(min_subnormal / 2, 1.0f),
          1.5f * min_subnormal,
          min_normal - min_subnormal / 2,
          std::nextafter(midpoint, 0.0f),
          midpoint,
          std::nextafter(midpoint, 2.0f),
          max_value,
          largest,
      };
      for (const auto norm : {NormType::LayerNorm, NormType::RMSNorm}) {
        SCOPED_TRACE(normToString.at(norm));
        SCOPED_TRACE(e4m3);
        SCOPED_TRACE(format == Format::kFP8Delayed);
        auto [input, gamma, beta] = make_unit_norm_input(rows, cols, 0.0f, 0.0f);
        auto [mu, rsigma] = NormStats(norm, rows);
        std::vector<float> expected(cols);
        for (size_t col = 0; col < cols; ++col) {
          const float value = scaled_values[col / 2 % scaled_values.size()];
          gamma.rowwise_cpu_dptr<float>()[col] = value / scale;
          expected[col] = col % 2 == 0 ? value : -value;
        }
        gamma.from_cpu();
        auto output = make_quantized_output("output", rows, cols, dtype, format, true);
        if (format == Format::kFP8Delayed) {
          output.set_scale(scale);
          output.set_amax(0.0f);
        }
        EXPECT_EQ(run_norm_fwd_v2(norm, input, gamma, beta, 0.0f, output, mu, rsigma, sm_count(),
                                  false, nullptr),
                  1u);
        ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());
        output.to_cpu();
        EXPECT_EQ(output.amax(), largest / scale);
        EXPECT_EQ(output.rowwise_scale_inv(), 1.0f / scale);
        TRANSFORMER_ENGINE_TYPE_SWITCH_FP8_ONLY(
            dtype, OutputType, check_fp8_rows<OutputType>(output, expected, rows););
        if (format == Format::kFP8Current) {
          std::fill_n(gamma.rowwise_cpu_dptr<float>(), cols, 0.0f);
          gamma.from_cpu();
          run_norm_fwd_v2(norm, input, gamma, beta, 0.0f, output, mu, rsigma, sm_count(), false,
                          nullptr);
          ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());
          output.to_cpu();
          EXPECT_EQ(output.amax(), 0.0f);
          EXPECT_EQ(output.rowwise_scale_inv(), 1.0f);
          std::fill(expected.begin(), expected.end(), 0.0f);
          TRANSFORMER_ENGINE_TYPE_SWITCH_FP8_ONLY(
              dtype, OutputType, check_fp8_rows<OutputType>(output, expected, rows););
        }
      }
    }
  }
}

TEST(NormFP8Test, CurrentScalingAffinePrecision) {
  if (getDeviceComputeCapability() < hopperComputeCapability) {
    GTEST_SKIP() << "FP8 needs Hopper or newer";
  }
  const CudnnNormSelection cudnn_selection(CudnnUse::kDisabled);
  constexpr size_t rows = 33, cols = 256;
  // Scaling the weights by a power of two preserves the threshold and exercises BF16's range.
  constexpr float magnitude = 1048576.0f;
  constexpr float amax = (1.0f + 5.0f / 4096.0f) * magnitude;
  // The second affine magnitude straddles the FP8 midpoint 216 with FP32 and BF16.
  auto [input, gamma, beta] = make_unit_norm_input(rows, cols, amax, 1973.0f / 4096.0f * magnitude);
  for (const NormType norm : {NormType::LayerNorm, NormType::RMSNorm}) {
    SCOPED_TRACE(normToString.at(norm));
    auto [mu, rsigma] = NormStats(norm, rows);
    for (const bool force_temporary : {false, true}) {
      SCOPED_TRACE(force_temporary);
      QuantizationConfigWrapper config;
      // This option forces a temporary without changing the scale for this input.
      config.set_amax_epsilon(force_temporary ? 0.25f : 0.0f);
      auto output = make_quantized_output("output", rows, cols, DType::kFloat8E4M3,
                                          Format::kFP8Current, true);
      const size_t workspace_bytes = run_norm_fwd_v2(norm, input, gamma, beta, 0.0f, output, mu,
                                                     rsigma, sm_count(), false, config);
      const bool fused = !force_temporary && cutedsl_runs_fwd(cols);
      if (fused) {
        EXPECT_EQ(workspace_bytes, 1u);
      } else {
        EXPECT_GE(workspace_bytes, rows * cols * sizeof(bf16));
      }
      output.to_cpu();
      const float expected_amax = fused ? amax : magnitude;
      EXPECT_EQ(output.amax(), expected_amax);
      EXPECT_FLOAT_EQ(output.rowwise_scale_inv(), 1.0f / (448.0f / expected_amax));
      const auto *data = output.rowwise_cpu_dptr<fp8e4m3>();
      for (size_t row = 0; row < rows; ++row) {
        EXPECT_EQ(static_cast<float>(data[row * cols]), 448.0f);
        EXPECT_EQ(static_cast<float>(data[row * cols + 1]), fused ? -208.0f : -224.0f);
      }
      ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());
    }
  }
}

TEST(NormFP8Test, MixedTemporaryRequiresCuTeDSL) {
  if (getDeviceComputeCapability() < hopperComputeCapability) {
    GTEST_SKIP() << "FP8 needs Hopper or newer";
  }
  const DisableCuTeDSL disable_cutedsl;
  const CudnnNormSelection cudnn_selection(CudnnUse::kDisabled);
  constexpr size_t rows = 128, cols = 1024;
  TensorWrapper input(nullptr, std::vector<size_t>{rows, cols}, DType::kFloat32);
  TensorWrapper gamma(nullptr, std::vector<size_t>{cols}, DType::kBFloat16);
  TensorWrapper rsigma(nullptr, std::vector<size_t>{rows}, DType::kFloat32);
  auto output =
      make_quantized_output("output", rows, cols, DType::kFloat8E4M3, Format::kFP8Current, false);
  TensorWrapper workspace;
  QuantizationConfigWrapper config;
  config.set_force_pow_2_scales(true);
  try {
    nvte_rmsnorm_fwd_v2(input.data(), gamma.data(), 1e-5f, output.data(), rsigma.data(),
                        workspace.data(), sm_count(), false, config, nullptr);
    FAIL() << "workspace query accepted a combination requiring CuTeDSL";
  } catch (const std::exception &e) {
    const std::string reason = e.what();
    EXPECT_NE(reason.find("Float32"), std::string::npos);
    EXPECT_NE(reason.find("BFloat16 temporary"), std::string::npos);
    EXPECT_NE(reason.find("current-scaling FP8"), std::string::npos);
    EXPECT_NE(reason.find("CuTeDSL"), std::string::npos);
  }
}

TEST(NormMxFp8Test, CompactRmsNormInferenceWithColumnwiseOutput) {
  if (getDeviceComputeCapability() < blackwellComputeCapability) {
    GTEST_SKIP() << "MXFP8 needs Blackwell";
  }
  const DisableCuTeDSL disable_cutedsl;
  const CudnnNormSelection cudnn_selection(CudnnUse::kForced);
  constexpr size_t rows = 128, cols = 4096;
  constexpr float epsilon = 1e-5f;
  const QuantCase c{NormType::RMSNorm, DType::kBFloat16, Format::kMXFP8, DType::kFloat8E4M3,
                    rows, cols, true, false, true};
  auto [input, gamma, beta] = NormInputs(c.norm, rows, cols, c.itype);
  Output output{"compact", false, make_output("z", c), NormStats(c.norm, rows, false)};

  // cuDNN's graph with both outputs requires training statistics. Even when cuDNN is forced,
  // inference uses the native fused kernel with room for aligned scratch statistics.
  const size_t workspace_bytes =
      run_norm_fwd_v2(c.norm, input, gamma, beta, epsilon, output.z, output.stats.mu,
                      output.stats.rsigma, sm_count(), false, nullptr);
  EXPECT_EQ(workspace_bytes, 256 + rows * sizeof(float) + 1);
  ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());

  auto stats = reference_stats<bf16>(c.norm, input, epsilon);
  std::vector<float> expected(rows * cols);
  compute_ref_output(c.norm, input.rowwise_cpu_dptr<bf16>(), gamma.rowwise_cpu_dptr<bf16>(),
                     static_cast<const bf16 *>(nullptr), expected.data(), stats.mu, stats.rsigma,
                     rows, cols, nullptr, 1.f, false, false);
  output.z.to_cpu();
  Mxfp8Format::check_reference<fp8e4m3>(c, output, expected);
}

TEST(NormMxFp8Test, CudnnRmsNormAffinePrecision) {
  if (getDeviceComputeCapability() < blackwellComputeCapability) {
    GTEST_SKIP() << "MXFP8 needs Blackwell";
  }
  if (cudnnGetVersion() < 92500) {
    GTEST_SKIP() << "Input-typed MXFP8 normalization needs cuDNN 9.25.0 or later";
  }

  const DisableCuTeDSL disable_cutedsl;
  constexpr size_t rows = 256, cols = 1024;
  constexpr float epsilon = 1.0f / 8192.0f;
  // The second magnitude scales to just under 152 rowwise and 304 columnwise in FP32.
  // Casting to FP16 or BF16 puts it exactly at those midpoints, which round to 160 and 320.
  std::vector<float> x(rows * cols, 1.0f);
  for (const DType dtype : {DType::kFloat16, DType::kBFloat16, DType::kFloat32}) {
    SCOPED_TRACE(test::typeName(dtype));
    auto input = make_hp_tensor(dtype, rows, cols, x);
    Tensor gamma("gamma", std::vector<size_t>{cols}, dtype);
    TRANSFORMER_ENGINE_TYPE_SWITCH_FP16_FP32_ONLY(
        dtype, InputType, auto *weights = gamma.rowwise_cpu_dptr<InputType>();
        std::fill_n(weights, cols, static_cast<InputType>(1.0f));
        weights[1] = static_cast<InputType>(152.0f / 256.0f););
    gamma.from_cpu();
    Tensor beta;
    auto [mu, rsigma] = NormStats(NormType::RMSNorm, rows);
    for (const CudnnUse cudnn : {CudnnUse::kForced, CudnnUse::kDisabled}) {
      SCOPED_TRACE(cudnn == CudnnUse::kForced ? "cuDNN forced" : "cuDNN disabled");
      const CudnnNormSelection cudnn_selection(cudnn);
      auto output =
          make_quantized_output("output", rows, cols, DType::kFloat8E4M3, Format::kMXFP8, true);
      run_norm_fwd_v2(NormType::RMSNorm, input, gamma, beta, epsilon, output, mu, rsigma,
                      sm_count(), false, nullptr);
      ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());
      output.to_cpu();
      const auto *row_data = output.rowwise_cpu_dptr<fp8e4m3>();
      const auto *col_data = output.columnwise_cpu_dptr<fp8e4m3>();
      const auto *row_scales = output.rowwise_cpu_scale_inv_ptr<uint8_t>();
      const auto *col_scales = output.columnwise_cpu_scale_inv_ptr<uint8_t>();
      EXPECT_EQ(row_scales[0], FP32_EXPONENT_BIAS - 8);
      EXPECT_EQ(col_scales[0], FP32_EXPONENT_BIAS - 8);
      EXPECT_EQ(col_scales[1], FP32_EXPONENT_BIAS - 9);
      EXPECT_EQ(static_cast<float>(row_data[0]), 256.0f);
      EXPECT_EQ(static_cast<float>(col_data[0]), 256.0f);
      const float row_value = static_cast<float>(row_data[1]);
      // Check that both directions quantize the same normalized values. Some cuDNN engines
      // retain FP32 even when the graph declares the virtual tensor in the input dtype.
      if (dtype != DType::kFloat32 && cudnn == CudnnUse::kForced) {
        EXPECT_TRUE(row_value == 144.0f || row_value == 160.0f) << row_value;
      } else {
        EXPECT_EQ(row_value, 144.0f);
      }
      EXPECT_EQ(static_cast<float>(col_data[1]), 2.0f * row_value);
    }
  }
}

TEST(NormMxFp8Test, LegacyMixedRmsNormWithoutCuTeDSL) {
  if (getDeviceComputeCapability() < blackwellComputeCapability) {
    GTEST_SKIP() << "MXFP8 needs Blackwell";
  }
  const DisableCuTeDSL disable_cutedsl;
  const CudnnNormSelection cudnn_selection(CudnnUse::kDisabled);
  const QuantCase c{NormType::RMSNorm,
                    DType::kFloat32,
                    Format::kMXFP8,
                    DType::kFloat8E4M3,
                    128,
                    1024,
                    true,
                    false,
                    false};
  const float epsilon = 1e-5f;
  auto [input, gamma, beta] = NormInputs(c.norm, c.rows, c.cols, c.itype, DType::kBFloat16);
  Output o{"", false, make_output("output", c), NormStats(c.norm, c.rows)};
  run_norm_fwd(c.norm, input, gamma, beta, epsilon, o.z, o.stats.mu, o.stats.rsigma, sm_count(),
               false);
  const RefStats stats =
      check_stats<fp32>(c.norm, input, o.stats.mu, o.stats.rsigma, true, epsilon);
  std::vector<float> y(c.rows * c.cols);
  compute_ref_output(c.norm, input.rowwise_cpu_dptr<fp32>(), gamma.rowwise_cpu_dptr<bf16>(),
                     static_cast<const bf16 *>(nullptr), y.data(), stats.mu, stats.rsigma, c.rows,
                     c.cols, nullptr, 1.f, false, false);
  o.z.to_cpu();
  Mxfp8Format::check_reference<fp8e4m3>(c, o, y);
}

TEST_P(NormFP8TestSuite, TestNormFP8) { run_case(GetParam()); }

INSTANTIATE_TEST_SUITE_P(OperatorTest, NormFP8TestSuite, ::testing::ValuesIn(make_fp8_cases()),
                         [](const testing::TestParamInfo<QuantCase> &info) {
                           const QuantCase &c = info.param;
                           return normToString.at(c.norm) + "_" + test::typeName(c.itype) + "X" +
                                  test::typeName(c.otype) + "X" + std::to_string(c.rows) + "X" +
                                  std::to_string(c.cols) + "X" +
                                  (c.format == Format::kFP8Delayed ? "delayed" : "current") +
                                  (c.columnwise ? "Xtransposed" : "") +
                                  (c.empty_stats ? "Xempty_stats" : "") +
                                  (c.cudnn == CudnnUse::kForced    ? "Xcudnn"
                                   : c.cudnn == CudnnUse::kDefault ? "Xdefault"
                                                                   : "") +
                                  (c.amax_above_output ? "Xamax_above_output" : "");
                         });

NormInputs unit_bf16_layernorm_inputs(size_t rows, size_t cols) {
  NormInputs inputs(NormType::LayerNorm, rows, cols, DType::kBFloat16);
  auto *x = inputs.input.rowwise_cpu_dptr<bf16>();
  for (size_t i = 0; i < rows * cols; ++i) x[i] = bf16(i % 2 ? -1.f : 1.f);
  std::fill_n(inputs.gamma.rowwise_cpu_dptr<bf16>(), cols, bf16(1.f));
  std::fill_n(inputs.beta.rowwise_cpu_dptr<bf16>(), cols, bf16(0.f));
  inputs.input.from_cpu();
  inputs.gamma.from_cpu();
  inputs.beta.from_cpu();
  return inputs;
}

TEST(NormMxFP8Test, ForcedCudnnLayerNorm) {
  if (getDeviceComputeCapability() < blackwellComputeCapability) {
    GTEST_SKIP() << "MXFP8 needs Blackwell";
  }
  constexpr size_t rows = 768, cols = 2304;
  constexpr auto norm = NormType::LayerNorm;
  constexpr auto dtype = DType::kBFloat16;
  const CudnnNormSelection forced(CudnnUse::kForced);
  // With unit variance and identity affine parameters, casting x gives the exact payload
  // and block scales in both orientations, independently of the normalization engine.
  auto [input, gamma, beta] = unit_bf16_layernorm_inputs(rows, cols);
  for (bool training : {false, true}) {
    SCOPED_TRACE(training);
    const QuantCase c{norm, dtype, Format::kMXFP8, DType::kFloat8E4M3, rows, cols, training, false,
                      !training, CudnnUse::kForced};
    Output o{"compact", false, make_output("z", c), NormStats(norm, rows, training)};
    run_norm_fwd(norm, input, gamma, beta, 0.f, o.z, o.stats.mu, o.stats.rsigma, sm_count(), false);
    check_stats<bf16>(norm, input, o.stats.mu, o.stats.rsigma, training, 0.f);
    auto ref = make_output("ref", c);
    quantize_reference(input, ref, c.format);
    ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());
    o.z.to_cpu();
    ref.to_cpu();
    Mxfp8Format::check_vs_cast<fp8e4m3>(c, o, ref);
  }
}

class MxNormTestSuite
    : public ::testing::TestWithParam<
          std::tuple<NormType, transformer_engine::DType, transformer_engine::DType,
                     std::pair<size_t, size_t>, bool, bool, bool, bool, bool>> {};

TEST_P(MxNormTestSuite, TestMxNorm) {
  const auto &[norm_type, input_type, output_type, size, zero_centered_gamma, is_training,
               zero_centered_gamma_in_weight_dtype, use_cudnn, empty_stats] = GetParam();

  run_case({norm_type, input_type, Format::kMXFP8, output_type, size.first, size.second,
            is_training, zero_centered_gamma, empty_stats,
            use_cudnn ? CudnnUse::kForced : CudnnUse::kDisabled, false,
            zero_centered_gamma_in_weight_dtype, false});
}

std::string mx_case_name(const testing::TestParamInfo<MxNormTestSuite::ParamType> &info) {
  const auto &[norm, itype, otype, size, zcg, is_training, gamma_in_weight_dtype, use_cudnn,
               empty_stats] = info.param;
  return normToString.at(norm) + "_" + test::typeName(itype) + "X" + test::typeName(otype) + "X" +
         std::to_string(size.first) + "X" + std::to_string(size.second) + "X" +
         std::to_string(zcg) + "out" + std::to_string(int(is_training) + 1) + "x" +
         std::to_string(gamma_in_weight_dtype) + (use_cudnn ? "Xcudnn" : "") +
         (empty_stats ? "Xempty_stats" : "");
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTest, MxNormTestSuite,
    ::testing::Combine(::testing::Values(NormType::LayerNorm, NormType::RMSNorm),
                       ::testing::Values(DType::kFloat32, DType::kBFloat16, DType::kFloat16),
                       ::testing::Values(DType::kFloat8E5M2, DType::kFloat8E4M3),
                       ::testing::ValuesIn(test_cases), ::testing::Values(true, false),
                       ::testing::Values(true, false), ::testing::Values(true, false),
                       ::testing::Values(false, true), ::testing::Values(false, true)),
    mx_case_name);

class MxNormSwizzledScalesTestSuite
    : public ::testing::TestWithParam<std::tuple<
          transformer_engine::DType, transformer_engine::DType, std::pair<size_t, size_t>, bool>> {
};

TEST_P(MxNormSwizzledScalesTestSuite, TestMxRMSNormSwizzledScales) {
  const auto [itype, otype, size, columnwise] = GetParam();
  const auto [rows, cols] = size;
  const QuantCase c{NormType::RMSNorm, itype, Format::kMXFP8, otype, rows, cols,
                    columnwise,        false, false};
  TRANSFORMER_ENGINE_TYPE_SWITCH_FP8_ONLY(otype, OutputType,
                                          performSwizzledScalesTest<OutputType>(c););
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTest, MxNormSwizzledScalesTestSuite,
    ::testing::Combine(::testing::Values(DType::kFloat32, DType::kBFloat16, DType::kFloat16),
                       ::testing::Values(DType::kFloat8E5M2, DType::kFloat8E4M3),
                       ::testing::ValuesIn(swizzled_scales_test_cases),
                       ::testing::Values(true, false)),
    [](const testing::TestParamInfo<MxNormSwizzledScalesTestSuite::ParamType> &info) {
      return test::typeName(std::get<0>(info.param)) + "X" +
             test::typeName(std::get<1>(info.param)) + "X" +
             std::to_string(std::get<2>(info.param).first) + "X" +
             std::to_string(std::get<2>(info.param).second) + "X" +
             std::to_string(int(std::get<3>(info.param)) + 1) + "x";
    });

class MxNormPartialTilesTestSuite : public ::testing::TestWithParam<QuantCase> {};

TEST_P(MxNormPartialTilesTestSuite, TestMxNormPartialTiles) { run_case(GetParam()); }

INSTANTIATE_TEST_SUITE_P(OperatorTest, MxNormPartialTilesTestSuite,
                         ::testing::ValuesIn(make_mx_cases()),
                         [](const testing::TestParamInfo<QuantCase> &info) {
                           const QuantCase &c = info.param;
                           return normToString.at(c.norm) + "_" + test::typeName(c.itype) + "X" +
                                  test::typeName(c.otype) + "X" + std::to_string(c.rows) + "X" +
                                  std::to_string(c.cols) + (c.columnwise ? "X2x" : "X1x") +
                                  (c.zero_centered_gamma ? "Xzcg" : "");
                         });

#if FP4_TYPE_SUPPORTED

TEST(NormNVFP4Test, AffinePrecision) {
  if (getDeviceComputeCapability() < blackwellComputeCapability) {
    GTEST_SKIP() << "NVFP4 needs Blackwell";
  }
  const CudnnNormSelection cudnn_selection(CudnnUse::kDisabled);
  constexpr size_t rows = 256, cols = 256;
  constexpr float amax = 1.0f + 5.0f / 4096.0f;
  // After block scaling the second value straddles the FP4 midpoint 5 with FP32 and BF16.
  auto [input, gamma, beta] = make_unit_norm_input(rows, cols, amax, 3416.0f / 4096.0f);
  for (const NormType norm : {NormType::LayerNorm, NormType::RMSNorm}) {
    SCOPED_TRACE(normToString.at(norm));
    NormStats stats(norm, rows);
    for (const bool columnwise : {false, true}) {
      SCOPED_TRACE(columnwise);
      auto output = make_quantized_output("output", rows, cols, DType::kFloat4E2M1, Format::kNVFP4,
                                          columnwise);
      const auto run = [&, &x = input, &weight = gamma, &bias = beta] {
        return run_norm_fwd_v2(norm, x, weight, bias, 0.0f, output, stats.mu, stats.rsigma,
                               sm_count(), false, nullptr);
      };
      const bool expect_decline =
          columnwise && cutedsl_runs_fwd(cols) && strict_cutedsl_diagnostics();
      if (expect_decline) {
        try {
          run();
          ADD_FAILURE() << "Strict CuTeDSL diagnostics must report unsupported NVFP4 columns";
        } catch (const std::runtime_error &e) {
          EXPECT_NE(std::string(e.what()).find("NVFP4 output must be row-wise only"),
                    std::string::npos)
              << e.what();
        }
      }
      const DisableCuTeDSL disable_cutedsl(expect_decline);
      const size_t workspace_bytes = run();
      const bool fused = !columnwise && cutedsl_runs_fwd(cols);
      if (fused) {
        EXPECT_EQ(workspace_bytes, 1u);
      } else {
        EXPECT_GE(workspace_bytes, rows * cols * sizeof(bf16));
      }
      output.to_cpu();
      EXPECT_EQ(output.amax(), fused ? amax : 1.0f);
      const auto *data = bytes(output.rowwise_cpu_dptr<fp4e2m1>());
      const uint8_t expected_pair = fused ? 0xE7 : 0xF7;  // +6 and either -4 or -6.
      for (size_t row = 0; row < rows; ++row) {
        EXPECT_EQ(data[row * cols / 2], expected_pair);
      }
      if (columnwise) {
        EXPECT_EQ(output.amax_columnwise(), output.amax());
      }
      ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());
    }
  }
}

#if CUDA_VERSION >= 13040
TEST(NormNVFP4Test, UE5M3Scales) {
  if (getDeviceComputeCapability() != 107) GTEST_SKIP() << "UE5M3 normalization needs Rubin";
  const CudnnNormSelection cudnn_selection(CudnnUse::kDisabled);
  constexpr size_t rows = 128, cols = 256;
  // Both stored scales exceed FP16's range. The effective scale is 65536 in either case.
  constexpr float amax = 6.f * 65536.f;
  auto [input, gamma, beta] = make_unit_norm_input(rows, cols, amax, amax / 2);
  for (const auto norm : {NormType::LayerNorm, NormType::RMSNorm}) {
    SCOPED_TRACE(normToString.at(norm));
    NormStats stats(norm, rows);
    for (const bool with_amax : {true, false}) {
      SCOPED_TRACE(with_amax);
      Tensor output("output", std::vector<size_t>{rows, cols}, DType::kFloat4E2M1, true, false,
                    NVTE_NVFP4_1D_SCALING, DType::kFloat8UE5M3);
      if (!with_amax) output.set_tensor_amax_nullptr();
      const auto workspace_bytes = run_norm_fwd_v2(norm, input, gamma, beta, 0.f, output, stats.mu,
                                                   stats.rsigma, sm_count(), false, nullptr);
      if (cutedsl_runs_fwd(cols)) EXPECT_EQ(workspace_bytes, 1u);
      output.to_cpu();
      if (with_amax) EXPECT_EQ(output.amax(), amax);
      const auto *scales = output.rowwise_cpu_scale_inv_ptr<fp8ue5m3>();
      const auto *data = bytes(output.rowwise_cpu_dptr<fp4e2m1>());
      for (size_t row = 0; row < rows; ++row) {
        EXPECT_EQ(static_cast<float>(scales[row * (cols / 16)]), with_amax ? 114688.f : 65536.f);
        EXPECT_EQ(data[row * (cols / 2)], 0xD7);  // +6 and -3
      }
      ASSERT_NO_FATAL_FAILURE(expect_no_cuda_error());
    }
  }
}
#endif

class NormNVFP4TestSuite : public ::testing::TestWithParam<QuantCase> {};

TEST_P(NormNVFP4TestSuite, TestNormNVFP4) { run_case(GetParam()); }

INSTANTIATE_TEST_SUITE_P(OperatorTest, NormNVFP4TestSuite, ::testing::ValuesIn(make_nvfp4_cases()),
                         [](const testing::TestParamInfo<QuantCase> &info) {
                           const QuantCase &c = info.param;
                           return normToString.at(c.norm) + "_" + test::typeName(c.itype) + "X" +
                                  std::to_string(c.rows) + "X" + std::to_string(c.cols) +
                                  (c.columnwise ? "Xrowcol" : "Xrow") +
                                  (c.zero_centered_gamma ? "Xzcg" : "") +
                                  (c.empty_stats ? "Xempty_stats" : "");
                         });

#endif  // FP4_TYPE_SUPPORTED

TEST(NormFP8Test, RejectInvalidScalarMetadata) {
  const std::vector<size_t> shape{32, 128}, one{1}, two{2};
  constexpr auto f32 = DType::kFloat32;
  TensorWrapper x(nullptr, shape, f32), gamma(nullptr, std::vector<size_t>{128}, f32);
  TensorWrapper z(nullptr, shape, DType::kFloat8E4M3), stats;
  const auto query = [&]() {
    TensorWrapper workspace;
    nvte_rmsnorm_fwd_v2(x.data(), gamma.data(), 0.f, z.data(), stats.data(), workspace.data(),
                         sm_count(), false, nullptr, nullptr);
  };
  z.set_rowwise_scale_inv(nullptr, f32, one);
  EXPECT_THROW(query(), std::runtime_error);  // No scale or amax.
  z.set_scale(nullptr, f32, two);
  EXPECT_THROW(query(), std::runtime_error);
  z.set_scale(nullptr, DType::kBFloat16, one);
  EXPECT_THROW(query(), std::runtime_error);
  z.set_scale(nullptr, f32, one);
  z.set_amax(nullptr, f32, two);
  EXPECT_THROW(query(), std::runtime_error);
  z.set_amax(nullptr, f32, one);
  z.set_rowwise_scale_inv(nullptr, DType::kFloat8E8M0, one);
  EXPECT_THROW(query(), std::runtime_error);
  z.set_rowwise_scale_inv(nullptr, f32, two);
  EXPECT_THROW(query(), std::runtime_error);
}

TEST(NormFP8Test, SharedTransposeScale) {
  if (getDeviceComputeCapability() < hopperComputeCapability) GTEST_SKIP() << "FP8 needs Hopper";
  constexpr size_t rows = 32, cols = 128;
  constexpr auto f32 = DType::kFloat32;
  constexpr auto fp8 = DType::kFloat8E4M3;
  const CudnnNormSelection disabled(CudnnUse::kDisabled);
  const std::vector<size_t> shape{rows, cols}, transpose{cols, rows}, one{1};
  auto inputs = make_unit_norm_input(rows, cols, 1.f, 0.5f);
  NormStats stats(NormType::LayerNorm, rows);
  Tensor other("other", one, f32), noop("noop", one, f32);
  *other.rowwise_cpu_dptr<float>() = -2.f;
  other.from_cpu();
  *noop.rowwise_cpu_dptr<float>() = 0.f;
  noop.from_cpu();
  for (const bool current : {false, true}) {
    for (const bool staged : {false, true}) {
      SCOPED_TRACE(current);
      SCOPED_TRACE(staged);
      auto output = make_quantized_output("output", rows, cols, fp8,
                                          current ? Format::kFP8Current : Format::kFP8Delayed, true);
      output.set_scale_inv(-1.f);
      if (!current) output.set_scale(2.f);
      QuantizationConfigWrapper config;
      if (staged) config.set_noop_tensor(noop.data());
      TensorWrapper z(output.rowwise_dptr(), shape, fp8);
      auto *inverse = nvte_tensor_scale_inv(output.data());
      z.set_amax(nvte_tensor_amax(output.data()), f32, one);
      z.set_scale(current ? nullptr : nvte_tensor_scale(output.data()), f32, one);
      z.set_rowwise_scale_inv(inverse, f32, std::vector<size_t>{1, 1});
      z.set_columnwise_data(output.columnwise_dptr(), fp8, transpose);
      const auto run = [&](NVTETensor workspace) {
        nvte_layernorm_fwd_v2(std::get<0>(inputs).data(), std::get<1>(inputs).data(),
                              std::get<2>(inputs).data(), 0.f, z.data(), stats.mu.data(),
                              stats.rsigma.data(), workspace, sm_count(), false, config, nullptr);
      };
      Tensor workspace;
      z.set_columnwise_scale_inv(other.rowwise_dptr(), f32, one);
      EXPECT_THROW(run(workspace.data()), std::runtime_error);
      z.set_columnwise_scale_inv(inverse, f32, one);
      run(workspace.data());
      workspace = Tensor("workspace", workspace.rowwise_shape(), workspace.dtype());
      z.set_columnwise_scale_inv(other.rowwise_dptr(), f32, one);
      EXPECT_THROW(run(workspace.data()), std::runtime_error);
      EXPECT_EQ(output.rowwise_scale_inv(), -1.f);
      other.to_cpu();
      EXPECT_EQ(*other.rowwise_cpu_dptr<float>(), -2.f);
      z.set_columnwise_scale_inv(inverse, f32, one);
      z.set_rowwise_scale_inv(nullptr, f32, one);
      EXPECT_THROW(run(workspace.data()), std::runtime_error);
      z.set_rowwise_scale_inv(inverse, f32, std::vector<size_t>{1, 1});
      z.set_amax(nullptr, f32, one);
      EXPECT_THROW(run(workspace.data()), std::runtime_error);
      z.set_amax(nvte_tensor_amax(output.data()), f32, one);
      z.set_columnwise_data(nullptr, fp8, transpose);
      EXPECT_THROW(run(workspace.data()), std::runtime_error);
      z.set_columnwise_data(output.columnwise_dptr(), fp8, transpose);
      run(workspace.data());
      output.to_cpu();
      const float scale = current ? 448.f : 2.f;
      EXPECT_FLOAT_EQ(output.rowwise_scale_inv(), 1.f / scale);
      std::vector<float> expected(cols, 0.f);
      expected[0] = scale;
      expected[1] = -0.5f * scale;
      check_fp8_rows<fp8e4m3>(output, expected, rows);
    }
  }
}

TEST(NormFP8Test, ForwardMetadataQueryWithUnalignedInput) {
  if (getDeviceComputeCapability() < hopperComputeCapability) GTEST_SKIP() << "FP8 needs Hopper";
  constexpr size_t rows = 32, cols = 128;
  constexpr auto norm = NormType::LayerNorm;
  constexpr auto dtype = DType::kBFloat16;
  const CudnnNormSelection disabled(CudnnUse::kDisabled);
  const std::vector<size_t> shape{rows, cols};
  auto inputs = unit_bf16_layernorm_inputs(rows, cols);
  auto *x = inputs.input.rowwise_cpu_dptr<bf16>();
  auto storage = cuda_alloc<bf16>((rows * cols + 1) * sizeof(bf16));
  auto *offset = storage.get() + 1;
  ASSERT_EQ(cudaMemcpy(offset, x, rows * cols * sizeof(bf16), cudaMemcpyHostToDevice), cudaSuccess);
  TensorWrapper metadata(nullptr, shape, dtype), unaligned(offset, shape, dtype);
  std::vector<float> expected(cols);
  for (size_t i = 0; i < cols; ++i) expected[i] = i % 2 ? -448.f : 448.f;
  for (const bool training : {true, false}) {
    SCOPED_TRACE(training);
    NormStats stats(norm, rows, training);
    auto output = make_quantized_output("output", rows, cols, DType::kFloat8E4M3,
                                        Format::kFP8Current, true);
    const auto run = [&](NVTETensor in, NVTETensor workspace) {
      nvte_layernorm_fwd_v2(in, inputs.gamma.data(), inputs.beta.data(), 0.f, output.data(),
                            stats.mu.data(), stats.rsigma.data(), workspace, sm_count(), false,
                            nullptr, nullptr);
    };
    Tensor workspace;
    run(metadata.data(), workspace.data());
    ASSERT_GE(workspace.rowwise_shape().data[0], rows * cols * sizeof(bf16));
    workspace = Tensor("workspace", workspace.rowwise_shape(), workspace.dtype());
    if (strict_cutedsl_diagnostics()) {
      // Strict mode rejects the fallback from the fused kernel before the separate cast.
      EXPECT_THROW(run(unaligned.data(), workspace.data()), std::runtime_error);
      continue;
    }
    run(unaligned.data(), workspace.data());
    check_stats<bf16>(norm, inputs.input, stats.mu, stats.rsigma, training, 0.f);
    output.to_cpu();
    EXPECT_FLOAT_EQ(output.rowwise_scale_inv(), 1.f / 448.f);
    check_fp8_rows<fp8e4m3>(output, expected, rows);
  }
}

TEST(NormFP8Test, RejectColumnwiseOnlyOutputAtWorkspaceQuery) {
  const std::vector<size_t> shape{16, 128};
  TensorWrapper input(nullptr, shape, DType::kBFloat16);
  TensorWrapper gamma(nullptr, std::vector<size_t>{128}, DType::kBFloat16);
  TensorWrapper rsigma(nullptr, std::vector<size_t>{16}, DType::kFloat32);
  TensorWrapper z, workspace;
  z.set_columnwise_data(nullptr, DType::kFloat8E4M3, std::vector<size_t>{128, 16});
  z.set_columnwise_scale_inv(nullptr, DType::kFloat32, std::vector<size_t>{1});
  try {
    nvte_rmsnorm_fwd(input.data(), gamma.data(), 1e-5f, z.data(), rsigma.data(), workspace.data(),
                     sm_count(), false, nullptr);
    FAIL() << "the workspace query accepted columnwise-only per-tensor FP8 output";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("Columnwise-only per-tensor FP8"), std::string::npos)
        << e.what();
  }
}

enum class UnsupportedFormat { kMXFP8Row, kMXFP8RowCol, kNVFP4 };

class NormQuantizedUnsupportedArchTestSuite
    : public ::testing::TestWithParam<std::tuple<NormType, UnsupportedFormat>> {};

TEST_P(NormQuantizedUnsupportedArchTestSuite, TestNormQuantizedUnsupportedArch) {
  if (getDeviceComputeCapability() >= blackwellComputeCapability) {
    GTEST_SKIP() << "MXFP8 and NVFP4 outputs are supported from compute capability 10.0 on";
  }
  const auto [norm, format] = GetParam();
  const bool nvfp4 = format == UnsupportedFormat::kNVFP4;
  const size_t rows = 128, cols = 1024;
  auto [input, gamma, beta] = NormInputs(norm, rows, cols, DType::kBFloat16);
  auto [mu, rsigma] = NormStats(norm, rows);
  Tensor z = make_quantized_output("z", rows, cols, nvfp4 ? DType::kFloat4E2M1 : DType::kFloat8E4M3,
                                   nvfp4 ? Format::kNVFP4 : Format::kMXFP8,
                                   format == UnsupportedFormat::kMXFP8RowCol);
  const std::string expected =
      std::string(nvfp4 ? "NVFP4" : "MXFP8") + " output is not supported on compute capability";
  try {
    run_norm_fwd(norm, input, gamma, beta, 1e-5f, z, mu, rsigma, sm_count(), false);
    FAIL() << "the forward did not raise an error";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
  }
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

std::string unsupported_arch_case_name(
    const testing::TestParamInfo<NormQuantizedUnsupportedArchTestSuite::ParamType> &info) {
  static const char *const formats[] = {"_mxfp8_row", "_mxfp8_rowcol", "_nvfp4"};
  return normToString.at(std::get<0>(info.param)) +
         formats[static_cast<int>(std::get<1>(info.param))];
}

INSTANTIATE_TEST_SUITE_P(OperatorTest, NormQuantizedUnsupportedArchTestSuite,
                         ::testing::Combine(::testing::Values(NormType::LayerNorm,
                                                              NormType::RMSNorm),
                                            ::testing::Values(UnsupportedFormat::kMXFP8Row,
                                                              UnsupportedFormat::kMXFP8RowCol,
                                                              UnsupportedFormat::kNVFP4)),
                         unsupported_arch_case_name);
