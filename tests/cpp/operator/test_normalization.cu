/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

// Check LayerNorm, RMSNorm and fused residual gradients against CPU references. Compare the
// statistics independently, then reuse the device statistics to isolate affine and gradient errors.

#include <algorithm>
#include <cmath>
#include <exception>
#include <memory>
#include <tuple>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <gtest/gtest.h>

#include <transformer_engine/normalization.h>
#include <transformer_engine/transformer_engine.h>
#include "../test_common.h"
#include "normalization/plan_cache.h"
#include "test_normalization.h"

using namespace transformer_engine;
using namespace test;

namespace {

enum class Variant { LayerNorm, RMSNorm, RMSNormAdd };
enum class Dist { Uniform, Shifted, LargeMean, Outliers };

struct SweepCase {
  Variant variant;
  DType itype;
  DType wtype;
  DType otype;
  size_t rows;
  size_t cols;
  bool zero_centered_gamma;
  bool gamma_in_weight_dtype;  // nvte_enable_zero_centered_gamma_in_weight_dtype
  Dist dist;
  bool empty_stats = false;  // forward without statistics (and no backward)
  int sm_margin = 0;         // SMs left to other kernels
  CudnnUse cudnn = CudnnUse::kDefault;
  DType dztype = DType::kNumTypes;  // Defaults to the weight dtype
  DType addtype = DType::kNumTypes; // Defaults to the weight dtype
};

// dz and add are converted from their storage types for the FP32 reference.
template <typename InputType, typename WeightType>
void compute_ref_backward(const NormType norm_type, const float *output_grad, const float *add,
                          const InputType *data, const float *mu, const float *rsigma,
                          const WeightType *gamma, InputType *data_grad, WeightType *gamma_grad,
                          WeightType *beta_grad, const size_t N, const size_t H,
                          const bool zero_centered_gamma, const bool gamma_in_weight_dtype) {
  using compute_t = float;
  std::vector<compute_t> dgamma(H, 0.f);
  std::vector<compute_t> dbeta(H, 0.f);

  for (size_t i = 0; i < N; ++i) {
    auto local_mu = (norm_type == LayerNorm) ? mu[i] : 0.;
    compute_t mdy = 0, mdyy = 0;
    for (size_t j = 0; j < H; ++j) {
      const compute_t x = static_cast<compute_t>(data[i * H + j]);
      const compute_t y = (x - local_mu) * rsigma[i];
      compute_t g = compute_gamma(gamma[j], zero_centered_gamma, gamma_in_weight_dtype);
      const compute_t dz = static_cast<compute_t>(output_grad[i * H + j]);
      const compute_t dy = g * dz;
      dgamma[j] += y * dz;
      if (norm_type == LayerNorm) {
        dbeta[j] += dz;
        mdy += dy;
      }
      mdyy += dy * y;
    }
    mdy /= H;
    mdyy /= H;

    for (size_t j = 0; j < H; ++j) {
      const compute_t x = static_cast<compute_t>(data[i * H + j]);
      const compute_t y = (x - local_mu) * rsigma[i];
      compute_t g = compute_gamma(gamma[j], zero_centered_gamma, gamma_in_weight_dtype);
      const compute_t dz = static_cast<compute_t>(output_grad[i * H + j]);
      const compute_t dy = g * dz;
      const compute_t a = add == nullptr ? 0.f : add[i * H + j];
      const compute_t dx = a + rsigma[i] * (dy - mdyy * y - mdy);
      data_grad[i * H + j] = static_cast<InputType>(dx);
    }
  }

  for (size_t j = 0; j < H; ++j) gamma_grad[j] = static_cast<WeightType>(dgamma[j]);
  if (norm_type == LayerNorm)
    for (size_t j = 0; j < H; ++j) beta_grad[j] = static_cast<WeightType>(dbeta[j]);
}

inline bool cutedsl_runs_high_precision_fwd() {
  const int cc = getDeviceComputeCapability();
  return cutedsl_backend_enabled() &&
         (cc == 80 || cc == 86 || cc == 89 || cutedsl_runs_on_device());
}

inline bool cutedsl_runs_bwd() {
  const int cc = getDeviceComputeCapability();
  return cutedsl_backend_enabled() &&
         (cc == 80 || cc == 86 || cc == 89 || cc == hopperComputeCapability ||
          (cc >= 100 && cc < 110) || cc == 120);
}

// Backward through the C API (workspace query, then the call). With_add: RMSNorm with the fused
// addition of `add` to the input gradient. RMSNorm ignores mu and dbeta.
inline void run_norm_bwd(const NormType norm_type, const bool with_add, Tensor &dz, Tensor &x,
                         Tensor &add, Tensor &mu, Tensor &rsigma, Tensor &gamma, Tensor &dx,
                         Tensor &dgamma, Tensor &dbeta, const int sm_count,
                         const bool zero_centered_gamma, cudaStream_t stream = nullptr) {
  run_with_norm_workspace([&](NVTETensor workspace) {
    if (norm_type == NormType::LayerNorm) {
      nvte_layernorm_bwd(dz.data(), x.data(), mu.data(), rsigma.data(), gamma.data(), dx.data(),
                         dgamma.data(), dbeta.data(), workspace, sm_count, zero_centered_gamma, stream);
    } else if (with_add) {
      nvte_rmsnorm_bwd_add(dz.data(), x.data(), add.data(), rsigma.data(), gamma.data(), dx.data(),
                           dgamma.data(), workspace, sm_count, zero_centered_gamma, stream);
    } else {
      nvte_rmsnorm_bwd(dz.data(), x.data(), rsigma.data(), gamma.data(), dx.data(), dgamma.data(),
                       workspace, sm_count, zero_centered_gamma, stream);
    }
  }, stream);
}

std::vector<float> as_float(Tensor &tensor) {
  const size_t count = product(tensor.rowwise_shape());
  std::vector<float> result(count);
  if (count == 0) return result;
  TRANSFORMER_ENGINE_TYPE_SWITCH_FP16_FP32_ONLY(
      tensor.dtype(), StorageType, const auto *values = tensor.rowwise_cpu_dptr<StorageType>();
      std::transform(values, values + count, result.begin(),
                     [](StorageType value) { return static_cast<float>(value); }););
  return result;
}

template <typename InputType, typename WeightType, typename OutputType>
void performTest(const SweepCase &c, bool use_cutedsl = true, cudaStream_t stream = nullptr) {
  const DType itype = c.itype, wtype = c.wtype, otype = c.otype;
  const size_t N = c.rows, H = c.cols;
  const NormType norm_type = c.variant == Variant::LayerNorm ? NormType::LayerNorm
                                                             : NormType::RMSNorm;
  const bool with_add = c.variant == Variant::RMSNormAdd;
  const DType dztype = c.dztype == DType::kNumTypes ? wtype : c.dztype;
  const DType addtype = c.addtype == DType::kNumTypes ? wtype : c.addtype;
  const CudnnNormSelection cudnn_selection(c.cudnn);
  const bool use_cudnn = c.cudnn == CudnnUse::kForced;
  const bool cutedsl_fwd =
      use_cutedsl && (isFp8Type(otype) ? cutedsl_runs_fwd(H) : cutedsl_runs_high_precision_fwd());
  const bool cutedsl_bwd = use_cutedsl && cutedsl_runs_bwd();
  int device = 0;
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaGetDeviceProperties(&prop, device), cudaSuccess);
  if (use_cudnn && 10 * prop.major + prop.minor < hopperComputeCapability) {
    GTEST_SKIP() << "cuDNN normalizations need Hopper or newer";
  }
  if (use_cudnn && with_add && cudnnGetVersion() < 92100) {
    GTEST_SKIP() << "cuDNN < 9.21 does not support fused RMSNorm backward+add";
  }

  // TE's forward kernels do not widen their inputs or convert between 16-bit types.
  const bool legacy_output = sizeof(InputType) >= sizeof(OutputType) &&
                             !(itype == DType::kBFloat16 && otype == DType::kFloat16) &&
                             !(itype == DType::kFloat16 && otype == DType::kBFloat16);
  if (!cutedsl_fwd && !legacy_output && c.dztype == DType::kNumTypes) {
    GTEST_SKIP() << "TE's forward kernels do not write this output type";
  }
  const bool legacy_bwd = (itype == wtype || itype == DType::kFloat32) && dztype == wtype &&
                          (!with_add || addtype == wtype);
  const bool run_bwd = !c.empty_stats && (cutedsl_bwd || legacy_bwd);
  if (c.dztype != DType::kNumTypes && !run_bwd) {
    GTEST_SKIP() << "This backward dtype combination requires a supported CuTeDSL backward kernel";
  }
  // Zero-centered gamma with 1 added in the weight type: the CuTeDSL kernels (forward and backward)
  // and cuDNN (not its backward with the addition) honor it, TE's kernels do not.
  if (c.zero_centered_gamma && c.gamma_in_weight_dtype && !(cutedsl_fwd && cutedsl_bwd) &&
      !(use_cudnn && !with_add)) {
    GTEST_SKIP() << "Zero-centered gamma in the weight dtype is only supported by the CuTeDSL "
                    "kernels and cuDNN";
  }
  const bool gamma_in_weight_dtype = c.zero_centered_gamma && c.gamma_in_weight_dtype;
  // Without a mixed forward kernel, exercise the backward with the CPU reference statistics.
  const bool run_fwd = cutedsl_fwd || (itype == wtype && legacy_output);
  if (!run_fwd && !run_bwd) {
    GTEST_SKIP() << "This forward dtype combination requires a supported CuTeDSL kernel";
  }
  const bool layernorm = norm_type == NormType::LayerNorm;
  const float epsilon = 1e-5f;

  auto [input, gamma, beta] = NormInputs(norm_type, N, H, itype, wtype);
  auto [mu, rsigma] = NormStats(norm_type, N, !c.empty_stats);
  const auto shape = input.rowwise_shape();
  Tensor z, dz, bwd_add, dx, dgamma, dbeta;

  const bool fp8_out = isFp8Type(otype);
  if (run_fwd) {
    z = Tensor("z", shape, otype);
    if (fp8_out) {
      setRandomScale(&z);
    }
  }
  if (run_bwd) {
    dz = Tensor("dz", shape, dztype);
    dx = Tensor("dx", shape, itype);
    dgamma = Tensor("dgamma", gamma.rowwise_shape(), wtype);
    fillUniform(&dz);
    // Seed the weight gradients so the zero-row cases verify that backward writes zeros.
    fillUniform(&dgamma);
    if (layernorm) {
      dbeta = Tensor("dbeta", beta.rowwise_shape(), wtype);
      fillUniform(&dbeta);
    }
    if (with_add) {
      bwd_add = Tensor("bwd_add", shape, addtype);
      fillUniform(&bwd_add);
    }
  }
  InputType *x = input.rowwise_cpu_dptr<InputType>();
  if (c.dist == Dist::Shifted) {
    // A mean that is large against the spread: the variance must not lose it to cancellation.
    for (size_t i = 0; i < N * H; ++i) {
      x[i] = static_cast<InputType>(static_cast<float>(x[i]) + 100.f);
    }
    input.from_cpu();
  } else if (c.dist == Dist::LargeMean) {
    // A mean of 1000 with a standard deviation of 10 (the spacing of BF16 at 1000 is 4).
    for (size_t i = 0; i < N * H; ++i) {
      x[i] = static_cast<InputType>(static_cast<float>(x[i]) * 20.f + 1000.f);
    }
    input.from_cpu();
  } else if (c.dist == Dist::Outliers) {
    for (size_t i = 0; i < N * H; i += 997) {
      x[i] = static_cast<InputType>(static_cast<float>(x[i]) * 50.f);
    }
    input.from_cpu();
  }

  auto stats = reference_stats<InputType>(norm_type, input, epsilon);
  if (!run_fwd) {
    if (layernorm) {
      std::copy(stats.cpu_mu.begin(), stats.cpu_mu.end(), mu.rowwise_cpu_dptr<float>());
      mu.from_cpu();
    }
    std::copy(stats.cpu_rsigma.begin(), stats.cpu_rsigma.end(), rsigma.rowwise_cpu_dptr<float>());
    rsigma.from_cpu();
  }
  const int sms = prop.multiProcessorCount - c.sm_margin;
  {
    GammaInWeightDtype guard(gamma_in_weight_dtype);
    if (run_fwd) {
      run_norm_fwd(norm_type, input, gamma, beta, epsilon, z, mu, rsigma, sms,
                   c.zero_centered_gamma, stream);
    }
    if (run_bwd) {
      run_norm_bwd(norm_type, with_add, dz, input, bwd_add, mu, rsigma, gamma, dx, dgamma, dbeta,
                   sms, c.zero_centered_gamma, stream);
    }
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  const auto *host_gamma = gamma.rowwise_cpu_dptr<WeightType>();
  if (run_fwd) {
    if (!c.empty_stats) {
      compare_stats(norm_type, mu, rsigma, stats);
    }
    std::vector<OutputType> ref_output(N * H);
    const auto *host_beta = layernorm ? beta.rowwise_cpu_dptr<WeightType>() : nullptr;
    // FP8 output uses the scale of z. Amax is computed before scaling.
    const float ref_scale = fp8_out ? z.scale() : 1.f;
    float ref_amax = 0.f;
    compute_ref_output(norm_type, x, host_gamma, host_beta, ref_output.data(), stats.mu,
                       stats.rsigma, N, H, &ref_amax, ref_scale, c.zero_centered_gamma,
                       gamma_in_weight_dtype);
    if (fp8_out) {
      const auto [atol_amax, rtol_amax] = getTolerances(DType::kFloat32);
      compareResults("amax", z.amax(), ref_amax, atol_amax, rtol_amax);
      compareResults("scale_inv", z.rowwise_scale_inv(), 1.f / ref_scale, atol_amax, rtol_amax);
    }
    auto [atol, rtol] = getTolerances(otype);
    if (otype == DType::kFloat32) {
      atol = 5e-7;
    }
    compareResults("output", z, ref_output.data(), true, atol, rtol);
  }
  if (!run_bwd) {
    return;
  }
  std::vector<InputType> ref_dx(N * H);
  std::vector<WeightType> ref_dgamma(H), ref_dbeta(layernorm ? H : 0);
  const auto host_dz = as_float(dz);
  const auto host_add = with_add ? as_float(bwd_add) : std::vector<float>{};
  compute_ref_backward(norm_type, host_dz.data(), with_add ? host_add.data() : nullptr, x, stats.mu,
                       stats.rsigma, host_gamma, ref_dx.data(), ref_dgamma.data(), ref_dbeta.data(),
                       N, H, c.zero_centered_gamma, gamma_in_weight_dtype);

  const double atol_bwd = 5e-4, rtol_bwd = 5e-4;
  compareResults("dx", dx, ref_dx.data(), true, atol_bwd, rtol_bwd);
  compareResults("dgamma", dgamma, ref_dgamma.data(), true, atol_bwd, rtol_bwd);
  if (layernorm) {
    compareResults("dbeta", dbeta, ref_dbeta.data(), true, atol_bwd, rtol_bwd);
  }
}

template <typename InputType, typename WeightType, typename OutputType>
bool dispatch(const SweepCase &c) {
  if (c.itype == TypeInfo<InputType>::dtype && c.wtype == TypeInfo<WeightType>::dtype &&
      c.otype == TypeInfo<OutputType>::dtype) {
    performTest<InputType, WeightType, OutputType>(c);
    return true;
  }
  return false;
}

// Include sub-vector widths, partial vectors and rows split across CTAs.
const std::vector<size_t> kHiddenSizes = {1,    2,    8,    17,   24,   40,   65,    100,   128,  136,  200,
                                          640,  1000, 1001, 1024, 1028, 1032, 1152,  2056,  2560, 3072,
                                          4096, 4100, 4104, 5120, 7168, 8200, 9216, 12345, 16384, 17280};

std::vector<SweepCase> make_cases() {
  std::vector<SweepCase> cases;
  const DType bf16 = DType::kBFloat16, f16 = DType::kFloat16, f32 = DType::kFloat32;
  const std::vector<Variant> variants = {Variant::LayerNorm, Variant::RMSNorm,
                                         Variant::RMSNormAdd};
  const size_t row_choices[3] = {1, 37, 200};
  for (size_t i = 0; i < kHiddenSizes.size(); ++i) {
    for (const Variant v : variants) {
      cases.push_back({v, bf16, bf16, bf16, row_choices[i % 3], kHiddenSizes[i], false, false,
                       Dist::Uniform});
    }
  }
  // Large hidden sizes (clusters) with few rows, and more row blocks than the persistent kernels
  // have CTAs and stages (a partial last block).
  for (const Variant v : variants) {
    cases.push_back({v, bf16, bf16, bf16, 8, 65536, false, false, Dist::Uniform});
    cases.push_back({v, bf16, bf16, bf16, 4, 67712, false, false, Dist::Uniform});
    cases.push_back({v, bf16, bf16, bf16, 3, 131080, false, false, Dist::Uniform});
    cases.push_back({v, bf16, bf16, bf16, 2, 262144, false, false, Dist::Uniform});
    cases.push_back({v, bf16, bf16, bf16, 20011, 1024, false, false, Dist::Uniform});
    cases.push_back({v, bf16, bf16, bf16, 20011, 4096, false, false, Dist::Uniform});
  }
  // Exercise cluster layouts on wide rows and incomplete column tiles.
  {
    const std::pair<size_t, size_t> shapes[] = {{1, 9216},     {96, 12416},  {640, 16384},
                                                {1, 20608},    {96, 28672},  {640, 30080},
                                                {1, 32768},    {96, 40960},  {640, 49152},
                                                {3, 49152},    {96, 65536},  {3, 65536},
                                                {96, 12296},   {640, 20488}, {1, 30000}};
    for (const Variant v : variants) {
      for (const auto &[rows, cols] : shapes) {
        const bool listed = std::any_of(cases.begin(), cases.end(), [&](const SweepCase &c) {
          return c.variant == v && c.itype == bf16 && c.wtype == bf16 && c.otype == bf16 &&
                 c.rows == rows && c.cols == cols && !c.zero_centered_gamma &&
                 c.dist == Dist::Uniform && !c.empty_stats && c.sm_margin == 0;
        });
        if (!listed) {
          cases.push_back({v, bf16, bf16, bf16, rows, cols, false, false, Dist::Uniform});
        }
      }
    }
  }
  // Partial column tiles in the two- and four-CTA RMSNorm backward layouts.
  for (const size_t cols : {44040, 66552}) {
    cases.push_back({Variant::RMSNorm, bf16, bf16, bf16, 257, cols, false, false, Dist::Uniform});
  }
  // Reserved SMs: the kernels loop over row blocks with the same layouts.
  for (const Variant v : {Variant::LayerNorm, Variant::RMSNorm}) {
    cases.push_back({v, bf16, bf16, bf16, 96, 20608, false, false, Dist::Uniform, false, 8});
    cases.push_back({v, bf16, bf16, bf16, 3000, 65536, false, false, Dist::Uniform, false, 8});
  }
  // cuDNN's E[x^2] - E[x]^2 loses precision when the mean is large relative to the spread.
  const CudnnUse no_cudnn = CudnnUse::kDisabled;
  cases.push_back({Variant::LayerNorm, bf16, bf16, bf16, 64, 1024, false, false, Dist::Shifted,
                   false, 0, no_cudnn});
  cases.push_back({Variant::LayerNorm, f16, f16, f16, 64, 4096, false, false, Dist::Shifted, false,
                   0, no_cudnn});
  cases.push_back({Variant::RMSNorm, bf16, bf16, bf16, 64, 4096, false, false, Dist::Shifted});
  for (const Variant v : variants) {
    cases.push_back({v, bf16, bf16, bf16, 128, 2560, false, false, Dist::Outliers});
  }
  cases.push_back({Variant::LayerNorm, bf16, bf16, bf16, 64, 1024, false, false, Dist::LargeMean,
                   false, 0, no_cudnn});
  cases.push_back({Variant::LayerNorm, f16, f16, f16, 64, 4096, false, false, Dist::LargeMean,
                   false, 0, no_cudnn});
  // Forward without statistics (an inference).
  for (const Variant v : {Variant::LayerNorm, Variant::RMSNorm}) {
    cases.push_back({v, bf16, bf16, bf16, 37, 1000, false, false, Dist::Uniform, true});
    cases.push_back({v, bf16, bf16, bf16, 200, 4096, false, false, Dist::Uniform, true});
  }
  // BF16 full and partial CTA row blocks on each side of the narrow forward layout threshold.
  for (const Variant v : {Variant::LayerNorm, Variant::RMSNorm}) {
    for (const size_t rows : {4095, 4096, 4097}) {
      cases.push_back({v, bf16, bf16, bf16, rows, 512, false, false, Dist::Uniform,
                       false, 0, no_cudnn});
    }
  }
  // The automatic BF16 RMSNorm route for wider rows, including inference with zero-centered gamma.
  cases.push_back({Variant::RMSNorm, bf16, bf16, bf16, 8193, 896, false, false, Dist::Uniform});
  cases.push_back({Variant::RMSNorm, bf16, bf16, bf16, 8193, 1024, true, false, Dist::Uniform,
                   true});
  // An expert can receive zero tokens. Its parameter gradients must still be zero.
  for (const CudnnUse cudnn : {CudnnUse::kDefault, CudnnUse::kDisabled, CudnnUse::kForced}) {
    for (const Variant v : variants) {
      cases.push_back({v, bf16, bf16, bf16, 0, 1024, false, false, Dist::Uniform, false, 0, cudnn});
    }
    for (const Variant v : {Variant::LayerNorm, Variant::RMSNorm}) {
      cases.push_back({v, bf16, bf16, bf16, 0, 1024, false, false, Dist::Uniform, true, 0, cudnn});
    }
  }
  cases.push_back({Variant::LayerNorm, bf16, bf16, bf16, 1000, 2048, false, false, Dist::Uniform,
                   false, 8});
  cases.push_back({Variant::RMSNormAdd, bf16, bf16, bf16, 1000, 2048, false, false, Dist::Uniform,
                   false, 8});
  // (input, weight, output) types, with zero-centered gamma at the larger hidden size.
  const DType types[][3] = {{bf16, f32, bf16}, {f16, f16, f16}, {f16, f32, f32},
                            {bf16, bf16, f32}, {bf16, bf16, f16}, {f32, f32, f32},
                            {f32, bf16, f32},  {f32, bf16, bf16}, {f32, bf16, f16},
                            {f32, f16, f32},   {f32, f16, bf16},  {f32, f16, f16}};
  for (const auto &t : types) {
    for (const Variant v : variants) {
      cases.push_back({v, t[0], t[1], t[2], 37, 1000, false, false, Dist::Uniform});
      cases.push_back({v, t[0], t[1], t[2], 64, 4096, true, false, Dist::Uniform});
      // cuDNN forced: where it does not support the types, another backend runs.
      cases.push_back({v, t[0], t[1], t[2], 64, 4096, false, false, Dist::Uniform, false, 0,
                       CudnnUse::kForced});
    }
  }
  // Mixed dtypes on both sides of the 128-column boundary and in a wide row.
  for (const Variant v : variants) {
    const DType addtype = v == Variant::RMSNormAdd ? f32 : DType::kNumTypes;
    cases.push_back(
        {v, f32, f16, bf16, 37, 127, false, false, Dist::Uniform, false, 0, no_cudnn, bf16});
    cases.push_back(
        {v, f32, bf16, f16, 37, 129, true, true, Dist::Uniform, false, 1, no_cudnn, f16, addtype});
    cases.push_back(
        {v, bf16, f32, bf16, 37, 8193, false, false, Dist::Uniform, false, 0, no_cudnn, f16});
  }
  for (const Variant v : {Variant::LayerNorm, Variant::RMSNorm}) {
    cases.push_back({v, f16, f32, f32, 37, 3, false, false, Dist::Uniform, true, 0, no_cudnn});
  }
  // Independent dz and add types through both the bulk-copy and vector-copy paths.
  for (const Variant v : variants) {
    cases.push_back({v, f32, f32, bf16, 257, 8192, false, false, Dist::Uniform, false, 0,
                     CudnnUse::kDisabled, bf16});
    for (const DType i : {f32, bf16, f16}) {
      for (const DType w : {f32, bf16, f16}) {
        for (const DType dz : {f32, bf16, f16}) {
          const size_t cols = dz == f16 ? 1028 : 1040;
          cases.push_back({v, i, w, i, 37, cols, false, false, Dist::Uniform, false, 0,
                           CudnnUse::kDisabled, dz});
          if (v == Variant::RMSNormAdd && i != w) {
            cases.push_back({v, i, w, i, 37, cols, false, false, Dist::Uniform, false, 0,
                             CudnnUse::kDisabled, dz, i});
          }
        }
      }
    }
  }
  // Zero-centered gamma with 1 added in the weight type.
  for (const DType t : {bf16, f16}) {
    for (const Variant v : variants) {
      for (const size_t cols : {1024, 5120}) {
        cases.push_back({v, t, t, t, 128, cols, true, true, Dist::Uniform});
      }
    }
  }
  // Partial tiles with native CUDA dtype combinations, including delayed FP8 scaling.
  const DType e4m3 = DType::kFloat8E4M3;
  const DType io_types[][2] = {{f32, f32},  {f32, bf16},  {f32, f16}, {f32, e4m3},
                               {bf16, bf16}, {bf16, e4m3}, {f16, f16}, {f16, e4m3}};
  const std::pair<size_t, size_t> io_shapes[] = {
      {71, 229}, {29, 541}, {101, 4096}, {768, 6144}, {2048, 12288}};
  for (const CudnnUse cudnn : {CudnnUse::kForced, CudnnUse::kDisabled}) {
    for (const Variant v : variants) {
      for (const auto &t : io_types) {
        for (const auto &[rows, cols] : io_shapes) {
          for (const auto &[zcg, in_wtype] : {std::pair{false, false}, std::pair{true, false},
                                              std::pair{true, true}}) {
            cases.push_back({v, t[0], t[0], t[1], rows, cols, zcg, in_wtype, Dist::Uniform, false,
                             0, cudnn});
          }
        }
      }
    }
  }
  return cases;
}

// Weight-gradient reductions must be bitwise deterministic across launches.
struct DeterminismCase {
  Variant variant;
  DType type;
  size_t rows;
  size_t cols;
};

std::vector<uint8_t> raw_bytes(Tensor &t) {
  t.to_cpu();
  const size_t n = bytes(t.rowwise_shape(), t.dtype());
  std::vector<uint8_t> data;
  TRANSFORMER_ENGINE_TYPE_SWITCH_FP16_FP32_ONLY(
      t.dtype(), T, const uint8_t *p = reinterpret_cast<const uint8_t *>(t.rowwise_cpu_dptr<T>());
      data.assign(p, p + n););
  return data;
}

void performDeterminismTest(const DeterminismCase &c) {
  const size_t N = c.rows, H = c.cols;
  const NormType norm_type = c.variant == Variant::LayerNorm ? NormType::LayerNorm
                                                             : NormType::RMSNorm;
  const bool with_add = c.variant == Variant::RMSNormAdd;
  auto [input, gamma, beta] = NormInputs(norm_type, N, H, c.type);
  auto [mu, rsigma] = NormStats(norm_type, N);
  Tensor z("z", std::vector<size_t>{N, H}, c.type);
  Tensor dz("dz", std::vector<size_t>{N, H}, c.type);
  Tensor bwd_add("bwd_add", std::vector<size_t>{N, H}, c.type);
  Tensor dx("dx", std::vector<size_t>{N, H}, c.type);
  Tensor dgamma("dgamma", std::vector<size_t>{H}, c.type);
  Tensor dbeta("dbeta", std::vector<size_t>{H}, c.type);
  fillUniform(&dz);
  fillUniform(&bwd_add);
  run_norm_fwd(norm_type, input, gamma, beta, 1e-5f, z, mu, rsigma, sm_count(), false);
  std::vector<uint8_t> first_dx, first_dgamma, first_dbeta;
  for (int run = 0; run < 4; ++run) {
    run_norm_bwd(norm_type, with_add, dz, input, bwd_add, mu, rsigma, gamma, dx, dgamma, dbeta,
                 sm_count(), false);
    cudaDeviceSynchronize();
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    if (run == 0) {
      first_dx = raw_bytes(dx);
      first_dgamma = raw_bytes(dgamma);
      if (norm_type == NormType::LayerNorm) {
        first_dbeta = raw_bytes(dbeta);
      }
    } else {
      EXPECT_EQ(raw_bytes(dx), first_dx) << "dx, run " << run;
      EXPECT_EQ(raw_bytes(dgamma), first_dgamma) << "dgamma, run " << run;
      if (norm_type == NormType::LayerNorm) {
        EXPECT_EQ(raw_bytes(dbeta), first_dbeta) << "dbeta, run " << run;
      }
    }
  }
}

std::vector<DeterminismCase> make_determinism_cases() {
  return {{Variant::RMSNorm, DType::kBFloat16, 16384, 4096},
          {Variant::LayerNorm, DType::kFloat32, 16384, 4100},
          {Variant::RMSNormAdd, DType::kBFloat16, 16384, 1027},
          {Variant::LayerNorm, DType::kFloat16, 16384, 12288}};
}

std::string determinism_case_name(const testing::TestParamInfo<DeterminismCase> &info) {
  static const char *const variants[] = {"LayerNorm", "RmsNorm", "RmsNormAdd"};
  const DeterminismCase &c = info.param;
  return std::string(variants[static_cast<int>(c.variant)]) + "_" + test::typeName(c.type) + "X" +
         std::to_string(c.rows) + "X" + std::to_string(c.cols);
}

// Slicing BF16 beta at an odd element breaks 16-byte alignment. Dispatch must honor
// the slice even when cuDNN is requested.
void performUnalignedBetaTest(const CudnnUse cudnn) {
  const CudnnNormSelection cudnn_selection(cudnn);
  const size_t N = 64, H = 1024;
  const float epsilon = 1e-5f;
  NormInputs inputs(NormType::LayerNorm, N, H, DType::kBFloat16);
  NormStats stats_out(NormType::LayerNorm, N);
  Tensor z("z", std::vector<size_t>{N, H}, DType::kBFloat16);
  auto storage = cuda_alloc<bf16>((H + 1) * sizeof(bf16));
  bf16 *unaligned = storage.get() + 1;
  ASSERT_EQ(
      cudaMemcpy(unaligned, inputs.beta.rowwise_dptr(), H * sizeof(bf16), cudaMemcpyDeviceToDevice),
      cudaSuccess);
  TensorWrapper beta_view(unaligned, std::vector<size_t>{H}, DType::kBFloat16);

  run_with_norm_workspace([&](NVTETensor workspace) {
    nvte_layernorm_fwd(inputs.input.data(), inputs.gamma.data(), beta_view.data(), epsilon,
                       z.data(), stats_out.mu.data(), stats_out.rsigma.data(), workspace,
                       sm_count(), false, 0);
  });
  cudaDeviceSynchronize();
  const auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  const RefStats stats = check_stats<bf16>(NormType::LayerNorm, inputs.input, stats_out.mu,
                                           stats_out.rsigma, true, epsilon);
  std::vector<bf16> ref(N * H);
  compute_ref_output(NormType::LayerNorm, inputs.input.rowwise_cpu_dptr<bf16>(),
                     inputs.gamma.rowwise_cpu_dptr<bf16>(), inputs.beta.rowwise_cpu_dptr<bf16>(),
                     ref.data(), stats.mu, stats.rsigma, N, H, nullptr, 1.f, false, false);
  const auto [atol, rtol] = getTolerances(DType::kBFloat16);
  compareResults("output", z, ref.data(), true, atol, rtol);
}

}  // namespace

class NormFwdUnalignedBetaTestSuite : public ::testing::TestWithParam<CudnnUse> {};

TEST_P(NormFwdUnalignedBetaTestSuite, TestNormFwdUnalignedBeta) {
  performUnalignedBetaTest(GetParam());
}

INSTANTIATE_TEST_SUITE_P(OperatorTest, NormFwdUnalignedBetaTestSuite,
                         ::testing::Values(CudnnUse::kDisabled, CudnnUse::kDefault,
                                           CudnnUse::kForced),
                         [](const testing::TestParamInfo<CudnnUse> &info) {
                           return std::string(info.param == CudnnUse::kDisabled ? "no_cudnn"
                                              : info.param == CudnnUse::kForced ? "cudnn"
                                                                                : "default");
                         });

class NormSweepTestSuite : public ::testing::TestWithParam<SweepCase> {};

class Bf16LayerNormDispatchTest
    : public ::testing::TestWithParam<std::tuple<size_t, size_t, int>> {};

TEST_P(Bf16LayerNormDispatchTest, NearlyConstantRows) {
  const auto [rows, cols, margin] = GetParam();
  if (getDeviceComputeCapability() < 80) GTEST_SKIP() << "BF16 requires SM80 or newer";
  if (transformer_engine::getenv<int>("NVTE_NORM_FWD_USE_CUDNN", -1) != -1 ||
      margin >= sm_count()) {
    GTEST_SKIP() << "Requires automatic dispatch and at least one available SM";
  }
  constexpr float epsilon = 1e-5f;
  constexpr auto norm = NormType::LayerNorm;
  constexpr auto dtype = DType::kBFloat16;
  NormInputs inputs(norm, rows, cols, dtype);
  NormStats stats(norm, rows);
  Tensor output("output", std::vector<size_t>{rows, cols}, dtype);
  auto *x = inputs.input.rowwise_cpu_dptr<bf16>();
  // BF16 represents both values exactly. The variance is small relative to the squared mean.
  std::fill_n(x, rows * cols, bf16(1024.f));
  for (size_t row = 0; row < rows; ++row) x[(row + 1) * cols - 1] = bf16(1032.f);
  inputs.input.from_cpu();
  auto ref = reference_stats<bf16>(norm, inputs.input, epsilon);
  std::vector<bf16> expected(rows * cols);
  compute_ref_output(norm, x, inputs.gamma.rowwise_cpu_dptr<bf16>(),
                     inputs.beta.rowwise_cpu_dptr<bf16>(), expected.data(), ref.mu, ref.rsigma,
                     rows, cols, nullptr, 1.f, false, false);
  for (bool disable_cutedsl : {false, true}) {
    SCOPED_TRACE(disable_cutedsl);
    const DisableCuTeDSL guard(disable_cutedsl);
    // All-ones bit patterns are NaNs for both BF16 and FP32.
    ASSERT_EQ(cudaMemset(output.rowwise_dptr(), 0xff, rows * cols * sizeof(bf16)), cudaSuccess);
    ASSERT_EQ(cudaMemset(stats.mu.rowwise_dptr(), 0xff, rows * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemset(stats.rsigma.rowwise_dptr(), 0xff, rows * sizeof(float)), cudaSuccess);
    run_norm_fwd(norm, inputs.input, inputs.gamma, inputs.beta, epsilon, output, stats.mu,
                 stats.rsigma, sm_count() - margin, false);
    compare_stats(norm, stats.mu, stats.rsigma, ref);
    const auto [atol, rtol] = getTolerances(dtype);
    compareResults("output", output, expected.data(), true, atol, rtol);
    const auto finite = [](auto v) { return std::isfinite(static_cast<float>(v)); };
    EXPECT_TRUE(std::all_of(ref.mu, ref.mu + rows, finite));
    EXPECT_TRUE(std::all_of(ref.rsigma, ref.rsigma + rows, finite));
    const auto *out = output.rowwise_cpu_dptr<bf16>();
    EXPECT_TRUE(std::all_of(out, out + rows * cols, finite));
  }
}

INSTANTIATE_TEST_SUITE_P(OperatorTest, Bf16LayerNormDispatchTest,
                         ::testing::Values(std::make_tuple(64, 4096, 0),
                                           std::make_tuple(64, 4096, 1),
                                           std::make_tuple(64, 4096, 64),
                                           std::make_tuple(16385, 1024, 0)));

TEST(NormDeviceTest, CudnnPlansFollowCurrentDevice) {
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) {
    GTEST_SKIP() << "Requires two CUDA devices";
  }
  int original_device = 0;
  ASSERT_EQ(cudaGetDevice(&original_device), cudaSuccess);
  struct RestoreDevice {
    int device;
    ~RestoreDevice() { cudaSetDevice(device); }
  } restore{original_device};

  for (int device : {1, 0, 1}) {
    ASSERT_EQ(cudaSetDevice(device), cudaSuccess);
    SCOPED_TRACE(device);
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    struct DestroyStream {
      cudaStream_t stream;
      ~DestroyStream() { cudaStreamDestroy(stream); }
    } destroy{stream};
    for (auto variant : {Variant::LayerNorm, Variant::RMSNorm}) {
      performTest<float, float, float>(
          {variant, DType::kFloat32, DType::kFloat32, DType::kFloat32, 32, 1024, false, false,
           Dist::Uniform, false, 0, CudnnUse::kForced},
          true, stream);
    }
  }
}

TEST(NormPlanCacheTest, RetryTransientCudnnFailures) {
  normalization::PlanCacheEntry<int> entry;
  std::exception_ptr failure;
  int attempts = 0;
  const auto build = [&]() {
    if (++attempts == 1) throw std::runtime_error("transient failure");
    return std::make_unique<int>(42);
  };
  EXPECT_THROW(entry.get_or_build(build, failure), std::runtime_error);
  EXPECT_EQ(*entry.get_or_build(build, failure), 42);
  EXPECT_EQ(*entry.get_or_build(build, failure), 42);
  EXPECT_EQ(attempts, 2);
}

TEST(NormPlanCacheTest, RememberUnsupportedCudnnPlans) {
  normalization::PlanCacheEntry<int> entry;
  std::exception_ptr failure;
  int attempts = 0;
  const auto build = [&]() -> std::unique_ptr<int> {
    ++attempts;
    throw normalization::UnsupportedCudnnPlan("unsupported graph");
  };
  EXPECT_THROW(entry.get_or_build(build, failure), normalization::UnsupportedCudnnPlan);
  EXPECT_EQ(entry.get_or_build(build, failure), nullptr);
  ASSERT_TRUE(failure);
  EXPECT_THROW(std::rethrow_exception(failure), normalization::UnsupportedCudnnPlan);
  EXPECT_EQ(attempts, 1);
}

TEST(NormPlanCacheTest, CuTeDSLBackwardWithKnownAlignment) {
  if (!cutedsl_runs_bwd()) GTEST_SKIP() << "Requires CuTeDSL backward";
  // Also run with NVTE_DISABLE_NVRTC=1 and no static CUDA kernels.
  constexpr auto dtype = DType::kBFloat16;
  performTest<bf16, bf16, bf16>({Variant::LayerNorm, dtype, dtype, dtype, 32, 128,
                                 false, false, Dist::Uniform, false, 0, CudnnUse::kDisabled});
}

TEST(NormOutputTest, RejectMissingRowStorageAndStatistics) {
  const std::vector<size_t> shape{32, 128};
  constexpr auto dtype = DType::kFloat32;
  NormInputs inputs(NormType::RMSNorm, 32, 128, dtype);
  TensorWrapper z, rsigma(nullptr, std::vector<size_t>{32}, dtype);
  TensorWrapper query;
  Tensor workspace("workspace", std::vector<size_t>{1}, DType::kByte);
  const auto run = [&](NVTETensor work) {
    nvte_rmsnorm_fwd(inputs.input.data(), inputs.gamma.data(), 1e-5f, z.data(), rsigma.data(),
                      work, sm_count(), false, nullptr);
  };
  z.set_columnwise_data(nullptr, dtype, std::vector<size_t>{128, 32});
  EXPECT_THROW(run(query.data()), std::runtime_error);
  z = TensorWrapper(nullptr, shape, dtype);
  EXPECT_NO_THROW(run(query.data()));
  EXPECT_THROW(run(workspace.data()), std::runtime_error);
  z.set_rowwise_data(inputs.input.rowwise_dptr(), dtype, shape);
  EXPECT_THROW(run(workspace.data()), std::runtime_error);
  z.set_amax(nullptr, dtype, std::vector<size_t>{2});
  TensorWrapper invalid;
  EXPECT_THROW(run(invalid.data()), std::runtime_error);
}

TEST(NormPlanCacheTest, NativeBackwardWorkspaceTracksAvailableSms) {
  const DisableCuTeDSL disable_cutedsl;
  const CudnnNormSelection cudnn_selection(CudnnUse::kDisabled);
  constexpr size_t rows = 2048, cols = 1024;
  Tensor x("x", std::vector<size_t>{rows, cols}, DType::kFloat32);
  Tensor gamma("gamma", std::vector<size_t>{cols}, DType::kFloat32);
  Tensor rsigma("rsigma", std::vector<size_t>{rows}, DType::kFloat32);
  const auto workspace_bytes = [&](int sms) {
    TensorWrapper workspace;
    nvte_rmsnorm_bwd(x.data(), x.data(), rsigma.data(), gamma.data(), x.data(), gamma.data(),
                     workspace.data(), sms, false, nullptr);
    return workspace.size(0);
  };

  // The native backward allocates a partial weight gradient for each resident row group.
  const auto one_sm = workspace_bytes(1);
  EXPECT_GT(workspace_bytes(2), one_sm);
  EXPECT_EQ(workspace_bytes(1), one_sm);
}

TEST(NormDTypeTest, WideBf16LayerNormBackwardMetadataQueryWithUnalignedDx) {
  const int arch = getDeviceComputeCapability();
  if (!cutedsl_backend_enabled() || (arch != 100 && arch != 103 && arch != 107)) {
    GTEST_SKIP()
        << "This case exercises the wide BF16 CuTeDSL LayerNorm route on SM100, SM103 or SM107";
  }
  const CudnnNormSelection cudnn_selection(CudnnUse::kDisabled);
  const size_t rows = arch == 107 ? 128 : 8;
  const size_t cols = arch == 107 ? 49152 : 131080;
  const std::vector<size_t> shape{rows, cols};
  const std::vector<size_t> weight_shape{cols};
  constexpr auto dtype = DType::kBFloat16;
  NormInputs inputs(NormType::LayerNorm, rows, cols, dtype);
  NormStats stats(NormType::LayerNorm, rows);
  Tensor dz("dz", shape, dtype), dx("dx", shape, dtype);
  Tensor dgamma("dgamma", weight_shape, dtype), dbeta("dbeta", weight_shape, dtype);
  fillUniform(&dz);
  auto *mu = stats.mu.rowwise_cpu_dptr<float>();
  auto *rsigma = stats.rsigma.rowwise_cpu_dptr<float>();
  const auto *x = inputs.input.rowwise_cpu_dptr<bf16>();
  compute_ref_stats(NormType::LayerNorm, x, mu, rsigma, rows, cols, 1e-5);
  stats.mu.from_cpu();
  stats.rsigma.from_cpu();

  const auto backward = [&](NVTETensor dx_tensor, NVTETensor workspace) {
    nvte_layernorm_bwd(dz.data(), inputs.input.data(), stats.mu.data(), stats.rsigma.data(),
                       inputs.gamma.data(), dx_tensor, dgamma.data(), dbeta.data(), workspace,
                       sm_count(), false, 0);
  };
  TensorWrapper metadata_dx(nullptr, shape, dtype);
  auto storage = cuda_alloc<bf16>((rows * cols + 1) * sizeof(bf16));
  auto *unaligned = storage.get() + 1;
  TensorWrapper unaligned_dx(unaligned, shape, dtype);
  Tensor workspace;
  backward(metadata_dx.data(), workspace.data());
  workspace = Tensor("workspace", workspace.rowwise_shape(), workspace.dtype());
  backward(unaligned_dx.data(), workspace.data());
  ASSERT_EQ(cudaMemcpy(dx.rowwise_dptr(), unaligned, rows * cols * sizeof(bf16),
                       cudaMemcpyDeviceToDevice),
            cudaSuccess);

  std::vector<bf16> ref_dx(rows * cols), ref_dgamma(cols), ref_dbeta(cols);
  const auto dz_ref = as_float(dz);
  compute_ref_backward(NormType::LayerNorm, dz_ref.data(), nullptr, x, mu, rsigma,
                       inputs.gamma.rowwise_cpu_dptr<bf16>(), ref_dx.data(), ref_dgamma.data(),
                       ref_dbeta.data(), rows, cols, false, false);
  const auto [atol, rtol] = getTolerances(dtype);
  compareResults("dx", dx, ref_dx.data(), true, atol, rtol);
  compareResults("dgamma", dgamma, ref_dgamma.data(), true, atol, rtol);
  compareResults("dbeta", dbeta, ref_dbeta.data(), true, atol, rtol);
}

TEST(NormDTypeTest, LegacyMixedRmsNormBackwardAddWithoutCuTeDSL) {
  const DisableCuTeDSL disable_cutedsl;
  performTest<fp32, bf16, bf16>(
      {Variant::RMSNormAdd, DType::kFloat32, DType::kBFloat16, DType::kBFloat16,
       37, 1024, false, false, Dist::Uniform, false, 0, CudnnUse::kDisabled},
      false);
}

TEST(NormDTypeTest, UnsupportedMixedDTypesFailAtWorkspaceQuery) {
  const DisableCuTeDSL disable_cutedsl;
  const CudnnNormSelection cudnn_selection(CudnnUse::kDisabled);
  const std::vector<size_t> shape{2, 128};
  TensorWrapper x(nullptr, shape, DType::kFloat32);
  TensorWrapper gamma(nullptr, std::vector<size_t>{128}, DType::kBFloat16);
  TensorWrapper z(nullptr, shape, DType::kBFloat16);
  TensorWrapper rsigma(nullptr, std::vector<size_t>{2}, DType::kFloat32);
  TensorWrapper workspace;
  auto check_error = [](auto &&query) {
    try {
      query();
      FAIL() << "workspace query accepted a dtype combination requiring CuTeDSL";
    } catch (const std::exception &e) {
      const std::string reason = e.what();
      EXPECT_NE(reason.find("Float32"), std::string::npos);
      EXPECT_NE(reason.find("BFloat16"), std::string::npos);
      EXPECT_NE(reason.find("CuTeDSL"), std::string::npos);
    }
  };
  check_error([&]() {
    nvte_rmsnorm_fwd(x.data(), gamma.data(), 1e-5f, z.data(), rsigma.data(), workspace.data(),
                     sm_count(), false, nullptr);
  });
  check_error([&]() {
    nvte_rmsnorm_bwd(x.data(), x.data(), rsigma.data(), gamma.data(), x.data(), gamma.data(),
                     workspace.data(), sm_count(), false, nullptr);
  });
}

TEST_P(NormSweepTestSuite, TestNormSweep) {
  const SweepCase &c = GetParam();
  const bool done = dispatch<bf16, bf16, bf16>(c) || dispatch<bf16, fp32, bf16>(c) ||
                    dispatch<fp16, fp16, fp16>(c) || dispatch<fp16, fp32, fp32>(c) ||
                    dispatch<bf16, bf16, fp32>(c) || dispatch<bf16, bf16, fp16>(c) ||
                    dispatch<fp32, fp32, fp32>(c) || dispatch<fp32, bf16, fp32>(c) ||
                    dispatch<fp32, bf16, bf16>(c) || dispatch<fp32, fp16, fp32>(c) ||
                    dispatch<fp32, bf16, fp16>(c) || dispatch<fp32, fp16, bf16>(c) ||
                    dispatch<fp32, fp16, fp16>(c) || dispatch<bf16, fp16, bf16>(c) ||
                    dispatch<fp16, bf16, fp16>(c) || dispatch<fp16, fp32, fp16>(c) ||
                    dispatch<fp32, fp32, bf16>(c) ||
                    dispatch<fp32, fp32, fp16>(c) || dispatch<fp32, fp32, fp8e4m3>(c) ||
                    dispatch<bf16, bf16, fp8e4m3>(c) || dispatch<fp16, fp16, fp8e4m3>(c);
  ASSERT_TRUE(done) << "types not instantiated";
}

namespace {

std::string case_name(const testing::TestParamInfo<SweepCase> &info) {
  const SweepCase &c = info.param;
  static const char *const variants[] = {"LayerNorm", "RmsNorm", "RmsNormAdd"};
  static const char *const dists[] = {"", "Xshifted", "Xlarge_mean", "Xoutliers"};
  return std::string(variants[static_cast<int>(c.variant)]) + "_" + test::typeName(c.itype) +
         "X" + test::typeName(c.wtype) + "X" + test::typeName(c.otype) + "X" +
         std::to_string(c.rows) + "X" + std::to_string(c.cols) +
         (c.zero_centered_gamma ? (c.gamma_in_weight_dtype ? "Xzcg_wdtype" : "Xzcg") : "") +
         dists[static_cast<int>(c.dist)] +
         (c.empty_stats ? "Xempty_stats" : "") +
         (c.sm_margin ? "Xsm_margin" + std::to_string(c.sm_margin) : "") +
         (c.dztype == DType::kNumTypes ? "" : "Xdz" + test::typeName(c.dztype)) +
         (c.addtype == DType::kNumTypes ? "" : "Xadd" + test::typeName(c.addtype)) +
         (c.cudnn == CudnnUse::kForced ? "Xcudnn" : "") +
         (c.cudnn == CudnnUse::kDisabled ? "Xno_cudnn" : "");
}

}  // namespace

INSTANTIATE_TEST_SUITE_P(OperatorTest, NormSweepTestSuite, ::testing::ValuesIn(make_cases()),
                         case_name);

class NormBwdDeterminismTestSuite : public ::testing::TestWithParam<DeterminismCase> {};

TEST_P(NormBwdDeterminismTestSuite, TestNormBwdDeterminism) {
  performDeterminismTest(GetParam());
}

INSTANTIATE_TEST_SUITE_P(OperatorTest, NormBwdDeterminismTestSuite,
                         ::testing::ValuesIn(make_determinism_cases()), determinism_case_name);
