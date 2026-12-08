/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#pragma once

#include <cuda_runtime.h>
#include <transformer_engine/normalization.h>
#include <transformer_engine/transformer_engine.h>

#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "../test_common.h"
#include "util/system.h"

extern "C" void nvte_set_cutedsl_backend(int enabled);

namespace test {
namespace {

enum NormType {
  LayerNorm,
  RMSNorm
};

std::map<NormType, std::string> normToString = {
  {NormType::LayerNorm, "LayerNorm"},
  {NormType::RMSNorm, "RmsNorm"}
};

struct NormInputs {
  NormInputs(NormType norm, size_t rows, size_t cols, DType input_type,
             DType weight_type = DType::kNumTypes)
      : input("input", std::vector<size_t>{rows, cols}, input_type),
        gamma("gamma", std::vector<size_t>{cols},
              weight_type == DType::kNumTypes ? input_type : weight_type) {
    fillUniform(&input);
    fillUniform(&gamma);
    if (norm == NormType::LayerNorm) {
      beta = Tensor("beta", std::vector<size_t>{cols}, gamma.dtype());
      fillUniform(&beta);
    }
  }

  Tensor input, gamma, beta;
};

struct NormStats {
  NormStats(NormType norm, size_t rows, bool write = true) {
    if (write) {
      const std::vector<size_t> shape{rows};
      if (norm == NormType::LayerNorm) {
        mu = Tensor("mu", shape, DType::kFloat32);
      }
      rsigma = Tensor("rsigma", shape, DType::kFloat32);
    }
  }

  Tensor mu, rsigma;
};

// Accumulate in double so sequential CPU reduction error does not dominate long rows.
template <typename InputType>
void compute_ref_stats(NormType norm_type,
                       const InputType *data, float *mu, float *rsigma,
                       const size_t N, const size_t H, const double epsilon){
  for (size_t i = 0; i < N; ++i) {
    double m = 0;
    if (norm_type == LayerNorm){
      double sum = 0;
      for (size_t j = 0; j < H; ++j) {
        sum += static_cast<double>(static_cast<float>(data[i * H + j]));
      }
      m = sum / H;
      mu[i] = static_cast<float>(m);
    }

    double sum_sq = 0;
    for (size_t j = 0; j < H; ++j) {
      const double current = static_cast<double>(static_cast<float>(data[i * H + j]));
      sum_sq += (current - m) * (current - m);
    }
    rsigma[i] = static_cast<float>(1.0 / std::sqrt(sum_sq / H + epsilon));
  }
}

// Apply the zero-centered offset at the precision requested by the test.
template <typename WeightType>
inline float compute_gamma(WeightType gamma, const bool zero_centered_gamma,
                           const bool gamma_in_weight_dtype) {
  if constexpr (!std::is_same_v<WeightType, fp8e5m2> && !std::is_same_v<WeightType, fp8e4m3> &&
                !std::is_same_v<WeightType, fp4e2m1>) {
    if (zero_centered_gamma && gamma_in_weight_dtype) {
      return static_cast<float>(static_cast<WeightType>(gamma + static_cast<WeightType>(1.f)));
    }
  }
  const float g = static_cast<float>(gamma);
  return zero_centered_gamma ? g + 1.f : g;
}

template <typename InputType, typename WeightType, typename OutputType>
void compute_ref_output(NormType norm_type,
                        const InputType *data, const WeightType *gamma, const WeightType *beta,
                        OutputType* output,
                        const float *mu, const float *rsigma,
                        const size_t N, const size_t H,
                        float *amax, float scale, const bool zero_centered_gamma,
                        const bool gamma_in_weight_dtype) {
  using compute_t = float;
  compute_t current_max = -std::numeric_limits<compute_t>::infinity();
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < H; ++j) {
      compute_t current = static_cast<compute_t>(data[i * H + j]);
      compute_t g = compute_gamma(gamma[j], zero_centered_gamma, gamma_in_weight_dtype);

      compute_t tmp;
      if (norm_type == LayerNorm) {
        tmp = (current - mu[i]) * rsigma[i] * g + static_cast<compute_t>(beta[j]);
      } else { // RMSNorm
        tmp = current * rsigma[i] * g;
      }

      // Write output (scaled only for fp8 paths)
      output[i * H + j] = static_cast<OutputType>(tmp * scale);

      // amax semantics:
      // - fp8_out (scale != 1): amax on pre-scale compute value 'tmp'
      // - non-fp8_out (scale == 1): amax on value converted to OutputType (e.g., bf16)
      if (scale != 1.f) {
        current_max = fmaxf(current_max, fabsf(tmp));
      } else {
        OutputType out_t_val = static_cast<OutputType>(tmp);
        current_max = fmaxf(current_max, fabsf(static_cast<compute_t>(out_t_val)));
      }
    }
  }

  if (amax) {
    *amax = current_max;
  }
}

// Exact cast comparisons need a known normalization backend and matching affine precision.

// The use of cuDNN that a test sets for its duration (nvte_enable_cudnn_norm_fwd and _bwd), or the
// default selection of the library.
enum class CudnnUse { kDefault, kDisabled, kForced };

class CudnnNormSelection {
 public:
  explicit CudnnNormSelection(const CudnnUse use) {
    if (use != CudnnUse::kDefault) {
      nvte_enable_cudnn_norm_fwd(use == CudnnUse::kForced);
      nvte_enable_cudnn_norm_bwd(use == CudnnUse::kForced);
    }
  }
  ~CudnnNormSelection() { nvte_reset_cudnn_norm_selection(); }
  CudnnNormSelection(const CudnnNormSelection &) = delete;
  CudnnNormSelection &operator=(const CudnnNormSelection &) = delete;
};

class GammaInWeightDtype {
 public:
  explicit GammaInWeightDtype(bool enabled) {
    nvte_enable_zero_centered_gamma_in_weight_dtype(enabled);
  }
  ~GammaInWeightDtype() { nvte_enable_zero_centered_gamma_in_weight_dtype(false); }
  GammaInWeightDtype(const GammaInWeightDtype &) = delete;
  GammaInWeightDtype &operator=(const GammaInWeightDtype &) = delete;
};

inline bool cutedsl_backend_enabled() {
  return transformer_engine::getenv<bool>("NVTE_ENABLE_CUTEDSL_BACKEND", true);
}

inline bool cutedsl_runs_on_device() {
  const int cc = getDeviceComputeCapability();
  return cc == hopperComputeCapability || cc >= blackwellComputeCapability;
}

inline bool cutedsl_runs_fwd(const size_t cols) {
  return cutedsl_backend_enabled() && cutedsl_runs_on_device() && cols % 8 == 0;
}

inline bool strict_cutedsl_diagnostics() {
  return cutedsl_backend_enabled() && transformer_engine::getenv<std::string>(
                                          "NVTE_REPORT_IF_CUTEDSL_BACKEND_NOT_CHOSEN") == "ERROR";
}

class DisableCuTeDSL {
 public:
  explicit DisableCuTeDSL(bool disable = true) : disabled_(disable) {
    if (disabled_) {
      nvte_set_cutedsl_backend(0);
    }
  }
  ~DisableCuTeDSL() {
    if (disabled_) {
      nvte_set_cutedsl_backend(cutedsl_backend_enabled());
    }
  }

 private:
  const bool disabled_;
};


template <typename Call>
size_t run_with_norm_workspace(Call call, cudaStream_t stream = nullptr) {
  Tensor workspace;
  call(workspace.data());
  workspace = Tensor("workspace", workspace.rowwise_shape(), workspace.dtype());
  if (stream != nullptr) {
    // Tensor setup and workspace initialization use the default stream.
    NVTE_CHECK_CUDA(cudaStreamSynchronize(nullptr));
  }
  call(workspace.data());
  return workspace.rowwise_shape().data[0];
}

// RMSNorm ignores beta and mu. Empty mu and rsigma tensors (default-constructed) mean that the
// statistics are not written.
inline void run_norm_fwd(const NormType norm_type, Tensor &x, Tensor &gamma, Tensor &beta,
                         const float epsilon, Tensor &z, Tensor &mu, Tensor &rsigma,
                         const int sm_count, const bool zero_centered_gamma, cudaStream_t stream = nullptr) {
  run_with_norm_workspace([&](NVTETensor workspace) {
    if (norm_type == NormType::LayerNorm) {
      nvte_layernorm_fwd(x.data(), gamma.data(), beta.data(), epsilon, z.data(), mu.data(),
                         rsigma.data(), workspace, sm_count, zero_centered_gamma, stream);
    } else {
      nvte_rmsnorm_fwd(x.data(), gamma.data(), epsilon, z.data(), rsigma.data(), workspace,
                       sm_count, zero_centered_gamma, stream);
    }
  }, stream);
}

// Return the workspace size so tests can distinguish fused and staged quantization.
inline size_t run_norm_fwd_v2(const NormType norm_type, Tensor &x, Tensor &gamma, Tensor &beta,
                              const float epsilon, Tensor &z, Tensor &mu, Tensor &rsigma,
                              const int sm_count, const bool zero_centered_gamma,
                              const NVTEQuantizationConfig quant_config) {
  return run_with_norm_workspace([&](NVTETensor workspace) {
    if (norm_type == NormType::LayerNorm) {
      nvte_layernorm_fwd_v2(x.data(), gamma.data(), beta.data(), epsilon, z.data(), mu.data(),
                            rsigma.data(), workspace, sm_count, zero_centered_gamma, quant_config,
                            0);
    } else {
      nvte_rmsnorm_fwd_v2(x.data(), gamma.data(), epsilon, z.data(), rsigma.data(), workspace,
                          sm_count, zero_centered_gamma, quant_config, 0);
    }
  });
}

// The statistics the references are computed from: those of the kernel if it wrote them, after
// comparing them to CPU ones (compute_ref_stats), else the CPU ones.
struct RefStats {
  std::vector<float> cpu_mu, cpu_rsigma;
  const float *mu = nullptr, *rsigma = nullptr;
};

template <typename InputType>
RefStats reference_stats(NormType norm_type, Tensor &input, float epsilon) {
  const size_t N = input.rowwise_shape().data[0], H = input.rowwise_shape().data[1];
  RefStats s;
  if (norm_type == NormType::LayerNorm) {
    s.cpu_mu.resize(N);
  }
  s.cpu_rsigma.resize(N);
  compute_ref_stats(norm_type, input.rowwise_cpu_dptr<InputType>(), s.cpu_mu.data(),
                    s.cpu_rsigma.data(), N, H, epsilon);
  s.mu = s.cpu_mu.data();
  s.rsigma = s.cpu_rsigma.data();
  return s;
}

inline void compare_stats(NormType norm_type, Tensor &mu, Tensor &rsigma, RefStats &s) {
  const double atol = getTolerances(DType::kFloat32).first, rtol = 5e-5;
  if (norm_type == NormType::LayerNorm) {
    compareResults("mu", mu, s.cpu_mu.data(), true, atol, rtol);
    s.mu = mu.rowwise_cpu_dptr<float>();
  }
  compareResults("rsigma", rsigma, s.cpu_rsigma.data(), true, atol, rtol);
  s.rsigma = rsigma.rowwise_cpu_dptr<float>();
}

template <typename InputType>
RefStats check_stats(NormType norm_type, Tensor &input, Tensor &mu, Tensor &rsigma, bool written,
                     float epsilon) {
  auto s = reference_stats<InputType>(norm_type, input, epsilon);
  if (written) {
    compare_stats(norm_type, mu, rsigma, s);
  }
  return s;
}

inline int sm_count() {
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  return prop.multiProcessorCount;
}

} // namespace
} // namespace test
