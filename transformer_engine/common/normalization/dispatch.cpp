/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/recipe.h>
#include <transformer_engine/transpose.h>

#include <algorithm>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "backend_selection.h"
#include "common.h"
#include "exception.h"
#include "norm_bwd_cutedsl.h"
#include "norm_fwd_cutedsl.h"
#include "norm_fwd_quantize.h"

namespace transformer_engine {
namespace normalization {

namespace {

// The cuDNN or Transformer Engine plan of a forward (null if cuDNN builds no graph for it).
NormalizationPlanBase *norm_fwd_plan(NVTE_Norm_Backend backend, NVTE_Norm_Type norm,
                                     const Tensor &x, const Tensor &gamma, const Tensor *beta,
                                     const Tensor &z, const Tensor *mu, const Tensor &rsigma,
                                     int multiprocessorCount, bool zero_centered_gamma) {
  const auto [rows, cols] = x.flat_2d_dims();
  const bool is_aligned = is_ptr_aligned(
      z.data.dptr, x.data.dptr, gamma.data.dptr, rsigma.data.dptr,
      beta != nullptr ? beta->data.dptr : nullptr, mu != nullptr ? mu->data.dptr : nullptr);
  bool gamma_in_weight_dtype = false;
  if (backend == NVTE_Norm_Backend::Cudnn) {
    // cuDNN's graphs fail at execution with operands that are not 16-byte aligned (e.g. a bias
    // sliced at an odd element); TE's kernels have variants for them.
    if (!is_aligned || !is_ptr_aligned(z.columnwise_data.dptr)) {
      return nullptr;
    }
    gamma_in_weight_dtype = use_zero_centered_gamma_in_weight_dtype();
  }
  // Infer requested outputs from descriptors because workspace queries may pass null data.
  return NormalizationPlanRegistry::getInstance().getNormalizationPlan(
      backend, norm, NVTE_Norm_Stage::Forward, gamma.data.dtype, x.data.dtype, z.data.dtype, rows,
      cols, multiprocessorCount, zero_centered_gamma, is_aligned, z.scaling_mode, rsigma.has_data(),
      z.has_columnwise_data(), gamma_in_weight_dtype);
}

// Runs one route of a forward, or answers the workspace query for it (empty workspace). Returns
// false if the route does not run for these arguments.
bool norm_fwd_route(NormRoute route, NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma,
                    const Tensor *beta, float epsilon, Tensor *z, Tensor *mu, Tensor *rsigma,
                    Tensor *workspace, int multiprocessorCount, bool zero_centered_gamma,
                    NVTEQuantizationConfig config, cudaStream_t stream,
                    std::string *cutedsl_reason) {
  const bool query = workspace->data.numel() == 0;
  // A zero workspace size denotes a workspace query, so a route that needs none returns 1 byte.
  const auto no_workspace = [&]() {
    workspace->data.shape = {1};
    workspace->data.dtype = DType::kByte;
  };
  switch (route) {
    case NormRoute::kCuTeDSL: {
      // The workspace query compiles the kernel the call runs; the call must run under the same
      // configuration (see nvte_rmsnorm_fwd).
      if (query) {
        if (!cutedsl_backend::norm_fwd_cutedsl_workspace_query(
                norm, x, gamma, beta, *z, mu, rsigma, multiprocessorCount, zero_centered_gamma,
                cutedsl_reason)) {
          return false;
        }
        no_workspace();
        return true;
      }
      return cutedsl_backend::norm_fwd_cutedsl(norm, x, gamma, beta, epsilon, z, mu, rsigma,
                                               multiprocessorCount, zero_centered_gamma, stream,
                                               cutedsl_reason);
    }
    case NormRoute::kTeMXFP8:
      if (query) {
        no_workspace();
      } else {
        rmsnorm_fwd_mxfp8(x, gamma, epsilon, z, rsigma, multiprocessorCount, zero_centered_gamma,
                          stream);
      }
      return true;
    case NormRoute::kTemporary:
      norm_fwd_then_quantize(
          norm, x, z, workspace, config,
          [&](Tensor *out, Tensor *out_workspace) {
            try {
              norm_fwd_dispatch(norm, x, gamma, beta, epsilon, out, mu, rsigma, out_workspace,
                                multiprocessorCount, zero_centered_gamma, nullptr, stream);
            } catch (const std::exception &e) {
              NVTE_ERROR(
                  "Normalization into a ", to_string(out->data.dtype), " temporary for output ",
                  to_string(z->dtype()), " (",
                  is_fp8_current_scaling(*z) ? "current-scaling FP8" : to_string(z->scaling_mode),
                  ") failed: ", e.what());
            }
          },
          stream);
      return true;
    case NormRoute::kCudnn:
    case NormRoute::kTe: {
      const NVTE_Norm_Backend backend =
          route == NormRoute::kCudnn ? NVTE_Norm_Backend::Cudnn : NVTE_Norm_Backend::Te;
      NormalizationPlanBase *plan = norm_fwd_plan(backend, norm, x, gamma, beta, *z, mu, *rsigma,
                                                  multiprocessorCount, zero_centered_gamma);
      if (plan == nullptr) {
        return false;
      }
      // Both the cuDNN FP8 graph and the standalone high-precision amax reduction overwrite
      // their destination. Stage the local maximum before accumulating it into the caller's amax.
      constexpr size_t kAmaxSlotBytes = 16;
      const bool high_precision_amax = is_high_precision_dtype(z->data.dtype) && z->amax.dptr;
      const bool amax_slot =
          backend == NVTE_Norm_Backend::Cudnn &&
          (high_precision_amax ||
           (is_fp8_dtype(z->data.dtype) && z->scaling_mode == NVTE_DELAYED_TENSOR_SCALING));
      const size_t plan_bytes = product(plan->getWorkspaceShape());
      const size_t slot_offset = DIVUP_TO_MULTIPLE(plan_bytes, kAmaxSlotBytes);
      const size_t bytes = amax_slot ? slot_offset + kAmaxSlotBytes : plan_bytes;
      if (query) {
        workspace->data.shape = {bytes};
        workspace->data.dtype = DType::kByte;
        return true;
      }
      check_norm_workspace(*workspace, bytes, norm_op_name(norm, NVTE_Norm_Stage::Forward));
      NVTE_CHECK(!is_block_scaling(z->scaling_mode) || !z->has_columnwise_data() ||
                     z->columnwise_scale_inv.dptr != nullptr,
                 "Columnwise scale_inv must be allocated for NormFwdTraining!");
      Tensor z_plan = *z;
      if (amax_slot) {
        const uintptr_t slot = reinterpret_cast<uintptr_t>(workspace->data.dptr) + slot_offset;
        z_plan.amax.dptr = reinterpret_cast<void *>(DIVUP_TO_MULTIPLE(slot, sizeof(float)));
      }
      plan->execute(&z_plan, x.data.dptr, gamma.data.dptr,
                    beta != nullptr ? beta->data.dptr : nullptr,
                    mu != nullptr ? mu->data.dptr : nullptr,
                    reinterpret_cast<void *>(const_cast<float *>(&epsilon)), rsigma->data.dptr,
                    workspace->data.dptr, stream);
      if (amax_slot && z->amax.dptr != nullptr) {
        if (high_precision_amax) {
          TensorWrapper local_amax;
          local_amax.set_amax(z_plan.amax.dptr, DType::kFloat32, std::vector<size_t>{1});
          nvte_compute_amax(static_cast<NVTETensor>(*z), local_amax.data(), stream);
        }
        reduce_amax(static_cast<float *>(z->amax.dptr),
                    static_cast<const float *>(z_plan.amax.dptr), stream);
      }
      if (z->has_columnwise_data() && is_tensor_scaling(z->scaling_mode)) {
        norm_fwd_transpose_fp8(z, stream);
      }
      return true;
    }
  }
  return false;
}

// Whether a route writes the statistics unconditionally (needs them even when the caller does
// not ask for them). cuDNN has an inference graph, and the temporary decides for itself.
bool route_writes_stats(NormRoute route) {
  return route == NormRoute::kCuTeDSL || route == NormRoute::kTeMXFP8 || route == NormRoute::kTe;
}

}  // namespace

void norm_fwd_dispatch(NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma,
                       const Tensor *beta, float epsilon, Tensor *z, Tensor *mu, Tensor *rsigma,
                       Tensor *workspace, int multiprocessorCount, bool zero_centered_gamma,
                       NVTEQuantizationConfig config, cudaStream_t stream) {
  const NormFwdFormat format = norm_fwd_format(*z);
  const int sm_arch = cuda::sm_arch();
  NVTE_CHECK(sm_arch >= 100 ||
                 (format != NormFwdFormat::kMXFP8Rowwise &&
                  format != NormFwdFormat::kMXFP8Columnwise && format != NormFwdFormat::kNVFP4),
             norm_op_name(norm, NVTE_Norm_Stage::Forward), ": ",
             format == NormFwdFormat::kNVFP4 ? "NVFP4" : "MXFP8",
             " output is not supported on compute capability ", sm_arch / 10, ".", sm_arch % 10,
             sm_arch == 90 ? " (Hopper)" : "", "; it requires compute capability 10.0 or newer.");
  if (x.flat_first_dim() == 0) {
    // Nothing to normalize (and no kernel launches for an empty grid).
    if (workspace->data.numel() == 0) {
      workspace->data.shape = {1};
      workspace->data.dtype = DType::kByte;
    }
    return;
  }
  const bool stats = rsigma->has_data();
  std::string cutedsl_reason;
  for (const NormRoute route : norm_fwd_routes(norm, x, gamma, *z, stats, zero_centered_gamma,
                                               multiprocessorCount, config)) {
    const auto try_route = [&](Tensor *route_mu, Tensor *route_rsigma, Tensor *route_workspace) {
      return norm_fwd_route(route, norm, x, gamma, beta, epsilon, z, route_mu, route_rsigma,
                            route_workspace, multiprocessorCount, zero_centered_gamma, config,
                            stream, &cutedsl_reason);
    };
    const bool ran = !stats && route_writes_stats(route)
                         ? norm_fwd_scratch_stats(norm, x, workspace, try_route)
                         : try_route(mu, rsigma, workspace);
    if (ran) {
      return;
    }
  }
  NVTE_ERROR(
      norm_op_name(norm, NVTE_Norm_Stage::Forward), ": no backend supports the input type ",
      to_string(x.data.dtype), ", weight type ", to_string(gamma.data.dtype), " and output ",
      to_string(z->dtype()), " (", to_string(z->scaling_mode), "); ",
      cutedsl_reason.empty() ? "the CuTeDSL backend is unavailable or disabled." : cutedsl_reason);
}

void norm_bwd_dispatch(NVTE_Norm_Type norm, NVTE_Norm_Stage stage, const Tensor &dz,
                       const Tensor &x, const Tensor *add, const Tensor *mu, const Tensor &rsigma,
                       const Tensor &gamma, Tensor *dx, Tensor *dgamma, Tensor *dbeta,
                       Tensor *workspace, int multiprocessorCount, bool zero_centered_gamma,
                       cudaStream_t stream) {
  const char *name = norm_op_name(norm, stage);
  const bool query = workspace->data.numel() == 0;
  const auto [rows, cols] = x.flat_2d_dims();
  // The workspace of the CuTeDSL kernels, if they run at the query. The query returns the larger
  // of it and the workspace of the next route, so that the call can fall back if the CuTeDSL
  // backend declines it then (see norm_bwd_cutedsl_workspace_query).
  std::optional<size_t> cutedsl_bytes;
  const auto set_workspace = [&](size_t bytes) {
    if (cutedsl_bytes.has_value()) bytes = std::max(bytes, *cutedsl_bytes);
    workspace->data.shape = {bytes};
    workspace->data.dtype = DType::kByte;
  };
  std::string cutedsl_reason;
  const bool is_aligned = is_ptr_aligned(
      x.data.dptr, gamma.data.dptr, rsigma.data.dptr, dx->data.dptr, dz.data.dptr,
      dgamma->data.dptr, mu != nullptr ? mu->data.dptr : nullptr,
      dbeta != nullptr ? dbeta->data.dptr : nullptr, add != nullptr ? add->data.dptr : nullptr);
  const auto variant = norm_bwd_variant(norm, stage, x, gamma, dz, multiprocessorCount, is_aligned,
                                        zero_centered_gamma);
  const bool alignment_unknown =
      query && (dz.data.dptr == nullptr || x.data.dptr == nullptr || gamma.data.dptr == nullptr ||
                rsigma.data.dptr == nullptr || dx->data.dptr == nullptr ||
                dgamma->data.dptr == nullptr || (mu != nullptr && mu->data.dptr == nullptr) ||
                (dbeta != nullptr && dbeta->data.dptr == nullptr));
  for (const NormRoute route : norm_bwd_routes(norm, stage, x, gamma, dz, add, zero_centered_gamma,
                                               multiprocessorCount, variant)) {
    if (route == NormRoute::kCuTeDSL) {
      if (query) {
        cutedsl_bytes = cutedsl_backend::norm_bwd_cutedsl_workspace_query(
            norm, dz, x, add, mu, rsigma, gamma, *dx, *dgamma, dbeta, multiprocessorCount,
            zero_centered_gamma, variant, alignment_unknown, &cutedsl_reason);
        if (alignment_unknown && variant != NormBwdVariant::kDefault &&
            te_norm_kernel_available(norm, stage, gamma.data.dtype, x.data.dtype, dz.data.dtype)) {
          // The execution can select the generic TE plan when an operand is misaligned.
          auto *unaligned_plan = NormalizationPlanRegistry::getInstance().getNormalizationPlan(
              NVTE_Norm_Backend::Te, norm, stage, gamma.data.dtype, x.data.dtype, dz.data.dtype,
              rows, cols, multiprocessorCount, zero_centered_gamma, false,
              NVTE_DELAYED_TENSOR_SCALING, true, false, false);
          if (unaligned_plan != nullptr) {
            cutedsl_bytes =
                std::max(cutedsl_bytes.value_or(0), product(unaligned_plan->getWorkspaceShape()));
          }
        }
      } else if (cutedsl_backend::norm_bwd_cutedsl(
                     norm, dz, x, add, mu, rsigma, gamma, dx, dgamma, dbeta, workspace,
                     multiprocessorCount, zero_centered_gamma, variant, stream, &cutedsl_reason)) {
        return;
      }
      continue;
    }
    const NVTE_Norm_Backend backend =
        route == NormRoute::kCudnn ? NVTE_Norm_Backend::Cudnn : NVTE_Norm_Backend::Te;
    bool gamma_in_weight_dtype = false;
    if (backend == NVTE_Norm_Backend::Cudnn) {
      if (!is_aligned) {
        continue;
      }
      gamma_in_weight_dtype = use_zero_centered_gamma_in_weight_dtype();
    }
    NormalizationPlanBase *plan = NormalizationPlanRegistry::getInstance().getNormalizationPlan(
        backend, norm, stage, gamma.data.dtype, x.data.dtype, dz.data.dtype, rows, cols,
        multiprocessorCount, zero_centered_gamma, is_aligned, NVTE_DELAYED_TENSOR_SCALING, true,
        false, gamma_in_weight_dtype);
    if (plan == nullptr) {
      continue;
    }
    if (query) {
      set_workspace(product(plan->getWorkspaceShape()));
      return;
    }
    check_norm_workspace(*workspace, product(plan->getWorkspaceShape()), name);
    plan->execute(x.data.dptr, gamma.data.dptr, mu != nullptr ? mu->data.dptr : nullptr,
                  rsigma.data.dptr, dx->data.dptr, dz.data.dptr,
                  add != nullptr ? add->data.dptr : nullptr,
                  dbeta != nullptr ? dbeta->data.dptr : nullptr, dgamma->data.dptr,
                  workspace->data.dptr, stream);
    return;
  }
  if (query && cutedsl_bytes.has_value()) {
    set_workspace(*cutedsl_bytes);
    return;
  }
  throw NoNormBackwardBackend(concat_strings(
      __FILE__ ":", __LINE__, " in function ", __func__, ": ", name,
      ": no backend supports the input type ", to_string(x.data.dtype), ", weight type ",
      to_string(gamma.data.dtype), ", dz type ", to_string(dz.data.dtype),
      add == nullptr ? "" : ", add type ", add == nullptr ? "" : to_string(add->data.dtype),
      zero_centered_gamma && use_zero_centered_gamma_in_weight_dtype()
          ? " with zero-centered gamma in the weight type"
          : "",
      "; ",
      cutedsl_reason.empty() ? "the CuTeDSL backend is unavailable or disabled." : cutedsl_reason));
}

void norm_fwd(NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma, const Tensor *beta,
              float epsilon, Tensor *z, Tensor *mu, Tensor *rsigma, Tensor *workspace,
              int multiprocessorCount, bool zero_centered_gamma, NVTEQuantizationConfig config,
              cudaStream_t stream) {
  NVTE_CHECK(!is_mxfp4_scaling(z->scaling_mode), "Fused ",
             norm == NVTE_Norm_Type::LayerNorm ? "LayerNorm" : "RMSNorm",
             " with MXFP4 output is not supported.");
  if (is_fp8_dtype(z->dtype()) && is_delayed_tensor_scaling(z->scaling_mode)) {
    NVTE_CHECK(z->has_data(),
               "Columnwise-only per-tensor FP8 quantization is not implemented; "
               "normalization requires rowwise output storage.");
  }
  if (is_fp8_dtype(z->data.dtype) && !is_delayed_tensor_scaling(z->scaling_mode) &&
      !is_mxfp8_scaling(z->scaling_mode) && !is_fp8_block_scaling(z->scaling_mode)) {
    NVTE_ERROR("Not implemented scaling mode: " + to_string(z->scaling_mode) + ".");
  }
  NVTE_CHECK(!x.data.shape.empty(), "x must have at least one dimension.");
  NVTE_CHECK(is_high_precision_dtype(x.data.dtype) && is_high_precision_dtype(gamma.data.dtype),
             "Normalization input and weights must be FP32, BF16 or FP16.");
  const auto [rows, cols] = x.flat_2d_dims();
  if (beta != nullptr) {
    NVTE_CHECK(gamma.data.shape == beta->data.shape, "Gamma and Beta must have the same shape.");
    NVTE_CHECK(gamma.data.dtype == beta->data.dtype,
               "Gamma and Beta must have the same dtype. Gamma dtype: " +
                   to_string(gamma.data.dtype) + ", Beta dtype: " + to_string(beta->data.dtype));
  }
  NVTE_CHECK(gamma.data.shape == Shape{cols}, "Gamma has invalid shape (expected ", Shape{cols},
             ", got ", gamma.data.shape, ").");
  NVTE_CHECK(epsilon >= 0.f, "Epsilon must be non-negative.");
  NVTE_CHECK(z->shape() == x.data.shape, "Output tensor must have the same shape as x.");
  // Empty statistics (no data, no shape) mean that they are not written: an inference, whose
  // backward does not run.
  if (mu != nullptr) {
    NVTE_CHECK(mu->has_data() == rsigma->has_data(),
               "Mu and RSigma must both be given (to be written) or both be empty.");
  }
  for (const auto &[stat, stat_name] : {std::pair{mu, "Mu"}, std::pair{rsigma, "RSigma"}}) {
    if (stat != nullptr && stat->has_data()) {
      NVTE_CHECK(stat->data.shape == Shape{rows}, stat_name, " has invalid shape (expected ",
                 Shape{rows}, ", got ", stat->data.shape, ").");
      NVTE_CHECK(stat->data.dtype == DType::kFloat32, stat_name, " must be a float32 tensor.");
    }
  }
  if (workspace->data.numel() != 0) {
    CheckInputTensor(x, "x");
    CheckInputTensor(gamma, "gamma");
    if (beta != nullptr) CheckInputTensor(*beta, "beta");
    CheckOutputTensor(*z, "z");
    if (rsigma->has_data()) {
      if (mu != nullptr) CheckOutputTensor(*mu, "mu");
      CheckOutputTensor(*rsigma, "rsigma");
    }
  }
  norm_fwd_dispatch(norm, x, gamma, beta, epsilon, z, mu, rsigma, workspace, multiprocessorCount,
                    zero_centered_gamma, config, stream);
}

void norm_bwd(NVTE_Norm_Type norm, NVTE_Norm_Stage stage, const Tensor &dz, const Tensor &x,
              const Tensor *add, const Tensor *mu, const Tensor &rsigma, const Tensor &gamma,
              Tensor *dx, Tensor *dgamma, Tensor *dbeta, Tensor *workspace, int multiprocessorCount,
              bool zero_centered_gamma, cudaStream_t stream) {
  NVTE_CHECK(is_high_precision_dtype(x.data.dtype) && is_high_precision_dtype(gamma.data.dtype) &&
                 is_high_precision_dtype(dz.data.dtype),
             "Normalization input, weights and dz must be FP32, BF16 or FP16.");
  NVTE_CHECK(rsigma.data.dtype == DType::kFloat32, "RSigma must be a float32 tensor.");
  NVTE_CHECK(!x.data.shape.empty(), "x must have at least one dimension.");
  const auto [rows, cols] = x.flat_2d_dims();
  NVTE_CHECK(dz.data.shape == x.data.shape, "dz must have the shape of x.");
  NVTE_CHECK(rsigma.data.shape == Shape{rows}, "RSigma has invalid shape (expected ", Shape{rows},
             ", got ", rsigma.data.shape, ").");
  if (mu != nullptr) {
    NVTE_CHECK(mu->data.dtype == DType::kFloat32, "Mu must be a float32 tensor.");
    NVTE_CHECK(mu->data.shape == Shape{rows}, "Mu has invalid shape (expected ", Shape{rows},
               ", got ", mu->data.shape, ").");
  }
  if (add != nullptr) {
    NVTE_CHECK(add->data.dtype == gamma.data.dtype || add->data.dtype == x.data.dtype,
               "add must have the type of gamma or x.");
    NVTE_CHECK(add->data.shape == x.data.shape, "add must have the shape of x.");
  }
  NVTE_CHECK(gamma.data.shape == Shape{cols}, "Gamma has invalid shape (expected ", Shape{cols},
             ", got ", gamma.data.shape, ").");
  NVTE_CHECK(dx->data.shape == x.data.shape && dx->data.dtype == x.data.dtype,
             "dx must have the shape and type of x.");
  NVTE_CHECK(dgamma->data.shape == gamma.data.shape && dgamma->data.dtype == gamma.data.dtype,
             "dgamma must have the shape and type of gamma.");
  if (dbeta != nullptr) {
    NVTE_CHECK(dbeta->data.shape == gamma.data.shape && dbeta->data.dtype == gamma.data.dtype,
               "dbeta must have the shape and type of gamma.");
  }
  if (rows == 0) {
    // Nothing to differentiate: dx is empty and the gradients of gamma and beta are zero. (The
    // statistics of zero rows have no data, which the checks below would reject.)
    if (workspace->data.numel() == 0) {
      workspace->data.shape = {1};
      workspace->data.dtype = DType::kByte;
      return;
    }
    CheckOutputTensor(*dgamma, "dgamma");
    NVTE_CHECK_CUDA(
        cudaMemsetAsync(dgamma->data.dptr, 0, dgamma->data.buffer_size_bytes(), stream));
    if (dbeta != nullptr) {
      CheckOutputTensor(*dbeta, "dbeta");
      NVTE_CHECK_CUDA(
          cudaMemsetAsync(dbeta->data.dptr, 0, dbeta->data.buffer_size_bytes(), stream));
    }
    return;
  }
  if (workspace->data.numel() != 0) {
    CheckInputTensor(dz, "dz");
    CheckInputTensor(x, "x");
    if (add != nullptr) CheckInputTensor(*add, "add");
    if (mu != nullptr) CheckInputTensor(*mu, "mu");
    CheckInputTensor(rsigma, "rsigma");
    CheckInputTensor(gamma, "gamma");
    CheckOutputTensor(*dx, "dx");
    CheckOutputTensor(*dgamma, "dgamma");
    if (dbeta != nullptr) CheckOutputTensor(*dbeta, "dbeta");
  }
  norm_bwd_dispatch(norm, stage, dz, x, add, mu, rsigma, gamma, dx, dgamma, dbeta, workspace,
                    multiprocessorCount, zero_centered_gamma, stream);
}

}  // namespace normalization
}  // namespace transformer_engine
