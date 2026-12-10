/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file norm_bwd_cutedsl.h
 *  \brief Dispatch of LayerNorm and RMSNorm backward to the CuTeDSL kernels (TVM-FFI).
 *
 *  The CuTeDSL kernels compute dx, dgamma and (for LayerNorm) dbeta from dz, x and gamma and
 *  the FP32 statistics saved by the forward pass, optionally adding a residual gradient to dx
 *  (RMSNorm). The persistent kernel writes one row of FP32 weight-gradient partial sums per
 *  cluster to the workspace, and a second kernel sums them in a fixed order. Wide LayerNorm
 *  variants instead reduce the weight gradients directly in independent CTAs. Kernels are compiled by
 *  transformer_engine.common.CuTeDSL on first use for each configuration, which includes the
 *  hidden size and the alignment of the tensors, and cached.
 */

#ifndef TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_BWD_CUTEDSL_H_
#define TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_BWD_CUTEDSL_H_

#include <cuda_runtime.h>
#include <tvm/ffi/any.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>

#include "../common.h"
#include "../tvm_ffi_bridge.h"
#include "../util/cuda_runtime.h"
#include "backend_selection.h"
#include "common.h"
#include "norm_fwd_cutedsl.h"

namespace transformer_engine {
namespace cutedsl_backend {

using normalization::NormBwdVariant;

// Name of the operation in diagnostics.
inline const char *norm_bwd_name(NVTE_Norm_Type norm, bool with_add) {
  return normalization::norm_op_name(norm, with_add ? normalization::NVTE_Norm_Stage::BackwardAdd
                                                    : normalization::NVTE_Norm_Stage::Backward);
}

// A compiled backward kernel and what the dispatcher needs to size its grid and workspace.
struct NormBwdKernel {
  tvm::ffi::Function function;
  uint32_t rows_per_cta;      // rows of a row block
  uint32_t ctas_per_cluster;  // CTAs of a cluster, which split the hidden dimension
  uint32_t ctas_per_sm;       // CTAs per SM of the persistent grid
  bool short_grid;            // The kernel writes final weight gradients in one launch.
  uint32_t row_tiles;         // Global partial sums of each row, when used.
  bool uses_pipeline;         // The persistent kernel uses the shared-memory pipeline.
  bool resident_grid = false;

  // Each persistent cluster writes one row of FP32 weight-gradient partials.
  size_t num_partials(size_t rows, int multiprocessorCount) const {
    const size_t blocks = (rows + rows_per_cta - 1) / rows_per_cta;
    const int all_sms = cuda::sm_count();
    if (resident_grid && uses_pipeline && ctas_per_cluster >= 3 && ctas_per_cluster <= 8) {
      // Observed active clusters of the persistent LayerNorm kernel on a 152-SM GB200,
      // indexed by the number of CTAs per cluster (3 through 8).
      constexpr std::array<size_t, 6> resident_clusters{46, 36, 28, 23, 15, 15};
      constexpr size_t reference_sms = 152;
      const size_t clusters = resident_clusters[ctas_per_cluster - 3] * all_sms / reference_sms;
      return std::min(blocks, std::max(size_t{1}, clusters));
    }
    const bool reserved = multiprocessorCount > 0 && multiprocessorCount < all_sms;
    const size_t ctas = static_cast<size_t>(reserved ? multiprocessorCount : all_sms) * ctas_per_sm;
    const bool one_wave = reserved || ctas_per_cluster <= 2;
    const size_t clusters = one_wave ? std::max<size_t>(1, ctas / ctas_per_cluster) : ctas;
    return std::min(blocks, clusters);
  }
};

// Columns of a row of partial sums: the hidden size rounded up to a multiple of 8.
inline size_t norm_bwd_partial_cols(size_t cols) { return (cols + 7) / 8 * 8; }

struct NormBwdConfig {
  static constexpr const char *kEntrypointName = "get_norm_bwd_function";

  NVTE_Norm_Type norm;         // LayerNorm or RMSNorm
  DType itype;                 // x and dx type
  DType wtype;                 // gamma, dgamma and dbeta type
  DType dztype;                // output gradient type
  DType addtype;               // residual gradient type, or kNumTypes without add
  bool zero_centered_gamma;    // Gamma is stored as gamma - 1
  bool gamma_in_weight_dtype;  // With zero-centered gamma, add 1 in the weight type
  bool with_add;               // A residual gradient is added to dx (RMSNorm)
  uint32_t cols;               // Hidden size; kernels are specialized for it
  uint32_t align;              // Elements per global memory access: 1, 2, 4 or 8
  uint32_t sm_arch = static_cast<uint32_t>(cuda::sm_arch());
  NormBwdVariant variant = NormBwdVariant::kDefault;

  // Bit layout: itype [3:0], wtype [7:4], flags [9:8], SM architecture [18:10] (9 bits),
  // normalization [19], gamma in weight type [20], log2 of align [22:21], dz type [26:23],
  // add type [30:27], split gradients [31], hidden size [62:32], two-grid [63].
  uint64_t to_id() const {
    static_assert(static_cast<uint32_t>(DType::kNumTypes) < 16,
                  "DType no longer fits in the 4 bits to_id() gives it.");
    NVTE_CHECK(sm_arch < 512, "SM architecture no longer fits in the 9 bits to_id() gives it.");
    const uint64_t flags =
        static_cast<uint64_t>(zero_centered_gamma) | (static_cast<uint64_t>(with_add) << 1);
    const uint64_t is_layernorm = norm == NVTE_Norm_Type::LayerNorm;
    const uint64_t log2_align = align >= 8 ? 3 : align >= 4 ? 2 : align >= 2 ? 1 : 0;
    return static_cast<uint64_t>(itype) | (static_cast<uint64_t>(wtype) << 4) | (flags << 8) |
           (static_cast<uint64_t>(sm_arch) << 10) | (is_layernorm << 19) |
           (static_cast<uint64_t>(gamma_in_weight_dtype) << 20) | (log2_align << 21) |
           (static_cast<uint64_t>(dztype) << 23) | (static_cast<uint64_t>(addtype) << 27) |
           (static_cast<uint64_t>(variant == NormBwdVariant::kSplitGradients) << 31) |
           (static_cast<uint64_t>(cols) << 32) |
           (static_cast<uint64_t>(variant == NormBwdVariant::kTwoGrid) << 63);
  }

  // Globally unique TVM-FFI registry key of the compiled kernel.
  std::string to_key() const {
    std::string key;
    key.reserve(72);  // the longest key
    key.append("cutedsl_")
        .append(norm_type_to_str(norm))
        .append("_bwd_sm")
        .append(std::to_string(sm_arch))
        .append("_")
        .append(to_string(itype))
        .append("_")
        .append(to_string(wtype))
        .append("_")
        .append(to_string(dztype))
        .append("_")
        .append(with_add ? to_string(addtype) : "no_add")
        .append("_")
        .append(std::to_string(cols))
        .append("_")
        .append(zero_centered_gamma ? "1" : "0")
        .append(gamma_in_weight_dtype ? "1" : "0")
        .append(with_add ? "1" : "0")
        .append("_a")
        .append(std::to_string(align));
    if (variant == NormBwdVariant::kSplitGradients) {
      key.append("_short_grid");
    } else if (variant == NormBwdVariant::kTwoGrid) {
      key.append("_global_row_partials");
    }
    return key;
  }

  // Compiles and registers the kernel (Python), or finds it registered. Returns its launch code
  // (uses pipeline << 40 | row partial tiles << 32 | rows per CTA << 16 |
  // CTAs per cluster << 8 | CTAs per SM), or 0 if the configuration is unsupported.
  int64_t retrieve_func_from_python(const std::string &fn_name) const {
    try {
      auto entrypoint = tvm::ffi::Function::GetGlobal(kEntrypointName);
      if (!entrypoint.has_value()) {
        return 0;
      }
      tvm::ffi::Any result = (*entrypoint)(
          tvm::ffi::String(fn_name), tvm::ffi::String(norm_type_to_str(norm)),
          tvm::ffi::String(to_string(itype)), tvm::ffi::String(to_string(wtype)),
          zero_centered_gamma, gamma_in_weight_dtype, with_add, static_cast<int64_t>(cols),
          static_cast<int64_t>(align),
          static_cast<int64_t>(cuda::max_shared_memory_per_block_optin()),
          tvm::ffi::String(to_string(dztype)), tvm::ffi::String(with_add ? to_string(addtype) : ""),
          variant == NormBwdVariant::kSplitGradients, variant == NormBwdVariant::kTwoGrid);
      return result.try_cast<int64_t>().value_or(0);
    } catch (const std::exception &) {
      return 0;
    }
  }

  // The kernel, compiled on first use and cached, or nothing (with the reason in *reason).
  std::optional<NormBwdKernel> get_kernel(std::string *reason) const {
    tvm_ffi_bridge::TVMFFICentral &central = tvm_ffi_bridge::TVMFFICentral::getInstance();
    if (!central.get_tvm_ffi_available()) {
      *reason = "the TVM-FFI library or the CuTeDSL Python package could not be loaded.";
      return std::nullopt;
    }
    // Process lifetime, like TVMFFIConfigCache: cached functions must not be destroyed during
    // static teardown.
    static auto *mutex = new std::shared_mutex();
    static auto *cache = new std::unordered_map<uint64_t, std::optional<NormBwdKernel>>();
    const uint64_t id = to_id();
    std::optional<NormBwdKernel> kernel;
    bool found = false;
    {
      std::shared_lock<std::shared_mutex> read_lock(*mutex);
      auto it = cache->find(id);
      if (it != cache->end()) {
        kernel = it->second;
        found = true;
      }
    }
    if (!found) {
      std::unique_lock<std::shared_mutex> write_lock(*mutex);
      auto it = cache->find(id);
      if (it != cache->end()) {
        kernel = it->second;
      } else {
        int64_t code = 0;
        auto function = central.load_tvm_ffi_function(*this, to_key(), &code);
        if (function.has_value()) {
          kernel = NormBwdKernel{*function,
                                 static_cast<uint32_t>((code >> 16) & 0xFFFF),
                                 static_cast<uint32_t>((code >> 8) & 0xFF),
                                 static_cast<uint32_t>(code & 0xFF),
                                 variant == NormBwdVariant::kSplitGradients,
                                 static_cast<uint32_t>((code >> 32) & 0xFF),
                                 (code & (INT64_C(1) << 40)) != 0};
        }
        cache->emplace(id, kernel);
      }
    }
    if (!kernel.has_value() || kernel->rows_per_cta == 0 || kernel->ctas_per_cluster == 0 ||
        kernel->ctas_per_sm == 0) {
      *reason = "no kernel could be compiled for configuration " + to_key() +
                " (see the transformer_engine.cutedsl log).";
      return std::nullopt;
    }
    return kernel;
  }
};

// Shape, type and alignment requirements of the CuTeDSL kernels. Returns the configuration, or
// nothing with the reason in *reason. add is null without the residual gradient, mu and dbeta
// are null for RMSNorm.
inline std::optional<NormBwdConfig> make_norm_bwd_cutedsl_config(
    const NVTE_Norm_Type norm, const Tensor &dz, const Tensor &x, const Tensor *add,
    const Tensor *mu, const Tensor &rsigma, const Tensor &gamma, const Tensor &dx,
    const Tensor &dgamma, const Tensor *dbeta, const bool zero_centered_gamma,
    NormBwdVariant variant, std::string *reason) {
  const auto [rows, cols] = x.flat_2d_dims();
  const int sm_arch = cuda::sm_arch();
  if (sm_arch != 80 && sm_arch != 86 && sm_arch != 89 && sm_arch != 90 &&
      (sm_arch < 100 || sm_arch >= 110) && sm_arch != 120) {
    *reason = "it requires compute capability 8.0, 8.6, 8.9, 9.0, 10.x or 12.0.";
    return std::nullopt;
  }
  const DType itype = x.data.dtype;
  const DType wtype = gamma.data.dtype;
  const DType dztype = dz.data.dtype;
  const DType addtype = add == nullptr ? DType::kNumTypes : add->data.dtype;
  if (rows == 0) {
    *reason = "the input has no rows.";
    return std::nullopt;
  }
  if (rows > static_cast<size_t>(INT32_MAX) || cols > static_cast<size_t>(INT32_MAX)) {
    *reason = "the input has 2^31 rows or columns or more.";
    return std::nullopt;
  }
  // Global memory is accessed in pieces of align elements: the largest of 8, 4, 2 and 1 that
  // divides the hidden size and to whose size (up to 16 bytes) all tensors are aligned, so that
  // every piece of every row is aligned. FP32 statistics are read one by one.
  const size_t isize = typeToSize(itype);
  const size_t wsize = typeToSize(wtype);
  const size_t dzsize = typeToSize(dztype);
  const size_t addsize = add == nullptr ? 0 : typeToSize(addtype);
  auto aligned_to = [](const void *ptr, size_t bytes) {
    return reinterpret_cast<uintptr_t>(ptr) % bytes == 0;
  };
  uint32_t align = 8;
  for (; align >= 1; align /= 2) {
    const size_t ibytes = std::min<size_t>(16, align * isize);
    const size_t wbytes = std::min<size_t>(16, align * wsize);
    if (cols % align == 0 && aligned_to(x.data.dptr, ibytes) && aligned_to(dx.data.dptr, ibytes) &&
        aligned_to(dz.data.dptr, std::min<size_t>(16, align * dzsize)) &&
        aligned_to(gamma.data.dptr, wbytes) && aligned_to(dgamma.data.dptr, wbytes) &&
        (add == nullptr || aligned_to(add->data.dptr, std::min<size_t>(16, align * addsize))) &&
        (dbeta == nullptr || aligned_to(dbeta->data.dptr, wbytes))) {
      break;
    }
  }
  const bool stats_aligned =
      (mu == nullptr || aligned_to(mu->data.dptr, 4)) && aligned_to(rsigma.data.dptr, 4);
  if (align == 0 || !stats_aligned) {
    *reason = "its tensors must be aligned to their element size.";
    return std::nullopt;
  }
  NormBwdConfig config{};
  config.norm = norm;
  config.itype = itype;
  config.wtype = wtype;
  config.dztype = dztype;
  config.addtype = addtype;
  config.zero_centered_gamma = zero_centered_gamma;
  config.gamma_in_weight_dtype =
      zero_centered_gamma && normalization::use_zero_centered_gamma_in_weight_dtype();
  config.with_add = add != nullptr;
  config.cols = static_cast<uint32_t>(cols);
  config.align = align;
  // The resident launch uses the same compiled function with fewer partial rows.
  config.variant = variant == NormBwdVariant::kResident ? NormBwdVariant::kDefault : variant;
  return config;
}

// Fetch or compile the backward kernel. Unsupported arguments return no kernel and set *reason.
inline std::optional<NormBwdKernel> get_norm_bwd_cutedsl_kernel(
    const NVTE_Norm_Type norm, const Tensor &dz, const Tensor &x, const Tensor *add,
    const Tensor *mu, const Tensor &rsigma, const Tensor &gamma, const Tensor &dx,
    const Tensor &dgamma, const Tensor *dbeta, const bool zero_centered_gamma,
    NormBwdVariant variant, std::string *reason) {
  std::optional<NormBwdConfig> config = make_norm_bwd_cutedsl_config(
      norm, dz, x, add, mu, rsigma, gamma, dx, dgamma, dbeta, zero_centered_gamma, variant, reason);
  if (!config.has_value()) {
    return std::nullopt;
  }
  auto kernel = config->get_kernel(reason);
  if (!kernel.has_value() && config->variant != NormBwdVariant::kDefault) {
    config->variant = NormBwdVariant::kDefault;
    kernel = config->get_kernel(reason);
  }
  if (kernel.has_value()) {
    kernel->resident_grid = variant == NormBwdVariant::kResident;
  }
  return kernel;
}

// Bytes of the FP32 partial sums in the workspace.
inline size_t norm_bwd_cutedsl_partial_bytes(const NormBwdKernel &kernel, const NVTE_Norm_Type norm,
                                             const Tensor &x, const int multiprocessorCount) {
  if (kernel.short_grid) {
    return 0;
  }
  const auto [rows, cols] = x.flat_2d_dims();
  const size_t num_stats = norm == NVTE_Norm_Type::LayerNorm ? 2 : 1;
  if (kernel.row_tiles != 0) {
    return num_stats * rows * kernel.row_tiles * sizeof(float);
  }
  return num_stats * kernel.num_partials(rows, multiprocessorCount) * norm_bwd_partial_cols(cols) *
         sizeof(float);
}

// Return the workspace size for the FP32 partials, including alignment padding. The caller
// also reserves space for the fallback because a metadata-only query cannot see the actual
// operand alignment at execution.
inline std::optional<size_t> norm_bwd_cutedsl_workspace_query(
    const NVTE_Norm_Type norm, const Tensor &dz, const Tensor &x, const Tensor *add,
    const Tensor *mu, const Tensor &rsigma, const Tensor &gamma, const Tensor &dx,
    const Tensor &dgamma, const Tensor *dbeta, const int multiprocessorCount,
    const bool zero_centered_gamma, NormBwdVariant variant, bool alignment_unknown,
    std::string *reason) {
  // The plans of the CUDA kernels, which the caller creates next, query the occupancy of their
  // kernels in the thread's current CUDA context (e.g. in PyTorch's autograd threads).
  checkCuDriverContext(nullptr);
  const std::optional<NormBwdKernel> kernel = get_norm_bwd_cutedsl_kernel(
      norm, dz, x, add, mu, rsigma, gamma, dx, dgamma, dbeta, zero_centered_gamma, variant, reason);
  if (!kernel.has_value()) {
    tvm_ffi_bridge::report_cutedsl_not_chosen(norm_bwd_name(norm, add != nullptr), ": ", *reason);
    return std::nullopt;
  }
  size_t bytes = norm_bwd_cutedsl_partial_bytes(*kernel, norm, x, multiprocessorCount);
  if (alignment_unknown && variant != NormBwdVariant::kDefault) {
    // A metadata-only query cannot tell whether the persistent fallback will be needed.
    // Its wide LayerNorm layouts use at most two CTAs per SM (see _choose_layout)
    // and at most one partial per row. Reserve space without compiling another kernel.
    const auto [rows, cols] = x.flat_2d_dims();
    const size_t max_partials = std::min(rows, size_t{2} * cuda::sm_count());
    bytes = std::max(bytes, 2 * max_partials * norm_bwd_partial_cols(cols) * sizeof(float));
  }
  return bytes + 16;
}

// Return false if execution needs a fallback, or raise if strict diagnostics are enabled.
inline bool norm_bwd_cutedsl(const NVTE_Norm_Type norm, const Tensor &dz, const Tensor &x,
                             const Tensor *add, const Tensor *mu, const Tensor &rsigma,
                             const Tensor &gamma, Tensor *dx, Tensor *dgamma, Tensor *dbeta,
                             Tensor *workspace, const int multiprocessorCount,
                             const bool zero_centered_gamma, NormBwdVariant variant,
                             cudaStream_t stream, std::string *reason) {
  using tvm_ffi_bridge::DLTensorWrapper;
  checkCuDriverContext(stream);
  const char *name = norm_bwd_name(norm, add != nullptr);
  const std::optional<NormBwdKernel> kernel =
      get_norm_bwd_cutedsl_kernel(norm, dz, x, add, mu, rsigma, gamma, *dx, *dgamma, dbeta,
                                  zero_centered_gamma, variant, reason);
  if (!kernel.has_value()) {
    tvm_ffi_bridge::report_cutedsl_not_chosen(name, ": ", *reason);
    return false;
  }
  const int32_t device = cuda::current_device();
  DLTensorWrapper mDgPart, mDbPart;
  if (!kernel->short_grid) {
    const auto [rows, cols] = x.flat_2d_dims();
    // The partial sums start at the first 16-byte aligned address of the workspace.
    const uintptr_t address = reinterpret_cast<uintptr_t>(workspace->data.dptr);
    const size_t padding = (16 - address % 16) % 16;
    const bool layernorm = norm == NVTE_Norm_Type::LayerNorm;
    const size_t required_bytes =
        norm_bwd_cutedsl_partial_bytes(*kernel, norm, x, multiprocessorCount);
    if (workspace->data.buffer_size_bytes() < padding + required_bytes) {
      *reason = "the workspace is smaller than the workspace query returned.";
      tvm_ffi_bridge::report_cutedsl_not_chosen(name, ": ", *reason);
      return false;
    }
    char *workspace_ptr = static_cast<char *>(workspace->data.dptr) + padding;
    if (kernel->row_tiles != 0) {
      const SimpleTensor row_partials(workspace_ptr, {rows, kernel->row_tiles, layernorm ? 2u : 1u},
                                      DType::kFloat32);
      mDgPart = DLTensorWrapper(row_partials, false, device);
    } else {
      const size_t partial_cols = norm_bwd_partial_cols(cols);
      const size_t num_partials = kernel->num_partials(rows, multiprocessorCount);
      const SimpleTensor dgamma_part(workspace_ptr, {num_partials, partial_cols}, DType::kFloat32);
      mDgPart = DLTensorWrapper(dgamma_part, false, device);
      if (layernorm) {
        const SimpleTensor dbeta_part(workspace_ptr + required_bytes / 2,
                                      {num_partials, partial_cols}, DType::kFloat32);
        mDbPart = DLTensorWrapper(dbeta_part, false, device);
      }
    }
  }
  DLTensorWrapper mDz(dz.data, true, device);
  DLTensorWrapper mX(x.data, true, device);
  DLTensorWrapper mRsigma(rsigma.data, false, device);
  DLTensorWrapper mGamma(gamma.data, false, device);
  DLTensorWrapper mDx(dx->data, true, device);
  DLTensorWrapper mDgamma(dgamma->data, false, device);
  DLTensorWrapper mMu, mAdd, mDbeta;
  if (norm == NVTE_Norm_Type::LayerNorm) {
    mMu = DLTensorWrapper(mu->data, false, device);
    mDbeta = DLTensorWrapper(dbeta->data, false, device);
  }
  if (add != nullptr) {
    mAdd = DLTensorWrapper(add->data, true, device);
  }
  kernel->function(&mDz, &mX, &mMu, &mRsigma, &mGamma, &mAdd, &mDx, &mDgamma, &mDbeta, &mDgPart,
                   &mDbPart, static_cast<void *>(stream));
  return true;
}

}  // namespace cutedsl_backend
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_BWD_CUTEDSL_H_
