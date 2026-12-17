/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file norm_fwd_quantize.h
 *  \brief Normalize into workspace storage and quantize with the requested configuration.
 */

#ifndef TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_FWD_QUANTIZE_H_
#define TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_FWD_QUANTIZE_H_

#include <cuda_runtime.h>
#include <transformer_engine/cast.h>
#include <transformer_engine/recipe.h>
#include <transformer_engine/transformer_engine.h>
#include <transformer_engine/transpose.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "../common.h"
#include "../tvm_ffi_bridge.h"
#include "common.h"

namespace transformer_engine {
namespace normalization {

// Per-tensor FP8 shares one scale across the row-wise data and its transpose.
inline void norm_fwd_transpose_fp8(Tensor *z, cudaStream_t stream) {
  NVTETensor transpose_data = nvte_create_tensor(z->scaling_mode);
  convertNVTETensor(transpose_data)->data = z->columnwise_data;
  nvte_transpose(static_cast<NVTETensor>(*z), transpose_data, stream);
  nvte_destroy_tensor(transpose_data);
}

// Whether z is an FP8 output with current scaling: an FP8 tensor with a tensor scale whose amax
// is given but whose scale is not, which the forward computes from the amax of the output.
inline bool is_fp8_current_scaling(const Tensor &z) {
  return is_fp8_dtype(z.data.dtype) && z.scaling_mode == NVTE_DELAYED_TENSOR_SCALING &&
         z.scale.dptr == nullptr && z.amax.dptr != nullptr;
}

inline bool cutedsl_backend_enabled() {
  return tvm_ffi_bridge::TVMFFICentral::getInstance().get_cutedsl_backend_enabled();
}

// Route options that require standalone quantization or its argument checks to nvte_quantize.
// Only options used by the requested format affect dispatch.
inline bool norm_fwd_config_forces_temporary(const Tensor &z, const NVTEQuantizationConfig config) {
  if (config == nullptr) {
    return false;
  }
  const auto &c = *reinterpret_cast<const QuantizationConfig *>(config);
  const bool noop = c.noop_tensor != nullptr;
  if (is_nvfp4_scaling(z.scaling_mode)) {
    const bool four_over_six = c.nvfp4_4over6_mode != kNVTENVFP44Over6Disabled;
    return noop || c.nvfp4_2d_quantization || c.stochastic_rounding || four_over_six ||
           c.use_fast_math;
  }
  if (is_mxfp8_scaling(z.scaling_mode)) {
    return noop || c.mxfp8_2d_quantization || c.stochastic_rounding;
  }
  if (is_fp8_dtype(z.data.dtype) && z.scaling_mode == NVTE_DELAYED_TENSOR_SCALING) {
    const bool current = z.scale.dptr == nullptr;
    return noop || c.stochastic_rounding ||
           (current && (c.force_pow_2_scales || c.amax_epsilon != 0.f));
  }
  return false;
}

constexpr size_t kNormFwdTemporaryAlignment = 256;

// The outer forward owns the aligned prefix. The inner forward gets the remaining workspace.
// An empty workspace requests the combined size, including alignment padding.
inline char *norm_fwd_carve_workspace(Tensor *workspace, const size_t bytes,
                                      const size_t inner_bytes, TensorWrapper *inner,
                                      const char *name) {
  if (workspace->data.numel() == 0) {
    workspace->data.shape = {kNormFwdTemporaryAlignment + bytes + inner_bytes};
    workspace->data.dtype = DType::kByte;
    return nullptr;
  }
  const uintptr_t address = reinterpret_cast<uintptr_t>(workspace->data.dptr);
  const size_t padding = (kNormFwdTemporaryAlignment - address % kNormFwdTemporaryAlignment) %
                         kNormFwdTemporaryAlignment;
  check_norm_workspace(*workspace, padding + bytes + inner_bytes, name);
  char *start = static_cast<char *>(workspace->data.dptr) + padding;
  *inner = TensorWrapper(start + bytes,
                         std::vector<size_t>{workspace->data.buffer_size_bytes() - padding - bytes},
                         DType::kByte);
  return start;
}

// Run normalization into a 16-bit workspace tensor, then quantize its stored values.
// Norm can supply the global amax for NVFP4 and FP8 current scaling. When a noop flag is
// present, the separate amax reduction must honor it so a skipped operation preserves amax.
template <typename NormFwd>
void norm_fwd_then_quantize(const NVTE_Norm_Type norm, const Tensor &x, Tensor *z,
                            Tensor *workspace, const NVTEQuantizationConfig config,
                            NormFwd &&norm_fwd, cudaStream_t stream) {
  const char *name = norm_op_name(norm, NVTE_Norm_Stage::Forward);
  const bool nvfp4 = is_nvfp4_scaling(z->scaling_mode);
  const bool fp8_current = is_fp8_current_scaling(*z);

  float *amax = nullptr;
  if (nvfp4 && !z->row_scaled_nvfp4) {
    amax = static_cast<float *>(z->amax.dptr != nullptr ? z->amax.dptr : z->columnwise_amax.dptr);
  } else if (fp8_current) {
    amax = static_cast<float *>(z->amax.dptr);
  }
  const bool noop = config != nullptr &&
                    reinterpret_cast<const QuantizationConfig *>(config)->noop_tensor != nullptr;
  float *norm_amax = noop ? nullptr : amax;

  const std::vector<size_t> shape(x.data.shape.begin(), x.data.shape.end());
  const DType temporary_dtype = x.data.dtype == DType::kFloat32 ? DType::kBFloat16 : x.data.dtype;
  // The temporary, followed by the scale of FP8 current scaling in a slot of its own.
  const size_t temporary_bytes =
      DIVUP_TO_MULTIPLE(x.data.numel() * typeToSize(temporary_dtype), kNormFwdTemporaryAlignment) +
      (fp8_current ? kNormFwdTemporaryAlignment : 0);
  // Query with the same amax descriptor used at execution. An empty workspace denotes a query.
  const auto norm_workspace_bytes = [&]() -> size_t {
    // The workspace prefix guarantees alignment even before its address is known.
    alignas(kNormFwdTemporaryAlignment) char placeholder;
    TensorWrapper temporary(&placeholder, shape, temporary_dtype);
    if (norm_amax != nullptr) {
      temporary.set_amax(norm_amax, DType::kFloat32, std::vector<size_t>{1});
    }
    TensorWrapper norm_workspace;
    norm_fwd(convertNVTETensorCheck(temporary.data()), convertNVTETensor(norm_workspace.data()));
    return std::max<size_t>(convertNVTETensorCheck(norm_workspace.data())->data.buffer_size_bytes(),
                            1);
  };
  TensorWrapper norm_workspace;
  char *temporary_ptr = norm_fwd_carve_workspace(workspace, temporary_bytes, norm_workspace_bytes(),
                                                 &norm_workspace, name);
  if (temporary_ptr == nullptr) {
    return;
  }
  TensorWrapper temporary(temporary_ptr, shape, temporary_dtype);
  if (norm_amax != nullptr) {
    // The normalization kernels reduce the amax with atomics.
    NVTE_CHECK_CUDA(cudaMemsetAsync(norm_amax, 0, sizeof(float), stream));
    temporary.set_amax(norm_amax, DType::kFloat32, std::vector<size_t>{1});
  }

  norm_fwd(convertNVTETensorCheck(temporary.data()), convertNVTETensorCheck(norm_workspace.data()));

  const bool columnwise_amax =
      amax != nullptr && z->columnwise_amax.dptr != nullptr && z->columnwise_amax.dptr != amax;
  if (noop && amax != nullptr) {
    for (void *out :
         {static_cast<void *>(amax), columnwise_amax ? z->columnwise_amax.dptr : nullptr}) {
      if (out != nullptr) {
        TensorWrapper amax_out;
        amax_out.set_amax(out, DType::kFloat32, std::vector<size_t>{1});
        nvte_compute_amax_with_config(temporary.data(), amax_out.data(), config, stream);
      }
    }
  } else if (columnwise_amax) {
    NVTE_CHECK_CUDA(cudaMemcpyAsync(z->columnwise_amax.dptr, amax, sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
  }
  if (x.data.numel() == 0) {
    return;
  }
  if (fp8_current) {
    // z with the scale in the workspace, which nvte_compute_scale_from_amax writes.
    float *scale =
        reinterpret_cast<float *>(temporary_ptr + temporary_bytes - kNormFwdTemporaryAlignment);
    const std::vector<size_t> one{1};
    TensorWrapper fp8_out(NVTE_DELAYED_TENSOR_SCALING);
    if (z->has_data()) {
      fp8_out.set_rowwise_data(z->data.dptr, z->data.dtype, z->data.shape);
    }
    if (z->has_columnwise_data()) {
      fp8_out.set_columnwise_data(z->columnwise_data.dptr, z->columnwise_data.dtype,
                                  z->columnwise_data.shape);
      void *columnwise_scale_inv = z->columnwise_scale_inv.dptr != nullptr
                                       ? z->columnwise_scale_inv.dptr
                                       : z->scale_inv.dptr;
      fp8_out.set_columnwise_scale_inv(columnwise_scale_inv, DType::kFloat32, one);
    }
    fp8_out.set_rowwise_scale_inv(z->scale_inv.dptr, DType::kFloat32, one);
    fp8_out.set_amax(amax, DType::kFloat32, one);
    fp8_out.set_scale(scale, DType::kFloat32, one);
    QuantizationConfigWrapper default_config;
    const NVTEQuantizationConfig fp8_config = config != nullptr ? config : default_config;
    nvte_compute_scale_from_amax(fp8_out.data(), fp8_config, stream);
    nvte_quantize(temporary.data(), fp8_out.data(), fp8_config, stream);
    return;
  }
  nvte_quantize(temporary.data(), static_cast<NVTETensor>(*z), config, stream);
}

// Supply workspace-backed statistics to a candidate that writes them during inference.
template <typename NormFwd>
bool norm_fwd_scratch_stats(const NVTE_Norm_Type norm, const Tensor &x, Tensor *workspace,
                            NormFwd &&norm_fwd) {
  const bool layernorm = norm == NVTE_Norm_Type::LayerNorm;
  const size_t rows = x.flat_first_dim();
  const std::vector<size_t> shape{rows};
  const size_t each = DIVUP_TO_MULTIPLE(rows * sizeof(float), kNormFwdTemporaryAlignment);
  const size_t scratch = (layernorm ? 2 : 1) * each;

  TensorWrapper mu(nullptr, shape, DType::kFloat32);
  TensorWrapper rsigma(nullptr, shape, DType::kFloat32);
  TensorWrapper inner;
  Tensor *mu_tensor = layernorm ? convertNVTETensorCheck(mu.data()) : nullptr;
  Tensor *rsigma_tensor = convertNVTETensorCheck(rsigma.data());
  if (!norm_fwd(mu_tensor, rsigma_tensor, convertNVTETensorCheck(inner.data()))) {
    return false;
  }

  const size_t inner_bytes =
      std::max<size_t>(convertNVTETensorCheck(inner.data())->data.buffer_size_bytes(), 1);
  char *scratch_ptr = norm_fwd_carve_workspace(workspace, scratch, inner_bytes, &inner,
                                               norm_op_name(norm, NVTE_Norm_Stage::Forward));
  if (scratch_ptr == nullptr) {
    return true;
  }
  // The layout: rsigma first, then mu for LayerNorm.
  rsigma_tensor->data.dptr = scratch_ptr;
  if (layernorm) {
    mu_tensor->data.dptr = scratch_ptr + each;
  }
  return norm_fwd(mu_tensor, rsigma_tensor, convertNVTETensorCheck(inner.data()));
}

}  // namespace normalization
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_FWD_QUANTIZE_H_
