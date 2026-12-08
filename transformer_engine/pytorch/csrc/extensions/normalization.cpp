/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "../extensions.h"
#include "pybind.h"

namespace transformer_engine::pytorch {

namespace {

// An empty workspace requests the size for the subsequent call.
template <typename Call>
void run_with_workspace(Call &&call) {
  TensorWrapper workspace;
  NVTE_SCOPED_GIL_RELEASE({ call(workspace); });
  auto workspace_data = allocateSpace(workspace.shape(), workspace.dtype());
  workspace =
      makeTransformerEngineTensor(workspace_data.data_ptr(), workspace.shape(), workspace.dtype());
  NVTE_SCOPED_GIL_RELEASE({ call(workspace); });
}

// The C API handles fusion and workspace-backed quantization. PyTorch splits the operations
// when the quantizer needs a cross-process amax before scaling, an NVFP4 Hadamard transform,
// or a separate pass to swizzle NVFP4 scales.
std::vector<py::object> norm_fwd(const bool layernorm, py::handle input, py::handle weight,
                                 MaybeTensor bias, float eps, py::object out, py::handle quantizer,
                                 DType out_dtype, const int sm_margin,
                                 const bool zero_centered_gamma, const bool with_stats) {
  using namespace transformer_engine::pytorch::detail;

  // Ensure that cuDNN handle is created on the correct device,
  // overriding torch.cuda.set_device calls from user side.
  // Assumes all tensors passed are on the same device.
  at::cuda::CUDAGuard device_guard(input.cast<at::Tensor>().device());

  // Input and param tensors
  auto none = py::none();
  const TensorWrapper &input_nvte = makeTransformerEngineTensor(input, none);
  const TensorWrapper &weight_nvte = makeTransformerEngineTensor(weight, none);
  TensorWrapper bias_nvte;
  if (bias.has_value()) {
    bias_nvte = makeTransformerEngineTensor(*bias);
  }

  // Tensor dimensions
  const auto shape = nvte_shape_to_vector(input_nvte.shape());
  const auto [outer_size, inner_size] = get_2d_dims(shape);

  // Empty statistic tensors request inference.
  at::Tensor mu_py, rsigma_py;
  TensorWrapper mu_nvte, rsigma_nvte;
  if (with_stats) {
    if (layernorm) {
      mu_py = at::empty({static_cast<int64_t>(outer_size)}, at::CUDA(at::kFloat));
      mu_nvte = makeTransformerEngineTensor(mu_py);
    }
    rsigma_py = at::empty({static_cast<int64_t>(outer_size)}, at::CUDA(at::kFloat));
    rsigma_nvte = makeTransformerEngineTensor(rsigma_py);
  }

  // Output tensor
  auto quantizer_cpp = convert_quantizer(quantizer);
  TensorWrapper out_nvte;
  if (out.is_none()) {
    std::tie(out_nvte, out) = quantizer_cpp->create_tensor(shape, out_dtype);
  } else {
    std::tie(out_nvte, out) = quantizer_cpp->convert_and_update_tensor(out);
  }

  const int num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount - sm_margin;
  const auto run = [&](TensorWrapper &z, const NVTEQuantizationConfig quant_config) {
    run_with_workspace([&](TensorWrapper &workspace) {
      if (layernorm) {
        nvte_layernorm_fwd_v2(input_nvte.data(), weight_nvte.data(), bias_nvte.data(), eps,
                              z.data(), mu_nvte.data(), rsigma_nvte.data(), workspace.data(),
                              num_sm, zero_centered_gamma, quant_config,
                              at::cuda::getCurrentCUDAStream());
      } else {
        nvte_rmsnorm_fwd_v2(input_nvte.data(), weight_nvte.data(), eps, z.data(),
                            rsigma_nvte.data(), workspace.data(), num_sm, zero_centered_gamma,
                            quant_config, at::cuda::getCurrentCUDAStream());
      }
    });
  };

  auto *fp8_current = dynamic_cast<Float8CurrentScalingQuantizer *>(quantizer_cpp.get());
  auto *nvfp4 = dynamic_cast<NVFP4Quantizer *>(quantizer_cpp.get());
  const bool split =
      (fp8_current != nullptr && fp8_current->with_amax_reduction) ||
      (nvfp4 != nullptr &&
       (nvfp4->with_amax_reduction || nvfp4->with_rht ||
        (out_nvte.get_with_gemm_swizzled_scales() && !nvfp4->emits_gemm_swizzled_scales(shape))));

  if (!split) {
    // The C functions take FP8 current scaling as an output with an amax and no scale: they
    // compute the amax and the scale, and write scale_inv.
    at::Tensor fp8_amax;
    if (fp8_current != nullptr) {
      fp8_amax = at::zeros({1}, at::CUDA(at::kFloat));
      out_nvte.set_amax(fp8_amax.data_ptr(), DType::kFloat32, std::vector<size_t>{1});
      out_nvte.set_scale(nullptr, DType::kFloat32, std::vector<size_t>{1});
    }
    Quantizer::QuantizationConfigBuffers buffers;
    QuantizationConfigWrapper quant_config;
    quantizer_cpp->get_quantization_config(quant_config, buffers);
    run(out_nvte, quant_config);
  } else {
    // The RHT kernels require BF16 operands.
    const bool rht = nvfp4 != nullptr && nvfp4->with_rht;
    const DType temporary_dtype =
        input_nvte.dtype() == DType::kFloat32 || rht ? DType::kBFloat16 : input_nvte.dtype();
    TensorWrapper hp_nvte;
    py::object hp_py;
    at::Tensor amax_buf;
    const bool nvfp4_amax = nvfp4 != nullptr && !nvfp4->row_scaled_nvfp4 && !nvfp4->with_rht &&
                            !nvfp4->disable_second_level_scale;
    if (fp8_current != nullptr) {
      std::tie(hp_nvte, hp_py, amax_buf) =
          fp8_current->create_unquantized_tensor_with_amax(shape, temporary_dtype);
    } else if (nvfp4_amax) {
      std::tie(hp_nvte, hp_py) =
          nvfp4->create_unquantized_tensor_with_amax(out_nvte, temporary_dtype);
    } else {
      NoneQuantizer q{none};
      std::tie(hp_nvte, hp_py) = q.create_tensor(shape, temporary_dtype);
    }
    run(hp_nvte, nullptr);
    if (fp8_current != nullptr) {
      fp8_current->quantize_with_amax(hp_nvte, out_nvte, amax_buf);
    } else if (nvfp4_amax) {
      nvfp4->quantize_with_amax(hp_nvte, out_nvte);
    } else {
      quantizer_cpp->quantize(hp_nvte, out_nvte);
    }
  }

  if (!with_stats) {
    return {out, py::none(), py::none()};
  }
  return {out, layernorm ? py::cast(mu_py) : py::none(), py::cast(rsigma_py)};
}

}  // namespace

std::vector<py::object> layernorm_bwd(const at::Tensor &dz, const at::Tensor &x,
                                      const at::Tensor &mu, const at::Tensor &rsigma,
                                      const at::Tensor &gamma, const int sm_margin,
                                      const bool zero_centered_gamma) {
  const auto &dz_ = dz.contiguous();
  const auto &x_ = x.contiguous();
  const auto &mu_ = mu.contiguous();
  const auto &rsigma_ = rsigma.contiguous();
  const auto &gamma_ = gamma.contiguous();
  auto dx = at::empty_like(x_);
  auto dgamma = at::empty_like(gamma_);
  auto dbeta = at::empty_like(gamma_);
  auto dz_cu = makeTransformerEngineTensor(dz_);
  auto x_cu = makeTransformerEngineTensor(x_);
  auto mu_cu = makeTransformerEngineTensor(mu_);
  auto rsigma_cu = makeTransformerEngineTensor(rsigma_);
  auto gamma_cu = makeTransformerEngineTensor(gamma_);
  auto dx_cu = makeTransformerEngineTensor(dx);
  auto dgamma_cu = makeTransformerEngineTensor(dgamma);
  auto dbeta_cu = makeTransformerEngineTensor(dbeta);
  const int num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount - sm_margin;
  run_with_workspace([&](TensorWrapper &workspace) {
    nvte_layernorm_bwd(dz_cu.data(), x_cu.data(), mu_cu.data(), rsigma_cu.data(), gamma_cu.data(),
                       dx_cu.data(), dgamma_cu.data(), dbeta_cu.data(), workspace.data(), num_sm,
                       zero_centered_gamma, at::cuda::getCurrentCUDAStream());
  });
  return {py::cast(dx), py::cast(dgamma), py::cast(dbeta)};
}

std::vector<py::object> layernorm_fwd(py::handle input, py::handle weight, MaybeTensor bias,
                                      float eps, py::object out, py::handle quantizer,
                                      DType out_dtype, const int sm_margin,
                                      const bool zero_centered_gamma, const bool with_stats) {
  return norm_fwd(true, input, weight, std::move(bias), eps, std::move(out), quantizer, out_dtype,
                  sm_margin, zero_centered_gamma, with_stats);
}

namespace {

std::vector<py::object> rmsnorm_bwd_impl(const at::Tensor &dz, const at::Tensor &x,
                                         const at::Tensor *add, const at::Tensor &rsigma,
                                         const at::Tensor &gamma, const int sm_margin,
                                         const bool zero_centered_gamma) {
  // The TE tensor wrappers borrow these contiguous tensors' storage.
  const auto &dz_ = dz.contiguous();
  const auto &x_ = x.contiguous();
  const at::Tensor add_ = add != nullptr ? add->contiguous() : at::Tensor();
  const auto &rsigma_ = rsigma.contiguous();
  const auto &gamma_ = gamma.contiguous();
  auto dx = at::empty_like(x_);
  auto dgamma = at::empty_like(gamma_);
  auto dz_cu = makeTransformerEngineTensor(dz_);
  auto x_cu = makeTransformerEngineTensor(x_);
  TensorWrapper add_cu;
  if (add != nullptr) {
    add_cu = makeTransformerEngineTensor(add_);
  }
  auto rsigma_cu = makeTransformerEngineTensor(rsigma_);
  auto gamma_cu = makeTransformerEngineTensor(gamma_);
  auto dx_cu = makeTransformerEngineTensor(dx);
  auto dgamma_cu = makeTransformerEngineTensor(dgamma);
  const int num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount - sm_margin;
  run_with_workspace([&](TensorWrapper &workspace) {
    if (add != nullptr) {
      nvte_rmsnorm_bwd_add(dz_cu.data(), x_cu.data(), add_cu.data(), rsigma_cu.data(),
                           gamma_cu.data(), dx_cu.data(), dgamma_cu.data(), workspace.data(),
                           num_sm, zero_centered_gamma, at::cuda::getCurrentCUDAStream());
    } else {
      nvte_rmsnorm_bwd(dz_cu.data(), x_cu.data(), rsigma_cu.data(), gamma_cu.data(), dx_cu.data(),
                       dgamma_cu.data(), workspace.data(), num_sm, zero_centered_gamma,
                       at::cuda::getCurrentCUDAStream());
    }
  });
  return {py::cast(dx), py::cast(dgamma)};
}

}  // namespace

std::vector<py::object> rmsnorm_bwd(const at::Tensor &dz, const at::Tensor &x,
                                    const at::Tensor &rsigma, const at::Tensor &gamma,
                                    const int sm_margin, const bool zero_centered_gamma) {
  return rmsnorm_bwd_impl(dz, x, nullptr, rsigma, gamma, sm_margin, zero_centered_gamma);
}

std::vector<py::object> rmsnorm_bwd_add(const at::Tensor &dz, const at::Tensor &x,
                                        const at::Tensor &add, const at::Tensor &rsigma,
                                        const at::Tensor &gamma, const int sm_margin,
                                        const bool zero_centered_gamma) {
  return rmsnorm_bwd_impl(dz, x, &add, rsigma, gamma, sm_margin, zero_centered_gamma);
}

std::vector<py::object> rmsnorm_fwd(const py::handle &input, const py::handle &weight, float eps,
                                    py::object out, py::handle quantizer, DType out_dtype,
                                    const int sm_margin, const bool zero_centered_gamma,
                                    const bool with_stats) {
  return norm_fwd(false, input, weight, std::nullopt, eps, std::move(out), quantizer, out_dtype,
                  sm_margin, zero_centered_gamma, with_stats);
}

}  // namespace transformer_engine::pytorch
