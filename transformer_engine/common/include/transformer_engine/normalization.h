/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file normalization.h
 *  \brief LayerNorm and RMSNorm functions.
 */

#ifndef TRANSFORMER_ENGINE_NORMALIZATION_H_
#define TRANSFORMER_ENGINE_NORMALIZATION_H_

#include <cuda_runtime_api.h>
#include <stdbool.h>

#include "transformer_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Compute LayerNorm on the input.
 *
 * The formula used:
 * @f[
 * y = \frac{x - E[x]}{\sqrt{Var[x] + \varepsilon}} \gamma + \beta
 * @f]
 *
 * Normalize over the last dimension H. N is the product of the preceding dimensions.
 * x, gamma and a high-precision z may use different FP32, FP16 or BF16 dtypes where supported.
 * If a high-precision z has an amax buffer, it accumulates the maximum absolute stored value.
 * beta must have the same dtype as gamma.
 * Pass empty mu and rsigma tensors to omit statistics for inference.
 *
 * Quantized output uses the default quantization options (see nvte_layernorm_fwd_v2).
 * Normalized values may be rounded before quantization. High-precision and tensor-scaled
 * FP8 outputs require rowwise storage. Tensor-scaled FP8 also requires a writable reciprocal
 * scale shared with the optional transpose. A supplied scale selects delayed scaling and
 * accumulates the unscaled amax if requested. An amax without a scale selects current scaling.
 * Each scale, reciprocal scale and amax is a single FP32 value.
 *
 * Pass an empty workspace to query its required shape and dtype. Use the same tensor
 * descriptors, backend and quantization settings and SM count for the query and execution.
 * Data pointers may be null at query time. Preserve the alignment of supplied pointers and
 * indicate delayed scaling with a non-null scale when also requesting amax.
 *
 *  \param[in]     x                   Input tensor of shape [..., H].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[in]     beta                Beta tensor of shape [H].
 *  \param[in]     epsilon             Value added to denominator for numerical stability.
 *  \param[in,out] z                   Output tensor of shape [..., H].
 *  \param[out]    mu                  Mean of the input calculated over the last dimension.
 *                                     Shape: [N].
 *  \param[out]    rsigma              Reciprocal standard deviation including epsilon. Shape: [N].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs available to the operation.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_layernorm_fwd(const NVTETensor x, const NVTETensor gamma, const NVTETensor beta,
                        const float epsilon, NVTETensor z, NVTETensor mu, NVTETensor rsigma,
                        NVTETensor workspace, const int multiprocessorCount,
                        const bool zero_centered_gamma, cudaStream_t stream);

/*! \brief Compute LayerNorm on the input, quantizing the output with a quantization config.
 *
 * See nvte_layernorm_fwd for workspace and output requirements. Use identical quantization
 * settings for the workspace query and execution. For a cross-process amax reduction, call
 * normalization and quantization separately.
 *
 *  \param[in]     x                   Input tensor of shape [..., H].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[in]     beta                Beta tensor of shape [H].
 *  \param[in]     epsilon             Value added to denominator for numerical stability.
 *  \param[in,out] z                   Output tensor of shape [..., H].
 *  \param[out]    mu                  Mean of the input calculated over the last dimension.
 *                                     Shape: [N].
 *  \param[out]    rsigma              Reciprocal standard deviation including epsilon. Shape: [N].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs available to the operation.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     quant_config        Quantization configuration of z (can be NULL: default
 *                                     options). Ignored if z is a high-precision tensor.
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_layernorm_fwd_v2(const NVTETensor x, const NVTETensor gamma, const NVTETensor beta,
                           const float epsilon, NVTETensor z, NVTETensor mu, NVTETensor rsigma,
                           NVTETensor workspace, const int multiprocessorCount,
                           const bool zero_centered_gamma,
                           const NVTEQuantizationConfig quant_config, cudaStream_t stream);

/*! \brief Compute backward of LayerNorm.
 *
 * This function computes the gradient of function:
 * @f[
 * y = \frac{x - E[x]}{\sqrt{Var[x] + \varepsilon}}\gamma + \beta
 * @f]
 * with respect to \f$x\f$, \f$\gamma\f$ and \f$\beta\f$.
 *
 * Calling this function with workspace set to an empty tensor will not perform the operation,
 * but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     dz                  Incoming gradient tensor of shape [..., H] in FP32, FP16
 *                                     or BF16, independently of x and gamma on supported backends.
 *  \param[in]     x                   Forward input tensor of shape [..., H].
 *  \param[in]     mu                  Mean of the input calculated over the last dimension.
 *                                     Shape: [N].
 *  \param[in]     rsigma              Reciprocal standard deviation including epsilon. Shape: [N].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[out]    dx                  Output gradient of shape [..., H].
 *  \param[out]    dgamma              Gradient for gamma tensor of shape [H].
 *  \param[out]    dbeta               Gradient for beta tensor of shape [H].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs available to the operation.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_layernorm_bwd(const NVTETensor dz, const NVTETensor x, const NVTETensor mu,
                        const NVTETensor rsigma, const NVTETensor gamma, NVTETensor dx,
                        NVTETensor dgamma, NVTETensor dbeta, NVTETensor workspace,
                        const int multiprocessorCount, const bool zero_centered_gamma,
                        cudaStream_t stream);

/*! \brief Compute RMSNorm.
 *
 * The formula used:
 * @f[
 * y = \frac{x}{RMS_\varepsilon(x)}\gamma
 * @f]
 * where
 * @f[
 * RMS_\varepsilon(x) = \sqrt{\frac{1}{n}\sum_{i=0}^{n-1} x_i^2 + \varepsilon}
 * @f]
 *
 * Normalize over the last dimension H. N is the product of the preceding dimensions.
 * x, gamma and a high-precision z may use different FP32, FP16 or BF16 dtypes where supported.
 * If a high-precision z has an amax buffer, it accumulates the maximum absolute stored value.
 * Pass an empty rsigma tensor to omit statistics for inference.
 *
 * Quantized output uses the default quantization options (see nvte_rmsnorm_fwd_v2).
 * Normalized values may be rounded before quantization. High-precision and tensor-scaled
 * FP8 outputs require rowwise storage. Tensor-scaled FP8 also requires a writable reciprocal
 * scale shared with the optional transpose. A supplied scale selects delayed scaling and
 * accumulates the unscaled amax if requested. An amax without a scale selects current scaling.
 * Each scale, reciprocal scale and amax is a single FP32 value.
 *
 * Pass an empty workspace to query its required shape and dtype. Use the same tensor
 * descriptors, backend and quantization settings and SM count for the query and execution.
 * Data pointers may be null at query time. Preserve the alignment of supplied pointers and
 * indicate delayed scaling with a non-null scale when also requesting amax.
 *
 *  \param[in]     x                   Input tensor of shape [..., H].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[in]     epsilon             Value added to denominator for numerical stability.
 *  \param[in,out] z                   Output tensor of shape [..., H].
 *  \param[out]    rsigma              Reciprocal of the root mean square of the input
 *                                     calculated over the last dimension. Shape: [N].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs available to the operation.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_rmsnorm_fwd(const NVTETensor x, const NVTETensor gamma, const float epsilon, NVTETensor z,
                      NVTETensor rsigma, NVTETensor workspace, const int multiprocessorCount,
                      const bool zero_centered_gamma, cudaStream_t stream);

/*! \brief Compute RMSNorm, quantizing the output with a quantization config.
 *
 * See nvte_rmsnorm_fwd for workspace and output requirements. Use identical quantization
 * settings for the workspace query and execution. For a cross-process amax reduction, call
 * normalization and quantization separately.
 *
 *  \param[in]     x                   Input tensor of shape [..., H].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[in]     epsilon             Value added to denominator for numerical stability.
 *  \param[in,out] z                   Output tensor of shape [..., H].
 *  \param[out]    rsigma              Reciprocal of the root mean square of the input
 *                                     calculated over the last dimension. Shape: [N].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs available to the operation.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     quant_config        Quantization configuration of z (can be NULL: default
 *                                     options). Ignored if z is a high-precision tensor.
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_rmsnorm_fwd_v2(const NVTETensor x, const NVTETensor gamma, const float epsilon,
                         NVTETensor z, NVTETensor rsigma, NVTETensor workspace,
                         const int multiprocessorCount, const bool zero_centered_gamma,
                         const NVTEQuantizationConfig quant_config, cudaStream_t stream);

/*! \brief Compute backward of RMSNorm.
 *
 * This function computes the gradient of function:
 * @f[
 * y = \frac{x}{RMS_\varepsilon(x)}\gamma
 * @f]
 * where
 * @f[
 * RMS_\varepsilon(x) = \sqrt{\frac{1}{n}\sum_{i=0}^{n-1} x_i^2 + \varepsilon}
 * @f]
 * with respect to \f$x\f$ and \f$gamma\f$.
 *
 * Calling this function with workspace set to an empty tensor will not perform the operation,
 * but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     dz                  Incoming gradient tensor of shape [..., H] in FP32, FP16
 *                                     or BF16, independently of x and gamma on supported backends.
 *  \param[in]     x                   Forward input tensor of shape [..., H].
 *  \param[in]     rsigma              Reciprocal of the root mean square of the input
 *                                     calculated over the last dimension. Shape: [N].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[out]    dx                  Output gradient of shape [..., H].
 *  \param[out]    dgamma              Gradient for gamma tensor of shape [H].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs available to the operation.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_rmsnorm_bwd(const NVTETensor dz, const NVTETensor x, const NVTETensor rsigma,
                      const NVTETensor gamma, NVTETensor dx, NVTETensor dgamma,
                      NVTETensor workspace, const int multiprocessorCount,
                      const bool zero_centered_gamma, cudaStream_t stream);

/*! \brief Compute backward of RMSNorm and add additional tensor to output gradient
 *
 * Calling this function with workspace set to an empty tensor will not perform the operation,
 * but instead set the shape and type of the workspace tensor to the required values.
 *
 *  \param[in]     dz                  Incoming gradient tensor of shape [..., H] in FP32, FP16
 *                                     or BF16, independently of x and gamma on supported backends.
 *  \param[in]     x                   Forward input tensor of shape [..., H].
 *  \param[in]     add                 Additional gradient of shape [..., H] in the dtype of x or
 *                                     gamma, as supported by the selected backend.
 *  \param[in]     rsigma              Reciprocal of the root mean square of the input
 *                                     calculated over the last dimension. Shape: [N].
 *  \param[in]     gamma               Gamma tensor of shape [H].
 *  \param[out]    dx                  Output gradient of shape [..., H].
 *  \param[out]    dgamma              Gradient for gamma tensor of shape [H].
 *  \param[out]    workspace           Workspace tensor.
 *  \param[in]     multiprocessorCount Number of SMs available to the operation.
 *  \param[in]     zero_centered_gamma Multiply normalized values by @f$ \gamma+1 @f$ instead of @f$ \gamma @f$
 *  \param[in]     stream              CUDA stream used for the operation.
 */
void nvte_rmsnorm_bwd_add(const NVTETensor dz, const NVTETensor x, const NVTETensor add,
                          const NVTETensor rsigma, const NVTETensor gamma, NVTETensor dx,
                          NVTETensor dgamma, NVTETensor workspace, const int multiprocessorCount,
                          const bool zero_centered_gamma, cudaStream_t stream);

/*! \brief Set the use of cuDNN for the normalization forward, overriding NVTE_NORM_FWD_USE_CUDNN.
 *
 *  Set before concurrent normalization calls.
 *  \param[in] enable Prefer cuDNN when true. When false, cuDNN may still provide RMSNorm MXFP8 output
 *                    if the native kernels cannot produce it directly.
 */
void nvte_enable_cudnn_norm_fwd(bool enable);

/*! \brief Set the use of cuDNN for the normalization backward, overriding NVTE_NORM_BWD_USE_CUDNN.
 *
 *  Set before concurrent normalization calls.
 *  \param[in] enable Prefer cuDNN when true or disable it when false.
 */
void nvte_enable_cudnn_norm_bwd(bool enable);

/*! \brief Undo nvte_enable_cudnn_norm_fwd and nvte_enable_cudnn_norm_bwd: the use of cuDNN follows
 *  NVTE_NORM_FWD_USE_CUDNN and NVTE_NORM_BWD_USE_CUDNN again (read at this call).
 */
void nvte_reset_cudnn_norm_selection(void);

/*! \brief Select the precision of the zero-centered gamma offset on supported backends.
 *
 *  \param[in] enable Add one to gamma in the weight dtype when true or in compute precision
 *                    when false.
 */
void nvte_enable_zero_centered_gamma_in_weight_dtype(bool enable);

#ifdef __cplusplus
/*! \brief Normalization function type */
enum class NVTE_Norm_Type { LayerNorm, RMSNorm };
#endif

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TRANSFORMER_ENGINE_NORMALIZATION_H_
