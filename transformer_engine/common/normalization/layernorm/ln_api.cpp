/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/normalization.h>

#include "../../common.h"
#include "../backend_selection.h"

void nvte_layernorm_fwd(const NVTETensor x,      // BxSxhidden_size
                        const NVTETensor gamma,  // hidden_size
                        const NVTETensor beta,   // hidden_size
                        const float epsilon, NVTETensor z, NVTETensor mu, NVTETensor rsigma,
                        NVTETensor workspace, const int multiprocessorCount,
                        const bool zero_centered_gamma, cudaStream_t stream) {
  nvte_layernorm_fwd_v2(x, gamma, beta, epsilon, z, mu, rsigma, workspace, multiprocessorCount,
                        zero_centered_gamma, nullptr, stream);
}

void nvte_layernorm_fwd_v2(const NVTETensor x,      // BxSxhidden_size
                           const NVTETensor gamma,  // hidden_size
                           const NVTETensor beta,   // hidden_size
                           const float epsilon, NVTETensor z, NVTETensor mu, NVTETensor rsigma,
                           NVTETensor workspace, const int multiprocessorCount,
                           const bool zero_centered_gamma,
                           const NVTEQuantizationConfig quant_config, cudaStream_t stream) {
  NVTE_API_CALL(nvte_layernorm_fwd_v2);
  using namespace transformer_engine;
  normalization::norm_fwd(NVTE_Norm_Type::LayerNorm, *convertNVTETensorCheck(x),
                          *convertNVTETensorCheck(gamma), convertNVTETensorCheck(beta), epsilon,
                          convertNVTETensor(z), convertNVTETensor(mu), convertNVTETensor(rsigma),
                          convertNVTETensor(workspace), multiprocessorCount, zero_centered_gamma,
                          quant_config, stream);
}

void nvte_layernorm_bwd(const NVTETensor dz,      // BxSxhidden_size
                        const NVTETensor x,       // BxSxhidden_size
                        const NVTETensor mu,      // BxS, FP32!
                        const NVTETensor rsigma,  // BxS, FP32!
                        const NVTETensor gamma,   // hidden_size
                        NVTETensor dx, NVTETensor dgamma, NVTETensor dbeta, NVTETensor workspace,
                        const int multiprocessorCount, const bool zero_centered_gamma,
                        cudaStream_t stream) {
  NVTE_API_CALL(nvte_layernorm_bwd);
  using namespace transformer_engine;
  normalization::norm_bwd(
      NVTE_Norm_Type::LayerNorm, normalization::NVTE_Norm_Stage::Backward,
      *convertNVTETensorCheck(dz), *convertNVTETensorCheck(x), nullptr, convertNVTETensorCheck(mu),
      *convertNVTETensorCheck(rsigma), *convertNVTETensorCheck(gamma), convertNVTETensor(dx),
      convertNVTETensor(dgamma), convertNVTETensor(dbeta), convertNVTETensor(workspace),
      multiprocessorCount, zero_centered_gamma, stream);
}
