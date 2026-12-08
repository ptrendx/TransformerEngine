/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/normalization.h>

#include "../../common.h"
#include "../backend_selection.h"

void nvte_rmsnorm_fwd(const NVTETensor x,      // Nxhidden_size
                      const NVTETensor gamma,  // hidden_size
                      const float epsilon, NVTETensor z, NVTETensor rsigma, NVTETensor workspace,
                      const int multiprocessorCount, const bool zero_centered_gamma,
                      cudaStream_t stream) {
  nvte_rmsnorm_fwd_v2(x, gamma, epsilon, z, rsigma, workspace, multiprocessorCount,
                      zero_centered_gamma, nullptr, stream);
}

void nvte_rmsnorm_fwd_v2(const NVTETensor x,      // Nxhidden_size
                         const NVTETensor gamma,  // hidden_size
                         const float epsilon, NVTETensor z, NVTETensor rsigma, NVTETensor workspace,
                         const int multiprocessorCount, const bool zero_centered_gamma,
                         const NVTEQuantizationConfig quant_config, cudaStream_t stream) {
  NVTE_API_CALL(nvte_rmsnorm_fwd_v2);
  using namespace transformer_engine;
  normalization::norm_fwd(NVTE_Norm_Type::RMSNorm, *convertNVTETensorCheck(x),
                          *convertNVTETensorCheck(gamma), nullptr, epsilon, convertNVTETensor(z),
                          nullptr, convertNVTETensor(rsigma), convertNVTETensor(workspace),
                          multiprocessorCount, zero_centered_gamma, quant_config, stream);
}

void nvte_rmsnorm_bwd(const NVTETensor dz,      // Nxhidden_size
                      const NVTETensor x,       // Nxhidden_size
                      const NVTETensor rsigma,  // N, FP32!
                      const NVTETensor gamma,   // hidden_size
                      NVTETensor dx, NVTETensor dgamma, NVTETensor workspace,
                      const int multiprocessorCount, const bool zero_centered_gamma,
                      cudaStream_t stream) {
  NVTE_API_CALL(nvte_rmsnorm_bwd);
  using namespace transformer_engine;
  normalization::norm_bwd(NVTE_Norm_Type::RMSNorm, normalization::NVTE_Norm_Stage::Backward,
                          *convertNVTETensorCheck(dz), *convertNVTETensorCheck(x), nullptr, nullptr,
                          *convertNVTETensorCheck(rsigma), *convertNVTETensorCheck(gamma),
                          convertNVTETensor(dx), convertNVTETensor(dgamma), nullptr,
                          convertNVTETensor(workspace), multiprocessorCount, zero_centered_gamma,
                          stream);
}

void nvte_rmsnorm_bwd_add(const NVTETensor dz,      // Nxhidden_size
                          const NVTETensor x,       // Nxhidden_size
                          const NVTETensor add,     // Nxhidden_size
                          const NVTETensor rsigma,  // N, FP32!
                          const NVTETensor gamma,   // hidden_size
                          NVTETensor dx, NVTETensor dgamma, NVTETensor workspace,
                          const int multiprocessorCount, const bool zero_centered_gamma,
                          cudaStream_t stream) {
  NVTE_API_CALL(nvte_rmsnorm_bwd_add);
  using namespace transformer_engine;
  normalization::norm_bwd(NVTE_Norm_Type::RMSNorm, normalization::NVTE_Norm_Stage::BackwardAdd,
                          *convertNVTETensorCheck(dz), *convertNVTETensorCheck(x),
                          convertNVTETensorCheck(add), nullptr, *convertNVTETensorCheck(rsigma),
                          *convertNVTETensorCheck(gamma), convertNVTETensor(dx),
                          convertNVTETensor(dgamma), nullptr, convertNVTETensor(workspace),
                          multiprocessorCount, zero_centered_gamma, stream);
}
