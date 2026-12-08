/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#pragma once

#include <transformer_engine/cast.h>
#include <transformer_engine/recipe.h>

#include "../test_common.h"

namespace test {

// Standalone FP8 current scaling used to check cast and fused normalization.
inline void quantize_fp8_current_scaling(const Tensor &input, Tensor &output,
                                        NVTEQuantizationConfig config = nullptr) {
  nvte_compute_amax_with_config(input.data(), output.data(), config, 0);
  if (config == nullptr) {
    const transformer_engine::QuantizationConfigWrapper defaults;
    nvte_compute_scale_from_amax(output.data(), defaults, 0);
  } else {
    nvte_compute_scale_from_amax(output.data(), config, 0);
  }
  // Prevent the cast's atomic amax update. Tensor still owns the computed amax buffer.
  output.set_tensor_amax_nullptr();
  nvte_quantize_v2(input.data(), output.data(), config, 0);
}

}  // namespace test
