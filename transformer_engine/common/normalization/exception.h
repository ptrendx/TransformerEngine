/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_NORMALIZATION_EXCEPTION_H_
#define TRANSFORMER_ENGINE_COMMON_NORMALIZATION_EXCEPTION_H_

#include <stdexcept>

namespace transformer_engine {
namespace normalization {

// Framework extensions match this type across shared-library boundaries.
class __attribute__((visibility("default"))) NoNormBackwardBackend : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

}  // namespace normalization
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_NORMALIZATION_EXCEPTION_H_
