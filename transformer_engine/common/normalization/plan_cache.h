/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_NORMALIZATION_PLAN_CACHE_H_
#define TRANSFORMER_ENGINE_COMMON_NORMALIZATION_PLAN_CACHE_H_

#include <exception>
#include <memory>
#include <stdexcept>

namespace transformer_engine {
namespace normalization {

class UnsupportedCudnnPlan : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

template <typename Plan>
struct PlanCacheEntry {
  std::unique_ptr<Plan> plan;
  std::exception_ptr unsupported;

  // Other construction errors leave the entry empty so the next query can retry.
  template <typename Build>
  Plan* get_or_build(Build build, std::exception_ptr& failure) {
    if (unsupported) {
      failure = unsupported;
      return nullptr;
    }
    if (!plan) {
      try {
        plan = build();
      } catch (const UnsupportedCudnnPlan&) {
        unsupported = std::current_exception();
        throw;
      }
    }
    return plan.get();
  }
};

}  // namespace normalization
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_NORMALIZATION_PLAN_CACHE_H_
