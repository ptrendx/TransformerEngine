/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_FWD_OCCUPANCY_H_
#define TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_FWD_OCCUPANCY_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <vector>

#include "../util/cuda_driver.h"
#include "../util/cuda_runtime.h"

namespace transformer_engine {
namespace cutedsl_backend {

// CUDA success is optional for this probe. Some driver versions may lack an entry point.
template <typename... Args>
bool norm_fwd_probe_call(const char *symbol, Args... args) noexcept {
  try {
    return cuda_driver::call(symbol, args...) == CUDA_SUCCESS;
  } catch (const std::exception &) {
    return false;
  }
}

class NormFwdProbeCapture {
 public:
  ~NormFwdProbeCapture() {
    if (capturing_) {
      norm_fwd_probe_call("cuStreamEndCapture", stream_, &graph_);
    }
    if (graph_ != nullptr) {
      norm_fwd_probe_call("cuGraphDestroy", graph_);
    }
    if (stream_ != nullptr) {
      norm_fwd_probe_call("cuStreamDestroy", stream_);
    }
  }

  bool begin() {
    if (!norm_fwd_probe_call("cuStreamCreate", &stream_, unsigned{CU_STREAM_NON_BLOCKING})) {
      return false;
    }
    capturing_ =
        norm_fwd_probe_call("cuStreamBeginCapture", stream_, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    return capturing_;
  }

  CUgraph end() {
    capturing_ = false;
    return norm_fwd_probe_call("cuStreamEndCapture", stream_, &graph_) ? graph_ : nullptr;
  }

  CUstream stream() const { return stream_; }

 private:
  CUstream stream_ = nullptr;
  CUgraph graph_ = nullptr;
  bool capturing_ = false;
};

using NormFwdCtaBudgets = std::array<int32_t, 2>;

// The captured launch exposes the actual function and dynamic shared memory, including any
// generated launch attributes. A zero result leaves this pass at its stock grid.
inline int32_t norm_fwd_resident_ctas(CUgraphNode node, int32_t stock_ctas) {
  CUgraphNodeType type;
  CUDA_KERNEL_NODE_PARAMS params{};
  if (!norm_fwd_probe_call("cuGraphNodeGetType", node, &type) ||
      type != CU_GRAPH_NODE_TYPE_KERNEL ||
      !norm_fwd_probe_call("cuGraphKernelNodeGetParams", node, &params) || params.gridDimY != 1 ||
      params.gridDimZ != 1) {
    return 0;
  }
  CUfunction function = params.func;
  if (function == nullptr && params.kern != nullptr &&
      !norm_fwd_probe_call("cuKernelGetFunction", &function, params.kern)) {
    return 0;
  }
  int resident_ctas = 0;
  const int threads = params.blockDimX * params.blockDimY * params.blockDimZ;
  if (function == nullptr || threads <= 0 ||
      !norm_fwd_probe_call("cuOccupancyMaxActiveBlocksPerMultiprocessor", &resident_ctas, function,
                           threads, static_cast<size_t>(params.sharedMemBytes)) ||
      resident_ctas <= 0) {
    return 0;
  }
  return std::min(std::max(stock_ctas, 4), resident_ctas);
}

inline NormFwdCtaBudgets norm_fwd_probe_budgets(CUgraph graph, bool two_pass, int32_t stock_ctas) {
  CUgraphNode first = nullptr;
  size_t nodes = 0;
  size_t roots = 1;
  if (graph == nullptr ||
      !norm_fwd_probe_call("cuGraphGetNodes", graph, static_cast<CUgraphNode *>(nullptr), &nodes) ||
      nodes != (two_pass ? 2u : 1u) ||
      !norm_fwd_probe_call("cuGraphGetRootNodes", graph, &first, &roots) || roots != 1) {
    return {};
  }
  CUgraphNode second = nullptr;
  if (two_pass) {
    size_t dependents = 1;
    if (!norm_fwd_probe_call("cuGraphNodeGetDependentNodes", first, &second, &dependents) ||
        dependents != 1) {
      return {};
    }
  }
  return {norm_fwd_resident_ctas(first, stock_ctas),
          two_pass ? norm_fwd_resident_ctas(second, stock_ctas) : 0};
}

// One instance per compiled specialization. CUDA library functions are loaded for each device;
// keep the numerical budgets only, never a function or graph handle from another device.
class NormFwdOccupancy {
 public:
  explicit NormFwdOccupancy(int64_t launch_code)
      : stock_ctas_((launch_code >> 1) & 0x7f),
        two_pass_((launch_code & 0x100) != 0),
        budgets_(stock_ctas_ > 0 ? cuda::num_devices() : 0) {
    for (auto &budget : budgets_) {
      budget.store(0, std::memory_order_relaxed);
    }
  }

  template <typename Launch>
  void launch(int device, CUstream stream, Launch &&launch) const {
    if (budgets_.empty()) {
      launch({}, stream);
      return;
    }
    auto &entry = budgets_[device];
    const uint32_t cached = entry.load(std::memory_order_relaxed);
    launch({static_cast<int32_t>(cached & 0xff), static_cast<int32_t>((cached >> 8) & 0xff)},
           stream);
    if (cached != 0) {
      return;
    }

    // The real launch above initializes the DSL runtime outside our private capture. In a caller
    // capture, leave the entry pending so the first subsequent eager call can fill it.
    CUstreamCaptureStatus status;
    CUcontext current = nullptr;
    CUcontext stream_context = nullptr;
    uint32_t pending = 0;
    if (!norm_fwd_probe_call("cuStreamIsCapturing", stream, &status) ||
        status != CU_STREAM_CAPTURE_STATUS_NONE ||
        !norm_fwd_probe_call("cuCtxGetCurrent", &current) || current == nullptr ||
        !norm_fwd_probe_call("cuStreamGetCtx", stream, &stream_context) ||
        current != stream_context ||
        !entry.compare_exchange_strong(pending, kProbing, std::memory_order_relaxed)) {
      return;
    }

    NormFwdCtaBudgets measured{};
    try {
      NormFwdProbeCapture capture;
      if (capture.begin()) {
        // Only the generated launcher is recorded. The graph is never instantiated or replayed.
        launch({}, capture.stream());
        measured = norm_fwd_probe_budgets(capture.end(), two_pass_, stock_ctas_);
      }
    } catch (const std::exception &) {
      // The real launch already succeeded. Keep the stock grid if optional inspection fails.
    }
    entry.store(
        kReady | static_cast<uint32_t>(measured[0]) | (static_cast<uint32_t>(measured[1]) << 8),
        std::memory_order_relaxed);
  }

 private:
  static constexpr uint32_t kProbing = 1 << 16;
  static constexpr uint32_t kReady = 1 << 17;
  const int32_t stock_ctas_;
  const bool two_pass_;
  mutable std::vector<std::atomic<uint32_t>> budgets_;
};

}  // namespace cutedsl_backend
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_NORMALIZATION_NORM_FWD_OCCUPANCY_H_
