/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "backend_selection.h"

#include <algorithm>
#include <initializer_list>
#include <vector>

#include "../util/cuda_runtime.h"
#include "norm_fwd_quantize.h"

namespace transformer_engine {
namespace normalization {

namespace {

// A call, as the decision tables see it. The backward has no output format (kHighPrecision).
struct NormCase {
  NVTE_Norm_Type norm;
  NVTE_Norm_Stage stage;
  NormFwdFormat format;
  bool swizzled;  // MXFP8 scales in the GEMM-swizzled layout
  size_t rows;
  size_t cols;
  DType itype;        // input type
  DType wtype;        // weight type
  bool reserved_sms;  // the call may use fewer SMs than the device has (SM margin)
  DType otype;        // forward output or backward incoming gradient type
  bool zero_centered_gamma;
  bool stats = false;    // Forward saves statistics for backward.
  bool rowwise = false;  // A columnwise MXFP8 output may also have rowwise data.
};

// Forward rules apply only to RMSNorm. LayerNorm forward has a fixed backend order.
// Each architecture has two ordered rule lists. The first matching rule sets the preference
// for CuTeDSL over the other backends or for cuDNN over native CUDA. A list without a match
// prefers its backend. See benchmarks/normalization for the shape benchmarks.

// SM100 and SM103 share normalization tuning rules.
int norm_tuning_arch() {
  const int arch = cuda::sm_arch();
  return arch == 103 ? 100 : arch;
}

constexpr size_t kAnySize = ~size_t{0};

constexpr unsigned format_bit(NormFwdFormat f) { return 1u << static_cast<unsigned>(f); }
constexpr unsigned kHP = format_bit(NormFwdFormat::kHighPrecision);
constexpr unsigned kHPAmax = format_bit(NormFwdFormat::kHighPrecisionAmax);
constexpr unsigned kFP8Delayed = format_bit(NormFwdFormat::kFP8Delayed);
constexpr unsigned kFP8Current = format_bit(NormFwdFormat::kFP8Current);
constexpr unsigned kMXFP8Row = format_bit(NormFwdFormat::kMXFP8Rowwise);
constexpr unsigned kMXFP8Col = format_bit(NormFwdFormat::kMXFP8Columnwise);
constexpr unsigned kNVFP4 = format_bit(NormFwdFormat::kNVFP4);
constexpr unsigned kAllFormats = ~0u;

enum class Flag { kAny, kYes, kNo };

bool flag_matches(Flag f, bool value) { return f == Flag::kAny || (f == Flag::kYes) == value; }

// A rule matches when all of its constraints hold.
struct Rule {
  bool preferred;
  NVTE_Norm_Stage stage;
  unsigned formats = kAllFormats;
  bool any_norm = true;
  NVTE_Norm_Type norm = NVTE_Norm_Type::LayerNorm;
  size_t min_rows = 0, max_rows = kAnySize;
  size_t min_cols = 0, max_cols = kAnySize;
  size_t rows_multiple_of = 0;
  bool standard_gamma = false;
  size_t cols_not_multiple_of = 0;  // the hidden size is not a multiple of this
  size_t cols_multiple_of = 0;      // the hidden size is a multiple of this
  Flag swizzled = Flag::kAny;       // MXFP8 scales in the GEMM-swizzled layout
  Flag mixed_types = Flag::kAny;    // the input type differs from the weight type
  Flag reserved_sms = Flag::kAny;   // fewer SMs than the device has (SM margin)
  Flag fp32_input = Flag::kAny;     // the input is FP32
  // The affine parameters are BF16 with the specified output or incoming gradient type.
  DType bf16_weight_output = DType::kNumTypes;
  int min_sm_arch = 0, max_sm_arch = 1 << 30;

  Rule &only(unsigned f) {
    formats = f;
    return *this;
  }
  Rule &only(NVTE_Norm_Type n) {
    any_norm = false;
    norm = n;
    return *this;
  }
  Rule &rows(size_t lo, size_t hi) {
    min_rows = lo;
    max_rows = hi;
    return *this;
  }
  Rule &cols(size_t lo, size_t hi) {
    min_cols = lo;
    max_cols = hi;
    return *this;
  }
  Rule &rows_multiple(size_t k) {
    rows_multiple_of = k;
    return *this;
  }
  Rule &rubin() {
    standard_gamma = true;
    return sm_archs(107, 107);
  }
  Rule &blackwell_bf16(DType output) {
    standard_gamma = true;
    return bf16_to(output).sm_archs(100, 100);
  }
  Rule &cols_not_multiple(size_t k) {
    cols_not_multiple_of = k;
    return *this;
  }
  Rule &cols_multiple(size_t k) {
    cols_multiple_of = k;
    return *this;
  }
  Rule &swizzled_scales(bool b) {
    swizzled = b ? Flag::kYes : Flag::kNo;
    return *this;
  }
  Rule &mixed(bool b) {
    mixed_types = b ? Flag::kYes : Flag::kNo;
    return *this;
  }
  Rule &reserved(bool b) {
    reserved_sms = b ? Flag::kYes : Flag::kNo;
    return *this;
  }
  Rule &fp32(bool b) {
    fp32_input = b ? Flag::kYes : Flag::kNo;
    return *this;
  }
  Rule &bf16_to(DType output) { return bf16_weights_to(output).fp32(false).mixed(false); }
  Rule &bf16_weights_to(DType output) {
    bf16_weight_output = output;
    return *this;
  }
  Rule &sm_archs(int lo, int hi) {
    min_sm_arch = lo;
    max_sm_arch = hi;
    return *this;
  }

  bool matches(const NormCase &c, int sm_arch) const {
    if (bf16_weight_output != DType::kNumTypes &&
        (c.wtype != DType::kBFloat16 || c.otype != bf16_weight_output)) {
      return false;
    }
    return stage == c.stage && sm_arch >= min_sm_arch && sm_arch <= max_sm_arch &&
           (c.stage != NVTE_Norm_Stage::Forward || (formats & format_bit(c.format)) != 0) &&
           (any_norm || norm == c.norm) && (!standard_gamma || !c.zero_centered_gamma) &&
           c.rows >= min_rows && c.rows <= max_rows &&
           (rows_multiple_of == 0 || c.rows % rows_multiple_of == 0) && c.cols >= min_cols &&
           c.cols <= max_cols &&
           (cols_not_multiple_of == 0 || c.cols % cols_not_multiple_of != 0) &&
           (cols_multiple_of == 0 || c.cols % cols_multiple_of == 0) &&
           flag_matches(swizzled, c.swizzled) && flag_matches(mixed_types, c.itype != c.wtype) &&
           flag_matches(reserved_sms, c.reserved_sms) &&
           flag_matches(fp32_input, c.itype == DType::kFloat32);
  }
};

constexpr NVTE_Norm_Stage kFwd = NVTE_Norm_Stage::Forward;
constexpr NVTE_Norm_Stage kBwd = NVTE_Norm_Stage::Backward;
constexpr NVTE_Norm_Stage kBwdAdd = NVTE_Norm_Stage::BackwardAdd;
Rule prefer(NVTE_Norm_Stage s) { return Rule{true, s}; }
Rule avoid(NVTE_Norm_Stage s) { return Rule{false, s}; }

struct Table {
  int min_sm_arch;  // the table applies to the architectures from min_sm_arch to max_sm_arch
  int max_sm_arch;
  std::vector<Rule> cutedsl;
  std::vector<Rule> cudnn;
};

const std::vector<Table> &tables() {
  constexpr auto LN = NVTE_Norm_Type::LayerNorm;
  const auto cutedsl_rules = [](std::initializer_list<Rule> arch_rules,
                                std::initializer_list<Rule> rubin_rules = {}) {
    std::vector<Rule> rules = {
        prefer(kFwd).cols_not_multiple(32),
        prefer(kBwd).cols_not_multiple(128),
        prefer(kBwdAdd).cols_not_multiple(128),
        prefer(kFwd).only(kHP | kHPAmax).mixed(true),
        prefer(kBwd).mixed(true),
        prefer(kBwdAdd).mixed(true),
        avoid(kFwd).only(kHP).reserved(true),
        avoid(kBwd).reserved(true),
    };
    rules.insert(rules.end(), arch_rules.begin(), arch_rules.end());
    rules.insert(rules.begin(), rubin_rules.begin(), rubin_rules.end());
    for (size_t i = 0; i < rubin_rules.size(); ++i) {
      rules[i].rubin();
    }
    return rules;
  };
  static const std::initializer_list<Rule> rubin_rules = {
      // On Rubin the persistent layout loses to cuDNN for short, wide mixed-type forwards.
      avoid(kFwd)
          .only(kHP)
          .bf16_weights_to(DType::kBFloat16)
          .fp32(true)
          .reserved(true)
          .rows(127, 256)
          .cols(7680, 8320)
          .cols_multiple(128),
      // Independent warp rows use the full SM budget, via the launch-time row-count check.
      prefer(kFwd)
          .only(kHP)
          .bf16_to(DType::kBFloat16)
          .reserved(false)
          .rows(4096, kAnySize)
          .cols(384, 640)
          .cols_multiple(128),
      prefer(kFwd)
          .only(kHP)
          .bf16_to(DType::kBFloat16)
          .reserved(false)
          .rows(8192, 12288)
          .cols(1280, 1408)
          .cols_multiple(128),
      prefer(kFwd)
          .only(kNVFP4)
          .bf16_to(DType::kFloat4E2M1)
          .reserved(false)
          .rows(4096, kAnySize)
          .cols(128, 1024)
          .cols_multiple(128),
      prefer(kFwd)
          .only(kFP8Current)
          .bf16_to(DType::kFloat8E4M3)
          .reserved(false)
          .rows(4096, kAnySize)
          .cols(384, 1024),
      prefer(kFwd)
          .only(kFP8Current)
          .bf16_to(DType::kFloat8E4M3)
          .reserved(true)
          .rows(3072, 4096)
          .rows_multiple(2)
          .cols(384, 1024)
          .cols_multiple(128),
      prefer(kFwd)
          .only(kFP8Current | kFP8Delayed)
          .bf16_to(DType::kFloat8E4M3)
          .rows(4096, kAnySize)
          .rows_multiple(4)
          .cols(1024, 1024),
      prefer(kFwd)
          .only(kMXFP8Row)
          .bf16_to(DType::kFloat8E4M3)
          .swizzled_scales(false)
          .rows(16384, 32768)
          .cols(896, 1152)
          .cols_multiple(128),
      prefer(kBwd).bf16_to(DType::kBFloat16).rows(512, 1536).cols(28672, 32768).cols_multiple(128),
      prefer(kBwd)
          .bf16_to(DType::kBFloat16)
          .reserved(true)
          .rows(2047, kAnySize)
          .cols(6656, 8192)
          .cols_multiple(128),
      prefer(kBwd)
          .bf16_to(DType::kBFloat16)
          .reserved(true)
          .rows(4096, kAnySize)
          .cols(4096, 8192)
          .cols_multiple(128),
      // The native RMSNorm kernel needs complete four-row tiles for this width.
      avoid(kBwd)
          .only(NVTE_Norm_Type::RMSNorm)
          .bf16_to(DType::kBFloat16)
          .rows(8192, kAnySize)
          .rows_multiple(4)
          .cols(1024, 1024),
      prefer(kBwd).bf16_to(DType::kBFloat16).reserved(true).rows(16383, kAnySize).cols(1024, 1024),
      avoid(kBwdAdd).bf16_to(DType::kBFloat16).reserved(false).rows(127, 256).cols(8192, 8192),
      prefer(kBwdAdd).bf16_to(DType::kBFloat16).reserved(true).rows(127, 256).cols(8192, 8192),
  };
  static const std::vector<Table> t = {
      {90,
       90,
       cutedsl_rules({
           prefer(kBwd).only(LN).rows(129, kAnySize).cols(65537, kAnySize),
           avoid(kFwd).only(kHP).rows(1024, kAnySize).cols(0, 1024),
           avoid(kFwd).only(kHP).rows(0, 128).cols(28673, kAnySize),
           avoid(kFwd).only(kHP).cols(98305, kAnySize),
           avoid(kFwd).only(kHPAmax | kFP8Delayed | kFP8Current).rows(4096, kAnySize).cols(0, 1024),
           avoid(kFwd).only(kFP8Delayed).rows(1024, kAnySize).cols(32768, kAnySize),
           avoid(kBwd).rows(0, 128),
           avoid(kBwd).rows(129, 1024).cols(2560, kAnySize),
           avoid(kBwdAdd).rows(0, 128).cols(0, 8192),
           avoid(kBwdAdd).rows(0, 128).cols(65536, kAnySize),
       }),
       {
           avoid(kBwd).cols_not_multiple(128),
           avoid(kBwdAdd).cols_not_multiple(128),
           avoid(kBwd).only(LN).cols(65537, kAnySize),
           avoid(kBwdAdd).rows(129, kAnySize).cols(0, 4096),
           avoid(kBwdAdd).cols(9216, kAnySize),
           avoid(kBwd).rows(512, kAnySize).cols(769, 1024),
           avoid(kFwd).only(kHPAmax).cols(0, 4096),
           avoid(kFwd).only(kFP8Delayed).rows(0, 1024).cols(0, 1024),
           avoid(kFwd).only(kFP8Delayed).rows(0, 16384).cols(0, 512),
           avoid(kFwd).only(kHP).rows(65, 1024).cols(0, 1024),
       }},
      {100,
       107,
       cutedsl_rules(
           {
               prefer(kFwd).only(kHP).cols_not_multiple(128).cols(2560, kAnySize),
               // Prefer CuTeDSL for narrow BF16 rows when it is within 3% of the fastest backend.
               prefer(kFwd)
                   .only(kHP)
                   .bf16_to(DType::kBFloat16)
                   .rows(4096, kAnySize)
                   .cols(256, 1024)
                   .cols_multiple(128)
                   .sm_archs(100, 100),
               prefer(kFwd)
                   .only(kFP8Current)
                   .bf16_to(DType::kFloat8E4M3)
                   .reserved(false)
                   .rows(4096, kAnySize)
                   .cols(256, 1024)
                   .sm_archs(100, 100),
               avoid(kFwd).only(kHP).rows(768, kAnySize).cols(0, 1023),
               avoid(kFwd).only(kHP).rows(8192, kAnySize).cols(0, 2047),
               prefer(kFwd)
                   .only(kHP)
                   .blackwell_bf16(DType::kBFloat16)
                   .cols(28673, kAnySize)
                   .cols_not_multiple(256),
               avoid(kFwd).only(kHP).cols(28673, kAnySize),
               avoid(kFwd)
                   .only(kHP)
                   .blackwell_bf16(DType::kBFloat16)
                   .cols_multiple(256)
                   .rows(1024, 1279)
                   .cols(8192, 16384),
               avoid(kFwd)
                   .only(kHP)
                   .fp32(false)
                   .cols_multiple(256)
                   .rows(1280, 3072)
                   .cols(8192, 16384)
                   .sm_archs(100, 100),
               avoid(kFwd)
                   .only(kFP8Delayed)
                   .fp32(false)
                   .cols_multiple(1024)
                   .rows(512, kAnySize)
                   .cols(65536, kAnySize)
                   .sm_archs(100, 100),
               avoid(kFwd)
                   .only(kFP8Delayed)
                   .blackwell_bf16(DType::kFloat8E4M3)
                   .reserved(false)
                   .cols_multiple(512)
                   .rows(2048, kAnySize)
                   .cols(14848, 19456),
               avoid(kFwd)
                   .only(kFP8Delayed)
                   .fp32(false)
                   .rows(2048, kAnySize)
                   .cols(16384, 16384)
                   .sm_archs(100, 100),
               avoid(kFwd)
                   .only(kFP8Delayed)
                   .fp32(false)
                   .rows(1024, kAnySize)
                   .cols(32768, 32768)
                   .sm_archs(100, 100),
               avoid(kFwd)
                   .only(kFP8Delayed)
                   .fp32(false)
                   .cols_multiple(1024)
                   .rows(4096, kAnySize)
                   .cols(8192, 16384)
                   .sm_archs(100, 100),
               avoid(kFwd)
                   .only(kHPAmax | kFP8Delayed | kFP8Current | kNVFP4)
                   .rows(4096, kAnySize)
                   .cols(0, 1024),
               avoid(kFwd).only(kMXFP8Row).rows(16384, kAnySize).cols(0, 1024),
               prefer(kFwd).only(kMXFP8Col).swizzled_scales(true).rows(0, 127).cols(0, 8192),
               avoid(kFwd).only(kMXFP8Col).rows(0, 511),
               prefer(kBwd).rows(768, 2047).cols(0, 2047),
               avoid(kBwd).rows(0, 2047),
               avoid(kBwdAdd).rows(0, 128).cols(0, 8192),
           },
           rubin_rules),
       {
           avoid(kBwd)
               .only(NVTE_Norm_Type::RMSNorm)
               .bf16_to(DType::kBFloat16)
               .rows(8192, kAnySize)
               .rows_multiple(4)
               .cols(1024, 1024)
               .rubin(),
           avoid(kBwd).cols_not_multiple(128),
           avoid(kBwdAdd).cols_not_multiple(128),
           avoid(kFwd).only(kHPAmax).cols(0, 4096),
           avoid(kFwd).only(kFP8Delayed).rows(0, 16384).cols(0, 1024),
           avoid(kFwd).only(kMXFP8Col).swizzled_scales(false).rows(512, kAnySize),
       }},
  };
  return t;
}

const Table *table_of(int arch) {
  for (const Table &t : tables()) {
    if (t.min_sm_arch <= arch && arch <= t.max_sm_arch) return &t;
  }
  return nullptr;
}

bool decide(const std::vector<Rule> &rules, const NormCase &c, int arch) {
  for (const Rule &r : rules) {
    if (r.matches(c, arch)) return r.preferred;
  }
  return true;
}

bool prefer_blackwell_bf16(const NormCase &c, int arch) {
  if (arch != 100 || c.itype != DType::kBFloat16 || c.wtype != DType::kBFloat16 ||
      c.otype != DType::kBFloat16) {
    return false;
  }
  if (c.stage == kBwd) {
    if (!c.reserved_sms) return c.rows >= 512 && c.cols >= 28672;
    return c.cols >= 20480 || (c.rows >= 512 && c.cols >= (c.rows >= 2048 ? 256 : 512));
  }
  if (!c.reserved_sms || c.stage != kFwd || c.format != NormFwdFormat::kHighPrecision) {
    return false;
  }

  // cuDNN can select a slower forward kernel for partial row groups.
  const size_t row_alignment = c.cols <= 1024 ? 4 : 2;
  if (c.rows >= 512 && c.rows % row_alignment != 0 && c.cols >= 512 && c.cols <= 8192) {
    return true;
  }
  if (c.rows >= 128 && c.rows <= 2048 && c.cols >= 1024 && c.cols <= 8192) {
    return c.rows < 1024 || c.cols <= 3584 || c.cols >= 5120;
  }
  if (c.rows < 8192 || c.cols < 4096) return false;
  return (c.cols <= 6144 && (c.rows < 16384 || c.cols >= 5120)) ||
         (c.cols >= 7680 && c.cols <= 16384);
}

bool cutedsl_preferred(const NormCase &c) {
  // The fused quantized kernels require vectors of eight elements. High-precision output
  // can use scalar accesses at any width.
  if (c.stage == kFwd && c.cols % 8 != 0) {
    return c.format == NormFwdFormat::kHighPrecision ||
           c.format == NormFwdFormat::kHighPrecisionAmax;
  }
  const int arch = norm_tuning_arch();
  const bool bf16_to_e4m3 = c.stage == kFwd && !c.zero_centered_gamma &&
                            c.itype == DType::kBFloat16 && c.wtype == DType::kBFloat16 &&
                            c.otype == DType::kFloat8E4M3;
  if (arch == 107 && bf16_to_e4m3 && c.format == NormFwdFormat::kMXFP8Columnwise && c.rowwise &&
      c.stats && !c.reserved_sms && c.rows < 512 &&
      (c.cols <= 8192 || use_split_mxfp8_shape(c.rows, c.cols))) {
    return true;
  }
  if (arch == 100 && bf16_to_e4m3) {
    if (c.format == NormFwdFormat::kMXFP8Columnwise && !c.swizzled && c.stats) return true;
    if (c.format == NormFwdFormat::kMXFP8Rowwise && c.rows >= 8192 && c.cols >= 256 &&
        c.cols <= 1024 && c.rows % 128 == 0 && c.cols % 128 == 0) {
      // For rowwise MXFP8, cuDNN can only produce compact scales without statistics.
      const bool compact_inference = !c.stats && !c.swizzled;
      if (!c.reserved_sms && c.cols <= 768) return false;
      if (!compact_inference && c.cols >= 384) return true;
      if (c.reserved_sms && c.cols > 768) return true;
    }
  }
  const Table *t = table_of(arch);
  return t == nullptr || decide(t->cutedsl, c, arch) ||
         (!c.zero_centered_gamma && prefer_blackwell_bf16(c, arch));
}

bool cudnn_preferred(const NormCase &c) {
  const int arch = norm_tuning_arch();
  const Table *t = table_of(arch);
  return t != nullptr && decide(t->cudnn, c, arch);
}

}  // namespace

NormFwdFormat norm_fwd_format(const Tensor &z) {
  if (is_mxfp8_scaling(z.scaling_mode)) {
    return z.has_columnwise_data() ? NormFwdFormat::kMXFP8Columnwise : NormFwdFormat::kMXFP8Rowwise;
  }
  if (is_nvfp4_scaling(z.scaling_mode)) return NormFwdFormat::kNVFP4;
  if (is_fp8_block_scaling(z.scaling_mode)) return NormFwdFormat::kFP8Block;
  if (is_fp8_dtype(z.data.dtype)) {
    return is_fp8_current_scaling(z) ? NormFwdFormat::kFP8Current : NormFwdFormat::kFP8Delayed;
  }
  return z.amax.dptr != nullptr ? NormFwdFormat::kHighPrecisionAmax : NormFwdFormat::kHighPrecision;
}

namespace {

template <typename Available>
std::vector<NormRoute> filter(std::initializer_list<NormRoute> order, Available &&available) {
  std::vector<NormRoute> routes;
  for (const NormRoute r : order) {
    if (available(r)) routes.push_back(r);
  }
  return routes;
}

bool reserves_sms(int multiprocessorCount) {
  return multiprocessorCount > 0 && multiprocessorCount < cuda::sm_count();
}

// Prefer backends that add one in the weight dtype when zero-centered gamma requires it.
std::vector<NormRoute> te_kernels_last(std::vector<NormRoute> routes, bool zero_centered_gamma) {
  if (zero_centered_gamma && use_zero_centered_gamma_in_weight_dtype()) {
    std::stable_partition(routes.begin(), routes.end(), [](NormRoute r) {
      return r != NormRoute::kTe && r != NormRoute::kTeMXFP8;
    });
  }
  return routes;
}

}  // namespace

std::vector<NormRoute> norm_fwd_routes(NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma,
                                       const Tensor &z, bool stats, bool zero_centered_gamma,
                                       int multiprocessorCount, NVTEQuantizationConfig config) {
  if (norm_fwd_config_forces_temporary(z, config)) {
    return {NormRoute::kTemporary};
  }
  const auto [rows, cols] = x.flat_2d_dims();
  const NormFwdFormat format = norm_fwd_format(z);
  const bool mxfp8 =
      format == NormFwdFormat::kMXFP8Rowwise || format == NormFwdFormat::kMXFP8Columnwise;
  const bool high_precision =
      format == NormFwdFormat::kHighPrecision || format == NormFwdFormat::kHighPrecisionAmax;
  const CudnnNormMode mode = cudnn_norm_fwd_mode();

  // cuDNN writes compact MXFP8 scales and ignores their declared strides. TE's padded scale
  // strides match cuDNN's only for whole 128-column tiles. The graph also needs whole
  // 128-row tiles and supports training statistics only with column-wise data, inference
  // only with row-wise data alone.
  const bool cudnn_mxfp8 = mxfp8 && !z.with_gemm_swizzled_scales && z.has_data() &&
                           rows % 128 == 0 && cols % 128 == 0 && stats == z.has_columnwise_data();
  // Plan construction filters cuDNN's exact input, weight and output dtype combinations.
  const bool cudnn_writes = high_precision || format == NormFwdFormat::kFP8Delayed || cudnn_mxfp8;
  const bool te_mxfp8 =
      norm == NVTE_Norm_Type::RMSNorm && mxfp8 && is_supported_by_te_rmsnorm_fwd_mxfp8(x, gamma, z);
  const bool te_writes = (high_precision || format == NormFwdFormat::kFP8Delayed) &&
                         te_norm_kernel_available(norm, NVTE_Norm_Stage::Forward, gamma.data.dtype,
                                                  x.data.dtype, z.data.dtype);
  const bool cutedsl = cutedsl_backend_enabled();
  const auto available = [&](NormRoute r) {
    switch (r) {
      case NormRoute::kCuTeDSL:
        return cutedsl;
      case NormRoute::kCudnn:
        // With cuDNN disabled, only the MXFP8 outputs that no single kernel of Transformer
        // Engine writes.
        return cudnn_writes && (mode != CudnnNormMode::kDisabled || (mxfp8 && !te_mxfp8));
      case NormRoute::kTeMXFP8:
        return te_mxfp8;
      case NormRoute::kTe:
        return te_writes;
      case NormRoute::kTemporary:
        return !high_precision;
    }
    return false;
  };

  using R = NormRoute;
  std::vector<NormRoute> routes;
  if (mode == CudnnNormMode::kForced) {
    routes = filter({R::kCudnn, R::kTeMXFP8, R::kTemporary, R::kTe, R::kCuTeDSL}, available);
  } else if (norm == NVTE_Norm_Type::LayerNorm) {
    // Some cuDNN LayerNorm plans lose the variance of nearly constant rows.
    routes = filter({R::kCuTeDSL, R::kTe, R::kTemporary}, available);
  } else if (mode == CudnnNormMode::kDisabled) {
    return filter({R::kCuTeDSL, R::kTeMXFP8, R::kTe, R::kCudnn, R::kTemporary}, available);
  } else {
    const NormCase c{norm,
                     NVTE_Norm_Stage::Forward,
                     format,
                     z.with_gemm_swizzled_scales,
                     rows,
                     cols,
                     x.data.dtype,
                     gamma.data.dtype,
                     reserves_sms(multiprocessorCount),
                     z.data.dtype,
                     zero_centered_gamma,
                     stats,
                     z.has_data()};
    const bool cutedsl_first = !cutedsl || cutedsl_preferred(c) ||
                               bf16_fwd_variant(norm, x, gamma, z, multiprocessorCount,
                                                zero_centered_gamma) != NormFwdVariant::kDefault;
    if (cudnn_preferred(c)) {
      routes =
          cutedsl_first
              ? filter({R::kCuTeDSL, R::kCudnn, R::kTeMXFP8, R::kTe, R::kTemporary}, available)
              : filter({R::kCudnn, R::kTeMXFP8, R::kTe, R::kTemporary, R::kCuTeDSL}, available);
    } else {
      routes =
          cutedsl_first
              ? filter({R::kCuTeDSL, R::kTeMXFP8, R::kTe, R::kCudnn, R::kTemporary}, available)
              : filter({R::kTeMXFP8, R::kTe, R::kCudnn, R::kTemporary, R::kCuTeDSL}, available);
    }
  }
  return te_kernels_last(std::move(routes),
                         zero_centered_gamma && gamma.data.dtype != DType::kFloat32);
}

// Backend selection and the compilation key use the same shape and SM-margin rules.
NormFwdVariant bf16_fwd_variant(NVTE_Norm_Type norm, const Tensor &x, const Tensor &gamma,
                                const Tensor &z, int available_sms, bool zero_centered_gamma) {
  using V = NormFwdVariant;
  if (x.data.dtype != DType::kBFloat16 || gamma.data.dtype != DType::kBFloat16 ||
      z.scaling_mode != NVTE_DELAYED_TENSOR_SCALING || !z.has_data() || z.has_columnwise_data() ||
      z.with_gemm_swizzled_scales || zero_centered_gamma) {
    return V::kDefault;
  }
  const auto [m, n] = x.flat_2d_dims();
  const int arch = norm_tuning_arch();
  if (z.data.dtype == DType::kBFloat16) {
    if ((arch != 100 && arch != 107) || !reserves_sms(available_sms) || z.amax.dptr != nullptr ||
        n % 128 != 0) {
      return V::kDefault;
    }
    if (m >= 1 && m <= 128 && n >= 1280 && n <= 7808) return V::kEightWarpRow;
    if (m >= 4095 && m <= 17309 && n >= 256 && n <= 1024) return V::kIndependentWarpRows;
    return V::kDefault;
  }
  if ((arch != 100 && arch != 107) || z.data.dtype != DType::kFloat8E4M3 ||
      z.scale.dptr == nullptr || z.scale_inv.dptr == nullptr || z.amax.dptr == nullptr ||
      reserves_sms(available_sms)) {
    return V::kDefault;
  }
  if (m == 0 || m > 8193 || n < 49152 || n > 196608 || n % 8192 != 0) {
    return V::kDefault;
  }
  if (arch == 107) {
    if (norm == NVTE_Norm_Type::RMSNorm && m <= 256) {
      if (n == 65536) return V::kPrefetch8;
      if (n == 98304) return V::kVector8;
    }
    return V::kDefault;
  }
  if (norm == NVTE_Norm_Type::LayerNorm) {
    if (n == 90112) return V::kVector4;
    if (n == 81920 || n == 98304 || ((n == 65536 || n == 131072) && m <= 257)) {
      return V::kVector8;
    }
    return V::kDefault;
  }
  // Eight warps, eight BF16 elements per lane. TMA double-buffers x and stages one gamma
  // tile. Allow 1 KiB for reduction scratch, barriers, and padding.
  constexpr size_t kColumnsPerCtaIteration = 8 * 32 * 8;
  constexpr size_t kWorkThreshold = 32 * 1024 * 1024;
  const size_t elements = m * n;
  if (n <= 65536 && elements > 64 * 1024 * 1024) return V::kDefault;
  const bool full_eight_cta_tiles = n % (8 * kColumnsPerCtaIteration) == 0;
  const auto tma_fits = [n](int ctas) { return 6 * (n / ctas) + 1024 < 227 * 1024; };
  if (elements >= kWorkThreshold) {
    if (tma_fits(4)) return V::kTma4;
    if (full_eight_cta_tiles && tma_fits(8)) return V::kTma8;
  }
  if (elements > kWorkThreshold) return V::kDefault;
  const bool use_eight_ctas = m <= 513 && full_eight_cta_tiles;
  if (use_eight_ctas && (n == 65536 || n == 131072)) return V::kPrefetch8;
  return use_eight_ctas ? V::kVector8 : V::kVector4;
}

NormBwdVariant norm_bwd_variant(NVTE_Norm_Type norm, NVTE_Norm_Stage stage, const Tensor &x,
                                const Tensor &gamma, const Tensor &dz, int multiprocessorCount,
                                bool aligned, bool zero_centered_gamma) {
  using V = NormBwdVariant;
  const auto [rows, cols] = x.flat_2d_dims();
  constexpr size_t min_cols = 49152;
  constexpr size_t max_cols = 196608;
  if (norm != NVTE_Norm_Type::LayerNorm || stage != NVTE_Norm_Stage::Backward || !aligned ||
      x.data.dtype != DType::kBFloat16 || gamma.data.dtype != DType::kBFloat16 ||
      dz.data.dtype != DType::kBFloat16 || cols % 8 != 0 || cols < min_cols || cols > max_cols ||
      rows == 0) {
    return V::kDefault;
  }

  const int arch = norm_tuning_arch();
  if (reserves_sms(multiprocessorCount)) {
    return arch == 100 && !zero_centered_gamma ? V::kResident : V::kDefault;
  }
  if (arch == 107) {
    return !zero_centered_gamma && rows > 64 && rows <= 256 && cols <= 65536 ? V::kTwoGrid
                                                                             : V::kDefault;
  }
  if (arch != 100) return V::kDefault;

  // Very short batches can compute the input and weight gradients in independent clusters
  // of the same launch. The weight reduction becomes more expensive as rows or columns grow.
  if (rows <= 7 || (cols <= 65536 && rows <= 64)) {
    return V::kSplitGradients;
  }
  if (rows <= 256 || (cols >= 147456 && rows <= 8193) || (cols == max_cols && rows <= 12289)) {
    return V::kTwoGrid;
  }
  // At medium widths with many rows, retain the persistent kernel and cap its grid to one
  // wave of clusters. This avoids writing and rereading the extra weight-gradient partials.
  if (cols <= 131072 && rows <= 8193) {
    return V::kResident;
  }
  return V::kDefault;
}

std::vector<NormRoute> norm_bwd_routes(NVTE_Norm_Type norm, NVTE_Norm_Stage stage, const Tensor &x,
                                       const Tensor &gamma, const Tensor &dz, const Tensor *add,
                                       bool zero_centered_gamma, int multiprocessorCount,
                                       NormBwdVariant variant) {
  const auto [rows, cols] = x.flat_2d_dims();
  const DType itype = x.data.dtype, wtype = gamma.data.dtype;
  const DType dztype = dz.data.dtype;
  const bool weight_typed_grads = dztype == wtype && (add == nullptr || add->data.dtype == wtype);
  const CudnnNormMode mode = cudnn_norm_bwd_mode();
  // cuDNN's backward graphs use one type throughout.
  const bool cudnn = itype == wtype && weight_typed_grads;
  // Transformer Engine's kernels add 1 to zero-centered gamma in FP32, and its backward with the
  // addition rejects the weight type (see rmsnorm_bwd_add).
  const bool te = weight_typed_grads &&
                  te_norm_kernel_available(norm, stage, wtype, itype, dztype) &&
                  !(stage == NVTE_Norm_Stage::BackwardAdd && zero_centered_gamma &&
                    wtype != DType::kFloat32 && use_zero_centered_gamma_in_weight_dtype());
  const bool cutedsl = cutedsl_backend_enabled();
  const auto available = [&](NormRoute r) {
    switch (r) {
      case NormRoute::kCuTeDSL:
        return cutedsl;
      case NormRoute::kCudnn:
        return cudnn && mode != CudnnNormMode::kDisabled;
      case NormRoute::kTe:
        return te;
      default:
        return false;
    }
  };
  using R = NormRoute;
  if (mode == CudnnNormMode::kDisabled) {
    return filter({R::kCuTeDSL, R::kTe}, available);
  }
  std::vector<NormRoute> routes;
  if (mode == CudnnNormMode::kForced) {
    routes = filter({R::kCudnn, R::kTe, R::kCuTeDSL}, available);
  } else {
    const NormCase c{norm,
                     stage,
                     NormFwdFormat::kHighPrecision,
                     false,
                     rows,
                     cols,
                     itype,
                     wtype,
                     reserves_sms(multiprocessorCount),
                     dztype,
                     zero_centered_gamma};
    if (cutedsl && (variant != NormBwdVariant::kDefault || cutedsl_preferred(c))) {
      routes = filter({R::kCuTeDSL, R::kTe, R::kCudnn}, available);
    } else if (cudnn_preferred(c)) {
      routes = filter({R::kCudnn, R::kTe, R::kCuTeDSL}, available);
    } else {
      routes = filter({R::kTe, R::kCudnn, R::kCuTeDSL}, available);
    }
  }
  return te_kernels_last(std::move(routes), zero_centered_gamma && wtype != DType::kFloat32);
}

}  // namespace normalization
}  // namespace transformer_engine
