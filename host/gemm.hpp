// GEMM descriptor: C = A x B with MXINT8 inputs and packed FP24 output.
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace acx {

// One job, laid out exactly as the engine reads it from memory. A queue is an array of these
// at a 64-byte-aligned DDR4 offset. b_base is a GDDR6 address, the others are DDR4 offsets.
struct alignas(64) gemm_descriptor {
  uint32_t kernel = 1;  // Tells kernels apart. Zeroed memory is never a valid descriptor.
  uint32_t decode = 0;  // 1 reuses A across columns, 0 reuses B across rows.
  uint32_t m = 0, n = 0, k = 0;
  uint32_t reserved = 0;
  uint64_t a_base = 0, b_base = 0, sa_base = 0, sb_base = 0, c_base = 0;
};

static_assert(std::endian::native == std::endian::little);
static_assert(std::is_trivially_copyable_v<gemm_descriptor>);
static_assert(std::is_standard_layout_v<gemm_descriptor>);
static_assert(sizeof(gemm_descriptor) == 64);
static_assert(offsetof(gemm_descriptor, m) == 0x08);
static_assert(offsetof(gemm_descriptor, a_base) == 0x18);
static_assert(offsetof(gemm_descriptor, c_base) == 0x38);

// Partitions a job into at most `engines` descriptors with 32-byte-aligned bases.
inline std::vector<gemm_descriptor> split(const gemm_descriptor& job, unsigned engines) {
  if (job.m == 0 || job.n == 0 || job.k == 0) {
    throw std::invalid_argument("m, n and k must be positive");
  }
  if (engines == 0) throw std::invalid_argument("engines must be positive");
  const uint64_t data_stride = (uint64_t{job.k} + 31) / 32 * 32;
  const uint64_t scale_stride = (uint64_t{job.k} + 1023) / 1024 * 32;
  // Only a single row can split on columns, because C rows are contiguous.
  const bool columns = job.m == 1;
  const uint64_t length = columns ? job.n : job.m;
  // The fewest rows or columns that keep every c_base 32-byte aligned.
  const uint64_t unit = columns ? 32 : 32 / std::gcd(job.n, 32u);
  const uint64_t groups = (length + unit - 1) / unit;
  const uint64_t active = std::min<uint64_t>(engines, groups);
  std::vector<gemm_descriptor> parts;
  for (uint64_t i = 0; i < active; ++i) {
    const uint64_t lo = i * groups / active * unit;
    const uint64_t hi = std::min(length, (i + 1) * groups / active * unit);
    gemm_descriptor part = job;
    if (columns) {
      part.n = static_cast<uint32_t>(hi - lo);
      part.b_base += lo * data_stride;
      part.sb_base += lo * scale_stride;
      part.c_base += lo * 3;
    } else {
      part.m = static_cast<uint32_t>(hi - lo);
      part.a_base += lo * data_stride;
      part.sa_base += lo * scale_stride;
      part.c_base += lo * job.n * 3;
    }
    parts.push_back(part);
  }
  return parts;
}

}  // namespace acx
