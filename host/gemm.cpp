#include "gemm.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <string>

namespace acx {
namespace {

uint64_t data_stride(uint32_t k) { return (uint64_t{k} + 31) / 32 * 32; }
uint64_t scale_stride(uint32_t k) { return (uint64_t{k} + 1023) / 1024 * 32; }

void check_shape(uint32_t m, uint32_t n, uint32_t k) {
  if (m == 0 || n == 0 || k == 0) throw std::invalid_argument("m, n and k must be positive");
}

// Returns the offset of an operand of rows * stride bytes in the given memory.
uint64_t base(const char* name, const region& at, memory where, uint64_t rows, uint64_t stride) {
  const auto fail = [&](const std::string& problem) {
    throw std::invalid_argument(std::string(name) + " " + problem);
  };
  if (at.where != where) fail("is in the wrong memory");
  // Divide, because rows * stride can exceed 64 bits.
  if (at.size % stride != 0 || at.size / stride != rows) {
    fail("needs " + std::to_string(rows) + " x " + std::to_string(stride) + " bytes, has " +
         std::to_string(at.size));
  }
  return at.offset;
}

}  // namespace

gemm_command plan(const gemm_operands& at, uint32_t m, uint32_t n, uint32_t k) {
  check_shape(m, n, k);
  return {
      .m = m,
      .n = n,
      .k = k,
      .a_base = base("a", at.a, memory::ddr4, m, data_stride(k)),
      .b_base = base("b", at.b, memory::gddr6, n, data_stride(k)),
      .sa_base = base("sa", at.sa, memory::ddr4, m, scale_stride(k)),
      .sb_base = base("sb", at.sb, memory::ddr4, n, scale_stride(k)),
      .c_base = base("c", at.c, memory::ddr4, m, uint64_t{n} * 3),
  };
}

std::vector<gemm_command> split(const gemm_command& job, unsigned engines) {
  const auto [m, n, k] = std::array{job.m, job.n, job.k};
  check_shape(m, n, k);
  if (engines == 0) throw std::invalid_argument("engines must be positive");
  // Only a single row can split on columns, because C rows are contiguous.
  const bool columns = m == 1;
  const uint64_t length = columns ? n : m;
  // The fewest rows or columns that keep every c_base 32-byte aligned.
  const uint64_t unit = columns ? 32 : 32 / std::gcd(n, 32u);
  const uint64_t groups = (length + unit - 1) / unit;
  const uint64_t active = std::min<uint64_t>(engines, groups);
  std::vector<gemm_command> parts;
  for (uint64_t i = 0; i < active; ++i) {
    const uint64_t lo = i * groups / active * unit;
    const uint64_t hi = std::min(length, (i + 1) * groups / active * unit);
    gemm_command part = job;
    if (columns) {
      part.n = static_cast<uint32_t>(hi - lo);
      part.b_base += lo * data_stride(k);
      part.sb_base += lo * scale_stride(k);
      part.c_base += lo * 3;
    } else {
      part.m = static_cast<uint32_t>(hi - lo);
      part.a_base += lo * data_stride(k);
      part.sa_base += lo * scale_stride(k);
      part.c_base += lo * n * 3;
    }
    parts.push_back(part);
  }
  return parts;
}

}  // namespace acx
