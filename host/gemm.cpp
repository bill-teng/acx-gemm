#include "gemm.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "shell.hpp"

namespace acx {
namespace {

uint64_t data_stride(uint32_t k) { return (uint64_t{k} + 31) / 32 * 32; }
uint64_t scale_stride(uint32_t k) { return (uint64_t{k} + 1023) / 1024 * 32; }

// Returns the offset of a buffer of rows * stride bytes in the given memory.
uint64_t base(const char* name, const bo& buffer, memory where, uint64_t rows, uint64_t stride) {
  const auto fail = [&](const std::string& problem) {
    throw std::invalid_argument(std::string(name) + " " + problem);
  };
  if (buffer.where() != where) fail("is in the wrong memory");
  // Divide, because rows * stride can exceed 64 bits.
  if (buffer.size() % stride != 0 || buffer.size() / stride != rows) {
    fail("needs " + std::to_string(rows) + " x " + std::to_string(stride) + " bytes, has " +
         std::to_string(buffer.size()));
  }
  return buffer.offset();
}

}  // namespace

std::vector<gemm::command> gemm::command::split(unsigned engines) const {
  // Only a single row can split on columns, because C rows are contiguous.
  const bool columns = m == 1;
  const uint64_t length = columns ? n : m;
  // The fewest rows or columns that keep every c_base 32-byte aligned.
  const uint64_t unit = columns ? 32 : 32 / std::gcd(n, 32u);
  const uint64_t groups = (length + unit - 1) / unit;
  const uint64_t active = std::min<uint64_t>(engines, groups);
  std::vector<command> parts;
  for (uint64_t i = 0; i < active; ++i) {
    const uint64_t lo = i * groups / active * unit;
    const uint64_t hi = std::min(length, (i + 1) * groups / active * unit);
    command part = *this;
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

gemm::gemm(device target, unsigned engines) : device_(std::move(target)), engines_(engines) {
  if (engines < 1 || engines > 32) throw std::invalid_argument("engines must be 1..32");
}

run gemm::operator()(const bo& a, const bo& sa, const bo& b, const bo& sb, const bo& c, uint32_t m,
                     uint32_t n, uint32_t k) const {
  if (m == 0 || n == 0 || k == 0) throw std::invalid_argument("m, n and k must be positive");
  const command job{
      .m = m,
      .n = n,
      .k = k,
      .a_base = base("a", a, memory::ddr4, m, data_stride(k)),
      .b_base = base("b", b, memory::gddr6, n, data_stride(k)),
      .sa_base = base("sa", sa, memory::ddr4, m, scale_stride(k)),
      .sb_base = base("sb", sb, memory::ddr4, n, scale_stride(k)),
      .c_base = base("c", c, memory::ddr4, m, uint64_t{n} * 3),
  };
  if (c == a || c == sa || c == sb) throw std::invalid_argument("c must not be an input buffer");
  return device_.start({a, sa, b, sb, c}, [commands = job.split(engines_)](shell& board) {
    board.execute(commands);
  });
}

}  // namespace acx
