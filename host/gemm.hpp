// GEMM kernel: C = A x B with MXINT8 inputs and packed FP24 output.
#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "acx.hpp"

namespace acx {

// One engine's start descriptor. b_base is a GDDR6 offset, the others are DDR4 offsets.
struct gemm_command {
  uint32_t m, n, k;
  uint64_t a_base = 0, b_base = 0, sa_base = 0, sb_base = 0, c_base = 0;

  // A single row reuses A across columns. More rows reuse B across rows.
  bool decode() const { return m == 1; }
};

struct gemm_operands {
  region a, sa, b, sb, c;
};

// Checks the operands' sizes and memories against the shape and returns the whole job.
gemm_command plan(const gemm_operands& at, uint32_t m, uint32_t n, uint32_t k);

// Partitions a job into at most `engines` commands with 32-byte-aligned bases.
std::vector<gemm_command> split(const gemm_command& job, unsigned engines);

template <class Driver>
class gemm {
 public:
  // `engines` is the number of GEMM engines in the bitstream.
  explicit gemm(device<Driver> target, unsigned engines = 32)
      : device_(std::move(target)), engines_(engines) {
    if (engines < 1 || engines > 32) throw std::invalid_argument("engines must be 1..32");
  }

  // Starts a job. b must be in GDDR6 and the others in DDR4. Each buffer must have exactly
  // the size that the README's layout table gives for m, n and k.
  [[nodiscard]] run operator()(const bo<Driver>& a, const bo<Driver>& sa, const bo<Driver>& b,
                               const bo<Driver>& sb, const bo<Driver>& c, uint32_t m, uint32_t n,
                               uint32_t k) const {
    const gemm_command job =
        plan({a.region(), sa.region(), b.region(), sb.region(), c.region()}, m, n, k);
    if (c == a || c == sa || c == sb) throw std::invalid_argument("c must not be an input buffer");
    return device_.start({a, sa, b, sb, c}, [commands = split(job, engines_)](auto& driver) {
      driver.execute(std::span<const gemm_command>(commands));
    });
  }

 private:
  device<Driver> device_;
  unsigned engines_;
};

}  // namespace acx
