// GEMM kernel: C = A x B with MXINT8 inputs and packed FP24 output.
#pragma once

#include <cstdint>
#include <vector>

#include "acx.hpp"

namespace acx {

class gemm {
 public:
  // One engine's start descriptor. b_base is a GDDR6 offset, the others are DDR4 offsets.
  struct command {
    uint32_t m, n, k;
    uint64_t a_base = 0, b_base = 0, sa_base = 0, sb_base = 0, c_base = 0;

    // A single row reuses A across columns. More rows reuse B across rows.
    bool decode() const { return m == 1; }

    // Partitions the job into at most `engines` commands with 32-byte-aligned bases.
    std::vector<command> split(unsigned engines) const;
  };

  // `engines` is the number of GEMM engines in the bitstream.
  explicit gemm(device target, unsigned engines = 32);

  // Starts a job. b must be in GDDR6 and the others in DDR4. Each buffer must have exactly
  // the size that the README's layout table gives for m, n and k.
  [[nodiscard]] run operator()(const bo& a, const bo& sa, const bo& b, const bo& sb, const bo& c,
                               uint32_t m, uint32_t n, uint32_t k) const;

 private:
  device device_;
  unsigned engines_;
};

}  // namespace acx
