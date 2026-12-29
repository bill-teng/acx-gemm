// GEMM descriptor: C = A x B with MXINT8 inputs, and packed FP24 or MXINT8 output.
#pragma once

#include <cstdint>

namespace acx {

// One job, laid out exactly as the engine reads it from memory. A queue is an array of these
// at a 64-byte-aligned DDR4 offset. b_base and sb_base are offsets in every GDDR6 channel, the
// others are DDR4 offsets. README.md says which channel holds which columns of B.
struct alignas(64) gemm_descriptor {
  uint32_t kernel = 1;  // Tells kernels apart. Zeroed memory is never a valid descriptor.
  uint32_t decode = 0;  // 0 or 1. The engine runs both the same way.
  uint32_t m = 0, n = 0, k = 0;
  // 0: C is packed FP24. 1: C is MXINT8, laid out as A with K = n. Its m x ceil(n / 32) blocks
  // of 32 bytes are at c_base, and their scales follow them, 32 * ceil(n / 1024) bytes per row.
  uint32_t output = 0;
  uint64_t a_base = 0, b_base = 0, sa_base = 0, sb_base = 0, c_base = 0;
};

}  // namespace acx
