#include "software.hpp"

#include <sys/mman.h>

#include <bit>
#include <cerrno>
#include <cmath>
#include <limits>
#include <system_error>

namespace acx {
namespace {

constexpr int NAN_SCALE = 0xFF;
constexpr uint32_t NAN_WORD = 0x7FC000;

std::shared_ptr<uint8_t> reserve(size_t size) {
  void* data = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (data == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap");
  return {static_cast<uint8_t*>(data), [size](uint8_t* mapped) { munmap(mapped, size); }};
}

// Rounds to 16 significant bits, nearest even, with FP24's range and flush to +0.
double round_fp24(double x) {
  if (!std::isfinite(x)) return x;
  int exponent;
  const double fraction = std::frexp(x, &exponent);
  const double y = std::ldexp(std::nearbyint(std::ldexp(fraction, 16)), exponent - 16);
  if (std::fabs(y) < 0x1p-126) return 0.0;
  if (std::fabs(y) >= 0x1p128) return std::copysign(std::numeric_limits<double>::infinity(), y);
  return y;
}

uint32_t pack_fp24(double x) {
  return std::isnan(x) ? NAN_WORD : std::bit_cast<uint32_t>(static_cast<float>(x)) >> 8;
}

double scaled_dot(const uint8_t* a, const uint8_t* b, int sa, int sb) {
  if (sa == NAN_SCALE || sb == NAN_SCALE) return std::numeric_limits<double>::quiet_NaN();
  int sum = 0;
  for (int i = 0; i < 32; ++i) sum += static_cast<int8_t>(a[i]) * static_cast<int8_t>(b[i]);
  return round_fp24(std::ldexp(sum, sa + sb - 266));
}

void compute(const software_memory& card, const gemm_command& job) {
  const uint64_t blocks = (uint64_t{job.k} + 31) / 32;
  const uint64_t scale_stride = (blocks + 31) / 32 * 32;
  uint8_t* out = card.at(memory::ddr4, job.c_base);
  for (uint64_t row = 0; row < job.m; ++row) {
    const uint8_t* a = card.at(memory::ddr4, job.a_base + row * blocks * 32);
    const uint8_t* sa = card.at(memory::ddr4, job.sa_base + row * scale_stride);
    for (uint64_t column = 0; column < job.n; ++column) {
      const uint8_t* b = card.at(memory::gddr6, job.b_base + column * blocks * 32);
      const uint8_t* sb = card.at(memory::ddr4, job.sb_base + column * scale_stride);
      double sum = 0;
      for (uint64_t t = 0; t < blocks; ++t) {
        sum = round_fp24(sum + scaled_dot(a + t * 32, b + t * 32, sa[t], sb[t]));
      }
      const uint32_t word = pack_fp24(sum);
      for (int shift = 0; shift < 24; shift += 8) *out++ = static_cast<uint8_t>(word >> shift);
    }
  }
}

}  // namespace

software_memory reserve_memory() {
  return {reserve(capacity(memory::ddr4)), reserve(capacity(memory::gddr6))};
}

void compute(const software_memory& card, std::span<const gemm_command> commands) {
  for (const gemm_command& job : commands) compute(card, job);
}

}  // namespace acx
