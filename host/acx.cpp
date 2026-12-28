#include "acx.hpp"

namespace acx {

std::shared_ptr<const region> allocator::allocate(memory where, size_t size) const {
  constexpr uint64_t LINE = 64;  // One DDR4 beat. GEMM needs 32-byte alignment.
  if (size == 0 || size > capacity(where)) throw std::invalid_argument("invalid buffer size");
  const uint64_t length = (size + LINE - 1) / LINE * LINE;
  const std::lock_guard lock(pool_->mutex);
  auto& live = pool_->live[static_cast<size_t>(where)];
  uint64_t offset = 0;
  for (const auto& [start, used] : live) {
    if (start - offset >= length) break;
    offset = start + used;
  }
  if (length > capacity(where) - offset) {
    throw std::runtime_error(where == memory::ddr4 ? "out of DDR4" : "out of GDDR6");
  }
  auto place = std::make_unique<const region>(where, offset, size);
  live.emplace(offset, length);
  return {place.release(), [pool = pool_](const region* released) {
            const std::unique_ptr<const region> freed(released);
            const std::lock_guard lock(pool->mutex);
            pool->live[static_cast<size_t>(freed->where)].erase(freed->offset);
          }};
}

}  // namespace acx
