#include "acx.hpp"

#include <algorithm>
#include <fstream>

namespace acx {

std::vector<std::string> enumerate_devices(const std::filesystem::path& sysfs) {
  if (!std::filesystem::exists(sysfs)) return {};
  std::vector<std::string> slots;
  for (const auto& function : std::filesystem::directory_iterator(sysfs)) {
    const auto id = [&](const char* name) {
      std::string value;
      std::ifstream(function.path() / name) >> value;
      return value;
    };
    // The FPGA. The card's management controller is a separate function, 12ba:0079.
    if (id("vendor") == "0x1b59" && id("device") == "0x0012") {
      slots.push_back(function.path().filename().string());
    }
  }
  std::ranges::sort(slots);
  return slots;
}

std::shared_ptr<const region> allocator::allocate(memory where, size_t size) const {
  constexpr uint64_t LINE = 64;  // One DDR4 beat. GEMM needs 32-byte alignment.
  if (size == 0 || size > capacity(where)) throw std::invalid_argument("invalid buffer size");
  const uint64_t length = (size + LINE - 1) / LINE * LINE;
  std::unique_lock lock(pool_->mutex);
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
  lock.unlock();  // If the next line runs out of memory, it calls the deleter, which locks.
  return {place.release(), [pool = pool_](const region* released) {
            const std::unique_ptr<const region> freed(released);
            const std::lock_guard lock(pool->mutex);
            pool->live[static_cast<size_t>(freed->where)].erase(freed->offset);
          }};
}

}  // namespace acx
