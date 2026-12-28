#include "acx.hpp"

#include <array>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "shell.hpp"

namespace acx {
namespace {

constexpr uint64_t GiB = uint64_t{1} << 30;
constexpr uint64_t LINE = 64;  // One DDR4 beat. GEMM needs 32-byte alignment.

struct bank {
  const char* name;
  uint64_t capacity;
  std::map<uint64_t, uint64_t> live = {};  // offset -> size
};

}  // namespace

struct device::impl {
  std::unique_ptr<shell> board;
  std::mutex running;  // Held while a job runs.
  std::mutex allocating;
  std::array<bank, 2> banks{{{"DDR4", 16 * GiB}, {"GDDR6", 32 * GiB}}};

  uint64_t allocate(memory where, uint64_t size) {
    const std::lock_guard lock(allocating);
    auto& [name, capacity, live] = banks[static_cast<size_t>(where)];
    uint64_t offset = 0;
    for (const auto& [start, length] : live) {
      if (start - offset >= size) break;
      offset = start + length;
    }
    if (size > capacity - offset) throw std::runtime_error(std::string("out of ") + name);
    live.emplace(offset, size);
    return offset;
  }

  void release(memory where, uint64_t offset) {
    const std::lock_guard lock(allocating);
    banks[static_cast<size_t>(where)].live.erase(offset);
  }
};

struct bo::impl {
  std::shared_ptr<device::impl> owner;
  size_t size;
  memory where;
  uint64_t offset;

  impl(std::shared_ptr<device::impl> device, size_t bytes, memory bank)
      : owner(std::move(device)), size(bytes), where(bank) {
    if (size == 0 || size > 32 * GiB) throw std::invalid_argument("invalid buffer size");
    offset = owner->allocate(where, (size + LINE - 1) / LINE * LINE);
  }
  impl(const impl&) = delete;
  impl& operator=(const impl&) = delete;
  ~impl() { owner->release(where, offset); }

  void check(size_t bytes) const {
    if (bytes != size) {
      throw std::invalid_argument("expected " + std::to_string(size) + " bytes, got " +
                                  std::to_string(bytes));
    }
  }
};

device::device() : device(software()) {}

device::device(std::unique_ptr<shell> board) {
  if (!board) throw std::invalid_argument("missing board shell");
  impl_ = std::make_shared<impl>(std::move(board));
}

run device::start(std::vector<bo> buffers, std::function<void(shell&)> job) const {
  for (const bo& buffer : buffers) {
    if (buffer.impl_->owner != impl_) {
      throw std::invalid_argument("a buffer belongs to another device");
    }
  }
  auto work = [device = impl_, buffers = std::move(buffers), job = std::move(job)]() mutable {
    // The run handle keeps this closure alive, so free the buffers here instead.
    const auto in_use = std::move(buffers);
    const std::lock_guard lock(device->running);
    job(*device->board);
  };
  return run(std::async(std::launch::async, std::move(work)).share());
}

bo::bo(const device& owner, size_t size, memory where)
    : impl_(std::make_shared<impl>(owner.impl_, size, where)) {}

size_t bo::size() const { return impl_->size; }
memory bo::where() const { return impl_->where; }
uint64_t bo::offset() const { return impl_->offset; }

void bo::write(std::span<const uint8_t> data) {
  impl_->check(data.size());
  impl_->owner->board->write(impl_->where, impl_->offset, data);
}

void bo::read(std::span<uint8_t> data) const {
  impl_->check(data.size());
  impl_->owner->board->read(impl_->where, impl_->offset, data);
}

}  // namespace acx
