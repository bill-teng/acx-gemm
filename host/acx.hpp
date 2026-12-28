// Host runtime for VP815 kernels, modeled on XRT's native C++ API.
// Each kernel has its own header, such as gemm.hpp.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace acx {

enum class memory : uint8_t { ddr4, gddr6 };

constexpr uint64_t capacity(memory where) {
  return uint64_t{where == memory::ddr4 ? 16u : 32u} << 30;
}

// A buffer's place in device memory. The offset is in bytes from the start of `where`.
struct region {
  memory where;
  uint64_t offset;
  size_t size;
};

// Lists the PCIe slots that hold a VP815, such as "0000:03:00.0", in order. It reads Linux
// sysfs, so the list is empty on other systems.
std::vector<std::string> enumerate_devices(
    const std::filesystem::path& sysfs = "/sys/bus/pci/devices");

// How the runtime reaches a card, as three callables. Transfers may overlap execute, but
// only on buffers that no running job uses.
template <class Write, class Read, class Execute>
struct board {
  Write write;  // (memory, uint64_t offset, std::span<const uint8_t>)
  Read read;    // (memory, uint64_t offset, std::span<uint8_t>)
  // (std::span<const Command>) for each kernel's command type. Returns when every command
  // is done and throws if one fails.
  Execute execute;
};

class allocator {
 public:
  // The memory is free again when the last copy of the result is gone.
  std::shared_ptr<const region> allocate(memory where, size_t size) const;

 private:
  struct pool {
    std::mutex mutex;
    std::array<std::map<uint64_t, uint64_t>, 2> live;  // offset -> size, per memory
  };
  std::shared_ptr<pool> pool_ = std::make_shared<pool>();
};

// device, bo and run are handles. Copies refer to the same object.
template <class Board>
class bo;

// A started job. Leave its buffers alone until wait returns. Dropping the last handle
// also waits.
class run {
 public:
  explicit run(std::shared_future<void> done) : done_(std::move(done)) {}

  // Rethrows the error if the job failed.
  void wait() const { done_.get(); }

 private:
  std::shared_future<void> done_;
};

template <class Board>
class device {
 public:
  // Opens the card in a PCIe slot. `connect` takes the slot and returns the card's board.
  template <class Connect>
  device(const std::string& slot, Connect connect) : device(connect(slot)) {}
  // Opens a board that has no slot, such as software_board().
  explicit device(Board board) : state_(std::make_shared<state>(std::move(board))) {}

  // For kernels: queues job(board) and keeps `buffers` allocated until it finishes. Jobs
  // on a device run one at a time, in no particular order.
  template <class Job>
  [[nodiscard]] run start(std::vector<bo<Board>> buffers, Job job) const {
    for (const auto& buffer : buffers) {
      if (buffer.state_ != state_) {
        throw std::invalid_argument("a buffer belongs to another device");
      }
    }
    auto work = [state = state_, buffers = std::move(buffers), job = std::move(job)]() mutable {
      // The run handle keeps this closure alive, so free the buffers here instead.
      const auto in_use = std::move(buffers);
      const std::lock_guard lock(state->running);
      job(state->board);
    };
    return run(std::async(std::launch::async, std::move(work)).share());
  }

 private:
  friend class bo<Board>;
  struct state {
    explicit state(Board b) : board(std::move(b)) {}
    Board board;
    acx::allocator allocator;
    std::mutex running;  // Held while a job runs.
  };
  std::shared_ptr<state> state_;
};

template <class Connect>
device(const std::string&, Connect) -> device<std::invoke_result_t<Connect, const std::string&>>;

// A buffer in device memory, freed with its last handle.
template <class Board>
class bo {
 public:
  bo(const device<Board>& owner, size_t size, memory where)
      : state_(owner.state_), region_(state_->allocator.allocate(where, size)) {}
  bool operator==(const bo&) const = default;  // Same buffer, not same contents

  size_t size() const { return region_->size; }
  const acx::region& region() const { return *region_; }

  // Both transfer the whole buffer.
  void write(std::span<const uint8_t> data) {
    check(data.size());
    state_->board.write(region_->where, region_->offset, data);
  }
  void read(std::span<uint8_t> data) const {
    check(data.size());
    state_->board.read(region_->where, region_->offset, data);
  }

 private:
  friend class device<Board>;
  void check(size_t bytes) const {
    if (bytes != size()) {
      throw std::invalid_argument("expected " + std::to_string(size()) + " bytes, got " +
                                  std::to_string(bytes));
    }
  }

  std::shared_ptr<typename device<Board>::state> state_;
  std::shared_ptr<const acx::region> region_;
};

}  // namespace acx
