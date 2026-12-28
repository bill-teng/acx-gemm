// Host runtime for VP815 kernels, modeled on XRT's native C++ API.
// Each kernel has its own header, such as gemm.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace acx {

enum class memory : uint8_t { ddr4, gddr6 };

// device, bo and run are handles. Copies refer to the same object.
class bo;
class run;
class shell;

class device {
 public:
  // Opens a bit-exact software model of the card.
  device();
  // Opens a card through its board shell. See shell.hpp.
  explicit device(std::unique_ptr<shell> board);

  // For kernels: queues `job` and keeps `buffers` allocated until it finishes. Jobs on a
  // device run one at a time, in no particular order.
  [[nodiscard]] run start(std::vector<bo> buffers, std::function<void(shell&)> job) const;

 private:
  friend class bo;
  struct impl;
  std::shared_ptr<impl> impl_;
};

// A buffer in device memory, freed with its last handle.
class bo {
 public:
  bo(const device& owner, size_t size, memory where);
  bool operator==(const bo&) const = default;  // Same buffer, not same contents

  size_t size() const;
  memory where() const;
  uint64_t offset() const;  // In bytes from the start of its memory

  // Both transfer the whole buffer.
  void write(std::span<const uint8_t> data);
  void read(std::span<uint8_t> data) const;

 private:
  friend class device;
  struct impl;
  std::shared_ptr<impl> impl_;
};

// A started job. Leave its buffers alone until wait returns. Dropping the last handle
// also waits.
class run {
 public:
  // Rethrows the error if the job failed.
  void wait() const { done_.get(); }

 private:
  friend class device;
  explicit run(std::shared_future<void> done) : done_(std::move(done)) {}
  std::shared_future<void> done_;
};

}  // namespace acx
