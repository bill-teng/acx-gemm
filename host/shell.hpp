// The board side of the runtime. A board shell implements this over its driver.
#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "acx.hpp"
#include "gemm.hpp"

namespace acx {

class shell {
 public:
  virtual ~shell() = default;

  // Transfers may overlap execute(), but only on buffers that no running job uses.
  virtual void write(memory where, uint64_t offset, std::span<const uint8_t> data) = 0;
  virtual void read(memory where, uint64_t offset, std::span<uint8_t> data) = 0;

  // One overload per kernel. Runs commands[i] on the kernel's engine i, returns when all
  // are done, and throws if any engine fails.
  virtual void execute(std::span<const gemm::command> commands) = 0;
};

// A bit-exact software model of the card.
std::unique_ptr<shell> software();

}  // namespace acx
