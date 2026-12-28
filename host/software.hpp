// A bit-exact software model of the card.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>

#include "acx.hpp"
#include "gemm.hpp"

namespace acx {

struct software_memory {
  std::shared_ptr<uint8_t> ddr4, gddr6;

  uint8_t* at(memory where, uint64_t offset) const {
    return (where == memory::ddr4 ? ddr4 : gddr6).get() + offset;
  }
};

// Reserves address space only. The OS supplies zeroed pages on first use.
software_memory reserve_memory();

// One overload per kernel
void compute(const software_memory& card, std::span<const gemm_command> commands);

inline auto software_board() {
  const software_memory card = reserve_memory();
  return board{
      [card](memory where, uint64_t offset, std::span<const uint8_t> data) {
        std::ranges::copy(data, card.at(where, offset));
      },
      [card](memory where, uint64_t offset, std::span<uint8_t> data) {
        std::copy_n(card.at(where, offset), data.size(), data.data());
      },
      [card](auto commands) { compute(card, commands); },
  };
}

}  // namespace acx
