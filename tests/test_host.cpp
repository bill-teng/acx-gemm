#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <span>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "acx.hpp"
#include "gemm.hpp"
#include "software.hpp"

namespace {

using enum acx::memory;
using bytes = std::vector<uint8_t>;
using commands = std::span<const acx::gemm_command>;

// A device that ignores transfers and hands every GEMM dispatch to a callback.
auto fake_device(auto dispatch) {
  return acx::device(acx::board{[](auto...) {}, [](auto...) {}, dispatch});
}

// A single-row job with N = 256 and K = 32.
template <class Board>
struct small_job {
  static constexpr uint32_t M = 1, N = 256, K = 32;
  acx::bo<Board> a, sa, b, sb, c;

  explicit small_job(const acx::device<Board>& device)
      : a(device, K, ddr4),
        sa(device, 32, ddr4),
        b(device, N * K, gddr6),
        sb(device, N * 32, ddr4),
        c(device, 3 * N, ddr4) {
    a.write(bytes(a.size(), 64));
    sa.write(bytes(sa.size(), 127));
    b.write(bytes(b.size(), 64));
    sb.write(bytes(sb.size(), 127));
  }

  acx::run start(const acx::gemm<Board>& gemm) const { return gemm(a, sa, b, sb, c, M, N, K); }
};

TEST(Gemm, ComputesOnTheSoftwareModel) {
  const acx::device device(acx::software_board());
  const small_job job(device);
  job.start(acx::gemm(device)).wait();
  bytes got(job.c.size());
  job.c.read(got);
  bytes want;
  for (uint32_t i = 0; i < job.N; ++i) want.insert(want.end(), {0x00, 0x00, 0x42});  // 32.0
  EXPECT_EQ(got, want);
}

TEST(Gemm, SendsOneCommandToEachEngine) {
  std::vector<acx::gemm_command> seen;
  const auto device = fake_device([&](commands batch) { seen.assign(batch.begin(), batch.end()); });
  const small_job job(device);
  job.start(acx::gemm(device, 8)).wait();
  ASSERT_EQ(seen.size(), 8);
  for (size_t i = 0; i < seen.size(); ++i) {
    EXPECT_TRUE(seen[i].decode());
    EXPECT_EQ(seen[i].n, 32);
    EXPECT_EQ(seen[i].a_base, job.a.region().offset);
    EXPECT_EQ(seen[i].sa_base, job.sa.region().offset);
    EXPECT_EQ(seen[i].b_base, job.b.region().offset + i * 32 * 32);
    EXPECT_EQ(seen[i].sb_base, job.sb.region().offset + i * 32 * 32);
    EXPECT_EQ(seen[i].c_base, job.c.region().offset + i * 32 * 3);
  }
}

TEST(Run, WaitRethrowsAnEngineFailure) {
  const auto device =
      fake_device([](commands) { throw std::runtime_error("engine 3"); });
  const acx::run run = small_job(device).start(acx::gemm(device));
  EXPECT_THROW(run.wait(), std::runtime_error);
  EXPECT_THROW(run.wait(), std::runtime_error);
}

TEST(Run, FreesItsBuffersWhenTheJobFinishes) {
  const auto device = fake_device([](commands) {});
  const acx::run run = small_job(device).start(acx::gemm(device));
  run.wait();
  EXPECT_NO_THROW(acx::bo(device, size_t{16} << 30, ddr4));  // All of DDR4
}

TEST(Run, DroppingTheLastHandleWaits) {
  std::atomic<bool> done = false;
  const auto device = fake_device([&](commands) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    done = true;
  });
  { const acx::run run = small_job(device).start(acx::gemm(device)); }
  EXPECT_TRUE(done);
}

TEST(Device, RunsConcurrentJobsOneAtATime) {
  std::atomic<int> running = 0, overlaps = 0, total = 0;
  const auto device = fake_device([&](commands) {
    if (++running > 1) ++overlaps;
    std::this_thread::yield();
    --running;
    ++total;
  });
  const acx::gemm gemm(device);
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i) {
    threads.emplace_back([&] {
      for (int j = 0; j < 20; ++j) small_job(device).start(gemm).wait();
    });
  }
  for (std::thread& thread : threads) thread.join();
  EXPECT_EQ(total, 160);
  EXPECT_EQ(overlaps, 0);
}

TEST(Device, RejectsBuffersFromAnotherDevice) {
  const acx::device device(acx::software_board());
  const small_job job(device);
  const auto other = acx::gemm(acx::device(acx::software_board()));
  EXPECT_THROW(std::ignore = job.start(other), std::invalid_argument);
}

TEST(Bo, AssignmentFreesTheOldBufferAfterItsDevice) {
  acx::bo buffer(acx::device(acx::software_board()), 64, ddr4);
  buffer = acx::bo(acx::device(acx::software_board()), 32, gddr6);
  EXPECT_EQ(buffer.size(), 32);
}

}  // namespace
