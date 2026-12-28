#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "acx.hpp"
#include "gemm.hpp"
#include "shell.hpp"

namespace {

using enum acx::memory;
using bytes = std::vector<uint8_t>;
using commands = std::vector<acx::gemm::command>;

// A board shell that ignores transfers and hands every GEMM dispatch to a callback.
class fake_shell final : public acx::shell {
 public:
  explicit fake_shell(std::function<void(commands)> dispatch) : dispatch_(std::move(dispatch)) {}
  void write(acx::memory, uint64_t, std::span<const uint8_t>) override {}
  void read(acx::memory, uint64_t, std::span<uint8_t>) override {}
  void execute(std::span<const acx::gemm::command> batch) override {
    dispatch_({batch.begin(), batch.end()});
  }

 private:
  std::function<void(commands)> dispatch_;
};

acx::device fake_device(std::function<void(commands)> dispatch) {
  return acx::device(std::make_unique<fake_shell>(std::move(dispatch)));
}

// A single-row job with N = 256 and K = 32.
struct small_job {
  static constexpr uint32_t M = 1, N = 256, K = 32;
  acx::bo a, sa, b, sb, c;

  explicit small_job(const acx::device& device)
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

  acx::run start(const acx::gemm& gemm) const { return gemm(a, sa, b, sb, c, M, N, K); }
};

TEST(Gemm, ComputesOnTheDefaultDevice) {
  const acx::device device;
  const small_job job(device);
  job.start(acx::gemm(device)).wait();
  bytes got(job.c.size());
  job.c.read(got);
  bytes want;
  for (uint32_t i = 0; i < small_job::N; ++i) want.insert(want.end(), {0x00, 0x00, 0x42});  // 32.0
  EXPECT_EQ(got, want);
}

TEST(Gemm, SendsOneCommandToEachEngine) {
  commands seen;
  const acx::device device = fake_device([&](commands batch) { seen = std::move(batch); });
  const small_job job(device);
  job.start(acx::gemm(device, 8)).wait();
  ASSERT_EQ(seen.size(), 8);
  for (size_t i = 0; i < seen.size(); ++i) {
    EXPECT_TRUE(seen[i].decode());
    EXPECT_EQ(seen[i].n, 32);
    EXPECT_EQ(seen[i].a_base, job.a.offset());
    EXPECT_EQ(seen[i].sa_base, job.sa.offset());
    EXPECT_EQ(seen[i].b_base, job.b.offset() + i * 32 * 32);
    EXPECT_EQ(seen[i].sb_base, job.sb.offset() + i * 32 * 32);
    EXPECT_EQ(seen[i].c_base, job.c.offset() + i * 32 * 3);
  }
}

TEST(Run, WaitRethrowsAnEngineFailure) {
  const acx::device device =
      fake_device([](const commands&) { throw std::runtime_error("engine 3"); });
  const acx::run run = small_job(device).start(acx::gemm(device));
  EXPECT_THROW(run.wait(), std::runtime_error);
  EXPECT_THROW(run.wait(), std::runtime_error);
}

TEST(Run, FreesItsBuffersWhenTheJobFinishes) {
  const acx::device device = fake_device([](const commands&) {});
  const acx::run run = small_job(device).start(acx::gemm(device));
  run.wait();
  EXPECT_NO_THROW(acx::bo(device, size_t{16} << 30, ddr4));  // All of DDR4
}

TEST(Run, DroppingTheLastHandleWaits) {
  std::atomic<bool> done = false;
  const acx::device device = fake_device([&](const commands&) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    done = true;
  });
  { const acx::run run = small_job(device).start(acx::gemm(device)); }
  EXPECT_TRUE(done);
}

TEST(Device, RunsConcurrentJobsOneAtATime) {
  std::atomic<int> running = 0, overlaps = 0, total = 0;
  const acx::device device = fake_device([&](const commands&) {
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
  const acx::device device;
  const small_job job(device);
  EXPECT_THROW(std::ignore = job.start(acx::gemm(acx::device())), std::invalid_argument);
}

TEST(Device, RejectsAMissingShell) { EXPECT_THROW(acx::device(nullptr), std::invalid_argument); }

}  // namespace
