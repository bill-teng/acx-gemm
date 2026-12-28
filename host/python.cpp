#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <optional>

#include "acx.hpp"
#include "gemm.hpp"

namespace nb = nanobind;
using namespace nb::literals;

using bytes_in = nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu>;

// A Python object with write, read and execute methods. Jobs use it on their own threads, so
// each member takes the GIL.
class driver {
 public:
  explicit driver(nb::object methods) : methods_(std::move(methods)) {}
  driver(const driver&) = delete;
  ~driver() {
    const nb::gil_scoped_acquire gil;
    methods_.reset();
  }

  void write(acx::memory where, uint64_t offset, std::span<const uint8_t> data) {
    const nb::gil_scoped_acquire gil;
    methods_.attr("write")(where, offset, nb::bytes(data.data(), data.size()));
  }
  void read(acx::memory where, uint64_t offset, std::span<uint8_t> data) const {
    const nb::gil_scoped_acquire gil;
    const auto got = nb::cast<nb::bytes>(methods_.attr("read")(where, offset, data.size()));
    if (got.size() != data.size()) throw std::runtime_error("the driver read a wrong size");
    std::copy_n(static_cast<const uint8_t*>(got.data()), got.size(), data.data());
  }
  void execute(auto commands) {
    const nb::gil_scoped_acquire gil;
    try {
      methods_.attr("execute")(std::vector(commands.begin(), commands.end()));
    } catch (const nb::python_error& error) {
      // The run keeps its error. A Python one would refer back to the run and leak both.
      throw std::runtime_error(error.what());
    }
  }

 private:
  nb::object methods_;
};

// Waits without the GIL, also when Python drops the last handle, because the job may need it.
class run {
 public:
  explicit run(acx::run started) : run_(std::move(started)) {}
  run(const run&) = default;
  ~run() {
    const nb::gil_scoped_release release;
    run_.reset();
  }

  void wait() const {
    const nb::gil_scoped_release release;
    run_->wait();
  }

 private:
  std::optional<acx::run> run_;
};

using device = acx::device<driver>;
using bo = acx::bo<driver>;
using gemm = acx::gemm<driver>;
using command = acx::gemm_command;

NB_MODULE(acx, m) {
  m.doc() = "Host runtime for VP815 kernels.";

  nb::enum_<acx::memory>(m, "memory")
      .value("ddr4", acx::memory::ddr4)
      .value("gddr6", acx::memory::gddr6);

  nb::class_<run>(m, "run").def("wait", &run::wait);

  m.def("enumerate_devices", [] { return acx::enumerate_devices(); });
  nb::class_<device>(m, "device")
      .def(
          "__init__",
          [](device* self, const std::string& slot, nb::callable connect) {
            new (self) device(slot, [&](const std::string& at) { return driver(connect(at)); });
          },
          "slot"_a, "connect"_a);

  nb::class_<bo>(m, "bo")
      .def(nb::init<const device&, size_t, acx::memory>(), "device"_a, "size"_a, "memory"_a)
      .def("size", &bo::size)
      .def(
          "write",
          [](bo& self, bytes_in data) {
            const nb::gil_scoped_release release;
            self.write({data.data(), data.size()});
          },
          "data"_a.noconvert())
      .def("read", [](const bo& self) {
        nb::bytes out(nullptr, self.size());
        auto* data = reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(out.ptr()));
        {
          const nb::gil_scoped_release release;
          self.read({data, self.size()});
        }
        return out;
      });

  nb::class_<gemm> kernel(m, "gemm");
  kernel.def(nb::init<device, unsigned>(), "device"_a, "engines"_a = 32)
      .def(
          "__call__",
          [](const gemm& self, const bo& a, const bo& sa, const bo& b, const bo& sb, const bo& c,
             uint32_t m, uint32_t n, uint32_t k) { return run(self(a, sa, b, sb, c, m, n, k)); },
          "a"_a, "sa"_a, "b"_a, "sb"_a, "c"_a, "m"_a, "n"_a, "k"_a);
  nb::class_<command>(kernel, "command")
      .def(nb::init<uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t,
                    uint64_t>(),
           "m"_a, "n"_a, "k"_a, "a_base"_a = 0, "b_base"_a = 0, "sa_base"_a = 0, "sb_base"_a = 0,
           "c_base"_a = 0)
      .def_ro("m", &command::m)
      .def_ro("n", &command::n)
      .def_ro("k", &command::k)
      .def_ro("a_base", &command::a_base)
      .def_ro("b_base", &command::b_base)
      .def_ro("sa_base", &command::sa_base)
      .def_ro("sb_base", &command::sb_base)
      .def_ro("c_base", &command::c_base)
      .def_prop_ro("decode", &command::decode)
      .def("split", &acx::split, "engines"_a);
}
