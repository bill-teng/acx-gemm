#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "acx.hpp"
#include "gemm.hpp"
#include "software.hpp"

namespace nb = nanobind;
using namespace nb::literals;

using release_gil = nb::call_guard<nb::gil_scoped_release>;
using bytes_in = nb::ndarray<const uint8_t, nb::c_contig, nb::device::cpu>;

using board = decltype(acx::software_board());
using device = acx::device<board>;
using bo = acx::bo<board>;
using gemm = acx::gemm<board>;
using command = acx::gemm_command;

NB_MODULE(acx, m) {
  m.doc() = "Host runtime for VP815 kernels.";

  nb::enum_<acx::memory>(m, "memory")
      .value("ddr4", acx::memory::ddr4)
      .value("gddr6", acx::memory::gddr6);

  nb::class_<acx::run>(m, "run").def("wait", &acx::run::wait, release_gil());

  m.def("enumerate_devices", [] { return acx::enumerate_devices(); });
  nb::class_<board>(m, "board");
  m.def("software_board", &acx::software_board);
  nb::class_<device>(m, "device").def(nb::init<board>(), "board"_a);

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
      .def("__call__", &gemm::operator(), "a"_a, "sa"_a, "b"_a, "sb"_a, "c"_a, "m"_a, "n"_a,
           "k"_a);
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
