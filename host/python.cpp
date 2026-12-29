#include <nanobind/nanobind.h>

#include "gemm.hpp"

namespace nb = nanobind;
using namespace nb::literals;

using descriptor = acx::gemm_descriptor;

NB_MODULE(acx, m) {
  m.doc() = "Descriptors that program the kernels.";

  nb::class_<descriptor>(m, "gemm_descriptor")
      .def(
          "__init__",
          [](descriptor* self, uint32_t m, uint32_t n, uint32_t k, bool decode, uint64_t a_base,
             uint64_t b_base, uint64_t sa_base, uint64_t sb_base, uint64_t c_base,
             uint32_t output) {
            new (self) descriptor{.decode = decode,
                                  .m = m,
                                  .n = n,
                                  .k = k,
                                  .output = output,
                                  .a_base = a_base,
                                  .b_base = b_base,
                                  .sa_base = sa_base,
                                  .sb_base = sb_base,
                                  .c_base = c_base};
          },
          "m"_a, "n"_a, "k"_a, "decode"_a, "a_base"_a = 0, "b_base"_a = 0, "sa_base"_a = 0,
          "sb_base"_a = 0, "c_base"_a = 0, "output"_a = 0)
      .def_ro("m", &descriptor::m)
      .def_ro("n", &descriptor::n)
      .def_ro("k", &descriptor::k)
      .def_ro("output", &descriptor::output)
      .def_prop_ro("decode", [](const descriptor& self) { return self.decode != 0; })
      .def_ro("a_base", &descriptor::a_base)
      .def_ro("b_base", &descriptor::b_base)
      .def_ro("sa_base", &descriptor::sa_base)
      .def_ro("sb_base", &descriptor::sb_base)
      .def_ro("c_base", &descriptor::c_base)
      .def("__bytes__", [](const descriptor& self) { return nb::bytes(&self, sizeof(self)); });
}
