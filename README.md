# MXINT8 GEMM for Achronix VP815

This project computes C = A × B with MXINT8 inputs and packed FP24 outputs. A single generated design accepts runtime M, N, K and prefill or decode commands. The release includes RTL simulation and an AC7t1500 synthesis handoff. Physical MLP mapping, board bandwidth, and timing remain unverified.

## Run the Python checks

From the repository root, run all Python checks with the project environment activated.

```sh
tox
```

Tox runs Ruff lint and formatting checks, builds the [descriptor module](#descriptors) into `build/host`, then runs pytest when the `tests/` directory exists. It continues after failures and exits nonzero if any check fails.

### One-time setup

The descriptor module needs a C++20 compiler. Skip the first command if you already have a Python 3.12 environment in `.venv`.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --group check
source .venv/bin/activate
```

The `check` group in [pyproject.toml](pyproject.toml) includes tox, `lint`, and `test`. To run without activating the environment, use `.venv/bin/tox`. Repeat the install command when dependencies change. The first run installs cppcheck. After that, the checks run offline. They leave `uv.lock` unchanged.

### Agent Stop hooks

Codex, Claude Code, and Antigravity (`agy`) run the `check` and `aislop` tox environments when the agent finishes a turn. If a check fails, the agent gets the tox output and is asked for another correction pass. `agy` ignores hooks that exit nonzero, so its hook wraps the output in JSON with [jq](https://jqlang.org), which must be on the PATH. The `agy` hook skips canceled turns and turns started in plan mode.

| Agent | Configuration |
|---|---|
| Codex | [.codex/hooks.json](.codex/hooks.json) |
| Claude Code | [.claude/settings.json](.claude/settings.json) |
| Antigravity | [.agents/hooks.json](.agents/hooks.json) |

In Codex, review both Stop commands in `/hooks` before trusting them.

To run the same checks yourself, use this command from the repository root:

```sh
.venv/bin/tox -e check,aislop
```

Use `-e check` or `-e aislop` to run only one. The `aislop` environment needs Node.js 20 or newer and the [aislop](https://github.com/scanaislop/aislop) CLI on the PATH, which `npm install -g aislop@0.25.1` installs. It also needs [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html). tox uses it to install [cppcheck](https://cppcheck.sourceforge.io), which aislop uses to check the C++, into the `acx-gemm` environment that the simulations also use.

## Descriptors

A descriptor programs a kernel at runtime. The host writes descriptors to a queue in DDR4, and the engine reads them from there. This repository simulates the hardware and checks it against the CPU reference. It has no host runtime or card driver.

[gemm.hpp](host/gemm.hpp) defines the GEMM descriptor as a header-only C++ struct. Its memory is exactly what the engine reads: 64 bytes, little-endian. Align the queue to 64 bytes.

| Offset | Field | Meaning |
|---|---|---|
| 0x00 | u32 `kernel` | 1 for GEMM |
| 0x04 | u32 `decode` | 1 reuses A across columns, 0 reuses B across rows |
| 0x08 | u32 `m` | Rows of A and C |
| 0x0C | u32 `n` | Columns of B and C |
| 0x10 | u32 `k` | Columns of A and rows of B |
| 0x14 | u32 `reserved` | 0 |
| 0x18 | u64 `a_base` | DDR4 offset of A |
| 0x20 | u64 `b_base` | GDDR6 address of B |
| 0x28 | u64 `sa_base` | DDR4 offset of the A scales |
| 0x30 | u64 `sb_base` | DDR4 offset of the B scales |
| 0x38 | u64 `c_base` | DDR4 offset of C |

[Command and memory layout](#command-and-memory-layout) describes the operands. Queue one descriptor for each whole job. The hardware divides the job across however many engines the array was built with.

```cpp
#include <span>

#include "gemm.hpp"

const acx::gemm_descriptor job{.decode = 1, .m = 1, .n = 4096, .k = 8192,
                               .a_base = a, .b_base = b, .sa_base = sa, .sb_base = sb, .c_base = c};
const auto queue = std::as_bytes(std::span(&job, 1));  // Copy these bytes to DDR4.
```

The tests and simulations use the same struct through the [nanobind](https://github.com/wjakob/nanobind) module `acx`.

```python
import acx

job = acx.gemm_descriptor(1, 4096, 8192, True, a, b, sa, sb, c)
queue = bytes(job)
```

To add a kernel, define its 64-byte descriptor in a new header with an unused `kernel` value, bind it in [python.cpp](host/python.cpp), and make the engine run it. The engine rejects every `kernel` value that it does not know. To use the headers from another CMake project, add `host` with `add_subdirectory` and link the `acx` target.

## TC32 memory topology

The primary export is `build/tc32`. It instantiates 32 behavioral tensor cores. Each core uses the clocked multiply-accumulate unit (MAC) with FP24 feedback. The MAC [instantiates Achronix MLP72 macros](#mlp72-macros). These are project-defined TCs. The proprietary Achronix TC microarchitecture remains unverified.

| Traffic | Path | Assignment |
|---|---|---|
| B weight bytes | GDDR6 via 64 horizontal AXI NAPs | TC i uses readers 2i and 2i+1 |
| A activation bytes | DDR4 Direct Connect | Shared 512-bit AXI4 port |
| A and B E8M0 scales | DDR4 Direct Connect | Separate arrays at sa_base and sb_base |
| C packed FP24 | DDR4 Direct Connect | Assumed output location, with byte strobes |
| Remaining 16 horizontal NAPs | Unallocated | No connections in this design |

[UG096, pp. 36–37](https://www.achronix.com/sites/default/files/docs/Speedster7t_DDR_User_Guide_UG096_1.pdf#page=36) describes the direct DDR4 port. [UG089, p. 15](https://www.achronix.com/sites/default/files/docs/Speedster7t_2D_Network_on_Chip_User_Guide_UG089_0.pdf#page=15) describes the horizontal NAPs. The [VP815 brief, p. 3](https://www.achronix.com/sites/default/files/docs/VectorPath_815_Accelerator_Card_Bittware_PB998_0.pdf#page=3) lists onboard DDR4 and GDDR6.

[The pair router](dslx/core/fabric.x) splits a two-beat weight request into two parallel 256-bit reads. It forwards responses in K order. A single beat uses the first reader. Each TC pair arbitrates its DDR4 requests onto one internal client. [The direct adapter](dslx/core/direct.x) rotates among 16 internal clients and aligns accesses to 64-byte lines. It serves a pair of adjacent halves from one line when possible. One transaction is outstanding on the shared DDR4 interface. Repeated activation and scale reads can limit throughput. There is no cross-TC broadcast cache.

Supply board-mapped GDDR6 addresses for B. The NoC routing, memory controller configuration, pin bindings, and board-level clock crossings belong to the board shell. The clocked GEMM design uses a dual-clock 2:1 architecture: `mlp_clk` runs the MACs (`mac`) at 600 MHz while `clk` runs the fabric logic (`engine`, `fabric`, `direct`, and AXI4 interfaces) at half speed (300 MHz), bridged inside `gemm` with a toggle handshake. The 400 MHz interface specification does not establish a fabric clock rate.

## Reproduce the run

The CPU suite uses PyTorch 2.15.0, NumPy, and pytest from the `test` dependency group. After `tox` has built the descriptor module, run it separately with `.venv/bin/python -m pytest tests`.

### RTL simulation

Install [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html), then add the `sim` group, which adds cocotb to the test dependencies.

```sh
uv pip install --python .venv/bin/python --group check --group sim
```

Build the RTL and run every simulation through a separate tox environment. The default `tox` run does not build any RTL.

```sh
tox -e sim
```

The run first installs the non-Python tools (CMake, Ninja, a C++ compiler, GNU Make, and Verilator) into a micromamba environment named `acx-gemm`. Their versions are pinned under `env.sim` in [tox.toml](tox.toml).

Each run reconfigures `build` from scratch, so pass CMake options on every run, for example `tox -e sim -- -DNUM_TC=8`.

To run CMake or CTest directly, activate both environments. Activate `.venv` last so that `python` resolves to it.

```sh
micromamba activate acx-gemm
source .venv/bin/activate
ctest --test-dir build --output-on-failure
```

[pyproject.toml](pyproject.toml) pins the tested versions. Linux may pull extra PyTorch dependencies. The first configure uses [CPM.cmake](https://github.com/cpm-cmake/CPM.cmake) to download SHA256-pinned [XLS tool binaries](https://github.com/xlsynth/xlsynth/releases/tag/v0.67.0) on macOS arm64 or Linux x86-64. The project does not require a Bazel source build.

The build emits SystemVerilog in `build/rtl` and `build/clocked`. The generated files in `build/handoff` include the clocked array and the [ACE/Synplify scripts](fpga/vp815/README.md). The Python generators only wire ports, state registers and instances. The AXI state machine is in [engine.x](dslx/core/engine.x). The MAC is in [mac.v.in](rtl/mac.v.in) and [mac.x](dslx/math/mac.x).

## Arithmetic contract

For each 32-element block, multiply signed bytes, including −128, and reduce exactly in 21 signed bits. For finite E8M0 bytes a and b, multiply the integer sum by 2^(a+b−266). The adjustment includes two biases of 127 and two six-bit fractional fields. Round each block to FP24, then add to the accumulator in ascending K order and round again. A pair of blocks filled with byte 64 and scale 127 produces 32, encoded as `0x420000`.

FP24 uses sign, eight exponent bits with bias 127 and 15 stored fraction bits. Use nearest-even rounding, flush subnormal results to positive zero, and return signed infinity on overflow. A NaN scale or invalid sum returns `0x7fc000`. The [Python reference](reference/__init__.py) uses PyTorch for quantization and integer tensor products, plus arbitrary-precision integers for alignment. The scalar scoreboard implements the same contract independently of XLS. Quantization saturates to ±127. Raw −128 is also tested.

The [OCP MX format](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/) and [Achronix UG088](https://www.achronix.com/sites/default/files/docs/Speedster7t_Machine_Learning_Processor_User_Guide_UG088_0.pdf) inform the model. The reduction order and special-case choices require comparison against the selected vendor configuration.

## MLP72 macros

[mac.v.in](rtl/mac.v.in) instantiates the macros of Achronix's MLP72 libraries, so the MAC does not depend on synthesis to infer an MLP72. If the libraries are missing, the build stops.

| Macro | Per MAC | Work | Sites, from [UG086 v2.0](https://www.achronix.com/sites/default/files/docs/Speedster7t_Component_Library_User_Guide_UG086.pdf#page=187) |
|---|---|---|---|
| `ACX_INT_MULT_ADD` | 4 | Sum of 8 signed INT8 products | 1 MLP72 each, and 1 BRAM72K site each as a route-through |
| `ACX_FP_ADD` | 1 | FP24 accumulation | 1 MLP72 |

[mac.x](dslx/math/mac.x) holds the logic between them, which no macro covers. It adds the four sums, scales and rounds the block to FP24, and handles NaN, which the MLP72 turns into infinity. XLS compiles it into fabric logic.

The site counts come from the documentation, not from a synthesis report. Every macro register is on in the clocked MAC, because UG086 says that maximum speed needs them. The engine waits for each result before it adds the next block to the same value of C, so MAC latency adds to the time of a job.

## Command and memory layout

In the separate baseline build, each of the four engines has its own 256-bit AXI4 master. Change the count with `cmake -G Ninja -S . -B build -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DAXI_PORTS=4 -DMAC_STAGES=4` and rebuild. Array ports concatenate engine 0 into the least significant bits. All AXI/command ports share rising-edge `clk` (300 MHz target) and synchronous active-high `rst`, while the MACs run on `mlp_clk` (600 MHz target, 2× `clk`). Reset the memory peer too if abandoning in-flight transactions.

The engines of an array share one queue of [descriptors](#descriptors). Raise `start` while `ready` is high, with the queue's 64-byte-aligned address on `queue_base` and the number of descriptors on `count`. Every engine reads each descriptor as one two-beat burst and computes its own share of the job. With E engines, engine i takes rows i, i + E, i + 2E and so on. If M is less than both E and N, the engines take columns that way instead. E comes from the build and need not be a power of two.

Each engine runs the queue in order but does not wait for the others between jobs, so a job must not read what another job in the queue writes. `done` rises when every engine has finished. A `gemm` used on its own needs `all_done` tied high.

An engine stops at its first failure. The others finish the queue, then `done` rises with `error`. The engines reject a zero `count`, a misaligned queue, an unknown `kernel`, a `decode` above 1, a nonzero `reserved` field, a zero dimension and a base that is not 32-byte aligned. Failed AXI responses are also errors. Results of earlier descriptors and partial writes can remain after an error. Wait for `ready` before the next `start`. Allocate disjoint ranges and prevent address overflow.

| Base | Storage order | Stride in bytes |
|---|---|---|
| a_base | A rows | 32 × ceil(K / 32) |
| b_base | B columns | 32 × ceil(K / 32) |
| sa_base | A scales per row | 32 × ceil(K / 1024) |
| sb_base | B scales per column | 32 × ceil(K / 1024) |
| c_base | C rows, little-endian FP24 | 3 × N |

Pad the final K block with zeros and allocate through the last aligned output beat. Writes use byte strobes. Prefill reuses B across two rows and decode reuses A across two columns. Each engine caches one beat of scales per vector and buffers two shared beats. It overlaps independent reads with pending FP24 updates. AXI uses ID zero, one outstanding transaction, one or two beats per read, and one beat per write. Reads split at 4 KiB boundaries. The testbench models transactional memory with randomized backpressure. It does not model shared NoC contention or DRAM bank timing.

## Verification and coverage

The CPU GEMM cases are in [tests/test_reference.py](tests/test_reference.py). The default suite compares full matrices on selected operators, then exercises the first tile at full K for every named descriptor in both modes. Samples reset after that tile. Repeated layers share descriptors. Attention examples are representative. A live model graph has not been traced.

```sh
python -m pytest sim/test_sim.py::test_clocked --op indexer.weights_proj --rows 8
```

After a build, and with both environments active, this command checks every output on a chosen shape. `--op all` requests full runs for the complete inventory and can take a very long time. The smoke simulation also runs a deliberate mismatch and passes only if the check catches it. Rerun the default suite to restore its reports. See `build/clocked/performance.json` and `build/rtl/ports.json` for per-request data.

The port simulation gives each port its own memory bank. The ports divide each job themselves and write one shared C, which is checked in full. The four-port array in `build/handoff` is a separate comparison baseline. AXI_PORTS changes only that baseline. No maximum-throughput claim is made.

## Vendor validation

No part of this design has been through Synplify Pro or ACE. After synthesis, compare the MLP72 count in the utilization report with [MLP72 macros](#mlp72-macros). The XLS ASAP7 delay model partitions the fabric logic into stages and supplies no FPGA timing guarantee.

ACE puts its own library folder on the include path for synthesis. The simulations use the stand-ins in [sim/acx](sim/acx) instead. They follow the documented behavior in UG086 and UG088, and they are not Achronix's models. To simulate with Achronix's own files, set `SIM_INCLUDE_DIRS` to the `libraries` folder of an ACE installation. Encrypted files may need another simulator, which `SIM` selects.

```sh
cmake -G Ninja -S . -B build -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DSIM_INCLUDE_DIRS=/path/to/ace/libraries
```

To replay the tests with a different MAC, supply a self-contained Verilator-compatible file defining `mac` with the same pins as `build/clocked/mac.sv`. Accept one input on each `in_valid` pulse, then return a single `out_valid` pulse and FP24 `out` at least one cycle later. The controller waits for that response. The adapter must implement both the scaled dot and FP24 addition and handle reset. Use the vendor installation to resolve any encrypted library dependencies before simulation.

```sh
cmake -G Ninja -S . -B build -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DVENDOR_MAC=/absolute/path/to/mac.sv
cmake --build build --target vendor_check
```

The optional target substitutes that file only in the verification build. It was exercised with a second XLS pipeline depth. No proprietary model is bundled. An ACE license, VP815 board shell and NoC bindings are site-specific.
