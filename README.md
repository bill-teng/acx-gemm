# MXINT8 GEMM for Achronix VP815

This project computes C = A × B with MXINT8 inputs and packed FP24 outputs. A single generated design accepts runtime M, N, K and prefill or decode commands. The release includes RTL simulation and an AC7t1500 synthesis handoff. Physical MLP mapping, board bandwidth, and timing remain unverified.

## Run the Python checks

From the repository root, run all Python checks with the project environment activated.

```sh
tox
```

Tox runs Ruff lint and formatting checks, builds the [host library](#host-api) into `build/host` and runs its [GoogleTest](https://github.com/google/googletest) tests, then runs pytest when the `tests/` directory exists. It continues after failures and exits nonzero if any check fails.

### One-time setup

The host library needs a C++20 compiler. Skip the first command if you already have a Python 3.12 environment in `.venv`.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --group check
source .venv/bin/activate
```

The `check` group in [pyproject.toml](pyproject.toml) includes tox, `lint`, and `test`. To run without activating the environment, use `.venv/bin/tox`. Repeat the install command when dependencies change. The first run downloads GoogleTest. Later checks run offline and leave `uv.lock` unchanged.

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

Use `-e check` or `-e aislop` to run only one. The `aislop` environment needs Node.js 20 or newer and the [aislop](https://github.com/scanaislop/aislop) CLI on the PATH, which `npm install -g aislop@0.25.1` installs.

## Host API

The C++ library in [host](host) follows the native API of [XRT](https://github.com/Xilinx/XRT). A `device` is a card in a PCIe slot, a `bo` is a buffer in its memory, and a `run` is a started job. Each kernel is a separate class that starts runs. GEMM is the first. The [nanobind](https://github.com/wjakob/nanobind) module `acx` has the same names.

```cpp
#include "acx.hpp"
#include "gemm.hpp"

std::vector<std::string> slots = acx::enumerate_devices();  // {"0000:03:00.0", ...}
acx::device device(slots.at(0), connect);
acx::gemm gemm(device);  // 32 engines
acx::bo a(device, activations.size(), acx::memory::ddr4);
acx::bo sa(device, activation_scales.size(), acx::memory::ddr4);
acx::bo b(device, weights.size(), acx::memory::gddr6);
acx::bo sb(device, weight_scales.size(), acx::memory::ddr4);
acx::bo c(device, result.size(), acx::memory::ddr4);
b.write(weights);  // Weights stay on the card between runs.
sb.write(weight_scales);
a.write(activations);
sa.write(activation_scales);
acx::run run = gemm(a, sa, b, sb, c, m, n, k);
run.wait();
c.read(result);
```

In Python, `write` takes any contiguous `uint8` buffer, such as a NumPy array or CPU tensor, and `read` returns `bytes`.

```python
import acx

device = acx.device(acx.enumerate_devices()[0], connect)
gemm = acx.gemm(device)
b = acx.bo(device, weights.nbytes, acx.memory.gddr6)
b.write(weights)
# Create and fill the other buffers the same way.
gemm(a, sa, b, sb, c, m, n, k).wait()
result = c.read()
```

Buffers hold the raw bytes described in [Command and memory layout](#command-and-memory-layout). The device allocates addresses. The GEMM kernel checks each buffer's size and memory and splits the job across engines. It selects decode for a single row and prefill otherwise. `wait` throws if the job fails.

This project has no card driver, so you supply `connect`. It takes the PCIe slot and returns your driver, which is any object with these methods. In Python, it can be the driver class itself.

| Method | C++ arguments | Python arguments |
|---|---|---|
| `write` | memory, offset, span of bytes | memory, offset, bytes |
| `read` | memory, offset, span to fill | memory, offset, size; returns the bytes |
| `execute` | span of commands | list of commands |

`execute` returns when every command is done and throws if one fails. It runs on the job's own thread. An exception from a Python `execute` reaches `wait` as a `RuntimeError` with the original message. In C++, the driver's type is a template parameter, so these calls are static. Enumeration reads Linux sysfs and is empty on other systems.

To add a kernel, use [gemm.hpp](host/gemm.hpp) and [gemm.cpp](host/gemm.cpp) as the model:

1. Define its command, a function that builds one from the operands, and a class that calls `device::start`.
2. Accept the command in your driver's `execute`.
3. Bind the class and its command in [python.cpp](host/python.cpp), and add its source to [CMakeLists.txt](host/CMakeLists.txt).

To use the library from another CMake project, add `host` with `add_subdirectory` and link the `acx` target. That build skips the Python module and the tests unless you set `ACX_PYTHON` or `ACX_TESTS`.

## TC32 memory topology

The primary export is `build/tc32`. It instantiates 32 behavioral tensor cores. Each core uses the clocked XLS dot lane with FP24 feedback. These are project-defined TCs. The proprietary Achronix TC microarchitecture and physical MLP72 count per TC remain unverified.

| Traffic | Path | Assignment |
|---|---|---|
| B weight bytes | GDDR6 via 64 horizontal AXI NAPs | TC i uses readers 2i and 2i+1 |
| A activation bytes | DDR4 Direct Connect | Shared 512-bit AXI4 port |
| A and B E8M0 scales | DDR4 Direct Connect | Separate arrays at sa_base and sb_base |
| C packed FP24 | DDR4 Direct Connect | Assumed output location, with byte strobes |
| Remaining 16 horizontal NAPs | Unallocated | No connections in this design |

[UG096, pp. 36–37](https://www.achronix.com/sites/default/files/docs/Speedster7t_DDR_User_Guide_UG096_1.pdf#page=36) describes the direct DDR4 port. [UG089, p. 15](https://www.achronix.com/sites/default/files/docs/Speedster7t_2D_Network_on_Chip_User_Guide_UG089_0.pdf#page=15) describes the horizontal NAPs. The [VP815 brief, p. 3](https://www.achronix.com/sites/default/files/docs/VectorPath_815_Accelerator_Card_Bittware_PB998_0.pdf#page=3) lists onboard DDR4 and GDDR6.

[The pair router](dslx/core/fabric.x) splits a two-beat weight request into two parallel 256-bit reads. It forwards responses in K order. A single beat uses the first reader. Each TC pair arbitrates its DDR4 requests onto one internal client. [The direct adapter](dslx/core/direct.x) rotates among 16 internal clients and aligns accesses to 64-byte lines. It serves a pair of adjacent halves from one line when possible. One transaction is outstanding on the shared DDR4 interface. Repeated activation and scale reads can limit throughput. There is no cross-TC broadcast cache.

The [host API](#host-api) allocates DDR4 and GDDR6 offsets and splits a job across up to 32 active slots. The board shell maps the GDDR6 offsets of B to NoC addresses. The NoC routing, memory controller configuration, pin bindings, and board-level clock crossings belong to the board shell. The clocked GEMM design uses a dual-clock 2:1 architecture: `mlp_clk` runs the MLP arithmetic lanes (`lane`) at 600 MHz while `clk` runs the fabric logic (`engine`, `fabric`, `direct`, and AXI4 interfaces) at half speed (300 MHz), bridged inside `gemm` with a toggle handshake. The 400 MHz interface specification does not establish a fabric clock rate.

## Reproduce the run

The CPU suite uses PyTorch 2.15.0, NumPy, and pytest from the `test` dependency group. After `tox` has built the host library, run it separately with `.venv/bin/python -m pytest tests`.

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

The build emits SystemVerilog in `build/rtl` and `build/clocked`. The generated files in `build/handoff` include the clocked array and the [ACE/Synplify scripts](fpga/vp815/README.md). The Python generators only wire ports, state registers and instances. Arithmetic and the AXI state machine live in [lane.x](dslx/math/lane.x) and [engine.x](dslx/core/engine.x).

## Arithmetic contract

For each 32-element block, multiply signed bytes, including −128, and reduce exactly in 21 signed bits. For finite E8M0 bytes a and b, multiply the integer sum by 2^(a+b−266). The adjustment includes two biases of 127 and two six-bit fractional fields. Round each block to FP24, then add to the accumulator in ascending K order and round again. A pair of blocks filled with byte 64 and scale 127 produces 32, encoded as `0x420000`.

FP24 uses sign, eight exponent bits with bias 127 and 15 stored fraction bits. Use nearest-even rounding, flush subnormal results to positive zero, and return signed infinity on overflow. A NaN scale or invalid sum returns `0x7fc000`. The [Python reference](reference/__init__.py) uses PyTorch for quantization and integer tensor products, plus arbitrary-precision integers for alignment. The scalar scoreboard implements the same contract independently of XLS. Quantization saturates to ±127. Raw −128 is also tested.

The [OCP MX format](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/) and [Achronix UG088](https://www.achronix.com/sites/default/files/docs/Speedster7t_Machine_Learning_Processor_User_Guide_UG088.pdf) inform the model. The reduction order and special-case choices require comparison against the selected vendor configuration.

## Command and memory layout

In the separate baseline build, each of the four engines has its own 256-bit AXI4 master. Change the count with `cmake -G Ninja -S . -B build -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DAXI_PORTS=4 -DLANE_STAGES=4` and rebuild. Array ports concatenate slot 0 into the least significant bits. All AXI/command ports share rising-edge `clk` (300 MHz target) and synchronous active-high `rst`, while the MLP arithmetic lanes run on `mlp_clk` (600 MHz target, 2× `clk`). Reset the memory peer too if abandoning in-flight transactions.

Present a descriptor with `start` while `ready` is high. The engine samples positive 32-bit M, N, K, mode `decode`, and five 64-bit, 32-byte-aligned base addresses. It pulses `done` and reports `error` on invalid commands or failed AXI responses. Partial writes can remain after an error. Wait for ready before reusing a slot. Allocate disjoint ranges and prevent address overflow. [acx::split](host/gemm.cpp) partitions work across ports while preserving aligned C offsets.

| Base | Storage order | Stride in bytes |
|---|---|---|
| a_base | A rows | 32 × ceil(K / 32) |
| b_base | B columns | 32 × ceil(K / 32) |
| sa_base | A scales per row | 32 × ceil(K / 1024) |
| sb_base | B scales per column | 32 × ceil(K / 1024) |
| c_base | C rows, little-endian FP24 | 3 × N |

Pad the final K block with zeros and allocate through the last aligned output beat. Writes use byte strobes. Prefill reuses B across two rows and decode reuses A across two columns. Each engine caches one beat of scales per vector and buffers two shared beats. It overlaps independent reads with pending FP24 updates. AXI uses ID zero, one outstanding transaction, one or two beats per read, and one beat per write. Reads split at 4 KiB boundaries. The testbench models transactional memory with randomized backpressure. It does not model shared NoC contention or DRAM bank timing.

## Verification and coverage

The CPU GEMM cases are in [tests/test_reference.py](tests/test_reference.py). The default suite compares full matrices on selected operators, then exercises the first tile at full K for every named descriptor in both modes. Each case starts from reset, and a separate test runs requests back to back without one. Repeated layers share descriptors. Attention examples are representative. A live model graph has not been traced.

```sh
python -m pytest sim/test_sim.py::test_clocked --op indexer.weights_proj --rows 8
```

After a build, and with both environments active, this command checks every output on a chosen shape. `--op all` requests full runs for the complete inventory and can take a very long time. Add `--build-dir` to use a build folder other than `build`. The smoke simulation also runs a deliberate mismatch and passes only if the check catches it. Add `-s` to print the cycles and bytes of each request.

The GEMM and TC simulations also check the exact number of bytes or beats moved. Cycle limits are the counts measured when they were set, so a slower engine fails. They apply to the clocked engine, the four-port array and TC32 with the default `LANE_STAGES`, and are off for other settings and for vendor lanes. If a slowdown is intended, update the limits in [check_gemm.py](sim/check_gemm.py), [check_gemm_array.py](sim/check_gemm_array.py) or [check_tc.py](sim/check_tc.py).

The port scaling cases use independent banks, partition sizes from the dispatcher, and per-port synthetic inputs. They do not reconstruct one shared matrix across ports. The four-port array in `build/handoff` is a separate comparison baseline. AXI_PORTS changes only that baseline. No maximum-throughput claim is made.

## Vendor validation

The exported clocked lane is an XLS behavioral implementation. The synthesis scripts target the device and allow inspection of inferred resources. The XLS ASAP7 delay model partitions logic into stages and supplies no FPGA timing guarantee.

To replay tests with a vendor model, supply a self-contained Verilator-compatible file defining `lane` with the same pins as `build/clocked/lane.sv`. Accept one input on each `in_valid` pulse, then return a single `out_valid` pulse and FP24 `out` at least one cycle later. The controller waits for that response. The adapter must implement both the scaled dot and FP24 addition and handle reset. Use the vendor installation to resolve any encrypted library dependencies before simulation.

```sh
cmake -G Ninja -S . -B build -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DVENDOR_LANE=/absolute/path/to/lane.sv
cmake --build build --target vendor_check
```

The optional target substitutes that file only in the verification build. It was exercised with a second XLS pipeline depth. No proprietary model is bundled. A vendor primitive adapter, ACE license, VP815 board shell and NoC bindings are site-specific.
