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
| 0x04 | u32 `decode` | 0 or 1. The engine runs both the same way |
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

The primary export is `build/tc32`. It instantiates 32 behavioral tensor cores. Each core uses the clocked XLS multiply-accumulate unit (MAC) with FP24 feedback. These are project-defined TCs. The proprietary Achronix TC microarchitecture and physical MLP72 count per TC remain unverified.

| Traffic | Path | Assignment |
|---|---|---|
| B weight bytes | GDDR6 via 64 horizontal AXI NAPs | TC i uses readers 2i and 2i+1 |
| Descriptors | DDR4 Direct Connect | One 64-byte line per job, at queue_base |
| A activation bytes | DDR4 Direct Connect | Shared 512-bit AXI4 port |
| A and B E8M0 scales | DDR4 Direct Connect | Separate arrays at sa_base and sb_base |
| C packed FP24 | DDR4 Direct Connect | Assumed output location, with byte strobes |
| Remaining 16 horizontal NAPs | Unallocated | No connections in this design |

GDDR6 holds only the B weight bytes. Everything else is in DDR4.

[UG096, pp. 36–37](https://www.achronix.com/sites/default/files/docs/Speedster7t_DDR_User_Guide_UG096_1.pdf#page=36) describes the direct DDR4 port. [UG089, p. 15](https://www.achronix.com/sites/default/files/docs/Speedster7t_2D_Network_on_Chip_User_Guide_UG089_0.pdf#page=15) describes the horizontal NAPs. The [VP815 brief, p. 3](https://www.achronix.com/sites/default/files/docs/VectorPath_815_Accelerator_Card_Bittware_PB998_0.pdf#page=3) lists onboard DDR4 and GDDR6.

[The pair router](dslx/core/fabric.x) splits a two-beat weight request into two parallel 256-bit reads. It forwards responses in K order. A single beat uses the first reader. Each TC keeps up to 64 weight reads in flight. In front of the router, each reader has a buffer of 64 beats, so it never refuses data and never waits for the other reader. Each pair of TCs shares one internal client of [the DDR4 arbiter](dslx/core/ddr4_arbiter.x), with two buffers of one 64-byte line each, so one line can arrive while the other goes to the TCs. The arbiter rotates among 16 internal clients and keeps up to 64 reads and 64 writes in flight. Every DDR4 read covers one 64-byte line at most.

With `MERGE_WRITES`, the arbiter also shares writes. When it takes a write, it takes the writes that other pairs have waiting for the same 64-byte line, and sends them to DDR4 as one. It never waits for a write that has not arrived, so the number of writes depends on timing. Every TC in a write gets its response, so a failed write fails all of them.

`MERGE_WRITES` is off by default because merging may cost too much timing. XLS's asap7 estimate of the longest path through the arbiter, as one combinational stage, is 2712 ps without it and 4218 ps with it. These figures come from XLS's model of an ASIC library, not from FPGA timing analysis. Merging helps jobs that are split by columns, such as single-row decode, where values that are next to each other in C come from different TCs. The build without it generates another top of [ddr4_arbiter.x](dslx/core/ddr4_arbiter.x), which has none of the merging hardware.

The arbiter broadcasts the reads that several TCs share. It waits until every TC that needs a line has asked for it, reads it once, and sends it to all of them. All TCs share the descriptors. When a job is split by columns, as in single-row decode, they also share A and its scales. A TC that fails drops out, so the others can finish the queue.

Supply board-mapped GDDR6 addresses for B. The NoC routing, memory controller configuration, pin bindings, and board-level clock crossings belong to the board shell. The clocked GEMM design uses a dual-clock 2:1 architecture: `mlp_clk` runs the MACs (`mac`) at 600 MHz while `clk` runs the fabric logic (`engine`, `fabric`, `ddr4_arbiter`, and AXI4 interfaces) at half speed (300 MHz), bridged inside `gemm`. A toggle hands each MAC to `mlp_clk`, and a queue of 16 results brings them back. The 400 MHz interface specification does not establish a fabric clock rate.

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

The build emits SystemVerilog in `build/rtl` and `build/clocked`. The generated files in `build/handoff` include the clocked array and the [ACE/Synplify scripts](fpga/vp815/README.md). The Python generators only wire ports, state registers and instances. Arithmetic and the AXI state machine live in [mac.x](dslx/math/mac.x) and [engine.x](dslx/core/engine.x).

## Arithmetic contract

For each 32-element block, multiply signed bytes, including −128, and reduce exactly in 21 signed bits. For finite E8M0 bytes a and b, multiply the integer sum by 2^(a+b−266). The adjustment includes two biases of 127 and two six-bit fractional fields. Round each block to FP24, then add to the accumulator in ascending K order and round again. A pair of blocks filled with byte 64 and scale 127 produces 32, encoded as `0x420000`.

FP24 uses sign, eight exponent bits with bias 127 and 15 stored fraction bits. Use nearest-even rounding, flush subnormal results to positive zero, and return signed infinity on overflow. A NaN scale or invalid sum returns `0x7fc000`. The [Python reference](reference/__init__.py) uses PyTorch for quantization and integer tensor products, plus arbitrary-precision integers for alignment. The scalar scoreboard implements the same contract independently of XLS. Quantization saturates to ±127. Raw −128 is also tested.

The [OCP MX format](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/) and [Achronix UG088](https://www.achronix.com/sites/default/files/docs/Speedster7t_Machine_Learning_Processor_User_Guide_UG088.pdf) inform the model. The reduction order and special-case choices require comparison against the selected vendor configuration.

## Dataflow and buffers

An engine computes its share of C in tiles of up to `TILE_ROWS` rows and 16 columns, and each tile in segments of up to 1024 elements of K. For each segment it reads the B weights of every column once and holds them while the rows of A stream past. Each beat of A meets all 16 columns before the next one arrives.

A buffer holds one partial sum for each output of the tile. A sum adds its blocks in ascending K order, one segment after another, so the result is the same as computing each output on its own. The sums of a tile take turns in the MAC, so a new MAC can start on every `clk` cycle with 16 columns. With fewer columns, the engine waits until a sum is ready.

| Buffer | One bank holds | With two banks, the other |
|---|---|---|
| Weights | 16 columns × 32 beats, and their scales | Fills with the next segment |
| Activations | 1 row × 32 beats, and its scales | Fills with the next row |
| Partial sums | `TILE_ROWS` × 16 FP24 values | Is written to C |

Two CMake options set the size of the buffers, and two set how C is written:

| Option | Default | Effect |
|---|---|---|
| `TILE_ROWS` | 64 | Rows of A that use the weights before they are replaced, from 1 to 64. Each weight is read once per `TILE_ROWS` rows. Fewer rows need a smaller buffer of partial sums |
| `BUFFER_BANKS` | 2 | 2 turns on double buffering. 1 halves the buffers, but the MAC then waits while they fill and while C is written |
| `PACK_WRITES` | 1 | 1 packs neighbouring values of C into one beat. 0 writes each value on its own |
| `MERGE_WRITES` | 0 | 1 makes the [DDR4 arbiter of the TC array](#tc32-memory-topology) merge the writes of different pairs of TCs to one 64-byte line |

For example, `tox -e sim -- -DTILE_ROWS=16 -DBUFFER_BANKS=1` builds and tests a smaller engine. The results are the same with every setting. `BUFFER_BANKS` also sets the number of line buffers in the pair router.

Each beat of A is read once per 16 columns.

An engine writes the sums of a tile row by row. It packs each value into the beat that goes on the bus next, and keeps the beat open while the next value of the tile belongs in it too. A value that crosses a beat boundary is split between two beats. A beat never waits for the next tile. Values that are next to each other in C can also come from different engines. With `MERGE_WRITES`, the [TC array](#tc32-memory-topology) merges those of different pairs that wait to be written at the same time. Each port of an array writes on its own.

The buffers are written as synchronous RAMs in [gemm.v.in](rtl/gemm.v.in). Their mapping to block RAM has not been checked in synthesis.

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

Pad the final K block with zeros and allocate through the last aligned output beat. Writes use byte strobes. AXI uses one beat per write, which can hold several values of C, with ID zero, and one or two beats per read. A read never crosses a 64-byte line. The three bits of its ID are the bank it fills, whether it reads scales, and whether they are for B. Reads with different IDs can finish in any order. The testbench models transactional memory with randomized backpressure. It does not model shared NoC contention or DRAM bank timing.

## Verification and coverage

The CPU GEMM cases are in [tests/test_reference.py](tests/test_reference.py). The default suite compares full matrices on selected operators, then exercises the first tile at full K for every named descriptor in both modes. Each case starts from reset, and a separate test runs requests back to back without one. Repeated layers share descriptors. Attention examples are representative. A live model graph has not been traced.

```sh
python -m pytest sim/test_sim.py::test_clocked --op indexer.weights_proj --rows 8
```

After a build, and with both environments active, this command checks every output on a chosen shape. `--op all` requests full runs for the complete inventory and can take a very long time. Add `--build-dir` to use a build folder other than `build`. The smoke simulation also runs a deliberate mismatch and passes only if the check catches it. Add `-s` to print the cycles and bytes of each request.

The GEMM and TC simulations also check the exact number of bytes or beats moved. The exception is the number of writes of the TC array with `MERGE_WRITES`, which depends on timing. It must be at least the number of 64-byte lines of C and at most the number of beats that the engines send. In the two timed jobs, merging must also save writes if there is more than one pair of TCs. Cycle limits are the counts measured when they were set, plus about 10% for TC32, so a slower engine fails. They apply to the clocked engine, the four-port array and TC32 with the default `MAC_STAGES`, `TILE_ROWS`, `BUFFER_BANKS` and `PACK_WRITES`. The TC32 limits also need the default `NUM_TC` and `MERGE_WRITES`. The limits are off for other settings and for vendor MACs. If a slowdown is intended, update the limits in [check_gemm.py](sim/check_gemm.py), [check_gemm_array.py](sim/check_gemm_array.py) or [check_tc.py](sim/check_tc.py).

The port simulation gives each port its own memory bank. The ports divide each job themselves and write one shared C, which is checked in full. The four-port array in `build/handoff` is a separate comparison baseline. AXI_PORTS changes only that baseline. No maximum-throughput claim is made.

## Vendor validation

The exported clocked MAC is an XLS behavioral implementation. The synthesis scripts target the device and allow inspection of inferred resources. The XLS ASAP7 delay model partitions logic into stages and supplies no FPGA timing guarantee.

To replay tests with a vendor model, supply a self-contained Verilator-compatible file defining `mac` with the same pins as `build/clocked/mac.sv`. Accept one input on each `in_valid` pulse, then return a single `out_valid` pulse and FP24 `out` at least one cycle later. A new input can arrive on every second `mlp_clk` cycle, before earlier outputs, so the model must be pipelined and return its outputs in order. Its latency may vary from one input to the next. Up to 16 can be in flight. The adapter must implement both the scaled dot and FP24 addition and handle reset. Use the vendor installation to resolve any encrypted library dependencies before simulation.

```sh
cmake -G Ninja -S . -B build -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DVENDOR_MAC=/absolute/path/to/mac.sv
cmake --build build --target vendor_check
```

The optional target substitutes that file only in the verification build. It was exercised with a second XLS pipeline depth. No proprietary model is bundled. A vendor primitive adapter, ACE license, VP815 board shell and NoC bindings are site-specific.
