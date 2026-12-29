# MXINT8 GEMM for Achronix VP815

This project computes C = A × B with MXINT8 inputs and either packed FP24 or MXINT8 outputs. An MXINT8 output can be the A of the next job. A single generated design accepts runtime M, N, K and prefill or decode commands. The release includes RTL simulation and an AC7t1500 synthesis handoff. Physical MLP mapping, board bandwidth, and timing remain unverified.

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
| 0x14 | u32 `output` | Format of C: 0 for packed FP24, 1 for [MXINT8](#mxint8-output) |
| 0x18 | u64 `a_base` | DDR4 offset of A |
| 0x20 | u64 `b_base` | Offset of B in every GDDR6 channel |
| 0x28 | u64 `sa_base` | DDR4 offset of the A scales |
| 0x30 | u64 `sb_base` | Offset of the B scales in every GDDR6 channel |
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

The primary export is `build/tc32`. It instantiates 32 behavioral tensor cores. Each core has 8 clocked multiply-accumulate units (MACs) with FP24 feedback, which [instantiate Achronix MLP72 macros](#mlp72-macros). That is 1,280 MLP72s, half of the device. These are project-defined TCs. The proprietary Achronix TC microarchitecture remains unverified.

[The design of a core](docs/eight-mac-core.md) explains why it has this shape, how fast it is and what still limits it.

| Traffic | Path | Assignment |
|---|---|---|
| B weight bytes and E8M0 scales | GDDR6 via 64 horizontal AXI NAPs | TC i uses readers 2i and 2i+1 |
| Descriptors | DDR4 Direct Connect | One 64-byte line per job, at queue_base |
| A activation bytes | DDR4 Direct Connect | Shared 512-bit AXI4 port |
| A E8M0 scales | DDR4 Direct Connect | Separate array at sa_base |
| C as packed FP24 or MXINT8 | DDR4 Direct Connect | Assumed output location, with byte strobes |
| Remaining 16 horizontal NAPs | Unallocated | No connections in this design |

GDDR6 holds B and its scales, in separate arrays at b_base and sb_base. Everything else is in DDR4.

GDDR6 has 16 channels, and TCs 2c and 2c + 1 read only from channel c. The host must store each column of B, and its scales, in the channel of the TC that uses it:

```
U        = 1 for FP24 output, 32 for MXINT8 output
units    = ceil(N / U)
first(i) = min(N, U * (i * (units / 32) + min(i, units % 32)))    whole-number division
channel c holds columns first(2c) to first(2c + 2) - 1, in order
address  = control_id[c] << 33 | (b_base + (column - first(2c)) * stride)
```

The scales follow the same rule with sb_base and their own stride. Both bases are the same in every channel, and both must be below 1 GB, the size of a channel. The control IDs of channels 0 to 15 are 12, 13, 4, 5, 0, 1, 8, 9, 15, 14, 7, 6, 3, 2, 11 and 10 ([UG091 v3.2, p. 28](https://achronix.com/sites/default/files/docs/Speedster7t_GDDR6_User_Guide_UG091_3.pdf)). The placement depends on N and `output`, and on the number of TCs if the build has fewer than 32. So jobs with different `output` can share one copy of B only if N is a multiple of 1024, apart from a few other sizes such as 1 and 2.

[UG096, pp. 36–37](https://www.achronix.com/sites/default/files/docs/Speedster7t_DDR_User_Guide_UG096_1.pdf#page=36) describes the direct DDR4 port. [UG089, p. 15](https://www.achronix.com/sites/default/files/docs/Speedster7t_2D_Network_on_Chip_User_Guide_UG089_0.pdf#page=15) describes the horizontal NAPs. The [VP815 brief, p. 3](https://www.achronix.com/sites/default/files/docs/VectorPath_815_Accelerator_Card_Bittware_PB998_0.pdf#page=3) lists onboard DDR4 and GDDR6.

Each TC reads B with two readers, one for each of its NAPs. They take turns by 512-byte lines, and by columns for the scales. A read is a burst of up to 16 beats, and each reader has up to 16 in flight. Those are the most that a NAP allows with one ID ([UG089, pp. 40 and 43](https://www.achronix.com/sites/default/files/docs/Speedster7t_2D_Network_on_Chip_User_Guide_UG089_0.pdf)). The weight buffer takes one beat per `mlp_clk` cycle, so both can deliver in the same `clk` cycle, neither waits for the other, and no beat is ever refused.

[The pair router](dslx/core/fabric.x) connects two TCs to DDR4. Each pair of TCs shares one internal client of [the DDR4 arbiter](dslx/core/ddr4_arbiter.x), with two buffers of one 64-byte line each, so one line can arrive while the other goes to the TCs. The arbiter rotates among 16 internal clients and keeps up to 64 reads and 64 writes in flight. Every DDR4 read covers one 64-byte line at most.

The arbiter broadcasts the reads that several TCs share. It waits until every TC that needs a line has asked for it, reads it once, and sends it to all of them. All TCs share the descriptors, A and its scales. A TC that fails drops out, so the others can finish the queue.

The array puts the control ID of the channel into every GDDR6 address. The NoC routing, memory controller configuration, pin bindings, and board-level clock crossings belong to the board shell. The clocked GEMM design uses a dual-clock 2:1 architecture: `mlp_clk` runs the MACs (`mac`) at 600 MHz while `clk` runs the fabric logic (`engine`, `fabric`, `ddr4_arbiter`, and AXI4 interfaces) at half speed (300 MHz), bridged inside `gemm`. A step that starts on one `clk` cycle keeps the MACs busy for two `mlp_clk` cycles. The sums stay on `mlp_clk`, and only a count of finished steps crosses back. The 400 MHz interface specification does not establish a fabric clock rate.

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

## MXINT8 output

A job with `output` 1 converts C to MXINT8 while it writes it. The result is the same as `quantize` in the [Python reference](reference/__init__.py) gives for the FP24 values, bit for bit.

A block is 32 neighbouring values in one row of C. The last block of a row is padded with zeros. Its scale byte is the largest FP24 exponent field in the block. A block of zeros has scale 0. A block with a NaN or an infinity has scale 255, and all its bytes are 0. [mxint8.x](dslx/math/mxint8.x) rounds each value to the nearest int8, with ties to even, and clamps it to ±127.

The next job can read this C as its A:

| Field of the next job | Value |
|---|---|
| `a_base` | `c_base` |
| `sa_base` | `c_base` + M × 32 × ceil(N / 32) |
| `k` | N |

The scales follow the last row of data, so allocate M × 32 × (ceil(N / 32) + ceil(N / 1024)) bytes at `c_base`. The engine writes one scale byte per block and leaves the rest of the scale rows as they were.

[mxint8.x](dslx/math/mxint8.x) also converts FP32, BF16 and FP16, and rounds each of them once, from the full input value. The scale is then the largest exponent field of the values as FP32. No job uses these formats yet. The sums of a GEMM are always FP24, and A must already be MXINT8 in DDR4.

Keep FP24 for a result that the host still has to process, such as the input of an activation function or a softmax. The converter does not lay out C for use as B, which is stored by column.

One core computes whole blocks, so a job hands out its columns in units of 32. This has two effects:

- **Idle cores.** With fewer than 32 units, some cores have no work. With N = 512, only 16 of 32 cores do.
- **Another placement of B.** The host must [place B in GDDR6](#tc32-memory-topology) by units of 32.

## MLP72 macros

[mac.v.in](rtl/mac.v.in) instantiates the macros of Achronix's MLP72 libraries, so the MAC does not depend on synthesis to infer an MLP72. If the libraries are missing, the build stops.

| Macro | Per MAC, of 8 in a core | Work | Sites, from [UG086 v2.0](https://www.achronix.com/sites/default/files/docs/Speedster7t_Component_Library_User_Guide_UG086.pdf#page=187) |
|---|---|---|---|
| `ACX_INT_MULT_ADD` | 4 | Sum of 8 signed INT8 products | 1 MLP72 each, and 1 BRAM72K site each as a route-through |
| `ACX_FP_ADD` | 1 | FP24 accumulation | 1 MLP72 |

[mac.x](dslx/math/mac.x) holds the logic between them, which no macro covers. It adds the four sums, scales and rounds the block to FP24, and handles NaN, which the MLP72 turns into infinity. XLS compiles it into fabric logic.

The site counts come from the documentation, not from a synthesis report. Every macro register is on in the clocked MAC, because UG086 says that maximum speed needs them. A sum waits for its last result before it adds the next block, so MAC latency slows a tile with [few sums](#dataflow-and-buffers).

## Dataflow and buffers

An engine computes its share of C in tiles of up to `TILE_ROWS` rows and 32 columns, and each tile in segments of up to 1024 elements of K. For each segment it reads the B weights of every column once and holds them while the rows of A stream past, in groups of up to 8.

The work is cut into steps. A step multiplies one 32-element block of one row with 16 columns, and one can start on every `clk` cycle. The 8 MACs of an engine, its lanes, each take two of the columns. The steps of a group go through the two halves of the tile, then the rows, then the blocks of K.

A buffer holds one partial sum for each output of the tile. A sum adds its blocks in ascending K order, one segment after another, so the result is the same as computing each output on its own. A sum can be used again after 8 `clk` cycles. So the engine never waits for one if a group has 8 steps per block: 4 rows of more than 16 columns, or 8 rows of 16 or fewer. The last two groups of a tile share their rows evenly, because a small group would wait. At most 16 steps are in flight.

| Buffer | One bank holds | With two banks, the other |
|---|---|---|
| Weights | 32 columns × 32 beats, and their scales | Fills with the next segment |
| Activations | 8 rows × 32 beats, and their scales | Fills with the next group of rows |
| Partial sums | `TILE_ROWS` × 32 FP24 values, and one scale byte per row | Is written to C |

Two CMake options set the size of the buffers:

| Option | Default | Effect |
|---|---|---|
| `TILE_ROWS` | 64 | Rows of A that use the weights before they are replaced, from 1 to 64. Each weight is read once per `TILE_ROWS` rows. Fewer rows need a smaller buffer of partial sums, but 64 rows take no more block RAMs than 16 |
| `BUFFER_BANKS` | 2 | 2 turns on double buffering. 1 halves the buffers, but the MACs then wait while they fill and while C is written |

For example, `tox -e sim -- -DTILE_ROWS=16 -DBUFFER_BANKS=1` builds and tests a smaller engine. The results are the same with every setting. `BUFFER_BANKS` also sets the number of line buffers in the pair router.

Each beat of A is read once per 32 columns.

The MACs finish all columns of a row before they start the next row. A running maximum of their exponents is therefore the row's scale before the engine reads the first sum. The converter needs no buffer beyond that byte per row and the 32-byte beat that it fills for C.

The buffers are written as synchronous RAMs in [gemm.v.in](rtl/gemm.v.in). Their mapping to block RAM has not been checked in synthesis.

## Command and memory layout

In the separate baseline build, each of the four engines has its own 256-bit AXI4 master. Change the count with `cmake -G Ninja -S . -B build -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DAXI_PORTS=4` and rebuild. Array ports concatenate engine 0 into the least significant bits. All AXI/command ports share rising-edge `clk` (300 MHz target) and synchronous active-high `rst`, while the MACs run on `mlp_clk` (600 MHz target, 2× `clk`, with aligned rising edges). Reset the memory peer too if abandoning in-flight transactions.

The engines of an array share one queue of [descriptors](#descriptors). Raise `start` while `ready` is high, with the queue's 64-byte-aligned address on `queue_base` and the number of descriptors on `count`. Every engine reads each descriptor as one two-beat burst and computes its own share of the job. Each engine takes a run of neighbouring columns and all rows. Columns are handed out in units of 1 for FP24 output and 32 for MXINT8 output. The first engines take one unit more if the units do not divide evenly. With fewer units than engines, some engines have nothing to do. E comes from the build and need not be a power of two.

Each engine runs the queue in order, and starts a job only after all its writes of the job before have been acknowledged. Whether a job can read what an earlier job in the queue writes depends on the array:

- **TC array.** It can. All cores share the read of each descriptor, so no core starts a job until every core has finished the one before. A core that has failed no longer counts, but then the queue ends with `error`.
- **Four-port array.** It cannot. Its engines do not wait for each other between jobs.

`done` rises when every engine has finished. A `gemm` used on its own needs `all_done` tied high.

An engine stops at its first failure. The others finish the queue, then `done` rises with `error`. The engines reject a zero `count`, a misaligned queue, an unknown `kernel`, a `decode` or `output` above 1, a zero dimension and a base that is not 32-byte aligned. Those of `tc32` also reject a DDR4 offset of 2^40 or more, and a b_base or sb_base of 1 GB or more. Failed AXI responses are also errors. Results of earlier descriptors and partial writes can remain after an error. Wait for `ready` before the next `start`. Allocate disjoint ranges and prevent address overflow.

| Base | Storage order | Stride in bytes |
|---|---|---|
| a_base | A rows | 32 × ceil(K / 32) |
| b_base | B columns | 32 × ceil(K / 32) |
| sa_base | A scales per row | 32 × ceil(K / 1024) |
| sb_base | B scales per column | 32 × ceil(K / 1024) |
| c_base, `output` 0 | C rows, little-endian FP24 | 3 × N |
| c_base, `output` 1 | C rows, int8 | 32 × ceil(N / 32) |
| c_base + M × 32 × ceil(N / 32), `output` 1 | C scales per row | 32 × ceil(N / 1024) |

Pad the final K block with zeros and allocate through the last aligned output beat. Writes use byte strobes. An MXINT8 block takes two writes, one 32-byte beat of data and one byte of scale. AXI uses one beat per write, with ID zero, one or two beats per read of A, and up to 16 per read of B. A read of A never crosses a 64-byte line, and one of B never crosses a 512-byte line. So bursts are longest if b_base and the stride of B are multiples of 512 bytes. The low bit of its ID tells whether it is for B. The other two are the bank it fills and whether it reads scales if it is for A, and the reader that asks if it is for B. On the NAPs of `tc32`, every ID is zero. Reads with different IDs can finish in any order. The testbench models transactional memory with randomized backpressure. It does not model shared NoC contention or DRAM bank timing.

## Verification and coverage

The CPU GEMM cases are in [tests/test_reference.py](tests/test_reference.py). The default suite compares full matrices on selected operators, then exercises the first tile at full K for every named descriptor in both modes. Each case starts from reset, and a separate test runs requests back to back without one. Repeated layers share descriptors. Attention examples are representative. A live model graph has not been traced.

```sh
python -m pytest sim/test_sim.py::test_clocked --op indexer.weights_proj --rows 8
```

After a build, and with both environments active, this command checks every output on a chosen shape. `--op all` requests full runs for the complete inventory and can take a very long time. Add `--build-dir` to use a build folder other than `build`. The smoke simulation also runs a deliberate mismatch and passes only if the check catches it. Add `-s` to print the cycles and bytes of each request.

The GEMM and TC simulations also check the exact number of bytes or beats moved. Cycle limits are the counts measured when they were set, plus about 10% for TC32, so a slower engine fails. They apply to the clocked engine, the four-port array and TC32 with the default `MAC_STAGES`, `TILE_ROWS` and `BUFFER_BANKS`, and are off for other settings and for vendor MACs. If a slowdown is intended, update the limits in [check_gemm.py](sim/check_gemm.py), [check_gemm_array.py](sim/check_gemm_array.py) or [check_tc.py](sim/check_tc.py).

The port simulation gives each port its own memory bank. The ports divide each job themselves and write one shared C, which is checked in full. The four-port array in `build/handoff` is a separate comparison baseline. AXI_PORTS changes only that baseline. No maximum-throughput claim is made.

## Vendor validation

No part of this design has been through Synplify Pro or ACE. After synthesis, compare the MLP72 count in the utilization report with [MLP72 macros](#mlp72-macros). The XLS ASAP7 delay model partitions the fabric logic into stages and supplies no FPGA timing guarantee.

ACE puts its own library folder on the include path for synthesis. The simulations use the stand-ins in [sim/acx](sim/acx) instead. They follow the documented behavior in UG086 and UG088, and they are not Achronix's models. To simulate with Achronix's own files, set `SIM_INCLUDE_DIRS` to the `libraries` folder of an ACE installation. Encrypted files may need another simulator, which `SIM` selects.

```sh
cmake -G Ninja -S . -B build -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DSIM_INCLUDE_DIRS=/path/to/ace/libraries
```

To replay the tests with a different MAC, supply a self-contained Verilator-compatible file defining `mac` with the same pins as `build/clocked/mac.sv`. Accept one input on each `in_valid` pulse, then return a single `out_valid` pulse and FP24 `out` at least one cycle later. A new input can arrive on every `mlp_clk` cycle, so the model must be pipelined, with a latency that is the same for every input. The engine measures the latency, so its value does not matter. Up to 32 inputs can be in flight in each lane. The adapter must implement both the scaled dot and FP24 addition and handle reset. Use the vendor installation to resolve any encrypted library dependencies before simulation.

```sh
cmake -G Ninja -S . -B build -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DVENDOR_MAC=/absolute/path/to/mac.sv
cmake --build build --target vendor_check
```

The optional target substitutes that file only in the verification build. It was exercised with a second XLS pipeline depth. No proprietary model is bundled. An ACE license, VP815 board shell and NoC bindings are site-specific.
