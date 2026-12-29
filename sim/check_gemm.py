"""Run GEMM jobs on one engine, and compare every byte of C with the reference."""

import random

import acx
import cocotb
import cocotb.triggers
import torch
from memory import (
    BEAT_BYTES,
    DESCRIPTOR_BYTES,
    FP24,
    MXINT8,
    QUEUE,
    Memory,
    c_image,
    serve,
    tick,
)

from reference import gemm, quantize

# With stalls, the memory picks an ID at random for every beat. So the weights that the MAC needs
# share the port with those of the next bank.
STALL_SLOWDOWN = 1.8
FP24_BYTES = 3
TILE_ROWS = int(cocotb.plusargs["tile_rows"])
BUFFER_BANKS = int(cocotb.plusargs["buffer_banks"])
TILE_COLUMNS = 32
SEGMENT_BLOCKS = 32
# The log2 of the columns of C that one engine takes together
UNIT_BITS = {FP24: 0, MXINT8: 5}
SLOW_MEMORY = 60
# One column to more than a beat of scales in a row, and more than a tile each way
MXINT8_SIZES = (
    (3, 1, 65),
    (2, 31, 65),
    (2, 32, 65),
    (2, 33, 65),
    (3, 129, 33),
    (2, 1024, 33),
    (2, 1056, 33),
    (65, 33, 1057),
)


def shapes(m: int) -> dict[str, tuple[int, int, int]]:
    """GLM operator dimensions for m text tokens and 1024 image patches."""
    if m < 1:
        raise ValueError("rows must be positive")
    return {
        "eh_proj": (m, 4096, 8192),
        "hc_attn_fn": (m, 24, 16384),
        "hc_ffn_fn": (m, 24, 16384),
        "indexer.index_kpool_compress_gate": (m, 128, 4096),
        "indexer.weights_proj": (m, 32, 4096),
        "indexer.wk": (m, 128, 4096),
        "indexer.wq_b": (m, 4096, 1536),
        "linear.o_proj": (m, 4096, 8192),
        "lm_head": (m, 154880, 4096),
        "mla.o_proj": (m, 4096, 16384),
        "mlp.down_proj": (m, 4096, 12288),
        "mlp.experts.down_proj": (m, 4096, 2048),
        "mlp.experts.gate_proj": (m, 2048, 4096),
        "mlp.experts.up_proj": (m, 2048, 4096),
        "mlp.gate": (m, 288, 4096),
        "mlp.gate_proj": (m, 12288, 4096),
        "mlp.shared_experts.down_proj": (m, 4096, 2048),
        "mlp.shared_experts.gate_proj": (m, 2048, 4096),
        "mlp.shared_experts.up_proj": (m, 2048, 4096),
        "mlp.up_proj": (m, 12288, 4096),
        "self_attn.b_proj": (m, 64, 4096),
        "self_attn.f_a_proj": (m, 128, 4096),
        "self_attn.f_b_proj": (m, 8192, 128),
        "self_attn.g_a_proj": (m, 128, 4096),
        "self_attn.g_b_proj": (m, 8192, 128),
        "self_attn.k_proj": (m, 8192, 4096),
        "self_attn.kv_a_proj_with_mqa": (m, 512, 4096),
        "self_attn.kv_b_proj": (m, 32768, 512),
        "self_attn.q_a_proj": (m, 1536, 4096),
        "self_attn.q_b_proj": (m, 16384, 1536),
        "self_attn.q_proj": (m, 8192, 4096),
        "self_attn.v_proj": (m, 8192, 4096),
        "visual.blocks.attn.proj": (1024, 1024, 1024),
        "visual.blocks.attn.qkv": (1024, 3072, 1024),
        "visual.blocks.mlp.down_proj": (1024, 1024, 4096),
        "visual.blocks.mlp.gate_proj": (1024, 4096, 1024),
        "visual.blocks.mlp.up_proj": (1024, 4096, 1024),
        "visual.downsample": (256, 4096, 4096),
        "visual.merger.down_proj": (256, 4096, 10240),
        "visual.merger.gate_proj": (256, 10240, 4096),
        "visual.merger.proj": (256, 4096, 4096),
        "visual.merger.up_proj": (256, 10240, 4096),
        "visual.patch_embed.proj": (1024, 1024, 1176),
        "indexer.scores": (m, 32, 128),
        "mla.scores": (m, 128, 256),
        "mla.values": (m, 256, 128),
        "linear.state_read": (m, 128, 128),
        "linear.state_update": (128, 128, 1),
        "visual.scores": (1024, 1024, 64),
        "visual.values": (1024, 64, 1024),
    }


def share(
    m: int, n: int, engine: int, engines: int, unit_bits: int
) -> tuple[range, range]:
    """Rows and columns of C that one engine of an array computes."""
    # Neighbouring units of 2**unit_bits columns. The first engines have one more if need be.
    least, more = divmod(-(-n >> unit_bits), engines)
    first = engine * least + min(engine, more)
    last = first + least + (engine < more)
    return range(m), range(min(first << unit_bits, n), min(last << unit_bits, n))


def write_beats(rows: range, cols: range, n: int, output: int) -> int:
    """Write beats of the engine that computes these rows and columns of a job's C."""
    if output == MXINT8:
        # The 32 bytes of each block, and then its scale
        return 2 * len(rows) * -(-len(cols) // 32)
    # A value that crosses a beat boundary needs a second write. C starts on a boundary.
    return sum(
        1 + (FP24_BYTES * (row * n + col) % BEAT_BYTES > BEAT_BYTES - FP24_BYTES)
        for row in rows
        for col in cols
    )


def traffic(rows: range, cols: range, n: int, k: int, output: int) -> tuple[int, int]:
    """Bytes one engine reads and writes for its rows and columns of a job.

    This leaves out the descriptor. The job's C has n columns. Each tile reads its rows of A
    and columns of B once, with their scales.
    """
    blocks = -(-k // 32)
    vector_beats = blocks + -(-blocks // SEGMENT_BLOCKS)
    weights = len(cols) * -(-len(rows) // TILE_ROWS)
    acts = len(rows) * -(-len(cols) // TILE_COLUMNS)
    reads = vector_beats * (weights + acts)
    return reads * BEAT_BYTES, write_beats(rows, cols, n, output) * BEAT_BYTES


def check_traffic(moved, parts, queue_bytes, k):
    """Compare the bytes that each port read and wrote with its share of the jobs."""
    for i, got in enumerate(moved):
        reads, writes = queue_bytes, 0
        for (m, n), _, output in parts:
            mine = share(m, n, i, len(moved), UNIT_BITS[output])
            job_reads, job_writes = traffic(*mine, n, k, output)
            reads += job_reads
            writes += job_writes
        assert got == (reads, writes), (
            f"port {i} read and write bytes {got}, expected {(reads, writes)}"
        )


def check_cycles(cycles: int, limit: int | None, stalls: bool) -> None:
    """Apply a limit, which holds only for the default build (see test_sim.py)."""
    if limit is None or "cycle_limits" not in cocotb.plusargs:
        return
    allowed = limit * STALL_SLOWDOWN if stalls else limit
    assert cycles <= allowed, f"took {cycles} cycles, limit {allowed:.0f}"


def inputs(rows, k, generator):
    elements, exponents = bytearray(), bytearray()
    batch = max(1, 1048576 // k)
    for first in range(0, rows, batch):
        values, scales = quantize(
            torch.randn(min(batch, rows - first), k, generator=generator)
        )
        scales = torch.nn.functional.pad(scales, (0, -scales.size(-1) % 32))
        elements.extend(values.numpy().tobytes())
        exponents.extend(scales.numpy().tobytes())
    return elements, exponents


def expected(a, b, k):
    """Return C as FP24 words. A and B are the elements and scales from `inputs`."""
    blocks = (k + 31) // 32
    stride = (blocks + 31) // 32 * 32

    def tensors(matrix):
        elements, scales = (torch.frombuffer(x, dtype=torch.uint8) for x in matrix)
        return elements.reshape(-1, blocks * 32), scales.reshape(-1, stride)[:, :blocks]

    return gemm(*tensors(a), *tensors(b)).reshape(-1).tolist()


def cut(m, n, bases, operands, jobs):
    """Cut a job into contiguous jobs by row, or by column if it has a single row."""
    a, b, sa, sb, c = bases
    for i in range(jobs):
        lo, hi = (edge * (n if m == 1 else m) // jobs for edge in (i, i + 1))
        if m == 1:
            step_b, step_sb = len(operands[1]) // n, len(operands[3]) // n
            yield (1, hi - lo), (a, b + lo * step_b, sa, sb + lo * step_sb, c + 3 * lo)
        else:
            step_a, step_sa = len(operands[0]) // m, len(operands[2]) // m
            yield (
                (hi - lo, n),
                (a + lo * step_a, b, sa + lo * step_sa, sb, c + 3 * n * lo),
            )


async def execute(
    d,
    size,
    decode,
    stalls,
    fault="",
    seed=815,
    sample=False,
    jobs=1,
    ports=None,
    latency=1,
    outputs=(FP24,),
):
    """Queue a job as `jobs` descriptors, serve the memory of every port and check C.

    The job is queued once for each format in `outputs`, each with its own C. Only FP24 can
    be cut into several descriptors. A fault fails the "fetch" of a descriptor, a data "read"
    or a "write", or adds a zeroed "descriptor" or one with an invalid "output" after the job.
    With `sample`, the run ends after the first tile.
    """
    assert jobs == 1 or MXINT8 not in outputs
    m, n, k = size
    ports = ports or [d]
    gen = torch.Generator().manual_seed(seed)
    # With full dimensions still on the DUT, allocate only the first tile.
    rows, cols = (min(m, TILE_ROWS), min(n, TILE_COLUMNS)) if sample else (m, n)
    a, sa = inputs(rows, k, gen)
    b, sb = inputs(cols, k, gen)
    words = expected((a, sa), (b, sb), k)
    # The C of each format follows the one before it, on a beat boundary.
    image, mask, starts = bytearray(), bytearray(), []
    for output in outputs:
        gap = bytes(-len(image) % BEAT_BYTES)
        image += gap
        mask += gap
        starts.append(len(image))
        data, due = c_image(words, rows, cols, output)
        image += data
        mask += due
    if sample:
        # Only the first tile of C is kept, and its rows are n values apart.
        memory = Memory(rows, FP24_BYTES * cols, FP24_BYTES * n, fault, sample)
    else:
        memory = Memory(1, len(mask), len(mask), fault, sample)
    bases = [
        memory.add(a, rows, m),
        memory.add(b, cols, n),
        memory.add(sa, rows, m),
        memory.add(sb, cols, n),
    ]
    parts = [
        (part, part_bases, output)
        for output, start in zip(outputs, starts)
        for part, part_bases in cut(
            m, n, [*bases, memory.end + start], (a, b, sa, sb), jobs
        )
    ]
    queue = b"".join(
        bytes(acx.gemm_descriptor(*part, k, decode, *part_bases, output=output))
        for part, part_bases, output in parts
    )
    if fault == "descriptor":
        queue += bytes(DESCRIPTOR_BYTES)
    if fault == "output":
        invalid = acx.gemm_descriptor(m, n, k, decode, *bases, memory.end, output=2)
        queue += bytes(invalid)
    memory.add_queue(queue)
    d.queue_base.value = QUEUE
    d.count.value = len(queue) // DESCRIPTOR_BYTES
    assert d.ready.value
    d.start.value = 1
    await tick(ports[0])
    d.start.value = 0
    timeout = 2000 + len(outputs) * m * n * (250 + 60 * ((k + 31) // 32))
    tasks = []
    for i, port in enumerate(ports):
        rng = random.Random(seed + i) if stalls else None
        tasks.append(cocotb.start_soon(serve(d, port, memory, rng, timeout, latency)))
    await cocotb.triggers.Combine(*tasks)
    cycles, rd_bytes, wr_bytes = zip(*(task.result() for task in tasks))
    if fault in ("fetch", "read", "write"):
        return
    memory.check_c(image, mask)
    # The engine is already reading the next tile when a sample ends.
    if not sample:
        check_traffic(list(zip(rd_bytes, wr_bytes)), parts, len(queue), k)
    result = {
        "shape": size,
        "decode": decode,
        "stalls": stalls,
        "seed": seed,
        "cycles": max(cycles),
        "macs": len(outputs) * rows * cols * k,
        "read_bytes": sum(rd_bytes),
        "write_bus_bytes": sum(wr_bytes),
        "outputs": len(outputs) * rows * cols,
        "sampled": sample,
    }
    cocotb.log.info("%s", result)
    return result


async def reset(d):
    torch.set_num_threads(1)
    for pin in [
        "start",
        "arready",
        "awready",
        "wready",
        "rvalid",
        "rlast",
        "rdata",
        "rresp",
        "bvalid",
        "bresp",
        "rid",
        "bid",
    ]:
        getattr(d, pin).value = 0
    d.clk.value = 0
    if hasattr(d, "mlp_clk"):
        d.mlp_clk.value = 0
    d.queue_base.value = d.count.value = 0
    if hasattr(d, "all_done"):
        d.all_done.value = 1
    d.rst.value = 1
    await tick(d)
    d.rst.value = 0
    await tick(d)


def full_cases() -> dict[str, tuple[tuple[int, int, int], bool, int, int | None]]:
    """Shape, decode mode, format of C and cycle limit without stalls for each full request."""
    selected = cocotb.plusargs.get("op")
    if not selected:
        return {
            "tail": ((3, 11, 97), False, FP24, 249),
            "scale_boundary": ((1, 3, 1057), True, FP24, 461),
            "state_read_prefill": (shapes(2)["linear.state_read"], False, FP24, 1279),
            "state_read_decode": (shapes(1)["linear.state_read"], True, FP24, 839),
            "weights_proj": (shapes(1)["indexer.weights_proj"], True, FP24, 5431),
            "tiles": ((67, 33, 1057), False, FP24, 95398),
            # One block of K, so that C takes longer to write than to compute
            "mxint8_writes": ((64, 128, 32), False, MXINT8, 10581),
        }
    rows = int(cocotb.plusargs["rows"])
    cases = {
        op: (size, rows == 1, FP24, None)
        for op, size in shapes(rows).items()
        if selected in ("all", op)
    }
    if not cases:
        raise ValueError(f"Unknown operator {selected}")
    return cases


def named(values):
    """Show each value in the test name. By default cocotb shows only its index."""
    return [cocotb.Param(value, name=value) for value in values]


FULL_CASES = full_cases()
OP_SELECTED = "op" in cocotb.plusargs


@cocotb.test(skip=OP_SELECTED)
async def sequence_without_reset(d):
    """Rejected and failed requests leave nothing behind for the ones that follow."""
    await reset(d)
    # The count is still zero, so this must not reach the bus.
    d.start.value = 1
    await tick(d)
    assert (
        d.done.value and d.error.value and not d.arvalid.value and not d.awvalid.value
    )
    d.start.value = 0
    await tick(d)
    for fault in ("fetch", "read", "write", "descriptor", "output"):
        await execute(d, (1, 1, 32), True, True, fault)
        await execute(d, (5, 40, 1057), False, True, fault, latency=SLOW_MEMORY)
        # Slow responses, so a write can fail while the bytes of a later row are gathered.
        await execute(d, (5, 40, 65), False, True, fault, outputs=(MXINT8,))
    for seed, case in enumerate(("tail", "scale_boundary", "state_read_decode")):
        size, decode, _, _ = FULL_CASES[case]
        for stalls in (False, True):
            await execute(d, size, decode, stalls, seed=seed)


@cocotb.test(skip=OP_SELECTED)
@cocotb.parametrize(decode=[False, True], stalls=[False, True])
async def queued_jobs(d, decode, stalls):
    """One engine computes the same C from several smaller jobs as from a whole one."""
    await reset(d)
    size = (1, 192, 65) if decode else (5, 64, 33)
    await execute(d, size, decode, stalls, jobs=3)


@cocotb.test()
@cocotb.parametrize(case=named(FULL_CASES), stalls=[False, True])
async def full_matrix(d, case, stalls):
    size, decode, output, limit = FULL_CASES[case]
    await reset(d)
    result = await execute(d, size, decode, stalls, outputs=(output,))
    check_cycles(result["cycles"], limit, stalls)


@cocotb.test(skip=OP_SELECTED)
@cocotb.parametrize(stalls=[False, True])
async def mxint8_output(d, stalls):
    await reset(d)
    for size in MXINT8_SIZES:
        await execute(d, size, False, stalls, outputs=(MXINT8,))


@cocotb.test(skip=OP_SELECTED)
@cocotb.parametrize(stalls=[False, True])
async def mixed_formats(d, stalls):
    """One queue holds FP24 and MXINT8 jobs, each with its own C."""
    await reset(d)
    await execute(d, (5, 65, 97), False, stalls, outputs=(FP24, MXINT8, MXINT8, FP24))


# With one row per tile, the reads take longer than the MACs, so buffering cannot hide latency.
@cocotb.test(skip=OP_SELECTED or BUFFER_BANKS == 1 or TILE_ROWS == 1)
async def slow_memory(d):
    """Double buffering hides the latency of the memory once the buffers are full."""
    await reset(d)
    size = (64, 64, 1024)
    fast = await execute(d, size, False, False)
    slow = await execute(d, size, False, False, latency=SLOW_MEMORY)
    assert slow["cycles"] < fast["cycles"] + 5 * SLOW_MEMORY


def tile_cases() -> dict[str, tuple[int, int, int]]:
    """Each distinct operator shape with one and two rows of text, by its first operator."""
    names = {}
    for rows in (1, 2):
        for op, size in shapes(rows).items():
            names.setdefault(size, f"{op}/rows={size[0]}")
    return {name: size for size, name in names.items()}


TILE_CASES = tile_cases()


@cocotb.test(skip=OP_SELECTED)
@cocotb.parametrize(case=named(TILE_CASES))
async def first_tile(d, case):
    size = TILE_CASES[case]
    await reset(d)
    await execute(d, size, size[0] == 1, False, sample=True)
