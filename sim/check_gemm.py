"""Run GEMM jobs on one engine, and compare every value of C with the reference."""

import random
from itertools import groupby

import acx
import cocotb
import cocotb.triggers
import torch
from memory import BEAT_BYTES, DESCRIPTOR_BYTES, QUEUE, Memory, serve, tick

from reference import gemm, quantize

STALL_SLOWDOWN = 1.65
FP24_BYTES = 3
TILE_ROWS = int(cocotb.plusargs["tile_rows"])
BUFFER_BANKS = int(cocotb.plusargs["buffer_banks"])
PACK_WRITES = int(cocotb.plusargs["pack_writes"])
TILE_COLUMNS = 16
SEGMENT_BLOCKS = 32
SLOW_MEMORY = 60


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


def share(m: int, n: int, engine: int, engines: int) -> tuple[range, range]:
    """Rows and columns of C that one engine of an array computes."""
    if m >= engines or m >= n:
        return range(engine, m, engines), range(n)
    return range(m), range(engine, n, engines)


def written_beats(rows: range, cols: range, first: int, n: int) -> int:
    """Beats that one engine writes for its rows and columns of a job.

    A value of C is in one beat, or in two if it crosses a boundary. With packing, the
    parts that follow each other in one beat of a tile are written together.
    """
    total = 0
    for top in range(0, len(rows), TILE_ROWS):
        for left in range(0, len(cols), TILE_COLUMNS):
            beats = []
            for row in rows[top:][:TILE_ROWS]:
                for col in cols[left:][:TILE_COLUMNS]:
                    byte = FP24_BYTES * (first + row * n + col)
                    last = byte + FP24_BYTES - 1
                    beats += sorted({byte // BEAT_BYTES, last // BEAT_BYTES})
            total += len(list(groupby(beats))) if PACK_WRITES else len(beats)
    return total


def traffic(rows: range, cols: range, first: int, n: int, k: int) -> tuple[int, int]:
    """Bytes one engine reads and writes for its rows and columns of a job.

    This leaves out the descriptor. The job's C starts at word `first` of a matrix with
    n columns. Each tile reads its rows of A and columns of B once, with their scales.
    """
    blocks = -(-k // 32)
    vector_beats = blocks + -(-blocks // SEGMENT_BLOCKS)
    weights = len(cols) * -(-len(rows) // TILE_ROWS)
    acts = len(rows) * -(-len(cols) // TILE_COLUMNS)
    reads = vector_beats * (weights + acts)
    return reads * BEAT_BYTES, written_beats(rows, cols, first, n) * BEAT_BYTES


def check_traffic(moved, parts, queue_bytes, memory, k):
    """Compare the bytes that each port read and wrote with its share of the jobs."""
    for i, got in enumerate(moved):
        reads, writes = queue_bytes, 0
        for (m, n), bases in parts:
            first = (bases[-1] - memory.end) // 3
            mine = share(min(m, memory.rows), min(n, memory.cols), i, len(moved))
            job_reads, job_writes = traffic(*mine, first, memory.n, k)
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


def assert_fp24_equal(got: list[int], want: list[int]) -> None:
    wrong = [
        (i, hex(g), hex(w))
        for i, (g, w) in enumerate(zip(got, want, strict=True))
        if g != w
    ]
    assert not wrong, f"{len(wrong)} of {len(want)} words differ: {wrong[:4]}"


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
):
    """Queue a job as `jobs` descriptors, serve the memory of every port and check C.

    A fault fails the "fetch" of a descriptor, a data "read" or a "write", or adds
    a zeroed "descriptor" after the job. With `sample`, the run ends after the first tile.
    """
    m, n, k = size
    ports = ports or [d]
    gen = torch.Generator().manual_seed(seed)
    # With full dimensions still on the DUT, allocate only the first tile.
    rows, cols = (min(m, TILE_ROWS), min(n, TILE_COLUMNS)) if sample else (m, n)
    a, sa = inputs(rows, k, gen)
    b, sb = inputs(cols, k, gen)
    memory = Memory(rows, cols, n, fault, sample)
    bases = [
        memory.add(a, rows, m),
        memory.add(b, cols, n),
        memory.add(sa, rows, m),
        memory.add(sb, cols, n),
        memory.end,
    ]
    parts = list(cut(m, n, bases, (a, b, sa, sb), jobs))
    queue = b"".join(
        bytes(acx.gemm_descriptor(*part, k, decode, *part_bases))
        for part, part_bases in parts
    )
    if fault == "descriptor":
        queue += bytes(DESCRIPTOR_BYTES)
    memory.add_queue(queue)
    d.queue_base.value = QUEUE
    d.count.value = len(queue) // DESCRIPTOR_BYTES
    assert d.ready.value
    d.start.value = 1
    await tick(ports[0])
    d.start.value = 0
    timeout = 2000 + m * n * (250 + 60 * ((k + 31) // 32))
    tasks = []
    for i, port in enumerate(ports):
        rng = random.Random(seed + i) if stalls else None
        tasks.append(cocotb.start_soon(serve(d, port, memory, rng, timeout, latency)))
    await cocotb.triggers.Combine(*tasks)
    cycles, rd_bytes, wr_bytes = zip(*(task.result() for task in tasks))
    if fault in ("fetch", "read", "write"):
        return
    assert_fp24_equal(memory.words(), expected((a, sa), (b, sb), k))
    # The engine is already reading the next tile when a sample ends.
    if not sample:
        check_traffic(list(zip(rd_bytes, wr_bytes)), parts, len(queue), memory, k)
    result = {
        "shape": size,
        "decode": decode,
        "stalls": stalls,
        "seed": seed,
        "cycles": max(cycles),
        "macs": rows * cols * k,
        "read_bytes": sum(rd_bytes),
        "write_bus_bytes": sum(wr_bytes),
        "outputs": rows * cols,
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


def full_cases() -> dict[str, tuple[tuple[int, int, int], bool, int | None]]:
    """Shape, decode mode and cycle limit without stalls for each full request."""
    selected = cocotb.plusargs.get("op")
    if not selected:
        return {
            "tail": ((3, 11, 97), False, 247),
            "scale_boundary": ((1, 3, 1057), True, 354),
            "state_read_prefill": (shapes(2)["linear.state_read"], False, 1163),
            "state_read_decode": (shapes(1)["linear.state_read"], True, 776),
            "weights_proj": (shapes(1)["indexer.weights_proj"], True, 5032),
            "tiles": ((67, 18, 1057), False, 51113),
        }
    rows = int(cocotb.plusargs["rows"])
    cases = {
        op: (size, rows == 1, None)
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
    for fault in ("fetch", "read", "write", "descriptor"):
        await execute(d, (1, 1, 32), True, True, fault)
        await execute(d, (5, 20, 1057), False, True, fault, latency=SLOW_MEMORY)
    for seed, case in enumerate(("tail", "scale_boundary", "state_read_decode")):
        size, decode, _ = FULL_CASES[case]
        for stalls in (False, True):
            await execute(d, size, decode, stalls, seed=seed)


@cocotb.test(skip=OP_SELECTED)
@cocotb.parametrize(decode=[False, True], stalls=[False, True])
async def queued_jobs(d, decode, stalls):
    """One engine computes the same C from several smaller jobs as from a whole one."""
    await reset(d)
    size = (1, 96, 65) if decode else (5, 32, 33)
    await execute(d, size, decode, stalls, jobs=3)


@cocotb.test()
@cocotb.parametrize(case=named(FULL_CASES), stalls=[False, True])
async def full_matrix(d, case, stalls):
    size, decode, limit = FULL_CASES[case]
    await reset(d)
    result = await execute(d, size, decode, stalls)
    check_cycles(result["cycles"], limit, stalls)


# With one row per tile, the reads take longer than the MACs, so buffering cannot hide latency.
@cocotb.test(skip=OP_SELECTED or BUFFER_BANKS == 1 or TILE_ROWS == 1)
async def slow_memory(d):
    """Double buffering hides the latency of the memory once the buffers are full."""
    await reset(d)
    size = (64, 32, 1024)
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
