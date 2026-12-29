"""Run GEMM jobs on one engine, and compare every value of C with the reference."""

import random

import acx
import cocotb
import torch
from cocotb.clock import Clock
from cocotb.triggers import gather
from memory import BEAT_BYTES, DESCRIPTOR_BYTES, QUEUE, Memory, serve, tick

from reference import gemm, quantize

STALL_SLOWDOWN = 1.4
FP24_BYTES = 3
TILE = 2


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


def traffic(
    rows: range, cols: range, c: int, n: int, k: int, decode: bool
) -> tuple[int, int]:
    """Bytes one engine reads and writes for its rows and columns of a job.

    This leaves out the descriptor. The job's C starts at address `c` in a matrix with
    n columns.

    Decode shares each row of A across a tile of columns. Prefill shares each
    column of B across a tile of rows.
    """
    blocks = -(-k // 32)
    scale_beats = -(-blocks // 32)
    vectors, others = (rows, cols) if decode else (cols, rows)
    tiles = len(vectors) * -(-len(others) // TILE)
    # A shared vector keeps its scales between tiles only if they fit in one beat.
    shared_scales = scale_beats * (
        len(vectors) if scale_beats == 1 and tiles else tiles
    )
    outputs = len(rows) * len(cols)
    reads = outputs * (blocks + scale_beats) + tiles * blocks + shared_scales
    # An output that crosses a beat boundary needs a second write.
    writes = sum(
        1 + ((c + FP24_BYTES * (row * n + col)) % BEAT_BYTES > BEAT_BYTES - FP24_BYTES)
        for row in rows
        for col in cols
    )
    return reads * BEAT_BYTES, writes * BEAT_BYTES


def check_traffic(moved, parts, queue_bytes, memory, k, decode):
    """Compare the bytes that each port read and wrote with its share of the jobs."""
    for i, got in enumerate(moved):
        reads, writes = queue_bytes, 0
        for (m, n), bases in parts:
            mine = share(min(m, memory.rows), min(n, memory.cols), i, len(moved))
            job_reads, job_writes = traffic(*mine, bases[-1], memory.n, k, decode)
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
    """Return the elements and scales of random vectors, one per row, padded to whole beats."""
    parts = []
    batch = max(1, 1048576 // k)
    for first in range(0, rows, batch):
        values, scales = quantize(
            torch.randn(min(batch, rows - first), k, generator=generator)
        )
        scales = torch.nn.functional.pad(scales, (0, -scales.size(-1) % 32))
        parts.append((values, scales))
    return [torch.cat(tensors) for tensors in zip(*parts)]


def assert_fp24_equal(got: list[int], want: list[int]) -> None:
    wrong = [
        (i, hex(g), hex(w))
        for i, (g, w) in enumerate(zip(got, want, strict=True))
        if g != w
    ]
    assert not wrong, f"{len(wrong)} of {len(want)} words differ: {wrong[:4]}"


def cut(m, n, k, bases, jobs):
    """Cut a job into contiguous jobs by row, or by column if it has a single row."""
    a, b, sa, sb, c = bases
    step, scale_step = 32 * -(-k // 32), 32 * -(-k // 1024)
    for i in range(jobs):
        lo, hi = (edge * (n if m == 1 else m) // jobs for edge in (i, i + 1))
        if m == 1:
            yield (1, hi - lo), (a, b + lo * step, sa, sb + lo * scale_step, c + 3 * lo)
        else:
            yield (
                (hi - lo, n),
                (a + lo * step, b, sa + lo * scale_step, sb, c + 3 * n * lo),
            )


async def submit(d, queue_base, count):
    """Start a queue, and return after the clock edge that accepts it."""
    assert d.ready.value
    d.queue_base.value = queue_base
    d.count.value = count
    d.start.value = 1
    await tick(d)
    d.start.value = 0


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
):
    """Queue a job as `jobs` descriptors, serve the memory of every port and check C.

    A fault fails the "fetch" of a descriptor, a data "read" or a "write", or adds
    a zeroed "descriptor" after the job.
    """
    m, n, k = size
    ports = ports or [d]
    gen = torch.Generator().manual_seed(seed)
    # With full dimensions still on the DUT, allocate only the first tile.
    rows, cols = (
        (min(m, 1 if decode else 2), min(n, 2 if decode else 1)) if sample else (m, n)
    )
    a, sa = inputs(rows, k, gen)
    b, sb = inputs(cols, k, gen)
    memory = Memory(rows, cols, n, fault, sample)
    bases = [
        memory.add(a, m),
        memory.add(b, n),
        memory.add(sa, m),
        memory.add(sb, n),
        memory.end,
    ]
    parts = list(cut(m, n, k, bases, jobs))
    queue = b"".join(
        bytes(acx.gemm_descriptor(*part, k, decode, *part_bases))
        for part, part_bases in parts
    )
    if fault == "descriptor":
        queue += bytes(DESCRIPTOR_BYTES)
    memory.add_queue(queue)
    await submit(d, QUEUE, len(queue) // DESCRIPTOR_BYTES)
    timeout = 200 + m * n * (250 + 60 * ((k + 31) // 32))
    runs = []
    for i, port in enumerate(ports):
        rng = random.Random(seed + i) if stalls else None
        runs.append(serve(d, port, memory, rng, timeout))
    cycles, rd_bytes, wr_bytes = zip(*await gather(*runs))
    if fault in ("fetch", "read", "write"):
        return
    assert_fp24_equal(memory.words(), gemm(a, sa, b, sb).flatten().tolist())
    check_traffic(list(zip(rd_bytes, wr_bytes)), parts, len(queue), memory, k, decode)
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


BUS_PINS = (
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
)


async def reset(d, aligned=True):
    """Start the clocks and reset. Edges of clk meet rising edges of mlp_clk if aligned."""
    torch.set_num_threads(1)
    for pin in ("start", "queue_base", "count", *BUS_PINS):
        getattr(d, pin).value = 0
    # Dual-clock 2:1 ratio: clk at 300 MHz (3332 ps), mlp_clk at 600 MHz (1666 ps).
    Clock(d.clk, 3332, unit="ps").start(start_high=False)
    if hasattr(d, "mlp_clk"):
        Clock(d.mlp_clk, 1666, unit="ps").start(start_high=aligned)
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
            "tail": ((3, 11, 97), False, 1053),
            "scale_boundary": ((1, 3, 1057), True, 648),
            "state_read_prefill": (shapes(2)["linear.state_read"], False, 7972),
            "state_read_decode": (shapes(1)["linear.state_read"], True, 3862),
            "weights_proj": (shapes(1)["indexer.weights_proj"], True, 25048),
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
    # The count is zero, so this must not reach the bus.
    await submit(d, 0, 0)
    assert (
        d.done.value and d.error.value and not d.arvalid.value and not d.awvalid.value
    )
    await tick(d)
    for fault in ("fetch", "read", "write", "descriptor"):
        await execute(d, (1, 1, 32), True, True, fault)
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


@cocotb.test(skip=OP_SELECTED)
@cocotb.parametrize(decode=[True, False], op=named(shapes(1)))
async def first_tile(d, decode, op):
    await reset(d)
    await execute(d, shapes(1 if decode else 8)[op], decode, False, sample=True)
