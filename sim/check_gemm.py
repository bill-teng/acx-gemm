"""AXI4 byte-level scoreboard. One clock step samples both sides before rising."""

import random
from collections import defaultdict, deque
from itertools import groupby

import acx
import cocotb
import cocotb.triggers
import torch
from cocotb.triggers import Timer

from reference import gemm, quantize

AXI_SIZE = 5
BEAT_BYTES = 1 << AXI_SIZE
BURST_BOUNDARY = 4096
DESCRIPTOR_BYTES = 64
QUEUE = 64
OPERANDS = 4064
STALL_PROBABILITY = 0.35
STALL_SLOWDOWN = 1.65
FP24_BYTES = 3
TILE_ROWS = int(cocotb.plusargs["tile_rows"])
BUFFER_BANKS = int(cocotb.plusargs["buffer_banks"])
COMBINE_WRITES = int(cocotb.plusargs["combine_writes"])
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

    A value of C is in one beat, or in two if it crosses a boundary. With combining, the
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
            total += len(list(groupby(beats))) if COMBINE_WRITES else len(beats)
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


def expected(a, b, sa, sb, m, n, k):
    blocks = (k + 31) // 32
    stride = (blocks + 31) // 32 * 32
    a_t = torch.frombuffer(bytearray(a), dtype=torch.uint8).reshape(m, blocks * 32)
    b_t = torch.frombuffer(bytearray(b), dtype=torch.uint8).reshape(n, blocks * 32)
    sa_t = torch.frombuffer(bytearray(sa), dtype=torch.uint8).reshape(m, stride)[
        :, :blocks
    ]
    sb_t = torch.frombuffer(bytearray(sb), dtype=torch.uint8).reshape(n, stride)[
        :, :blocks
    ]
    return gemm(a_t, sa_t, b_t, sb_t).reshape(-1).tolist()


def assert_fp24_equal(got: list[int], want: list[int]) -> None:
    wrong = [
        (i, hex(g), hex(w))
        for i, (g, w) in enumerate(zip(got, want, strict=True))
        if g != w
    ]
    assert not wrong, f"{len(wrong)} of {len(want)} words differ: {wrong[:4]}"


async def tick(d):
    if isinstance(d, Port):
        await cocotb.triggers.FallingEdge(d.dut.clk)
        await Timer(100, unit="ps")
        return
    if hasattr(d, "mlp_clk"):
        # Dual-clock 2:1 ratio: clk at 300 MHz (3332 ps), mlp_clk at 600 MHz (1666 ps).
        d.clk.value = 1
        d.mlp_clk.value = 1
        await Timer(833, unit="ps")
        d.mlp_clk.value = 0
        await Timer(833, unit="ps")
        d.clk.value = 0
        d.mlp_clk.value = 1
        await Timer(833, unit="ps")
        d.mlp_clk.value = 0
        await Timer(833, unit="ps")
        return
    d.clk.value = 1
    await Timer(1, unit="ns")
    d.clk.value = 0
    await Timer(1, unit="ns")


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
    address = OPERANDS
    regions = []
    bases = []
    for name, data in zip(("a", "b", "sa", "sb"), (a, b, sa, sb)):
        bases.append(address)
        regions.append((address, data))
        address += (
            len(data)
            // (rows if name in ("a", "sa") else cols)
            * (m if name in ("a", "sa") else n)
        )
    base = address
    memory = bytearray([0xA5]) * (3 * rows * cols + 32)
    parts = list(cut(m, n, [*bases, base], (a, b, sa, sb), jobs))
    queue = b"".join(
        bytes(acx.gemm_descriptor(*part, k, decode, *part_bases))
        for part, part_bases in parts
    )
    if fault == "descriptor":
        queue += bytes(DESCRIPTOR_BYTES)
    assert QUEUE + len(queue) <= OPERANDS
    regions.append((QUEUE, queue))
    d.queue_base.value = QUEUE
    d.count.value = len(queue) // DESCRIPTOR_BYTES
    assert d.ready.value
    d.start.value = 1
    await tick(ports[0])
    d.start.value = 0
    writes = bytearray(3 * rows * cols)

    async def serve(port, rng):
        # Reads with the same ID finish in order. With stalls, the IDs overtake each other.
        reads = defaultdict(deque)
        aws, wds, responses = deque(), deque(), deque()
        sending = None
        rd_bytes = wr_bytes = 0
        held = {}

        def allow():
            return not stalls or rng.random() > STALL_PROBABILITY

        def fetch(addr):
            for lo, buf in regions:
                if lo <= addr < lo + len(buf):
                    return buf[addr - lo : addr - lo + BEAT_BYTES]
            assert sample, f"read outside of the operands at {addr:#x}"
            return bytes(BEAT_BYTES)

        for cycle in range(2000 + m * n * (250 + 60 * ((k + 31) // 32))):
            port.arready.value = allow()
            port.awready.value = allow()
            port.wready.value = allow()
            if sending is None:
                due = [
                    i for i, beats in reads.items() if beats and beats[0][0] <= cycle
                ]
                if due and allow():
                    sending = (
                        rng.choice(due)
                        if stalls
                        else min(due, key=lambda i: reads[i][0])
                    )
            port.rvalid.value = sending is not None
            if sending is not None:
                _, addr, last = reads[sending][0]
                port.rid.value = sending
                port.rlast.value = last
                source = "fetch" if addr < OPERANDS else "read"
                port.rresp.value = 2 if fault == source else 0
                port.rdata.value = int.from_bytes(fetch(addr), "little")
            responding = bool(responses) and responses[0] <= cycle
            port.bvalid.value = responding
            port.bresp.value = 2 if fault == "write" else 0
            await Timer(100, unit="ps")

            def v(name):
                return int(getattr(port, name).value)

            if d.done.value:
                assert bool(d.error.value) == bool(fault)
                assert not any((*reads.values(), aws, wds, responses))
                await tick(port)
                return cycle + 1, rd_bytes, wr_bytes
            for ch, fields in (
                ("ar", ("araddr", "arlen", "arid")),
                ("aw", ("awaddr",)),
                ("w", ("wdata", "wstrb")),
            ):
                if ch in held:
                    assert v(ch + "valid") and held[ch] == tuple(map(v, fields))
                if v(ch + "valid") and not v(ch + "ready"):
                    held[ch] = tuple(map(v, fields))
                else:
                    held.pop(ch, None)
            if v("arvalid") and v("arready"):
                addr, count, tag = v("araddr"), v("arlen") + 1, v("arid")
                assert v("arsize") == AXI_SIZE and v("arburst") == 1
                assert (
                    addr % BEAT_BYTES == 0
                    and addr % BURST_BOUNDARY + count * BEAT_BYTES <= BURST_BOUNDARY
                    and addr + count * BEAT_BYTES <= base
                )
                if addr >= OPERANDS:
                    # The low bits of the ID name the operand: a, b, sa or sb.
                    kind = tag & 3
                    assert bases[kind] <= addr < [*bases[1:], base][kind]
                reads[tag].extend(
                    (cycle + latency, addr + i * BEAT_BYTES, i == count - 1)
                    for i in range(count)
                )
            if sending is not None and v("rready"):
                reads[sending].popleft()
                sending = None
                rd_bytes += BEAT_BYTES
            if responding and v("bready"):
                responses.popleft()
            if v("awvalid") and v("awready"):
                aws.append(v("awaddr"))
                assert (
                    aws[-1] % BEAT_BYTES == 0
                    and v("awsize") == AXI_SIZE
                    and v("awlen") == 0
                    and v("awburst") == 1
                )
            if v("wvalid") and v("wready"):
                assert v("wlast")
                wds.append((v("wdata").to_bytes(BEAT_BYTES, "little"), v("wstrb")))
            if aws and wds and allow():
                aw, (word, enable) = aws.popleft(), wds.popleft()
                for off, byte in enumerate(word):
                    if enable >> off & 1:
                        row, byte_index = divmod(aw + off - base, 3 * n)
                        assert row < rows and byte_index < cols * 3
                        index = row * cols * 3 + byte_index
                        assert 0 <= index < len(writes) and not writes[index]
                        memory[index] = byte
                        writes[index] = 1
                wr_bytes += BEAT_BYTES
                responses.append(cycle + latency)
            await tick(port)
            if sample and all(writes):
                port.rst.value = 1
                await tick(port)
                port.rst.value = 0
                return cycle + 1, rd_bytes, wr_bytes
        raise AssertionError(f"timeout {size} decode={decode}")

    tasks = [
        cocotb.start_soon(serve(port, random.Random(seed + i)))
        for i, port in enumerate(ports)
    ]
    await cocotb.triggers.Combine(*tasks)
    cycles, rd_bytes, wr_bytes = zip(*(task.result() for task in tasks))
    if fault in ("fetch", "read", "write"):
        return
    assert all(writes) and memory[-32:] == bytes([0xA5]) * 32
    got_words = [
        int.from_bytes(memory[idx * 3 : idx * 3 + 3], "little")
        for idx in range(rows * cols)
    ]
    assert_fp24_equal(got_words, expected(a, b, sa, sb, rows, cols, k))
    # The engine is already reading the next tile when a sample ends.
    for i, got in enumerate(() if sample else zip(rd_bytes, wr_bytes)):
        reads, writes = len(queue), 0
        for part, part_bases in parts:
            first = (part_bases[-1] - base) // 3
            mine = share(min(part[0], rows), min(part[1], cols), i, len(ports))
            job_reads, job_writes = traffic(*mine, first, n, k)
            reads += job_reads
            writes += job_writes
        assert got == (reads, writes), (
            f"port {i} read and write bytes {got}, expected {(reads, writes)}"
        )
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


class Port:
    """Slice one engine out of the packed multi-master interface."""

    def __init__(self, dut, index, shadow):
        self.dut = dut
        self.index = index
        self.shadow = shadow

    def __getattr__(self, name):
        signal = getattr(self.dut, name)
        width = len(signal) // len(self.dut.arvalid)
        shift = self.index * width
        mask = (1 << width) - 1
        shadow = self.shadow

        class Slice:
            @property
            def value(self):
                return (int(signal.value) >> shift) & mask

            @value.setter
            def value(self, x):
                shadow[name] = (shadow.get(name, 0) & ~(mask << shift)) | (
                    int(x) << shift
                )
                signal.value = shadow[name]

        pin = Slice()
        setattr(self, name, pin)
        return pin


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
