"""AXI4 byte-level scoreboard. One clock step samples both sides before rising."""

import random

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


def traffic(rows: int, cols: int, n: int, k: int, decode: bool) -> tuple[int, int]:
    """Bytes on the read and write buses when a job computes rows x cols outputs.

    This leaves out its descriptor.

    Decode shares each row of A across a tile of columns. Prefill shares each
    column of B across a tile of rows.
    """
    blocks = -(-k // 32)
    scale_beats = -(-blocks // 32)
    vectors, others = (rows, cols) if decode else (cols, rows)
    tiles = vectors * -(-others // TILE)
    # A shared vector keeps its scales between tiles only if they fit in one beat.
    shared_scales = scale_beats * (vectors if scale_beats == 1 else tiles)
    reads = rows * cols * (blocks + scale_beats) + tiles * blocks + shared_scales
    # An output that crosses a beat boundary needs a second write.
    writes = sum(
        1 + (FP24_BYTES * (row * n + col) % BEAT_BYTES > BEAT_BYTES - FP24_BYTES)
        for row in range(rows)
        for col in range(cols)
    )
    return reads * BEAT_BYTES, writes * BEAT_BYTES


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


async def execute(
    d,
    size,
    decode,
    stalls,
    fault="",
    seed=815,
    sample=False,
    parts=1,
    queue_base=QUEUE,
):
    """Queue a job as `parts` descriptors, serve the engine's memory and check C.

    A fault fails the "fetch" of a descriptor, a data "read" or a "write", or adds
    a zeroed "descriptor" after the job.
    """
    m, n, k = size
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    # With full dimensions still on the DUT, allocate only the first tile.
    rows, cols = (
        (min(m, 1 if decode else 2), min(n, 2 if decode else 1)) if sample else (m, n)
    )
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
    job = acx.gemm_descriptor(m, n, k, decode, *bases, base)
    jobs = job.split(parts)
    assert len(jobs) == parts
    queue = b"".join(map(bytes, jobs))
    if fault == "descriptor":
        queue += bytes(DESCRIPTOR_BYTES)
    assert queue_base + len(queue) <= OPERANDS
    regions.append((queue_base, queue))
    d.queue_base.value = queue_base
    d.count.value = len(queue) // DESCRIPTOR_BYTES
    assert d.ready.value
    d.start.value = 1
    await tick(d)
    d.start.value = 0
    reads = []
    aw = wd = None
    response = sending = False
    rd_bytes = wr_bytes = 0
    writes = bytearray(3 * rows * cols)
    held = {}

    def allow():
        return not stalls or rng.random() > STALL_PROBABILITY

    for cycle in range(200 + m * n * (250 + 60 * ((k + 31) // 32))):
        d.arready.value = not reads and allow()
        d.awready.value = aw is None and allow()
        d.wready.value = wd is None and allow()
        sending = sending or (bool(reads) and allow())
        d.rvalid.value = sending
        d.rlast.value = len(reads) == 1
        source = "fetch" if reads and reads[0] < OPERANDS else "read"
        d.rresp.value = 2 if fault == source else 0
        if sending:
            addr = reads[0]
            data = next(
                buf[addr - lo : addr - lo + BEAT_BYTES]
                for lo, buf in regions
                if lo <= addr < lo + len(buf)
            )
            assert len(data) == BEAT_BYTES
            d.rdata.value = int.from_bytes(data, "little")
        d.bvalid.value = response
        d.bresp.value = 2 if fault == "write" else 0
        await Timer(100, unit="ps")

        def v(name):
            return int(getattr(d, name).value)

        if v("done"):
            assert bool(v("error")) == bool(fault)
            assert not reads and not response and aw is None and wd is None
            await tick(d)
            break
        for ch, fields in (
            ("ar", ("araddr", "arlen")),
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
            addr, count = v("araddr"), v("arlen") + 1
            assert v("arsize") == AXI_SIZE and v("arburst") == 1
            assert (
                addr % BEAT_BYTES == 0
                and addr % BURST_BOUNDARY + count * BEAT_BYTES <= BURST_BOUNDARY
                and addr + count * BEAT_BYTES <= base
            )
            reads = list(range(addr, addr + count * BEAT_BYTES, BEAT_BYTES))
        if sending and v("rready"):
            reads.pop(0)
            sending = False
            rd_bytes += BEAT_BYTES
        if v("awvalid") and v("awready"):
            aw = v("awaddr")
            assert (
                aw % BEAT_BYTES == 0
                and v("awsize") == AXI_SIZE
                and v("awlen") == 0
                and v("awburst") == 1
            )
        if v("wvalid") and v("wready"):
            assert v("wlast")
            wd = v("wdata").to_bytes(BEAT_BYTES, "little"), v("wstrb")
        sampled = False
        if response and v("bready"):
            sampled = sample and all(writes)
            response = False
        if aw is not None and wd is not None and allow():
            for off, byte in enumerate(wd[0]):
                if wd[1] >> off & 1:
                    row, byte_index = divmod(aw + off - base, 3 * n)
                    assert row < rows and byte_index < cols * 3
                    index = row * cols * 3 + byte_index
                    assert 0 <= index < len(writes) and not writes[index]
                    memory[index] = byte
                    writes[index] = 1
            wr_bytes += BEAT_BYTES
            response = True
            aw = wd = None
        await tick(d)
        if sampled:
            d.rst.value = 1
            await tick(d)
            d.rst.value = 0
            break
    else:
        raise AssertionError(f"timeout {size} decode={decode}")
    if fault in ("fetch", "read", "write"):
        return
    assert all(writes) and memory[-32:] == bytes([0xA5]) * 32
    got_words = [
        int.from_bytes(memory[idx * 3 : idx * 3 + 3], "little")
        for idx in range(rows * cols)
    ]
    assert_fp24_equal(got_words, expected(a, b, sa, sb, rows, cols, k))
    reads, writes = zip(
        *(traffic(min(j.m, rows), min(j.n, cols), n, k, decode) for j in jobs)
    )
    got_traffic = rd_bytes, wr_bytes
    want_traffic = len(queue) + sum(reads), sum(writes)
    assert got_traffic == want_traffic, (
        f"read and write bytes {got_traffic}, expected {want_traffic}"
    )
    result = {
        "shape": size,
        "decode": decode,
        "stalls": stalls,
        "seed": seed,
        "cycles": cycle + 1,
        "macs": rows * cols * k,
        "read_bytes": rd_bytes,
        "write_bus_bytes": wr_bytes,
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
        width = len(signal) // len(self.dut.start)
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
    for seed, case in enumerate(("tail", "scale_boundary", "state_read_decode")):
        size, decode, _ = FULL_CASES[case]
        for stalls in (False, True):
            await execute(d, size, decode, stalls, seed=seed)


@cocotb.test(skip=OP_SELECTED)
@cocotb.parametrize(decode=[False, True], stalls=[False, True])
async def split_queue(d, decode, stalls):
    """One engine computes the same C from a split job as from a whole one."""
    await reset(d)
    size = (1, 96, 65) if decode else (5, 32, 33)
    await execute(d, size, decode, stalls, parts=3)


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
