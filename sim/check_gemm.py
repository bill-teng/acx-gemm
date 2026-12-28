"""AXI4 byte-level scoreboard. One clock step samples both sides before rising."""

import json
import os
import random
from pathlib import Path

import acx
import cocotb
import cocotb.clock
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
    queue = b"".join(
        bytes(acx.gemm_descriptor(*part, k, decode, *part_bases))
        for part, part_bases in cut(m, n, [*bases, base], (a, b, sa, sb), jobs)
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
        reads = []
        aw = wd = None
        response = sending = False
        rd_bytes = wr_bytes = 0
        held = {}

        def allow():
            return not stalls or rng.random() > STALL_PROBABILITY

        for cycle in range(200 + m * n * (250 + 60 * ((k + 31) // 32))):
            port.arready.value = not reads and allow()
            port.awready.value = aw is None and allow()
            port.wready.value = wd is None and allow()
            sending = sending or (bool(reads) and allow())
            port.rvalid.value = sending
            port.rlast.value = len(reads) == 1
            source = "fetch" if reads and reads[0] < OPERANDS else "read"
            port.rresp.value = 2 if fault == source else 0
            if sending:
                addr = reads[0]
                data = next(
                    buf[addr - lo : addr - lo + BEAT_BYTES]
                    for lo, buf in regions
                    if lo <= addr < lo + len(buf)
                )
                assert len(data) == BEAT_BYTES
                port.rdata.value = int.from_bytes(data, "little")
            port.bvalid.value = response
            port.bresp.value = 2 if fault == "write" else 0
            await Timer(100, unit="ps")

            def v(name):
                return int(getattr(port, name).value)

            if d.done.value:
                assert bool(d.error.value) == bool(fault)
                assert not reads and not response and aw is None and wd is None
                await tick(port)
                return cycle + 1, rd_bytes, wr_bytes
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
            await tick(port)
            if sampled:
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
    return {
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


@cocotb.test()
async def regression(d):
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
    if os.getenv("SIM_TOP") == "gemm_array":
        cocotb.start_soon(
            cocotb.clock.Clock(d.clk, 3332, unit="ps").start(start_high=False)
        )
        if hasattr(d, "mlp_clk"):
            cocotb.start_soon(
                cocotb.clock.Clock(d.mlp_clk, 1666, unit="ps").start(start_high=False)
            )
        shadow = {}
        ports = [Port(d, i, shadow) for i in range(len(d.arvalid))]
        count = len(ports)
        # The ports build one C together: more rows than ports, fewer rows, fewer of both.
        for size in ((2 * count + 1, 3, 65), (1, 2 * count + 1, 65), (1, 1, 33)):
            for decode in (False, True):
                await execute(d, size, decode, True, ports=ports)
        await execute(d, (3, 2 * count, 65), False, True, jobs=3, ports=ports)
        # Only port 0 has work here, so the others finish without an error.
        for fault in ("read", "write"):
            await execute(d, (1, 1, 32), True, True, fault, ports=ports)
        await execute(d, (1, 1, 32), True, True, "descriptor", ports=ports)
        # Each port has its own memory bank. No shared-NoC timing is assumed.
        records = []
        for decode in (False, True):
            size = shapes(1 if decode else 4)["linear.state_read"]
            for stalls in (False, True):
                result = await execute(d, size, decode, stalls, ports=ports)
                records.append(dict(ports=count, **result))
        Path(os.environ["REPORT"]).with_name("ports.json").write_text(
            json.dumps(records, indent=2) + "\n"
        )
        return
    # A count of zero must not reach the bus.
    d.queue_base.value = d.count.value = 0
    d.start.value = 1
    await tick(d)
    assert (
        d.done.value and d.error.value and not d.arvalid.value and not d.awvalid.value
    )
    d.start.value = 0
    await tick(d)
    for fault in ("fetch", "read", "write", "descriptor"):
        await execute(d, (1, 1, 32), True, True, fault)
    # One engine must compute the same C from a split job as from a whole one.
    for size, decode in (((1, 96, 65), True), ((5, 32, 33), False)):
        for stalls in (False, True):
            await execute(d, size, decode, stalls, jobs=3)
    cases = [
        ("tail", (3, 11, 97), False),
        ("scale_boundary", (1, 3, 1057), True),
        ("linear.state_read", shapes(2)["linear.state_read"], False),
        ("linear.state_read", shapes(1)["linear.state_read"], True),
        ("indexer.weights_proj", shapes(1)["indexer.weights_proj"], True),
    ]
    selected = cocotb.plusargs.get("op")
    if selected:
        m = int(cocotb.plusargs["rows"])
        inventory = shapes(m)
        cases = [
            (key, size, m == 1)
            for key, size in inventory.items()
            if selected in ("all", key)
        ]
        assert cases, f"Unknown operator {selected}"
    report = []
    for op, size, decode in cases:
        for stalls in (False, True):
            result = await execute(d, size, decode, stalls)
            report.append(dict(operator=op, **result))
            d._log.info("%s", report[-1])
    if not selected:
        for decode in (True, False):
            for op, size in shapes(1 if decode else 8).items():
                result = await execute(d, size, decode, False, sample=True)
                report.append(dict(operator=op, **result))
    Path(os.environ["REPORT"]).write_text(json.dumps(report, indent=2) + "\n")
