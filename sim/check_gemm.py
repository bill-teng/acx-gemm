"""Run GEMM jobs on one engine, and compare every value of C with the reference."""

import json
import os
import random
from pathlib import Path

import acx
import cocotb
import cocotb.clock
import torch
from memory import DESCRIPTOR_BYTES, QUEUE, Memory, Port, serve, tick

from reference import gemm, quantize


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
        memory.add(a, rows, m),
        memory.add(b, cols, n),
        memory.add(sa, rows, m),
        memory.add(sb, cols, n),
        memory.end,
    ]
    queue = b"".join(
        bytes(acx.gemm_descriptor(*part, k, decode, *part_bases))
        for part, part_bases in cut(m, n, bases, (a, b, sa, sb), jobs)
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
    timeout = 200 + m * n * (250 + 60 * ((k + 31) // 32))
    tasks = []
    for i, port in enumerate(ports):
        rng = random.Random(seed + i) if stalls else None
        tasks.append(cocotb.start_soon(serve(d, port, memory, rng, timeout)))
    await cocotb.triggers.Combine(*tasks)
    cycles, rd_bytes, wr_bytes = zip(*(task.result() for task in tasks))
    if fault in ("fetch", "read", "write"):
        return
    assert_fp24_equal(memory.words(), expected((a, sa), (b, sb), k))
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
        await execute(d, (3, 32, 65), False, True, jobs=3, ports=ports)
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
