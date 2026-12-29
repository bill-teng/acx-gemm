"""Check routing, arbitration and FP24 results across the GDDR6 NAPs and one DDR4 direct interface."""

import json
import os
import random
from pathlib import Path

import acx
import cocotb
import torch
from check_gemm import assert_fp24_equal, expected, inputs
from memory import tick
from tc_memory import CORES, DC_BYTES, NAPS, Memories


async def run(d, decode, k, seed):
    gen = torch.Generator().manual_seed(seed)
    # Each core gets three rows, or four columns when there is a single row.
    m, n = (1, 4 * CORES) if decode else (3 * CORES, 3)
    a, sa = inputs(m, k, gen)
    b, sb = inputs(n, k, gen)
    addr_a, addr_sa, addr_sb, addr_c = 0x100020, 0x200000, 0x300000, 0x400000
    addr_queue, addr_b = 0x80000, 0x100000000
    queue = bytes(
        acx.gemm_descriptor(m, n, k, decode, addr_a, addr_b, addr_sa, addr_sb, addr_c)
    )
    d.queue_base.value = addr_queue
    d.count.value = 1
    d.start.value = 1
    assert d.ready.value
    await tick(d)
    d.start.value = 0
    ddr = [
        ("queue", addr_queue, queue),
        ("a", addr_a, a),
        ("sa", addr_sa, sa),
        ("sb", addr_sb, sb),
    ]
    c = range(addr_c, addr_c + 3 * m * n)
    memories = Memories(d, random.Random(seed), ddr, (addr_b, b, m, n), c)
    cycles = await memories.serve()
    counts = memories.counts
    assert all(memories.touched) and all(counts.values())
    assert memories.parallel and memories.early
    assert counts["queue"] == CORES
    assert len(memories.written) == len(c)
    data = bytes(memories.written[address] for address in c)
    got_words = [
        int.from_bytes(data[i : i + 3], "little") for i in range(0, len(data), 3)
    ]
    assert_fp24_equal(got_words, expected((a, sa), (b, sb), k))
    return {
        "decode": decode,
        "seed": seed,
        "num_tc": CORES,
        "shape": [m, n, k],
        "outputs": m * n,
        "cycles": cycles,
        "read_beats": counts,
        "requests_by_nap": memories.touched,
        "simultaneous_weight_requests": memories.parallel,
        "second_reader_early_cycles": memories.early,
    }


@cocotb.test()
async def tc_array(d):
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
    assert (
        len(d.start) == 1 and len(d.arvalid) == NAPS and len(d.dc_rdata) == DC_BYTES * 8
    )
    for pin in [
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
        getattr(d, "dc_" + pin).value = 0
    d.clk.value = 0
    if hasattr(d, "mlp_clk"):
        d.mlp_clk.value = 0
    # Drive every queue input so no X reaches engine, fabric or ddr4_arbiter.
    d.queue_base.value = d.count.value = 0
    d.rst.value = 1
    await tick(d)
    d.rst.value = 0
    await tick(d)
    # An empty queue is an error. So is an address beyond DDR4, which must never wrap
    # into another tensor.
    for queue_base, count in ((1 << 40, 1), (0, 0)):
        d.start.value = 1
        d.queue_base.value = queue_base
        d.count.value = count
        await tick(d)
        assert d.done.value and d.error.value and not d.dc_arvalid.value
        d.start.value = 0
        await tick(d)
    results = [await run(d, False, 97, 815), await run(d, True, 128, 816)]
    Path(os.environ["REPORT"]).write_text(json.dumps(results, indent=2) + "\n")
