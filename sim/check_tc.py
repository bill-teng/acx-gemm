"""Check routing, arbitration and FP24 results across the GDDR6 NAPs and one DDR4 direct interface."""

import random

import acx
import cocotb
import torch
from check_gemm import (
    BUS_PINS,
    assert_fp24_equal,
    check_cycles,
    inputs,
    reset,
    submit,
)
from memory import Memory, tick
from tc_memory import CORES, DC_BYTES, NAPS, Memories

from reference import gemm

# Beats each core reads per request, by decode mode. GDDR6 serves b, and DDR4 the rest.
CORE_BEATS = {
    False: {"queue": 1, "a": 36, "sa": 9, "sb": 3, "b": 24},
    True: {"queue": 1, "a": 8, "sa": 1, "sb": 4, "b": 16},
}
# Limits for 32 cores. Memory always stalls at random here, so they leave about 10%.
CYCLE_LIMITS = {False: 11200, True: 3300}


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
    await submit(d, addr_queue, 1)
    ddr = [
        ("queue", addr_queue, queue),
        ("a", addr_a, a.numpy().tobytes()),
        ("sa", addr_sa, sa.numpy().tobytes()),
        ("sb", addr_sb, sb.numpy().tobytes()),
    ]
    gddr = (addr_b, b.numpy().tobytes(), m, n)
    c = Memory(m, n, n, "", False)
    c.end = addr_c
    memories = Memories(d, random.Random(seed), ddr, gddr, c)
    cycles = await memories.serve()
    counts = memories.counts
    assert all(memories.touched)
    assert memories.parallel and memories.early
    beats = {name: CORES * count for name, count in CORE_BEATS[decode].items()}
    assert counts == beats, f"read beats {counts}, expected {beats}"
    assert_fp24_equal(c.words(), gemm(a, sa, b, sb).flatten().tolist())
    cocotb.log.info("decode=%s: %d cycles, read beats %s", decode, cycles, counts)
    check_cycles(cycles, CYCLE_LIMITS[decode], stalls=False)


@cocotb.test()
async def tc_array(d):
    assert (
        len(d.start) == 1 and len(d.arvalid) == NAPS and len(d.dc_rdata) == DC_BYTES * 8
    )
    for pin in BUS_PINS:
        getattr(d, "dc_" + pin).value = 0
    # Drive every queue input so no X reaches engine, fabric or ddr4_arbiter.
    await reset(d)
    # An empty queue is an error. So is an address beyond DDR4, which must never wrap
    # into another tensor.
    for queue_base, count in ((1 << 40, 1), (0, 0)):
        await submit(d, queue_base, count)
        assert d.done.value and d.error.value and not d.dc_arvalid.value
        await tick(d)
    await run(d, False, 97, 815)
    await run(d, True, 128, 816)
