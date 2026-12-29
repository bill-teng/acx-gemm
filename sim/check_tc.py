"""Check routing, arbitration and FP24 results across the GDDR6 NAPs and one DDR4 direct interface."""

import random

import acx
import cocotb
import torch
from check_gemm import (
    SEGMENT_BLOCKS,
    TILE_COLUMNS,
    TILE_ROWS,
    check_cycles,
    expected,
    inputs,
    share,
)
from memory import tick
from tc_memory import (
    BURST_BEATS,
    CHANNELS,
    CORES,
    DC_BYTES,
    NAP_LATENCY,
    NAPS,
    Memories,
)

QUEUE = 0x80000


def count_reads(m, n, k, addr_a, addr_b):
    """DDR4 lines and GDDR6 bursts that the cores read for one job.

    The cores share their reads of A. Core 0 takes part in all of them. A burst ends at a
    512-byte line.
    """
    blocks = -(-k // 32)
    segments = range(0, blocks, SEGMENT_BLOCKS)
    shares = [share(m, n, core, CORES) for core in range(CORES)]

    def lines(address, vector, beats):
        first = address // 32 + vector * blocks
        return sum(
            (first + min(block + SEGMENT_BLOCKS, blocks) - 1) // beats
            - (first + block) // beats
            + 1
            for block in segments
        )

    def tiles(vectors, size):
        return -(-len(vectors) // size)

    passes = tiles(shares[0][1], TILE_COLUMNS)
    rounds = tiles(range(m), TILE_ROWS)
    # Places of all columns in their channels
    slots = [
        column - shares[core & ~1][1].start
        for core, (_, columns) in enumerate(shares)
        for column in columns
    ]
    return {
        "queue": 1,
        "a": passes * sum(lines(addr_a, row, 2) for row in range(m)),
        "sa": passes * m * len(segments),
        "sb": rounds * n * len(segments),
        "b": rounds * sum(lines(addr_b, slot, BURST_BEATS) for slot in slots),
    }


def lay_out(sizes, gen):
    """Place a job of each size in memory.

    Returns the buffers of DDR4 and of GDDR6 (see Memories), the M, N, address and values of
    each C, and how many reads the cores make.
    """
    ddr, results = [], []
    gddr = [[] for _ in range(CORES)]
    descriptors = b""
    reads = dict.fromkeys(("queue", "a", "sa", "sb", "b"), 0)
    # B and its scales have the same offsets in every GDDR6 channel.
    end, addr_b = 0x100000, 0x100000
    for m, n, k in sizes:
        a, sa = inputs(m, k, gen)
        b, sb = inputs(n, k, gen)
        addresses = []
        # A starts in the middle of a line.
        for name, size in (
            ("a", len(a)),
            ("sa", len(sa)),
            ("c", 3 * m * n),
        ):
            addresses.append(end + (32 if name == "a" else 0))
            end = -(-(addresses[-1] + size) // DC_BYTES) * DC_BYTES
        addr_a, addr_sa, addr_c = addresses
        shares = [share(m, n, core, CORES)[1] for core in range(CORES)]
        # The first channel has the most columns.
        most = sum(map(len, shares[:2]))
        addr_sb = addr_b + most * (len(b) // n)
        ddr += [("a", addr_a, a), ("sa", addr_sa, sa)]
        for core, columns in enumerate(shares):
            channel = CHANNELS[core // 2] << 33
            skipped = columns.start - shares[core & ~1].start
            for name, base, buf in (("b", addr_b, b), ("sb", addr_sb, sb)):
                stride = len(buf) // n
                mine = buf[columns.start * stride : columns.stop * stride]
                gddr[core].append((name, channel + base + skipped * stride, mine))
        descriptors += bytes(
            acx.gemm_descriptor(
                m, n, k, m == 1, addr_a, addr_b, addr_sa, addr_sb, addr_c
            )
        )
        for name, count in count_reads(m, n, k, addr_a, addr_b).items():
            reads[name] += count
        results.append((m, n, addr_c, expected((a, sa), (b, sb), k)))
        addr_b = addr_sb + most * (len(sb) // n)
    ddr.append(("queue", QUEUE, descriptors))
    return ddr, gddr, results, reads


def check_c(written, results, cores):
    """Compare what these cores wrote with the reference, and return the number of values."""
    words = 0
    for m, n, addr_c, want in results:
        for core in cores:
            rows, cols = share(m, n, core, CORES)
            words += len(rows) * len(cols)
            for j in (row * n + col for row in rows for col in cols):
                got = bytes(written[addr_c + 3 * j + h] for h in range(3))
                assert int.from_bytes(got, "little") == want[j], (m, n, core, j)
    return words


async def run(d, sizes, seed, failed=(), shared_path=False, latency=NAP_LATENCY):
    """Queue a job of each size, check C and return the cycles.

    Weights reach the `failed` cores as errors. With `shared_path`, the two readers of a
    core return their beats on one path. `latency` is that of each reader.
    """
    ddr, gddr, results, reads = lay_out(sizes, torch.Generator().manual_seed(seed))
    d.queue_base.value = QUEUE
    d.count.value = len(sizes)
    d.start.value = 1
    assert d.ready.value
    await tick(d)
    d.start.value = 0
    memories = Memories(d, random.Random(seed), ddr, gddr, shared_path, latency)
    cycles = await memories.serve(failed)
    words = check_c(memories.written, results, set(range(CORES)) - set(failed))
    if failed:
        return
    assert len(memories.written) == 3 * words
    # The readers take turns by 512-byte lines, so a small job may need only one of them.
    assert all(map(any, zip(memories.touched[::2], memories.touched[1::2])))
    assert memories.early and memories.overlaps
    counts = memories.counts
    assert counts == reads, f"made reads {counts}, expected {reads}"
    cocotb.log.info("%s: %d cycles, reads %s", sizes, cycles, counts)
    return cycles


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


@cocotb.test()
async def tc_array(d):
    """Time a job with three rows and two with a single row."""
    await reset(d)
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
    # Each core gets three columns, then four, and then a whole tile of long ones, where most of the
    # time goes to the weights. Memory always stalls at random here, so the limits leave about 10%.
    for size, limit in (
        ((3, 3 * CORES, 97), 950),
        ((1, 4 * CORES, 128), 475),
        ((1, TILE_COLUMNS * CORES, 1024), 2230),
    ):
        check_cycles(await run(d, [size], 815), limit, stalls=False)


# Some cores have nothing to do in the first job. In the second, only the first three cores go
# over A a second time. The last has more rows than columns, and every core goes over its
# weights twice.
UNEVEN = [
    (1, 3, 1057),
    (1, TILE_COLUMNS * CORES + 3, 33),
    (TILE_ROWS + 3, CORES + 1, 33),
]


@cocotb.test()
async def uneven_jobs(d):
    await reset(d)
    await run(d, UNEVEN, 816)


@cocotb.test()
async def shared_return_path(d):
    """Either reader of a core may have to wait for the other one's beat."""
    await reset(d)
    await run(d, UNEVEN, 818, shared_path=True)


@cocotb.test()
async def slow_first_reader(d):
    """Neither reader of a core waits for the other."""
    await reset(d)
    await run(d, [(1, TILE_COLUMNS * CORES, 1024)], 819, latency=(400, 40))


@cocotb.test()
@cocotb.parametrize(failed=[(0,), (1,), (0, 1, 3)])
async def failed_cores(d, failed):
    """Cores that fail stop sharing reads, and the others still finish the queue."""
    await reset(d)
    await run(d, UNEVEN, 817, [core for core in failed if core < CORES] or [0])
