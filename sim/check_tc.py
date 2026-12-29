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
    written_beats,
)
from memory import tick
from tc_memory import CORES, DC_BYTES, NAPS, Memories

MERGE_WRITES = int(cocotb.plusargs["merge_writes"])
PAIRS = (CORES + 1) // 2
QUEUE = 0x80000


def count_reads(m, n, k, addr_a):
    """DDR4 lines and GDDR6 beats that the cores read for one job.

    Cores that split the columns share their reads of A. Core 0 takes part in all of them.
    """
    blocks = -(-k // 32)
    segments = range(0, blocks, SEGMENT_BLOCKS)
    shares = [share(m, n, core, CORES) for core in range(CORES)]

    def lines(row):
        first = addr_a // 32 + row * blocks
        return sum(
            (first + min(block + SEGMENT_BLOCKS, blocks) - 1) // 2
            - (first + block) // 2
            + 1
            for block in segments
        )

    def tiles(vectors, size):
        return -(-len(vectors) // size)

    passes = tiles(shares[0][1], TILE_COLUMNS)
    columns = sum(len(c) * tiles(r, TILE_ROWS) for r, c in shares)
    return {
        "queue": 1,
        "a": passes * sum(map(lines, range(m))),
        "sa": passes * m * len(segments),
        "sb": columns * len(segments),
        "b": columns * blocks,
    }


def lay_out(sizes, gen):
    """Place a job of each size in memory.

    Returns the buffers of DDR4 and of GDDR6 (see Memories), the M, N, address and values of
    each C, and how many reads the cores make.
    """
    ddr, gddr, results = [], [], []
    descriptors = b""
    reads = dict.fromkeys(("queue", "a", "sa", "sb", "b"), 0)
    end, addr_b = 0x100000, 0x100000000
    for m, n, k in sizes:
        a, sa = inputs(m, k, gen)
        b, sb = inputs(n, k, gen)
        addresses = []
        # A starts in the middle of a line.
        for name, size in (
            ("a", len(a)),
            ("sa", len(sa)),
            ("sb", len(sb)),
            ("c", 3 * m * n),
        ):
            addresses.append(end + (32 if name == "a" else 0))
            end = -(-(addresses[-1] + size) // DC_BYTES) * DC_BYTES
        addr_a, addr_sa, addr_sb, addr_c = addresses
        ddr += [("a", addr_a, a), ("sa", addr_sa, sa), ("sb", addr_sb, sb)]
        gddr.append((addr_b, b, m, n))
        descriptors += bytes(
            acx.gemm_descriptor(
                m, n, k, m == 1, addr_a, addr_b, addr_sa, addr_sb, addr_c
            )
        )
        for name, count in count_reads(m, n, k, addr_a).items():
            reads[name] += count
        results.append((m, n, addr_c, expected((a, sa), (b, sb), k)))
        addr_b += len(b)
    ddr.append(("queue", QUEUE, descriptors))
    return ddr, gddr, results, reads


def check_c(written, results, cores):
    """Compare what these cores wrote with the reference.

    Returns the number of values, and the writes that the engines send for them.
    """
    words = beats = 0
    for m, n, addr_c, want in results:
        for core in cores:
            rows, cols = share(m, n, core, CORES)
            words += len(rows) * len(cols)
            beats += written_beats(rows, cols, 0, n)
            for j in (row * n + col for row in rows for col in cols):
                got = bytes(written[addr_c + 3 * j + h] for h in range(3))
                assert int.from_bytes(got, "little") == want[j], (m, n, core, j)
    return words, beats


async def run(d, sizes, seed, failed=(), shared_path=False):
    """Queue a job of each size, and check C.

    Weights reach the `failed` cores as errors. With `shared_path`, the two readers of a
    core return their beats on one path.
    Returns the cycles, and how many DDR4 writes the arbiter saved by merging.
    """
    ddr, gddr, results, reads = lay_out(sizes, torch.Generator().manual_seed(seed))
    d.queue_base.value = QUEUE
    d.count.value = len(sizes)
    d.start.value = 1
    assert d.ready.value
    await tick(d)
    d.start.value = 0
    memories = Memories(d, random.Random(seed), ddr, gddr, shared_path)
    cycles = await memories.serve(failed)
    cores = set(range(CORES)) - set(failed)
    words, beats = check_c(memories.written, results, cores)
    if failed:
        return
    assert len(memories.written) == 3 * words
    assert all(memories.touched)
    assert memories.parallel and memories.early and memories.overlaps
    counts = memories.counts
    assert counts == reads, f"made reads {counts}, expected {reads}"
    # The engines send `beats` writes. The arbiter can merge those of different pairs of cores, and
    # how many it merges depends on the job and on timing.
    writes = memories.ddr_writes
    if MERGE_WRITES:
        lines = {address // DC_BYTES for address in memories.written}
        assert len(lines) <= writes <= beats
    else:
        assert writes == beats
    cocotb.log.info("%s: %d cycles, %d writes, reads %s", sizes, cycles, writes, counts)
    return cycles, beats - writes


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
    """Time a job that is split by rows, and one that is split by columns."""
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
    # Each core gets three rows, or four columns when there is a single row.
    # Memory always stalls at random here, so the limits leave about 10%.
    for size, limit in (((3 * CORES, 3, 97), 1070), ((1, 4 * CORES, 128), 620)):
        cycles, saved = await run(d, [size], 815)
        check_cycles(cycles, limit, stalls=False)
        # In these jobs, different pairs write to the same lines at about the same time.
        if MERGE_WRITES and PAIRS > 1:
            assert saved > 0


# Some cores have nothing to do in the first job. In the others, only the first three cores
# go over A, or over the weights, a second time.
UNEVEN = [
    (1, 3, 1057),
    (1, TILE_COLUMNS * CORES + 3, 33),
    (TILE_ROWS * CORES + 3, 1, 33),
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
@cocotb.parametrize(failed=[(0,), (1,), (0, 1, 3)])
async def failed_cores(d, failed):
    """Cores that fail stop sharing reads, and the others still finish the queue."""
    await reset(d)
    await run(d, UNEVEN, 817, [core for core in failed if core < CORES] or [0])
