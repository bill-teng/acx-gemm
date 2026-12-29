"""Check routing, arbitration and the bytes of C across the GDDR6 NAPs and the DDR4 interface."""

import random

import acx
import cocotb
import torch
from c_layout import FP24, FP24_BYTES, MXINT8, UNIT_BITS, c_image, share, write_beats
from check_gemm import (
    SEGMENT_BLOCKS,
    TILE_COLUMNS,
    TILE_ROWS,
    check_cycles,
    expected,
    inputs,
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
    Written,
)

QUEUE = 0x80000
# Cycles until DDR4 answers a write of a chained job, far longer than the next job takes
# to start
SLOW_RESPONSE = 200


def count_reads(m, n, k, addr_a, addr_b, unit_bits):
    """DDR4 lines and GDDR6 bursts that the cores read for one job.

    The cores share their reads of A. Core 0 takes part in all of them. A burst ends at a
    512-byte line.
    """
    blocks = -(-k // 32)
    segments = range(0, blocks, SEGMENT_BLOCKS)
    shares = [share(m, n, core, CORES, unit_bits) for core in range(CORES)]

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


def lay_out(sizes, outputs, chain, gen):
    """Place a job of each size in memory, with the format of its C.

    With `chain`, the A of each job after the first is the MXINT8 C of the job before it.
    Returns the buffers of DDR4 and of GDDR6 (see Memories), the M, N, address, bytes, mask
    and format of each C, and how many reads the cores make.
    """
    ddr, results = [], []
    gddr = [[] for _ in range(CORES)]
    descriptors = b""
    reads = dict.fromkeys(("queue", "a", "sa", "sb", "b"), 0)
    # B and its scales have the same offsets in every GDDR6 channel.
    end, addr_b = 0x100000, 0x100000
    for (m, n, k), output in zip(sizes, outputs, strict=True):
        if chain and results:
            rows, columns, addr_a, image, mask, previous = results[-1]
            assert (m, k, MXINT8) == (rows, columns, previous)
            elements = m * 32 * -(-k // 32)
            a, sa = image[:elements], image[elements:]
            addr_sa = addr_a + elements
            ddr += [
                ("a", addr_a, Written(mask[:elements])),
                ("sa", addr_sa, Written(mask[elements:])),
            ]
        else:
            a, sa = inputs(m, k, gen)
            # A starts in the middle of a line.
            addr_a = end + 32
            addr_sa = -(-(addr_a + len(a)) // DC_BYTES) * DC_BYTES
            end = -(-(addr_sa + len(sa)) // DC_BYTES) * DC_BYTES
            ddr += [("a", addr_a, a), ("sa", addr_sa, sa)]
        b, sb = inputs(n, k, gen)
        image, mask = c_image(expected((a, sa), (b, sb), k), m, n, output)
        addr_c = end
        end = -(-(addr_c + len(image)) // DC_BYTES) * DC_BYTES
        unit_bits = UNIT_BITS[output]
        shares = [share(m, n, core, CORES, unit_bits)[1] for core in range(CORES)]
        # The first channel has the most columns.
        most = sum(map(len, shares[:2]))
        addr_sb = addr_b + most * (len(b) // n)
        for core, columns in enumerate(shares):
            channel = CHANNELS[core // 2] << 33
            skipped = columns.start - shares[core & ~1].start
            for name, base, buf in (("b", addr_b, b), ("sb", addr_sb, sb)):
                stride = len(buf) // n
                mine = buf[columns.start * stride : columns.stop * stride]
                gddr[core].append((name, channel + base + skipped * stride, mine))
        descriptor = acx.gemm_descriptor(
            m, n, k, m == 1, addr_a, addr_b, addr_sa, addr_sb, addr_c, output
        )
        descriptors += bytes(descriptor)
        for name, count in count_reads(m, n, k, addr_a, addr_b, unit_bits).items():
            reads[name] += count
        results.append((m, n, addr_c, image, mask, output))
        addr_b = addr_sb + most * (len(sb) // n)
    ddr.append(("queue", QUEUE, descriptors))
    return ddr, gddr, results, reads


def share_bytes(m, n, output, core):
    """Offsets in the C of a job of the bytes that a core writes."""
    rows, cols = share(m, n, core, CORES, UNIT_BITS[output])
    if output == FP24:
        return [
            FP24_BYTES * (row * n + col) + i
            for row in rows
            for col in cols
            for i in range(FP24_BYTES)
        ]
    blocks = -(-n // 32)
    scale_stride = -(-blocks // 32) * 32
    mine = range(cols.start // 32, -(-cols.stop // 32)) if cols else ()
    offsets = []
    for row in rows:
        for block in mine:
            data = 32 * (row * blocks + block)
            offsets.extend(range(data, data + 32))
            offsets.append(32 * m * blocks + row * scale_stride + block)
    return offsets


def check_c(written, results, cores):
    """Compare what the array wrote with the reference. The bytes of `cores` must all be there."""
    want, due = {}, set()
    for m, n, addr_c, image, mask, output in results:
        want.update((addr_c + i, image[i]) for i, wanted in enumerate(mask) if wanted)
        for core in cores:
            due.update(addr_c + i for i in share_bytes(m, n, output, core))
    wrong = [hex(a) for a, byte in written.items() if want.get(a) != byte]
    assert not wrong, f"{len(wrong)} written bytes are not those of C: {wrong[:4]}"
    missing = due - written.keys()
    assert not missing, f"{len(missing)} bytes of C are missing: {hex(min(missing))}"
    if len(cores) == CORES:
        assert len(written) == len(want), "the shares do not make up C"


async def run(
    d,
    sizes,
    seed,
    failed=(),
    shared_path=False,
    outputs=None,
    chain=False,
    latency=NAP_LATENCY,
):
    """Queue a job of each size, check C and return the cycles.

    Weights reach the `failed` cores as errors. With `shared_path`, the two readers of a
    core return their beats on one path. `latency` is that of each reader. C is FP24 unless
    `outputs` gives each job a format. With `chain`, each job reads the C of the one before
    it, and DDR4 is slow to answer writes.
    """
    outputs = outputs or [FP24] * len(sizes)
    gen = torch.Generator().manual_seed(seed)
    ddr, gddr, results, reads = lay_out(sizes, outputs, chain, gen)
    d.queue_base.value = QUEUE
    d.count.value = len(sizes)
    d.start.value = 1
    assert d.ready.value
    await tick(d)
    d.start.value = 0
    memories = Memories(d, random.Random(seed), ddr, gddr, shared_path, latency)
    if chain:
        memories.write_latency = SLOW_RESPONSE
    cycles = await memories.serve(failed)
    check_c(memories.written, results, set(range(CORES)) - set(failed))
    if failed:
        return
    beats = sum(
        write_beats(*share(m, n, core, CORES, UNIT_BITS[output]), n, output)
        for m, n, _, _, _, output in results
        for core in range(CORES)
    )
    assert memories.beats == beats, f"{memories.beats} write beats, expected {beats}"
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
    # Each core gets three columns, then four, and then 16 long ones, where most of the time goes
    # to the weights. Memory always stalls at random here, so the limits leave about 10%.
    for size, limit in (
        ((3, 3 * CORES, 97), 950),
        ((1, 4 * CORES, 128), 475),
        ((1, 16 * CORES, 1024), 2230),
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


# Both formats in one queue, with one column to more than a beat of scales in a row. The jobs
# with few columns leave most cores without work.
MIXED = [
    ((1, 1, 65), MXINT8),
    ((2, 31, 65), MXINT8),
    ((1, 32, 65), FP24),
    ((2, 32, 33), MXINT8),
    ((1, 33, 65), MXINT8),
    ((3, 129, 33), MXINT8),
    ((2, 129, 65), FP24),
    ((1, 1024, 33), MXINT8),
    ((2, 1056, 33), MXINT8),
    ((1, 3, 1057), MXINT8),
    ((TILE_ROWS + 3, 33, 33), MXINT8),
]


@cocotb.test()
async def mixed_formats(d):
    await reset(d)
    sizes, outputs = zip(*MIXED)
    await run(d, sizes, 819, outputs=outputs)


@cocotb.test()
async def failed_core_mxint8(d):
    """Core 0, which leads the shared reads, fails during the first MXINT8 job."""
    await reset(d)
    await run(d, UNEVEN, 820, [0], outputs=[MXINT8] * len(UNEVEN))


# A of each second job is the C of the first. With two rows, every core reads what the others
# wrote last as soon as the job starts. Then more rows than cores and than a tile.
MANY_ROWS = max(CORES, TILE_ROWS) + 2
CHAINS = [
    [
        ((2, TILE_COLUMNS * CORES - 5, 33), MXINT8),
        ((2, CORES + 1, TILE_COLUMNS * CORES - 5), MXINT8),
    ],
    [((MANY_ROWS, 131, 33), MXINT8), ((MANY_ROWS, CORES + 1, 131), FP24)],
]


@cocotb.test()
async def chained_jobs(d):
    await reset(d)
    for seed, chain in enumerate(CHAINS, 821):
        sizes, outputs = zip(*chain)
        await run(d, sizes, seed, outputs=outputs, chain=True)


@cocotb.test()
async def slow_first_reader(d):
    """Neither reader of a core waits for the other."""
    await reset(d)
    await run(d, [(1, TILE_COLUMNS * CORES, 1024)], 823, latency=(400, 40))


@cocotb.test()
@cocotb.parametrize(failed=[(0,), (1,), (0, 1, 3)])
async def failed_cores(d, failed):
    """Cores that fail stop sharing reads, and the others still finish the queue."""
    await reset(d)
    await run(d, UNEVEN, 817, [core for core in failed if core < CORES] or [0])
