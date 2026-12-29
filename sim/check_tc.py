"""Check routing, arbitration and FP24 results across the GDDR6 NAPs and one DDR4 direct interface."""

import random
from collections import deque

import acx
import cocotb
import torch
from check_gemm import (
    COMBINE_WRITES,
    SEGMENT_BLOCKS,
    TILE_COLUMNS,
    TILE_ROWS,
    check_cycles,
    expected,
    inputs,
    share,
    tick,
    written_beats,
)
from cocotb.triggers import Timer

CORES = int(cocotb.plusargs["num_tc"])
NAPS = 2 * CORES
DATA_BITS = NAPS * 256
DC_SIZE = 6
DC_BYTES = 1 << DC_SIZE
READ_STALL = 0.2
WRITE_STALL = 0.35
RESPONSE_STALL = 0.15
DDR_LATENCY = 30
# The second reader of a core is faster, so its beats arrive before the first reader's.
NAP_LATENCY = (45, 40)


def field(word, i, width=1):
    return (word >> (i * width)) & ((1 << width) - 1)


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


async def run(d, sizes, seed, failed=(), shared_path=False):
    """Queue a job of each size, and check C. Weights reach the `failed` cores as errors.

    With `shared_path`, the two readers of a core return their beats on one path.
    Returns the cycles, the DDR4 writes, and the beats of C that hold values of each
    pair of cores, counted pair by pair.
    """
    gen = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    ddr, gddr, jobs = [], [], []
    descriptors = b""
    reads = dict.fromkeys(("queue", "a", "sa", "sb", "b"), 0)
    addr_queue, end, addr_b = 0x80000, 0x100000, 0x100000000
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
        jobs.append((m, n, addr_c, expected(a, b, sa, sb, m, n, k)))
        addr_b += len(b)
    ddr.append(("queue", addr_queue, descriptors))
    d.queue_base.value = addr_queue
    d.count.value = len(sizes)
    d.start.value = 1
    assert d.ready.value
    await tick(d)
    d.start.value = 0
    # Reads in flight on every NAP, and then on DDR4. Each finishes in order.
    pending = [deque() for _ in range(NAPS + 1)]
    sent = set()
    # Numbers the weight reads of each core, to tell which of two beats belongs to the older read.
    asked = [0] * CORES
    aws, wds, responses = deque(), deque(), deque()
    touched = [0] * NAPS
    counts = dict.fromkeys(reads, 0)
    early = parallel = overlaps = 0
    memory = {}
    ddr_writes = 0
    d.rresp.value = sum(2 << (2 * i) for i in range(NAPS) if i // 2 in failed)
    for cycle in range(50000):
        ar = rng.getrandbits(NAPS)
        d.arready.value = ar
        d.dc_arready.value = rar = rng.random() > READ_STALL
        d.dc_awready.value = wa = rng.random() > WRITE_STALL
        d.dc_wready.value = ww = rng.random() > WRITE_STALL
        responding = bool(responses) and responses[0] <= cycle
        d.dc_bvalid.value = responding
        data = valid = 0
        if shared_path:
            # A beat holds its path until it is accepted.
            for core in range(CORES):
                readers = (2 * core, 2 * core + 1)
                due = [i for i in readers if pending[i] and pending[i][0][1] <= cycle]
                if due and not sent.intersection(readers):
                    sent.add(rng.choice(due))
        for i, queue in enumerate(pending):
            if not queue:
                continue
            word, due = queue[0][:2]
            if i not in sent and (
                (shared_path and i < NAPS)
                or cycle < due
                or rng.random() < RESPONSE_STALL
            ):
                continue
            sent.add(i)
            valid |= 1 << i
            data |= word << (i * 256)
        d.rdata.value = data & ((1 << DATA_BITS) - 1)
        d.rvalid.value = valid & ((1 << NAPS) - 1)
        d.rlast.value = (1 << NAPS) - 1
        d.dc_rdata.value = data >> DATA_BITS
        d.dc_rvalid.value = valid >> NAPS
        d.dc_rlast.value = 1
        await Timer(1, unit="ns")

        def get(name):
            return int(getattr(d, name).value)

        assert get("rready") == (1 << NAPS) - 1
        if get("done"):
            assert get("error") == bool(failed)
            assert not any((*pending, aws, wds, responses))
            await tick(d)
            break
        requests = get("arvalid") & ar
        accepts = (get("rready") | (get("dc_rready") << NAPS)) & valid
        assert not (get("awvalid") | get("wvalid"))
        # In order, so a beat that reader 0 sends now is gone before reader 1 checks what it owes.
        for i in sorted(sent):
            if field(accepts, i):
                beat = pending[i].popleft()
                sent.remove(i)
                if i < NAPS and i % 2 and pending[i - 1]:
                    early += pending[i - 1][0][2] <= beat[2]
        if requests:
            aa = get("araddr")
            assert get("arlen") == 0
            for i in range(NAPS):
                if not field(requests, i):
                    continue
                address = field(aa, i, 64)
                assert address % 32 == 0
                ((base, b, m, n),) = (
                    job for job in gddr if 0 <= address - job[0] < len(job[1])
                )
                offset = address - base
                assert offset // (len(b) // n) in share(m, n, i // 2, CORES)[1]
                touched[i] += 1
                counts["b"] += 1
                if i % 2 == 0 and field(requests, i + 1):
                    parallel += 1
                word = int.from_bytes(b[offset : offset + 32], "little")
                pending[i].append((word, cycle + NAP_LATENCY[i % 2], asked[i // 2]))
        for core in range(CORES):
            offered = field(get("arvalid"), 2 * core, 2)
            if offered and not offered & ~field(ar, 2 * core, 2):
                asked[core] += 1
        if rar and get("dc_arvalid"):
            pos = get("dc_araddr")
            assert (
                pos % DC_BYTES == 0
                and get("dc_arsize") == DC_SIZE
                and get("dc_arlen") == 0
            )
            line = bytearray([0xCD]) * DC_BYTES
            hits = 0
            for name, base, buf in ddr:
                lo, hi = max(pos, base), min(pos + DC_BYTES, base + len(buf))
                if hi > lo:
                    line[lo - pos : hi - pos] = buf[lo - base : hi - base]
                    counts[name] += 1
                    hits += 1
            assert hits == 1, hex(pos)
            pending[NAPS].append((int.from_bytes(line, "little"), cycle + DDR_LATENCY))
            overlaps += len(pending[NAPS]) > 1
        if responding and get("dc_bready"):
            responses.popleft()
        if wa and get("dc_awvalid"):
            aws.append(get("dc_awaddr"))
            assert aws[-1] % DC_BYTES == 0 and get("dc_awsize") == DC_SIZE
        if ww and get("dc_wvalid"):
            wds.append((get("dc_wdata"), get("dc_wstrb")))
        if aws and wds:
            aw, (word, enable) = aws.popleft(), wds.popleft()
            for off in range(DC_BYTES):
                if field(enable, off):
                    assert aw + off not in memory
                    memory[aw + off] = field(word, off, 8)
            responses.append(cycle + DDR_LATENCY)
            ddr_writes += 1
        await tick(d)
    else:
        raise AssertionError("the array never finished")
    words = beats = 0
    pair_beats = set()
    for m, n, addr_c, want in jobs:
        for core in set(range(CORES)) - set(failed):
            rows, cols = share(m, n, core, CORES)
            words += len(rows) * len(cols)
            beats += written_beats(rows, cols, 0, n)
            for j in (row * n + col for row in rows for col in cols):
                got = bytes(memory[addr_c + 3 * j + h] for h in range(3))
                pair_beats.update(
                    (core // 2, (addr_c + 3 * j + h) // 32) for h in range(3)
                )
                assert int.from_bytes(got, "little") == want[j], (m, n, core, j)
    if failed:
        return
    assert len(memory) == 3 * words
    assert all(touched) and parallel and early and overlaps
    assert counts == reads, f"made reads {counts}, expected {reads}"
    # The engines send `beats` writes. Merging those of different cores depends on timing.
    if COMBINE_WRITES:
        assert len({address // DC_BYTES for address in memory}) <= ddr_writes <= beats
    else:
        assert ddr_writes == beats
    cocotb.log.info(
        "%s: %d cycles, %d writes, reads %s", sizes, cycle + 1, ddr_writes, counts
    )
    return cycle + 1, ddr_writes, len(pair_beats)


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
    for size, limit in (((3 * CORES, 3, 97), 950), ((1, 4 * CORES, 128), 410)):
        cycles, writes, pair_beats = await run(d, [size], 815)
        check_cycles(cycles, limit, stalls=False)
        # A pair needs a write for each of its beats unless the arbiter merges them with
        # those of other pairs. That is only sure to save writes with the default settings.
        if "cycle_limits" in cocotb.plusargs:
            assert writes < pair_beats, f"{writes} writes for {pair_beats} pair beats"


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
