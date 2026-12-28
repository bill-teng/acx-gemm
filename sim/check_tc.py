"""Check routing, arbitration and FP24 results across the GDDR6 NAPs and one DDR4 direct interface."""

import random
from collections import deque

import acx
import cocotb
import torch
from check_gemm import assert_fp24_equal, check_cycles, expected, inputs, tick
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
# Reads each core makes per job, by decode mode. GDDR6 serves b in beats, and DDR4 the rest
# in lines. A row of A starts in the middle of a line, so its four beats span three lines.
CORE_READS = {
    False: {"queue": 1, "a": 9, "sa": 3, "sb": 3, "b": 12},
    True: {"queue": 1, "a": 3, "sa": 1, "sb": 4, "b": 16},
}
# Limits for 32 cores. Memory always stalls at random here, so they leave about 10%.
CYCLE_LIMITS = {False: 1380, True: 775}


def field(word, i, width=1):
    return (word >> (i * width)) & ((1 << width) - 1)


async def run(d, decode, k, seed):
    gen = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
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
    # Reads in flight on every NAP, and then on DDR4. Each finishes in order.
    pending = [deque() for _ in range(NAPS + 1)]
    sent = set()
    aws, wds, responses = deque(), deque(), deque()
    touched = [0] * NAPS
    counts = {"queue": 0, "a": 0, "sa": 0, "sb": 0, "b": 0}
    early = parallel = overlaps = 0
    memory = {}
    ddr = [
        ("queue", addr_queue, queue),
        ("a", addr_a, a),
        ("sa", addr_sa, sa),
        ("sb", addr_sb, sb),
    ]
    for cycle in range(50000):
        ar = rng.getrandbits(NAPS)
        d.arready.value = ar
        d.dc_arready.value = rar = rng.random() > READ_STALL
        d.dc_awready.value = wa = rng.random() > WRITE_STALL
        d.dc_wready.value = ww = rng.random() > WRITE_STALL
        responding = bool(responses) and responses[0] <= cycle
        d.dc_bvalid.value = responding
        data = valid = 0
        for i, queue in enumerate(pending):
            if not queue:
                continue
            word, due = queue[0]
            if i not in sent and (cycle < due or rng.random() < RESPONSE_STALL):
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

        assert not get("error")
        if get("done"):
            assert not any((*pending, aws, wds, responses))
            await tick(d)
            break
        requests = get("arvalid") & ar
        accepts = (get("rready") | (get("dc_rready") << NAPS)) & valid
        assert not (get("awvalid") | get("wvalid"))
        for i in list(sent):
            if field(accepts, i):
                pending[i].popleft()
                sent.remove(i)
            elif i < NAPS and i % 2 and not field(valid, i - 1):
                early += 1
        if requests:
            aa = get("araddr")
            assert get("arlen") == 0
            for i in range(NAPS):
                if not field(requests, i):
                    continue
                address = field(aa, i, 64)
                t = i // 2
                offset = address - addr_b
                assert address % 32 == 0 and 0 <= offset < len(b)
                if decode:
                    assert offset // (len(b) // n) % CORES == t
                touched[i] += 1
                counts["b"] += 1
                if i % 2 == 0 and field(requests, i + 1):
                    parallel += 1
                word = int.from_bytes(b[offset : offset + 32], "little")
                pending[i].append((word, cycle + NAP_LATENCY[i % 2]))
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
                    assert (
                        aw + off not in memory
                        and addr_c <= aw + off < addr_c + 3 * m * n
                    )
                    memory[aw + off] = field(word, off, 8)
            responses.append(cycle + DDR_LATENCY)
        await tick(d)
    else:
        raise AssertionError("the array never finished")
    assert all(touched) and parallel and early and overlaps
    reads = {name: CORES * count for name, count in CORE_READS[decode].items()}
    assert counts == reads, f"made reads {counts}, expected {reads}"
    assert len(memory) == 3 * m * n
    got_words = [
        int.from_bytes(bytes(memory[addr_c + 3 * j + h] for h in range(3)), "little")
        for j in range(m * n)
    ]
    assert_fp24_equal(got_words, expected(a, b, sa, sb, m, n, k))
    cocotb.log.info("decode=%s: %d cycles, reads %s", decode, cycle + 1, counts)
    check_cycles(cycle + 1, CYCLE_LIMITS[decode], stalls=False)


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
    await run(d, False, 97, 815)
    await run(d, True, 128, 816)
