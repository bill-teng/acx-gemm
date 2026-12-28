"""Check routing, arbitration and FP24 results across the GDDR6 NAPs and one DDR4 direct interface."""

import random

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
# Beats each core reads per request, by decode mode. DDR4 serves a, sa and sb.
CORE_BEATS = {
    False: {"a": 36, "sa": 9, "sb": 3, "b": 24},
    True: {"a": 8, "sa": 1, "sb": 4, "b": 16},
}
# Limits for 32 cores. Memory always stalls at random here, so they leave about 10%.
CYCLE_LIMITS = {False: 11200, True: 3000}


def pack(items, width):
    return sum(int(x) << (i * width) for i, x in enumerate(items))


def field(word, i, width=1):
    return (word >> (i * width)) & ((1 << width) - 1)


async def run(d, decode, k, seed):
    gen = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    m, n = (1, 4) if decode else (3, 3)
    # A and its scales are shared. B and its scales are sliced by column.
    a, sa = inputs(m, k, gen)
    b, sb = inputs(CORES * n, k, gen)
    addr_a, addr_sa, addr_sb, addr_c = 0x100020, 0x200000, 0x300000, 0x400000
    addr_b = 0x100000000
    stride = (3 * m * n + 31) // 32 * 32
    bases = {
        "a_base": [addr_a] * CORES,
        "sa_base": [addr_sa] * CORES,
        "b_base": [addr_b + i * len(b) // CORES for i in range(CORES)],
        "sb_base": [addr_sb + i * len(sb) // CORES for i in range(CORES)],
        "c_base": [addr_c + i * stride for i in range(CORES)],
    }
    for name, items in bases.items():
        getattr(d, name).value = pack(items, 64)
    d.m.value = pack([m] * CORES, 32)
    d.n.value = pack([n] * CORES, 32)
    d.k.value = pack([k] * CORES, 32)
    mask = (1 << CORES) - 1
    d.decode.value = mask if decode else 0
    d.start.value = mask
    assert int(d.ready.value) == mask
    await tick(d)
    d.start.value = 0
    pending = {}
    sent = set()
    aw = wd = None
    response = False
    touched = [0] * NAPS
    counts = {"a": 0, "sa": 0, "sb": 0, "b": 0}
    done = early = parallel = 0
    memory = {}
    ddr = [("a", addr_a, a), ("sa", addr_sa, sa), ("sb", addr_sb, sb)]
    for cycle in range(50000):
        ar = rng.getrandbits(NAPS)
        d.arready.value = ar
        d.dc_arready.value = rar = rng.random() > READ_STALL
        d.dc_awready.value = wa = rng.random() > WRITE_STALL
        d.dc_wready.value = ww = rng.random() > WRITE_STALL
        d.dc_bvalid.value = response
        data = valid = 0
        for i, (word, due) in pending.items():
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
        assert not (done & get("done"))
        done |= get("done")
        if done == mask:
            assert not pending and not response and aw is None and wd is None
            await tick(d)
            break
        requests = get("arvalid") & ar
        accepts = (get("rready") | (get("dc_rready") << NAPS)) & valid
        assert not (get("awvalid") | get("wvalid"))
        for i in list(sent):
            if field(accepts, i):
                del pending[i]
                sent.remove(i)
            elif i < NAPS and i % 2 and i - 1 in pending and not field(valid, i - 1):
                early += 1
        if requests:
            aa = get("araddr")
            assert get("arlen") == 0
            for i in range(NAPS):
                if not field(requests, i):
                    continue
                assert i not in pending
                address = field(aa, i, 64)
                t = i // 2
                assert (
                    address % 32 == 0
                    and bases["b_base"][t]
                    <= address
                    < bases["b_base"][t] + len(b) // CORES
                )
                offset = address - addr_b
                touched[i] += 1
                counts["b"] += 1
                if i % 2 == 0 and field(requests, i + 1):
                    parallel += 1
                pending[i] = (
                    int.from_bytes(b[offset : offset + 32], "little"),
                    cycle + (5 if i % 2 == 0 else 1),
                )
        if rar and get("dc_arvalid"):
            pos = get("dc_araddr")
            assert (
                pos % DC_BYTES == 0
                and NAPS not in pending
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
            pending[NAPS] = (int.from_bytes(line, "little"), cycle + 2)
        if response and get("dc_bready"):
            response = False
        if wa and get("dc_awvalid"):
            assert aw is None
            aw = get("dc_awaddr")
            assert aw % DC_BYTES == 0 and get("dc_awsize") == DC_SIZE
        if ww and get("dc_wvalid"):
            assert wd is None
            wd = (get("dc_wdata"), get("dc_wstrb"))
        if aw is not None and wd is not None:
            word, enable = wd
            for off in range(DC_BYTES):
                if field(enable, off):
                    assert (
                        aw + off not in memory
                        and addr_c <= aw + off < addr_c + stride * CORES
                    )
                    memory[aw + off] = field(word, off, 8)
            response = True
            aw = wd = None
        await tick(d)
    else:
        raise AssertionError(f"stuck TCs {mask ^ done:#x}")
    assert all(touched) and parallel and early
    beats = {name: CORES * count for name, count in CORE_BEATS[decode].items()}
    assert counts == beats, f"read beats {counts}, expected {beats}"
    assert len(memory) == CORES * m * n * 3
    for t in range(CORES):
        bt = b[t * len(b) // CORES : (t + 1) * len(b) // CORES]
        st = sb[t * len(sb) // CORES : (t + 1) * len(sb) // CORES]
        got_words = [
            int.from_bytes(
                bytes(memory[bases["c_base"][t] + 3 * j + h] for h in range(3)),
                "little",
            )
            for j in range(m * n)
        ]
        assert_fp24_equal(got_words, expected(a, bt, sa, st, m, n, k))
    cocotb.log.info("decode=%s: %d cycles, read beats %s", decode, cycle + 1, counts)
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
        len(d.start) == CORES
        and len(d.arvalid) == NAPS
        and len(d.dc_rdata) == DC_BYTES * 8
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
    # Drive every descriptor input so no X reaches engine, fabric or direct.
    for pin in (
        "m",
        "n",
        "k",
        "a_base",
        "b_base",
        "sa_base",
        "sb_base",
        "c_base",
        "decode",
    ):
        getattr(d, pin).value = 0
    d.rst.value = 1
    await tick(d)
    d.rst.value = 0
    await tick(d)
    # A nonrepresentable direct address must never wrap into another tensor.
    d.start.value = 1
    d.a_base.value = 1 << 40
    d.m.value = d.n.value = d.k.value = 32
    await tick(d)
    assert int(d.error.value) == 1 and not int(d.dc_arvalid.value)
    d.start.value = 0
    await tick(d)
    await run(d, False, 97, 815)
    await run(d, True, 128, 816)
