"""Simulated memories of the tensor cores: GDDR6 behind the NAPs, and DDR4."""

import cocotb
from cocotb.triggers import Timer
from memory import tick

CORES = int(cocotb.plusargs["num_tc"])
NAPS = 2 * CORES
DATA_BITS = NAPS * 256
DC_SIZE = 6
DC_BYTES = 1 << DC_SIZE
READ_STALL = 0.2
WRITE_STALL = 0.35
RESPONSE_STALL = 0.15


def field(word, i, width=1):
    return (word >> (i * width)) & ((1 << width) - 1)


class Memories:
    """GDDR6 holds B, and DDR4 holds the queue, A, the scales and C.

    `ddr` lists the name, address and bytes of each buffer in DDR4. `b` is the address,
    bytes, M and N of B, and `c` the addresses of C.
    """

    def __init__(self, d, rng, ddr, b, c):
        self.d, self.rng = d, rng
        self.ddr, self.b, self.c = ddr, b, c
        # Reads in flight by NAP, with DDR4 as number NAPS: the beat, and its first cycle.
        self.pending = {}
        self.sent = set()
        self.aw = self.wd = None
        self.response = False
        self.written = {}
        self.touched = [0] * NAPS
        self.counts = dict.fromkeys(("queue", "a", "sa", "sb", "b"), 0)
        # How often the two readers of a core ask together, and the second is answered first
        self.parallel = self.early = 0

    def get(self, name):
        return int(getattr(self.d, name).value)

    def drive(self, cycle):
        """Offer the beats that are due. All channels stall at random."""
        d, rng = self.d, self.rng
        d.arready.value = rng.getrandbits(NAPS)
        d.dc_arready.value = rng.random() > READ_STALL
        d.dc_awready.value = rng.random() > WRITE_STALL
        d.dc_wready.value = rng.random() > WRITE_STALL
        d.dc_bvalid.value = self.response
        data = valid = 0
        for i, (word, due) in self.pending.items():
            if i not in self.sent and (cycle < due or rng.random() < RESPONSE_STALL):
                continue
            self.sent.add(i)
            valid |= 1 << i
            data |= word << (i * 256)
        d.rdata.value = data & ((1 << DATA_BITS) - 1)
        d.rvalid.value = valid & ((1 << NAPS) - 1)
        d.rlast.value = (1 << NAPS) - 1
        d.dc_rdata.value = data >> DATA_BITS
        d.dc_rvalid.value = valid >> NAPS
        d.dc_rlast.value = 1

    def finish_reads(self):
        """Drop the beats that the array accepts."""
        valid = self.get("rvalid")
        accepts = self.get("rready") | (self.get("dc_rready") << NAPS)
        for i in list(self.sent):
            if field(accepts, i):
                del self.pending[i]
                self.sent.remove(i)
            elif i < NAPS and i % 2:
                self.early += i - 1 in self.pending and not field(valid, i - 1)

    def read_gddr(self, cycle):
        """Accept the reads of B. Nothing may be written to GDDR6."""
        assert not (self.get("awvalid") | self.get("wvalid"))
        requests = self.get("arvalid") & self.get("arready")
        if not requests:
            return
        assert self.get("arlen") == 0
        addresses = self.get("araddr")
        base, b, m, n = self.b
        for i in range(NAPS):
            if not field(requests, i):
                continue
            assert i not in self.pending
            address = field(addresses, i, 64)
            offset = address - base
            assert address % 32 == 0 and 0 <= offset < len(b)
            if m == 1:
                # The cores divide the columns of a single row.
                assert offset // (len(b) // n) % CORES == i // 2
            self.touched[i] += 1
            self.counts["b"] += 1
            self.parallel += i % 2 == 0 and field(requests, i + 1)
            word = int.from_bytes(b[offset : offset + 32], "little")
            self.pending[i] = (word, cycle + (5 if i % 2 == 0 else 1))

    def read_ddr(self, cycle):
        """Accept a read of one DDR4 line, which must hold data of exactly one buffer."""
        if not (self.get("dc_arvalid") and self.get("dc_arready")):
            return
        pos = self.get("dc_araddr")
        assert (
            pos % DC_BYTES == 0
            and NAPS not in self.pending
            and self.get("dc_arsize") == DC_SIZE
            and self.get("dc_arlen") == 0
        )
        line = bytearray([0xCD]) * DC_BYTES
        hits = 0
        for name, base, buf in self.ddr:
            lo, hi = max(pos, base), min(pos + DC_BYTES, base + len(buf))
            if hi > lo:
                line[lo - pos : hi - pos] = buf[lo - base : hi - base]
                self.counts[name] += 1
                hits += 1
        assert hits == 1, hex(pos)
        self.pending[NAPS] = (int.from_bytes(line, "little"), cycle + 2)

    def write_ddr(self):
        """Accept writes to DDR4. Each byte of C is written once."""
        if self.response and self.get("dc_bready"):
            self.response = False
        if self.get("dc_awvalid") and self.get("dc_awready"):
            assert self.aw is None
            self.aw = self.get("dc_awaddr")
            assert self.aw % DC_BYTES == 0 and self.get("dc_awsize") == DC_SIZE
        if self.get("dc_wvalid") and self.get("dc_wready"):
            assert self.wd is None
            self.wd = (self.get("dc_wdata"), self.get("dc_wstrb"))
        if self.aw is not None and self.wd is not None:
            word, enable = self.wd
            for off in range(DC_BYTES):
                if field(enable, off):
                    address = self.aw + off
                    assert address not in self.written and address in self.c
                    self.written[address] = field(word, off, 8)
            self.response = True
            self.aw = self.wd = None

    async def serve(self):
        """Answer the array until it is done, and return the cycles."""
        for cycle in range(50000):
            self.drive(cycle)
            await Timer(1, unit="ns")
            assert not self.get("error")
            if self.get("done"):
                assert not self.pending and not self.response
                assert self.aw is None and self.wd is None
                await tick(self.d)
                return cycle + 1
            self.finish_reads()
            self.read_gddr(cycle)
            self.read_ddr(cycle)
            self.write_ddr()
            await tick(self.d)
        raise AssertionError("the array never finished")
