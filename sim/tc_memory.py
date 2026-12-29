"""Simulated memories of the tensor cores: GDDR6 behind the NAPs, and DDR4."""

from collections import deque

import cocotb
from cocotb.triggers import Timer
from memory import BURST_BOUNDARY, tick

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
NAP_READS = 16  # In flight with one ID (UG089 v1.3, p. 43)
BURST_BEATS = 16
# A channel moves 32 GB/s to its four NAPs, or 10 beats in 3 cycles of 300 MHz (UG091 v3.2, p. 6).
CHANNEL_NAPS = 4
CHANNEL_RATE = 10
BEAT_COST = 3
# Address bits 36 to 33 of each GDDR6 channel, from GDDR6_0 to GDDR6_7 (UG091 v3.2, p. 28)
CHANNELS = (12, 13, 4, 5, 0, 1, 8, 9, 15, 14, 7, 6, 3, 2, 11, 10)


def field(word, i, width=1):
    return (word >> (i * width)) & ((1 << width) - 1)


class Written(bytes):
    """A buffer of DDR4 that the array writes, as a 1 for each byte that it must write."""


class Memories:
    """GDDR6 holds B and its scales, and DDR4 holds the queue, A, its scales and C.

    `ddr` lists the name, address and bytes of each buffer in DDR4. `gddr` does so for the
    columns of each core in GDDR6. With `shared_path`, the two readers of a core return their
    beats on one path. `latency` is that of the first and the second reader of a core. Writes
    to DDR4 are answered after `write_latency` cycles, which a test can change.
    """

    def __init__(self, d, rng, ddr, gddr, shared_path, latency):
        self.d, self.rng = d, rng
        self.ddr, self.gddr = ddr, gddr
        self.shared_path, self.latency = shared_path, latency
        self.write_latency = DDR_LATENCY
        # Beats due on every NAP, and then on DDR4. Each finishes in order.
        self.pending = [deque() for _ in range(NAPS + 1)]
        self.sent = set()
        self.reads = [0] * NAPS  # in flight
        self.credit = [0] * len(CHANNELS)  # of each channel, in thirds of a beat
        # Numbers the reads of each core, to tell which of two beats belongs to the older one.
        self.asked = [0] * CORES
        self.aws, self.wds, self.responses = deque(), deque(), deque()
        # Each byte that was written, those whose response was accepted, and the write beats
        self.written, self.readable = {}, {}
        self.beats = 0
        self.touched = [0] * NAPS
        self.counts = dict.fromkeys(("queue", "a", "sa", "sb", "b"), 0)
        # How often a reader is answered before the older read of the other one, and DDR4 has
        # several reads in flight
        self.early = self.overlaps = 0

    def get(self, name):
        return int(getattr(self.d, name).value)

    def drive(self, cycle):
        """Offer the beats that are due. All channels stall at random."""
        d, rng = self.d, self.rng
        full = sum((reads == NAP_READS) << i for i, reads in enumerate(self.reads))
        d.arready.value = rng.getrandbits(NAPS) & ~full
        d.dc_arready.value = rng.random() > READ_STALL
        d.dc_awready.value = rng.random() > WRITE_STALL
        d.dc_wready.value = rng.random() > WRITE_STALL
        d.dc_bvalid.value = bool(self.responses) and self.responses[0][0] <= cycle
        if self.shared_path:
            self.pick_readers(cycle)
        self.credit = [min(c, BEAT_COST) + CHANNEL_RATE for c in self.credit]
        data = valid = last = 0
        # The NAPs of a channel take turns to go first.
        for k in range(NAPS + 1):
            i = k ^ (cycle % CHANNEL_NAPS) if k < NAPS // 4 * 4 else k
            queue, channel = self.pending[i], i // CHANNEL_NAPS
            if not queue:
                continue
            word, due = queue[0][:2]
            if i not in self.sent and (
                (self.shared_path and i < NAPS)
                or cycle < due
                or (i < NAPS and self.credit[channel] < BEAT_COST)
                or rng.random() < RESPONSE_STALL
            ):
                continue
            if i < NAPS and i not in self.sent:
                self.credit[channel] -= BEAT_COST
            self.sent.add(i)
            valid |= 1 << i
            data |= word << (i * 256)
            last |= (i == NAPS or queue[0][3]) << i
        d.rdata.value = data & ((1 << DATA_BITS) - 1)
        d.rvalid.value = valid & ((1 << NAPS) - 1)
        d.rlast.value = last & ((1 << NAPS) - 1)
        d.dc_rdata.value = data >> DATA_BITS
        d.dc_rvalid.value = valid >> NAPS
        d.dc_rlast.value = 1

    def pick_readers(self, cycle):
        """Give the path of each core to one reader. A beat holds it until it is accepted."""
        for core in range(CORES):
            readers = (2 * core, 2 * core + 1)
            due = [
                i for i in readers if self.pending[i] and self.pending[i][0][1] <= cycle
            ]
            if due and not self.sent.intersection(readers):
                self.sent.add(self.rng.choice(due))

    def finish_reads(self):
        """Drop the beats that the array accepts."""
        accepts = self.get("rready") | (self.get("dc_rready") << NAPS)
        for i in list(self.sent):
            if field(accepts, i):
                beat = self.pending[i].popleft()
                self.sent.remove(i)
                if i < NAPS:
                    self.reads[i] -= beat[3]
                    other = self.pending[i ^ 1]
                    self.early += bool(other) and other[0][2] < beat[2]

    def read_gddr(self, cycle):
        """Accept the reads of B and its scales, which must be for the core that asks."""
        # Nothing may be written to GDDR6.
        assert not (self.get("awvalid") | self.get("wvalid"))
        requests = self.get("arvalid") & self.get("arready")
        if not requests:
            return
        assert self.get("arid") == 0
        addresses, lengths = self.get("araddr"), self.get("arlen")
        for i in range(NAPS):
            if not field(requests, i):
                continue
            address = field(addresses, i, 64)
            beats = field(lengths, i, 8) + 1
            size = 32 * beats
            assert address % 32 == 0 and beats <= BURST_BEATS
            assert address % BURST_BOUNDARY + size <= BURST_BOUNDARY
            hits = [
                b for b in self.gddr[i // 2] if 0 <= address - b[1] <= len(b[2]) - size
            ]
            assert len(hits) == 1, f"NAP {i} read {address:#x}"
            ((name, base, buf),) = hits
            offset = address - base
            self.touched[i] += 1
            self.counts[name] += 1
            self.reads[i] += 1
            order = self.asked[i // 2]
            self.asked[i // 2] += 1
            due = cycle + self.latency[i % 2]
            for beat in range(beats):
                word = buf[offset + 32 * beat : offset + 32 * (beat + 1)]
                self.pending[i].append(
                    (
                        int.from_bytes(word, "little"),
                        due + beat,
                        order,
                        beat == beats - 1,
                    )
                )

    def read_ddr(self, cycle):
        """Accept a read of one DDR4 line, which must hold data of exactly one buffer."""
        if not (self.get("dc_arvalid") and self.get("dc_arready")):
            return
        pos = self.get("dc_araddr")
        assert (
            pos % DC_BYTES == 0
            and self.get("dc_arsize") == DC_SIZE
            and self.get("dc_arlen") == 0
        )
        line = bytearray([0xCD]) * DC_BYTES
        hits = 0
        for name, base, buf in self.ddr:
            lo, hi = max(pos, base), min(pos + DC_BYTES, base + len(buf))
            if hi > lo:
                if isinstance(buf, Written):
                    for address in range(lo, hi):
                        if buf[address - base]:
                            assert address in self.readable, (
                                f"{name} at {address:#x} is read before the response "
                                "to its write"
                            )
                            line[address - pos] = self.readable[address]
                else:
                    line[lo - pos : hi - pos] = buf[lo - base : hi - base]
                self.counts[name] += 1
                hits += 1
        assert hits == 1, hex(pos)
        reads = self.pending[NAPS]
        reads.append((int.from_bytes(line, "little"), cycle + DDR_LATENCY))
        self.overlaps += len(reads) > 1

    def write_ddr(self, cycle):
        """Accept writes to DDR4. Each byte is written once."""
        if self.get("dc_bvalid") and self.get("dc_bready"):
            self.readable.update(self.responses.popleft()[1])
        if self.get("dc_awvalid") and self.get("dc_awready"):
            address = self.get("dc_awaddr")
            assert address % DC_BYTES == 0 and self.get("dc_awsize") == DC_SIZE
            self.aws.append(address)
        if self.get("dc_wvalid") and self.get("dc_wready"):
            self.wds.append((self.get("dc_wdata"), self.get("dc_wstrb")))
        if self.aws and self.wds:
            address, (word, enable) = self.aws.popleft(), self.wds.popleft()
            beat = {}
            for off in range(DC_BYTES):
                if field(enable, off):
                    assert address + off not in self.written
                    beat[address + off] = field(word, off, 8)
            self.written.update(beat)
            self.beats += 1
            self.responses.append((cycle + self.write_latency, beat))

    async def serve(self, failed):
        """Answer the array until it is done, and return the cycles.

        Weights reach the `failed` cores as errors.
        """
        self.d.rresp.value = sum(2 << (2 * i) for i in range(NAPS) if i // 2 in failed)
        for cycle in range(50000):
            self.drive(cycle)
            await Timer(1, unit="ns")
            assert self.get("rready") == (1 << NAPS) - 1
            if self.get("done"):
                assert self.get("error") == bool(failed)
                assert not any((*self.pending, self.aws, self.wds, self.responses))
                await tick(self.d)
                return cycle + 1
            self.finish_reads()
            self.read_gddr(cycle)
            self.read_ddr(cycle)
            self.write_ddr(cycle)
            await tick(self.d)
        raise AssertionError("the array never finished")
