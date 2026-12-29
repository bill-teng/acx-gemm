"""Simulated AXI4 memory. One clock step samples both sides before rising."""

from cocotb.triggers import FallingEdge, Timer

AXI_SIZE = 5
BEAT_BYTES = 1 << AXI_SIZE
BURST_BOUNDARY = 4096
DESCRIPTOR_BYTES = 64
QUEUE = 64
OPERANDS = 4064
STALL_PROBABILITY = 0.35


async def tick(d):
    if isinstance(d, Port):
        await FallingEdge(d.dut.clk)
        await Timer(100, unit="ps")
        return
    if hasattr(d, "mlp_clk"):
        # Dual-clock 2:1 ratio: clk at 300 MHz (3332 ps), mlp_clk at 600 MHz (1666 ps).
        d.clk.value = 1
        d.mlp_clk.value = 1
        await Timer(833, unit="ps")
        d.mlp_clk.value = 0
        await Timer(833, unit="ps")
        d.clk.value = 0
        d.mlp_clk.value = 1
        await Timer(833, unit="ps")
        d.mlp_clk.value = 0
        await Timer(833, unit="ps")
        return
    d.clk.value = 1
    await Timer(1, unit="ns")
    d.clk.value = 0
    await Timer(1, unit="ns")


class Port:
    """Slice one engine out of the packed multi-master interface."""

    def __init__(self, dut, index, shadow):
        self.dut = dut
        self.index = index
        self.shadow = shadow

    def __getattr__(self, name):
        signal = getattr(self.dut, name)
        width = len(signal) // len(self.dut.arvalid)
        shift = self.index * width
        mask = (1 << width) - 1
        shadow = self.shadow

        class Slice:
            @property
            def value(self):
                return (int(signal.value) >> shift) & mask

            @value.setter
            def value(self, x):
                shadow[name] = (shadow.get(name, 0) & ~(mask << shift)) | (
                    int(x) << shift
                )
                signal.value = shadow[name]

        pin = Slice()
        setattr(self, name, pin)
        return pin


class Memory:
    """The queue and the operands of a run, and the first `rows` x `cols` values of C.

    C starts at `end`, behind the operands. Its rows are `n` values apart. With `sample`,
    the run ends once these values are written, because the rest has no memory.
    A fault fails the "fetch" of a descriptor, a data "read" or a "write", or means that
    the queue holds a bad "descriptor".
    """

    def __init__(self, rows, cols, n, fault, sample):
        self.rows, self.cols, self.n = rows, cols, n
        self.fault, self.sample = fault, sample
        self.end = OPERANDS
        self.regions = []
        self.c = bytearray(3 * rows * cols)
        self.written = bytearray(3 * rows * cols)

    def add(self, data, vectors, total):
        """Store the first vectors of an operand, leave room for all, and return its address."""
        address = self.end
        self.regions.append((address, data))
        self.end += len(data) // vectors * total
        return address

    def add_queue(self, queue):
        assert QUEUE + len(queue) <= OPERANDS
        self.regions.append((QUEUE, queue))

    def read(self, address):
        """Return the data and the response of one beat."""
        data = next(
            buf[address - lo : address - lo + BEAT_BYTES]
            for lo, buf in self.regions
            if lo <= address < lo + len(buf)
        )
        assert len(data) == BEAT_BYTES
        source = "fetch" if address < OPERANDS else "read"
        return int.from_bytes(data, "little"), 2 if self.fault == source else 0

    def write(self, address, data, strobe):
        """Store the enabled bytes of one beat. Each byte of C is written once."""
        for off, byte in enumerate(data.to_bytes(BEAT_BYTES, "little")):
            if strobe >> off & 1:
                row, byte_index = divmod(address + off - self.end, 3 * self.n)
                assert 0 <= row < self.rows and byte_index < 3 * self.cols
                index = row * self.cols * 3 + byte_index
                assert not self.written[index]
                self.c[index] = byte
                self.written[index] = 1

    def words(self):
        """Return C, which must be complete."""
        assert all(self.written)
        return [
            int.from_bytes(self.c[i : i + 3], "little")
            for i in range(0, len(self.c), 3)
        ]


def check_held(v, held):
    """A request that was not accepted must stay on the bus unchanged."""
    for ch, fields in (
        ("ar", ("araddr", "arlen")),
        ("aw", ("awaddr",)),
        ("w", ("wdata", "wstrb")),
    ):
        if ch in held:
            assert v(ch + "valid") and held[ch] == tuple(map(v, fields))
        if v(ch + "valid") and not v(ch + "ready"):
            held[ch] = tuple(map(v, fields))
        else:
            held.pop(ch, None)


def read_burst(v, end):
    """Check a read request, and return the address of each of its beats."""
    addr, count = v("araddr"), v("arlen") + 1
    assert v("arsize") == AXI_SIZE and v("arburst") == 1
    assert (
        addr % BEAT_BYTES == 0
        and addr % BURST_BOUNDARY + count * BEAT_BYTES <= BURST_BOUNDARY
        and addr + count * BEAT_BYTES <= end
    )
    return list(range(addr, addr + count * BEAT_BYTES, BEAT_BYTES))


def write_address(v):
    """Check a write request, and return its address."""
    address = v("awaddr")
    assert (
        address % BEAT_BYTES == 0
        and v("awsize") == AXI_SIZE
        and v("awlen") == 0
        and v("awburst") == 1
    )
    return address


async def serve(d, port, memory, rng, timeout):
    """Answer one port until the array `d` is done, or until a sample is complete.

    With `rng`, the bus stalls at random. Returns the cycles, and the bytes read and written.
    """
    reads = []
    aw = wd = None
    response = sending = False
    rd_bytes = wr_bytes = 0
    held = {}

    def allow():
        return rng is None or rng.random() > STALL_PROBABILITY

    def v(name):
        return int(getattr(port, name).value)

    for cycle in range(timeout):
        port.arready.value = not reads and allow()
        port.awready.value = aw is None and allow()
        port.wready.value = wd is None and allow()
        sending = sending or (bool(reads) and allow())
        port.rvalid.value = sending
        port.rlast.value = len(reads) == 1
        if sending:
            port.rdata.value, port.rresp.value = memory.read(reads[0])
        port.bvalid.value = response
        port.bresp.value = 2 if memory.fault == "write" else 0
        await Timer(100, unit="ps")

        if d.done.value:
            assert bool(d.error.value) == bool(memory.fault)
            assert not reads and not response and aw is None and wd is None
            await tick(port)
            return cycle + 1, rd_bytes, wr_bytes
        check_held(v, held)
        if v("arvalid") and v("arready"):
            reads = read_burst(v, memory.end)
        if sending and v("rready"):
            reads.pop(0)
            sending = False
            rd_bytes += BEAT_BYTES
        if v("awvalid") and v("awready"):
            aw = write_address(v)
        if v("wvalid") and v("wready"):
            assert v("wlast")
            wd = v("wdata"), v("wstrb")
        sampled = False
        if response and v("bready"):
            sampled = memory.sample and all(memory.written)
            response = False
        if aw is not None and wd is not None and allow():
            memory.write(aw, *wd)
            wr_bytes += BEAT_BYTES
            response = True
            aw = wd = None
        await tick(port)
        if sampled:
            d.rst.value = 1
            await tick(port)
            d.rst.value = 0
            return cycle + 1, rd_bytes, wr_bytes
    raise AssertionError(f"timeout after {timeout} cycles")
