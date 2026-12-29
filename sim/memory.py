"""Simulated AXI4 memory. One clock step samples both sides before rising."""

from collections import defaultdict, deque

import torch
from cocotb.triggers import FallingEdge, Timer

from reference import fp24_to_float, quantize

AXI_SIZE = 5
BEAT_BYTES = 1 << AXI_SIZE
BURST_BOUNDARY = 4096
DESCRIPTOR_BYTES = 64
QUEUE = 64
OPERANDS = 4064
STALL_PROBABILITY = 0.35
# Formats of C
FP24, MXINT8 = 0, 1


def c_image(words, m, n, output):
    """Return the bytes of C from c_base, and a 1 for each byte that must be written.

    `words` are the FP24 values of an M x N C, and `output` is the format of the job. MXINT8
    lays out C as A is laid out, with K = N. The padding of a row's last block is written,
    and the bytes behind its scales are not.
    """
    if output == FP24:
        data = b"".join(word.to_bytes(3, "little") for word in words)
        return data, bytes([1]) * len(data)
    values = torch.tensor(words, dtype=torch.int32).reshape(m, n)
    elements, scales = quantize(fp24_to_float(values))
    blocks = scales.size(-1)
    pad = -blocks % 32
    data = elements.numpy().tobytes()
    data_scales = torch.nn.functional.pad(scales, (0, pad)).numpy().tobytes()
    mask = bytes([1]) * len(data) + (bytes([1]) * blocks + bytes(pad)) * m
    return data + data_scales, mask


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
    """The queue and the operands of a run, and what the array writes behind them.

    The C of every job starts at `end` or later. `rows` lines of `width` bytes are kept there,
    `stride` bytes apart. With `sample`, the run ends once all of them are written, because
    the rest of C has no memory. A fault fails the "fetch" of a descriptor, a data "read" or a
    "write", or means that the queue holds a bad "descriptor" or an invalid "output".
    """

    def __init__(self, rows, width, stride, fault, sample):
        self.rows, self.width, self.stride = rows, width, stride
        self.fault, self.sample = fault, sample
        self.end = OPERANDS
        self.regions = []
        self.c = bytearray(rows * width)
        self.written = bytearray(rows * width)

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
        source = "fetch" if address < OPERANDS else "read"
        response = 2 if self.fault == source else 0
        for lo, buf in self.regions:
            if lo <= address < lo + len(buf):
                beat = buf[address - lo : address - lo + BEAT_BYTES]
                return int.from_bytes(beat, "little"), response
        assert self.sample, f"read outside of the operands at {address:#x}"
        return 0, response

    def check_tag(self, tag, address):
        """The low bits of the ID of a read name its operand: a, b, sa or sb."""
        starts = [start for start, _ in self.regions if start >= OPERANDS]
        kind = tag & 3
        assert starts[kind] <= address < [*starts[1:], self.end][kind]

    def write(self, address, data, strobe):
        """Store the enabled bytes of one beat. Each byte of C is written once."""
        for off, byte in enumerate(data.to_bytes(BEAT_BYTES, "little")):
            if strobe >> off & 1:
                row, column = divmod(address + off - self.end, self.stride)
                assert 0 <= row < self.rows and column < self.width, (
                    f"write outside of C at {address + off:#x}"
                )
                index = row * self.width + column
                assert not self.written[index], f"byte {index} of C is written twice"
                self.c[index] = byte
                self.written[index] = 1

    def check_c(self, image, mask):
        """C must hold the bytes of `image` where `mask` is set, and nothing elsewhere."""
        wrong = [
            i for i, (got, due) in enumerate(zip(self.written, mask)) if got != due
        ]
        assert not wrong, (
            f"{len(wrong)} bytes of C are missing or unexpected, from {wrong[:4]}"
        )
        wrong = [
            (i, hex(got), hex(want))
            for i, (got, want, due) in enumerate(zip(self.c, image, mask, strict=True))
            if due and got != want
        ]
        assert not wrong, f"{len(wrong)} bytes of C differ: {wrong[:4]}"


def check_held(v, held):
    """A request that was not accepted must stay on the bus unchanged."""
    for ch, fields in (
        ("ar", ("araddr", "arlen", "arid")),
        ("aw", ("awaddr",)),
        ("w", ("wdata", "wstrb")),
    ):
        if ch in held:
            assert v(ch + "valid") and held[ch] == tuple(map(v, fields))
        if v(ch + "valid") and not v(ch + "ready"):
            held[ch] = tuple(map(v, fields))
        else:
            held.pop(ch, None)


def read_burst(v, memory):
    """Check a read request, and return the address of each of its beats."""
    addr, count = v("araddr"), v("arlen") + 1
    assert v("arsize") == AXI_SIZE and v("arburst") == 1
    assert (
        addr % BEAT_BYTES == 0
        and addr % BURST_BOUNDARY + count * BEAT_BYTES <= BURST_BOUNDARY
        and addr + count * BEAT_BYTES <= memory.end
    )
    if addr >= OPERANDS:
        memory.check_tag(v("arid"), addr)
    return range(addr, addr + count * BEAT_BYTES, BEAT_BYTES)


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


async def serve(d, port, memory, rng, timeout, latency):
    """Answer one port until the array `d` is done, or until a sample is complete.

    With `rng`, the bus stalls at random. Returns the cycles, and the bytes read and written.
    """
    # Reads with the same ID finish in order. With stalls, the IDs overtake each other.
    reads = defaultdict(deque)
    aws, wds, responses = deque(), deque(), deque()
    sending = None
    rd_bytes = wr_bytes = 0
    held = {}

    def allow():
        return rng is None or rng.random() > STALL_PROBABILITY

    def v(name):
        return int(getattr(port, name).value)

    for cycle in range(timeout):
        port.arready.value = allow()
        port.awready.value = allow()
        port.wready.value = allow()
        if sending is None:
            due = [i for i, beats in reads.items() if beats and beats[0][0] <= cycle]
            if due and allow():
                sending = (
                    rng.choice(due) if rng else min(due, key=lambda i: reads[i][0])
                )
        port.rvalid.value = sending is not None
        if sending is not None:
            _, addr, last = reads[sending][0]
            port.rid.value = sending
            port.rlast.value = last
            port.rdata.value, port.rresp.value = memory.read(addr)
        responding = bool(responses) and responses[0] <= cycle
        port.bvalid.value = responding
        port.bresp.value = 2 if memory.fault == "write" else 0
        await Timer(100, unit="ps")

        if d.done.value:
            assert bool(d.error.value) == bool(memory.fault)
            assert not any((*reads.values(), aws, wds, responses))
            await tick(port)
            return cycle + 1, rd_bytes, wr_bytes
        check_held(v, held)
        if v("arvalid") and v("arready"):
            beats = read_burst(v, memory)
            reads[v("arid")].extend(
                (cycle + latency, addr, addr == beats[-1]) for addr in beats
            )
        if sending is not None and v("rready"):
            reads[sending].popleft()
            sending = None
            rd_bytes += BEAT_BYTES
        if responding and v("bready"):
            responses.popleft()
        if v("awvalid") and v("awready"):
            aws.append(write_address(v))
        if v("wvalid") and v("wready"):
            assert v("wlast")
            wds.append((v("wdata"), v("wstrb")))
        if aws and wds and allow():
            memory.write(aws.popleft(), *wds.popleft())
            wr_bytes += BEAT_BYTES
            responses.append(cycle + latency)
        await tick(port)
        if memory.sample and all(memory.written):
            d.rst.value = 1
            await tick(port)
            d.rst.value = 0
            return cycle + 1, rd_bytes, wr_bytes
    raise AssertionError(f"timeout after {timeout} cycles")
