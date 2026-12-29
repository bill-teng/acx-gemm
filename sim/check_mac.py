import random
from collections import deque

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer
from contract import mac

ZEROS = bytes(32)
ONE = bytes([64] + [0] * 31)  # Dot product 4096 with itself
FIVE = bytes([128, 128, 128, 128, 1] + [0] * 27)  # Dot product 65537 with itself

BACK_TO_BACK = 256  # Inputs sent without gaps, DIRECTED included
GAP_CHANCE = 0.25
RESET_AT = 4096

# Raw A and B bytes, scales, and accumulator
DIRECTED = [
    (bytes([128] * 32), bytes([128] * 32), 127, 127, 0),
    (bytes([64] * 32), bytes([64] * 32), 127, 127, 0),
    (bytes([64] * 32), bytes([64] * 32), 127, 127, 0xC20000),
    # Largest finite accumulator, and a block that rounds up to 2^-126
    (bytes(32), bytes(32), 0, 0, 0x7F7FFF),
    (
        bytes([128] * 16 + [1] + [0] * 15),
        bytes([128] * 16 + [255] + [0] * 15),
        61,
        61,
        0,
    ),
    # 1 + 2^-16 and (1 + 2^-15) + 2^-16 are ties that go in opposite directions
    (ONE, ONE, 111, 127, 0x3F8000),
    (ONE, ONE, 111, 127, 0x3F8001),
    # The block 65537 rounds to 65536, then adding 1 ties again. A fused add gives 65538.
    (FIVE, FIVE, 133, 133, 0x3F8000),
    # Cancellation to zero, and to one unit in the lowest place
    (bytes([128] * 32), bytes([64] * 32), 127, 127, 0x428000),
    (ONE, ONE, 127, 127, 0xBF8001),
    # Results below 2^-126, and a negative zero accumulator
    (ONE, bytes([192] + [0] * 31), 64, 64, 0x008001),
    (ZEROS, ZEROS, 127, 127, 0x800000),
    # A tie above the largest finite number overflows, with both signs
    (ONE, ONE, 254, 111, 0x7F7FFF),
    (ONE, bytes([192] + [0] * 31), 254, 111, 0xFF7FFF),
    # Infinities and NaN from the block or the accumulator
    (ONE, ONE, 0, 127, 0),
    (ONE, ONE, 254, 128, 0),
    (ONE, ONE, 254, 128, 0x7F8000),
    (ONE, ONE, 254, 128, 0xFF8000),
    (ONE, ONE, 255, 127, 0),
    (ONE, ONE, 127, 127, 0xFF8000),
    (ONE, ONE, 127, 127, 0x7FC000),
]


def stimuli(rng: random.Random):
    """Yield inputs, DIRECTED first, each with the FP24 word that they must give."""
    acc = 0
    for i in range(8192):
        a, b = rng.randbytes(32), rng.randbytes(32)
        sa, sb = (rng.randrange(256) for _ in range(2))
        if i % 3:
            sa, sb = rng.randrange(112, 144), rng.randrange(112, 144)
        if i % 7 == 0:
            acc = rng.randrange(1 << 24)
        if i < len(DIRECTED):
            a, b, sa, sb, acc = DIRECTED[i]
        inputs = (a, b, sa, sb, acc)
        acc = mac(*inputs)
        yield inputs, acc


def drive(dut, inputs) -> None:
    a, b, sa, sb, acc = inputs
    dut.a.value = int.from_bytes(a, "little")
    dut.b.value = int.from_bytes(b, "little")
    dut.sa.value, dut.sb.value, dut.acc.value = sa, sb, acc


@cocotb.test()
async def compare(dut):
    for i, (inputs, want) in enumerate(stimuli(random.Random(815))):
        drive(dut, inputs)
        await Timer(1, unit="ns")
        got = int(dut.out.value)
        assert got == want, (i, hex(inputs[4]), hex(got), hex(want))


@cocotb.test()
async def compare_clocked(dut):
    """One input every cycle or with gaps, and one reset while results are pending."""
    rng = random.Random(816)
    pending = deque()  # (cycle of the input, expected result)
    latencies = set()
    cycle = 0

    async def step(inputs, valid, rst=False):
        """Clock one cycle, then check the output."""
        nonlocal cycle
        drive(dut, inputs)
        dut.in_valid.value, dut.rst.value = valid, rst
        await FallingEdge(dut.clk)
        cycle += 1
        if rst:
            pending.clear()
        if int(dut.out_valid.value):
            assert pending, f"unexpected result in cycle {cycle}"
            sent, want = pending.popleft()
            got = int(dut.out.value)
            assert got == want, (cycle, hex(got), hex(want))
            latencies.add(cycle - sent)

    def noise():
        return rng.randbytes(32), rng.randbytes(32), *rng.randbytes(2), 0

    cocotb.start_soon(Clock(dut.clk, 2, unit="ns").start())
    await FallingEdge(dut.clk)
    await step(noise(), valid=False, rst=True)
    for i, (inputs, want) in enumerate(stimuli(rng)):
        while i > BACK_TO_BACK and rng.random() < GAP_CHANCE:
            await step(noise(), valid=False)
        if i == RESET_AT:
            assert pending, "the reset must drop results"
            await step(noise(), valid=True, rst=True)
        pending.append((cycle, want))
        await step(inputs, valid=True)
    for _ in range(100):
        await step(noise(), valid=False)
    assert not pending, f"{len(pending)} results never arrived"
    assert len(latencies) == 1, latencies
    dut._log.info("latency: %d cycles", latencies.pop())
