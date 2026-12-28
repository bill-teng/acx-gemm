import random

import cocotb
from cocotb.triggers import Timer
from contract import lane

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
]


@cocotb.test()
async def compare(dut):
    rng = random.Random(815)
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
        dut.a.value = int.from_bytes(a, "little")
        dut.b.value = int.from_bytes(b, "little")
        dut.sa.value, dut.sb.value, dut.acc.value = sa, sb, acc
        await Timer(1, unit="ns")
        got, want = int(dut.out.value), lane(a, b, sa, sb, acc)
        assert got == want, (i, hex(acc), hex(got), hex(want))
        acc = got
