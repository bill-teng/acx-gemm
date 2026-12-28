import cocotb
from cocotb.triggers import Timer


async def compare(dut, flip: int = 0) -> None:
    for i in range(256):
        dut.x.value = i
        await Timer(1, unit="ns")
        assert int(dut.out.value) == ((i + 1) & 255) ^ flip


@cocotb.test()
async def smoke(dut):
    await compare(dut)


@cocotb.test(expect_fail=True)
async def detects_mismatch(dut):
    await compare(dut, flip=1)
