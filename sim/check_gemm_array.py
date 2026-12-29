"""Check that the ports of an array divide each job and build one C together."""

import cocotb
import cocotb.clock
from c_layout import MXINT8
from check_gemm import check_cycles, execute, reset, shapes
from memory import Port

# Cycles without stalls until the slowest of four ports finishes, by decode mode.
PORTS = 4
CYCLE_LIMITS = {False: 835, True: 344}


async def start(d) -> list[Port]:
    await reset(d)
    cocotb.start_soon(
        cocotb.clock.Clock(d.clk, 3332, unit="ps").start(start_high=False)
    )
    if hasattr(d, "mlp_clk"):
        cocotb.start_soon(
            cocotb.clock.Clock(d.mlp_clk, 1666, unit="ps").start(start_high=False)
        )
    shadow = {}
    return [Port(d, i, shadow) for i in range(len(d.arvalid))]


@cocotb.test()
@cocotb.parametrize(decode=[False, True])
async def shared_job(d, decode):
    """More rows than ports, fewer rows than ports, then too little work to go around."""
    ports = await start(d)
    count = len(ports)
    for size in ((2 * count + 1, 3, 65), (1, 2 * count + 1, 65), (1, 1, 33)):
        await execute(d, size, decode, True, ports=ports)
    await execute(d, (3, 32, 65), decode, True, jobs=3, ports=ports)


@cocotb.test()
async def mxint8_job(d):
    """Fewer blocks of 32 columns than ports, and then more."""
    ports = await start(d)
    count = len(ports)
    for size in ((3, 33, 65), (3, 2 * 32 * count + 1, 65)):
        await execute(d, size, False, True, ports=ports, outputs=(MXINT8,))


@cocotb.test()
@cocotb.parametrize(fault=["read", "write", "descriptor"])
async def one_port_fails(d, fault):
    """Only port 0 has work, so a bus fault there must still fail the whole array."""
    ports = await start(d)
    await execute(d, (1, 1, 32), True, True, fault, ports=ports)
    await execute(d, (5, 3, 65), False, True, ports=ports)


@cocotb.test()
@cocotb.parametrize(decode=[False, True], stalls=[False, True])
async def port_scaling(d, decode, stalls):
    """Time one job across every port. Each port has its own memory bank.

    No shared-NoC timing is assumed.
    """
    ports = await start(d)
    size = shapes(1 if decode else 4)["linear.state_read"]
    result = await execute(d, size, decode, stalls, ports=ports)
    limit = CYCLE_LIMITS[decode] if len(ports) == PORTS else None
    check_cycles(result["cycles"], limit, stalls)
