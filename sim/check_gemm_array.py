"""Run several AXI masters at once, then check how the port count scales."""

import cocotb
import cocotb.clock
import cocotb.triggers
from check_gemm import Port, check_cycles, execute, reset, shapes

from model.dispatch import Command

# Cycles without stalls until the slowest port finishes, by decode mode and port count.
CYCLE_LIMITS = {
    (False, 1): 15805,
    (False, 2): 7969,
    (False, 4): 4369,
    (True, 1): 3859,
    (True, 2): 1931,
    (True, 4): 967,
}


async def start(d) -> None:
    await reset(d)
    cocotb.start_soon(
        cocotb.clock.Clock(d.clk, 3332, unit="ps").start(start_high=False)
    )
    if hasattr(d, "mlp_clk"):
        cocotb.start_soon(
            cocotb.clock.Clock(d.mlp_clk, 1666, unit="ps").start(start_high=False)
        )


async def run_ports(d, shadow, requests, stalls, seed=815) -> int:
    """Run one (size, decode) request per port and return the slowest port's cycles."""
    jobs = [
        cocotb.start_soon(
            execute(Port(d, i, shadow), size, decode, stalls, seed=seed + i)
        )
        for i, (size, decode) in enumerate(requests)
    ]
    await cocotb.triggers.Combine(*jobs)
    return max(job.result()["cycles"] for job in jobs)


@cocotb.test()
async def independent_ports(d):
    """Ports run different shapes and modes, then swap modes without a reset."""
    await start(d)
    shadow = {}
    for swap in (False, True):
        requests = [((2, 3 + i, 65), bool(i % 2) != swap) for i in range(len(d.start))]
        await run_ports(d, shadow, requests, True, seed=815 + swap)


@cocotb.test()
@cocotb.parametrize(decode=[False, True], ports=[1, 2, 4], stalls=[False, True])
async def port_scaling(d, decode, ports, stalls):
    """Split equal work across ports with independent memory banks.

    No shared-NoC timing is assumed.
    """
    if ports > len(d.start):
        cocotb.pass_test(f"built with {len(d.start)} ports")
    await start(d)
    size = shapes(1 if decode else 4)["linear.state_read"]
    command = Command(*size, decode, 0, 2**32, 2**40, 2**44, 2**48)
    requests = [((part.m, part.n, part.k), decode) for part in command.split(ports)]
    assert len(requests) == ports
    cycles = await run_ports(d, {}, requests, stalls)
    check_cycles(cycles, CYCLE_LIMITS[decode, ports], stalls)
