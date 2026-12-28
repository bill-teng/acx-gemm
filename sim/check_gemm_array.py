"""Run several AXI masters at once, then check how the port count scales."""

import acx
import cocotb
import cocotb.clock
import cocotb.triggers
from check_gemm import QUEUE, Port, check_cycles, execute, reset, shapes

# Cycles without stalls until the slowest port finishes, by decode mode and port count.
CYCLE_LIMITS = {
    (False, 1): 15808,
    (False, 2): 7972,
    (False, 4): 4372,
    (True, 1): 3862,
    (True, 2): 1934,
    (True, 4): 970,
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
    """Run one (size, decode, parts) request per port, each from its own queue address.

    Return the slowest port's cycles.
    """
    jobs = [
        cocotb.start_soon(
            execute(
                Port(d, i, shadow),
                size,
                decode,
                stalls,
                seed=seed + i,
                parts=parts,
                queue_base=QUEUE * (1 + i),
            )
        )
        for i, (size, decode, parts) in enumerate(requests)
    ]
    await cocotb.triggers.Combine(*jobs)
    return max(job.result()["cycles"] for job in jobs)


@cocotb.test()
async def independent_ports(d):
    """Ports run different queues and modes, then swap modes without a reset."""
    await start(d)
    shadow = {}
    for swap in (False, True):
        requests = [
            ((1 + i, 32, 65), bool(i % 2) != swap, 1 + i) for i in range(len(d.start))
        ]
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
    parts = acx.gemm_descriptor(*size, decode).split(ports)
    requests = [((part.m, part.n, part.k), decode, 1) for part in parts]
    assert len(requests) == ports
    cycles = await run_ports(d, {}, requests, stalls)
    check_cycles(cycles, CYCLE_LIMITS[decode, ports], stalls)
