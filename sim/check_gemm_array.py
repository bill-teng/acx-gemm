"""Check that the ports of an array divide each job and build one C together."""

import json
from pathlib import Path

import cocotb
import cocotb.clock
import torch
from check_gemm import execute, reset, shapes
from memory import Port


@cocotb.test()
async def ports(d):
    torch.set_num_threads(1)
    await reset(d)
    cocotb.start_soon(
        cocotb.clock.Clock(d.clk, 3332, unit="ps").start(start_high=False)
    )
    if hasattr(d, "mlp_clk"):
        cocotb.start_soon(
            cocotb.clock.Clock(d.mlp_clk, 1666, unit="ps").start(start_high=False)
        )
    shadow = {}
    ports = [Port(d, i, shadow) for i in range(len(d.arvalid))]
    count = len(ports)
    # More rows than ports, fewer rows than ports, then too little work to go around.
    for size in ((2 * count + 1, 3, 65), (1, 2 * count + 1, 65), (1, 1, 33)):
        for decode in (False, True):
            await execute(d, size, decode, True, ports=ports)
    await execute(d, (3, 32, 65), False, True, jobs=3, ports=ports)
    # Only port 0 has work here, so the others finish without an error.
    for fault in ("read", "write"):
        await execute(d, (1, 1, 32), True, True, fault, ports=ports)
    await execute(d, (1, 1, 32), True, True, "descriptor", ports=ports)
    # Each port has its own memory bank. No shared-NoC timing is assumed.
    records = []
    for decode in (False, True):
        size = shapes(1 if decode else 4)["linear.state_read"]
        for stalls in (False, True):
            result = await execute(d, size, decode, stalls, ports=ports)
            records.append(dict(ports=count, **result))
    Path("ports.json").write_text(json.dumps(records, indent=2) + "\n")
