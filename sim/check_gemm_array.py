"""Run several AXI masters at once, then sweep how the port count scales."""

import json
from pathlib import Path

import acx
import cocotb
import cocotb.clock
import cocotb.triggers
import torch
from check_gemm import QUEUE, Port, execute, reset, shapes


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
    jobs = [
        cocotb.start_soon(
            execute(
                Port(d, i, shadow),
                (1 + i, 32, 65),
                bool(i % 2),
                True,
                seed=815 + i,
                parts=1 + i,
                queue_base=QUEUE * (1 + i),
            )
        )
        for i in range(len(d.start))
    ]
    await cocotb.triggers.Combine(*jobs)
    # Equal work per run with independent memory banks. A batch of descriptors
    # completes when the last port returns. No shared-NoC timing is assumed.
    records = []
    for decode in (False, True):
        size = shapes(1 if decode else 4)["linear.state_read"]
        for count in (1, 2, 4, 8, 16):
            if count > len(d.start):
                break
            parts = acx.gemm_descriptor(*size, decode).split(count)
            if len(parts) != count:
                continue
            for stalls in (False, True):
                jobs = [
                    cocotb.start_soon(
                        execute(
                            Port(d, i, shadow),
                            (part.m, part.n, part.k),
                            decode,
                            stalls,
                            seed=815 + i,
                        )
                    )
                    for i, part in enumerate(parts)
                ]
                await cocotb.triggers.Combine(*jobs)
                samples = [job.result() for job in jobs]
                records.append(
                    {
                        "shape": size,
                        "ports": count,
                        "stalls": stalls,
                        "decode": decode,
                        "cycles": max(x["cycles"] for x in samples),
                        "per_port": samples,
                    }
                )
    Path("ports.json").write_text(json.dumps(records, indent=2) + "\n")
