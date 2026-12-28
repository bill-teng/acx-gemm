"""Run the cocotb tests against simulations that CMake already built.

Each target has a manifest in build/sim/<name>.json. Nothing here compiles HDL.
"""

import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from cocotb_tools.runner import get_runner

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LANE_STAGES = "4"
DEFAULT_NUM_TC = "32"


def run(build: Path, name: str, plusargs: Sequence[str] = ()) -> None:
    path = build / "sim" / f"{name}.json"
    assert path.is_file(), f"Missing {path}; run cmake --build first"
    target = json.loads(path.read_text())
    results = Path(target["results"])
    results.unlink(missing_ok=True)
    # Verilator calls every trace dump.vcd, so name each one after its simulation.
    trace = ["--trace-file", f"{name}.vcd"] if target["sim"] == "verilator" else []
    get_runner(target["sim"]).test(
        test_module=target["module"],
        hdl_toplevel=target["top"],
        hdl_toplevel_lang="verilog",
        build_dir=target["build_dir"],
        test_dir=target["rtl_dir"],
        test_args=trace,
        plusargs=plusargs,
        waves=target["waves"],
        results_xml=str(results),
        # The simulator embeds its own Python, which needs the import path.
        extra_env={
            "PYTHONPATH": os.pathsep.join(
                [str(build / "host"), str(ROOT / "sim"), str(ROOT), *sys.path]
            )
        },
    )


def cycle_limits(build: Path) -> list[str]:
    """Turn on the cycle limits, which were measured with the default lane depth."""
    stages = (build / "clocked" / "lane.stages").read_text().strip()
    return ["+cycle_limits"] if stages == DEFAULT_LANE_STAGES else []


def test_smoke(build):
    run(build, "smoke")


def test_lane(build):
    run(build, "lane")


def test_gemm(build, operator):
    run(build, "gemm", plusargs=operator)


def test_gemm_array(build):
    run(build, "gemm_array", plusargs=cycle_limits(build))


def test_clocked(build, operator):
    run(build, "clocked", plusargs=[*operator, *cycle_limits(build)])


def test_tc(build):
    num_tc = (build / "num_tc.txt").read_text().strip()
    limits = cycle_limits(build) if num_tc == DEFAULT_NUM_TC else []
    run(build, f"tc{num_tc}", plusargs=[f"+num_tc={num_tc}", *limits])


def test_vendor(build, operator):
    if not (build / "sim" / "vendor.json").is_file():
        pytest.skip("vendor lane not configured")
    run(build, "vendor", plusargs=operator)
