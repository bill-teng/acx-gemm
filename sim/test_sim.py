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
BUILD = Path(os.environ.get("BUILD_DIR", ROOT / "build")).resolve()
SIM = os.environ.get("SIM") or (BUILD / "sim.txt").read_text().strip()


def manifest(name: str) -> dict:
    path = BUILD / "sim" / f"{name}.json"
    assert path.is_file(), f"Missing {path}; run cmake --build first"
    return json.loads(path.read_text())


def run(
    name: str,
    testcase: str | None = None,
    plusargs: Sequence[str] = (),
    **extra_env: str,
) -> None:
    target = manifest(name)
    assert target["sim"] == SIM, f"{name} was built for {target['sim']}, not {SIM}"
    results = Path(target["results"])
    results.unlink(missing_ok=True)
    # Verilator calls every trace dump.vcd, so name each one after its simulation.
    trace = ["--trace-file", f"{name}.vcd"] if SIM == "verilator" else []
    get_runner(SIM).test(
        test_module=target["module"],
        hdl_toplevel=target["top"],
        hdl_toplevel_lang="verilog",
        build_dir=target["build_dir"],
        test_dir=target["rtl_dir"],
        testcase=testcase,
        test_args=trace,
        plusargs=plusargs,
        waves=target["waves"],
        results_xml=str(results),
        extra_env={
            **target["env"],
            "SIM_TOP": target["top"],
            "PYTHONPATH": os.pathsep.join(
                [str(BUILD / "host"), str(ROOT / "sim"), str(ROOT), *sys.path]
            ),
            "REPORT": str(Path(target["rtl_dir"]) / "performance.json"),
            **extra_env,
        },
    )


def test_smoke():
    run("smoke")


def test_lane():
    run("lane")


def test_gemm(operator):
    run("gemm", plusargs=operator)


def test_gemm_array():
    run("gemm_array")


def test_clocked(operator):
    run("clocked", plusargs=operator)


def test_tc():
    num_tc = BUILD.joinpath("num_tc.txt").read_text().strip()
    run(f"tc{num_tc}", NUM_TC=num_tc)


def test_vendor(operator):
    if not (BUILD / "sim" / "vendor.json").is_file():
        pytest.skip("vendor lane not configured")
    run("vendor", plusargs=operator)
