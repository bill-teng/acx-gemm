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
    results = Path(target["results"])
    results.unlink(missing_ok=True)
    # Verilator calls every trace dump.vcd, so name each one after its simulation.
    trace = ["--trace-file", f"{name}.vcd"] if target["sim"] == "verilator" else []
    # cocotb gives the simulator's own Python this path, whatever PYTHONPATH says.
    sys.path.insert(0, str(BUILD / "host"))
    get_runner(target["sim"]).test(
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
            "REPORT": str(Path(target["rtl_dir"]) / "performance.json"),
            **extra_env,
        },
    )


def test_smoke():
    run("smoke")


def test_mac():
    run("mac", testcase="compare")


def test_mac_clocked():
    run("mac_clocked", testcase="compare_clocked")


def test_primitives():
    """The clocked MAC instantiates the MLP72 macros and multiplies nowhere else."""

    def nodes(node):
        yield node
        for children in node.values():
            if isinstance(children, list):
                for child in children:
                    yield from nodes(child)

    netlist = json.loads((BUILD / "clocked" / "mac.json").read_text())
    modules = {module["addr"]: module for module in netlist["modulesp"]}
    top = next(m for m in modules.values() if m["origName"] == "mac")
    macros = []
    for cell in nodes(top):
        if cell["type"] == "CELL":
            module = modules[cell["modp"]]
            params = {
                n["name"]: n["valuep"][0]["name"]
                for n in nodes(module)
                if n.get("isGParam")
            }
            if module["origName"].startswith("ACX_"):
                macros.append((module["origName"], params.get("num_mult")))
    assert sorted(macros, key=str) == [
        ("ACX_FP_ADD", None),
        *[("ACX_INT_MULT_ADD", "32'sh8")] * 4,
    ]
    for module in modules.values():
        if not module["origName"].startswith("ACX_"):
            assert not {n["type"] for n in nodes(module)} & {"MUL", "MULS"}, module[
                "origName"
            ]


def test_gemm(operator):
    run("gemm", plusargs=operator)


def test_clocked(operator):
    run("clocked", plusargs=operator)


def test_vendor(operator):
    if not (BUILD / "sim" / "vendor.json").is_file():
        pytest.skip("vendor MAC not configured")
    run("vendor", plusargs=operator)
