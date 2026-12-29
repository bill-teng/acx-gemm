"""Run the cocotb tests against simulations that CMake already built.

Each target has a manifest in build/sim/<name>.json. Nothing here compiles HDL.
"""

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from cocotb_tools.runner import get_runner

# The settings that the cycle limits were measured with
DEFAULTS = {"num_tc": 32, "tile_rows": 64, "buffer_banks": 2, "mac_stages": 2}


def settings(build: Path) -> dict[str, int]:
    return json.loads((build / "settings.json").read_text())


def run(
    build: Path,
    name: str,
    plusargs: Sequence[str] = (),
    test_filter: str | None = None,
) -> None:
    path = build / "sim" / f"{name}.json"
    assert path.is_file(), f"Missing {path}; run cmake --build first"
    target = json.loads(path.read_text())
    results = Path(target["results"])
    results.unlink(missing_ok=True)
    # Verilator calls every trace dump.vcd, so name each one after its simulation.
    trace = ["--trace-file", f"{name}.vcd"] if target["sim"] == "verilator" else []
    # cocotb gives the simulator's own Python this path, whatever PYTHONPATH says.
    sys.path.insert(0, str(build / "host"))
    get_runner(target["sim"]).test(
        test_module=target["module"],
        hdl_toplevel=target["top"],
        hdl_toplevel_lang="verilog",
        build_dir=target["build_dir"],
        test_dir=target["rtl_dir"],
        test_args=trace,
        plusargs=[*(f"+{k}={v}" for k, v in settings(build).items()), *plusargs],
        waves=target["waves"],
        results_xml=str(results),
        test_filter=test_filter,
    )


def cycle_limits(
    build: Path, names: Sequence[str] = ("tile_rows", "buffer_banks", "mac_stages")
) -> list[str]:
    """Turn on the cycle limits if these settings have their default values."""
    values = settings(build)
    same = all(values[name] == DEFAULTS[name] for name in names)
    return ["+cycle_limits"] if same else []


def test_primitives(build):
    """The clocked MAC instantiates the MLP72 macros and multiplies nowhere else."""

    def nodes(node):
        yield node
        for children in node.values():
            if isinstance(children, list):
                for child in children:
                    yield from nodes(child)

    netlist = json.loads((build / "clocked" / "mac.json").read_text())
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


def test_smoke(build):
    run(build, "smoke")


def test_mac(build):
    run(build, "mac", test_filter=r"\.compare$")


def test_mxint8(build):
    run(build, "mxint8")


def test_mac_clocked(build):
    run(build, "mac_clocked", test_filter=r"\.compare_clocked$")


def test_gemm(build, operator):
    run(build, "gemm", plusargs=operator)


def test_gemm_array(build):
    run(build, "gemm_array", plusargs=cycle_limits(build))


def test_clocked(build, operator):
    run(build, "clocked", plusargs=[*operator, *cycle_limits(build)])


def test_uneven_mac(build):
    run(build, "uneven_mac", test_filter="full_matrix/case=(tail|state_read_prefill)/")


def test_tc(build):
    run(build, f"tc{settings(build)['num_tc']}", plusargs=cycle_limits(build, DEFAULTS))


def test_vendor(build, operator):
    if not (build / "sim" / "vendor.json").is_file():
        pytest.skip("vendor MAC not configured")
    run(build, "vendor", plusargs=operator)
