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
DEFAULTS = {
    "num_tc": 32,
    "tile_rows": 64,
    "buffer_banks": 2,
    "combine_writes": 1,
    "merge_writes": 0,
    "mac_stages": 4,
}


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
    build: Path,
    names: Sequence[str] = (
        "tile_rows",
        "buffer_banks",
        "combine_writes",
        "mac_stages",
    ),
) -> list[str]:
    """Turn on the cycle limits if these settings have their default values."""
    values = settings(build)
    same = all(values[name] == DEFAULTS[name] for name in names)
    return ["+cycle_limits"] if same else []


def test_smoke(build):
    run(build, "smoke")


def test_mac(build):
    run(build, "mac")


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
