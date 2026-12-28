"""Summarize only finished CTest runs. No conversions to hardware clock rates."""

import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree

build = Path(sys.argv[1])
num_tc = (
    int((build / "num_tc.txt").read_text().strip())
    if (build / "num_tc.txt").is_file()
    else 32
)
tc_name = f"tc{num_tc}"
for name in (
    "rtl/smoke",
    "rtl/lane",
    "rtl/gemm",
    "clocked/gemm",
    "rtl/gemm_array",
    f"{tc_name}/gemm_array",
):
    xml = ElementTree.parse(build / (name + ".xml"))
    assert xml.findall(".//testcase") and not any(
        xml.findall(".//" + tag) for tag in ("failure", "error", "skipped")
    ), name
rows = json.loads((build / "clocked/performance.json").read_text())
ports = json.loads((build / "rtl/ports.json").read_text())
print("# VP815 simulation results\n")
print(
    "The clocked XLS engine ran in Verilator with cocotb. Each completed comparison checked all 24 result bits."
)
full = [r for r in rows if not r["sampled"]]
sampled = [r for r in rows if r["sampled"]]
print(
    f"\n{len(full)} complete requests checked {sum(r['outputs'] for r in full):,} outputs. "
    f"{len(sampled)} first-tile checks covered {len({r['operator'] for r in sampled})} named operations. "
    "Each sample used the full reduction length and stopped after the first tile.\n"
)
print(f"## TC{num_tc} memory routing\n")
print(
    f"All {num_tc} behavioral cores ran concurrently. Weight reads used {2 * num_tc} GDDR6 NAPs. "
    "One 512-bit DDR4 Direct Connect master handled activations, scales and FP24 writes. "
    "These separate tests use synthetic tiles and randomized memory stalls.\n"
)
print(
    "| Mode | Per-core M × N × K | Active weight readers | FP24 outputs checked | DDR4 read beats |"
)
print("|---|---|---:|---:|---:|")
for item in json.loads((build / f"{tc_name}/performance.json").read_text()):
    assert len(item["requests_by_nap"]) == 2 * num_tc and all(item["requests_by_nap"])
    reads = sum(item["read_beats"][key] for key in ("a", "sa", "sb"))
    mode = "Decode" if item["decode"] else "Prefill"
    print(
        f"| {mode} | {' × '.join(map(str, item['tc_shape']))} | {2 * num_tc} | {item['outputs']} | {reads} |"
    )
print("\n## Complete requests on one clocked engine\n")
print(
    "| Operator | M × N × K | Stalls | Cycles | MACs/cycle | Read bytes | Write bus bytes |"
)
print("|---|---|---|---:|---:|---:|---:|")
for r in full:
    assert r["outputs"] == math.prod(r["shape"][:2])
    print(
        f"| {r['operator']} | {' × '.join(map(str, r['shape']))} | {r['stalls']} | {r['cycles']} | {r['macs'] / r['cycles']:.2f} | {r['read_bytes']} | {r['write_bus_bytes']} |"
    )
print("\n## Concurrent AXI masters\n")
print(
    "Each point is one deterministic simulation of linear.state_read with independent memory banks. "
    "Cycles cover command acceptance through the final write response on the slowest port. "
    "Stalled runs randomly delay each available handshake with probability 0.35. "
    "The runs exclude contention in the shared NoC and physical GDDR6 timings.\n"
)
print("| Mode | M × N × K | Ports | Stalls | Cycles | MACs/cycle |")
print("|---|---|---:|---|---:|---:|")
for r in ports:
    total = math.prod(r["shape"])
    assert sum(p["macs"] for p in r["per_port"]) == total
    print(
        f"| {'Decode' if r['decode'] else 'Prefill'} | {' × '.join(map(str, r['shape']))} | {r['ports']} | {r['stalls']} | {r['cycles']} | {total / r['cycles']:.2f} |"
    )
print(
    "\nEach engine processes one 32-element block at a time, with one AXI transaction outstanding. "
    "Dependent blocks wait for FP24 feedback. Each FP24 output uses one or two 32-byte write beats with byte enables. "
    "The results do not establish device utilization, achievable clock rate, or vendor primitive equivalence."
)
