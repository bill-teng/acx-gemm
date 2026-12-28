"""Optimistic resource and traffic bounds. This does not predict timing closure."""

import csv
import sys
from itertools import product
from math import ceil

MAX_MLPS = 2560
MAX_STORAGE_BITS = 190_000_000
LAST_FP24_OFFSET = 32 - 3


def explore(mode, size):
    m, n, k = size
    blocks = ceil(k / 32)
    scale_beats = ceil(blocks / 32)
    vector_bytes = 32 * (blocks + scale_beats)
    for ports, lanes, tile, depth, outstanding in product(
        (1, 2, 4, 8, 16),
        (1, 2, 4, 8, 16, 32),
        (1, 2, 4, 8, 16),
        (2, 4, 8, 16),
        (1, 2, 4, 8),
    ):
        # Assume four BFP8 multiplies per MLP, no overhead for FP24 reduction.
        mlps = ports * lanes * 8
        storage = ports * (tile + 1) * depth * 33 + ports * tile * 3
        if mlps > MAX_MLPS or storage * 8 > MAX_STORAGE_BITS:
            continue
        rows, columns = (m, n) if m == 1 else (ceil(m / ports), n)
        # One output row splits by column, several rows split by row.
        parts = min(ports, ceil(n / 32) if m == 1 else m)
        if m == 1:
            columns = ceil(n / parts)
        outer, inner = (rows, columns) if mode == "decode" else (columns, rows)
        outer, groups = parts * outer, parts * outer * ceil(inner / tile)
        # A one-beat common scale vector stays cached across the groups of an outer vector.
        common_scales = scale_beats * (outer if scale_beats == 1 else groups)
        read_bytes = m * n * vector_bytes + 32 * (groups * blocks + common_scales)
        # Three-byte words cross a beat at offsets 30 and 31.
        write_bytes = 32 * (
            m * n
            + 2 * (m * n // 32)
            + sum(3 * i % 32 > LAST_FP24_OFFSET for i in range(m * n % 32))
        )
        # Assumptions: 200 MHz, 16-cycle read latency, full-depth bursts.
        # Bound reads by the outstanding byte window and a 256-bit bus per port.
        bandwidth = min(32 * ports, 32 * depth * outstanding * ports / 16)
        peak = 500e9 / 200e6
        floor = max(
            read_bytes / bandwidth,
            write_bytes / (32 * ports),
            (read_bytes + write_bytes) / peak,
            m * n * blocks / (ports * lanes),
        )
        yield (
            mode,
            ports,
            lanes,
            tile,
            depth,
            outstanding,
            mlps,
            storage,
            read_bytes,
            write_bytes,
            ceil(floor),
        )


if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "mode",
            "ports",
            "lanes_per_port",
            "reuse_tile",
            "buffer_beats",
            "outstanding",
            "multiplier_mlp_estimate",
            "buffer_bytes",
            "read_bytes",
            "write_bus_bytes",
            "lower_bound_cycles",
        ]
    )
    # GLM mlp.gate_proj in decode and prefill.
    for name, rows in (("decode", 1), ("prefill", 128)):
        writer.writerows(explore(name, (rows, 12288, 4096)))
