"""Cycle model behind eight-mac-core.md. Run it to print the calibration and the tables.

Time is in clk cycles. One MAC takes one block of 32 elements of K. All cores run in step, so
the model follows one core and charges DDR4 for what every core asks of it. Memory never
stalls: DDR4 moves 64 bytes per clk, and GDDR6 runs at its peak rate unless sustained() says
otherwise.
"""

from collections import deque
from dataclasses import dataclass, replace
from itertools import product
from math import ceil

SEGMENT = 32  # blocks
BANKS = 2  # of weights, activations and sums
GDDR_PEAK = 512e9 / 300e6 / 32 / 32  # blocks per clk for each of 32 cores
CHANNELS = 16  # of GDDR6
NAP_READS = 16  # in flight with one ID, from UG089


@dataclass(frozen=True)
class Design:
    name: str
    lanes: int = 8  # MACs per core
    inputs: int = 2  # that a MAC accepts per clk
    row_lanes: bool = False  # the lanes hold different rows, not different columns
    cores: int = 32
    tile_columns: int = 32
    tile_rows: int = 64
    group_rows: int = 8  # in one bank of activations
    latency: int = 8  # clk between two uses of a sum
    gddr: float = GDDR_PEAK
    gddr_latency: int = 45
    ddr_latency: int = 30
    scales_in_ddr: bool = False
    pr15_split: bool = False  # by rows if M >= cores or M >= N
    pack_writes: bool = True  # C leaves in 64-byte lines, not in single values
    mxint8: bool = (
        False  # C leaves in blocks of 32 columns, each with a write of its scale
    )
    one_port: bool = False  # an engine with a 32-byte AXI port of its own


BASELINE = Design(
    "PR 15 engine",
    lanes=1,
    inputs=1,
    row_lanes=True,
    tile_columns=16,
    tile_rows=64,
    group_rows=1,
    latency=9,
    gddr=1.0,
    scales_in_ddr=True,
    pr15_split=True,
    pack_writes=False,
)
COLUMN_LANES = Design("Column lanes")
ROW_LANES = replace(COLUMN_LANES, name="Row lanes", row_lanes=True)
DDR_SCALES = replace(
    COLUMN_LANES,
    name="Column lanes, B scales in DDR4",
    scales_in_ddr=True,
)


@dataclass
class Fill:
    """A bank that memory is filling."""

    scales: int
    data: int
    groups: int = 0  # of rows that use these weights
    clocks: float = 0  # that the MACs spend on these activations
    ready: float = 0

    def take(self, arrival: int) -> None:
        if self.scales:
            self.scales -= 1
        else:
            self.data -= 1
        self.ready = max(self.ready, arrival)

    def full(self, now: int) -> bool:
        return not self.scales and not self.data and self.ready < now


def pieces(total: int, size: int) -> list[int]:
    return [min(size, total - i) for i in range(0, total, size)]


def cut_groups(rows: int, size: int) -> list[int]:
    """Cut a tile into groups. The last two share what is left, such as 9 into 5 and 4."""
    full = max(rows // size - 1, 0)
    left = rows - full * size
    shared = [left] if left <= size else [(left + 1) // 2, left // 2]
    return [size] * full + shared


def sustained(latency: int, burst: int, channels: int = CHANNELS) -> float:
    """Return the blocks per clk that a core gets from its two NAPs."""
    return min(GDDR_PEAK * channels / CHANNELS, 2 * NAP_READS * burst / latency)


def plan(d: Design, m: int, n: int, k: int):
    """Return the banks of weights and activations in order, and (groups, writes) per tile."""
    by_rows = d.pr15_split and (m >= d.cores or m >= n)
    rows, columns = (ceil(m / d.cores), n) if by_rows else (m, ceil(n / d.cores))
    active = min(d.cores, m if by_rows else n)
    readers = (
        active if by_rows else 1
    )  # of each line of A, which is otherwise broadcast
    segments = pieces(ceil(k / 32), SEGMENT)
    weights, acts, tiles = [], [], []
    for width, height in product(
        pieces(columns, d.tile_columns), pieces(rows, d.tile_rows)
    ):
        groups = cut_groups(height, d.group_rows)
        for blocks in segments:
            scales = width * active if d.scales_in_ddr else 0
            beats = blocks if d.scales_in_ddr else blocks + 1
            weights.append(Fill(scales, width * beats, len(groups)))
            for group in groups:
                if d.row_lanes:
                    steps = ceil(group / d.lanes) * width / d.inputs
                else:
                    steps = group * ceil(width / (d.lanes * d.inputs))
                lines = ceil(blocks / (1 if d.one_port else 2))
                clocks = blocks * max(steps, d.latency)
                acts.append(
                    Fill(group * readers, group * lines * readers, clocks=clocks)
                )
        if d.mxint8:
            per_row = 2 * ceil(width / 32)
        else:
            per_row = ceil(width * 3 / 64) if d.pack_writes else width
        tiles.append((len(segments) * len(groups), height * active * per_row))
    return weights, acts, tiles, active


def simulate(d: Design, m: int, n: int, k: int) -> dict[str, float]:
    """Return the cycles of one job, and how busy the MACs, GDDR6 and DDR4 are."""
    weights, acts, tiles, active = plan(d, m, n, k)
    latency = 1 if d.one_port else d.ddr_latency
    todo_weights, todo_acts, todo_tiles = map(deque, (weights, acts, tiles))
    filling_weights, filling_acts = deque(), deque()
    writes = deque()  # [clk of the last sum, writes left] of each finished tile
    now, turn, ddr, gddr = 6 + latency, 0, 0, 0
    credit, idle_at, groups, running = 0.0, 0.0, 0, False
    while todo_tiles or any(left for _, left in writes):
        for todo, filling in (
            (todo_weights, filling_weights),
            (todo_acts, filling_acts),
        ):
            while todo and len(filling) < BANKS:
                filling.append(todo.popleft())
        weight = next((f for f in filling_weights if f.data), None)
        if not d.one_port:
            credit = min(credit + d.gddr, 4) if weight else 0
            while weight and credit >= 1:
                weight.data -= 1
                weight.ready = max(weight.ready, now + d.gddr_latency)
                credit, gddr = credit - 1, gddr + 1
                weight = next((f for f in filling_weights if f.data), None)
        scale = next((f for f in filling_weights if f.scales), None)
        act = next((f for f in filling_acts if f.scales or f.data), None)
        write = next((w for w in writes if w[1] and w[0] <= now), None)
        # An AXI port writes on channels of its own. DDR4 does one thing at a time.
        clients = [scale or weight, act] if d.one_port else [scale, act, write]
        for i in range(len(clients)):
            client = clients[(turn + i) % len(clients)]
            if client:
                if client is write:
                    write[1] -= 1
                else:
                    client.take(now + latency)
                turn, ddr = turn + i + 1, ddr + 1
                break
        if d.one_port and write:
            write[1] -= 1
        while writes and not writes[0][1]:
            writes.popleft()
        # A bank stays in use until the MACs are done with it.
        if running and idle_at < now + 1:
            running = False
            filling_acts.popleft()
            filling_weights[0].groups -= 1
            if not filling_weights[0].groups:
                filling_weights.popleft()
            groups += 1
            if groups == todo_tiles[0][0]:
                writes.append([idle_at + d.latency, todo_tiles.popleft()[1]])
                groups = 0
        if (
            not running
            and filling_acts
            and len(writes) < BANKS
            and filling_weights[0].full(now)
            and filling_acts[0].full(now)
        ):
            running = True
            idle_at = max(idle_at, now) + filling_acts[0].clocks
        now += 1
    now += latency
    slots = now * d.lanes * d.inputs * d.cores
    return {
        "clk": now,
        "macs": m * n * ceil(k / 32) / slots,
        "gddr": gddr * active / d.cores / (now * d.gddr),
        "ddr": ddr / now,
    }


# Cycles of the RTL at 090545a without stalls: one engine, and then 32 cores
ENGINE_CYCLES = {
    (3, 11, 97): 249,
    (1, 3, 1057): 455,
    (2, 128, 128): 1165,
    (1, 128, 128): 778,
    (1, 32, 4096): 5034,
    (67, 18, 1057): 57921,
}
ARRAY_CYCLES = {
    (96, 3, 97): 942,
    (1, 128, 128): 399,
    (1, 512, 1024): 1771,
    (8, 512, 512): 7064,
}
# Cycles of the RTL with 8 lanes and 32 cores, for C as MXINT8 and as FP24 that is not packed
MXINT8_CYCLES = {
    (1, 1024, 4096): 3005,
    (2, 1024, 4096): 3075,
    (4, 1024, 4096): 3215,
    (8, 1024, 2048): 2476,
    (8, 1024, 4096): 3743,
    (9, 1024, 4096): 3875,
    (12, 1024, 4096): 4675,
    (16, 1024, 4096): 5971,
}
FP24_CYCLES = {
    (1, 512, 1024): 1233,
    (8, 512, 512): 4766,
    (8, 1024, 4096): 11873,
}
# N and K of every text layer in shapes() of sim/check_gemm.py, except lm_head
LAYERS = [
    (4096, 8192),
    (24, 16384),
    (24, 16384),
    (128, 4096),
    (32, 4096),
    (128, 4096),
    (4096, 1536),
    (4096, 8192),
    (4096, 16384),
    (4096, 12288),
    (4096, 2048),
    (2048, 4096),
    (2048, 4096),
    (288, 4096),
    (12288, 4096),
    (4096, 2048),
    (2048, 4096),
    (2048, 4096),
    (12288, 4096),
    (64, 4096),
    (128, 4096),
    (8192, 128),
    (128, 4096),
    (8192, 128),
    (8192, 4096),
    (512, 4096),
    (32768, 512),
    (1536, 4096),
    (16384, 1536),
    (8192, 4096),
    (8192, 4096),
    (32, 128),
    (128, 256),
    (256, 128),
    (128, 128),
]
SHAPES = [(m, 4096, 8192) for m in (1, 2, 4, 8, 9, 12, 16)] + [
    (8, 2048, 4096),
    (8, 128, 4096),
    (16, 32768, 512),
    (16, 24, 16384),
    (1024, 1024, 1024),
    (1024, 64, 1024),
]


def text_layers(d: Design, m: int) -> str:
    runs = [simulate(d, m, n, k) for n, k in LAYERS]
    clk = sum(r["clk"] for r in runs)
    macs = sum(r["clk"] * r["macs"] for r in runs) / clk
    # The share of the peak, whatever rate this design can sustain
    gddr = sum(r["clk"] * r["gddr"] for r in runs) / clk * d.gddr / GDDR_PEAK
    return f"{clk:8} clk  MACs {macs:4.0%}  GDDR6 {gddr:4.0%}"


def main() -> None:
    engine = replace(BASELINE, cores=1, one_port=True)
    not_packed = replace(COLUMN_LANES, pack_writes=False)
    for design, counts in (
        (engine, ENGINE_CYCLES),
        (BASELINE, ARRAY_CYCLES),
        (replace(COLUMN_LANES, mxint8=True), MXINT8_CYCLES),
        (not_packed, FP24_CYCLES),
    ):
        for shape, cycles in counts.items():
            clk = simulate(design, *shape)["clk"]
            print(f"{shape!s:20} RTL {cycles:6} model {clk:6} {clk / cycles - 1:+.1%}")
    designs = (
        ROW_LANES,
        COLUMN_LANES,
        DDR_SCALES,
        replace(not_packed, name="Column lanes, C not packed"),
    )
    for shape in SHAPES:
        print(f"\n{shape}")
        for d in designs:
            r = simulate(d, *shape)
            print(
                f"  {d.name:32} {r['clk']:8} clk  MACs {r['macs']:4.0%}"
                f"  GDDR6 {r['gddr']:4.0%}  DDR4 {r['ddr']:4.0%}"
            )
    for m in (1, 2, 4, 8, 9, 12, 16):
        print(f"\nAll text layers, {m} rows")
        for d in designs[:2]:
            print(f"  {d.name:32} {text_layers(d, m)}")
    for m in (1, 8, 16):
        print(f"\nAll text layers, {m} rows, by GDDR6 latency and beats per read")
        for latency, burst in product((45, 100, 200), (1, 4, 16)):
            rate = sustained(latency, burst)
            d = replace(COLUMN_LANES, gddr=rate, gddr_latency=latency)
            share = rate / GDDR_PEAK
            print(
                f"  {latency:3} clk, {burst:2}: {share:4.0%} of peak {text_layers(d, m)}"
            )


if __name__ == "__main__":
    main()
