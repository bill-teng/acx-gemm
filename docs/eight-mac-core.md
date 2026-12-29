# A tensor core with 8 MACs

This is a design, not a description of the RTL. Today each of the 32 tensor cores has one MAC. This design gives each core 8, so the chip uses 1,280 MLP72s, half of the device. It is meant for batches of 1 to 16 rows, and has two aims: to read GDDR6 at its full speed, and to use each weight for every row of the batch before it is dropped.

## Result

A job splits by columns, so each weight is read once for the whole batch. That is the most reuse that one job allows. What is left is to keep GDDR6 busy. These figures come from [the model](eight_mac_core_model.py), over all the text layers except `lm_head`:

| Rows (M) | Cycles | GDDR6 busy | MACs busy |
|---:|---:|---:|---:|
| 1 | 326,724 | 93% | 9% |
| 2 | 328,976 | 92% | 19% |
| 4 | 334,438 | 90% | 36% |
| 8 | 362,572 | 83% | 67% |
| 9 | 386,704 | 78% | 71% |
| 12 | 463,218 | 65% | 79% |
| 16 | 596,515 | 51% | 82% |

Up to 8 rows, GDDR6 sets the time, so 8 rows take only 11% longer than 1. From about 9 rows, the MACs do. A single large layer does better. With N = 4096 and K = 8192, 8 rows keep GDDR6 95% busy and the MACs 76%.

The model assumes a GDDR6 peak of 512 GB/s and memories that never stall. Real memory is slower.

## Reading GDDR6 at full speed

Three rules follow from Achronix's guides for [GDDR6 (UG091 v3.2)](https://achronix.com/sites/default/files/docs/Speedster7t_GDDR6_User_Guide_UG091_3.pdf) and [the NoC (UG089 v1.3)](https://www.achronix.com/sites/default/files/docs/Speedster7t_2D_Network_on_Chip_User_Guide_UG089_0.pdf). The RTL follows the first two, and the simulated memory checks them.

### Give every core a channel (done)

GDDR6 has 16 channels of 32 GB/s. Address bits 36 to 33 choose the channel, and consecutive addresses stay in one (UG091, pp. 28 and 31). So a B stored in one piece can be read at a sixteenth of the peak. A NAP has a table that can remap these bits, but ACE cannot configure it yet (UG089, p. 38).

Cores 2c and 2c + 1 read only from channel c. Each needs 16 GB/s, so the two use all of it. The host must store the columns of B, and their scales, in the channel of the core that uses them:

```
channel  = core / 2
slot     = column - first column of core 2 * channel
address  = control_id[channel] << 33 | (b_base + slot * stride)
```

`b_base` and `sb_base` are offsets that are the same in every channel. A channel holds 1 GB (UG091, p. 31). The control IDs are not in order, so `tc_array.v.in` has a table. This placement depends on N and on how columns are split, so the host and the engine must use the same rule. If a job splits its columns in units of 32, as one that writes MXINT8 does, B needs a different placement unless N is a multiple of 1,024.

### Read in bursts of 16 beats (done)

A NAP allows 16 reads in flight with one ID (UG089, p. 43). The router uses one ID, and used to read 32 bytes at a time, which is too little to cover the latency. A burst can have 16 beats (UG089, p. 40), so the same 16 reads then cover 16 times as much. A burst ends at a 512-byte line, so it never crosses 4 KB, which AXI forbids.

The guides do not give the latency of a read. This table shows the cycles of the 8-MAC model for all the text layers with 8 rows:

| Latency | 1 beat per read | 4 beats | 16 beats |
|---:|---:|---:|---:|
| 45 `clk` (150 ns) | 752,014 | 362,572 | 362,572 |
| 100 `clk` (333 ns) | 1,614,053 | 450,423 | 365,253 |
| 200 `clk` (667 ns) | 3,192,595 | 835,886 | 386,376 |

Simulations of today's 32 cores, with one MAC each, show the same effect. Only the simulated GDDR6 differs between the rows, and memories never stall:

| Job | Latency | 1 beat per read | Up to 16 beats |
|---|---:|---:|---:|
| 1 × 256 × 4096 | 45 `clk` | 2,232 | 1,941 |
| | 100 `clk` | 4,102 | 1,985 |
| | 200 `clk` | 7,502 | 2,185 |
| 8 × 512 × 512 | 45 `clk` | 6,923 | 6,818 |
| | 200 `clk` | 8,318 | 6,951 |

A column of a full segment is 32 beats, so it is one burst for each of the core's two NAPs if it starts at a 512-byte line. Each NAP has a buffer for all 16 bursts, so a beat is never refused. The two still take turns to send their beats to the core. Once both can deliver at once, the bursts can fill different halves of a column, and neither NAP waits for the other. With K of 512 or less, a column is one burst and one beat of scales, so all bursts go to the same NAP. That does not matter while the core takes one beat per `clk`, but it must change with the next step.

### Spread the channels over the rows of the NoC

There are 64 NAPs on 8 rows of the NoC, and at full speed each row carries 512 Gb/s of weights. Its 256 bits at 1.7 GHz move about 435 Gb/s each way. Channels on the west side send data east, and those on the east side send it west. So each row needs cores from both sides, half and half, which is 256 Gb/s each way. UG091 (p. 28) also says to read channel 1 of GDDR6_0 only from rows 1 to 4.

## Changes to the data paths

Eight MACs on top of the original data paths would mostly wait. Each of these limits holds them back on its own. The first and the last are fixed.

1. **B's scales are in GDDR6 (done).** They were in DDR4. The cores read one scale byte for every 32 weight bytes. At full GDDR6 speed that is about 53 bytes per `clk`, and DDR4 moves 64 for everything. A core also reads its scales one 32-byte beat at a time, which would waste half of each line. With the scales in DDR4, 8 rows would keep the MACs 41% busy instead of 76%.
2. **Weights get both readers and a read channel of their own.** The pair router passes on one 32-byte beat per `clk`, 60% of the peak. Over the text layers, that costs 61% more time with 1 row and 52% with 8. The engine also has one address channel for DDR4 and GDDR6.
3. **C is written in 64-byte lines.** Today every 3-byte value takes a DDR4 write of its own. That alone holds 8 rows to 39%. #16 packs values into 32-byte beats and can merge beats in the arbiter, so it is the place to start. A core owns neighbouring columns, so its values already share lines. A job that [writes C as MXINT8](../README.md#mxint8-output) does not need this. It writes a block of 32 values in two writes.
4. **Every job splits by columns (done).** A job with 32 rows or more used to split by rows. Each core then read all of B, and DDR4 had to send different rows to each core. With one rule, B has one placement, and DDR4 sends each line of A once. Jobs with many rows and few columns got slower. Without memory stalls, 128 × 64 × 256 went from 9,946 to 13,710 cycles, and 96 × 3 × 97 from 847 to 3,679, because 3 columns occupy only 3 cores.

## Choosing the shape

Both shapes use each weight for 8 rows. They differ in what the 8 MACs of a core, its lanes, have in common.

| | Row lanes | Column lanes (chosen) |
|---|---|---|
| In one `mlp_clk` cycle | 1 column × 8 rows | 8 columns × 1 row |
| Sent to every lane | A block of weights | A block of activations |
| Held in each lane | Its rows of A | Its columns of B, with their scales |
| 8 rows, MACs busy | 76% | 76% |
| 9 rows, MACs busy | 54% | 86% |
| 12 rows, MACs busy | 72% | 94% |
| All text layers, 9 rows | 561,337 `clk` | 386,704 `clk` |
| All text layers, 12 rows | 576,306 `clk` | 463,218 `clk` |
| Block RAMs per core, calculated | 30 | 38 |

The two take the same time at 8 and 16 rows. Row lanes work on 8 rows at a time, so 9 rows take two passes and the second is almost empty. Column lanes take one row at a time, so no row count leaves lanes empty. They need the columns of a core to fill the lanes instead. That holds for N = 4096, where a core has 128 columns.

Column lanes cost 256 more block RAMs on the chip, because each lane needs weights of its own. If batches are always a multiple of 8, or if the block RAMs do not fit, row lanes are the better choice. Only the lanes and the meaning of a step would change.

Eight separate engines per core were not considered further. Each would need its own weights, or a second level of sharing like the one DDR4 already has.

## How a core works

One **step** multiplies one block of one row of A with 16 columns of B. It takes one `clk` cycle, which is two `mlp_clk` cycles of 8 columns each. The engine still issues at most one operation per `clk`, as it does today, and never handles the faster clock.

A tile has 32 columns and up to 16 rows, so a batch of 16 uses its weights in one go. Its rows run in groups of up to 8. The steps of a group go through the columns, then the rows, then the blocks of K. A sum can be used again after 7 `clk`, so a group of 4 rows or more never waits if the tile has more than 16 columns. With 16 or fewer, it takes 7 rows. The rows are cut into groups of similar size. Nine rows run as 5 and 4, because a group of 1 would wait.

```rust
// engine.x issues one of these per clk. It replaces the column in today's Place.
pub struct Step {
    valid: bool,
    first: bool,         // The sums start from zero
    bank: Banks,         // Which bank of weights, activations and sums
    row: u4,             // In the tile
    half: u1,            // Which 16 of the tile's 32 columns
    block: u5,           // In the segment
    columns: u5,         // 1 to 16. The other lanes do nothing
}

// The rows or columns of a job that one core computes. They are neighbours, and no two cores
// differ by more than one. With 32 cores and N = 129, core 0 has 5 columns and the others 4.
struct Share {
    first: u32,          // index * (size / cores) + min(index, size % cores)
    count: u32,
}
```

| Module | Owns | Does not know |
|---|---|---|
| `engine.x` | The order of steps, all addresses, the core's GDDR6 channel, which banks are full | Data, `mlp_clk`, lanes |
| `lane.v.in` (new, 8 per core) | The weights, scales and sums of its 4 columns per tile, and one MAC | Rows, tiles, memory |
| `gemm.v.in` | The activations, and turning a step into two `mlp_clk` cycles | The order of steps |
| `fabric.x` | Delivering B and its scales from both readers | The order of steps |
| `ddr4_arbiter.x` | Sending each line of A to the cores that share it, and merging writes of C | B and its scales |

Every sum has one owner, its lane. Today a result crosses to `clk` before it is stored. In this design it stays on `mlp_clk`, and only a count of finished steps crosses.

Memory fills the weights and activations on `mlp_clk`, one block per cycle. So a buffer with one 256-bit write port takes the 64 bytes that arrive per `clk`. Not every core has the same number of columns or tiles, so the arbiter still counts how many cores share a line, as it does today.

| Buffer | Size per core | Block RAMs |
|---|---|---:|
| Weights | 8 lanes × 2 banks × 4 columns × 32 blocks × 256 bits | 16 |
| Activations | 2 banks × 8 rows × 32 blocks × 256 bits | 2 |
| Sums | 8 lanes × 2 banks × 16 rows × 4 columns × 24 bits | 16 |
| Weight readers | 2 × 256 beats × 259 bits | 4 |

The two banks of sums are separate memories. The MAC reads one on every `mlp_clk` cycle, so a shared memory would leave no cycle to read finished sums for C.

That is 1,216 BRAM72Ks for 32 cores. The wide multipliers block another 1,024, so the total is 2,240 of 2,560, or 88%. That is high enough to make placement hard. The sums are the first place to save. The lanes run in step and use the same address, so a bank of 8 lanes fits in 2 block RAMs of 144 bits instead of 8 separate ones. That saves 384 and brings the total to 1,856, or 73%, but the lanes then have to sit near a shared memory. These counts are calculated, and the figure of 2,560 needs a check against the data sheet.

## Evidence

- **Model against RTL.** Without memory stalls, the model of today's engine is within 2.2% of six single-engine runs, and within 6.4% of three 32-core runs split by columns. It is 13.7% too fast on a small job split by rows. Run `python docs/eight_mac_core_model.py` to repeat it. These runs are from before B's scales moved.
- **Moving B's scales.** The move saved 2% to 22% of the cycles of the four 32-core runs. The model puts the new times within 4.2% for the three runs split by columns, and 15% too fast for the other.
- **Prototype.** Eight lanes with the real MAC and the macro stand-ins matched the Python reference bit for bit, at 16 blocks per `clk`. Reusing a sum after 7 `clk` gave no wrong sums. After 6 `clk` all were wrong. The prototype had no engine or memory, and it is not in the repository. The model uses 8 `clk`, to leave room for one more register.
- **Not checked.** Nothing here has been through Synplify or ACE, so 600 MHz, the routing of activations to 8 lanes and the block RAM counts are open.

## Limits that remain

- **Layers with few columns.** With N = 128, 8 rows keep the MACs 17% busy, because each core has 4 columns for 16 slots.
- **Short K.** DDR4 cannot take C fast enough. With 16 × 32768 × 512, DDR4 is full and the MACs are 43% busy. A tile of 64 columns fills its lines of C and reaches 58%, but it needs more buffers and slows the first tile of every job.
- **Short jobs.** A job starts only after the one before it ends. 8 × 2048 × 4096 keeps the MACs 66% busy. B does not depend on earlier results, so its first weights could load while the last C is written. A variant of the model that runs the text layers in a row puts the gain at 2% to 3%. The cores wait for each other when they fetch a descriptor, and a job that reads an earlier result relies on that. So its reads of A would need a wait of their own.
- **GDDR6 efficiency.** Refresh and opening rows of memory take time that the model leaves out. The guides give no figure.

## Order of work

B's scales have moved, every job splits into neighbouring columns, each core reads B in bursts from its own channel, and a tile has 32 columns. Each part that is left can be tested before the next one starts, and the first one also makes sense with one MAC.

1. Give weights a read channel of their own, and deliver from both readers at once.
2. Add the lanes and steps.
3. Pack FP24 values of C into 64-byte lines, starting from #16.

Most of these parts change `engine.x` and the simulated memories, so one owner should do them in turn. The block RAM and timing questions need only a lane, so a synthesis run of 8 lanes can start as soon as ACE is available, next to the other parts.
