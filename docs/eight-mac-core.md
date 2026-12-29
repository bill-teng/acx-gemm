# A tensor core with 8 MACs

Each of the 32 tensor cores has 8 MACs, so the chip uses 1,280 MLP72s, half of the device. All of this design is built except for the packing of C. It is meant for batches of 1 to 16 rows, and has two aims: to read GDDR6 at its full speed, and to use each weight for every row of the batch before it is dropped.

## Result

A job splits by columns, so each weight is read once for the whole batch. That is the most reuse that one job allows. What is left is to keep GDDR6 busy. These figures come from [the model](eight_mac_core_model.py), over all the text layers except `lm_head`. They assume that C is packed:

| Rows (M) | Cycles | GDDR6 busy | MACs busy |
|---:|---:|---:|---:|
| 1 | 326,724 | 93% | 9% |
| 2 | 328,976 | 92% | 19% |
| 4 | 334,438 | 90% | 36% |
| 8 | 362,572 | 83% | 67% |
| 9 | 386,757 | 78% | 71% |
| 12 | 463,218 | 65% | 79% |
| 16 | 596,515 | 51% | 82% |

Up to 8 rows, GDDR6 sets the time, so 8 rows take only 11% longer than 1. From about 9 rows, the MACs do. A single large layer does better. With N = 4096 and K = 8192, 8 rows keep GDDR6 95% busy and the MACs 76%.

The model assumes a GDDR6 peak of 512 GB/s and memories that never stall. Real memory is slower.

These are cycles of the simulated RTL with 32 cores, also without stalls:

| Job | Output | 1 MAC per core | 8 MACs per core | MACs busy |
|---|---|---:|---:|---:|
| 1 × 1024 × 4096 | MXINT8 | 4,948 | 3,005 | 9% |
| 8 × 1024 × 2048 | MXINT8 | 17,684 | 2,476 | 41% |
| 8 × 1024 × 4096 | MXINT8 | 34,068 | 3,743 | 55% |
| 16 × 1024 × 4096 | MXINT8 | | 5,971 | 69% |
| 8 × 1024 × 4096 | FP24 | 42,229 | 11,873 | 17% |

The last row shows what is left to do. Every FP24 value of C still takes a DDR4 write of its own. Over the text layers, the model puts 8 rows at 1,380,088 cycles that way, 3.8 times as many as with C packed.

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

Simulations of 32 cores with one MAC each show the same effect. The last column adds the weight path below. Memories never stall:

| Job | Latency | 1 beat per read | Up to 16 beats | Both NAPs at once |
|---|---:|---:|---:|---:|
| 1 × 256 × 4096 | 45 `clk` | 2,232 | 1,941 | 1,705 |
| | 100 `clk` | 4,102 | 1,985 | 1,760 |
| | 200 `clk` | 7,502 | 2,185 | 1,932 |
| 8 × 512 × 512 | 45 `clk` | 6,923 | 6,818 | 6,686 |
| | 200 `clk` | 8,318 | 6,951 | 6,842 |

A column of a full segment is 32 beats, so it is one burst for each of the core's two NAPs if it starts at a 512-byte line. The NAPs take turns by 512-byte lines, and each fills a half of the weight buffer of its own. So neither waits for the other, and a beat is never refused.

### Spread the channels over the rows of the NoC

There are 64 NAPs on 8 rows of the NoC, and at full speed each row carries 512 Gb/s of weights. Its 256 bits at 1.7 GHz move about 435 Gb/s each way. Channels on the west side send data east, and those on the east side send it west. So each row needs cores from both sides, half and half, which is 256 Gb/s each way. UG091 (p. 28) also says to read channel 1 of GDDR6_0 only from rows 1 to 4.

## Changes to the data paths

Eight MACs on top of the original data paths would mostly wait. Each of these limits holds them back on its own. All but the third are fixed.

1. **B's scales are in GDDR6 (done).** They were in DDR4. The cores read one scale byte for every 32 weight bytes. At full GDDR6 speed that is about 53 bytes per `clk`, and DDR4 moves 64 for everything. A core also reads its scales one 32-byte beat at a time, which would waste half of each line. With the scales in DDR4, 8 rows would keep the MACs 41% busy instead of 76%.
2. **Weights get both readers and a read channel of their own (done).** The pair router used to pass on one 32-byte beat per `clk`, 60% of the peak. Over the text layers, that would cost 61% more time with 1 row and 52% with 8. The engine also had one address channel for DDR4 and GDDR6. Now a simulated core takes 1.66 beats per `clk` while it fills a bank, and its share of GDDR6 is 1.67. It keeps that rate with a latency of 200 `clk`.
3. **C is written in 64-byte lines.** Today every 3-byte value takes a DDR4 write of its own. That alone holds 8 rows of N = 4096 and K = 8192 to 39%. #16 packs values into 32-byte beats and can merge beats in the arbiter, so it is the place to start. A core owns neighbouring columns, so its values already share lines. A job that [writes C as MXINT8](../README.md#mxint8-output) does not need this. It writes a block of 32 values in two writes.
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
| All text layers, 9 rows | 561,337 `clk` | 386,757 `clk` |
| All text layers, 12 rows | 576,306 `clk` | 463,218 `clk` |
| Block RAMs per core, calculated | 14 | 22 |

The two take the same time at 8 and 16 rows. Row lanes work on 8 rows at a time, so 9 rows take two passes and the second is almost empty. Column lanes take one row at a time, so no row count leaves lanes empty. They need the columns of a core to fill the lanes instead. That holds for N = 4096, where a core has 128 columns.

Column lanes cost 256 more block RAMs on the chip, because each lane needs weights of its own. If batches are always a multiple of 8, or if the block RAMs do not fit, row lanes are the better choice.

Eight separate engines per core were not considered further. Each would need its own weights, or a second level of sharing like the one DDR4 already has.

## How a core works

One **step** multiplies one block of one row of A with 16 columns of B. It takes one `clk` cycle, which is two `mlp_clk` cycles of 8 columns each. The engine issues at most one step per `clk`, and never handles the faster clock.

A tile has 32 columns and up to 64 rows. Its rows run in groups of up to 8. The steps of a group go through the columns, then the rows, then the blocks of K. A sum can be used again after 8 `clk`, so a group of 4 rows or more never waits if the tile has more than 16 columns. With 16 or fewer, it takes 8 rows. The last two groups of a tile share their rows evenly. Nine rows run as 5 and 4, because a group of 1 would wait.

| Part | Owns | Does not know |
|---|---|---|
| `engine.x` | The order of steps, all addresses, the reads in flight of both NAPs, the core's GDDR6 channel, which banks are full | Data, `mlp_clk`, lanes |
| `gemm.v.in` | All buffers, the 8 lanes, and turning a step into two `mlp_clk` cycles | The order of steps |
| `fabric.x` | Connecting two cores to DDR4 | B and its scales |
| `ddr4_arbiter.x` | Sending each line of A to the cores that share it, and merging writes of C | B and its scales |

Each lane holds the weights and scales of its 4 columns, and one MAC. All lanes use the same address in the same cycle, so one memory as wide as 8 sums serves them all. A result stays on `mlp_clk` on its way to that memory, and only a count of finished steps crosses to `clk`. The engine uses that count to tell when a sum is ready, so a MAC with another latency still gives correct sums.

The weights are stored on `mlp_clk`, one block per cycle. So a buffer with one 256-bit write port takes the 64 bytes that arrive per `clk`. A arrives at 32 bytes per `clk`, which is enough unless a tile has 16 columns or fewer.

| Buffer | Size per core | Block RAMs |
|---|---|---:|
| Weights | 8 lanes × 2 banks × 4 columns × 32 blocks × 256 bits | 16 |
| Activations | 2 banks × 8 rows × 32 blocks × 256 bits | 2 |
| Sums | 2 banks × 64 rows × 4 × 8 lanes × 24 bits | 4 |

The two banks of sums are separate memories. The MACs read one on every `mlp_clk` cycle, so a shared memory would leave no cycle to read finished sums for C. The scales are small enough for LUT RAM. The NAPs need no buffers of their own, because the weights have room for every beat.

That is 704 BRAM72Ks for 32 cores. The wide multipliers block another 1,024, so the total is 1,728 of 2,560, or 68%. The price is that the 8 lanes of a core have to sit near one memory of sums. These counts are calculated, and the figure of 2,560 needs a check against the data sheet.

## Evidence

- **Model against RTL.** Without memory stalls, the model of the engine with one MAC is within 2.2% of six single-engine runs, and within 6.4% of three 32-core runs split by columns. It is 13.7% too fast on a small job split by rows. Run `python docs/eight_mac_core_model.py` to repeat it. These runs are from before B's scales moved.
- **Moving B's scales.** The move saved 2% to 22% of the cycles of the four 32-core runs. The model puts the new times within 4.2% for the three runs split by columns, and 15% too fast for the other.
- **Lanes.** Without memory stalls, the model is within 2.6% of eight 32-core runs that write MXINT8, and within 5.4% of three that write FP24.
- **Reusing a sum.** Jobs of one row and one column take 8 `clk` more for each block of K.
- **Not checked.** Nothing here has been through Synplify or ACE, so 600 MHz, the routing of activations to 8 lanes and the block RAM counts are open.

## Limits that remain

- **Layers with few columns.** With N = 128, 8 rows keep the MACs 17% busy, because each core has 4 columns for 16 slots.
- **Short K.** DDR4 cannot take C fast enough. With 16 × 32768 × 512, DDR4 is full and the MACs are 43% busy. A tile of 64 columns fills its lines of C and reaches 58%, but it needs more buffers and slows the first tile of every job.
- **Short jobs.** A job starts only after the one before it ends. 8 × 2048 × 4096 keeps the MACs 66% busy. B does not depend on earlier results, so its first weights could load while the last C is written. A variant of the model that runs the text layers in a row puts the gain at 2% to 3%. The cores wait for each other when they fetch a descriptor, and a job that reads an earlier result relies on that. So its reads of A would need a wait of their own.
- **GDDR6 efficiency.** Refresh and opening rows of memory take time that the model leaves out. The guides give no figure.

## Order of work

What is left is to pack FP24 values of C into 64-byte lines, starting from #16.

The block RAM and timing questions need only one core, so a synthesis run can start as soon as ACE is available.
