# A tensor core with 8 MACs

This is a design, not a description of the RTL. Today each of the 32 tensor cores has one MAC. This design gives each core 8, so the chip uses 1,280 MLP72s, half of the device. The aim is to use all of GDDR6's bandwidth while the MACs stay busy.

## Result

A batch of 8 rows is the smallest that can keep both GDDR6 and the MACs busy, and 9 to 12 rows work best. These figures come from [the model](eight_mac_core_model.py) for a layer of N = 4096 and K = 8192:

| Rows (M) | MACs busy | GDDR6 busy | DDR4 busy |
|---:|---:|---:|---:|
| 1 | 10% | 98% | 4% |
| 4 | 39% | 97% | 15% |
| 8 | 76% | 95% | 30% |
| 9 | 86% | 94% | 33% |
| 12 | 94% | 78% | 37% |
| 16 | 95% | 59% | 37% |

Over all the text layers except `lm_head`, the MACs are 67% busy with 8 rows and 82% with 16. Smaller layers do worse.

The model assumes a GDDR6 peak of 512 GB/s and memories that never stall. Real memory is slower, so the MACs then need more rows to stay busy.

## Four changes come first

Eight MACs on top of the original data paths would mostly wait. Each of these limits holds them back on its own. The first is already fixed.

1. **B's scales are in GDDR6 (done).** They were in DDR4. The cores read one scale byte for every 32 weight bytes. At full GDDR6 speed that is about 53 bytes per `clk`, and DDR4 moves 64 for everything. A core also reads its scales one 32-byte beat at a time, which would waste half of each line. With the scales in DDR4, 8 rows would keep the MACs 41% busy instead of 76%.
2. **C is written in 64-byte lines.** Today every 3-byte value takes a DDR4 write of its own. That alone holds 8 rows to 39%. #16 packs values into 32-byte beats and can merge beats in the arbiter, so it is the place to start. A core must also own neighbouring columns, so that its values share a line.
3. **Jobs split by columns unless they are narrow.** Today a job with 32 rows or more is split by rows. Each core then reads all of B, and DDR4 must send different rows to each core. With 32 rows, the MACs would be 10% busy instead of 96%. When the cores compute the same rows, DDR4 sends each line of A once. The split by rows stays for M > N and N ≤ 32. There each core has too few columns to fill its lanes, and A is read only once either way.
4. **Weights get both readers and a read channel of their own.** The pair router passes on one 32-byte beat per `clk`, half of what two NAPs carry. The engine also has one address channel for DDR4 and GDDR6. With 8 rows it would need 680 `clk` to issue the reads of a segment that GDDR6 can deliver in 634.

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

A tile has 32 columns and up to 64 rows. Its rows run in groups of up to 8. The steps of a group go through the columns, then the rows, then the blocks of K. A sum can be used again after 7 `clk`, so a group of 4 rows or more never waits if the tile has more than 16 columns. With 16 or fewer, it takes 7 rows. The rows are cut into groups of similar size. Nine rows run as 5 and 4, because a group of 1 would wait.

```rust
// engine.x issues one of these per clk. It replaces the column in today's Place.
pub struct Step {
    valid: bool,
    first: bool,         // The sums start from zero
    bank: Banks,         // Which bank of weights, activations and sums
    row: u6,             // In the tile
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
| `engine.x` | The order of steps, all addresses, which banks are full | Data, `mlp_clk`, lanes |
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
| Sums | 8 lanes × 2 banks × 64 rows × 4 columns × 24 bits | 16 |
| Weight readers | 2 × 64 beats × 259 bits | 4 |

The two banks of sums are separate memories. The MAC reads one on every `mlp_clk` cycle, so a shared memory would leave no cycle to read finished sums for C.

That is 1,216 BRAM72Ks for 32 cores. The wide multipliers block another 1,024, so the total is 2,240 of 2,560, or 88%. That is high enough to make placement hard. The banks of sums are the first place to save, because each bank fills less than a tenth of its block RAM. These counts are calculated, and the figure of 2,560 needs a check against the data sheet.

## Evidence

- **Model against RTL.** Without memory stalls, the model of today's engine is within 2.2% of six single-engine runs, and within 6.4% of three 32-core runs split by columns. It is 13.7% too fast on a small job split by rows. Run `python docs/eight_mac_core_model.py` to repeat it. These runs are from before B's scales moved.
- **Moving B's scales.** The move saved 2% to 22% of the cycles of the four 32-core runs. The model puts the new times within 4.2% for the three runs split by columns, and 15% too fast for the other.
- **Prototype.** Eight lanes with the real MAC and the macro stand-ins matched the Python reference bit for bit, at 16 blocks per `clk`. Reusing a sum after 7 `clk` gave no wrong sums. After 6 `clk` all were wrong. The prototype had no engine or memory, and it is not in the repository. The model uses 8 `clk`, to leave room for one more register.
- **Not checked.** Nothing here has been through Synplify or ACE, so 600 MHz, the routing of activations to 8 lanes and the block RAM counts are open.

## Limits that remain

- **Layers with few columns.** With N = 128, 8 rows keep the MACs 17% busy, because each core has 4 columns for 16 slots. At 1024 × 64 × 1024, a split by rows would save 23% of the time, but the rule above does not choose it.
- **Short K.** DDR4 cannot take C fast enough. With 16 × 32768 × 512, DDR4 is full and the MACs are 43% busy. A tile of 64 columns fills its lines of C and reaches 58%, but it needs more buffers and slows the first tile of every job.
- **Short jobs.** A job starts only after the one before it ends. 8 × 2048 × 4096 keeps the MACs 66% busy. Loading the next job early would help.
- **GDDR6 latency.** 64 reads in flight per NAP cover about 77 `clk` at full speed. If the real latency is longer, the readers need more.

## Order of work

B's scales have moved. Each part that is left can be tested before the next one starts, and the first two also make sense with one MAC.

1. Give each core neighbouring rows or columns, and change the rule that chooses between them.
2. Pack C into 64-byte lines, starting from #16.
3. Add the lanes and steps, with the weight path as it is.
4. Give weights a read channel of their own, and deliver from both readers at once.

Parts 1 and 2 both change `engine.x` and the simulated memories, so one owner should do them in turn. The block RAM and timing questions need only a lane, so a synthesis run of 8 lanes can start as soon as ACE is available, next to parts 1 and 2.
