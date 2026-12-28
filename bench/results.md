# VP815 simulation results

The clocked XLS engine ran in Verilator with cocotb. Each completed comparison checked all 24 result bits.

10 complete requests checked 904 outputs. 100 first-tile checks covered 50 named operations. Each sample used the full reduction length and stopped after the first tile.

## TC32 memory routing

All 32 behavioral cores ran concurrently. Weight reads used 64 GDDR6 NAPs. One 512-bit DDR4 Direct Connect master handled activations, scales and FP24 writes. These separate tests use synthetic tiles and randomized memory stalls.

| Mode | Per-core M × N × K | Active weight readers | FP24 outputs checked | DDR4 read beats |
|---|---|---:|---:|---:|
| Prefill | 3 × 3 × 97 | 64 | 288 | 1536 |
| Decode | 1 × 4 × 128 | 64 | 128 | 416 |

## Complete requests on one clocked engine

| Operator | M × N × K | Stalls | Cycles | MACs/cycle | Read bytes | Write bus bytes |
|---|---|---|---:|---:|---:|---:|
| tail | 3 × 11 × 97 | False | 1050 | 3.05 | 8448 | 1120 |
| tail | 3 × 11 × 97 | True | 1240 | 2.58 | 8448 | 1120 |
| scale_boundary | 1 × 3 × 1057 | False | 645 | 4.92 | 5760 | 96 |
| scale_boundary | 1 × 3 × 1057 | True | 741 | 4.28 | 5760 | 96 |
| linear.state_read | 2 × 128 × 128 | False | 7969 | 4.11 | 61440 | 8704 |
| linear.state_read | 2 × 128 × 128 | True | 9445 | 3.47 | 61440 | 8704 |
| linear.state_read | 1 × 128 × 128 | False | 3859 | 4.25 | 28704 | 4352 |
| linear.state_read | 1 × 128 × 128 | True | 4494 | 3.65 | 28704 | 4352 |
| indexer.weights_proj | 1 × 32 × 4096 | False | 25045 | 5.23 | 202752 | 1088 |
| indexer.weights_proj | 1 × 32 × 4096 | True | 27298 | 4.80 | 202752 | 1088 |

## Concurrent AXI masters

Each point is one deterministic simulation of linear.state_read with independent memory banks. Cycles cover command acceptance through the final write response on the slowest port. Stalled runs randomly delay each available handshake with probability 0.35. The runs exclude contention in the shared NoC and physical GDDR6 timings.

| Mode | M × N × K | Ports | Stalls | Cycles | MACs/cycle |
|---|---|---:|---|---:|---:|
| Prefill | 4 × 128 × 128 | 1 | False | 15805 | 4.15 |
| Prefill | 4 × 128 × 128 | 1 | True | 18529 | 3.54 |
| Prefill | 4 × 128 × 128 | 2 | False | 7969 | 8.22 |
| Prefill | 4 × 128 × 128 | 2 | True | 9445 | 6.94 |
| Prefill | 4 × 128 × 128 | 4 | False | 4369 | 15.00 |
| Prefill | 4 × 128 × 128 | 4 | True | 5510 | 11.89 |
| Decode | 1 × 128 × 128 | 1 | False | 3859 | 4.25 |
| Decode | 1 × 128 × 128 | 1 | True | 4494 | 3.65 |
| Decode | 1 × 128 × 128 | 2 | False | 1931 | 8.48 |
| Decode | 1 × 128 × 128 | 2 | True | 2250 | 7.28 |
| Decode | 1 × 128 × 128 | 4 | False | 967 | 16.94 |
| Decode | 1 × 128 × 128 | 4 | True | 1160 | 14.12 |

Each engine processes one 32-element block at a time, with one AXI transaction outstanding. Dependent blocks wait for FP24 feedback. Each FP24 output uses one or two 32-byte write beats with byte enables. The results do not establish device utilization, achievable clock rate, or vendor primitive equivalence.
