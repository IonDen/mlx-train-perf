# Packing runs: summary

Gate release: gate reading 23.683 GiB at launch (bar 21.5), load 1.46 0.96 1.39 (gate_release_n87_20261124T001539.json, 2026-11-24T00:15:39+0100).
12,288 fused-loss saving (input): 1.046 GiB.
Best batch from the probes: 16.

| arm | status | tok/s | median tok/s | total peak GiB | active+cache max GiB | guard footprint GiB | batch/pack | warm-step walls s | ceiling-limited | label | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a-b4 | ok | 104.3 | 101.9 | 6.544 | 7.416 | - | B=4 | 10.71, 5.081, 2.163, 3.12, 4.096, 7.074, 1.168 | no | measured on unverified mlx 0.32.4 (verification gate bypassed for measurement; library kernels: none) | - |
| c-4096 | ok | 121.1 | 121.2 | 8.643 | 9.768 | - | pack 4096 | 34.86, 33.44 | no | measured on unverified mlx 0.32.4 (verification gate bypassed for measurement; library kernels: fused_ce, packed_flash) | - |
| b-4096 | ok | 101.8 | 101.8 | 11.19 | 12.62 | - | pack 4096 | 42.03, 39.81 | no | measured on unverified mlx 0.32.4 (verification gate bypassed for measurement; library kernels: fused_ce) | - |
| c-8192 | ok | 123.1 | 123.1 | 12.75 | 13.89 | - | pack 8192 | 67.28, 65.72 | no | measured on unverified mlx 0.32.4 (verification gate bypassed for measurement; library kernels: fused_ce, packed_flash) | - |
| a-fit-8 | ok | 90.75 | 90.75 | 10.52 | 11 | - | B=8 |  | no | measured on unverified mlx 0.32.4 (verification gate bypassed for measurement; library kernels: none) | - |
| a-fit-16 | ok | 83.19 | 83.19 | 15.63 | 16.19 | - | B=16 |  | no | measured on unverified mlx 0.32.4 (verification gate bypassed for measurement; library kernels: none) | - |
| a-fit-24 | skipped: gate (a-fit-16<=15.4 false) | - | - | - | - | - | B=24 | - | no | - | - |
| a-fit-32 | skipped: gate (a-fit-16<=12.6 false) | - | - | - | - | - | B=32 | - | no | - | - |
| a-best | ok | 112.9 | 115.2 | 8.337 | 9.478 | - | B=16 | 19.93, 11.93, 8, 15.85, 24.48 | no | measured on unverified mlx 0.32.4 (verification gate bypassed for measurement; library kernels: none) | - |
| a-best-ctl | off | - | - | - | - | - | B=best | - | no | - | - |
| b-8192 | watchdog abort (aborted_memory_ceiling) | - | - | - | 24.0674 (active+cache at breach) | - | pack 8192 | - | yes | - | - |
| b-6144 | ok | 92.92 | 93.31 | 17.17 | 19.09 | - | pack 6144 | 67.97, 66.03 | no | measured on unverified mlx 0.32.4 (verification gate bypassed for measurement; library kernels: fused_ce) | - |

## b-vs-c loss cross-check (parity pin 2e-2)

- 4096: max |dloss| 0.005518 over 22 steps: within
- 8192: not available (needs both b-8192 and c-8192 ok)

## Decision

**Line 2: (c) within about 10 to 20% of the better of (a)-best and (b): no feature leads; a compatibility release**

Numbers: a_star 112.9, b_star 101.8, c_star 123.1, T(c-4096) 121.1, T(b-4096) 101.8, T(c-8192) 123.1, T(a-best) 112.9, T(b-6144) 92.92.
- Line 1: does not hold; {"c_star_over_a_star": 0.090210988, "per_length": {"4096": 0.190110674, "8192": "(b) aborted: (c) ahead", "6144": 0.32446669}}
- Line 2: holds; {"rel": 0.090210988, "b_star": 101.78078379686895}
- Line 3: does not hold; {"rel_c4096_b4096": 0.190110674, "saving_12288_gib": 1.046}
- c*/max(a*, b*) - 1 = 9.0%

(a) differs from (c) in batching, attention, loss and dtype together (the user-level comparison); (b) and (c) differ only in attention.

## Re-measure list

- b-8192: ceiling-limited: watchdog memory-ceiling abort; gate reading 23.683 GiB at launch (bar 21.5), load 1.46 0.96 1.39 (gate_release_n87_20261124T001539.json, 2026-11-24T00:15:39+0100); ceiling 20.6725 GiB; watchdog abort; b-6144 run in its place
