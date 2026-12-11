# Packing runs: summary

Arm table: n87_arms_pack_0325.tsv (mlx 0.32.5).
Run log (not published): the 2026-12-11 launch log (floor skips read from this folder's part).
Gate release: no release record.
12,288 fused-loss saving (input): 1.046 GiB.
Best batch from the probes: 16.

| arm | status | tok/s | median tok/s | total peak GiB | active+cache max GiB | guard footprint GiB | batch/pack | warm-step walls s | ceiling-limited | label | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a-b4 | ok | 104.4 | 101.8 | 6.493 | 7.228 | - | B=4 | 10.06, 5.202, 2.152, 3.156, 4.133, 7.179, 1.198 | no | measured on unverified mlx 0.32.5 (verification gate bypassed for measurement; library kernels: none) | - |
| c-4096 | ok | 120.5 | 120.6 | 8.416 | 9.594 | - | pack 4096 | 34.93, 33.62 | no | measured on unverified mlx 0.32.5 (verification gate bypassed for measurement; library kernels: fused_ce, packed_flash) | - |
| b-4096 | ok | 101.6 | 101.8 | 10.46 | 12.22 | - | pack 4096 | 41.87, 39.78 | no | measured on unverified mlx 0.32.5 (verification gate bypassed for measurement; library kernels: fused_ce) | - |
| c-8192 | ok | 123.2 | 123.2 | 11.14 | 12.78 | - | pack 8192 | 67.17, 65.7 | no | measured on unverified mlx 0.32.5 (verification gate bypassed for measurement; library kernels: fused_ce, packed_flash) | - |
| a-fit-8 | ok | 92.7 | 92.7 | 10.05 | 10.69 | - | B=8 |  | no | measured on unverified mlx 0.32.5 (verification gate bypassed for measurement; library kernels: none) | - |
| a-fit-16 | ok | 83.43 | 83.43 | 14.36 | 15.88 | - | B=16 |  | no | measured on unverified mlx 0.32.5 (verification gate bypassed for measurement; library kernels: none) | - |
| a-fit-24 | off | - | - | - | - | - | B=24 | - | no | - | - |
| a-fit-32 | off | - | - | - | - | - | B=32 | - | no | - | - |
| a-best | ok | 112.9 | 115.4 | 8.179 | 8.973 | - | B=16 | 19.9, 11.95, 8.104, 15.88, 23.87 | no | measured on unverified mlx 0.32.5 (verification gate bypassed for measurement; library kernels: none) | - |
| a-best-ctl | off | - | - | - | - | - | B=best | - | no | - | - |
| b-6144 | ok | 92.98 | 93 | 15.48 | 17.35 | - | pack 6144 | 66.84, 65.52 | no | measured on unverified mlx 0.32.5 (verification gate bypassed for measurement; library kernels: fused_ce) | - |
| b-8192 | stopped by our memory watchdog at 21.88 GiB (ceiling 20.99 GiB) | - | - | - | 21.8821 (active+cache at breach) | - | pack 8192 | - | yes | - | - |

## b-vs-c loss cross-check (parity pin 2e-2)

- 4096: max |dloss| 0.005518 over 22 steps: within
- 8192: not available (needs both b-8192 and c-8192 ok)

## Decision

**Line 2: (c) within about 10 to 20% of the better of (a)-best and (b): no feature leads; a compatibility release**

Numbers: a_star 112.9, b_star 101.6, c_star 123.2, T(c-4096) 120.5, T(b-4096) 101.6, T(c-8192) 123.2, T(a-best) 112.9, T(b-6144) 92.98.
- Line 1: does not hold; {"c_star_over_a_star": 0.091338787, "per_length": {"4096": 0.18521152, "8192": "(b) aborted: (c) ahead", "6144": 0.325209448}}
- Line 2: holds; {"rel": 0.091338787, "b_star": 101.64445374654548}
- Line 3: does not hold; {"rel_c4096_b4096": 0.18521152, "saving_12288_gib": 1.046}
- c*/max(a*, b*) - 1 = 9.1%

(a) differs from (c) in batching, attention, loss and dtype together (the user-level comparison); (b) and (c) differ only in attention.

## Re-measure list

- b-8192: ceiling-limited: watchdog memory-ceiling abort; no release record; ceiling 20.9917 GiB
