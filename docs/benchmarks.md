# Benchmarks

This page covers the script and command for each family of figures, and the note on the community table's flash-attention column. The records were measured on mlx 0.32.0, except the mlx 0.32.5 runs of 2026-12-11 (set out below), the mlx 0.32.4 rows (taken with a measurement-only override) and the packed dK/dV records, which store no mlx version.

## Reproducing the numbers

Each family of figures in the README and on the other pages has a script, and the commands below show how to run it. They run on the GPU, take real wall-clock time, and print the artifacts they measured. Point `--out` at a new directory if you do not want to overwrite the records kept in the repository:

```bash
python scripts/bench_loss_layer.py        # the loss-layer memory and forward-time table
python scripts/bench_attention_op.py      # the single-op flash vs stock memory + timing
python scripts/bench_attention_marginal.py --mode causal packed  # the attention memory tables (reproduces the 0.32.0 rows on an mlx 0.32.0 install)
# the training-step pairs (fused loss vs stock loss, flash attention on both). One run writes both arms
# for every length: train_step_<model>_seq<N>_attn-flash_ours.json and ..._stock.json
python scripts/bench_train_step.py --model mlx-community/Qwen3-8B-4bit --seq-len 2048 8192 10240 12288 \
    --attention flash --impl kernel --compute-dtype bfloat16 --grad-checkpoint --out _artifacts/train_step_qwen3
python scripts/bench_train_step.py --model mlx-community/Llama-3.2-3B-Instruct-4bit --seq-len 2048 8192 \
    --attention flash --impl kernel --compute-dtype bfloat16 --grad-checkpoint --out _artifacts/train_step_llama3b
# the packed dK/dV block-skip ratios (6.2x / 8.3x): one invocation per layout and length
python scripts/bench_packed_dkv.py --n 4096 --layout alpaca --out _artifacts/packed_dkv
python scripts/bench_packed_dkv.py --n 8192 --layout alpaca --out _artifacts/packed_dkv
# the planner's flash-fit anchors and refit (per-loss-arm fit over the committed manifest)
python scripts/fit_calibration.py --manifest _artifacts/calib_050/refit_manifest.json --dry-run
# the packing table (3.00x / 2.95x), both models: prep the dataset once per model, then run each
# arm (30 timed steps per arm, the script default). Each run writes one file, named
# packed_train_<model>_pack4096_<arm>.json, into the --out directory
python scripts/prep_alpaca.py --model mlx-community/Qwen3-8B-4bit \
    --out _artifacts/packed_bench/alpaca_qwen3.jsonl --batch-size 1 --pack-len 4096 --max-samples 4000 --seed 42
python scripts/bench_packed_training.py --model mlx-community/Qwen3-8B-4bit \
    --data _artifacts/packed_bench/alpaca_qwen3.jsonl --arm stock --pack-len 4096 --batch-size 1 \
    --grad-checkpoint --compute-dtype bfloat16 --out _artifacts/packed_bench_050
python scripts/bench_packed_training.py --model mlx-community/Qwen3-8B-4bit \
    --data _artifacts/packed_bench/alpaca_qwen3.jsonl --arm packed --pack-len 4096 --batch-size 1 \
    --grad-checkpoint --compute-dtype bfloat16 --out _artifacts/packed_bench_050
python scripts/prep_alpaca.py --model mlx-community/Llama-3.2-3B-Instruct-4bit \
    --out _artifacts/packed_bench/alpaca_llama32.jsonl --batch-size 1 --pack-len 4096 --max-samples 4000 --seed 42
python scripts/bench_packed_training.py --model mlx-community/Llama-3.2-3B-Instruct-4bit \
    --data _artifacts/packed_bench/alpaca_llama32.jsonl --arm stock --pack-len 4096 --batch-size 1 \
    --grad-checkpoint --compute-dtype bfloat16 --out _artifacts/packed_bench_050
python scripts/bench_packed_training.py --model mlx-community/Llama-3.2-3B-Instruct-4bit \
    --data _artifacts/packed_bench/alpaca_llama32.jsonl --arm packed --pack-len 4096 --batch-size 1 \
    --grad-checkpoint --compute-dtype bfloat16 --out _artifacts/packed_bench_050
```

## Measured on mlx 0.32.5

These runs were made on 2026-12-11 with mlx 0.32.5 and mlx-lm 0.31.3, on a MacBook Pro with an Apple M1 Max and 32 GB (macOS 27.2.1), with the package at commit 13e5efb. Each row is one run of one arm. The model is Qwen3-8B-4bit with LoRA rank 8. Peaks are each record's `total_peak_gb`, in GiB. Speeds are the median over the timed steps: `tokens_per_sec_median` for the first table and `real_tps_median` (real, unpadded tokens per second) for the second.

Every record behind these tables, with the scripts that wrote them, is in [`evidence/mlx-0.32.5-run-records/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.5-run-records). To rerun them, see [its reproduce section](https://github.com/IonDen/mlx-train-perf/blob/main/evidence/mlx-0.32.5-run-records/README.md#reproduce).

Unpacked training at 8,192 tokens, batch 1, gradient checkpointing, 7 steps per arm (records: [`attention-pair-2026-12-11/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.5-run-records/attention-pair-2026-12-11)):

| arm | attention | loss | tokens per second | peak |
|---|---|---|---|---|
| `q8-f-8192` | flash | fused | 82.73 | 11.14 |
| `q8-s-8192` | stock | fused | 99.46 | 11.14 |
| `q8-s-8192-sce` | stock | mlx-lm's stock loss | 105.05 | 13.30 |

Unpacked training at 8,192 tokens ran about 15 to 17% slower with flash attention than with stock attention, at about the same peak. On mlx 0.32.5 the gap is about 17% (82.73 for flash against 99.46 for stock attention, both 11.14 GiB). On mlx 0.32.4 (2026-12-04, mlx-lm 0.31.3, the same Mac, package at commit 3d467cc) the same pair read 83.32 for flash and 98.17 for stock attention, about 15%, with peaks of 12.75 and 12.71 GiB. The 0.32.4 flash run recorded less free memory than expected (other programs were running), which can slow a run. Those two records are in [`evidence/mlx-0.32.4-run-records/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.4-run-records); the version check was lifted for those runs, and this release does not admit 0.32.4. Both pairs are one run per arm. What makes flash slower was not measured, and the two pairs also differ in mlx version, date and package commit. The fused loss against mlx-lm's stock loss, both on stock attention, was about 5% slower in the one 0.32.5 run (99.46 against 105.05) and peaked 2.16 GiB lower.

Packing on an Alpaca sample, batch 1 for the packed rows. The two `a-fit` arms are 2-step probes that look for the largest unpacked batch that fits, so their speed cells are blank (records: [`packing-2026-12-11/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.5-run-records/packing-2026-12-11)):

| arm | what it ran | real tokens per second | peak |
|---|---|---|---|
| `c-8192` | packed rows of 8,192, flash attention, fused loss | 123.2 | 11.14 |
| `c-4096` † | packed rows of 4,096, flash attention, fused loss | 120.6 | 8.42 |
| `a-best` | unpacked, batch 16 (the larger of the two batch sizes tried, 8 and 16), up to 2,048 tokens, stock attention, stock loss | 115.4 | 8.18 |
| `a-b4` | unpacked, batch 4, up to 2,048 tokens, stock loss | 101.8 | 6.49 |
| `b-4096` † | packed rows of 4,096, dense mask, fused loss | 101.8 | 10.46 |
| `b-6144` | packed rows of 6,144, dense mask, fused loss | 93.0 | 15.48 |
| `a-fit-8` | unpacked, batch 8, up to 2,048 tokens, stock loss | —[^fit] | 10.05 |
| `a-fit-16` † | unpacked, batch 16, up to 2,048 tokens, stock loss | —[^fit] | 14.36 |
| `b-8192` | packed rows of 8,192, dense mask, fused loss | none | none |

† The record carries a memory warning: when the run started, the Mac had less free memory than expected (other programs were running), which can slow a run. The figures are the run's own.

The packed 8,192-token row (`c-8192`: packed, flash attention, fused loss) ran about 7% faster than the best unpacked arm (`a-best`: batch 16, stock attention, stock loss), 123.2 against 115.4. The two rows differ in packing, attention and loss, so the gap does not show which change helped, and it is too small to call a lead in one run per arm. The `b-8192` arm was stopped by the memory watchdog when the memory the watchdog counts (active plus cache) reached 21.88 GiB, over its 20.99 GiB ceiling on a 32 GB Mac, so it has no speed or peak.

[^fit]: A fit probe: no throughput claim.

## The community table's flash-attention column

The "Attn flash 2x ratio" column is how the flash forward+backward peak grows per sequence
doubling. The O(N) target is about 2×. On the reference machine the largest measured pair
(4096→8192) reads 3.06× rather than 2×. The marginal benchmark on the [flash-attention page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/flash-attention.md)
agrees with that record at 2,048 and 4,096 tokens but reads 2.53× for the same attention op
at 8,192 (0.596 against 0.721 GiB); no published run isolates the cause of the difference.
