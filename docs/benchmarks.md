# Benchmarks

This page covers the script and command for each family of figures, and the note on the community table's flash-attention column. The records were measured on mlx 0.32.0, the version this release pins, except the mlx 0.32.4 attention rows (taken with a measurement-only override) and the packed dK/dV records, which store no mlx version.

## Reproducing the numbers

Each family of figures in the README and on the other pages has a script, and the commands below show how to run it. They run on the GPU, take real wall-clock time, and print the artifacts they measured. Point `--out` at a new directory if you do not want to overwrite the records kept in the repository:

```bash
python scripts/bench_loss_layer.py        # the loss-layer memory and forward-time table
python scripts/bench_attention_op.py      # the single-op flash vs stock memory + timing
python scripts/bench_attention_marginal.py --mode causal packed  # the attention memory tables (reproduces the 0.32.0 rows on the pinned install)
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

## The community table's flash-attention column

The "Attn flash 2x ratio" column is how the flash forward+backward peak grows per sequence
doubling. The O(N) target is about 2×. On the reference machine the largest measured pair
(4096→8192) reads 3.06× rather than 2×. The marginal benchmark on the [flash-attention page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/flash-attention.md)
agrees with that record at 2,048 and 4,096 tokens but reads 2.53× for the same attention op
at 8,192 (0.596 against 0.721 GiB); no published run isolates the cause of the difference.
