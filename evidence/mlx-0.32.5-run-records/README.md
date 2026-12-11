# mlx 0.32.5 run records

This folder holds the result files behind the project's mlx 0.32.5 training-run figures, and the exact harness scripts that wrote them. All runs fine-tune Qwen3-8B-4bit with LoRA on one Apple M1 Max MacBook Pro with 32 GB of memory, on 2026-12-11.

## What is here

- Two run sets, one folder each. An arm is one configuration that was run. Each set holds every arm that ran for its comparison, not only the files a figure comes from.
- Each arm has three files: `<arm>.json` (the result), `<arm>.provenance.json` (versions, hardware, start time, library commit) and `<arm>.mem.json` (the highest memory readings from samples taken during the run).
- `harness/`: the scripts that ran the arms, and the two arm tables the launch read (`n67_arms_pair_0325.tsv` and `n87_arms_pack_0325.tsv`, one row per arm).
- `MANIFEST.json`: one row per file with its SHA-256 hash. Each result file's row also gives its session id, mlx version, script fingerprint and library fingerprint.

The file names are the harness's own. Nothing was renamed.

Local folder paths were taken out of the files: the repository's parent folder prefix became `<workspace>/` and the home folder prefix became `<home>/`, with no other byte changed, and each changed file's manifest row says `"transform": "path-scrub-v1"` and keeps the original file's hash in `source_sha256`. A second step, `path-scrub-v2`, then cut the packing records' `data` field down to the data file's name (`alpaca_qwen3.jsonl`; the record's `dataset_sha` still identifies the data), made the summaries name files by file name only, reworded the packing summary's run-log line so it no longer names the log file, and gave the summaries plain titles; a row whose file went through both steps lists both, in order. Every other file is byte for byte (`"transform": null`). The files in `harness/` are byte copies of the scripts as they ran, comments included.

Not published: run logs, exit codes and durations, the memory guard's reports, the wired-memory samples (`*.wired.json`, system-wide wired pages), the launcher settings (`launch.json`), session-id and commit-log files, `summary.json`, a shorter copy of the pair summary, the training data file, the summary scripts and the shell launch scripts; no figure is taken from any of them.

## The run sets

| In the record | Added afterwards |
|---|---|
| `attention-pair-2026-12-11/`: flash attention with the fused loss (`q8-f-8192`), stock attention with the fused loss (`q8-s-8192`, `"stock": false`) and stock attention with mlx-lm's own loss (`q8-s-8192-sce`, `"stock": true`), 8,192 tokens, 7 steps each, one session, run in that order. Script fingerprint `628a8fba8fcc716d`. Also here: `pair-summary.md`. Environment: mlx 0.32.5, mlx-lm 0.31.3, an M1 Max MacBook Pro 32 GB, macOS 27.2.1, 2026-12-11, package at commit 13e5efb, one run per arm. | `pair-summary.md` prints tokens divided by the median step time, so for the two stock-attention arms it shows 100.218 (`q8-s-8192`) and 105.075 (`q8-s-8192-sce`) tokens per second. The figures the project quotes are the records' own `tokens_per_sec_median`: 82.729 (`q8-f-8192`), 99.46 (`q8-s-8192`) and 105.049 (`q8-s-8192-sce`). |
| `packing-2026-12-11/`: plain batches (`a-b4`, and `a-best` at batch 16, the batch chosen from the `a-fit-8` and `a-fit-16` probes), packed rows with dense attention (`b-4096`, `b-6144`, `b-8192`) and packed rows with packed flash attention (`c-4096`, `c-8192`). Script fingerprint `f37f8f6332d267f9`. Environment: mlx 0.32.5, mlx-lm 0.31.3, an M1 Max MacBook Pro 32 GB, macOS 27.2.1, 2026-12-11, package at commit 13e5efb, one run per arm. `b-8192` was stopped by the memory watchdog at 21.88 GiB on a 32 GB Mac (`aborted_memory_ceiling`), so it has no speed figure; its file and `b-8192.breach.json` hold the reading at the stop. That reading, 21.88 GiB, is active plus cache memory (the record names it `observed_active_gb`); the watchdog's ceiling, set at the arm's start, was 20.99 GiB (`ceiling_gb`). `a-fit-16`, `b-4096` and `c-4096` recorded a memory warning (less free memory than expected). Also here: `summary.md`. | `summary.md` lists `a-fit-24`, `a-fit-32` and `a-best-ctl` as `off`: they did not run and have no files. Its guard column is empty. It prints two speed columns, `tok/s` and `median tok/s`; the figures the project quotes are the records' own `real_tps_median`. |

## Which scripts match

A script fingerprint is the first 16 hex digits of a SHA-256 hash. For the `q8-*` arms it covers `n67_arm.py` alone. For the packing arms it covers five files read in this order: `n87_arm.py`, `n87_worker.py`, `n87_model.py`, `n87_data.py`, `n67_arm.py`.

Both sets reproduce their records' script fingerprint from the files in `harness/`. To check, from this folder:

```sh
shasum -a 256 harness/n67_arm.py | cut -c1-16
cat harness/n87_arm.py harness/n87_worker.py harness/n87_model.py harness/n87_data.py harness/n67_arm.py | shasum -a 256 | cut -c1-16
```

The first prints `628a8fba8fcc716d` and the second `f37f8f6332d267f9`.

`harness/n87_const.py` holds one constant the packing scripts import. It is not part of the fingerprint. The harness bytes here differ from those in the mlx 0.32.4 folder; each folder's manifest gives the fingerprints (`script_sha`).

## Library code

Each provenance file names the library commit it ran from (13e5efb) and says the checkout was clean (`"dirty": false`). Each result file's `code_sha` is a hash of the library files on the measured path. The manifest lists those files (`code_deps`) and the commit (`code_commit`), so the fingerprint can be rebuilt from the repository's history.

The records' `verification_gate_bypassed: true` and `allow_unverified_mlx: true` fields, and the summaries' label "measured on unverified mlx 0.32.5 (verification gate bypassed for measurement)", mean only that these runs started before this release added mlx 0.32.5 to its supported versions; they ran at commit 13e5efb.

## Reproduce

These commands re-run both sets from the files in `harness/`, on a Mac with at least 32 GB of memory and `uv` installed. Each arm loads Qwen3-8B-4bit from the Hugging Face cache (or downloads it), and the whole run takes about 2 hours. Run them from the root of a clone of this repository, in `zsh` or `bash`:

```sh
R=$PWD                                   # the repository root
H=$R/evidence/mlx-0.32.5-run-records/harness
W=$HOME/mlx-train-perf-rerun             # an empty folder outside the repository
run() { env PYTHONPATH="$R/src" uv run --isolated --no-project --python 3.13 \
  --with mlx==0.32.5 --with mlx-metal==0.32.5 --with mlx-lm==0.31.3 \
  --with transformers==5.12.1 --with mlx-guard==0.3.0 python -s -B "$@"; }

# n87_arm.py loads n67_arm.py from a sibling folder; read that folder's name from the script
N67=$(sed -n 's|^N67_DIR = HERE.parent / "\(.*\)"$|\1|p' "$H/n87_arm.py")
mkdir -p "$W/pair/arms" "$W/pack/run/arms" "$W/$N67"
cp "$H"/n87_*.py "$H/n87_arms_pack_0325.tsv" "$W/pack/"
cp "$H/n67_arm.py" "$W/$N67/"
uuidgen | tr -d - | tr 'A-Z' 'a-z' > "$W/pair/session_id"
uuidgen | tr -d - | tr 'A-Z' 'a-z' > "$W/pack/run/session_id"
```

The packing arms read `alpaca_qwen3.jsonl` from the folder that holds their session file, and refuse a file whose SHA-256 does not start with `33bb99a03c3b83c2`. Make it with the repository's own script:

```sh
env PYTHONPATH="$R/src" uv run --isolated --no-project --python 3.13 \
  --with mlx==0.32.5 --with mlx-metal==0.32.5 --with mlx-lm==0.31.3 --with transformers==5.12.1 \
  --with pyarrow python -s -B "$R/scripts/prep_alpaca.py" --model mlx-community/Qwen3-8B-4bit \
  --out "$W/pack/run/alpaca_qwen3.jsonl" --batch-size 1 --pack-len 4096 --max-samples 4000 --seed 42
```

The attention pair, one arm at a time, in the table's order:

```sh
for arm in q8-f-8192 q8-s-8192 q8-s-8192-sce; do
  run "$H/n67_arm.py" --arm "$arm" --mlx 0.32.5 --session-file "$W/pair/session_id" \
    --out-dir "$W/pair/arms" --arms-file "$H/n67_arms_pair_0325.tsv"
done
```

The packing set, in the table's order (`a-best` reads the `a-fit-8` and `a-fit-16` results, and `b-8192` is expected to stop at the memory watchdog):

```sh
cd "$W/pack"
for arm in a-b4 c-4096 b-4096 c-8192 a-fit-8 a-fit-16 a-best b-6144 b-8192; do
  run n87_arm.py --arm "$arm" --mlx 0.32.5 --session-file run/session_id \
    --out-dir run/arms --arms-file n87_arms_pack_0325.tsv
done
```

Each arm writes its three files into the `arms` folder. The runs here were also wrapped in `mlx-guard run --max-footprint 25GiB --`, which stops a run that grows past 25 GiB.
