# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.10.3] - 2026-12-24

A bug-fix release. Upgrade if you train with dropout, or draw other random numbers from MLX
while you train.

### Fixed
- Training through the fused loss could reuse the same random numbers at later steps, with no
  error, so dropout dropped the same entries again. The loss measures the GPU's speed the first
  time it sees a new batch size group: up to 512 tokens in a batch, up to 1,024, up to 2,048,
  and so on. That measurement reset MLX's random state. A compiled training step that took the
  measurement reset it every time it ran.
  - Affected: 0.1.0 to 0.10.2, when training draws random numbers from MLX after the first
    loss call. Dropout above 0 is the usual case. How many steps repeat depends on your batch
    sizes and your training loop. The reset also replaced the seed you set, so runs with
    different seeds drew the same numbers after that call.
  - Not affected: loss values and gradients for the same inputs. Training that draws no random
    numbers, such as mlx-lm's `train()` with dropout 0. `impl="chunked"`.
  - What to do: upgrade. If you trained with dropout and the result matters to you, train it
    again. We did not measure how much the repeats cost. If you train Qwen 3.5 GatedDelta, a
    plain upgrade can move mlx to a version where that training is refused, so use
    `pip install -U "mlx-train-perf[mlx-lm]" "mlx==0.32.0" "mlx-lm==0.31.3"`. If you cannot
    upgrade yet, `make_loss_fn(model, impl="chunked")` avoids the problem and uses more memory.
  - How we know: the code has reset the random state since 0.1.0. We reproduced the repeats with
    mlx 0.32.5 and mlx-lm 0.32.2 on a tiny model, with the Metal kernel replaced by the same math
    in plain MLX. A seeded run on 0.10.3 draws different numbers than on 0.10.2.
- With a vocabulary smaller than 8,192 entries, the fused loss could stop with
  `LaunchBudgetError` on a slow or busy GPU, or with a very large batch, because the time
  estimate counted 8,192 columns. It now counts the real vocabulary size, but at least 1,024
  and at most one tile of 8,192 columns.

## [0.10.2] - 2026-12-13

A security release: it raises the minimum transformers to 5.17.0. Upgrade if you installed
the `mlx-lm` extra and your transformers is older than 5.17.0.

### Upgrade notes
- `pip show transformers` shows your version. To upgrade:
  `pip install -U "mlx-train-perf[mlx-lm]"`
- For GatedDelta training, a plain upgrade can move mlx off 0.32.0, so use:
  `pip install -U "mlx-train-perf[mlx-lm]" "mlx==0.32.0" "mlx-lm==0.31.3"`
- To stay on huggingface-hub 1.x, add `"huggingface-hub<2"` to the command.
  That keeps transformers below 5.25.0; see Why.
- On 0.10.1 you can also upgrade transformers alone: `pip install -U transformers`. 0.10.0
  and older cap transformers below 5.13, so there upgrade this package.
- If your environment can take huggingface-hub 2.4 or newer, use transformers 5.25.0 or
  newer; a fresh install already gets it. The reason is under Why.
- Still load model folders only from people you trust.

### Changed
- The `mlx-lm` extra now needs `transformers>=5.17.0` (it was `>=5.0,!=5.13.0`). It also
  names `packaging>=20.0`, which the version check imports.
- `load_mlx_lm_model` in `mlx_train_perf.adapters.model_files` now refuses to load with a
  transformers older than 5.17.0, also when that version breaks the import of mlx-lm. The error
  prints the upgrade command. The check also catches installs that skip dependency checks.
  `mlx-train-perf contribute` and the benchmark runner use this loader. So does
  `examples/finetune_long_context.py`, but it imports mlx-lm first, so there an import error can
  still come before the check. A model loaded with `mlx_lm.load`, as in the README, is not
  checked; for those users the extra's new minimum does the work at install time.
- A CI job now tests transformers 5.17.0, the new minimum.

### Why
5.17.0 has the fixes for these transformers advisories:
- [GHSA-69w3-r845-3855](https://github.com/advisories/GHSA-69w3-r845-3855): the `Trainer`
  class can run code from a checkpoint file it loads. Fixed in 5.0.0rc3.
- [GHSA-29pf-2h5f-8g72](https://github.com/advisories/GHSA-29pf-2h5f-8g72): a field in a
  model's config makes `AutoModelForCausalLM` download and run code. Fixed in 5.3.0.
- [GHSA-fgcw-684q-jj6r](https://github.com/advisories/GHSA-fgcw-684q-jj6r): a model repo can
  run its own code while it loads, even when the caller said no. Fixed in 5.5.0.
- [GHSA-xrqw-3rrv-vx5w](https://github.com/advisories/GHSA-xrqw-3rrv-vx5w): saving can write
  files outside the save folder. Fixed in 5.10.0, which is yanked on PyPI, so 5.10.1 is the
  first release pip picks.
- [GHSA-x9r9-c232-4q39](https://github.com/advisories/GHSA-x9r9-c232-4q39): repo code is
  fetched before the user is asked whether to trust it. The advisory lists versions up to
  5.8.1, but releases up to 5.16.1 still have the old code. The fix, transformers PR 48620,
  first shipped in 5.17.0.

Other transformers advisories exist. As of 2026-12-12 we know of two that 5.17.0 does not
cover, both first fixed in 5.25.0:
- [GHSA-p9cj-vqc4-6qf6](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6): `transformers
  serve` loads any model a client names.
- [GHSA-fv5v-hfxp-5379](https://github.com/advisories/GHSA-fv5v-hfxp-5379): a checkpoint's
  index file can name files outside the model folder. The advisory names no fixed release.
  The fix, transformers PR 51138, first shipped in 5.25.0.

This release does not require 5.25.0, because that version needs huggingface-hub 2.4 or
newer, which would shut out environments that have to keep huggingface-hub below 2.

The loss, attention, packing and planner code did not change, and no published figure
changed.

## [0.10.1] - 2026-12-12

A compatibility release. The `mlx-lm` extra no longer caps transformers below 5.13; it leaves
out only 5.13.0. The install commands in our docs are the same.

### Upgrade notes
- If you train Qwen 3.5 with `enable_gated_delta_training`, the install line published with
  0.10.0 still works:
  `pip install "mlx-train-perf[mlx-lm]" "mlx==0.32.0" "mlx-lm==0.31.3"`
  In a new environment it installs this release, with transformers 5.27.1 and huggingface-hub
  2.x at the time of this release. An existing environment keeps its versions until you
  upgrade them. GatedDelta training stays verified on mlx 0.32.0 with mlx-lm 0.31.3 only.
- A fresh install of the `mlx-lm` extra gets transformers 5.27.1 at the time of this release.
  huggingface-hub goes from 1.x to 2.x, a major version, so check code that calls it directly.
  It uses `httpx2` in place of `httpx`, so install `httpx` yourself if your code imports it, and
  by default it trusts the certificates your Mac trusts, not a bundled list. `kernels`, a
  package that can download and load compiled code from the Hub, is installed too. A test
  checks that importing mlx-lm and loading a tokenizer does not import `kernels`.

### Changed
- The extra's transformers requirement is now `>=5.0,!=5.13.0`; it was `>=5.0,<5.13`. The cap
  existed because mlx-lm 0.31.3 fails at `import mlx_lm` on transformers 5.13.0. With mlx-lm
  0.31.3 on mlx 0.32.0 we ran `import mlx_lm` on all 50 stable transformers releases from
  5.0.0 to 5.27.1 that are on PyPI and not yanked; only 5.13.0 fails. With mlx-lm 0.32.2 on
  mlx 0.32.5, all 37 releases that mlx-lm supports (5.7.0 and later) import. The mlx-lm range
  did not change.
- When GatedDelta training refuses, or cannot import mlx-lm, its error message now ends with
  the full install command. The error for a model repo with its own `model_file` now says only
  that mlx-train-perf does not run that file.

### Added
- A daily CI job that tests the newest transformers with the newest supported mlx-lm, and with
  the GatedDelta pair (mlx 0.32.0, mlx-lm 0.31.3).

### Tested
- On transformers 5.27.1 with the GatedDelta pair (mlx 0.32.0, mlx-lm 0.31.3, huggingface-hub
  2.7.0) we ran the test suite with the Metal tests and one short real-model training run
  (Qwen3.5-0.8B-4bit), without `allow_unverified_mlx=True`. The run checks that training works
  and measures nothing.

### Not changed
- The loss, flash attention, packing and planner code did not change. No benchmark was run
  again, and no published figure changed.

## [0.10.0] - 2026-12-11

A compatibility release. It adds mlx 0.32.5 and mlx-lm 0.32.2 to the versions this package
installs and runs with, makes the Qwen 3.5 GatedDelta check stricter, and makes one error
message clearer. It also carries the evidence and benchmark-script fixes listed below.

### Upgrade notes
- Check which mlx-lm you have. The `mlx-lm` extra now accepts mlx-lm 0.31.3, 0.32.2 and later
  0.32.x releases. It still excludes 0.32.0 and 0.32.1, and transformers must stay below
  5.13.
- If you train Qwen 3.5 with `enable_gated_delta_training`, stay on mlx 0.32.0 with mlx-lm
  0.31.3, the one pair that path is verified on:
  `pip install "mlx-train-perf[mlx-lm]" "mlx==0.32.0" "mlx-lm==0.31.3"`. Anywhere else the
  call raises `UnverifiedMlxError`. Passing `allow_unverified_mlx=True` lets it run and warns,
  both on an mlx version that is not verified and on mlx-lm code it mirrors that has changed
  (the warning names the changed code).
- If you pin mlx yourself, 0.32.0 and 0.32.5 are the versions this release accepts. 0.32.1 to
  0.32.4 are not.
- If you use the planner with stock attention on mlx 0.32.5, expect its calibration warning:
  the stock-attention term was calibrated on mlx 0.31.2 and 0.32.0 only.

### Changed
- The `mlx` requirement admits 0.32.0 and 0.32.5 and excludes 0.32.1 to 0.32.4. The fused
  loss, flash attention and sequence packing are verified on both. The planner runs on both,
  and its stock-attention estimate warns on 0.32.5, where it was not re-calibrated. Adding 0.32.5
  needed no change to the loss, attention or packing code.
- The `mlx-lm` extra admits mlx-lm 0.31.3 and 0.32.2, plus later 0.32.x releases that have not
  been checked here. A later release is checked when you use it, in these two places: the
  GatedDelta path compares its code, and the model loader refuses to continue if the mlx-lm
  function it relies on is missing.
- Qwen 3.5: the fused loss works on mlx-lm 0.31.3 and 0.32.2. mlx-lm 0.32 changed how Qwen 3.5
  normalizes queries and keys
  ([mlx-lm #1896](https://github.com/ml-explore/mlx-lm/pull/1896)). Qwen 3.5 training on
  mlx-lm 0.32.2 without the GatedDelta path follows that newer computation, and the fused loss
  matches mlx-lm's own loss on both versions. The opt-in GatedDelta path keeps mlx-lm 0.31.3's
  normalization of queries and keys.
- `enable_gated_delta_training` now also compares the mlx-lm code its Qwen 3.5 path copies
  with the code this release was verified against (mlx-lm 0.31.3). If it differs, the call
  raises `UnverifiedMlxError`; with `allow_unverified_mlx=True` it runs and warns, naming
  what changed. On mlx-lm 0.32.2 that code differs, so the call refuses without the opt-in.
- Loading a model whose `config.json` names a `model_file` is refused as before, whichever
  mlx-lm is installed, and nothing is loaded. If the mlx-lm function that finds the model
  directory is missing, the error now says which mlx-lm you have and asks for one inside the
  extra's range.

### Measured on mlx 0.32.5
The training-step and packing runs were repeated on mlx 0.32.5 with mlx-lm 0.31.3, on an
M1 Max with 32 GB, on 2026-12-11, with the package at commit 13e5efb. The
[benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325)
has the figures, and the
[evidence README](https://github.com/IonDen/mlx-train-perf/blob/main/evidence/mlx-0.32.5-run-records/README.md#reproduce)
has the commands to rerun them. This release does not change the loss, attention or packing
computation those runs used.

### Added
- Run records for the figures the README carried until 2026-11-13 are now in the repository.
  [`evidence/2026-07-run-records/`](https://github.com/IonDen/mlx-train-perf/blob/main/evidence/2026-07-run-records/README.md)
  holds seven sets of July 2026 runs (published 2026-11-14), and the READMEs of
  [`evidence/mlx-0.32.4-run-records/`](https://github.com/IonDen/mlx-train-perf/blob/main/evidence/mlx-0.32.4-run-records/README.md)
  and
  [`evidence/mlx-0.32.5-run-records/`](https://github.com/IonDen/mlx-train-perf/blob/main/evidence/mlx-0.32.5-run-records/README.md)
  cover the later runs. Each README says what is in the record files and what was added by
  hand afterwards: for the July sets, the chip and the run date.
- The withdrawn figures stay withdrawn. Some compare arms from two different sessions; the
  25.68 GiB step peaked above the 24.96 GiB wired limit its record shows, and above the 20 GiB
  wired cap the benchmark held; and the 23,040-token sweep point reports `ok` with a non-finite
  second loss. The July README lists each caveat.
- Some withdrawn figures still have no record: the 10,240-token limit, the "about 45x" ratio,
  the 0.186 s and 0.576 s timings, and the "about 3900x" ratio.

### Fixed
- A run of the train-step or packed-training benchmark whose recorded per-step loss
  (`loss_all`) holds NaN or infinity is now written with status `nonfinite_loss` instead of
  `ok`. The memory and timing fields are kept, and the record's `error` reads like
  `non-finite loss at loss_all[1]`, where the number is a zero-based position in the list.
  `scripts/bench_packed_training.py` exits 1 for such a run. `scripts/bench_train_step.py`
  reports that pair as `incomplete`, names the status, and leaves out its comparison. The
  context sweep counts the point as "does not fit", so its maximum is never read past the last
  point that trained cleanly. The community kit's full-tier train-step runs record the status,
  and the community table leaves them out. Like any status other than `ok`, the condition runs
  again on resume. Published records are unchanged: the 23,040-token sweep point described
  under Added keeps its `ok`.
- The memory-guard docstrings now explain the 28 GiB ceiling by its rule (physical memory
  minus 4 GiB, below physical RAM) and no longer cite a measured step peak. The
  `memory_ceiling_bytes` docstring also says a sustained over-allocation trips the watchdog
  while memory is still below physical RAM. No ceiling value changed.
- `scripts/bench_attention_op.py`, `scripts/bench_qwen35_training.py` and
  `scripts/bench_qwen35_convergence.py` now keep the `aborted_memory_ceiling` or
  `aborted_wall_budget` record when the memory watchdog fires. A result computed at the same
  moment (`ok`, or `refused` in the attention script) no longer replaces it, and neither does
  the convergence script's progress flush. The child still exits 70.
- A NaN or infinity in the loss is now written as `nonfinite_loss`, not `ok`, in two more
  scripts. `scripts/bench_qwen35_training.py` checks `loss_all`, keeps every measured field and
  adds an `error` like `non-finite loss at loss_all[1]`; the child exits 0 and the condition
  runs again on resume. `scripts/bench_qwen35_convergence.py` checks every recorded train and
  validation loss, keeps the full `train_info` and `val_info` history and adds an `error` like
  `non-finite loss at train_info[2]` or `non-finite loss at val_info[0]`; it exits 1.
- A worker that exits nonzero no longer leaves an `ok`, or an unreadable file, standing as a
  result. The library runner (used by `mlx-train-perf bench`, the context sweep, the community
  kit and `scripts/bench_packed_training.py`) and the recurrent-layer, attention and
  training grids record `error` / `WorkerCrashed` with the return code and the stderr tail
  instead. A record that is not `ok` is kept, and under mlx-guard an intervention is still
  recorded as `aborted_external_guard`. A condition that now counts as an error makes the
  bench command exit 1 and the packed-training script exit 1; the context sweep treats that
  length as not fitting.
- Not covered: a single benchmark condition run directly by hand keeps whatever it wrote
  beside its exit code. If the parent process dies between a worker's exit and its check, the
  `ok` stays on disk, and a run that resumes with the same session id and unchanged code (the
  context sweep and the community kit resume this way) reuses it.

### Documentation
- Corrected how the README describes MLX attention during training (under `mx.grad` or
  `value_and_grad`). On 0.32.0 the whole call falls back to unfused matrix operations. On
  0.32.4 the backward is lighter for causal calls (measured) and, per the MLX source, for
  calls with no mask (not measured), for supported head sizes and dtypes. A mask passed in as
  an array, such as the block-diagonal mask that packing builds, stays quadratic.

## [0.9.1] - 2026-10-24

A compatibility release. It pins mlx to the one version the kernels are verified on, moves the
optional mlx-guard extra to 0.3.0, warns when the planner runs on an mlx it was not calibrated
on, adds a committed attention memory benchmark, and closes a model-code exposure in the
model loaders. mlx 0.32.4 changed stock attention's backward memory behavior: the
flash-attention path is no longer the main reason to use this library, and the README now
leads with the fused loss, sequence packing, the Qwen 3.5 GatedDelta path and the planner.
The comparative attention figures from earlier releases were measured on mlx 0.32.0 and have
not been re-measured on 0.32.4; the 0.32.4 figures below come from the new benchmark.

### Added
- `scripts/bench_attention_marginal.py` measures the marginal peak memory of one attention
  forward plus backward at 1,024 to 8,192 tokens, for stock attention and the flash path,
  with a causal mask or a packed (block-diagonal) mask. It runs on whichever mlx is installed
  and keeps one set of artifacts per version. Run
  `python scripts/bench_attention_marginal.py --mode causal packed` reproduces the mlx 0.32.0
  figures on the pinned install. The mlx 0.32.4 rows are maintainer measurements: the
  package refuses its flash path on mlx 0.32.4, so all mlx 0.32.4 rows, stock and flash, were
  taken with the script's measurement-only override, running this repository's source in an
  mlx 0.32.4 environment. It is not a user option.
- The planner API (`estimate_peak`, `plan_fit`, `max_seq_len_for_budget`,
  `max_batch_for_budget`) emits a `CalibrationWarning` (`mlx_train_perf.errors`) when a
  stock-attention estimate runs on an mlx outside the versions its attention term was
  calibrated on, 0.31.2 and 0.32.0, and `mlx-train-perf plan` prints it. The estimate is
  returned unchanged. The warning names mlx 0.32.4 only when it is running on 0.32.4 or later.
- `ModelCodeRefusedError`, a new public error in `mlx_train_perf.errors`, raised when a model
  config names a Python file under `model_file` (see Fixed).

### Changed
- mlx is pinned exactly: `mlx==0.32.0`, replacing the earlier 0.32 range. The kernels' JIT contract
  is verified on mlx 0.31.2 and 0.32.0. mlx 0.32.4 is not verified yet, because it changed the
  numerical results of the Qwen 3.5 GatedDelta path.
- The `guard` extra pins `mlx-guard==0.3.0`, up from 0.2.0.
- The `mlx-lm` extra keeps mlx-lm below 0.32. Because of the mlx pin, this package cannot be
  installed next to mlx-lm 0.32.x, which requires mlx 0.32.2 or newer.
- The README no longer presents flash attention as the headline. On mlx 0.32.4 the memory
  advantage of the flash path is gone for causal attention at 8,192 tokens: one attention
  forward plus backward peaks at 0.682 GiB with stock attention and 0.596 GiB with the flash
  path (op level, causal). At 1,024 tokens stock attention still uses 4.6× more (0.270
  against 0.059 GiB). On mlx 0.32.0 the same stock call peaks at 12.532 GiB. The
  0.32.4 backward is lighter for causal attention only; the committed benchmark measured
  causal and packed masks, not attention with no mask. The context-length and training-step
  figures from earlier releases (7,936 against 23,040 tokens, 25.68 against 12.75 GiB) were
  measured on mlx 0.32.0 and apply to that version. The fused loss and sequence packing are
  unaffected.
  *Corrected 2026-11-13:* the 7,936 and 23,040 token ceilings and the 25.68 GiB
  stock-attention step peak are withdrawn; no record was published with the repository at
  the time. The 0.32.4 op-level figures above were taken with the benchmark's measurement-only
  override, since the package refuses mlx 0.32.4. The README gives the op-level attention
  records for both mlx versions and whole-step figures for the fused loss against the stock
  loss, and no whole-step figure for switching attention.
  *Updated 2026-11-14:* records for 7,936 tokens, 23,040 tokens, the 25.68 GiB peak and the
  12.75 GiB peak are now in `evidence/2026-07-run-records/`. The withdrawal stands: 7,936 and
  22,528 are where one two-step sweep stopped, not ceilings, and the 23,040 point has a
  non-finite loss. The 25.68 GiB step is above both memory figures in the 0.10.0 entry.
  *Corrected 2026-11-14:* this entry said the 0.32.4 backward is lighter "for causal attention
  only". Per the MLX source at 0.32.4, a call with no mask given as an array (causal, or no
  mask at all) runs MLX's single-kernel attention as a fused forward and a fused backward
  during training (under `mx.grad` or `value_and_grad`), for supported head sizes and dtypes.
  A mask passed in as an array (MLX also accepts the string "causal"), such as the
  block-diagonal mask that packing builds, falls back and stays quadratic. The forward also
  changed during training, so part of the 12.532 to 0.682 GiB drop may come from it; the
  split was not measured. The backward works in score tiles of up to 1,024 × 1,024 per head,
  so below 1,024 tokens a tile is the whole matrix. Attention with no mask was not measured.
- Flash attention keeps its memory advantage for packed batches. On both versions, stock
  attention with a packed mask peaks at 12.469 GiB at 8,192 tokens, because a block-diagonal
  mask reaches stock attention as a materialized `(N, N)` array and its backward stays
  quadratic. The flash path peaks at 0.596 GiB on mlx 0.32.0 and 0.659 GiB on 0.32.4 in the
  committed runs (about 19–21× less). The recorded dK/dV range count and tile are the same in
  both records, and the cause of the roughly 64 MiB difference is not identified.
- The README labels the loss-layer memory figure as measured on mlx 0.31.2,
  and states the packing figures with the mlx version, hardware and
  script they were measured with. It no longer states a token-count crossover between stock
  and flash attention, because no committed result backs one.
  *Corrected 2026-11-13:* that loss-layer figure, a memory reduction ratio the
  measurement does not support, is withdrawn; no record published with the repository shows
  it on mlx 0.31.2. The README gives the measured peaks from the mlx 0.32.0 benchmark record.

### Fixed
- A fresh install no longer resolves an mlx this package refuses.
- Security: mlx-lm 0.31.x executes the Python file that a model's `config.json` names under
  `model_file` when the model loads, with no opt-in. Before this release, mlx-train-perf
  reached that path through the benchmark worker (`mlx-train-perf contribute` and the bench
  runner, with user-named model ids), `examples/finetune_long_context.py`, and two
  smoke-test loaders. 0.9.1 refuses such a model with `ModelCodeRefusedError` before anything
  loads. The package's test gate checks that no code passes the mlx-lm 0.32 opt-in flags or
  calls `sharded_load` or `pipeline_load`, and the loaders refuse `model_file` configs.

### Credit
- The 0.32.4 change to stock attention is [ml-explore/mlx#4563](https://github.com/ml-explore/mlx/pull/4563),
  "Adding VJP for the scaled dot product attention.", by @tpegolotti.

## [0.9.0] - 2026-10-03

Adds `mlx_train_perf.memfit`, a memory-fit toolkit for any pipeline that runs in phases, and makes
`mlx_train_perf.machine` public. The LoRA planner now runs on the same core, with every number
unchanged. `machine` and `memfit` follow semantic versioning from this release: while the
project is below 1.0, a breaking change to either bumps the minor version and is listed under
Changed.

### Added
- `mlx_train_perf.memfit`: `MemoryModel` and `Phase` describe a pipeline as named byte terms,
  `estimate` and `fits` give the predicted peak and the phase that sets it, and
  `max_int_within_budget` finds the largest integer setting that fits a budget. Calibration
  files (`load_calibration_file`, `dump_calibration_file`) record what a set of coefficients
  measured and refuse to load for a different quantity. `fit_linear` fits coefficients from
  measurements and refuses rank-deficient, non-finite, non-positive or negative-coefficient
  inputs. `write_holdout_predictions` and `score_holdout` run a predict-then-measure check with
  an asymmetric band; predictions are written once and never overwritten. Import from
  `mlx_train_perf.memfit`; the names are not re-exported at the package root. A walkthrough is
  in `docs/memory-model.md`.
- `mlx_train_perf.machine` is now a documented public module. `detect_machine()` returns a
  `MachineInfo` with the chip, RAM, the GPU working set Metal recommends and the GPU
  architecture, and raises `MachineDetectionError` when either memory figure is missing.
  `evaluate_preflight` and `classify_memory_pressure` are available alongside it.
- A new `fit` extra (`pip install "mlx-train-perf[fit]"`) installs numpy for `fit_linear`.

### Changed
- `import mlx_train_perf`, `mlx_train_perf.memfit` and `mlx_train_perf.machine` no longer load
  MLX. The loss API at the package root loads on first use.
- The LoRA planner's calibration file moved to the memfit format. Every coefficient is
  unchanged, so planner output is the same.
- Community benchmark artifacts use schema 2: the machine block gains the recommended working
  set and the GPU architecture. Schema-1 files still aggregate.
- `evaluate_preflight` takes `ceiling_warning=` (a string or `None`) instead of `ceiling=`.
- `detect_machine` takes `device_info_reader=` instead of `ram_bytes_reader=`.
- `max_seq_len_for_budget(..., seq_ceiling=)` and `max_batch_for_budget(..., batch_ceiling=)`
  now raise `PlanInputError` (which is also a `memfit.MemfitInputError`) when that search
  limit is below 1. They used to return 1.
- The planner now refuses `batch < 1`, `seq_len < 1` and `lora_rank < 0` with
  `PlanInputError`. It used to return a number.

### Fixed
- The planner priced `lora_layers=-1`, mlx-lm's setting for every layer, as a negative adapter
  cost. It now counts every layer, and other negative values are refused.

## [0.8.0] - 2026-09-17

Benchmark runs can now put every condition worker under [mlx-guard](https://github.com/IonDen/mlx-guard),
an external supervisor that measures what macOS charges the process rather than what MLX
reports, owns the worker's process group, and stops it against a limit you set. It is opt-in,
and the in-process memory guard stays on in both modes.

### Added
- `run_conditions(..., guard=ExternalGuardConfig(...))` supervises each worker with an
  OS-accounted footprint limit, an optional wall-time limit, and a checkpoint acknowledgement
  timeout (`checkpoint_timeout_ms`, at most 60 s; size it to one full step, because the worker
  can only answer between steps). Install with `pip install "mlx-train-perf[guard]"`, which
  pins `mlx-guard==0.2.0` exactly. Nothing imports mlx-guard unless `guard=` is passed. The
  bench scripts and the CLI do not expose it yet.
- Workers answer a checkpoint request between repetitions or training steps by writing and
  syncing a `checkpointed_partial` artifact before they acknowledge. A failed checkpoint write
  is reported on stderr and never acknowledged as completed; the worker stays up so the
  supervisor can stop it cleanly. If the memory watchdog is already recording a breach, the
  checkpoint stands down and the breach record is kept.
- New condition statuses, all retried by the next run: `checkpointed_partial`,
  `aborted_external_guard` (an intervention that ended without a completed checkpoint), and
  `error` with `GuardClientError` or `SupervisorReportedFailure` when the fault was on the
  supervision side rather than in the condition.
- Supervisor reports and a per-condition `supervision` record land in `out_dir/_mlx_guard/`,
  one report per launch attempt. The runner refuses a `_mlx_guard` that is a symlink or is
  owned by another user.
- The runner launches a worker directly only when the supervisor cannot be brought up:
  mlx-guard missing, a broken install, a binary that fails its version or integrity check, or
  a version check that times out. Each fallback is recorded as `guard_fallback` and announced
  on stderr before the worker starts. After a supervisor has started, a condition is never
  launched twice, and an interrupted run cancels the supervisor and gives it a moment to shut
  down instead of leaving it behind.

### Changed
- The worker and its new checkpoint module are both inputs to the code hash in a benchmark
  artifact's identity, so artifacts written by earlier releases no longer count as fresh. A
  resumed sweep measures them again.

### Fixed
- Two writers of one benchmark artifact could collide on a shared temporary file and lose or
  tear the artifact. The memory watchdog's breach record could race the worker's own final
  write this way; temporary names are now unique per write.
- A result that finished while the memory watchdog was recording a breach could replace the
  breach record just before the process exited, and would then have counted as a clean, fresh
  measurement. The worker's final write now stands down once a breach is being recorded.

## [0.7.0] - 2026-09-15

Adds Qwen 3.5 to the supported model list. The family mixes full-attention layers with
GatedDeltaNet (linear-attention) ones in the same model, an architecture the flash-attention
wrapper was never built to reach: most of its layers have no full-attention block at all.
`enable_gated_delta_training` gives those layers a training path of their own.

### Added
- `enable_gated_delta_training(model, impl="chunked")` (`mlx_train_perf.recurrent`, also
  exporting `chunked_gated_delta` directly): replaces every GatedDeltaNet layer on a loaded
  qwen3_5 model, in place, with a training proxy that routes the recurrence through this
  project's chunk-parallel op. Right-padded (ragged) batches are supported: the recurrence
  and its depthwise convolution are both causal, so a padded position can only influence
  positions after it, and with right padding those are all padding too; the loss already
  masks out padded targets. `impl="sequential"` swaps in mlx-lm's own sequential op instead,
  as a benchmarking control for isolating the chunked op's own contribution.
- `make_loss_fn` now accepts qwen3_5 (tied and untied embeddings), so the fused cross-entropy
  loss works on this family the same way it does on Llama, Qwen2, and Qwen3.
- Typed refusals for the parts of this family the release does not cover: the full-attention
  layers stay on stock attention, because the flash kernels don't cover this family's attention
  block — a different head dimension and a differently shaped block; `make_packed_loss_fn`
  refuses a qwen3_5 model, because sequence packing threads its segment mask through the
  flash-attention wrapper, which doesn't wrap GatedDelta layers;
  `mlx-train-perf plan` refuses any hybrid attention/recurrent config, rather than
  mis-estimating memory for layers that have no attention block at all; the qwen3_5 MoE variant
  and the separate `qwen3_next` family both refuse at enable time; and the training proxy
  refuses a KV cache, so generating text needs a freshly loaded model with the saved adapters
  applied.

## [0.6.0] - 2026-08-26

The planner stops over-charging the fused loss on the flash-attention path. Since 0.5.0, one
flash memory coefficient covered both measured loss arms, sized to the worst of them, so
`plan --attention flash` with the fused loss (the default) predicted up to 1.4× the peak it
had itself measured, and 1.6× on a different model family. Refusals came several GiB early,
and `--max-seq` answers ran short. The coefficient is now fit per loss implementation, on the
same committed anchors, and no measurement was rerun for this release: the refit replays
`_artifacts/calib_050/refit_manifest.json` through `scripts/fit_calibration.py`.

### Changed
- `plan --attention flash` with the fused loss now reads at 1.09–1.19× each anchor's
  recorded total peak on the fitted model (Qwen3-8B-4bit, 2,048–12,288 tokens) and
  1.22–1.24× cross-model (Llama-3.2-3B-4bit), from about 1.4× and 1.6×. Predictions for the
  chunked loss keep the stock-loss arm's coefficient (the worst measured arm; that
  combination has no anchors of its own) and read at 1.13–1.26× against the stock-CE
  anchors. Naive-loss flash plans read far higher, about 1.7–2.2×, because the naive loss
  term itself deliberately over-predicts away from its own calibration shape; that term is
  unchanged in this release; ranges are rounded outward. Every prediction stays at or above
  every measured anchor's training-loop footprint — the weights term plus the measured
  marginal, the quantity the fit models — before the 10% safety cushion is applied, not
  thanks to it.
  *Withdrawn on 2026-12-11: the 1.4× and 1.6× figures above have no published record.*
- The refit's never-under-predict check now runs without the 10% cushion, so the shipped
  coefficients themselves must cover every anchor and the cushion stays what it is meant to
  be: margin for allocator fragmentation and run-to-run variance, never cover for fit error.
  Each arm therefore ships its own envelope (largest per-anchor ratio) rather than a
  least-squares average that dips under its longest anchor.
- `mlx-train-perf bench` exits 3 when the only conditions that did not finish were refused by
  a safety guard, instead of folding them into exit 1 with real errors. A refusal still yields
  no timing data, so the code stays nonzero; a script sweeping past the guard on purpose can
  now tell "the guard held" from "the sweep broke" without parsing the JSON. Exit 1 keeps
  meaning at least one condition errored.
- The calibration file's flash coefficient is now two fields
  (`attn_bytes_per_head_token_flash_kernel` / `_stock`), and `fit_memory_coeffs` accepts the
  loss arm on each fit point, fitting each arm's coefficient only from its own anchors.

### Added
- The four Llama-3.2-3B-4bit flash train-step anchors (both loss arms, 2,048 and 8,192
  tokens) are now committed under `_artifacts/bench_train_step_flash_llama3b/`, so the
  cross-model contract tests cite artifacts in the repository rather than local files.

## [0.5.1] - 2026-08-16

Documentation. No functional change: `src/` is touched only in docstrings, the test suite is
unchanged, and every number in the README is the one 0.5.0 measured, from the same committed
script.

The README used to open with the mechanism, so a reader had to already know what Cut
Cross-Entropy was to work out whether any of this applied to them. It now opens with the problem
in mlx-lm's own words. Its LoRA guide tells you to break your examples into smaller sequences
when a run does not fit, and its trainer truncates anything past `max_seq_length` with a warning
suggesting you pre-split your data. Making that unnecessary is what this library is for.

### Added
- A "Does this help me?" table mapping symptoms to answers, including the cases where the answer
  is no: runs that already fit at the 2048 default, memory that grows across iterations rather
  than within a step, unsupported architectures, and inference.
- Three worked situations, and `examples/finetune_long_context.py` — a complete, runnable LoRA
  fine-tune with nothing elided, for the reader who wants to copy a file rather than assemble
  one from fragments.
- A section for maintainers of other trainers: the two framework-agnostic entry points
  (`linear_cross_entropy`, `flash_attention`), what integrating them commits you to, and the
  fact that `mlx` is the only runtime dependency.
- A diagram of where a training step's memory goes at 8,192 tokens, against what a 32 GB machine
  can actually use.
  *Corrected 2026-11-13:* the 25.68 GiB stock-attention bar in that diagram is withdrawn; no
  record was published with the repository at the time. The chart at the same path now shows
  the fused loss against the stock loss under flash attention at 2,048, 8,192, 10,240 and
  12,288 tokens, from published records.
  *Updated 2026-11-14:* the 25.68 GiB step now has a record in
  `evidence/2026-07-run-records/`. The withdrawal stands: that step's peak is above both
  memory figures in the 0.10.0 entry, so it is not evidence of a size that fits.
- PyPI metadata that was missing: keywords, and project URLs for the repository, issues and
  changelog.

### Changed
- The package description no longer leads with the kernel. It leads with what the kernel buys.
- Install moved near the top, and says plainly that there is no flag to add to `mlx_lm.lora`.
- The four write-ups now link to their published home on <https://ineshin.space>.
- Docstrings across `src/` and `scripts/` no longer cite internal task or item numbers, which
  meant nothing to anyone reading them through `help()`.

### Fixed
- The sequence-packing section claimed a training step "costs about 2 to 2.5 seconds whether it
  carries 84 tokens or 4,096". It does not: at batch 1 on Qwen3-8B-4bit, 84 real tokens take
  2.5 s and about 4,000 take 40.4 s. The point the sentence was reaching for survives — a large
  fixed per-step cost is paid either way, which is why packing wins — but the number was wrong
  and is now the measured pair.

## [0.5.0] - 2026-07-23

Bounds the packed dK/dV backward kernel's query walk at each key block's segment end,
instead of masking cross-segment work after computing it. Measured with identical
dispatch ranges on both arms, interleaved reps (`scripts/bench_packed_dkv.py`), the dK/dV
pass on an Alpaca-like layout (about 45 segments per 4,096-token row) runs 6.2× faster at
4,096 tokens and 8.3× at 8,192; a single-segment row is unchanged (1.00×, 1.02×). End to
end on Qwen3-8B-4bit (LoRA, gradient checkpointing, batch 1, both arms measured fresh at
this release's code, `scripts/bench_packed_training.py`), packed throughput is 99.2 real
tokens/sec against 33.1 unpacked, 3.00× (0.4.0 measured 2.72×), and the packed arm's
median step drops from 44.7 s to 40.4 s. Also widens the planner's flash-attention fit
past 8,192 tokens and adds inverse queries for the largest sequence length or batch a
memory budget allows.
  *Corrected 2026-11-13:* the 44.7 s earlier step time, the 0.4.0 2.72× reading, and the
  "about a 10% cut" and "within half a percent of its 0.4.0 measurement" wording in the
  first Added bullet, which depend on them, are withdrawn; no record published with the
  repository shows them. The claim that both arms were "measured fresh at this release's
  code" is also withdrawn: the records do not identify the exact code revision. The README gives the 40.4 s packed median step and the 99.2 against
  33.1 tokens/sec medians, and no whole-step gain for the dK/dV change.

### Added
- Packed dK/dV block skipping: the dK/dV pass is one slice of the training step, so the
  6-8× kernel win (above) lands as about a 10% cut to the whole step. The unpacked arm is
  within half a percent of its 0.4.0 measurement, which is what pins the end-to-end gain
  to the packed backward rather than to bench noise. This release's runs also set the compute
  dtype to bfloat16 explicitly, where the prior run left it at the model default; the
  unpacked arm's flatness shows that change contributes nothing material. The op bench
  dispatches through fixed 1,024-row chunks to isolate the block-skip from the dispatch
  planner; production dispatches the full row at these shapes, and the skip logic is the
  same either way. Single-segment packed output stays bit-identical to before. A new
  pack-time check rejects non-monotone segment buffers — the packer's own output was
  always monotone, so this closes a gap only for a hand-built `PackedMask` that bypasses
  the packer (`PackedMask.validate()`, opt-in, not called on the packer/loss path).
- Planner anchors to 12,288 and a more conservative flash fit: new measured anchors at
  10,240 and 12,288 tokens (both loss implementations) showed the flash memory coefficient
  under-predicting the stock-loss arm at long context. The fit now takes an envelope over
  the worst measured arm, so `plan --attention flash` never under-predicts at any measured
  anchor, at the cost of reading more conservatively for the fused loss: up to about 1.4×
  the measured peak on the fitted model, about 1.6× cross-model. Flash plans and inverse
  answers come out more conservative than in 0.4.0. The validated range is 2,048-12,288
  tokens; past that the fit extrapolates. Reproducer: `scripts/bench_train_step.py` plus
  `scripts/fit_calibration.py` against the committed manifest.
- Planner inverse queries: `mlx-train-perf plan --max-seq` and `--max-batch` return the
  largest sequence length or batch size that fits the memory budget, instead of checking
  one config at a time. A config that cannot fit at all is refused with a typed error.

## [0.4.0] - 2026-07-19

Adds sequence packing for instruction-tuning data: many short sequences share one
fixed-length training row, kept independent by a block-diagonal attention mask inside the
flash Metal kernels. Measured on Alpaca at batch size 1 with LoRA and gradient
checkpointing, packing moves real-data throughput 2.72× on both Qwen3-8B-4bit (32.9 →
89.6 tokens/sec) and Llama-3.2-3B-4bit (71.5 → 194.4), with a conservative steady-state
reading of 2.0–2.3× once the stock arm's one-time compile traces are discounted. The win
at batch 1 is amortization, not padding: a fixed ~2-second step cost paid once per ~4,000
packed tokens instead of once per ~84.

*Corrected 2026-11-13:* the 2.72× readings (32.9 → 89.6 and 71.5 → 194.4 tokens/sec), the
2.0–2.3× steady-state reading and the "fixed ~2-second step cost" are withdrawn; no record
published with the repository shows them. The README gives the mlx 0.32.0 median readings
(3.00× and 2.95×), a different conservative estimate from the shortest recorded step
(about 2.3× and 2.4×, which the README explains), and the 2.54 s median unpacked step at 84
tokens.

### Added
- `packed_iterate_batches` (`mlx_train_perf.data.packing`): a drop-in for `train`'s
  `iterate_batches` that packs `(tokens, offset)` sequences into fixed rows with a seeded
  per-epoch shuffle and first-fit placement, and emits per-token segment buffers alongside
  each batch. Fixed shapes every batch, so the compiled step traces once.
- `make_packed_loss_fn` (`mlx_train_perf.adapters.mlx_lm`): the packed counterpart of
  `make_loss_fn`. Reproduces mlx-lm's loss masking segment by segment — the supervised
  token set is identical to an unpacked run, and a packed batch matches the same sequences
  run unpacked to 5.0e-4 (pin 2e-2, sized from measured RoPE offset drift). Refuses at
  construction if flash attention is not enabled.
  *Withdrawn on 2026-12-11: the 5.0e-4 parity figure above has no published record; the
  tolerance pin (2e-2) stays.*
- `flash_attention(segments=...)` and a `PACKED` variant of the forward, dQ, and dK/dV
  Metal kernels: block-diagonal causal masking via an O(N) per-token segment id, never a
  materialized mask. Single-segment output is bit-identical to the causal kernels; packed
  parity against a block-diagonal oracle holds at the same pinned tolerances as causal,
  through the 8k dispatch bucket. The identical-work packed variant costs at most 11% over
  causal at 8k; on real multi-segment rows the forward and dQ kernels skip cross-segment
  blocks and run about 3× faster than causal at the same length.
- `enable_flash_attention(packed=True)`: pre-warms the packed kernels' calibration caches
  at the training shape so the compiled first step traces with warm caches.
- `scripts/bench_packed_training.py` and `scripts/prep_alpaca.py`: the committed benchmark
  behind the numbers above — one arm per invocation, both arms on flash attention and the
  fused loss so batching strategy is the only variable, real-token accounting that never
  counts padding, and a pinned-revision dataset prep that records the exact padding-waste
  and utilization statistics of the prepared sample.

### Fixed
- `enable_flash_attention`'s documentation overstated what happens when a compiled `train`
  traces at a shape the calibration caches were not warmed for. Measured on mlx 0.32.0:
  the calibration runs once inside the trace and the run completes — a one-time stall, not
  the crash the docs promised. The pre-warm hints remain recommended; the mid-trace
  calibration's measured rate lands within 3% of an up-front one.

## [0.3.1] - 2026-07-15

Adds the Qwen2 (Qwen2.5) family to the flash-attention training path. Qwen2 already worked
with the fused loss adapter; now `enable_flash_attention` accepts it too, so a Qwen2.5
fine-tune can turn on both memory levers.

### Added
- `enable_flash_attention` supports the Qwen2 (Qwen2.5) family, alongside Llama and Qwen3.
  Qwen2's attention has the shape the wrapper already reproduces; its one difference is a bias
  on the query, key, and value projections, which the wrapper applies unchanged because it
  holds those projections directly. Forward output matches stock attention within 2e-6 in
  fp32 on both the reference and kernel paths (`tests/test_attention_wrapper.py`).

## [0.3.0] - 2026-07-14

Removes the launch-safety cap that held the flash-attention path's trainable context below
its memory limit, and adds Qwen2 to the loss adapter. Measured on an M1 Max (32 GB, macOS
26.5, mlx 0.32.0), Qwen3-8B-4bit unless noted.

### Changed
- The attention launch guard is now per command buffer, not per chain. 0.2.0 capped the
  flash path with a 2-second budget on a whole launch chain, on the theory that macOS could
  kill a chain of Metal dispatches that ran too long. Re-reading mlx 0.32.0's scheduler and
  re-testing the crash that motivated the budget showed the watchdog acts on a single
  command buffer that starves display compositing, never a chain or an eval total — and at
  training shapes each backward dispatch already runs in its own buffer
  (`scripts/probe_command_buffer_packing.py` reproduces this). The guard now models that
  composition and projects each buffer against the unchanged 0.5-second worst-day budget,
  using exact causal work counts. No safety budget was raised; what changed is what the
  budget applies to.
- Maximum trainable context on 32 GB (Qwen3-8B-4bit QLoRA, gradient checkpointing, bf16),
  measured the same day with the same search (`scripts/northstar_context_sweep.py`): 23,040
  tokens with flash attention against 7,936 with stock attention, both bound by the same
  ~24.5 GiB effective memory ceiling on this machine. Under one memory budget the flash path
  reaches 2.9x the context, because it keeps O(N) saved state instead of the O(N²) score
  matrix. In 0.2.0 this path was launch-capped near 10k tokens on the same machine; that cap
  is gone. Both ceilings scale with available memory, so the ratio is the portable figure —
  a machine with more free memory lets both climb together.
  *Corrected 2026-11-13:* the 23,040 and 7,936 token ceilings, the 2.9x ratio, the
  ~24.5 GiB figure and the "launch-capped near 10k tokens" figure are withdrawn; no record
  was published with the repository at the time. The README gives the op-level attention
  records and the whole-step figures up to 12,288 tokens, and no maximum-trainable-context
  figure.
  *Updated 2026-11-14:* records for 23,040 tokens and 7,936 tokens are now in
  `evidence/2026-07-run-records/`. The withdrawal stands: the 23,040 point has a non-finite
  loss, the last point with finite losses is 22,528, and 7,936 and 22,528 are where one
  two-step sweep stopped. The "~24.5 GiB" ceiling has no single record: the sweep's abort
  ceilings were 23.5141 GiB (stock, 8,192 tokens), 24.6956 GiB (flash, 23,552) and
  23.1137 GiB (flash, 24,576), so the two arms were not bound by one ceiling. The 2.9x ratio
  rests on the 23,040 point and falls with it. The "near 10k" launch cap still has no record;
  it comes from an earlier sweep that is not published.
  *Updated 2026-11-14:* the launch refusals behind "near 10k" are in the 2026-07-11 sweep
  (`evidence/2026-07-run-records/`), not in an earlier, unpublished one. Flash attention
  completed up to 9,984 tokens and was refused at 10,240, 12,288 and 16,384. The stop point
  came from a launch check that 0.3.0 retired, and it depends on the kernel speed measured at
  launch, so it is not a memory or context limit. The figures stay withdrawn.
- The single flash attention op runs at 16,384 tokens instead of refusing on the retired
  launch budget (`scripts/bench_attention_op.py`). Stock attention still cannot reach that
  context on 32 GB; it aborts on the memory ceiling well before it.

### Added
- Qwen2 architecture support in the mlx-lm loss adapter (the Qwen2.5 family, tied and untied
  heads), with loss parity against the stock trainer verified on a real Qwen2.5-0.5B
  checkpoint (worst per-step difference 2.1e-3). `enable_flash_attention` still covers Llama
  and Qwen3; wrapping Qwen2 attention is future work.
- Benchmark hygiene for the community kit and the internal harness: train-step artifact
  filenames carry the attention arm, so two runs that differ only in `--attention` no longer
  overwrite each other in one output directory; a machine too crowded to start a run safely
  records its own status and re-runs on a quieter machine instead of reading as a crash; the
  quick-tier time estimate is re-anchored to a measured run.

### Fixed
- A flaky peak-memory comparison in the test suite on small shared-GPU CI runners: the
  measurement now pins the allocator state at every snapshot boundary.

## [0.2.0] - 2026-07-14

Adds an opt-in flash-attention training path (Metal forward and backward) that halves the
training-step peak memory at 8192-token context, alongside a device-relative memory safety
net, a one-command community benchmark kit, and a flash-aware planner. The 0.1.0 loss API is
unchanged. Measured on an M1 Max (32 GB, macOS 26.5, mlx 0.32.0), Qwen3-8B-4bit unless noted.

*Corrected 2026-11-13:* the claim in the first sentence that flash attention "halves the
training-step peak memory at 8192-token context" is withdrawn; no record was published with
the repository at the time. The README gives the op-level attention records and no
whole-step figure for switching attention.

*Updated 2026-11-14:* records for both 8,192-token steps are now in
`evidence/2026-07-run-records/` (flash attention 12.7462 GiB, stock attention 25.6808 GiB).
The withdrawal stands: the two peaks come from different sessions and are also different
loss arms. 12.7462 GiB is flash attention with the fused loss, 25.6808 GiB is stock attention
with the stock loss, the like-for-like flash file with the stock loss reads 15.9153 GiB, and
the stock-attention run with the fused loss aborted. The 25.6808 GiB peak is above both
memory figures in the 0.10.0 entry.

### Added
- Flash-attention Metal kernels (forward + backward) for the training path. At seq 8192
  (LoRA r=8, batch 1, gradient checkpointing on, bf16) the whole train-step peak is
  12.75 GiB with flash attention against 25.68 GiB with stock attention — about half
  (`scripts/bench_train_step.py`). Timed alone at the flagship shape (batch 1, 32 query /
  8 KV heads, 8192 tokens, head_dim 128) the op is 0.186 s forward and 0.576 s on the full
  backward, 3.1x the forward (`scripts/bench_attention_op.py`); at 8192 the single-op flash
  peak sits about 45x below stock. That stock reading is a pre-net measurement of the hazard
  the safety net now prevents: it was measured before the memory watchdog shipped, and on a
  32 GB machine `bench_attention_op.py` now aborts that condition by design
  (`aborted_memory_ceiling`) rather than paging; the flash-side numbers reproduce. Exact
  value and gradient parity against a pure-MLX oracle;
  loss curves match the stock trainer to bf16 tolerance (worst per-step diff 2.4e-3).
  *Corrected 2026-11-13:* the 25.68 GiB stock-attention step peak, the "about half"
  comparison built on it, the "about 45x below stock" ratio, and the 0.186 s forward and
  0.576 s backward timings are withdrawn; no record of them was published with the
  repository at the time. The published records give 21× at the op level (12.532 against
  0.596 GiB, mlx 0.32.0) and 0.183 s and 0.573 s for the flash op, which makes the "3.1x"
  backward-to-forward ratio 3.13x. The worst per-step loss difference, 2.4e-3, is over the
  six 20-step pairs the README lists. The README gives the op-level attention records and no
  whole-step figure for switching attention.
  *Updated 2026-11-14:* the 25.68 GiB step now has a record in
  `evidence/2026-07-run-records/`, and so does the 12.75 GiB flash step it was set against.
  The withdrawal stands: the two steps come from different sessions and are also different
  loss arms (12.75 GiB is flash attention with the fused loss, 25.68 GiB is stock attention
  with the stock loss; the like-for-like flash file with the stock loss reads 15.9153 GiB, and
  the stock-attention fused-loss run aborted). The "about 45x" ratio and the 0.186 s and
  0.576 s timings have no record there.
- `enable_flash_attention(model, seq_len=..., batch_size=...)`: opt-in mlx-lm wrapper that
  swaps each decoder layer's attention for the flash path in place, for the Llama
  (full-attention) and Qwen3 families. Causal- and training-only: it refuses sliding-window
  or mixed attention, a head_dim outside {64, 96, 128}, attention dropout, an array mask, and
  a KV cache with a typed error at enable time or the first attention call. The
  `seq_len`/`batch_size` hints pre-warm the kernel calibration so a subsequently compiled
  `train()` traces without a host sync inside its compiled region.
- Throughput cost of turning flash attention on: 5.3% of tokens/sec on the stock-loss arm
  at 8192 (74.0 vs 78.1 tok/s); 5.5% (fused-loss) and 5.9% (stock-loss) at 2048
  (`scripts/bench_train_step.py`). The fused-loss arm at 8192 has no stock-attention pair:
  that baseline crosses the memory ceiling on a 32 GB machine and records an abort instead
  of a number. Under flash attention the fused cross-entropy stays close to stock
  cross-entropy (0.94x at 2048, 0.99x at 8192; 0.92x / 0.97x on Llama-3.2-3B).
  *Corrected 2026-11-13:* the stock-attention throughput figures (5.3%, 5.5% and 5.9%; 74.0
  vs 78.1, 86.4 vs 91.5 and 92.1 vs 97.8 tok/s) and the Qwen3-8B 0.94x and 0.99x ratios are
  withdrawn; no record of them was published with the repository at the time. The Qwen3-8B
  pairs in `_artifacts/bench_train_step_flash/` give 0.93x at 2048 and 1.05x at 8192 (the
  stock-loss run slowed after its eighth step, so read the 1.05x with care), and the
  Llama-3.2-3B ratios stand. The README gives no throughput cost for switching from stock to
  flash attention.
  *Updated 2026-11-14:* the folder `evidence/2026-07-run-records/` now holds the figures
  that this entry gives from the Qwen3-8B runs: 78.14, 91.466 and 97.794 tok/s in the
  stock-attention set, and 74.009, 86.398 and 92.072 tok/s in the flash-attention set. The
  Llama-3.2-3B pairs are in `_artifacts/bench_train_step_flash_llama3b/`, and the 0.93x and
  1.05x pair is in `_artifacts/bench_train_step_flash/`. The withdrawal stands: each cost sets
  a stock-attention step against a flash-attention step from a different session, and three
  of the four flash-set files carry a memory warning. At 8,192 tokens two sessions disagree:
  the flash set in the folder gives 0.985x and `_artifacts/bench_train_step_flash/` gives
  1.05x. The withdrawn 0.94x is 86.398 over 92.072 from the folder's flash set, and the
  withdrawn 0.99x rounds 72.903 over 74.009, which is 0.985x.
- Planner `--attention flash`: prices the flash path with an analytic saved-state term plus
  one measured linear coefficient. It over-predicts the cushioned total by 8% to 20% at the
  four measured anchors up to 8192 tokens — on the safe side for a fit tool.
- Memory safety net for every bench and contribution run: a device-relative active-memory
  ceiling (anchored at 28 GiB on a 32 GB Mac, scaling with RAM up to a 1 TB machine), taken
  as the smaller of that ceiling and measured availability at start minus 2 GiB. A daemon
  watchdog aborts a runaway before it can page into a machine-panicking storm and writes an
  aborted-status artifact; a machine with under a quarter of RAM free refuses up front; a
  moderately loaded one warns with expected-versus-measured free memory. Every input is
  rank-local, so it is safe under `mx.distributed`.
- Community benchmark kit: `mlx-train-perf contribute --tier quick|full` detects the machine,
  sizes shapes to its RAM, prints an honest time estimate and any pre-flight warning before
  asking for confirmation, runs the committed benches under the safety net, and writes one
  provenance-complete artifact plus a ready-to-paste PR. Merged submissions aggregate into a
  community table in the README (`scripts/aggregate_community.py`).
- Committed benches `scripts/bench_attention_op.py` (single-op flash vs stock) and
  `scripts/northstar_context_sweep.py` (max-context binary search). On a 32 GB machine the
  longest trainable sequence is 10,240 tokens on the flash-plus-fused-loss path against 9,728
  for stock, measured the same day with the same search.
  *Corrected 2026-11-13:* the 10,240 and 9,728 token figures are withdrawn; no record
  published with the repository shows them. The README gives no maximum-trainable-context
  figure; its longest completed step is 12,288 tokens.
  *Updated 2026-11-14:* the records in `evidence/2026-07-run-records/` include a context
  sweep, but it does not hold these figures: its flash arm has points up to 23,040 tokens
  (the second loss at 23,040 is non-finite; the last point with finite losses is 22,528) and
  its stock arm completed points up to 7,936. The 10,240 and 9,728 token figures still have
  no record, and the withdrawal stands.
  *Updated 2026-11-14:* the 2026-07-11 sweep in `evidence/2026-07-run-records/` holds the
  9,728-token stock point (27.5445 GiB, above the 24.96 GiB wired limit the record shows) but
  no completed 10,240-token flash point: flash attention completed up to 9,984 tokens
  (14.5425 GiB) and was refused at 10,240. The two arms stopped for different reasons (flash
  by the launch budget, stock by the memory ceiling), so neither number is a measured
  maximum. The 10,240 figure still has no published record, and the withdrawal stands.

### Changed
- Minimum mlx is now 0.32.0 (bounded `>=0.32.0,<0.33`); the kernel JIT contract is re-verified
  against it. The `mlx-lm` extra still pins `transformers>=5.0,<5.13`.

### Upgrade notes
0.2.0 is additive. The 0.1.0 loss API (`linear_cross_entropy`, `make_loss_fn`, `impl="auto"`)
is unchanged, and the flash-attention path, the safety net, and the contribution kit are all
opt-in surfaces you reach for by name. The one required change is the mlx floor: 0.2.0 needs
mlx 0.32.0 where 0.1.0 accepted 0.31.2. On a 32 GB machine flash attention roughly halves the
step's peak memory at 8192 but does not extend the maximum trainable context there (it is
capped by a kernel launch-safety budget, not memory); the win to expect is the headroom. That
launch-safety cap comes from kernel launch throughput and does not depend on RAM: extra
memory raises stock attention's memory-bound ceiling, while the flash path stays near 10k
until faster dK/dV backward kernels or new launch-budget evidence lift its cap. The context
figures in this release are not comparable to the numbers 0.1.0 reported.

*Corrected 2026-11-13:* "roughly halves the step's peak memory at 8192", "does not extend the
maximum trainable context" and "stays near 10k" are withdrawn; no record was published with
the repository at the time. The README gives the
op-level attention records and no whole-step figure for switching attention, and no
maximum-trainable-context figure.

*Updated 2026-11-14:* records for the 8,192-token steps and for a context sweep are now in
`evidence/2026-07-run-records/`. The withdrawal stands: the two 8,192-token peaks come from
different sessions and are also different loss arms (12.7462 GiB is flash attention with the
fused loss, 25.6808 GiB is stock attention with the stock loss, the like-for-like flash file
reads 15.9153 GiB, and the stock-attention fused-loss run aborted). The sweep's points were
set to two steps and their abort ceilings followed free memory at launch, so they do not
settle a maximum. "Stays near 10k" comes from an earlier sweep that is not published and
still has no record.

*Updated 2026-11-14:* the refusals behind "stays near 10k" are in the 2026-07-11 sweep
(`evidence/2026-07-run-records/`). Flash attention completed up to 9,984 tokens and was
refused at 10,240 by that build's launch budget. Stock attention completed up to 9,728
(27.5445 GiB, above the 24.96 GiB wired limit the record shows) and was stopped by the
memory watchdog from 9,984. The two arms show no measured tie. The same sweep also holds
both 8,192-token peaks in one sweep (one build, one write window): 12.7462 GiB for flash
attention with the fused loss and 25.6808 GiB for stock attention with the stock loss. The
arms change attention and loss together, and the stock peak is above 24.96 GiB, so the
comparison stays withdrawn.

## [0.1.0] - 2026-07-08

First release. A fused, logit-free linear-cross-entropy loss for MLX training on Apple
Silicon, with an mlx-lm adapter, a RAM-fit planner, and a benchmark harness.

### Added
- Fused Metal cross-entropy kernel that never materializes the `(N, V)` logits: about
  3900x less loss-layer memory than materialized logits in isolation, at a 1.64x forward
  cost (n=8192, V=151936, D=4096, bf16; `scripts/bench_loss_layer.py`). Exact value and
  gradient parity against a materialized reference.
- Three implementations behind one `impl` argument: `kernel` (the fused Metal path),
  `chunked` (a pure-MLX fallback bounded by a fixed vocabulary tile), and `naive` (the
  materialized correctness oracle). `auto` selects the kernel when the mlx version is
  verified and the head and dtype are supported, and otherwise raises a typed error
  naming the reason and the alternatives. It never silently downgrades.
- Quantized-head support: 4-bit group-size-64 heads (the mlx-community QLoRA default) run
  through the kernel.
- mlx-lm training adapter (`make_loss_fn`) that plugs the loss into `mlx_lm`'s compiled
  trainer, with per-step loss curves matching the stock trainer to bf16 tolerance
  (about 2e-3). End-to-end throughput is roughly 8-12% slower per step at bf16
  (`scripts/bench_train_step.py`).
  *Corrected 2026-11-13:* the "about 3900x" loss-layer ratio, the 2e-3 match and the 8-12%
  step cost above are withdrawn; no record was published with the repository at the time.
  The README gives the loss-layer peaks and the train-step comparison from the mlx 0.32.0
  records.
  *Updated 2026-11-14:* the gradient-checkpointing set in `evidence/2026-07-run-records/`
  holds the runs behind the 8-12% step cost and the 2e-3 match: 84.972 against 92.013 tok/s
  at 1,024 tokens and 84.791 against 96.699 at 2,048, with worst per-step loss differences of
  2.42e-3 and 1.46e-3. The withdrawal stands: those runs used mlx 0.31.2, which the package
  no longer supports, with one pair per length, and the README reports the mlx 0.32.0
  records. The "about 3900x" ratio still has no record.
- RAM-fit planner that estimates peak training memory and accounts for the O(N^2)
  attention backward that dominates at long context. Fit to measured Qwen3-8B train-step
  peaks and cross-model validated on Llama-3.2-3B to within about 9%.
  *Withdrawn on 2026-12-11: the "within about 9%" cross-model figure above has no published
  record.*
- Benchmark harness and committed scripts for every published number.

### Known limits
- The fused loss frees memory at a given context but does not, on its own, extend the
  maximum trainable context on MLX. `mx.fast.scaled_dot_product_attention` has an O(N^2)
  backward that materializes the `(N, N)` attention matrix and becomes the memory
  bottleneck at long context. A memory-efficient attention backward is the next step (see
  `ROADMAP.md`).
- Architectures: Llama and Qwen3 only. Training: LoRA / QLoRA. Apple Silicon only.

[0.10.3]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.10.3
[0.10.2]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.10.2
[0.10.1]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.10.1
[0.10.0]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.10.0
[0.9.1]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.9.1
[0.9.0]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.9.0
[0.8.0]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.8.0
[0.7.0]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.7.0
[0.6.0]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.6.0
[0.5.1]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.5.1
[0.5.0]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.5.0
[0.4.0]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.4.0
[0.3.1]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.3.1
[0.3.0]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.3.0
[0.2.0]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.2.0
[0.1.0]: https://github.com/IonDen/mlx-train-perf/releases/tag/v0.1.0
