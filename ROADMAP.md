# Roadmap

## Released

### 0.10.3 - 2026-12-24
- A bug-fix release. From 0.1.0 to 0.10.2, the fused loss could reuse the same random numbers
  at later steps, with no error, so dropout dropped the same entries again. Upgrade if you
  train with dropout or draw other random numbers from MLX while you train, and train again if
  you used dropout and the result matters to you. Loss values and gradients for the same
  inputs, training that draws no random numbers, and `impl="chunked"` are not affected. The
  release also makes the fused loss stop less often with `LaunchBudgetError` when the
  vocabulary is small.

### 0.10.2 - 2026-12-13
- A security release that raises the minimum transformers to 5.17.0. If you installed the
  `mlx-lm` extra and your transformers is older, run `pip install -U "mlx-train-perf[mlx-lm]"`.
  The package's model loader now refuses an older one. 5.17.0 has the fixes for several
  transformers advisories. Other advisories exist, and two we know of are first fixed in 5.25.0,
  which this release does not require. The changelog lists them and the GatedDelta command.
  Still load model folders only from people you trust.

### 0.10.1 - 2026-12-12
- A compatibility release. The install commands in our docs are the same. The 0.10.0 install
  line for Qwen 3.5 GatedDelta training still works. In a new environment it installs this
  release, with transformers 5.27.1 and huggingface-hub 2.x at the time of this release; an
  existing environment keeps its versions until you upgrade them. GatedDelta training stays
  verified on mlx 0.32.0 with mlx-lm 0.31.3 only. The `mlx-lm` extra no longer caps
  transformers below 5.13; it leaves out only 5.13.0, the only one of 50 stable, non-yanked
  releases where mlx-lm 0.31.3 fails to import. A fresh install gets transformers 5.27.1 at
  the time of this release, and with it huggingface-hub 2.x (a major version up; it uses
  `httpx2` in place of `httpx`) and `kernels`. A daily CI job now tests the newest
  transformers. The loss, attention, packing and planner code are unchanged.

### 0.10.0 - 2026-12-11
- A compatibility release. mlx 0.32.0 and 0.32.5 are verified for the fused loss, flash
  attention and packing (0.32.1 to 0.32.4 are not admitted). The planner runs on both, and its
  stock-attention estimate warns on 0.32.5, where it was not re-calibrated. The `mlx-lm` extra
  admits mlx-lm 0.31.3 and 0.32.2, so the fused loss works on both for Qwen 3.5. Qwen 3.5
  GatedDelta training stays verified on mlx 0.32.0 with mlx-lm 0.31.3 only; elsewhere
  `enable_gated_delta_training` refuses unless you pass `allow_unverified_mlx=True`, and then it
  warns, both on an mlx version that is not verified and on mlx-lm code that differs. The loader's refusal of model code a repository
  ships is unchanged, with a clearer error. Training-step and packing runs were repeated on mlx
  0.32.5; the benchmarks page has the figures.

### 0.9.1 - 2026-10-24
- A compatibility release. mlx is pinned to 0.32.0, the version the kernels are verified on;
  the `guard` extra moves to mlx-guard 0.3.0; the planner emits a warning (`mlx-train-perf
  plan` prints it) when it runs on an mlx its attention term was not calibrated on; and a
  committed benchmark measures stock against flash attention memory on mlx 0.32.0 and 0.32.4.
  On mlx 0.32.4, stock attention's backward is lighter for causal attention and stays
  quadratic with a packed (array) mask, so flash attention's memory advantage holds mainly
  for packed batches. The 0.32.4 flash figures are maintainer measurements, since the
  package refuses its flash path on an unverified mlx.
  *Corrected 2026-11-14:* this entry said the backward is lighter "for causal attention".
  Per the MLX source at 0.32.4, a call with no mask given as an array (causal, or no mask at
  all) runs MLX's single-kernel attention as a fused forward and a fused backward during
  training (under `mx.grad` or `value_and_grad`), for supported head sizes and dtypes. A mask
  passed in as an array (MLX also accepts the string "causal"), such as the block-diagonal
  mask that packing builds, falls back and stays quadratic. The forward also changed during
  training, so part of the 12.532 to 0.682 GiB drop may come from it; the split was not
  measured. The backward works in score tiles of up to 1,024 × 1,024 per head, so below
  1,024 tokens a tile is the whole matrix. Attention with no mask was not measured.
- Fixed: mlx-lm 0.31.x runs the Python file a model's `config.json` names under `model_file`
  when the model loads. mlx-train-perf now refuses such a model with `ModelCodeRefusedError`
  before anything loads.

### 0.9.0 - 2026-10-03
- `mlx_train_perf.memfit`, a memory-fit toolkit that does not need MLX. You describe a
  workload as phases of named terms, estimate its peak, search for the largest setting that
  fits a budget, store fitted coefficients in calibration files that record what they
  measured, fit them with least squares (the new `fit` extra installs numpy), and score
  predictions against a hold-out before trusting them. The
  [memory model page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/memory-model.md)
  walks through it with a worked image-model example.
- `mlx_train_perf.machine` is public: `detect_machine()` reports the chip, RAM, the
  recommended GPU working set and the GPU architecture, next to the pre-flight go/no-go
  decision the benchmark kit already used.
- The LoRA planner now runs on the same core. Every number it returns is unchanged.
- The planner counts every layer for `lora_layers=-1` instead of pricing it as a negative
  adapter cost, and refuses a batch, sequence length or rank that has no meaning.

### 0.8.0 - 2026-09-17
- Optional external supervision for benchmark runs. `run_conditions(..., guard=...)` places each
  condition worker under [mlx-guard](https://github.com/IonDen/mlx-guard): an OS-accounted
  footprint limit, process-group ownership, and a cooperative checkpoint before the worker is
  stopped. The in-process memory guard stays on either way, and the runner falls back to a
  direct launch only when the supervisor cannot be found.

### 0.7.0 - 2026-09-15
- GatedDelta training for Qwen 3.5. `enable_gated_delta_training` gives the family's
  GatedDeltaNet (linear-attention) layers, the ones the flash-attention wrapper can't reach, a
  training path through an in-tree chunk-parallel implementation of the same recurrence, and
  `make_loss_fn` now covers the family too. The full-attention layers stay on stock attention,
  sequence packing and the RAM-fit planner don't cover this family yet, and generating text
  needs a fresh, KV-cache-capable reload of the model.

### 0.6.0 - 2026-08-26
- Per-loss-implementation flash memory coefficients in the planner. `plan --attention
  flash` with the fused loss no longer carries the stock-loss arm's worst-case margin:
  its predictions dropped from up to about 1.4× the recorded peak (1.6× cross-model) to
  1.09–1.19× (1.22–1.24× cross-model), so fewer configs that fit are refused and
  `--max-seq` / `--max-batch` answers grow accordingly. Refit from the same committed
  anchors, no new measurement; every prediction still covers every measured anchor.
  *Withdrawn on 2026-12-11: the 1.4× and 1.6× figures above have no published record.*
- `bench` exits 3 when the only unfinished conditions were refused by a safety guard,
  keeping exit 1 for real errors, so envelope-testing sweeps can be scripted without
  parsing the result JSON.

### 0.5.1 - 2026-08-16
- Documentation. The README now opens with the problem this solves rather than the kernel
  that solves it, answers "does this help me?" in a table that includes the cases where it
  does not, and works through three real situations from the command you run today to a
  measured result. No functional change.

### 0.5.0 - 2026-07-23
- Packed dK/dV block skipping. The packed backward kernel now bounds its query walk at
  each key block's segment end instead of masking cross-segment work per element.
  Measured with identical dispatch ranges on both arms, the dK/dV pass on an Alpaca-like
  row runs 6.2× faster at 4,096 tokens and 8.3× at 8,192; a single-segment row is
  unchanged. End to end on Qwen3-8B-4bit, packing's real-token throughput moves from
  2.72× to 3.00× against unpacked batching, and the packed arm's median step drops from
  44.7 s to 40.4 s.
  *Corrected 2026-11-13:* the 44.7 s earlier step time and the 2.72× earlier reading are
  withdrawn; no record published with the repository shows them. The README gives the
  40.4 s packed median step and the 3.00× median reading, and no whole-step gain for the
  dK/dV change.
- Planner anchors past 8,192 tokens, with a safer flash fit. New measured anchors at
  10,240 and 12,288 tokens showed the flash memory coefficient under-predicting the
  stock-loss arm at long context. The fit now takes an envelope over the worst measured
  arm, so `plan --attention flash` never under-predicts within its validated range
  (2,048-12,288 tokens), at the cost of reading more conservatively for the fused loss.
- Planner inverse queries. `plan --max-seq` and `--max-batch` return the largest sequence
  length or batch size that fits a memory budget, instead of checking one config at a
  time.

### 0.4.0 - 2026-07-19
- Sequence packing for instruction tuning. Short examples share fixed 4,096-token training
  rows, kept independent by a block-diagonal mask enforced inside the flash kernels with an
  O(N) per-token segment id. Loss masking matches the unpacked trainer segment by segment
  (parity 5.0e-4 on a packed-vs-unpacked batch). Measured on Alpaca at batch 1: real-data
  throughput 2.72× on Qwen3-8B-4bit and on Llama-3.2-3B-4bit alike, a 2.0–2.3× conservative
  steady-state reading — at batch 1 the win is per-step amortization, not padding removal.
  *Corrected 2026-11-13:* the 2.72× and 2.0–2.3× readings are withdrawn; no record
  published with the repository shows them. The README gives the mlx 0.32.0 median readings
  (3.00× and 2.95×) and a different estimate from the shortest recorded step (about 2.3×
  and 2.4×), which the README explains.
  *Withdrawn on 2026-12-11: the 5.0e-4 parity figure above has no published record.*

### 0.3.1 - 2026-07-15
- Qwen2 (Qwen2.5 family) support in the flash-attention wrapper. `enable_flash_attention` now
  accepts Qwen2 alongside Llama and Qwen3, so a Qwen2.5 fine-tune can use the flash path as
  well as the fused loss adapter it already supported. Forward output matches stock attention
  within 2e-6 in fp32 on both the reference and kernel paths.

### 0.3.0 - 2026-07-14
- Removed the launch-safety cap that held the flash-attention path's trainable context below
  its memory limit. The 2-second per-chain budget guarded a misread of how macOS kills Metal
  work: the watchdog acts on a single command buffer, not a chain, and at training shapes
  each backward dispatch already runs in its own buffer. The guard is now per command buffer,
  at the same 0.5-second worst-day budget. On a 32 GB machine the maximum trainable context
  measured 23,040 tokens with flash attention against 7,936 with stock, both bound by the
  same effective memory ceiling — the flash path reaches 2.9x the context at one memory
  budget, because it keeps O(N) saved state.
  *Corrected 2026-11-13:* the 23,040 and 7,936 token ceilings and the 2.9x ratio are
  withdrawn. The July 2026 records in `evidence/2026-07-run-records/` include a sweep with
  those points, with the caveats listed there. The README gives the op-level attention
  records and no maximum-trainable-context figure.
- Qwen2 (Qwen2.5 family) support in the mlx-lm loss adapter, with loss parity against the
  stock trainer verified on a real checkpoint.
- Benchmark hygiene: attention-arm artifact filenames, a distinct too-crowded status that
  re-runs on a quieter machine, and a measured quick-tier time estimate for the community kit.

### 0.2.0 - 2026-07-14
- Flash-attention training path: a Metal forward and backward that keep O(N) saved state
  instead of the O(N²) score matrix. At 8192-token context on Qwen3-8B-4bit it roughly halves
  the train-step peak memory. On a 32 GB machine the maximum trainable context is near-tied
  with stock attention, because this path is capped by a kernel launch-safety budget rather
  than by memory. That cap comes from kernel launch throughput and does not depend on RAM:
  extra memory raises stock attention's memory-bound ceiling, while the flash path stays near
  10k until faster dK/dV backward kernels or new launch-budget evidence lift it.
  *Corrected 2026-11-13:* the "roughly halves" comparison, the "near-tied" maximum trainable
  context and the "near 10k" context figure are withdrawn. The July 2026 records in
  `evidence/2026-07-run-records/` include whole steps and a context sweep, with the caveats
  listed there; none of them holds the "near 10k" figure. The README gives the
  op-level attention records and no whole-step figure for switching attention.
  *Updated 2026-11-14:* in the 2026-07-11 sweep (`evidence/2026-07-run-records/`), flash
  attention completed up to 9,984 tokens, then was refused at 10,240 by that build's launch
  budget. Stock attention completed up to 9,728 (27.5445 GiB, above the 24.96 GiB wired limit
  the record shows) and was stopped by the memory watchdog from 9,984. The two arms show no
  measured tie, and the sweep holds no completed 10,240-token flash point. The "near 10k"
  stop point came from a launch check that 0.3.0 retired, and it depends on the kernel speed
  measured at launch, so it is not a memory or context limit. The figures stay withdrawn.
- `enable_flash_attention` wrapper for the Llama (full-attention) and Qwen3 families, with
  typed refusals for the cases a causal training path does not serve.
- Flash-aware RAM-fit planner (`plan --attention flash`).
- Device-relative memory safety net: an active-memory ceiling scaled to the machine's RAM, a
  watchdog that aborts a runaway before it can panic the machine, and a too-crowded refusal,
  all rank-local for `mx.distributed`.
- Community benchmark contribution kit (`mlx-train-perf contribute`) and an aggregated
  community table in the README.

### 0.1.0 - 2026-07-08
- Fused, logit-free linear-cross-entropy Metal kernel (forward), with a chunked pure-MLX
  fallback and a materialized correctness oracle.
- Quantized (4-bit group-size-64) head support.
- mlx-lm training adapter, RAM-fit planner, and benchmark harness.

## Planned

### Flash attention for Qwen 3.5's full-attention layers
The flash kernels don't cover this family's attention block — a different head dimension
and a differently shaped block. Those layers stay on stock attention until the kernels
grow that coverage.

### Sequence packing for Qwen 3.5
Packing threads its segment mask through the flash-attention wrapper, which doesn't wrap
GatedDelta layers. Extending packing to this family needs a segment carrier the recurrent
training path understands too.

### Faster dK/dV backward kernels
A register-scheduling change to the dK/dV backward Metal kernel (interleaving the key-tile
work to lower register pressure) is the next lever on the flash path's throughput. This is a
speed item. It does not touch memory or the context ceiling, which 0.3.0 already freed from
the launch-safety cap.

### Fused backward kernel for the loss
The loss ships a fused forward paired with a proven chunked backward. A fully fused backward
kernel is a further memory reduction for the loss layer itself.

## Not doing
- Trainer UX or a training-loop framework. That is the lane of tools like mlx-lm-lora and
  mlx-tune; this project is a layer they can import.
- Non-Apple-Silicon backends.
