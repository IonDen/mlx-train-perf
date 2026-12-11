# Flash attention

This page covers the flash-attention training path: what it saves on mlx 0.32.0, how the gap narrows on mlx 0.32.4 (a version this release does not admit, so the flash path refuses it), the measurements, the cases it refuses, and how to turn it on.

## Flash-attention training path

Opt-in, added in 0.2.0. mlx 0.32.4 made stock attention lighter on memory for causal calls (measured) and, per the MLX source, for calls with no mask (not measured). At 8,192 tokens with a causal mask, the flash path's advantage narrows to 1.14× on that version: one attention forward plus backward peaks at 0.682 GiB with stock attention against 0.596 GiB with flash (op level). With a packed mask (passed in as an array), stock attention stays quadratic and the flash path keeps a large advantage. The training-step figures below were measured on mlx 0.32.0 and apply to that version. The fused loss and sequence packing are unaffected. The flash path is verified on mlx 0.32.0 and 0.32.5 (with mlx-lm 0.31.3, and 0.32.2 on 0.32.5) and refuses other versions; this release does not admit mlx 0.32.4.

Which mode to use, by mlx version and mask:

| | unpacked (causal mask) | packed (array mask) |
|---|---|---|
| mlx 0.32.0 | Turn flash on. Stock attention's memory grows with the square of the length. | The library's packed loss requires flash: `enable_flash_attention(..., packed=True)`. |
| mlx 0.32.5 | Leave flash off. It ran slower at about the same peak memory (below), on one 8,192-token pair per mlx version. | The packed loss requires flash, as on 0.32.0. |

On mlx 0.32.4 and 0.32.5, unpacked training at 8,192 tokens ran about 15 to 17% slower with flash attention than with stock attention, one run per arm each, at about the same peak memory. The 0.32.4 pair ran on 2026-12-04 (mlx-lm 0.31.3, the same Mac, package at commit 3d467cc), and its flash run recorded less free memory than expected (other programs were running), which can slow a run. The 0.32.5 runs (mlx-lm 0.31.3, M1 Max 32 GB, 2026-12-11, package at commit 13e5efb, Qwen3-8B-4bit, LoRA rank 8, batch 1) read 82.73 tokens per second for flash against 99.46 for stock attention, both with the fused loss, at a 11.14 GiB peak each. The 0.32.5 records are in [`evidence/mlx-0.32.5-run-records/attention-pair-2026-12-11/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.5-run-records/attention-pair-2026-12-11), and the 0.32.4 pair is in [`evidence/mlx-0.32.4-run-records/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.4-run-records). The [benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325) has the full table. The slowdown is reported here, not explained.

The upstream change is [ml-explore/mlx#4563](https://github.com/ml-explore/mlx/pull/4563), "Adding VJP for the scaled dot product attention.", by @tpegolotti, released in mlx 0.32.4. The recorded benchmark below measured two cases on mlx 0.32.4: a causal mask, where stock attention is much lighter, and a packed mask, where it stays quadratic. It did not measure attention with no mask. In the MLX source, the lighter path applies to any call with no mask passed in as an array, and part of the drop may come from the forward, which also changed during training; the split was not measured.

### Attention memory on mlx 0.32.0 and 0.32.4

Marginal peak memory of one attention forward plus backward, in GiB (`scripts/bench_attention_marginal.py`: bf16, head_dim 128, 32 query and 8 KV heads, median of 3 calls after a warm-up; M1 Max 32 GB, macOS 27.0.1):

| causal, tokens | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|
| stock attention, mlx 0.32.0 | 0.241 | 0.848 | 3.219 | 12.532 |
| stock attention, mlx 0.32.4 | 0.270 | 0.329 | 0.446 | 0.682 |
| flash attention, mlx 0.32.0 and 0.32.4 | 0.059 | 0.118 | 0.235 | 0.596 |

At 8,192 tokens, stock attention on 0.32.4 peaks at 0.682 GiB against the flash path's 0.596 GiB (1.14×). On 0.32.0 it peaks at 12.532 GiB against 0.596 GiB (21×).

A packed batch, where each token attends only within its own example, is different. A block-diagonal mask has to be passed to stock attention as a materialized `(N, N)` array, and on mlx 0.32.4 that backward still grows quadratically. Flash keeps its memory advantage for packed batches, at about 0.6 GiB against 12.47 GiB at 8,192 tokens (about 19–21× less):

| packed, tokens | 4,096 | 8,192 |
|---|---|---|
| stock attention, mlx 0.32.0 and 0.32.4 | 3.203 | 12.469 |
| flash attention, mlx 0.32.0 | 0.235 | 0.596 |
| flash attention, mlx 0.32.4 | 0.235 | 0.659 |

The packed flash figure at 8,192 tokens is 0.596 GiB in the recorded run on mlx 0.32.0 and 0.659 GiB in the recorded run on 0.32.4. The recorded dK/dV range count (two) and tile are the same in both records. The cause of the roughly 64 MiB difference is not identified. The stock packed arm also builds a `(1, 1, N, N)` boolean mask, 64 MiB at 8,192 tokens, which is counted before the measured window and is not part of the marginal figure.

The mlx 0.32.4 rows are maintainer measurements. All mlx 0.32.4 rows, stock and flash, were taken with the script's measurement-only override, running this repository's source in an mlx 0.32.4 environment. The rows were taken while 0.32.4 was not admitted, and this release does not admit it either, so the flash path still refuses it. The override is not an option for users.

Reproduce the 0.32.0 tables on an mlx 0.32.0 install with `python scripts/bench_attention_marginal.py --mode causal packed`. The timings the script records are not a speed comparison, and nothing in this section makes an attention speed claim.

### Flash-attention figures measured on mlx 0.32.0

On mlx 0.32.0, `mx.fast.scaled_dot_product_attention` uses its memory-light fused kernel only when no gradient is taken. Under `mx.grad` or `value_and_grad` the whole call falls back to unfused operations: the forward builds the `(N, N)` score matrix and the backward is O(N²) through it. At long sequences that fallback is what sets the attention op's peak.

0.2.0 adds a flash-attention path with a Metal forward *and* a Metal backward, neither of which materializes the score matrix. It keeps O(N) saved state — the attention output and the log-sum-exp — and recomputes the tiles it needs. You switch it on per model with `enable_flash_attention` and train exactly as before.

What flash attention saves on mlx 0.32.0 is measured at the op level in the [attention memory tables](#attention-memory-on-mlx-0320-and-0324) above: one attention forward plus backward at 8,192 tokens peaks at 12.532 GiB with stock attention and 0.596 GiB with flash, and with a packed mask 12.469 against 0.596 GiB.

At the training-step level, the runs these docs report on Qwen3-8B-4bit (LoRA rank 8, batch 1, gradient checkpointing on, bf16, mlx 0.32.0) use flash attention on both arms, so they compare the two losses and not the two attention paths. Total peak memory of one step:

| tokens | flash attention, fused loss | flash attention, mlx-lm's stock loss |
|---|---|---|
| 2,048 | 7.08 GiB | 7.80 GiB |
| 8,192 | 12.75 GiB | 15.92 GiB |
| 10,240 | 14.80 GiB | 18.76 GiB |
| 12,288 | 16.85 GiB | 21.61 GiB |

The 2,048 and 8,192 token rows come from [`_artifacts/bench_train_step_flash/`](https://github.com/IonDen/mlx-train-perf/tree/main/_artifacts/bench_train_step_flash) (`total_peak_gb`; M1 Max 32 GB, macOS 26.5.1, with the chip and run date added by hand after the run) and the other two from [`_artifacts/calib_050/`](https://github.com/IonDen/mlx-train-perf/tree/main/_artifacts/calib_050), both produced by `scripts/bench_train_step.py` with development checkouts of the package that do not identify the exact code revision. The 10,240-token fused-loss run recorded that the machine had less free memory than expected (other programs were running), which can slow a run; the peaks are the run's own. At 8,192 tokens the marginal peaks, the memory a step adds on top of what was already held, are 8.37 GiB (fused loss) and 11.54 GiB (stock loss).

The July 2026 records in [`evidence/2026-07-run-records/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/2026-07-run-records) include whole training steps on stock attention and on flash attention. Those pairs come from different sessions (one launch of a script) and code revisions, and some carry memory warnings, so these docs give no step-level figure for what switching attention alone saves. The note there lists the caveats.

On mlx 0.32.0, the flash attention op timed alone at the flagship shape (batch 1, 32 query / 8 KV heads, 8192 tokens, head_dim 128) takes 0.183 s forward and 0.573 s backward (one quick-tier session on a development build, three repetitions; the stock op at 8,192 tokens aborted in that session, so the record has no stock timing to compare with; `scripts/bench_attention_op.py`; the `attention_op` entry `flash_n8192` in [community-benchmarks/apple-m1-max-32gb-2026-07-13.json](https://github.com/IonDen/mlx-train-perf/blob/main/community-benchmarks/apple-m1-max-32gb-2026-07-13.json), macOS 26.5.2). In that record its peak grows 2.00× from 2,048 to 4,096 tokens and 3.06× from 4,096 to 8,192 (`fwdbwd_peak_gb`). The marginal benchmark in the table above agrees with that record at 2,048 and 4,096 tokens but reads 0.596 GiB at 8,192 tokens (2.53× over 4,096), against 0.721 GiB here. The difference is 0.125 GiB, and no published run isolates the cause. [When the bottleneck moved](https://ineshin.space/papers/when-the-bottleneck-moved/) has the full measurement, including what stock attention does on a 32 GB machine once it starts paging.

### Throughput of the fused loss under flash attention

All figures in this subsection are from mlx 0.32.0 and come from the records named in [the fused loss section](https://github.com/IonDen/mlx-train-perf/blob/main/docs/fused-loss.md#the-fused-cross-entropy-loss). The median tokens per second of the fused cross-entropy against mlx-lm's stock cross-entropy, both under flash attention, are 0.93× at 2,048 tokens on Qwen3-8B (85.515 against 91.831) and 0.92× on Llama-3.2-3B, and 1.05× at 8,192 tokens on Qwen3-8B (71.860 against 68.473) and 0.97× on Llama-3.2-3B. The Qwen3-8B stock-loss run at 8,192 tokens slowed from step 9, so that 1.05× is the least reliable of the four. The Qwen3-8B runs at the longer lengths in `_artifacts/calib_050/` are single runs: 66.971 against 68.841 at 10,240 tokens (0.97×) and 63.301 against 42.131 at 12,288 tokens (1.50×). The 10,240-token fused-loss run recorded the low free memory mentioned above. The 12,288-token fused-loss run also slowed late, from about 63 tokens per second to about 40 in steps 17 to 20, and the pair was not repeated, so read the 1.50× with care. The loss values match to bf16 tolerance, with a worst per-step difference of 2.4e-3 across the six 20-step pairs. The July 2026 records in [`evidence/2026-07-run-records/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/2026-07-run-records) include stock-attention and flash-attention steps. Those pairs come from different sessions (one launch of a script) and code revisions, and some carry memory warnings, so these docs give no throughput cost for switching from stock to flash attention. The note there lists the caveats.

### When it refuses

`enable_flash_attention` is causal-only and training-only, and it refuses anything outside that up front rather than failing mid-run:

| Condition | When | Error |
|---|---|---|
| Model family other than Llama, Qwen2, or Qwen3 | at enable | `UnsupportedAttentionError` |
| Sliding-window or mixed attention (`layer_types` not all `full_attention`) | at enable | `UnsupportedAttentionError` |
| `head_dim` outside {64, 96, 128} | at enable | `UnsupportedAttentionError` |
| Non-zero attention dropout | at enable | `UnsupportedAttentionError` |
| An array attention mask (sliding-window or additive) | first attention call | `AttentionInputError` |
| A KV cache present (inference) | first attention call | `AttentionInputError` |

### Turning it on

```python
from mlx_train_perf.attention import enable_flash_attention

enable_flash_attention(model, seq_len=8192, batch_size=1)
```

Call it in place on a loaded model, after you set the compute dtype and before you build the loss and call `train`. mlx-lm's `train` wraps the step in `mx.compile`, and the kernel calibrates itself with a one-time host-synced timing probe. Passing `seq_len` (and `batch_size`) runs that calibration up front, at your training shape, so the compiled step traces with warm caches. Match them to the shape you actually train: `batch_size` defaults to 1 and must equal your training batch. If a compiled `train` traces at a shape the caches were not warmed for, the calibration runs once inside the traced region instead — the run completes, but the timing probe executes on a machine mid-trace rather than in the controlled up-front window (measured on mlx 0.32.0: a one-time stall, not a crash). Omit the hints and the call still succeeds — eager and `mx.grad` callers calibrate lazily on the first attention call — but a compiled `train` run should always pass them for calibration fidelity.
