# Fused loss

This page covers how the fused cross-entropy loss works, the loss-layer and train-step measurements (mlx 0.32.0, plus one re-measurement on mlx 0.32.5 in the last paragraph of the measurements section; the fused loss is verified on mlx 0.32.0 and 0.32.5, with mlx-lm 0.31.3 and 0.32.2), and the `impl` choices.

## The fused cross-entropy loss

The idea is the same one behind [Cut Cross-Entropy](https://arxiv.org/abs/2411.09009) and [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) on the CUDA side, ported to a Metal kernel: compute the cross-entropy loss and its gradient without ever building the full `(N, V)` logits tensor. For a large vocabulary that tensor is the single biggest allocation in the training step, and it is pure waste. You only need the per-token loss and a gradient back into the hidden states.

Standard cross-entropy in a trainer materializes logits of shape `(batch·seq, vocab)`. At Qwen3-8B's vocabulary (151,936) and a 2048-token sequence, that is a tensor of about 0.58 GiB in bf16 (2,048 × 151,936 × 2 bytes), plus a gradient of the same shape in the backward pass. The fused kernel never allocates it: the forward regenerates logits in registers tile-by-tile over the vocabulary and returns three `N`-length arrays (the per-token NLL, the log-sum-exp, and the target logit); the backward recomputes the needed tiles instead of reading a stored matrix.

Measured in isolation on mlx 0.32.0, macOS 26.5.2, M1 Max 32 GB, at n=8192, V=151936, D=4096, bf16, with random inputs (seed 0), three runs and the median wall time. The numbers are in [community-benchmarks/apple-m1-max-32gb-2026-07-13.json](https://github.com/IonDen/mlx-train-perf/blob/main/community-benchmarks/apple-m1-max-32gb-2026-07-13.json), recorded on 2026-07-13 by the quick tier of `mlx-train-perf contribute` on a development build. `scripts/bench_loss_layer.py` runs the same grid through the same measurement code. Memory is in GiB (2^30 bytes). "Active before" is the memory already held when the measurement starts, "marginal peak" is what the call adds at its highest point, and "total peak" is the highest total.

| loss layer | active before | marginal peak | total peak | median forward wall |
|---|---|---|---|---|
| naive (materialized logits) | 5.8585 | 2.3184 | 8.1768 | 1.285595 s |
| kernel (this project) | 1.2218 | 0.0006 | 1.2224 | 2.104592 s |

The naive path's measurement starts with 4.6367 GiB more active memory than the kernel's, and the cause was not isolated, so the columns do not give a clean per-call ratio. The kernel's 0.0006 GiB reads as near zero at the record's four-decimal resolution. The fused forward takes 1.64× as long (2.104592 / 1.285595).

The default test suite checks the loss against mlx-lm's stock `default_loss` on small models through the chunked path. An opt-in smoke test checks the Metal kernel against it on a real Qwen2.5-0.5B checkpoint, with a tolerance of 4e-3.

Two sets of recorded train-step comparisons put the fused loss next to the stock loss in training. Both ran on mlx 0.32.0 with flash attention on both arms, for 20 steps, with development checkouts of the package that do not identify the exact code revision: Qwen3-8B-4bit on macOS 26.5.1 ([`_artifacts/bench_train_step_flash/`](https://github.com/IonDen/mlx-train-perf/tree/main/_artifacts/bench_train_step_flash)) and Llama-3.2-3B-Instruct-4bit on macOS 26.5.2 ([`_artifacts/bench_train_step_flash_llama3b/`](https://github.com/IonDen/mlx-train-perf/tree/main/_artifacts/bench_train_step_flash_llama3b)). The worst per-step loss difference across the six 20-step pairs (the 2,048 and 8,192 token pairs in the two folders above, plus the 10,240 and 12,288 token Qwen3-8B pairs in [`_artifacts/calib_050/`](https://github.com/IonDen/mlx-train-perf/tree/main/_artifacts/calib_050)) is 2.4e-3. In median tokens per second (the middle of the 20 timed steps), the fused loss ran at 0.93× (Qwen3-8B, 85.515 against 91.831) and 0.92× (Llama-3.2-3B) of the stock loss at 2,048 tokens, and at 1.05× (Qwen3-8B, 71.860 against 68.473) and 0.97× (Llama-3.2-3B) at 8,192 tokens. The Qwen stock-loss run at 8,192 tokens held about 72 tokens per second for its first eight steps, then varied between 44 and 70 from step 9, which pulls its median down; the record does not say why. Read the 1.05× with that in mind. In peak memory, the Qwen3-8B step with the fused loss peaks at 7.08 GiB against 7.80 GiB at 2,048 tokens and 12.75 against 15.92 GiB at 8,192 tokens.

Re-measured on mlx 0.32.5 (mlx-lm 0.31.3, M1 Max 32 GB, 2026-12-11, package at commit 13e5efb; Qwen3-8B-4bit, LoRA rank 8, batch 1, one run per arm), with stock attention at 8,192 tokens, the fused loss peaked at 11.14 GiB against 13.30 GiB with mlx-lm's stock loss (each record's `total_peak_gb`). It ran at 99.46 against 105.05 tokens per second, about 5% slower in this one run. [The benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325) has the table, and the records are in [`evidence/mlx-0.32.5-run-records/attention-pair-2026-12-11/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.5-run-records/attention-pair-2026-12-11). The 0.32.0 figures above keep their labels.

## Implementations

`impl` picks how the loss is computed. `"auto"` is the default and the one to use.

- `kernel` — the fused Metal kernel. `"auto"` resolves here when the mlx version is admitted and the head/dtype are supported (dense or tied fp32/bf16 head; 4-bit group-size-64 quantized head; hidden states in fp32 or bf16). It never materializes `(N, V)`.
- `chunked` — a pure-MLX fallback that processes the vocabulary in fixed tiles. No Metal kernel, works anywhere MLX does, uses more memory than `kernel` but far less than `naive`. This is also the backward path the kernel forward pairs with today.
- `naive` — materializes the full logits. It is the correctness oracle the other two are tested against, not something to train with.

`"auto"` never silently downgrades. If it cannot use the kernel (an mlx version this release does not admit, an unsupported head, fp16 hidden states) it raises a typed error naming the reason and the alternatives, so you always know which path ran.
