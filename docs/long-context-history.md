# Why long sequences were hard on MLX 0.32.0

This page covers the background on why attention memory limited training length on mlx 0.32.0, what changed in mlx 0.32.4, and how this library's launch-safety budget for the flash path came and went.

### The problem, in mlx-lm's own words

If a fine-tune does not fit in memory, mlx-lm's [LoRA guide](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) offers five remedies. The fourth is:

> Longer examples require more memory. If it makes sense for your data, one thing you can do is break your examples into smaller sequences when making the `{train, valid, test}.jsonl` files.

And if you leave `max_seq_length` at its default of 2048 while your data is longer than that, the trainer does it for you:

```
[WARNING] Some sequences are longer than 2048 tokens. The longest sentence 6144 will be
truncated to 2048. Consider pre-splitting your data to save memory.
```

That advice is correct, and it means training on the first 2048 tokens of every contract, transcript, or source file and discarding the rest. The advice exists because, up to mlx 0.32.0, MLX's single-kernel attention ran only when no gradient was taken ([per the MLX 0.32.0 source](https://github.com/ml-explore/mlx/blob/v0.32.0/mlx/backend/metal/scaled_dot_product_attention.cpp#L601-L604)). During training (under `mx.grad` or `value_and_grad`) the call fell back to plain matrix operations, so the forward built the full `(N, N)` score matrix and the backward differentiated through it. An MLX maintainer put it plainly while [closing an out-of-memory report](https://github.com/ml-explore/mlx/issues/3539#issuecomment-4445752643), at a time when that was true:

> The RAM needed for training grows quadratically as sequence length increases, so I'm afraid the OOM is not something we can simply solve.

MLX has since addressed this for attention with no mask passed in as an array (MLX also accepts the string "causal"), that is, causal attention (measured) or no mask at all (per the MLX source, not measured). mlx 0.32.4 added a fused backward pass for `mx.fast.scaled_dot_product_attention`. The forward also changed during training, so part of the memory drop may come from it; the split was not measured. The backward works in score tiles of up to 1,024 × 1,024 per head, for supported head sizes and dtypes, so it never holds the full score matrix above 1,024 tokens ([ml-explore/mlx#4563](https://github.com/ml-explore/mlx/pull/4563), "Adding VJP for the scaled dot product attention.", by @tpegolotti). A mask passed in as an array, such as the block-diagonal mask that packing builds, still falls back to the plain path and stays quadratic. This library's flash-attention path keeps O(N) state for the architectures it supports; on mlx 0.32.0 the op-level records show what that saves (12.532 GiB with stock attention against 0.596 GiB with flash for one forward plus backward at 8,192 tokens), and the figures below are labeled with the mlx version they were measured on. This release admits mlx 0.32.0 and 0.32.5, not 0.32.4. On mlx 0.32.5 (mlx-lm 0.31.3, M1 Max 32 GB, 2026-12-11, package at commit 13e5efb, one run per arm), a Qwen3-8B-4bit step at 8,192 tokens peaked at 11.14 GiB with flash attention and at 11.14 GiB with stock attention, both with the fused loss, and flash ran about 17% slower ([figures](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325); [records](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.5-run-records/attention-pair-2026-12-11)).

The fused loss and sequence packing are unaffected by it.

### What it changes: memory at long context

0.2.0 shipped this path with a launch-safety budget that capped context before memory did. That budget turned out to be guarding the wrong unit: the GPU watchdog acts on a single Metal command buffer, not a chain of them, and 0.3.0 measures the margin against the right thing (`scripts/probe_command_buffer_packing.py`; the reasoning is in [How MLX packs Metal command buffers](https://ineshin.space/papers/how-mlx-packs-metal-command-buffers/)).

With that cap gone, the flash path is bound by memory, the same thing that bounds stock attention, and it needs far less of it: it holds O(N) saved state where stock attention on mlx 0.32.0 holds the O(N²) score matrix. [The op-level tables on the flash-attention page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/flash-attention.md#attention-memory-on-mlx-0320-and-0324) show the size of that difference. These docs give no maximum-trainable-context figure for either path, because the context sweeps in [`evidence/2026-07-run-records/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/2026-07-run-records) carry caveats listed there. The longest completed step these docs report is 12,288 tokens, where a flash-attention step peaks at 16.85 GiB with the fused loss and 21.61 GiB with the stock loss (mlx 0.32.0, [`_artifacts/calib_050/`](https://github.com/IonDen/mlx-train-perf/tree/main/_artifacts/calib_050); single runs from a development checkout that does not identify the exact code revision, on an M1 Max 32 GB, with the chip and run date added by hand after the run). The 16,384-token attempts in the same directory did not finish: the fused-loss run hit its wall-time limit and the stock-loss run was refused because the machine was too crowded to start it safely.
