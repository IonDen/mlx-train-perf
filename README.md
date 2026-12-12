# mlx-train-perf

[![PyPI version](https://img.shields.io/pypi/v/mlx-train-perf.svg)](https://pypi.org/project/mlx-train-perf/)
[![Python versions](https://img.shields.io/pypi/pyversions/mlx-train-perf.svg)](https://pypi.org/project/mlx-train-perf/)
[![License: MIT](https://img.shields.io/pypi/l/mlx-train-perf.svg)](https://github.com/IonDen/mlx-train-perf/blob/main/LICENSE)

Fine-tuning with [MLX](https://github.com/ml-explore/mlx) on an Apple Silicon Mac can run out of memory partway through, and you cannot tell beforehand whether your settings will fit.

You need `mlx-train-perf` if you fine-tune with [mlx-lm](https://github.com/ml-explore/mlx-lm) and hit memory limits, or maintain an MLX trainer. It adds these to mlx-lm's LoRA training (small add-on weights on a frozen model):

- A fused loss that never builds the logits (the full table of next-token scores).
- A planner that checks a run fits your RAM before you download the weights.
- A training path for the GatedDelta (linear-attention) layers of Qwen 3.5.
- Sequence packing, which fills each training row with several short examples.
- One command to benchmark your Mac and share the result.

## Try it

```bash
pip install mlx-train-perf huggingface_hub
hf download mlx-community/Qwen3-8B-4bit config.json --local-dir ./Qwen3-8B-4bit
mlx-train-perf plan --config ./Qwen3-8B-4bit/config.json --batch 1 --seq-len 4096 --lora-rank 8
```

The `hf download` line fetches only the model's `config.json`, about 1 kB; for another model, use its `config.json`. The `plan` command loads no weights and prints whether the run fits your memory, with the peak it predicts.

Requires Apple Silicon, Python 3.11 or newer and mlx 0.32.0 or 0.32.5 (a fresh install gets 0.32.5; 0.32.1 to 0.32.4 are not admitted). The mlx and mlx-lm versions each part is verified on are listed on [the trainer-authors page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/for-trainer-authors.md#if-you-maintain-a-trainer).

## Does this help me?

Including the cases where it does not. The figures behind each row are on [the walkthroughs page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/walkthroughs.md).

| What you are hitting | Does this help? |
|---|---|
| The truncation warning ("Some sequences are longer than 2048 tokens"), on examples you would rather keep whole | Yes. Raise `max_seq_length`. On mlx 0.32.0, also use the flash-attention path. On mlx 0.32.5, keep stock attention for unpacked training: on mlx 0.32.4 and 0.32.5, unpacked training ran about 15 to 17% slower with flash attention than with stock attention, at about the same peak memory. That rests on one 8,192-token pair per mlx version (figures under "Flash attention"). This library's packed loss needs `enable_flash_attention(..., packed=True)`. |
| You raised `max_seq_length` and the run died or the machine locked up | Partly. The fused loss lowers the step's peak on mlx 0.32.0 and 0.32.5, and the flash path lowers the attention part on mlx 0.32.0. On 0.32.0 the whole step on stock attention was not measured. Ask the planner whether your shape fits. |
| An instruction dataset of short examples, and training crawls while the GPU looks idle | On mlx 0.32.0, yes: packing carried about 3× more real tokens per second on an Alpaca sample at batch 1. On mlx 0.32.5 the best packed run was about 7% faster than the best unpacked run, but the two differ in packing, attention and loss, so no lead is claimed. |
| You want to know whether a config fits before spending an hour finding out | Yes. `mlx-train-perf plan` answers without loading the model. |
| Everything already fits at the 2048 default | Not for the memory work. Packing can still help if your examples are short. |
| Memory that climbs across iterations at a fixed shape | No. That is a leak somewhere else; these kernels change what one step allocates, not what accumulates between steps. |
| Gemma, Phi, or a model that mixes full attention with sliding-window layers | It depends on the part. The loss adapter and the flash-attention wrapper refuse these architectures up front. `mlx-train-perf plan` does not check, and its estimate ignores the window. |
| Mistral | Yes. mlx-lm maps the `mistral` model type onto its llama module (`MODEL_REMAPPING`), and the loss adapter and the flash-attention wrapper both accept that module. |
| Qwen 3.5, which mixes full attention with GatedDelta (linear-attention) layers | Partly. The GatedDelta layers get a training path; the full-attention layers stay on stock attention, and packing and the planner don't cover this family yet. |
| Inference or serving speed | No. This is training only. |

## Use it with mlx-lm

The mlx-lm adapter needs the `mlx-lm` extra, which also needs `transformers>=5.17.0`. Its mlx-lm range (`>=0.31.3,!=0.32.0.*,!=0.32.1.*,<0.33`) admits the checked versions, 0.31.3 and 0.32.2, and any later 0.32.x, which is checked when used: the loader refuses if mlx-lm's path helper is gone, and GatedDelta training compares the mlx-lm code it copies. mlx-lm 0.32.2 needs mlx 0.32.2 or newer, so it runs with mlx 0.32.5. For Qwen 3.5, `make_loss_fn` works on both. GatedDelta training is verified on mlx 0.32.0 with mlx-lm 0.31.3 only, and elsewhere it refuses unless you pass `allow_unverified_mlx=True` (see "GatedDelta training for Qwen 3.5" below).

There is no flag to add to `mlx_lm.lora`. These parts attach to a loaded model object, so you call mlx-lm's `train()` from a short Python script instead of the command line.

```bash
pip install "mlx-train-perf[mlx-lm]"
```

```python
import mlx.core as mx
from mlx_lm import load
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_train_perf.adapters.mlx_lm import make_loss_fn

model, tokenizer = load("mlx-community/Qwen3-8B-4bit")
model.set_dtype(mx.bfloat16)  # 4-bit checkpoints compute in fp16; the kernels need bf16/fp32
# ... freeze the base model and apply linear_to_lora_layers as in a normal mlx-lm LoRA run ...
# opt is your optimizer and ds your training dataset

args = TrainingArgs(batch_size=1, max_seq_length=2048, grad_checkpoint=True, iters=600)
train(model=model, optimizer=opt, train_dataset=ds, args=args,
      loss=make_loss_fn(model, impl="auto"))
```

Worked examples for long examples, short examples and the planner are on [the walkthroughs page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/walkthroughs.md).

## The parts

### Fused loss

For a large vocabulary, the logits tensor is the biggest single allocation in a training step. `make_loss_fn` computes the loss and its gradient in a Metal kernel that never builds it. It needs bf16 or fp32 hidden states. With `impl="auto"` it raises an error that names the reason if it cannot use the kernel (an mlx version this release does not admit, an unsupported head, fp16 hidden states), and it never falls back silently. How it works, the measurements and the `impl` choices are on [the fused loss page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/fused-loss.md).

<p align="center">
  <img src="https://raw.githubusercontent.com/IonDen/mlx-train-perf/main/docs/images/training-step-memory.svg" alt="Peak memory of one training step on Qwen3-8B-4bit QLoRA (LoRA rank 8, batch 1, gradient checkpointing, bf16), flash attention on both arms, measured on mlx 0.32.0, with the fused loss against mlx-lm's stock loss. At 2,048 tokens: 7.08 against 7.80 GiB. At 8,192 tokens: 12.75 against 15.92 GiB. At 10,240 tokens: 14.80 against 18.76 GiB. At 12,288 tokens: 16.85 against 21.61 GiB." width="720">
</p>

On mlx 0.32.0, the fused loss lowers the peak of one Qwen3-8B-4bit step at every length measured, and the gap grows with the sequence. Each point is one run per arm; the records and their caveats are on [the flash-attention page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/flash-attention.md), and the rerun commands on [the benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md). All four points come from development checkouts that do not identify the exact code revision, and the 10,240 fused-loss run recorded less free memory than expected, which can slow a run.

On mlx 0.32.5, at 8,192 tokens with stock attention, the fused loss peaked at 11.14 GiB against 13.30 GiB with mlx-lm's stock loss, and ran about 5% slower in this one run (99.46 against 105.05 tokens per second). It is one run per arm; [the benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325) has the setup, the other 0.32.5 runs and their records.

### Flash attention

`enable_flash_attention(model, seq_len=..., batch_size=...)` is opt-in and swaps each layer's attention for a path that never builds the quadratic score matrix. It works on Llama, Qwen2 and Qwen3 only, and refuses the cases in the refusal table on the flash-attention page below. Match `seq_len` and `batch_size` to your training shape, or you get a one-time stall. The swap happens in place with no undo, and it is for training only, so reload the model for inference.

How much it helps depends on your mlx version and your mask. On mlx 0.32.0, stock attention's training memory grows with the square of the sequence length, and the flash path avoids that. On mlx 0.32.4 and 0.32.5, unpacked training at 8,192 tokens ran about 15 to 17% slower with flash attention than with stock attention, at about the same peak memory (one run per arm on each version, and the 0.32.4 flash run recorded less free memory than expected; each pair's setup is on [the benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325)). So turn flash on for unpacked training on mlx 0.32.0 only. This library's packed loss needs it on every mlx version this release supports (0.32.0 and 0.32.5). The flash path refuses other versions; this release does not admit 0.32.4, whose rows used a measurement-only override. The measurements, the mlx 0.32.4 comparison and the refusal table are on [the flash-attention page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/flash-attention.md); the background is on [the long-context history page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/long-context-history.md).

### Sequence packing

Packing is opt-in. It concatenates many short examples into fixed-length rows, with an attention mask that keeps them independent. The library's packed loss needs `enable_flash_attention(..., packed=True)`, with `seq_len` set to the pack length and `batch_size` to your training batch. The pack length must not exceed the model's trained context. Dataset items are `(tokens, offset)` pairs, where the offset is the prompt length. `make_packed_loss_fn` refuses to build without that call, and packing does not cover Qwen 3.5. The recipe and the measurements are on [the sequence-packing page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/sequence-packing.md), and the mlx 0.32.5 runs are on [the benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325), with [their records](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.5-run-records/packing-2026-12-11).

### GatedDelta training for Qwen 3.5

For Qwen 3.5, which mixes full-attention layers with GatedDelta layers, `enable_gated_delta_training` gives the GatedDelta layers a training path. It is opt-in. The GatedDelta layer's parity tests fail on mlx 0.32.4 and later, so this path is verified on mlx 0.32.0 with mlx-lm 0.31.3 only. Elsewhere it refuses, unless you pass `allow_unverified_mlx=True` and accept the risk. With that opt-in it warns in both cases: on an mlx version that is not verified, and on mlx-lm code that differs from 0.31.3.

```python
from mlx_train_perf.recurrent import enable_gated_delta_training
from mlx_train_perf.adapters.mlx_lm import make_loss_fn

enable_gated_delta_training(model, impl="chunked")
loss = make_loss_fn(model, impl="auto")
```

The full-attention layers stay on stock attention. There is no packing and no planner support, the MoE variant and `qwen3_next` refuse, and the path is training only. The coverage table and the retrace note are on [the GatedDelta page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/gated-delta.md).

### Casting a 4-bit checkpoint

If you cast a 4-bit checkpoint, use the model's own `cast_predicate` first: `model.set_dtype(mx.bfloat16)` downcasts `A_log`, and `enable_gated_delta_training` then refuses the forward with an error. The cast code is on [the GatedDelta page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/gated-delta.md#casting-a-4-bit-checkpoint).

### RAM-fit planner

`mlx-train-perf plan` reads a model's `config.json`, loads no weights, and says whether a run fits your memory. It can also search for the longest sequence or largest batch that fits.

```bash
mlx-train-perf plan --config path/to/config.json --batch 1 --seq-len 4096 --lora-rank 8
mlx-train-perf plan --config path/to/config.json --batch 1 --lora-rank 8 --attention flash --max-seq
```

The estimate errs high on purpose. The flash fit was validated from 2,048 to 12,288 tokens; the default stock-attention fit comes from runs at 1,024 to 8,448 tokens. The estimate extrapolates beyond either range. It refuses hybrid attention and recurrent configs such as Qwen 3.5, and it does not check Gemma, Phi or sliding-window models. On an mlx outside 0.31.2 and 0.32.0 a stock-attention estimate comes with a `CalibrationWarning`. The estimate counts MLX active memory, so bound the allocator's cache with `mx.set_cache_limit(...)` if you budget full footprint. If you use `mx.set_wired_limit`, keep it strictly below the working set Metal recommends. The rest, including `mlx_train_perf.memfit` for your own pipeline, is on [the planner page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/planner.md).

### For trainer authors

The parts work without mlx-lm. `mlx` is the only runtime dependency, and `mlx-lm` is an optional extra for the adapter and the model wrappers. `linear_cross_entropy`, `flash_attention` and `chunked_gated_delta` are pure functions that mutate nothing. The `enable_*` wrappers swap layers in place with no undo, and they refuse a KV cache. Signatures and what you take on are on [the trainer-authors page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/for-trainer-authors.md).

### Memory guard

Benchmark and contribution runs sit under a memory guard. It aborts a run when active memory reaches a ceiling set from your RAM, and it refuses to start when less than a quarter of RAM is available. A breach ends the run. How it works, and what changes for multi-node jobs, is on [the memory-safety page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/memory-safety.md).

An external supervisor, [mlx-guard](https://github.com/IonDen/mlx-guard), can also watch each benchmark condition from outside the process. It is off unless `guard=` is passed, and it is a Python API on `run_conditions` only (the CLI and scripts do not expose it). Set its footprint limit at or above the in-process ceiling and well under physical RAM; the other limits and the roll-back (drop `guard=` or uninstall the extra) are on [the memory-safety page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/memory-safety.md). The extra pins `mlx-guard==0.3.0` exactly:

```bash
pip install "mlx-train-perf[guard]"
```

## Supported models

- Architectures: Llama (Mistral loads through mlx-lm's llama module), Qwen2 (the Qwen2.5 family) and Qwen3, for the loss adapter and the flash-attention wrapper. Qwen 3.5 works with the loss adapter and its own GatedDelta path, but not the flash-attention wrapper, packing or the planner. Other families raise a typed error.
- Quantization: 4-bit group-size-64 (the mlx-community QLoRA default), or a dense fp32/bf16 head.
- Training: LoRA and QLoRA. The planner also estimates full fine-tuning, but that is not the case this library is tuned for.
- Hardware: Apple Silicon.

## Community benchmarks

The numbers in this README come from one M1 Max (32 GB), the machine this library is developed on. To measure your own Mac and add a row below:

```bash
mlx-train-perf contribute --tier quick   # ~1-5 min; --tier full loads a model, ~1-2 h
```

It detects your machine, picks shapes for its RAM, runs the committed benchmarks under the same memory guard, and writes one result file plus a ready-to-paste PR. The submission steps are in [community-benchmarks/README.md](https://github.com/IonDen/mlx-train-perf/blob/main/community-benchmarks/README.md). Each row is measured on the contributor's own hardware and reported as-is, and nothing is extrapolated to machines no one has run. The commands for each family of figures are on [the benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md).

<!-- community-benchmarks:table -->
| Chip | RAM (GB) | mlx | Tier | Loss kernel peak (GB) | Attn flash 2x ratio | Train tok/s (flash) | PR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Apple M1 Max | 32 | 0.32.0 | quick | 0.0006 | 3.06 | — | — |
<!-- /community-benchmarks:table -->

A dash means not measured. The "Loss kernel peak" column is the marginal peak, the memory the loss call adds on top of what was already held, not the step's total peak. The 3.06 is how the flash attention peak grows from 4,096 to 8,192 tokens, where the target for linear memory is about 2. A second benchmark reads 2.53 for the same op; see [the benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md).

## Research

The research behind this library is published at [ineshin.space](https://ineshin.space).

## Questions and bugs

Questions and results go to [GitHub Discussions](https://github.com/IonDen/mlx-train-perf/discussions); bugs go to [Issues](https://github.com/IonDen/mlx-train-perf/issues).

## License

MIT. See [LICENSE](https://github.com/IonDen/mlx-train-perf/blob/main/LICENSE).
