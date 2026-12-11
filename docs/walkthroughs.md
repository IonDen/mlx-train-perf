# Walkthroughs

This page covers the long form of the "does this help me?" table, with the figures behind each row (mlx 0.32.0, 0.32.4 and 0.32.5, as each row says), and three worked examples from start to finish.

## Does this help me?

Including the cases where it does not.

| What you are hitting | Does this help? |
|---|---|
| The truncation warning [quoted in the first walkthrough below](https://github.com/IonDen/mlx-train-perf/blob/main/docs/walkthroughs.md#long-examples-that-keep-getting-truncated), on examples you would rather keep whole | Yes. Raise `max_seq_length`, and use the fused loss. The attention advice depends on your mlx version. On mlx 0.32.0, use the [flash-attention path](https://github.com/IonDen/mlx-train-perf/blob/main/docs/flash-attention.md#flash-attention-training-path): one stock attention forward plus backward at 8,192 tokens peaks at 12.532 GiB against 0.596 GiB for flash (op level). On mlx 0.32.5, keep stock attention for unpacked training: on mlx 0.32.4 and 0.32.5, unpacked training ran about 15 to 17% slower with flash attention than with stock attention, at about the same peak memory. That rests on one 8,192-token pair per mlx version; [the benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325) gives each pair's date, mlx-lm version and commit, and notes the memory warning on the 0.32.4 flash run. Packed batches pass their mask in as an array and stay quadratic on stock attention, so this library's packed loss uses the flash path on every mlx version this release supports (0.32.0 and 0.32.5). On mlx 0.32.4, a version this release does not admit, stock attention was much lighter for causal calls (measured with a measurement-only override) and, per the MLX source, for calls with no mask (not measured). |
| You raised `max_seq_length` and the run died or the machine locked up | Partly. The fused loss lowers the step's peak. With flash attention on mlx 0.32.0, at 8,192 tokens, it takes the step from 15.92 to 12.75 GiB. On mlx 0.32.5 with stock attention at 8,192 tokens, it took the step from 13.30 to 11.14 GiB (mlx-lm 0.31.3, M1 Max 32 GB, 2026-12-11, package at commit 13e5efb, one run per arm). On 0.32.0 the whole step on stock attention was not measured. |
| An instruction dataset of short examples, and training crawls while the GPU looks idle | On mlx 0.32.0, yes. [Packing](https://github.com/IonDen/mlx-train-perf/blob/main/docs/sequence-packing.md#sequence-packing) carried about 3× more real tokens per second at the median step, or about 2.3× against the shortest unpacked step, on an Alpaca sample at batch 1 (mlx 0.32.0; the record does not name the chip, and M1 Max 32 GB is our statement; `scripts/bench_packed_training.py`). No long run was measured. The 0.32.5 row has a different baseline. There (mlx-lm 0.31.3, M1 Max 32 GB, 2026-12-11, package at commit 13e5efb, one run per arm), a packed 8,192-token row with flash attention and the fused loss ran at 123.2 real tokens per second against 115.4 for the best unpacked arm (batch 16, stock attention, stock loss). That is about 7% faster, but the arms differ in packing, attention and loss, so no lead is claimed ([table](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325)). |
| You want to know whether a config fits before spending an hour finding out | Yes. [`mlx-train-perf plan`](https://github.com/IonDen/mlx-train-perf/blob/main/docs/planner.md#ram-fit-planner) answers without loading the model. |
| Everything already fits at the 2048 default | Not for the memory work. Packing can still help if your examples are short. |
| Memory that climbs across iterations at a fixed shape | No. That is a leak somewhere else; these kernels change what one step allocates, not what accumulates between steps. |
| Gemma, Phi, or a model that mixes full attention with sliding-window layers | Depends on the path. The loss adapter and the flash-attention wrapper both refuse these architectures up front. `mlx-train-perf plan` does not carry the same check and returns an estimate instead of a refusal — fine for a config that turns out to be uniform full attention, wrong for one that genuinely mixes in sliding-window layers, since the estimate ignores the window. |
| Mistral | Yes. mlx-lm loads it as a llama-shaped model, so the loss adapter and the flash-attention wrapper already support it. |
| Qwen 3.5, which mixes full attention with GatedDelta (linear-attention) layers | Partly. [`enable_gated_delta_training`](https://github.com/IonDen/mlx-train-perf/blob/main/docs/gated-delta.md#gateddelta-training-for-qwen-35) gives the GatedDelta layers a training path; the full-attention layers stay on stock attention, and sequence packing and the RAM planner don't cover this family yet. It is verified on mlx 0.32.0 with mlx-lm 0.31.3 only: elsewhere it refuses unless you pass `allow_unverified_mlx=True`, and then it warns. The fused loss (`make_loss_fn`) works on Qwen 3.5 with mlx-lm 0.31.3 and 0.32.2. |
| Inference or serving speed | No. This is training only. |

The mlx 0.32.5 figures come from the runs of 2026-12-11 on [the benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325); their records are in [`evidence/mlx-0.32.5-run-records/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.5-run-records) (the [attention pair](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.5-run-records/attention-pair-2026-12-11) and the [packing set](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.5-run-records/packing-2026-12-11)). Every other number here comes from a script under `scripts/` and a record kept in the repository, all measured on one machine (an M1 Max, 32 GB; for the July 2026 records the chip and run date were added by hand after the run; macOS 26.5.x except where a figure says otherwise; the attention memory benchmark was run on macOS 27.0.1). The loss-layer figures are the recorded mlx 0.32.0 run (macOS 26.5.2) described in [the fused loss section](https://github.com/IonDen/mlx-train-perf/blob/main/docs/fused-loss.md#the-fused-cross-entropy-loss). The training-step figures are recorded mlx 0.32.0 runs under `_artifacts/` (macOS 26.5.1 and 26.5.2) named in that section and on [the flash-attention page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/flash-attention.md). The train-step and packing records were measured with development checkouts of the package and do not identify the exact code revision. The attention figures labeled 0.32.4 come from `scripts/bench_attention_marginal.py`; the [attention memory section](https://github.com/IonDen/mlx-train-perf/blob/main/docs/flash-attention.md#attention-memory-on-mlx-0320-and-0324) says how they were taken.

## Three situations, start to finish

### Long examples that keep getting truncated

What you run today:

```bash
mlx_lm.lora --model mlx-community/Qwen3-8B-4bit --train --data ./data \
    --batch-size 1 --grad-checkpoint
```

```
[WARNING] Some sequences are longer than 2048 tokens. The longest sentence 6144 will be
truncated to 2048. Consider pre-splitting your data to save memory.
```

Passing `--max-seq-length 8192` trades the truncation for a bigger step. The fused loss gives some of that memory back on every admitted mlx version. On mlx 0.32.5, a Qwen3-8B-4bit step at 8,192 tokens with stock attention peaked at 11.14 GiB with the fused loss against 13.30 GiB with mlx-lm's stock loss (LoRA rank 8, batch 1, mlx-lm 0.31.3, M1 Max 32 GB, 2026-12-11, package at commit 13e5efb, one run per arm). The fused loss ran about 5% slower in that run (99.46 against 105.05 tokens per second).

Attention is the second lever, and its advice depends on your mlx version. On mlx 0.32.0, one stock attention forward plus backward at 8,192 tokens peaks at 12.532 GiB against 0.596 GiB for the flash path (op level); with flash attention and the fused loss the step peaked at 12.75 GiB. The whole step on stock attention was not measured on 0.32.0. On mlx 0.32.5, leave stock attention on for unpacked training. On mlx 0.32.4 and 0.32.5, unpacked training at 8,192 tokens ran about 15 to 17% slower with flash attention than with stock attention, one run per arm each, at about the same peak memory (the 0.32.5 runs: same labels as above; the 0.32.4 pair and its caveats are on [the benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325)). The [flash-attention section](https://github.com/IonDen/mlx-train-perf/blob/main/docs/flash-attention.md#flash-attention-training-path) has the numbers.

For mlx 0.32.5, this is the whole recipe:

```python
import mlx.core as mx
from mlx_lm import load
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_train_perf.adapters.mlx_lm import make_loss_fn

model, tokenizer = load("mlx-community/Qwen3-8B-4bit")
model.set_dtype(mx.bfloat16)  # 4-bit checkpoints compute in fp16; the kernels need bf16/fp32
# ... freeze the base model and apply linear_to_lora_layers as in a normal mlx-lm LoRA run ...

args = TrainingArgs(batch_size=1, max_seq_length=8192, grad_checkpoint=True, iters=600)

train(model=model, optimizer=opt, train_dataset=ds, args=args,
      loss=make_loss_fn(model, impl="auto"))
```

`make_loss_fn` routes the loss through the fused kernel and frees the logit buffer. On mlx 0.32.0 only, add the second lever before the `train` call:

```python
from mlx_train_perf.attention import enable_flash_attention

enable_flash_attention(model, seq_len=8192, batch_size=1)
```

`enable_flash_attention` swaps each layer's attention for the O(N) path, which is what removes the quadratic attention backward at the op level on mlx 0.32.0 (see the [attention memory tables](https://github.com/IonDen/mlx-train-perf/blob/main/docs/flash-attention.md#attention-memory-on-mlx-0320-and-0324)). Either lever works without the other.

The elisions above are the parts of a stock mlx-lm LoRA run that do not change. [`examples/finetune_long_context.py`](https://github.com/IonDen/mlx-train-perf/blob/main/examples/finetune_long_context.py) is the same thing with nothing left out: argument parsing, dataset loading, the freeze and adapter setup, and adapter saving. It turns flash attention on by default, which is the right setting on mlx 0.32.0; on mlx 0.32.5, pass `--no-flash`.

One trap worth knowing if you do turn flash on: `enable_flash_attention` replaces each layer's attention in place and there is no undo. Load a fresh copy of the model for inference, because the training-configured object raises `AttentionInputError` as soon as a KV cache appears.

On a 16 GB machine this shape is not expected to fit. Check with `mlx-train-perf plan` rather than finding out three minutes into a run.

### Thousands of short examples, and a run that crawls

Alpaca averages 84 tokens per example under Qwen3's chat template, and mlx-lm's trainer runs one step per batch of them. On an 8B model at batch 1 that step takes 2.5 s to carry 84 real tokens. Packing fills the row to 4,096 tokens with whole examples instead, and the step then takes 40.4 s to carry about 4,000 — roughly 48 times the tokens for 16 times the wall clock. The difference is fixed per-step cost that a short batch pays in full, and a packed row pays once.

```python
import functools
from mlx_train_perf.adapters.mlx_lm import make_packed_loss_fn
from mlx_train_perf.attention import enable_flash_attention
from mlx_train_perf.data.packing import packed_iterate_batches

enable_flash_attention(model, seq_len=4096, batch_size=1, packed=True)
args = TrainingArgs(batch_size=1, max_seq_length=4096, grad_checkpoint=True, iters=600)

train(model=model, optimizer=opt, train_dataset=ds, args=args,
      loss=make_packed_loss_fn(model),
      iterate_batches=functools.partial(
          packed_iterate_batches,
          max_position_embeddings=model.args.max_position_embeddings,
      ))
```

Measured on Qwen3-8B-4bit, on mlx 0.32.0 (the record does not name the chip; M1 Max 32 GB is our statement): 33.1 real tokens per second unpacked against 99.2 packed, a factor of 3.00 at the median step (`scripts/bench_packed_training.py`). No long run was measured. Dataset items are `(tokens, offset)` pairs, where the offset is the prompt length. Our reading, which no run isolates, is that the gain comes from amortizing the fixed step cost, so it should shrink as your examples get longer and disappear once they already fill a row. [Sequence packing](https://github.com/IonDen/mlx-train-perf/blob/main/docs/sequence-packing.md#sequence-packing) has the conservative steady-state range and the full recipe.

### You do not know whether any of it will fit

```bash
mlx-train-perf plan --config ./Qwen3-8B-4bit/config.json --batch 1 --lora-rank 8 \
    --attention flash --max-seq
```

The alternative is a 16 GB download and an out-of-memory crash three minutes into training. This loads no weights and spends no GPU time. It reads the config, prices the run against your machine's memory, and hands back the longest sequence that fits. Ask about one specific config with `--seq-len` instead and it answers fits or does not fit, with the peak it predicted. The estimate leans toward over-predicting, which is the safe direction for a tool whose job is keeping you off the cliff.
