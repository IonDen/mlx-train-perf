# Sequence packing

This page covers how sequence packing works, the recipe for training packed, and the measurements behind it.

## Sequence packing

New in 0.4.0 and opt-in. Packing concatenates many short sequences into fixed 4,096-token rows so every step runs at full-context efficiency, as [the packing walkthrough](https://github.com/IonDen/mlx-train-perf/blob/main/docs/walkthroughs.md#thousands-of-short-examples-and-a-run-that-crawls) describes. A block-diagonal attention mask keeps the sequences independent: a token attends another only when both belong to the same original sequence, enforced inside the flash Metal kernels by a per-token segment id rather than a materialized mask (the mask tensor an `(N, N)` approach would need is exactly the quadratic allocation this library exists to avoid).

Loss masking reproduces mlx-lm's unpacked semantics segment by segment, so the supervised token set is identical to an unpacked run. Three sequences packed into one row produce the same token count and a loss within the test's 2e-2 tolerance of the same three run unpacked (the tolerance is sized from measured RoPE offset drift; `tests/test_adapter_packed.py`). Cross-sequence contamination is tested by construction: a test drops the segment mask on purpose and asserts that the loss moves past that tolerance.

Measured on mlx 0.32.0 (the record does not name the chip; M1 Max 32 GB is our statement), on Alpaca (pinned revision, 4,000-example sample, seed 42), LoRA rank 8, batch 1, gradient checkpointing, bf16, pack length 4,096 (`scripts/bench_packed_training.py`). The records are in [`_artifacts/packed_bench_050/`](https://github.com/IonDen/mlx-train-perf/tree/main/_artifacts/packed_bench_050); they were measured with a development checkout of the package and do not identify the exact code revision. Both Qwen3-8B runs recorded that the machine had less free memory than expected (other programs were running), which can slow a run; the figures are the runs' own.

| real tokens/sec | stock batching | packed | ratio |
|---|---|---|---|
| Qwen3-8B-4bit | 33.1 | 99.2 | 3.00× |
| Llama-3.2-3B-4bit | 76.7 | 226.3 | 2.95× |

Samples per hour move the same way: 1,415 → 4,246 on Qwen3-8B and 2,617 → 7,726 on Llama-3.2-3B. "Real tokens" counts sequence content only, never padding or separators. Both arms of each pair ran on the same machine and the same dataset sample.

The figures on this page were measured on mlx 0.32.0 (and mlx 0.32.4 for the attention memory). A re-measure of packing on mlx 0.32.5 is in [the benchmarks page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/benchmarks.md#measured-on-mlx-0325), with its records in [`evidence/mlx-0.32.5-run-records/packing-2026-12-11/`](https://github.com/IonDen/mlx-train-perf/tree/main/evidence/mlx-0.32.5-run-records/packing-2026-12-11).

The ratios above are the median-step readings the records give: 3.00× on Qwen3-8B and 2.95× on Llama-3.2-3B (the median is the middle of the 30 timed steps). Taking the shortest recorded unpacked step instead of the median gives about 2.3× and 2.4×; that is conservative, because the shortest step probably carried fewer tokens than the average. No long run was measured. Our reading, not isolated by any run, is that the stock arm's median includes the first `mx.compile` trace of each batch width, which a long run on the same data would amortize, so we expect a long run to land below the median ratios.

The explanation below is our reading of these numbers; no run isolates it. At batch size 1, stock batching loses some tokens to padding (17% on the Qwen3-8B run and 13% on the Llama-3.2-3B run, mostly round-to-32 alignment), but most of the win looks like amortization. A packed row carries 38 to 48 Alpaca sequences (47.6 on average under Qwen3's tokenizer, 38.1 under Llama's), so the fixed step cost is paid once per ~4,000 real tokens instead of once per 84, and attention runs at its 4,096-token efficiency instead of a ~100-token shape. A dataset of long sequences packs fewer per row and gains less; one that already fills the context gains nothing. Stock widths vary and packed rows are one constant shape, which is itself part of the win. The packed arm's own step walls are flat to within 6%.

0.5.0 tightens the packed backward: the dK/dV kernel now bounds its query walk at each key block's segment end instead of masking cross-segment work after computing it. Timed with identical dispatch ranges on both arms (`scripts/bench_packed_dkv.py`, records in [`_artifacts/packed_dkv/`](https://github.com/IonDen/mlx-train-perf/tree/main/_artifacts/packed_dkv)), the dK/dV pass on an Alpaca-like row runs 6.2× faster at 4,096 tokens and 8.3× at 8,192; a single-segment row is unchanged. The record does not store the mlx version. That pass is one slice of the training step, and these docs give no full-step gain for it; the Qwen3-8B packed arm's median step is 40.4 s.

### Training packed

The parts drop into the stock trainer the same way the loss does — a batch iterator, a loss function, and the flash-attention switch. Packing uses the flash path because stock attention can take a block-diagonal mask only as a materialized `(N, N)` array, and its backward then stays quadratic, even on mlx 0.32.4 (12.47 GiB against about 0.6 GiB, about 19–21× less, at 8,192 tokens; see the [attention memory table](https://github.com/IonDen/mlx-train-perf/blob/main/docs/flash-attention.md#attention-memory-on-mlx-0320-and-0324)):

```python
import functools
import mlx.core as mx
from mlx_lm import load
from mlx_lm.tuner.trainer import train
from mlx_train_perf.adapters.mlx_lm import make_packed_loss_fn
from mlx_train_perf.attention import enable_flash_attention
from mlx_train_perf.data.packing import packed_iterate_batches

model, tokenizer = load("mlx-community/Qwen3-8B-4bit")
model.set_dtype(mx.bfloat16)  # 4-bit checkpoints compute in fp16; the kernels need bf16/fp32
enable_flash_attention(model, seq_len=4096, batch_size=1, packed=True)
# ... freeze the base model and apply linear_to_lora_layers as usual ...

train(
    model=model, optimizer=opt,
    train_dataset=dataset,          # items are (tokens, offset) pairs; offset = prompt length
    args=args,                      # args.max_seq_length is the pack length
    loss=make_packed_loss_fn(model),
    iterate_batches=functools.partial(
        packed_iterate_batches,
        max_position_embeddings=model.args.max_position_embeddings,
    ),
)
```

`packed_iterate_batches` re-packs each epoch with a fresh shuffle and hands the trainer fixed-shape batches; `make_packed_loss_fn` walks the model's layers itself to thread the segment mask (the stock model call hardcodes a causal mask) and refuses at construction if `enable_flash_attention` has not run. Pass `packed=True` with `seq_len` equal to your pack length and `batch_size` equal to your training batch: the calibration caches key on the exact batch size and sequence bucket, so matching hints keep the one-time kernel timing probes in the controlled window before `mx.compile` traces the step. The pack length must not exceed the model's trained context — packed sequences keep their relative positions, and the row as a whole runs at absolute positions up to the pack length.
