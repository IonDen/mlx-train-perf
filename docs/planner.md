# RAM-fit planner

This page covers how to use the RAM-fit planner and the `memfit` toolkit; the planner's stock-attention term is calibrated on mlx 0.31.2 and 0.32.0.

## RAM-fit planner

Before a run, the planner estimates the peak training memory for a config and tells you whether it fits, or suggests a smaller batch or sequence length that would:

```bash
mlx-train-perf plan --config path/to/config.json --batch 1 --seq-len 4096 --lora-rank 8
```

The memory model is fit to measured Qwen3-8B train-step peaks. For the flash path, a test checks it against the committed Llama-3.2-3B records and fails if it under-predicts them (`tests/test_plan.py`); the stock-attention fit has no committed Llama record. It accounts for the O(N²) stock-attention backward of mlx 0.32.0 described on [the long-context history page](https://github.com/IonDen/mlx-train-perf/blob/main/docs/long-context-history.md), so it does not under-predict at long context the way a linear model would. It is an estimate, and it errs toward over-predicting, which is the safe direction for a tool whose job is to keep you off the OOM cliff.

The planner API (`estimate_peak`, `plan_fit`, `max_seq_len_for_budget`, `max_batch_for_budget`) emits a `CalibrationWarning` (in `mlx_train_perf.errors`), and `mlx-train-perf plan` prints it, when a stock-attention estimate runs on an mlx outside the versions its attention term was calibrated on, 0.31.2 and 0.32.0. The estimate is still returned, but on such a version it may be off.

Pass `--attention flash` to price the flash-attention path instead of the stock backward:

```bash
mlx-train-perf plan --config path/to/config.json --batch 1 --seq-len 8192 --lora-rank 8 --attention flash
```

The flash model is an analytic saved-state term plus a measured linear coefficient per loss implementation, each fit on its own arm's anchors so neither under-predicts the quantity the fit models (the weights term plus the measured training-loop marginal) at any of them, even before the safety cushion. Plans for the fused loss read at 1.09–1.19× the recorded peak on the fitted model (range rounded outward). These docs give no cross-model ratio; the test named above covers that case. Before 0.6.0 a single worst-case coefficient pushed the fused-loss plans higher. The chunked loss uses the stock-loss arm's coefficient and reads higher than the fused loss; the naive loss reads higher still because its own loss term over-predicts away from its calibration shape. The flash fit's validated range is 2,048 to 12,288 tokens, and the default stock-attention fit comes from runs at 1,024 to 8,448 tokens; past those ranges the fit extrapolates. The estimate models MLX active memory — if you are budgeting full resident footprint, bound the allocator's retained cache with `mx.set_cache_limit(...)` in your training process.

Instead of checking one config at a time, ask the planner for the largest sequence length or batch size that fits your budget:

```bash
mlx-train-perf plan --config path/to/config.json --batch 1 --lora-rank 8 --attention flash --max-seq
mlx-train-perf plan --config path/to/config.json --seq-len 8192 --lora-rank 8 --attention flash --max-batch
```

`--max-seq` searches for the largest `--seq-len` and still needs `--batch`; `--max-batch` searches for the largest `--batch` and still needs `--seq-len`. A budget that nothing fits, even at the smallest value searched, is refused with a typed error.

### Memory planning for your own pipeline

`mlx_train_perf.memfit` is a small toolkit for any pipeline with phases of its own, such as encode, denoise and decode. You write each phase as named byte counts, and it returns the predicted peak, the phase that sets it, and the largest setting that fits a budget. It also reads and writes calibration files, fits coefficients from your measurements, and scores predictions against hold-out runs. It does not load MLX, and `fit_linear` needs the `fit` extra: `pip install "mlx-train-perf[fit]"`.

```python
from mlx_train_perf.memfit import MemoryModel, Phase, estimate, max_int_within_budget

GIB = 1024**3
model = MemoryModel(phases=(
    Phase(name="decode", terms={"weights": lambda side: 6 * GIB,
                                "activations": lambda side: side**2 * 3000}),
))
print(estimate(model, 1024).peak_bytes / GIB)
print(max_int_within_budget(model, lambda k: 64 * k, lo=1, hi=64, budget_bytes=12 * GIB) * 64)
```

[docs/memory-model.md](https://github.com/IonDen/mlx-train-perf/blob/main/docs/memory-model.md) walks through multi-phase models, calibration files, fitting and hold-out scoring. `mlx_train_perf.machine.detect_machine()` reports the chip, RAM and the working set Metal recommends. That figure is an upper bound, not a budget: subtract a reserve and your validated hold-out band, and remember that an active-memory estimate leaves out MLX's retained cache, so bound it with `mx.set_cache_limit(...)` or size the reserve to cover it. Never pass the working set to `mx.set_wired_limit` as it is; a wired cap has to sit strictly below it.
