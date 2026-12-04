# For trainer authors

This page covers how to call the loss, attention and GatedDelta functions directly, without mlx-lm, and what you take on when you do; the GatedDelta numerics are verified on mlx 0.32.0 only.

## If you maintain a trainer

These pieces are usable without `mlx_lm` and without this project's adapter. `mlx` is the
only runtime dependency; `mlx-lm` is an optional extra that exists solely for the adapter and
the model-instance wrappers.

```python
from mlx_train_perf import linear_cross_entropy, DenseHead, QuantizedHead
from mlx_train_perf.attention import flash_attention
from mlx_train_perf.recurrent import chunked_gated_delta

# Loss: hidden states in, scalar out, no (N, V) tensor in between.
loss = linear_cross_entropy(hidden, head, targets, impl="auto", reduction="mean")

# Attention: a drop-in for mx.fast.scaled_dot_product_attention on the training path.
out = flash_attention(q, k, v, scale=scale, causal=True)

# GatedDelta: Qwen 3.5's linear-attention recurrence, argument-compatible with mlx-lm's own op.
out, state = chunked_gated_delta(q, k, v, g, beta, state, mask=mask)
```

At masked positions, `chunked_gated_delta`'s `y` is unspecified and differs from `gated_delta_ops`'s own output there — the two agree on `state` and on every valid position's `y`, but not on what a masked position's output looks like. Mask your own loss the same way `mlx_train_perf`'s adapter does, and don't rely on `y` at those positions.

`head` is a `DenseHead`, a `QuantizedHead`, or a tied embedding via `tied_head(...)`. For
`flash_attention`, `q`/`k`/`v` are `(B, H, N, D)` with `head_dim` in {64, 96, 128} and
grouped-query heads mapped contiguously, matching `mx.fast.scaled_dot_product_attention`'s own
convention; pass `segments=PackedMask(...)` for block-diagonal packing. `chunked_gated_delta`
follows mlx-lm's own `gated_delta_ops` convention instead: `(B, T, H, D)` with the sequence
axis second, and whatever key/value head dims the checkpoint carries.

What you are signing up for, stated plainly:

- **In-place mutation.** `enable_flash_attention(model)` and `enable_gated_delta_training(model)`
  both swap layers on a live model object and have no undo. `flash_attention` and
  `chunked_gated_delta` are themselves pure functions and mutate nothing, so if you own your
  model code, call them directly and skip the wrappers.
- **Training only.** `enable_flash_attention` and `enable_gated_delta_training` both refuse a
  KV cache. Reload the model for inference.
- **Typed refusals, never silent fallbacks.** An unsupported architecture, head dim, dtype or
  mask raises at enable time or on the first call, naming the reason.
- **The mlx pin is a policy, not neglect.** `mlx==0.32.0` is exact because the kernels' JIT
  contract is re-verified against each mlx release before the pin moves, rather than assumed
  forward-compatible. mlx 0.32.4, for one, changed the numerical results of the Qwen 3.5
  GatedDelta path.
- **Calibration is one-time and host-synced.** Warm it at your training shape before a compiled
  step traces, or accept a single in-trace stall on the first call.

If your model family is not in the support list, open an issue and name it. The refusal list is
a statement about what has been verified, not about what the kernels could cover.
