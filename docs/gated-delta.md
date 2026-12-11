# GatedDelta training

This page covers the GatedDelta training path for Qwen 3.5: how to switch it on, what it covers, and how to cast a 4-bit checkpoint safely; it is verified on mlx 0.32.0 with mlx-lm 0.31.3 only.

## GatedDelta training for Qwen 3.5

New in 0.7.0 and opt-in. Qwen 3.5 mixes full-attention layers with GatedDeltaNet (linear-attention) ones in the same model, an architecture `enable_flash_attention` was never built to reach: most of its layers have no full-attention block at all. `enable_gated_delta_training` gives those layers a training path of their own, an in-tree chunk-parallel implementation of the same recurrence, switched on per loaded model the way the flash-attention wrapper already is. It is verified on mlx 0.32.0 with mlx-lm 0.31.3 only. On any other mlx or mlx-lm version it refuses with an error, unless you pass `allow_unverified_mlx=True` to `enable_gated_delta_training` and accept the risk. With that opt-in it warns in both cases: on an mlx version that is not verified, and on mlx-lm code that differs from 0.31.3 (the warning then names what changed). The GatedDelta layer's parity tests fail on mlx 0.32.4 and later, so this training path is verified on mlx 0.32.0 only. mlx-lm 0.32.2 is admitted by the `mlx-lm` extra, and the fused loss (`make_loss_fn`) works on Qwen 3.5 with both mlx-lm versions, but the GatedDelta path itself is not verified on 0.32.2. To install the verified pair:

```bash
pip install "mlx-train-perf[mlx-lm]" "mlx==0.32.0" "mlx-lm==0.31.3"
```

```python
from mlx_train_perf.recurrent import enable_gated_delta_training
from mlx_train_perf.adapters.mlx_lm import make_loss_fn

enable_gated_delta_training(model, impl="chunked")
loss = make_loss_fn(model, impl="auto")
```

The default is `allow_unverified_mlx=False`. Call it in place, on a loaded model, before you build the loss and call `train`, the same order `enable_flash_attention` uses. Every structurally linear-attention layer's `GatedDeltaNet` gets replaced by a proxy that routes through the chunk-parallel op; the model's full-attention layers are untouched and keep running on stock attention. One throughput note: each distinct padded sequence length traces its own compute graph (the chunk loop unrolls at trace time). mlx-lm pads each batch to a 32-token bucket capped at `max_seq_length`, so ragged data pays a small retrace for each new bucket it encounters, bounded and quickly amortized; fixed-length rows keep the trace count at one. Right-padded batches work as you'd expect: the recurrence and its depthwise convolution are both causal, so a padded position can only influence positions after it, and with right padding those are all padding too. The loss already masks out padded targets, so nothing downstream ever depends on what a pad position's own output was.

What this release covers, and what it does not:

| Surface | This release |
|---|---|
| GatedDelta training path (`enable_gated_delta_training`) | Yes |
| Fused cross-entropy loss (`make_loss_fn`), tied and untied embeddings | Yes |
| Right-padded (ragged) batches | Yes |
| Full-attention layers on the flash-attention path | No. They stay on stock attention; the flash kernels don't cover this family's attention block — a different head dimension and a differently shaped block. |
| Sequence packing (`make_packed_loss_fn`) | No. Packing threads its segment mask through the flash-attention wrapper, which doesn't wrap GatedDelta layers. |
| The RAM-fit planner | No. `mlx-train-perf plan` refuses any hybrid attention/recurrent config rather than silently mis-estimating memory for layers that have no attention block. |
| The MoE variant, and the separate `qwen3_next` family | No. Both refuse at enable time. |
| Inference or generation | No. The training proxy refuses a KV cache. Save your adapters and reload the model to generate or evaluate. |

`impl="sequential"` is a benchmarking control, not a second production path. It swaps in the same proxy but routes it through mlx-lm's own sequential op instead of this project's chunk-parallel one, which is what lets a throughput comparison attribute a difference to the op itself rather than to the proxy's block rewrite. Use the default `impl="chunked"` unless you're running that comparison yourself.

### Casting a 4-bit checkpoint

A loaded 4-bit checkpoint needs its floating parameters cast to bf16 before training, and the obvious way to do that is unsafe for this family:

```python
import mlx.core as mx
from mlx.utils import tree_map_with_path

cast_predicate = model.cast_predicate

def cast_bf16(path, value):
    if cast_predicate(path) and mx.issubdtype(value.dtype, mx.floating):
        return value.astype(mx.bfloat16)
    return value

model.update(tree_map_with_path(cast_bf16, model.parameters()))
```

Do this before calling `enable_gated_delta_training`. `model.set_dtype(mx.bfloat16)` calls its predicate with a dtype, not a path, so it can never run qwen3_5's own `cast_predicate`, the rule that keeps `A_log` (the GatedDelta gating log-rates) in fp32, and it downcasts `A_log` along with everything else without telling you. `enable_gated_delta_training` refuses the forward outright when it sees a non-fp32 `A_log`, so the failure shows up as an error instead of a quietly wrong model.
