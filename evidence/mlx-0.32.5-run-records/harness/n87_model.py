"""0087 model pieces for arms (b) and (c): the dense block-diagonal mask, arm (b)'s dense
packed loss, the shared model setup, and the mlx-lm `train()` driver.

Arm (b) is packed training with stock attention: the same packs, layer walk and fused
loss as the library's `make_packed_loss_fn`, but each block receives a plain bool
`(B, 1, L, L)` mask, which mlx-lm's `Attention` hands to
`mx.fast.scaled_dot_product_attention(mask=...)` unchanged (mlx-lm 0.31.3
`models/base.py:130-137`, `models/qwen3.py:85`). The mask is built inside the loss, so
inside the compiled, timed step, as a user would build it.

Arm (c) is the library path (`enable_flash_attention(packed=True)` + `make_packed_loss_fn`);
`setup_model(flash=True, packed=True)` prepares it in the same order as
`bench.worker._setup_packed_model`.
"""
import inspect
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast

import mlx.core as mx

from mlx_train_perf.adapters.mlx_lm import split_model
from mlx_train_perf.attention.kernel.launch import launch_bwd_dkv
from mlx_train_perf.attention.wrapper import FlashAttentionWrapper, enable_flash_attention
from mlx_train_perf.bench.worker import _RecordingCallback, _resolve_dtype
from mlx_train_perf.core.loss import linear_cross_entropy, resolve_impl
from mlx_train_perf.errors import AdapterError

_Impl = Literal["auto", "kernel", "chunked", "naive"]


def _segment_bound_default(launcher: Callable[..., Any]) -> bool:
    """The declared default of a launcher's `segment_bound` keyword."""
    return bool(inspect.signature(launcher).parameters["segment_bound"].default)


# The dK/dV launcher's block-skip default (`attention/kernel/launch.py::launch_bwd_dkv`);
# arm (c) runs with whatever this is, and the record carries it.
PACKED_SEGMENT_BOUND_DEFAULT: bool = _segment_bound_default(launch_bwd_dkv)


def dense_packed_mask(seg_id: mx.array) -> mx.array:
    """Bool `(B, 1, L, L)`: key j is visible to query i iff both sit in the same segment
    and j <= i. `seg_id` is the int32 `(B, L)` buffer `packed_iterate_batches` yields."""
    same = seg_id[:, None, :, None] == seg_id[:, None, None, :]
    n = seg_id.shape[-1]
    causal = mx.tri(n, n, 0, dtype=mx.bool_)
    return mx.logical_and(cast(mx.array, same), causal)


def make_dense_packed_loss_fn(
    model: Any, *, impl: str = "kernel", allow_unverified_mlx: bool = False
) -> Callable[[Any, mx.array, mx.array, mx.array, mx.array], tuple[mx.array, mx.array]]:
    """Arm (b)'s trainer loss: `loss(model, batch, seg_id, seg_start, loss_mask) ->
    (loss, ntoks)`, the contract of `make_packed_loss_fn`. The walk is the same
    (`embed_tokens -> layer(h, mask, None) -> norm -> linear_cross_entropy`, the loss over
    `loss_mask`); each block receives `dense_packed_mask(seg_id)` instead of a
    `PackedMask`. `seg_start` is accepted for the contract and unused.

    Raises `AdapterError` at construction when any layer's `self_attn` is a
    `FlashAttentionWrapper`: arm (b) must run stock attention."""
    split_model(model)  # family/head fail-fast, result discarded
    for i, layer in enumerate(model.model.layers):
        if isinstance(layer.self_attn, FlashAttentionWrapper):
            raise AdapterError(
                f"make_dense_packed_loss_fn needs stock attention; layer {i} self_attn "
                "is a FlashAttentionWrapper"
            )

    resolved_impl: Literal["kernel", "chunked", "naive"] | None = None

    def loss_fn(
        model_arg: Any,
        batch: mx.array,
        seg_id: mx.array,
        seg_start: mx.array,  # noqa: ARG001
        loss_mask: mx.array,
    ) -> tuple[mx.array, mx.array]:
        nonlocal resolved_impl
        _, head = split_model(model_arg)
        inner = model_arg.model
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        mask = dense_packed_mask(seg_id)
        h = inner.embed_tokens(inputs)
        for layer in inner.layers:
            h = layer(h, mask, None)
        hidden = inner.norm(h)
        if resolved_impl is None:
            n = hidden.shape[0] * hidden.shape[1]
            resolved_impl = resolve_impl(
                head=head, dtype=hidden.dtype, n=n, impl=impl,
                allow_unverified_mlx=allow_unverified_mlx,
            ).impl
        # validate_targets=False: the step runs inside mlx-lm's mx.compile (no host sync).
        nll = linear_cross_entropy(hidden, head, targets, impl=resolved_impl,
                                   reduction="none", validate_targets=False)
        ntoks = loss_mask.sum()
        loss = (nll * loss_mask).astype(mx.float32).sum() / ntoks
        return loss, ntoks

    return loss_fn


def setup_model(
    model: Any, *, compute_dtype: str | None, flash: bool, packed: bool, seq_len: int,
    batch: int, seed: int, lora_rank: int, lora_layers: int,
) -> Any:
    """Wire a loaded model for one arm, in `bench.worker._setup_packed_model`'s order with
    flash optional: cast -> `mx.eval` -> [enable_flash_attention] -> `mx.random.seed` ->
    freeze -> LoRA (dropout 0, scale 20) -> `mx.eval`. Returns the same model."""
    from mlx_lm.tuner.utils import linear_to_lora_layers  # noqa: PLC0415

    if compute_dtype is not None:
        model.set_dtype(_resolve_dtype(compute_dtype))
    mx.eval(model.parameters())
    if flash:
        enable_flash_attention(model, seq_len=seq_len, batch_size=batch, packed=packed)
    mx.random.seed(seed)  # before freeze/LoRA: the LoRA init draws next
    model.freeze()
    linear_to_lora_layers(
        model, lora_layers, {"rank": lora_rank, "dropout": 0.0, "scale": 20.0}
    )
    mx.eval(model.parameters())
    return model


def train_steps(
    model: Any, loss_fn: Callable[..., tuple[mx.array, mx.array]], dataset: Any, *,
    iterate: Callable[..., Any], batch: int, max_seq_length: int, iters: int,
    grad_checkpoint: bool, learning_rate: float,
) -> list[dict[str, object]]:
    """Run `iters` steps of mlx-lm's compiled `train()` with Adam(`learning_rate`),
    `steps_per_report=1`, no validation, and `iterate_batches=iterate`; return the
    callback's per-step `train_info` list (`bench.worker._run_packed_train_steps`)."""
    import mlx.optimizers as optim  # noqa: PLC0415
    from mlx_lm.tuner.trainer import TrainingArgs, train  # noqa: PLC0415

    callback = _RecordingCallback(stage="n87_train", total=iters)
    optimizer = optim.Adam(learning_rate=learning_rate)
    with tempfile.TemporaryDirectory(prefix="n87-train-") as tmp_dir:
        args = TrainingArgs(
            batch_size=batch, iters=iters, val_batches=0, steps_per_report=1,
            steps_per_eval=iters + 1, steps_per_save=iters + 1,
            max_seq_length=max_seq_length, grad_checkpoint=grad_checkpoint,
            adapter_file=str(Path(tmp_dir) / "adapters.safetensors"),
        )
        train(model=model, optimizer=optimizer, train_dataset=dataset, val_dataset=[],
              args=args, loss=loss_fn, training_callback=cast(Any, callback),
              iterate_batches=iterate)
    return callback.train_info
