"""Measuring the loss kernel's speed must leave the caller's random numbers alone.

The first fused-loss call at a new size measures the kernel. In training that call runs while
`mx.compile` traces the step, and the step carries `mx.random.state` from one call to the next.

Only the two Metal kernels are replaced, by the same math in ordinary MLX operations. The
public loss, the rate measurement, its probe data and the rate cache are the real ones. Two tests
also replace the measured time (`fixed_kernel_rate`), so that a slow machine cannot fail them."""
import hashlib
from collections.abc import Callable
from functools import partial
from typing import Any

import mlx.core as mx
import mlx.optimizers as optim
import pytest
from mlx import nn

from mlx_train_perf import DenseHead, QuantizedHead, linear_cross_entropy
from mlx_train_perf.core.kernel import launch

B, D = 2, 64
# The speed is kept per size group: up to 512 tokens in a batch, up to 1,024, and so on.
SHORT, LONG = 8, 300
# Small, but wide enough that 16 random targets seldom share a value (see the last test).
V = 1024

Head = DenseHead | QuantizedHead


def _lse_and_target(logits: mx.array, targets: mx.array) -> list[mx.array]:
    logits = logits.astype(mx.float32)
    picked = mx.take_along_axis(logits, targets[:, None].astype(mx.int32), axis=1)
    return [mx.logsumexp(logits, axis=1), picked[:, 0]]


@pytest.fixture
def probes(monkeypatch: pytest.MonkeyPatch) -> list[list[mx.array]]:
    """No speed measured yet, and kernels that need no Metal. Returns the list that collects
    each kernel call's (hidden, weights..., targets)."""
    calls: list[list[mx.array]] = []

    def dense(*, inputs: list[mx.array], **_: Any) -> list[mx.array]:
        hidden, w, targets, _offs, _lse, _tgt = inputs
        calls.append([hidden, w, targets])
        return _lse_and_target(hidden @ w.T, targets)

    def quantized(*, inputs: list[mx.array], **_: Any) -> list[mx.array]:
        hidden, w_q, scales, biases, targets, _offs, _lse, _tgt = inputs
        calls.append([hidden, w_q, targets])
        logits = mx.quantized_matmul(hidden, w_q, scales, biases, transpose=True,
                                     group_size=64, bits=4)
        return _lse_and_target(logits, targets)

    def kernel(fn: Callable[..., list[mx.array]]) -> Callable[[int], Callable[..., Any]]:
        return lambda _row_tiles: fn

    monkeypatch.setattr(launch, "_RATE_CACHE", {})
    monkeypatch.setattr(launch, "_dense_kernel", kernel(dense))
    monkeypatch.setattr(launch, "_quant_kernel", kernel(quantized))
    return calls


def _head(kind: str) -> Head:
    w = mx.random.normal((V, D), key=mx.random.key(1)) * 0.05
    if kind == "dense":
        return DenseHead(weight=w, trainable=False)
    w_q, scales, biases = mx.quantize(w, group_size=64, bits=4)
    return QuantizedHead(w_q=w_q, scales=scales, biases=biases)


def _batch(length: int) -> tuple[mx.array, mx.array]:
    return (mx.random.normal((B, length, D), key=mx.random.key(2)),
            mx.random.randint(0, V, (B, length), key=mx.random.key(3)))


class _Trunk(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(D, D)
        self.dropout = nn.Dropout(0.5)

    def __call__(self, x: mx.array) -> mx.array:
        return self.dropout(self.proj(x))  # type: ignore[no-any-return]


@pytest.mark.usefixtures("fixed_kernel_rate")
@pytest.mark.parametrize("kind", ["dense", "quantized"])
def test_each_compiled_training_step_draws_a_new_dropout_mask(
    kind: str, probes: list[list[mx.array]],
) -> None:
    """Bug it catches: `mx.random.seed(0)` before the probe data. During the trace it turns
    the state that the step hands to the next one into a constant.

    The step is built like the one in mlx-lm's `tuner/trainer.py`: the state list with
    `mx.random.state` is both input and output of `mx.compile` and is evaluated every step.
    The optimizer starts empty, as it does there, so step 2 traces the step a second time,
    with the speed already measured. Only a longer batch, in a new size group, is then traced
    once and measured in that trace, so the repeat shows from the second long step on."""
    mx.random.seed(11)
    model, optimizer, head = _Trunk(), optim.SGD(learning_rate=1e-3), _head(kind)

    def loss(model: _Trunk, x: mx.array, targets: mx.array) -> tuple[mx.array, mx.array]:
        hidden = model(x)
        return linear_cross_entropy(hidden, head, targets, impl="kernel",
                                    validate_targets=False), hidden

    loss_value_and_grad = nn.value_and_grad(model, loss)
    state = [model.state, optimizer.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x: mx.array, targets: mx.array) -> tuple[mx.array, mx.array]:
        (value, hidden), grad = loss_value_and_grad(model, x, targets)
        optimizer.update(model, grad)
        return value, hidden

    model.train()
    assert not launch._RATE_CACHE
    masks = []
    for length in [SHORT] * 3 + [LONG] * 4:
        x, targets = _batch(length)
        value, hidden = step(x, targets)
        mx.eval(state, value, hidden)
        dropped = hidden == 0
        assert 0 < dropped.sum().item() < dropped.size
        masks.append(hashlib.sha256(str(dropped.tolist()).encode()).hexdigest()[:12])
    assert probes
    assert len(launch._RATE_CACHE) == 2     # measured in the steps, once per size group
    assert len(set(masks)) == 7, f"dropout mask per step: {masks}"


@pytest.mark.usefixtures("fixed_kernel_rate")
@pytest.mark.parametrize("kind", ["dense", "quantized"])
def test_measuring_the_speed_leaves_the_random_state_alone(
    kind: str, probes: list[list[mx.array]],
) -> None:
    """Bug it catches: any probe array (hidden rows, weights or targets) drawn without its
    own key, or a reseed."""
    head = _head(kind)
    hidden, targets = _batch(SHORT)

    def state_and_next_draw(*, measure: bool) -> tuple[list[int], list[float]]:
        mx.random.seed(11)
        mx.eval(mx.random.uniform(shape=(3,)))   # not the state a reseed would leave
        if measure:
            mx.eval(linear_cross_entropy(hidden, head, targets, impl="kernel"))
        state = mx.random.state[0].tolist()
        return state, mx.random.uniform(shape=(8,)).tolist()

    without = state_and_next_draw(measure=False)
    assert not probes
    with_measurement = state_and_next_draw(measure=True)
    assert len(launch._RATE_CACHE) == 1     # the speed really was measured
    assert with_measurement == without


@pytest.mark.parametrize("kind", ["dense", "quantized"])
def test_the_speed_is_measured_on_random_data(
    kind: str, probes: list[list[mx.array]],
) -> None:
    """Bug it catches: constant probe data, such as `mx.zeros` for the hidden rows. The GPU
    compresses constant buffers, so the measured speed could come out too high."""
    measure = (launch.calibrated_rate if kind == "dense"
               else launch.calibrated_rate_quantized)
    measure(row_tiles=2, dtype=mx.float32, n=B * SHORT, d=D, v=V)
    for hidden, weights, targets in probes:
        for array in (hidden, weights, targets):
            # 16 random targets out of 1,024 share a value now and then; half is far below
            assert len(set(array.flatten().tolist())) > array.size // 2
    assert probes
