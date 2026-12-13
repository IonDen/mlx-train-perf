from collections.abc import Callable

import mlx.core as mx
import pytest

from mlx_train_perf.core.chunked import QuantSpec
from mlx_train_perf.core.kernel import launch
from mlx_train_perf.core.kernel.launch import (
    calibrated_rate,
    check_budget,
    forward,
    probe_tile_for,
)
from mlx_train_perf.errors import LaunchBudgetError


def test_probe_tile_safe_at_floor_production_shape() -> None:
    # n=8192, d=4096, floor 10 G MAC/s, half-budget: tile <= 0.5*10e9/(8192*4096) ~ 149 -> 128
    assert probe_tile_for(n=8192, d=4096) == 128


def test_probe_tile_never_below_32_or_above_8192() -> None:
    assert probe_tile_for(n=64, d=32) == 8192          # tiny shapes: full default tile is safe
    assert probe_tile_for(n=1_000_000, d=8192) == 32   # floor-clamped


def test_check_budget_passes_measured_production_rate() -> None:
    # measured v2e rate 2,423.7 G MAC/s -> 0.11 s/dispatch at production shape: fine
    check_budget(n=8192, d=4096, v=151936, tile=8192, rate_macs_per_s=2.42e12)


def test_check_budget_refuses_spike_default_rate() -> None:
    # the spike's static 14 G MAC/s default projects ~19.6 s/dispatch -> must refuse
    with pytest.raises(LaunchBudgetError):
        check_budget(n=8192, d=4096, v=151936, tile=8192, rate_macs_per_s=14e9)


@pytest.mark.parametrize(
    ("n", "d", "rate"),
    [
        # 2.93 s when all 8192 tile columns count; the rate comes from a test run with a
        # slowed clock, not from a real GPU
        pytest.param(144, 64, 25.79e6, id="slowed-clock"),
        # 1.09 s when all 8192 tile columns count
        pytest.param(32768, 4096, 1010e9, id="large-batch"),
    ],
)
def test_check_budget_passes_a_small_vocabulary(n: int, d: int, rate: float) -> None:
    check_budget(n=n, d=d, v=256, tile=8192, rate_macs_per_s=rate)


@pytest.mark.parametrize(("v", "limit_rate"), [
    (8, 1073741824.0),       # counts as 1024 columns: 1024 * 1024 * 1024 = 2**30 MACs
    (256, 1073741824.0),     # the same
    (1024, 1073741824.0),
    (4096, 4294967296.0),    # above the minimum: its own 4096 columns, 2**32 MACs
])
def test_check_budget_counts_at_least_1024_columns(v: int, limit_rate: float) -> None:
    # exactly 1 s passes, one MAC/s slower is refused
    check_budget(n=1024, d=1024, v=v, tile=8192, rate_macs_per_s=limit_rate)
    with pytest.raises(LaunchBudgetError):
        check_budget(n=1024, d=1024, v=v, tile=8192, rate_macs_per_s=limit_rate - 1)


@pytest.mark.parametrize("v", [8192, 12288])
def test_check_budget_counts_one_full_tile_when_the_vocabulary_fills_it(v: int) -> None:
    # 1024 * 8192 * 1024 = 2**33 MACs per dispatch: exactly 1 s at 2**33 MAC/s, the limit.
    # 12288 ends on a half tile; the widest dispatch counts, not the last one.
    check_budget(n=1024, d=1024, v=v, tile=8192, rate_macs_per_s=8589934592.0)
    with pytest.raises(LaunchBudgetError):
        check_budget(n=1024, d=1024, v=v, tile=8192, rate_macs_per_s=8589934591.0)


def test_check_budget_refuses_more_than_60_seconds_in_total() -> None:
    # every full tile takes exactly 1 s here, so only the number of tiles decides
    check_budget(n=1024, d=1024, v=8192 * 60, tile=8192, rate_macs_per_s=8589934592.0)
    with pytest.raises(LaunchBudgetError):
        check_budget(n=1024, d=1024, v=8192 * 61, tile=8192, rate_macs_per_s=8589934592.0)


class _KernelBuiltError(Exception):
    """The launcher got past its budget check."""


def _stop_at_kernel_build(monkeypatch: pytest.MonkeyPatch, builder: str) -> None:
    def stop(_row_tiles: int) -> None:
        raise _KernelBuiltError

    monkeypatch.setattr(launch, builder, stop)


@pytest.mark.parametrize(("launcher", "builder"), [
    (launch.backward_dhidden, "_backward_dhidden_kernel"),
    (launch.backward_dhidden_mma, "_backward_dhidden_mma_kernel"),
    (launch.backward_dw, "_backward_dw_kernel"),
])
def test_backward_launchers_count_a_full_tile_for_a_small_vocabulary(
    monkeypatch: pytest.MonkeyPatch, launcher: Callable[..., mx.array], builder: str,
) -> None:
    # 32768 * 8192 * 4096 MACs at half of 1,010 G MAC/s: 2.18 s. With 1024 columns it would
    # be 0.27 s and go through. The arrays are lazy and never evaluated.
    _stop_at_kernel_build(monkeypatch, builder)
    n, d, v = 32768, 4096, 256
    per_token = mx.zeros((n,))
    with pytest.raises(LaunchBudgetError):
        launcher(
            mx.zeros((n, d)), mx.zeros((v, d)), mx.zeros((n,), dtype=mx.int32),
            per_token, per_token, per_token,
            row_tiles=4, tile=8192, rate_macs_per_s=1010e9,
        )


@pytest.mark.parametrize("kind", ["dense", "quantized"])
def test_forward_launchers_check_the_real_vocabulary_size(
    monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    # 1024 * 4096 * 1024 = 2**32 MACs: exactly 1 s at 2**32 MAC/s passes the check, one
    # MAC/s slower is refused. The arrays are lazy and never evaluated.
    n, d, v = 1024, 1024, 4096
    hidden, targets = mx.zeros((n, d)), mx.zeros((n,), dtype=mx.int32)

    def run(rate: float) -> None:
        if kind == "dense":
            forward(hidden, mx.zeros((v, d)), targets,
                    row_tiles=4, tile=8192, rate_macs_per_s=rate)
        else:
            q = QuantSpec(
                w_q=mx.zeros((v, d // 8), dtype=mx.uint32), scales=mx.zeros((v, d // 64)),
                biases=mx.zeros((v, d // 64)), group_size=64, bits=4,
            )
            launch.forward_quantized(hidden, q, targets,
                                     row_tiles=4, tile=8192, rate_macs_per_s=rate)

    _stop_at_kernel_build(monkeypatch, "_dense_kernel" if kind == "dense" else "_quant_kernel")
    with pytest.raises(_KernelBuiltError):
        run(4294967296.0)
    with pytest.raises(LaunchBudgetError):
        run(4294967295.0)


@pytest.mark.metal
def test_calibrated_rate_is_plausible_and_cached() -> None:
    r1 = calibrated_rate(row_tiles=4, dtype=mx.bfloat16, n=2048, d=256, v=4096)
    r2 = calibrated_rate(row_tiles=4, dtype=mx.bfloat16, n=2048, d=256, v=4096)
    assert r1 == r2                       # cache hit — no second probe dispatch
    assert 1e9 < r1 < 1e14                # a real rate, post safety factor


@pytest.mark.metal
def test_calibrated_rate_quantized_is_plausible(monkeypatch: pytest.MonkeyPatch) -> None:
    # empty cache: another test's rate in the same n bucket must not answer for this shape
    monkeypatch.setattr(launch, "_RATE_CACHE", {})
    rate = launch.calibrated_rate_quantized(
        row_tiles=4, dtype=mx.bfloat16, n=2048, d=256, v=4096,
    )
    # Upper bound: about 10 times the rate recorded on an M1 Max, halved as it is here. A
    # timing that does not wait for the GPU reads far higher and should not pass.
    assert 1e9 < rate < 1e13


@pytest.mark.metal
def test_forward_with_calibrated_rate_runs_small_shape() -> None:
    mx.random.seed(5)
    hidden = mx.random.normal((64, 32)).astype(mx.bfloat16)
    w = mx.random.normal((1000, 32)).astype(mx.bfloat16)
    t = mx.random.randint(0, 1000, (64,))
    rate = calibrated_rate(row_tiles=4, dtype=mx.bfloat16, n=64, d=32, v=1000)
    lse, _tgt = forward(hidden, w, t, row_tiles=4, tile=1000, rate_macs_per_s=rate)
    assert bool(mx.isfinite(lse).all().item())


def _count_calibrate_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[], int]:
    """Monkeypatches launch.calibrate with a call-counting wrapper (same signature) and
    resets the module rate cache so the count reflects only THIS test's calls — a test
    that could pass on a warm cache from another test's key would be unable to fail."""
    monkeypatch.setattr(launch, "_RATE_CACHE", {})
    calls = 0
    real_calibrate = launch.calibrate

    def counting_calibrate(
        *, measure: Callable[[int], float], n: int, d: int, v: int, start_tile: int,
        max_stages: int = 3,
    ) -> float:
        nonlocal calls
        calls += 1
        return real_calibrate(
            measure=measure, n=n, d=d, v=v, start_tile=start_tile, max_stages=max_stages,
        )

    monkeypatch.setattr(launch, "calibrate", counting_calibrate)
    return lambda: calls


@pytest.mark.metal
def test_calibrated_rate_dense_positive_and_cache_hit_skips_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = _count_calibrate_calls(monkeypatch)
    r1 = launch.calibrated_rate(row_tiles=4, dtype=mx.bfloat16, n=64, d=64, v=1024)
    r2 = launch.calibrated_rate(row_tiles=4, dtype=mx.bfloat16, n=64, d=64, v=1024)
    assert r1 > 0
    assert r1 == r2                 # cache hit returns the identical value
    assert call_count() == 1        # ... without a second calibration run


@pytest.mark.metal
def test_calibrated_rate_quantized_positive_and_cache_hit_skips_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = _count_calibrate_calls(monkeypatch)
    r1 = launch.calibrated_rate_quantized(row_tiles=4, dtype=mx.bfloat16, n=64, d=64, v=1024)
    r2 = launch.calibrated_rate_quantized(row_tiles=4, dtype=mx.bfloat16, n=64, d=64, v=1024)
    assert r1 > 0
    assert r1 == r2                 # cache hit returns the identical value
    assert call_count() == 1        # ... without a second calibration run
