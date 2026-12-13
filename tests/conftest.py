import warnings
from collections.abc import Callable, Iterator

import mlx.core as mx
import pytest

from mlx_train_perf.bench import artifacts
from mlx_train_perf.core.guards import install_guardrails
from mlx_train_perf.core.kernel import launch

_GATED = ("metal", "smoke", "benchmark", "network", "guard")


def _markers_to_skip(run_flags: dict[str, bool]) -> set[str]:
    """Pure gating decision: a gated marker is skipped unless its --run-<name> flag is set."""
    return {m for m in _GATED if not run_flags.get(m, False)}


_COMPARATIVE_PEAK_FLOOR_BYTES = 16 * 1024**3


def _machine_supports_comparative_peaks(memory_size_bytes: int) -> bool:
    """Pure decision: tests that compare two real `mx.get_peak_memory()` readings are
    only meaningful on machines with >= 16 GiB physical memory. On the 7 GB GitHub
    macos-15 runners the packed-walk arm's peak swings run to run (measured ratios
    0.7446/0.7595/0.9039 against a locally-deterministic 0.988), landing on both sides
    of the broken-regime signatures -- the comparison discriminates nothing there. The
    fix is this honest skip, NOT a wider assertion band: the tight bands are what let
    the comparisons catch a real checkpointing regression on developer machines."""
    return memory_size_bytes >= _COMPARATIVE_PEAK_FLOOR_BYTES


def _comparative_peaks_unsupported_here() -> bool:
    try:
        memory_size = int(mx.device_info()["memory_size"])
    except Exception:  # no usable Metal device -- peak comparisons are moot anyway
        return True
    return not _machine_supports_comparative_peaks(memory_size)


needs_comparative_peak_room = pytest.mark.skipif(
    _comparative_peaks_unsupported_here(),
    reason="machine below the 16 GiB floor: comparative peak-memory readings are "
    "nondeterministic on small shared runners",
)

# Differentiating mlx-lm's sequential oracle costs a measured 4.05 MiB/token at
# the 0.8B geometry (bf16, B=1): 2.08 GiB at T=512, ~8.2 GiB at T=2048. CI
# runners are 7 GB and set_memory_limit is advisory (excess PAGES, gotcha 16).
needs_long_context_room = pytest.mark.skipif(
    int(mx.device_info()["memory_size"]) < 24 * 1024**3,
    reason="oracle backward at long T needs >= 24 GiB device memory",
)


# The loss kernel's rate measured at a production shape, 2,423.7 G MAC/s: the number
# `test_check_budget_passes_measured_production_rate` (test_kernel_guard.py) uses.
_MEASURED_KERNEL_RATE = 2.42e12


@pytest.fixture
def fixed_kernel_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """For tests that check loss values: the loss kernel's launch budget no longer depends
    on how fast the GPU was while it was measured. On a shared runner one slow measurement
    stays in the rate cache, and the budget check then refuses every later test that reads it.

    The probe dispatch and its evaluation still run, also while `mx.compile` traces, and the
    budget check still runs. Only the measured time is replaced. Tests about calibration,
    caching or refusal must not use this."""
    def _calibrate(*, measure: Callable[[int], float], start_tile: int, **_shape: int) -> float:
        measure(start_tile)
        return _MEASURED_KERNEL_RATE

    monkeypatch.setattr(launch, "_RATE_CACHE", {})
    monkeypatch.setattr(launch, "calibrate", _calibrate)


@pytest.fixture(autouse=True)
def _breach_flag_is_per_test() -> Iterator[None]:
    """A breach is process-final in production (the watchdog hard-exits right after
    recording it), so the flag is process-global. Tests that fire `on_breach` with an
    injected `exit_fn` survive it -- clear the flag so it cannot leak into the next test."""
    yield
    artifacts._BREACH.clear()


def pytest_addoption(parser: pytest.Parser) -> None:
    for m in _GATED:
        parser.addoption(f"--run-{m}", action="store_true", default=False)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    flags = {m: config.getoption(f"--run-{m}") for m in _GATED}
    to_skip = _markers_to_skip(flags)
    for item in items:
        for m in to_skip:
            if m in item.keywords:
                item.add_marker(pytest.mark.skip(reason=f"needs --run-{m}"))


@pytest.fixture(scope="session", autouse=True)
def _memory_guard() -> None:
    """House wired-limit caps, device-clamped (panic guard on any machine). Degrades
    gracefully where no usable Metal device exists (a CI runner without GPU must still
    run the pure default lane, not hard-fail at session setup)."""
    try:
        install_guardrails()
    except Exception as exc:  # broad by design — device query only; tests decide their own lane
        warnings.warn(f"memory guard not installed (no Metal device?): {exc}", stacklevel=1)
