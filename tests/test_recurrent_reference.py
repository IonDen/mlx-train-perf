import hashlib
import importlib
import inspect
from typing import Any

import pytest

pytest.importorskip("mlx_lm")

from mlx_lm.models.gated_delta import gated_delta_ops
from qwen35_tiny import tiny_qwen35

from mlx_train_perf import _compat
from mlx_train_perf.errors import UnverifiedMlxError
from mlx_train_perf.recurrent import reference
from mlx_train_perf.recurrent.reference import (
    PINNED_SOURCE_HASHES,
    mirrored_source_hashes,
    sequential_gated_delta,
)
from mlx_train_perf.recurrent.wrapper import enable_gated_delta_training

# The mlx-lm release the pins were recorded on.
_PINNED_MLX_LM = "0.31.3"


def test_sequential_oracle_is_mlx_lm_ops():
    assert sequential_gated_delta() is gated_delta_ops


def _assert_pins_match_or_the_gate_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """On mlx-lm 0.31.3 the mirrored sources equal the pins. On any other mlx-lm the
    GatedDelta training gate refuses, on the source comparison alone: the mlx version
    is pinned to the one the separate mlx gate admits, and the message must be the
    source gate's."""
    if _compat._installed_mlx_lm_version() == _PINNED_MLX_LM:
        assert mirrored_source_hashes() == PINNED_SOURCE_HASHES
        return
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_version", lambda: "0.32.0")
    with pytest.raises(UnverifiedMlxError, match="differs from the code mlx-train-perf"):
        enable_gated_delta_training(tiny_qwen35())


def test_mirrored_sources_match_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    # Catches: on 0.31.3, an mlx-lm patch changing any surface the proxy mirrors or the
    # parity oracle (silent semantic drift becomes red); on any other mlx-lm, a gate that
    # lets the training path run on code that differs from what was verified.
    _assert_pins_match_or_the_gate_refuses(monkeypatch)


def test_other_mlx_lm_branch_passes_when_the_gate_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the non-0.31.3 branch above asserting something the gate never does (a
    # wrong message, a wrong exception), so it would fail on a correct 0.32.2 install.
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_lm_version", lambda: "0.32.2")
    changed = {**PINNED_SOURCE_HASHES, "GatedDeltaNet.__call__": "0" * 64}
    monkeypatch.setattr(reference, "mirrored_source_hashes", lambda: dict(changed))
    _assert_pins_match_or_the_gate_refuses(monkeypatch)


def test_other_mlx_lm_branch_fails_when_the_gate_admits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the non-0.31.3 branch skipping or passing without a refusal, so a gate that
    # admits changed code on 0.32.2 would still leave this module green.
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_lm_version", lambda: "0.32.2")
    monkeypatch.setattr(reference, "mirrored_source_hashes", lambda: dict(PINNED_SOURCE_HASHES))
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        _assert_pins_match_or_the_gate_refuses(monkeypatch)


@pytest.mark.parametrize(
    ("key", "module", "qualname"),
    [
        ("compute_g", "mlx_lm.models.gated_delta", "compute_g"),
        ("_gated_delta_step_ops", "mlx_lm.models.gated_delta", "_gated_delta_step_ops"),
        ("TextModel.cast_predicate", "mlx_lm.models.qwen3_5", "TextModel.cast_predicate"),
    ],
)
def test_the_hasher_hashes_each_surface_own_source(key: str, module: str, qualname: str) -> None:
    # Catches: a broken hasher (the module's source hashed instead of the function's, a
    # wrong attribute walk, another encoding) that the pin check cannot see on an mlx-lm
    # other than 0.31.3, where it only takes the "gate refuses" branch. The expected hash
    # is built here from `importlib` and `inspect` (UTF-8 bytes of `inspect.getsource`,
    # a @property read through its getter), not through the hasher's own helper, so it
    # holds on any mlx-lm. These three surfaces are the same on mlx-lm 0.31.3 and 0.32.2.
    obj: Any = importlib.import_module(module)
    for part in qualname.split("."):
        obj = inspect.getattr_static(obj, part)
    if isinstance(obj, property):
        obj = obj.fget
    expected = hashlib.sha256(inspect.getsource(obj).encode("utf-8")).hexdigest()
    assert mirrored_source_hashes()[key] == expected
