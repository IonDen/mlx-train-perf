"""The GatedDelta training mlx gate: `enable_gated_delta_training` runs only on the mlx
versions GatedDelta training is verified on (`{"0.32.0"}`), unless the caller opts in
with `allow_unverified_mlx=True`.

The installed version is faked through `_compat._installed_mlx_version`, so every case
runs on whatever mlx the venv holds. The tiny qwen3_5 model is built in-process; no
checkpoint is loaded. The last sections cover the callers that opt in on their own: the
two qwen3_5 bench scripts and the smoke child, each of which passes the opt-in only
outside the verified set and records that it did.
"""
import importlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mlx_lm")

from qwen35_tiny import tiny_qwen35

from mlx_train_perf import _compat
from mlx_train_perf.errors import (
    RecurrentInputError,
    UnsupportedRecurrentError,
    UnverifiedMlxError,
)
from mlx_train_perf.recurrent.reference import PINNED_SOURCE_HASHES
from mlx_train_perf.recurrent.wrapper import (
    GatedDeltaTrainingProxy,
    enable_gated_delta_training,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"

# The one command that installs the verified versions, as the docs give it.
_INSTALL_COMMAND = 'pip install "mlx-train-perf[mlx-lm]" "mlx==0.32.0" "mlx-lm==0.31.3"'


@pytest.fixture(autouse=True)
def _mirrored_sources_verified(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pins the mirrored mlx-lm sources to the pinned hashes, so every case here checks
    the mlx version gate alone, whatever mlx-lm the venv holds. The source gate is tested
    in `test_mirrored_source_gate.py`."""
    monkeypatch.setattr(
        "mlx_train_perf.recurrent.reference.mirrored_source_hashes",
        lambda: dict(PINNED_SOURCE_HASHES),
    )


def _fake_mlx(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_version", lambda: version)


def _linear_attn_ids(model: Any) -> list[int | None]:
    # `id()`, not the module: `nn.Module` subclasses `dict` and compares by value, which
    # would hide a same-content replacement.
    return [
        id(layer.linear_attn) if layer.is_linear else None
        for layer in model.language_model.model.layers
    ]


def _wrapped_count(model: Any) -> int:
    return sum(
        isinstance(layer.linear_attn, GatedDeltaTrainingProxy)
        for layer in model.language_model.model.layers
        if layer.is_linear
    )


# ---------------------------------------------------------------------------
# the gate on `enable_gated_delta_training`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", ["0.32.5", "0.32.4"])
def test_unverified_mlx_is_refused_and_the_message_names_the_way_out(
    monkeypatch: pytest.MonkeyPatch, version: str,
) -> None:
    # Catches: the wrapper never calling the gate, the gate reusing the loss and
    # attention verified set (which holds 0.32.5), or a message that leaves out the
    # opt-in or the verified version.
    _fake_mlx(monkeypatch, version)
    with pytest.raises(UnverifiedMlxError) as ei:
        enable_gated_delta_training(tiny_qwen35())
    msg = str(ei.value)
    assert version in msg
    assert "allow_unverified_mlx=True" in msg
    assert "mlx==0.32.0" in msg


def test_opt_in_on_unverified_mlx_returns_the_wrapped_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: `allow_unverified_mlx` not reaching the gate (the call still refuses), or
    # the opt-in path returning before the layers are wrapped.
    _fake_mlx(monkeypatch, "0.32.5")
    model = tiny_qwen35()
    result = enable_gated_delta_training(model, allow_unverified_mlx=True)
    assert result is model
    assert _wrapped_count(model) == 2  # tiny_qwen35: 4 layers, every 2nd full attention


def test_verified_mlx_wraps_without_the_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    # Catches: a gate that refuses every version, or one that refuses 0.32.0.
    _fake_mlx(monkeypatch, "0.32.0")
    model = tiny_qwen35()
    enable_gated_delta_training(model)
    assert _wrapped_count(model) == 2


def test_refusal_leaves_the_layers_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    # Catches: the gate placed after the wrap loop, so a refused call has already
    # replaced some `linear_attn` modules.
    _fake_mlx(monkeypatch, "0.32.5")
    model = tiny_qwen35()
    before = _linear_attn_ids(model)
    with pytest.raises(UnverifiedMlxError):
        enable_gated_delta_training(model)
    assert _linear_attn_ids(model) == before
    assert _wrapped_count(model) == 0


@pytest.mark.parametrize(
    ("target", "kwargs", "error"),
    [
        ("qwen35", {"impl": "bogus"}, RecurrentInputError),
        ("not-a-model", {}, UnsupportedRecurrentError),
        ("qwen3-next", {}, UnsupportedRecurrentError),
    ],
)
def test_bad_input_raises_its_own_error_before_the_mlx_gate(
    monkeypatch: pytest.MonkeyPatch, target: str, kwargs: dict[str, Any], error: type,
) -> None:
    # Catches: the mlx gate placed before the impl or model-family check, so bad input on
    # an unverified mlx raises `UnverifiedMlxError` instead of the 0.9.x error types.
    _fake_mlx(monkeypatch, "0.32.5")
    if target == "qwen35":
        model: Any = tiny_qwen35()
    elif target == "qwen3-next":
        model = type("Model", (), {"__module__": "mlx_lm.models.qwen3_next"})()
    else:
        model = object()
    with pytest.raises(error):
        enable_gated_delta_training(model, **kwargs)


def test_opt_in_on_unverified_mlx_warns_once_naming_the_version_and_the_verified_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the opt-in on an unverified mlx passing silently (the documented warning
    # missing), a warning without the installed version or the verified set, a second
    # warning, or a stacklevel that blames this package's frame instead of the caller.
    _fake_mlx(monkeypatch, "0.32.5")
    model = tiny_qwen35()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert enable_gated_delta_training(model, allow_unverified_mlx=True) is model
    found = [w for w in record if issubclass(w.category, UserWarning)]
    assert len(found) == 1
    msg = str(found[0].message)
    assert "mlx 0.32.5" in msg
    assert "mlx==0.32.0" in msg
    assert found[0].filename == __file__


def test_verified_mlx_with_the_opt_in_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    # Catches: the warning raised on every opt-in call, verified mlx included.
    _fake_mlx(monkeypatch, "0.32.0")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        enable_gated_delta_training(tiny_qwen35(), allow_unverified_mlx=True)
    assert [w for w in record if issubclass(w.category, UserWarning)] == []


def test_the_mlx_refusal_ends_with_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a refusal that names mlx 0.32.0 alone (a fresh `[mlx-lm]` install brings
    # mlx-lm 0.32.x, which needs a newer mlx), or text after the command that a copied
    # line would carry.
    _fake_mlx(monkeypatch, "0.32.5")
    with pytest.raises(UnverifiedMlxError) as ei:
        enable_gated_delta_training(tiny_qwen35())
    assert str(ei.value).endswith(f": {_INSTALL_COMMAND}")


def _pair_commands(text: str) -> list[str]:
    """Every line of `text` that installs an exact mlx-lm, without its indentation."""
    return [ln.strip() for ln in text.splitlines() if "pip install" in ln and "mlx-lm==" in ln]


@pytest.mark.parametrize(
    "line",
    [
        'pip install "mlx-lm==0.32.2"',
        '    pip install "mlx-lm==0.32.2"',
        'uv pip install "mlx-lm==0.32.2"',
        '$ python -m pip install "mlx-lm==0.32.2"',
    ],
)
def test_a_second_install_command_on_the_page_is_seen(line: str) -> None:
    # Catches: a docs check that reads only lines starting with `pip install`, so a wrong
    # command that is indented or starts with `uv pip install` stays on the page unseen.
    page = f"Install the pair:\n\n{_INSTALL_COMMAND}\n\nor\n\n{line}\n"
    assert _pair_commands(page) == [_INSTALL_COMMAND, line.strip()]


def test_the_docs_give_the_command_the_code_prints() -> None:
    # Catches: the command changed on the page or in the code but not in both, a second
    # and different command on the page, or no command there at all.
    page = (_REPO_ROOT / "docs" / "gated-delta.md").read_text(encoding="utf-8")
    assert _pair_commands(page) == [_INSTALL_COMMAND]
    assert _compat.gated_delta_install_hint() == _INSTALL_COMMAND


def test_the_scheduled_job_installs_the_pair_the_command_names() -> None:
    # Catches: the pair's entry deleted, commented out, or left on an old pair after the
    # verified versions move. Without it no scheduled run tests the published command.
    job = _REPO_ROOT / ".github" / "workflows" / "newest-transformers.yml"
    pair = _INSTALL_COMMAND.removeprefix("pip install ").replace("mlx-train-perf[", ".[")
    lines = [line.strip() for line in job.read_text(encoding="utf-8").splitlines()]
    assert f"install: '{pair}'" in lines


def test_the_install_command_pins_one_mlx_when_several_are_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: every verified mlx written into the command (pip cannot install two), or
    # the newest one picked by string order, where "0.32.9" sorts after "0.32.10".
    monkeypatch.setattr(
        _compat, "GATED_DELTA_VERIFIED_MLX_VERSIONS",
        frozenset({"0.32.0", "0.32.9", "0.32.10"}),
    )
    assert _compat.gated_delta_install_hint() == _INSTALL_COMMAND.replace(
        '"mlx==0.32.0"', '"mlx==0.32.10"'
    )


def test_the_gate_reads_the_version_on_each_call(monkeypatch: pytest.MonkeyPatch) -> None:
    # Catches: the installed version cached at import time, so a process that reads the
    # version once keeps the first answer.
    _fake_mlx(monkeypatch, "0.32.0")
    _compat.check_gated_delta_mlx_verified(allow_unverified=False)
    _fake_mlx(monkeypatch, "0.32.5")
    with pytest.raises(UnverifiedMlxError):
        _compat.check_gated_delta_mlx_verified(allow_unverified=False)


# ---------------------------------------------------------------------------
# the layer-parity module's skip
# ---------------------------------------------------------------------------


def _parity_module() -> Any:
    return importlib.import_module("test_recurrent_layer_parity")


def test_parity_skip_reason_names_the_installed_and_the_verified_version() -> None:
    # Catches: a skip reason that hides which mlx was found, or which one is verified.
    reason = _parity_module()._gated_delta_parity_skip_reason("0.32.5")
    assert reason is not None
    assert "0.32.5" in reason
    assert "0.32.0" in reason


def test_parity_runs_on_the_verified_version() -> None:
    # Catches: a skip that fires on 0.32.0 too, so the parity pins never run.
    assert _parity_module()._gated_delta_parity_skip_reason("0.32.0") is None


# ---------------------------------------------------------------------------
# callers that opt in on their own: the two bench scripts and the smoke child
# ---------------------------------------------------------------------------


def _script(name: str) -> Any:
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    return importlib.import_module(name)


def _fake_mlx_lm_load(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx_lm  # noqa: PLC0415

    monkeypatch.setattr(mlx_lm, "load", lambda *_a, **_k: (tiny_qwen35(), None))


def _stub_wired_cap(monkeypatch: pytest.MonkeyPatch, module: Any) -> None:
    # `install_guardrails` resets the process wired limit; the scripts call it again
    # after training. Not what these tests are about, so it is a no-op here.
    monkeypatch.setattr(module, "install_guardrails", lambda: 0)
    monkeypatch.setattr(module, "wired_cap_holds", lambda **_k: True)


def _train_condition(arm: str) -> Any:
    mod = _script("bench_qwen35_training")
    return mod.TrainCondition(
        name=f"{arm}_s16", model="m", revision=None, arm=arm, seq_len=16, batch=1,
        steps=1, lora_rank=4, lora_layers=-1, learning_rate=1e-5, seed=0,
        grad_checkpoint=False,
    )


@pytest.mark.parametrize(
    ("version", "arm", "expected"),
    [("0.32.5", "chunked", True), ("0.32.5", "sequential", True),
     ("0.32.0", "chunked", False), ("0.32.5", "stock", False)],
)
def test_training_bench_records_whether_it_opted_in(
    monkeypatch: pytest.MonkeyPatch, version: str, arm: str, expected: bool,
) -> None:
    # Catches: the bench refusing on 0.32.5 (no opt-in passed), opting in on 0.32.0 too,
    # or a result record that does not say whether the opt-in was used.
    mod = _script("bench_qwen35_training")
    _fake_mlx(monkeypatch, version)
    _fake_mlx_lm_load(monkeypatch)
    _stub_wired_cap(monkeypatch, mod)
    monkeypatch.setattr(mod, "_run_train_steps", lambda *_a, **_k: [])
    fields = mod.measure_condition(_train_condition(arm))
    assert fields["gated_delta_allow_unverified_mlx"] is expected


def _convergence_condition(arm: str, data: Path) -> Any:
    mod = _script("bench_qwen35_convergence")
    return mod.build_condition(
        model="m", revision=None, data=str(data), dataset_sha="x", arm=arm,
        max_seq_length=16, batch_size=1, steps=1, val_every=1, val_examples=1,
        lora_rank=4, lora_layers=-1, learning_rate=1e-5, seed=0, grad_checkpoint=False,
    )


@pytest.mark.parametrize(
    ("version", "arm", "expected"),
    [("0.32.5", "enabled", True), ("0.32.0", "enabled", False), ("0.32.5", "stock", False)],
)
def test_convergence_bench_records_whether_it_opted_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, arm: str, expected: bool,
) -> None:
    # Catches: the same three faults as the training bench, in the convergence bench.
    from mlx_lm.tuner import trainer  # noqa: PLC0415

    mod = _script("bench_qwen35_convergence")
    data = tmp_path / "data.jsonl"
    data.write_text(
        "\n".join(json.dumps({"tokens": [1, 2, 3, 4], "offset": 0}) for _ in range(3)),
        encoding="utf-8",
    )
    _fake_mlx(monkeypatch, version)
    _fake_mlx_lm_load(monkeypatch)
    _stub_wired_cap(monkeypatch, mod)
    monkeypatch.setattr(trainer, "train", lambda **_k: None)
    fields = mod.run_convergence(
        _convergence_condition(arm, data), out_path=tmp_path / "out.json", identity={},
    )
    assert fields["gated_delta_allow_unverified_mlx"] is expected


@pytest.mark.parametrize(("version", "opted_in"), [("0.32.5", True), ("0.32.0", False)])
def test_smoke_child_opts_in_only_outside_the_verified_set_and_says_so(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    version: str, opted_in: bool,
) -> None:
    # Catches: the smoke child refusing on 0.32.5, opting in on 0.32.0, or opting in
    # without a line in its output that says so.
    child = importlib.import_module("_qwen35_smoke_child")
    _fake_mlx(monkeypatch, version)
    model = tiny_qwen35()
    child._enable_gated_delta(model)
    out = capsys.readouterr().out
    assert _wrapped_count(model) == 2
    assert ("allow_unverified_mlx=True" in out) is opted_in
    if opted_in:
        assert version in out
