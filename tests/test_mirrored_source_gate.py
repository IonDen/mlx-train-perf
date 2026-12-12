"""The GatedDelta source gate: `enable_gated_delta_training` compares the mlx-lm code the
training path mirrors with the hashes this release pinned, at enable time, and refuses
when they differ unless the caller opts in with `allow_unverified_mlx=True`. The opt-in
still compares them, and warns once when they differ.

The mlx version is pinned to 0.32.0 (the version the separate mlx gate admits) in every
test here, so the mlx gate never answers first and each refusal seen is the source
gate's own. The installed mlx-lm version and the hashes are faked, so each case runs on
whatever mlx-lm the venv holds. The tiny qwen3_5 model is built in-process; no checkpoint
is loaded.
"""
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mlx_lm")

from qwen35_tiny import tiny_qwen35

from mlx_train_perf.errors import (
    MissingDependencyError,
    RecurrentInputError,
    UnsupportedRecurrentError,
    UnverifiedMlxError,
)
from mlx_train_perf.recurrent import reference
from mlx_train_perf.recurrent.reference import (
    PINNED_SOURCE_HASHES,
    check_mirrored_sources_verified,
)
from mlx_train_perf.recurrent.wrapper import (
    GatedDeltaTrainingProxy,
    enable_gated_delta_training,
)

_CHANGED_KEY = "GatedDeltaNet.__call__"

# The one command that installs the verified versions, as the docs give it.
_INSTALL_COMMAND = 'pip install "mlx-train-perf[mlx-lm]" "mlx==0.32.0" "mlx-lm==0.31.3"'


@pytest.fixture(autouse=True)
def _mlx_gate_admits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_version", lambda: "0.32.0")


def _fake_mlx_lm(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_lm_version", lambda: version)


def _fake_hashes(monkeypatch: pytest.MonkeyPatch, *, changed: bool) -> None:
    hashes = dict(PINNED_SOURCE_HASHES)
    if changed:
        hashes[_CHANGED_KEY] = "0" * 64
    monkeypatch.setattr(reference, "mirrored_source_hashes", lambda: dict(hashes))


def _linear_attn_ids(model: Any) -> list[int | None]:
    # `id()`, not the module: `nn.Module` subclasses `dict` and compares by value.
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


def test_changed_mirrored_source_is_refused_and_the_message_names_the_way_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: `enable_gated_delta_training` never calling the source gate (only the mlx
    # version gate), or a message that leaves out the installed mlx-lm, the reason or
    # the opt-in.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    _fake_hashes(monkeypatch, changed=True)
    with pytest.raises(UnverifiedMlxError) as ei:
        enable_gated_delta_training(tiny_qwen35())
    msg = str(ei.value)
    assert "mlx-lm 0.32.2" in msg
    assert "differs from the code mlx-train-perf was verified against" in msg
    assert _CHANGED_KEY in msg
    assert "allow_unverified_mlx=True" in msg


def test_refusal_leaves_the_layers_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    # Catches: the source gate placed after the wrap loop, so a refused call has already
    # replaced some `linear_attn` modules.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    _fake_hashes(monkeypatch, changed=True)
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
    ],
)
def test_bad_input_raises_its_own_error_before_the_source_gate(
    monkeypatch: pytest.MonkeyPatch, target: str, kwargs: dict[str, Any], error: type,
) -> None:
    # Catches: the source gate placed before the impl or model-family check, so bad
    # input with changed mirrored sources raises `UnverifiedMlxError` instead of the
    # 0.9.x error types.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    _fake_hashes(monkeypatch, changed=True)
    model = tiny_qwen35() if target == "qwen35" else object()
    with pytest.raises(error):
        enable_gated_delta_training(model, **kwargs)


def test_a_valid_model_meets_the_source_gate_before_its_layers_are_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the source gate moved after the layer walk (a MoE or layer_types
    # refusal would then answer first on changed code); the cheap input checks only
    # move ahead of it.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    _fake_hashes(monkeypatch, changed=True)
    model = tiny_qwen35()
    model.language_model.args.num_experts = 4
    with pytest.raises(UnverifiedMlxError, match="differs from the code"):
        enable_gated_delta_training(model)


def test_the_source_refusal_ends_with_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a refusal that names mlx-lm 0.31.3 alone (it needs mlx 0.32.0 beside it), or
    # text after the command that a copied line would carry.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    _fake_hashes(monkeypatch, changed=True)
    with pytest.raises(UnverifiedMlxError) as ei:
        check_mirrored_sources_verified(allow_unverified=False)
    assert str(ei.value).endswith(f": {_INSTALL_COMMAND}")


def test_a_missing_mlx_lm_error_ends_with_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the error telling the user to install the `[mlx-lm]` extra alone, which
    # brings an mlx-lm this same path then refuses.
    model = tiny_qwen35()
    monkeypatch.setitem(sys.modules, "mlx_lm", None)  # `import mlx_lm` raises ImportError
    with pytest.raises(MissingDependencyError) as ei:
        enable_gated_delta_training(model)
    assert str(ei.value).endswith(f": {_INSTALL_COMMAND}")


@pytest.mark.parametrize(
    ("raised", "cause"),
    [
        ("ImportError(\"cannot import name 'X' from 'transformers'\")",
         "ImportError: cannot import name 'X' from 'transformers'"),
        # What mlx-lm 0.31.3 raises on transformers 5.13.0.
        ("AttributeError(\"'str' object has no attribute '__module__'\")",
         "AttributeError: 'str' object has no attribute '__module__'"),
    ],
    ids=["import-error", "attribute-error"],
)
def test_an_installed_mlx_lm_that_fails_to_import_gives_the_cause_and_the_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, raised: str, cause: str,
) -> None:
    # Catches: an AttributeError from the import escaping without the install command, or
    # a message that hides why an installed mlx-lm did not import. The broken mlx-lm is a
    # real package on sys.path, so the import system raises the error itself.
    (tmp_path / "mlx_lm").mkdir()
    (tmp_path / "mlx_lm" / "__init__.py").write_text(f"raise {raised}\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [m for m in sys.modules if m.split(".")[0] == "mlx_lm"]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(MissingDependencyError) as ei:
        check_mirrored_sources_verified(allow_unverified=False)
    msg = str(ei.value)
    assert cause in msg
    assert msg.endswith(f": {_INSTALL_COMMAND}")
    assert cause.startswith(f"{type(ei.value.__cause__).__name__}:")


def test_a_surface_that_no_longer_resolves_is_named_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: one unresolvable surface emptying the whole comparison, so every mirrored
    # surface is named as changed and the message points at the wrong code.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    live = reference.mirrored_source_hashes()
    missing = ("gone", "mlx_lm.models.qwen3_5", "NoSuchClass.__call__")
    monkeypatch.setattr(reference, "_MIRRORED", (*reference._MIRRORED, missing))
    monkeypatch.setattr(reference, "PINNED_SOURCE_HASHES", {**live, "gone": "0" * 64})
    with pytest.raises(UnverifiedMlxError) as ei:
        check_mirrored_sources_verified(allow_unverified=False)
    msg = str(ei.value)
    assert "in gone." in msg
    assert [key for key in live if key in msg] == []


def test_opt_in_with_changed_sources_returns_the_wrapped_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: `allow_unverified_mlx` reaching the mlx gate but not the source gate, so
    # the documented opt-in still refuses.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    _fake_hashes(monkeypatch, changed=True)
    model = tiny_qwen35()
    with pytest.warns(UserWarning, match="differs from the code"):
        assert enable_gated_delta_training(model, allow_unverified_mlx=True) is model
    assert _wrapped_count(model) == 2  # tiny_qwen35: 4 layers, every 2nd full attention


def test_matching_sources_wrap_without_the_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    # Catches: a gate that refuses every mlx-lm other than 0.31.3 by version string,
    # instead of comparing the mirrored code itself.
    _fake_mlx_lm(monkeypatch, "0.32.9")
    _fake_hashes(monkeypatch, changed=False)
    model = tiny_qwen35()
    enable_gated_delta_training(model)
    assert _wrapped_count(model) == 2


def test_a_mirrored_surface_that_no_longer_resolves_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a renamed or removed mirrored function escaping as a bare AttributeError
    # (or being skipped), instead of the typed refusal with the opt-in in its message.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    missing = ("gone", "mlx_lm.models.qwen3_5", "NoSuchClass.__call__")
    monkeypatch.setattr(reference, "_MIRRORED", (*reference._MIRRORED, missing))
    monkeypatch.setattr(
        reference, "PINNED_SOURCE_HASHES", {**PINNED_SOURCE_HASHES, "gone": "0" * 64}
    )
    with pytest.raises(UnverifiedMlxError) as ei:
        check_mirrored_sources_verified(allow_unverified=False)
    assert "allow_unverified_mlx=True" in str(ei.value)
    assert "mlx-lm 0.32.2" in str(ei.value)


def test_the_gate_reads_the_sources_on_each_call(monkeypatch: pytest.MonkeyPatch) -> None:
    # Catches: the hashes computed once (at import or first call) and cached, so a gate
    # that passed once keeps passing.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    _fake_hashes(monkeypatch, changed=False)
    check_mirrored_sources_verified(allow_unverified=False)
    _fake_hashes(monkeypatch, changed=True)
    with pytest.raises(UnverifiedMlxError):
        check_mirrored_sources_verified(allow_unverified=False)


def test_a_mirrored_module_that_no_longer_imports_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a mirrored mlx-lm module that was removed or renamed surfacing as the
    # "could not import mlx-lm" error (mlx-lm is installed; its code changed) instead of
    # the typed refusal with the opt-in in its message.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    missing = ("gone_module", "mlx_lm.models.no_such_module", "Model.__call__")
    monkeypatch.setattr(reference, "_MIRRORED", (*reference._MIRRORED, missing))
    monkeypatch.setattr(
        reference, "PINNED_SOURCE_HASHES", {**PINNED_SOURCE_HASHES, "gone_module": "0" * 64}
    )
    with pytest.raises(UnverifiedMlxError) as ei:
        check_mirrored_sources_verified(allow_unverified=False)
    assert "gone_module" in str(ei.value)
    assert "allow_unverified_mlx=True" in str(ei.value)


def _user_warnings(record: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [w for w in record if issubclass(w.category, UserWarning)]


def test_opt_in_with_changed_sources_warns_once_naming_each_surface_and_the_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the opt-in skipping the source comparison (no warning, the changed code
    # is accepted silently), a warning that leaves out a changed surface, the
    # installed mlx-lm or the verified one, a warning per surface instead of one, a raise
    # instead of a warning, or a stacklevel that blames this package's own frame and not
    # the caller.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    hashes = {**PINNED_SOURCE_HASHES, _CHANGED_KEY: "0" * 64, "gated_delta_kernel": "1" * 64}
    monkeypatch.setattr(reference, "mirrored_source_hashes", lambda: dict(hashes))
    model = tiny_qwen35()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert enable_gated_delta_training(model, allow_unverified_mlx=True) is model
    found = _user_warnings(record)
    assert len(found) == 1
    msg = str(found[0].message)
    assert "mlx-lm 0.32.2" in msg
    assert "mlx-lm 0.31.3" in msg
    assert _CHANGED_KEY in msg
    assert "gated_delta_kernel" in msg
    assert found[0].filename == __file__
    assert _wrapped_count(model) == 2


def test_opt_in_with_matching_sources_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    # Catches: the opt-in warning on every call, whether or not the mirrored code changed.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    _fake_hashes(monkeypatch, changed=False)
    model = tiny_qwen35()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        enable_gated_delta_training(model, allow_unverified_mlx=True)
    assert _user_warnings(record) == []
    assert _wrapped_count(model) == 2


def test_refusal_without_the_opt_in_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    # Catches: the gate warning before it raises, so a refused caller sees both.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    _fake_hashes(monkeypatch, changed=True)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with pytest.raises(UnverifiedMlxError):
            check_mirrored_sources_verified(allow_unverified=False)
    assert _user_warnings(record) == []


def test_opt_in_with_unreadable_sources_warns_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: a source that can no longer be read reaching the opted-in caller as a raw
    # OSError, or being accepted without a warning.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with monkeypatch.context() as m:
            m.setattr(reference.inspect, "getsource", _raise(OSError("could not get source")))
            check_mirrored_sources_verified(allow_unverified=True)
    found = _user_warnings(record)
    assert len(found) == 1
    assert "mlx-lm 0.32.2" in str(found[0].message)
    assert _CHANGED_KEY in str(found[0].message)


def _raise(exc: Exception) -> Any:
    def _getsource(_obj: object) -> str:
        raise exc

    return _getsource


@pytest.mark.parametrize(
    "exc", [OSError("could not get source"), TypeError("not a module, class or function")]
)
def test_an_unreadable_source_is_refused(
    monkeypatch: pytest.MonkeyPatch, exc: Exception,
) -> None:
    # Catches: `OSError` (source file gone) or `TypeError` (the name is now a builtin or
    # a C object) dropped from the gate's except list, so it escapes as a raw error
    # instead of the typed refusal with the opt-in in its message.
    _fake_mlx_lm(monkeypatch, "0.32.2")
    with monkeypatch.context() as m:
        m.setattr(reference.inspect, "getsource", _raise(exc))
        with pytest.raises(UnverifiedMlxError) as ei:
            check_mirrored_sources_verified(allow_unverified=False)
    assert "allow_unverified_mlx=True" in str(ei.value)
    assert _CHANGED_KEY in str(ei.value)
