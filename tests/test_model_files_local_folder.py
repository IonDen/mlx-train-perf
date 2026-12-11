"""The checked loader on whichever mlx-lm is installed, against local fake model folders.

These run mlx-lm's own path resolution (`mlx_lm.utils._download`) and config reader
for real: a local folder resolves to itself, so nothing is downloaded. Only the final
`mlx_lm.load` call is replaced by a recorder in the cases that would otherwise build a
model; the refusal case leaves the real `mlx_lm.load` reachable, so the test shows the
refusal comes from the package's own check and not from what a given mlx-lm does with
the config.
"""
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mlx_lm")

import mlx.core as mx
import mlx_lm
import mlx_lm.utils

from mlx_train_perf.adapters.model_files import load_mlx_lm_model
from mlx_train_perf.errors import AdapterError, ModelCodeRefusedError

_LLAMA = {"model_type": "llama", "vocab_size": 32, "hidden_size": 16,
          "num_hidden_layers": 1, "intermediate_size": 32, "num_attention_heads": 2,
          "num_key_value_heads": 1, "rms_norm_eps": 1e-5}


def _model_dir(root: Path, config: dict[str, Any]) -> Path:
    """A local model folder: `config.json`, an empty `model.safetensors` (so a load gets
    past the weight-file check) and a `custom_model.py` that leaves a marker file behind
    if anything ever executes it."""
    model = root / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    mx.save_safetensors(str(model / "model.safetensors"), {})
    marker = root / "executed"
    (model / "custom_model.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    return model


class _LoadRecorder:
    """Stands in for `mlx_lm.load`: records each call and returns a fixed pair."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> tuple[str, str]:
        self.calls.append((args, kwargs))
        return "the model", "the tokenizer"


def test_a_local_folder_resolves_and_loads_from_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the loader calling the installed mlx-lm's real `_download` or
    # `load_config` with arguments it does not accept (a TypeError on the first real
    # load), or passing any keyword to `mlx_lm.load` -- an opt-in to running the repo's
    # code included.
    model = _model_dir(tmp_path, _LLAMA)
    recorder = _LoadRecorder()
    monkeypatch.setattr(mlx_lm, "load", recorder)
    assert load_mlx_lm_model(str(model), revision="main") == ("the model", "the tokenizer")
    assert len(recorder.calls) == 1
    args, kwargs = recorder.calls[0]
    assert [Path(a).resolve() for a in args] == [model.resolve()]
    assert kwargs == {}


def test_model_file_is_refused_with_the_real_load_reachable(tmp_path: Path) -> None:
    # Catches: the loader leaving the `model_file` check to mlx-lm. mlx-lm 0.31.x then
    # executes `custom_model.py` (the marker appears); later versions raise their own
    # ValueError, not the package's typed refusal.
    model = _model_dir(tmp_path, {**_LLAMA, "model_file": "custom_model.py"})
    with pytest.raises(ModelCodeRefusedError) as info:
        load_mlx_lm_model(str(model))
    assert "custom_model.py" in str(info.value)
    assert not (tmp_path / "executed").exists()


def test_a_missing_download_helper_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: an mlx-lm without the private `_download` surfacing as a bare
    # AttributeError, or the loader falling back to `mlx_lm.load` with the unchecked id.
    model = _model_dir(tmp_path, _LLAMA)
    recorder = _LoadRecorder()
    monkeypatch.setattr(mlx_lm, "load", recorder)
    monkeypatch.delattr(mlx_lm.utils, "_download")
    monkeypatch.setattr(
        "mlx_train_perf._compat._installed_mlx_lm_version", lambda: "0.32.9"
    )
    with pytest.raises(AdapterError) as info:
        load_mlx_lm_model(str(model))
    message = str(info.value)
    assert "mlx-lm 0.32.9" in message
    assert "_download" in message
    assert recorder.calls == []
