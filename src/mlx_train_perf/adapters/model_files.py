"""Loading an mlx-lm model without running code the model repo ships.

mlx-lm `load` builds a model from the Python file a model's `config.json` names under
`"model_file"`: 0.31.x imports and executes it with no way to turn this off, and later
releases execute it only behind an opt-in that this package never passes.
`load_mlx_lm_model` resolves the model directory first (the same local-path-or-Hub-snapshot
resolution `mlx_lm.load` does), reads its config, refuses a config that sets `model_file`
whatever the installed mlx-lm would do with it, and then loads from that same directory,
so the files loaded are the files that were checked.
"""
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

from mlx_train_perf.errors import AdapterError, ModelCodeRefusedError

_MODEL_FILE_KEY = "model_file"


def refuse_model_file(config: Mapping[str, object], *, model: str) -> None:
    """Raises `ModelCodeRefusedError` when `config` (a model's parsed `config.json`)
    sets `model_file`, whatever its value."""
    if _MODEL_FILE_KEY in config:
        raise ModelCodeRefusedError(
            f"{model}: config.json sets {_MODEL_FILE_KEY} "
            f"({config[_MODEL_FILE_KEY]!r}), which makes mlx-lm execute that Python file "
            "to build the model; mlx-train-perf never runs code a model repo ships, so it "
            "refuses this model"
        )


def _resolve_model_path(mlx_lm_utils: Any) -> Callable[..., Any]:
    """mlx-lm's own path resolution for `load` (a local directory as is, otherwise a Hub
    snapshot): the private `mlx_lm.utils._download` in every mlx-lm the extra admits."""
    download = getattr(mlx_lm_utils, "_download", None)
    if download is None:
        from mlx_train_perf._compat import _installed_mlx_lm_version  # noqa: PLC0415

        raise AdapterError(
            f"mlx-lm {_installed_mlx_lm_version()} has no mlx_lm.utils._download, the "
            "model-path resolution mlx-train-perf checks a model's config through before "
            "loading it; install an mlx-lm inside the range the 'mlx-lm' extra allows"
        )
    return cast("Callable[..., Any]", download)


def load_mlx_lm_model(model_id: str, *, revision: str | None = None) -> tuple[Any, Any]:
    """`mlx_lm.load(model_id, revision=revision)`, refusing a model whose config sets
    `model_file` before anything is loaded. Returns mlx-lm's `(model, tokenizer)`."""
    import mlx_lm  # noqa: PLC0415 -- optional dependency, imported on use
    import mlx_lm.utils  # noqa: PLC0415

    download = _resolve_model_path(mlx_lm.utils)
    model_path = Path(download(model_id, revision=revision))
    refuse_model_file(mlx_lm.utils.load_config(model_path), model=model_id)
    return cast("tuple[Any, Any]", mlx_lm.load(str(model_path)))
