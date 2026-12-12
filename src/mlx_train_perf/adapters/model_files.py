"""Loading an mlx-lm model without running the model code its repo may ship.

mlx-lm `load` builds a model from the Python file a model's `config.json` names under
`"model_file"`: 0.31.x imports and executes it with no way to turn this off, and later
releases execute it only behind an opt-in that this package never passes.
`load_mlx_lm_model` resolves the model directory first (the same local-path-or-Hub-snapshot
resolution `mlx_lm.load` does), reads its config, refuses a config that sets `model_file`
whatever the installed mlx-lm would do with it, and then loads from that same directory,
so the files loaded are the files that were checked.

This covers `model_file` only. The tokenizer is loaded through transformers, which can ask on
the terminal whether to run tokenizer code the repo ships, and runs it on a yes.

Before any of that, `load_mlx_lm_model` refuses a transformers older than `MIN_TRANSFORMERS`,
the first release with the fix for security advisory GHSA-x9r9-c232-4q39. The range of the
`mlx-lm` extra does not stop a later install from putting an older one back.
"""
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

from mlx_train_perf.errors import AdapterError, ModelCodeRefusedError

# The transformers floor of the `mlx-lm` extra in pyproject.toml; a test compares the two.
MIN_TRANSFORMERS = "5.17.0"

_MODEL_FILE_KEY = "model_file"


def refuse_old_transformers(installed: object) -> None:
    """Raises `AdapterError` when `installed` (`transformers.__version__`) is older than
    `MIN_TRANSFORMERS` or is not a version. A pre-release of the floor itself (5.17.0.dev0,
    5.17.0rc1) is older: it was built before the release, so it may lack a fix the release
    has. A development build of a later release passes."""
    from packaging.version import InvalidVersion, Version  # noqa: PLC0415 -- in the extra

    try:
        if Version(str(installed)) >= Version(MIN_TRANSFORMERS):
            return
        found = f"transformers {installed} is installed"
    except InvalidVersion:
        found = f"the installed transformers gives {installed!r} as its version"
    raise AdapterError(
        f"{found}, but mlx-train-perf loads models only with transformers {MIN_TRANSFORMERS} or "
        "newer, the first release with the fix for security advisory GHSA-x9r9-c232-4q39; "
        "upgrade it: "
        f'pip install --upgrade "transformers>={MIN_TRANSFORMERS}"'
    )


def import_mlx_lm() -> Any:
    """Imports and returns `mlx_lm`. Some older transformers releases break that import, so
    when it fails and the installed transformers is older than `MIN_TRANSFORMERS`, raises
    `refuse_old_transformers`'s `AdapterError` from the import's own error. Any other failure
    comes out unchanged."""
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    try:
        import mlx_lm  # noqa: PLC0415 -- optional dependency, imported on use
        import mlx_lm.utils  # noqa: PLC0415
    except Exception as exc:
        # The version comes from the package metadata, because transformers itself may be
        # what cannot be imported.
        try:
            refuse_old_transformers(version("transformers"))
        except PackageNotFoundError:
            pass
        except AdapterError as refusal:
            raise refusal from exc
        raise
    return mlx_lm


def refuse_model_file(config: Mapping[str, object], *, model: str) -> None:
    """Raises `ModelCodeRefusedError` when `config` (a model's parsed `config.json`)
    sets `model_file`, whatever its value."""
    if _MODEL_FILE_KEY in config:
        raise ModelCodeRefusedError(
            f"{model}: config.json sets {_MODEL_FILE_KEY} "
            f"({config[_MODEL_FILE_KEY]!r}), a Python file in the model repo that builds the "
            "model. mlx-train-perf does not run that file, so it refuses this model"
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
    `model_file`, or a transformers older than `MIN_TRANSFORMERS`, before anything is
    loaded. Returns mlx-lm's `(model, tokenizer)`."""
    mlx_lm = import_mlx_lm()
    import transformers  # noqa: PLC0415 -- after mlx_lm, which turns off its torch notice

    refuse_old_transformers(getattr(transformers, "__version__", None))
    download = _resolve_model_path(mlx_lm.utils)
    model_path = Path(download(model_id, revision=revision))
    refuse_model_file(mlx_lm.utils.load_config(model_path), model=model_id)
    return cast("tuple[Any, Any]", mlx_lm.load(str(model_path)))
