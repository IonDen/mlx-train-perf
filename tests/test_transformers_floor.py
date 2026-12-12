"""The loader refuses a transformers older than the `mlx-lm` extra admits.

The extra's range holds only while pip resolves it: a later install can put an older
transformers back. `load_mlx_lm_model` therefore checks the imported version before it
resolves or loads a model. The installed version is faked; nothing is downloaded and no
model is loaded.
"""
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from packaging.requirements import Requirement

pytest.importorskip("mlx_lm")

import mlx_lm
import mlx_lm.utils
import transformers

from mlx_train_perf.adapters import model_files
from mlx_train_perf.adapters.model_files import load_mlx_lm_model
from mlx_train_perf.errors import AdapterError

_UPGRADE = 'pip install --upgrade "transformers>=5.17.0"'


@pytest.fixture
def reached(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records the path resolution and the load, in the order they are reached."""
    calls: list[str] = []

    def _download(path: str, **_kw: object) -> Path:
        calls.append("resolve")
        return Path(path)

    def _load(_path: str) -> tuple[str, str]:
        calls.append("load")
        return "the model", "the tokenizer"

    monkeypatch.setattr(mlx_lm.utils, "_download", _download)
    monkeypatch.setattr(mlx_lm, "load", _load)
    return calls


@pytest.fixture
def model(tmp_path: Path) -> str:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    return str(tmp_path)


@pytest.mark.parametrize(
    "installed",
    [
        "5.16.1",
        # Sorts after "5.17.0" as a string.
        "5.9.0",
        # Built before 5.17.0 was released, so it may not hold what the release holds.
        "5.17.0.dev0",
        "5.17.0rc1",
    ],
)
def test_a_transformers_below_the_floor_is_refused_before_any_load(
    installed: str, model: str, reached: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: the check missing, placed after the load, comparing strings, or cutting the
    # version down to its release numbers, which lets a pre-release of the floor through.
    monkeypatch.setattr(transformers, "__version__", installed)
    with pytest.raises(AdapterError) as info:
        load_mlx_lm_model(model)
    message = str(info.value)
    assert f"transformers {installed} is installed" in message
    assert "5.17.0 or newer" in message
    assert _UPGRADE in message
    assert reached == []


@pytest.mark.parametrize("installed", ["5.17.0", "5.17.1", "5.18.0.dev0", "5.27.1"])
def test_a_transformers_at_or_above_the_floor_loads(
    installed: str, model: str, reached: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: `>` in place of `>=`, or every pre-release refused, so that a development
    # build of a release after the floor cannot load a model.
    monkeypatch.setattr(transformers, "__version__", installed)
    assert load_mlx_lm_model(model) == ("the model", "the tokenizer")
    assert reached == ["resolve", "load"]


@pytest.mark.parametrize("installed", ["unknown", "", None])
def test_an_unreadable_transformers_version_is_refused(
    installed: str | None, model: str, reached: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a version that cannot be compared passing the check, or escaping as
    # packaging's InvalidVersion or a TypeError, which the package's error exit misses.
    monkeypatch.setattr(transformers, "__version__", installed)
    with pytest.raises(AdapterError) as info:
        load_mlx_lm_model(model)
    message = str(info.value)
    assert f"{installed!r}" in message
    assert "5.17.0 or newer" in message
    assert _UPGRADE in message
    assert reached == []


def test_a_transformers_without_a_version_is_refused(
    model: str, reached: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a missing `__version__` escaping as a bare AttributeError. An empty module
    # stands in, because the real one gives its version back after a `delattr`.
    monkeypatch.setitem(sys.modules, "transformers", ModuleType("transformers"))
    with pytest.raises(AdapterError, match=r"5\.17\.0 or newer"):
        load_mlx_lm_model(model)
    assert reached == []


def test_the_refusal_names_the_advisory_behind_the_floor(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches: a refusal that does not say which advisory the floor is for, so the reader
    # cannot look it up.
    monkeypatch.setattr(transformers, "__version__", "5.16.1")
    with pytest.raises(AdapterError, match="GHSA-x9r9-c232-4q39"):
        load_mlx_lm_model(model)


def test_the_loader_and_the_extra_have_the_same_floor() -> None:
    # Catches: the floor moved in pyproject.toml or in the loader but not in both.
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    extra = [Requirement(r) for r in project["optional-dependencies"]["mlx-lm"]]
    (spec,) = [r.specifier for r in extra if r.name == "transformers"]
    assert [s.version for s in spec if s.operator == ">="] == [model_files.MIN_TRANSFORMERS]


_IMPORT_WITHOUT_THE_EXTRA = """
import sys
class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("mlx_lm", "transformers", "packaging"):
            raise ImportError(f"blocked for this test: {name}")
        return None
sys.meta_path.insert(0, _Block())
import mlx_train_perf
mlx_train_perf.linear_cross_entropy
import mlx_train_perf.adapters.model_files
print("ok")
"""


def test_the_package_and_the_loader_module_import_without_the_extra() -> None:
    # Catches: `packaging`, transformers or mlx-lm imported at module top, which breaks
    # `import` on an install without the `mlx-lm` extra.
    done = subprocess.run([sys.executable, "-c", _IMPORT_WITHOUT_THE_EXTRA],
                          capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


# An old transformers can also break `import mlx_lm` itself. These cases run the real import
# in a new process against two small stand-in packages that come first on the path.
_TRANSFORMERS_WITHOUT_HTTPX = "import no_such_module_httpx"
_MLX_LM_FAILS = {
    # What mlx-lm 0.31.3 does on transformers 5.13.0.
    "AttributeError": "import transformers\nraise AttributeError('no attribute __module__')",
    # What transformers 5.10.1 to 5.16.1 do beside huggingface-hub 2.x, which does not bring
    # httpx: the import of transformers fails too.
    "ModuleNotFoundError": "import transformers",
    "mlx-lm missing": "raise ModuleNotFoundError(\"No module named 'mlx_lm'\", name='mlx_lm')",
}

_CALL_AND_REPORT = """
import importlib.metadata
import json
import sys
from pathlib import Path

entry, has_transformers, out = sys.argv[1:]
if has_transformers == "no":
    def _missing(name):
        raise importlib.metadata.PackageNotFoundError(name)
    importlib.metadata.version = _missing

from mlx_train_perf.adapters.model_files import load_mlx_lm_model
from mlx_train_perf.bench import worker

try:
    load_mlx_lm_model("unused") if entry == "loader" else worker._require_mlx_lm()
    report = {"error": None}
except Exception as exc:
    cause = exc.__cause__
    report = {"error": type(exc).__name__, "message": str(exc),
              "cause": None if cause is None else type(cause).__name__}
Path(out).write_text(json.dumps(report), encoding="utf-8")
"""


def _call_when_mlx_lm_fails(
    root: Path, *, entry: str, failure: str, installed: str | None
) -> dict[str, Any]:
    stubs = root / "stubs"
    for name in ("mlx_lm", "transformers"):
        (stubs / name).mkdir(parents=True)
    (stubs / "mlx_lm" / "__init__.py").write_text(_MLX_LM_FAILS[failure], encoding="utf-8")
    (stubs / "transformers" / "__init__.py").write_text(
        _TRANSFORMERS_WITHOUT_HTTPX if failure == "ModuleNotFoundError"
        else f"__version__ = {installed!r}", encoding="utf-8")
    if installed is not None:
        info = stubs / f"transformers-{installed}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: transformers\nVersion: {installed}\n",
            encoding="utf-8")
    out = root / "report.json"
    path = os.pathsep.join(filter(None, [str(stubs), os.environ.get("PYTHONPATH")]))
    done = subprocess.run(
        [sys.executable, "-c", _CALL_AND_REPORT, entry, "no" if installed is None else "yes",
         str(out)],
        capture_output=True, text=True, timeout=120, check=False,
        env={**os.environ, "PYTHONPATH": path})
    assert done.returncode == 0, done.stderr
    report: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return report


@pytest.mark.parametrize("failure", ["AttributeError", "ModuleNotFoundError"])
@pytest.mark.parametrize("entry", ["loader", "worker"])
def test_an_old_transformers_that_breaks_the_mlx_lm_import_is_refused(
    tmp_path: Path, entry: str, failure: str
) -> None:
    # Catches: the raw import error reaching the user, the worker calling it a missing
    # mlx-lm, the version read by importing a transformers that cannot be imported, or the
    # original error dropped from the chain.
    report = _call_when_mlx_lm_fails(tmp_path, entry=entry, failure=failure, installed="5.13.0")
    assert report["error"] == "AdapterError", report
    assert _UPGRADE in report["message"]
    assert report["cause"] == failure


@pytest.mark.parametrize(
    ("entry", "failure", "installed", "error", "cause"),
    [
        ("loader", "AttributeError", "5.17.0", "AttributeError", None),
        ("loader", "ModuleNotFoundError", "5.17.0", "ModuleNotFoundError", None),
        ("loader", "mlx-lm missing", "5.17.0", "ModuleNotFoundError", None),
        ("loader", "mlx-lm missing", None, "ModuleNotFoundError", None),
        ("worker", "AttributeError", "5.17.0", "AttributeError", None),
        ("worker", "mlx-lm missing", "5.17.0", "MissingDependencyError", "ModuleNotFoundError"),
        ("worker", "mlx-lm missing", None, "MissingDependencyError", "ModuleNotFoundError"),
    ],
)
def test_a_failed_mlx_lm_import_that_is_not_about_an_old_transformers_is_unchanged(
    tmp_path: Path, entry: str, failure: str, installed: str | None, error: str,
    cause: str | None,
) -> None:
    # Catches: every failed import blamed on transformers, or a missing transformers
    # reported in place of the error that stopped the import.
    report = _call_when_mlx_lm_fails(tmp_path, entry=entry, failure=failure, installed=installed)
    assert (report["error"], report["cause"]) == (error, cause), report
