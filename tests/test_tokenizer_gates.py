"""What a tokenizer load through mlx-lm may and may not do on the installed transformers.

Two promises that a new transformers release can break without an import error: loading a
tokenizer does not import `kernels`, and a model folder that names its own tokenizer code is
refused before that code runs when nobody can answer transformers' "run this code? [y/N]"
prompt. Each load runs in its own process with stdin closed, so the modules counted are the
load's own and the prompt gets no answer. The tokenizer is a four-word one built here;
nothing is downloaded.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mlx_lm")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

# Loads the folder in argv[1] and writes what happened to the file in argv[2]. A file, not
# stdout, because transformers prints its prompt there.
_LOAD_AND_REPORT = """
import json
import sys
from pathlib import Path

import mlx_lm
from mlx_lm.tokenizer_utils import load

report = {"ids": None, "text": None, "error": None, "message": ""}
try:
    tokenizer = load(Path(sys.argv[1]))
    report["ids"] = list(tokenizer.encode("the quick fox"))
    report["text"] = tokenizer.decode(report["ids"])
except Exception as exc:
    report["error"] = type(exc).__name__
    report["message"] = str(exc)
report["modules"] = sorted({name.split(".")[0] for name in sys.modules})
Path(sys.argv[2]).write_text(json.dumps(report), encoding="utf-8")
"""


def _tokenizer_folder(root: Path, config: dict[str, Any]) -> Path:
    folder = root / "model"
    folder.mkdir()
    words = Tokenizer(WordLevel({"[UNK]": 0, "the": 1, "quick": 2, "fox": 3}, unk_token="[UNK]"))
    words.pre_tokenizer = Whitespace()
    words.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"unk_token": "[UNK]", "eos_token": "[UNK]", **config}), encoding="utf-8"
    )
    return folder


def _load_in_a_new_process(folder: Path, root: Path) -> dict[str, Any]:
    report = root / "report.json"
    done = subprocess.run(
        [sys.executable, "-c", _LOAD_AND_REPORT, str(folder), str(report)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_MODULES_CACHE": str(root / "modules")},
    )
    assert done.returncode == 0, done.stderr
    loaded: dict[str, Any] = json.loads(report.read_text(encoding="utf-8"))
    return loaded


def _assert_loaded(report: dict[str, Any]) -> None:
    assert report["error"] is None, report["message"]
    assert report["ids"] == [1, 2, 3]
    assert report["text"] == "the quick fox"


def test_a_tokenizer_load_does_not_import_kernels(tmp_path: Path) -> None:
    """Goes red if `import mlx_lm` or a tokenizer load starts to import `kernels`, the
    package that downloads and runs compute kernels from the Hub. Newer transformers
    releases install it; without it installed, an import that tolerates its absence goes
    unseen. It has no skip, so it also runs where torch is installed."""
    folder = _tokenizer_folder(tmp_path, {"tokenizer_class": "PreTrainedTokenizerFast"})
    report = _load_in_a_new_process(folder, tmp_path)
    _assert_loaded(report)
    assert "transformers" in report["modules"]
    assert "kernels" not in report["modules"]


@pytest.mark.parametrize("names_custom_code", [False, True], ids=["plain", "auto-map"])
def test_a_folder_that_names_its_own_tokenizer_code_is_refused(
    tmp_path: Path, names_custom_code: bool
) -> None:
    """Goes red if a load through mlx-lm starts to run a model folder's Python without
    being asked to. The two folders differ only in `auto_map`, and the plain one loads, so
    the refusal is about the custom code and not about a broken folder."""
    marker = tmp_path / "ran"
    config: dict[str, Any] = {"tokenizer_class": "FolderTokenizer"}
    if names_custom_code:
        config["auto_map"] = {"AutoTokenizer": [None, "folder_code.FolderTokenizer"]}
    folder = _tokenizer_folder(tmp_path, config)
    (folder / "folder_code.py").write_text(
        f"open({str(marker)!r}, 'w').close()\n"
        "from transformers import PreTrainedTokenizerFast\n"
        "class FolderTokenizer(PreTrainedTokenizerFast):\n"
        "    pass\n",
        encoding="utf-8",
    )
    report = _load_in_a_new_process(folder, tmp_path)
    assert not marker.exists()
    if not names_custom_code:
        _assert_loaded(report)
        return
    assert report["ids"] is None
    assert report["error"] == "ValueError"
    # The refusal names the opt-in it did not get.
    assert "trust_remote_code=True" in report["message"]
