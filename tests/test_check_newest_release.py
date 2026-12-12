"""Tests for `scripts/check_newest_release.py`: the scheduled job's check that the resolver
installed the newest transformers our range admits, and did not quietly settle on an older
one. The PyPI answer is a small hand-written one in PyPI's shape; nothing is downloaded.
The installed version is replaced too, so no result depends on what the venv holds.
"""
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS_DIR))

import check_newest_release  # noqa: E402 -- import must follow the sys.path insert
from check_newest_release import (  # noqa: E402
    admitted_range,
    main,
    newest_admitted,
)

_FILE = {"yanked": False}
_YANKED = {"yanked": True}


def _releases(*versions: str) -> dict[str, list[dict[str, Any]]]:
    return {v: [_FILE] for v in versions}


def test_the_newest_release_is_picked_by_version_order() -> None:
    # Catches: releases compared as strings, where "5.9.0" sorts after "5.27.1", or the
    # last key of the answer taken as the newest.
    assert newest_admitted(_releases("5.27.1", "5.9.0", "5.20.2"), ">=5.0") == "5.27.1"


@pytest.mark.parametrize(
    ("name", "files"),
    [
        pytest.param("5.28.0rc1", [_FILE], id="pre-release"),
        pytest.param("5.28.0.dev0", [_FILE], id="development-release"),
        pytest.param("5.28.0", [_YANKED, _YANKED], id="yanked"),
        pytest.param("5.28.0", [], id="no-files"),
        pytest.param("6.0.0", [_FILE], id="above-the-range"),
        pytest.param("5.30.0", [_FILE], id="excluded-by-the-range"),
        pytest.param("not-a-version", [_FILE], id="not-a-version"),
    ],
)
def test_a_release_no_installer_should_pick_is_passed_over(
    name: str, files: list[dict[str, Any]]
) -> None:
    # Catches: one of these counted as the newest, so the job is red every day although
    # the environment is as new as it can be.
    releases = {**_releases("5.27.1"), name: files}
    assert newest_admitted(releases, ">=5.0,!=5.30.0,<6") == "5.27.1"


def test_a_release_with_one_file_left_is_still_a_release() -> None:
    # Catches: a release passed over because one of its files is yanked.
    releases = {**_releases("5.27.1"), "5.28.0": [_YANKED, _FILE]}
    assert newest_admitted(releases, ">=5.0") == "5.28.0"


def test_no_admitted_release_is_an_error() -> None:
    # Catches: an empty or unexpected answer passing the check.
    with pytest.raises(ValueError, match="no stable release"):
        newest_admitted(_releases("4.57.0"), ">=5.0")


def test_the_range_is_read_from_the_mlx_lm_extra(tmp_path: Path) -> None:
    # Catches: the range written into the script, which then drifts from pyproject.toml.
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "x"\n[project.optional-dependencies]\n'
        'mlx-lm = ["mlx-lm>=1", "transformers>=7.0,!=7.1"]\n',
        encoding="utf-8",
    )
    releases = _releases("6.9", "7.0", "7.1")
    assert newest_admitted(releases, admitted_range(pyproject)) == "7.0"


def _answer(tmp_path: Path, *versions: str) -> str:
    path = tmp_path / "pypi.json"
    path.write_text(json.dumps({"releases": _releases(*versions)}), encoding="utf-8")
    return str(path)


def _installed(monkeypatch: pytest.MonkeyPatch, release: str) -> None:
    monkeypatch.setattr(check_newest_release, "version", {"transformers": release}.__getitem__)


def test_main_passes_when_the_installed_release_is_the_newest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Catches: a check that fails on a correct environment, or one that says PyPI's answer
    # was behind when it was not.
    _installed(monkeypatch, "5.27.1")
    assert main([_answer(tmp_path, "5.20.2", "5.27.1")]) == 0
    out = capsys.readouterr().out
    assert "transformers 5.27.1 is the newest stable release" in out
    assert "behind" not in out


def test_main_fails_and_names_both_versions_when_a_newer_one_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Catches: the resolver's older choice accepted, which leaves the rest of the job
    # green on a transformers release that is not the new one.
    _installed(monkeypatch, "5.20.2")
    assert main([_answer(tmp_path, "5.20.2", "5.27.1")]) == 1
    err = capsys.readouterr().err
    assert "5.20.2 is installed" in err
    assert "5.27.1 is the newest" in err


def test_main_compares_the_two_versions_by_version_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Catches: the two versions compared as strings, where "5.9.0" sorts after "5.27.1", so
    # an older install passes as newer than PyPI's answer.
    _installed(monkeypatch, "5.9.0")
    assert main([_answer(tmp_path, "5.9.0", "5.27.1")]) == 1
    assert "5.27.1 is the newest" in capsys.readouterr().err


def test_main_passes_and_says_so_when_pypis_answer_is_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Catches: a red run, blaming the resolver, when the installer's index already had a
    # release that PyPI's JSON answer did not list yet; or a pass that hides it.
    _installed(monkeypatch, "5.27.1")
    assert main([_answer(tmp_path, "5.20.2")]) == 0
    captured = capsys.readouterr()
    assert "PyPI's answer was behind" in captured.out
    assert "5.27.1" in captured.out
    assert "5.20.2" in captured.out
    assert captured.err == ""


def test_main_uses_the_range_in_pyproject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Catches: a range written into `main`, so a release that pyproject.toml excludes is
    # still expected and the job is red every day.
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "x"\n[project.optional-dependencies]\n'
        'mlx-lm = ["transformers>=5.0,!=5.27.1"]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(check_newest_release, "_PYPROJECT", pyproject)
    _installed(monkeypatch, "5.20.2")
    assert main([_answer(tmp_path, "5.20.2", "5.27.1")]) == 0
    assert "5.20.2 is the newest stable release" in capsys.readouterr().out


def test_main_rejects_a_wrong_call(capsys: pytest.CaptureFixture[str]) -> None:
    # Catches: a step that forgot its argument passing as if it had checked something.
    assert main([]) == 2
    assert "usage" in capsys.readouterr().err
