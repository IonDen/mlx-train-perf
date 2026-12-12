"""Scheduled-job check: the installed transformers is not older than the newest one our
range admits.

A resolver that cannot combine the newest transformers with the other requirements picks an
older one and reports success. The job would then test a release that was already tested.
This check turns that quiet choice into a failure.

The caller downloads PyPI's answer first, so this script reads a file and opens no
connection:

    curl -fsSL https://pypi.org/pypi/transformers/json -o transformers.json
    python scripts/check_newest_release.py transformers.json

A newer installed release passes: for a short time after a release, the index the installer
reads can list it before this answer does.

Exit codes: 0 the newest or a newer one is installed, 1 an older one is, 2 usage error.
"""
import json
import sys
import tomllib
from collections.abc import Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

_PACKAGE = "transformers"
_PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def admitted_range(pyproject: Path) -> str:
    """The transformers range the `mlx-lm` extra declares."""
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    requirements = [Requirement(r) for r in project["optional-dependencies"]["mlx-lm"]]
    (requirement,) = [r for r in requirements if r.name == _PACKAGE]
    return str(requirement.specifier)


def newest_admitted(releases: Mapping[str, Sequence[Mapping[str, Any]]], admitted: str) -> str:
    """The newest stable release in `admitted`, from the `releases` of PyPI's JSON answer.
    A release whose every file is yanked, or that has no files, does not count."""
    specifier = SpecifierSet(admitted)
    found = []
    for name, files in releases.items():
        try:
            release = Version(name)
        except InvalidVersion:
            continue
        installable = any(not f["yanked"] for f in files)
        if installable and not release.is_prerelease and release in specifier:
            found.append(release)
    if not found:
        raise ValueError(f"no stable release of {_PACKAGE} in {admitted!r}")
    return str(max(found))


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: check_newest_release.py <pypi-json-file>", file=sys.stderr)
        return 2
    admitted = admitted_range(_PYPROJECT)
    releases = json.loads(Path(argv[0]).read_text(encoding="utf-8"))["releases"]
    newest = newest_admitted(releases, admitted)
    installed = version(_PACKAGE)
    if Version(installed) < Version(newest):
        print(
            f"{_PACKAGE} {installed} is installed, but {newest} is the newest stable release "
            f"in {admitted}: the resolver could not combine it with the other requirements, "
            "or it came out during this run",
            file=sys.stderr,
        )
        return 1
    if Version(installed) > Version(newest):
        print(
            f"{_PACKAGE} {installed} is installed and {newest} is the newest stable release "
            f"listed in {admitted}: PyPI's answer was behind"
        )
        return 0
    print(f"{_PACKAGE} {installed} is the newest stable release in {admitted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
