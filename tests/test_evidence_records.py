"""The July 2026 run records under `evidence/2026-07-run-records/`, and the run records
already tracked under `_artifacts/` that the project README and the papers cite, bound to
their script and library revisions.

`MANIFEST.json` holds two lists: `records`, the files in the evidence folder, and
`tracked_elsewhere`, the cited run records tracked under `_artifacts/`. Each row gives a
record's sha256 and, for each of the record's own fingerprints (`identity.script_sha` over
the producing script, `identity.code_sha` over the library files), a commit on main that
reproduces the fingerprint; the manifest generator chose the earliest. These tests read
the records and the git history only: no mlx import, no Metal.

They need a full git checkout. A missing evidence folder, a missing `git`, a shallow
clone or an absent commit FAILS here, it never skips; that is why the sdist leaves this
file out. A missing folder fails this file only: collection of the rest of the suite
goes on.
"""

import ast
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_PREFIX = "evidence/2026-07-run-records/"
# Every record is read through this folder (rebinding it points the tests elsewhere);
# git always runs against REPO_ROOT.
EVIDENCE_DIR = REPO_ROOT / EVIDENCE_PREFIX
# The only files in the folder that are not records.
NOT_RECORDS = frozenset({"MANIFEST.json", "README.md"})
# The manifest's two lists: the records in the evidence folder, and the cited run records
# tracked elsewhere in the repository (read from REPO_ROOT, whatever EVIDENCE_DIR is).
RECORDS_KEY = "records"
TRACKED_KEY = "tracked_elsewhere"
TRACKED_PREFIX = "_artifacts/"

ROW_FIELDS = (
    "path",
    "sha256",
    "session_id",
    "mlx_version",
    "script",
    "script_sha",
    "commit",
    "fingerprint",
    "code_sha",
    "code_commit",
    "code_deps",
)
COMMIT_RE = r"[0-9a-f]{40}"
SCRIPT_RE = r"scripts/[A-Za-z0-9_]+\.py"
CODE_DEP_RE = r"src/mlx_train_perf/[A-Za-z0-9_/]+\.py"

NOT_CHECKABLE = "not checkable: the record carries no script fingerprint"
PROBE_PATH = EVIDENCE_PREFIX + "launch_budget_evidence/probe_results.json"
SWEEP_23040_PATH = (
    EVIDENCE_PREFIX
    + "northstar_context_sweep/northstar_mlx-community__Qwen3-8B-4bit_seq23040_ours.json"
)
UNREADABLE_ID = "manifest-unreadable"

# The sets chosen for publication: directory under the evidence folder -> file count.
PUBLISHED_SET_SIZES = {
    "northstar_context_sweep": 20,
    "bench_train_step_stockattn": 4,
    "bench_train_step": 4,
    "bench_train_step_gradckpt": 4,
    "pre-rc-refresh-backup-2026-07-12/northstar_context_sweep": 24,
    "launch_budget_evidence": 1,
}


class RunSet(NamedTuple):
    sessions: dict[str, int]  # session_id prefix (8 hex) -> number of records
    mlx_version: str
    script_sha: str


# What each set's records carry in their own `identity` (the probe set has none). A set
# may hold several runs, each with its own mlx version and script revision.
RUN_SETS: dict[str, tuple[RunSet, ...]] = {
    "northstar_context_sweep": (RunSet({"6cdf97ec": 20}, "0.32.0", "304787652e37ab2e"),),
    "bench_train_step_stockattn": (
        RunSet({"97d6b7fb": 3, "2f9f3185": 1}, "0.32.0", "191fc55b97263907"),
    ),
    "bench_train_step": (RunSet({"77982f98": 4}, "0.32.0", "191fc55b97263907"),),
    "bench_train_step_gradckpt": (RunSet({"00b615e3": 4}, "0.31.2", "afb0ac0e9a72c80e"),),
    "pre-rc-refresh-backup-2026-07-12/northstar_context_sweep": (
        RunSet({"435c2eff": 4}, "0.31.2", "2521d5810a1ceb7b"),
        # Read from the 20 records (frozen set); git 01b2f7b reproduces the script_sha.
        RunSet({"68b48e5f": 20}, "0.32.0", "cdb2a14be0c07fca"),
    ),
}

# The folder above holds two sessions; the files of each, by name.
PRE_RC_SWEEP_DIR = "pre-rc-refresh-backup-2026-07-12/northstar_context_sweep"


def _sweep_file(seq_len: int, arm: str) -> str:
    return f"northstar_mlx-community__Qwen3-8B-4bit_seq{seq_len}_{arm}.json"


PRE_RC_SESSION_FILES = {
    # The four rows the fc45488 MANIFEST held for this folder.
    "435c2eff": frozenset(
        {
            _sweep_file(8448, "ours"),
            _sweep_file(8704, "ours"),
            _sweep_file(8704, "stock"),
            _sweep_file(8960, "stock"),
        }
    ),
    # The 2026-07-11 sweep's source folder listing: ten lengths, both arms.
    "68b48e5f": frozenset(
        _sweep_file(n, arm)
        for n in (1024, 2048, 4096, 8192, 9216, 9728, 9984, 10240, 12288, 16384)
        for arm in ("ours", "stock")
    ),
}

# The 2026-07-11 sweep's outcome per (length, arm), as the evidence README's 2026-07-11
# section states it: flash (ours) completed up to 9,984 and was refused by the launch
# budget above; stock completed up to 9,728 and hit the 28.0 GiB ceiling from 9,984.
SWEEP_0711_OUTCOMES = {
    **{(n, "ours"): "ok" for n in (1024, 2048, 4096, 8192, 9216, 9728, 9984)},
    **{(n, "ours"): "refused" for n in (10240, 12288, 16384)},
    **{(n, "stock"): "ok" for n in (1024, 2048, 4096, 8192, 9216, 9728)},
    **{(n, "stock"): "aborted_memory_ceiling" for n in (9984, 10240, 12288, 16384)},
}
SWEEP_0711_CEILING_GB = 28.0  # the fixed ceiling the same README section names

# The cited sets already tracked under `_artifacts/`: directory -> run-record count.
TRACKED_SET_SIZES = {
    "_artifacts/bench_train_step_flash": 4,
    "_artifacts/bench_train_step_flash_llama3b": 4,
    "_artifacts/calib_050/flash_n10240": 2,
    "_artifacts/calib_050/flash_n12288": 2,
    "_artifacts/calib_050/flash_n16384": 2,
}
# What each tracked set's run records carry in their own `identity`.
TRACKED_RUN_SETS = {
    "_artifacts/bench_train_step_flash": RunSet({"51580640": 4}, "0.32.0", "191fc55b97263907"),
    "_artifacts/bench_train_step_flash_llama3b": RunSet(
        {"b76a41d9": 4}, "0.32.0", "191fc55b97263907"
    ),
    "_artifacts/calib_050": RunSet(
        {"a293d664": 2, "142d93a9": 2, "9f3357a9": 2}, "0.32.0", "89ee79937c01655a"
    ),
}
# Tracked files in those sets that are not run records (a model config and the refit's
# own manifest): no identity, no fingerprints, so no manifest row.
TRACKED_NOT_RECORDS = frozenset(
    {"_artifacts/calib_050/qwen3-8b-4bit.config.json", "_artifacts/calib_050/refit_manifest.json"}
)


def _read_json(path: Path) -> tuple[Any, list[str]]:
    """Parse a JSON file. Also return every non-finite constant the parser met
    (`Infinity`, `-Infinity`, `NaN`: Python's json writer emits these bare words)."""
    seen: list[str] = []

    def keep(name: str) -> float:
        seen.append(name)
        return float(name)

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=keep), seen


def _load_json(path: Path) -> Any:
    return _read_json(path)[0]


class _ManifestError(Exception):
    pass


def _evidence_dir() -> Path:
    if not EVIDENCE_DIR.is_dir():
        pytest.fail(_missing_folder_message(EVIDENCE_DIR))
    return EVIDENCE_DIR


def _missing_folder_message(folder: Path) -> str:
    return (
        f"the evidence folder {folder} is missing: these checks need a full git "
        "checkout of the repository (an sdist does not carry the records or the history)"
    )


@cache
def _read_manifest(folder: Path) -> dict[str, list[dict[str, Any]]]:
    if not folder.is_dir():
        raise _ManifestError(_missing_folder_message(folder))
    path = folder / "MANIFEST.json"
    try:
        manifest = _load_json(path)
    except (OSError, ValueError) as exc:
        raise _ManifestError(f"cannot read {path}: {exc}") from exc
    if not isinstance(manifest, dict) or set(manifest) != {RECORDS_KEY, TRACKED_KEY}:
        raise _ManifestError(
            f"{path} must be a JSON object holding exactly the lists "
            f"{RECORDS_KEY!r} and {TRACKED_KEY!r}"
        )
    for key, rows in manifest.items():
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise _ManifestError(f"{path}: {key!r} must be a JSON array of objects")
    return manifest


def _section(key: str) -> list[dict[str, Any]]:
    """One manifest list; fails the calling test with a clear message when the folder
    or MANIFEST.json is missing or unreadable."""
    try:
        return _read_manifest(EVIDENCE_DIR)[key]
    except _ManifestError as exc:
        pytest.fail(str(exc))


def _manifest_rows() -> list[dict[str, Any]]:
    """The rows for the files in the evidence folder."""
    return _section(RECORDS_KEY)


def _tracked_rows() -> list[dict[str, Any]]:
    """The rows for the cited run records tracked under `_artifacts/`."""
    return _section(TRACKED_KEY)


def _all_rows() -> list[dict[str, Any]]:
    return _manifest_rows() + _tracked_rows()


def _row_id(path: str) -> str:
    return path.removeprefix(EVIDENCE_PREFIX)


def _params(keep: Callable[[dict[str, Any]], bool] = lambda _row: True) -> list[Any]:
    """Collection-time parameters, one per manifest row of either list. When the
    manifest cannot be read, a single placeholder whose test then fails, so collection
    never stops."""
    try:
        manifest = _read_manifest(EVIDENCE_DIR)
    except _ManifestError:
        return [pytest.param(None, id=UNREADABLE_ID)]
    rows = manifest[RECORDS_KEY] + manifest[TRACKED_KEY]
    paths = [str(r.get("path")) for r in rows if keep(r)]
    return [pytest.param(p, id=_row_id(p)) for p in paths]


def _row(path: str | None) -> dict[str, Any]:
    rows = _all_rows()
    matching = [r for r in rows if r.get("path") == path]
    if len(matching) != 1:
        pytest.fail(f"MANIFEST.json has {len(matching)} rows for {path!r}")
    return matching[0]


def _record_path(path: str) -> Path:
    if path.startswith(EVIDENCE_PREFIX):
        return _evidence_dir() / path.removeprefix(EVIDENCE_PREFIX)
    if path.startswith(TRACKED_PREFIX):
        return REPO_ROOT / path
    pytest.fail(f"{path!r} is neither in {EVIDENCE_PREFIX} nor in {TRACKED_PREFIX}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(*args: str) -> bytes:
    """Run read-only git against this repo; any failure fails the test with git's message."""
    git = shutil.which("git")
    if git is None:
        pytest.fail("git is not installed: the record fingerprints cannot be checked")
    try:
        result = subprocess.run([git, "-C", str(REPO_ROOT), *args], check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        pytest.fail(
            f"`git {' '.join(args)}` failed ({exc.returncode}): "
            f"{exc.stderr.decode(errors='replace').strip()}"
        )
    return result.stdout


def _require_full_history() -> None:
    """A shallow clone lacks the July revisions; say so instead of skipping."""
    shallow = _git("rev-parse", "--is-shallow-repository").decode().strip()
    if shallow != "false":
        pytest.fail(
            "this checkout is a shallow clone (git rev-parse --is-shallow-repository "
            f"printed {shallow!r}); fetch the full history (fetch-depth: 0) to check "
            "the record fingerprints"
        )


@cache
def _require_commit_in_history(commit: str) -> None:
    _require_full_history()
    if _git("cat-file", "-t", commit).decode().strip() != "commit":
        pytest.fail(f"{commit} is not a commit in this repository")
    # The commit must be in this branch's history, which contains main.
    _git("merge-base", "--is-ancestor", commit, "HEAD")


@cache
def _blob_at(commit: str, path: str) -> bytes:
    _require_commit_in_history(commit)
    return _git("show", f"{commit}:{path}")


def test_collection_survives_a_missing_evidence_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug caught: the manifest read at collection raising when the folder is missing
    (an sdist), which stops collection of every test file, not just this one."""
    monkeypatch.setattr(sys.modules[__name__], "EVIDENCE_DIR", tmp_path / "absent")
    assert [p.id for p in _params()] == [UNREADABLE_ID]
    assert [p.values for p in _params()] == [(None,)]


def test_a_missing_evidence_folder_fails_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug caught: a missing evidence folder turned into a skip or an empty pass instead
    of a failure that says what is missing."""
    monkeypatch.setattr(sys.modules[__name__], "EVIDENCE_DIR", tmp_path / "absent")
    # BaseException: a pytest.skip() raised here must turn this test red, not skip it.
    with pytest.raises(BaseException, match=r"evidence folder .*absent is missing") as outcome:
        _manifest_rows()
    assert outcome.type is pytest.fail.Exception


def test_folder_files_equal_manifest_paths() -> None:
    """Bug caught: a file in the evidence folder with no manifest row (whatever its name
    or extension), or a row whose file was never copied."""
    rows = _manifest_rows()
    folder = _evidence_dir()
    on_disk = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        # Finder writes .DS_Store, .gitignore excludes it, and no record can have that name.
        if p.is_file() and p.name != ".DS_Store"
    } - NOT_RECORDS
    listed = [str(r["path"]) for r in rows]
    assert [p for p in listed if not p.startswith(EVIDENCE_PREFIX)] == []
    ids = [_row_id(p) for p in listed]
    assert len(ids) == len(set(ids)), "MANIFEST.json lists a path twice"
    assert on_disk == set(ids), (
        f"not in manifest: {sorted(on_disk - set(ids))}; "
        f"missing on disk: {sorted(set(ids) - on_disk)}"
    )


def test_manifest_rows_carry_exactly_the_published_fields() -> None:
    """Bug caught: a row carrying a path into the maintainer's local `_artifacts/` folder
    (the dropped `source` field), or a row of either list missing a field the checks
    below read."""
    assert {tuple(r) for r in _all_rows()} == {ROW_FIELDS}


def _git_files(*pathspecs: str) -> set[str]:
    return {p for p in _git("ls-files", "-z", "--", *pathspecs).decode().split("\0") if p}


def test_tracked_rows_are_exactly_the_tracked_run_records_of_their_sets() -> None:
    """Bug caught: a `tracked_elsewhere` row naming a file git does not track (a local-only
    record under the ignored `_artifacts/`), a run record of a cited set left without a
    row, or a non-record file (the model config, the refit manifest) given one."""
    listed = [str(r["path"]) for r in _tracked_rows()]
    assert len(listed) == len(set(listed)), "MANIFEST.json lists a tracked path twice"
    set_dirs = sorted({f"{d}/" for d in TRACKED_RUN_SETS})
    in_git = _git_files(*set_dirs)
    assert set(listed) <= in_git, f"not in git ls-files: {sorted(set(listed) - in_git)}"
    assert set(listed) == in_git - TRACKED_NOT_RECORDS


def test_each_tracked_set_has_its_size() -> None:
    """Bug caught: a run record removed from git together with its `tracked_elsewhere`
    row (the git-ls-files check cannot see that), or the whole list dropped."""
    counts: dict[str, int] = {}
    for row in _tracked_rows():
        parent = PurePosixPath(str(row["path"])).parent.as_posix()
        counts[parent] = counts.get(parent, 0) + 1
    assert counts == TRACKED_SET_SIZES


def test_each_published_set_has_its_size() -> None:
    """Bug caught: a record dropped from a published set together with its manifest row
    (the folder-vs-manifest check cannot see that). These are the sizes of the sets
    chosen for publication, not a claim that every run of July 2026 is here."""
    counts: dict[str, int] = {}
    for row in _manifest_rows():
        parent = PurePosixPath(_row_id(str(row["path"]))).parent.as_posix()
        counts[parent] = counts.get(parent, 0) + 1
    assert counts == PUBLISHED_SET_SIZES


def _expected_runs(runs: tuple[RunSet, ...]) -> Counter[tuple[str, str, str]]:
    """(session prefix, mlx version, script fingerprint) -> number of records."""
    counts: Counter[tuple[str, str, str]] = Counter()
    for run in runs:
        for session, n in run.sessions.items():
            counts[(session, run.mlx_version, run.script_sha)] += n
    return counts


def _runs_in(identities: list[dict[str, Any]]) -> Counter[tuple[str, str, str]]:
    return Counter(
        (str(i.get("session_id"))[:8], str(i.get("mlx_version")), str(i.get("script_sha")))
        for i in identities
    )


@pytest.mark.parametrize("set_dir", sorted(RUN_SETS))
def test_each_run_set_holds_only_records_of_its_own_run(set_dir: str) -> None:
    """Bug caught: a record from another run moved into a set (another session, mlx
    version or script revision), even with its manifest row rebuilt to match, or a record
    of one run carrying another run's mlx version or script revision. Checked against each
    record's own `identity`, not the manifest."""
    files = sorted((_evidence_dir() / set_dir).glob("*.json"))
    identities = [_load_json(p).get("identity", {}) for p in files]
    assert _runs_in(identities) == _expected_runs(RUN_SETS[set_dir])


def test_each_session_in_the_two_session_folder_holds_its_own_files() -> None:
    """Bug caught: two records of the two sessions in the pre-rc folder trading their
    identities (session, mlx version, script revision) with both manifest rows rebuilt;
    the per-run counts stay balanced, so only the file names tell the swap."""
    by_session: dict[str, set[str]] = {}
    for path in sorted((_evidence_dir() / PRE_RC_SWEEP_DIR).glob("*.json")):
        session = str(_load_json(path).get("identity", {}).get("session_id"))[:8]
        by_session.setdefault(session, set()).add(path.name)
    assert by_session == PRE_RC_SESSION_FILES


def test_the_0711_sweep_keeps_its_outcomes() -> None:
    """Bug caught: a point of the 2026-07-11 sweep whose status changed after copying (a
    refused flash point at 10,240 reading `ok`, a stock abort turned into a completion),
    an abort whose ceiling is not 28.0 GiB, or two files that traded their bytes (the
    9,984 and 10,240 flash records, say), each even with its manifest hash rebuilt. Each
    file is read by its name, `seq{n}_{arm}`, and must hold that length and arm."""
    assert {_sweep_file(n, arm) for n, arm in SWEEP_0711_OUTCOMES} == PRE_RC_SESSION_FILES[
        "68b48e5f"
    ]
    named: dict[tuple[int, str], tuple[Any, Any]] = {}
    outcomes: dict[tuple[int, str], str] = {}
    ceilings: set[Any] = set()
    for n, arm in SWEEP_0711_OUTCOMES:
        record = _load_json(_evidence_dir() / PRE_RC_SWEEP_DIR / _sweep_file(n, arm))
        identity = record["identity"]
        named[(n, arm)] = (identity["seq_len"], identity["stock"])
        outcomes[(n, arm)] = record["status"]
        if record["status"] == "aborted_memory_ceiling":
            ceilings.add(record["ceiling_gb"])
    assert named == {(n, arm): (n, arm == "stock") for n, arm in SWEEP_0711_OUTCOMES}
    assert outcomes == SWEEP_0711_OUTCOMES
    assert ceilings == {SWEEP_0711_CEILING_GB}


@pytest.mark.parametrize("set_dir", sorted(TRACKED_RUN_SETS))
def test_each_tracked_set_holds_only_records_of_its_own_run(set_dir: str) -> None:
    """Bug caught: a run record from another run (another session, mlx version or script
    revision) committed into a cited set, even with its manifest row rebuilt to match.
    Read from what git tracks in the set, checked against each record's own `identity`."""
    expected = TRACKED_RUN_SETS[set_dir]
    files = sorted(_git_files(f"{set_dir}/") - TRACKED_NOT_RECORDS)
    identities = [_load_json(REPO_ROOT / p).get("identity", {}) for p in files]
    assert dict(Counter(str(i.get("session_id"))[:8] for i in identities)) == expected.sessions
    assert {i.get("mlx_version") for i in identities} == {expected.mlx_version}
    assert {i.get("script_sha") for i in identities} == {expected.script_sha}


@pytest.mark.parametrize("path", _params())
def test_record_bytes_match_manifest_hash(path: str | None) -> None:
    """Bug caught: a record of either list changed after it was committed (re-saved,
    reformatted or edited) without its manifest row. This proves the bytes are unchanged
    since this commit; that the evidence-folder copies equal the July originals was shown
    once, when they were copied."""
    row = _row(path)
    assert _sha256(_record_path(str(row["path"])).read_bytes()) == row["sha256"]


@pytest.mark.parametrize("path", _params())
def test_record_identity_matches_manifest_row(path: str | None) -> None:
    """Bug caught: a manifest row that names another record's script or library
    fingerprint, session or mlx version than the record itself carries."""
    row = _row(path)
    identity = _load_json(_record_path(str(row["path"]))).get("identity", {})
    assert identity.get("script_sha") == row["script_sha"]
    assert identity.get("code_sha") == row["code_sha"]
    assert identity.get("session_id") == row["session_id"]
    assert identity.get("mlx_version") == row["mlx_version"]


def _non_finite_floats(obj: Any) -> list[float]:
    """Every float in a parsed JSON value that is inf or NaN, however it was spelled
    (an overflowing literal such as `1e400` parses to inf without the parser's hook)."""
    if isinstance(obj, float):
        return [] if math.isfinite(obj) else [obj]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _non_finite_floats(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _non_finite_floats(v)]
    return []


def test_only_the_23040_record_holds_a_non_finite_value() -> None:
    """Bug caught: an Infinity, NaN or overflowing literal such as `1e400` in any other
    record (another diverged run, or a value corrupted on copying), even with its
    manifest hash updated to match."""
    rows = _manifest_rows()
    assert len(rows) == 57
    non_finite: set[str] = set()
    for row in rows:
        value, constants = _read_json(_record_path(str(row["path"])))
        if constants or _non_finite_floats(value):
            non_finite.add(str(row["path"]))
    assert non_finite == {SWEEP_23040_PATH}


@pytest.mark.parametrize("path", _params(lambda row: row.get("fingerprint") == "checked"))
def test_script_commit_reproduces_record_fingerprint(path: str | None) -> None:
    """Bug caught: a manifest row pointing at a commit whose script bytes did not
    produce the record (another revision of the same script, or a wrong script path)."""
    row = _row(path)
    commit, script = str(row["commit"]), str(row["script"])
    assert re.fullmatch(COMMIT_RE, commit), f"commit must be 40 lowercase hex, got {commit!r}"
    assert re.fullmatch(SCRIPT_RE, script), f"script must be scripts/<name>.py, got {script!r}"
    assert _sha256(_blob_at(commit, script))[:16] == row["script_sha"]


@pytest.mark.parametrize("path", _params(lambda row: row.get("code_commit") is not None))
def test_library_commit_reproduces_record_code_fingerprint(path: str | None) -> None:
    """Bug caught: a manifest row naming a library revision, or a dependency list, whose
    files did not produce the record's own `identity.code_sha`. The recipe is the bench's
    `_code_sha`: sha256 over each dependency's file name and bytes, in order, first 16 hex."""
    row = _row(path)
    commit, deps = str(row["code_commit"]), row["code_deps"]
    assert re.fullmatch(COMMIT_RE, commit), f"code_commit must be 40 lowercase hex, got {commit!r}"
    assert isinstance(deps, list), "code_deps must be a list"
    assert deps, "code_deps must not be empty"
    assert [d for d in deps if not re.fullmatch(CODE_DEP_RE, str(d))] == []
    digest = hashlib.sha256()
    for dep in deps:
        digest.update(PurePosixPath(dep).name.encode())
        digest.update(_blob_at(commit, dep))
    record = _load_json(_record_path(str(row["path"])))
    assert digest.hexdigest()[:16] == record["identity"]["code_sha"]


def test_every_row_is_checked_except_the_probe() -> None:
    """Bug caught: a fingerprinted row of either list marked not checkable, or given no
    library commit, which silently drops it from the commit checks above. Every tracked
    record's library fingerprint is reproduced by a commit on main, so no tracked row is
    exempt."""
    rows = _all_rows()
    assert [r["path"] for r in rows if r["fingerprint"] != "checked"] == [PROBE_PATH]
    assert [r["path"] for r in rows if r["code_commit"] is None] == [PROBE_PATH]


def _keys(obj: Any) -> set[str]:
    if isinstance(obj, dict):
        return set(obj) | {k for v in obj.values() for k in _keys(v)}
    if isinstance(obj, list):
        return {k for v in obj for k in _keys(v)}
    return set()


def test_probe_record_is_marked_not_checkable_and_its_script_exists() -> None:
    """Bug caught: the probe row given a made-up script or library fingerprint or commit,
    or naming a script that never existed in the history."""
    (row,) = [r for r in _manifest_rows() if r["path"] == PROBE_PATH]
    record_keys = _keys(_load_json(_record_path(PROBE_PATH)))
    assert "script_sha" not in record_keys
    assert "code_sha" not in record_keys
    assert row["fingerprint"] == NOT_CHECKABLE
    assert row["script_sha"] is None
    assert row["commit"] is None
    assert row["code_sha"] is None
    assert row["code_commit"] is None
    assert row["code_deps"] is None
    assert row["script"] == "scripts/probe_command_buffer_packing.py"
    _require_full_history()
    added = _git("log", "--format=%H", "--diff-filter=A", "HEAD", "--", row["script"])
    assert added.split(), f"{row['script']} was never added in this branch's history"


def test_sweep_23040_record_keeps_its_non_finite_loss() -> None:
    """Bug caught: the 23,040-token sweep record "fixed" after copying (its first loss
    rewritten, its second loss made finite or NaN, a loss added or dropped, its status
    changed). The record reports `ok` with the losses [12.809766, Infinity]."""
    record = _load_json(_record_path(SWEEP_23040_PATH))
    assert record["loss_all"] == [12.809766, math.inf]
    assert record["status"] == "ok"


# ---------------------------------------------------------------------------------------
# The mlx 0.32.4 run records under `evidence/mlx-0.32.4-run-records/`.
#
# Four run sets, each a folder of whole arms (`<arm>.json` with its `.provenance.json` and
# `.mem.json`), plus `harness/`, the scripts that produced them. Files that held a local
# path were published through `path-scrub-v1` (the workspace prefix becomes `<workspace>/`,
# the home prefix `<home>/`, nothing else changes); their manifest rows say so and keep
# the original bytes' hash in `source_sha256`. Two sets ran on harness bytes that no
# longer exist: their rows carry `script_match: false` and a `script_note`, and the
# folder's README states the gap. Like the July checks above, these fail, never skip,
# when the folder or the git history is missing.
# ---------------------------------------------------------------------------------------

DEC_PREFIX = "evidence/mlx-0.32.4-run-records/"
# Every file is read through this folder (rebinding it points the tests elsewhere); git
# always runs against REPO_ROOT.
DEC_DIR = REPO_ROOT / DEC_PREFIX
DEC_HARNESS = "harness"
SCRUB_TRANSFORM = "path-scrub-v1"
SCRUB_TOKENS = (b"<workspace>/", b"<home>/")
LOCAL_PATH_MARKERS = (b"/Users/", b"/home/")
SHA256_RE = r"[0-9a-f]{64}"

# What the committed harness hashes to: `n67_arm.py` alone, and the packing bundle (the
# bytes of these five files concatenated in this order); sha256, first 16 hex each.
N67_HARNESS_SHA = "1478ff3fd50dd21f"
N87_HARNESS_SHA = "74e4dc5b88c8ce68"
N87_BUNDLE = ("n87_arm.py", "n87_worker.py", "n87_model.py", "n87_data.py", "n67_arm.py")

# The README's captions, verbatim.
GAP_CAPTION_1117 = (
    "The harness was edited after this run (gating, provenance and abort handling). The "
    "committed revision reproduces the run's recorded settings, its loss curve and its peak "
    "memory figures: its run of this arm on 2026-12-04 (`attention-pair-2026-12-04/q8-s-8192`) "
    "recorded the same losses and peaks; speed, the memory warning and the code fingerprints "
    "differ."
)
GAP_CAPTION_1124 = (
    "The harness was edited after this run (gating, provenance and abort handling). The "
    "committed revision reproduces the run's recorded settings."
)
LOWERED_GATE_CAPTION = "gate bar 19.8 (standing 21.5), load max 100 (standing 5.0)"
UNVERIFIED_CAPTION = (
    "measured on unverified mlx 0.32.4 (verification gate bypassed for measurement)"
)


class DecSet(NamedTuple):
    arms: tuple[str, ...]
    session_id: str
    started_on: str  # the date every arm's provenance `started_at` begins with
    script_sha: str  # what each arm's own `identity.script_sha` says
    harness: str  # "n67" (n67_arm.py alone) or "n87" (the bundle)
    script_match: bool  # does the committed harness reproduce `script_sha`?
    captions: tuple[str, ...]


DEC_SETS: dict[str, DecSet] = {
    "fused-loss-2026-11-17": DecSet(
        arms=("q8-s-8192", "q8-s-8192-sce"),
        session_id="46977993d5ce4d17b9438e36254f642f",
        started_on="2026-11-17",
        script_sha="9b1af026a323bd03",
        harness="n67",
        script_match=False,
        captions=(GAP_CAPTION_1117, UNVERIFIED_CAPTION),
    ),
    "packing-2026-11-24": DecSet(
        arms=("a-b4", "a-best", "a-fit-16", "a-fit-8", "b-4096", "b-8192", "c-4096", "c-8192"),
        session_id="ccf49a7c22f140108336500579f20712",
        started_on="2026-11-24",
        script_sha="7820d4ea89613c4d",
        harness="n87",
        script_match=False,
        captions=(GAP_CAPTION_1124, UNVERIFIED_CAPTION),
    ),
    # The packing harness derives its session id from the recipe, so this later arm
    # carries the 11-24 id; its date and script fingerprint tell the two sets apart.
    "packing-2026-12-04": DecSet(
        arms=("b-6144",),
        session_id="ccf49a7c22f140108336500579f20712",
        started_on="2026-12-04",
        script_sha=N87_HARNESS_SHA,
        harness="n87",
        script_match=True,
        captions=(LOWERED_GATE_CAPTION, UNVERIFIED_CAPTION),
    ),
    "attention-pair-2026-12-04": DecSet(
        arms=("q8-f-8192", "q8-s-8192"),
        session_id="a244ab75c3054dd5a2f16184ddea439a",
        started_on="2026-12-04",
        script_sha=N67_HARNESS_SHA,
        harness="n67",
        script_match=True,
        captions=(LOWERED_GATE_CAPTION, UNVERIFIED_CAPTION),
    ),
}
ARM_SUFFIXES = (".json", ".provenance.json", ".mem.json")
# Which source files held a local path, so must be published scrubbed: every provenance
# and mem file, and the packing arms' own records (their `identity.data` names the data
# file). Every other file is published byte for byte.
SCRUBBED_ARM_SUFFIXES = {
    "fused-loss-2026-11-17": (".provenance.json", ".mem.json"),
    "packing-2026-11-24": ARM_SUFFIXES,
    "packing-2026-12-04": ARM_SUFFIXES,
    "attention-pair-2026-12-04": (".provenance.json", ".mem.json"),
}
# The second scrub: the packing records' `identity.data` (a workspace path, now the
# dataset file name; `dataset_sha` stays the identity) and the summaries' internal run
# names. A file both scrubs changed lists both steps, in order.
SCRUB_V2 = "path-scrub-v2"
SCRUB_V1_V2 = [SCRUB_TRANSFORM, SCRUB_V2]
DEC_V2_SCRUBBED: dict[str, str | list[str]] = {
    **{f"packing-2026-11-24/{arm}.json": SCRUB_V1_V2 for arm in (
        "a-b4", "a-best", "a-fit-16", "a-fit-8", "b-4096", "b-8192", "c-4096", "c-8192",
    )},
    "packing-2026-12-04/b-6144.json": SCRUB_V1_V2,
    "packing-2026-11-24/summary.md": SCRUB_V2,
    "attention-pair-2026-12-04/pair-summary.md": SCRUB_V2,
}


def _dec_dir() -> Path:
    if not DEC_DIR.is_dir():
        pytest.fail(_missing_folder_message(DEC_DIR))
    return DEC_DIR


def _dec_rows() -> list[dict[str, Any]]:
    """The manifest's `records` list; fails the calling test when the folder or
    MANIFEST.json is missing or unreadable."""
    path = _dec_dir() / "MANIFEST.json"
    try:
        manifest = _load_json(path)
    except (OSError, ValueError) as exc:
        pytest.fail(f"cannot read {path}: {exc}")
    rows = manifest.get(RECORDS_KEY) if isinstance(manifest, dict) else None
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        pytest.fail(f"{path} must be a JSON object whose {RECORDS_KEY!r} is an array of objects")
    return rows


def _dec_row(rows: list[dict[str, Any]], rel: str) -> dict[str, Any]:
    matching = [r for r in rows if r.get("path") == DEC_PREFIX + rel]
    if len(matching) != 1:
        pytest.fail(f"MANIFEST.json has {len(matching)} rows for {DEC_PREFIX + rel!r}")
    return matching[0]


def _dec_bytes(rel: str) -> bytes:
    path = _dec_dir() / rel
    if not path.is_file():
        pytest.fail(f"{rel} is missing from {DEC_PREFIX}")
    return path.read_bytes()


def _dec_json(rel: str) -> Any:
    _dec_bytes(rel)
    return _load_json(_dec_dir() / rel)


def _dec_files_on_disk() -> set[str]:
    folder = _dec_dir()
    return {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        # Finder writes .DS_Store; .gitignore excludes it.
        if p.is_file() and p.name != ".DS_Store"
    }


def _dec_arm_files() -> list[str]:
    """Every arm file the four sets must hold, as paths inside the folder."""
    return [
        f"{set_dir}/{arm}{suffix}"
        for set_dir, run in DEC_SETS.items()
        for arm in run.arms
        for suffix in ARM_SUFFIXES
    ]


def _dec_harness_files() -> list[str]:
    return [f"{DEC_HARNESS}/{name}" for name in N87_BUNDLE]


def _dec_harness_sha(harness: str) -> str:
    """The committed harness's fingerprint, by the producing script's own recipe."""
    if harness == "n67":
        return _sha256(_dec_bytes(f"{DEC_HARNESS}/n67_arm.py"))[:16]
    digest = hashlib.sha256()
    for name in N87_BUNDLE:
        digest.update(_dec_bytes(f"{DEC_HARNESS}/{name}"))
    return digest.hexdigest()[:16]


def test_dec_folder_files_equal_manifest_paths() -> None:
    """Bug caught: a file in the folder with no manifest row, a row whose file was never
    copied, a path listed twice, or a row pointing outside the folder."""
    rows = _dec_rows()
    listed = [str(r.get("path")) for r in rows]
    assert [p for p in listed if not p.startswith(DEC_PREFIX)] == []
    ids = [p.removeprefix(DEC_PREFIX) for p in listed]
    assert len(ids) == len(set(ids)), "MANIFEST.json lists a path twice"
    on_disk = _dec_files_on_disk() - NOT_RECORDS
    assert on_disk == set(ids), (
        f"not in manifest: {sorted(on_disk - set(ids))}; "
        f"missing on disk: {sorted(set(ids) - on_disk)}"
    )


def test_dec_records_hash_to_manifest() -> None:
    """Bug caught: a copied file edited after hashing (re-saved, reformatted, a value
    changed) without its manifest row, or an arm or harness file left without a row."""
    rows = _dec_rows()
    listed = {str(r.get("path")).removeprefix(DEC_PREFIX) for r in rows}
    required = set(_dec_arm_files()) | set(_dec_harness_files())
    assert sorted(required - listed) == []
    mismatched = [
        str(r["path"])
        for r in rows
        if _sha256(_dec_bytes(str(r["path"]).removeprefix(DEC_PREFIX))) != r.get("sha256")
    ]
    assert mismatched == []


def test_dec_each_set_holds_its_whole_run() -> None:
    """Bug caught: an arm dropped from a set, a record from another run moved in (another
    session, mlx version, script revision or date), or the 2026-12-04 b-6144 arm filed
    with the 2026-11-24 packing set whose session id it shares. Read from each record's
    own `identity` and provenance, not from the manifest."""
    folder = _dec_dir()
    for set_dir, run in DEC_SETS.items():
        records = sorted((folder / set_dir).glob("*.json"))
        arms = {
            p.name.removesuffix(".json")
            for p in records
            if not p.name.endswith((".provenance.json", ".mem.json"))
            and "identity" in _load_json(p)
        }
        assert arms == set(run.arms), set_dir
        for arm in run.arms:
            identity = _dec_json(f"{set_dir}/{arm}.json")["identity"]
            started = _dec_json(f"{set_dir}/{arm}.provenance.json").get("started_at")
            assert (
                identity.get("session_id"),
                identity.get("mlx_version"),
                identity.get("script_sha"),
                str(started)[:10],
            ) == (run.session_id, "0.32.4", run.script_sha, run.started_on), f"{set_dir}/{arm}"
            _dec_bytes(f"{set_dir}/{arm}.mem.json")


def test_dec_scrubbed_files_declare_the_scrub() -> None:
    """Bug caught: a scrub not declared (a file published with `<workspace>/` or `<home>/`
    in it while its row says `transform: null`), a file declared scrubbed that holds no
    scrubbed path, a scrubbed row without the original bytes' hash, or a file that held a
    local path published as-is."""
    rows = _dec_rows()
    must_scrub = {
        f"{set_dir}/{arm}{suffix}"
        for set_dir, run in DEC_SETS.items()
        for arm in run.arms
        for suffix in SCRUBBED_ARM_SUFFIXES[set_dir]
    }
    for row in rows:
        rel = str(row.get("path")).removeprefix(DEC_PREFIX)
        data = _dec_bytes(rel)
        holds_token = any(token in data for token in SCRUB_TOKENS)
        expected = DEC_V2_SCRUBBED.get(rel, SCRUB_TRANSFORM if rel in must_scrub else None)
        assert "transform" in row, f"{rel}: the row must declare its transform"
        assert row["transform"] == expected, rel
        if expected is not None:
            if expected == SCRUB_TRANSFORM:
                assert holds_token, f"{rel} is declared scrubbed but holds no scrubbed path"
            source = str(row.get("source_sha256"))
            assert re.fullmatch(SHA256_RE, source), f"{rel}: source_sha256 {source!r}"
            assert source != row.get("sha256"), f"{rel}: a scrub that changed no byte"
        else:
            assert not holds_token, f"{rel} holds a scrubbed path but declares no transform"
    listed = {str(r.get("path")).removeprefix(DEC_PREFIX) for r in rows}
    assert sorted(must_scrub - listed) == []


def test_dec_harness_reproduces_its_fingerprints() -> None:
    """Bug caught: the wrong revision of a harness file committed, or the packing bundle
    hashed in another order or with a file missing."""
    assert _dec_harness_sha("n67") == N67_HARNESS_SHA
    assert _dec_harness_sha("n87") == N87_HARNESS_SHA


def test_dec_scripts_match_record_script_sha() -> None:
    """Bug caught: the two-sided script check broken on either side. For the two
    2026-12-04 sets, a committed harness that does not reproduce the records' own
    `script_sha`, or a row that does not say it matches. For the two older sets, a row
    claiming a match the committed harness cannot reproduce, or a gap with no
    `script_note`. Either way, a row whose `script_sha` is not the record's."""
    rows = _dec_rows()
    for set_dir, run in DEC_SETS.items():
        harness_sha = _dec_harness_sha(run.harness)
        assert (harness_sha == run.script_sha) is run.script_match, set_dir
        for arm in run.arms:
            rel = f"{set_dir}/{arm}.json"
            row = _dec_row(rows, rel)
            record_sha = _dec_json(rel)["identity"]["script_sha"]
            assert row.get("script_sha") == record_sha, rel
            assert row.get("script_match") is run.script_match, rel
            if run.script_match:
                assert record_sha == harness_sha, rel
            else:
                assert record_sha != harness_sha, rel
                note = row.get("script_note")
                assert isinstance(note, str), f"{rel}: script_note must state the gap"
                assert note.strip(), f"{rel}: script_note must state the gap"


def test_dec_library_commit_reproduces_record_code_sha() -> None:
    """Bug caught: a record from a different library build than the commit its own
    provenance names, or a manifest row naming another commit or a dependency list that
    did not produce it. The recipe is the bench's `_code_sha`: sha256 over each
    dependency's file name and bytes, in order, first 16 hex."""
    rows = _dec_rows()
    for set_dir, run in DEC_SETS.items():
        for arm in run.arms:
            rel = f"{set_dir}/{arm}.json"
            identity = _dec_json(rel)["identity"]
            repo = _dec_json(f"{set_dir}/{arm}.provenance.json")["repo"]
            commit = str(repo.get("commit"))
            assert re.fullmatch(COMMIT_RE, commit), f"{rel}: commit {commit!r}"
            assert repo.get("code_sha") == identity.get("code_sha"), rel
            row = _dec_row(rows, rel)
            assert row.get("code_sha") == identity.get("code_sha"), rel
            assert row.get("code_commit") == commit, rel
            deps = row.get("code_deps")
            assert isinstance(deps, list), f"{rel}: code_deps must be a list"
            assert deps, f"{rel}: code_deps must not be empty"
            assert [d for d in deps if not re.fullmatch(CODE_DEP_RE, str(d))] == []
            digest = hashlib.sha256()
            for dep in deps:
                digest.update(PurePosixPath(dep).name.encode())
                digest.update(_blob_at(commit, dep))
            assert digest.hexdigest()[:16] == identity["code_sha"], rel


def test_dec_records_carry_complete_provenance() -> None:
    """Bug caught: a published record whose provenance lacks the mlx version, the
    hardware (chip, model, memory), the start time, the commit or the dirty flag, so the
    figure cannot say what it ran on."""
    for set_dir, run in DEC_SETS.items():
        for arm in run.arms:
            rel = f"{set_dir}/{arm}.provenance.json"
            prov = _dec_json(rel)
            assert prov.get("versions", {}).get("mlx") == "0.32.4", rel
            hardware = prov.get("hardware", {})
            assert isinstance(hardware.get("cpu_brand"), str), rel
            assert hardware["cpu_brand"].strip(), rel
            assert isinstance(hardware.get("hw_model"), str), rel
            assert hardware["hw_model"].strip(), rel
            assert isinstance(hardware.get("memsize_bytes"), int), rel
            assert hardware["memsize_bytes"] > 0, rel
            started = datetime.fromisoformat(str(prov.get("started_at")))
            assert started.tzinfo is not None, f"{rel}: started_at needs its UTC offset"
            repo = prov.get("repo", {})
            assert re.fullmatch(COMMIT_RE, str(repo.get("commit"))), rel
            assert isinstance(repo.get("dirty"), bool), f"{rel}: dirty flag missing"


def test_dec_no_local_paths() -> None:
    """Bug caught: the scrub skipped for a file, so a `/Users/` or `/home/` path is
    published (CI's grep catches the same on a push; this catches it locally)."""
    on_disk = _dec_files_on_disk()
    assert sorted(set(_dec_arm_files()) - on_disk) == []
    leaking = sorted(
        rel for rel in on_disk if any(m in _dec_bytes(rel) for m in LOCAL_PATH_MARKERS)
    )
    assert leaking == []


def test_dec_public_figures_equal_record_fields() -> None:
    """Bug caught: a record swapped for a different run (or two arms' files traded), so a
    figure the docs print no longer sits in the record behind it."""
    c8192 = _dec_json("packing-2026-11-24/c-8192.json")
    assert c8192["total_peak_gb"] == 12.7462
    assert round(c8192["real_tokens_per_second"], 4) == 123.0647
    assert c8192["identity"]["attention"] == "flash_packed"

    b8192 = _dec_json("packing-2026-11-24/b-8192.json")
    assert b8192["status"] == "aborted_memory_ceiling"
    assert b8192["observed_active_gb"] == 24.0674
    assert b8192["ceiling_gb"] == 20.6725
    assert b8192["identity"]["pack_len"] == 8192

    a_best = _dec_json("packing-2026-11-24/a-best.json")
    assert round(a_best["real_tokens_per_second"], 4) == 112.8816
    assert a_best["identity"]["batch"] == 16

    b6144 = _dec_json("packing-2026-12-04/b-6144.json")
    assert b6144["total_peak_gb"] == 17.1718
    assert b6144["identity"]["pack_len"] == 6144

    flash = _dec_json("attention-pair-2026-12-04/q8-f-8192.json")
    stock = _dec_json("attention-pair-2026-12-04/q8-s-8192.json")
    assert (flash["identity"]["attention_impl"], stock["identity"]["attention_impl"]) == (
        "flash",
        "stock",
    )
    assert (flash["tokens_per_sec_median"], stock["tokens_per_sec_median"]) == (83.316, 98.169)
    assert (flash["total_peak_gb"], stock["total_peak_gb"]) == (12.7462, 12.7149)
    for arm in ("q8-f-8192", "q8-s-8192"):
        prov = _dec_json(f"attention-pair-2026-12-04/{arm}.provenance.json")
        assert (prov.get("gate_bar_gib"), prov.get("gate_load_max")) == (19.8, 100.0), arm
    prov = _dec_json("packing-2026-12-04/b-6144.provenance.json")
    assert (prov.get("gate_bar_gib"), prov.get("gate_load_max")) == (19.8, 100.0)

    stock_loss = _dec_json("fused-loss-2026-11-17/q8-s-8192-sce.json")
    fused_loss = _dec_json("fused-loss-2026-11-17/q8-s-8192.json")
    # `stock` is the loss arm: true for mlx-lm's own loss, false for the fused loss.
    assert (stock_loss["identity"]["stock"], fused_loss["identity"]["stock"]) == (True, False)
    assert (stock_loss["total_peak_gb"], fused_loss["total_peak_gb"]) == (13.5382, 12.7149)
    assert round(stock_loss["total_peak_gb"] - fused_loss["total_peak_gb"], 2) == 0.82


def test_dec_readme_states_each_caption_verbatim() -> None:
    """Bug caught: a caption reworded into a stronger claim (the harness gap softened, the
    lowered gate or the bypassed verification left out), or put on another set's row. Each
    set's row in the README (a line naming the set's folder) carries its captions."""
    readme = _dec_bytes("README.md").decode("utf-8")
    for set_dir, run in DEC_SETS.items():
        rows = [line for line in readme.splitlines() if set_dir in line]
        assert rows, f"README.md has no line naming {set_dir}"
        missing = [c for c in run.captions if not any(c in line for line in rows)]
        assert missing == [], set_dir


# ---------------------------------------------------------------------------------------
# The mlx 0.32.5 run records (evidence/mlx-0.32.5-run-records/)
#
# Two run sets from 2026-12-11, published in the same form as the 0.32.4 folder above:
# whole arms, `path-scrub-v1` where a file held a local path, one manifest row per file,
# and `harness/`, the exact script bytes that ran. Both sets reproduce their records'
# `identity.script_sha` from those bytes. The expected figures below are the values the
# docs print, written out as literals.
# ---------------------------------------------------------------------------------------

DEC325_PREFIX = "evidence/mlx-0.32.5-run-records/"
# Every file is read through this folder; rebinding it points the tests elsewhere.
DEC325_DIR = REPO_ROOT / DEC325_PREFIX
DEC325_HARNESS_FILES = (*N87_BUNDLE, "n87_const.py")
# The arm tables the launch read for the two sets, byte copies; the first 16 hex of each file's
# sha256 as the run's own log printed it at launch.
DEC325_ARM_TABLES = {
    "n67_arms_pair_0325.tsv": "7c9be98f4562a28a",
    "n87_arms_pack_0325.tsv": "288c70e18e99a3d2",
}
# What the published harness hashes to, by each producing script's own recipe.
DEC325_N67_SHA = "628a8fba8fcc716d"
DEC325_N87_SHA = "f37f8f6332d267f9"
DEC325_COMMIT_PREFIX = "13e5efb"

# The README's captions, verbatim.
DEC325_ENV_CAPTION = (
    "mlx 0.32.5, mlx-lm 0.31.3, an M1 Max MacBook Pro 32 GB, macOS 27.2.1, 2026-12-11, "
    "package at commit 13e5efb, one run per arm"
)
DEC325_B8192_CAPTION = "stopped by the memory watchdog at 21.88 GiB on a 32 GB Mac"
DEC325_README_BANNED = re.compile(r"verification gate|bypass|unverified", re.IGNORECASE)
# The one README passage allowed to name the records' bypass fields and the summaries'
# label, verbatim.
DEC325_FLAGS_SENTENCE = (
    "The records' `verification_gate_bypassed: true` and `allow_unverified_mlx: true` "
    "fields, and the summaries' label \"measured on unverified mlx 0.32.5 (verification "
    "gate bypassed for measurement)\", mean only that these runs started before this "
    "release added mlx 0.32.5 to its supported versions; they ran at commit 13e5efb."
)
# Every file a scrub changed, with its transform; every other file is `null`.
DEC325_SCRUBBED: dict[str, str | list[str]] = {
    **{
        f"{set_dir}/{arm}{suffix}": "path-scrub-v1"
        for set_dir, arms in (
            ("attention-pair-2026-12-11", ("q8-f-8192", "q8-s-8192", "q8-s-8192-sce")),
            ("packing-2026-12-11", (
                "a-b4", "a-best", "a-fit-16", "a-fit-8", "b-4096", "b-6144", "b-8192",
                "c-4096", "c-8192",
            )),
        )
        for arm in arms
        for suffix in (".provenance.json", ".mem.json")
    },
    **{
        f"packing-2026-12-11/{arm}.json": ["path-scrub-v1", "path-scrub-v2"]
        for arm in (
            "a-b4", "a-best", "a-fit-16", "a-fit-8", "b-4096", "b-6144", "b-8192",
            "c-4096", "c-8192",
        )
    },
    "packing-2026-12-11/summary.md": ["path-scrub-v1", "path-scrub-v2"],
    "attention-pair-2026-12-11/pair-summary.md": "path-scrub-v2",
}
# Files left out of the folder that the README's not-published line must name.
DEC325_UNPUBLISHED_NAMED = ("`*.wired.json`", "`launch.json`")


class Dec325Set(NamedTuple):
    arms: tuple[str, ...]
    extras: tuple[str, ...]  # other files of the set, published beside the arms
    session_id: str
    harness: str  # "n67" (n67_arm.py alone) or "n87" (the five-file bundle)
    captions: tuple[str, ...]


DEC325_SETS: dict[str, Dec325Set] = {
    "attention-pair-2026-12-11": Dec325Set(
        arms=("q8-f-8192", "q8-s-8192", "q8-s-8192-sce"),
        extras=("pair-summary.md",),
        session_id="0924ac21ecc94353bc6b126130e1ff64",
        harness="n67",
        captions=(DEC325_ENV_CAPTION,),
    ),
    "packing-2026-12-11": Dec325Set(
        arms=(
            "a-b4", "a-best", "a-fit-16", "a-fit-8", "b-4096", "b-6144", "b-8192",
            "c-4096", "c-8192",
        ),
        extras=("b-8192.breach.json", "summary.md"),
        session_id="34f024902ff74535b50b11e0e8872764",
        harness="n87",
        captions=(DEC325_ENV_CAPTION, DEC325_B8192_CAPTION),
    ),
}


def _dec325_dir() -> Path:
    if not DEC325_DIR.is_dir():
        pytest.fail(_missing_folder_message(DEC325_DIR))
    return DEC325_DIR


def _dec325_rows() -> list[dict[str, Any]]:
    path = _dec325_dir() / "MANIFEST.json"
    try:
        manifest = _load_json(path)
    except (OSError, ValueError) as exc:
        pytest.fail(f"cannot read {path}: {exc}")
    rows = manifest.get(RECORDS_KEY) if isinstance(manifest, dict) else None
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        pytest.fail(f"{path} must be a JSON object whose {RECORDS_KEY!r} is an array of objects")
    return rows


def _dec325_bytes(rel: str) -> bytes:
    path = _dec325_dir() / rel
    if not path.is_file():
        pytest.fail(f"{rel} is missing from {DEC325_PREFIX}")
    return path.read_bytes()


def _dec325_json(rel: str) -> Any:
    return json.loads(_dec325_bytes(rel))


def _dec325_expected_files() -> set[str]:
    files = {f"harness/{name}" for name in (*DEC325_HARNESS_FILES, *DEC325_ARM_TABLES)}
    for set_dir, run in DEC325_SETS.items():
        files |= {f"{set_dir}/{arm}{suffix}" for arm in run.arms for suffix in ARM_SUFFIXES}
        files |= {f"{set_dir}/{name}" for name in run.extras}
    return files


def _dec325_files_on_disk() -> set[str]:
    folder = _dec325_dir()
    return {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.name != ".DS_Store"
    }


def _dec325_harness_sha(harness: str) -> str:
    if harness == "n67":
        return _sha256(_dec325_bytes("harness/n67_arm.py"))[:16]
    digest = hashlib.sha256()
    for name in N87_BUNDLE:
        digest.update(_dec325_bytes(f"harness/{name}"))
    return digest.hexdigest()[:16]


def test_dec325_layout_is_the_two_sets_and_the_harness() -> None:
    """Bug caught: an arm, its breach file, a summary or a harness file left out, an
    unpublished file (a log, a guard report, the wired-memory samples) copied in, or a
    file in the folder with no manifest row."""
    on_disk = _dec325_files_on_disk()
    assert on_disk - NOT_RECORDS == _dec325_expected_files()
    assert on_disk >= NOT_RECORDS
    listed = [str(r.get("path")) for r in _dec325_rows()]
    assert [p for p in listed if not p.startswith(DEC325_PREFIX)] == []
    ids = [p.removeprefix(DEC325_PREFIX) for p in listed]
    assert len(ids) == len(set(ids)), "MANIFEST.json lists a path twice"
    assert set(ids) == _dec325_expected_files()


def test_dec325_records_hash_to_manifest() -> None:
    """Bug caught: a published file edited after hashing (a value changed, re-saved,
    reformatted) without its manifest row."""
    mismatched = [
        str(r["path"])
        for r in _dec325_rows()
        if _sha256(_dec325_bytes(str(r["path"]).removeprefix(DEC325_PREFIX))) != r.get("sha256")
    ]
    assert mismatched == []


def test_dec325_scrubbed_files_declare_the_scrub() -> None:
    """Bug caught: a scrubbed file whose row says `transform: null`, a row claiming a
    scrub that changed nothing, or a scrubbed row without the original bytes' hash."""
    for row in _dec325_rows():
        rel = str(row.get("path")).removeprefix(DEC325_PREFIX)
        holds_token = any(token in _dec325_bytes(rel) for token in SCRUB_TOKENS)
        expected = DEC325_SCRUBBED.get(rel)
        assert "transform" in row, f"{rel}: the row must declare its transform"
        assert row["transform"] == expected, rel
        if expected is None:
            assert not holds_token, f"{rel} holds a scrubbed path but declares no transform"
        else:
            source = str(row.get("source_sha256"))
            assert re.fullmatch(SHA256_RE, source), f"{rel}: source_sha256 {source!r}"
            assert source != row.get("sha256"), f"{rel}: a scrub that changed no byte"


def test_dec325_no_home_or_workspace_path() -> None:
    """Bug caught: the scrub skipped for a file, so a home or workspace folder path is
    published."""
    markers = (*LOCAL_PATH_MARKERS, b"Documents/Work/")
    leaking = sorted(
        rel
        for rel in _dec325_files_on_disk()
        if any(m in _dec325_bytes(rel) for m in markers)
    )
    assert leaking == []


def test_dec325_harness_reproduces_each_record_script_sha() -> None:
    """Bug caught: harness bytes published that are not the ones that ran (another
    revision, a file missing from the bundle, the bundle hashed in another order), or a
    manifest row whose `script_sha` or `script_match` is not the record's."""
    assert _dec325_harness_sha("n67") == DEC325_N67_SHA
    assert _dec325_harness_sha("n87") == DEC325_N87_SHA
    rows = _dec325_rows()
    for set_dir, run in DEC325_SETS.items():
        for arm in run.arms:
            rel = f"{set_dir}/{arm}.json"
            record_sha = _dec325_json(rel)["identity"]["script_sha"]
            assert record_sha == _dec325_harness_sha(run.harness), rel
            matching = [r for r in rows if r.get("path") == DEC325_PREFIX + rel]
            assert len(matching) == 1, rel
            assert matching[0].get("script_sha") == record_sha, rel
            assert matching[0].get("script_match") is True, rel


def test_dec325_records_state_the_captioned_environment() -> None:
    """Bug caught: a record from another session, mlx or mlx-lm version, machine, macOS,
    date or library commit published under the README's environment caption, or a
    record from a dirty checkout."""
    for set_dir, run in DEC325_SETS.items():
        for arm in run.arms:
            identity = _dec325_json(f"{set_dir}/{arm}.json")["identity"]
            assert (
                identity.get("session_id"),
                identity.get("mlx_version"),
                identity.get("mlx_lm_version"),
                identity.get("macos"),
            ) == (run.session_id, "0.32.5", "0.31.3", "27.2.1"), f"{set_dir}/{arm}"
            prov = _dec325_json(f"{set_dir}/{arm}.provenance.json")
            hardware = prov.get("hardware", {})
            assert (
                prov.get("versions", {}).get("mlx"),
                prov.get("versions", {}).get("mlx-lm"),
                hardware.get("cpu_brand"),
                hardware.get("hw_model"),
                hardware.get("memsize_bytes"),
                hardware.get("macos_product_version"),
                str(prov.get("started_at"))[:10],
                str(prov.get("repo", {}).get("commit"))[:7],
                prov.get("repo", {}).get("dirty"),
            ) == (
                "0.32.5",
                "0.31.3",
                "Apple M1 Max",
                "MacBookPro18,2",
                32 * 1024**3,
                "27.2.1",
                "2026-12-11",
                DEC325_COMMIT_PREFIX,
                False,
            ), f"{set_dir}/{arm}"


def test_dec325_library_commit_reproduces_record_code_sha() -> None:
    """Bug caught: a manifest row naming another commit, or a dependency list (a file
    dropped, added or reordered) that does not rebuild the record's `code_sha`. The
    recipe is the bench's `_code_sha`: sha256 over each dependency's file name and bytes,
    in order, first 16 hex."""
    rows = _dec325_rows()
    for set_dir, run in DEC325_SETS.items():
        for arm in run.arms:
            rel = f"{set_dir}/{arm}.json"
            identity = _dec325_json(rel)["identity"]
            commit = str(_dec325_json(f"{set_dir}/{arm}.provenance.json")["repo"]["commit"])
            matching = [r for r in rows if r.get("path") == DEC325_PREFIX + rel]
            assert len(matching) == 1, rel
            row = matching[0]
            assert row.get("code_commit") == commit, rel
            assert row.get("code_sha") == identity.get("code_sha"), rel
            deps = row.get("code_deps")
            assert isinstance(deps, list), f"{rel}: code_deps must be a list"
            assert deps, f"{rel}: code_deps must not be empty"
            assert [d for d in deps if not re.fullmatch(CODE_DEP_RE, str(d))] == []
            digest = hashlib.sha256()
            for dep in deps:
                digest.update(PurePosixPath(dep).name.encode())
                digest.update(_blob_at(commit, dep))
            assert digest.hexdigest()[:16] == identity["code_sha"], rel


def test_dec325_pair_figures_equal_record_fields() -> None:
    """Bug caught: two arms' files traded or a record swapped for another run, so a
    printed speed or peak no longer sits in the record behind it."""
    expected = {
        # arm: (attention_impl, stock loss, tokens_per_sec_median, total_peak_gb)
        "q8-f-8192": ("flash", False, 82.729, 11.1378),
        "q8-s-8192": ("stock", False, 99.46, 11.1378),
        "q8-s-8192-sce": ("stock", True, 105.049, 13.2983),
    }
    for arm, figures in expected.items():
        record = _dec325_json(f"attention-pair-2026-12-11/{arm}.json")
        assert (
            record["identity"]["attention_impl"],
            record["identity"]["stock"],
            record["tokens_per_sec_median"],
            record["total_peak_gb"],
        ) == figures, arm


def test_dec325_packing_figures_equal_record_fields() -> None:
    """Bug caught: a packing record swapped or edited, so a printed throughput or peak
    no longer sits in the record behind it."""
    expected = {
        # arm: (real_tps_median to 4 places, total_peak_gb)
        "a-b4": (101.7633, 6.493),
        "a-best": (115.4146, 8.179),
        "a-fit-16": (83.4276, 14.3602),
        "a-fit-8": (92.6999, 10.0513),
        "b-4096": (101.762, 10.4569),
        "b-6144": (93.0004, 15.4846),
        "c-4096": (120.5625, 8.4161),
        "c-8192": (123.2236, 11.1379),
    }
    for arm, (tps, peak) in expected.items():
        record = _dec325_json(f"packing-2026-12-11/{arm}.json")
        assert record["status"] == "ok", arm
        assert (round(record["real_tps_median"], 4), record["total_peak_gb"]) == (tps, peak), arm


def test_dec325_b8192_was_stopped_with_no_speed_figure() -> None:
    """Bug caught: the stopped dense 8,192 arm published with a throughput or a peak, or
    its stop reading changed, in the record or in its breach file."""
    record = _dec325_json("packing-2026-12-11/b-8192.json")
    assert record["status"] == "aborted_memory_ceiling"
    assert record["observed_active_gb"] == 21.8821
    assert record["identity"]["pack_len"] == 8192
    assert record["identity"]["attention"] == "stock_dense_mask"
    no_figures = {"real_tps_median", "tokens_per_sec_median", "total_peak_gb"} & set(record)
    assert no_figures == set()
    breach = _dec325_json("packing-2026-12-11/b-8192.breach.json")
    assert breach["watchdog"]["reason"] == "memory_ceiling"
    assert breach["watchdog"]["observed_gb"] == 21.8821
    assert breach["reading"]["active_plus_cache_gb"] == 21.8821


def test_dec325_readme_states_each_caption_verbatim() -> None:
    """Bug caught: a caption reworded or put on the wrong set's row."""
    readme = _dec325_bytes("README.md").decode("utf-8")
    for set_dir, run in DEC325_SETS.items():
        rows = [line for line in readme.splitlines() if f"`{set_dir}/`" in line]
        assert len(rows) == 1, f"README.md needs one table row naming {set_dir}"
        missing = [c for c in run.captions if c not in rows[0]]
        assert missing == [], set_dir


def test_dec325_readme_names_the_bypass_fields_in_one_sentence_only() -> None:
    """Bug caught: the README describing 0.32.5 as a version the library had to be talked
    into running anywhere outside the one sentence that explains the records' own
    bypass fields."""
    readme = _dec325_bytes("README.md").decode("utf-8")
    assert readme.count(DEC325_FLAGS_SENTENCE) == 1
    rest = readme.replace(DEC325_FLAGS_SENTENCE, "")
    assert DEC325_README_BANNED.findall(rest) == []


def test_dec325_readme_names_the_unpublished_files() -> None:
    """Bug caught: a file kind left out of the folder without the README saying so."""
    readme = _dec325_bytes("README.md").decode("utf-8")
    lines = [line for line in readme.splitlines() if line.startswith("Not published:")]
    assert len(lines) == 1
    assert [name for name in DEC325_UNPUBLISHED_NAMED if name not in lines[0]] == []


# ---------------------------------------------------------------------------------------
# Both mlx 0.32.x folders: published text, arm tables, the data fingerprint
# ---------------------------------------------------------------------------------------

EVIDENCE_ROOT = REPO_ROOT / "evidence"
# Internal paths and run names that must not appear outside the harness byte copies.
INTERNAL_MARKERS = (b"docs/superpowers", b"<workspace>/docs")
# A bare four-digit id such as `0067` (not inside a number, a hash, a time or a date),
# and the internal run words.
INTERNAL_RUN_NAME = re.compile(
    rb"(?<![\w.:+])0\d{3}(?![\w.])|backlog|Sunday night|night-short", re.IGNORECASE
)


def _published_non_harness_files() -> list[Path]:
    return sorted(
        p
        for p in EVIDENCE_ROOT.rglob("*")
        if p.is_file() and p.name != ".DS_Store" and "harness" not in p.relative_to(
            EVIDENCE_ROOT
        ).parts
    )


def test_no_published_file_names_an_internal_path_or_run_name() -> None:
    """Bug caught: a record, summary, manifest or README published with a workspace docs
    path or an internal run name (a four-digit id, "Sunday night", "night-short",
    "backlog"). The harness files are exempt: they are byte copies of what ran, and
    their bytes are bound to the records' script fingerprints."""
    files = _published_non_harness_files()
    assert files, f"no files under {EVIDENCE_ROOT}"
    leaking = sorted(
        f"{p.relative_to(EVIDENCE_ROOT)}: {m.group(0).decode()}"
        for p in files
        for m in [
            *(re.search(re.escape(marker), p.read_bytes()) for marker in INTERNAL_MARKERS),
            INTERNAL_RUN_NAME.search(p.read_bytes()),
        ]
        if m is not None
    )
    assert leaking == []


def test_internal_run_name_pattern_sees_an_id_but_not_a_number() -> None:
    """Bug caught: a run-name pattern that matches nothing (the ban above then passes on
    any text) or that matches digits inside floats, hashes, times and UTC offsets."""
    assert INTERNAL_RUN_NAME.search(b"# 0067 Sunday night: summary")
    assert INTERNAL_RUN_NAME.search(b"see 0087 for more")
    assert INTERNAL_RUN_NAME.search(b"mlx-train-perf-0087-packing")
    assert INTERNAL_RUN_NAME.search(b"2026-10-25-x-0067-sunday-night")
    for clean in (b"1.0473651250067633", b"ecd59e4ad9a6008797", b"T001539", b"+0100",
                  b"2026-12-04", b'"seed": 0'):
        assert INTERNAL_RUN_NAME.search(clean) is None, clean


def test_v2_packing_records_name_the_dataset_file_only() -> None:
    """Bug caught: the second scrub leaving a folder path in `identity.data`, or changing
    any other field (the record's `dataset_sha` stays its data identity)."""
    for folder, set_dirs in (
        (DEC_DIR, ("packing-2026-11-24", "packing-2026-12-04")),
        (DEC325_DIR, ("packing-2026-12-11",)),
    ):
        for set_dir in set_dirs:
            for p in sorted((folder / set_dir).glob("*.json")):
                record = _load_json(p)
                if not isinstance(record, dict) or "identity" not in record:
                    continue
                assert record["identity"]["data"] == "alpaca_qwen3.jsonl", p.name
                assert record["identity"]["dataset_sha"] == "33bb99a03c3b83c2", p.name


def test_dec325_data_sha_constant_equals_each_packing_record() -> None:
    """Bug caught: the published `n87_const.py` holding a different data fingerprint
    from the one the packing records carry (the harness would then refuse the data those
    records were measured on). Read from the file's own text, not imported."""
    tree = ast.parse(_dec325_bytes("harness/n87_const.py").decode("utf-8"))
    values = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and [t.id for t in node.targets if isinstance(t, ast.Name)] == ["DATA_SHA16"]
        and isinstance(node.value, ast.Constant)
    ]
    assert len(values) == 1
    run = DEC325_SETS["packing-2026-12-11"]
    for arm in run.arms:
        identity = _dec325_json(f"packing-2026-12-11/{arm}.json")["identity"]
        assert identity["dataset_sha"] == values[0], arm


def test_dec325_arm_tables_are_the_ones_the_runs_logged() -> None:
    """Bug caught: an arm table published that is not the one the launch read (another
    revision, a row edited), or one whose enabled ids are not the set's arms."""
    for name, sha16 in DEC325_ARM_TABLES.items():
        assert _sha256(_dec325_bytes(f"harness/{name}"))[:16] == sha16, name
    for name, set_dir in (
        ("n67_arms_pair_0325.tsv", "attention-pair-2026-12-11"),
        ("n87_arms_pack_0325.tsv", "packing-2026-12-11"),
    ):
        rows = [
            line.split("\t")
            for line in _dec325_bytes(f"harness/{name}").decode("utf-8").splitlines()
            if line and not line.startswith("#")
        ]
        enabled = {row[0] for row in rows[1:] if row[2] == "yes"}
        assert enabled == set(DEC325_SETS[set_dir].arms), name


def test_each_readme_says_the_harness_files_are_byte_copies() -> None:
    """Bug caught: a README that lets a reader take the harness comments for edited,
    public text."""
    sentence = (
        "The files in `harness/` are byte copies of the scripts as they ran, comments "
        "included."
    )
    for folder in (DEC_DIR, DEC325_DIR):
        assert sentence in (folder / "README.md").read_text(encoding="utf-8"), folder.name


def test_dec325_readme_has_a_reproduce_section_for_each_set() -> None:
    """Bug caught: the Reproduce section missing (the docs link to its anchor), or a set
    with no command, or a command that names a file the folder does not publish."""
    readme = _dec325_bytes("README.md").decode("utf-8")
    assert "\n## Reproduce\n" in readme
    section = readme.split("\n## Reproduce\n", 1)[1].split("\n## ", 1)[0]
    for needed in ("n67_arm.py", "n87_arm.py", *DEC325_ARM_TABLES, "q8-s-8192-sce", "b-8192"):
        assert needed in section, needed


def test_dec_1117_fused_arm_matches_its_1204_rerun_except_speed() -> None:
    """Bug caught: the 11-17 caption's claim (the committed harness reproduces that run's
    settings, loss curve and peak memory figures) no longer holding for the published pair:
    a setting, a loss value or a peak that differs between the 11-17 fused-loss arm and the
    12-04 run of the same arm under the committed harness. Speeds and the crowded-machine
    note may differ; the code, script and session fingerprints differ by construction."""
    old = _dec_json("fused-loss-2026-11-17/q8-s-8192.json")
    new = _dec_json("attention-pair-2026-12-04/q8-s-8192.json")
    may_differ = {"tokens_per_sec_all", "tokens_per_sec_median", "memory_warning"}
    fingerprints = {"code_sha", "package_version", "script_sha", "session_id"}
    assert sorted(
        k for k in old.keys() | new.keys() - {"identity"}
        if k != "identity" and k not in may_differ and old.get(k) != new.get(k)
    ) == []
    ident_old, ident_new = old["identity"], new["identity"]
    assert sorted(
        k for k in ident_old.keys() | ident_new.keys()
        if k not in fingerprints and ident_old.get(k) != ident_new.get(k)
    ) == []
    assert _dec_harness_sha("n67") == new["identity"]["script_sha"]


# ---------------------------------------------------------------------------------------
# The docs' mlx 0.32.4 and 0.32.5 figures, read from the records
#
# Each figure the public text prints from the two folders above is formatted from its
# record field, rounded as the doc rounds it, and must appear in the one line its pattern
# finds. A doc edit that changes a printed figure, or a record edit that moves a value past
# the doc's rounding, turns its row red. Derived figures (a percentage, a GiB gap) name a
# second record and are computed from both.
# ---------------------------------------------------------------------------------------

# The public text is read through this root; rebinding it points the tests at a copy.
DOCFIG_ROOT = REPO_ROOT
DOCFIG_TOP_FILES = ("README.md", "CHANGELOG.md", "ROADMAP.md")  # and docs/*.md (not papers/)
DOCFIG_EXAMPLE = "examples/finetune_long_context.py"


class DocFigure(NamedTuple):
    doc: str  # file under DOCFIG_ROOT
    line: str  # regex that finds exactly one line of `doc`
    record: str  # "0.32.4/<path>" or "0.32.5/<path>", inside that version's records folder
    field: str  # dotted key path in the record
    rounding: str  # key of DOCFIG_ROUNDINGS
    versus: str | None = None  # a second record, same field, for a derived figure


def _about_slower(value: float, versus: float | None) -> str:
    assert versus is not None
    return f"about {round((1 - value / versus) * 100)}%"


def _about_faster(value: float, versus: float | None) -> str:
    assert versus is not None
    return f"about {round((value / versus - 1) * 100)}% faster"


def _gib_lower(value: float, versus: float | None) -> str:
    assert versus is not None
    return f"{value - versus:.2f} GiB lower"


DOCFIG_ROUNDINGS: dict[str, Callable[[float, float | None], str]] = {
    "2dp": lambda value, _versus: f"{value:.2f}",
    "1dp": lambda value, _versus: f"{value:.1f}",
    "slower": _about_slower,  # `record` is the slower arm, `versus` the faster one
    "faster": _about_faster,  # `record` is the faster arm, `versus` the slower one
    "gib_lower": _gib_lower,  # `record` is the higher peak, `versus` the lower one
}

_P325 = "0.32.5/attention-pair-2026-12-11/"
_K325 = "0.32.5/packing-2026-12-11/"
_P324 = "0.32.4/attention-pair-2026-12-04/"
_TPS = "tokens_per_sec_median"
_PEAK = "total_peak_gb"
_REAL = "real_tps_median"
_FLASH, _STOCK, _SCE = "q8-f-8192.json", "q8-s-8192.json", "q8-s-8192-sce.json"

# The lines, by the words that start them (never by a figure).
_README_LOSS = r"^On mlx 0\.32\.5, at 8,192 tokens with stock attention, the fused loss peaked"
_SHORT_EXAMPLES_ROW = r"^\| An instruction dataset of short examples"
_BENCH_PAIRS = r"^Unpacked training at 8,192 tokens ran about"
_BENCH_PACKING = r"^The packed 8,192-token row"
_FLASH_PAIRS = r"^On mlx 0\.32\.4 and 0\.32\.5, unpacked training at 8,192 tokens ran"
_FUSED_325 = r"^Re-measured on mlx 0\.32\.5"
_RAISED_ROW = r"^\| You raised `max_seq_length`"
_WALK_LOSS = r"^Passing `--max-seq-length 8192`"
_B = "docs/benchmarks.md"
_W = "docs/walkthroughs.md"


def _bench_row(arm: str) -> str:
    return rf"^\| `{arm}`[ †]*\|"


DOCFIG_FIGURES: tuple[DocFigure, ...] = (
    # README.md
    DocFigure("README.md", _README_LOSS, _P325 + _STOCK, _PEAK, "2dp"),
    DocFigure("README.md", _README_LOSS, _P325 + _SCE, _PEAK, "2dp"),
    DocFigure("README.md", _README_LOSS, _P325 + _STOCK, _TPS, "2dp"),
    DocFigure("README.md", _README_LOSS, _P325 + _SCE, _TPS, "2dp"),
    DocFigure("README.md", _README_LOSS, _P325 + _STOCK, _TPS, "slower", _P325 + _SCE),
    DocFigure("README.md", _SHORT_EXAMPLES_ROW, _K325 + "c-8192.json", _REAL, "faster",
              _K325 + "a-best.json"),
    # docs/benchmarks.md: the 0.32.5 pair table
    *(
        DocFigure(_B, _bench_row(arm[:-5]), _P325 + arm, field, "2dp")
        for arm in (_FLASH, _STOCK, _SCE)
        for field in (_TPS, _PEAK)
    ),
    # docs/benchmarks.md: the paragraph under it, both versions
    DocFigure(_B, _BENCH_PAIRS, _P325 + _FLASH, _TPS, "2dp"),
    DocFigure(_B, _BENCH_PAIRS, _P325 + _STOCK, _TPS, "2dp"),
    DocFigure(_B, _BENCH_PAIRS, _P325 + _FLASH, _PEAK, "2dp"),
    DocFigure(_B, _BENCH_PAIRS, _P325 + _STOCK, _PEAK, "2dp"),
    DocFigure(_B, _BENCH_PAIRS, _P325 + _FLASH, _TPS, "slower", _P325 + _STOCK),
    DocFigure(_B, _BENCH_PAIRS, _P324 + _FLASH, _TPS, "2dp"),
    DocFigure(_B, _BENCH_PAIRS, _P324 + _STOCK, _TPS, "2dp"),
    DocFigure(_B, _BENCH_PAIRS, _P324 + _FLASH, _PEAK, "2dp"),
    DocFigure(_B, _BENCH_PAIRS, _P324 + _STOCK, _PEAK, "2dp"),
    DocFigure(_B, _BENCH_PAIRS, _P324 + _FLASH, _TPS, "slower", _P324 + _STOCK),
    DocFigure(_B, _BENCH_PAIRS, _P325 + _SCE, _TPS, "2dp"),
    DocFigure(_B, _BENCH_PAIRS, _P325 + _STOCK, _TPS, "slower", _P325 + _SCE),
    DocFigure(_B, _BENCH_PAIRS, _P325 + _SCE, _PEAK, "gib_lower", _P325 + _STOCK),
    # docs/benchmarks.md: the packing table (fit probes print a peak only)
    *(
        DocFigure(_B, _bench_row(arm), f"{_K325}{arm}.json", field, rounding)
        for arm in ("c-8192", "c-4096", "a-best", "a-b4", "b-4096", "b-6144")
        for field, rounding in ((_REAL, "1dp"), (_PEAK, "2dp"))
    ),
    DocFigure(_B, _bench_row("a-fit-8"), _K325 + "a-fit-8.json", _PEAK, "2dp"),
    DocFigure(_B, _bench_row("a-fit-16"), _K325 + "a-fit-16.json", _PEAK, "2dp"),
    # docs/benchmarks.md: the paragraph under the packing table
    DocFigure(_B, _BENCH_PACKING, _K325 + "c-8192.json", _REAL, "1dp"),
    DocFigure(_B, _BENCH_PACKING, _K325 + "a-best.json", _REAL, "1dp"),
    DocFigure(_B, _BENCH_PACKING, _K325 + "c-8192.json", _REAL, "faster", _K325 + "a-best.json"),
    DocFigure(_B, _BENCH_PACKING, _K325 + "b-8192.breach.json", "watchdog.observed_gb", "2dp"),
    DocFigure(_B, _BENCH_PACKING, _K325 + "b-8192.breach.json", "ceiling_gb", "2dp"),
    # docs/flash-attention.md
    DocFigure("docs/flash-attention.md", _FLASH_PAIRS, _P325 + _FLASH, _TPS, "2dp"),
    DocFigure("docs/flash-attention.md", _FLASH_PAIRS, _P325 + _STOCK, _TPS, "2dp"),
    DocFigure("docs/flash-attention.md", _FLASH_PAIRS, _P325 + _FLASH, _PEAK, "2dp"),
    DocFigure("docs/flash-attention.md", _FLASH_PAIRS, _P325 + _STOCK, _PEAK, "2dp"),
    # docs/fused-loss.md
    DocFigure("docs/fused-loss.md", _FUSED_325, _P325 + _STOCK, _PEAK, "2dp"),
    DocFigure("docs/fused-loss.md", _FUSED_325, _P325 + _SCE, _PEAK, "2dp"),
    DocFigure("docs/fused-loss.md", _FUSED_325, _P325 + _STOCK, _TPS, "2dp"),
    DocFigure("docs/fused-loss.md", _FUSED_325, _P325 + _SCE, _TPS, "2dp"),
    DocFigure("docs/fused-loss.md", _FUSED_325, _P325 + _STOCK, _TPS, "slower", _P325 + _SCE),
    # docs/walkthroughs.md
    DocFigure(_W, _RAISED_ROW, _P325 + _SCE, _PEAK, "2dp"),
    DocFigure(_W, _RAISED_ROW, _P325 + _STOCK, _PEAK, "2dp"),
    DocFigure(_W, _SHORT_EXAMPLES_ROW, _K325 + "c-8192.json", _REAL, "1dp"),
    DocFigure(_W, _SHORT_EXAMPLES_ROW, _K325 + "a-best.json", _REAL, "1dp"),
    DocFigure(_W, _SHORT_EXAMPLES_ROW, _K325 + "c-8192.json", _REAL, "faster",
              _K325 + "a-best.json"),
    DocFigure(_W, _WALK_LOSS, _P325 + _STOCK, _PEAK, "2dp"),
    DocFigure(_W, _WALK_LOSS, _P325 + _SCE, _PEAK, "2dp"),
    DocFigure(_W, _WALK_LOSS, _P325 + _STOCK, _TPS, "2dp"),
    DocFigure(_W, _WALK_LOSS, _P325 + _SCE, _TPS, "2dp"),
    DocFigure(_W, _WALK_LOSS, _P325 + _STOCK, _TPS, "slower", _P325 + _SCE),
)

# The two 8,192-token flash/stock pairs behind "about 15 to 17%", and every place the
# decided sentence is used (file: how many times).
DOCFIG_FLASH_PAIRS = ((_P324 + _FLASH, _P324 + _STOCK), (_P325 + _FLASH, _P325 + _STOCK))
DOCFIG_RANGE_USES = {
    "README.md": 2,
    "docs/benchmarks.md": 1,
    "docs/flash-attention.md": 1,
    "docs/walkthroughs.md": 2,
    DOCFIG_EXAMPLE: 1,
}
DOCFIG_RANGE_CLAIM = re.compile(r"about \d+ to \d+% slower with flash attention")
# Identifiers that may stand next to "0.32.5" in a sentence; they name the API, not a verdict.
DOCFIG_ALLOWED_IDENTIFIERS = ("UnverifiedMlxError", "allow_unverified_mlx")
# A block ends at a blank line, a list item, a heading or a table row, so wrapped bullets
# do not merge; inside a block a sentence ends at `.`, `!` or `?` before whitespace (so
# "0.32.5" stays whole).
_DOCFIG_BLOCK_BREAK = re.compile(r"\n[ \t]*\n|\n(?=[ \t]*(?:[-*+]|\d+\.|#+|\|)[ \t])")
_DOCFIG_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _docfig_text(rel: str) -> str:
    path = DOCFIG_ROOT / rel
    if not path.is_file():
        pytest.fail(f"{rel}: not found under {DOCFIG_ROOT}")
    return path.read_text(encoding="utf-8")


def _docfig_markdown_files() -> list[str]:
    docs = sorted(p.name for p in (DOCFIG_ROOT / "docs").glob("*.md"))
    assert docs, f"no docs/*.md under {DOCFIG_ROOT}"
    return [*DOCFIG_TOP_FILES, *(f"docs/{name}" for name in docs)]


def _docfig_example_docstring() -> str:
    doc = ast.get_docstring(ast.parse(_docfig_text(DOCFIG_EXAMPLE)))
    assert doc, f"{DOCFIG_EXAMPLE} has no module docstring"
    return doc


def _docfig_line(doc: str, pattern: str) -> str:
    lines = [line for line in _docfig_text(doc).splitlines() if re.search(pattern, line)]
    assert len(lines) == 1, f"{doc}: {len(lines)} lines match {pattern!r}, need exactly one"
    return lines[0]


def _docfig_field(record: str, field: str) -> float:
    version, rel = record.split("/", 1)
    readers = {"0.32.4": _dec_json, "0.32.5": _dec325_json}
    value: Any = readers[version](rel)
    for key in field.split("."):
        value = value[key]
    assert not isinstance(value, bool), (record, field)
    assert isinstance(value, float | int), (record, field)
    return float(value)


def _docfig_shown(text: str) -> re.Pattern[str]:
    # The figure as written, not inside a longer number ("11.14" must not match "111.14").
    return re.compile(rf"(?<![\d.]){re.escape(text)}(?!\d)")


def _docfig_id(fig: DocFigure) -> str:
    versus = "" if fig.versus is None else f"-vs-{fig.versus.rsplit('/', 1)[1]}"
    return f"{fig.doc}:{fig.line[:24]}:{fig.record}{versus}:{fig.field}:{fig.rounding}"


@pytest.mark.parametrize("fig", DOCFIG_FIGURES, ids=_docfig_id)
def test_docfig_each_figure_is_its_record_value_in_its_line(fig: DocFigure) -> None:
    """Bug caught: a printed 0.32.4 or 0.32.5 figure edited away from its record, a record
    whose value moves past the doc's rounding, or a figure moved onto another run's line."""
    line = _docfig_line(fig.doc, fig.line)
    versus = None if fig.versus is None else _docfig_field(fig.versus, fig.field)
    shown = DOCFIG_ROUNDINGS[fig.rounding](_docfig_field(fig.record, fig.field), versus)
    assert _docfig_shown(shown).search(line), f"{fig.doc}: {shown!r} is not in {line!r}"


def test_docfig_flash_range_is_derived_from_both_pairs() -> None:
    """Bug caught: "about 15 to 17%" edited in one place but not another, or left standing
    after a pair's record changes the endpoints (floor of the smaller slowdown, ceil of the
    larger)."""
    slowdowns = [
        (1 - _docfig_field(flash, _TPS) / _docfig_field(stock, _TPS)) * 100
        for flash, stock in DOCFIG_FLASH_PAIRS
    ]
    low, high = math.floor(min(slowdowns)), math.ceil(max(slowdowns))
    sentence = f"about {low} to {high}% slower with flash attention than with stock attention"
    texts = {rel: _docfig_text(rel) for rel in _docfig_markdown_files()}
    texts[DOCFIG_EXAMPLE] = _docfig_example_docstring()
    uses = {}
    for rel, text in texts.items():
        flat = " ".join(text.split())
        count = flat.count(sentence)
        claims = len(DOCFIG_RANGE_CLAIM.findall(flat))
        assert claims == count, f"{rel}: a range other than {sentence!r}"
        if count:
            uses[rel] = count
    assert uses == DOCFIG_RANGE_USES


def _docfig_sentences(text: str) -> list[str]:
    return [
        sentence
        for block in _DOCFIG_BLOCK_BREAK.split(text)
        for sentence in _DOCFIG_SENTENCE_END.split(" ".join(block.split()))
        if sentence
    ]


def test_docfig_no_public_sentence_calls_0325_unverified() -> None:
    """Bug caught: README, CHANGELOG, ROADMAP or a docs page describing mlx 0.32.5 as
    unverified in a sentence of its own (the API names `UnverifiedMlxError` and
    `allow_unverified_mlx` are allowed)."""
    about_0325, unverified, offenders = 0, 0, []
    for rel in _docfig_markdown_files():
        text = _docfig_text(rel)
        for identifier in DOCFIG_ALLOWED_IDENTIFIERS:
            text = text.replace(identifier, "")
        for sentence in _docfig_sentences(text):
            has_version, has_word = "0.32.5" in sentence, "unverified" in sentence.lower()
            about_0325 += has_version
            unverified += has_word
            if has_version and has_word:
                offenders.append(f"{rel}: {sentence}")
    # The scan must reach both words, or a broken splitter would pass it.
    assert about_0325 > 0
    assert unverified > 0
    assert offenders == []
