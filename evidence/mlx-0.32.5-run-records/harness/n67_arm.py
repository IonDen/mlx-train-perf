"""One 0067 arm in one process: the bench worker in-process, plus a 2 GiB cache limit and a
50 ms active+cache memory sampler.

Usage (the driver builds these; see README.md):
  n67_arm.py --arm <id> --mlx <expected> --session-file <f> --out-dir <d>
             [--arms-file <tsv>] [--data <jsonl>] [--no-compile] [--allow-unverified-mlx]
  n67_arm.py --done-arms --session-file <f> --out-dir <d> [--arms-file <tsv>] [--data <jsonl>]
  n67_arm.py --env-report
  n67_arm.py --exec-in-new-group -- <command...>

Unverified mlx: an arm whose --mlx is in mlx_train_perf's VERIFIED_MLX_VERSIONS must not
pass --allow-unverified-mlx, and one outside it must (exit 2 otherwise, nothing written).
With the flag, `allow_unverified_mlx`, `verification_gate_bypassed: true` and
`verification_gate_method` are added to the params (so to the identity), and
`apply_unverified_shims` patches two names in this process only (never a file): the
verified-version set the gate reads (G1) and the "mlx-train-perf" version lookup
run_identity uses, which returns `src@<code_sha>` in a source run (G2). Both are restored
when the arm ends.
--env-report prints the env's mlx version, mlx_train_perf.__file__, code_sha and whether
the mlx-train-perf distribution metadata exists, plus the provenance `versions` and
`hardware` blocks and `provenance_errors` (no git call, no model).

Run mode, in order:
  1. Refuse (exit 2, nothing written) when `mx.__version__` differs from --mlx.
  2. Build the condition from the arm table row, with the same param keys as
     scripts/bench_train_step.py / scripts/bench_packed_training.py, plus `script_sha` (this
     file's bytes) and `compile`. The night session id comes from --session-file, so resume
     works through the identity (`result_is_fresh` semantics; a `refused` result also counts
     as finished).
  3. A finished artifact: print `[skip]` and exit 0. An unfinished one moves to
     `<out-dir>/../attempts/` (never deleted), so an artifact present after the worker means
     this process wrote it.
  4. Provenance: `<out-dir>/<id>.provenance.json` (an earlier one moves to attempts/) with
     the imported versions, the hardware, the repo commit, branch and dirty files,
     `started_at`, and the gate settings the chain ran under (`gate_bar_gib` from
     N67_GATE_BAR_GIB, `gate_load_max` from N67_GATE_LOAD_MAX; null when unset, never part
     of the condition identity), written before the worker starts; rewritten with `finished_at` when the
     arm ends (ok or error; on a watchdog abort the breach callback writes it after the
     aborted_* artifact and before its os._exit, see close_provenance_on_breach). A field
     that cannot be read is named under `errors`: the worker is not started, exit 78.
  5. `mx.set_cache_limit(2 GiB)`, start the sampler (writes `<id>.mem.json` every 5 s and
     at exit, tmp + rename), optionally swap `mlx.core.compile` for an identity function,
     then `mlx_train_perf.bench.worker.main(["--config", <cfg>])` in-process. The worker's
     guardrails, ceiling watchdog (exit 70 with an `aborted_*` artifact) and typed refusals
     are unchanged.
Exit: 0 ok / refused / skip; 4 refused_environment; 70 watchdog abort (the worker's own
os._exit); 2 wrong mlx version; 1 error (an `error` artifact is written); 78 provenance
incomplete (the record names the field; no worker, no artifact); 64 usage.

--done-arms prints the ids of finished arms (one per line) for the driver, computed in the
venv: a row whose --mlx differs from the installed one is matched with `mlx_version` set to
the row's version and `package_version` ignored (it is built per env); n67_arm.py re-checks
exactly in the arm's own env before running.

--exec-in-new-group puts the command in its own process group (zsh cannot `setopt monitor`
without a terminal) and execs it. Stdlib only at import time, so this mode is cheap.
"""
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ARMS_FILE = HERE / "n67_arms.tsv"
GIB = 1024**3
CACHE_LIMIT_BYTES = 2 * GIB
SAMPLE_S = 0.05
FLUSH_S = 5.0
COLUMNS = ("id", "tier", "enabled", "kind", "model", "mlx", "n", "attn", "ce", "gc",
           "compile", "pack", "steps", "eta_min", "cap", "floor", "gate")
ENV_KEYS = ("package_version",)

# The provenance boundary (tests replace these two names, never the stdlib modules).
_run_cmd = subprocess.run
_dist_version = importlib.metadata.version
# The sampler's and the breach path's clocks (tests replace these names too).
_monotonic = time.monotonic
_wall_time = time.time


@dataclass(frozen=True, slots=True, kw_only=True)
class Arm:
    id: str
    tier: str
    enabled: str
    kind: str
    model: str
    mlx: str
    n: int
    attn: str
    ce: str
    gc: bool
    compile: bool
    pack: str
    steps: int
    eta_min: float
    cap: str
    floor: int
    gate: str


def load_arms(path: Path) -> list[Arm]:
    arms: list[Arm] = []
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        if not raw.strip() or raw.startswith("#") or raw.startswith("id\t"):
            continue
        cols = raw.split("\t")
        if len(cols) != len(COLUMNS):
            raise ValueError(f"{path}:{lineno}: {len(cols)} columns, expected {len(COLUMNS)}")
        f = dict(zip(COLUMNS, cols, strict=True))
        if f["kind"] not in ("train_step", "packed_train") or f["attn"] not in ("stock", "flash") \
                or f["ce"] not in ("fused", "stock") or f["gc"] not in ("on", "off") \
                or f["compile"] not in ("yes", "no") \
                or f["enabled"] not in ("yes", "no", "h1-failed"):
            raise ValueError(f"{path}:{lineno}: bad value in {raw!r}")
        arms.append(Arm(
            id=f["id"], tier=f["tier"], enabled=f["enabled"], kind=f["kind"],
            model=f["model"], mlx=f["mlx"], n=int(f["n"]), attn=f["attn"], ce=f["ce"],
            gc=f["gc"] == "on", compile=f["compile"] == "yes", pack=f["pack"],
            steps=int(f["steps"]), eta_min=float(f["eta_min"]), cap=f["cap"],
            floor=int(f["floor"]), gate=f["gate"],
        ))
    return arms


FLOOR_MIN, FLOOR_MAX = 40, 80


def floor_for_eta(eta_min: float) -> int:
    """Battery start floor for an arm: min(80, max(40, ceil(1.1 x ETA + 15))) (heavy-runs
    machine.md; capped at 80 because Optimized Battery Charging holds the battery there on AC).
    Rounded to 6 places before the ceiling so float noise (1.1 x 50 = 55.000...01) cannot
    add a point."""
    return min(FLOOR_MAX, max(FLOOR_MIN, math.ceil(round(1.1 * eta_min + 15, 6))))


def find_arm(arms: Iterable[Arm], arm_id: str) -> Arm:
    for arm in arms:
        if arm.id == arm_id:
            return arm
    raise KeyError(arm_id)


def script_sha() -> str:
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()[:16]


def dataset_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_condition(arm: Arm, *, script_sha: str, data: str | None = None,
                    dataset_sha: str | None = None, no_compile: bool = False,
                    allow_unverified_mlx: bool = False) -> dict[str, Any]:
    """The worker config minus `session_id`/`out`. Param keys follow the bench builders.
    `allow_unverified_mlx` lands in params (so in the identity) only when set, leaving the
    verified arms' identities unchanged."""
    common: dict[str, object] = {"lora_rank": 8, "lora_layers": -1, "impl": "kernel",
                                 "learning_rate": 1e-5, "seed": 0}
    if arm.kind == "train_step":
        params: dict[str, object] = {
            "model": arm.model, "revision": None, "seq_len": arm.n, "batch": 1,
            "steps": arm.steps, **{k: common[k] for k in ("lora_rank", "lora_layers", "impl")},
            "stock": arm.ce == "stock", "learning_rate": common["learning_rate"],
            "seed": common["seed"], "compute_dtype": "bfloat16", "grad_checkpoint": arm.gc,
            "script_sha": script_sha,
        }
        attention = arm.attn
    else:
        params = {
            "model": arm.model, "revision": None, "data": data, "pack_len": arm.n, "batch": 1,
            "steps": arm.steps, "warmup": 2, "arm": arm.pack, **common,
            "compute_dtype": "bfloat16", "grad_checkpoint": arm.gc, "dataset_sha": dataset_sha,
            "script_sha": script_sha,
        }
        attention = "flash"  # the packed_train kind runs flash on both arms
    params["compile"] = arm.compile and not no_compile
    if allow_unverified_mlx:
        params["allow_unverified_mlx"] = True
        params["verification_gate_bypassed"] = True
        params["verification_gate_method"] = GATE_METHOD
    return {"kind": arm.kind, "params": params, "attention_impl": attention,
            "wall_budget_s": round(3 * arm.eta_min * 60, 3)}


def exit_code_for_status(status: str | None) -> int:
    if status in ("ok", "refused"):
        return 0
    if status == "refused_environment":
        return 4
    if status == "aborted_external_guard":
        return 75
    if status is not None and status.startswith("aborted_"):
        return 70
    return 1


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def artifact_done(path: Path, ident: dict[str, object], *,
                  ignore: Iterable[str] = ()) -> bool:
    """Finished = status ok or refused, identity equal (minus `ignore` keys)."""
    data = _read(path)
    if data is None or data.get("status") not in ("ok", "refused"):
        return False
    have = data.get("identity")
    if not isinstance(have, dict):
        return False
    skip = set(ignore)
    return {k: v for k, v in have.items() if k not in skip} == \
        {k: v for k, v in ident.items() if k not in skip}


def patch_compile(mx_mod: Any) -> dict[str, Any]:
    """Swap `mx_mod.compile` for an identity that also accepts mlx-lm's
    `partial(mx.compile, inputs=..., outputs=...)` form. Returns the call counter (with the
    original under `"real"` for `unpatch_compile`)."""
    calls: dict[str, Any] = {"n": 0, "real": mx_mod.compile}

    def identity_compile(fun: Callable[..., Any] | None = None, *_a: Any,
                         **_k: Any) -> Any:
        calls["n"] += 1
        if fun is None:
            return lambda f: f
        return fun

    mx_mod.compile = identity_compile
    return calls


def unpatch_compile(mx_mod: Any, calls: dict[str, Any]) -> None:
    mx_mod.compile = calls["real"]


class MemSampler:
    """Records max(active), max(active + cache), max(cache) and the latest sample (active
    and cache apart, with monotonic and wall time). Records only; mlx-guard's footprint
    limit is the brake."""

    def __init__(self, mx_api: Any, path: Path, *, extra: dict[str, object] | None = None,
                 interval_s: float = SAMPLE_S, flush_s: float = FLUSH_S) -> None:
        self.mx, self.path, self.extra = mx_api, path, dict(extra or {})
        self.interval_s, self.flush_s = interval_s, flush_s
        self.max_active = self.max_sum = self.max_cache = 0
        self.samples = 0
        self.latest: dict[str, Any] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def sample_once(self) -> dict[str, Any]:
        active = int(self.mx.get_active_memory())
        cache = int(self.mx.get_cache_memory())
        latest = {"active_bytes": active, "cache_bytes": cache,
                  "active_gb": round(active / GIB, 4), "cache_gb": round(cache / GIB, 4),
                  "active_plus_cache_gb": round((active + cache) / GIB, 4),
                  "monotonic_s": _monotonic(), "wall_time_s": _wall_time()}
        with self._lock:
            self.max_active = max(self.max_active, active)
            self.max_cache = max(self.max_cache, cache)
            self.max_sum = max(self.max_sum, active + cache)
            self.samples += 1
            self.latest = latest
        return dict(latest)

    def note(self, key: str, value: object) -> None:
        """Adds one field to what write() records (under the lock the writer holds)."""
        with self._lock:
            self.extra[key] = value

    def write(self, *, tmp_tag: str = "") -> None:
        """tmp + rename; `tmp_tag` ends the tmp name, as in write_json (the breach path
        writes while this sampler's own thread may be writing)."""
        with self._lock:
            payload = {
                "max_active_gb": round(self.max_active / GIB, 4),
                "max_active_plus_cache_gb": round(self.max_sum / GIB, 4),
                "max_cache_gb": round(self.max_cache / GIB, 4),
                "samples": self.samples, "interval_s": self.interval_s,
                "latest_sample": self.latest,
                "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **self.extra,
            }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.tmp.{os.getpid()}{tmp_tag}")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.rename(self.path)

    def _loop(self) -> None:
        last = time.monotonic()
        while not self._stop.wait(self.interval_s):
            try:
                self.sample_once()
                if time.monotonic() - last >= self.flush_s:
                    self.write()
                    last = time.monotonic()
            except Exception:  # noqa: BLE001 -- a recorder must never kill the arm
                continue

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="n67-mem", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        try:
            self.sample_once()
        except Exception:  # noqa: BLE001
            pass
        self.write()


# ---------------------------------------------------------------------------------- CLI

def _opt(argv: list[str], name: str, default: str | None = None) -> str | None:
    if name in argv:
        i = argv.index(name)
        if i + 1 >= len(argv):
            raise SystemExit(64)
        return argv[i + 1]
    return default


def _data_path(argv: list[str], session_file: Path) -> Path:
    return Path(_opt(argv, "--data") or session_file.parent / "synth_256_2048.jsonl")


def _condition_for(arm: Arm, data: Path, *, no_compile: bool = False,
                   allow_unverified_mlx: bool = False) -> dict[str, Any]:
    if arm.kind == "packed_train":
        return build_condition(arm, script_sha=script_sha(), data=str(data),
                               dataset_sha=dataset_sha(data), no_compile=no_compile,
                               allow_unverified_mlx=allow_unverified_mlx)
    return build_condition(arm, script_sha=script_sha(), no_compile=no_compile,
                           allow_unverified_mlx=allow_unverified_mlx)


def verified_mlx_versions() -> frozenset[str]:
    """The kernel-verified mlx versions of the mlx_train_perf on sys.path (read, not set)."""
    from mlx_train_perf._compat import VERIFIED_MLX_VERSIONS  # noqa: PLC0415
    return frozenset(VERIFIED_MLX_VERSIONS)


GATE_METHOD = "_compat.VERIFIED_MLX_VERSIONS += <arm mlx> (in-process, this arm only)"


def apply_unverified_shims(mlx_version: str) -> tuple[Callable[[], None], dict[str, object]]:
    """In-process measurement shims for an arm on an unverified mlx (0.32.4); never a file
    write. The worker exposes no `allow_unverified_mlx` and run_identity has no
    PackageNotFoundError guard, so:

    G1: `mlx_train_perf._compat.VERIFIED_MLX_VERSIONS` gains `mlx_version`. Both gate call
        sites (`core/loss.py` resolve_impl, `attention/api.py`'s hard-coded
        `allow_unverified=False`) call the one `_compat.check_mlx_verified`, which reads that
        module global at call time, so both are reached.
    G2: `mlx_train_perf.bench.artifacts.version` is wrapped: for "mlx-train-perf" without
        distribution metadata (the PYTHONPATH env) it returns `src@<code_sha>`; every other
        lookup passes through.

    Returns (restore, record): restore puts both names back."""
    from importlib.metadata import PackageNotFoundError  # noqa: PLC0415

    from mlx_train_perf import _compat  # noqa: PLC0415
    from mlx_train_perf.bench import artifacts  # noqa: PLC0415

    saved_verified = _compat.VERIFIED_MLX_VERSIONS
    saved_version = artifacts.version
    try:
        saved_version("mlx-train-perf")
        source_run = False
    except PackageNotFoundError:
        source_run = True

    def source_tree_version(name: str) -> str:
        if name == "mlx-train-perf":
            try:
                return str(saved_version(name))
            except PackageNotFoundError:
                return f"src@{artifacts._code_sha(artifacts.CODE_SHA_DEPS)}"
        return str(saved_version(name))

    _compat.VERIFIED_MLX_VERSIONS = frozenset(saved_verified | {mlx_version})
    artifacts.version = source_tree_version  # type: ignore[assignment]

    def restore() -> None:
        _compat.VERIFIED_MLX_VERSIONS = saved_verified
        artifacts.version = saved_version

    return restore, {"verification_gate_bypassed": True,
                     "verification_gate_method": GATE_METHOD, "source_run": source_run}


def env_report() -> dict[str, object]:
    """What an env resolves: mlx, the mlx_train_perf source file, code_sha over the measured
    files, and whether the mlx-train-perf distribution metadata exists (run_identity needs it)."""
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    import mlx.core as mx  # noqa: PLC0415
    import mlx_train_perf  # noqa: PLC0415
    from mlx_train_perf.bench.artifacts import CODE_SHA_DEPS, _code_sha  # noqa: PLC0415
    try:
        meta: str | None = version("mlx-train-perf")
    except PackageNotFoundError:
        meta = None
    errors: dict[str, str] = {}
    return {
        "python": sys.version.split()[0], "mlx_version": str(mx.__version__),
        "mlx_train_perf_file": str(Path(str(mlx_train_perf.__file__)).resolve()),
        "code_sha": _code_sha(CODE_SHA_DEPS), "package_metadata_version": meta,
        "verified_mlx_versions": sorted(verified_mlx_versions()),
        "versions": provenance_versions(mx, errors), "hardware": provenance_hardware(errors),
        "provenance_errors": errors,
    }


PROVENANCE_DISTS = ("mlx", "mlx-metal", "mlx-lm", "transformers", "mlx-guard")
PROVENANCE_TIMEOUT_S = 10.0
# EX_CONFIG. n67_night.sh stops the night on any arm code other than 0 and 4.
PROVENANCE_INCOMPLETE_EXIT = 78


class ProvenanceError(Exception):
    """A provenance field could not be read; the message names the command and its failure."""


def _now() -> str:
    """Local time, ISO 8601 with its UTC offset."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _cmd_out(argv: list[str]) -> str:
    """stdout of one read-only command: an argument list, no shell, a short timeout."""
    try:
        proc = _run_cmd(argv, capture_output=True, text=True, timeout=PROVENANCE_TIMEOUT_S,
                        check=False, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProvenanceError(f"`{' '.join(argv)}`: {type(exc).__name__}: {exc}") from exc
    if proc.returncode != 0:
        raise ProvenanceError(f"`{' '.join(argv)}` exited {proc.returncode}: "
                              f"{str(proc.stderr).strip()[:300]}")
    return str(proc.stdout)


def _one_line(argv: list[str]) -> str:
    out = _cmd_out(argv).strip()
    if not out:
        raise ProvenanceError(f"`{' '.join(argv)}` printed nothing")
    return out


def _read_field(errors: dict[str, str], name: str, read: Callable[[], Any]) -> Any:
    try:
        return read()
    except (ProvenanceError, importlib.metadata.PackageNotFoundError, ValueError) as exc:
        errors[name] = f"{type(exc).__name__}: {exc}"
        return None


def provenance_versions(mx_api: Any, errors: dict[str, str]) -> dict[str, object]:
    """Installed distribution versions, the python, and the mlx this process imported.
    mlx-train-perf without metadata is a source run (PYTHONPATH env): null, not an error."""
    versions: dict[str, object] = {
        name: _read_field(errors, f"versions.{name}", lambda n=name: str(_dist_version(n)))
        for name in PROVENANCE_DISTS}
    try:
        versions["mlx-train-perf"] = str(_dist_version("mlx-train-perf"))
    except importlib.metadata.PackageNotFoundError:
        versions["mlx-train-perf"] = None
    versions["python"] = platform.python_version()
    versions["mlx_imported"] = str(mx_api.__version__)
    return versions


def provenance_hardware(errors: dict[str, str]) -> dict[str, object]:
    reads: dict[str, Callable[[], object]] = {
        "hw_model": lambda: _one_line(["sysctl", "-n", "hw.model"]),
        "cpu_brand": lambda: _one_line(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memsize_bytes": lambda: int(_one_line(["sysctl", "-n", "hw.memsize"])),
        "macos_product_version": lambda: _one_line(["sw_vers", "-productVersion"]),
        "macos_build_version": lambda: _one_line(["sw_vers", "-buildVersion"]),
    }
    return {k: _read_field(errors, f"hardware.{k}", read) for k, read in reads.items()}


def provenance_repo(repo: Path, code_sha: str, errors: dict[str, str]) -> dict[str, object]:
    """Commit, branch and working-tree state of the imported tree, by read-only git.
    `dirty_files` are `git status --porcelain` lines, tracked and untracked (every file)."""
    git = ["git", "--no-optional-locks", "-C", str(repo)]

    def status_lines() -> list[str]:
        out = _cmd_out([*git, "status", "--porcelain", "--untracked-files=all"])
        return [line for line in out.splitlines() if line]

    dirty_files = _read_field(errors, "repo.dirty_files", status_lines)
    return {
        "path": str(repo),
        "commit": _read_field(errors, "repo.commit",
                              lambda: _one_line([*git, "rev-parse", "HEAD"])),
        "branch": _read_field(errors, "repo.branch",
                              lambda: _one_line([*git, "rev-parse", "--abbrev-ref", "HEAD"])),
        "dirty": None if dirty_files is None else bool(dirty_files),
        "dirty_files": dirty_files,
        "code_sha": code_sha,
    }


def provenance_gate(name: str, errors: dict[str, str]) -> float | None:
    """A gate setting the chain exported (N67_<NAME>): its float, or None when unset."""
    raw = os.environ.get(f"N67_{name.upper()}")
    if raw is None:
        return None
    return _read_field(errors, name, lambda: float(raw.strip() or "empty"))


def provenance(*, mx_api: Any, mtp_file: Path, code_sha: str) -> dict[str, Any]:
    """What a publishable number needs: versions, hardware, the repo commit and dirty state,
    and `started_at`. `errors` maps each field that could not be read to why (the arm does not
    start the worker unless it is empty). The repo is three parents up from
    `src/mlx_train_perf/__init__.py` of the mlx_train_perf this process imported."""
    errors: dict[str, str] = {}
    started_at = _now()
    return {
        "versions": provenance_versions(mx_api, errors),
        "hardware": provenance_hardware(errors),
        "repo": provenance_repo(mtp_file.resolve().parents[2], code_sha, errors),
        "started_at": started_at,
        "gate_bar_gib": provenance_gate("gate_bar_gib", errors),
        "gate_load_max": provenance_gate("gate_load_max", errors),
        "errors": errors,
    }


def write_json(path: Path, payload: dict[str, Any], *, tmp_tag: str = "") -> None:
    """tmp + rename, like the sampler's mem.json. `tmp_tag` ends the tmp name
    (<name>.tmp.<pid><tag>), so a second writer in this process never shares the tmp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}{tmp_tag}")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.rename(path)


def _identity(cond: dict[str, Any], session_id: str) -> dict[str, object]:
    from mlx_train_perf.bench.artifacts import condition_identity  # noqa: PLC0415
    return condition_identity(kind=cond["kind"], session_id=session_id,
                              params=cond["params"], attention_impl=cond["attention_impl"])


def done_arms(arms: list[Arm], *, session_id: str, out_dir: Path, data: Path,
              installed_mlx: str) -> list[str]:
    done: list[str] = []
    for arm in arms:
        try:
            cond = _condition_for(arm, data, allow_unverified_mlx=arm.mlx != installed_mlx)
        except OSError:
            continue  # a packed arm without its dataset cannot be finished
        ident = _identity(cond, session_id)
        ignore: tuple[str, ...] = ()
        if arm.mlx != installed_mlx:
            ident = {**ident, "mlx_version": arm.mlx}
            ignore = ENV_KEYS
        if artifact_done(out_dir / f"{arm.id}.json", ident, ignore=ignore):
            done.append(arm.id)
    return done


def _archive(path: Path, attempts: Path) -> None:
    if path.exists():
        attempts.mkdir(parents=True, exist_ok=True)
        path.rename(attempts / f"{path.name}.{time.strftime('%Y%m%dT%H%M%S')}.{os.getpid()}")


def _exec_in_new_group(cmd: list[str]) -> int:
    if not cmd:
        return 64
    os.setpgid(0, 0)
    os.execvp(cmd[0], cmd)
    return 127  # not reached


def main(argv: list[str] | None = None, *, worker_main: Callable[[list[str]], int] | None = None,
         mx_api: Any = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--exec-in-new-group"]:
        rest = argv[1:]
        return _exec_in_new_group(rest[1:] if rest[:1] == ["--"] else rest)
    if argv[:1] == ["--env-report"]:
        print(json.dumps(env_report(), indent=2))
        return 0
    session_opt, out_opt = _opt(argv, "--session-file"), _opt(argv, "--out-dir")
    if session_opt is None or out_opt is None:
        print("usage: see the module docstring", file=sys.stderr)
        return 64
    session_file, out_dir = Path(session_opt), Path(out_opt)
    arms = load_arms(Path(_opt(argv, "--arms-file") or ARMS_FILE))
    data = _data_path(argv, session_file)

    if argv[:1] == ["--done-arms"]:
        if not session_file.exists():
            return 0
        import mlx.core as mx  # noqa: PLC0415
        for arm_id in done_arms(arms, session_id=session_file.read_text().strip(),
                                out_dir=out_dir, data=data, installed_mlx=str(mx.__version__)):
            print(arm_id)
        return 0

    arm_id, expected = _opt(argv, "--arm"), _opt(argv, "--mlx")
    if arm_id is None or expected is None:
        print("usage: --arm and --mlx are required", file=sys.stderr)
        return 64
    try:
        arm = find_arm(arms, arm_id)
    except KeyError:
        print(f"[arm] unknown arm {arm_id!r}", file=sys.stderr)
        return 64

    if mx_api is None:
        import mlx.core as mx_api  # noqa: PLC0415
    actual = str(mx_api.__version__)
    if actual != expected:
        print(f"[arm] {arm_id}: mlx {actual} is installed, the arm expects {expected}; "
              "refusing, nothing written")
        return 2
    if arm.mlx != expected:
        print(f"[arm] {arm_id}: --mlx {expected} disagrees with the table's {arm.mlx}")
        return 64
    allow_unverified = "--allow-unverified-mlx" in argv
    verified = expected in verified_mlx_versions()
    if verified and allow_unverified:
        print(f"[arm] {arm_id}: mlx {expected} is kernel-verified; refusing "
              "--allow-unverified-mlx on a verified arm, nothing written")
        return 2
    if not verified and not allow_unverified:
        print(f"[arm] {arm_id}: mlx {expected} is not kernel-verified "
              f"({sorted(verified_mlx_versions())}); this arm needs --allow-unverified-mlx, "
              "nothing written")
        return 2
    if not session_file.exists():
        print(f"[arm] {arm_id}: no session file {session_file}", file=sys.stderr)
        return 1
    restore: Callable[[], None] | None = None
    shim: dict[str, object] = {}
    if allow_unverified:
        # Before the identity is built and before the worker is imported: explicit, this
        # process only, recorded in the identity and in mem.json, undone on every exit path.
        restore, shim = apply_unverified_shims(expected)
        print(f"[arm] {arm_id}: mlx {expected} is unverified: verification gate bypassed "
              f"in-process for measurement ({GATE_METHOD}); source run: {shim['source_run']}")
    try:
        return _run_arm(arm, argv, session_file=session_file, out_dir=out_dir, data=data,
                        allow_unverified=allow_unverified, shim=shim, worker_main=worker_main,
                        mx_api=mx_api)
    finally:
        if restore is not None:
            restore()


def _record_provenance(arm_id: str, path: Path, *, mx_api: Any, mtp_file: Path,
                       code_sha: str) -> dict[str, Any]:
    """Write the arm's provenance record before the worker starts, so a crash (or the
    watchdog's os._exit, which skips the end-of-arm rewrite) still leaves it. An incomplete
    one is closed with finished_at and announced; the caller then does not start the worker."""
    prov = provenance(mx_api=mx_api, mtp_file=mtp_file, code_sha=code_sha)
    write_json(path, prov)
    if prov["errors"]:
        prov["finished_at"] = _now()
        write_json(path, prov)
        print(f"[arm] {arm_id}: provenance incomplete: {', '.join(prov['errors'])}; the "
              f"worker was not started (see {path})")
    return prov


BREACH_FACTORY = "make_watchdog_on_breach"  # the name the workers build on_breach with


def _seen_at_breach(reason: str, details: dict[str, object],
                    sampler: MemSampler | None) -> dict[str, Any]:
    """At the moment the breach fires: the watchdog's reading with the time it was seen,
    then one final sampler sample (its own try: a failed read keeps the watchdog part)."""
    observed = details.get("active_bytes")
    elapsed = details.get("elapsed_s")
    seen: dict[str, Any] = {"watchdog": {
        "reason": reason, "observed_bytes": observed,
        "observed_gb": round(observed / GIB, 4) if isinstance(observed, int) else None,
        "elapsed_s": round(elapsed, 3) if isinstance(elapsed, int | float) else None,
        "seen_monotonic_s": _monotonic(), "seen_wall_time_s": _wall_time()}}
    context = details.get("breach_context")
    if isinstance(context, dict):
        seen["context"] = context
    if sampler is not None:
        try:
            seen["sample"] = sampler.sample_once()
        except Exception as exc:  # noqa: BLE001 -- the abort must happen regardless
            print(f"[arm] no final memory sample on abort: {exc!r}", file=sys.stderr,
                  flush=True)
            seen["sample"] = sampler.latest
    return seen


def _write_breach_evidence(out: Path, seen: dict[str, Any],
                           sampler: MemSampler | None) -> None:
    """The sampler's mem.json with the watchdog's reading beside its latest sample, and
    <id>.breach.json: the worker's breach_context (n87: active and cache apart, the
    previous reading, the ceiling source), the watchdog's reading, the sampler's latest
    sample and the time of this write. Each write announces its own failure."""
    if sampler is not None:
        try:
            sampler.note("breach", seen.get("watchdog"))
            sampler.write(tmp_tag=".breach")
        except Exception as exc:  # noqa: BLE001 -- the exit must happen regardless
            print(f"[arm] mem.json not written on abort: {exc!r}", file=sys.stderr, flush=True)
    try:
        record = {"arm": out.stem, **seen.get("context", {}),
                  "watchdog": seen.get("watchdog"),
                  "mem_sampler_latest": seen.get("sample"),
                  "time_time": _wall_time(), "time_monotonic": _monotonic()}
        write_json(out.with_name(f"{out.stem}.breach.json"), record, tmp_tag=".breach")
    except Exception as exc:  # noqa: BLE001 -- the exit must happen regardless
        print(f"[arm] breach record not written on abort: {exc!r}", file=sys.stderr,
              flush=True)


def finish_provenance_on_breach(factory: Callable[..., Any], prov: dict[str, Any],
                                path: Path, *,
                                sampler: MemSampler | None = None) -> Callable[..., Any]:
    """The worker's breach-callback factory, wrapped. When the breach fires, the watchdog's
    reading and one final sample of `sampler` are taken first; the callback then still
    writes the aborted_* artifact, then closes this arm's provenance (`finished_at`, every
    other field kept; write_json's tmp + rename under its own `.breach` tmp name, so a hard
    exit never leaves half a JSON and the close never shares a tmp file with the end-of-arm
    write), writes the sampler's mem.json and <id>.breach.json (see _write_breach_evidence)
    and only then calls the exit. A failed step is announced and the exit still happens."""
    def wrapped(out: Path, identity: dict[str, object], ceiling_bytes: int, *,
                exit_fn: Callable[[int], object] = os._exit,
                exit_code: int = 70) -> Callable[[str, dict[str, object]], None]:
        seen: dict[str, Any] = {}

        def close_then_exit(code: int) -> object:
            try:
                prov["finished_at"] = _now()
                write_json(path, prov, tmp_tag=".breach")
            except Exception as exc:  # noqa: BLE001 -- the exit must happen regardless
                print(f"[arm] provenance not closed on abort: {exc!r}", file=sys.stderr,
                      flush=True)
            _write_breach_evidence(out, seen, sampler)
            return exit_fn(code)
        inner: Callable[[str, dict[str, object]], None] = factory(
            out, identity, ceiling_bytes, exit_fn=close_then_exit, exit_code=exit_code)

        def on_breach(reason: str, details: dict[str, object]) -> None:
            try:
                seen.update(_seen_at_breach(reason, details, sampler))
            except Exception as exc:  # noqa: BLE001 -- the abort must happen regardless
                print(f"[arm] breach reading not kept: {exc!r}", file=sys.stderr, flush=True)
            inner(reason, details)
        return on_breach
    return wrapped


@contextmanager
def close_provenance_on_breach(worker_main: object, prov: dict[str, Any],
                               path: Path, *,
                               sampler: MemSampler | None = None) -> Iterator[bool]:
    """While the worker runs, its module's `make_watchdog_on_breach` (looked up as a global
    when the worker builds on_breach) is the wrapped one above; restored afterwards.
    Yields False when the worker's module has no such global (nothing is wrapped)."""
    space = getattr(worker_main, "__globals__", None)
    factory = None if space is None else space.get(BREACH_FACTORY)
    if space is None or factory is None:
        print("[arm] the worker builds no breach callback by name; a watchdog abort will "
              "leave finished_at unset", file=sys.stderr)
        yield False
        return
    space[BREACH_FACTORY] = finish_provenance_on_breach(factory, prov, path, sampler=sampler)
    try:
        yield True
    finally:
        space[BREACH_FACTORY] = factory


def _run_arm(arm: Arm, argv: list[str], *, session_file: Path, out_dir: Path, data: Path,
             allow_unverified: bool, shim: dict[str, object],
             worker_main: Callable[[list[str]], int] | None, mx_api: Any) -> int:
    session_id = session_file.read_text().strip()
    cond = _condition_for(arm, data, no_compile="--no-compile" in argv,
                          allow_unverified_mlx=allow_unverified)
    ident = _identity(cond, session_id)
    out = out_dir / f"{arm.id}.json"
    if artifact_done(out, ident):
        print(f"[skip] {arm.id}: finished artifact for this session and code")
        return 0
    attempts = out_dir.parent / "attempts"
    _archive(out, attempts)
    _archive(out_dir / f"{arm.id}.mem.json", attempts)
    _archive(out_dir / f"{arm.id}.breach.json", attempts)
    prov_path = out_dir / f"{arm.id}.provenance.json"
    _archive(prov_path, attempts)
    out_dir.mkdir(parents=True, exist_ok=True)

    import mlx_train_perf  # noqa: PLC0415 -- record which source tree this arm imported
    prov = _record_provenance(arm.id, prov_path, mx_api=mx_api,
                              mtp_file=Path(str(mlx_train_perf.__file__)),
                              code_sha=str(ident.get("code_sha")))
    if prov["errors"]:
        return PROVENANCE_INCOMPLETE_EXIT

    if worker_main is None:
        from mlx_train_perf.bench.worker import main as worker_main  # noqa: PLC0415
    config = {**cond, "session_id": session_id, "out": str(out)}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fh:
        json.dump(config, fh)
        config_path = Path(fh.name)

    calls: dict[str, Any] | None = None
    prev_limit = mx_api.set_cache_limit(CACHE_LIMIT_BYTES)
    sampler = MemSampler(mx_api, out_dir / f"{arm.id}.mem.json", extra={
        "arm": arm.id, "cache_limit_gb": CACHE_LIMIT_BYTES / GIB,
        "cache_limit_before_gb": round(int(prev_limit) / GIB, 4),
        "compile": cond["params"]["compile"],
        "allow_unverified_mlx": allow_unverified,
        "verification_gate_bypassed": bool(shim.get("verification_gate_bypassed", False)),
        "source_run": bool(shim.get("source_run", False)),
        "package_version": ident.get("package_version"),
        "mlx_train_perf_file": str(Path(str(mlx_train_perf.__file__)).resolve()),
        "code_sha": ident.get("code_sha"), "provenance": dict(prov)})
    sampler.start()
    try:
        if not cond["params"]["compile"]:
            calls = patch_compile(mx_api)
        try:
            with close_provenance_on_breach(worker_main, prov, prov_path, sampler=sampler):
                worker_main(["--config", str(config_path)])
        except Exception as exc:  # noqa: BLE001 -- recorded as this arm's result
            from mlx_train_perf.bench.artifacts import write_result  # noqa: PLC0415
            write_result(out, ident, "error", error_type=type(exc).__name__,
                         error_msg=traceback.format_exc()[-4000:])
            print(f"[arm] {arm.id}: worker raised {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        finally:
            if calls is not None:
                unpatch_compile(mx_api, calls)
                sampler.extra["compile_patched_calls"] = calls["n"]
            # Whether train() reset the cache limit: the previous value comes back here.
            sampler.extra["cache_limit_after_gb"] = round(
                int(mx_api.set_cache_limit(CACHE_LIMIT_BYTES)) / GIB, 4)
    finally:
        prov["finished_at"] = _now()
        write_json(prov_path, prov)
        sampler.extra["provenance"] = dict(prov)
        sampler.stop()
        config_path.unlink(missing_ok=True)

    data_out = _read(out)
    if data_out is None:
        from mlx_train_perf.bench.artifacts import write_result  # noqa: PLC0415
        write_result(out, ident, "error", error_type="WorkerExitedWithoutArtifact",
                     error_msg="worker returned without writing an artifact")
        return 1
    status = data_out.get("status")
    code = exit_code_for_status(status if isinstance(status, str) else None)
    print(f"[arm] {arm.id}: status {status} -> exit {code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
