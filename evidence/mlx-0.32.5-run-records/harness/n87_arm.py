"""One 0087 arm in one process: the 0067 arm process (provenance, 2 GiB cache limit, 50 ms
active+cache sampler, unverified-mlx shims, launcher) around the 0087 worker.

Usage (n67_night.sh builds these through N67_ARM; see the plan, section 8):
  n87_arm.py --arm <id> --mlx <expected> --session-file <f> --out-dir <d>
             [--arms-file <tsv>] [--data <jsonl>] [--allow-unverified-mlx]
  n87_arm.py --done-arms --session-file <f> --out-dir <d> [--arms-file <tsv>] [--data <jsonl>]
  n87_arm.py --resolve-arm <id> [--arms-file <tsv>]   (the parsed row as JSON; exit 64 unknown)
  n87_arm.py --env-report
  n87_arm.py --exec-in-new-group -- <command...>
The arm table is --arms-file (n67_night.sh passes its table to every arm), else $N67_ARMS
(the table the driver runs; the dry run's --resolve-arm uses it), else n87_arms.tsv. An id
not in that table is exit 64.

Everything except the arm table, the condition and the resume rule is imported from
$N/n67_arm.py, loaded by path and never written (no bytecode either): its bytes are part of
every 0067 identity.

Own pieces:
- load_arms: 0067's 17 columns; kinds a_unpacked | a_fit | b_dense | c_segment; `pack` is
  the batch size (an int) or `best`; `n` is mlx-lm's max_seq_length for (a), the pack
  length for (b)/(c).
- build_condition: the worker config minus session_id/out (params per plan section 5).
- resolve_best_batch: a-best's batch = the largest a_fit probe with status ok and sampler
  max_active_plus_cache_gb + 1 <= 23 (plan section 2).
- done_arms: 0067's rule (ok/refused, identity equal, venv-version adjustment) plus any
  aborted_* artifact for the identity, plus every id in <out-dir>/../aborted_arms (the
  wrapper's ledger of guard kills, which leave no artifact).
- Run mode: 0067's run path with worker_main = n87_worker.main (imported only when an arm
  runs); data defaults to <session-file dir>/alpaca_qwen3.jsonl, and a data file whose
  sha256 does not start with DATA_SHA16 (or no file) is exit 78 before the worker. a-best
  with no fitting probe gets a `refused` record (reason no_fitting_probe) and exit 0, so
  the night goes on; the worker is not started. DATA_SHA16 comes from n87_data.
"""
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import tempfile
import traceback
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
N67_DIR = HERE.parent / "2026-10-25-mlx-train-perf-0067-sunday-night"
N67_FILE = N67_DIR / "n67_arm.py"


def _load_n67() -> ModuleType:
    """$N/n67_arm.py by path, with bytecode writes off so nothing lands in $N."""
    have = sys.modules.get("n67_arm")
    if have is not None and Path(str(have.__file__)).resolve() == N67_FILE.resolve():
        return have
    spec = importlib.util.spec_from_file_location("n67_arm", N67_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {N67_FILE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["n67_arm"] = module
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


n67 = _load_n67()
provenance = n67.provenance
_record_provenance = n67._record_provenance
MemSampler = n67.MemSampler
apply_unverified_shims = n67.apply_unverified_shims
verified_mlx_versions = n67.verified_mlx_versions
artifact_done = n67.artifact_done
write_json = n67.write_json
_archive = n67._archive
floor_for_eta = n67.floor_for_eta
env_report = n67.env_report
_exec_in_new_group = n67._exec_in_new_group
exit_code_for_status = n67.exit_code_for_status
PROVENANCE_INCOMPLETE_EXIT = n67.PROVENANCE_INCOMPLETE_EXIT
CACHE_LIMIT_BYTES = n67.CACHE_LIMIT_BYTES
GIB = n67.GIB

if str(HERE) not in sys.path:  # -I runs (and imports from elsewhere) still find n87_data
    sys.path.insert(0, str(HERE))
# The one source of the pinned data sha; bytecode off so no __pycache__ lands in the run folder.
_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
try:
    from n87_const import DATA_SHA16
finally:
    sys.dont_write_bytecode = _bytecode

ARMS_FILE = HERE / "n87_arms.tsv"
ARMS_ENV = "N67_ARMS"  # the table the driver runs; _arm_cmd also passes it as --arms-file
DATA_NAME = "alpaca_qwen3.jsonl"
DATA_SHA_EXIT = 78
NO_FIT_REASON = "no_fitting_probe"
LEDGER_NAME = "aborted_arms"
# Plan section 5: script_sha = sha256 over these files' bytes, in this order (16 hex).
SCRIPT_FILES: tuple[Path, ...] = (HERE / "n87_arm.py", HERE / "n87_worker.py",
                                  HERE / "n87_model.py", HERE / "n87_data.py", N67_FILE)
COLUMNS = n67.COLUMNS
KIND_ATTN = {"a_unpacked": "stock", "a_fit": "stock", "b_dense": "stock", "c_segment": "flash"}
KIND_ATTENTION = {"a_unpacked": "stock", "a_fit": "stock", "b_dense": "stock_dense_mask",
                  "c_segment": "flash_packed"}
BEST_FIT_GB = 23.0  # heavy-runs fit rule: sampler active+cache + 1 GiB at most this
BEST_FIT_MARGIN_GB = 1.0
MIN_WARM = 2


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
    pack: int | str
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
        if f["kind"] not in KIND_ATTN or f["attn"] != KIND_ATTN[f["kind"]] \
                or f["ce"] not in ("fused", "stock") or f["gc"] not in ("on", "off") \
                or f["compile"] not in ("yes", "no") or f["enabled"] not in ("yes", "no") \
                or not (f["pack"] == "best" or f["pack"].isdigit()):
            raise ValueError(f"{path}:{lineno}: bad value in {raw!r}")
        arms.append(Arm(
            id=f["id"], tier=f["tier"], enabled=f["enabled"], kind=f["kind"],
            model=f["model"], mlx=f["mlx"], n=int(f["n"]), attn=f["attn"], ce=f["ce"],
            gc=f["gc"] == "on", compile=f["compile"] == "yes",
            pack="best" if f["pack"] == "best" else int(f["pack"]),
            steps=int(f["steps"]), eta_min=float(f["eta_min"]), cap=f["cap"],
            floor=int(f["floor"]), gate=f["gate"],
        ))
    return arms


def arms_table(argv: list[str], environ: Mapping[str, str] = os.environ) -> Path:
    """--arms-file, else $N67_ARMS (the table the driver runs), else n87_arms.tsv."""
    return Path(n67._opt(argv, "--arms-file") or environ.get(ARMS_ENV) or ARMS_FILE)


def script_sha() -> str:
    h = hashlib.sha256()
    for path in SCRIPT_FILES:
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def build_condition(arm: Arm, *, data: str, data_sha16: str, script_sha: str,
                    batch_resolved: int | None,
                    allow_unverified_mlx: bool = False) -> dict[str, Any]:
    """The worker config minus `session_id`/`out`. The loss and the compute dtype follow the
    `ce` column (plan section 1): stock = mlx-lm's default_loss in the checkpoint's own
    dtype; fused = the library's linear_cross_entropy kernel in bfloat16.
    `batch_resolved=None` is a-best with no fitting probe: that condition only ever gets a
    `refused` record, never a worker."""
    fused = arm.ce == "fused"
    packed = arm.kind in ("b_dense", "c_segment")
    kernels = (["fused_ce"] if fused else []) + (["packed_flash"] if arm.kind == "c_segment"
                                                 else [])
    params: dict[str, object] = {
        "model": arm.model, "revision": None, "data": data, "dataset_sha": data_sha16,
        "batch": batch_resolved, "batch_resolved": batch_resolved, "pack": arm.pack,
        "max_seq_length": None if packed else arm.n, "pack_len": arm.n if packed else None,
        "steps": arm.steps, "min_warm": MIN_WARM,
        "lora_rank": 8, "lora_layers": -1, "lora_scale": 20.0, "lora_dropout": 0.0,
        "learning_rate": 1e-5, "seed": 0,
        "compute_dtype": "bfloat16" if fused else None,
        "loss": "linear_cross_entropy/kernel" if fused else "default_loss",
        "impl": "kernel" if fused else None,
        "attention": KIND_ATTENTION[arm.kind], "library_kernels": kernels,
        "grad_checkpoint": arm.gc, "compile": arm.compile,
        "cache_limit_gb": CACHE_LIMIT_BYTES // GIB, "script_sha": script_sha,
    }
    if allow_unverified_mlx:
        params["allow_unverified_mlx"] = True
        params["verification_gate_bypassed"] = True
        params["verification_gate_method"] = n67.GATE_METHOD
    return {"kind": arm.kind, "params": params, "attention_impl": arm.attn,
            "wall_budget_s": round(3 * arm.eta_min * 60, 3)}


def resolve_best_batch(arms_dir: Path, probe_ids: list[str]) -> int | None:
    """The largest probe batch with status ok whose sampler max_active_plus_cache_gb + 1 GiB
    is at most 23 GiB; None when no probe qualifies. The batch is the probe record's
    identity `batch_resolved`."""
    best: int | None = None
    for probe in probe_ids:
        art = n67._read(arms_dir / f"{probe}.json")
        mem = n67._read(arms_dir / f"{probe}.mem.json")
        if art is None or mem is None or art.get("status") != "ok":
            continue
        ident = art.get("identity")
        batch = ident.get("batch_resolved") if isinstance(ident, dict) else None
        peak = mem.get("max_active_plus_cache_gb")
        if not isinstance(batch, int) or not isinstance(peak, (int, float)):
            continue
        if peak + BEST_FIT_MARGIN_GB <= BEST_FIT_GB and (best is None or batch > best):
            best = batch
    return best


def _batch_for(arm: Arm, arms: Iterable[Arm], out_dir: Path) -> int | None:
    if isinstance(arm.pack, int):
        return arm.pack
    return resolve_best_batch(out_dir, [a.id for a in arms if a.kind == "a_fit"])


def _ledger(out_dir: Path) -> set[str]:
    try:
        text = (out_dir.parent / LEDGER_NAME).read_text()
    except OSError:
        return set()
    return {line.strip() for line in text.splitlines() if line.strip()}


def _aborted_for(path: Path, ident: dict[str, object], *, ignore: Iterable[str] = ()) -> bool:
    data = n67._read(path)
    status = None if data is None else data.get("status")
    if not isinstance(status, str) or not status.startswith("aborted_"):
        return False
    have = data.get("identity") if data is not None else None
    if not isinstance(have, dict):
        return False
    skip = set(ignore)
    return {k: v for k, v in have.items() if k not in skip} == \
        {k: v for k, v in ident.items() if k not in skip}


def _condition_for(arm: Arm, arms: Iterable[Arm], *, data: Path, out_dir: Path,
                   allow_unverified_mlx: bool) -> dict[str, Any] | None:
    batch = _batch_for(arm, arms, out_dir)
    if batch is None:
        return None
    return build_condition(arm, data=str(data), data_sha16=n67.dataset_sha(data),
                           script_sha=script_sha(), batch_resolved=batch,
                           allow_unverified_mlx=allow_unverified_mlx)


def done_arms(arms: list[Arm], *, session_id: str, out_dir: Path, data: Path,
              installed_mlx: str) -> list[str]:
    ledger = _ledger(out_dir)
    done: list[str] = []
    for arm in arms:
        if arm.id in ledger:
            done.append(arm.id)
            continue
        try:
            cond = _condition_for(arm, arms, data=data, out_dir=out_dir,
                                  allow_unverified_mlx=arm.mlx != installed_mlx)
        except OSError:
            continue  # no data or no script file: nothing can be finished for it
        if cond is None:
            continue  # a-best with no fitting probe yet
        ident = n67._identity(cond, session_id)
        ignore: tuple[str, ...] = ()
        if arm.mlx != installed_mlx:
            ident = {**ident, "mlx_version": arm.mlx}
            ignore = n67.ENV_KEYS
        path = out_dir / f"{arm.id}.json"
        if artifact_done(path, ident, ignore=ignore) or _aborted_for(path, ident, ignore=ignore):
            done.append(arm.id)
    return done


def _default_worker_main() -> Callable[[list[str]], int]:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    return importlib.import_module("n87_worker").main  # type: ignore[no-any-return]


def _data_path(argv: list[str], session_file: Path) -> Path:
    return Path(n67._opt(argv, "--data") or session_file.parent / DATA_NAME)


def main(argv: list[str] | None = None, *, worker_main: Callable[[list[str]], int] | None = None,
         mx_api: Any = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--exec-in-new-group"]:
        rest = argv[1:]
        return int(_exec_in_new_group(rest[1:] if rest[:1] == ["--"] else rest))
    if argv[:1] == ["--env-report"]:
        print(json.dumps(env_report(), indent=2))
        return 0
    if argv[:1] == ["--resolve-arm"] and len(argv) >= 2:
        try:
            print(json.dumps(asdict(n67.find_arm(load_arms(arms_table(argv)), argv[1]))))
        except KeyError:
            print(f"[arm] unknown arm {argv[1]!r}", file=sys.stderr)
            return 64
        return 0
    session_opt, out_opt = n67._opt(argv, "--session-file"), n67._opt(argv, "--out-dir")
    if session_opt is None or out_opt is None:
        print("usage: see the module docstring", file=sys.stderr)
        return 64
    session_file, out_dir = Path(session_opt), Path(out_opt)
    arms = load_arms(arms_table(argv))
    data = _data_path(argv, session_file)

    if argv[:1] == ["--done-arms"]:
        if not session_file.exists():
            return 0
        import mlx.core as mx  # noqa: PLC0415
        for arm_id in done_arms(arms, session_id=session_file.read_text().strip(),
                                out_dir=out_dir, data=data, installed_mlx=str(mx.__version__)):
            print(arm_id)
        return 0

    arm_id, expected = n67._opt(argv, "--arm"), n67._opt(argv, "--mlx")
    if arm_id is None or expected is None:
        print("usage: --arm and --mlx are required", file=sys.stderr)
        return 64
    try:
        arm = n67.find_arm(arms, arm_id)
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
        restore, shim = apply_unverified_shims(expected)
        print(f"[arm] {arm_id}: mlx {expected} is unverified: verification gate bypassed "
              f"in-process for measurement ({n67.GATE_METHOD}); source run: "
              f"{shim['source_run']}")
    try:
        return _run_arm(arm, arms, session_file=session_file, out_dir=out_dir, data=data,
                        allow_unverified=allow_unverified, shim=shim,
                        worker_main=worker_main, mx_api=mx_api)
    finally:
        if restore is not None:
            restore()


def _refuse_no_fitting_probe(arm: Arm, arms: list[Arm], *, session_id: str, out_dir: Path,
                             data: Path, allow_unverified: bool) -> int:
    """a-best with no probe that is ok and fits: a `refused` record (reason
    `no_fitting_probe`, identity `batch_resolved: null`) and n67's exit code for `refused`
    (0), which n67_night.sh reads as finished, so the night goes on to the (b) rows. The
    worker is not started. The same session's relaunch finds the record and skips."""
    from mlx_train_perf.bench.artifacts import write_result  # noqa: PLC0415

    cond = build_condition(arm, data=str(data), data_sha16=n67.dataset_sha(data),
                           script_sha=script_sha(), batch_resolved=None,
                           allow_unverified_mlx=allow_unverified)
    ident = n67._identity(cond, session_id)
    out = out_dir / f"{arm.id}.json"
    if artifact_done(out, ident):
        print(f"[skip] {arm.id}: refused ({NO_FIT_REASON}) for this session and code")
        return 0
    probes: dict[str, object] = {}
    for probe in (a.id for a in arms if a.kind == "a_fit"):
        art = n67._read(out_dir / f"{probe}.json")
        mem = n67._read(out_dir / f"{probe}.mem.json")
        probes[probe] = {
            "status": None if art is None else art.get("status"),
            "max_active_plus_cache_gb": None if mem is None
            else mem.get("max_active_plus_cache_gb")}
    _archive(out, out_dir.parent / "attempts")
    write_result(out, ident, "refused", reason=NO_FIT_REASON,
                 error=f"no a_fit probe is ok with sampler active+cache + "
                       f"{BEST_FIT_MARGIN_GB:g} <= {BEST_FIT_GB:g} GiB; no batch to run",
                 probes=probes)
    status = "refused"
    code = int(exit_code_for_status(status))
    print(f"[arm] {arm.id}: no probe is ok and fits (active+cache + 1 <= 23 GiB); "
          f"the worker was not started; status {status} -> exit {code}")
    return code


def _run_arm(arm: Arm, arms: list[Arm], *, session_file: Path, out_dir: Path, data: Path,
             allow_unverified: bool, shim: dict[str, object],
             worker_main: Callable[[list[str]], int] | None, mx_api: Any) -> int:
    """n67_arm._run_arm with the 0087 condition, the data check first and n87_worker."""
    try:
        have_sha = n67.dataset_sha(data)
    except OSError as exc:
        print(f"[arm] {arm.id}: data {data} unreadable ({exc}); the worker was not started")
        return DATA_SHA_EXIT
    if have_sha != DATA_SHA16:
        print(f"[arm] {arm.id}: data {data} has sha {have_sha}, expected {DATA_SHA16}; "
              "the worker was not started")
        return DATA_SHA_EXIT
    session_id = session_file.read_text().strip()
    cond = _condition_for(arm, arms, data=data, out_dir=out_dir,
                          allow_unverified_mlx=allow_unverified)
    if cond is None:
        return _refuse_no_fitting_probe(arm, arms, session_id=session_id, out_dir=out_dir,
                                        data=data, allow_unverified=allow_unverified)
    ident = n67._identity(cond, session_id)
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
        return int(PROVENANCE_INCOMPLETE_EXIT)

    if worker_main is None:
        worker_main = _default_worker_main()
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
            calls = n67.patch_compile(mx_api)
        try:
            with n67.close_provenance_on_breach(worker_main, prov, prov_path,
                                                sampler=sampler):
                worker_main(["--config", str(config_path)])
        except Exception as exc:  # noqa: BLE001 -- recorded as this arm's result
            from mlx_train_perf.bench.artifacts import write_result  # noqa: PLC0415
            write_result(out, ident, "error", error_type=type(exc).__name__,
                         error_msg=traceback.format_exc()[-4000:])
            print(f"[arm] {arm.id}: worker raised {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        finally:
            if calls is not None:
                n67.unpatch_compile(mx_api, calls)
                sampler.extra["compile_patched_calls"] = calls["n"]
            sampler.extra["cache_limit_after_gb"] = round(
                int(mx_api.set_cache_limit(CACHE_LIMIT_BYTES)) / GIB, 4)
    finally:
        prov["finished_at"] = n67._now()
        write_json(prov_path, prov)
        sampler.extra["provenance"] = dict(prov)
        sampler.stop()
        config_path.unlink(missing_ok=True)

    data_out = n67._read(out)
    if data_out is None:
        from mlx_train_perf.bench.artifacts import write_result  # noqa: PLC0415
        write_result(out, ident, "error", error_type="WorkerExitedWithoutArtifact",
                     error_msg="worker returned without writing an artifact")
        return 1
    status = data_out.get("status")
    code = int(exit_code_for_status(status if isinstance(status, str) else None))
    print(f"[arm] {arm.id}: status {status} -> exit {code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
