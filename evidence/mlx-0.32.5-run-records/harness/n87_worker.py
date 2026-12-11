"""0087 worker: one condition of arm (a), (b) or (c) in this process, through mlx-lm's own
compiled `train()`.

`main(["--config", <json>])` reads the `bench.worker.main` config (`kind, params,
attention_impl, session_id, out, wall_budget_s`) and keeps its guardrail order:
`install_guardrails` first, `effective_memory_ceiling` (a refusal is a
`refused_environment` record), the memory watchdog, then the arm, and the result goes
through `write_result_unless_breached`, so a watchdog abort is never replaced by `ok`.

0087 departures from the repo worker:
- The watchdog samples active + cache memory against `min(effective ceiling, 23 GiB)`
  (the effective ceiling is memory - 4 GiB at most, 28 GiB on this 32 GiB Mac, above its
  24.96 GiB working set). The record carries the ceiling and where it came from. It reads
  every 0.05 s (the library default is 0.5 s). Its sampler keeps active and cache apart and
  the previous reading; on a breach the watchdog's details carry them as `breach_context`
  (with the ceiling source, the availability at start and `memory_warning`), which the arm
  process's breach wrapper writes to `<id>.breach.json`.
- Kinds: `a_unpacked` (mlx-lm's own batches with a shape warm prefix), `a_fit` (the widest
  batch mlx-lm can yield, every step), `b_dense` (packed, stock attention, dense bool mask)
  and `c_segment` (packed, the library's flash segment path).
- For (c) the dK/dV launch that the backward actually traced is recorded
  (`packed_dkdv_kernel`): `segment_bound` applies to the mma body only.

The loss handed to `train()` is wrapped in the wired-cap reassert
(`bench.worker._make_reasserting_loss_varargs`), and the cap is read back after `train()`:
a mismatch raises `WiredCapRegressionError`, as in `bench.worker.run_packed_train`.
"""
import argparse
import functools
import hashlib
import inspect
import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal, cast

import mlx.core as mx
import numpy as np
from mlx_train_perf.adapters.mlx_lm import make_loss_fn, make_packed_loss_fn
from mlx_train_perf.bench.artifacts import (
    condition_identity,
    make_watchdog_on_breach,
    write_result,
    write_result_unless_breached,
)
from mlx_train_perf.bench.worker import _load_model as _repo_load_model
from mlx_train_perf.bench.worker import _make_reasserting_loss_varargs
from mlx_train_perf.core.guards import (
    DEFAULT_WALL_BUDGET_S,
    available_memory_bytes,
    clamped_caps,
    effective_memory_ceiling,
    install_guardrails,
    install_memory_watchdog,
    wired_cap_holds,
)
from mlx_train_perf.data.packing import packed_iterate_batches
from mlx_train_perf.errors import (
    LaunchBudgetError,
    MemoryBudgetError,
    MlxTrainPerfError,
    WiredCapRegressionError,
)

import n87_data
import n87_model

GIB = 1024**3
# Boss decision (0087): the active+cache watchdog never arms above 23 GiB on this machine.
WATCHDOG_CAP_BYTES = 23 * GIB
# Workspace rule (backlog 0043): the watchdog reads every 50 ms, not the library's 0.5 s.
WATCHDOG_INTERVAL_S = 0.05
KINDS = ("a_unpacked", "a_fit", "b_dense", "c_segment")
_Impl = Literal["auto", "kernel", "chunked", "naive"]
_LossFn = Callable[..., tuple[mx.array, mx.array]]


def _load_model(model_id: str, revision: str | None) -> tuple[Any, Any]:
    """The worker's only model load (`bench.worker._load_model`, which refuses a config
    that names `model_file`). Tests replace this one function with a tiny model."""
    return _repo_load_model(model_id, revision)


def watchdog_ceiling(effective_bytes: int) -> tuple[int, str]:
    """The watchdog ceiling and its source: the effective ceiling, capped at 23 GiB."""
    if effective_bytes > WATCHDOG_CAP_BYTES:
        return WATCHDOG_CAP_BYTES, "n87_cap_23GiB"
    return effective_bytes, "effective_memory_ceiling"


# The breach evidence's boundaries (tests replace these names, never the stdlib modules).
_monotonic = time.monotonic
_wall_time = time.time
_available_at_start = available_memory_bytes


def _reading(active: int, cache: int) -> dict[str, Any]:
    return {"active_bytes": active, "cache_bytes": cache,
            "active_gb": round(active / GIB, 4), "cache_gb": round(cache / GIB, 4),
            "active_plus_cache_gb": round((active + cache) / GIB, 4),
            "monotonic_s": _monotonic(), "wall_time_s": _wall_time()}


class SplitSampler:
    """The watchdog's sampler: returns active + cache, the same sum and the same two reads
    as before, and keeps both terms of this reading and of the previous one (with their
    monotonic and wall times), so a breach record can show the split the watchdog saw."""

    def __init__(self) -> None:
        self.reading: dict[str, Any] | None = None
        self.previous: dict[str, Any] | None = None

    def __call__(self) -> int:
        active = int(mx.get_active_memory())
        cache = int(mx.get_cache_memory())
        self.previous, self.reading = self.reading, _reading(active, cache)
        return active + cache


def breach_context(sampler: SplitSampler, details: dict[str, object],
                   fields_common: dict[str, object],
                   available: int | None) -> dict[str, object]:
    """What the n87 worker adds to the watchdog's breach details: the split of the reading
    the watchdog decided on, the previous reading and how long before it came, the ceiling,
    its source and the memory available at start."""
    reading, previous = sampler.reading, sampler.previous
    observed = details.get("active_bytes")
    ctx: dict[str, object] = {
        "sampler": fields_common["watchdog_sampler"],
        "reading": reading,
        "reading_is_the_watchdog_value": (
            reading is not None
            and observed == reading["active_bytes"] + reading["cache_bytes"]),
    }
    if previous is not None and reading is not None:
        gap = reading["monotonic_s"] - previous["monotonic_s"]
        elapsed = details.get("elapsed_s")
        ctx["previous"] = {
            **previous, "seconds_before_reading": round(gap, 4),
            "elapsed_s": (round(float(cast(float, elapsed)) - gap, 4)
                          if isinstance(elapsed, int | float) else None)}
    else:
        ctx["previous"] = None
    ceiling = int(cast(int, fields_common["watchdog_ceiling_bytes"]))
    ctx.update({
        "ceiling_bytes": ceiling, "ceiling_gb": round(ceiling / GIB, 4),
        "ceiling_source": fields_common["watchdog_ceiling_source"],
        "effective_memory_ceiling_bytes": fields_common["effective_memory_ceiling_bytes"],
        "available_at_start_bytes": available,
        "available_at_start_gb": None if available is None else round(available / GIB, 4),
    })
    if "memory_warning" in fields_common:
        ctx["memory_warning"] = fields_common["memory_warning"]
    return ctx


def with_breach_context(on_breach: Callable[[str, dict[str, object]], None],
                        context: Callable[[dict[str, object]], dict[str, object]],
                        ) -> Callable[[str, dict[str, object]], None]:
    """`on_breach`, handed the watchdog's details plus a `breach_context` entry. Building
    the context can never stop the call: on any error the details go through unchanged
    (the callback behind it writes the abort record and hard-exits)."""
    def fire(reason: str, details: dict[str, object]) -> None:
        enriched = details
        try:
            enriched = {**details, "breach_context": context(details)}
        except Exception:  # noqa: BLE001,S110 -- the abort must happen regardless
            pass
        on_breach(reason, enriched)
    return fire


# ---------------------------------------------------------------------------- recorders

class _DrawLog:
    """Wraps an `iterate_batches`-compatible callable and records, per batch `train()`
    draws, its width, its real tokens (unpacked batches: the `length` column) and a sha16
    of its token array. `train()` draws before its step timer starts, so this is outside
    every measured wall."""

    def __init__(self, iterate: Callable[..., Any], *, packed: bool) -> None:
        self._iterate = iterate
        self._packed = packed
        self.widths: list[int] = []
        self.real_tokens: list[int] = []
        self.sha16: list[str] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        for batch in self._iterate(*args, **kwargs):
            tokens = np.asarray(batch[0])
            self.widths.append(int(tokens.shape[1]))
            self.sha16.append(hashlib.sha256(tokens.tobytes()).hexdigest()[:16])
            if not self._packed:
                self.real_tokens.append(int(np.asarray(batch[1])[:, 1].sum()))
            yield batch


_DKV_LAUNCHER = "launch_bwd_dkv"


class _DkvRecorder:
    """Records every packed dK/dV launch the flash backward traces, by wrapping
    `attention.api.launch_bwd_dkv` (the name the vjp calls) for the duration of the run.
    Trace-time only: a compiled step re-runs no Python, so nothing is added per step."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def install(self) -> Callable[[], None]:
        from mlx_train_perf.attention import api  # noqa: PLC0415

        # api imports the launcher by name and the vjp looks it up there at trace time.
        original: Callable[..., tuple[mx.array, mx.array]] = getattr(api, _DKV_LAUNCHER)
        signature = inspect.signature(original)

        def recording(*args: Any, **kwargs: Any) -> tuple[mx.array, mx.array]:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            a = bound.arguments
            self.calls.append({
                "variant": a["variant"], "d_slab": a["d_slab"],
                "segment_bound": a["segment_bound"], "packed": a["seg_id"] is not None,
                "causal": a["causal"], "head_dim": int(a["q"].shape[-1]),
            })
            return original(*args, **kwargs)

        setattr(api, _DKV_LAUNCHER, recording)

        def restore() -> None:
            setattr(api, _DKV_LAUNCHER, original)

        return restore

    def summary(self) -> dict[str, object] | None:
        if not self.calls:
            return None
        from mlx_train_perf.attention.kernel import launch  # noqa: PLC0415

        distinct = [dict(t) for t in {tuple(sorted(c.items())) for c in self.calls}]
        if len(distinct) != 1:
            return {"variants": distinct, "traced_calls": len(self.calls),
                    "source": "attention.api.launch_bwd_dkv, traced calls"}
        call = distinct[0]
        variant, d_slab = str(call["variant"]), cast("int | None", call["d_slab"])
        name = launch._dkv_kernel_name(
            int(cast(int, call["head_dim"])), bool(call["causal"]), False, variant, d_slab,
            bool(call["packed"]), bool(call["segment_bound"]), False)
        return {**call, "segment_bound_applies": variant == "mma", "kernel_name": name,
                "traced_calls": len(self.calls),
                "source": "attention.api.launch_bwd_dkv, traced calls"}


# ---------------------------------------------------------------------------- shared run

def _p_int(params: dict[str, object], key: str) -> int:
    return int(cast(int, params[key]))


def _model_dtype(model: Any) -> str:
    return str(model.model.embed_tokens.weight.dtype).removeprefix("mlx.core.")


def _callable_name(fn: Callable[..., Any]) -> str:
    return f"{fn.__module__}.{fn.__qualname__}"


def _train_and_measure(model: Any, base_loss: _LossFn, dataset: Any, *,
                       iterate: Callable[..., Any], batch: int, max_seq_length: int,
                       iters: int, params: dict[str, object]) -> dict[str, object]:
    """`n87_model.train_steps` with the wired-cap reassert around the loss, the peak
    snapshot around `train()`, and the cap read back afterwards."""
    observed_before: list[int] = []
    loss_fn = _make_reasserting_loss_varargs(base_loss, observed_before)
    dev_max = int(mx.device_info()["max_recommended_working_set_size"])
    expected_wired, _soft = clamped_caps(dev_max)

    mx.synchronize()
    active_before = mx.get_active_memory()
    mx.reset_peak_memory()
    info = n87_model.train_steps(
        model, loss_fn, dataset, iterate=iterate, batch=batch,
        max_seq_length=max_seq_length, iters=iters,
        grad_checkpoint=bool(params["grad_checkpoint"]),
        learning_rate=float(cast(float, params["learning_rate"])))
    marginal = (mx.get_peak_memory() - active_before) / GIB

    observed_after = install_guardrails()
    if not wired_cap_holds(observed_bytes=observed_after, expected_bytes=expected_wired):
        raise WiredCapRegressionError(
            f"n87 worker: wired limit {observed_after / GIB:.2f} GiB after train(), "
            f"expected the house cap {expected_wired / GIB:.2f} GiB; mlx-lm's entry-time "
            "override was not re-asserted")
    if len(info) != iters:
        raise MlxTrainPerfError(f"train() reported {len(info)} steps, expected {iters}")

    walls = [1.0 / float(cast(float, r["iterations_per_second"])) for r in info]
    trained = [int(cast(int, r["trained_tokens"])) for r in info]
    return {
        "walls": walls,
        "ntoks_all": [b - a for a, b in zip([0, *trained[:-1]], trained, strict=True)],
        "loss_all": [round(float(cast(float, r["train_loss"])), 6) for r in info],
        "callback_peak_memory_gb": round(
            max(float(cast(float, r["peak_memory"])) for r in info) * 1e9 / GIB, 4),
        "active_before_gb": round(active_before / GIB, 4),
        "marginal_peak_gb": round(marginal, 4),
        "total_peak_gb": round(active_before / GIB + marginal, 4),
        "observed_wired_limit_gb": round(observed_after / GIB, 4),
        "house_wired_limit_gb": round(expected_wired / GIB, 4),
        "wired_limit_before_reassert_gb": (
            round(observed_before[0] / GIB, 4) if observed_before else None),
    }


def _record(params: dict[str, object], measured: dict[str, object], *, warm: int,
            real_tokens_all: list[int], draws: _DrawLog, model: Any, loss_fn: _LossFn,
            kernels: list[str], extra: dict[str, object]) -> dict[str, object]:
    walls = cast(list[float], measured.pop("walls"))
    metric = n87_data.throughput(real_tokens_all, walls, warmup=warm)
    return {
        **metric,
        # unrounded, so Σ real tokens / Σ step_walls_s reproduces the headline exactly
        "step_walls_s": walls[warm:],
        "warm_step_walls_s": walls[:warm],
        "real_tokens_all": real_tokens_all,
        **measured,
        "drawn_widths": draws.widths,
        "drawn_batch_sha16": draws.sha16,
        "batch_resolved": params["batch_resolved"],
        "pack": params["pack"],
        "pack_len": params["pack_len"],
        "max_seq_length": params["max_seq_length"],
        "dataset_sha": params["dataset_sha"],
        "script_sha": params["script_sha"],
        "compute_dtype": params["compute_dtype"],
        "model_dtype": _model_dtype(model),
        "loss": params["loss"],
        "loss_callable": _callable_name(loss_fn),
        "attention": params["attention"],
        "library_kernels": kernels,
        "cache_limit_gb": params["cache_limit_gb"],
        **extra,
    }


def _setup(params: dict[str, object], *, flash: bool, seq_len: int, batch: int) -> Any:
    model, _tokenizer = _load_model(str(params["model"]),
                                    cast("str | None", params.get("revision")))
    return n87_model.setup_model(
        model, compute_dtype=cast("str | None", params["compute_dtype"]), flash=flash,
        packed=flash, seq_len=seq_len, batch=batch, seed=_p_int(params, "seed"),
        lora_rank=_p_int(params, "lora_rank"), lora_layers=_p_int(params, "lora_layers"))


def _unpacked_loss(model: Any, params: dict[str, object]) -> tuple[_LossFn, list[str]]:
    """The `ce` rule (plan section 1): stock = mlx-lm's default_loss; fused = the library's
    linear_cross_entropy kernel through `make_loss_fn`."""
    if params["loss"] == "default_loss":
        from mlx_lm.tuner.trainer import default_loss  # noqa: PLC0415

        return cast(_LossFn, default_loss), []
    return make_loss_fn(model, impl=cast(_Impl, params["impl"]),
                        allow_unverified_mlx=bool(params.get("allow_unverified_mlx", False))
                        ), ["fused_ce"]


_NOT_PACKED_FLASH = "arm runs no packed flash attention, so no packed dK/dV kernel"


def _unpacked_extra() -> dict[str, object]:
    return {"packed_segment_bound": None, "packed_dkdv_kernel": None,
            "packed_dkdv_kernel_note": _NOT_PACKED_FLASH}


# ---------------------------------------------------------------------------- arms

def run_unpacked(params: dict[str, object]) -> dict[str, object]:
    """Arm (a): the first `steps` batches of mlx-lm's own `iterate_batches` sequence after
    `np.random.seed(seed)`, behind a shape warm prefix (one batch per timed width)."""
    batch, msl = _p_int(params, "batch"), _p_int(params, "max_seq_length")
    dataset = n87_data.load_dataset(Path(str(params["data"])),
                                    expect_sha16=str(params["dataset_sha"]))
    plan = n87_data.unpacked_plan(dataset, batch_size=batch, max_seq_length=msl,
                                  steps=_p_int(params, "steps"), seed=_p_int(params, "seed"),
                                  min_warm=_p_int(params, "min_warm"))
    model = _setup(params, flash=False, seq_len=msl, batch=batch)
    base_loss, kernels = _unpacked_loss(model, params)
    draws = _DrawLog(n87_data.plan_iterate([*plan.warm, *plan.timed]), packed=False)
    warm = len(plan.warm)
    measured = _train_and_measure(model, base_loss, dataset, iterate=draws, batch=batch,
                                  max_seq_length=msl, iters=warm + len(plan.timed),
                                  params=params)
    return _record(params, measured, warm=warm, real_tokens_all=draws.real_tokens,
                   draws=draws, model=model, loss_fn=base_loss, kernels=kernels,
                   extra={"timed_widths": plan.timed_widths, "warm_widths": plan.warm_widths,
                          **_unpacked_extra()})


def run_fit(params: dict[str, object]) -> dict[str, object]:
    """Fit probe: the widest batch mlx-lm yields at this batch size, every step. Peaks
    only; its throughput fields make no claim."""
    batch, msl = _p_int(params, "batch"), _p_int(params, "max_seq_length")
    dataset = n87_data.load_dataset(Path(str(params["data"])),
                                    expect_sha16=str(params["dataset_sha"]))
    widest = n87_data.longest_batch(dataset, batch_size=batch, max_seq_length=msl)
    steps = _p_int(params, "steps")
    model = _setup(params, flash=False, seq_len=msl, batch=batch)
    base_loss, kernels = _unpacked_loss(model, params)
    draws = _DrawLog(n87_data.plan_iterate([widest] * steps), packed=False)
    measured = _train_and_measure(model, base_loss, dataset, iterate=draws, batch=batch,
                                  max_seq_length=msl, iters=steps, params=params)
    return _record(params, measured, warm=0, real_tokens_all=draws.real_tokens,
                   draws=draws, model=model, loss_fn=base_loss, kernels=kernels,
                   extra={"probe": True, **_unpacked_extra()})


def run_packed(params: dict[str, object], *, dense: bool) -> dict[str, object]:
    """Arms (b) (`dense=True`: stock attention, dense block-diagonal bool mask) and (c)
    (`dense=False`: `enable_flash_attention(packed=True)` + `make_packed_loss_fn`), on the
    same packs: `packed_iterate_batches(seed=seed)` at batch 1, `min_warm` warm packs, then
    `steps` timed ones."""
    pack_len, seed = _p_int(params, "pack_len"), _p_int(params, "seed")
    warm, steps = _p_int(params, "min_warm"), _p_int(params, "steps")
    impl = cast(_Impl, params["impl"])
    allow = bool(params.get("allow_unverified_mlx", False))
    dataset = n87_data.load_dataset(Path(str(params["data"])),
                                    expect_sha16=str(params["dataset_sha"]))
    lengths = [len(tokens) for tokens, _ in dataset]
    real_tokens = n87_data.packed_step_real_tokens(lengths, pack_len=pack_len, seed=seed,
                                                   steps=warm + steps)
    model = _setup(params, flash=not dense, seq_len=pack_len, batch=1)
    base_loss: _LossFn
    if dense:
        base_loss = n87_model.make_dense_packed_loss_fn(model, impl=impl,
                                                        allow_unverified_mlx=allow)
    else:
        base_loss = make_packed_loss_fn(model, impl=impl, allow_unverified_mlx=allow)
    max_pos = cast("int | None", getattr(model.args, "max_position_embeddings", None))
    draws = _DrawLog(functools.partial(packed_iterate_batches, seed=seed,
                                       max_position_embeddings=max_pos), packed=True)
    recorder = _DkvRecorder()
    restore = None if dense else recorder.install()
    try:
        measured = _train_and_measure(model, base_loss, dataset, iterate=draws, batch=1,
                                      max_seq_length=pack_len, iters=warm + steps,
                                      params=params)
    finally:
        if restore is not None:
            restore()
    if dense:
        extra: dict[str, object] = {"packed_segment_bound": None, "packed_dkdv_kernel": None,
                                    "packed_dkdv_kernel_note": _NOT_PACKED_FLASH}
    else:
        kernel = recorder.summary()
        extra = {"packed_segment_bound": n87_model.PACKED_SEGMENT_BOUND_DEFAULT,
                 "packed_dkdv_kernel": kernel,
                 "packed_dkdv_kernel_note": None if kernel is not None else
                 "no packed dK/dV launch was traced (flash resolved to a non-kernel path)"}
    kernels = ["fused_ce"] + ([] if dense else ["packed_flash"])
    return _record(params, measured, warm=warm, real_tokens_all=real_tokens, draws=draws,
                   model=model, loss_fn=base_loss, kernels=kernels, extra=extra)


def _dispatch(kind: str, params: dict[str, object]) -> dict[str, object]:
    if kind == "a_unpacked":
        return run_unpacked(params)
    if kind == "a_fit":
        return run_fit(params)
    if kind == "b_dense":
        return run_packed(params, dense=True)
    if kind == "c_segment":
        return run_packed(params, dense=False)
    raise MlxTrainPerfError(f"unsupported n87 kind {kind!r}; expected one of {KINDS}")


# ---------------------------------------------------------------------------- main

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="n87_worker.py")
    ap.add_argument("--config", required=True, help="path to a JSON condition config")
    args = ap.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    kind = str(config["kind"])
    params = cast(dict[str, object], config["params"])
    session_id = str(config["session_id"])
    attention_impl = cast("str | None", config.get("attention_impl"))
    wall_budget_s = cast("float | None", config.get("wall_budget_s"))
    if wall_budget_s is None:
        wall_budget_s = DEFAULT_WALL_BUDGET_S
    out = Path(cast(str, config["out"]))

    install_guardrails()  # FIRST, before any allocation this condition makes

    ident = condition_identity(kind=kind, session_id=session_id, params=params,
                               attention_impl=attention_impl)
    try:
        ceiling = effective_memory_ceiling()
    except MemoryBudgetError as exc:
        write_result(out, ident, "refused_environment", error=str(exc))
        return 0
    ceiling_bytes, source = watchdog_ceiling(ceiling.ceiling_bytes)
    fields_common: dict[str, object] = {
        "watchdog_ceiling_bytes": ceiling_bytes, "watchdog_ceiling_source": source,
        "effective_memory_ceiling_bytes": ceiling.ceiling_bytes,
        "watchdog_sampler": "active_plus_cache",
    }
    if ceiling.warning is not None:
        fields_common["memory_warning"] = ceiling.warning
    available = _available_at_start()  # a second vm_stat read, just after the ceiling's own
    sampler = SplitSampler()
    on_breach = with_breach_context(
        make_watchdog_on_breach(out, ident, ceiling_bytes),
        lambda details: breach_context(sampler, details, fields_common, available))
    watchdog = install_memory_watchdog(
        ceiling_bytes=ceiling_bytes, wall_budget_s=wall_budget_s,
        on_breach=on_breach, sampler=sampler, interval_s=WATCHDOG_INTERVAL_S)
    try:
        try:
            fields = _dispatch(kind, params)
        except LaunchBudgetError as exc:
            write_result_unless_breached(out, ident, "refused", error=str(exc),
                                         **fields_common)
            return 0
        write_result_unless_breached(out, ident, "ok", **fields, **fields_common)
        return 0
    finally:
        watchdog.stop()
