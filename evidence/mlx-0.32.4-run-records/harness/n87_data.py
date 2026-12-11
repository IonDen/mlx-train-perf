"""0087 data and metrics, host side: the pinned dataset, mlx-lm's own unpacked batch
sequence with a shape warm prefix, the fit-probe batch, per-pack real tokens, the replay
iterator handed to `train()`, and the aggregate throughput metric.

Nothing from mlx is imported at module top except through `mlx_train_perf.data.packing`;
mlx-lm's `iterate_batches` is imported inside the functions that default to it.
"""
import hashlib
import json
import statistics
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from mlx_train_perf.data.packing import pack_indices

from n87_const import DATA_SHA16 as DATA_SHA16  # re-export; the one source is n87_const


class DataShaError(ValueError):
    """The dataset file's sha256 (first 16 hex) is not the one the arm was planned on."""


def load_dataset(path: Path, *, expect_sha16: str) -> list[tuple[list[int], int]]:
    """Read a prep_alpaca jsonl (`{"tokens": [...], "offset": N}` per line) into the
    `(tokens, offset)` pairs `iterate_batches` consumes. The bytes are hashed and parsed
    from one read, so the checked file is the parsed file."""
    raw = Path(path).read_bytes()
    sha16 = hashlib.sha256(raw).hexdigest()[:16]
    if sha16 != expect_sha16:
        raise DataShaError(f"{path}: dataset sha {sha16} != expected {expect_sha16}")
    dataset: list[tuple[list[int], int]] = []
    for line in raw.decode("utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        dataset.append(([int(t) for t in obj["tokens"]], int(obj["offset"])))
    return dataset


@dataclass(frozen=True, slots=True, kw_only=True)
class UnpackedPlan:
    warm: list[tuple[Any, Any]]
    timed: list[tuple[Any, Any]]
    timed_real_tokens: list[int]
    timed_widths: list[int]
    warm_widths: list[int]


def _default_iterate() -> Callable[..., Any]:
    from mlx_lm.tuner.trainer import iterate_batches  # noqa: PLC0415 (lazy by design)

    return iterate_batches


def _width(batch: tuple[Any, Any]) -> int:
    return int(batch[0].shape[1])


def _real_tokens(batch: tuple[Any, Any]) -> int:
    """Σ of the `length` column mlx-lm yields (`(offset, length)` rows): never the padded
    width, never minus the offset."""
    return int(np.asarray(batch[1])[:, 1].sum())


def unpacked_plan(
    dataset: Any,
    *,
    batch_size: int,
    max_seq_length: int,
    steps: int,
    seed: int,
    min_warm: int = 2,
    iterate: Callable[..., Any] | None = None,
) -> UnpackedPlan:
    """The first `steps` batches of mlx-lm's `iterate_batches(loop=True)` exactly as
    `train()` draws them (no seed argument), after an explicit `np.random.seed(seed)`
    (mlx-lm's `if seed:` swallows 0). The warm prefix holds one copy of the first timed
    batch of each distinct width, in first-appearance order, cycled to `min_warm`."""
    it_fn = _default_iterate() if iterate is None else iterate
    np.random.seed(seed)
    stream = it_fn(dataset, batch_size, max_seq_length, loop=True)
    timed = [next(stream) for _ in range(steps)]
    timed_widths = [_width(b) for b in timed]
    first: dict[int, tuple[Any, Any]] = {}
    for width, batch in zip(timed_widths, timed, strict=True):
        first.setdefault(width, batch)
    reps = list(first.values())
    warm = list(reps)
    while len(warm) < min_warm:
        warm.append(reps[len(warm) % len(reps)])
    return UnpackedPlan(
        warm=warm,
        timed=timed,
        timed_real_tokens=[_real_tokens(b) for b in timed],
        timed_widths=timed_widths,
        warm_widths=[_width(b) for b in warm],
    )


def longest_batch(
    dataset: Any,
    *,
    batch_size: int,
    max_seq_length: int,
    iterate: Callable[..., Any] | None = None,
) -> tuple[Any, Any]:
    """The widest batch of one `loop=False` pass of mlx-lm's batching; ties go to the
    most real tokens."""
    it_fn = _default_iterate() if iterate is None else iterate
    best: tuple[Any, Any] | None = None
    best_key = (-1, -1)
    for batch in it_fn(dataset, batch_size, max_seq_length, loop=False):
        key = (_width(batch), _real_tokens(batch))
        if key > best_key:
            best, best_key = batch, key
    if best is None:
        raise ValueError("iterate_batches yielded no batch")
    return best


def packed_step_real_tokens(
    lengths: Sequence[int], *, pack_len: int, seed: int, steps: int
) -> list[int]:
    """Real tokens of packs 0..steps-1 of `pack_indices(seed, epoch=0)` at batch 1:
    Σ min(len, pack_len) over each pack's members (separators and tail excluded)."""
    packs = pack_indices(lengths, pack_len, seed=seed, epoch=0)
    if len(packs) < steps:
        raise ValueError(f"{len(packs)} packs at pack_len={pack_len}, fewer than {steps} steps")
    return [sum(min(lengths[i], pack_len) for i in pack) for pack in packs[:steps]]


def plan_iterate(batches: list[tuple[Any, Any]]) -> Callable[..., Iterator[tuple[Any, Any]]]:
    """An `iterate_batches`-compatible callable that yields `batches` once, in order.
    Refuses (`ValueError`, at call time) a batch size or a width the plan's batches do
    not fit."""
    recorded = list(batches)

    def replay(
        dataset: Any,
        batch_size: int,
        max_seq_length: int,
        loop: bool = False,
        seed: int | None = None,
        comm_group: Any = None,
    ) -> Iterator[tuple[Any, Any]]:
        del dataset, loop, seed, comm_group  # the iterate_batches signature; replay ignores them
        for batch in recorded:
            rows, width = int(batch[0].shape[0]), _width(batch)
            if rows != batch_size:
                raise ValueError(f"plan batch has {rows} rows; train() asked for {batch_size}")
            if width > max_seq_length:
                raise ValueError(f"plan batch width {width} > max_seq_length {max_seq_length}")
        return iter(recorded)

    return replay


def throughput(real_tokens: list[int], walls: list[float], *, warmup: int) -> dict[str, object]:
    """Headline = Σ real tokens / Σ wall over the steps after `warmup` (steps vary in
    size, so a median of per-step rates is not throughput; it is reported alongside)."""
    tokens = real_tokens[warmup:]
    times = walls[warmup:]
    rates = [t / w for t, w in zip(tokens, times, strict=True)]
    return {
        "real_tokens_per_second": sum(tokens) / sum(times),
        "real_tps_median": statistics.median(rates),
        "real_tps_all": rates,
        "timed_steps": len(tokens),
        "warmup_steps": warmup,
    }
