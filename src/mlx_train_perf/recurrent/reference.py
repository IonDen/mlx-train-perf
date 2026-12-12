"""Sequential GatedDelta oracle access + source pins for the mirrored surfaces.

mlx-lm is an optional extra: every import is lazy. The source pins record the mlx-lm
0.31.3 code the training path mirrors. `check_mirrored_sources_verified` compares the
installed mlx-lm with them when GatedDelta training is enabled, so an mlx-lm whose mirrored
code differs is refused (or warned about, with the opt-in) instead of silently shifting the
parity target.
"""

import hashlib
import inspect
import warnings
from collections.abc import Callable
from typing import Any, cast

from mlx_train_perf import _compat
from mlx_train_perf.errors import MissingDependencyError, UnverifiedMlxError

_MIRRORED: tuple[tuple[str, str, str], ...] = (
    ("gated_delta_ops", "mlx_lm.models.gated_delta", "gated_delta_ops"),
    ("gated_delta_update", "mlx_lm.models.gated_delta", "gated_delta_update"),
    ("compute_g", "mlx_lm.models.gated_delta", "compute_g"),
    # The helpers `gated_delta_update` dispatches to: the Metal kernel factory, the
    # kernel entry point and the per-step ops body.
    ("_make_gated_delta_kernel", "mlx_lm.models.gated_delta", "_make_gated_delta_kernel"),
    ("gated_delta_kernel", "mlx_lm.models.gated_delta", "gated_delta_kernel"),
    ("_gated_delta_step_ops", "mlx_lm.models.gated_delta", "_gated_delta_step_ops"),
    ("GatedDeltaNet.__init__", "mlx_lm.models.qwen3_5", "GatedDeltaNet.__init__"),
    ("GatedDeltaNet.__call__", "mlx_lm.models.qwen3_5", "GatedDeltaNet.__call__"),
    ("DecoderLayer.__call__", "mlx_lm.models.qwen3_5", "DecoderLayer.__call__"),
    ("Qwen3_5TextModel.__call__", "mlx_lm.models.qwen3_5", "Qwen3_5TextModel.__call__"),
    ("TextModel.cast_predicate", "mlx_lm.models.qwen3_5", "TextModel.cast_predicate"),
    ("RMSNormGated.__call__", "mlx_lm.models.qwen3_next",
     "Qwen3NextRMSNormGated.__call__"),
    ("create_ssm_mask", "mlx_lm.models.base", "create_ssm_mask"),
)

# sha256(inspect.getsource) on installed mlx-lm 0.31.3, recorded 2026-08-30; the three
# gated_delta helpers recorded 2026-12-11 on the same release
PINNED_SOURCE_HASHES: dict[str, str] = {
    "gated_delta_ops": "9751b1354ae88830f815b23c3a2ed4ec3a5154ccbbb2bbaa400f407efdd0540a",
    "gated_delta_update": "ffe520f93b13109db81e9a0e4e27446fcf3e6f6f73ea93f93bd35a0b50bf02ce",
    "compute_g": "2557432693f6ac3904a34a185766e986d5f5e5c45b336b718b379fe2a8f0a1c9",
    "_make_gated_delta_kernel":
        "cf05fe954c60c7a4e40912584a19f993ce6bac5cda630890faded93660930e04",
    "gated_delta_kernel": "87dd535eba98a52b22f44ca642f8e8fbbf496446790a8a790ee626fef74a9483",
    "_gated_delta_step_ops": "707acbcb89926ce734cf01c0e1babf3ad898ea83fcaa489b7b48beeb97e5b810",
    "GatedDeltaNet.__init__": "0bd9597daecd5aaa677498a15441b71c8ac428344ba3346268ab504b88b57612",
    "GatedDeltaNet.__call__": "9f27bdc613912fa9b3b0509d8e3f684ac672810bf45e29831f5815a1c3b43091",
    "DecoderLayer.__call__": "f10022c1d06a81721132714ec04781b200d494a26971d89ebe2627cee7b8828b",
    "Qwen3_5TextModel.__call__": "45fd379f8885e93b4ba685c3d6c2aa1b891d535bb00fd042c6b1e56613345b6d",
    "TextModel.cast_predicate": "5c83d9ad9259cf484573a6259743bd382feda95dde1cc5ef1f4d94cd8fc40294",
    "RMSNormGated.__call__": "117b7200e4e185555005330369b66a52d796a8f946efcfe149b85de0ea8c5fb8",
    "create_ssm_mask": "b929fae0c2ee287a6648168f1f269e1326a3ef4cf382e93d4470244d0f3a3557",
}


def _require_mlx_lm(module: str) -> Any:
    import importlib  # noqa: PLC0415 -- lazy: mlx-lm is an optional extra

    try:
        return importlib.import_module(module)
    except (ImportError, AttributeError) as exc:
        # AttributeError: what mlx-lm 0.31.3 raises on import with transformers 5.13.0.
        raise MissingDependencyError(
            "Qwen 3.5 GatedDelta training needs mlx-lm, and importing it failed "
            f"({type(exc).__name__}: {exc}). Install the verified versions: "
            f"{_compat.gated_delta_install_hint()}"
        ) from exc


def sequential_gated_delta() -> Callable[..., Any]:
    """The parity oracle: mlx-lm's sequential ``gated_delta_ops``."""
    return cast(
        "Callable[..., Any]",
        _require_mlx_lm("mlx_lm.models.gated_delta").gated_delta_ops,
    )


def _resolve(module: str, qualname: str) -> Any:
    obj: Any = _require_mlx_lm(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if isinstance(obj, property):
        # `TextModel.cast_predicate` is a @property (the A_log fp32 contract); a plain
        # class-attribute walk returns the descriptor itself, which `inspect.getsource`
        # rejects outright. `.fget` is the underlying getter function and still carries
        # the full decorated source (including the `@property` line).
        obj = obj.fget
    return obj


def _source_hash(module: str, qualname: str) -> str:
    return hashlib.sha256(inspect.getsource(_resolve(module, qualname)).encode()).hexdigest()


def mirrored_source_hashes() -> dict[str, str]:
    """sha256 of the UTF-8 bytes of `inspect.getsource` for each mirrored surface (a
    @property is read through its getter)."""
    return {key: _source_hash(module, qualname) for key, module, qualname in _MIRRORED}


# A mirrored module or name that no longer resolves is changed code.
_UNRESOLVED = (AttributeError, OSError, TypeError, MissingDependencyError)


def _hashes_per_surface() -> dict[str, str]:
    """`mirrored_source_hashes`, hashed and caught one surface at a time, so a surface
    that no longer resolves is left out alone and every other one is still compared."""
    current: dict[str, str] = {}
    for key, module, qualname in _MIRRORED:
        try:
            current[key] = _source_hash(module, qualname)
        except _UNRESOLVED:
            continue
    return current


def check_mirrored_sources_verified(*, allow_unverified: bool, stacklevel: int = 2) -> None:
    """Qwen 3.5 GatedDelta training gate on the installed mlx-lm's code.

    Hashes every mlx-lm surface the training path mirrors and compares the result with
    `PINNED_SOURCE_HASHES`. When any differs, or no longer resolves, it raises
    `UnverifiedMlxError` naming only the surfaces that differ or no longer resolve; with
    `allow_unverified` it emits one `UserWarning` naming the installed mlx-lm and those
    surfaces instead, and returns. `stacklevel` is passed to `warnings.warn` as is (the
    default 2 names this function's caller)."""
    _require_mlx_lm("mlx_lm")  # mlx-lm itself missing is not changed code
    try:
        current: dict[str, str] = mirrored_source_hashes()
    except _UNRESOLVED:
        current = _hashes_per_surface()
    changed = sorted(
        key for key in PINNED_SOURCE_HASHES.keys() | current.keys()
        if current.get(key) != PINNED_SOURCE_HASHES.get(key)
    )
    if not changed:
        return
    difference = (
        "the mlx-lm code this training path mirrors differs from the code mlx-train-perf "
        f"was verified against (mlx-lm {_compat.GATED_DELTA_MLX_LM}), in {', '.join(changed)}"
    )
    installed = _compat._installed_mlx_lm_version()
    if allow_unverified:
        warnings.warn(
            f"mlx-lm {installed} is not verified for Qwen 3.5 GatedDelta training: "
            f"{difference}. Proceeding because allow_unverified_mlx=True.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return
    raise UnverifiedMlxError(
        f"mlx-lm {installed} is not verified for Qwen 3.5 GatedDelta training: "
        f"{difference}. Pass allow_unverified_mlx=True to enable_gated_delta_training to "
        "proceed at your own risk, or install the verified versions: "
        f"{_compat.gated_delta_install_hint()}"
    )
