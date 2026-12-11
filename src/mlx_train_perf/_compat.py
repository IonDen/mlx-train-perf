import warnings

from mlx_train_perf.errors import UnverifiedMlxError

# 0.31.2: the 0.1.0 release contract. 0.32.0: re-verified 2026-07-09 (0.2.0 T1 — full
# metal lane + parity pins + regpressure ceilings on M1 Max; entry is added ONLY after
# that ritual passes on a new version, never by range wording). 0.32.5: gates the fused
# loss, flash attention and packing (v0.10.0); the planner does not read this set, it runs
# on any mlx and warns when its stock-attention calibration does not cover the version.
VERIFIED_MLX_VERSIONS: frozenset[str] = frozenset({"0.31.2", "0.32.0", "0.32.5"})

# Qwen 3.5 GatedDelta training has its own, narrower verified set: a version joins it only
# after the GatedDelta layer-parity tests pass on it.
GATED_DELTA_VERIFIED_MLX_VERSIONS: frozenset[str] = frozenset({"0.32.0"})

# The mlx-lm release GatedDelta training mirrors, installable beside mlx 0.32.0.
GATED_DELTA_MLX_LM = "0.31.3"

_DEFAULT_KERNEL_HINT = (
    "Pass allow_unverified_mlx=True to proceed at your own risk (run the parity suite "
    "first: pytest --run-metal), or use impl='chunked'."
)


def _installed_mlx_version() -> str:
    import mlx.core as mx  # noqa: PLC0415

    return str(mx.__version__)  # type: ignore[attr-defined]  # mlx stubs omit __version__


def check_mlx_verified(*, allow_unverified: bool, hint: str = _DEFAULT_KERNEL_HINT) -> None:
    """Kernel impl gate: JIT codegen is version-sensitive (register cliffs are sharp).

    `hint` ends the refusal message: the ways out the calling API offers."""
    ver = _installed_mlx_version()
    if ver in VERIFIED_MLX_VERSIONS or allow_unverified:
        return
    raise UnverifiedMlxError(
        f"mlx {ver} is not kernel-verified (verified: {sorted(VERIFIED_MLX_VERSIONS)}). "
        f"{hint}"
    )


def gated_delta_install_hint() -> str:
    """The versions to install for Qwen 3.5 GatedDelta training, as one pair."""
    mlx = " or ".join(f"mlx=={v}" for v in sorted(GATED_DELTA_VERIFIED_MLX_VERSIONS))
    return f"{mlx} with mlx-lm=={GATED_DELTA_MLX_LM}"


def check_gated_delta_mlx_verified(*, allow_unverified: bool, stacklevel: int = 2) -> None:
    """Qwen 3.5 GatedDelta training gate: verified on mlx 0.32.0 with mlx-lm 0.31.3 only.

    Raises `UnverifiedMlxError` on any other installed mlx unless `allow_unverified`;
    with it, emits one `UserWarning` naming the installed mlx and the verified set, and
    returns. `stacklevel` is passed to `warnings.warn` as is (the default 2 names this
    function's caller)."""
    ver = _installed_mlx_version()
    if ver in GATED_DELTA_VERIFIED_MLX_VERSIONS:
        return
    verified = " or ".join(f"mlx=={v}" for v in sorted(GATED_DELTA_VERIFIED_MLX_VERSIONS))
    if allow_unverified:
        warnings.warn(
            f"mlx {ver} is not verified for Qwen 3.5 GatedDelta training (verified: "
            f"{verified}). Proceeding because allow_unverified_mlx=True.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return
    raise UnverifiedMlxError(
        f"mlx {ver} is not verified for Qwen 3.5 GatedDelta training (verified: "
        f"{verified}). Install {gated_delta_install_hint()}, or pass "
        "allow_unverified_mlx=True to enable_gated_delta_training to proceed at your own "
        "risk."
    )


def _installed_mlx_lm_version() -> str:
    """The installed mlx-lm distribution version, or `"unknown"` when its metadata is
    missing. Read from package metadata, so it does not import mlx-lm."""
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    try:
        return version("mlx-lm")
    except PackageNotFoundError:
        return "unknown"
