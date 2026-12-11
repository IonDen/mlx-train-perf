"""Calibration constants for the fit planner.

Loaded from `calibration_data.json`, a file in the memfit calibration format that carries its own
measurement provenance (machine, macOS, mlx version, measured date) so a `FitReport`
can always show where its non-analytic constants came from. The memory coefficients
(`base_transient_bytes` and the activation/attention terms) are MEASURED -- fit by
ordinary least squares from real train-step marginal peaks (Qwen3-8B-4bit context
sweep) -- and `naive_loss_bytes_per_nv` is an
empirical fit to a persisted benchmark artifact (see its field docstring).
`optimizer_bytes_per_param` is analytic (AdamW: two fp32 moments) and `overhead_frac`
is a fixed safety margin -- those two are the only non-measured constants.
"""
import re
from dataclasses import dataclass
from importlib import resources

from mlx_train_perf.errors import PlanInputError
from mlx_train_perf.memfit.calibration import (
    MLX_ACTIVE_MARGINAL,
    CalibrationFile,
    load_calibration_file,
)

_PACKAGE = "mlx_train_perf.plan"
_DATA_FILE = "calibration_data.json"

# The mlx versions the STOCK attention term (`attn_bytes_per_head_token2`, the quadratic
# O(N^2) SDPA-backward coefficient) was measured on. From mlx 0.32.4, stock attention
# memory changed in both passes for calls without an array mask (causal or no mask), so
# for those calls the quadratic term likely over-states the peak at long context. Kept
# apart from `_compat.VERIFIED_MLX_VERSIONS`: a version can be kernel-verified without this
# coefficient being re-measured on it.
STOCK_ATTENTION_CALIBRATED_MLX_VERSIONS: frozenset[str] = frozenset({"0.31.2", "0.32.0"})

# The first mlx release whose stock attention memory changed (see above).
_LINEAR_STOCK_BACKWARD_MLX: tuple[int, int, int] = (0, 32, 4)


def _release_triple(mlx_version: str) -> tuple[int, int, int] | None:
    """The leading `major.minor.patch` of a version string as ints ("0.33.0.dev1" ->
    (0, 33, 0)), or None when it does not start with three numeric parts."""
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", mlx_version)
    if match is None:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def stock_attention_calibration_note(mlx_version: str) -> str | None:
    """The warning text for a stock-attention estimate on `mlx_version`, or None when
    that version is one the stock attention term was calibrated on. Only from mlx 0.32.4
    on does the text name a direction: likely an over-statement for causal attention; for
    no mask, per the MLX source, not measured. For any other uncalibrated version it says
    only that the term was not calibrated there."""
    if mlx_version in STOCK_ATTENTION_CALIBRATED_MLX_VERSIONS:
        return None
    calibrated = " and ".join(sorted(STOCK_ATTENTION_CALIBRATED_MLX_VERSIONS))
    head = (f"the stock attention memory term was calibrated on mlx {calibrated}; the "
            f"installed mlx is {mlx_version}")
    release = _release_triple(mlx_version)
    if release is not None and release >= _LINEAR_STOCK_BACKWARD_MLX:
        return (f"{head}. mlx 0.32.4 changed stock attention's memory behavior in both "
                "passes for calls without an array mask, so for causal attention or no "
                "mask this estimate likely over-states the peak at long context.")
    return f"{head}, on which it was not calibrated, so this estimate may be off."


@dataclass(frozen=True, slots=True, kw_only=True)
class Calibration:
    # Fixed per-run framework/base transient (MLX runtime + model buffers) that does not
    # scale with seq -- a real ~1.5 GB floor, measured, not the tiny analytic lora/opt terms.
    base_transient_bytes: float
    # Linear activation memory, bytes per (token * hidden * layer). gc-aware: `_ckpt` is the
    # grad_checkpoint=True case (only layer-boundary residuals stored); `_full` is
    # grad_checkpoint=False (every layer's forward activations stored, ~45x larger).
    act_bytes_per_token_hidden_layer_ckpt: float
    act_bytes_per_token_hidden_layer_full: float
    # Quadratic attention-backward memory, bytes per (head * seq^2). ONE layer for BOTH gc
    # settings (on the calibrated mlx versions the O(N^2) SDPA backward materializes one
    # (N,N) at a time as the backward walks the stack; from mlx 0.32.4 stock attention
    # memory changed in both passes for calls without an array mask, causal or no mask,
    # and this term likely over-states those). bf16-calibrated (dtype folded into the
    # coefficient). Used by the STOCK attention branch (`TrainConfig.attention == "stock"`).
    attn_bytes_per_head_token2: float
    # Linear flash-attention-backward memory, bytes per (head * seq), SPLIT BY LOSS ARM
    # (0.6.0). Used by the FLASH branch (`attention == "flash"`), which replaces the
    # O(N^2) quadratic term with the analytic O(N.D) saved state (O + logsumexp) PLUS one
    # of these fitted linear live-transient coefficients. bf16-calibrated (dtype folded
    # in). Each is fit by 1-variable residual OLS over ITS OWN loss arm's flash
    # train-step marginal peaks, holding base/a_lin fixed from the stock calibration (the
    # x_flash = batch.heads.seq driver is an exact scalar multiple of the
    # linear-activation driver at fixed model shape, so a joint fit is rank-deficient --
    # see estimate.fit_memory_coeffs). Driver form settled from the T13 single-op scaling:
    # backward saved state grows O(N) (single-op 2048->4096 == exactly 2.0x); the
    # 4096->8192 super-linearity is a confirmed budget-bounded dispatch-split additive,
    # not a growth-law change, so the planner models a pure linear term.
    #
    # `_kernel` is the fused-loss (impl="kernel") arm. `_stock` is the stock-CE arm: the
    # bench's stock arm runs mlx-lm's own materialized-logits cross-entropy with the
    # KERNEL loss's tiny analytic term subtracted at fit time, so the stock coefficient
    # ABSORBS the stock loss's live transients on top of the flash transient -- it is the
    # worst measured arm and serves the planner's chunked/naive flash routes
    # conservatively (see estimate._attention_bytes). The 0.5.0 schema's single
    # `attn_bytes_per_head_token_flash` was the envelope over BOTH arms pooled, which
    # over-predicted the fused arm by 1.41-1.57x; the split removes that conservatism
    # from the fused arm without touching the stock arm.
    attn_bytes_per_head_token_flash_kernel: float
    attn_bytes_per_head_token_flash_stock: float
    # AdamW analytic: two fp32 moments per trainable param == 8 bytes/param (not fitted).
    optimizer_bytes_per_param: float
    overhead_frac: float
    # Bytes per (row, vocab) element for the naive loss impl's base term (before the
    # separate d_w term). This is an EMPIRICAL FIT to a single measured production-shape
    # anchor: a measured production-shape gate at n=8192, V=151936, D=4096, bf16 hidden,
    # trainable head, marginal_peak_gb=18.547 (GiB). Converting to bytes
    # (~19,914,689,610) and holding the d_w term (V*D*4*2 = 4,978,638,848) fixed, the
    # remainder divided by n*V = 1,244,659,712 gives ~12.0 bytes per (n, V) pair.
    #
    # This is NOT a validated buffer-by-buffer decomposition. At this exact anchor shape
    # 2*D == n, so V*D*4*2 == n*V*4 exactly -- the split between "the d_w term" and "the
    # n*V coefficient" is numerically unidentifiable from this one point alone. The fit
    # also does not extrapolate linearly to other n: the sibling n=2048 measurement (same
    # code path) is marginal_peak_gb=4.057,
    # while this coefficient plus the fixed d_w term predicts ~8.11 GiB there -- about
    # 2x too high. At n=8192 (this project's flagship shape) the estimate is accurate;
    # at smaller n it over-predicts the naive path's cost, which is the conservative
    # (safe) direction for a planner steering callers away from naive.
    naive_loss_bytes_per_nv: float
    provenance: dict[str, str]


_FIELDS = ("base_transient_bytes", "act_bytes_per_token_hidden_layer_ckpt",
           "act_bytes_per_token_hidden_layer_full", "attn_bytes_per_head_token2",
           "attn_bytes_per_head_token_flash_kernel", "attn_bytes_per_head_token_flash_stock",
           "optimizer_bytes_per_param", "overhead_frac", "naive_loss_bytes_per_nv")


def calibration_from_file(cal: CalibrationFile) -> Calibration:
    """The LoRA planner's `Calibration` from a memfit calibration file; every one of the
    nine coefficients is required."""
    missing = [name for name in _FIELDS if name not in cal.coefficients]
    if missing:
        raise PlanInputError(f"calibration file lacks coefficients {missing}")
    c = cal.coefficients
    return Calibration(
        base_transient_bytes=c["base_transient_bytes"],
        act_bytes_per_token_hidden_layer_ckpt=c["act_bytes_per_token_hidden_layer_ckpt"],
        act_bytes_per_token_hidden_layer_full=c["act_bytes_per_token_hidden_layer_full"],
        attn_bytes_per_head_token2=c["attn_bytes_per_head_token2"],
        attn_bytes_per_head_token_flash_kernel=c["attn_bytes_per_head_token_flash_kernel"],
        attn_bytes_per_head_token_flash_stock=c["attn_bytes_per_head_token_flash_stock"],
        optimizer_bytes_per_param=c["optimizer_bytes_per_param"],
        overhead_frac=c["overhead_frac"],
        naive_loss_bytes_per_nv=c["naive_loss_bytes_per_nv"],
        provenance=dict(cal.provenance),
    )


def load_calibration() -> Calibration:
    return calibration_from_file(load_calibration_file(
        resources.files(_PACKAGE).joinpath(_DATA_FILE), expect_quantity=MLX_ACTIVE_MARGINAL))
