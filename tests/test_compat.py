import tomllib
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from mlx_train_perf._compat import (
    VERIFIED_MLX_VERSIONS,
    _installed_mlx_version,
    check_mlx_verified,
)
from mlx_train_perf.errors import MlxTrainPerfError, UnverifiedMlxError


def test_verified_list_contains_the_spike_version() -> None:
    assert "0.31.2" in VERIFIED_MLX_VERSIONS


def test_verified_list_contains_the_0_2_0_bump_version() -> None:
    """0.2.0 T1: mlx 0.32.0 joins the allowlist ONLY after the full 0.1.0 kernel-contract
    re-verification (metal lane + parity pins + regpressure ceilings) passes on it."""
    assert "0.32.0" in VERIFIED_MLX_VERSIONS


def test_installed_mlx_is_verified() -> None:
    """The dev environment must always run a kernel-verified mlx — a bump without the
    re-verification ritual (and allowlist entry) fails here before anything else does."""
    assert _installed_mlx_version() in VERIFIED_MLX_VERSIONS


def test_current_mlx_passes_when_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_version", lambda: "0.31.2")
    check_mlx_verified(allow_unverified=False)  # must not raise


def test_mlx_0_32_4_is_refused_without_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """mlx 0.32.4 changed the recurrent path's numerics against an fp64 reference, so it is
    not kernel-verified: the kernel impl needs the `allow_unverified_mlx` opt-in there.
    Goes red if 0.32.4 is added to the allowlist without the re-verification."""
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_version", lambda: "0.32.4")
    with pytest.raises(UnverifiedMlxError) as ei:
        check_mlx_verified(allow_unverified=False)
    assert "0.32.4" in str(ei.value)


def test_mlx_0_32_5_passes_the_loss_and_attention_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """mlx 0.32.5 is verified for the fused loss, flash attention, packing and the planner.
    Goes red if 0.32.5 is missing from the allowlist, or if this gate is switched to the
    narrower GatedDelta set."""
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_version", lambda: "0.32.5")
    check_mlx_verified(allow_unverified=False)  # must not raise


def test_unlisted_mlx_raises_with_list_and_override_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_version", lambda: "0.99.0")
    with pytest.raises(UnverifiedMlxError) as ei:
        check_mlx_verified(allow_unverified=False)
    msg = str(ei.value)
    assert "0.99.0" in msg and "0.31.2" in msg and "allow_unverified_mlx" in msg  # noqa: PT018


def test_override_permits_unlisted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_version", lambda: "0.99.0")
    check_mlx_verified(allow_unverified=True)  # must not raise


def test_guard_extra_and_dev_group_pin_the_same_exact_mlx_guard() -> None:
    """mlx-guard is pre-1.0 and its reports are readable only by the version that wrote
    them, so the `guard` extra and the dev group (the `--run-guard` lane) carry one exact
    pin. Goes red if either drifts, or is loosened to a range. The dev entry is found by
    its requirement name, so a neighbour such as `mlx-guardian` is not taken for it."""
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    guard_extra = pyproject["project"]["optional-dependencies"]["guard"]
    dev_guard = [
        r for r in pyproject["dependency-groups"]["dev"] if Requirement(r).name == "mlx-guard"
    ]
    assert guard_extra == ["mlx-guard==0.3.0"]
    assert dev_guard == ["mlx-guard==0.3.0"]


def _pyproject() -> dict[str, Any]:
    return tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )


def _specifier(requirements: list[str], name: str) -> SpecifierSet:
    matches = [Requirement(r) for r in requirements if Requirement(r).name == name]
    assert len(matches) == 1, f"expected exactly one {name} requirement in {requirements}"
    return matches[0].specifier


@pytest.mark.parametrize(
    ("version", "admitted"),
    [
        ("0.31.2", False),
        ("0.32.0", True),
        ("0.32.1", False),
        ("0.32.2", False),
        ("0.32.3", False),
        ("0.32.4", False),
        ("0.32.5", True),
        ("0.32.6", False),
        ("0.33.0", False),
        # Post-releases and four-segment releases of an excluded or capped version.
        ("0.32.1.post1", False),
        ("0.32.4.post1", False),
        ("0.32.4.1", False),
        ("0.32.5.post1", False),
        ("0.32.5.1", False),
        # The documented residual: no range can exclude a post-release of the floor, so
        # the runtime gate refuses it instead.
        ("0.32.0.post1", True),
    ],
)
def test_core_mlx_specifier_admits_exactly_the_verified_0_32_versions(
    version: str, admitted: bool
) -> None:
    """Fresh installs must resolve only an mlx the kernel contract is verified on: 0.32.0
    or 0.32.5. Goes red if the requirement is loosened to a plain range (a fresh install
    could then pick up 0.32.4, which changed the recurrent path's numerics), if either
    verified version is dropped, or if a `!=X` exclusion lets `X.post1` back in (a plain
    `!=0.32.4` admits 0.32.4.post1 and 0.32.4.1, and `<0.32.6` admits 0.32.5.post1, all of
    which the runtime gate refuses)."""
    spec = _specifier(_pyproject()["project"]["dependencies"], "mlx")
    assert spec.contains(version) is admitted


@pytest.mark.parametrize("version", ["0.32.4rc1", "0.32.6rc1"])
def test_core_mlx_specifier_refuses_unverified_prereleases_even_when_allowed(
    version: str,
) -> None:
    """A resolver run with pre-releases enabled must still not pick an unverified mlx.
    Goes red if a `!=X` exclusion lets `Xrc1` back in (a plain `!=0.32.4` admits 0.32.4rc1)
    or if the cap is widened past 0.32.5."""
    spec = _specifier(_pyproject()["project"]["dependencies"], "mlx")
    assert spec.contains(version, prereleases=True) is False


def test_every_core_mlx_version_admitted_in_0_32_is_kernel_verified() -> None:
    """Every version the core requirement admits must pass the gate without the override.
    Goes red if the requirement and `VERIFIED_MLX_VERSIONS` drift apart, for example a
    widened range that admits a version the allowlist does not hold."""
    spec = _specifier(_pyproject()["project"]["dependencies"], "mlx")
    candidates = [f"0.32.{patch}" for patch in range(7)]
    admitted = [v for v in candidates if spec.contains(v)]
    assert admitted, f"core mlx requirement admits no 0.32 version: {spec}"
    unverified = [v for v in admitted if v not in VERIFIED_MLX_VERSIONS]
    assert unverified == [], f"{spec} admits unverified mlx {unverified}"


def _mlx_lm_pin_sources() -> dict[str, list[str]]:
    pyproject = _pyproject()
    return {
        "mlx-lm extra": pyproject["project"]["optional-dependencies"]["mlx-lm"],
        "dev group": pyproject["dependency-groups"]["dev"],
    }


@pytest.mark.parametrize("source", ["mlx-lm extra", "dev group"])
@pytest.mark.parametrize(
    ("version", "admitted"),
    [("0.31.2", False), ("0.31.3", True), ("0.32.0", False), ("0.32.1", False),
     ("0.32.2", True), ("0.32.3", True), ("0.33.0", False)],
)
def test_mlx_lm_pin_admits_0_31_3_and_0_32_2_up_and_stops_below_0_33(
    source: str, version: str, admitted: bool
) -> None:
    """Both pins admit mlx-lm from 0.31.3, leave out 0.32.0 and 0.32.1 (never verified),
    and stop below 0.33, whose models layout the module-path checks and the loader depend
    on. The GatedDelta training gate compares the mirrored sources at enable time, so an
    admitted 0.32.x with changed code is refused there. Goes red if the floor moves,
    either exclusion is dropped, or the cap is widened or dropped."""
    spec = _specifier(_mlx_lm_pin_sources()[source], "mlx-lm")
    assert spec.contains(version) is admitted


@pytest.mark.parametrize("source", ["mlx-lm extra", "dev group"])
@pytest.mark.parametrize(
    ("version", "admitted"),
    [("4.57.0", False), ("5.0.0", True), ("5.12.0", True), ("5.13.0", False)],
)
def test_transformers_pin_stops_below_5_13(source: str, version: str, admitted: bool) -> None:
    """transformers 5.13 breaks `import mlx_lm` (AutoTokenizer.register with a string class
    name). Goes red if the <5.13 cap is widened or dropped in either place."""
    spec = _specifier(_mlx_lm_pin_sources()[source], "transformers")
    assert spec.contains(version) is admitted


def test_mlx_lm_extra_and_dev_group_carry_the_same_pins() -> None:
    """The dev environment must test what the extra promises. Goes red if the mlx-lm or
    transformers specifier in one place drifts from the other."""
    sources = _mlx_lm_pin_sources()
    for name in ("mlx-lm", "transformers"):
        assert _specifier(sources["mlx-lm extra"], name) == _specifier(sources["dev group"], name)


def test_errors_are_package_rooted() -> None:
    assert issubclass(UnverifiedMlxError, MlxTrainPerfError)


@pytest.mark.parametrize("source", ["mlx-lm extra", "dev group"])
@pytest.mark.parametrize("version", ["0.32.0.post1", "0.32.1.post1", "0.32.0.1", "0.32.1rc1"])
def test_mlx_lm_pin_refuses_post_and_pre_releases_of_the_excluded_versions(
    source: str, version: str
) -> None:
    """mlx-lm 0.32.0 and 0.32.1 were never verified, nor were their post-releases or
    pre-releases. Goes red if either exclusion is a plain `!=0.32.0` / `!=0.32.1`, which
    admits `0.32.0.post1`, `0.32.0.1` and (with pre-releases on) `0.32.1rc1`."""
    spec = _specifier(_mlx_lm_pin_sources()[source], "mlx-lm")
    assert spec.contains(version, prereleases=True) is False


def test_requires_python_has_a_floor_and_no_cap() -> None:
    """Goes red if the `<3.15` cap comes back (it blocks installs on a newer Python with
    no error the user can act on) or the 3.11 floor moves."""
    assert _pyproject()["project"]["requires-python"] == ">=3.11"


def test_classifiers_name_python_3_14() -> None:
    """CI runs on 3.14. Goes red if the 3.14 classifier is missing."""
    assert "Programming Language :: Python :: 3.14" in _pyproject()["project"]["classifiers"]


def test_kernel_gate_hint_can_be_set_by_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call site whose own ways out differ passes its hint. Goes red if the hint is
    ignored (the shared default, which names options that call site does not have, is
    printed instead)."""
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_version", lambda: "0.99.0")
    with pytest.raises(UnverifiedMlxError) as ei:
        check_mlx_verified(allow_unverified=False, hint="use impl='reference'.")
    msg = str(ei.value)
    assert "0.99.0" in msg
    assert "use impl='reference'." in msg
    assert "allow_unverified_mlx" not in msg
    assert "impl='chunked'" not in msg


def test_kernel_gate_default_hint_names_the_loss_ways_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loss call site has both the opt-in and the chunked impl. Goes red if the
    default hint loses either."""
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_version", lambda: "0.99.0")
    with pytest.raises(UnverifiedMlxError) as ei:
        check_mlx_verified(allow_unverified=False)
    assert "allow_unverified_mlx=True" in str(ei.value)
    assert "impl='chunked'" in str(ei.value)
