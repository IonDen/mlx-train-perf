"""The loss adapter on whichever mlx-lm is installed: qwen3_5 against mlx-lm's own loss,
and the qwen3 path pinned as it was.

The qwen3_5 checks compare `make_loss_fn` with mlx-lm's `default_loss` on the same tiny
model and batch, loss and every gradient, tied and untied, so they hold on any mlx-lm
whose qwen3_5 tree and head the adapter still reads correctly and fail on one where it
does not. The qwen3 checks pin the module-path match, the trunk and the head objects, and
that nothing in the loss path depends on the installed mlx-lm version. Tiny synthetic
models only; nothing is loaded.
"""
from typing import Any

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

pytest.importorskip("mlx_lm")

from mlx_lm.models import qwen3
from mlx_lm.tuner import trainer
from qwen35_tiny import tiny_qwen35

from mlx_train_perf.adapters import mlx_lm as adapter
from mlx_train_perf.adapters.mlx_lm import make_loss_fn, split_model
from mlx_train_perf.errors import AdapterError

_LENGTHS = [[0, 12], [3, 7]]
# The smallest bounds above the largest gaps measured in this module (see each test).
_LOSS_TOL = 2e-6
# _GRAD_TOL: inherited 3e-6, about 25x qwen3's measured 1.19e-07 at seed 0; qwen3 has
# no seed sweep, so it is not tightened.
_GRAD_TOL = 3e-6
# qwen3_5 only: the largest gradient gap, as a fraction of the stock loss's largest
# gradient entry. About 1.5x the largest ratio measured over seeds 0 to 99, tied and
# untied, on mlx-lm 0.31.3 and 0.32.2 (see the test).
_QWEN35_GRAD_RTOL = 4e-6


def _tiny_qwen3(*, tie_word_embeddings: bool) -> Any:
    args = qwen3.ModelArgs(
        model_type="qwen3", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=256, rms_norm_eps=1e-5,
        rope_theta=10000.0, tie_word_embeddings=tie_word_embeddings,
        head_dim=16, max_position_embeddings=64,
    )
    mx.random.seed(0)
    model = qwen3.Model(args)
    mx.eval(model.parameters())
    return model


def _batch(vocab: int) -> tuple[mx.array, mx.array]:
    mx.random.seed(1)
    return mx.random.randint(0, vocab, (2, 12)), mx.array(_LENGTHS)


def _loss_and_grads(model: Any, loss: Any, batch: mx.array, lengths: mx.array) -> Any:
    (value, ntoks), grads = nn.value_and_grad(model, loss)(model, batch, lengths)
    mx.eval(value, ntoks, grads)
    return value, ntoks, dict(tree_flatten(grads))


def _max_grad_gap(ours: dict[str, mx.array], stock: dict[str, mx.array]) -> float:
    assert ours.keys() == stock.keys()
    return max(mx.abs(ours[k] - stock[k]).max().item() for k in stock)


# ---------------------------------------------------------------------------
# qwen3_5: loss and gradients equal mlx-lm's own loss, tied and untied
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_qwen35_loss_and_gradients_match_mlx_lm_default_loss(tied: bool) -> None:
    # Catches: the qwen3_5 head lookup reading a different array from the one mlx-lm
    # projects with (a copy, a stale snapshot, the embedding for an untied model), which
    # leaves the head's gradient wrong or missing; or a trunk that is not the one mlx-lm
    # runs. Holds on any mlx-lm whose qwen3_5 tree the adapter reads correctly.
    model = tiny_qwen35(tie_word_embeddings=tied)
    batch, lengths = _batch(128)
    ours = _loss_and_grads(model, make_loss_fn(model, impl="chunked"), batch, lengths)
    stock = _loss_and_grads(model, trainer.default_loss, batch, lengths)
    assert int(ours[1].item()) == int(stock[1].item())
    # Measured on mlx 0.32.5, fp32, M1 Max, three repeats each, this seed: loss gap 0.0
    # (tied and untied); max gradient gap / largest stock gradient entry =
    #   mlx-lm 0.31.3: 1.311e-06 / 4.159 = 3.15e-07 tied, 2.384e-06 / 7.736 = 3.08e-07 untied;
    #   mlx-lm 0.32.2: 1.252e-06 / 4.160 = 3.01e-07 tied, 3.338e-06 / 7.736 = 4.31e-07 untied.
    # The gap is fp32 rounding that scales with the gradient (a few ulp at the largest
    # entry), so the bound is relative. Over 100 seeds (model seed s, batch seed s + 1)
    # the largest ratio is 1.62e-06 tied / 2.11e-06 untied on 0.31.3 and 2.65e-06 tied /
    # 2.54e-06 untied on 0.32.2; absolute gaps there reach 5.5e-06. A one-line bug,
    # the hidden state cast to bfloat16 before the head, gives 1.567e-02 tied / 2.640e-03
    # untied (ratio 3.8e-03 / 3.4e-04).
    # Per-key floor: the bound is relative to the largest entry over all keys, and the
    # smallest key's max |g| is dt_bias's, 1.22e-04 untied, so losing that key alone
    # is red by about 4x, while an error under about 25% in that one key alone passes.
    assert abs(ours[0].item() - stock[0].item()) < _LOSS_TOL
    gap = _max_grad_gap(ours[2], stock[2])
    scale = max(mx.abs(g).max().item() for g in stock[2].values())
    assert gap < _QWEN35_GRAD_RTOL * scale


def test_qwen35_sharded_head_is_refused_not_misread() -> None:
    # Catches: a head lookup that accepts any module with a `weight` -- a head sharded
    # across a distributed group (which newer mlx-lm `shard()` produces for untied
    # qwen3_5) would then feed the loss a slice of the vocabulary with no error.
    from mlx.nn.layers.distributed import shard_linear  # noqa: PLC0415

    model = tiny_qwen35(tie_word_embeddings=False)
    group = mx.distributed.init()
    model.language_model.lm_head = shard_linear(
        model.language_model.lm_head, "all-to-sharded", group=group
    )
    with pytest.raises(AdapterError, match="unsupported head module type"):
        make_loss_fn(model, impl="chunked")


# ---------------------------------------------------------------------------
# qwen3: the measured path, unchanged
# ---------------------------------------------------------------------------


def test_supported_family_module_paths_are_unchanged() -> None:
    # Catches: a module path added, dropped or rewritten in the family match (for
    # example a prefix match), which would change which models take the measured path.
    assert adapter._SUPPORTED_FAMILIES == {
        "llama": "mlx_lm.models.llama",
        "qwen2": "mlx_lm.models.qwen2",
        "qwen3": "mlx_lm.models.qwen3",
        "qwen3_5": "mlx_lm.models.qwen3_5",
    }


def test_qwen3_subclass_from_another_module_is_refused() -> None:
    # Catches: the exact `type(model).__module__` match loosened to isinstance or a
    # prefix test, which would admit a look-alike model into the measured qwen3 path.
    lookalike = type("Model", (qwen3.Model,), {"__module__": "mlx_lm.models.qwen3_moe"})
    model = lookalike(_tiny_qwen3(tie_word_embeddings=False).args)
    with pytest.raises(AdapterError, match="unsupported model architecture"):
        split_model(model)


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_qwen3_trunk_and_head_are_the_model_own_objects(tied: bool) -> None:
    # Catches: the qwen3 split rerouted (through the qwen3_5 accessors, a version branch
    # or a copy), so the trunk is not `model.model` or the head is not the array mlx-lm
    # projects with.
    model = _tiny_qwen3(tie_word_embeddings=tied)
    trunk, head = split_model(model)
    x, _ = _batch(256)
    assert mx.array_equal(trunk(x), model.model(x)).item()
    expected = model.model.embed_tokens.weight if tied else model.lm_head.weight
    assert head.weight is expected  # type: ignore[union-attr]


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_qwen3_loss_and_gradients_match_mlx_lm_default_loss(tied: bool) -> None:
    # Catches: any change to the qwen3 loss path that moves the loss or a gradient away
    # from mlx-lm's own `default_loss` on the same model and batch.
    model = _tiny_qwen3(tie_word_embeddings=tied)
    batch, lengths = _batch(256)
    ours = _loss_and_grads(model, make_loss_fn(model, impl="chunked"), batch, lengths)
    stock = _loss_and_grads(model, trainer.default_loss, batch, lengths)
    assert int(ours[1].item()) == int(stock[1].item())
    # Measured as above: loss gap 0.0 tied / 9.537e-07 untied (2 fp32 ulp at ~5.78), max
    # gradient gap 1.192e-07 tied / 8.196e-08 untied.
    assert abs(ours[0].item() - stock[0].item()) < _LOSS_TOL
    assert _max_grad_gap(ours[2], stock[2]) < _GRAD_TOL


@pytest.mark.parametrize("version", ["0.31.3", "0.32.2", "0.32.9", "unknown"])
def test_qwen3_loss_does_not_depend_on_the_installed_mlx_lm_version(
    monkeypatch: pytest.MonkeyPatch, version: str,
) -> None:
    # Catches: a version check added to the shared loss path (a refusal or a branch keyed
    # on the mlx-lm version), which would change the measured qwen3 path on one side of
    # the range and not the other.
    model = _tiny_qwen3(tie_word_embeddings=False)
    batch, lengths = _batch(256)
    before = make_loss_fn(model, impl="chunked")(model, batch, lengths)
    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_lm_version", lambda: version)
    after = make_loss_fn(model, impl="chunked")(model, batch, lengths)
    mx.eval(before, after)
    assert after[0].item() == before[0].item()
    assert after[1].item() == before[1].item()


def test_qwen3_loss_does_not_read_the_installed_mlx_lm_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Catches: the shared loss path reading the mlx-lm version at all (a branch or a
    # refusal keyed on it). Patching the lookup to return a value cannot see a read
    # whose branches all happen to agree; a lookup that raises can.
    model = _tiny_qwen3(tie_word_embeddings=False)
    batch, lengths = _batch(256)
    before = make_loss_fn(model, impl="chunked")(model, batch, lengths)

    def _no_version_read() -> str:
        raise AssertionError("the loss path read the installed mlx-lm version")

    monkeypatch.setattr("mlx_train_perf._compat._installed_mlx_lm_version", _no_version_read)
    after = make_loss_fn(model, impl="chunked")(model, batch, lengths)
    mx.eval(before, after)
    assert after[0].item() == before[0].item()
