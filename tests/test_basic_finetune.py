"""Full and head-only fine-tuning: which weights move, 0 epochs = the regional model, the epoch choice, the split."""
import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from experiments.basic_finetune import full_finetune, head_finetune  # noqa: E402
from experiments.basic_finetune.common import (  # noqa: E402
    choose_epochs,
    finetune_gauge,
    fit,
    split_train_days,
    validation_curve,
)
from experiments.basic_finetune.config import FULL, HEAD  # noqa: E402
from model.model import DiscretizedLSTM  # noqa: E402
from model.training import DEVICE  # noqa: E402

VAL_YEAR = ("2002-01-01", "2002-06-30")
METHODS = [(full_finetune.set_trainable, FULL), (head_finetune.set_trainable, HEAD)]


def _model(seed=0):
    torch.manual_seed(seed)
    areas = np.array([100.0, 2500.0])
    return DiscretizedLSTM(n_dynamic=3, n_static=0, hidden_size=6, head_sizes=[], dropout=0.0,
                           gauge_aggregation="area_weighted", unit_area_km2=areas,
                           catchment_area_km2=float(areas.sum()), initial_forget_bias=3.0).to(DEVICE).eval()


@pytest.fixture
def run():
    """A RegionalRun stand-in: 2 gauges, train 2001-01 .. 2002-06, test afterwards, 10-day windows."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2001-01-01", "2002-12-31")
    observed = rng.gamma(2.0, 5.0, (2, len(dates)))
    has_window, is_train = np.arange(len(dates)) >= 9, np.asarray(dates <= VAL_YEAR[1])
    masks = {"train": np.stack([has_window & is_train] * 2), "test": np.stack([~is_train] * 2)}
    inputs = SimpleNamespace(dynamic_tensor=torch.tensor(rng.normal(size=(2, len(dates), 3)), dtype=torch.float32),
                             static_tensor=torch.zeros(2, 0), seq_length=10,
                             target_tensor=torch.tensor(observed, dtype=torch.float32))
    return SimpleNamespace(inputs=inputs, weights=np.array([1.0, 1.0]), days=np.flatnonzero(has_window),
                           data=SimpleNamespace(dates=dates, n_days=len(dates)),
                           run_cfg=SimpleNamespace(loss="nse_star"),
                           target=SimpleNamespace(observed_cms=observed, split_masks=masks))


@pytest.mark.parametrize("set_trainable, default, frozen", [(*METHODS[0], []), (*METHODS[1], ["encoder"])])
def test_only_the_intended_weights_move(run, set_trainable, default, frozen):
    base = _model()
    model = fit(set_trainable(copy.deepcopy(base)), run, 0, np.arange(50, 200), 2, replace(default, lr=1e-2))
    for (name, before), after in zip(base.named_parameters(), model.parameters()):
        is_frozen = name.split(".")[0] in frozen
        assert torch.equal(before, after) == is_frozen, name


def test_trainable_counts():
    count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)  # noqa: E731
    model = _model()
    assert count(full_finetune.set_trainable(model)) == sum(p.numel() for p in model.parameters())
    assert count(head_finetune.set_trainable(model)) == 6 + 1                        # w [H] and b


@pytest.mark.parametrize("set_trainable, default", METHODS)
def test_zero_epochs_is_the_regional_model(run, set_trainable, default):
    result = finetune_gauge({1: _model(1), 2: _model(2)}, set_trainable, run, 0, replace(default, epochs=0))
    for i in (1, 2):
        np.testing.assert_array_equal(result["finetuned"][i], result["regional"][i])


def test_choose_epochs_averages_the_seeds():
    assert choose_epochs([[0.5, 0.9, 0.6], [0.5, 0.0, 0.6]]) == 2                   # not seed 1's favourite, 1
    assert choose_epochs([[0.7, 0.6, 0.5]]) == 0                                     # keep the regional model
    assert choose_epochs([[0.1, 0.4, 0.4]]) == 1                                     # tie: the earlier epoch
    with pytest.raises(AssertionError):
        choose_epochs([[np.nan, np.nan]])


def test_validation_year_is_separate_and_test_days_are_never_used(run):
    fit_days, val_days = split_train_days(run, 0, VAL_YEAR)
    train = np.flatnonzero(run.target.split_masks["train"][0])
    assert fit_days.max() < val_days.min()
    np.testing.assert_array_equal(np.concatenate([fit_days, val_days]), train)
    assert not run.target.split_masks["test"][0][train].any()
    with pytest.raises(AssertionError):
        split_train_days(run, 0, ("2010-01-01", "2010-12-31"))


def test_test_discharge_cannot_change_the_result(run):
    """Corrupting the test record leaves the chosen epochs and the predictions unchanged."""
    cfg = replace(HEAD, max_epochs=3, val_year=VAL_YEAR, lr=1e-2)
    first = finetune_gauge({1: _model()}, head_finetune.set_trainable, run, 0, cfg)
    test_days = run.target.split_masks["test"]
    run.target.observed_cms[test_days] = 1e6
    run.inputs.target_tensor[torch.from_numpy(test_days)] = 1e6
    second = finetune_gauge({1: _model()}, head_finetune.set_trainable, run, 0, cfg)
    assert first["epochs"] == second["epochs"]
    np.testing.assert_array_equal(first["finetuned"][1], second["finetuned"][1])


def test_validation_curve_has_the_start_and_every_epoch(run):
    base = _model()
    before = {k: v.clone() for k, v in base.state_dict().items()}
    fit_days, val_days = split_train_days(run, 0, VAL_YEAR)
    curve = validation_curve(base, full_finetune.set_trainable, run, 0, fit_days, val_days,
                             replace(FULL, max_epochs=3))
    assert len(curve) == 4 and np.isfinite(curve).all()
    assert all(torch.equal(v, base.state_dict()[k]) for k, v in before.items())      # the regional model is untouched


def test_partial_run_needs_its_own_folder():
    with pytest.raises(SystemExit):
        full_finetune.main(["--gauges", "001-CDBNG"])
