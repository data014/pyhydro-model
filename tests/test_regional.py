"""Regional pretraining: model refactor, NSE* loss, pair windows, stacked region tensors, stage-2 loading."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from model.features import make_tensors  # noqa: E402
from model.model import DiscretizedLSTM  # noqa: E402
from model.regional import (  # noqa: E402
    MODEL_NAME,
    RegionRunConfig,
    METRICS,
    RegionTarget,
    gauge_metrics,
    nse_star_weights,
    pair_windows,
    region_loss,
    results_table,
    summary_table,
)


def _model(areas, n_dynamic=4, **kw):
    return DiscretizedLSTM(n_dynamic=n_dynamic, n_static=0, hidden_size=8, head_sizes=[8], dropout=0.0,
                           gauge_aggregation="area_weighted", unit_area_km2=np.asarray(areas, float),
                           catchment_area_km2=float(np.sum(areas)), **kw)


def test_unit_yield_matches_forward_and_to_cms_is_area_over_86_4():
    torch.manual_seed(0)
    areas = [100.0, 2500.0, 40.0]
    model = _model(areas).eval()
    dynamic = torch.randn(3, 5, 2, 4)                                   # [G, B, L, F]
    total, contribution = model(dynamic, torch.zeros(3, 0))
    q = model.unit_yield(dynamic.reshape(15, 2, 4)).reshape(3, 5)
    assert torch.allclose(model.to_cms.squeeze(-1), torch.tensor(areas) / 86.4)
    assert torch.allclose(contribution, q * model.to_cms, rtol=1e-5)
    assert torch.allclose(total, contribution.sum(0))


def test_pair_windows_picks_gauge_and_days():
    n_gauges, n_days = 3, 20
    values = (100 * torch.arange(n_gauges)[:, None] + torch.arange(n_days)[None]).float()   # value = 100 g + d
    dynamic = values[..., None]                                                            # [G, T, 1]
    gauges, days = torch.tensor([2, 0, 1]), torch.tensor([10, 5, 19])
    x = pair_windows(dynamic, torch.zeros(n_gauges, 0), gauges, days, seq_length=3, include_target_day=True)
    assert x.shape == (3, 3, 1)
    assert x[:, :, 0].tolist() == [[208, 209, 210], [3, 4, 5], [117, 118, 119]]
    x = pair_windows(dynamic, torch.zeros(n_gauges, 0), gauges, days, seq_length=1, include_target_day=False)
    assert x[:, 0, 0].tolist() == [209, 4, 118]                                           # day d - 1


def test_nse_star_weights_and_loss():
    observed = np.array([[1.0, 3.0, 1.0, 3.0], [10.0, 30.0, 10.0, 30.0]])
    mask = np.array([[True, True, True, True], [True, True, False, False]])
    target = RegionTarget(observed_cms=observed, has_observation=mask, split_masks={"train": mask})
    to_cms = np.array([1.0, 10.0])                    # both gauges: specific discharge 1 / 3 mm/day, std 1
    weights = nse_star_weights(target, to_cms)
    assert np.allclose(weights, 1 / 1.1 ** 2)
    pred, obs = torch.tensor([2.0, 0.0]), torch.tensor([1.0, 0.0])
    w = torch.tensor([4.0, 1.0])
    assert region_loss("nse_star", pred, obs, torch.tensor([1.0, 1.0]), w).item() == pytest.approx(2.0)
    assert region_loss("mae", pred, obs, torch.tensor([10.0, 1.0]), w).item() == pytest.approx(5.0)


def test_gauge_metrics_scores_only_that_split():
    observed = np.array([[1.0, 2.0, 3.0, 4.0, 50.0], [5.0, 5.0, 5.0, 9.0, 7.0]])
    test = np.array([[True, True, True, True, False], [True, False, False, False, False]])   # gauge 1: one day
    train = np.array([[False] * 4 + [True]] * 2)
    target = RegionTarget(observed_cms=observed, has_observation=test | train,
                          split_masks={"train": train, "test": test})
    predicted = observed.copy()
    predicted[0, 4] = 0.0                                                    # a training-day error: not counted
    metrics = gauge_metrics(predicted, target, "test")
    assert list(metrics.columns) == ["n_obs", *METRICS]
    assert metrics.loc[0, "NSE"] == pytest.approx(1.0) and metrics.loc[0, "PBIAS_pct"] == pytest.approx(0.0)
    assert metrics.loc[0, "n_obs"] == 4 and metrics.loc[1, "n_obs"] == 1 and metrics.loc[1, METRICS].isna().all()


def test_results_table_per_seed_ensemble_and_summary():
    codes = ["A", "B"]
    seed1 = gauge_metrics(np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]),
                          RegionTarget(np.array([[1.0, 2.0, 4.0], [2.0, 4.0, 6.0]]), None,
                                       {"test": np.ones((2, 3), bool)}), "test").set_index(pd.Index(codes))
    table = results_table(codes + ["C"], {"A": "a"}, {"A": 1.0}, {"A": 3, "B": 3}, {1: seed1}, n_seeds=2,
                          ensemble=seed1)
    assert table.columns[:4].tolist() == ["Gauge_ID", "name", "area_km2", "n_test_obs"]
    assert {"NSE_s1", "NSE_s2", "NSE_ens", "KGE_ens", "PBIAS_pct_s1", "RMSE_ens"} <= set(table.columns)
    assert table["NSE_s2"].isna().all() and table.loc[2, "NSE_s1":].isna().all()      # failed seed, skipped gauge
    assert table.loc[1, "NSE_ens"] == pytest.approx(1.0)
    summary = summary_table(table).set_index("column")
    assert summary.loc["NSE_ens", "n_gauges"] == 2 and "NSE_s2" in summary.index and "n_test_obs" not in summary.index


def test_region_config_matches_lags_runner():
    run_cfg = RegionRunConfig(basin="4")
    cfg = run_cfg.gauge_config("LLSTM", "001-X", seed=1)
    assert run_cfg.epochs == 30 and cfg.batch_size == 256 and run_cfg.loss == "nse_star"
    assert cfg.model_name == MODEL_NAME and cfg.unit_level == "gauge" and not cfg.use_static_features
    assert cfg.seq_length == 1 and cfg.include_target_day and len(cfg.lag_days) == 364
    assert set(cfg.splits) == {"train", "test"}
    assert run_cfg.run_dir.name == "regional" and run_cfg.run_dir.parent.name == "models"
    with pytest.raises(AssertionError):
        RegionRunConfig(basin="4", models=("DLSTM",))


def test_seq_config_matches_basin_runner():
    from model.basin_runner import BasinRunConfig

    run_cfg = RegionRunConfig(basin="4", inputs="seq")
    cfg = run_cfg.gauge_config("LLSTM", "001-X", seed=1)
    local = BasinRunConfig(basin="4").gauge_config("LLSTM", "001-X", seed=1)
    assert cfg.seq_length == 365 and not cfg.include_target_day and cfg.lag_days == [] and cfg.warmup_days == 365
    assert cfg.dynamic_feature_names == local.dynamic_feature_names and cfg.splits == local.splits
    assert cfg.model_name == "LLSTM-regional-seq" == run_cfg.model_label and not cfg.use_static_features
    assert run_cfg.run_dir.name == "regional_seq" and run_cfg.results_path().name.startswith("LLSTM-regional-seq_")
    lags = run_cfg.other_variant()
    assert lags.inputs == "lags" and lags.run_dir.name == "regional" and lags.model_label == MODEL_NAME
    assert RegionRunConfig(basin="4").inputs == "lags"                                  # default unchanged
    with pytest.raises(AssertionError):
        RegionRunConfig(basin="4", inputs="daily")


def test_pair_windows_full_year_before_the_target_day():
    dynamic = torch.arange(800, dtype=torch.float32).repeat(2, 1)[..., None]           # value = day index
    x = pair_windows(dynamic, torch.zeros(2, 0), torch.tensor([1]), torch.tensor([700]), 365, False)
    assert x.shape == (1, 365, 1) and x[0, 0, 0] == 700 - 365 and x[0, -1, 0] == 699


def test_stacked_region_through_make_tensors():
    run_cfg = RegionRunConfig(basin="4", precip_lags=3)
    cfg = run_cfg.gauge_config("LLSTM", "001-X", seed=1)
    n_gauges, n_days = 3, 30
    split = np.array(["train"] * 20 + ["test"] * 10)
    rng = np.random.default_rng(0)
    data = SimpleNamespace(n_units=n_gauges, n_days=n_days, split_of_day=split,
                           dynamic_raw=rng.random((n_gauges, n_days, 3), dtype="float32"),
                           static=np.zeros((n_gauges, 0), "float32"))
    observed = rng.random((n_gauges, n_days))
    train = (split == "train")[None].repeat(n_gauges, 0)
    target = RegionTarget(observed_cms=observed, has_observation=np.ones_like(train),
                          split_masks={"train": train, "test": ~train})
    inputs = make_tensors(data, target, cfg)
    assert inputs.dynamic_tensor.shape == (n_gauges, n_days, 3 + 3)
    assert inputs.target_tensor.shape == (n_gauges, n_days) and inputs.train_mask_tensor.shape == (n_gauges, n_days)
    train_rows = inputs.dynamic_tensor[:, :20].reshape(-1, 6)            # one scaler over every gauge's train days
    assert torch.allclose(train_rows.mean(0), torch.zeros(6), atol=1e-5)


def test_regional_weights_load_into_one_gauge_model():
    regional = _model([100.0, 200.0, 300.0])
    single = _model([500.0])
    state = {k: v for k, v in regional.state_dict().items() if k != "to_cms"}
    missing, unexpected = single.load_state_dict(state, strict=False)
    assert missing == ["to_cms"] and not unexpected
    assert torch.equal(single.encoder.weight_ih_l0, regional.encoder.weight_ih_l0)
