"""Basin runner: gauge selection, results table, and a train / test target without a validation split."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from model.basin_runner import (  # noqa: E402
    SELECTED_FILE,
    TEST_METRICS,
    BasinRunConfig,
    gauge_test_scores,
    per_gauge_test_table,
    results_table,
    select_gauges,
    summarize_history,
)
from model.eval_report import split_scores  # noqa: E402
from model.metrics import score  # noqa: E402
from model.settings import Config  # noqa: E402
from model.target import build_target  # noqa: E402

PERIOD = ("2000-01-01", "2000-01-10")        # 10 days


def _basin(tmp_path, observed_days):
    """outputs/99_test/gauges/{gauges,streamflow}.csv; `observed_days` maps code -> (status, n observed days)."""
    gauges_dir = tmp_path / "99_test" / "gauges"
    gauges_dir.mkdir(parents=True)
    pd.DataFrame([{"station_code": code, "name": f"g{code}", "river": "r", "status": status,
                   "area_km2": 100.0, "n_minis": 3}
                  for code, (status, _) in observed_days.items()]).to_csv(gauges_dir / "gauges.csv", index=False)
    dates = pd.date_range("1999-12-25", "2000-01-20", freq="D")       # wider than the window
    flow = pd.DataFrame({"year": dates.year, "month": dates.month, "day": dates.day})
    inside = (dates >= PERIOD[0]) & (dates <= PERIOD[1])
    for code, (_, n_obs) in observed_days.items():
        values = np.full(len(dates), np.nan)
        values[~inside] = 1.0                                        # outside the window: must not count
        values[np.flatnonzero(inside)[:n_obs]] = 5.0
        flow[code] = values
    flow.to_csv(gauges_dir / "streamflow.csv", index=False)
    return BasinRunConfig(basin="99", outputs_dir=tmp_path, availability_period=PERIOD, models=("LLSTM",))


def test_select_strictly_above_threshold_and_ok_only(tmp_path):
    run_cfg = _basin(tmp_path, {"0002": ("ok", 9), "0001": ("ok", 10), "0003": ("ok", 8),
                                "0004": ("no_snap", 10), "0005": ("ok", 0)})
    selected = select_gauges(run_cfg)
    assert selected["station_code"].tolist() == ["0001", "0002"]        # 80 % exactly is not > 80 %; sorted
    assert selected["availability_pct"].tolist() == [100.0, 90.0]
    on_disk = pd.read_csv(run_cfg.run_dir / SELECTED_FILE, dtype={"station_code": str})
    assert on_disk["station_code"].tolist() == ["0001", "0002"]


def test_select_overwrites_previous_selection(tmp_path):
    run_cfg = _basin(tmp_path, {"0001": ("ok", 10), "0002": ("ok", 9)})
    select_gauges(run_cfg)
    stricter = BasinRunConfig(basin="99", outputs_dir=tmp_path, availability_period=PERIOD,
                              availability_threshold=0.95, models=("LLSTM",))
    select_gauges(stricter)
    on_disk = pd.read_csv(stricter.run_dir / SELECTED_FILE, dtype={"station_code": str})
    assert on_disk["station_code"].tolist() == ["0001"]


def test_summarize_history_final_epoch_and_first_best():
    history = pd.DataFrame({"epoch": [1, 2, 3, 4], "train_nse": [0.1, 0.7, 0.7, 0.5],
                            "train_mae": [9.0, 4.0, 4.0, 5.0]})
    assert summarize_history(history) == {"NSE": 0.5, "MAE": 5.0, "HNSE": 2}


def test_results_table_columns_and_missing_runs():
    scores = {("A", 1): {"NSE": 0.8, "MAE": 3.0, "HNSE": 30}, ("A", 2): {"NSE": 0.7, "MAE": 4.0, "HNSE": 12}}
    table = results_table(["A", "B"], scores, n_seeds=5)
    assert table.columns.tolist() == (["Gauge_ID"] + [f"NSE_s{i}" for i in range(1, 6)]
                                      + [f"MAE_s{i}" for i in range(1, 6)] + [f"HNSE_s{i}" for i in range(1, 6)])
    assert table["Gauge_ID"].tolist() == ["A", "B"]
    assert table.loc[0, "NSE_s2"] == 0.7 and table.loc[0, "HNSE_s1"] == 30
    assert pd.isna(table.loc[0, "NSE_s3"]) and table.loc[1, ["NSE_s1", "MAE_s1", "HNSE_s1"]].isna().all()


def test_split_scores_requested_metrics_or_nan():
    observed, simulated = np.array([1.0, 3.0, 2.0, 6.0]), np.array([1.5, 2.5, 2.0, 5.0])
    scores = split_scores(observed, simulated, TEST_METRICS)
    assert list(scores) == ["NSE", "MAE", "PBIAS_pct"]                       # no KGE
    full = score(observed, simulated)
    assert all(scores[m] == pytest.approx(full[m]) for m in TEST_METRICS)
    assert all(np.isnan(v) for v in split_scores(observed[:1], simulated[:1], TEST_METRICS).values())
    assert all(np.isnan(v) for v in split_scores(np.full(4, 2.0), simulated, TEST_METRICS).values())


def test_gauge_test_scores_per_seed_and_ensemble():
    observed = np.array([1.0, 2.0, 3.0, 4.0, 9.0])
    test = np.array([False, True, True, True, True])                        # day 0 is a training day
    target = SimpleNamespace(observed_cms=observed, split_masks={"test": test})
    predictions = {1: observed - 1, 2: observed + 1}                         # ensemble == observed
    row, ensemble = gauge_test_scores(target, predictions)
    assert row["n_test_obs"] == 4 and np.allclose(ensemble, observed)
    assert row["NSE_ens"] == pytest.approx(1.0) and row["MAE_ens"] == pytest.approx(0.0)
    assert row["MAE_s1"] == pytest.approx(1.0) and row["PBIAS_pct_s2"] > 0
    assert not any(k.startswith("KGE") for k in row)
    assert gauge_test_scores(target, {}) == ({"n_test_obs": 4}, None)


def test_per_gauge_test_table_columns_and_missing_runs():
    rows = {"A": {"n_test_obs": 10, "NSE_s1": 0.6, "MAE_s1": 3.0, "PBIAS_pct_s1": -5.0,
                  "NSE_ens": 0.7, "MAE_ens": 2.5, "PBIAS_pct_ens": -4.0}}
    table = per_gauge_test_table(["A", "B"], {"A": "a", "B": "b"}, {"A": 120.0}, rows, n_seeds=2)
    assert table.columns.tolist() == (["Gauge_ID", "name", "area_km2", "n_test_obs"]
                                      + [f"{m}_{s}" for m in TEST_METRICS for s in ("s1", "s2", "ens")])
    assert table.loc[0, ["name", "area_km2", "n_test_obs", "NSE_ens"]].tolist() == ["a", 120.0, 10, 0.7]
    assert pd.isna(table.loc[0, "NSE_s2"]) and table.loc[1, "n_test_obs":].isna().all()   # failed seed, skipped gauge


def test_gauge_config_has_no_validation_split():
    cfg = BasinRunConfig(basin="4").gauge_config("DLSTM", "001-X", seed=3)
    assert set(cfg.splits) == {"train", "test"} and cfg.unit_level == "mini" and cfg.random_seed == 3
    assert cfg.min_obs_splits == ["train"] and cfg.outlier_apply_to == ["train"]


def test_inputs_are_target_day_rain_lags_tavg_pet():
    import torch

    from model.basin_runner_lags import LagRunConfig
    from model.features import build_dynamic_inputs
    from model.training import windows

    assert BasinRunConfig(basin="4").gauge_config("LLSTM", "001-X", seed=1).seq_length == 365   # original runner
    run_cfg = LagRunConfig(basin="4")
    assert run_cfg.run_dir != BasinRunConfig(basin="4").run_dir
    cfg = run_cfg.gauge_config("LLSTM", "001-X", seed=1)
    assert cfg.model_name == "LLSTM-lags" and cfg.unit_level == "gauge" and not cfg.use_static_features
    assert cfg.warmup_days == 364 and cfg.seq_length == 1
    n_days, d = 800, 700
    day = np.arange(n_days, dtype="float32")
    raw = np.stack([day, 1000 + day, 2000 + day], axis=-1)[None]        # prcp, tavg, pet: value = day index
    dynamic, names = build_dynamic_inputs(SimpleNamespace(n_units=1, n_days=n_days, dynamic_raw=raw), cfg)
    assert len(names) == 367
    row = windows(torch.from_numpy(dynamic), torch.tensor([d]), cfg.seq_length, cfg.include_target_day)
    values = dict(zip(names, row[0, 0, -1].tolist()))
    assert values["prcp(mm/day)"] == d and values["tavg(C)"] == 1000 + d and values["pet(mm/day)"] == 2000 + d
    assert [values[f"prcp(mm/day)_lag{k}"] for k in range(1, 365)] == [d - k for k in range(1, 365)]


def test_build_target_train_test_only():
    n_days, seq = 40, 5
    split_of_day = np.array(["train"] * 25 + ["test"] * 15)
    has_obs = np.ones(n_days, bool)
    has_obs[25:] = False                                   # no test data at all: must not block training
    data = SimpleNamespace(n_days=n_days, split_of_day=split_of_day, station_code="X",
                           raw_has_observation=has_obs, raw_observed_cms=np.where(has_obs, 1.0, np.nan))
    cfg = Config(splits={"train": None, "test": None}, seq_length=seq, min_obs_per_split=10,
                 min_obs_splits=["train"])
    target = build_target(data, cfg)
    assert set(target.split_masks) == {"train", "test"}
    assert target.split_masks["train"].sum() == 25 - seq and not target.split_masks["test"].any()
    with pytest.raises(ValueError):
        build_target(data, Config(splits={"train": None, "test": None}, seq_length=seq, min_obs_per_split=10))


def test_days_of_split_train_and_test_after_warmup():
    from model.basin_runner import days_of_split, days_of_test
    data = SimpleNamespace(n_days=12, split_of_day=np.array(["none"] * 2 + ["train"] * 6 + ["test"] * 4))
    cfg = SimpleNamespace(warmup_days=4)
    assert days_of_split(data, cfg, "train", "test").tolist() == list(range(4, 12))
    assert days_of_test(data, cfg).tolist() == [8, 9, 10, 11]


def test_write_predictions_original_record_and_dropped_outliers(tmp_path):
    from model.basin_runner import write_predictions
    dates = pd.date_range("2000-01-01", periods=6, freq="D")
    split = np.array(["train"] * 4 + ["test"] * 2)
    raw = SimpleNamespace(raw_observed_cms=np.array([1.0, 2.0, 99.0, np.nan, 3.0, 4.0]),
                          raw_has_observation=np.array([True, True, True, False, True, True]))
    treated = SimpleNamespace(dates=dates, split_of_day=split,
                              raw_has_observation=np.array([True, True, False, False, True, True]))
    predictions = {2: np.arange(6.0) + 20, 1: np.arange(6.0) + 10}
    path = tmp_path / "predictions" / "LLSTM_X.csv"
    write_predictions(path, treated, raw, predictions, np.array([1, 2, 3, 4, 5]))
    frame = pd.read_csv(path)
    assert frame.columns.tolist() == ["date", "split", "observed", "outlier_dropped", "s1", "s2"]
    assert frame["date"].tolist()[0] == "2000-01-02" and frame["split"].tolist() == ["train"] * 3 + ["test"] * 2
    assert frame["observed"].tolist()[:2] == [2.0, 99.0] and pd.isna(frame.loc[2, "observed"])   # original record
    assert frame["outlier_dropped"].tolist() == [False, True, False, False, False]
    assert frame["s1"].tolist() == [11.0, 12.0, 13.0, 14.0, 15.0]
