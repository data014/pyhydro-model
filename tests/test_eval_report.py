"""Shared metrics: scores, flow thresholds, one gauge's row, the two metrics files."""
import numpy as np
import pandas as pd
import pytest

from model.eval_report import (
    ENS_COLUMNS,
    ID_COLUMNS,
    flow_thresholds,
    gauge_row,
    metrics_table,
    per_seed_columns,
    read_ens,
    scores,
    write_metrics,
)


def test_scores_nse_mae_pbias_or_nan():
    observed, simulated = np.array([1.0, 3.0, 2.0, 6.0]), np.array([1.5, 2.5, 2.0, 5.0])
    s = scores(observed, simulated)
    assert list(s) == ["nse", "mae", "pbias"]
    assert s["mae"] == pytest.approx(0.5) and s["pbias"] == pytest.approx(100 * (11 - 12) / 12)
    assert s["nse"] == pytest.approx(1 - 1.5 / 14)
    assert all(np.isnan(v) for v in scores(observed[:1], simulated[:1]).values())           # < 2 days
    assert all(np.isnan(v) for v in scores(np.full(4, 2.0), simulated).values())             # constant record
    assert list(scores(observed, simulated, ("nse", "mae"))) == ["nse", "mae"]


def test_flow_thresholds_from_training_days_only():
    observed = np.array([0.0, 10.0, 20.0, 30.0, 1000.0, np.nan])
    train = np.array([True, True, True, True, False, True])
    low, high = flow_thresholds(observed, train, 30, 98)
    assert low == pytest.approx(np.percentile([0, 10, 20, 30], 30))
    assert high == pytest.approx(np.percentile([0, 10, 20, 30], 98))
    assert all(np.isnan(flow_thresholds(observed, np.zeros(6, bool), 30, 98)))


def test_gauge_row_splits_bands_seeds_and_ensemble():
    observed = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 1.5, 2.0, 8.0, 9.0, 10.0])
    masks = {"train": np.arange(10) < 4, "test": np.arange(10) >= 4}
    predictions = {1: observed - 1, 2: observed + 1}                         # ensemble == observed
    row, ensemble = gauge_row(observed, masks, predictions, {1: 3, 2: 7}, low=2.0, high=8.0)
    assert np.allclose(ensemble, observed)
    assert row["train_nse_ens"] == pytest.approx(1.0) and row["test_mae_ens"] == pytest.approx(0.0)
    assert row["train_mae_s1"] == pytest.approx(1.0) and row["test_pbias_s2"] > 0
    assert row["train_hnse_s1"] == 3 and row["train_hnse_s2"] == 7 and "train_hnse_ens" not in row
    # test days only: fhv = observed >= 8 (8, 9, 10), flv = observed <= 2 (1, 1.5, 2); never the train days
    assert row["test_fhv_mae_s1"] == pytest.approx(1.0) and row["test_flv_nse_ens"] == pytest.approx(1.0)
    flat = {k: v for k, v in gauge_row(observed, masks, predictions, {}, low=0.5, high=8.0)[0].items()}
    assert np.isnan(flat["test_flv_nse_s1"])                                 # no low-flow test day
    assert gauge_row(observed, masks, {}, {}, 2.0, 8.0) == ({}, None)


def test_metrics_table_columns_and_files(tmp_path):
    observed = np.arange(1.0, 11.0)
    masks = {"train": observed <= 5, "test": observed > 5}
    row, _ = gauge_row(observed, masks, {1: observed * 1.1}, {1: 4}, low=2.0, high=9.0)   # seed 2 failed
    table = metrics_table(["A", "B"], {"A": "a"}, {"A": 10.0}, {"A": row}, n_seeds=2)
    assert per_seed_columns(2)[:4] == ["train_nse_s1", "train_nse_s2", "train_nse_star_s1", "train_nse_star_s2"]
    assert per_seed_columns(2)[-2:] == ["train_hnse_s1", "train_hnse_s2"]
    assert table.columns.tolist() == ID_COLUMNS + per_seed_columns(2) + ENS_COLUMNS
    assert table.loc[0, "train_hnse_s1"] == 4 and pd.isna(table.loc[0, "test_nse_s2"])
    assert table.loc[1, "train_nse_s1":].isna().all()                        # skipped gauge

    seeds_path, ens_path = tmp_path / "X_metrics_seeds.xlsx", tmp_path / "X_metrics_ens.xlsx"
    write_metrics(seeds_path, ens_path, table, 2, errors=[{"Gauge_ID": "B", "seed": None, "error": "x"}])
    seeds = pd.read_excel(seeds_path, sheet_name=None)
    assert list(seeds) == ["metrics", "errors"]
    assert seeds["metrics"].columns.tolist() == ID_COLUMNS + per_seed_columns(2)
    ens = read_ens(ens_path)
    assert ens.columns.tolist() == ID_COLUMNS + ENS_COLUMNS and ens.loc[0, "Gauge_ID"] == "A"
    assert read_ens(tmp_path / "missing.xlsx") is None
