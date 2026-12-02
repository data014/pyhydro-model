"""nse_cdf: empirical CDF, per-gauge ensemble NSE by period, summary and the table read from predictions csv."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from model.nse_cdf import ecdf, gauge_nse, nse_table, summary  # noqa: E402


def _frame(observed, s1, s2, split):
    return pd.DataFrame({"date": pd.date_range("2000-01-01", periods=len(observed)).strftime("%Y-%m-%d"),
                         "split": split, "observed": observed, "outlier_dropped": False, "s1": s1, "s2": s2})


def test_ecdf_sorted_steps_of_one_over_n_nan_dropped():
    x, y = ecdf([0.5, np.nan, -0.3, 0.9, 0.1])
    assert x.tolist() == [-0.3, 0.1, 0.5, 0.9] and y.tolist() == [0.25, 0.5, 0.75, 1.0]
    x, y = ecdf([])
    assert len(x) == 0 and len(y) == 0


def test_gauge_nse_ensemble_mean_before_scoring_and_split_by_period():
    observed = np.array([1.0, 2.0, 3.0, np.nan, 2.0, 4.0, 6.0])
    split = ["train"] * 4 + ["test"] * 3
    # seeds off by -1 / +1 everywhere: each seed alone is imperfect, the ensemble mean is exact
    frame = _frame(observed, observed - 1, observed + 1, split)
    frame.loc[3, ["s1", "s2"]] = [50.0, 50.0]                 # unobserved day: must be ignored
    nse = gauge_nse(frame)
    assert nse["train"] == pytest.approx(1.0) and nse["test"] == pytest.approx(1.0)
    biased = _frame(observed, observed, observed + 2, split)  # ensemble = observed + 1
    nse = gauge_nse(biased)
    assert nse["train"] == pytest.approx(1 - 3 / 2)           # 3 days * 1^2 / sum((1,2,3) - 2)^2
    assert nse["test"] == pytest.approx(1 - 3 / 8)


def test_nse_table_reads_predictions_and_marks_missing_gauges(tmp_path):
    folder = tmp_path / "predictions"
    folder.mkdir()
    observed = np.array([1.0, 2.0, 3.0, 2.0, 4.0, 6.0])
    _frame(observed, observed, observed, ["train"] * 3 + ["test"] * 3).to_csv(folder / "LLSTM-lags_A.csv", index=False)
    table = nse_table(tmp_path, {"LLSTM": "LLSTM-lags"}, ["A", "B"])
    assert table.columns.tolist() == ["Gauge_ID", "LLSTM_NSE_train_ens", "LLSTM_NSE_test_ens"]
    assert table.loc[0, "LLSTM_NSE_test_ens"] == pytest.approx(1.0) and table.loc[1, "LLSTM_NSE_train_ens":].isna().all()
    with pytest.raises(SystemExit):
        nse_table(tmp_path, {"DLSTM": "DLSTM-lags"}, ["A"])


def test_summary_counts_median_and_share_above_0_8():
    table = pd.DataFrame({"LLSTM_NSE_train_ens": [0.9, 0.85, 0.5, np.nan],
                          "LLSTM_NSE_test_ens": [0.81, -0.2, 0.4, 0.6]})
    stats = summary(table, ["LLSTM"]).set_index("period")
    assert stats.loc["train", "n"] == 3 and stats.loc["train", "median"] == 0.85
    assert stats.loc["train", "pct_gt_0.8"] == pytest.approx(66.667)
    assert stats.loc["test", "n_below_0"] == 1 and stats.loc["test", "pct_gt_0.8"] == 25.0
