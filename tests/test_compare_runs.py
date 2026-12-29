"""compare_runs: paired gauge-by-gauge comparison of two runs' metrics files."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")

from model.compare_runs import check_comparable, compare  # noqa: E402


def _ens(test_nse, shift=0.0):
    g = [f"g{i}" for i in range(len(test_nse))]
    n = np.asarray(test_nse) + shift
    cols = {f"{m}_ens": n for m in ("test_nse", "train_nse", "test_fhv_nse")}
    cols.update({f"{m}_ens": 10 - n for m in ("test_mae", "test_pbias", "test_fhv_mae", "test_flv_mae")})
    return pd.DataFrame({"Gauge_ID": g, "name": g, "area_km2": 100.0, **cols})


def _seeds(test_nse, shift=0.0):
    n = np.asarray(test_nse) + shift
    return pd.DataFrame({"Gauge_ID": [f"g{i}" for i in range(len(n))],
                         **{f"test_nse_s{s}": n + 0.01 * s for s in (1, 2, 3)}})


def test_compare_counts_b_wins_and_finds_b_better():
    base = np.linspace(0.2, 0.8, 10)
    card, table = compare(_ens(base), _ens(base, 0.05), _seeds(base), _seeds(base, 0.05), names=("base", "stat"))
    row = card.set_index("metric").loc["Test NSE (deciding)"]
    assert row["stat wins"] == "10/10" and row["result"] == "stat better" and row["p"] < 0.05
    assert table["test_nse_gain"].round(6).eq(0.05).all()
    mae = card.set_index("metric").loc["Test MAE m3/s"]
    assert mae["stat wins"] == "10/10"                                     # lower MAE counts as a win


def test_seed_spread_reads_nse_not_nse_star(capsys):
    base = np.linspace(0.2, 0.8, 10)
    seeds = _seeds(base).assign(test_nse_star_s1=-5.0, test_nse_star_s2=5.0)
    compare(_ens(base), _ens(base, 0.05), seeds, seeds, names=("a", "b"))
    assert "seeds: 3 | median spread of test NSE over seeds: a 0.010" in capsys.readouterr().out


def test_check_comparable_stops_on_different_periods(tmp_path):
    for name, test in (("a", ["1995-06-01", "2005-05-31"]), ("b", ["1996-06-01", "2006-05-31"])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "training_config.json").write_text(
            json.dumps({"train_period": ["1985-06-01", "1995-05-31"], "test_period": test, "gauges": ["g0"]}))
    with pytest.raises(SystemExit, match="test_period"):
        check_comparable(tmp_path / "a", tmp_path / "b")
