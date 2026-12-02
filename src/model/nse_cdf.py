"""CDF over gauges of the train and test NSE of the seed ensemble, in the style of Kratzert et al. (2018, HESS 22,
6005-6022, Fig. 8): one NSE per gauge and period, sorted, y = i / n, drawn as a step line.

Reads only what a basin runner saved, never trains:

    <run_dir>/predictions/<MODEL>_<code>.csv     date, split, observed, outlier_dropped, s1 .. sN (per gauge)
    <run_dir>/selected_gauges.csv                gauge names and areas
    <run_dir>/<MODEL>_results.xlsx               test_metrics.NSE_ens, only for the sanity check

The ensemble is the mean of the seeds' predictions. NSE is scored on every observed day of the split after the
warm-up (the csv holds only those days), against the original record: train days the outlier rule dropped from
the loss are scored too, like the test days, which are never treated.

Writes (overwrites) in <run_dir>:

    nse_cdf.xlsx                      per_gauge: <MODEL>_NSE_train_ens, <MODEL>_NSE_test_ens per gauge
                                      summary:   n, median, mean, % of gauges with NSE > 0.8, n below 0
    plots/nse_cdf_train_test.png      train dashed, test solid; x shown on [0, 1], values never clipped

    python -m model.nse_cdf --basin 04 --run basin_run_lags --models LLSTM DLSTM
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .basin_runner import SELECTED_FILE, UNIT_LEVEL_OF_MODEL, BasinRunConfig, model_label
from .basin_runner_lags import LagRunConfig
from .eval_report import save_figure, split_scores, write_workbook
from .settings import OUTPUTS_DIR

RUNS = {"basin_run": BasinRunConfig, "basin_run_lags": LagRunConfig}
PERIODS = ("train", "test")
COLORS = {"LLSTM": "#257de0", "DLSTM": "#f47230"}
LINESTYLE = {"train": "--", "test": "-"}


def ecdf(values):
    """Empirical CDF: (sorted values, i / n for i = 1 .. n); NaN dropped, nothing clipped."""
    x = np.sort(np.asarray(values, float))
    x = x[~np.isnan(x)]
    return x, np.arange(1, len(x) + 1) / max(len(x), 1)


def gauge_nse(frame) -> dict:
    """{period: NSE of the seed ensemble} for one gauge's predictions csv (as a DataFrame)."""
    seeds = [c for c in frame.columns if c.startswith("s") and c[1:].isdigit()]
    ensemble = frame[seeds].mean(axis=1, skipna=False).to_numpy(float)
    observed = frame["observed"].to_numpy(float)
    nse = {}
    for period in PERIODS:
        mask = (frame["split"] == period).to_numpy() & ~np.isnan(observed) & ~np.isnan(ensemble)
        nse[period] = split_scores(observed[mask], ensemble[mask], ("NSE",))["NSE"]
    return nse


def nse_table(run_dir, labels, gauge_ids) -> pd.DataFrame:
    """One row per gauge: Gauge_ID, then <model>_NSE_train_ens and <model>_NSE_test_ens for every {model: label}."""
    rows = {g: {"Gauge_ID": g} for g in gauge_ids}
    for model, label in labels.items():
        files = {g: Path(run_dir) / "predictions" / f"{label}_{g}.csv" for g in gauge_ids}
        found = {g: f for g, f in files.items() if f.exists()}
        if not found:
            raise SystemExit(f"no {label}_<code>.csv in {Path(run_dir) / 'predictions'}: retrain {model} with the "
                             f"basin runner (it saves the predictions), then rerun this script")
        if len(found) < len(files):
            print(f"{model}: predictions missing for {sorted(set(files) - set(found))} (left NaN)")
        for g in gauge_ids:
            nse = gauge_nse(pd.read_csv(found[g])) if g in found else dict.fromkeys(PERIODS, np.nan)
            for period in PERIODS:
                rows[g][f"{model}_NSE_{period}_ens"] = nse[period]
    return pd.DataFrame(rows.values())


def summary(table, models) -> pd.DataFrame:
    """Per model and period: n gauges, median, mean, % of gauges with NSE > 0.8, gauges below 0."""
    rows = []
    for model in models:
        for period in PERIODS:
            x = table[f"{model}_NSE_{period}_ens"].dropna()
            rows.append({"model": model, "period": period, "n": len(x), "median": x.median(), "mean": x.mean(),
                         "pct_gt_0.8": 100 * (x > 0.8).mean() if len(x) else np.nan,
                         "n_below_0": int((x < 0).sum())})
    return pd.DataFrame(rows).round(3)


def plot_nse_cdf(table, models, title):
    """Step CDF per model and period: train dashed, test solid. x shown on [0, 1]; gauges below 0 still count."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for model in models:
        for period in PERIODS:
            x, y = ecdf(table[f"{model}_NSE_{period}_ens"])
            if not len(x):
                continue
            below = int((x < 0).sum())
            label = f"{model} {period}: median {np.median(x):.2f}" + (f", {below} below 0" if below else "")
            ax.step(np.r_[x[0], x], np.r_[0, y], where="post", color=COLORS.get(model), lw=1.8,
                    ls=LINESTYLE[period], label=label)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="NSE", ylabel="cumulative density", title=title)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def check_against_workbook(table, run_cfg, models):
    """Print max |recomputed test NSE - test_metrics.NSE_ens| per model: ~0 if predictions match the workbook."""
    for model in models:
        path = run_cfg.results_path(model)
        try:
            book = pd.read_excel(path, sheet_name="test_metrics", dtype={"Gauge_ID": str})
        except (FileNotFoundError, ValueError):
            print(f"{model}: no test_metrics in {path.name}, check skipped")
            continue
        both = table.merge(book[["Gauge_ID", "NSE_ens"]], on="Gauge_ID")
        diff = (both[f"{model}_NSE_test_ens"] - both["NSE_ens"]).abs().max()
        print(f"{model}: max |test NSE - {path.name} NSE_ens| = {diff:.2e} over {len(both)} gauges")


def run(run_cfg, models):
    run_dir = run_cfg.run_dir
    selected = pd.read_csv(run_dir / SELECTED_FILE, dtype={"station_code": str})
    labels = {m: model_label(run_cfg, m) for m in models}
    table = nse_table(run_dir, labels, selected["station_code"].tolist())
    table.insert(1, "name", selected["name"].to_numpy())
    table.insert(2, "area_km2", selected["area_km2"].round(1).to_numpy())
    stats = summary(table, models)

    write_workbook(run_dir / "nse_cdf.xlsx", {"per_gauge": table, "summary": stats})
    title = f"Basin {run_cfg.basin}, {run_dir.name}: CDF of per-gauge NSE, seed ensemble"
    save_figure(lambda: plot_nse_cdf(table, models, title), run_dir / "plots" / "nse_cdf_train_test.png")
    check_against_workbook(table, run_cfg, models)
    print(stats.to_string(index=False))
    print(f"wrote {run_dir / 'nse_cdf.xlsx'} and {run_dir / 'plots' / 'nse_cdf_train_test.png'}")
    return table, stats


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--basin", required=True, help="CWC basin id, e.g. 04")
    p.add_argument("--run", choices=list(RUNS), default="basin_run_lags", help="runner output folder")
    p.add_argument("--models", nargs="+", choices=list(UNIT_LEVEL_OF_MODEL), default=list(UNIT_LEVEL_OF_MODEL))
    p.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    a = p.parse_args(argv)
    run(RUNS[a.run](basin=a.basin, outputs_dir=a.outputs_dir), a.models)


if __name__ == "__main__":
    main()
