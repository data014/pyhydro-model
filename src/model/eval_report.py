"""Test-period scores, workbooks and plots shared by the basin runners and the regional LSTM.

Tables have one row per gauge (`Gauge_ID`) and, per metric, a column per seed (`<metric>_s<i>`) and one for the
seed ensemble, the mean of the seeds' predictions (`<metric>_ens`). Every plot function returns a figure;
`save_figure` writes and closes it.
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import score

PLOT_DPI = 150
METRIC_COLUMN = re.compile(r"_(s\d+|ens)$")


def split_scores(observed, simulated, metrics) -> dict:
    """The `metrics` of `metrics.score` on these days, as floats.
    All NaN with fewer than 2 days or a constant observed record."""
    observed, simulated = np.asarray(observed, float), np.asarray(simulated, float)
    if len(observed) < 2 or not observed.std() > 0:
        return dict.fromkeys(metrics, np.nan)
    scores = score(observed, simulated)
    return {m: float(scores[m]) for m in metrics}


def seed_columns(table, metric):
    return [c for c in table.columns if re.fullmatch(rf"{metric}_s\d+", c)]


def summary_table(table) -> pd.DataFrame:
    """Median, mean, quartiles and range over gauges of every <metric>_s<i> / <metric>_ens column."""
    rows = []
    for column in [c for c in table.columns if METRIC_COLUMN.search(c)]:
        values = table[column].dropna()
        rows.append({"column": column, "n_gauges": len(values), "median": values.median(), "mean": values.mean(),
                     "q25": values.quantile(0.25), "q75": values.quantile(0.75),
                     "min": values.min(), "max": values.max()})
    return pd.DataFrame(rows).round(3)


def write_workbook(path, sheets):
    """Write {sheet: DataFrame} to a temporary file, then move it over `path` (a crash never leaves half a file)."""
    path = Path(path)
    partial = path.with_name(path.stem + ".partial.xlsx")
    with pd.ExcelWriter(partial, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    os.replace(partial, path)


def save_figure(make, path):
    """Build a figure with `make()`, save it to `path` and close it; a failed plot is reported, never raised."""
    import matplotlib.pyplot as plt
    try:
        fig = make()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
        plt.close(fig)
    except Exception as error:
        print(f"plot {Path(path).name} failed: {error!r}")


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ----------------------------------------------------------------------------------------------------------
# plots
# ----------------------------------------------------------------------------------------------------------

def plot_test_metrics_per_gauge(table, names, title=None):
    """Per gauge, sorted by ensemble test NSE: (a) NSE bars with per-seed dots (and ensemble KGE if the table
    has it), (b) ensemble PBIAS."""
    import matplotlib.pyplot as plt
    has_kge = "KGE_ens" in table.columns
    rows = table.dropna(subset=["NSE_ens"]).sort_values("NSE_ens")
    y = np.arange(len(rows))
    fig, (ax, ax_bias) = plt.subplots(1, 2, figsize=(12, 0.32 * len(rows) + 1.8), sharey=True,
                                      gridspec_kw={"width_ratios": [2, 1]})
    ax.barh(y, rows["NSE_ens"].clip(lower=-1), color=np.where(rows["NSE_ens"] >= 0.5, "#3977A8", "#C8553D"),
            alpha=0.8, label="NSE, seed ensemble")
    for column in seed_columns(rows, "NSE"):
        ax.scatter(rows[column].clip(lower=-1), y, s=10, color="black", zorder=3)
    ax.scatter([], [], s=10, color="black", label="NSE, single seeds")
    if has_kge:
        ax.scatter(rows["KGE_ens"].clip(lower=-1), y, s=22, marker="D", facecolor="none", edgecolor="#E59A42",
                   zorder=4, label="KGE, seed ensemble")
    ax.set_yticks(y, [f"{c}  {names.get(c, '')}"[:40] for c in rows["Gauge_ID"]], fontsize=7)
    ax.axvline(0.5, color="grey", ls="--", lw=0.8)
    ax.set(xlabel=f"test NSE{' / KGE' if has_kge else ''} (clipped at -1)",
           title=title or f"Test NSE{' and KGE' if has_kge else ''} per gauge")
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    bias = rows["PBIAS_pct_ens"]
    ax_bias.barh(y, bias, color=np.where(bias < 0, "#C8553D", "#3977A8"), alpha=0.8)
    ax_bias.axvline(0, color="black", lw=0.8)
    ax_bias.set(xlabel="test PBIAS (%)  (< 0: volume under-predicted)", title="Test volume bias (ensemble)")
    for a in (ax, ax_bias):
        _clean(a)
    fig.tight_layout()
    return fig


def plot_nse_map(basin_dir, table, title="Test NSE per gauge watershed"):
    """Gauge watersheds coloured by ensemble test NSE; the largest drawn first so nested ones stay visible."""
    import geopandas as gpd
    import matplotlib.pyplot as plt
    gpkg = Path(basin_dir) / "basin.gpkg"
    nse_of = table.set_index("Gauge_ID")["NSE_ens"]
    sheds = gpd.read_file(gpkg, layer="gauge_watersheds").to_crs("EPSG:4326")
    sheds = sheds[sheds["station_code"].isin(nse_of.dropna().index)].copy()
    sheds["NSE"] = sheds["station_code"].map(nse_of).clip(lower=0)
    sheds = sheds.assign(_area=sheds.to_crs(sheds.estimate_utm_crs()).area).sort_values("_area", ascending=False)
    points = gpd.read_file(gpkg, layer="gauges").to_crs("EPSG:4326")
    points = points[points["station_code"].isin(sheds["station_code"])]

    fig, ax = plt.subplots(figsize=(9, 8))
    sheds.plot(ax=ax, column="NSE", cmap="RdYlGn", vmin=0, vmax=1, edgecolor="black", linewidth=0.5, alpha=0.85,
               legend=True, legend_kwds={"label": "test NSE (seed ensemble, clipped at 0)", "shrink": 0.6})
    ax.scatter(points.geometry.x, points.geometry.y, marker="^", s=30, color="black", zorder=4)
    for _, p in points.iterrows():
        ax.annotate(p["station_code"], (p.geometry.x, p.geometry.y), fontsize=6, xytext=(3, 3),
                    textcoords="offset points", zorder=5)
    ax.set_aspect(1 / np.cos(np.radians(sheds.total_bounds[[1, 3]].mean())))
    ax.set(xlabel="longitude (°E)", ylabel="latitude (°N)", title=title)
    fig.tight_layout()
    return fig


def plot_train_vs_test_nse(test_table, train_table, label):
    """Per gauge: mean final-epoch train NSE over seeds (x) vs ensemble test NSE (y), with a 1:1 line.
    Far below the line: the gauge does not carry its training skill into the test years."""
    import matplotlib.pyplot as plt
    train_nse = train_table.set_index("Gauge_ID")[seed_columns(train_table, "NSE")].mean(axis=1)
    rows = test_table.assign(train_nse=test_table["Gauge_ID"].map(train_nse)).dropna(subset=["train_nse", "NSE_ens"])
    x, y = rows["train_nse"].clip(lower=-1), rows["NSE_ens"].clip(lower=-1)
    low = min(0.0, x.min(), y.min()) if len(rows) else 0.0
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([low, 1], [low, 1], color="black", lw=1, ls="--")
    ax.scatter(x, y, s=30, color="#3977A8", zorder=3)
    for code, a, b in zip(rows["Gauge_ID"], x, y):
        ax.annotate(code, (a, b), fontsize=6, xytext=(3, 2), textcoords="offset points")
    drop = (x - y).median() if len(rows) else np.nan
    ax.set(xlim=(low, 1), ylim=(low, 1), aspect="equal", xlabel="train NSE, mean over seeds (final epoch)",
           ylabel="test NSE, seed ensemble", title=f"{label}: train vs test NSE (median drop {drop:.2f}, "
                                                   f"n={len(rows)})")
    ax.grid(alpha=0.3)
    _clean(ax)
    fig.tight_layout()
    return fig


def plot_test_nse_cdf(tables):
    """CDF over gauges of the ensemble test NSE, one line per {label: test table}."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, table in tables.items():
        x = np.sort(table["NSE_ens"].dropna().clip(lower=-1).to_numpy())
        if len(x):
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", lw=1.8,
                    label=f"{label}: median {np.median(x):.2f} (n={len(x)})")
    ax.set(xlabel="test NSE, seed ensemble (clipped at -1)", ylabel="fraction of gauges", xlim=(-0.2, 1),
           ylim=(0, 1.02),
           title="CDF of per-gauge test NSE")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _clean(ax)
    fig.tight_layout()
    return fig


def plot_test_hydrograph(dates, observed, ensemble, low, high, rain, title):
    """Observed vs seed-ensemble discharge over the test days, the seeds' min-max band shaded, rain inverted on top."""
    import matplotlib.pyplot as plt
    finite_max = [np.nanmax(v) for v in (observed, high) if np.isfinite(v).any()]
    top = max(finite_max, default=1.0) / 0.65
    with plt.rc_context({"font.size": 9}):
        fig, ax = plt.subplots(figsize=(14, 4))
        ax_rain = ax.twinx()
        ax_rain.plot(dates, rain, lw=0.5, color="#9AA5B1")
        ax_rain.set_ylim(max(np.nanmax(rain), 1.0) / 0.4, 0)
        ax_rain.set_ylabel("catchment rain (mm/day)", color="#7A8591")
        ax.set_zorder(ax_rain.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.fill_between(dates, low, high, color="tab:blue", alpha=0.2, lw=0, label="seed min-max")
        ax.plot(dates, observed, lw=0.7, color="tab:orange", label="observed")
        ax.plot(dates, ensemble, lw=0.7, color="tab:blue", label="seed ensemble")
        ax.set(ylim=(0, top), xlim=(dates.min(), dates.max()), ylabel="discharge (m³/s)", title=title)
        ax.legend(loc="upper left", frameon=False, ncol=3)
        ax.spines[["top"]].set_visible(False)
        fig.tight_layout()
    return fig
