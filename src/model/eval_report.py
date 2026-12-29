"""Metrics tables and plots shared by the basin runners and the regional LSTM.

After training, the kept weights predict the train and test days once. Each gauge is scored per seed and for the
seed ensemble (the mean of the seeds' predictions): nse, nse_star (1 - NSE* loss), mae (m3/s) and pbias (%). FHV / FLV
are the nse and mae on the test days' high flows (observed >= the gauge's training 98th percentile) and low flows
(observed <= its training 30th percentile). train_hnse is the 1-based epoch with the highest training NSE,
scored_epoch the epoch whose weights were scored (the best training checkpoint, or the last epoch).

Two files per model, one row per gauge (column order: SEED_METRICS x seeds, ENS_COLUMNS):

    <label>_metrics_seeds.xlsx    Gauge_ID, name, area_km2, <split>_<metric>_s<i> ..., train_hnse_s<i>
    <label>_metrics_ens.xlsx      Gauge_ID, name, area_km2, <split>_<metric>_ens ...

docs/metrics_interpretation.md explains how to read them. Every plot function returns a figure; `save_figure`
writes and closes it.
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import nse, nse_star

PLOT_DPI = 150
ID_COLUMNS = ["Gauge_ID", "name", "area_km2"]
SEED_METRICS = ["train_nse", "train_nse_star", "train_mae", "train_pbias",
                "test_nse", "test_nse_star", "test_mae", "test_pbias",
                "test_fhv_nse", "test_fhv_mae", "test_flv_nse", "test_flv_mae",
                "scored_epoch", "train_hnse"]
ENS_COLUMNS = ["train_nse_ens", "train_nse_star_ens", "train_mae_ens", "train_pbias_ens",
               "test_nse_ens", "test_nse_star_ens", "test_mae_ens", "test_pbias_ens",
               "test_fhv_nse_ens", "test_fhv_mae_ens", "test_flv_nse_ens", "test_flv_mae_ens"]


# ----------------------------------------------------------------------------------------------------------
# scores
# ----------------------------------------------------------------------------------------------------------

def scores(observed, simulated, names=("nse", "mae", "pbias")) -> dict:
    """nse, mae (m3/s) and pbias (%, < 0: volume under-predicted) on these days.
    All NaN with fewer than 2 days or a constant observed record."""
    observed, simulated = np.asarray(observed, float), np.asarray(simulated, float)
    if len(observed) < 2 or not observed.std() > 0:
        return dict.fromkeys(names, np.nan)
    values = {"nse": nse(observed, simulated),
              "mae": np.abs(simulated - observed).mean(),
              "pbias": 100 * (simulated.sum() - observed.sum()) / observed.sum() if observed.sum() else np.nan}
    return {n: float(values[n]) for n in names}


def flow_thresholds(observed, train_mask, low_percentile, high_percentile) -> tuple[float, float]:
    """(low, high): percentiles of the gauge's observed training flows; NaN when it has none."""
    train = np.asarray(observed, float)[np.asarray(train_mask, bool)]
    train = train[np.isfinite(train)]
    if not len(train):
        return np.nan, np.nan
    low, high = np.percentile(train, [low_percentile, high_percentile])
    return float(low), float(high)


def _split_columns(row, suffix, observed, masks, predicted, low, high, star=None):
    for split in ("train", "test"):
        m = masks[split]
        split_scores = scores(observed[m], predicted[m])
        row.update({f"{split}_{k}_{suffix}": v for k, v in split_scores.items()})
        if star is not None:                                    # NaN where the NSE is
            row[f"{split}_nse_star_{suffix}"] = (np.nan if np.isnan(split_scores["nse"]) else
                                                 float(nse_star(observed[m], predicted[m], star)))
    with np.errstate(invalid="ignore"):
        bands = {"fhv": masks["test"] & (observed >= high), "flv": masks["test"] & (observed <= low)}
    for band, m in bands.items():
        row.update({f"test_{band}_{k}_{suffix}": v
                    for k, v in scores(observed[m], predicted[m], ("nse", "mae")).items()})


def gauge_row(observed, masks, predictions, hnse, low, high, star=None, epochs=None) -> tuple[dict, np.ndarray | None]:
    """Every metric column of one gauge, and its seed-ensemble prediction (None without predictions).

    observed [T]; masks {"train": [T] bool, "test": [T] bool} (observed days of each split);
    predictions {seed position (1-based): [T]}; hnse {seed position: best epoch}; low / high flow thresholds;
    star: the gauge's `metrics.nse_star_factor` (None: no nse_star); epochs {seed position: epoch scored}."""
    observed = np.asarray(observed, float)
    row = {}
    for i, predicted in predictions.items():
        _split_columns(row, f"s{i}", observed, masks, predicted, low, high, star)
        row[f"scored_epoch_s{i}"] = (epochs or {}).get(i, np.nan)
        row[f"train_hnse_s{i}"] = hnse.get(i, np.nan)
    if not predictions:
        return row, None
    ensemble = np.mean(list(predictions.values()), axis=0)
    _split_columns(row, "ens", observed, masks, ensemble, low, high, star)
    return row, ensemble


def per_seed_columns(n_seeds) -> list:
    return [f"{m}_s{i}" for m in SEED_METRICS for i in range(1, n_seeds + 1)]


def metrics_table(gauge_ids, names, areas, rows, n_seeds) -> pd.DataFrame:
    """One row per gauge with every column of both files; a skipped gauge or failed seed stays NaN.
    `rows` maps gauge id -> gauge_row(...)[0]."""
    columns = per_seed_columns(n_seeds) + ENS_COLUMNS
    table = pd.DataFrame([{"Gauge_ID": g, **rows.get(g, {})} for g in gauge_ids], columns=["Gauge_ID", *columns])
    table[columns] = table[columns].astype(float)
    for column in seed_columns(table, "train_hnse") + seed_columns(table, "scored_epoch"):
        table[column] = table[column].astype("Int64")
    table.insert(1, "name", table["Gauge_ID"].map(names))
    table.insert(2, "area_km2", table["Gauge_ID"].map(areas))
    return table


def seed_columns(table, prefix) -> list:
    """The per-seed columns <prefix>_s1, <prefix>_s2, ... of `table`."""
    return [c for c in table.columns if re.fullmatch(rf"{prefix}_s\d+", c)]


def _write_xlsx(path, sheets):
    """Write {sheet: DataFrame} to a temporary file, then move it over `path` (a crash never leaves half a file)."""
    path = Path(path)
    partial = path.with_name(path.stem + ".partial.xlsx")
    with pd.ExcelWriter(partial, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    os.replace(partial, path)


def write_metrics(seeds_path, ens_path, table, n_seeds, errors=()):
    """Split `metrics_table` into the per-seed file (+ an errors sheet if anything failed) and the ensemble file."""
    seeds = {"metrics": table[ID_COLUMNS + per_seed_columns(n_seeds)]}
    if errors:
        seeds["errors"] = pd.DataFrame(errors)
    _write_xlsx(seeds_path, seeds)
    _write_xlsx(ens_path, {"metrics": table[ID_COLUMNS + ENS_COLUMNS]})


def read_ens(path):
    """An ensemble metrics file, or None if missing or from before this layout."""
    try:
        table = pd.read_excel(path, sheet_name="metrics", dtype={"Gauge_ID": str})
    except (FileNotFoundError, ValueError):
        return None
    return table if "test_nse_ens" in table.columns else None


def median_line(table) -> str:
    """'train nse 0.81 mae 12.3 pbias -2.1 | test ...': medians over gauges of the ensemble scores."""
    return " | ".join(f"{split} " + " ".join(f"{m} {table[f'{split}_{m}_ens'].median():.3f}"
                                            for m in ("nse", "mae", "pbias")) for split in ("train", "test"))


# ----------------------------------------------------------------------------------------------------------
# plots
# ----------------------------------------------------------------------------------------------------------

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


def plot_test_metrics_per_gauge(table, names, title="Test NSE per gauge"):
    """Per gauge, sorted by ensemble test NSE: (a) NSE bars (ensemble) with single-seed dots, (b) ensemble PBIAS."""
    import matplotlib.pyplot as plt
    rows = table.dropna(subset=["test_nse_ens"]).sort_values("test_nse_ens")
    y = np.arange(len(rows))
    fig, (ax, ax_bias) = plt.subplots(1, 2, figsize=(12, 0.32 * len(rows) + 1.8), sharey=True,
                                      gridspec_kw={"width_ratios": [2, 1]})
    ax.barh(y, rows["test_nse_ens"].clip(lower=-1),
            color=np.where(rows["test_nse_ens"] >= 0.5, "#3977A8", "#C8553D"), alpha=0.8, label="seed ensemble")
    for column in seed_columns(rows, "test_nse"):
        ax.scatter(rows[column].clip(lower=-1), y, s=10, color="black", zorder=3)
    ax.scatter([], [], s=10, color="black", label="single seeds")
    ax.set_yticks(y, [f"{c}  {names.get(c, '')}"[:40] for c in rows["Gauge_ID"]], fontsize=7)
    ax.axvline(0.5, color="grey", ls="--", lw=0.8)
    ax.set(xlabel="test NSE (clipped at -1; dashed line = 0.5)", title=title)
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    bias = rows["test_pbias_ens"]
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
    nse_of = table.set_index("Gauge_ID")["test_nse_ens"]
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


def plot_train_vs_test_nse(table, label):
    """Per gauge: ensemble train NSE (x) vs ensemble test NSE (y), with a 1:1 line.
    Far below the line: the gauge does not carry its training skill into the test years."""
    import matplotlib.pyplot as plt
    rows = table.dropna(subset=["train_nse_ens", "test_nse_ens"])
    x, y = rows["train_nse_ens"].clip(lower=-1), rows["test_nse_ens"].clip(lower=-1)
    low = min(0.0, x.min(), y.min()) if len(rows) else 0.0
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([low, 1], [low, 1], color="black", lw=1, ls="--")
    ax.scatter(x, y, s=30, color="#3977A8", zorder=3)
    for code, a, b in zip(rows["Gauge_ID"], x, y):
        ax.annotate(code, (a, b), fontsize=6, xytext=(3, 2), textcoords="offset points")
    drop = (x - y).median() if len(rows) else np.nan
    ax.set(xlim=(low, 1), ylim=(low, 1), aspect="equal", xlabel="train NSE (seed ensemble)",
           ylabel="test NSE (seed ensemble)", title=f"{label}: train vs test NSE (median drop {drop:.2f}, "
                                                    f"n={len(rows)})")
    ax.grid(alpha=0.3)
    _clean(ax)
    fig.tight_layout()
    return fig


def plot_test_nse_cdf(tables):
    """CDF over gauges of the ensemble test NSE, one line per {label: table}."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, table in tables.items():
        x = np.sort(table["test_nse_ens"].dropna().clip(lower=-1).to_numpy())
        if len(x):
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", lw=1.8,
                    label=f"{label}: median {np.median(x):.2f} (n={len(x)})")
    ax.set(xlabel="test NSE, seed ensemble (clipped at -1)", ylabel="fraction of gauges", xlim=(-0.2, 1),
           ylim=(0, 1.02), title="CDF of per-gauge test NSE (further right = better)")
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
