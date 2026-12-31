"""Report: lumped vs discretized LSTM with statics on the Krishna basin (phase 2's kratzert_exp_A45_statics against
phase 3's regional-lstm-statics-discretized). Same setup, test 2000-06-01 .. 2010-05-31, 29 gauges, 3-seed ensemble.

    python -m experiments.lumped_lstm_setup.report

Looks at the test scores overall, by flow band (high >= the gauge's training Q98, low <= Q30, medium between: the runs'
FHV / FLV bands), by catchment area, by regulation (degree of regulation, storage depth, dam count), by climate
(UNESCO aridity P/PET) and on a map of the basin, and splits the gain into discretizing and relative_travel_time
with a third run (regional-lstm-statics-discretized-no-rtt). Writes everything to docs/lumped_vs_discretized/:
lumped_vs_discretized_krishna.docx (written by report_docx.py), figures/*.png, tables/*.csv.
"""
import contextlib
import io
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from model.compare_runs import compare, find_metrics  # noqa: E402
from model.eval_report import flow_thresholds, scores  # noqa: E402

from .compare import summary_row  # noqa: E402
from .runs import find, phase3_lumped_partner, run_config  # noqa: E402

DISCRETIZED_RUN = "regional-lstm-statics-discretized"
NO_RTT_RUN = "regional-lstm-statics-discretized-no-rtt"      # the lumped run's 5 statics, no relative_travel_time

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "lumped_vs_discretized"
BASIN = ROOT / "outputs" / "04_krishna"
TRAIN = ("1985-06-01", "2000-05-31")
WARMUP_DAYS = 364                          # the runs score training days after the first 365-day window
LOW_PCT, HIGH_PCT = 30, 98                 # the runs' FLV / FHV bands

# one style for the whole report
MODELS = {"A": "Lumped", "B": "Discretized"}
COLOR = {"A": "#E08214", "B": "#2166AC"}
NSE_CLIP = -1.0                            # NSE below -1 is drawn at -1
NSE_LIM = (-1.05, 1.0)
GAIN_LIM = 0.3                             # gain colour scale: -0.3 .. +0.3 (clipped beyond)
REF = dict(color="0.35", lw=0.8, zorder=0)
COLOR_NO_RTT = "#92C5DE"                   # discretized with 5 statics
SPLIT_CLIP = 0.6                           # gains beyond +-0.6 are drawn at +-0.6

AREA_BINS = [0, 2500, 5000, 10000, 30000, np.inf]
AREA_LABELS = ["< 2,500", "2,500-5,000", "5,000-10,000", "10,000-30,000", "> 30,000"]
DOR_LABELS = ["none", "< 0.3", "0.3-0.8", "> 0.8"]
STORAGE_LABELS = ["none", "< 100 mm", "100-250 mm", "> 250 mm"]
DAM_LABELS = ["0", "1-3", "4-10", "> 10"]
ARIDITY_LABELS = ["semi-arid", "dry sub-humid", "humid"]
BANDS = ["high", "medium", "low"]
GROUPS = {  # column: (title, class order)
    "area_class": ("Catchment area (km²)", AREA_LABELS),
    "dor_class": ("Degree of regulation (storage / mean annual flow)", DOR_LABELS),
    "storage_class": ("Reservoir storage depth", STORAGE_LABELS),
    "dam_class": ("Number of dams", DAM_LABELS),
    "aridity_class": ("Climate (UNESCO aridity, P/PET)", ARIDITY_LABELS),
}


# ---------------------------------------------------------------------------------------------------- data
def run_dirs() -> dict:
    return {"A": run_config(phase3_lumped_partner()).run_dir, "B": run_config(find("3", DISCRETIZED_RUN)).run_dir}


def load_run(run_dir):
    """(ens, seeds, predictions) of one run."""
    ens_path, seeds_path = find_metrics(run_dir)
    return (pd.read_excel(ens_path).set_index("Gauge_ID"), pd.read_excel(seeds_path).set_index("Gauge_ID"),
            pd.read_parquet(next(run_dir.glob("*_predictions.parquet"))))


def load_runs(dirs):
    """{key: (ens, seeds, predictions)} of runs with the same gauges."""
    out = {key: load_run(d) for key, d in dirs.items()}
    assert out["A"][0].index.sort_values().equals(out["B"][0].index.sort_values()), "different gauges"
    return out


def read_attr(name):
    t = pd.read_csv(BASIN / "gauges" / "attributes" / f"{name}.csv", skipinitialspace=True)
    t.columns = t.columns.str.strip()
    t["station_code"] = t["station_code"].astype(str).str.strip()
    return t.set_index("station_code")


def gauge_table(ens_a) -> pd.DataFrame:
    """One row per gauge: name, area, regulation and climate attributes, and their classes."""
    g = ens_a[["name", "area_km2"]].copy()
    anth, clim, hydro = read_attr("anth"), read_attr("clim"), read_attr("hydro")
    g = g.join(anth[["n_dams", "total_storage"]]).join(clim[["p_mean_anum", "aridity_p_pet"]])
    g["q_mean_mm_day"] = hydro["q_mean"].astype(float).reindex(g.index)
    g["storage_mm"] = 1000 * g["total_storage"] / g["area_km2"]              # million m3 over km2 -> mm
    annual_flow_mcm = g["q_mean_mm_day"] / 1000 * g["area_km2"] * 365.25   # mm/day over km2 -> million m3/year
    g["dor"] = g["total_storage"] / annual_flow_mcm
    none = g["total_storage"].fillna(0) <= 0
    g["area_class"] = pd.cut(g["area_km2"], AREA_BINS, labels=AREA_LABELS, right=False)
    g["dor_class"] = np.where(none, "none", pd.cut(g["dor"], [0, 0.3, 0.8, np.inf], labels=DOR_LABELS[1:],
                                                   right=False).astype(str))
    g["storage_class"] = np.where(none, "none", pd.cut(g["storage_mm"], [0, 100, 250, np.inf],
                                                       labels=STORAGE_LABELS[1:], right=False).astype(str))
    g["dam_class"] = pd.cut(g["n_dams"].fillna(0), [-0.5, 0.5, 3.5, 10.5, np.inf], labels=DAM_LABELS).astype(str)
    g["aridity_class"] = pd.cut(g["aridity_p_pet"], [0.2, 0.5, 0.65, np.inf], labels=ARIDITY_LABELS,
                                right=False).astype(str)
    for col, (_, order) in GROUPS.items():
        g[col] = pd.Categorical(g[col].astype(str), categories=order, ordered=True)
        assert g[col].notna().all(), f"{col}: a gauge outside every class"
    return g


def band_scores(runs) -> pd.DataFrame:
    """Per gauge, model and band: nse, mae, pbias on the scored test days. Thresholds: percentiles of the gauge's
    observed training flows after the warm-up, as the runs compute them."""
    flow = pd.read_csv(BASIN / "gauges" / "streamflow.csv")
    flow.index = pd.to_datetime(flow[["year", "month", "day"]])
    rows = []
    for key, (_, _, pred) in runs.items():
        for gauge, d in pred.groupby("Gauge_ID"):
            train = flow.loc[TRAIN[0]:TRAIN[1], gauge].to_numpy(float)[WARMUP_DAYS:]
            low, high = flow_thresholds(train, np.ones(len(train), bool), LOW_PCT, HIGH_PCT)
            d = d[d["scored"]]
            obs, sim = d["observed_cms"].to_numpy(float), d["pred_ens"].to_numpy(float)
            masks = {"high": obs >= high, "medium": (obs > low) & (obs < high), "low": obs <= low}
            for band, m in masks.items():
                rows.append({"Gauge_ID": gauge, "model": key, "band": band, "days": int(m.sum()),
                             **scores(obs[m], sim[m])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------- tables
def group_table(per_gauge, col) -> pd.DataFrame:
    rows = []
    for cls, d in per_gauge.groupby(col, observed=False):
        rows.append({"class": cls, "n": len(d), "median test NSE, lumped": d["nse_A"].median(),
                     "median test NSE, discretized": d["nse_B"].median(), "median gain": d["gain"].median(),
                     "discretized better at": f"{int((d['gain'] > 0).sum())}/{len(d)}"})
    return pd.DataFrame(rows)


def band_table(bands) -> pd.DataFrame:
    rows = []
    for band in BANDS:
        d = bands[bands["band"] == band].pivot(index="Gauge_ID", columns="model")
        row = {"band": band, "gauges": int(d["nse"]["A"].notna().sum()),
               "median days per gauge": int(d["days"]["A"].median())}
        for metric, better in (("nse", "high"), ("mae", "low"), ("pbias", None)):
            a, b = d[metric]["A"], d[metric]["B"]
            row[f"{metric}, lumped"] = a.median()
            row[f"{metric}, discretized"] = b.median()
            if better:
                ok = a.notna() & b.notna()
                wins = (b[ok] > a[ok]) if better == "high" else (b[ok] < a[ok])
                row[f"{metric}: discretized better at"] = f"{int(wins.sum())}/{int(ok.sum())}"
            else:
                ok = a.notna() & b.notna()
                row["|pbias|: discretized better at"] = f"{int((b[ok].abs() < a[ok].abs()).sum())}/{int(ok.sum())}"
        rows.append(row)
    return pd.DataFrame(rows)


DRIVERS = {"area_km2": "catchment area", "n_dams": "number of dams", "storage_mm": "storage depth",
           "dor": "degree of regulation", "aridity_p_pet": "aridity index P/PET", "p_mean_anum": "mean annual rainfall"}


def drivers_table(per_gauge) -> pd.DataFrame:
    """Spearman correlation of the NSE gain with each gauge attribute, and of the attributes with catchment area."""
    from scipy.stats import spearmanr
    rows = []
    for col, label in DRIVERS.items():
        gain = spearmanr(per_gauge[col], per_gauge["gain"])
        area = spearmanr(per_gauge[col], per_gauge["area_km2"]) if col != "area_km2" else None
        rows.append({"attribute": label, "rho with NSE gain": gain.statistic, "p": gain.pvalue,
                     "rho with catchment area": np.nan if area is None else area.statistic})
    return pd.DataFrame(rows)


def split_gain(runs, no_rtt):
    """The gain of discretized (6 statics) over lumped (5 statics) in two steps, through the discretized run with the
    same 5 statics -> (table of the steps, {step: (scorecard, per-gauge gain)}, median scores of the three runs)."""
    three = {"L5": runs["A"], "D5": no_rtt, "D6": runs["B"]}
    steps = {"discretizing": ("L5", "D5"), "travel time": ("D5", "D6"), "both": ("L5", "D6")}
    rows, detail = [], {}
    for step, (a, b) in steps.items():
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            card, _ = compare(three[a][0].reset_index(), three[b][0].reset_index(), three[a][1].reset_index(),
                              three[b][1].reset_index(), ("A", "B"))
        nse_a, nse_b = three[a][0]["test_nse_ens"], three[b][0]["test_nse_ens"]
        gain = nse_b.reindex(nse_a.index) - nse_a
        lo, hi = re.search(r"95% CI ([+-][\d.]+) to ([+-][\d.]+)", out.getvalue()).groups()
        detail[step] = (card, gain)
        rows.append({"step": step, "from": a, "to": b, "median NSE from": nse_a.median(), "median NSE to": nse_b.median(),
                     "median gain": gain.median(), "ci low": float(lo), "ci high": float(hi),
                     "better at": card.iloc[0]["B wins"], "p": card.iloc[0]["p"]})
    medians = pd.DataFrame({k: {"NSE": e["test_nse_ens"].median(), "MAE": e["test_mae_ens"].median(),
                                "|PBIAS|": e["test_pbias_ens"].abs().median(),
                                "high-flow NSE": e["test_fhv_nse_ens"].median(),
                                "low-flow MAE": e["test_flv_mae_ens"].median(),
                                **{c.removeprefix("test_nse_"): s[c].median() for c in s if c.startswith("test_nse_s")}}
                            for k, (e, s, _) in three.items()}).T
    return pd.DataFrame(rows), detail, medians


# ---------------------------------------------------------------------------------------------------- figures
def clip(values):
    return np.maximum(np.asarray(values, float), NSE_CLIP)


def save(fig, name):
    path = OUT / "figures" / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def short(name):
    return name.replace(" (seasonal)", "")


def place_labels(ax, points, texts, obstacles=(), fontsize=7, color="0.2"):
    """Label points without overlap: try spots right, left, above and below each point, and keep the first one that
    clears the labels already placed and every marker in `obstacles` (data coordinates)."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    marker_boxes = [Bbox.from_bounds(px - 5, py - 5, 10, 10)
                    for px, py in ax.transData.transform(np.asarray(list(obstacles) or list(points), float))]
    axes_box = ax.get_window_extent(renderer)
    spots = [(6, -3, "left"), (-6, -3, "right"), (6, 6, "left"), (-6, 6, "right"), (6, -12, "left"),
             (-6, -12, "right"), (0, 9, "center"), (0, -15, "center"), (14, 14, "left"), (-14, 14, "right"),
             (14, -20, "left"), (-14, -20, "right"), (20, 24, "left"), (-20, -28, "right")]
    placed = []
    for (x, y), text in sorted(zip(points, texts), key=lambda p: -p[0][1]):
        for k, (dx, dy, ha) in enumerate(spots):
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize, ha=ha,
                            color=color, zorder=7,
                            arrowprops=dict(arrowstyle="-", color="0.6", lw=0.5, shrinkA=0, shrinkB=3)
                            if k >= 8 else None)
            t.update_positions(renderer)
            box = Text.get_window_extent(t, renderer).expanded(1.04, 1.1)    # the text only, not the leader
            inside = axes_box.x0 <= box.x0 and box.x1 <= axes_box.x1 and axes_box.y0 <= box.y0 and box.y1 <= axes_box.y1
            if inside and not any(box.overlaps(b) for b in placed + marker_boxes):
                placed.append(box)
                break
            t.remove()
        else:
            t = ax.annotate(text, (x, y), xytext=(6, -3), textcoords="offset points", fontsize=fontsize,
                            color=color, zorder=7)
            t.update_positions(renderer)
            placed.append(Text.get_window_extent(t, renderer))


def bottom_legend(fig, handles, ncol=None):
    fig.legend(handles=handles, loc="lower center", ncol=ncol or len(handles), fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.01))


def model_handles(bar=True):
    return [plt.Line2D([], [], marker="o", ls="", color=COLOR[k], markeredgecolor="k", markeredgewidth=0.3,
                       label=f"{MODELS[k]}" + (" (bar: median)" if bar else "")) for k in MODELS]


def line_handle(label, ls="-"):
    return plt.Line2D([], [], color="0.35", lw=0.8, ls=ls, label=label)


PAIR_HANDLE = plt.Line2D([], [], color="0.75", lw=0.7, label="grey line: same gauge")


def fig_cdf(runs):
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for key, (ens, seeds, _) in runs.items():
        for c in [c for c in seeds.columns if c.startswith("test_nse_s")]:
            x = np.sort(clip(seeds[c].dropna()))
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=COLOR[key], lw=0.8, alpha=0.35)
        x = np.sort(clip(ens["test_nse_ens"].dropna()))
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=COLOR[key], lw=2.2,
                label=f"{MODELS[key]}: 3-seed ensemble (median {np.median(x):.3f})")
    ax.plot([], [], color="0.5", lw=0.8, alpha=0.6, label="single seeds (faint lines)")
    ax.axvline(0, ls="-", **REF, label="NSE = 0")
    ax.axhline(0.5, ls=":", **REF, label="CDF = 0.5 (median)")
    ax.set(xlim=NSE_LIM, ylim=(0, 1), xlabel="Test NSE (2000-2010; below -1 drawn at -1)",
           ylabel="Fraction of gauges with NSE ≤ x")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    return save(fig, "fig01_cdf_test_nse.png")


def fig_scatter(per_gauge):
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    a, b = clip(per_gauge["nse_A"]), clip(per_gauge["nse_B"])
    better = (per_gauge["gain"] > 0).to_numpy()
    ax.scatter(a[better], b[better], s=40, color=COLOR["B"], edgecolor="k", lw=0.4,
               label=f"discretized better ({int(better.sum())} gauges)")
    ax.scatter(a[~better], b[~better], s=40, color=COLOR["A"], edgecolor="k", lw=0.4,
               label=f"lumped better ({int((~better).sum())} gauges)")
    ax.plot(NSE_LIM, NSE_LIM, ls="-", **REF, label="1:1 line (equal NSE)")
    ax.axhline(0, ls=":", **REF)
    ax.axvline(0, ls=":", **REF, label="NSE = 0")
    ax.set(xlim=NSE_LIM, ylim=NSE_LIM, xlabel="Test NSE, lumped", ylabel="Test NSE, discretized", aspect="equal")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    sel = (per_gauge["gain"].abs() >= 0.15) | (per_gauge[["nse_A", "nse_B"]].min(axis=1) < 0)
    place_labels(ax, list(zip(a[sel.to_numpy()], b[sel.to_numpy()])), [short(n) for n in per_gauge["name"][sel]],
                 obstacles=list(zip(a, b)))
    return save(fig, "fig02_scatter_test_nse.png")


def paired_panel(ax, values_a, values_b, classes, order, ylabel, ylim, clip_low=None, clip_high=None,
                 ref=0.0, log=False):
    """Per class: lumped points left, discretized right, a grey line joins each gauge's pair; bars at the medians
    (taken before clipping)."""
    for i, cls in enumerate(order):
        m = (classes == cls).to_numpy()
        a, b = np.asarray(values_a, float)[m], np.asarray(values_b, float)[m]
        med_a, med_b = np.nanmedian(a) if len(a) else np.nan, np.nanmedian(b) if len(b) else np.nan
        a, b = np.clip(a, clip_low, clip_high), np.clip(b, clip_low, clip_high)
        for ya, yb in zip(a, b):
            ax.plot([i - 0.17, i + 0.17], [ya, yb], color="0.75", lw=0.7, zorder=1)
        ax.scatter(np.full(len(a), i - 0.17), a, s=22, color=COLOR["A"], edgecolor="k", lw=0.3, zorder=3)
        ax.scatter(np.full(len(b), i + 0.17), b, s=22, color=COLOR["B"], edgecolor="k", lw=0.3, zorder=3)
        for med, lo, hi, key in ((med_a, i - 0.32, i - 0.04, "A"), (med_b, i + 0.04, i + 0.32, "B")):
            if np.isfinite(med):
                ax.hlines(np.clip(med, clip_low, clip_high), lo, hi, color=COLOR[key], lw=2.5, zorder=4)
    if ref is not None:
        ax.axhline(ref, ls="-", **REF)
    if log:
        ax.set_yscale("log")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{c}\n(n = {int((classes == c).sum())})" for c in order], fontsize=8)
    ax.set(ylabel=ylabel, ylim=ylim, xlim=(-0.6, len(order) - 0.4))
    ax.grid(axis="y", alpha=0.25)


def fig_bands(bands):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [2, 3]})
    piv = bands.pivot_table(index=["Gauge_ID", "band"], columns="model", values=["nse", "pbias"]).reset_index()
    hm = piv[piv["band"] != "low"]
    paired_panel(axes[0], hm[("nse", "A")], hm[("nse", "B")], hm["band"], BANDS[:2], "Test NSE within the band",
                 (-3.15, 1.0), clip_low=-3)
    axes[0].set_title("(a) NSE, high and medium flows\n(below -3 drawn at -3)", fontsize=9, loc="left")
    ratio = {k: 1 + piv[("pbias", k)] / 100 for k in MODELS}
    paired_panel(axes[1], ratio["A"], ratio["B"], piv["band"], BANDS, "Predicted / observed volume (log scale)",
                 (0.1, 100), clip_low=0.1, clip_high=100, ref=1.0, log=True)
    axes[1].set_title("(b) Volume ratio = 1 + PBIAS/100, all bands\n(outside 0.1-100 drawn at the edge)", fontsize=9,
                      loc="left")
    bottom_legend(fig, model_handles() + [PAIR_HANDLE, line_handle("(a) NSE = 0;  (b) ratio = 1, no bias")])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return save(fig, "fig03_flow_bands.png")


def fig_group(per_gauge, cols, name, width=4.6):
    fig, axes = plt.subplots(1, len(cols), figsize=(width * len(cols), 4.3), squeeze=False)
    for i, (ax, col) in enumerate(zip(axes[0], cols)):
        title, order = GROUPS[col]
        paired_panel(ax, per_gauge["nse_A"], per_gauge["nse_B"], per_gauge[col], order, "Test NSE", NSE_LIM,
                     clip_low=NSE_CLIP)
        ax.set_title(f"({'abc'[i]}) {title}" if len(cols) > 1 else title, fontsize=9, loc="left")
    bottom_legend(fig, model_handles() + [PAIR_HANDLE, line_handle("NSE = 0")])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save(fig, name)


def fig_climate(per_gauge):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    paired_panel(axes[0], per_gauge["nse_A"], per_gauge["nse_B"], per_gauge["aridity_class"], ARIDITY_LABELS,
                 "Test NSE", NSE_LIM, clip_low=NSE_CLIP)
    axes[0].set_title("(a) Test NSE by aridity class\n(P/PET: semi-arid < 0.5, dry sub-humid 0.5-0.65, humid > 0.65)",
                      fontsize=9, loc="left")
    ax = axes[1]
    top = 0.6
    gain = per_gauge["gain"].to_numpy()
    shown = np.minimum(gain, top)
    c = np.where(gain > 0, COLOR["B"], COLOR["A"])
    over = gain > top
    ax.scatter(per_gauge["p_mean_anum"][~over], shown[~over], s=36, color=c[~over], edgecolor="k", lw=0.4)
    ax.scatter(per_gauge["p_mean_anum"][over], shown[over], s=60, marker="^", color=c[over], edgecolor="k", lw=0.4)
    ax.axhline(0, ls="-", **REF)
    ax.set(xlabel="Mean annual rainfall of the watershed (mm)", ylabel="NSE gain (discretized - lumped)",
           ylim=(-0.15, top + 0.05))
    ax.set_title(f"(b) NSE gain against rainfall\n(gain above {top} drawn at {top} as a triangle)", fontsize=9,
                 loc="left")
    ax.grid(alpha=0.25)
    sel = np.abs(gain) >= 0.15
    labels = [f"{short(n)} ({g:+.2f})" if g > top else short(n)
              for n, g in zip(per_gauge["name"][sel], gain[sel])]
    bottom_legend(fig, model_handles() + [PAIR_HANDLE, line_handle("(a) NSE = 0;  (b) gain = 0")])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    place_labels(ax, list(zip(per_gauge["p_mean_anum"][sel], shown[sel])), labels,
                 obstacles=list(zip(per_gauge["p_mean_anum"], shown)))
    return save(fig, "fig06_climate.png")


def fig_split(per_gauge, detail):
    """NSE gain against catchment area, for each of the two steps of split_gain."""
    panels = [("discretizing", "(a) Discretizing, same 5 statics\n(discretized - lumped)", COLOR_NO_RTT, COLOR["A"],
               ("discretized better", "lumped better")),
              ("travel time", "(b) Adding relative_travel_time\n(discretized, 6 statics - 5 statics)", COLOR["B"],
               COLOR_NO_RTT, ("with it better", "without it better"))]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    labels = []
    for ax, (step, title, up, down, words) in zip(axes, panels):
        gain = detail[step][1].reindex(per_gauge.index).to_numpy()
        area, shown = per_gauge["area_km2"].to_numpy(), np.clip(gain, -SPLIT_CLIP, SPLIT_CLIP)
        color = np.where(gain > 0, up, down)
        for m, marker, size in ((np.abs(gain) <= SPLIT_CLIP, "o", 36), (gain > SPLIT_CLIP, "^", 60),
                                (gain < -SPLIT_CLIP, "v", 60)):
            ax.scatter(area[m], shown[m], s=size, marker=marker, color=color[m], edgecolor="k", lw=0.4, zorder=3)
        ax.axhline(0, ls="-", **REF)
        ax.axhline(np.median(gain), color="k", lw=1.2, ls="--", zorder=1)
        ax.set(xscale="log", xlabel="Catchment area (km², log scale)", ylim=(-SPLIT_CLIP - 0.08, SPLIT_CLIP + 0.08))
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(alpha=0.25)
        ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, markeredgecolor="k", markeredgewidth=0.3,
                                      label=f"{w} ({n} gauges)")
                           for c, w, n in ((up, words[0], int((gain > 0).sum())),
                                           (down, words[1], int((gain <= 0).sum())))]
                  + [plt.Line2D([], [], color="k", lw=1.2, ls="--", label=f"median gain {np.median(gain):+.3f}"),
                     line_handle("gain = 0")], loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8,
                  frameon=False)
        sel = np.abs(gain) >= 0.15
        labels.append((ax, area, shown, sel, [f"{short(n)} ({v:+.2f})" if abs(v) > SPLIT_CLIP else short(n)
                                              for n, v in zip(per_gauge["name"][sel], gain[sel])]))
    axes[0].set_ylabel("Gain in test NSE")
    fig.tight_layout()
    for ax, area, shown, sel, texts in labels:
        if sel.any():
            place_labels(ax, list(zip(area[sel], shown[sel])), texts, obstacles=list(zip(area, shown)))
    return save(fig, "fig08_split.png")


def fig_map(per_gauge):
    layers = {n: gpd.read_file(BASIN / "basin.gpkg", layer=n) for n in ("boundary", "streams", "gauges")}
    streams = layers["streams"][layers["streams"]["strahler_order"] >= 5]
    pts = layers["gauges"].set_index("station_code").loc[per_gauge.index, ["geometry"]]
    pts = pts.join(per_gauge[["name", "nse_A", "nse_B", "gain", "area_km2"]])
    def size(area):
        return 15 + 70 * (np.log10(area) - 2.5) / 2.5
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    panels = [("nse_A", "(a) Test NSE, lumped", "RdYlBu", (NSE_CLIP, 1)),
              ("nse_B", "(b) Test NSE, discretized", "RdYlBu", (NSE_CLIP, 1)),
              ("gain", "(c) NSE gain, discretized - lumped", "RdBu", (-GAIN_LIM, GAIN_LIM))]
    p = pts.sort_values("area_km2", ascending=False)             # big catchments first, small ones on top
    for ax, (col, title, cmap, (vmin, vmax)) in zip(axes, panels):
        layers["boundary"].boundary.plot(ax=ax, color="0.3", lw=0.8)
        streams.plot(ax=ax, color="#8fb8de", lw=(streams["strahler_order"] - 4) * 0.45)
        sc = ax.scatter(p.geometry.x, p.geometry.y, c=p[col].clip(vmin, vmax), cmap=cmap, vmin=vmin, vmax=vmax,
                        s=size(p["area_km2"]), edgecolor="k", lw=0.5, zorder=5)
        cb = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.01, orientation="horizontal",
                          extend="min" if col != "gain" else "both")
        cb.set_label("Test NSE (below -1 drawn at -1)" if col != "gain" else
                     f"NSE gain (beyond ±{GAIN_LIM} drawn at the end; blue: discretized better)", fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_axis_off()
        ax.set_aspect("equal")
    handles = [plt.scatter([], [], s=size(a), color="w", edgecolor="k", lw=0.5, label=f"{a:,} km²")
               for a in (500, 5000, 60000)]
    handles += [plt.Line2D([], [], color="#8fb8de", lw=1.2, label="river (Strahler order ≥ 5)"),
                plt.Line2D([], [], color="0.3", lw=0.8, label="basin boundary")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False,
               title="marker: one gauge, size = catchment area", title_fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    sel = p["gain"].abs() >= 0.1
    place_labels(axes[2], list(zip(p.geometry.x[sel], p.geometry.y[sel])),
                 [f"{short(n)} ({g:+.2f})" for n, g in zip(p["name"][sel], p["gain"][sel])],
                 obstacles=list(zip(p.geometry.x, p.geometry.y)))
    return save(fig, "fig07_map.png")


# ---------------------------------------------------------------------------------------------------- main
def analyse():
    for sub in ("figures", "tables"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    dirs = run_dirs()
    runs = load_runs(dirs)
    ens_a, ens_b = runs["A"][0], runs["B"][0].loc[runs["A"][0].index]
    g = gauge_table(ens_a)
    per_gauge = g.copy()
    for key, ens in (("A", ens_a), ("B", ens_b)):
        for m in ("test_nse", "test_mae", "test_pbias", "test_fhv_nse", "test_flv_mae", "train_nse"):
            per_gauge[f"{m.replace('test_', '')}_{key}"] = ens[f"{m}_ens"]
    per_gauge["gain"] = per_gauge["nse_B"] - per_gauge["nse_A"]
    bands = band_scores(runs)
    no_rtt = load_run(run_config(find("3", NO_RTT_RUN)).run_dir)
    assert no_rtt[0].index.sort_values().equals(ens_a.index.sort_values()), "different gauges"
    split, split_detail, split_medians = split_gain(runs, no_rtt)
    per_gauge["nse_no_rtt"] = no_rtt[0]["test_nse_ens"]
    for step, col in (("discretizing", "gain_discretizing"), ("travel time", "gain_travel_time")):
        per_gauge[col] = split_detail[step][1]

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        card, table = compare(runs["A"][0].reset_index(), runs["B"][0].reset_index(), runs["A"][1].reset_index(),
                              runs["B"][1].reset_index(), ("A", "B"))
    extra = {k: summary_row(spec, dirs[k])
             for k, spec in (("A", phase3_lumped_partner()), ("B", find("3", DISCRETIZED_RUN)))}
    gain_ci = out.getvalue()

    tables = {"scorecard": card, "flow_bands": band_table(bands),
              **{col.replace("_class", ""): group_table(per_gauge, col) for col in GROUPS},
              "drivers": drivers_table(per_gauge), "split": split,
              "split_medians": split_medians.rename_axis("run").reset_index()}
    per_gauge_out = per_gauge.sort_values("area_km2")
    for name, t in {**tables, "per_gauge": per_gauge_out.reset_index(), "band_scores_per_gauge": bands}.items():
        t.to_csv(OUT / "tables" / f"{name}.csv", index=False, float_format="%.4f")
    figs = {"cdf": fig_cdf(runs), "scatter": fig_scatter(per_gauge), "bands": fig_bands(bands),
            "area": fig_group(per_gauge, ["area_class"], "fig04_area.png", width=8.0),
            "regulation": fig_group(per_gauge, ["dor_class", "storage_class", "dam_class"], "fig05_regulation.png"),
            "climate": fig_climate(per_gauge), "map": fig_map(per_gauge),
            "split": fig_split(per_gauge, split_detail)}
    return dict(per_gauge=per_gauge, bands=bands, card=card, table=table, extra=extra, tables=tables, figs=figs,
                gain_ci=gain_ci, split_detail=split_detail)


def main():
    res = analyse()
    from .report_docx import write_docx
    path = write_docx(res)
    print(f"report -> {path}")
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(res["card"].to_string(index=False))
        print(res["gain_ci"])
        for name, t in res["tables"].items():
            if name != "scorecard":
                print(f"\n== {name}\n{t.to_string(index=False)}")
    print("\nfigures:", *[p.name for p in res["figs"].values()])
    return res


if __name__ == "__main__":
    main()
