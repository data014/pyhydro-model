"""Report: local LSTMs (one model per gauge) against the regional LSTMs, Krishna basin (phase 4 and its partners).

    python -m experiments.lumped_lstm_setup.local_report

Every model is scored with the average prediction of seeds 1-3, on the same 29 gauges and test days (2000-06-01 ..
2010-05-31); the 5 seeds of local-llstm appear only in the table of single seeds. Writes docs/local_vs_regional/:
figures/*.png, tables/*.csv and local_vs_regional_krishna.docx (text: local_report_docx.py).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from model.compare_runs import check_comparable, compare, find_metrics  # noqa: E402

from .compare import holm, summary_row  # noqa: E402
from .local_seeds import matched_dir  # noqa: E402
from .report import AREA_BINS, AREA_LABELS, NSE_LIM, REF, ROOT, clip, short  # noqa: E402
from .runs import phase4, phase4_regional_partners, run_config  # noqa: E402

OUT = ROOT / "docs" / "local_vs_regional"

# run name: (key, label, colour), in the order of every table and legend
MODELS = {
    "local-llstm": ("L", "Local lumped, no statics", "#E08214"),
    "local-dlstm-nostatics": ("D", "Local discretized, no statics", "#74ADD1"),
    "local-dlstm-statics": ("DS", "Local discretized, 6 statics", "#2166AC"),
    "kratzert_exp_A45_nostatics": ("R", "Regional lumped, no statics", "#A6D96A"),
    "kratzert_exp_A45_statics": ("RS", "Regional lumped, 5 statics", "#1B7837"),
    "regional-lstm-statics-discretized": ("RD", "Regional discretized, 6 statics", "#6A6A6A"),
}
KEYS = [v[0] for v in MODELS.values()]
LABEL = {k: label for k, label, _ in MODELS.values()}
COLOR = {k: color for k, _, color in MODELS.values()}
# (A, B, what changes): B's wins are counted
PAIRS = [("R", "L", "one regional model or one model per gauge (lumped, no statics)"),
         ("L", "D", "lumped or discretized (local, no statics)"),
         ("D", "DS", "without or with 6 statics (local discretized)"),
         ("RS", "L", "regional lumped with statics or local lumped"),
         ("RS", "D", "regional lumped with statics or local discretized"),
         ("RS", "DS", "regional lumped with statics or local discretized with statics"),
         ("RD", "DS", "one regional model or one model per gauge (discretized, 6 statics)")]
PANELS = PAIRS[:6]
HYDROGRAPH_MODELS = ("L", "DS", "RS")


def load(smoke=False):
    """{key: dict(spec, dir, matched, ens, seeds, pred)}; smoke: the local runs of phase4_smoke."""
    out = {}
    for spec in [*phase4(), *phase4_regional_partners()]:
        run_dir = run_config(spec, smoke=smoke and spec.phase == "phase4").run_dir
        matched = matched_dir(run_dir)
        ens, seeds = (pd.read_excel(p).set_index("Gauge_ID") for p in find_metrics(matched))
        pred = pd.read_parquet(next(run_dir.glob("*_predictions.parquet")))
        cols = [c for c in ("pred_s1", "pred_s2", "pred_s3") if c in pred]
        pred["pred"] = pred[cols].mean(axis=1)             # seeds 1-3 only
        out[MODELS[spec.name][0]] = dict(spec=spec, dir=run_dir, matched=matched, ens=ens, seeds=seeds, pred=pred)
    gauges = out["L"]["ens"].index
    for key, run in out.items():
        check_comparable(out["L"]["matched"], run["matched"])
        assert run["ens"].index.sort_values().equals(gauges.sort_values()), f"{key}: other gauges"
        run["ens"], run["seeds"] = run["ens"].loc[gauges], run["seeds"].loc[gauges]
        assert run["ens"]["test_nse_ens"].notna().all(), f"{key}: a gauge without a score"
    return {k: out[k] for k in KEYS}


# ---------------------------------------------------------------------------------------------------- tables
def runs_table(runs):
    rows = []
    for key, run in runs.items():
        s, nse = summary_row(run["spec"], run["matched"]), run["ens"]["test_nse_ens"]
        rows.append({"key": key, "model": LABEL[key], **{k: s[k] for k in (
            "test NSE", "test MAE", "test |PBIAS|", "high-flow NSE", "high-flow MAE", "low-flow MAE", "train NSE",
            "train-test drop", "seed spread")},
            "gauges NSE >= 0.5": int((nse >= 0.5).sum()), "gauges NSE < 0": int((nse < 0).sum())})
    return pd.DataFrame(rows)


def wins_per_seed(seeds_a, seeds_b):
    """Gauges where B's test NSE is higher, seed by seed (seeds 1-3 of both)."""
    cols = [c for c in seeds_a if c.startswith("test_nse_s") and c in seeds_b]
    return ", ".join(str(int((seeds_b[c] > seeds_a[c]).sum())) for c in cols)


def pairs_table(runs):
    rows, cards = [], {}
    for a, b, what in PAIRS:
        card, table = compare(*(runs[k][part].reset_index() for part in ("ens", "seeds") for k in (a, b)), ("A", "B"))
        gain = table["test_nse_gain"]
        rng = np.random.default_rng(0)
        ci = np.percentile(np.median(rng.choice(gain.to_numpy(), (10_000, len(gain))), axis=1), [2.5, 97.5])
        rows.append({"A": a, "B": b, "what": what, "gain": gain.median(), "ci_low": ci[0], "ci_high": ci[1],
                     "B wins": int((gain > 0).sum()), "n": len(gain), "p": card.iloc[0]["p"],
                     "B wins per seed": wins_per_seed(runs[a]["seeds"], runs[b]["seeds"])})
        cards[a, b] = card
    pairs = pd.DataFrame(rows)
    pairs["p_holm"] = holm(pairs["p"])
    return pairs, cards


SECONDARY = {"MAE": "Test MAE m3/s", "low-flow MAE": "Low-flow MAE m3/s", "high-flow NSE": "High-flow NSE",
             "|PBIAS|": "|Test PBIAS| %"}


def secondary_table(pairs, cards):
    """The other scores of every pair: gauges where B is better, and p Holm-corrected over the pairs of each score."""
    t = pairs[["A", "B"]].copy()
    for name, metric in SECONDARY.items():
        rows = [cards[a, b].set_index("metric").loc[metric] for a, b in zip(t["A"], t["B"])]
        t[f"{name}: B better"] = [r["B wins"] for r in rows]
        t[f"{name}: p"] = holm([r["p"] for r in rows])
    return t


def seeds_table(runs):
    """Median test NSE over the gauges of every single seed, of their average, and the spread per gauge."""
    rows = []
    for key, run in runs.items():
        seeds = pd.read_excel(find_metrics(run["dir"])[1])
        cols = [c for c in seeds.columns if c.startswith("test_nse_s")]
        row = {"model": LABEL[key], **{f"seed {c.removeprefix('test_nse_s')}": seeds[c].median() for c in cols},
               "average of seeds 1-3": run["ens"]["test_nse_ens"].median()}
        if len(cols) > 3:
            row["average of all 5"] = pd.read_excel(find_metrics(run["dir"])[0])["test_nse_ens"].median()
        rows.append(row)
    table = pd.DataFrame(rows)
    return table[["model", *sorted(c for c in table if c.startswith("seed ")),
                  *[c for c in ("average of seeds 1-3", "average of all 5") if c in table]]]


def gauge_scores(runs):
    base = runs["L"]["ens"]
    t = pd.DataFrame({"name": base["name"], "area_km2": base["area_km2"]})
    for key, run in runs.items():
        t[f"nse_{key}"] = run["ens"]["test_nse_ens"]
    t["area_class"] = pd.cut(t["area_km2"], AREA_BINS, labels=AREA_LABELS, right=False)
    return t


def area_table(scores):
    t = scores.groupby("area_class", observed=False)[[f"nse_{k}" for k in KEYS]].median()
    t.insert(0, "gauges", scores["area_class"].value_counts().reindex(AREA_LABELS))
    return t.reset_index()


# ---------------------------------------------------------------------------------------------------- figures
def save(fig, folder, name):
    path = folder / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_cdf(runs, folder):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for key, run in runs.items():
        nse = run["ens"]["test_nse_ens"]
        x = np.sort(clip(nse))
        ax.step(np.r_[x, NSE_LIM[1]], np.r_[np.arange(1, len(x) + 1), len(x)] / len(x), where="post",
                color=COLOR[key], lw=2, ls="--" if key == "RD" else "-", label=f"{LABEL[key]} ({nse.median():.3f})")
    ax.axvline(0, ls="-", **REF)
    ax.axhline(0.5, ls=":", **REF)
    ax.annotate("NSE = 0", (0, 0.01), xytext=(3, 0), textcoords="offset points", fontsize=8, color="0.35")
    ax.annotate("half of the gauges", (NSE_LIM[0], 0.5), xytext=(4, 3), textcoords="offset points", fontsize=8,
                color="0.35")
    ax.set(xlim=NSE_LIM, ylim=(0, 1), xlabel="Test NSE (below -1 drawn at -1)", ylabel="Fraction of gauges with NSE ≤ x")
    ax.legend(loc="upper left", fontsize=8, frameon=False, title="model (median test NSE)", title_fontsize=8)
    ax.grid(alpha=0.25)
    return save(fig, folder, "fig01_cdf_test_nse.png")


def fig_scatter(scores, pairs, folder):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.6), sharex=True, sharey=True)
    for i, (ax, (a, b, _)) in enumerate(zip(axes.flat, PANELS)):
        x, y = clip(scores[f"nse_{a}"]), clip(scores[f"nse_{b}"])
        better = (scores[f"nse_{b}"] > scores[f"nse_{a}"]).to_numpy()
        ax.scatter(x[better], y[better], s=26, color=COLOR[b], edgecolor="k", lw=0.4)
        ax.scatter(x[~better], y[~better], s=26, color=COLOR[a], edgecolor="k", lw=0.4)
        ax.plot(NSE_LIM, NSE_LIM, ls="-", **REF)
        ax.axhline(0, ls=":", **REF)
        ax.axvline(0, ls=":", **REF)
        row = pairs[(pairs["A"] == a) & (pairs["B"] == b)].iloc[0]
        ax.text(0.03, 0.97, f"above the line: {row['B wins']} of {row['n']}\nmedian gain {row['gain']:+.3f}\n"
                f"Holm p = {row['p_holm']:.3f}", transform=ax.transAxes, va="top", fontsize=8)
        ax.set(xlim=NSE_LIM, ylim=NSE_LIM, aspect="equal")
        ax.set_xlabel(LABEL[a], fontsize=8.5)
        ax.set_ylabel(LABEL[b], fontsize=8.5)
        ax.tick_params(labelbottom=True, labelleft=True, labelsize=8)
        ax.set_title(f"({'abcdef'[i]})", fontsize=9, loc="left")
        ax.grid(alpha=0.25)
    handles = [plt.Line2D([], [], color="0.35", lw=0.8, label="1:1 line (equal NSE)"),
               plt.Line2D([], [], color="0.35", lw=0.8, ls=":", label="NSE = 0")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save(fig, folder, "fig02_scatter_test_nse.png")


def fig_area(scores, folder):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    offsets = np.linspace(-0.35, 0.35, len(KEYS))
    for i, cls in enumerate(AREA_LABELS):
        d = scores[scores["area_class"] == cls]
        for key, dx in zip(KEYS, offsets):
            nse = d[f"nse_{key}"]
            ax.scatter(np.full(len(d), i + dx), clip(nse), s=20, color=COLOR[key], edgecolor="k", lw=0.3, zorder=3)
            ax.hlines(clip([nse.median()]), i + dx - 0.06, i + dx + 0.06, color=COLOR[key], lw=3, zorder=2)
        if i:
            ax.axvline(i - 0.5, color="0.9", lw=0.8, zorder=0)
    ax.axhline(0, ls="-", **REF)
    ax.set_xticks(range(len(AREA_LABELS)))
    ax.set_xticklabels([f"{c}\n(n = {(scores['area_class'] == c).sum()})" for c in AREA_LABELS], fontsize=8.5)
    ax.set(xlim=(-0.5, len(AREA_LABELS) - 0.5), ylim=NSE_LIM, xlabel="Catchment area (km²)",
           ylabel="Test NSE (below -1 drawn at -1)")
    ax.grid(axis="y", alpha=0.25)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLOR[k], markeredgecolor="k", markeredgewidth=0.3,
                          label=LABEL[k]) for k in KEYS]
    handles += [plt.Line2D([], [], color="0.35", lw=0.8, label="NSE = 0"),
                plt.Line2D([], [], color="0.5", lw=3, label="median of the class")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return save(fig, folder, "fig03_area.png")


def pick_hydrographs(scores):
    """Three gauges by rule: where the best local model gains most on the regional lumped model with statics, where the
    gain is the median one, and where it loses most. Only gauges where one of the two has NSE > 0."""
    best = "DS" if scores["nse_DS"].median() >= scores["nse_L"].median() else "L"
    d = scores[scores[[f"nse_{best}", "nse_RS"]].max(axis=1) > 0]
    gain = (d[f"nse_{best}"] - d["nse_RS"]).sort_values()
    return best, [gain.index[-1], gain.index[len(gain) // 2], gain.index[0]]


def typical_year(frame):
    """The June-May year with at least 330 scored days (or the most scored) whose observed mean flow is the median one."""
    d = frame[frame["scored"]]
    year = d["date"].dt.year - (d["date"].dt.month < 6)
    by_year = d.groupby(year)["observed_cms"].agg(["mean", "size"])
    full = by_year[by_year["size"] >= min(330, by_year["size"].max())].sort_values("mean")
    return int(full.index[len(full) // 2])


def fig_hydrographs(runs, scores, folder):
    _, gauges = pick_hydrographs(scores)
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    info = []
    for i, (ax, gauge) in enumerate(zip(axes, gauges)):
        frames = {k: runs[k]["pred"].query("Gauge_ID == @gauge") for k in HYDROGRAPH_MODELS}
        year = typical_year(frames["L"])
        for j, key in enumerate(HYDROGRAPH_MODELS):
            d = frames[key].set_index("date").loc[f"{year}-06-01":f"{year + 1}-05-31"]
            if j == 0:
                ax.plot(d.index, d["observed_cms"], color="k", lw=1.3, label="Observed", zorder=2)
            ax.plot(d.index, d["pred"], color=COLOR[key], lw=1.2, zorder=3,
                    label=f"{LABEL[key]} (NSE {scores.loc[gauge, f'nse_{key}']:.2f})")
        name = short(scores.loc[gauge, "name"])
        info.append((name, year))
        ax.set_title(f"({'abc'[i]}) {name}, {scores.loc[gauge, 'area_km2']:,.0f} km², June {year} - May {year + 1}",
                     fontsize=9.5, loc="left")
        ax.set_ylabel("Discharge (m³/s)")
        ax.set_ylim(bottom=0)
        ax.margins(x=0)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    return save(fig, folder, "fig04_hydrographs.png"), info


# ---------------------------------------------------------------------------------------------------- main
def analyse(out=OUT, smoke=False):
    for sub in ("figures", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    runs = load(smoke)
    scores = gauge_scores(runs)
    pairs, cards = pairs_table(runs)
    tables = {"runs": runs_table(runs), "pairs": pairs, "secondary": secondary_table(pairs, cards),
              "single_seeds": seeds_table(runs), "area": area_table(scores),
              "per_gauge": scores.sort_values("area_km2").reset_index()}
    for name, t in tables.items():
        t.to_csv(out / "tables" / f"{name}.csv", index=False, float_format="%.4f")
    folder = out / "figures"
    hydrographs, info = fig_hydrographs(runs, scores, folder)
    figs = {"cdf": fig_cdf(runs, folder), "scatter": fig_scatter(scores, pairs, folder),
            "area": fig_area(scores, folder), "hydrographs": hydrographs}
    return dict(runs=runs, scores=scores, cards=cards, tables=tables, figs=figs, hydrograph_info=info)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--smoke", action="store_true", help="the smoke runs of phase 4: tables and figures only")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    if args.smoke and args.out == OUT:
        p.error("--smoke needs --out: its numbers must not land in the report folder")
    res = analyse(args.out, args.smoke)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        for name, t in res["tables"].items():
            print(f"\n== {name}\n{t.to_string(index=False)}")
    print(res["hydrograph_info"])
    if not args.smoke:
        from .local_report_docx import write_docx
        print(f"report -> {write_docx(res, args.out)}")


if __name__ == "__main__":
    main()
