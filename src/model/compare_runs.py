"""Paired comparison of two runs on the same gauges: does run B beat run A?

Reads each run folder's <label>_metrics_ens.xlsx and <label>_metrics_seeds.xlsx (eval_report's files) and compares
them gauge by gauge, since both runs predict the same gauges over the same days. Per metric: the median of each run,
the number of gauges where B is better, and a paired Wilcoxon signed-rank p-value. Test NSE decides; the rest say
where each run is strong. Also: a bootstrap 95% CI of the median per-gauge test-NSE gain, the train-to-test drop,
and seed stability (spread of test NSE over seeds, single-seed runs with NSE < 0).

The runs must share gauges, train and test periods (read from training_config.json): a mismatch stops the
comparison, as the scores would not be comparable.

    python -m model.compare_runs outputs/04_krishna/models/regional_llstm_h256b256 \
        outputs/04_krishna/models/regional_seq_static_h256b256 --names baseline statics

Writes <B folder>/compare_vs_<A folder>.csv (one row per gauge) unless --no-save.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# (column stem, label, better: "high" | "low", absolute value first)
METRICS = [("test_nse", "Test NSE (deciding)", "high", False),
           ("test_mae", "Test MAE m3/s", "low", False),
           ("test_pbias", "|Test PBIAS| %", "low", True),
           ("test_fhv_nse", "High-flow NSE", "high", False),
           ("test_fhv_mae", "High-flow MAE m3/s", "low", False),
           ("test_flv_mae", "Low-flow MAE m3/s", "low", False),
           ("train_nse", "Train NSE (not a skill test)", "high", False)]
SAME_SETTINGS = ("train_period", "test_period", "gauges")


def find_metrics(run_dir: Path, label=None) -> tuple[Path, Path]:
    """-> (ens, seeds) metrics files of the run; `label` picks one when the folder holds several models."""
    ens = sorted(run_dir.glob(f"{label or '*'}_metrics_ens.xlsx"))
    if len(ens) != 1:
        found = [p.name for p in run_dir.glob("*_metrics_ens.xlsx")]
        raise SystemExit(f"{run_dir}: expected one *_metrics_ens.xlsx, found {found}; pass --labels")
    seeds = ens[0].with_name(ens[0].name.replace("_metrics_ens", "_metrics_seeds"))
    return ens[0], seeds


def check_comparable(dir_a: Path, dir_b: Path):
    """Stop if the runs' training_config.json differ in gauges or periods; print the settings that differ."""
    cfg = [json.loads((d / "training_config.json").read_text(encoding="utf-8")) for d in (dir_a, dir_b)]
    bad = [k for k in SAME_SETTINGS if cfg[0].get(k) != cfg[1].get(k)]
    if bad:
        raise SystemExit("not comparable, these differ: " + "; ".join(f"{k}: {cfg[0].get(k)} vs {cfg[1].get(k)}"
                                                                       for k in bad))
    skip = set(SAME_SETTINGS) | {"outputs_dir", "torch", "device", "run_tag"}
    diff = {k: (cfg[0].get(k), cfg[1].get(k)) for k in sorted(set(cfg[0]) | set(cfg[1]))
            if k not in skip and cfg[0].get(k) != cfg[1].get(k)}
    for k, (a, b) in diff.items():
        print(f"  differs: {k}: {a} -> {b}")
    if not diff:
        print("  same settings apart from folder names")


def compare(ens_a, ens_b, seeds_a, seeds_b, names=("A", "B"), boot=10_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (scorecard, per-gauge table). B's wins are counted: 'B better' means the second run is better."""
    a, b = ens_a.set_index("Gauge_ID"), ens_b.set_index("Gauge_ID")
    assert a.index.sort_values().equals(b.index.sort_values()), "the runs score different gauges"
    b = b.loc[a.index]
    na, nb = names
    rows = []
    for stem, label, better, absolute in METRICS:
        x, y = a[f"{stem}_ens"], b[f"{stem}_ens"]
        if absolute:
            x, y = x.abs(), y.abs()
        ok = x.notna() & y.notna()
        x, y = x[ok], y[ok]
        wins = int((y > x).sum() if better == "high" else (y < x).sum())
        p = stats.wilcoxon(x, y).pvalue if ok.sum() >= 6 and (x != y).any() else np.nan
        verdict = "no clear winner" if not p < 0.05 else (f"{nb} better" if wins > ok.sum() / 2 else f"{na} better")
        rows.append({"metric": label, f"median {na}": x.median(), f"median {nb}": y.median(),
                     f"{nb} wins": f"{wins}/{int(ok.sum())}", "p": p, "result": verdict})
    card = pd.DataFrame(rows)

    gain = b["test_nse_ens"] - a["test_nse_ens"]
    rng = np.random.default_rng(0)
    ci = np.percentile([np.median(rng.choice(gain.values, len(gain))) for _ in range(boot)], [2.5, 97.5])
    print(f"\nmedian test-NSE gain {nb} - {na}: {gain.median():+.3f}  (95% CI {ci[0]:+.3f} to {ci[1]:+.3f})")
    for t in (0.5, 0.7, 0.8):
        print(f"gauges with test NSE >= {t}: {na} {(a.test_nse_ens >= t).sum()}, {nb} {(b.test_nse_ens >= t).sum()}")
    for name, df in ((na, a), (nb, b)):
        print(f"{name}: median train-to-test NSE drop {(df.train_nse_ens - df.test_nse_ens).median():.3f}")

    sa, sb = seeds_a.set_index("Gauge_ID").loc[a.index], seeds_b.set_index("Gauge_ID").loc[a.index]
    cols, cols_b = ([c for c in s.columns if re.fullmatch(r"test_nse_s\d+", c)] for s in (sa, sb))   # not nse_star
    if cols == cols_b and len(cols) > 1:
        print(f"seeds: {len(cols)} | median spread of test NSE over seeds: {na} {sa[cols].std(axis=1).median():.3f}, "
              f"{nb} {sb[cols].std(axis=1).median():.3f} | single-seed runs with NSE < 0: "
              f"{na} {int((sa[cols] < 0).sum().sum())}, {nb} {int((sb[cols] < 0).sum().sum())}")
        print(f"{nb} wins per seed: " + ", ".join(str(int((sb[c] > sa[c]).sum())) for c in cols) + f" of {len(a)}")
    else:
        print("seeds: the runs used different seeds; per-seed checks skipped")

    table = pd.DataFrame({"name": a["name"], "area_km2": a["area_km2"]})
    for stem, *_ in METRICS + [("test_pbias", None, None, None)]:
        table[f"{stem}_{na}"], table[f"{stem}_{nb}"] = a[f"{stem}_ens"], b[f"{stem}_ens"]
    table["test_nse_gain"] = gain
    return card, table.sort_values("test_nse_gain", ascending=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_a", type=Path, help="reference run folder (e.g. the baseline)")
    p.add_argument("run_b", type=Path, help="candidate run folder; its wins are counted")
    p.add_argument("--names", nargs=2, default=("A", "B"), metavar=("NAME_A", "NAME_B"))
    p.add_argument("--labels", nargs=2, default=(None, None), metavar=("LABEL_A", "LABEL_B"),
                   help="file prefixes when a folder holds several models, e.g. LLSTM LLSTM-regional-seq-static")
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args(argv)

    print(f"A = {args.names[0]}: {args.run_a}\nB = {args.names[1]}: {args.run_b}")
    check_comparable(args.run_a, args.run_b)
    (ea, sa), (eb, sb) = find_metrics(args.run_a, args.labels[0]), find_metrics(args.run_b, args.labels[1])
    card, table = compare(pd.read_excel(ea), pd.read_excel(eb), pd.read_excel(sa), pd.read_excel(sb), args.names)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print("\n" + card.to_string(index=False))
        print("\nper gauge, sorted by test-NSE gain:\n" + table[["name", f"test_nse_{args.names[0]}",
              f"test_nse_{args.names[1]}", "test_nse_gain"]].to_string())
    if not args.no_save:
        out = args.run_b / f"compare_vs_{args.run_a.name}.csv"
        table.to_csv(out)
        print(f"\nper-gauge table -> {out}")


if __name__ == "__main__":
    main()
