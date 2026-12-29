"""The six experiments of configs/experiments.yaml side by side, and its paired comparisons.

    python -m model.compare_experiments --basin 04 [--lr-strategy plateau] [--run-tag TAG]

Reads the metrics files of every model's run folder (models/<Model>_<lr strategy>[_<run_tag>]/). Two baselines keep the
effect of the discretization apart from that of the network:

    Baseline 1   Local-LLSTM -> Local-DLSTM: the discretization on a standard LSTM
    Baseline 2   Regional-EA-LSTM-Lumped -> Regional-EA-LSTM-Discretized: the same on a literature architecture

Within a pair everything but the discretization is the same (relative_travel_time exists only for mini-catchments).
Between LSTM and EA-LSTM the output head and the initialisation differ too, so that gap is not the architecture alone.

Writes models/comparison_<lr strategy>[_<run_tag>]/comparison.xlsx: sheet summary (medians over the gauges every model
scored, seed ensemble), sheet pairs (median, wins and paired Wilcoxon test per metric, model.compare_runs), and sheet
test_nse (per gauge). Models that have not been run are named and left out.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .compare_runs import check_comparable, compare
from .experiment_config import CONFIG_FILE, LR_STRATEGIES, MODELS, build_run_config, read_experiments
from .settings import OUTPUTS_DIR

METRICS = [f"{split}_{metric}" for split in ("train", "test") for metric in ("nse", "nse_star", "mae", "pbias")]


def read_runs(run_cfgs) -> dict:
    """{model: (ensemble table, per-seed table)} of the models with finished metrics files."""
    runs = {}
    for name, run_cfg in run_cfgs.items():
        paths = [run_cfg.metrics_path(MODELS[name].unit, kind) for kind in ("ens", "seeds")]
        if all(path.exists() for path in paths):
            runs[name] = tuple(pd.read_excel(path, sheet_name="metrics", dtype={"Gauge_ID": str}) for path in paths)
        else:
            print(f"not run yet: {name} (no metrics in {run_cfg.run_dir})")
    return runs


def summary_table(runs) -> pd.DataFrame:
    """One row per model: medians over the gauges that every model scored, so the rows compare."""
    scored = [set(ens.loc[ens["test_nse_ens"].notna(), "Gauge_ID"]) for ens, _ in runs.values()]
    common = sorted(set.intersection(*scored))
    rows = []
    for name, (ens, seeds) in runs.items():
        table = ens.set_index("Gauge_ID").loc[common]
        epochs = seeds.set_index("Gauge_ID").loc[common].filter(regex=r"^scored_epoch_s\d+$")
        rows.append({"model": name, "gauges": len(common), "gauges_scored": int(ens["test_nse_ens"].notna().sum()),
                     **{f"median_{m}": table[f"{m}_ens"].median() for m in METRICS},
                     "median_abs_test_pbias": table["test_pbias_ens"].abs().median(),
                     "gauges_test_nse_ge_0.5": int((table["test_nse_ens"] >= 0.5).sum()),
                     "median_scored_epoch": float(epochs.stack().median()) if len(common) else float("nan")})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--basin", required=True)
    p.add_argument("--config", type=Path, default=CONFIG_FILE)
    p.add_argument("--lr-strategy", choices=LR_STRATEGIES, default=None, help="default: the config file's")
    p.add_argument("--run-tag", default="")
    p.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    a = p.parse_args(argv)
    content = read_experiments(a.config)
    strategy = a.lr_strategy or content["learning_rate"]["strategy"]
    run_cfgs = {name: replace(build_run_config(name, a.config), basin=str(a.basin).zfill(2), lr_strategy=strategy,
                              run_tag=a.run_tag, outputs_dir=a.outputs_dir) for name in content["models"]}
    runs = read_runs(run_cfgs)
    if not runs:
        raise SystemExit("no model has been run with this strategy and tag")
    first = next(iter(runs))
    for name in list(runs)[1:]:
        print(f"\n{first} vs {name}:")
        check_comparable(run_cfgs[first].run_dir, run_cfgs[name].run_dir)          # same gauges and periods, or stop

    summary, cards = summary_table(runs), []
    for title, (reference, candidate) in content["comparisons"].items():
        if reference not in runs or candidate not in runs:
            print(f"\n{title}: skipped, {[n for n in (reference, candidate) if n not in runs]} not run yet")
            continue
        print(f"\n=== {title}: {reference} -> {candidate}")
        card, _ = compare(runs[reference][0], runs[candidate][0], runs[reference][1], runs[candidate][1],
                          names=(reference, candidate))
        card = card.rename(columns={f"median {reference}": "median reference", f"median {candidate}": "median candidate",
                                    f"{candidate} wins": "candidate wins"})
        cards.append(card.assign(comparison=title, reference=reference, candidate=candidate))
    pairs = pd.concat(cards, ignore_index=True) if cards else pd.DataFrame()
    if len(pairs):
        pairs = pairs[["comparison", "reference", "candidate", *[c for c in pairs if c not in
                                                                 ("comparison", "reference", "candidate")]]]
    per_gauge = pd.concat({name: ens.set_index("Gauge_ID")["test_nse_ens"] for name, (ens, _) in runs.items()}, axis=1)

    out_dir = run_cfgs[first].folder(f"comparison_{strategy}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_dir / "comparison.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        pairs.to_excel(writer, sheet_name="pairs", index=False)
        per_gauge.to_excel(writer, sheet_name="test_nse")
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print("\n" + summary.set_index("model").T.to_string())
        if len(pairs):
            print("\n" + pairs.drop(columns=["reference", "candidate"]).to_string(index=False))
    print(f"\n-> {out_dir / 'comparison.xlsx'}")
    return summary, pairs


if __name__ == "__main__":
    main()
