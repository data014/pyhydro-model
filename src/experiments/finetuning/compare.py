"""One table for the four Krishna models: Local-LLSTM, Local-DLSTM, Regional-LLSTM, Regional-Local-Finetuned,
plus Regional-Local-Finetuned (LoRA+head) when finetuning_lora_head/ holds its metrics (finetune.py --mode lora_head).

Every model predicts the same gauges over the same train and test years (checked from each run's
training_config.json). Each is read from its eval_report metrics files. Two rows describe the regional model: its
5-seed ensemble (as reported for the local models) and the single seed used as the fine-tuning basemodel (from the
_s<k> columns), which is the like-for-like reference for the fine-tuned model (one basemodel, one adapter per gauge).

Writes <finetuning folder>/comparison_<basin name>.xlsx with three sheets, and one CSV per sheet:
    summary     per model: gauges, median / mean / quartiles of test NSE, gauges with test NSE >= 0.5 / 0.7 / < 0,
                median test MAE, |PBIAS|, high-flow NSE and MAE, low-flow MAE, train NSE, train-to-test NSE drop
    per_gauge   per gauge: test NSE, MAE and PBIAS of every model side by side, and the best model by test NSE
    paired      each fine-tuned variant against each other model, and LoRA+head against LoRA
                (compare_runs.compare): medians, wins, paired Wilcoxon p, verdict, per metric
and test_nse_cdf_models.png.

    python -m experiments.finetuning.compare
    python -m experiments.finetuning.compare --basemodel-seed 2 --basin-dir outputs/04_krishna
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from model.compare_runs import METRICS, check_comparable, compare, find_metrics
from model.eval_report import ENS_COLUMNS, plot_test_nse_cdf, save_figure
from model.settings import OUTPUTS_DIR

from .finetune import HEAD_LABEL, HEAD_OUT_FOLDER, OUT_FOLDER
from .finetune import LABEL as FINETUNED_LABEL

FINETUNED = "Regional-Local-Finetuned"
FINETUNED_HEAD = "Regional-Local-Finetuned (LoRA+head)"


@dataclass
class Entry:
    name: str
    folder: str                         # under <basin>/models/
    label: str                          # file prefix of the metrics files
    seed: int | None = None             # None: the _ens columns; k: the _s<position of k> columns
    members: str = "5-seed ensemble"


def has_metrics(run_dir: Path, label: str) -> bool:
    return (run_dir / f"{label}_metrics_ens.xlsx").exists() and (run_dir / f"{label}_metrics_seeds.xlsx").exists()


def default_entries(basemodel_seed, models_dir: Path | None = None) -> list:
    """The models of the table. The LoRA + head variant is added only if its metrics exist in `models_dir`."""
    entries = [Entry("Local-LLSTM", "local_llstm-h256b256", "LLSTM"),
               Entry("Local-DLSTM", "local_dlstm-h256b256", "DLSTM"),
               Entry("Regional-LLSTM", "regional_llstm_h256b256", "LLSTM-regional-seq"),
               Entry(f"Regional-LLSTM seed {basemodel_seed}", "regional_llstm_h256b256", "LLSTM-regional-seq",
                     seed=basemodel_seed, members=f"single seed {basemodel_seed} (the fine-tuning basemodel)"),
               Entry(FINETUNED, OUT_FOLDER, FINETUNED_LABEL,
                     members=f"single basemodel (seed {basemodel_seed}) + one adapter per gauge")]
    if models_dir is not None:
        if has_metrics(models_dir / HEAD_OUT_FOLDER, HEAD_LABEL):
            entries.append(Entry(FINETUNED_HEAD, HEAD_OUT_FOLDER, HEAD_LABEL,
                                 members=f"single basemodel (seed {basemodel_seed}) + one adapter and head per gauge"))
        else:
            print(f"no {HEAD_LABEL} metrics in {models_dir / HEAD_OUT_FOLDER}: LoRA+head row skipped")
    return entries


def read_entry(models_dir: Path, entry: Entry) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (table with _ens columns, per-seed table). For a seed entry the seed's columns become the _ens ones."""
    run_dir = models_dir / entry.folder
    ens_path, seeds_path = find_metrics(run_dir, entry.label)
    ens = pd.read_excel(ens_path, sheet_name="metrics", dtype={"Gauge_ID": str})
    seeds = pd.read_excel(seeds_path, sheet_name="metrics", dtype={"Gauge_ID": str})
    if entry.seed is None:
        return ens, seeds
    run_seeds = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))["seeds"]
    position = run_seeds.index(entry.seed) + 1
    picked = seeds[["Gauge_ID", "name", "area_km2"]].copy()
    for column in ENS_COLUMNS:
        source = column.replace("_ens", f"_s{position}")
        if source in seeds:                                         # runs from before nse_star have no such column
            picked[column] = seeds[source]
    return picked, picked.rename(columns=lambda c: c.replace("_ens", "_s1"))


def summary_row(entry: Entry, table: pd.DataFrame) -> dict:
    nse = table["test_nse_ens"]
    row = {"model": entry.name, "members": entry.members, "gauges": int(nse.notna().sum()),
           "test_nse_median": nse.median(), "test_nse_mean": nse.mean(),
           "test_nse_p25": nse.quantile(0.25), "test_nse_p75": nse.quantile(0.75),
           "gauges_test_nse_ge_0.5": int((nse >= 0.5).sum()), "gauges_test_nse_ge_0.7": int((nse >= 0.7).sum()),
           "gauges_test_nse_lt_0": int((nse < 0).sum())}
    for stem, _, _, absolute in METRICS:
        if stem == "test_nse":
            continue
        values = table[f"{stem}_ens"].abs() if absolute else table[f"{stem}_ens"]
        row[f"{'abs_' if absolute else ''}{stem}_median"] = values.median()
    row["train_to_test_nse_drop_median"] = (table["train_nse_ens"] - nse).median()
    return row


def per_gauge_table(tables: dict) -> pd.DataFrame:
    first = next(iter(tables.values()))
    out = first[["Gauge_ID", "name", "area_km2"]].copy().set_index("Gauge_ID")
    for metric in ("test_nse", "test_mae", "test_pbias"):
        for name, table in tables.items():
            out[f"{metric} | {name}"] = table.set_index("Gauge_ID")[f"{metric}_ens"]
    nse = out[[f"test_nse | {name}" for name in tables]]
    out["best_by_test_nse"] = nse.idxmax(axis=1).str.replace("test_nse | ", "", regex=False)
    return out.reset_index()


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--basin-dir", type=Path, default=OUTPUTS_DIR / "04_krishna")
    p.add_argument("--basemodel-seed", type=int, default=2)
    p.add_argument("--out-dir", type=Path, default=None, help=f"default: <basin dir>/models/{OUT_FOLDER}/")
    args = p.parse_args(argv)

    models_dir = args.basin_dir / "models"
    out_dir = args.out_dir or models_dir / OUT_FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = default_entries(args.basemodel_seed, models_dir)
    reference = models_dir / entries[0].folder
    for entry in entries[1:]:
        print(f"{entries[0].name} vs {entry.name}:")
        check_comparable(reference, models_dir / entry.folder)          # same gauges and periods, or stop

    tables, seed_tables = {}, {}
    for entry in entries:
        tables[entry.name], seed_tables[entry.name] = read_entry(models_dir, entry)
    gauges = sorted(tables[entries[0].name]["Gauge_ID"])
    for name, table in tables.items():
        assert sorted(table["Gauge_ID"]) == gauges, f"{name} scores different gauges"

    summary = pd.DataFrame([summary_row(entry, tables[entry.name]) for entry in entries])
    per_gauge = per_gauge_table(tables)
    finetuned_names = [name for name in (FINETUNED, FINETUNED_HEAD) if name in tables]
    pairs = [(tuned, entry.name) for tuned in finetuned_names for entry in entries
             if entry.name not in finetuned_names]
    if FINETUNED_HEAD in tables:
        pairs.append((FINETUNED_HEAD, FINETUNED))                    # the value of training the head too
    cards = []
    for tuned, other in pairs:
        print(f"\n--- {tuned} vs {other}")
        card, _ = compare(tables[other], tables[tuned], seed_tables[other], seed_tables[tuned],
                          names=(other, tuned))
        card = card.rename(columns={f"median {other}": "median other", f"median {tuned}": "median finetuned",
                                    f"{tuned} wins": "finetuned wins"})
        card.insert(0, "vs", other)
        card.insert(0, "finetuned", tuned)
        cards.append(card)
    paired = pd.concat(cards, ignore_index=True)

    stem = f"comparison_{args.basin_dir.name.split('_', 1)[-1]}"
    sheets = {"summary": summary, "per_gauge": per_gauge, "paired": paired}
    with pd.ExcelWriter(out_dir / f"{stem}.xlsx", engine="openpyxl") as writer:
        for sheet, frame in sheets.items():
            frame.to_excel(writer, sheet_name=sheet, index=False)
    for sheet, frame in sheets.items():
        frame.to_csv(out_dir / f"{stem}_{sheet}.csv", index=False)
    save_figure(lambda: plot_test_nse_cdf(tables), out_dir / "test_nse_cdf_models.png")

    show = ["model", "gauges", "test_nse_median", "test_nse_mean", "gauges_test_nse_ge_0.5", "test_mae_median",
            "abs_test_pbias_median", "test_fhv_nse_median", "train_nse_median"]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print("\n" + summary[show].to_string(index=False))
        print("\n" + paired[paired["metric"] == METRICS[0][1]].drop(columns="metric").to_string(index=False))
    print(f"\nbest model per gauge (test NSE): {per_gauge['best_by_test_nse'].value_counts().to_dict()}")
    print(f"-> {out_dir / (stem + '.xlsx')} (+ CSVs, test_nse_cdf_models.png)")
    return summary


if __name__ == "__main__":
    main()
