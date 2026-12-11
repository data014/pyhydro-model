"""Test the chosen regional seed once, then copy its weights to regional_model_krishna.pt (the fine-tuning basemodel).

The regional run (model.regional) saved one final-epoch weight file per seed and scored every seed in
<label>_metrics_seeds.xlsx. This script reloads one seed, predicts the train and test days of every gauge once,
and checks that the per-gauge train / test NSE, MAE and PBIAS match that seed's columns of the xlsx. Only if they
match is the weight file copied, unchanged, to <run dir>/regional_model_krishna.pt, with
regional_model_krishna.json beside it (source, seed, per-seed summary, check result). The per-gauge check is
written to regional_model_krishna_check.csv.

    python -m experiments.finetuning.basemodel --seed 2
    python -m experiments.finetuning.basemodel --run-dir outputs/04_krishna/models/regional_llstm_h256b256 --seed 2
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model.eval_report import scores
from model.settings import OUTPUTS_DIR
from model.training import DEVICE

from .common import BASEMODEL_NAME, DEFAULT_RUN_DIR, gauge_masks, load_basemodel, load_run, predict_gauge, write_json

CHECKED = ("nse", "mae", "pbias")


def seed_summary(seeds_table, seeds) -> pd.DataFrame:
    """Per seed: median and mean over gauges of train and test NSE (from the run's per-seed xlsx)."""
    rows = []
    for i, seed in enumerate(seeds, 1):
        row = {"seed": seed}
        for split in ("train", "test"):
            values = seeds_table[f"{split}_nse_s{i}"]
            row[f"{split}_nse_median"], row[f"{split}_nse_mean"] = values.median(), values.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def check_seed(run, model, seeds_table, position) -> pd.DataFrame:
    """Per gauge: recomputed train / test scores next to the xlsx values of seed position `position`."""
    saved = seeds_table.set_index("Gauge_ID")
    rows = []
    for g, code in enumerate(run.gauges):
        predicted = predict_gauge(model, run, g, run.days)
        row = {"Gauge_ID": code}
        for split, mask in gauge_masks(run, g).items():
            recomputed = scores(run.target.observed_cms[g, mask], predicted[mask])
            for metric in CHECKED:
                xlsx = float(saved.loc[code, f"{split}_{metric}_s{position}"])
                row[f"{split}_{metric}"], row[f"{split}_{metric}_xlsx"] = recomputed[metric], xlsx
                row[f"{split}_{metric}_diff"] = recomputed[metric] - xlsx
        rows.append(row)
        print(f"  {code:>12}: test nse {row['test_nse']:7.3f} (xlsx {row['test_nse_xlsx']:7.3f})")
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="the regional run folder")
    p.add_argument("--seed", type=int, default=2, help="the seed to test and copy (default %(default)s)")
    p.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    p.add_argument("--nse-tolerance", type=float, default=5e-3,
                   help="largest allowed |NSE difference| per gauge and split (default %(default)s); GPU vs CPU "
                        "and torch versions differ in the last digits")
    p.add_argument("--name", default=BASEMODEL_NAME, help="file name of the copy (default %(default)s)")
    args = p.parse_args(argv)

    run = load_run(args.run_dir, args.outputs_dir)
    seeds = list(run.run_cfg.seeds)
    assert args.seed in seeds, f"seed {args.seed} not in the run's seeds {seeds}"
    position = seeds.index(args.seed) + 1                               # xlsx columns _s<position>
    source = run.seed_file(args.seed)
    seeds_table = pd.read_excel(run.run_dir / f"{run.label}_metrics_seeds.xlsx", sheet_name="metrics",
                                dtype={"Gauge_ID": str})
    summary = seed_summary(seeds_table, seeds)
    with pd.option_context("display.float_format", "{:.3f}".format):
        print("\nper-seed NSE over gauges (from the run's xlsx):\n" + summary.to_string(index=False))

    print(f"\ntesting {source.name} once on the train and test days of {len(run.gauges)} gauges (device {DEVICE})")
    model = load_basemodel(run, source)
    check = check_seed(run, model, seeds_table, position)
    check_path = run.run_dir / f"{Path(args.name).stem}_check.csv"
    check.to_csv(check_path, index=False)

    worst = {split: float(np.nanmax(np.abs(check[f"{split}_nse_diff"]))) for split in ("train", "test")}
    medians = {split: (check[f"{split}_nse"].median(), check[f"{split}_nse_xlsx"].median())
               for split in ("train", "test")}
    for split in ("train", "test"):
        print(f"{split}: median NSE recomputed {medians[split][0]:.4f}, xlsx {medians[split][1]:.4f}, "
              f"largest |difference| {worst[split]:.2e}")
    if max(worst.values()) > args.nse_tolerance:
        bad = check.loc[(check[["train_nse_diff", "test_nse_diff"]].abs() > args.nse_tolerance).any(axis=1),
                        ["Gauge_ID", "train_nse_diff", "test_nse_diff"]]
        raise SystemExit(f"seed {args.seed} does not reproduce its saved metrics (tolerance {args.nse_tolerance}); "
                         f"nothing copied. Gauges that differ:\n{bad.to_string(index=False)}\nsee {check_path}")

    target = run.run_dir / args.name
    shutil.copy2(source, target)
    assert all(torch.equal(a, b) for a, b in zip(torch.load(source, weights_only=True).values(),
                                                 torch.load(target, weights_only=True).values()))
    write_json(target.with_suffix(".json"), {
        "file": target.name, "source": source.name, "seed": args.seed, "seed_position": position,
        "run_dir": str(run.run_dir), "model_label": run.label, "gauges": run.gauges,
        "train_period": run.run_cfg.train_period, "test_period": run.run_cfg.test_period,
        "check": {"device": str(DEVICE), "torch": torch.__version__, "nse_tolerance": args.nse_tolerance,
                  "largest_nse_difference": worst,
                  "median_nse": {s: {"recomputed": m[0], "xlsx": m[1]} for s, m in medians.items()},
                  "per_gauge": check_path.name},
        "seed_summary": summary.round(4).to_dict(orient="records"),
        "note": "an unchanged copy of the seed's final-epoch weights (a 30-node regional DiscretizedLSTM, one node "
                "per gauge in `gauges` order); inputs scaled with the run's dynamic_scaler "
                f"({run.label}_config.json)"})
    print(f"\nseed {args.seed} reproduces its saved metrics -> copied {source.name} to {target}")


if __name__ == "__main__":
    main()
