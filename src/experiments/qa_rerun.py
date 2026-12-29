"""Krishna (04) after the gauge-QA rebuild of outputs/04_krishna: rerun Local-LLSTM and LoRA fine-tuning on a few
gauges and compare them with the runs made on the pre-QA data.

    python -m experiments.qa_rerun local     # Local-LLSTM, the old local_llstm-h256b256 settings -> models/local_llstm-h256b256_qa/
    python -m experiments.qa_rerun lora      # LoRA (weights only, head frozen), adapter seeds 1-5 -> models/finetuning_lora_qa/seed<N>/
    python -m experiments.qa_rerun report    # logs/local_llstm.log and logs/finetuning_lora.log

The old results are read from models/local_llstm-h256b256 and models/regional_llstm_h256b256 (copied back from the
pre-QA backup). Train 1985-06-01..1995-05-31, test 1995-06-01..2005-05-31, as in those runs.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model.settings import OUTPUTS_DIR

GAUGES = ["001-CDBNG", "002-CDBNG", "002-UKDPUNE"]          # Shimoga, Honnali, Warunji
SEEDS = [1, 2, 3, 4, 5]
MODELS = OUTPUTS_DIR / "04_krishna" / "models"
OLD_LOCAL, NEW_LOCAL = MODELS / "local_llstm-h256b256", MODELS / "local_llstm-h256b256_qa"
OLD_REGIONAL, NEW_LORA = MODELS / "regional_llstm_h256b256", MODELS / "finetuning_lora_qa"
LOGS = OUTPUTS_DIR.parent / "logs"
PERIODS = "train 1985-06-01..1995-05-31, test 1995-06-01..2005-05-31"

# old local_llstm-h256b256 (2026-12-03): its training_config.json, plus the settings.Config defaults of that day
# that the file does not record and that have changed since (learning rate, outlier_action, kept epoch, inputs)
OLD_LOCAL_SETTINGS = dict(
    basin="04", availability_threshold=0.8, start_date="1985-06-01",
    train_period=("1985-06-01", "1995-05-31"), test_period=("1995-06-01", "2005-05-31"),
    epochs=30, batch_size=256, seq_length=365, hidden_size=256, num_layers=1, dropout=0.3, loss_function="nse",
    weight_decay=0.0, eval_every=5, models=("LLSTM",),
    lr_strategy="fixed", checkpoint="final", dynamic_feature_names=["prcp(mm/day)", "tmax(C)", "tmin(C)"],
    static_features={"topo": ["area_km2", "elev_mean", "slope_mean", "longest_flowpath_km", "drainage_density",
                              "relative_travel_time"], "land": ["curve_number"]},
    config_overrides={"lr_schedule": {1: 1e-3, 11: 5e-4, 26: 1e-4}, "outlier_action": "drop",
                      "initial_forget_bias": 5.0, "gradient_clip_norm": 1.0})


def run_local(gauges, seeds, epochs, tag):
    from model.local import LocalRunConfig, select_gauges, train_basin

    settings = dict(OLD_LOCAL_SETTINGS, seeds=tuple(seeds), run_tag=tag, epochs=epochs or OLD_LOCAL_SETTINGS["epochs"])
    run_cfg = LocalRunConfig(**settings)
    selected = select_gauges(run_cfg)                                  # every gauge passing the threshold
    missing = [g for g in gauges if g not in set(selected["station_code"])]
    assert not missing, f"not selected on the new data: {missing}"
    selected.set_index("station_code").loc[gauges].reset_index().to_csv(run_cfg.run_dir / "selected_gauges.csv",
                                                                        index=False)
    train_basin(run_cfg)


def run_lora(gauges, seeds, epochs, out_root):
    from experiments.finetuning import finetune

    for seed in seeds:
        argv = ["--mode", "lora", "--allow-data-change", "--seed", str(seed), "--out-dir", str(out_root / f"seed{seed}"),
                "--gauges", *gauges]
        finetune.main(argv + (["--epochs", str(epochs)] if epochs else []))


# ------------------------------------------------------------------------------------------------------ report
def _seed_table(path, prefix, seeds, gauges):
    """[gauge x seed] of `<prefix>_s<N>` from an eval_report metrics xlsx (NaN where absent)."""
    t = pd.read_excel(path, dtype={"Gauge_ID": str}).set_index("Gauge_ID")
    cols = [f"{prefix}_s{s}" for s in seeds]
    return t.reindex(index=gauges, columns=cols).set_axis(seeds, axis=1), t["name"].reindex(gauges)


def _ens(path, col, gauges):
    return pd.read_excel(path, dtype={"Gauge_ID": str}).set_index("Gauge_ID")[col].reindex(gauges)


def _fmt(v, signed=False):
    return "  n/a" if pd.isna(v) else (f"{v:+.3f}" if signed else f"{v:5.3f}")


def _ms(row):
    return f"{np.nanmean(row):.3f}+-{np.nanstd(row):.3f}"


def report_local(gauges, seeds, new_dir=NEW_LOCAL, old_dir=OLD_LOCAL) -> str:
    lines = [f"Local-LLSTM rerun on the QA data | Krishna 04 | {len(gauges)} gauges x {len(seeds)} seeds | {PERIODS}",
             f"new: {new_dir.relative_to(OUTPUTS_DIR.parent)}   old (pre-QA data, CUDA): {old_dir.relative_to(OUTPUTS_DIR.parent)}",
             "metric: NSE (higher is better); ens = NSE of the seed-mean prediction", ""]
    head = (f"{'gauge':<12}{'name':<9}{'split':<6}" + "".join(f"{'s' + str(s):>7}" for s in seeds)
            + f"{'mean+-std':>14}{'ens':>7} | {'old mean+-std':>13}{'old ens':>8}{'d_ens':>8}")
    lines += [head, "-" * len(head)]
    within = 0
    for split in ("train", "test"):
        new, names = _seed_table(new_dir / "LLSTM_metrics_seeds.xlsx", f"{split}_nse", seeds, gauges)
        old, _ = _seed_table(old_dir / "LLSTM_metrics_seeds.xlsx", f"{split}_nse", SEEDS, gauges)
        new_e = _ens(new_dir / "LLSTM_metrics_ens.xlsx", f"{split}_nse_ens", gauges)
        old_e = _ens(old_dir / "LLSTM_metrics_ens.xlsx", f"{split}_nse_ens", gauges)
        for g in gauges:
            d = new_e[g] - old_e[g]
            if split == "test" and abs(d) <= 2 * np.nanstd(old.loc[g]):
                within += 1
            lines.append(f"{g:<12}{str(names[g])[:8]:<9}{split:<6}" + "".join(f"{_fmt(v):>7}" for v in new.loc[g])
                         + f"{_ms(new.loc[g]):>14}{_fmt(new_e[g]):>7} | {_ms(old.loc[g]):>13}{_fmt(old_e[g]):>8}"
                         + f"{_fmt(d, True):>8}")
        lines.append("")
    lines.append(f"verdict: test NSE (ens) within 2 x the old seed spread for {within}/{len(gauges)} gauges")
    return "\n".join(lines)


def report_lora(gauges, seeds, root=NEW_LORA) -> str:
    runs = {s: pd.read_csv(root / f"seed{s}" / "adapter_summary.csv", dtype={"Gauge_ID": str}).set_index("Gauge_ID")
            for s in seeds if (root / f"seed{s}" / "adapter_summary.csv").exists()}
    lines = [f"LoRA fine-tuning (weights only, head frozen) on the QA data | Krishna 04 | {len(gauges)} gauges x "
             f"{len(runs)} adapter seeds | {PERIODS}",
             f"basemodel: regional LLSTM seed 2 (regional_llstm_h256b256), not retrained; results: "
             f"{root.relative_to(OUTPUTS_DIR.parent)}/seed<N>",
             "metric: NSE; base = the regional basemodel alone on the new data; gain = LoRA - base", ""]
    if not runs:
        return "\n".join(lines + ["no finished seed yet"])
    seeds = list(runs)
    old_local = _ens(OLD_LOCAL / "LLSTM_metrics_ens.xlsx", "test_nse_ens", gauges)
    old_reg = pd.read_excel(OLD_REGIONAL / "LLSTM-regional-seq_metrics_seeds.xlsx",
                            dtype={"Gauge_ID": str}).set_index("Gauge_ID")["test_nse_s2"].reindex(gauges)
    head = (f"{'gauge':<12}{'name':<9}{'split':<6}" + "".join(f"{'s' + str(s):>7}" for s in seeds)
            + f"{'mean+-std':>14}{'base':>7}{'gain':>8} | {'old regional':>13}{'old local':>10}")
    lines += [head, "-" * len(head)]
    for split in ("train", "test"):
        for g in gauges:
            vals = np.array([runs[s].loc[g, f"{split}_nse"] if g in runs[s].index else np.nan for s in seeds])
            base = runs[seeds[0]].loc[g, f"base_{split}_nse"] if g in runs[seeds[0]].index else np.nan
            name = runs[seeds[0]].loc[g, "name"] if g in runs[seeds[0]].index else ""
            ref = (f" | {_fmt(old_reg[g]):>13}{_fmt(old_local[g]):>10}" if split == "test" else "")
            lines.append(f"{g:<12}{str(name)[:8]:<9}{split:<6}" + "".join(f"{_fmt(v):>7}" for v in vals)
                         + f"{_ms(vals):>14}{_fmt(base):>7}{_fmt(np.nanmean(vals) - base, True):>8}" + ref)
        lines.append("")
    lines.append("old regional = regional LLSTM seed 2 test NSE on the pre-QA data; old local = Local-LLSTM ens test NSE")
    return "\n".join(lines)


def write_reports(gauges, seeds):
    LOGS.mkdir(exist_ok=True)
    if (NEW_LOCAL / "LLSTM_metrics_seeds.xlsx").exists():
        (LOGS / "local_llstm.log").write_text(report_local(gauges, seeds) + "\n", encoding="utf-8")
        print(f"-> {LOGS / 'local_llstm.log'}")
    if NEW_LORA.exists():
        (LOGS / "finetuning_lora.log").write_text(report_lora(gauges, seeds) + "\n", encoding="utf-8")
        print(f"-> {LOGS / 'finetuning_lora.log'}")


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job", choices=["local", "lora", "report"])
    p.add_argument("--gauges", nargs="+", default=GAUGES)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--epochs", type=int, default=None, help="smoke tests only (default: 30, as the old runs)")
    p.add_argument("--tag", default=None, help="smoke tests only: another output folder")
    p.add_argument("--threads", type=int, default=10, help="torch CPU threads (two jobs share the CPU)")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    if a.job == "local":
        run_local(a.gauges, a.seeds, a.epochs, a.tag or NEW_LOCAL.name.removeprefix("local_"))
    elif a.job == "lora":
        run_lora(a.gauges, a.seeds, a.epochs, MODELS / a.tag if a.tag else NEW_LORA)
    if not a.tag:
        write_reports(a.gauges, a.seeds)


if __name__ == "__main__":
    main()
