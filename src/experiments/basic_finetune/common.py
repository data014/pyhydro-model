"""What full and head-only fine-tuning share. The two scripts differ only in `set_trainable` and the config.

For every gauge:
    1. choose the number of epochs: fine-tune on the training days before the last training year, score NSE on that
       year after each of epochs 0 .. max_epochs, average the curves of the seeds, take the best epoch
       (0 = keep the regional model);
    2. start again from the regional weights and fine-tune on all training days for that many epochs;
    3. predict the train and test days once. The test years never drive a choice.

Outputs in outputs/<basin>/models/basic_finetune_<method>/ (overwritten):
    <label>_metrics_seeds.xlsx / _metrics_ens.xlsx   the metrics files of the other runners (eval_report)
    epochs.csv                  per gauge: chosen epochs and the mean validation NSE after every epoch
    summary.csv                 per gauge: regional vs fine-tuned NSE and PBIAS (5-seed ensembles), the gain
    <label>_predictions.parquet test days: observed, regional, fine-tuned (ensemble and per seed)
    weights/<gauge>_S<seed>.pt  the weights that were trained
    plots/, training_config.json
"""
import argparse
import copy
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from experiments.finetuning.common import (
    DEFAULT_RUN_DIR,
    device_inputs,
    gauge_masks,
    load_basemodel,
    load_run,
    predict_gauge,
    write_json,
)
from experiments.finetuning.finetune import plot_hydrograph
from model.eval_report import (
    gauge_row,
    median_line,
    metrics_table,
    plot_test_metrics_per_gauge,
    plot_train_vs_test_nse,
    save_figure,
    scores,
    write_metrics,
)
from model.local import remove_stale, seed_everything
from model.regional import pair_windows, region_loss
from model.settings import OUTPUTS_DIR
from model.training import DEVICE

from .config import FinetuneConfig


def split_train_days(run, g, val_year) -> tuple[np.ndarray, np.ndarray]:
    """Gauge g's observed training days -> (before the validation year, inside it)."""
    train = run.target.split_masks["train"][g]
    start, end = pd.Timestamp(val_year[0]), pd.Timestamp(val_year[1])
    before, inside = train & (run.data.dates < start), train & (run.data.dates >= start) & (run.data.dates <= end)
    assert before.any() and inside.any(), f"no observed training days before or inside the validation year {val_year}"
    return np.flatnonzero(before), np.flatnonzero(inside)


def fit(model, run, g, days, epochs, cfg: FinetuneConfig, after_epoch=None):
    """Train the unfrozen weights of `model` on gauge g's `days` for exactly `epochs` epochs.
    `after_epoch(model)` is called after each one. Fresh AdamW state, constant learning rate."""
    dynamic, static = device_inputs(run)
    to_cms = model.to_cms.squeeze(-1)[g]
    observed_mm = run.inputs.target_tensor[g].to(DEVICE) / to_cms                       # m3/s -> mm/day
    weight = torch.tensor(float(run.weights[g]), device=DEVICE)                         # NSE* weight of the gauge
    days = torch.from_numpy(days).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    for _ in range(epochs):
        model.train()
        for batch in days[torch.randperm(len(days), device=DEVICE)].split(cfg.batch_size):
            x = pair_windows(dynamic, static, torch.full_like(batch, g), batch, run.inputs.seq_length)
            loss = region_loss(run.run_cfg.loss, model.unit_yield(x), observed_mm[batch], to_cms, weight)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, cfg.gradient_clip_norm)
            optimizer.step()
        if after_epoch is not None:
            after_epoch(model)
    return model


def validation_curve(base, set_trainable, run, g, fit_days, val_days, cfg) -> list:
    """NSE on `val_days` after epochs 0 .. max_epochs of fine-tuning on `fit_days` (epoch 0: the regional model)."""
    observed = run.target.observed_cms[g, val_days]

    def score(model):
        curve.append(scores(observed, predict_gauge(model, run, g, val_days)[val_days], ("nse",))["nse"])

    curve = []
    model = set_trainable(copy.deepcopy(base))
    score(model)
    fit(model, run, g, fit_days, cfg.max_epochs, cfg, after_epoch=score)
    return curve


def choose_epochs(curves) -> int:
    """[seeds, 1 + max_epochs] validation NSE -> the epoch with the best seed-mean NSE (the earliest on ties)."""
    mean = np.mean(np.asarray(curves, float), axis=0)
    assert np.isfinite(mean).all(), "validation NSE is not finite: constant record in the validation year?"
    return int(np.argmax(mean))


def finetune_gauge(bases, set_trainable, run, g, cfg) -> dict:
    """Steps 1 - 3 for gauge g. `bases`: seed -> regional model."""
    train_days = np.flatnonzero(run.target.split_masks["train"][g])
    curves, epochs = None, cfg.epochs
    if epochs is None:
        fit_days, val_days = split_train_days(run, g, cfg.val_year)
        curves = []
        for seed, base in bases.items():
            seed_everything(seed)
            curves.append(validation_curve(base, set_trainable, run, g, fit_days, val_days, cfg))
        epochs = choose_epochs(curves)
    regional, finetuned, weights = {}, {}, {}
    for i, (seed, base) in enumerate(bases.items(), 1):
        seed_everything(seed)
        model = fit(set_trainable(copy.deepcopy(base)), run, g, train_days, epochs, cfg)
        regional[i], finetuned[i] = (predict_gauge(m, run, g, run.days) for m in (base, model))
        weights[seed] = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    return {"epochs": epochs, "curve": None if curves is None else np.mean(curves, axis=0),
            "regional": regional, "finetuned": finetuned, "weights": weights}


def finetune_all(run, set_trainable, cfg: FinetuneConfig, out_dir: Path, gauges=None) -> pd.DataFrame:
    """Every gauge (or `gauges`): fine-tune, score, save. Files are rewritten after each gauge. -> summary."""
    gauges, label, n_seeds = list(gauges or run.gauges), cfg.label, len(cfg.seeds)
    unknown = [c for c in gauges if c not in run.gauges]
    assert not unknown, f"gauges not in the regional run: {unknown}"
    (out_dir / "weights").mkdir(parents=True, exist_ok=True)
    (out_dir / "plots" / "hydrographs").mkdir(parents=True, exist_ok=True)
    seeds_path, ens_path = out_dir / f"{label}_metrics_seeds.xlsx", out_dir / f"{label}_metrics_ens.xlsx"
    for path in (seeds_path, ens_path):
        remove_stale(path)

    bases = {seed: load_basemodel(run, run.seed_file(seed)) for seed in cfg.seeds}
    probe = set_trainable(copy.deepcopy(next(iter(bases.values()))))
    n_trainable = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in probe.parameters())
    write_json(out_dir / "training_config.json", {
        "model": label, "basin": run.run_cfg.basin, "regional_run": str(run.run_dir), "gauges": gauges,
        "start_date": run.run_cfg.start_date, "train_period": run.run_cfg.train_period,
        "test_period": run.run_cfg.test_period, "loss": run.run_cfg.loss, "dropout": run.cfg.dropout,
        "dynamic_inputs": run.inputs.dynamic_names, "trainable_parameters": n_trainable,
        "total_parameters": n_total, "torch": torch.__version__, "device": str(DEVICE), **asdict(cfg)})
    print(f"\n{cfg.method} fine-tuning of {len(gauges)} gauges x seeds {list(cfg.seeds)}: {n_trainable:,} of "
          f"{n_total:,} weights train, lr {cfg.lr}, epochs "
          f"{f'0..{cfg.max_epochs}, chosen on {cfg.val_year}' if cfg.epochs is None else cfg.epochs}; {DEVICE}")

    names = dict(zip(run.gauges, run.data.gauge_names))
    areas = dict(zip(run.gauges, run.data.unit_area_km2.round(1)))
    rows, summary, epoch_rows, frames, errors = {}, [], [], [], []
    for n, code in enumerate(gauges, 1):
        g, start = run.gauges.index(code), time.time()
        try:
            result = finetune_gauge(bases, set_trainable, run, g, cfg)
        except Exception as error:                                              # log the gauge, go on
            print(f"[{n}/{len(gauges)}] FAILED {code}: {error!r}")
            errors.append({"Gauge_ID": code, "seed": None, "error": repr(error)})
            continue
        masks, observed = gauge_masks(run, g), run.target.observed_cms[g]
        rows[code], tuned = gauge_row(observed, masks, result["finetuned"], {}, *run.thresholds[g])
        regional = np.mean(list(result["regional"].values()), axis=0)
        before, after = ({s: scores(observed[m], q[m]) for s, m in masks.items()} for q in (regional, tuned))
        summary.append({"Gauge_ID": code, "name": names[code], "area_km2": areas[code], "epochs": result["epochs"],
                        "base_train_nse": before["train"]["nse"], "train_nse": after["train"]["nse"],
                        "base_test_nse": before["test"]["nse"], "test_nse": after["test"]["nse"],
                        "test_nse_gain": after["test"]["nse"] - before["test"]["nse"],
                        "base_test_pbias": before["test"]["pbias"], "test_pbias": after["test"]["pbias"]})
        curve = {} if result["curve"] is None else {f"val_nse_e{e}": v for e, v in enumerate(result["curve"])}
        epoch_rows.append({"Gauge_ID": code, "epochs": result["epochs"], **curve})
        for seed, weights in result["weights"].items():
            torch.save({"weights": weights, "method": cfg.method, "gauge": code, "gauge_index": g, "seed": seed,
                        "epochs": result["epochs"]}, out_dir / "weights" / f"{code}_S{seed}.pt")
        days = run.test_days
        frames.append(pd.DataFrame({
            "date": run.data.dates[days], "Gauge_ID": code, "scored": masks["test"][days],
            "observed_cms": run.data.record_cms[g, days], "pred_regional": regional[days],
            "pred_finetuned": tuned[days], **{f"pred_s{i}": q[days] for i, q in result["finetuned"].items()}}))
        save_figure(lambda g=g, r=regional, t=tuned, row=summary[-1]: plot_hydrograph(run, g, r, t, row),
                    out_dir / "plots" / "hydrographs" / f"{label}_{code}_test.png")

        table = metrics_table([c for c in gauges if c in rows], names, areas, rows, n_seeds)
        write_metrics(seeds_path, ens_path, table, n_seeds, errors)
        pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
        pd.DataFrame(epoch_rows).to_csv(out_dir / "epochs.csv", index=False)
        print(f"[{n}/{len(gauges)}] {code}: {result['epochs']} epochs | test NSE {before['test']['nse']:.3f} -> "
              f"{after['test']['nse']:.3f} | {time.time() - start:.0f}s")

    if not rows:
        raise SystemExit("every gauge failed; see the messages above")
    write_metrics(seeds_path, ens_path, table, n_seeds, errors)
    pd.concat(frames, ignore_index=True).to_parquet(out_dir / f"{label}_predictions.parquet", index=False)
    save_figure(lambda: plot_test_metrics_per_gauge(table, names, f"{label}: test NSE per gauge"),
                out_dir / "plots" / f"{label}_test_nse_per_gauge.png")
    save_figure(lambda: plot_train_vs_test_nse(table, label), out_dir / "plots" / f"{label}_train_vs_test_nse.png")
    summary = pd.DataFrame(summary)
    print(f"\n{label}, median over gauges: {median_line(table)}")
    print(f"test NSE median: regional {summary['base_test_nse'].median():.3f} -> fine-tuned "
          f"{summary['test_nse'].median():.3f}; better at {int((summary['test_nse_gain'] > 0).sum())}, worse at "
          f"{int((summary['test_nse_gain'] < 0).sum())} of {len(summary)} gauges; {len(errors)} failed\n-> {out_dir}")
    return summary


def run_method(default: FinetuneConfig, set_trainable, description, argv=None) -> pd.DataFrame:
    """The command line of both scripts."""
    import matplotlib
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="the regional run to start from")
    p.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    p.add_argument("--gauges", nargs="+", default=None, help="only these gauges (needs --out-dir)")
    p.add_argument("--seeds", type=int, nargs="+", default=list(default.seeds))
    p.add_argument("--lr", type=float, default=default.lr)
    p.add_argument("--max-epochs", type=int, default=default.max_epochs, help="largest epoch number tried")
    p.add_argument("--epochs", type=int, default=None, help="use this number for every gauge; skips the choice")
    p.add_argument("--out-dir", type=Path, default=None, help=f"default: outputs/<basin>/models/{default.folder}/")
    p.add_argument("--allow-data-change", action="store_true",
                   help="the pyhydro outputs were rebuilt since the regional run: report the drift, do not stop")
    args = p.parse_args(argv)
    if args.gauges and args.out_dir is None:
        p.error("--gauges needs --out-dir, so a partial run cannot overwrite the full results")
    cfg = replace(default, seeds=tuple(args.seeds), lr=args.lr, max_epochs=args.max_epochs, epochs=args.epochs)
    run = load_run(args.run_dir, args.outputs_dir, allow_data_change=args.allow_data_change)
    return finetune_all(run, set_trainable, cfg, args.out_dir or run.data.basin_dir / "models" / cfg.folder,
                        args.gauges)
