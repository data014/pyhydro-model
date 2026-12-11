"""Regional-Local-Finetuned: one gate-wise LoRA adapter per gauge on the frozen regional LLSTM.

Basemodel: regional_model_krishna.pt in the regional run folder (basemodel.py makes it), a regional DiscretizedLSTM
with one node per gauge. For each gauge g the basemodel is copied, every weight is frozen and the LSTM gets
gate-wise LoRA pairs (lora.py). What trains, on gauge g's own observed training days, depends on --mode:

    lora       (default) only the LoRA A / B pairs                     -> finetuning_lora/
    lora_head  the LoRA A / B pairs and the output head (Linear 256->1) -> finetuning_lora_head/
               the head trains at the same lr with no weight decay (AdamW decay would pull it toward zero,
               away from the regional head)

    rank 8, alpha 16, LoRA dropout 0.05, AdamW lr 1e-4 (constant), weight decay 0.01 (A / B), gradient clip 1.0,
    batch 256, exactly 30 epochs, final epoch kept; no validation set
    loss: the regional NSE* loss of gauge g (the pretraining objective; for one gauge a scaled MSE on its
    specific discharge, i.e. an NSE loss)
    inputs: the regional run's own (prcp, tmax, tmin, pet), scaled with its scaler

Train and test days are predicted once with the final adapter, and once with the untouched basemodel (adapter B = 0,
the regional model itself) for reference. The test years never drive any choice. Metrics follow eval_report, so the
files read like the other runners' (one basemodel, so the _ens columns equal the single _s1 run).

Outputs (overwritten) in outputs/<basin>/models/<folder>/ (--out-dir to change), <label> = LLSTM-regional-lora
(mode lora) or LLSTM-regional-lora-head (mode lora_head):
    <label>_metrics_seeds.xlsx / _metrics_ens.xlsx   one row per gauge, eval_report columns
    adapter_summary.csv          per gauge: train / test NSE of the basemodel alone and with its adapter, the gain
    adapters/<code>_lora.pt      mode lora: the gauge's A / B tensors + LoRA settings (load with lora.load_adapter)
    adapters/<code>_lora_head.pt mode lora_head: the same, plus "head" (the gauge's output-head weights)
    history/<code>.csv           per-epoch loss and training NSE
    <label>_predictions.parquet  test days: observed, regional basemodel, fine-tuned
    training_config.json         settings, mode, basemodel, gauges and periods (compare_runs reads it)
    plots/                       test NSE per gauge, train vs test NSE, NSE map, basemodel-vs-adapter NSE,
                                 test hydrographs per gauge

    python -m experiments.finetuning.finetune
    python -m experiments.finetuning.finetune --mode lora_head
    python -m experiments.finetuning.finetune --gauges 001-CDBNG --epochs 2 --out-dir <folder>   # smoke test
"""
import argparse
import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from model.eval_report import (
    gauge_row,
    median_line,
    metrics_table,
    plot_nse_map,
    plot_test_metrics_per_gauge,
    plot_train_vs_test_nse,
    save_figure,
    scores,
    write_metrics,
)
from model.local import best_epoch, remove_stale, seed_everything
from model.regional import pair_windows, region_loss
from model.settings import OUTPUTS_DIR
from model.training import DEVICE, eval_due

from .common import (
    BASEMODEL_NAME,
    DEFAULT_RUN_DIR,
    RegionalRun,
    device_inputs,
    gauge_masks,
    load_basemodel,
    load_run,
    predict_gauge,
    read_json,
    write_json,
)
from .lora import (
    adapter_state_dict,
    apply_lora,
    count_trainable,
    head_parameters,
    head_state_dict,
    lora_parameters,
    unfreeze_head,
)

# mode -> (file label, output folder under <basin>/models/)
MODES = {"lora": ("LLSTM-regional-lora", "finetuning_lora"),
         "lora_head": ("LLSTM-regional-lora-head", "finetuning_lora_head")}
LABEL, OUT_FOLDER = MODES["lora"]
HEAD_LABEL, HEAD_OUT_FOLDER = MODES["lora_head"]
TRAINABLE = {"lora": "gate-wise LoRA A / B only; LSTM weights, LSTM biases and the head frozen",
             "lora_head": "gate-wise LoRA A / B and the output head (no weight decay on the head); "
                          "LSTM weights and LSTM biases frozen"}


@dataclass
class LoraSettings:
    mode: str = "lora"                  # lora | lora_head (see MODES)
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05               # LoRA dropout (columns of A), not the basemodel's dropout
    lr: float = 1e-4                    # constant
    weight_decay: float = 0.01          # AdamW
    epochs: int = 30
    batch_size: int = 256
    eval_every: int = 5                 # training NSE every N epochs and after the last (monitoring only)
    seed: int = 2                       # seeds the adapter init and batch order; default: the basemodel's seed

    def __post_init__(self):
        assert self.mode in MODES, f"unknown mode {self.mode!r}; one of {list(MODES)}"


def build_model(basemodel, settings: LoraSettings) -> nn.Module:
    """A copy of the basemodel, frozen, with fresh gate-wise LoRA pairs; in mode lora_head the head is unfrozen."""
    model = apply_lora(copy.deepcopy(basemodel), settings.rank, settings.alpha, settings.dropout)
    return unfreeze_head(model) if settings.mode == "lora_head" else model


def make_optimizer(model, settings: LoraSettings) -> torch.optim.Optimizer:
    """AdamW: the A / B pairs with `settings.weight_decay`; in mode lora_head the head too, without weight decay."""
    groups = [{"params": lora_parameters(model), "weight_decay": settings.weight_decay}]
    if settings.mode == "lora_head":
        groups.append({"params": head_parameters(model), "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=settings.lr)


def fit_adapter(model, run: RegionalRun, g, settings: LoraSettings) -> tuple[nn.Module, pd.DataFrame]:
    """Train the trainable parameters of `model` (LoRA pairs, and the head in mode lora_head) on gauge g's observed
    training days for exactly `settings.epochs` epochs.
    -> (model with its final-epoch adapter, per-epoch history). The test days are never run here."""
    train_mask = run.target.split_masks["train"][g]
    assert not (train_mask & run.target.split_masks["test"][g]).any(), "training days overlap the test split"
    train_days = np.flatnonzero(train_mask)
    dynamic, static = device_inputs(run)
    model.to(DEVICE)
    to_cms = model.to_cms.squeeze(-1)[g]
    observed_mm = run.inputs.target_tensor[g].to(DEVICE) / to_cms                    # [T] mm/day
    weight = torch.tensor(float(run.weights[g]), device=DEVICE)
    days = torch.from_numpy(train_days).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(model, settings)
    observed = run.target.observed_cms[g]

    history, start = [], time.time()
    for epoch in range(1, settings.epochs + 1):
        model.train()
        losses = []
        for batch in days[torch.randperm(len(days), device=DEVICE)].split(settings.batch_size):
            x = pair_windows(dynamic, static, torch.full_like(batch, g), batch, run.inputs.seq_length)
            loss = region_loss(run.run_cfg.loss, model.unit_yield(x), observed_mm[batch], to_cms, weight)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, run.cfg.gradient_clip_norm)
            optimizer.step()
            losses.append(loss.item())
        train_nse = np.nan
        if eval_due(epoch, settings.epochs, settings.eval_every):
            predicted = predict_gauge(model, run, g, train_days)
            train_nse = scores(observed[train_mask], predicted[train_mask], ("nse",))["nse"]
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "train_nse": train_nse,
                        "lr": settings.lr, "seconds": round(time.time() - start, 1)})
    return model, pd.DataFrame(history)


def plot_hydrograph(run, g, regional, finetuned, row):
    """Gauge g over the test days: observed, the regional basemodel and the fine-tuned model; rain on top."""
    import matplotlib.pyplot as plt
    days = run.test_days
    dates, rain = run.data.dates[days], run.data.catchment_rain_mm[g, days]
    observed = np.where(run.target.has_observation[g], run.target.observed_cms[g], np.nan)[days]
    finite = [np.nanmax(v) for v in (observed, regional[days], finetuned[days]) if np.isfinite(v).any()]
    with plt.rc_context({"font.size": 9}):
        fig, ax = plt.subplots(figsize=(14, 4))
        ax_rain = ax.twinx()
        ax_rain.plot(dates, rain, lw=0.5, color="#9AA5B1")
        ax_rain.set_ylim(max(np.nanmax(rain), 1.0) / 0.4, 0)
        ax_rain.set_ylabel("catchment rain (mm/day)", color="#7A8591")
        ax.set_zorder(ax_rain.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot(dates, observed, lw=0.7, color="tab:orange", label="observed")
        ax.plot(dates, regional[days], lw=0.6, color="#9AA5B1", label=f"regional (NSE {row['base_test_nse']:.2f})")
        ax.plot(dates, finetuned[days], lw=0.7, color="tab:blue", label=f"fine-tuned (NSE {row['test_nse']:.2f})")
        ax.set(ylim=(0, max(finite, default=1.0) / 0.65), xlim=(dates.min(), dates.max()),
               ylabel="discharge (m³/s)",
               title=f"{run.gauges[g]}  {run.data.gauge_names[g]}  ·  {run.data.unit_area_km2[g]:,.0f} km²  ·  TEST")
        ax.legend(loc="upper left", frameon=False, ncol=3)
        ax.spines[["top"]].set_visible(False)
        fig.tight_layout()
    return fig


def plot_gain(summary, label=LABEL):
    """Per gauge: test NSE of the regional basemodel (x) vs with the gauge's adapter (y)."""
    import matplotlib.pyplot as plt
    rows = summary.dropna(subset=["base_test_nse", "test_nse"])
    x, y = rows["base_test_nse"].clip(lower=-1), rows["test_nse"].clip(lower=-1)
    low = min(0.0, x.min(), y.min()) if len(rows) else 0.0
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([low, 1], [low, 1], color="black", lw=1, ls="--")
    ax.scatter(x, y, s=30, color="#3977A8", zorder=3)
    for code, a, b in zip(rows["Gauge_ID"], x, y):
        ax.annotate(code, (a, b), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set(xlim=(low, 1), ylim=(low, 1), aspect="equal", xlabel="test NSE, regional basemodel",
           ylabel=f"test NSE, fine-tuned ({label})",
           title=f"Above the line: the adapter helps ({int((y > x).sum())}/{len(rows)} gauges)")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def finetune(run: RegionalRun, basemodel_path, settings: LoraSettings, out_dir: Path, gauges=None) -> pd.DataFrame:
    """Every gauge (or `gauges`): adapter, metrics, files. -> the metrics table."""
    label = MODES[settings.mode][0]
    gauges = list(gauges or run.gauges)
    unknown = [c for c in gauges if c not in run.gauges]
    assert not unknown, f"gauges not in the regional run: {unknown}"
    for sub in ("adapters", "history", "plots/hydrographs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    seeds_path, ens_path = out_dir / f"{label}_metrics_seeds.xlsx", out_dir / f"{label}_metrics_ens.xlsx"
    for path in (seeds_path, ens_path):
        remove_stale(path)
    basemodel = load_basemodel(run, basemodel_path)
    names = dict(zip(run.gauges, run.data.gauge_names))
    areas = dict(zip(run.gauges, run.data.unit_area_km2.round(1)))
    n_trainable = count_trainable(build_model(basemodel, settings))
    basemodel_info = read_json(Path(basemodel_path).with_suffix(".json")) if Path(basemodel_path).with_suffix(
        ".json").exists() else {}
    write_json(out_dir / "training_config.json", {
        "model": label, "mode": settings.mode, "trainable": TRAINABLE[settings.mode],
        "basin": run.run_cfg.basin, "basemodel": str(basemodel_path),
        "basemodel_seed": basemodel_info.get("seed"), "regional_run": str(run.run_dir),
        "start_date": run.run_cfg.start_date, "train_period": run.run_cfg.train_period,
        "test_period": run.run_cfg.test_period, "gauges": gauges, "lora": asdict(settings),
        "trainable_parameters": n_trainable,
        "frozen_parameters": sum(p.numel() for p in basemodel.parameters()),
        "loss": run.run_cfg.loss, "dynamic_inputs": run.inputs.dynamic_names, "seq_length": run.inputs.seq_length,
        "hidden_size": run.cfg.hidden_size, "num_layers": run.cfg.num_layers,
        "basemodel_dropout": run.cfg.dropout, "gradient_clip_norm": run.cfg.gradient_clip_norm,
        "torch": torch.__version__, "device": str(DEVICE),
        "note": f"one adapter per gauge on the frozen regional basemodel ({TRAINABLE[settings.mode]}); fixed "
                "epochs, final epoch kept, no validation set; train and test days predicted once after training"})
    print(f"\nfine-tuning {len(gauges)} gauges, mode {settings.mode} ({TRAINABLE[settings.mode]})\n"
          f"LoRA rank {settings.rank}, alpha {settings.alpha}, dropout {settings.dropout}, AdamW lr {settings.lr} "
          f"wd {settings.weight_decay}, {settings.epochs} epochs, batch {settings.batch_size}; "
          f"{n_trainable:,} trainable of "
          f"{n_trainable + sum(p.numel() for p in basemodel.parameters()):,} parameters; device {DEVICE}")

    rows, summary, errors, frames, done = {}, [], [], [], []
    for n, code in enumerate(gauges, 1):
        g, start = run.gauges.index(code), time.time()
        masks = gauge_masks(run, g)
        observed = run.target.observed_cms[g]
        print(f"\n=== gauge {n}/{len(gauges)}: {code} ({int(masks['train'].sum())} training days)")
        try:
            regional = predict_gauge(basemodel, run, g, run.days)                    # adapter B = 0
            seed_everything(settings.seed)
            model = build_model(basemodel, settings)
            model, history = fit_adapter(model, run, g, settings)
            finetuned = predict_gauge(model, run, g, run.days)                       # the only test-day run
        except Exception as error:  # log the gauge, go on
            print(f"FAILED {code}: {error!r}")
            errors.append({"Gauge_ID": code, "seed": settings.seed, "error": repr(error)})
            continue
        hnse = best_epoch(history)
        rows[code], _ = gauge_row(observed, masks, {1: finetuned}, {1: hnse}, *run.thresholds[g])
        base = {s: scores(observed[m], regional[m]) for s, m in masks.items()}
        tuned = {s: scores(observed[m], finetuned[m]) for s, m in masks.items()}
        summary.append({"Gauge_ID": code, "name": names[code], "area_km2": areas[code],
                        "n_train": int(masks["train"].sum()), "n_test": int(masks["test"].sum()),
                        "base_train_nse": base["train"]["nse"], "train_nse": tuned["train"]["nse"],
                        "base_test_nse": base["test"]["nse"], "test_nse": tuned["test"]["nse"],
                        "test_nse_gain": tuned["test"]["nse"] - base["test"]["nse"],
                        "base_test_pbias": base["test"]["pbias"], "test_pbias": tuned["test"]["pbias"],
                        "train_hnse": hnse})
        saved = {"adapter": adapter_state_dict(model), "lora": asdict(settings), "mode": settings.mode,
                 "gauge": code, "gauge_index": g, "basemodel": str(basemodel_path), "gauges": run.gauges}
        if settings.mode == "lora_head":
            saved["head"] = head_state_dict(model)
        torch.save(saved, out_dir / "adapters" / f"{code}_{settings.mode}.pt")
        history.to_csv(out_dir / "history" / f"{code}.csv", index=False)
        frames.append(pd.DataFrame({"date": run.data.dates[run.test_days], "Gauge_ID": code,
                                    "scored": masks["test"][run.test_days],
                                    "observed_cms": run.data.record_cms[g, run.test_days],
                                    "pred_regional": regional[run.test_days],
                                    "pred_finetuned": finetuned[run.test_days]}))
        save_figure(lambda g=g, r=regional, f=finetuned, row=summary[-1]: plot_hydrograph(run, g, r, f, row),
                    out_dir / "plots" / "hydrographs" / f"{label}_{code}_test.png")
        done.append(code)
        table = metrics_table(done, names, areas, rows, 1)
        write_metrics(seeds_path, ens_path, table, 1, errors)                         # after every gauge
        pd.DataFrame(summary).to_csv(out_dir / "adapter_summary.csv", index=False)
        print(f"  train NSE {base['train']['nse']:.3f} -> {tuned['train']['nse']:.3f} | test NSE "
              f"{base['test']['nse']:.3f} -> {tuned['test']['nse']:.3f} | {time.time() - start:.0f}s")

    if not done:
        raise SystemExit("every gauge failed; see the messages above")
    table = metrics_table(done, names, areas, rows, 1)
    write_metrics(seeds_path, ens_path, table, 1, errors)
    pd.concat(frames, ignore_index=True).to_parquet(out_dir / f"{label}_predictions.parquet", index=False)
    summary = pd.DataFrame(summary)
    plots = out_dir / "plots"
    save_figure(lambda: plot_test_metrics_per_gauge(table, names, f"{label}: test NSE per gauge"),
                plots / f"{label}_test_nse_per_gauge.png")
    save_figure(lambda: plot_train_vs_test_nse(table, label), plots / f"{label}_train_vs_test_nse.png")
    save_figure(lambda: plot_nse_map(run.data.basin_dir, table, f"{label}: test NSE per gauge watershed"),
                plots / f"{label}_test_nse_map.png")
    save_figure(lambda: plot_gain(summary, label), plots / f"{label}_regional_vs_finetuned_test_nse.png")
    print(f"\nwrote {seeds_path.name}, {ens_path.name} ({len(done)} gauges, {len(errors)} errors) -> {out_dir}")
    print(f"fine-tuned, median over gauges: {median_line(table)}")
    print(f"test NSE median: regional basemodel {summary['base_test_nse'].median():.3f} -> fine-tuned "
          f"{summary['test_nse'].median():.3f}; adapter helps on {int((summary['test_nse_gain'] > 0).sum())}"
          f"/{len(summary)} gauges")
    return table


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    d = LoraSettings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="the regional run folder")
    p.add_argument("--basemodel", type=Path, default=None,
                   help=f"basemodel weights (default: <run dir>/{BASEMODEL_NAME})")
    p.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    p.add_argument("--mode", choices=list(MODES), default=d.mode,
                   help="lora: only the LoRA A / B pairs train; lora_head: the output head trains too")
    p.add_argument("--out-dir", type=Path, default=None,
                   help=f"output folder (default: outputs/<basin>/models/{OUT_FOLDER}/ for mode lora, "
                        f"{HEAD_OUT_FOLDER}/ for mode lora_head)")
    p.add_argument("--gauges", nargs="+", default=None, help="only these gauges (default: every gauge of the run)")
    p.add_argument("--rank", type=int, default=d.rank)
    p.add_argument("--alpha", type=float, default=d.alpha)
    p.add_argument("--lora-dropout", type=float, default=d.dropout)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--seed", type=int, default=None, help="default: the basemodel's seed (from its .json), else 2")
    p.add_argument("--allow-data-change", action="store_true",
                   help="the pyhydro outputs were rebuilt since the regional run: report the scaler / NSE* weight "
                        "drift instead of stopping, and use the refit values")
    args = p.parse_args(argv)

    basemodel = args.basemodel or args.run_dir / BASEMODEL_NAME
    if not basemodel.exists():
        raise SystemExit(f"{basemodel} not found: run python -m experiments.finetuning.basemodel first")
    info = basemodel.with_suffix(".json")
    seed = args.seed if args.seed is not None else (read_json(info).get("seed", d.seed) if info.exists() else d.seed)
    settings = LoraSettings(mode=args.mode, rank=args.rank, alpha=args.alpha, dropout=args.lora_dropout, lr=args.lr,
                            weight_decay=args.weight_decay, epochs=args.epochs, batch_size=args.batch_size,
                            eval_every=args.eval_every, seed=seed)
    run = load_run(args.run_dir, args.outputs_dir, allow_data_change=args.allow_data_change)
    out_dir = args.out_dir or run.data.basin_dir / "models" / MODES[args.mode][1]
    finetune(run, basemodel, settings, out_dir, args.gauges)


if __name__ == "__main__":
    main()
