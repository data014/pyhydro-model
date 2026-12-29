"""Local runner: select the well-observed gauges of a basin, then train every gauge on its own, per seed.

Experiments Local-LLSTM (Baseline 1) and Local-DLSTM of configs/experiments.yaml: every setting, period and feature
comes from there (model.experiment_config); a flag overrides it for one run. The NSE loss is the MSE on discharge
standardised by the training record (--loss mse | mae).

Two phases, each overwriting its own outputs in `outputs/<basin_id>_<name>/models/<Model>_<lr strategy>[_<run_tag>]/`:

    select   gauges with status "ok" and observed discharge on more than `availability_threshold` of the days
             from --start-date (default: the earlier period start) to the later of --train-end / --test-end
             (gauges/streamflow.csv)                                     -> selected_gauges.csv
    train    for each model (LLSTM: lumped, DLSTM: discretized), each selected gauge and each seed: train for
             exactly `epochs` epochs on the train split, no validation set, keep the epoch with the best training
             score (`checkpoint`); then predict the train and test days ONCE with those weights, for metrics only
                                                    -> <MODEL>_metrics_seeds.xlsx, <MODEL>_metrics_ens.xlsx, plots/

There is no validation set, and the test years never drive any choice (checkpoint or learning rate). Both metrics
files have one row per gauge and are rewritten after every gauge (columns: `eval_report`; how to read them:
docs/metrics_interpretation.md):

    <MODEL>_metrics_seeds.xlsx   per seed (_s1 .. _sN): train / test nse, nse_star, mae, pbias; test fhv / flv nse, mae;
                                 scored_epoch, train_hnse (best training epoch); sheet errors if anything failed
    <MODEL>_metrics_ens.xlsx     the same scores (no hnse) for the seed ensemble, the mean of the seeds' predictions

The test record is not outlier-treated. plots/ (150 dpi): <MODEL>_test_nse_per_gauge, <MODEL>_train_vs_test_nse,
<MODEL>_test_nse_map, hydrographs/<MODEL>_<code>_test (one per gauge), and test_nse_cdf (every model with an
ensemble file in this folder). Per gauge and seed, gauges/<code>/<MODEL>_<code>_S<seed>_: best.pt and final.pt
(weights of the best training epoch and of the last one), history.csv (learning rate and train scores of every epoch),
summary.json (best epoch, learning-rate changes, features) and config.json.

    python -m model.local --basin 04                                         # both models, configs/experiments.yaml
    python -m model.local --basin 04 --models DLSTM --lr-strategy plateau
    python -m model.local --basin 04 --phase train --models LLSTM --seeds 1 --loss mae --run-tag mae
    python -m model.local --basin 04 --phase train --models LLSTM --api-k 0.85 0.95 0.98 0.995 --run-tag api

--api-k adds antecedent precipitation indices of prcp, API(d) = P(d) + k API(d-1), one input per k (default: none).
"""
import argparse
import copy
import json
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import load_gauge_data, read_streamflow, read_table, resolve_features
from .eval_report import (
    flow_thresholds,
    gauge_row,
    median_line,
    metrics_table,
    plot_nse_map,
    plot_test_hydrograph,
    plot_test_metrics_per_gauge,
    plot_test_nse_cdf,
    plot_train_vs_test_nse,
    read_ens,
    save_figure,
    scores,
    write_metrics,
)
from .experiment_config import CONFIG_FILE, LOCAL_LOSSES, LR_STRATEGIES, build_run_config
from .features import make_tensors
from .metrics import nse_star_factor
from .model import build_model
from .outliers import treat_outliers
from .schedule import TrainingMonitor
from .settings import CENTRAL, OUTPUTS_DIR, Config
from .target import build_target
from .training import DEVICE, fit_fixed_epochs, predict

UNIT_LEVEL_OF_MODEL = {"LLSTM": "gauge", "DLSTM": "mini"}
SELECTED_FILE = "selected_gauges.csv"


@dataclass
class LocalRunConfig:
    basin: str = "04"                                   # CWC basin id: outputs/<basin>_<name>/
    # --- phase 1: gauge selection over `availability_period` = record_dates (start_date .. later period end) ---
    availability_threshold: float = CENTRAL["availability_threshold"]   # keep a gauge if observed days / days > this
    # --- phase 2: training. The periods may come in any order (test before train too); the record loaded runs
    # from start_date to the later period end, and its first seq_length - 1 days only feed the inputs ---
    start_date: str = None                              # first forcing day loaded; None = the earlier period start
    train_period: tuple = CENTRAL["train_period"]       # inclusive
    test_period: tuple = CENTRAL["test_period"]         # run once after training, for metrics only
    # --- model and training: defaults from configs/experiments.yaml, through settings.Config ---
    epochs: int = Config.max_epochs
    batch_size: int = Config.batch_size                 # samples per optimiser step
    seq_length: int = Config.seq_length                 # input window (days)
    hidden_size: int = Config.hidden_size               # cells per LSTM layer
    num_layers: int = Config.num_layers                 # stacked LSTM layers
    dropout: float = Config.dropout
    loss_function: str = Config.loss_function           # "nse" | "mse" | "mae"
    weight_decay: float = Config.weight_decay           # 0 = plain Adam
    eval_every: int = Config.train_eval_every           # training scores every N epochs + the last; 0 = last only
    lr_strategy: str = Config.lr_strategy               # "fixed" | "plateau" (model.schedule)
    monitor: str = Config.monitor                       # training score of the plateau and the best checkpoint
    checkpoint: str = Config.checkpoint                 # weights scored: "best_train" | "final"
    # --- features: columns of forcings/<id>.csv; attribute category -> columns or "all" ---
    dynamic_feature_names: list = field(default_factory=lambda: list(CENTRAL["dynamic_features"]))
    static_features: dict = field(default_factory=lambda: copy.deepcopy(CENTRAL["static_features"]))
    exclude_static: tuple = ()                          # columns an "all" leaves out
    # antecedent precipitation indices API(d) = P(d) + k API(d-1) of prcp added as dynamic inputs, one per k;
    # () = none (the default: forcing only)
    api_k: tuple = ()
    seeds: tuple = CENTRAL["seeds"]                     # -> columns _s1 .. _s5, in this order
    models: tuple = ("LLSTM", "DLSTM")
    outputs_dir: Path = OUTPUTS_DIR
    # any other Config field for every gauge, e.g. {"hidden_size": 64}
    config_overrides: dict = field(default_factory=dict)
    run_tag: str = ""                                   # output folder suffix: local_<tag>, regional_<tag>, ...
    # the model of configs/experiments.yaml this run is, and the file: they name the output folder and are recorded.
    # "" = a run config built by hand
    experiment: str = ""
    config_file: Path = None

    def __post_init__(self):
        self.basin = str(self.basin).zfill(2)
        self.outputs_dir = Path(self.outputs_dir)
        self.seeds, self.models = tuple(self.seeds), tuple(self.models)
        assert 0 < self.availability_threshold < 1, "availability_threshold is a fraction, e.g. 0.8"
        assert self.epochs >= 1, "epochs must be >= 1"
        assert self.eval_every >= 0, "eval_every must be >= 0 (0 = score the last epoch only)"
        assert self.loss_function in LOCAL_LOSSES, \
            f"loss_function must be one of {LOCAL_LOSSES}, got {self.loss_function!r}"
        assert self.hidden_size >= 1 and self.num_layers >= 1, "hidden_size and num_layers must be >= 1"
        assert 0 <= self.dropout < 1, "dropout is a fraction in [0, 1)"
        assert self.seeds and len(set(self.seeds)) == len(self.seeds), "seeds must be distinct"
        self.api_k = tuple(float(k) for k in self.api_k)
        assert all(0 < k < 1 for k in self.api_k), f"api_k values must lie in (0, 1), got {self.api_k}"
        unknown = [m for m in self.models if m not in UNIT_LEVEL_OF_MODEL]
        assert not unknown, f"unknown model(s) {unknown}; choose from {list(UNIT_LEVEL_OF_MODEL)}"

    @property
    def basin_dir(self) -> Path:
        return Config(basin=self.basin, outputs_dir=self.outputs_dir).basin_dir

    def folder(self, name) -> Path:
        """models/<name>, or models/<name>_<run_tag> when a run tag is set."""
        return self.basin_dir / "models" / (f"{name}_{self.run_tag}" if self.run_tag else name)

    def run_folder(self, name, *variant) -> Path:
        """The run's folder: <experiment>_<lr strategy> (a model of the central file) or `name`, then `variant`."""
        return self.folder("_".join([f"{self.experiment}_{self.lr_strategy}" if self.experiment else name,
                                     *filter(None, variant)]))

    @property
    def record_dates(self) -> tuple[str, str]:
        """(first, last) day loaded: start_date (default: the earlier period start) .. the later period end."""
        first = self.start_date or min(self.train_period[0], self.test_period[0], key=pd.Timestamp)
        return str(first), max(self.train_period[1], self.test_period[1], key=pd.Timestamp)

    @property
    def availability_period(self) -> tuple[str, str]:
        """The days the selection counts: the whole record loaded, start_date .. the later period end."""
        return self.record_dates

    @property
    def run_dir(self) -> Path:
        return self.run_folder("local")

    def label(self, model_name) -> str:
        """The file prefix of a model in this run: LLSTM, DLSTM, LLSTM-regional-seq, ..."""
        return self.gauge_config(model_name, "", self.seeds[0]).model_name

    def metrics_path(self, model_name, kind) -> Path:
        """kind "seeds": the per-seed metrics file; "ens": the seed-ensemble one."""
        assert kind in ("seeds", "ens"), kind
        return self.run_dir / f"{self.label(model_name)}_metrics_{kind}.xlsx"

    def uses_statics(self, model_name) -> bool:
        """Off for the local LLSTM: it has one node, so its scaled statics would all be 0."""
        return model_name != "LLSTM" and any(self.static_features.values())

    def gauge_config(self, model_name, station_code, seed) -> Config:
        """The single-gauge Config of one (model, gauge, seed) run: train + test splits, no validation."""
        settings = dict(
            basin=self.basin, station_code=station_code, outputs_dir=self.outputs_dir,
            unit_level=UNIT_LEVEL_OF_MODEL[model_name], model_name=model_name, random_seed=seed,
            start_date=self.record_dates[0], end_date=self.record_dates[1],
            splits={"train": tuple(self.train_period), "test": tuple(self.test_period)},
            min_obs_splits=["train"],                            # the test record is never inspected
            outlier_threshold_from=["train"], outlier_apply_to=["train"],
            max_epochs=self.epochs, batch_size=self.batch_size, seq_length=self.seq_length,
            hidden_size=self.hidden_size, num_layers=self.num_layers, dropout=self.dropout,
            loss_function=self.loss_function, weight_decay=self.weight_decay,
            train_eval_every=self.eval_every, lr_strategy=self.lr_strategy, monitor=self.monitor,
            checkpoint=self.checkpoint, dynamic_feature_names=list(self.dynamic_feature_names),
            use_static_features=self.uses_statics(model_name), static_features=copy.deepcopy(self.static_features),
            api_k=list(self.api_k), save_outputs=False)
        settings.update(self.config_overrides)
        return Config(**settings)


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------
# phase 1: gauge selection
# ----------------------------------------------------------------------------------------------------------

def gauge_availability(basin_dir, period) -> pd.DataFrame:
    """Every gauge of gauges/gauges.csv with its observed days in `period` (inclusive) and the fraction."""
    gauges = read_table(Path(basin_dir) / "gauges" / "gauges.csv")
    days = pd.date_range(pd.Timestamp(period[0]), pd.Timestamp(period[1]), freq="D")
    flow = read_streamflow(basin_dir, days)
    n_obs = flow.notna().sum()
    table = gauges[["station_code", "name", "river", "status", "area_km2", "n_minis"]].copy()
    table["n_obs_days"] = table["station_code"].map(n_obs).fillna(0).astype(int)
    table["n_days"] = len(days)
    table["availability"] = table["n_obs_days"] / len(days)
    return table


def select_gauges(run_cfg: LocalRunConfig) -> pd.DataFrame:
    """Phase 1: gauges with status "ok" and availability > threshold -> run_dir/selected_gauges.csv."""
    table = gauge_availability(run_cfg.basin_dir, run_cfg.availability_period)
    keep = (table["status"] == "ok") & (table["availability"] > run_cfg.availability_threshold)
    selected = (table[keep].drop(columns="status").sort_values("station_code").reset_index(drop=True))
    selected["availability_pct"] = (100 * selected.pop("availability")).round(2)

    run_cfg.run_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(run_cfg.run_dir / SELECTED_FILE, index=False)              # overwrites the last selection
    write_json(run_cfg.run_dir / "selection_config.json",
               {"basin": run_cfg.basin, "availability_threshold": run_cfg.availability_threshold,
                "availability_period": run_cfg.availability_period, "n_gauges": len(table),
                "n_days": int(table["n_days"].iloc[0]) if len(table) else 0,
                "n_selected": len(selected), "selected": selected["station_code"].tolist()})
    print(f"basin {run_cfg.basin_dir.name}: {len(selected)} of {len(table)} gauges observed on more than "
          f"{100 * run_cfg.availability_threshold:g}% of {run_cfg.availability_period[0]} .. "
          f"{run_cfg.availability_period[1]} -> {run_cfg.run_dir / SELECTED_FILE}")
    return selected


# ----------------------------------------------------------------------------------------------------------
# phase 2: training
# ----------------------------------------------------------------------------------------------------------

def seed_everything(seed):
    """Seed Python, numpy and torch (CPU and every GPU) and make torch pick deterministic kernels."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")    # deterministic cuBLAS; before CUDA starts
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def best_epoch(history, column="train_nse"):
    """HNSE: the 1-based epoch with the highest training NSE (first one on ties); None if never finite."""
    values = history[column]
    return int(history.loc[values.idxmax(), "epoch"]) if values.notna().any() else None


def check_features(run_cfg, unit_level, gauge_ids):
    """`data.resolve_features` for the run: stop on a missing feature, resolve "all". -> the run config to train."""
    cfg = run_cfg.gauge_config(run_cfg.models[0], "", run_cfg.seeds[0])
    statics = cfg.static_features if cfg.use_static_features else {}
    resolved = resolve_features(run_cfg.basin_dir, unit_level, gauge_ids, cfg.dynamic_feature_names, statics,
                                run_cfg.exclude_static)
    if statics == run_cfg.static_features:                      # not the statics of a hand-built config_overrides
        run_cfg = replace(run_cfg, static_features=resolved)
    print(f"features checked: dynamic {cfg.dynamic_feature_names} | static {resolved or 'none'}")
    return run_cfg


def write_run_record(run_cfg, cfg, **extra):
    """training_config.json: the run config, what the gauge Config `cfg` adds and `extra`; and a copy of the central
    file (experiments.yaml) when the run came from it."""
    write_json(run_cfg.run_dir / "training_config.json",
               {**asdict(run_cfg), "availability_period": run_cfg.availability_period,
                "dynamic_inputs": cfg.dynamic_feature_names,
                "static_features_used": cfg.static_features if cfg.use_static_features else {},
                "lr_schedule": cfg.lr_schedule, "plateau_patience": cfg.plateau_patience,
                "plateau_delta": cfg.plateau_delta, "initial_forget_bias": cfg.initial_forget_bias,
                "gradient_clip_norm": cfg.gradient_clip_norm, "output_activation": cfg.output_activation,
                **extra, "torch": torch.__version__, "device": str(DEVICE)})
    if run_cfg.config_file is not None:
        shutil.copyfile(run_cfg.config_file, run_cfg.run_dir / "experiments.yaml")


def scored_days(data, cfg):
    """Every train- and test-split day with a full input window, observed or not (hydrographs span them all)."""
    return np.flatnonzero(np.isin(data.split_of_day, ["train", "test"]) & (np.arange(data.n_days) >= cfg.warmup_days))


def remove_stale(path):
    """Delete an earlier output; fail now if it is open (Excel locks it) rather than after hours of training."""
    try:
        Path(path).unlink(missing_ok=True)
    except PermissionError as error:
        raise SystemExit(f"cannot overwrite {path}: close it (Excel?) and rerun") from error


def train_seed(cfg, data, target, inputs, epochs, days, out_dir, star):
    """One seed of one gauge: seed, build, train; then predict the train + test `days` once with the kept weights.
    Writes the weights, history, summary and config to `out_dir`; `star` is the gauge's nse_star_factor.
    Returns (HNSE, epoch scored, [T] prediction that is NaN off `days`)."""
    seed_everything(cfg.random_seed)
    model = build_model(inputs, data, target, cfg)
    monitor = TrainingMonitor(cfg)
    model, history = fit_fixed_epochs(model, inputs, target, cfg, epochs, monitor=monitor, star=star)
    hnse = best_epoch(history)
    predicted = predict(model, inputs, days)[0]
    split_scores = {s: scores(target.observed_cms[m], predicted[m]) for s, m in target.split_masks.items()}
    print("  " + " | ".join(f"{s}: " + ", ".join(f"{k} {v:.3f}" for k, v in sc.items())
                            for s, sc in split_scores.items()) + f" | scored epoch {monitor.scored_epoch}, "
          f"best train epoch {hnse}")

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    summary = monitor.save(Path(out_dir) / cfg.file_stem, history, dynamic_inputs=inputs.dynamic_names,
                           static_inputs=data.static_names)
    write_json(Path(out_dir) / f"{cfg.file_stem}_config.json",
               {"model_name": cfg.model_name, "station_code": cfg.station_code, "gauge_name": data.gauge_name,
                "seed": cfg.random_seed, "epochs": epochs, "loss": cfg.loss_function, "lr_schedule": cfg.lr_schedule,
                **split_scores, "train_hnse": hnse,
                "n_obs": {s: int(m.sum()) for s, m in target.split_masks.items()}, "n_units": data.n_units,
                "dynamic_inputs": inputs.dynamic_names, "static_inputs": data.static_names,
                "training": summary,
                "note": "no validation set: the checkpoint and the learning rate use training scores only; train and "
                        "test days predicted once after training, for metrics only",
                "config": vars(cfg)})
    return hnse, monitor.scored_epoch, predicted


# ----------------------------------------------------------------------------------------------------------
# plots (run_dir/plots/)
# ----------------------------------------------------------------------------------------------------------

def plot_gauge(path, title, data, target, predictions, ensemble, test_days):
    """The gauge's test hydrograph: observed, seed ensemble and the seeds' min-max band."""
    seeds = np.stack(list(predictions.values()))[:, test_days]
    observed = np.where(target.has_observation, target.observed_cms, np.nan)[test_days]
    save_figure(lambda: plot_test_hydrograph(data.dates[test_days], observed, ensemble[test_days], seeds.min(0),
                                             seeds.max(0), data.catchment_rain_mm[test_days], title), path)


def plot_model(run_cfg, label, table, names):
    """The model's summary plots."""
    plot_dir = run_cfg.run_dir / "plots"
    save_figure(lambda: plot_test_metrics_per_gauge(table, names, f"{label}: test NSE per gauge"),
                plot_dir / f"{label}_test_nse_per_gauge.png")
    save_figure(lambda: plot_train_vs_test_nse(table, label), plot_dir / f"{label}_train_vs_test_nse.png")
    save_figure(lambda: plot_nse_map(run_cfg.basin_dir, table, f"{label}: test NSE per gauge watershed"),
                plot_dir / f"{label}_test_nse_map.png")


def plot_models_cdf(run_cfg):
    """CDF of the ensemble test NSE of every model with an ensemble file in run_dir, including earlier runs'."""
    tables = {run_cfg.label(m): read_ens(run_cfg.metrics_path(m, "ens")) for m in UNIT_LEVEL_OF_MODEL}
    tables = {label: table for label, table in tables.items() if table is not None}
    if tables:
        save_figure(lambda: plot_test_nse_cdf(tables), run_cfg.run_dir / "plots" / "test_nse_cdf.png")


def remove_stale_plots(run_cfg, label):
    """Delete this model's plots of an earlier run, so gauges no longer selected leave no hydrograph behind."""
    plot_dir = run_cfg.run_dir / "plots"
    for path in [*plot_dir.glob(f"{label}_*.png"), *(plot_dir / "hydrographs").glob(f"{label}_*.png")]:
        path.unlink(missing_ok=True)


def train_basin(run_cfg: LocalRunConfig) -> dict:
    """Phase 2: every model x selected gauge x seed -> run_dir/<label>_metrics_{seeds,ens}.xlsx and run_dir/plots/.
    Returns {model: metrics_table}."""
    selected_path = run_cfg.run_dir / SELECTED_FILE
    if not selected_path.exists():
        raise SystemExit(f"{selected_path} not found: run --phase select first")
    selected = pd.read_csv(selected_path, dtype={"station_code": str})
    gauge_ids = selected["station_code"].tolist()
    names = dict(zip(selected["station_code"], selected["name"]))
    areas = dict(zip(selected["station_code"], selected["area_km2"].round(1)))
    for model_name in run_cfg.models:                                       # no stale results survive a rerun
        for kind in ("seeds", "ens"):
            remove_stale(run_cfg.metrics_path(model_name, kind))
    for model_name in run_cfg.models:
        run_cfg = replace(check_features(replace(run_cfg, models=(model_name,)), UNIT_LEVEL_OF_MODEL[model_name],
                                         gauge_ids), models=run_cfg.models)
    lstm = run_cfg.gauge_config(run_cfg.models[-1], "", run_cfg.seeds[0])
    write_run_record(run_cfg, lstm, api_inputs=[f"{c}_api{k}" for c in lstm.api_columns for k in lstm.api_k],
                     gauges=gauge_ids)
    print(f"training {list(run_cfg.models)} on {len(gauge_ids)} gauges x seeds {list(run_cfg.seeds)}: "
          f"{run_cfg.num_layers} x {run_cfg.hidden_size} LSTM, dropout {run_cfg.dropout}, inputs "
          f"{lstm.dynamic_feature_names}" + (f" + API of {lstm.api_columns} with k {lstm.api_k}" if lstm.api_k else "")
          + f", {run_cfg.epochs} epochs, batch {run_cfg.batch_size}, seq_length "
          f"{run_cfg.seq_length}, loss {run_cfg.loss_function}, lr {lstm.lr_strategy} {lstm.lr_schedule}, weight decay "
          f"{run_cfg.weight_decay}, forget bias {lstm.initial_forget_bias}, clip {lstm.gradient_clip_norm}; "
          f"train {run_cfg.train_period}, no validation, scored weights {lstm.checkpoint} by {lstm.monitor}; test {run_cfg.test_period} run once after training, "
          f"device {DEVICE}")

    n_seeds, tables = len(run_cfg.seeds), {}
    for model_name in run_cfg.models:
        label = run_cfg.label(model_name)
        remove_stale_plots(run_cfg, label)
        rows, errors, done = {}, [], []
        for g, gauge_id in enumerate(gauge_ids, 1):
            start = time.time()
            print(f"\n=== {model_name} | gauge {g}/{len(gauge_ids)}: {gauge_id} ===")
            base = run_cfg.gauge_config(model_name, gauge_id, run_cfg.seeds[0])
            try:                                                    # seed-independent: load once per gauge
                data = load_gauge_data(base)
                data, _ = treat_outliers(data, base)
                target = build_target(data, base)
                inputs = make_tensors(data, target, base)
            except Exception as error:  # log the gauge, go on
                print(f"FAILED {model_name} {gauge_id}: {error!r}")
                errors.append({"model": model_name, "Gauge_ID": gauge_id, "seed": None, "error": repr(error)})
            else:
                days, predictions, hnse, epochs = scored_days(data, base), {}, {}, {}
                star = nse_star_factor(target.observed_cms, target.split_masks["train"],
                                       data.catchment_area_km2 / 86.4)
                for i, seed in enumerate(run_cfg.seeds, 1):
                    print(f"-- seed {seed} (s{i})")
                    try:
                        hnse[i], epochs[i], predictions[i] = train_seed(
                            replace(base, random_seed=seed), data, target, inputs, run_cfg.epochs, days,
                            run_cfg.run_dir / "gauges" / gauge_id, star)
                    except Exception as error:
                        print(f"FAILED {model_name} {gauge_id} seed {seed}: {error!r}")
                        errors.append({"model": model_name, "Gauge_ID": gauge_id, "seed": seed,
                                       "error": repr(error)})
                low, high = flow_thresholds(target.observed_cms, target.split_masks["train"],
                                            base.low_flow_percentile, base.high_flow_percentile)
                rows[gauge_id], ensemble = gauge_row(target.observed_cms, target.split_masks, predictions, hnse,
                                                     low, high, star, epochs)
                test_days = days[data.split_of_day[days] == "test"]
                if ensemble is not None and len(test_days):
                    row = rows[gauge_id]
                    title = (f"{label}  {gauge_id}  {names.get(gauge_id, '')}  ·  "
                             f"{areas.get(gauge_id, np.nan):,.0f} km²  ·  TEST  NSE {row['test_nse_ens']:.2f}  "
                             f"MAE {row['test_mae_ens']:.1f} m³/s")
                    plot_gauge(run_cfg.run_dir / "plots" / "hydrographs" / f"{label}_{gauge_id}_test.png", title,
                               data, target, predictions, ensemble, test_days)
            done.append(gauge_id)
            tables[model_name] = metrics_table(done, names, areas, rows, n_seeds)
            write_metrics(run_cfg.metrics_path(model_name, "seeds"), run_cfg.metrics_path(model_name, "ens"),
                          tables[model_name], n_seeds, errors)                       # after every gauge
            print(f"{model_name} {gauge_id} done in {time.time() - start:.0f}s")
        if done:
            plot_model(run_cfg, label, tables[model_name], names)
            print(f"\nwrote {run_cfg.metrics_path(model_name, 'seeds').name} and "
                  f"{run_cfg.metrics_path(model_name, 'ens').name} ({len(done)} gauges, {len(errors)} errors)")
            print(f"seed ensemble, median over gauges: {median_line(tables[model_name])}")
    plot_models_cdf(run_cfg)
    print(f"outputs -> {run_cfg.run_dir}")
    return tables


# ----------------------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------------------

def parse_args(argv=None, defaults: LocalRunConfig = None) -> tuple[str, LocalRunConfig]:
    """-> (phase, run config). `defaults` (e.g. a RegionRunConfig) supplies the option defaults and every field without
    a flag; the result has its class."""
    d = defaults or LocalRunConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--basin", required=True, help="CWC basin id, e.g. 04 (outputs/04_<name>/)")
    p.add_argument("--phase", choices=["select", "train", "all"], default="all")
    p.add_argument("--threshold", type=float, default=d.availability_threshold,
                   help="keep gauges observed on more than this fraction of the days from --start-date to the "
                        "later of --train-end / --test-end (default %(default)s)")
    p.add_argument("--start-date", default=d.start_date,
                   help="first forcing day loaded and first day of the availability window "
                        "(default: the earlier of --train-start / --test-start)")
    p.add_argument("--train-start", default=d.train_period[0])
    p.add_argument("--train-end", default=d.train_period[1])
    p.add_argument("--test-start", default=d.test_period[0])
    p.add_argument("--test-end", default=d.test_period[1])
    p.add_argument("--epochs", type=int, default=d.epochs, help="default from settings.Config: %(default)s")
    p.add_argument("--batch-size", type=int, default=d.batch_size,
                   help="samples per optimiser step (default from settings.Config: %(default)s)")
    p.add_argument("--seq-length", type=int, default=d.seq_length,
                   help="input window in days (default from settings.Config: %(default)s)")
    p.add_argument("--hidden-size", type=int, default=d.hidden_size,
                   help="cells per LSTM layer (default from settings.Config: %(default)s)")
    p.add_argument("--num-layers", type=int, default=d.num_layers,
                   help="stacked LSTM layers (default from settings.Config: %(default)s)")
    p.add_argument("--dropout", type=float, default=d.dropout,
                   help="default from settings.Config: %(default)s")
    p.add_argument("--loss", choices=LOCAL_LOSSES, default=d.loss_function,
                   help="nse: MSE / training variance (MSE on standardised Q) | mse, mae: in m3/s "
                        "(default from settings.Config: %(default)s)")
    p.add_argument("--weight-decay", type=float, default=d.weight_decay,
                   help="AdamW weight decay; 0 = Adam (default from settings.Config: %(default)s)")
    p.add_argument("--lr-strategy", choices=LR_STRATEGIES, default=d.lr_strategy,
                   help="fixed: the rates change at set epochs | plateau: when the training score stops improving "
                        "(default: %(default)s)")
    p.add_argument("--eval-every", type=int, default=d.eval_every,
                   help="training scores every N epochs and after the last; 0 = last only. The best checkpoint is the "
                        "best scored epoch; plateau needs 1 (default from settings.Config: %(default)s)")
    p.add_argument("--api-k", type=float, nargs="+", default=list(d.api_k), metavar="K",
                   help="add antecedent precipitation indices API(d) = P(d) + k API(d-1) of prcp as dynamic inputs, "
                        "one per k, e.g. --api-k 0.85 0.95 0.98 0.995 (default: none)")
    p.add_argument("--seeds", type=int, nargs="+", default=list(d.seeds))
    p.add_argument("--models", nargs="+", choices=list(UNIT_LEVEL_OF_MODEL), default=list(d.models))
    p.add_argument("--outputs-dir", type=Path, default=d.outputs_dir)
    p.add_argument("--run-tag", default=d.run_tag,
                   help="output folder suffix, e.g. swap -> models/local_swap/ (default: none)")
    a = p.parse_args(argv)
    run_cfg = replace(
        d, basin=a.basin, availability_threshold=a.threshold, start_date=a.start_date,
        train_period=(a.train_start, a.train_end), test_period=(a.test_start, a.test_end),
        epochs=a.epochs, seeds=tuple(a.seeds), models=tuple(a.models), outputs_dir=a.outputs_dir,
        run_tag=a.run_tag, batch_size=a.batch_size, seq_length=a.seq_length, hidden_size=a.hidden_size,
        num_layers=a.num_layers, dropout=a.dropout, loss_function=a.loss, weight_decay=a.weight_decay,
        eval_every=a.eval_every, lr_strategy=a.lr_strategy, api_k=tuple(a.api_k))
    return a.phase, run_cfg


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--config", type=Path, default=CONFIG_FILE)
    own.add_argument("--models", nargs="+", choices=list(UNIT_LEVEL_OF_MODEL), default=list(UNIT_LEVEL_OF_MODEL))
    own_args, rest = own.parse_known_args(argv)
    for model_name in own_args.models:                          # each has its own entry in the file and its own folder
        phase, run_cfg = parse_args(rest, defaults=build_run_config(f"Local-{model_name}", own_args.config))
        if phase in ("select", "all"):
            select_gauges(run_cfg)
        if phase in ("train", "all"):
            train_basin(run_cfg)


if __name__ == "__main__":
    main()
