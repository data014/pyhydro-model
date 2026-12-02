"""Basin-wise runner: select the well-observed gauges of a basin, then train every gauge on its own, per seed.

Two phases, each overwriting its own outputs in `outputs/<basin_id>_<name>/models/basin_run/`:

    select   gauges with status "ok" and observed discharge on more than `availability_threshold` of the days
             of `availability_period` (gauges/streamflow.csv)            -> selected_gauges.csv
    train    for each model (LLSTM: lumped, DLSTM: discretized), each selected gauge and each seed: train for
             exactly `epochs` epochs on the train split, no validation set, keep the final epoch; then run the
             test years ONCE with the final weights, for metrics only  -> <MODEL>_results.xlsx, plots/

There is no validation set, and the test years never drive any choice (no checkpoint, no early stop): they are
predicted once after training. Workbook <MODEL>_results.xlsx (rewritten after every gauge):

    test_metrics   Gauge_ID, name, area_km2, n_test_obs, NSE / MAE / PBIAS_pct per seed (_s1 .. _sN) and for the
                   seed ensemble, the mean of the seeds' predictions (_ens). The test record is not outlier-treated.
    train          NSE_s*, MAE_s*: final-epoch TRAINING scores; HNSE_s*: 1-based epoch of the highest train NSE
    summary        median / mean / quartiles / range over gauges of every test column
    errors         gauges or seeds that failed (their cells stay NaN)

plots/ (150 dpi): <MODEL>_test_nse_per_gauge, <MODEL>_train_vs_test_nse, <MODEL>_test_nse_map,
hydrographs/<MODEL>_<code>_test (one per gauge), and test_nse_cdf (every model with a workbook in this folder).
predictions/<MODEL>_<code>.csv (one per gauge): date, split, observed (original record, NaN if unobserved),
outlier_dropped (train days left out of the loss), s1 .. sN: every seed's final-weights prediction on the train
and test days. `python -m model.nse_cdf` reads these for the train / test NSE CDFs; it never trains.
Per gauge and seed only models/<code>/<MODEL>_<code>_S<seed>_config.json is written: no weights, no history.

    python -m model.basin_runner --basin 04 --phase all
    python -m model.basin_runner --basin 04 --phase train --epochs 30 --seeds 1 2 3 4 5 --models LLSTM
"""
import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import load_gauge_data, read_streamflow, read_table
from .eval_report import (
    plot_nse_map,
    plot_test_hydrograph,
    plot_test_metrics_per_gauge,
    plot_test_nse_cdf,
    plot_train_vs_test_nse,
    save_figure,
    split_scores,
    summary_table,
    write_workbook,
)
from .features import make_tensors
from .model import build_model
from .outliers import treat_outliers
from .settings import OUTPUTS_DIR, Config
from .target import build_target
from .training import DEVICE, fit_fixed_epochs, predict

UNIT_LEVEL_OF_MODEL = {"LLSTM": "gauge", "DLSTM": "mini"}
METRICS = ("NSE", "MAE", "HNSE")                    # train sheet: final-epoch training scores
TEST_METRICS = ("NSE", "MAE", "PBIAS_pct")          # test_metrics sheet
SELECTED_FILE = "selected_gauges.csv"


@dataclass
class BasinRunConfig:
    basin: str = "04"                                   # CWC basin id: outputs/<basin>_<name>/
    # --- phase 1: gauge selection ---
    availability_threshold: float = 0.80                # keep a gauge if observed days / days > this
    availability_period: tuple = ("1985-01-01", "2005-12-31")      # inclusive
    # --- phase 2: training (hydrological years; the first seq_length days of the record only feed windows) ---
    start_date: str = "1985-06-01"                      # first forcing day loaded
    train_period: tuple = ("1985-06-01", "1996-05-31")  # scored training days: 1986-06-01 .. 1996-05-31
    test_period: tuple = ("1996-06-01", "2006-05-31")   # run once after training, for metrics only
    epochs: int = 30
    seeds: tuple = (1, 2, 3, 4, 5)                      # -> columns _s1 .. _s5, in this order
    models: tuple = ("LLSTM", "DLSTM")
    outputs_dir: Path = OUTPUTS_DIR
    # any other Config field for every gauge, e.g. {"hidden_size": 64}
    config_overrides: dict = field(default_factory=dict)

    def __post_init__(self):
        self.basin = str(self.basin).zfill(2)
        self.outputs_dir = Path(self.outputs_dir)
        self.seeds, self.models = tuple(self.seeds), tuple(self.models)
        assert 0 < self.availability_threshold < 1, "availability_threshold is a fraction, e.g. 0.8"
        assert self.epochs >= 1, "epochs must be >= 1"
        assert self.seeds and len(set(self.seeds)) == len(self.seeds), "seeds must be distinct"
        unknown = [m for m in self.models if m not in UNIT_LEVEL_OF_MODEL]
        assert not unknown, f"unknown model(s) {unknown}; choose from {list(UNIT_LEVEL_OF_MODEL)}"
        assert pd.Timestamp(self.train_period[1]) < pd.Timestamp(self.test_period[0]), "train must end before test"

    @property
    def basin_dir(self) -> Path:
        return Config(basin=self.basin, outputs_dir=self.outputs_dir).basin_dir

    @property
    def run_dir(self) -> Path:
        return self.basin_dir / "models" / "basin_run"

    def results_path(self, model_name) -> Path:
        return self.run_dir / f"{model_name}_results.xlsx"

    def gauge_config(self, model_name, station_code, seed) -> Config:
        """The single-gauge Config of one (model, gauge, seed) run: train + test splits, no validation."""
        settings = dict(
            basin=self.basin, station_code=station_code, outputs_dir=self.outputs_dir,
            unit_level=UNIT_LEVEL_OF_MODEL[model_name], model_name=model_name, random_seed=seed,
            start_date=self.start_date, end_date=self.test_period[1],    # record = start_date .. test end
            splits={"train": tuple(self.train_period), "test": tuple(self.test_period)},
            min_obs_splits=["train"],                            # the test record is never inspected
            outlier_threshold_from=["train"], outlier_apply_to=["train"],
            max_epochs=self.epochs, save_outputs=False)
        if model_name == "LLSTM":
            settings["use_static_features"] = False             # one node: scaled statics are all 0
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


def select_gauges(run_cfg: BasinRunConfig) -> pd.DataFrame:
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


def summarize_history(history) -> dict:
    """Final-epoch train NSE / MAE and HNSE, the 1-based epoch of the highest train NSE (first one on ties)."""
    last = history.iloc[-1]
    nse = history["train_nse"]
    best_epoch = int(history.loc[nse.idxmax(), "epoch"]) if nse.notna().any() else None
    return {"NSE": float(last["train_nse"]), "MAE": float(last["train_mae"]), "HNSE": best_epoch}


def results_table(gauge_ids, scores, n_seeds) -> pd.DataFrame:
    """One row per gauge: Gauge_ID, NSE_s1..sN, MAE_s1..sN, HNSE_s1..sN.

    `scores` maps (gauge_id, seed position 1..N) -> summarize_history(...); missing runs are NaN."""
    columns = ["Gauge_ID"] + [f"{m}_s{i}" for m in METRICS for i in range(1, n_seeds + 1)]
    rows = []
    for gauge_id in gauge_ids:
        row = {"Gauge_ID": gauge_id}
        for i in range(1, n_seeds + 1):
            run = scores.get((gauge_id, i), {})
            for metric in METRICS:
                value = run.get(metric)
                row[f"{metric}_s{i}"] = np.nan if value is None else value
        rows.append(row)
    table = pd.DataFrame(rows, columns=columns)
    for i in range(1, n_seeds + 1):
        table[f"HNSE_s{i}"] = table[f"HNSE_s{i}"].astype("Int64")
    return table


def days_of_split(data, cfg, *splits):
    """Every day of `splits` with a full input window, observed or not, in date order."""
    return np.flatnonzero(np.isin(data.split_of_day, splits) & (np.arange(data.n_days) >= cfg.warmup_days))


def days_of_test(data, cfg):
    """Every test-split day with a full input window, observed or not (the hydrograph spans them all)."""
    return days_of_split(data, cfg, "test")


def write_predictions(path, data, raw, predictions, days):
    """One gauge's seed predictions on `days` -> csv: date, split, observed, outlier_dropped, s1 .. sN.

    `raw` is the gauge data before outlier treatment: `observed` is the original record (NaN where unobserved)
    and `outlier_dropped` marks days observed there but removed from the treated record in `data`."""
    days = np.asarray(days)
    observed = np.where(raw.raw_has_observation, raw.raw_observed_cms, np.nan)
    frame = pd.DataFrame({"date": data.dates[days].strftime("%Y-%m-%d"), "split": data.split_of_day[days],
                          "observed": observed[days],
                          "outlier_dropped": (raw.raw_has_observation & ~data.raw_has_observation)[days]})
    for i, predicted in sorted(predictions.items()):
        frame[f"s{i}"] = predicted[days]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.4f")


def gauge_test_scores(target, predictions) -> tuple[dict, np.ndarray | None]:
    """Test scores of one gauge, {n_test_obs, <metric>_s<i>, <metric>_ens}, and the seed-ensemble prediction.

    `predictions` maps seed position (1-based) -> [T] prediction; the ensemble is their mean (None if empty)."""
    mask = target.split_masks["test"]
    observed = target.observed_cms[mask]
    row = {"n_test_obs": int(mask.sum())}
    for i, predicted in predictions.items():
        row.update({f"{m}_s{i}": v for m, v in split_scores(observed, predicted[mask], TEST_METRICS).items()})
    if not predictions:
        return row, None
    ensemble = np.mean(list(predictions.values()), axis=0)
    row.update({f"{m}_ens": v for m, v in split_scores(observed, ensemble[mask], TEST_METRICS).items()})
    return row, ensemble


def per_gauge_test_table(gauge_ids, names, areas, rows, n_seeds) -> pd.DataFrame:
    """One row per gauge: Gauge_ID, name, area_km2, n_test_obs, then per metric _s1 .. _s<n_seeds> and _ens.
    `rows` maps gauge id -> gauge_test_scores(...)[0]; a skipped gauge or failed seed stays NaN."""
    suffixes = [*(f"s{i}" for i in range(1, n_seeds + 1)), "ens"]
    scores = [f"{m}_{s}" for m in TEST_METRICS for s in suffixes]
    table = pd.DataFrame([{"Gauge_ID": g, **rows.get(g, {})} for g in gauge_ids],
                         columns=["Gauge_ID", "n_test_obs", *scores])
    table[scores] = table[scores].astype(float)
    table["n_test_obs"] = table["n_test_obs"].astype("Int64")
    table.insert(1, "name", table["Gauge_ID"].map(names))
    table.insert(2, "area_km2", table["Gauge_ID"].map(areas))
    return table


def workbook_sheets(test, train, errors) -> dict:
    sheets = {"test_metrics": test, "train": train, "summary": summary_table(test)}
    if errors:
        sheets["errors"] = pd.DataFrame(errors)
    return sheets


def remove_stale(path):
    """Delete an earlier output; fail now if it is open (Excel locks it) rather than after hours of training."""
    try:
        Path(path).unlink(missing_ok=True)
    except PermissionError as error:
        raise SystemExit(f"cannot overwrite {path}: close it (Excel?) and rerun") from error


def train_seed(cfg, data, target, inputs, epochs, predict_days):
    """One seed of one gauge: seed, build, train; then predict `predict_days` (train + test) once with the final
    weights. Writes only the run's config json (no weights, no history).
    Returns (final-epoch train summary, [T] prediction that is NaN off `predict_days`)."""
    seed_everything(cfg.random_seed)
    model = build_model(inputs, data, target, cfg)
    model, history = fit_fixed_epochs(model, inputs, target, cfg, epochs)
    summary = summarize_history(history)
    predicted = predict(model, inputs, predict_days)[0] if len(predict_days) else np.full(data.n_days, np.nan)
    mask = target.split_masks["test"]
    test = split_scores(target.observed_cms[mask], predicted[mask], TEST_METRICS)
    print("  test: " + ", ".join(f"{m} {v:.3f}" for m, v in test.items()) + f" ({int(mask.sum())} observed days)")

    cfg.save_dir.mkdir(parents=True, exist_ok=True)
    write_json(cfg.save_dir / f"{cfg.file_stem}_config.json",
               {"model_name": cfg.model_name, "station_code": cfg.station_code, "gauge_name": data.gauge_name,
                "seed": cfg.random_seed, "epochs": epochs, "final_epoch_train": summary,
                "test": {**test, "n_test_obs": int(mask.sum())},
                "n_train_days": int(target.split_masks["train"].sum()), "n_units": data.n_units,
                "dynamic_inputs": inputs.dynamic_names, "static_inputs": data.static_names,
                "note": "final-epoch weights (not saved); no validation set; the train and test splits are run "
                        "once after training (predictions/ csv), the test split for metrics only",
                "config": vars(cfg)})
    return summary, predicted


# ----------------------------------------------------------------------------------------------------------
# plots (run_dir/plots/)
# ----------------------------------------------------------------------------------------------------------

def model_label(run_cfg, model_name) -> str:
    """The file prefix of a model in this run, e.g. LLSTM, or LLSTM-lags in the lags runner."""
    return run_cfg.gauge_config(model_name, "", run_cfg.seeds[0]).model_name


def plot_gauge(path, title, data, target, predictions, ensemble, test_days):
    """The gauge's test hydrograph: observed, seed ensemble and the seeds' min-max band."""
    seeds = np.stack(list(predictions.values()))[:, test_days]
    observed = np.where(target.has_observation, target.observed_cms, np.nan)[test_days]
    save_figure(lambda: plot_test_hydrograph(data.dates[test_days], observed, ensemble[test_days], seeds.min(0),
                                             seeds.max(0), data.catchment_rain_mm[test_days], title), path)


def plot_model(run_cfg, label, test, train, names):
    """The model's summary plots."""
    plot_dir = run_cfg.run_dir / "plots"
    save_figure(lambda: plot_test_metrics_per_gauge(test, names, f"{label}: test NSE per gauge"),
                plot_dir / f"{label}_test_nse_per_gauge.png")
    save_figure(lambda: plot_train_vs_test_nse(test, train, label), plot_dir / f"{label}_train_vs_test_nse.png")
    save_figure(lambda: plot_nse_map(run_cfg.basin_dir, test, f"{label}: test NSE per gauge watershed"),
                plot_dir / f"{label}_test_nse_map.png")


def plot_models_cdf(run_cfg):
    """CDF of the ensemble test NSE of every model with a workbook in run_dir, including earlier runs'."""
    tables = {}
    for model_name in UNIT_LEVEL_OF_MODEL:
        try:
            tables[model_label(run_cfg, model_name)] = pd.read_excel(
                run_cfg.results_path(model_name), sheet_name="test_metrics", dtype={"Gauge_ID": str})
        except (FileNotFoundError, ValueError):            # no workbook, or one without a test_metrics sheet
            continue
    if tables:
        save_figure(lambda: plot_test_nse_cdf(tables), run_cfg.run_dir / "plots" / "test_nse_cdf.png")


def remove_stale_plots(run_cfg, label):
    """Delete this model's plots and predictions of an earlier run, so gauges no longer selected leave nothing
    behind."""
    plot_dir = run_cfg.run_dir / "plots"
    for path in [*plot_dir.glob(f"{label}_*.png"), *(plot_dir / "hydrographs").glob(f"{label}_*.png"),
                 *(run_cfg.run_dir / "predictions").glob(f"{label}_*.csv")]:
        path.unlink(missing_ok=True)


def train_basin(run_cfg: BasinRunConfig) -> dict:
    """Phase 2: every model x selected gauge x seed -> run_dir/<MODEL>_results.xlsx and run_dir/plots/.
    Returns {model: test_metrics table}."""
    selected_path = run_cfg.run_dir / SELECTED_FILE
    if not selected_path.exists():
        raise SystemExit(f"{selected_path} not found: run --phase select first")
    selected = pd.read_csv(selected_path, dtype={"station_code": str})
    gauge_ids = selected["station_code"].tolist()
    names = dict(zip(selected["station_code"], selected["name"]))
    areas = dict(zip(selected["station_code"], selected["area_km2"].round(1)))
    for model_name in run_cfg.models:                                       # no stale results survive a rerun
        remove_stale(run_cfg.results_path(model_name))
    write_json(run_cfg.run_dir / "training_config.json",
               {**asdict(run_cfg), "gauges": gauge_ids, "torch": torch.__version__, "device": str(DEVICE)})
    print(f"training {list(run_cfg.models)} on {len(gauge_ids)} gauges x seeds {list(run_cfg.seeds)}, "
          f"{run_cfg.epochs} epochs, train {run_cfg.train_period}, no validation; test {run_cfg.test_period} "
          f"run once after training, device {DEVICE}")

    n_seeds, tables = len(run_cfg.seeds), {}
    for model_name in run_cfg.models:
        label = model_label(run_cfg, model_name)
        remove_stale_plots(run_cfg, label)
        scores, test_rows, errors, done = {}, {}, [], []
        for g, gauge_id in enumerate(gauge_ids, 1):
            start = time.time()
            print(f"\n=== {model_name} | gauge {g}/{len(gauge_ids)}: {gauge_id} ===")
            base = run_cfg.gauge_config(model_name, gauge_id, run_cfg.seeds[0])
            try:                                                    # seed-independent: load once per gauge
                raw = load_gauge_data(base)                         # original record, kept for predictions/
                data, _ = treat_outliers(raw, base)
                target = build_target(data, base)
                inputs = make_tensors(data, target, base)
            except Exception as error:  # log the gauge, go on
                print(f"FAILED {model_name} {gauge_id}: {error!r}")
                errors.append({"model": model_name, "Gauge_ID": gauge_id, "seed": None, "error": repr(error)})
            else:
                test_days, predictions = days_of_test(data, base), {}
                predict_days = days_of_split(data, base, "train", "test")
                for i, seed in enumerate(run_cfg.seeds, 1):
                    print(f"-- seed {seed} (s{i})")
                    try:
                        scores[(gauge_id, i)], predictions[i] = train_seed(
                            replace(base, random_seed=seed), data, target, inputs, run_cfg.epochs, predict_days)
                    except Exception as error:
                        print(f"FAILED {model_name} {gauge_id} seed {seed}: {error!r}")
                        errors.append({"model": model_name, "Gauge_ID": gauge_id, "seed": seed,
                                       "error": repr(error)})
                if predictions:
                    write_predictions(run_cfg.run_dir / "predictions" / f"{label}_{gauge_id}.csv",
                                      data, raw, predictions, predict_days)
                test_rows[gauge_id], ensemble = gauge_test_scores(target, predictions)
                if ensemble is not None and len(test_days):
                    row = test_rows[gauge_id]
                    title = (f"{label}  {gauge_id}  {names.get(gauge_id, '')}  ·  "
                             f"{areas.get(gauge_id, np.nan):,.0f} km²  ·  TEST  NSE {row['NSE_ens']:.2f}  "
                             f"MAE {row['MAE_ens']:.1f} m³/s  PBIAS {row['PBIAS_pct_ens']:+.1f}%")
                    plot_gauge(run_cfg.run_dir / "plots" / "hydrographs" / f"{label}_{gauge_id}_test.png", title,
                               data, target, predictions, ensemble, test_days)
            done.append(gauge_id)
            tables[model_name] = per_gauge_test_table(done, names, areas, test_rows, n_seeds)
            train = results_table(done, scores, n_seeds)
            write_workbook(run_cfg.results_path(model_name), workbook_sheets(tables[model_name], train, errors))
            print(f"{model_name} {gauge_id} done in {time.time() - start:.0f}s")
        if done:
            plot_model(run_cfg, label, tables[model_name], train, names)
            print(f"\nwrote {run_cfg.results_path(model_name)} ({len(done)} gauges, {len(errors)} errors); "
                  f"TEST ensemble NSE median over gauges {tables[model_name]['NSE_ens'].median():.3f}")
    plot_models_cdf(run_cfg)
    print(f"plots -> {run_cfg.run_dir / 'plots'}")
    return tables


# ----------------------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------------------

def parse_args(argv=None) -> tuple[str, BasinRunConfig]:
    d = BasinRunConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--basin", required=True, help="CWC basin id, e.g. 04 (outputs/04_<name>/)")
    p.add_argument("--phase", choices=["select", "train", "all"], default="all")
    p.add_argument("--threshold", type=float, default=d.availability_threshold,
                   help="keep gauges observed on more than this fraction of days (default %(default)s)")
    p.add_argument("--availability-start", default=d.availability_period[0])
    p.add_argument("--availability-end", default=d.availability_period[1])
    p.add_argument("--start-date", default=d.start_date, help="first forcing day loaded")
    p.add_argument("--train-start", default=d.train_period[0])
    p.add_argument("--train-end", default=d.train_period[1])
    p.add_argument("--test-start", default=d.test_period[0])
    p.add_argument("--test-end", default=d.test_period[1])
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--seeds", type=int, nargs="+", default=list(d.seeds))
    p.add_argument("--models", nargs="+", choices=list(UNIT_LEVEL_OF_MODEL), default=list(d.models))
    p.add_argument("--outputs-dir", type=Path, default=d.outputs_dir)
    a = p.parse_args(argv)
    run_cfg = BasinRunConfig(
        basin=a.basin, availability_threshold=a.threshold,
        availability_period=(a.availability_start, a.availability_end), start_date=a.start_date,
        train_period=(a.train_start, a.train_end), test_period=(a.test_start, a.test_end),
        epochs=a.epochs, seeds=tuple(a.seeds), models=tuple(a.models), outputs_dir=a.outputs_dir)
    return a.phase, run_cfg


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    phase, run_cfg = parse_args(argv)
    if phase in ("select", "all"):
        select_gauges(run_cfg)
    if phase in ("train", "all"):
        train_basin(run_cfg)


if __name__ == "__main__":
    main()
