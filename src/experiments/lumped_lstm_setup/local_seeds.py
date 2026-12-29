"""Train a local run (one model per gauge) seed by seed, so that it can be stopped at any time and resumed.

model.local trains every seed of a gauge before the next gauge and keeps its results in memory. Here one seed runs
through all gauges before the next seed starts, and every finished (gauge, seed) is saved at once. A restart skips
them. Data, model, training and scores are those of model.local; the only addition is the initialisation (`cfg.init`).

Files in the run folder:
    training_config.json        the settings; a restart with other settings is refused
    gauges/<code>.npz           observed record, split masks and rain of a gauge
    predictions/<code>_s<seed>.npz   prediction of a finished (gauge, seed) on the train and test days
    scores_by_seed.csv          one row per finished seed: medians over the gauges, for the seed and for the ensemble so far
    <run>_metrics_{seeds,ens}.xlsx   as model.local, rewritten after every seed
    <run>_predictions.parquet, plots/   at the end, as the regional runs
    seeds1-3/                   the metrics of seeds 1-3 only, when the run has more seeds (to compare with 3-seed runs)
    errors.csv                  every failed (gauge, seed)

A failed (gauge, seed) is logged and skipped, then tried once more after the last seed. Exit codes of `train`: 0 all
done, 2 finished but some (gauge, seed) failed twice, 3 the run is already being trained by another process.
"""
import json
import os
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from model.eval_report import flow_thresholds, gauge_row, metrics_table, write_metrics

MATCHED_SEEDS = (1, 2, 3)               # the seeds of the regional runs
DONE, INCOMPLETE, LOCKED = 0, 2, 3
VOLATILE = ("gpu_max_gb", "gpu_reserve_gb", "ram_reserve_gb", "outputs_dir", "torch", "device")   # may change on resume


class AlreadyRunning(RuntimeError):
    pass


@contextmanager
def file_lock(path):
    """Hold an operating-system lock on `path`. Windows and Linux drop it when the process dies, so a crash or a power
    cut never leaves a stale lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")
    try:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise AlreadyRunning(f"{path} is locked by another process") from error
        yield
    finally:
        handle.close()


def save_npz(path, **arrays):
    """Write to a temporary file, flush it to disk, then rename: a power cut never leaves half a file under `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(partial, path)


def read_npz(path):
    """The arrays of `path`, or None if it is missing or unreadable (then it is trained again)."""
    try:
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    except Exception:
        return None


def prediction_path(cfg, gauge, seed):
    return cfg.run_dir / "predictions" / f"{gauge}_s{seed}.npz"


def gauge_path(cfg, gauge):
    return cfg.run_dir / "gauges" / f"{gauge}.npz"


def is_done(cfg, gauge, seed) -> bool:
    return prediction_path(cfg, gauge, seed).exists() and gauge_path(cfg, gauge).exists()


def matched_dir(run_dir) -> Path:
    """The folder with the metrics of seeds 1-3 of a run: a subfolder when the run has more seeds."""
    sub = Path(run_dir) / "seeds1-3"
    return sub if sub.exists() else Path(run_dir)


# ----------------------------------------------------------------------------------------------------------
# results, from the saved files only
# ----------------------------------------------------------------------------------------------------------

def collect(cfg, selected, seeds):
    """-> (metrics table of `seeds`, {gauge: (saved gauge arrays, {seed position: prediction}, ensemble)})."""
    rows, detail = {}, {}
    for gauge in selected["station_code"]:
        g = read_npz(gauge_path(cfg, gauge))
        saved = {i: read_npz(prediction_path(cfg, gauge, s)) for i, s in enumerate(seeds, 1)}
        saved = {i: p for i, p in saved.items() if p is not None}
        if g is None or not saved:
            continue
        predictions = {i: p["predicted"] for i, p in saved.items()}
        hnse = {i: int(p["hnse"]) if p["hnse"] > 0 else np.nan for i, p in saved.items()}
        masks = {"train": g["train"], "test": g["test"]}
        rows[gauge], ensemble = gauge_row(g["observed"], masks, predictions, hnse, float(g["low"]), float(g["high"]))
        detail[gauge] = g, predictions, ensemble
    names = dict(zip(selected["station_code"], selected["name"]))
    areas = dict(zip(selected["station_code"], selected["area_km2"].round(1)))
    return metrics_table(selected["station_code"].tolist(), names, areas, rows, len(seeds)), detail


def write_run_metrics(cfg, folder, table, n_seeds):
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / cfg.run_name
    write_metrics(f"{stem}_metrics_seeds.xlsx", f"{stem}_metrics_ens.xlsx", table, n_seeds)


def is_reported(cfg, seed) -> bool:
    path = cfg.run_dir / "scores_by_seed.csv"
    return path.exists() and seed in set(pd.read_csv(path)["seed"])


def report_seed(cfg, selected, n_done, minutes):
    """After seed number `n_done`: rewrite the metrics, scores_by_seed.csv, and print the score line."""
    seed, table = cfg.seeds[n_done - 1], collect(cfg, selected, cfg.seeds[:n_done])[0]
    write_run_metrics(cfg, cfg.run_dir, table, n_done)
    row = {"run": cfg.run_name, "seed": seed, "gauges": int(table[f"test_nse_s{n_done}"].notna().sum()),
           "of": len(table)}
    for split in ("test", "train"):
        for m in ("nse", "mae", "pbias"):
            row[f"{split}_{m}"] = table[f"{split}_{m}_s{n_done}"].median()
    row["test_abs_pbias"] = table[f"test_pbias_s{n_done}"].abs().median()
    row["ens_seeds"], row["ens_test_nse"] = n_done, table["test_nse_ens"].median()
    row["ens_test_mae"], row["ens_test_pbias"] = table["test_mae_ens"].median(), table["test_pbias_ens"].median()
    row["minutes"], row["finished"] = round(minutes, 1), time.strftime("%Y-%m-%d %H:%M")
    path = cfg.run_dir / "scores_by_seed.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    old = old[old["seed"] != seed] if len(old) else old
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).sort_values("seed").to_csv(path, index=False)
    print(f"SEED DONE | {cfg.run_name} | seed {seed} ({n_done}/{len(cfg.seeds)}) | {row['gauges']}/{row['of']} gauges | "
          f"test median NSE {row['test_nse']:.3f}, MAE {row['test_mae']:.1f}, PBIAS {row['test_pbias']:+.1f} % | "
          f"ensemble of {n_done}: NSE {row['ens_test_nse']:.3f} | train NSE {row['train_nse']:.3f} | "
          f"{minutes:.0f} min", flush=True)


def finish(cfg, selected):
    """Final metrics (all seeds, and seeds 1-3), the test predictions table and the plots."""
    from model.eval_report import plot_test_hydrograph, save_figure
    from model.local import plot_model
    n_seeds = len(cfg.seeds)
    table, detail = collect(cfg, selected, cfg.seeds)
    write_run_metrics(cfg, cfg.run_dir, table, n_seeds)
    if n_seeds > len(MATCHED_SEEDS):
        assert cfg.seeds[:len(MATCHED_SEEDS)] == MATCHED_SEEDS, cfg.seeds
        folder = cfg.run_dir / "seeds1-3"
        write_run_metrics(cfg, folder, collect(cfg, selected, MATCHED_SEEDS)[0], len(MATCHED_SEEDS))
        config = json.loads((cfg.run_dir / "training_config.json").read_text(encoding="utf-8"))
        write_config(folder, {**config, "seeds": list(MATCHED_SEEDS)})

    frames, hydrographs = [], cfg.run_dir / "plots" / "hydrographs"
    info = selected.set_index("station_code")
    for gauge, (g, predictions, ensemble) in detail.items():
        days = np.flatnonzero(g["test_days"])
        dates, observed = pd.DatetimeIndex(g["dates"][days]), np.where(g["has_observation"], g["observed"], np.nan)[days]
        frame = pd.DataFrame({"date": dates, "Gauge_ID": gauge, "scored": g["test"][days], "observed_cms": observed})
        for i, predicted in predictions.items():
            frame[f"pred_s{cfg.seeds[i - 1]}"] = predicted[days]
        frame["pred_ens"] = ensemble[days]
        frames.append(frame)
        seeds = np.stack(list(predictions.values()))[:, days]
        nse = table.set_index("Gauge_ID").loc[gauge, "test_nse_ens"]
        title = (f"{cfg.run_name}  {gauge}  {info.loc[gauge, 'name']}  ·  {info.loc[gauge, 'area_km2']:,.0f} km²  ·  "
                 f"TEST  NSE {nse:.2f}")
        save_figure(lambda d=dates, o=observed, e=ensemble[days], s=seeds, r=g["rain"][days], t=title:
                    plot_test_hydrograph(d, o, e, s.min(0), s.max(0), r, t), hydrographs / f"{gauge}_test.png")
    pd.concat(frames, ignore_index=True).to_parquet(cfg.run_dir / f"{cfg.run_name}_predictions.parquet", index=False)
    plot_model(cfg, cfg.run_name, table, dict(zip(selected["station_code"], selected["name"])))


# ----------------------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------------------

def write_config(folder, settings):
    partial = Path(folder) / "training_config.json.partial"
    partial.write_text(json.dumps(settings, indent=2, default=str), encoding="utf-8")
    os.replace(partial, Path(folder) / "training_config.json")


def run_settings(cfg, gauge_ids):
    import torch

    from model.training import DEVICE
    base = cfg.gauge_config(cfg.models[0], "", cfg.seeds[0])
    settings = {**asdict(cfg), "gauges": gauge_ids, "dynamic_inputs": base.dynamic_feature_names,
                "static_inputs": base.static_features, "lr_schedule": base.lr_schedule,
                "initial_forget_bias": base.initial_forget_bias, "gradient_clip_norm": base.gradient_clip_norm,
                "outlier_action": base.outlier_action, "torch": torch.__version__, "device": str(DEVICE)}
    return json.loads(json.dumps(settings, default=str))


def check_same_settings(cfg, settings):
    """Refuse to add to results that were trained with other settings."""
    path = cfg.run_dir / "training_config.json"
    if not path.exists():
        return
    old = json.loads(path.read_text(encoding="utf-8"))
    changed = [k for k in settings if k not in VOLATILE and old.get(k) != settings[k]]
    if changed:
        raise SystemExit(f"{cfg.run_dir} holds results of other settings ({changed}): move the folder away first")


def initial_model(cfg, inputs, data, target, base):
    import torch

    from model.ealstm import kratzert_init
    from model.model import build_model
    model = build_model(inputs, data, target, base)
    if cfg.init != "kratzert":
        return model
    model = kratzert_init(model)
    with torch.no_grad():                    # DiscretizedLSTM skips a bias of 0 and would leave random values near 0
        model.encoder.bias_hh_l0[base.hidden_size:2 * base.hidden_size] = base.initial_forget_bias
    return model


def train_gauge_seed(cfg, gauge, seed, budget):
    """Train one model and save its train- and test-day predictions."""
    from model.data import load_gauge_data
    from model.features import make_tensors
    from model.local import best_epoch, scored_days, seed_everything
    from model.outliers import treat_outliers
    from model.target import build_target
    from model.training import fit_fixed_epochs, free_gpu_memory, plan_chunk_days, predict

    start = time.time()
    base = cfg.gauge_config(cfg.models[0], gauge, seed)
    data, _ = treat_outliers(load_gauge_data(base), base)
    target = build_target(data, base)
    inputs = make_tensors(data, target, base)
    # the chunk size comes from a throwaway model; the seed is set again below, so the probe changes no result
    chunk_days = plan_chunk_days(initial_model(cfg, inputs, data, target, base), inputs, base, budget)
    free_gpu_memory()
    seed_everything(seed)
    model = initial_model(cfg, inputs, data, target, base)
    model, history = fit_fixed_epochs(model, inputs, target, base, cfg.epochs, chunk_days=chunk_days,
                                      budget_bytes=budget)
    days = scored_days(data, base)
    predicted = predict(model, inputs, days)[0]
    if not np.isfinite(predicted[days]).all():
        raise FloatingPointError("the trained model predicts NaN or infinite discharge")
    if not gauge_path(cfg, gauge).exists():
        low, high = flow_thresholds(target.observed_cms, target.split_masks["train"], base.low_flow_percentile,
                                    base.high_flow_percentile)
        test_days = np.zeros(data.n_days, bool)
        test_days[days[data.split_of_day[days] == "test"]] = True
        save_npz(gauge_path(cfg, gauge), dates=data.dates.values.astype("datetime64[D]"),
                 observed=target.observed_cms, has_observation=target.has_observation,
                 train=target.split_masks["train"], test=target.split_masks["test"], test_days=test_days,
                 rain=data.catchment_rain_mm, low=low, high=high, n_units=data.n_units,
                 static_names=np.array(data.static_names, dtype=str),
                 dynamic_names=np.array(inputs.dynamic_names, dtype=str))
    save_npz(prediction_path(cfg, gauge, seed), predicted=predicted, hnse=best_epoch(history) or 0,
             seconds=time.time() - start, chunk_days=int(history["chunk_days"].min()),
             history=history[["epoch", "train_mae", "train_nse", "lr"]].to_numpy(float))


def log_error(cfg, gauge, seed, error):
    path = cfg.run_dir / "errors.csv"
    row = pd.DataFrame([{"time": time.strftime("%Y-%m-%d %H:%M:%S"), "Gauge_ID": gauge, "seed": seed,
                         "error": repr(error)}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"FAILED {gauge} seed {seed}: {error!r}", flush=True)


def is_dead_gpu(error) -> bool:
    """A CUDA error other than out-of-memory: this process cannot use the GPU any more and must be restarted."""
    import torch
    if isinstance(error, torch.OutOfMemoryError):
        return False
    text = str(error)
    return isinstance(error, RuntimeError) and any(s in text for s in ("CUDA error", "cuDNN error", "device-side"))


def train(cfg, n_seeds=None) -> int:
    """Train what is missing of the first `n_seeds` seeds (default: all), then, with the last seed, write the results."""
    from model.local import select_gauges, wait_for_ram
    from model.training import free_gpu_memory, limit_gpu_memory
    try:
        with file_lock(cfg.run_dir / "run.lock"):
            selected = select_gauges(cfg)
            gauge_ids = selected["station_code"].tolist()
            settings = run_settings(cfg, gauge_ids)
            check_same_settings(cfg, settings)
            write_config(cfg.run_dir, settings)
            budget = limit_gpu_memory(cfg.gpu_reserve_gb, cfg.gpu_max_gb)
            seeds = cfg.seeds[:n_seeds]
            total = len(gauge_ids) * len(seeds)
            print(f"{cfg.run_name}, seeds {list(seeds)}: {sum(is_done(cfg, g, s) for g in gauge_ids for s in seeds)} of "
                  f"{total} models already trained", flush=True)
            for attempt in (1, 2):
                for n, seed in enumerate(seeds, 1):
                    start, missing = time.time(), [g for g in gauge_ids if not is_done(cfg, g, seed)]
                    for gauge in missing:
                        print(f"\n=== {cfg.run_name} | seed {seed} | gauge {gauge_ids.index(gauge) + 1}/"
                              f"{len(gauge_ids)}: {gauge}" + (" | second attempt" if attempt == 2 else "") + " ===")
                        wait_for_ram(cfg.ram_reserve_gb)
                        try:
                            train_gauge_seed(cfg, gauge, seed, budget)
                        except Exception as error:
                            log_error(cfg, gauge, seed, error)
                            if is_dead_gpu(error):
                                raise
                        free_gpu_memory()
                        done = sum(is_done(cfg, g, s) for g in gauge_ids for s in seeds)
                        print(f"PROGRESS {done}/{total}", flush=True)
                    if (missing or not is_reported(cfg, seed)) and any(is_done(cfg, g, seed) for g in gauge_ids):
                        minutes = sum(float(p["seconds"]) for g in gauge_ids
                                      if (p := read_npz(prediction_path(cfg, g, seed)))) / 60
                        report_seed(cfg, selected, n, minutes)
                    print(f"seed {seed}: {(time.time() - start) / 60:.1f} min in this pass", flush=True)
            missing = [(g, s) for s in seeds for g in gauge_ids if not is_done(cfg, g, s)]
            if len(seeds) == len(cfg.seeds):
                finish(cfg, selected)
            print(f"RUN DONE | {cfg.run_name}, seeds {list(seeds)} | {total - len(missing)} of {total} models"
                  + (f" | missing: {missing}" if missing else "") + f" -> {cfg.run_dir}", flush=True)
            return INCOMPLETE if missing else DONE
    except AlreadyRunning as error:
        print(error, flush=True)
        return LOCKED
