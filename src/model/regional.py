"""Stage 1 of the regional LSTM: one pretrained LLSTM shared by every selected gauge of a basin.

Same setup as the basin runners (selection, train / test splits with no validation set, constant learning rate,
exactly `epochs` epochs, final epoch kept, batch 256). Two input variants (`--inputs`), each in its own folder:

    lags (default)  basin_runner_lags: ONE step per target day d     -> models/regional/      LLSTM-regional_*
                    P(d), P(d-1) .. P(d-364), tavg(d), pet(d)  (367 features)
    seq             basin_runner: a 365-day SEQUENCE per target day d -> models/regional_seq/  LLSTM-regional-seq_*
                    prcp, tavg, pet of days d-365 .. d-1  (3 features per step; no same-day forcing)

Whichever variant runs second also writes the comparison (comparison_lags_vs_seq.csv,
plots/compare_lags_vs_seq.png, the other variant's curve in plots/test_cdf.png) in its own folder.

What is regional: the gauges are stacked as the G nodes of one `DiscretizedLSTM` (one shared set of weights, no
statics). With gauge_aggregation="area_weighted" and the sum of the areas as the "catchment", node g's factor is
A_g / 86.4, so its contribution is gauge g's discharge in m3/s (the gauge sum is not used). A minibatch is 256
(gauge, day) pairs drawn from every observed training pair of every gauge, and the dynamic StandardScaler is fitted
over all gauges' training days.

Loss (`loss`):
    nse_star (default)  mean of w_g (q_hat - q)^2 on specific discharge q = Q / (A_g / 86.4) in mm/day,
                        w_g = 1 / (std_g + 0.1)^2 from gauge g's training days (Kratzert et al. 2019): every gauge
                        weighs the same whatever its size
    mae                 mean |Q_hat - Q| in m3/s, the lags runner's loss (big gauges dominate)

Evaluation: the test years are run once, after training, with the final weights; they are never used for any
choice (no checkpoint, no early stop). Every reported metric is a TEST-period metric: NSE, KGE, MAE, RMSE, PBIAS
per gauge, per seed and for the seed-ensemble mean (the test record is not outlier-treated). Training is
monitored only through the per-epoch history.

Outputs, overwritten by each run, in outputs/<basin_id>_<name>/models/regional/ (lags; for seq the folder is
regional_seq/ and the prefix LLSTM-regional-seq):
    LLSTM-regional_test_metrics.xlsx    sheet test_metrics: Gauge_ID, name, area, n_test_obs, then
                                        <metric>_s<i> per seed and <metric>_ens; sheet summary: median / mean /
                                        quartiles over gauges; sheet errors
    LLSTM-regional_S<seed>_final.pt     final-epoch weights: the stage-2 starting point
    LLSTM-regional_S<seed>_history.csv  per-epoch loss and median / mean training NSE over gauges
    LLSTM-regional_config.json          gauges, areas, loss weights, dynamic scaler, input names, Config
    LLSTM-regional_predictions.parquet  test days: date, Gauge_ID, observed, predicted per seed and the ensemble
    plots/                              training curve, test NSE per gauge, CDF of test NSE / KGE, test NSE vs
                                        area, test NSE map, test hydrographs per gauge and an overview grid

Stage 2: `_final.pt` loads into a single-gauge LLSTM with `load_state_dict(state, strict=False)` after dropping the
`to_cms` buffer ([G, 1] here). Scale its inputs with the saved regional scaler, not a refit one.

    python -m model.regional --basin 04 --phase all --inputs lags --seeds 1 2 3 4 5
    python -m model.regional --basin 04 --phase all --inputs seq  --seeds 1 2 3 4 5
    python -m model.regional --basin 06 --phase all --inputs seq --epochs 2 --seeds 1      # smoke test
"""
import argparse
import os
import re
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .basin_runner import (
    SELECTED_FILE,
    BasinRunConfig,
    parse_args,
    remove_stale,
    seed_everything,
    select_gauges,
    write_json,
)
from .basin_runner_lags import LagRunConfig
from .data import load_gauge_data
from .features import make_tensors
from .metrics import score
from .model import DiscretizedLSTM
from .outliers import treat_outliers
from .settings import Config
from .target import build_target
from .training import DEVICE, predict

INPUT_VARIANTS = {"lags": ("LLSTM-regional", "regional"),             # inputs -> (file prefix, folder)
                  "seq": ("LLSTM-regional-seq", "regional_seq")}
MODEL_NAME = INPUT_VARIANTS["lags"][0]
LOSS_NAMES = ("nse_star", "mae")
METRICS = ("NSE", "KGE", "MAE", "RMSE", "PBIAS_pct")      # metrics.score, test period
NSE_STAR_EPS = 0.1                  # mm/day, Kratzert et al. (2019)
PLOT_DPI = 150


@dataclass
class RegionRunConfig(LagRunConfig):
    models: tuple = ("LLSTM",)          # the regional model is lumped: one node per gauge watershed
    loss: str = "nse_star"              # "nse_star" | "mae"
    inputs: str = "lags"                # "lags": basin_runner_lags inputs | "seq": basin_runner's 365-day sequence

    def __post_init__(self):
        super().__post_init__()
        assert self.models == ("LLSTM",), "the regional model is LLSTM only"
        assert self.loss in LOSS_NAMES, f"loss must be one of {LOSS_NAMES}, got {self.loss!r}"
        assert self.inputs in INPUT_VARIANTS, f"inputs must be one of {list(INPUT_VARIANTS)}, got {self.inputs!r}"

    @property
    def model_label(self) -> str:
        return INPUT_VARIANTS[self.inputs][0]

    @property
    def run_dir(self) -> Path:
        return self.basin_dir / "models" / INPUT_VARIANTS[self.inputs][1]

    def results_path(self, model_name="LLSTM") -> Path:
        return self.run_dir / f"{self.model_label}_test_metrics.xlsx"

    def gauge_config(self, model_name, station_code, seed) -> Config:
        """seq: exactly basin_runner's gauge Config (365-day window, d-365 .. d-1, no lags);
        lags: basin_runner_lags' (one step, P(d) .. P(d-364), tavg(d), pet(d))."""
        parent = BasinRunConfig if self.inputs == "seq" else LagRunConfig
        return replace(parent.gauge_config(self, model_name, station_code, seed), model_name=self.model_label)

    def stem(self, seed=None) -> Path:
        return self.run_dir / (self.model_label if seed is None else f"{self.model_label}_S{seed}")

    def other_variant(self) -> "RegionRunConfig":
        return replace(self, inputs="seq" if self.inputs == "lags" else "lags")


# ----------------------------------------------------------------------------------------------------------
# the region: every gauge as one node
# ----------------------------------------------------------------------------------------------------------

@dataclass
class RegionData:
    """The gauges of a region stacked as nodes; carries the fields `make_tensors` and the model read."""
    basin_dir: Path
    unit_ids: list                      # station codes, one per node
    gauge_names: list
    dates: pd.DatetimeIndex
    split_of_day: np.ndarray            # [T], identical for every gauge
    dynamic_raw: np.ndarray             # [G, T, 3] forcing
    static: np.ndarray                  # [G, 0]: no statics
    static_names: list
    unit_area_km2: np.ndarray           # [G]
    catchment_area_km2: float           # sum of the areas: makes node g's to_cms = A_g / 86.4
    record_cms: np.ndarray              # [G, T] discharge as recorded (before outlier treatment), for plots
    catchment_rain_mm: np.ndarray       # [G, T]

    @property
    def n_units(self):
        return len(self.unit_ids)

    @property
    def n_days(self):
        return len(self.dates)


@dataclass
class RegionTarget:
    observed_cms: np.ndarray            # [G, T] after outlier treatment, NaN where not observed
    has_observation: np.ndarray         # [G, T] bool
    split_masks: dict                   # name -> [G, T] bool: observed, in that split, past the warm-up


def load_region(run_cfg: RegionRunConfig, gauge_ids):
    """Load every gauge as the lags runner does (outliers from its own training days); stack them.
    -> (RegionData, RegionTarget, errors). A gauge that fails is logged in `errors` and left out."""
    loaded, errors = [], []
    for g, code in enumerate(gauge_ids, 1):
        print(f"\n--- gauge {g}/{len(gauge_ids)}: {code}")
        cfg = run_cfg.gauge_config("LLSTM", code, run_cfg.seeds[0])
        try:
            data = load_gauge_data(cfg)
            treated, _ = treat_outliers(data, cfg)
            target = build_target(treated, cfg)
        except Exception as error:  # log the gauge, go on
            print(f"SKIP {code}: {error!r}")
            errors.append({"Gauge_ID": code, "seed": None, "error": repr(error)})
            continue
        if loaded:
            assert data.dates.equals(loaded[0][0].dates), f"{code}: dates differ from the other gauges"
            assert (data.split_of_day == loaded[0][0].split_of_day).all(), f"{code}: splits differ"
        loaded.append((data, target))
    assert loaded, "no gauge could be loaded"

    first = loaded[0][0]
    areas = np.array([d.catchment_area_km2 for d, _ in loaded])
    region = RegionData(
        basin_dir=first.basin_dir, unit_ids=[d.station_code for d, _ in loaded],
        gauge_names=[d.gauge_name for d, _ in loaded], dates=first.dates, split_of_day=first.split_of_day,
        dynamic_raw=np.concatenate([d.dynamic_raw for d, _ in loaded]),             # each [1, T, F]
        static=np.zeros((len(loaded), 0), "float32"), static_names=[],
        unit_area_km2=areas, catchment_area_km2=float(areas.sum()),
        record_cms=np.stack([d.raw_observed_cms for d, _ in loaded]),
        catchment_rain_mm=np.stack([d.catchment_rain_mm for d, _ in loaded]))
    target = RegionTarget(
        observed_cms=np.stack([t.observed_cms for _, t in loaded]),
        has_observation=np.stack([t.has_observation for _, t in loaded]),
        split_masks={name: np.stack([t.split_masks[name] for _, t in loaded]) for name in loaded[0][1].split_masks})
    print(f"\nregion: {region.n_units} gauges x {region.n_days} days, "
          f"{int(target.split_masks['train'].sum()):,} observed training (gauge, day) pairs")
    return region, target, errors


# ----------------------------------------------------------------------------------------------------------
# model, loss, training
# ----------------------------------------------------------------------------------------------------------

def specific_yield_mm(cms, to_cms):
    """m3/s -> mm/day over each gauge's area; `to_cms` broadcasts over the leading gauge axis."""
    return cms / to_cms


def nse_star_weights(target, to_cms):
    """[G] w_g = 1 / (std_g + 0.1)^2, std_g of gauge g's training specific discharge (mm/day)."""
    weights = []
    for g, mask in enumerate(target.split_masks["train"]):
        std = float(np.std(target.observed_cms[g, mask] / to_cms[g]))
        weights.append(1.0 / (std + NSE_STAR_EPS) ** 2)
    return np.array(weights, dtype="float32")


def region_loss(name, predicted_mm, observed_mm, to_cms, weights):
    """Loss over a batch of (gauge, day) pairs; every tensor is [B] (already gathered per pair)."""
    if name == "nse_star":
        return (weights * (predicted_mm - observed_mm) ** 2).mean()
    return ((predicted_mm - observed_mm) * to_cms).abs().mean()            # mae in m3/s


def build_region_model(inputs, data, target, cfg):
    """`model.build_model` for a region: same architecture; the output starts at the mean specific yield
    over the gauges (mm/day), not at one gauge's mean flow."""
    assert cfg.gauge_aggregation == "area_weighted", "the regional model needs gauge_aggregation='area_weighted'"
    model = DiscretizedLSTM(
        n_dynamic=inputs.dynamic_tensor.shape[-1], n_static=inputs.static_tensor.shape[-1],
        hidden_size=cfg.hidden_size, head_sizes=cfg.head_sizes, dropout=cfg.dropout,
        gauge_aggregation=cfg.gauge_aggregation, initial_forget_bias=cfg.initial_forget_bias,
        output_activation=cfg.output_activation,
        unit_area_km2=data.unit_area_km2, catchment_area_km2=data.catchment_area_km2)
    to_cms = model.to_cms.squeeze(-1).numpy()
    per_gauge = [np.mean(target.observed_cms[g, m]) / to_cms[g] for g, m in enumerate(target.split_masks["train"])]
    mean_yield = float(np.mean(per_gauge))
    with torch.no_grad():
        if cfg.output_activation == "exp":
            bias = np.log(mean_yield)
        else:
            bias = mean_yield + np.log(-np.expm1(-mean_yield))
        model.contribution_head[-1].bias.fill_(float(bias))
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters | output starts at {mean_yield:.2f} mm/day")
    return model


def pair_windows(dynamic, static, gauges, days, seq_length, include_target_day):
    """dynamic [G, T, F], static [G, Fs], pairs (gauges [B], days [B]) -> inputs [B, L, F + Fs]."""
    offsets = torch.arange(-seq_length, 0, device=dynamic.device) + int(include_target_day)
    x = dynamic[gauges[:, None], days[:, None] + offsets]                             # [B, L, F]
    s = static[gauges][:, None, :].expand(-1, x.shape[1], -1)
    return torch.cat([x, s], dim=-1)


def gauge_metrics(predicted, target, split) -> pd.DataFrame:
    """One row per gauge: n_obs and NSE, KGE, MAE, RMSE, PBIAS_pct on its observed days of `split`.
    All NaN where a gauge has fewer than 2 observed days or a constant record there."""
    rows = []
    for g, mask in enumerate(target.split_masks[split]):
        observed, simulated = target.observed_cms[g, mask], predicted[g, mask]
        if mask.sum() >= 2 and observed.std() > 0:
            row = {k: float(v) for k, v in score(observed, simulated).items()}
        else:
            row = dict.fromkeys(METRICS, np.nan)
        rows.append({"n_obs": int(mask.sum()), **row})
    return pd.DataFrame(rows, columns=["n_obs", *METRICS])


def fit_region(model, inputs, target, cfg, epochs, weights, loss_name):
    """Train for exactly `epochs` epochs on every observed training (gauge, day) pair; keep the final epoch.
    Each epoch logs the training NSE over gauges (monitoring only); the test split is never run here.
    -> (model, history DataFrame)."""
    train_mask = target.split_masks["train"]
    test_mask = target.split_masks.get("test")
    assert test_mask is None or not (train_mask & test_mask).any(), "training days overlap the test split"
    eval_days = np.flatnonzero(train_mask.any(0))
    model.to(DEVICE)
    dynamic, static = inputs.dynamic_tensor.to(DEVICE), inputs.static_tensor.to(DEVICE)
    to_cms = model.to_cms.squeeze(-1)                                                  # [G]
    observed_mm = specific_yield_mm(inputs.target_tensor.to(DEVICE), to_cms[:, None])  # [G, T]
    weight = torch.as_tensor(weights, device=DEVICE)
    pairs = torch.from_numpy(np.argwhere(train_mask)).to(DEVICE)                     # [P, 2] (gauge, day)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    history, start_time = [], time.time()
    print(f"{len(pairs):,} training pairs, {epochs} epochs, batch {cfg.batch_size} "
          f"(~{int(np.ceil(len(pairs) / cfg.batch_size))} steps/epoch), loss {loss_name}, device {DEVICE}")
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in pairs[torch.randperm(len(pairs), device=DEVICE)].split(cfg.batch_size):
            g, d = batch[:, 0], batch[:, 1]
            x = pair_windows(dynamic, static, g, d, cfg.seq_length, cfg.include_target_day)
            loss = region_loss(loss_name, model.unit_yield(x), observed_mm[g, d], to_cms[g], weight[g])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            losses.append(loss.item())

        _, predicted = predict(model, inputs, eval_days)                                # [G, T], train days only
        train_scores = gauge_metrics(predicted, target, "train")
        gauge_nse, gauge_mae = train_scores["NSE"].to_numpy(), train_scores["MAE"].to_numpy()
        history.append({"epoch": epoch, "loss": float(np.mean(losses)),
                        "median_train_nse": float(np.nanmedian(gauge_nse)),
                        "mean_train_nse": float(np.nanmean(gauge_nse)),
                        "median_train_mae": float(np.nanmedian(gauge_mae)),
                        "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - start_time, 1)})
        print(f"  epoch {epoch:3d} | loss {history[-1]['loss']:8.4f} | train NSE median "
              f"{history[-1]['median_train_nse']:6.3f}, mean {history[-1]['mean_train_nse']:6.3f} | "
              f"{time.time() - start_time:5.0f}s")
    return model, pd.DataFrame(history)


# ----------------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------------

METRIC_COLUMN = re.compile(r"_(s\d+|ens)$")


def results_table(gauge_ids, names, areas, n_obs, per_seed, n_seeds, ensemble=None) -> pd.DataFrame:
    """One row per selected gauge: Gauge_ID, name, area_km2, n_test_obs, then for each metric <metric>_s1 ..
    <metric>_s<n_seeds> and <metric>_ens. `per_seed` maps seed position (1-based) -> gauge_metrics indexed by
    Gauge_ID; `ensemble` likewise. A skipped gauge or failed seed stays NaN."""
    table = pd.DataFrame({"Gauge_ID": gauge_ids})
    table["name"] = table["Gauge_ID"].map(names)
    table["area_km2"] = table["Gauge_ID"].map(areas)
    table["n_test_obs"] = table["Gauge_ID"].map(n_obs).astype("Int64")
    for metric in METRICS:
        for i in range(1, n_seeds + 1):
            scores = per_seed.get(i)
            table[f"{metric}_s{i}"] = table["Gauge_ID"].map(scores[metric]) if scores is not None else np.nan
        if ensemble is not None:
            table[f"{metric}_ens"] = table["Gauge_ID"].map(ensemble[metric])
    return table


def summary_table(table) -> pd.DataFrame:
    """Median, mean, quartiles and range over gauges of every <metric>_s<i> / <metric>_ens column."""
    rows = []
    for column in [c for c in table.columns if METRIC_COLUMN.search(c)]:
        values = table[column].dropna()
        rows.append({"column": column, "n_gauges": len(values), "median": values.median(), "mean": values.mean(),
                     "q25": values.quantile(0.25), "q75": values.quantile(0.75),
                     "min": values.min(), "max": values.max()})
    return pd.DataFrame(rows).round(3)


def write_workbook(path, sheets):
    """Write {sheet: DataFrame} to a temporary file, then move it over `path` (a crash never leaves half a file)."""
    path = Path(path)
    partial = path.with_name(path.stem + ".partial.xlsx")
    with pd.ExcelWriter(partial, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    os.replace(partial, path)


def train_region(run_cfg: RegionRunConfig) -> pd.DataFrame:
    """Load the region once; per seed train, then run the test years once with the final weights.
    Writes weights, test metrics, test predictions and plots."""
    selected_path = run_cfg.run_dir / SELECTED_FILE
    if not selected_path.exists():
        raise SystemExit(f"{selected_path} not found: run --phase select first")
    gauge_ids = pd.read_csv(selected_path, dtype={"station_code": str})["station_code"].tolist()
    remove_stale(run_cfg.results_path())
    write_json(run_cfg.run_dir / "training_config.json",
               {**{f.name: getattr(run_cfg, f.name) for f in fields(run_cfg)}, "gauges": gauge_ids,
                "torch": torch.__version__, "device": str(DEVICE)})

    data, target, errors = load_region(run_cfg, gauge_ids)
    cfg = replace(run_cfg.gauge_config("LLSTM", data.unit_ids[0], run_cfg.seeds[0]), station_code="regional")
    inputs = make_tensors(data, target, cfg)
    to_cms = data.unit_area_km2 / 86.4
    weights = nse_star_weights(target, to_cms)
    test_days = np.flatnonzero((data.split_of_day == "test") & (np.arange(data.n_days) >= cfg.warmup_days))
    write_json(f"{run_cfg.stem()}_config.json", {
        "model_name": run_cfg.model_label, "inputs": run_cfg.inputs, "basin": run_cfg.basin,
        "loss": run_cfg.loss, "epochs": run_cfg.epochs, "seq_length": cfg.seq_length,
        "include_target_day": cfg.include_target_day,
        "seeds": list(run_cfg.seeds), "gauges": data.unit_ids, "gauge_names": data.gauge_names,
        "area_km2": data.unit_area_km2.tolist(), "nse_star_weights": weights.tolist(),
        "n_train_pairs": int(target.split_masks["train"].sum()),
        "n_test_obs": dict(zip(data.unit_ids, target.split_masks["test"].sum(1).tolist())),
        "dynamic_inputs": inputs.dynamic_names,
        "dynamic_scaler": {"mean": inputs.dynamic_scaler.mean_.tolist(),
                           "scale": inputs.dynamic_scaler.scale_.tolist()},
        "skipped_gauges": errors,
        "note": "final-epoch weights; no validation set; the test split is run once after training, for metrics "
                "only. Stage 2: drop the to_cms buffer, load into a 1-node LLSTM, scale inputs with dynamic_scaler.",
        "config": vars(cfg)})

    names = dict(zip(data.unit_ids, data.gauge_names))
    areas = dict(zip(data.unit_ids, data.unit_area_km2.round(1)))
    n_obs = dict(zip(data.unit_ids, target.split_masks["test"].sum(1)))
    n_seeds = len(run_cfg.seeds)

    def test_metrics(predicted):
        return gauge_metrics(predicted, target, "test").set_index(pd.Index(data.unit_ids, name="Gauge_ID"))

    def sheets(table):
        out = {"test_metrics": table, "summary": summary_table(table)}
        if errors:
            out["errors"] = pd.DataFrame(errors)
        return out

    per_seed, predictions, histories = {}, {}, {}
    print(f"\ntraining {run_cfg.model_label} (inputs {run_cfg.inputs}: seq_length {cfg.seq_length}, "
          f"{len(inputs.dynamic_names)} inputs per step) on {data.n_units} gauges x seeds {list(run_cfg.seeds)}, "
          f"{run_cfg.epochs} "
          f"epochs, train {run_cfg.train_period}; test {run_cfg.test_period} run once after training, device {DEVICE}")
    for i, seed in enumerate(run_cfg.seeds, 1):
        print(f"\n=== seed {seed} (s{i}) ===")
        try:
            seed_everything(seed)
            model = build_region_model(inputs, data, target, replace(cfg, random_seed=seed))
            model, history = fit_region(model, inputs, target, cfg, run_cfg.epochs, weights, run_cfg.loss)
        except Exception as error:
            print(f"FAILED seed {seed}: {error!r}")
            errors.append({"Gauge_ID": None, "seed": seed, "error": repr(error)})
            continue
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, f"{run_cfg.stem(seed)}_final.pt")
        history.to_csv(f"{run_cfg.stem(seed)}_history.csv", index=False)
        histories[seed] = history
        _, predictions[seed] = predict(model, inputs, test_days)                     # the only test run
        per_seed[i] = test_metrics(predictions[seed])
        print(f"seed {seed}: TEST NSE median {per_seed[i]['NSE'].median():.3f}, "
              f"KGE median {per_seed[i]['KGE'].median():.3f}")
        write_workbook(run_cfg.results_path(),                                        # after every seed
                       sheets(results_table(gauge_ids, names, areas, n_obs, per_seed, n_seeds)))

    if not predictions:
        raise SystemExit("every seed failed; see the messages above")
    ensemble = np.mean(list(predictions.values()), axis=0)                          # [G, T]
    ensemble_metrics = test_metrics(ensemble)
    table = results_table(gauge_ids, names, areas, n_obs, per_seed, n_seeds, ensemble_metrics)
    write_workbook(run_cfg.results_path(), sheets(table))
    write_predictions(run_cfg, data, target, predictions, ensemble, test_days)
    other = other_variant_table(run_cfg)
    write_plots(run_cfg, data, table, histories, ensemble, ensemble_metrics["NSE"].to_numpy(), test_days, other)
    if other is not None:
        comparison_table(run_cfg, table, other).to_csv(run_cfg.run_dir / "comparison_lags_vs_seq.csv", index=False)
    print(f"\nwrote {run_cfg.results_path()} ({data.n_units} gauges, {len(errors)} errors)")
    print("TEST, seed ensemble, median over gauges: "
          + ", ".join(f"{m} {ensemble_metrics[m].median():.3f}" for m in METRICS))
    return table


def other_variant_table(run_cfg):
    """The other input variant's test_metrics sheet (lags <-> seq) of this basin, or None if it has not run."""
    path = run_cfg.other_variant().results_path()
    if not path.exists():
        return None
    return pd.read_excel(path, sheet_name="test_metrics", dtype={"Gauge_ID": str})


def comparison_table(run_cfg, table, other) -> pd.DataFrame:
    """Per gauge in both runs: ensemble test NSE, KGE, PBIAS of lags and seq, and seq - lags."""
    columns = ["Gauge_ID", "NSE_ens", "KGE_ens", "PBIAS_pct_ens"]
    lags, seq = (table, other) if run_cfg.inputs == "lags" else (other, table)
    both = lags[["Gauge_ID", "name", "area_km2", *columns[1:]]].merge(
        seq[columns], on="Gauge_ID", suffixes=("_lags", "_seq"))
    for metric in ("NSE", "KGE", "PBIAS_pct"):
        both[f"{metric}_seq_minus_lags"] = both[f"{metric}_ens_seq"] - both[f"{metric}_ens_lags"]
    return both.round(3)


def write_predictions(run_cfg, data, target, predictions, ensemble, days):
    """Long table over the test days: date, Gauge_ID, scored, observed, pred_s<seed>, pred_ens."""
    frames = []
    for g, code in enumerate(data.unit_ids):
        frame = pd.DataFrame({"date": data.dates[days], "Gauge_ID": code,
                              "scored": target.split_masks["test"][g, days],
                              "observed_cms": data.record_cms[g, days]})
        for seed, predicted in predictions.items():
            frame[f"pred_s{seed}"] = predicted[g, days]
        frame["pred_ens"] = ensemble[g, days]
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_parquet(f"{run_cfg.stem()}_predictions.parquet", index=False)


# ----------------------------------------------------------------------------------------------------------
# plots (each returns a figure; write_plots saves and closes them)
# ----------------------------------------------------------------------------------------------------------

def plot_training_curves(histories):
    import matplotlib.pyplot as plt
    fig, (ax_loss, ax_nse) = plt.subplots(1, 2, figsize=(11, 4))
    for seed, history in histories.items():
        ax_loss.plot(history["epoch"], history["loss"], lw=1.5, label=f"seed {seed}")
        ax_nse.plot(history["epoch"], history["median_train_nse"], lw=1.5, label=f"seed {seed}")
    ax_loss.set(xlabel="epoch", ylabel="training loss", title="Loss (mean over steps)")
    ax_nse.set(xlabel="epoch", ylabel="NSE", title="Median training NSE over gauges")
    for ax in (ax_loss, ax_nse):
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    ax_nse.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def seed_columns(table, metric):
    return [c for c in table.columns if re.fullmatch(rf"{metric}_s\d+", c)]


def plot_test_metrics_per_gauge(table, names):
    """Per gauge, sorted by ensemble test NSE: (a) NSE bars with per-seed dots and ensemble KGE, (b) PBIAS."""
    import matplotlib.pyplot as plt
    rows = table.dropna(subset=["NSE_ens"]).sort_values("NSE_ens")
    y = np.arange(len(rows))
    fig, (ax, ax_bias) = plt.subplots(1, 2, figsize=(12, 0.32 * len(rows) + 1.8), sharey=True,
                                      gridspec_kw={"width_ratios": [2, 1]})
    ax.barh(y, rows["NSE_ens"].clip(lower=-1), color=np.where(rows["NSE_ens"] >= 0.5, "#3977A8", "#C8553D"),
            alpha=0.8, label="NSE, seed ensemble")
    for column in seed_columns(rows, "NSE"):
        ax.scatter(rows[column].clip(lower=-1), y, s=10, color="black", zorder=3)
    ax.scatter([], [], s=10, color="black", label="NSE, single seeds")
    ax.scatter(rows["KGE_ens"].clip(lower=-1), y, s=22, marker="D", facecolor="none", edgecolor="#E59A42",
               zorder=4, label="KGE, seed ensemble")
    ax.set_yticks(y, [f"{c}  {names.get(c, '')}"[:40] for c in rows["Gauge_ID"]], fontsize=7)
    ax.axvline(0.5, color="grey", ls="--", lw=0.8)
    ax.set(xlabel="test NSE / KGE (clipped at -1)", title="Test NSE and KGE per gauge")
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    bias = rows["PBIAS_pct_ens"]
    ax_bias.barh(y, bias, color=np.where(bias < 0, "#C8553D", "#3977A8"), alpha=0.8)
    ax_bias.axvline(0, color="black", lw=0.8)
    ax_bias.set(xlabel="test PBIAS (%)  (< 0: volume under-predicted)", title="Test volume bias (ensemble)")
    for a in (ax, ax_bias):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_test_cdf(table, inputs, other=None):
    """CDF over gauges of test NSE and KGE (seed ensemble), and of the mean single-seed test NSE; with `other`,
    also the other input variant's ensemble test NSE."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    curves = [(f"{inputs}: NSE, seed ensemble", table["NSE_ens"], "-", "tab:blue"),
              (f"{inputs}: NSE, mean of single seeds", table[seed_columns(table, "NSE")].mean(axis=1), ":", "tab:blue"),
              (f"{inputs}: KGE, seed ensemble", table["KGE_ens"], "--", "tab:orange")]
    if other is not None:
        other_inputs = "seq" if inputs == "lags" else "lags"
        curves.append((f"{other_inputs}: NSE, seed ensemble", other["NSE_ens"], "-.", "tab:green"))
    for label, values, style, color in curves:
        x = np.sort(values.dropna().clip(lower=-1).to_numpy())
        if len(x):
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", lw=1.8, ls=style, color=color,
                    label=f"{label}: median {np.median(x):.2f} (n={len(x)})")
    ax.set(xlabel="test score (clipped at -1)", ylabel="fraction of gauges", xlim=(-0.2, 1),
           title="CDF of per-gauge test NSE / KGE")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_compare_variants(comparison):
    """Paired per-gauge ensemble test NSE and KGE: lags (x) vs seq (y), with a 1:1 line."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, metric in zip(axes, ("NSE", "KGE")):
        x, y = comparison[f"{metric}_ens_lags"].clip(lower=-1), comparison[f"{metric}_ens_seq"].clip(lower=-1)
        ok = x.notna() & y.notna()
        low = min(0.0, x[ok].min(), y[ok].min()) if ok.any() else 0.0
        ax.plot([low, 1], [low, 1], color="black", lw=1, ls="--")
        ax.scatter(x[ok], y[ok], s=30, color="#3977A8", zorder=3)
        for code, a, b in zip(comparison["Gauge_ID"][ok], x[ok], y[ok]):
            ax.annotate(code, (a, b), fontsize=6, xytext=(3, 2), textcoords="offset points")
        seq_wins = int((y[ok] > x[ok]).sum())
        ax.set(xlim=(low, 1), ylim=(low, 1), aspect="equal",
               xlabel=f"lags: test {metric} (ensemble)", ylabel=f"seq: test {metric} (ensemble)",
               title=f"{metric}: seq better on {seq_wins} of {int(ok.sum())} gauges  "
                     f"(median Δ {np.median(y[ok] - x[ok]) if ok.any() else np.nan:+.3f})")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Regional LLSTM, test period: 365-day sequence (seq) vs lagged rain (lags); "
                 "above the line = seq better")
    fig.tight_layout()
    return fig


def plot_nse_vs_area(table):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rows = table.dropna(subset=["NSE_ens"])
    ax.scatter(rows["area_km2"], rows["NSE_ens"].clip(lower=-1), s=30, color="#3977A8", label="NSE", zorder=3)
    ax.scatter(rows["area_km2"], rows["KGE_ens"].clip(lower=-1), s=22, marker="D", facecolor="none",
               edgecolor="#E59A42", label="KGE")
    for code, a, value in zip(rows["Gauge_ID"], rows["area_km2"], rows["NSE_ens"].clip(lower=-1)):
        ax.annotate(code, (a, value), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set(xscale="log", xlabel="catchment area (km², log)", ylabel="test score, seed ensemble (clipped at -1)",
           title="Test NSE / KGE against catchment area")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_nse_map(basin_dir, table):
    """Gauge watersheds coloured by ensemble test NSE; the largest drawn first so nested ones stay visible."""
    import geopandas as gpd
    import matplotlib.pyplot as plt
    gpkg = Path(basin_dir) / "basin.gpkg"
    nse_of = table.set_index("Gauge_ID")["NSE_ens"]
    sheds = gpd.read_file(gpkg, layer="gauge_watersheds").to_crs("EPSG:4326")
    sheds = sheds[sheds["station_code"].isin(nse_of.dropna().index)].copy()
    sheds["NSE"] = sheds["station_code"].map(nse_of).clip(lower=0)
    sheds = sheds.assign(_area=sheds.to_crs(sheds.estimate_utm_crs()).area).sort_values("_area", ascending=False)
    points = gpd.read_file(gpkg, layer="gauges").to_crs("EPSG:4326")
    points = points[points["station_code"].isin(sheds["station_code"])]

    fig, ax = plt.subplots(figsize=(9, 8))
    sheds.plot(ax=ax, column="NSE", cmap="RdYlGn", vmin=0, vmax=1, edgecolor="black", linewidth=0.5, alpha=0.85,
               legend=True, legend_kwds={"label": "test NSE (seed ensemble, clipped at 0)", "shrink": 0.6})
    ax.scatter(points.geometry.x, points.geometry.y, marker="^", s=30, color="black", zorder=4)
    for _, p in points.iterrows():
        ax.annotate(p["station_code"], (p.geometry.x, p.geometry.y), fontsize=6, xytext=(3, 3),
                    textcoords="offset points", zorder=5)
    ax.set_aspect(1 / np.cos(np.radians(sheds.total_bounds[[1, 3]].mean())))
    ax.set(xlabel="longitude (°E)", ylabel="latitude (°N)", title="Regional LLSTM: test NSE per gauge watershed")
    fig.tight_layout()
    return fig


def plot_gauge_hydrograph(data, g, ensemble, days, row):
    """Observed vs ensemble-predicted discharge of gauge g over the test days; rain inverted on top."""
    import matplotlib.pyplot as plt
    dates = data.dates[days]
    observed, predicted, rain = data.record_cms[g, days], ensemble[g, days], data.catchment_rain_mm[g, days]
    top = np.nanmax([np.nanmax(observed) if np.isfinite(observed).any() else 0, np.nanmax(predicted)]) / 0.65
    with plt.rc_context({"font.size": 9}):
        fig, ax = plt.subplots(figsize=(14, 4))
        ax_rain = ax.twinx()
        ax_rain.plot(dates, rain, lw=0.5, color="#9AA5B1")
        ax_rain.set_ylim(np.nanmax(rain) / 0.4, 0)
        ax_rain.set_ylabel("catchment rain (mm/day)", color="#7A8591")
        ax.set_zorder(ax_rain.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot(dates, observed, lw=0.7, color="tab:orange", label="observed")
        ax.plot(dates, predicted, lw=0.7, color="tab:blue", label="regional (seed ensemble)")
        ax.set(ylim=(0, top), xlim=(dates.min(), dates.max()), ylabel="discharge (m³/s)",
               title=f"{data.unit_ids[g]}  {data.gauge_names[g]}  ·  {data.unit_area_km2[g]:,.0f} km²  ·  TEST  "
                     f"NSE {row['NSE_ens']:.2f}  KGE {row['KGE_ens']:.2f}  PBIAS {row['PBIAS_pct_ens']:+.1f}%")
        ax.legend(loc="upper left", frameon=False, ncol=2)
        ax.spines[["top"]].set_visible(False)
        fig.tight_layout()
    return fig


def plot_hydrograph_overview(data, ensemble, days, ens_nse, year_start):
    """One hydrological year (from `year_start`) of every gauge, small multiples."""
    import matplotlib.pyplot as plt
    window = days[(data.dates[days] >= pd.Timestamp(year_start))
                  & (data.dates[days] < pd.Timestamp(year_start) + pd.DateOffset(years=1))]
    n_cols = 4
    n_rows = int(np.ceil(data.n_units / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 2.4 * n_rows), squeeze=False)
    for g, ax in enumerate(axes.flat):
        if g >= data.n_units:
            ax.set_visible(False)
            continue
        ax.plot(data.dates[window], data.record_cms[g, window], lw=0.7, color="tab:orange")
        ax.plot(data.dates[window], ensemble[g, window], lw=0.7, color="tab:blue")
        ax.set_title(f"{data.unit_ids[g]}  test NSE {ens_nse[g]:.2f}", fontsize=8, loc="left")
        ax.tick_params(labelsize=6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"TEST: observed (orange) vs regional ensemble (blue), hydrological year from {year_start}")
    fig.tight_layout()
    return fig


def write_plots(run_cfg, data, table, histories, ensemble, ens_nse, days, other=None):
    """Every plot of the run; with `other` (the other input variant's test_metrics) also the comparison."""
    import matplotlib.pyplot as plt
    plot_dir = run_cfg.run_dir / "plots"
    (plot_dir / "hydrographs").mkdir(parents=True, exist_ok=True)
    rows = table.set_index("Gauge_ID")
    first_test_year = str(pd.Timestamp(run_cfg.test_period[0]).date())
    figures = {"training_curve": lambda: plot_training_curves(histories),
               "test_metrics_per_gauge": lambda: plot_test_metrics_per_gauge(
                   table, dict(zip(data.unit_ids, data.gauge_names))),
               "test_cdf": lambda: plot_test_cdf(table, run_cfg.inputs, other),
               "test_nse_vs_area": lambda: plot_nse_vs_area(table),
               "test_nse_map": lambda: plot_nse_map(data.basin_dir, table),
               "test_hydrographs_overview": lambda: plot_hydrograph_overview(data, ensemble, days, ens_nse,
                                                                             first_test_year)}
    figures.update({f"hydrographs/{code}_test": (lambda g=g, code=code: plot_gauge_hydrograph(
                        data, g, ensemble, days, rows.loc[code]))
                    for g, code in enumerate(data.unit_ids)})
    if other is not None:
        figures["compare_lags_vs_seq"] = lambda: plot_compare_variants(comparison_table(run_cfg, table, other))
    for name, make in figures.items():
        try:                                                    # a failed plot never loses the trained models
            fig = make()
            fig.savefig(plot_dir / f"{name}.png", dpi=PLOT_DPI, bbox_inches="tight")
            plt.close(fig)
        except Exception as error:
            print(f"plot {name} failed: {error!r}")
    print(f"plots -> {plot_dir}")


# ----------------------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------------------

def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--precip-lags", type=int, default=RegionRunConfig.precip_lags)
    own.add_argument("--loss", choices=LOSS_NAMES, default=RegionRunConfig.loss)
    own.add_argument("--inputs", choices=list(INPUT_VARIANTS), default=RegionRunConfig.inputs,
                     help="lags: one step of P(d)..P(d-364), tavg(d), pet(d) -> models/regional/ | "
                          "seq: basin_runner's 365-day sequence of the 3 forcings -> models/regional_seq/")
    own_args, rest = own.parse_known_args(argv)
    phase, base = parse_args(rest)
    settings = {f.name: getattr(base, f.name) for f in fields(base)}
    settings["models"] = ("LLSTM",)
    run_cfg = RegionRunConfig(**settings, precip_lags=own_args.precip_lags, loss=own_args.loss,
                              inputs=own_args.inputs)
    if own_args.inputs == "seq" and own_args.precip_lags != RegionRunConfig.precip_lags:
        print("note: --precip-lags is ignored with --inputs seq (no lag columns)")
    print(f"regional inputs: {run_cfg.inputs} -> {run_cfg.run_dir}")
    if phase in ("select", "all"):
        select_gauges(run_cfg)
    if phase in ("train", "all"):
        train_region(run_cfg)


if __name__ == "__main__":
    main()
