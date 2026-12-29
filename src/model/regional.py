"""Stage 1 of the regional LSTM: one pretrained LLSTM shared by every selected gauge of a basin.

Experiment Regional-LLSTM of configs/experiments.yaml (model.experiment_config): settings, periods, features and
learning-rate strategy come from there. Its statics are standardised across gauges and appended to every input step
(Kratzert et al. 2019). Same protocol as the local runner: selection, train / test splits with no validation set,
exactly `epochs` epochs, the epoch with the best training score kept. Two ablations outside that file:

    --inputs api    the configured inputs + 4 antecedent precipitation indices API(d) = P(d) + k API(d-1), k in API_K
                    (half-lives ~4 d to 4.5 months; Kohler & Linsley 1951); folder suffix _api, prefix
                    LLSTM-regional-api
    --statics       the statics described next instead of the configured ones; label -static, folder suffix _static

--statics takes 9 static attributes per gauge (STATIC_COLUMNS, gauges/attributes/): log10 area, mean elevation and
slope, drainage density, longest flow path, curve number, crop fraction, soil available water capacity and the
reservoir storage depth log1p(storage_mm). Only fixed catchment properties: no climate statistics (clim.csv spans
the test years) and no discharge signatures (hydro.csv describes the target).

What is regional: the gauges are stacked as the G nodes of one `DiscretizedLSTM` (one shared set of weights). With gauge_aggregation="area_weighted" and the sum of the areas as the "catchment",
node g's factor is A_g / 86.4, so its contribution is gauge g's discharge in m3/s (the gauge sum is not used). A
minibatch is 256 (gauge, day) pairs drawn from every observed training pair of every gauge, and the dynamic
StandardScaler is fitted over all gauges' training days.

Loss (`loss`):
    nse_star (default)  mean of w_g (q_hat - q)^2 on specific discharge q = Q / (A_g / 86.4) in mm/day,
                        w_g = 1 / (std_g + 0.1)^2 from gauge g's training days (Kratzert et al. 2019, HESS 23,
                        5089-5110): every gauge weighs the same whatever its size or flow variability, which matches
                        the per-gauge NSE we report; the loss of NeuralHydrology's regional models
    mae                 mean |Q_hat - Q| in m3/s (big gauges dominate)

Evaluation: after training, the kept weights predict the train and test days once; the test years are never
used for any choice (checkpoint or learning rate). Each gauge is scored like in the basin runners (`eval_report`):
train / test nse, nse_star, mae, pbias per seed and for the seed-ensemble mean, test fhv / flv nse and mae (high / low flows),
and train_hnse, the epoch with the best median training NSE over gauges (the same for every gauge of a seed). The
test record is not outlier-treated. How to read them: docs/metrics_interpretation.md.

Outputs, overwritten by each run, in outputs/<basin_id>_<name>/models/Regional-LLSTM_<lr strategy>[_<run_tag>]/:
    LLSTM-regional-seq_metrics_seeds.xlsx   one row per gauge: every metric per seed (_s1 .. _sN); sheet errors
    LLSTM-regional-seq_metrics_ens.xlsx     one row per gauge: the seed-ensemble metrics (_ens)
    LLSTM-regional-seq_S<seed>_best.pt      weights of the best training epoch: scored, and the stage-2 starting point
    LLSTM-regional-seq_S<seed>_final.pt     weights of the last epoch
    LLSTM-regional-seq_S<seed>_history.csv  per-epoch learning rate, loss and training scores over gauges
    LLSTM-regional-seq_S<seed>_summary.json best epoch, learning-rate changes, features
    LLSTM-regional-seq_config.json          gauges, areas, loss weights, dynamic / static scalers, static values,
                                            input names, Config
    LLSTM-regional-seq_predictions.parquet  test days: date, Gauge_ID, observed, predicted per seed and the ensemble
    plots/                              training curve, test NSE per gauge (+ PBIAS), CDF of test NSE, test NSE
                                        vs area, test NSE map, test hydrographs per gauge and an overview grid

Stage 2: `_best.pt` loads into a single-gauge LLSTM with `load_state_dict(state, strict=False)` after dropping the
`to_cms` buffer ([G, 1] here). Scale its inputs with the saved regional scaler, not a refit one.

    python -m model.regional --basin 04                                                    # configs/experiments.yaml
    python -m model.regional --basin 04 --lr-strategy plateau
    python -m model.regional --basin 04 --inputs api --statics           # -> models/Regional-LLSTM_fixed_api_static/
    python -m model.regional --basin 06 --epochs 2 --seeds 1 --run-tag smoke
"""
import argparse
import copy
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .local import (
    SELECTED_FILE,
    LocalRunConfig,
    best_epoch,
    check_features,
    parse_args,
    remove_stale,
    seed_everything,
    select_gauges,
    write_json,
    write_run_record,
)
from .data import load_gauge_data, read_table
from .eval_report import (
    PLOT_DPI,
    flow_thresholds,
    gauge_row,
    median_line,
    metrics_table,
    plot_nse_map,
    plot_test_metrics_per_gauge,
    scores,
    write_metrics,
)
from .experiment_config import CONFIG_FILE, LOSS_NAMES, build_run_config, model_settings
from .features import make_tensors
from .metrics import nse_star, nse_star_weight
from .model import DiscretizedLSTM
from .outliers import treat_outliers
from .schedule import TrainingMonitor, eval_due
from .settings import Config
from .target import build_target
from .training import DEVICE, predict, set_lr

INPUT_VARIANTS = {"seq": ("LLSTM-regional-seq", "regional_seq"),     # inputs -> (file prefix, folder)
                  "api": ("LLSTM-regional-api", "regional_api")}
MODEL_NAME = INPUT_VARIANTS["seq"][0]
REGIONAL = model_settings("Regional-LLSTM")                           # configs/experiments.yaml
API_K = [0.85, 0.95, 0.98, 0.995]   # API half-lives ~4 d, 2 weeks, 1 month, 4.5 months
# --statics: fixed catchment properties only (no climate or discharge statistics, which span the test years)
STATIC_COLUMNS = {"topo": ["area_km2", "elev_mean", "slope_mean", "drainage_density", "longest_flowpath_km"],
                  "land": ["curve_number", "crops_frac"], "soil": ["soil_awc"], "anth": ["total_storage"]}


@dataclass
class RegionRunConfig(LocalRunConfig):
    models: tuple = ("LLSTM",)          # the regional model is lumped: one node per gauge watershed
    static_features: dict = field(default_factory=lambda: copy.deepcopy(REGIONAL["static_features"]))
    loss: str = REGIONAL["loss"]        # "nse_star" | "mae"
    inputs: str = "seq"                 # "seq" | "api" (see INPUT_VARIANTS and the module docstring)
    statics: bool = False               # True: STATIC_COLUMNS replace static_features; label -static, folder _static
    model_class = DiscretizedLSTM       # not a setting (no annotation); the EA-LSTM runner replaces it (model.ealstm)

    def __post_init__(self):
        super().__post_init__()
        assert self.models == ("LLSTM",), "the regional model is LLSTM only"
        assert self.loss in LOSS_NAMES, f"loss must be one of {LOSS_NAMES}, got {self.loss!r}"
        assert self.inputs in INPUT_VARIANTS, f"inputs must be one of {list(INPUT_VARIANTS)}, got {self.inputs!r}"
        assert not self.api_k, "the regional runner sets its API indices with --inputs api, not --api-k"

    @property
    def model_label(self) -> str:
        return INPUT_VARIANTS[self.inputs][0] + ("-static" if self.statics else "")

    @property
    def run_dir(self) -> Path:
        name, static = INPUT_VARIANTS[self.inputs][1], "static" if self.statics else ""
        return self.run_folder(name, "api" if self.experiment and self.inputs == "api" else "", static)

    def uses_statics(self, model_name) -> bool:
        return any(self.static_features.values()) and not self.statics       # --statics: region_statics reads its own

    def gauge_config(self, model_name, station_code, seed) -> Config:
        """seq: model.local's gauge Config (365-day window, d-364 .. d); api: the same plus API_K indices of rain
        per step."""
        return replace(LocalRunConfig.gauge_config(self, model_name, station_code, seed), model_name=self.model_label,
                       api_k=list(API_K) if self.inputs == "api" else [])

    def stem(self, seed=None) -> Path:
        return self.run_dir / (self.model_label if seed is None else f"{self.model_label}_S{seed}")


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
    static: np.ndarray                  # [G, Fs]: STATIC_COLUMNS with --statics, else the gauge Config's statics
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


def region_statics(basin_dir, gauge_ids) -> tuple[np.ndarray, list]:
    """STATIC_COLUMNS of every gauge (gauges/attributes/<category>.csv) -> ([G, 9] float32, names).
    area -> log10_area_km2; total_storage (million m3) -> log1p_storage_mm, the reservoir storage as a depth
    over the catchment (mm): how strongly dams regulate the gauge."""
    folder = Path(basin_dir) / "gauges" / "attributes"
    table = pd.concat([read_table(folder / f"{category}.csv").set_index("station_code")[columns]
                       for category, columns in STATIC_COLUMNS.items()], axis=1).loc[list(gauge_ids)]
    table["log1p_storage_mm"] = np.log1p(1000 * table.pop("total_storage") / table["area_km2"])
    table.insert(0, "log10_area_km2", np.log10(table.pop("area_km2")))
    gaps = table.columns[table.isna().any()].tolist()
    assert not gaps, f"static attributes with missing values: {gaps}"
    return table.to_numpy("float32"), table.columns.tolist()


def load_region(run_cfg: RegionRunConfig, gauge_ids):
    """Load every gauge as the local runner does (outliers from its own training days); stack them.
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
    codes = [d.station_code for d, _ in loaded]
    if run_cfg.statics:
        static, static_names = region_statics(first.basin_dir, codes)
    else:                                                   # cfg.static_features of each gauge
        static, static_names = np.concatenate([d.static for d, _ in loaded]), list(first.static_names)
        assert all(d.static_names == static_names for d, _ in loaded), \
            "the gauges have different static columns (\"all\" skips columns with gaps): list the columns by name"
    region = RegionData(
        basin_dir=first.basin_dir, unit_ids=[d.station_code for d, _ in loaded],
        gauge_names=[d.gauge_name for d, _ in loaded], dates=first.dates, split_of_day=first.split_of_day,
        dynamic_raw=np.concatenate([d.dynamic_raw for d, _ in loaded]),             # each [1, T, F]
        static=static, static_names=static_names,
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


def pooled_yield(target, to_cms) -> tuple[float, float]:
    """(mean, std) of the specific discharge (mm/day) over every observed training (gauge, day) pair: the target
    scaling of the linear head (Kratzert et al. 2019 scale the target with the mean and std over all basins)."""
    q = np.concatenate([target.observed_cms[g, mask] / to_cms[g] for g, mask in enumerate(target.split_masks["train"])])
    return float(q.mean()), float(q.std())


def loss_weights(target, to_cms, output_activation):
    """NSE* weights; for the linear head divided by std^2 of `pooled_yield`, so the loss equals Kratzert's, the
    weighted squared error of the SCALED target."""
    weights = nse_star_weights(target, to_cms)
    return weights / pooled_yield(target, to_cms)[1] ** 2 if output_activation == "linear" else weights


def nse_star_weights(target, to_cms):
    """[G] w_g = 1 / (std_g + 0.1)^2, std_g of gauge g's training specific discharge (mm/day)."""
    weights = []
    for g, mask in enumerate(target.split_masks["train"]):
        weights.append(nse_star_weight(target.observed_cms[g, mask] / to_cms[g]))
    return np.array(weights, dtype="float32")


def nse_star_factors(target, to_cms):
    """[G] each gauge's factor of `metrics.nse_star` for discharge in m3/s: w_g / to_cms_g^2."""
    return nse_star_weights(target, to_cms).astype(float) / np.asarray(to_cms) ** 2


def region_loss(name, predicted_mm, observed_mm, to_cms, weights):
    """Loss over a batch of (gauge, day) pairs; every tensor is [B] (already gathered per pair)."""
    if name == "nse_star":
        return (weights * (predicted_mm - observed_mm) ** 2).mean()
    return ((predicted_mm - observed_mm) * to_cms).abs().mean()            # mae in m3/s


def build_region_model(inputs, data, target, cfg, model_class=DiscretizedLSTM):
    """`model.build_model` for a region: same architecture; the output starts at the mean specific yield
    over the gauges (mm/day), not at one gauge's mean flow. The linear head keeps PyTorch's start (as Kratzert):
    about the pooled training mean."""
    assert cfg.gauge_aggregation == "area_weighted", "the regional model needs gauge_aggregation='area_weighted'"
    to_cms = data.unit_area_km2 / 86.4
    scale = pooled_yield(target, to_cms) if cfg.output_activation == "linear" else None
    model = model_class(
        n_dynamic=inputs.dynamic_tensor.shape[-1], n_static=inputs.static_tensor.shape[-1],
        hidden_size=cfg.hidden_size, num_layers=cfg.num_layers, head_sizes=cfg.head_sizes, dropout=cfg.dropout,
        gauge_aggregation=cfg.gauge_aggregation, initial_forget_bias=cfg.initial_forget_bias,
        output_activation=cfg.output_activation,
        unit_area_km2=data.unit_area_km2, catchment_area_km2=data.catchment_area_km2, output_scale=scale)
    if scale is not None:
        print(f"{sum(p.numel() for p in model.parameters()):,} parameters | linear head on q scaled by "
              f"mean {scale[0]:.2f}, std {scale[1]:.2f} mm/day")
        return model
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


def pair_windows(dynamic, static, gauges, days, seq_length):
    """dynamic [G, T, F], static [G, Fs], pairs (gauges [B], days [B]) -> inputs [B, L, F + Fs]."""
    offsets = torch.arange(-seq_length + 1, 1, device=dynamic.device)                 # days d-L+1 .. d
    x = dynamic[gauges[:, None], days[:, None] + offsets]                             # [B, L, F]
    s = static[gauges][:, None, :].expand(-1, x.shape[1], -1)
    return torch.cat([x, s], dim=-1)


def gauge_metrics(predicted, target, split) -> pd.DataFrame:
    """One row per gauge: n_obs and nse, mae, pbias on its observed days of `split`.
    All NaN where a gauge has fewer than 2 observed days or a constant record there."""
    rows = [{"n_obs": int(mask.sum()), **scores(target.observed_cms[g, mask], predicted[g, mask])}
            for g, mask in enumerate(target.split_masks[split])]
    return pd.DataFrame(rows, columns=["n_obs", "nse", "mae", "pbias"])


def train_scores(predicted, target, stars) -> dict:
    """The history columns of a scored epoch: training scores over the gauges, and train_nse_star = 1 - the NSE* loss
    (eval mode) over every training (gauge, day) pair. No other split is read."""
    table = gauge_metrics(predicted, target, "train")
    loss = [(1 - nse_star(target.observed_cms[g, mask], predicted[g, mask], stars[g])) * mask.sum()
            for g, mask in enumerate(target.split_masks["train"]) if mask.any()]
    return {"median_train_nse": float(np.nanmedian(table["nse"])), "mean_train_nse": float(np.nanmean(table["nse"])),
            "train_nse_star": float(1 - np.sum(loss) / table["n_obs"].sum()),
            "median_train_mae": float(np.nanmedian(table["mae"])),
            "median_train_pbias": float(np.nanmedian(table["pbias"]))}


NOT_SCORED = dict.fromkeys(("median_train_nse", "mean_train_nse", "train_nse_star", "median_train_mae",
                            "median_train_pbias"), np.nan)
MONITOR_COLUMN = {"median_nse": "median_train_nse", "nse_star": "train_nse_star"}


def fit_region(model, inputs, target, cfg, epochs, weights, loss_name, monitor=None):
    """Train for exactly `epochs` epochs on every observed training (gauge, day) pair. Every `cfg.train_eval_every`
    epochs and after the last, the training days are scored (NaN on other epochs); that score (`cfg.monitor`) drives
    the plateau learning rate and the best checkpoint, whose weights the returned model holds (`cfg.checkpoint`). The
    test split is never run here. `monitor` (schedule.TrainingMonitor) keeps both weights and the rate changes.
    -> (model, history DataFrame)."""
    monitor = monitor or TrainingMonitor(cfg)
    train_mask = target.split_masks["train"]
    test_mask = target.split_masks.get("test")
    assert test_mask is None or not (train_mask & test_mask).any(), "training days overlap the test split"
    eval_days = np.flatnonzero(train_mask.any(0))
    model.to(DEVICE)
    dynamic, static = inputs.dynamic_tensor.to(DEVICE), inputs.static_tensor.to(DEVICE)
    to_cms = model.to_cms.squeeze(-1)                                                  # [G]
    observed_mm = specific_yield_mm(inputs.target_tensor.to(DEVICE), to_cms[:, None])  # [G, T]
    weight = torch.as_tensor(weights, device=DEVICE)
    stars = nse_star_factors(target, to_cms.cpu().numpy())
    pairs = torch.from_numpy(np.argwhere(train_mask)).to(DEVICE)                     # [P, 2] (gauge, day)
    optimizer = torch.optim.AdamW(model.parameters(), lr=monitor.schedule.lr(1), weight_decay=cfg.weight_decay)

    history, start_time = [], time.time()
    print(f"{len(pairs):,} training pairs | batch {cfg.batch_size} | seq_length {cfg.seq_length} | "
          f"{int(np.ceil(len(pairs) / cfg.batch_size))} steps/epoch | {epochs} epochs | loss {loss_name} | "
          f"lr {cfg.lr_strategy} {cfg.lr_schedule} | weight decay {cfg.weight_decay} | device {DEVICE}")
    for epoch in range(1, epochs + 1):
        set_lr(optimizer, monitor.start(epoch))
        model.train()
        losses = []
        for batch in pairs[torch.randperm(len(pairs), device=DEVICE)].split(cfg.batch_size):
            g, d = batch[:, 0], batch[:, 1]
            x = pair_windows(dynamic, static, g, d, cfg.seq_length)
            loss = region_loss(loss_name, model.unit_yield(x), observed_mm[g, d], to_cms[g], weight[g])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            losses.append(loss.item())

        scored = NOT_SCORED
        if eval_due(epoch, epochs, cfg.train_eval_every):
            scored = train_scores(predict(model, inputs, eval_days)[1], target, stars)  # [G, T], train days only
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **scored,
                        **monitor.end(epoch, scored[MONITOR_COLUMN[cfg.monitor]], model),
                        "seconds": round(time.time() - start_time, 1)})
        nse_text = ("(not scored)" if np.isnan(scored["median_train_nse"]) else
                    f"train NSE median {scored['median_train_nse']:6.3f}, mean {scored['mean_train_nse']:6.3f}")
        print(f"  epoch {epoch:3d} | loss {history[-1]['loss']:8.4f} | {nse_text} | "
              f"{time.time() - start_time:5.0f}s")
    return monitor.finish(model), pd.DataFrame(history)


# ----------------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------------

def region_rows(data, target, predictions, hnse, thresholds, stars=None,
                epochs=None) -> tuple[dict, np.ndarray | None]:
    """gauge_row of every gauge -> ({Gauge_ID: row}, ensemble [G, T] or None). `predictions` maps seed position ->
    [G, T]; `thresholds` is the per-gauge (low, high) flow pair; `stars` the [G] nse_star_factors; `epochs` maps seed
    position -> the epoch scored."""
    rows, ensemble = {}, []
    for g, code in enumerate(data.unit_ids):
        masks = {s: target.split_masks[s][g] for s in ("train", "test")}
        rows[code], ens = gauge_row(target.observed_cms[g], masks, {i: p[g] for i, p in predictions.items()}, hnse,
                                    *thresholds[g], None if stars is None else stars[g], epochs)
        ensemble.append(ens)
    return rows, (np.stack(ensemble) if predictions else None)


def train_region(run_cfg: RegionRunConfig) -> pd.DataFrame:
    """Load the region once; per seed train, then predict the train and test days once with the kept weights.
    Writes weights, the two metrics files, test predictions and plots."""
    selected_path = run_cfg.run_dir / SELECTED_FILE
    if not selected_path.exists():
        raise SystemExit(f"{selected_path} not found: run --phase select first")
    gauge_ids = pd.read_csv(selected_path, dtype={"station_code": str})["station_code"].tolist()
    seeds_path, ens_path = run_cfg.metrics_path("LLSTM", "seeds"), run_cfg.metrics_path("LLSTM", "ens")
    for path in (seeds_path, ens_path):
        remove_stale(path)
    run_cfg = check_features(run_cfg, "gauge", gauge_ids)

    data, target, errors = load_region(run_cfg, gauge_ids)
    cfg = replace(run_cfg.gauge_config("LLSTM", data.unit_ids[0], run_cfg.seeds[0]), station_code="regional")
    inputs = make_tensors(data, target, cfg)
    to_cms = data.unit_area_km2 / 86.4
    weights = loss_weights(target, to_cms, cfg.output_activation)
    stars = nse_star_factors(target, to_cms)
    write_run_record(run_cfg, cfg, gauges=gauge_ids, static_inputs=data.static_names, model_name=run_cfg.model_label)
    after_warmup = np.arange(data.n_days) >= cfg.warmup_days
    days = np.flatnonzero(np.isin(data.split_of_day, ["train", "test"]) & after_warmup)
    test_days = days[data.split_of_day[days] == "test"]
    thresholds = [flow_thresholds(target.observed_cms[g], target.split_masks["train"][g],
                                  cfg.low_flow_percentile, cfg.high_flow_percentile) for g in range(data.n_units)]
    write_json(f"{run_cfg.stem()}_config.json", {
        "model_name": run_cfg.model_label, "inputs": run_cfg.inputs, "basin": run_cfg.basin,
        "loss": run_cfg.loss, "epochs": run_cfg.epochs, "seq_length": cfg.seq_length,
        "seeds": list(run_cfg.seeds), "gauges": data.unit_ids, "gauge_names": data.gauge_names,
        "area_km2": data.unit_area_km2.tolist(), "nse_star_weights": weights.tolist(),
        "n_train_pairs": int(target.split_masks["train"].sum()),
        "n_test_obs": dict(zip(data.unit_ids, target.split_masks["test"].sum(1).tolist())),
        "flow_thresholds_cms": dict(zip(data.unit_ids, [{"low": lo, "high": hi} for lo, hi in thresholds])),
        "dynamic_inputs": inputs.dynamic_names,
        "static_inputs": data.static_names,
        "static_values": dict(zip(data.unit_ids, data.static.round(4).tolist())),
        "static_scaler": ({"mean": inputs.static_scaler.mean_.tolist(), "scale": inputs.static_scaler.scale_.tolist()}
                          if inputs.static_scaler is not None else None),
        "dynamic_scaler": {"mean": inputs.dynamic_scaler.mean_.tolist(),
                           "scale": inputs.dynamic_scaler.scale_.tolist()},
        "skipped_gauges": errors,
        "note": f"weights scored: {cfg.checkpoint} by training {cfg.monitor}; no validation set; the train and test days "
                "are predicted once after training, for metrics only. Stage 2: drop the to_cms buffer, load into a 1-node LLSTM, scale "
                "inputs with dynamic_scaler.",
        "config": vars(cfg)})

    names = dict(zip(data.unit_ids, data.gauge_names))
    areas = dict(zip(data.unit_ids, data.unit_area_km2.round(1)))
    n_seeds = len(run_cfg.seeds)
    predictions, hnse, histories, epochs = {}, {}, {}, {}
    print(f"\ntraining {run_cfg.model_label} (inputs {run_cfg.inputs}: seq_length {cfg.seq_length}, "
          f"{len(inputs.dynamic_names)} inputs per step) on {data.n_units} gauges x seeds {list(run_cfg.seeds)}, "
          f"{run_cfg.epochs} epochs, batch {cfg.batch_size}, train {run_cfg.train_period}; train and test "
          f"{run_cfg.test_period} predicted "
          f"once after training, device {DEVICE}")
    for i, seed in enumerate(run_cfg.seeds, 1):
        print(f"\n=== seed {seed} (s{i}) ===")
        try:
            seed_everything(seed)
            model = build_region_model(inputs, data, target, replace(cfg, random_seed=seed), run_cfg.model_class)
            monitor = TrainingMonitor(cfg)
            model, history = fit_region(model, inputs, target, cfg, run_cfg.epochs, weights, run_cfg.loss, monitor)
        except Exception as error:
            print(f"FAILED seed {seed}: {error!r}")
            errors.append({"Gauge_ID": None, "seed": seed, "error": repr(error)})
            continue
        monitor.save(run_cfg.stem(seed), history, dynamic_inputs=inputs.dynamic_names, static_inputs=data.static_names)
        print(f"scored weights: epoch {monitor.scored_epoch} ({cfg.checkpoint}, training {cfg.monitor})")
        histories[seed], epochs[i] = history, monitor.scored_epoch
        hnse[i] = best_epoch(history, "median_train_nse")
        _, predictions[i] = predict(model, inputs, days)                     # the only run over the test days
        rows, _ = region_rows(data, target, {i: predictions[i]}, hnse, thresholds, stars, epochs)
        for split in ("train", "test"):
            print(f"seed {seed}: {split} median over gauges: " + ", ".join(
                f"{m} {np.nanmedian([r[f'{split}_{m}_s{i}'] for r in rows.values()]):.3f}"
                for m in ("nse", "mae", "pbias")))
        rows, _ = region_rows(data, target, predictions, hnse, thresholds, stars, epochs)
        write_metrics(seeds_path, ens_path, metrics_table(gauge_ids, names, areas, rows, n_seeds), n_seeds,
                      errors)                                                     # after every seed

    if not predictions:
        raise SystemExit("every seed failed; see the messages above")
    rows, ensemble = region_rows(data, target, predictions, hnse, thresholds, stars, epochs)
    table = metrics_table(gauge_ids, names, areas, rows, n_seeds)
    write_metrics(seeds_path, ens_path, table, n_seeds, errors)
    write_predictions(run_cfg, data, target, predictions, ensemble, test_days)
    write_plots(run_cfg, data, table, histories, ensemble, test_days)
    print(f"\nwrote {seeds_path.name} and {ens_path.name} ({data.n_units} gauges, {len(errors)} errors)")
    print(f"seed ensemble, median over gauges: {median_line(table)}")
    return table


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
        scored = history.dropna(subset=["median_train_nse"])               # only the epochs that were scored
        ax_nse.plot(scored["epoch"], scored["median_train_nse"], lw=1.5, marker="o", ms=3, label=f"seed {seed}")
    ax_loss.set(xlabel="epoch", ylabel="training loss", title="Loss (mean over steps)")
    ax_nse.set(xlabel="epoch", ylabel="NSE", title="Median training NSE over gauges")
    for ax in (ax_loss, ax_nse):
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    ax_nse.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_test_cdf(table, label):
    """CDF over gauges of the ensemble test NSE."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    curves = [(label, table, "-", "tab:blue")]
    for label, frame, style, color in curves:
        x = np.sort(frame["test_nse_ens"].dropna().clip(lower=-1).to_numpy())
        if len(x):
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", lw=1.8, ls=style, color=color,
                    label=f"{label}: median {np.median(x):.2f} (n={len(x)})")
    ax.set(xlabel="test NSE, seed ensemble (clipped at -1)", ylabel="fraction of gauges", xlim=(-0.2, 1),
           ylim=(0, 1.02), title="CDF of per-gauge test NSE (further right = better)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_nse_vs_area(table):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rows = table.dropna(subset=["test_nse_ens"])
    nse = rows["test_nse_ens"].clip(lower=-1)
    ax.scatter(rows["area_km2"], nse, s=30, color="#3977A8", zorder=3)
    for code, a, value in zip(rows["Gauge_ID"], rows["area_km2"], nse):
        ax.annotate(code, (a, value), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set(xscale="log", xlabel="catchment area (km², log)", ylabel="test NSE, seed ensemble (clipped at -1)",
           title="Test NSE against catchment area")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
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
                     f"NSE {row['test_nse_ens']:.2f}  MAE {row['test_mae_ens']:.1f} m³/s")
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


def write_plots(run_cfg, data, table, histories, ensemble, days):
    """Every plot of the run."""
    import matplotlib.pyplot as plt
    plot_dir = run_cfg.run_dir / "plots"
    (plot_dir / "hydrographs").mkdir(parents=True, exist_ok=True)
    rows = table.set_index("Gauge_ID")
    first_test_year = str(pd.Timestamp(run_cfg.test_period[0]).date())
    figures = {"training_curve": lambda: plot_training_curves(histories),
               "test_metrics_per_gauge": lambda: plot_test_metrics_per_gauge(
                   table, dict(zip(data.unit_ids, data.gauge_names))),
               "test_cdf": lambda: plot_test_cdf(table, run_cfg.model_label),
               "test_nse_vs_area": lambda: plot_nse_vs_area(table),
               "test_nse_map": lambda: plot_nse_map(data.basin_dir, table,
                                                 f"{run_cfg.model_label}: test NSE per gauge watershed"),
               "test_hydrographs_overview": lambda: plot_hydrograph_overview(
                   data, ensemble, days, rows["test_nse_ens"].reindex(data.unit_ids).to_numpy(), first_test_year)}
    figures.update({f"hydrographs/{code}_test": (lambda g=g, code=code: plot_gauge_hydrograph(
                        data, g, ensemble, days, rows.loc[code]))
                    for g, code in enumerate(data.unit_ids)})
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
    own.add_argument("--config", type=Path, default=CONFIG_FILE)
    own.add_argument("--loss", choices=LOSS_NAMES, default=None, help="default: the config file's")
    own.add_argument("--inputs", choices=list(INPUT_VARIANTS), default=RegionRunConfig.inputs,
                     help="seq: the configured dynamic inputs | api: seq + 4 rain API indices per step (folder suffix _api)")
    own.add_argument("--statics", action="store_true",
                     help="the static attributes STATIC_COLUMNS instead of the configured ones (folder suffix _static)")
    own_args, rest = own.parse_known_args(argv)
    phase, base = parse_args(rest, defaults=build_run_config("Regional-LLSTM", own_args.config))
    run_cfg = replace(base, loss=own_args.loss or base.loss, inputs=own_args.inputs, statics=own_args.statics)
    print(f"regional inputs: {run_cfg.inputs} -> {run_cfg.run_dir}")
    if phase in ("select", "all"):
        select_gauges(run_cfg)
    if phase in ("train", "all"):
        train_region(run_cfg)


if __name__ == "__main__":
    main()
