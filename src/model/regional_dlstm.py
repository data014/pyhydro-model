"""Regional DLSTM: one DiscretizedLSTM shared by the mini-catchments of every selected gauge of a basin.

The regional counterpart of the local DLSTM (model.local --models DLSTM), trained like the regional LLSTM
(model.regional): the same selection, train / test splits with no validation set, exactly `epochs` epochs, final
epoch kept, and 256 random observed training (gauge, day) pairs per optimiser step with the NSE* loss.

Settings match the local DLSTM run models/local_dlstm-h256b256/ (they are this runner's defaults): 365-day windows
of prcp, tmax, tmin (no pet), the mini statics of settings.Config.static_features, 1 x 256 LSTM, dropout 0.3,
forget bias 5, clip 1, no weight decay, lr 1e-3 -> 5e-4 (epoch 11) -> 1e-4 (epoch 26), 30 epochs, batch 256,
seeds 1-5, training NSE every 5 epochs.

What is regional: every gauge g is the sum of its minis, Q_g(d) = sum_i q_i(d) A_i / 86.4 (q_i in mm/day), as in
the local DLSTM, but one set of weights serves every gauge. The units are (gauge, mini) memberships, so a mini
shared by nested gauges is one row per gauge: its static relative_travel_time is measured to that gauge's outlet.
The dynamic StandardScaler is fitted on the training days of every row, the static one across every row.

Memory: a batch of 256 pairs expands to ~12k mini sequences of 365 days, too many for one pass. Each batch is split
into chunks of whole pairs (at most `chunk_seqs` sequences) whose gradients are accumulated, each chunk's loss
weighted by its share of the batch: the same gradient as the whole batch. The device is the GPU when torch sees one,
else the CPU. GPU: this process may use at most min(--gpu-max-gb, free - --gpu-reserve-gb) (a hard cap through
torch.cuda.set_per_process_memory_fraction). RAM: at least --ram-reserve-gb stays free. `chunk_seqs` is measured
once per run (a probe forward + backward on the GPU, an estimate on the CPU) and written to training_config.json.

Outputs, overwritten by each run, in outputs/<basin_id>_<name>/models/regional_dlstm[_<run_tag>]/:
    DLSTM-regional_metrics_seeds.xlsx, DLSTM-regional_metrics_ens.xlsx    as model.regional
    DLSTM-regional_S<seed>_final.pt, DLSTM-regional_S<seed>_history.csv
    DLSTM-regional_config.json          gauges, areas, loss weights, scalers, input names, Config
    DLSTM-regional_rows.csv             the (gauge, mini) rows with their raw statics
    DLSTM-regional_predictions.parquet  test days: date, Gauge_ID, observed, predicted per seed and the ensemble
    plots/                              as model.regional

Stage 2: `_final.pt` loads into a single-gauge DLSTM with `load_state_dict(state, strict=False)` after dropping the
`to_cms` buffer. Scale its inputs with the saved regional scalers.

    python -m model.regional_dlstm --basin 04 --phase all --run-tag h256b256        # -> models/regional_dlstm_h256b256/
    python -m model.regional_dlstm --basin 04 --phase all --epochs 2 --seeds 1 --run-tag smoke
"""
import argparse
import json
import os
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from .data import load_gauge_data
from .eval_report import flow_thresholds, median_line, metrics_table, write_metrics
from .features import apply_scaler, build_dynamic_inputs
from .local import (
    SELECTED_FILE,
    LocalRunConfig,
    best_epoch,
    parse_args,
    remove_stale,
    seed_everything,
    select_gauges,
    write_json,
)
from .model import DiscretizedLSTM
from .outliers import treat_outliers
from .regional import (
    LOSS_NAMES,
    RegionData,
    RegionRunConfig,
    RegionTarget,
    gauge_metrics,
    loss_weights,
    pooled_yield,
    pair_windows,
    region_loss,
    region_rows,
    write_plots,
    write_predictions,
)
from .target import build_target
from .training import DEVICE, PREDICT_SEQUENCES, eval_due, lr_at, set_lr

MODEL_LABEL = "DLSTM-regional"
FOLDER = "regional_dlstm"
LR_SCHEDULE = {1: 1e-3, 11: 5e-4, 26: 1e-4}     # the local DLSTM run's schedule (Kratzert et al. 2019)
GB = 1024 ** 3
PROBE_SEQUENCES = 256                           # sequences of the GPU memory probe
CHUNK_SAFETY = 0.8                              # use at most this share of the measured headroom per chunk


@dataclass
class RegionDLSTMRunConfig(RegionRunConfig):
    # the local DLSTM run's settings (models/local_dlstm-h256b256/training_config.json)
    start_date: str = "1985-06-01"
    train_period: tuple = ("1985-06-01", "1995-05-31")
    test_period: tuple = ("1995-06-01", "2005-05-31")
    epochs: int = 30
    batch_size: int = 256                       # (gauge, day) pairs per optimiser step
    seq_length: int = 365
    hidden_size: int = 256
    num_layers: int = 1
    dropout: float = 0.3
    eval_every: int = 5
    models: tuple = ("DLSTM",)
    # memory limits
    gpu_reserve_gb: float = 2.0                 # keep at least this much GPU memory free
    gpu_max_gb: float = 20.0                    # use at most this much GPU memory
    ram_reserve_gb: float = 2.0                 # keep at least this much RAM free
    resume: bool = False                        # reuse the finished seeds of an interrupted run in this folder

    def __post_init__(self):
        LocalRunConfig.__post_init__(self)
        assert self.models == ("DLSTM",), "the regional DLSTM runner trains DLSTM only"
        assert self.loss in LOSS_NAMES, f"loss must be one of {LOSS_NAMES}, got {self.loss!r}"
        assert self.inputs == "seq" and not self.statics and not self.api_k, \
            "the regional DLSTM reads the forcing and the mini statics only (no --inputs api, --statics, --api-k)"
        assert self.gpu_reserve_gb >= 0 and self.gpu_max_gb > 0 and self.ram_reserve_gb >= 0, "bad memory limits"

    @property
    def model_label(self) -> str:
        return MODEL_LABEL

    @property
    def run_dir(self):
        return self.folder(FOLDER)

    def gauge_config(self, model_name, station_code, seed):
        """model.local's DLSTM Config of one gauge (minis, 3 forcings, mini statics) with the pinned lr schedule."""
        cfg = LocalRunConfig.gauge_config(self, "DLSTM", station_code, seed)
        return replace(cfg, model_name=MODEL_LABEL,
                       lr_schedule=dict(self.config_overrides.get("lr_schedule", LR_SCHEDULE)))


# ----------------------------------------------------------------------------------------------------------
# the region: every (gauge, mini) membership as one row
# ----------------------------------------------------------------------------------------------------------

@dataclass
class MiniStack:
    """The mini rows of every gauge, gauge after gauge: gauge g owns rows offsets[g] .. offsets[g] + counts[g]."""
    mini_ids: list                      # [R]
    row_gauge: np.ndarray               # [R] gauge index
    row_area_km2: np.ndarray            # [R]
    dynamic_raw: np.ndarray             # [R, T, F] forcing
    static: np.ndarray                  # [R, Fs] raw statics
    static_names: list
    offsets: np.ndarray                 # [G]
    counts: np.ndarray                  # [G]

    @property
    def n_rows(self):
        return len(self.mini_ids)


@dataclass
class MiniInputs:
    dynamic_tensor: torch.Tensor        # [R, T, F] scaled
    static_tensor: torch.Tensor         # [R, Fs] scaled
    target_tensor: torch.Tensor         # [G, T] m3/s, unobserved days zero-filled
    offsets: torch.Tensor               # [G] long
    counts: torch.Tensor                # [G] long
    max_count: int                      # the most minis of one gauge
    dynamic_names: list
    seq_length: int
    dynamic_scaler: StandardScaler = None
    static_scaler: StandardScaler = None

    def to(self, device):
        return replace(self, **{name: getattr(self, name).to(device) for name in
                                ("dynamic_tensor", "static_tensor", "target_tensor", "offsets", "counts")})


def ram_headroom(run_cfg, where) -> int:
    """Available RAM minus the reserve, in bytes; stops the run when the reserve is already broken."""
    headroom = psutil.virtual_memory().available - run_cfg.ram_reserve_gb * GB
    if headroom <= 0:
        raise SystemExit(f"{where}: less than {run_cfg.ram_reserve_gb:g} GB of RAM free; close other programs")
    return int(headroom)


def load_mini_region(run_cfg, gauge_ids):
    """Load every gauge as the local DLSTM does (outliers from its own training days); stack its minis.
    -> (gauge-level RegionData, RegionTarget, MiniStack, errors). A gauge that fails is logged and left out."""
    gauges, errors = [], []
    for g, code in enumerate(gauge_ids, 1):
        print(f"\n--- gauge {g}/{len(gauge_ids)}: {code}")
        cfg = run_cfg.gauge_config("DLSTM", code, run_cfg.seeds[0])
        try:
            data = load_gauge_data(cfg)
            treated, _ = treat_outliers(data, cfg)
            target = build_target(treated, cfg)
        except Exception as error:  # log the gauge, go on
            print(f"SKIP {code}: {error!r}")
            errors.append({"Gauge_ID": code, "seed": None, "error": repr(error)})
            continue
        if gauges:
            first = gauges[0][0]
            assert data.dates.equals(first.dates), f"{code}: dates differ from the other gauges"
            assert (data.split_of_day == first.split_of_day).all(), f"{code}: splits differ"
            assert data.static_names == first.static_names, f"{code}: static inputs differ"
        gauges.append((SimpleNamespace(               # only what the region needs: no polygons
            station_code=data.station_code, gauge_name=data.gauge_name, basin_dir=data.basin_dir,
            dates=data.dates, split_of_day=data.split_of_day, unit_ids=list(data.unit_ids),
            dynamic_raw=data.dynamic_raw, static=data.static, static_names=data.static_names,
            unit_area_km2=data.unit_area_km2, catchment_area_km2=data.catchment_area_km2,
            raw_observed_cms=data.raw_observed_cms, catchment_rain_mm=data.catchment_rain_mm), target))
        ram_headroom(run_cfg, f"loading {code}")
    assert gauges, "no gauge could be loaded"

    first = gauges[0][0]
    counts = np.array([len(d.unit_ids) for d, _ in gauges])
    areas = np.array([d.catchment_area_km2 for d, _ in gauges])
    stack = MiniStack(
        mini_ids=[m for d, _ in gauges for m in d.unit_ids],
        row_gauge=np.repeat(np.arange(len(gauges)), counts),
        row_area_km2=np.concatenate([d.unit_area_km2 for d, _ in gauges]),
        dynamic_raw=np.concatenate([d.dynamic_raw for d, _ in gauges]),
        static=np.concatenate([d.static for d, _ in gauges]).astype("float32"),
        static_names=list(first.static_names),
        offsets=np.concatenate([[0], np.cumsum(counts)[:-1]]), counts=counts)
    region = RegionData(
        basin_dir=first.basin_dir, unit_ids=[d.station_code for d, _ in gauges],
        gauge_names=[d.gauge_name for d, _ in gauges], dates=first.dates, split_of_day=first.split_of_day,
        dynamic_raw=np.zeros((len(gauges), 0, 0), "float32"), static=np.zeros((len(gauges), 0), "float32"),
        static_names=[], unit_area_km2=areas, catchment_area_km2=float(areas.sum()),
        record_cms=np.stack([d.raw_observed_cms for d, _ in gauges]),
        catchment_rain_mm=np.stack([d.catchment_rain_mm for d, _ in gauges]))
    target = RegionTarget(
        observed_cms=np.stack([t.observed_cms for _, t in gauges]),
        has_observation=np.stack([t.has_observation for _, t in gauges]),
        split_masks={name: np.stack([t.split_masks[name] for _, t in gauges]) for name in gauges[0][1].split_masks})
    print(f"\nregion: {region.n_units} gauges, {stack.n_rows} (gauge, mini) rows "
          f"({len(set(stack.mini_ids))} distinct minis) x {region.n_days} days, "
          f"{int(target.split_masks['train'].sum()):,} observed training (gauge, day) pairs")
    return region, target, stack, errors


def make_mini_tensors(stack, region, target, cfg) -> MiniInputs:
    """Forcing of every row (scaled over every row's training days) and statics (scaled across the rows)."""
    dynamic, names = build_dynamic_inputs(
        SimpleNamespace(n_units=stack.n_rows, n_days=region.n_days, dynamic_raw=stack.dynamic_raw), cfg)
    static, dynamic_scaler, static_scaler = stack.static, None, None
    if cfg.scale_inputs:
        dynamic_scaler = StandardScaler().fit(dynamic[:, region.split_of_day == "train"].reshape(-1, dynamic.shape[-1]))
        dynamic = apply_scaler(dynamic, dynamic_scaler)
        if static.shape[-1]:
            static_scaler = StandardScaler().fit(static)
            static = apply_scaler(static, static_scaler)
    print(f"dynamic {tuple(dynamic.shape)} {names} | static {tuple(static.shape)} {stack.static_names}")
    return MiniInputs(
        dynamic_tensor=torch.from_numpy(np.ascontiguousarray(dynamic)),
        static_tensor=torch.from_numpy(np.ascontiguousarray(static)),
        target_tensor=torch.tensor(np.nan_to_num(target.observed_cms), dtype=torch.float32),
        offsets=torch.as_tensor(stack.offsets, dtype=torch.long), counts=torch.as_tensor(stack.counts, dtype=torch.long),
        max_count=int(stack.counts.max()), dynamic_names=names, seq_length=cfg.seq_length,
        dynamic_scaler=dynamic_scaler, static_scaler=static_scaler)


# ----------------------------------------------------------------------------------------------------------
# model, forward over (gauge, day) pairs, memory
# ----------------------------------------------------------------------------------------------------------

def build_region_dlstm(inputs, stack, region, target, cfg, model_class=DiscretizedLSTM):
    """`model.build_model` over the rows: to_cms = A_row / 86.4; the output starts at the mean specific yield over
    the gauges (mm/day), so every gauge starts near its training-mean flow. The linear head keeps PyTorch's start
    (as Kratzert): about the pooled training mean."""
    assert cfg.gauge_aggregation == "area_weighted", "the regional DLSTM needs gauge_aggregation='area_weighted'"
    gauge_to_cms = region.unit_area_km2 / 86.4
    scale = pooled_yield(target, gauge_to_cms) if cfg.output_activation == "linear" else None
    model = model_class(
        n_dynamic=inputs.dynamic_tensor.shape[-1], n_static=inputs.static_tensor.shape[-1],
        hidden_size=cfg.hidden_size, num_layers=cfg.num_layers, head_sizes=cfg.head_sizes, dropout=cfg.dropout,
        gauge_aggregation=cfg.gauge_aggregation, initial_forget_bias=cfg.initial_forget_bias,
        output_activation=cfg.output_activation,
        unit_area_km2=stack.row_area_km2, catchment_area_km2=float(stack.row_area_km2.sum()), output_scale=scale)
    if scale is not None:
        print(f"{sum(p.numel() for p in model.parameters()):,} parameters | linear head on q scaled by "
              f"mean {scale[0]:.2f}, std {scale[1]:.2f} mm/day")
        return model
    mean_yield = float(np.mean([np.mean(target.observed_cms[g, m]) / gauge_to_cms[g]
                                for g, m in enumerate(target.split_masks["train"])]))
    with torch.no_grad():
        bias = np.log(mean_yield) if cfg.output_activation == "exp" else mean_yield + np.log(-np.expm1(-mean_yield))
        model.contribution_head[-1].bias.fill_(float(bias))
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters | output starts at {mean_yield:.2f} mm/day")
    return model


def expand_pairs(gauges, offsets, counts):
    """gauges [B] -> (rows, pair, within) [S]: every mini row of each pair's gauge, its pair and its place there."""
    n = counts[gauges]
    pair = torch.repeat_interleave(torch.arange(len(gauges), device=gauges.device), n)
    within = torch.arange(len(pair), device=gauges.device) - (torch.cumsum(n, 0) - n)[pair]
    return offsets[gauges][pair] + within, pair, within


def pair_discharge(model, inputs, gauges, days):
    """Gauge discharge (m3/s) of the (gauge, day) pairs [B]: the sum of q_i A_i / 86.4 over the gauge's minis.
    The sum runs over a padded [B, max_count] table (deterministic, unlike index_add on the GPU). A linear head
    (Kratzert) is clipped at 0 on the gauge sum in eval mode, not mini by mini, so scoring sums what training summed."""
    rows, pair, within = expand_pairs(gauges, inputs.offsets, inputs.counts)
    x = pair_windows(inputs.dynamic_tensor, inputs.static_tensor, rows, days[pair], inputs.seq_length)
    contribution = model.unit_yield(x, clip=False) * model.to_cms[rows, 0]
    total = contribution.new_zeros(len(gauges), inputs.max_count).index_put((pair, within), contribution).sum(1)
    return total if model.training or model.output_activation != "linear" else total.clamp(min=0)


def plan_chunks(n_seqs, cap):
    """Split pairs (n_seqs sequences each, in order) into consecutive chunks of at most `cap` sequences."""
    chunks, start, used = [], 0, 0
    for i, n in enumerate(n_seqs):
        if used + n > cap and i > start:
            chunks.append(np.arange(start, i))
            start, used = i, 0
        used += n
    chunks.append(np.arange(start, len(n_seqs)))
    return chunks


def memory_budget(run_cfg) -> dict:
    """GPU: cap this process at min(gpu_max_gb, free - gpu_reserve_gb, any cap already set, e.g. by the server)
    (call before anything goes to the GPU). The cap is never raised. CPU: nothing to cap here; RAM is checked
    with ram_headroom."""
    if DEVICE.type != "cuda":
        return {"device": "cpu", "ram_reserve_gb": run_cfg.ram_reserve_gb}
    free, total = torch.cuda.mem_get_info(DEVICE)
    index = DEVICE.index if DEVICE.index is not None else torch.cuda.current_device()   # needs an index, not "cuda"
    existing = torch.cuda.get_per_process_memory_fraction(index) * total                # 1.0 x total when unset
    budget = min(run_cfg.gpu_max_gb * GB, free - run_cfg.gpu_reserve_gb * GB, existing)
    if budget <= 0:
        raise SystemExit(f"only {free / GB:.1f} GB of GPU memory free; {run_cfg.gpu_reserve_gb:g} GB must stay free")
    torch.cuda.set_per_process_memory_fraction(budget / total, index)
    print(f"GPU {torch.cuda.get_device_name(DEVICE)}: {free / GB:.1f} of {total / GB:.1f} GB free, cap already set "
          f"{existing / GB:.1f} GB -> this run may use {budget / GB:.1f} GB")
    return {"device": "cuda", "gpu_free_gb": round(free / GB, 2), "gpu_total_gb": round(total / GB, 2),
            "gpu_cap_before_gb": round(existing / GB, 2),
            "gpu_budget_gb": round(budget / GB, 2), "gpu_reserve_gb": run_cfg.gpu_reserve_gb,
            "gpu_max_gb": run_cfg.gpu_max_gb, "ram_reserve_gb": run_cfg.ram_reserve_gb}


def probe_pass(model, inputs, cfg, n) -> int:
    """GPU memory (bytes) of one training forward + backward of n random (row, day) sequences, above what was
    allocated before. Raises torch.cuda.OutOfMemoryError when n does not fit under the cap."""
    model.train()
    torch.cuda.synchronize(DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    before = torch.cuda.memory_allocated(DEVICE)
    try:
        rows = torch.randint(inputs.dynamic_tensor.shape[0], (n,), device=DEVICE)
        days = torch.randint(cfg.seq_length - 1, inputs.dynamic_tensor.shape[1], (n,), device=DEVICE)
        windows = pair_windows(inputs.dynamic_tensor, inputs.static_tensor, rows, days, cfg.seq_length)
        model.unit_yield(windows).sum().backward()
        torch.cuda.synchronize(DEVICE)
        return torch.cuda.max_memory_allocated(DEVICE) - before
    finally:
        model.zero_grad(set_to_none=True)


def bytes_per_sequence(model, inputs, cfg) -> float:
    """Training memory of one (row, day) sequence: measured on the GPU (forward + backward of PROBE_SEQUENCES),
    estimated on the CPU (input window + ~12 H floats per step and layer kept for the backward pass)."""
    width = inputs.dynamic_tensor.shape[-1] + inputs.static_tensor.shape[-1]
    if DEVICE.type != "cuda":
        return 4.0 * cfg.seq_length * (2 * width + 12 * cfg.hidden_size * cfg.num_layers)
    return probe_pass(model, inputs, cfg, PROBE_SEQUENCES) / PROBE_SEQUENCES


def confirm_chunk(model, inputs, cfg, chunk) -> int:
    """The estimate scales the PROBE_SEQUENCES probe linearly, but cuDNN's memory for a large batch can be more
    than that (and needs large contiguous blocks). Run one real forward + backward of `chunk` sequences under the
    cap; on out of memory try 3/4 of it, down to one gauge's minis. -> the largest size tried that fit."""
    while True:
        try:
            peak = probe_pass(model, inputs, cfg, chunk)
            break
        except torch.cuda.OutOfMemoryError:
            if chunk <= inputs.max_count:
                raise SystemExit(f"one gauge's {inputs.max_count} minis do not fit in the GPU budget: "
                                 f"free memory, raise --gpu-max-gb or lower --hidden-size") from None
        torch.cuda.empty_cache()                                 # after the except: the failed graph is gone
        smaller = max(inputs.max_count, chunk * 3 // 4)
        print(f"  a chunk of {chunk} sequences runs out of GPU memory: trying {smaller}")
        chunk = smaller
    torch.cuda.empty_cache()
    print(f"checked on the GPU: a chunk of {chunk} sequences peaks at {peak / GB:.1f} GB")
    return chunk


def chunk_size(run_cfg, model, inputs, cfg, budget) -> int:
    """Sequences per chunk: CHUNK_SAFETY x the free budget / bytes per sequence, at least one gauge's minis; on the
    GPU then confirmed by one real pass of that size (confirm_chunk)."""
    per_sequence = bytes_per_sequence(model, inputs, cfg)
    if DEVICE.type == "cuda":
        params = sum(p.numel() * p.element_size() for p in model.parameters())
        headroom = budget["gpu_budget_gb"] * GB - torch.cuda.memory_allocated(DEVICE) - 3 * params  # grads + Adam
    else:
        headroom = ram_headroom(run_cfg, "sizing the chunks")
    most = cfg.batch_size * inputs.max_count                     # a whole batch never needs more
    chunk = int(min(most, CHUNK_SAFETY * headroom / per_sequence))
    if chunk < inputs.max_count:
        raise SystemExit(f"memory for {chunk} sequences per chunk, but one gauge has {inputs.max_count} minis: "
                         f"free memory or lower --hidden-size")
    print(f"memory: {per_sequence / 2 ** 20:.1f} MB per sequence, {headroom / GB:.1f} GB headroom -> "
          f"{chunk} sequences per chunk")
    return confirm_chunk(model, inputs, cfg, chunk) if DEVICE.type == "cuda" else chunk


# ----------------------------------------------------------------------------------------------------------
# training and prediction
# ----------------------------------------------------------------------------------------------------------

def predict_region_dlstm(model, inputs, days, chunk_seqs):
    """Eval-mode gauge discharge [G, T] (m3/s) on `days`, NaN elsewhere."""
    days = np.asarray(days)
    assert days.min() >= inputs.seq_length - 1, "a target day has no full input window"
    n_gauges, n_days = inputs.target_tensor.shape
    counts = inputs.counts.cpu().numpy()
    device = inputs.dynamic_tensor.device
    predicted = np.full((n_gauges, n_days), np.nan)
    model.eval()
    with torch.no_grad():
        for g in range(n_gauges):
            per_call = max(1, min(chunk_seqs, PREDICT_SEQUENCES) // int(counts[g]))   # days per call
            for batch in np.array_split(days, max(1, int(np.ceil(len(days) / per_call)))):
                gauges = torch.full((len(batch),), g, dtype=torch.long, device=device)
                q = pair_discharge(model, inputs, gauges, torch.from_numpy(batch).to(device))
                predicted[g, batch] = q.cpu().numpy()
    return predicted


def fit_region_dlstm(model, inputs, target, cfg, epochs, weights, gauge_to_cms, loss_name, chunk_seqs,
                     checkpoint=None):
    """Train for exactly `epochs` epochs on every observed training (gauge, day) pair; keep the final epoch.
    Each batch of `cfg.batch_size` pairs runs in chunks of at most `chunk_seqs` sequences, gradients accumulated;
    out of GPU memory, the batch is redone in smaller chunks and the smaller size is kept from then on (history
    column chunk_seqs, so the caller can keep it too). Every `cfg.train_eval_every` epochs and after the last, logs
    the training NSE over gauges. -> (model, history).
    `checkpoint`: a Checkpoint, written after every epoch; training continues after the epoch it holds."""
    train_mask = target.split_masks["train"]
    test_mask = target.split_masks.get("test")
    assert test_mask is None or not (train_mask & test_mask).any(), "training days overlap the test split"
    eval_days = np.flatnonzero(train_mask.any(0))
    device = inputs.dynamic_tensor.device
    model.to(device)
    to_cms = torch.as_tensor(gauge_to_cms, dtype=torch.float32, device=device)          # [G]
    observed_mm = inputs.target_tensor / to_cms[:, None]                                 # [G, T]
    weight = torch.as_tensor(weights, device=device)
    counts = inputs.counts.cpu().numpy()
    pairs = np.argwhere(train_mask)                                                      # [P, 2] (gauge, day)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_at(cfg.lr_schedule, 1), weight_decay=cfg.weight_decay)

    history, start_time, first_epoch = [], time.time(), 1
    state = checkpoint.load() if checkpoint else None
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, first_epoch = state["history"], state["epoch"] + 1
        start_time -= history[-1]["seconds"]
        chunk_seqs = min(chunk_seqs, state["chunk_seqs"])
        torch.set_rng_state(state["rng"])                       # the same batches and dropout as without the stop
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        print(f"continuing after epoch {state['epoch']}, from {checkpoint.path.name}")
    print(f"{len(pairs):,} training pairs | batch {cfg.batch_size} | ~{counts[pairs[:, 0]].mean():.0f} minis per "
          f"pair | chunks of <= {chunk_seqs} sequences | seq_length {cfg.seq_length} | "
          f"{int(np.ceil(len(pairs) / cfg.batch_size))} steps/epoch | {epochs} epochs | loss {loss_name} | "
          f"lr {cfg.lr_schedule} | weight decay {cfg.weight_decay} | device {device}")
    for epoch in range(first_epoch, epochs + 1):
        set_lr(optimizer, lr_at(cfg.lr_schedule, epoch))
        model.train()
        losses = []
        order = torch.randperm(len(pairs)).numpy()
        for first in range(0, len(pairs), cfg.batch_size):
            batch = pairs[order[first:first + cfg.batch_size]]
            while True:                       # out of GPU memory (fragmentation): smaller chunks, same batch again
                optimizer.zero_grad()
                batch_loss, out_of_memory = 0.0, False
                try:
                    for chunk in plan_chunks(counts[batch[:, 0]], chunk_seqs):
                        g = torch.from_numpy(batch[chunk, 0]).to(device)
                        d = torch.from_numpy(batch[chunk, 1]).to(device)
                        predicted_mm = pair_discharge(model, inputs, g, d) / to_cms[g]
                        loss = region_loss(loss_name, predicted_mm, observed_mm[g, d], to_cms[g], weight[g])
                        loss = loss * (len(chunk) / len(batch))           # the chunk's share of the batch mean
                        loss.backward()
                        batch_loss += loss.item()
                except torch.cuda.OutOfMemoryError:
                    if chunk_seqs <= inputs.max_count:                    # one gauge per chunk already
                        raise
                    out_of_memory = True
                if not out_of_memory:
                    break
                predicted_mm = loss = None                                # drop the failed graph, then the cache
                optimizer.zero_grad(set_to_none=True)
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()
                chunk_seqs = max(inputs.max_count, chunk_seqs * 3 // 4)
                print(f"  out of GPU memory: this batch again, in chunks of <= {chunk_seqs} sequences from now on")
            nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            losses.append(batch_loss)

        scored = {"median_train_nse": np.nan, "mean_train_nse": np.nan, "median_train_mae": np.nan}
        if eval_due(epoch, epochs, cfg.train_eval_every):
            train_scores = gauge_metrics(predict_region_dlstm(model, inputs, eval_days, chunk_seqs), target, "train")
            gauge_nse, gauge_mae = train_scores["nse"].to_numpy(), train_scores["mae"].to_numpy()
            scored = {"median_train_nse": float(np.nanmedian(gauge_nse)),
                      "mean_train_nse": float(np.nanmean(gauge_nse)),
                      "median_train_mae": float(np.nanmedian(gauge_mae))}
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **scored,
                        "lr": optimizer.param_groups[0]["lr"], "chunk_seqs": chunk_seqs,
                        "seconds": round(time.time() - start_time, 1)})
        nse_text = ("(not scored)" if np.isnan(scored["median_train_nse"]) else
                    f"train NSE median {scored['median_train_nse']:6.3f}, mean {scored['mean_train_nse']:6.3f}")
        print(f"  epoch {epoch:3d} | loss {history[-1]['loss']:8.4f} | {nse_text} | {time.time() - start_time:5.0f}s"
              f"{gpu_use_text()}")
        if checkpoint:
            checkpoint.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "history": history, "chunk_seqs": chunk_seqs, "rng": torch.get_rng_state(),
                             "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None})
    return model, pd.DataFrame(history)


def gpu_use_text() -> str:
    """' | GPU: this run <peak reserved> GB (cap <cap>), card <used> of <total> GB': this run's own memory (what the
    cap limits) next to the whole card's, which also counts other processes and CUDA's own context."""
    if DEVICE.type != "cuda":
        return ""
    free, total = torch.cuda.mem_get_info(DEVICE)
    index = DEVICE.index if DEVICE.index is not None else torch.cuda.current_device()
    cap = torch.cuda.get_per_process_memory_fraction(index) * total
    return (f" | GPU: this run {torch.cuda.max_memory_reserved(DEVICE) / GB:.1f} GB (cap {cap / GB:.1f}), "
            f"card {(total - free) / GB:.1f} of {total / GB:.1f} GB")


# ----------------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------------

# not part of what a seed's weights depend on: memory limits, folders, which other seeds run
NOT_TRAINING_SETTINGS = ("resume", "seeds", "gpu_reserve_gb", "gpu_max_gb", "ram_reserve_gb", "chunk_seqs", "memory",
                         "memory_note", "outputs_dir", "torch", "device")


def write_flushed(path, write):
    """`write(temporary path)`, flush to disk, rename to `path`: a crash never leaves half a file under `path`."""
    partial = f"{path}.partial"
    write(partial)
    with open(partial, "r+b") as f:
        os.fsync(f.fileno())
    os.replace(partial, path)


class Checkpoint:
    """The state of a seed in training after its last epoch, in <stem>_checkpoint.pt, and after the epoch before in
    <stem>_checkpoint_previous.pt, in case a power cut damages the last one."""

    def __init__(self, stem, settings):
        self.path, self.previous = Path(f"{stem}_checkpoint.pt"), Path(f"{stem}_checkpoint_previous.pt")
        self.settings = settings

    def save(self, state):
        if self.path.exists():
            os.replace(self.path, self.previous)
        write_flushed(self.path, lambda p: torch.save({**state, "settings": self.settings}, p))

    def load(self):
        """The newest readable state, or None. Stops when it was trained with other settings."""
        for path in (self.path, self.previous):
            if not path.exists():
                continue
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
            except Exception as error:
                print(f"cannot read {path.name}: {error!r}")
                continue
            stop_if_changed(path, state["settings"], self.settings)
            return state
        return None

    def remove(self):
        for path in (self.path, self.previous):
            path.unlink(missing_ok=True)


def stop_if_changed(path, old, new):
    changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    if changed:
        raise SystemExit(f"{path} was trained with other settings ({changed}): move the folder away first")


def save_seed(stem, model, history, settings):
    """Weights and history of a finished seed; last the marker `_done.json` with the settings it was trained with."""
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    write_flushed(f"{stem}_final.pt", lambda p: torch.save(weights, p))
    write_flushed(f"{stem}_history.csv", lambda p: history.to_csv(p, index=False))
    write_flushed(f"{stem}_done.json", lambda p: write_json(p, settings))


def load_seed(stem, settings):
    """(weights, history) of a seed that save_seed finished; None if there is none or its files are damaged (the seed
    is trained again). Stops when it was trained with other settings."""
    try:
        done = json.loads(Path(f"{stem}_done.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    stop_if_changed(f"{stem}_final.pt", done, settings)
    try:
        return (torch.load(f"{stem}_final.pt", map_location="cpu", weights_only=True),
                pd.read_csv(f"{stem}_history.csv"))
    except Exception as error:
        print(f"cannot read the saved seed {stem}: {error!r}; training it again")
        return None


def train_region_dlstm(run_cfg: RegionDLSTMRunConfig) -> pd.DataFrame:
    """Load the region once; per seed train, then predict the train and test days once with the final weights.
    Writes weights, the two metrics files, test predictions and plots. With `run_cfg.resume` a seed finished by an
    earlier, interrupted start is loaded instead of trained, and an unfinished one continues after its last epoch."""
    selected_path = run_cfg.run_dir / SELECTED_FILE
    if not selected_path.exists():
        raise SystemExit(f"{selected_path} not found: run --phase select first")
    gauge_ids = pd.read_csv(selected_path, dtype={"station_code": str})["station_code"].tolist()
    seeds_path, ens_path = run_cfg.metrics_path("DLSTM", "seeds"), run_cfg.metrics_path("DLSTM", "ens")
    for path in (seeds_path, ens_path):
        remove_stale(path)
    budget = memory_budget(run_cfg)                                  # before anything goes to the GPU

    data, target, stack, errors = load_mini_region(run_cfg, gauge_ids)
    cfg = replace(run_cfg.gauge_config("DLSTM", data.unit_ids[0], run_cfg.seeds[0]), station_code="regional")
    inputs = make_mini_tensors(stack, data, target, cfg)
    stack.dynamic_raw = None                                         # scaled copy kept; free the raw one
    ram_headroom(run_cfg, "building the inputs")
    inputs = inputs.to(DEVICE)
    gauge_to_cms = data.unit_area_km2 / 86.4
    weights = loss_weights(target, gauge_to_cms, cfg.output_activation)

    seed_everything(run_cfg.seeds[0])                                # a throwaway model sizes the chunks
    probe = build_region_dlstm(inputs, stack, data, target, cfg, run_cfg.model_class).to(DEVICE)
    chunk_seqs = chunk_size(run_cfg, probe, inputs, cfg, budget)
    del probe
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    settings = {
        **{f.name: getattr(run_cfg, f.name) for f in fields(run_cfg)},
        "availability_period": run_cfg.availability_period, "dynamic_inputs": inputs.dynamic_names,
        "static_inputs": stack.static_names, "lr_schedule": cfg.lr_schedule,
        "initial_forget_bias": cfg.initial_forget_bias, "gradient_clip_norm": cfg.gradient_clip_norm,
        "gauges": data.unit_ids, "n_rows": stack.n_rows, "chunk_seqs": chunk_seqs, "memory": budget,
        "memory_note": "each batch of (gauge, day) pairs is split into chunks of whole pairs of at most chunk_seqs "
                       "mini sequences, gradients accumulated over the chunks (same gradient as the whole batch)",
        "torch": torch.__version__, "device": str(DEVICE)}
    write_json(run_cfg.run_dir / "training_config.json", settings)
    seed_settings = json.loads(json.dumps({k: v for k, v in settings.items() if k not in NOT_TRAINING_SETTINGS},
                                          default=str))
    saved = {seed: load_seed(run_cfg.stem(seed), seed_settings) for seed in run_cfg.seeds} if run_cfg.resume else {}
    after_warmup = np.arange(data.n_days) >= cfg.warmup_days
    days = np.flatnonzero(np.isin(data.split_of_day, ["train", "test"]) & after_warmup)
    test_days = days[data.split_of_day[days] == "test"]
    thresholds = [flow_thresholds(target.observed_cms[g], target.split_masks["train"][g],
                                  cfg.low_flow_percentile, cfg.high_flow_percentile) for g in range(data.n_units)]
    pd.DataFrame({"Gauge_ID": [data.unit_ids[g] for g in stack.row_gauge], "mini_id": stack.mini_ids,
                  "area_km2": stack.row_area_km2.round(3),
                  **{name: stack.static[:, j] for j, name in enumerate(stack.static_names)}}
                 ).to_csv(f"{run_cfg.stem()}_rows.csv", index=False)
    write_json(f"{run_cfg.stem()}_config.json", {
        "model_name": run_cfg.model_label, "basin": run_cfg.basin, "loss": run_cfg.loss, "epochs": run_cfg.epochs,
        "seq_length": cfg.seq_length, "seeds": list(run_cfg.seeds), "gauges": data.unit_ids,
        "gauge_names": data.gauge_names, "area_km2": data.unit_area_km2.tolist(),
        "n_minis": dict(zip(data.unit_ids, stack.counts.tolist())), "nse_star_weights": weights.tolist(),
        "n_train_pairs": int(target.split_masks["train"].sum()),
        "n_test_obs": dict(zip(data.unit_ids, target.split_masks["test"].sum(1).tolist())),
        "flow_thresholds_cms": dict(zip(data.unit_ids, [{"low": lo, "high": hi} for lo, hi in thresholds])),
        "dynamic_inputs": inputs.dynamic_names, "static_inputs": stack.static_names,
        "dynamic_scaler": ({"mean": inputs.dynamic_scaler.mean_.tolist(), "scale": inputs.dynamic_scaler.scale_.tolist()}
                           if inputs.dynamic_scaler is not None else None),
        "static_scaler": ({"mean": inputs.static_scaler.mean_.tolist(), "scale": inputs.static_scaler.scale_.tolist()}
                          if inputs.static_scaler is not None else None),
        "chunk_seqs": chunk_seqs, "skipped_gauges": errors,
        "note": "final-epoch weights; no validation set; the train and test days are predicted once after "
                "training, for metrics only. Rows (gauge, mini) and their raw statics: _rows.csv. Stage 2: drop "
                "the to_cms buffer, load into a single-gauge DLSTM, scale inputs with the saved scalers.",
        "config": vars(cfg)})

    names = dict(zip(data.unit_ids, data.gauge_names))
    areas = dict(zip(data.unit_ids, data.unit_area_km2.round(1)))
    n_seeds = len(run_cfg.seeds)
    predictions, hnse, histories = {}, {}, {}
    print(f"\ntraining {run_cfg.model_label} on {data.n_units} gauges ({stack.n_rows} mini rows) x seeds "
          f"{list(run_cfg.seeds)}: {cfg.num_layers} x {cfg.hidden_size} LSTM, dropout {cfg.dropout}, "
          f"{run_cfg.epochs} epochs, batch {cfg.batch_size} pairs, train {run_cfg.train_period}; test "
          f"{run_cfg.test_period} predicted once after training, device {DEVICE}")
    for i, seed in enumerate(run_cfg.seeds, 1):
        print(f"\n=== seed {seed} (s{i}) ===")
        try:
            seed_everything(seed)
            model = build_region_dlstm(inputs, stack, data, target, replace(cfg, random_seed=seed),
                                       run_cfg.model_class)
            if saved.get(seed):
                model.load_state_dict(saved[seed][0])
                model, history = model.to(DEVICE), saved[seed][1]
                print(f"seed {seed} was already trained: weights loaded")
            else:
                remove_stale(f"{run_cfg.stem(seed)}_done.json")          # its files are about to be replaced
                checkpoint = Checkpoint(run_cfg.stem(seed), seed_settings) if run_cfg.resume else None
                model, history = fit_region_dlstm(model, inputs, target, cfg, run_cfg.epochs, weights, gauge_to_cms,
                                                  run_cfg.loss, chunk_seqs, checkpoint)
                save_seed(run_cfg.stem(seed), model, history, seed_settings)
                if checkpoint:
                    checkpoint.remove()
            if "chunk_seqs" in history:                                  # not in the history of an older run
                chunk_seqs = min(chunk_seqs, int(history["chunk_seqs"].iloc[-1]))    # smaller after out of memory
        except Exception as error:
            print(f"FAILED seed {seed}: {error!r}")
            errors.append({"Gauge_ID": None, "seed": seed, "error": repr(error)})
            continue
        histories[seed] = history
        hnse[i] = best_epoch(history, "median_train_nse")
        predictions[i] = predict_region_dlstm(model, inputs, days, chunk_seqs)    # the only run over the test days
        if DEVICE.type == "cuda":
            print(f"peak GPU memory {torch.cuda.max_memory_allocated(DEVICE) / GB:.2f} GB "
                  f"(budget {budget['gpu_budget_gb']} GB)")
        del model
        rows, _ = region_rows(data, target, {i: predictions[i]}, hnse, thresholds)
        for split in ("train", "test"):
            print(f"seed {seed}: {split} median over gauges: " + ", ".join(
                f"{m} {np.nanmedian([r[f'{split}_{m}_s{i}'] for r in rows.values()]):.3f}"
                for m in ("nse", "mae", "pbias")))
        rows, _ = region_rows(data, target, predictions, hnse, thresholds)
        write_metrics(seeds_path, ens_path, metrics_table(gauge_ids, names, areas, rows, n_seeds), n_seeds,
                      errors)                                                     # after every seed

    if not predictions:
        raise SystemExit("every seed failed; see the messages above")
    rows, ensemble = region_rows(data, target, predictions, hnse, thresholds)
    table = metrics_table(gauge_ids, names, areas, rows, n_seeds)
    write_metrics(seeds_path, ens_path, table, n_seeds, errors)
    write_predictions(run_cfg, data, target, predictions, ensemble, test_days)
    write_plots(run_cfg, data, table, histories, ensemble, test_days)
    print(f"\nwrote {seeds_path.name} and {ens_path.name} ({data.n_units} gauges, {len(errors)} errors)")
    print(f"seed ensemble, median over gauges: {median_line(table)}")
    return table


# ----------------------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------------------

def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    defaults = RegionDLSTMRunConfig()
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--loss", choices=LOSS_NAMES, default=defaults.loss)
    own.add_argument("--gpu-max-gb", type=float, default=defaults.gpu_max_gb,
                     help="most GPU memory this run uses (default %(default)s)")
    own_args, rest = own.parse_known_args(argv)
    phase, base = parse_args(rest, defaults=defaults)                # also --gpu-reserve-gb, --ram-reserve-gb
    settings = {f.name: getattr(base, f.name) for f in fields(base)}
    settings["models"] = ("DLSTM",)
    run_cfg = RegionDLSTMRunConfig(**settings, loss=own_args.loss, gpu_max_gb=own_args.gpu_max_gb)
    print(f"{run_cfg.model_label} -> {run_cfg.run_dir} | device {DEVICE}")
    if phase in ("select", "all"):
        select_gauges(run_cfg)
    if phase in ("train", "all"):
        train_region_dlstm(run_cfg)


if __name__ == "__main__":
    main()
