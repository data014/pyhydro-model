"""Model inputs: the daily forcing (optional antecedent precipitation indices), scaling, torch tensors.

No calendar inputs: the model sees the forcing of the previous `seq_length` days (training.windows).
Scaling is `sklearn.preprocessing.StandardScaler` (z = (x - mean) / std, population std; a constant column
gets std 1). Dynamic features are fitted on **training days only**, over all nodes; statics across the nodes.
The target is never scaled.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.signal import lfilter
from sklearn.preprocessing import StandardScaler


def antecedent_index(array, k, spinup_days=365):
    """API(d) = P(d) + k API(d-1) along time (Kohler & Linsley 1951). Causal. The index starts at the steady state
    of the first `spinup_days` mean, mean / (1 - k), so even a slow index (k -> 1) is realistic from day 1."""
    api_before = array[:, :spinup_days].mean(axis=1, keepdims=True) / (1 - k)              # API(-1), [N, 1]
    return lfilter([1.0], [1.0, -k], array, axis=1, zi=k * api_before)[0]


def build_dynamic_inputs(data, cfg):
    """Forcing (+ optional API of `cfg.api_columns`) -> ([N, T, Fd] float32, ordered names)."""
    n_units, n_days = data.n_units, data.n_days
    by_name = {name: data.dynamic_raw[..., j] for j, name in enumerate(cfg.dynamic_feature_names)}
    names = list(cfg.dynamic_feature_names)

    for column in cfg.api_columns if cfg.api_k else []:
        for k in cfg.api_k:
            by_name[f"{column}_api{k}"] = antecedent_index(by_name[column], k)
            names.append(f"{column}_api{k}")

    dynamic = np.stack([by_name[name] for name in names], axis=-1).astype("float32")   # [N, T, Fd]
    assert dynamic.shape == (n_units, n_days, len(names))
    return dynamic, names


def apply_scaler(array, scaler):
    """Scale the last axis of `array` ([..., F]) with a fitted StandardScaler -> float32."""
    return scaler.transform(array.reshape(-1, array.shape[-1])).reshape(array.shape).astype("float32")


@dataclass
class ModelInputs:
    dynamic_tensor: torch.Tensor        # [N, T, Fd], scaled if cfg.scale_inputs
    static_tensor: torch.Tensor         # [N, Fs], scaled if cfg.scale_inputs; Fs = 0 when statics are off
    target_tensor: torch.Tensor         # [T] m3/s, unobserved days zero-filled (the mask ignores them)
    train_mask_tensor: torch.Tensor     # [T] 1.0 on observed training days with a full input window
    dynamic_names: list
    seq_length: int                     # input window: day d is predicted from days d - seq_length + 1 .. d
    dynamic_scaler: StandardScaler = None   # fitted on training days; None when cfg.scale_inputs is False
    static_scaler: StandardScaler = None    # fitted across the nodes; None when off or no statics


def make_tensors(data, target, cfg) -> ModelInputs:
    dynamic, names = build_dynamic_inputs(data, cfg)
    static = data.static
    dynamic_scaler = static_scaler = None
    if cfg.scale_inputs:
        train_rows = dynamic[:, data.split_of_day == "train"].reshape(-1, dynamic.shape[-1])   # training days only
        dynamic_scaler = StandardScaler().fit(train_rows)
        dynamic = apply_scaler(dynamic, dynamic_scaler)
        if static.shape[-1]:
            static_scaler = StandardScaler().fit(static)                                # across the nodes
            static = apply_scaler(static, static_scaler)
    dynamic_tensor = torch.from_numpy(np.ascontiguousarray(dynamic))
    static_tensor = torch.from_numpy(np.ascontiguousarray(static))
    print(f"{len(names)} dynamic inputs: {names if len(names) <= 12 else names[:5] + ['...'] + names[-2:]}")
    static_max = f"{static_tensor.abs().max():.1f}" if static_tensor.numel() else "n/a (statics off)"
    print(f"dynamic {tuple(dynamic.shape)} | static {tuple(static_tensor.shape)} | scaled: {cfg.scale_inputs} | "
          f"max |x| dynamic {dynamic_tensor.abs().max():.1f}, static {static_max}")
    return ModelInputs(
        dynamic_tensor=dynamic_tensor, static_tensor=static_tensor,
        target_tensor=torch.tensor(np.nan_to_num(target.observed_cms), dtype=torch.float32),
        train_mask_tensor=torch.tensor(target.split_masks["train"], dtype=torch.float32),
        dynamic_names=names, seq_length=cfg.seq_length,
        dynamic_scaler=dynamic_scaler, static_scaler=static_scaler)


def _pick_sample(data, cfg, unit_id, date, seed):
    """-> (unit row, day index): given, or a random observed day with a full input window in a random unit."""
    rng = np.random.default_rng(seed)
    if date is None:
        candidates = np.flatnonzero(data.raw_has_observation & (np.arange(data.n_days) >= cfg.warmup_days))
        day = int(rng.choice(candidates))
    else:
        day = int(data.dates.get_loc(pd.Timestamp(date)))
    row = data.row_of_unit_id[unit_id] if unit_id is not None else int(rng.integers(data.n_units))
    return row, day


def sample_input_row(data, cfg, unit_id=None, date=None, seed=0) -> pd.DataFrame:
    """One unscaled model-input row: the dynamic features of one (unit, day), the unit's statics, and the
    gauge discharge of that same day (the target whose window ends on this day's forcing).
    Defaults to a random observed day with a full input window in a random unit."""
    dynamic, names = build_dynamic_inputs(data, cfg)             # unscaled, [N, T, Fd]
    row, day = _pick_sample(data, cfg, unit_id, date, seed)
    sample = {"unit_id": data.unit_ids[row], "date": data.dates[day].date(), "split": data.split_of_day[day],
              **dict(zip(names, dynamic[row, day]))}
    sample.update(zip(data.static_names, data.static[row]))
    sample["target_discharge_cms"] = data.raw_observed_cms[day] if data.raw_has_observation[day] else np.nan
    return pd.DataFrame([sample])


def model_input_table(inputs, data, cfg) -> pd.DataFrame:
    """Everything the model receives, one row per (unit, day), after scaling. Inspect it with `.sample()`.

    Statics repeat on every day of a unit. `target_discharge_cms` is the gauge discharge on `date` (never
    scaled): the forcing of day t is the last step of the window that predicts day t."""
    n_units, n_days, n_dynamic = inputs.dynamic_tensor.shape
    table = pd.DataFrame(inputs.dynamic_tensor.reshape(-1, n_dynamic).numpy(), columns=inputs.dynamic_names)
    table.insert(0, "unit_id", np.repeat(data.unit_ids, n_days))
    table.insert(1, "date", np.tile(data.dates, n_units))
    if inputs.static_tensor.shape[-1]:
        table[data.static_names] = np.repeat(inputs.static_tensor.numpy(), n_days, axis=0)
    observed = np.where(data.raw_has_observation, data.raw_observed_cms, np.nan)
    table["target_discharge_cms"] = np.tile(observed, n_units)
    return table
