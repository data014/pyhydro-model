"""Model inputs: the daily forcing (optional rain lags / rolling means, rain-window sums and the Antecedent
Precipitation Index, see `PRECIP_WINDOW_PRESETS` / `api_*` in settings), scaling, torch tensors.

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

from .settings import PRECIP_WINDOW_PRESETS


def shift_by_days(array, days):
    """Shift right along time by `days`; the leading days repeat day 0. Causal: a
    value at t only ever comes from t-days, so no future information leaks back."""
    shifted = np.empty_like(array)
    shifted[:, days:] = array[:, :-days]
    shifted[:, :days] = array[:, :1]
    return shifted


def rolling_mean(array, days):
    """Mean over the last `days` days, today included. Causal; the first days average what exists."""
    csum = np.cumsum(array, axis=1, dtype="float64")
    out = csum.copy()
    out[:, days:] -= csum[:, :-days]
    return out / np.minimum(np.arange(1, array.shape[1] + 1), days)


def window_sum(array, first_lag, last_lag):
    """Sum over lags first_lag .. last_lag, where lag 1 is day t itself: days t - last_lag + 1 .. t - first_lag + 1.
    Causal; the first days sum what exists (days before the record count as 0)."""
    n_days = array.shape[1]
    csum = np.zeros((array.shape[0], n_days + 1))
    csum[:, 1:] = np.cumsum(array, axis=1, dtype="float64")      # csum[:, i] = sum of days < i
    t = np.arange(n_days)
    end = np.clip(t - first_lag + 2, 0, None)                     # exclusive
    start = np.clip(t - last_lag + 1, 0, None)
    return csum[:, end] - csum[:, start]


def antecedent_precipitation_index(array, k):
    """API_t = P_t + k * API_{t-1}, run once in time order over the whole record (API before day 0 = 0), so it
    carries over the split boundaries. Same units as P (mm)."""
    return lfilter([1.0], [1.0, -k], np.asarray(array, dtype="float64"), axis=1)


def build_dynamic_inputs(data, cfg):
    """Forcing (+ optional lags / rolling means, rain windows, API) -> ([N, T, Fd] float32, ordered names).
    With a rain-window preset on, the raw `cfg.precip_column` is replaced by the windows (P_1 is that column)."""
    n_units, n_days = data.n_units, data.n_days
    by_name = {name: data.dynamic_raw[..., j] for j, name in enumerate(cfg.dynamic_feature_names)}
    windows = PRECIP_WINDOW_PRESETS[cfg.precip_window_preset] if cfg.precip_window_preset else {}
    names = [name for name in cfg.dynamic_feature_names if not (windows and name == cfg.precip_column)]

    for column in cfg.lagged_columns:
        for days in cfg.lag_days:
            by_name[f"{column}_lag{days}"] = shift_by_days(by_name[column], days)
            names.append(f"{column}_lag{days}")
        for days in cfg.rolling_mean_days:
            by_name[f"{column}_mean{days}d"] = rolling_mean(by_name[column], days)
            names.append(f"{column}_mean{days}d")

    if windows or cfg.api_enabled:
        rain = by_name[cfg.precip_column]
    for name, (first_lag, last_lag) in windows.items():
        by_name[name] = window_sum(rain, first_lag, last_lag)
        names.append(name)
    if cfg.api_enabled:
        by_name["API"] = antecedent_precipitation_index(rain, cfg.api_decay)
        names.append("API")

    dynamic = np.stack([by_name[name] for name in names], axis=-1).astype("float32")   # [N, T, Fd]
    assert dynamic.shape == (n_units, n_days, len(names))
    window_lags = [last_lag for _, last_lag in windows.values()]
    assert max(cfg.lag_days + cfg.rolling_mean_days + window_lags, default=0) < cfg.seq_length, \
        "a lag or window reaches past the input window"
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
    seq_length: int                     # input window: day d is predicted from days d - seq_length .. d - 1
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
    print(f"{len(names)} dynamic inputs: {names}")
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
        candidates = np.flatnonzero(data.raw_has_observation & (np.arange(data.n_days) >= cfg.seq_length))
        day = int(rng.choice(candidates))
    else:
        day = int(data.dates.get_loc(pd.Timestamp(date)))
    row = data.row_of_unit_id[unit_id] if unit_id is not None else int(rng.integers(data.n_units))
    return row, day


def sample_input_row(data, cfg, unit_id=None, date=None, seed=0) -> pd.DataFrame:
    """One unscaled model-input row: the dynamic features of one (unit, day), the unit's statics, and the
    gauge discharge of the next day (the target that this day's forcing feeds, as the last step of its window).
    Defaults to a random observed day with a full input window in a random unit."""
    dynamic, names = build_dynamic_inputs(data, cfg)             # unscaled, [N, T, Fd]
    row, day = _pick_sample(data, cfg, unit_id, date, seed)
    sample = {"unit_id": data.unit_ids[row], "date": data.dates[day].date(), "split": data.split_of_day[day],
              **dict(zip(names, dynamic[row, day]))}
    sample.update(zip(data.static_names, data.static[row]))
    nxt = day + 1
    sample["next_day_discharge_cms"] = (data.raw_observed_cms[nxt] if nxt < data.n_days
                                        and data.raw_has_observation[nxt] else np.nan)
    return pd.DataFrame([sample])


def model_input_table(inputs, data, cfg) -> pd.DataFrame:
    """Everything the model receives, one row per (unit, day), after scaling. Inspect it with `.sample()`.

    Statics repeat on every day of a unit. `next_day_discharge_cms` is the gauge discharge of the day after
    `date` (never scaled): the forcing of day t is the last step of the window that predicts day t + 1."""
    n_units, n_days, n_dynamic = inputs.dynamic_tensor.shape
    table = pd.DataFrame(inputs.dynamic_tensor.reshape(-1, n_dynamic).numpy(), columns=inputs.dynamic_names)
    table.insert(0, "unit_id", np.repeat(data.unit_ids, n_days))
    table.insert(1, "date", np.tile(data.dates, n_units))
    if inputs.static_tensor.shape[-1]:
        table[data.static_names] = np.repeat(inputs.static_tensor.numpy(), n_days, axis=0)
    observed = np.where(data.raw_has_observation, data.raw_observed_cms, np.nan)
    table["next_day_discharge_cms"] = np.tile(np.append(observed[1:], np.nan), n_units)
    return table
