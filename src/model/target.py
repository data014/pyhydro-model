"""The gauge's discharge record as the training target, and the train / val / test masks.

The record is whatever `data` holds: as loaded, or after `outliers.treat_outliers`. A day is "observed"
when the pyhydro targets say so (`obs_mask`), the value is not NaN, and no filter dropped it. A day is
scored only if it has a full input window (the `seq_length` days before it lie in the record), so the
first `seq_length` days of the loaded record only feed input windows.
A gauge with fewer than `min_obs_per_split` observed days in any split of `min_obs_splits` is skipped.
The splits are the keys of `cfg.splits` (train / val / test in the notebooks; train / test in the basin runner).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


@dataclass
class Target:
    observed_cms: np.ndarray        # [T] outlet discharge, m3/s (NaN where unobserved)
    has_observation: np.ndarray     # [T] bool
    after_warmup: np.ndarray        # [T] bool: the day has a full input window (index >= seq_length)
    split_masks: dict               # name -> [T] bool: observed, in that split, full window (loss + metrics)


def split_counts(has_observation, data, cfg) -> dict:
    """Observed days per split of `cfg.splits` that have a full input window."""
    has_window = np.arange(data.n_days) >= cfg.warmup_days
    return {name: int((has_observation & (data.split_of_day == name) & has_window).sum()) for name in cfg.splits}


def build_target(data, cfg) -> Target:
    counts = split_counts(data.raw_has_observation, data, cfg)
    checked = [counts[name] for name in cfg.min_obs_splits if name in counts]
    if checked and min(checked) < cfg.min_obs_per_split:
        raise ValueError(f"skip gauge {data.station_code}: fewer than {cfg.min_obs_per_split} observed days "
                         f"in a split of {list(cfg.min_obs_splits)} {counts}")
    after_warmup = np.arange(data.n_days) >= cfg.warmup_days
    split_masks = {name: data.raw_has_observation & (data.split_of_day == name) & after_warmup
                   for name in cfg.splits}
    print(f"observed days per split: {counts}")
    return Target(observed_cms=data.raw_observed_cms.copy(), has_observation=data.raw_has_observation.copy(),
                  after_warmup=after_warmup, split_masks=split_masks)


def target_summary(target) -> pd.DataFrame:
    """Descriptive statistics of the observed target, over all scored days and per split."""
    percentiles = [0.05, 0.25, 0.5, 0.75, 0.95]
    masks = {"all": np.logical_or.reduce(list(target.split_masks.values())), **target.split_masks}
    return pd.DataFrame([{"split": name, "n_obs": int(mask.sum()),
                          **pd.Series(target.observed_cms[mask]).describe(percentiles=percentiles).round(3).to_dict()}
                         for name, mask in masks.items()])
