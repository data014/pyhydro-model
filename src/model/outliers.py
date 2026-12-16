"""Outlier treatment of the gauge record: an upper-flow threshold.

Days above the `outlier_quantile` percentile (or `outlier_fixed_cms`) of the outlet record are dropped
or clipped to the threshold, per `outlier_action`. `treat_outliers` returns a new `GaugeData`, which
`build_target` then reads. It always starts from the record as loaded (`data.discharge_all_units`),
so applying it twice does not filter twice.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


@dataclass
class OutlierReport:
    upper_threshold: float          # m3/s
    observed_cms: np.ndarray        # [T] outlet record as loaded
    has_observation: np.ndarray     # [T] bool, as loaded
    is_above: np.ndarray            # [T] bool, above the threshold, in a split the action applies to
    is_treated: np.ndarray          # [T] bool, the days actually dropped or clipped
    summary: pd.DataFrame           # per split: how many days were above, treated, used
    flagged: pd.DataFrame           # every treated day


def treat_outliers(data, cfg):
    """-> (data with the treated outlet record, OutlierReport)."""
    dates, split_of_day = data.dates, data.split_of_day

    def in_splits(names):
        return np.isin(split_of_day, names)

    outlet_row = data.row_of_unit_id[data.outlet_unit_id]
    observed_cms = data.discharge_all_units[outlet_row]
    has_observation = data.observed_all_units[outlet_row]

    # --- threshold ---
    if cfg.outlier_fixed_cms is not None:
        upper_threshold = float(cfg.outlier_fixed_cms)
        source = "fixed"
    else:
        threshold_days = has_observation & in_splits(cfg.outlier_threshold_from)
        upper_threshold = np.percentile(observed_cms[threshold_days], cfg.outlier_quantile)
        source = f"p{cfg.outlier_quantile:g} of {'+'.join(cfg.outlier_threshold_from)}"
    # only splits in outlier_apply_to are touched or marked; the others stay exactly as recorded
    is_above = has_observation & (observed_cms > upper_threshold) & in_splits(cfg.outlier_apply_to)
    is_treated = is_above & (cfg.outlier_action != "none")

    # --- apply ---
    new_observed_cms = observed_cms.copy()
    new_has_observation = has_observation.copy()
    if cfg.outlier_action == "drop":
        new_has_observation &= ~is_treated
    elif cfg.outlier_action == "clip":
        new_observed_cms[is_treated] = upper_threshold
    print(f"outlier threshold = {upper_threshold:,.1f} m3/s ({source}) | "
          f"action = {cfg.outlier_action} on {', '.join(cfg.outlier_apply_to)}")

    # --- report (scored days only: after warm-up) ---
    after_warmup = np.arange(data.n_days) >= cfg.warmup_days
    summary = []
    for name in cfg.splits:
        raw_mask = has_observation & (split_of_day == name) & after_warmup
        used_mask = new_has_observation & (split_of_day == name) & after_warmup
        flow = observed_cms[raw_mask]
        sq_dev = (flow - flow.mean()) ** 2 if flow.size else flow
        summary.append({
            "split": name, "n_obs": int(raw_mask.sum()),
            "n_above": int((raw_mask & is_above).sum()),
            "n_outlier_treated": int((raw_mask & is_treated).sum()),
            "n_used": int(used_mask.sum()),
            "pct_variance_above": (100 * sq_dev[flow > upper_threshold].sum() / sq_dev.sum()
                                   if name in cfg.outlier_apply_to and sq_dev.sum() > 0
                                   else np.nan),                                 # nan: split left untouched
            "n_zero": int((flow == 0).sum()), "n_negative": int((flow < 0).sum()),
            "max_raw": flow.max() if flow.size else np.nan,
            "max_used": new_observed_cms[used_mask].max() if used_mask.any() else np.nan})
    flagged = pd.DataFrame({"date": dates, "split": split_of_day, "observed_cms": observed_cms,
                            "action": cfg.outlier_action})[is_treated]

    report = OutlierReport(
        upper_threshold=upper_threshold, observed_cms=observed_cms, has_observation=has_observation,
        is_above=is_above, is_treated=is_treated,
        summary=pd.DataFrame(summary).round(2), flagged=flagged.round({"observed_cms": 1}))
    return replace(data, raw_observed_cms=new_observed_cms, raw_has_observation=new_has_observation), report
