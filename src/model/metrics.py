"""Scores: NSE, KGE, MAE, RMSE, PBIAS by split, wet / dry season and flow regime.

Observed days only, warm-up excluded. Thresholds for the flow regimes come from training observations.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


def nse(observed, simulated):
    return 1 - ((simulated - observed) ** 2).sum() / ((observed - observed.mean()) ** 2).sum()


def kge(observed, simulated):
    """Kling-Gupta efficiency (Gupta et al. 2009): 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)."""
    r = np.corrcoef(observed, simulated)[0, 1]
    alpha = simulated.std() / observed.std()            # variability ratio
    beta = simulated.mean() / observed.mean()           # bias ratio
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def log_nse(observed, simulated):
    """NSE on log(Q + eps), eps = 1 % of the mean observed flow (Pushpalatha et al. 2012): weights low flows."""
    eps = 0.01 * observed.mean()
    return nse(np.log(np.maximum(observed, 0) + eps), np.log(np.maximum(simulated, 0) + eps))


def sqrt_nse(observed, simulated):
    """NSE on sqrt(Q): between NSE (peaks) and log-NSE (low flows)."""
    return nse(np.sqrt(np.maximum(observed, 0)), np.sqrt(np.maximum(simulated, 0)))


# Config.checkpoint_metric -> f(observed, simulated); higher is better, 1 is perfect
CHECKPOINT_METRICS = {"nse": nse, "kge": kge, "log_nse": log_nse, "sqrt_nse": sqrt_nse}


def score(observed, simulated):
    return {"NSE": nse(observed, simulated),
            "KGE": kge(observed, simulated),
            "MAE": np.abs(simulated - observed).mean(),
            "RMSE": np.sqrt(((simulated - observed) ** 2).mean()),
            "PBIAS_pct": 100 * (simulated.sum() - observed.sum()) / observed.sum()}


def split_metrics(predicted_cms, data, target) -> pd.DataFrame:
    """One row per split: NSE, MAE, RMSE, PBIAS on the observed days after warm-up."""
    rows = []
    for name, mask in target.split_masks.items():
        rows.append({"split": name, "n_obs": int(mask.sum()),
                     **score(target.observed_cms[mask], predicted_cms[mask])})
    return pd.DataFrame(rows)


def season_scores(predicted_cms, data, target, cfg) -> pd.DataFrame:
    """Scores per split for all days, wet-season days and dry-season days."""
    is_wet_day = np.isin(data.dates.month.to_numpy(), cfg.wet_season_months)
    rows = []
    for name, mask in target.split_masks.items():
        for season, season_mask in (("all", True), ("wet", is_wet_day), ("dry", ~is_wet_day)):
            m = mask & season_mask
            if m.sum() < 2:
                continue
            rows.append({"split": name, "season": season, "n_obs": int(m.sum()),
                         **score(target.observed_cms[m], predicted_cms[m])})
    return pd.DataFrame(rows)


@dataclass
class FlowRegimes:
    peaks: pd.DataFrame     # per complete year: split, observed and predicted annual maximum
    mae: pd.DataFrame       # rows "Low flow" / "High flow", one column per split
    low_cms: float          # training-flow percentile `low_flow_percentile` (30: bottom 30 %)
    high_cms: float         # training-flow percentile `high_flow_percentile` (98: top 2 %)
    overall_r2: float


def flow_regime_stats(predicted_cms, data, target, cfg) -> FlowRegimes:
    """Annual peaks and low- / high-flow MAE.

    Years are hydrological years (1 Jun - 31 May, labelled by the June year). A year's observed maximum is
    its true peak only if the flood day was recorded, so a year counts only if at most `max_missing_wet_pct`
    of its wet-season days are missing.
    """
    obs, pred = np.asarray(target.observed_cms), np.asarray(predicted_cms)
    low_cms, high_cms = np.percentile(obs[target.split_masks["train"]],
                                      [cfg.low_flow_percentile, cfg.high_flow_percentile])
    scored = np.logical_or.reduce(list(target.split_masks.values()))
    valid = scored & np.isfinite(obs) & np.isfinite(pred)
    overall_r2 = score(obs[valid], pred[valid])["NSE"] if valid.sum() >= 2 else np.nan   # R2 == NSE

    days = pd.DataFrame({
        "year": data.dates.year - (data.dates.month < 6), "split": data.split_of_day, "scored": scored,
        "wet": np.isin(data.dates.month, cfg.wet_season_months),
        "obs": np.where(valid, obs, np.nan), "pred": np.where(valid, pred, np.nan)})
    missing = 100 * (1 - days[days.wet].groupby("year")["scored"].mean())
    complete = missing.index[missing <= cfg.max_missing_wet_pct]
    peaks = (days[days.year.isin(complete) & days.scored]
             .groupby("year")
             .agg(split=("split", "first"), observed=("obs", "max"), predicted=("pred", "max"))
             .dropna(subset=["observed", "predicted"]))

    def flow_mae(mask):
        m = mask & np.isfinite(obs) & np.isfinite(pred)
        return np.mean(np.abs(pred[m] - obs[m])) if m.any() else np.nan

    mae = pd.DataFrame({name: {"Low flow": flow_mae(mask & (obs <= low_cms)),
                               "High flow": flow_mae(mask & (obs >= high_cms))}
                        for name, mask in target.split_masks.items()})
    return FlowRegimes(peaks=peaks, mae=mae, low_cms=low_cms, high_cms=high_cms, overall_r2=overall_r2)
