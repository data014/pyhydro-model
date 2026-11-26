"""What the model learned per unit, and how it does at gauges it never saw a label for."""
import numpy as np
import pandas as pd

from .metrics import score
from .target import SPLITS, split_counts


def contribution_table(contribution_cms, data, cfg) -> pd.DataFrame:
    """Mean contribution per unit over the predicted days.

    `share_pct == area_pct` everywhere means nothing spatial was learned. `mean_yield_mm_day` is the
    same contribution per unit area, so it compares units of different size.
    """
    area = data.unit_area_km2
    mean_contribution = np.nanmean(contribution_cms, axis=1)
    table = pd.DataFrame({
        "unit_id": data.unit_ids,
        "area_km2": area.round(1),
        "mean_contribution_cms": mean_contribution.round(3),
        "mean_yield_mm_day": (mean_contribution * 86.4 / area).round(3),
        "area_pct": (100 * area / area.sum()).round(2),
        "share_pct": (100 * mean_contribution / mean_contribution.sum()).round(2),
    })
    table["share_minus_area_pct"] = (table["share_pct"] - table["area_pct"]).round(2)
    print(f"yield spread across units: {table['mean_yield_mm_day'].min():.3f}-"
          f"{table['mean_yield_mm_day'].max():.3f} mm/day")
    return table


def nested_gauge_scores(contribution_cms, data, target, cfg) -> pd.DataFrame:
    """Sum the contributions over each nested gauge's own upstream closure and score against its record.

    The nested gauge was never a label, so this is an out-of-sample spatial test.
    `obs_in_train_years` False means a genuine ungauged-in-training test. A nested gauge with fewer than
    `cfg.min_obs_per_split` observed days in any split is skipped.
    """
    assert data.unit_level == "mini", "per-unit nested scores need the discretized nodes (unit_level='mini')"
    gauges = data.gauges.set_index("station_code")
    rows = []
    for nested_gauge in data.nested_gauges:
        nested_outlet = gauges.loc[nested_gauge, "outlet_mini_id"]
        subset_rows = [data.row_of_unit_id[unit] for unit in data.upstream_closure(nested_outlet)]
        predicted_nested_cms = contribution_cms[subset_rows].sum(0)
        nested_row = data.row_of_unit_id[nested_outlet]
        nested_observed = data.observed_all_units[nested_row] & target.after_warmup
        counts = split_counts(nested_observed, data, cfg)
        if min(counts.values()) < cfg.min_obs_per_split:
            print(f"skip nested gauge {nested_gauge}: fewer than {cfg.min_obs_per_split} observed days {counts}")
            continue
        for name in SPLITS:
            m = nested_observed & (data.split_of_day == name)
            if m.sum() < 2:
                continue
            rows.append({
                "station_code": nested_gauge,
                "gauge_name": gauges.loc[nested_gauge, "name"],
                "obs_in_train_years": bool((nested_observed & (data.split_of_day == "train")).any()),
                "n_units": len(subset_rows),
                "area_km2": round(float(data.unit_area_km2[subset_rows].sum()), 1),
                "split": name, "n_obs": int(m.sum()),
                **score(data.discharge_all_units[nested_row][m], predicted_nested_cms[m]),
            })
    print(f"gauges nested inside gauge {data.station_code}: {data.nested_gauges or 'none'}")
    return pd.DataFrame(rows).round(3)
