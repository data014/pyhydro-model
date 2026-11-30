"""The lumped LSTM: the gauge's whole watershed as one node, `Config(unit_level="gauge")`.

    gauge forcing (gauges/forcings/<code>.csv) -> LSTM -> q(t) >= 0 -> Q_gauge(t) = q(t) * area / 86.4

A lumped catchment is the discretized model with a single node whose area is the whole watershed:
`load_gauge_data` reads the gauge-level files, and everything downstream (`make_tensors`, `build_model`,
`fit`, `predict`, metrics, plots) runs on it unchanged. With `gauge_aggregation="area_weighted"` the model's
`to_cms` becomes catchment_area_km2 / 86.4 (mm/day -> m3/s). Statics come from gauges/attributes/ and follow
`use_static_features` / `static_features`, but with one node StandardScaler fitted across the nodes turns every
static into 0: in a single-gauge run they carry no information.
"""
from dataclasses import replace

import geopandas as gpd
import numpy as np
import pandas as pd
import torch

from .data import read_forcing, read_streamflow
from .features import apply_scaler, build_dynamic_inputs
from .metrics import score
from .target import SPLITS, split_counts
from .training import predict


def plot_gauge_map(data, cfg):
    """The gauged watershed as the lumped model sees it: one node, not split into units.

    The watershed is one filled area with the target gauge (yellow star) at its outlet. Nested gauges
    (white stars) are drawn with their own watershed outline, dashed: the lumped model has no interior,
    it only reaches them by area-ratio or transfer (see `nested_gauge_scores`).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    gauges = data.gauges.set_index("station_code")
    watersheds = gpd.read_file(data.basin_dir / "basin.gpkg", layer="gauge_watersheds").set_index("station_code")
    boundary = data.boundary.to_crs("EPSG:4326")
    nested_shapes = {g: watersheds.loc[[g]].to_crs("EPSG:4326") for g in data.nested_gauges}
    gauge_points = data.gauges.to_crs("EPSG:4326")

    fig, ax = plt.subplots(figsize=(9, 9))
    boundary.plot(ax=ax, color="#8dd3c7", edgecolor="black", linewidth=2.6)                   # the one node
    for shape in nested_shapes.values():
        shape.boundary.plot(ax=ax, color="#222222", linewidth=1.2, linestyle="--")
    shown = [data.station_code, *nested_shapes]
    for _, gauge in gauge_points[gauge_points["station_code"].isin(shown)].iterrows():
        is_target = gauge["station_code"] == data.station_code
        ax.scatter(gauge.geometry.x, gauge.geometry.y, marker="*", s=420 if is_target else 240,
                   color="#ffd400" if is_target else "white", edgecolor="black", linewidth=1.2, zorder=5)
        ax.annotate(str(gauge["station_code"]), (gauge.geometry.x, gauge.geometry.y),
                    xytext=(7, 7), textcoords="offset points", fontsize=9, fontweight="bold", zorder=6)

    handles = [Patch(facecolor="#8dd3c7", edgecolor="black",
                     label=f"{data.station_code}  {data.gauge_name}: {data.catchment_area_km2:,.0f} km² "
                           f"(lumped: one node)")]
    handles += [Line2D([], [], color="#222222", lw=1.2, ls="--",
                       label=f"{g}  {gauges.loc[g, 'name']}: {gauges.loc[g, 'area_km2']:,.0f} km² "
                             f"(nested: area-ratio / transfer)")
                for g in data.nested_gauges]
    ax.legend(handles=handles, title="gauge: contributing area", loc="lower center",
              bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=8, title_fontsize=8, frameon=False)
    fig.suptitle(f"Gauge {data.station_code} - {data.gauge_name}: lumped catchment", y=0.995)
    ax.set_aspect(1 / np.cos(np.radians(boundary.total_bounds[[1, 3]].mean())))   # lon/lat degrees at this latitude
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")
    fig.tight_layout()
    return fig


def nested_gauge_scores(model, inputs, data, target, cfg, predicted_cms) -> pd.DataFrame:
    """Score this gauge's model at every nested gauge (never a label here), two ways:

    * `area_ratio`: this gauge's prediction scaled by A_nested / A, the same hydrograph at a smaller volume;
    * `transfer`: the model run on the nested gauge's own forcing (gauges/forcings/<code>.csv, scaled with this
      gauge's training-day StandardScaler), scaled by A_nested / A: a catchment the model never saw.
      The statics stay this gauge's.

    `obs_in_train_years` False means a genuine ungauged-in-training test. A nested gauge with fewer than
    `cfg.min_obs_per_split` observed days in any split is skipped.
    """
    assert data.unit_level == "gauge", "lumped nested scores need Config(unit_level='gauge')"
    gauges = data.gauges.set_index("station_code")
    flow = read_streamflow(data.basin_dir, data.dates)

    rows = []
    for nested_gauge in data.nested_gauges:
        area_ratio = float(gauges.loc[nested_gauge, "area_km2"]) / data.catchment_area_km2
        forcing, dates = read_forcing(data.basin_dir / "gauges" / "forcings" / f"{nested_gauge}.csv",
                                      cfg.start_date, cfg.dynamic_feature_names, cfg.end_date)
        assert dates.equals(data.dates), f"{nested_gauge}: forcing dates differ from the target gauge's"
        nested_dynamic, _ = build_dynamic_inputs(replace(data, dynamic_raw=forcing[None]), cfg)
        if inputs.dynamic_scaler is not None:
            nested_dynamic = apply_scaler(nested_dynamic, inputs.dynamic_scaler)
        transfer_cms, _ = predict(model, replace(inputs, dynamic_tensor=torch.from_numpy(nested_dynamic)))
        nested_predictions = {"area_ratio": predicted_cms * area_ratio, "transfer": transfer_cms * area_ratio}

        observed_cms = flow[nested_gauge].to_numpy("float64")
        nested_observed = ~np.isnan(observed_cms) & target.after_warmup
        counts = split_counts(nested_observed, data, cfg)
        if min(counts.values()) < cfg.min_obs_per_split:
            print(f"skip nested gauge {nested_gauge}: fewer than {cfg.min_obs_per_split} observed days {counts}")
            continue
        for name in SPLITS:
            m = nested_observed & (data.split_of_day == name)
            if m.sum() < 2:
                continue
            for method, predicted_nested_cms in nested_predictions.items():
                rows.append({
                    "station_code": nested_gauge,
                    "gauge_name": gauges.loc[nested_gauge, "name"],
                    "obs_in_train_years": bool((nested_observed & (data.split_of_day == "train")).any()),
                    "n_minis": int(gauges.loc[nested_gauge, "n_minis"]),
                    "area_km2": round(float(gauges.loc[nested_gauge, "area_km2"]), 1),
                    "method": method, "split": name, "n_obs": int(m.sum()),
                    **score(observed_cms[m], predicted_nested_cms[m]),
                })
    print(f"gauges nested inside gauge {data.station_code}: {data.nested_gauges or 'none'}")
    return pd.DataFrame(rows).round(3)
