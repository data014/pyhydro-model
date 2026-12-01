"""Every figure of the run. Each function returns the figure (or folium map); none calls plt.show()."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .metrics import score

SPLIT_COLORS = {"train": "#3977A8", "val": "#E59A42", "test": "#399477"}


def plot_outliers(data, outliers, cfg):
    """The record per split. Splits the treatment applies to are shown up to the threshold, with the
    days above it marked red; the other splits (e.g. test) are drawn as recorded, with no marks."""
    dates, cap = data.dates, outliers.upper_threshold
    after_warmup = np.arange(data.n_days) >= cfg.warmup_days
    fig, axes = plt.subplots(3, 1, figsize=(15, 9))
    for ax, name in zip(axes, ["train", "val", "test"]):
        on_split = data.split_of_day == name
        mask = outliers.has_observation & on_split & after_warmup
        treated = name in cfg.outlier_apply_to
        if treated:
            above = mask & outliers.is_above
            ax.plot(dates, np.where(mask, np.minimum(outliers.observed_cms, cap), np.nan), lw=0.6, color="blue")
            ax.axhline(cap, color="red", ls="--", lw=0.8)
            ax.scatter(dates[above], np.full(above.sum(), cap), s=14, color="red", zorder=3)
            ax.set_ylim(0, cap * 1.08)
            ax.set_title(f"{name}  ·  {int(above.sum())} days above the threshold", loc="left", fontsize=10)
        else:
            ax.plot(dates, np.where(mask, outliers.observed_cms, np.nan), lw=0.6, color="blue")
            ax.set_ylim(0, np.nanmax(outliers.observed_cms[mask]) * 1.05)
            ax.set_title(f"{name}  ·  untouched", loc="left", fontsize=10)
        ax.set_xlim(dates[on_split].min(), dates[on_split].max())
    handles = [Line2D([], [], color="blue", lw=0.8, label="observed"),
               Line2D([], [], color="red", ls="--", lw=0.8, label=f"threshold = {cap:.0f} m³/s"),
               Line2D([], [], color="red", marker="o", ls="", ms=4, label="above threshold")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.supylabel("discharge (m³/s)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def plot_training_curve(history):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history["epoch"], history["train_nse"], color="tab:blue", lw=2, label="Train")
    ax.plot(history["epoch"], history["val_nse"], color="tab:orange", lw=2, label="Validation")
    ax.set(xlabel="Epoch", ylabel="NSE")
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def plot_hydrographs(predicted_cms, data, target, metrics):
    """Observed vs predicted discharge, one panel per split, one shared y-axis. Catchment rain hangs
    from the top on an inverted right axis, behind the discharge lines; the two axes are scaled so
    rain fills the top 40 % and discharge the bottom 65 % of each panel."""
    dates, rain = data.dates, data.catchment_rain_mm
    observed_plot = np.where(target.has_observation, target.observed_cms, np.nan)
    top = max(np.nanmax(observed_plot), np.nanmax(predicted_cms)) / 0.65
    rain_top = np.nanmax(rain) / 0.40
    nse_by_split = metrics.set_index("split")["NSE"]
    with plt.rc_context({"font.size": 9, "axes.linewidth": 0.6}):
        fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharey=True)
        for ax, name in zip(axes, ["train", "val", "test"]):
            on_split = data.split_of_day == name
            ax_rain = ax.twinx()
            ax_rain.plot(dates[on_split], rain[on_split], lw=0.5, color="#9AA5B1", alpha=0.8, label="Rain")
            ax_rain.set_ylim(rain_top, 0)
            ax_rain.spines[["top"]].set_visible(False)
            ax_rain.tick_params(axis="y", colors="#7A8591")
            ax.set_zorder(ax_rain.get_zorder() + 1)             # discharge drawn over rain
            ax.patch.set_visible(False)
            ax.plot(dates[on_split], observed_plot[on_split], lw=0.7, color="tab:orange", label="Observed")
            ax.plot(dates[on_split], predicted_cms[on_split], lw=0.7, color="tab:blue", label="Predicted")
            ax.set_xlim(dates[on_split].min(), dates[on_split].max())
            ax.set_ylim(0, top)
            ax.set_title(f"{name.capitalize()}   NSE = {nse_by_split[name]:.2f}", loc="left", fontsize=9)
            ax.grid(axis="y", lw=0.4, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)
            if name == "val":
                ax_rain.set_ylabel("Catchment rain (mm/day)", color="#7A8591")
        handles, labels = axes[0].get_legend_handles_labels()
        handles.append(Line2D([], [], lw=0.8, color="#9AA5B1", label="Rain"))
        labels.append("Rain")
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.supylabel("Discharge (m³/s)", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def plot_scatter(predicted_cms, data, target):
    """Observed vs predicted, one panel per split."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (name, mask) in zip(axes, target.split_masks.items()):
        observed, simulated = target.observed_cms[mask], predicted_cms[mask]
        top = max(observed.max(), simulated.max())
        ax.scatter(observed, simulated, s=6, alpha=0.3)
        ax.plot([0, top], [0, top], color="black", lw=1, ls="--", label="1:1")
        split_score = score(observed, simulated)
        ax.set(xlabel="observed (m3/s)", ylabel="predicted (m3/s)",
               title=f"{name}: NSE {split_score['NSE']:.3f}, MAE {split_score['MAE']:.1f} m3/s")
        ax.legend(loc="lower right")
    fig.suptitle(f"Gauge - {data.gauge_name}")
    fig.tight_layout()
    return fig


def plot_flow_regimes(regimes, data):
    """(a) predicted vs observed annual peak, (b) MAE on low- and high-flow days."""
    peaks, mae = regimes.peaks, regimes.mae
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

        for name, g in peaks.groupby("split", sort=False):
            ax1.scatter(g.observed, g.predicted, s=28, alpha=.85,
                        color=SPLIT_COLORS[name], edgecolors="white", linewidths=.4)
        top = max(1, peaks[["observed", "predicted"]].max().max())
        ax1.plot([0, top], [0, top], "--", color="#444444", lw=1)
        ax1.set(xlabel="Observed annual peak (m³/s)", ylabel="Predicted annual peak (m³/s)",
                title="(a) Annual peak discharge", xlim=(0, top * 1.05), ylim=(0, top * 1.05))
        handles = [Line2D([], [], marker="o", ls="", color=SPLIT_COLORS[n],
                          label=f"{n.capitalize()} ({(peaks.split == n).sum()} yr)")
                   for n in ["train", "val", "test"]]
        handles += [Line2D([], [], ls="--", color="#444444", label="1:1 reference"),
                    Line2D([], [], ls="", color="none", label=f"Overall daily R² = {regimes.overall_r2:.3f}")]
        ax1.legend(handles=handles, frameon=False, fontsize=7.5, ncol=2)

        mae.plot.bar(ax=ax2, color=[SPLIT_COLORS[n] for n in mae.columns],
                     width=.7, rot=0, logy=True, edgecolor="white")
        ax2.set(ylabel="MAE (m³/s, log scale)", xlabel="",
                title=f"(b) Flow-regime MAE\nLow ≤ {regimes.low_cms:.2f}; High ≥ {regimes.high_cms:.2f} m³/s")
        ax2.legend(title="Split", frameon=False, fontsize=8)
        for bars in ax2.containers:
            ax2.bar_label(bars, fmt="%.3g", fontsize=7, padding=2)

        for ax in (ax1, ax2):
            ax.grid(axis="y", color="#D9DEE5", lw=.6, alpha=.7)
            ax.set_axisbelow(True)
        fig.suptitle(f"Gauge ({data.gauge_name}) — Flow-regime evaluation", y=1.02)
        fig.tight_layout()
    return fig


def plot_gauge_map(data, cfg):
    """One map: unit boundaries, the gauged catchment, and the area that drains to each gauge.

    Every unit is coloured by the smallest gauge catchment it belongs to, so the thick lines
    between colours are the boundaries among the gauges. The thick black line is the target
    gauge's catchment. Stars are gauges, numbered; the legend gives each gauge's total
    contributing area (all units draining to it).
    """
    from matplotlib.patches import Patch

    # the target and every nested gauge, and the units that drain to each
    outlet_of = data.gauges.set_index("station_code")["outlet_mini_id"]
    closure = {g: set(data.upstream_closure(outlet_of[g])) for g in [data.station_code, *data.nested_gauges]}
    order = sorted(closure, key=lambda g: len(closure[g]))                  # smallest catchment first
    region_of = {}
    for g in order:                                        # a unit belongs to the smallest gauge above it
        for unit in closure[g]:
            region_of.setdefault(unit, g)
    area_of = dict(zip(data.unit_ids, data.unit_area_km2))

    polygons, boundary = data.polygons.copy(), data.boundary
    polygons["region"] = polygons["unit_id"].map(region_of)
    polygons, boundary, gauge_points = (g.to_crs("EPSG:4326") for g in (polygons, boundary, data.gauges))
    names = dict(zip(data.gauges["station_code"], data.gauges["name"]))
    colors = {g: plt.cm.Set3(i % 12) for i, g in enumerate(order)}

    fig, ax = plt.subplots(figsize=(9, 9))
    polygons.plot(ax=ax, color=polygons["region"].map(colors), edgecolor="#6b6b6b", linewidth=0.3)
    polygons.dissolve(by="region").boundary.plot(ax=ax, color="#222222", linewidth=1.4)      # between gauges
    boundary.boundary.plot(ax=ax, color="black", linewidth=2.6)                              # gauged catchment
    for _, row in polygons.iterrows():                                                       # unit numbers
        point = row.geometry.representative_point()
        ax.annotate(str(row["unit_id"]), (point.x, point.y), ha="center", va="center", fontsize=6, color="#333333")
    for _, gauge in gauge_points[gauge_points["station_code"].isin(order)].iterrows():
        is_target = gauge["station_code"] == cfg.station_code
        ax.scatter(gauge.geometry.x, gauge.geometry.y, marker="*", s=420 if is_target else 240,
                   color="#ffd400" if is_target else "white", edgecolor="black", linewidth=1.2, zorder=5)
        ax.annotate(str(gauge["station_code"]), (gauge.geometry.x, gauge.geometry.y),
                    xytext=(7, 7), textcoords="offset points", fontsize=9, fontweight="bold", zorder=6)

    handles = [Patch(facecolor=colors[g], edgecolor="#222222",
                     label=f"{g}  {names[g]}: {sum(area_of[m] for m in closure[g]):,.0f} km² ({len(closure[g])} units)")
               for g in reversed(order)]                                                      # target first
    ax.legend(handles=handles, title="gauge: total contributing area", loc="lower center",
              bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8, title_fontsize=8, frameon=False)
    fig.suptitle(f"Gauge {cfg.station_code} - {names[cfg.station_code]}: units and gauge boundaries", y=0.995)
    ax.set_aspect(1 / np.cos(np.radians(polygons.total_bounds[[1, 3]].mean())))   # lon/lat degrees at this latitude
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")
    fig.tight_layout()
    return fig


def contribution_map(contributions, data, cfg):
    """Folium map over the gauge's units: share of gauge discharge, and share - area
    (what the model learned beyond area). Yellow marker = the gauge, white = nested gauges."""
    import branca.colormap as cm
    import folium

    polygons = data.polygons.merge(contributions, on="unit_id").to_crs("EPSG:4326")
    gauge_points = data.gauges.to_crs("EPSG:4326")
    boundary = data.boundary.to_crs("EPSG:4326")

    share_by_unit = dict(zip(polygons["unit_id"], polygons["share_pct"]))
    anomaly_by_unit = dict(zip(polygons["unit_id"], polygons["share_minus_area_pct"]))
    share_colors = cm.linear.YlOrRd_09.scale(polygons["share_pct"].min(), polygons["share_pct"].max())
    share_colors.caption = "share of gauge discharge (%)"
    anomaly_limit = max(polygons["share_minus_area_pct"].abs().max(), 1e-6)
    anomaly_colors = cm.LinearColormap(["#2166ac", "#f7f7f7", "#b2182b"], vmin=-anomaly_limit, vmax=anomaly_limit)
    anomaly_colors.caption = "share_pct - area_pct (blue = under, red = over)"

    tooltip = dict(fields=["unit_id", "area_km2", "mean_yield_mm_day", "mean_contribution_cms",
                           "share_pct", "area_pct", "share_minus_area_pct"],
                   aliases=["unit", "km2", "yield mm/day", "contribution m3/s",
                            "share %", "area %", "share - area %"])

    m = folium.Map(tiles="OpenStreetMap")
    folium.GeoJson(boundary, name="gauged catchment",
                   style_function=lambda f: {"fillOpacity": 0.0, "color": "#111111", "weight": 3.0}).add_to(m)
    folium.GeoJson(polygons, name="contribution share",
                   style_function=lambda f: {"fillColor": share_colors(share_by_unit[f["properties"]["unit_id"]]),
                                             "color": "#37474f", "weight": 0.6, "fillOpacity": 0.8},
                   tooltip=folium.GeoJsonTooltip(**tooltip)).add_to(m)
    folium.GeoJson(polygons, name="share - area (what the model learned)", show=False,
                   style_function=lambda f: {"fillColor": anomaly_colors(anomaly_by_unit[f["properties"]["unit_id"]]),
                                             "color": "#37474f", "weight": 0.6, "fillOpacity": 0.85},
                   tooltip=folium.GeoJsonTooltip(**tooltip)).add_to(m)
    for _, gauge in gauge_points.iterrows():
        is_target = gauge["station_code"] == data.station_code
        folium.CircleMarker(
            location=[gauge.geometry.y, gauge.geometry.x], radius=9 if is_target else 6,
            color="#000000", weight=2, fill=True, fill_opacity=1.0,
            fill_color="#ffd400" if is_target else "#ffffff",
            tooltip=f"gauge {gauge['station_code']} {gauge['name']}",
        ).add_to(m)
    share_colors.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    west, south, east, north = boundary.total_bounds
    m.fit_bounds([[south, west], [north, east]])
    return m
