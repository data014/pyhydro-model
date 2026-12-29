"""Load one gauge's (node, day) panel, statics, routing DAG and geometry from a pyhydro basin folder.

Both models read the same folder, `outputs/<basin_id>_<name>/`, at a different level, and both are trained on
the gauge's own column of `gauges/streamflow.csv` (m3/s; QC-flagged days are already NaN there):

    unit_level="mini"   discretized: one node per mini-catchment in the gauge's `upstream_mini_ids`
                        forcings/<mini_id>.csv, attributes/<category>.csv, basin.gpkg layer mini_catchments
    unit_level="gauge"  lumped: the gauge's whole watershed as one node
                        gauges/forcings/<code>.csv, gauges/attributes/<category>.csv, layer gauge_watersheds

Static features are picked per attribute category (`cfg.static_features`). The loader adds one column to topo,
the relative travel time from a node's outlet to the gauge outlet (see `relative_travel_time`):

    T(i) = sum over the reaches r from i down to the gauge of L_r / sqrt(S_r),   T(gauge outlet node) = 0
"""
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from .experiment_config import STATIC_CATEGORIES

ID_COLUMNS = ["mini_id", "down_mini_id", "terminal_mini_id", "gauge_station_code", "station_code", "outlet_mini_id"]
RAIN = "prcp(mm/day)"                    # always read, for the catchment-rain line of the hydrograph plot
DATE_COLUMNS = ["year", "month", "day"]
S_MIN = 1e-4                             # m/m slope floor for a flat or uphill reach (outlet_elev is the raw DEM)


def read_table(path):
    """An attribute table; id columns stay strings ("0600012", not 600012)."""
    return pd.read_csv(path, dtype={c: str for c in ID_COLUMNS})


def read_forcing(path, start, columns, end=None):
    """-> ([T, F] float32 from `start` to `end` (inclusive; None = end of file), DatetimeIndex) of one
    forcings/<id>.csv."""
    table = pd.read_csv(path)
    dates = pd.to_datetime(table[DATE_COLUMNS])
    keep = (dates >= pd.Timestamp(start)).to_numpy()
    if end is not None:
        keep = keep & (dates <= pd.Timestamp(end)).to_numpy()
    return table.loc[keep, columns].to_numpy("float32"), pd.DatetimeIndex(dates[keep])


def read_streamflow(basin_dir, dates):
    """gauges/streamflow.csv on `dates`: one column per station_code, m3/s, NaN where not observed."""
    table = pd.read_csv(Path(basin_dir) / "gauges" / "streamflow.csv")
    table.index = pd.to_datetime(table[DATE_COLUMNS])
    return table.drop(columns=DATE_COLUMNS).reindex(dates)


def relative_travel_time(topo, ids, outlet_id):
    """-> Series over `ids`: relative travel time from each node's outlet to the gauge outlet, m (relative).

    Manning V = (1/n) R^(2/3) sqrt(S) with n and R held constant gives V ~ sqrt(S). A reach runs from a node's
    outlet to the next node's outlet (`down_mini_id`):
        L_i = 1000 (dist_to_outlet_km(i) - dist_to_outlet_km(down(i)))      m, D8 channel length
        S_i = max((outlet_elev(i) - outlet_elev(down(i))) / L_i, S_MIN)
        t_i = L_i / sqrt(S_i),   T(i) = t_i + T(down(i)),   T(gauge outlet) = 0
    Summed reach by reach, never one L / sqrt(S) over the whole path (that would average the slope away).
    As in gauge_pipeline/master_final/build.py `travel_time`. One node (unit_level="gauge"): T = 0."""
    travel, n_floored = {outlet_id: 0.0}, 0
    for node in ids:
        path = []
        while node not in travel:                  # walk down until a node whose T is known
            path.append(node)
            node = topo.at[node, "down_mini_id"]
        for node in reversed(path):                # then fill in, downstream first
            down = topo.at[node, "down_mini_id"]
            length = 1000.0 * (topo.at[node, "dist_to_outlet_km"] - topo.at[down, "dist_to_outlet_km"])
            assert length > 0, f"reach {node} -> {down} has length {length:.1f} m"
            slope = (topo.at[node, "outlet_elev"] - topo.at[down, "outlet_elev"]) / length
            n_floored += slope < S_MIN
            travel[node] = length / np.sqrt(max(slope, S_MIN)) + travel[down]
    if n_floored:
        print(f"relative_travel_time: {n_floored} reach(es) flat or uphill, slope floored at S_MIN={S_MIN:g}")
    return pd.Series([travel[node] for node in ids], index=ids)


def read_statics(folder, key, ids, outlet_id, static_features):
    """-> ([N, Fs] float32, column names) for the rows `ids` of folder/<category>.csv.

    `static_features` maps a category to a list of columns, or to "all": every numeric column with no gap
    over these rows (the others are listed as skipped)."""
    blocks, names = [], []
    for category, columns in static_features.items():
        assert category in STATIC_CATEGORIES, (
            f"static category {category!r}: choose from {STATIC_CATEGORIES} (hydro describes the target)")
        table = read_table(Path(folder) / f"{category}.csv").set_index(key)
        if category == "topo":
            table["relative_travel_time"] = relative_travel_time(table, ids, outlet_id)
        table = table.loc[ids]
        numeric = [c for c in table.columns if pd.api.types.is_numeric_dtype(table[c])]
        if columns == "all":
            chosen = [c for c in numeric if table[c].notna().all()]
            skipped = [c for c in table.columns if c not in chosen]
            print(f"static {category}: all -> {len(chosen)} columns; skipped (text or gaps): {skipped}")
        else:
            unknown = [c for c in columns if c not in numeric]
            assert not unknown, f"{category}.csv has no numeric column {unknown}; it has {numeric}"
            chosen = list(columns)
        blocks.append(table[chosen].to_numpy("float32"))
        names += chosen
    static = np.concatenate(blocks, axis=1) if blocks else np.zeros((len(ids), 0), "float32")
    gaps = [name for name, has_gap in zip(names, np.isnan(static).any(0)) if has_gap]
    assert not gaps, f"static columns with missing values: {gaps}"
    return static, names


def resolve_features(basin_dir, unit_level, gauge_ids, dynamic_names, static_features, exclude_static=()) -> dict:
    """Check, before any training, that every configured feature is a column of every file the run will read, and stop
    with the missing names otherwise. -> `static_features` with each "all" replaced by its columns: numeric, no gap
    over the units of all `gauge_ids` and not in `exclude_static`, so every gauge gets the same ones in one order."""
    basin_dir = Path(basin_dir)
    if unit_level == "mini":
        gauges = read_table(basin_dir / "gauges" / "gauges.csv").set_index("station_code").loc[list(gauge_ids)]
        ids = list(dict.fromkeys(mini for minis in gauges["upstream_mini_ids"] for mini in minis.split(";")))
        folder, key = basin_dir, "mini_id"
    else:
        ids, folder, key = list(gauge_ids), basin_dir / "gauges", "station_code"

    problems, no_file = [], []
    for unit in ids:
        path = folder / "forcings" / f"{unit}.csv"
        if not path.exists():
            no_file.append(unit)
            continue
        header = pd.read_csv(path, nrows=0).columns
        missing = [c for c in dynamic_names if c not in header]
        if missing:
            problems.append(f"forcings/{unit}.csv has no {missing}; it has {list(header)}")
            break                                                   # the files share one layout: one example is enough
    if no_file:                                                     # a data gap of those units, not a wrong name
        print(f"WARNING: no forcing file for {no_file}: their gauges will fail to load and be reported as errors")
    resolved = {}
    for category, columns in static_features.items():
        table = read_table(folder / "attributes" / f"{category}.csv").set_index(key)
        table = table.loc[table.index.isin(ids)]
        if category == "topo":
            table["relative_travel_time"] = 0.0                     # computed per gauge by read_statics
        numeric = [c for c in table.columns if pd.api.types.is_numeric_dtype(table[c])]
        if columns == "all":
            resolved[category] = [c for c in numeric if table[c].notna().all() and c not in exclude_static]
            print(f"static {category}: all -> {resolved[category]}; left out (text, gaps or excluded): "
                  f"{[c for c in table.columns if c not in resolved[category]]}")
            continue
        missing = [c for c in columns if c not in numeric]
        if missing:
            problems.append(f"attributes/{category}.csv has no numeric column {missing}; it has {numeric}")
        resolved[category] = list(columns)
    if problems:
        raise SystemExit(f"configured features missing in {folder}:\n  " + "\n  ".join(problems))
    return resolved


def upstream_closure(upstream_of, outlet_unit_id):
    """Every unit that drains, directly or indirectly, to `outlet_unit_id` (itself included)."""
    visited, stack = set(), [outlet_unit_id]
    while stack:
        unit = stack.pop()
        if unit not in visited:
            visited.add(unit)
            stack.extend(upstream_of.get(unit, ()))
    return sorted(visited)


@dataclass
class GaugeData:
    """Everything read from disk for one gauge. Nothing here is scaled or filtered."""
    station_code: str
    gauge_name: str
    unit_level: str                     # "mini" | "gauge"
    basin_dir: Path
    outlet_unit_id: str                 # the gauge's outlet mini, or the station code for unit_level="gauge"
    unit_ids: list                      # mini_ids, or [station_code]
    row_of_unit_id: dict
    upstream_of: dict                   # routing DAG (never a model input); empty for one node
    nested_gauges: list                 # station codes of the gauges inside this watershed (gauges.csv upstream_gauges)
    units: pd.DataFrame                 # topo attributes of the nodes
    gauges: gpd.GeoDataFrame            # every gauge of the basin (basin.gpkg layer gauges): snapped points
    polygons: gpd.GeoDataFrame          # node polygons (unit_id, geometry)
    boundary: gpd.GeoDataFrame          # the gauged watershed (dissolved nodes)
    dates: pd.DatetimeIndex
    split_of_day: np.ndarray            # "train" | "val" | "test" per day; "none" outside cfg.splits
    dynamic_raw: np.ndarray             # [N, T, Fd] forcing, no gaps
    static: np.ndarray                  # [N, Fs]
    static_names: list                  # [] when statics are off
    unit_area_km2: np.ndarray           # [N]
    catchment_area_km2: float
    raw_observed_cms: np.ndarray        # [T] gauge discharge, original record
    raw_has_observation: np.ndarray     # [T] bool
    discharge_all_units: np.ndarray     # [N, T] discharge at every node (only gauge outlets have any)
    observed_all_units: np.ndarray      # [N, T] bool
    catchment_rain_mm: np.ndarray       # [T] area-weighted mean rain over the nodes (plots only)

    @property
    def n_units(self):
        return len(self.unit_ids)

    @property
    def n_days(self):
        return len(self.dates)

    def upstream_closure(self, outlet_unit_id):
        return upstream_closure(self.upstream_of, outlet_unit_id)


def load_gauge_data(cfg) -> GaugeData:
    basin_dir, code = cfg.basin_dir, cfg.station_code
    gpkg = basin_dir / "basin.gpkg"

    gauges = gpd.read_file(gpkg, layer="gauges")
    by_code = gauges.set_index("station_code")
    assert code in by_code.index, f"{code} is not a gauge of {basin_dir.name}; gauges: {list(by_code.index)}"
    gauge = by_code.loc[code]
    assert gauge["status"] == "ok", f"gauge {code} has status {gauge['status']!r} in gauges.csv"
    if gauge["suspect"]:
        print(f"WARNING: gauge {code} is flagged suspect in gauges.csv (runoff ratio or CAMELS-IND mismatch)")
    upstream_gauges = gauge["upstream_gauges"]
    nested_gauges = upstream_gauges.split(";") if isinstance(upstream_gauges, str) and upstream_gauges else []
    gauge_name = str(gauge["name"])

    # nodes, their routing DAG, files and polygons
    if cfg.unit_level == "mini":
        unit_ids = gauge["upstream_mini_ids"].split(";")
        outlet_unit_id = gauge["outlet_mini_id"]
        units = read_table(basin_dir / "attributes" / "topo.csv").set_index("mini_id").loc[unit_ids].reset_index()
        row_of_unit_id = {unit: row for row, unit in enumerate(unit_ids)}
        upstream_of = {}
        for unit, down in zip(units["mini_id"], units["down_mini_id"]):
            if down in row_of_unit_id:
                upstream_of.setdefault(down, []).append(unit)
        assert upstream_closure(upstream_of, outlet_unit_id) == sorted(unit_ids), "watershed is not the outlet's closure"
        forcing_paths = [basin_dir / "forcings" / f"{unit}.csv" for unit in unit_ids]
        static_folder, key = basin_dir / "attributes", "mini_id"
        polygons = gpd.read_file(gpkg, layer="mini_catchments").rename(columns={"mini_id": "unit_id"})
        outlet_of_gauge = dict(zip(gauges["station_code"], gauges["outlet_mini_id"]))
    else:
        unit_ids, outlet_unit_id, upstream_of = [code], code, {}
        row_of_unit_id = {code: 0}
        units = read_table(basin_dir / "gauges" / "attributes" / "topo.csv").set_index("station_code").loc[unit_ids].reset_index()
        forcing_paths = [basin_dir / "gauges" / "forcings" / f"{code}.csv"]
        static_folder, key = basin_dir / "gauges" / "attributes", "station_code"
        polygons = gpd.read_file(gpkg, layer="gauge_watersheds").rename(columns={"station_code": "unit_id"})
        outlet_of_gauge = {code: code}
    polygons = polygons[polygons["unit_id"].isin(unit_ids)][["unit_id", "geometry"]].reset_index(drop=True)
    print(f"gauge {code} = {gauge_name} | unit_level {cfg.unit_level!r}, outlet node {outlet_unit_id} | "
          f"nested gauges: {nested_gauges or 'none'}")

    # forcing [N, T, F]; rain is always read for the hydrograph plot
    columns = list(dict.fromkeys(cfg.dynamic_feature_names + [RAIN]))
    arrays, dates = [], None
    for path in forcing_paths:
        values, node_dates = read_forcing(path, cfg.start_date, columns, cfg.end_date)
        assert dates is None or node_dates.equals(dates), f"{path.name}: dates differ from the other nodes"
        arrays.append(values)
        dates = node_dates
    forcing = np.stack(arrays)
    assert (np.diff(dates.values) == np.timedelta64(1, "D")).all(), "forcing dates are not a complete daily record"
    n_units, n_days = len(unit_ids), len(dates)
    dynamic_raw = forcing[..., [columns.index(c) for c in cfg.dynamic_feature_names]]
    assert not np.isnan(dynamic_raw).any(), "forcing gaps -- this pipeline does not fill them"

    # discharge at the gauge and at every nested gauge whose outlet is a node, on the forcing dates
    flow = read_streamflow(basin_dir, dates)
    discharge_all_units = np.full((n_units, n_days), np.nan)
    for station in [code, *nested_gauges]:
        node = outlet_of_gauge.get(station)
        if node in row_of_unit_id:
            discharge_all_units[row_of_unit_id[node]] = flow[station].to_numpy("float64")
    observed_all_units = ~np.isnan(discharge_all_units)
    outlet_row = row_of_unit_id[outlet_unit_id]
    raw_observed_cms = discharge_all_units[outlet_row].copy()    # original record, never modified
    raw_has_observation = observed_all_units[outlet_row].copy()

    # split of every day by the cfg.splits date ranges (inclusive); other days only feed input windows
    split_of_day = np.full(n_days, "none", dtype="<U5")
    for name, (first, last) in cfg.splits.items():
        split_of_day[(dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))] = name

    # statics; areas are needed for the m3/s conversion whether or not they are features
    if cfg.use_static_features:
        static, static_names = read_statics(static_folder, key, unit_ids, outlet_unit_id, cfg.static_features)
    else:
        static, static_names = np.zeros((n_units, 0), "float32"), []
    unit_area_km2 = units["area_km2"].to_numpy("float64")
    catchment_area_km2 = float(gauge["area_km2"])
    assert np.isclose(unit_area_km2.sum(), catchment_area_km2, rtol=1e-3), "node areas do not sum to the gauge area"
    rain = forcing[..., columns.index(RAIN)].astype("float64")
    catchment_rain_mm = unit_area_km2 @ rain / unit_area_km2.sum()

    boundary = polygons.dissolve()[["geometry"]]                               # the full gauged watershed
    print(f"{n_units} nodes x {n_days} days | catchment {catchment_area_km2:,.0f} km2 | "
          f"{dates[0].date()} .. {dates[-1].date()} | statics: {static_names or 'off'}")

    return GaugeData(
        station_code=code, gauge_name=gauge_name, unit_level=cfg.unit_level, basin_dir=basin_dir,
        outlet_unit_id=outlet_unit_id, unit_ids=unit_ids, row_of_unit_id=row_of_unit_id, upstream_of=upstream_of,
        nested_gauges=nested_gauges, units=units, gauges=gauges, polygons=polygons, boundary=boundary,
        dates=dates, split_of_day=split_of_day,
        dynamic_raw=dynamic_raw.astype("float32"), static=static, static_names=static_names,
        unit_area_km2=unit_area_km2, catchment_area_km2=catchment_area_km2,
        raw_observed_cms=raw_observed_cms, raw_has_observation=raw_has_observation,
        discharge_all_units=discharge_all_units, observed_all_units=observed_all_units,
        catchment_rain_mm=catchment_rain_mm)
