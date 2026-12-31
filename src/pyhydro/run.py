"""pyhydro run: one CWC basin, data_ingestion inputs -> CAMELS-style outputs (docs/delineation.md).

    outputs/<slug>/
        attributes/<group>.csv          one row per mini-catchment (mini_id)
        forcings/<mini_id>.csv          daily forcing per mini-catchment
        gauges/gauges.csv               every station: snapping, QA, its mini-catchments
        gauges/attributes/<group>.csv   one row per gauge (station_code), lumped watershed
        gauges/forcings/<code>.csv      daily lumped forcing per gauge
        gauges/streamflow.csv           QC'd discharge, one column per station
        basin.gpkg, checks.csv, run.json
        rasters/                        only with save_rasters

Every CWC gauge is a mini-catchment outlet, so a gauge watershed is a set of whole minis.
"""

from __future__ import annotations

import logging
import platform
import shutil
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyflwdir
import rasterio
import shapely
from pyproj import Transformer

from . import __version__, attributes, gauges, inputs_check, io, streams, topology, units
from .basin import BasinPaths, peak_rss_gb, prepare_grid, read_masked_dem, tag_lines, terminal_parents
from .checks import Gate
from .conditioning import condition, n_pits_inside, slope_degrees
from .config import safe_code
from .forcing import unit_forcings
from .ingestion import BasinInputs
from .streamflow import gauge_streamflow

log = logging.getLogger(__name__)
RASTER_NODATA = -9999.0
MIN_UNIT_COVERAGE = 0.98
AREA_RTOL = 1e-3
CAMELS_MIN_IOU = 0.8  # a gauge watershed this far from the CAMELS-IND catchment of the same station is `suspect`
CAMELS_MAX_AREA_ERR = 0.2


def _read(path):
    with rasterio.open(path) as src:
        return src.read(1), src.nodata


def run(cfg, basin_id: str, save_rasters: bool = False) -> Path:
    """Run one basin end to end; returns its output folder. A basin listed in `parts.basins` is
    delineated part by part (parts.py) into the same output layout."""
    if str(basin_id).strip().upper() in {str(b).strip().upper() for b in cfg.parts.basins}:
        from .parts import run_parts

        return run_parts(cfg, basin_id, save_rasters=save_rasters)
    t0 = time.time()
    binp = BasinInputs.load(cfg.ingestion, basin_id)
    paths = BasinPaths(cfg.output.dir / binp.slug)
    paths.root.mkdir(parents=True, exist_ok=True)
    for old in (paths.attributes, paths.forcings, paths.gauges, paths.gpkg):  # a run replaces the previous one
        shutil.rmtree(old, ignore_errors=True) if old.is_dir() else old.unlink(missing_ok=True)
    gates = [Gate("inputs"), Gate("basin"), Gate("gauges")]
    info = {}
    try:
        _, poly_ll = inputs_check.run_checks(cfg, binp, gates[0])
        gates[0].raise_on_fail()
        grid = prepare_grid(binp, cfg, paths, poly_ll.geometry.iloc[0])
        inputs_check.check_prepared(cfg, binp, paths, grid[4], gates[0])
        gates[0].raise_on_fail()
        info["prepare_s"] = round(time.time() - t0, 1)
        _run_basin(cfg, binp, paths, poly_ll, grid, gates, save_rasters, info)
    finally:
        io.write_csv(pd.concat([g.frame() for g in gates], ignore_index=True), paths.checks)
        if not save_rasters:
            shutil.rmtree(paths.rasters, ignore_errors=True)
    info["total_s"] = round(time.time() - t0, 1)
    info["peak_rss_gb"] = round(peak_rss_gb(), 3)
    run_json = io.read_json(paths.run_json)
    run_json.update({"seconds": {k[:-2]: v for k, v in info.items() if k.endswith("_s")},
                     "peak_rss_gb": info["peak_rss_gb"]})
    io.write_json(run_json, paths.run_json)
    for g in gates:
        g.raise_on_fail()
    log.info("basin %s done in %.0f s (peak %.2f GB) -> %s", binp.slug, info["total_s"], info["peak_rss_gb"],
             paths.root)
    return paths.root


# --------------------------------------------------------------------------- shared by run and parts
def window(arrays: dict, sl) -> dict:
    """The attribute rasters cut to the window `sl` (geol is a dict of rasters, or None)."""
    out = {k: v[sl] for k, v in arrays.items() if k != "geol"}
    g = arrays.get("geol")
    out["geol"] = None if g is None else {k: v[sl] for k, v in g.items()}
    return out


def dams_in(dams: pd.DataFrame, dam_unit) -> pd.DataFrame:
    """The dams of zones 1..n: `dam_unit` is each dam's zone (0 = in none)."""
    return dams.assign(unit_id=dam_unit)[lambda d: d["unit_id"] > 0]


def describe(z, a: dict, outlets: pd.DataFrame, dams_z: pd.DataFrame, s: dict) -> dict:
    """Every raster group of one Zones object. `a`: the attribute rasters on z's grid (any shape,
    1-D included), `s`: the static context (cell area, nodata values, lookup tables)."""
    return {
        "topo": attributes.topo(z, a["dem"], a["slope"], a["distnc"], a["seg"], outlets, s["cell_km2"]),
        "land": attributes.land(z, a["lulc"], s["lulc_nd"], a["hsg"], s["lc"], s["cn_table"]),
        "soil": attributes.soil(z, a["smu"], s["smu_nd"], s["soil_tab"]),
        "geol": attributes.geol(z, a["geol"]),
        "anth": attributes.anth(z, dams_z),
    }


def gauge_outlets(area: float, r, g_poly, to_ll, elev: float, distnc_m: float) -> pd.DataFrame:
    """The one-row `outlets` frame of a gauge watershed for attributes.topo."""
    gcen = g_poly.centroid
    clon, clat = to_ll.transform(gcen.x, gcen.y)
    return pd.DataFrame([{"uparea_km2": float(area), "outlet_lon": r.snapped_lon, "outlet_lat": r.snapped_lat,
                          "centroid_lon": clon, "centroid_lat": clat, "outlet_elev": float(elev),
                          "outlet_distnc_m": float(distnc_m)}])


def gauge_record(gc: dict, r, groups: dict, area: float, n_minis: int, g_poly, outlet_mini: str,
                 member_minis: list[str], up_g: list[str], forcing: pd.DataFrame, out: dict) -> None:
    """One gauge: its attribute rows, QC'd streamflow, checks and QA row, into out = {g_rows, flows, qa}.
    `gc`: cfg, binp, bid, index, camels, gate."""
    cfg, binp, g_g = gc["cfg"], gc["binp"], gc["gate"]
    code = r.station_code
    g_rows = out["g_rows"]
    for k, v in groups.items():
        g_rows[k].append(attributes.keyed(v, "station_code", [code]))
    t_row = g_rows["topo"][-1].rename(columns={"outlet_elev": "gauge_elevation"})
    g_rows["topo"][-1] = t_row.assign(n_minis=n_minis)
    g_rows["name"].append(pd.DataFrame([{"station_code": code, "gauge_name": r.name, "river": r.river,
                                         "basin_id": gc["bid"], "basin_name": binp.basin_name,
                                         "outlet_mini_id": outlet_mini}]))
    start, end = gauges.periods(cfg, code)
    g_rows["clim"].append(attributes.clim({code: forcing}, start, end, key="station_code"))
    flow = gauge_streamflow(code, area, binp.streamflow, cfg.streamflow, gc["index"])
    hyd = attributes.hydro(flow, forcing, start, end)
    g_rows["hydro"].append(pd.DataFrame([{"station_code": code, **hyd}]))
    if flow is not None:
        out["flows"][code] = flow["q_cms"].to_numpy()
    rr = hyd["runoff_ratio"]
    n_raw = int((flow["q_flag"] != 0).sum()) if flow is not None else 0
    n_bad = int((flow["q_flag"] == 5).sum()) if flow is not None else 0
    suspect = bool((np.isfinite(rr) and rr > cfg.runoff_ratio_max) or (n_raw and n_bad > 0.5 * n_raw))
    g_g.check("runoff_ratio_plausible", not suspect,
              f"{code} {r.name}: runoff ratio {rr:.2f}, {n_bad} of {n_raw} days implausible over {area:.0f} km2"
              + (" -- too much water for the area: check the coordinates (configs/gauge_overrides.csv)"
                 if suspect else ""), warn_only=True)
    ref = gc["camels"].compare(r.lon, r.lat, g_poly)
    if ref["camels_gauge_id"]:
        iou, c_area = ref["camels_iou"], ref["camels_area_km2"]
        agree = bool(np.isfinite(iou) and iou >= CAMELS_MIN_IOU
                     and (not np.isfinite(c_area) or abs(area / c_area - 1) <= CAMELS_MAX_AREA_ERR))
        g_g.check("camels_reference", agree,
                  f"{code} {r.name} vs CAMELS-IND {ref['camels_gauge_id']}: IoU {iou:.3f}, area {area:.0f} vs "
                  f"{c_area:.0f} km2" + ("" if agree else " -- probably snapped onto the wrong branch: check the "
                                         "coordinates (configs/gauge_overrides.csv)"), warn_only=True)
        suspect = suspect or not agree
    out["qa"][code] = {"outlet_mini_id": outlet_mini, "area_km2": area, "n_minis": n_minis,
                       "upstream_mini_ids": ";".join(member_minis), "upstream_gauges": ";".join(up_g),
                       "n_obs_days": int(np.isfinite(flow["q_cms"]).sum()) if flow is not None else 0,
                       "n_flagged_days": int(flow["q_flag"].isin([3, 4, 5]).sum()) if flow is not None else 0,
                       "runoff_ratio": rr, "suspect": suspect, **ref}


def check_min_area(table: pd.DataFrame, gauge_of_unit: dict, min_km2: float, gate) -> None:
    """Every mini below the minimum should be the outlet of a gauge or a final outlet (`down_id` <= 0; in a
    basin run by parts also an exit into the next part), which cannot be merged downstream."""
    small = table[table["area_km2"] < min_km2]
    at_gauge = small["unit_id"].isin(list(gauge_of_unit))
    final = ~at_gauge & (small["down_id"] <= 0)
    other = small[~at_gauge & ~final]
    gate.check("mini_min_area", other.empty,
               f"{len(small)} of {len(table)} minis below {min_km2:g} km2: {int(at_gauge.sum())} at a gauge, "
               f"{int(final.sum())} at a final outlet, {len(other)} elsewhere"
               + (f" ({', '.join(other['mini_id'].head(10))})" if len(other) else "")
               + (f"; smallest {small['area_km2'].min():.3f} km2" if len(small) else ""), warn_only=True)


def flag_enclosed(polys: pd.Series, table_g: pd.DataFrame, gate) -> tuple[dict, pd.DataFrame]:
    """Minis with nearly all their border on one neighbour (topology.enclosed_by) -> ({mini_id: neighbour},
    gauges.csv with the neighbour of the gauge's own mini in `enclosed_by`). A flag to look at, not an error: a
    real headwater can be enclosed, but so is a gauge placed on a side stream by mistake."""
    by = topology.enclosed_by(polys)
    if "outlet_mini_id" in table_g.columns:
        table_g = table_g.assign(enclosed_by=table_g["outlet_mini_id"].map(by).astype(object).fillna(""))
    gate.check("mini_enclosed", not by, f"{len(by)} of {len(polys)} minis lie inside one neighbour"
               + (f": {', '.join(list(by)[:10])}" if by else ""), warn_only=True)
    return by, table_g


def _run_basin(cfg, binp, paths, poly_ll, grid, gates, save_rasters, info, part=None):
    """Steps 1-8 on one working grid. `part` (parts.Part) runs one sub-basin of a basin delineated part
    by part: it adds the inflow of the upstream parts, links the units to the other parts and does the
    gauges whose watershed spans parts. Without it, this is the whole-basin run."""
    g_in, g_b, g_g = gates
    crs, transform, width, height, polygon = grid
    nodata = cfg.conditioning.nodata
    t1 = time.time()

    # ------------------------------------------------------------ 1. condition the DEM
    dem, inside, transform, crs = read_masked_dem(paths.raster("dem"), polygon, nodata)
    cell_km2 = io.cell_area_km2(transform)
    n_inside = int(inside.sum())
    if part is not None:
        part.set_grid(inside, transform)
        dem = part.wall_internal_edges(dem, nodata, g_b)
    del inside
    g_b.info("grid", f"{height} x {width} cells ({width * height / 1e6:.0f} M) of {abs(transform.a):g} m; "
                     f"{n_inside / 1e6:.1f} M inside the basin")
    log.info("basin %s: %d x %d cells, conditioning", binp.slug, height, width)
    c = condition(dem, transform, nodata, cfg.conditioning.fill_max_depth, with_slope=False)
    valid = dem != nodata
    del dem
    flw, d8, uparea = c.flw, c.d8, c.uparea_km2
    n_pits = n_pits_inside(flw, valid)
    g_b.check("no_interior_pits", n_pits == 0, f"{n_pits} interior pits")
    del valid
    # A part: `uparea` adds the area of the upstream parts along the D8 path of each inflow (snapping,
    # streams, terminal outlets, gauge areas). The units are built on `uparea_local`, exactly as the
    # incremental catchment of a parent below an upstream gauge is.
    uparea_local = uparea
    if part is not None:
        uparea = part.inject_inflows(flw, uparea_local, g_b)
    if save_rasters:
        io.write_raster(paths.raster("dem_conditioned"), c.dem, transform, crs, nodata, "float32")
        io.write_raster(paths.raster("d8"), d8, transform, crs, io.D8_NODATA, "uint8")
        io.write_raster(paths.raster("uparea_km2"), uparea, transform, crs, RASTER_NODATA, "float32")
    c.dem = None
    ncol = flw.shape[1]
    info["condition_s"] = round(time.time() - t1, 1)

    # ------------------------------------------------------------ 2. gauges, then mini-catchments
    t1 = time.time()
    st = gauges.load_stations(binp, cfg.gauge_overrides, cfg.extra_stations)
    snap_poly = polygon
    if part is not None:
        st = st[st["station_code"].isin(part.station_codes)].reset_index(drop=True)
        snap_poly = polygon.buffer(2 * abs(transform.a))  # a gauge assigned on the part edge counts as inside
    snap = gauges.snap_stations(st, snap_poly, crs, uparea, transform, cfg, g_g)
    snap = gauges.share_outlets(snap, flw, cfg, g_g)
    ok = snap[snap["status"] == "ok"].copy()
    ok["outlet_idx"] = ok["outlet_idx"].astype("int64")
    codes_at = ok.groupby("outlet_idx", sort=False)["station_code"].agg(";".join)  # one parent per outlet cell
    gidx = codes_at.index.to_numpy("int64")
    parents = terminal_parents(flw, uparea, cfg.partition_min_outlet_km2)
    parents["dem_uparea_km2"] = uparea_local.ravel()[parents["outlet_idx"].to_numpy("int64")].astype(float)
    parents = parents[~parents["outlet_idx"].isin(gidx)]  # a gauge on a terminal cell becomes that outlet
    gx, gy = flw.xy(gidx) if gidx.size else (np.empty(0), np.empty(0))
    gp = pd.DataFrame({"station_code": codes_at.to_numpy(), "outlet_idx": gidx,
                       "outlet_row": gidx // ncol, "outlet_col": gidx % ncol, "outlet_x": gx, "outlet_y": gy,
                       "dem_uparea_km2": uparea_local.ravel()[gidx].astype(float)})
    parents = pd.concat([parents, gp], ignore_index=True)
    parents["parent_id"] = np.arange(1, len(parents) + 1)
    parents["label"] = parents["parent_id"].astype("int32")
    g_b.info("parents", f"{len(parents) - len(gp)} terminal outlets + {len(gp)} gauge outlets ({len(ok)} gauges)")
    labels = flw.basins(idxs=parents["outlet_idx"].to_numpy("int64"), ids=parents["label"].to_numpy("uint32"))
    outlets, _ = units.pour_points(parents, labels, flw, d8, uparea_local, transform, cell_km2, cfg, g_b)
    del labels
    partition, table = units.build_units(outlets, flw, uparea_local, cell_km2, g_b)
    n = len(table)
    bid = binp.basin_id
    off = part.unit_offset if part is not None else 0
    table["mini_id"] = [f"{bid}{u + off:05d}" for u in table["unit_id"]]
    mid = dict(zip(table["unit_id"], table["mini_id"]))
    table["down_mini_id"] = table["down_id"].map(mid).fillna("")
    chains = topology.downstream_chains(dict(zip(table["unit_id"], table["down_id"])))
    table["terminal_mini_id"] = [mid[chains[u][-1]] for u in table["unit_id"]]
    cover = float((partition > 0).sum()) / max(n_inside, 1)
    g_b.check("unit_coverage_of_polygon", cover >= MIN_UNIT_COVERAGE,
              f"{100 * cover:.2f} % of the basin cells lie in a mini-catchment (the rest drain to small edge pits)",
              warn_only=True)
    a = table["area_km2"]
    g_b.info("mini_catchments", f"n {n}, area min {a.min():.1f}, median {a.median():.1f}, max {a.max():.1f} km2")
    if save_rasters:
        io.write_raster(paths.raster("mini_catchments"), partition, transform, crs, 0, "int32")
    if part is not None:
        part.register_units(table, chains, partition, flw, paths.raster("dem"), g_b)

    # gauge -> mini-catchments
    unit_of_idx = dict(zip(table["outlet_row"] * ncol + table["outlet_col"], table["unit_id"]))
    src, tgt = topology.edges(table)
    tab = table.set_index("unit_id")
    members, gauge_of_unit = {}, {}
    for r in ok.itertuples(index=False):
        u = unit_of_idx[int(r.outlet_idx)]
        members[r.station_code] = topology.upstream_of(u, src, tgt, table["unit_id"])
        gauge_of_unit.setdefault(u, []).append(r.station_code)
    check_min_area(table, gauge_of_unit, cfg.partition.min_unit_area_km2, g_b)
    # a gauge below the inflow of an upstream part: its watershed spans parts (`part` does it in step 7)
    cross = {code for code, m in members.items() if part is not None and part.receives_inflow(m)}
    cross_up = {}
    for r in ok.itertuples(index=False):
        up = float(uparea.ravel()[int(r.outlet_idx)])
        if r.station_code in cross:
            cross_up[r.station_code] = up
            continue
        area = float(tab.loc[members[r.station_code], "area_km2"].sum())
        g_g.check("gauge_area_equals_uparea", abs(area / up - 1) <= AREA_RTOL,
                  f"{r.station_code}: {area:.2f} km2 of minis vs {up:.2f} km2 D8 upstream area")
    info["partition_s"] = round(time.time() - t1, 1)

    # ------------------------------------------------------------ 3. geometry
    t1 = time.time()
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    polys = io.polygonize_labels(partition, transform, crs).set_index("unit_id").reindex(table["unit_id"])
    ox, oy = table["outlet_x"].to_numpy(), table["outlet_y"].to_numpy()
    table["outlet_lon"], table["outlet_lat"] = to_ll.transform(ox, oy)
    cen = polys.geometry.centroid
    table["centroid_lon"], table["centroid_lat"] = to_ll.transform(cen.x.to_numpy(), cen.y.to_numpy())
    if part is not None:
        part.add_polygons(polys)
    ws = {code: shapely.unary_union(polys.geometry.loc[m].values) for code, m in members.items() if code not in cross}
    reaches = tag_lines(streams.reaches_gdf(flw, uparea >= cfg.streams.threshold_km2, uparea, crs), partition,
                        transform)
    reaches.insert(0, "mini_id", reaches.pop("unit_id").map(mid).fillna(""))

    # ------------------------------------------------------------ 4. forcings (one IMD read for everything)
    index = pd.date_range(cfg.period.start, cfg.period.end, freq="D")
    codes = [code for code in ok["station_code"] if code not in cross]
    fpolys = gpd.GeoDataFrame({"unit_id": list(table["unit_id"]) + list(range(n + 1, n + 1 + len(codes)))},
                              geometry=list(polys.geometry.values) + [ws[c] for c in codes], crs=crs)
    forc = unit_forcings(fpolys, binp, index, g_b, poly_ll.total_bounds)
    mini_forc = {mid[u]: forc[u] for u in table["unit_id"]}
    gauge_forc = {c: forc[n + 1 + i] for i, c in enumerate(codes)}
    del forc
    paths.forcings.mkdir(parents=True, exist_ok=True)
    for k, df in mini_forc.items():
        io.write_csv(df, paths.forcings / f"{k}.csv")
    (paths.gauges / "forcings").mkdir(parents=True, exist_ok=True)
    for k, df in gauge_forc.items():
        io.write_csv(df, paths.gauges / "forcings" / f"{safe_code(k)}.csv")
    info["forcing_s"] = round(time.time() - t1, 1)

    # ------------------------------------------------------------ 5. rasters for the attributes
    t1 = time.time()
    dem, dem_nd = _read(paths.raster("dem"))
    dem = dem.astype("float32")
    bad = ~np.isfinite(dem)
    if dem_nd is not None:
        bad |= dem == np.float32(dem_nd)
    near = None
    if part is not None:  # the cells of the other parts keep their DEM: slope across a part edge as in one run
        near = part.other_parts_mask() & ~bad
    bad |= partition == 0
    if near is not None:
        bad &= ~near
    dem[bad] = nodata
    slope = slope_degrees(dem, transform, nodata, ~bad)
    if near is not None:
        bad |= near
    dem[bad] = np.nan
    slope[bad] = np.nan
    del bad, near
    distnc = flw.distnc.astype("float32")
    if part is not None:
        part.set_distances(distnc)
    smask = (uparea >= cfg.streams.threshold_km2) & (partition > 0)
    seg = np.zeros(partition.shape, dtype="float32")
    sidx = np.flatnonzero(smask.ravel())
    if sidx.size:
        x0, y0 = flw.xy(sidx)
        x1, y1 = flw.xy(flw.idxs_ds[sidx])
        seg.ravel()[sidx] = np.hypot(x0 - x1, y0 - y1)
    if part is not None:
        part.exit_steps(seg, smask)  # an exit pit's D8 step leads into the next part
    del smask, sidx, flw, c, d8, uparea, uparea_local
    oidx = (table["outlet_row"] * ncol + table["outlet_col"]).to_numpy("int64")
    table["outlet_elev"] = dem.ravel()[oidx]
    table["outlet_distnc_m"] = distnc.ravel()[oidx]
    table["n_upstream_minis"] = table["n_upstream_units"]

    soil_tab = attributes.smu_table(pd.read_csv(binp.soil_layers))
    smu, smu_nd = _read(paths.raster("soil_smu"))
    hsg_map = attributes.smu_lookup_map(smu, smu_nd, soil_tab["hsg_dom"], fill=0)
    hsg = np.empty(smu.shape, dtype="uint8")
    for i in range(0, smu.shape[0], 1000):  # by rows: the whole lookup takes 16 B a cell (10 GB for 04 Krishna)
        hsg[i:i + 1000] = hsg_map[i:i + 1000]
    lc = cfg.land
    lulc, lulc_nd = _read(paths.raster("lulc"))
    cn_table = attributes.load_cn_table(lc.cn_table)
    geol = gauges.geology(binp.geology, polygon, crs, partition.shape, transform)
    if geol is None:
        g_b.check("geol", False, "no GLHYMPS/GLHYMPS.shp in data_ingestion: geol.csv holds ids only", warn_only=True)
    else:
        inside = partition > 0
        g_b.info("geol", f"GLHYMPS covers {np.isfinite(geol['perm'][inside]).mean():.1%} of the mini-catchment cells")
        del inside
    dams = gauges.dams(binp.dams, polygon, crs, transform, partition.shape)
    dams["mini"] = partition[dams["row"].astype(int), dams["col"].astype(int)] if len(dams) else []
    arrays = {"dem": dem, "slope": slope, "distnc": distnc, "seg": seg, "lulc": lulc, "hsg": hsg, "smu": smu,
              "geol": geol}
    static = {"cell_km2": cell_km2, "lulc_nd": lulc_nd, "smu_nd": smu_nd, "lc": lc, "cn_table": cn_table,
              "soil_tab": soil_tab}
    del dem, slope, distnc, seg, lulc, hsg, smu, geol

    # ------------------------------------------------------------ 6. mini-catchment attributes
    zones = attributes.Zones(partition, n) if part is None else attributes.RecordingZones(partition, n)
    groups = describe(zones, arrays, table, dams_in(dams, dams["mini"].to_numpy() if len(dams) else []), static)
    if part is not None:
        part.keep_records(zones.records)
    del zones
    ids = list(table["mini_id"])
    mini = {k: attributes.keyed(v, "mini_id", ids) for k, v in groups.items()}
    mini["topo"]["down_mini_id"] = table["down_mini_id"].to_numpy()
    mini["topo"]["n_upstream_minis"] = table["n_upstream_minis"].to_numpy()
    mini["topo"]["is_headwater"] = (table["n_upstream_minis"] == 0).to_numpy()
    code_of_unit = {u: ";".join(codes) for u, codes in gauge_of_unit.items()}
    gauge_code = table["unit_id"].map(code_of_unit).astype(object).fillna("").to_numpy()
    mini["name"] = pd.DataFrame({"mini_id": ids, "basin_id": bid, "basin_name": binp.basin_name,
                                 "pfaf_code": table["pfaf_code"].to_numpy(),
                                 "terminal_mini_id": table["terminal_mini_id"].to_numpy(),
                                 "gauge_station_code": gauge_code})
    mini["clim"] = attributes.clim(mini_forc, cfg.period.start, cfg.period.end, key="mini_id")
    paths.attributes.mkdir(parents=True, exist_ok=True)
    for k in ("name", "topo", "clim", "land", "soil", "geol", "anth"):
        io.write_csv(mini[k], paths.attributes / f"{k}.csv")
    info["attributes_s"] = round(time.time() - t1, 1)

    # ------------------------------------------------------------ 7. gauge attributes, streamflow, QA
    t1 = time.time()
    gc = {"cfg": cfg, "binp": binp, "bid": bid, "index": index, "gate": g_g,
          "camels": gauges.CamelsReference(binp.camels_dir, crs)}
    out = {"g_rows": {k: [] for k in ("name", "topo", "clim", "hydro", "land", "soil", "geol", "anth")},
           "flows": {}, "qa": {}}
    for r in ok.itertuples(index=False):
        code, m = r.station_code, members[r.station_code]
        if code in cross:
            continue
        sub = tab.loc[m]
        r0, c0 = int(sub["bbox_row0"].min()), int(sub["bbox_col0"].min())
        r1, c1 = int(sub["bbox_row1"].max()), int(sub["bbox_col1"].max())
        sl = (slice(r0, r1), slice(c0, c1))
        mask = np.isin(partition[sl], m).astype("uint8")  # a 0/1 label grid; uint8 keeps a basin-sized window at 1 B a cell
        area = float(sub["area_km2"].sum())
        oi = int(r.outlet_idx)
        outlets = gauge_outlets(area, r, ws[code], to_ll, arrays["dem"].ravel()[oi], arrays["distnc"].ravel()[oi])
        dam_unit = np.isin(dams["mini"], m).astype(int) if len(dams) else []
        groups = describe(attributes.Zones(mask, 1), window(arrays, sl), outlets, dams_in(dams, dam_unit), static)
        up_g = sorted(c for u in m if u != unit_of_idx[oi] for c in gauge_of_unit.get(u, []))
        gauge_record(gc, r, groups, area, len(m), ws[code], mid[unit_of_idx[oi]], [mid[u] for u in m], up_g,
                     gauge_forc[code], out)
    if part is not None:
        cross_rows = ok[ok["station_code"].isin(cross)]
        outlet_vals = {r.station_code: (float(arrays["dem"].ravel()[int(r.outlet_idx)]),
                                        float(arrays["distnc"].ravel()[int(r.outlet_idx)]))
                       for r in cross_rows.itertuples(index=False)}
        part.write_cache(arrays, partition, dams)
        del arrays  # the cross-part gauges read every part's cells from the caches instead
        done = part.cross_gauges(cross_rows, members, unit_of_idx, gauge_of_unit, cross_up, outlet_vals, static,
                                 gc, to_ll, out)
        for code, (g_poly, forcing) in done.items():
            ws[code], gauge_forc[code] = g_poly, forcing
            io.write_csv(forcing, paths.gauges / "forcings" / f"{safe_code(code)}.csv")
            codes.append(code)
    # an unconfirmed small gauge keeps its flow; its area is not trusted, so no depth check (infinite area)
    for r in snap[snap["status"] == gauges.SMALL].itertuples(index=False):
        flow = gauge_streamflow(r.station_code, np.inf, binp.streamflow, cfg.streamflow, index)
        if flow is not None:
            out["flows"][r.station_code] = flow["q_cms"].to_numpy()
    qa = out["qa"]

    gdir = paths.gauges
    gdir.mkdir(parents=True, exist_ok=True)
    table_g = snap[["station_code", "name", "river", "lon", "lat", "overridden", "override_note", "confirmed",
                    "status", "snapped_lon", "snapped_lat", "snap_dist_m", "dem_uparea_km2", "mainstem_uparea_km2",
                    "shared_outlet_with"]].copy()
    if qa:  # a part may hold no gauge at all
        table_g = table_g.join(pd.DataFrame.from_dict(qa, orient="index"), on="station_code")
    if part is None:  # a part does not know the gauges upstream of it: parts.merge adds the column
        table_g = gauges.add_local_area(table_g)
        enclosed, table_g = flag_enclosed(polys.geometry.rename(index=mid), table_g, g_b)
    io.write_csv(table_g, gdir / "gauges.csv")
    if codes:
        (gdir / "attributes").mkdir(exist_ok=True)
        for k, rows in out["g_rows"].items():
            io.write_csv(pd.concat(rows, ignore_index=True), gdir / "attributes" / f"{k}.csv")
    if out["flows"]:
        q = pd.DataFrame({"year": index.year, "month": index.month, "day": index.day, **out["flows"]})
        io.write_csv(q, gdir / "streamflow.csv")
    info["gauges_s"] = round(time.time() - t1, 1)

    # ------------------------------------------------------------ 8. geometry file and run.json
    keep = ["mini_id", "down_mini_id", "terminal_mini_id", "pfaf_code", "gauge_station_code", "area_km2",
            "uparea_km2"]
    mini_geo = gpd.GeoDataFrame(table.assign(gauge_station_code=mini["name"]["gauge_station_code"].to_numpy())[keep],
                                geometry=polys.geometry.values, crs=crs)
    if part is None:
        mini_geo["enclosed_by"] = mini_geo["mini_id"].map(enclosed).astype(object).fillna("")
    outlets_geo = gpd.GeoDataFrame(mini_geo[keep].copy(),
                                   geometry=gpd.points_from_xy(table["outlet_x"], table["outlet_y"]), crs=crs)
    pts = [shapely.Point(x, y) if s == "ok" else None for x, y, s in
           zip(snap["outlet_x"], snap["outlet_y"], snap["status"])]
    rep_pts = gpd.GeoSeries(gpd.points_from_xy(snap["lon"], snap["lat"]), crs=4326).to_crs(crs)
    gauges_geo = gpd.GeoDataFrame(table_g, geometry=[p if p is not None else q for p, q in zip(pts, rep_pts)],
                                  crs=crs)
    ws_geo = gpd.GeoDataFrame({"station_code": codes, "area_km2": [qa[c]["area_km2"] for c in codes]},
                              geometry=[ws[c] for c in codes], crs=crs)
    boundary = gpd.GeoDataFrame({"basin_id": [bid], "basin_name": [binp.basin_name]}, geometry=[polygon], crs=crs)
    io.write_gpkg_layers({"boundary": boundary, "mini_catchments": mini_geo, "streams": reaches,
                          "outlets": outlets_geo, "gauges": gauges_geo, "gauge_watersheds": ws_geo}, paths.gpkg)
    io.write_json({
        "basin": binp.slug, "basin_id": bid, "basin_name": binp.basin_name, "pyhydro": __version__,
        "python": platform.python_version(), "pyflwdir": pyflwdir.__version__, "ingestion": str(binp.root),
        "sources": {"dem": str(binp.dem), "soil": str(binp.soil),
                    "lulc": str(binp.lulc[cfg.land.year]), "lulc_year": cfg.land.year},
        "crs_wkt": crs.to_wkt(), "transform": list(transform)[:6], "cell_km2": cell_km2,
        "cells": int(width * height), "cells_inside_basin": n_inside, "n_minis": n,
        "n_stations": len(snap), "n_gauges_ok": len(codes), "save_rasters": save_rasters,
        "part": part.name if part is not None else None,
        "config": cfg.model_dump(mode="json"),
    }, paths.run_json)
