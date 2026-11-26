"""Layer 2. Snap gauges onto the D8 stream network, with an audit record per gauge.

Ported from scripts/stage1_gauge_delineation/06_snap_gauges.py. Reported gauge
coordinates are rounded (+-1 to +-11 km), so delineating from them would start on a
hillslope. Per gauge:

* with a river network: match the nearest reach within `river_search_radius_m` (which
  river the gauge is on) and anchor the search on that reach; candidates must also lie
  within `river_corridor_m` of it. Without one: anchor on the gauge point itself;
* candidates are stream cells (uparea >= min_uparea_km2) within `radius_m` of the anchor,
  widened once to `radius_max_m` if none;
* keep the mainstem candidates (uparea >= mainstem_uparea_frac x the largest), then take
  the one closest to the reported gauge. Not the nearest stream cell: at Holehonnur the
  nearest drains 31 km2, the mainstem cell 121 m away drains 3415 km2;
* record-quality gates (pass-through by default), then two gauges on one cell: the
  closer snap keeps it, the other is rejected.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio.transform
import shapely
import shapely.ops

REPORT_COLS = [
    "gauge_id", "station_code", "station_name", "status", "reject_reason", "snap_method",
    "matched_river_id", "matched_river_name", "river_snap_dist_m", "snap_dist_m",
    "corridor_offset_m", "snap_radius_used_m", "n_candidates", "n_mainstem_candidates",
    "mainstem_uparea_km2", "outlet_idx", "outlet_row", "outlet_col", "outlet_x", "outlet_y",
    "dem_uparea_km2",
]

_EMPTY = (np.empty(0, "int64"),) + (np.empty(0, "float64"),) * 3


def candidate_cells(anchor, gauge_pt, reach_geom, uparea_km2, transform, radius_m, scfg, min_uparea):
    """Stream cells near `anchor` (and inside the reach corridor when a reach is given).

    Returns aligned (flat_idxs, uparea, dist_to_gauge_m, dist_to_reach_m). Distances are
    measured from the reported gauge, not the anchor: the outlet is chosen by proximity to
    the station as reported.
    """
    nrow, ncol = uparea_km2.shape
    row, col = rasterio.transform.rowcol(transform, anchor.x, anchor.y)
    half = int(np.ceil(radius_m / abs(transform.a)))
    r0, r1 = max(0, row - half), min(nrow, row + half + 1)
    c0, c1 = max(0, col - half), min(ncol, col + half + 1)
    if r0 >= r1 or c0 >= c1:
        return _EMPTY
    win = uparea_km2[r0:r1, c0:c1]
    on_stream = win >= min_uparea
    if not on_stream.any():
        return _EMPTY
    lr, lc = np.nonzero(on_stream)
    rows, cols = r0 + lr, c0 + lc
    xs, ys = rasterio.transform.xy(transform, rows, cols)
    xs, ys = np.asarray(xs), np.asarray(ys)
    d_anchor = np.hypot(xs - anchor.x, ys - anchor.y)
    if reach_geom is not None:
        d_reach = shapely.distance(shapely.points(xs, ys), reach_geom)
        keep = (d_anchor <= radius_m) & (d_reach <= scfg.river_corridor_m)
    else:
        d_reach = np.full(xs.shape, np.nan)
        keep = d_anchor <= radius_m
    if not keep.any():
        return _EMPTY
    idxs = (rows[keep] * ncol + cols[keep]).astype("int64")
    d_gauge = np.hypot(xs[keep] - gauge_pt.x, ys[keep] - gauge_pt.y)
    return idxs, win[on_stream][keep], d_gauge, d_reach[keep]


def snap_one(gauge_pt, reach_geom, uparea_km2, transform, scfg, min_uparea):
    """Snap one gauge; dict of diagnostics, or None if no candidate at radius_max_m."""
    anchor = gauge_pt if reach_geom is None else shapely.ops.nearest_points(reach_geom, gauge_pt)[0]
    for radius_m in (scfg.radius_m, scfg.radius_max_m):
        idxs, uparea, d_gauge, d_reach = candidate_cells(
            anchor, gauge_pt, reach_geom, uparea_km2, transform, radius_m, scfg, min_uparea)
        if idxs.size:
            break
    else:
        return None
    on_mainstem = uparea >= scfg.mainstem_uparea_frac * uparea.max()
    where = np.flatnonzero(on_mainstem)
    best = int(where[np.argmin(d_gauge[on_mainstem])])
    idx = int(idxs[best])
    row, col = divmod(idx, uparea_km2.shape[1])
    x, y = rasterio.transform.xy(transform, row, col)
    return {
        "river_snap_dist_m": float(anchor.distance(gauge_pt)),
        "snap_dist_m": float(d_gauge[best]),
        "corridor_offset_m": float(d_reach[best]),
        "snap_radius_used_m": float(radius_m),
        "n_candidates": int(idxs.size),
        "n_mainstem_candidates": int(where.size),
        "mainstem_uparea_km2": float(uparea.max()),
        "outlet_idx": idx, "outlet_row": int(row), "outlet_col": int(col),
        "outlet_x": float(x), "outlet_y": float(y),
        "dem_uparea_km2": float(uparea[best]),
    }


def resolve_duplicates(records: list[dict]) -> int:
    """Reject the further of two gauges snapped to one cell (zero-area incremental basin)."""
    by_cell: dict[int, list[dict]] = {}
    for rec in records:
        if rec["status"] == "snapped":
            by_cell.setdefault(rec["outlet_idx"], []).append(rec)
    n = 0
    for recs in by_cell.values():
        if len(recs) > 1:
            recs.sort(key=lambda r: r["snap_dist_m"])
            for rec in recs[1:]:
                rec["status"], rec["reject_reason"] = "rejected", "duplicate_outlet_cell"
                n += 1
    return n


def snap_gauges(gauges, rivers, uparea_km2, transform, scfg, min_uparea) -> pd.DataFrame:
    """One report row per gauge, in input order (`rivers` may be None)."""
    nrow, ncol = uparea_km2.shape
    west, south, east, north = rasterio.transform.array_bounds(nrow, ncol, transform)
    reach_geoms = None if rivers is None or rivers.empty else np.asarray(rivers.geometry.values)

    records = []
    for g in gauges.itertuples(index=False):
        pt = g.geometry
        rec = {"gauge_id": int(g.gauge_id), "station_code": g.station_code,
               "station_name": getattr(g, "station_name", ""), "status": "rejected",
               "reject_reason": "", "snap_method": "radius" if reach_geoms is None else "river_corridor"}
        records.append(rec)
        if not (west <= pt.x <= east and south <= pt.y <= north):
            rec["reject_reason"] = "outside_dem_bbox"
            continue
        reach_geom = None
        if reach_geoms is not None:
            d = shapely.distance(reach_geoms, pt)
            j = int(np.argmin(d))
            if d[j] > scfg.river_search_radius_m:
                rec["reject_reason"] = "no_river_within_radius"
                continue
            reach = rivers.iloc[j]
            reach_geom = reach.geometry
            rec["matched_river_id"] = str(reach.get(scfg.river_id_col, ""))
            rec["matched_river_name"] = reach.get(scfg.river_name_col, "")
        snap = snap_one(pt, reach_geom, uparea_km2, transform, scfg, min_uparea)
        if snap is None:
            rec["reject_reason"] = "no_stream_within_radius"
            continue
        rec.update(snap)
        pct_missing = getattr(g, "pct_missing", None)
        years = getattr(g, "record_length_years", None)
        if pct_missing is not None and pct_missing > scfg.max_pct_missing:
            rec["reject_reason"] = "pct_missing_above_limit"
            continue
        if years is not None and years < scfg.min_record_years:
            rec["reject_reason"] = "record_too_short"
            continue
        rec["status"] = "snapped"
    resolve_duplicates(records)
    df = pd.DataFrame(records).reindex(columns=REPORT_COLS)
    ok = df["status"] == "snapped"
    for c in ("outlet_idx", "outlet_row", "outlet_col"):
        df[c] = df[c].astype("Int64")
    df.loc[~ok, "outlet_idx"] = pd.NA
    return df
