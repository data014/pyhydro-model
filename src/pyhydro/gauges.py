"""CWC gauges of a basin: stations (+ manual coordinate overrides), snapping onto the working
grid, and the gauge-side helpers of the run (periods, dams, geology, CAMELS-IND reference).

Gauges are keyed by CWC station_code everywhere (docs/delineation.md, section 4).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
import rasterio.transform
import shapely
from pyproj import Transformer

from . import attributes, ingestion, snapping

log = logging.getLogger(__name__)


def _norm(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def extra_stations(binp, extra) -> pd.DataFrame | None:
    """Rows of `extra` (config.ExtraStationsConfig) for this basin, in the ingestion stations' columns."""
    if extra is None or extra.file is None or str(binp.basin_id).upper() not in {str(b).upper() for b in extra.basins}:
        return None
    x = pd.read_csv(extra.file, dtype={"station_code": str})
    if "basin_file" in x.columns:
        x = x[x["basin_file"].map(_norm) == _norm(binp.basin_name)]
    lat = x["latitude"] if "latitude" in x.columns else x["lat"]
    lon = x["longitude"] if "longitude" in x.columns else x["lon"]
    return pd.DataFrame({"station_code": x["station_code"].astype(str).str.strip(),
                         "name": x["station_name"].astype(str).str.strip(),
                         "river": x.get("river_name", pd.Series("", index=x.index)).fillna("").astype(str),
                         "lon": lon.astype(float), "lat": lat.astype(float)}).reset_index(drop=True)


QA_DECISIONS = Path("gauge_qa") / "decisions.csv"  # inside the basin folder of data_ingestion


def apply_qa_decisions(st: pd.DataFrame, binp, qa) -> pd.DataFrame:
    """Apply the gauge QA's decisions (data_ingestion `python -m gauge_qa`): drop the `drop` rows, move the
    `move` rows to the QA's lon/lat (overridden=True). `qa`: config.GaugeQAConfig."""
    path = Path(binp.folder) / QA_DECISIONS
    hint = f"run `python -m gauge_qa --basins {binp.basin_id}` in {binp.root} first"
    problem = None
    if not path.exists():
        problem = f"basin {binp.basin_id} has no gauge QA decisions ({path})"
    elif binp.stations is not None and path.stat().st_mtime < Path(binp.stations).stat().st_mtime:
        problem = f"{path} is older than {binp.stations} (stations changed after the QA)"
    if problem:
        if qa.required:
            raise RuntimeError(f"{problem}: {hint}")
        log.warning("%s; continuing without gauge QA (gauge_qa.required: false)", problem)
        if not path.exists():
            return st
    d = pd.read_csv(path, dtype={"station_code": str})
    d["key"] = d["station_code"].str.strip().str.upper()
    d = d.drop_duplicates("key", keep="last").set_index("key")
    key = st["station_code"].str.strip().str.upper()
    missing = sorted(set(key) - set(d.index))
    if missing:
        msg = f"{len(missing)} gauge(s) not covered by {path} (e.g. {missing[:5]})"
        if qa.required:
            raise RuntimeError(f"{msg}: {hint}")
        log.warning(msg)
    action = key.map(d["action"]).fillna("keep")
    mv = (action == "move").to_numpy()
    st.loc[mv, "lon"] = key[mv].map(d["lon"]).astype(float)
    st.loc[mv, "lat"] = key[mv].map(d["lat"]).astype(float)
    st.loc[mv, "overridden"] = True
    st.loc[mv, "override_note"] = "gauge_qa: " + key[mv].map(d["reason"]).fillna("").astype(str)
    drop = (action == "drop").to_numpy()
    log.info("gauge QA (%s): %d keep, %d move, %d drop", path.name, int((~mv & ~drop).sum()), int(mv.sum()),
             int(drop.sum()))
    for code, why in zip(st.loc[drop, "station_code"], key[drop].map(d["reason"])):
        log.info("  dropped %s: %s", code, why)
    return st[~drop].reset_index(drop=True)


def load_stations(binp, overrides_path=None, extra=None, qa=None) -> pd.DataFrame:
    """The basin's stations (station_code, name, river, lon, lat) with `overridden` and `override_note`.
    `overrides_path`: optional CSV station_code, lon, lat, note (hand-checked coordinates).
    `extra`: config.ExtraStationsConfig, gauges added to the ingestion list (no streamflow needed).
    `qa`: config.GaugeQAConfig, apply the gauge QA's keep / move / drop first (None: not applied; the
    QA itself loads the stations this way)."""
    st = ingestion.stations(binp)
    ex = extra_stations(binp, extra)
    if ex is not None and len(ex):
        new = ex[~ex["station_code"].str.upper().isin(set(st["station_code"].str.upper()))]
        new = new.drop_duplicates("station_code")
        st = pd.concat([st, new], ignore_index=True)
        log.info("%d extra station(s) from %s (%d already in data_ingestion)", len(new), extra.file,
                 len(ex) - len(new))
    st["overridden"], st["override_note"] = False, ""
    if qa is not None:
        st = apply_qa_decisions(st, binp, qa)
    if overrides_path is not None and Path(overrides_path).exists():
        ov = pd.read_csv(overrides_path, dtype={"station_code": str}, comment="#")
        if len(ov):
            ov["key"] = ov["station_code"].str.strip().str.upper()
            ov = ov.drop_duplicates("key", keep="last").set_index("key")
            key = st["station_code"].str.upper()
            hit = key.isin(ov.index)
            st.loc[hit, "lon"] = key[hit].map(ov["lon"]).astype(float)
            st.loc[hit, "lat"] = key[hit].map(ov["lat"]).astype(float)
            st.loc[hit, "overridden"] = True
            if "note" in ov:
                st.loc[hit, "override_note"] = key[hit].map(ov["note"]).fillna("").astype(str)
            log.info("gauge overrides applied to %d station(s)", int(hit.sum()))
    return st


def snap_stations(st: pd.DataFrame, polygon, crs, uparea, transform, cfg, gate) -> pd.DataFrame:
    """One row per station: status (ok | outside_basin | not_snapped: <reason>), snap diagnostics and
    the outlet cell (outlet_idx on the working grid)."""
    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = to_crs.transform(st["lon"].to_numpy(float), st["lat"].to_numpy(float))
    pts = gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=crs)
    inside = shapely.contains(polygon, pts.values)
    g = gpd.GeoDataFrame({"gauge_id": np.arange(1, len(st) + 1), "station_code": st["station_code"],
                          "station_name": st["name"]}, geometry=pts.values, crs=crs)
    rivers = None
    if cfg.river_network is not None:
        rivers = io_lines(cfg.river_network, polygon.bounds, crs, cfg.snapping.river_search_radius_m)
    rep = snapping.snap_gauges(g[inside].reset_index(drop=True), rivers, uparea, transform, cfg.snapping,
                               cfg.snap_min_uparea_km2) if inside.any() else pd.DataFrame(columns=snapping.REPORT_COLS)
    rep = rep.set_index("station_code")
    out = st.copy()
    out["status"] = np.where(inside, "", "outside_basin")
    for col in ("snap_dist_m", "dem_uparea_km2", "outlet_idx", "outlet_x", "outlet_y"):
        out[col] = out["station_code"].map(rep[col]) if len(rep) else np.nan
    snapped = out["station_code"].map(rep["status"]) if len(rep) else pd.Series("", index=out.index)
    reason = out["station_code"].map(rep["reject_reason"]) if len(rep) else pd.Series("", index=out.index)
    ok = inside & (snapped == "snapped").to_numpy()
    out.loc[ok, "status"] = "ok"
    bad = inside & ~ok
    out.loc[bad, "status"] = "not_snapped: " + reason[bad].fillna("").astype(str)
    out["outlet_idx"] = pd.to_numeric(out["outlet_idx"], errors="coerce").astype("Int64")
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = to_ll.transform(out["outlet_x"].to_numpy(float), out["outlet_y"].to_numpy(float))
    out["snapped_lon"], out["snapped_lat"] = lon, lat
    for r in out.itertuples(index=False):
        gate.check("gauge_snapped", r.status == "ok", f"{r.station_code} {r.name}: {r.status}"
                   + (f", {r.snap_dist_m:.0f} m, {r.dem_uparea_km2:.1f} km2" if r.status == "ok" else ""),
                   warn_only=True)
    return out.reset_index(drop=True)


def io_lines(path, bounds, crs, pad_m):
    from .io import load_lines_near

    return load_lines_near(path, bounds, crs, pad_m)


def periods(cfg, station_code: str):
    """(start, end) of a gauge's clim / hydro: its training years if listed in data_split, else `period`."""
    start, end = pd.Timestamp(cfg.period.start), pd.Timestamp(cfg.period.end)
    path = cfg.data_split
    if path is not None and Path(path).exists():
        table = {k.strip().upper(): v for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}
        split = table.get(str(station_code).strip().upper())
        if split and split.get("train") is not None and split.get("val") is not None:  # null split -> `period`
            start = max(start, pd.Timestamp(f"{int(split['train'])}-01-01"))
            end = min(end, pd.Timestamp(f"{int(split['val']) - 1}-12-31"))
    return start, end


def dams(path, polygon, crs, transform, shape) -> pd.DataFrame:
    """GRanD dams inside the basin: row, col (working grid), CAP_MCM, YEAR, MAIN_USE. `path`: GRanD dams or None."""
    cols = ["row", "col", "CAP_MCM", "YEAR", "MAIN_USE"]
    if path is None:
        return pd.DataFrame(columns=cols)
    layer_crs = gpd.read_file(path, rows=1).crs
    bbox = gpd.GeoSeries([polygon], crs=crs).to_crs(layer_crs).total_bounds
    d = gpd.read_file(path, bbox=tuple(bbox)).to_crs(crs)
    if d.empty:
        return pd.DataFrame(columns=cols)
    r, c = rasterio.transform.rowcol(transform, d.geometry.x.to_numpy(), d.geometry.y.to_numpy())
    d = d.assign(row=np.asarray(r), col=np.asarray(c))
    inb = (d["row"] >= 0) & (d["col"] >= 0) & (d["row"] < shape[0]) & (d["col"] < shape[1])
    return pd.DataFrame(d.loc[inb, cols]).reset_index(drop=True)


GLHYMPS_COLS = ["GUM_K", "logK_Ferr_", "Porosity_x", "K_stdev_x1"]


def geology(path, polygon, crs, shape, transform):
    """GLHYMPS 2.0 on the working grid: {'perm': log10 k, 'poro': porosity, 'cls': class code (-1 = no data)},
    or None when `path` is None (docs/attributes.md, geol.csv)."""
    if path is None:
        return None
    layer_crs = gpd.read_file(path, rows=1).crs
    box = shapely.box(*gpd.GeoSeries([polygon], crs=crs).to_crs(layer_crs).total_bounds)
    layer = gpd.read_file(path, bbox=box.bounds, columns=GLHYMPS_COLS)
    # clip first: one GUM polygon can span half of India, and reprojecting it whole is slow
    layer = layer.assign(geometry=layer.geometry.intersection(box))
    layer = layer[~layer.geometry.is_empty].to_crs(crs)
    attrs = attributes.classify_glhymps(layer["GUM_K"], layer["logK_Ferr_"], layer["Porosity_x"], layer["K_stdev_x1"])
    keep = (attrs["cls"] >= 0).to_numpy()
    geoms = layer.geometry.to_numpy()[keep]
    attrs = attrs[keep]

    def burn(values, fill, dtype):
        if not len(geoms):
            return np.full(shape, fill, dtype=dtype)
        return rasterio.features.rasterize(list(zip(geoms, values)), out_shape=shape, transform=transform,
                                           fill=fill, dtype=dtype)

    return {"perm": burn(attrs["logk"].to_numpy(), np.nan, "float32"),
            "poro": burn(attrs["porosity"].to_numpy(), np.nan, "float32"),
            "cls": burn(attrs["cls"].to_numpy(), -1, "int32")}


class CamelsReference:
    """CAMELS-IND stations, catchments and areas, for the area / IoU comparison of a gauge watershed."""

    def __init__(self, camels_dir, crs):
        self.ok = camels_dir is not None and Path(camels_dir).exists()
        if not self.ok:
            return
        merged = Path(camels_dir) / "shapefiles_catchment" / "merged"
        self.crs = crs
        self.stations = gpd.read_file(merged / "all_gauge_stations.shp").to_crs(crs)
        self.catchments = gpd.read_file(merged / "all_catchments.shp")
        topo = pd.read_csv(Path(camels_dir) / "attributes_csv" / "camels_ind_topo.csv", dtype={"gauge_id": str})
        self.area = dict(zip(topo["gauge_id"].str.zfill(5), topo["ghi_area"]))

    def compare(self, lon, lat, ws_poly, max_dist_m: float = 2000.0) -> dict:
        empty = {"camels_gauge_id": "", "camels_iou": np.nan, "camels_area_km2": np.nan}
        if not self.ok:
            return empty
        p = gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs=4326).to_crs(self.crs).iloc[0]
        dist = self.stations.distance(p)
        if dist.min() > max_dist_m:
            return empty
        gid = str(self.stations.loc[dist.idxmin(), "gauge_id"]).zfill(5)
        cat = self.catchments[self.catchments["gauge_id"].astype(str).str.zfill(5) == gid].to_crs(self.crs)
        ref = shapely.unary_union(cat.geometry.values) if len(cat) else None
        iou = float(ws_poly.intersection(ref).area / ws_poly.union(ref).area) if ref is not None else np.nan
        return {"camels_gauge_id": gid, "camels_iou": iou, "camels_area_km2": float(self.area.get(gid, np.nan))}
