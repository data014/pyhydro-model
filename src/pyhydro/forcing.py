"""Area-weighted daily forcing per mini-catchment: prcp, tmax, tmin, tavg, pet (CAMELS-IND columns).

The source is the gridded IMD archive downloaded by data_ingestion: one little-endian float32
file per variable and year, dims (day, lat, lon), lat/lon ascending from the grid origin given
in data/metadata/forcings_imd.json (rain 0.25 deg, temperature 1 deg). Weights are unit / cell
overlap areas over the unit area; each date renormalises over the cells that carry data, so
partial coverage and missing cells fall out of one expression and a unit with no data is NaN,
never 0. ET0: Hargreaves & Samani (1985), doi:10.13031/2013.26773, Ra from FAO-56 eqs. 21-25
(Allen et al. 1998), computed per grid cell, then area-weighted (Hargreaves is nonlinear in the
diurnal range, so the order matters).
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import shapely.geometry

log = logging.getLogger(__name__)

_LATENT_HEAT_MJ_PER_KG = 2.45
_SOLAR_CONSTANT_MJ_M2_MIN = 0.0820


def _is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def read_imd(var_dir, grid: dict, missing: float, years, bbox_ll):
    """(dates, values [T x cells] float32, cell names, lats, lons) of the IMD grid cells within
    bbox_ll (minlon, minlat, maxlon, maxlat) + one cell, for the given years. Cells that are
    missing on every day (sea) are dropped; `missing` becomes NaN."""
    lon0, lat0, step = float(grid["lon0"]), float(grid["lat0"]), float(grid["step"])
    nlon, nlat = int(grid["nlon"]), int(grid["nlat"])
    lats_all, lons_all = lat0 + step * np.arange(nlat), lon0 + step * np.arange(nlon)
    minx, miny, maxx, maxy = bbox_ll
    ilat = np.flatnonzero((lats_all >= miny - step) & (lats_all <= maxy + step))
    ilon = np.flatnonzero((lons_all >= minx - step) & (lons_all <= maxx + step))
    assert ilat.size and ilon.size, f"bbox {bbox_ll} lies outside the IMD grid of {var_dir}"
    parts, dates = [], []
    for y in years:
        path = Path(var_dir) / f"{int(y)}.grd"
        assert path.exists(), f"missing IMD file {path}"
        ndays = 366 if _is_leap(int(y)) else 365
        arr = np.fromfile(path, dtype="<f4")
        assert arr.size == ndays * nlat * nlon, (
            f"{path}: {arr.size} values, expected {ndays} x {nlat} x {nlon} (truncated download?)")
        cube = arr.reshape(ndays, nlat, nlon)[:, ilat][:, :, ilon].reshape(ndays, -1)
        parts.append(cube)
        dates.append(pd.date_range(f"{int(y)}-01-01", periods=ndays, freq="D"))
    values = np.concatenate(parts).astype("float32")
    values[np.isclose(values, missing, atol=1e-3)] = np.nan
    lat_g, lon_g = np.meshgrid(lats_all[ilat], lons_all[ilon], indexing="ij")
    lats, lons = lat_g.ravel(), lon_g.ravel()
    keep = np.isfinite(values).any(axis=0)
    cells = [f"{la:.3f}_{lo:.3f}" for la, lo in zip(lats[keep], lons[keep])]
    return dates[0].append(dates[1:]) if len(dates) > 1 else dates[0], values[:, keep], cells, lats[keep], lons[keep]


def slice_to_period(dates, values, index: pd.DatetimeIndex, label=""):
    """Reindex onto the run's daily index: missing days become NaN rows, never filled."""
    frame = pd.DataFrame(values, index=pd.DatetimeIndex(dates))
    missing = index.difference(frame.index)
    if len(missing):
        log.warning("%s is missing %d day(s) in the period; they become NaN", label, len(missing))
    return frame.reindex(index).to_numpy(dtype="float64")


def cell_polygons(cells, lats, lons, cell_size, grid_crs, crs_out) -> gpd.GeoDataFrame:
    half = cell_size / 2.0
    geoms = [shapely.geometry.box(lo - half, la - half, lo + half, la + half) for la, lo in zip(lats, lons)]
    return gpd.GeoDataFrame({"cell": cells, "cell_lat": lats, "cell_lon": lons},
                            geometry=geoms, crs=grid_crs).to_crs(crs_out)


def areal_weights(units: gpd.GeoDataFrame, cells: gpd.GeoDataFrame, id_col="unit_id"):
    """W [n_units x n_cells] = overlap area / unit area; rows sum to the covered fraction."""
    assert units.crs == cells.crs, "unit and cell CRS differ"
    unit_ids = units[id_col].to_numpy()
    upos = {int(u): i for i, u in enumerate(unit_ids)}
    cpos = {c: j for j, c in enumerate(cells["cell"])}
    inter = gpd.overlay(units[[id_col, "geometry"]], cells[["cell", "geometry"]],
                        how="intersection", keep_geom_type=True)
    inter = inter[~inter.geometry.is_empty]
    inter["area_m2"] = inter.geometry.area
    inter = inter[inter["area_m2"] > 0]
    unit_area = units.geometry.area.to_numpy()
    W = np.zeros((len(unit_ids), len(cpos)))
    for uid, c, a in zip(inter[id_col], inter["cell"], inter["area_m2"]):
        i = upos[int(uid)]
        W[i, cpos[c]] += a / unit_area[i]
    cov = W.sum(axis=1)
    assert (cov <= 1.0 + 1e-6).all(), "an areal weight row exceeds 1: grid cells overlap"
    return W, cov


def aggregate_panel(values, W):
    """(panel [T x units], observed [T x units]) area-weighted over the cells with data."""
    values = np.asarray(values, dtype="float64")
    finite = np.isfinite(values)
    num = np.where(finite, values, 0.0) @ W.T
    den = finite.astype("float64") @ W.T
    observed = den > 0
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=observed)
    return out, observed


def extraterrestrial_radiation_mm(lat_deg, doy):
    """Ra as water-equivalent depth (mm/day), FAO-56 eqs. 21-25; lat broadcast over columns."""
    phi = np.radians(np.asarray(lat_deg, dtype="float64"))
    J = np.asarray(doy, dtype="float64")
    if phi.ndim:
        phi, J = phi[None, :], J[:, None]
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi / 365.0 * J)
    decl = 0.409 * np.sin(2.0 * np.pi / 365.0 * J - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1.0, 1.0))
    ra = (24.0 * 60.0 / np.pi) * _SOLAR_CONSTANT_MJ_M2_MIN * dr * (
        ws * np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.sin(ws))
    return ra / _LATENT_HEAT_MJ_PER_KG


def hargreaves_et0(tmean_c, tmax_c, tmin_c, ra_mm_day):
    """0.0023 (Tmean + 17.8) sqrt(Tmax - Tmin) Ra, mm/day; range clipped at 0, NaN propagates."""
    rng = np.clip(np.asarray(tmax_c) - np.asarray(tmin_c), 0.0, None)
    return 0.0023 * (np.asarray(tmean_c) + 17.8) * np.sqrt(rng) * np.asarray(ra_mm_day)


def cellwise_et0(tmax, tmin, cell_lats, doy, W):
    ra = extraterrestrial_radiation_mm(cell_lats, doy)
    et0_cell = hargreaves_et0((tmax + tmin) / 2.0, tmax, tmin, ra)
    return aggregate_panel(et0_cell, W)[0]


def nearest_fallback(W, units: gpd.GeoDataFrame, cells: gpd.GeoDataFrame) -> int:
    """A unit that overlaps no grid cell takes the nearest cell (by distance to its interior
    point) with weight 1. Returns how many units needed it. Modifies W in place."""
    empty = np.flatnonzero(W.sum(axis=1) <= 0)
    if empty.size:
        rep = units.geometry.iloc[empty].representative_point().values
        cen = cells.geometry.centroid.values
        for i, p in zip(empty, rep):
            W[i, int(np.argmin(shapely.distance(cen, p)))] = 1.0
    return int(empty.size)


@functools.lru_cache(maxsize=6)
def _read_imd_cached(var_dir: str, grid_items: tuple, missing: float, years: tuple, bbox: tuple):
    log.info("reading IMD %s %d-%d", Path(var_dir).name, years[0], years[-1])
    return read_imd(var_dir, dict(grid_items), missing, years, bbox)


def _grid(binp, var, index, units, bbox_ll, gate=None):
    """(values [T x cells] on `index`, weights [units x cells], cell lats)."""
    spec = binp.imd_grids[var]
    years = tuple(range(index[0].year, index[-1].year + 1))
    bbox = tuple(round(float(v), 4) for v in bbox_ll)
    dates, vals, cells, lats, lons = _read_imd_cached(str(binp.imd_dir / var), tuple(sorted(spec["grid"].items())),
                                                      spec["missing"], years, bbox)
    vals = slice_to_period(dates, vals, index, var)
    polys = cell_polygons(cells, lats, lons, float(spec["grid"]["step"]), "EPSG:4326", units.crs)
    W, cov = areal_weights(units, polys)
    n_near = nearest_fallback(W, units, polys)
    if gate is not None:
        gate.check(f"{var}_grid_coverage", n_near == 0,
                   f"{len(cells)} cells of {spec['grid']['step']:g} deg; "
                   f"{int(((cov > 0) & (cov < 1 - 1e-9)).sum())} unit(s) partly outside (weights renormalise), "
                   f"{n_near} fully outside (nearest cell used)", warn_only=True)
    return vals, W, lats


FORCING_COLS = ["year", "month", "day", "prcp(mm/day)", "tmax(C)", "tmin(C)", "tavg(C)", "pet(mm/day)"]


def unit_forcings(units: gpd.GeoDataFrame, binp, index: pd.DatetimeIndex, gate, bbox_ll) -> dict[int, pd.DataFrame]:
    """{unit_id: daily frame in CAMELS-IND columns} for polygons `units` (unit_id, geometry).

    `bbox_ll` (lon/lat) bounds the grid cells read; pass the basin's, so one read serves every
    gauge of the basin. A unit outside a grid takes its nearest cell.
    """
    units = units.sort_values("unit_id").reset_index(drop=True)
    rain, W, _ = _grid(binp, "rain", index, units, bbox_ll, gate)
    prcp = aggregate_panel(rain, W)[0]
    tmax, W, lats = _grid(binp, "tmax", index, units, bbox_ll, gate)
    tmin, W2, _ = _grid(binp, "tmin", index, units, bbox_ll, gate)
    assert np.allclose(W, W2), "tmax and tmin grids differ"
    tmax_u, tmin_u = aggregate_panel(tmax, W)[0], aggregate_panel(tmin, W)[0]
    pet = cellwise_et0(tmax, tmin, lats, index.day_of_year.to_numpy(), W)
    out = {}
    for j, uid in enumerate(units["unit_id"].astype(int)):
        out[uid] = pd.DataFrame({
            "year": index.year, "month": index.month, "day": index.day,
            "prcp(mm/day)": prcp[:, j].round(3), "tmax(C)": tmax_u[:, j].round(3), "tmin(C)": tmin_u[:, j].round(3),
            "tavg(C)": ((tmax_u[:, j] + tmin_u[:, j]) / 2.0).round(3), "pet(mm/day)": pet[:, j].round(3)})
    return out
