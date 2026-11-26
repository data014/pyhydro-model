"""Input checks (docs/delineation.md, section 1).

`run_checks` (pyhydro check, and the start of pyhydro basin) checks the data_ingestion sources:
its own validation report for the basin, CRS / bounds / nodata of each raster, LULC classes and
soil units against their tables, the IMD files, and that pyhydro's forcing reader reproduces the
ingestion's basin-mean forcing. `check_prepared` then checks the rasters warped onto the working
grid: one grid for all, coverage of the basin, DEM range. Only metadata and sample windows are
read, so the checks are cheap on any basin.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import rasterio.windows
import shapely
from pyproj import CRS

from . import forcing
from .checks import Gate

log = logging.getLogger(__name__)
SAMPLE_WINDOWS = 64  # full-resolution 256 x 256 windows at random points of the basin
MIN_COVERAGE = 0.995
MAX_FORCING_GAP = 0.20  # a larger share of the basin outside a forcing grid is a FAIL
FORCING_TOL = {"rain": 0.05, "tmax": 0.05, "tmin": 0.05}  # mm/day, degC (the ingestion CSV is rounded)
FORCING_COL = {"rain": "rainfall_mm", "tmax": "tmax_c", "tmin": "tmin_c"}


def _sample(src, polygon, band: int = 1, n_windows: int = SAMPLE_WINDOWS, size: int = 256, seed: int = 0):
    """(values, inside-polygon mask) of `n_windows` full-resolution windows at random points of
    the polygon (polygon in the raster's CRS)."""
    rng = np.random.default_rng(seed)
    minx, miny, maxx, maxy = polygon.bounds
    pts = []
    while len(pts) < n_windows:
        xy = rng.uniform((minx, miny), (maxx, maxy), size=(4 * n_windows, 2))
        pts += xy[shapely.contains_xy(polygon, xy[:, 0], xy[:, 1])].tolist()
    vals, masks = [], []
    fill = src.nodata if src.nodata is not None else 0
    for x, y in pts[:n_windows]:
        r, c = src.index(x, y)
        win = rasterio.windows.Window(c - size // 2, r - size // 2, size, size)
        arr = src.read(band, window=win, boundless=True, fill_value=fill)
        inside = rasterio.features.geometry_mask([polygon], out_shape=arr.shape, transform=src.window_transform(win),
                                                 invert=True)
        vals.append(arr.ravel())
        masks.append(inside.ravel())
    return np.concatenate(vals), np.concatenate(masks)


def _valid(arr, nodata):
    ok = np.isfinite(arr) if arr.dtype.kind == "f" else np.ones(arr.shape, bool)
    if nodata is not None:
        ok &= arr != nodata
    return ok


def _to_crs(poly_ll, crs):
    import geopandas as gpd

    return gpd.GeoSeries([poly_ll], crs=4326).to_crs(crs).iloc[0]


# ------------------------------------------------------------------------------ sources
def check_ingestion_report(binp, gate: Gate) -> None:
    rows = binp.validation_rows()
    if not rows:
        gate.check("ingestion_validation", False, "no rows for this basin in data/metadata/validation_report.json "
                   "(run data_ingestion's validate.py)", warn_only=True)
        return
    bad = [r for r in rows if r["status"] != "pass"]
    gate.info("ingestion_validation", f"{len(rows) - len(bad)} of {len(rows)} data_ingestion checks pass")
    for r in bad:
        gate.check(f"ingestion_{r['check']}", False, f"{r['target']}: {r.get('detail', '')}",
                   warn_only=r["status"] == "warn")


def check_sources(binp, poly_ll, gate: Gate, lulc_year: int) -> None:
    rasters = {"dem": binp.dem, "soil": binp.soil}
    have = lulc_year in binp.lulc
    gate.check("lulc_year", have, f"ESA WorldCover {lulc_year}" + ("" if have else
               f": no lulc/esa_worldcover_10m_{lulc_year}.tif (have {sorted(binp.lulc)})"))
    if have:
        rasters["lulc"] = binp.lulc[lulc_year]
    for name, path in rasters.items():
        if not path.exists():
            gate.check(f"open_{name}", False, f"missing {path}")
            continue
        with rasterio.open(path) as src:
            gate.check(f"open_{name}", True, f"{path.name}: {src.width} x {src.height}, {src.dtypes[0]}, {src.crs}")
            gate.check(f"crs_{name}", src.crs is not None, f"{src.crs}")
            gate.check(f"nodata_{name}", src.nodata is not None, f"nodata = {src.nodata}", warn_only=True)
            if src.crs is None:
                continue
            poly = _to_crs(poly_ll, src.crs)
            # the ingestion clip uses all_touched, so the raster box holds the polygon up to half a cell
            box = shapely.box(*src.bounds).buffer(max(abs(src.res[0]), abs(src.res[1])))
            inside = box.contains(poly)
            gate.check(f"polygon_inside_{name}", inside, "basin polygon inside the raster bounds" if inside else
                       f"polygon bounds {tuple(round(v, 3) for v in poly.bounds)} exceed raster "
                       f"{tuple(round(v, 3) for v in src.bounds)}")
            if name == "lulc":
                vals, inside = _sample(src, poly)
                classes = set(np.unique(vals[inside & _valid(vals, src.nodata)]).astype(int).tolist())
                unknown = classes - set(binp.lulc_legend)
                gate.check(f"classes_{name}", not unknown, f"classes {sorted(classes)}"
                           + (f"; not in the ESA WorldCover legend: {sorted(unknown)}" if unknown else ""), warn_only=True)
    if binp.soil.exists() and binp.soil_layers.exists():
        with rasterio.open(binp.soil) as src:
            smu = src.read(1)
            ids = set(np.unique(smu[_valid(smu, src.nodata)]).astype(int).tolist())
        known = set(pd.read_csv(binp.soil_layers, usecols=["HWSD2_SMU_ID"])["HWSD2_SMU_ID"].astype(int))
        missing = ids - known
        gate.check("soil_units_in_table", not missing, f"{len(ids)} soil units"
                   + (f"; not in hwsd2_layers.csv: {sorted(missing)[:20]}" if missing else ""), warn_only=True)
    gate.check("stations", binp.stations is not None, f"{binp.stations}", warn_only=True)
    gate.check("streamflow", binp.streamflow is not None, f"{binp.streamflow}", warn_only=True)
    root = binp.root
    gate.check("grand_dams", binp.dams is not None, f"{binp.dams or root / 'GRanD_Version_1_1'}"
               + ("" if binp.dams else ": missing, anth.csv will count no dams"), warn_only=True)
    gate.check("glhymps", binp.geology is not None, f"{binp.geology or root / 'GLHYMPS'}"
               + ("" if binp.geology else ": missing, geol.csv holds ids only"), warn_only=True)
    if binp.camels_dir is None:
        gate.info("camels_reference", f"no {root / 'CAMELS_IND_All_Catchments'}: gauge areas are not compared")
    else:
        gate.check("camels_reference", True, f"{binp.camels_dir}")


def check_forcing(cfg, binp, poly_ll, gate: Gate) -> None:
    """IMD files for the period, grid coverage, and pyhydro's reader vs the ingestion basin mean."""
    import geopandas as gpd

    years = range(pd.Timestamp(cfg.period.start).year, pd.Timestamp(cfg.period.end).year + 1)
    usable = True
    for var, spec in binp.imd_grids.items():
        missing = [y for y in years if not (binp.imd_dir / var / f"{y}.grd").exists()]
        gate.check(f"forcing_files_{var}", not missing,
                   f"{len(years)} years" + (f"; missing {missing[:10]}" if missing else ""))
        g = spec["grid"]
        grid = shapely.box(g["lon0"] - g["step"] / 2, g["lat0"] - g["step"] / 2,
                           g["lon0"] + g["step"] * (g["nlon"] - 0.5), g["lat0"] + g["step"] * (g["nlat"] - 0.5))
        gap = poly_ll.difference(grid).area / poly_ll.area
        ok = gate.check(f"forcing_grid_{var}", gap <= MAX_FORCING_GAP,
                        f"{100 * gap:.2f} % of the basin outside the grid")
        usable &= ok and not missing
    if not usable:
        return
    if binp.forcing_mean is None:
        gate.info("forcing_reader", "no basin-mean forcings/timeseries.csv to compare with")
        return
    ref = pd.read_csv(binp.forcing_mean, parse_dates=["date"]).set_index("date")
    year = min(pd.Timestamp(cfg.period.end).year, int(ref.index.year.max()))
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    crs = CRS.from_proj4(f"+proj=aea +lat_0={poly_ll.centroid.y} +lon_0={poly_ll.centroid.x} "
                         f"+lat_1={poly_ll.bounds[1]} +lat_2={poly_ll.bounds[3]} +datum=WGS84 +units=m")
    unit = gpd.GeoDataFrame({"unit_id": [0]}, geometry=[_to_crs(poly_ll, crs)], crs=crs)
    for var in binp.imd_grids:
        vals, W, _ = forcing._grid(binp, var, idx, unit, poly_ll.bounds)
        ours = forcing.aggregate_panel(vals, W)[0][:, 0]
        theirs = ref[FORCING_COL[var]].reindex(idx).to_numpy("float64")
        d = float(np.nanmax(np.abs(ours - theirs)))
        gate.check(f"forcing_reader_{var}", d <= FORCING_TOL[var],
                   f"{year}: basin mean from the .grd files vs forcings/timeseries.csv, max |difference| {d:.4f}")


def run_checks(cfg, binp, gate: Gate | None = None):
    """All source checks. Returns (gate, basin polygon as a one-row GeoDataFrame in EPSG:4326)."""
    gate = gate or Gate("inputs")
    poly = binp.polygon()
    geom = poly.geometry.iloc[0]
    gate.check("basin_polygon", not geom.is_empty, f"{binp.basin_id} {binp.basin_name} ({binp.slug})")
    if not geom.is_valid:
        gate.check("basin_polygon_valid", False, "invalid geometry repaired with make_valid", warn_only=True)
        poly.loc[0, "geometry"] = shapely.make_valid(geom)
    check_ingestion_report(binp, gate)
    check_sources(binp, poly.geometry.iloc[0], gate, cfg.land.year)
    check_forcing(cfg, binp, poly.geometry.iloc[0], gate)
    return gate, poly


# ----------------------------------------------------------------------- working grid
def check_prepared(cfg, binp, paths, polygon, gate: Gate) -> None:
    """The warped rasters share one grid and cover the basin (`polygon` in the working CRS)."""
    names = ["dem", "soil_smu", "lulc"]
    with rasterio.open(paths.raster("dem")) as dem:
        ref = (dem.crs, dem.transform, dem.width, dem.height)
        for name in names:
            with rasterio.open(paths.raster(name)) as src:
                if name != "dem":
                    same = (src.crs == ref[0] and src.transform.almost_equals(ref[1])
                            and (src.width, src.height) == ref[2:])
                    gate.check(f"same_grid_{name}", same, "CRS, origin, cell size and shape equal the DEM's")
                vals, inside = _sample(src, polygon)
                ok = _valid(vals, src.nodata)
                cov = float(ok[inside].mean()) if inside.any() else 0.0
                gate.check(f"coverage_{name}", cov >= MIN_COVERAGE,
                           f"{100 * cov:.2f} % of sampled basin cells have data on the working grid",
                           warn_only=name != "dem")
                if name == "dem" and (ok & inside).any():
                    v = vals[ok & inside]
                    lo, hi = float(v.min()), float(v.max())
                    gate.check("dem_range", -100 < lo and hi < 9000, f"{lo:.1f} .. {hi:.1f} m (sampled windows)")
        gate.info("working_grid", f"{ref[3]} x {ref[2]} cells of {abs(ref[1].a):g} m; {ref[0].to_proj4()}")
