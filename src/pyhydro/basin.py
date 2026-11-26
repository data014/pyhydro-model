"""Basin building blocks: the output layout, the working grid (warp of the data_ingestion
rasters), the masked DEM, terminal outlets. `pyhydro.run` puts them together
(docs/delineation.md, sections 2-3).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import rasterio.transform
import rasterio.windows
import shapely
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from . import io

log = logging.getLogger(__name__)


class BasinPaths:
    """File layout of one basin's output folder, outputs/<slug>/ (docs/delineation.md, section 5)."""

    def __init__(self, basin_dir: Path):
        self.root = Path(basin_dir)
        self.attributes = self.root / "attributes"
        self.forcings = self.root / "forcings"
        self.gauges = self.root / "gauges"
        self.rasters = self.root / "rasters"
        self.gpkg = self.root / "basin.gpkg"
        self.checks = self.root / "checks.csv"
        self.run_json = self.root / "run.json"

    def raster(self, name: str) -> Path:
        return self.rasters / f"{name}.tif"


def peak_rss_gb() -> float:
    """Peak resident memory of this process so far, in GB (NaN if unknown)."""
    try:
        import psutil

        info = psutil.Process().memory_info()
        return float(getattr(info, "peak_wset", getattr(info, "rss", math.nan))) / 1e9
    except Exception:  # noqa: BLE001
        try:
            import resource

            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KB on Linux
        except Exception:  # noqa: BLE001
            return math.nan


def working_crs(polygon_ll, crs_cfg: str) -> CRS:
    """`auto`: Albers equal-area centred on the basin, standard parallels at 1/6 and 5/6 of its
    latitude range (Snyder 1987, p. 99); otherwise the configured CRS (must be projected)."""
    if crs_cfg != "auto":
        crs = CRS.from_user_input(crs_cfg)
        assert crs.is_projected, f"grid.crs {crs_cfg} is not projected"
        return crs
    _, miny, _, maxy = polygon_ll.bounds
    c = polygon_ll.centroid
    h = maxy - miny
    lat1, lat2 = (miny + h / 6, maxy - h / 6) if h >= 0.6 else (c.y - 0.1, c.y + 0.1)
    return CRS.from_proj4(f"+proj=aea +lat_0={c.y:.5f} +lon_0={c.x:.5f} +lat_1={lat1:.5f} +lat_2={lat2:.5f} "
                          "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")


def working_grid(polygon_ll, gcfg, crs: CRS | None = None):
    """(crs, transform, width, height, polygon in that crs): whole cells of `resolution_m` over
    the polygon bbox + buffer, aligned to multiples of the cell size. Pass the whole basin's `crs`
    for a part of it: its grid is then a window of the basin grid (same CRS, same cell alignment)."""
    crs = crs or working_crs(polygon_ll, gcfg.crs)
    poly = gpd.GeoSeries([polygon_ll], crs=4326).to_crs(crs).iloc[0]
    res, buf = gcfg.resolution_m, gcfg.buffer_m
    minx, miny, maxx, maxy = poly.bounds
    x0, y1 = math.floor((minx - buf) / res) * res, math.ceil((maxy + buf) / res) * res
    x1, y0 = math.ceil((maxx + buf) / res) * res, math.floor((miny - buf) / res) * res
    width, height = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    return crs, Affine(res, 0, x0, 0, -res, y1), width, height, poly


def warp(src_path, dst_path, crs, transform, width, height, resampling, dtype, nodata, rows_per_strip=1024):
    """Warp a raster onto the working grid, one strip of rows at a time (low memory)."""
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = io.tmp_path_for(dst_path)
    profile = {"driver": "GTiff", "height": height, "width": width, "count": 1, "dtype": dtype, "crs": crs,
               "transform": transform, "nodata": nodata, "compress": "deflate", "tiled": True,
               "blockxsize": 512, "blockysize": 512, "bigtiff": "IF_SAFER", "num_threads": "ALL_CPUS"}
    with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"), rasterio.open(src_path) as src:
        src_nd = src.nodata
        with WarpedVRT(src, crs=crs, transform=transform, width=width, height=height, resampling=resampling,
                       nodata=src_nd, warp_mem_limit=512) as vrt, rasterio.open(tmp, "w", **profile) as dst:
            for r0 in range(0, height, rows_per_strip):
                win = rasterio.windows.Window(0, r0, width, min(rows_per_strip, height - r0))
                arr = vrt.read(1, window=win)
                out = arr.astype(dtype)
                if src_nd is not None:
                    out[arr == src_nd] = nodata
                dst.write(out, 1, window=win)
    io.finalize_atomic(tmp, dst_path)


def prepare_grid(binp, cfg, paths: BasinPaths, polygon_ll, crs: CRS | None = None):
    """Warp DEM (bilinear), ESA LULC and HWSD SMU (nearest) onto the working grid; a raster
    already on that grid and newer than its source is kept. Nearest takes the 10 m LULC pixel
    under each 30 m cell centre: a systematic sample, so zonal class fractions stay unbiased.
    Returns (crs, transform, width, height, polygon in the working crs)."""
    crs, transform, width, height, poly = working_grid(polygon_ll, cfg.grid, crs)
    year = cfg.land.year
    assert year in binp.lulc, (f"land.year {year}: no lulc/esa_worldcover_10m_{year}.tif for basin {binp.basin_id} "
                               f"(have {sorted(binp.lulc)})")
    jobs = [("dem", binp.dem, Resampling.bilinear, "float32", cfg.conditioning.nodata),
            ("soil_smu", binp.soil, Resampling.nearest, "uint16", 65535),
            ("lulc", binp.lulc[year], Resampling.nearest, "uint8", cfg.land.nodata)]
    for name, src, resampling, dtype, nodata in jobs:
        dst = paths.raster(name)
        if dst.exists() and dst.stat().st_mtime > Path(src).stat().st_mtime:
            with rasterio.open(dst) as d:
                if d.crs == crs and d.transform.almost_equals(transform) and d.shape == (height, width):
                    continue
        log.info("warping %s -> %s (%d x %d cells of %g m)", Path(src).name, dst.name, height, width,
                 cfg.grid.resolution_m)
        warp(src, dst, crs, transform, width, height, resampling, dtype, nodata)
    return crs, transform, width, height, poly


def read_masked_dem(path, polygon, nodata: float):
    """(dem float32 with nodata outside the polygon, inside mask, transform, crs) of the working grid."""
    with rasterio.open(path) as src:
        dem = src.read(1).astype("float32")
        transform, crs, src_nodata = src.transform, src.crs, src.nodata
    inside = rasterio.features.geometry_mask([polygon], out_shape=dem.shape, transform=transform, invert=True)
    bad = ~np.isfinite(dem) | ~inside
    if src_nodata is not None:
        bad |= dem == np.float32(src_nodata)
    dem[bad] = nodata
    return dem, inside, transform, crs


def terminal_parents(flw, uparea, min_area_km2: float) -> pd.DataFrame:
    """Every pit draining >= min_area_km2 (the largest always), as partition parents 1..K."""
    pits = flw.idxs_pit.astype("int64")
    up = uparea.ravel()[pits].astype("float64")
    order = np.argsort(-up, kind="stable")
    keep = order[(up[order] >= min_area_km2) | (np.arange(order.size) == 0)]
    idxs = pits[keep]
    rows, cols = np.divmod(idxs, flw.shape[1])
    xs, ys = flw.xy(idxs)
    k = np.arange(1, idxs.size + 1)
    return pd.DataFrame({"parent_id": k, "label": k.astype("int32"), "station_code": "",
                         "outlet_idx": idxs, "outlet_row": rows, "outlet_col": cols,
                         "outlet_x": xs, "outlet_y": ys, "dem_uparea_km2": up[keep]})


def tag_lines(lines: gpd.GeoDataFrame, labels: np.ndarray, transform, col: str = "unit_id") -> gpd.GeoDataFrame:
    """Unit id of each line at its midpoint (0 if outside every unit)."""
    if lines.empty:
        lines[col] = pd.Series(dtype="int64")
        return lines
    mid = shapely.line_interpolate_point(lines.geometry.values, 0.5, normalized=True)
    r, c = rasterio.transform.rowcol(transform, shapely.get_x(mid), shapely.get_y(mid))
    r = np.clip(np.asarray(r), 0, labels.shape[0] - 1)
    c = np.clip(np.asarray(c), 0, labels.shape[1] - 1)
    lines.insert(0, col, labels[r, c].astype("int64"))
    return lines
