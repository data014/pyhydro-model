"""Shared fixtures: synthetic DEMs with known answers and a synthetic data_ingestion tree + basin run.

The Y-junction basin (200 x 200 cells of 30 m, UTM 43N) drains south through one outlet
on the bottom edge; two tributaries join the main stem at row 120. Every elevation is a
southward gradient plus a valley term, so all flow paths are known by construction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from affine import Affine
from pyproj import Transformer

CRS = "EPSG:32643"
CELL = 30.0
ORIGIN = (500_000.0, 1_700_000.0)
N = 200
JUNCTION = (120, 100)  # row, col
TRANSFORM = Affine(CELL, 0, ORIGIN[0], 0, -CELL, ORIGIN[1])


def _dist_to_segment(r, c, a, b):
    (r0, c0), (r1, c1) = a, b
    dr, dc = r1 - r0, c1 - c0
    t = np.clip(((r - r0) * dr + (c - c0) * dc) / (dr * dr + dc * dc), 0, 1)
    return np.hypot(r - (r0 + t * dr), c - (c0 + t * dc))


def y_junction_dem(n=N) -> np.ndarray:
    r, c = np.mgrid[0:n, 0:n].astype("float64")
    d = np.minimum.reduce([
        _dist_to_segment(r, c, JUNCTION, (n - 1, 100)),     # main stem to the south edge
        _dist_to_segment(r, c, (0, 30), JUNCTION),          # west tributary
        _dist_to_segment(r, c, (0, 170), JUNCTION),         # east tributary
    ])
    z = 500.0 - r * 1.0 + 0.8 * d
    # walls: keep every cell inside the basin except the outlet on the south edge
    return z.astype("float32")


def tilted_plane_with_pit(n=30) -> np.ndarray:
    r, _ = np.mgrid[0:n, 0:n].astype("float64")
    z = 100.0 - r
    z[15, 15] -= 20.0
    return z.astype("float32")


def write_tif(path, arr, transform=TRANSFORM, crs=CRS, nodata=-9999.0):
    bands = arr[None] if arr.ndim == 2 else arr
    with rasterio.open(path, "w", driver="GTiff", height=bands.shape[1], width=bands.shape[2],
                       count=bands.shape[0], dtype=bands.dtype, crs=crs, transform=transform,
                       nodata=nodata) as dst:
        dst.write(bands)


def cell_xy(row, col):
    return TRANSFORM * (col + 0.5, row + 0.5)


def cell_lonlat(row, col):
    x, y = cell_xy(row, col)
    return Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(x, y)


@pytest.fixture
def ydem():
    return y_junction_dem()


def write_grd(path, values):
    """IMD yearly binary: little-endian float32, dims (day, lat, lon)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(values, dtype="<f4").tofile(path)


def build_ingestion(tmp_path, lulc_extra_class=None, drop_grd_year=None, with_glhymps=True):
    """A minimal data_ingestion tree for basin 99 on the Y-junction DEM (layout of its README)."""
    import json

    import geopandas as gpd
    import shapely.geometry

    root = tmp_path / "data_ingestion"
    data = root / "data"
    slug = "99_test_river"
    b = data / "basins" / slug
    for d in ("dem", "lulc", "soil", "streamflow", "forcings"):
        (b / d).mkdir(parents=True, exist_ok=True)
    (data / "metadata").mkdir(parents=True, exist_ok=True)

    # boundary: the grid less a 3-cell margin, in EPSG:4326 like the ingestion
    x0, y1 = TRANSFORM * (3, 3)
    x1, y0 = TRANSFORM * (N - 3, N - 3)
    poly = gpd.GeoSeries([shapely.geometry.box(x0, y0, x1, y1)], crs=CRS).to_crs(4326)
    gpd.GeoDataFrame({"basin_id": ["99"]}, geometry=poly.values, crs=4326).to_file(b / "basin.geojson",
                                                                                   driver="GeoJSON")
    json.dump({"basins": [{"basin_id": "99", "basin_name": "Test river", "slug": slug,
                           "folder": f"data/basins/{slug}"}]}, open(data / "basins" / "basins_index.json", "w"))

    # DEM (int16 like SRTM, in its own CRS), LULC (another CRS and cell size), soil SMU (geographic)
    write_tif(b / "dem" / "srtm_gl1_30m.tif", y_junction_dem(), nodata=-32768)
    lon0, lat0 = cell_lonlat(0, 0)
    lon1, lat1 = cell_lonlat(N - 1, N - 1)
    # ESA WorldCover (geographic, finer than the grid): cropland west, tree cover east, a built-up corner
    lstep = 0.0001
    lnx, lny = int(np.ceil((lon1 - lon0) / lstep)) + 40, int(np.ceil((lat0 - lat1) / lstep)) + 40
    lulc = np.where(np.arange(lnx)[None, :] < lnx // 2, 40, 10).repeat(lny, axis=0).astype("uint8")
    lulc[:40, :40] = 50
    if lulc_extra_class is not None:
        lulc[lny // 4:3 * lny // 4, lnx // 4:3 * lnx // 4] = lulc_extra_class
    lulc_t = Affine(lstep, 0, lon0 - 20 * lstep, 0, -lstep, lat0 + 20 * lstep)
    write_tif(b / "lulc" / "esa_worldcover_10m_2021.tif", lulc, transform=lulc_t, crs="EPSG:4326", nodata=0)
    step = 0.01
    nx, ny = int(np.ceil((lon1 - lon0) / step)) + 4, int(np.ceil((lat0 - lat1) / step)) + 4
    smu_t = Affine(step, 0, lon0 - 2 * step, 0, -step, lat0 + 2 * step)
    smu = np.where(np.arange(nx)[None, :] < nx // 2, 100, 200).repeat(ny, axis=0).astype("uint16")
    write_tif(b / "soil" / "hwsd2_smu_30arcsec.tif", smu, transform=smu_t, crs="EPSG:4326", nodata=65535)
    rows = []
    # SMU 100: one loamy sand component (HSG A); SMU 200: 60 % clay (D) + 40 % loam (B)
    for smu_id, seq, share, tex, sand in ((100, 1, 100, 12, 80), (200, 1, 60, 3, 20), (200, 2, 40, 9, 40)):
        for layer, top, bot in (("D1", 0, 20), ("D2", 20, 40), ("D3", 40, 60), ("D4", 60, 80), ("D5", 80, 100)):
            rows.append({"HWSD2_SMU_ID": smu_id, "SEQUENCE": seq, "SHARE": share, "LAYER": layer, "TOPDEP": top,
                         "BOTDEP": bot, "SAND": sand if layer == "D1" else sand - 10, "SILT": 20,
                         "CLAY": 100 - sand - 20,
                         "COARSE": 5, "BULK": 1.4, "ORG_CARBON": 1.0 if layer == "D1" else -9, "AWC": 150,
                         "TEXTURE_USDA": tex})
    pd.DataFrame(rows).to_csv(b / "soil" / "hwsd2_layers.csv", index=False)

    # IMD grids: spatially uniform values, so the basin mean is the value itself
    dates = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    rng = np.random.default_rng(0)
    base = {"rain": 3.0 + 3 * rng.random(len(dates)), "tmax": 32.0 + rng.random(len(dates)),
            "tmin": 20.0 + rng.random(len(dates))}
    grid = {"lon0": round(lon0 - 0.1, 3), "lat0": round(lat1 - 0.1, 3), "step": 0.05, "nlon": 8, "nlat": 8}
    for var, series in base.items():
        for year in (2000, 2001):
            if year == drop_grd_year and var == "rain":
                continue
            sel = dates.year == year
            cube = np.repeat(series[sel][:, None, None], 8, axis=1).repeat(8, axis=2)
            write_grd(data / "raw" / "forcings_imd" / var / f"{year}.grd", cube)
    json.dump({"variables": {v: {"grid": grid, "missing": -999.0 if v == "rain" else 99.9} for v in base}},
              open(data / "metadata" / "forcings_imd.json", "w"))
    pd.DataFrame({"date": dates, "rainfall_mm": base["rain"].round(3), "tmin_c": base["tmin"].round(3),
                  "tmax_c": base["tmax"].round(3)}).to_csv(b / "forcings" / "timeseries.csv", index=False)
    legend = {"10": "Tree cover", "20": "Shrubland", "30": "Grassland", "40": "Cropland", "50": "Built-up",
              "60": "Bare / sparse vegetation", "70": "Snow and ice", "80": "Permanent water bodies",
              "90": "Herbaceous wetland", "95": "Mangroves", "100": "Moss and lichen"}
    json.dump({"legend": legend}, open(data / "metadata" / "lulc_esa_worldcover.json", "w"))
    json.dump({"checks": [{"check": "basin_metadata", "target": slug, "status": "pass", "detail": ""}]},
              open(data / "metadata" / "validation_report.json", "w"))

    # gauges: near the basin outlet, mid west tributary (60 m off the channel), one far outside
    st = []
    for code, name, (rr, cc) in (("G-1", "Outlet", (190, 100)), ("G 2", "West", (60, 65)), ("G-4", "East", (60, 135))):
        lon, lat = cell_lonlat(rr, cc + 2)
        st.append({"station_id": len(st) + 1, "station_code": code, "station_name": name, "river_name": "Y",
                   "lat": lat, "lon": lon})
    st.append({"station_id": 9, "station_code": "G-3", "station_name": "Far", "river_name": "", "lat": 30.0,
               "lon": 70.0})
    pd.DataFrame(st).to_csv(b / "streamflow" / "stations.csv", index=False)
    v = 0.05 + 0.01 * np.sin(np.arange(len(dates)) / 58.0)
    v[5], v[6] = -999.0, -1.0
    # G-4 reports far more water than rain falls on its few km2: a mislocated gauge (runoff ratio >> 1)
    pd.DataFrame({"date": dates, "G-1": v, "G-4": 2.0}).to_csv(b / "streamflow" / "streamflow.csv", index=False)

    # GRanD at the data_ingestion root: one irrigation dam on the east tributary
    x, y = cell_xy(70, 129)
    (root / "GRanD_Version_1_1").mkdir()
    gpd.GeoDataFrame({"GRAND_ID": [7], "YEAR": [1980], "CAP_MCM": [50.0], "MAIN_USE": ["Irrigation"]},
                     geometry=[shapely.geometry.Point(x, y)], crs=CRS).to_crs(4326).to_file(
        root / "GRanD_Version_1_1" / "GRanD_dams_v1_1.shp")

    # GLHYMPS at the data_ingestion root: crystalline rock west of column 100; east of it GUM sediment
    # (porosity stored as 0) below row 50 and a no-data polygon (GUM_K 0, log k 0) above it
    if with_glhymps:
        (root / "GLHYMPS").mkdir()
        gx0, gy1 = TRANSFORM * (0, 0)
        gxm, gym = TRANSFORM * (100, 50)
        gx1, gy0 = TRANSFORM * (N, N)
        polys = [shapely.geometry.box(gx0, gy0, gxm, gy1), shapely.geometry.box(gxm, gy0, gx1, gym),
                 shapely.geometry.box(gxm, gym, gx1, gy1)]
        gpd.GeoDataFrame({"GUM_K": [1, 2, 0], "logK_Ferr_": [-1410, -1052, 0], "Porosity_x": [1, 0, 0],
                          "K_stdev_x1": [150, 161, 0]}, geometry=polys, crs=CRS).to_crs("ESRI:54034").to_file(
            root / "GLHYMPS" / "GLHYMPS.shp")
    return tmp_path


def add_gauges(base, *gauges, flow=0.05):
    """Append (code, name, row, col) stations, each with a constant flow record, to the synthetic tree."""
    folder = base / "data_ingestion" / "data" / "basins" / "99_test_river" / "streamflow"
    st = pd.read_csv(folder / "stations.csv", dtype={"station_code": str})
    q = pd.read_csv(folder / "streamflow.csv")
    for code, name, row, col in gauges:
        lon, lat = cell_lonlat(row, col)
        st.loc[len(st)] = {"station_id": 100 + len(st), "station_code": code, "station_name": name,
                           "river_name": "Y", "lat": lat, "lon": lon}
        q[code] = flow
    st.to_csv(folder / "stations.csv", index=False)
    q.to_csv(folder / "streamflow.csv", index=False)


def make_config(base, **overrides) -> Path:
    """Write a config for the synthetic ingestion tree; dict overrides merge one level deep."""
    cfg = {
        "root": ".",
        "ingestion": "data_ingestion",
        "grid": {"resolution_m": 30, "buffer_m": 0},
        "period": {"start": "2000-01-01", "end": "2001-12-31"},
        "snapping": {"radius_m": 300, "radius_max_m": 600, "min_gauge_area_km2": 0},
        "streams": {"threshold_km2": 0.5},
        "partition": {"min_unit_area_km2": 1.0, "pfafstetter": {"target_unit_area_km2": 3.0, "depth_max": 3}},
        "streamflow": {"qc_max_mm_per_day": 1000},
        "output": {"dir": "outputs"},
    }
    for k, v in overrides.items():
        cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    path = base / "pyhydro.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture(scope="session")
def synthetic_basin(tmp_path_factory):
    """`pyhydro run --save-rasters` on the synthetic ingestion tree: (config, basin folder)."""
    from pyhydro.config import load_config
    from pyhydro.run import run

    base = build_ingestion(tmp_path_factory.mktemp("basin"))
    cfg = load_config(make_config(base))
    return cfg, run(cfg, "99", save_rasters=True)
