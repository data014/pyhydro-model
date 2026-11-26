"""Raster and table IO: window reads, polygonizing, atomic writes.

Every writer stages to a sibling `<stem>.tmp<suffix>` and publishes with os.replace,
so an interrupted run never leaves a half-written output that the step cache would
mistake for a finished one (ported from scripts/common.py).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyflwdir
import rasterio
import rasterio.features
import rasterio.transform
import rasterio.windows
import shapely
import shapely.geometry
import shapely.ops

log = logging.getLogger(__name__)

D8_NODATA = 247  # pyflwdir core_d8 missing value


# ------------------------------------------------------------------- atomic writes
def tmp_path_for(path: Path) -> Path:
    """'foo.gpkg' -> 'foo.tmp.gpkg': keep the suffix so GDAL infers the right driver."""
    return path.with_name(path.stem + ".tmp" + path.suffix)


def finalize_atomic(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)


def _staged(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path_for(path)
    tmp.unlink(missing_ok=True)
    return tmp


def write_raster(path, arr, transform, crs, nodata, dtype=None) -> None:
    path = Path(path)
    tmp = _staged(path)
    dtype = dtype or arr.dtype
    profile = {"driver": "GTiff", "height": arr.shape[0], "width": arr.shape[1], "count": 1,
               "dtype": dtype, "crs": crs, "transform": transform, "nodata": nodata,
               "compress": "deflate", "tiled": True, "bigtiff": "IF_SAFER"}
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(arr.astype(dtype, copy=False), 1)
    finalize_atomic(tmp, path)


def write_csv(df: pd.DataFrame, path) -> None:
    path = Path(path)
    tmp = _staged(path)
    df.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    finalize_atomic(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path, pd.Timestamp)):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _no_nan(o):
    """NaN / inf -> None, so the file is strict JSON."""
    if isinstance(o, dict):
        return {k: _no_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_no_nan(v) for v in o]
    if isinstance(o, (float, np.floating)) and not np.isfinite(o):
        return None
    return o


def write_json(obj, path) -> None:
    path = Path(path)
    tmp = _staged(path)
    tmp.write_text(json.dumps(_no_nan(obj), indent=2, default=_json_default, allow_nan=False), encoding="utf-8")
    finalize_atomic(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_gpkg_layers(layers: dict[str, gpd.GeoDataFrame], path) -> None:
    """Write several layers into one GeoPackage, atomically as a whole."""
    path = Path(path)
    tmp = _staged(path)
    for name, gdf in layers.items():
        gdf.to_file(tmp, layer=name, driver="GPKG")
    finalize_atomic(tmp, path)


# -------------------------------------------------------------------------- rasters
def read_raster(path, band: int = 1):
    """(array, transform, crs) of one band."""
    with rasterio.open(path) as src:
        return src.read(band), src.transform, src.crs


def read_window(src_path, row0: int, col0: int, row1: int, col1: int, band: int = 1):
    """One band over rows row0:row1, cols col0:col1 (end exclusive): (arr, transform, nodata).

    Cells outside the raster read as nodata (boundless), so a window may hang over an edge.
    """
    w = rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0)
    with rasterio.open(src_path) as src:
        fill = src.nodata if src.nodata is not None else 0
        arr = src.read(band, window=w, boundless=True, fill_value=fill)
        return arr, src.window_transform(w), src.nodata


def flwdir_from_d8(d8: np.ndarray, transform) -> pyflwdir.FlwdirRaster:
    return pyflwdir.from_array(d8, ftype="d8", transform=transform, latlon=False)


def cell_area_km2(transform) -> float:
    """Per-cell area in km2 of a projected grid."""
    return abs(transform.a * transform.e) / 1e6


# ------------------------------------------------------------------------- vectors
def load_lines_near(path, bounds, crs, pad_m: float) -> gpd.GeoDataFrame:
    """Line features of `path` overlapping bounds + pad (bounds in `crs`), reprojected to `crs`.

    The bbox filter runs in the layer's own CRS (pyogrio requires it), so the box is
    projected there first; the CWC network uses an unregistered LCC, which is fine.
    """
    import pyogrio

    layer_crs = pyogrio.read_info(path)["crs"]
    assert layer_crs, f"{path} has no CRS -- cannot reproject"
    minx, miny, maxx, maxy = bounds
    box = shapely.geometry.box(minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m)
    bbox = gpd.GeoSeries([box], crs=crs).to_crs(layer_crs).total_bounds
    return pyogrio.read_dataframe(path, bbox=tuple(bbox)).to_crs(crs).reset_index(drop=True)


# -------------------------------------------------------------------- polygonizing
def polygonal(geom):
    """Polygon parts only: make_valid can return a GeometryCollection with stray lines."""
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    parts = [g for g in getattr(geom, "geoms", []) if g.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.ops.unary_union(parts) if parts else None


def polygonize_mask(mask: np.ndarray, transform):
    """Dissolve a boolean mask to one (multi)polygon; None for an empty mask."""
    if not mask.any():
        return None
    shapes = rasterio.features.shapes(mask.astype("uint8"), mask=mask, transform=transform,
                                      connectivity=8)
    poly = shapely.ops.unary_union([shapely.geometry.shape(g) for g, _ in shapes])
    if not poly.is_valid:
        poly = shapely.make_valid(poly)
    return poly


def polygonize_labels(labels: np.ndarray, transform, crs, id_col: str = "unit_id") -> gpd.GeoDataFrame:
    """One valid (multi)polygon per positive label (old 03_validate.polygonize_partition).

    Dissolving cell shapes by id yields bowtie rings where two same-id cells touch only at a
    corner; make_valid repairs them, keeping polygonal parts only.
    """
    shapes = rasterio.features.shapes(labels.astype("int32"), mask=labels > 0,
                                      transform=transform, connectivity=8)
    records = [{id_col: int(v), "geometry": shapely.geometry.shape(g)} for g, v in shapes]
    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs).dissolve(by=id_col, as_index=False)

    def valid(geom):
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        return polygonal(geom) or geom

    gdf["geometry"] = gdf.geometry.apply(valid)
    return gdf.sort_values(id_col).reset_index(drop=True)
