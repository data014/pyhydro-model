"""DEM conditioning, D8 flow direction, slope and upstream area.

Same calls and parameters as gauge_pipeline/terrain/condition.py and
scripts/stage1_gauge_delineation/01_condition_dem.py: optional stream burn, then
priority-flood fill with D8 (Wang & Liu 2006, doi:10.1080/13658810500433453) via
pyflwdir (Eilander et al. 2021, doi:10.5194/hess-25-5287-2021).
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pyflwdir
from rasterio.features import rasterize

# pyflwdir D8 codes (1=E, 2=SE, 4=S, 8=SW, 16=W, 32=NW, 64=N, 128=NE) on a clockwise
# from north compass: 1=N, 2=NE, 3=E, 4=SE, 5=S, 6=SW, 7=W, 8=NW.
D8_TO_COMPASS = {64: 1, 128: 2, 1: 3, 2: 4, 4: 5, 8: 6, 16: 7, 32: 8}
COMPASS_LABELS = {1: "N", 2: "NE", 3: "E", 4: "SE", 5: "S", 6: "SW", 7: "W", 8: "NW"}


@dataclass
class Conditioned:
    dem: np.ndarray  # conditioned DEM, nodata outside the valid area
    d8: np.ndarray  # uint8 D8 codes, 247 = nodata
    slope_deg: np.ndarray | None  # float32, nodata outside; None unless requested
    uparea_km2: np.ndarray  # float32
    flw: pyflwdir.FlwdirRaster | None = None  # the D8 network, reused by the caller


def burn_mask(lines: gpd.GeoDataFrame, shape, transform) -> np.ndarray:
    return rasterize([(g, 1) for g in lines.geometry], out_shape=shape, transform=transform,
                     fill=0, all_touched=True, dtype="uint8") == 1


def condition(dem: np.ndarray, transform, nodata: float, fill_max_depth: float = -1.0,
              burn: np.ndarray | None = None, burn_depth_m: float = 10.0, with_slope: bool = True) -> Conditioned:
    """Fill + D8 + upstream area (+ slope) of one DEM array (nodata = `nodata`)."""
    valid = dem != nodata
    elevtn = np.where(valid, dem, nodata).astype("float32")
    if burn is not None:
        elevtn[burn & valid] -= burn_depth_m

    filled, d8 = pyflwdir.dem.fill_depressions(
        elevtn, outlets="edge", nodata=nodata, max_depth=fill_max_depth, connectivity=8)
    del elevtn
    slope_deg = slope_degrees(filled, transform, nodata, valid) if with_slope else None
    filled_out = np.where(valid, filled, nodata).astype("float32")
    del filled
    flw = pyflwdir.from_array(d8, ftype="d8", transform=transform, latlon=False)
    uparea = flw.upstream_area(unit="km2").astype("float32")
    return Conditioned(filled_out, d8, slope_deg, uparea, flw)


def slope_degrees(dem: np.ndarray, transform, nodata: float, valid: np.ndarray | None = None) -> np.ndarray:
    """Terrain slope in degrees (pyflwdir finite differences); nodata outside `valid`."""
    valid = dem != nodata if valid is None else valid
    slope = pyflwdir.dem.slope(dem, nodata=nodata, transform=transform, latlon=False)
    out = np.degrees(np.arctan(slope)).astype("float32")
    out[~valid] = nodata
    return out


def n_pits_inside(flw: pyflwdir.FlwdirRaster, valid: np.ndarray) -> int:
    """Pits that are not on the edge of the valid area (should be 0 after a fill)."""
    from scipy.ndimage import binary_erosion

    interior = binary_erosion(valid, structure=np.ones((3, 3), bool), border_value=0)
    return int(interior.ravel()[flw.idxs_pit].sum())
