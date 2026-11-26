"""Layer 2. Stream network: mask, Strahler order, vector reaches.

A cell is a stream if its upstream area >= `streams.threshold_km2`. The same mask is used
for snapping, partitioning, HAND and drainage density, so they all agree on what a
channel is (scripts/common.get_stream_mask_and_order).
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pyflwdir


def stream_mask(uparea_km2: np.ndarray, threshold_km2: float) -> np.ndarray:
    return uparea_km2 >= threshold_km2


def strahler(flw: pyflwdir.FlwdirRaster, mask: np.ndarray) -> np.ndarray:
    return flw.stream_order(type="strahler", mask=mask)


def reaches_gdf(flw: pyflwdir.FlwdirRaster, mask: np.ndarray, uparea_km2: np.ndarray, crs) -> gpd.GeoDataFrame:
    """Vector stream segments (confluence to confluence) with Strahler order, upstream
    area at the downstream end and length (scripts/common.build_streams_gdf)."""
    strord = strahler(flw, mask)
    feats = flw.streams(mask=mask, strord=strord, uparea=uparea_km2)
    cols = ["strahler_order", "uparea_km2", "length_m"]
    if not feats:
        return gpd.GeoDataFrame({c: [] for c in cols}, geometry=[], crs=crs)
    gdf = gpd.GeoDataFrame.from_features(feats, crs=crs)
    gdf = gdf.rename(columns={"strord": "strahler_order", "uparea": "uparea_km2"})
    gdf["length_m"] = gdf.geometry.length
    gdf = gdf[gdf["length_m"] > 0]  # a lone pit cell yields a degenerate segment
    gdf["strahler_order"] = gdf["strahler_order"].astype(int)
    return gdf[cols + ["geometry"]].reset_index(drop=True)


def stream_length_km(flw: pyflwdir.FlwdirRaster, mask: np.ndarray, streams: np.ndarray) -> float:
    """Stream length inside `mask`, summed cell to downstream cell (mini_common)."""
    idxs = np.flatnonzero(streams.ravel() & mask.ravel())
    if not idxs.size:
        return 0.0
    xs, ys = flw.xy(idxs)
    xs_ds, ys_ds = flw.xy(flw.idxs_ds[idxs])
    return float(np.hypot(xs - xs_ds, ys - ys_ds).sum() / 1000.0)
