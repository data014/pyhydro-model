"""Mainstem-then-nearest rule, radius widening, duplicates and rejections on tiny grids."""

import geopandas as gpd
import numpy as np
import shapely.geometry
from affine import Affine

from pyhydro.config import SnappingConfig
from pyhydro.snapping import resolve_duplicates, snap_gauges

T = Affine(10.0, 0, 0, 0, -10.0, 1000.0)


def _grid():
    up = np.zeros((100, 100), dtype="float32")
    up[:, 50] = 1000.0            # main river, column 50
    up[40, 45:50] = 2.0           # small tributary joining from the west
    return up


def _gauges(*xy):
    return gpd.GeoDataFrame({"gauge_id": range(1, len(xy) + 1), "station_code": [f"G{i}" for i in range(len(xy))]},
                            geometry=[shapely.geometry.Point(x, y) for x, y in xy])


def test_prefers_mainstem_over_the_nearer_tributary():
    x, y = T * (47.5, 40.5)  # on the tributary; the mainstem is 25 m east
    rep = snap_gauges(_gauges((x, y)), None, _grid(), T, SnappingConfig(radius_m=100, radius_max_m=200), 1.0)
    r = rep.iloc[0]
    assert r["status"] == "snapped" and int(r["outlet_col"]) == 50 and r["dem_uparea_km2"] == 1000.0


def test_radius_widens_once_then_rejects():
    x, y = T * (20.5, 20.5)  # 300 m from the river
    assert snap_gauges(_gauges((x, y)), None, _grid(), T, SnappingConfig(radius_m=100, radius_max_m=400),
                       1.0).iloc[0]["status"] == "snapped"
    rep = snap_gauges(_gauges((x, y)), None, _grid(), T, SnappingConfig(radius_m=100, radius_max_m=200), 1.0)
    assert rep.iloc[0]["reject_reason"] == "no_stream_within_radius"


def test_outside_the_grid_is_rejected():
    rep = snap_gauges(_gauges((-500, -500)), None, _grid(), T, SnappingConfig(), 1.0)
    assert rep.iloc[0]["reject_reason"] == "outside_dem_bbox"


def test_duplicate_cell_keeps_the_closer_gauge():
    recs = [{"status": "snapped", "outlet_idx": 5, "snap_dist_m": 50.0},
            {"status": "snapped", "outlet_idx": 5, "snap_dist_m": 20.0}]
    assert resolve_duplicates(recs) == 1
    assert recs[0]["status"] == "rejected" and recs[1]["status"] == "snapped"


def test_river_corridor_restricts_candidates():
    line = shapely.geometry.LineString([T * (50.5, 0), T * (50.5, 100)])
    rivers = gpd.GeoDataFrame({"UID_River": [1], "rivname": ["main"]}, geometry=[line])
    x, y = T * (47.5, 40.5)
    rep = snap_gauges(_gauges((x, y)), rivers, _grid(), T, SnappingConfig(river_corridor_m=15), 1.0)
    assert rep.iloc[0]["matched_river_name"] == "main" and int(rep.iloc[0]["outlet_col"]) == 50
