"""Mainstem-then-nearest rule, radius widening, shared outlets, confluence warning and rejections on tiny grids."""

from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely.geometry
from affine import Affine
from pyproj import Transformer

from pyhydro.checks import Gate
from pyhydro.config import SnappingConfig
from pyhydro.gauges import add_local_area, share_outlets, snap_stations
from pyhydro.snapping import snap_gauges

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


def test_two_gauges_on_one_cell_are_both_snapped():
    x, y = T * (52.5, 20.5)
    rep = snap_gauges(_gauges((x, y), (x + 5, y)), None, _grid(), T, SnappingConfig(radius_m=100), 1.0)
    assert (rep["status"] == "snapped").all() and rep["outlet_idx"].nunique() == 1


def _snap(*rows):
    """(code, river, cell, x, upstream area): cells of one west-east line, 100 m apart."""
    d = pd.DataFrame(rows, columns=["station_code", "river", "outlet_idx", "outlet_x", "dem_uparea_km2"])
    return d.assign(name=d["station_code"], status="ok", outlet_y=0.0, snapped_lon=d["outlet_x"], snapped_lat=0.0,
                    report_x=d["outlet_x"], report_y=30.0, snap_dist_m=30.0)


def _share(snap, ds, **scfg):
    gate = Gate("t")
    out = share_outlets(snap, SimpleNamespace(idxs_ds=np.array(ds)), SimpleNamespace(snapping=SnappingConfig(**scfg)),
                        gate).set_index("station_code")
    return out, gate.frame()


LINE = list(range(1, 60)) + [59]  # cell i drains to i + 1; 59 is the pit


def test_close_gauges_take_the_most_downstream_cell():
    out, checks = _share(_snap(("up", "Tapi", 10, 1000.0, 995.0), ("down", "Tapi River", 14, 1400.0, 1000.0)), LINE)
    assert (out["outlet_idx"] == 14).all() and (out["dem_uparea_km2"] == 1000.0).all()
    assert out.loc["up", "shared_outlet_with"] == "down" and out.loc["down", "shared_outlet_with"] == "up"
    assert out.loc["up", "snap_dist_m"] == np.hypot(400, 30) and out.loc["down", "snap_dist_m"] == 30.0
    assert checks.loc[checks["check"] == "gauges_share_outlet", "status"].tolist() == ["PASS"]


def test_not_shared_when_far_or_different_in_area_or_switched_off():
    far = _snap(("a", "", 10, 1000.0, 999.0), ("b", "", 26, 2600.0, 1000.0))
    area = _snap(("a", "", 10, 1000.0, 980.0), ("b", "", 14, 1400.0, 1000.0))
    near = _snap(("a", "", 10, 1000.0, 999.0), ("b", "", 14, 1400.0, 1000.0))
    for snap, scfg in ((far, {}), (area, {}), (near, {"share_outlet_m": 0.0})):
        out, _ = _share(snap, LINE, **scfg)
        assert out["outlet_idx"].tolist() == [10, snap["outlet_idx"].iloc[1]]
        assert (out["shared_outlet_with"] == "").all()
    same = _snap(("a", "", 10, 1000.0, 999.0), ("b", "", 10, 1000.0, 999.0))  # the same cell: always
    assert _share(same, LINE, share_outlet_m=0.0)[0].loc["a", "shared_outlet_with"] == "b"


def test_parallel_streams_do_not_share():
    ds = LINE.copy()
    ds[10] = 10  # another stream, ending in its own pit
    out, _ = _share(_snap(("a", "", 10, 1000.0, 999.0), ("b", "", 14, 1400.0, 1000.0)), ds)
    assert (out["shared_outlet_with"] == "").all()


def test_a_group_does_not_grow_along_a_river():
    snap = _snap(("a", "", 10, 0.0, 998.0), ("b", "", 20, 1000.0, 999.0), ("c", "", 30, 2000.0, 1000.0))
    out, _ = _share(snap, LINE)
    assert out.loc["b", "shared_outlet_with"] == "c" and out.loc["a", "shared_outlet_with"] == ""
    assert out["outlet_idx"].tolist() == [10, 30, 30]


def test_equal_areas_still_give_the_downstream_cell():
    out, _ = _share(_snap(("up", "", 10, 1000.0, 2.4e5), ("down", "", 11, 1100.0, 2.4e5)), LINE)
    assert (out["outlet_idx"] == 11).all()


def test_shared_outlet_with_different_rivers_warns():
    _, checks = _share(_snap(("H", "Yamuna", 10, 1000.0, 999.0), ("S", "Betwa", 11, 1100.0, 1000.0)), LINE)
    assert checks.loc[checks["check"] == "gauges_share_outlet", "status"].tolist() == ["WARN"]


def test_local_area_counts_a_shared_outlet_once():
    g = pd.DataFrame({"station_code": ["D", "U1", "U2", "T", "X"], "status": ["ok"] * 4 + ["outside_basin"],
                      "area_km2": [100.0, 60.0, 60.0, 10.0, np.nan], "outlet_mini_id": ["1", "2", "2", "3", None],
                      "upstream_gauges": ["T;U1;U2", "T", "T", "", None]})
    out = add_local_area(g).set_index("station_code")["local_area_km2"]
    assert out[["D", "U1", "U2", "T"]].tolist() == [40.0, 50.0, 50.0, 10.0] and np.isnan(out["X"])


def test_confluence_warning_only_beside_a_larger_river():
    crs, t = "EPSG:32643", Affine(10.0, 0, 500_000.0, 0, -10.0, 1_700_000.0)
    to_ll = Transformer.from_crs(crs, 4326, always_xy=True)
    (x1, y1), (x2, y2) = t * (47.5, 40.5), t * (50.5, 80.5)
    lon, lat = to_ll.transform([x1, x2], [y1, y2])
    st = pd.DataFrame({"station_code": ["trib", "main"], "name": ["", ""], "river": ["", ""], "lon": lon, "lat": lat})
    cfg = SimpleNamespace(river_network=None, snap_min_uparea_km2=1.0,
                          snapping=SnappingConfig(radius_m=100, mainstem_uparea_frac=0.001))
    gate = Gate("t")
    out = snap_stations(st, shapely.geometry.box(*t * (0, 100), *t * (100, 0)), crs, _grid(), t, cfg, gate)
    c = gate.frame().query("check == 'gauge_near_confluence'")
    assert c["status"].tolist() == ["WARN", "PASS"] and "trib" in c["detail"].iloc[0]
    assert out["status"].tolist() == ["unconfirmed_small", "ok"]  # 2 and 1000 km2
    st["confirmed"] = True
    out = snap_stations(st, shapely.geometry.box(*t * (0, 100), *t * (100, 0)), crs, _grid(), t, cfg, Gate("t"))
    assert out["status"].tolist() == ["ok", "ok"]


def test_river_corridor_restricts_candidates():
    line = shapely.geometry.LineString([T * (50.5, 0), T * (50.5, 100)])
    rivers = gpd.GeoDataFrame({"UID_River": [1], "rivname": ["main"]}, geometry=[line])
    x, y = T * (47.5, 40.5)
    rep = snap_gauges(_gauges((x, y)), rivers, _grid(), T, SnappingConfig(river_corridor_m=15), 1.0)
    assert rep.iloc[0]["matched_river_name"] == "main" and int(rep.iloc[0]["outlet_col"]) == 50
