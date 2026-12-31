"""Part-by-part delineation (parts.py) against the whole-basin run on the synthetic Y-junction basin.

The basin is cut by a straight line at row 80, across both tributaries and across hillslopes, with a
small overlap and a notch gap between the two CWC-like polygons. The parts are re-drawn on the D8
divides, the north part drains into the south one through the two tributary crossings, and the outlet
gauge G-1 has a watershed that spans both parts.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely.geometry
from conftest import CRS, TRANSFORM, N, add_gauges, build_ingestion, make_config

from pyhydro.checks import Gate
from pyhydro.config import load_config
from pyhydro.parts import _find_cycle, tile
from pyhydro.run import run

CUT = 80  # row of the cut between the two sub-basins
IDS = {"mini_id": str, "down_mini_id": str, "terminal_mini_id": str, "station_code": str, "outlet_mini_id": str,
       "upstream_mini_ids": str, "upstream_gauges": str, "shared_outlet_with": str}


def _write_subbasins(root):
    x0, y_top = TRANSFORM * (3, 3)
    x1, y_bot = TRANSFORM * (N - 3, N - 3)
    _, y_cut = TRANSFORM * (0, CUT)
    north = shapely.geometry.box(x0, y_cut - 60, x1, y_top)                         # 2 rows of overlap
    south = shapely.geometry.box(x0, y_bot, x1, y_cut).difference(                 # a notch gap on the east edge
        shapely.geometry.box(x1 - 300, y_cut - 600, x1, y_cut - 300))
    path = root / "subbasins" / "sub.shp"
    path.parent.mkdir()
    gpd.GeoDataFrame({"Basin_Code": ["99", "99", "98"], "Sub_Basin": ["North", "South", "Other basin"]},
                     geometry=[north, south, south], crs=CRS).to_crs(4326).to_file(path)
    return path


@pytest.fixture(scope="module")
def parts_basin(tmp_path_factory):
    base = build_ingestion(tmp_path_factory.mktemp("parts"))
    shp = _write_subbasins(base)
    cfg_whole = load_config(make_config(base, output={"dir": "whole"}))
    whole = run(cfg_whole, "99")
    cfg = load_config(make_config(base, parts={"shapefile": str(shp), "basins": ["99"], "dag_resolution_m": 30,
                                               "dag_min_uparea_km2": 0.5, "min_fragment_km2": 1.0}))
    return whole, run(cfg, "99")


def _gauges(root):
    return pd.read_csv(root / "gauges" / "gauges.csv", dtype=IDS).set_index("station_code")


def test_layout_and_checks(parts_basin):
    whole, root = parts_basin
    for sub in ("attributes", "gauges/attributes"):
        assert {p.name for p in (root / sub).iterdir()} == {p.name for p in (whole / sub).iterdir()}
    assert {p.name for p in (root / "gauges" / "forcings").iterdir()} == {"G-1.csv", "G-2.csv", "G-4.csv"}
    checks = pd.read_csv(root / "checks.csv")
    assert not (checks["status"] == "FAIL").any(), checks[checks["status"] == "FAIL"]
    assert (checks.loc[checks["check"] == "gauge_area_equals_uparea", "status"] == "PASS").all()
    assert (checks.loc[checks["check"] == "part_outflow_routed", "status"] == "PASS").all()
    layers = set(gpd.list_layers(root / "basin.gpkg")["name"])
    assert {"boundary", "parts", "mini_catchments", "streams", "outlets", "gauges", "gauge_watersheds"} <= layers


def test_gauge_watershed_spans_parts(parts_basin):
    whole, root = parts_basin
    g, gw = _gauges(root), _gauges(whole)
    assert set(g.index[g["status"] == "ok"]) == {"G-1", "G 2", "G-4"} and g.loc["G-3", "status"] == "outside_basin"
    for code in ("G-1", "G 2", "G-4"):
        assert g.loc[code, "area_km2"] == pytest.approx(gw.loc[code, "area_km2"], rel=1e-3), code
    assert {"G 2", "G-4"} <= set(g.loc["G-1", "upstream_gauges"].split(";"))
    topo = pd.read_csv(root / "attributes" / "topo.csv", dtype=IDS).set_index("mini_id")
    minis = g.loc["G-1", "upstream_mini_ids"].split(";")
    assert topo.loc[minis, "area_km2"].sum() == pytest.approx(g.loc["G-1", "area_km2"])
    assert topo.loc[g.loc["G-1", "outlet_mini_id"], "uparea_km2"] == pytest.approx(g.loc["G-1", "area_km2"], rel=1e-3)


def test_gauge_attributes_equal_whole_run(parts_basin):
    """G-1 is computed from the cells of both parts: the same zonal statistics as the whole-basin run."""
    whole, root = parts_basin
    for grp, cols in (("topo", ["area_km2", "elev_mean", "elev_median", "elev_min", "elev_max", "slope_mean",
                                "slope_max", "stream_length_km", "longest_flowpath_km", "dist_to_outlet_km"]),
                      ("land", ["trees_frac", "crops_frac", "built_area_frac", "curve_number"]),
                      ("soil", None), ("geol", ["geol_permeability", "geol_porosity", "geol_coverage_frac"]),
                      ("anth", ["n_dams", "total_storage"]), ("clim", ["p_mean", "pet_mean"])):
        a = pd.read_csv(root / "gauges" / "attributes" / f"{grp}.csv", dtype=IDS).set_index("station_code")
        b = pd.read_csv(whole / "gauges" / "attributes" / f"{grp}.csv", dtype=IDS).set_index("station_code")
        cols = cols or [c for c in b.columns if pd.api.types.is_numeric_dtype(b[c])]
        cols = [c for c in cols if c in b.columns]
        for code in ("G-1", "G 2", "G-4"):
            np.testing.assert_allclose(a.loc[code, cols].astype(float), b.loc[code, cols].astype(float),
                                       rtol=1e-4, atol=1e-6, err_msg=f"{grp} {code}")


def test_one_mini_graph_across_parts(parts_basin):
    whole, root = parts_basin
    topo = pd.read_csv(root / "attributes" / "topo.csv", dtype=IDS).set_index("mini_id")
    name = pd.read_csv(root / "attributes" / "name.csv", dtype=IDS).set_index("mini_id")
    ids = set(topo.index)
    assert len(ids) == len(topo) and sorted(p.stem for p in (root / "forcings").iterdir()) == sorted(ids)
    assert topo["down_mini_id"].dropna().isin(ids).all()
    assert name["terminal_mini_id"].nunique() == pd.read_csv(whole / "attributes" / "name.csv", dtype=IDS)[
        "terminal_mini_id"].nunique()
    parts = gpd.read_file(root / "basin.gpkg", layer="parts")
    minis = gpd.read_file(root / "basin.gpkg", layer="mini_catchments")
    north = parts.loc[parts["name"] == "North", "geometry"].iloc[0]
    in_north = minis[minis.representative_point().within(north)]
    assert len(in_north) and (in_north["terminal_mini_id"].isin(set(minis["mini_id"]) - set(in_north["mini_id"]))).all()
    whole_topo = pd.read_csv(whole / "attributes" / "topo.csv")
    assert topo["area_km2"].sum() == pytest.approx(whole_topo["area_km2"].sum(), rel=2e-3)
    assert topo["uparea_km2"].max() == pytest.approx(whole_topo["uparea_km2"].max(), rel=2e-3)


def test_tile_fills_gaps_and_removes_overlaps():
    basin = shapely.geometry.box(0, 0, 10_000, 10_000)
    a = shapely.geometry.box(0, 0, 10_000, 5_200)                                   # overlaps b by 200 m
    b = shapely.geometry.box(0, 5_000, 10_000, 10_000).difference(shapely.geometry.box(9_000, 6_000, 10_000, 7_000))
    out = tile([1, 2], ["A", "B"], [a, b], basin, CRS, 0.01, Gate("t"), "t")
    assert out.geometry.union_all().symmetric_difference(basin).area < 1.0
    assert out.geometry.iloc[0].intersection(out.geometry.iloc[1]).area < 1.0
    assert out.loc[2, "geometry"].area == pytest.approx(basin.area - out.loc[1, "geometry"].area)


def test_find_cycle():
    assert _find_cycle({(1, 2): 1, (2, 3): 1}) is None
    assert set(_find_cycle({(1, 2): 1, (2, 3): 1, (3, 1): 1})) == {1, 2, 3}


def test_part_without_gauges(tmp_path):
    """A part holding no gauge (most of the Ganga's) still drains into the next one."""
    base = build_ingestion(tmp_path)
    st = base / "data_ingestion" / "data" / "basins" / "99_test_river" / "streamflow" / "stations.csv"
    df = pd.read_csv(st, dtype={"station_code": str})
    df[~df["station_code"].isin(["G 2", "G-4"])].to_csv(st, index=False)
    cfg = load_config(make_config(base, parts={"shapefile": str(_write_subbasins(base)), "basins": ["99"],
                                               "dag_resolution_m": 30, "dag_min_uparea_km2": 0.5,
                                               "min_fragment_km2": 1.0}))
    root = run(cfg, "99")
    g = _gauges(root)
    assert g.loc["G-1", "status"] == "ok" and g.loc["G-1", "area_km2"] == pytest.approx(24.3567, rel=1e-4)
    assert not (pd.read_csv(root / "checks.csv")["status"] == "FAIL").any()


def test_small_gauges_and_enclosed_flag_equal_the_whole_run(tmp_path):
    base = build_ingestion(tmp_path)
    small = {"min_gauge_area_km2": 15.0}
    whole = run(load_config(make_config(base, output={"dir": "whole"}, snapping=small)), "99")
    root = run(load_config(make_config(base, snapping=small, parts={
        "shapefile": str(_write_subbasins(base)), "basins": ["99"], "dag_resolution_m": 30, "dag_min_uparea_km2": 0.5,
        "min_fragment_km2": 1.0})), "99")
    a, b = _gauges(whole), _gauges(root)
    assert a["status"].to_dict() == b["status"].to_dict()
    assert a.loc["G-4", "status"] == a.loc["G 2", "status"] == "unconfirmed_small"
    flows = [pd.read_csv(p / "gauges" / "streamflow.csv") for p in (whole, root)]
    assert set(flows[0].columns) == set(flows[1].columns) >= {"G-1", "G-4"}
    pd.testing.assert_frame_equal(flows[0], flows[1][flows[0].columns])
    for p in (whole, root):
        assert "enclosed_by" in gpd.read_file(p / "basin.gpkg", layer="mini_catchments").columns
        assert not (pd.read_csv(p / "checks.csv")["status"] == "FAIL").any()


def test_extra_stations(tmp_path):
    """Hand-listed gauges join the ingestion list for the configured basins (coordinates only)."""
    from conftest import cell_lonlat

    from pyhydro import gauges
    from pyhydro.ingestion import BasinInputs

    base = build_ingestion(tmp_path)
    lon, lat = cell_lonlat(100, 100)
    pd.DataFrame({"station_code": ["X-9", "G-1", "Y-1"], "station_name": ["New", "Dup", "Elsewhere"],
                  "latitude": [lat, lat, 20.0], "longitude": [lon, lon, 80.0],
                  "basin_file": ["Test_river", "Test_river", "Other"]}).to_csv(base / "extra.csv", index=False)
    cfg = load_config(make_config(base, extra_stations={"file": "extra.csv", "basins": ["99"]}))
    st = gauges.load_stations(BasinInputs.load(cfg.ingestion, "99"), None, cfg.extra_stations)
    assert st["station_code"].tolist() == ["G-1", "G 2", "G-4", "G-3", "X-9"]
    assert st.loc[st["station_code"] == "G-1", "name"].item() == "Outlet"  # the ingestion row wins
    cfg.extra_stations.basins = ["01"]
    assert len(gauges.load_stations(BasinInputs.load(cfg.ingestion, "99"), None, cfg.extra_stations)) == 4


def test_shared_outlet_across_parts_and_borders_independent_of_the_mini_minimum(parts_basin, tmp_path):
    """G-5 shares the outlet of G-1, whose watershed spans both parts. A mini minimum above the size of the north
    part (13 km2) must not move the part borders: only parts.min_fragment_km2 cleans them. The final-outlet limit
    stays low: an exit below it would lose its mini and its inflow into the south part."""
    _, before = parts_basin
    base = build_ingestion(tmp_path)
    add_gauges(base, ("G-5", "Outlet, second gauge", 190, 101))
    cfg = load_config(make_config(base, partition={"min_unit_area_km2": 15.0, "min_outlet_area_km2": 1.0}, parts={
        "shapefile": str(_write_subbasins(base)), "basins": ["99"], "dag_resolution_m": 30, "dag_min_uparea_km2": 0.5,
        "min_fragment_km2": 1.0}))
    root = run(cfg, "99")
    old, new = (gpd.read_file(p / "basin.gpkg", layer="parts").set_index("name").geometry for p in (before, root))
    assert set(old.index) == set(new.index) == {"North", "South"}
    assert all(old[k].symmetric_difference(new[k]).area < 1.0 for k in old.index)
    g = _gauges(root)
    assert g.loc["G-1", "outlet_mini_id"] == g.loc["G-5", "outlet_mini_id"]
    assert g.loc["G-1", "shared_outlet_with"] == "G-5" and g.loc["G-5", "shared_outlet_with"] == "G-1"
    layer = gpd.read_file(root / "basin.gpkg", layer="gauges").set_index("station_code")
    for code in ("G-1", "G-5"):
        assert g.loc[code, "upstream_gauges"] == "G 2;G-4"
        local = g.loc[code, "area_km2"] - g.loc["G 2", "area_km2"] - g.loc["G-4", "area_km2"]
        assert g.loc[code, "local_area_km2"] == pytest.approx(local)
        assert layer.loc[code, "local_area_km2"] == pytest.approx(local)
    q = pd.read_csv(root / "gauges" / "streamflow.csv")
    assert {"G-1", "G-5"} <= set(q.columns)
    assert not (pd.read_csv(root / "checks.csv")["status"] == "FAIL").any()
