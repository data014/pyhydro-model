"""`pyhydro run` on the synthetic data_ingestion tree: layout, gauges as mini outlets, QA, rasters."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from conftest import add_gauges, build_ingestion, cell_lonlat, make_config

from pyhydro.config import load_config
from pyhydro.run import run

MINI_GROUPS = ["anth", "clim", "geol", "land", "name", "soil", "topo"]
GAUGE_GROUPS = MINI_GROUPS + ["hydro"]


def _gauges(root):
    ids = {"station_code": str, "outlet_mini_id": str, "upstream_mini_ids": str, "upstream_gauges": str}
    return pd.read_csv(root / "gauges" / "gauges.csv", dtype=ids).set_index("station_code")


def test_layout(synthetic_basin):
    _, root = synthetic_basin
    assert root.name == "99_test_river"
    assert {p.name for p in root.iterdir()} == {"attributes", "forcings", "gauges", "rasters", "basin.gpkg",
                                                "checks.csv", "run.json"}
    assert {p.stem for p in (root / "attributes").iterdir()} == set(MINI_GROUPS)
    assert {p.stem for p in (root / "gauges" / "attributes").iterdir()} == set(GAUGE_GROUPS)
    assert set(gpd.list_layers(root / "basin.gpkg")["name"]) == {
        "boundary", "mini_catchments", "streams", "outlets", "gauges", "gauge_watersheds"}
    assert not (pd.read_csv(root / "checks.csv")["status"] == "FAIL").any()


def test_one_row_per_mini_and_one_forcing_file(synthetic_basin):
    _, root = synthetic_basin
    name = pd.read_csv(root / "attributes" / "name.csv", dtype=str)
    ids = name["mini_id"].tolist()
    assert all(i.startswith("99") and len(i) == 7 for i in ids) and ids[0] == "9900001"
    for g in MINI_GROUPS:
        df = pd.read_csv(root / "attributes" / f"{g}.csv", dtype={"mini_id": str})
        assert df["mini_id"].tolist() == ids, g
    assert sorted(p.stem for p in (root / "forcings").iterdir()) == sorted(ids)
    topo = pd.read_csv(root / "attributes" / "topo.csv", dtype={"mini_id": str, "down_mini_id": str})
    assert (topo["down_mini_id"].dropna().isin(ids)).all()
    land = pd.read_csv(root / "attributes" / "land.csv")
    groups = ["trees_frac", "crops_frac", "built_area_frac", "range_frac", "bare_frac", "water_frac", "snow_frac"]
    assert list(land.columns) == ["mini_id"] + groups + ["dom_land_cover", "dom_land_cover_frac", "curve_number"]
    assert np.allclose(land[groups].sum(axis=1), 1.0)
    assert np.allclose(land[["trees_frac", "crops_frac", "built_area_frac"]].sum(axis=1), 1.0)
    assert land["curve_number"].between(30, 98).all()
    anth = pd.read_csv(root / "attributes" / "anth.csv")
    assert not [c for c in anth.columns if c.startswith(("urban_frac", "crops_frac"))]  # ESA only, no decadal LULC
    assert anth["n_dams"].sum() == 1
    geol = pd.read_csv(root / "attributes" / "geol.csv")
    fracs = ["geol_crystalline_frac", "geol_volcanic_frac", "carb_rocks_frac", "geol_siliciclastic_frac",
             "geol_unconsolidated_frac"]
    assert list(geol.columns) == ["mini_id", "geol_permeability", "geol_porosity"] + fracs + [
        "geol_class_1st", "geol_class_1st_frac", "geol_class_2nd", "geol_class_2nd_frac", "geol_coverage_frac"]
    assert np.allclose(geol[fracs].sum(axis=1), geol["geol_coverage_frac"])
    has = geol["geol_coverage_frac"] > 0
    assert geol.loc[has, ["geol_permeability", "geol_porosity"]].notna().all().all()
    assert geol["geol_permeability"].between(-14.1001, -10.5199).all()     # no log k = 0 from the no-data polygon
    assert set(geol["geol_class_1st"].dropna()) <= {"crystalline", "unconsolidated"}


def test_gauges_are_mini_outlets(synthetic_basin):
    _, root = synthetic_basin
    g = _gauges(root)
    ok = g[g["status"] == "ok"]
    assert set(ok.index) == {"G-1", "G 2", "G-4"} and g.loc["G-3", "status"] == "outside_basin"
    topo = pd.read_csv(root / "attributes" / "topo.csv", dtype={"mini_id": str}).set_index("mini_id")
    name = pd.read_csv(root / "attributes" / "name.csv", dtype=str).set_index("mini_id")
    for code, r in ok.iterrows():
        minis = r["upstream_mini_ids"].split(";")
        assert name.loc[r["outlet_mini_id"], "gauge_station_code"] == code
        assert np.isclose(topo.loc[minis, "area_km2"].sum(), r["area_km2"])
        assert np.isclose(topo.loc[r["outlet_mini_id"], "uparea_km2"], r["area_km2"], rtol=1e-3)
    assert "G 2" in ok.loc["G-1", "upstream_gauges"] and "G-4" in ok.loc["G-1", "upstream_gauges"]
    checks = pd.read_csv(root / "checks.csv")
    assert (checks.loc[checks["check"] == "gauge_area_equals_uparea", "status"] == "PASS").all()


def test_gauge_files(synthetic_basin):
    _, root = synthetic_basin
    ok = _gauges(root).query("status == 'ok'")
    for gname in GAUGE_GROUPS:
        df = pd.read_csv(root / "gauges" / "attributes" / f"{gname}.csv", dtype={"station_code": str})
        assert sorted(df["station_code"]) == sorted(ok.index), gname
    assert {p.name for p in (root / "gauges" / "forcings").iterdir()} == {"G-1.csv", "G-2.csv", "G-4.csv"}
    q = pd.read_csv(root / "gauges" / "streamflow.csv")
    assert list(q.columns) == ["year", "month", "day", "G-1", "G-4"]
    assert q.loc[[5, 6], "G-1"].isna().all()  # sentinel and negative flagged
    # the lumped forcing is the area-weighted mean of its minis' forcing (uniform grid here: equal)
    topo = pd.read_csv(root / "attributes" / "topo.csv", dtype={"mini_id": str}).set_index("mini_id")
    minis = ok.loc["G-1", "upstream_mini_ids"].split(";")
    w = topo.loc[minis, "area_km2"] / topo.loc[minis, "area_km2"].sum()
    mean = sum(w[m] * pd.read_csv(root / "forcings" / f"{m}.csv")["prcp(mm/day)"] for m in minis)
    lumped = pd.read_csv(root / "gauges" / "forcings" / "G-1.csv")["prcp(mm/day)"]
    assert np.allclose(mean, lumped, atol=2e-3)


def test_suspect_gauge_is_flagged(synthetic_basin):
    _, root = synthetic_basin
    g = _gauges(root)
    assert bool(g.loc["G-4", "suspect"]) and g.loc["G-4", "runoff_ratio"] > 1.5
    assert not bool(g.loc["G-1", "suspect"])
    checks = pd.read_csv(root / "checks.csv")
    warn = checks[(checks["check"] == "runoff_ratio_plausible") & (checks["status"] == "WARN")]
    assert warn["detail"].str.contains("G-4").any()


def test_rasters_kept_on_one_grid(synthetic_basin):
    _, root = synthetic_basin
    grids = set()
    for p in (root / "rasters").iterdir():
        with rasterio.open(p) as src:
            grids.add((src.crs.to_wkt(), tuple(src.transform)[:6], src.shape))
    assert len(grids) == 1


def test_override_and_no_rasters(tmp_path):
    base = build_ingestion(tmp_path)
    (base / "configs").mkdir()
    lon, lat = cell_lonlat(60, 135)
    pd.DataFrame([{"station_code": "G-3", "lon": lon, "lat": lat, "note": "moved onto the east tributary"}]).to_csv(
        base / "configs" / "gauge_overrides.csv", index=False)
    cfg = load_config(make_config(base))
    root = run(cfg, "99")
    assert not (root / "rasters").exists()
    g = _gauges(root)
    assert g.loc["G-3", "status"] == "ok" and bool(g.loc["G-3", "overridden"])


def _check_rows(root, check):
    c = pd.read_csv(root / "checks.csv")
    return c[c["check"] == check]


def test_gauges_on_one_cell_share_a_mini(tmp_path):
    base = build_ingestion(tmp_path)
    add_gauges(base, ("G-5", "Outlet, second gauge", 190, 101))
    root = run(load_config(make_config(base)), "99")
    g = _gauges(root)
    assert g.loc["G-1", "status"] == g.loc["G-5", "status"] == "ok"
    assert g.loc["G-1", "outlet_mini_id"] == g.loc["G-5", "outlet_mini_id"]
    assert g.loc["G-1", "shared_outlet_with"] == "G-5" and g.loc["G-5", "shared_outlet_with"] == "G-1"
    for code in ("G-1", "G-5"):  # nested gauges, never the one sharing the outlet
        assert g.loc[code, "upstream_gauges"] == "G 2;G-4"
        assert g.loc[code, "local_area_km2"] == pytest.approx(
            g.loc[code, "area_km2"] - g.loc["G 2", "area_km2"] - g.loc["G-4", "area_km2"])
        assert (root / "gauges" / "forcings" / f"{code}.csv").exists()
    assert g.loc["G 2", "local_area_km2"] == pytest.approx(g.loc["G 2", "area_km2"])
    name = pd.read_csv(root / "attributes" / "name.csv", dtype=str)
    assert (name["gauge_station_code"] == "G-1;G-5").sum() == 1
    q = pd.read_csv(root / "gauges" / "streamflow.csv")
    assert q["G-5"].eq(0.05).all() and not q["G-1"].equals(q["G-5"])
    assert not (pd.read_csv(root / "checks.csv")["status"] == "FAIL").any()


def test_close_gauges_share_only_on_one_stream(tmp_path):
    """G-5, 300 m above G-1 on the main stem, shares its outlet. W and E, 360 m apart with equal areas on the two
    tributaries, do not."""
    base = build_ingestion(tmp_path)
    add_gauges(base, ("G-5", "Above the outlet", 180, 100), ("W", "West arm", 110, 94), ("E", "East arm", 110, 106))
    root = run(load_config(make_config(base, snapping={"radius_m": 90, "share_outlet_area_frac": 0.15})), "99")
    g = _gauges(root)
    assert g.loc["G-5", "shared_outlet_with"] == "G-1"
    assert g.loc["G-5", "outlet_mini_id"] == g.loc["G-1", "outlet_mini_id"]
    assert g.loc["G-5", "area_km2"] == g.loc["G-1", "area_km2"]
    assert g.loc["G-5", "snap_dist_m"] > 250
    assert g.loc["W", "area_km2"] == pytest.approx(g.loc["E", "area_km2"], rel=0.1)
    assert g.loc[["W", "E"], "shared_outlet_with"].isna().all()
    assert g.loc["W", "outlet_mini_id"] != g.loc["E", "outlet_mini_id"]


def test_small_gauge_mini_is_kept_and_counted(tmp_path):
    base = build_ingestion(tmp_path)
    add_gauges(base, ("G-5", "Two rows above the outlet", 188, 100))
    cfg = load_config(make_config(base, snapping={"radius_m": 60, "share_outlet_m": 0}))
    root = run(cfg, "99")
    g = _gauges(root)
    topo = pd.read_csv(root / "attributes" / "topo.csv", dtype={"mini_id": str}).set_index("mini_id")
    assert topo.loc[g.loc["G-1", "outlet_mini_id"], "area_km2"] < cfg.partition.min_unit_area_km2
    c = _check_rows(root, "mini_min_area")
    assert c["status"].tolist() == ["PASS"] and "1 at a gauge" in c["detail"].iloc[0]


def test_unconfirmed_small_gauge_keeps_row_and_flow_but_no_mini(tmp_path):
    """Below snapping.min_gauge_area_km2 a gauge gets no mini until gauge_overrides confirms it."""
    base = build_ingestion(tmp_path)
    (base / "configs").mkdir()
    cfg = load_config(make_config(base, snapping={"min_gauge_area_km2": 15.0}))
    g = _gauges(run(cfg, "99"))
    root = cfg.output.dir / "99_test_river"
    assert g["status"].to_dict() == {"G-1": "ok", "G 2": "unconfirmed_small", "G-4": "unconfirmed_small",
                                     "G-3": "outside_basin"}
    assert g.loc["G-4", "dem_uparea_km2"] < 15 and np.isnan(g.loc["G-4", "area_km2"])
    assert np.isnan(g.loc["G-1", "upstream_gauges"]) and g.loc["G-1", "local_area_km2"] == g.loc["G-1", "area_km2"]
    codes = pd.read_csv(root / "attributes" / "name.csv", dtype=str)["gauge_station_code"].dropna()
    assert codes.tolist() == ["G-1"]
    q = pd.read_csv(root / "gauges" / "streamflow.csv")
    assert q["G-4"].eq(2.0).all()  # the raw flow, not judged against the wrong area
    warn = _check_rows(root, "gauge_snapped").query("status == 'WARN'")["detail"]
    assert warn.str.contains("unconfirmed_small").sum() == 2

    pd.DataFrame([{"station_code": "G-4", "lon": None, "lat": None, "note": "seen", "confirmed": "yes"}]).to_csv(
        base / "configs" / "gauge_overrides.csv", index=False)
    g = _gauges(run(cfg, "99"))
    assert g.loc["G-4", "status"] == "ok" and not g.loc["G-4", "overridden"] and g.loc["G-4", "confirmed"]
    assert g.loc["G 2", "status"] == "unconfirmed_small"


def test_enclosed_mini_is_flagged():
    import shapely.geometry as sg

    from pyhydro.checks import Gate
    from pyhydro.run import flag_enclosed

    pocket = sg.box(0, 4, 3, 6)                                  # 7 of its 10 m of border on "big", 3 on the basin edge
    island = sg.box(5, 5, 7, 7)
    big = sg.box(0, 0, 10, 10).difference(island).difference(pocket)
    polys = pd.Series({"big": big, "island": island, "pocket": pocket, "next": sg.box(10, 0, 20, 10)})
    table = pd.DataFrame({"station_code": ["A", "B", "C"], "outlet_mini_id": ["island", "big", None]})
    gate = Gate("t")
    by, out = flag_enclosed(polys, table, gate)
    assert by == {"island": "big"} and out["enclosed_by"].tolist() == ["big", "", ""]
    assert gate.frame()["status"].tolist() == ["WARN"] and "island" in gate.frame()["detail"].iloc[0]


def test_min_outlet_area(tmp_path, monkeypatch):
    """The final-outlet limit is its own setting; None follows min_unit_area_km2 and 0 stays 0."""
    import pyhydro.run as R
    from pyhydro.basin import terminal_parents

    base = build_ingestion(tmp_path)
    for value, expected in ((None, 1.0), (0.0, 0.0), (0.4, 0.4)):
        cfg = load_config(make_config(base, partition={"min_outlet_area_km2": value}))
        assert cfg.partition_min_outlet_km2 == expected

    seen = []
    monkeypatch.setattr(R, "terminal_parents", lambda flw, up, km2: seen.append(km2) or terminal_parents(flw, up, km2))
    run(cfg, "99")
    assert seen == [0.4]

    class Flw:  # three pits draining 100, 30 and 60 km2
        idxs_pit, shape = np.array([0, 1, 2]), (1, 3)

        def xy(self, idxs):
            return idxs * 1.0, idxs * 0.0

    up = np.array([[100.0, 30.0, 60.0]])
    assert terminal_parents(Flw(), up, 50.0)["outlet_idx"].tolist() == [0, 2]
    assert terminal_parents(Flw(), up, 15.0)["outlet_idx"].tolist() == [0, 2, 1]


def test_check_min_area_warns_about_an_unexplained_small_mini():
    from pyhydro.checks import Gate
    from pyhydro.run import check_min_area

    t = pd.DataFrame({"unit_id": [1, 2, 3, 4], "mini_id": list("abcd"), "area_km2": [90.0, 5.0, 6.0, 7.0],
                      "down_id": [-1, 1, -1, 1]})
    for gauges, status in (({2: ["x"], 4: ["y"]}, "PASS"), ({2: ["x"]}, "WARN")):
        gate = Gate("t")
        check_min_area(t, gauges, 50.0, gate)
        assert gate.rows[0]["status"] == status
