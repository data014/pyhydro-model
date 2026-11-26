"""`pyhydro run` on the synthetic data_ingestion tree: layout, gauges as mini outlets, QA, rasters."""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from conftest import build_ingestion, cell_lonlat, make_config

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
