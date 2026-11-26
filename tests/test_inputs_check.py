"""Source checks on the synthetic data_ingestion tree: clean inputs pass; each defect is named."""

import json

import geopandas as gpd
import pytest
import shapely.geometry
from conftest import build_ingestion, make_config

from pyhydro.config import load_config
from pyhydro.ingestion import BasinInputs
from pyhydro.inputs_check import run_checks


def _run(base, **overrides):
    cfg = load_config(make_config(base, **overrides))
    gate, _ = run_checks(cfg, BasinInputs.load(cfg.ingestion, "99"))
    rows = gate.frame()
    return set(rows.loc[rows["status"] == "FAIL", "check"]), set(rows.loc[rows["status"] == "WARN", "check"])


def test_clean_inputs_pass(tmp_path):
    fails, warns = _run(build_ingestion(tmp_path))
    assert fails == set() and not {"grand_dams", "glhymps"} & warns


def test_missing_glhymps_only_warns(tmp_path):
    fails, warns = _run(build_ingestion(tmp_path, with_glhymps=False))
    assert fails == set() and "glhymps" in warns


def test_missing_imd_year_fails(tmp_path):
    fails, _ = _run(build_ingestion(tmp_path, drop_grd_year=2000))
    assert "forcing_files_rain" in fails


def test_lulc_class_outside_the_legend_warns(tmp_path):
    _, warns = _run(build_ingestion(tmp_path, lulc_extra_class=42))
    assert "classes_lulc" in warns


def test_ingestion_failure_is_carried_over(tmp_path):
    base = build_ingestion(tmp_path)
    path = base / "data_ingestion" / "data" / "metadata" / "validation_report.json"
    json.dump({"checks": [{"check": "coverage", "target": "data/basins/99_test_river/dem/srtm_gl1_30m.tif",
                           "status": "fail", "detail": "valid_fraction=0.5"}]}, open(path, "w"))
    fails, _ = _run(base)
    assert "ingestion_coverage" in fails


def test_polygon_outside_the_dem_fails(tmp_path):
    base = build_ingestion(tmp_path)
    geo = base / "data_ingestion" / "data" / "basins" / "99_test_river" / "basin.geojson"
    gpd.GeoDataFrame({"basin_id": ["99"]}, geometry=[shapely.geometry.box(80, 20, 80.5, 20.5)],
                     crs=4326).to_file(geo, driver="GeoJSON")
    fails, _ = _run(base)
    assert "polygon_inside_dem" in fails


def test_unknown_basin_id(tmp_path):
    base = build_ingestion(tmp_path)
    cfg = load_config(make_config(base))
    with pytest.raises(AssertionError, match="not in"):
        BasinInputs.load(cfg.ingestion, "42")
