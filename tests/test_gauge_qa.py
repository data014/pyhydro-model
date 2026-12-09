"""Gauge snapping QA: river-name matching, status rules, area-matched candidates and nesting."""

from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely.geometry as sg

from pyhydro.gauge_qa import (
    FLAG,
    PASS,
    WARN,
    QAConfig,
    StreamNet,
    camels_river,
    candidates,
    names_match,
    nesting,
    overall,
)


def test_river_names_match_spelling_variants_but_not_other_rivers():
    assert names_match("Warna", "Varna River")
    assert names_match("Wira", "Wyra")
    assert names_match("Hindri", "Hundri")
    assert names_match("Bor", "Borinala")
    assert names_match("Mula-Mutha", "Mula")
    assert names_match("Hagari Or Vedavati", "Vedavathi")
    assert names_match("Malathy  Hole", "Malathi")
    assert names_match("Paleru", "Aleru") is False
    assert names_match("Tungapahad Vagu", "Tungabhadra River") is False
    assert names_match("Tunga", "Tungabhadra") is False
    assert names_match("", "Krishna") is None


def test_camels_river_takes_the_last_element_unless_open_ended():
    assert camels_river("Krishna/Bhima/Nira") == "Nira"
    assert camels_river("Krishna/Bhima/") == ""
    assert camels_river(np.nan) == ""


def test_status_is_flag_on_any_flag_or_two_warnings():
    assert overall([PASS, PASS]) == PASS
    assert overall([PASS, WARN]) == WARN
    assert overall([WARN, WARN]) == FLAG
    assert overall([PASS, FLAG]) == FLAG


def _net():
    """Main river north -> south through x=500 (1000 km2 above the junction at y=500), a tributary of
    100 km2 joining from the north-west. Lines run upstream -> downstream, uparea at the downstream end."""
    reaches = gpd.GeoDataFrame(
        {"uparea_km2": [1000.0, 100.0, 1150.0], "strahler_order": [3, 2, 3], "length_m": [1500.0, 707.0, 1500.0]},
        geometry=[sg.LineString([(500, 2000), (500, 500)]), sg.LineString([(0, 1000), (500, 500)]),
                  sg.LineString([(500, 500), (500, -1000)])], crs="EPSG:32643")
    return StreamNet.build(reaches, 5.0)


class _NoRivers:
    ok = False

    def at(self, xs, ys, max_dist_m):
        n = len(xs)
        return np.full(n, "", object), np.full(n, np.nan)


def test_reach_graph_links_tributaries_to_the_downstream_reach():
    net = _net()
    assert set(net.g.predecessors(2)) == {0, 1}
    assert net.reaches["a_up"].iat[2] == 1100.0  # 1000 + 100 at the junction


def test_area_matched_candidate_prefers_the_main_river_over_the_nearer_tributary():
    qa = QAConfig(search_radius_m=1000, search_radius_max_m=2000, sample_step_m=50)
    gauge = SimpleNamespace(rx=300.0, ry=700.0, ref_area_km2=1000.0, expected_river="", ghi_x=np.nan, ghi_y=np.nan)
    c = candidates(gauge, _net(), _NoRivers(), qa)
    best = c.iloc[0]
    assert int(best["reach"]) == 0  # main river just above the junction, not the 100 km2 tributary
    assert abs(best["x"] - 500) < 1 and abs(best["area_err"]) < 0.05
    assert c["area_km2"].min() > 500  # the tributary never qualifies


def _gauges(rows):
    return pd.DataFrame(rows, columns=["station_code", "name", "label_river", "upstream_gauges", "area_km2", "qmean",
                                       "record_years"])


def test_nesting_flags_the_odd_gauge_out_not_its_partners():
    g = _gauges([["A", "a", "Krishna", "", 2000.0, 50.0, 30.0],
                 ["B", "b", "Krishna", "A", 12000.0, 250.0, 30.0],
                 ["C", "c", "Krishna River", "", 20.0, 2.0, 30.0]])  # a tiny watershed on the main river
    res = nesting(g, QAConfig())
    assert res["C"][0] == FLAG
    assert "A" not in res and "B" not in res


def test_nesting_warns_when_the_outlet_contains_a_bigger_river():
    g = _gauges([["U", "u", "Tungabhadra", "", 33000.0, 150.0, 30.0],
                 ["M", "m", "Maski Halla", "U", 59000.0, 400.0, 30.0]])
    state, note = nesting(g, QAConfig())["M"]
    assert state == WARN and "Tungabhadra" in note


def test_flow_drop_is_skipped_for_short_records():
    g = _gauges([["U", "u", "Ghatprabha", "", 300.0, 170.0, 1.3],   # monsoon-only record
                 ["D", "d", "Ghatprabha", "U", 2800.0, 67.0, 50.0]])
    assert "D" not in nesting(g, QAConfig())
