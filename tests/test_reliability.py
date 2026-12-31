"""Reliability classes: the rules on made-up evidence, and the evidence helpers."""

import numpy as np
import pandas as pd
import pytest

from pyhydro import reliability as R

GOOD = {"status": "ok", "duplicate_of": "", "manual_drop": False, "station": True, "river": True, "subbasin": True,
        "area_err": 0.03, "local_err": 0.5, "trusted": True, "border": False, "water": False}


@pytest.mark.parametrize("change, expected, flag", [
    ({}, "A", None),
    ({"water": True}, "A", "WATER"),                                      # a review flag, never a drop
    ({"area_err": 0.15}, "B", "AREA"),
    ({"area_err": np.nan, "local_err": np.nan}, "B", "NO_AREA"),
    ({"river": None}, "B", "RIVER"),
    ({"river": False}, "B", "RIVER"),                                     # the area agrees: a naming difference
    ({"river": False, "area_err": 0.15}, "C", "RIVER"),
    ({"river": False, "area_err": np.nan}, "B", "RIVER"),                 # a name alone proves nothing
    ({"subbasin": False}, "B", "SUBBASIN"),
    ({"station": None, "subbasin": None, "area_err": np.nan}, "B", "LOCATION"),
    ({"area_err": 0.5}, "C", "AREA"),
    ({"area_err": 0.5, "trusted": False}, "B", "AREA"),                   # a CWC area alone cannot condemn a gauge
    ({"area_err": 0.5, "local_err": 0.04}, "B", "AREA"),                  # the local area was reported
    ({"area_err": 0.5, "border": True}, "B", "BORDER"),
    ({"trusted": False}, "B", "REFERENCE"),
    ({"status": "unconfirmed_small"}, "B", "SMALL"),
    ({"status": "outside_basin"}, "C", "LOCATION"),
    ({"duplicate_of": "X"}, "C", "DUPLICATE"),
    ({"manual_drop": True}, "C", "MANUAL"),
])
def test_classify(change, expected, flag):
    cls, flags, why = R.classify({**GOOD, **change})
    assert cls == expected and (flag in flags if flag else not flags)
    assert why or cls == "A"


def test_names():
    assert R.rivers_match("Krishna River", "krishna") and R.rivers_match("Hagari Or Vedavati", "Vedavathi")
    assert R.rivers_match("Ittikara Ar", "Ithikkara") and R.rivers_match("Kolab / Sabari", "Sabari")
    assert R.rivers_match("Titur", "Girna") is False and R.rivers_match("Paleru", "Aleru") is False
    assert R.rivers_match("", "Girna") is None and R.rivers_match(np.nan, "Girna") is None
    assert R.last_river("Krishna/Bhima/Nira") == "Nira" and R.last_river("Krishna/") == "" == R.last_river(np.nan)
    assert R.name_sim("Somanpally(seasonal)", "Somanpally") == 1.0 and R.name_sim("Yerli", "Burhanpur") < 0.5


def test_find_site():
    sites = pd.DataFrame({"code": ["CW1WAR000070", "", ""], "name": ["Far away", "Yerli", "Teska"],
                          "lat": [10.0, 21.05, 21.0], "lon": [70.0, 76.0, 76.0]})
    sites["out_lat"], sites["out_lon"] = sites["lat"], sites["lon"]

    def find(code, name, lat=21.0):
        r = pd.Series({"station_code": code, "name": name, "lat": lat, "lon": 76.0, "snapped_lat": np.nan,
                       "snapped_lon": np.nan})
        r = next(pd.DataFrame([r]).itertuples(index=False))
        site, same = R.find_site(r, sites)
        return (None if site is None else site["name"]), same

    assert find("cw1war000070", "Lodhikheda") == ("Far away", True)  # the CWC code decides
    assert find("X", "Yerli") == ("Yerli", True)                      # 5.6 km off, same name; Teska is nearer
    assert find("X", "Khariya") == ("Teska", False)                   # near, another name
    assert find("X", "Yerli", lat=22.0) == (None, None)


def test_full_years_and_duplicates():
    days = pd.date_range("2000-06-01", "2003-05-31", freq="D")
    q = pd.Series(np.random.default_rng(0).random(len(days)) + 1, days)
    gap = q.copy()
    gap.iloc[:80] = np.nan                                            # 78 % of the first water year
    flow = pd.DataFrame({"a": q, "copy": gap, "other": q.to_numpy()[::-1], "far": q, "dry": 0.0, "dry2": 0.0})
    assert R.full_years(flow)[["a", "copy"]].tolist() == [3, 2]
    st = pd.DataFrame({"station_code": list(flow), "lat": [20.0, 20.01, 20.0, 21.0, 20.0, 20.0], "lon": 75.0})
    assert R.duplicates(st, flow) == {"copy": "a"}                    # not far ones, nor two dry rivers
