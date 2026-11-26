"""Zonal statistics, watershed-row identity and the CAMELS signatures on known inputs."""

import numpy as np
import pandas as pd
import pytest

from pyhydro import attributes as A


def _labels():
    lab = np.zeros((4, 6), dtype=int)
    lab[:, :2] = 1      # 8 cells
    lab[:, 2:5] = 2     # 12 cells
    return lab          # column 5 outside the watershed


def test_zone_mean_order_stats_and_watershed_row():
    z = A.Zones(_labels(), 2)
    v = np.arange(24, dtype=float).reshape(4, 6)
    m = z.mean(v)
    assert m[1] == np.mean(v[:, :2]) and m[2] == np.mean(v[:, 2:5])
    assert np.isclose(m[0], (8 * m[1] + 12 * m[2]) / 20)    # watershed row = area-weighted unit rows
    s = z.order_stats(v)
    assert s["min"][2] == 2 and s["max"][2] == 22 and s["median"][1] == np.median(v[:, :2])
    assert s["median"][0] == np.median(v[:, :5])


def test_fractions_valid_cells_only():
    z = A.Zones(_labels(), 2)
    cls = np.full((4, 6), 3)
    cls[0, 0] = -1   # nodata in unit 1
    cls[:, 2] = 5    # one third of unit 2 is class 5
    f = z.fractions(cls, -1, [3, 5, 9])
    assert np.allclose(f[1], [1, 0, 0]) and np.allclose(f[2], [2 / 3, 1 / 3, 0])
    assert np.allclose(f[0], [15 / 19, 4 / 19, 0])


def test_classify_glhymps():
    # rock classed by (porosity, sigma); GUM sediment gets the fill porosity; GUM_K 0 is no data, not log k = 0
    t = A.classify_glhymps([1, 1, 1, 2, 0, 1], [-1410, -1250, -1300, -1052, 0, -1180],
                           [1, 9, 9, 0, 0, 22], [150, 180, 180, 161, 0, 150])
    names = [A.GEOL_CLASSES[c] if c >= 0 else None for c in t["cls"]]
    assert names == ["crystalline", "volcanic", "volcanic", "unconsolidated", None, "other"]
    assert np.allclose(t["logk"][:4], [-14.1, -12.5, -13.0, -10.52]) and np.isnan(t["logk"][4])
    assert np.allclose(t["porosity"][:4], [0.01, 0.09, 0.09, A.GUM_POROSITY]) and np.isnan(t["porosity"][4])


def test_geol_shares_sum_to_coverage():
    z = A.Zones(_labels(), 2)
    cls = np.full((4, 6), A.GEOL_CLASSES.index("crystalline"))
    cls[:, 3] = A.GEOL_CLASSES.index("volcanic")
    cls[:, 4] = -1                                      # no data: a third of unit 2
    perm = np.where(cls >= 0, -14.0, np.nan)
    g = A.geol(z, {"perm": perm, "poro": np.where(cls >= 0, 0.05, np.nan), "cls": cls})
    shares = g[list(A.GEOL_FRAC_COLS.values())].sum(axis=1)
    assert np.allclose(shares, g["geol_coverage_frac"])
    assert np.allclose(g["geol_coverage_frac"], [16 / 20, 1, 8 / 12])
    assert g.loc[2, "geol_class_1st"] == "crystalline" and np.isclose(g.loc[2, "geol_class_1st_frac"], 1 / 3)
    assert g.loc[2, "geol_class_2nd"] == "volcanic"
    assert pd.isna(g.loc[1, "geol_class_2nd"]) and np.isnan(g.loc[1, "geol_class_2nd_frac"])
    assert np.allclose(g["geol_permeability"], -14.0)    # no-data cells are skipped, never read as 0


def test_clim_indices():
    idx = pd.date_range("2001-01-01", "2002-12-31")
    p = np.zeros(len(idx))
    p[idx.month == 7] = 10.0                 # all rain in July: 62 days over 2 years
    df = pd.DataFrame({"year": idx.year, "month": idx.month, "day": idx.day, "prcp(mm/day)": p,
                       "tmax(C)": 30.0, "tmin(C)": 20.0, "tavg(C)": 25.0, "pet(mm/day)": 4.0})
    r = A.clim_row(df)
    assert np.isclose(r["p_mean"], 620 / len(idx))
    assert np.isclose(r["aridity_p_pet"], r["p_mean"] / 4.0)
    assert r["high_prec_timing"] == "monsoon" and np.isclose(r["high_prec_dur"], 31)
    assert np.isclose(r["high_prec_freq"], 62 / (len(idx) / 365.25))
    assert r["low_prec_timing"] in ("winter", "pre_monsoon", "post_monsoon", "monsoon")


def test_hydro_signatures():
    n = 3 * 365
    q = np.full(n, 2.0)
    q[::50] = 30.0                     # isolated high-flow days (> 9 x median)
    p = np.full(n, 4.0)
    years = np.repeat([2001, 2002, 2003], 365)
    r = A.hydro_row(q, p, years)
    assert np.isclose(r["q_mean"], q.mean()) and np.isclose(r["runoff_ratio"], q.mean() / 4.0)
    assert r["q_50"] == 2.0 and r["q_zero"] == 0.0
    assert np.isclose(r["high_q_freq"], (q > 18).sum() / (n / 365.25)) and r["high_q_dur"] == 1.0
    assert r["flow_availability"] == 100.0
    assert 0 < r["bfi"] <= 1


def test_lyne_hollick_constant_flow_is_all_baseflow():
    q = np.full(100, 5.0)
    assert np.allclose(A.lyne_hollick(q), q)
    assert A.bfi(q) == pytest.approx(1.0)


def test_smu_table_share_and_thickness_weighting():
    rows = []
    for smu, seq, share, tex, sand in ((200, 1, 60, 3, 20), (200, 2, 40, 9, 40), (300, 1, 100, 12, -1)):
        for layer, top, bot, d in (("D1", 0, 20, 0), ("D2", 20, 40, 10), ("D3", 40, 100, 20)):
            rows.append({"HWSD2_SMU_ID": smu, "SEQUENCE": seq, "SHARE": share, "LAYER": layer, "TOPDEP": top,
                         "BOTDEP": bot, "SAND": sand + d if sand >= 0 else -1, "SILT": 20, "CLAY": 10, "COARSE": 5,
                         "BULK": 1.4, "ORG_CARBON": -9, "AWC": 100 + seq, "TEXTURE_USDA": tex})
    t = A.smu_table(pd.DataFrame(rows))
    assert np.isclose(t.loc[200, "sand_frac_top"], 0.6 * 20 + 0.4 * 40)
    # sub = thickness-weighted D2 (20 cm, +10) and D3 (60 cm, +20) per component, then share-weighted
    sub = lambda s: (20 * (s + 10) + 60 * (s + 20)) / 80  # noqa: E731
    assert np.isclose(t.loc[200, "sand_frac_sub"], 0.6 * sub(20) + 0.4 * sub(40))
    assert np.isclose(t.loc[200, "hsg_d_frac"], 0.6) and np.isclose(t.loc[200, "hsg_b_frac"], 0.4)
    assert t.loc[200, "hsg_dom"] == 4 and t.loc[300, "hsg_dom"] == 1
    assert np.isnan(t.loc[300, "sand_frac_top"]) and np.isnan(t.loc[200, "org_carb_top"])  # negative = missing


def test_smu_lookup_and_curve_number():
    smu = np.array([[200, 300], [65535, 999]], dtype="uint16")
    v = A.smu_lookup(smu, 65535, pd.Series([1.0, 2.0], index=[200, 300]))
    assert v[0, 0] == 1.0 and v[0, 1] == 2.0 and np.isnan(v[1, 0]) and np.isnan(v[1, 1])
    # ESA 40 cropland, 10 tree cover, 0 nodata
    cn = A.curve_number_raster(np.array([[40, 10], [0, 40]]), 0, np.array([[1, 4], [2, 0]]), A.load_cn_table())
    assert cn[0, 0] == 67 and cn[0, 1] == 79 and np.isnan(cn[1, 0]) and cn[1, 1] == 89  # no soil -> D


def test_read_imd_roundtrip(tmp_path):
    from conftest import write_grd

    from pyhydro.forcing import read_imd

    grid = {"lon0": 70.0, "lat0": 10.0, "step": 1.0, "nlon": 4, "nlat": 3}
    cube = np.arange(365 * 3 * 4, dtype="float32").reshape(365, 3, 4)
    cube[0, 0, 0] = -999.0
    write_grd(tmp_path / "2001.grd", cube)
    dates, vals, cells, lats, lons = read_imd(tmp_path, grid, -999.0, [2001], (71.0, 11.0, 71.5, 11.5))
    assert len(dates) == 365 and vals.shape == (365, len(cells))
    j = cells.index("11.000_71.000")
    assert lats[j] == 11.0 and lons[j] == 71.0 and vals[3, j] == cube[3, 1, 1]
    full = read_imd(tmp_path, grid, -999.0, [2001], (70.0, 10.0, 73.0, 12.0))
    assert np.isnan(full[1][0, full[2].index("10.000_70.000")])


def test_single_zone_order_stats_fast_path():
    """A single zone (a gauge watershed) uses O(N) selection; same min / median / max as numpy."""
    rng = np.random.default_rng(1)
    v = rng.normal(300, 50, (40, 50)).astype("float32")
    v[3, :7] = np.nan
    mask = np.zeros(v.shape, "int32")
    mask[5:35, 2:42] = 1
    mask[10, 10] = 0  # an even count, so the median is the mean of the two middle values
    s = A.Zones(mask, 1).order_stats(v)
    sel = v[mask > 0]
    for k, f in (("min", np.nanmin), ("median", np.nanmedian), ("max", np.nanmax)):
        assert s[k][0] == s[k][1] and np.isclose(s[k][1], f(sel.astype("float64"))), k
    one = A.Zones(mask, 1).order_stats(np.full(v.shape, np.nan, "float32"))
    assert np.isnan(one["median"]).all()
