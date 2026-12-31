"""Reliability class of every gauge, from a finished delineation (docs/gauge_selection/reliability.md).

    python -m pyhydro.reliability configs/pyhydro.yaml      # -> configs/gauge_reliability.csv

A reliable    station, river and sub-basin agree with an official site and the area is within 10 % of its area
B unverified  something is missing or unclear: check by hand
C unreliable  wrong river, area more than 20 % off without an explanation, duplicate record, or no catchment

No model result is used. Rows of configs/gauge_review.csv (station_code, class, note) are decisions made by hand:
they replace the class and stay when the list is built again. References, best first: gauge_qa/reference/manual.csv,
GHI v2409 (Goteti, 2023), CWC site book 2025.
"""

from __future__ import annotations

import argparse
import logging
import re
from difflib import SequenceMatcher
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from . import io
from .config import load_config
from .gauges import SMALL
from .ingestion import BasinInputs

log = logging.getLogger(__name__)

AREA_OK, AREA_WRONG = 0.10, 0.20  # |ours / reference - 1|: up to 10 % agrees, above 20 % is wrong
MATCH_KM = 10.0  # a site of the same name this close is the same station
NEAR_KM = 1.0  # a site this close is a candidate whatever its name
NAME_SIM = 0.75
RIVER_M = 500.0  # a CWC reach this close to the outlet names its river
SUBBASIN_M = 2000.0  # an outlet this close to a sub-basin edge counts for both sides
BORDER_FRAC = 0.05  # part of the GHI catchment outside the CWC basin that explains a smaller area
DUP_KM, DUP_SAME, DUP_DAYS = 5.0, 0.95, 365  # the same record twice: close, equal values, enough shared days
YEAR_FRAC = 0.80  # a full (water) year has this fraction of its days observed
TRUSTED_GHI = ("G1", "G2")  # within 10 % of MERIT and 25 % of CWC; G3 and G4 are not
_RIVER_SUFFIX = re.compile(r"(river|nadi|nala|nalla|halla|hala|hole|vagu|vanka|odai|kalva|reservoir)$")


# ---------------------------------------------------------------------------- names
def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def name_sim(a, b) -> float:
    """Similarity of two station names; text in brackets, such as (seasonal), is ignored."""
    a, b = (_norm(re.sub(r"\(.*?\)", "", str(x))) or _norm(x) for x in (a, b))
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def _aliases(name) -> set[str]:
    s = str(name or "").strip().lower()
    if s in {"", "nan", "-", "none"}:
        return set()
    out = set()
    for p in [*re.split(r"\bor\b|/|-|,|\(|\)|&", s), s]:
        p = re.sub(r"\s+(ar|aru|r|n)$", "", p.strip())  # "Ittikara Ar", "Pohar N"
        k = _norm(p).replace("w", "v").replace("th", "t")  # Warna / Varna, Vedavathi / Vedavati
        k = _RIVER_SUFFIX.sub("", k) or k
        if len(k) >= 3:
            out.add(k)
    return out


def rivers_match(a, b) -> bool | None:
    """True / False, or None when a name is missing. Spelling variants match (Wira / Wyra, Bor / Bori)."""
    A, B = _aliases(a), _aliases(b)
    if not A or not B:
        return None
    for x in A:
        for y in B:
            short, long_ = sorted((x, y), key=len)
            if x == y or (x[0] == y[0] and (
                    (long_.startswith(short) and len(long_) - len(short) <= 2)
                    or SequenceMatcher(None, x, y).ratio() >= (0.75 if len(short) <= 5 else 0.8))):
                return True
    return False


def last_river(path) -> str:
    """'Krishna/Bhima/Nira' -> 'Nira'; '' when empty or cut off ('Krishna/')."""
    s = str(path if path is not None else "").strip()
    return "" if s.lower() in ("", "nan") or s.endswith("/") else s.split("/")[-1].strip()


def _km(lat, lon, lats, lons) -> np.ndarray:
    la1, lo1, la2, lo2 = (np.radians(np.asarray(v, float)) for v in (lat, lon, lats, lons))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# ---------------------------------------------------------------------------- the class
def classify(e: dict) -> tuple[str, list[str], list[str]]:
    """(class, flags, reasons) from the evidence of one gauge:
    status; duplicate_of; manual_drop; station, river, subbasin (True | False | None = unknown); area_err and
    local_err (|ours / reference - 1|, NaN = no reference); trusted (the reference can prove an area wrong);
    border (the reference catchment leaves the CWC basin); water (more water than rain)."""
    flags, why = [], []
    bad = unsure = False
    if e["water"]:
        flags.append("WATER")
        why.append("more water than rain, or most days impossible, over this catchment")
    if e["manual_drop"]:
        return "C", [*flags, "MANUAL"], [*why, "dropped by hand (manual.csv)"]
    if e["duplicate_of"]:
        return "C", [*flags, "DUPLICATE"], [*why, f"same record as {e['duplicate_of']}, which is longer"]
    if e["status"] == SMALL:
        return "B", [*flags, "SMALL"], [*why, "catchment below the minimum and position not confirmed"]
    if e["status"] != "ok":
        return "C", [*flags, "LOCATION"], [*why, f"no catchment: {e['status']}"]

    err, agrees = e["area_err"], e["area_err"] <= AREA_OK  # NaN agrees with nothing
    if e["station"] is not True:
        unsure = True
        flags.append("LOCATION")
        why.append("no official site found" if e["station"] is None else "the nearest official site has another name")
    if e["river"] is not True:
        unsure = True
        flags.append("RIVER")
        why.append("river name not confirmed" if e["river"] is None else "outlet is on another river than recorded")
        bad |= e["river"] is False and err > AREA_OK  # a name alone can be a local spelling
    if e["station"] is not None and e["subbasin"] is not True:
        unsure = True
        flags.append("SUBBASIN")
        why.append("sub-basin not confirmed" if e["subbasin"] is None else "official site is in another sub-basin")
    if not np.isfinite(err):
        unsure = True
        flags.append("NO_AREA")
        why.append("no reported area to compare")
    elif not agrees:
        unsure = True
        flags.append("AREA")
        text = f"area {err:.0%} off"
        if e["border"]:
            flags.append("BORDER")
            text += ", the catchment is cut at the CWC basin boundary"
        elif e["local_err"] <= AREA_OK:
            text += ", the report gives only the area below the next gauges upstream"
        elif err > AREA_WRONG and e["trusted"]:
            bad = True
        elif err > AREA_WRONG:
            text += " (from a reference that is not fully trusted)"
        why.append(text)
    elif not e["trusted"]:
        unsure = True
        flags.append("REFERENCE")
        why.append("area agrees, but only with a reference that failed the GHI checks")
    return ("C" if bad else "B" if unsure else "A"), flags, why


# ---------------------------------------------------------------------------- evidence
def load_references(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(official sites, manual rows by upper-case station code). Sites: src, code, name, river, lat, lon,
    out_lat, out_lon, area_km2, cwc_area_km2, trusted, cite."""
    g = pd.read_csv(root / "ghi_v2409" / "stations_ghi.txt", sep="|", dtype=str)
    g = g[g["country"] == "IN"].reset_index(drop=True)
    num = {c: pd.to_numeric(g[c], errors="coerce") for c in
           ("agency_lat", "agency_lon", "ghi_lat", "ghi_lon", "ghi_area", "agency_area")}
    ghi = pd.DataFrame({
        "src": "GHI", "code": g["agency_id"], "name": g["site_name"], "river": g["river"].map(last_river),
        "lat": num["agency_lat"], "lon": num["agency_lon"], "out_lat": num["ghi_lat"], "out_lon": num["ghi_lon"],
        "area_km2": num["ghi_area"].where(num["ghi_area"] > 0),
        "cwc_area_km2": num["agency_area"].where(num["agency_area"] > 0), "trusted": g["ghi_group"].isin(TRUSTED_GHI),
        "group": g["ghi_group"], "cite": "GHI v2409 " + g["ghi_stn_id"] + " (" + g["ghi_group"] + ")",
        "ghi_id": g["ghi_stn_id"]})
    ref = root / "gauge_qa" / "reference"
    b = pd.read_csv(ref / "cwc_ho_sites_2025.csv")
    book = pd.DataFrame({
        "src": "CWC25", "code": b["site_code"], "name": b["site_name"], "river": b["river"].fillna(""),
        "lat": b["lat"], "lon": b["lon"], "out_lat": b["lat"], "out_lon": b["lon"], "area_km2": np.nan,
        "cwc_area_km2": b["area_km2"].where(b["area_km2"] > 0), "trusted": False, "group": "",
        "cite": "CWC25 p." + b["pdf_page"].astype(str) + " " + b["site_code"], "ghi_id": ""})
    sites = pd.concat([ghi, book], ignore_index=True).dropna(subset=["lat", "lon"]).reset_index(drop=True)
    m = pd.read_csv(ref / "manual.csv", dtype=str, comment="#", keep_default_na=False)
    return sites, m.assign(key=m["station_code"].str.strip().str.upper()).drop_duplicates("key").set_index("key")


def find_site(r, sites: pd.DataFrame):
    """The official site of gauge `r` in one source: the same CWC code, else the best name within MATCH_KM of the
    reported point or the outlet, else the nearest site within NEAR_KM. -> (row | None, same station?)."""
    same = sites[sites["code"].str.upper() == r.station_code.strip().upper()]
    if len(same):
        return same.iloc[0], True
    d = _km(r.lat, r.lon, sites["lat"], sites["lon"])
    if np.isfinite(r.snapped_lat):
        d = np.fmin(d, _km(r.snapped_lat, r.snapped_lon, sites["out_lat"], sites["out_lon"]))
    near = np.flatnonzero(d <= MATCH_KM)
    sim = np.array([name_sim(r.name, sites["name"].iat[j]) for j in near])
    named = near[sim >= NAME_SIM] if near.size else near
    if named.size:
        return sites.iloc[named[np.lexsort((d[named], -sim[sim >= NAME_SIM].round(1)))[0]]], True
    if near.size and np.nanmin(d) <= NEAR_KM:
        return sites.iloc[int(np.nanargmin(d))], False
    return None, None


def subbasins_of_codes(sites: pd.DataFrame, sub: gpd.GeoDataFrame) -> dict[str, set]:
    """CWC site-code letters (CW1WAR000062 -> WAR) -> the sub-basins holding at least 20 % of its sites."""
    s = sites[sites["code"].astype(str).str.match(r"^CW\d[A-Z]{3}\d")]
    pts = gpd.GeoDataFrame({"k": s["code"].str[3:6]}, geometry=gpd.points_from_xy(s["lon"], s["lat"]), crs=4326)
    j = gpd.sjoin(pts.to_crs(sub.crs), sub[["key", "geometry"]], predicate="within")
    share = j.groupby("k")["key"].value_counts(normalize=True)
    return {k: set(v[v >= 0.2].index.get_level_values(1)) for k, v in share.groupby(level=0)}


def duplicates(st: pd.DataFrame, flow: pd.DataFrame) -> dict[str, str]:
    """{gauge: the longer gauge holding the same record} for gauges within DUP_KM of each other."""
    out, have = {}, [c for c in st["station_code"] if c in flow.columns]
    pos, n = st.set_index("station_code")[["lat", "lon"]], flow[have].notna().sum()
    for i, a in enumerate(have):
        for b in have[i + 1:]:
            if _km(*pos.loc[a], *pos.loc[b]) > DUP_KM:
                continue
            x = flow[[a, b]].dropna()
            x = x[(x > 0).any(axis=1)]  # two dry rivers are not the same record
            if len(x) >= DUP_DAYS and (np.abs(x[a] - x[b]) <= 0.01).mean() >= DUP_SAME:
                short, long_ = (a, b) if n[a] < n[b] else (b, a)
                out[short] = long_
    return out


def full_years(flow: pd.DataFrame) -> pd.Series:
    """Water years (1 June - 31 May) with at least YEAR_FRAC of their days observed, per gauge."""
    wy = flow.index.year - (flow.index.month < 6)
    days = pd.Series([366 if pd.Timestamp(y + 1, 1, 1).is_leap_year else 365 for y in np.unique(wy)], np.unique(wy))
    return (flow.notna().groupby(wy).sum().div(days, axis=0) >= YEAR_FRAC).sum()


def _leaves_basin(ghi_id: str, folder: Path, polygon) -> bool:
    """Does the GHI catchment lie partly outside the CWC basin polygon (EPSG:4326)?"""
    path = next(iter(folder.glob(f"*_{ghi_id}.shp")), None) if ghi_id else None
    if path is None:
        return False
    ws = gpd.read_file(path).to_crs(4326).geometry.make_valid().union_all()
    return ws.difference(polygon).area > BORDER_FRAC * ws.area


def basin_rows(cfg, binp, folder: Path, sites, manual, rivers, sub, of_code) -> pd.DataFrame:
    g = pd.read_csv(folder / "gauges" / "gauges.csv", dtype={
        "station_code": str, "shared_outlet_with": str, "upstream_gauges": str, "enclosed_by": str})
    st = pd.read_csv(binp.stations, dtype={"station_code": str})
    recorded = st.assign(station_code=st["station_code"].str.strip()).set_index("station_code")["tributary"]
    path = folder / "gauges" / "streamflow.csv"
    flow = pd.DataFrame(index=pd.DatetimeIndex([]))
    if path.exists():
        flow = pd.read_csv(path)
        flow.index = pd.to_datetime(flow[["year", "month", "day"]])
        flow = flow.drop(columns=["year", "month", "day"])
    years, dup = full_years(flow), duplicates(g, flow)
    pts = gpd.GeoSeries(gpd.points_from_xy(g["snapped_lon"], g["snapped_lat"]), crs=4326).to_crs(rivers.crs)
    has = g["snapped_lon"].notna().to_numpy()
    reach = pd.Series("", index=range(len(g)), dtype=object)
    (i, k) = rivers.sindex.nearest(pts[has].values, return_all=False, max_distance=RIVER_M)
    reach.iloc[np.flatnonzero(has)[i]] = rivers["rivname"].to_numpy()[k]
    (i, k) = sub.sindex.query(pts[has].values, predicate="dwithin", distance=SUBBASIN_M)
    here = pd.Series(sub["key"].to_numpy()[k]).groupby(np.flatnonzero(has)[i]).agg(set).to_dict()
    polygon = shapely.make_valid(binp.polygon().geometry.iloc[0])
    by_src = {s: sites[sites["src"] == s].reset_index(drop=True) for s in ("GHI", "CWC25")}

    rows = []
    for n, r in enumerate(g.itertuples(index=False)):
        found = {s: find_site(r, t) for s, t in by_src.items()}
        ghi, book = found["GHI"], found["CWC25"]
        m = manual.loc[r.station_code.upper()] if r.station_code.upper() in manual.index else None
        # a source is used when its station is the same one; the CWC book fills what GHI does not have
        used = [s for s, ok in (ghi, book) if ok]
        station = True if used else (False if any(s is not None for s, _ in (ghi, book)) else None)
        area = r.area_km2 if r.status == "ok" else r.dem_uparea_km2
        ref_area, cite, trusted, src = np.nan, "", False, ""
        if m is not None and m["area_km2"] not in ("", "none"):
            ref_area, cite, trusted, src = float(m["area_km2"]), f"manual: {m['source']}", True, "manual"
        elif ghi[1] and np.isfinite(ghi[0]["area_km2"]):
            ref_area, cite, trusted, src = ghi[0]["area_km2"], ghi[0]["cite"], bool(ghi[0]["trusted"]), "GHI"
        if not trusted and not (m is not None and m["area_km2"] == "none"):
            # CWC areas (the 2025 book first) when GHI has none; one that agrees also replaces an untrusted GHI area
            cwc = [s for s in used[::-1] if np.isfinite(s["cwc_area_km2"])]
            agree = [s for s in cwc if abs(area / s["cwc_area_km2"] - 1) <= AREA_OK]
            if agree or (cwc and not src):
                s = (agree or cwc)[0]
                ref_area, cite, src = s["cwc_area_km2"], s["cite"] + ", CWC area", "CWC"
        err = abs(area / ref_area - 1)
        trust = trusted or (src == "CWC" and err <= AREA_OK)  # a CWC area can confirm ours, not prove it wrong

        # river: the CWC reach at the outlet against the official and the recorded name
        official = m["river"] if m is not None and m["river"] not in ("", "none") else \
            next((s["river"] for s in used if s["river"]), "")
        river = rivers_match(reach[n], official)
        if river is not True and rivers_match(reach[n], recorded.get(r.station_code, "")):
            river = True
        # (a different recorded name proves nothing: the database often gives the parent river)
        if river is not True and src == "GHI" and trusted and err <= AREA_OK and \
                _km(r.snapped_lat, r.snapped_lon, ghi[0]["out_lat"], ghi[0]["out_lon"]) <= NEAR_KM:
            river = True  # the same outlet as GHI, whose river was checked on the map
        # sub-basin: the letters of the site code, else the sub-basin at the official position
        expect = set()
        for s in used:
            expect |= of_code.get(str(s["code"])[3:6], set())
        if used and not expect:
            p = gpd.GeoSeries(gpd.points_from_xy([used[0]["out_lon"]], [used[0]["out_lat"]]), crs=4326).to_crs(sub.crs)
            expect = set(sub["key"].to_numpy()[sub.sindex.query(p.values[0], predicate="within")])
        subbasin = bool(expect & here.get(n, set())) if expect and here.get(n) else None
        border = bool(src == "GHI" and r.status == "ok" and err > AREA_OK and area < ref_area
                      and _leaves_basin(ghi[0]["ghi_id"], cfg.ingestion / "ghi_v2409" / "by_station", polygon))
        rr = getattr(r, "runoff_ratio", np.nan)
        flagged = r.status == "ok" and r.n_flagged_days > 0.5 * (r.n_obs_days + r.n_flagged_days)
        cls, flags, why = classify({
            "status": r.status, "duplicate_of": dup.get(r.station_code, ""),
            "manual_drop": m is not None and m["action"].strip().lower() == "drop",
            "station": station, "river": river, "subbasin": subbasin, "area_err": err,
            "local_err": abs(r.local_area_km2 / ref_area - 1) if r.status == "ok" else np.nan,
            "trusted": trust, "border": border, "water": bool(rr > 1 or flagged)})
        if isinstance(r.enclosed_by, str) and r.enclosed_by:
            flags.append("ENCLOSED")
        if m is not None and m["note"]:
            why.append(f"manual.csv: {m['note']}")
        site = used[0] if used else None
        rows.append({
            "basin_id": binp.basin_id, "station_code": r.station_code, "name": r.name, "class": cls,
            "flags": ";".join(flags), "reason": "; ".join(why), "source": cite or (site["cite"] if used else ""),
            "status": r.status, "area_km2": area, "local_area_km2": r.local_area_km2, "ref_area_km2": ref_area,
            "area_err": err, "cwc_area_km2": next((s["cwc_area_km2"] for s in used if s["cwc_area_km2"] > 0), np.nan),
            "official_name": site["name"] if used else "", "recorded_river": recorded.get(r.station_code, ""),
            "official_river": official, "outlet_river": reach[n], "station_ok": station, "river_ok": river,
            "subbasin_ok": subbasin, "full_years": int(years.get(r.station_code, 0)),
            "n_flow_days": int(flow[r.station_code].notna().sum()) if r.station_code in flow else 0, "runoff_ratio": rr,
            "largest_river_in_reach_km2": r.mainstem_uparea_km2, "shared_outlet_with": r.shared_outlet_with,
            "lon": r.lon, "lat": r.lat, "snapped_lon": r.snapped_lon, "snapped_lat": r.snapped_lat})
    return pd.DataFrame(rows)


def build(cfg, review: Path | None = None) -> pd.DataFrame:
    """The list for every delineated basin in cfg.output.dir."""
    sites, manual = load_references(cfg.ingestion)
    rivers = gpd.read_file(cfg.ingestion / "river_network_shp" / "River_Network.shp", columns=["rivname"])
    sub = gpd.read_file(cfg.parts.shapefile)
    rivers = rivers[rivers.geometry.notna() & rivers["rivname"].notna()].reset_index(drop=True).to_crs(sub.crs)
    sub["key"] = sub["Basin_Code"].astype(str) + " " + sub["Sub_Basin"].astype(str)
    of_code = subbasins_of_codes(sites, sub)
    out = []
    for folder in sorted(p.parent for p in cfg.output.dir.glob("*/run.json")):
        binp = BasinInputs.load(cfg.ingestion, folder.name.split("_")[0])
        out.append(basin_rows(cfg, binp, folder, sites, manual, rivers, sub, of_code))
        log.info("%s: %s", folder.name, out[-1]["class"].value_counts().to_dict())
    t = pd.concat(out, ignore_index=True)
    assert t["station_code"].is_unique, "a station code occurs in two basins"
    assert (t.loc[t["class"] != "A", "reason"] != "").all()
    t["reviewed"] = ""
    if review is not None and review.exists():
        rv = pd.read_csv(review, dtype=str, keep_default_na=False).set_index("station_code")
        assert set(rv["class"]) <= set("ABC") and set(rv.index) <= set(t["station_code"]), f"check {review}"
        for code, x in rv.iterrows():
            i = t.index[t["station_code"] == code][0]
            t.loc[i, ["class", "reviewed"]] = [x["class"], x["note"] or "yes"]
    return t


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--review", type=Path, default=Path("configs/gauge_review.csv"))
    p.add_argument("--out", type=Path, default=Path("configs/gauge_reliability.csv"))
    a = p.parse_args(argv)
    t = build(load_config(a.config), a.review)
    io.write_csv(t, a.out)
    print(t.groupby("basin_id")["class"].value_counts().unstack(fill_value=0).to_string())
    print(f"{len(t)} gauges: {t['class'].value_counts().to_dict()} -> {a.out}")


if __name__ == "__main__":
    main()
