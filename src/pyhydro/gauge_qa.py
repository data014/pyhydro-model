"""Gauge snapping QA: are the delineated gauges on the right river? (docs/gauge_snapping_qa.md)

Runs on the outputs of `pyhydro run` (no re-delineation). Per gauge, seven checks:

    C1 area vs the CWC-reported area (CAMELS-IND `cwc_area`, else a hand-checked reference)
    C2 IoU with the CAMELS-IND (GHI) catchment polygon
    C3 river at the snapped outlet (CWC River_Network) vs the river the gauge is on
    C4 snap distance
    C5 confluence ambiguity: a separate branch of comparable size near the reported point
    C6 water balance: runoff ratio, implausibly small area
    C7 nesting: gauges on one river must be nested; mean flow should not drop much downstream

A gauge is FLAG if any check FLAGs or two WARN. For each flagged gauge the stream network
(basin.gpkg `streams`) is searched around the reported point and every candidate outlet is
scored on area error, distance and river name (area-matched snapping: Lehner 2012, GRDC
report 41; Do et al. 2018, GSIM; Burek & Smilovic 2023, ESSD). The best candidates become
*proposed* overrides (configs/gauge_overrides_proposed.csv), to be reviewed by hand.

    python -m pyhydro.gauge_qa configs/pyhydro.yaml --basin 04
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

from . import io
from .config import load_config
from .gauges import _norm
from .ingestion import BasinInputs

log = logging.getLogger(__name__)

PASS, WARN, FLAG = "PASS", "WARN", "FLAG"


@dataclass
class QAConfig:
    area_warn: float = 0.10          # C1 |A / A_ref - 1|
    area_flag: float = 0.20
    iou_warn: float = 0.90           # C2
    iou_flag: float = 0.80
    river_max_dist_m: float = 500.0  # C3 a CWC reach this close to the outlet names its river
    snap_warn_m: float = 1000.0      # C4 (2-decimal coordinates: up to ~0.8 km off)
    snap_flag_m: float = 2000.0
    branch_radius_m: float = 3000.0  # C5
    branch_min_frac: float = 0.25
    rr_warn: float = 1.0             # C6
    rr_flag: float = 1.5
    tiny_area_km2: float = 100.0
    min_record_years: float = 3.0    # shorter records: a high runoff ratio is only a WARN
    flow_drop_warn: float = 0.7      # C7 Q_mean(down) / Q_mean(up)
    contain_frac: float = 0.5        # C7 largest upstream gauge on another river drains >= this share
    camels_max_dist_m: float = 2000.0  # CAMELS station match by position (or by name within 5 km)
    camels_name_dist_m: float = 5000.0
    search_radius_m: float = 5000.0  # candidate search; widened once
    search_radius_max_m: float = 10000.0
    sample_step_m: float = 60.0
    w_dist: float = 0.5              # score = |ln(A/A_ref)| + w_dist d/R + w_name [river differs]
    w_name: float = 1.0
    accept_area_err: float = 0.10    # a candidate this close to A_ref is proposed
    stream_threshold_km2: float = 5.0
    snap_radius_m: float = 1500.0    # pyhydro snapping (configs/pyhydro.yaml): used to test whether a
    mainstem_frac: float = 0.5       # proposed point would survive the mainstem rule


# ------------------------------------------------------------------------------------------- names
_SUFFIX = re.compile(r"(river|nadi|nala|nalla|halla|hala|hole|vagu|vanka|odai|kalva|reservoir)$")


def aliases(name) -> set[str]:
    """Normalised spellings of a river name: 'Hagari Or Vedavati' -> {hagari, vedavati, ...}."""
    s = str(name or "").strip().lower()
    if not s or s in {"nan", "-", "none"}:
        return set()
    out = set()
    for p in re.split(r"\bor\b|/|-|,|\(|\)|&", s) + [s]:
        k = _norm(p).replace("w", "v").replace("th", "t")  # Warna / Varna, Vedavathi / Vedavati
        k = _SUFFIX.sub("", k) or k
        if len(k) >= 3:
            out.add(k)
    return out


def names_match(a, b) -> bool | None:
    """True / False, or None when either name is unknown."""
    A, B = aliases(a), aliases(b)
    if not A or not B:
        return None
    for x in A:
        for y in B:
            if x == y:
                return True
            if x[0] != y[0]:  # Paleru / Aleru are different rivers
                continue
            short, long_ = sorted((x, y), key=len)
            if long_.startswith(short) and len(long_) - len(short) <= 2:  # Bor / Bori(nala)
                return True
            # Wira / Wyra, Hindri / Hundri; not Tungapahad / Tungabhadra
            if SequenceMatcher(None, x, y).ratio() >= (0.75 if len(short) <= 5 else 0.8):
                return True
    return False


def match_any(name, candidates) -> bool | None:
    """names_match against several names: True if any matches, None if all are unknown."""
    res = [names_match(name, c) for c in candidates]
    return True if True in res else False if False in res else None


def camels_river(path) -> str:
    """The river of a CAMELS-IND `cwc_river` path: its last element ('Krishna/Bhima/Nira' -> 'Nira');
    '' when the path ends in '/' (the river itself is not given)."""
    s = str(path or "").strip()
    if not s or s.lower() == "nan" or s.endswith("/"):
        return ""
    return s.split("/")[-1].strip()


def worst(*states) -> str:
    return FLAG if FLAG in states else WARN if WARN in states else PASS


def overall(states: list[str]) -> str:
    return FLAG if FLAG in states or states.count(WARN) >= 2 else WARN if WARN in states else PASS


# ------------------------------------------------------------------------------------------ inputs
def read_map_gauges(html: Path) -> pd.DataFrame:
    """Gauge records of data_ingestion/viz/streamflow_map.html (the `const GAUGES = [...]` line)."""
    if html is None or not Path(html).exists():
        return pd.DataFrame(columns=["key", "trib", "map_river", "qmean"])
    prefix = "const GAUGES = "
    with open(html, encoding="utf-8") as f:
        for line in f:
            if line.startswith(prefix):
                recs = json.loads(line[len(prefix):].rstrip().rstrip(";"))
                df = pd.DataFrame(recs)
                return pd.DataFrame({"key": df["code"].map(_key), "trib": df["trib"], "map_river": df["river"],
                                     "qmean": pd.to_numeric(df["qmean"], errors="coerce")})
    raise ValueError(f"no `{prefix}` line in {html}")


def _key(code) -> str:
    return re.sub(r"\s+", "", str(code)).upper()


@dataclass
class Camels:
    """CAMELS-IND: CWC-reported area, river path and GHI polygon per station."""
    table: pd.DataFrame
    polys: gpd.GeoSeries
    xy: np.ndarray

    @classmethod
    def load(cls, camels_dir, crs) -> Camels | None:
        if camels_dir is None or not Path(camels_dir).exists():
            return None
        d = Path(camels_dir)
        topo = pd.read_csv(d / "attributes_csv" / "camels_ind_topo.csv", dtype={"gauge_id": str})
        name = pd.read_csv(d / "attributes_csv" / "camels_ind_name.csv", dtype={"gauge_id": str})
        t = topo.merge(name, on="gauge_id")
        t["gauge_id"] = t["gauge_id"].str.zfill(5)
        to_xy = Transformer.from_crs(4326, crs, always_xy=True)
        x, y = to_xy.transform(t["cwc_lon"].to_numpy(), t["cwc_lat"].to_numpy())
        t["ghi_x"], t["ghi_y"] = to_xy.transform(t["ghi_lon"].to_numpy(), t["ghi_lat"].to_numpy())
        cat = gpd.read_file(d / "shapefiles_catchment" / "merged" / "all_catchments.shp")
        cat["gauge_id"] = cat["gauge_id"].astype(str).str.zfill(5)
        polys = cat.dissolve("gauge_id").to_crs(crs).geometry
        return cls(t.reset_index(drop=True), polys, np.c_[x, y])

    def match(self, x, y, name, qa: QAConfig) -> dict:
        """Nearest station within camels_max_dist_m, or a name match within camels_name_dist_m."""
        d = np.hypot(self.xy[:, 0] - x, self.xy[:, 1] - y)
        sim = self.table["cwc_site_name"].map(lambda s: SequenceMatcher(None, _norm(s), _norm(name)).ratio())
        near = d <= qa.camels_max_dist_m
        named = (d <= qa.camels_name_dist_m) & (sim.to_numpy() >= 0.75)
        ok = near | named
        if not ok.any():
            return {}
        i = int(np.argmax(np.where(ok, sim.to_numpy() * 2 - d / qa.camels_name_dist_m, -np.inf)))
        r = self.table.iloc[i]
        return {"camels_id": r["gauge_id"], "camels_name": r["cwc_site_name"], "camels_dist_m": float(d[i]),
                "cwc_area_km2": float(r["cwc_area"]), "ghi_area_km2": float(r["ghi_area"]),
                "cwc_river_path": str(r["cwc_river"]), "ghi_x": float(r["ghi_x"]), "ghi_y": float(r["ghi_y"]),
                "camels_poly": self.polys.get(r["gauge_id"])}


# ----------------------------------------------------------------------------------- stream graph
@dataclass
class StreamNet:
    """basin.gpkg `streams` (confluence-to-confluence reaches, drawn upstream -> downstream, uparea at
    the downstream end) as a reach graph; the area along a reach is interpolated from its upstream end."""
    reaches: gpd.GeoDataFrame
    g: nx.DiGraph = field(repr=False)

    @classmethod
    def build(cls, streams: gpd.GeoDataFrame, threshold_km2: float) -> StreamNet:
        r = streams.reset_index(drop=True)
        r = r[r.geometry.geom_type == "LineString"].reset_index(drop=True)
        start = [tuple(np.round(g.coords[0], 1)) for g in r.geometry]
        end = [tuple(np.round(g.coords[-1], 1)) for g in r.geometry]
        by_start: dict = {}
        for i, s in enumerate(start):
            by_start.setdefault(s, []).append(i)
        g = nx.DiGraph()
        g.add_nodes_from(range(len(r)))
        for i, e in enumerate(end):
            for j in by_start.get(e, []):
                if j != i:
                    g.add_edge(i, j)
        a_dn = r["uparea_km2"].to_numpy(float)
        a_up = np.array([sum(a_dn[p] for p in g.predecessors(i)) or threshold_km2 for i in range(len(r))])
        r["a_up"], r["a_dn"] = np.minimum(a_up, a_dn), a_dn
        return cls(r, g)

    def sample(self, center, radius_m, step_m) -> pd.DataFrame:
        """Points every step_m along the reaches within radius_m of `center`: reach, x, y, area, distance."""
        idx = self.reaches.sindex.query(center.buffer(radius_m), predicate="intersects")
        rows = []
        for i in idx:
            geom = self.reaches.geometry.iat[i]
            length = geom.length
            s = np.append(np.arange(0.0, length, step_m), length)
            pts = shapely.line_interpolate_point(geom, s)
            x, y = shapely.get_x(pts), shapely.get_y(pts)
            f = s / length if length else np.zeros_like(s)
            a = self.reaches["a_up"].iat[i] + f * (self.reaches["a_dn"].iat[i] - self.reaches["a_up"].iat[i])
            d = np.hypot(x - center.x, y - center.y)
            keep = d <= radius_m
            rows.append(pd.DataFrame({"reach": i, "x": x[keep], "y": y[keep], "area_km2": a[keep], "d_m": d[keep]}))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
            columns=["reach", "x", "y", "area_km2", "d_m"])

    def locate(self, pt, area_km2) -> tuple[int, float]:
        """The reach of a snapped outlet: among reaches within 50 m, the one whose area there is closest."""
        idx = self.reaches.sindex.query(pt.buffer(50.0), predicate="intersects")
        if not len(idx):
            idx = [int(self.reaches.sindex.nearest(pt, return_all=False)[1][0])]
        best, err = -1, np.inf
        for i in idx:
            geom = self.reaches.geometry.iat[i]
            f = geom.project(pt) / geom.length if geom.length else 0.0
            a = self.reaches["a_up"].iat[i] + f * (self.reaches["a_dn"].iat[i] - self.reaches["a_up"].iat[i])
            e = abs(np.log(max(a, 1e-6) / max(area_km2, 1e-6)))
            if e < err:
                best, err = int(i), e
        return best, err


class RiverNames:
    """CWC River_Network: the river name at a point (nearest reach within max_dist_m)."""

    def __init__(self, path, bounds, crs, pad_m):
        self.ok = path is not None and Path(path).exists()
        if self.ok:
            lines = io.load_lines_near(path, bounds, crs, pad_m)
            self.lines = lines[["rivname", "geometry"]].reset_index(drop=True)

    def at(self, xs, ys, max_dist_m) -> tuple[np.ndarray, np.ndarray]:
        n = len(xs)
        if not self.ok or n == 0:
            return np.full(n, "", object), np.full(n, np.nan)
        pts = shapely.points(np.asarray(xs, float), np.asarray(ys, float))
        (src, tgt), dist = self.lines.sindex.nearest(pts, return_all=False, return_distance=True,
                                                     max_distance=max_dist_m)
        names, dd = np.full(n, "", object), np.full(n, np.nan)
        names[src] = self.lines["rivname"].to_numpy()[tgt]
        dd[src] = dist
        return names, dd


# -------------------------------------------------------------------------------------------- checks
def check_gauges(g: pd.DataFrame, net: StreamNet, rivers: RiverNames, qa: QAConfig) -> pd.DataFrame:
    """C1-C6 per gauge, then C7 across gauges. `g` holds one row per gauge with reported (rx, ry) and
    snapped (sx, sy) points in the working CRS, area_km2, the reference fields and the expected river."""
    rows = []
    out_names, out_d = rivers.at(g["sx"], g["sy"], qa.river_max_dist_m)
    for k, r in enumerate(g.itertuples(index=False)):
        res = {"station_code": r.station_code}
        # C1 area
        err = r.area_km2 / r.ref_area_km2 - 1 if np.isfinite(r.ref_area_km2) and r.ref_area_km2 > 0 else np.nan
        err_ghi = r.area_km2 / r.ghi_area_km2 - 1 if np.isfinite(r.ghi_area_km2) and r.ghi_area_km2 > 0 else np.nan
        res["area_err"], res["area_err_ghi"] = err, err_ghi

        def grade(e):
            if not np.isfinite(e):
                return None
            return FLAG if abs(e) > qa.area_flag else WARN if abs(e) > qa.area_warn else PASS
        g1, g2 = grade(err), grade(err_ghi)
        res["C1"] = "n/a" if g1 is None and g2 is None else min(
            [x for x in (g1, g2) if x], key=[PASS, WARN, FLAG].index)  # the reported OR the GHI area
        res["area_note"] = (f"CWC-reported area differs {err:+.0%}, but the GHI-delineated area agrees "
                            f"({err_ghi:+.1%})" if g1 in (WARN, FLAG) and g2 == PASS else "")
        # C2 IoU
        iou = r.iou
        res["C2"] = "n/a" if not np.isfinite(iou) else (
            FLAG if iou < qa.iou_flag else WARN if iou < qa.iou_warn else PASS)
        # C3 river at the outlet: PASS on the expected river, WARN if only another source's name fits
        res["outlet_river"], res["outlet_river_dist_m"] = out_names[k], out_d[k]
        m = names_match(out_names[k], r.expected_river)
        alt = match_any(out_names[k], [r.river, r.manual_river, r.camels_river])  # any source's name
        res["C3"] = (WARN if not out_names[k] else "n/a" if m is None and alt is None
                     else PASS if m else WARN if alt else FLAG)
        # C4 snap distance
        res["C4"] = FLAG if r.snap_dist_m > qa.snap_flag_m else WARN if r.snap_dist_m > qa.snap_warn_m else PASS
        # C5 a separate branch of comparable size near the reported point
        reach, _ = net.locate(shapely.Point(r.sx, r.sy), r.area_km2)
        anc, desc = nx.ancestors(net.g, reach), nx.descendants(net.g, reach)
        pts = net.sample(shapely.Point(r.rx, r.ry), qa.branch_radius_m, 200.0)
        res["C5"], res["branch_note"] = PASS, ""
        if len(pts):
            pts = pts.loc[pts.groupby("reach")["area_km2"].idxmax()]
            other = pts[~pts["reach"].isin(anc | desc | {reach})]
            other = other[other["area_km2"] >= qa.branch_min_frac * r.area_km2]
            below = pts[pts["reach"].isin(desc) & (pts["area_km2"] >= 1.25 * r.area_km2)]
            notes = []
            if len(other):
                o = other.loc[other["area_km2"].idxmax()]
                notes.append(f"separate branch of {o.area_km2:,.0f} km2 {o.d_m / 1000:.1f} km from the reported point")
            if len(below):
                b = below.loc[below["area_km2"].idxmax()]
                notes.append(f"confluence below the outlet: {b.area_km2:,.0f} km2 {b.d_m / 1000:.1f} km away")
            if notes:
                res["C5"], res["branch_note"] = WARN, "; ".join(notes)
        # C6 water balance. A record under min_record_years (often monsoon months only) inflates the
        # runoff ratio, so there a high ratio is only a WARN
        rr = r.runoff_ratio
        tiny = r.area_km2 < qa.tiny_area_km2 and bool(aliases(r.expected_river))
        short = np.isfinite(r.record_years) and r.record_years < qa.min_record_years
        high = np.isfinite(rr) and rr > qa.rr_flag
        res["C6"] = FLAG if (high and not short) or tiny else (
            WARN if np.isfinite(rr) and rr > qa.rr_warn else PASS)
        res["wb_note"] = (f"record of {r.record_years:.1f} years ({r.record_start} to {r.record_end}): runoff "
                          "ratio not representative" if short and np.isfinite(rr) and rr > qa.rr_warn else "")
        # a watershed confirmed by an independent area AND polygon settles C3-C5
        if res["C1"] == PASS and res["C2"] == PASS:
            for c in ("C3", "C4"):
                res[c] = WARN if res[c] == FLAG else res[c]
            if res["C5"] == WARN:
                res["C5"], res["branch_note"] = PASS, res["branch_note"] + " (resolved: area and IoU match)"
        rows.append(res)
    out = pd.DataFrame(rows)
    out["C7"], out["nesting_note"] = PASS, ""
    nest = nesting(g, qa)
    for code, (state, note) in nest.items():
        i = out.index[out["station_code"] == code][0]
        if out.at[i, "C1"] == PASS and out.at[i, "C2"] == PASS and state == WARN:
            note += " (resolved: area and IoU match)"  # a verified watershed: flow drop = regulation / data
            state = PASS
        out.at[i, "C7"] = worst(out.at[i, "C7"], state)
        out.at[i, "nesting_note"] = "; ".join(filter(None, [out.at[i, "nesting_note"], note]))
    checks = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    out["status"] = [overall([s for s in row if s in (PASS, WARN, FLAG)]) for row in out[checks].to_numpy()]
    out["failed"] = [", ".join(c for c, s in zip(checks, row) if s in (WARN, FLAG)) for row in out[checks].to_numpy()]
    return out


def nesting(g: pd.DataFrame, qa: QAConfig) -> dict[str, tuple[str, str]]:
    """C7. Two gauges on one river (CWC network name) should be nested: WARN for one partner that is not,
    FLAG for two or more (the odd one out is the misplaced gauge). Mean flow should not fall below
    flow_drop_warn x the largest gauge upstream (else regulation, a data problem or a wrong branch)."""
    up = {r.station_code: set(filter(None, str(r.upstream_gauges or "").split(";")))
          for r in g.itertuples(index=False)}
    res: dict[str, tuple[str, str]] = {}

    def add(code, state, note):
        s0, n0 = res.get(code, (PASS, ""))
        res[code] = (worst(s0, state), "; ".join(filter(None, [n0, note])))

    recs = list(g.itertuples(index=False))
    partners: dict[str, list[str]] = {r.station_code: [] for r in recs}
    for i, a in enumerate(recs):
        for b in recs[i + 1:]:
            if not names_match(a.label_river, b.label_river):
                continue
            if b.station_code in up[a.station_code] or a.station_code in up[b.station_code]:
                continue
            partners[a.station_code].append(f"{b.station_code} {b.name}")
            partners[b.station_code].append(f"{a.station_code} {a.name}")
    odd = {code for code, p in partners.items() if len(p) >= 2}
    for code, p in partners.items():
        if len(p) >= 2:
            add(code, FLAG, f"not nested with {', '.join(p)} (same river)")
        elif p and p[0].split()[0] not in odd:  # the partner of an odd one out is not suspect itself
            add(code, WARN, f"not nested with {p[0]} (same river)")
    by_code = g.set_index("station_code")

    def long_record(code):
        y = by_code.at[code, "record_years"]
        return not np.isfinite(y) or y >= qa.min_record_years

    for a in recs:
        ups = [c for c in up[a.station_code] if c in by_code.index]
        if not ups:
            continue
        c = max(ups, key=lambda c: by_code.at[c, "area_km2"])
        # containment: the largest gauge upstream is on another river and drains most of this watershed,
        # so the outlet sits on that river (below the confluence), not on the gauge's own river
        frac = by_code.at[c, "area_km2"] / a.area_km2
        if frac >= qa.contain_frac and names_match(by_code.at[c, "label_river"], a.label_river) is False:
            add(a.station_code, WARN, f"contains {c} {by_code.at[c, 'name']} on {by_code.at[c, 'label_river']} "
                                      f"({frac:.0%} of the area): outlet may be on that river, not on "
                                      f"{a.label_river}")
        # mean flow (only between records long enough to compare)
        qa_, qu = a.qmean, by_code.at[c, "qmean"]
        if (long_record(a.station_code) and long_record(c) and np.isfinite(qa_) and np.isfinite(qu) and qu > 0
                and qa_ / qu < qa.flow_drop_warn):
            add(a.station_code, WARN, f"mean flow {qa_:.1f} m3/s is {qa_ / qu:.2f} x upstream {c} "
                                      f"{by_code.at[c, 'name']} ({qu:.1f})")
    return res


# ------------------------------------------------------------------------------------ candidates
def candidates(r, net: StreamNet, rivers: RiverNames, qa: QAConfig, top: int = 5) -> pd.DataFrame:
    """Scored candidate outlets around the reported point; one (best) point per reach."""
    # anchor: the GHI (CAMELS-IND) outlet when known -- an independent DEM snap at 5-decimal precision
    ax, ay = (r.ghi_x, r.ghi_y) if np.isfinite(r.ghi_x) else (r.rx, r.ry)
    for radius in (qa.search_radius_m, qa.search_radius_max_m):
        pts = net.sample(shapely.Point(ax, ay), radius, qa.sample_step_m)
        has_ref = np.isfinite(r.ref_area_km2) and r.ref_area_km2 > 0
        if has_ref and len(pts):
            pts = pts[np.abs(np.log(pts["area_km2"] / r.ref_area_km2)) <= np.log(1 + 2 * qa.accept_area_err)]
        if len(pts):
            break
    if not len(pts):
        return pd.DataFrame()
    names, nd = rivers.at(pts["x"], pts["y"], qa.river_max_dist_m)
    pts["river"] = names
    expected = r.expected_river
    pts["name_ok"] = [names_match(n, expected) for n in names]
    mismatch = pts["name_ok"].map(lambda v: 0.0 if v is None or v else 1.0)
    pts["area_err"] = pts["area_km2"] / r.ref_area_km2 - 1 if has_ref else np.nan
    area_term = np.abs(np.log(pts["area_km2"] / r.ref_area_km2)) if has_ref else 0.0
    pts["score"] = area_term + qa.w_dist * pts["d_m"] / radius + qa.w_name * mismatch
    if not has_ref:  # no reference area: the largest river cell of the expected river, then the nearest
        pts["score"] = pts["score"] - 0.2 * np.log10(pts["area_km2"].clip(lower=1))
    best = pts.loc[pts.groupby("reach")["score"].idxmin()].sort_values("score").head(top)
    lon, lat = Transformer.from_crs(net.reaches.crs, 4326, always_xy=True).transform(best["x"].to_numpy(),
                                                                                      best["y"].to_numpy())
    best = best.assign(lon=lon, lat=lat, radius_m=radius, anchor="GHI outlet" if np.isfinite(r.ghi_x) else "reported")
    best["d_reported_m"] = np.hypot(best["x"] - r.rx, best["y"] - r.ry)
    # would pyhydro's mainstem rule keep this point if given as an override?
    keep = []
    for b in best.itertuples(index=False):
        near = net.sample(shapely.Point(b.x, b.y), qa.snap_radius_m, 200.0)
        amax = near["area_km2"].max() if len(near) else b.area_km2
        keep.append(bool(b.area_km2 >= qa.mainstem_frac * amax))
    best["survives_mainstem_rule"] = keep
    return best.reset_index(drop=True)


# ---------------------------------------------------------------------------------------- driver
def load_manual(path) -> pd.DataFrame:
    cols = ["station_code", "area_km2", "river", "source", "note"]
    if path is None or not Path(path).exists():
        return pd.DataFrame(columns=cols + ["key"])
    m = pd.read_csv(path, dtype={"station_code": str}, comment="#")
    m["key"] = m["station_code"].map(_key)
    return m


def assemble(cfg, binp, qa: QAConfig, map_html, manual_path):
    out_dir = cfg.output.dir / binp.slug
    gpkg = out_dir / "basin.gpkg"
    g = pd.read_csv(out_dir / "gauges" / "gauges.csv", dtype={"station_code": str})
    g = g[g["status"] == "ok"].drop(columns=["status"]).reset_index(drop=True)
    ws = gpd.read_file(gpkg, layer="gauge_watersheds")
    crs = ws.crs
    ws = ws.set_index("station_code").geometry
    net = StreamNet.build(gpd.read_file(gpkg, layer="streams"), qa.stream_threshold_km2)
    bounds = gpd.read_file(gpkg, layer="boundary").total_bounds
    river_shp = binp.root / "river_network_shp" / "River_Network.shp"
    rivers = RiverNames(river_shp, bounds, crs, qa.search_radius_max_m)
    to_xy = Transformer.from_crs(4326, crs, always_xy=True)
    g["rx"], g["ry"] = to_xy.transform(g["lon"].to_numpy(float), g["lat"].to_numpy(float))
    g["sx"], g["sy"] = to_xy.transform(g["snapped_lon"].to_numpy(float), g["snapped_lat"].to_numpy(float))
    g["key"] = g["station_code"].map(_key)
    st = pd.read_csv(binp.stations, dtype={"station_code": str})
    st["key"] = st["station_code"].map(_key)
    st = st.rename(columns={"record_length_years": "record_years"})
    g = g.merge(st[["key", "tributary", "dist_to_river_km", "record_years", "record_start", "record_end"]],
                on="key", how="left")
    mp = read_map_gauges(map_html)
    g = g.merge(mp, on="key", how="left")
    if "qmean" not in g:
        g["qmean"] = np.nan
    camels = Camels.load(binp.camels_dir, crs)
    manual = load_manual(manual_path).set_index("key")
    recs = []
    for r in g.itertuples(index=False):
        c = camels.match(r.rx, r.ry, r.name, qa) if camels is not None else {}
        poly = c.pop("camels_poly", None)
        iou = np.nan
        if poly is not None and r.station_code in ws.index:
            w = ws.loc[r.station_code]
            iou = float(w.intersection(poly).area / w.union(poly).area)
        man = manual.loc[r.key] if r.key in manual.index else None
        ref, src = np.nan, ""
        if man is not None and pd.notna(man.get("area_km2")):  # hand-checked (CWC metadata book) first
            ref, src = float(man["area_km2"]), str(man.get("source", "manual"))
        elif c.get("cwc_area_km2", np.nan) > 0:
            ref, src = c["cwc_area_km2"], f"CAMELS-IND {c['camels_id']} cwc_area"
        cam_river = camels_river(c.get("cwc_river_path", ""))
        man_river = "" if man is None or pd.isna(man.get("river")) else str(man["river"]).strip()
        exp, exp_src = man_river, "manual reference" if man_river else ""
        if not exp and cam_river:
            exp, exp_src = cam_river, "CAMELS-IND cwc_river"
        if not exp:
            exp, exp_src = str(r.river), "CWC River_Network nearest the reported point"
        mlon = np.nan if man is None or pd.isna(man.get("lon")) else float(man["lon"])
        mlat = np.nan if man is None or pd.isna(man.get("lat")) else float(man["lat"])
        recs.append({**c, "iou": iou, "ref_area_km2": ref, "ref_source": src, "expected_river": exp,
                     "camels_river": cam_river, "manual_river": man_river, "manual_lon": mlon, "manual_lat": mlat,
                     "manual_source": "" if man is None or pd.isna(man.get("source")) else str(man["source"]),
                     "label_river": man_river or str(r.river),
                     "expected_river_source": exp_src,
                     "manual_note": "" if man is None or pd.isna(man.get("note")) else str(man["note"]),
                     "action": "" if man is None or pd.isna(man.get("action")) else str(man["action"])})
    g = pd.concat([g.reset_index(drop=True), pd.DataFrame(recs)], axis=1)
    for col in ("camels_id", "camels_name", "cwc_river_path"):
        if col not in g:
            g[col] = ""
    for col in ("camels_dist_m", "cwc_area_km2", "ghi_area_km2", "ghi_x", "ghi_y"):
        if col not in g:
            g[col] = np.nan
    return g, net, rivers


def run(cfg, basin_id: str, qa: QAConfig, map_html=None, manual_path=None, report=None,
        proposed=None, focus: str | None = None) -> dict:
    binp = BasinInputs.load(cfg.ingestion, basin_id)
    qa.stream_threshold_km2 = cfg.streams.threshold_km2
    qa.snap_radius_m, qa.mainstem_frac = cfg.snapping.radius_m, cfg.snapping.mainstem_uparea_frac
    g, net, rivers = assemble(cfg, binp, qa, map_html, manual_path)
    res = check_gauges(g, net, rivers, qa)
    full = g.merge(res, on="station_code")
    cands, props = [], []
    for r in full[full["status"] == FLAG].itertuples(index=False):
        if np.isfinite(r.manual_lon):  # a hand-checked position (e.g. the gauge is in another basin)
            props.append({"station_code": r.station_code, "lon": r.manual_lon, "lat": r.manual_lat,
                          "note": f"hand-checked position, {r.manual_source}; see docs/gauge_snapping_qa.md"})
            continue
        c = candidates(r, net, rivers, qa)
        if not len(c):
            continue
        c.insert(0, "station_code", r.station_code)
        c.insert(1, "rank", np.arange(1, len(c) + 1))
        cands.append(c)
        prop = propose(r, c, qa)
        if prop is not None:
            props.append(prop)
    cand = pd.concat(cands, ignore_index=True) if cands else pd.DataFrame()
    prop = pd.DataFrame(props, columns=["station_code", "lon", "lat", "note"])
    qa_dir = cfg.output.dir / binp.slug / "gauges" / "qa"
    keep = ["station_code", "name", "river", "tributary", "trib", "expected_river", "expected_river_source", "lon",
            "lat", "snapped_lon", "snapped_lat", "snap_dist_m", "area_km2", "ref_area_km2", "ref_source", "area_err",
            "camels_id", "camels_name", "camels_dist_m", "cwc_area_km2", "ghi_area_km2", "cwc_river_path", "iou",
            "outlet_river", "outlet_river_dist_m", "runoff_ratio", "qmean", "upstream_gauges", "branch_note",
            "nesting_note", "wb_note", "area_note", "area_err_ghi", "record_years", "manual_note", "action",
            "C1", "C2", "C3", "C4", "C5", "C6", "C7", "status", "failed"]
    io.write_csv(full[keep], qa_dir / "gauge_qa.csv")
    if len(cand):
        io.write_csv(cand.drop(columns=["x", "y"]), qa_dir / "candidates.csv")
    proposed = Path(proposed or cfg.root / "configs" / "gauge_overrides_proposed.csv")
    io.write_csv(prop, proposed)
    report = Path(report or cfg.root / "docs" / "gauge_snapping_qa.md")
    report.write_text(render_report(binp, full, cand, prop, qa, focus), encoding="utf-8")
    return {"qa": qa_dir / "gauge_qa.csv", "report": report, "proposed": proposed,
            "n_flag": int((full["status"] == FLAG).sum()), "n_warn": int((full["status"] == WARN).sum()),
            "n": len(full)}


def propose(r, c: pd.DataFrame, qa: QAConfig) -> dict | None:
    """The best candidate, if it is a real improvement on the current outlet (needs a reference area)."""
    if not np.isfinite(r.ref_area_km2):
        return None
    if r.C1 == PASS or (np.isfinite(r.iou) and r.iou >= qa.iou_warn):
        return None  # an independent area or polygon already agrees with the current watershed
    b = c.iloc[0]
    cur = abs(r.area_km2 / r.ref_area_km2 - 1)
    if abs(b.area_err) > qa.accept_area_err or abs(b.area_err) >= cur - 0.02 or b.name_ok is False:
        return None
    note = (f"QA proposal: {b.river or 'unnamed reach'}, {b.area_km2:,.0f} km2 vs ref {r.ref_area_km2:,.0f} "
            f"({100 * b.area_err:+.1f} %, was {100 * (r.area_km2 / r.ref_area_km2 - 1):+.1f} %), "
            f"{b.d_m:.0f} m from the {b.anchor} point; ref {r.ref_source}")
    if not b.survives_mainstem_rule:
        note += "; WARNING: a larger river within the snap radius would win the mainstem rule"
    return {"station_code": r.station_code, "lon": round(float(b.lon), 5), "lat": round(float(b.lat), 5),
            "note": note}


# ---------------------------------------------------------------------------------------- report
def _f(v, fmt="{:,.0f}", na="–"):
    return na if v is None or (isinstance(v, float) and not np.isfinite(v)) or v == "" else fmt.format(v)


def render_report(binp, full: pd.DataFrame, cand: pd.DataFrame, prop: pd.DataFrame, qa: QAConfig,
                  focus: str | None = None) -> str:
    n = len(full)
    cnt = full["status"].value_counts()
    L = [f"# Gauge snapping QA: {binp.basin_name} ({binp.basin_id})", "",
         "*Generated by `python -m pyhydro.gauge_qa configs/pyhydro.yaml --basin "
         f"{binp.basin_id}`. Edit the hand-checked references in `configs/gauge_reference_manual.csv`, "
         "not this file.*", "",
         f"{n} snapped gauges: **{cnt.get(FLAG, 0)} FLAG**, {cnt.get(WARN, 0)} WARN, {cnt.get(PASS, 0)} PASS. "
         f"{len(prop)} proposed overrides in `configs/gauge_overrides_proposed.csv` (not applied).", "",
         "## Why gauges land on the wrong stream", "",
         "CWC publishes coordinates to 2 decimals (about ±0.55 km in each direction). pyhydro snaps each "
         "gauge to the largest-river cell within 1.5–3 km of that point (`snapping.py`). Near a confluence, "
         "or where a small stream passes closer than the main river, the snap can choose the wrong branch, "
         "and the watershed, forcings and runoff ratio inherit the error.", "",
         "## Method", "",
         "The checks follow common large-sample practice: compare the delineated catchment with an independent "
         "reported area and polygon, check the river name, then check water balance and nesting. "
         "Flagged gauges are re-snapped by **area-matched snapping**, as in", "",
         "- Lehner (2012), *Derivation of watershed boundaries for GRDC gauging stations based on the HydroSHEDS "
         "drainage network*, GRDC Report 41: search a window around the station for the cell whose upstream area "
         "best matches the reported area, with quality classes by area error;",
         "- Do et al. (2018), *GSIM Part 1*, ESSD 10, 765–785: same idea, candidates ranked on area difference "
         "and distance, with a quality flag per station;",
         "- Burek & Smilovic (2023), *The use of GRDC gauging stations for calibrating large-scale hydrological "
         "models*, ESSD 15, 5163–5182: score = area error + distance on the model network.", "",
         "Reference data:", "",
         "- **CAMELS-IND** (Mangukiya et al.): CWC-reported catchment area `cwc_area`, CWC river path `cwc_river`, "
         "GHI-delineated polygon. Matched by position (≤ 2 km) or by name (≤ 5 km).",
         "- **CWC River_Network** (also drawn in `data_ingestion/viz/streamflow_map.html`): the river name at a point.",
         "- **streamflow_map.html** gauge records: CWC tributary, mean flow (C7).",
         "- **CWC Hydrological Observation Sites metadata book 2025** (open and closed sites, "
         "https://cwc.gov.in/sites/default/files/ho-metadata-book-2025final-publishedsigned.pdf): river, "
         "3-decimal coordinates and catchment area of every CWC site, found by web search and read page by page. "
         "Used for the flagged gauges and those with no CAMELS-IND match, together with other web sources. Kept "
         "in `configs/gauge_reference_manual.csv`, which takes precedence over CAMELS-IND and is cited per gauge "
         "below.",
         "- C1 passes if the area matches **either** the reported area or the GHI-delineated area (CAMELS-IND "
         "`ghi_area`), because CWC-reported areas carry their own errors (see Holehonnur, Airani and Melaganur).",
         "- Candidate search is centred on the GHI outlet when CAMELS-IND has one (5-decimal, already on a DEM "
         "network), else on the reported point.", ""
         "## Checks", "",
         "| # | Check | WARN | FLAG |", "|---|---|---|---|",
         f"| C1 | area vs reference area | {qa.area_warn:.0%}–{qa.area_flag:.0%} | > {qa.area_flag:.0%} |",
         f"| C2 | IoU with the CAMELS-IND polygon | {qa.iou_flag}–{qa.iou_warn} | < {qa.iou_flag} |",
         f"| C3 | river at the outlet (CWC reach ≤ {qa.river_max_dist_m:.0f} m) vs expected river | no reach | "
         "different river |",
         f"| C4 | snap distance | > {qa.snap_warn_m / 1000:.0f} km | > {qa.snap_flag_m / 1000:.0f} km |",
         f"| C5 | another branch ≥ {qa.branch_min_frac:.0%} of the area within {qa.branch_radius_m / 1000:.0f} km, "
         "or a confluence just below | present | – |",
         f"| C6 | runoff ratio; area < {qa.tiny_area_km2:.0f} km2 on a named river | {qa.rr_warn}–{qa.rr_flag} | "
         f"> {qa.rr_flag} or tiny |",
         f"| C7 | same-river gauges nested; Q_mean(down)/Q_mean(up) | ratio < {qa.flow_drop_warn} | not nested |",
         "", "A gauge is **FLAG** if any check FLAGs or two WARN. C5 and the flow-drop part of C7 also fire "
         "on correct gauges (confluences, dams), so they only raise a WARN.", "",
         f"Candidate score = |ln(A / A_ref)| + {qa.w_dist} · d / R + {qa.w_name} · [river ≠ expected], over "
         f"points every {qa.sample_step_m:.0f} m on the 5 km² stream network within R = "
         f"{qa.search_radius_m / 1000:.0f} km (else {qa.search_radius_max_m / 1000:.0f} km), keeping points within "
         f"±{2 * qa.accept_area_err:.0%} of A_ref. A candidate is proposed when its area is within "
         f"±{qa.accept_area_err:.0%} of A_ref and better than the current outlet.", "",
         "## Summary", "",
         "| Code | Name | River (expected) | Area km² | Ref km² | Err | IoU | River at outlet | RR | C1–C7 | Status |",
         "|---|---|---|---:|---:|---:|---:|---|---:|---|---|"]
    order = full.assign(_o=full["status"].map({FLAG: 0, WARN: 1, PASS: 2})).sort_values(["_o", "station_code"])
    for r in order.itertuples(index=False):
        states = " ".join({PASS: "·", WARN: "W", FLAG: "F"}.get(s, "–") for s in
                          (r.C1, r.C2, r.C3, r.C4, r.C5, r.C6, r.C7))
        L.append(f"| {r.station_code} | {r.name} | {r.expected_river} | {_f(r.area_km2)} | {_f(r.ref_area_km2)} | "
                 f"{_f(r.area_err, '{:+.0%}')} | {_f(r.iou, '{:.2f}')} | {r.outlet_river or '–'} | "
                 f"{_f(r.runoff_ratio, '{:.2f}')} | `{states}` | **{r.status}** |" if r.status == FLAG else
                 f"| {r.station_code} | {r.name} | {r.expected_river} | {_f(r.area_km2)} | {_f(r.ref_area_km2)} | "
                 f"{_f(r.area_err, '{:+.0%}')} | {_f(r.iou, '{:.2f}')} | {r.outlet_river or '–'} | "
                 f"{_f(r.runoff_ratio, '{:.2f}')} | `{states}` | {r.status} |")
    L += ["", "`·` pass, `W` warn, `F` flag, `–` not available.", ""]
    flagged = order[order["status"] == FLAG]
    L += ["## Decisions for the flagged gauges", "", "| Code | Name | Problem | Proposed override | Action |",
          "|---|---|---|---|---|"]
    for r in flagged.itertuples(index=False):
        p = prop[prop["station_code"] == r.station_code]
        po = f"`{p.iloc[0].lon}, {p.iloc[0].lat}`" if len(p) else "–"
        L.append(f"| {r.station_code} | {r.name} | {r.failed} | {po} | {r.action or 'review (see below)'} |")
    L.append("")
    if focus:
        fr = order[order["tributary"].fillna("").str.lower() == focus.lower()].sort_values("area_km2")
        L += [f"## {focus} system ({len(fr)} gauges, CWC tributary = {focus})", "",
              "| Code | Name | River | Area km² | Ref km² | Err | Source | Status |",
              "|---|---|---|---:|---:|---:|---|---|"]
        for r in fr.itertuples(index=False):
            L.append(f"| {r.station_code} | {r.name} | {r.expected_river} | {_f(r.area_km2)} | {_f(r.ref_area_km2)} | "
                     f"{_f(r.area_err, '{:+.1%}')} | {r.ref_source or '–'} | {r.status} |")
        L.append("")
    L += ["## Flagged gauges", ""]
    for r in flagged.itertuples(index=False):
        L += flagged_section(r, cand, prop)
    L += ["## Follow-ups", "",
          "1. Review `configs/gauge_overrides_proposed.csv`; copy the accepted rows into "
          "`configs/gauge_overrides.csv`.",
          "2. A proposal marked *larger river within the snap radius* will be undone by the mainstem rule of "
          "`snapping.py` (the largest river within 1.5 km wins). Such gauges need the override to bypass that "
          "rule, e.g. snap overridden gauges to the nearest stream cell.",
          "3. Set `river_network: ../data_ingestion/river_network_shp/River_Network.shp` in `configs/pyhydro.yaml` "
          "so the snap is anchored on the CWC reach (`river_corridor` mode of `snapping.py`).",
          "4. Before re-running Krishna, re-ingest ESA WorldCover (`lulc/esa_worldcover_10m_2021.tif` is missing "
          "locally), then re-run this QA on the new outputs.", ""]
    return "\n".join(L)


def flagged_section(r, cand: pd.DataFrame, prop: pd.DataFrame) -> list[str]:
    L = [f"### {r.station_code} – {r.name} ({r.expected_river})", ""]
    L += [f"- **Failed checks:** {r.failed}",
          f"- **Reported** {r.lat:.4f} N, {r.lon:.4f} E → **snapped** {r.snapped_lat:.4f} N, {r.snapped_lon:.4f} E "
          f"({r.snap_dist_m:,.0f} m)",
          f"- **Area:** delineated {_f(r.area_km2)} km² vs reference {_f(r.ref_area_km2)} km² "
          f"({_f(r.area_err, '{:+.1%}')}; {r.ref_source or 'no reference area'})"]
    if r.area_note:
        L.append(f"- **Area note:** {r.area_note}")
    if isinstance(r.camels_id, str) and r.camels_id:
        L.append(f"- **CAMELS-IND** {r.camels_id} *{r.camels_name}* ({r.camels_dist_m:,.0f} m away): cwc_area "
                 f"{_f(r.cwc_area_km2)}, ghi_area {_f(r.ghi_area_km2)}, river path `{r.cwc_river_path}`, IoU "
                 f"{_f(r.iou, '{:.2f}')}")
    else:
        L.append("- **CAMELS-IND:** no station within 2 km (or by name within 5 km)")
    L.append(f"- **River:** expected *{r.expected_river}* ({r.expected_river_source}); CWC tributary "
             f"*{r.tributary}*; at the outlet *{r.outlet_river or 'no CWC reach within 500 m'}*")
    L.append(f"- **Water balance:** runoff ratio {_f(r.runoff_ratio, '{:.2f}')}, mean flow "
             f"{_f(r.qmean, '{:.1f}')} m³/s")
    if r.wb_note:
        L.append(f"- **Record:** {r.wb_note}")
    if r.branch_note:
        L.append(f"- **Branches:** {r.branch_note}")
    if r.nesting_note:
        L.append(f"- **Nesting:** {r.nesting_note}")
    if r.manual_note:
        L.append(f"- **Sources consulted:** {r.manual_source}. {r.manual_note}")
    if r.action:
        L.append(f"- **Action:** {r.action}")
    c = cand[cand["station_code"] == r.station_code] if len(cand) else cand
    if len(c):
        L += ["", "| # | lat | lon | river (CWC) | area km² | err | dist m | score | survives mainstem rule |",
              "|---:|---:|---:|---|---:|---:|---:|---:|---|"]
        for b in c.itertuples(index=False):
            L.append(f"| {b.rank} | {b.lat:.4f} | {b.lon:.4f} | {b.river or '–'} | {b.area_km2:,.0f} | "
                     f"{_f(b.area_err, '{:+.1%}')} | {b.d_m:,.0f} | {b.score:.2f} | "
                     f"{'yes' if b.survives_mainstem_rule else 'no'} |")
    p = prop[prop["station_code"] == r.station_code]
    L.append("")
    if len(p):
        L.append(f"**Proposed override:** `{p.iloc[0].lon}, {p.iloc[0].lat}`: {p.iloc[0].note}")
    elif not np.isfinite(r.ref_area_km2):
        L.append("**Outcome: needs manual check.** No reference area, so no candidate can be confirmed.")
    elif not r.action:
        L.append("**Outcome:** no candidate improves on the current outlet; the snap is likely right and the "
                 "flag comes from the data (regulation, rating or forcing). Keep the gauge, but review it.")
    L.append("")
    return L


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m pyhydro.gauge_qa", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--basin", required=True)
    p.add_argument("--map-html", default=None, help="default: <ingestion>/viz/streamflow_map.html")
    p.add_argument("--manual", default=None, help="default: configs/gauge_reference_manual.csv")
    p.add_argument("--report", default=None, help="default: docs/gauge_snapping_qa.md")
    p.add_argument("--focus", default=None, help="CWC tributary to tabulate on its own, e.g. Bhima")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    html = Path(args.map_html) if args.map_html else Path(cfg.ingestion) / "viz" / "streamflow_map.html"
    manual = Path(args.manual) if args.manual else cfg.root / "configs" / "gauge_reference_manual.csv"
    out = run(cfg, args.basin, QAConfig(), html, manual, args.report, focus=args.focus)
    print(f"{out['n']} gauges: {out['n_flag']} FLAG, {out['n_warn']} WARN\n-> {out['qa']}\n-> {out['report']}\n"
          f"-> {out['proposed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
