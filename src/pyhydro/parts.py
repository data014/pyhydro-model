"""A basin too large for memory, delineated part by part (docs/delineation.md, "Large basins").

The parts are the basin's CWC sub-basins (`parts.shapefile`), cleaned so they tile the basin
polygon exactly, ordered upstream-first from a coarse D8 of the whole basin, and run one at a
time through `run._run_basin` on windows of ONE basin grid (same CRS, same 30 m cells): a cell
next to a part edge is the same cell in both parts.

A part edge is treated like an upstream gauge already is:

* every terminal pit of a part on an internal part edge drains to its lowest-DEM neighbour in
  the next part (the entry cell); a pit on the basin edge stays a basin outlet;
* the downstream part adds the upstream area along the entry cell's D8 path (gauge snapping,
  streams, terminal outlets, gauge-area check) but builds its units on its LOCAL upstream area,
  as a parent's incremental catchment below an upstream gauge is built today;
* the pit's mini drains to the mini holding the entry cell, so the basin's minis form one DAG;
* a gauge whose watershed reaches into upstream parts gets its attributes from the cells of
  every part it covers (1-D caches), D8 distances shifted along the part chain: the same zonal
  statistics a whole-basin run would compute, not averages of mini rows.

`merge` then writes the usual outputs/<slug>/ layout; the per-part folders stay in parts/.
"""

from __future__ import annotations

import logging
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import rasterio.windows
import shapely
from rasterio.enums import Resampling

from . import __version__, attributes, gauges, inputs_check, io, topology
from .basin import BasinPaths, peak_rss_gb, prepare_grid, read_masked_dem, warp, working_crs, working_grid
from .checks import Gate
from .conditioning import condition
from .config import safe_name
from .forcing import unit_forcings
from .ingestion import BasinInputs

log = logging.getLogger(__name__)

CACHE_KEYS = ("dem", "slope", "distnc")  # per-cell values a gauge spanning parts needs (see Part._gather)
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
AREA_RTOL = 1e-3
WALL_M = 10_000.0  # added to internal-edge cells before the fill
ID_COLS = ["mini_id", "down_mini_id", "terminal_mini_id", "pfaf_code", "gauge_station_code", "station_code",
           "outlet_mini_id", "upstream_mini_ids", "upstream_gauges", "shared_outlet_with",
           "enclosed_by", "basin_id", "camels_gauge_id"]


# ------------------------------------------------------------------------------- the parts
def _pieces(geom) -> list:
    """The polygons of a geometry (lines and points of a make_valid result dropped)."""
    geom = io.polygonal(geom)
    if geom is None:
        return []
    return [g for g in shapely.get_parts(geom) if g.area > 1.0]


def tile(ids: list[int], names: list[str], geoms: list, basin_poly, crs, min_piece_km2: float, gate: Gate,
         what: str) -> gpd.GeoDataFrame:
    """Polygons cleaned to tile `basin_poly` exactly: clipped to the basin, an overlap kept by the larger
    part, gaps and small detached fragments merged into the neighbour with the longest shared border.
    Index = `ids`; columns name, folder, geometry."""
    geoms = [shapely.make_valid(g).intersection(basin_poly) for g in geoms]
    order = sorted(range(len(geoms)), key=lambda i: -geoms[i].area)
    clean, taken, overlap = {}, None, 0.0
    for i in order:
        g = geoms[i] if taken is None else geoms[i].difference(taken)
        overlap += geoms[i].area - g.area
        clean[i] = g
        taken = geoms[i] if taken is None else taken.union(geoms[i])
    orphans = _pieces(basin_poly.difference(taken))
    for i, g in clean.items():
        pieces = sorted(_pieces(g), key=lambda p: -p.area)
        keep = [p for j, p in enumerate(pieces) if j == 0 or p.area / 1e6 >= min_piece_km2]
        orphans += [p for p in pieces if not any(p is k for k in keep)]
        clean[i] = shapely.unary_union(keep) if keep else shapely.Polygon()
    n_orph, a_orph = len(orphans), sum(o.area for o in orphans) / 1e6
    live = [i for i in sorted(clean) if not clean[i].is_empty]
    tree = shapely.STRtree([clean[i] for i in live])
    adopted = {i: [] for i in live}
    for o in orphans:  # to the part with the longest shared border (1 m ring overlap), else the nearest
        ring = o.buffer(1.0)
        hits = [live[j] for j in tree.query(ring, predicate="intersects")]
        shared = {i: ring.intersection(clean[i]).area for i in hits}
        best = max(shared, key=shared.get) if shared else live[int(tree.query_nearest(o)[0])]
        adopted[best].append(o)
    for i, extra in adopted.items():
        if extra:
            clean[i] = shapely.unary_union([clean[i], *extra])
    keep = [i for i in range(len(geoms)) if clean[i].area / 1e6 >= min_piece_km2]
    gate.info(f"{what}_cleaned", f"{len(keep)} parts; {overlap / 1e6:.1f} km2 of overlap removed; {n_orph} gap / "
                                 f"fragment pieces ({a_orph:.1f} km2) merged into a neighbour")
    area = sum(clean[i].area for i in keep)
    gate.check(f"{what}_tile_basin", abs(area / basin_poly.area - 1) <= 1e-3,
               f"parts {area / 1e6:.0f} km2 vs basin {basin_poly.area / 1e6:.0f} km2")
    return gpd.GeoDataFrame({"name": [names[i] for i in keep],
                             "folder": [f"{ids[i]:02d}_{safe_name(names[i])}" for i in keep]},
                            geometry=[clean[i] for i in keep], crs=crs,
                            index=pd.Index([ids[i] for i in keep], name="part"))


def load_parts(path, basin_id: str, basin_poly, crs, min_piece_km2: float, gate: Gate) -> gpd.GeoDataFrame:
    """The basin's CWC sub-basins (Basin_Code, Sub_Basin), cleaned to tile `basin_poly` (working crs)."""
    sub = gpd.read_file(path)
    for col in ("Basin_Code", "Sub_Basin"):
        assert col in sub.columns, f"{path}: no column {col} (have {list(sub.columns)})"
    sub = sub[sub["Basin_Code"].astype(str).str.strip().str.upper() == str(basin_id).strip().upper()]
    assert len(sub), f"{path}: no sub-basin with Basin_Code {basin_id}"
    named = sorted(zip(sub["Sub_Basin"].astype(str).str.strip(), sub.to_crs(crs).geometry), key=lambda t: t[0])
    return tile(list(range(1, len(named) + 1)), [n for n, _ in named], [g for _, g in named], basin_poly, crs,
                min_piece_km2, gate, "cwc_parts")


def _find_cycle(edges) -> list[int] | None:
    adj = {}
    for p, q in edges:
        adj.setdefault(p, []).append(q)
    state, stack = {}, []

    def visit(n):
        state[n] = 1
        stack.append(n)
        for m in adj.get(n, []):
            if state.get(m) == 1:
                return stack[stack.index(m):]
            if m not in state:
                cyc = visit(m)
                if cyc:
                    return cyc
        state[n] = 2
        stack.pop()
        return None

    for n in list(adj):
        if n not in state:
            cyc = visit(n)
            if cyc:
                return cyc
    return None


def refine_parts(cfg, binp, cwc: gpd.GeoDataFrame, basin_ll, basin_poly, crs, work: Path, gate: Gate):
    """(parts on DEM divides, parts upstream-first, {(p, q): km2}).

    A D8 of the whole basin at `parts.dag_resolution_m` finds where each CWC sub-basin's rivers cross
    into another one (crossings draining >= `dag_min_uparea_km2`). Those crossing cells are the parts'
    outlets, like gauges: each cell takes the part of the first outlet on its D8 path, every pit the CWC
    part it lies in. The parts are then incremental catchments, their boundaries on the DEM's divides,
    and every part edge is crossed by flow only at its outlets. A crossing that re-enters its own part is
    not an outlet; a cycle between parts (a river running along a CWC boundary) loses its weakest
    crossings, with a WARN (`parts.order` sets the order by hand)."""
    pc = cfg.parts
    names = dict(zip(cwc.index, cwc["name"]))
    res, fine = pc.dag_resolution_m, cfg.grid.resolution_m
    gcfg = cfg.grid.model_copy(update={"resolution_m": res, "buffer_m": max(cfg.grid.buffer_m, 2 * res)})
    _, transform, w, h, _ = working_grid(basin_ll, gcfg, crs)
    path = work / "dem_dag.tif"
    nodata = cfg.conditioning.nodata
    warp(binp.dem, path, crs, transform, w, h, Resampling.average if res > fine else Resampling.bilinear, "float32",
         nodata)
    dem, _, transform, _ = read_masked_dem(path, basin_poly, nodata)
    log.info("parts: D8 of the whole basin at %g m (%d x %d cells)", res, h, w)
    c = condition(dem, transform, nodata, cfg.conditioning.fill_max_depth, with_slope=False)
    del dem
    flw = c.flw
    up = c.uparea_km2.ravel()
    ds = flw.idxs_ds.astype("int64")
    lab = rasterio.features.rasterize(list(zip(cwc.geometry, cwc.index)), out_shape=(h, w), transform=transform,
                                      fill=0, dtype="int32").ravel()
    pits = flw.idxs_pit.astype("int64")
    pit_lab = lab[pits]
    if (pit_lab == 0).any():  # a pit whose centre misses every CWC polygon: the part of its nearest cell
        for j in np.flatnonzero(pit_lab == 0):
            x, y = flw.xy(np.array([pits[j]]))
            pit_lab[j] = int(cwc.index[int(cwc.distance(shapely.Point(float(x[0]), float(y[0]))).argmin())])
    cand = np.flatnonzero((ds >= 0) & (lab > 0))
    nxt = lab[ds[cand]]
    m = (nxt > 0) & (nxt != lab[cand]) & (up[cand] >= pc.dag_min_uparea_km2)
    outlets = dict(zip(cand[m].tolist(), lab[cand[m]].tolist()))
    n_cand = len(outlets)
    manual = {str(k).strip().upper(): v for k, v in pc.order.items()}.get(str(binp.basin_id).upper())
    while True:
        idxs = np.array(list(outlets) + pits.tolist(), dtype="int64")
        ids = np.array(list(outlets.values()) + pit_lab.tolist(), dtype="uint32")
        labels = flw.basins(idxs=idxs, ids=ids).ravel()
        edges, inner = {}, []
        for o, p in outlets.items():
            q = int(labels[ds[o]])
            if q in (0, p):
                inner.append(o)
            else:
                edges[(p, q)] = max(edges.get((p, q), 0.0), float(up[o]))
        if inner:  # flow that leaves a part and comes back before any other outlet: not an outlet
            for o in inner:
                del outlets[o]
            continue
        cyc = None if manual else _find_cycle(edges)
        if cyc is None:
            break
        pairs = list(zip(cyc, cyc[1:] + cyc[:1]))
        weak = min(pairs, key=lambda e: edges[e])
        gate.check("part_order_acyclic", False,
                   "rivers cross back and forth between " + " -> ".join(names[k] for k in cyc)
                   + f": the crossings {names[weak[0]]} -> {names[weak[1]]} ({edges[weak]:.0f} km2) are not outlets"
                   " (set parts.order to fix the order by hand)", warn_only=True)
        for o in [o for o, p in outlets.items() if p == weak[0] and int(labels[ds[o]]) == weak[1]]:
            del outlets[o]
    ox, oy = flw.xy(np.array(list(outlets), dtype="int64")) if outlets else (np.empty(0), np.empty(0))
    outlet_pts = {}
    for p_, x, y in zip(outlets.values(), ox, oy):
        outlet_pts.setdefault(int(p_), []).append((float(x), float(y)))
    del c, flw
    lab2 = labels.reshape(h, w).astype("int32")
    moved = float(((lab2.ravel() != lab) & (lab > 0)).sum()) * res * res / 1e6
    polys = io.polygonize_labels(lab2, transform, crs).set_index("unit_id")
    present = [int(k) for k in polys.index]
    gone = [names[k] for k in cwc.index if k not in present]
    gate.info("parts_on_divides", f"{len(outlets)} outlets of {n_cand} crossings; {moved:.0f} km2 moved to the part "
                                  f"they drain to at {res:g} m" + (f"; merged into their downstream part: {gone}"
                                                                   if gone else ""))
    parts = tile(present, [names[k] for k in present], [polys.loc[k, "geometry"] for k in present], basin_poly,
                 crs, cfg.parts.min_fragment_km2, gate, "parts")
    path.unlink(missing_ok=True)
    edges = {e: u for e, u in edges.items() if e[0] in parts.index and e[1] in parts.index}
    if manual:
        by_name = {n: k for k, n in zip(parts.index, parts["name"])}
        assert sorted(manual) == sorted(by_name), f"parts.order for {binp.basin_id} must list exactly {sorted(by_name)}"
        order = [by_name[n] for n in manual]
        gate.info("part_order", "manual (parts.order): " + " -> ".join(manual))
        return parts, order, edges, outlet_pts
    order = [int(k) for k in topology.topological_order([p for p, _ in edges], [q for _, q in edges],
                                                        list(parts.index))]
    gate.info("part_order", " -> ".join(names[k] for k in order) + "; outlets "
              + ", ".join(f"{names[p]} > {names[q]} {u:.0f} km2" for (p, q), u in edges.items()))
    return parts, order, edges, outlet_pts


# ------------------------------------------------------------------------- the basin's state
@dataclass
class Link:
    """The outflow of one part's terminal mini into the next part."""

    src_unit: int  # global id of the terminal mini (its outlet is a pit on the part edge)
    src_part: int
    dst_part: int
    x: float  # entry cell centre (basin CRS)
    y: float
    step_m: float  # D8 step from the pit to the entry cell
    src_idx: int = -1  # the pit, flat index on the upstream part's grid
    idx: int = -1  # entry cell, flat index on the downstream part's grid (-1 = not routed)
    area_km2: float = math.nan  # area upstream of src_unit (every part)
    dst_unit: int = 0  # global id of the mini holding the entry cell
    dst_terminal: int = 0  # global id of the terminal mini of dst_unit inside its part
    offset_m: float = math.nan  # flow distance from the pit to the pit of dst_terminal:
    #                             step_m + the entry cell's D8 distance in the downstream part


class Basin:
    """Everything the parts share: the global mini graph, links, polygons, caches."""

    def __init__(self, cfg, binp, parts, order, edges, crs, work: Path, bbox_ll, outlet_pts=None):
        self.cfg, self.binp, self.parts, self.order, self.crs = cfg, binp, parts, order, crs
        self.basin_poly = shapely.unary_union(parts.geometry.values)
        self.rank = {k: i for i, k in enumerate(order)}
        self.edges = set(edges)
        self.work = work
        self.cache_dir = work / "_cache"
        self.bbox_ll = bbox_ll
        self.tree = shapely.STRtree(parts.geometry.values)
        self.part_ids = parts.index.to_numpy()
        self.units: dict[int, dict] = {}
        self.links: list[Link] = []
        self.link_from: dict[int, Link] = {}
        self.polys: dict[int, object] = {}
        self.gauge_of: dict[int, list[str]] = {}  # mini -> the gauges at its outlet
        self.dams: dict[int, pd.DataFrame] = {}
        self.station_part: dict[str, int] = {}
        self.cached: set[int] = set()
        self.records: dict[int, list] = {}  # part -> RecordingZones records of its minis (step 6)
        self.offsets: dict[int, int] = {}  # part -> global id offset of its minis
        self.has_geol = False
        self.unrouted: list[tuple[int, int, float, str]] = []  # (from part, to part, km2, why)
        self.next_offset = 0
        self.seconds: dict[str, dict] = {}
        self.outlet_pts: dict[int, list] = outlet_pts or {}  # part -> its outlet crossings (x, y)
        self.gap_m = 2 * cfg.parts.dag_resolution_m

    def part_at(self, x: float, y: float) -> int:
        """The part holding the point (0 = outside the basin)."""
        hits = self.tree.query(shapely.Point(x, y), predicate="intersects")
        return int(self.part_ids[int(np.min(hits))]) if len(hits) else 0

    def _ups(self) -> dict[int, list[int]]:
        ups = {g: [] for g in self.units}
        for g, u in self.units.items():
            if u["down"] > 0:
                ups[u["down"]].append(g)
        for lk in self.links:
            if lk.dst_unit > 0:
                ups[lk.dst_unit].append(lk.src_unit)
        return ups

    def upstream(self, gid: int) -> list[int]:
        """Every mini draining to `gid`, across parts, itself included (sorted ids)."""
        ups, seen, stack = self._ups(), {gid}, [gid]
        while stack:
            for u in ups[stack.pop()]:
                if u not in seen:
                    seen.add(u)
                    stack.append(u)
        return sorted(seen)

    def area_upstream(self, gid: int) -> float:
        return float(sum(self.units[g]["area"] for g in self.upstream(gid)))

    def needs_cache(self, k: int) -> bool:
        """Part k's cells are needed by a gauge downstream (or inside it): coarse crossings + known links."""
        with_gauges = set(self.station_part.values())
        adj = {}
        for p, q in self.edges | {(lk.src_part, lk.dst_part) for lk in self.links}:
            adj.setdefault(p, set()).add(q)
        seen, stack = {k}, [k]
        while stack:
            for q in adj.get(stack.pop(), ()):
                if q not in seen:
                    seen.add(q)
                    stack.append(q)
        return bool(seen & with_gauges)

    def distance_to(self, terminal: int, k: int, memo: dict) -> float:
        """Flow distance from the pit of part-terminal mini `terminal` to the pit frame of part k (0 inside
        k); NaN if its outflow never reaches k."""
        if terminal in memo:
            return memo[terminal]
        if self.units[terminal]["part"] == k:
            memo[terminal] = 0.0
        else:
            lk = self.link_from.get(terminal)
            memo[terminal] = math.nan if lk is None or lk.dst_unit <= 0 else \
                lk.offset_m + self.distance_to(lk.dst_terminal, k, memo)
        return memo[terminal]

    def distance_to_outlet(self, terminal: int, memo: dict) -> float:
        """Flow distance from the pit of part-terminal mini `terminal` to the basin outlet it reaches."""
        if terminal not in memo:
            lk = self.link_from.get(terminal)
            memo[terminal] = 0.0 if lk is None or lk.dst_unit <= 0 else \
                lk.offset_m + self.distance_to_outlet(lk.dst_terminal, memo)
        return memo[terminal]


class Part:
    """One part's hooks into run._run_basin (see its `part` argument)."""

    def __init__(self, B: Basin, k: int):
        self.B, self.k = B, k
        self.name = B.parts.loc[k, "name"]
        self.folder = B.parts.loc[k, "folder"]
        self.station_codes = {c for c, p in B.station_part.items() if p == k}
        self.unit_offset = B.next_offset
        self.inflows = [lk for lk in B.links if lk.dst_part == k]
        self.inflow_units: set[int] = set()
        self.inside = None
        self.transform = None

    # ---- step 1
    def set_grid(self, inside: np.ndarray, transform) -> None:
        self.inside, self.transform = inside, transform

    def wall_internal_edges(self, dem: np.ndarray, nodata: float, gate: Gate) -> np.ndarray:
        """Raise the cells on this part's internal edges by WALL_M, except within `gap_m` of its outlet crossings:
        the fill then routes all water to the part's real outlets. Without the wall, every edge cell is a
        possible outlet, and a flat, noisy river reach would leak back across the edge it entered by.
        Basin-edge cells stay open, as in a whole-basin run. Only the D8 sees the wall; attributes read the
        raw DEM."""
        from scipy.ndimage import binary_dilation

        edge = self.inside & binary_dilation(self.other_parts_mask(), structure=np.ones((3, 3), bool))
        res = abs(self.transform.a)
        rr = int(math.ceil(self.B.gap_m / res))
        inv = ~self.transform
        for x, y in self.B.outlet_pts.get(self.k, []):
            col, row = inv * (x, y)
            r, c = int(math.floor(row)), int(math.floor(col))
            edge[max(r - rr, 0):r + rr + 1, max(c - rr, 0):c + rr + 1] = False
        edge &= dem != nodata
        dem[edge] += WALL_M
        n_gap = len(self.B.outlet_pts.get(self.k, []))
        gate.info("internal_edge_walled", f"{int(edge.sum())} internal-edge cells walled; {n_gap} outlet gap(s) "
                                          f"of {self.B.gap_m:g} m")
        return dem

    def other_parts_mask(self) -> np.ndarray:
        """Cells of this part's grid that lie in another part of the basin."""
        basin = rasterio.features.geometry_mask([self.B.basin_poly], out_shape=self.inside.shape,
                                                transform=self.transform, invert=True)
        return basin & ~self.inside

    def inject_inflows(self, flw, uparea_local: np.ndarray, gate: Gate) -> np.ndarray:
        """local upstream area + the area of every upstream part along its entry cell's D8 path."""
        if not self.inflows:
            return uparea_local
        up = uparea_local.copy()
        flat = up.ravel()
        nrow, ncol = up.shape
        inv = ~self.transform
        total = 0.0
        for lk in self.inflows:
            col, row = inv * (lk.x, lk.y)
            r, c = int(math.floor(row)), int(math.floor(col))
            lk.area_km2 = self.B.area_upstream(lk.src_unit)
            if not (0 <= r < nrow and 0 <= c < ncol and self.inside[r, c] and flat[r * ncol + c] > 0):
                self._unrouted(lk, "entry cell outside the part or without D8", gate)
                continue
            lk.idx = r * ncol + c
            path, _ = flw.path(idxs=np.array([lk.idx], dtype="int64"))
            flat[path[0]] += np.float32(lk.area_km2)
            total += lk.area_km2
        gate.info("inflows", f"{sum(lk.idx >= 0 for lk in self.inflows)} inflows from upstream parts, "
                             f"{total:.1f} km2")
        return up

    def _unrouted(self, lk: Link, why: str, gate: Gate) -> None:
        lk.idx = -1
        self.B.unrouted.append((lk.src_part, lk.dst_part, lk.area_km2, why))
        gate.check("inflow_routed", False, f"{lk.area_km2:.1f} km2 from part {lk.src_part}: {why}", warn_only=True)

    # ---- step 2
    def register_units(self, table, chains, partition, flw, dem_path, gate: Gate) -> None:
        """Global ids of this part's minis, the minis receiving the inflows, and this part's exits."""
        B, off = self.B, self.unit_offset
        for r in table.itertuples(index=False):
            B.units[int(r.unit_id) + off] = {
                "part": self.k, "down": int(r.down_id) + off if r.down_id > 0 else -1, "area": float(r.area_km2),
                "terminal": int(chains[r.unit_id][-1]) + off, "mini_id": r.mini_id}
        B.next_offset = off + len(table)
        B.offsets[self.k] = off
        flatp = partition.ravel()
        for lk in self.inflows:
            if lk.idx < 0:
                continue
            u = int(flatp[lk.idx])
            if u <= 0:
                self._unrouted(lk, "entry cell drains to no mini-catchment", gate)
                continue
            lk.dst_unit = u + off
            self.inflow_units.add(u)
        self._exits(table, partition, dem_path, gate)

    def _exits(self, table, partition, dem_path, gate: Gate) -> None:
        """Each terminal mini whose pit lies on an internal part edge drains to its lowest-DEM neighbour in
        another part; a pit next to a cell outside the basin is a basin outlet."""
        B, off = self.B, self.unit_offset
        nrow, ncol = partition.shape
        res = abs(self.transform.a)
        n_out, n_link = 0, 0
        with rasterio.open(dem_path) as src:
            nd = src.nodata
            for t in table[table["down_id"] <= 0].itertuples(index=False):
                r, c = int(t.outlet_row), int(t.outlet_col)
                win = src.read(1, window=rasterio.windows.Window(c - 1, r - 1, 3, 3), boundless=True,
                               fill_value=nd if nd is not None else np.nan).astype("float64")
                best, basin_edge = None, False
                for dr, dc in NEIGHBOURS:
                    rr, cc = r + dr, c + dc
                    if not (0 <= rr < nrow and 0 <= cc < ncol):
                        basin_edge = True
                        break
                    if self.inside[rr, cc]:
                        continue
                    x, y = self.transform * (cc + 0.5, rr + 0.5)
                    q = B.part_at(x, y)
                    if q == 0:
                        basin_edge = True
                        break
                    z = win[dr + 1, dc + 1]
                    if not np.isfinite(z) or (nd is not None and z == nd):
                        continue
                    if best is None or z < best[0]:
                        best = (z, q, x, y, math.hypot(dr, dc) * res)
                if basin_edge or best is None:
                    n_out += 1
                    continue
                gid = int(t.unit_id) + off
                lk = Link(src_unit=gid, src_part=self.k, dst_part=best[1], x=best[2], y=best[3], step_m=best[4],
                          src_idx=r * ncol + c)
                if B.rank[best[1]] < B.rank[self.k]:  # the downstream part has run already
                    lk.area_km2 = B.area_upstream(gid)
                    B.unrouted.append((self.k, best[1], lk.area_km2, "drains into a part run earlier"))
                    gate.check("exit_routed", False, f"mini {t.mini_id} ({lk.area_km2:.1f} km2) drains into part "
                               f"{B.parts.loc[best[1], 'name']}, which ran earlier", warn_only=True)
                    continue
                B.links.append(lk)
                B.link_from[gid] = lk
                n_link += 1
        gate.info("part_exits", f"{n_link} outflows into other parts, {n_out} basin outlets")

    def receives_inflow(self, local_members) -> bool:
        return any(int(u) in self.inflow_units for u in local_members)

    # ---- step 3
    def add_polygons(self, polys) -> None:
        for uid, geom in zip(polys.index, polys.geometry.values):
            self.B.polys[int(uid) + self.unit_offset] = geom

    # ---- step 5
    def exit_steps(self, seg: np.ndarray, stream: np.ndarray) -> None:
        """Stream length of an exit pit: its D8 step into the next part (0 for a pit otherwise)."""
        for lk in self.B.links:
            if lk.src_part == self.k and stream.ravel()[lk.src_idx]:
                seg.ravel()[lk.src_idx] = lk.step_m

    def set_distances(self, distnc: np.ndarray) -> None:
        flat = distnc.ravel()
        for lk in self.inflows:
            if lk.dst_unit > 0:
                lk.offset_m = lk.step_m + float(flat[lk.idx])
                lk.dst_terminal = self.B.units[lk.dst_unit]["terminal"]

    # ---- step 7
    def keep_records(self, records: list[tuple]) -> None:
        """The per-mini statistics of step 6 (attributes.RecordingZones), for gauges spanning parts."""
        self.B.records[self.k] = records

    def write_cache(self, arrays: dict, partition: np.ndarray, dams: pd.DataFrame) -> None:
        """This part's dams and, if a gauge downstream needs them, the DEM, slope and D8 distance of its mini
        cells: the only rasters whose zone statistics (medians, distance to the gauge) are not sums of records."""
        B, off = self.B, self.unit_offset
        B.has_geol = arrays["geol"] is not None
        d = dams.copy()
        d["gid"] = np.where(d["mini"].to_numpy("int64") > 0, d["mini"].to_numpy("int64") + off, 0) if len(d) else []
        B.dams[self.k] = d[d["gid"] > 0][["CAP_MCM", "YEAR", "MAIN_USE", "gid"]] if len(d) else \
            pd.DataFrame(columns=["CAP_MCM", "YEAR", "MAIN_USE", "gid"])
        if not B.needs_cache(self.k):
            return
        folder = B.cache_dir / self.folder
        folder.mkdir(parents=True, exist_ok=True)
        sel = np.flatnonzero(partition.ravel() > 0)
        np.save(folder / "mini.npy", (partition.ravel()[sel] + off).astype("int32"))
        for key in CACHE_KEYS:
            np.save(folder / f"{key}.npy", arrays[key].ravel()[sel].astype("float32"))
        B.cached.add(self.k)

    def _gather(self, members: list[int]):
        """(arrays for `describe`, number of cells, replay records, dams with unit_id 1) of the watershed made
        of `members` (every part). DEM, slope and D8 distance (shifted into this part's frame) are the real
        cells; every other raster is a 1-value placeholder whose statistics come from the records."""
        B = self.B
        flag = np.zeros(B.next_offset + 1, dtype=bool)
        flag[members] = True
        memo = {}
        shift = np.zeros(B.next_offset + 1, dtype="float32")
        for g in members:
            dist = B.distance_to(B.units[g]["terminal"], self.k, memo)
            assert np.isfinite(dist), f"mini {B.units[g]['mini_id']} does not drain into part {self.name}"
            shift[g] = dist
        parts_in = sorted({B.units[g]["part"] for g in members})
        folders, masks, n = {}, {}, 0
        for p in parts_in:
            assert p in B.cached, f"cells of part {B.parts.loc[p, 'name']} were not cached"
            folders[p] = B.cache_dir / B.parts.loc[p, "folder"]
            masks[p] = flag[np.load(folders[p] / "mini.npy", mmap_mode="r")]
            n += int(masks[p].sum())
        a = {}
        for key in CACHE_KEYS:
            out, i = np.empty(n, dtype="float32"), 0
            for p in parts_in:
                v = np.load(folders[p] / f"{key}.npy", mmap_mode="r")[masks[p]]
                if key == "distnc":
                    v += shift[np.load(folders[p] / "mini.npy", mmap_mode="r")[masks[p]]]
                out[i:i + v.size] = v
                i += v.size
                del v
            a[key] = out
        a.update({"seg": np.zeros(1, "float32"), "lulc": np.zeros(1, "uint8"), "hsg": np.zeros(1, "uint8"),
                  "smu": np.zeros(1, "uint16"),
                  "geol": {"perm": np.zeros(1, "float32"), "poro": np.zeros(1, "float32"),
                           "cls": np.full(1, -1, "int32")} if B.has_geol else None})
        idx = {p: np.array([g - B.offsets[p] - 1 for g in members if B.units[g]["part"] == p], dtype="int64")
               for p in parts_in}
        ref = B.records[parts_in[0]]
        assert all(len(B.records[p]) == len(ref) for p in parts_in), "parts recorded different attribute calls"
        records = [(kind, np.concatenate([B.records[p][j][1][idx[p]] for p in parts_in]),
                    np.concatenate([B.records[p][j][2][idx[p]] for p in parts_in]))
                   for j, (kind, _, _) in enumerate(ref)]
        dams = pd.concat([B.dams[p] for p in parts_in if p in B.dams], ignore_index=True)
        dams = dams.assign(unit_id=flag[dams["gid"].to_numpy("int64")].astype(int)) if len(dams) else \
            dams.assign(unit_id=pd.Series(dtype=int))
        return a, n, records, dams[dams["unit_id"] > 0]

    def cross_gauges(self, cross_rows, members, unit_of_idx, gauge_of_unit, cross_up, outlet_vals, static, gc,
                     to_ll, out) -> dict:
        """Gauges whose watershed spans parts: global members, area check, watershed polygon, forcing and
        exact attributes from the cells of every part. Returns {code: (watershed polygon, forcing)}."""
        from .run import describe, gauge_outlets, gauge_record

        B, off = self.B, self.unit_offset
        for u, codes in gauge_of_unit.items():
            B.gauge_of[int(u) + off] = codes
        if cross_rows.empty:
            return {}
        g_g = gc["gate"]
        todo = []
        for r in cross_rows.itertuples(index=False):
            gid = int(unit_of_idx[int(r.outlet_idx)]) + off
            mem = B.upstream(gid)
            area = float(sum(B.units[g]["area"] for g in mem))
            up = cross_up[r.station_code]
            g_g.check("gauge_area_equals_uparea", abs(area / up - 1) <= AREA_RTOL,
                      f"{r.station_code}: {area:.2f} km2 of minis in {len({B.units[g]['part'] for g in mem})} parts "
                      f"vs {up:.2f} km2 D8 upstream area with inflows")
            todo.append((r, gid, mem, area, shapely.unary_union([B.polys[g] for g in mem])))
        fpolys = gpd.GeoDataFrame({"unit_id": np.arange(1, len(todo) + 1)}, geometry=[t[4] for t in todo], crs=B.crs)
        forc = unit_forcings(fpolys, gc["binp"], gc["index"], g_g, B.bbox_ll)
        done = {}
        for i, (r, gid, mem, area, ws) in enumerate(todo):
            code = r.station_code
            t0 = time.time()
            a, n_cells, records, dams = self._gather(mem)
            elev, dist = outlet_vals[code]
            outlets = gauge_outlets(area, r, ws, to_ll, elev, dist)
            groups = describe(attributes.ReplayZone(records, n_cells), a, outlets, dams, static)
            del a
            up_g = sorted(c for g in mem if g != gid for c in B.gauge_of.get(g, []))
            gauge_record(gc, r, groups, area, len(mem), ws, B.units[gid]["mini_id"],
                         [B.units[g]["mini_id"] for g in mem], up_g, forc[i + 1], out)
            done[code] = (ws, forc[i + 1])
            log.info("cross-part gauge %s: %d minis in %d parts, %.0f km2 (%.0f s)", code, len(mem),
                     len({B.units[g]['part'] for g in mem}), area, time.time() - t0)
        return done


# ---------------------------------------------------------------------------- the run
def _stations(B: Basin, gate: Gate) -> None:
    """Each station to the part holding it; WARN when it sits near an internal part edge."""
    st = gauges.load_stations(B.binp, B.cfg.gauge_overrides, B.cfg.extra_stations)
    pts = gpd.GeoSeries(gpd.points_from_xy(st["lon"].astype(float), st["lat"].astype(float)), crs=4326).to_crs(B.crs)
    radius = B.cfg.snapping.radius_max_m
    for code, p in zip(st["station_code"], pts.values):
        k = B.part_at(p.x, p.y)
        if not k:
            continue
        B.station_part[code] = k
        near = [int(B.part_ids[i]) for i in B.tree.query(p.buffer(radius), predicate="intersects")]
        others = [q for q in near if q != k]
        if others:
            gate.check("gauge_near_part_boundary", False,
                       f"{code}: within {radius:.0f} m of part(s) {[B.parts.loc[q, 'name'] for q in others]} "
                       f"(assigned to {B.parts.loc[k, 'name']}); check its snap, configs/gauge_overrides.csv",
                       warn_only=True)


def run_parts(cfg, basin_id: str, save_rasters: bool = False) -> Path:
    """Delineate one basin part by part, then merge into outputs/<slug>/. Returns that folder."""
    from .run import _run_basin

    t0 = time.time()
    binp = BasinInputs.load(cfg.ingestion, basin_id)
    paths = BasinPaths(cfg.output.dir / binp.slug)
    work = paths.root / "parts"
    paths.root.mkdir(parents=True, exist_ok=True)
    for old in (paths.attributes, paths.forcings, paths.gauges, paths.gpkg, paths.rasters, work):
        shutil.rmtree(old, ignore_errors=True) if old.is_dir() else old.unlink(missing_ok=True)
    work.mkdir(parents=True)
    g_in, g_p = Gate("inputs"), Gate("parts")
    frames = []
    B = None
    try:
        _, poly_ll = inputs_check.run_checks(cfg, binp, g_in)
        g_in.raise_on_fail()
        basin_ll = poly_ll.geometry.iloc[0]
        crs = working_crs(basin_ll, cfg.grid.crs)
        basin_poly = gpd.GeoSeries([basin_ll], crs=4326).to_crs(crs).iloc[0]
        assert cfg.parts.shapefile is not None, "parts.shapefile is not set in the config"
        cwc = load_parts(cfg.parts.shapefile, binp.basin_id, basin_poly, crs, cfg.parts.min_fragment_km2, g_p)
        parts, order, edges, outlet_pts = refine_parts(cfg, binp, cwc, basin_ll, basin_poly, crs, work, g_p)
        g_p.raise_on_fail()
        B = Basin(cfg, binp, parts, order, edges, crs, work, tuple(poly_ll.total_bounds), outlet_pts)
        _stations(B, g_p)
        res = cfg.grid.resolution_m
        pcfg = cfg.model_copy(deep=True)
        pcfg.grid.buffer_m = max(cfg.grid.buffer_m, 3 * res)  # every edge pit has its 8 neighbours on the grid
        for k in order:
            part = Part(B, k)
            tp = time.time()
            log.info("=== part %s (%d of %d) ===", part.name, order.index(k) + 1, len(order))
            ppaths = BasinPaths(work / part.folder)
            pg = [Gate(f"inputs[{part.folder}]"), Gate(f"basin[{part.folder}]"), Gate(f"gauges[{part.folder}]")]
            info = {}
            try:
                part_ll = gpd.GeoSeries([parts.loc[k, "geometry"]], crs=crs).to_crs(4326).iloc[0]
                grid = prepare_grid(binp, pcfg, ppaths, part_ll, crs)
                grid = grid[:4] + (parts.loc[k, "geometry"],)  # the cleaned part polygon, exactly
                inputs_check.check_prepared(pcfg, binp, ppaths, grid[4], pg[0])
                pg[0].raise_on_fail()
                info["prepare_s"] = round(time.time() - tp, 1)
                _run_basin(pcfg, binp, ppaths, poly_ll, grid, pg, save_rasters, info, part=part)
            finally:
                frames += [g.frame() for g in pg]
                io.write_csv(pd.concat([g.frame() for g in pg], ignore_index=True), ppaths.checks)
                if not save_rasters:
                    shutil.rmtree(ppaths.rasters, ignore_errors=True)
            info["total_s"] = round(time.time() - tp, 1)
            info["peak_rss_gb"] = round(peak_rss_gb(), 3)
            B.seconds[part.folder] = info
            for g in pg:
                g.raise_on_fail()
        unrouted = sum(u[2] for u in B.unrouted if np.isfinite(u[2]))
        total = sum(u["area"] for u in B.units.values())
        g_p.check("part_outflow_routed", not B.unrouted,  # WARN while small, FAIL above parts.max_unrouted_frac
                  f"{unrouted:.1f} km2 of part outflow not routed into the next part ({100 * unrouted / total:.3f} % "
                  f"of the minis' {total:.0f} km2)" + "".join(f"; {B.parts.loc[a, 'name']} -> {B.parts.loc[b, 'name']}"
                                                              f" {x:.1f} km2 ({w})" for a, b, x, w in B.unrouted),
                  warn_only=unrouted <= cfg.parts.max_unrouted_frac * total)
        g_p.raise_on_fail()
        merge(B, paths, basin_poly, g_p, save_rasters)
    finally:
        checks = pd.concat([g_in.frame(), g_p.frame()] + frames, ignore_index=True)
        io.write_csv(checks, paths.checks)
        if B is not None:
            shutil.rmtree(B.cache_dir, ignore_errors=True)
    run_json = io.read_json(paths.run_json)
    run_json.update({"seconds": {"total": round(time.time() - t0, 1)}, "peak_rss_gb": round(peak_rss_gb(), 3),
                     "parts": B.seconds})
    io.write_json(run_json, paths.run_json)
    for g in (g_in, g_p):
        g.raise_on_fail()
    log.info("basin %s done by parts in %.0f s (peak %.2f GB) -> %s", binp.slug, time.time() - t0, peak_rss_gb(),
             paths.root)
    return paths.root


# ---------------------------------------------------------------------------- merge
def _read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    head = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, dtype={c: str for c in ID_COLS if c in head})


def merge(B: Basin, paths: BasinPaths, basin_poly, gate: Gate, save_rasters: bool) -> None:
    """The per-part outputs as one basin: the global down links, terminal minis, upstream areas and
    distances to the basin outlet replace the per-part ones."""
    from .run import flag_enclosed

    binp, cfg = B.binp, B.cfg
    down = {g: u["down"] for g, u in B.units.items()}
    for lk in B.links:
        if lk.dst_unit > 0:
            down[lk.src_unit] = lk.dst_unit
    gids = sorted(B.units)
    src = np.array([g for g in gids if down[g] > 0], dtype="int64")
    tgt = np.array([down[g] for g in src], dtype="int64")
    try:
        upa = topology.accumulate_upstream(np.array([B.units[g]["area"] for g in gids]), src, tgt, gids)
        gate.check("graph_is_dag", True, f"{len(gids)} minis, {len(src)} edges, "
                                         f"{sum(lk.dst_unit > 0 for lk in B.links)} across parts")
    except AssertionError as e:
        gate.check("graph_is_dag", False, str(e))
        gate.raise_on_fail()
    mid = {g: B.units[g]["mini_id"] for g in gids}
    chains = topology.downstream_chains(down)
    n_up = pd.Series(tgt).value_counts()
    memo = {}
    add_km = {mid[g]: B.distance_to_outlet(B.units[g]["terminal"], memo) / 1000.0 for g in gids}
    fix = pd.DataFrame({"mini_id": [mid[g] for g in gids],
                        "down_mini_id": [mid.get(down[g], "") if down[g] > 0 else "" for g in gids],
                        "terminal_mini_id": [mid[chains[g][-1]] for g in gids],
                        "uparea_km2": upa, "n_upstream_minis": [int(n_up.get(g, 0)) for g in gids]})
    fix = fix.set_index("mini_id")

    dirs = [B.work / B.parts.loc[k, "folder"] for k in B.order]
    paths.attributes.mkdir(parents=True, exist_ok=True)
    for grp in ("name", "topo", "clim", "land", "soil", "geol", "anth"):
        df = pd.concat([d for d in (_read(p / "attributes" / f"{grp}.csv") for p in dirs) if d is not None],
                       ignore_index=True)
        f = fix.loc[df["mini_id"]]
        if grp == "name":
            df["terminal_mini_id"] = f["terminal_mini_id"].to_numpy()
        if grp == "topo":
            df["uparea_km2"] = f["uparea_km2"].to_numpy()
            df["dist_to_outlet_km"] = df["dist_to_outlet_km"] + df["mini_id"].map(add_km).to_numpy()
            df["down_mini_id"] = f["down_mini_id"].to_numpy()
            df["n_upstream_minis"] = f["n_upstream_minis"].to_numpy()
            df["is_headwater"] = df["n_upstream_minis"] == 0
        io.write_csv(df, paths.attributes / f"{grp}.csv")

    paths.forcings.mkdir(parents=True, exist_ok=True)
    gdir = paths.gauges
    (gdir / "forcings").mkdir(parents=True, exist_ok=True)
    for p in dirs:
        for fp in (p / "forcings").glob("*.csv"):
            shutil.move(str(fp), paths.forcings / fp.name)
        for fp in (p / "gauges" / "forcings").glob("*.csv"):
            shutil.move(str(fp), gdir / "forcings" / fp.name)

    # gauges: every station of the basin's list, those in no part are outside the basin
    gtabs = [d for d in (_read(p / "gauges" / "gauges.csv") for p in dirs) if d is not None]
    table_g = pd.concat(gtabs, ignore_index=True)
    st = gauges.load_stations(binp, cfg.gauge_overrides, cfg.extra_stations)
    rest = st[~st["station_code"].isin(table_g["station_code"])]
    if len(rest):
        out = rest[[c for c in ("station_code", "name", "river", "lon", "lat", "overridden", "override_note",
                                "confirmed")
                    if c in rest.columns]].assign(status="outside_basin")
        table_g = pd.concat([table_g, out], ignore_index=True)
    order = {c: i for i, c in enumerate(st["station_code"])}
    table_g = table_g.sort_values("station_code", key=lambda s: s.map(order)).reset_index(drop=True)
    table_g = gauges.add_local_area(table_g)
    enclosed, table_g = flag_enclosed(pd.Series({mid[g]: B.polys[g] for g in gids}), table_g, gate)
    io.write_csv(table_g, gdir / "gauges.csv")
    gauge_add = {r.station_code: add_km.get(r.outlet_mini_id, 0.0) for r in table_g.itertuples(index=False)
                 if r.status == "ok"}
    (gdir / "attributes").mkdir(exist_ok=True)
    for grp in ("name", "topo", "clim", "hydro", "land", "soil", "geol", "anth"):
        rows = [d for d in (_read(p / "gauges" / "attributes" / f"{grp}.csv") for p in dirs) if d is not None]
        if rows:
            df = pd.concat(rows, ignore_index=True)
            if grp == "topo":
                df["dist_to_outlet_km"] = df["dist_to_outlet_km"] + df["station_code"].map(gauge_add).to_numpy()
            io.write_csv(df, gdir / "attributes" / f"{grp}.csv")
    flows = [pd.read_csv(p / "gauges" / "streamflow.csv") for p in dirs if (p / "gauges" / "streamflow.csv").exists()]
    if flows:
        q = flows[0]
        for f in flows[1:]:
            q = q.merge(f, on=["year", "month", "day"], how="outer")
        io.write_csv(q, gdir / "streamflow.csv")

    # geometry
    layers = {}
    for name in ("mini_catchments", "streams", "outlets", "gauges", "gauge_watersheds"):
        parts_l = []
        for p in dirs:
            if (p / "basin.gpkg").exists():
                g = gpd.read_file(p / "basin.gpkg", layer=name)
                if len(g):
                    parts_l.append(g)
        layers[name] = gpd.GeoDataFrame(pd.concat(parts_l, ignore_index=True), crs=B.crs) if parts_l else \
            gpd.GeoDataFrame(geometry=[], crs=B.crs)
    for name in ("mini_catchments", "outlets"):
        g = layers[name]
        g["mini_id"] = g["mini_id"].astype(str)
        f = fix.loc[g["mini_id"]]
        for col in ("down_mini_id", "terminal_mini_id", "uparea_km2"):
            g[col] = f[col].to_numpy()
    layers["mini_catchments"]["enclosed_by"] = [enclosed.get(m, "") for m in layers["mini_catchments"]["mini_id"]]
    for col in ("local_area_km2", "enclosed_by"):
        if len(layers["gauges"]) and col in table_g.columns:
            layers["gauges"][col] = layers["gauges"]["station_code"].map(table_g.set_index("station_code")[col])
    layers["boundary"] = gpd.GeoDataFrame({"basin_id": [binp.basin_id], "basin_name": [binp.basin_name]},
                                          geometry=[basin_poly], crs=B.crs)
    layers["parts"] = gpd.GeoDataFrame({"part": list(B.parts.index), "name": B.parts["name"].tolist()},
                                       geometry=B.parts.geometry.values, crs=B.crs)
    io.write_gpkg_layers({k: layers[k] for k in ("boundary", "parts", "mini_catchments", "streams", "outlets",
                                                 "gauges", "gauge_watersheds")}, paths.gpkg)
    ok = int((table_g["status"] == "ok").sum())
    io.write_json({
        "basin": binp.slug, "basin_id": binp.basin_id, "basin_name": binp.basin_name, "pyhydro": __version__,
        "ingestion": str(binp.root), "delineation": "parts",
        "parts": [{"part": int(k), "name": B.parts.loc[k, "name"], "folder": B.parts.loc[k, "folder"],
                   "area_km2": round(B.parts.loc[k, "geometry"].area / 1e6, 3)} for k in B.order],
        "links": [{"from_mini": mid[lk.src_unit], "to_mini": mid.get(lk.dst_unit, ""), "inflow_km2": lk.area_km2,
                   "from_part": int(lk.src_part), "to_part": int(lk.dst_part)} for lk in B.links],
        "crs_wkt": B.crs.to_wkt(), "cell_km2": cfg.grid.resolution_m ** 2 / 1e6,
        "n_minis": len(gids), "n_stations": len(table_g), "n_gauges_ok": ok, "save_rasters": save_rasters,
        "config": cfg.model_dump(mode="json"),
    }, paths.run_json)
    gate.info("merged", f"{len(gids)} minis, {ok} gauges ok, {len(B.links)} links between parts")
