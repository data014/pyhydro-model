"""Layer 3. The unit graph: down_id edges, ordering, closures, accumulation.

Edges point downstream; down_id = -1 marks a terminal unit. The graph must be a DAG
(ported from scripts/stage4_dataset/dataset_common.py and master_final/build.py).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
import shapely

ENCLOSED_FRAC = 0.9  # a unit sharing more of its border than this with one neighbour is "enclosed"


def edges(units: pd.DataFrame, id_col: str = "unit_id", down_col: str = "down_id"):
    """(sources, targets) arrays of the edges unit -> downstream unit."""
    has = units[down_col].to_numpy() > 0
    return units[id_col].to_numpy("int64")[has], units[down_col].to_numpy("int64")[has]


def upstream_index(sources, targets, nodes) -> dict[int, list[int]]:
    """{node: sorted direct upstream nodes}."""
    ups = {int(n): [] for n in nodes}
    for s, t in zip(sources, targets):
        ups[int(t)].append(int(s))
    return {k: sorted(v) for k, v in ups.items()}


def topological_order(sources, targets, nodes) -> np.ndarray:
    """Nodes upstream before downstream (Kahn, ties by ascending id). Raises on a cycle."""
    nodes = [int(n) for n in nodes]
    indeg = {n: 0 for n in nodes}
    adj = {n: [] for n in nodes}
    for s, t in zip(sources, targets):
        adj[int(s)].append(int(t))
        indeg[int(t)] += 1
    import heapq

    ready = [n for n, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        n = heapq.heappop(ready)
        order.append(n)
        for m in adj[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                heapq.heappush(ready, m)
    assert len(order) == len(nodes), (
        f"topological sort covered {len(order)} of {len(nodes)} nodes: the graph has a cycle")
    return np.array(order, dtype="int64")


def accumulate_upstream(values, sources, targets, nodes, include_self: bool = True) -> np.ndarray:
    """result[n] = values[n] + sum(result[u] for u draining into n), in topological order."""
    own = {int(n): v for n, v in zip(nodes, values)}
    ups = upstream_index(sources, targets, nodes)
    out = {}
    for n in topological_order(sources, targets, nodes):
        n = int(n)
        out[n] = own[n] + sum(out[u] for u in ups[n])
    total = np.array([out[int(n)] for n in nodes])
    if include_self:
        return total
    return total - np.array([own[int(n)] for n in nodes])


def closures(sources, targets, nodes) -> dict[int, frozenset]:
    """{node: frozenset of nodes draining to it, itself included}."""
    ups = upstream_index(sources, targets, nodes)
    out = {}
    for n in topological_order(sources, targets, nodes):
        n = int(n)
        s = {n}
        for u in ups[n]:
            s |= out[u]
        out[n] = frozenset(s)
    return out


def downstream_chains(down: dict[int, int]) -> dict[int, list[int]]:
    """{node: [node, its downstream, ..., terminal]} from a down_id map (-1 = none)."""
    chains = {}
    for m in down:
        chain, cur = [], m
        while cur != -1:
            assert cur not in chain, f"cycle in down_id at {cur}"
            chain.append(cur)
            cur = down.get(cur, -1)
        chains[m] = chain
    return chains


def upstream_of(unit_id: int, sources, targets, nodes) -> list[int]:
    """Every unit draining to `unit_id`, itself included, upstream-first."""
    ups = upstream_index(sources, targets, nodes)
    seen, stack = {int(unit_id)}, [int(unit_id)]
    while stack:
        for u in ups[stack.pop()]:
            if u not in seen:
                seen.add(u)
                stack.append(u)
    order = topological_order(sources, targets, nodes)
    return [int(n) for n in order if int(n) in seen]


def check_graph(units: pd.DataFrame, gate, uparea_at_outlet: Iterable[float] | None = None,
                rel_tol: float = 1e-3) -> None:
    """DAG, id uniqueness, down_id validity, and graph area vs D8 accumulation."""
    ids = units["unit_id"].to_numpy("int64")
    gate.check("unit_ids_unique", len(set(ids)) == len(ids), f"{len(ids)} units")
    src, tgt = edges(units)
    gate.check("down_id_valid", set(tgt) <= set(ids), f"{len(set(tgt) - set(ids))} unknown targets")
    try:
        topological_order(src, tgt, ids)
        gate.check("graph_is_dag", True, f"{len(src)} edges")
    except AssertionError as e:
        gate.check("graph_is_dag", False, str(e))
        return
    n_term = int((units["down_id"] <= 0).sum())
    gate.info("terminal_units", n_term)
    if uparea_at_outlet is not None:
        full = units["full_area_km2"].to_numpy("float64")
        acc = np.asarray(list(uparea_at_outlet), dtype="float64")
        rel = np.abs(full / acc - 1)
        gate.check("graph_area_matches_d8_accumulation", rel.max() <= rel_tol,
                   f"max relative difference {rel.max():.2e} (tolerance {rel_tol:g})")


def enclosed_by(polys: pd.Series, frac: float = ENCLOSED_FRAC) -> dict:
    """{unit: neighbour} of the units that share more than `frac` of their border with that one neighbour: an
    "island" in it. `polys`: unit -> polygon, all cut from one grid, so that shared borders coincide."""
    border = shapely.boundary(polys.to_numpy())
    length = shapely.length(border)
    a, b = shapely.STRtree(border).query(border, predicate="intersects")
    a, b = a[a < b], b[a < b]
    shared = shapely.length(shapely.intersection(border[a], border[b]))
    ids = polys.index.to_numpy()
    out = {}
    for i, j in ((a, b), (b, a)):
        hit = shared > frac * length[i]
        out.update(zip(ids[i[hit]].tolist(), ids[j[hit]].tolist()))
    return out
