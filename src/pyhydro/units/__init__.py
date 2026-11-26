"""Mini-catchments: pour points (pfafstetter | reach), the partition raster and the unit graph.

`pour_points` runs the configured method inside every parent's incremental catchment (a parent is
a terminal outlet of the basin or a CWC gauge, so every gauge is a unit outlet);
`build_units` turns the kept pour points into the partition and the unit table. Unit ids rank
the pour points by D8 upstream area, largest first, so unit 1 is the basin outlet. down_id is
the label of the cell just below a unit's outlet: one multi-outlet `basins` call labels each
cell with the first pour point on its D8 path, so this is the next unit downstream without
walking any path; -1 where flow leaves the basin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.ndimage

from .. import topology
from . import pfafstetter, reach

OUTLET_COLS = [
    "parent_id", "station_code", "pfaf_id", "code", "code_str", "depth", "outlet_idx", "outlet_row", "outlet_col",
    "outlet_x", "outlet_y", "local_uparea_km2", "dem_uparea_km2", "is_parent_outlet", "status", "reject_reason",
]

UNIT_COLS = [
    "unit_id", "pfaf_code", "gauge_station_code", "area_km2", "uparea_km2", "outlet_x", "outlet_y",
    "outlet_row", "outlet_col", "down_id", "down_row", "down_col", "n_upstream_units", "is_headwater",
    "bbox_row0", "bbox_col0", "bbox_row1", "bbox_col1",
]

METHODS = {"pfafstetter": pfafstetter.process_parent, "reach": reach.process_parent}


def resolve_duplicates(records: list[dict]) -> int:
    """Two kept pour points on one cell: the parent outlet wins, else the larger local uparea."""
    by_cell: dict[int, list[dict]] = {}
    for rec in records:
        if rec["status"] == "kept":
            by_cell.setdefault(rec["outlet_idx"], []).append(rec)
    n = 0
    for recs in by_cell.values():
        if len(recs) > 1:
            recs.sort(key=lambda r: (not r["is_parent_outlet"], -r["local_uparea_km2"]))
            for rec in recs[1:]:
                rec["status"], rec["reject_reason"] = "dropped_duplicate", "duplicate_outlet_cell"
                n += 1
    return n


def pour_points(parents, labels, flw, d8, uparea, transform, cell_km2, cfg, gate):
    """(all candidate pour points, per-parent summary)."""
    process = METHODS[cfg.partition.method]
    records, summaries = [], []
    flat = uparea.ravel()
    for p in parents.itertuples(index=False):
        recs, summary = process(p, flw, d8, labels, transform, cell_km2, flat, cfg)
        records += recs
        summaries.append(summary)
    gate.info("duplicate_pour_points_dropped", resolve_duplicates(records))
    df = pd.DataFrame(records).reindex(columns=OUTLET_COLS)
    kept = df[df["status"] == "kept"]
    gate.check("every_parent_outlet_kept", int(kept["is_parent_outlet"].sum()) == len(parents),
               f"{int(kept['is_parent_outlet'].sum())} of {len(parents)} terminal outlets among {len(kept)} "
               "pour points")
    return df, pd.DataFrame(summaries)


def build_units(outlets: pd.DataFrame, flw, uparea, cell_km2, gate):
    """(partition raster int32, unit table in UNIT_COLS order)."""
    kept = outlets[outlets["status"] == "kept"]
    kept = kept.sort_values("dem_uparea_km2", ascending=False, kind="stable").reset_index(drop=True)
    n = len(kept)
    ids = np.arange(1, n + 1, dtype="int64")
    idxs = kept["outlet_idx"].to_numpy("int64")
    assert len(set(idxs.tolist())) == n, "two units share an outlet cell"

    partition = flw.basins(idxs=idxs, ids=ids.astype("uint32")).astype("int32")
    counts = np.bincount(partition.ravel(), minlength=n + 1)[1:]
    gate.check("units_not_empty", (counts > 0).all(), f"{int((counts == 0).sum())} empty units")

    ncol = flw.shape[1]
    ds = flw.idxs_ds[idxs].astype("int64")
    below = partition.ravel()[ds]
    down = np.where((ds != idxs) & (below > 0), below, -1).astype("int64")
    has = down > 0
    n_direct = np.bincount(down[has], minlength=n + 1)[1:]

    boxes = scipy.ndimage.find_objects(partition, max_label=n)
    bbox = np.array([[s[0].start, s[1].start, s[0].stop, s[1].stop] if s is not None else [-1] * 4
                     for s in boxes], dtype="int64").reshape(n, 4)

    units = pd.DataFrame({
        "unit_id": ids, "pfaf_code": kept["pfaf_id"].astype(str).to_numpy(),
        "gauge_station_code": np.where(kept["is_parent_outlet"].astype(bool), kept["station_code"].fillna(""), ""),
        "area_km2": counts * cell_km2, "uparea_km2": uparea.ravel()[idxs].astype(float),
        "outlet_x": kept["outlet_x"].astype(float).to_numpy(), "outlet_y": kept["outlet_y"].astype(float).to_numpy(),
        "outlet_row": idxs // ncol, "outlet_col": idxs % ncol,
        "down_id": down, "down_row": np.where(has, ds // ncol, -1), "down_col": np.where(has, ds % ncol, -1),
        "n_upstream_units": n_direct.astype(int), "is_headwater": n_direct == 0,
        "bbox_row0": bbox[:, 0], "bbox_col0": bbox[:, 1], "bbox_row1": bbox[:, 2], "bbox_col1": bbox[:, 3],
    })
    full = topology.accumulate_upstream(counts.astype("float64"), ids[has], down[has], ids) * cell_km2
    check = units.assign(full_area_km2=full)
    topology.check_graph(check, gate, uparea_at_outlet=units["uparea_km2"].to_numpy())
    gate.info("units", f"{n} units, {int(has.sum())} edges, {int((~has).sum())} terminal")
    return partition, units[UNIT_COLS]
