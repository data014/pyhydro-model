"""One unit per stream reach: pour points just above every confluence, plus the parent outlet.

Inside each parent's incremental area (see pfafstetter.py for the clipping argument), a
stream cell (local uparea >= min_stream_uparea_km2) whose downstream cell is a confluence
(>= 2 stream cells flowing in) closes a reach. Units below `min_unit_area_km2` are merged
downstream with the same fixed-point rule as the Pfafstetter method.
"""

from __future__ import annotations

import numpy as np

from .pfafstetter import absorb_into_outlet, clip_flwdir, local_to_global, local_unit_areas, merge_undersized


def reach_outlets(flw_local, upa_local, min_stream_km2) -> np.ndarray:
    """Local idxs of reach outlets (excluding the pit), largest uparea first."""
    stream = upa_local.ravel() >= min_stream_km2
    ds = flw_local.idxs_ds
    me = np.arange(ds.size)
    flows = stream & (ds != me)
    n_in = np.bincount(ds[flows], minlength=ds.size)
    confluence = stream & (n_in >= 2)
    out = np.flatnonzero(flows & confluence[ds])
    return out[np.argsort(-upa_local.ravel()[out], kind="stable")]


def process_parent(parent, flw, d8, labels, transform, cell_km2, uparea_flat, cfg):
    pcfg = cfg.partition
    pid, ncol = int(parent.parent_id), flw.shape[1]
    mask = labels == int(parent.label)
    parent_area = int(mask.sum()) * cell_km2
    flw_local, r0, c0 = clip_flwdir(d8, mask, transform)
    lncol = flw_local.shape[1]
    assert flw_local.idxs_pit.size == 1, f"parent {pid}: clipped flwdir has {flw_local.idxs_pit.size} pits"
    pit_local = int(flw_local.idxs_pit[0])
    upa_local = flw_local.upstream_area(unit="km2")

    lidx = reach_outlets(flw_local, upa_local, cfg.partition_min_stream_km2)
    outlet_by_code = {k + 1: int(i) for k, i in enumerate(lidx)}

    def areas(idxs):
        # the pit always stays, so it is part of every rehearsal partition
        a = local_unit_areas(flw_local, list(idxs) + [pit_local], cell_km2)
        return a[:-1]

    kept, areas_by_code, n_passes = merge_undersized(areas, outlet_by_code, pcfg, pid)
    if pcfg.merge_undersized:
        kept, _ = absorb_into_outlet(kept, outlet_by_code, pit_local, flw_local, upa_local.ravel(), cell_km2,
                                     pcfg.min_unit_area_km2)
        areas_by_code = dict(zip(kept, areas([outlet_by_code[c] for c in kept]).tolist()))
    kept_set = set(kept)
    codes = sorted(outlet_by_code)
    arr = np.array([outlet_by_code[c] for c in codes], dtype="int64")
    gidx, grows, gcols = local_to_global(arr, lncol, r0, c0, ncol)
    xs, ys = flw_local.xy(arr) if arr.size else (np.empty(0), np.empty(0))
    records = []
    for i, c in enumerate(codes):
        ok = c in kept_set
        records.append({
            "parent_id": pid, "station_code": parent.station_code, "code": int(c), "depth": 0,
            "code_str": str(c), "pfaf_id": f"{pid}-r{c}",
            "outlet_idx": int(gidx[i]), "outlet_row": int(grows[i]), "outlet_col": int(gcols[i]),
            "outlet_x": float(xs[i]), "outlet_y": float(ys[i]),
            "local_uparea_km2": float(upa_local.flat[arr[i]]),
            "dem_uparea_km2": float(uparea_flat[int(gidx[i])]), "is_parent_outlet": False,
            "status": "kept" if ok else "dropped_undersized",
            "reject_reason": "" if ok else f"unit_area_below_{pcfg.min_unit_area_km2:g}km2",
        })
    records.append({
        "parent_id": pid, "station_code": parent.station_code, "code": 0, "depth": 0, "code_str": "0",
        "pfaf_id": f"{pid}-r0", "outlet_idx": int(parent.outlet_idx),
        "outlet_row": int(parent.outlet_row), "outlet_col": int(parent.outlet_col),
        "outlet_x": float(parent.outlet_x), "outlet_y": float(parent.outlet_y),
        "local_uparea_km2": float(upa_local.flat[pit_local]),
        "dem_uparea_km2": float(parent.dem_uparea_km2), "is_parent_outlet": True,
        "status": "kept", "reject_reason": "",
    })
    kept_areas = [areas_by_code[c] for c in kept] or [float("nan")]
    summary = {"parent_id": pid, "station_code": parent.station_code, "parent_area_km2": parent_area,
               "depth_chosen": 0, "n_units_raw": len(codes) + 1, "n_units_kept": len(kept) + 1,
               "n_dropped": len(codes) - len(kept), "merge_passes": n_passes,
               "min_unit_area_km2": min(kept_areas), "mean_unit_area_km2": float(np.mean(kept_areas)),
               "max_unit_area_km2": max(kept_areas)}
    return records, summary
