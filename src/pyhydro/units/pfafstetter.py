"""Pfafstetter pour points inside each parent's incremental catchment.

Ported from scripts/stage3_mini_catchments/01_pfafstetter_pourpoints.py and mini_common.py
(Pfafstetter coding: Verdin & Verdin 1999, doi:10.1016/S0022-1694(99)00011-6).

Per parent (a terminal outlet of the basin): clip a local FlwdirRaster to the parent's
area (closed under downstream flow, so it has exactly one pit), run `subbasins_pfafstetter`
at every allowed depth on LOCAL upstream area and keep the
depth whose unit count lands nearest `target_unit_area_km2`, take one outlet cell per code,
drop undersized units (dropping a pour point IS the merge: the global basins call later
folds its cells into the next pour point downstream), and force the parent's own outlet in.
"""

from __future__ import annotations

import numpy as np
import pyflwdir
import rasterio.windows

from ..io import D8_NODATA


def clip_flwdir(d8: np.ndarray, mask: np.ndarray, transform):
    """Local FlwdirRaster on `mask`'s bounding box, D8 nodata outside the mask.

    Returns (flw_local, row_off, col_off). A donut mask is closed under downstream D8
    flow except at its own outlet, so the holes never add a second pit.
    """
    rows, cols = np.nonzero(mask)
    assert rows.size, "empty mask passed to clip_flwdir"
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(cols.min()), int(cols.max()) + 1
    win_transform = rasterio.windows.transform(rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0), transform)
    local = d8[r0:r1, c0:c1].copy()
    local[~mask[r0:r1, c0:c1]] = D8_NODATA
    return pyflwdir.from_array(local, ftype="d8", transform=win_transform, latlon=False), r0, c0


def local_to_global(local_idxs, local_ncol, row_off, col_off, global_ncol):
    local_rows, local_cols = np.divmod(np.asarray(local_idxs), local_ncol)
    rows, cols = local_rows + row_off, local_cols + col_off
    return rows * global_ncol + cols, rows, cols


def extract_outlets(codes: np.ndarray, flw_local) -> dict[int, int]:
    """{code: local outlet idx}: the cell whose downstream neighbour has another code, or the pit.

    Asserts a strict 1:1 code <-> outlet mapping (subbasins_pfafstetter returns none itself).
    """
    code = codes.ravel()
    ds = flw_local.idxs_ds
    me = np.arange(code.size, dtype=ds.dtype)
    is_outlet = code > 0
    is_outlet &= (ds == me) | (code[ds] != code)
    del me
    outlet_idxs = np.flatnonzero(is_outlet)
    outlet_codes = code[outlet_idxs]
    uniq, counts = np.unique(outlet_codes, return_counts=True)
    assert np.array_equal(uniq, np.unique(code[code > 0])), "outlet extraction lost or gained codes"
    assert (counts == 1).all(), f"code(s) with more than one outlet cell: {uniq[counts > 1].tolist()}"
    return dict(zip(outlet_codes.tolist(), outlet_idxs.tolist()))


def local_unit_areas(flw_local, outlet_local_idxs, cell_km2) -> np.ndarray:
    """Effective incremental area of each pour point after a local multi-pour-point partition."""
    idxs = np.asarray(outlet_local_idxs, dtype="int64")
    part = flw_local.basins(idxs=idxs, ids=np.arange(1, idxs.size + 1, dtype="uint32"))
    return np.bincount(part.ravel(), minlength=idxs.size + 1)[1:].astype("float64") * cell_km2


def merge_undersized(area_fn, outlet_by_code: dict, pcfg, label) -> tuple[list, dict, int]:
    """Fixed-point drop of units below `min_unit_area_km2`.

    The local partition is recomputed from the survivors every pass, so a chain of dropped
    neighbours lands on one downstream survivor whose new area is checked next.
    `area_fn(list_of_local_idxs) -> areas`.
    """
    kept = sorted(outlet_by_code)
    if not pcfg.merge_undersized:
        areas = area_fn([outlet_by_code[c] for c in kept])
        return kept, dict(zip(kept, areas.tolist())), 0
    areas_by_code, n_passes = {}, 0
    while kept:
        n_passes += 1
        areas = area_fn([outlet_by_code[c] for c in kept])
        areas_by_code = dict(zip(kept, areas.tolist()))
        small = {c for c, a in areas_by_code.items() if a < pcfg.min_unit_area_km2}
        if not small:
            break
        assert n_passes < pcfg.merge_max_passes, (
            f"parent {label}: merge did not converge in {pcfg.merge_max_passes} passes")
        kept = [c for c in kept if c not in small]
    return kept, areas_by_code, n_passes


def absorb_into_outlet(kept, outlet_by_code, pit_local, flw_local, upa_flat, cell_km2, min_area_km2):
    """While the parent-outlet unit is below `min_area_km2`, drop the kept pour point with the
    largest upstream area, which drains straight into it (merge downstream, as for any small
    unit, but the outlet itself cannot be dropped). Returns (kept, absorbed codes)."""
    kept = [c for c in kept if outlet_by_code[c] != pit_local]
    absorbed = []
    while kept:
        idxs = [outlet_by_code[c] for c in kept] + [pit_local]
        if local_unit_areas(flw_local, idxs, cell_km2)[-1] >= min_area_km2:
            break
        top = max(kept, key=lambda c: upa_flat[outlet_by_code[c]])
        kept.remove(top)
        absorbed.append(top)
    return kept, absorbed


def choose_depth(flw_local, upa_local, parent_area_km2, pf, min_stream_km2):
    """Adaptive depth: reject depths above max_units_per_parent, then prefer reaching
    min_units_per_parent, then |area/n - target|, then the lower depth. Only the best
    candidate's code raster is kept in memory (one grid, not one per depth)."""
    depths = [pf.depth] if pf.depth_mode == "fixed" else list(range(pf.depth_min, pf.depth_max + 1))
    best = None
    for depth in depths:
        subbas, _ = flw_local.subbasins_pfafstetter(depth=depth, uparea=upa_local, upa_min=min_stream_km2)
        n = int(np.unique(subbas[subbas > 0]).size)
        if pf.depth_mode == "adaptive" and n > pf.max_units_per_parent:
            del subbas
            continue
        score = abs(parent_area_km2 / n - pf.target_unit_area_km2) if n > 0 else float("inf")
        key = (n < pf.min_units_per_parent, score, depth)
        if best is None or key < best[0]:
            best = (key, depth, n, subbas)
        del subbas
    assert best is not None, (f"no usable Pfafstetter depth in [{pf.depth_min}, {pf.depth_max}]: every depth "
                              f"exceeded max_units_per_parent={pf.max_units_per_parent}")
    _, depth, n, subbas = best
    return depth, subbas, n


def process_parent(parent, flw, d8, labels, transform, cell_km2, uparea_flat, cfg):
    """Pour-point records of one parent (every candidate + the forced parent outlet).

    `parent` has parent_id, label, station_code, outlet_idx, outlet_row, outlet_col,
    outlet_x, outlet_y, dem_uparea_km2. Returns (records, summary_row).
    """
    pcfg, pf = cfg.partition, cfg.partition.pfafstetter
    pid, ncol = int(parent.parent_id), flw.shape[1]
    mask = labels == int(parent.label)
    n_cells = int(mask.sum())
    assert n_cells > 0, f"parent {pid}: empty incremental area"
    parent_area = n_cells * cell_km2

    flw_local, r0, c0 = clip_flwdir(d8, mask, transform)
    lncol = flw_local.shape[1]
    assert flw_local.idxs_pit.size == 1, f"parent {pid}: clipped flwdir has {flw_local.idxs_pit.size} pits"
    pit_local = int(flw_local.idxs_pit[0])
    pit_global = int(local_to_global([pit_local], lncol, r0, c0, ncol)[0][0])
    assert pit_global == int(parent.outlet_idx), f"parent {pid}: local pit is not the parent outlet"

    upa_local = flw_local.upstream_area(unit="km2").astype("float32")
    pit_uparea = float(upa_local.flat[pit_local])
    # pyflwdir accumulates cell areas in float32: allow 1e-3 relative (measured <= 3e-5)
    assert abs(pit_uparea - parent_area) / parent_area <= 1e-3, (
        f"parent {pid}: local upstream area at the pit {pit_uparea:.3f} != cell count {parent_area:.3f} km2")

    depth, subbas, n_raw = choose_depth(flw_local, upa_local, parent_area, pf, cfg.partition_min_stream_km2)
    outlet_by_code = extract_outlets(subbas, flw_local)
    pit_code = int(subbas.ravel()[pit_local])
    del subbas
    kept, areas_by_code, n_passes = merge_undersized(
        lambda idxs: local_unit_areas(flw_local, idxs, cell_km2), outlet_by_code, pcfg, pid)
    absorbed: list = []
    if pcfg.merge_undersized:
        kept, absorbed = absorb_into_outlet(kept, outlet_by_code, pit_local, flw_local, upa_local.ravel(), cell_km2,
                                            pcfg.min_unit_area_km2)
        a = local_unit_areas(flw_local, [outlet_by_code[c] for c in kept], cell_km2)
        areas_by_code = dict(zip(kept, a.tolist()))
    kept_set, absorbed_set = set(kept), set(absorbed)

    codes = sorted(outlet_by_code)
    lidx = np.array([outlet_by_code[c] for c in codes], dtype="int64")
    gidx, grows, gcols = local_to_global(lidx, lncol, r0, c0, ncol)
    xs, ys = flw_local.xy(lidx)
    records = []
    for i, c in enumerate(codes):
        ok = c in kept_set
        records.append({
            "parent_id": pid, "station_code": parent.station_code,
            "code": int(c), "depth": int(depth), "code_str": f"{int(c):0{depth}d}",
            "pfaf_id": f"{pid}-{int(c)}",
            "outlet_idx": int(gidx[i]), "outlet_row": int(grows[i]), "outlet_col": int(gcols[i]),
            "outlet_x": float(xs[i]), "outlet_y": float(ys[i]),
            "local_uparea_km2": float(upa_local.flat[lidx[i]]),
            "dem_uparea_km2": float(uparea_flat[int(gidx[i])]),
            "is_parent_outlet": False,
            "status": "kept" if ok else "dropped_undersized",
            "reject_reason": "" if ok else ("absorbed_into_outlet_unit" if c in absorbed_set
                                            else f"unit_area_below_{pcfg.min_unit_area_km2:g}km2"),
        })
    records.append({
        "parent_id": pid, "station_code": parent.station_code,
        "code": pit_code, "depth": int(depth), "code_str": f"{pit_code:0{depth}d}",
        "pfaf_id": f"{pid}-{pit_code}",
        "outlet_idx": int(parent.outlet_idx), "outlet_row": int(parent.outlet_row),
        "outlet_col": int(parent.outlet_col),
        "outlet_x": float(parent.outlet_x), "outlet_y": float(parent.outlet_y),
        "local_uparea_km2": pit_uparea, "dem_uparea_km2": float(parent.dem_uparea_km2),
        "is_parent_outlet": True, "status": "kept", "reject_reason": "",
    })
    areas = [areas_by_code[c] for c in kept] or [float("nan")]
    summary = {"parent_id": pid, "station_code": parent.station_code, "parent_area_km2": parent_area,
               "depth_chosen": depth, "n_units_raw": n_raw, "n_units_kept": len(kept),
               "n_dropped": n_raw - len(kept), "merge_passes": n_passes,
               "min_unit_area_km2": min(areas), "mean_unit_area_km2": float(np.mean(areas)),
               "max_unit_area_km2": max(areas)}
    return records, summary
