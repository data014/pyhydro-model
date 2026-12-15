"""Static attributes grouped like CAMELS-IND (docs/attributes.md).

Every raster group function takes a `Zones` (a label raster 1..n) and returns a DataFrame with
`unit_id` 0..n, where row 0 is every labelled cell; `keyed` drops row 0 and puts the real ids
(mini_id or station_code) in. A gauge watershed is computed directly as its own zone (a 0/1
mask), never by averaging mini-catchment rows.
"""

from __future__ import annotations

from importlib import resources

import numpy as np
import pandas as pd

SEASONS = {1: "winter", 2: "winter", 3: "pre_monsoon", 4: "pre_monsoon", 5: "pre_monsoon",
           6: "monsoon", 7: "monsoon", 8: "monsoon", 9: "monsoon",
           10: "post_monsoon", 11: "post_monsoon", 12: "post_monsoon"}
DAYS_PER_YEAR = 365.25


class CellMap:
    """A raster defined cell by cell from other rasters on the same grid (`fn` is elementwise). Zones.mean
    evaluates it a block of rows at a time, so a basin-sized float64 intermediate (5 GB for 04 Krishna) is
    never held whole; np.asarray() evaluates it all at once."""

    def __init__(self, fn, *rasters):
        self.fn, self.rasters, self.shape = fn, rasters, rasters[0].shape
        self.size = int(np.prod(self.shape, dtype="int64"))

    def __getitem__(self, key):  # a basic slice: the same cells of every input
        return self.fn(*(a[key] for a in self.rasters))

    def __array__(self, dtype=None, copy=None):
        out = self.fn(*self.rasters)
        return out if dtype is None else out.astype(dtype, copy=False)


# ------------------------------------------------------------------------ zonal statistics
class Zones:
    """Zonal statistics over a label raster (1..n), with zone 0 = every labelled cell."""

    def __init__(self, labels: np.ndarray, n: int):
        flat = labels.ravel()
        self.shape = labels.shape
        self.sel = flat > 0
        self.n = int(n)
        self.lab = flat[self.sel].astype("int32" if self.n < np.iinfo("int32").max else "int64")
        self.counts = np.bincount(self.lab, minlength=self.n + 1).astype("float64")
        self.counts[0] = self.lab.size

    CHUNK = 50_000_000  # cells per block in mean / fractions: bounds their temporaries at ~1 GB
    SORT_CHUNK = 10_000_000  # cells per block in order_stats (its argsort index takes 8 B a cell)

    def values(self, arr: np.ndarray) -> np.ndarray:
        assert arr.shape == self.shape, f"raster {arr.shape} != label grid {self.shape}"
        return arr.ravel()[self.sel]

    def _blocks(self, arr: np.ndarray, chunk: int | None = None):
        """(labels, values) of the labelled cells in cell order, a block of rows at a time, so a basin-sized
        raster is never copied whole (04 Krishna: 0.29 G cells, 2.3 GB per float64 copy)."""
        assert arr.shape == self.shape, f"raster {arr.shape} != label grid {self.shape}"
        sel = self.sel.reshape(self.shape)
        step = max(1, (chunk or self.CHUNK) // max(1, int(np.prod(self.shape[1:], dtype="int64"))))
        j = 0
        for r in range(0, self.shape[0], step):
            v = arr[r:r + step][sel[r:r + step]]
            yield self.lab[j:j + v.size], v
            j += v.size

    def _sum_count(self, arr: np.ndarray):
        """Per-zone sum and count of the finite cells of `arr` (a raster on the label grid); zone 0 = all."""
        s, c = np.zeros(self.n + 1), np.zeros(self.n + 1)
        for lab, v in self._blocks(arr):
            v = v.astype("float64", copy=False)
            ok = np.isfinite(v)
            s += np.bincount(lab[ok], weights=v[ok], minlength=self.n + 1)
            c += np.bincount(lab[ok], minlength=self.n + 1)
        s[0], c[0] = s[1:].sum(), c[1:].sum()
        return s, c

    def mean(self, arr: np.ndarray) -> np.ndarray:
        """Mean over finite cells; NaN for a zone without one."""
        s, c = self._sum_count(arr)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(c > 0, s / c, np.nan)

    def order_stats(self, arr: np.ndarray) -> dict[str, np.ndarray]:
        """min, median, max over finite cells (one sort per zone; a single zone uses O(N) selection instead).

        The finite cells are dealt into one buffer grouped by zone, a block at a time, and each zone's slice is
        sorted in place. So the peak is one copy of the labelled cells in the raster's own dtype (04 Krishna:
        1.2 GB), without the int64 index and label copies of a whole-basin lexsort (6 GB). Only the picked
        cells are cast to float64, so the result equals a float64 sort."""
        if self.n == 1:
            return self._order_stats_one(self.values(arr))
        dtype = arr.dtype if arr.dtype.kind in "fiub" else np.dtype("float64")
        cnt = np.zeros(self.n + 1, dtype="int64")
        for lab, v in self._blocks(arr, self.SORT_CHUNK):
            cnt += np.bincount(lab[np.isfinite(v)] if dtype.kind == "f" else lab, minlength=self.n + 1)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        buf, at = np.empty(int(cnt.sum()), dtype=dtype), start.copy()  # at: each zone's next free position
        for lab, v in self._blocks(arr, self.SORT_CHUNK):
            if dtype.kind == "f":
                ok = np.isfinite(v)
                lab, v = lab[ok], v[ok]
            v = v[np.argsort(lab, kind="stable")]
            c = np.bincount(lab, minlength=self.n + 1)
            j = 0
            for u in np.flatnonzero(c):
                buf[at[u]:at[u] + c[u]] = v[j:j + c[u]]
                at[u] += c[u]
                j += c[u]
        out = {k: np.full(self.n + 1, np.nan) for k in ("min", "median", "max")}
        for u in np.flatnonzero(cnt):
            z = buf[start[u]:start[u] + cnt[u]]
            z.sort()
            out["min"][u], out["max"][u] = float(z[0]), float(z[-1])
            out["median"][u] = (float(z[(z.size - 1) // 2]) + float(z[z.size // 2])) / 2.0
        if buf.size:  # zone 0 = every labelled cell
            lo, hi = (buf.size - 1) // 2, buf.size // 2
            out["min"][0], out["max"][0] = np.nanmin(out["min"][1:]), np.nanmax(out["max"][1:])
            buf.partition([lo, hi])
            out["median"][0] = (float(buf[lo]) + float(buf[hi])) / 2.0
        return out

    @staticmethod
    def _order_stats_one(vals: np.ndarray) -> dict[str, np.ndarray]:
        """Zone 1 = every labelled cell = zone 0: min / median / max without sorting or a float64 copy."""
        v = vals[np.isfinite(vals)] if vals.dtype.kind == "f" else vals
        out = {k: np.full(2, np.nan) for k in ("min", "median", "max")}
        if v.size:
            lo, hi = (v.size - 1) // 2, v.size // 2
            p = np.partition(v, [lo, hi]) if v.size > 1 else v
            out["min"][:] = float(v.min())
            out["max"][:] = float(v.max())
            out["median"][:] = (float(p[lo]) + float(p[hi])) / 2.0
        return out

    def max(self, arr: np.ndarray) -> np.ndarray:
        return self.order_stats(arr)["max"]

    def fractions(self, arr: np.ndarray, nodata, codes) -> np.ndarray:
        """[n+1 x len(codes)] share of each code over the zone's VALID cells (0 if absent, NaN if none valid)."""
        total, out = np.zeros(self.n + 1), np.zeros((self.n + 1, len(codes)))
        for lab, vals in self._blocks(arr):
            ok = np.isfinite(vals) if vals.dtype.kind == "f" else np.ones(vals.shape, bool)
            if nodata is not None:
                ok &= vals != nodata
            lab, cls = lab[ok], vals[ok]
            total += np.bincount(lab, minlength=self.n + 1)
            for j, code in enumerate(codes):
                out[:, j] += np.bincount(lab[cls == code], minlength=self.n + 1)
        total[0], out[0] = total[1:].sum(), out[1:].sum(axis=0)  # zone 0 = every labelled cell
        self._counted(out, total)
        return _shares(out, total)

    def _counted(self, counts, total) -> None:  # hook for RecordingZones
        pass


def _shares(counts: np.ndarray, total: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        out = counts / total[:, None]
    out[total == 0] = np.nan
    return out


class RecordingZones(Zones):
    """Zones that also keeps each zone's sufficient statistics of every call (sum and count of a mean,
    class counts of fractions, min and max), in call order. The statistics of any union of zones are then
    exact sums of these records (ReplayZone), without the cells."""

    def __init__(self, labels: np.ndarray, n: int):
        super().__init__(labels, n)
        self.records: list[tuple] = []

    def mean(self, arr: np.ndarray) -> np.ndarray:
        s, c = self._sum_count(arr)
        self.records.append(("mean", s[1:].copy(), c[1:].copy()))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(c > 0, s / c, np.nan)

    def _counted(self, counts, total) -> None:
        self.records.append(("frac", counts[1:].copy(), total[1:].copy()))

    def order_stats(self, arr: np.ndarray) -> dict[str, np.ndarray]:
        out = super().order_stats(arr)
        self.records.append(("os", out["min"][1:].copy(), out["max"][1:].copy()))
        return out


class ReplayZone:
    """One zone that is a union of recorded zones (a gauge watershed spanning parts), with the Zones API.
    A call on an array of `size` values (the zone's own cells) is computed from them; any other call (a
    1-value placeholder) takes the next record, summed over the member zones: exact for means, fractions,
    min and max. Records and calls come in the same order because the same attribute code runs."""

    CHUNK = 50_000_000

    def __init__(self, records: list[tuple], size: int):
        self.n, self.size, self.records, self.k = 1, int(size), records, 0
        self.counts = np.array([size, size], dtype="float64")

    def _next(self, kind: str):
        rec = self.records[self.k]
        self.k += 1
        assert rec[0] == kind, f"replay out of step: call {self.k} is {kind}, record is {rec[0]}"
        return rec

    def _full(self, arr) -> bool:
        size = arr.size if isinstance(arr, CellMap) else np.asarray(arr).size
        return size == self.size and self.size > 1

    def mean(self, arr: np.ndarray) -> np.ndarray:
        if self._full(arr):
            self.k += 1
            s = c = 0.0
            for i in range(0, arr.size, self.CHUNK):
                v = np.asarray(arr[i:i + self.CHUNK], dtype="float64")
                ok = np.isfinite(v)
                s += float(v[ok].sum())
                c += float(ok.sum())
        else:
            _, s_, c_ = self._next("mean")
            s, c = float(s_.sum()), float(c_.sum())
        m = s / c if c > 0 else np.nan
        return np.array([m, m])

    def fractions(self, arr: np.ndarray, nodata, codes) -> np.ndarray:
        _, cnt, tot = self._next("frac")
        counts = np.repeat(cnt.sum(axis=0, keepdims=True), 2, axis=0)
        return _shares(counts, np.repeat(tot.sum(), 2))

    def order_stats(self, arr: np.ndarray) -> dict[str, np.ndarray]:
        if self._full(arr):
            self.k += 1
            return Zones._order_stats_one(arr)
        _, mn, mx = self._next("os")
        lo = float(np.nanmin(mn)) if np.isfinite(mn).any() else np.nan
        hi = float(np.nanmax(mx)) if np.isfinite(mx).any() else np.nan
        return {"min": np.array([lo, lo]), "median": np.array([np.nan, np.nan]), "max": np.array([hi, hi])}

    def max(self, arr: np.ndarray) -> np.ndarray:
        return self.order_stats(arr)["max"]


def _frame(n: int, cols: dict) -> pd.DataFrame:
    df = pd.DataFrame({"unit_id": np.arange(n + 1)})
    for k, v in cols.items():
        df[k] = v
    return df


def _dominant(fracs: np.ndarray, names: list[str]):
    ok = np.isfinite(fracs).all(axis=1) & (np.nan_to_num(fracs).sum(axis=1) > 0)
    j = np.nan_to_num(fracs, nan=-1.0).argmax(axis=1)
    name = np.where(ok, np.array(names, dtype=object)[j], None)
    frac = np.where(ok, fracs[np.arange(len(j)), j], np.nan)
    return name, frac


def keyed(df: pd.DataFrame, key: str, ids) -> pd.DataFrame:
    """Rows 1..n of a group frame (row 0 = every labelled cell is dropped), keyed by `ids`."""
    out = df.iloc[1:].drop(columns="unit_id").reset_index(drop=True)
    out.insert(0, key, list(ids))
    return out


# ---------------------------------------------------------------------------- topo
def topo(z: Zones, dem: np.ndarray, slope: np.ndarray, distnc: np.ndarray, stream_seg_m: np.ndarray,
         outlets: pd.DataFrame, cell_km2: float) -> pd.DataFrame:
    """Terrain and flow statistics of zones 1..n. `outlets` has one row per zone, in zone order:
    uparea_km2, outlet_lat, outlet_lon, centroid_lat, centroid_lon, outlet_elev, outlet_distnc_m
    (D8 distance from the outlet to the basin outlet). `distnc` is that distance for every cell."""
    n = z.n
    u = outlets.reset_index(drop=True)

    def col(name):
        return np.concatenate([[np.nan], u[name].to_numpy("float64")])

    e, s = z.order_stats(dem), z.order_stats(slope)
    stream_km = z.mean(stream_seg_m) * z.counts / 1000.0  # mean x cells = sum
    area = z.counts * cell_km2
    return _frame(n, {
        "area_km2": area, "uparea_km2": col("uparea_km2"),
        "outlet_lat": col("outlet_lat"), "outlet_lon": col("outlet_lon"),
        "centroid_lat": col("centroid_lat"), "centroid_lon": col("centroid_lon"), "outlet_elev": col("outlet_elev"),
        "elev_mean": z.mean(dem), "elev_median": e["median"], "elev_min": e["min"], "elev_max": e["max"],
        "slope_mean": z.mean(slope), "slope_median": s["median"], "slope_min": s["min"], "slope_max": s["max"],
        "stream_length_km": stream_km, "drainage_density": stream_km / area,
        "longest_flowpath_km": (z.max(distnc) - col("outlet_distnc_m")) / 1000.0,
        "dist_to_outlet_km": col("outlet_distnc_m") / 1000.0,
    })


# ---------------------------------------------------------------------------- land
NO_SOIL_HSG = 4  # cells without a soil group take D for the curve number


def load_cn_table(path=None) -> dict[int, tuple[float, float, float, float]]:
    """{ESA WorldCover class: (CN A, B, C, D)} (docs/attributes.md, land.csv)."""
    if path is None:
        with resources.files("pyhydro.data").joinpath("cn_esa.csv").open("r") as f:
            df = pd.read_csv(f, comment="#")
    else:
        df = pd.read_csv(path, comment="#")
    return {int(r.code): (r.A, r.B, r.C, r.D) for r in df.itertuples(index=False)}


def curve_number_map(lulc, lulc_nodata, hsg, cn_table) -> CellMap:
    """Per-cell CN2 from LULC class x HSG (1..4; 0 = no soil -> D); NaN where LULC has no data."""
    lut = np.full((max(max(cn_table), int(lulc.max(initial=0))) + 1, 5), np.nan)
    for code, row in cn_table.items():
        lut[code, 1:] = row

    def cn(lulc, hsg):
        valid = lulc != lulc_nodata if lulc_nodata is not None else np.ones(lulc.shape, bool)
        h = np.where(np.isin(hsg, [1, 2, 3, 4]), hsg, NO_SOIL_HSG).astype(int)
        code = np.where(valid, lulc, 0).astype(int)
        return np.where(valid, lut[code, h], np.nan)

    return CellMap(cn, lulc, hsg)


def curve_number_raster(lulc, lulc_nodata, hsg, cn_table) -> np.ndarray:
    """curve_number_map, evaluated."""
    return np.asarray(curve_number_map(lulc, lulc_nodata, hsg, cn_table))


def land(z: Zones, lulc, lulc_nodata, hsg, lc, cn_table) -> pd.DataFrame:
    """Land-cover group fractions, dominant group and curve number.
    `lc` = LandConfig (groups); `hsg` = per-cell hydrologic soil group 1..4 (0 = none)."""
    gnames = list(lc.groups)
    gf = np.column_stack([z.fractions(lulc, lulc_nodata, lc.groups[g]).sum(axis=1) for g in gnames])
    dom, dom_frac = _dominant(gf, gnames)
    cols = {f"{g}_frac": gf[:, j] for j, g in enumerate(gnames)}
    cols.update({"dom_land_cover": dom, "dom_land_cover_frac": dom_frac})
    cols["curve_number"] = z.mean(curve_number_map(lulc, lulc_nodata, hsg, cn_table))
    return _frame(z.n, cols)


# ---------------------------------------------------------------------------- soil
SOIL_PROPS = {"sand_frac": "SAND", "silt_frac": "SILT", "clay_frac": "CLAY", "gravel_frac": "COARSE",
              "bulkdens": "BULK", "org_carb": "ORG_CARBON"}
SUB_LAYERS = ["D2", "D3", "D4", "D5"]  # 20-100 cm
HSG_OF_TEXTURE = {13: 1, 12: 1, 11: 2, 9: 2, 7: 2, 6: 2, 10: 3, 5: 4, 4: 4, 8: 4, 2: 4, 3: 4, 1: 4}  # NEH-630 ch. 7
HSG_NAMES = {1: "a", 2: "b", 3: "c", 4: "d"}


def smu_table(layers: pd.DataFrame) -> pd.DataFrame:
    """One row per HWSD soil mapping unit (docs/attributes.md, soil.csv): share-weighted means over
    its components of the top (D1) and sub (D2-D5, thickness-weighted) properties, AWC, the
    share of each hydrologic soil group (from the D1 USDA texture) and the group of the
    largest-share component (`hsg_dom`, 0 = none). Negative values (HWSD codes -1, -9, ...) are
    missing, and a component without a USDA texture (water, rock, glacier) has no soil values."""
    L = layers.copy()
    for col in list(SOIL_PROPS.values()) + ["AWC", "TEXTURE_USDA"]:
        L[col] = pd.to_numeric(L[col], errors="coerce")
        L.loc[L[col] < 0, col] = np.nan
    nonsoil = L.groupby(["HWSD2_SMU_ID", "SEQUENCE"])["TEXTURE_USDA"].transform(lambda x: x.isna().all())
    L.loc[nonsoil, list(SOIL_PROPS.values()) + ["AWC"]] = np.nan
    key = ["HWSD2_SMU_ID", "SEQUENCE"]
    comp = L[L["LAYER"] == "D1"].set_index(key)[["SHARE", "AWC", "TEXTURE_USDA"]].copy()
    comp = comp.rename(columns={c: c.lower() for c in comp.columns})
    for name, col in SOIL_PROPS.items():
        comp[f"{name}_top"] = L[L["LAYER"] == "D1"].set_index(key)[col]
        sub = L[L["LAYER"].isin(SUB_LAYERS)].assign(h=lambda d: d["BOTDEP"] - d["TOPDEP"])
        sub = sub[sub[col].notna()]
        g = sub.assign(hx=sub["h"] * sub[col]).groupby(key)[["hx", "h"]].sum()
        comp[f"{name}_sub"] = g["hx"] / g["h"]
    comp = comp.rename(columns={"awc": "soil_awc"})
    comp["hsg"] = comp["texture_usda"].map(HSG_OF_TEXTURE)

    def wmean(df, col):
        ok = df[col].notna() & df["share"].notna()
        w = df.loc[ok, "share"]
        return float((df.loc[ok, col] * w).sum() / w.sum()) if w.sum() > 0 else np.nan

    rows = {}
    for smu, df in comp.groupby(level=0):
        row = {c: wmean(df, c) for c in comp.columns if c.endswith(("_top", "_sub")) or c == "soil_awc"}
        typed = df[df["hsg"].notna() & df["share"].notna()]
        tot = typed["share"].sum()
        for k, g in HSG_NAMES.items():
            row[f"hsg_{g}_frac"] = float(typed.loc[typed["hsg"] == k, "share"].sum() / tot) if tot > 0 else np.nan
        row["hsg_dom"] = int(typed.loc[typed["share"].idxmax(), "hsg"]) if tot > 0 else 0
        rows[int(smu)] = row
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def smu_lookup_map(smu: np.ndarray, nodata, values: pd.Series, fill=np.nan) -> CellMap:
    """Per-cell value of a per-SMU series (index = SMU id); `fill` for unknown units and nodata."""
    top = int(max(int(smu.max(initial=0)), int(values.index.max()) if len(values) else 0))
    lut = np.full(top + 1, fill, dtype="float64")
    lut[values.index.to_numpy("int64")] = values.to_numpy("float64")

    def look(smu):
        out = lut[smu.astype("int64")]
        if nodata is not None:
            out[smu == nodata] = fill
        return out

    return CellMap(look, smu)


def smu_lookup(smu: np.ndarray, nodata, values: pd.Series, fill=np.nan) -> np.ndarray:
    """smu_lookup_map, evaluated."""
    return np.asarray(smu_lookup_map(smu, nodata, values, fill))


def soil(z: Zones, smu, smu_nodata, table: pd.DataFrame) -> pd.DataFrame:
    """Cell means of the per-SMU soil properties (smu_table) over each zone."""
    cols = {}
    for c in [c for c in table.columns if c.endswith(("_top", "_sub"))] + ["soil_awc"]:
        cols[c] = z.mean(smu_lookup_map(smu, smu_nodata, table[c]))
    hf = np.column_stack([z.mean(smu_lookup_map(smu, smu_nodata, table[f"hsg_{g}_frac"]))
                          for g in HSG_NAMES.values()])
    for j, g in enumerate(HSG_NAMES.values()):
        cols[f"hsg_{g}_frac"] = hf[:, j]
    cols["dom_hsg"] = np.array([None if v is None else str(v).upper()
                                for v in _dominant(hf, list(HSG_NAMES.values()))[0]], dtype=object)
    has = (CellMap(lambda s: (s != smu_nodata).astype("float64"), smu) if smu_nodata is not None
           else CellMap(lambda s: np.ones(s.shape), smu))
    cols["soil_coverage_frac"] = z.mean(has)
    return _frame(z.n, cols)


# ---------------------------------------------------------------------------- geol
# GLHYMPS 2.0 (docs/attributes.md, geol.csv). Rock polygons (GUM_K = 1) carry the GLHYMPS 1.0 class values; the pair
# (100 x porosity, 100 x sigma of log10 k) identifies the hydrolithology of Gleeson et al. (2011, Table 1).
GEOL_CLASSES = ["crystalline", "volcanic", "carbonate", "siliciclastic", "unconsolidated", "other"]
GEOL_FRAC_COLS = {"crystalline": "geol_crystalline_frac", "volcanic": "geol_volcanic_frac",
                  "carbonate": "carb_rocks_frac", "siliciclastic": "geol_siliciclastic_frac",
                  "unconsolidated": "geol_unconsolidated_frac"}
HYDROLITHOLOGY = {  # (Porosity_x, K_stdev_x1) -> class
    (1, 150): "crystalline", (9, 180): "volcanic", (6, 150): "carbonate",
    (19, 250): "siliciclastic", (12, 170): "siliciclastic", (27, 90): "siliciclastic",
    (22, 200): "unconsolidated", (28, 120): "unconsolidated", (15, 180): "unconsolidated"}
GUM_POROSITY = 0.22  # GLHYMPS porosity of unconsolidated sediment; GUM polygons store 0 (= not given)


def classify_glhymps(gum_k, logk_x100, poro_x100, kstd_x100) -> pd.DataFrame:
    """Per polygon: log10 k [m2], porosity [-] and class code (index into GEOL_CLASSES; -1 = no data).

    GUM_K 0 is no data (NaN, never log10 k = 0); GUM_K 2 is unconsolidated sediment from GUM, whose porosity is
    stored as 0 and set to GUM_POROSITY; GUM_K 1 is rock, classed by (porosity, sigma)."""
    gum = np.asarray(gum_k).astype(int)
    logk = np.asarray(logk_x100, dtype="float64") / 100.0
    poro = np.asarray(poro_x100, dtype="float64") / 100.0
    pairs = zip(np.asarray(poro_x100).astype(int), np.asarray(kstd_x100).astype(int))
    code = np.array([GEOL_CLASSES.index(HYDROLITHOLOGY.get(pr, "other")) for pr in pairs], dtype="int32")
    code[gum == 2] = GEOL_CLASSES.index("unconsolidated")
    poro[gum == 2] = GUM_POROSITY
    nodata = gum <= 0
    logk[nodata], poro[nodata], code[nodata] = np.nan, np.nan, -1
    return pd.DataFrame({"logk": logk, "porosity": poro, "cls": code})


def geol(z: Zones, layers: dict | None) -> pd.DataFrame:
    """`layers`: {'perm': log10 k raster, 'poro': porosity raster, 'cls': class codes (-1 = no data)} on the grid."""
    if layers is None:
        return _frame(z.n, {})
    # shares of ALL cells of the zone (no nodata), so the classes sum to the GLHYMPS coverage
    shares = z.fractions(layers["cls"], None, list(range(len(GEOL_CLASSES))))
    cols = {"geol_permeability": z.mean(layers["perm"]), "geol_porosity": z.mean(layers["poro"])}
    for j, name in enumerate(GEOL_CLASSES):
        if name in GEOL_FRAC_COLS:
            cols[GEOL_FRAC_COLS[name]] = shares[:, j]
    order = np.argsort(-np.nan_to_num(shares, nan=-1.0), axis=1, kind="stable")
    names = np.array(GEOL_CLASSES, dtype=object)
    for rank, tag in ((0, "1st"), (1, "2nd")):
        j = order[:, rank]
        frac = shares[np.arange(len(j)), j]
        has = np.isfinite(frac) & (frac > 0)
        cols[f"geol_class_{tag}"] = np.where(has, names[j], None)
        cols[f"geol_class_{tag}_frac"] = np.where(has, frac, np.nan)
    cols["geol_coverage_frac"] = 1.0 - z.fractions(layers["cls"], None, [-1])[:, 0]
    return _frame(z.n, cols)


# ---------------------------------------------------------------------------- anth
MAIN_USES = {"irrigation_frac": "Irrigation", "hydroelec_frac": "Hydroelectricity",
             "drinking_frac": "Water supply", "flood_frac": "Flood control"}


def anth(z: Zones, dams: pd.DataFrame) -> pd.DataFrame:
    """`dams`: unit_id (local, >0), CAP_MCM, YEAR, MAIN_USE of the GRanD dams inside the watershed."""
    n = z.n
    rows = []
    for uid in range(n + 1):
        d = dams if uid == 0 else dams[dams["unit_id"] == uid]
        cap = d["CAP_MCM"].where(d["CAP_MCM"] > 0)
        year = d["YEAR"].where(d["YEAR"] > 0)
        row = {"n_dams": len(d), "total_storage": float(cap.sum()), "n_dams_no_capacity": int(cap.isna().sum()),
               "first_dam_year": year.min(), "last_dam_year": year.max()}
        for col, use in MAIN_USES.items():
            row[col] = float((d["MAIN_USE"].astype(str).str.strip() == use).mean()) if len(d) else 0.0
        rows.append(row)
    df = pd.DataFrame(rows)
    df.insert(0, "unit_id", np.arange(n + 1))
    return df


# ---------------------------------------------------------------------- time-series helpers
def _runs(event: np.ndarray, valid: np.ndarray) -> tuple[int, float]:
    """(event days, mean run length) of consecutive event days; a missing day breaks a run."""
    e = event & valid
    if not e.any():
        return 0, np.nan
    edges = np.diff(np.concatenate([[0], e.astype(int), [0]]))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return int(e.sum()), float(lengths.mean())


def _timing(event: np.ndarray, months: np.ndarray):
    if not event.any():
        return None
    s = pd.Series(months[event]).map(SEASONS).value_counts()
    return s.index[0]


def clim_row(df: pd.DataFrame) -> dict:
    """CAMELS climate indices of one daily forcing frame (already cut to the period)."""
    p = df["prcp(mm/day)"].to_numpy("float64")
    e = df["pet(mm/day)"].to_numpy("float64")
    months = df["month"].to_numpy()
    pv = np.isfinite(p)
    years = pv.sum() / DAYS_PER_YEAR
    p_mean, pet_mean = np.nanmean(p) if pv.any() else np.nan, np.nanmean(e) if np.isfinite(e).any() else np.nan
    hi = pv & (p >= 5.0 * p_mean) if np.isfinite(p_mean) else np.zeros(p.shape, bool)
    lo = pv & (p < 1.0)
    n_hi, d_hi = _runs(hi, pv)
    n_lo, d_lo = _runs(lo, pv)
    return {
        "p_mean": p_mean, "p_mean_anum": p_mean * DAYS_PER_YEAR, "p_max": np.nanmax(p) if pv.any() else np.nan,
        "pet_mean": pet_mean, "pet_mean_anum": pet_mean * DAYS_PER_YEAR,
        "aridity_p_pet": p_mean / pet_mean if pet_mean and np.isfinite(pet_mean) else np.nan,
        "high_prec_freq": n_hi / years if years else np.nan, "high_prec_dur": d_hi,
        "high_prec_timing": _timing(hi, months),
        "low_prec_freq": n_lo / years if years else np.nan, "low_prec_dur": d_lo,
        "low_prec_timing": _timing(lo, months),
        "tmax_mean": np.nanmean(df["tmax(C)"]) if df["tmax(C)"].notna().any() else np.nan,
        "tmin_mean": np.nanmean(df["tmin(C)"]) if df["tmin(C)"].notna().any() else np.nan,
    }


def _cut(df: pd.DataFrame, start, end) -> pd.DataFrame:
    d = pd.to_datetime(df[["year", "month", "day"]])
    return df[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))]


def clim(forcings: dict, start, end, key: str = "unit_id") -> pd.DataFrame:
    """One row per forcing frame (dict key -> `key` column), over start..end."""
    rows = [{key: k, **clim_row(_cut(f, start, end))} for k, f in forcings.items()]
    df = pd.DataFrame(rows)
    df["clim_start"], df["clim_end"] = str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())
    return df


# ---------------------------------------------------------------------------- hydro
def lyne_hollick(q: np.ndarray, alpha: float = 0.925, passes: int = 3) -> np.ndarray:
    """Baseflow by the Lyne-Hollick filter, forward/backward/forward (Ladson et al. 2013)."""
    b = q.astype("float64").copy()
    for k in range(passes):
        x = b if k % 2 == 0 else b[::-1]
        out = np.empty_like(x)
        qf = 0.0
        out[0] = x[0]
        for t in range(1, x.size):
            qf = alpha * qf + (1 + alpha) / 2.0 * (x[t] - x[t - 1])
            qf = min(max(qf, 0.0), x[t])
            out[t] = x[t] - qf
        b = out if k % 2 == 0 else out[::-1]
    return b


def bfi(q: np.ndarray, min_run: int = 30) -> float:
    ok = np.isfinite(q)
    edges = np.diff(np.concatenate([[0], ok.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    base = total = 0.0
    for s, e in zip(starts, ends):
        if e - s >= min_run:
            seg = q[s:e]
            base += lyne_hollick(seg).sum()
            total += seg.sum()
    return base / total if total > 0 else np.nan


def hydro_row(q: np.ndarray, p: np.ndarray, years: np.ndarray) -> dict:
    """CAMELS streamflow signatures from daily Q and P (mm/day) on the same days."""
    ok = np.isfinite(q)
    out = {k: np.nan for k in ("q_mean", "runoff_ratio", "streamflow_elas", "slope_fdc", "bfi", "q_10", "q_25", "q_50",
                               "q_75", "q_90", "q_zero", "high_q_freq", "high_q_dur", "low_q_freq", "low_q_dur")}
    out["flow_availability"] = 100.0 * ok.mean() if q.size else np.nan
    if ok.sum() < 30:
        return out
    qv = q[ok]
    q_mean = qv.mean()
    both = ok & np.isfinite(p)
    out["q_mean"] = q_mean
    out["runoff_ratio"] = q[both].mean() / p[both].mean() if both.any() and p[both].mean() > 0 else np.nan
    ann = pd.DataFrame({"y": years[both], "q": q[both], "p": p[both]}).groupby("y").agg(
        q=("q", "mean"), p=("p", "mean"), n=("q", "size"))
    ann = ann[ann["n"] >= 300]
    if len(ann) >= 2:
        qm, pm = ann["q"].mean(), ann["p"].mean()
        dp = ann["p"] - pm
        el = ((ann["q"] - qm) / dp * pm / qm)[dp != 0]
        out["streamflow_elas"] = float(el.median()) if len(el) else np.nan
    q33, q66 = np.percentile(qv, 67), np.percentile(qv, 34)  # exceeded 33 % / 66 % of the time
    out["slope_fdc"] = (np.log(q33) - np.log(q66)) / (0.66 - 0.33) if q33 > 0 and q66 > 0 else np.nan
    out["bfi"] = bfi(q)
    for pct in (10, 25, 50, 75, 90):
        out[f"q_{pct}"] = float(np.percentile(qv, pct))
    out["q_zero"] = 100.0 * float((qv == 0).mean())
    yrs = ok.sum() / DAYS_PER_YEAR
    n_hi, out["high_q_dur"] = _runs(q > 9.0 * out["q_50"], ok)
    n_lo, out["low_q_dur"] = _runs(q < 0.2 * q_mean, ok)
    out["high_q_freq"], out["low_q_freq"] = n_hi / yrs, n_lo / yrs
    return out


def hydro(flow: pd.DataFrame | None, forcing: pd.DataFrame, start, end) -> dict:
    """Signatures of one gauge over start..end (`flow`: streamflow frame with q_mm_day; None = no record)."""
    if flow is None:
        row = hydro_row(np.array([]), np.array([]), np.array([]))
        row["flow_availability"] = 0.0
    else:
        f = _cut(flow, start, end).reset_index(drop=True)
        p = _cut(forcing, start, end).reset_index(drop=True)
        row = hydro_row(f["q_mm_day"].to_numpy("float64"), p["prcp(mm/day)"].to_numpy("float64"), f["year"].to_numpy())
    row["hydro_start"], row["hydro_end"] = str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())
    return row
