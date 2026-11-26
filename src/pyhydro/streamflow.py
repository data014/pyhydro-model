"""Quality-gated daily discharge at a gauge, from the basin's streamflow.csv (data_ingestion).

data_ingestion already keeps one value per station-day (QOB > QCO > HQ0 > HQ2 > IQ0) and copies
values as stored. Here a flagged day keeps its raw value in q_raw_cms and gets q_cms = NaN, so
nothing is destroyed and nothing suspect trains a model. q_flag: 0 no data, 1 ok, 3 sentinel,
4 negative, 5 implausible (q_mm_day over the watershed above qc_max_mm_per_day).
"""

from __future__ import annotations

import functools

import numpy as np
import pandas as pd

FLAG_NO_DATA, FLAG_OK, FLAG_SENTINEL, FLAG_NEGATIVE, FLAG_IMPLAUSIBLE = 0, 1, 3, 4, 5
STREAMFLOW_COLS = ["year", "month", "day", "q_cms", "q_mm_day", "q_flag", "q_raw_cms"]


@functools.lru_cache(maxsize=2)
def _table(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def gauge_series(raw: pd.Series, area_km2: float, index: pd.DatetimeIndex, qcfg) -> pd.DataFrame:
    """QC flags and depths of one station's daily values on `index`."""
    q_raw = raw.reindex(index).to_numpy("float64")
    flag = np.where(np.isfinite(q_raw), FLAG_OK, FLAG_NO_DATA).astype("int8")
    have = flag == FLAG_OK
    sentinel = have & np.isin(q_raw, np.array(qcfg.qc_sentinel_values))
    flag[sentinel] = FLAG_SENTINEL
    negative = have & ~sentinel & (q_raw < qcfg.qc_min_cms)
    flag[negative] = FLAG_NEGATIVE
    q_mm = q_raw * 86400.0 / (area_km2 * 1e6) * 1000.0
    flag[have & ~sentinel & ~negative & (q_mm > qcfg.qc_max_mm_per_day)] = FLAG_IMPLAUSIBLE
    ok = flag == FLAG_OK
    return pd.DataFrame({"year": index.year, "month": index.month, "day": index.day,
                         "q_cms": np.where(ok, q_raw, np.nan), "q_mm_day": np.where(ok, q_mm, np.nan),
                         "q_flag": flag, "q_raw_cms": q_raw})


def gauge_streamflow(station_code: str, area_km2: float, path, qcfg, index: pd.DatetimeIndex) -> pd.DataFrame | None:
    """Daily QC'd discharge of one station on `index`; None if the table has no column for it."""
    if path is None:
        return None
    table = _table(str(path))
    cols = {c.upper(): c for c in table.columns}
    col = cols.get(str(station_code).strip().upper())
    if col is None:
        return None
    return gauge_series(table[col], area_km2, index, qcfg)
