"""The run config: one YAML for every basin (configs/pyhydro.yaml). This module is the schema.

Every input comes from the data_ingestion repo (`ingestion`, see ingestion.py), including GRanD,
GLHYMPS and CAMELS-IND; the basin is chosen on the command line
(`--basin 04`). Relative paths resolve against `root`, which is relative to the YAML's folder.
An unknown key is an error. Outputs go to <output.dir>/<basin slug>/ (e.g. outputs/06_subernarekha/).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GridConfig(_Section):
    """The working grid every input is warped onto."""

    crs: str = "auto"  # auto = basin-centred Albers equal-area (WGS 84); or any projected CRS string
    resolution_m: float = 30.0
    buffer_m: float = 2000.0  # padding around the basin polygon bbox


class LandConfig(_Section):
    """ESA WorldCover LULC: the year used and the class groups of land.csv (docs/attributes.md)."""

    year: int = 2021
    nodata: int = 0
    groups: dict[str, list[int]] = Field(default_factory=lambda: {
        "trees": [10], "crops": [40], "built_area": [50], "range": [20, 30],
        "bare": [60, 100], "water": [80, 90, 95], "snow": [70]})
    cn_table: Path | None = None  # None = package data/cn_esa.csv


class PeriodConfig(_Section):
    start: str = "1980-01-01"
    end: str = "2025-12-31"


class ConditioningConfig(_Section):
    nodata: float = -9999.0
    fill_max_depth: float = -1.0  # -1 = unlimited


class StreamsConfig(_Section):
    threshold_km2: float = 5.0


class SnappingConfig(_Section):
    river_id_col: str = "UID_River"
    river_name_col: str = "rivname"
    river_search_radius_m: float = 3000.0
    river_corridor_m: float = 500.0
    radius_m: float = 1500.0
    radius_max_m: float = 3000.0
    min_uparea_km2: float | None = None  # None = streams.threshold_km2
    mainstem_uparea_frac: float = 0.5
    share_outlet_m: float = 1500.0  # two gauges on one stream this close (snapped cells) and with upstream areas
    share_outlet_area_frac: float = 0.01  # this close share one outlet; 0 m = only when they snap to the same cell
    min_gauge_area_km2: float = 50.0  # a gauge draining less is `unconfirmed_small`: no mini-catchment until its
    #                                   position is confirmed in gauge_overrides (0 = off)
    max_pct_missing: float = 100.0  # record-quality gates of snapping.snap_gauges (pass-through)
    min_record_years: float = 0.0


class PfafstetterConfig(_Section):
    depth_mode: Literal["adaptive", "fixed"] = "adaptive"
    depth: int = 4  # fixed mode
    depth_min: int = 1
    depth_max: int = 5
    target_unit_area_km2: float = 100.0
    min_units_per_parent: int = 1
    max_units_per_parent: int = 100_000


class ReachConfig(_Section):
    min_reach_length_m: float = 0.0


class PartitionConfig(_Section):
    method: Literal["pfafstetter", "reach"] = "pfafstetter"
    min_stream_uparea_km2: float | None = None  # None = streams.threshold_km2
    min_unit_area_km2: float = 50.0  # smaller units are merged downstream (a gauge outlet is always kept)
    min_outlet_area_km2: float | None = None  # a final outlet draining less gets no unit; None = min_unit_area_km2
    merge_undersized: bool = True
    merge_max_passes: int = 10
    pfafstetter: PfafstetterConfig = Field(default_factory=PfafstetterConfig)
    reach: ReachConfig = Field(default_factory=ReachConfig)


class StreamflowConfig(_Section):
    qc_sentinel_values: list[float] = Field(default_factory=lambda: [-999.0, -9999.0])
    qc_min_cms: float = 0.0
    qc_max_mm_per_day: float = 500.0


class OutputConfig(_Section):
    dir: Path = Path("outputs")


class ExtraStationsConfig(_Section):
    """Gauges not (yet) in data_ingestion, e.g. a hand-picked list: coordinates only, no streamflow needed.
    Columns station_code, station_name, latitude, longitude (or lat, lon), optional basin_file / river_name.
    Rows are used for the basins in `basins` whose name matches `basin_file` (any row when it is absent);
    a station_code already in data_ingestion keeps the ingestion row."""

    file: Path | None = None
    basins: list[str] = Field(default_factory=list)


class PartsConfig(_Section):
    """Basins too large for memory at the grid resolution are delineated part by part (parts.py):
    one CWC sub-basin at a time, upstream first, the flow of every upstream part passed on as inflow."""

    shapefile: Path | None = None  # CWC sub-basins: Basin_Code, Sub_Basin
    basins: list[str] = Field(default_factory=list)  # basin ids run by parts; every other basin runs whole
    order: dict[str, list[str]] = Field(default_factory=dict)  # basin id -> Sub_Basin names upstream-first
    #                                                            (only if the automatic order finds a cycle)
    dag_resolution_m: float = 90.0  # whole-basin D8 that draws the part edges on the divides and orders them
    dag_min_uparea_km2: float = 50.0  # a river crossing a CWC edge with at least this area is a part outlet
    min_fragment_km2: float = 15.0  # a detached sub-basin fragment smaller than this goes to its neighbour
    max_unrouted_frac: float = 0.005  # FAIL if part outflow that cannot be routed exceeds this share of the basin


class RunConfig(_Section):
    root: Path = Path("..")
    ingestion: Path  # the data_ingestion repository root
    grid: GridConfig = Field(default_factory=GridConfig)
    land: LandConfig = Field(default_factory=LandConfig)
    period: PeriodConfig = Field(default_factory=PeriodConfig)
    river_network: Path | None = None  # optional line layer that anchors the gauge snap
    gauge_overrides: Path | None = Path("configs/gauge_overrides.csv")  # station_code,lon,lat,note[,confirmed]
    runoff_ratio_max: float = 1.5  # a gauge above this observed runoff ratio is flagged `suspect`
    data_split: Path | None = None  # {station_code: {train, val, test}}; clim/hydro use training years
    conditioning: ConditioningConfig = Field(default_factory=ConditioningConfig)
    streams: StreamsConfig = Field(default_factory=StreamsConfig)
    snapping: SnappingConfig = Field(default_factory=SnappingConfig)
    partition: PartitionConfig = Field(default_factory=PartitionConfig)
    streamflow: StreamflowConfig = Field(default_factory=StreamflowConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    parts: PartsConfig = Field(default_factory=PartsConfig)
    extra_stations: ExtraStationsConfig = Field(default_factory=ExtraStationsConfig)

    @property
    def snap_min_uparea_km2(self) -> float:
        return self.snapping.min_uparea_km2 or self.streams.threshold_km2

    @property
    def partition_min_stream_km2(self) -> float:
        return self.partition.min_stream_uparea_km2 or self.streams.threshold_km2

    @property
    def partition_min_outlet_km2(self) -> float:
        p = self.partition
        return p.min_unit_area_km2 if p.min_outlet_area_km2 is None else p.min_outlet_area_km2

    def resolve_paths(self, base: Path) -> RunConfig:
        root = (base / self.root).resolve()

        def fix(model: BaseModel):
            for name, value in model:
                if isinstance(value, Path) and not value.is_absolute():
                    setattr(model, name, (root / value).resolve())
                elif isinstance(value, BaseModel):
                    fix(value)

        self.root = root
        fix(self)
        return self


def safe_name(name: str) -> str:
    """'East flowing rivers (Pennar)' -> 'East_flowing_rivers_Pennar'; 'shimoga' -> 'Shimoga'."""
    words = re.findall(r"[A-Za-z0-9]+", str(name))
    assert words, f"name {name!r} has no letters or digits"
    out = "_".join(words)
    return out[0].upper() + out[1:]


def safe_code(code: str) -> str:
    """Station code for a folder name: '042-UKD PUNE' -> '042-UKD-PUNE', '01 02 17 005' -> '01-02-17-005'."""
    out = re.sub(r"[^A-Za-z0-9-]+", "-", str(code).strip()).strip("-")
    assert out, f"station code {code!r} has no letters or digits"
    return out


def load_config(path: str | Path) -> RunConfig:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return RunConfig.model_validate(raw).resolve_paths(path.resolve().parent)
