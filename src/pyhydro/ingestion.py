"""The data_ingestion repository as pyhydro's input: one basin's files, by basin id.

This is the only module that knows the data_ingestion layout (its README, "Output layout"):

    <ingestion>/data/basins/basins_index.json          basin_id -> folder
    <ingestion>/data/basins/<slug>/basin.geojson       boundary (EPSG:4326)
        dem/srtm_gl1_30m.tif  lulc/esa_worldcover_10m_<year>.tif  soil/hwsd2_smu_30arcsec.tif, hwsd2_layers.csv
        streamflow/streamflow.csv (date x station_code), streamflow/stations.csv
        forcings/timeseries.csv (basin mean, used only to check pyhydro's own forcing reader)
    <ingestion>/data/raw/forcings_imd/{rain,tmax,tmin}/<year>.grd   gridded IMD forcing
    <ingestion>/data/metadata/forcings_imd.json        IMD grid definitions
    <ingestion>/data/metadata/lulc_esa_worldcover.json  ESA WorldCover legend
    <ingestion>/data/metadata/validation_report.json   ingestion QA
    <ingestion>/GRanD_Version_1_1/GRanD_dams_v1_1.shp  GRanD v1.1 dam points (anth)
    <ingestion>/GLHYMPS/GLHYMPS.shp                    GLHYMPS 2.0 permeability / porosity polygons (geol)
    <ingestion>/CAMELS_IND_All_Catchments/             CAMELS-IND, for the area / IoU reference check of a gauge

Land cover is ESA WorldCover only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import pandas as pd

FORCING_VARS = ("rain", "tmax", "tmin")


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class BasinInputs:
    root: Path  # data_ingestion repository root
    basin_id: str
    basin_name: str
    slug: str
    folder: Path
    boundary: Path
    dem: Path
    lulc: dict[int, Path]  # ESA WorldCover year -> raster
    soil: Path
    soil_layers: Path
    streamflow: Path | None
    stations: Path | None
    forcing_mean: Path | None
    imd_dir: Path
    imd_grids: dict = field(default_factory=dict)  # var -> {grid: {lon0, lat0, step, nlon, nlat}, missing}
    lulc_legend: dict[int, str] = field(default_factory=dict)
    dams: Path | None = None  # GRanD dams, shared by every basin
    geology: Path | None = None  # GLHYMPS 2.0
    camels_dir: Path | None = None  # CAMELS-IND

    @classmethod
    def load(cls, root, basin_id: str) -> BasinInputs:
        root = Path(root)
        data = root / "data"
        index = _json(data / "basins" / "basins_index.json")
        hit = [b for b in index["basins"] if str(b["basin_id"]) == str(basin_id)]
        known = sorted(str(b["basin_id"]) for b in index["basins"])
        assert len(hit) == 1, f"basin id {basin_id!r} not in {data / 'basins' / 'basins_index.json'} (have {known})"
        b = hit[0]
        folder = root / b["folder"]
        lulc = {}
        for p in sorted((folder / "lulc").glob("esa_worldcover_10m_*.tif")):
            m = re.fullmatch(r"esa_worldcover_10m_(\d{4})\.tif", p.name)
            if m:
                lulc[int(m.group(1))] = p
        meta = data / "metadata"
        imd = _json(meta / "forcings_imd.json")["variables"]
        legend = _json(meta / "lulc_esa_worldcover.json").get("legend", {})

        def opt(p: Path):
            return p if p.exists() else None

        return cls(
            root=root, basin_id=str(b["basin_id"]), basin_name=b["basin_name"], slug=b["slug"], folder=folder,
            boundary=folder / "basin.geojson", dem=folder / "dem" / "srtm_gl1_30m.tif", lulc=lulc,
            soil=folder / "soil" / "hwsd2_smu_30arcsec.tif", soil_layers=folder / "soil" / "hwsd2_layers.csv",
            streamflow=opt(folder / "streamflow" / "streamflow.csv"),
            stations=opt(folder / "streamflow" / "stations.csv"),
            forcing_mean=opt(folder / "forcings" / "timeseries.csv"),
            imd_dir=data / "raw" / "forcings_imd",
            imd_grids={v: {"grid": imd[v]["grid"], "missing": float(imd[v]["missing"])} for v in FORCING_VARS},
            lulc_legend={int(k): str(v) for k, v in legend.items()},
            dams=opt(root / "GRanD_Version_1_1" / "GRanD_dams_v1_1.shp"),
            geology=opt(root / "GLHYMPS" / "GLHYMPS.shp"),
            camels_dir=opt(root / "CAMELS_IND_All_Catchments"),
        )

    def polygon(self) -> gpd.GeoDataFrame:
        """The basin boundary as a one-row GeoDataFrame (dissolved, EPSG:4326)."""
        gdf = gpd.read_file(self.boundary)
        assert gdf.crs is not None, f"{self.boundary} has no CRS"
        return gpd.GeoDataFrame({"basin_id": [self.basin_id], "basin_name": [self.basin_name]},
                                geometry=[gdf.to_crs(4326).union_all()], crs=4326)

    def validation_rows(self) -> list[dict]:
        """data_ingestion's validate.py rows that concern this basin."""
        path = self.root / "data" / "metadata" / "validation_report.json"
        if not path.exists():
            return []
        rows = _json(path).get("checks", [])
        mine = re.compile(rf"(^|/){re.escape(self.slug)}(/|$)|basin {re.escape(self.basin_id)}$")
        return [r for r in rows if mine.search(str(r.get("target", "")))]


def stations(binp: BasinInputs) -> pd.DataFrame:
    """The basin's CWC gauges: station_code (the key), name, river, lon, lat."""
    assert binp.stations is not None, f"basin {binp.basin_id} has no streamflow/stations.csv"
    s = pd.read_csv(binp.stations, dtype={"station_code": str})
    s["station_code"] = s["station_code"].str.strip()
    assert s["station_code"].is_unique, f"{binp.stations}: a station_code is listed twice"
    out = pd.DataFrame({"station_code": s["station_code"], "name": s["station_name"].astype(str).str.strip(),
                        "river": s.get("river_name", pd.Series("", index=s.index)).fillna("").astype(str),
                        "lon": s["lon"].astype(float), "lat": s["lat"].astype(float)})
    return out.reset_index(drop=True)
