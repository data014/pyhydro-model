# pyhydro

pyhydro turns one CWC river basin into a CAMELS-style dataset of **mini-catchments**, about 50–100 km² each, and of
the **gauges** that drain them. It writes static attributes, daily forcings and observed streamflow, ready for
hydrological models and machine learning.

pyhydro does the preprocessing and the modelling only. **Every input comes from the data_ingestion repository**
(`D:\IITD\data_ingestion`, set as `ingestion:` in `configs/pyhydro.yaml`); this repository holds no data.

| data_ingestion path | Used for |
|---|---|
| `data/basins/basins_index.json` | basin id → folder (`06` → `data/basins/06_subernarekha`) |
| `data/basins/<slug>/basin.geojson` | basin boundary |
| `data/basins/<slug>/dem/srtm_gl1_30m.tif` | delineation, `topo` |
| `data/basins/<slug>/lulc/esa_worldcover_10m_<year>.tif` | `land`, curve number. ESA WorldCover is the only land-cover source. |
| `data/basins/<slug>/soil/hwsd2_smu_30arcsec.tif`, `hwsd2_layers.csv` | `soil`, hydrologic soil group |
| `data/basins/<slug>/streamflow/stations.csv`, `streamflow.csv` | the gauges, `gauges/streamflow.csv`, `hydro` |
| `data/basins/<slug>/forcings/timeseries.csv` | only to check pyhydro's own IMD reader |
| `data/raw/forcings_imd/{rain,tmax,tmin}/<year>.grd` | daily forcings per mini-catchment and gauge |
| `data/metadata/forcings_imd.json`, `lulc_esa_worldcover.json`, `validation_report.json` | IMD grids, LULC legend, ingestion QA |
| `GRanD_Version_1_1/GRanD_dams_v1_1.shp` | dams, `anth` |
| `GLHYMPS/GLHYMPS.shp` | permeability, porosity and rock classes, `geol` |
| `CAMELS_IND_All_Catchments/` | area / IoU reference check of each gauge watershed; the benchmark |

Only two hand-made tables live here, in `configs/`: `data_split.json` (training years per station) and
`gauge_overrides.csv` (checked gauge coordinates).

## Run it

Set up the environment with [uv](https://docs.astral.sh/uv/) (Python 3.12, pinned in `.python-version`). GDAL comes
bundled in the `rasterio` and `pyogrio` wheels, so conda is not needed:

```powershell
uv venv venv_pyhydro --python 3.12
uv pip install --python venv_pyhydro\Scripts\python.exe -e ".[dev]"   # ".[dev,ml]" for the model notebooks, see notebooks/README.md
venv_pyhydro\Scripts\activate
```

```bash
pyhydro check configs/pyhydro.yaml --basin 06                  # check the inputs of basin 06 (Subernarekha)
pyhydro run   configs/pyhydro.yaml --basin 06                  # build everything -> outputs_min50/06_subernarekha/
pyhydro run   configs/pyhydro.yaml --basin 06 --save-rasters   # also keep the 30 m rasters (large)
```

See [usage.md](usage.md) for when to use which command, how to read the outputs, and common fixes.

`--basin` takes the CWC basin id (`bacode`): 06 Subernarekha is the smallest (≈ 2 min, 5 GB of RAM), and 04 Krishna
needs ≈ 40 GB. Everything else is set in `configs/pyhydro.yaml`.

## What you get

```
outputs_min50/06_subernarekha/
  attributes/            name, topo, clim, land, soil, geol, anth (.csv)   one row per mini-catchment (mini_id)
  forcings/              0600001.csv, 0600002.csv, ...                    daily rain, tmax, tmin, tavg, pet per mini
  gauges/
    gauges.csv           every station: where it snapped, its outlet mini, its upstream minis, QA flags
    attributes/          the same groups + hydro, one row per gauge (station_code), for the whole watershed
    forcings/            <station_code>.csv                               daily forcing of the whole watershed
    streamflow.csv       year, month, day + one column of discharge (m3/s) per station
  basin.gpkg             maps: boundary, mini_catchments, streams, outlets, gauges, gauge_watersheds (open in QGIS)
  checks.csv             every quality check (PASS / WARN / FAIL / INFO)
  run.json               settings, grid, timings, memory
```

The layout and column names follow CAMELS-IND: `attributes_csv/` and `catchment_mean_forcings/`. Every CWC gauge is
the outlet of a mini-catchment, so a gauge's watershed is exactly the list of minis in `upstream_mini_ids`.

| Group | Source (all from data_ingestion) | What it holds |
|---|---|---|
| `name` | CWC stations, pyhydro delineation | ids, basin, Pfafstetter code, the gauge at a mini's outlet |
| `topo` | SRTM 30 m | area, elevation, slope, stream length, flow paths, the downstream mini (`down_mini_id`) |
| `clim` | IMD rain 0.25°, temperature 1°, Hargreaves PET | mean rain and PET, aridity, wet and dry spells |
| `land` | ESA WorldCover 2021 (the only land-cover source) | class shares, dominant class, curve number |
| `soil` | HWSD v2.0 | sand, silt, clay, gravel, bulk density, organic carbon, available water, hydrologic soil groups |
| `geol` | GLHYMPS 2.0 | permeability, porosity, and the shares of crystalline, volcanic, carbonate, siliciclastic and unconsolidated rock |
| `anth` | GRanD v1.1 | dams, storage, main uses |
| `hydro` (gauges only) | CWC discharge | streamflow signatures, for evaluation only |

How each column compares with CAMELS-IND (same, similar, different, or only in one dataset) is listed in
`docs/camels_ind_pyhydro_map.xlsx`.

## Use the outputs

```python
import pandas as pd

d = "outputs_min50/06_subernarekha"
ids = {"mini_id": str, "station_code": str, "outlet_mini_id": str, "upstream_mini_ids": str}  # keep leading zeros

topo = pd.read_csv(f"{d}/attributes/topo.csv", dtype=ids).set_index("mini_id")     # one row per mini-catchment
rain = pd.read_csv(f"{d}/forcings/0600001.csv")                                    # one mini's daily forcing

gauges = pd.read_csv(f"{d}/gauges/gauges.csv", dtype=ids).set_index("station_code")
g = gauges.loc["009-erdbwn"]                                                       # Ghatsila
minis = g["upstream_mini_ids"].split(";")                                          # its mini-catchments
q = pd.read_csv(f"{d}/gauges/streamflow.csv")[["year", "month", "day", "009-erdbwn"]]
lumped = pd.read_csv(f"{d}/gauges/forcings/009-erdbwn.csv")                        # whole-watershed forcing

# a distributed model: forcings of the gauge's minis, routed along topo["down_mini_id"]
x = {m: pd.read_csv(f"{d}/forcings/{m}.csv") for m in minis}
```

- **Before using a gauge:** check `status == "ok"` and `suspect == False` in `gauges.csv`. A suspect gauge reports
  more water than rain falls on its delineated area, which usually means bad coordinates. Correct them in
  `configs/gauge_overrides.csv` and run again.
- **Leakage:** `hydro` describes observed streamflow; use it for evaluation, never as a model input.
- **Training years:** the gauge `clim` and `hydro` rows use the gauge's training years from
  `configs/data_split.json`. Only the Krishna gauges are listed there so far; any other gauge uses the whole `period`,
  test years included, until it is added. Mini `clim` rows always use the whole `period`.

Every column is defined, with its formula and source, in `docs/attributes.md`.

## Docs

- `docs/attributes.md`: every attribute and forcing column: definition, unit, source, caveats
- `docs/delineation.md`: working grid, mini-catchments, gauges as outlets, all checks, memory
- `docs/variables.md`: every column in plain words, and why it matters
- `docs/camels_ind_pyhydro_map.xlsx`: every CAMELS-IND and pyhydro column side by side: match, units, sources, notes

## Tests

```bash
pytest   # a small synthetic data_ingestion tree, end to end (~15 s)
```
