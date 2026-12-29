# Usage

All commands run in PowerShell from `D:\IITD\pyhydro-main` with the project venv active
(`venv_pyhydro\Scripts\Activate.ps1`; set it up with uv as in [README.md](README.md#run-it)).
A basin is chosen by its CWC id (`bacode`): `06` Subernarekha, `11` Sabarmati, `04` Krishna, `2A` Ganga, …

## 1. Make sure the inputs exist (data_ingestion)

pyhydro reads everything from `D:\IITD\data_ingestion\data\basins\<id>_<name>\`, plus GRanD (`GRanD_Version_1_1\`),
GLHYMPS (`GLHYMPS\`) and CAMELS-IND (`CAMELS_IND_All_Catchments\`) at its root. The full list is in
[README.md](README.md). If a basin is new, or `pyhydro check` reports a missing file, fill it there first:

```powershell
cd D:\IITD\data_ingestion
python run_ingestion.py --basins 11                       # all datasets for basin 11
python run_ingestion.py --datasets lulc --basins 11       # only one dataset (dem, lulc, soil, forcings, streamflow)
python validate.py --basins 11                            # ingestion QA (removes the ingestion_validation WARN)
cd D:\IITD\pyhydro-main
```

Only `basin.geojson` is missing (error `basin.geojson: No such file or directory`):

```powershell
cd D:\IITD\data_ingestion
D:\IITD\pyhydro-main\venv_pyhydro\Scripts\python -c "from ingest import basins as B; B.write_basin_vectors()"
```

Gauges that aren't in data_ingestion yet (coordinates only, no streamflow) can be added with
`extra_stations` in the config: a CSV with station_code, station_name, latitude, longitude and basin_file,
used for the basin ids listed. Ganga (2A) uses `../work/Selected_Stations.csv`. These gauges get
watersheds, static attributes and forcings. Their streamflow and hydro columns stay empty until the data
is ingested.

## 2. Check, then run

| Command | When to use it |
|---|---|
| `pyhydro check configs/pyhydro.yaml --basin 11` | First, for every new basin or after re-ingesting. Takes seconds and lists every input problem. |
| `pyhydro run configs/pyhydro.yaml --basin 11` | The normal run. It builds everything in `outputs/11_sabarmati/`. |
| `pyhydro run configs/pyhydro.yaml --basin 11 --save-rasters` | Only when you want to inspect the 30 m grids (DEM, LULC, D8, upstream area, mini-catchment raster) in QGIS. This needs a lot of disk space. |
| add `-v` before the command (`pyhydro -v run ...`) | To debug a run; it prints DEBUG logs. |

A run overwrites that basin's output folder. Memory and time grow with basin area: about 5 GB and 7 min for basin 06,
and about 40 GB for Krishna.

## 3. Read the results

| File | Look at it for |
|---|---|
| `checks.csv` | **Always first.** Any `FAIL` means the outputs are not usable. Read every `WARN` too. |
| `gauges/gauges.csv` | Where each gauge snapped, its area, and `suspect` flags |
| `basin.gpkg` (QGIS) | Mini-catchments, streams, gauges and watersheds on a map |
| `attributes/*.csv` | Static features per mini-catchment (`mini_id`) |
| `gauges/attributes/*.csv` | The same features for each gauge's whole watershed (`station_code`) |
| `forcings/<mini_id>.csv`, `gauges/forcings/<code>.csv` | Daily rain, tmax, tmin, tavg, PET |
| `gauges/streamflow.csv` | Observed discharge (m³/s), one column per gauge |

What each column means, where it comes from and why it matters: [docs/variables.md](docs/variables.md). The formal
definitions are in [docs/attributes.md](docs/attributes.md), and the delineation method is in
[docs/delineation.md](docs/delineation.md).

## 4. Train and compare the models

All settings of the six models (periods, features, hyperparameters, learning rate) are in `configs/experiments.yaml`.
What they are and what each comparison shows: [docs/LSTM_Setup.md](docs/LSTM_Setup.md).

```powershell
venv_pyhydro\Scripts\python -m model.run --basin 04 --model all                       # the six models in turn
venv_pyhydro\Scripts\python -m model.run --basin 04 --model all --lr-strategy plateau # the adaptive learning rate
venv_pyhydro\Scripts\python -m model.compare_experiments --basin 04                   # add --lr-strategy plateau for those
```

Try a basin first with a tiny run: add `--epochs 2 --seeds 1 --hidden-size 8 --run-tag smoke`.

## 5. Common fixes

| Symptom | What to do |
|---|---|
| A gauge is `suspect`, or its runoff ratio is far above 1 | The gauge snapped onto a tributary. Put corrected `lon, lat` in `configs/gauge_overrides.csv` and run again. |
| `land.year ...: no lulc/esa_worldcover_10m_<year>.tif` | Ingest ESA LULC for that basin (step 1), or change `land.year` in the config. |
| `glhymps` or `grand_dams` WARN | Put `GLHYMPS\` or `GRanD_Version_1_1\` back at the data_ingestion root. Until then `geol.csv` holds ids only, or no dams are counted. |
| Out of memory | Close other programs. A basin that doesn't fit at 30 m can run part by part: add its id to `parts.basins` (CWC sub-basins, docs/delineation.md section 7). 03 Godavari and 2A Ganga are already listed. |

## 6. Settings you may change (`configs/pyhydro.yaml`)

| Setting | Effect | Change it when |
|---|---|---|
| `partition.pfafstetter.depth_mode`, `depth` | Fixed Pfafstetter level per gauge area. Level 1 gives at most 9 units, and a higher level gives more, smaller units. | You sweep the unit size |
| `depth_mode: adaptive` + `target_unit_area_km2` | Picks the level whose mean unit area is nearest the target | You want roughly equal-sized units |
| `partition.method: reach` | One unit per stream reach instead of Pfafstetter | You compare discretizations |
| `partition.min_unit_area_km2` | Merges smaller units downstream | Units come out too small |
| `streams.threshold_km2` | Upstream area that starts a stream | You want a denser or sparser network |
| `period.start`, `period.end` | Forcing and streamflow dates | You need a different time window |
| `land.year` | ESA WorldCover year | A second year (2020) is ingested |

Run `pyhydro check` again after editing the config. The config is validated when it loads, so a typo stops the run
immediately.
