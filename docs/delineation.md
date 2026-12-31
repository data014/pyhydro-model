# Delineation: one basin, its mini-catchments and its gauges

Every input comes from the data_ingestion repository (`D:\IITD\data_ingestion`, path `ingestion` in the config). A
basin is selected by its CWC id, and one command builds everything:

```
pyhydro check cfg --basin 06                   check the basin's data_ingestion inputs   -> <slug>/checks.csv
pyhydro run   cfg --basin 06 [--save-rasters]  grid, mini-catchments, gauges, attributes -> <slug>/
```

`<slug>` is the data_ingestion basin folder name, for example `06_subernarekha`. The gauges are the CWC stations of
the basin's `streamflow/stations.csv`, keyed by **station code**.

## 1. Input checks

`pyhydro check` (and the start of `pyhydro run`) reads only metadata, small tables and sample windows.

| Check | Rule | Level |
|---|---|---|
| `basin_polygon` | `basin.geojson` exists and is not empty (repaired with `make_valid` if invalid → WARN) | FAIL |
| `ingestion_validation`, `ingestion_<check>` | data_ingestion's `validate.py` rows for this basin; a fail → FAIL, a warn → WARN | FAIL / WARN |
| `lulc_year` | the basin has `lulc/esa_worldcover_10m_<land.year>.tif` | FAIL |
| `open_<layer>`, `crs_<layer>`, `nodata_<layer>` | DEM, soil and LULC open, have a CRS and a nodata value | FAIL / WARN |
| `polygon_inside_<layer>` | the basin polygon lies inside each raster (within half a cell, since the ingestion clip uses `all_touched`) | FAIL |
| `classes_lulc` | sampled LULC classes belong to the ESA WorldCover legend | WARN |
| `soil_units_in_table` | every SMU id of the soil raster is in `hwsd2_layers.csv` | WARN |
| `forcing_files_<var>` | an IMD `.grd` exists for every year of `period` | FAIL |
| `forcing_grid_<var>` | at most 20 % of the basin outside the IMD grid | FAIL |
| `forcing_reader_<var>` | pyhydro's `.grd` reader and areal weights reproduce data_ingestion's basin-mean `forcings/timeseries.csv` for the last year (max \|Δ\| ≤ 0.05) | FAIL |
| `stations`, `streamflow` | the basin has gauges and a streamflow table | WARN |
| `grand_dams`, `glhymps` | `GRanD_Version_1_1/GRanD_dams_v1_1.shp` and `GLHYMPS/GLHYMPS.shp` exist at the data_ingestion root (else no dams are counted / `geol.csv` holds ids only) | WARN |
| `camels_reference` | `CAMELS_IND_All_Catchments/` exists at the data_ingestion root (else gauge areas are not compared) | INFO |

After the warp (section 2), `pyhydro run` adds checks on the working grid:

| Check | Rule | Level |
|---|---|---|
| `same_grid_<raster>` | LULC and soil have the DEM's CRS, origin, cell size and shape | FAIL |
| `coverage_<raster>` | ≥ 99.5 % of the sampled basin cells have data | FAIL (DEM), WARN |
| `dem_range` | −100 m < min and max < 9000 m (sampled) | FAIL |

## 2. Working grid

The data_ingestion rasters keep their native grids:
- DEM: SRTM, 1″, EPSG:4326;
- LULC: ESA WorldCover 2021, 1/12000° (~10 m), EPSG:4326;
- soil: HWSD, 30″, EPSG:4326.

The cell-exact zonal statistics need one grid, so the basin step warps all of them onto a common working grid.
- **CRS:** `grid.crs: auto` builds an Albers equal-area projection centred on the basin, with standard parallels at
  1/6 and 5/6 of its latitude range (Snyder, 1987). Cell areas are then exact, and scale distortion stays small even
  for basins as large as the Krishna or the Ganga. Any projected CRS can be set instead.
- **Cells:** `grid.resolution_m` (30 m, close to SRTM's native cell), covering the polygon bbox plus `grid.buffer_m`,
  aligned to whole cells.
- **Resampling:** bilinear for the DEM, nearest for the LULC classes and the HWSD soil units. For the 10 m LULC,
  nearest is a systematic sample of the pixel under each 30 m cell centre, so class fractions stay unbiased. The warp runs in strips
  of rows through a GDAL warped VRT, so it needs little memory.
- **Output:** `rasters/{dem, lulc, soil_smu}.tif`. The folder is deleted at the end of
  the run unless `--save-rasters` is given. A kept raster that is already on the grid and newer than its source is not
  warped again.

## 3. Basin step

1. **Mask.** Cells outside the basin polygon are set to nodata, which puts the basin divides on the CWC boundary.
   A catchment that reaches beyond that boundary loses the outside part (Mathura and Etawah: about 6,800 km² each).
2. **Conditioning.** Priority-flood depression filling with D8 flow directions, draining to the edge of the valid
   area (Wang & Liu, 2006; pyflwdir, Eilander et al., 2021). Upstream area is accumulated along D8 paths.
3. **Gauges.** Every station of `stations.csv` is snapped onto the stream network.
   - Coordinates from `configs/gauge_overrides.csv` (`station_code, lon, lat, note, confirmed`) replace the reported ones.
     Leave `lon, lat` empty to keep the reported position.
   - CWC coordinates are rounded to 0.01° (about 1 km). Among the stream cells within `snapping.radius_m` (widened
     once to `radius_max_m`), the outlet is the cell **on the main stem** that lies **closest to the reported
     point**. A cell is on the main stem when its upstream area is at least `mainstem_uparea_frac` × the largest
     candidate's.
   - A station outside the basin polygon is `outside_basin`. One with no stream cell in reach is `not_snapped`.
   - **Small catchments.** A station whose whole catchment is below `snapping.min_gauge_area_km2` (50 km²) is
     `unconfirmed_small`: it keeps its row and flow record, but is no outlet and gets no mini. Such outlets are often
     on a side stream by mistake (Do et al., 2018, advise care below 50 km²). After checking its river and position
     by hand, write `confirmed = yes` in `configs/gauge_overrides.csv`.
   - **Shared outlets.** Two stations share one outlet when they snap to the same cell, or when they lie on the same
     stream within `snapping.share_outlet_m` (1.5 km) and their upstream areas differ by at most
     `share_outlet_area_frac` (1 %). The outlet is the most downstream of their cells. Every station keeps its own row,
     flow record and attributes, and `shared_outlet_with` names the others. A `gauges_share_outlet` WARN means that
     their river names differ, so one may be on the wrong river.
   - `gauge_near_confluence` is a WARN when a river within reach drains more than 1.2 × the area of the chosen cell.
   - Rivers are not burned into the DEM. On 206 gauges in 6 basins, burning fixed 4 gauges and broke 3.
4. **Mini-catchments with the gauges as outlets.** The parents are the terminal outlets and the snapped gauges:
   - **Terminal outlets:** the largest-uparea pit (the basin outlet), plus every other edge pit draining at least
     `partition.min_outlet_area_km2` (default: the same as `min_unit_area_km2`), for example delta mouths. Cells draining to smaller edge pits get no
     mini-catchment, and their share is reported as `unit_coverage_of_polygon`.
   - **Incremental areas:** one multi-outlet `basins` pass gives every parent its incremental area, i.e. its
     catchment minus the catchments of the parents upstream of it.
   - **Pfafstetter coding** (Verdin & Verdin, 1999) runs inside each incremental area at a fixed depth
     (`partition.pfafstetter.depth`, level 1 by default config: at most 9 units per parent), or, with
     `depth_mode: adaptive`, at the depth whose mean unit area is closest to `target_unit_area_km2`. The parent's outlet is always a unit outlet,
     so **every gauge is the outlet of exactly one mini-catchment** (gauges may share one), and its watershed is a set of whole minis.
   - **Merging:** a unit smaller than `partition.min_unit_area_km2` is merged into the next unit downstream by
     dropping its pour point, repeated until no unit is too small. A parent's own outlet unit cannot be dropped. If
     it is too small, the pour point just upstream of it is dropped instead. Minis that stay below the minimum are
     therefore outlets of gauges or final outlets. `mini_min_area` counts them, with a WARN for any other.
   - `partition.method: reach` gives one unit per stream reach instead.
5. **Partition and graph.** One multi-outlet `basins` pass labels every cell with the first unit outlet on its D8
   path. `down_mini_id` is the mini of the cell just below a mini's outlet (empty at a terminal outlet).
   - Mini ids rank outlets by upstream area: `<basin_id>00001` is the basin outlet.
   - `enclosed_by` (mini layer of `basin.gpkg`, and `gauges.csv` for a gauge's own mini) names the neighbour when more
     than 90 % of a mini's border lies on that one mini, with a WARN `mini_enclosed`. It is a reason to look, not an
     error: a real headwater can be enclosed.
   - Checks: ids unique, every `down_id` known, the graph acyclic, and graph area equal to D8 accumulation at each
     outlet.
6. **Streams.** Cells with upstream area ≥ `streams.threshold_km2`, vectorised from confluence to confluence, with
   Strahler order.

## 4. Gauges

For every ok gauge, `gauges/gauges.csv` lists:
- its outlet mini and all minis upstream (`upstream_mini_ids`);
- the gauges nested inside it (`upstream_gauges`), without those at the same outlet (`shared_outlet_with`);
- two areas: `area_km2` is the full upstream area, `local_area_km2` only the part below the next gauges upstream.

**Check `gauge_area_equals_uparea`.** The minis' areas must sum to the D8 upstream area at the snapped cell.

**Lumped files are computed directly over the watershed** (docs/attributes.md):
- attributes, from the 0/1 mask of the gauge's minis;
- forcing, over the dissolved watershed polygon.

**`suspect` flag.** A gauge is flagged `suspect` when its observed runoff ratio exceeds `runoff_ratio_max`, or when
most of its record is implausible for the delineated area, or when its watershed disagrees with the CAMELS-IND
catchment of the same station (IoU < 0.8, or area off by more than 20 %). In each case the snap most likely fell
on a tributary or on the wrong branch above a confluence.
Correct the coordinates in `configs/gauge_overrides.csv` and run again.

## 5. Outputs

```
outputs/06_subernarekha/
  attributes/            name, topo, clim, land, soil, geol, anth (.csv)   one row per mini_id
  forcings/              <mini_id>.csv                                     daily forcing per mini-catchment
  gauges/
    gauges.csv           every station: coordinates, snapping, status, outlet mini, upstream minis and gauges, QA
    attributes/          name, topo, clim, hydro, land, soil, geol, anth (.csv)   one row per station_code
    forcings/            <station_code>.csv                                      lumped watershed forcing
    streamflow.csv       year, month, day + one QC'd discharge column (m3/s) per station
  basin.gpkg             boundary | mini_catchments | streams | outlets | gauges | gauge_watersheds
  checks.csv             every check: inputs, basin, gauges
  run.json               config, working grid, sources, timings, peak memory
  rasters/               only with --save-rasters: dem, lulc, soil_smu, dem_conditioned, d8, uparea_km2,
                         mini_catchments (all on the working grid)
```

## 6. Memory

A basin run keeps the working grid in memory several times over: the DEM, the filled DEM, the D8 codes, the
upstream area, the labels and pyflwdir's int32 index arrays. `run.json` records `peak_rss_gb` and `cells`.

Smoke test, 18 Nov 2026: the CAMELS-IND Honnali catchment from the real data_ingestion files.
- Size: 14.8 M cells at 30 m.
- Time: 71 s, including the warp.
- Peak: 1.2 GB.

The design figure is about **60 B per cell**:

| Basin | Working grid | Estimated peak RAM |
|---|---|---|
| 04 Krishna | 23,472 × 28,053 = 0.66 G cells | ≈ 40 GB |
| 05 Cauvery | 12,796 × 16,119 = 0.21 G cells | ≈ 13 GB |
| 2A Ganga | 36,050 × 53,924 = 1.94 G cells | ≈ 117 GB |

The Ganga grid is close to pyflwdir's 2³¹-cell int32 limit. Godavari, Krishna, Ganga and basin 18 (Kutch, Saurashtra, Luni) therefore run part by part
at 30 m (section 7), not at a coarser resolution.

## 7. Large basins: part by part (`parts.py`)

Basins listed in `parts.basins` are delineated one CWC sub-basin at a time (`parts.shapefile`). Each part
fits in memory like any other basin, and the result has the same layout and meaning as a whole-basin run.

1. **Parts on the divides.** The CWC sub-basins are clipped to the basin. An overlap goes to the larger
   part. A gap, or a detached fragment smaller than `parts.min_fragment_km2`, goes to the neighbour
   with the longest shared border. A D8 of the whole basin at `parts.dag_resolution_m` (90 m) then finds
   every river that crosses from one sub-basin into another with at least `parts.dag_min_uparea_km2`.
   These crossing cells are the part outlets. Each cell takes the part of the first outlet on its D8
   path, and each pit takes the part it lies in. The parts are thus incremental catchments, the same way
   gauges split a basin: their edges lie on the DEM divides and are crossed by flow only at the outlets.
   A crossing that comes back into its own part is not an outlet. If two parts drain into each other
   (a river along a CWC border), the weakest crossings are dropped, with a WARN, or the order is set in
   `parts.order`.
2. **Order and grid.** Parts run upstream first. Every part is a window of one basin grid (the same CRS,
   with cells aligned to multiples of `grid.resolution_m`), so a cell on a part edge is the same cell in
   both parts. Before the fill, a part's internal-edge cells are raised by 10 km, except within
   2 × `dag_resolution_m` of its outlet crossings. Otherwise every edge cell is a possible outlet, and a
   flat, noisy river reach (common in SRTM along large rivers) would drain back across the edge it came in
   by. With the wall, the fill sends all water to the part's real outlets. Basin-edge cells stay open, as
   in a whole-basin run. Only the D8 sees the wall; the attributes read the raw DEM.
3. **Inflow, like an upstream gauge.** A part's terminal pit on an internal edge drains to its lowest
   neighbour in the next part, which is the entry cell. A pit next to a cell outside the basin is a basin
   outlet. The next part adds the upstream area (the sum of the upstream minis) along the entry cell's D8
   path. This total is used for snapping, streams, terminal outlets and the gauge-area check. Units are
   built on the part's local area, exactly as a parent's incremental catchment below a gauge is. The pit's
   mini drains to the mini holding the entry cell, so the basin's minis form one DAG.
4. **Gauges across parts.** A gauge below an inflow has a watershed that spans parts. Its members come
   from the global mini graph. Its attributes are the same zonal statistics as a whole-basin run, not
   averages of mini rows, and memory stays small even for Farakka (about 900 M cells):
   - **Record.** Each part's mini step (`attributes.RecordingZones`) keeps every mini's sufficient
     statistics for every call: sum and count of a mean, class counts of fractions, min and max.
   - **Replay.** `attributes.ReplayZone` sums those records over the gauge's member minis, which is exact.
   - **Real cells only where needed.** Medians and the longest flow path need the DEM, slope and D8
     distance of the actual cells. These are read back from 1-D caches, with distances shifted along the
     chain of outlets: 12 B per cell.

   Slope at a part edge uses the neighbouring part's DEM, and an exit pit's stream length is its D8 step
   into the next part.
5. **Merge.** `down_mini_id`, `terminal_mini_id`, `uparea_km2`, `n_upstream_minis` and the distance to
   the basin outlet are recomputed on the global graph. `basin.gpkg` gets a `parts` layer, and `run.json`
   lists the parts and the links between them. Each part's own outputs and checks stay in
   `outputs/<slug>/parts/`.

Checks: `parts_tile_basin`, `part_order_acyclic`, `inflow_routed`, `exit_routed` and `part_outflow_routed`
(FAIL if more than `parts.max_unrouted_frac` of the area cannot be routed). `gauge_near_part_boundary` is a
WARN for a gauge within `snapping.radius_max_m` of another part: check its snap.

On the synthetic test basin, split across both tributaries and with a gap and an overlap between the
sub-basins, every gauge attribute matches the whole-basin run to within 1e-5 (`tests/test_parts.py`). The
part edges add mini outlets the way gauges do, so `n_minis` can be higher.

Mahanadi (08) was run both ways at 30 m: 3 parts against the whole basin.
- Total mini area: 144,589 vs 144,590 km².
- Gauges: all 55 snapped in both runs. The median gauge area differs by 0.03 %, and land, soil, geol, clim
  and hydro attributes by at most 0.1 % (median over gauges).
- No outflow was left unrouted. Peak RAM was 13.1 GB instead of 20.2 GB, in 22 min instead of 28.
- The exceptions are two gauges already flagged `suspect` in both runs, and a ~37 km shift in the D8 path
  length across the flat Hirakud reservoir at the Middle/Lower outlet. On a flat filled surface, that
  length depends on the fill's flood order.

## References

- Eilander, D., et al. (2021). *HESS* 25, 5287–5313. doi:10.5194/hess-25-5287-2021
- Snyder, J.P. (1987). *Map Projections: A Working Manual*. USGS Professional Paper 1395.
- Verdin, K.L., Verdin, J.P. (1999). *J. Hydrol.* 218, 1–12. doi:10.1016/S0022-1694(99)00011-6
- Wang, L., Liu, H. (2006). *IJGIS* 20, 193–213. doi:10.1080/13658810500433453
