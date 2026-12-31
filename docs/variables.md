# Variables: where each one comes from, how it is computed, why it matters

This is a quick reference for every column pyhydro writes, grouped like CAMELS-IND (`name`, `topo`, `clim`, `land`,
`soil`, `geol`, `anth`, `hydro`), followed by the daily files. The formal definitions and references are in
[attributes.md](attributes.md).

**Conventions**
- A **unit** is one mini-catchment (row of `attributes/*.csv`) or one gauge watershed (row of
  `gauges/attributes/*.csv`). Gauge rows are computed directly over the whole watershed, not averaged from minis.
- Every raster is first put on one **30 m equal-area grid**, so a cell is 0.0009 km².
- **mean over the unit** means the average of all cells inside the unit. **fraction** means
  (cells of that kind) / (cells with data).
- In the formulas, P = daily rain (mm/day), PET = daily potential evapotranspiration (mm/day) and Q = daily streamflow
  (mm/day). A bar means the mean over the period, e.g. mean(P).

## Data sources

| Source | Resolution | Feeds |
|---|---|---|
| SRTM GL1 DEM | 30 m | `topo`, the stream network, mini-catchment delineation |
| ESA WorldCover 2021 | 10 m | `land` |
| HWSD v2.0 soil | 1 km (30″) | `soil`, and the soil group in `curve_number` |
| IMD gridded rain / temperature | 0.25° / 1° | daily forcings, `clim` |
| CWC gauges and daily discharge | point, daily | `gauges/streamflow.csv`, `hydro` |
| GRanD v1.1 dams | points | `anth` |
| GLHYMPS 2.0 geology | polygons (~1:1 000 000) | `geol` |

---

## name: identity

| Variable | From | How | Why it matters |
|---|---|---|---|
| `mini_id` | delineation | basin id + 5-digit number. 00001 is the basin outlet, and numbers grow as the upstream area shrinks | key that joins every mini file |
| `station_code` | CWC `stations.csv` | as given by CWC | key that joins every gauge file |
| `basin_id`, `basin_name` | data_ingestion | CWC basin code and name | groups units by basin |
| `pfaf_code` | Pfafstetter coding | `<parent>-<code>`, where the parent is the gauge or outlet whose area the mini lies in | places the mini in the river hierarchy |
| `terminal_mini_id` | flow graph | last mini of the downstream chain | which outlet the mini drains to |
| `gauge_station_code` | snapping | gauge sitting at this mini's outlet, if any (several joined with `;` when they share it) | marks minis with observations |
| `gauge_name`, `river`, `outlet_mini_id` | `stations.csv`, snapping | as given; the mini whose outlet is the gauge | links a gauge to its minis |

## topo: size, shape, terrain, network

| Variable | From | How (simple math) | Why it matters |
|---|---|---|---|
| `area_km2` | grid | cells in unit × 0.0009 km² | Sets flow volume. Converts m³/s to mm/day. |
| `uparea_km2` | DEM flow directions (D8) | all area draining through the unit outlet, upstream minis included | Contributing area: how much water can reach this point |
| `outlet_lat`, `outlet_lon` | snapped outlet | outlet cell centre (WGS 84) | location, for mapping |
| `centroid_lat`, `centroid_lon` | unit polygon | geometric centre | position along climate gradients (monsoon, latitude) |
| `outlet_elev` / `gauge_elevation` | DEM | elevation at the outlet cell | base level of the unit |
| `elev_mean`, `elev_median`, `elev_min`, `elev_max` | DEM | mean / median / min / max over the unit's cells | Elevation drives temperature and orographic rain. Relief = max − min shows how steep the drop is. |
| `slope_mean`, `slope_median`, `slope_min`, `slope_max` | DEM | slope per cell = arctan(rise / run) in degrees, then statistics over the unit | Steeper means faster runoff, less infiltration and a flashier hydrograph |
| `stream_length_km` | DEM network | sum of channel cell lengths, where a channel cell has upstream area ≥ 5 km² | total channel available to carry water |
| `drainage_density` | DEM network | stream_length_km / area_km2 (km per km²) | High density drains a unit quickly and often goes with less permeable ground |
| `longest_flowpath_km` | D8 distances | farthest cell's flow distance to the unit outlet | Travel-time proxy: the time for the whole unit to contribute |
| `dist_to_outlet_km` | D8 distances | flow distance from the unit outlet to the basin outlet | routing delay to downstream gauges |
| `down_mini_id` | flow graph | next mini downstream (empty at the basin outlet) | routing order, graph edges (GNN) |
| `n_upstream_minis`, `is_headwater` | flow graph | minis draining straight into this one; headwater = none | Headwaters get no inflow; others receive routed water |
| `n_minis` | gauge watershed | minis inside the watershed (gauges only) | discretization size of the gauge |

## clim: climate of the unit

Computed from the unit's daily forcing file. Gauge rows use the gauge's **training years**, and mini rows use the
full `period` (see `clim_start`, `clim_end`).

| Variable | From | How (simple math) | Why it matters |
|---|---|---|---|
| `p_mean` | IMD rain | mean(P), mm/day | water input |
| `p_mean_anum` | IMD rain | mean(P) × 365.25, mm/year | annual rainfall, easier to read |
| `p_max` | IMD rain | wettest single day | extreme storm size |
| `pet_mean`, `pet_mean_anum` | IMD temperature | mean(PET), mm/day and mm/year (PET formula below) | atmospheric water demand |
| `aridity_p_pet` | rain + PET | mean(P) / mean(PET) | **Key climate index.** Below 1 the unit is water-limited (dry) and runoff is a small part of rain. Above 1 it is energy-limited (wet). |
| `high_prec_freq` | IMD rain | days per year with P ≥ 5 × mean(P) | how often heavy, flood-producing storms occur |
| `high_prec_dur` | IMD rain | average length (days) of runs of such days | multi-day storms saturate soils, giving bigger floods |
| `high_prec_timing` | IMD rain | season with most heavy days (winter, pre-monsoon, monsoon, post-monsoon) | when floods are likely |
| `low_prec_freq` | IMD rain | days per year with P < 1 mm | how often it is dry |
| `low_prec_dur` | IMD rain | average dry-spell length (days) | soil drying, low flows, drought |
| `low_prec_timing` | IMD rain | season with most dry days | when low flows happen |
| `tmax_mean`, `tmin_mean` | IMD temperature | mean daily max / min, °C | ET demand, crop seasons |

**PET (Hargreaves–Samani)**, computed per grid cell and day, then averaged over the unit:
`PET = 0.0023 × (Tmean + 17.8) × sqrt(Tmax − Tmin) × Ra`.
Ra is the sun's radiation at the top of the atmosphere, which depends only on latitude and day of year. A large
day–night temperature range stands for clear skies and strong sun.

## land: land cover (ESA WorldCover 2021)

| Variable | From (ESA classes) | How | Why it matters |
|---|---|---|---|
| `trees_frac` | 10 tree cover | fraction of cells | Interception and deep roots: more ET, more infiltration, slower runoff |
| `crops_frac` | 40 cropland | fraction of cells | Tillage and seasonal bare soil; irrigation withdrawals and return flows |
| `built_area_frac` | 50 built-up | fraction of cells | Impervious surface: fast runoff, higher peaks |
| `range_frac` | 20 shrubland, 30 grassland | fraction of cells | sparse cover with medium infiltration (ESA grassland also holds unsown farmland) |
| `bare_frac` | 60 bare / sparse, 100 moss & lichen | fraction of cells | little ET, low infiltration on rock or crust |
| `water_frac` | 80 water, 90 wetland, 95 mangroves | fraction of cells | Lakes and reservoirs store and delay water, and lose it to evaporation |
| `snow_frac` | 70 snow & ice | fraction of cells | snowmelt contribution (Himalayan basins only) |
| `dom_land_cover`, `dom_land_cover_frac` | the seven fractions above | largest group and its share | a one-word summary of the unit |
| `curve_number` | land class × soil group (HSG) | CN per cell from the TR-55 table, then the mean over the unit | **Runoff potential, 30–98.** Higher CN means more storm runoff. |

**What CN means:** soil storage `S = 25400 / CN − 254` (mm), and storm runoff
`Q = (P − 0.2 S)² / (P + 0.8 S)` when P > 0.2 S, otherwise 0. For example, with 50 mm of rain,
CN 60 gives about 1.4 mm of runoff and CN 85 about 20 mm.

## soil: soil properties (HWSD v2.0)

How every property is built:
1. **Per layer.** `top` = the 0–20 cm layer. `sub` = the thickness-weighted mean of 20–100 cm:
   `Σ(thickness × value) / Σ thickness`.
2. **Per soil map unit.** A map unit mixes several soils. Their values are averaged by area share:
   `Σ(share × value) / Σ share`.
3. **Per unit.** The mean over the unit's cells.

| Variable | From (HWSD field) | Unit | Why it matters |
|---|---|---|---|
| `sand_frac_top`, `_sub` | `SAND` | % | Sandy soils infiltrate and drain fast, so there is little surface runoff |
| `silt_frac_top`, `_sub` | `SILT` | % | Silty soils hold water but crust easily, which raises runoff |
| `clay_frac_top`, `_sub` | `CLAY` | % | Clay soils are slow to infiltrate, give high runoff and hold water tightly |
| `gravel_frac_top`, `_sub` | `COARSE` | % volume | Stones drain fast and leave less soil to store water |
| `bulkdens_top`, `_sub` | `BULK` | g/cm³ | Dense (compacted) soil has less pore space and infiltrates slowly. Porosity ≈ 1 − BD / 2.65. |
| `org_carb_top`, `_sub` | `ORG_CARBON` | % weight | Organic matter improves structure and water retention |
| `soil_awc` | `AWC` | mm per m of soil | Plant-available water. This is the soil "bucket" that feeds ET between rains. |
| `hsg_a_frac` … `hsg_d_frac` | texture → hydrologic soil group | fraction | Share of each infiltration class: A (sand, fast) → D (clay, slow) |
| `dom_hsg` | the four fractions | letter | main infiltration class; also used for `curve_number` |
| `soil_coverage_frac` | soil raster | cells with soil data / all cells | data quality: low values mean water bodies or rock |

## geol: geology (GLHYMPS 2.0)

GLHYMPS gives each rock or sediment polygon one permeability and one porosity. pyhydro also recovers the polygon's
rock type and groups it into five classes. Definitions and the class table: [attributes.md](attributes.md#geolcsv).

| Variable | From | How | Why it matters |
|---|---|---|---|
| `geol_permeability` | GLHYMPS log10 k (m²) | mean over the unit (a geometric mean of k) | how easily groundwater moves, so how much baseflow and how slow the recession |
| `geol_porosity` | GLHYMPS porosity | mean over the unit; alluvium (no value in GLHYMPS) takes 0.22 | how much groundwater the ground can store, so how long low flows last |
| `geol_crystalline_frac` | rock class | share of granite, gneiss, schist | hard rock: thin weathered aquifer, little storage, flashy rivers with low baseflow |
| `geol_volcanic_frac` | rock class | share of volcanic rock (Deccan basalt) | storage in jointed and vesicular basalt; the main aquifer of the Krishna and Godavari uplands |
| `carb_rocks_frac` | rock class | share of limestone and dolomite | karst: water can leave the catchment underground, so flow can be lower than the water balance suggests |
| `geol_siliciclastic_frac` | rock class | share of sandstone and shale | sedimentary basins (Gondwana, Vindhyan): moderate storage, sandstones are good aquifers |
| `geol_unconsolidated_frac` | rock class | share of alluvium and other loose sediment | deltas and plains: high recharge and storage, strong river–aquifer exchange |
| `geol_class_1st`, `_1st_frac`, `geol_class_2nd`, `_2nd_frac` | the five shares | largest and second class and their shares | easy reading; same columns as CAMELS-IND |
| `geol_coverage_frac` | GLHYMPS | cells with data / all cells | data quality: low values mean water bodies |

Use the five shares as model inputs rather than the class name: they are numbers, and a unit is often a mix.

## anth: human influence (GRanD dams)

A dam belongs to the unit whose cell contains the dam point.

| Variable | From | How | Why it matters |
|---|---|---|---|
| `n_dams` | GRanD | count of dams in the unit | Regulation: flows are no longer natural |
| `total_storage` | GRanD `CAP_MCM` | sum of capacities, million m³ | Size of regulation. Compare with annual flow volume: storage/volume near or above 1 means heavy regulation. |
| `n_dams_no_capacity` | GRanD | dams with no capacity listed | marks `total_storage` as an underestimate |
| `first_dam_year`, `last_dam_year` | GRanD `YEAR` | earliest / latest construction year | Flow records before and after these years behave differently |
| `irrigation_frac`, `hydroelec_frac`, `drinking_frac`, `flood_frac` | GRanD `MAIN_USE` | share of dams with that main use | Irrigation removes water; hydropower shifts it in time; flood control cuts peaks |

## hydro: streamflow signatures (gauges only, for evaluation, never a model input)

The flow is converted to depth: `Q (mm/day) = Q (m³/s) × 86.4 / area_km2`. Values are computed over the gauge's
training years (`hydro_start`, `hydro_end`).

| Variable | How (simple math) | Why it matters |
|---|---|---|
| `q_mean` | mean(Q), mm/day | water yield |
| `runoff_ratio` | mean(Q) / mean(P) | Share of rain that leaves as streamflow; the rest goes to ET or storage. Above 1 is impossible, so it signals a wrong watershed. |
| `streamflow_elas` | median over years of (% change in yearly Q) / (% change in yearly P) | sensitivity of flow to rainfall change; >1 means flow swings more than rain |
| `slope_fdc` | (ln Q33 − ln Q66) / 0.33, using the flow exceeded 33 % and 66 % of the time | Steep: flashy, little storage. Flat: steady, groundwater-fed. |
| `bfi` | baseflow / total flow; baseflow comes from a standard digital filter (Lyne–Hollick) | share of slow, groundwater-fed flow |
| `q_10`, `q_25`, `q_50`, `q_75`, `q_90` | flow percentiles (q_90: 90 % of days are lower) | low, typical and high flow levels |
| `q_zero` | % of days with zero flow | intermittent rivers |
| `high_q_freq`, `high_q_dur` | days per year with Q > 9 × median Q, and the mean run length | flood frequency and flood length |
| `low_q_freq`, `low_q_dur` | days per year with Q < 0.2 × mean Q, and the mean run length | drought frequency and length |
| `flow_availability` | observed days / days in period, % | data quality of the record |

## Daily files

**Forcings**: `forcings/<mini_id>.csv` and `gauges/forcings/<station_code>.csv`

| Column | From | How | Why it matters |
|---|---|---|---|
| `prcp(mm/day)` | IMD 0.25° rain | Area-weighted mean of the grid cells: `Σ(overlap area × value) / Σ overlap area`. Cells missing that day drop out. | main model input |
| `tmax(C)`, `tmin(C)` | IMD 1° temperature | same weighting | energy, ET (nearly uniform across minis because the grid is coarse) |
| `tavg(C)` | tmax, tmin | (tmax + tmin) / 2 | mean temperature |
| `pet(mm/day)` | tmax, tmin, latitude, date | Hargreaves PET per grid cell, then the same weighting | water demand |

**Streamflow**: `gauges/streamflow.csv`, m³/s, one column per gauge. A day is set to empty when it is a
sentinel (−999, −9999), negative, or larger than 500 mm/day over the watershed (impossible).

**Gauge QA**: `gauges/gauges.csv`

| Column | How | Why it matters |
|---|---|---|
| `lon`, `lat`, `overridden`, `override_note` | CWC coordinates, or the corrected ones from `configs/gauge_overrides.csv` | where the search for the river started |
| `status` | `ok`, `unconfirmed_small` (catchment below 50 km², position not confirmed), `outside_basin` or `not_snapped` | Only `ok` gauges get a mini and attributes |
| `confirmed` | `confirmed = yes` in `configs/gauge_overrides.csv` | Lets a small catchment through |
| `dem_uparea_km2`, `mainstem_uparea_km2` | upstream area of the chosen cell; largest within reach | A much larger river nearby means the gauge may belong there |
| `enclosed_by` | the mini that surrounds more than 90 % of the gauge's own mini | Often a gauge on a wrong side stream |
| `snapped_lon`, `snapped_lat`, `snap_dist_m` | the chosen river cell, and its distance from the reported point | A large distance means the coordinates are doubtful |
| `shared_outlet_with` | other gauges at the same outlet, joined with `;` | Same watershed and inputs: keep them in one train/test group |
| `area_km2`, `n_minis`, `upstream_mini_ids` | the watershed as a list of minis | builds the gauge from its minis |
| `local_area_km2` | `area_km2` minus the next gauges upstream (gauges at one outlet count once) | Some reports give this area instead of the full one |
| `upstream_gauges` | gauges nested inside | nested gauges for spatial tests |
| `n_obs_days`, `n_flagged_days` | days with data; days removed by QC | record quality |
| `runoff_ratio`, `suspect` | as in `hydro`; suspect when the ratio is > 1.5 or most days are implausible | The watershed is probably wrong, so fix the coordinates |
| `camels_gauge_id`, `camels_iou`, `camels_area_km2` | overlap with the CAMELS-IND catchment of the same station | IoU < 0.8 or an area off by more than 20 % means a wrong snap |
