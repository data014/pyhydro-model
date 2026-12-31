# Attributes and forcings per basin

Each basin folder (`outputs/<slug>/`, for example `outputs/06_subernarekha/`) is laid out like CAMELS-IND
(Mangukiya et al., 2025). It has two kinds of rows: the basin's **mini-catchments** and its **CWC gauges**.

```
attributes/{anth,clim,geol,land,name,soil,topo}.csv          one row per mini_id        (like attributes_csv/)
forcings/<mini_id>.csv                                        one file per mini-catchment (like catchment_mean_forcings/)
gauges/gauges.csv                                             gauge -> its mini-catchments, snapping and QA
gauges/attributes/{anth,clim,geol,hydro,land,name,soil,topo}.csv   one row per station_code (lumped watershed)
gauges/forcings/<station_code>.csv                            lumped watershed forcing
gauges/streamflow.csv                                         one column per station (like streamflow_observed.csv)
```

Every input comes from `D:\IITD\data_ingestion`. The basin's rasters (SRTM DEM, ESA WorldCover LULC, HWSD soil) are first
warped onto one 30 m equal-area grid (`docs/delineation.md`, section 2). Every raster statistic below is computed on
that grid.

**Ids.**
- `mini_id` is the basin id followed by a 5-digit number, for example `0600042` (CAMELS-IND style, like `06001`).
  Number 1 is the basin outlet, and numbers grow as the upstream area shrinks.
- A gauge is keyed by its CWC `station_code`. In file names, characters other than `[A-Za-z0-9-]` become `-`.
- **Read the id columns as text** (`dtype={"mini_id": str}`) or the leading zero is lost.

**Gauges and mini-catchments.** Every CWC gauge of the basin is a mini-catchment outlet, so a gauge's watershed is
exactly a set of whole mini-catchments, listed in `gauges/gauges.csv` (`upstream_mini_ids`).

**Gauge rows are computed directly.** They come from the watershed's cells and its own polygon, not by averaging the
mini rows. Fractions and cell means still satisfy $x_W = \sum_i A_i x_i / \sum_i A_i$ over the gauge's minis.
Medians, maxima and ratios of means (aridity, runoff ratio) do not, which is why they are computed directly.

**Names.** A column carries the CAMELS-IND name when its definition is the same. Otherwise it has a new name.

**Notation:**
- mini-catchment (or gauge watershed) $i$ has cell set $C_i$, $n_i$ cells, cell area $a$ and area $A_i = n_i a$;
- daily series are indexed by day $t$, with $T$ days in a period.

## Periods and leakage

`clim` and `hydro` summarise time series.
- **Gauge rows.** For a gauge listed in `configs/data_split.json` (keyed by station code), they use its **training
  years only**, from 1 January of `train` to 31 December of `val − 1`. Otherwise they use the full `period`.
- **Mini rows.** `clim` uses the full `period`, because one mini-catchment can lie under several gauges with
  different splits. When a mini's `clim` columns are inputs to a gauge's model, recompute them over that gauge's
  training years from `forcings/<mini_id>.csv`.
- **Record.** The period used is stored in `clim_start`, `clim_end`, `hydro_start` and `hydro_end`.

`hydro` is derived from observed streamflow. It exists for gauges only, and it is for evaluation and catchment
description, never a model input.

---

## name.csv

| Column (mini rows) | Meaning |
|---|---|
| `mini_id` | the key |
| `basin_id`, `basin_name` | CWC `bacode` and basin name from data_ingestion |
| `pfaf_code` | `<parent>-<Pfafstetter code>`; the parent is the terminal outlet or gauge whose incremental area the mini lies in |
| `terminal_mini_id` | the mini at the end of its downstream chain (the basin or delta outlet) |
| `gauge_station_code` | the station at this mini's outlet, if there is one; several codes joined with `;` when gauges share the outlet |

| Column (gauge rows) | Meaning |
|---|---|
| `station_code` | the key (`stations.csv` of the basin) |
| `gauge_name`, `river` | `station_name`, `river_name` from `stations.csv` |
| `basin_id`, `basin_name` | as above |
| `outlet_mini_id` | the mini whose outlet is the gauge |

## topo.csv

| Column | Unit | Definition |
|---|---|---|
| `area_km2` | km² | $A_i$ |
| `uparea_km2` | km² | D8 upstream area at the outlet; for a gauge it equals `area_km2` |
| `outlet_lat`, `outlet_lon` | ° | outlet cell centre (WGS 84), the snapped gauge for gauge rows |
| `centroid_lat`, `centroid_lon` | ° | polygon centroid (WGS 84) |
| `outlet_elev` (`gauge_elevation` for gauges) | m | DEM elevation at the outlet |
| `elev_mean`, `elev_median`, `elev_min`, `elev_max` | m | statistics of the **unconditioned** SRTM DEM over $C_i$ (EGM96 heights) |
| `slope_mean`, `slope_median`, `slope_min`, `slope_max` | ° | $\arctan\lvert\nabla z\rvert$ per cell, statistics over $C_i$ |
| `stream_length_km` | km | sum, over stream cells in $C_i$, of the distance to the downstream cell; a stream cell has upstream area ≥ `streams.threshold_km2` |
| `drainage_density` | km⁻¹ | `stream_length_km / area_km2` |
| `longest_flowpath_km` | km | $\max_{c\in C_i} d(c) - d(o_i)$, where $d$ is the D8 distance to the basin outlet and $o_i$ the outlet |
| `dist_to_outlet_km` | km | $d(o_i)$: flow distance from the outlet to the basin (or delta) outlet |
| `down_mini_id` | – | minis only: the next mini downstream (empty at a terminal outlet) |
| `n_upstream_minis`, `is_headwater` | – | minis only: minis draining directly into it; `n_upstream_minis == 0` |
| `n_minis` | – | gauges only: mini-catchments in the watershed |

## clim.csv

The inputs are the unit's daily forcings: $P_t$ (`prcp`), $E_t$ (`pet`), and the maximum and minimum temperatures.
Definitions follow Addor et al. (2017). For timing, the four IMD seasons replace the four meteorological seasons:
- winter: Jan–Feb;
- pre-monsoon: Mar–May;
- monsoon: Jun–Sep;
- post-monsoon: Oct–Dec.

| Column | Unit | Definition |
|---|---|---|
| `p_mean`, `p_mean_anum`, `p_max` | mm d⁻¹, mm yr⁻¹, mm d⁻¹ | $\bar P$, $365.25\,\bar P$, $\max_t P_t$ |
| `pet_mean`, `pet_mean_anum` | mm d⁻¹, mm yr⁻¹ | the same for $E_t$ |
| `aridity_p_pet` | – | $\bar P/\bar E$ (CAMELS-IND convention) |
| `high_prec_freq`, `high_prec_dur`, `high_prec_timing` | d yr⁻¹, d, – | days with $P_t \ge 5\bar P$ per year; mean run length; season holding most of them |
| `low_prec_freq`, `low_prec_dur`, `low_prec_timing` | d yr⁻¹, d, – | the same for $P_t < 1$ mm |
| `tmax_mean`, `tmin_mean` | °C | means of the daily maximum and minimum temperature |
| `clim_start`, `clim_end` | date | period used |

## hydro.csv (gauge rows only; evaluation only)

The inputs are the observed daily discharge $Q_t$ in mm d⁻¹ (the QC'd discharge of `gauges/streamflow.csv` over the
DEM watershed area) and the watershed rainfall $P_t$ from `gauges/forcings/<station_code>.csv`.

| Column | Unit | Definition |
|---|---|---|
| `q_mean`, `runoff_ratio` | mm d⁻¹, – | $\bar Q$; $\bar Q/\bar P$ over the observed days |
| `streamflow_elas` | – | median over years of $\frac{Q_y-\bar Q_Y}{P_y-\bar P_Y}\cdot\frac{\bar P_Y}{\bar Q_Y}$ (Sankarasubramanian et al., 2001), years with ≥ 300 observed days |
| `slope_fdc` | – | $(\ln Q_{33}-\ln Q_{66})/(0.66-0.33)$, $Q_p$ exceeded $p$ % of the time (Sawicz et al., 2011) |
| `bfi` | – | $\sum B_t/\sum Q_t$, Lyne–Hollick filter, α = 0.925, forward–backward–forward (Ladson et al., 2013), on gap-free runs of ≥ 30 days |
| `q_10` … `q_90`, `q_zero` | mm d⁻¹, % | percentiles (non-exceedance); share of zero-flow days |
| `high_q_freq`, `high_q_dur` | d yr⁻¹, d | $Q_t > 9\,Q_{50}$ |
| `low_q_freq`, `low_q_dur` | d yr⁻¹, d | $Q_t < 0.2\,\bar Q$ |
| `flow_availability` | % | observed days / days in the period |
| `hydro_start`, `hydro_end` | date | period used |

## land.csv

The source is ESA WorldCover 10 m, 2021 (v200; Zanaga et al., 2022), year set by `land.year`. Its 11 classes are
grouped into 7 hydrologically distinct covers. The raster is nearest-neighbour warped to the 30 m grid, so each grid
cell takes the 10 m pixel under its centre. That is a systematic 1-in-9 sample, so the zonal fractions are unbiased;
a majority (mode) warp would undercount fragmented classes such as roads and narrow rivers.

A fraction is computed over the cells **with data**. A group absent from a unit has fraction 0, and a unit with no
valid cell gets NaN. The seven fractions of a unit sum to 1.

| Column | ESA classes | Why it matters |
|---|---|---|
| `trees_frac` | 10 tree cover | interception, transpiration, infiltration |
| `crops_frac` | 40 cropland | tillage, irrigation, seasonal bare soil |
| `built_area_frac` | 50 built-up | impervious surface, fast runoff |
| `range_frac` | 20 shrubland, 30 grassland | intermediate cover (ESA grassland also holds uncropped farmland) |
| `bare_frac` | 60 bare / sparse vegetation, 100 moss and lichen | little ET, low infiltration on rock |
| `water_frac` | 80 permanent water, 90 herbaceous wetland, 95 mangroves | storage, open-water evaporation |
| `snow_frac` | 70 snow and ice | melt (non-zero only in Himalayan basins) |
| `dom_land_cover`, `dom_land_cover_frac` | | the largest of these seven groups and its share |
| `curve_number` | | cell mean of SCS CN2 (AMC II, $I_a = 0.2S$), looked up from LULC class × hydrologic soil group (below) in `src/pyhydro/data/cn_esa.csv` |

The mapping from ESA class to TR-55 row (USDA-NRCS, 1986, Tables 2-2a–c) is a modelling choice:

| ESA class | TR-55 row | A B C D |
|---|---|---|
| 10 tree cover | woods, fair | 36 60 73 79 |
| 20 shrubland | brush, fair | 35 56 70 77 |
| 30 grassland | pasture, fair | 49 69 79 84 |
| 40 cropland | row crops, straight row, good | 67 78 85 89 |
| 50 built-up | residential, 1/8 acre (65 % impervious) | 77 85 90 92 |
| 60 bare / sparse vegetation | fallow, bare soil | 77 86 91 94 |
| 100 moss and lichen | pasture, poor | 68 79 86 89 |
| 70 snow, 80 water, 90 wetland, 95 mangroves | open water / saturated | 98 98 98 98 |

## soil.csv

The source is HWSD v2.0 (FAO & IIASA, 2023): a 30″ raster of soil mapping units (SMU) and the `hwsd2_layers.csv`
table.
- An SMU holds several soil components $k$, each with a `SHARE` $s_k$ (%) and up to seven layers D1–D7.
- A negative value (HWSD codes −1, −9, …) is missing. A component without a USDA texture class (water, rock,
  glacier) has no soil values.
- The SMU raster is nearest-neighbour warped to the 30 m grid. Each property is first reduced to one value per SMU
  and then averaged over the cells of a unit.

**Per component.** For a property $x$ (sand, silt, clay, coarse fragments, bulk density, organic carbon):
- top: $x^{top}_k = x_{k,D1}$ (0–20 cm);
- sub: $x^{sub}_k = \sum_{l\in D2..D5} h_l x_{k,l} / \sum_l h_l$, the thickness-weighted mean over 20–100 cm with
  $h_l$ = `BOTDEP − TOPDEP`, over the layers that have a value.

**Per SMU.** $x_{SMU} = \sum_k s_k x_k / \sum_k s_k$, over the components that have a value. Non-soil units (water,
rock, glaciers, with no layer values) are NaN.

**Per unit.** $x_i$ is the mean of $x_{SMU}$ over $C_i$, ignoring NaN cells.

| Column | Unit | Property (HWSD field) |
|---|---|---|
| `sand_frac_top`, `sand_frac_sub` | % (weight) | `SAND` |
| `silt_frac_top`, `silt_frac_sub` | % | `SILT` |
| `clay_frac_top`, `clay_frac_sub` | % | `CLAY` |
| `gravel_frac_top`, `gravel_frac_sub` | % (volume) | `COARSE` |
| `bulkdens_top`, `bulkdens_sub` | g cm⁻³ | `BULK` |
| `org_carb_top`, `org_carb_sub` | % (weight) | `ORG_CARBON` |
| `soil_awc` | mm m⁻¹ | `AWC` of the component (share-weighted) |
| `hsg_a_frac` … `hsg_d_frac` | – | share of the unit in each hydrologic soil group: $\sum_k s_k\,\mathbb 1[\mathrm{HSG}_k = g] / \sum_k s_k$ per SMU, then the cell mean |
| `dom_hsg` | – | the largest group |
| `soil_coverage_frac` | – | share of the unit's cells with an SMU value |

**Hydrologic soil group.** The group of a component comes from its D1 USDA texture class, following the texture
guidance of USDA-NRCS NEH-630 ch. 7 (2009, Table 7-1). HWSD gives no saturated conductivity or depth to the water
table, which the full NEH rule needs, so this is an approximation.

| HWSD `TEXTURE_USDA` | Texture | HSG |
|---|---|---|
| 13, 12 | sand, loamy sand | A |
| 11, 9, 7, 6 | sandy loam, loam, silt loam, silt | B |
| 10 | sandy clay loam | C |
| 5, 4, 8, 2, 3, 1 | clay loam, silty clay loam, sandy clay, silty clay, clay (light), clay (heavy) | D |

For the curve number, a cell takes the group of its SMU's largest-share component, or D where it has none.

## geol.csv

**Source.** GLHYMPS 2.0 (Huscroft et al., 2018), `<ingestion>/GLHYMPS/GLHYMPS.shp`: global polygons of near-surface
permeability $k$ [m²] and porosity $\phi$, in a cylindrical equal-area projection. Its fields are integers ×100:
`logK_Ferr_` = $100\log_{10}k$ (the permafrost-free value), `Porosity_x` = $100\,\phi$, `K_stdev_x1` = $100\,\sigma$ of
$\log_{10}k$. `GUM_K` says where a polygon's values come from:

| `GUM_K` | Polygon | Treatment |
|---|---|---|
| 1 | consolidated rock, GLHYMPS 1.0 (Gleeson et al., 2014) | $\log_{10}k$ and $\phi$ as given; class from $(\phi, \sigma)$ below |
| 2 | unconsolidated sediment, from the GUM map (Börker et al., 2018) | $\log_{10}k$ as given; $\phi$ is stored as 0, i.e. **not given**, and is set to 0.22, the GLHYMPS value of unconsolidated sediment; class `unconsolidated` |
| 0 | no permeability (water, ice) | no data: NaN, never $\log_{10}k = 0$ |

**Hydrolithology.** GLHYMPS 1.0 gives every lithology of the GLiM map one $(\log_{10}k, \sigma)$ from Gleeson et al.
(2011, Table 1), and one porosity. The lithology name is not stored, but the pair $(\phi, \sigma)$ identifies it
uniquely (two classes share $\log_{10}k = -12.5$, so $k$ alone does not). Over India the file holds exactly these
pairs, each matching Gleeson et al. (2011):

| `Porosity_x`, `K_stdev_x1` | $\log_{10}k$ (Gleeson 2011) | Hydrolithology | Class used here |
|---|---|---|---|
| 1, 150 | −14.1 | crystalline | `crystalline` |
| 9, 180 | −12.5 | volcanic | `volcanic` |
| 6, 150 | −11.8 | carbonate | `carbonate` |
| 19, 250 | −15.2 | siliciclastic sedimentary | `siliciclastic` |
| 12, 170 | −16.5 | fine-grained siliciclastic | `siliciclastic` |
| 27, 90 | −12.5 | coarse-grained siliciclastic | `siliciclastic` |
| 22, 200 | −13.0 | unconsolidated | `unconsolidated` |
| 28, 120 | −10.9 | coarse-grained unconsolidated | `unconsolidated` |
| 15, 180 | −14.0 | fine-grained unconsolidated | `unconsolidated` |

Some polygons (about 11 000 km² of India) carry $\log_{10}k = -13.0$ with another class's $(\phi, \sigma)$. They keep
their own $k$ and are classed by $(\phi, \sigma)$. A pair not in the table is `other` (a few km²). The nine
lithologies collapse into five classes, because the sub-classes differ in grain size, not in aquifer type.

**Rasterisation.** The polygons inside the basin box are burned onto the 30 m working grid (cell-centre rule). With
$C_i$ the cells of unit $i$ and $C_i^{g}$ those with GLHYMPS data ($\texttt{GUM\_K} > 0$):

| Column | Unit | Definition |
|---|---|---|
| `geol_permeability` | log10 m² | $\frac{1}{\lvert C_i^g\rvert}\sum_{c\in C_i^g}\log_{10}k_c$, the log of the geometric-mean permeability (Matheron, 1967), as in CAMELS |
| `geol_porosity` | – | $\frac{1}{\lvert C_i^g\rvert}\sum_{c\in C_i^g}\phi_c$ |
| `geol_crystalline_frac`, `geol_volcanic_frac`, `carb_rocks_frac`, `geol_siliciclastic_frac`, `geol_unconsolidated_frac` | – | share of $C_i$ in each class (`carb_rocks_frac` keeps the CAMELS name) |
| `geol_class_1st`, `geol_class_1st_frac`, `geol_class_2nd`, `geol_class_2nd_frac` | – | largest and second-largest class and their shares (CAMELS-IND columns); empty when the share is 0 |
| `geol_coverage_frac` | – | $\lvert C_i^g\rvert / \lvert C_i\rvert$ |

The five class fractions plus `other` sum to `geol_coverage_frac`. They are the model inputs; the dominant-class
columns are for reading. $\sigma$ is not a column: it is fixed by the class, so the fractions carry it.

**Not used.** Depth to bedrock (`MEAN`, `STD`) and transmissivity (`Transmissi`) exist only on GUM polygons and are
zero over most of India; `DD` has too few values (GLHYMPS readme).

**Caveats.** GLHYMPS maps lithology at roughly 1:1 000 000, so a 100 km² unit often lies in one or two polygons, and
$k$ is a class value, not a measurement: the features separate aquifer types (Deccan basalt vs. granite-gneiss vs.
alluvium), not the local variation within one.

## anth.csv

The dam columns come from GRanD v1.1 (Lehner et al., 2011), `<ingestion>/GRanD_Version_1_1/GRanD_dams_v1_1.shp`. A dam belongs to the unit whose
cell holds its point; GRanD points are not snapped to the D8 network.

| Column | Unit | Definition |
|---|---|---|
| `n_dams`, `total_storage`, `n_dams_no_capacity` | –, MCM, – | dams in the unit; $\sum$ `CAP_MCM` (missing −99 counts 0); dams without a capacity |
| `first_dam_year`, `last_dam_year` | – | min and max `YEAR` |
| `irrigation_frac`, `hydroelec_frac`, `drinking_frac`, `flood_frac` | – | share of dams whose `MAIN_USE` is Irrigation, Hydroelectricity, Water supply or Flood control |

## forcings/MINI_ID.csv and gauges/forcings/STATION_CODE.csv

The columns follow CAMELS-IND: `year, month, day, prcp(mm/day), tmax(C), tmin(C), tavg(C), pet(mm/day)`. A gauge's file
is the areal mean over its whole watershed polygon, computed directly. It equals the area-weighted mean of its minis'
files up to the renormalisation on days with missing grid cells.

**Source.** The IMD gridded archive as downloaded by data_ingestion, `<ingestion>/data/raw/forcings_imd/{rain,tmax,tmin}/<year>.grd`.
- Rain is on a 0.25° grid (Pai et al., 2014) and temperature on a 1° grid (Srivastava et al., 2009).
- Each yearly file is little-endian float32 with dimensions (day, lat, lon). Latitude and longitude ascend from the
  grid origin given in `<ingestion>/data/metadata/forcings_imd.json`.
- Missing values are −999 (rain) and 99.9 (temperature).
- The ingestion's basin-mean `forcings/timeseries.csv` is too coarse for mini-catchments. pyhydro uses it only to
  check its own reader (`pyhydro check`).

**Areal mean.** Let $w_{ij}$ be the overlap area of unit $i$ with grid cell $j$ (on the equal-area grid), divided by
$A_i$. On each day,

$$x_{i,t}=\frac{\sum_j w_{ij}\,x_{j,t}\,\mathbb 1[x_{j,t}\text{ observed}]}{\sum_j w_{ij}\,\mathbb 1[x_{j,t}\text{ observed}]}.$$

A missing cell drops out and the weights renormalise. A unit overlapping no cell takes the cell nearest to its
interior point, and this is counted in `checks.csv`.

**Derived columns.**
- `tavg` = $(t_{max}+t_{min})/2$ of the unit means.
- `pet` is the Hargreaves–Samani reference evapotranspiration (Hargreaves & Samani, 1985), with $R_a$ from FAO-56
  eqs. 21–25:

  $$E_0=0.0023\,(T_{mean}+17.8)\sqrt{T_{max}-T_{min}}\;R_a.$$

  It is computed **per grid cell** first and then area-averaged, because $E_0$ is nonlinear in the temperature range.
- **Caveat.** At 1°, temperature, and hence `pet`, is nearly uniform across the units of one gauge.

## gauges/streamflow.csv

The columns are `year, month, day`, then one column per station code, in m³ s⁻¹, like CAMELS-IND
`streamflow_observed.csv`. The values come from the station's column of the basin's `streamflow/streamflow.csv` in
data_ingestion, which already picked one value per day in the order QOB > QCO > HQ0 > HQ2 > IQ0.

A value is set to NaN (and counted in `gauges.csv`, `n_flagged_days`) when it is:
- a sentinel (−999, −9999);
- negative;
- implausible, i.e. more than `streamflow.qc_max_mm_per_day` over the watershed.

## Gauge QA (gauges/gauges.csv)

CWC coordinates are rounded and are sometimes kilometres off the river, so a gauge can snap onto a small tributary.
- **Flag.** `suspect = True` (and a WARN in `checks.csv`) when the observed runoff ratio exceeds `runoff_ratio_max`
  (1.5), or when more than half of its recorded days exceed the QC limit. More water than rain fell on the
  delineated area means the area is too small.
  It is also flagged when the watershed disagrees with the CAMELS-IND catchment of the same station (IoU < 0.8 or
  area off by more than 20 %), typically a snap onto the wrong branch just above a confluence.
- **Fix.** Write the correct coordinates in `configs/gauge_overrides.csv` (`station_code, lon, lat, note`) and run
  again.
- **Reliability class.** A / B / C for every gauge, for choosing the modelling set: docs/gauge_selection/reliability.md.
- **Reference.** `camels_iou` and `camels_area_km2` compare the watershed with the CAMELS-IND catchment of a station
  within 2 km, when there is one.

## References

- Addor, N., Newman, A.J., Mizukami, N., Clark, M.P. (2017). The CAMELS data set. *HESS* 21, 5293–5313. doi:10.5194/hess-21-5293-2017
- Börker, J., Hartmann, J., Amann, T., Romero-Mujalli, G. (2018). Terrestrial sediments of the Earth: development of a global unconsolidated sediments map database (GUM). *Geochem. Geophys. Geosyst.* 19, 997–1024. doi:10.1002/2017GC007273
- FAO & IIASA (2023). *Harmonized World Soil Database v2.0*. doi:10.4060/cc3823en
- Gleeson, T., et al. (2011). Mapping permeability over the surface of the Earth. *GRL* 38, L02401. doi:10.1029/2010GL045565
- Gleeson, T., et al. (2014). GLHYMPS. *GRL* 41, 3891–3898. doi:10.1002/2014GL059856
- Hargreaves, G.H., Samani, Z.A. (1985). *Appl. Eng. Agric.* 1, 96–99. doi:10.13031/2013.26773
- Huscroft, J., et al. (2018). GLHYMPS 2.0. *GRL* 45, 1897–1904. doi:10.1002/2017GL075860
- Ladson, A.R., et al. (2013). Lyne and Hollick filter. *Aust. J. Water Resour.* 17, 25–34. doi:10.7158/W12-028.2013.17.1
- Lehner, B., et al. (2011). GRanD. *Front. Ecol. Environ.* 9, 494–502. doi:10.1890/100125
- Mangukiya, N.K., et al. (2025). CAMELS-IND. *ESSD* 17, 461–483. doi:10.5194/essd-17-461-2025
- Matheron, G. (1967). *Éléments pour une théorie des milieux poreux*. Masson.
- Pai, D.S., et al. (2014). IMD 0.25° gridded rainfall. *Mausam* 65(1), 1–18.
- Sankarasubramanian, A., Vogel, R.M., Limbrunner, J.F. (2001). *WRR* 37, 1771–1781. doi:10.1029/2000WR900330
- Sawicz, K., et al. (2011). *HESS* 15, 2895–2911. doi:10.5194/hess-15-2895-2011
- Srivastava, A.K., Rajeevan, M., Kshirsagar, S.R. (2009). IMD 1° temperature. *Atmos. Sci. Lett.* 10, 249–254. doi:10.1002/asl.232
- USDA-NRCS (1986). TR-55; USDA-NRCS (2009). NEH Part 630, Chapter 7: Hydrologic Soil Groups.
- Zanaga, D., et al. (2022). ESA WorldCover 10 m 2021 v200. doi:10.5281/zenodo.7254221
