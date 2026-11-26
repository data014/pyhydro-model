# CAMELS-IND features taken into the discretized model

This note records which catchment attributes the discretized LSTM uses, how they compare with CAMELS-IND,
and how to compute the three candidate features taken from CAMELS. **The candidates are documented only. They are
not yet computed by pyhydro or used by `src/model/`.**

## 1. Features used now

Per unit $i$ (a Pfafstetter mini-catchment), from the pyhydro run of the gauge (`CatchmentDB.features(gauge_id)`):

| Static feature | Unit | Meaning |
|---|---|---|
| `area_km2` | km² | Incremental area of the unit |
| `mean_elev_m` | m | Mean conditioned-DEM elevation |
| `mean_slope_deg` | deg | Mean terrain slope |
| `floodplain_pct` | % | Share of the unit classed as floodplain |
| `longest_flowpath_m` | m | Longest D8 flow path inside the unit to its outlet |
| `drainage_density_km_per_km2` | km/km² | Stream length per unit area |
| `curve_number` | – | Area-weighted SCS CN2 from LULC × hydrologic soil group |
| `relative_travel_time` | m (relative) | $\sum L/\sqrt{S}$ over the reaches from the unit down to the gauge |

| Dynamic feature | Unit | Meaning |
|---|---|---|
| `rain_mm` | mm/day | Area-weighted IMD 0.25° rainfall |
| `tmean_c` | °C | Area-weighted IMD mean temperature |
| `et0_mm_day` | mm/day | Hargreaves–Samani reference ET |
| `rain_mm_lag1`, `_lag2`, `_lag3` | mm/day | Rain 1, 2 and 3 days earlier |
| `month_sin`, `month_cos` | – | Calendar month on the unit circle |

## 2. How CAMELS-IND relates to this

CAMELS-IND (Mangukiya et al., 2025) has 211 attributes in 8 groups:

| Group | Count |
|---|---|
| name | 7 |
| topo | 16 |
| clim | 42 |
| hydro | 73 |
| land | 13 |
| soil | 28 |
| geol | 7 |
| anth | 25 |

[camels_ind_attribute_map.csv](camels_ind_attribute_map.csv) lists every attribute, whether it comes from the DEM, and its pyhydro equivalent.

- **From the DEM.** Ten attributes come directly from the DEM: `elev_mean/median/min/max`, `slope_mean/median/min/max`, `gauge_elevation` and `dpsbar`. These are summary statistics of only two rasters, elevation and slope. Our terrain features already cover them and go further: HAND, floodplain, drainage density, flow path and travel time.
- **Streamflow signatures.** The 73 `hydro` attributes are computed from observed streamflow. They are never model inputs, because they would leak the target.
- **Three gaps.** CAMELS-IND does carry an aridity index, geology and an irrigation-related attribute; our model has none of these. They are the three candidates below.

## 3. Candidate features: derivations

**Notation:**
- $i$ is a unit with cell set $C_i$, $n_i = |C_i|$ cells and area $A_i$.
- $W$ is a gauge's watershed, $W = \{i\}$.
- $\mathcal T$ is the set of the gauge's **training days** (`configs/data_split.json`).
- $P_i(t)$ and $E_{0,i}(t)$ are the unit's daily `rain_mm` and `et0_mm_day`.

### 3a. `aridity`: Budyko dryness index

$$
\bar P_i=\frac{1}{|\mathcal T|}\sum_{t\in\mathcal T}P_i(t),\qquad
\bar E_{0,i}=\frac{1}{|\mathcal T|}\sum_{t\in\mathcal T}E_{0,i}(t),\qquad
\varphi_i=\frac{\bar E_{0,i}}{\bar P_i}\quad[-]
$$

- **Meaning.** $\varphi_i<1$: the unit is energy-limited (wet), so runoff is limited by the energy available for ET. $\varphi_i>1$: it is water-limited (dry), so most rain is evaporated (Budyko, 1974).
- **Convention.** This is the CAMELS-US `aridity` convention. CAMELS-IND `aridity_p_pet` is its inverse, $\bar P/\overline{PET}$.
- **Ratio of means, not mean of daily ratios.** On a dry day $P_i(t)=0$, so the daily ratio $E_{0,i}(t)/P_i(t)$ is undefined.
- **Training days only.** No information from the validation or test years enters a static input.
- **Watershed value, for the lumped model or a comparison.** The volumes add up, the ratios do not:

  $$
  \varphi_W=\frac{\sum_{i\in W}A_i\,\bar E_{0,i}}{\sum_{i\in W}A_i\,\bar P_i}
  \;\neq\;\frac{\sum_i A_i\varphi_i}{\sum_i A_i}
  $$

- **Why it matters here.** Rainfall falls steeply from the Western Ghats to the Deccan plateau, so $\varphi$ varies strongly between the units of one gauge. Aridity is among the most informative static inputs in large-sample LSTM studies (Kratzert et al., 2019).
- **Caveat.** Hargreaves ET0 is temperature-based. $\varphi$ is therefore a relative index across units, not an absolute water balance.

### 3b. `log10_permeability`: near-surface geological permeability

GLHYMPS 2.0 (Gleeson et al., 2014; Huscroft et al., 2018) gives one permeability $k$ [m²] per lithology polygon. It
is stored as the field `logK_Ferr_` $=100\,\log_{10}k$ (permafrost-free value). Check the ×100 scaling when the file is read.

**Steps:**
1. Rasterise the polygons onto the DEM grid: $\kappa(c)=\log_{10}k(c)$ for every cell $c$.
2. Take the unit mean:

$$
\kappa_i=\frac{1}{n_i}\sum_{c\in C_i}\kappa(c)
=\log_{10}\Big(\prod_{c\in C_i}k(c)\Big)^{1/n_i}
=\log_{10}k_{G,i}\quad[\log_{10}\mathrm{m^2}]
$$

$\kappa_i$ is the log of the **geometric mean** permeability $k_{G,i}$.

- **Why the geometric mean.** Permeability is roughly log-normal and spans many orders of magnitude, from about $10^{-17}$ m² for crystalline rock to $10^{-11}$ m² for alluvium. For a 2-D, statistically isotropic, log-normal field, the effective (upscaled) permeability is the geometric mean (Matheron, 1967). An arithmetic mean would be dominated by the single most permeable polygon.
- **Watershed value.** $\kappa$ is a cell average, so it aggregates by area: $\kappa_W=\sum_i A_i\kappa_i/\sum_i A_i$.
- **Why it matters here.** It separates Deccan basalt, Archaean granite–gneiss and alluvium. These control groundwater storage and baseflow, and low flows are where the model is weakest.
- **Caveat.** Within one gauge, $\kappa_i$ may vary little if a single lithology dominates. Check its spread across units before using it.
- **Status (Nov 2026).** Implemented as `geol_permeability` in `geol.csv`, from `<ingestion>/GLHYMPS/GLHYMPS.shp`, together with porosity and five rock-class shares (docs/attributes.md, geol.csv).

### 3c. `irrigated_pct`: irrigation proxy

The NRSC LULC-250K classes in `KRISHNA_SOIL_LULC_STACK.tif` give each cell exactly one class. The shares of disjoint
classes therefore add up to the share of their union:

$$
I_i=\frac{100}{n_i}\,\Big|\{c\in C_i:\ \mathrm{LULC}(c)\in\{\text{double/triple crop},\ \text{zaid crop}\}\}\Big|
=\texttt{lulc\_double\_triple\_crop\_pct}_i+\texttt{lulc\_zaid\_crop\_pct}_i\quad[\%]
$$

- **Why these two classes.** Outside the June–September monsoon, the Krishna basin gets little rain. A summer (zaid) crop, or a second or third crop in the same year, therefore needs irrigation from a canal, a tank or groundwater.
- **Why rabi-only is left out.** Rabi sorghum and chickpea on the Deccan black soils (vertisols) are often grown on residual soil moisture without irrigation. Counting rabi would overstate the irrigated area.
- **Watershed value.** The area-weighted mean, $I_W=\sum_iA_iI_i/\sum_iA_i$.
- **Why it matters here.** Irrigation takes water out of the river or the aquifer in the dry season. It also returns flow, which changes low flows and the dry-season water balance. CAMELS-IND only has `irrigation_frac`, the share of dams built for irrigation.
- **Caveat.** It comes from a single-date LULC map, so it cannot show irrigation expanding over 1980–2025.
- **Needs.** Nothing new: both columns already exist in `unit_features.parquet`.

## 4. Summary

| Feature | Unit | Data source | Available now | Would be computed in |
|---|---|---|---|---|
| `aridity` | – | IMD rain + Hargreaves ET0 (`forcing.parquet`) | yes | `src/model/data.py`: needs the gauge's training days |
| `log10_permeability` | log10 m² | GLHYMPS 2.0 | yes: `geol_permeability` | pyhydro `attributes.geol` |
| `irrigated_pct` | % | NRSC LULC (`lulc_double_triple_crop_pct`, `lulc_zaid_crop_pct`) | yes | pyhydro `features/landcover.py` (sum of two columns) |

## References

- Budyko, M.I. (1974). *Climate and Life*. Academic Press.
- Gleeson, T., Moosdorf, N., Hartmann, J., van Beek, L.P.H. (2014). A glimpse beneath earth's surface: GLobal HYdrogeology MaPS (GLHYMPS) of permeability and porosity. *Geophysical Research Letters* 41, 3891–3898. doi:10.1002/2014GL059856
- Huscroft, J., Gleeson, T., Hartmann, J., Börker, J. (2018). Compiling and mapping global permeability of the unconsolidated and consolidated Earth: GLobal HYdrogeology MaPS 2.0 (GLHYMPS 2.0). *Geophysical Research Letters* 45, 1897–1904. doi:10.1002/2017GL075860
- Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., Nearing, G. (2019). Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets. *HESS* 23, 5089–5110. doi:10.5194/hess-23-5089-2019
- Mangukiya, N.K., Kumar, K.B., Dey, P., et al. (2025). CAMELS-IND: hydrometeorological time series and catchment attributes for 228 catchments in Peninsular India. *ESSD* 17, 461–483. doi:10.5194/essd-17-461-2025
- Matheron, G. (1967). *Éléments pour une théorie des milieux poreux*. Masson, Paris.
