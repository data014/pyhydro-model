# Data needed for EA-LSTM, MC-LSTM, Tree-LSTM (and δHBV), and whether GLEAM4 is usable

Companion to [lstm_variants.md](lstm_variants.md).

**Short answer.**

- **GLEAM4 is usable and worth adding, but mainly as a training target and a water-balance check, not as just
  another input.** It covers 1980–2025 at 0.1° and daily resolution, under CC BY 4.0, so it spans the full
  1985–2005 record. Its research value for this project:
  1. **actual evaporation E as a second label at every mini-catchment.** This gives internal supervision that the
     single gauge label can't, so it directly addresses the DLSTM identifiability problem;
  2. **a target for MC-LSTM's "trash" (evaporation) cell**;
  3. **Penman potential evaporation Ep** to replace the temperature-only Hargreaves PET;
  4. **a P − E − Q closure check** that tests whether missing rain causes the runoff ratios above 1.
- **Three caveats decide how it can be used:**
  1. GLEAM is a model output, driven by **MSWEP rainfall, not IMD**;
  2. irrigation is not modelled explicitly, and the Krishna is heavily irrigated;
  3. its vegetation inputs (MODIS LAI/FAPAR) only start in 2000, so **training years (1985–1995) and test years
     (1995–2005) may differ in quality**.
- **The datasets that matter most besides GLEAM:**
  1. **reservoir storage over the full period** (Hou et al. 2022, monthly 1984–2015, built on the GRanD dams you
     already use);
  2. **a second rainfall product** (MSWEP v2.8 or CHIRPS);
  3. **irrigation history** (Historical Irrigation Dataset, ICRISAT district data);
  4. **more catchments** (CAMELS-IND).

**One rule for every new input:** it must cover **both** 1985–1995 and 1995–2005 with the same method. Anything that
starts in 2000 or later (MODIS, IMERG, GRACE, GLEAM4.xb) sees only part of the test decade, so it would add a
distribution shift between training and test.

---

## 1. GLEAM4: what it is

Sources: GLEAM4 readme (v4.1, ICDC copy), Zenodo record 10.5281/zenodo.14724263 (v4.2a), ICDC release notes for v4.2a
(2025) and v4.3a (2026), Miralles et al. (2025) *Scientific Data*, doi:10.1038/s41597-025-04610-y.

| Item | Value |
|---|---|
| Versions | **4.2a** (1980–2024); **4.3a** released June 2026 (1980–2025). The release notes list no method changes, only a year added. **Pin one version and record it** |
| "a" vs "b" | **a**: 1980 onward, forced by reanalysis and merged products. **b**: 2003 onward, satellite-driven. **Only "a" covers 1985–2005** |
| Grid | 0.1° × 0.1°, daily (monthly and yearly aggregates also provided) |
| Format | NetCDF, one file per variable per year, global 1800 × 3600; missing values = −999 |
| Access, licence | Free from www.gleam.eu (also Zenodo for 4.2a, CC BY 4.0). Cite Miralles et al. 2011 and 2025 plus the module papers listed in the readme |
| Validation | 473 eddy-covariance sites, median correlation 0.73 and RMSE 0.95 mm/day (Miralles et al. 2025). Indian flux sites are few |

### 1.1 Variables (all daily)

| Var | Meaning | Unit | Use here |
|---|---|---|---|
| **E** | actual evaporation (= Et + Eb + Ew + Ei + Es + Ec) | mm/day | **target / constraint** |
| **Ep** | potential evaporation (Penman: net radiation, air temperature, wind, VPD, vegetation height) | mm/day | **input**, replacing Hargreaves PET |
| Et, Eb, Ei | transpiration, bare-soil evaporation, interception loss | mm/day | interpretation of MC-LSTM cells |
| **Ew** | open-water evaporation | mm/day | reservoir evaporation losses (large reservoirs only, at 0.1°) |
| Es, Ec | snow sublimation, condensation | mm/day | ≈ 0 in Krishna, ignore |
| **SMrz**, SMs | root-zone and surface soil moisture | m³/m³ | optional input (ablation), or a check on model states |
| S | evaporative stress (= E / Ep) | – | static summaries (seasonality of water stress) |
| H | sensible heat flux | W/m² | not needed |

### 1.2 Forcing of GLEAM4.xa (from the readme)

| Input | Source | What it means for this project |
|---|---|---|
| Precipitation | **MSWEP** | GLEAM's water balance is consistent with MSWEP, **not with IMD**. Before comparing E with IMD-based P − Q, also get MSWEP (§3) |
| Radiation, air temperature, VPD | MSWX | Ep is much better informed than Hargreaves (temperature only) |
| Wind | ERA5 | – |
| Surface soil moisture (assimilated) | ESA CCI SM | The record starts in 1978 but is sparse in the early years. Assimilation partly corrects rainfall errors, and may pick up some irrigation signal |
| Vegetation | VODCA (VOD), **MOD15A2H LAI/FAPAR (MODIS, from 2000)**, MEaSUREs VCF, GEDI/Landsat height | **The readme does not say how LAI/FAPAR are filled before 2000** (probably a climatology). Check the Scientific Data paper. If so, E before 2000 does not follow year-to-year changes in vegetation |
| Irrigation | **not modelled explicitly** | In irrigated command areas (Tungabhadra, Upper Krishna, Bhima projects) GLEAM probably **underestimates** ET |

### 1.3 Size and processing

- One global daily file holds about 6.5 million cells × 365 days. For 1985–2005 × 4 variables (E, Ep, SMrz, Ew),
  download per year and **clip to India on arrival**. Krishna needs only about 65 × 80 cells.
- A 0.1° cell is about 120 km² at 16° N:

  | Unit | Size | GLEAM cells per unit |
  |---|---|---|
  | Gauge watersheds | 900–66,000 km² | about 8–550 cells: well resolved |
  | Minis | 50–100 km² | about 0.4–0.8 cells: neighbouring minis share values |

  Use **area-weighted** cell fractions, the same as for the IMD grid. At mini level, treat E as a smooth field,
  not an independent per-mini measurement.
- It belongs in `data_ingestion` (a `gleam` source next to `forcings_imd`). pyhydro would then average it per mini
  and per gauge, as it does with IMD.

---

## 2. GLEAM4: research significance, per model

| Use | Model | How | Why it matters | Expected result |
|---|---|---|---|---|
| **Per-mini E as an auxiliary label** | DLSTM, MC-LSTM-DLSTM, Tree-LSTM | Second output head per mini, Ê_i; loss = NSE(Q_gauge) + λ · Σ_i NSE(E_i) | The gauge label fixes only the **sum** of mini runoff. E at every mini constrains how rain is **split** between flow and evaporation, inside the catchment. That is the identifiability gap in `research_review.md` §3 and paper idea P2 | Little change in outlet NSE. Much more plausible internal partitioning. Ouyang et al. (2025, WRR), with streamflow and ET in one LSTM on CAMELS-US: streamflow NSE unchanged, but better skill on soil moisture, a variable not used in training |
| **Trash-cell target** | MC-LSTM, δHBV | Loss term on (trash-cell outflow − E_GLEAM). In δHBV, on the model's AET | Turns the loss cell into a named, checkable flux. The figure "trash cell vs GLEAM E" plays the role of the paper's snow-cell figure | Better PBIAS and low-flow behaviour if GLEAM E is reasonable; worse fit at irrigated gauges, which is informative too |
| **Ep in place of Hargreaves PET** | all | Swap the `pet` input; recompute `aridity` from Ep | Hargreaves ignores radiation, humidity and wind, which change strongly across the monsoon | Small gain; a cleaner aridity static |
| **Water-balance closure** | diagnosis (all) | Per gauge, long-term P_IMD − Q − E_GLEAM, and the same with P_MSWEP | Tests whether runoff ratios > 1 (Samdoli 1.21, Warunji 1.09, Terwad 1.05) come from rainfall undercatch. Goteti & Famiglietti (2024, HESS) found such spurious imbalances across 242 Indian watersheds and attributed them mainly to rainfall uncertainty | Gives a **prior for MC-LSTM's rain multiplier α**, and a list of gauges whose forcing can't close the balance |
| **Statics from GLEAM** | EA-LSTM, regional | Long-term E/P, Ep-based aridity, mean SMrz, seasonal S (training years only) | Water-availability attributes that don't come from the discharge record, so no target leakage (unlike `hydro`) | Better catchment embeddings; easy to interpret |
| **SMrz as dynamic input** | all, as **one ablation** | Extra input | Gives the model a soil-water state; it acts as a second rainfall source (MSWEP) with memory | Probably a gain, but report it separately: it is no longer a forcing-only model |

**Do not** use E both as input and as target. **Do not** treat GLEAM as observed ET: weight its loss term (λ about
0.1–0.5, tuned on the training years). Sadler et al. (2022, WRR) found the weight of the auxiliary loss decides
whether multi-task training helps at all.

**Is the novelty real?** Multi-task LSTMs with streamflow and ET exist (Ouyang et al. 2025, CAMELS-US). What I did not
find in this search: **per-sub-catchment ET supervision of a discretized/aggregated LSTM**, or **an ET-supervised
MC-LSTM loss cell**, for Indian basins. Both look new. Run a proper literature search before claiming either.

---

## 3. Other datasets, ranked

Coverage is checked against your 1985–2005 record. ✔ = full, ◐ = partial, ✘ = none.

| # | Dataset | What it gives | Period | Grid | 1985–2005 | Needed for | Why |
|---|---|---|---|---|---|---|---|
| 1 | **Reservoir storage, Hou et al. (2022, HESS 26, 3785)** | monthly storage of ~6,700 GRanD reservoirs from Landsat + altimetry | 1984–2015 | per reservoir | ✔ | all, mainly regional and EA-LSTM | 14 of 30 gauges have DOR > 0.5. Storage change ΔS at upstream dams is the missing term of the water balance. Same dam IDs as your GRanD layer |
| 2 | **CWC National Register of Large Dams (NRLD)** | all large dams in India: year, storage, purpose | static (year built) | per dam | ✔ | EA-LSTM statics, MC-LSTM | GRanD misses many Indian dams; better `DOR`, `n_dams`, and dams built during 1985–2005 |
| 3 | **MSWEP v2.8** | merged gauge + satellite + reanalysis rainfall | 1979– | 0.1°, 3-hourly | ✔ | MC-LSTM (mass input), δHBV, all | Rainfall consistent with GLEAM. A second rainfall input helps LSTMs (Kratzert et al. 2021, HESS 25, 2685). Test whether it closes the balance at the Western Ghats gauges. Free for non-commercial use |
| 4 | **CHIRPS v2** | gauge + satellite rainfall | 1981– | 0.05°, daily | ✔ | same as 3 | Open licence; finer grid for the Ghats rainfall gradient |
| 5 | **Historical Irrigation Dataset (Siebert et al. 2015)** and **FAO GMIA v5** | area equipped for irrigation | 1900–2005 (HID, snapshots; check the time step); ~2005 (GMIA) | 5′ | ✔ | all (statics / slow dynamic) | Explains the over-prediction in the test decade as irrigation expanding |
| 6 | **ICRISAT District Level Database** | annual irrigated area by source (canal, tank, well), cropping | 1966–2017 | district | ✔ | regional, EA-LSTM | Annual, India-specific, separates groundwater from canal irrigation |
| 7 | **CAMELS-IND** (already in `data_ingestion`) | forcing, statics, discharge for Indian catchments | 1980– | catchment | ✔ | **EA-LSTM**, regional, MC-LSTM regional | EA-LSTM needs many diverse catchments; 30 are too few to learn a catchment embedding. Use its catchments for pre-training or pooling |
| 8 | **MSWX** or **ERA5-Land** | radiation, humidity, wind, temperature | 1979– / 1950– | 0.1° | ✔ | all | Raw drivers instead of only GLEAM's Ep; IMD temperature is 1° |
| 9 | **GIMMS NDVI (3g / 4g)** or **GLASS LAI** | vegetation dynamics | 1981/1982– | ~8 km / 0.05° | ✔ | all (dynamic input) | Cropping intensity over time; the same series in both periods, unlike MODIS |
| 10 | **ESA CCI Land Cover** | annual land cover | 1992–2022 | 300 m | ◐ (from 1992) | statics per period | Your land cover is ESA WorldCover 2021 only: land use after the test decade |
| 11 | **CGWB groundwater levels** (India-WRIS) | well levels, quarterly | varies; check coverage | wells | ◐ | regional, diagnosis | Groundwater decline is a likely cause of falling baseflow after 1995 |
| 12 | **More CWC / India-WRIS discharge at nested gauges** | labels at inner points | as available | gauge | ◐ | **Tree-LSTM**, nested-label DLSTM | Tree-LSTM is identifiable only with inner labels |
| 13 | MERIT Hydro / GRWL | river width, flow direction, channel attributes | static | 90 m / 30 m | ✔ | Tree-LSTM routing statics | Per-reach statics for learned routing; low priority |
| — | GRACE / GRACE-FO, IMERG, MODIS ET/LAI, GLEAM4.xb | – | 2002/2000/2003 onward | – | ✘ for training | – | Start after the training period. Use only for evaluation in the test decade, never as input |

### 3.1 What each model needs, in short

| Model | Must have | Strongly recommended | Optional |
|---|---|---|---|
| **EA-LSTM** | statics without leakage (have most); **more catchments** (CAMELS-IND) | DOR / storage from NRLD + GRanD; irrigation share (HID / GMIA); GLEAM-based climate statics | land-cover change |
| **MC-LSTM** | rainfall you trust for mass: IMD + rain multiplier, or **MSWEP / CHIRPS** | **GLEAM E** for the trash cell; **GLEAM Ep** | reservoir ΔS (Hou et al.) as a known sink/source |
| **Tree-LSTM** | **nested gauge discharge** | GLEAM E per mini (internal label) | channel attributes (MERIT Hydro / GRWL) |
| **δHBV** (if added) | same as MC-LSTM | GLEAM E and SMrz to check HBV's internal states | – |

---

## 4. Suggested order of work

1. **GLEAM4.2a or 4.3a (E, Ep, SMrz, Ew) + MSWEP v2.8**, clipped to India, 1984–2006. Average them per mini and per
   gauge in pyhydro.
2. **Water-balance table per gauge**: P_IMD, P_MSWEP, E_GLEAM, Q, and the residual. Decide which gauges MC-LSTM can
   model and set α priors. This table is a result in its own right.
3. **Swap Hargreaves PET for GLEAM Ep** in the existing models (a one-line ablation) to show the effect of the
   input alone.
4. **Reservoir storage (Hou et al.) + NRLD** → regulation statics, and ΔS for the regulated gauges.
5. **CAMELS-IND pooling** for EA-LSTM.
6. Irrigation history (HID / ICRISAT) once the over-prediction in the test decade is the open question.

---

## References

- Goteti, G., Famiglietti, J. (2024). *HESS* 28, 3435 (water imbalance in 242 Indian watersheds,
  attributed mainly to rainfall underestimation). https://hess.copernicus.org/articles/28/3435/2024/
- Hou, J., van Dijk, A. I. J. M., Beck, H. E., Renzullo, L. J., Wada, Y. (2022). Remotely sensed reservoir water
  storage dynamics (1984–2015) and the influence of climate variability and management at a global scale. *HESS*
  26, 3785–3803. https://hess.copernicus.org/articles/26/3785/2022/
- Kratzert, F., Klotz, D., Hochreiter, S., Nearing, G. S. (2021). A note on leveraging synergy in multiple
  meteorological data sets with deep learning for rainfall–runoff modeling. *HESS* 25, 2685–2703.
- Miralles, D. G., et al. (2025). GLEAM4: global land evaporation and soil moisture dataset at 0.1° resolution
  from 1980 to near present. *Scientific Data*. doi:10.1038/s41597-025-04610-y
- Ouyang, Gu, Ye, Liu, Zhang (2025). Exploring hydrological variable interconnections and enhancing
  predictions for data-limited basins through multi-task learning. *Water Resources Research* 61, e2023WR036593.
  doi:10.1029/2023WR036593. The scores quoted above are from its preprint.
- Sadler, J. M., Appling, A. P., Read, J. S., Oliver, S. K., Jia, X., Zwart, J. A., Kumar, V. (2022). Multi-task
  deep learning of daily streamflow and water temperature. *Water Resources Research* 58.
- Siebert, S., et al. (2015). A global data set of the extent of irrigated land from 1900 to 2005. *HESS* 19,
  1521–1545.
- Zhao, G., Gao, H. (2018). Global reservoir surface area dataset (GRSAD), 1984–2015 (the area series the storage
  products build on).
- GLEAM4 readme, data policy and forcing table: https://www.geo.uni-hamburg.de/en/icdc/data/land/docs-land/readme-gleam-v4-1.pdf
