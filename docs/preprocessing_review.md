# Preprocessing review of the pyhydro pipeline

*Review date: 20 Nov 2026. Code state: working tree after the data_ingestion-only / GLHYMPS change.*
*Test data: basin 06 Subernarekha (14 gauges, 121 mini-catchments); basin 11 Sabarmati for one check.*

## Summary

The geometry and the forcing arithmetic are correct:
- each gauge watershed is an exact set of whole mini-catchments;
- area-weighted means add up;
- no area comes from neighbouring basins;
- rain and streamflow are aligned in time.

The problems lie elsewhere: in **which gauges are trusted**, in **which years the statistics are computed over**, and in **what the input data can resolve**. None of them shows up as a FAIL in `checks.csv`.

| # | Issue | Severity | Where | Fix effort |
|---|---|---|---|---|
| 1 | Bad state-agency gauges are used, and they shape the partition; the record gate never runs | Critical | `snapping.py`, `gauges.py` | Small |
| 2 | Test years leak into the static attributes; mini and gauge statics cover different periods | Critical | `run.py`, `gauges.periods`, `data_split.json` | Small |
| 3 | Mini-catchments are far smaller than the rain and temperature grids | Critical (design) | `configs/pyhydro.yaml`, `forcing.py` | Config + doc |
| 4 | Each dam is counted only in the mini where its point falls, not in the area it regulates; dam years are missing | Critical (design) | `attributes.anth` | Doc first, then code |
| 5 | Streamflow QC too weak; monsoon-only gauges not flagged | Important | `streamflow.py`, `attributes.hydro` | Small |
| 6 | Snapping uses no area information | Important | `snapping.py` | Medium |
| 7 | Soil-group mapping does not match the cited source | Important | `attributes.py` (`HSG_OF_TEXTURE`) | Small |
| 8 | Flat terrain at the basin boundary creates false terminal outlets | Important (flat basins) | `conditioning.py`, `basin.py` | Medium |
| 9 | Minor: distance-to-outlet reference, redundant statics, unstable ids, memory log | Minor | various | Small |

---

## 1. Bad gauges are used, and they shape the mini-catchments

**What happens.** Every station in `stations.csv` that snaps becomes a forced mini-catchment outlet. In basin 06, five of the 14 are state-agency gauges with wrong coordinates, corrupted records, or both.

| Gauge | Agency | Delineated area (km²) | Mean flow (mm/day) | Runoff ratio | Days in flat runs (≥ 7 identical values) |
|---|---|---|---|---|---|
| BU2 Baripada | Odisha | 72 | 54 | 12.0 | 3,981 |
| S1 Bahalda | Odisha | 107 | 34 | 5.7 | 3,312 |
| S3 Rajghat | Odisha | 146 | 218 | 33.2 | 354 |
| BU3 Manitri | Odisha | 562 | 2.9 | 0.67 | 1,642 |
| JHMGR-50 Tamar | Jharkhand | 40 | – | – | 19 days of data in total |

- **S3.** Its daily flow correlates with the CWC main-stem gauge 012 Rajghat (r = 0.68). The two share a name, but S3's reported coordinates are 16.6 km away, so it snapped onto a 146 km² stream.
- **Flat runs.** These are filled or copied values. Example: BU2 reads 14.49 m³/s for more than 30 consecutive days in early 2005.
- **Bug.** The record-quality gates in [snapping.py:152-158](../src/pyhydro/snapping.py#L152-L158) never run: the station table built in [gauges.py:54](../src/pyhydro/gauges.py#L54) has no `pct_missing` or `record_length_years` column, so `getattr` returns `None`. A gauge with 19 days of data still forces a unit boundary.

**Why it matters.**
- A wrong gauge gives a wrong training target.
- It also changes the partition: an extra parent is cut out of its neighbours' incremental areas.

**Fix.**
1. Pass the record columns through, and gate before a gauge becomes a parent. Suggested rules:
   - at least 3 years of record;
   - a flat-run share below 10 %;
   - a median annual runoff ratio of at most 1.2.
2. Until the state gauges are checked by hand, exclude them (or put corrected coordinates in `gauge_overrides.csv`).

---

## 2. Test years leak into the static attributes

**What happens.**
- **Mini-catchments.** The `clim` rows always use the whole `period`, 1967–2025 ([run.py:265](../src/pyhydro/run.py#L265)).
- **Gauges.** Gauge rows use training years only if the gauge is listed in `configs/data_split.json`, which holds only the 51 Krishna gauges. All other gauges use 1967–2025.

**Why it matters.**
- In basins 06 and 11, `p_mean`, `aridity_p_pet`, the wet/dry spell statistics and `hydro` are all computed over test years. That is leakage.
- Even in Krishna, the lumped model's statics (gauge, training years) and the discretized model's statics (minis, all years) are computed over different periods. The comparison between the two models is then not like-for-like.
- Per-gauge splits are fine for a single-gauge model. They are not fine for a regional or nested model: nested gauges share the same rainfall, so a year that is test for one gauge must not be train for another (`docs/research_review.md`).

**Fix.**
1. Use one common split for the basin (or for all basins).
2. Compute mini and gauge `clim` (and gauge `hydro`) on its training years only.

---

## 3. Mini-catchments are much smaller than the forcing grids

**What happens.** Pfafstetter depth 1 is applied inside each piece between gauges, so unit size depends on how many gauges a basin has.

| Basin 06 | Value |
|---|---|
| Median mini area | 98 km² |
| IMD rain cell (0.25°) | about 717 km² |
| IMD temperature cell (1°) | about 11,500 km² |
| Minis smaller than one rain cell | 90 % |
| Minis smaller than a quarter of a rain cell | 70 % |
| Minis whose rain correlates above 0.99 with another mini's rain | 67 % |
| Distinct tmax series among the 121 minis | 37 |

- **Temperature has no elevation correction.** Mini mean elevation inside Jamshedpur's watershed ranges from 166 to 656 m, which at 6.5 °C/km is about 3 °C of real difference; the forcing does not show it.
- **PET inherits the problem.** PET (Hargreaves) is computed from the 1° temperature, so it has the same limitation.

**Why it matters.** Below about one rain cell, the discretized model mostly gets new *static* information, not new *weather*. An "optimal unit size" found below that scale measures the value of the static attributes, not of spatially varying weather.

**Fix.**
1. Run the unit-size sweep with `depth_mode: adaptive` and `target_unit_area_km2` of about 700, 1500, 3000 and 6000 km², plus a lumped run. This makes unit size a controlled variable, independent of gauge density.
2. Write the derivation for a lapse-rate temperature correction in `docs/` before deciding whether to code it: $T_{unit} = T_{grid} + \Gamma\,(\bar z_{grid} - \bar z_{unit})$.
3. State the forcing resolution as a limitation in the paper.

---

## 4. Dams are counted only in the mini that holds the dam point

**What happens.**
- The largest GRanD dam in basin 06 (1,960 MCM) falls in mini `0600016`, which has an own area of 30 km² but an upstream area of 5,765 km². That is the only place it is counted.
- Its construction year is missing, so `first_dam_year` is NaN.
- Degree of regulation (storage / mean annual flow volume) at the main-stem gauges is 0.19–0.31.
- GRanD lists only 2 dams in the whole basin, so coverage of Indian dams is thin.

**Why it matters.**
- In a model that sums mini outputs at the gauge, a dam that is a static of one small mini cannot regulate the 5,765 km² upstream of it.
- Without a dam year, the model cannot tell pre-dam from post-dam flow.

**Fix.** Write this up in `docs/` first, then code it:
- an upstream-cumulative regulation feature per mini (upstream storage / upstream mean flow);
- dam years, from the National Register of Large Dams (NRLD) if GRanD lacks them.

---

## 5. Streamflow QC is too weak

**What happens.** [streamflow.py:36](../src/pyhydro/streamflow.py#L36) flags only sentinel values, negative values and values above 500 mm/day.
- **The cap almost never binds.** For an 18,000 km² basin, 500 mm/day is about 104,000 m³/s. The suspect gauges sit just under it (498–499.9 mm/day).
- **Not flagged at all:** flat lines, years with a runoff ratio above 1, and isolated spikes.
- **Fekoghat (011) has records only for June to October.** Its `q_mean`, `runoff_ratio` and `bfi` are monsoon-season values, yet they sit in the same columns as year-round gauges, with nothing to mark them.

**Fix.** Add flags:
- **Flat runs:** at least 7 identical non-zero values.
- **Annual water balance:** a year whose runoff ratio exceeds 1.2.
- **Isolated spikes:** a value more than 10× both of its neighbours.
- **Record season:** the share of record days in each season, so that monsoon-only gauges are marked in `hydro.csv`.

---

## 6. Snapping uses no area information

**What happens.**
- The snap takes the main-stem cell nearest to the reported point, searching within 1.5 km and then 3 km.
- When the reported coordinates are further off, it lands on a local stream. That is how S3, S1 and BU2 ended up on 72–146 km² streams.

**Fix.** Use information that is already in data_ingestion:
- CAMELS-IND `ghi_lat`, `ghi_lon` and `ghi_area` (gauges relocated by GHI onto the river network, 472 gauges): use them as automatic overrides, and choose the snap candidate whose upstream area is closest to `ghi_area`;
- `stations.csv` `river_snap_lat/long` as a fallback anchor.

This turns the CAMELS-IND check from a check after the run into a constraint during snapping.

---

## 7. The soil-group mapping does not match its cited source

**What happens.** `HSG_OF_TEXTURE` in [attributes.py:186](../src/pyhydro/attributes.py#L186) cites NEH-630 ch. 7. As I recall that chapter's texture guidance, it differs from the code:

| USDA texture | Code | NEH-630 ch. 7 (2009) text |
|---|---|---|
| loamy sand | A | B |
| loam, silt loam | B | C |
| clay loam, silty clay loam | D | C |

The code is closer to the older Rawls / TR-55 texture table. Check against the original document.

**Why it matters.** Clay loam (68 components) and loam (35) are the most common textures in basin 06. The mapping therefore shifts `hsg_*_frac` (median B share 0.67, C share about 0) and `curve_number`.

**Fix.** Choose one source, apply it fully, and cite it.

---

## 8. Flat terrain at the basin boundary creates false terminal outlets

**What happens.**
- Depression filling drains to the edge of the basin boundary everywhere ([conditioning.py:46](../src/pyhydro/conditioning.py#L46)).
- Every edge pit that drains at least 15 km² becomes a terminal outlet ([basin.py:150](../src/pyhydro/basin.py#L150)).
- In flat country, ground that should drain inward instead drains out across the boundary.

| Basin | Terminal outlets other than the main one | Their area |
|---|---|---|
| 06 Subernarekha | 8, all on the coast (one is the Burhabalang mouth) | 5,287 km², real |
| 11 Sabarmati | 25, inland along the western divide near Nal Sarovar | 1,610 km², not real outlets |

- **No river burning.** No river network is burned into the DEM, so flat deltas and plains depend on SRTM alone.
- **Basin 06 is still fine.** Its CWC gauges overlap the CAMELS-IND catchments at IoU 0.97–0.985.

**Fix.** For flat basins (Sabarmati, Ganga, the Mahanadi delta):
- burn a river network (for example HydroRIVERS, through data_ingestion), or use a hydrologically conditioned DEM;
- report the inland terminal area in `checks.csv`.

---

## 9. Minor issues

- **Distance reference.** `dist_to_outlet_km` is measured to the basin mouth, not to the gauge being modelled. Compute the distance to the gauge in the loader: `dist(mini) − dist(gauge)`.
- **Redundant statics.** Do not use these as model inputs:
  - `drainage_density` mostly reflects the 5 km² stream threshold;
  - `p_mean_anum` and `pet_mean_anum` duplicate `p_mean` and `pet_mean`;
  - `slope_min` is nearly always 0.
- **Ids are not stable.** `mini_id` and `pfaf_code` change whenever the configuration changes. Key experiment results by the run configuration (stored in `run.json`).
- **Memory log.** `peak_rss_gb` is always null because `psutil` is not installed.

---

## Checked and correct

| Check | Result |
|---|---|
| Gauge watershed = whole minis | Area of minis = D8 upstream area at every gauge (`gauge_area_equals_uparea`) |
| Gauge row = area-weighted mean of its minis | Exact for means and shares (Jamshedpur: `p_mean` 3.5927 in both); daily rain within 0.0007 mm/day |
| No inflow from neighbouring basins | Cells outside the CWC polygon are masked; minis cover 99.56 % of it |
| Rain–flow timing | Rise in flow correlates most with same-day rain at 5 gauges (837–14,132 km²; r = 0.29–0.44 at lag 0). No sign that rain from after the flow reading is used |
| Delineation vs CAMELS-IND | IoU 0.966–0.985 for the CWC gauges of basin 06 |
| GLHYMPS porosity vs CAMELS-IND | Within 0.003 at 7 shared gauges |
| Method choices | Equal-area grid, exact polygon–cell overlap weights, PET per grid cell before averaging, discharge type priority from data_ingestion |

---

## Order of fixes

1. **Gauge trust** (issues 1, 6): a record and water-balance gate before gauges become parents; exclude or override the five state gauges; CAMELS-IND relocated coordinates and areas as snap targets.
2. **Leakage** (issue 2): one common split; mini and gauge `clim` on training years only.
3. **Streamflow QC** (issue 5): flat-line, annual water-balance, spike and record-season flags.
4. **Design write-ups in `docs/`** (issues 3, 4): unit-size sweep starting at about one rain cell, the lapse-rate correction, and upstream regulation per mini.
5. **Lower priority** (issues 7, 8, 9): the soil-group mapping; river burning for flat basins; the minor items.

Items 1–3 are code changes. Items 4 start as derivations in `docs/`, as agreed for new features.
