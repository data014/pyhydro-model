# Feature engineering for the discretized model: temporal, spatial and routing features

*Written 12 Nov 2026. A companion to [research_review.md](research_review.md). The analysis is done with the latest
master tables (`D:\IITD\MasterDataFinal`, 49 gauges with records), the gauge-6 pyhydro run, and the gauge-6 model runs of
11 Nov (DLSTM, DLSTM without statics, LLSTM). The diagnostics script and its tables are in
`outputs/archive/cwc_india/analysis/` (`fe_analysis.py`, `fe_gauges.csv`, `fe_minis.csv`, `fe_pairs.csv`).*

## 0. Summary

**What the data say:**

| # | Finding | Evidence | Consequence for features |
|---|---|---|---|
| F1 | **Catchment memory is 2–4 months.** | The rain sum that best explains log Q is 60–120 days (median Spearman ρ = 0.63 at 60 d, 0.62 at 90 d; 0.40 for the same day; 0.19 at 365 d). | One long-memory input (antecedent rain, or a water-deficit state) is worth testing. |
| F2 | **The trained models miss that memory.** | At gauge 6 the log-residuals of DLSTM and LLSTM correlate with 90–180-day rain (ρ = −0.23 to −0.35). Both over-predict March–May flows by a factor of 1.7–1.9. | A long-memory or water-deficit feature targets a known error, not a guess. |
| F3 | **At a daily step, routing matters only in large catchments.** | The lag from catchment rain to the rise in Q is 0 days for every gauge under 5,000 km² (31 gauges) and 0.5–1.7 days above it (median 0.53 d for 5,000–15,000 km²). | Same-day summation is adequate below about 5,000 km². Above it, add a routing feature or kernel. |
| F4 | **Flood waves travel at about 2 m/s, and distance alone predicts the lag.** | Over 47 nested-gauge pairs: lag ≈ distance / 193 km per day (ρ = 0.74). The median celerity is 174 km/day (IQR 134–192). Pairs closer than 75 km show 0-day lag; at 150–250 km the lag is about 1 day. | A one-parameter travel time $\delta_i/c$ is the right routing feature. It is better than the current $\sum L/\sqrt S$ proxy (ρ = 0.70). |
| F5 | **Rainfall heterogeneity grows with catchment size.** | The share of rain variance that is spatial, not temporal, is 0.08 under 1,000 km² and 0.41 above 15,000 km² (ρ = 0.81 with log area). The spatial CV across units on rainy days goes from 0.30 to 1.06. | Discretization has more to work with in large catchments. This is a testable prediction for the unit-size sweep. |
| F6 | **Only rainfall varies between units.** | IMD temperature is 1°, so temperature and ET0 are identical across all 23 units at gauge 6 (correlation 1.000). | Distributed temperature or PET would need another source (IMDAA, ERA5-Land). |
| F7 | **Three static pairs are near-duplicates within a gauge, and one static is nearly constant.** | At gauge 6: `relative_travel_time`–`dist_to_gauge_m` ρ = 0.99, `area_km2`–`longest_flowpath_m` 0.93, `mean_elev_m`–`mean_slope_deg` 0.92. `curve_number` has a within-gauge CV of 0.01. | Fewer, decorrelated statics; CV-aware selection. |

**What to change, in order:**

1. Add **one long-memory input**: an antecedent precipitation index with a 60–90-day time constant, or a cumulative water deficit (§2.3).
2. Replace the √S travel-time proxy with **distance-based travel time** $\tau_i=\delta_i/c$, and treat $c$ as a learnable or fitted constant (§4.3).
3. For gauges above about 5,000 km², route each unit's contribution with a **fractional-delay or gamma kernel** built from $\tau_i$ (§4.4). Below that size, keep same-day summation.
4. For the lumped and wide-input baselines, use **spatial moments of rainfall** (§3.3), not 23 raw rain columns.
5. Trim statics to a decorrelated set (§3.4), and scale them **globally** across gauges.

Each change is one `Config` switch or one small function. None needs new data except the optional distributed temperature.

---

## 1. Inventory of current features

| Group | Features | Varies across units? | Varies in time? | Notes |
|---|---|---|---|---|
| Dynamic, forcing | `rain_mm`, `tmean_c`, `et0_mm_day` | rain only | yes | `tmean` and `et0` correlate at 0.78 in time. `et0` is a deterministic function of temperature, diurnal range and day of year (Hargreaves). |
| Dynamic, engineered | `rain_mm_lag1..3` | yes | yes | Rain autocorrelation is 0.77, 0.63 and 0.54 at lags 1–3, so these largely repeat what the LSTM already sees. |
| Dynamic, calendar | `month_sin`, `month_cos` | no | yes | Steps on the 1st of each month. |
| Static, terrain | `area_km2`, `mean_elev_m`, `mean_slope_deg`, `floodplain_pct`, `longest_flowpath_m`, `drainage_density_km_per_km2` | yes | no | Correlated pairs listed in F7. |
| Static, soil/LULC | `curve_number` | barely (CV 0.01) | no | Informative only across gauges. |
| Static, routing | `relative_travel_time` | yes | no | ρ = 0.99 with `dist_to_gauge_m`. |

**Within-gauge spread at gauge 6** (CV across the 23 units):

| Feature | CV |
|---|---|
| `area_km2` | 1.17 |
| `mean_hand_m` | 0.69 |
| `longest_flowpath_m` | 0.50 |
| `relative_travel_time` | 0.47 |
| `mean_slope_deg` | 0.44 |
| `dist_to_gauge_m` | 0.44 |
| `floodplain_pct` | 0.27 |
| `drainage_density_km_per_km2` | 0.11 |
| `mean_elev_m` | 0.10 |
| `curve_number` | 0.01 |

A static with a CV near 0 inside a gauge cannot help a single-gauge discretized model distinguish units. It only becomes useful when the model is trained across gauges (research_review.md, §3.4).

---

## 2. Temporal features

### 2.1 Memory: what time scales matter

The rank correlation between log Q and the catchment rain summed over the previous $w$ days is computed for each gauge over all observed days. Medians over 49 gauges:

| $w$ (days) | 1 | 3 | 7 | 15 | 30 | 60 | 90 | 120 | 180 | 365 |
|---|---|---|---|---|---|---|---|---|---|---|
| median ρ | 0.40 | 0.45 | 0.51 | 0.54 | 0.54 | **0.63** | 0.62 | 0.60 | 0.48 | 0.19 |

The best window per gauge is 60 days at 12 gauges, 120 days at 11, 90 days at 8, 180 days at 6, and 15 or 30 days at 5 each. In the dry season (January–May), only long windows matter: ρ = −0.02 at 30 d, 0.17 at 90 d and 0.25 at 180 d. In the dry season, flow is set by storage built up over the previous monsoon.

**Residual check at gauge 6** (log(pred/obs), test and validation days, the suspect Dec 2017 block excluded):

| Candidate signal | DLSTM | LLSTM | DLSTM-NS |
|---|---|---|---|
| rain at lag 4–7 | −0.07 to −0.08 | −0.11 to −0.12 | +0.07 |
| rain sum, 30 d | −0.12 | −0.17 | +0.06 |
| rain sum, 90 d | −0.23 | −0.29 | +0.02 |
| rain sum, 180 d | **−0.30** | **−0.35** | −0.08 |
| sin(day of year) | +0.28 | +0.33 | +0.05 |

Median log(pred/obs) by month for the DLSTM:

| Month | Jan | Feb | Mar | Apr | May | Jun | Jul–Nov | Dec |
|---|---|---|---|---|---|---|---|---|
| log(pred/obs) | −0.08 | +0.03 | **+0.49** | **+0.64** | **+0.61** | +0.08 | ≈ 0 | −0.14 |

**Reading:**
- The DLSTM and LLSTM under-predict after long wet periods and over-predict pre-monsoon low flows. That is the signature of missing slow storage.
- The LSTM can, in principle, learn this. In practice three things work against it:
  - the forget gate is initialised to a ~14-day half-life (`initial_forget_bias=3`);
  - gradients stop at 365-day chunk edges;
  - the MAE loss gives low flows little weight.
- DLSTM-NS, which trained for longer (best epoch 146), shows almost none of this pattern. The memory is learnable, but not reliably, which argues for supplying it as an input.

### 2.2 Short lags

For every gauge under 5,000 km², the response lag of the rise in Q to rain is 0 days. Rain lags 1–3 therefore add little beyond what the LSTM's own memory carries. They are cheap, but keep them only if an ablation (lags vs. no lags, 5 seeds) shows a gain. Kratzert et al. (2019) use no lags.

### 2.3 Candidate long-memory features

All are causal, use forcing only, and are computed per unit for the DLSTM or per catchment for the LLSTM.

**(a) Antecedent precipitation index (API)**, an exponentially weighted rain sum:

$$
\mathrm{API}_i(t)=k\,\mathrm{API}_i(t-1)+P_i(t),\qquad k=e^{-1/T_m}
$$

- $T_m$ is the memory time scale. The windows in §2.1 suggest $T_m\in\{30,\,90\}$ days, which gives two inputs.
- The API is smoother than a rolling sum, needs no window edge, and starts from $\mathrm{API}(0)=\bar P\,T_m$.
- The current code has `rolling_mean_days` already. API is the same idea with an exponential kernel.

**(b) Cumulative water deficit (CWD)**, a bucket that empties by evaporation and fills with rain:

$$
D_i(t)=\min\!\Big(D_{\max},\ \max\big(0,\ D_i(t-1)+E_{0,i}(t)-P_i(t)\big)\Big)
$$

- $D_{\max}$ can be the unit's available water capacity times a root depth: `awc_mm_per_m` × 1 m, about 100–200 mm.
- $D_i$ grows through the dry season and resets with the monsoon. It addresses the March–May over-prediction directly: when $D$ is large, the flow should be near baseflow.
- It is a Thornthwaite–Mather-type soil-water deficit, the same quantity many conceptual models (GR4J, HBV) carry as state.

**(c) Dry-spell length** $s_i(t)$: the number of days since rain ≥ 1 mm. It is a cheap proxy for (b) when ET0 is uncertain.

**Recommendation:** test API with $T_m=90$ d and CWD as one ablation each, at 5 seeds. Keep whichever improves dry-season NSE and FLV without hurting wet-season NSE.

### 2.4 Season encoding

- The month cycle is in use. Its DLSTM residual still correlates with sin(day of year) at ρ = 0.28. That is the low-flow bias of §2.1 appearing as seasonality, not a missing calendar input.
- Use a smooth day-of-year cycle (`use_doy_cycle`) only below dams, where releases follow a calendar.
- Calendar inputs let the model learn "season → flow" without physics. They help skill but can hurt transfer to years with an early or late monsoon. Keep them, and report one ablation without them.

### 2.5 Temperature and ET0

- `et0` (Hargreaves) is built from `tmean`, `diurnal_range` and extraterrestrial radiation, which depends on day of year. With the month cycle in the inputs, `tmean` is largely redundant.
- One input is enough: keep `et0_mm_day` and drop `tmean_c` as an ablation. If it costs nothing, drop it.
- Both are identical across units (F6), so neither carries spatial information.

### 2.6 What not to add

- **Lagged observed discharge** (the data-integration LSTM of Mangukiya et al., 2023) turns simulation into one-step forecasting. It is a different task and must not be mixed into the discretization comparison.
- **Unix time or trend inputs** extrapolate outside the training range (already off by default).

---

## 3. Spatial features

### 3.1 How much spatial information exists

| Catchment area | Gauges | Spatial share of rain variance | Spatial CV on rainy days | Response lag (median) |
|---|---|---|---|---|
| < 1,000 km² | 7 | 0.08 | 0.30 | 0 d |
| 1,000–5,000 km² | 24 | 0.18 | 0.57 | 0 d |
| 5,000–15,000 km² | 15 | 0.30 | 0.87 | 0.53 d |
| > 15,000 km² | 3 | 0.41 | 1.06 | 0.63 d |

The spatial share is $\sum_t \mathrm{Var}_i[P_i(t)] / \sum_{i,t}(P_i(t)-\bar P)^2$, with area weights.

- At gauge 6 (2,731 km²) the spatial share is 0.22. The 23 units carry 21 distinct rain series with a median pairwise correlation of 0.89.
- Every unit is smaller than one IMD rain cell (about 730 km²). Units below that size get area-weighted mixtures of the same 4–6 cells, so making units smaller cannot add rainfall information. It can only add terrain information.

This gives a concrete hypothesis for the unit-size sweep (research_review.md, N1):

> The gain from discretization grows with catchment size and rainfall heterogeneity, and saturates when units become smaller than the forcing cell.

### 3.2 Distributed forcing per unit

- The current design is to feed each unit its own area-weighted rain. Keep it.
- To make temperature and ET0 vary between units, use IMDAA (12 km) or ERA5-Land (9 km) and lapse-rate-correct them with `mean_elev_m` (−6.5 °C/km). This is a sensitivity test, not a default.

### 3.3 Spatial features for lumped models: rainfall moments

A lumped model cannot see 23 rain series. Instead of feeding them as 23 columns (the "wide-input" baseline, which grows with N), describe each day's rain field with a few **spatial moments in flow-distance coordinates** (Zoccatelli et al., 2011). With $\delta_i$ the channel distance from unit $i$ to the gauge and $w_i=A_i/\sum A$:

$$
\bar P(t)=\sum_i w_iP_i(t),\qquad
\bar\delta_P(t)=\frac{\sum_i w_iP_i(t)\,\delta_i}{\sum_i w_iP_i(t)},\qquad
\sigma_{\delta,P}(t)=\sqrt{\frac{\sum_i w_iP_i(t)\,(\delta_i-\bar\delta_P)^2}{\sum_i w_iP_i(t)}}
$$

plus

$$
\mathrm{CV}_P(t)=\frac{\sqrt{\sum_i w_i\big(P_i(t)-\bar P(t)\big)^2}}{\bar P(t)},\qquad
f_{\text{wet}}(t)=\sum_i w_i\,\mathbb 1[P_i(t)\ge 1\ \mathrm{mm}]
$$

- **Storm position.** $\bar\delta_P$ relative to the catchment's mean flow distance $\bar\delta$ says whether the storm sits near the outlet (fast, peaky response) or in the headwaters (delayed, attenuated response).
- **Storm spread.** $\sigma_{\delta,P}$ describes how spread out the storm is along the flow paths.
- **Fair comparison.** These five inputs give the lumped LSTM the routing-relevant part of the rain field, with a fixed input size. If the lumped model with rainfall moments matches the DLSTM at the nested gauges, the DLSTM's gain is informational. If not, it is structural (research_review.md, §3.3). This is the cleanest version of that test.
- Set $\bar\delta_P$ to $\bar\delta$ on dry days ($\bar P<0.1$ mm) so it is always defined.

### 3.4 Static features per unit

Two kinds of spatial information exist: what the unit *is* (terrain, soil, cover) and what climate it *has* (rainfall statistics).

**Recommended decorrelated set**, chosen from the within-gauge ρ matrix and CV:

| Feature | Transform | Represents | Replaces / drops |
|---|---|---|---|
| `area_km2` | log | Unit size (sets the m³/s conversion and the response time scale) | drop `longest_flowpath_m` (ρ = 0.93) |
| `mean_slope_deg` | none | Terrain energy | drop `mean_elev_m` (0.92) or keep elevation only for orographic rain if `p_mean` is not used; drop `mean_hand_m` (0.92) |
| `floodplain_pct` | none | Valley storage, saturation-excess area | – |
| `drainage_density_km_per_km2` | none | Channel network efficiency | – |
| `curve_number` | none | Soil × land cover infiltration | across gauges only (CV 0.01 within) |
| `p_mean` (training years) | none | Wet vs dry unit | new, from forcing (research_review.md, §3.2) |
| `aridity` (training years) | log | Energy vs water limitation | new (`camels_ind_features_taken.md`, §3a) |
| `travel_time_d` | log1p | Position in the network | replaces `relative_travel_time` (§4.3) |

- **Within one gauge**, 6–8 statics is already generous for 23 units. Each static adds a direction along which the model can separate units, and with one aggregate label that freedom is exactly the identifiability risk (research_review.md, §3.2).
- **Scaling.** Standardise statics with the mean and SD **across all units of all training gauges**, not within a gauge. Within-gauge scaling makes the same physical value mean different things in different gauges, and it was one of the reasons the earlier basin-wide model failed.
- **Skewed features** (area, travel time, DOR, storage): apply `log` or `log1p` before scaling.

### 3.5 Spatial features to avoid

- `flowdir_radian`: a circular quantity fed as a scalar, discontinuous at north, and no runoff mechanism at these latitudes.
- Unit identifiers, Pfafstetter codes, `n_upstream_units`: they let the model memorise units.
- Coordinates (`outlet_x`, `outlet_y`) as inputs: they encode location rather than process and do not transfer across catchments.

---

## 4. Routing features

### 4.1 What the observations say about travel time

**Nested-gauge pairs** (57 parent–nested pairs, 32 distinct nested gauges). For each pair, I took the lag $k$ that maximises the correlation between the day-to-day change of the nested gauge's flow at $t-k$ and that of the parent at $t$, with sub-daily precision from a parabolic fit. Using the 47 pairs with a correlation above 0.3:

| Channel distance | Pairs | Median lag |
|---|---|---|
| < 75 km | 18 | 0.0 d |
| 75–150 km | 13 | 0.8 d |
| 150–250 km | 13 | 1.0 d |
| 250–400 km | 3 | 1.6 d |

- Least-squares fit: $\text{lag} = -0.07 + \delta/193\ \text{km d}^{-1}$.
- Rank correlation of lag with distance: ρ = 0.74. With the current proxy $\sum L/\sqrt S$: ρ = 0.70.
- Celerity on pairs with a measurable lag (n = 25): median 174 km/day = **2.0 m/s** (IQR 134–192 km/day).

**Within catchments.** For each unit, I took the lag of maximum correlation between its rain and the outlet's rise. It increases with the unit's distance in the large gauges:

| Gauge | Area (km²) | Spearman ρ(lag, distance) |
|---|---|---|
| 12 | 23,379 | 0.87 |
| 1 | 14,531 | 0.75 |
| 13 | 22,139 | 0.64 |
| 14 | 15,342 | 0.62 |

- It is weak or reversed in mid-size gauges, where rain is so correlated across units that unit-level lags cannot be separated.
- At gauge 6, every unit's lag is 0 days. The two nested gauges, 92 and 108 km upstream, also show a 0-day lag at daily resolution, consistent with a predicted 0.5 day.

**Conclusions:**
1. A **single celerity of about 2 m/s** explains most of the observed travel time across the Krishna. Channel distance is the dominant variable.
2. The **slope term** in $L/\sqrt S$ does not help at this scale. Outlet-to-outlet slopes between Pfafstetter units are noisy (reach-scale DEM errors), and Manning's $V\propto\sqrt S$ assumes a constant roughness and hydraulic radius that do not hold from headwater to main stem.
3. **At a daily step, routing changes the prediction only where travel times exceed about half a day**: channel distance above about 100 km, or catchments above about 5,000 km². Gauge 6 is below both.

### 4.2 Where routing information can enter a model

| Form | Where it enters | Parameters | Use |
|---|---|---|---|
| **Static scalar** (`travel_time_d`) | Unit input; the LSTM learns its own delay | 0 | Current approach; enough below ~5,000 km² |
| **Fixed kernel** applied to the unit output before summation | Output side | 0 (c fixed at 2 m/s) | Simplest physically correct routing |
| **Learnable kernel** with 1–2 global parameters | Output side | 1–2 | Large catchments; identifiable |
| **Edge features** in a GNN / TreeLSTM | Message passing | Many | Only with several gauges as labels |
| **Width function** (lumped) | Lumped model input or kernel | 0 | Routing for lumped baselines |

### 4.3 The travel-time feature

**Recommended: distance-based travel time**, replacing `relative_travel_time`:

$$
\tau_i=\frac{\delta_i}{c}\quad[\text{days}],\qquad c\approx 174\text{–}193\ \text{km d}^{-1}
$$

$\delta_i$ is the D8 channel distance from unit $i$'s outlet to the gauge (`dist_to_gauge_m`, already computed).

**Optional hydraulic-geometry refinement.** Velocity increases downstream with discharge, $v\propto Q^{m}$ with $m\approx0.1$ (Leopold & Maddock, 1953). Mean flow scales with drainage area, so per reach $r$:

$$
\tau_i=\sum_{r\in\mathrm{path}(i\to g)}\frac{L_r}{c_0\,(A_r/A_0)^{\beta}},\qquad \beta\approx0.1\text{–}0.2
$$

- $A_r$ is the upstream area at the reach and $A_0$ a reference area, for example 1,000 km².
- This replaces slope with upstream area, which pyhydro computes exactly (`full_area_km2`).
- It has two parameters, $c_0$ and $\beta$, which can be fitted once on the 47 nested-pair lags.

**As an input:** use $\log(1+\tau_i)$. As shown in §4.1, it is ρ ≈ 0.99 with `dist_to_gauge_m`, so keep only one of the two.

### 4.4 Routing kernels (output side)

Let $Q_i(t)=A_iq_i(t)/86.4$ be the contribution of unit $i$ in m³/s. Route it to the gauge with a kernel $h_i$ before summing:

$$
\hat Q_g(t)=\sum_{i}\sum_{k=0}^{K}h_i(k)\,Q_i(t-k),\qquad \sum_k h_i(k)=1,\ h_i(k)\ge0
$$

Because each kernel sums to 1, routing **conserves mass**: it delays water but never creates or destroys it.

**(a) Fractional delay, pure translation.** Matches the daily data, where most lags are fractions of a day:

$$
h_i(\lfloor\tau_i\rfloor)=1-\phi_i,\qquad h_i(\lfloor\tau_i\rfloor+1)=\phi_i,\qquad \phi_i=\tau_i-\lfloor\tau_i\rfloor
$$

**(b) Gamma kernel (Nash cascade), translation plus attenuation:**

$$
h_i(k)=\int_{k}^{k+1}\frac{t^{\,n-1}e^{-t/\theta_i}}{\Gamma(n)\,\theta_i^{\,n}}\,dt,\qquad \theta_i=\frac{\tau_i}{n}
$$

- Here $n$ is the number of linear reservoirs (Nash, 1957), so the mean delay is $\tau_i$ and the spread is $\tau_i/\sqrt n$.
- Shared parameters: $c$ (through $\tau_i$) and $n$. Both are global, which makes the kernel identifiable from one gauge.
- Fixing $n\approx3$ leaves one parameter.

**Why not a free kernel per unit or per edge.** With one label, a free kernel per unit and the runoff head compensate each other (the HydroTreeNet experience; Bindas et al. (2024) found channel geometry unidentifiable even in a physical routing model). Global parameters tied to a physical distance keep routing identifiable.

**Implementation note.** Kernel (a) or (b) is a fixed-size causal 1-D convolution over the unit contributions, applied after the model's head and before the sum. It is about 20 lines in `model.py`, differentiable, and needs no change to training. Carry the last $K$ days of each unit's contribution across chunks, as HydroTreeNet's `ROUTING_HISTORY = "carry"` does.

### 4.5 Edge features for graph models

If GNN or TreeLSTM variants are revisited with several gauges as labels, use per edge $j\to i$:

| Edge feature | Transform | Meaning |
|---|---|---|
| `reach_length_km` | log | Distance the water travels on this edge |
| `reach_travel_time_d` = length / c | log1p | Physical delay (§4.3) |
| `upstream_area_ratio` = $A^{\text{full}}_j/A^{\text{full}}_i$ | none | How much of the downstream flow this edge carries |
| `confluence_flag` / `n_siblings` | none | Junction, where flows combine |
| `strahler_order` (from the stream raster) | none | Stream hierarchy |
| `reservoir_on_edge`, `DOR_edge` | log1p | Regulation between the two units |

Drop `reach_drop_m` and `reach_slope` unless an ablation shows they help. They are the noisy terms behind the weaker √S proxy (§4.1).

### 4.6 Width function for lumped models

The lumped model can carry routing through the catchment's **width function**: the share of area at each channel distance (the geomorphological unit hydrograph of Rodríguez-Iturbe & Valdés, 1979):

$$
W(\delta)=\frac{1}{A}\sum_i A_i\,\mathbb 1[\delta_i\in\text{bin}(\delta)]
$$

Converted to time with $\delta/c$, it is a catchment-specific routing kernel. Two summary statistics can serve as lumped statics in a regional model: the mean flow distance $\bar\delta=\sum_iw_i\delta_i$ and its spread $\sigma_\delta$. In a single-gauge lumped model they are constants, so the kernel form is the only useful one there.

### 4.7 Regulation as a routing modifier

- A dam delays and attenuates more than any channel. At gauges with DOR above about 0.1, a kernel without the reservoir is misspecified.
- For now, carry `DOR` (log1p) and `regulated_area_fraction` as unit statics, and stratify results by `regulated_pct`.
- A reservoir node with storage and release is the later step (research_review.md, §8.2, Stage D).

---

## 5. Recommended feature sets per model

D = dynamic, S = static, R = routing. **Bold** marks a change from the current setup.

| Model | D | S | R |
|---|---|---|---|
| **LLSTM** (single gauge) | rain, et0, **API(90 d)** or **CWD**, month cycle | none (constant) | none |
| **LLSTM + rain moments** | as LLSTM + **$\mathrm{CV}_P$, $f_{\text{wet}}$, $\bar\delta_P$, $\sigma_{\delta,P}$** | none | none |
| **DLSTM** (single gauge, < 5,000 km²) | rain, et0, **API or CWD**, month cycle | log area, slope, floodplain, drainage density, **log travel_time_d** | same-day sum |
| **DLSTM + routing** (> 5,000 km²) | as DLSTM | as DLSTM | **fractional-delay or gamma kernel from $\tau_i$, c and n global** |
| **Regional LLSTM** | as LLSTM | log area, mean slope, p_mean, aridity, CN, AWC, log DOR, **mean flow distance** | none, or a width-function kernel |
| **Regional DLSTM** | as DLSTM | as DLSTM + CN, p_mean, aridity (**global scaling**) | kernel for large gauges |
| **GNN / TreeLSTM** (multi-label only) | as DLSTM | as DLSTM | **edge features of §4.5** |

---

## 6. How to test the features

Feature claims need the same rigour as model claims.

1. **One feature group per ablation.** Use the same seeds (≥ 5), gauges and splits. Groups: long memory (API or CWD); short lags (off); temperature (`tmean` off); calendar (off); statics (reduced set vs. current); travel-time form ($\delta/c$ vs. $\sum L/\sqrt S$); routing kernel (off vs. fractional vs. gamma, large gauges only).
2. **Score per regime**, not only NSE:
   - KGE;
   - FHV and FLV (Yilmaz et al., 2008);
   - dry-season NSE (March–May is where long-memory features should help);
   - nested-gauge NSE and PBIAS (where spatial and routing features should help).
3. **Attribution after training.** Integrated gradients of $\hat Q_g$ with respect to each input (Kratzert et al., 2019) or permutation importance on the test years. For the DLSTM, attribute per unit and check whether the attributions agree across seeds. If they do not, the model is using the feature to identify units, not as hydrology.
4. **Residual diagnostics** as in §2.1: after adding a feature, its residual correlation should drop towards 0.

---

## 7. Leakage and consistency rules

- Every engineered dynamic feature must be **causal**: it may use $t$ and earlier, never later.
- Climate statics (`p_mean`, `aridity`) use **training years only**.
- Routing constants ($c$, $\beta$, $n$) fitted on nested-pair lags use **training years only** if they are fitted outside the model. If they are learned inside it, they are trained like any other weight.
- Scalers are fitted on **training days** (dynamic) and **training units of training gauges** (static).
- The suspect-record flag (research_review.md, §2.2) removes days from both loss and metrics before any feature is evaluated.

---

## References

- Bindas, T., Tsai, W.-P., Liu, J., et al. (2024). Improving river routing using a differentiable Muskingum–Cunge model and physics-informed machine learning. *Water Resources Research* 60, e2023WR035337.
- Kratzert, F., Klotz, D., Shalev, G., et al. (2019). Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets. *HESS* 23, 5089–5110.
- Leopold, L.B., Maddock, T. (1953). The hydraulic geometry of stream channels and some physiographic implications. *USGS Professional Paper* 252.
- Mangukiya, N.K., Sharma, A., Shen, C. (2023). How to enhance hydrological predictions in hydrologically distinct watersheds of the Indian subcontinent? *Hydrological Processes* 37(7), e14936.
- Nash, J.E. (1957). The form of the instantaneous unit hydrograph. *IASH Publication* 45(3), 114–121.
- Rodríguez-Iturbe, I., Valdés, J.B. (1979). The geomorphologic structure of hydrologic response. *Water Resources Research* 15(6), 1409–1420.
- Thornthwaite, C.W., Mather, J.R. (1955). *The Water Balance*. Publications in Climatology 8(1). Drexel Institute of Technology.
- Yilmaz, K.K., Gupta, H.V., Wagener, T. (2008). A process-based diagnostic approach to model evaluation. *Water Resources Research* 44, W09417.
- Zoccatelli, D., Borga, M., Viglione, A., Chirico, G.B., Blöschl, G. (2011). Spatial moments of catchment rainfall: rainfall spatial organisation, basin morphology, and flood response. *HESS* 15, 3767–3783.
