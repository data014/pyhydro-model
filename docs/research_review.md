# Research review: discretized LSTM for the Krishna basin

*Written 12 Nov 2026 from the pyhydro pipeline, `src/model/`, the gauge-6 runs of this week, and the 48-gauge
transferability report of 29 Oct 2026 (`gauge_pipeline_new/Transferability_Report.md`).*

## 0. Verdict in five lines

1. **The pipeline is sound for the claim it currently tests.** I found no data leakage: inputs are scaled on training days only, thresholds come from training data, the best epoch is chosen on validation, and the test years are touched once. The nested gauges are never labels, so the interior test is genuinely out of sample.
2. **The claim it tests is narrower than "generalizability and transferability".** It tests prediction at *ungauged interior points of a trained catchment*. It does not yet test transfer to a *new* catchment, which is what the CAMELS-IND regional LSTM does. Both are legitimate; they must be named separately.
3. **The evidence so far is consistent and useful but statistically thin.** One seed per model; at gauge 6 the gain at nested gauges is +0.08 to +0.10 NSE, and across 48 gauges the median gain is +0.09 to +0.12 (54 pairs). Seeds and significance tests are the missing piece, not more model variants.
4. **Two data problems must be fixed before any number goes into a paper:** the discharge QC misses implausible records (a 3,300 m³/s dry-season block at Shimoga passes), and the CAMELS-IND observed series for the same gauge is corrupted in 2017–2018 (values 70–85 times too large), so a benchmark against CAMELS-IND needs a shared, cleaned observation record.
5. **The strongest novelty available is not a new architecture.** It is (a) the unit-size sweep that answers "what is the optimal discretization", and (b) the identifiability problem of learning per-unit runoff from a single aggregated label, with mass balance and nested labels as the constraints that fix it. Both fit your stated research idea and need little new code.

---

## 1. The research question, stated precisely

Three different things are called "generalization" in this project. Each needs its own test.

| Type | Question | Test | Current status |
|---|---|---|---|
| **Temporal** | Does the model hold up in unseen years at the training gauge? | Test years at the outlet | Done (test split) |
| **Interior spatial** (PUB inside a trained catchment) | Can the model predict at a point *inside* the catchment it never saw a label for? | Nested gauges, never used as labels | Done (nested-gauge scoring) |
| **Exterior spatial** (PUB in a new catchment) | Can the model predict a catchment it was never trained on? | Leave-gauge-out across catchments | **Not possible with single-gauge training** |

The discretized LSTM (DLSTM) as built is a *single-gauge* model, so it can only claim the first two. The CAMELS-IND LSTM
([Mangukiya et al., 2023](https://pure.psu.edu/en/publications/how-to-enhance-hydrological-predictions-in-hydrologically-distinc/))
is a *regional* model and claims the third. Comparing them directly is a category error unless the DLSTM is also trained
regionally (Section 8). Kratzert et al. ([2024](https://hess.copernicus.org/articles/28/4187/2024/)) argue, with evidence
on 531 CAMELS basins, that single-basin LSTMs are generally worse than regional ones. Your work can be positioned *in
response* to this: discretizing one catchment into N units turns a single-gauge problem into a regional-like problem with
N pseudo-basins and one aggregated label. That reframing is a real contribution if the experiments are designed around it.

---

## 2. Pipeline audit

Each row: what I checked, the verdict, and the fix if one is needed.

### 2.1 Data and features

| Component | Finding | Verdict | Fix |
|---|---|---|---|
| Catchment delineation, units, DAG | pyhydro reproduces the old pipeline on gauge 6 exactly (23 units, same statics to 1e-7, same forcing to 1e-5, identical discharge). | OK | – |
| Static features (8) | All DEM/LULC-derived, physically meaningful, low redundancy after dropping HAND/flowpath pairs. `curve_number` and `awc` barely vary within a gauge (CV 2 % and 9 %). | OK | For cross-gauge training, scale statics globally, not per gauge. |
| **Rainfall resolution** | IMD 0.25° ≈ 730 km² per cell. Every one of the 23 units at gauge 6 is smaller than one cell (15–642 km²). Units get area-weighted mixes of 4–6 cells: 21 distinct series, median correlation 0.89, minimum 0.61. | **Limits the method** | The spatial information the DLSTM can exploit is bounded by the forcing resolution. This is the single most important design fact for the "optimal discretization" question (Section 9, N3). |
| **Temperature and ET0** | IMD 1° temperature: identical across all 23 units (correlation 1.000). Hargreaves ET0 is therefore also identical. | **Only rain is distributed** | State this in the paper. Consider IMDAA (12 km) or ERA5-Land (9 km) temperature for a sensitivity test. |
| LULC | One snapshot (ESA WorldCover 2021), the only land-cover source by choice; irrigation expanded 1980–2025. | Caveat | State the non-stationarity as a limitation of static land cover. |
| Forcing completeness | No gaps 1980–2025 for gauge 6; asserted in the loader. | OK | – |

### 2.2 Discharge quality control

| Finding | Evidence | Fix |
|---|---|---|
| pyhydro's implausibility rule is too loose. | `qc_max_mm_per_day: 500` = 15,800 m³/s at gauge 6; only 1 day flagged in 46 years. The Dec 2017 block (15 days at 3,200–3,400 m³/s, 104 mm/day) passes, though the catchment received 19 mm of rain over 2.5 months and the values repeat exactly on consecutive days (3372.68 ×2, 3353.85 ×2). | Add a rain-conditioned check: flag a day when Q jumps > k× the previous day and 30-day antecedent catchment rain < r mm; flag runs of exactly repeated values; add a flag code "suspect" and report metrics with and without such days. |
| The same block exists in CAMELS-IND's record. | CAMELS 04050 shows 3,353.8 on 2017-12-11, as ours. So it is in the CWC source, not an ingestion error. | Both datasets need the rule. |
| CAMELS-IND's observed series at Shimoga is corrupted in 2017–2018. | 229 days are 70–85× larger than ours; max 105,456 m³/s on 2018-08-14 (ours: 3,001). The 2018 mean is 35,597 m³/s. For 1991–1998 about 1,500 days differ by ±10 % (different data revisions). | Any CAMELS-IND benchmark must use one agreed, cleaned observation record for both models. The published `lstm_pred_streamflow.csv` cannot be scored against CAMELS' own observations after 2016 at this gauge (it gives NSE −0.14 with PBIAS −97 %, an artefact of the corrupted observations, not of the model). |
| Effect on your reported test skill. | The Dec 2017 block alone lowers test NSE from 0.79 to 0.60 (DLSTM) and 0.77 to 0.59 (LLSTM). | Fix the QC rather than editing the model code. |

### 2.3 Splits

| Finding | Verdict |
|---|---|
| Chronological blocks by "usable monsoons" (≥ 80 % of Jun–Sep days observed), 60/20/20 with a 180-day warm-up before the first observation. | Defensible and documented. |
| Splits differ per gauge (`configs/data_split.json`). | Fine for single-gauge models. **Not fine for any cross-gauge model**: a year that is "test" for gauge A is "train" for gauge B, and both share the same rainfall, so a regional model would see the test weather. Use one common split (e.g., train ≤ 2005, val 2006–2015, test 2016+) for regional experiments, accepting fewer gauges. |
| Warm-up of 365 days from 1980 excluded from loss and metrics; LSTM state carried across chunks. | OK |

### 2.4 Training and model selection

| Component | Finding | Verdict |
|---|---|---|
| Scaling | Dynamic inputs standardised on training days only; statics across units; target never scaled. | OK (no leakage) |
| Outlier rule | p99.9 threshold from train+val, applied to train+val only; test untouched. | OK. Using val values in the threshold is a mild coupling, not leakage of the test. |
| Loss | MAE in m³/s. Median-seeking, so it under-predicts volume in skewed records (PBIAS −18 to −22 % in test). | Known; your Box-Cox/censored loss note (`notes/low_flow_loss_and_travel_time.md`) is the right fix. Keep it as an ablation, not the default, so results stay comparable with the 48-gauge report. |
| Model selection | Best epoch by validation loss; early stopping 50; LR plateau. | OK. Validation scores are optimistic by construction; report test only in headline tables. |
| Seeds | One (42). | **Insufficient.** Use ≥ 5 seeds and report ensemble means and per-seed spread (Kratzert et al. 2019 used 8–10). |
| Capacity | DLSTM 7,489 parameters; LLSTM and DLSTM-NS 6,465. The gap is the static input weights only. | Fair comparison. |
| Compute | ~7 min per gauge on CPU for 23 units; the 48-gauge batch is hours, not days. | Fine for seeds × gauges on CPU; a GPU helps for the unit-size sweep. |

### 2.5 Evaluation

| Component | Finding | Fix |
|---|---|---|
| Metrics | NSE, MAE, RMSE, PBIAS, by split and season; annual peaks; low/high-flow MAE. | Add KGE (Gupta et al. 2009) and the FHV/FLV high- and low-flow biases (Yilmaz et al. 2008); add per-year NSE distributions. |
| Nested-gauge scoring | Sum of upstream contributions vs. the nested record; flags whether the nested record overlaps training years. At gauge 6 both nested records start in Dec 2018, inside the test years: new in space and time. | Good design. Keep it. |
| Independence of pairs | 54 pairs cover 29 distinct nested gauges; the same nested gauge appears under several parents. | Use paired tests on per-gauge differences (Wilcoxon signed-rank over parents, or over distinct nested gauges with one parent each), and bootstrap confidence intervals over years. |
| What is *not* evaluated | Internal plausibility of the per-unit runoff. | Add the two internal checks of Section 3.2. |

---

## 3. Model audit

### 3.1 Formulation

For unit $i$ with inputs $x_i(t)=[\text{dynamic}_i(t),\ \text{static}_i]$:

$$
h_i(t)=\mathrm{LSTM}_\theta\big(x_i(1{:}t)\big),\qquad
q_i(t)=\exp\!\big(f_\phi(h_i(t))\big)\ \ [\text{mm/day}],\qquad
\hat Q_g(t)=\frac{1}{86.4}\sum_{i\in U(g)}A_i\,q_i(t)\ \ [\text{m}^3/\text{s}]
$$

The loss compares $\hat Q_g$ with the observed $Q_g$ only. One shared $(\theta,\phi)$ for all units; no routing; no
exchange between units. The lumped model is the same network with $N=1$ and $A_1=\sum A_i$.

**Strengths.** Minimal; every unit's contribution is interpretable in physical units; the lumped model is an exact
special case, so the comparison is controlled; weight sharing makes the model size independent of $N$.

**Weakness 1: no transit time.** All contributions reach the gauge the same day. At daily resolution and ~1 m/s channel
velocity, water travels ~86 km/day, so this is harmless below roughly 5,000–10,000 km² and wrong for the large Krishna
gauges (Yadgir 70,000 km², Huvinhedigi 55,000 km²). `relative_travel_time` as a static lets the LSTM learn a per-unit
delay through its memory, which is a partial remedy.

**Weakness 2: the interior is not identifiable from one label.** This is the central methodological issue.

### 3.2 Identifiability: learning N series from one sum

Supervising $\sum_i A_i q_i(t)$ alone does not determine the individual $q_i(t)$. Any redistribution of runoff among
units that preserves the sum is an equally good solution. In machine learning this is *learning from aggregate
observations* (Musicant et al., 2007; Zhang et al., 2020); in hydrology it is equifinality of a distributed model.

**Evidence from gauge 6 (this week):**

| | DLSTM with statics | DLSTM without statics |
|---|---|---|
| Per-unit runoff / rain, 1981–2025 | 0.30–1.45; **10 of 23 units return more water than they receive** | 0.61–0.79; none above 1 |
| Spearman(unit yield, unit rain) | 0.82 | 1.00 |
| Catchment-total runoff / rain | 0.83 | similar |

Without statics the model collapses to one runoff coefficient (plausible, uninformative). With statics it
differentiates units, partly in physically impossible ways. The statics act as a *unit identity* that lets the optimiser
place runoff anywhere. The nested gauges still score better with statics (0.73/0.76 vs 0.70/0.72), so the learned
pattern is not random, but it is not constrained either.

**Three constraints make the interior identifiable, in increasing strength:**

1. **Mass balance per unit.** Long-term $\bar q_i \le \bar P_i$, or a storage state $S_i$ with $q_i \le S_i$ (the MC-LSTM you already prototyped does this structurally; a soft penalty is the cheaper version).
2. **Nested gauges as additional labels.** Every gauge inside the catchment adds an equation $\hat Q_{g'}=\sum_{i\in U(g')}A_iq_i$. Hold some out for validation. This is the cheapest and most informative change available: the data already exist.
3. **Regional sharing.** One model across many catchments makes the static → runoff mapping accountable to many labels at once (Section 8).

Two internal-plausibility scores should be reported for every discretized variant:

- **Runoff-ratio violation:** share of units (and of area) with $\bar q_i/\bar P_i>1$ over the training years.
- **Budyko consistency:** rank correlation between $\bar q_i/\bar P_i$ and the unit aridity $\varphi_i=\bar E_{0,i}/\bar P_i$ (should be negative).

### 3.3 Is the lumped baseline fair, and is it enough?

The lumped LSTM is the standard baseline and the comparison is controlled (same inputs, same knobs, same seed). But it
cannot separate two explanations of the DLSTM's gain: *more information* (distributed rain) versus *more structure*
(per-unit shared network). One cheap baseline closes that gap:

- **Wide-input lumped LSTM:** one LSTM, one output, but the input vector contains every unit's rain (or the spatial
  mean, standard deviation, maximum and wet-fraction of rain across units). If it matches the DLSTM at nested gauges,
  the gain is information; if not, the gain is structure. Either answer is publishable.

### 3.4 Role of static features (settles the earlier question)

- In a single-gauge **lumped** model a static is a constant, standardises to exactly 0, and carries no information. Correctly switched off.
- In the **discretized** model statics vary across units and do matter: +0.03/+0.04 NSE and a volume-bias reduction from −43/−32 % to −34/−5 % at the nested gauges. About 60 % of the nested-gauge gain comes from distributed rain alone (DLSTM-NS vs lumped: +0.054/+0.059), the rest from statics.
- Statics become essential only when training **across gauges**, where they tell the model which catchment it is in. That is the only setting in which the CAMELS-IND attributes would help a lumped LSTM.

---

## 4. Evidence to date and what it supports

| Experiment | Result | Supports |
|---|---|---|
| Gauge 6, DLSTM vs LLSTM, outlet test | NSE 0.600 vs 0.589 (0.786 vs 0.771 without the suspect Dec 2017 days) | Tied at the training gauge |
| Gauge 6, nested gauges 10 and 11 (test years, new in space and time) | NSE 0.728 / 0.760 vs 0.644 / 0.657 (lumped transfer) vs 0.529 / 0.483 (area ratio); PBIAS −34 / −5 % vs −45 / −36 % | Interior transfer gain |
| Gauge 6, statics ablation | DLSTM-NS: 0.698 / 0.716 | Gain is mostly from distributed rain, statics fix volume |
| 48 gauges, 29 Oct report | Outlet test median NSE 0.45 vs 0.41; nested 54 pairs median 0.33 vs 0.21 (transfer) vs 0.15 (area ratio); D better in 41 of 54 pairs; largest gain for nested catchments < 25 % of the parent | The pattern holds across the basin |
| 48 gauges, by record length | Gains persist for short records (11 of 16 gauges with < 10 monsoons) | Discretization helps when data are scarce |

**What this does not yet support:** any statement with a p-value or confidence interval; any statement about transfer
to new catchments; any statement that the learned interior pattern is physically right.

**Benchmark glimpse (Shimoga, CAMELS id 04050).** The published CAMELS-IND LSTM scores NSE 0.915 (1980–2005) and 0.768
(2006–2015) against CAMELS' own observations. Your DLSTM scores 0.93 (train) and 0.77 (val) on the same years. These are
not comparable yet: the CAMELS model's training period is not stated in the data description (the 2023 paper must be
read), the two observation records differ in 1991–1998, and the regional model saw other basins' data. The agreement is
encouraging, nothing more.

---

## 5. Threats to validity and required fixes

**Must fix before publishing any number**

1. **Discharge QC** (Section 2.2): rain-conditioned plausibility, repeated-value detection, a "suspect" flag; report with/without.
2. **Seeds:** ≥ 5 per model per gauge; report ensemble-mean skill and the seed spread.
3. **Scale to the gauge set:** run pyhydro for the 48 gauges with splits, so the 29 Oct results are reproduced in the new pipeline (one command per gauge; then the notebooks or a small loop).
4. **Statistics:** paired Wilcoxon on per-gauge ΔNSE; bootstrap CIs over years; medians and interquartile ranges, not means (gauge 45 has PBIAS +1,840 %).
5. **Wording:** "interior ungauged prediction", not "transferability to ungauged basins", until a regional model exists.

**Should fix for a strong paper**

6. **Wide-input lumped baseline** (Section 3.3).
7. **Unit-size sweep** (Section 9, N3): the experiment that answers your research question.
8. **One mass-balance variant** and the two internal-plausibility scores (Section 3.2).
9. **Nested gauges as labels** with held-out nested gauges (Section 3.2, constraint 2).
10. **Common temporal split** for anything cross-gauge.
11. **FHV/FLV and KGE** in the metric set.

**Nice to have**

12. Hyperparameter search per model family (hidden size, dropout, learning rate) so the baseline is not under-tuned.
13. Distributed temperature/PET from IMDAA or ERA5-Land as a sensitivity test.
14. Interpretability: contribution maps against rain and statics across seeds (do the maps agree between seeds? If not, that is the identifiability problem made visible).

---

## 6. Recommended experimental protocol

```
Gauges     : all registered Krishna gauges with a valid split (48 now), common split for regional runs
Seeds      : 5 (ensemble mean reported; per-seed spread in supplement)
Split      : chronological; per-gauge for single-gauge models, common for regional ones
QC         : pyhydro flags + rain-conditioned suspect flag; metrics with and without suspect days
Metrics    : NSE, KGE, PBIAS, FHV, FLV, per-year NSE; nested gauges in test years only
Statistics : paired Wilcoxon over gauges; 1,000-sample bootstrap CIs over years; medians + IQR
Ablations  : LLSTM | wide-input LLSTM | DLSTM-NS | DLSTM | DLSTM+MB | DLSTM+nested labels | unit-size sweep
Report     : one table per generalization type (Section 1); one figure of skill vs unit size
```

Keep every model under the same `Config`; one line per ablation. That is already how the code is organised.

---

## 7. Additional models worth applying

Ordered by value per unit of effort. Each is a change to `Config` or one small module, not a new pipeline.

| Tier | Model | What it tests | Effort | Expected outcome |
|---|---|---|---|---|
| 0 | **Wide-input lumped LSTM** (all units' rain, or rain spatial statistics, into one LSTM) | Information vs structure | Low: a `lump` variant that keeps the N rain columns | If it matches DLSTM at nested gauges, the gain is informational; if not, structural |
| 0 | **Regional lumped LSTM** with statics, trained on all gauges (the Kratzert 2019 / CAMELS-IND design) | The strongest conventional baseline; enables leave-gauge-out | Medium: multi-gauge loader, global scaling, per-gauge NSE loss | Likely beats single-gauge LLSTM at the outlet (Kratzert 2024); the question is whether it beats DLSTM at interior points |
| 0 | **Conceptual benchmark** (lumped HBV or GR4J, calibrated on the same split) | Sanity floor; reviewers expect it | Low–medium with an existing package | Usually below LSTMs on monsoon catchments; useful for low flows |
| 1 | **DLSTM + mass balance** — soft penalty on $\bar q_i>\bar P_i$, or per-unit storage with $q_i\le S_i$ (MC-LSTM, already prototyped) | Does physical consistency cost or add skill? | Low (penalty) to medium (MC-LSTM) | Removes runoff > rain; small skill change; better dry-season behaviour expected |
| 1 | **DLSTM + nested labels** (parent + k nested gauges in the loss; hold out the rest) | Identifiability; value of interior data | Low: loss over several gauges in the same forward pass | Largest improvement in interior plausibility; a key paper result |
| 1 | **Box-Cox / censored loss + volume term** (your note) | Low flows and volume bias | Low | Better PBIAS and dry-season NSE; peaks slightly worse |
| 2 | **Physics-prior routing**: one linear-reservoir or lag kernel per reach with delay from `relative_travel_time` and 1–2 learnable velocity parameters | Transit time for large catchments | Low–medium; identifiable because only 1–2 parameters | Matters only above ~5,000–10,000 km² at daily step |
| 2 | **HydroTreeNet / TreeLSTM / GNN** (built) | Learned routing and spatial exchange | Already exist | Only worth it with multiple labels or large catchments; with one label the routing and the runoff are not separately identifiable (compare Bindas et al. 2024, who found channel geometry unidentifiable even with a physical routing model) |
| 3 | **Regional DLSTM** (Section 8) | Exterior transfer | Medium | The model that can be compared with CAMELS-IND |
| 4 | **Uncertainty**: seed ensembles now; a mixture-density head later (Klotz et al. 2022) | Calibrated predictive intervals | Low / medium | Needed for operational framing, optional for the discretization paper |

Not recommended for now: Transformers or other sequence architectures. At daily rainfall–runoff resolution they have
not shown consistent gains over LSTMs, and they would add a second variable to a study whose point is discretization.

---

## 8. A single model for the whole basin

### 8.1 Why the earlier attempt likely failed

I take "HydroGraphNet" to mean your HydroTreeNet / TreeLSTM-with-routing line applied beyond one gauge (the NVIDIA
HydroGraphNet of [Taghizadeh et al. 2025](https://docs.nvidia.com/physicsnemo/26.05/physicsnemo/examples/weather/flood_modeling/hydrographnet/README.html)
is a 2-D flood-inundation surrogate trained on HEC-RAS output, a different problem). From the code and notes, the most
likely failure causes are:

1. **Per-gauge standardisation.** The HydroTreeNet README states it; a static scaled within gauge A means something different in gauge B, so shared weights cannot transfer.
2. **Too many free spatial components for the labels available.** Learned per-edge delay kernels + TreeLSTM + LSTM, supervised by one series per catchment: the routing and the runoff compensate each other.
3. **Loss in m³/s across gauges.** Large gauges dominate; small ones are ignored. Kratzert et al. (2019) normalise the squared error by each basin's training variance for exactly this reason.
4. **Per-gauge splits** leak test weather across gauges (Section 2.3).
5. **The regulated main stem.** Almatti, Narayanpur, Tungabhadra, Srisailam and Nagarjuna Sagar store a large part of a year's flow. No rainfall–runoff model fits a gauge below them without reservoir operations; CAMELS-IND itself lists 0 % flow availability at most of these dam sites.

### 8.2 Staged design (each stage is a usable model)

**Stage A: Regional DLSTM.** One shared LSTM over the units of all selected gauges; global scalers; common split;
per-gauge variance-normalised loss ($\mathrm{NSE}^*$ as in Kratzert et al. 2019):

$$
\mathcal L=\frac{1}{G}\sum_{g}\frac{\sum_{t\in\mathcal T_g}\big(\hat Q_g(t)-Q_g(t)\big)^2}{\sigma^2_{g,\text{train}}+\epsilon}
$$

Evaluate three ways: test years at each outlet; nested gauges; **leave-catchment-out** (hold out an entire upstream
tree, never a gauge whose units appear in another training catchment). This is the model that can be compared with a
regional lumped LSTM and with CAMELS-IND.

**Stage B: Multi-gauge aggregate supervision on the DAG.** Treat the whole Tungabhadra (or upper Krishna) as one unit
set and put every gauge in the loss at once: $\hat Q_g=\sum_{i\in U(g)}A_iq_i$ for all $g$. Same forward pass as today;
nested gauges become labels; held-out gauges give the honest score. This is HydroNets-style supervision
([Moshe et al. 2020](https://arxiv.org/abs/2007.00595), also tested on Indian basins) without learned routing.

**Stage C: Routing, only where needed.** Add the physics-prior kernel (Section 7, tier 2) for catchments above
~10,000 km²; keep it to 1–2 learnable parameters per basin so it stays identifiable.

**Stage D: Regulation.** First exclude gauges with `regulated_pct` above a threshold or `DOR` above ~0.3; then treat
observed reservoir releases or levels (India-WRIS) as boundary inputs at the dam's unit; only last, a learned reservoir
node with `DOR` and capacity as statics (Ouyang et al. 2021 give the lumped version of this).

### 8.3 Scale and compute

Whole Krishna at ~100 km² units ≈ 2,500 units × 16,802 days × 16 inputs × 4 bytes ≈ 2.7 GB of input tensors. The
existing chunked, stateful training handles this on a GPU; on CPU it is slow but feasible per sub-basin. Keep the
routing-free Stage A/B first: they need no new data and no new architecture.

### 8.4 Comparing with CAMELS-IND fairly

- Map CWC codes to CAMELS ids by name and area (about 30 Krishna gauges overlap; Shimoga = 04050, Narsingpur = 04038, Kurundwad = 04026, Keesara = 04022, Malkhed = 04030).
- Use one observation record for both sides after the QC of Section 2.2; the CAMELS record at 04050 is unusable in 2017–2018.
- Establish the CAMELS LSTM's training period from Mangukiya et al. (2023); their predictions in their own training years are in-sample.
- The honest benchmark is to **retrain** a regional lumped LSTM yourself (NeuralHydrology, CAMELS-IND forcings and attributes) under the same split, rather than to score the distributed prediction file.
- Note what CAMELS-IND cannot do: the nested gauges 10 and 11 have 0.01 % availability in CAMELS-IND (records start in Dec 2018), so interior validation with recent CWC data is itself a contribution of this work.

---

## 9. Novelty

### 9.1 What already exists

| Work | What it did | Relation to this project |
|---|---|---|
| Kratzert et al. 2018, 2019 | LSTM rainfall–runoff; regional training with statics; PUB with LSTMs | The baseline design; the statics logic |
| [Kratzert et al. 2024](https://hess.copernicus.org/articles/28/4187/2024/) | "Never train an LSTM on a single basin" | The objection your design must answer: a single-gauge DLSTM is a regional model over pseudo-basins |
| [Moshe et al. 2020, HydroNets](https://arxiv.org/abs/2007.00595) | Tree-structured networks following river topology, multi-gauge supervision, Indian basins | Closest precedent for the DAG idea; they had many labels |
| [Jiang et al. 2020](https://www.peeref.com/works/20563051); Wang et al. 2024 (WRR) | Physics-encoded, then distributed, deep learning hydrology | Precedent for distributed DL with conservation |
| Hoedt et al. 2021, MC-LSTM | Mass-conserving LSTM | The structural mass-balance option |
| Feng et al. 2022; Shen et al. 2023 | Differentiable process-based models | The hybrid alternative to a pure LSTM per unit |
| [Bindas et al. 2024](https://pure.psu.edu/en/publications/improving-river-routing-using-a-differentiable-muskingum-cunge-mo/) | Differentiable routing trained on downstream hydrographs, evaluated at untrained inner gauges | Same evaluation idea as your nested gauges; shows identifiability limits of learned routing |
| Sun et al. 2021 | GNNs over CAMELS catchments | Graph learning across catchments, not within |
| Mangukiya et al. 2023; CAMELS-IND 2025 | Regional LSTM for India; the dataset | The benchmark and the attribute source |

### 9.2 What is novel now (as the work stands)

- A **controlled lumped-vs-discretized comparison** with the lumped model as an exact special case, across ~48 monsoon gauges, with **interior validation at gauges never used as labels**, including post-2018 CWC gauges absent from CAMELS-IND.
- A reproducible **DEM-to-feature-database pipeline** (pyhydro) with a travel-time static and Pfafstetter units at arbitrary level.
- The empirical finding that **distributed rainfall alone explains most of the interior gain** and statics correct volume.

Honest assessment: incremental relative to HydroNets and Bindas et al., but publishable in a hydrology journal if done
with seeds, statistics and the baselines of Section 7.

### 9.3 Where stronger novelty is within reach

**N1. Optimal discretization as a function of forcing resolution and gauge density.** Sweep the unit size (Pfafstetter
levels or area targets: 1, 3, 9, 27, 81 units per catchment) and plot skill at the outlet and at nested gauges against
$N$. Hypothesis: gains saturate once units are smaller than the forcing cell unless statics add information; the optimum
shifts with catchment size and rainfall heterogeneity. This answers your research question directly, needs no new model,
and nobody has published it for monsoon catchments at this resolution.

**N2. Identifiability of per-unit runoff under aggregate supervision.** Show the problem (runoff > rain; seed-to-seed
disagreement of contribution maps), then show which constraint fixes it and at what cost: mass balance, nested labels,
regional sharing. An ML contribution with a clear hydrological message.

**N3. Discretization as regional training in disguise.** Test the claim that a single-gauge DLSTM recovers part of the
regional-training benefit of Kratzert et al. (2024): compare single-gauge LLSTM, single-gauge DLSTM, regional LLSTM and
regional DLSTM on the same gauges. Whichever way it comes out, it is a result people will cite.

**N4. Internal-plausibility metrics for distributed deep learning.** Report runoff-ratio violation and Budyko consistency
alongside NSE. Cheap, and it addresses the recurring criticism that distributed DL models get the right answer for the
wrong internal reasons.

### 9.4 Three paper framings

| Paper | Core question | Needs |
|---|---|---|
| **P1** (HESS / J. Hydrol.) | Does discretizing a catchment help an LSTM generalize, and what is the optimal unit size? | Sections 5–6 protocol + N1 + wide-input baseline |
| **P2** (WRR / ML-for-science venue) | Learning sub-catchment runoff from gauge-aggregate labels: identifiability and constraints | N2 + mass balance + nested labels |
| **P3** (later) | A basin-scale discretized model for the Krishna, with routing and regulation, benchmarked against CAMELS-IND | Section 8 stages A–D |

P1 is the fastest path and is the one that fits "simple pipeline, strong evidence".

---

## 10. Roadmap

1. QC rule and suspect flag in pyhydro; rerun gauge 6; re-score. *(days)*
2. Run pyhydro for the 48 gauges; 5 seeds × {LLSTM, wide-input LLSTM, DLSTM-NS, DLSTM}; statistics. *(1–2 weeks of compute, little code)*
3. Unit-size sweep on 10–15 gauges spanning area and rainfall heterogeneity. *(1 week)*
4. DLSTM + nested labels and DLSTM + mass-balance penalty; internal-plausibility scores. *(1 week)*
5. Write P1. Then Stage A regional DLSTM and the CAMELS-IND benchmark for P3.

---

## References

- Bindas, T., Tsai, W.-P., Liu, J., et al. (2024). Improving river routing using a differentiable Muskingum–Cunge model and physics-informed machine learning. *Water Resources Research* 60, e2023WR035337. doi:10.1029/2023WR035337
- Feng, D., Liu, J., Lawson, K., Shen, C. (2022). Differentiable, learnable, regionalized process-based models with multiphysical outputs can approach state-of-the-art hydrologic prediction accuracy. *Water Resources Research* 58, e2022WR032404.
- Gupta, H.V., Kling, H., Yilmaz, K.K., Martinez, G.F. (2009). Decomposition of the mean squared error and NSE performance criteria. *Journal of Hydrology* 377, 80–91.
- Hoedt, P.-J., Kratzert, F., Klotz, D., et al. (2021). MC-LSTM: Mass-conserving LSTM. *ICML*, PMLR 139.
- Jiang, S., Zheng, Y., Solomatine, D. (2020). Improving AI system awareness of geoscience knowledge: symbiotic integration of physical approaches and deep learning. *Geophysical Research Letters* 47, e2020GL088229.
- Klotz, D., Kratzert, F., Gauch, M., et al. (2022). Uncertainty estimation with deep learning for rainfall–runoff modeling. *HESS* 26, 1673–1693.
- Kratzert, F., Klotz, D., Brenner, C., Schulz, K., Herrnegger, M. (2018). Rainfall–runoff modelling using LSTM networks. *HESS* 22, 6005–6022.
- Kratzert, F., Klotz, D., Shalev, G., et al. (2019). Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets. *HESS* 23, 5089–5110.
- Kratzert, F., Klotz, D., Herrnegger, M., et al. (2019). Toward improved predictions in ungauged basins: exploiting the power of machine learning. *Water Resources Research* 55, 11344–11354.
- Kratzert, F., Gauch, M., Klotz, D., Nearing, G. (2024). HESS Opinions: Never train a Long Short-Term Memory (LSTM) network on a single basin. *HESS* 28, 4187–4201. doi:10.5194/hess-28-4187-2024
- Mangukiya, N.K., Sharma, A., Shen, C. (2023). How to enhance hydrological predictions in hydrologically distinct watersheds of the Indian subcontinent? *Hydrological Processes* 37(7), e14936. doi:10.1002/hyp.14936
- Mangukiya, N.K., Kumar, K.B., Dey, P., et al. (2025). CAMELS-IND. *ESSD* 17, 461–483. doi:10.5194/essd-17-461-2025
- Moshe, Z., Metzger, A., Elidan, G., Kratzert, F., Nevo, S., El-Yaniv, R. (2020). HydroNets: leveraging river structure for hydrologic modeling. *ICLR 2020 Workshop on AI for Earth Sciences*. arXiv:2007.00595
- Musicant, D.R., Christensen, J.M., Olson, J.F. (2007). Supervised learning by training on aggregate outputs. *IEEE ICDM*.
- Nearing, G.S., Kratzert, F., Sampson, A.K., et al. (2021). What role does hydrological science play in the age of machine learning? *Water Resources Research* 57, e2020WR028091.
- Ouyang, W., Lawson, K., Feng, D., et al. (2021). Continental-scale streamflow modeling of basins with reservoirs: towards a coherent deep-learning-based strategy. *Journal of Hydrology* 599, 126455.
- Shen, C., Appling, A.P., Gentine, P., et al. (2023). Differentiable modelling to unify machine learning and physical models for geosciences. *Nature Reviews Earth & Environment* 4, 552–567.
- Sun, A.Y., Jiang, P., Mudunuru, M.K., Chen, X. (2021). Explore spatio-temporal learning of large sample hydrology using graph neural networks. *Water Resources Research* 57, e2021WR030394.
- Taghizadeh, M., et al. (2025). Interpretable physics-informed graph neural networks for flood forecasting (HydroGraphNet). *Computer-Aided Civil and Infrastructure Engineering*. doi:10.1111/mice.13484
- Wang, C., Jiang, S., Zheng, Y., et al. (2024). Distributed hydrological modeling with physics-encoded deep learning: a general framework and its application in the Amazon. *Water Resources Research*.
- Yilmaz, K.K., Gupta, H.V., Wagener, T. (2008). A process-based diagnostic approach to model evaluation. *Water Resources Research* 44, W09417.
- Zhang, Y., Charoenphakdee, N., Wu, Z., Sugiyama, M. (2020). Learning from aggregate observations. *NeurIPS 33*.
