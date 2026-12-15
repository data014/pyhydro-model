# LSTM variants for the Krishna experiments: EA-LSTM, MC-LSTM, Tree-LSTM

**Question.** Are EA-LSTM, MC-LSTM and Tree-LSTM worth comparing against the current Local-LLSTM, Local-DLSTM,
Regional-LLSTM and Regional-Finetuned models? How should each one be set up? Is there a more effective model for this
setting?

**Short answer.**

- **All three are worth running, but each one only makes sense in one setting.** Each model changes one part of the
  LSTM, and that part does nothing in the wrong setting.

  | Model | What it changes | Where it can help | Where it does nothing |
  |---|---|---|---|
  | **EA-LSTM** | catchment attributes set the input gate | **regional** model with statics | local LLSTM: the statics are the same on every day |
  | **MC-LSTM** | water is conserved: no runoff without rain | **local LLSTM and DLSTM**, and the volume bias | gauges where IMD rain is less than the observed flow (see §3.4) |
  | **Tree-LSTM** | upstream states are combined along the river tree | **several nested gauges trained together** | one gauge with one label: the internal nodes are not identifiable |

- **Run them in this order: EA-LSTM, then MC-LSTM, then Tree-LSTM.** EA-LSTM fixes the main weakness found so far:
  the regional model can't tell gauges apart. MC-LSTM goes after the +20 % test volume bias. Tree-LSTM costs the most
  and only pays off with nested labels.
- **EA-LSTM needs a control run.** Run a regional LSTM with the same statics simply added to the inputs. Kratzert et
  al. (2019) found that plain LSTM slightly *more* accurate than EA-LSTM. EA-LSTM's advantage is that its catchment
  embedding can be interpreted, not that it scores higher. Without this control, an EA-LSTM gain can't be separated
  from the gain of simply adding statics.
- **More effective than any of the three:** a regional model with statics, trained on more basins, with regulation
  attributes or reservoir data. 14 of the 30 gauges have dam storage above half a year's flow (DOR > 0.5). No
  architecture can recover reservoir operations from rainfall. §5 covers this, and the differentiable-hybrid
  alternative (δHBV) to MC-LSTM.

The figures in this note are taken from the original papers (sources under each figure). The data each model
needs, and whether GLEAM4 is usable, are in [datasets_for_variants.md](datasets_for_variants.md). Everything is compiled,
with plots, in [lstm_models.html](lstm_models.html).

---

## 1. Where the current results point

These numbers decide what each variant can fix. They come from
[3_models_results_analysis.md](results/3_models_results_analysis.md) and
[per_gauge_comparison.csv](results/tables/per_gauge_comparison.csv).

| Finding | Number | Which variant addresses it |
|---|---|---|
| The regional model is worse than local models | median test NSE 0.45 regional vs 0.48 local LLSTM vs 0.51 local DLSTM; regional worse on 24 of 30 gauges | **EA-LSTM** (and statics in general): the regional model has no way to tell gauges apart |
| Local models over-predict the test decade | median test PBIAS +21.5 % (LLSTM), over-prediction at 25 of 30 gauges | **MC-LSTM** limits volume, but cannot fix abstractions it has no data on |
| Regulation dominates the errors | DOR > 0.5 at 14 of 30 gauges, about −0.3 NSE against wet, lightly regulated gauges. Dry gauges without dams also score low (median 0.38 without any dam) | **none of the three**: needs regulation statics or reservoir inputs (§5) |
| DLSTM beats LLSTM only slightly | +0.02 median NSE, p = 0.052 | **Tree-LSTM** is the next step up from DLSTM's plain sum, but only with more labels |
| Some gauges have more flow than rain | runoff ratio 1.21 (Samdoli), 1.09 (Warunji), 1.05 (Terwad), complete water years 1985–2005 | a **trap for MC-LSTM** (§3.4) |

---

## 2. EA-LSTM (Entity-Aware LSTM)

Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., Nearing, G. (2019). Towards learning universal,
regional, and local hydrological behaviors via machine learning applied to large-sample datasets. *HESS* 23,
5089–5110. https://doi.org/10.5194/hess-23-5089-2019

### 2.1 Architecture

![LSTM vs EA-LSTM](figures/lstm_variants/ealstm_vs_lstm_kratzert2019.png)

*Figure: Kratzert et al. (2019), Fig. 1, CC BY 4.0. (a) standard LSTM; (b) EA-LSTM, where the input gate (blue) reads
only the static features x^s.*

EA-LSTM splits the inputs into two groups:

- **dynamic inputs** x^d[t]: prcp, tmax, tmin, pet, which change every day;
- **static inputs** x^s: catchment attributes, the same on every day.

Only the input gate changes:

```
i    = σ(W_i · x^s + b_i)                            computed once per catchment, constant over time
f[t] = σ(W_f · x^d[t] + U_f · h[t-1] + b_f)          as in a standard LSTM
g[t] = tanh(W_g · x^d[t] + U_g · h[t-1] + b_g)
o[t] = σ(W_o · x^d[t] + U_o · h[t-1] + b_o)
c[t] = f[t] ⊙ c[t-1] + i ⊙ g[t]
h[t] = o[t] ⊙ tanh(c[t])
```

**What this means in hydrology.** The vector `i` is a learned **catchment embedding**. It decides which memory cells
a catchment uses: for example, cells that store slow groundwater are switched on for a high-baseflow, deep-soil
catchment and off for a flashy rocky one. The dynamics (f, g, o) are shared by all catchments. Catchments with
similar `i` should behave alike, so `i` can be clustered and compared with attributes (the paper's main
interpretability result).

### 2.2 How it fits this repository

| Setting | Meaningful? | Why |
|---|---|---|
| Local LLSTM | **No** | One gauge has one static vector. `i` is then a learned constant, the same as an input-gate bias. A local EA-LSTM is a standard LSTM with a fixed input gate, which is **weaker**, not stronger |
| Local DLSTM | Partly | The statics differ between mini-catchments, so each mini gets its own input gate. But the model is still trained on one gauge label, so per-mini behaviour is poorly constrained (see `research_review.md` §3) |
| **Regional LLSTM** | **Yes, the intended use** | 30 gauges, 30 static vectors: the gate learns how catchments differ |
| Regional-Finetuned (LoRA) | Yes, later | With EA-LSTM as the base model, `W_i` is a natural target for a per-gauge adapter: "re-embed this gauge" |

### 2.3 Recommended setup

| Item | Value | Reason |
|---|---|---|
| Base | the regional run `regional_llstm_h256b256` | Same periods, NSE\* loss, 30 gauges, 5 seeds |
| Statics | a **small** set, 10–15: area, mean slope, elevation, aridity, p_mean, pet_mean, sand/clay, available water, forest and cropland share, permeability, **DOR, n_dams or total storage** | With only 30 catchments a large static set overfits: the gate can memorise 30 identities. Regulation attributes are the most important ones here |
| Statics scaling | global (over all gauges), never per gauge | A per-gauge scaled static is meaningless across gauges (the HydroTreeNet failure noted in `research_review.md` §8.1) |
| Do **not** use | `hydro` attributes (q_mean, runoff_ratio, bfi …) | They are computed from the observed flow, including the test years: target leakage |
| Control runs | (a) regional LLSTM, no statics (exists); (b) **regional LSTM + statics concatenated to the inputs** (run once on an older setup, median test NSE 0.34 → 0.41, better at 26 of 30 gauges: [regional_statics.md](presentation/regional_statics.md); repeat it on the current setup); (c) EA-LSTM | (b) vs (a) = value of statics; (c) vs (b) = value of the EA gating |
| Extra test | leave-gauge-out (train on 29, predict the 30th) | The real advantage of an entity-aware model is ungauged prediction. With 30 gauges this is 30 folds, or use 5 folds of 6 |
| Implementation | done, not trained yet: `src/model/ealstm.py`, settings in `configs/ealstm_kratzert.yaml`. Lumped: `python -m model.ea-lstm-lumped --basin 04 --variant ealstm`. Discretized: `python -m model.ea-lstm-discretized --basin 04 --variant ealstm` | It is an `nn.LSTM` with some weights fixed at 0, which gives exactly the EA-LSTM equations and can still use cuDNN. Kratzert's setup (270 days, dropout 0.4, his initialisation, linear output, 8 seeds, 16 attributes; 17 with travel time when discretized) with his three models, `--variant ealstm \| concat \| none`; `concat` is control (b) |

**Expected outcome.** (b) should beat (a) clearly, because statics address the main weakness of the regional model.
(c) is likely to be within seed noise of (b), as in the paper. EA-LSTM is worth reporting for its embedding (a map or
cluster plot of `i` over the 30 gauges, coloured by DOR and aridity), not for a large NSE gain.

---

## 3. MC-LSTM (Mass-Conserving LSTM)

Hoedt, P.-J., Kratzert, F., Klotz, D., Halmich, C., Holzleitner, M., Nearing, G., Hochreiter, S., Klambauer, G.
(2021). MC-LSTM: Mass-conserving LSTM. *ICML*, PMLR 139, 4275–4286. https://arxiv.org/abs/2101.05186

### 3.1 Architecture

![MC-LSTM cell](figures/lstm_variants/mclstm_cell_hoedt2021.png)

*Figure: Hoedt et al. (2021), Fig. 1 (from the arXiv source). x is the mass input (rain), a the auxiliary inputs, c
the cell states (stored water), R the redistribution matrix, i and o the input and output gates.*

The inputs are split by their role in the water balance, not by whether they change over time:

- **mass input** x[t]: **precipitation only** (mm/day). It is the only thing that adds water;
- **auxiliary inputs** a[t]: tmax, tmin, pet and the statics. They only steer the gates.

```
i[t]   = softmax( W_i a[t] + U_i ĉ[t-1] + b_i )        how today's rain is split over the cells; sums to 1
R[t]   = softmax_columns( ... )                       moves water between cells; every column sums to 1
o[t]   = σ( W_o a[t] + U_o ĉ[t-1] + b_o )               share of each cell that leaves today
m[t]   = R[t] · c[t-1] + i[t] · x[t]                  total water after redistribution and new rain
h[t]   = o[t] ⊙ m[t]                                  water leaving each cell today (outflow)
c[t]   = (1 − o[t]) ⊙ m[t]                            water kept in storage
ĉ = c / ||c||₁ (normalised storage, so the gates see the distribution of water, not its amount)
```

Since the softmax sums to 1 and `h + c = m`, **water in = water out + change in storage**, exactly, at every step.
Every cell works like a bucket. For streamflow, one cell (or a few) is set aside as a **"trash" cell** for
evapotranspiration and other losses. The predicted flow is the sum of the outflow of the other cells:

```
q[t] (mm/day) = Σ_{k ≠ trash} h_k[t]          Q[t] (m³/s) = q[t] · A / 86.4
```

There is no `exp`/linear head. The output is water itself, already in mm/day.

### 3.2 What the paper found

On 447 CAMELS-US basins (regional, with 27 statics as auxiliary inputs), 10-member ensembles:

| | median NSE | peak-flow bias FHV (%) | low-flow bias FLV (%) |
|---|---|---|---|
| MC-LSTM | 0.744 | **−14.7** (best of all models, p = 0.025) | −24.7 |
| LSTM | **0.763** | −15.7 | 36.3 |
| best conceptual (HBV, basin-calibrated) | 0.676 | −18.5 | 18.3 |

So: **slightly lower NSE than an LSTM, better peaks, and different low-flow errors**. Frame et al. (2023,
*Hydrological Processes*, "On strictly enforced mass conservation constraints for modelling the rainfall–runoff
process") tested the reason usually given, that a model which must conserve mass cannot correct volume errors in the
forcing. Strict closure did lower skill, but it explains only a small part of the gap between deep learning and
conceptual models.

### 3.3 How it fits this repository

| Setting | Meaningful? | Notes |
|---|---|---|
| **Local LLSTM** | **Yes** | Rain in mm/day over the catchment; output in mm/day, converted with A / 86.4 (the regional path already does this) |
| **Local DLSTM** | **Yes, the most interesting case** | One MC-LSTM per mini-catchment: each mini can return at most what fell on it plus its storage. This is the structural fix for the identifiability problem in `research_review.md` §3 (minis that make "runoff > rain") |
| Regional | Yes | As in the paper; add statics to the auxiliary inputs |

### 3.4 The trap in this data: runoff ratios above 1

| Gauge | Runoff ratio Q/P | DOR | Local LLSTM test NSE |
|---|---|---|---|
| Samdoli | **1.21** | 0.00 | 0.80 |
| Terwad | **1.05** | 0.11 | 0.80 |
| Warunji | **1.09** | 0.93 | 0.76 |
| Shimoga | 0.88 | 0.01 | 0.79 |

(Complete water years, June 1985 – May 2005.) The first three gauges have **more measured flow than IMD rainfall**, and
Shimoga leaves little water for evaporation. The 0.25° IMD grid misses part of the
orographic rain. An MC-LSTM fed raw IMD rain **cannot** reach these
volumes, so it will fail on the gauges where every other model does best. Choose one of three fixes and state which:

1. **Learnable rain multiplier** (recommended): x'[t] = α · prcp[t], with α = softplus(β) and β learned. Use one
   scalar per gauge locally, or α = f(statics) regionally. This is the standard precipitation correction of
   conceptual models (HBV's PCORR). It keeps conservation with respect to the corrected rain.
2. Report the gauges with runoff ratio > 0.9 separately and do not count them in the MC-LSTM comparison.
3. Add a second mass input for unknown inflow (a constant-rate source cell). This is harder to interpret.

### 3.5 Recommended setup

| Item | Value |
|---|---|
| Mass input | prcp (mm/day, **not standardised**, since scaling would break the mass balance), times α |
| Auxiliary | tmax, tmin, pet (standardised as now); statics in the regional variant |
| Cells | 64 to start (R is cells × cells per step, so the cost grows with cells²); compare 128 |
| Trash cell | 1; its outflow is the model's ET + losses. Compare its long-term sum with PET as a plausibility check |
| Initial state | c = 0; the 365-day window acts as warm-up. Check slow storage on the dry, high-BFI gauges: one year may be too short. If so, use a stateful or longer warm-up |
| Output-gate bias | initialise negative (e.g. −3) so water is stored by default, the same idea as the forget bias of 5 |
| Loss, periods, seeds | unchanged (NSE, same split, 5 seeds), so the only change is the cell |
| Implementation | port `MCLSTM` from NeuralHydrology (`neuralhydrology/modelzoo/mclstm.py`) |

**What to report besides NSE:** PBIAS (does conservation reduce the +20 % over-prediction?), high-flow MAE (does the
paper's peak advantage hold?), and for the DLSTM variant, the share of minis whose long-term q exceeds their rain.
That share should be 0 by construction; compare it with the plain DLSTM.

---

## 4. Tree-LSTM

Tai, K. S., Socher, R., Manning, C. D. (2015). Improved semantic representations from tree-structured Long
Short-Term Memory networks. *ACL*. https://arxiv.org/abs/1503.00075

### 4.1 Architecture

![chain vs tree LSTM](figures/lstm_variants/treelstm_chain_vs_tree_tai2015.png)

*Figure: Tai et al. (2015), Fig. 1, compiled from the TikZ code in the arXiv source. Top: a chain LSTM (the normal
time recursion). Bottom: a tree-structured LSTM, where each node reads the states of any number of children.*

![Tree-LSTM unit](figures/lstm_variants/treelstm_unit_tai2015.png)

*Figure: Tai et al. (2015), Fig. 2. A node with two children (2 and 3). Each child gets its own forget gate f₂, f₃.*

**Child-Sum Tree-LSTM**, node j with children C(j):

```
h̃_j  = Σ_{k∈C(j)} h_k
i_j  = σ(W_i x_j + U_i h̃_j + b_i)
f_jk = σ(W_f x_j + U_f h_k + b_f)              one forget gate per child k
o_j  = σ(W_o x_j + U_o h̃_j + b_o)
u_j  = tanh(W_u x_j + U_u h̃_j + b_u)
c_j  = i_j ⊙ u_j + Σ_k f_jk ⊙ c_k
h_j  = o_j ⊙ tanh(c_j)
```

The model was built for sentence parse trees. In hydrology the tree is the **river network**: a mini-catchment is a
node, its children are the minis upstream of it (`down_mini_id` in `topo`), and the root is the gauge. The per-child
forget gate means "how much of this tributary's signal reaches the confluence".

### 4.2 The hydrological form: LSTM in time, Tree-LSTM in space

A Tree-LSTM alone has no time axis. The usual design, of which HydroNets is the closest published example, has two
stages:

```
for each mini j:   e_j[t] = LSTM_time( forcing_j[t-364 .. t], statics_j )     ← the DLSTM encoder you already have
on the river tree: h_j[t] = TreeLSTM( e_j[t], {h_k[t] : k upstream of j} )    ← new: replaces DLSTM's plain sum
at each gauge g:   Q_g[t] = head( h_root(g)[t] )
```

![HydroNets architecture](figures/lstm_variants/hydronets_architecture_moshe2020.png)
![HydroNets river graph](figures/lstm_variants/hydronets_river_graph_moshe2020.png)

*Figures: Moshe, Z., Metzger, A., Elidan, G., Kratzert, F., Nevo, S., El-Yaniv, R. (2020). HydroNets: Leveraging
river structure for hydrologic modeling. ICLR workshop, https://arxiv.org/abs/2007.00595 (from the arXiv source).
Top: each node combines its own inputs with the states of its upstream nodes. Bottom: the gauge tree in the Brahmaputra
basin. Their tests were on Indian basins (Ganga, Brahmaputra), but with linear sub-models, forecasting water levels from
past levels, against a linear baseline. They do not show that a Tree-LSTM beats a DLSTM for discharge.*

**Your DLSTM is a special case:** it replaces the Tree-LSTM step with `Q_g = Σ_i q_i · A_i / 86.4`. That is a fixed
sum, with no learned interaction and no delay. A Tree-LSTM tests whether a **learned** combination along the river
adds skill.

### 4.3 When it can work

| Condition | Why it matters |
|---|---|
| **Several nested gauges in the loss** (multi-gauge supervision) | With one label at the root, the tree's inner nodes and the per-mini LSTM can compensate each other. Many weightings give the same outlet flow, so neither is identifiable. `research_review.md` §8.1 lists this as the probable reason the earlier HydroTreeNet attempt failed. Labels at inner nodes pin it down |
| Large catchments (> ~10,000 km²) | At a daily step, travel times under a day don't need learned routing. In Krishna only the large main-stem gauges qualify, and they are also the most regulated |
| A held-out inner gauge for scoring | The honest test: train on some nested gauges, score at an inner gauge that was never a label |

A candidate tree in Krishna is the upper Krishna, checked with `upstream_mini_ids` in `gauges.csv`: Koyna → Warunji →
Arjunwad ← Samdoli, then Arjunwad and Terwad → Kurundwad → Huvinhedigi. All but Koyna are among the best-modelled gauges
up to Kurundwad. Koyna and Warunji are regulated (DOR 2.23 and 0.93).

### 4.4 Recommended setup

| Item | Value |
|---|---|
| Stage 1 | **DLSTM with nested labels and the plain sum.** This is the right baseline. If it already fixes the inner gauges, a Tree-LSTM is not needed |
| Stage 2 | Child-Sum Tree-LSTM over the minis of that tree, on top of the shared temporal LSTM; output at every gauge node |
| Loss | NSE\* summed over all labelled gauges in the tree |
| Lag | to allow delays longer than a day, give each child the last k days of `h_k` (k = 1–3), not only day t |
| Cost | the tree is processed level by level (leaves to root) for each target day. The depth of a 150-mini tree is the number of sequential steps, which is slow. Process all nodes at the same depth as one batch |
| Mass-conserving alternative | swap the Tree-LSTM for a routing kernel with 1–2 parameters per reach (`research_review.md` §7, tier 2). It is identifiable and much cheaper |

---

## 5. Is there a more effective model for this scenario?

Ranked by expected gain for this data. The first two are not new cells but they matter most.

| Rank | Model | Why it should help here | Effort |
|---|---|---|---|
| 1 | **Regional LSTM + statics (incl. DOR, storage), on more basins**: Krishna + Cauvery + Subernarekha, or the CAMELS-IND catchments | The regional model's gap comes from not being able to tell gauges apart, and from having only 30 gauges. Kratzert et al. (2024, *HESS* 28, 4187, "Never train a Long Short-Term Memory (LSTM) network on a single basin") show regional models with statics beat single-basin ones once the sample is large. This is also the control EA-LSTM needs | Low–medium: the regional loader exists |
| 2 | **Reservoir information**: storage or release data from India-WRIS as dynamic inputs at the dam mini, or at least DOR/storage as statics. Also stratify every result by DOR | Gauges with DOR > 0.5 score about 0.3 NSE lower than wet, lightly regulated ones. No cell type can infer dam operations from rainfall | Medium (data) |
| 3 | **EA-LSTM** (§2) | Interpretable catchment embedding; ungauged-basin test | Low |
| 4 | **MC-LSTM** (§3), or a **differentiable hybrid (δHBV)**: an LSTM predicts the parameters of HBV for each catchment and day (Feng, Liu, Lawson, Shen 2022, *WRR* 58, e2022WR032404) | Both conserve mass. δHBV also has named states (soil water, groundwater). It uses the rain as given, so it needs the same rain multiplier as MC-LSTM (§3.4). Accuracy is close to an LSTM's (median NSE 0.715 against 0.72 on 671 US basins) | MC-LSTM: medium. δHBV: medium–high |
| 5 | **Tree-LSTM / HydroNets** (§4) with nested labels | Only for inner-point prediction and large catchments | High |
| — | Transformers, TCNs, Mamba/xLSTM | Published daily rainfall–runoff comparisons have not shown consistent gains over LSTM, and they would add a second variable to the study | Not recommended now |

If one model has to be added beyond your three, add **δHBV as the physics-based counterpart of MC-LSTM**. It is
the model reviewers in hydrology will ask about, and it gives the volume and low-flow behaviour the current LSTMs
lack.

---

## 6. How to make the comparison fair

Keep the design of `experiments.md` and change **one thing per run**:

| Kept fixed | Value |
|---|---|
| Periods | train 1985-06-01 – 1995-05-31, test 1995-06-01 – 2005-05-31 |
| Gauges | the same 30 Krishna gauges |
| Seeds | 5 per model; report the ensemble mean and the per-seed spread |
| Window, epochs, optimiser, schedule | as the current runs (365 days, 30 epochs, Adam, lr steps at 11 and 26) |
| Inputs | **identical dynamic inputs across all models** (fix the PET difference between local and regional first) |
| Size | similar parameter counts. Report them: MC-LSTM's R matrix grows with cells², EA-LSTM is about the same size as an LSTM |

| Report | Why |
|---|---|
| NSE, KGE, PBIAS, high- and low-flow MAE | MC-LSTM's claimed advantage is on peaks and volume, not NSE |
| Paired Wilcoxon test per pair of models | as in `3_models_results_analysis.md` |
| Everything split by DOR class and aridity | So a gain on wet natural gauges isn't hidden by the regulated ones, and the reverse |
| Leave-gauge-out NSE (regional models only) | The test that separates entity-aware models from a plain LSTM |

### Suggested run list

| Run | Model | Setting | Answers |
|---|---|---|---|
| R1 | Regional LSTM + statics (concat), repeated on the current setup | regional | value of statics (vs existing Regional-LLSTM) |
| R2 | Regional EA-LSTM | regional | value of EA gating (vs R1) |
| R3 | R2 + LoRA on `W_i` per gauge | regional → fine-tuned | does re-embedding a gauge beat the current gate-wise LoRA? |
| M1 | MC-LSTM | local LLSTM | conservation vs Local-LLSTM; PBIAS, peaks |
| M2 | MC-LSTM per mini | local DLSTM | conservation vs Local-DLSTM; plausibility of mini runoff |
| M3 | Regional MC-LSTM + statics | regional | vs R1 |
| T1 | DLSTM, nested labels, plain sum | one nested tree | value of inner labels |
| T2 | Tree-LSTM, nested labels | same tree | value of learned aggregation (vs T1) |

---

## References

- Feng, D., Liu, J., Lawson, K., Shen, C. (2022). Differentiable, learnable, regionalized process-based models with
  multiphysical outputs can approach state-of-the-art hydrologic prediction accuracy. *Water Resources Research* 58,
  e2022WR032404.
- Frame, J. M., Kratzert, F., Gupta, H. V., Ullrich, P., Nearing, G. S. (2023). On strictly enforced mass
  conservation constraints for modelling the rainfall–runoff process. *Hydrological Processes* 37, e14847.
- Hoedt, P.-J., et al. (2021). MC-LSTM: Mass-conserving LSTM. *ICML*, PMLR 139. https://arxiv.org/abs/2101.05186
- Kratzert, F., et al. (2019). Towards learning universal, regional, and local hydrological behaviors via machine
  learning applied to large-sample datasets. *HESS* 23, 5089–5110.
- Kratzert, F., Gauch, M., Klotz, D., Nearing, G. (2024). HESS Opinions: Never train a Long Short-Term Memory (LSTM)
  network on a single basin. *HESS* 28, 4187–4201.
- Moshe, Z., et al. (2020). HydroNets: Leveraging river structure for hydrologic modeling. https://arxiv.org/abs/2007.00595
- Tai, K. S., Socher, R., Manning, C. D. (2015). Improved semantic representations from tree-structured Long
  Short-Term Memory networks. *ACL*. https://arxiv.org/abs/1503.00075
- NeuralHydrology (reference implementations of EA-LSTM and MC-LSTM): https://github.com/neuralhydrology/neuralhydrology
