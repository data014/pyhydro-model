# Experiments

A literature study of the experimental design of Kratzert et al. (2018), *Rainfall–runoff modelling using Long
Short-Term Memory (LSTM) networks*, HESS 22, 6005–6022 (Sect. 2.5), and a set of experiments for this repository
modelled on it.

- Part A explains the paper's design in plain terms: what they did, why, and what each experiment can tell you.
- Part B maps the paper onto this repository (`src/model/`, `basin_runner.py`).
- Part C is the experiment plan for this work.

---

## Part A. The paper's design, in simple terms

### A.1 What they hold fixed, and why

| choice | what they did | why | what it means for the results |
|---|---|---|---|
| Architecture | 2 LSTM layers, 20 units each, 10 % dropout between layers | Found by hand on a few Austrian catchments, then frozen | Every difference between experiments comes from the **training strategy and the data**, not the model. The model is good enough, not optimal |
| Input window | 365 days of forcing → next day's discharge | One full annual cycle, so snow build-up and melt are inside the window | The LSTM has to learn seasonality and storage from the forcing history alone |
| Periods | The 15-year calibration and later validation periods of Newman et al. (2015) | So the LSTM can be compared directly with the calibrated SAC-SMA + Snow-17 benchmark on the same years | Comparability wins over the standard ML recipe |
| No train/val/test triple | They did **not** carve a validation set out of the 15 years for the final models | Splitting 15 years shortens the training data, or the model overfits a very short validation set | They needed another way to stop overfitting: a **fixed epoch count**, chosen once in a preliminary experiment |
| One seed, no ensemble | One training run per model | Picking the best of several seeds would be extra tuning the benchmark did not get | Results are honest but noisy. The authors note that small LSTMs are sensitive to weight initialisation |

The stated goal is **not** the best model per catchment. It is the *average* behaviour of an LSTM over many
catchments (241). That is why they report distributions over basins, not single hydrographs.

### A.2 The trick for choosing epochs without a validation set

This is the core idea and the one most worth copying.

1. **Preliminary run.** Split the 15 calibration years into 14 years (train) + the last year (validation).
2. Train every catchment for 200 epochs. After every epoch, compute NSE on the held-out year.
3. For each epoch, **average NSE over all catchments**. Find the epoch where that average peaks (50 for Experiment 1).
4. **Final run.** Retrain from scratch on all 15 years for exactly that many epochs. Keep the last epoch.

Why this works: one year of validation is far too noisy to choose an epoch for **one** catchment, but averaged over
241 catchments the noise cancels. You get one global, defensible stopping point and you still train the final model
on all the data.

### A.3 The three experiments

| | Experiment 1: local | Experiment 2: regional | Experiment 3: fine-tuned |
|---|---|---|---|
| What | One LSTM per catchment, trained on its own data | One LSTM per region (HUC, 4 regions), trained on the pooled data of all its catchments | Start from the regional model; continue training on one catchment only |
| Models | 241 | 4 | 241 |
| Epochs | 50 (global, from A.2) | 20 (global, from A.2) | 0–20, chosen **per catchment** on the 14/1 split (median 10) |
| Question | Can an LSTM learn rainfall–runoff at all? | Does more (but more varied) data give a more general model? Is it a step towards ungauged basins? | Does general knowledge from a region help a single catchment? |

**Why Experiment 2 needs fewer epochs.** An epoch is one pass over all samples. Pooling many catchments multiplies the
samples, so with the same batch size one epoch holds many more weight updates. 20 regional epochs are far more updates
than 50 local ones.

**Why Experiment 3 chooses epochs per catchment.** The regional model already fits some catchments well (0 epochs of
fine-tuning is best) and others badly (they need longer to adapt before overfitting). A single global number would
under-train some and over-train others.

### A.4 What each comparison tells you

| comparison | if the first is better | if the second is better |
|---|---|---|
| Exp 2 vs Exp 1 | Pooled data helps more than local specialisation: the LSTM learns general hydrology, which supports prediction in ungauged basins | Catchments in a region differ too much for one model **without catchment attributes**. The model cannot tell basins apart from forcing alone |
| Exp 3 vs Exp 1 | Pre-training adds knowledge a single record lacks (extremes seen elsewhere, more general dynamics). This is transfer learning working | The regional start point is no better than random initialisation for that catchment |
| Exp 3 vs Exp 2 | Local adaptation matters: each catchment has its own scaling and response | The regional model already captures the catchment |
| Fine-tune epochs per catchment | 0 epochs: the catchment is typical of its region | Many epochs: the catchment is atypical (regulated, arid, snow, karst) |

In the paper, the fine-tuned models (Experiment 3) did best and were on average competitive with or better than the
calibrated SAC-SMA + Snow-17 benchmark. The regional models alone were weaker in some regions, which is the "cannot
tell basins apart" problem. The follow-up paper (Kratzert et al., 2019, HESS 23, 5089) fixed it by feeding catchment
attributes to a single model over all 531 CAMELS basins and training with a per-basin variance-normalised loss
(NSE\*). Read the two papers together: Experiment 2 here is the weak form of the regional idea.

### A.5 Limits the authors state

- No systematic hyperparameter sensitivity study.
- One seed per model, although small LSTMs depend on initialisation.
- The epoch count is tuned on the calibration period; the reported validation scores are still independent.

---

## Part B. How the paper maps onto this repository

| paper | this repository |
|---|---|
| Catchment | A gauge (`station_code`), its watershed from pyhydro |
| HUC (region) | A CWC basin (`04` Krishna, `05` Cauvery, `06` Subernarekha) or a sub-basin of Krishna (Section C.3) |
| 2 × 20 LSTM, dropout 0.1 | 1 × 32 LSTM + 32-unit head, dropout 0.3, `exp` output, forget bias 3, MAE loss, AdamW (`settings.py`) |
| 365-day window → next day | Same: `seq_length = 365`, forcing of *d* − 365 … *d* − 1 → Q(*d*) |
| Inputs: meteorology only | Same for LLSTM: rain, tavg, PET. DLSTM also gets per-mini statics |
| 15-year calibration period | `basin_runner` train period 1986-06-01 … 1996-05-31 (10 hydrological years; the year from 1985-06-01 only feeds windows) |
| Validation period (benchmark comparison) | `basin_runner` test period 1996-06-01 … 2006-05-31 |
| Fixed epochs, keep last epoch, no validation | **Already what `basin_runner` does** (`epochs = 30`, final weights saved) |
| One seed | 5 seeds (`seeds = 1..5`). Better than the paper |
| Common periods for all catchments | Same in `basin_runner`. This matters: the per-gauge splits in `configs/data_split.json` would leak test-year weather between gauges in any regional model |
| SAC-SMA + Snow-17 benchmark | None yet. A conceptual model (GR4J or HBV) on the same split is the natural equivalent |

Two things differ from the notebooks: the notebook pipeline uses the standard train/val/test scheme with early stopping
on validation NSE (the scheme the paper chose *not* to use). The basin runner follows the paper. Keep both; they answer
different questions.

### B.1 What your current runs already say

From `outputs/<basin>/models/basin_run/LLSTM_results.xlsx` (30 epochs, 5 seeds, training-period scores):

| basin | gauges with results | median training NSE per seed | HNSE (epoch of best training NSE) |
|---|---|---|---|
| 04 Krishna | 19 of 30 selected | 0.70 – 0.78 | median 28 – 29 of 30 |
| 06 Subernarekha | 3 of 3 | 0.72 – 0.77 | median 27 – 30 of 30 |

**Read this carefully.** HNSE near 30 only says that training NSE is still rising at epoch 30. Training NSE almost always
rises with more epochs, so it cannot tell you whether 30 epochs is too many or too few. That is exactly the question
the paper's preliminary experiment (A.2) answers, and it needs held-out data. Experiment E0 below adds it.

The per-seed spread of the mean training NSE in Krishna (0.67 to 0.72) is the initialisation sensitivity the paper
warns about. Report seed ensembles, not single seeds.

### B.2 Updates per epoch in this code

With `batch_size = 256` and about 3,650 training days per gauge (10 years), one local epoch is about 15 weight
updates, so 30 epochs are about 430 updates.

- **DLSTM vs LLSTM.** A DLSTM batch of 256 days holds 256 × *N* sequences (one per mini), but it is still **one**
  update. Both models get the same number of updates per epoch. DLSTM sees more sequences per update, not more updates.
- **Regional.** Pooling 30 Krishna gauges gives about 110,000 samples, so one regional epoch is about 430 updates,
  as many as all 30 local epochs. Expect a regional E\* in single digits to low tens, as in the paper (50 → 20).

---

## Part C. Experiment plan

Shared settings for every experiment unless stated:

```
Basins      : 04 Krishna (main), 06 Subernarekha (small, second climate), 05 Cauvery (once built)
Gauges      : basin_runner selection (status "ok", > 80 % observed 1985-06-01 .. 2006-05-31)
Periods     : train  1986-06-01 .. 1996-05-31   (10 hydrological years)
              test   1996-06-01 .. 2006-05-31   (never used for any choice)
              preliminary split: train 1986-06-01 .. 1995-05-31, val 1995-06-01 .. 1996-05-31
Models      : LLSTM and DLSTM, same Config except unit_level
Seeds       : 5; report the ensemble mean of the 5 predictions plus the per-seed spread
Metrics     : NSE, KGE, PBIAS, MAE on test; wet (Jun–Nov) and dry seasons; low/high-flow MAE
Statistics  : median and IQR over gauges; paired Wilcoxon signed-rank test between experiments
```

### E0. Choose the epoch count (the paper's preliminary experiment)

**Question.** How many epochs should a local model train when there is no validation set?

**Why.** Your runner fixes 30 epochs, and HNSE cannot judge that number (B.1). This is A.2 applied to your data.

**Setup.**
1. For each model (LLSTM, DLSTM), each selected gauge and each seed: train on 1986-06 … 1995-05 for 150 epochs.
2. After every epoch, predict the held-out year 1995-06 … 1996-05 and store its NSE.
3. Average over seeds per gauge, then take the **median and mean over gauges** per epoch.
4. E\* = the epoch of the highest median. Do it separately for LLSTM and DLSTM, and for each basin.

**What to record.** A curve of median (and IQR) validation NSE against epoch, one line per model.

**How to read it.**

| outcome | meaning |
|---|---|
| Clear peak, then a drop | Overfitting sets in after E\*. Use E\* |
| Plateau over a wide range | Results are insensitive to the epoch count. Pick the start of the plateau (cheaper) |
| Still rising at 150 | The model is under-trained: raise the learning rate or the epoch cap |
| DLSTM peaks later than LLSTM | The per-mini structure needs more updates to organise the spatial yields |
| Mean and median disagree | A few poor gauges (regulated, bad QC) dominate the mean. Report the median, list those gauges |

**Caveat.** One monsoon is a noisy validation set; a dry or extreme 1995 monsoon will bias E\*. Repeat with the last
**two** years held out (8 + 2) as a check. If E\* moves a lot, use the 8 + 2 value.

### E1. Local models (the paper's Experiment 1)

**Question.** How well does one LSTM per gauge predict unseen years, and does discretization help?

**Setup.** The existing runner with `--epochs E*`, then predict the test years from the saved final weights.

**How to read it.**
- Test NSE distribution over gauges: the baseline every later experiment is compared to.
- DLSTM vs LLSTM, paired per gauge: does the per-mini structure add skill at the outlet? Repeat at nested gauges, which
  are never labels, for the spatial claim.
- Test NSE vs training NSE per gauge: a large gap marks gauges that overfit or whose regime changed after 1996.
- Test NSE against area, aridity and regulation: which catchments a local LSTM cannot handle.

### E2. Regional model (the paper's Experiment 2)

**Question.** Does pooling the gauges of a region into one model beat local models?

**Regions.** The paper used hydrological units. For Krishna use sub-basins from the routing DAG, for example
Tungabhadra, Upper Krishna + Bhima, Lower Krishna. The CWC division in the station codes (`CDBNG`, `UKDPUNE`,
`LKDHYD`) roughly follows these and is a quick first cut, but check it against the DAG. Also run one model for the
whole of Krishna.

**Setup.** LLSTM first (one node per gauge), then DLSTM.
- Training data: the train period of every gauge in the region, pooled and shuffled. Same periods for all gauges.
- Scale dynamic inputs over all gauges' training days together.
- **Loss: per-gauge variance-normalised (NSE\*)** as in Kratzert et al. (2019). With MAE in m³/s the large gauges
  (54,000–69,000 km² at the Lower Krishna sites) would dominate and small ones would be ignored. Your output is
  already a yield in mm/day times area, which suits a regional model.
- Output bias at init: the mean specific yield of the region, not one gauge's mean flow.
- Epochs: rerun E0 for the regional model (expect a much smaller E\*, see B.2).

**Variants.**

| variant | statics | tests |
|---|---|---|
| E2a | none (faithful to the paper) | Can forcing alone tell gauges apart? |
| E2b | gauge attributes from `gauges/attributes/` (area, elevation, slope, aridity, soil, land cover) | The Kratzert 2019 fix. For a single gauge statics scale to 0 and are off; across gauges they vary and become useful again |

**How to read it.**

| outcome | meaning |
|---|---|
| E2 > E1 for most gauges | Data volume beats specialisation; the region shares one hydrology |
| E2a < E1 but E2b ≥ E1 | The region is heterogeneous; attributes are what make one model work |
| E2 < E1 only at large downstream gauges | Reservoir regulation, not a modelling failure. Report regulated gauges separately |
| Sub-basin models > one Krishna model | Krishna is too heterogeneous for one model without more attributes |

### E3. Fine-tuned models (the paper's Experiment 3)

**Question.** Does a regional start point make a better local model?

**Setup.**
1. Take the regional model of E2 (both variants) for the gauge's region.
2. Preliminary step per gauge: fine-tune on 1986-06 … 1995-05 for 0 … 30 epochs; pick the epoch with the best NSE on
   1995-06 … 1996-05. Average over seeds before picking.
3. Final step: fine-tune from the regional weights on the full train period for that many epochs, with a fresh AdamW
   state. Same learning rate as the paper; a 5× lower rate is a sensible variant.

**How to read it.**
- E3 vs E1: the value of pre-training.
- E3 vs E2: the value of local adaptation.
- Distribution of chosen epochs, and its correlation with gauge attributes: 0 means the gauge is typical of its
  region; many epochs means it is atypical. This is a cheap way to map which gauges a regional model fails.

### E4. Prediction in ungauged basins (what the paper motivates but does not test)

**Question.** Can the regional model predict a gauge it never trained on?

**Setup.** k-fold over gauges within a region: train E2b on all gauges but one fold, predict the held-out gauges
on the test years. **Nested gauges leak**: if gauge B is upstream of held-out gauge A, B's discharge already carries
part of A's signal. Build the folds from the routing DAG so that no training gauge shares upstream area with a held-out
gauge, or report nested and independent hold-outs separately.

**How to read it.** The held-out NSE against E1 (a local model with the gauge's own data) measures the cost of having
no gauge. Compare it also with the DLSTM's nested-gauge scores, which are a different kind of ungauged prediction
(an interior point of a trained catchment).

### E5. How many local years are enough? (new; fits Indian data)

**Question.** With pre-training, how much local record does a gauge need?

**Why.** Many gauges in `configs/data_split.json` start in 2014–2022 and have only a few years of record. This is the
practical case for fine-tuning.

**Setup.** For each well-observed gauge, keep only the last 1, 2, 3, 5 or 10 years of its training period. Train
(a) a local model from scratch and (b) a fine-tuned model from the regional weights (trained without this gauge, to
avoid leakage) on that short record. Test on the same test years.

**How to read it.** Plot median test NSE against years of record for (a) and (b). The gap at 1–3 years is the value
of regional knowledge for short-record gauges. The point where (a) catches up with (b) is how much data a local model
needs to stand on its own.

### E6. Transfer across basins (new)

**Question.** Does knowledge from Krishna help in a different climate?

**Setup.** Pre-train on all Krishna gauges (E2b), fine-tune on Subernarekha (and Cauvery) gauges as in E3. Compare
with E1 local models there and with a Subernarekha-only regional model (3 gauges, so small).

**How to read it.** A gain means the LSTM learned transferable monsoon rainfall–runoff behaviour; no gain or a loss
means the response is basin-specific. Subernarekha (eastern, Chota Nagpur plateau) and the Western Ghats-fed Krishna
are different enough to make this a real test.

### E7. Seeds and sensitivity (the gap the paper names)

**Seeds.** For E1–E3 compare, per gauge: the mean single-seed NSE, the NSE of the 5-seed ensemble mean, and the
best-of-5 seed picked on the preliminary validation year. The ensemble is usually better than any single seed and is
the fair way to report. Best-of-5 picked on validation is the paper's "repeat and select" practice (Bengio, 2012).

**Hyperparameters (optional, LLSTM only, E1 setup).** A small grid, not a search:

| knob | values |
|---|---|
| `hidden_size` | 16, 32, 64 |
| `seq_length` | 180, 270, 365 |
| `dropout` | 0.1, 0.3 |

Rerun E0 for each setting, then E1. If median test NSE changes by less than the seed spread, the conclusions of
E1–E6 do not depend on the architecture, which is the claim the paper could not make.

---

## Reading the results together

| comparison | question it answers |
|---|---|
| E1 DLSTM vs E1 LLSTM | Does discretizing the catchment help a single-gauge model? |
| E2 vs E1 | Is pooled data worth more than local specialisation? |
| E2b vs E2a | Do attributes make a regional model work? |
| E3 vs E1 | Does pre-training help a gauged catchment? |
| E3 vs E2 | Does local adaptation help a regional model? |
| E4 vs E1 | What does it cost to have no gauge? |
| E5 curves | How many years of local data are needed, with and without pre-training? |
| E6 vs E1 (Subernarekha) | Does knowledge transfer between basins and climates? |
| E7 | Are the above larger than seed and architecture noise? |

A difference counts only if it is larger than the per-seed spread **and** the paired Wilcoxon test over gauges is
significant. Report test-period numbers only in headline tables; the preliminary-year scores were used for choices.

---

## Run order and code needed

| step | experiments | code change |
|---|---|---|
| 1 | E0 | `basin_runner`: an optional validation period, per-epoch validation NSE written per gauge and seed (one CSV of epoch × gauge × seed) |
| 2 | E1, E7 seeds | A `predict` phase in `basin_runner` that loads `<MODEL>_<code>_S<seed>_final.pt` and scores the test years; ensemble over seeds |
| 3 | E2 (LLSTM) | A multi-gauge loader: one node per gauge, pooled samples, global scalers, gauge statics, per-gauge NSE\* loss |
| 4 | E3, E5 | A fine-tune entry: load regional weights, continue training on one gauge for *k* epochs |
| 5 | E4, E6 | Fold construction from the routing DAG; cross-basin data loading |
| 6 | E2/E3 (DLSTM), E7 grid | Regional DLSTM: minis of all gauges, shared areas handled once |

Steps 1–2 are small changes to the existing runner and give the paper's Experiment 1 on your data. Steps 3–4 give
Experiments 2 and 3. Steps 5–6 go beyond the paper.

## Threats specific to this data

- **Regulation.** The largest Krishna gauges sit below major reservoirs. A rainfall–runoff model cannot fit released
  flows. Flag them (`regulated_pct`, degree of regulation) and report with and without them.
- **Observation quality.** See `docs/research_review.md` §2.2: implausible blocks pass the current QC and would distort
  both E0's epoch choice and every comparison.
- **Nested gauges.** Pooled training on nested gauges counts the same rainfall twice; fine for temporal tests, wrong
  for E4 unless folds respect the DAG.
- **Non-stationarity.** Training ends in 1996, testing runs to 2006. Land use, irrigation and dam operations changed
  in that time. A drop from training to test that is shared by all experiments is a data effect, not a model one.

## References

- Kratzert, F., Klotz, D., Brenner, C., Schulz, K., Herrnegger, M. (2018). Rainfall–runoff modelling using Long
  Short-Term Memory (LSTM) networks. *HESS* 22, 6005–6022.
- Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., Nearing, G. (2019). Towards learning universal,
  regional, and local hydrological behaviors via machine learning applied to large-sample datasets. *HESS* 23,
  5089–5110.
- Newman, A. J., et al. (2015). Development of a large-sample watershed-scale hydrometeorological data set for the
  contiguous USA. *HESS* 19, 209–223.
- Bengio, Y. (2012). Practical recommendations for gradient-based training of deep architectures. In *Neural Networks:
  Tricks of the Trade*, Springer.
