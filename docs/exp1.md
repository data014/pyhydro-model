# Experiment 1: LSTM hidden size for the local LLSTM

**Question.** How does the number of LSTM cells (hidden size 64, 128, 256) change the test score of the local
lumped LSTM (LLSTM) on Krishna gauges?

**Answer.** 64 cells is too small: going to 128 improves every score on the three Western Ghats gauges (median test
NSE 0.765 to 0.813, median test MAE 62.4 to 47.5 m³/s). Going from 128 to 256 gives the **lowest test MAE on all
five gauges** and the best test NSE on three of them. The gain is concentrated on the two large main-stem gauges,
Honnali (+0.032 NSE) and Bawapuram (+0.114 NSE). On the small headwater gauges 256 is within seed noise of 128
(Shimoga +0.008, Warunji −0.005). Narsingpur is not modelled at any size (test NSE ≤ 0.10, volume over-predicted by
about 100 %). Over the five gauges the median test NSE is 0.689 / 0.801 / 0.796 and the median test MAE
74.9 / 61.5 / 53.9 m³/s for 64 / 128 / 256 cells.

**Use 256 cells when compute allows, and always for large regulated main-stem gauges. 128 is a good, cheaper choice
for small headwater gauges** (256 takes about twice the run time and 1.6 times the memory).

This is five gauges and three seeds, so treat it as a direction, not a final ranking (see [Limits](#limits)).

## Setup

Everything except the hidden size is identical across all runs.

| Setting | Value |
|---|---|
| Model | local LLSTM (`model.local --models LLSTM`): one gauge watershed as one node, one model per gauge |
| Gauges | from the 30 selected Krishna gauges (availability > 80 %, 1985-06-01 – 2006-05-31): **001-CDBNG** Shimoga (Tunga, 2,696 km²), **002-CDBNG** Honnali (Tungabhadra, 7,395 km²), **002-UKDPUNE** Warunji (Koyna, 1,914 km²), **014-lkdhyd** Bawapuram (Tungabhadra, 66,668 km²; 8 dams, 6,798 million m³ of storage upstream) and **010-ukdpune** Narsingpur (Bhima, 22,138 km²; 11 dams, 6,095 million m³) |
| Hidden size | **64, 128, 256** (the variable) |
| Trainable parameters | 17,729 · 68,225 · 267,521 |
| Layers, head, dropout | 1 LSTM layer, one Linear head, dropout 0.3 |
| Inputs | prcp, tmax, tmin; 365-day window; no statics |
| Loss, optimizer | NSE loss (MSE ÷ training variance); Adam, lr 1e-3 → 5e-4 (epoch 11) → 1e-4 (epoch 26); gradient clip 1.0; forget bias 5 |
| Outliers | training days above the training 99.9th percentile dropped (`outlier_action = "drop"`) |
| Batch, epochs | 256; 30 epochs, final epoch kept (no validation set, no early stopping) |
| Periods | train 1985-06-01 – 1996-05-31 (first 364 days are warm-up only); test 1996-06-01 – 2006-05-31 |
| Seeds | 1, 2, 3; the "ensemble" is the mean of the three seeds' predictions |

Full hyperparameter list: [LSTM_Setup.md](LSTM_Setup.md). The defaults in `settings.py` were changed on 2026-12-07
(hidden 128, dropout 0.4, lr steps at epochs 16 and 31, batch 128, no outlier treatment). The later 256-cell runs
were pinned to the settings above (see [Reproduce](#reproduce)), so all runs here share one configuration.

For context, the training-period flows (m³/s):

| Gauge | mean | 30th percentile (low-flow threshold) | 98th percentile (high-flow threshold) | max |
|---|---|---|---|---|
| Shimoga | 160 | 4 | 1,318 | 2,945 |
| Honnali | 201 | 20 | 1,525 | 6,100 |
| Warunji | 96 | 17 | 835 | 2,675 |
| Bawapuram | 149 | 3 | 1,510 | 15,004 |
| Narsingpur | 141 | 0 | 2,012 | 7,290 |

Bawapuram's maximum is above its training outlier threshold (5,169 m³/s), so its largest training days were
dropped. Narsingpur's 30th percentile is 0: it runs dry for long periods, so it has no low-flow subset and no
low-flow scores.

## Results

### Test scores, seed ensemble

Bold: the best value per gauge.

| Gauge | Hidden | Test NSE | Test MAE (m³/s) | Test PBIAS (%) | Train NSE | Train − test NSE |
|---|---|---|---|---|---|---|
| Shimoga | 64 | 0.765 | 62.4 | −5.3 | 0.870 | 0.105 |
| Shimoga | 128 | 0.813 | 47.5 | −3.0 | 0.897 | 0.084 |
| Shimoga | 256 | **0.821** | **44.5** | −6.0 | 0.902 | 0.081 |
| Honnali | 64 | 0.771 | 74.9 | −4.5 | 0.850 | 0.079 |
| Honnali | 128 | 0.840 | 61.5 | −1.2 | 0.879 | 0.039 |
| Honnali | 256 | **0.872** | **53.9** | 1.0 | 0.906 | 0.034 |
| Warunji | 64 | 0.689 | 52.7 | −2.5 | 0.770 | 0.081 |
| Warunji | 128 | **0.801** | 44.5 | 2.1 | 0.879 | 0.078 |
| Warunji | 256 | 0.796 | **43.9** | −3.5 | 0.856 | 0.059 |
| Bawapuram | 64 | 0.310 | 137.5 | 5.8 | 0.550 | 0.240 |
| Bawapuram | 128 | 0.354 | 118.9 | −6.6 | 0.450 | 0.096 |
| Bawapuram | 256 | **0.468** | **104.5** | 1.2 | 0.503 | 0.036 |
| Narsingpur | 64 | 0.089 | 173.6 | 111.5 | 0.674 | 0.585 |
| Narsingpur | 128 | **0.099** | 159.4 | 107.9 | 0.701 | 0.602 |
| Narsingpur | 256 | −0.027 | **156.0** | 98.7 | 0.678 | 0.705 |

### Summary over the gauges

| Gauges | Hidden | Median test NSE | Mean test NSE | Median test MAE (m³/s) | Mean seed SD of test NSE | Median train NSE | Median train − test NSE |
|---|---|---|---|---|---|---|---|
| All five | 64 | 0.689 | 0.525 | 74.9 | 0.048 | 0.770 | 0.105 |
| All five | 128 | **0.801** | 0.581 | 61.5 | 0.100 | 0.879 | 0.084 |
| All five | 256 | 0.796 | **0.586** | **53.9** | 0.070 | 0.856 | **0.059** |
| Original three | 64 | 0.765 | 0.741 | 62.4 | 0.042 | 0.850 | 0.081 |
| Original three | 128 | 0.813 | 0.818 | 47.5 | 0.015 | 0.879 | 0.078 |
| Original three | 256 | **0.821** | **0.830** | **44.5** | **0.013** | 0.902 | **0.059** |
| Bawapuram, Narsingpur | 64 | 0.200 | 0.200 | 155.6 | **0.058** | 0.612 | 0.413 |
| Bawapuram, Narsingpur | 128 | **0.226** | **0.226** | 139.2 | 0.229 | 0.575 | **0.349** |
| Bawapuram, Narsingpur | 256 | 0.221 | 0.221 | **130.3** | 0.155 | 0.591 | 0.370 |

The two-gauge medians are means of two values. Their NSE hides opposite movements: Bawapuram gains +0.114 from 128 to
256 while Narsingpur loses 0.126, both at very different skill levels.

### Test NSE per seed

| Gauge | Hidden | Seed 1 | Seed 2 | Seed 3 | Mean ± SD |
|---|---|---|---|---|---|
| Shimoga | 64 | 0.760 | 0.767 | 0.754 | 0.760 ± 0.007 |
| Shimoga | 128 | 0.813 | 0.819 | 0.802 | 0.811 ± 0.008 |
| Shimoga | 256 | 0.816 | 0.822 | 0.817 | 0.818 ± 0.004 |
| Honnali | 64 | 0.772 | 0.737 | 0.697 | 0.735 ± 0.037 |
| Honnali | 128 | 0.822 | 0.852 | 0.818 | 0.831 ± 0.018 |
| Honnali | 256 | 0.851 | 0.866 | 0.881 | 0.866 ± 0.015 |
| Warunji | 64 | 0.712 | 0.714 | **0.571** | 0.665 ± 0.082 |
| Warunji | 128 | 0.784 | 0.781 | 0.812 | 0.792 ± 0.017 |
| Warunji | 256 | 0.796 | 0.756 | 0.788 | 0.780 ± 0.021 |
| Bawapuram | 64 | 0.376 | 0.231 | 0.221 | 0.276 ± 0.087 |
| Bawapuram | 128 | 0.200 | 0.434 | 0.339 | 0.324 ± 0.118 |
| Bawapuram | 256 | 0.400 | 0.474 | 0.474 | 0.449 ± 0.043 |
| Narsingpur | 64 | 0.000 | 0.030 | 0.057 | 0.029 ± 0.029 |
| Narsingpur | 128 | **−0.386** | 0.231 | 0.169 | 0.005 ± 0.340 |
| Narsingpur | 256 | **−0.354** | −0.054 | 0.179 | −0.076 ± 0.268 |

### High and low flows, seed ensemble

High flows: test days at or above the training 98th percentile. Low flows: at or below the training 30th
percentile. Within such a narrow band the observed variance is tiny, so NSE is strongly negative and hard to
read, especially for low flows. **Compare the MAE columns.**

| Gauge | Hidden | High-flow MAE (m³/s) | High-flow NSE | Low-flow MAE (m³/s) | Low-flow NSE |
|---|---|---|---|---|---|
| Shimoga | 64 | 600 | −0.69 | 36.7 | −2,012 |
| Shimoga | 128 | 469 | −0.44 | 24.9 | −1,207 |
| Shimoga | 256 | 474 | −0.40 | 19.6 | −869 |
| Honnali | 64 | 783 | −1.28 | 41.1 | −78 |
| Honnali | 128 | 565 | −0.37 | 31.2 | −56 |
| Honnali | 256 | 483 | −0.17 | 24.8 | −28 |
| Warunji | 64 | 714 | −0.30 | 34.6 | −54 |
| Warunji | 128 | 495 | 0.27 | 29.8 | −35 |
| Warunji | 256 | 544 | 0.25 | 29.0 | −32 |
| Bawapuram | 64 | 2,168 | −4.71 | 67.4 | −7,165 |
| Bawapuram | 128 | 2,144 | −4.59 | 52.7 | −6,624 |
| Bawapuram | 256 | 1,812 | −3.38 | 42.5 | −5,824 |
| Narsingpur | 64 | 1,974 | −1.18 | – | – |
| Narsingpur | 128 | 1,775 | −0.78 | – | – |
| Narsingpur | 256 | 1,942 | −0.94 | – | – |

## Interpretation

1. **64 cells is too small.** On the three Western Ghats gauges every score improves from 64 to 128: test NSE
   +0.05 to +0.11, test MAE −8 to −15 m³/s, high-flow MAE −130 to −220 m³/s. Train NSE rises as well (0.850 to
   0.879 median), so 64 cells under-fits: it cannot represent the rainfall–runoff response well even on the training
   years. This is not a seed effect: on each of these gauges, all three 128-cell seeds score above all three 64-cell
   seeds. At Bawapuram 64 cells is also the weakest size (ensemble 0.310, against 0.354 and 0.468). Its seeds are
   more alike than the larger models' only because they are uniformly poor.

2. **256 gains most on the large main-stem gauges.**
   - *Honnali* (+0.032 NSE, −7.6 m³/s MAE, −82 m³/s high-flow MAE; seed ranges 0.818–0.852 against 0.851–0.881) and
     *Bawapuram* (+0.114 NSE, −14.4 m³/s MAE, −332 m³/s high-flow MAE, low-flow MAE 52.7 to 42.5 m³/s). At
     Bawapuram, two of the three 256-cell seeds (0.474) beat the best 128-cell seed (0.434), and the 256-cell seeds
     agree far better (SD 0.043 against 0.118). Both gauges lie on the Tungabhadra main stem, below confluences and
     reservoirs. Their flow combines several sub-basins and managed releases, which plausibly needs more model
     capacity.
   - *Shimoga* gains +0.008, inside the seed spread.
   - *Warunji* drops by 0.005 NSE and gets a worse high-flow MAE (495 to 544 m³/s); train NSE falls too (0.879
     to 0.856), with one weaker seed (0.756). With 30 fixed epochs and a learning rate that drops to 1e-4 at epoch
     26, the 256-cell model may simply be less converged on this small, flashy catchment.
   - Test MAE is lowest at 256 on all five gauges, including Warunji (43.9 against 44.5 m³/s) and Narsingpur.

3. **No sign that the larger models over-fit, and the two gap measures disagree.** The median train − test NSE gap
   shrinks with size (0.105 / 0.084 / 0.059 over five gauges) even though the 256 model has about 75 parameters per
   training day. The test − train MAE gap does not: its median is +4.7 / −0.1 / +1.0 m³/s, smallest at 128. 256
   lowers the training and test errors together (median train MAE 59.6 / 47.8 / 44.0 m³/s on the original three),
   so it is more accurate, but it does not clearly generalise better from the training to the test decade. Dropout
   0.3 and the short fixed schedule keep the large model in check. The test drop of 0.03–0.10 NSE relative to
   training on the original three is mostly a difference between the periods, present at all sizes.

4. **Larger models are more reliable across seeds on the well-modelled gauges.** On the original three the mean seed
   SD falls from 0.042 (64) to 0.015 (128) and 0.013 (256). The 64-cell model has a clear failed seed at Warunji
   (seed 3: train 0.704, test 0.571). On the two downstream gauges the seed spread is much larger at every size
   (SD up to 0.34), so three seeds rank their sizes only roughly.

5. **Low flows remain the weak point at every size.** Low-flow MAE improves steadily with size (Shimoga 36.7 to
   24.9 to 19.6 m³/s, Bawapuram 67.4 to 52.7 to 42.5 m³/s). Even so it stays larger than the low-flow threshold
   itself (Shimoga 4, Honnali 20, Warunji 17, Bawapuram 3 m³/s). The model's dry-season flow is therefore off by more
   than 100 % on low-flow days. Hidden size alone will not fix this. More promising are a loss that weights low flows
   (for example on √Q or log Q) or more training years. Exp2 tried API inputs: they cut low-flow MAE but lowered
   test NSE.

6. **Volume bias is small and not driven by size, except at Narsingpur.** Four gauges stay within ±7 % PBIAS at every
   size, with no consistent direction across sizes. Narsingpur is over-predicted by 99–112 %.

7. **Narsingpur can't be fitted from weather alone, at any size, and Bawapuram only partly.** Their training NSE is
   low (ensemble 0.45–0.55 at Bawapuram, 0.67–0.70 at Narsingpur) against 0.77–0.91 on the original three, and the
   larger models don't raise it. Both gauges sit below large reservoir systems (6,100–6,800 million m³ of storage),
   whose releases and abstractions rainfall and temperature can't describe. At Narsingpur the model also learns a
   training-period rainfall–runoff relation that the test years don't follow, hence the doubled volume. Its seed
   spread (128: −0.39 to 0.23; 256: −0.35 to 0.18) swamps any effect of size. Exp2 found the same with API inputs.
   Better inputs (reservoir or abstraction data, or catchment attributes in a regional model) are the way forward
   here, not a larger network.

## Cost

| Gauges | Hidden | Peak RAM per job | Run time | Approx. per seed | CPU threads |
|---|---|---|---|---|---|
| Original three | 64 | 0.98 GB | 23 min, 3 gauges × 3 seeds | ~1–3 min | 4 |
| Original three | 128 | 1.55 GB | 48 min, 3 gauges × 3 seeds | ~5.3 min | 6 |
| Original three | 256 | 2.45 GB | 103 min, 3 gauges × 3 seeds | ~10.7 min | 8 |
| Bawapuram, Narsingpur | 64 | 0.97 GB | 19.1 min, 2 gauges × 3 seeds | ~3.2 min | 8 |
| Bawapuram, Narsingpur | 128 | (exp2's `local_exp2_base`, run alongside another job) | – | – | 8 |
| Bawapuram, Narsingpur | 256 | 2.46 GB | 66.2 min, 2 gauges × 3 seeds | ~8.6 min (Bawapuram), ~13.4 min (Narsingpur) | 10 |

CPU only (i9-13900H). The times are only roughly comparable: some jobs shared the CPU and they used different thread
counts. Memory pressure matters as much as size: system RAM peaked at 97 % during the last 256-cell job, which
explains Narsingpur's slower seeds. An earlier 256-cell attempt at 87–92 % RAM ran at 37 s per epoch, about twice
the normal speed, and was stopped. Most of the memory goes into storing the 365-step LSTM activations for
back-propagation, and it grows about linearly with hidden size. CPU runs with the same seed are deterministic:
three separate 256-cell runs reproduced Bawapuram seed 1 exactly (test NSE 0.400).

## Limits

- **Five gauges.** Three are in the upper Krishna / Tungabhadra Western Ghats region; Bawapuram and Narsingpur are
  large regulated downstream gauges. None of Mantralayam, Yadgir or Keesara, and none of the semi-arid seasonal
  gauges, are included.
- **Three seeds.** On the original three, differences under about 0.02 NSE are within seed noise. On Bawapuram and
  Narsingpur the seed SD reaches 0.12–0.34 at 128 and 256 cells, so only large differences (such as Bawapuram's
  +0.114) are meaningful there.
- **Fixed 30-epoch schedule, tuned for nothing in particular.** A larger model may need more epochs (or a different
  learning rate) to converge; the 256-cell Warunji result hints at that. A fair comparison of 256 would also try
  45–60 epochs.
- **No validation set**, so these are test scores of the final epoch, as in all `model.local` runs.
- **The first training year is warm-up only** (start-date = train start, 365-day window), so the models train on
  about 10 of the 11 training years. This affects all sizes equally.

## Suggested next steps

1. Repeat 128 against 256 on the full 30 gauges with 3 seeds, to see whether the main-stem gains (Honnali,
   Bawapuram) hold on the other large regulated gauges (Mantralayam, Yadgir, Keesara).
2. For 256, add a 50-epoch run to separate model size from under-training. Nearly every run had its best training
   NSE at the last epoch (30).
3. Try a low-flow-aware loss at 256 cells. Low flows, not hidden size, are now the main error.
4. For Narsingpur (and partly Bawapuram), stop tuning the local model's size. Test inputs that describe regulation
   instead: reservoir storage or release data, or the regional model with static attributes including storage.

## Reproduce

Each run is `model.local --phase train` with only `--hidden-size`, `--seeds` and `--run-tag` changed:

```
python -m model.local --basin 04 --phase train --start-date 1985-06-01 --threshold 0.8 \
    --train-start 1985-06-01 --train-end 1996-05-31 --test-start 1996-06-01 --test-end 2006-05-31 \
    --epochs 30 --batch-size 256 --seq-length 365 --num-layers 1 --dropout 0.3 --eval-every 5 \
    --models LLSTM --seeds 1 2 3 --hidden-size <64|128|256> --run-tag <tag>
```

| Gauges | Hidden 64 | Hidden 128 | Hidden 256 |
|---|---|---|---|
| Shimoga, Honnali, Warunji | `local_exp1_h64/` | `local_exp1_h128/` | `local_exp1_h256/` |
| Bawapuram, Narsingpur | `local_exp1x_h64/` | `local_exp2_base/` (exp2's baseline, identical settings) | `local_exp1x_h256/` |

Before training, each run folder got a `selected_gauges.csv` with its gauges: the first 3 rows of the 30-gauge
selection (`models/local_h64b256/selected_gauges.csv`), or Bawapuram and Narsingpur (copied from
`local_exp2_base`). The two new gauges went into new `local_exp1x_*` folders because a run rewrites its folder's
metrics files for its own gauges only, so training into `local_exp1_h*` would have replaced the original results.

To fit the RAM limit, all runs scored the training days in chunks of 512 sequences instead of 4,096
(`model.training.PREDICT_SEQUENCES = 512`). Evaluation is deterministic, so this changes memory, not predictions.

The `local_exp1x_h256` run came after the `settings.py` defaults changed, so it pinned this experiment's settings.
Dropout went in as `--dropout 0.3`. The learning-rate schedule and outlier action have no command-line flag, so the
launcher set them as `config_overrides` (`{"lr_schedule": {1: 1e-3, 11: 5e-4, 26: 1e-4}, "outlier_action":
"drop"}`); they are recorded in that folder's `training_config.json`. `local_exp1x_h256/_seed1_only/` keeps an
earlier single-seed run, identical to seed 1 of the final run.

Outputs per folder: `LLSTM_metrics_seeds.xlsx`, `LLSTM_metrics_ens.xlsx`, `training_config.json` and `plots/`
(test hydrographs per gauge, NSE map, train against test NSE).
