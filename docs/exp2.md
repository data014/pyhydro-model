# Experiment 2: antecedent precipitation index (API) inputs for the local LLSTM

**Question.** Does adding antecedent precipitation indices (API) of rainfall as inputs improve the local lumped
LSTM (LLSTM, 128 cells) on five contrasting Krishna gauges?

**Answer.** No. With API, the seed-ensemble test NSE is lower on all five gauges: the median over gauges falls from
0.801 to 0.692. The fit to the training years stays the same or improves (train NSE up by as much as 0.23), so the
extra inputs help the model fit the training years without carrying over to the test years. API does reduce
low-flow errors on three gauges and makes seeds agree more closely, but it raises the volume bias and lowers NSE.
**Keep the baseline (prcp, tmax, tmin, no API) as the default.**

There are two different reasons for the drop:
- **Western Ghats gauges with an extreme 2005 monsoon (Warunji).** The test years contain rainfall far beyond the
  training range. The slow indices then reach values the model never saw, and it over-predicts.
- **Regulated and semi-arid gauges (Bawapuram, Narsingpur).** API helps the model reproduce the training years,
  including the dam-driven behaviour, but that pattern doesn't hold in the test decade.

Static attributes weren't tested here. In a one-gauge (local) model a static attribute is the same on every day,
so it carries no information; statics need the regional model (see [LSTM_Setup.md](LSTM_Setup.md)).

## Setup

| Setting | Value |
|---|---|
| Model | local LLSTM (`model.local --models LLSTM`), one model per gauge |
| Hidden size | 128 (the default chosen in [exp1](exp1.md)) |
| Configs | **base**: prcp, tmax, tmin · **api**: base + 4 API of prcp, `--api-k 0.85 0.95 0.98 0.995` |
| API | API(d) = P(d) + k · API(d−1). Half-lives: about 4 days (k 0.85), 2 weeks (0.95), 1 month (0.98), 4.5 months (0.995). Computed over the whole record, so they carry memory from before the 365-day window |
| Everything else | as exp1: 1 layer, dropout 0.3, 365-day window, batch 256, NSE loss, Adam 1e-3 → 5e-4 → 1e-4, 30 epochs (final epoch kept), seeds 1–3; train 1985-06-01 – 1996-05-31, test 1996-06-01 – 2006-05-31 |

### Gauges

The first three are the exp1 gauges. The other two were chosen as the 2nd-largest selected gauge and a
gauge from the Bhima side.

| Gauge | River | Area (km²) | Rain / PET | Zero-flow days (attributes) | Dam storage (Mm³) | Character |
|---|---|---|---|---|---|---|
| 001-CDBNG Shimoga | Tunga | 2,696 | 1.36 | 3 % | 29 | wet Western Ghats forest, nearly natural |
| 002-CDBNG Honnali | Tungabhadra | 7,395 | 1.06 | 0.2 % | 2,052 | below the Tunga–Bhadra confluence |
| 002-UKDPUNE Warunji | Koyna | 1,914 | 0.90 | 14 % | 2,800 | small, flashy, Koyna dam |
| 010-ukdpune Narsingpur | Bhima | 22,138 | 0.50 | 41 % | 6,095 | Bhima side: semi-arid Deccan rain-shadow, cropland, intermittent |
| 014-lkdhyd Bawapuram | Tungabhadra | 66,668 | 0.45 | 9 % | 6,798 | 2nd-largest of the 30; below the Tungabhadra dam |

The base results for Shimoga, Honnali and Warunji are the exp1 128-cell runs (`local_exp1_h128`). They use the
same settings and code path, so they weren't rerun.

## Results

### Test scores, seed ensemble

| Gauge | Config | Test NSE | Seeds mean ± SD (range) | Test MAE (m³/s) | Test PBIAS (%) | Train NSE |
|---|---|---|---|---|---|---|
| Shimoga | base | **0.813** | 0.811 ± 0.008 (0.802–0.819) | 47.5 | −3.0 | 0.897 |
| Shimoga | api | 0.810 | 0.805 ± 0.002 (0.803–0.807) | **47.0** | −1.6 | 0.913 |
| Honnali | base | **0.840** | 0.831 ± 0.018 (0.818–0.852) | **61.5** | −1.2 | 0.879 |
| Honnali | api | 0.818 | 0.810 ± 0.011 (0.798–0.818) | 64.8 | +7.2 | 0.903 |
| Warunji | base | **0.801** | 0.792 ± 0.017 (0.781–0.812) | **44.5** | +2.1 | 0.879 |
| Warunji | api | 0.692 | 0.679 ± 0.031 (0.650–0.711) | 52.7 | +9.3 | 0.876 |
| Narsingpur | base | **0.099** | 0.005 ± 0.340 (−0.386–0.231) | **159.4** | +107.9 | 0.701 |
| Narsingpur | api | −0.070 | −0.203 ± 0.093 (−0.307–−0.130) | 165.2 | +108.7 | 0.778 |
| Bawapuram | base | **0.354** | 0.324 ± 0.118 (0.200–0.434) | 118.9 | −6.6 | 0.450 |
| Bawapuram | api | 0.275 | 0.237 ± 0.046 (0.189–0.280) | **115.2** | −10.2 | 0.678 |

### Change from adding API (api − base, seed ensemble)

| Gauge | Δ test NSE | Base seed SD | Δ test MAE | Δ \|PBIAS\| (pp) | Δ high-flow MAE | Δ low-flow MAE | Δ train NSE |
|---|---|---|---|---|---|---|---|
| Shimoga | −0.004 | 0.008 | −0.6 (−1 %) | −1.4 | −2.6 | **−6.8** | +0.016 |
| Honnali | −0.022 | 0.018 | +3.3 (+5 %) | +5.9 | **−85.1** | **−11.9** | +0.023 |
| Warunji | **−0.108** | 0.017 | +8.2 (+19 %) | +7.2 | +51.7 | −1.1 | −0.003 |
| Narsingpur | −0.169 | 0.340 | +5.8 (+4 %) | +0.9 | +17.9 | n/a | +0.077 |
| Bawapuram | −0.079 | 0.118 | −3.7 (−3 %) | +3.6 | −21.3 | **−18.8** | **+0.229** |

MAE in m³/s. High flows: test days at or above the training 98th percentile; low flows: at or below the 30th.
Narsingpur's 30th percentile is 0 m³/s, so it has no low-flow score.

### Summary over the five gauges

| Config | Median test NSE | Mean test NSE | Mean seed SD | Median train NSE | Mean train NSE |
|---|---|---|---|---|---|
| base | 0.801 | 0.581 | 0.100 | 0.879 | 0.761 |
| api | 0.692 | 0.505 | 0.037 | 0.876 | 0.830 |

### Test NSE per seed

| Gauge | Config | Seed 1 | Seed 2 | Seed 3 | Train seed 1 | Train seed 2 | Train seed 3 |
|---|---|---|---|---|---|---|---|
| Shimoga | base | 0.813 | 0.819 | 0.802 | 0.896 | 0.900 | 0.889 |
| Shimoga | api | 0.807 | 0.806 | 0.803 | 0.902 | 0.914 | 0.912 |
| Honnali | base | 0.822 | 0.852 | 0.818 | 0.864 | 0.885 | 0.873 |
| Honnali | api | 0.818 | 0.798 | 0.815 | 0.896 | 0.900 | 0.902 |
| Warunji | base | 0.784 | 0.781 | 0.812 | 0.877 | 0.864 | 0.879 |
| Warunji | api | 0.676 | 0.650 | 0.711 | 0.881 | 0.860 | 0.871 |
| Narsingpur | base | −0.386 | 0.231 | 0.169 | 0.670 | 0.709 | 0.672 |
| Narsingpur | api | −0.130 | −0.307 | −0.172 | 0.754 | 0.763 | 0.796 |
| Bawapuram | base | 0.200 | 0.434 | 0.339 | 0.318 | 0.491 | 0.465 |
| Bawapuram | api | 0.189 | 0.280 | 0.243 | 0.672 | 0.658 | 0.655 |

## Interpretation

1. **API never improves test NSE, and the loss is clear on three gauges.** Shimoga (−0.004) and Honnali (−0.022)
   change by about one base seed SD or less. Warunji drops by 0.108: every API seed scores below every base seed.
   At Narsingpur and Bawapuram the base seeds vary too much to separate the configs seed by seed, but the API
   ensemble is still lower.

2. **API helps the training fit, not the test score.** Train NSE rises on four of the five gauges, most at
   Bawapuram (+0.23) and Narsingpur (+0.08). At Bawapuram the slow indices let the model reproduce the
   training-period pattern: wet years followed by large releases from the Tungabhadra dam. That pattern doesn't
   hold in 1996–2006, so test NSE falls instead.

3. **At Warunji and Narsingpur the test years drive the API inputs outside their training range.** The 2005
   monsoon (June–September) in this forcing is far above normal at both gauges:

   | Gauge | Jun–Sep 2005 rain | 1985–2004 average | Highest standardised API(0.98) in test | Highest in train |
   |---|---|---|---|---|
   | Warunji | 2,899 mm | 1,171 mm (2.5×) | 6.2 | 3.4 |
   | Narsingpur | 3,313 mm | 587 mm (5.6×) | 16.7 | 3.4 |
   | Shimoga, Honnali, Bawapuram | close to normal | | ≤ 3.3 | ≤ 3.1 |

   A slow API stays high for months after such a monsoon, so the model has to extrapolate far beyond anything it
   saw in training. It over-predicts as a result: Warunji's PBIAS goes from +2 % to +9 %. Raw rainfall is extreme
   too, but it returns to normal within days. On the three gauges with normal 2005 rain, the API loss is small.

4. **API reduces low-flow errors on three gauges.** Low-flow MAE falls at Shimoga (−6.8), Honnali (−11.9) and
   Bawapuram (−18.8 m³/s). That matches exp1's suggestion that longer memory helps recessions. It doesn't help at
   Warunji and can't be measured at Narsingpur. The gain doesn't make up for the overall loss, but a slow API alone
   might keep the low-flow gain without the over-fitting (see next steps).

5. **API seeds agree more with each other.** The mean seed SD falls from 0.100 to 0.037, mostly because Narsingpur
   (0.340 → 0.093) and Bawapuram (0.118 → 0.046) stop producing occasional very good or very bad seeds. The API
   seeds agree on a lower score, though.

6. **Narsingpur and Bawapuram can't be modelled from weather alone, with or without API.**
   - *Bawapuram* fails even on the training years (base train NSE 0.45). Its flow mostly follows releases from the
     Tungabhadra dam and canal withdrawals.
   - *Narsingpur* fits training reasonably (0.70) but over-predicts the test decade by +108 %. In this forcing, test
     rainfall is 48 % above training (703 → 1,038 mm/yr), but observed flow is 31 % lower (141 → 97 m³/s), and
     zero-flow days rise from 42 % to 60 %. Either more water is being taken upstream, or the 2005–2006 rainfall at
     this gauge is wrong, or both. Its test score says more about that mismatch than about API.

## Limits

- **Predictions are not saved by `model.local`.** So I could not rescore the models without the 2005–06 year to
  confirm point 3 directly. The mechanism is supported by the input ranges, not yet by a rescored test.
- **The 2005 rainfall at Narsingpur (5.6× the average) looks implausible and should be checked** against IMD
  station records or another product before Narsingpur is used in any evaluation. A heavy 2005 monsoon in
  Maharashtra is real, but this jump is much larger than the observed flow response (2005–06 mean flow about 2.3× the training mean).
- **One API configuration only** (4 indices). Other k sets or input transforms weren't tried.
- **Three seeds, five gauges.** The Narsingpur and Bawapuram comparisons are within their large seed spread.
- **Run times aren't comparable.** The laptop went into standby for about 3.5 hours during the runs. That paused the
  jobs but didn't change the results.

## Suggested next steps

1. **Check the 2005–06 IMD rainfall for the Bhima and Koyna gauges.** If it's an artefact, rerun Narsingpur and
   Warunji after fixing it. That decides whether point 3 is a data problem or a real extreme year.
2. **Save predictions in `model.local`** (one parquet per run, like the regional runner), so test scores can be
   recomputed by year, season or flow band without retraining.
3. **If API is revisited:** try only the slow index (`--api-k 0.995`), which carries the memory beyond the window
   and gave the low-flow gain, with a log transform `log(1 + API)` to limit extrapolation. Compare with a loss
   that weights low flows instead.
4. **For Bawapuram and Narsingpur**, test the regional model with static attributes including reservoir storage
   (`--inputs seq --statics`), or add reservoir or abstraction data. Weather-only inputs can't explain those gauges.

## Reproduce

`--api-k` is a new option of `model.local` (added for this experiment; the default is no API).

```
python -m model.local --basin 04 --phase train --start-date 1985-06-01 --threshold 0.8 \
    --train-start 1985-06-01 --train-end 1996-05-31 --test-start 1996-06-01 --test-end 2006-05-31 \
    --epochs 30 --batch-size 256 --seq-length 365 --hidden-size 128 --num-layers 1 --eval-every 5 \
    --models LLSTM --seeds 1 2 3 --run-tag exp2_base                                   # base

python -m model.local ... (same) ... --api-k 0.85 0.95 0.98 0.995 --run-tag exp2_api   # api
```

Each run folder got a `selected_gauges.csv` with its gauges before training: `exp2_base` has Bawapuram and
Narsingpur, and `exp2_api` has all five. As in exp1, the training days were scored in chunks of 512 sequences to
save memory; scoring is deterministic, so this doesn't change predictions. Peak memory was 1.48 GB (base) and 1.56 GB
(api) per job, and system RAM peaked at 86.3 %.

Outputs: `outputs/04_krishna/models/local_exp2_base/`, `local_exp2_api/` and, for the base runs of Shimoga, Honnali and
Warunji, `local_exp1_h128/`.
