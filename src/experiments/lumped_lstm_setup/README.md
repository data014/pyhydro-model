# Experiment `lumped_lstm_setup`

Which setup works best for the regional-lumped LSTM on the Krishna basin (one node per gauge watershed)? The best setup
is then trained on a longer period, and on the discretized approach. Results: `outputs/04_krishna/models/lumped_lstm_setup/<phase>/<run>/`.

## Fixed in every run
| | |
|---|---|
| Dynamic inputs | `prcp(mm/day)`, `tmin(C)`, `tmax(C)` |
| Static inputs ("statics" runs) | `area_km2`, `elev_mean`, `slope_mean`, `drainage_density`, `curve_number` (phase 3: + `relative_travel_time`) |
| Model | 1 LSTM layer x 256 (`model.DiscretizedLSTM`; one node per gauge, phase 3: per mini-catchment), dropout 0.3, forget-gate bias 5 |
| Training | 365-day window, batch 256, NSE* loss, grad clip 1, no outlier removal, seeds 1-3, final-epoch weights |
| Gauges | observed on > 80 % of the days of the run's periods |

`longest_flowpath_km` is left out: over the 30 gauge watersheds it correlates 0.97 with `area_km2`.

## Phase 1: init x output x statics (8 runs)
Train 1985-06-01 .. 1995-05-31, test 1995-06-01 .. 2005-05-31 (30 gauges). 30 epochs, lr 1e-3, 5e-4 from epoch 11,
1e-4 from epoch 21.

| Factor | Levels |
|---|---|
| init | `kratzert` (orthogonal input weights, identity recurrent weights, biases 0) or `pytorch` (uniform +-1/16) |
| output | `linear` (scaled discharge, < 0 set to 0 when scored) or `exp` (q = exp(z)) |
| statics | with the 5 statics, or without |

## Phase 2: the best init + output on a longer period (4 runs)
Train 1985-06-01 .. 2000-05-31, test 2000-06-01 .. 2010-05-31 (29 gauges: `011-LKdhyd` has too few data in 2000-10).

| Schedule | Epochs | Learning rate |
|---|---|---|
| A45 | 45 | 1e-3, 5e-4 from epoch 16, 1e-4 from epoch 31 |
| B50 | 50 | 1e-3, 5e-4 from epoch 16, 2.5e-4 from epoch 31, 1.25e-4 from epoch 41 |

Each with and without statics. Chosen: Kratzert init, exp output, A45, with statics (`kratzert_exp_A45_statics`).

## Phase 3: the chosen setup, discretized (2 runs)
The phase-2 setup on the discretized approach (one node per mini-catchment, summed at the gauge;
`model.regional_dlstm`), same period and 29 gauges: `regional-lstm-statics-discretized`. Its statics add
`relative_travel_time` (6 in all): it varies between mini-catchments, while it is 0 for a whole watershed. GPU limits
as the earlier discretized run: at most 15 GB, 1 GB kept free. The lumped partner is phase 2's
`kratzert_exp_A45_statics`, reused (same settings), not retrained; `compare --phase 3` pairs them.

`regional-lstm-statics-discretized-no-rtt` is the same run without `relative_travel_time` (the lumped run's 5 statics).
It splits the gain into discretizing and travel time; see section 10 of `docs/lumped_vs_discretized/`.

## Phase 4: the chosen setup on local models (3 runs)
One model per gauge, phase-2 period, 29 gauges, A45, no outlier removal. Loss: per-gauge NSE (for a single gauge NSE*
differs from it only by a constant factor).

| Run | Approach | Statics | Seeds |
|---|---|---|---|
| `local-llstm` | one node per gauge | none | 1-5 |
| `local-dlstm-nostatics` | one node per mini-catchment | none | 1-3 |
| `local-dlstm-statics` | one node per mini-catchment | the 6 of phase 3 | 1-3 |

The regional partners are reused, not retrained: `kratzert_exp_A45_statics` and `_nostatics` (phase 2) and
`regional-lstm-statics-discretized` (phase 3). `compare` uses the ensemble of seeds 1-3 of every run (`seeds1-3/` in
`local-llstm`), because averaging more seeds raises the score by itself.

`supervise` trains the runs unattended, one job at a time (faster than in parallel on one GPU): it restarts a crashed
job, keeps the PC awake and writes `status.txt`. Every finished gauge and seed is saved, so the same command resumes.

## Commands
    python -m experiments.lumped_lstm_setup.run --phase 1 --smoke        # 1 epoch, seed 1, in phase1_smoke/
    python -m experiments.lumped_lstm_setup.run --phase 1                # 4 at a time (--parallel N)
    python -m experiments.lumped_lstm_setup.compare --phase 1
    python -m experiments.lumped_lstm_setup.run --phase 2 --init <init> --output <output>
    python -m experiments.lumped_lstm_setup.compare --phase 2 --init <init> --output <output>
    python -m experiments.lumped_lstm_setup.run --phase 3                # discretized, about 15 h for 3 seeds
    python -m experiments.lumped_lstm_setup.compare --phase 3
    python -m experiments.lumped_lstm_setup.report                       # lumped vs discretized report -> docs/lumped_vs_discretized/
    python -m experiments.lumped_lstm_setup.supervise                    # phase 4, about 19 h; same command resumes
    python -m experiments.lumped_lstm_setup.compare --phase 4
    python -m experiments.lumped_lstm_setup.local_report                 # local vs regional report -> docs/local_vs_regional/

`compare` writes `summary.csv` (one row per run), `pairs.csv` (paired per-gauge comparisons that change one factor:
median test-NSE gain, wins, Wilcoxon p) and `pairs/` (the full comparison of each pair).

## The best setup
Paired per-gauge test NSE decides (wins and p-value). Then MAE, |PBIAS|, high flows, overfitting (train-to-test NSE
drop) and seed stability.

## Phase 5: the initial forget-gate bias (5 runs)
Does the starting forget-gate bias (FGB) change the skill of the local lumped LSTM? `local-llstm-fgb0` .. `-fgb4` are
phase 4's `local-llstm` (one model per gauge, no statics, 29 gauges, phase-2 period, A45) with FGB 0-4 and seeds 1-3.
FGB 5 is `local-llstm` itself (its seeds 1-3), not retrained. 2000-2010 chooses the FGB here, so the `test_*` scores of
this phase are validation scores.

    python -m experiments.lumped_lstm_setup.run --phase 5 --parallel 1   # one at a time; the same command resumes
    python -m experiments.lumped_lstm_setup.compare --phase 5            # + fgb_by_gauge.csv, fgb_effect.png

Run it when nothing else uses the GPU. One run at a time: with five at once Windows crashed (DPC_WATCHDOG_VIOLATION),
and five at once were only about 1.4 times as fast. First the Friedman test over the six FGBs, then the pairs against FGB 5 (Holm-
corrected p), and compare the differences with the spread between seeds.

## Adding a phase
Add a function returning its `RunSpec`s to `PHASES` in `runs.py`, and its one-factor pairs to `pairs_of` in
`compare.py`.
