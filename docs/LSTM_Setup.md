# LSTM setups: hyperparameters

The values are the **current code defaults** in `src/model/` (`settings.Config`, `local.LocalRunConfig`,
`regional.RegionRunConfig`). Any value with a CLI flag can be overridden per run; the run's
`training_config.json` and `*_config.json` record what was actually used.

| Setup | Runner | What one model is |
|---|---|---|
| Local LLSTM | `python -m model.local --models LLSTM` | one model per gauge; the gauge watershed is **one node** (lumped) |
| Local DLSTM | `python -m model.local --models DLSTM` | one model per gauge; **one node per mini-catchment** upstream of the gauge, summed at the gauge |
| Regional LLSTM | `python -m model.regional` | **one shared model** for all selected gauges of a basin; each gauge watershed is one node |
| Regional DLSTM | — | **not implemented**: `regional.py` accepts `models=("LLSTM",)` only |

Since regional DLSTM doesn't exist yet, the tables below cover the three implemented setups.

## 1. Architecture

| Hyperparameter | Local LLSTM | Local DLSTM | Regional LLSTM | CLI flag |
|---|---|---|---|---|
| Model class | `DiscretizedLSTM`, 1 node | `DiscretizedLSTM`, N nodes (minis) | `DiscretizedLSTM`, G nodes (gauges), one shared set of weights | — |
| Type | sequence-to-one | sequence-to-one | sequence-to-one | — |
| LSTM layers | 1 | 1 | 1 | `--num-layers` |
| Hidden size (cells per layer) | 64 | 64 | 64 | `--hidden-size` |
| Head | one `Linear(H, 1)` (`head_sizes=[]`) | one `Linear(H, 1)` | one `Linear(H, 1)` | — (`Config.head_sizes`) |
| Dropout | 0.3 on the last hidden state (between LSTM layers too, if layers > 1) | 0.3 | 0.3 | `--dropout` |
| Initial forget-gate bias | 5.0 (f ≈ 0.993, memory half-life ≈ 100 d) | 5.0 | 5.0 | — (`Config.initial_forget_bias`) |
| Output activation | `exp(z)`, z clamped at 10 (non-negative, no ceiling on peaks) | `exp` | `exp` | — (`Config.output_activation`) |
| Output unit | specific discharge q (mm/day) × area/86.4 → Q (m³/s) | q per mini (mm/day), area-weighted sum over minis → gauge Q (m³/s) | q per gauge (mm/day) × A_g/86.4 → Q_g (m³/s) | — |
| Output-bias initialisation | log of the gauge's training mean q | log of the catchment's training mean q | log of the mean over gauges of each gauge's training mean q | — |
| Trainable parameters (H = 64) | 17,729 | 19,521 | 17,985 (seq) · 20,289 (seq + statics) · 19,009 (api) · 21,313 (api + statics) | — |

Parameter count = 4H(F + H) + 8H (LSTM) + H + 1 (head), where F is the number of inputs per step.

## 2. Inputs

| Hyperparameter | Local LLSTM | Local DLSTM | Regional LLSTM | CLI flag |
|---|---|---|---|---|
| Sequence length | 365 days (forcing of days d−364 … d predicts Q on day d, same-day forcing included) | 365 | 365 | `--seq-length` |
| Dynamic inputs | prcp, tmax, tmin (3) | prcp, tmax, tmin (3), per mini | prcp, tmax, tmin, pet (4) | — |
| Extra dynamic inputs | none | none | `--inputs api`: + 4 antecedent-precipitation indices of prcp, k = 0.85, 0.95, 0.98, 0.995 (half-lives ≈ 4 d to 4.5 months) → 8 per step | `--inputs seq\|api` |
| Static inputs | off (with one node, scaled statics would all be 0) | 7 per mini: area_km2, elev_mean, slope_mean, longest_flowpath_km, drainage_density, relative_travel_time, curve_number | off by default; `--statics`: 9 per gauge: log10 area, elev_mean, slope_mean, drainage_density, longest_flowpath_km, curve_number, crops_frac, soil_awc, log1p(storage depth, mm) | `--statics` (regional only) |
| Calendar / lag inputs | none | none | none | — |
| Forcing source | `gauges/forcings/<code>.csv` | `forcings/<mini_id>.csv` | `gauges/forcings/<code>.csv` | — |
| Input scaling | StandardScaler, fitted on training days | StandardScaler, fitted on training days over all minis; statics across the minis | StandardScaler, fitted on training days over all gauges; statics across the gauges | — (`Config.scale_inputs`) |
| Target scaling | none (Q in m³/s) | none (Q in m³/s) | none (the loss works on q in mm/day) | — |

## 3. Training

| Hyperparameter | Local LLSTM | Local DLSTM | Regional LLSTM | CLI flag |
|---|---|---|---|---|
| Loss (default) | `nse`: MSE on gauge Q ÷ variance of the training record of Q | `nse` | `nse_star`: mean of w_g (q̂ − q)², q in mm/day, w_g = 1 / (std_g + 0.1)² from gauge g's training days (Kratzert et al. 2019) | `--loss` |
| Loss options | `nse`, `mse`, `mae` (m³/s) | `nse`, `mse`, `mae` | `nse_star`, `mae` (m³/s) | `--loss` |
| Optimizer | AdamW, weight decay 0 (= Adam) | AdamW, weight decay 0 | AdamW, weight decay 0 | `--weight-decay` |
| Learning rate | 1e-3 (epochs 1–10), 5e-4 (11–25), 1e-4 (26+) | same | same | — (`Config.lr_schedule`) |
| Gradient clipping | global norm 1.0 | 1.0 | 1.0 | — (`Config.gradient_clip_norm`) |
| Batch size | 256 target days | 256 target days (each day runs N mini sequences) | 256 (gauge, day) pairs, drawn across all gauges | `--batch-size` |
| Sampling | every observed training day, reshuffled each epoch | same | every observed (gauge, day) training pair, reshuffled each epoch | — |
| Epochs | 100 by default (`Config.max_epochs`); the usual runs pass 30 | same | 30 | `--epochs` |
| Weights kept | final epoch (no validation set, no early stopping, no checkpoint selection) | same | same | — |
| Training monitoring | training NSE every 5 epochs and after the last; monitoring only | same | median / mean training NSE over gauges every 5 epochs | `--eval-every` |
| Seeds | 1, 2, 3, 4, 5 (each seeded and deterministic); metrics also given for the seed-ensemble mean | same | same | `--seeds` |
| Device | CUDA if available, else CPU | same | same | — |

## 4. Data, splits and evaluation

| Setting | Local LLSTM | Local DLSTM | Regional LLSTM | CLI flag |
|---|---|---|---|---|
| Train period | 1985-06-01 – 1996-05-31 | same | same | `--train-start`, `--train-end` |
| Test period | 1996-06-01 – 2006-05-31 | same | same | `--test-start`, `--test-end` |
| Validation set | none | none | none | — |
| First forcing day loaded | earlier period start (1985-06-01) | same | same | `--start-date` |
| Warm-up | first seq_length − 1 days loaded are inputs only, never targets | same | same | — |
| Gauge selection | status "ok" and observed on > 80 % of days from start-date to the later period end | same | same | `--threshold` |
| Outlier treatment | drop training days above the 99.9th percentile of the gauge's training record; test record untreated | same | same, per gauge | — |
| Test evaluation | final weights predict train and test once; NSE, MAE, PBIAS, plus FHV / FLV NSE and MAE on test days at or above the training 98th percentile (high flows) or at or below the 30th (low flows) | same | same, per gauge | — |
| Outputs folder | `models/local[_<tag>]/` | `models/local[_<tag>]/` | `models/regional_seq[_static][_<tag>]/` or `regional_api…` | `--run-tag` |

## Older outputs on disk

`outputs/04_krishna/models/regional_seq/` was produced by an **earlier version of the code** and doesn't match
the defaults above. Its `LLSTM-regional-seq_config.json` records hidden size 32, a head of `[32]` (one ReLU layer),
forget bias 3.0, a constant learning rate of 5e-4, weight decay 1e-3, and the inputs prcp, tavg and pet. Rerun it
before comparing it with the current local runs.
