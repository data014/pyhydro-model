# Model notebooks

Single-gauge rainfall–runoff LSTMs on a pyhydro basin folder. Both notebooks run the same pipeline from `src/model/`.
The only difference is what a **node** is:

| notebook | `Config(unit_level=...)` | nodes $N$ | dynamic inputs | statics |
|---|---|---|---|---|
| `discretized_lstm.ipynb` (DLSTM) | `"mini"` | the gauge's mini-catchments (38 for `06/009-erdbwn`) | `forcings/<mini_id>.csv` | `attributes/<category>.csv` |
| `lumped_lstm.ipynb` (LLSTM) | `"gauge"` | 1, the whole watershed | `gauges/forcings/<code>.csv` | off: with one node they scale to 0 |

**Run:**
1. Build the basin folder with `pyhydro run`, which writes `outputs/<basin_id>_<name>/`.
2. Open a notebook on the `venv_pyhydro` kernel. It needs the `ml` extra (torch, scikit-learn, matplotlib, ...):
   `uv pip install --python venv_pyhydro\Scripts\python.exe -e ".[dev,ml]"`, then register it once with
   `venv_pyhydro\Scripts\python -m ipykernel install --user --name venv_pyhydro --display-name "venv_pyhydro (Python 3.12)"`.
   Plain PyPI gives the CPU build of torch on Windows; for an NVIDIA GPU, install torch from the matching CUDA index
   first (for example `uv pip install --python venv_pyhydro\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128`).
3. Set `basin` and `station_code` in the `Config` cell, then run all cells.

The notebooks put `src/` on `sys.path` themselves. Training runs on the GPU when torch sees one. One epoch takes
about 1.4 s for the lumped model and 5.5 s for the discretized model on an RTX 5080, and much longer on the CPU. Every
knob is a `Config` field in `src/model/settings.py`; the defaults are quoted below.

**The setup in one line:** each target day *d* is predicted from the forcing of days *d* − 365 … *d* − 1, so the
target is the next day's discharge. Inputs are forcing only, and the splits are hydrological years.

---

## Pipeline

```
outputs/<basin_id>_<name>/  (pyhydro run)
   │
   ▼
data.load_gauge_data        nodes + routing DAG, forcing [N,T,3] from 1985-06-01, statics [N,Fs], gauge Q [T],
   │                        hydrological-year splits; + derived static: relative_travel_time
   ▼
outliers.treat_outliers     Q > p99.9 (train+val) -> dropped from loss/metrics (or clipped); test untouched
   ▼
target.build_target         masks per split: observed & in split & full 365-day window; skip if < 1000 obs/split
   ▼
features.make_tensors       forcing only (rain, tavg, PET) -> [N,T,3]; StandardScaler (train days / across nodes)
   ▼
model.build_model           shared LSTM(32) over a 365-day window -> last step -> head 32 -> exp -> q_i(d) >= 0
   │                        Q(d) = Σ_i q_i(d)·A_i/86.4
   ▼
training.fit                one sample per training day (window d-365..d-1 -> Q(d)), shuffled minibatches of 256,
   │                        MAE loss, AdamW, best checkpoint by val NSE / KGE / log-NSE / sqrt-NSE
   ▼
training.predict            every day with a full window -> Q(d) [T], contributions [N,T]  (test touched only here)
   ▼
metrics / spatial / lumped  NSE MAE RMSE PBIAS by split, season, flow regime; per-unit shares; nested gauges
   ▼
plots / export              models/<station_code>/<DLSTM|LLSTM>_<code>_S<seed>_*
```

---

## 1. Data

- **Nodes.** For the discretized model, the gauge's `upstream_mini_ids`, linked by `down_mini_id`. The loader asserts
  that they are exactly the upstream closure of the gauge's outlet mini and that their areas sum to the gauge area.
  For the lumped model, one node with the gauge's watershed area $A$.
- **Forcing.** `prcp(mm/day)`, `tavg(C)` and `pet(mm/day)`, daily from `start_date` 1985-06-01. The record must be
  gap-free; nothing is filled.
- **Target.** The gauge's column of `gauges/streamflow.csv`, in m³/s, NaN where unobserved or QC-flagged. Nested gauges
  are loaded only for scoring and are never labels.
- **Splits** (`splits`, dates inclusive). They follow hydrological years, 1 Jun – 31 May, and are the same for every
  gauge:

  | split | from | to |
  |---|---|---|
  | train | 1986-06-01 | 2006-05-31 |
  | val | 2006-06-01 | 2016-05-31 |
  | test | 2016-06-01 | 2025-12-31 |

  The first year, 1985-06-01 – 1986-05-31, belongs to no split; it is the input window of the first training day.
- **Minimum record.** A gauge with fewer than `min_obs_per_split` (1000) observed days in any split is skipped:
  `build_target` raises an error, and nested-gauge scoring leaves that gauge out.

## 2. Features

### Dynamic, per node and day: forcing only

The inputs are rain, mean temperature and PET (`dynamic_feature_names`). There are no calendar inputs (no month or
day-of-year cycle, no time trend), and no lags by default. The LSTM gets seasonality and delays from the 365-day
history itself. Rain lags and rolling means can still be switched on with `lag_days` and `rolling_mean_days`.

**Input window and target** (`seq_length` = 365). For a target day $d$:

$$
\mathbf X_i(d)=\big[\mathbf d_i(d-365),\ \dots,\ \mathbf d_i(d-1)\big]\ \longrightarrow\ Q(d)
$$

So the target is the discharge on the day after the last input day, and the model never sees forcing from day $d$
itself. Every sample is independent and starts from a fresh LSTM state.

### Static, per node (discretized only)

Pick them per category from `attributes/<category>.csv` (`topo clim land soil geol anth`; never `hydro`, which
describes the target), or use `"all"`. The default is `area_km2`, `elev_mean`, `slope_mean`, `longest_flowpath_km`,
`drainage_density`, `relative_travel_time` and `curve_number`.

A static helps only if it **varies across the gauge's minis**: one that is constant over them scales to 0. With
about 40 minis, too many statics let the LSTM memorise the minis instead of learning a relation. Add statics a few at
a time and keep one only if the validation score improves. Good candidates are `aridity_p_pet`, `p_max`,
`trees_frac`, `soil_awc` and `geol_permeability`.

**`relative_travel_time`**, derived by the loader, gives each mini's slope-adjusted channel time to the gauge.
Manning's $V=\frac1n R^{2/3}\sqrt S$ with $n$ and $R$ held constant gives $V\propto\sqrt S$. For the reach from mini
$i$'s outlet to the next mini's outlet:

$$
L_i = \Delta\,\texttt{dist\_to\_outlet\_km}\cdot 1000,\qquad
S_i=\max\!\Big(\tfrac{\Delta\,\texttt{outlet\_elev}}{L_i},\,10^{-4}\Big),\qquad
T_i=\frac{L_i}{\sqrt{S_i}}+T_{\mathrm{down}(i)},\quad T_{\text{gauge}}=0
$$

- The time is summed reach by reach. One $L/\sqrt{\bar S}$ over the whole path would underestimate it, because
  $S^{-1/2}$ is convex.
- It is in metres and only relative values matter. It is used linearly; a log would make it an "is the outlet" flag.
- Flat or uphill reaches (from the raw DEM) are floored at $10^{-4}$, and the loader prints how many there are.
- It ports `travel_time` from `watershed-delineation-python-2/gauge_pipeline/master_final/build.py`. On
  `009-erdbwn` its Spearman correlation with plain flow distance is 0.99.

### Scaling

`StandardScaler`, $\tilde x=(x-\mu)/\sigma$:
- dynamic features are fitted on **training days only**, over all nodes, so nothing leaks from val or test;
- statics are fitted **across the nodes**;
- the target is never scaled, so loss and metrics are in m³/s.

`features.model_input_table(inputs, data, configs).sample()` shows exactly what enters the model: one row per
(node, day), next to `next_day_discharge_cms`, the target whose window ends on that day.

## 3. Target and outliers

- **Outliers.** The threshold is the 99.9th percentile of observed train + val flow (`outlier_quantile`, or a fixed
  `outlier_fixed_cms`). Days above it in train and val are dropped (`outlier_action="drop"`) or clipped (`"clip"`).
  Test is never touched.
- **Masks.** $M_s(d)=\text{observed}(d)\land \text{split}(d)=s\land d\ge 365$, where the last condition means day $d$
  has a full input window. These masks select the loss days (train), the checkpoint days (val) and every score.

## 4. Model

One LSTM is shared by every node, with no messages between nodes. It is sequence-to-one: it runs over the 365-day
window, and only the last hidden state is used.

$$
\mathbf h_i(d)=\mathrm{LSTM}\big([\mathbf d_i(d-365..d-1),\ \mathbf s_i]\big)_{\text{last step}},\qquad
q_i(d)=\exp\!\big(\mathrm{head}(\mathrm{dropout}(\mathbf h_i(d)))\big),\qquad
Q(d)=\sum_i q_i(d)\,\frac{A_i}{86.4}
$$

Each (node, target day) pair is one sequence in the LSTM batch. A minibatch of $B$ days therefore holds $N\cdot B$
sequences.

$q_i$ is a yield in mm/day, and 1 mm/day over 1 km² equals 1/86.4 m³/s. The contributions $q_iA_i/86.4$ sum exactly
to $Q$. The lumped model is the same equation with $N=1$.

| knob | default | note |
|---|---|---|
| `hidden_size` | 32 | |
| `head_sizes` | `[32]` | Linear → ReLU → Linear(1); a memoryless per-day map |
| `dropout` | 0.3 | on $\mathbf h$ |
| `output_activation` | `exp` | $\mathbf h$ is tanh-bounded, so a linear output would cap peaks; `softplus` is an ablation |
| `initial_forget_bias` | 3 | $\sigma(3)=0.95$, a memory half-life of about 14 days at the start |
| output bias at init | $\ln(\bar Q_{\text{train}}/\sum_i c_i)$ | the gauge starts at the training-mean flow ($c_i=A_i/86.4$) |
| `gauge_aggregation` | `area_weighted` | `sum`: $q_i$ in m³/s, $Q=\sum_i q_i$ |

There is no explicit routing. Travel between minis is under about a day, so the 365-day window and
`relative_travel_time` absorb the delay.

## 5. Training

- **Samples.** Every observed training day is one sample: its 365-day window → its discharge. There are about 7300
  for `009-erdbwn`.
- **Minibatches.** Each epoch shuffles the samples into minibatches of `batch_size` (256 days), with one AdamW step
  per minibatch.
- **Loss** over the days $\mathcal T$ of the minibatch (`loss_function`):
  - `mae` (default): $\frac1{|\mathcal T|}\sum|\hat Q-Q|$;
  - `mse`;
  - `sqrt_mse`, the MSE on $\sqrt{Q+1}$, so one flood cannot dominate a minibatch;
  - `nse`: $\mathrm{MSE}/\mathrm{Var}(Q_\text{train})$.
- **Optimiser.**
  - AdamW: learning rate 5e-4, weight decay 1e-3, gradient-norm clip 1.0.
  - `ReduceLROnPlateau` halves the rate after 25 epochs without improvement.
  - Early stop after 50 epochs without improvement, or at 200 epochs.
- **Checkpoint.** After every epoch, the model predicts the train + val days and computes `checkpoint_metric` on the
  validation days; the epoch with the highest score is kept. The same score drives early stopping and the
  learning-rate reduction, while `loss_function` still trains the weights. Test is never run during training.

  | `checkpoint_metric` | score | favours |
  |---|---|---|
  | `nse` (default) | NSE on $Q$ | peaks, overall fit |
  | `kge` | $1-\sqrt{(r-1)^2+(\sigma_s/\sigma_o-1)^2+(\mu_s/\mu_o-1)^2}$ | correlation, variability and volume, balanced |
  | `log_nse` | NSE on $\ln(Q+\epsilon)$, $\epsilon=0.01\,\bar Q_{obs}$ | low flows |
  | `sqrt_nse` | NSE on $\sqrt Q$ | between the two |
- **Reproducibility.** `random_seed` (42) seeds torch and numpy.

## 6. Evaluation

The best checkpoint predicts every day with a full window once. Scores use the observed days of each split:

$$
\mathrm{NSE}=1-\frac{\sum(\hat Q-Q)^2}{\sum(Q-\bar Q)^2},\qquad
\mathrm{PBIAS}=100\,\frac{\sum\hat Q-\sum Q}{\sum Q}\ \ (<0:\ \text{under-predicted volume}),\qquad
\text{MAE},\ \text{RMSE in m³/s}
$$

| output | what it tells you |
|---|---|
| `split_metrics` | NSE / KGE / MAE / RMSE / PBIAS for train, val and test |
| `season_scores` | the same for wet (Jun–Nov) and dry days |
| `flow_regime_stats` | MAE on low-flow (bottom 30 % of training flows, `low_flow_percentile`) and high-flow (top 2 %, `high_flow_percentile`) days; annual peaks per hydrological year (Jun–May), in years with ≤ 10 % of wet days missing |
| `contribution_table` (DLSTM) | mean yield (mm/day) and `share_pct` vs `area_pct` per mini. If the share equals the area share everywhere, nothing spatial was learned |
| nested gauges | an out-of-sample spatial test: the nested gauge is never a label. DLSTM sums $q_i$ over the nested gauge's own upstream minis. LLSTM uses `area_ratio` ($\hat Q\cdot A_\text{nested}/A$) or `transfer` (the LSTM run on the nested gauge's own forcing, then $\times A_\text{nested}/A$). Nested gauges with < 1000 observations in a split are skipped |

On `06/009-erdbwn` (365-day windows, forcing only, checkpoint by validation NSE), the scores are:

| model | val NSE | test NSE | test KGE |
|---|---|---|---|
| DLSTM | 0.814 | 0.696 | 0.639 |
| LLSTM | 0.789 | 0.682 | 0.635 |

## 7. Outputs

With `save_outputs=True`, a run writes `outputs/<basin_id>_<name>/models/<station_code>/<DLSTM|LLSTM>_<code>_S<seed>_*`:

| file | content |
|---|---|
| `.parquet` | daily date, split, in_warmup (no full window), observed_cms, predicted_cms |
| `_metrics.csv`, `_target_summary.csv`, `_nested_gauges.csv` | scores, target statistics, nested-gauge scores |
| `_contributions.csv`, `_contributions.html` | per-mini table and map (DLSTM) |
| `_config.json` | the full `Config`, best epoch and inputs (LLSTM) |
| `_hydrograph.png`, `_scatter.png`, `_peakflow.png`, `_training_curve.png`, `_gauge_map.png` | figures |

A pyhydro rerun does not delete these files; a model rerun with the same seed overwrites them.

## 8. Basin runner (every gauge of a basin, several seeds)

`src/model/basin_runner.py` runs the pipeline above without a notebook. It has two phases, and each one overwrites
its own outputs in `outputs/<basin_id>_<name>/models/basin_run/`:

```
venv_pyhydro\Scripts\python -m model.basin_runner --basin 04 --phase all        # select, then train
venv_pyhydro\Scripts\python -m model.basin_runner --basin 04 --phase train --models LLSTM --epochs 30 --seeds 1 2 3 4 5
```

| phase | what it does | writes |
|---|---|---|
| `select` | keeps gauges with status `ok` and observed discharge on **more than** `--threshold` (0.8) of the days in `--availability-start` – `--availability-end` (1985-01-01 – 2005-12-31) | `selected_gauges.csv`, `selection_config.json` |
| `train` | trains each model (`--models`, default LLSTM and DLSTM), selected gauge and seed (`--seeds`, default 1–5) for exactly `--epochs` (30) epochs | `<MODEL>_results.xlsx`, `training_config.json`; per run `models/<code>/<MODEL>_<code>_S<seed>_{final.pt,history.csv,config.json}` |

- **Splits.** The splits are train 1985-06-01 – 1996-05-31 and test 1996-06-01 – 2006-05-31. There is **no
  validation split**. The first training year only feeds the 365-day input windows, so the scored training days are
  1986-06-01 – 1996-05-31. The outlier threshold comes from the training days only. The minimum record
  (`min_obs_per_split`) is checked on train only.
- **Training** (`training.fit_fixed_epochs`). The runner uses the same minibatch loop as `fit`, at a constant
  learning rate, with no early stop and no checkpoint selection. It keeps the **final epoch**. After each epoch the
  model predicts the training days only. The test years are never run.
- **`<MODEL>_results.xlsx`**, sheet `results`, one row per gauge, with columns `Gauge_ID`, `NSE_s1..s5`,
  `MAE_s1..s5` and `HNSE_s1..s5`. `s1..s5` follow the order of `--seeds`. NSE and MAE are **training-period**
  scores of the final epoch. HNSE is the epoch (1-based) with the highest training NSE. A gauge or seed that fails
  keeps NaN values and is listed in an `errors` sheet. The file is rewritten after every gauge.
- **Reproducibility.** Each seed seeds Python, numpy and torch, and turns on deterministic torch kernels. Two runs
  with the same arguments give identical results.
- **Test evaluation later.** `_final.pt` holds the final-epoch weights. Rebuild the inputs with the saved
  `_config.json` (`load_gauge_data` → `treat_outliers` → `build_target` → `make_tensors`), then use `build_model`,
  `model.load_state_dict(torch.load(...))` and `predict`.

---

**Key references:**
- Kratzert et al. (2018), *HESS* 22, 6005–6022: LSTM rainfall–runoff.
- Kratzert et al. (2019), *HESS* 23, 5089–5110: static attributes as LSTM inputs.
- Hochreiter & Schmidhuber (1997), *Neural Computation* 9(8): the LSTM.
- Nash & Sutcliffe (1970), *J. Hydrology* 10(3): NSE.
- Moriasi et al. (2007), *Trans. ASABE* 50(3): PBIAS.
- Manning (1891) and Chow, Maidment & Mays (1988), *Applied Hydrology*: travel time.

Exploration notebooks are never imported; anything reused moves into `src/`. Name them `YYYY-MM-DD_<topic>.ipynb`.
