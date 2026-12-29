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

**The setup in one line:** each target day *d* is predicted from the forcing of days *d* − 364 … *d*, the window
ending on the target day itself. Inputs are forcing only, and the splits are hydrological years.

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
features.make_tensors       forcing only (rain, tmax, tmin) -> [N,T,3]; StandardScaler (train days / across nodes)
   ▼
model.build_model           shared LSTM(256), 1 layer, over a 365-day window -> last step -> Linear -> exp -> q_i(d) >= 0
   │                        Q(d) = Σ_i q_i(d)·A_i/86.4
   ▼
training.fit                one sample per training day (window d-364..d -> Q(d)), shuffled minibatches of 256,
   │                        NSE loss, Adam, lr 1e-3 -> 5e-4 -> 1e-4, best checkpoint by val NSE / KGE / ...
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
- **Forcing.** `prcp(mm/day)`, `tmax(C)` and `tmin(C)`, daily from `start_date` 1985-06-01. The record must be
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

The inputs are rain, maximum and minimum temperature (`dynamic_feature_names`), as in Kratzert et al. (2019), who
used prcp, tmin, tmax (plus srad and vp, which the IMD forcing does not have). There are no calendar inputs (no month
or day-of-year cycle, no time trend) and no lags: the LSTM gets seasonality and delays from the 365-day history
itself. Antecedent precipitation indices can be added with `api_k` (used by the regional `api` variant).

**Input window and target** (`seq_length` = 365). For a target day $d$:

$$
\mathbf X_i(d)=\big[\mathbf d_i(d-364),\ \dots,\ \mathbf d_i(d)\big]\ \longrightarrow\ Q(d)
$$

So the window ends on the target day: same-day forcing is an input, as in NeuralHydrology (daily flow responds
to same-day rain). This holds for every model in the repository. Every sample is independent and starts from a
fresh LSTM state.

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
(node, day), next to `target_discharge_cms`, the target whose window ends on that day.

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
\mathbf h_i(d)=\mathrm{LSTM}\big([\mathbf d_i(d-364..d),\ \mathbf s_i]\big)_{\text{last step}},\qquad
q_i(d)=\exp\!\big(\mathrm{head}(\mathrm{dropout}(\mathbf h_i(d)))\big),\qquad
Q(d)=\sum_i q_i(d)\,\frac{A_i}{86.4}
$$

Each (node, target day) pair is one sequence in the LSTM batch. A minibatch of $B$ days therefore holds $N\cdot B$
sequences.

$q_i$ is a yield in mm/day, and 1 mm/day over 1 km² equals 1/86.4 m³/s. The contributions $q_iA_i/86.4$ sum exactly
to $Q$. The lumped model is the same equation with $N=1$.

| knob | default | note |
|---|---|---|
| `hidden_size` | 256 | units per LSTM layer (Kratzert et al.) |
| `num_layers` | 1 | stacked LSTM layers (Kratzert et al.) |
| `head_sizes` | `[]` | one Linear(1) on $\mathbf h$, as in Kratzert et al.; e.g. `[32]` adds Linear → ReLU first |
| `dropout` | 0.3 | on $\mathbf h$, and between the LSTM layers |
| `output_activation` | `exp` | $\mathbf h$ is tanh-bounded, so a linear output would cap peaks; `softplus` is an ablation |
| `initial_forget_bias` | 5 | Kratzert's code; $\sigma(5)=0.993$, a memory half-life of about 100 days at the start |
| output bias at init | $\ln(\bar Q_{\text{train}}/\sum_i c_i)$ | the gauge starts at the training-mean flow ($c_i=A_i/86.4$) |
| `gauge_aggregation` | `area_weighted` | `sum`: $q_i$ in m³/s, $Q=\sum_i q_i$ |

There is no explicit routing. Travel between minis is under about a day, so the 365-day window and
`relative_travel_time` absorb the delay.

## 5. Training

- **Samples.** Every observed training day is one sample: its 365-day window → its discharge. There are about 7300
  for `009-erdbwn`.
- **Minibatches.** Each epoch shuffles the samples into minibatches of `batch_size` (256 days), with one optimiser
  step per minibatch.
- **Loss** over the days $\mathcal T$ of the minibatch (`loss_function`):
  - `nse` (default): $\mathrm{MSE}/\mathrm{Var}(Q_\text{train})$, i.e. the MSE on discharge standardised by the
    training record, which is Kratzert's MSE loss for one basin;
  - `mse`: the MSE in m³/s (the gradient clip then fires on nearly every step);
  - `mae`: $\frac1{|\mathcal T|}\sum|\hat Q-Q|$ in m³/s;
  - `sqrt_mse`, the MSE on $\sqrt{Q+1}$, so one flood cannot dominate a minibatch.
- **Optimiser** (Kratzert et al. 2019, ealstm code).
  - Adam (`AdamW` with `weight_decay` 0), gradient-norm clip 1.0.
  - Learning rate `lr_schedule`: 1e-3 for epochs 1–15, 5e-4 for 16–30, 1e-4 from 31 on (`lr_strategy` `fixed`), or
    the same rates when the validation score stops improving (`plateau`).
  - `fit` stops early after `early_stop_patience` (30) epochs without improvement, or at `max_epochs` (45).
- **Checkpoint** (`fit`, notebooks). After every epoch, the model predicts the train + val days and computes
  `checkpoint_metric` on the validation days; the epoch with the highest score is kept. The same score drives early
  stopping, while `loss_function` still trains the weights. Test is never run during training.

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

## 8. Local runner (every gauge of a basin, several seeds)

`src/model/local.py` runs the pipeline above without a notebook. It has two phases, and each one overwrites
its own outputs in `outputs/<basin_id>_<name>/models/local/`:

```
venv_pyhydro\Scripts\python -m model.local --basin 04 --phase all --start-date 1985-06-01 --threshold 0.8 ^
    --train-start 1985-06-01 --train-end 1996-05-31 --test-start 1996-06-01 --test-end 2006-05-31 ^
    --models LLSTM --epochs 30 --batch-size 256 --seq-length 365 --seeds 1
venv_pyhydro\Scripts\python -m model.local --basin 04 --phase train --models DLSTM --epochs 30 --seeds 1 2 3 4 5 --loss mae
```

| phase | what it does | writes |
|---|---|---|
| `select` | keeps gauges with status `ok` and observed discharge on **more than** `--threshold` (0.8) of the days from `--start-date` (default: the earlier period start) to the later of `--train-end` / `--test-end` | `selected_gauges.csv`, `selection_config.json` |
| `train` | trains each model (`--models`, default LLSTM and DLSTM), selected gauge and seed (`--seeds`, default 1–5) for exactly `--epochs` epochs, then predicts the train and test days once with the weights of the best training epoch | `<MODEL>_metrics_seeds.xlsx`, `<MODEL>_metrics_ens.xlsx`, `plots/`, `training_config.json`, `experiments.yaml`; per run `gauges/<code>/<MODEL>_<code>_S<seed>_…`: `best.pt`, `final.pt`, `history.csv`, `summary.json`, `config.json` |

- **Model and training.** Every setting, period and feature comes from `configs/experiments.yaml`; the values are
  listed in [docs/LSTM_Setup.md](../docs/LSTM_Setup.md). LLSTM has no statics (one node).
- **Options and defaults.** Every model / training option defaults to `settings.Config`, so changing a value there
  changes the runner: `--epochs` (`max_epochs`), `--batch-size`, `--seq-length`, `--hidden-size`, `--num-layers`,
  `--dropout`, `--loss nse|mse|mae` (`loss_function`), `--weight-decay`. The values are printed before training and
  saved in `training_config.json`.
- **Splits.** The default splits are train 1985-06-01 – 2000-05-31 and test 2000-06-01 – 2010-05-31. There is **no
  validation split**. The first training year only feeds the 365-day input windows, so the scored training days are
  1986-05-31 – 2000-05-31. The outlier threshold comes from the training days only, and the test record is not
  outlier-treated. The minimum record (`min_obs_per_split`) is checked on train only.
- **Custom periods.** `--train-start/--train-end/--test-start/--test-end` take any dates, in any order (test before
  train too) and of any length. The record is loaded from `--start-date` (default: the earlier period start) to the
  later period end, and the same window sets the availability check. Its first 364 days only feed the inputs, so set
  `--start-date` one year earlier to score that year too. `--run-tag <tag>` appends the tag to
  the run's folder name instead of overwriting the default folder. Example (swapped periods):
  `--start-date 1985-06-01 --train-start 1996-06-01 --train-end 2006-05-31 --test-start 1986-06-01 --test-end 1996-05-31 --run-tag swap`.
- **Training** (`training.fit_fixed_epochs`). The runner uses the same minibatch loop and learning-rate strategies as
  `fit`, with no early stop. After every epoch the model predicts the training days only; the epoch with the best
  training score is kept, and the `plateau` strategy watches the same score.
- **Evaluation.** After training, each seed's kept model predicts the train and test days **once**, for metrics
  only. The test never drives any choice. The seed ensemble is the mean of the seeds' predictions.
- **Metrics files**, one row per gauge, rewritten after every gauge. `s1..s5` follow the order of `--seeds`. How to
  read every column: [docs/metrics_interpretation.md](../docs/metrics_interpretation.md).
  - `<MODEL>_metrics_seeds.xlsx`, per seed: `train_` / `test_` `nse`, `mae` (m³/s) and `pbias` (%); `test_fhv_` /
    `test_flv_` `nse` and `mae` (NSE and MAE on the test days at or above the gauge's training 98th percentile, or
    at or below its 30th); `train_hnse` (the epoch with the best training NSE). Sheet `errors` if a gauge or seed
    failed. Their cells stay NaN.
  - `<MODEL>_metrics_ens.xlsx`: the same scores for the seed ensemble (`_ens`), without hnse.
- **`plots/`** (150 dpi):
  - `<MODEL>_test_nse_per_gauge.png`: ensemble test NSE per gauge (sorted), with single-seed dots and a PBIAS panel.
  - `<MODEL>_train_vs_test_nse.png`: ensemble train NSE against ensemble test NSE per gauge, with a 1:1 line.
  - `<MODEL>_test_nse_map.png`: gauge watersheds coloured by ensemble test NSE.
  - `hydrographs/<MODEL>_<code>_test.png`: observed against the seed ensemble over the test years, with the seeds'
    min–max band and catchment rain.
  - `test_nse_cdf.png`: CDF of ensemble test NSE for every model with an ensemble file in the folder.
- **Reproducibility.** Each seed seeds Python, numpy and torch, and turns on deterministic torch kernels. Two runs
  with the same arguments give identical results.

### Regional pretraining (`regional`): stage 1 of the regional LSTM

```
venv_pyhydro\Scripts\python -m model.regional --basin 04 --phase all --inputs seq --seeds 1 2 3 4 5
venv_pyhydro\Scripts\python -m model.regional --basin 04 --phase all --inputs api --statics --seeds 1 2 3 4 5
venv_pyhydro\Scripts\python -m model.regional --basin 06 --phase all --inputs seq --epochs 2 --seeds 1   # smoke test
```

This runner trains **one LLSTM shared by every selected gauge of the basin**, which is the pretrained model that
stage 2 fine-tunes per gauge. It takes every option of `model.local` (its `--loss` is replaced by the regional
one), including `--phase select|train|all`, plus `--loss nse_star|mae`, `--inputs seq|api` and `--statics`. Its
defaults come from `configs/experiments.yaml` (model `Regional-LLSTM`), the same as for the other models.

`--inputs` chooses the input logic, and each choice writes to its own folder. Every regional variant reads rain,
tmin, tmax and PET:

| `--inputs` | inputs per target day *d* (all include day *d*'s forcing) | folder, file prefix |
|---|---|---|
| `seq` (default) | a 365-day sequence of rain, tmin, tmax and PET for days *d*−364 … *d*; 4 per step | `models/Regional-LLSTM_<strategy>/`, `LLSTM-regional-seq_*` |
| `api` | `seq` plus 4 antecedent precipitation indices per step; 8 per step | `models/Regional-LLSTM_<strategy>_api/`, `LLSTM-regional-api_*` |

- **API features.** $\mathrm{API}_k(d)=P(d)+k\,\mathrm{API}_k(d-1)$ with $k$ = 0.85, 0.95, 0.98 and 0.995. Their
  half-lives are about 4 days, 2 weeks, 1 month and 4.5 months, so they summarise storm, soil-moisture, seasonal and
  baseflow memory (Kohler & Linsley, 1951). The slowest index reaches beyond the 365-day window. Each index starts
  at the steady state of the first year's mean rain.
- **`--statics`** takes 9 attributes per gauge from `gauges/attributes/` instead of the configured statics. They are standardised across the gauges and
  appended to every input step, as in Kratzert et al. (2019). The run writes to a folder with `_static` appended
  (e.g. `Regional-LLSTM_fixed_api_static/`) and its file prefix gets `-static`. Statics work with any `--inputs`.

  | attribute | file | role |
  |---|---|---|
  | `log10_area_km2` | topo | size and flood damping |
  | `elev_mean`, `slope_mean` | topo | relief and how fast the catchment responds |
  | `drainage_density`, `longest_flowpath_km` | topo | how quickly water reaches the channels and the gauge |
  | `curve_number`, `crops_frac` | land | surface runoff and agricultural land |
  | `soil_awc` | soil | how much water the soil holds |
  | `log1p_storage_mm` (reservoir storage ÷ area) | anth | how strongly dams regulate the river |

  Only fixed catchment properties are used. Climate statistics (`clim.csv`, which spans the test years) and discharge
  signatures (`hydro.csv`, which describe the target) are left out so no test information leaks in. The attribute
  values and the static scaler are saved in `_config.json` for stage 2.

Everything else is the same as the local runner:
- the gauge selection;
- the train and test splits, with no validation set;
- the learning-rate strategy, keeping the epoch with the best training score (median NSE over gauges by default);
- a batch of 256.

Four things differ from the local runners:

- **Scoring.** After training, each seed's kept weights predict the train and test days once. Nothing is chosen
  from the test years (2000-06-01 – 2010-05-31). The metrics files have the
  same columns as the local runner's. `train_hnse` is the epoch with the best **median** training NSE over gauges,
  so it is the same for every gauge of a seed. The test record is not outlier-treated.

- **Gauges as nodes.** Each gauge is loaded as in the local runner, including outliers taken from its own training
  days. The gauges are then stacked as the $G$ nodes of one `DiscretizedLSTM`. Node $g$'s output is its specific
  discharge $q_g$ (mm/day), and $Q_g=q_g A_g/86.4$. The gauge sum is not used. The dynamic scaler is fitted over the
  training days of all gauges.
- **Batches of (gauge, day) pairs.** A batch is 256 pairs drawn from every observed training pair, so one epoch has
  about $G\times$ more steps than a local epoch.
- **NSE\* loss** (Kratzert et al. 2019, the default):
  $\frac1B\sum w_g(\hat q-q)^2$ with $w_g=1/(\sigma_g+0.1)^2$, where $\sigma_g$ is the standard deviation of
  gauge $g$'s training specific discharge. Every gauge weighs the same whatever its size or flow variability, which
  matches the per-gauge NSE that is reported. It is the loss introduced for regional LSTMs across many catchments
  (Kratzert et al. 2019, HESS) and the default in NeuralHydrology (Kratzert et al. 2022, JOSS). `--loss mae` uses MAE
  in m³/s instead, where the large gauges dominate.

The output bias starts at the mean specific yield over the gauges. Outputs go to the folders above,
where every `LLSTM-regional` prefix below becomes `LLSTM-regional-seq` or
`LLSTM-regional-api`. Each run overwrites only its own folder:

| file | content |
|---|---|
| `selected_gauges.csv`, `training_config.json` | the gauge list and the run settings |
| `LLSTM-regional_metrics_seeds.xlsx`, `LLSTM-regional_metrics_ens.xlsx` | one row per gauge, the same columns as the local runner's metrics files (see [docs/metrics_interpretation.md](../docs/metrics_interpretation.md)); sheet `errors` in the seeds file if a seed failed |
| `LLSTM-regional_S<seed>_best.pt` | weights of the best training epoch: scored, and the stage-2 starting point |
| `LLSTM-regional_S<seed>_final.pt` | weights of the last epoch |
| `LLSTM-regional_S<seed>_history.csv` | per epoch: learning rate, loss and the training scores over the gauges |
| `LLSTM-regional_S<seed>_summary.json` | best epoch, learning-rate changes, features |
| `LLSTM-regional_config.json` | the gauges and their areas, the NSE\* weights, the dynamic scaler (`mean`, `scale`), the input names (4 for `seq`, 8 for `api`), `seq_length` and the `Config` |
| `LLSTM-regional_predictions.parquet` | the test days: date, gauge, `scored`, observed, predicted per seed and the ensemble |
| `plots/` | `training_curve` (loss and median training NSE per epoch); test only: `test_metrics_per_gauge` (NSE bars with seed dots, plus PBIAS), `test_cdf` (NSE over gauges), `test_nse_vs_area`, `test_nse_map` (watersheds coloured by test NSE), `test_hydrographs_overview` (the first test year of every gauge), `hydrographs/<code>_test.png` |

**Loading into stage 2.**
1. Drop the `to_cms` buffer from the state dict. Its shape is $[G,1]$ here.
2. Load the rest into a one-gauge LLSTM of the same sizes with `load_state_dict(state, strict=False)`. The
   one-gauge model must use the same input logic as the regional run: the 365-day window of the same inputs (plus
   the API columns for an `api` model).
3. Scale the inputs with the saved regional scaler. Do not refit a scaler on the single gauge.

---

**Key references:**
- Kratzert et al. (2018), *HESS* 22, 6005–6022: LSTM rainfall–runoff.
- Kratzert et al. (2019), *HESS* 23, 5089–5110: static attributes as LSTM inputs, the NSE\* loss.
- Kratzert et al. (2019), *Water Resources Research* 55, 11344–11354: regional LSTMs for ungauged basins.
- Kratzert et al. (2022), *JOSS* 7(71), 4050: NeuralHydrology.
- Addor et al. (2017), *HESS* 21, 5293–5313: CAMELS catchment attributes.
- Kohler & Linsley (1951), *U.S. Weather Bureau Research Paper* 34: antecedent precipitation index.
- Hochreiter & Schmidhuber (1997), *Neural Computation* 9(8): the LSTM.
- Nash & Sutcliffe (1970), *J. Hydrology* 10(3): NSE.
- Moriasi et al. (2007), *Trans. ASABE* 50(3): PBIAS.
- Manning (1891) and Chow, Maidment & Mays (1988), *Applied Hydrology*: travel time.

Exploration notebooks are never imported; anything reused moves into `src/`. Name them `YYYY-MM-DD_<topic>.ipynb`.
