# LSTM setups: the six experiments

Every setting lives in one file, [configs/experiments.yaml](../configs/experiments.yaml). The runners and
`settings.Config` read their defaults from it, so change a value there and nowhere else. A command-line flag overrides
it for one run, and each run folder keeps a copy of the file and the settings it actually used.

```powershell
venv_pyhydro\Scripts\python -m model.run --basin 04 --model all                          # the six models in turn
venv_pyhydro\Scripts\python -m model.run --basin 04 --model Local-LLSTM Local-DLSTM      # some of them
venv_pyhydro\Scripts\python -m model.run --basin 04 --model all --lr-strategy plateau    # the adaptive learning rate
venv_pyhydro\Scripts\python -m model.compare_experiments --basin 04                      # tables of all six
```

## 1. Models and baselines

| Model | Role | One model is | Nodes | Loss | Output head, init | Statics |
|---|---|---|---|---|---|---|
| Local-LLSTM | **Baseline 1** | one per gauge | the watershed | `nse` | exp, PyTorch | none |
| Local-DLSTM | discretized approach | one per gauge | its mini-catchments | `nse` | exp, PyTorch | 7 |
| Regional-LLSTM | regional standard approach | one for all gauges | the watersheds | `nse_star` | exp, PyTorch | 6 |
| Regional-DLSTM | regional discretized approach | one for all gauges | their mini-catchments | `nse_star` | exp, PyTorch | 7 |
| Regional-EA-LSTM-Lumped | **Baseline 2** | one for all gauges | the watersheds | `nse_star` | linear, Kratzert | 6 |
| Regional-EA-LSTM-Discretized | discretized approach | one for all gauges | their mini-catchments | `nse_star` | linear, Kratzert | 7 |

- **Baseline 1: Local-LLSTM → Local-DLSTM.** What the discretization adds to a standard LSTM.
- **Baseline 2: Regional-EA-LSTM-Lumped → Regional-EA-LSTM-Discretized.** Whether it also improves an architecture from
  the literature (EA-LSTM, Kratzert et al. 2019, HESS 23, 5089–5110).
- **What a pair shows.** Both models of a pair share the network, head, initialisation, loss and training. They differ
  in the discretization and in `relative_travel_time`, which only exists for mini-catchments.
- **LSTM against EA-LSTM** is not a test of the architecture alone: the head and the initialisation differ too.
- The EA-LSTM's statics set its input gate only. The other models get them appended to the inputs of every day.

## 2. Data

| Setting | Value |
|---|---|
| Train | 1985-06-01 – 2000-05-31 (15 years). The first 364 days only fill input windows, so 1986-05-31 is the first target |
| Test | 2000-06-01 – 2010-05-31 (10 years), predicted once after training |
| Validation set | none: the checkpoint and the adaptive learning rate use training scores |
| Gauges | status "ok" and observed on more than 80 % of the days 1985-06-01 – 2010-05-31 |
| Dynamic features | `precipitation`, `tmin`, `tmax`, `PET` |
| Static features | topo: `area_km2`, `elev_mean`, `slope_mean`, `longest_flowpath_km`, `drainage_density`, `relative_travel_time`; land: `curve_number` |
| Scaling | StandardScaler fitted on training days; statics across the nodes |

**Choosing features.** `features` holds the selection shared by all models. `static_features` maps a category (topo,
clim, land, soil, geol, anth) to a list of columns or to `"all"`, which takes every numeric column without gaps. A
model's own entry can replace `dynamic_features` or `static_features`, or drop columns with `exclude_static`.

- The lumped regional models exclude `relative_travel_time`: it is 0 for every whole watershed.
- Local-LLSTM has no statics: with one node, every scaled static is 0.
- Before training, each run checks that the configured columns exist and stops with the missing names if not.

## 3. Training, the same for all six

| Setting | Value |
|---|---|
| Epochs, sequence length, batch size | 45, 365 days, 256 |
| LSTM | 1 layer of 256, dropout 0.4, initial forget-gate bias 5 |
| Optimizer | Adam, no weight decay, gradient norm clipped at 1 |
| Seeds | 1–5, scored one by one and as an ensemble (the mean of their predictions) |
| Weights scored on test | the epoch with the best training score (`checkpoint: best_train`), or the last epoch (`final`). Both are saved |
| `monitor` | `median_nse` (default): median over gauges of the training NSE; for a local model, its gauge's NSE. `nse_star`: 1 − the NSE\* loss over all training days |

A batch is 256 target days for a local model and 256 (gauge, day) pairs for a regional one. The discretized models may
run a batch in chunks to fit in memory (`memory`); the gradients add up to the whole batch's.

## 4. Learning rate

Both strategies use the same three rates, `learning_rate.stages`. Set `learning_rate.strategy` or pass `--lr-strategy`.

| Strategy | 1e-3 | 5e-4 | 1e-4 |
|---|---|---|---|
| `fixed` (default) | epochs 1–15 | epochs 16–30 | epochs 31–45 |
| `plateau` | from the start | after 10 epochs in a row without improvement | after 10 more |

- An improvement is a gain of more than 0.001 in the monitored score over the last score that counted as one.
- Each reduction resets the count. 1e-4 is the last rate.
- The monitored score is a **training** score, which tends to keep rising. The plateau strategy may therefore reduce the
  rate late or never within 45 epochs. `lr_changes` in each `_summary.json` shows what happened.

## 5. Outputs

Each run writes to `outputs/<basin>/models/<Model>_<strategy>[_<run tag>]/`. Local models put the per-seed files in
`gauges/<code>/`.

| File | Content |
|---|---|
| `*_metrics_seeds.xlsx`, `*_metrics_ens.xlsx` | train and test NSE, NSE\*, MAE and PBIAS per gauge ([how to read them](metrics_interpretation.md)) |
| `*_S<seed>_best.pt`, `*_S<seed>_final.pt` | weights of the best training epoch and of the last one |
| `*_S<seed>_history.csv` | per epoch: learning rate, training scores, whether it was the best so far |
| `*_S<seed>_summary.json` | best epoch, checkpoint file, epochs at which the learning rate changed, features used |
| `training_config.json`, `experiments.yaml` | the settings used, and the central file as it was |

## Older outputs on disk

`outputs/04_krishna/models/regional_seq/` was produced by an **earlier version of the code** and doesn't match
the settings above. Its `LLSTM-regional-seq_config.json` records hidden size 32, a head of `[32]` (one ReLU layer),
forget bias 3.0, a constant learning rate of 5e-4, weight decay 1e-3, and the inputs prcp, tavg and pet. Rerun it
before comparing it with the current runs.
