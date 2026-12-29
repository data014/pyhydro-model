# Reading the metrics files

Every model run writes two Excel files with one row per gauge. All six models (see [LSTM_Setup.md](LSTM_Setup.md))
use the same columns, so their results can be compared directly. This page
explains every column and gives simple rules for reading them.

## Where the files are

| run | folder (in `outputs/<basin>_<name>/models/`) | files |
|---|---|---|
| Local-LLSTM, Local-DLSTM | `Local-LLSTM_<strategy>/`, `Local-DLSTM_<strategy>/` | `LLSTM_metrics_*.xlsx`, `DLSTM_metrics_*.xlsx` |
| Regional-LLSTM, Regional-DLSTM | `Regional-LLSTM_<strategy>/`, `Regional-DLSTM_<strategy>/` | `LLSTM-regional-seq_metrics_*.xlsx`, `DLSTM-regional_metrics_*.xlsx` |
| Regional-EA-LSTM-Lumped, -Discretized | `Regional-EA-LSTM-Lumped_<strategy>/`, `Regional-EA-LSTM-Discretized_<strategy>/` | `EALSTM-regional-lumped_metrics_*.xlsx`, `EALSTM-regional-discretized_metrics_*.xlsx` |

`<strategy>` is the learning-rate strategy, `fixed` or `plateau`; `*` is `seeds` or `ens`. Runs from before
`configs/experiments.yaml` are in `local_…/` and `regional_…/` folders and have no `nse_star` or `scored_epoch`.

Each file has one sheet, `metrics`. The seeds file also has an `errors` sheet if a gauge or seed failed. The cells
of a failed run are empty.

## How the numbers are made

1. Each model is trained once per seed (default seeds 1–5) on the **train** period (1985-06-01 – 2000-05-31) for a
   fixed number of epochs. The epoch with the best training score is kept. There is no validation set.
2. That model then predicts every day of the train period and the **test** period (2000-06-01 – 2010-05-31)
   **once**. The test years are never used to choose anything.
3. The predictions are compared with the observed discharge on days that have an observation.

The **seed ensemble** (`_ens`) is the average of the seeds' *predictions*, scored as if it were one more model. It
is not the average of the seed scores. It is usually a little better than a typical single seed, and it is the
number to quote for "how good is this model on this gauge".

## Column names

```
<split>_<metric>_<seed>          e.g. test_nse_s3, train_pbias_ens
test_<band>_<metric>_<seed>      e.g. test_fhv_nse_s1, test_flv_mae_ens
scored_epoch_<seed>              e.g. scored_epoch_s2
train_hnse_<seed>                e.g. train_hnse_s2
```

- `<split>`: `train` or `test`.
- `<seed>`: `s1` … `s5` are the seeds in the order given to `--seeds`. `ens` is the seed ensemble.
- `<band>`: `fhv` (high flows) or `flv` (low flows), **test period only**.
- Every row starts with `Gauge_ID`, `name` and `area_km2` (km²).

**Seeds file** (`_metrics_seeds.xlsx`), for each seed `s1..sN`:
`train_nse`, `train_nse_star`, `train_mae`, `train_pbias`, `test_nse`, `test_nse_star`, `test_mae`, `test_pbias`,
`test_fhv_nse`, `test_fhv_mae`, `test_flv_nse`, `test_flv_mae`, `scored_epoch`, `train_hnse`.

**Ensemble file** (`_metrics_ens.xlsx`): the same with `_ens`, without the two epochs:
`train_nse_ens`, `train_nse_star_ens`, `train_mae_ens`, `train_pbias_ens`, `test_nse_ens`, `test_nse_star_ens`,
`test_mae_ens`, `test_pbias_ens`, `test_fhv_nse_ens`, `test_fhv_mae_ens`, `test_flv_nse_ens`, `test_flv_mae_ens`.

## The metrics

### NSE: Nash–Sutcliffe efficiency (no unit)

$$\mathrm{NSE} = 1 - \frac{\sum (Q_\text{sim} - Q_\text{obs})^2}{\sum (Q_\text{obs} - \overline{Q_\text{obs}})^2}$$

- **1** is a perfect fit. **0** means the model is no better than always predicting the mean observed flow.
  **Below 0** means it is worse than that.
- Squared errors are dominated by the big flows, so NSE mostly tells you how well the **floods** are reproduced.
- Rule of thumb: above 0.5 is acceptable, above 0.65 is good, above 0.75 is very good (see the table below).

### NSE\*: one minus the NSE\* loss (no unit)

$$\mathrm{NSE}^* = 1 - \frac{1}{n}\sum \frac{(q_\text{sim} - q_\text{obs})^2}{(\sigma_\text{train} + 0.1)^2}$$

- $q$ is the specific discharge (mm/day) and $\sigma_\text{train}$ the standard deviation of the gauge's **training**
  record. The fraction is the regional models' training loss (Kratzert et al. 2019).
- **1** is a perfect fit and higher is better, as for NSE. On the training days it is close to the NSE.
- On the **test** days the two can differ a lot, because NSE\* still divides by the training variability. In a drier
  test period the errors are small against it, so NSE\* can look good while the NSE is poor. Judge models by the NSE.

### MAE: mean absolute error (m³/s)

$$\mathrm{MAE} = \frac{1}{n}\sum |Q_\text{sim} - Q_\text{obs}|$$

- **0** is perfect. It is the typical daily miss, in m³/s.
- It depends on the size of the river: 50 m³/s is a large error on a small stream and a small one on the main stem.
  **Compare MAE for the same gauge only**: train against test, seed against seed, or model against model. Do not
  compare it across gauges.

### PBIAS: percent bias (%)

$$\mathrm{PBIAS} = 100\,\frac{\sum Q_\text{sim} - \sum Q_\text{obs}}{\sum Q_\text{obs}}$$

- **0** is ideal. **Positive** means the model predicts too much water in total, **negative** too little.
- It only measures the total volume, not the timing. A model can have a good PBIAS and still put its floods on the
  wrong days.

### FHV and FLV: high- and low-flow skill (test period only)

The NSE and MAE above, computed only on part of the test days:

- **FHV (high flows)**: test days whose observed flow is at or above the gauge's **98th percentile** of training
  flows, which is the top 2 % (`Config.high_flow_percentile`). It answers: "does the model get the peaks right?"
- **FLV (low flows)**: test days whose observed flow is at or below the gauge's **30th percentile** of training
  flows, which is the bottom 30 % (`Config.low_flow_percentile`). It answers: "does the model get the dry-season
  baseflow right?"

The thresholds come from the training years and are applied to the test years, so a change in the flow regime
between the two periods shows up here.

Reading notes:
- The NSE inside a band is much stricter than the overall NSE, because it is measured against the band's own small
  variance. A **negative `test_flv_nse` is common** even for a good model. Use `test_flv_mae` for low flows first.
- A cell is empty (NaN) when the band has fewer than 2 test days, or when every observed value in it is the same
  (for example a river that is dry at 0 m³/s on every low-flow day).

### scored_epoch: the epoch behind the scores (seeds file only)

- The epoch whose weights made the predictions: the one with the best training score, or the last epoch if
  `checkpoint: final` is set. With the default monitor (`median_nse`) it equals `train_hnse`.

### train_hnse: best training epoch (seeds file only)

- The epoch (1, 2, …) at which the training NSE was highest. It is a diagnostic of the training run, not a score.
- `train_hnse` equal to the last epoch: training was still improving, so more epochs might help.
- `train_hnse` much earlier than the last epoch: later epochs did not improve the fit. The learning rate may be too
  high, or the model may have stopped learning.
- In the regional runs, it is the epoch with the best **median** training NSE over all gauges, so it is the same on
  every row of a seed.

## Empty cells (NaN)

A metric is left empty when:
- the gauge or seed failed (see the `errors` sheet);
- the split or band has fewer than 2 observed days;
- the observed flow is constant over those days, so NSE cannot be computed.

## Simple ratings

For daily discharge these are only a guide. The original ratings (Moriasi et al., 2007) were set for monthly flows,
which are easier to fit than daily ones.

| rating | NSE | PBIAS |
|---|---|---|
| very good | > 0.75 | within ±10 % |
| good | 0.65 – 0.75 | ±10 – ±15 % |
| satisfactory | 0.50 – 0.65 | ±15 – ±25 % |
| unsatisfactory | ≤ 0.50 | beyond ±25 % |

## Common patterns

| what you see | what it usually means |
|---|---|
| `train_nse` much higher than `test_nse` | Overfitting, or the river behaved differently in the test years (new dams, land-use change, gauge changes). |
| `test_nse` close to `train_nse` | The model generalises; the skill is real. |
| Large spread across `test_nse_s1..s5` | Training is unstable for that gauge. Trust `test_nse_ens`, not a single seed. |
| Good `test_nse` but large `test_pbias` | The timing is right but the volume is off, for example a missed abstraction or a rain bias. |
| Good `test_nse` but poor `test_fhv_nse` | The overall shape is fine but the peaks are cut off or too low. |
| Good `test_nse` but large `test_flv_mae` | The floods are fine but the dry-season flow is wrong. |
| Negative `test_nse_ens` | The model is worse than the mean flow. Check the data of that gauge (gaps, a regulated river, a wrong snap). |

## Plots (`plots/` in each run folder)

| file | what it shows | what to look for |
|---|---|---|
| `<label>_test_nse_per_gauge.png` | Bars: ensemble test NSE per gauge, sorted. Dots: single seeds. Right panel: ensemble test PBIAS. | Gauges below the 0.5 line. Wide dot spread means unstable seeds. Long PBIAS bars mean volume errors. |
| `<label>_train_vs_test_nse.png` (basin runners) | One point per gauge: ensemble train NSE (x) against ensemble test NSE (y), with a 1:1 line. | Points far below the line lose their skill in the test years. |
| `<label>_test_nse_map.png`, `test_nse_map.png` | Gauge watersheds coloured by ensemble test NSE. | Whether the poor gauges cluster in one part of the basin. |
| `hydrographs/<label>_<code>_test.png` | The test years: observed (orange), ensemble (blue), the range of the seeds (shaded), rain (grey, from the top). | Missed or late peaks, a wrong baseflow level, and periods where the observations look suspect. |
| `test_nse_cdf.png`, `test_cdf.png` | For each model, the share of gauges (y) with test NSE up to x. | A curve further **right** is the better model. Compare the medians in the legend. |
| `test_nse_vs_area.png` (regional) | Test NSE against catchment area. | Whether small or large catchments are harder. |
| `training_curve.png` (regional) | The training loss and the median training NSE per epoch. | A curve still rising at the end means more epochs might help. |

## Reference

Moriasi, D. N., et al. (2007). Model evaluation guidelines for systematic quantification of accuracy in watershed
simulations. *Transactions of the ASABE* 50(3), 885–900.
