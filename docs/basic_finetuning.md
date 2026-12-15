# Fine-tuning the regional LSTM for each gauge: full and head-only

This note explains two ways of adapting the regional Krishna model to a single gauge, and the maths behind them. It
assumes you know hydrology and have met the LSTM, but not that you know machine learning well.

- **Full fine-tuning:** every weight may change. This follows Experiment 3 of Kratzert et al. (2018).
- **Head-only fine-tuning:** the LSTM stays as it is, and only its output layer changes.

The runs have not been made yet, so there are no results here.

Code: [src/experiments/basic_finetune/](../src/experiments/basic_finetune/)

---

## 1. The idea

The regional model learned from 30 gauges at once. It knows in general how rain becomes runoff in the basin, but it
treats every gauge alike: it has no catchment attributes, so it cannot tell one gauge from another. Fine-tuning takes
this model as a starting point and continues training on one gauge's own record.

```
            regional LSTM (trained on 30 gauges together)
                              |
              copy it once for each gauge
                              |
            +-----------------+-----------------+
            |                                   |
     FULL fine-tuning                  HEAD-ONLY fine-tuning
     LSTM          trains              LSTM          frozen
     output layer  trains              output layer  trains
     268,545 weights                   257 weights
```

Comparing the two answers a hydrological question: **does a gauge need a different catchment memory, or only a
different way of reading the memory the region already has?**

---

## 2. The model

For each day the model reads the last 365 days of rain, maximum and minimum temperature, and potential
evapotranspiration. It works in two steps.

**Step 1: the LSTM keeps a memory.** It has 256 memory cells, which behave a little like 256 small stores. Each day,
every cell keeps part of its old content and adds something new:

$$c_t = f_t \cdot c_{t-1} + i_t \cdot g_t$$

| symbol | meaning | hydrological picture |
|---|---|---|
| $c_t$ | cell content on day $t$ | water held in a store |
| $f_t$ (0 to 1) | share of the old content that is kept | slow or fast recession |
| $i_t \cdot g_t$ | new content added | recharge from today's weather |

The picture is only an analogy: the cells are not real stores and do not conserve mass. After 365 days the LSTM hands
over 256 numbers, $h = (h_1, \dots, h_{256})$, its summary of the state of the catchment.

**Step 2: the output layer (the "head") turns that summary into runoff.**

$$z = w_1 h_1 + w_2 h_2 + \dots + w_{256} h_{256} + b, \qquad q = e^{z}$$

Here $q$ is runoff in mm/day, the $w$'s are 256 weights and $b$ is one number called the bias. The exponential keeps
$q$ positive. Discharge follows from the catchment area $A$ in km²:

$$Q = q \cdot \frac{A}{86.4} \quad \text{(m³/s)}$$

**What each method may change**

| part | numbers | full | head-only |
|---|---|---|---|
| LSTM: what is remembered and for how long | 268,288 | trains | frozen |
| output layer: $w$ and $b$ | 257 | trains | trains |

---

## 3. The maths

### 3.1 What "better" means: NSE

$$\text{NSE} = 1 - \frac{\sum_t (\hat{q}_t - q_t)^2}{\sum_t (q_t - \bar{q})^2}$$

$\hat{q}_t$ is the predicted runoff, $q_t$ the observed runoff and $\bar{q}$ the observed mean. A perfect model scores
1. A model no better than always predicting the mean scores 0.

### 3.2 What training reduces: the NSE\* loss

$$L = \frac{1}{N} \sum_{t=1}^{N} \frac{(\hat{q}_t - q_t)^2}{(s + 0.1)^2}$$

$s$ is the standard deviation of the gauge's training runoff and $N$ the number of days in the batch (256). This is the
loss of Kratzert et al. (2019, Eq. 13), and the one the regional model was trained with. The 0.1 stops the loss from
exploding at gauges whose flow hardly varies.

For a **single** gauge, $s$ is a constant. The loss is then the ordinary mean squared error, which Kratzert et al.
(2018) used, multiplied by a fixed number. Making it smaller is the same as making NSE on the training days larger.

### 3.3 How a weight is updated

For every weight $\theta$, training works out how the loss would change if that weight were nudged (the gradient), then
moves the weight a small step the other way:

$$\theta_{\text{new}} = \theta_{\text{old}} - \eta \, \frac{\partial L}{\partial \theta}$$

$\eta$ is the learning rate, the size of the step. One pass over all the gauge's training days is one **epoch**.

This is the plain form. The code uses AdamW, which also adapts the step size for each weight.

In these terms, the difference between the methods is:

$$\text{full: } \theta = \{\text{LSTM weights}, w, b\} \qquad\qquad \text{head-only: } \theta = \{w, b\}$$

Both start from $\theta = \theta_{\text{regional}}$. With zero epochs, both *are* the regional model.

### 3.4 What changing the output layer does

**Changing $b$ rescales the whole hydrograph.** If $b$ changes by $\Delta b$:

$$q_{\text{new}} = e^{z + \Delta b} = e^{\Delta b} \cdot q_{\text{old}}$$

Every day is multiplied by the same factor, so this corrects volume but not timing.

**Changing $w$ changes how the memory is read.** Some cells respond quickly to rain and others slowly. Giving more
weight to the slow ones raises the baseflow share, for example.

**Neither changes the memory itself.** $h$ is computed by the frozen LSTM, so it stays the same on every day. If a
gauge needs a recession or delay that no mix of the 256 existing cells can produce, head-only cannot create it. Full
fine-tuning can, because it also changes $f_t$, $i_t$ and $g_t$.

The price of that freedom is risk. Full fine-tuning adjusts 268,545 weights on about 3,200 observed days, so it can
start to fit the noise of one record and lose general knowledge from the region. That is why the number of epochs
matters.

---

## 4. A small worked example

Take one day at one gauge:

- predicted runoff $\hat{q} = 4$ mm/day, observed $q = 6$ mm/day
- standard deviation $s = 1.9$, so $(s + 0.1)^2 = 4$

**The loss** is $(4 - 6)^2 / 4 = 1.0$.

**The gradient for $b$.** Since $\hat{q} = e^{z}$, nudging $b$ changes $\hat{q}$ in proportion to $\hat{q}$ itself:

$$\frac{\partial L}{\partial b} = \frac{2(\hat{q} - q)\,\hat{q}}{(s + 0.1)^2} = \frac{2 \times (-2) \times 4}{4} = -4$$

The sign is negative, so raising $b$ lowers the loss. That makes sense: the model predicted too little.

**One plain step** with $\eta = 0.01$: $b$ rises by $0.01 \times 4 = 0.04$.

**The new prediction** is $4 \times e^{0.04} = 4.16$ mm/day, and the loss falls from 1.00 to 0.84.

The same formula shows how far $b$ would have to move to fix a volume error. A model that gives only two thirds of the
observed volume (PBIAS −33 %) needs a factor of 1.5, so $\Delta b = \ln 1.5 = 0.41$.

---

## 5. How long to train each gauge

Too few epochs and the model has not adapted. Too many and it overfits. The right number differs between gauges, so it
is chosen per gauge, as in Kratzert et al. (2018):

1. **Hold out the last training year**, 1994-06-01 to 1995-05-31.
2. Fine-tune on the days before it. After each of epochs 0, 1, 2, …, 20, score NSE on the held-out year.
3. Do this from each of the five regional seeds and average the five curves. One year is noisy, and averaging steadies
   it.
4. Take the epoch with the highest average. **0 is allowed:** it means the regional model is already the best choice.
5. **Start again from the regional weights** and fine-tune on all training years for that many epochs.
6. Predict the test decade once.

```
1985-06        1986-05-31             1994-06        1995-06                       2005-05
   |  warm-up     |   fine-tune           | choose epochs |        test                |
   |  (inputs)    |   (steps 2-4)         | (held out)    |  never used for a choice   |
                  |<------ final fine-tune (step 5) ----->|
```

The chosen number is informative in itself. A gauge with 0 epochs behaves like its region. A gauge that needs many is
unusual, perhaps because it is regulated or much drier.

---

## 6. Our setup next to the paper

| | Kratzert et al. (2018), Experiment 3 | here |
|---|---|---|
| start | regional model trained on all 15 calibration years | regional model trained on all 10 training years |
| what trains | no freezing is mentioned | full: everything; head-only: output layer |
| epochs | 0 to 20 per catchment, median 10 | 0 to 20 per gauge |
| chosen on | a 14-year / 1-year split | the last training year held out |
| loss | mean squared error | NSE\* (the same up to a constant for one gauge) |
| optimiser, learning rate | not stated | AdamW; 1e-4 for full, 1e-3 for head-only |
| network | 2 layers of 20 cells, dropout 10 % | 1 layer of 256 cells, dropout 30 % |
| batch | 512 | 256 |
| models per catchment | 1 | 5, predictions averaged |

Learning rates:

- **Full, 1e-4:** the rate the regional training ended on, so training simply carries on.
- **Head-only, 1e-3:** only 257 weights move, so they need larger steps.
- Neither was tuned. Both lie within the range Ryd & Nearing (2025) searched, 1e-5 to 1e-3.

**Where head-only comes from.** Ryd & Nearing (2025) list "Full" and "Head" as their two fine-tuning options, with the
head being "just a linear layer". The NeuralHydrology tutorial describes training only the output layer as common, and
says there is no general rule for which works better. In machine learning the same idea is called linear probing. Kumar
et al. (2022) found it slightly worse than full fine-tuning on data like the training data, but better when the data
had shifted. Their tests were on images, so for rivers this is a hypothesis to test, not a known result.

---

## 7. Running it

From the repository root, in PowerShell, on a machine with a GPU:

```powershell
$env:PYTHONPATH = "src"
python -m experiments.basic_finetune.full_finetune --allow-data-change
python -m experiments.basic_finetune.head_finetune --allow-data-change
```

`--allow-data-change` is needed because the basin data were rebuilt after the gauge quality check. Since the regional
model was trained, the input scaling has moved by about 0.002 % and the loss weights by up to 0.6 %.

| option | use |
|---|---|
| `--gauges 001-CDBNG --out-dir <folder>` | only some gauges, in a separate folder |
| `--seeds 1 2` | fewer regional seeds |
| `--epochs 10` | the same number for every gauge, no epoch choice |
| `--max-epochs 30` | try more epochs |
| `--lr 5e-4` | another learning rate |

Results go to `outputs/04_krishna/models/basic_finetune_full/` and `basic_finetune_head/`:

| file | content |
|---|---|
| `summary.csv` | per gauge: regional and fine-tuned NSE and PBIAS, and the gain. **Start here** |
| `epochs.csv` | per gauge: the chosen epochs and the validation curve |
| `*_metrics_ens.xlsx`, `*_metrics_seeds.xlsx` | all metrics, for the five-seed average and for each seed |
| `*_predictions.parquet` | daily test predictions |
| `weights/` | the trained weights of each gauge and seed |
| `plots/` | test NSE per gauge, train against test NSE, hydrographs |

### Comparing the models

`compare_runs` compares two runs gauge by gauge and says whether the second is better than the first:

```powershell
cd outputs/04_krishna/models
python -m model.compare_runs local_llstm-h256b256 basic_finetune_full
python -m model.compare_runs regional_llstm_h256b256 basic_finetune_full
python -m model.compare_runs basic_finetune_head basic_finetune_full
```

(Set `PYTHONPATH` to the full path of `src` before changing folder.)

| comparison | if the fine-tuned model wins |
|---|---|
| full against local | knowledge from the region helps a gauge that has its own data |
| full against regional | local adaptation is worth doing |
| full against head-only | the gauge needs a different memory, not just a different reading of it |

If full and head-only tie, prefer head-only: it is simpler and changes 257 numbers instead of 268,545.

Look beyond the median. Report how many gauges got **worse**: Ryd & Nearing (2025) saw this in 22 % of their
model-basin pairs. With three planned tests, also correct the p-values for multiple testing (for example Holm).

**Two warning signs**

- Training NSE rises but test NSE falls: the gauge is overfitting.
- Many gauges choose 20 epochs: the limit is too low, so raise `--max-epochs`.

---

## 8. Limits

- **The regional model has already seen the held-out year.** The paper's regional models were also trained on all
  calibration years. It may favour choosing too few epochs. The test decade is not affected.
- **One validation year is little evidence**, particularly at gauges with few floods that year. One gauge (004-CDBNG)
  has only 199 observed days in it.
- **The learning rates are fixed, not tuned**, and differ between the methods. Part of any difference could come from
  that.
- **Regulated gauges.** No fine-tuning can learn dam operation from weather alone. Report these gauges separately.
- **The local models are not a perfect match.** They use no potential evapotranspiration and were trained before the
  data rebuild. A rerun of two gauges on the new data changed their ensemble test NSE by at most 0.013.
- **Gauges are not independent.** Some lie upstream of others, so the p-values are somewhat optimistic.

---

## References

- Kratzert, F., Klotz, D., Brenner, C., Schulz, K., and Herrnegger, M. (2018). Rainfall-runoff modelling using Long
  Short-Term Memory (LSTM) networks. *Hydrology and Earth System Sciences*, 22, 6005-6022.
  [doi:10.5194/hess-22-6005-2018](https://doi.org/10.5194/hess-22-6005-2018). Full fine-tuning: Sect. 2.5.3.
- Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., and Nearing, G. (2019). Towards learning
  universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets.
  *Hydrology and Earth System Sciences*, 23, 5089-5110.
  [doi:10.5194/hess-23-5089-2019](https://doi.org/10.5194/hess-23-5089-2019). NSE\* loss: Eq. 13.
- Kumar, A., Raghunathan, A., Jones, R., Ma, T., and Liang, P. (2022). Fine-Tuning can Distort Pretrained Features and
  Underperform Out-of-Distribution. *ICLR 2022*. [arXiv:2202.10054](https://arxiv.org/abs/2202.10054).
- NeuralHydrology documentation. [Finetuning tutorial](https://neuralhydrology.readthedocs.io/en/latest/tutorials/finetuning.html).
- Ryd, E., and Nearing, G. (2025). Fine Flood Forecasts: Incorporating local data into global models through
  fine-tuning. [arXiv:2504.12559](https://arxiv.org/abs/2504.12559).
