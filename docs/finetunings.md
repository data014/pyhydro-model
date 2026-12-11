# Fine-tuning the regional LLSTM with gate-wise LoRA adapters

This experiment adds a fourth model to the Krishna (basin 04) comparison: **Regional-Local-Finetuned**. It is the
fine-tuning experiment (E3) of `experiments.md`. Instead of retraining every weight, each gauge gets its own small
LoRA adapter on top of a frozen regional model.

| model | trained on | what is trained |
|---|---|---|
| Local-LLSTM | one gauge | a full LSTM per gauge |
| Local-DLSTM | one gauge, its mini-catchments as nodes | a full LSTM per gauge |
| Regional-LLSTM | all 30 gauges pooled | one shared LSTM |
| **Regional-Local-Finetuned** | the regional model, then one gauge | only the gauge's LoRA adapter |
| **Regional-Local-Finetuned (LoRA+head)** | the regional model, then one gauge | the gauge's LoRA adapter and output head (§1.4) |

The question is whether regional pre-training plus a cheap per-gauge correction beats a local model trained from
scratch (fine-tuned vs local: the value of pre-training), and whether the correction improves on the regional
model (fine-tuned vs regional: the value of local adaptation). See `experiments.md` A.4 for how to read each
outcome.

Code: `src/experiments/finetuning/`. Outputs: `outputs/04_krishna/models/`.

---

## 1. Architecture

```
                 Regional LLSTM  (pre-trained on all 30 gauges)
                               │
          freeze every weight: LSTM, biases, output head
                               │
      ┌───────────────┬────────┴───────┬────────────────┐
   Gauge 1          Gauge 2          ...             Gauge 30
   gate-wise LoRA   gate-wise LoRA                   gate-wise LoRA
   A, B             A, B                             A, B
   own train data   own train data                   own train data
      └───────────────┴────────┬───────┴────────────────┘
                               │
          gauge-specific models = shared basemodel + own adapter
```

### 1.1 The basemodel

The regional LLSTM from `model.regional`, run `outputs/04_krishna/models/regional_llstm_h256b256/`:

| setting | value |
|---|---|
| LSTM | 1 layer × 256 cells, forget-gate bias 5 at init |
| head | dropout 0.3, one Linear layer, `exp` output (specific discharge, mm/day) |
| inputs | 365-day windows of prcp, tmax, tmin, pet (scaled over all gauges' training days) |
| loss | NSE\* (Kratzert et al., 2019): squared error on specific discharge, weighted by 1 / (std_g + 0.1)² |
| training | 30 epochs, batch 256, Adam, lr 1e-3 → 5e-4 (epoch 11) → 1e-4 (epoch 26), final epoch kept |
| nodes | one per gauge; node g turns mm/day into m³/s with A_g / 86.4 |

It was not retrained. The run already has five seeds, and **seed 2** was chosen as the single basemodel:

| seed | train NSE median / mean | test NSE median / mean | final training loss |
|---|---|---|---|
| 1 | 0.716 / 0.718 | 0.379 / 0.209 | 0.256 |
| **2** | 0.740 / **0.738** | 0.428 / **0.383** | **0.240** |
| 3 | **0.766** / 0.736 | 0.389 / 0.318 | 0.242 |
| 4 | 0.712 / 0.700 | 0.436 / 0.367 | 0.264 |
| 5 | 0.746 / 0.726 | **0.450** / 0.369 | 0.250 |

Seed 2 has the best mean training NSE and the lowest final training loss, so it can be chosen without looking at
the test years. It also has the best mean test NSE; seed 5 has the best median test NSE. Since the test NSE was
visible when the seed was picked, the "Regional-LLSTM seed 2" row is slightly favoured; the fine-tuned model is not
tuned on test data in any other way.

`basemodel.py` reloads `LLSTM-regional-seq_S2_final.pt` once, predicts all train and test days, checks that every
gauge's NSE, MAE and PBIAS match the `_s2` columns of `LLSTM-regional-seq_metrics_seeds.xlsx`, and only then copies
the file, unchanged, to **`regional_model_krishna.pt`** in the same folder. The other seed files are left as they are.

### 1.2 Gate-wise LoRA

An LSTM layer stores the weights of its four gates (input i, forget f, cell g, output o) stacked in two matrices:
`W_ih [4H, in]` for the input and `W_hh [4H, H]` for the recurrent state. Each gate of each matrix gets its own
low-rank pair:

```
A_gate  [r, in]          B_gate  [H, r]
W_eff = W + (alpha / r) · [B_i A_i ; B_f A_f ; B_g A_g ; B_o A_o]
```

A separate pair per gate lets an adapter change, for example, only how long the gauge remembers (forget gate) or
only how strongly rain enters storage (input gate). A single pair over the stacked matrix would tie the gates
together.

| hyperparameter | value |
|---|---|
| LSTM layers | 1 (the regional configuration) |
| hidden size | 256 (the regional configuration) |
| LoRA rank r | 8 |
| alpha | 16 (scale alpha / r = 2) |
| LoRA dropout | 0.05 |
| learning rate | 1e-4, constant |
| optimiser | AdamW, weight decay 0.01, gradient clip 1.0 |
| epochs | 30, final epoch kept, no validation set |
| batch | 256 target days |
| trainable | gate-wise A / B only. LSTM weights, LSTM biases and the head are frozen |
| initialisation | A random (Kaiming-uniform), B zero |

**Parameter count.** With 4 inputs, H = 256 and r = 8:
`W_ih`: 4 gates × 8 × (4 + 256) = 8,320; `W_hh`: 4 × 8 × (256 + 256) = 16,384. Total: **24,704 trainable
parameters per gauge**, about 9 % of the frozen basemodel (~268,000).

**Zero start.** B = 0 means the update is zero, so before training every gauge's model is exactly the regional
model. The training log and `adapter_summary.csv` show both scores, so any gain comes from the adapter. A unit test
checks this identity.

**Implementation.** The update is added to the weights and the fused LSTM kernel (`torch._VF.lstm`, the call
`nn.LSTM` makes itself) runs on the result. This keeps cuDNN speed, and gradients reach only A and B.

**LoRA dropout.** In text LoRA, dropout acts on the adapter's input, separately for every sample. Here the update is
merged into the recurrent weights, so that is not possible. Instead, dropout masks whole input columns of A
(p = 0.05) and draws a new mask on every training forward pass. The basemodel keeps its own dropout (0.3 before the
head), active during training as it was in pre-training.

### 1.3 Training one adapter

For gauge g, the trainer:

1. Copies the basemodel, freezes it and attaches fresh adapters (seed 2, so every run is reproducible).
2. Trains on gauge g's observed training days only, 1985-06-01 … 1995-05-31. The first 364 days only fill the
   input window.
3. Uses gauge g's term of the regional NSE\* loss. For one gauge this is the squared error on its specific
   discharge divided by a constant, i.e. an NSE loss, and the same objective the basemodel was trained on.
4. Trains for exactly 30 epochs and keeps the last epoch. No validation set and no checkpoint, the same rule as the
   local runners.
5. Predicts the train and test days once, with the adapter and without it (the plain regional model).

Because the 30 nodes stay in the model, node g's area factor and input scaling are exactly those of pre-training.
The adapter is trained and used only on gauge g's inputs.

### 1.4 Variant: LoRA + head (`--mode lora_head`)

The same gate-wise LoRA adapter, plus the **output head** trained per gauge. The LSTM's own weights and biases stay
frozen. Everything else (data, loss, 30 epochs, lr, seed, gradient clip, evaluation) is identical to §1.3, so the
difference between the two variants is the head alone.

The head of the basemodel is a single linear layer on the last hidden state, followed by `exp`:

```
q_g(t) = exp(W · h_T + b)          W [1, 256], b [1]   → 257 parameters
       = exp(b) · exp(W · h_T)
```

- **b** scales the whole hydrograph by exp(Δb): a gauge-specific volume correction (mainly PBIAS).
- **W** changes how the gauge reads the regional hidden state, e.g. weighting slow (storage, baseflow) against fast
  (quickflow) components. It cannot change what the LSTM remembers; only the LoRA adapter does that.

| setting | value |
|---|---|
| trainable | LoRA A / B (24,704) + head W, b (257) = **24,961 per gauge** |
| head learning rate | 1e-4, the same as A / B |
| head weight decay | **0** (A / B keep 0.01) |
| head initialisation | the regional head, so training starts exactly at the regional model (B = 0) |

**Why no weight decay on the head.** AdamW decay pulls weights toward zero. For A / B that means "back to the
regional model", but for the head it would slowly erase the regional head. The head is therefore in its own AdamW
parameter group with weight decay 0; the fixed 30 epochs limit how far it moves.

**Why not LoRA on the head.** LoRA restricts an update ΔW = B·A to rank r ≪ min(m, n). The head is 1 × 256, so
every update is already rank 1: a LoRA pair there would need 257 numbers for 256 degrees of freedom and constrain
nothing. Training W and b directly is the same model, simpler.

Reading the result: LoRA+head vs LoRA is the value of adapting the readout on top of the dynamics. If LoRA+head
mainly improves PBIAS, the gain is volume; if NSE improves as well, the readout itself differed between gauges.

---

## 2. Periods and inputs (same for all four models)

| | period |
|---|---|
| record loaded | 1985-06-01 … 2005-05-31 |
| train | 1985-06-01 … 1995-05-31 |
| test | 1995-06-01 … 2005-05-31, predicted once after training, never used for a choice |
| gauges | 30 Krishna gauges, status "ok", observed on > 80 % of the days |

**Input difference.** The regional and fine-tuned models read prcp, tmax, tmin **and pet**. The local LLSTM and
DLSTM read prcp, tmax and tmin only. PET is computed from temperature, so it adds little information, but the
comparison is not input-for-input identical.

---

## 3. How to run

From the repository root, with the project environment:

```bash
# 1. test seed 2 once and copy it -> regional_llstm_h256b256/regional_model_krishna.pt
python -m experiments.finetuning.basemodel --seed 2

# 2. one adapter per gauge (GPU strongly recommended)
python -m experiments.finetuning.finetune                     # LoRA only      -> finetuning_lora/
python -m experiments.finetuning.finetune --mode lora_head    # LoRA + head    -> finetuning_lora_head/

# 3. the model table (adds the LoRA+head row when finetuning_lora_head/ has results)
python -m experiments.finetuning.compare
```

The package is not installed, so put `src` on the path first (PowerShell: `$env:PYTHONPATH = "src"`).

Useful options of `finetune`: `--mode lora | lora_head`, `--gauges 001-CDBNG 002-CDBNG` (a subset), `--epochs`,
`--rank`, `--alpha`, `--lora-dropout`, `--lr`, `--weight-decay` (A / B only; the head never decays), `--out-dir`
(for trials, so the main results are not overwritten).
Smoke test: `python -m experiments.finetuning.finetune --gauges 001-CDBNG --epochs 2 --out-dir <scratch folder>`.

**Runtime.** Each gauge has up to about 3,300 observed training days, so one epoch is about 13 steps and 30 epochs
are about 400 steps per gauge. On a CPU (20 threads) one epoch of one gauge took about 100 s, which is about 50 min
per gauge and about 25 h for all 30. Use the GPU machine, where it is a small fraction of that. Loading the 30 gauges
takes a few minutes at the start of each script. `basemodel.py` takes about 15 min on a CPU (one prediction pass
over 30 gauges × 20 years).

Tests: `python -m pytest tests/test_finetuning.py`.

---

## 4. Outputs

In `outputs/04_krishna/models/regional_llstm_h256b256/`:

| file | content |
|---|---|
| `regional_model_krishna.pt` | the basemodel: an unchanged copy of `LLSTM-regional-seq_S2_final.pt` (a state dict) |
| `regional_model_krishna.json` | source file, seed, per-seed summary, result of the check |
| `regional_model_krishna_check.csv` | per gauge: recomputed vs saved train / test NSE, MAE, PBIAS |

In `outputs/04_krishna/models/finetuning_lora/`:

| file | content |
|---|---|
| `LLSTM-regional-lora_metrics_seeds.xlsx` | one row per gauge, eval_report columns (`_s1` = the single run) |
| `LLSTM-regional-lora_metrics_ens.xlsx` | the same scores as `_ens` columns, so every comparison tool reads it |
| `adapter_summary.csv` | per gauge: train / test NSE of the basemodel alone and with its adapter, the gain |
| `adapters/<code>_lora.pt` | the gauge's A / B tensors and LoRA settings |
| `history/<code>.csv` | per-epoch loss and training NSE |
| `LLSTM-regional-lora_predictions.parquet` | test days: observed, regional basemodel, fine-tuned |
| `training_config.json` | settings, basemodel, gauges, periods |
| `plots/` | test NSE per gauge, train vs test NSE, NSE map, basemodel vs fine-tuned test NSE, hydrographs |
| `comparison_krishna.xlsx` (+ `_summary.csv`, `_per_gauge.csv`, `_paired.csv`) | the four-model table |
| `test_nse_cdf_models.png` | CDF of per-gauge test NSE, one line per model |

In `outputs/04_krishna/models/finetuning_lora_head/` (`--mode lora_head`), the same files with the label
`LLSTM-regional-lora-head`:

| file | content |
|---|---|
| `LLSTM-regional-lora-head_metrics_seeds.xlsx` / `_metrics_ens.xlsx` | one row per gauge, eval_report columns |
| `adapter_summary.csv` | per gauge: train / test NSE of the basemodel alone and fine-tuned, the gain |
| `adapters/<code>_lora_head.pt` | `adapter` (A / B tensors), `head` (the gauge's head weights), settings |
| `history/<code>.csv` | per-epoch loss and training NSE |
| `LLSTM-regional-lora-head_predictions.parquet` | test days: observed, regional basemodel, fine-tuned |
| `training_config.json` | settings (`"mode": "lora_head"`), basemodel, gauges, periods |
| `plots/` | as for `finetuning_lora/` |

Loading an adapter:

```python
import torch
from experiments.finetuning.common import load_run, load_basemodel, predict_gauge
from experiments.finetuning.lora import apply_lora, load_adapter

run = load_run()                                            # regional_llstm_h256b256
model = load_basemodel(run, run.run_dir / "regional_model_krishna.pt")
saved = torch.load("outputs/04_krishna/models/finetuning_lora/adapters/001-CDBNG_lora.pt", weights_only=False)
lora = saved["lora"]
model = load_adapter(apply_lora(model, lora["rank"], lora["alpha"], lora["dropout"]), saved["adapter"])
q = predict_gauge(model, run, saved["gauge_index"], run.days)      # m3/s, NaN off the scored days
```

Loading a LoRA + head adapter: the same, from `finetuning_lora_head/adapters/<code>_lora_head.pt`, plus the head:

```python
saved = torch.load("outputs/04_krishna/models/finetuning_lora_head/adapters/001-CDBNG_lora_head.pt",
                   weights_only=False)
lora = saved["lora"]
model = load_basemodel(run, run.run_dir / "regional_model_krishna.pt")
model = load_adapter(apply_lora(model, lora["rank"], lora["alpha"], lora["dropout"]), saved["adapter"])
model.contribution_head.load_state_dict(saved["head"])
```

---

## 5. The comparison table

`comparison_krishna.xlsx` has three sheets:

- **summary**, one row per model: number of gauges; median, mean and quartiles of test NSE; gauges with test
  NSE ≥ 0.5, ≥ 0.7 and < 0; medians of test MAE, |PBIAS|, high-flow NSE and MAE, low-flow MAE and train NSE; the
  median drop from train to test NSE.
- **per_gauge**: test NSE, MAE and PBIAS of every model side by side, and the best model per gauge.
- **paired**: the fine-tuned model against each other model, gauge by gauge (`model.compare_runs`): both medians,
  the number of gauges where the fine-tuned model is better, the paired Wilcoxon p-value and a verdict, for each
  metric.

There are five rows, not four. Regional-LLSTM appears twice: as its 5-seed ensemble (reported the same way as the
local models) and as **seed 2 alone**. Seed 2 is the basemodel the adapters were trained on, so it is the like-for-like
reference for the fine-tuned model:

| comparison | what it isolates |
|---|---|
| Fine-tuned vs Regional seed 2 | the adapter alone: same basemodel, same inputs, one model each |
| Fine-tuned vs Local-LLSTM | pre-training + adapter vs training from scratch on the gauge |
| Fine-tuned vs Regional ensemble | one adapted model vs averaging five regional models |
| LoRA+head vs LoRA | the value of also adapting the output head (§1.4) |

When `finetuning_lora_head/` has results, `compare` adds a sixth row, **Regional-Local-Finetuned (LoRA+head)**,
and the paired sheet gets a `finetuned` column: each fine-tuned variant against every other model, plus LoRA+head
against LoRA. Without those results the table is unchanged.

The local and regional ensembles average five seeds, which usually adds a few hundredths of NSE. A fine-tuned
model that only ties an ensemble can still be the better single model.

**Reading the result.** A difference counts if it is consistent across gauges (wins well above half and a paired
Wilcoxon p < 0.05), not only a shift of the median. Check the per-gauge sheet against `adapter_summary.csv`.
Gauges where the adapter lowers the test NSE while raising the training NSE are over-fitting in 30 epochs. Gauges
the regional model already fits well are typical of the region.

---

## 6. Caveats

- **Fixed 30 epochs, no validation set.** This matches the local runs and keeps the test years clean. It does not
  find the best epoch per gauge. Kratzert et al. (2018) chose the fine-tuning epochs per gauge on a held-out year
  (`experiments.md` E3). That is the natural next variant if some adapters over-fit.
- **One basemodel seed.** The fine-tuned model has no seed ensemble. Training adapters on all five regional seeds and
  averaging would make the comparison with the ensembles fair, at five times the cost.
- **Seed choice.** Seed 2 was picked with its test scores visible; see 1.1.
- **Regulated and nested gauges.** The large Lower Krishna gauges lie below major reservoirs. No adapter of the
  rainfall–runoff LSTM can learn release rules from forcing alone. Report those gauges separately
  (`experiments.md`, "Threats").
- **Input mismatch.** Regional and fine-tuned models use PET and the local models do not (section 2).

## References

- Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR 2022*.
- Kratzert, F., et al. (2018). Rainfall–runoff modelling using Long Short-Term Memory (LSTM) networks. *HESS* 22,
  6005–6022.
- Kratzert, F., et al. (2019). Towards learning universal, regional, and local hydrological behaviors via machine
  learning applied to large-sample datasets. *HESS* 23, 5089–5110.
