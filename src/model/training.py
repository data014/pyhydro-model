"""Train on 365-day input windows (sequence-to-one) with minibatches; keep the best validation checkpoint.

A sample is one target day d: the forcing of days d - L .. d - 1 (L = `seq_length`) of every unit -> the gauge
discharge on day d, i.e. the day after the last input day. Every sample starts from a fresh LSTM state.
Each epoch shuffles the observed training days and takes one AdamW step per `batch_size` days. After each
epoch the model is evaluated on train + validation days only: the test years are never run in training.
`loss_function` trains the weights; `checkpoint_metric` (NSE, KGE, log-NSE or sqrt-NSE on the validation
days) picks the best epoch and drives early stopping and the learning-rate reduction.
Runs on the GPU when torch sees one, else on the CPU.
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .metrics import CHECKPOINT_METRICS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PREDICT_SEQUENCES = 4096            # (unit, day) sequences per eval batch; small keeps each GPU call short (Windows TDR)

LOSSES = {
    "mae": lambda pred, obs, mask: ((pred - obs).abs() * mask).sum() / mask.sum(),
    "mse": lambda pred, obs, mask: (((pred - obs) ** 2) * mask).sum() / mask.sum(),
    # MSE on sqrt(Q + 1): targets the mean like MSE, but one monsoon peak cannot dominate a batch
    "sqrt_mse": lambda pred, obs, mask: (((pred + 1).sqrt() - (obs + 1).sqrt()) ** 2 * mask).sum() / mask.sum(),
}


def windows(dynamic, days, seq_length, include_target_day=False):
    """dynamic [N, T, F], target days [B] -> input windows [N, B, L, F]: days d - L .. d - 1 for each d
    (d - L + 1 .. d with `include_target_day`)."""
    offsets = torch.arange(-seq_length, 0, device=dynamic.device) + int(include_target_day)
    return dynamic[:, days[:, None] + offsets]


def predict(model, inputs, days=None):
    """Eval-mode prediction for target `days` (default: every day with a full input window)
    -> (gauge Q [T], contributions [N, T]) in m3/s, NaN on days not predicted."""
    n_units, n_days, _ = inputs.dynamic_tensor.shape
    days = np.arange(inputs.seq_length, n_days) if days is None else np.asarray(days)
    assert days.min() >= inputs.seq_length, "a target day has no full input window"
    device = next(model.parameters()).device
    dynamic, static = inputs.dynamic_tensor.to(device), inputs.static_tensor.to(device)
    q_gauge, contribution = np.full(n_days, np.nan), np.full((n_units, n_days), np.nan)
    model.eval()
    with torch.no_grad():
        for batch in np.array_split(days, max(1, int(np.ceil(len(days) * n_units / PREDICT_SEQUENCES)))):
            q, c = model(windows(dynamic, torch.from_numpy(batch).to(device), inputs.seq_length,
                                 inputs.include_target_day), static)
            q_gauge[batch], contribution[:, batch] = q.cpu().numpy(), c.cpu().numpy()
    return q_gauge, contribution


def mae_and_nse(predicted, target, split):
    """MAE (m3/s) and NSE on the observed days of one split."""
    mask = target.split_masks[split]
    observed, simulated = target.observed_cms[mask], predicted[mask]
    mae = float(np.abs(simulated - observed).mean())
    nse = float(1 - ((simulated - observed) ** 2).sum() / ((observed - observed.mean()) ** 2).sum())
    return mae, nse


def build_loss(cfg, inputs):
    """The masked loss named by `cfg.loss_function`."""
    if cfg.loss_function == "nse":
        # 1 - NSE against the variance of the whole training record, not of one batch
        train_var = float(inputs.target_tensor[inputs.train_mask_tensor.bool()].var())
        return lambda pred, obs, mask: (((pred - obs) ** 2) * mask).sum() / mask.sum() / train_var
    assert cfg.loss_function in LOSSES, \
        f"loss_function must be one of {[*LOSSES, 'nse']}, got {cfg.loss_function!r}"
    return LOSSES[cfg.loss_function]


def fit(model, inputs, data, target, cfg):
    """Train `model`; returns (model loaded with its best checkpoint, per-epoch history DataFrame)."""
    loss_function = build_loss(cfg, inputs)
    assert cfg.checkpoint_metric in CHECKPOINT_METRICS, \
        f"checkpoint_metric must be one of {list(CHECKPOINT_METRICS)}, got {cfg.checkpoint_metric!r}"
    checkpoint_metric, selected = CHECKPOINT_METRICS[cfg.checkpoint_metric], cfg.checkpoint_metric.upper()
    model.to(DEVICE)
    dynamic, static = inputs.dynamic_tensor.to(DEVICE), inputs.static_tensor.to(DEVICE)
    target_cms = inputs.target_tensor.to(DEVICE)
    train_days = torch.from_numpy(np.flatnonzero(target.split_masks["train"])).to(DEVICE)
    eval_days = np.flatnonzero(target.split_masks["train"] | target.split_masks["val"])
    val_days = target.split_masks["val"]
    val_observed = target.observed_cms[val_days]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg.lr_reduce_factor, patience=cfg.lr_reduce_patience)

    best = {"epoch": -1, "val_score": -np.inf, "val_mae": np.inf, "val_nse": -np.inf, "state": None}
    history = []
    epochs_without_improvement, start_time = 0, time.time()
    print(f"{len(train_days)} training samples ({cfg.seq_length}-day windows -> next-day Q), "
          f"batch {cfg.batch_size}, device {DEVICE}")
    show_score = cfg.checkpoint_metric != "nse"         # NSE already has its own column
    print(f"{'Epoch':>5} | {'Train MAE':>9} | {'Train NSE':>9} | {'Val MAE':>9} | {'Val NSE':>8} | "
          + (f"{'Val ' + selected:>12} | " if show_score else "") + f"{'LR':>8} | {'Time':>6}")
    print("-" * (90 if show_score else 75))

    for epoch in range(cfg.max_epochs):
        model.train()
        for batch in train_days[torch.randperm(len(train_days)).to(DEVICE)].split(cfg.batch_size):
            q_gauge, _ = model(windows(dynamic, batch, cfg.seq_length, cfg.include_target_day), static)
            observed = target_cms[batch]
            optimizer.zero_grad()
            loss = loss_function(q_gauge, observed, torch.ones_like(observed))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()

        # eval-mode pass over the train + validation days only
        train_val_cms, _ = predict(model, inputs, eval_days)
        train_mae, train_nse = mae_and_nse(train_val_cms, target, "train")
        val_mae, val_nse = mae_and_nse(train_val_cms, target, "val")
        lr = optimizer.param_groups[0]["lr"]            # the rate this epoch trained with
        val_simulated = torch.from_numpy(train_val_cms[val_days])
        val_loss = float(loss_function(val_simulated, torch.from_numpy(val_observed), torch.ones_like(val_simulated)))
        val_score = float(checkpoint_metric(val_observed, train_val_cms[val_days]))
        history.append({"epoch": epoch, "train_mae": train_mae, "train_nse": train_nse,
                        "val_mae": val_mae, "val_nse": val_nse, "val_loss": val_loss,
                        "val_score": val_score, "lr": lr})
        scheduler.step(val_score)
        new_lr = optimizer.param_groups[0]["lr"]

        improved = val_score > best["val_score"]
        if improved:
            best = {"epoch": epoch, "val_score": val_score, "val_mae": val_mae, "val_nse": val_nse,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if improved or new_lr < lr or epoch % 10 == 0:
            print(f"{epoch:5d} | {train_mae:9.2f} | {train_nse:9.3f} | "
                  f"{val_mae:9.2f} | {val_nse:8.3f} | "
                  + (f"{val_score:12.3f} | " if show_score else "") + f"{lr:8.1e} | "
                  f"{time.time() - start_time:5.0f}s"
                  f"{' *' if improved else ''}"
                  f"{f'  lr -> {new_lr:.1e}' if new_lr < lr else ''}")
        if epochs_without_improvement >= cfg.early_stop_patience:
            print(f"-- early stopped: no validation {selected} improvement for {cfg.early_stop_patience} epochs")
            break

    model.load_state_dict(best["state"])
    print(f"best epoch {best['epoch']} (by validation {selected} {best['val_score']:.3f}): "
          f"MAE {best['val_mae']:.2f} m3/s, NSE {best['val_nse']:.3f}")
    return model, pd.DataFrame(history)


def fit_fixed_epochs(model, inputs, target, cfg, epochs, verbose=True):
    """Train for exactly `epochs` epochs with no validation set; returns (final-epoch model, history).

    Same minibatch loop as `fit` (AdamW, gradient clipping, `cfg.loss_function`) but a constant learning rate,
    no early stop and no checkpoint selection: the model returned is the one after the last epoch. After each
    epoch the model predicts the training days only (eval mode) for the train MAE / NSE of the history; no
    other split is ever run. History `epoch` is 1-based (1 .. epochs)."""
    loss_function = build_loss(cfg, inputs)
    train_mask = target.split_masks["train"]
    train_day_index = np.flatnonzero(train_mask)
    test_mask = target.split_masks.get("test")
    assert test_mask is None or not (train_mask & test_mask).any(), "training days overlap the test split"
    model.to(DEVICE)
    dynamic, static = inputs.dynamic_tensor.to(DEVICE), inputs.static_tensor.to(DEVICE)
    target_cms = inputs.target_tensor.to(DEVICE)
    train_days = torch.from_numpy(train_day_index).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    history, start_time = [], time.time()
    if verbose:
        print(f"{len(train_days)} training samples, {epochs} epochs, batch {cfg.batch_size}, device {DEVICE}")
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_days[torch.randperm(len(train_days)).to(DEVICE)].split(cfg.batch_size):
            q_gauge, _ = model(windows(dynamic, batch, cfg.seq_length, cfg.include_target_day), static)
            observed = target_cms[batch]
            optimizer.zero_grad()
            loss = loss_function(q_gauge, observed, torch.ones_like(observed))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()

        train_cms, _ = predict(model, inputs, train_day_index)      # training days only
        train_mae, train_nse = mae_and_nse(train_cms, target, "train")
        history.append({"epoch": epoch, "train_mae": train_mae, "train_nse": train_nse,
                        "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - start_time, 1)})
        if verbose and (epoch == 1 or epoch == epochs or epoch % 10 == 0):
            print(f"  epoch {epoch:3d} | train MAE {train_mae:9.2f} | train NSE {train_nse:7.3f} | "
                  f"{time.time() - start_time:5.0f}s")
    return model, pd.DataFrame(history)
