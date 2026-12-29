"""Train on 365-day input windows (sequence-to-one) with minibatches; keep the best validation checkpoint.

A sample is one target day d: the forcing of days d - L + 1 .. d (L = `seq_length`; the target day's own forcing
included) of every unit -> the gauge discharge on day d. Every sample starts from a fresh LSTM state.
Each epoch shuffles the observed training days and takes one Adam(W) step per `batch_size` days (weight decay
`cfg.weight_decay`, 0 = plain Adam), clipping the gradient norm at `cfg.gradient_clip_norm`. The learning rate
follows `cfg.lr_schedule` (Kratzert et al. 2019: 1e-3, 5e-4 from epoch 11, 1e-4 from epoch 26).
`loss_function` trains the weights ("nse" = MSE / training variance, i.e. MSE on standardised discharge).
`fit` (notebooks) evaluates train + validation days after each epoch and keeps the best checkpoint by
`checkpoint_metric`, with early stopping; `fit_fixed_epochs` (the runners) has no validation set and keeps the
final epoch. The test years are never run in training.
Runs on the GPU when torch sees one, else on the CPU.

Memory: a training step of B days runs N_units x B sequences through the LSTM, more than the GPU holds for a gauge
with many units. `train_step` therefore splits the batch into day-chunks of `chunk_days` and accumulates each chunk's
gradient weighted by its share of the batch before the one optimiser step: the losses are means over the batch days,
so the gradient equals that of the whole batch (only the dropout draws differ). Days, not units, are split, so every
day's gauge sum stays whole. `limit_gpu_memory` caps this process's GPU memory so a reserve stays free for others;
`plan_chunk_days` measures what a sequence costs and picks the largest chunk that fits; an out-of-memory step is
redone with half the chunk.
"""
import gc
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .metrics import CHECKPOINT_METRICS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PREDICT_SEQUENCES = 512             # (unit, day) sequences per eval batch: ~0.9 GB peak at hidden 256 (4096: ~7 GB);
                                    # small also keeps each GPU call short (Windows TDR)

LOSSES = {
    "mae": lambda pred, obs, mask: ((pred - obs).abs() * mask).sum() / mask.sum(),
    "mse": lambda pred, obs, mask: (((pred - obs) ** 2) * mask).sum() / mask.sum(),
    # MSE on sqrt(Q + 1): targets the mean like MSE, but one monsoon peak cannot dominate a batch
    "sqrt_mse": lambda pred, obs, mask: (((pred + 1).sqrt() - (obs + 1).sqrt()) ** 2 * mask).sum() / mask.sum(),
}


def windows(dynamic, days, seq_length):
    """dynamic [N, T, F], target days [B] -> input windows [N, B, L, F]: days d - L + 1 .. d for each d."""
    offsets = torch.arange(-seq_length + 1, 1, device=dynamic.device)
    return dynamic[:, days[:, None] + offsets]


def predict(model, inputs, days=None):
    """Eval-mode prediction for target `days` (default: every day with a full input window)
    -> (gauge Q [T], contributions [N, T]) in m3/s, NaN on days not predicted."""
    n_units, n_days, _ = inputs.dynamic_tensor.shape
    first = inputs.seq_length - 1                                 # the first day with a full window
    days = np.arange(first, n_days) if days is None else np.asarray(days)
    assert days.min() >= first, "a target day has no full input window"
    device = next(model.parameters()).device
    dynamic, static = inputs.dynamic_tensor.to(device), inputs.static_tensor.to(device)
    q_gauge, contribution = np.full(n_days, np.nan), np.full((n_units, n_days), np.nan)
    model.eval()
    with torch.no_grad():
        for batch in np.array_split(days, max(1, int(np.ceil(len(days) * n_units / PREDICT_SEQUENCES)))):
            q, c = model(windows(dynamic, torch.from_numpy(batch).to(device), inputs.seq_length), static)
            q_gauge[batch], contribution[:, batch] = q.cpu().numpy(), c.cpu().numpy()
    return q_gauge, contribution


def lr_at(schedule, epoch):
    """The learning rate of 1-based `epoch`: the value of the largest schedule key <= epoch."""
    return schedule[max(k for k in schedule if k <= epoch)]


def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def eval_due(epoch, epochs, every):
    """Fixed-epoch runs: score the training days on every `every`-th epoch and always after the last one
    (`every` = 0: the last only). Eval mode draws no random numbers, so skipping it leaves the weights unchanged."""
    return epoch == epochs or (every > 0 and epoch % every == 0)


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


GIB = 2 ** 30
CHUNK_SAFETY = 0.8                  # use at most this share of the free budget for one chunk's activations
DRIVER_MARGIN = GIB // 4            # GPU memory the driver takes outside torch's cap (kernels loaded lazily)
GUARD_MARGIN = GIB // 8             # extra cut when the guard lowers the cap, so it does not trip again at once
MIN_CAP = GIB // 2                  # the guard never caps the run below this
_guard = {"reserve": None, "cap": None, "total": None}   # set by limit_gpu_memory, lowered by keep_gpu_reserve


def free_gpu_memory():
    """Drop unreferenced tensors and hand the cached GPU blocks back to the driver (other programs can use them)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def limit_gpu_memory(reserve_gb=2.0, max_gb=None):
    """Cap this process's GPU memory so `reserve_gb` of the GPU stays free for other programs -> budget in bytes.
    `max_gb`: use at most this much, so several runs can share the GPU (default: no such limit).

    Loads the CUDA context, cuBLAS and cuDNN first (a tiny LSTM step) so they are counted, then caps the caching
    allocator at (memory free now - reserve - DRIVER_MARGIN). Past the cap torch raises a recoverable
    OutOfMemoryError instead of letting Windows spill into system RAM. The cap is a start: other programs and lazily
    loaded kernels change what is free, so `train_step` checks the real free memory after every step
    (`keep_gpu_reserve`) and lowers the cap when it is short. None on the CPU."""
    if DEVICE.type != "cuda":
        return None
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")    # as local.seed_everything: before cuBLAS starts
    lstm = nn.LSTM(4, 8, batch_first=True).to(DEVICE)
    lstm(torch.zeros(2, 3, 4, device=DEVICE))[0].sum().backward()
    del lstm
    free_gpu_memory()
    free, total = torch.cuda.mem_get_info()
    budget = free - int(reserve_gb * GIB) - DRIVER_MARGIN
    if max_gb is not None:
        budget = min(budget, int(max_gb * GIB))
    if budget < GIB:
        raise SystemExit(f"only {free / GIB:.1f} GB of GPU memory free: cannot keep {reserve_gb} GB free and train")
    torch.cuda.set_per_process_memory_fraction(budget / total)
    _guard.update(reserve=int(reserve_gb * GIB), cap=budget, total=total)
    print(f"GPU memory: {total / GIB:.1f} GB, {free / GIB:.1f} GB free; this run capped at {budget / GIB:.1f} GB "
          f"so {reserve_gb:.1f} GB stays free (checked after every training step)")
    return budget


def keep_gpu_reserve(chunk_days):
    """After a training step: if the GPU has less free memory than the reserve, release torch's cached blocks,
    lower the cap by the shortfall and shrink the chunk in proportion -> the chunk size to use next."""
    reserve, cap = _guard["reserve"], _guard["cap"]
    if reserve is None:
        return chunk_days
    free = torch.cuda.mem_get_info()[0]
    if free >= reserve:
        return chunk_days
    new_cap = max(MIN_CAP, cap - (reserve - free) - GUARD_MARGIN)
    torch.cuda.empty_cache()
    if new_cap < cap:                                    # at MIN_CAP already: only the cache release above
        torch.cuda.set_per_process_memory_fraction(new_cap / _guard["total"])
        _guard["cap"] = new_cap
        chunk_days = max(1, int(chunk_days * new_cap / cap))
        print(f"  GPU free {free / GIB:.2f} GB < {reserve / GIB:.1f} GB reserve: cap {cap / GIB:.1f} -> "
              f"{new_cap / GIB:.1f} GB, {chunk_days} days per chunk")
    return chunk_days


def plan_chunk_days(model, inputs, cfg, budget_bytes=None):
    """The most target days per chunk (<= batch_size) whose training forward + backward fits the GPU budget.

    Measures the peak memory of one training step on a small probe chunk, per (unit, day) sequence. The random
    state is restored and the probe's gradients dropped, so the probe leaves `model` and the run unchanged.
    batch_size on the CPU or without a budget."""
    if DEVICE.type != "cuda" or budget_bytes is None:
        return cfg.batch_size
    if _guard["cap"] is not None:                        # the guard may have lowered the cap since it was set
        budget_bytes = min(budget_bytes, _guard["cap"])
    n_units = inputs.dynamic_tensor.shape[0]
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    model.to(DEVICE).train()
    dynamic, static = inputs.dynamic_tensor.to(DEVICE), inputs.static_tensor.to(DEVICE)
    days = torch.arange(cfg.seq_length - 1, inputs.dynamic_tensor.shape[1], device=DEVICE)
    probe = int(max(1, min(cfg.batch_size, len(days), 256 // n_units)))  # ~256 sequences: small, yet measurable
    free_gpu_memory()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    q_gauge, _ = model(windows(dynamic, days[:probe], cfg.seq_length), static)
    q_gauge.sum().backward()
    per_sequence = (torch.cuda.max_memory_allocated() - base) / (probe * n_units)
    del q_gauge, dynamic, static
    model.zero_grad(set_to_none=True)
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state_all(cuda_rng)
    free_gpu_memory()
    room = budget_bytes - torch.cuda.memory_allocated()
    chunk_days = int(np.clip(CHUNK_SAFETY * room // (per_sequence * n_units), 1, cfg.batch_size))
    print(f"memory plan: {n_units} units, {per_sequence / 2 ** 20:.2f} MB per (unit, day) sequence -> "
          f"{chunk_days} days per chunk ({int(np.ceil(cfg.batch_size / chunk_days))} chunk(s) per "
          f"{cfg.batch_size}-day step)")
    return chunk_days


def train_step(model, dynamic, static, target_cms, batch, cfg, loss_function, optimizer, chunk_days):
    """One optimiser step on the target days `batch`, accumulated over day-chunks of `chunk_days`
    -> the chunk size for the next step (halved after each out-of-memory, down to 1 day; shrunk by
    `keep_gpu_reserve` when the GPU's free memory falls below the reserve)."""
    while True:
        try:
            optimizer.zero_grad()
            for chunk in batch.split(chunk_days):
                q_gauge, _ = model(windows(dynamic, chunk, cfg.seq_length), static)
                observed = target_cms[chunk]
                loss = loss_function(q_gauge, observed, torch.ones_like(observed))
                if len(chunk) < len(batch):                  # whole batch in one chunk: exactly as before
                    loss = loss * (len(chunk) / len(batch))
                loss.backward()
                del q_gauge, observed, loss
            nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            return keep_gpu_reserve(chunk_days)
        except torch.OutOfMemoryError:
            if chunk_days == 1:
                raise
        # out of memory: clean up here, after the except block has dropped the traceback that holds the tensors
        q_gauge = observed = loss = None
        optimizer.zero_grad(set_to_none=True)
        free_gpu_memory()
        chunk_days = max(1, chunk_days // 2)
        print(f"  out of GPU memory: redoing the step with {chunk_days} days per chunk")


def fit(model, inputs, data, target, cfg, chunk_days=None, budget_bytes=None):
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_at(cfg.lr_schedule, 1), weight_decay=cfg.weight_decay)
    if chunk_days is None:
        chunk_days = plan_chunk_days(model, inputs, cfg, budget_bytes)

    best = {"epoch": -1, "val_score": -np.inf, "val_mae": np.inf, "val_nse": -np.inf, "state": None}
    history = []
    epochs_without_improvement, start_time = 0, time.time()
    print(f"{len(train_days)} training samples ({cfg.seq_length}-day windows ending on the target day), "
          f"batch {cfg.batch_size} ({chunk_days} days per chunk), device {DEVICE}")
    show_score = cfg.checkpoint_metric != "nse"         # NSE already has its own column
    print(f"{'Epoch':>5} | {'Train MAE':>9} | {'Train NSE':>9} | {'Val MAE':>9} | {'Val NSE':>8} | "
          + (f"{'Val ' + selected:>12} | " if show_score else "") + f"{'LR':>8} | {'Time':>6}")
    print("-" * (90 if show_score else 75))

    for epoch in range(cfg.max_epochs):
        set_lr(optimizer, lr_at(cfg.lr_schedule, epoch + 1))          # history epoch is 0-based here
        model.train()
        for batch in train_days[torch.randperm(len(train_days)).to(DEVICE)].split(cfg.batch_size):
            chunk_days = train_step(model, dynamic, static, target_cms, batch, cfg, loss_function, optimizer,
                                    chunk_days)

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
        new_lr = lr_at(cfg.lr_schedule, epoch + 2)      # the rate of the next epoch

        improved = val_score > best["val_score"]
        if improved:
            best = {"epoch": epoch, "val_score": val_score, "val_mae": val_mae, "val_nse": val_nse,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if improved or new_lr != lr or epoch % 10 == 0:
            print(f"{epoch:5d} | {train_mae:9.2f} | {train_nse:9.3f} | "
                  f"{val_mae:9.2f} | {val_nse:8.3f} | "
                  + (f"{val_score:12.3f} | " if show_score else "") + f"{lr:8.1e} | "
                  f"{time.time() - start_time:5.0f}s"
                  f"{' *' if improved else ''}"
                  f"{f'  lr -> {new_lr:.1e}' if new_lr != lr else ''}")
        if epochs_without_improvement >= cfg.early_stop_patience:
            print(f"-- early stopped: no validation {selected} improvement for {cfg.early_stop_patience} epochs")
            break

    model.load_state_dict(best["state"])
    print(f"best epoch {best['epoch']} (by validation {selected} {best['val_score']:.3f}): "
          f"MAE {best['val_mae']:.2f} m3/s, NSE {best['val_nse']:.3f}")
    return model, pd.DataFrame(history)


def accumulate_gradients(model, dynamic, static, target_cms, batch, cfg, loss_function):
    """Backward pass of one batch of target days, in day-chunks of at most `cfg.max_train_sequences` (unit, day)
    sequences. Each chunk's mean loss is weighted by its share of the days, so the summed gradient is the whole
    batch's (dropout masks are drawn per chunk)."""
    limit = cfg.max_train_sequences
    chunk_days = len(batch) if limit is None else max(1, limit // dynamic.shape[0])
    for days in batch.split(chunk_days):
        q_gauge, _ = model(windows(dynamic, days, cfg.seq_length), static)
        observed = target_cms[days]
        loss = loss_function(q_gauge, observed, torch.ones_like(observed))
        (loss * (len(days) / len(batch))).backward()


def fit_fixed_epochs(model, inputs, target, cfg, epochs, verbose=True, chunk_days=None, budget_bytes=None):
    """Train for exactly `epochs` epochs with no validation set; returns (final-epoch model, history).

    Same minibatch loop and learning-rate schedule as `fit` (Adam(W), gradient clipping, `cfg.loss_function`), but
    no early stop and no checkpoint selection: the model returned is the one after the last epoch. Every
    `cfg.train_eval_every` epochs and after the last, the model predicts the training days only (eval mode) for the
    train MAE / NSE of the history (NaN on other epochs); no other split is ever run. History `epoch` is 1-based.
    `chunk_days`: days per gradient-accumulation chunk (None: `plan_chunk_days` within `budget_bytes`, or the whole
    batch without a budget); the history records the chunk used and the peak GPU memory."""
    loss_function = build_loss(cfg, inputs)
    train_mask = target.split_masks["train"]
    train_day_index = np.flatnonzero(train_mask)
    test_mask = target.split_masks.get("test")
    assert test_mask is None or not (train_mask & test_mask).any(), "training days overlap the test split"
    model.to(DEVICE)
    dynamic, static = inputs.dynamic_tensor.to(DEVICE), inputs.static_tensor.to(DEVICE)
    target_cms = inputs.target_tensor.to(DEVICE)
    train_days = torch.from_numpy(train_day_index).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_at(cfg.lr_schedule, 1), weight_decay=cfg.weight_decay)
    if chunk_days is None:
        chunk_days = plan_chunk_days(model, inputs, cfg, budget_bytes)
    if getattr(cfg, "max_train_sequences", None):                   # cap on (unit, day) sequences per chunk
        chunk_days = min(chunk_days, max(1, cfg.max_train_sequences // dynamic.shape[0]))
    on_gpu = DEVICE.type == "cuda"
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()

    history, start_time = [], time.time()
    if verbose:
        print(f"{len(train_days)} training samples | batch {cfg.batch_size} ({chunk_days} days per chunk) | "
              f"seq_length {cfg.seq_length} | {int(np.ceil(len(train_days) / cfg.batch_size))} steps/epoch | "
              f"{epochs} epochs | loss {cfg.loss_function} | lr {cfg.lr_schedule} | weight decay "
              f"{cfg.weight_decay} | device {DEVICE}")
    for epoch in range(1, epochs + 1):
        lr = lr_at(cfg.lr_schedule, epoch)
        if verbose and epoch > 1 and lr != lr_at(cfg.lr_schedule, epoch - 1):
            print(f"  epoch {epoch:3d} | lr -> {lr:.1e}")
        set_lr(optimizer, lr)
        model.train()
        for batch in train_days[torch.randperm(len(train_days)).to(DEVICE)].split(cfg.batch_size):
            chunk_days = train_step(model, dynamic, static, target_cms, batch, cfg, loss_function, optimizer,
                                    chunk_days)

        train_mae = train_nse = np.nan                                  # NaN on epochs not scored
        if eval_due(epoch, epochs, cfg.train_eval_every):
            train_cms, _ = predict(model, inputs, train_day_index)      # training days only
            train_mae, train_nse = mae_and_nse(train_cms, target, "train")
            if verbose:
                print(f"  epoch {epoch:3d} | train MAE {train_mae:9.2f} | train NSE {train_nse:7.3f} | "
                      f"{time.time() - start_time:5.0f}s")
        elif verbose and epoch == 1:
            print(f"  epoch {epoch:3d} | (not scored) | {time.time() - start_time:5.0f}s")
        history.append({"epoch": epoch, "train_mae": train_mae, "train_nse": train_nse,
                        "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - start_time, 1),
                        "chunk_days": chunk_days,
                        "peak_gpu_gb": round(torch.cuda.max_memory_reserved() / GIB, 2) if on_gpu else np.nan})
    return model, pd.DataFrame(history)
