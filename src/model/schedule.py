"""Learning rate, best checkpoint and record of one training run, shared by the training loops of every model.

Two learning-rate strategies (`Config.lr_strategy`) step through the same rates, the values of `Config.lr_schedule`
in order (1e-3 -> 5e-4 -> 1e-4); there is no reduction factor:

    fixed     each rate starts at its epoch of `lr_schedule` (1, 16, 31)
    plateau   the next rate starts after `plateau_patience` epochs in a row without improvement of the monitored score.
              An improvement is a gain of more than `plateau_delta` over the last score that counted as one. A
              reduction resets the counter; the last rate is the minimum

The monitored score (`Config.monitor`, higher is better) comes from the training days: "median_nse", the median over
gauges of the training NSE (one gauge: its NSE), or "nse_star", 1 - the NSE* loss over every training day.
The best checkpoint is the epoch with the highest score, whatever the learning rate does and without `plateau_delta`.
"""
import json

import numpy as np
import torch


def lr_at(schedule, epoch):
    """The learning rate of 1-based `epoch`: the value of the largest schedule key <= epoch."""
    return schedule[max(k for k in schedule if k <= epoch)]


class FixedSchedule:
    def __init__(self, cfg):
        self.schedule = cfg.lr_schedule

    def lr(self, epoch):
        """The rate `epoch` (1-based) trains with."""
        return lr_at(self.schedule, epoch)

    def observe(self, score):
        """The monitored score after an epoch: not used."""


class PlateauSchedule:
    def __init__(self, cfg):
        self.stages = [cfg.lr_schedule[epoch] for epoch in sorted(cfg.lr_schedule)]
        self.patience, self.delta = cfg.plateau_patience, cfg.plateau_delta
        self.stage, self.reference, self.waited = 0, -np.inf, 0

    def lr(self, epoch):
        """The rate the next epoch trains with."""
        return self.stages[self.stage]

    def observe(self, score):
        """The monitored score after an epoch; NaN counts as no improvement."""
        if score > self.reference + self.delta:
            self.reference, self.waited = score, 0
            return
        self.waited += 1
        if self.waited >= self.patience and self.stage < len(self.stages) - 1:
            self.stage, self.waited = self.stage + 1, 0


SCHEDULES = {"fixed": FixedSchedule, "plateau": PlateauSchedule}


def make_schedule(cfg):
    return SCHEDULES[cfg.lr_strategy](cfg)


def eval_due(epoch, epochs, every):
    """Score the training days on every `every`-th epoch and always after the last one (`every` = 0: the last only).
    Eval mode draws no random numbers, so skipping it leaves the weights unchanged."""
    return epoch == epochs or (every > 0 and epoch % every == 0)


class TrainingMonitor:
    """Follows one training run: `start(epoch)` gives the learning rate, `end(epoch, score, model)` records the
    training score, `finish(model)` loads the weights to be scored (`cfg.checkpoint`) into the model."""

    def __init__(self, cfg):
        self.cfg, self.schedule = cfg, make_schedule(cfg)
        self.best_epoch, self.best_score = None, -np.inf
        self.best_state = self.final_state = None
        self.last_epoch, self.lr, self.lr_changes = 0, None, []

    def start(self, epoch) -> float:
        lr = self.schedule.lr(epoch)
        if self.lr is not None and lr != self.lr:
            self.lr_changes.append({"first_epoch": epoch, "from": self.lr, "to": lr})
            print(f"  epoch {epoch:3d} | lr {self.lr:.1e} -> {lr:.1e} ({self.cfg.lr_strategy})")
        self.lr, self.last_epoch = lr, epoch
        return lr

    def end(self, epoch, score, model) -> dict:
        """-> the history columns of this epoch. `score` is NaN on an epoch that was not scored."""
        improved = bool(score > self.best_score)
        if improved:
            self.best_epoch, self.best_score, self.best_state = epoch, float(score), _cpu_state(model)
        self.schedule.observe(score)
        return {"lr": self.lr, "lr_reduced": bool(self.lr_changes and self.lr_changes[-1]["first_epoch"] == epoch),
                "monitor_score": score, "is_best": improved}

    def finish(self, model):
        self.final_state = _cpu_state(model)
        if self.best_state is None:                         # never scored, or NaN throughout
            print("  no finite training score: keeping the final epoch")
        elif self.cfg.checkpoint == "best_train":
            model.load_state_dict(self.best_state)
        return model

    @property
    def scored_epoch(self) -> int:
        """The epoch whose weights `finish` left in the model."""
        best = self.cfg.checkpoint == "best_train" and self.best_epoch is not None
        return self.best_epoch if best else self.last_epoch

    def save(self, stem, history, **extra) -> dict:
        """<stem>_best.pt, _final.pt, _history.csv and _summary.json (also returned)."""
        torch.save(self.final_state, f"{stem}_final.pt")
        files = {"final": f"{stem}_final.pt"}
        if self.best_state is not None:
            torch.save(self.best_state, f"{stem}_best.pt")
            files["best"] = f"{stem}_best.pt"
        history.to_csv(f"{stem}_history.csv", index=False)
        scored = "best" if self.scored_epoch == self.best_epoch and "best" in files else "final"
        summary = {"monitor": self.cfg.monitor, "monitored_on": "training days (there is no validation set)",
                   "best_epoch": self.best_epoch,
                   "best_score": self.best_score if self.best_epoch is not None else None,
                   "checkpoint": self.cfg.checkpoint, "scored_epoch": self.scored_epoch,
                   "scored_weights": str(files[scored]), "epochs": self.last_epoch,
                   "lr_strategy": self.cfg.lr_strategy, "lr_changes": self.lr_changes, "final_lr": self.lr, **extra}
        with open(f"{stem}_summary.json", "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, default=str)
        return summary


def _cpu_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
