"""Rebuild a finished regional LLSTM run (model.regional) from its folder, for the basemodel check and fine-tuning.

The run folder holds training_config.json (the RegionRunConfig of the run) and <label>_config.json (gauges, NSE*
weights, the dynamic scaler and the full per-gauge Config). From them this module rebuilds exactly the data the
regional model was trained on: the same gauges in the same order (node g of the model is gauge g), the same
outlier treatment, masks and input scaling. It checks the rebuild against the saved scaler, input names and NSE*
weights and stops if anything differs, so a changed default in settings.Config cannot slip in silently.
"""
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch

from model.eval_report import flow_thresholds
from model.features import ModelInputs, make_tensors
from model.regional import (
    INPUT_VARIANTS,
    RegionData,
    RegionRunConfig,
    RegionTarget,
    build_region_model,
    load_region,
    nse_star_weights,
    pair_windows,
)
from model.settings import OUTPUTS_DIR, Config
from model.training import DEVICE

BASEMODEL_NAME = "regional_model_krishna.pt"
DEFAULT_RUN_DIR = OUTPUTS_DIR / "04_krishna" / "models" / "regional_llstm_h256b256"
PREDICT_BATCH = 512                    # sequences per prediction call
# Config fields that name the run rather than shape the data or the model
IDENTITY_FIELDS = {"basin", "station_code", "model_name", "random_seed", "outputs_dir", "unit_level"}


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _normalised(value):
    """JSON round trip: tuples -> lists, int keys -> str, Paths -> str, so saved and rebuilt configs compare."""
    return json.loads(json.dumps(value, default=str))


def model_label(training: dict) -> str:
    return INPUT_VARIANTS[training.get("inputs", "seq")][0] + ("-static" if training.get("statics") else "")


def run_config(run_dir, outputs_dir=OUTPUTS_DIR) -> tuple[RegionRunConfig, dict]:
    """-> (RegionRunConfig of the run, its saved <label>_config.json). Every Config field of the saved run goes
    into config_overrides, so today's settings.Config defaults (e.g. lr_schedule, outlier_action) do not leak in;
    `outputs_dir` is this machine's, not the one in the json."""
    run_dir = Path(run_dir)
    training = read_json(run_dir / "training_config.json")
    saved = read_json(run_dir / f"{model_label(training)}_config.json")
    names = {f.name for f in fields(RegionRunConfig)} - {"outputs_dir", "config_overrides"}
    settings = {k: v for k, v in training.items() if k in names}
    for key in ("train_period", "test_period", "seeds", "models"):
        if key in settings:
            settings[key] = tuple(settings[key])
    overrides = {k: v for k, v in saved["config"].items() if k not in IDENTITY_FIELDS}
    run_cfg = RegionRunConfig(**settings, outputs_dir=Path(outputs_dir), config_overrides=overrides)

    rebuilt = _normalised(vars(run_cfg.gauge_config("LLSTM", "regional", run_cfg.seeds[0])))
    differ = {k: (v, rebuilt.get(k)) for k, v in saved["config"].items()
              if k not in IDENTITY_FIELDS and _normalised(v) != rebuilt.get(k)}
    assert not differ, f"rebuilt Config differs from the saved one: {differ}"
    return run_cfg, saved


@dataclass
class RegionalRun:
    """A finished regional run, reloaded: everything needed to predict or fine-tune any of its gauges."""
    run_dir: Path
    run_cfg: RegionRunConfig
    saved: dict                         # <label>_config.json
    cfg: Config                         # the Config the region was trained with
    data: RegionData
    target: RegionTarget
    inputs: ModelInputs
    weights: np.ndarray                 # [G] NSE* weights
    days: np.ndarray                    # train + test days with a full input window
    test_days: np.ndarray
    thresholds: list                    # per gauge (low, high) flow thresholds, m3/s

    @property
    def label(self) -> str:
        return self.run_cfg.model_label

    @property
    def gauges(self) -> list:
        return list(self.data.unit_ids)

    def seed_file(self, seed) -> Path:
        """The weights the run scored: its best training epoch, or the final epoch (every run before `checkpoint`)."""
        kind = "best" if self.saved["config"].get("checkpoint") == "best_train" else "final"
        return self.run_dir / f"{self.label}_S{seed}_{kind}.pt"


def load_run(run_dir=DEFAULT_RUN_DIR, outputs_dir=OUTPUTS_DIR, allow_data_change=False) -> RegionalRun:
    """Reload the run's data exactly as model.regional.train_region built it, and check it against the saved
    config (gauge order, dynamic input names, scaler, NSE* weights). `allow_data_change`: the pyhydro outputs were
    rebuilt since the regional run (e.g. new gauge coordinates); the scaler and NSE* checks then only report how far
    the refit values moved, and the refit values are used."""
    run_dir = Path(run_dir)
    run_cfg, saved = run_config(run_dir, outputs_dir)
    gauges = list(saved["gauges"])
    data, target, errors = load_region(run_cfg, gauges)
    assert not errors and list(data.unit_ids) == gauges, f"gauges failed to load: {errors}"
    cfg = run_cfg.gauge_config("LLSTM", "regional", run_cfg.seeds[0])
    inputs = make_tensors(data, target, cfg)

    assert inputs.dynamic_names == saved["dynamic_inputs"], \
        f"dynamic inputs {inputs.dynamic_names} differ from the saved {saved['dynamic_inputs']}"
    scaler = saved["dynamic_scaler"]
    weights = nse_star_weights(target, data.unit_area_km2 / 86.4)
    scaler_ok = np.allclose(inputs.dynamic_scaler.mean_, scaler["mean"], rtol=1e-6, atol=1e-6) and \
        np.allclose(inputs.dynamic_scaler.scale_, scaler["scale"], rtol=1e-6, atol=1e-6)
    weights_ok = np.allclose(weights, saved["nse_star_weights"], rtol=1e-4)
    if allow_data_change:
        rel = lambda new, old: float(np.max(np.abs(np.asarray(new) / np.asarray(old) - 1.0)))  # noqa: E731
        print(f"data changed since the regional run (allowed): scaler mean {rel(inputs.dynamic_scaler.mean_, scaler['mean']):.1e}, "
              f"scale {rel(inputs.dynamic_scaler.scale_, scaler['scale']):.1e}, "
              f"NSE* weights {rel(weights, saved['nse_star_weights']):.1e} max relative change; using the refit values")
    else:
        assert scaler_ok, "the refit dynamic scaler differs from the saved one: the input data changed since the regional run"
        assert weights_ok, "NSE* weights differ from the saved ones"

    after_warmup = np.arange(data.n_days) >= cfg.warmup_days
    days = np.flatnonzero(np.isin(data.split_of_day, ["train", "test"]) & after_warmup)
    test_days = days[data.split_of_day[days] == "test"]
    thresholds = [flow_thresholds(target.observed_cms[g], target.split_masks["train"][g],
                                  cfg.low_flow_percentile, cfg.high_flow_percentile) for g in range(data.n_units)]
    print(f"regional run {run_dir.name}: {data.n_units} gauges, inputs {inputs.dynamic_names}, "
          f"scaler and NSE* weights {'match the saved config' if scaler_ok and weights_ok else 'refit (data changed)'}")
    return RegionalRun(run_dir=run_dir, run_cfg=run_cfg, saved=saved, cfg=cfg, data=data, target=target,
                       inputs=inputs, weights=weights, days=days, test_days=test_days, thresholds=thresholds)


def load_basemodel(run: RegionalRun, path) -> torch.nn.Module:
    """The regional DiscretizedLSTM (one node per gauge) with the weights of `path`, on DEVICE, eval mode."""
    model = build_region_model(run.inputs, run.data, run.target, run.cfg)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


_device_cache = {}


def device_inputs(run: RegionalRun) -> tuple[torch.Tensor, torch.Tensor]:
    """(dynamic [G, T, F], static [G, Fs]) on DEVICE, moved once per run."""
    key = id(run.inputs)
    if key not in _device_cache:
        _device_cache.clear()
        _device_cache[key] = (run.inputs.dynamic_tensor.to(DEVICE), run.inputs.static_tensor.to(DEVICE))
    return _device_cache[key]


def predict_gauge(model, run: RegionalRun, g, days, batch=PREDICT_BATCH) -> np.ndarray:
    """Eval-mode discharge (m3/s) of gauge g on `days` -> [T], NaN off `days`."""
    dynamic, static = device_inputs(run)
    to_cms = model.to_cms.squeeze(-1)[g]
    predicted = np.full(run.data.n_days, np.nan)
    days = np.asarray(days)
    model.eval()
    with torch.no_grad():
        for chunk in np.array_split(days, max(1, int(np.ceil(len(days) / batch)))):
            d = torch.from_numpy(chunk).to(DEVICE)
            gauge = torch.full_like(d, g)
            q = model.unit_yield(pair_windows(dynamic, static, gauge, d, run.inputs.seq_length)) * to_cms
            predicted[chunk] = q.cpu().numpy()
    return predicted


def gauge_masks(run: RegionalRun, g) -> dict:
    return {s: run.target.split_masks[s][g] for s in ("train", "test")}
