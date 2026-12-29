"""The central configuration of the six experiments: configs/experiments.yaml -> one run config per model.

`model_settings(name)` merges the shared blocks with a model's own entry; `build_run_config(name)` turns that into the
run config of the model's runner. settings.Config and the run configs take their defaults from the same file, so no
runner holds a second copy. Unknown keys, models, categories and feature names stop the run.

    name                          runner                     nodes
    Local-LLSTM                   model.local                one gauge, whole watershed
    Local-DLSTM                   model.local                one gauge, its mini-catchments
    Regional-LLSTM                model.regional             every gauge, whole watersheds
    Regional-DLSTM                model.regional_dlstm       every gauge, their mini-catchments
    Regional-EA-LSTM-Lumped       model.ea-lstm-lumped       as Regional-LLSTM, statics -> input gate only
    Regional-EA-LSTM-Discretized  model.ea-lstm-discretized  as Regional-DLSTM, statics -> input gate only
"""
import copy
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from pathlib import Path

import yaml

CONFIG_FILE = Path(__file__).resolve().parents[2] / "configs" / "experiments.yaml"
STATIC_CATEGORIES = ("topo", "clim", "land", "soil", "geol", "anth")
LR_STRATEGIES = ("fixed", "plateau")
MONITORS = ("median_nse", "nse_star")
CHECKPOINTS = ("best_train", "final")
OUTPUTS = ("exp", "linear")
INITS = ("pytorch", "kratzert")
OUTLIER_ACTIONS = ("none", "drop", "clip")
TRAVEL_TIME = "relative_travel_time"


@dataclass(frozen=True)
class ModelSpec:
    """How a model of the file is run: fixed by its architecture, not a setting."""
    module: str                         # its runner, model.<module>
    run_config: str                     # the run-config class there
    unit: str                           # "LLSTM": one node per gauge watershed | "DLSTM": one per mini-catchment
    losses: tuple
    ea: bool = False                    # Entity-Aware LSTM

    @property
    def local(self) -> bool:
        return self.module == "local"

    @property
    def lumped(self) -> bool:
        return self.unit == "LLSTM"


LOCAL_LOSSES = ("nse", "mse", "mae")
LOSS_NAMES = ("nse_star", "mae")        # regional
MODELS = {
    "Local-LLSTM": ModelSpec("local", "LocalRunConfig", "LLSTM", LOCAL_LOSSES),
    "Local-DLSTM": ModelSpec("local", "LocalRunConfig", "DLSTM", LOCAL_LOSSES),
    "Regional-LLSTM": ModelSpec("regional", "RegionRunConfig", "LLSTM", LOSS_NAMES),
    "Regional-DLSTM": ModelSpec("regional_dlstm", "RegionDLSTMRunConfig", "DLSTM", LOSS_NAMES),
    "Regional-EA-LSTM-Lumped": ModelSpec("ea-lstm-lumped", "EALSTMLumpedRunConfig", "LLSTM", LOSS_NAMES, ea=True),
    "Regional-EA-LSTM-Discretized": ModelSpec("ea-lstm-discretized", "EALSTMDiscretizedRunConfig", "DLSTM", LOSS_NAMES,
                                              ea=True),
}
BLOCKS = {
    "data": {"start_date", "train_period", "test_period", "availability_threshold"},
    "training": {"epochs", "seq_length", "batch_size", "hidden_size", "num_layers", "dropout", "weight_decay",
                 "gradient_clip_norm", "initial_forget_bias", "outlier_action", "eval_every", "seeds"},
    "learning_rate": {"strategy", "stages", "fixed", "plateau"},
    "memory": {"gpu_max_gb", "gpu_reserve_gb", "ram_reserve_gb", "local_max_sequences"},
    "features": {"columns", "dynamic_features", "static_features"},
}
OPTIONAL_KEYS = {"features": {"columns"}}         # no features.columns: the feature names are the forcing columns
TOP_KEYS = {*BLOCKS, "monitor", "checkpoint", "models", "comparisons"}
MODEL_REQUIRED = {"loss", "output", "init"}
MODEL_OPTIONAL = {"dynamic_features", "static_features", "exclude_static", "training"}


# ----------------------------------------------------------------------------------------------------------
# reading and checking the file
# ----------------------------------------------------------------------------------------------------------

def check_keys(block, allowed, where, required=()):
    if not isinstance(block, dict):
        raise SystemExit(f"{where}: expected a mapping, got {block!r}")
    unknown = sorted(set(map(str, block)) - set(allowed))
    if unknown:
        raise SystemExit(f"{where}: unknown key(s) {unknown}; choose from {sorted(allowed)}")
    missing = sorted(set(required) - set(block))
    if missing:
        raise SystemExit(f"{where}: missing key(s) {missing}")


def check_choice(value, choices, where):
    if value not in choices:
        raise SystemExit(f"{where}: choose one of {list(choices)}, got {value!r}")


@cache
def _read(path) -> dict:
    """The checked content of the file at `path`."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found")
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    check_keys(content, TOP_KEYS, path.name, required=TOP_KEYS)
    for name, keys in BLOCKS.items():
        check_keys(content[name], keys, f"{path.name}, {name}", required=keys - OPTIONAL_KEYS.get(name, set()))
    rates = content["learning_rate"]
    check_choice(rates["strategy"], LR_STRATEGIES, f"{path.name}, learning_rate.strategy")
    check_choice(content["monitor"], MONITORS, f"{path.name}, monitor")
    check_choice(content["checkpoint"], CHECKPOINTS, f"{path.name}, checkpoint")
    for part, keys in (("fixed", {"start_epochs"}), ("plateau", {"patience", "delta"})):
        check_keys(rates[part], keys, f"{path.name}, learning_rate.{part}", required=keys)
    stages, starts = [float(lr) for lr in rates["stages"]], [int(e) for e in rates["fixed"]["start_epochs"]]
    if len(stages) != len(starts) or starts[0] != 1 or starts != sorted(set(starts)):
        raise SystemExit(f"{path.name}, learning_rate: fixed.start_epochs needs one increasing epoch per stage, from 1")
    if stages != sorted(set(stages), reverse=True) or stages[-1] <= 0:
        raise SystemExit(f"{path.name}, learning_rate.stages: list decreasing rates > 0")
    check_keys(content["models"], MODELS, f"{path.name}, models")
    for name, entry in content["models"].items():
        check_keys(entry, MODEL_REQUIRED | MODEL_OPTIONAL, f"{path.name}, models.{name}", required=MODEL_REQUIRED)
        check_keys(entry.get("training") or {}, BLOCKS["training"], f"{path.name}, models.{name}.training")
    for title, pair in content["comparisons"].items():
        if len(pair) != 2 or not set(pair) <= set(content["models"]):
            raise SystemExit(f"{path.name}, comparisons.{title}: give two of {list(content['models'])}, got {pair}")
    return content


def read_experiments(path=CONFIG_FILE) -> dict:
    """The checked file, as nested dicts (a copy)."""
    return copy.deepcopy(_read(str(path)))


def lr_schedule(content) -> dict:
    """{first epoch: learning rate} of the fixed strategy; its rates in order are the stages of both strategies."""
    rates = content["learning_rate"]
    return {int(e): float(lr) for e, lr in zip(rates["fixed"]["start_epochs"], rates["stages"])}


def _dynamic_columns(names, columns, where) -> list:
    if not names:
        raise SystemExit(f"{where}: list the dynamic features")
    unknown = [n for n in names if n not in columns]
    if unknown:
        raise SystemExit(f"{where}: {unknown} not in features.columns {sorted(columns)}")
    if len(set(names)) != len(names):
        raise SystemExit(f"{where}: a feature is listed twice")
    return [columns[n] for n in names]


def _static_selection(selection, excluded, where) -> dict:
    """{category: [columns] | "all"} without the excluded columns and the empty categories."""
    check_keys(selection, STATIC_CATEGORIES, where)
    chosen = {}
    for category, names in selection.items():
        if names != "all" and not (isinstance(names, list) and len(set(names)) == len(names)):
            raise SystemExit(f"{where}.{category}: give a list of distinct columns or \"all\", got {names!r}")
        names = names if names == "all" else [n for n in names if n not in excluded]
        if names:
            chosen[category] = names
    return chosen


def model_settings(name, path=CONFIG_FILE) -> dict:
    """Every setting of one model: the shared blocks with the model's own entry on top, features resolved to the
    columns of the pyhydro files."""
    content = read_experiments(path)
    if name not in content["models"]:
        raise SystemExit(f"{Path(path).name} has no model {name!r}; choose from {list(content['models'])}")
    spec, entry = MODELS[name], content["models"][name]
    where, shared = f"{Path(path).name}, models.{name}", content["features"]
    check_choice(entry["loss"], spec.losses, f"{where}.loss")
    check_choice(entry["output"], OUTPUTS, f"{where}.output")
    check_choice(entry["init"], INITS, f"{where}.init")
    if not spec.ea and (entry["output"], entry["init"]) != ("exp", "pytorch"):
        raise SystemExit(f"{where}: only the EA-LSTM runners have output linear and init kratzert")
    excluded = tuple(entry.get("exclude_static") or ())
    selection = entry["static_features"] if "static_features" in entry else shared["static_features"]
    statics = _static_selection(selection or {}, excluded, f"{where}.static_features")
    if spec.ea and not statics:
        raise SystemExit(f"{where}: the EA-LSTM's input gate reads only the statics: give it some")
    if spec.local and spec.lumped and statics:
        raise SystemExit(f"{where}: one node per model, so every scaled static is 0: use static_features: {{}}")
    if spec.lumped and TRAVEL_TIME in statics.get("topo", []) or \
            spec.lumped and statics.get("topo") == "all" and TRAVEL_TIME not in excluded:
        raise SystemExit(f"{where}: {TRAVEL_TIME} is 0 for every whole watershed: exclude_static: [{TRAVEL_TIME}]")
    training = {**content["training"], **(entry.get("training") or {})}
    check_choice(training["outlier_action"], OUTLIER_ACTIONS, f"{where}: outlier_action")
    rates, data = content["learning_rate"], content["data"]
    if rates["strategy"] == "plateau" and training["eval_every"] != 1:
        raise SystemExit(f"{where}: the plateau strategy counts epochs, so eval_every must be 1")
    return {
        "start_date": str(data["start_date"]),
        "train_period": tuple(str(d) for d in data["train_period"]),
        "test_period": tuple(str(d) for d in data["test_period"]),
        "availability_threshold": float(data["availability_threshold"]),
        **training, "seeds": tuple(training["seeds"]),
        "lr_strategy": rates["strategy"], "lr_schedule": lr_schedule(content),
        "plateau_patience": int(rates["plateau"]["patience"]), "plateau_delta": float(rates["plateau"]["delta"]),
        "monitor": content["monitor"], "checkpoint": content["checkpoint"], **content["memory"],
        "loss": entry["loss"], "output": entry["output"], "init": entry["init"],
        "dynamic_features": _dynamic_columns(entry.get("dynamic_features") or shared["dynamic_features"],
                                             shared.get("columns") or {n: n for n in entry.get("dynamic_features")
                                                                       or shared["dynamic_features"]},
                                             f"{where}.dynamic_features"),
        "static_features": statics, "exclude_static": excluded}


# ----------------------------------------------------------------------------------------------------------
# run configs
# ----------------------------------------------------------------------------------------------------------

def build_run_config(name, path=CONFIG_FILE, **changes):
    """The run config of model `name` (LocalRunConfig, RegionRunConfig, ...) from the file at `path`; `changes`
    replace fields, e.g. basin="06", lr_strategy="plateau"."""
    s, spec = model_settings(name, path), MODELS[name]
    run_config = getattr(import_module(f"model.{spec.module}"), spec.run_config)
    overrides = {k: s[k] for k in ("lr_schedule", "plateau_patience", "plateau_delta", "gradient_clip_norm",
                                   "initial_forget_bias", "outlier_action")}
    overrides["output_activation"] = s["output"]
    settings = {k: s[k] for k in ("start_date", "train_period", "test_period", "availability_threshold", "epochs",
                                  "batch_size", "seq_length", "hidden_size", "num_layers", "dropout", "weight_decay",
                                  "eval_every", "seeds", "lr_strategy", "monitor", "checkpoint", "static_features",
                                  "exclude_static")}
    settings.update(experiment=name, config_file=Path(path), models=(spec.unit,), config_overrides=overrides,
                    dynamic_feature_names=s["dynamic_features"])
    if spec.local:
        settings["loss_function"] = s["loss"]
        if not spec.lumped:
            overrides["max_train_sequences"] = s["local_max_sequences"]
    else:
        settings["loss"] = s["loss"]
        if not spec.lumped:
            settings.update({k: s[k] for k in ("gpu_max_gb", "gpu_reserve_gb", "ram_reserve_gb")})
    if spec.ea:
        settings["init"] = s["init"]
    return run_config(**{**settings, **changes})
