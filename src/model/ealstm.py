"""Entity-Aware LSTM (Kratzert et al. 2019, HESS 23, 5089-5110) and what its two regional runners share.

The static attributes x_s of a unit (gauge watershed or mini-catchment) set the input gate; the forcing x_d sets the
rest. The gate is one vector per unit, the same on every day of the window:

    i    = sigmoid(W_i x_s + b_i)
    f, o = sigmoid(W x_d(t) + U h(t-1) + b)          g = tanh(W_g x_d(t) + U_g h(t-1) + b_g)
    c(t) = f * c(t-1) + i * g                        h(t) = o * tanh(c(t))

`EALSTM` is the `DiscretizedLSTM` of the other runners with some weights of its nn.LSTM fixed at 0: forcing -> input
gate, h(t-1) -> input gate, statics -> f, g, o. A gradient mask keeps them at 0, so the model is exactly the equations
above, on the same (cuDNN) kernel and with the same inputs [forcing, statics], head and output. The other regional
code (batches, loss, prediction, metrics, plots) runs unchanged.

Runners (one YAML each run, --config; --variant picks the model):
    python -m model.ea-lstm-lumped       one node per gauge watershed, trained by model.regional
    python -m model.ea-lstm-discretized  one node per mini-catchment, trained by model.regional_dlstm

    --variant ealstm              EA-LSTM: statics -> input gate only
    --variant lstm_with_statics   LSTM with statics: statics appended to the inputs of every day (DiscretizedLSTM)
    --variant none                LSTM without statics

YAML (default configs/ealstm_kratzert.yaml, Kratzert et al. 2019 settings; --config for another):
    model:        init (pytorch | kratzert), output (exp | linear); default pytorch, exp when left out
    run:          run-config fields; a command-line flag overrides each
    config:       other settings.Config fields
    lumped:       <variant>: {dynamic: [...], static: {category: [columns]}}
    discretized:  memory: {gpu_reserve_gb, gpu_max_gb, ram_reserve_gb}, <variant>: {dynamic, static}

init kratzert (Kratzert's papercode/ealstm.py and lstm.py): orthogonal input weights, identity recurrent weights, all
biases 0 except the forget gate (initial_forget_bias). output linear: see model.DiscretizedLSTM.
"""
import argparse
from dataclasses import dataclass, field, fields
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from .data import STATIC_CATEGORIES
from .local import parse_args, select_gauges
from .model import DiscretizedLSTM
from .regional import LOSS_NAMES
from .settings import ROOT, Config

CONFIG_FILE = ROOT / "configs" / "ealstm_kratzert.yaml"
VARIANTS = {"ealstm": "EALSTM", "lstm_with_statics": "LSTM-with-statics", "none": "LSTM"}   # variant -> file prefix
INITS = ("pytorch", "kratzert")
OUTPUTS = ("exp", "linear")
MEMORY_FLAGS = ("gpu_reserve_gb", "gpu_max_gb", "ram_reserve_gb")       # discretized only
RUN_KEYS = {"start_date", "train_period", "test_period", "availability_threshold", "epochs", "batch_size",
            "seq_length", "hidden_size", "num_layers", "dropout", "weight_decay", "eval_every", "seeds", "loss",
            "run_tag"}
# settings.Config fields that another block or the runner sets: not allowed in the `config` block
SET_ELSEWHERE = {"basin", "station_code", "unit_level", "model_name", "random_seed", "outputs_dir", "start_date",
                 "end_date", "splits", "max_epochs", "batch_size", "seq_length", "hidden_size", "num_layers", "dropout",
                 "weight_decay", "train_eval_every", "loss_function", "use_static_features", "static_features",
                 "dynamic_feature_names", "api_k", "api_columns", "output_activation"}


class EALSTM(DiscretizedLSTM):
    """DiscretizedLSTM whose input gate reads only the statics, and whose other gates read only forcing and state."""

    def __init__(self, n_dynamic, n_static, hidden_size, num_layers=1, **kwargs):
        if n_static < 1:
            raise ValueError("EA-LSTM needs at least one static feature: its input gate reads nothing else")
        if num_layers != 1:
            raise ValueError("EA-LSTM has one layer: a second one would get no static input gate")
        super().__init__(n_dynamic=n_dynamic, n_static=n_static, hidden_size=hidden_size, num_layers=1, **kwargs)
        self.n_dynamic = n_dynamic
        # nn.LSTM stacks its gates as rows in the order (i, f, g, o); the input columns are [forcing, statics]
        mask_ih = torch.ones_like(self.encoder.weight_ih_l0)
        mask_ih[:hidden_size, :n_dynamic] = 0                                    # forcing -> i
        mask_ih[hidden_size:, n_dynamic:] = 0                                    # statics -> f, g, o
        mask_hh = torch.ones_like(self.encoder.weight_hh_l0)
        mask_hh[:hidden_size] = 0                                                # h(t-1) -> i
        self.register_buffer("mask_ih", mask_ih, persistent=False)               # moves with .to(), not saved
        self.register_buffer("mask_hh", mask_hh, persistent=False)
        with torch.no_grad():
            self.encoder.weight_ih_l0.mul_(mask_ih)
            self.encoder.weight_hh_l0.mul_(mask_hh)
        self.encoder.weight_ih_l0.register_hook(lambda grad: grad * self.mask_ih)
        self.encoder.weight_hh_l0.register_hook(lambda grad: grad * self.mask_hh)


def kratzert_init(model):
    """Kratzert's initialisation (papercode/ealstm.py, lstm.py) on a DiscretizedLSTM or EALSTM: input weights
    orthogonal (EA-LSTM: forcing -> f, g, o and statics -> i, each block on its own), recurrent weights the identity
    for every gate that reads h(t-1), biases 0 except the forget gate, which keeps its initial_forget_bias."""
    lstm = model.encoder
    assert lstm.num_layers == 1, "Kratzert's initialisation is defined for one layer"
    hidden = lstm.hidden_size
    w, u = lstm.weight_ih_l0, lstm.weight_hh_l0                 # [4H, F], [4H, H]; gate rows (i, f, g, o)

    def orthogonal(rows, cols):
        return nn.init.orthogonal_(torch.empty(rows, cols))

    with torch.no_grad():
        forget = lstm.bias_hh_l0[hidden:2 * hidden].clone()   # the initial forget bias set by the constructor
        w.zero_()
        u.zero_()
        eye = torch.eye(hidden)
        if isinstance(model, EALSTM):
            n_dynamic = model.n_dynamic
            w[hidden:, :n_dynamic] = orthogonal(3 * hidden, n_dynamic)              # forcing -> f, g, o
            w[:hidden, n_dynamic:] = orthogonal(hidden, w.shape[1] - n_dynamic)     # statics -> i
            u[hidden:] = eye.repeat(3, 1)                                           # h -> f, g, o
        else:
            w.copy_(orthogonal(*w.shape))
            u.copy_(eye.repeat(4, 1))
        lstm.bias_ih_l0.zero_()
        lstm.bias_hh_l0.zero_()
        lstm.bias_hh_l0[hidden:2 * hidden] = forget
    return model


# ----------------------------------------------------------------------------------------------------------
# what both runners' configs share
# ----------------------------------------------------------------------------------------------------------

@dataclass
class EAOptions:
    """Mixed into the two runners' run configs, before the regional config, so its properties win."""
    variant: str = "ealstm"                                  # ealstm | lstm_with_statics | none
    init: str = "pytorch"                                    # pytorch | kratzert
    static_features: dict = field(default_factory=dict)      # category -> columns, or "all"; {} for none
    dynamic_feature_names: list = field(default_factory=lambda: ["prcp(mm/day)", "tmax(C)", "tmin(C)"])
    approach = "lumped"                                      # set by each runner: lumped | discretized

    def check_options(self):
        assert self.variant in VARIANTS, f"variant must be one of {list(VARIANTS)}, got {self.variant!r}"
        assert self.init in INITS, f"init must be one of {INITS}, got {self.init!r}"
        has_statics = any(columns for columns in self.static_features.values())
        assert has_statics == (self.variant != "none"), \
            f"variant {self.variant}: " + ("needs no statics" if has_statics else "needs statics")
        assert not (self.approach == "lumped" and "relative_travel_time" in self.static_features.get("topo", [])), \
            "relative_travel_time is 0 for every whole watershed: leave it out of the lumped statics"

    @property
    def model_class(self):
        """The model built by the regional runner: EALSTM or DiscretizedLSTM, initialised as `init` says."""
        model_type = EALSTM if self.variant == "ealstm" else DiscretizedLSTM
        if self.init == "pytorch":
            return model_type
        return lambda **kwargs: kratzert_init(model_type(**kwargs))

    @property
    def model_label(self) -> str:
        return f"{VARIANTS[self.variant]}-regional-{self.approach}"

    @property
    def run_dir(self):
        return self.folder(f"regional_{self.variant}_{self.approach}")

    def ea_settings(self) -> dict:
        """The settings.Config fields this run sets for every gauge."""
        return {"use_static_features": self.variant != "none", "static_features": self.static_features,
                "dynamic_feature_names": list(self.dynamic_feature_names)}


# ----------------------------------------------------------------------------------------------------------
# YAML and command line
# ----------------------------------------------------------------------------------------------------------

def check_keys(block, allowed, where):
    if not isinstance(block, dict):
        raise SystemExit(f"{where}: expected a mapping, got {block!r}")
    unknown = sorted(set(block) - set(allowed))
    if unknown:
        raise SystemExit(f"{where}: unknown key(s) {unknown}; choose from {sorted(allowed)}")


def read_config(path, approach, variant) -> dict:
    """The YAML at `path` -> keyword arguments of the run config of `approach` ("lumped" | "discretized") and
    `variant`, from the shared blocks and the block <approach>.<variant>."""
    path = Path(path)
    content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    check_keys(content, {"model", "run", "config", "lumped", "discretized"}, path.name)
    model, run, config, section = (dict(content.get(name) or {}) for name in ("model", "run", "config", approach))
    check_keys(model, {"init", "output"}, f"{path.name}, model")
    check_keys(run, RUN_KEYS, f"{path.name}, run")
    check_keys(config, {f.name for f in fields(Config)} - SET_ELSEWHERE, f"{path.name}, config")
    check_keys(section, {*VARIANTS, *(["memory"] if approach == "discretized" else [])}, f"{path.name}, {approach}")
    if variant not in section:
        raise SystemExit(f"{path.name} has no block {approach}.{variant}: add one, or pick a --variant it has "
                         f"({[v for v in section if v in VARIANTS]})")
    block, memory = dict(section[variant] or {}), dict(section.get("memory") or {})
    where = f"{path.name}, {approach}.{variant}"
    check_keys(block, {"dynamic", "static"}, where)
    check_keys(memory, MEMORY_FLAGS, f"{path.name}, {approach}.memory")
    static = {category: columns for category, columns in (block.get("static") or {}).items() if columns}
    check_keys(static, STATIC_CATEGORIES, f"{where}.static")
    if not block.get("dynamic"):
        raise SystemExit(f"{where}: list the dynamic inputs")
    if model.get("init", "pytorch") not in INITS or model.get("output", "exp") not in OUTPUTS:
        raise SystemExit(f"{path.name}, model: init is one of {INITS}, output one of {OUTPUTS}")
    if (variant == "none") == bool(static):
        raise SystemExit(f"{where}: " + ("variant none takes no statics" if static else f"{variant} needs statics"))
    for key in ("train_period", "test_period"):
        if key in run:
            run[key] = tuple(str(day) for day in run[key])
    config["output_activation"] = model.get("output", "exp")
    return {**run, **memory, "variant": variant, "init": model.get("init", "pytorch"),
            "dynamic_feature_names": list(block["dynamic"]), "static_features": static, "config_overrides": config}


def run_config(config_class, argv=None):
    """Command line over YAML -> (phase, run config)."""
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--config", type=Path, default=CONFIG_FILE, help="YAML settings (default %(default)s)")
    own.add_argument("--variant", choices=list(VARIANTS), default="ealstm")
    own_args, rest = own.parse_known_args(argv)
    defaults = config_class(**read_config(own_args.config, config_class.approach, own_args.variant))

    flags = argparse.ArgumentParser(add_help=False)
    flags.add_argument("--loss", choices=LOSS_NAMES, default=defaults.loss)
    for name in MEMORY_FLAGS if config_class.approach == "discretized" else ():
        flags.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    flag_args, rest = flags.parse_known_args(rest)
    phase, base = parse_args(rest, defaults=defaults)

    settings = {f.name: getattr(defaults, f.name) for f in fields(defaults)}
    settings.update({f.name: getattr(base, f.name) for f in fields(base)
                     if f.name not in ("models", "config_overrides", "loss_function")})
    return phase, config_class(**{**settings, **vars(flag_args)})


def run_main(config_class, train, argv=None):
    """The main of both runners: select the gauges, then `train(run_cfg)`."""
    import matplotlib
    matplotlib.use("Agg")
    phase, run_cfg = run_config(config_class, argv)
    print(f"{run_cfg.model_label} -> {run_cfg.run_dir}\ninit {run_cfg.init}, output "
          f"{run_cfg.config_overrides.get('output_activation', 'exp')}, dynamic {run_cfg.dynamic_feature_names}, "
          f"static {run_cfg.static_features or 'none'}")
    if phase in ("select", "all"):
        select_gauges(run_cfg)
    if phase in ("train", "all"):
        train(run_cfg)
