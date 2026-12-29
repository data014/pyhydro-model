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

Runners, the experiments Regional-EA-LSTM-Lumped (Baseline 2) and Regional-EA-LSTM-Discretized of
configs/experiments.yaml (model.experiment_config), which sets everything; --variant picks an ablation of the model:
    python -m model.ea-lstm-lumped       one node per gauge watershed, trained by model.regional
    python -m model.ea-lstm-discretized  one node per mini-catchment, trained by model.regional_dlstm

    --variant ealstm   EA-LSTM: statics -> input gate only
    --variant concat   LSTM, the same statics appended to the inputs of every day (DiscretizedLSTM)
    --variant none     LSTM without statics

init kratzert (Kratzert's papercode/ealstm.py and lstm.py): orthogonal input weights, identity recurrent weights, all
biases 0 except the forget gate (initial_forget_bias). output linear: see model.DiscretizedLSTM.
"""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn

from .experiment_config import CONFIG_FILE, INITS, TRAVEL_TIME, build_run_config
from .local import parse_args, select_gauges
from .model import DiscretizedLSTM

VARIANTS = {"ealstm": "EALSTM", "concat": "LSTM-static", "none": "LSTM"}      # variant -> file prefix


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
    variant: str = "ealstm"                                  # ealstm | concat | none
    init: str = "pytorch"                                    # pytorch | kratzert
    approach = "lumped"                                      # set by each runner: lumped | discretized

    def check_options(self):
        assert self.variant in VARIANTS, f"variant must be one of {list(VARIANTS)}, got {self.variant!r}"
        assert self.init in INITS, f"init must be one of {INITS}, got {self.init!r}"
        has_statics = any(columns for columns in self.static_features.values())
        assert has_statics == (self.variant != "none"), \
            f"variant {self.variant}: " + ("needs no statics" if has_statics else "needs statics")
        assert not (self.approach == "lumped" and TRAVEL_TIME in self.static_features.get("topo", [])), \
            f"{TRAVEL_TIME} is 0 for every whole watershed: leave it out of the lumped statics"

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
        return self.run_folder(f"regional_{self.variant}_{self.approach}",
                               self.variant if self.experiment and self.variant != "ealstm" else "")


# ----------------------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------------------

EXPERIMENTS = {"lumped": "Regional-EA-LSTM-Lumped", "discretized": "Regional-EA-LSTM-Discretized"}


def run_config(config_class, argv=None):
    """Command line over configs/experiments.yaml -> (phase, run config)."""
    from .regional_dlstm import regional_flags

    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--config", type=Path, default=CONFIG_FILE, help="central settings (default %(default)s)")
    own.add_argument("--variant", choices=list(VARIANTS), default="ealstm")
    own_args, rest = own.parse_known_args(argv)
    changes = {"variant": own_args.variant, **({"static_features": {}} if own_args.variant == "none" else {})}
    defaults = build_run_config(EXPERIMENTS[config_class.approach], own_args.config, **changes)
    flags, rest = regional_flags(defaults).parse_known_args(rest)
    phase, base = parse_args(rest, defaults=defaults)
    return phase, replace(base, **vars(flags))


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
