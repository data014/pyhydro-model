"""The discretized LSTM: one shared LSTM over every unit, summed at the gauge. No messages between units.

Sequence-to-one: for a target day d each unit's input is its forcing of days d-L+1 .. d (L = seq_length = 365).

    [dynamic_i(d-L+1 .. d), static_i] -> LSTM -> h_i (last step) -> head -> z_i -> q_i(d) = exp(z_i) >= 0
    Q_gauge(d) = sum_i q_i(d) * to_cms_i

Every (unit, target day) is one sequence of the LSTM's batch, one set of weights. The LSTM stacks
`num_layers` layers of `hidden_size` units (default 1 x 256, as Kratzert), with `dropout` between them. The head is one
Linear layer by default (`head_sizes=[]`, as in Kratzert et al.); e.g. `[32]` inserts Linear H->32, ReLU.
The output is `exp`, not softplus, because `h` is bounded to (-1, 1) by tanh: a linear head over it
is bounded too and would cap the flood peaks. `z` is clamped at 10 only so a bad early step cannot
overflow. `output_activation="softplus"` is kept as an ablation. `output_activation="linear"` (Kratzert et al. 2019)
is a linear head on scaled specific discharge, q = mean + std * z with the pooled training mean and std
(`output_scale`); it can go negative while training, and eval mode sets q < 0 to 0 (the regional DLSTM clips the gauge
sum instead, `unit_yield(clip=False)`).
The forget-gate bias starts at `initial_forget_bias` (default 5 as in Kratzert's code -> f = 0.993,
memory half-life ~100 days; 3 -> f = 0.95, ~14 days).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscretizedLSTM(nn.Module):
    """LSTM per unit -> head -> exp (or softplus) contribution -> gauge sum."""

    def __init__(self, n_dynamic, n_static, hidden_size, head_sizes, dropout,
                 gauge_aggregation, unit_area_km2, catchment_area_km2, initial_forget_bias=0.0,
                 output_activation="exp", num_layers=1, output_scale=None):
        super().__init__()
        if output_activation not in ("exp", "softplus", "linear"):
            raise ValueError(f"unknown output_activation {output_activation!r}")
        self.output_activation = output_activation
        if output_activation == "linear":                       # (mean, std) of the training q, mm/day
            if output_scale is None:
                raise ValueError("output_activation='linear' needs output_scale=(mean, std)")
            self.register_buffer("output_mean", torch.tensor(float(output_scale[0])))
            self.register_buffer("output_std", torch.tensor(float(output_scale[1])))
        self.encoder = nn.LSTM(n_dynamic + n_static, hidden_size, num_layers=num_layers,
                               dropout=dropout if num_layers > 1 else 0.0, batch_first=True)
        if initial_forget_bias:
            # gate order is (i, f, g, o) and the two biases add: put it all in bias_hh, in every layer
            with torch.no_grad():
                for k in range(num_layers):
                    getattr(self.encoder, f"bias_ih_l{k}")[hidden_size:2 * hidden_size].zero_()
                    getattr(self.encoder, f"bias_hh_l{k}")[hidden_size:2 * hidden_size].fill_(initial_forget_bias)
        self.dropout = nn.Dropout(dropout)
        layers, width = [], hidden_size
        for size in head_sizes:
            layers += [nn.Linear(width, size), nn.ReLU()]
            width = size
        self.contribution_head = nn.Sequential(*layers, nn.Linear(width, 1))

        # factor turning q_i into m3/s at the gauge
        area = torch.tensor(unit_area_km2, dtype=torch.float32)
        if gauge_aggregation == "sum":              # q_i already in m3/s
            to_cms = torch.ones_like(area)
        elif gauge_aggregation == "area_weighted":  # q_i in mm/day, w_i = area_i / sum(area)
            to_cms = area / area.sum() * catchment_area_km2 / 86.4
        else:
            raise ValueError(f"unknown gauge_aggregation {gauge_aggregation!r}")
        self.register_buffer("to_cms", to_cms[:, None])      # [N, 1]

    def unit_yield(self, x, clip=True):
        """x [S, L, Fd + Fs] (S independent sequences) -> local output q [S], before the to_cms factor.
        q >= 0, except for the linear head while training or with clip=False."""
        h, _ = self.encoder(x)                                                   # [S, L, H]
        h = self.dropout(h[:, -1])                                               # last step only
        z = self.contribution_head(h).squeeze(-1)                                # [S]
        if self.output_activation == "linear":
            q = self.output_mean + self.output_std * z
            return q if self.training or not clip else q.clamp(min=0)            # Kratzert: < 0 -> 0 when scored
        if self.output_activation == "exp":
            return torch.exp(z.clamp(max=10))                                    # >= 0, no ceiling
        return F.softplus(z)                                                     # >= 0, linear tail

    def forward(self, dynamic, static_features):
        """dynamic [N, B, L, Fd] (B target days, L-day windows), static [N, Fs]
        -> (gauge Q [B], contribution [N, B] m3/s)."""
        n_units, n_days, length, _ = dynamic.shape
        static = static_features[:, None, None, :].expand(-1, n_days, length, -1)
        x = torch.cat([dynamic, static], dim=-1).reshape(n_units * n_days, length, -1)
        local = self.unit_yield(x).reshape(n_units, n_days)                      # [N, B]
        contribution_cms = local * self.to_cms
        return contribution_cms.sum(0), contribution_cms


def build_model(inputs, data, target, cfg):
    """Seed, build, and start the gauge at the training-mean flow instead of ~30 m3/s."""
    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    model = DiscretizedLSTM(
        n_dynamic=inputs.dynamic_tensor.shape[-1], n_static=inputs.static_tensor.shape[-1],
        hidden_size=cfg.hidden_size, num_layers=cfg.num_layers, head_sizes=cfg.head_sizes, dropout=cfg.dropout,
        gauge_aggregation=cfg.gauge_aggregation, initial_forget_bias=cfg.initial_forget_bias,
        output_activation=cfg.output_activation,
        unit_area_km2=data.unit_area_km2, catchment_area_km2=data.catchment_area_km2)
    with torch.no_grad():
        per_unit = float(target.observed_cms[target.split_masks["train"]].mean() / model.to_cms.sum().item())
        if cfg.output_activation == "exp":
            bias = np.log(per_unit)                               # exp(b) = per_unit
        else:
            bias = per_unit + np.log(-np.expm1(-per_unit))        # softplus(b) = per_unit, stable ln(e^q - 1)
        model.contribution_head[-1].bias.fill_(float(bias))
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
    return model
