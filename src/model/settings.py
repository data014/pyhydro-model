"""Every knob of a run, in one dataclass. Override any of them by keyword:

    cfg = Config(basin="06", station_code="009-erdbwn", hidden_size=128)

Data come from the pyhydro basin folder `outputs/<basin>_<name>/`. `unit_level` picks the model's nodes:
"mini" (discretized: the gauge's mini-catchments) or "gauge" (lumped: the gauge's watershed as one node).
Splits follow hydrological years (1 Jun - 31 May). Each target day d is predicted from the forcing of the
`seq_length` days ending on d itself, d - 364 .. d (same-day forcing included, as in NeuralHydrology).

The training settings, periods, learning rate and features default to the central file configs/experiments.yaml
(model.experiment_config, the entry Local-DLSTM): change them there, not here.
"""
import copy
from dataclasses import dataclass, field
from pathlib import Path

from .experiment_config import CHECKPOINTS, LR_STRATEGIES, MONITORS, model_settings

ROOT = Path(__file__).resolve().parents[2]                  # the pyhydro repository
OUTPUTS_DIR = ROOT / "outputs"                              # pyhydro basin folders: <basin_id>_<name>/
CENTRAL = model_settings("Local-DLSTM")                     # configs/experiments.yaml


@dataclass
class Config:
    basin: str = "06"                       # CWC basin id: outputs/<basin>_<name>/
    station_code: str = "009-erdbwn"        # the target gauge, as in gauges/gauges.csv
    unit_level: str = "mini"                # "mini": discretized, one node per mini | "gauge": lumped, one node
    model_name: str = "DLSTM"               # file prefix of the saved outputs: "DLSTM" | "LLSTM"
    random_seed: int = 42
    # trains the weights: "nse" (MSE / training-record variance = MSE on standardised Q, Kratzert) | "mse" (m3/s)
    # | "mae" (m3/s) | "sqrt_mse"
    loss_function: str = "nse"
    # validation score that picks the best epoch and drives early stopping in fit() (higher is better):
    # "nse" | "kge" | "log_nse" (low flows) | "sqrt_nse" (between the two)
    checkpoint_metric: str = "nse"
    outputs_dir: Path = OUTPUTS_DIR         # where the pyhydro basin folders are

    # --- record and splits (hydrological years, 1 Jun - 31 May; dates inclusive) ---
    start_date: str = CENTRAL["start_date"]  # first forcing day; its first seq_length days only feed input windows
    end_date: str = None                    # last day loaded (inclusive); None = end of the record
    # train and test only; the notebooks' fit() also needs a "val" period
    splits: dict = field(default_factory=lambda: {"train": CENTRAL["train_period"], "test": CENTRAL["test_period"]})
    min_obs_per_split: int = 1000           # a gauge with fewer observed days in any split is skipped
    # the splits that minimum applies to; the local runner checks ["train"] only, so test is never inspected
    min_obs_splits: list = field(default_factory=lambda: ["train", "val", "test"])
    wet_season_months: list = field(default_factory=lambda: [6, 7, 8, 9, 10, 11])   # wet / dry metrics

    # --- dynamic features (columns of forcings/<id>.csv): forcing only, no calendar inputs, no lags ---
    dynamic_feature_names: list = field(default_factory=lambda: list(CENTRAL["dynamic_features"]))
    seq_length: int = CENTRAL["seq_length"]  # input window: forcing of days d-364 .. d -> discharge on day d
    # optional antecedent precipitation indices API(d) = P(d) + k API(d-1) of api_columns, one per k; [] = none
    api_k: list = field(default_factory=list)
    api_columns: list = field(default_factory=lambda: ["prcp(mm/day)"])

    # --- static features (one value per node) ---
    use_static_features: bool = True    # False: the LSTM sees dynamic inputs only
    # attribute category (attributes/<category>.csv, or gauges/attributes/ for unit_level="gauge") -> columns,
    # or "all" for every numeric column without gaps. Categories: topo, clim, land, soil, geol, anth
    # (hydro describes the target and is never an input). relative_travel_time is added to topo by the loader.
    static_features: dict = field(default_factory=lambda: copy.deepcopy(CENTRAL["static_features"]))

    # --- aggregation and model ---
    gauge_aggregation: str = "area_weighted"   # "sum": q_i in m3/s | "area_weighted": q_i in mm/day
    scale_inputs: bool = True                  # StandardScaler on the inputs; target stays in m3/s
    hidden_size: int = CENTRAL["hidden_size"]  # neurons per LSTM layer
    num_layers: int = CENTRAL["num_layers"]    # stacked LSTM layers
    head_sizes: list = field(default_factory=list)   # ReLU layers after the LSTM; [] = one Linear (Kratzert)
    dropout: float = CENTRAL["dropout"]        # on the last LSTM output, and between LSTM layers if num_layers > 1
    initial_forget_bias: float = CENTRAL["initial_forget_bias"]   # LSTM forget-gate bias at init; 0 = PyTorch default
    output_activation: str = "exp"             # "exp": no ceiling on peaks | "softplus": ablation

    # --- training ---
    # {first epoch (1-based): learning rate}. "fixed" follows the epochs; "plateau" takes the same rates in order, the
    # next one after plateau_patience epochs without a gain of more than plateau_delta (model.schedule)
    lr_strategy: str = CENTRAL["lr_strategy"]
    lr_schedule: dict = field(default_factory=lambda: dict(CENTRAL["lr_schedule"]))
    plateau_patience: int = CENTRAL["plateau_patience"]
    plateau_delta: float = CENTRAL["plateau_delta"]
    # training score behind the plateau strategy and the best checkpoint of the runners: "median_nse" | "nse_star"
    monitor: str = CENTRAL["monitor"]
    checkpoint: str = CENTRAL["checkpoint"]   # weights the runners score: "best_train" | "final"
    weight_decay: float = CENTRAL["weight_decay"]   # AdamW; 0 = plain Adam, as Kratzert
    max_epochs: int = CENTRAL["epochs"]
    batch_size: int = CENTRAL["batch_size"]   # target days (365-day windows) per optimiser step
    # fixed-epoch runners: at most this many (unit, day) sequences per forward / backward pass; a larger batch is
    # split into day-chunks whose gradients add up to the whole batch's (less memory). None = whole batch at once
    max_train_sequences: int = None
    early_stop_patience: int = 30       # notebooks' fit() only (validation-driven)
    gradient_clip_norm: float = CENTRAL["gradient_clip_norm"]
    # runners (local, regional): score the training days every N epochs and after the last; 0 = last only. The best
    # checkpoint is the best of the scored epochs; the plateau strategy needs every epoch
    train_eval_every: int = CENTRAL["eval_every"]
    save_outputs: bool = True

    # --- upper-outlier threshold and action ---
    outlier_action: str = CENTRAL["outlier_action"]   # "drop": day leaves loss and metrics | "clip": set to threshold | "none"
    outlier_quantile: float = 99.9      # percentile that sets the threshold
    outlier_fixed_cms: float = None     # a number in m3/s overrides the percentile
    outlier_threshold_from: list = field(default_factory=lambda: ["train", "val"])
    outlier_apply_to: list = field(default_factory=lambda: ["train", "val"])

    flagged_rows_shown: int = 10        # how many treated days the notebook table shows

    # --- flow-regime plots ---
    low_flow_percentile: float = 30     # at or below the training 30th percentile -> low flow (bottom 30 %)
    high_flow_percentile: float = 98    # at or above the training 98th percentile -> high flow (top 2 %)
    max_missing_wet_pct: float = 10     # a year's peak counts only if <= this % of its wet days are missing

    def __post_init__(self):
        self.outputs_dir = Path(self.outputs_dir)
        assert self.unit_level in ("mini", "gauge"), f"unit_level must be 'mini' or 'gauge', got {self.unit_level!r}"
        self.lr_schedule = {int(epoch): float(lr) for epoch, lr in self.lr_schedule.items()}
        assert 1 in self.lr_schedule, "lr_schedule needs a learning rate for epoch 1"
        for name, choices in (("lr_strategy", LR_STRATEGIES), ("monitor", MONITORS), ("checkpoint", CHECKPOINTS)):
            assert getattr(self, name) in choices, f"{name} must be one of {choices}, got {getattr(self, name)!r}"
        assert self.lr_strategy != "plateau" or self.train_eval_every == 1, \
            "the plateau strategy counts epochs: score every one (train_eval_every = 1)"

    @property
    def basin_dir(self) -> Path:
        """The pyhydro output folder of this basin, e.g. outputs/06_subernarekha/."""
        matches = sorted(p for p in self.outputs_dir.glob(f"{self.basin}_*") if p.is_dir())
        assert len(matches) == 1, f"expected one folder {self.outputs_dir}/{self.basin}_*, found {matches}"
        return matches[0]

    @property
    def warmup_days(self) -> int:
        """Days at the start of the record that only feed inputs: a scored day needs its full window."""
        return self.seq_length - 1

    @property
    def save_dir(self) -> Path:
        return self.basin_dir / "models" / self.station_code

    @property
    def file_stem(self) -> str:
        return f"{self.model_name}_{self.station_code}_S{self.random_seed}"
