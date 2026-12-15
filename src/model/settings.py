"""Every knob of a run, in one dataclass. Override any of them by keyword:

    cfg = Config(basin="06", station_code="009-erdbwn", hidden_size=128)

Data come from the pyhydro basin folder `outputs/<basin>_<name>/`. `unit_level` picks the model's nodes:
"mini" (discretized: the gauge's mini-catchments) or "gauge" (lumped: the gauge's watershed as one node).
Splits follow hydrological years (1 Jun - 31 May). Each target day d is predicted from the forcing of the
`seq_length` days ending on d itself, d - 364 .. d (same-day forcing included, as in NeuralHydrology).

The defaults follow Kratzert et al. (2019, HESS 23, 5089-5110) and their ealstm code: one LSTM layer of 256 cells,
365-day windows, batch 256, forget-gate bias 5, gradient clip 1, Adam (no weight decay) with the learning rate
1e-3 -> 5e-4 (epoch 11) -> 1e-4 (epoch 26), and an NSE loss (MSE on discharge standardised by the training record).
Inputs: daily prcp, tmax, tmin.
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                  # the pyhydro repository
OUTPUTS_DIR = ROOT / "outputs"                              # pyhydro basin folders: <basin_id>_<name>/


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
    start_date: str = "1985-06-01"          # first forcing day; its first seq_length days only feed input windows
    end_date: str = None                    # last day loaded (inclusive); None = end of the record
    splits: dict = field(default_factory=lambda: {
        "train": ("1986-06-01", "2006-05-31"),
        "val":   ("2006-06-01", "2016-05-31"),
        "test":  ("2016-06-01", "2025-12-31"),
    })
    min_obs_per_split: int = 1000           # a gauge with fewer observed days in any split is skipped
    # the splits that minimum applies to; the local runner checks ["train"] only, so test is never inspected
    min_obs_splits: list = field(default_factory=lambda: ["train", "val", "test"])
    wet_season_months: list = field(default_factory=lambda: [6, 7, 8, 9, 10, 11])   # wet / dry metrics

    # --- dynamic features (columns of forcings/<id>.csv): forcing only, no calendar inputs, no lags ---
    dynamic_feature_names: list = field(default_factory=lambda: ["prcp(mm/day)", "tmax(C)", "tmin(C)"])
    seq_length: int = 365                   # input window: forcing of days d-364 .. d -> discharge on day d
    # optional antecedent precipitation indices API(d) = P(d) + k API(d-1) of api_columns, one per k; [] = none
    api_k: list = field(default_factory=list)
    api_columns: list = field(default_factory=lambda: ["prcp(mm/day)"])

    # --- static features (one value per node) ---
    use_static_features: bool = True    # False: the LSTM sees dynamic inputs only
    # attribute category (attributes/<category>.csv, or gauges/attributes/ for unit_level="gauge") -> columns,
    # or "all" for every numeric column without gaps. Categories: topo, clim, land, soil, geol, anth
    # (hydro describes the target and is never an input). relative_travel_time is added to topo by the loader.
    static_features: dict = field(default_factory=lambda: {
        "topo": ["area_km2", "elev_mean", "slope_mean", "longest_flowpath_km", "drainage_density",
                 "relative_travel_time"],   # sum of L / sqrt(S) over the reaches down to the gauge
        "land": ["curve_number"],       # area-weighted SCS CN2 from ESA land cover x soil group (HSG)
    })

    # --- aggregation and model ---
    gauge_aggregation: str = "area_weighted"   # "sum": q_i in m3/s | "area_weighted": q_i in mm/day
    scale_inputs: bool = True                  # StandardScaler on the inputs; target stays in m3/s
    hidden_size: int = 128                     # neurons per LSTM layer (Kratzert: 256)
    num_layers: int = 1                        # stacked LSTM layers
    head_sizes: list = field(default_factory=list)   # ReLU layers after the LSTM; [] = one Linear (Kratzert)
    dropout: float = 0.4                       # on the last LSTM output, and between LSTM layers if num_layers > 1
    initial_forget_bias: float = 5.0           # LSTM forget-gate bias at init (Kratzert's code); 0 = PyTorch default
    output_activation: str = "exp"             # "exp": no ceiling on peaks | "softplus": ablation

    # --- training ---
    # learning rate from each (1-based) epoch on: 1e-3, 5e-4 from epoch 11, 1e-4 from epoch 26 (Kratzert's code)
    lr_schedule: dict = field(default_factory=lambda: {1: 1e-3, 16: 5e-4, 31: 1e-4})
    weight_decay: float = 0.0           # AdamW; 0 = plain Adam, as Kratzert
    max_epochs: int = 40
    batch_size: int = 128               # target days (365-day windows) per optimiser step
    # fixed-epoch runners: at most this many (unit, day) sequences per forward / backward pass; a larger batch is
    # split into day-chunks whose gradients add up to the whole batch's (less memory). None = whole batch at once
    max_train_sequences: int = None
    early_stop_patience: int = 30       # notebooks' fit() only (validation-driven)
    gradient_clip_norm: float = 1.0
    # fixed-epoch runners (local, regional): training NSE every N epochs and after the last; 0 = last only.
    # Monitoring only: it never changes the trained weights
    train_eval_every: int = 2
    save_outputs: bool = True

    # --- upper-outlier threshold and action ---
    outlier_action: str = "none"        # "drop": day leaves loss and metrics | "clip": set to threshold | "none"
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
