"""Every knob of a run, in one dataclass. Override any of them by keyword:

    cfg = Config(basin="06", station_code="009-erdbwn", hidden_size=128)

Data come from the pyhydro basin folder `outputs/<basin>_<name>/`. `unit_level` picks the model's nodes:
"mini" (discretized: the gauge's mini-catchments) or "gauge" (lumped: the gauge's watershed as one node).
Splits follow hydrological years (1 Jun - 31 May). Each target day d is predicted from the forcing of the
previous `seq_length` days, d - 365 .. d - 1 (discharge on the day after the last input day).
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                  # the pyhydro repository
OUTPUTS_DIR = ROOT / "outputs"                              # pyhydro basin folders: <basin_id>_<name>/

# Rain-window presets: feature name -> (first_lag, last_lag), the rain summed over those lags (mm).
# Lag 1 is the observation day t (its forcing predicts Q_{t+1}); lag k is day t - k + 1.
# Non-overlapping windows sum disjoint lag ranges; cumulative windows are (1, N), the last N days.
PRECIP_WINDOW_PRESETS = {
    "NONOVERLAP_30": {"P_1": (1, 1), "P_2_3": (2, 3), "P_4_7": (4, 7), "P_8_30": (8, 30)},
    "NONOVERLAP_90": {"P_1": (1, 1), "P_2_3": (2, 3), "P_4_7": (4, 7), "P_8_30": (8, 30), "P_31_90": (31, 90)},
    "NONOVERLAP_180": {"P_1": (1, 1), "P_2_3": (2, 3), "P_4_7": (4, 7), "P_8_30": (8, 30), "P_31_90": (31, 90),
                       "P_91_180": (91, 180)},
    "CUMULATIVE_1_2_3_7_30_90": {"P_1": (1, 1), "P_2": (1, 2), "P_3": (1, 3), "P_7": (1, 7),
                                 "P_30": (1, 30), "P_90": (1, 90)},
}
# Antecedent Precipitation Index, API_t = P_t + k * API_{t-1}: the supported decay factors k
API_DECAY_FACTORS = (0.80, 0.85, 0.90, 0.95, 0.98)


@dataclass
class Config:
    basin: str = "06"                       # CWC basin id: outputs/<basin>_<name>/
    station_code: str = "009-erdbwn"        # the target gauge, as in gauges/gauges.csv
    unit_level: str = "mini"                # "mini": discretized, one node per mini | "gauge": lumped, one node
    model_name: str = "DLSTM"               # file prefix of the saved outputs: "DLSTM" | "LLSTM"
    random_seed: int = 42
    # "mae" | "mse" | "sqrt_mse" | "nse" (1 - NSE, training-record variance): trains the weights
    loss_function: str = "mae"
    # validation score that picks the best epoch and drives early stopping / LR reduction (higher is better):
    # "nse" | "kge" | "log_nse" (low flows) | "sqrt_nse" (between the two)
    checkpoint_metric: str = "nse"
    outputs_dir: Path = OUTPUTS_DIR         # where the pyhydro basin folders are

    # --- record and splits (hydrological years, 1 Jun - 31 May; dates inclusive) ---
    start_date: str = "1985-06-01"          # first forcing day; its first seq_length days only feed input windows
    splits: dict = field(default_factory=lambda: {
        "train": ("1986-06-01", "2006-05-31"),
        "val":   ("2006-06-01", "2016-05-31"),
        "test":  ("2016-06-01", "2025-12-31"),
    })
    min_obs_per_split: int = 1000           # a gauge with fewer observed days in any split is skipped
    wet_season_months: list = field(default_factory=lambda: [6, 7, 8, 9, 10, 11])   # wet / dry metrics

    # --- dynamic features (columns of forcings/<id>.csv): forcing only, no calendar inputs ---
    dynamic_feature_names: list = field(default_factory=lambda: ["prcp(mm/day)", "tavg(C)", "pet(mm/day)"])
    seq_length: int = 365                   # input window: forcing of days d-365 .. d-1 -> discharge on day d
    lag_days: list = field(default_factory=list)                # optional rain lags (k days ago); [] = none
    lagged_columns: list = field(default_factory=lambda: ["prcp(mm/day)"])
    rolling_mean_days: list = field(default_factory=list)       # optional means over the last k days; [] = none
    # rain windows and API, built from `precip_column` (mm/day). With a preset on, the raw rain column is
    # replaced by the windows (P_1 is the same day's rain).
    precip_column: str = "prcp(mm/day)"
    precip_window_preset: str = "NONOVERLAP_90"     # a key of PRECIP_WINDOW_PRESETS, or None = no windows
    api_enabled: bool = True                        # add the Antecedent Precipitation Index (mm) as an input
    api_decay: float = 0.95                         # k, one of API_DECAY_FACTORS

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
    hidden_size: int = 32
    head_sizes: list = field(default_factory=lambda: [32])   # ReLU layers after the LSTM; [] = one Linear
    dropout: float = 0.3
    initial_forget_bias: float = 3.0           # LSTM forget-gate bias at init; 0 = PyTorch default
    output_activation: str = "exp"             # "exp": no ceiling on peaks | "softplus": ablation

    # --- training ---
    learning_rate: float = 5e-4
    weight_decay: float = 1e-3          # AdamW
    max_epochs: int = 10
    batch_size: int = 256               # target days (365-day windows) per optimiser step
    early_stop_patience: int = 50
    lr_reduce_factor: float = 0.5       # ReduceLROnPlateau multiplier
    lr_reduce_patience: int = 25        # epochs without improvement before the LR drop
    gradient_clip_norm: float = 1.0
    save_outputs: bool = True

    # --- upper-outlier threshold and action ---
    outlier_action: str = "drop"        # "drop": day leaves loss and metrics | "clip": set to threshold | "none"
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
        assert self.precip_window_preset is None or self.precip_window_preset in PRECIP_WINDOW_PRESETS, \
            f"precip_window_preset must be None or one of {list(PRECIP_WINDOW_PRESETS)}, got {self.precip_window_preset!r}"
        assert self.api_decay in API_DECAY_FACTORS, \
            f"api_decay must be one of {API_DECAY_FACTORS}, got {self.api_decay!r}"

    @property
    def basin_dir(self) -> Path:
        """The pyhydro output folder of this basin, e.g. outputs/06_subernarekha/."""
        matches = sorted(p for p in self.outputs_dir.glob(f"{self.basin}_*") if p.is_dir())
        assert len(matches) == 1, f"expected one folder {self.outputs_dir}/{self.basin}_*, found {matches}"
        return matches[0]

    @property
    def save_dir(self) -> Path:
        return self.basin_dir / "models" / self.station_code

    @property
    def file_stem(self) -> str:
        return f"{self.model_name}_{self.station_code}_S{self.random_seed}"
