"""The basin runner with lagged-rain inputs, kept apart from `basin_runner` so the two can be compared.

Same selection, splits, training, test evaluation, workbook sheets and plots as `basin_runner`; only the inputs
differ. Each target day d is ONE step (not a 365-day sequence):

    P(d), P(d-1) .. P(d-364), tavg(d), pet(d)        367 features

Outputs never overwrite `basin_runner`'s:

    outputs/<basin_id>_<name>/models/basin_run_lags/<MODEL>_lags_results.xlsx      test_metrics / train / summary
    outputs/<basin_id>_<name>/models/basin_run_lags/plots/<MODEL>-lags_*.png, hydrographs/, test_nse_cdf.png
    outputs/<basin_id>_<name>/models/basin_run_lags/predictions/<MODEL>-lags_<code>.csv  train + test, per seed
    outputs/<basin_id>_<name>/models/<station_code>/<MODEL>-lags_<code>_S<seed>_config.json

    python -m model.basin_runner_lags --basin 04 --phase all --models LLSTM

Takes every option of `basin_runner`, plus --precip-lags (default 364).
"""
import argparse
from dataclasses import dataclass, fields, replace
from pathlib import Path

from .basin_runner import BasinRunConfig, parse_args, select_gauges, train_basin
from .settings import Config


@dataclass
class LagRunConfig(BasinRunConfig):
    precip_lags: int = 364              # the first `precip_lags` days of the record only feed the lags

    @property
    def run_dir(self) -> Path:
        return self.basin_dir / "models" / "basin_run_lags"

    def results_path(self, model_name) -> Path:
        return self.run_dir / f"{model_name}_lags_results.xlsx"

    def gauge_config(self, model_name, station_code, seed) -> Config:
        return replace(
            super().gauge_config(model_name, station_code, seed),
            model_name=f"{model_name}-lags",                       # prefix of the per-gauge files
            seq_length=1, include_target_day=True,                 # one step: the target day's row
            lagged_columns=["prcp(mm/day)"], lag_days=list(range(1, self.precip_lags + 1)))


def main(argv=None):
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--precip-lags", type=int, default=LagRunConfig.precip_lags)
    lag_args, rest = own.parse_known_args(argv)
    phase, base = parse_args(rest)
    run_cfg = LagRunConfig(**{f.name: getattr(base, f.name) for f in fields(base)},
                           precip_lags=lag_args.precip_lags)
    if phase in ("select", "all"):
        select_gauges(run_cfg)
    if phase in ("train", "all"):
        train_basin(run_cfg)


if __name__ == "__main__":
    main()
