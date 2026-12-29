"""Regional EA-LSTM, discretized: one model for the mini-catchments of every selected gauge, summed at each gauge.

Same data, splits, batches ((gauge, day) pairs, each the sum of its gauge's minis), memory chunks, NSE* loss and
evaluation as the regional DLSTM (model.regional_dlstm, which trains it). The settings and inputs come from a YAML
(model.ealstm): the block discretized.<variant> lists the dynamic and static inputs, discretized.memory the limits.

    --variant ealstm              EA-LSTM: statics -> input gate only           (default)
    --variant lstm_with_statics   LSTM with statics: statics appended to the inputs of every day (the regional DLSTM)
    --variant none                LSTM without statics

Outputs as model.regional_dlstm, in outputs/<basin_id>_<name>/models/regional_<variant>_discretized[_<run_tag>]/ with
the prefix EALSTM- | LSTM-with-statics- | LSTM-regional-discretized: _metrics_seeds.xlsx, _metrics_ens.xlsx,
_S<seed>_final.pt, _S<seed>_history.csv, _config.json, _rows.csv, _predictions.parquet, plots/.

    python -m model.ea-lstm-discretized --basin 04 --phase all               # configs/ealstm_kratzert.yaml, EA-LSTM
    python -m model.ea-lstm-discretized --basin 04 --phase all --variant lstm_with_statics
    python -m model.ea-lstm-discretized --basin 04 --phase all --epochs 1 --seeds 1 --run-tag timing
"""
from dataclasses import dataclass, replace

from .ealstm import EAOptions, run_main
from .regional_dlstm import RegionDLSTMRunConfig, train_region_dlstm


@dataclass
class EALSTMDiscretizedRunConfig(EAOptions, RegionDLSTMRunConfig):
    approach = "discretized"

    def __post_init__(self):
        super().__post_init__()
        self.check_options()

    def gauge_config(self, model_name, station_code, seed):
        """model.regional_dlstm's gauge Config with this run's inputs."""
        return replace(RegionDLSTMRunConfig.gauge_config(self, model_name, station_code, seed),
                       model_name=self.model_label, **self.ea_settings())


def main(argv=None):
    run_main(EALSTMDiscretizedRunConfig, train_region_dlstm, argv)


if __name__ == "__main__":
    main()
