"""Regional EA-LSTM, lumped: one model for every selected gauge of a basin, one node per gauge watershed.

Same data, splits, batches ((gauge, day) pairs), NSE* loss and evaluation as the regional LLSTM (model.regional, which
trains it). The settings and inputs come from a YAML (model.ealstm): the block lumped.<variant> lists the dynamic and
static inputs.

    --variant ealstm              EA-LSTM: statics -> input gate only           (default)
    --variant lstm_with_statics   LSTM with statics: statics appended to the inputs of every day
    --variant none                LSTM without statics

Outputs as model.regional, in outputs/<basin_id>_<name>/models/regional_<variant>_lumped[_<run_tag>]/ with the prefix
EALSTM- | LSTM-with-statics- | LSTM-regional-lumped: _metrics_seeds.xlsx, _metrics_ens.xlsx, _S<seed>_final.pt,
_S<seed>_history.csv, _config.json, _predictions.parquet, plots/.

    python -m model.ea-lstm-lumped --basin 04 --phase all                    # configs/ealstm_kratzert.yaml, EA-LSTM
    python -m model.ea-lstm-lumped --basin 04 --phase all --variant lstm_with_statics
    python -m model.ea-lstm-lumped --basin 04 --phase all --epochs 2 --seeds 1 --run-tag smoke
"""
from dataclasses import dataclass, replace

from .ealstm import EAOptions, run_main
from .regional import RegionRunConfig, train_region


@dataclass
class EALSTMLumpedRunConfig(EAOptions, RegionRunConfig):
    approach = "lumped"

    def __post_init__(self):
        super().__post_init__()
        assert self.inputs == "seq" and not self.statics, "the statics come from the YAML block, not --statics"
        self.check_options()

    def gauge_config(self, model_name, station_code, seed):
        """model.regional's gauge Config with this run's inputs."""
        return replace(RegionRunConfig.gauge_config(self, model_name, station_code, seed), model_name=self.model_label,
                       **self.ea_settings())


def main(argv=None):
    run_main(EALSTMLumpedRunConfig, train_region, argv)


if __name__ == "__main__":
    main()
