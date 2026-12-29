"""Regional EA-LSTM, lumped: one model for every selected gauge of a basin, one node per gauge watershed.

Same data, splits, batches ((gauge, day) pairs), NSE* loss and evaluation as the regional LLSTM (model.regional, which
trains it). Experiment Regional-EA-LSTM-Lumped of configs/experiments.yaml, Baseline 2: the literature-based EA-LSTM
that Regional-EA-LSTM-Discretized is compared with.

    --variant ealstm   EA-LSTM: statics -> input gate only           (default)
    --variant concat   LSTM, statics appended to the inputs of every day
    --variant none     LSTM without statics

Outputs as model.regional, in outputs/<basin_id>_<name>/models/Regional-EA-LSTM-Lumped_<lr strategy>[_<run_tag>]/ (_concat, _none: before the tag), prefix
EALSTM- | LSTM-static- | LSTM-regional-lumped: _metrics_seeds.xlsx, _metrics_ens.xlsx, _S<seed>_best.pt,
_S<seed>_final.pt, _S<seed>_history.csv, _S<seed>_summary.json, _config.json, _predictions.parquet, plots/.

    python -m model.ea-lstm-lumped --basin 04 --phase all                    # configs/experiments.yaml, EA-LSTM
    python -m model.ea-lstm-lumped --basin 04 --phase all --variant concat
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
        assert self.inputs == "seq" and not self.statics, "the statics come from configs/experiments.yaml, not --statics"
        self.check_options()

    def gauge_config(self, model_name, station_code, seed):
        """model.regional's gauge Config under this model's name."""
        return replace(RegionRunConfig.gauge_config(self, model_name, station_code, seed), model_name=self.model_label)


def main(argv=None):
    run_main(EALSTMLumpedRunConfig, train_region, argv)


if __name__ == "__main__":
    main()
