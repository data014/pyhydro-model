"""Local-DLSTM on one pyhydro build (one mini-catchment size), with the settings of the old local_dlstm-h256b256 run.

    python -m experiments.unit_size_dlstm --outputs-dir ../outputs_min300                  # 3 gauges x 5 seeds
    python -m experiments.unit_size_dlstm --outputs-dir ../outputs_min300 --all-gauges     # every selected gauge (GPU)
    python -m experiments.unit_size_dlstm --outputs-dir ../outputs --run-tag dlstm-h256b256_qa    # the 15 km2 build

Everything is written inside the build: <outputs-dir>/04_krishna/models/local_<run-tag>/ (metrics xlsx, plots,
training_config.json, and gauges/<code>/: weights, history and config per seed). Train 1985-06-01..1995-05-31, test
1995-06-01..2005-05-31. A rerun with the same tag replaces the earlier results.
"""
import argparse
from pathlib import Path

import torch

from experiments.qa_rerun import GAUGES, OLD_LOCAL_SETTINGS, SEEDS
from model.local import LocalRunConfig, select_gauges, train_basin


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs-dir", type=Path, required=True, help="pyhydro output root, e.g. ../outputs_min300")
    p.add_argument("--gauges", nargs="+", default=GAUGES, help="trained in this order (default: %(default)s)")
    p.add_argument("--all-gauges", action="store_true", help="every gauge passing the 80 %% availability threshold")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--epochs", type=int, default=OLD_LOCAL_SETTINGS["epochs"])
    p.add_argument("--run-tag", default="dlstm-h256b256")
    p.add_argument("--threads", type=int, default=14, help="torch CPU threads")
    p.add_argument("--max-sequences", type=int, default=768,
                   help="(mini, day) sequences per pass; bounds memory (768: about 5 GB), not the result")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    overrides = {**OLD_LOCAL_SETTINGS["config_overrides"], "max_train_sequences": a.max_sequences}
    run_cfg = LocalRunConfig(**{**OLD_LOCAL_SETTINGS, "models": ("DLSTM",), "outputs_dir": a.outputs_dir.resolve(),
                                "seeds": tuple(a.seeds), "epochs": a.epochs, "run_tag": a.run_tag,
                                "config_overrides": overrides})
    selected = select_gauges(run_cfg)
    if not a.all_gauges:
        missing = [g for g in a.gauges if g not in set(selected["station_code"])]
        assert not missing, f"not selected on this build: {missing}"
        (selected.set_index("station_code").loc[a.gauges].reset_index()
         .to_csv(run_cfg.run_dir / "selected_gauges.csv", index=False))
    train_basin(run_cfg)


if __name__ == "__main__":
    main()
