"""Run any of the six experiments of configs/experiments.yaml with one command.

    python -m model.run --basin 04 --model all
    python -m model.run --basin 04 --model Local-LLSTM Local-DLSTM --lr-strategy plateau
    python -m model.run --basin 06 --model all --epochs 2 --seeds 1 --run-tag smoke

--model, --config and --basin are read here; every other flag goes to each model's runner (model.local --help lists
the shared ones: --phase, --epochs, --seeds, --lr-strategy, --run-tag, ...). The models run one after another; one that
fails is reported at the end and does not stop the others. Then: python -m model.compare_experiments --basin 04
"""
import argparse
import time
import traceback
from importlib import import_module
from pathlib import Path

from .experiment_config import CONFIG_FILE, MODELS, read_experiments


def run_model(name, config, argv):
    """Run one model of the central file with its runner's command line."""
    spec = MODELS[name]
    pick = ["--models", spec.unit] if spec.local else []
    import_module(f"model.{spec.module}").main(["--config", str(config), *pick, *argv])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--basin", required=True, help="CWC basin id, e.g. 04 (outputs/04_<name>/)")
    p.add_argument("--model", nargs="+", choices=[*MODELS, "all"], required=True)
    p.add_argument("--config", type=Path, default=CONFIG_FILE)
    a, rest = p.parse_known_args(argv)
    names = list(read_experiments(a.config)["models"]) if "all" in a.model else list(dict.fromkeys(a.model))
    failed = {}
    for i, name in enumerate(names, 1):
        print(f"\n{'=' * 100}\n{i}/{len(names)}  {name}\n{'=' * 100}")
        start = time.time()
        try:
            run_model(name, a.config, ["--basin", a.basin, *rest])
        except SystemExit as error:
            if error.code == 2:                             # a wrong flag: the same for every model
                raise
            if error.code:
                failed[name] = error.code
        except Exception as error:  # noqa: BLE001 - report it, run the other models
            traceback.print_exc()
            failed[name] = repr(error)
        print(f"\n{name}: {'FAILED' if name in failed else 'done'} after {(time.time() - start) / 60:.1f} min")
    if failed:
        raise SystemExit("failed:\n" + "\n".join(f"  {name}: {error}" for name, error in failed.items()))


if __name__ == "__main__":
    main()
