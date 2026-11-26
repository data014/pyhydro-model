"""Command line. One config for every basin; inputs come from the data_ingestion repo.

    pyhydro check configs/pyhydro.yaml --basin 06                  # check the basin's data_ingestion inputs
    pyhydro run   configs/pyhydro.yaml --basin 06                  # everything -> outputs/06_subernarekha/
    pyhydro run   configs/pyhydro.yaml --basin 06 --save-rasters   # also keep outputs/06_subernarekha/rasters/
"""

from __future__ import annotations

import argparse
import logging
import sys

from .config import load_config

log = logging.getLogger("pyhydro")


def _check(cfg, basin_id: str) -> int:
    from . import io
    from .ingestion import BasinInputs
    from .inputs_check import run_checks

    binp = BasinInputs.load(cfg.ingestion, basin_id)
    gate, _ = run_checks(cfg, binp)
    df = gate.frame()
    print(df[["check", "status", "detail"]].to_string(index=False, max_colwidth=110))
    out = cfg.output.dir / binp.slug / "checks.csv"  # replaced by the full checks of `pyhydro run`
    io.write_csv(df, out)
    n_fail = len(gate.failures())
    print(f"\n-> {out}\n" + (f"{n_fail} FAIL" if n_fail else "all input checks passed"))
    return 1 if n_fail else 0


def _run(cfg, basin_id: str, save_rasters: bool) -> int:
    from .run import run

    print(f"-> {run(cfg, basin_id, save_rasters=save_rasters)}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="pyhydro", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, text in (("check", "check the basin's data_ingestion inputs"),
                       ("run", "delineate the basin, then write attributes, forcings and gauge files")):
        sp = sub.add_parser(name, help=text)
        sp.add_argument("config", help="configs/pyhydro.yaml")
        sp.add_argument("--basin", required=True, help="CWC basin id (bacode), e.g. 06")
    sub.choices["run"].add_argument("--save-rasters", action="store_true",
                                    help="keep the working-grid rasters in outputs/<basin>/rasters/")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("pyogrio", "fiona", "rasterio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(args.config)
    if args.cmd == "check":
        return _check(cfg, args.basin)
    return _run(cfg, args.basin, args.save_rasters)


if __name__ == "__main__":
    sys.exit(main())
