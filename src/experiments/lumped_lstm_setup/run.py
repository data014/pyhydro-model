"""Train the runs of one phase in parallel (4 at a time by default): one process per run, one log per run.

    python -m experiments.lumped_lstm_setup.run --phase 1 --smoke                 # 1 epoch, seed 1, phase1_smoke/
    python -m experiments.lumped_lstm_setup.run --phase 1                         # 8 runs x 3 seeds
    python -m experiments.lumped_lstm_setup.run --phase 2 --init pytorch --output exp
    python -m experiments.lumped_lstm_setup.run --phase 1 --only kratzert_exp_statics --parallel 2
    python -m experiments.lumped_lstm_setup.run --phase 3                         # discretized, 3 seeds
    python -m experiments.lumped_lstm_setup.run --phase 5 --parallel 1            # forget-gate bias, 5 local runs

Each run: gauge selection (80 % availability over its periods), then model.regional.train_region (lumped) or
model.regional_dlstm.train_region_dlstm (discretized). Phases 4 and 5 (local) resume where they stopped; use
supervise.py to train phase 4 unattended. Logs:
<phase dir>/logs/<run name>.log. Exit code 1 if any run failed.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from .runs import PHASES, find, run_config
from .supervise import keep_awake


def phase_args(args) -> dict:
    return {"init": args.init, "output": args.output} if args.phase == "2" else {}


def train_one(args):
    import matplotlib
    matplotlib.use("Agg")
    from model.local import select_gauges

    spec = find(args.phase, args.one, **phase_args(args))
    if spec.approach == "discretized":
        from model.regional_dlstm import train_region_dlstm as train
    else:
        from model.regional import train_region as train
    cfg = run_config(spec, smoke=args.smoke)
    if spec.approach.startswith("local"):
        from .local_seeds import train as train_local
        return train_local(cfg, args.n_seeds)
    print(f"{args.one} ({spec.approach}) -> {cfg.run_dir}\ninit {cfg.init}, output {cfg.config_overrides['output_activation']}, "
          f"dynamic {cfg.dynamic_feature_names}, static {cfg.static_features or 'none'}, epochs {cfg.epochs}, "
          f"lr {cfg.config_overrides['lr_schedule']}, seeds {list(cfg.seeds)}", flush=True)
    select_gauges(cfg)
    train(cfg)


def launch(args):
    specs = PHASES[args.phase](**phase_args(args))
    if args.only:
        specs = [find(args.phase, name, **phase_args(args)) for name in args.only]
    log_dir = run_config(specs[0], smoke=args.smoke).run_dir.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    extra = ["--smoke"] if args.smoke else []
    extra += ["--init", args.init, "--output", args.output] if args.phase == "2" else []
    pending, running, codes, start = list(specs), {}, {}, time.time()
    keep_awake()                                # until this process ends
    while pending or running:
        while pending and len(running) < args.parallel:
            spec = pending.pop(0)
            log = open(log_dir / f"{spec.name}.log", "w", encoding="utf-8")
            cmd = [sys.executable, "-u", "-m", "experiments.lumped_lstm_setup.run", "--phase", args.phase,
                   "--one", spec.name, *extra]
            running[spec.name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                   stdin=subprocess.DEVNULL), log)
            print(f"{time.strftime('%H:%M:%S')} started {spec.name}", flush=True)
            time.sleep(5)                       # each run sizes its GPU cap from the memory free at its start
        for name, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                codes[name] = proc.returncode
                del running[name]
                print(f"{time.strftime('%H:%M:%S')} {'done' if proc.returncode == 0 else 'FAILED'} {name} "
                      f"(exit {proc.returncode}, {(time.time() - start) / 60:.1f} min)", flush=True)
        time.sleep(2)
    failed = [n for n, c in codes.items() if c]
    print(f"\n{len(codes) - len(failed)} of {len(codes)} runs done" + (f"; FAILED: {failed}" if failed else "")
          + f"\nlogs: {log_dir}")
    return 1 if failed else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=list(PHASES), required=True)
    p.add_argument("--smoke", action="store_true", help="1 epoch, seed 1, in <phase>_smoke/")
    p.add_argument("--init", choices=["kratzert", "pytorch"], help="phase 2: the best init of phase 1")
    p.add_argument("--output", choices=["linear", "exp"], help="phase 2: the best output of phase 1")
    p.add_argument("--only", nargs="+", help="run only these runs of the phase")
    p.add_argument("--parallel", type=int, default=4,
                   help="runs at the same time (default %(default)s: 8 lumped runs at once nearly filled the 32 GB of "
                        "RAM + page file)")
    p.add_argument("--one", help=argparse.SUPPRESS)                   # internal: train this run in this process
    p.add_argument("--n-seeds", type=int, help="phases 4 and 5 with --one: train the first N seeds only (default: all)")
    args = p.parse_args(argv)
    if args.phase == "2" and not (args.init and args.output):
        p.error("phase 2 needs --init and --output (the best of phase 1)")
    if args.one:
        return train_one(args) or 0
    return launch(args)


if __name__ == "__main__":
    sys.exit(main())
