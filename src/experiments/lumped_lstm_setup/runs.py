"""The run table of the experiment: every phase, every run, and its settings.

Phase 1   init (kratzert | pytorch) x output (linear | exp) x statics (with | without): 8 runs, 1985-95 / 1995-2005
Phase 2   the best init + output of phase 1, on train 1985-2000 / test 2000-2010, with two lr schedules
          (A: 45 epochs, B: 50 epochs) x statics (with | without): 4 runs
Phase 3   the chosen setup (kratzert init, exp output, A45, statics) on the discretized approach, phase-2 period:
          regional-lstm-statics-discretized, with relative_travel_time as a 6th static (it varies between the
          mini-catchments), and regional-lstm-statics-discretized-no-rtt, with the 5 lumped statics only, to
          separate the approach from that static. Their lumped partner is phase 2's kratzert_exp_A45_statics,
          reused, not retrained.
Phase 4   the same setup on the local models (one model per gauge), phase-2 period: local-llstm (5 seeds),
          local-dlstm-nostatics and local-dlstm-statics (3 seeds; the 6 statics of phase 3). Their regional partners
          are phase 2's A45 runs, reused, not retrained.
Phase 5   effect of the initial forget-gate bias (FGB) on local-llstm: local-llstm-fgb0 .. local-llstm-fgb4 (3 seeds).
          FGB 5 is phase 4's local-llstm (its seeds 1-3), reused, not retrained.

Fixed in every run: 3 forcings, 5 statics (or none), 1 x 256 LSTM, dropout 0.3, 365 days, batch 256, forget-gate
bias 5 (phase 5: 0-4), NSE* loss (phases 4 and 5: per-gauge NSE loss), grad clip 1, no outlier removal, seeds 1-3 (local-llstm: 1-5). longest_flowpath_km is left out of the statics: r 0.97
with area_km2 over the 30 gauge watersheds.

Results: outputs/<basin>/models/lumped_lstm_setup/<phase>/<run name>/ (smoke runs: <phase>_smoke/). Training is
model.regional.train_region (lumped), model.regional_dlstm.train_region_dlstm (discretized) or local_seeds.train (local); the model is
the LSTM of model.ealstm (variant lstm_with_statics or none).
To add a phase: add a function returning its RunSpecs to PHASES.
"""
import importlib
from dataclasses import dataclass, field, replace
from pathlib import Path

EXPERIMENT = "lumped_lstm_setup"
BASIN = "04"
DYNAMIC = ["prcp(mm/day)", "tmin(C)", "tmax(C)"]
STATICS = {"topo": ["area_km2", "elev_mean", "slope_mean", "drainage_density"], "land": ["curve_number"]}
DISCRETIZED_STATICS = {"topo": [*STATICS["topo"], "relative_travel_time"], "land": ["curve_number"]}
MEMORY = dict(gpu_reserve_gb=1.0, gpu_max_gb=15.0, ram_reserve_gb=2.0)    # the limits of CLAUDE.md, for one run at a time
# local runs: how often the training NSE is scored
LOCAL_EVAL_EVERY = 15
SEEDS = (1, 2, 3)
INITS = ("kratzert", "pytorch")
OUTPUTS = ("linear", "exp")
FORGET_BIASES = (0.0, 1.0, 2.0, 3.0, 4.0)     # phase 5; 5 is phase 4's local-llstm

FIXED = dict(batch_size=256, seq_length=365, hidden_size=256, num_layers=1, dropout=0.3, weight_decay=0.0,
             eval_every=1, loss="nse_star", availability_threshold=0.8)
FIXED_CONFIG = dict(initial_forget_bias=5.0, gradient_clip_norm=1.0, outlier_action="none")

PERIOD_1 = dict(start_date="1985-06-01", train_period=("1985-06-01", "1995-05-31"),
                test_period=("1995-06-01", "2005-05-31"))
PERIOD_2 = dict(start_date="1985-06-01", train_period=("1985-06-01", "2000-05-31"),
                test_period=("2000-06-01", "2010-05-31"))
LR_30 = {1: 1e-3, 11: 5e-4, 21: 1e-4}                        # 30 epochs, as the earlier lumped runs
SCHEDULES = {"A45": (45, {1: 1e-3, 16: 5e-4, 31: 1e-4}),
             "B50": (50, {1: 1e-3, 16: 5e-4, 31: 2.5e-4, 41: 1.25e-4})}


@dataclass(frozen=True)
class RunSpec:
    """One run: what differs between the runs of the experiment."""
    phase: str
    name: str
    init: str
    output: str
    statics: bool
    period: dict
    epochs: int
    lr_schedule: dict = field(hash=False)
    approach: str = "lumped"
    travel_time: bool = False                    # discretized: relative_travel_time as a 6th static
    seeds: tuple = SEEDS
    forget_bias: float = FIXED_CONFIG["initial_forget_bias"]

    @property
    def variant(self) -> str:
        return "lstm_with_statics" if self.statics else "none"


def statics_name(statics: bool) -> str:
    return "statics" if statics else "nostatics"


def phase1() -> list[RunSpec]:
    return [RunSpec("phase1", f"{init}_{output}_{statics_name(s)}", init, output, s, PERIOD_1, 30, LR_30)
            for init in INITS for output in OUTPUTS for s in (True, False)]


def phase2(init: str, output: str) -> list[RunSpec]:
    assert init in INITS and output in OUTPUTS, (init, output)
    return [RunSpec("phase2", f"{init}_{output}_{schedule}_{statics_name(s)}", init, output, s, PERIOD_2, epochs, lr)
            for schedule, (epochs, lr) in SCHEDULES.items() for s in (True, False)]


def phase3() -> list[RunSpec]:
    epochs, lr = SCHEDULES["A45"]
    return [RunSpec("phase3", "regional-lstm-statics-discretized", "kratzert", "exp", True, PERIOD_2, epochs, lr,
                    approach="discretized", travel_time=True),
            RunSpec("phase3", "regional-lstm-statics-discretized-no-rtt", "kratzert", "exp", True, PERIOD_2, epochs,
                    lr, approach="discretized", travel_time=False)]


def phase3_lumped_partner() -> RunSpec:
    """Phase 3's lumped run: phase 2's kratzert_exp_A45_statics, same settings, already trained."""
    return find("2", "kratzert_exp_A45_statics", init="kratzert", output="exp")


def phase4() -> list[RunSpec]:
    epochs, lr = SCHEDULES["A45"]
    setup = ("kratzert", "exp")
    return [RunSpec("phase4", "local-llstm", *setup, False, PERIOD_2, epochs, lr, approach="local-lumped",
                    seeds=(1, 2, 3, 4, 5)),
            RunSpec("phase4", "local-dlstm-nostatics", *setup, False, PERIOD_2, epochs, lr,
                    approach="local-discretized"),
            RunSpec("phase4", "local-dlstm-statics", *setup, True, PERIOD_2, epochs, lr,
                    approach="local-discretized", travel_time=True)]


def phase4_regional_partners() -> list[RunSpec]:
    """Phase 4's regional runs, already trained: lumped without and with statics, and discretized with 6 statics."""
    return [find("2", "kratzert_exp_A45_nostatics", init="kratzert", output="exp"), phase3_lumped_partner(),
            find("3", "regional-lstm-statics-discretized")]


def phase5() -> list[RunSpec]:
    """local-llstm with another initial forget-gate bias, nothing else changed."""
    return [replace(phase5_reference(), phase="phase5", name=f"local-llstm-fgb{bias:.0f}", seeds=SEEDS,
                    forget_bias=bias) for bias in FORGET_BIASES]


def phase5_reference() -> RunSpec:
    """Phase 5's run with forget-gate bias 5: phase 4's local-llstm, already trained."""
    return find("4", "local-llstm")


PHASES = {"1": phase1, "2": phase2, "3": phase3, "4": phase4, "5": phase5}


def _config_class(approach: str):
    module, name = {"lumped": ("model.ea-lstm-lumped", "EALSTMLumpedRunConfig"),
                    "discretized": ("model.ea-lstm-discretized", "EALSTMDiscretizedRunConfig")}[approach]
    return getattr(importlib.import_module(module), name)


def local_config(spec: RunSpec, smoke=False, outputs_dir=None):
    """The model.local run config of a local run, trained seed by seed by local_seeds.train."""
    from model.local import LocalRunConfig

    @dataclass
    class LocalSetupConfig(LocalRunConfig):
        phase_dir: str = ""
        run_name: str = ""
        init: str = "kratzert"
        gpu_max_gb: float = None

        @property
        def run_dir(self) -> Path:
            return self.basin_dir / "models" / EXPERIMENT / self.phase_dir / self.run_name

    lumped = spec.approach == "local-lumped"
    assert not (lumped and spec.statics), "one node per model: its statics are constants"
    statics = (DISCRETIZED_STATICS if spec.travel_time else STATICS) if spec.statics else {}
    settings = {k: v for k, v in FIXED.items() if k != "loss"} | dict(
        **spec.period, basin=BASIN, epochs=spec.epochs, seeds=spec.seeds, models=("LLSTM" if lumped else "DLSTM",),
        loss_function="nse", eval_every=LOCAL_EVAL_EVERY, init=spec.init, run_name=spec.name,
        phase_dir=spec.phase + ("_smoke" if smoke else ""),
        **MEMORY,
        config_overrides={**FIXED_CONFIG, "initial_forget_bias": spec.forget_bias,
                          "lr_schedule": dict(spec.lr_schedule), "output_activation": spec.output,
                          "dynamic_feature_names": list(DYNAMIC), "use_static_features": spec.statics,
                          "static_features": {k: list(v) for k, v in statics.items()}, "model_name": spec.name})
    if outputs_dir is not None:
        settings["outputs_dir"] = outputs_dir
    cfg = LocalSetupConfig(**settings)
    return replace(cfg, epochs=1, seeds=(1,)) if smoke else cfg


def run_config(spec: RunSpec, smoke=False, outputs_dir=None):
    """The run config of `spec` (lumped, discretized or local). smoke: 1 epoch, seed 1, in <phase>_smoke/."""
    if spec.approach.startswith("local"):
        return local_config(spec, smoke, outputs_dir)
    base = _config_class(spec.approach)

    @dataclass
    class SetupRunConfig(base):
        phase_dir: str = ""
        run_name: str = ""

        @property
        def run_dir(self) -> Path:
            return self.basin_dir / "models" / EXPERIMENT / self.phase_dir / self.run_name

    statics = DISCRETIZED_STATICS if spec.travel_time else STATICS
    assert not (spec.travel_time and spec.approach == "lumped"), "relative_travel_time is 0 for a whole watershed"
    settings = dict(**FIXED, **spec.period, basin=BASIN, variant=spec.variant, init=spec.init,
                    dynamic_feature_names=list(DYNAMIC),
                    static_features={k: list(v) for k, v in statics.items()} if spec.statics else {},
                    epochs=spec.epochs, seeds=spec.seeds,
                    config_overrides={**FIXED_CONFIG, "initial_forget_bias": spec.forget_bias,
                                      "lr_schedule": dict(spec.lr_schedule), "output_activation": spec.output},
                    phase_dir=spec.phase + ("_smoke" if smoke else ""), run_name=spec.name)
    if spec.approach == "discretized":
        settings.update(MEMORY, resume=True)            # about 5 h per seed: a restart keeps the finished seeds
    if outputs_dir is not None:
        settings["outputs_dir"] = outputs_dir
    cfg = SetupRunConfig(**settings)
    return replace(cfg, epochs=1, seeds=(1,)) if smoke else cfg


def find(phase: str, name: str, **phase_args) -> RunSpec:
    specs = {s.name: s for s in PHASES[phase](**phase_args)}
    if name not in specs:
        raise SystemExit(f"phase {phase} has no run {name!r}; runs: {sorted(specs)}")
    return specs[name]
