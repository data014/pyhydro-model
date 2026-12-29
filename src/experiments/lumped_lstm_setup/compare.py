"""Compare the runs of one phase: a summary table, and paired per-gauge comparisons that change one factor.

    python -m experiments.lumped_lstm_setup.compare --phase 1
    python -m experiments.lumped_lstm_setup.compare --phase 2 --init pytorch --output exp
    python -m experiments.lumped_lstm_setup.compare --phase 3
    python -m experiments.lumped_lstm_setup.compare --phase 5

Writes in the phase folder:
    summary.csv         one row per run: medians over gauges of the seed-ensemble scores, train-to-test drop,
                        seed spread, single-seed runs with test NSE < 0
    pairs.csv           one row per one-factor pair (model.compare_runs): median test-NSE gain, B wins, p, verdict
    pairs/<A>__vs__<B>.txt   the full comparison of each pair (scorecard and per-gauge table)
Phase 1 factors: init, output, statics. Phase 2: schedule (A45 vs B50), statics. Phase 3: approach (lumped, from
phase 2, vs discretized with the same 5 statics), travel_time (discretized without vs with relative_travel_time),
and approach+travel_time (lumped vs discretized with relative_travel_time). Phase 4: the local runs against each other
and against the regional runs of phases 2 and 3, every run with the ensemble of seeds 1-3.
Phase 5: each initial forget-gate bias (FGB) against 5, with Holm-corrected p-values, a Friedman test over all six,
fgb_by_gauge.csv (NSE per gauge and FGB, best FGB) and fgb_effect.png. Its "test" scores (2000-2010) are validation
scores: they choose the FGB.
"""
import argparse
import contextlib
import io
from itertools import product

import numpy as np
import pandas as pd

from model.compare_runs import check_comparable, compare, find_metrics

from .run import phase_args
from .local_seeds import matched_dir
from .runs import (
    INITS,
    OUTPUTS,
    PHASES,
    SCHEDULES,
    phase3_lumped_partner,
    phase4_regional_partners,
    phase5_reference,
    run_config,
    statics_name,
)

SUMMARY = {"test NSE": "test_nse", "test MAE": "test_mae", "test |PBIAS|": "test_pbias",
           "high-flow NSE": "test_fhv_nse",
           "high-flow MAE": "test_fhv_mae", "low-flow MAE": "test_flv_mae", "train NSE": "train_nse"}


def pairs_of(phase, specs):
    """(factor, run A, run B): the runs differ in `factor` only. B is the second level of the factor."""
    by_name = {s.name: s for s in specs}
    if phase == "1":
        levels = {"init": INITS, "output": OUTPUTS, "statics": ("statics", "nostatics")}
        def name(levels_of_run):
            return "_".join(levels_of_run[k] for k in ("init", "output", "statics"))

        for init, output, st in product(*levels.values()):
            base = {"init": init, "output": output, "statics": st}
            for factor, (a, b) in levels.items():
                if base[factor] == a:
                    yield factor, by_name[name(base)], by_name[name(base | {factor: b})]
    elif phase == "4":
        regional, regional_st = by_name["kratzert_exp_A45_nostatics"], by_name["kratzert_exp_A45_statics"]
        llstm, dlstm, dlstm_st = (by_name[n] for n in ("local-llstm", "local-dlstm-nostatics", "local-dlstm-statics"))
        yield "regional vs local, lumped, no statics", regional, llstm
        yield "lumped vs discretized, local, no statics", llstm, dlstm
        yield "statics, local discretized", dlstm, dlstm_st
        yield "regional vs local, discretized, statics", by_name["regional-lstm-statics-discretized"], dlstm_st
        for local in (llstm, dlstm, dlstm_st):
            yield "regional-lumped with statics vs local", regional_st, local
    elif phase == "5":
        reference = by_name["local-llstm"]
        for run in specs:
            if run is not reference:
                yield "forget bias", reference, run
    elif phase == "3":
        lumped = next(s for s in specs if s.approach == "lumped")
        disc = {s.travel_time: s for s in specs if s.approach == "discretized"}
        if False in disc:
            yield "approach", lumped, disc[False]
        if False in disc and True in disc:
            yield "travel_time", disc[False], disc[True]
        if True in disc:
            yield "approach+travel_time", lumped, disc[True]
    else:
        stem = f"{specs[0].init}_{specs[0].output}"
        a_sched, b_sched = list(SCHEDULES)
        for st in ("statics", "nostatics"):
            yield "schedule", by_name[f"{stem}_{a_sched}_{st}"], by_name[f"{stem}_{b_sched}_{st}"]
        for sched in SCHEDULES:
            yield "statics", by_name[f"{stem}_{sched}_statics"], by_name[f"{stem}_{sched}_nostatics"]


def summary_row(spec, run_dir):
    ens_path, seeds_path = find_metrics(run_dir)
    ens, seeds = pd.read_excel(ens_path), pd.read_excel(seeds_path)
    row = {"run": spec.name, "approach": spec.approach, "init": spec.init, "output": spec.output, "statics": statics_name(spec.statics),
           "forget bias": spec.forget_bias, "epochs": spec.epochs, "gauges": int(ens["test_nse_ens"].notna().sum())}
    for label, stem in SUMMARY.items():
        values = ens[f"{stem}_ens"].abs() if "PBIAS" in label else ens[f"{stem}_ens"]
        row[label] = values.median()
    row["train-test drop"] = (ens["train_nse_ens"] - ens["test_nse_ens"]).median()
    cols = [c for c in seeds.columns if c.startswith("test_nse_s")]
    row["seed spread"] = seeds[cols].std(axis=1).median()
    row["seed runs NSE<0"] = int((seeds[cols] < 0).sum().sum())
    return row


def holm(p):
    """Holm-corrected p-values of a family of tests."""
    p = np.asarray(p, float)
    order, corrected = np.argsort(p), np.empty(len(p))
    corrected[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return corrected


def forget_bias_tables(specs, dirs):
    """-> (NSE per gauge and FGB of the seed ensemble, median NSE over gauges per seed and FGB, Friedman p)."""
    from scipy import stats
    specs = sorted(specs, key=lambda s: s.forget_bias)
    ens, seeds = {}, {}
    for s in specs:
        label = f"fgb{s.forget_bias:.0f}"
        ens_path, seeds_path = find_metrics(dirs[s.name])
        ens[label] = pd.read_excel(ens_path).set_index("Gauge_ID")["test_nse_ens"]
        per_seed = pd.read_excel(seeds_path)
        seeds[label] = per_seed[[c for c in per_seed.columns if c.startswith("test_nse_s")]].median()
    by_gauge = pd.DataFrame(ens)
    complete = by_gauge.dropna()
    p = stats.friedmanchisquare(*complete.T.values).pvalue
    by_gauge.insert(0, "best_fgb", complete.idxmax(axis=1).str.removeprefix("fgb").astype(int))
    return by_gauge, pd.DataFrame(seeds), p


def plot_forget_bias(path, by_gauge, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, ensemble = [int(c.removeprefix("fgb")) for c in seeds.columns], by_gauge[seeds.columns].median()
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (_, row) in enumerate(seeds.iterrows()):
        ax.scatter(x, row, color="#8a8a8a", s=28, label="single seed" if i == 0 else None)
    ax.plot(x, ensemble, "o-", color="#1f6fb4", label=f"ensemble of {len(seeds)} seeds")
    ax.set(xlabel="Initial forget-gate bias", ylabel=f"Median validation NSE ({len(by_gauge)} gauges)", xticks=x)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def report_forget_bias(phase_dir, specs, dirs, pairs):
    """Phase 5: add the Holm p-values to `pairs`, write the per-gauge table and the figure -> text to print."""
    pairs["p_holm"] = holm(pairs["p"])
    pairs["result"] = np.where(pairs["p_holm"] < 0.05, pairs["result"], "no clear winner")
    by_gauge, seeds, p = forget_bias_tables(specs, dirs)
    by_gauge.to_csv(phase_dir / "fgb_by_gauge.csv")
    plot_forget_bias(phase_dir / "fgb_effect.png", by_gauge, seeds)
    verdict = "the FGB changes the NSE" if p < 0.05 else "no detectable FGB effect"
    return (f"\nFriedman test over the {len(seeds.columns)} FGBs, {by_gauge['best_fgb'].notna().sum()} gauges: "
            f"p = {p:.4f} -> {verdict}\n\nmedian validation NSE over gauges, per seed:\n{seeds.to_string()}\n\n"
            f"gauges per best FGB:\n{by_gauge['best_fgb'].value_counts().sort_index().to_string()}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=list(PHASES), required=True)
    p.add_argument("--init", choices=list(INITS))
    p.add_argument("--output", choices=list(OUTPUTS))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    specs = PHASES[args.phase](**phase_args(args))
    phase_dir = run_config(specs[0], smoke=args.smoke).run_dir.parent
    if args.phase == "3":                                   # its lumped run is phase 2's, reused
        specs = [phase3_lumped_partner(), *specs]
    if args.phase == "4":                                   # the regional runs, reused
        specs = [*phase4_regional_partners(), *specs]
    if args.phase == "5":                                   # FGB 5, reused
        specs = [phase5_reference(), *specs]
    dirs = {s.name: run_config(s, smoke=args.smoke and s.phase == specs[-1].phase).run_dir for s in specs}
    dirs = {name: matched_dir(d) for name, d in dirs.items()}      # a run with more seeds: its seeds 1-3
    (phase_dir / "pairs").mkdir(exist_ok=True)

    summary = pd.DataFrame([summary_row(s, dirs[s.name]) for s in specs]).sort_values("test NSE", ascending=False)
    summary.to_csv(phase_dir / "summary.csv", index=False)

    rows = []
    for factor, a, b in pairs_of(args.phase, specs):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            check_comparable(dirs[a.name], dirs[b.name])
            (ea, sa), (eb, sb) = find_metrics(dirs[a.name]), find_metrics(dirs[b.name])
            card, table = compare(pd.read_excel(ea), pd.read_excel(eb), pd.read_excel(sa), pd.read_excel(sb),
                                  ("A", "B"))
        nse = card.iloc[0]
        rows.append({"factor": factor, "A": a.name, "B": b.name,
                     "median test-NSE gain B-A": float(table["test_nse_gain"].median()),
                     "B wins": nse["B wins"], "p": nse["p"], "result": nse["result"]})
        with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format",
                               "{:.3f}".format):
            text = (f"A = {a.name}\nB = {b.name}\n{out.getvalue()}\n{card.to_string(index=False)}\n\n"
                    f"{table.to_string()}\n")
        (phase_dir / "pairs" / f"{a.name}__vs__{b.name}.txt").write_text(text, encoding="utf-8")
    pairs = pd.DataFrame(rows)
    extra = report_forget_bias(phase_dir, specs, dirs, pairs) if args.phase == "5" else ""
    pairs.to_csv(phase_dir / "pairs.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(summary.to_string(index=False))
        print("\none-factor pairs (B vs A, test NSE per gauge):\n" + pairs.to_string(index=False))
        main_effects = pairs.groupby("factor")["median test-NSE gain B-A"].agg(["mean", "min", "max"])
        print("\nmedian test-NSE gain of the second level, over the pairs of each factor:\n"
              + main_effects.to_string())
        if extra:
            print(extra)
    print(f"\n-> {phase_dir / 'summary.csv'}, {phase_dir / 'pairs.csv'}, {phase_dir / 'pairs'}")
    return summary, pairs


if __name__ == "__main__":
    main()
