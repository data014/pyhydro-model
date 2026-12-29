"""The Word report of local_report.py: local against regional LSTMs, Krishna basin.

Called by `python -m experiments.lumped_lstm_setup.local_report`. The numbers in the text come from the results; the
sentences that interpret them were written for these runs (phase 4, trained 23-24 December 2026).
"""
import datetime

import pandas as pd

from .local_report import KEYS, LABEL, SECONDARY
from .report_docx import Report, f2, f3, signed

FILE = "local_vs_regional_krishna.docx"
COMPARISON = {("R", "L"): "Regional lumped vs local lumped, both without statics",
              ("L", "D"): "Local lumped vs local discretized, both without statics",
              ("D", "DS"): "Local discretized without vs with 6 statics",
              ("RS", "L"): "Regional lumped, 5 statics vs local lumped, no statics",
              ("RS", "D"): "Regional lumped, 5 statics vs local discretized, no statics",
              ("RS", "DS"): "Regional lumped, 5 statics vs local discretized, 6 statics",
              ("RD", "DS"): "Regional discretized vs local discretized, both with 6 statics"}


def p_text(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def write_docx(res, out):
    T, figs, scores = res["tables"], res["figs"], res["scores"]
    runs, pairs = T["runs"].set_index("key"), T["pairs"].set_index(["A", "B"])
    sec, n = T["secondary"].set_index(["A", "B"]), len(scores)
    nse, seeds = runs["test NSE"], T["single_seeds"].set_index("model")
    minutes = {k: pd.read_csv(res["runs"][k]["dir"] / "scores_by_seed.csv")["minutes"].mean() for k in ("L", "D", "DS")}

    def flipped(pair, score):
        """'25 of 29': gauges where A, the regional model, is better."""
        wins, total = map(int, sec.loc[pair, f"{score}: B better"].split("/"))
        return f"{total - wins} of {total}"

    R = Report()
    R.doc.add_heading("Local vs regional LSTM: Krishna basin", level=0)
    R.p(f"One LSTM per gauge against one LSTM for all gauges. {n} gauges, trained on 1985-2000, tested on June 2000 to "
        f"May 2010. Written {datetime.date.today():%d %B %Y}.", italic=True)

    # 1
    R.h("1. Summary")
    R.bullet(f"**On test NSE, the local models and the regional lumped model with statics are level.** Median NSE is "
             f"{nse['L']:.3f} (local lumped), {nse['D']:.3f} (local discretized) and {nse['DS']:.3f} (local discretized "
             f"with 6 statics), against {nse['RS']:.3f} for the regional model. Gauge by gauge, none of these "
             "differences is statistically significant.")
    R.bullet(f"**The regional models with statics make smaller everyday errors.** The regional lumped model has the "
             f"lower mean absolute error at {flipped(('RS', 'L'), 'MAE')} gauges against the local lumped model and at "
             f"{flipped(('RS', 'DS'), 'MAE')} against the local discretized model with statics. Low flows show it most: "
             f"the median low-flow error is {runs.loc['RS', 'low-flow MAE']:.0f} m³/s, against "
             f"{runs.loc['L', 'low-flow MAE']:.0f} and {runs.loc['DS', 'low-flow MAE']:.0f} m³/s.")
    R.bullet(f"**Splitting the catchment into mini-catchments did not help the local model.** The discretized model is "
             f"better at {pairs.loc[('L', 'D'), 'B wins']} of {n} gauges, which is what chance would give, and takes "
             f"about {minutes['D'] / minutes['L']:.0f} times longer to train.")
    R.bullet(f"**The 6 statics may help the local discretized model, but this is not proven.** The median NSE rises from "
             f"{nse['D']:.3f} to {nse['DS']:.3f}, but only {pairs.loc[('D', 'DS'), 'B wins']} of {n} gauges improve.")
    R.bullet(f"**The regional discretized model has the highest median NSE ({nse['RD']:.3f}).** Its lead "
             f"over the local discretized model with the same statics is not significant on NSE, but it has the lower mean "
             f"absolute error at {flipped(('RD', 'DS'), 'MAE')} gauges. Of the six, it is the best choice for this basin.")

    # 2
    R.h("2. The models")
    R.p("Six models are compared (Table 1). A **local** model is trained on one gauge only, so there are 29 of them. A "
        "**regional** model is one LSTM trained on all 29 gauges together. A **lumped** model treats the whole gauge "
        "watershed as one unit. A **discretized** model predicts the flow of every mini-catchment upstream and adds "
        "them up. The three local models were trained for this report. The three regional models had already been "
        "trained with the same setup and were reused.")
    six = "area, mean elevation, mean slope, drainage density, curve number, relative travel time"
    five = "the same without relative travel time"
    R.table(pd.DataFrame([
        ["Local lumped", "none", "1-5", f"{minutes['L']:.0f} minutes"],
        ["Local discretized", "none", "1-3", f"{minutes['D'] / 60:.1f} hours"],
        ["Local discretized", six, "1-3", f"{minutes['DS'] / 60:.1f} hours"],
        ["Regional lumped", "none", "1-3", "reused"], ["Regional lumped", five, "1-3", "reused"],
        ["Regional discretized", "the same 6", "1-3", "reused"]],
        columns=["Model", "Static inputs", "Seeds", "Training time per seed"]),
        "The six models. All use daily rainfall and minimum and maximum temperature as dynamic inputs. The regional "
        "lumped model has 5 statics because relative travel time is 0 for a whole watershed.",
        widths=[3.8, 7.6, 1.8, 3.8])
    R.p("The rest of the setup is the same for all six: one LSTM layer with 256 units, a 365-day window, dropout 0.3, "
        "batch size 256 and 45 epochs. The learning rate is 0.001 for epochs 1-15, 0.0005 for 16-30 and 0.0001 for 31-45. "
        "No outliers were removed. Training covers 1 June 1985 to 31 May 2000 and testing 1 June 2000 to 31 May 2010. The "
        "gauges are the 29 with observations on more than 80 % of the days.")
    R.p("**How the scores are made.** Each model is trained several times from different random starts (seeds), and the "
        "predictions are averaged before scoring. Averaging more seeds can raise the score by itself, so every "
        "comparison uses seeds 1-3 of both models. The two extra seeds of the local lumped model appear only in Table 5.")

    # 3
    R.h("3. Overall scores")
    R.p(f"Table 2 gives the median scores over the gauges, and Figure 1 the full distribution of test NSE. The regional "
        f"models fit the training years better (median train NSE {runs.loc['RS', 'train NSE']:.2f} with statics, against "
        f"{runs.loc['L', 'train NSE']:.2f} to {runs.loc['DS', 'train NSE']:.2f} for the local models), but they also lose "
        f"more between training and testing.")
    cols = {"test NSE": "Test NSE", "test MAE": "MAE (m³/s)", "test |PBIAS|": "|PBIAS| (%)",
            "high-flow NSE": "High-flow NSE", "low-flow MAE": "Low-flow MAE (m³/s)", "train NSE": "Train NSE",
            "train-test drop": "NSE drop, train to test", "gauges NSE < 0": "Gauges with NSE < 0"}
    one = "{:.1f}".format
    R.table(T["runs"][["model", *cols]].rename(columns={"model": "Model", **cols}),
            f"Median scores over the {n} gauges in the test period (average of seeds 1-3). High flows are days at or above "
            "the 98th percentile of the gauge's training flows, low flows days at or below the 30th percentile. Low-flow "
            "MAE covers 19 gauges: at the other 10 the low flows are all zero, so the scoring code gives no value.",
            fmt={"Test NSE": f3, "MAE (m³/s)": one, "|PBIAS| (%)": one, "High-flow NSE": f2, "Low-flow MAE (m³/s)": one,
                 "Train NSE": f3, "NSE drop, train to test": f3}, font=8,
            widths=[4.0, 1.5, 1.7, 1.6, 1.8, 1.9, 1.5, 1.8, 1.7])
    below = {k: int((scores[f"nse_{k}"] < -1).sum()) for k in KEYS}
    clipped = ", ".join(f"{LABEL[k][0].lower() + LABEL[k][1:]}: {v}" for k, v in below.items() if v)
    R.figure(figs["cdf"], f"Cumulative distribution of test NSE over the {n} gauges for the six models, one curve per "
             "model; a curve further to the right is better. The legend gives each median. The regional discretized model "
             "is dashed. Solid vertical line: NSE = 0, as good as predicting the mean flow; dotted horizontal line: half "
             f"of the gauges. NSE below -1 is drawn at -1 ({clipped}). The curves lie close together except around the "
             f"median, where the regional discretized model leads with {nse['RD']:.3f}, and in the negative tail, where "
             f"the regional lumped models have {below['R']} (no statics) and {below['RS']} (5 statics) gauges below -1.",
             width_cm=14.0)

    # 4
    R.h("4. Gauge-by-gauge comparison")
    lead = pairs.loc[("R", "L")]
    d = scores["nse_DS"] - scores["nse_RD"]
    R.p("Medians can differ because of a few gauges in the middle of the ranking. A fairer test compares two models at "
        "the same gauge and asks which one wins more often and by how much. Table 3 and Figure 2 do this for test NSE.")
    t = pairs.reset_index()
    t = pd.DataFrame({"Comparison (A vs B)": [COMPARISON[k] for k in zip(t["A"], t["B"])],
                      "B better at": [f"{w} of {m}" for w, m in zip(t["B wins"], t["n"])],
                      "B better, seeds 1 / 2 / 3": t["B wins per seed"].str.replace(", ", " / "),
                      "Median gain of B": t["gain"].map(lambda v: signed(v) if abs(v) >= 0.0005 else "0.000"),
                      "95 % interval": [f"{a:+.3f} to {b:+.3f}" for a, b in zip(t["ci_low"], t["ci_high"])],
                      "p": t["p"].map(p_text), "p, corrected": t["p_holm"].map(p_text)})
    R.table(t, "Paired comparison of test NSE. Gain: NSE of B minus NSE of A at the same gauge. The 95 % interval of the "
            "median gain is from a bootstrap over the gauges. p is from the Wilcoxon signed-rank test; the corrected p "
            "(Holm) accounts for making seven comparisons. Below 0.05 counts as significant.",
            widths=[5.6, 1.7, 2.3, 1.7, 2.9, 1.3, 1.6])
    R.bullet(f"**No comparison is significant after correction.** The closest is regional against local without statics: "
             f"the local lumped model is better at {lead['B wins']} of {n} gauges (median gain {lead['gain']:+.3f}, p = "
             f"{lead['p']:.3f}, corrected {lead['p_holm']:.3f}). This suggests that a regional model needs statics to tell "
             "its gauges apart, but it does not prove it.")
    R.bullet(f"**The regional discretized model's higher median is not a general lead.** The local discretized model with "
             f"the same statics is better at {pairs.loc[('RD', 'DS'), 'B wins']} of {n} gauges. The gap in the medians "
             f"comes from a few gauges near the middle: Mantralayam, T. ramapuram and Bawapuram, where the regional model "
             f"is ahead by {-d[scores['name'] == 'Mantralayam'].iloc[0]:.2f}, "
             f"{-d[scores['name'] == 'T. ramapuram'].iloc[0]:.2f} and {-d[scores['name'] == 'Bawapuram'].iloc[0]:.2f}.")
    R.p("The other scores do separate the models (Table 4). The regional models with statics have the lower mean absolute "
        "error at most gauges, and the lower low-flow error at nearly all of them. NSE hardly sees this, because it is "
        "dominated by the few large floods.")
    names = list(SECONDARY)
    t = sec.reset_index()
    R.table(pd.DataFrame({"Comparison (A vs B)": [COMPARISON[k] for k in zip(t["A"], t["B"])],
                          **{m: [f"{w.replace('/', ' of ')} ({p_text(p)})" for w, p in
                                 zip(t[f"{m}: B better"], t[f"{m}: p"])] for m in names}})
            .rename(columns={"low-flow MAE": "Low-flow MAE", "high-flow NSE": "High-flow NSE"}),
            "Gauges where model B is better on the other scores, with the corrected p in brackets (Wilcoxon signed-rank, "
            "Holm correction over the seven comparisons of each score).", widths=[6.2, 2.7, 2.7, 2.7, 2.7])
    hf = sec.loc[("R", "L")]
    R.p(f"Without statics, the regional lumped model is weaker on high flows: the local lumped model has the better "
        f"high-flow NSE at {hf['high-flow NSE: B better'].replace('/', ' of ')} gauges (corrected p "
        f"{p_text(hf['high-flow NSE: p'])}). Even so, the high-flow NSE is negative in the median for all six models "
        "(Table 2): within the flood days, none of them beats the mean flood flow at a typical gauge.")
    R.figure(figs["scatter"], f"Test NSE of two models at the same gauge, for the first six comparisons of Table 3. Each "
             f"point is one of the {n} gauges, in the colour of the model that is better there (colours as in Figure 1). "
             "Solid line: equal NSE, so above it the model on the vertical axis is better; dotted lines: NSE = 0. NSE "
             "below -1 is drawn at -1. The text gives the number of gauges above the line, the median gain of the model on "
             "the vertical axis and the corrected p. Most points lie close to the line, and no comparison has a corrected "
             f"p below {pairs['p_holm'].min():.2f}.", width_cm=16.5)

    # 5
    R.h("5. How much the random start matters")
    L = seeds.loc[LABEL["L"]]
    single = [L[f"seed {i}"] for i in range(1, 6)]
    R.p(f"Table 5 shows how far the median NSE moves with the random start alone. The local lumped model ranges from "
        f"{min(single):.3f} to {max(single):.3f} over its five seeds. Its three-seed average scores {nse['L']:.3f} and its "
        f"five-seed average {L['average of all 5']:.3f}, so more seeds did not raise it further. Differences of about 0.1 "
        "between two median values in this report can therefore be chance.")
    t = seeds.reset_index().rename(columns={"model": "Model", **{f"seed {i}": f"Seed {i}" for i in range(1, 6)},
                                            "average of seeds 1-3": "Seeds 1-3 averaged",
                                            "average of all 5": "All 5 averaged"})
    R.table(t, f"Median test NSE over the {n} gauges for each seed, and for the averaged predictions. Only the local lumped "
            "model has seeds 4 and 5.", fmt={c: f3 for c in t.columns[1:]},
            widths=[4.6, 1.5, 1.5, 1.5, 1.5, 1.5, 2.3, 2.3])

    # 6
    R.h("6. Catchment size")
    area, large = T["area"].set_index("area_class"), scores["area_km2"] >= 10_000
    mid, big = area.loc["10,000-30,000"], area.loc["> 30,000"]
    others = [f"nse_{k}" for k in KEYS if k != "RD"]
    ahead = int((scores["nse_RD"] > scores["nse_DS"])[large].sum())
    R.p(f"Figure 3 groups the gauges by catchment area. Below 10,000 km² no model stands out. Above it, the regional "
        f"discretized model has the highest median: {mid['nse_RD']:.2f} against {mid[others].min():.2f} to "
        f"{mid[others].max():.2f} for the other models in the 10,000-30,000 km² class, and {big['nse_RD']:.2f} against "
        f"{big[others].min():.2f} to {big[others].max():.2f} in the largest. These classes are small, however, and gauge by "
        f"gauge the lead is not general: it beats the local discretized model with statics at {ahead} of the "
        f"{int(large.sum())} gauges above 10,000 km².")
    R.figure(figs["area"], "Test NSE by catchment area. Each point is one gauge, coloured by model; the thick bar is the "
             "median of the class, and n is its number of gauges. Solid line: NSE = 0. NSE below -1 is drawn at -1. The "
             f"regional discretized model has the highest median above 10,000 km² ({mid['nse_RD']:.2f} and "
             f"{big['nse_RD']:.2f} in the two classes).", width_cm=16.5)
    neg = scores[[f"nse_{k}" for k in KEYS]] < 0
    always = scores.loc[neg.all(axis=1), "name"].tolist()
    mostly = scores.loc[(neg.sum(axis=1) >= 5) & ~neg.all(axis=1), "name"].tolist()
    R.p(f"The same gauges fail in almost every model. {' and '.join(always)} have a negative NSE in all six models, and "
        f"{', '.join(mostly[:-1])} and {mostly[-1]} in five of the six. All are in the Bhima sub-basin. Changing from "
        "regional to local training does not solve them.")

    # 7
    R.h("7. Example hydrographs")
    (a, ya), (b, yb), (c, yc) = res["hydrograph_info"]
    R.p(f"Figure 4 shows one year at three gauges, chosen by a fixed rule and not by eye: the gauge where the local "
        f"discretized model with statics gains most on the regional lumped model with statics ({a}), a gauge with a middle "
        f"gain ({b}), and the one where it loses most ({c}).")
    R.figure(figs["hydrographs"], "Observed and predicted daily discharge for one June-May year at three gauges. Black: "
             "observed, with gaps where it is missing; colours: average of seeds 1-3 of each model. The NSE in the legend "
             "is for the whole test period. The gauges are chosen by NSE gain among those where at least one of the two "
             "models has NSE above 0, and the year is the one with the median observed mean flow among years with at least "
             "330 observed days. The three models make the same large mistakes: at Yadgir all predict a flood of 3,000 m³/s or "
             "more in August 2008 where less than 900 was observed, and at Honnali all reach only about half of the "
             "observed peak of 6,700 m³/s or less.", width_cm=16.0)

    # 8
    R.h("8. Conclusions and limits")
    R.bullet("**For this basin, use the regional discretized model.** It has the highest median NSE, and smaller "
             "absolute and low-flow errors than the local discretized model at most gauges. The earlier report on lumped "
             "and discretized models found it better than the regional lumped model on NSE as well.")
    R.bullet(f"**The local lumped model is a strong, cheap baseline.** It needs no statics and trains in about "
             f"{minutes['L']:.0f} minutes per seed for all {n} gauges.")
    R.bullet("**A local model works only at the gauge it was trained on.** All scores here are for gauges used in training. "
             "Skill at ungauged sites was not tested for any model.")
    R.p("**Limits of this comparison**").paragraph_format.keep_with_next = True
    R.bullet("The initialisation, output and learning-rate schedule were chosen on the regional lumped model, partly on the "
             "same 2000-2010 test years. This favours the regional models, and the local models might do better with their "
             "own settings.")
    R.bullet("There are 29 gauges in one basin, and some lie downstream of others, so they are not fully independent. The "
             "real uncertainty is larger than the p-values suggest.")
    R.bullet("Three seeds per model are few, as Table 5 shows.")
    R.bullet("The regional models are trained with NSE*, the multi-gauge form of the NSE loss used for the local models. For "
             "one gauge the two differ only by a constant factor.")

    # appendix
    R.doc.add_page_break()
    R.h("Appendix: test NSE at every gauge")
    R.p("Table 6 lists the test NSE of every model at every gauge.")
    t = T["per_gauge"][["name", "area_km2", *[f"nse_{k}" for k in KEYS]]].copy()
    t["name"] = t["name"].str.replace(" (seasonal)", "")
    t.columns = ["Gauge", "Area (km²)", *[LABEL[k] for k in KEYS]]
    R.table(t, "Test NSE per gauge (average of seeds 1-3), sorted by catchment area.",
            fmt={"Area (km²)": "{:,.0f}".format, **{LABEL[k]: f2 for k in KEYS}}, font=8,
            widths=[2.9, 1.9, 2.0, 2.1, 2.1, 2.0, 2.0, 2.1])
    path = out / FILE
    R.save(path)
    return str(path)
