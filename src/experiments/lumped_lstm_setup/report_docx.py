"""The Word report of report.py: lumped vs discretized LSTM with statics, Krishna basin.

Called by `python -m experiments.lumped_lstm_setup.report`; writes docs/lumped_vs_discretized/
lumped_vs_discretized_krishna.docx from the tables and figures that report.analyse() made. The numbers in the text
come from those results; the sentences that interpret them were written for these runs.
"""
import datetime
import re

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from scipy.stats import spearmanr

from .report import AREA_LABELS, GAIN_LIM, MODELS, OUT, SPLIT_CLIP, TRAIN

TEST = ("2000-06-01", "2010-05-31")
FILE = "lumped_vs_discretized_krishna.docx"


# ---------------------------------------------------------------------------------------------------- helpers
class Report:
    def __init__(self):
        self.doc = Document()
        for section in self.doc.sections:
            section.left_margin = section.right_margin = Cm(2.0)
            section.top_margin = section.bottom_margin = Cm(2.0)
        normal = self.doc.styles["Normal"]
        normal.font.name = "Calibri"
        normal.font.size = Pt(10.5)
        self.n_fig = self.n_tab = 0

    def h(self, text, level=1):
        self.doc.add_heading(text, level=level)

    def p(self, text, italic=False):
        """A paragraph; **bold** spans are bold."""
        para = self.doc.add_paragraph()
        for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
            run = para.add_run(part)
            run.bold = bool(i % 2)
            run.italic = italic
        return para

    def bullet(self, text):
        para = self.doc.add_paragraph(style="List Bullet")
        for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
            para.add_run(part).bold = bool(i % 2)

    def _caption(self, label, text):
        para = self.doc.add_paragraph(style="Caption")
        run = para.add_run(f"{label}. ")
        run.bold = True
        para.add_run(text)
        for run in para.runs:
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0x20, 0x20, 0x20)
            run.italic = False
        return para

    def figure(self, path, caption, width_cm=17.0):
        self.n_fig += 1
        self.doc.add_picture(str(path), width=Cm(width_cm))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._caption(f"Figure {self.n_fig}", caption)

    def table(self, df, caption, fmt=None, font=8.5, widths=None):
        """Caption above the table, as usual for tables."""
        self.n_tab += 1
        self._caption(f"Table {self.n_tab}", caption)
        fmt = fmt or {}
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Light Grid Accent 1"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for cell, col in zip(t.rows[0].cells, df.columns):
            cell.text = str(col)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for cell, col in zip(cells, df.columns):
                v = row[col]
                cell.text = (fmt[col](v) if col in fmt and pd.notna(v) else
                             "-" if (isinstance(v, float) and np.isnan(v)) else str(v))
        for r in t.rows:
            for i, cell in enumerate(r.cells):
                if widths:
                    cell.width = Cm(widths[i])
                for para in cell.paragraphs:
                    for run in para.runs:
                        run.font.size = Pt(font)
        self.doc.add_paragraph()

    def save(self, path):
        self.doc.save(path)


def f3(v):
    return f"{v:.3f}"


def f2(v):
    return f"{v:.2f}"


def signed(v):
    return f"{v:+.3f}"


def f0(v):
    return f"{v:,.0f}"


def pct(v):
    return f"{v:.1f}"


# ---------------------------------------------------------------------------------------------------- numbers
def facts(res):
    g, card, extra = res["per_gauge"], res["card"].set_index("metric"), res["extra"]
    ci = re.search(r"95% CI ([+-][\d.]+) to ([+-][\d.]+)", res["gain_ci"])
    big = g["area_km2"] >= 10000
    lumped_wins = g[g["gain"] <= 0].sort_values("gain")
    bt = res["tables"]["flow_bands"].set_index("band")
    nse_row = card.loc["Test NSE (deciding)"]
    return dict(
        n=len(g), med_a=nse_row["median A"], med_b=nse_row["median B"], wins=nse_row["B wins"], p=nse_row["p"],
        gain_med=g["gain"].median(), ci=(float(ci.group(1)), float(ci.group(2))) if ci else (np.nan, np.nan),
        big_n=int(big.sum()), big_wins=int((g["gain"][big] > 0).sum()), big_gain=g["gain"][big].median(),
        small_n=int((~big).sum()), small_wins=int((g["gain"][~big] > 0).sum()), small_gain=g["gain"][~big].median(),
        lumped_wins=lumped_wins, max_loss=-lumped_wins["gain"].min(),
        neg_a=int((g["nse_A"] < 0).sum()), neg_b=int((g["nse_B"] < 0).sum()),
        below_m1_a=g.loc[g["nse_A"] < -1, ["name", "nse_A"]], below_m1_b=int((g["nse_B"] < -1).sum()),
        drop_a=extra["A"]["train-test drop"], drop_b=extra["B"]["train-test drop"],
        spread_a=extra["A"]["seed spread"], spread_b=extra["B"]["seed spread"],
        bands=bt, card=card,
        ratio_high=(1 + bt.loc["high", "pbias, lumped"] / 100, 1 + bt.loc["high", "pbias, discretized"] / 100),
        ratio_low=(1 + bt.loc["low", "pbias, lumped"] / 100, 1 + bt.loc["low", "pbias, discretized"] / 100),
        low_gauges=int(bt.loc["low", "gauges"]),
    )


def row_of(table, cls):
    return table.set_index("class").loc[cls]


def split_facts(res):
    """Numbers of section 10: the gain split into discretizing (5 statics) and adding relative_travel_time."""
    g, steps = res["per_gauge"], res["tables"]["split"].set_index("step")
    big = g["area_km2"] >= 10000
    cols = {"discretizing": "gain_discretizing", "travel time": "gain_travel_time", "both": "gain"}
    return dict(
        steps=steps, medians=res["tables"]["split_medians"].set_index("run"),
        big={s: f"{int((g.loc[big, c] > 0).sum())}/{int(big.sum())}" for s, c in cols.items()},
        big_gain={s: g.loc[big, c].median() for s, c in cols.items()},
        rho={s: spearmanr(g["area_km2"], g[c])[0] for s, c in cols.items()},
        gauge=g.assign(name=g["name"].str.replace(" (seasonal)", "", regex=False)).set_index("name"),
        card={s: res["split_detail"][s][0].set_index("metric") for s in cols},
    )


def gain_names(g, names):
    return ", ".join(f"{g.loc[g['name'] == n, 'name'].iloc[0].replace(' (seasonal)', '')} "
                     f"{g.loc[g['name'] == n, 'gain'].iloc[0]:+.2f}" for n in names)


# ---------------------------------------------------------------------------------------------------- report
def write_docx(res) -> str:
    F, g, T, figs = facts(res), res["per_gauge"], res["tables"], res["figs"]
    S = split_facts(res)
    s_disc, s_tt, s_gauge = S["steps"].loc["discretizing"], S["steps"].loc["travel time"], S["gauge"]
    R = Report()
    lo, hi = F["ci"]
    area_t, dor_t, sto_t, dam_t, ari_t = (T[k] for k in ("area", "dor", "storage", "dam", "aridity"))
    drivers = T["drivers"].set_index("attribute")

    R.doc.add_heading("Lumped vs discretized LSTM with statics: Krishna basin", level=0)
    R.p(f"Regional LSTM, 29 gauges, test period {TEST[0]} to {TEST[1]}. Experiment lumped_lstm_setup, phases 2 "
        f"and 3. Written {datetime.date.today():%d %B %Y}.", italic=True)

    # 1 summary
    R.h("1. Summary")
    R.bullet(f"**The discretized model with relative_travel_time is better overall.** Median test NSE {F['med_b']:.3f} against "
             f"{F['med_a']:.3f} for the lumped model. It is better at {F['wins']} gauges (Wilcoxon p = "
             f"{F['p']:.3f}), and the median per-gauge gain is {F['gain_med']:+.3f} (95 % CI {lo:+.3f} to "
             f"{hi:+.3f}).")
    R.bullet(f"**The gain comes from the large catchments.** All {F['big_n']} gauges of 10,000 km² or more "
             f"improve (median gain {F['big_gain']:+.3f}). Below 10,000 km² it is {F['small_wins']} of "
             f"{F['small_n']} (median {F['small_gain']:+.3f}). Because the large catchments are also the ones "
             f"with the most dams, the gain also rises with the number of dams.")
    R.bullet(f"**High flows improve, low flows do not.** The median high-flow NSE rises from "
             f"{F['bands'].loc['high', 'nse, lumped']:.2f} to {F['bands'].loc['high', 'nse, discretized']:.2f}. "
             f"Both models over-predict the dry-season low flows many times over (median volume ratio "
             f"{F['ratio_low'][0]:.0f} lumped, {F['ratio_low'][1]:.0f} discretized), and the lumped model's "
             f"low-flow error is the smaller one.")
    R.bullet(f"**The lumped model wins at {len(F['lumped_wins'])} small gauges, but only by a little** (at most "
             f"{F['max_loss']:.2f} NSE). Most are humid Western Ghats gauges such as Koyna, Warunji and Shimoga.")
    R.bullet(f"**The weakest gauges are in the Bhima sub-basin** (Dhond, Narsingpur, Sarati, Takli, Kokangaon). The "
             f"discretized model improves them most, but all five stay below NSE 0 under both models.")
    R.bullet(f"**Discretizing alone is not enough.** With the same 5 statics as the lumped model, the discretized "
             f"model is better at only {s_disc['better at']} gauges (median gain {s_disc['median gain']:+.3f}, p = "
             f"{s_disc['p']:.2f}). The significant gain above needs both the mini-catchments and the sixth static, "
             f"relative_travel_time, and the advantage at large catchments appears only with that static "
             f"(Section 10).")

    # 2 runs
    R.h("2. The two runs")
    R.p("Both runs use the setup chosen in phases 1 and 2 of the experiment. They differ in how a gauge's "
        "catchment is represented (Table 1). In the lumped model, one node is the whole gauge watershed, with its "
        "rainfall and temperature averaged over it. In the discretized model, each mini-catchment upstream of the "
        "gauge is a node with its own forcing and statics; the model predicts the flow of each, and their sum is "
        "the gauge's flow. The discretized run also has a sixth static, relative_travel_time. A third run, "
        "discretized with the lumped model's 5 statics, shows how much that input matters; it is used only in "
        "Section 10 and Appendix A. Everywhere else, \"discretized\" means the run with 6 statics.")
    setup = pd.DataFrame([
        ["Run folder", "phase2/kratzert_exp_A45_statics", "phase3/regional-lstm-statics-discretized"],
        ["Nodes", "1 per gauge watershed (29)", "1 per mini-catchment (1,268 rows, 501 distinct)"],
        ["Dynamic inputs", "prcp, tmin, tmax", "prcp, tmin, tmax"],
        ["Static inputs", "area, elevation, slope, drainage density, curve number",
         "the same 5 + relative_travel_time"],
        ["Model", "1 LSTM layer × 256, dropout 0.3, 365-day window", "same"],
        ["Initialisation, output", "Kratzert (forget-gate bias 5), exp output", "same"],
        ["Training", "NSE* loss, batch 256, 45 epochs, lr 1e-3 / 5e-4 (from 16) / 1e-4 (from 31)", "same"],
        ["Periods", f"train {TRAIN[0]} to {TRAIN[1]}, test {TEST[0]} to {TEST[1]}", "same"],
        ["Seeds", "3, scored as the ensemble mean", "same"],
        ["Training time", "about 2.5 hours", "about 14.5 hours"],
    ], columns=["", "Lumped", "Discretized"])
    R.table(setup, "Setup of the two runs. Everything except the node layout and the sixth static is the same.",
            widths=[3.2, 6.9, 6.9])
    R.p("Throughout the report, a gauge's score is the score of the mean of the three seeds' predictions on the "
        "test days, and its **gain** is the discretized score minus the lumped score: a positive gain means the "
        "discretized model is better. Group results show the median over the gauges of the group and how many "
        "gauges improve. Groups hold only 4 to 14 gauges, so they show patterns, not proof; the only significance "
        "test is the paired one over all 29 gauges.")

    # 3 overall
    R.h("3. Overall performance")
    c = F["card"]
    R.p(f"Table 2 gives the paired comparison over all 29 gauges. The discretized model is clearly better on test "
        f"NSE, on bias and on high flows. MAE shows no clear winner, and the lumped model is better on low-flow MAE. "
        f"Both models over-fit the training years by about the same amount (median train-to-test NSE drop "
        f"{F['drop_a']:.3f} lumped, {F['drop_b']:.3f} discretized), and the seeds agree about as well "
        f"(median spread of test NSE over the seeds {F['spread_a']:.3f} and {F['spread_b']:.3f}).")
    sc = res["card"].rename(columns={"median A": "Lumped (median)", "median B": "Discretized (median)",
                                     "B wins": "Discretized better at", "result": "Result"})
    sc["Result"] = sc["Result"].str.replace("B better", "discretized better").str.replace("A better",
                                                                                          "lumped better")
    R.table(sc, f"Paired comparison of the two models over the 29 gauges (low-flow MAE: the {F['low_gauges']} "
                "gauges with a low-flow band). Medians over gauges of the 3-seed ensemble scores; p from the "
                "Wilcoxon signed-rank test. Train NSE is shown for over-fitting, not as a skill test.",
            fmt={"Lumped (median)": f3, "Discretized (median)": f3, "p": f3})
    clipped = ", ".join(f"{n.replace(' (seasonal)', '')} {v:.2f}" for n, v in
                        F["below_m1_a"].sort_values("nse_A").itertuples(index=False))
    R.p(f"Figure 1 shows the whole distribution of test NSE. The discretized curve lies to the right of the lumped "
        f"one in the negative tail and above NSE ≈ 0.5, which is where the median moves. Figure 2 pairs the gauges: "
        f"most points sit just above the 1:1 line, and a few far above it.")
    R.figure(figs["cdf"],
             f"Cumulative distribution (CDF) of test NSE ({TEST[0][:4]}-{TEST[1][:4]}) over the 29 gauges, lumped "
             f"(orange) and discretized (blue). Thick lines: 3-seed ensemble; faint lines: each single seed; "
             f"solid vertical line: NSE = 0; dotted horizontal line: CDF = 0.5, where each curve crosses at its "
             f"median. NSE below -1 is drawn at -1 (ensemble: {len(F['below_m1_a'])} lumped gauges, "
             f"{F['below_m1_b']} discretized). A curve further right is better. The discretized median is "
             f"{F['med_b'] - F['med_a']:.3f} higher ({F['med_b']:.3f} against {F['med_a']:.3f}), and its "
             f"single seeds also lie right of the lumped seeds above NSE 0.5.", width_cm=13)
    R.figure(figs["scatter"],
             f"Test NSE of each gauge: lumped (x) against discretized (y), 3-seed ensembles. Each point is one "
             f"gauge; blue: discretized better ({F['wins'].split('/')[0]} gauges), orange: lumped better "
             f"({len(F['lumped_wins'])}). Solid diagonal: 1:1 line (equal NSE); dotted lines: NSE = 0. NSE below "
             f"-1 is drawn at -1 (lumped: {clipped}). Labels: gauges with a gain of at least 0.15 or a negative "
             f"NSE. The largest gains are at poorly simulated Bhima gauges "
             f"({gain_names(g, ['Dhond', 'Narsingpur'])}) and at the large downstream gauges "
             f"({gain_names(g, ['Mantralayam', 'Bawapuram'])}), while every lumped win lies within "
             f"{F['max_loss']:.2f} of the diagonal.", width_cm=11.5)

    # 4 flow bands
    R.h("4. High, medium and low flows")
    b = F["bands"]
    R.p("The test days of each gauge are split by its own training flows, as the runs' FHV and FLV scores are: "
        "**high** flows are at or above the gauge's training 98th percentile, **low** flows at or below its 30th "
        "percentile, and **medium** flows lie between. Table 3 and Figure 3 compare the models in each band.")
    bt = res["tables"]["flow_bands"].copy()
    bt["vol. ratio, lumped"] = 1 + bt["pbias, lumped"] / 100
    bt["vol. ratio, discretized"] = 1 + bt["pbias, discretized"] / 100
    bt.loc[bt["band"] == "low", ["nse, lumped", "nse, discretized"]] = np.nan
    bt.loc[bt["band"] == "low", "nse: discretized better at"] = "-"
    bt = bt[["band", "gauges", "median days per gauge", "nse, lumped", "nse, discretized",
             "nse: discretized better at", "mae, lumped", "mae, discretized", "mae: discretized better at",
             "vol. ratio, lumped", "vol. ratio, discretized", "|pbias|: discretized better at"]]
    bt.columns = ["Band", "Gauges", "Days per gauge", "NSE L", "NSE D", "NSE: D better", "MAE L (m³/s)",
                  "MAE D (m³/s)", "MAE: D better", "Vol. ratio L", "Vol. ratio D", "|bias|: D better"]
    R.table(bt, "Scores within each flow band (L: lumped, D: discretized; medians over gauges). Volume ratio = "
                "predicted / observed volume = 1 + PBIAS/100; 1 means no bias. Low-band NSE is left out: the "
                "observed low flows vary so little that NSE is meaningless there. Ten gauges have no low band, "
                "because at least 30 % of their training days have zero flow.",
            fmt={c: f3 for c in ("NSE L", "NSE D")} | {c: f2 for c in ("MAE L (m³/s)", "MAE D (m³/s)",
                                                                         "Vol. ratio L", "Vol. ratio D")},
            font=8)
    R.p(f"**High flows.** The discretized model is better at {b.loc['high', 'nse: discretized better at']} gauges "
        f"on NSE (median {b.loc['high', 'nse, lumped']:.2f} to {b.loc['high', 'nse, discretized']:.2f}). Both "
        f"models still under-predict the flood volume: the median volume ratio is {F['ratio_high'][0]:.2f} "
        f"lumped and {F['ratio_high'][1]:.2f} discretized, so floods are about a third too small.")
    R.p(f"**Medium flows.** No clear difference: the discretized model is better at "
        f"{b.loc['medium', 'nse: discretized better at']} gauges on NSE and {b.loc['medium', 'mae: discretized better at']} "
        f"on MAE, and both are close to unbiased (volume ratio about 1).")
    R.p(f"**Low flows.** Both models over-predict the dry-season flows many times over (median volume ratio "
        f"{F['ratio_low'][0]:.0f} lumped, {F['ratio_low'][1]:.0f} discretized). The absolute error is small "
        f"(median MAE {b.loc['low', 'mae, lumped']:.1f} and {b.loc['low', 'mae, discretized']:.1f} m³/s), but the "
        f"lumped model is better at {F['low_gauges'] - int(b.loc['low', 'mae: discretized better at'].split('/')[0])} "
        f"of {F['low_gauges']} gauges. A likely reason: with an exp output, a node can never predict zero flow, and "
        f"the discretized model sums dozens of these small positive flows, so it adds more water in the dry "
        f"season than one watershed node does.")
    R.figure(figs["bands"],
             "(a) Test NSE within the high-flow band (observed ≥ the gauge's training 98th percentile) and the "
             "medium band (between its training 30th and 98th percentiles); (b) predicted / observed volume ratio "
             "(1 + PBIAS/100) in all three bands, the low band being observed ≤ the training 30th percentile. "
             "Each point is one gauge; orange: lumped, blue: discretized; grey lines join the same gauge; bars: "
             "medians. Solid line: NSE = 0 in (a), ratio = 1 (no bias) in (b). In (a), NSE below -3 is drawn at "
             "-3; (b) has a log scale, with values outside 0.1-100 drawn at the edge. n under each band. The "
             f"discretized model lifts the median high-flow NSE from {b.loc['high', 'nse, lumped']:.2f} to "
             f"{b.loc['high', 'nse, discretized']:.2f}, but both models over-predict low flows by a factor of "
             f"{F['ratio_low'][0]:.0f} to {F['ratio_low'][1]:.0f}.")

    # 5 area
    R.h("5. Catchment area")
    a_big = row_of(area_t, "> 30,000")
    a_mid = row_of(area_t, "10,000-30,000")
    R.p(f"Table 4 and Figure 4 split the gauges into five area classes. Below 5,000 km² the two models are about "
        f"equal (the median gain is about 0, and the lumped model wins 7 of the 12). From 5,000 km² up the "
        f"discretized model wins at all 17 gauges, and the gain grows with area: median "
        f"{a_mid['median gain']:+.3f} for 10,000-30,000 km² ({a_mid['discretized better at']}) and "
        f"{a_big['median gain']:+.3f} above 30,000 km² ({a_big['discretized better at']}). Probably, a large "
        f"catchment holds many mini-catchments with different rainfall and different travel times to the gauge, and the "
        f"discretized model sees them separately while the lumped model averages them away. The travel time matters "
        f"most here: without relative_travel_time as an input, the area effect disappears (Section 10).")
    group_fmt = {"median test NSE, lumped": f3, "median test NSE, discretized": f3, "median gain": signed}
    R.table(area_t.rename(columns={"class": "Area (km²)"}),
            "Test NSE by catchment-area class: number of gauges, median NSE of each model, median gain "
            "(discretized - lumped) and the gauges where the discretized model is better.", fmt=group_fmt)
    R.figure(figs["area"],
             "Test NSE by catchment-area class. Each point is one gauge; orange: lumped, blue: discretized; grey "
             "lines join the same gauge; bars: medians of each model; solid line: NSE = 0. NSE below -1 is drawn "
             "at -1. n under each class. The discretized model is better at every gauge above 10,000 km² "
             f"(median gain {F['big_gain']:+.3f}), while below 5,000 km² the two models are about equal.",
             width_cm=14)

    # 6 regulation
    R.h("6. Regulation by dams")
    R.p("Regulation is measured three ways (Table 5, Figure 5): the **degree of regulation** (DOR: total "
        "reservoir storage upstream divided by the mean annual flow volume; 1 means the dams can hold a whole "
        "year's flow), the **storage depth** (storage spread over the catchment, in mm), and the **number of "
        "dams**. Six gauges have no dam upstream; they are the same six in all three measures.")
    reg = pd.concat([t.assign(measure=m) for m, t in (("DOR", dor_t), ("storage depth", sto_t),
                                                      ("number of dams", dam_t))])
    reg = reg[["measure", "class", "n", "median test NSE, lumped", "median test NSE, discretized", "median gain",
               "discretized better at"]]
    R.table(reg, "Test NSE by regulation class, for three measures of regulation (columns as in Table 4).",
            fmt=group_fmt)
    d_hi, s_mid, n_mid, n_hi = (row_of(dor_t, "> 0.8"), row_of(sto_t, "100-250 mm"), row_of(dam_t, "4-10"),
                                row_of(dam_t, "> 10"))
    R.p(f"The discretized model gains most at the heavily regulated gauges: median gain {d_hi['median gain']:+.3f} "
        f"at DOR > 0.8 ({d_hi['discretized better at']}), {s_mid['median gain']:+.3f} at 100-250 mm of storage "
        f"({s_mid['discretized better at']}), and {n_mid['median gain']:+.3f} with 4-10 dams "
        f"({n_mid['discretized better at']}) and {n_hi['median gain']:+.3f} with more than 10 "
        f"({n_hi['discretized better at']}). The number of dams separates the gains best. But the gauges with many "
        f"dams are the large ones (Spearman ρ = {drivers.loc['number of dams', 'rho with catchment area']:.2f} "
        f"between the number of dams and area), so this is largely the area effect again. Neither model has "
        f"reservoir operation as an input, and the gauges with more than 10 dams stay the weakest "
        f"(median NSE {n_hi['median test NSE, lumped']:.2f} lumped, {n_hi['median test NSE, discretized']:.2f} "
        f"discretized). Note that the unregulated class has a low median NSE because it holds the small "
        f"semi-arid gauges, not because of the dams.")
    R.figure(figs["regulation"],
             "Test NSE by regulation class: (a) degree of regulation (storage / mean annual flow volume), (b) "
             "reservoir storage depth over the catchment, (c) number of dams upstream. Each point is one gauge; "
             "orange: lumped, blue: discretized; grey lines join the same gauge; bars: medians; solid line: NSE = "
             "0. NSE below -1 is drawn at -1. n under each class. The discretized model is better at all "
             f"{int(n_mid['n']) + int(n_hi['n'])} gauges with 4 or more dams, where the lumped model is weakest.")

    # 7 climate
    R.h("7. Climate")
    ar_s, ar_d, ar_h = row_of(ari_t, "semi-arid"), row_of(ari_t, "dry sub-humid"), row_of(ari_t, "humid")
    R.p(f"Climate is classed by the UNESCO aridity index P/PET of each watershed: semi-arid 0.2-0.5, dry "
        f"sub-humid 0.5-0.65, humid above 0.65 (Table 6, Figure 6). The discretized model is better at "
        f"{ar_s['discretized better at']} semi-arid gauges (median gain {ar_s['median gain']:+.3f}) and "
        f"{ar_d['discretized better at']} dry sub-humid ones ({ar_d['median gain']:+.3f}), but only "
        f"{ar_h['discretized better at']} humid ones ({ar_h['median gain']:+.3f}). The humid gauges are mostly the "
        f"small Western Ghats catchments, where both models already do well (median NSE about 0.75) and one node "
        f"describes the catchment well enough. Figure 6b shows the same thing against mean annual rainfall: every "
        f"large gain is at a gauge with less than 1,000 mm, and every gauge above 1,300 mm has a gain within "
        f"±0.05 or a small loss (at most -0.10).")
    R.table(ari_t.rename(columns={"class": "Climate"}),
            "Test NSE by UNESCO aridity class (P/PET: semi-arid 0.2-0.5, dry sub-humid 0.5-0.65, humid > 0.65; "
            "columns as in Table 4).", fmt=group_fmt)
    R.figure(figs["climate"],
             "(a) Test NSE by aridity class (P/PET). Each point is one gauge; orange: lumped, blue: discretized; "
             "grey lines join the same gauge; bars: medians; solid line: NSE = 0; NSE below -1 drawn at -1; n "
             "under each class. (b) NSE gain (discretized - lumped) against the watershed's mean annual rainfall; "
             "blue: discretized better, orange: lumped better; solid line: gain = 0; gains above 0.6 are drawn at "
             "0.6 as triangles, with their value in the label. Labels: gains of at least 0.15. The discretized "
             f"model is better at {ar_s['discretized better at']} semi-arid gauges, and all its large gains are "
             "at gauges with less than 1,000 mm of rain a year.")

    # 8 map
    R.h("8. Where in the basin")
    R.p("Figure 7 maps the scores. Both models do well in the south (the upper Tungabhadra) and the west (the "
        "upper Krishna), and both do poorly in the north-west, in the Bhima sub-basin (Dhond, Narsingpur and "
        "Takli on the Bhima, Sarati on the Nira, Kokangaon on the Bor). The gain map shows that the discretized "
        "model's biggest gains are at those Bhima gauges, and at the large downstream gauges of the lower "
        "Tungabhadra (Mantralayam, Bawapuram) and its tributary the Vedavati (T. ramapuram). The red points, "
        "where the lumped model is better, are mostly small humid catchments on the western edge (Koyna, "
        "Warunji).")
    R.figure(figs["map"],
             "Test NSE of each gauge on the Krishna basin: (a) lumped, (b) discretized, (c) gain (discretized - "
             "lumped). Each marker is one gauge at its snapped outlet, sized by catchment area (key below the "
             "maps); lines: rivers of Strahler order 5 or more, thicker for higher order; dark outline: basin "
             "boundary. (a, b) red-yellow-blue scale, NSE below -1 drawn at -1; (c) red-blue scale, blue where the "
             f"discretized model is better, gains beyond ±{GAIN_LIM} drawn at the end of the scale; labels: gains of "
             "at least 0.1 in size. Both models are weakest in the Bhima sub-basin (north-west), and that is where, "
             "together with the large downstream gauges, the discretized model gains most (Dhond +1.53, "
             "Narsingpur +1.45).")

    # 9 drivers
    R.h("9. Which factor matters most?")
    dt = T["drivers"]
    R.p(f"Area, regulation and climate overlap on the Krishna: the large catchments tend to be the regulated, drier "
        f"ones downstream. Table 7 ranks each attribute by how well it orders the gains (Spearman ρ). Catchment area "
        f"orders the gains best (ρ = {drivers.loc['catchment area', 'rho with NSE gain']:.2f}, p = "
        f"{drivers.loc['catchment area', 'p']:.3f}), followed by the number of dams "
        f"(ρ = {drivers.loc['number of dams', 'rho with NSE gain']:.2f}), which itself follows area closely "
        f"(ρ = {drivers.loc['number of dams', 'rho with catchment area']:.2f}). The degree of regulation "
        f"(ρ = {drivers.loc['degree of regulation', 'rho with NSE gain']:.2f}) and aridity "
        f"(ρ = {drivers.loc['aridity index P/PET', 'rho with NSE gain']:.2f}) matter less and are not significant. "
        f"With 29 gauges the factors cannot be fully separated, but the simplest reading is that the discretized "
        f"model helps where one watershed node hides the most: large catchments with many sub-areas. Section 10 "
        f"shows that it does so only when it also knows the travel time.")
    R.table(dt, "Spearman rank correlation of the NSE gain (discretized - lumped) with each gauge attribute, and "
                "of each attribute with catchment area (29 gauges). Positive ρ: the gain rises with the "
                "attribute.", fmt={"rho with NSE gain": f2, "p": f3, "rho with catchment area": f2})

    # 10 split of the gain
    R.h("10. Discretizing or travel time?")
    med, card_t = S["medians"], S["card"]["travel time"]
    both = S["steps"].loc["both"]

    def nse(name, col):
        return f"{s_gauge.loc[name, col]:.2f}"

    R.p(f"The discretized model differs from the lumped one in two ways: the mini-catchments and the sixth static, "
        f"relative_travel_time. A third run, discretized with only the lumped model's 5 statics and otherwise the "
        f"same setup and seeds, splits the gain into these two steps (Table 8, Figure 8).")
    R.p(f"**Neither step is significant on its own; together they are.** The median test NSE rises at each step, "
        f"{med.loc['L5', 'NSE']:.3f} to {med.loc['D5', 'NSE']:.3f} to {med.loc['D6', 'NSE']:.3f}. But gauge by "
        f"gauge, discretizing alone helps about as many gauges as it hurts ({s_disc['better at']} better, p = "
        f"{s_disc['p']:.2f}), and so, nearly, does adding travel time ({s_tt['better at']}, p = {s_tt['p']:.2f}). "
        f"Only the two together give a gain at most gauges ({both['better at']}, p = {both['p']:.3f}). So the "
        f"gain cannot be credited to discretizing alone.")
    names = {"L5": "lumped, 5 statics", "D5": "discretized, 5 statics", "D6": "discretized, 6 statics"}
    st = S["steps"].reset_index()
    st = pd.DataFrame({
        "Step": st["step"].map({"discretizing": "Discretizing", "travel time": "Adding travel time",
                                "both": "Both"}),
        "From": st["from"].map(names), "To": st["to"].map(names),
        "Median NSE": [f"{a:.3f} to {b_:.3f}" for a, b_ in zip(st["median NSE from"], st["median NSE to"])],
        "Median gain (95 % CI)": [f"{m:+.3f} ({a:+.3f} to {b_:+.3f})" for m, a, b_ in
                                  zip(st["median gain"], st["ci low"], st["ci high"])],
        "Better at": st["better at"], "p": st["p"],
        "Better at, 10,000 km² or more": st["step"].map(S["big"])})
    R.table(st, "The gain in test NSE split into its two steps, over the 29 gauges (3-seed ensembles). Median gain: "
                "the median of the per-gauge gains, which is not the difference of the two medians. CI: bootstrap "
                "confidence interval; p: Wilcoxon signed-rank test. Better at: gauges where the run in the \"To\" "
                "column has the higher NSE; the last column counts only the large gauges.",
            fmt={"p": f3}, font=8, widths=[2.1, 2.3, 2.5, 2.2, 3.2, 1.5, 1.2, 2.2])
    R.p(f"**Travel time is what helps the large downstream gauges.** Without it, the discretized model is better "
        f"than the lumped one at only {S['big']['discretizing']} gauges of 10,000 km² or more, and the gain no longer "
        f"rises with area (Spearman ρ = {S['rho']['discretizing']:.2f}, against {S['rho']['both']:.2f} with travel "
        f"time). Adding it lifts Mantralayam from {nse('Mantralayam', 'nse_no_rtt')} to "
        f"{nse('Mantralayam', 'nse_B')} and Bawapuram from {nse('Bawapuram', 'nse_no_rtt')} to "
        f"{nse('Bawapuram', 'nse_B')}, in all three seeds. A likely reason: the model sums the mini-catchments' "
        f"flows without routing them, so relative_travel_time is its only direct information on how late each "
        f"one's water arrives. It also helps on high flows (lower high-flow MAE at "
        f"{card_t.loc['High-flow MAE m3/s', 'B wins']} gauges, p = {card_t.loc['High-flow MAE m3/s', 'p']:.3f}).")
    R.p(f"**In the Bhima sub-basin it is the other way round.** Discretizing alone brings the largest gains of the "
        f"whole comparison, and travel time takes part of them back: Dhond goes from {nse('Dhond', 'nse_A')} "
        f"(lumped) to {nse('Dhond', 'nse_no_rtt')} with 5 statics and {nse('Dhond', 'nse_B')} with 6, and Sarati "
        f"from {nse('Sarati', 'nse_A')} to {nse('Sarati', 'nse_no_rtt')} and {nse('Sarati', 'nse_B')}. At both, the "
        f"5-static run beats the 6-static one in all three seeds. The sixth static also makes the model fit the "
        f"training years more closely (median train NSE {card_t.loc['Train NSE (not a skill test)', 'median A']:.3f} "
        f"to {card_t.loc['Train NSE (not a skill test)', 'median B']:.3f}), so over-fitting at these regulated "
        f"gauges is a possible reason, but this run does not test it.")
    n_disc, n_tt = (int(S["steps"].loc[s, "better at"].split("/")[0]) for s in ("discretizing", "travel time"))
    R.figure(figs["split"],
             f"Gain in test NSE against catchment area (log scale) for the two steps: (a) discretizing with the "
             f"same 5 statics (discretized - lumped), (b) adding relative_travel_time to the discretized model (6 "
             f"statics - 5 statics). Each point is one gauge, coloured by the better run: orange lumped "
             f"({F['n'] - n_disc} gauges in a), light blue discretized with 5 statics ({n_disc} in a, "
             f"{F['n'] - n_tt} in b), dark blue discretized with 6 statics ({n_tt} in b). Solid line: gain = 0; dashed "
             f"line: median gain. Gains beyond ±{SPLIT_CLIP} are drawn at ±{SPLIT_CLIP} as triangles, with their "
             f"value in the label; labels: gains of at least 0.15 in size. Travel time adds "
             f"{s_gauge.loc['Mantralayam', 'gain_travel_time']:+.2f} and "
             f"{s_gauge.loc['Bawapuram', 'gain_travel_time']:+.2f} NSE at the large gauges Mantralayam and "
             f"Bawapuram, but costs {-s_gauge.loc['Dhond', 'gain_travel_time']:.2f} at Dhond and "
             f"{-s_gauge.loc['Sarati', 'gain_travel_time']:.2f} at Sarati in the Bhima sub-basin.")

    # 11 conclusions
    R.h("11. Conclusions and caveats")
    R.bullet(f"**Use the discretized model, with relative_travel_time, for large gauges and for floods.** "
             f"It is better at every gauge above "
             f"10,000 km² and on high flows, and better overall (median NSE {F['med_b']:.3f} against "
             f"{F['med_a']:.3f}).")
    R.bullet(f"**Do not credit the gain to discretizing alone.** With the same 5 statics, the discretized and the "
             f"lumped model do not differ significantly (p = {s_disc['p']:.2f}); keep relative_travel_time as an "
             f"input when discretizing.")
    R.bullet("**For small humid catchments, the lumped model is as good** and about six times faster to train.")
    R.bullet("**Low flows are a problem for both models**: they over-predict dry-season flows many times over, the "
             "discretized model more. An output that can reach zero, or a low-flow term in the loss, would be "
             "the place to start.")
    R.bullet(f"**The Bhima sub-basin stays poor** under both models (NSE below 0 at five gauges). Most of it is "
             f"regulated and semi-arid, and its flows are probably shaped by dam releases and irrigation that "
             f"neither model sees. The discretized run without travel time does better there (Dhond "
             f"{nse('Dhond', 'nse_no_rtt')}), but three of the five stay below 0.")
    R.bullet("**Caveats.** (1) Three seeds per run: in single seeds the discretized model with travel time "
             "beats the lumped one at 13, 9 and 11 of the 13 gauges of 10,000 km² or more, not at all of them as in "
             "the ensemble. (2) Groups hold 4 to 14 gauges, "
             "so group results are patterns, not proof. (3) One test period (2000-2010) and one basin.")

    # appendix
    R.h("Appendix A. Per-gauge results")
    R.p("Table 9 lists every gauge, from the smallest to the largest catchment.")
    pg = g.sort_values("area_km2").reset_index()
    pg = pg[["Gauge_ID", "name", "area_km2", "dor", "n_dams", "aridity_p_pet", "nse_A", "nse_B", "gain", "nse_no_rtt",
             "fhv_nse_A", "fhv_nse_B", "flv_mae_A", "flv_mae_B"]]
    pg["name"] = pg["name"].str.replace(" (seasonal)", " (s)")
    pg.columns = ["Gauge", "Name", "Area km²", "DOR", "Dams", "P/PET", "NSE L", "NSE D", "Gain", "NSE D5", "High NSE L",
                  "High NSE D", "Low MAE L", "Low MAE D"]
    R.table(pg, "Per-gauge test scores (L: lumped, D: discretized, D5: discretized without "
                "relative_travel_time; 3-seed ensembles). Gain: D - L. High NSE: NSE on high-flow "
                "days (≥ training 98th percentile); Low MAE: MAE on low-flow days (≤ training 30th percentile), "
                "in m³/s; '-' where a gauge has no low band. DOR: degree of regulation; (s): seasonal gauge.",
            fmt={"Area km²": f0, "DOR": f2, "Dams": lambda v: f"{int(v)}", "P/PET": f2, "NSE L": f2,
                 "NSE D": f2, "NSE D5": f2, "Gain": lambda v: f"{v:+.2f}", "High NSE L": f2, "High NSE D": f2,
                 "Low MAE L": lambda v: f"{v:.1f}", "Low MAE D": lambda v: f"{v:.1f}"}, font=7)

    R.h("Appendix B. Methods and files")
    R.bullet("Scores: NSE, MAE (m³/s) and PBIAS (%) of the mean of the 3 seeds' predictions on the observed test "
             "days. Paired comparison and the bootstrap confidence interval of the median gain: "
             "model.compare_runs.")
    R.bullet("The third run (Section 10, NSE D5 in Table 9): phase3/regional-lstm-statics-discretized-no-rtt.")
    R.bullet("Flow bands: percentiles of each gauge's observed training flows after the 365-day warm-up; they "
             "reproduce the runs' FHV and FLV scores exactly.")
    R.bullet("Degree of regulation = total reservoir storage upstream (million m³) / (mean flow in mm/day × area × "
             "365.25 / 1000). Storage depth = storage / area. Dams, storage and climate attributes: "
             "outputs/04_krishna/gauges/attributes/ (anth.csv, clim.csv, hydro.csv).")
    R.bullet("Aridity classes follow UNESCO: P/PET 0.2-0.5 semi-arid, 0.5-0.65 dry sub-humid, above 0.65 humid.")
    R.bullet("Rebuild: python -m experiments.lumped_lstm_setup.report (from src/). Figures in figures/, every "
             "table as CSV in tables/, next to this document in docs/lumped_vs_discretized/.")

    path = OUT / FILE
    R.save(path)
    return str(path)
