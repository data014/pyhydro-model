"""Build docs/lstm_models.html: the LSTM model family for Krishna, in one self-contained page.

    venv_pyhydro\\Scripts\\python.exe docs\\build_lstm_models.py

The text is in docs/lstm_models.template.html; this script fills its {{placeholders}} with charts (inline SVG),
tables and the paper figures (base64). Read-only on outputs/.

A model is "pending" until outputs/04_krishna/models/<folder>/ holds a *_metrics_ens.xlsx with all 30 gauges (see
MODELS). Re-run the script after a run finishes: the model then gets its place in the plots and score tables. No score
is ever typed in by hand for a model that has not been run.
"""
import argparse
import base64
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
BASIN = ROOT / "outputs" / "04_krishna"
TABLES = DOCS / "results" / "tables"
RECORD = ("1985-06-01", "2005-05-31")       # train + test of the current runs
MIN_DAYS = 350                              # observed days for a water year to count as complete
N_GAUGES = 30

# key: (label, folder under models/, interpretability score, colour slot)
MODELS = {
    "L": ("Local-LLSTM", "local_llstm-h256b256", 0.0, 1),
    "D": ("Local-DLSTM", "local_dlstm-h256b256", 0.5, 2),
    "R": ("Regional-LLSTM", "regional_llstm_h256b256", 0.0, 3),
    "F": ("Fine-tuned, full", "basic_finetune_full", 0.0, 4),
    "H": ("Fine-tuned, head", "basic_finetune_head", 0.5, 5),
    "E": ("EA-LSTM", "regional_ealstm_lumped", 1.0, 6),
    "M": ("MC-LSTM", "local_mclstm", 2.5, 7),
    "T": ("Tree-LSTM", "nested_treelstm", 1.0, 8),
}
DRY = 0.6                                   # P/PET below this = dry, as in docs/results/make_3_models_figures.py
REGULATED = 0.5                             # dam storage / annual flow above this = regulated, same source

# Published median NSE on CAMELS-US. (label, interpretability, NSE, kind, basin set, source)
PUBLISHED = [
    ("LSTM", 0.0, 0.758, "lstm", "A", "Kratzert et al. 2019, Table 3, ensemble of 8. Hoedt et al. 2021 report 0.763"),
    ("EA-LSTM", 1.0, 0.742, "lstm", "A", "Kratzert et al. 2019, Table 3, ensemble of 8"),
    ("MC-LSTM", 2.5, 0.744, "lstm", "A", "Hoedt et al. 2021, ensemble of 10"),
    ("HBV", 3.5, 0.676, "concept", "A", "calibrated per basin; Kratzert et al. 2019, Table 3"),
    ("SAC-SMA", 3.5, 0.603, "concept", "A", "calibrated per basin; Kratzert et al. 2019, Table 3"),
    ("LSTM", 0.0, 0.720, "lstm", "B", "Feng et al. 2022, Table 2, single model"),
    ("δHBV", 3.5, 0.715, "hybrid", "B", "Feng et al. 2022, Table 2, single model"),
]

# (label, first year, last year or None = ongoing, group)
COVERAGE = [
    ("IMD rain and temperature", 1967, None, "use"),
    ("CWC daily discharge", 1967, None, "use"),
    ("GLEAM4 “a” evaporation", 1980, None, "add"),
    ("MSWEP rain", 1979, None, "add"),
    ("CHIRPS rain", 1981, None, "add"),
    ("Reservoir storage (Hou 2022)", 1984, 2015, "add"),
    ("Irrigated area, grid (HID)", 1900, 2005, "add"),
    ("Irrigated area, district (ICRISAT)", 1966, 2017, "add"),
    ("Vegetation, GIMMS NDVI", 1981.5, 2015, "add"),
    ("CAMELS-IND", 1980, 2020, "add"),
    ("ESA CCI land cover", 1992, 2022, "late"),
    ("MODIS vegetation and ET", 2000, None, "late"),
    ("GRACE water storage", 2002, None, "late"),
    ("GLEAM4 “b” evaporation", 2003, None, "late"),
]

esc = lambda s: html.escape(str(s), quote=True)  # noqa: E731


# ------------------------------------------------------------------------------------------------ data
def load_run(models_dir, folder):
    """The run's ensemble metrics by gauge (None if the folder holds no metrics file)."""
    files = sorted((models_dir / folder).glob("*_metrics_ens.xlsx"))
    return pd.read_excel(files[0]).set_index("Gauge_ID") if files else None


def water_balance(gauges, codes):
    """Mean annual rain, PET and runoff (mm) over the complete water years (Jun-May) of RECORD."""
    q = pd.read_csv(BASIN / "gauges" / "streamflow.csv")
    q.index = pd.to_datetime(q[["year", "month", "day"]])
    rows = {}
    for c in codes:
        f = pd.read_csv(BASIN / "gauges" / "forcings" / f"{c}.csv")
        f.index = pd.to_datetime(f[["year", "month", "day"]])
        d = pd.DataFrame({"p": f["prcp(mm/day)"], "pet": f["pet(mm/day)"],
                          "q": q[c] * 86.4 / gauges.area_km2[c]})[RECORD[0]:RECORD[1]]
        year = (d.index - pd.DateOffset(months=5)).year
        n = d.q.notna().groupby(year).sum()
        d = d[year.isin(n[n >= MIN_DAYS].index)]
        d = d[d.q.notna()]
        rows[c] = {"years": int((n >= MIN_DAYS).sum()), **(d.mean() * 365.25).to_dict()}
    t = pd.DataFrame(rows).T
    t["ratio"] = t.q / t.p
    return t


def downstream_links(gauges, codes):
    """{gauge: next selected gauge downstream, or None}, from the mini-catchments each gauge drains."""
    up = {c: set(re.split(r"[\s,;]+", str(gauges.upstream_mini_ids[c]).strip("[] "))) for c in codes}
    return {a: min((b for b in codes if up[a] < up[b]), key=lambda b: len(up[b]), default=None) for a in codes}


def statics_table():
    """Per-gauge regional scores without and with statics, from docs/presentation/regional_statics.md."""
    rows = []
    for line in (DOCS / "presentation" / "regional_statics.md").read_text(encoding="utf-8").splitlines():
        cell = [x.strip().replace("−", "-") for x in line.strip().strip("|").split("|")]
        if len(cell) == 7 and re.fullmatch(r"[\d,]+", cell[1]):
            rows.append((cell[0], float(cell[2]), float(cell[3]), float(cell[4])))
    return pd.DataFrame(rows, columns=["name", "local", "without", "with_"])


def lora_table(models_dir, local):
    """Mean over the seeds present of regional (seed 2) and LoRA test NSE, next to the local ensemble."""
    files = sorted((models_dir / "finetuning_lora_qa").glob("seed*/adapter_summary.csv"))
    t = pd.concat([pd.read_csv(f) for f in files]).groupby("Gauge_ID").agg(
        name=("name", "first"), regional=("base_test_nse", "mean"), lora=("test_nse", "mean"), n=("test_nse", "size"))
    t["local"] = local.test_nse_ens.reindex(t.index)
    return t


# ------------------------------------------------------------------------------------------------- svg
class Svg:
    def __init__(self, w, h, label):
        self.w, self.h, self.parts = w, h, [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}">']

    def add(self, s):
        self.parts.append(s)

    def line(self, x1, y1, x2, y2, cls="grid", style=""):
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}" style="{style}"/>')

    def text(self, x, y, s, cls="", anchor="start"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{esc(s)}</text>')

    def dot(self, x, y, color, tip, r=5, hollow=False, shape="o"):
        style = f"fill:var(--surface);stroke:{color};stroke-width:2" if hollow else f"fill:{color}"
        ring = "" if hollow else " ring"
        if shape == "d":
            k = r * 1.25
            mark = (f'<path class="mark{ring}" style="{style}" d="M{x:.1f} {y - k:.1f}L{x + k:.1f} {y:.1f}'
                    f'L{x:.1f} {y + k:.1f}L{x - k:.1f} {y:.1f}Z"/>')
        else:
            mark = f'<circle class="mark{ring}" style="{style}" cx="{x:.1f}" cy="{y:.1f}" r="{r}"/>'
        self.add(f'<g data-tip="{esc(tip)}"><circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="{r + 6}"/>{mark}</g>')

    def done(self):
        return "".join(self.parts) + "</svg>"


def scale(d0, d1, r0, r1):
    return lambda v: r0 + (v - d0) / (d1 - d0) * (r1 - r0)


def slot(n):
    return f"var(--s{n})"


def legend(items):
    """items: (label, colour, kind); kind dot | ring | line | diamond."""
    return '<div class="legend">' + "".join(
        f'<span><i class="k-{kind}" style="--c:{color}"></i>{esc(label)}</span>' for label, color, kind in items) + "</div>"


def table(head, rows, num=()):
    cell = lambda t, i, v: f'<{t}{" class=num" if i in num else ""}>{v}</{t}>'  # noqa: E731
    return ('<div class="scroll"><table><thead><tr>' + "".join(cell("th", i, h) for i, h in enumerate(head))
            + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(cell("td", i, v) for i, v in enumerate(r)) + "</tr>" for r in rows)
            + "</tbody></table></div>")


def figure(svg, legend_html="", data=""):
    details = f"<details><summary>Show the numbers</summary>{data}</details>" if data else ""
    return f'{legend_html}<div class="plot">{svg}</div>{details}'


f2 = lambda v: "–" if pd.isna(v) else f"{v:.2f}".replace("-", "−")  # noqa: E731


# ---------------------------------------------------------------------------------------------- charts
def chart_cdf(runs):
    w, h, l, r, t, b = 860, 330, 56, 16, 12, 46
    lo = -0.4
    x, y = scale(lo, 1, l, w - r), scale(0, 1, h - b, t)
    s = Svg(w, h, "Cumulative share of gauges by test NSE for each model that has been run")
    for v in (0, .25, .5, .75, 1):
        s.line(l, y(v), w - r, y(v))
        s.text(l - 8, y(v) + 4, f"{v:.0%}", anchor="end")
    for v in (-.4, -.2, 0, .2, .4, .6, .8, 1):
        s.text(x(v), h - b + 18, f2(v)[:-1], anchor="middle")
    s.line(l, y(0), w - r, y(0), "axis")
    s.text((l + w - r) / 2, h - 6, "Test NSE (better to the right)", anchor="middle")
    for k, m in runs.items():
        v = np.sort(m.test_nse_ens.to_numpy())
        n = len(v)
        path = f"M{x(max(v[0], lo)):.1f} {y(0):.1f}"
        for i, a in enumerate(v):
            path += f"H{x(max(a, lo)):.1f}V{y((i + 1) / n):.1f}"
        c = slot(MODELS[k][3])
        s.add(f'<path d="{path}H{x(1):.1f}" class="series" style="stroke:{c}"/>')
        for i, a in enumerate(v):
            name = m.name[m.test_nse_ens == a].iloc[0]
            s.add(f'<circle class="hit" cx="{x(max(a, lo)):.1f}" cy="{y((i + 1) / n):.1f}" r="7" '
                  f'data-tip="{esc(f"{MODELS[k][0]} · {name} · NSE {f2(a)}")}"/>')
    rows = [(MODELS[k][0], *(f2(m.test_nse_ens.quantile(q)) for q in (.25, .5, .75)), f2(m.test_nse_ens.mean()),
             int((m.test_nse_ens > .5).sum())) for k, m in runs.items()]
    return figure(s.done(), legend([(MODELS[k][0], slot(MODELS[k][3]), "line") for k in runs]),
                  table(["Model", "25th pct", "Median", "75th pct", "Mean", "Gauges above 0.5"], rows, range(1, 6)))


def chart_classes(runs, per):
    core = [k for k in "LDR" if k in runs]
    groups = [("Wet, little regulation", (per.aridity_p_pet >= DRY) & (per.DOR <= REGULATED)),
              ("Wet, regulated", (per.aridity_p_pet >= DRY) & (per.DOR > REGULATED)),
              ("Dry, little regulation", (per.aridity_p_pet < DRY) & (per.DOR <= REGULATED)),
              ("Dry, regulated", (per.aridity_p_pet < DRY) & (per.DOR > REGULATED))]
    w, row, l, r, t, b = 860, 78, 196, 16, 8, 44
    h = t + row * 4 + b
    lo = -0.4
    x = scale(lo, 1, l, w - r)
    s = Svg(w, h, "Test NSE of each gauge by climate and regulation class")
    for v in (-.4, -.2, 0, .2, .4, .6, .8, 1):
        s.line(x(v), t, x(v), h - b)
        s.text(x(v), h - b + 18, f2(v)[:-1], anchor="middle")
    s.text((l + w - r) / 2, h - 6, "Test NSE, one dot per gauge; the tall tick is the class median", anchor="middle")
    rows = []
    for i, (name, mask) in enumerate(groups):
        y0 = t + row * i
        s.line(0, y0, w - r, y0)
        s.text(0, y0 + row / 2 - 2, name, "strong")
        s.text(0, y0 + row / 2 + 15, f"{int(mask.sum())} gauges")
        codes, med = per.index[mask], []
        for j, k in enumerate(core):
            v, yy, c = runs[k].test_nse_ens.reindex(codes), y0 + 18 + 21 * j, slot(MODELS[k][3])
            for code, a in v.items():
                s.dot(x(max(a, lo)), yy, c, f"{MODELS[k][0]} · {per['name'][code]} · NSE {f2(a)}", r=4)
            med.append(v.median())
            s.line(x(v.median()), yy - 10, x(v.median()), yy + 10, "median")
        rows.append((name, int(mask.sum()), *map(f2, med)))
    return figure(s.done(), legend([(MODELS[k][0], slot(MODELS[k][3]), "dot") for k in core]),
                  table(["Class", "Gauges", *(f"{MODELS[k][0]}, median" for k in core)], rows, range(1, 5)))


def chart_statics(d):
    d = d.assign(gain=d.with_ - d.without).sort_values("gain", ascending=False)
    w, row, l, r, t, b = 860, 19, 130, 60, 6, 44
    h = t + row * len(d) + b
    lo = -1.0
    x = scale(lo, 1, l, w - r)
    s = Svg(w, h, "Regional model test NSE per gauge, without and with catchment attributes")
    for v in (-1, -.5, 0, .5, 1):
        s.line(x(v), t, x(v), h - b)
        s.text(x(v), h - b + 18, ("≤ " if v == lo else "") + f"{v:g}".replace("-", "−"), anchor="middle")
    s.text((l + w - r) / 2, h - 6, "Test NSE (1996–2006, older setup)", anchor="middle")
    for i, a in enumerate(d.itertuples()):
        yy = t + row * (i + .5)
        tip = f"{a.name} · without {f2(a.without)} · with {f2(a.with_)}"
        s.text(l - 8, yy + 4, a.name, anchor="end")
        s.line(x(max(a.without, lo)), yy, x(max(a.with_, lo)), yy, "link")
        s.dot(x(max(a.without, lo)), yy, "var(--mute)", tip, r=4, hollow=True)
        s.dot(x(max(a.with_, lo)), yy, slot(3), tip, r=4)
        s.text(w - r + 10, yy + 4, f"{a.gain:+.2f}".replace("-", "−"))
    rows = [(a.name, f2(a.without), f2(a.with_), f"{a.gain:+.2f}".replace("-", "−"), f2(a.local)) for a in d.itertuples()]
    return figure(s.done(), legend([("Without attributes", "var(--mute)", "ring"), ("With 9 attributes", slot(3), "dot")]),
                  table(["Gauge", "Without", "With", "Change", "Local (seed 1)"], rows, range(1, 5)))


def chart_lora(d):
    w, row, l, r, t, b = 860, 46, 130, 40, 6, 44
    h = t + row * len(d) + b
    x = scale(.5, 1, l, w - r)
    s = Svg(w, h, "Test NSE of the regional model, its LoRA fine-tune and the local model on the gauges run so far")
    for v in (.5, .6, .7, .8, .9, 1):
        s.line(x(v), t, x(v), h - b)
        s.text(x(v), h - b + 18, f"{v:g}", anchor="middle")
    s.text((l + w - r) / 2, h - 6, "Test NSE (1995–2005)", anchor="middle")
    for i, a in enumerate(d.itertuples()):
        yy = t + row * (i + .5)
        s.text(l - 8, yy + 4, a.name, "strong", "end")
        s.line(x(a.regional), yy, x(a.lora), yy, "link")
        s.dot(x(a.regional), yy, slot(3), f"{a.name} · Regional, seed 2 · {f2(a.regional)}")
        s.dot(x(a.lora), yy, "var(--ink)", f"{a.name} · LoRA fine-tuned, mean of {a.n} runs · {f2(a.lora)}", shape="d")
        s.dot(x(a.local), yy, slot(1), f"{a.name} · Local-LLSTM ensemble · {f2(a.local)}", hollow=True, r=6)
    rows = [(a.name, f2(a.regional), f2(a.lora), f2(a.local), a.n) for a in d.itertuples()]
    return figure(s.done(), legend([("Regional-LLSTM (seed 2)", slot(3), "dot"), ("LoRA fine-tuned", "var(--ink)", "diamond"),
                                    ("Local-LLSTM", slot(1), "ring")]),
                  table(["Gauge", "Regional", "LoRA", "Local", "LoRA runs"], rows, range(1, 5)))


def chart_balance(d, names):
    w, h, l, r, t, b = 860, 430, 62, 20, 12, 48
    x, y = scale(0, 2450, l, w - r), scale(0, 2200, h - b, t)
    s = Svg(w, h, "Mean annual runoff against mean annual rain at the 30 gauges")
    for v in range(0, 2001, 500):
        s.line(l, y(v), w - r, y(v))
        s.text(l - 8, y(v) + 4, f"{v:,}", anchor="end")
        s.text(x(v), h - b + 18, f"{v:,}", anchor="middle")
    s.line(l, y(0), w - r, y(0), "axis")
    s.line(x(0), y(0), x(2200), y(2200), "ref")
    s.text(x(1840), y(1960), "Runoff = rain", "strong", "end")
    s.text((l + w - r) / 2, h - 6, "IMD rain over the catchment (mm per year)", anchor="middle")
    s.add(f'<text transform="translate(13 {(t + h - b) / 2:.0f}) rotate(-90)" text-anchor="middle">Observed runoff (mm per year)</text>')
    for c, a in d.sort_values("ratio").iterrows():
        high = a.ratio >= .8
        name = names[c].replace(" (seasonal)", "")
        s.dot(x(a.p), y(a.q), slot(2 if high else 1), f"{name} · rain {a.p:,.0f} mm · runoff {a.q:,.0f} mm · ratio {a.ratio:.2f}")
        if high:
            side = -1 if a.ratio > 1 else 1             # away from the dashed line
            s.text(x(a.p) + 11 * side, y(a.q) + 4, f"{name} {a.ratio:.2f}", "strong", "end" if side < 0 else "start")
    rows = [(names[c].replace(" (seasonal)", ""), f"{a.p:,.0f}", f"{a.q:,.0f}", f"{a.ratio:.2f}", int(a.years))
            for c, a in d.sort_values("ratio", ascending=False).iterrows()]
    return figure(s.done(), legend([("Runoff at least 80 % of rain", slot(2), "dot"), ("Other gauges", slot(1), "dot")]),
                  table(["Gauge", "Rain, mm", "Runoff, mm", "Runoff ÷ rain", "Complete years"], rows, range(1, 5)))


def chart_tree(down, per):
    kids = {c: [a for a, b in down.items() if b == c] for c in down}
    size = lambda c: 1 + sum(size(k) for k in kids[c])  # noqa: E731
    roots = sorted((c for c, b in down.items() if b is None and kids[c]), key=size, reverse=True)
    depth = lambda c: 1 + max((depth(k) for k in kids[c]), default=0)  # noqa: E731
    cols = max(map(depth, roots))
    w, step, gap = 860, 38, 20
    dx = (w - 150) / (cols - 1)
    pos, yy = {}, 34.0

    def place(c, level):
        nonlocal yy
        if kids[c]:
            ys = [place(k, level + 1) for k in sorted(kids[c], key=size, reverse=True)]
            py = ys[0]
        else:
            py, yy = yy, yy + step
        pos[c] = (w - 75 - level * dx, py)
        return py

    for c in roots:
        place(c, 0)
        yy += gap
    s = Svg(w, int(yy - gap - 8), "Which selected Krishna gauges lie upstream of which")
    for c, (px, py) in pos.items():
        if down[c]:
            qx, qy = pos[down[c]]
            mid = qx - 26
            s.add(f'<path class="river" d="M{px:.1f} {py:.1f}' + (f"H{qx:.1f}" if abs(py - qy) < 1 else
                  f'H{mid - 12:.1f}Q{mid:.1f} {py:.1f} {mid:.1f} {py - 12:.1f}V{qy + 12:.1f}Q{mid:.1f} {qy:.1f} {mid + 12:.1f} {qy:.1f}H{qx:.1f}') + '"/>')
    for c, (px, py) in pos.items():
        a = per.loc[c]
        name = a["name"].replace(" (seasonal)", "")
        s.dot(px, py, slot(2 if a.DOR > REGULATED else 1),
              f"{name} · {a.area_km2:,.0f} km² · dam storage ÷ annual flow {a.DOR:.2f}", r=6)
        s.text(px, py - 11, name, "strong", "middle")
    alone = [per["name"][c] for c, b in down.items() if b is None and not kids[c]]
    return figure(s.done(), legend([("Dam storage above half a year’s flow", slot(2), "dot"), ("Less or no storage", slot(1), "dot")])), alone


def chart_tradeoff(runs):
    w, h, t, ph = 860, 500, 34, 300
    y = scale(.2, .9, t + ph, t)
    s = Svg(w, h, "Interpretability score against median NSE: Krishna runs on the left, published CAMELS-US results on the right")
    panels = [(50, 400, "Median test NSE, Krishna, 30 gauges"), (480, 830, "Median NSE, US basins, published")]
    axes = []
    for x0, x1, title in panels:
        x = scale(-.35, 4, x0, x1)
        axes.append(x)
        s.text(x0, 16, title, "strong")
        for v in np.arange(.2, .91, .1):
            s.line(x0, y(v), x1, y(v))
            s.text(x0 - 8, y(v) + 4, f"{v:.1f}", anchor="end")
        s.line(x0, y(.2), x1, y(.2), "axis")
    # left: measured
    x, (x0, x1, _) = axes[0], panels[0]
    shift = {"L": -.1, "R": .1}
    for k, m in runs.items():
        label, _, score, _ = MODELS[k]
        v = m.test_nse_ens
        px, q1, med, q3 = x(score + shift.get(k, 0)), *(v.quantile(q) for q in (.25, .5, .75))
        s.line(px, y(q1), px, y(q3), "whisk")
        s.dot(px, y(med), slot(1), f"{label} · interpretability {score:g} of 5 · median NSE {f2(med)} (middle half {f2(q1)} to {f2(q3)})", r=6)
    placed = []                                   # label column, spread so that names never overlap
    for k in sorted(runs, key=lambda k: -runs[k].test_nse_ens.median()):
        ty = y(runs[k].test_nse_ens.median()) + 4
        placed.append((k, max(ty, placed[-1][1] + 17) if placed else ty))
    lx = x(max(MODELS[k][2] for k in runs) + .3)
    for k, ty in placed:
        s.line(x(MODELS[k][2] + shift.get(k, 0)) + 9, y(runs[k].test_nse_ens.median()), lx - 5, ty - 4, "axis")
        s.text(lx, ty, f"{MODELS[k][0]} {f2(runs[k].test_nse_ens.median())}", "strong")
    # left: pending strip, below the axis and without any NSE
    pending = [k for k in MODELS if k not in runs]
    top = t + ph + 34
    if pending:
        s.add(f'<rect class="strip" x="{x0}" y="{top - 2}" width="{x1 - x0}" height="{18 * len(pending) + 12}" rx="6"/>')
        for i, k in enumerate(sorted(pending, key=lambda k: MODELS[k][2])):
            yy = top + 13 + 18 * i
            s.dot(x(MODELS[k][2]), yy, "var(--mute)", f"{MODELS[k][0]} · interpretability {MODELS[k][2]:g} of 5 · not run yet", hollow=True, r=5)
            side = -1 if MODELS[k][2] > 2 else 1
            s.text(x(MODELS[k][2]) + 12 * side, yy + 4, f"{MODELS[k][0]}: not run yet", anchor="end" if side < 0 else "start")
    # right: published
    x, (x0, x1, _) = axes[1], panels[1]
    color = {"lstm": slot(1), "concept": slot(2), "hybrid": slot(3)}
    for name, score, nse, kind, basins, src in PUBLISHED:
        where = "447 basins" if basins == "A" else "671 basins, other forcing"
        s.dot(x(score), y(nse), color[kind], f"{name} · median NSE {nse:.3f} · {where} · {src}", r=6, shape="o" if basins == "A" else "d")
        if score > 3:
            s.text(x(score) - 12, y(nse) + 4, f"{name} {nse:.3f}", "strong", "end")
        else:
            s.text(x(score), y(nse) + (-13 if basins == "A" else 22), f"{name} {nse:.3f}", "strong", "middle")
    for ax, (x0, x1, _) in zip(axes, panels):
        for v in range(5):
            s.text(ax(v), t + ph + 18, v, anchor="middle")
    s.text((panels[1][0] + panels[1][1]) / 2, t + ph + 38, "Interpretability score (0 to 5, our judgement)", anchor="middle")
    bottom = top + 18 * len(pending) + 30
    s.text((panels[0][0] + panels[0][1]) / 2, bottom, "Interpretability score (0 to 5, our judgement)", anchor="middle")
    s.parts[0] = s.parts[0].replace(f"0 0 {w} {h}", f"0 0 {w} {bottom + 8}")
    rows = [(MODELS[k][0], f"{MODELS[k][2]:g}", f2(runs[k].test_nse_ens.median()) if k in runs else "not run", "Krishna, 30 gauges") for k in MODELS]
    rows += [(n, f"{i:g}", f"{v:.3f}", ("CAMELS-US, 447 basins" if b == "A" else "CAMELS-US, 671 basins") + f"; {esc(src)}")
             for n, i, v, _, b, src in PUBLISHED]
    lg = legend([("LSTM type", slot(1), "dot"), ("Conceptual model", slot(2), "dot"), ("Hybrid", slot(3), "diamond"),
                 ("Not run yet", "var(--mute)", "ring")])
    return figure(s.done(), lg, table(["Model", "Interpretability", "Median NSE", "Where"], rows, (1, 2)))


def chart_coverage():
    w, row, l, r, t, b = 860, 25, 232, 16, 30, 28
    h = t + row * len(COVERAGE) + b
    y0, y1 = 1975, 2026
    x = scale(y0, y1, l, w - r)
    s = Svg(w, h, "Years covered by each dataset, against the training and test periods")
    for a, z, name in ((1985.42, 1995.42, "Train"), (1995.42, 2005.42, "Test")):
        s.add(f'<rect class="band" x="{x(a) + 1:.1f}" y="{t - 4}" width="{x(z) - x(a) - 2:.1f}" height="{row * len(COVERAGE) + 8}"/>')
        s.text((x(a) + x(z)) / 2, 16, name, "strong", "middle")
    for v in range(1980, 2026, 10):
        s.text(x(v), h - 8, v, anchor="middle")
    for i, (name, a, z, kind) in enumerate(COVERAGE):
        yy = t + row * (i + .5)
        c = {"use": slot(1), "add": slot(3), "late": slot(2)}[kind]
        end = z or 2025.9
        tip = f"{name} · {'before 1975' if a < y0 else int(a)} to {z or 'now'}"
        s.text(l - 10, yy + 4, name, anchor="end")
        s.add(f'<rect data-tip="{esc(tip)}" x="{x(max(a, y0)):.1f}" y="{yy - 6:.1f}" width="{x(end) - x(max(a, y0)):.1f}" height="12" rx="4" style="fill:{c}"/>')
    return figure(s.done(), legend([("In use", slot(1), "dot"), ("Worth adding, covers both periods", slot(3), "dot"),
                                    ("Starts too late for training", slot(2), "dot")]))


def chart_family(runs):
    w, h, bw, bh = 860, 392, 160, 46
    box = {"L": (1, 173), "M": (318, 24), "R": (318, 173), "D": (318, 322),
           "E": (699, 96), "F": (699, 173), "H": (699, 250), "T": (699, 322)}
    links = [("L", "M", "conserve water"), ("L", "R", "train on 30 gauges"), ("L", "D", "split into minis"),
             ("R", "E", "attributes set the input gate"), ("R", "F", "retrain every weight"),
             ("R", "H", "retrain the output layer"), ("D", "T", "join along the river")]
    s = Svg(w, h, "How each model derives from the local lumped LSTM")
    for a, b, txt in links:
        ax, ay = box[a][0] + bw, box[a][1] + bh / 2
        bx, by = box[b][0], box[b][1] + bh / 2
        elbow = ax + 26
        s.add(f'<path class="river" d="M{ax} {ay}H{elbow}V{by}H{bx - 7}"/><path class="head" d="M{bx} {by}l-9 -5v10z"/>')
        s.text(elbow + 8, by - 8, txt)
    for k, (bx, by) in box.items():
        on = k in runs
        s.add(f'<rect class="node {"on" if on else "off"}" x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="7"/>')
        s.text(bx + 12, by + 20, MODELS[k][0], "strong")
        s.text(bx + 12, by + 37, f"median NSE {f2(runs[k].test_nse_ens.median())}" if on else "not run yet")
    return figure(s.done())


# ---------------------------------------------------------------------------------------------- tables
def score_table(runs, partial):
    """Every model: median test NSE, and wins and the paired Wilcoxon p against local and full fine-tuned."""
    rows = []
    for k, (label, folder, *_) in MODELS.items():
        if k not in runs:
            note = f"partial: {partial[k]} gauges" if k in partial else "not run yet"
            rows.append((label, f'<span class="chip wait">{note}</span>', "–", "–", "–", "–"))
            continue
        m, cmp = runs[k], []
        for ref in "LF":
            if ref == k or ref not in runs:
                cmp.append("–")
                continue
            d = (m.test_nse_ens - runs[ref].test_nse_ens).dropna()
            p = stats.wilcoxon(d).pvalue
            cmp.append(f"better at {int((d > 0).sum())} of {len(d)} (p {'&lt; 0.001' if p < .001 else f'= {p:.2g}'})")
        rows.append((label, '<span class="chip ok">30 gauges</span>', f2(m.test_nse_ens.median()),
                     f"{m.test_pbias_ens.median():+.0f} %".replace("-", "−"), *cmp))
    return table(["Model", "Status", "Median test NSE", "Median volume error", "Against Local-LLSTM", "Against full fine-tuned"], rows, (2, 3))


def picture(name):
    data = base64.b64encode((DOCS / "figures" / "lstm_variants" / name).read_bytes()).decode()
    return f"data:image/png;base64,{data}"


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", type=Path, default=BASIN / "models")
    ap.add_argument("--out", type=Path, default=DOCS / "lstm_models.html")
    args = ap.parse_args()

    runs, partial = {}, {}
    for k, (_, folder, *_) in MODELS.items():
        m = load_run(args.models_dir, folder)
        if m is not None:
            if len(m) == N_GAUGES:
                runs[k] = m
            else:
                partial[k] = len(m)
    per = pd.read_csv(TABLES / "per_gauge_comparison.csv").set_index("Gauge_ID")
    gauges = pd.read_csv(BASIN / "gauges" / "gauges.csv").set_index("station_code")
    statics, balance = statics_table(), water_balance(gauges, per.index)
    lora = lora_table(args.models_dir, runs["L"])

    # the text quotes these numbers: stop if the data no longer say so
    summary = pd.read_csv(TABLES / "summary_by_model.csv").test_nse_median
    for k, want in zip("LDR", summary):
        assert abs(runs[k].test_nse_ens.median() - want) < 5e-4, (k, want)
    assert len(per) == len(statics) == len(balance) == N_GAUGES
    for got, want in ((statics.without.median(), 0.34), (statics.with_.median(), 0.41)):
        assert abs(got - want) < 0.006, (got, want)     # the table is rounded to two decimals
    assert (statics.with_ > statics.without).sum() == 26
    by_name = balance.ratio.rename(index=per["name"].str.replace(" (seasonal)", "", regex=False)).round(2)
    assert by_name[["Samdoli", "Warunji", "Terwad", "Shimoga", "Koyna"]].tolist() == [1.21, 1.09, 1.05, .88, .87], by_name
    assert (by_name >= .8).sum() == 5 and (per.DOR > REGULATED).sum() == 14
    assert (lora.lora > lora.regional).all() and len(lora) == 3
    r = runs["R"].test_nse_ens
    assert r.idxmin() == "011-LKdhyd" and round(r.min(), 2) == -1.18 and (r < -0.4).sum() == 1      # Oollenur

    tree, alone = chart_tree(downstream_links(gauges, per.index), per)
    fill = {
        "family": chart_family(runs), "cdf": chart_cdf(runs), "classes": chart_classes(runs, per),
        "statics": chart_statics(statics), "lora": chart_lora(lora), "balance": chart_balance(balance, per["name"]),
        "tree": tree, "tree_alone": esc(", ".join(alone[:-1]) + " and " + alone[-1]),
        "tradeoff": chart_tradeoff(runs), "coverage": chart_coverage(), "scores": score_table(runs, partial),
        "img_ea": picture("ealstm_vs_lstm_kratzert2019.png"), "img_mc": picture("mclstm_cell_hoedt2021.png"),
        "img_tree1": picture("treelstm_chain_vs_tree_tai2015.png"), "img_tree2": picture("treelstm_unit_tai2015.png"),
        "n_done": str(len(runs)), "n_wait": str(len(MODELS) - len(runs)),
        **{f"chip_{k}": ('<span class="chip ok">run on 30 gauges</span>' if k in runs else
                         '<span class="chip wait">not run yet</span>') for k in MODELS},
        **{f"folder_{k}": MODELS[k][1] for k in MODELS},
    }
    page = (DOCS / "lstm_models.template.html").read_text(encoding="utf-8")
    missing = set(re.findall(r"\{\{(\w+)\}\}", page)) - set(fill)
    assert not missing, f"unknown placeholders: {missing}"
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: fill[m.group(1)], page)
    args.out.write_text(page, encoding="utf-8", newline="\n")
    print(f"{args.out}: {len(page) / 1e6:.2f} MB; run: {', '.join(MODELS[k][0] for k in runs)}; "
          f"pending: {', '.join(MODELS[k][0] for k in MODELS if k not in runs)}")


if __name__ == "__main__":
    main()
