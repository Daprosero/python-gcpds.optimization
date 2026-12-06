"""Results-section figures of the CL-RPINN paper, drawn from tools/full_analysis.py outputs.

R1 node-balance and Weymouth residuals (rows: networks; columns: families)
R2 solved share against the feasibility tolerance (rows: networks; columns: scenarios)
R3 flow-limit and pressure-limit violations (rows: networks; columns: families)
R4 absolute relative cost gap against the best IPOPT formulation (columns: networks)
R5 training and per-sample prediction or solve time (columns: networks)

RPINN (the published model) runs only on ng_case8; its cost per sample is recomputed here from
its stored predictions, exactly as tools/full_analysis.py computes it.

Usage: PYTHONPATH=src python tools/results_figures.py ANALYSIS_DIR OUT_DIR [PS_FIGURES_KIT]
(the style kit defaults to tools/ps_figures.py, vendored from the paper workspace)
"""
import importlib.util, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from CLRPINN import model as clr, feasibility as fz, poc_runs as p

ana, out = Path(sys.argv[1]), Path(sys.argv[2])
kit = sys.argv[3] if len(sys.argv) > 3 else str(Path(__file__).with_name("ps_figures.py"))
spec = importlib.util.spec_from_file_location("ps_figures", kit); psf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(psf)
A = np.load(ana / "arrays.npz"); T = json.load(open(ana / "tables.json"))
out.mkdir(parents=True, exist_ok=True)
BODY, TIPS, NETS = 10.0, "SMD", ("8", "48")
COL = {"RPINN": "#90ee90", "IPOPT": "#87ceeb", "IPOPT*": "#c9b3e6", "CL-RPINN": "#f7a072"}
EDGE = "#4d4d4d"
KEY = {"RPINN": "v1", "IPOPT": "ipopt", "IPOPT*": "ipopt_star", "CL-RPINN": "clr"}
FLOOR = 1e-16

import tensorflow as tf
from RPINN import paper_figures as pf
V1 = {}
for tip in TIPS:
    tf.keras.backend.set_floatx("float32"); o = pf.rpinn(pf.RUN, tip, "8", 1); tf.keras.backend.set_floatx("float64")
    assert np.allclose(o["X"], A[f"8_{tip}_X"]); V1[tip] = {"F": np.asarray(o["F"], float), "P": np.asarray(o["P"], float)}


def arms(net):
    return ["RPINN", "IPOPT", "IPOPT*", "CL-RPINN"] if net == "8" else ["IPOPT*", "CL-RPINN"]


def values(net, tip, arm, fam):
    k = f"{net}_{tip}_{KEY[arm]}_{fam}"
    if k not in A.files:
        return np.array([])
    v = A[k]; return v[np.isfinite(v)]


def save(fig, name):
    psf.save_figure(fig, out / f"{name}.pdf", png_preview=True); plt.close(fig)


def legend(fig, names, ncol=4, y=0.0):
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=COL[n], edgecolor=EDGE, lw=0.6) for n in names]
    b_ = [ax.get_position() for ax in fig.axes]
    xc = (min(b.x0 for b in b_) + max(b.x1 for b in b_)) / 2
    fig.legend(h, names, ncol=ncol, loc="lower center", bbox_to_anchor=(xc, y), frameon=False)


def violin(ax, data, pos, width, color, log=False):
    """Seaborn-like violin: filled body, grey outline, inner box with white median."""
    d = np.log10(data) if log else np.asarray(data, float)
    if d.std() == 0:
        d = d + np.random.default_rng(0).normal(0, 1e-3 if log else 1e-4, d.size)
    v = ax.violinplot(d, positions=[pos], widths=width, showextrema=False)
    for b in v["bodies"]:
        b.set_facecolor(color); b.set_edgecolor(EDGE); b.set_linewidth(0.6); b.set_alpha(1.0)
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    ax.vlines(pos, d.min(), d.max(), color=EDGE, lw=0.8)
    ax.vlines(pos, q1, q3, color=EDGE, lw=3.0)
    ax.scatter([pos], [med], color="white", s=5, zorder=3)


def shared(fig, xlabel, ylabel, bottom):
    """One centred axis label per figure when every column or row shares it."""
    fs = plt.rcParams["axes.labelsize"]
    fig.tight_layout(rect=(0.035 if ylabel else 0, bottom + 0.03, 1, 1))
    boxes_ = [ax.get_position() for ax in fig.axes]
    xc = (min(b.x0 for b in boxes_) + max(b.x1 for b in boxes_)) / 2
    yc = (min(b.y0 for b in boxes_) + max(b.y1 for b in boxes_)) / 2
    if xlabel:
        fig.supxlabel(xlabel, x=xc, y=bottom, va="bottom", fontsize=fs)
    if ylabel:
        fig.supylabel(ylabel, x=0.0, y=yc, ha="left", fontsize=fs)


def log_ticks(ax):
    lo, hi = ax.get_ylim(); ks = np.arange(np.ceil(lo), np.floor(hi) + 1)
    step = max(1, int(np.ceil(len(ks) / 6))); ks = ks[::-1][::step][::-1]
    ax.set_yticks(ks, [f"$10^{{{int(k)}}}$" for k in ks])


def boxes(ax, net, fam, floor=FLOOR):
    names = arms(net); wd = 0.8 / len(names)
    for i, a in enumerate(names):
        for j, t in enumerate(TIPS):
            d = np.maximum(values(net, t, a, fam), floor)
            if len(d):
                violin(ax, d, j + (i - (len(names) - 1) / 2) * wd, wd * 0.9, COL[a], log=True)
    ax.set_xticks(np.arange(3), list(TIPS))
    ax.axhline(np.log10(fz.TOL), color="black", ls="--", lw=0.8); log_ticks(ax)


# R1: node-balance and Weymouth residuals
w, h = psf.apply_style(BODY, 1.0, aspect=0.78)
fig, axes = plt.subplots(2, 2, figsize=(w, h), sharex=True)
for r, net in enumerate(NETS):
    for c, fam in enumerate(("balance", "weymouth")):
        ax = axes[r, c]; boxes(ax, net, fam)
shared(fig, "Scenario", "Residual [p.u.]", 0.06); legend(fig, arms("8"))
save(fig, "R1-balance-weymouth")

# R2: solved share against the tolerance (largest residual over every family)
tols = np.logspace(-10, -1, 91)


def worst(net, tip, arm):
    k = KEY[arm]; fams = [f"{net}_{tip}_{k}_{f}" for f in fz.FAMILIES]
    if not all(f in A.files for f in fams):
        return np.full(320, np.inf)
    return np.nan_to_num(np.max(np.stack([A[f] for f in fams], axis=1), axis=1), nan=np.inf)


w, h = psf.apply_style(BODY, 1.0, aspect=0.62)
fig, axes = plt.subplots(2, 3, figsize=(w, h), sharex=True, sharey=True)
for r, net in enumerate(NETS):
    for c, tip in enumerate(TIPS):
        ax = axes[r, c]
        for a in arms(net) if net == "8" else ["IPOPT", "IPOPT*", "CL-RPINN"]:
            m = worst(net, tip, a); ax.plot(tols, [100 * (m <= t).mean() for t in tols], color=COL[a], lw=2.2)
        ax.axvline(fz.TOL, color="black", ls="--", lw=0.8); ax.set_xscale("log"); ax.set_ylim(-3, 103)
        ax.set_yticks([0, 50, 100])
shared(fig, "Tolerance [p.u.]", "Samples meeting constraints [%]", 0.095)
h_ = [plt.Line2D([], [], color=COL[n], lw=2.2) for n in arms("8")]
fig.legend(h_, arms("8"), ncol=4, loc="lower center", bbox_to_anchor=((min(b.x0 for b in [x.get_position() for x in fig.axes]) + max(b.x1 for b in [x.get_position() for x in fig.axes])) / 2, 0), frameon=False)
save(fig, "R2-tolerance")

# R3: position of every pipe flow and node pressure inside its admissible range
# (pipe: |flow| / capacity; node: (pressure - lower limit) / (upper - lower)); CL-RPINN seed 0.
def positions(net, tip, arm):
    n = fz.network(str(p.net_path(net))); k = f"{net}_{tip}_"
    if arm == "RPINN":
        F, P = V1[tip]["F"], V1[tip]["P"]
    elif arm == "CL-RPINN":
        F, P = A[k + "F0"], A[k + "P0"]
    else:
        F, P = A[k + KEY[arm] + "_F"], A[k + KEY[arm] + "_P"]
    if F.shape[1] == 0:
        return np.array([]), np.array([])
    keep = np.all(np.isfinite(F), axis=1) & np.all(np.isfinite(P), axis=1)
    pipe = np.abs(F[keep][:, n["nW"]:n["nW"] + n["nT"]]) / n["t_hi"]
    pres = (P[keep] - n["p_lo"]) / (n["p_hi"] - n["p_lo"])
    return pipe.ravel(), pres.ravel()


# Only CL-RPINN, 48-node network, every element in physical units with its limits (stars), as in the
# published RPINN bound figure; scenarios S, M and D pooled (seed 0).
from matplotlib.gridspec import GridSpec
n48 = fz.network(str(p.net_path("48")))
F48 = np.concatenate([A[f"48_{t}_F0"] for t in TIPS]); P48 = np.concatenate([A[f"48_{t}_P0"] for t in TIPS])
nW, nT, nC = n48["nW"], n48["nT"], n48["nC"]
parts = [("Source", "Injection [MMSCFD]", F48[:, :nW], n48["w_lo"], n48["w_hi"]),
         ("Compressor", "Flow [MMSCFD]", F48[:, nW + nT:nW + nT + nC], np.zeros(nC), n48["c_hi"]),
         ("Pipe", "Flow [MMSCFD]", F48[:, nW:nW + nT], n48["t_lo"], n48["t_hi"]),
         ("Node", "Pressure [psia]", P48, n48["p_lo"], n48["p_hi"])]
w, h = psf.apply_style(BODY, 1.0, aspect=1.05)
fig = plt.figure(figsize=(w, h)); gs = GridSpec(3, 2, figure=fig)
axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :]), fig.add_subplot(gs[2, :])]
for ax, (xl, yl, V, lo, hi) in zip(axs, parts):
    k = V.shape[1]; x = np.arange(1, k + 1)
    for j in range(k):
        d = V[:, j]
        v = ax.violinplot(d if d.std() > 0 else d + np.random.default_rng(0).normal(0, 1e-6, d.size),
                          positions=[x[j]], widths=0.8, showextrema=False)
        for body in v["bodies"]:
            body.set_facecolor(COL["CL-RPINN"]); body.set_edgecolor(EDGE); body.set_linewidth(0.5); body.set_alpha(1.0)
        ax.vlines(x[j], d.min(), d.max(), color=EDGE, lw=0.6)
    ax.scatter(x, lo, marker="*", s=18, color="black", zorder=3, lw=0)
    ax.scatter(x, hi, marker="*", s=18, color="black", zorder=3, lw=0)
    step = 1 if k <= 10 else 5
    ax.set_xticks(x[::step] if step == 1 else np.r_[1, np.arange(5, k + 1, 5)])
    ax.set_xlim(0.3, k + 0.7); ax.set_xlabel(xl); ax.set_ylabel(yl)
fig.tight_layout()
save(fig, "R3-limits")

# R4: absolute relative cost gap, in percent, on the samples solved by CL-RPINN and the reference
gaps = {}
for net in NETS:
    cost = clr.cost_vector(clr.read_network(str(p.net_path(net)))).astype(float)
    c = lambda F: np.asarray(F, float) @ cost[:np.shape(F)[1]]
    for tip in TIPS:
        k = f"{net}_{tip}_"; sub = A[k + "sub"]; refc = np.full(320, np.inf)
        for a in ("ipopt", "ipopt_star"):
            F = A[k + a + "_F"]
            if F.shape[1]:
                refc = np.where(A[k + a + "_solved"], np.minimum(refc, c(F)), refc)
        gaps[net, tip, "CL-RPINN"] = 100 * A[k + "gap"]
        if net == "8":
            g1 = np.abs(c(V1[tip]["F"])[sub] - refc[sub]) / np.abs(refc[sub])
            gaps[net, tip, "RPINN"] = 100 * g1
            med = float(np.median(100 * g1)); ref = [r for r in T["E3"] if r["scenario"] == f"ng_case8 {tip}"][0]
            assert abs(round(med, 3) - ref["v1_gap_median_pct"]) < 1e-3, (med, ref["v1_gap_median_pct"])
# Operating cost of every method on the samples solved by CL-RPINN and by IPOPT or IPOPT* (the
# common subset of the gap); a method appears on a sample only when it returned a solution there.
def costs(net, tip, arm):
    cost = clr.cost_vector(clr.read_network(str(p.net_path(net)))).astype(float)
    k = f"{net}_{tip}_"; sub = A[k + "sub"]
    F = V1[tip]["F"] if arm == "RPINN" else A[k + "F0"] if arm == "CL-RPINN" else A[k + KEY[arm] + "_F"]
    if F.shape[1] == 0:
        return np.array([])
    v = (np.asarray(F, float) @ cost[:F.shape[1]])[sub]
    return v[np.isfinite(v)]


w, h = psf.apply_style(BODY, 1.0, aspect=0.42)
fig, axes = plt.subplots(1, 2, figsize=(w, h))
for ax, net in zip(axes, NETS):
    names = arms(net); wd = 0.8 / len(names)
    for i, a in enumerate(names):
        for j, t in enumerate(TIPS):
            d = costs(net, t, a)
            if len(d):
                violin(ax, d, j + (i - (len(names) - 1) / 2) * wd, wd * 0.9, COL[a], log=True)
    ax.set_xticks(np.arange(3), list(TIPS)); log_ticks(ax)
axes[0].set_ylabel("Operating cost")
shared(fig, "Scenario", None, 0.12); legend(fig, arms("8"))
save(fig, "R4-cost")

# Prediction time of one sample: the batch-size-1 median of the batch timing, the same
# measurement that Figure R6 draws, for both neural models.
def b1(d, net, tip):
    return float(np.median(json.load(open(ana.parent / d / f"{net}_{tip}.json"))["seconds_per_sample"]["1"]))


# R5: training time and per-sample time (median), logarithmic scale
w, h = psf.apply_style(BODY, 1.0, aspect=0.42)
fig, axes = plt.subplots(1, 2, figsize=(w, h), sharey=True)
TCOL = {"CL-RPINN training": "#fbd0b9", "CL-RPINN": COL["CL-RPINN"], "RPINN": COL["RPINN"],
        "IPOPT": COL["IPOPT"], "IPOPT*": COL["IPOPT*"]}
for ax, net in zip(axes, NETS):
    rows = [r for r in T["E3"] if r["scenario"].startswith(f"ng_case{net} ")]
    series = [("CL-RPINN training", [r["train_seconds_mac_seed0"] for r in rows]),
              ("CL-RPINN", [b1("timing-batch", net, t) for t in TIPS])]
    if net == "8":
        series += [("RPINN", [b1("timing-batch-v1", net, t) for t in TIPS]), ("IPOPT", [r["ipopt_s_first20"] for r in rows])]
    series += [("IPOPT*", [r["ipopt_star_s"] for r in rows])]
    wd = 0.8 / len(series)
    for i, (n, v) in enumerate(series):
        ax.bar(np.arange(3) + (i - (len(series) - 1) / 2) * wd, v, wd, color=TCOL[n], edgecolor=EDGE, lw=0.6)
    ax.set_yscale("log"); ax.set_xticks(np.arange(3), list(TIPS))
axes[0].set_ylabel("Time [s]")
shared(fig, "Scenario", None, 0.2)
hh = [plt.Rectangle((0, 0), 1, 1, facecolor=TCOL[n], edgecolor=EDGE, lw=0.6) for n in TCOL]
fig.legend(hh, list(TCOL), ncol=3, loc="lower center", bbox_to_anchor=((min(b.x0 for b in [x.get_position() for x in fig.axes]) + max(b.x1 for b in [x.get_position() for x in fig.axes])) / 2, 0), frameon=False)
save(fig, "R5-time")
print("ok")

# R6: total time to evaluate n samples (one machine). Neural models: n samples predicted as one batch
# (median per-sample time at batch size n, times n). Solvers: cumulative wall time of the first n
# samples solved one at a time. Line: median over S, M and D; band: minimum to maximum.
TB = {"CL-RPINN": ana.parent / "timing-batch", "RPINN": ana.parent / "timing-batch-v1"}
TE = ana.parent / "timing-e3"
w, h = psf.apply_style(BODY, 1.0, aspect=0.42)
fig, axes = plt.subplots(1, 2, figsize=(w, h), sharey=True)
for ax, net in zip(axes, NETS):
    for a in arms(net) if net == "8" else ["IPOPT*", "CL-RPINN"]:
        curves = []
        for tip in TIPS:
            if a in TB:
                d = json.load(open(TB[a] / f"{net}_{tip}.json"))["seconds_per_sample"]
                n = np.array(sorted(int(b) for b in d)); curves.append(n * np.array([np.median(d[str(b)]) for b in n]))
            else:
                e = json.load(open(TE / f"{net}_{tip}.json"))
                wsec = np.array(e["ipopt_star_wall_seconds" if a == "IPOPT*" else "ipopt_wall_seconds"], float)
                n = np.arange(1, len(wsec) + 1); curves.append(np.cumsum(wsec))
        c = np.array(curves)
        ax.fill_between(n, c.min(0), c.max(0), color=COL[a], alpha=0.35, lw=0)
        ax.plot(n, np.median(c, 0), color=COL[a], lw=2.2)
    ax.set_xscale("log"); ax.set_yscale("log")
axes[0].set_ylabel("Total time [s]")
shared(fig, "Evaluated samples", None, 0.12)
h_ = [plt.Line2D([], [], color=COL[n], lw=2.2) for n in arms("8")]
fig.legend(h_, arms("8"), ncol=4, loc="lower center", frameon=False,
           bbox_to_anchor=((min(b.x0 for b in [x.get_position() for x in fig.axes]) + max(b.x1 for b in [x.get_position() for x in fig.axes])) / 2, 0))
save(fig, "R6-scaling")
print("ok R6")
