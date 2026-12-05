"""Figures of the CL-RPINN full run (protocol v03), drawn from tools/full_analysis.py outputs.

Writes vector PDFs with PNG previews (kit ps_figures.save_figure, no in-figure titles) under
PRODUCT/Results/figures (E1, E2, E3, convergence curves) and PRODUCT/Results/qualitative (one per
experiment's declared qualitative analysis).

Usage: PYTHONPATH=src python tools/full_figures.py ANALYSIS_DIR PRODUCT_DIR KIT_PS_FIGURES
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from CLRPINN import feasibility as fz, poc_runs as p

ana, product, kit = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
spec = importlib.util.spec_from_file_location("ps_figures", kit); psf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(psf)
A = np.load(ana / "arrays.npz"); T = json.load(open(ana / "tables.json"))
FIG, QUA = product / "Results/figures", product / "Results/qualitative"
FIG.mkdir(parents=True, exist_ok=True); QUA.mkdir(parents=True, exist_ok=True)
BODY = 10.0
CELLS = [(n, t) for n in ("8", "48") for t in "SMD"]
LAB = {c: f"{c[0]}-{c[1]}" for c in CELLS}
COL = {"CL-RPINN": "#1b6ca8", "IPOPT": "#c0392b", "IPOPT*": "#7f8c8d", "v1": "#e3a008"}


def save(fig, path):
    psf.save_figure(fig, path, png_preview=True); plt.close(fig)


# E1: solved share per arm and cell
w, h = psf.apply_style(BODY, 1.0, aspect=0.42)
fig, ax = plt.subplots(figsize=(w, h))
x = np.arange(len(CELLS)); bw = 0.16
# RPINN runs only on ng_case8 and solves no sample there; its zero bars are drawn as an outline at 0.
x8 = np.array([i for i, (n, _) in enumerate(CELLS) if n == "8"])
v1 = {r["scenario"].split()[1]: r["v1_solved_share"] for r in T["E0"]}
ax.bar(x8 - 2 * bw, [v1[t] for n, t in CELLS if n == "8"], bw, color=COL["v1"], edgecolor=COL["v1"], lw=2.0, label="RPINN")
for i, (name, key) in enumerate((("CL-RPINN", "clr_solved"), ("IPOPT", "ipopt_solved"), ("IPOPT*", "ipopt_star_solved"))):
    vals = [A[f"{n}_{t}_{key}"].mean() for n, t in CELLS]
    ax.bar(x + (i - 1) * bw, vals, bw, color=COL[name], label=name)
sq = [A[f"{n}_{t}_ipopt_star_solved_squared"].mean() for n, t in CELLS]
ax.bar(x + 2 * bw, sq, bw, color="white", edgecolor=COL["IPOPT*"], hatch="///", label="IPOPT*, squared Weymouth")
ax.set_xticks(x, [LAB[c] for c in CELLS]); ax.set_ylabel("Solved share"); ax.set_ylim(0, 1.05)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)
save(fig, FIG / "E1-convergence.pdf")

# E2: log10 per-sample maximum violation per family and arm
fams = [("balance", "Node\nbalance"), ("weymouth", "Weymouth"), ("weymouth_squared", "Weymouth\nsquared"),
        ("flow_bounds", "Flow\nbounds"), ("pressure", "Pressure"), ("ratio", "Compression\nratio")]
w, h = psf.apply_style(BODY, 1.0, aspect=0.95)
fig, axes = plt.subplots(2, 1, figsize=(w, h), sharey=True)
for ax, net in zip(axes, ("8", "48")):
    arms = [("CL-RPINN", "clr_"), ("IPOPT*", "ipopt_star_"), ("IPOPT", "ipopt_")] + ([("v1", "v1_")] if net == "8" else [])
    for j, (f, _) in enumerate(fams):
        for i, (name, pre) in enumerate(arms):
            vals = []
            for t in "SMD":
                k = f"{net}_{t}_{pre}{f}"
                if k not in A:
                    continue
                v = A[k]
                if pre in ("ipopt_", "ipopt_star_"):
                    v = v[A[f"{net}_{t}_{pre}ok"]]
                vals.append(v)
            if not vals or not sum(len(v) for v in vals):
                continue
            v = np.log10(np.maximum(np.concatenate(vals), 1e-16))
            pos = j + (i - (len(arms) - 1) / 2) * 0.18
            ax.boxplot(v, positions=[pos], widths=0.14, showfliers=False, patch_artist=True,
                       boxprops={"facecolor": COL[name], "alpha": 0.8}, medianprops={"color": "black"})
    ax.axhline(np.log10(fz.TOL), color="black", ls="--", lw=0.8)
    ax.set_xticks(range(len(fams)), [l for _, l in fams]); ax.set_ylabel(f"ng_case{net}\nlog10 violation")
handles = [plt.Rectangle((0, 0), 1, 1, color=COL[n]) for n in ("CL-RPINN", "IPOPT*", "IPOPT", "v1")]
axes[1].legend(handles, ["CL-RPINN", "IPOPT* (reported converged)", "IPOPT (reported converged)", "RPINN v1"],
               ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
save(fig, FIG / "E2-violations.pdf")

# E3: cost gap distribution and time per sample against batch size
w, h = psf.apply_style(BODY, 1.0, aspect=0.45)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(w, h))
gaps = [np.maximum(100 * A[f"{n}_{t}_gap"], 1e-4) for n, t in CELLS]
a1.boxplot(gaps, showfliers=False); a1.set_yscale("log"); a1.axhline(1.0, color="black", ls="--", lw=0.8)
a1.set_xticks(range(1, 7), [LAB[c] for c in CELLS]); a1.set_ylabel("Absolute cost gap (%)")
for n, mk in (("8", "o"), ("48", "s")):
    b = T["E3"][0 if n == "8" else 3]["batch_size_seconds_per_sample"]
    a2.plot([int(k) for k in b], list(b.values()), marker=mk, color=COL["CL-RPINN"], label=f"CL-RPINN, ng_case{n}")
    star = np.median([r["ipopt_star_s"] for r in T["E3"] if r["scenario"].startswith(f"ng_case{n} ")])
    a2.axhline(star, color=COL["IPOPT*"], ls="--" if n == "8" else ":", label=f"IPOPT*, ng_case{n}")
a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlabel("Samples per batch"); a2.set_ylabel("Seconds per sample")
a2.legend(frameon=False, loc="center left", fontsize=matplotlib.rcParams["font.size"] * 0.8)
fig.subplots_adjust(wspace=0.45)
save(fig, FIG / "E3-cost-time.pdf")

# Convergence curves: validation cost loss, mean and std over 5 seeds
w, h = psf.apply_style(BODY, 1.0, aspect=0.42)
fig, axes = plt.subplots(1, 2, figsize=(w, h))
for ax, n in zip(axes, ("8", "48")):
    for t, ls in zip("SMD", ("-", "--", ":")):
        c = T["curves"][f"{n}_{t}"]; m, s = np.array(c["mean"]), np.array(c["std"]); e = np.arange(1, len(m) + 1)
        ax.plot(e, m, ls=ls, color=COL["CL-RPINN"], label=f"scenario {t}"); ax.fill_between(e, m - s, m + s, color=COL["CL-RPINN"], alpha=0.15)
    ax.set_xlabel("Epoch"); ax.set_ylabel(f"ng_case{n} validation cost loss"); ax.legend(frameon=False)
save(fig, FIG / "convergence-curves.pdf")


def circle(nn):
    a = 2 * np.pi * np.arange(nn) / nn; return np.c_[np.cos(a), np.sin(a)]


# Qualitative E0: one IPOPT converged sample with a pipe carrying flow against its pressure difference (ng_case8)
net = fz.network(str(p.net_path("8"))); nW, nT = net["nW"], net["nT"]
best = None
for t in "SMD":
    F, P, ok = A[f"8_{t}_ipopt_F"], A[f"8_{t}_ipopt_P"], A[f"8_{t}_ipopt_ok"]
    d = P[:, net["i"]] ** 2 - P[:, net["j"]] ** 2; f = F[:, nW:nW + nT]
    rev = ok[:, None] & (np.sign(f) * np.sign(d) < 0) & (np.abs(f) > 1.0)
    for s in np.where(rev.any(axis=1))[0]:
        score = np.abs(f[s][rev[s]]).max()
        if best is None or score > best[0]:
            best = (score, t, s)
w, h = psf.apply_style(BODY, 0.6, aspect=1.0)
fig, ax = plt.subplots(figsize=(w, h)); pos = circle(net["N"])
if best:
    _, t, s = best; F, P = A[f"8_{t}_ipopt_F"][s], A[f"8_{t}_ipopt_P"][s]
    for k in range(nT):
        i, j = net["i"][k], net["j"][k]; fl = F[nW + k]; dp = P[i] ** 2 - P[j] ** 2
        bad = np.sign(fl) * np.sign(dp) < 0 and abs(fl) > 1.0
        ax.plot(*pos[[i, j]].T, color=COL["IPOPT"] if bad else "0.6", lw=2.0 if bad else 1.0)
        mid = pos[[i, j]].mean(axis=0); ax.annotate(f"{fl:.0f}", mid, ha="center", fontsize=matplotlib.rcParams["font.size"] * 0.8)
    for k in range(net["nC"]):
        ax.plot(*pos[[net["ic"][k], net["jc"][k]]].T, color="black", ls="--", lw=1.0)
    for q in range(net["N"]):
        ax.scatter(*pos[q], s=120, color="white", edgecolor="black", zorder=3)
        ax.annotate(f"{q + 1}\n{P[q]:.0f}", pos[q] * 1.25, ha="center", va="center")
ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_aspect("equal"); ax.axis("off")
save(fig, QUA / "E0-ipopt-reversed-flow.pdf")
e0_note = {"scenario": best[1], "sample": int(best[2]), "max_reversed_flow": float(best[0])} if best else None

# Qualitative E1: demand totals of the samples each solver leaves unsolved, per cell
w, h = psf.apply_style(BODY, 1.0, aspect=0.62)
fig, axes = plt.subplots(2, 3, figsize=(w, h), sharey=False)
fig.subplots_adjust(hspace=0.5)
for ax, (n, t) in zip(axes.ravel(), CELLS):
    tot = A[f"{n}_{t}_X"].sum(axis=1); bins = np.linspace(tot.min(), tot.max(), 16)
    ax.hist(tot, bins, color="0.85", label="all samples")
    ax.hist(tot[~A[f"{n}_{t}_ipopt_solved"]], bins, histtype="step", color=COL["IPOPT"], lw=1.5, label="IPOPT unsolved")
    ax.hist(tot[~A[f"{n}_{t}_ipopt_star_solved"]], bins, histtype="step", color=COL["IPOPT*"], lw=1.5, ls="--", label="IPOPT* unsolved")
    ax.text(0.03, 0.92, f"{n}-{t}", transform=ax.transAxes, va="top")
    ax.set_xlabel("Total demand (MMSCFD)")
axes[0, 0].set_ylabel("Samples"); axes[1, 0].set_ylabel("Samples")
axes[1, 1].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.35), frameon=False)
save(fig, QUA / "E1-unsolved-demand.pdf")

# Qualitative E2: one ng_case48 sample, CL-RPINN against IPOPT* (IPOPT returns no solution on ng_case48)
n48 = fz.network(str(p.net_path("48"))); s48 = int(np.where(A["48_S_ipopt_star_solved"])[0][0])
w, h = psf.apply_style(BODY, 1.0, aspect=0.45)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(w, h))
a1.scatter(A["48_S_ipopt_star_P"][s48], A["48_S_P0"][s48], s=12, color=COL["CL-RPINN"])
lim = [A["48_S_P0"][s48].min(), A["48_S_P0"][s48].max()]; a1.plot(lim, lim, color="black", lw=0.8)
a1.set_xlabel("IPOPT* node pressure (psia)"); a1.set_ylabel("CL-RPINN node pressure (psia)")
fs, fc = A["48_S_ipopt_star_F"][s48][n48["nW"]:n48["nW"] + n48["nT"]], A["48_S_F0"][s48][n48["nW"]:n48["nW"] + n48["nT"]]
a2.scatter(fs, fc, s=12, color=COL["CL-RPINN"]); lim = [min(fs.min(), fc.min()), max(fs.max(), fc.max())]
a2.plot(lim, lim, color="black", lw=0.8); a2.set_xlabel("IPOPT* pipe flow (MMSCFD)"); a2.set_ylabel("CL-RPINN pipe flow (MMSCFD)")
save(fig, QUA / "E2-ng48-sample.pdf")

# Qualitative E3: well dispatch on ng_case48 per scenario, median over common solved samples
w, h = psf.apply_style(BODY, 1.0, aspect=0.4)
fig, axes = plt.subplots(1, 3, figsize=(w, h), sharey=True)
for ax, t in zip(axes, "SMD"):
    sub = A[f"48_{t}_sub"]; nw = n48["nW"]; xw = np.arange(nw)
    ax.bar(xw - 0.2, np.median(A[f"48_{t}_F0"][sub][:, :nw], axis=0), 0.4, color=COL["CL-RPINN"], label="CL-RPINN")
    ax.bar(xw + 0.2, np.median(A[f"48_{t}_ipopt_star_F"][sub][:, :nw], axis=0), 0.4, color=COL["IPOPT*"], label="IPOPT*")
    ax.set_xticks(xw, [str(k + 1) for k in xw]); ax.set_xlabel(f"Well, scenario {t}")
axes[0].set_ylabel("Median dispatch (MMSCFD)"); axes[1].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False)
save(fig, QUA / "E3-well-dispatch.pdf")

print(json.dumps({"E0_sample": e0_note, "E2_sample": s48, "figures": sorted(str(q.name) for q in FIG.glob("*.pdf")),
                  "qualitative": sorted(str(q.name) for q in QUA.glob("*.pdf"))}))
