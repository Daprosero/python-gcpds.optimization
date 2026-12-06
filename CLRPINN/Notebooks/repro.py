"""Shared helpers of the CL-RPINN reproducibility notebooks (CLRPINN/Notebooks/0*_*.ipynb).

Every notebook wraps the scripts that produced the published results; nothing here re-implements
an experiment. Paths are resolved from the repository root, so the notebooks run from any folder.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

RESULTS = ROOT / "CLRPINN" / "Results"
FULL_RUN = RESULTS / "full-run"          # 30 CL-RPINN runs: pred, record and theta per run (committed)
ANALYSIS = RESULTS / "full"              # tables.json, significance_full.json, arrays.npz
FIGURES = RESULTS / "paper-figures"      # R1..R6 (results_figures.py) and the paper copies
PLAN = ROOT / "tools" / "kaggle" / "fullrun" / "plan.json"
V1_RUN = ROOT / "RPINN" / "Data" / "v1-paper-run"     # 8-node split, published RPINN, 8-node IPOPT*
NET48_RUN = ROOT / "CLRPINN" / "Data" / "net48-run"   # 48-node split, IPOPT and IPOPT*
NET8_IPOPT = ROOT / "CLRPINN" / "Data" / "net8-ipopt-mac"
TIMING = {k: RESULTS / k for k in ("timing-e3", "timing-pob", "timing-batch", "timing-batch-v1")}
TRAIN_MAC = RESULTS / "train-mac"
NETS, TIPS = ("8", "48"), "SMD"
PAPER_NAMES = {"R1-balance-weymouth": "residuals", "R2-tolerance": "tolerance", "R3-limits": "limits",
               "R4-cost": "cost", "R5-time": "time", "R6-scaling": "scaling"}


def run(*args: str, log: Path | None = None) -> None:
    """Run one command from the repository root with src/ on PYTHONPATH; stop on failure."""
    env = dict(os.environ, PYTHONPATH=str(SRC), TF_CPP_MIN_LOG_LEVEL="3")
    cmd = [sys.executable if a == "python" else a for a in args]
    print("$", " ".join(str(a) for a in args), flush=True)
    with (open(log, "w") if log else open(os.devnull, "w")) as sink:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        sink.write(p.stdout)
    tail = "\n".join(p.stdout.strip().splitlines()[-5:])
    if p.returncode:
        raise RuntimeError(f"command failed ({p.returncode}):\n{tail}")
    if tail:
        print(tail)


def plan() -> list[dict]:
    return json.load(open(PLAN))


def run_dir(r: dict) -> Path:
    return FULL_RUN / r["slug"] / "out" / r["tip"]


# ---------------------------------------------------------------- tables in the paper's format
def _p(x: float) -> str:
    if x >= 0.995:
        return "1.0"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def _solved_at(A, net: str, tip: str, key: str, tol: float):
    import numpy as np
    from CLRPINN import feasibility as fz
    fams = [f"{net}_{tip}_{key}_{f}" for f in fz.FAMILIES]
    if not all(f in A.files for f in fams):
        assert A[f"{net}_{tip}_{key}_F"].shape[1] == 0, f"residuals of {key} missing"
        return 0.0  # the solver returned no solution for any sample
    worst = np.nan_to_num(np.max(np.stack([A[f] for f in fams], axis=1), axis=1), nan=np.inf)
    return 100 * float(np.mean(worst <= tol))


def convergence_rows(analysis: Path = ANALYSIS) -> list[str]:
    """Rows of Table tab:convergence: solved share at 1e-4 (1e-6 in parentheses) and the McNemar p."""
    import numpy as np
    T = json.load(open(analysis / "tables.json")); A = np.load(analysis / "arrays.npz")
    e0 = {d["scenario"]: d for d in T["E0"]}; e1 = {d["scenario"]: d for d in T["E1"]}
    rows = []
    for net in NETS:
        for tip in TIPS:
            d = e1[f"ng_case{net} {tip}"]
            pair = lambda share, key: f"{100 * share:.1f} ({_solved_at(A, net, tip, key, 1e-6):.1f})"
            v1 = pair(e0[f"ng_case8 {tip}"]["v1_solved_share"], "v1") if net == "8" else "--"
            conv = round(d["ipopt_status_ok"]); solved = round(d["ipopt_solved_share"] * 320)
            rows.append(" & ".join([
                f"{net}-{tip}", v1, pair(d["ipopt_solved_share"], "ipopt"),
                pair(d["ipopt_star_solved_share"], "ipopt_star"),
                f"{100 * d['ipopt_star_solved_share_squared_form']:.1f}", pair(d["clrpinn_solved_share"], "clr"),
                f"{conv} ({conv - solved})", str(d["ipopt_time_limit"]), f"{100 * d['capacity_binding_share']:.1f}",
                _p(d["adjusted_p"][0]), _p(d["adjusted_p"][1])]))
    return rows


def cost_rows(analysis: Path = ANALYSIS) -> list[str]:
    """Rows of Table tab:cost: cost gap, Wilcoxon p against RPINN and IPOPT*, unsupplied gas."""
    T = json.load(open(analysis / "tables.json"))
    e3 = {d["scenario"]: d for d in T["E3"]}; e3b = {d["scenario"]: d for d in T["E3b"]}
    g = lambda x: f"{x:.3f}" if x < 1000 else f"{x:.1f}"
    rows = []
    for net in NETS:
        for tip in TIPS:
            d, b = e3[f"ng_case{net} {tip}"], e3b[f"ng_case{net} {tip}"]
            rpinn = [f"{d['v1_gap_median_pct']:.3f}", _p(d["adjusted_p"])] if net == "8" else ["--", "--"]
            rows.append(" & ".join([
                f"{net}-{tip}", str(d["common_solved"]),
                f"{g(d['clrpinn_gap_median_pct'])} ({g(d['clrpinn_gap_p90_pct'])})", *rpinn,
                _p(b["cost_wilcoxon_p_adjusted"]),
                f"{b['unsupplied_mean_both_clrpinn']:.2f}", f"{b['unsupplied_mean_both_ipopt_star']:.2f}"]))
    return rows


ARCH_GROUPS = [  # (part, row of Table tab:arch, Keras layer names of flow_model_v2)
    ("Backbone", "Dense_1", ["dense"]),
    ("Flow head", "Sources", ["batch_normalization", "raw_sources"]),
    ("Flow head", "Compressors", ["batch_normalization_1", "raw_comps"]),
    ("Flow head", "Unsupplied gas", ["dense_1", "raw_unsupplied"]),
    ("Pressure head", "Normalization", ["batch_normalization_2"]),
    ("Pressure head", "Dense_2--4", ["dense_2", "batch_normalization_3", "dense_3", "batch_normalization_4",
                                      "dense_4", "batch_normalization_5"]),
    ("Pressure head", "Zone levels", ["raw_levels"]),
    ("Cost", "Operating cost", ["spent"]),
]


def arch_counts() -> dict:
    """Parameter count per row of Table tab:arch, built from the model code for both networks."""
    import tensorflow as tf
    from CLRPINN import model as clr, poc_runs as p
    tf.keras.backend.set_floatx("float64")
    out = {}
    for net in NETS:
        m = clr.flow_model_v2(str(p.net_path(net)), seed=0)
        names = {l.name: l.count_params() for l in m.layers}
        rows = {row: sum(names[n] for n in layers) for _, row, layers in ARCH_GROUPS}
        assert sum(rows.values()) == m.count_params(), "a layer is missing from ARCH_GROUPS"
        out[net] = {"rows": rows, "total": m.count_params()}
        tf.keras.backend.clear_session()
    return out


def compare_rows(ours: list[str], name: str) -> bool:
    ref = json.load(open(Path(__file__).with_name("paper_tables.json")))[name]
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    ok = True
    for a, b in zip(ours, ref):
        same = norm(a) == norm(b); ok &= same
        print(("  same  " if same else "  DIFF  ") + a + ("" if same else f"\n  paper  {b}"))
    return ok


# ---------------------------------------------------------------- figures
def pdf_equal(a: Path, b: Path) -> bool:
    """Two PDFs are equal up to their timestamps and document ID."""
    strip = lambda p: re.sub(rb"/ID ?\[<[0-9A-Fa-f]+> ?<[0-9A-Fa-f]+>\]", b"",
                             re.sub(rb"/(CreationDate|ModDate) \([^)]*\)", b"", p.read_bytes()))
    return strip(a) == strip(b)
