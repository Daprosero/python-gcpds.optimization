"""Write the CL-RPINN reproducibility notebooks into CLRPINN/Notebooks/.

Each notebook wraps the scripts that produced the published results (no experiment is re-implemented)
and has a REGENERATE switch. With REGENERATE = False it reads the committed data and checks it; with
REGENERATE = True it re-runs its step and overwrites the committed files, which the later notebooks
then read. 04_analysis and 05_paper_figures always recompute, from whatever the earlier steps left.

Usage: python tools/build_repro_notebooks.py   (then run them with jupyter, in order 00 .. 05)
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "CLRPINN" / "Notebooks"

SETUP = """import sys, json, shutil
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))          # run from CLRPINN/Notebooks
import repro as R
print("repository:", R.ROOT)"""


def nb(title: str, intro: str, cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{intro}"), nbf.v4.new_code_cell(SETUP)]
    for kind, src in cells:
        n.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    return n


BOOKS = {}

BOOKS["00_data"] = nb(
    "00 · Demand scenarios and held-out samples",
    "Draws the demand samples of both networks (20,000 per scenario, 70/30 split, seed 0) and checks them "
    "against the committed held-out files every later step reads. `REGENERATE = True` rewrites those files.\n\n"
    "* 8-node: `RPINN.paper_runs.write_split` (the published RPINN rule) → `RPINN/Data/v1-paper-run/{S,M,D}/split/8_test.npy`\n"
    "* 48-node: `CLRPINN.net48.write_split` (demand bands S 50-80 %, M 80-100 %, D 100-130 % of source capacity) "
    "→ `CLRPINN/Data/net48-run/{S,M,D}/split/48_test.npy`\n\nRuntime: about one minute.",
    [("code", "REGENERATE = False"),
     ("code", """from RPINN import paper_runs as pr
from CLRPINN import net48
for tip in R.TIPS:
    draws = {"8": (pr.held_out_split("8", tip)[1], R.V1_RUN / tip / "split" / "8_test.npy"),
             "48": (net48.held_out_split(tip)[1], R.NET48_RUN / tip / "split" / "48_test.npy")}
    for net, (X, f) in draws.items():
        same = f.exists() and np.array_equal(np.load(f), X)
        print(f"{net}-node {tip}: {X.shape[0]} held-out samples, committed file identical: {same}")
        if REGENERATE:
            pr.write_split("8", tip, R.V1_RUN) if net == "8" else net48.write_split(R.NET48_RUN, tip)
        else:
            assert same, f"{f} differs from the seeded draw"
print("Only the first 320 held-out samples of each file are evaluated (solvers, CL-RPINN, RPINN).")""")])

BOOKS["01_train_clrpinn"] = nb(
    "01 · Training CL-RPINN (5 seeds × 2 networks × 3 scenarios)",
    "Each run is `python -m CLRPINN.poc_runs --out <run>/out --net N --tip T --seed S --epochs 600`, the command the "
    "Kaggle notebooks of `tools/kaggle/fullrun/` executed (CPU, Python 3.11, pins in `CLRPINN/requirements.txt`). "
    "It writes the weights, the per-epoch record and the predictions on the 320 held-out samples.\n\n"
    "Committed: `pred_*.npz`, `record_*.json` and the capacity scale `theta_*.npy` of every run "
    "(`CLRPINN/Results/full-run/`). Weights are not committed. `REGENERATE = True` retrains the selected runs and "
    "overwrites those files; it deletes the cached `theta_*.npy` so 04_analysis recomputes it from the new weights.\n\n"
    "Runtime on a 4-core CPU: about 20 min per 8-node run and 70 min per 48-node run (30 runs ≈ 23 h; the paper "
    "spread them over 5 Kaggle accounts). The training times quoted in the paper come from the seed-0 rerun on one "
    "Mac (`TRAIN_MAC`, written to `CLRPINN/Results/train-mac/`).",
    [("code", """REGENERATE = False
NETS, TIPS, SEEDS = ("8", "48"), "SMD", range(5)   # narrow these to retrain a subset
TRAIN_MAC = False                                  # also rerun the seed-0 timing runs on this machine"""),
     ("code", """runs = [r for r in R.plan() if r["net"] in NETS and r["tip"] in TIPS and r["seed"] in SEEDS]
print(len(runs), "runs selected")
for r in runs:
    d = R.run_dir(r)
    if REGENERATE:
        R.run("python", "-m", "CLRPINN.poc_runs", "--out", str(d.parent), "--net", r["net"], "--tip", r["tip"],
              "--seed", str(r["seed"]), "--epochs", "600", log=d.parent / "train.log")
        (d / f"theta_{r['net']}_seed{r['seed']}.npy").unlink(missing_ok=True)
    tag = f"{r['net']}_seed{r['seed']}"
    rec = json.load(open(d / f"record_{tag}.json"))
    print(f"{r['slug']:28s} train {rec['train_seconds']:7.0f} s   pred {(d / f'pred_{tag}.npz').exists()}")"""),
     ("code", """if TRAIN_MAC:
    for net in ("8", "48"):
        for tip in R.TIPS:
            R.run("python", "-m", "CLRPINN.poc_runs", "--out", str(R.TRAIN_MAC / f"ng{net}"), "--net", net,
                  "--tip", tip, "--seed", "0", "--epochs", "600", log=R.TRAIN_MAC / f"ng{net}-{tip}.log")
for net in ("8", "48"):
    s = [json.load(open(R.TRAIN_MAC / f"ng{net}" / tip / f"record_{net}_seed0.json"))["train_seconds"] for tip in R.TIPS]
    print(f"{net}-node seed-0 training on one machine: " + ", ".join(f"{t} {x:.0f} s" for t, x in zip(R.TIPS, s)))""")])

BOOKS["02_baselines"] = nb(
    "02 · Baselines: IPOPT, IPOPT* and the published RPINN",
    "IPOPT (GEKKO, signed square-root Weymouth form, 60 s cap) and IPOPT* (squared form) solve the 320 held-out "
    "samples with `python -m RPINN.ipopt_runs solve`. The published RPINN (Modelo2) is the retrained model of the "
    "v1 fidelity campaign, committed under `RPINN/Data/v1-paper-run/{S,M,D}/Modelo2/`; 04_analysis evaluates it.\n\n"
    "| Arm | Command | Output |\n|---|---|---|\n"
    "| IPOPT 8-node | `ipopt_runs solve --nets 8` | `CLRPINN/Data/net8-ipopt-mac/{tip}/ipopt/8.npz` |\n"
    "| IPOPT* 8-node | `ipopt_runs solve --nets 8 --weymouth smooth` | `RPINN/Data/v1-paper-run/{tip}/ipopt_star/8.npz` |\n"
    "| IPOPT 48-node | `ipopt_runs solve --nets 48` | `CLRPINN/Data/net48-run/{tip}/ipopt/48.npz` |\n"
    "| IPOPT* 48-node | `ipopt_runs solve --nets 48 --weymouth smooth` | `CLRPINN/Data/net48-run/{tip}/ipopt_star/48.npz` |\n\n"
    "Runtime with 4 workers: minutes for IPOPT* and up to 320 min per 48-node scenario for IPOPT (every sample hits "
    "the cap). The paper ran them on one 8-core Mac (GEKKO 1.3.3). `REGENERATE = True` overwrites the files above; "
    "`REGENERATE_RPINN = True` retrains the published RPINN on the 8-node network (`RPINN.paper_runs train`, hours).",
    [("code", """REGENERATE = False
REGENERATE_RPINN = False
WORKERS = 4"""),
     ("code", """JOBS = [("8", "MPCC", R.NET8_IPOPT, "ipopt"), ("8", "smooth", R.V1_RUN, "ipopt_star"),
        ("48", "MPCC", R.NET48_RUN, "ipopt"), ("48", "smooth", R.NET48_RUN, "ipopt_star")]
for net, form, out, arm in JOBS:
    if REGENERATE:
        if out == R.NET8_IPOPT:   # the 8-node IPOPT rerun reads the same held-out samples
            for tip in R.TIPS:
                (out / tip / "split").mkdir(parents=True, exist_ok=True)
                shutil.copy(R.V1_RUN / tip / "split" / "8_test.npy", out / tip / "split" / "8_test.npy")
        R.run("python", "-m", "RPINN.ipopt_runs", "solve", "--out", str(out), "--nets", net, "--weymouth", form,
              "--workers", str(WORKERS), "--max-time", "60")
    for tip in R.TIPS:
        s = np.load(out / tip / arm / f"{net}.npz", allow_pickle=True)
        print(f"{arm:10s} {net}-{tip}: status ok {int(np.sum(s['status'] == 'ok')):3d} / {len(s['status'])}")"""),
     ("code", """if REGENERATE_RPINN:
    R.run("python", "-m", "RPINN.paper_runs", "train", "--out", str(R.V1_RUN), "--nets", "8", "--models", "1")
for tip in R.TIPS:
    print(tip, sorted(p.name for p in (R.V1_RUN / tip / "Modelo2").glob("*8*")))""")])

BOOKS["03_timing"] = nb(
    "03 · Prediction and solve times",
    "Sequential timing on one machine with the seed-0 CL-RPINN weights, so it needs 01 with `REGENERATE = True` "
    "(the weights are not committed). Scripts, as run for the paper on one Mac:\n\n"
    "* `tools/timing_e3.py` → `timing-e3/`: CL-RPINN batch 1, RPINN batch 1, IPOPT* on all 320, IPOPT on the first 20\n"
    "* `tools/timing_pob.py` → `timing-pob/`: one-sample latency with `predict_on_batch`\n"
    "* `tools/timing_batch.py` → `timing-batch/`: seconds per sample at batch sizes 1, 8, 32, 128, 320 (10 repetitions)\n"
    "* `tools/timing_batch_v1.py` → `timing-batch-v1/`: the same for the published RPINN\n\n"
    "Absolute times depend on the machine; the ratios between methods are what the paper reports. "
    "Runtime: about 3 h, dominated by IPOPT. `REGENERATE = True` deletes and rewrites the four folders.",
    [("code", "REGENERATE = False"),
     ("code", """SCRIPTS = [("timing_e3.py", "timing-e3", [str(R.FULL_RUN)]), ("timing_pob.py", "timing-pob", [str(R.FULL_RUN)]),
           ("timing_batch.py", "timing-batch", [str(R.FULL_RUN)]), ("timing_batch_v1.py", "timing-batch-v1", [])]
for script, folder, args in SCRIPTS:
    out = R.TIMING[folder]
    if REGENERATE:
        assert any(R.FULL_RUN.rglob("model_*_seed0.weights.h5")), "train the seed-0 models first (01_train_clrpinn)"
        for f in out.glob("*.json"):
            f.unlink()
        R.run("python", f"tools/{script}", *args, str(out))
    files = sorted(out.glob("*.json"))
    print(f"{folder:16s} {len(files)} files, machine: {json.load(open(files[0])).get('machine', '?') if files else '-'}")""")])

BOOKS["04_analysis"] = nb(
    "04 · Tables and statistical tests",
    "Runs `tools/full_analysis.py` on the full-run outputs, the solver files and the timing files, and writes "
    "`CLRPINN/Results/full/{tables.json, significance_full.json, arrays.npz}` (overwritten every run). The shared "
    "feasibility check (`CLRPINN.feasibility`, tolerance 1e-4) judges every method. Tests: exact McNemar with Holm "
    "(solved samples), one-sided Wilcoxon signed-rank against RPINN, two-sided against IPOPT* for cost and one-sided "
    "for time, Holm within each family.\n\nThe cells then print Tables 3 (convergence), 4 (cost) and 2 (architecture) "
    "in the paper's format and compare them with the published rows (`paper_tables.json`). Runtime: about 1 min.",
    [("code", """PL, FR = str(R.PLAN), str(R.FULL_RUN)
R.run("python", "tools/full_analysis.py", PL, FR, *(str(R.TIMING[k]) for k in ("timing-e3", "timing-pob", "timing-batch")),
      str(R.ANALYSIS), log=R.ANALYSIS / "analysis.log")"""),
     ("md", "**Table 3.** Solved share (%) at tolerance $10^{-4}$, with $10^{-6}$ in parentheses; IPOPT converged "
            "samples (those violating the constraints); time-limit stops; capacity scale active (%); adjusted McNemar $p$."),
     ("code", "ok3 = R.compare_rows(R.convergence_rows(), 'convergence')"),
     ("md", "**Table 4.** Median cost gap (90th percentile) against the best solver on the common solved samples, "
            "published RPINN median gap, adjusted Wilcoxon $p$, and mean unsupplied gas (MMSCFD) on the samples both solve."),
     ("code", "ok4 = R.compare_rows(R.cost_rows(), 'cost')"),
     ("md", "**Table 2.** Parameters per layer group, from the model code."),
     ("code", """arch = R.arch_counts()
for part, row, _ in R.ARCH_GROUPS:
    print(f"{part:14s} {row:15s} {arch['8']['rows'][row]:>10,} {arch['48']['rows'][row]:>12,}")
print(f"{'total':30s} {arch['8']['total']:>10,} {arch['48']['total']:>12,}")"""),
     ("md", "Statistics quoted in the text (squared-form McNemar, IPOPT* cost and time tests, the 48-M tail)."),
     ("code", """T = json.load(open(R.ANALYSIS / "tables.json"))
for d in T["E1"]:
    print(d["scenario"], "squared-form adjusted p (IPOPT, IPOPT*):", ["%.2g" % p for p in d["adjusted_p_squared_form"]])
for d in T["E3b"]:
    print(d["scenario"], "| cost p %.1e | time p %.1e" % (d["cost_wilcoxon_p_adjusted"], d["time_wilcoxon_p_adjusted"]))
print("48-M tail:", json.dumps(next(d for d in T["E3b"] if d["scenario"] == "ng_case48 M")["tail"], indent=1))
for d in T["E3"]:
    print(d["scenario"], "| training s, one machine (seed 0): %.0f" % d["train_seconds_mac_seed0"])"""),
     ("code", "assert ok3 and ok4, 'a table differs from the published one'\nprint('Tables 3 and 4 match the paper.')")])

BOOKS["05_paper_figures"] = nb(
    "05 · Paper figures",
    "Runs `tools/results_figures.py` on the analysis of 04 and writes R1-R6 to `CLRPINN/Results/paper-figures/`, then "
    "copies them under the names the manuscript uses (`paper/`): residuals, tolerance, limits, cost, time, scaling. "
    "Figures 1 and 2 (method summary, test networks) are TikZ drawings, compiled from `tikz/` when `pdflatex` is "
    "installed. Each regenerated PDF is compared with the committed one, ignoring PDF timestamps and document IDs. Runtime: about 1 min.",
    [("code", """before = {p.name: p.read_bytes() for p in (R.FIGURES / "paper").glob("*.pdf")}
R.run("python", "tools/results_figures.py", str(R.ANALYSIS), str(R.FIGURES), log=R.FIGURES / "figures.log")
(R.FIGURES / "paper").mkdir(exist_ok=True)
for src, name in R.PAPER_NAMES.items():
    shutil.copy(R.FIGURES / f"{src}.pdf", R.FIGURES / "paper" / f"{name}.pdf")"""),
     ("code", """import subprocess
for tex in sorted((R.FIGURES / "tikz").glob("*.tex")):
    if shutil.which("pdflatex"):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-directory", str(R.FIGURES / "paper"), str(tex)],
                       stdout=subprocess.DEVNULL, check=True)
    else:
        print("pdflatex not found:", tex.name, "kept as committed")
for f in R.FIGURES.joinpath("paper").glob("*.aux"): f.unlink()
for f in R.FIGURES.joinpath("paper").glob("*.log"): f.unlink()"""),
     ("code", """import re
strip = lambda b: re.sub(rb"/ID ?\\[<[0-9A-Fa-f]+> ?<[0-9A-Fa-f]+>\\]", b"", re.sub(rb"/(CreationDate|ModDate) \\([^)]*\\)", b"", b))
for name in sorted(p.name for p in (R.FIGURES / "paper").glob("*.pdf")):
    new = (R.FIGURES / "paper" / name).read_bytes()
    state = "new" if name not in before else ("identical" if strip(new) == strip(before[name]) else "CHANGED")
    print(f"{name:16s} {state}")"""),
     ("code", """from IPython.display import Image, display
for src in R.PAPER_NAMES:
    display(Image(filename=str(R.FIGURES / f"{src}.png"), width=640))""")])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, book in BOOKS.items():
        nbf.write(book, OUT / f"{name}.ipynb")
        print("wrote", OUT / f"{name}.ipynb")
