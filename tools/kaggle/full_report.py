"""Full-run E3 cost gap: absolute relative gap of CL-RPINN to the best feasible IPOPT reference.

Per network and scenario, every seed's prediction is checked with the shared check; c_ref is the lower
cost of IPOPT and IPOPT* among those that pass the check on that sample; the gap is computed on samples
every CL-RPINN seed and at least one reference solve, and per-sample gaps are averaged over seeds.
On ng_case8 the v1 gap on the same subset is compared with a Wilcoxon signed-rank test.

Usage: PYTHONPATH=src python tools/kaggle/full_report.py PLAN.json FETCH_DIR
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from CLRPINN import model as clr, feasibility as fz, poc_runs as p

ROOT = Path(__file__).resolve().parents[2]
plan, fetched = json.load(open(sys.argv[1])), Path(sys.argv[2])
for net in ("8", "48"):
    path = str(p.net_path(net)); cost = clr.cost_vector(clr.read_network(path)).astype(float)
    c = lambda F: np.asarray(F, float) @ cost[:np.shape(F)[1]] if np.shape(F)[1] else np.full(len(F), np.nan)
    for tip in "SMD":
        runs = sorted((r for r in plan if r["net"] == net and r["tip"] == tip), key=lambda r: r["seed"])
        preds = [np.load(fetched / r["slug"] / "out" / tip / f"pred_{net}_seed{r['seed']}.npz") for r in runs]
        X = preds[0]["X"]; assert all(np.allclose(d["X"], X) for d in preds)
        ok = np.ones(len(X), bool); costs = []
        for d in preds:
            ok &= fz.check(path, X, d["F"], d["P"])["solved"]; costs.append(c(d["F"]))
        base = (ROOT / "CLRPINN/Data/net48-run" / tip) if net == "48" else (ROOT / "RPINN/Data/v1-paper-run" / tip)
        refc, refn = np.full(len(X), np.inf), {}
        for k in ("ipopt", "ipopt_star"):
            s = np.load(base / k / f"{net}.npz"); assert np.allclose(s["X"], X)
            if s["F"].shape[1] == 0: refn[k] = 0; continue
            sv = fz.check(path, X, s["F"], s["P"])["solved"]; refn[k] = int(sv.sum())
            refc = np.where(sv, np.minimum(refc, c(s["F"])), refc)
        sub = ok & np.isfinite(refc)
        gap = np.mean([np.abs(ci[sub] - refc[sub]) / np.abs(refc[sub]) for ci in costs], axis=0)
        row = {"net": net, "tip": tip, "clrpinn_all_seeds_solved": int(ok.sum()), "ref_solved": refn,
               "common": int(sub.sum()), "gap_median_pct": round(100 * float(np.median(gap)), 3),
               "gap_p90_pct": round(100 * float(np.percentile(gap, 90)), 3), "gap_max_pct": round(100 * float(gap.max()), 3),
               "per_seed_gap_median_pct": [round(100 * float(np.median(np.abs(ci[sub] - refc[sub]) / np.abs(refc[sub]))), 3) for ci in costs],
               "predict_s_median": round(float(np.median([np.median(d["predict_seconds"]) for d in preds])), 5)}
        if net == "8":
            from RPINN import paper_figures as pf
            v1 = pf.rpinn(pf.RUN, tip, net, 1); assert np.allclose(v1["X"], X)
            vs = fz.check(path, X, v1["F"], v1["P"])["solved"]; s2 = sub
            g1 = np.abs(c(v1["F"])[s2] - refc[s2]) / np.abs(refc[s2])
            gc = np.mean([np.abs(ci[s2] - refc[s2]) / np.abs(refc[s2]) for ci in costs], axis=0)
            row["v1"] = {"solved": int(vs.sum()), "common_with_v1": int(s2.sum()),
                         "v1_gap_median_pct": round(100 * float(np.median(g1)), 3) if s2.any() else None,
                         "clrpinn_gap_median_pct_on_subset": round(100 * float(np.median(gc)), 3) if s2.any() else None,
                         "wilcoxon_p_less": float(wilcoxon(gc, g1, alternative="less").pvalue) if s2.sum() > 5 else None}
            st = np.load(base / "ipopt_star" / f"{net}.npz"); row["ipopt_star_solve_s_median"] = round(float(np.median(st["wall_seconds"])), 4)
        else:
            st = np.load(base / "ipopt_star" / f"{net}.npz"); row["ipopt_star_solve_s_median"] = round(float(np.median(st["wall_seconds"])), 4)
        print(json.dumps(row), flush=True)
