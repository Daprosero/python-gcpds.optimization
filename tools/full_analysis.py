"""Full-run analysis of the CL-RPINN experiments protocol v03: E0 to E3 tables and significance rows.

Reads the 30 fetched CL-RPINN runs, the stored RPINN v1 (Modelo2) predictions, the IPOPT and IPOPT*
solves, and the E3 timing files; passes every arm through the shared check (CLRPINN.feasibility);
writes OUT/tables.json (one entry per experiment) and OUT/significance_full.json (one row per test).

Tests, as the protocol declares them:
  E0, E1  exact McNemar (two-sided binomial test on the discordant pairs), Holm within the experiment;
  E2, E3  Wilcoxon signed-rank, one-sided (CL-RPINN lower), Holm within the experiment,
          rank-biserial r with a 2000-resample bootstrap interval.
A CL-RPINN sample is solved only when all 5 seeds pass; per-sample CL-RPINN values are seed means.

Usage: PYTHONPATH=src python tools/full_analysis.py PLAN.json FETCH_DIR TIMING_DIR POB_DIR BATCH_DIR OUT_DIR
"""
import json, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from scipy.stats import binomtest, wilcoxon, beta as beta_dist

from CLRPINN import model as clr, feasibility as fz, poc_runs as p
from RPINN import paper_runs as pr, paper_figures as pf

ROOT = Path(__file__).resolve().parents[1]
plan = json.load(open(sys.argv[1]))
fetched, timing, pob, batch, out = (Path(a) for a in sys.argv[2:7])
out.mkdir(parents=True, exist_ok=True)
ALPHA, TIPS, NETS = 0.05, "SMD", ("8", "48")
FAMS = ("balance", "weymouth", "weymouth_squared", "flow_bounds", "pressure", "ratio")
rng = np.random.default_rng(0)


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i])); adj[i] = run
    return adj.tolist()


def mcnemar(a, b):
    """Exact McNemar on paired solved flags; effect size: matched odds ratio b10/b01 with exact CI."""
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum()); n = n10 + n01
    if n == 0:
        return {"statistic": 0, "p": 1.0, "effect": None, "ci": None, "discordant": [n10, n01]}
    pval = binomtest(n10, n, 0.5).pvalue
    lo = beta_dist.ppf(0.025, n10, n01 + 1) if n10 else 0.0
    hi = beta_dist.ppf(0.975, n10 + 1, n01) if n01 else 1.0
    odds = lambda q: q / (1 - q) if q < 1 else float("inf")
    return {"statistic": min(n10, n01), "p": float(pval), "effect": (n10 / n01) if n01 else float("inf"),
            "ci": [odds(lo), odds(hi)], "discordant": [n10, n01]}


def rank_biserial(d):
    d = d[d != 0]
    if not len(d):
        return 0.0
    from scipy.stats import rankdata
    r = rankdata(np.abs(d)); return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def wilcox(x, y):
    """One-sided Wilcoxon, x lower than y; rank-biserial r of (y - x) with a bootstrap interval."""
    d = np.asarray(y, float) - np.asarray(x, float)
    res = wilcoxon(x, y, alternative="less")
    boots = [rank_biserial(d[rng.integers(0, len(d), len(d))]) for _ in range(2000)]
    return {"statistic": float(res.statistic), "p": float(res.pvalue), "effect": rank_biserial(d),
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "n": int(len(d))}


def viol(path, X, F, P):
    v = fz.check(path, X, F, P); n = fz.network(path)
    pipe = np.asarray(F, float)[:, n["nW"]:n["nW"] + n["nT"]]; P = np.asarray(P, float)
    d = P[:, n["i"]] ** 2 - P[:, n["j"]] ** 2
    v["weymouth_squared"] = (np.abs(pipe * np.abs(pipe) - n["K"] * d).max(axis=1) / fz.F_BASE ** 2
                             if n["nT"] else np.zeros(len(P)))
    fams = [v[k] for k in fz.FAMILIES if k != "weymouth"] + [v["weymouth_squared"]]
    w = np.nan_to_num(np.stack(fams, axis=1), nan=np.inf)
    v["solved_squared"] = (w <= fz.TOL).all(axis=1)
    return v


def unsupplied(path, F):
    """Total unsupplied gas per sample (MMSCFD): the unsupplied block of the flow vector, summed over nodes and users."""
    n = fz.network(path); o = n["nW"] + n["nT"] + n["nC"]
    return np.asarray(F, float)[:, o:o + n["nU"] * n["N"]].reshape(len(F), n["nU"], n["N"]).sum(axis=(1, 2))


def share(m):
    return round(float(np.mean(m)), 4)


tf.keras.backend.set_floatx("float64")
data = {}
for net in NETS:
    path = str(p.net_path(net)); cost = clr.cost_vector(clr.read_network(path)).astype(float)
    c = lambda F: np.asarray(F, float) @ cost[:np.shape(F)[1]]
    for tip in TIPS:
        runs = sorted((r for r in plan if r["net"] == net and r["tip"] == tip), key=lambda r: r["seed"])
        preds = [np.load(fetched / r["slug"] / "out" / tip / f"pred_{net}_seed{r['seed']}.npz") for r in runs]
        X = preds[0]["X"]
        cv = [viol(path, X, d["F"], d["P"]) for d in preds]
        theta = []
        for r in runs:
            # The per-sample capacity scale is cached beside the predictions (theta_*.npy, committed), so the
            # analysis replays without the trained weights; it is recomputed from the weights when absent.
            run_dir = fetched / r["slug"] / "out" / tip
            cache = run_dir / f"theta_{net}_seed{r['seed']}.npy"
            if cache.exists():
                theta.append(np.load(cache)); continue
            m = clr.flow_model_v2(path, seed=pr._seed(r["seed"], "clrpinn", net, tip))
            m.load_weights(str(run_dir / f"model_{net}_seed{r['seed']}.weights.h5"))
            theta.append(tf.keras.Model(m.inputs, m.get_layer("capacity").output[2]).predict(X, verbose=0)[:, 0])
            np.save(cache, theta[-1])
        rec = [json.load(open(fetched / r["slug"] / "out" / tip / f"record_{net}_seed{r['seed']}.json")) for r in runs]
        # IPOPT on ng_case8 was rerun on the timing machine (Mac, GEKKO 1.3.3); IPOPT* and the 48-node solves were run there too.
        base = (ROOT / "CLRPINN/Data/net48-run" / tip) if net == "48" else (ROOT / "RPINN/Data/v1-paper-run" / tip)
        src = {"ipopt": (ROOT / "CLRPINN/Data/net8-ipopt-mac" / tip) if net == "8" else base, "ipopt_star": base}
        ref = {}
        for k in ("ipopt", "ipopt_star"):
            s = np.load(src[k] / k / f"{net}.npz"); assert np.allclose(s["X"], X)
            if s["F"].shape[1] == 0:
                ref[k] = {"solved": np.zeros(len(X), bool), "solved_squared": np.zeros(len(X), bool), "status": s["status"], "v": None, "cost": None}
            else:
                v = viol(path, X, s["F"], s["P"])
                ref[k] = {"solved": v["solved"], "solved_squared": v["solved_squared"], "status": s["status"], "v": v, "cost": c(s["F"])}
        v1 = None
        if net == "8":
            tf.keras.backend.set_floatx("float32"); o = pf.rpinn(pf.RUN, tip, net, 1)
            tf.keras.backend.set_floatx("float64"); assert np.allclose(o["X"], X)
            v1 = {"v": viol(path, X, o["F"], o["P"]), "cost": c(o["F"])}
        data[net, tip] = {"F0": preds[0]["F"], "P0": preds[0]["P"],
                          "refF": {k: np.load(src[k] / k / f"{net}.npz")["F"] for k in ("ipopt", "ipopt_star")},
                          "refP": {k: np.load(src[k] / k / f"{net}.npz")["P"] for k in ("ipopt", "ipopt_star")},
                          "X": X, "cv": cv, "theta": theta, "rec": rec, "ref": ref, "v1": v1,
                          "ccost": [c(d["F"]) for d in preds], "cuns": [unsupplied(path, d["F"]) for d in preds],
                          "path": path, "costfn": c}

sig, tables = [], {}

# E0: v1 and IPOPT against IPOPT* on ng_case8
rows, tests = [], []
for tip in TIPS:
    d = data["8", tip]; st = d["ref"]["ipopt_star"]["solved"]; ip = d["ref"]["ipopt"]
    v1s = d["v1"]["v"]["solved"]
    t1, t2 = mcnemar(v1s, st), mcnemar(ip["solved"], st)
    conv_bad = (ip["status"] == "ok") & (ip["v"]["weymouth"] > fz.TOL)
    tests += [("E0 v1 vs IPOPT* solved " + tip, t1, 320), ("E0 IPOPT vs IPOPT* solved " + tip, t2, 320)]
    rows.append({"scenario": f"ng_case8 {tip}", "v1_solved_share": share(v1s), "ipopt_solved_share": share(ip["solved"]),
                 "ipopt_converged_violating_weymouth": int(conv_bad.sum()), "ipopt_converged": int((ip["status"] == "ok").sum()),
                 "ipopt_star_solved_share": share(st), "discordant_v1_vs_star": t1["discordant"],
                 "discordant_ipopt_vs_star": t2["discordant"],
                 "v1_balance_median": float(np.median(d["v1"]["v"]["balance"])),
                 "v1_weymouth_median": float(np.median(d["v1"]["v"]["weymouth"]))})
adj = holm([t["p"] for _, t, _ in tests])
for (name, t, n), a in zip(tests, adj):
    sig.append({"comparison": name, "test": "exact McNemar", "statistic": t["statistic"], "p_raw": t["p"], "p_adjusted": a,
                "correction": "Holm over 6", "effect_size": t["effect"], "effect_size_name": "matched odds ratio (first solved only / second solved only)",
                "effect_ci": t["ci"], "samples": n, "alpha": ALPHA, "hypothesis": "H1", "experiment": "E0"})
for r, k in zip(rows, range(3)):
    r["adjusted_p"] = [adj[2 * k], adj[2 * k + 1]]
tables["E0"] = rows

# E1: CL-RPINN against IPOPT and IPOPT* on both networks
rows, tests = [], []
for net in NETS:
    for tip in TIPS:
        d = data[net, tip]; ok = np.all([v["solved"] for v in d["cv"]], axis=0)
        r = {"scenario": f"ng_case{net} {tip}", "clrpinn_solved_share": share(ok),
             "clrpinn_seed_solved": [int(v["solved"].sum()) for v in d["cv"]],
             "capacity_binding_share": round(float(np.mean([(t < 0.999).mean() for t in d["theta"]])), 4)}
        for k in ("ipopt", "ipopt_star"):
            s = d["ref"][k]; r[f"{k}_solved_share"] = share(s["solved"])
            r[f"{k}_solved_share_squared_form"] = share(s["solved_squared"])
            r[f"{k}_time_limit"] = int(sum("Time" in str(x) for x in s["status"]))
            r[f"{k}_status_ok"] = int((s["status"] == "ok").sum())
            t = mcnemar(ok, s["solved"]); r[f"discordant_vs_{k}"] = t["discordant"]
            tests.append((f"E1 CL-RPINN vs {'IPOPT*' if k == 'ipopt_star' else 'IPOPT'} solved ng_case{net} {tip}", t, len(ok)))
        rows.append(r)
adj = holm([t["p"] for _, t, _ in tests])
for (name, t, n), a in zip(tests, adj):
    sig.append({"comparison": name, "test": "exact McNemar", "statistic": t["statistic"], "p_raw": t["p"], "p_adjusted": a,
                "correction": "Holm over 12", "effect_size": t["effect"], "effect_size_name": "matched odds ratio (CL-RPINN solved only / baseline solved only)",
                "effect_ci": t["ci"], "samples": n, "alpha": ALPHA, "hypothesis": "H2", "experiment": "E1"})
for k, r in enumerate(rows):
    r["adjusted_p"] = [adj[2 * k], adj[2 * k + 1]]
tables["E1"] = rows

# E1b: the same comparison when the Weymouth equation is checked in its squared form (sensitivity of E1 to the form)
tests = []
for k_row, (net, tip) in enumerate((n_, t_) for n_ in NETS for t_ in TIPS):
    d = data[net, tip]; okq = np.all([v["solved_squared"] for v in d["cv"]], axis=0); r = rows[k_row]
    r["clrpinn_solved_share_squared_form"] = share(okq)
    for k in ("ipopt", "ipopt_star"):
        t = mcnemar(okq, d["ref"][k]["solved_squared"]); r[f"discordant_vs_{k}_squared_form"] = t["discordant"]
        tests.append((f"E1b CL-RPINN vs {'IPOPT*' if k == 'ipopt_star' else 'IPOPT'} solved, squared Weymouth form, ng_case{net} {tip}", t, len(okq)))
adj = holm([t["p"] for _, t, _ in tests])
for (name, t, n), a in zip(tests, adj):
    sig.append({"comparison": name, "test": "exact McNemar", "statistic": t["statistic"], "p_raw": t["p"], "p_adjusted": a,
                "correction": "Holm over 12", "effect_size": t["effect"], "effect_size_name": "matched odds ratio (CL-RPINN solved only / baseline solved only)",
                "effect_ci": t["ci"], "samples": n, "alpha": ALPHA, "hypothesis": "H2", "experiment": "E1"})
for k, r in enumerate(rows):
    r["adjusted_p_squared_form"] = [adj[2 * k], adj[2 * k + 1]]

# E2: per-family maximum violation; Wilcoxon CL-RPINN vs v1 on ng_case8 (pooled over scenarios)
rows, tests = [], []
for net in NETS:
    for fam in FAMS + ("balance_relative",):
        cl = np.concatenate([np.max([v[fam] for v in data[net, t]["cv"]], axis=0) for t in TIPS])
        r = {"network": f"ng_case{net}", "family": fam, "clrpinn_max": float(cl.max()),
             "clrpinn_share_above_tol": share(cl > fz.TOL)}
        for k in ("ipopt", "ipopt_star"):
            vals = [data[net, t]["ref"][k]["v"][fam][data[net, t]["ref"][k]["status"] == "ok"]
                    for t in TIPS if data[net, t]["ref"][k]["v"] is not None]
            vals = np.concatenate(vals) if vals else np.array([])
            r[f"{k}_max_on_reported_converged"] = float(vals.max()) if len(vals) else None
            r[f"{k}_share_above_tol"] = share(vals > fz.TOL) if len(vals) else None
        if net == "8":
            v1 = np.concatenate([data[net, t]["v1"]["v"][fam] for t in TIPS])
            r["v1_max"] = float(v1.max()); r["v1_share_above_tol"] = share(v1 > fz.TOL)
            if fam in ("balance", "weymouth"):
                clm = np.concatenate([np.mean([np.log10(np.maximum(v[fam], 1e-16)) for v in data[net, t]["cv"]], axis=0) for t in TIPS])
                tests.append((f"E2 CL-RPINN vs v1 log violation ng_case8 {fam}", wilcox(clm, np.log10(np.maximum(v1, 1e-16))), r))
        rows.append(r)
adj = holm([t["p"] for _, t, _ in tests])
for (name, t, r), a in zip(tests, adj):
    r["wilcoxon_adjusted_p"] = a; r["rank_biserial"] = t["effect"]
    sig.append({"comparison": name, "test": "Wilcoxon signed-rank, one-sided", "statistic": t["statistic"], "p_raw": t["p"],
                "p_adjusted": a, "correction": "Holm over 2", "effect_size": t["effect"], "effect_size_name": "rank-biserial r",
                "effect_ci": t["ci"], "samples": t["n"], "alpha": ALPHA, "hypothesis": "H3", "experiment": "E2"})
tables["E2"] = rows

# E3: absolute cost gap and time
rows, tests = [], []
for net in NETS:
    for tip in TIPS:
        d = data[net, tip]; ok = np.all([v["solved"] for v in d["cv"]], axis=0)
        refc = np.full(len(ok), np.inf)
        for k in ("ipopt", "ipopt_star"):
            s = d["ref"][k]
            if s["cost"] is not None:
                refc = np.where(s["solved"], np.minimum(refc, s["cost"]), refc)
        sub = ok & np.isfinite(refc)
        gap = np.mean([np.abs(ci[sub] - refc[sub]) / np.abs(refc[sub]) for ci in d["ccost"]], axis=0)
        d["gap"], d["sub"] = gap, sub
        d["gap_all"] = np.where(np.isfinite(refc), np.mean([np.abs(ci - refc) / np.abs(np.where(np.isfinite(refc), refc, 1)) for ci in d["ccost"]], axis=0), np.nan)
        refq = np.full(len(ok), np.inf)
        for k in ("ipopt", "ipopt_star"):
            s = d["ref"][k]
            if s["cost"] is not None:
                refq = np.where(s["solved_squared"], np.minimum(refq, s["cost"]), refq)
        subq = ok & np.isfinite(refq)
        gq = np.mean([np.abs(ci[subq] - refq[subq]) / np.abs(refq[subq]) for ci in d["ccost"]], axis=0)
        tm = json.load(open(timing / f"{net}_{tip}.json")); tp = json.load(open(pob / f"{net}_{tip}.json"))
        tb = json.load(open(batch / f"{net}_{tip}.json"))
        r = {"scenario": f"ng_case{net} {tip}", "common_solved": int(sub.sum()),
             "clrpinn_gap_median_pct": round(100 * float(np.median(gap)), 3),
             "clrpinn_gap_p90_pct": round(100 * float(np.percentile(gap, 90)), 3),
             "squared_form_sensitivity": {"common_solved": int(subq.sum()), "gap_median_pct": round(100 * float(np.median(gq)), 3),
                                          "gap_p90_pct": round(100 * float(np.percentile(gq, 90)), 3)},
             "clrpinn_batch1_s": float(np.median(tp["seconds"])),
             "clrpinn_batched_320_s": float(np.median(tb["seconds_per_sample"]["320"])),
             "ipopt_star_s": float(np.median(tm["ipopt_star_wall_seconds"])),
             "ipopt_s_first20": float(np.median(tm["ipopt_wall_seconds"])),
             "speedup_batch1_vs_ipopt_star": round(float(np.median(tm["ipopt_star_wall_seconds"]) / np.median(tp["seconds"])), 1),
             "speedup_batched_vs_ipopt_star": round(float(np.median(tm["ipopt_star_wall_seconds"]) / np.median(tb["seconds_per_sample"]["320"])), 1),
             "train_seconds_mean": round(float(np.mean([x["train_seconds"] for x in d["rec"]])), 1),
             "train_seconds_mac_seed0": round(float(json.load(open(ROOT / "CLRPINN/Results/train-mac" / f"ng{net}" / tip / f"record_{net}_seed0.json"))["train_seconds"]), 1),
             "batch_size_seconds_per_sample": {b: float(np.median(v)) for b, v in tb["seconds_per_sample"].items()}}
        if net == "8":
            g1 = np.abs(d["v1"]["cost"][sub] - refc[sub]) / np.abs(refc[sub])
            r["v1_gap_median_pct"] = round(100 * float(np.median(g1)), 3)
            r["v1_batch1_s"] = float(np.median(tm["v1_batch1_seconds"]))
            tests.append((f"E3 CL-RPINN vs v1 absolute gap ng_case8 {tip}", wilcox(gap, g1), r))
        rows.append(r)
adj = holm([t["p"] for _, t, _ in tests])
for (name, t, r), a in zip(tests, adj):
    r["adjusted_p"] = a; r["rank_biserial"] = t["effect"]
    sig.append({"comparison": name, "test": "Wilcoxon signed-rank, one-sided", "statistic": t["statistic"], "p_raw": t["p"],
                "p_adjusted": a, "correction": "Holm over 3", "effect_size": t["effect"], "effect_size_name": "rank-biserial r",
                "effect_ci": t["ci"], "samples": t["n"], "alpha": ALPHA, "hypothesis": "H4", "experiment": "E3"})
tables["E3"] = rows

# E3b: CL-RPINN against IPOPT* on the samples both solve -- cost (two-sided) and time per sample (one-sided,
# CL-RPINN lower), Holm over the six cases each; mean unsupplied gas on the samples both solve; the 48-M tail.
rows, cost_t, time_t = [], [], []
for net in NETS:
    for tip in TIPS:
        d = data[net, tip]; ok = np.all([v["solved"] for v in d["cv"]], axis=0); st = d["ref"]["ipopt_star"]
        both = ok & st["solved"]; cc = np.mean(d["ccost"], axis=0); cs = st["cost"]
        uc = np.mean(d["cuns"], axis=0); us = unsupplied(d["path"], d["refF"]["ipopt_star"])
        rel = 100 * (cc[both] - cs[both]) / np.abs(cs[both])
        tm = json.load(open(timing / f"{net}_{tip}.json"))
        tb, ts = np.array(tm["clrpinn_batch1_seconds"], float), np.array(tm["ipopt_star_wall_seconds"], float)
        cw = wilcoxon(cc[both], cs[both], alternative="two-sided"); tw = wilcoxon(tb, ts, alternative="less")
        r = {"scenario": f"ng_case{net} {tip}", "both_solved": int(both.sum()),
             "cost_rel_diff_median_pct": float(np.median(rel)),
             "clrpinn_cost_higher": int((rel > 1e-4).sum()), "clrpinn_cost_lower": int((rel < -1e-4).sum()),
             "cost_wilcoxon_p_raw": float(cw.pvalue), "time_wilcoxon_p_raw": float(tw.pvalue),
             "cost_rank_biserial": rank_biserial(cc[both] - cs[both]), "time_rank_biserial": rank_biserial(ts - tb),
             "unsupplied_mean_both_clrpinn": float(np.mean(uc[both])),
             "unsupplied_mean_both_ipopt_star": float(np.mean(us[both]))}
        if net == "48" and tip == "M":
            ex = uc - us; sub = d["sub"]; tail = sub & (d["gap_all"] >= np.percentile(d["gap_all"][sub], 90))
            active = np.any([t < 0.999 for t in d["theta"]], axis=0)
            r["tail"] = {"common": int(sub.sum()), "excess_unsupplied_median_common": float(np.median(ex[sub])),
                         "excess_unsupplied_positive_common": int((ex[sub] > 0).sum()), "tail_samples": int(tail.sum()),
                         "tail_excess_unsupplied_min": float(ex[tail].min()), "tail_excess_unsupplied_max": float(ex[tail].max()),
                         "tail_ipopt_star_unsupplied_max": float(us[tail].max()),
                         "tail_cost_ratio_median": float(np.median((cc / cs)[tail])),
                         "tail_capacity_scale_active_any_seed": int((tail & active).sum())}
        cost_t.append(cw.pvalue); time_t.append(tw.pvalue); rows.append(r)
for r, a, b in zip(rows, holm(cost_t), holm(time_t)):
    r["cost_wilcoxon_p_adjusted"] = a; r["time_wilcoxon_p_adjusted"] = b
    sig.append({"comparison": f"E3b CL-RPINN vs IPOPT* cost {r['scenario']}", "test": "Wilcoxon signed-rank, two-sided",
                "p_raw": r["cost_wilcoxon_p_raw"], "p_adjusted": a, "correction": "Holm over 6", "effect_size": r["cost_rank_biserial"],
                "effect_size_name": "rank-biserial r", "samples": r["both_solved"], "alpha": ALPHA, "experiment": "E3"})
    sig.append({"comparison": f"E3b CL-RPINN vs IPOPT* time per sample {r['scenario']}", "test": "Wilcoxon signed-rank, one-sided",
                "p_raw": r["time_wilcoxon_p_raw"], "p_adjusted": b, "correction": "Holm over 6", "effect_size": r["time_rank_biserial"],
                "effect_size_name": "rank-biserial r", "samples": 320, "alpha": ALPHA, "experiment": "E3"})
tables["E3b"] = rows

# Convergence curves: validation cost loss per epoch, mean and std over seeds
tables["curves"] = {f"{n}_{t}": {"mean": np.mean([x["loss"]["val_Cost_loss"] for x in data[n, t]["rec"]], axis=0).tolist(),
                                 "std": np.std([x["loss"]["val_Cost_loss"] for x in data[n, t]["rec"]], axis=0).tolist()}
                    for n in NETS for t in TIPS}

arr = {}
for (n, t), d in data.items():
    k = f"{n}_{t}_"
    arr[k + "X"], arr[k + "F0"], arr[k + "P0"], arr[k + "gap"], arr[k + "sub"] = d["X"], d["F0"], d["P0"], d["gap"], d["sub"]
    arr[k + "clr_solved"] = np.all([v["solved"] for v in d["cv"]], axis=0)
    for f in FAMS + ("balance_relative",):
        arr[k + "clr_" + f] = np.max([v[f] for v in d["cv"]], axis=0)
    for a in ("ipopt", "ipopt_star"):
        s = d["ref"][a]; arr[k + a + "_solved"] = s["solved"]; arr[k + a + "_solved_squared"] = s["solved_squared"]
        arr[k + a + "_ok"] = s["status"] == "ok"; arr[k + a + "_F"] = d["refF"][a]; arr[k + a + "_P"] = d["refP"][a]
        if s["v"] is not None:
            for f in FAMS:
                arr[k + a + "_" + f] = s["v"][f]
    if d["v1"] is not None:
        arr[k + "v1_solved"] = d["v1"]["v"]["solved"]
        for f in FAMS:
            arr[k + "v1_" + f] = d["v1"]["v"][f]
np.savez_compressed(out / "arrays.npz", **arr)
clean = lambda o: json.loads(json.dumps(o, default=lambda x: x.item() if hasattr(x, "item") else str(x)).replace("Infinity", "null"))
(out / "tables.json").write_text(json.dumps(clean(tables), indent=1))
(out / "significance_full.json").write_text(json.dumps(clean(sig), indent=1))
for e in ("E0", "E1", "E2", "E3", "E3b"):
    print(e, json.dumps(clean(tables[e]))[:3000])
print("SIG", json.dumps([{k: s[k] for k in ("comparison", "p_raw", "p_adjusted", "effect_size")} for s in clean(sig)]))
