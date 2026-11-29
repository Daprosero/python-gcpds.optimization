"""E3 timing on one machine, one sample at a time: CL-RPINN, RPINN v1, IPOPT* and IPOPT.

For each network and scenario, in a fixed order and strictly sequentially (no workers):
CL-RPINN (seed 0 of the full run, float64) predicts the 320 held-out samples as one batch and then
one at a time after a warm-up call; RPINN v1 (Modelo2, ng_case8 only) predicts them one at a time;
IPOPT* solves all 320; IPOPT (60 s cap) solves the first N_IPOPT. One JSON per unit is written to
OUT/{net}_{tip}.json and an existing one is skipped, so an interrupted run resumes.

Usage: PYTHONPATH=src python tools/timing_e3.py FULL_RUN_DIR OUT_DIR [N_IPOPT]
"""
import json, sys, time
from pathlib import Path
import numpy as np, tensorflow as tf

from CLRPINN import model as clr, poc_runs as p
from RPINN import paper_runs as pr, timing_runs as tr
from RPINN.ipopt_runs import solve_sample, MAX_TIME
from RPINN.kaggle_units import machine

ROOT = Path(__file__).resolve().parents[1]
full, out = Path(sys.argv[1]), Path(sys.argv[2]); n_ipopt = int(sys.argv[3]) if len(sys.argv) > 3 else 20
out.mkdir(parents=True, exist_ok=True)


def clrpinn_seconds(net, tip, X):
    tf.keras.backend.set_floatx("float64")
    try:
        m = clr.flow_model_v2(str(p.net_path(net)), seed=pr._seed(0, "clrpinn", net, tip))
        m.load_weights(str(full / f"clrpinn-full-ng{net}-{tip.lower()}-s0" / "out" / tip / f"model_{net}_seed0.weights.h5"))
        m.predict(X, batch_size=len(X), verbose=0)
        t = time.perf_counter(); m.predict(X, batch_size=len(X), verbose=0); batched = (time.perf_counter() - t) / len(X)
        m.predict(X[:1], verbose=0); one = []
        for i in range(len(X)):
            t = time.perf_counter(); m.predict(X[i:i + 1], verbose=0); one.append(time.perf_counter() - t)
    finally:
        tf.keras.backend.set_floatx("float32")
    return one, batched


for net in ("8", "48"):
    for tip in "SMD":
        f = out / f"{net}_{tip}.json"
        if f.exists():
            continue
        base = (ROOT / "CLRPINN/Data/net48-run" / tip) if net == "48" else (ROOT / "RPINN/Data/v1-paper-run" / tip)
        X = np.load(base / "split" / f"{net}_test.npy")[:pr.IPOPT_SAMPLES].astype("float64")
        ref = np.load(full / f"clrpinn-full-ng{net}-{tip.lower()}-s0" / "out" / tip / f"pred_{net}_seed0.npz")["X"]
        assert np.allclose(ref, X), "timing samples differ from the evaluated ones"
        t0 = time.perf_counter(); rec = {"net": net, "tip": tip, "machine": machine(), "order": "sequential, one sample at a time"}
        rec["clrpinn_batch1_seconds"], rec["clrpinn_batched_seconds_per_sample"] = clrpinn_seconds(net, tip, X)
        if net == "8":
            from RPINN.paper_figures import RUN
            rec["v1_batch1_seconds"] = tr.predict_seconds(RUN, tip, net, 1)
        for key, wey, n in (("ipopt_star", "smooth", len(X)), ("ipopt", "MPCC", n_ipopt)):
            res = [solve_sample(net, x, MAX_TIME, wey) for x in X[:n]]
            rec[f"{key}_wall_seconds"] = [r["wall_seconds"] for r in res]; rec[f"{key}_status"] = [r["status"] for r in res]
        rec["seconds"] = time.perf_counter() - t0
        f.write_text(json.dumps(rec, indent=1))
        med = lambda k: round(float(np.median(rec[k])), 4) if k in rec else None
        print(json.dumps({"net": net, "tip": tip, "clrpinn": med("clrpinn_batch1_seconds"), "v1": med("v1_batch1_seconds"),
                          "ipopt_star": med("ipopt_star_wall_seconds"), "ipopt": med("ipopt_wall_seconds"),
                          "seconds": round(rec["seconds"])}), flush=True)
