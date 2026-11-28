"""Per fetched run: shared-check verdict, capacity-scale factor theta and cost gap to IPOPT*.

Usage: PYTHONPATH=src python tools/kaggle/poc_report.py PLAN.json FETCH_DIR
"""
import json, sys
from pathlib import Path
import numpy as np, tensorflow as tf
from CLRPINN import model as clr, feasibility as fz, poc_runs as p
from RPINN import paper_runs as pr

ROOT = Path(__file__).resolve().parents[2]
plan, fetched = json.load(open(sys.argv[1])), Path(sys.argv[2])
tf.keras.backend.set_floatx("float64")
for r in plan:
    net, tip = r["net"], r["tip"]
    out = fetched / r["slug"] / "out" / tip
    if not (out / f"pred_{net}_seed0.npz").exists():
        print(r["slug"], "NO OUTPUT"); continue
    d = np.load(out / f"pred_{net}_seed0.npz"); path = str(p.net_path(net))
    c = fz.check(path, d["X"], d["F"], d["P"])
    rec = json.load(open(out / f"record_{net}_seed0.json"))
    m = clr.flow_model_v2(path, seed=pr._seed(0, "clrpinn", net, tip), slack_weight=rec.get("slack_weight", 1.0))
    m.load_weights(str(out / f"model_{net}_seed0.weights.h5"))
    theta = tf.keras.Model(m.inputs, m.get_layer("capacity").output[2]).predict(d["X"], verbose=0)[:, 0]
    ref = (ROOT / "CLRPINN/Data/net48-run" / tip / "ipopt_star/48.npz") if net == "48" else (ROOT / "RPINN/Data/v1-paper-run" / tip / "ipopt_star/8.npz")
    s = np.load(ref); ok = s["status"] == "ok"
    cost = clr.cost_vector(clr.read_network(path)).astype(float); k = d["F"].shape[1]
    gap = (d["F"][ok] @ cost[:k] - s["F"][ok][:, :k] @ cost[:k]) / np.abs(s["F"][ok][:, :k] @ cost[:k])
    L = rec["loss"]["val_Cost_loss"]
    first_drop = (rec.get("lr_epochs") or [len(L)])[0]
    spread = lambda a: round(float(np.max(a) - np.min(a)), 5) if len(a) else None
    extra = {"val_cost_min": round(float(np.min(L)), 5), "val_cost_min_epoch": int(np.argmin(L)) + 1,
             "val_spread_before_first_drop_last10": spread(L[max(0, first_drop - 10):first_drop]),
             "val_spread_last10": spread(L[-10:])}
    print(json.dumps({"run": r["slug"], "solved": int(c["solved"].sum()), "theta_median": round(float(np.median(theta)), 3),
                      "theta_binds_share": round(float((theta < 0.999).mean()), 3), "gap_median_pct": round(100 * float(np.median(gap)), 2),
                      "gap_p90_pct": round(100 * float(np.percentile(gap, 90)), 2), "val_cost_first_last": [round(L[0], 5), round(L[-1], 5)], **extra}), flush=True)
