"""CL-RPINN one-sample latency with predict_on_batch, the same call RPINN v1 is timed with.

Seed-0 full-run model (float64); one warm-up call, then each of the 320 held-out samples alone.
Writes OUT/{net}_{tip}.json with the per-sample seconds.

Usage: PYTHONPATH=src python tools/timing_pob.py FULL_RUN_DIR OUT_DIR
"""
import json, sys, time
from pathlib import Path
import numpy as np, tensorflow as tf
from CLRPINN import model as clr, poc_runs as p
from RPINN import paper_runs as pr
from RPINN.kaggle_units import machine

full, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
tf.keras.backend.set_floatx("float64")
for net in ("8", "48"):
    for tip in "SMD":
        d = full / f"clrpinn-full-ng{net}-{tip.lower()}-s0" / "out" / tip
        X = np.load(d / f"pred_{net}_seed0.npz")["X"]
        m = clr.flow_model_v2(str(p.net_path(net)), seed=pr._seed(0, "clrpinn", net, tip))
        m.load_weights(str(d / f"model_{net}_seed0.weights.h5"))
        m.predict_on_batch(X[:1]); s = []
        for x in X:
            t = time.perf_counter(); m.predict_on_batch(x[None]); s.append(time.perf_counter() - t)
        (out / f"{net}_{tip}.json").write_text(json.dumps({"net": net, "tip": tip, "machine": machine(), "seconds": s}))
        print(net, tip, float(np.median(s)), flush=True)
