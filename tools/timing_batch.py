"""CL-RPINN per-sample prediction time as a function of batch size, on one machine, sequentially.

For each network and scenario, the seed-0 full-run model (float64) predicts the 320 held-out samples
in chunks of each batch size; after one warm-up pass, the whole 320 are timed REPS times per batch
size. One JSON per unit (OUT/{net}_{tip}.json) holds the per-repetition seconds per sample.

Usage: PYTHONPATH=src python tools/timing_batch.py FULL_RUN_DIR OUT_DIR [REPS]
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, tensorflow as tf

from CLRPINN import model as clr, poc_runs as p
from RPINN import paper_runs as pr
from RPINN.kaggle_units import machine

ROOT = Path(__file__).resolve().parents[1]
BATCHES = (1, 8, 32, 128, 320)
full, out = Path(sys.argv[1]), Path(sys.argv[2]); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 10
out.mkdir(parents=True, exist_ok=True)
tf.keras.backend.set_floatx("float64")

for net in ("8", "48"):
    for tip in "SMD":
        f = out / f"{net}_{tip}.json"
        if f.exists():
            continue
        X = np.load(full / f"clrpinn-full-ng{net}-{tip.lower()}-s0" / "out" / tip / f"pred_{net}_seed0.npz")["X"]
        m = clr.flow_model_v2(str(p.net_path(net)), seed=pr._seed(0, "clrpinn", net, tip))
        m.load_weights(str(full / f"clrpinn-full-ng{net}-{tip.lower()}-s0" / "out" / tip / f"model_{net}_seed0.weights.h5"))
        rec = {"net": net, "tip": tip, "n": int(len(X)), "reps": reps, "machine": machine(),
               "cpu_count": os.cpu_count(), "seconds_per_sample": {}}
        for b in BATCHES:
            m.predict(X[:b], batch_size=b, verbose=0)
            runs = []
            for _ in range(reps):
                t = time.perf_counter(); m.predict(X, batch_size=b, verbose=0)
                runs.append((time.perf_counter() - t) / len(X))
            rec["seconds_per_sample"][str(b)] = runs
            print(json.dumps({"net": net, "tip": tip, "batch": b, "median": float(np.median(runs))}), flush=True)
        f.write_text(json.dumps(rec, indent=1))
