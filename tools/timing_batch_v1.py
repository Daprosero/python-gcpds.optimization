"""Published RPINN (v1) per-sample prediction time as a function of batch size, on one machine.

Mirror of tools/timing_batch.py for the published RPINN (Modelo2, ng_case8 only, float32 as published):
for each scenario the 320 held-out samples are predicted in chunks of each batch size; after one
warm-up pass, the whole 320 are timed REPS times per batch size. One JSON per unit
(OUT/8_{tip}.json) holds the per-repetition seconds per sample.

Usage: PYTHONPATH=src python tools/timing_batch_v1.py OUT_DIR [REPS]
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, tensorflow as tf

from RPINN.model_real_data_ import flow_model
from RPINN.paper_runs import IPOPT_SAMPLES, net_path
from RPINN.paper_figures import RUN
from RPINN.kaggle_units import machine

BATCHES = (1, 8, 32, 128, 320)
out = Path(sys.argv[1]); reps = int(sys.argv[2]) if len(sys.argv) > 2 else 10
out.mkdir(parents=True, exist_ok=True)
tf.keras.backend.set_floatx("float32")
net, k, s = "8", 2, 1

for tip in "SMD":
    f = out / f"{net}_{tip}.json"
    if f.exists():
        continue
    X = np.load(RUN / tip / "split" / f"{net}_test.npy")[:IPOPT_SAMPLES].astype("float32")
    fd = np.load(RUN / tip / f"Modelo{k}" / f"fd_{net}.npy")
    m = flow_model(str(net_path(net)), fd, s=s)
    m.load_weights(str(RUN / tip / f"Modelo{k}" / f"model{k}_{net}.h5"))
    sub = tf.keras.Model(m.inputs, [m.get_layer("F").output, m.get_layer("P").output])
    rec = {"net": net, "tip": tip, "n": int(len(X)), "reps": reps, "machine": machine(),
           "cpu_count": os.cpu_count(), "seconds_per_sample": {}}
    for b in BATCHES:
        sub.predict(X[:b], batch_size=b, verbose=0)
        runs = []
        for _ in range(reps):
            t = time.perf_counter(); sub.predict(X, batch_size=b, verbose=0)
            runs.append((time.perf_counter() - t) / len(X))
        rec["seconds_per_sample"][str(b)] = runs
        print(json.dumps({"net": net, "tip": tip, "batch": b, "median": float(np.median(runs))}), flush=True)
    f.write_text(json.dumps(rec, indent=1))
