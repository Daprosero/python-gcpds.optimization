"""Proof of concept of CL-RPINN: one network, one scenario, one seed, on the v1 campaign's own samples.

The training and held-out demands are the ones ``RPINN.paper_runs.held_out_split`` draws for the
same network and scenario, so CL-RPINN, RPINN v1 and IPOPT are compared on identical samples. The
schedule matches the v1 campaign: 600 epochs, batch 256, validation split 0.2 and the learning rate
divided by ten at epochs 400, 500 and 580. The only loss is the normalised operating cost.

Usage::

    python -m CLRPINN.poc_runs --out DIR [--net 8] [--tip S] [--seed 0] [--epochs 600]

Writes under ``DIR/{tip}/``:

* ``model_{net}_seed{seed}.weights.h5``: trained weights.
* ``record_{net}_seed{seed}.json``: per-epoch losses and seconds, training seconds, versions.
* ``pred_{net}_seed{seed}.npz``: ``X`` (the first 320 held-out demands, the IPOPT samples), ``F``
  (flows), ``P`` (pressures), ``cost`` (normalised cost), ``balance`` (largest node residual per
  sample) and ``predict_seconds`` (one batch-1 prediction per sample, after one warm-up call).
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from CLRPINN import model as clr
from RPINN import model_real_data_ as real
from RPINN import paper_runs as pr


def net_path(net: str) -> Path:
    name = "ng_caseCol_18.xlsx" if net == "Col" else f"ng_case{net}.xlsx"
    return clr.DATA_DIR / "Redes" / name


def run_poc(out: str | Path, net: str = "8", tip: str = "S", seed: int = 0, epochs: int = pr.EPOCHS,
            n: int = pr.N_SAMPLES, test_samples: int = pr.IPOPT_SAMPLES, verbose: int = 2) -> dict:
    """Train CL-RPINN on one network and scenario and write weights, record and predictions."""
    out = Path(out) / tip
    out.mkdir(parents=True, exist_ok=True)
    X_train, X_test = pr.held_out_split(net, tip, n=n)
    X_test = X_test[:test_samples]
    path = str(net_path(net))
    model = clr.flow_model_v2(path, seed=pr._seed(seed, "clrpinn", net, tip))
    clock = pr._EpochClock()
    t0 = time.perf_counter()
    hist = model.fit(X_train, {"Cost": np.zeros((len(X_train), 1), "float32")}, epochs=epochs,
                     batch_size=pr.BATCH, validation_split=pr.VAL_SPLIT, verbose=verbose,
                     callbacks=[real.LearningRateReducer(list(pr.LR_EPOCHS)), clock])
    train_seconds = time.perf_counter() - t0
    tag = f"{net}_seed{seed}"
    model.save_weights(str(out / f"model_{tag}.weights.h5"))

    pred = model.predict(X_test, batch_size=pr.BATCH, verbose=0)
    model.predict(X_test[:1], verbose=0)  # warm-up for the batch-1 timing
    seconds = []
    for i in range(len(X_test)):
        t = time.perf_counter()
        model.predict(X_test[i:i + 1], verbose=0)
        seconds.append(time.perf_counter() - t)
    balance = clr.node_balance_residual(path, pred["F"], X_test)
    np.savez(out / f"pred_{tag}.npz", X=X_test, F=pred["F"], P=pred["P"], cost=pred["Cost"][:, 0],
             balance=balance, predict_seconds=np.asarray(seconds))

    rec = {
        "net": net, "tip": tip, "seed": seed, "n": n, "epochs": epochs, "train_samples": len(X_train),
        "test_samples": len(X_test), "train_seconds": train_seconds, "epoch_seconds": clock.seconds,
        "loss": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
        "balance_max": float(balance.max()), "predict_median_seconds": float(np.median(seconds)),
        "machine": {"python": platform.python_version(), "tensorflow": tf.__version__,
                    "processor": platform.processor() or platform.machine()},
    }
    (out / f"record_{tag}.json").write_text(json.dumps(rec))
    return rec


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m CLRPINN.poc_runs", description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--net", default="8", choices=pr.NETS)
    ap.add_argument("--tip", default="S", choices=pr.TIPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=pr.EPOCHS)
    ap.add_argument("--samples", type=int, default=pr.N_SAMPLES)
    ap.add_argument("--test-samples", type=int, default=pr.IPOPT_SAMPLES)
    a = ap.parse_args(argv)
    rec = run_poc(a.out, a.net, a.tip, a.seed, a.epochs, a.samples, a.test_samples)
    print(json.dumps({k: rec[k] for k in ("net", "tip", "seed", "epochs", "train_seconds", "balance_max",
                                          "predict_median_seconds")}), flush=True)


if __name__ == "__main__":
    main()
