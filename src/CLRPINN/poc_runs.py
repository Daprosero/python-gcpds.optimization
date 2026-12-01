"""Proof of concept of CL-RPINN: one network, one scenario, one seed, on the v1 campaign's own samples.

The training and held-out demands are the ones ``RPINN.paper_runs.held_out_split`` draws for the
same network and scenario, so CL-RPINN, RPINN v1 and IPOPT are compared on identical samples. The
schedule matches the v1 campaign: 600 epochs, batch 256, validation split 0.2 and the learning rate
divided by ten at epochs 400, 500 and 580. The loss is the normalised operating
cost plus an L1/L2 regularization of the hidden layer weights (``--reg``, 1e-4 for both by default;
0 leaves the cost alone).

Usage::

    python -m CLRPINN.poc_runs --out DIR [--net 8] [--tip S] [--seed 0] [--epochs 600] [--reg 1e-4]

Writes under ``DIR/{tip}/``:

* ``model_{net}_seed{seed}.weights.h5``: trained weights.
* ``record_{net}_seed{seed}.json``: per-epoch losses and seconds, training seconds, versions.
* ``pred_{net}_seed{seed}.npz`` (float64 prediction, see ``predict_float64``): ``X`` (the first 320 held-out demands, the IPOPT samples), ``F``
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


def held_out_split(net: str, tip: str, n: int = pr.N_SAMPLES):
    """The v1 campaign samples for the v1 networks; the demand bands of ``CLRPINN.net48`` for ``"48"``."""
    if net == "48":
        from CLRPINN import net48
        return net48.held_out_split(tip, n=n)
    return pr.held_out_split(net, tip, n=n)


def run_poc(out: str | Path, net: str = "8", tip: str = "S", seed: int = 0, epochs: int = pr.EPOCHS,
            n: int = pr.N_SAMPLES, test_samples: int = pr.IPOPT_SAMPLES, verbose: int = 2,
            lr_epochs=pr.LR_EPOCHS, reg: float = 1e-4) -> dict:
    """Train CL-RPINN on one network and scenario and write weights, record and predictions.

    ``lr_epochs`` are the epochs at which the learning rate is divided by ten (the v1 schedule by
    default); a shorter run can compress the schedule to test its effect. ``reg`` is the L1 and the L2
    factor of the hidden layer weights; with 0 the loss is the cost alone.
    """
    out = Path(out) / tip
    out.mkdir(parents=True, exist_ok=True)
    X_train, X_test = held_out_split(net, tip, n=n)
    X_test = X_test[:test_samples]
    path = str(net_path(net))
    model = clr.flow_model_v2(path, a=reg, b=reg, c=reg, seed=pr._seed(seed, "clrpinn", net, tip))
    clock = pr._EpochClock()
    t0 = time.perf_counter()
    hist = model.fit(X_train, {"Cost": np.zeros((len(X_train), 1), "float32")}, epochs=epochs,
                     batch_size=pr.BATCH, validation_split=pr.VAL_SPLIT, verbose=verbose,
                     callbacks=[real.LearningRateReducer(list(lr_epochs)), clock])
    train_seconds = time.perf_counter() - t0
    tag = f"{net}_seed{seed}"
    model.save_weights(str(out / f"model_{tag}.weights.h5"))

    pred = predict_float64(out.parent, net, tip, seed, X_test)

    rec = {
        "net": net, "tip": tip, "seed": seed, "n": n, "epochs": epochs, "lr_epochs": list(lr_epochs), "reg": reg,
        "train_samples": len(X_train),
        "test_samples": len(X_test), "train_seconds": train_seconds, "epoch_seconds": clock.seconds,
        "loss": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
        "balance_max": pred["balance_max"], "predict_median_seconds": pred["predict_median_seconds"],
        "machine": {"python": platform.python_version(), "tensorflow": tf.__version__,
                    "processor": platform.processor() or platform.machine()},
    }
    (out / f"record_{tag}.json").write_text(json.dumps(rec))
    return rec


def predict_float64(out: str | Path, net: str, tip: str, seed: int, X_test=None) -> dict:
    """Rebuild the trained model in float64, predict the held-out samples and write ``pred_*.npz``.

    Training runs in float32; the prediction that the shared check reads runs in float64, because
    float32 pressures near 1200 psia round their squares by about 0.1 psia^2, which the square root
    of the Weymouth flow turns into a flow error of order 1e-3 per unit on pipes whose pressure drop
    is close to zero. The batch-1 times are measured on this float64 model.
    """
    out = Path(out) / tip
    if X_test is None:
        X_test = held_out_split(net, tip)[1][:pr.IPOPT_SAMPLES]
    X_test = np.asarray(X_test, "float64")
    path = str(net_path(net))
    tag = f"{net}_seed{seed}"
    previous = tf.keras.backend.floatx()
    tf.keras.backend.set_floatx("float64")
    try:
        model = clr.flow_model_v2(path, seed=pr._seed(seed, "clrpinn", net, tip))
        model.load_weights(str(out / f"model_{tag}.weights.h5"))
        pred = model.predict(X_test, batch_size=pr.BATCH, verbose=0)
        model.predict(X_test[:1], verbose=0)  # warm-up for the batch-1 timing
        seconds = []
        for i in range(len(X_test)):
            t = time.perf_counter()
            model.predict(X_test[i:i + 1], verbose=0)
            seconds.append(time.perf_counter() - t)
    finally:
        tf.keras.backend.set_floatx(previous)
    balance = clr.node_balance_residual(path, pred["F"], X_test)
    np.savez(out / f"pred_{tag}.npz", X=X_test, F=pred["F"], P=pred["P"], cost=pred["Cost"][:, 0],
             balance=balance, predict_seconds=np.asarray(seconds))
    return {"balance_max": float(balance.max()), "predict_median_seconds": float(np.median(seconds))}


def compare(out: str | Path, net: str = "8", tip: str = "S", seed: int = 0, tol: float = 1e-4) -> dict:
    """CL-RPINN against IPOPT and RPINN v1 on the same held-out samples, through the shared check.

    Solved shares (exact McNemar test on the discordant pairs, CL-RPINN against each arm), the
    per-family maximum and median violation, the Wilcoxon signed-rank test of the per-sample log10
    violation against v1 per family, the absolute relative cost gap to IPOPT on the samples both
    arms solve, and the median prediction and solve times.
    """
    from scipy.stats import binomtest, wilcoxon

    from CLRPINN import feasibility as fz
    from RPINN import paper_figures as pf

    d = np.load(Path(out) / tip / f"pred_{net}_seed{seed}.npz")
    path = str(net_path(net))
    ip, v1 = pf.ipopt(pf.RUN, tip, net), pf.rpinn(pf.RUN, tip, net, 1)
    if not (np.allclose(ip["X"], d["X"]) and np.allclose(v1["X"], d["X"])):
        raise ValueError("the three arms were not evaluated on the same samples")
    arms = {"CL-RPINN": (d["F"], d["P"]), "IPOPT": (ip["F"], ip["P"]), "v1": (v1["F"], v1["P"])}
    checks = {k: fz.check(path, d["X"], F, P, tol=tol) for k, (F, P) in arms.items()}
    cost = pf.network(net)["cost"]
    costs = {k: np.asarray(F, float) @ cost[:np.shape(F)[1]] for k, (F, _) in arms.items()}
    res = {"net": net, "tip": tip, "seed": seed, "tol": tol, "samples": len(d["X"]),
           "ipopt_status": {s: int((ip["status"] == s).sum()) for s in np.unique(ip["status"])}, "arms": {}}
    for k, c in checks.items():
        res["arms"][k] = {"solved": int(c["solved"].sum()),
                          "max": {f: float(np.nanmax(c[f])) for f in fz.FAMILIES + ("balance_relative",)},
                          "median": {f: float(np.nanmedian(c[f])) for f in fz.FAMILIES}}
    a = checks["CL-RPINN"]["solved"]
    for k in ("IPOPT", "v1"):
        b = checks[k]["solved"]
        n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
        p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        res[f"mcnemar_vs_{k}"] = {"clrpinn_only": n10, "other_only": n01, "p": float(p)}
    res["wilcoxon_vs_v1"] = {}
    for f in ("balance", "weymouth"):
        x = np.log10(np.maximum(checks["CL-RPINN"][f], 1e-16))
        y = np.log10(np.maximum(checks["v1"][f], 1e-16))
        res["wilcoxon_vs_v1"][f] = float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0
    both = a & checks["IPOPT"]["solved"]
    gap = np.abs(costs["CL-RPINN"][both] - costs["IPOPT"][both]) / np.abs(costs["IPOPT"][both])
    res["cost_gap_vs_ipopt"] = {"common_solved": int(both.sum()),
                                "median": float(np.median(gap)) if both.any() else None,
                                "max": float(gap.max()) if both.any() else None}
    res["seconds"] = {"clrpinn_predict_median": float(np.median(d["predict_seconds"])),
                      "ipopt_solve_median": float(np.median(ip["solve_seconds"])),
                      "ipopt_solve_median_ok": float(np.median(ip["solve_seconds"][ip["status"] == "ok"]))}
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m CLRPINN.poc_runs", description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--net", default="8", choices=pr.NETS + ("48",))
    ap.add_argument("--tip", default="S", choices=pr.TIPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=pr.EPOCHS)
    ap.add_argument("--samples", type=int, default=pr.N_SAMPLES)
    ap.add_argument("--test-samples", type=int, default=pr.IPOPT_SAMPLES)
    ap.add_argument("--lr-epochs", type=int, nargs="+", default=list(pr.LR_EPOCHS))
    ap.add_argument("--reg", type=float, default=1e-4, help="L1 and L2 factor of the hidden layer weights")
    a = ap.parse_args(argv)
    rec = run_poc(a.out, a.net, a.tip, a.seed, a.epochs, a.samples, a.test_samples, lr_epochs=a.lr_epochs,
                  reg=a.reg)
    print(json.dumps({k: rec[k] for k in ("net", "tip", "seed", "epochs", "train_seconds", "balance_max",
                                          "predict_median_seconds")}), flush=True)


if __name__ == "__main__":
    main()
