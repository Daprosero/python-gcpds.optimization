"""Shared feasibility check of the CL-RPINN experiments protocol (v01): one checker for every arm.

A sample is solved when, in per-unit values on the MPNG bases (pressure 500 psia, flow
100 MMSCFD), every node-balance residual, every Weymouth residual and every bound, pressure-window
and compression-ratio violation is at most the tolerance (1e-4, the IPOPT default
``constr_viol_tol``; 1e-6 as sensitivity). The solver status of IPOPT is never consulted here.

``F`` follows the column order of ``RPINN.model_real_data_.gen_w``: sources, pipes, compressors,
unsupplied gas per demand class (one block of one value per node, six classes), storage
injection and extraction. ``X`` holds one total demand per node; the unsupplied gas of a node,
summed over its classes, must lie in ``[0, X]``.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from RPINN.model_real_data_ import gen_w

P_BASE = 500.0
F_BASE = 100.0
TOL = 1e-4
FAMILIES = ("balance", "weymouth", "flow_bounds", "pressure", "ratio")


@lru_cache(maxsize=None)
def network(path: str) -> dict:
    x = pd.ExcelFile(path)
    sh = {s: pd.read_excel(x, sheet_name=s) for s in ("node.info", "node.demcost", "well", "pipe", "comp", "sto")}
    inf, dc, W, T, C, sto = (sh[s] for s in ("node.info", "node.demcost", "well", "pipe", "comp", "sto"))
    return {"w": gen_w(inf, W, T, C, dc, sto), "N": len(inf), "nW": len(W), "nT": len(T), "nC": len(C),
            "nU": dc.shape[1], "i": T["fnode"].values.astype(int) - 1, "j": T["tnode"].values.astype(int) - 1,
            "K": T["Kij"].values.astype(float), "ic": C["fnode"].values.astype(int) - 1,
            "jc": C["tnode"].values.astype(int) - 1, "beta": C["ratio"].values.astype(float),
            "w_lo": W["Imin"].values.astype(float), "w_hi": W["Imax"].values.astype(float),
            "t_lo": T["Fg_min"].values.astype(float), "t_hi": T["Fg_max"].values.astype(float),
            "c_hi": C["fmaxc"].values.astype(float),
            "p_lo": inf["Pmin"].values.astype(float), "p_hi": inf["Pmax"].values.astype(float)}


def _outside(v, lo, hi):
    return np.maximum(np.maximum(lo - v, v - hi), 0.0)


def violations(path: str, X, F, P) -> dict:
    """Per-sample maximum violation of each family (per unit), plus the relative balance residual."""
    n = network(str(path))
    X, F, P = (np.asarray(a, float) for a in (X, F, P))
    nW, nT, nC, N = n["nW"], n["nT"], n["nC"], n["N"]
    src, pipe, comp = F[:, :nW], F[:, nW:nW + nT], F[:, nW + nT:nW + nT + nC]
    uns = F[:, nW + nT + nC:nW + nT + nC + n["nU"] * N].reshape(len(F), n["nU"], N).sum(axis=1)

    bal = np.abs(F @ n["w"].T - X)
    pi2, pj2 = P[:, n["i"]] ** 2, P[:, n["j"]] ** 2
    wey = np.abs(pipe - np.sign(pi2 - pj2) * np.sqrt(n["K"] * np.abs(pi2 - pj2)))
    flows = np.concatenate([_outside(src, n["w_lo"], n["w_hi"]), _outside(pipe, n["t_lo"], n["t_hi"]),
                            _outside(comp, 0.0, n["c_hi"]), _outside(uns, 0.0, X)], axis=1)
    ratio = P[:, n["jc"]] / P[:, n["ic"]]
    return {"balance": bal.max(axis=1) / F_BASE,
            "balance_relative": bal.max(axis=1) / np.maximum(X.sum(axis=1), 1e-12),
            "weymouth": wey.max(axis=1) / F_BASE if nT else np.zeros(len(F)),
            "flow_bounds": flows.max(axis=1) / F_BASE,
            "pressure": _outside(P, n["p_lo"], n["p_hi"]).max(axis=1) / P_BASE,
            "ratio": _outside(ratio, 1.0, n["beta"]).max(axis=1) if nC else np.zeros(len(F))}


def check(path: str, X, F, P, tol: float = TOL) -> dict:
    """``violations`` plus ``solved``: every family at most ``tol``. Non-finite values are unsolved."""
    v = violations(path, X, F, P)
    worst = np.stack([v[k] for k in FAMILIES], axis=1)
    v["solved"] = np.isfinite(worst).all(axis=1) & (np.nan_to_num(worst, nan=np.inf) <= tol).all(axis=1)
    return v
