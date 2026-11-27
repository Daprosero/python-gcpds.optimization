"""Demand samples of ng_case48 (MPNG), as the CL-RPINN experiments protocol (v01) declares them.

The v1 rule (uniform demand at every node up to a hand-tuned offset) does not transfer to this
network. Here each sample scales the nominal demand of the 22 demand nodes by one seeded factor
per node, then rescales the sample so that its total demand, relative to the total well capacity
(3,850), falls in the scenario band: S 50-80 %, M 80-100 %, D 100-130 % (D requires unsupplied
gas). The per-node factor is uniform in [0.5, 1.5] (an implementation choice the protocol leaves
open) and the band ratio is uniform inside its band. 20,000 samples per scenario, the v1 70/30
split rule, and the first 320 held-out samples are the evaluated ones.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from RPINN import paper_runs as pr

NET = "48"
BANDS = {"S": (0.5, 0.8), "M": (0.8, 1.0), "D": (1.0, 1.3)}
SPREAD = (0.5, 1.5)


def net_path() -> Path:
    return pr.real.DATA_DIR / "Redes" / "ng_case48.xlsx"


def nominal() -> tuple[np.ndarray, float]:
    path = net_path()
    return (pd.read_excel(path, sheet_name="node.dem").values.sum(axis=1).astype(float),
            float(pd.read_excel(path, sheet_name="well")["Imax"].sum()))


def scenario_demands(tip: str, n: int = pr.N_SAMPLES, seed: int = 0) -> np.ndarray:
    dem, cap = nominal()
    rng = np.random.default_rng(pr._seed(seed, "demand", NET, tip))
    u = rng.uniform(*SPREAD, (n, len(dem))) * dem
    ratio = rng.uniform(*BANDS[tip], n)
    return (u * (ratio * cap / u.sum(axis=1))[:, None]).astype("float32")


def held_out_split(tip: str, n: int = pr.N_SAMPLES, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    return pr.split_paper(scenario_demands(tip, n=n, seed=seed), seed=pr._seed(seed, NET, tip))


def write_split(out: str | Path, tip: str, n: int = pr.N_SAMPLES, seed: int = 0) -> np.ndarray:
    _, X_test = held_out_split(tip, n=n, seed=seed)
    d = Path(out) / tip / "split"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{NET}_test.npy", X_test)
    return X_test
