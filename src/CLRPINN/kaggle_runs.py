"""One CL-RPINN run on a remote worker: train, predict and apply the shared feasibility check.

A remote job calls ``run_isolated``. It runs the commands below under Python 3.11 with the pinned
packages of the original runs (``RPINN.kaggle_units.PINS``) and writes ``summary.json`` beside
the products of ``CLRPINN.poc_runs``. Under the remote runner it also writes ``shard.json``, the evidence
stamp a rehearsal needs. The job fails when the training or the check fails.

Usage::

    python -m CLRPINN.poc_runs --out DIR ...
    python -m CLRPINN.kaggle_runs --out DIR [--net 48] [--tip M] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from RPINN.kaggle_units import machine, pinned_python


def write_stamp(summary: dict) -> Path | None:
    """Write ``shard.json`` in the working directory, only under the remote runner (``FORGE_RUN_MODE``)."""
    mode = os.environ.get("FORGE_RUN_MODE")
    if not mode:
        return None
    repo = Path(__file__).resolve().parents[2]
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    host = machine()
    stamp = {"mode": mode, "evidence": {"commit": head.stdout.strip()},
             "environment": {"device": {"kind": "cpu", "name": host["cpu"] or host["platform"]},
                             "cores": host["cores"], "platform": host["platform"]},
             "summary": summary}
    path = Path("shard.json").resolve()
    path.write_text(json.dumps(stamp, indent=1))
    return path


def run_isolated(out: str = "out", net: str = "48", tip: str = "M", seed: int = 0, reg: float = 1e-4,
                 epochs: int = 600, samples: int | None = None, test_samples: int | None = None) -> dict:
    """Train one run and check its predictions, each in its own process of the pinned environment."""
    python, env = pinned_python()
    target = Path(out).resolve()
    which = ["--out", str(target), "--net", net, "--tip", tip, "--seed", str(seed)]
    train = [python, "-m", "CLRPINN.poc_runs", *which, "--epochs", str(epochs), "--reg", str(reg)]
    if samples is not None:
        train += ["--samples", str(samples)]
    if test_samples is not None:
        train += ["--test-samples", str(test_samples)]
    subprocess.run(train, env=env, check=True)
    subprocess.run([python, "-m", "CLRPINN.kaggle_runs", *which], env=env, check=True)
    res = json.loads((target / "summary.json").read_text())
    write_stamp(res)
    return res


def summarize(out: str | Path, net: str, tip: str, seed: int) -> dict:
    """Apply the shared check to the saved predictions and write ``summary.json``."""
    import numpy as np

    from CLRPINN import feasibility as fz
    from CLRPINN import poc_runs

    tag = f"{net}_seed{seed}"
    rec = json.loads((Path(out) / tip / f"record_{tag}.json").read_text())
    pred = np.load(Path(out) / tip / f"pred_{tag}.npz")
    check = fz.check(str(poc_runs.net_path(net)), pred["X"], pred["F"], pred["P"])
    res = {key: rec[key] for key in ("net", "tip", "seed", "reg", "epochs", "train_seconds")}
    res |= {"solved": int(check["solved"].sum()), "samples": len(pred["X"]),
            "worst": {family: float(np.max(check[family])) for family in fz.FAMILIES}}
    (Path(out) / "summary.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m CLRPINN.kaggle_runs", description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--net", default="48")
    ap.add_argument("--tip", default="M")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    print(json.dumps(summarize(a.out, a.net, a.tip, a.seed)), flush=True)


if __name__ == "__main__":
    main()
