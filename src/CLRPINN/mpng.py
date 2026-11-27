"""Convert an MPNG gas case (``mgc`` struct in a MATLAB ``.m`` file) into the repository's workbook.

The workbook has the sheets and columns of ``ng_case8.xlsx`` (``node.info``, ``node.dem``,
``node.demcost``, ``node.deminitial``, ``well``, ``pipe``, ``comp``, ``sto``) plus ``bases`` with
MPNG's ``pbase`` and ``fbase``. Demand matrices with fewer than six class columns are padded with
zeros in the order Res, Ind, Com, NGV, Ref, Pet; ``node.deminitial`` is all zeros, as in
``ng_case8.xlsx``. Storage columns follow MPNG's order under the workbook's names.

Usage::

    python -m CLRPINN.mpng CASE.m [--out-dirs DIR ...]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ("Res", "Ind", "Com", "NGV", "Ref", "Pet")
COLUMNS = {
    "node.info": ["node_id", "type", "p", "Pmax", "Pmin", "pi_+", "pi_-", "al_pi_+", "al_pi_-", "gd", "#gd"],
    "well": ["node", "I", "pw", "Imax", "Imin", "status", "Cg"],
    "pipe": ["fnode", "tnode", "FG_O", "Kij", "D", "L", "Fg_max", "Fg_min", "C_O"],
    "comp": ["fnode", "tnode", "Type", "fgc", "pcc", "gcc", "ratio", "bc", "zc", "al", "be", "ga", "fmaxc", "costc"],
    "sto": ["node", "V", "V0", "Vmax", "V_max", "fs", "fs+", "fs-", "fsmax", "fsmin", "sta", "C_V", "C_S+", "C_S-"],
}


def _matrix(text: str, field: str) -> np.ndarray:
    m = re.search(rf"mgc\.{re.escape(field)}\s*=\s*([0-9.eE+-]+\s*\*\s*)?\[(.*?)\];", text, re.S)
    if m is None:
        raise ValueError(f"field mgc.{field} not found")
    scale = float(m.group(1).split("*")[0]) if m.group(1) else 1.0
    rows = []
    for line in m.group(2).splitlines():
        line = line.split("%", 1)[0].strip().rstrip(";").strip()
        if line:
            rows.append([float(v) for v in line.replace(",", " ").split()])
    return np.asarray(rows, float) * scale if rows else np.zeros((0, 0))


def _scalar(text: str, field: str) -> float:
    return float(re.search(rf"mgc\.{field}\s*=\s*([0-9.eE+-]+)", text).group(1))


def read_case(path: str | Path) -> dict[str, pd.DataFrame]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    sheets = {}
    for name, cols in COLUMNS.items():
        a = _matrix(text, name.replace("node.", "node."))
        sheets[name] = pd.DataFrame(a.reshape(-1, len(cols)) if a.size else np.zeros((0, len(cols))), columns=cols)
    if sheets["sto"].empty:
        sheets["sto"] = pd.DataFrame(np.zeros((1, len(COLUMNS["sto"]))), columns=COLUMNS["sto"])
        sheets["sto"]["node"] = 1
    n = len(sheets["node.info"])
    for name, prefix in (("node.dem", ""), ("node.demcost", "al_")):
        a = _matrix(text, name)
        full = np.zeros((n, len(CLASSES)))
        full[:, :a.shape[1]] = a
        sheets[name] = pd.DataFrame(full, columns=[prefix + c for c in CLASSES])
    sheets["node.deminitial"] = pd.DataFrame(np.zeros((n, len(CLASSES))), columns=list(CLASSES))
    sheets["bases"] = pd.DataFrame({"pbase": [_scalar(text, "pbase")], "fbase": [_scalar(text, "fbase")]})
    for name, cols in (("node.info", ["node_id", "type"]), ("well", ["node"]), ("pipe", ["fnode", "tnode"]),
                       ("comp", ["fnode", "tnode", "Type"]), ("sto", ["node"])):
        sheets[name][cols] = sheets[name][cols].astype(int)
    return sheets


def write_workbook(sheets: dict[str, pd.DataFrame], out: str | Path) -> None:
    order = ["node.info", "node.dem", "node.demcost", "node.deminitial", "well", "pipe", "comp", "sto", "bases"]
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        for name in order:
            sheets[name].to_excel(w, sheet_name=name, index=False)


def main(argv=None) -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(prog="python -m CLRPINN.mpng", description=__doc__.split("\n")[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--out-dirs", nargs="+", type=Path,
                    default=[root / "CLRPINN" / "Data" / "Redes", root / "RPINN" / "Data" / "Redes"])
    a = ap.parse_args(argv)
    sheets = read_case(a.case)
    for d in a.out_dirs:
        write_workbook(sheets, d / f"{a.case.stem}.xlsx")
        print(d / f"{a.case.stem}.xlsx")


if __name__ == "__main__":
    main()
