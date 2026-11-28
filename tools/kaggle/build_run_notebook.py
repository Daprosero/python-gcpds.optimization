"""Build one self-contained Kaggle CPU notebook that trains CL-RPINN and runs the shared check.

Usage: python tools/kaggle/build_run_notebook.py BUNDLE.tgz JOB_DIR OWNER SLUG NET TIP SEED EPOCHS COMMIT [EXTRA_ARG ...]

EXTRA_ARG values are passed unchanged to `python -m CLRPINN.poc_runs` (for example `--lr-epochs 67 83 97`).

BUNDLE.tgz is a `git archive` of src/ and the network workbooks; it travels base64 inside the
first cell, so no clone or upload is needed. The environment is Python 3.11 with the pinned
versions of the v1 campaign. Outputs land in /kaggle/working/out/{TIP}/ plus out/check.txt.
"""
import base64, json, sys

bundle, job, owner, slug, net, tip, seed, epochs, commit = sys.argv[1:10]
extra = sys.argv[10:]
b64 = base64.b64encode(open(bundle, "rb").read()).decode()
pins = ["tensorflow-cpu==2.15.0", "keras==2.15.0", "gekko==1.0.6", "numpy==1.26.4", "pandas==3.0.6",
        "scipy==1.17.1", "scikit-learn==1.9.1", "h5py==3.16.0", "cvxpy==1.7.5", "openpyxl==3.1.5",
        "xlsxwriter==3.3.4", "matplotlib==3.11.2", "seaborn==0.13.2", "ipython==9.19.1"]
check = ("import json, numpy as np; from CLRPINN import feasibility as fz, poc_runs as p; "
         f"d=np.load('/kaggle/working/out/{tip}/pred_{net}_seed{seed}.npz'); "
         f"c=fz.check(str(p.net_path('{net}')), d['X'], d['F'], d['P']); "
         f"r=json.load(open('/kaggle/working/out/{tip}/record_{net}_seed{seed}.json')); L=r['loss']['val_Cost_loss']; "
         "print('CHECK', json.dumps(dict(solved=int(c['solved'].sum()), samples=len(d['X']), "
         "worst={k: float(np.max(c[k])) for k in fz.FAMILIES}, val_cost=[L[0], L[len(L)//4], L[len(L)//2], L[-1]])))")
cells = [
    f'''# CL-RPINN: ng_case{net}, scenario {tip}, seed {seed}, {epochs} epochs {' '.join(extra)} (python-gcpds.optimization @ {commit})
import base64, io, tarfile, pathlib
CODE = pathlib.Path("/tmp/code"); CODE.mkdir(exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{b64}")), mode="r:gz").extractall(CODE)''',
    f'''import subprocess, sys
PINS = {pins!r}
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
subprocess.run([sys.executable, "-m", "uv", "venv", "--python", "3.11", "/tmp/py311"], check=True)
subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", "/tmp/py311/bin/python", *PINS], check=True)''',
    f'''import os, subprocess
env = dict(os.environ, PYTHONPATH="/tmp/code/src", TF_CPP_MIN_LOG_LEVEL="3")
os.makedirs("/kaggle/working/out", exist_ok=True)
with open("/kaggle/working/out/train.log", "w") as log:
    p = subprocess.Popen(["/tmp/py311/bin/python", "-m", "CLRPINN.poc_runs", "--out", "/kaggle/working/out",
                          "--net", "{net}", "--tip", "{tip}", "--seed", "{seed}", "--epochs", "{epochs}", *{extra!r}], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        log.write(line); log.flush()
        if line.startswith("{{") or "Error" in line or "Traceback" in line:
            print(line, end="", flush=True)
    assert p.wait() == 0, "run failed, see out/train.log"
chk = subprocess.run(["/tmp/py311/bin/python", "-c", {check!r}], env=env, capture_output=True, text=True)
print(chk.stdout[-1500:], chk.stderr[-1500:])
open("/kaggle/working/out/check.txt", "w").write(chk.stdout + chk.stderr)''',
]
nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                 "source": c.splitlines(keepends=True)} for c in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
open(f"{job}/runner.ipynb", "w").write(json.dumps(nb))
json.dump({"id": f"{owner}/{slug}", "title": slug, "code_file": "runner.ipynb", "language": "python",
           "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": True},
          open(f"{job}/kernel-metadata.json", "w"))
