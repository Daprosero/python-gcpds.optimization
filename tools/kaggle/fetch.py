import json, os, subprocess, sys, pathlib
ROOT = "/Users/diego/Proyectos/RPINN_V2"
CLI = f"{ROOT}/skills/kaggle-accounts/scripts/accounts_cli.py"; DRV = f"{ROOT}/skills/remote-execution/scripts/adapters/kaggle_driver.py"
plan, dest = json.load(open(sys.argv[1])), pathlib.Path(sys.argv[2])
for r in plan:
    tok = open(json.loads(subprocess.run(["python3", CLI, "materialize", "--worker", r["owner"], "--json"], capture_output=True, text=True).stdout)["tokenPath"]).read().strip()
    env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "KAGGLE_API_TOKEN": tok}
    d = dest / r["slug"]; d.mkdir(parents=True, exist_ok=True)
    out = subprocess.run([f"{ROOT}/.venv/bin/python", DRV, "fetch", f"{r['owner']}/{r['slug']}", str(d)], capture_output=True, text=True, env=env).stdout
    chk = d / "out" / "check.txt"
    print(r["slug"], chk.read_text().strip()[-700:] if chk.exists() else out[:200], flush=True)
