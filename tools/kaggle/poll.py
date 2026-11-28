import json, os, subprocess, sys, time, collections
ROOT = "/Users/diego/Proyectos/RPINN_V2"
CLI = f"{ROOT}/skills/kaggle-accounts/scripts/accounts_cli.py"
DRV = f"{ROOT}/skills/remote-execution/scripts/adapters/kaggle_driver.py"
plan = json.load(open(sys.argv[1])); once = len(sys.argv) > 2
tok = {}
while True:
    c = collections.Counter(); bad = []
    for r in plan:
        o = r["owner"]
        if o not in tok:
            tok[o] = open(json.loads(subprocess.run(["python3", CLI, "materialize", "--worker", o, "--json"], capture_output=True, text=True).stdout)["tokenPath"]).read().strip()
        env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "KAGGLE_API_TOKEN": tok[o]}
        try:
            st = json.loads(subprocess.run([f"{ROOT}/.venv/bin/python", DRV, "poll", f"{o}/{r['slug']}"], capture_output=True, text=True, env=env, timeout=60).stdout).get("status", "?")
        except Exception:
            st = "POLL_FAILED"
        c[st] += 1
        if st in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"): bad.append(r["slug"])
        time.sleep(1.5)
    print(time.strftime("%H:%M"), dict(c), "bad:", bad, flush=True)
    if once or sum(c[k] for k in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED")) == len(plan): break
    time.sleep(600)
