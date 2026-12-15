#!/usr/bin/env python3
"""End-to-end smoke test: the demo dataset through the SAME code path as the interface.

    .venv/bin/python scripts/smoke_test.py [--preset quick|article] [--resume RUN_DIR] [--via-ui]

With --via-ui the interface itself is driven (Streamlit AppTest): 'Try the demo', the preset, then
'Start the run'. Without it, the script calls the same goodam_core functions the buttons call.

validate -> prepare -> write_run -> launch (detached runner) -> wait for status.json. On a SLURM
cluster set GOODAM_LAUNCH_PREFIX (e.g. "srun --partition=cpu --cpus-per-task=4 --time=4:00:00")
so the run happens on a compute node. Exit code 0 only if the chain finished, wrote its manifest
and no model bridge fell back. Research use only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import goodam_core as gc  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--preset", default="quick", choices=sorted(gc.PRESETS))
ap.add_argument("--resume", default="", help="an existing run directory to resume")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--dataset", default="", help="a CSV other than the demo dataset")
ap.add_argument("--covariates", default="",
                help="with --dataset: COLUMN:kind:unit:meaning[:reference], separated by ';'")
ap.add_argument("--name", default="smoke", help="prefix of the run directory")
ap.add_argument("--via-ui", action="store_true",
                help="drive the interface itself (Streamlit AppTest): click 'Try the demo', then 'Start the run'")
a = ap.parse_args()

problems = gc.preflight()
if problems:
    print("PREFLIGHT REFUSED:\n  " + "\n  ".join(problems))
    sys.exit(2)

if a.via_ui:
    from streamlit.testing.v1 import AppTest
    before = {d.name for d in gc.runs_dir().iterdir()}
    at = AppTest.from_file(str(Path(gc.REPO) / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    [b for b in at.button if b.label == "Try the demo"][0].click()
    at.run()
    preset = [r for r in at.radio if r.label.startswith("How thorough")][0]
    preset.set_value(a.preset)
    at.run()
    [b for b in at.button if b.label == "Start the run"][0].click()
    at.run()
    errs = [e.value for e in at.exception] + [e.value for e in at.error]
    if errs:
        print("UI REFUSED:", errs)
        sys.exit(4)
    new = sorted({d.name for d in gc.runs_dir().iterdir()} - before)
    assert len(new) == 1, new
    run = gc.runs_dir() / new[0]
    print("run dir (started by the interface):", run)
    print("command:", " ".join(json.loads((run / "run_config.json").read_text())["command"]))
elif a.resume:
    run = Path(a.resume).resolve()
    print(f"resuming {run}")
else:
    df = pd.read_csv(a.dataset or gc.DEMO_CSV)
    roles = gc.guess_roles(df.columns)
    covs = ([gc.CovariateSpec(*c.split(":")) for c in a.covariates.split(";") if c] if a.dataset
            else gc.demo_covariates())
    chk = gc.validate(df, roles, covs)
    print("validation:", json.dumps(chk.summary), "| errors:", chk.errors, "| warnings:", chk.warnings)
    if chk.errors:
        sys.exit(3)
    data, passed, notes = gc.prepare(df, roles, covs)
    opts = dict(gc.PRESETS[a.preset], preset=a.preset, seed=2026, dv_units="mg/L", dose_unit="mg",
                route="oral", compound="", threads=a.threads)
    run = gc.new_run_dir(f"{a.name}_{a.preset}")
    mapping = {"roles": roles, "covariates": [c.__dict__ for c in covs], "passed": passed, "notes": notes}
    cfg = gc.write_run(run, data, opts, mapping)
    print("run dir:", run)
    print("command:", " ".join(cfg["command"]))
    print("env:", cfg["env"], "| launch prefix:", cfg["launch_prefix"])

t0 = time.time()
if not a.via_ui:
    gc.launch(run)
last = ""
while True:
    time.sleep(30)
    st = gc.run_status(run)
    msg = f"{st.get('state')} · stages done: {','.join(st['stages_done']) or '-'}"
    if msg != last:
        print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)
        last = msg
    if st.get("state") in ("finished", "failed", "stopped"):
        break
print(json.dumps({k: st.get(k) for k in ("state", "exit_code", "wall_s", "host", "post_checks")}, indent=1))
ok = st.get("state") == "finished" and st["post_checks"]["manifest_written"] and not st["post_checks"]["fallback_used"]
print("SMOKE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
