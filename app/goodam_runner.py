#!/usr/bin/env python3
"""Run one GOOD AM chain (M0 -> M10) from a run directory prepared by the interface.

    python app/goodam_runner.py <run_dir>

Reads <run_dir>/run_config.json, runs the Julia engine with the recorded command, streams its
output to <run_dir>/run.log and keeps <run_dir>/status.json current, so the interface can follow
the run after a page refresh. Re-running the same command on the same directory RESUMES from the
last completed stage (the engine's --resume flag, always passed). Research use only.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def _write(p: Path, d: dict) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2))
    tmp.replace(p)


BRIDGES = (("XGB_structural_response.json", "proposer (M1)"),
           ("M2_policy_response.json", "repair policy (M2)"),
           ("ADJ_response.json", "adjudicator (M2)"))


def post_checks(out: Path) -> dict:
    """The engine falls back SILENTLY to a weaker method when a model bridge fails. Each bridge
    writes a `status` (and a `note`); read it instead of trusting the log.

    The adjudicator's file is written only when M2 calls it (`adjudicate_structure` in the
    engine's stages.jl), so its absence means "not called", not a fallback, unless run.log records
    that the call failed before the bridge could write it ("adjudicateur: appel échoué")."""
    res = {}
    for name, role in BRIDGES:
        p = out / name
        try:
            d = json.loads(p.read_text())
            res[role] = {"status": d.get("status"), "note": str(d.get("note", ""))[:300]}
        except Exception:
            res[role] = {"status": "absent", "note": f"{name} was not written"}
    if not (out / "ADJ_response.json").exists():
        try:
            failed = "adjudicateur: appel échoué" in (out.parent / "run.log").read_text(errors="replace")
        except OSError:
            failed = False
        res["adjudicator (M2)"] = {"status": "call failed (see run.log)" if failed else "not called", "note": ""}
    res["manifest_written"] = (out / "PIPE_V2_B_MODEL_MANIFEST.json").is_file()
    res["fallback_used"] = any(v.get("status") not in ("ok", "not called")
                               for v in res.values() if isinstance(v, dict))
    return res


def main() -> int:
    run_dir = Path(sys.argv[1]).resolve()
    cfg = json.loads((run_dir / "run_config.json").read_text())
    status_p = run_dir / "status.json"
    env = dict(os.environ)
    env.update(cfg.get("env", {}))
    t0 = time.time()
    try:
        prev = json.loads(status_p.read_text())
    except Exception:
        prev = {}
    st = {"launcher_pid": prev.get("launcher_pid"), "state": "running", "pid": os.getpid(),
          "host": socket.gethostname(), "started": t0}
    with open(run_dir / "run.log", "ab", buffering=0) as log:
        log.write(f"\n### GOOD AM run start {time.strftime('%Y-%m-%dT%H:%M:%S')} on {st['host']}\n"
                  f"### command: {' '.join(cfg['command'])}\n### env: {cfg.get('env')}\n".encode())
        child = subprocess.Popen(cfg["command"], cwd=cfg["cwd"], env=env, stdout=log,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        st["julia_pid"] = child.pid
        _write(status_p, st)

        def _stop(signum, _frame):
            st["stop_signal"] = signum
            child.terminate()
        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)
        rc = child.wait()
        dt = time.time() - t0
        log.write(f"### GOOD AM run end rc={rc} wall_s={dt:.0f}\n".encode())
    st.update(ended=time.time(), exit_code=rc, wall_s=round(dt, 1),
              post_checks=post_checks(run_dir / "out"))
    st["state"] = ("stopped" if "stop_signal" in st else "finished" if rc == 0 else "failed")
    _write(status_p, st)
    return rc


if __name__ == "__main__":
    sys.exit(main())
