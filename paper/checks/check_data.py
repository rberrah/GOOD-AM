#!/usr/bin/env python3
"""Bit-for-bit check of regenerated simulated data sets against the SHA-256 of the files the article used.

    python paper/checks/check_data.py <dir holding sim_f1_n120/ sim_f4_n120/ sim_f1_iiv/>

Tolerance: none. Every file must have exactly the recorded SHA-256. Writes <dir>/CHECK_DATA.json and
exits 0 only if every file matches. Research use only (clinical_use=false).
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
exp = json.loads((HERE / "data" / "EXPECTED_SHA256.json").read_text())["simulated"]
root = Path(sys.argv[1])
res, bad = {}, 0
for d, spec in exp.items():
    rows = {}
    for name, want in spec["files"].items():
        p = root / d / name
        got = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "absent"
        rows[name] = "ok" if got == want else f"MISMATCH ({got[:12]} != {want[:12]})"
        bad += got != want
    extra = sorted(p.name for p in (root / d).glob("*") if p.name not in spec["files"]) if (root / d).is_dir() else []
    res[d] = {"what": spec["what"], "n_expected": len(spec["files"]),
              "n_ok": sum(v == "ok" for v in rows.values()), "extra_files": extra,
              "mismatches": {k: v for k, v in rows.items() if v != "ok"}}
    print(f"{d:12s} {res[d]['n_ok']}/{res[d]['n_expected']} identical" + (f", {len(extra)} extra" if extra else ""))
verdict = "PASS" if bad == 0 else "FAIL"
(root / "CHECK_DATA.json").write_text(json.dumps({"verdict": verdict, "sets": res, "tolerance": "bit for bit"}, indent=1))
print(f"CHECK_DATA {verdict}")
sys.exit(0 if bad == 0 else 1)
