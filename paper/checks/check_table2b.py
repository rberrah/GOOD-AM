#!/usr/bin/env python3
"""Supplementary Section S4.10 (draft Table 2B): regenerated ablation (raw modes, ridge) and matched-reference results against the published ones.

    python paper/checks/check_table2b.py <ablation|matched> <regenerated results json> [out dir]

The regenerated json is the output of the same reader that produced the published one
(ablation_reseau/lecture_ablation.py or lecture_paire_appariee.py, snapshot ablation_reseau_5f233ad8).
Tolerance (declared): every count EXACT (successes per arm, discordant pairs, transfers); p-values
within 1e-9. Bit reproduction is expected on Intel Xeon 4214R only.
"""
import sys
from pathlib import Path
from _common import PUB, Report, close, load

kind, regen = sys.argv[1], Path(sys.argv[2])
out = Path(sys.argv[3]) if len(sys.argv) > 3 else regen.parent
M = PUB / "measurements"
P = load(M / ("ablation_reseau_resultats_2026-11-11.json" if kind == "ablation" else "paire_appariee_resultats_2026-11-12.json"))
R = load(regen)
rep = Report(f"table2b_{kind}", {"counts": "exact", "p_values": 1e-9})


def walk(a, b, path):
    if isinstance(a, dict):
        for k, v in a.items():
            walk(v, (b or {}).get(k) if isinstance(b, dict) else None, f"{path}.{k}")
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        tol = 1e-9 if isinstance(a, float) else 0
        rep.add(path, a, b, close(a, b, tol))


walk(P["resultats"] if kind == "ablation" else P["scenarios"], R.get("resultats") if kind == "ablation" else R.get("scenarios"),
     kind)
rep.finish(out)
