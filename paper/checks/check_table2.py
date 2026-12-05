#!/usr/bin/env python3
"""Table 2 (draft Table 2A) and Figure 2A: regenerated scoring of the discovery layer against the published scoring.

    python paper/checks/check_table2.py <F1|F4> <regenerated seuil6 json> [regenerated seuil10 json] [out dir]

Compared with the published notation files (paper/published/measurements/), which are the source of
Table 2, and with the published table cells.
Tolerances (declared): counts of successes and transfers EXACT; per replicate, nn_cv_r2, bic_z,
delta_vs_fixed and r with the true function within 1e-6 absolute. That is bit reproduction on the
article's CPU type (Intel Xeon 4214R); on another CPU, the network and PySR differ and this check is
EXPECTED to fail (paper/README.md, Architecture).
"""
import sys
from pathlib import Path
from _common import PUB, Report, close, load

fam, s6 = sys.argv[1], Path(sys.argv[2])
s10 = Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None
out = Path(sys.argv[4]) if len(sys.argv) > 4 else s6.parent
M = PUB / "measurements"
pub = {"F1": {"6": M / "f1_n120_notation_seuil6_ff096a8d.json", "10": M / "f1_n120_notation_seuil10_ff096a8d.json"},
       "F4": {"6": M / "f4_n120_notation_seuil6_d180ebc1.json", "10": None}}[fam]
rep = Report(f"table2_{fam}", {"counts": "exact", "per_replicate": 1e-6, "cpu": "Intel Xeon 4214R"})
for thr, regen in (("6", s6), ("10", s10)):
    if regen is None or pub[thr] is None or not Path(regen).is_file():
        continue
    P, R = load(pub[thr]), load(regen)
    for sc, ps in P["summary"].items():
        rs = R["summary"].get(sc, {})
        rep.add(f"seuil{thr} {sc} successes", ps.get("n_success"), rs.get("n_success"), ps.get("n_success") == rs.get("n_success"))
        if "transfer" in ps:
            a, b = ps["transfer"].get("n_success"), (rs.get("transfer") or {}).get("n_success")
            rep.add(f"seuil{thr} {sc} transfers", a, b, a == b)
    if thr == "6":
        rr = {x["dataset"]: x for x in R["replicates"]}
        for x in P["replicates"]:
            y = rr.get(x["dataset"])
            for i, t in enumerate(x.get("targets") or []):
                u = (y or {}).get("targets", [{}] * (i + 1))[i] if y else {}
                for k in ("nn_cv_r2", "bic_z", "delta_vs_fixed", "r_retenue_with_true_z"):
                    if k in t:
                        rep.add(f"{x['dataset']} {t.get('param')} {k}", t[k], u.get(k), close(t[k], u.get(k), 1e-6))
tab = {r[0].split(",")[0]: r for r in load(PUB / "tables_published.json")["blocks"]["Table 2A discovery at 120 subjects"]["rows"]}
for sc, row in tab.items():
    if sc.startswith(fam):
        print(f"  published Table 2 {sc}: re-insertion {row[2]} · transfer {row[3]} · median ΔBIC {row[4]} · r {row[5]}")
rep.finish(out)
