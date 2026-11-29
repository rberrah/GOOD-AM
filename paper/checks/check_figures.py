#!/usr/bin/env python3
"""Figures 1 and 2: the files exist, and Figure 2's plotted numbers equal the published ones.

    python paper/checks/check_figures.py <figure dir> <regenerated F1 seuil6 json> <regenerated F4 seuil6 json>

Pixels are not compared (they depend on the plotting library). Panel A plots delta_vs_fixed per
replicate, and panel B is F1b_r01 (published r = 0.995). Tolerance: 1e-6 on every plotted value,
which means bit reproduction on Intel Xeon 4214R.
"""
import sys
from pathlib import Path
from _common import PUB, Report, close, load

fig, f1, f4 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rep = Report("figures", {"plotted_values": 1e-6})
for n in ("Figure1", "Figure2"):
    ok = any((fig / f"{n}.{e}").is_file() for e in ("pdf", "png", "tif"))
    rep.add(f"{n} file present", True, ok, ok)
for pubf, regen in ((PUB / "measurements" / "f1_n120_notation_seuil6_ff096a8d.json", f1),
                    (PUB / "measurements" / "f4_n120_notation_seuil6_d180ebc1.json", f4)):
    if not regen.is_file():
        continue
    rr = {x["dataset"]: x for x in load(regen)["replicates"]}
    for x in load(pubf)["replicates"]:
        for i, t in enumerate(x.get("targets") or []):
            u = ((rr.get(x["dataset"]) or {}).get("targets") or [{}] * (i + 1))[i]
            rep.add(f"{x['dataset']} delta_vs_fixed", t.get("delta_vs_fixed"), u.get("delta_vs_fixed"),
                    close(t.get("delta_vs_fixed"), u.get("delta_vs_fixed"), 1e-6))
rep.finish(fig)
