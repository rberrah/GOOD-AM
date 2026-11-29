#!/usr/bin/env python3
"""Table 4 (public rows only): regenerated nlmixr2 FOCEi outputs against the published values.

    python paper/checks/check_table4.py <regenerated EQUIVALENCE_FOCEI json> [out dir]

Compared field by field with the published outputs of the same script (paper/published/focei/):
our OFV (this engine's column) and nlmixr2's -2LL at our parameters and after refitting.
Tolerance (declared): 0.05 point of -2LL. The Monolix column is not reproducible here (licensed software,
untracked projects) and the Woillard row uses private data: neither is checked.
"""
import sys
from pathlib import Path
from _common import PUB, Report, close, load

regen = Path(sys.argv[1]); out = Path(sys.argv[2]) if len(sys.argv) > 2 else regen.parent
R = load(regen)["cas"]
rep = Report("table4_public", {"m2ll": 0.05})
for f in sorted((PUB / "focei").glob("EQUIVALENCE_FOCEI_*.json")):
    for key, c in load(f)["cas"].items():
        if key not in R:
            continue
        r = R[key]
        rep.add(f"{key} our OFV", c.get("notre_ofv"), r.get("notre_ofv"), close(c.get("notre_ofv"), r.get("notre_ofv"), 0.05))
        a, b = (c.get("temoin") or {}).get("m2ll_a_nos_parametres"), (r.get("temoin") or {}).get("m2ll_a_nos_parametres")
        rep.add(f"{key} nlmixr2 -2LL at our parameters", a, b, close(a, b, 0.05))
        for d, v in (c.get("departs") or {}).items():
            if isinstance(v, dict) and "m2ll" in v:
                w = ((r.get("departs") or {}).get(d) or {}).get("m2ll")
                rep.add(f"{key} nlmixr2 -2LL refit from {d}", v["m2ll"], w, close(v["m2ll"], w, 0.05))
rep.finish(out)
