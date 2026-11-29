#!/usr/bin/env python3
"""Table 1 (public rows): the regenerated campaign arms against the frozen campaign's own outputs.

    python paper/checks/check_table1.py <campaign out root, one dir per arm>

Tolerances (declared before any rerun):
- structure, number of structures visited, retained covariate effects (names): EXACT;
- BIC: |difference| <= 1.0 point (the campaign ran with wall-clock budgets, so a cut candidate can
  change between runs; 1 point is ten times below the engine's decision tolerance BIC_TIE_TOL = 10);
- wall time: reported, never compared.
The published Table 1 cell text is printed next to each arm. Private rows (Woillard, AADAPT) are
not reproducible and are not checked.
"""
import sys
from pathlib import Path
from _common import PUB, Report, close, load

root = Path(sys.argv[1])
pub = load(PUB / "campaign_v168_public_arms.json")["arms"]
tab = load(PUB / "tables_published.json")["blocks"]
cells = {r[0]: r for b in ("Table 1A APOD", "Table 1B public and clinical") for r in tab[b]["rows"]}
names = {"apod_drug_%02d" % i: "drug_%02d" % i for i in range(1, 11)}
names.update({"monolix_theophylline_demo": "Theophylline", "monolix_warfarin": "Warfarin",
              "monolix_tobramycin": "Tobramycin"})
rep = Report("table1", {"structure": "exact", "visited": "exact", "covariates": "exact", "bic": 1.0})
for arm, row in names.items():
    st = root / arm / "model_state.json"
    if not st.is_file():
        continue
    s = load(st)
    p = pub[arm]
    print(f"{arm}: published cell {cells.get(row)}")
    rep.add(f"{arm} structure", p["structure"], s.get("structure"), p["structure"] == s.get("structure"))
    nv = len(s.get("structural_candidates") or [])
    rep.add(f"{arm} visited", p["n_structures_visited"], nv, p["n_structures_visited"] == nv)
    pc = sorted(f"{c['covariate']}->{c['parameter']}" for c in p["covariates"])
    rc = sorted(f"{c['covariate']}->{c['parameter']}" for c in s.get("covariates") or [])
    rep.add(f"{arm} covariates", pc, rc, pc == rc)
    rep.add(f"{arm} BIC", p["bic"], s.get("bic"), close(p["bic"], s.get("bic"), 1.0))
rep.finish(root)
