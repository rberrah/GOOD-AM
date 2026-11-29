#!/usr/bin/env python3
"""Lecture du diagnostic (0) du comparateur apparié : chaque rejeu rend-il AU BIT la valeur publiée ?

  RA : REF_FIXED_V.json rejoué contre le publié — `bic` et le `bic`/`ofv` de chacun des `tous_les_essais`
  RB : chaque REF_<effets>.json de f3 rejoué contre celui de artifacts/pillar_b_f1_n120_paire_ff096a8d
  RC : NNPYSR_REINSERTION_V.json de cand_8 rejoué — bic_avec, bic_sans, ofv_avec, ofv_sans, beta

Égalité au bit = `==` sur les flottants lus du JSON. Pré-enregistré dans
PREENREGISTREMENT_paire_appariee_diag_2026-11-12.json.

Usage : diag_comparer.py [--out x.json]
clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

M = Path(__file__).resolve().parents[3]
NOM = "F1b_r01"
PUB = M / "artifacts/pillar_b_f1_n120_ff096a8d" / NOM
PAIRE = M / "artifacts/pillar_b_f1_n120_paire_ff096a8d" / NOM
D = M / "artifacts/pillar_b_f1_n120_diag_paire_ff096a8d"


def lit(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = {"clinical_use": False, "research_poc_only": True, "jeu": NOM}
    # RA
    p, r = lit(PUB / "REF_FIXED_V.json"), lit(D / "RA" / NOM / "REF_FIXED_V.json")
    if r is None:
        out["RA"] = {"statut": "absent"}
    else:
        ess = [{"effet": f"{x['covariate']}/{x['shape']}", "publie": x.get("bic"), "rejoue": y.get("bic"),
                "au_bit": x.get("bic") == y.get("bic") and x.get("ofv") == y.get("ofv")}
               for x, y in zip(p["tous_les_essais"], r["tous_les_essais"])]
        out["RA"] = {"bic_publie": p["bic"], "bic_rejoue": r["bic"], "meilleur_au_bit": p["bic"] == r["bic"],
                     "essais_au_bit": sum(e["au_bit"] for e in ess), "essais": len(ess), "detail": ess}
    # RB
    rows = []
    for f in sorted(PAIRE.glob("REF_*.json")):
        if f.name.startswith("REF_BIBLIOTHEQUE"):
            continue
        x, y = lit(f), lit(D / "RB" / NOM / f.name)
        rows.append({"fichier": f.name, "publie": x.get("bic"), "rejoue": None if y is None else y.get("bic"),
                     "au_bit": y is not None and x.get("bic") == y.get("bic") and x.get("ofv") == y.get("ofv")})
    out["RB"] = {"au_bit": sum(r["au_bit"] for r in rows), "fichiers": len(rows), "detail": rows}
    # RC
    x, y = lit(PUB / "cand_8" / "NNPYSR_REINSERTION_V.json"), lit(D / "RC" / NOM / "cand_8" / "NNPYSR_REINSERTION_V.json")
    champs = ("bic_avec", "bic_sans", "ofv_avec", "ofv_sans", "beta")
    out["RC"] = ({"statut": "absent"} if y is None else
                 {c: {"publie": x[c], "rejoue": y.get(c), "au_bit": x[c] == y.get(c)} for c in champs})
    # L'écart que le diagnostic doit expliquer : R1 (f3) contre REF_FIXED, sur la même forme
    r1 = lit(PAIRE / "REF_WT_linear.json")
    out["ecart_publie_R1_moins_REF_FIXED_WT_linear"] = r1["bic"] - p["bic"]
    print(json.dumps({k: (v if k not in ("RA", "RB") else {kk: vv for kk, vv in v.items() if kk != "detail"})
                      for k, v in out.items()}, ensure_ascii=False, indent=1))
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
