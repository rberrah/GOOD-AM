#!/usr/bin/env python3
"""Témoin T2 d'un bras d'ablation : la porte du réseau n'a pas bougé.

Pour chaque `NNPYSR_CANDIDATES_<P>.json` du bras, `nn_cv_r2` doit être égal AU BIT à celui du fichier
de même chemin relatif dans la campagne publiée ; un écart dit que la porte a bougé, et le réplicat se
publie comme non apparié (PREENREGISTREMENT_ablation_reseau_2026-11-11). `stopped` est compté à part :
porte levée, il diffère PAR CONSTRUCTION de la source.

Usage : temoin_t2_porte.py <racine_bras> <racine_publiee> [--sous-racines CL,V]
  --sous-racines : le bras range ses jeux sous <racine_bras>/<s>/ (F1c, une cible par racine) alors que
  la campagne publiée les range à plat.
clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bras", type=Path)
    ap.add_argument("publie", type=Path)
    ap.add_argument("--sous-racines", default="")
    a = ap.parse_args()
    racines = [a.bras / s for s in a.sous_racines.split(",")] if a.sous_racines else [a.bras]
    n, ecarts, absents = Counter(), [], []
    for rac in racines:
        for f in sorted(rac.glob("*/NNPYSR_CANDIDATES_*.json")):
            p = a.publie / f.relative_to(rac)
            if not p.exists():
                absents.append(str(f.relative_to(a.bras)))
                continue
            x, y = json.loads(f.read_text(encoding="utf-8")), json.loads(p.read_text(encoding="utf-8"))
            ok = x["nn_cv_r2"] == y["nn_cv_r2"]
            n["identique" if ok else "ECART"] += 1
            n["stopped_identique" if x.get("stopped") == y.get("stopped") else "stopped_different"] += 1
            if not ok:
                ecarts.append({"fichier": str(f.relative_to(a.bras)), "bras": x["nn_cv_r2"], "publie": y["nn_cv_r2"]})
    print(json.dumps({"comptes": dict(n), "ecarts": ecarts, "sans_pendant_publie": absents}, ensure_ascii=False))
    return 0 if not ecarts else 1


if __name__ == "__main__":
    raise SystemExit(main())
