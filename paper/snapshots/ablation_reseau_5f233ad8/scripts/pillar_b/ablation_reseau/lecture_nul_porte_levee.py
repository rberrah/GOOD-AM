#!/usr/bin/env python3
"""Lecture d'un nul porte levée : par scénario, combien de réplicats retiennent une forme.

Une forme est un faux positif si sa réinsertion valide (`base_utilisable` sans repli) passe sous le
modèle sans forme de plus de 6 points (`delta_bic` = `bic_avec` − `bic_sans`, constantes facturées à
log(sujets)), le critère écrit avant le nul permuté (PREENREGISTREMENT_nul_covariables_permutees_2026-11-05).
Un réplicat vaut sa MEILLEURE cible (F1c en a deux). Le taux se publie avec son intervalle exact de
Clopper-Pearson à 95 %, sur les 20 réplicats du scénario.

Témoin : sur `artifacts/pillar_b_f1_n120_permute_ff096a8d_porte_levee`, ce lecteur rend la notation
publiée (`nul_permute_n120_ff096a8d.json`) : 19 réplicats réinsérés par scénario, 0 sous −6, minimum
−0,05 (F1a) et −2,71 (F1b), médianes 10,21 et 6,77.

Une cible par racine : F1c se lit sur `<racine>/CL:<racine>/V` (racines séparées par « : »), parce que
la réinsertion ne traite qu'un paramètre par dossier de candidate (voir decouverte_porte_levee.py).

Usage : lecture_nul_porte_levee.py <racine[:racine…]> <scénarios, ex. F1a,F1b> [--out x.json]
clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

SEUIL, SEUIL_ORIGINE, N_REPLICATS = 6.0, 10.0, 20


def clopper_pearson(x: int, n: int) -> list[float]:
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return [lo, hi]


def meilleure(d: Path) -> tuple[float | None, dict]:
    best, quoi = None, {}
    for f in sorted(d.glob("cand_*/NNPYSR_REINSERTION_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "repli" in str(r.get("base_utilisable", "")):
            continue
        if best is None or r["delta_bic"] < best:
            best = r["delta_bic"]
            quoi = {"cible": r.get("parameter"), "expression": r.get("expression"),
                    "k_constants": r.get("k_constants"), "beta_rse_pct": r.get("beta_rse_pct")}
    return best, quoi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("racine")
    ap.add_argument("scenarios")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = {"clinical_use": False, "research_poc_only": True, "racine": str(a.racine),
           "critere": f"meilleure réinsertion valide sous −{SEUIL:g} contre le modèle sans forme ; −{SEUIL_ORIGINE:g} en second",
           "scenarios": {}}
    for sc in a.scenarios.split(","):
        rows = []
        for r in range(1, N_REPLICATS + 1):
            v, quoi = None, {}
            for rac in a.racine.split(":"):
                d = Path(rac) / f"{sc}_r{r:02d}"
                w, q = meilleure(d) if d.exists() else (None, {})
                if w is not None and (v is None or w < v):
                    v, quoi = w, q
            rows.append({"replicat": f"{sc}_r{r:02d}", "delta_bic": v, **quoi})
        vals = [x["delta_bic"] for x in rows if x["delta_bic"] is not None]
        x6 = sum(1 for v in vals if v < -SEUIL)
        x10 = sum(1 for v in vals if v < -SEUIL_ORIGINE)
        out["scenarios"][sc] = {
            "reinseres": len(vals), "sous_moins_6": x6, "sous_moins_10": x10,
            "taux_moins_6_IC95": [x6 / N_REPLICATS, *clopper_pearson(x6, N_REPLICATS)],
            "minimum": round(min(vals), 2) if vals else None,
            "mediane": round(float(np.median(vals)), 2) if vals else None,
            "critere_au_plus_1_sur_20": x6 <= 1, "replicats": rows}
        print(sc, {k: v for k, v in out["scenarios"][sc].items() if k != "replicats"}, flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
