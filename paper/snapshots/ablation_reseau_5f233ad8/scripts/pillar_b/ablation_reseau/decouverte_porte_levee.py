#!/usr/bin/env python3
"""Utilité du réseau, bras (A) « porte » : sur un NUL, la porte du réseau levée ET la surface choisie.

Copie de `scripts/pillar_b/f1_permute_force.py` (bras ii du nul permuté, publié) à TROIS différences :
(1) `surface` est passée à `discover` — avec « modes », PySR distille les modes bruts et le réseau
n'intervient plus du tout, ni comme porte ni comme surface ; (2) toutes les cibles du jeu sont
traitées, arrêtées ou non par la porte, pour que F1c compte ses deux cibles ; (3) un jeu = un appel,
et les témoins T2 (porte inchangée : `nn_cv_r2` au bit contre la source), T3 (sha256 des entrées
copiées) et T4 (chemins d'import) sont écrits dans `PORTE_LEVEE.json`.

⚠️ UNE CIBLE PAR DOSSIER. `write_candidates` nomme ses dossiers `cand_<i>` sans le paramètre, et
`f1_phase_c.sh` ne réinsère, par dossier, que le DERNIER `NNPYSR_<P>.json` qu'il y trouve : deux cibles
dans un même jeu, porte levée, laisseraient celles de CL sans verdict, en silence. `--cible` restreint
donc l'appel à un paramètre, et le lanceur donne à chaque cible de F1c sa propre racine.

Pré-enregistré dans docs/pillar_b_measurements/PREENREGISTREMENT_utilite_reseau_2026-11-12.json.
Un résultat obtenu porte levée n'est PAS un résultat de la couche telle qu'elle tourne.

Usage : decouverte_porte_levee.py <jeu_source> <jeu_bras> <truth.json> [--surface modes] [--cible P] [--niterations 200]
Code de retour : 0 ; 27 si une entrée copiée diffère de sa source (T3) ; 2 si le jeu source n'a pas de cible.
clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pkdt
from pkdt.pillar_b.discovery import nn_pysr_covariates as nnp

A_COPIER = ("M3_ebe.json", "M3_ebe_patient.csv", "model_state.json", "PERMUTATION.json")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("bras", type=Path)
    ap.add_argument("truth", type=Path)
    ap.add_argument("--surface", default="modes", choices=list(nnp.SURFACES))
    ap.add_argument("--niterations", type=int, default=200)
    ap.add_argument("--cible", help="un seul paramètre (sinon toutes les cibles de la source)")
    a = ap.parse_args()
    motif = f"NNPYSR_CANDIDATES_{a.cible}.json" if a.cible else "NNPYSR_CANDIDATES_*.json"
    cibles = sorted(a.source.glob(motif))
    if not cibles:
        print(a.source.name, "aucune cible dans la source", flush=True)
        return 2
    a.bras.mkdir(parents=True, exist_ok=True)
    t3 = {}
    for x in A_COPIER:
        if (a.source / x).exists():
            shutil.copy2(a.source / x, a.bras / x)
            t3[x] = _sha(a.source / x) == _sha(a.bras / x)
    shutil.copytree(a.source / "checkpoints", a.bras / "checkpoints", dirs_exist_ok=True)
    if not all(t3.values()):
        print(a.source.name, "REFUS T3", t3, flush=True)
        return 27
    t4 = {"pkdt": pkdt.__file__, "module": nnp.__file__}
    print("T4", t4, flush=True)
    truth = json.loads(a.truth.read_text(encoding="utf-8"))
    table = nnp.load_ebe(a.bras / "M3_ebe_patient.csv", a.bras / "M3_ebe.json")
    rapport = {"clinical_use": False, "research_poc_only": True,
               "porte_levee": "réseau hors pli : min_cv_r2 = -inf, et rien d'autre",
               "surface": a.surface, "resultat_de_la_couche_telle_quelle": False,
               "T3_sha256_identiques": t3, "T4": t4, "cibles": {}}
    for f in cibles:
        param = f.stem.rsplit("_", 1)[1]
        if (a.bras / f.name).exists():
            print(a.bras.name, param, "déjà fait", flush=True)
            continue
        source = json.loads(f.read_text(encoding="utf-8"))
        res = nnp.discover(table, param, engine="pysr", pysr_niterations=a.niterations,
                           seed=truth.get("replicat", 0), min_cv_r2=float("-inf"), surface=a.surface)
        nnp.write_candidates(res, table, a.bras)
        n_c = sum(1 for c in res["candidates"] if "rejected" not in c)
        rapport["cibles"][param] = {
            "nn_cv_r2": res.get("nn_cv_r2"), "nn_cv_r2_source": source.get("nn_cv_r2"),
            "T2_porte_inchangee": res.get("nn_cv_r2") == source.get("nn_cv_r2"),
            "arret_source": source.get("stopped"), "arret": res.get("stopped"), "n_candidates": n_c}
        print(a.bras.name, param, "R2", res.get("nn_cv_r2"), "source", source.get("nn_cv_r2"),
              "arrêt", res.get("stopped"), "candidates", n_c, flush=True)
    p = a.bras / "PORTE_LEVEE.json"
    if p.exists():
        ancien = json.loads(p.read_text(encoding="utf-8"))
        rapport["cibles"] = {**ancien.get("cibles", {}), **rapport["cibles"]}
    p.write_text(json.dumps(rapport, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
