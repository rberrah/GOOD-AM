#!/usr/bin/env python3
"""Le résultat d'un bras de campagne, écrit DÈS QUE le bras le rend — et le verdict d'achèvement.

Le code de retour est le verdict : 0 si le bras est complet (chaîne à 0, les onze points de reprise,
un manifeste lisible), non nul sinon. Le sbatch s'en sert pour décider d'une resoumission, et le
job sort sur lui — un script qui finit par un écho rend 0 et `sacct` dirait COMPLETED d'un échec.

Ce fichier ne publie AUCUNE ligne de données : sur les bras patient (pccp, AADAPT) il ne lit que le
manifeste et les points de reprise, c'est-à-dire des paramètres de population et des comptes.

clinical_use=false · research_poc_only=true
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CHAMPS_MANIFESTE = (
    "bic_selected_model", "covariate_model_origin", "param_estimability",
    "concentration_units", "concentration_units_source", "dose_units", "dose_units_source",
    "residual_error_admissibility", "observations_excluded", "bootstrap_stability",
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    for champ in ("cle", "jeu", "sha256", "commit", "worktree", "dv-units", "dose-unit",
                  "iov", "job", "noeud"):
        ap.add_argument(f"--{champ}", default="")
    for champ in ("rc", "duree", "passe", "checkpoints-avant", "checkpoints-apres"):
        ap.add_argument(f"--{champ}", type=int, default=-1)
    a = ap.parse_args()

    pts = sorted(p.stem for p in (a.out / "checkpoints").glob("*.json"))
    man_p = a.out / "PIPE_V2_B_MODEL_MANIFEST.json"
    manifeste, lu = {}, False
    if man_p.exists():
        try:
            manifeste = json.loads(man_p.read_text())
            lu = True
        except Exception as exc:
            manifeste = {"_illisible": str(exc)}

    extrait = {k: manifeste.get(k, "<<absente>>") for k in CHAMPS_MANIFESTE} if lu else {}
    # ⚠️ LE CRITÈRE D'ACHÈVEMENT NE COMPTE PLUS LES POINTS DE REPRISE, ET C'EST UNE CORRECTION.
    # Il exigeait au moins ONZE points de reprise, nombre repris du commentaire de
    # `pillar_b_e2e_m0m10.sbatch`
    # (« onze attendus : M0..M6, puis M7..M10 avec leur suffixe de passe »). Ce nombre décrit la forme
    # d'un run de DÉCOUVERTE à deux passes de boucle ; un run de RÉPLICATION n'en fait qu'une et
    # écrit 10 points. Mesuré le 2026-10-27 sur `repl_apod_drug_01` : chaîne à 0, manifeste écrit,
    # M9 au vert, et mon critère le déclarait INACHEVÉ — donc le sbatch l'a resoumis pour rien.
    # Un nombre mesuré sur UNE forme de run n'est pas un invariant. Ce qui en est un : la chaîne
    # sort à 0, le manifeste est lisible, et le dernier étage a laissé son point de reprise.
    m10 = [x for x in pts if x.startswith("M10")]
    complet = a.rc == 0 and lu and bool(m10)
    res = {
        "clinical_use": False, "research_poc_only": True,
        "cle": a.cle, "jeu": a.jeu, "sha256_du_jeu": a.sha256,
        "commit_lu_dans_le_head_du_worktree": a.commit, "worktree": a.worktree,
        "dv_units": a.dv_units, "dose_unit": a.dose_unit, "iov": a.iov == "1",
        "job": a.job, "noeud": a.noeud, "passe": a.passe,
        "rc_chaine": a.rc, "duree_s": a.duree,
        "points_de_reprise": pts, "n_points_de_reprise": len(pts),
        "points_de_reprise_avant_cette_passe": a.checkpoints_avant,
        "manifeste_present": lu,
        "points_m10": m10,
        "extrait_du_manifeste": extrait,
        "complet": complet,
        "regle_de_validite_v1_6": (
            "Ce resultat vaut pour v1.6 si `git diff " + (a.commit or "<commit>") +
            "..v1.6 -- engines/saem_ude_julia/src pillars/pillar_B_appjp/julia/src` est VIDE ; "
            "sinon seulement si un controle apparie montre l'identite au bit sur ce jeu."),
    }
    (a.out / "RESULTAT.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"### RESULTAT.json : complet={complet} points={len(pts)} manifeste={lu} rc={a.rc}")
    for k, v in extrait.items():
        print(f"    {k:32s} = {v!r}")
    return 0 if complet else 1


if __name__ == "__main__":
    raise SystemExit(main())
