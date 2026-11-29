#!/usr/bin/env python3
"""Le PLAFOND D'ORACLE de F1 : le BIC qu'atteindrait une découverte parfaite.

CE QU'IL SERT À LIRE. Le critère F1 est « battre la meilleure forme FIXE de plus que
`BIC_TIE_TOL` ». Mais « elle l'a battue de Y points » ne dit pas si Y est proche du POSSIBLE :
mesuré sur les 60 références de la phase A, la forme fixe capture déjà 77 points sur F1a, 39 sur F1b
et seulement 15 sur F1bp. Le même Y vaut donc des choses très différentes selon le scénario.

L'oracle donne le dénominateur manquant. En passant le `z_vrai_par_sujet` du sidecar à la
réinsertion comme s'il était une candidate, on obtient le BIC d'une découverte EXACTE — et la
fraction (BIC_réf − BIC_z) / (BIC_réf − BIC_oracle) devient lisible : « la couche a parcouru X % du
chemin entre la forme fixe et le mieux possible ».

⚠️ `k_constants = 0`, ET C'EST LA DÉFINITION D'UN PLAFOND. La forme vraie est CONNUE : elle n'a
ajusté aucune constante sur ces données. Lui facturer des constantes la ferait descendre sous son
propre plafond, ce qui n'aurait pas de sens pour un oracle. (Une REDÉCOUVERTE de cette même forme,
elle, paie ses constantes — c'est ce qui rend la comparaison honnête, et c'est le point de F1a.)

⚠️ ET C'EST UN ORACLE, INDISPONIBLE À LA COUCHE PAR CONSTRUCTION. Il vient du fichier de vérité. Il
s'écrit comme un plafond d'interprétation, JAMAIS comme un concurrent : confondu avec une méthode,
il transformerait un plafond en défaite. La sortie de la réinsertion porte `oracle: true` et une
note qui le dit, pour qu'aucune lecture ne puisse s'y tromper.

⚠️ F1c N'EN A PAS, et ce n'est pas un oubli : il n'a aucun effet vrai, donc aucun `z` vrai. Un
oracle nul y serait un oracle sans objet.

⚠️ L'APPARIEMENT EST ASSERTÉ, PAS SUPPOSÉ. Le `z_vrai_par_sujet` est une LISTE, dans l'ordre où le
simulateur a tiré les sujets ; l'export des EBE porte des `subject_id`. Les apparier par POSITION
est exactement ce que la réinsertion refuse d'un fichier tiers — mais ici le simulateur écrit LES
DEUX, donc c'est un invariant interne. Un invariant interne s'ASSERTE : ce script refuse si les
`subject_id` ne sont pas exactement 1..N dans l'ordre.

Usage : python scripts/pillar_b/f1_oracle.py [--racine artifacts/pillar_b_f1] [--jeu F1b_r01] [--dry-run]
clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JULIA = Path("/scratch/berrap03/opt/julia-1.10.9/bin/julia")
PROJET = ROOT / "pillars" / "pillar_B_appjp" / "julia"


def preparer(jeu_dir: Path, sidecar: Path) -> tuple[Path, str] | None:
    """Écrit `oracle/` au format que lit la réinsertion. `None` si le scénario n'a pas de vérité."""
    v = json.loads(sidecar.read_text())
    cible = v.get("cible")
    if cible is None:
        return None                       # F1c : aucun effet vrai, donc aucun oracle
    z = v["z_vrai_par_sujet"]

    ebe = jeu_dir / "M3_ebe_patient.csv"
    if not ebe.exists():
        raise SystemExit(f"⛔ {jeu_dir.name} : export EBE absent — la phase A n'a pas fini")
    ids = [r["subject_id"] for r in csv.DictReader(open(ebe))]
    # L'invariant interne, ASSERTÉ : sans lui, l'appariement par position serait une supposition.
    attendu = [str(i) for i in range(1, len(ids) + 1)]
    if ids != attendu:
        raise SystemExit(
            f"⛔ {jeu_dir.name} : les `subject_id` de l'export ne sont pas 1..{len(ids)} dans "
            f"l'ordre (vus : {ids[:5]}…). Le `z_vrai_par_sujet` est une LISTE positionnelle, donc "
            f"l'apparier demanderait une jointure que ce fichier ne permet pas. Refus plutôt "
            f"qu'un oracle pose sur les mauvais sujets.")
    if len(z) != len(ids):
        raise SystemExit(f"⛔ {jeu_dir.name} : {len(z)} z vrais pour {len(ids)} sujets exportés")

    d = jeu_dir / "oracle"
    d.mkdir(exist_ok=True)
    with open(d / f"NNPYSR_Z_{cible}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "z_i"])
        for i, zi in zip(ids, z):
            w.writerow([i, f"{zi:.10g}"])
    (d / f"NNPYSR_{cible}.json").write_text(json.dumps({
        # k = 0 : la forme vraie est CONNUE et n'a rien ajuste sur ces donnees.
        "k_constants": 0, "link": "exp_linear",
        "expression": v["forme"],
        "oracle": True,
        "oracle_note": ("plafond d'interpretation : z issu du fichier de VERITE, indisponible a la "
                        "couche de decouverte par construction"),
        "scenario": v["scenario"], "constantes_de_la_verite": v["constantes"],
        "clinical_use": False, "research_poc_only": True,
    }, indent=2, ensure_ascii=True) + "\n")
    return d, cible


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--racine", default=str(ROOT / "artifacts" / "pillar_b_f1"))
    ap.add_argument("--jeux-dir", default=str(ROOT / "data" / "sim_f1"))
    ap.add_argument("--jeu", default=None, help="un seul jeu, p. ex. F1b_r01")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    racine, jeux = Path(a.racine), Path(a.jeux_dir)

    cibles = sorted(d for d in racine.glob("F[14]*_r*") if d.is_dir())
    if a.jeu:
        cibles = [d for d in cibles if d.name == a.jeu]
    fait = saute = sans = 0
    for jd in cibles:
        sc = jeux / f"{jd.name}_truth.json"
        if not sc.exists():
            print(f"⛔ {jd.name} : sidecar de vérité absent ({sc})")
            continue
        prep = preparer(jd, sc)
        if prep is None:
            sans += 1
            continue
        d, cible = prep
        verdict = d / f"NNPYSR_REINSERTION_{cible}.json"
        if verdict.exists():
            print(f"· {jd.name} ({cible}) : oracle déjà mesuré — sauté")
            saute += 1
            continue
        if a.dry_run:
            print(f"· {jd.name} ({cible}) : préparé, non ajusté (--dry-run)")
            continue
        r = subprocess.run(
            [str(JULIA), "-t", "2", f"--project={PROJET}",
             str(ROOT / "scripts" / "pillar_b" / "reinsert_discovered.jl"), str(jd), cible, str(d)],
            capture_output=True, text=True, cwd=ROOT)
        if verdict.exists():
            w = json.loads(verdict.read_text())
            print(f"· {jd.name} ({cible}) : oracle BIC {w['bic_avec']:.2f} "
                  f"(sans {w['bic_sans']:.2f}, ΔBIC {w['delta_bic']:+.2f}) · oracle={w.get('oracle')}")
            fait += 1
        else:
            derniere = [x for x in (r.stdout + r.stderr).splitlines() if x.strip()][-3:]
            print(f"⛔ {jd.name} ({cible}) : aucun verdict écrit\n   " + "\n   ".join(derniere))
    print(f"\noracle : {fait} mesuré(s), {saute} sauté(s), {sans} sans vérité (F1c)")


if __name__ == "__main__":
    main()
