#!/usr/bin/env python3
"""Le préflight de la campagne : les trois modèles se CHARGENT, et pas seulement existent.

« Le fichier est là » et « le mécanisme marche » ne sont pas le même fait. Trois runs du 2026-10-26
ont tourné dans l'ordre du treillis (ablation 0,1562 contre 0,4313) derrière trois « PREFLIGHT ok »,
parce que le préflight vérifiait des fichiers lisibles et non un python capable de les charger.

Aucune clé n'est exigée dans le contenu : les trois modèles ont trois dispositions
(« models » + « feature_columns », « model » + « classes », « model » + « features » + « labels »),
et un préflight qui en exigerait une vérifierait un contrat qu'il invente. Il atteste ce qui échoue
EN PRATIQUE : joblib charge, et ce n'est pas vide.

clinical_use=false · research_poc_only=true
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

#   La clé de la liste des références qui déclare les empreintes attendues : UN seul endroit
#   (décision d'O, 2026-11-01), et la liste est déjà lue par le sbatch et épinglée dans le worktree.
CLE_EMPREINTES = "modeles_empreintes_attendues"


def sha256_de(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for bloc in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def main(argv: list[str]) -> int:
    # `--references <chemin>` est OPTIONNEL, et son absence est DITE plutôt que silencieuse : sans
    # elle le préflight atteste seulement que les modèles se chargent, comme avant le 2026-11-01.
    refs: Path | None = None
    reste: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--references" and i + 1 < len(argv):
            refs = Path(argv[i + 1])
            i += 2
            continue
        reste.append(argv[i])
        i += 1
    if len(reste) < 2:
        print("usage: campagne_preflight.py [--references <refs.json>] <racine> <modele> [<modele>...]",
              file=sys.stderr)
        return 2
    racine, modeles = Path(reste[0]), reste[1:]

    # ── L'EMPREINTE ATTENDUE, ET POURQUOI LE REFUS PLUTÔT QUE LA CONSIGNATION ──────────────────────
    # Le proposeur `.joblib` n'est pas suivi par git : deux arbres présentent le même chemin et deux
    # contenus possibles. Une campagne qui tourne en silence sur l'ANCIEN modèle après le tag
    # publierait des chiffres attribués au NOUVEAU — c'est la forme exacte du défaut que ce fichier
    # existe pour fermer (trois runs du 2026-10-26 au vert dans l'ordre du treillis).
    # ⚠️ ET UNE GARDE INERTE EST REFUSÉE AUSSI : si la liste est fournie mais ne déclare AUCUNE
    # empreinte, le préflight sort en erreur au lieu de passer au vert sur zéro vérification. Une
    # portée nulle qui s'annonce « ok » est pire que pas de garde, parce qu'elle rassure.
    attendues: dict[str, str] = {}
    if refs is not None:
        try:
            attendues = dict(json.loads(refs.read_text(encoding="utf-8")).get(CLE_EMPREINTES) or {})
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"PREFLIGHT REFUSE : liste des references illisible -> {refs} ({exc})")
            return 15
        if not attendues:
            print(f"PREFLIGHT REFUSE : {refs} ne declare aucune empreinte sous « {CLE_EMPREINTES} » — "
                  "une garde inerte ne doit pas passer au vert")
            return 15
    try:
        import joblib
        import pandas  # noqa: F401  (les ponts l'importent)
        import xgboost
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        print(f"PREFLIGHT REFUSE : {exc} dans {sys.executable}")
        return 11
    verifies = 0
    for m in modeles:
        p = racine / m
        try:
            b = joblib.load(p)
        except Exception as exc:
            print(f"PREFLIGHT REFUSE : {m} illisible par joblib -> {exc}")
            return 12
        if not isinstance(b, dict) or not b:
            print(f"PREFLIGHT REFUSE : {m} chargé mais vide ou non-dict -> {type(b).__name__}")
            return 13
        # L'empreinte, APRÈS le chargement : un fichier qui ne charge pas est un défaut plus grave
        # qu'un fichier qui charge et n'est pas celui qu'on attendait, donc il se dit d'abord.
        att = attendues.get(m)
        if att:
            lu = sha256_de(p)
            if lu != att:
                print(f"PREFLIGHT REFUSE : {m} n'est pas le modèle attendu")
                print(f"                   attendu  {att}")
                print(f"                   lu       {lu}")
                return 14
            verifies += 1
            print(f"PREFLIGHT ok      : {m} ({p.stat().st_size} octets, empreinte {lu[:16]}… conforme)")
        else:
            print(f"PREFLIGHT ok      : {m} ({p.stat().st_size} octets, AUCUNE empreinte déclarée)")
    # ⚠️ LA PORTÉE SE PUBLIE À CÔTÉ DU VERT. « PREFLIGHT ok » sur zéro empreinte vérifiée et sur
    # trois ne sont pas le même fait, et seul le compte les distingue.
    print(f"PREFLIGHT ok      : {sys.executable} charge {len(modeles)} modele(s) "
          f"(xgboost {xgboost.__version__}) — empreintes verifiees : {verifies}/{len(modeles)}"
          + ("" if refs is not None else " (aucune liste de references fournie)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
