#!/usr/bin/env python3
"""Un bras de la campagne v1.6, lu dans la liste des références et rendu au shell.

Le sbatch ne porte PAS la table des bras : il la lit ici, dans le même fichier qui sert de liste
des références publiées. Un seul endroit à tenir, et la liste devient porteuse — si la campagne
tourne, c'est qu'elle est celle qui a servi.

`--shell` rend des affectations prêtes pour `eval`, chaque valeur passée par shlex.quote : un chemin
ou une unité qui porterait une espace ne doit pas se découper en deux arguments.

clinical_use=false · research_poc_only=true
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path


def masque_iiv(b: dict) -> str:
    """Le masque d'IIV PUBLIÉ d'un bras, en NOS noms de paramètres, ou "" s'il n'est pas établi.

    `etabli` est lu EXPLICITEMENT, et pas déduit de la présence du bloc : un bras dont la source ne
    dit rien porte `etabli: false` SANS `masque_publie` (warfarin — « All four PK parameters
    log-normally distributed » déclare la TRANSFORMÉE, pas le masque), et rendre des noms là
    imposerait une spécification que personne n'a publiée. Vide = le bras garde l'échelle de repli,
    ce qui est une décision déclarée et non un oubli.

    Il ne passe PAS par `args_sup` : le masque y serait écrit DEUX fois, et une table recopiée
    dérive de sa source au premier correctif."""
    iiv = b.get("iiv") or {}
    if iiv.get("etabli") is not True:
        return ""
    noms = iiv.get("masque_dans_notre_parametrisation") or []
    return ",".join(str(n).strip() for n in noms if str(n).strip())


def charger(refs: Path) -> list[dict]:
    doc = json.loads(refs.read_text())
    bras = doc.get("bras")
    if not isinstance(bras, list) or not bras:
        raise SystemExit(f"{refs} ne porte pas de liste « bras » non vide")
    return bras


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("refs", type=Path)
    ap.add_argument("index", type=int)
    ap.add_argument("--shell", action="store_true")
    a = ap.parse_args(argv)

    bras = charger(a.refs)
    if not 0 <= a.index < len(bras):
        print(f"index {a.index} hors de [0, {len(bras) - 1}]", file=sys.stderr)
        return 2
    b = bras[a.index]
    for champ in ("cle", "jeu", "dv_units", "dose_unit"):
        if not str(b.get(champ, "")).strip():
            print(f"bras {a.index} : champ « {champ} » absent ou vide", file=sys.stderr)
            return 3
    paires = {
        "CLE": b["cle"],
        "JEU": b["jeu"],
        "DV_UNITS": b["dv_units"],
        "DOSE_UNIT": b["dose_unit"],
        "IOV": "1" if b.get("iov") else "0",
        "ARGS_SUP": b.get("args_sup", "") or "",
        # Une empreinte encore à poser n'est PAS une empreinte : on rend vide plutôt que la phrase
        # d'attente, pour que la garde du sbatch distingue « pas de référence » de « différente ».
        "SHA_ATTENDU": b.get("sha256_a_la_soumission", ""),
        # La longueur de la chaîne de transit ne passe pas par un drapeau : le moteur ne la lit que
        # dans `PKDT_B_N_TRANSIT`. Vide = le défaut du code, et c'est une valeur aussi déclarée que
        # les autres — deux bras pccp ne diffèrent QUE par elle.
        "N_TRANSIT": str(b.get("n_transit", "") or ""),
        # Un bras NON SOUMIS est dans la liste pour que son absence soit une décision lisible, pas
        # un oubli : la vérité de drug_09 et drug_10 est à trois compartiments, hors du treillis.
        "NON_SOUMIS": "1" if b.get("non_soumis") else "0",
        # Le passage EXHAUSTIF diagnostique, et la structure de référence dont il mesure le rang.
        # Il est DÉCLARÉ par bras (O, 31/10) et non déduit d'un indice ou d'un préfixe de clé : son
        # coût est celui du treillis entier, et c'est à la liste de dire qui le paie.
        # Une structure de référence VIDE est un fait déclaré (trois compartiments pour drug_09 et
        # drug_10, aucun modèle publié pour AADAPT) — le lecteur du diagnostic l'écrit comme tel au
        # lieu de rendre « rang introuvable », qui se lirait comme un échec de recherche.
        "DIAG_EXHAUSTIF": "1" if b.get("diagnostic_exhaustif") else "0",
        "STRUCTURE_REFERENCE": ((b.get("structure_de_reference") or {}).get("structure") or ""),
        # Le masque d'IIV publié, lu dans le bloc `iiv` du bras et NON recopié dans `args_sup`.
        "IIV": masque_iiv(b),
    }
    if not all(c in "0123456789abcdef" for c in paires["SHA_ATTENDU"].lower()):
        paires["SHA_ATTENDU"] = ""
    if a.shell:
        print("; ".join(f"{k}={shlex.quote(v)}" for k, v in paires.items()))
    else:
        print(json.dumps(paires, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
