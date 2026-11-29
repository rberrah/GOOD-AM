#!/usr/bin/env python3
"""Adapter un jeu PK externe au format du pilier — en REFUSANT ce qui ne s'y représente pas.

POURQUOI UN ADAPTATEUR ET NON UN CHARGEMENT DIRECT. Les jeux publics portent des colonnes qui
ressemblent à du NONMEM sans en être : pas d'`EVID`, pas de `CMT`, pas de `MDV`, un `DV` à « . » sur
les lignes de dose, un `SEX` en lettres, et des noms de covariables qui changent d'un jeu à l'autre
(`AGE/SEX/Creat`, `WEIGHT/SEX`, `wt/sex/age` dans trois fichiers du MÊME corpus). Le chargeur du
pilier peut lire le résultat ; il ne peut pas DEVINER ces conventions, et deviner à sa place est la
façon la plus sûre d'ajuster un modèle sur une exposition fausse.

CE QUE CET ADAPTATEUR REFUSE, et chaque refus répond à une façon précise de se tromper :

1. **UNE LIGNE À LA FOIS DOSE ET OBSERVATION.** NONMEM sait l'exprimer ; la dérivation
   « AMT > 0 ⇒ dose, sinon observation » ne sait pas. Une telle ligne serait comptée comme une dose
   et son observation PERDUE — en silence, puisque le compte d'observations resterait plausible.

2. **PLUS D'UNE DOSE PAR SUJET SANS RÉGIME DÉCLARÉ.** Le `Subject` du pilier porte UN régime
   (dose, intervalle, nombre d'administrations). Deux doses distinctes sans `II`/`ADDL`/`SS` pour les
   décrire ne s'y représentent pas, et prendre la première ajusterait le modèle sur une exposition
   qui n'est pas celle du patient. ⚠️ Les trois jeux réels du corpus APOD sont à dose unique, donc ce
   refus ne tire sur AUCUN d'eux : c'est une garde pour le jeu suivant, posée avant d'en avoir besoin.

3. **UN SUJET SANS OBSERVATION, OU SANS DOSE.** Il n'apporte rien et déplacerait les comptes.

4. **UN `DV` NI NUMÉRIQUE NI MARQUEUR DE MANQUANT.** Un `BQL`, un `<LOQ`, un `NA` : ce sont des
   données CENSURÉES, que le noyau sait traiter (`engines/saem_ude_julia`, left/right/interval) mais
   qu'aucun étage ne lui transmet aujourd'hui. Les laisser passer comme des zéros ou les jeter comme
   des vides sont deux erreurs ; on refuse et on le DIT.

⚠️ ET CE QU'IL NE REFUSE PAS MAIS DÉCLARE : UN CODAGE CATÉGORIEL. `SEX = 'M'/'F'` est encodable — la
convention est connue — et l'adaptateur le fait en INSCRIVANT le codage. Mais `sex = 0/1`, déjà
numérique, ne dit PAS lequel est lequel : l'adaptateur le passe tel quel et marque son codage
`undeclared`, pour que le Pilier C s'abstienne au lieu de supposer. C'est sa règle — « une
abstention sur un codage catégoriel non déclaré » — et elle ne vaut que si quelqu'un lui dit que le
codage ne l'est pas.

⚠️ LES EXCLUSIONS SONT TRACÉES UNE PAR UNE, avec leur sujet et leur raison. Un adaptateur qui écarte
en silence fait rétrécir un corpus sans que personne ne sache lequel : M1 proposerait alors des
structures pour un jeu qui n'est plus celui qu'on croit, et le compte de sujets du manifeste serait
juste pour un corpus qui n'existe pas.

⚠️ RIEN N'EST ÉCRIT DANS LE RÉPERTOIRE SOURCE. Les données externes sont lues et jamais modifiées ;
la sortie va où l'appelant le demande.

Usage :
  python scripts/pillar_b/adapt_external_dataset.py <source.csv> <sortie.csv> [--dv-missing .]
      [--sex-column SEX] [--allow-multi-dose]
clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

# Les marqueurs de manquant qu'on accepte de LIRE comme « pas d'observation ici ».
MARQUEURS_MANQUANT = {".", "", "na", "n/a", "nan", "none", "null"}
# Les marqueurs de CENSURE : reconnus pour être REFUSÉS explicitement, pas confondus avec un vide.
MARQUEURS_CENSURE = {"bql", "blq", "<loq", "loq", "cens", "lloq", "uloq", "<lod", "bloq"}
# Le codage qu'on sait appliquer, parce que la convention est universelle.
CODAGE_SEXE = {"m": 1, "male": 1, "h": 1, "homme": 1, "f": 0, "female": 0, "femme": 0}

# ⚠️ `RATE` ÉTAIT ABSENT, et il ne s'agissait pas d'un oubli cosmétique : sans lui une PERFUSION
# adaptée par ce script devenait un BOLUS, et comme le compartiment de dose était écrit en 1 et
# l'observation en 2, un bolus DANS UN DÉPÔT — c'est-à-dire un modèle oral pour un produit injecté.
# `looks_iv_bolus` répond IV si les compartiments de dose sont inclus dans ceux d'observation ; la
# convention codée en dur répondait donc TOUJOURS « extravasculaire ». Mesuré par le couloir O sur
# APOD drug_01 (2026-10-12) : M0 partait de `1cmt_oral_Ffix` et M1 ne proposait AUCUN `*_iv_mm`,
# donc drug_02 et drug_08 ne pouvaient pas être retrouvés.
COLS_SORTIE = ["ID", "TIME", "EVID", "AMT", "RATE", "DV", "CMT", "SS", "II", "ADDL", "MDV"]


class Refus(Exception):
    """Un refus d'adaptation : le jeu ne se représente pas, et on ne l'approxime pas."""


def _num(x: str | None) -> float | None:
    if x is None:
        return None
    s = str(x).strip()
    if s.lower() in MARQUEURS_MANQUANT:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _trouver(colonnes: list[str], *noms: str) -> str | None:
    """La colonne dont le nom correspond, insensible à la casse. `None` si absente.

    On ne fait AUCUN appariement approximatif : `WEIGHT` n'est pas `WT` pour cet adaptateur, et
    deviner qu'ils sont le même concept est un travail de dictionnaire de covariables, pas de
    conversion de format. Les covariables passent donc avec LEUR nom d'origine.
    """
    bas = {c.lower(): c for c in colonnes}
    for n in noms:
        if n.lower() in bas:
            return bas[n.lower()]
    return None


def adapter(source: Path, dv_missing: str = ".", sex_column: str | None = None,
            allow_multi_dose: bool = False) -> tuple[list[dict], dict]:
    lignes = list(csv.DictReader(open(source, newline="")))
    if not lignes:
        raise Refus(f"{source} est vide")
    cols = list(lignes[0].keys())
    c_id = _trouver(cols, "ID", "SUBJECT", "SUBJID")
    c_time = _trouver(cols, "TIME", "T")
    c_amt = _trouver(cols, "AMT", "DOSE")
    # Facultatifs, mais DÉCISIFS pour la voie d'administration (voir COLS_SORTIE).
    c_rate = _trouver(cols, "RATE", "DEBIT")
    c_cmt = _trouver(cols, "CMT", "COMPARTMENT")
    c_dv = _trouver(cols, "DV", "CONC", "Y")
    manquantes = [n for n, c in (("ID", c_id), ("TIME", c_time), ("AMT", c_amt), ("DV", c_dv))
                  if c is None]
    if manquantes:
        raise Refus(f"colonnes essentielles absentes : {', '.join(manquantes)} "
                    f"(présentes : {', '.join(cols)})")

    structurelles = {c_id, c_time, c_amt, c_dv} | {c for c in (c_rate, c_cmt) if c}
    cov_cols = [c for c in cols if c not in structurelles]
    c_sex = sex_column or _trouver(cov_cols, "SEX", "SEXE", "GENDER")

    # ── LE CODAGE CATÉGORIEL : appliqué quand on le connaît, DÉCLARÉ NON DÉCLARÉ sinon ────────────
    codages: dict[str, dict] = {}
    normalisations: list[dict] = []
    if c_sex is not None:
        brutes = {str(r[c_sex]).strip() for r in lignes if str(r[c_sex]).strip() != ""}
        if all(_num(v) is not None for v in brutes):
            # Déjà numérique : on ne sait PAS lequel est lequel, et on ne le suppose pas.
            codages[c_sex] = {
                "applique": False, "coding": "undeclared",
                "valeurs_observees": sorted(brutes),
                "pourquoi": ("la colonne est deja numerique et rien ne dit quelle valeur designe "
                             "quel sexe ; le Pilier C doit s'abstenir plutot que supposer"),
            }
        else:
            inconnues = [v for v in brutes if v.lower() not in CODAGE_SEXE]
            if inconnues:
                raise Refus(f"codage du sexe inconnu dans « {c_sex} » : {sorted(inconnues)}. "
                            f"Connues : {sorted(set(CODAGE_SEXE))}. Refus plutôt qu'une valeur "
                            f"manquante silencieuse sur ces sujets.")
            # ⚠️ La casse est NORMALISÉE, et la normalisation est TRACÉE. Mesuré sur le corpus
            # APOD : `lutathera_data.csv` porte 26 'M', 19 'F' et **un seul 'f'** minuscule. Un
            # encodeur strict aurait laissé cette ligne sans valeur, et le sujet aurait porté une
            # covariable manquante sans que rien ne le signale.
            variantes = sorted({v for v in brutes if v != v.upper() and v.lower() in CODAGE_SEXE})
            if variantes:
                normalisations.append({"colonne": c_sex, "variantes_de_casse": variantes,
                                       "n_lignes": sum(1 for r in lignes
                                                       if str(r[c_sex]).strip() in variantes)})
            codages[c_sex] = {"applique": True, "coding": {k: v for k, v in CODAGE_SEXE.items()
                                                           if k in {b.lower() for b in brutes}},
                              "convention": "1 = masculin, 0 = feminin"}

    # ── LES LIGNES, ET LES QUATRE REFUS ───────────────────────────────────────────────────────────
    par_sujet: dict[str, dict] = {}
    for i, r in enumerate(lignes, start=2):     # 2 = la première ligne de données dans le fichier
        sid = str(r[c_id]).strip()
        amt = _num(r[c_amt]) or 0.0
        rate = (_num(r[c_rate]) or 0.0) if c_rate else 0.0
        dv_brut = str(r[c_dv]).strip()
        dv = _num(dv_brut)
        est_dose = amt > 0
        a_obs = dv is not None

        if dv is None and dv_brut.lower() not in MARQUEURS_MANQUANT:
            if dv_brut.lower() in MARQUEURS_CENSURE or any(m in dv_brut.lower()
                                                           for m in ("<", ">", "loq", "lod")):
                raise Refus(
                    f"ligne {i}, sujet {sid} : `DV = {dv_brut!r}` est une observation CENSURÉE. Le "
                    f"noyau sait les traiter (left/right/interval) mais aucun étage ne lui "
                    f"transmet la censure aujourd'hui. La prendre pour un zéro biaiserait "
                    f"l'élimination vers le bas ; la jeter comme un vide perdrait l'information "
                    f"qu'elle porte. Refus explicite.")
            raise Refus(f"ligne {i}, sujet {sid} : `DV = {dv_brut!r}` n'est ni un nombre ni un "
                        f"marqueur de manquant connu ({sorted(MARQUEURS_MANQUANT)})")

        if est_dose and a_obs:
            raise Refus(
                f"ligne {i}, sujet {sid} : à la fois DOSE (AMT={amt}) et OBSERVATION (DV={dv}). "
                f"NONMEM sait l'exprimer, la dérivation « AMT > 0 ⇒ dose » non : cette ligne serait "
                f"comptée comme une dose et son observation PERDUE sans que le compte "
                f"d'observations le montre. Dédoubler la ligne dans la source, ou fournir `EVID`.")

        s = par_sujet.setdefault(sid, {"doses": [], "obs": [], "cov": {}, "lignes": []})
        s["lignes"].append(i)
        if not s["cov"]:
            for c in cov_cols:
                v = str(r[c]).strip()
                if c in codages and codages[c].get("applique"):
                    s["cov"][c] = CODAGE_SEXE[v.lower()] if v.lower() in CODAGE_SEXE else ""
                else:
                    s["cov"][c] = v
        if est_dose:
            s["doses"].append({"time": _num(r[c_time]) or 0.0, "amt": amt, "rate": rate,
                               "cmt": (_num(r[c_cmt]) if c_cmt else None), "ligne": i})
        elif a_obs:
            s["obs"].append({"time": _num(r[c_time]), "dv": dv, "ligne": i})

    # ── L'UNICITÉ DE DOSE, ET LES EXCLUSIONS ──────────────────────────────────────────────────────
    exclusions: list[dict] = []
    gardes: dict[str, dict] = {}
    for sid, s in par_sujet.items():
        if not s["obs"]:
            exclusions.append({"sujet": sid, "raison": "aucune observation",
                               "lignes": s["lignes"]})
            continue
        if not s["doses"]:
            exclusions.append({"sujet": sid, "raison": "aucune dose",
                               "lignes": s["lignes"]})
            continue
        montants = {d["amt"] for d in s["doses"]}
        if len(s["doses"]) > 1 and not allow_multi_dose:
            raise Refus(
                f"sujet {sid} : {len(s['doses'])} doses ({sorted(montants)}) et aucun régime "
                f"déclaré (`II`/`ADDL`/`SS` absents de la source). Le `Subject` du pilier porte UN "
                f"régime : prendre la première dose ajusterait le modèle sur une exposition qui "
                f"n'est pas celle du patient. Fournir le régime, ou `--allow-multi-dose` pour "
                f"n'écrire QUE la première en le sachant — ce qui sera tracé comme une perte.")
        gardes[sid] = s

    if not gardes:
        raise Refus(f"aucun sujet utilisable : {len(exclusions)} exclu(s) — "
                    f"{', '.join(sorted({e['raison'] for e in exclusions}))}")

    # ── LA VOIE D'ADMINISTRATION, ET CE QUI LA DÉCIDE ────────────────────────────────────────────
    # L'autorité est ORDONNÉE, et chaque cran est écrit dans le rapport :
    #  1. le `CMT` de la SOURCE, s'il existe — c'est le fichier qui sait, pas nous ;
    #  2. sinon `RATE > 0` sur les doses : une entrée d'ordre ZÉRO. On écrit alors la dose et
    #     l'observation dans LE MÊME compartiment, ce qui fait répondre « intravasculaire » à
    #     `looks_iv_bolus` et met `LATTICE_IV` (donc les `*_iv_mm`) dans les candidats ;
    #  3. sinon la convention dépôt (dose en 1, observation en 2).
    # ⚠️ `RATE > 0` NE PROUVE PAS l'intravasculaire : une entrée d'ordre zéro EXTRAVASCULAIRE en a un
    # aussi. Le cran 2 est donc une HYPOTHÈSE, pas une déduction, et le rapport la nomme comme telle
    # — c'est pourquoi le `CMT` de la source passe AVANT. Sans cette réserve on remplacerait une
    # convention codée en dur par une autre, mieux choisie mais toujours muette.
    _rates = [d.get("rate") or 0.0 for s in gardes.values() for d in s["doses"]]
    _cmts_src = [d.get("cmt") for s in gardes.values() for d in s["doses"]]
    _a_cmt_source = c_cmt is not None and any(c is not None for c in _cmts_src)
    _ordre_zero = any(r > 0 for r in _rates)
    if _a_cmt_source:
        voie, voie_base = "lue_de_la_source", "la colonne CMT du fichier source"
    elif _ordre_zero:
        voie, voie_base = "intravasculaire_supposee", (
            "RATE > 0 sur au moins une dose et AUCUN CMT dans la source : entree d'ordre zero, "
            "supposee intravasculaire. Dose et observation sont ecrites dans le MEME compartiment.")
    else:
        voie, voie_base = "depot_par_defaut", (
            "ni CMT dans la source, ni RATE : convention depot (dose en 1, observation en 2)")
    print(f"[voie] {voie} — {voie_base}")

    # ── L'ÉCRITURE, au format que le chargeur du pilier lit ───────────────────────────────────────
    _cmt_obs = 1 if voie == "intravasculaire_supposee" else 2
    sortie: list[dict] = []
    for sid in sorted(gardes, key=lambda x: (len(x), x)):
        s = gardes[sid]
        d0 = s["doses"][0]
        base = {c: s["cov"][c] for c in cov_cols}
        _cmt_dose = int(d0["cmt"]) if (voie == "lue_de_la_source" and d0.get("cmt")) else 1
        sortie.append({**base, "ID": sid, "TIME": d0["time"], "EVID": 1, "AMT": d0["amt"],
                       "RATE": d0.get("rate") or 0, "DV": ".", "CMT": _cmt_dose,
                       "SS": 0, "II": 0, "ADDL": 0, "MDV": 1})
        for o in sorted(s["obs"], key=lambda x: (x["time"] is None, x["time"])):
            sortie.append({**base, "ID": sid, "TIME": o["time"], "EVID": 0, "AMT": 0, "RATE": 0,
                           "DV": o["dv"], "CMT": _cmt_obs, "SS": 0, "II": 0, "ADDL": 0, "MDV": 0})

    rapport = {
        "mesure": "adaptation d'un jeu PK externe au format du pilier",
        "source": str(source), "date": "2026-10-11",
        "colonnes_structurelles": {"ID": c_id, "TIME": c_time, "AMT": c_amt, "DV": c_dv},
        "covariables_passees_telles_quelles": cov_cols,
        "codages_categoriels": codages,
        "voie_administration": {"decision": voie, "fondement": voie_base,
            "rate_present": c_rate is not None, "cmt_present_dans_la_source": _a_cmt_source,
            "cmt_dose": 1 if voie != "lue_de_la_source" else "celui de la source",
            "cmt_observation": _cmt_obs,
            "_reserve": ("RATE > 0 ne PROUVE pas l'intravasculaire : une entree d'ordre zero "
                         "extravasculaire en a un aussi. Le cran « intravasculaire_supposee » est "
                         "une HYPOTHESE, et le CMT de la source passe avant lui.")},
        "normalisations_de_casse": normalisations,
        "n_sujets_source": len(par_sujet), "n_sujets_gardes": len(gardes),
        "n_observations": sum(1 for r in sortie if r["MDV"] == 0),
        "n_doses": sum(1 for r in sortie if r["EVID"] == 1),
        "doses_par_sujet": {sid: len(s["doses"]) for sid, s in gardes.items()},
        "unicite_de_dose": all(len(s["doses"]) == 1 for s in gardes.values()),
        "exclusions": exclusions,
        "multi_dose_autorise": allow_multi_dose,
        "avertissement_m1": (
            "M1 propose des structures d'apres les sujets EFFECTIVEMENT gardes. Les exclusions "
            "ci-dessus changent le corpus : un compte de sujets lu dans le manifeste sans elles "
            "serait juste pour un corpus qui n'existe pas."
            if exclusions else
            "aucune exclusion : le corpus adapte porte les memes sujets que la source"),
        "clinical_use": False, "research_poc_only": True,
    }
    return sortie, rapport


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source")
    ap.add_argument("sortie")
    ap.add_argument("--dv-missing", default=".")
    ap.add_argument("--sex-column", default=None)
    ap.add_argument("--allow-multi-dose", action="store_true")
    a = ap.parse_args()
    src = Path(a.source)
    out = Path(a.sortie)
    # Rien n'est écrit dans le répertoire SOURCE : les données externes sont lues, jamais modifiées.
    if out.resolve().parent == src.resolve().parent:
        raise SystemExit("⛔ la sortie irait dans le répertoire de la source : les données "
                         "externes sont en lecture seule. Choisir un autre répertoire.")
    try:
        lignes, rapport = adapter(src, a.dv_missing, a.sex_column, a.allow_multi_dose)
    except Refus as e:
        print(f"⛔ REFUS D'ADAPTATION\n{e}")
        raise SystemExit(2) from None
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = COLS_SORTIE + rapport["covariables_passees_telles_quelles"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(lignes)
    rap = out.with_name(out.stem + "_adaptation.json")
    rap.write_text(json.dumps(rapport, indent=2, ensure_ascii=True) + "\n")
    print(f"ecrit : {out} ({rapport['n_sujets_gardes']} sujets, "
          f"{rapport['n_observations']} observations, {rapport['n_doses']} doses)")
    print(f"ecrit : {rap}")
    for c, k in rapport["codages_categoriels"].items():
        print(f"  codage {c} : " + ("applique " + str(k["coding"]) if k["applique"]
                                    else "NON DECLARE (C doit s'abstenir)"))
    for n in rapport["normalisations_de_casse"]:
        print(f"  ⚠️ casse normalisee dans {n['colonne']} : {n['variantes_de_casse']} "
              f"sur {n['n_lignes']} ligne(s)")
    for e in rapport["exclusions"]:
        print(f"  ⚠️ exclu : sujet {e['sujet']} — {e['raison']}")


if __name__ == "__main__":
    main()
