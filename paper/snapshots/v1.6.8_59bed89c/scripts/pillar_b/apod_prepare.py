"""Bras A du protocole : les dix jeux PK synthétiques d'APOD, adaptés au format du pilier, et COMPTÉS.

    python scripts/pillar_b/apod_prepare.py [--apod /nfs/scratch/berrap03/_ext/APOD_paper]
        [--out artifacts/apod_bench/data]

Les données APOD n'ont pas de licence déclarée : on les lit dans le clone, HORS du dépôt, et la
sortie va dans `artifacts/` (non suivi). Rien n'est redistribué, et rien du clone n'est exécuté :
la configuration YAML est lue comme une donnée.

Ce que le script fait, jeu par jeu (protocole §3) :
- il passe le CSV par `adapt_external_dataset.adapter`, qui refuse ce qui ne se représente pas
  (ligne à la fois dose et observation, plusieurs doses sans régime, DV censuré) ;
- il vérifie le plan déclaré : une seule dose par sujet, à t = 0, sans ADDL/II/SS ; `RATE` > 0 sur
  la dose pour un générateur IV, absent pour un oral ;
- il COMPTE les DV ≤ 0. Le chargeur du pilier les écarte déjà (`load_subjects`, masque `y > 0`) :
  c'est la règle primaire M1, et elle doit être rapportée, pas appliquée une seconde fois en silence ;
- il compte aussi les observations sous la LLOQ déclarée, que personne n'applique (ni APOD ni nous,
  en lecture primaire).

Les comptes de DV ≤ 0 attendus au protocole (vérifiés le 11/10) sont 6, 60, 1 et 18 dans les jeux
05, 06, 08 et 09. Un écart fait échouer le script.

clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapt_external_dataset import Refus, adapter  # noqa: E402

DV_NON_POSITIFS_ATTENDUS = {"drug_05": 6, "drug_06": 60, "drug_08": 1, "drug_09": 18}
SIMULES = "data/PK/synthetic/simulated_dataset"
CONFIG = "data/PK/synthetic/simulation_configs_PK.yaml"


def _f(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def preparer(apod: Path, out: Path) -> dict:
    cfg = {k: dict(v, name=k) for k, v in yaml.safe_load((apod / CONFIG).read_text(encoding="utf-8")).items()}
    out.mkdir(parents=True, exist_ok=True)
    rapport: dict = {"source": str(apod), "jeux": {}}
    for nom in sorted(cfg):
        c = cfg[nom]
        src = apod / SIMULES / c["output_file"]
        brut = list(csv.DictReader(open(src, newline="")))
        voie_iv = "_iv_" in c["model_file"]
        lloq = float(c["LLOQ"])
        doses = [r for r in brut if (_f(r["AMT"]) or 0) > 0]
        obs = [_f(r["DV"]) for r in brut if _f(r["DV"]) is not None]
        par_id: dict[str, list] = {}
        for r in doses:
            par_id.setdefault(r["ID"], []).append(r)
        problemes = []
        if any(len(v) != 1 for v in par_id.values()):
            problemes.append("un sujet n'a pas exactement une dose")
        if any((_f(r["TIME"]) or 0) != 0 for r in doses):
            problemes.append("une dose n'est pas à t = 0")
        if any(k in brut[0] for k in ("ADDL", "II", "SS")):
            problemes.append("colonne ADDL, II ou SS présente")
        debits = [_f(r.get("RATE")) for r in doses]
        if voie_iv and not all(d is not None and d > 0 for d in debits):
            problemes.append("générateur IV sans RATE > 0 sur chaque dose")
        if not voie_iv and any(d is not None and d > 0 for d in debits):
            problemes.append("générateur oral avec un RATE > 0")
        n_np = sum(1 for v in obs if v <= 0)
        attendu = DV_NON_POSITIFS_ATTENDUS.get(nom, 0)
        if n_np != attendu:
            problemes.append(f"{n_np} DV ≤ 0, alors que le protocole en attend {attendu}")
        try:
            lignes, rap = adapter(src)
        except Refus as e:
            problemes.append(f"refus de l'adaptateur : {e}")
            lignes, rap = [], {}
        if problemes:
            raise SystemExit(f"⛔ {nom} : " + " ; ".join(problemes))
        # ⚠️ LA VOIE : décidée par l'adaptateur générique (B, 148f3e5), selon un ordre d'autorité :
        # CMT de la source, sinon RATE > 0 ⇒ `intravasculaire_supposee` (dose et observation dans le
        # même compartiment), sinon dépôt. Ce script ne la réécrit plus. Il VÉRIFIE qu'elle concorde
        # avec le générateur, et lève sinon. Au smoke du 12/10 (1491962), l'ancienne convention
        # (dose en CMT 1, observation en CMT 2) faisait lire drug_01 comme oral, et aucun `*_iv_mm`
        # n'était candidat.
        perfusion = bool(debits) and all(d is not None and d > 0 for d in debits)
        decision = rap.get("voie_administration", {}).get("decision")
        attendue = "intravasculaire_supposee" if voie_iv else "depot_par_defaut"
        if decision != attendue:
            raise SystemExit(f"⛔ {nom} : l'adaptateur décide la voie « {decision} », le générateur "
                             f"est {'IV' if voie_iv else 'oral'} (attendu « {attendue} »)")
        dst = out / f"{nom}.csv"
        cols = list(lignes[0].keys())
        with open(dst, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(lignes)
        rapport["jeux"][nom] = {
            "modele_generateur": c["model_file"], "voie": "iv" if voie_iv else "oral",
            "n_sujets": rap["n_sujets_gardes"], "n_observations_ecrites": rap["n_observations"],
            "n_dv_non_positifs": n_np,
            "n_observations_lues_par_le_chargeur": rap["n_observations"] - n_np,
            "lloq_declaree": lloq, "n_sous_lloq_positifs": sum(1 for v in obs if 0 < v < lloq),
            "debit_perfusion": sorted({d for d in debits if d}) if voie_iv else None,
            "voie_decidee_par_l_adaptateur": decision, "perfusion_documentee": perfusion,
            "exclusions_adaptateur": rap["exclusions"], "sortie": str(dst),
        }
    total_np = sum(j["n_dv_non_positifs"] for j in rapport["jeux"].values())
    total = sum(j["n_observations_ecrites"] for j in rapport["jeux"].values())
    rapport["total"] = {"observations": total, "dv_non_positifs": total_np}
    rapport["regle_primaire"] = ("DV ≤ 0 exclus (M1 de Beal), par le masque `y > 0` du chargeur ; "
                                 "valeurs positives toutes gardées sans censure, comme APOD")
    rapport["clinical_use"] = False
    rapport["research_poc_only"] = True
    (out / "APOD_PREPARATION.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    return rapport


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apod", default="/nfs/scratch/berrap03/_ext/APOD_paper")
    ap.add_argument("--out", default="artifacts/apod_bench/data")
    a = ap.parse_args()
    r = preparer(Path(a.apod), Path(a.out))
    for nom, j in r["jeux"].items():
        print(f"{nom}  {j['voie']:4s} {j['n_sujets']} sujets · {j['n_observations_ecrites']} obs · "
              f"{j['n_dv_non_positifs']} DV≤0 · {j['n_sous_lloq_positifs']} sous LLOQ")
    print(json.dumps(r["total"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
