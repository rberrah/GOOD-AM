#!/usr/bin/env python3
"""F4 : qualification des scénarios et tout ce que le pré-enregistrement publie quel que soit le verdict.

LECTURE SEULE des sorties d'une campagne F4 (aucun ajustement). Règles :
`docs/pillar_b_measurements/PREENREGISTREMENT_v168_m7_et_F4_2026-11-08.json`, clé F4.

  · qualification : l'oracle (vraie fonction réinsérée, écrite à k = 0 par f1_oracle.py) reçoit ici
    ses TROIS constantes publiées facturées à log(N) ; il doit battre la référence principale ET la
    meilleure forme LINÉAIRE (WT ou PMA, la plus basse) de plus de 6 points dans ≥ 18 répliques ;
  · référence principale = celle de la notation (REF_FIXED_CL.json, meilleure forme fixe seule) ;
    les formes linéaires sont lues dans ses `tous_les_essais`, même base et même graine ;
  · référence secondaire = R2 (meilleure paire, f3_ref_bibliotheque.jl), pas un critère ;
  · publiés : réseau contre base linéaire, arrêts à la porte, rétrécissement de η_CL, modes écartés,
    et les paramètres de S0 contre la vérité ramenée à l'échelle de S0 (S0 n'a aucune covariable :
    θ_CL* = 4·exp(moyenne de l'effet brut), ω²_CL* = 0,09 + variance de l'effet, V* = 50·exp(moyenne
    de log(WT/70)), ω²_V* = 0,04 + variance de log(WT/70)).

Usage : python scripts/pillar_b/f4_qualification.py --racine <artifacts F4> --jeux-dir <data F4>
        --notation <json de score_f1> --out <json>
clinical_use=false · research_poc_only=true
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics as st
from pathlib import Path

SEUIL = 6.0
N_QUALIF = 18
K_ORACLE = 3


def ic95_mediane(x: list[float], graine: int = 2026, b: int = 2000) -> list[float]:
    rng = random.Random(graine)
    m = sorted(st.median(rng.choices(x, k=len(x))) for _ in range(b))
    return [round(m[int(0.025 * b)], 2), round(m[int(0.975 * b) - 1], 2)]


def jeu(racine: Path, jeux: Path, nom: str, note: dict) -> dict:
    d = racine / nom
    orc = json.loads((d / "oracle" / "NNPYSR_REINSERTION_CL.json").read_text())
    assert orc.get("oracle") is True and orc["k_constants"] == 0, f"{nom} : oracle attendu à k = 0"
    ref = json.loads((d / "REF_FIXED_CL.json").read_text())
    bib = json.loads((d / "reference_bibliotheque" / "REF_BIBLIOTHEQUE_CL.json").read_text())
    cand = json.loads((d / "NNPYSR_CANDIDATES_CL.json").read_text())
    n = int(orc["n_subjects"])
    oracle = orc["bic_avec"] + K_ORACLE * math.log(n)
    essais = ref["tous_les_essais"]
    lin = min(e["bic"] for e in essais if e["shape"] == "linear" and e.get("bic_interpretable"))
    t = note["targets"][0]
    r2 = bib["R2"]["bic"]

    s = json.loads((d / "model_state.json").read_text())
    v = json.loads((jeux / f"{nom}_truth.json").read_text())
    th, om = dict(zip(s["param_names"], s["theta"])), dict(zip(s["param_names"], s["omega"]))
    wt = {r["ID"]: float(r["WT"]) for r in csv.DictReader(open(jeux / f"{nom}.csv"))}
    lw = [math.log(w / 70) for w in wt.values()]
    f = [v["beta"] * z + v["decalage_log"] for z in v["z_vrai_par_sujet"]]
    return {
        "jeu": nom, "n_sujets": n,
        "bic_oracle_3_constantes": round(oracle, 3), "bic_reference": round(ref["bic"], 3),
        "reference": f'{ref["covariate"]}_{ref["shape"]}', "bic_lineaire": round(lin, 3),
        "bic_paire_R2": round(r2, 3), "paire_R2": bib["R2"]["effets"],
        "bic_decouverte": None if t.get("bic_z") is None else round(t["bic_z"], 3),
        "oracle_moins_reference": round(oracle - ref["bic"], 3),
        "oracle_moins_lineaire": round(oracle - lin, 3),
        "oracle_moins_paire": round(oracle - r2, 3),
        "decouverte_moins_reference": None if t.get("delta_vs_fixed") is None else round(t["delta_vs_fixed"], 3),
        "decouverte_moins_paire": None if t.get("bic_z") is None else round(t["bic_z"] - r2, 3),
        "r_retenue": t.get("r_retenue_with_true_z"), "succes_notation": note["success"],
        "qualifie": (oracle - ref["bic"] < -SEUIL) and (oracle - lin < -SEUIL),
        "reseau_cv_r2": round(cand["nn_cv_r2"], 4), "base_lineaire_cv_r2": round(cand["linear_baseline_cv_r2"], 4),
        "reseau_bat_base": bool(cand["nn_beats_linear_baseline"]), "arret_porte": t.get("stopped"),
        "retrecissement_eta_CL_pct": cand["shrinkage_pct"],
        "modes_ecartes_gradient": cand["modes"]["n_excluded_gradient"],
        "S0": {"KA": th["KA"], "CL": th["CL"], "V": th["V"], "w2_KA": om["KA"], "w2_CL": om["CL"],
               "w2_V": om["V"], "sigma_prop": s["sigma_prop"], "sigma_add": s["sigma_add"]},
        "verite_echelle_S0": {"KA": v["theta"]["ka"], "CL": 4.0 * math.exp(st.mean(f)),
                              "V": 50.0 * math.exp(st.mean(lw)), "w2_KA": v["omega2"]["ka"],
                              "w2_CL": v["omega2"]["CL"] + st.pvariance(f),
                              "w2_V": v["omega2"]["V"] + st.pvariance(lw),
                              "sigma_prop": 0.15, "sigma_add": 0.01},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--racine", required=True)
    ap.add_argument("--jeux-dir", required=True)
    ap.add_argument("--notation", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    racine, jeux = Path(a.racine), Path(a.jeux_dir)
    notes = {x["dataset"]: x for x in json.loads(Path(a.notation).read_text())["replicates"]}
    sortie = {"clinical_use": False, "research_poc_only": True, "racine": a.racine,
              "regles": __doc__.split("Usage")[0].strip(), "scenarios": {}}
    for sc in ("F4a", "F4b"):
        lignes = [jeu(racine, jeux, f"{sc}_r{i:02d}", notes[f"{sc}_r{i:02d}"]) for i in range(1, 21)]
        med = lambda k: round(st.median(x[k] for x in lignes), 2)  # noqa: E731
        ic = lambda k: ic95_mediane([x[k] for x in lignes])  # noqa: E731
        nq = sum(x["qualifie"] for x in lignes)
        par = {k: round(st.median(x["S0"][k] for x in lignes), 4) for k in lignes[0]["S0"]}
        ver = {k: round(st.median(x["verite_echelle_S0"][k] for x in lignes), 4) for k in lignes[0]["S0"]}
        sortie["scenarios"][sc] = {
            "qualification": f"{nq}/20", "qualifie": nq >= N_QUALIF,
            "oracle_bat_reference_de_plus_de_6": sum(x["oracle_moins_reference"] < -SEUIL for x in lignes),
            "oracle_bat_lineaire_de_plus_de_6": sum(x["oracle_moins_lineaire"] < -SEUIL for x in lignes),
            "oracle_bat_paire_de_plus_de_6": sum(x["oracle_moins_paire"] < -SEUIL for x in lignes),
            "decouverte_bat_paire_de_plus_de_6": sum((x["decouverte_moins_paire"] or 0) < -SEUIL for x in lignes),
            "mediane_ic95": {k: [med(k), ic(k)] for k in (
                "oracle_moins_reference", "oracle_moins_lineaire", "oracle_moins_paire",
                "decouverte_moins_reference", "decouverte_moins_paire")},
            "reseau_bat_base": f'{sum(x["reseau_bat_base"] for x in lignes)}/20',
            "reseau_cv_r2_median": med("reseau_cv_r2"), "base_lineaire_cv_r2_median": med("base_lineaire_cv_r2"),
            "arrets_porte": sum(x["arret_porte"] is not None for x in lignes),
            "retrecissement_eta_CL_median_pct": med("retrecissement_eta_CL_pct"),
            "modes_ecartes_median": med("modes_ecartes_gradient"),
            "S0_median": par, "verite_echelle_S0_median": ver,
            "repliques": lignes,
        }
    Path(a.out).write_text(json.dumps(sortie, indent=1, ensure_ascii=False) + "\n")
    for sc, v in sortie["scenarios"].items():
        print(sc, {k: v[k] for k in v if k not in ("repliques", "S0_median", "verite_echelle_S0_median")})


if __name__ == "__main__":
    main()
