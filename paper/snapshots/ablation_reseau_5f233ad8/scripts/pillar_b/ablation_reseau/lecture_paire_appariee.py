#!/usr/bin/env python3
"""Lecture du comparateur apparié, étape (a) (PREENREGISTREMENT_paire_appariee_2026-11-12.json).

Témoins, lus avant toute lecture et publiés quel que soit leur sort :
  T1  le bras expression rejoué rend AU BIT la réinsertion publiée (bic_avec, bic_sans, ofv_avec, ofv_sans, beta)
  T2  R1 et R2 rendent AU BIT les fichiers publiés de f3 (job 1750319) là où ils existent (F1b, F1d, F1e)
  T3  le chemin par défaut (sans `--references`) rend au bit la réinsertion publiée de F1b_r01
  C   contrôle d'emboîtement : OFV(R2) − OFV(R1) ≤ 0 pour chaque paire ajustée

Lectures :
  (i)  le critère PRINCIPAL relu contre R1 apparié au lieu de REF_FIXED, réplicat par réplicat : découverte
       si bic_avec − R1 < −6 et r ≥ 0,9 (le r publié, inchangé) ; transfert si le bic_avec publié du
       transfert vers r+1 passe sous R1(r+1) de plus de 6. Verdicts déplacés, McNemar exact contre le
       verdict publié, différence appariée R1 − REF_FIXED (médiane, IC bootstrap, graine 2026), verdicts
       de scénario (découvertes ≥ 14 et transferts ≥ 12).
  (ii) la paire : découverte contre R2 (bic_avec − R2 < −6), médiane de bic_avec − R2 et IC.

Usage : lecture_paire_appariee.py [--out x.json]
clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

M = Path(__file__).resolve().parents[3]
SEUIL, R_MIN, N_DECOUV, N_TRANSF, B, GRAINE = 6.0, 0.9, 14, 12, 10000, 2026
FAM = {
    "f1": dict(pub=M / "artifacts/pillar_b_f1_n120_ff096a8d", app=M / "artifacts/pillar_b_paire_appariee_f1",
               note=M / "docs/pillar_b_measurements/f1_n120_notation_seuil6_ff096a8d.json",
               f3=M / "artifacts/pillar_b_f1_n120_paire_ff096a8d", sc=("F1b", "F1bp", "F1d", "F1e")),
    "f4": dict(pub=M / "artifacts/pillar_b_f4_n120_d180ebc1", app=M / "artifacts/pillar_b_paire_appariee_f4",
               note=M / "docs/pillar_b_measurements/f4_n120_notation_seuil6_d180ebc1.json",
               f3=None, sc=("F4a", "F4b")),
}
CHAMPS = ("bic_avec", "bic_sans", "ofv_avec", "ofv_sans", "beta")


def lit(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ic_mediane(x):
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) == 0:
        return None
    m = np.median(np.random.default_rng(GRAINE).choice(x, size=(B, len(x)), replace=True), axis=1)
    return [float(np.median(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(x)]


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def nom_f3(effets) -> str:
    return "REF_" + "+".join(f"{e['covariate']}_{e['shape']}" for e in effets) + ".json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = {"clinical_use": False, "research_poc_only": True, "temoins": {}, "scenarios": {}}
    t1 = {"au_bit": 0, "ecarts": []}
    t2 = {"au_bit": 0, "fichiers": 0, "ecarts": []}
    ctl = {"paires": 0, "ofv_au_dessus_de_R1": 0, "pire": 0.0}
    for fam, F in FAM.items():
        note = lit(F["note"])
        rows = {r["dataset"]: r for r in note["replicates"]}
        for sc in F["sc"]:
            R = {}
            for r in range(1, 21):
                nom = f"{sc}_r{r:02d}"
                t = rows[nom]["targets"][0]
                p, i = t["param"], t["best_candidate"]
                pub = lit(F["pub"] / nom / f"cand_{i}" / f"NNPYSR_REINSERTION_{p}.json")
                app = lit(F["app"] / nom / f"cand_{i}" / f"NNPYSR_REINSERTION_{p}.json")
                refs = lit(F["app"] / nom / f"cand_{i}" / f"REFERENCES_APPARIEES_{p}.json")
                ref_fixed = lit(F["pub"] / nom / f"REF_FIXED_{p}.json")
                if app is None or refs is None:
                    R[nom] = {"statut": "absent"}
                    continue
                ok = all(pub[c] == app[c] for c in CHAMPS)
                t1["au_bit"] += ok
                if not ok:
                    t1["ecarts"].append({"jeu": nom, **{c: [pub[c], app[c]] for c in CHAMPS if pub[c] != app[c]}})
                if F["f3"] is not None and (F["f3"] / nom).exists():
                    for e in refs["essais_R1"] + refs["essais_R2"]:
                        f = lit(F["f3"] / nom / nom_f3(e["effets"]))
                        if f is None:
                            continue
                        t2["fichiers"] += 1
                        if f.get("bic") == e.get("bic") and f.get("ofv") == e.get("ofv"):
                            t2["au_bit"] += 1
                        else:
                            t2["ecarts"].append({"jeu": nom, "fichier": nom_f3(e["effets"]),
                                                 "f3": f.get("bic"), "apparie": e.get("bic")})
                for e in refs["essais_R2"]:
                    if e.get("ofv_moins_ofv_R1") is not None:
                        ctl["paires"] += 1
                        if e["ofv_moins_ofv_R1"] > 0:
                            ctl["ofv_au_dessus_de_R1"] += 1
                            ctl["pire"] = max(ctl["pire"], e["ofv_moins_ofv_R1"])
                r1 = (refs.get("R1") or {}).get("bic")
                r2 = (refs.get("R2") or {}).get("bic")
                rr = t.get("r_retenue_with_true_z", t.get("best_abs_r_with_true_z"))
                R[nom] = {"bic_avec": app["bic_avec"], "REF_FIXED": ref_fixed["bic"], "R1": r1, "R2": r2,
                          "R1_effet": (refs.get("R1") or {}).get("effets"), "r": rr,
                          "decouverte_publiee": bool(rows[nom]["success"]),
                          "decouverte_appariee": (r1 is not None and app["bic_avec"] - r1 < -SEUIL
                                                  and rr is not None and rr >= R_MIN),
                          "contre_paire": None if r2 is None else app["bic_avec"] - r2 < -SEUIL}
            # transferts relus contre R1 de la cible
            tr_pub = note["summary"][sc].get("transfer", {}).get("rows", [])
            tr = []
            for row in tr_pub:
                c = row["cible"]
                if "delta_vs_ref_cible" not in row or R.get(c, {}).get("R1") is None:
                    tr.append({**row, "apparie": None})
                    continue
                bic_t = row["delta_vs_ref_cible"] + R[c]["REF_FIXED"]
                d = bic_t - R[c]["R1"]
                tr.append({"source": row["source"], "cible": c, "publie": row["succes"],
                           "delta_vs_R1": d, "apparie": d < -SEUIL})
            ok_r = [x for x in R.values() if "bic_avec" in x]
            b = sum(1 for x in ok_r if x["decouverte_appariee"] and not x["decouverte_publiee"])
            c = sum(1 for x in ok_r if x["decouverte_publiee"] and not x["decouverte_appariee"])
            tb = sum(1 for x in tr if x.get("apparie") is True and x.get("publie") is False)
            tc = sum(1 for x in tr if x.get("apparie") is False and x.get("publie") is True)
            n_pub, n_app = sum(x["decouverte_publiee"] for x in ok_r), sum(x["decouverte_appariee"] for x in ok_r)
            t_pub = sum(1 for x in tr if x.get("publie") is True)
            t_app = sum(1 for x in tr if x.get("apparie") is True)
            out["scenarios"][sc] = {
                "n": len(ok_r),
                "decouvertes": {"publie_REF_FIXED": n_pub, "apparie_R1": n_app,
                                "gagnees": b, "perdues": c, "mcnemar_p": mcnemar(b, c)},
                "transferts": {"publie": t_pub, "apparie": t_app, "gagnes": tb, "perdus": tc,
                               "mcnemar_p": mcnemar(tb, tc), "faits": len([x for x in tr if x.get("apparie") is not None])},
                "verdict_scenario": {"publie": "PASS" if n_pub >= N_DECOUV and t_pub >= N_TRANSF else "FAIL",
                                     "apparie": "PASS" if n_app >= N_DECOUV and t_app >= N_TRANSF else "FAIL"},
                "R1_moins_REF_FIXED_IC95": ic_mediane([x["R1"] - x["REF_FIXED"] for x in ok_r if x["R1"] is not None]),
                "expression_moins_R2_IC95": ic_mediane([x["bic_avec"] - x["R2"] for x in ok_r if x["R2"] is not None]),
                "contre_paire_decouvertes": sum(1 for x in ok_r if x["contre_paire"] is True),
                "contre_paire_n": sum(1 for x in ok_r if x["contre_paire"] is not None),
                "deplaces": [k for k, x in R.items() if "bic_avec" in x and x["decouverte_appariee"] != x["decouverte_publiee"]],
                "replicats": R, "transferts_detail": tr}
    out["temoins"] = {"T1_expression_au_bit": t1, "T2_f3_au_bit": t2, "controle_emboitement": ctl}
    pub, app = lit(FAM["f1"]["pub"] / "F1b_r01/cand_8/NNPYSR_REINSERTION_V.json"), \
        lit(M / "artifacts/pillar_b_paire_appariee_temoin_defaut/F1b_r01/cand_8/NNPYSR_REINSERTION_V.json")
    out["temoins"]["T3_defaut_au_bit"] = None if app is None else all(pub[c] == app[c] for c in CHAMPS)
    resume = {sc: {k: v for k, v in e.items() if k not in ("replicats", "transferts_detail")}
              for sc, e in out["scenarios"].items()}
    print(json.dumps({"temoins": {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "ecarts"})
                                  for k, v in out["temoins"].items()}, "scenarios": resume},
                     ensure_ascii=False, indent=1, default=float))
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
