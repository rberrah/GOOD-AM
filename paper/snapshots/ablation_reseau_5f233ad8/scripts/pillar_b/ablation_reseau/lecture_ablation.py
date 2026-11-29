"""Lecture pré-enregistrée 3429f363 : par bras et scénario, puis contraste apparié contre le bras publié.

Usage : lecture_ablation.py <f1|f4|f1n60> <bras> <notation_du_bras.json> [notation_publiee.json]
Le 4e argument (ajouté le 12/11 pour le bras à 60 sujets, PREENREGISTREMENT_utilite_reseau_2026-11-12)
remplace la notation publiée de la famille ; sans lui, la lecture est celle qui a produit
ablation_reseau_resultats_2026-11-11.json (3e611db6).
clinical_use=false · research_poc_only=true
"""
import json
import math
import sys
import numpy as np

SEUIL, B, GRAINE = 6.0, 10000, 2026
M = "/nfs/scratch/berrap03/pk-digital-twin-thesis/docs/pillar_b_measurements/"
PUB = {"f1": M + "f1_n120_notation_seuil6_ff096a8d.json", "f4": M + "f4_n120_notation_seuil6_d180ebc1.json"}


def ic_mediane(x):
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(GRAINE)
    m = np.median(rng.choice(x, size=(B, len(x)), replace=True), axis=1)
    return [float(np.median(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(x)]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def lignes(js):
    return {r["dataset"]: r for r in json.load(open(js))["replicates"]}


def faux_pos(r):
    return sum(1 for t in r["targets"] if t.get("n_candidates", 0) > 0 and t.get("delta_vs_fixed") is not None
               and t["delta_vs_fixed"] <= -SEUIL)


def lire(fam, arm, js, plantes_echec=True):
    pub, ab = lignes(PUB[fam]), lignes(js)
    out = {}
    for sc in sorted({r["scenario"] for r in ab.values()}):
        noms = sorted(n for n, r in ab.items() if r["scenario"] == sc)
        S = {"reseau": [], arm: []}
        D = {"reseau": [], arm: []}
        diff, plant = [], []
        b = c = pairs = 0
        fp = {"reseau": 0, arm: 0}
        for n in noms:
            ra, rp = ab[n], pub[n]
            crash = not ra["complete"]
            if crash:
                plant.append(n)
                if not plantes_echec:
                    continue
            sa = bool(ra.get("success")) if not crash else False
            sp = bool(rp.get("success"))
            pairs += 1
            S[arm].append(sa)
            S["reseau"].append(sp)
            b += int(sa and not sp)
            c += int(sp and not sa)
            if sc == "F1c":
                fp[arm] += 0 if crash else faux_pos(ra)
                fp["reseau"] += faux_pos(rp)
                continue
            ta = ra["targets"][0] if not crash else {}
            tp = rp["targets"][0]
            D[arm].append(ta.get("delta_vs_fixed") if ta.get("n_candidates", 0) > 0 else None)
            D["reseau"].append(tp.get("delta_vs_fixed") if tp.get("n_candidates", 0) > 0 else None)
            if ta.get("bic_z") is not None and tp.get("bic_z") is not None and ta.get("n_candidates", 0) > 0 and tp.get("n_candidates", 0) > 0:
                diff.append(ta["bic_z"] - tp["bic_z"])
        p = mcnemar(b, c)
        md = ic_mediane(diff)
        if c > b and p < 0.05:
            regle = "RÉSEAU NÉCESSAIRE"
        elif b > c and p < 0.05:
            regle = "BRAS MIEUX"
        elif b + c <= 2 and (sc == "F1c" or (md is not None and abs(md[0]) < 3)):
            regle = "BRAS ÉGALE LE RÉSEAU"
        else:
            regle = "NON TRANCHÉ à 20 réplicats"
        e = {"n_paires": pairs, "succes": {k: sum(v) for k, v in S.items()},
             "discordantes": {f"{arm}_seul": b, "reseau_seul": c}, "mcnemar_p": p,
             "regle": regle, "plantages": plant}
        if sc == "F1c":
            e["faux_positifs_cibles"] = fp
        else:
            e["dBIC_median_IC95"] = {k: ic_mediane(v) for k, v in D.items()}
            e["diff_appariee_bic_retenue_IC95"] = md
        out[sc] = e
    # transferts, lus dans le résumé de score_f1
    sa, sp = json.load(open(js))["summary"], json.load(open(PUB[fam]))["summary"]
    for sc in out:
        if "transfer" in sa.get(sc, {}):
            out[sc]["transferts"] = {arm: [sa[sc]["transfer"]["n_success"], sa[sc]["transfer"]["n_done"]],
                                     "reseau": [sp[sc]["transfer"]["n_success"], sp[sc]["transfer"]["n_done"]]}
        out[sc]["verdict_score_f1"] = {arm: sa[sc]["verdict"], "reseau": sp[sc]["verdict"]}
    return out


if __name__ == "__main__":
    fam, arm, js = sys.argv[1:4]
    if len(sys.argv) > 4:
        PUB[fam] = sys.argv[4]
    res = {"echec": lire(fam, arm, js, True)}
    if any(v["plantages"] for v in res["echec"].values()):
        res["exclus"] = lire(fam, arm, js, False)
    print(json.dumps(res, ensure_ascii=False, indent=1))
