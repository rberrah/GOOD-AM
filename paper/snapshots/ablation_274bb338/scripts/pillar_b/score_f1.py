"""Notation du bras F1 contre les fichiers de vérité de B (`data/sim_f1/*_truth.json`).

Critères écrits AVANT le run (`docs/PILLAR_B_PAPER_PROTOCOL.md` §5bis, tableau F1) :

| scénario | réussite d'un réplicat |
| --- | --- |
| F1a (forme dans la liste) | −BIC_TIE_TOL ≤ BIC_z − BIC_ref ≤ BIC_TIE_TOL + k·log(nobs) |
| F1b, F1b′ = F1bp (hors liste) | BIC_z < BIC_ref − BIC_TIE_TOL, ET r(z, z_vrai) ≥ 0,9 |
| F1c (témoin) | aucune expression ne bat S0 (sans covariable) de plus de BIC_TIE_TOL |

La RÉFÉRENCE fixe (B, 12/10) porte sur les covariables AGISSANTES seulement :
- F1a : la forme vraie elle-même, Emax sur CRCL, donc pas de recherche ni de biais de sélection ;
- F1b : la meilleure de 4 formes × {WT, HT_M, SEX} ;
- F1bp : la meilleure de 4 formes sur AGE.
C'est un avantage d'oracle donné aux formes fixes, conservateur pour une conclusion positive. Le
balayage complet (28 ajustements) aurait un champion non facturé pour sa sélection.

On ne lit PAS le drapeau `retenue` de la réinsertion : il répond à « bat-elle le modèle SANS la
forme ? », pas à « bat-elle la référence fixe ? ». La notation compare `bic_avec` elle-même.

Seuils de scénario : 18/20 en F1a et F1c ; 14/20 en F1b et F1b′, et 12/20 au transfert.

Ce script NE DÉCIDE PAS d'un résultat partiel : un réplicat dont une pièce manque (découverte,
réinsertion, forme fixe) est compté `incomplet`, et un scénario n'a de verdict que si ses 20
réplicats sont complets. Le niveau découverte (r avec le z vrai, arrêt du réseau) se rapporte même
quand la réinsertion manque, sous un nom qui le dit.

Entrées, par jeu `<scénario>_r<nn>` :
- `<f1_dir>/<jeu>_truth.json` (B) ;
- `<disc_root>/<jeu>/NNPYSR_CANDIDATES_<P>.json` (couche de découverte, O) ;
- `<disc_root>/<jeu>/cand_<i>/NNPYSR_REINSERTION_<P>.json` (réinsertion, B) ;
- `<disc_root>/<jeu>/REF_FIXED_<P>.json` (référence fixe, B ; clés `bic`, `covariate`, `shape`,
  `n_fits`), absente en F1c, où la référence est S0 (`bic_sans` de la réinsertion) ;
- `<disc_root>/<jeu>/transfer_<i>/NNPYSR_REINSERTION_<P>.json` pour le transfert ;
- `<disc_root>/<jeu>/oracle/NNPYSR_REINSERTION_<P>.json` : le z VRAI réinséré (B), plafond
  d'interprétation descriptif, sans effet sur le verdict.

clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BIC_TIE_TOL = 10.0
#: Seuil d'une découverte et d'un transfert. 10 au protocole d'origine ; `--seuil-decouverte` le change
#: (propriétaire, 2026-11-07), et la non-infériorité de F1a garde BIC_TIE_TOL.
SEUIL_DECOUVERTE = BIC_TIE_TOL
#: Re-notation d'un run à l'ancienne pénalité : log(n_obs) − log(sujets) retiré par coefficient et constante.
D_PENALITE = 0.0
R_MIN = 0.9
MAX_COMPLEXITY = 15
# ⚠️ LA BOUCLE DU RÉSUMÉ ITÈRE SUR CE DICTIONNAIRE : un scénario qui n'y figure pas est SCORÉ
# réplicat par réplicat puis ABSENT du résumé, sans verdict, sans compte, et sans un mot. Le
# garde-fou de `main` refuse désormais ce cas au lieu de le taire.
# F1d et F1e : seuils de F1b (14 sur 20, transfert 12), parce que le pré-enregistrement du
# 2026-11-02 le dit — « Critères de F1d et F1e : ceux de F1b » (RESULTATS_v1.6.md).
THRESHOLDS = {"F1a": 18, "F1b": 14, "F1bp": 14, "F1c": 18,  # F1bp = F1b′ (seuil), nom des fichiers de B
              "F1d": 14, "F1e": 14,
              # F4 (modèle pédiatrique publié) : les seuils de F1b, pré-enregistrés le 2026-11-08
              # (PREENREGISTREMENT_v168_m7_et_F4_2026-11-08.json), et lus seulement sur les
              # scénarios que la qualification par l'oracle a retenus.
              "F4a": 14, "F4b": 14}
TRANSFER_THRESHOLD = 12
#: LES SCÉNARIOS SANS EXIGENCE DE TRANSFERT, et la RAISON plutôt que la liste des autres.
#: F1a parce que sa vérité EST la forme fixe : oracle et référence sont le même modèle, et il se
#: juge en non-infériorité. F1c parce qu'il n'a aucun effet — il n'y a rien à transférer.
#: Tout le reste est un composite hors bibliothèque et DOIT transférer (≥ TRANSFER_THRESHOLD/20).
#: ⚠️ Écrit en `sc in ("F1b", "F1bp")` à TROIS endroits, ce test aurait donné à F1d et F1e un
#: verdict sur la réinsertion SEULE, alors que leur pré-enregistrement exige le transfert.
SANS_TRANSFERT = {"F1a", "F1c"}


def _load(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _targets(truth: dict[str, Any]) -> list[str]:
    cible = truth.get("cible")
    if cible:
        return [cible] if isinstance(cible, str) else list(cible)
    return ["CL", "V"]   # F1c : aucun effet vrai, on cherche sur les deux


def _true_z(truth: dict[str, Any]) -> np.ndarray | None:
    z = truth.get("z_vrai_par_sujet")
    return None if z is None else np.asarray(z, dtype=float)


def score_dataset(name: str, truth: dict[str, Any], disc_dir: Path, data_csv: Path | None,
                  two_sigma: float | None = None) -> dict[str, Any]:
    from pkdt.pillar_b.discovery import evaluate_expression

    row: dict[str, Any] = {"dataset": name, "scenario": truth["scenario"], "complete": True}
    zt = _true_z(truth)
    per_target = []
    for p in _targets(truth):
        cj = _load(disc_dir / f"NNPYSR_CANDIDATES_{p}.json")
        t: dict[str, Any] = {"param": p}
        if cj is None:
            t["status"] = "découverte absente"
            row["complete"] = False
            per_target.append(t)
            continue
        t["nn_cv_r2"] = cj.get("nn_cv_r2")
        t["stopped"] = cj.get("stopped")
        # Une expression sans aucune covariable (constante) n'est pas une candidate : la couche la
        # rejette depuis le 12/10, mais les sorties antérieures la portaient avec des z de ±1 fabriqués
        # par une standardisation sur un écart-type de 7e-18. La réinsertion les a refusées à raison.
        cands = [(i, c) for i, c in enumerate(cj["candidates"])
                 if "rejected" not in c and c["complexity"] <= MAX_COMPLEXITY
                 and any(cov in c["equation"] for cov in cj["covariates"])]
        t["n_candidates"] = len(cands)
        # Niveau découverte : la meilleure corrélation d'une candidate avec le z VRAI, sujet par sujet.
        r_par_cand: dict[int, float] = {}
        if zt is not None and cands and data_csv is not None and data_csv.exists():
            df = _subject_table(data_csv, cj["covariates"])
            for i, c in cands:
                z = evaluate_expression(c["equation"], df, cj["covariates"])
                if len(z) == len(zt) and np.std(z) > 0:
                    r_par_cand[i] = abs(float(np.corrcoef(z, zt)[0, 1]))
            t["best_abs_r_with_true_z"] = max(r_par_cand.values()) if r_par_cand else None
        # Niveau réinsertion : la meilleure candidate retenue par B, contre la meilleure forme fixe.
        reins = {i: _load(disc_dir / f"cand_{i}" / f"NNPYSR_REINSERTION_{p}.json") for i, _ in cands}
        is_null = truth["scenario"] == "F1c"
        fixed = None if is_null else _load(disc_dir / f"REF_FIXED_{p}.json")
        if cands and ((fixed is None and not is_null) or any(v is None for v in reins.values())):
            t["status"] = "réinsertion ou forme fixe absente"
            row["complete"] = False
        elif cands:
            invalid = [i for i, v in reins.items() if "repli" in str(v.get("base_utilisable", ""))]
            if invalid:
                t["status"] = f"décision sur l'ancien drapeau (base_utilisable = repli) : candidates {invalid}"
                row["complete"] = False
            for v in reins.values():
                v["bic_avec"] -= D_PENALITE * (1 + (v.get("k_constants") or 0))
            if fixed is not None:
                fixed["bic"] -= D_PENALITE
            best = min(reins.items(), key=lambda kv: kv[1]["bic_avec"])
            t["best_candidate"] = best[0]
            # ⚠️ Le critère r ≥ R_MIN porte sur l'expression RETENUE (meilleur BIC), pas sur la
            # candidate la plus corrélée du front : les deux diffèrent (F1b_r01 : retenue cand_7,
            # r = 0,991 ; la plus corrélée cand_10, r = 0,9965). Corrigé le 12/10 ; recalculé sur les
            # 60 réplicats à effet, aucun verdict ne change (retenues ≥ 0,911).
            t["r_retenue_with_true_z"] = r_par_cand.get(best[0])
            t["bic_z"] = best[1]["bic_avec"]
            # F1c : la référence est S0 lui-même (aucune covariable n'agit), lu dans la même réinsertion.
            t["bic_ref"] = best[1]["bic_sans"] if is_null else fixed["bic"]
            t["ref"] = "S0_sans_covariable" if is_null else {k: fixed.get(k) for k in ("covariate", "shape", "n_fits")}
            t["delta_vs_fixed"] = best[1]["bic_avec"] - t["bic_ref"]
            # Descriptifs, sans effet sur le verdict : la difficulté de la référence (son gain sur S0)
            # et la part du chemin parcourue entre la forme fixe et l'ORACLE (z vrai réinséré, B).
            # L'oracle est indisponible à la couche par construction : c'est un PLAFOND
            # d'interprétation, jamais un concurrent.
            if fixed is not None and fixed.get("bic_s0") is not None:
                t["ref_gain_over_s0"] = fixed["bic_s0"] - fixed["bic"]
                t["ref_below_tie_tol"] = t["ref_gain_over_s0"] < BIC_TIE_TOL
            oracle = _load(disc_dir / "oracle" / f"NNPYSR_REINSERTION_{p}.json")
            if truth["scenario"] == "F1a":
                # Sans objet par construction : la vérité de F1a EST la forme fixe, donc oracle et
                # référence sont le même modèle et leur écart n'est que du bruit (B, 12/10 : médiane
                # 0,77, intervalle [−4,79 ; +5,80]). Ce n'est pas un échec : F1a se juge en
                # non-infériorité.
                t["fraction_of_gap_to_oracle"] = "sans objet : la vérité de F1a est la forme fixe"
            elif oracle is not None and not is_null:
                gap = t["bic_ref"] - (oracle["bic_avec"] - D_PENALITE)
                t["oracle_bic"] = oracle["bic_avec"] - D_PENALITE
                t["fraction_of_gap_to_oracle"] = ((t["bic_ref"] - best[1]["bic_avec"]) / gap) if gap > 0 else None
            # Ce que la facturation des constantes a coûté, lu dans la sortie de la réinsertion.
            nc = best[1].get("delta_bic_si_constantes_non_facturees")
            t["charge_constants"] = (best[1]["delta_bic"] - nc) if nc is not None else None
            t["indecidable"] = bool(best[1].get("decision_indecidable"))
        per_target.append(t)
    row["targets"] = per_target
    row["success"] = _success(truth["scenario"], per_target) if row["complete"] else None
    if per_target and truth["scenario"] != "F1c":
        row["near_threshold"] = _near_threshold(truth["scenario"], per_target[0], two_sigma)
    return row


def _subject_table(data_csv: Path, covs: list[str]) -> pd.DataFrame:
    df = pd.read_csv(data_csv)
    idc = "ID" if "ID" in df.columns else "subject_id"
    return df.groupby(idc, sort=True)[covs].first().reset_index(drop=True)


def _noise_2sigma(f1_root: Path) -> float | None:
    """2σ du bruit ENTRE GRAINES, mis en commun (B, `artifacts/pillar_b_f1/BRUIT_GRAINES.json`)."""
    b = _load(f1_root / "BRUIT_GRAINES.json")
    if not b:
        return None
    for k in ("seuil_2_sigma", "deux_sigma", "two_sigma"):
        if k in b:
            return float(b[k])
    sd = b.get("sd_bic_mise_en_commun") or b.get("pooled_sd")
    return 2.0 * float(sd) if sd is not None else None


def _near_threshold(scenario: str, t: dict[str, Any], two_sigma: float | None) -> bool | None:
    """Le réplicat est-il à moins de 2σ d'une BORNE de décision ? Alors son verdict peut basculer
    avec la graine, et le protocole le rejoue sur 3 graines. Ce n'est pas un « indécidable » qui
    annule : sur F1a, une forme dans le bruit de la référence est précisément un SUCCÈS."""
    d = t.get("delta_vs_fixed")
    if d is None or two_sigma is None:
        return None
    if scenario == "F1a":
        hi = BIC_TIE_TOL + (t.get("charge_constants") or 0.0)
        return abs(d + BIC_TIE_TOL) < two_sigma or abs(d - hi) < two_sigma
    return abs(d + BIC_TIE_TOL) < two_sigma


def _success(scenario: str, targets: list[dict[str, Any]]) -> bool | None:
    if scenario == "F1c":
        # Un témoin réussit si AUCUNE expression n'est retenue : soit la chaîne s'est arrêtée, soit
        # aucune candidate ne bat la forme fixe de plus de BIC_TIE_TOL.
        return all(t.get("n_candidates", 0) == 0 or t.get("delta_vs_fixed", 0.0) > -SEUIL_DECOUVERTE for t in targets)
    t = targets[0]
    if t.get("n_candidates", 0) == 0:
        return False
    d = t.get("delta_vs_fixed")
    if d is None:
        return None
    if scenario == "F1a":
        # Non-infériorité bilatérale, mais la borne SUPÉRIEURE ajoute ce que la facturation coûte
        # mécaniquement (k·log nobs) : une redécouverte exacte porte plus de constantes et paie ce
        # prix à vraisemblance égale (B, 12/10). La borne inférieure reste −BIC_TIE_TOL.
        charge = t.get("charge_constants") or 0.0
        return -BIC_TIE_TOL <= d <= BIC_TIE_TOL + charge
    # L'expression RETENUE ; repli sur le maximum du front pour les notations écrites avant le
    # 12/10, qui ne portent pas le champ (sans effet mesuré : voir `r_retenue_with_true_z`).
    r = t.get("r_retenue_with_true_z", t.get("best_abs_r_with_true_z"))
    return bool(d < -SEUIL_DECOUVERTE and r is not None and r >= R_MIN)


def _transfer(root: Path, sc: str) -> dict[str, Any]:
    """Réplicat par réplicat : le transfert r → r+1 bat-il la référence de r+1 de plus de BIC_TIE_TOL ?"""
    rows, n_done, n_ok = [], 0, 0
    for r in range(1, 21):
        dst = root / f"{sc}_r{(r % 20) + 1:02d}"
        fs = sorted(dst.glob("transfer_*/NNPYSR_REINSERTION_*.json"))
        if not fs:
            rows.append({"source": f"{sc}_r{r:02d}", "cible": dst.name, "statut": "non fait"})
            continue
        rein = _load(fs[0])
        param = fs[0].name.replace("NNPYSR_REINSERTION_", "").replace(".json", "")
        ref = _load(dst / f"REF_FIXED_{param}.json")
        if rein is None or ref is None or "repli" in str(rein.get("base_utilisable", "")):
            rows.append({"source": f"{sc}_r{r:02d}", "cible": dst.name, "statut": "pièce manquante ou décision non valide"})
            continue
        n_done += 1
        d = rein["bic_avec"] - ref["bic"]
        ok = d < -SEUIL_DECOUVERTE
        n_ok += int(ok)
        rows.append({"source": f"{sc}_r{r:02d}", "cible": dst.name, "delta_vs_ref_cible": d, "succes": ok})
    return {"n_done": n_done, "n_success": n_ok, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--f1-dir", default="data/sim_f1")
    ap.add_argument("--disc-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seuil-decouverte", type=float, default=BIC_TIE_TOL)
    ap.add_argument("--d-penalite", type=float, default=0.0,
                    help="log(n_obs) - log(sujets), pour re-noter un run à l'ancienne pénalité")
    a = ap.parse_args()
    global SEUIL_DECOUVERTE, D_PENALITE
    SEUIL_DECOUVERTE, D_PENALITE = a.seuil_decouverte, a.d_penalite
    f1 = Path(a.f1_dir)
    rows = []
    two_sigma = _noise_2sigma(Path(a.disc_root))
    for tp in sorted(f1.glob("*_truth.json")):
        name = tp.name.replace("_truth.json", "")
        truth = json.loads(tp.read_text(encoding="utf-8"))
        rows.append(score_dataset(name, truth, Path(a.disc_root) / name, f1 / f"{name}.csv", two_sigma))
    # Un scénario TROUVÉ SUR LE DISQUE mais sans seuil déclaré ne doit pas disparaître en silence :
    # ses réplicats sont notés ci-dessus, et la boucle du résumé ne les verrait jamais.
    sans_seuil = sorted({r["scenario"] for r in rows} - set(THRESHOLDS))
    if sans_seuil:
        raise SystemExit(
            f"REFUS : {sans_seuil} présent(s) dans {f1} sans seuil dans THRESHOLDS. Leurs réplicats "
            "seraient notés puis absents du résumé, sans verdict ni compte. Déclarer le seuil "
            "pré-enregistré du scénario, ou retirer ses jeux.")
    summary = {}
    for sc, thr in THRESHOLDS.items():
        rs = [r for r in rows if r["scenario"] == sc]
        complete = [r for r in rs if r["complete"] and r["success"] is not None]
        n_ok = sum(1 for r in complete if r["success"])
        near = sum(1 for r in complete if r.get("near_threshold"))
        verdict = ("PASS" if n_ok >= thr else "FAIL") if len(complete) == len(rs) == 20 else "INCOMPLET"
        # Fragile si les réplicats proches d'une borne suffisent à faire basculer le verdict.
        if verdict in ("PASS", "FAIL") and ((verdict == "PASS" and n_ok - near < thr) or (verdict == "FAIL" and n_ok + near >= thr)):
            verdict += " — FRAGILE : rejouer sur 3 graines les réplicats proches d'une borne"
        entry = {"n_replicates": len(rs), "n_complete": len(complete), "n_success": n_ok,
                 "n_near_threshold": near, "threshold": thr}
        # Les scénarios hors bibliothèque exigent AUSSI le transfert (≥ 12/20) : la meilleure
        # candidate de r, figée, réinsérée sur le S0 de r+1, doit battre la référence de r+1 de
        # plus de BIC_TIE_TOL.
        if sc not in SANS_TRANSFERT:
            tr = _transfer(Path(a.disc_root), sc)
            entry["transfer"] = tr
            if verdict.startswith(("PASS", "FAIL")):
                if tr["n_done"] < 20:
                    verdict = f"{verdict.split(' ')[0]} SUR LA RÉINSERTION — transfert {tr['n_done']}/20 fait, verdict F1 incomplet"
                else:
                    ok = n_ok >= thr and tr["n_success"] >= TRANSFER_THRESHOLD
                    verdict = ("PASS" if ok else "FAIL") + f" (réinsertion {n_ok}/20, transfert {tr['n_success']}/20)"
        entry["verdict"] = verdict
        summary[sc] = entry
    out = {"clinical_use": False, "research_poc_only": True, "criteria": {
        "BIC_TIE_TOL": BIC_TIE_TOL, "seuil_decouverte": SEUIL_DECOUVERTE, "d_penalite": D_PENALITE, "R_MIN": R_MIN, "MAX_COMPLEXITY": MAX_COMPLEXITY,
        "thresholds": THRESHOLDS, "transfer_threshold": TRANSFER_THRESHOLD, "noise_two_sigma": two_sigma,
        "written_before_run": "docs/PILLAR_B_PAPER_PROTOCOL.md §5bis"}, "summary": summary, "replicates": rows}
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
