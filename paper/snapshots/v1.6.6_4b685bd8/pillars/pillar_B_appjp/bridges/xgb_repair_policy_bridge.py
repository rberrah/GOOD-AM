#!/usr/bin/env python3
"""
xgb_repair_policy_bridge.py — LA POLITIQUE DE RÉPARATION : un fit → une loi sur les 16 structures.

CE QUE CE PONT N'EST PAS. Ce n'est pas l'adjudicateur (`xgb_adjudicator_bridge.py`), qui répond en
BINAIRE « ce candidat est-il la vérité ? » et qu'il faut donc interroger une fois par candidat déjà
ajusté — c'est-à-dire après avoir payé les seize. Ce n'est pas non plus le proposeur
(`xgb_profile_structure_bridge.py`), qui devine la structure sur la seule forme des données, sans
aucun fit : sa précision hors échantillon mesurée est de **0,125** (rapport du 25 juin, 40 jeux
tenus à l'écart), soit à peine mieux que le hasard à 1/16.

CE QUE C'EST. Le modèle multiclasse de la BOUCLE : on lui donne les diagnostics d'UN ajustement
qu'on vient de payer, il rend une loi de probabilité sur les seize structures. La boucle en tire
deux choses — « garde ce que tu vois » (l'argmax est le candidat courant) ou « essaie plutôt
celle-ci ». C'est l'architecture de la v0.7.8.2 (`sequential_exact_truth_rate = 0.6125` pour
**4,0 ajustements** en moyenne), et c'est la seule qui coûte quatre fits au lieu de seize.

⚠️ ENCODAGE : DEUX VALEURS MANQUANTES DIFFÉRENTES, ET LES CONFONDRE FAUSSE TOUT.
Une colonne NUMÉRIQUE absente vaut `-999999` — c'est le sentinelle avec lequel le modèle a été
entraîné. Une colonne INDICATRICE absente (`candidate=2cmt_lag_Ffix` quand le candidat est autre)
vaut **0** : ce n'est pas une donnée manquante, c'est un « non » parfaitement connu. Les remplir
toutes deux à `-999999` — ce que ferait un `reindex().fillna()` naïf — dirait au modèle que le
candidat courant est inconnu, sur la variable qui porte le plus d'information de la table.

Contrat :
  entrée : --candidates <csv, une ligne par ajustement déjà payé> --response <json>
           [--model <joblib>] [--profile <json du proposeur>]
  sortie : {"status", "classes", "rows":[{"candidate","argmax","proba":{structure: p}}],
            "model_version", "temperature"}
Research-only. clinical_use=false.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Mêmes listes que `scripts/pillar_b/train_repair_policy.py` — toute divergence casse le contrat
# entraînement ↔ inférence en silence, ce que `test/train_serve_contract.jl` doit interdire.
CATEGORICAL = ["candidate", "tested_structure", "tested_absorption", "tested_distribution",
               "tested_elimination", "regime", "residual_error_model"]


def _repo_root() -> Path:
    for start in (Path(__file__).parent, Path(__file__).resolve().parent):
        for p in [start, *start.parents]:
            if (p / "pyproject.toml").exists() and (p / "contracts").is_dir():
                return p
    return Path(__file__).resolve().parents[3]


REPO = _repo_root()
# La politique déployée est celle entraînée sur le KB v8 — le premier produit sous un critère qui
# ne récompense plus les directions non identifiées (correction du plancher de Laplace, 2026-08-26).
# Les KB antérieurs portent des BIC gonflés : une politique entraînée dessus apprend le biais.
DEFAULT_MODEL = REPO / "artifacts/pillar_b_adjudicator/repair_policy_v8.joblib"

#: L'EMPREINTE DU MODELE REELLEMENT CHARGE, pas du chemin demande (ligne 4 de la liste de gel).
#: ⚠️ POURQUOI LE FICHIER ET PAS LE CHEMIN. Les trois .joblib ne sont PAS suivis par git : deux
#: arbres de travail peuvent presenter le MEME chemin et deux contenus, et un resultat ne nommait
#: alors pas le modele qui l'a produit. Le 2026-10-24 le code de KB v8 lui-meme s'est revele perdu
#: faute d'avoir ete commite ; un artefact qui ne porte pas l'empreinte de son producteur est la
#: meme classe de defaut. Lu sur le fichier OUVERT par joblib, apres qu'il a reussi.
def _empreinte(p) -> str:
    import hashlib
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except Exception as exc:        # jamais une empreinte plausible : on dit qu'on ne sait pas
        return f"illisible: {exc}"



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--profile", default="", help="JSON du proposeur (features prof_ + géométrie)")
    args = ap.parse_args()

    out = Path(args.response)
    out.parent.mkdir(parents=True, exist_ok=True)

    def emit(payload: dict) -> int:
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0

    mp = Path(args.model)
    if not mp.exists():
        return emit({"status": "skipped",
                     "note": f"aucune politique en {mp} — la boucle doit se replier sur le BIC"})
    try:
        import joblib
        import numpy as np
        import pandas as pd
    except Exception as exc:
        return emit({"status": "skipped", "note": f"import échoué: {exc}"})

    try:
        b = joblib.load(mp)
        model, feats, classes = b["model"], b["feature_columns"], b["classes"]
        temp = float(b.get("temperature", 1.0) or 1.0)
    except Exception as exc:
        return emit({"status": "skipped", "note": f"chargement du modèle échoué: {exc}"})

    try:
        cand = pd.read_csv(args.candidates, low_memory=False)
    except Exception as exc:
        return emit({"status": "error", "note": f"lecture des candidats échouée: {exc}"})
    if "candidate" not in cand.columns:
        return emit({"status": "error", "note": "colonne 'candidate' absente du CSV"})

    if args.profile and Path(args.profile).exists():
        try:
            pr = json.loads(Path(args.profile).read_text())
            # Les ~300 colonnes de profil sont ajoutées EN UNE FOIS. Les insérer une à une
            # (`cand[k] = v`) déclenchait un PerformanceWarning pandas par colonne : 440 lignes
            # par appel dans le journal du pilier, qui noyaient la progression de M2 au point
            # qu'on ne pouvait plus y lire quel candidat était en cours.
            # `exposure_linearity` entre ici aussi : le classeur d'élimination de la
            # conception factorisée en a besoin, et la politique s'en sert depuis le
            # réentraînement. Le bloc est écrit par le pont de M1, sur le CSV brut.
            extra = {k: v for block in ("profile_features", "design_geometry", "exposure_linearity")
                     for k, v in (pr.get(block) or {}).items()
                     if isinstance(v, (int, float)) and k not in cand.columns}
            if extra:
                cand = pd.concat([cand, pd.DataFrame({k: [v] * len(cand) for k, v in extra.items()},
                                                     index=cand.index)], axis=1)
        except Exception as exc:
            return emit({"status": "error", "note": f"lecture du profil échouée: {exc}"})

    # ── Reconstruction du vecteur, indicatrices d'abord ─────────────────────────────────────────
    onehot = {}
    for c in CATEGORICAL:
        if c not in cand.columns:
            continue
        col = cand[c].astype(str)
        for f in feats:
            if f.startswith(c + "="):
                onehot[f] = (col == f[len(c) + 1:]).astype("float32").to_numpy()

    num_feats = [f for f in feats if f not in onehot]
    X = cand.reindex(columns=num_feats).apply(pd.to_numeric, errors="coerce")
    absentes = int(X.isna().all().sum())
    if absentes > 0.5 * len(feats):
        return emit({"status": "skipped",
                     "note": f"{absentes}/{len(feats)} features numériques absentes — repli BIC"})
    X = X.fillna(-999999.0).clip(-1e6, 1e6)
    for f, v in onehot.items():
        X[f] = v                      # indicatrice absente = 0, JAMAIS -999999
    X = X.reindex(columns=feats).astype("float32")

    try:
        p = model.predict_proba(X)
    except Exception as exc:
        return emit({"status": "error", "note": f"prédiction échouée: {exc}"})

    # Calibration en température : p ∝ p^(1/T). Monotone, donc elle ne change ni l'argmax ni
    # l'ordre — elle rend seulement les probabilités lisibles comme des probabilités.
    if temp and temp > 0 and abs(temp - 1.0) > 1e-9:
        q = np.power(np.clip(p, 1e-12, 1.0), 1.0 / temp)
        p = q / q.sum(axis=1, keepdims=True)

    rows = []
    for i in range(len(cand)):
        d = {c: float(p[i, j]) for j, c in enumerate(classes)}
        rows.append({"candidate": str(cand["candidate"].iloc[i]),
                     "argmax": classes[int(np.argmax(p[i]))],
                     "proba": d})
    return emit({"status": "ok", "classes": list(classes), "rows": rows,
                 "model_path": str(mp), "model_sha256": _empreinte(mp),
                 "temperature": temp, "n_features": len(feats),
                 "model_version": str(b.get("version", mp.stem)),
                 "n_onehot_rebuilt": len(onehot)})


if __name__ == "__main__":
    raise SystemExit(main())
