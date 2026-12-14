#!/usr/bin/env python3
"""
xgb_adjudicator_bridge.py — l'ADJUDICATEUR : score des candidats DÉJÀ AJUSTÉS.

Le proposeur (`xgb_profile_structure_bridge.py`) est découplé du fit : il ne voit que la forme des
données et ne peut donc que PRIORISER. L'adjudicateur, lui, répond à *« ce candidat testé est-il la
vraie structure ? »* en lisant ses **diagnostics de fit** (BIC, RSE, CWRES, ω, covariance). Il exige
par construction un candidat déjà ajusté — c'est la circularité de la v0.7.8 : hors ligne elle était
masquée par une table de 2560 fits pré-calculés, en production il faut avoir payé les fits.

D'où le placement côté Julia (`adjudicate_structure`, stages.jl) : APRÈS la boucle de fits, seul
endroit où les diagnostics des N candidats coexistent.

═══ ÉTAT : AUCUNE POLITIQUE DÉPLOYABLE N'EXISTE ENCORE ═══
`sequential_policy_v078.pkl` **ne peut pas** être branché ici :
  · 69 de ses 522 features n'existent que dans le simulateur (`scenario_id`, `design_name`,
    `parameter_scenario_name` — qui encode le régime paramétrique de la VÉRITÉ…) ;
  · pire, ses `design_*_proxy` et leurs 65 interactions — rang 2, 5 et 7 de l'importance — sont
    fabriquées par regex sur ces mêmes métadonnées et tombent toutes à 0 sur données réelles ;
  · ses diagnostics d'entraînement viennent de fits **nlmixr2/R**, pas du SAEM Julia de déploiement.
Ce pont renvoie donc `status="skipped"` tant qu'un modèle réentraîné sur le KB Julia n'est pas
fourni via `--model`. Le repli côté Julia (`_select_structure` : BIC, gate en départage d'ex æquo)
reste actif, conformément à l'invariant §5.1 du roadmap — un repli assumé et tracé, jamais une
dégradation silencieuse.

Contrat :
  entrée : --candidates <csv des candidats ajustés> [--profile <json du proposeur>] --response <json>
           [--model <joblib réentraîné sur le KB Julia>]
  sortie : {"status", "scores":{candidat: p}, "selected", "model_version"}
Research-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _repo_root() -> Path:
    for start in (Path(__file__).parent, Path(__file__).resolve().parent):
        for p in [start, *start.parents]:
            if (p / "pyproject.toml").exists() and (p / "contracts").is_dir():
                return p
    return Path(__file__).resolve().parents[3]


REPO = _repo_root()
# Emplacement conventionnel du modèle réentraîné (étape 3c du roadmap). Absent pour l'instant.
DEFAULT_MODEL = REPO / "artifacts/pillar_b_adjudicator/adjudicator_julia_kb.joblib"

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
    ap.add_argument("--candidates", required=True, help="CSV: une ligne par candidat ajusté")
    ap.add_argument("--profile", default="", help="JSON du proposeur (features prof_ + géométrie)")
    ap.add_argument("--response", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    args = ap.parse_args()

    out = Path(args.response)
    out.parent.mkdir(parents=True, exist_ok=True)

    def emit(payload: dict) -> int:
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0

    mp = Path(args.model)
    if not mp.exists():
        return emit({
            "status": "skipped",
            "note": (f"aucune politique déployable en {mp}. L'artefact v0.7.8.2 n'est PAS "
                     "utilisable ici (69/522 features de simulation, proxies de design par regex, "
                     "diagnostics nlmixr2). Réentraîner sur le KB Julia — roadmap étape 3c."),
        })

    try:
        import joblib
        import numpy as np
        import pandas as pd
    except Exception as exc:
        return emit({"status": "skipped", "note": f"import failed: {exc}"})

    try:
        bundle = joblib.load(mp)
        models = bundle["models"] if "models" in bundle else [bundle["model"]]
        feats = bundle["feature_columns"] if "feature_columns" in bundle else bundle["features"]
    except Exception as exc:
        return emit({"status": "skipped", "note": f"chargement modèle échoué: {exc}"})

    try:
        cand = pd.read_csv(args.candidates)
    except Exception as exc:
        return emit({"status": "error", "note": f"lecture des candidats échouée: {exc}"})
    if "candidate" not in cand.columns:
        return emit({"status": "error", "note": "colonne 'candidate' absente du CSV"})

    # Les features de profil et la géométrie sont CONSTANTES par jeu : on les diffuse sur chaque
    # ligne de candidat, exactement comme la table d'entraînement les portait.
    if args.profile and Path(args.profile).exists():
        try:
            pr = json.loads(Path(args.profile).read_text())
            for block in ("profile_features", "design_geometry"):
                for k, v in (pr.get(block) or {}).items():
                    if isinstance(v, (int, float)) and k not in cand.columns:
                        cand[k] = v
        except Exception as exc:
            return emit({"status": "error", "note": f"lecture du profil échouée: {exc}"})

    X = cand.reindex(columns=feats)
    n_missing = int(X.isna().all().sum())
    if n_missing > 0.5 * len(feats):
        # Plus de la moitié du vecteur absente ⟹ le modèle serait évalué hors distribution.
        # Mieux vaut un repli tracé qu'un score sans signification.
        return emit({"status": "skipped",
                     "note": f"{n_missing}/{len(feats)} features absentes — repli BIC"})
    X = X.apply(pd.to_numeric, errors="coerce").fillna(-999999.0).clip(-1e6, 1e6).astype("float32")

    try:
        proba = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
    except Exception as exc:
        return emit({"status": "error", "note": f"predict_proba échoué: {exc}"})

    scores = {str(c): float(round(p, 6)) for c, p in zip(cand["candidate"], proba)}
    best = max(scores, key=scores.get)
    return emit({"status": "ok", "scores": scores, "selected": best,
                 "model_path": str(mp), "model_sha256": _empreinte(mp),
                 "n_features_missing": n_missing,
                 "model_version": str(bundle.get("version", mp.name))})


if __name__ == "__main__":
    raise SystemExit(main())
