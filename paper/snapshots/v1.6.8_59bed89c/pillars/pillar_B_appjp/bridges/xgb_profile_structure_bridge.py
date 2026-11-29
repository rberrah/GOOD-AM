#!/usr/bin/env python3
"""
xgb_profile_structure_bridge.py — proposeur de structure, découplé du fit (S0).

Remplace `xgb_structural_bridge.py`, qui RÉ-ENTRAÎNAIT un XGBoost à chaque appel sur 9 features
de forme et 4 structures. Ici on charge le classifieur **persisté** de la fondation v0.7.8 :

    artifacts/pillar_b_structural_xgb/corpus_v1/proposeur_v1_9543f2fa.joblib
      · features = les 279 colonnes `prof_` de l'extracteur v0.7.8 (ordre verrouillé)
      · labels   = les 16 structures du treillis, `absorption__distribution__elimination`

Il est **découplé du fit** : les 279 features se calculent sur le CSV brut (aucun SAEM), donc il
peut proposer un ORDRE DE PRIORITÉ avant le premier fit. C'est un PROPOSEUR, pas un arbitre :
l'arbitrage revient à l'adjudicateur qui, lui, voit les diagnostics des candidats ajustés.

Émet aussi les features de GÉOMÉTRIE DE DESIGN calculées honnêtement depuis les temps de
prélèvement (cf. `design_geometry.py`) : l'adjudicateur en aval en a besoin, et la v0.7.4 les
fabriquait par regex sur les métadonnées de simulation — non reproductible sur données réelles.

Contrat (inchangé, pour rester compatible avec `xgb_select_structure` côté Julia) :
  entrée : --dataset <csv> --dv_scale <f> --response <json>
  sortie : {"status","selected","ranking":[{"structure","prob"}...],
            "profile_features":{...}, "design_geometry":{...}, "exposure_linearity":{...},
            "n_subjects", "model_version"}
Research-only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

def _repo_root() -> Path:
    """`pillars/pillar_B_appjp/bridges` est un LIEN vers `src/pkdt/pillar_b/bridges` : un
    `parents[n]` sur le chemin résolu tombe dans `src/`. On remonte donc jusqu'au marqueur."""
    for start in (Path(__file__).parent, Path(__file__).resolve().parent):
        for p in [start, *start.parents]:
            if (p / "pyproject.toml").exists() and (p / "contracts").is_dir():
                return p
    return Path(__file__).resolve().parents[3]


REPO = _repo_root()
EXTRACTOR = REPO / "pillars/pillar_B_appjp/structural_discovery/scripts/add_loglinear_profile_features_v078.py"
DEFAULT_MODEL = REPO / "artifacts/pillar_b_structural_xgb/corpus_v1/proposeur_v1_9543f2fa.joblib"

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


# Étiquettes du classifieur (`absorption__distribution__elimination`) → noms `PK_MODELS` Julia.
# Les 16 doivent être présentes : une étiquette non mappée serait silencieusement perdue côté
# Julia (`XGB_TO_MODEL`), ce qui est exactement le goulot qui limitait le pont à 4 structures.
LABEL_TO_JULIA = {
    "fo__1cpt__linear": "1cmt_oral_Ffix",
    "fo__2cpt__linear": "2cmt_oral_Ffix",
    "fo__1cpt__mm": "1cmt_fo_mm_Ffix",
    "fo__2cpt__mm": "2cmt_fo_mm_Ffix",
    "lag__1cpt__linear": "1cmt_lag_Ffix",
    "lag__2cpt__linear": "2cmt_lag_Ffix",
    "lag__1cpt__mm": "1cmt_lag_mm_Ffix",
    "lag__2cpt__mm": "2cmt_lag_mm_Ffix",
    "transit__1cpt__linear": "1cmt_transit_Ffix",
    "transit__2cpt__linear": "2cmt_transit_Ffix",
    "transit__1cpt__mm": "1cmt_transit_mm_Ffix",
    "transit__2cpt__mm": "2cmt_transit_mm_Ffix",
    "zero__1cpt__linear": "1cmt_zero_Ffix",
    "zero__2cpt__linear": "2cmt_zero_Ffix",
    "zero__1cpt__mm": "1cmt_zero_mm_Ffix",
    "zero__2cpt__mm": "2cmt_zero_mm_Ffix",
}


def _load_extractor():
    spec = importlib.util.spec_from_file_location("prof_v078", EXTRACTOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def profile_features(df) -> dict[str, float]:
    """Les 279 `prof_*`. Reproduit le renommage de `merge_profile_features_into_xgb_tables_v078`
    (préfixe `prof_` sauf si déjà présent) — c'est ce renommage qui définit les noms appris."""
    ext = _load_extractor()
    feat = ext.extract_dataset_features(df)
    return {(k if k.startswith("prof_") else "prof_" + k): v for k, v in feat.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dv_scale", type=float, default=1.0)
    ap.add_argument("--response", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    args = ap.parse_args()

    out = Path(args.response)
    out.parent.mkdir(parents=True, exist_ok=True)

    def emit(payload: dict) -> int:
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0

    try:
        import joblib
        import pandas as pd
    except Exception as exc:  # dépendances absentes → dégradation EXPLICITE, jamais silencieuse
        return emit({"status": "skipped", "note": f"import failed: {exc}"})

    mp = Path(args.model)
    if not mp.exists():
        return emit({"status": "skipped", "note": f"modèle absent: {mp}"})

    try:
        bundle = joblib.load(mp)
        model, feats, labels = bundle["model"], bundle["features"], bundle["labels"]
    except Exception as exc:
        return emit({"status": "skipped", "note": f"chargement modèle échoué: {exc}"})

    unmapped = [lb for lb in labels if lb not in LABEL_TO_JULIA]
    if unmapped:  # fail-loud : une structure perdue rétrécit le treillis en silence
        return emit({"status": "error", "note": f"étiquettes non mappées: {unmapped}"})

    try:
        df = pd.read_csv(args.dataset)
        pf = profile_features(df)
    except Exception as exc:
        return emit({"status": "error", "note": f"extraction de features échouée: {exc}"})

    # `profile_feature_error` est TOUJOURS émise par l'extracteur, vide quand tout va bien :
    # ne la traiter comme une erreur que si elle porte un message.
    err = str(pf.get("prof_profile_feature_error") or "").strip()
    n_finite = sum(1 for v in pf.values() if np.isfinite(_f(v)))
    if err or n_finite == 0:
        return emit({"status": "error",
                     "note": err or "extracteur de profil sans feature exploitable"})

    x = np.array([[_f(pf.get(c)) for c in feats]], dtype=float)
    n_missing = int(np.sum(~np.isfinite(x)))
    x = np.clip(x, -1e30, 1e30)
    try:
        proba = model.predict_proba(x)[0]
    except Exception as exc:
        return emit({"status": "error", "note": f"predict_proba échoué: {exc}"})

    order = np.argsort(proba)[::-1]
    ranking = [{"structure": LABEL_TO_JULIA[labels[j]], "label": labels[j],
                "prob": round(float(proba[j]), 4)} for j in order]

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    geom = {}
    try:
        from design_geometry import design_geometry_features
        geom = design_geometry_features(df)
    except Exception as exc:
        geom = {"design_geometry_error": str(exc)}

    # ── L'EXPOSITION NORMALISÉE PAR LA DOSE, CALCULÉE ICI ET NULLE PART AILLEURS ─────────────────
    # ⚠️ C'EST LE SEUL ENDROIT DE LA CHAÎNE OÙ ELLE PEUT L'ÊTRE JUSTEMENT, et il a fallu le chercher.
    # Le classeur d'élimination de la conception factorisée a besoin de ces huit traits à
    # l'inférence. Les recalculer en Julia depuis `subjects`, comme `design_geometry_kb` le fait pour
    # la géométrie, donnerait une valeur DIFFÉRENTE de celle de l'entraînement : `Subject.times` est
    # le temps DEPUIS LA DERNIÈRE DOSE, donc le trapèze y intègre un profil REPLIÉ, alors que
    # l'entraînement a intégré le TIME brut du CSV. Les deux coïncident en dose unique et divergent à
    # l'équilibre — c'est-à-dire sur la MOITIÉ du corpus (160 jeux sur 320). Le modèle serait servi
    # avec des valeurs que son entraînement n'a jamais vues, en silence.
    # Ici le CSV BRUT est en main et la fonction est CELLE de l'entraînement : une implémentation,
    # une définition. Les traits sont une propriété du JEU, pas d'un ajustement : ils se calculent
    # une fois, en M1, et se transportent.
    expo = {}
    try:
        from design_geometry import exposure_linearity_features
        expo = exposure_linearity_features(df)
    except Exception as exc:
        expo = {"exposure_error": str(exc)}

    return emit({
        "status": "ok",
        "model_path": str(mp),
        "model_sha256": _empreinte(mp),
        "selected": ranking[0]["structure"],
        "ranking": ranking,
        "profile_features": {k: _jsonable(v) for k, v in pf.items()},
        "design_geometry": {k: _jsonable(v) for k, v in geom.items()},
        "exposure_linearity": {k: _jsonable(v) for k, v in expo.items()},
        "n_subjects": int(pf.get("prof_profile_n_subjects_used") or 0),
        "n_features_missing": n_missing,
        "model_version": "pillar_b_profile_multiclass (279 prof_, 16 structures)",
    })


def _f(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return f


def _jsonable(v):
    f = _f(v)
    return None if not np.isfinite(f) else f


if __name__ == "__main__":
    raise SystemExit(main())
