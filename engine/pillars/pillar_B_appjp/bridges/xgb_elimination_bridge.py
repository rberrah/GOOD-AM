#!/usr/bin/env python3
"""Le CLASSEUR D'ÉLIMINATION de la conception factorisée : P(linéaire), P(MM) pour un ajustement.

LA CONCEPTION (gel du 2026-11-02) :

    P(structure) ∝ P_politique(compartiments, absorption) × P_élimination(élim)

La politique n'est PAS réentraînée — M2 ne lit que sa marginale sur (compartiments, absorption) — et
ce pont fournit le second facteur. Mesuré sur cinq graines, plis fixes, comparaison appariée :
exactitude 0,3688 → 0,4242, top-3 0,6658 → 0,7553, acceptable 0,4560 → 0,5175, les quinze
comparaisons positives.

⚠️ LE CONTRÔLE QUI FAIT TOUT L'INTÉRÊT DE CE PONT. Ce classeur ne vaut que par les huit traits
d'exposition : c'est son seul apport sur la politique. Or un `reindex().fillna(-999999)` naïf les
remplacerait en SILENCE si la ligne ne les porte pas, et le modèle rendrait une loi plausible
calculée sur des sentinelles — pour un trait dont la pente vaut 0,63 en médiane sur les MM et 0,016
sur les linéaires, remplacer par −999999 ne dit pas « je ne sais pas », cela dit « linéaire », très
fort. Le pont REFUSE donc (`status: skipped`) si un seul des huit manque ou n'est pas fini, et M2
retombe sur la politique seule, ce qui est le comportement d'avant et non une dégradation muette.

  entrée : --candidates <csv> --response <json> [--model <joblib>] [--profile <json de M1>]
  sortie : {"status", "classes", "rows":[{"candidate","argmax","proba":{"lineaire":p,"mm":p}}],
            "model_version", "n_features", "traits_exposition_vus"}

clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

#: Les huit traits SANS LESQUELS ce pont refuse. La liste est écrite ici et vérifiée contre celle du
#: modèle chargé : si le modèle en attend d'autres, c'est un désaccord de contrat, pas un détail.
EXPOSURE = ["exposure_auc_over_dose_logslope", "exposure_cmax_over_dose_logslope",
            "exposure_auc_over_dose_ratio_high_low", "exposure_dose_levels_used",
            "exposure_single_level_declared", "exposure_auc_is_tau_normalised",
            "exposure_n_subjects_per_level_min", "exposure_dose_is_subject_constant"]

CATEGORICAL = ["candidate", "tested_structure", "tested_absorption", "tested_distribution",
               "tested_elimination", "regime", "residual_error_model"]


def _repo_root() -> Path:
    p = Path(__file__).resolve()
    for q in p.parents:
        if (q / "pyproject.toml").exists():
            return q
    return p.parents[4]


DEFAULT_MODEL = (_repo_root() / "artifacts" / "pillar_b_adjudicator" / "classeur_elim"
                 / "classeur_elim_g2026.joblib")


def _empreinte(p) -> str:
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--profile", default="", help="JSON du pont de M1 (traits + exposition)")
    args = ap.parse_args()
    out = Path(args.response)
    out.parent.mkdir(parents=True, exist_ok=True)

    def emit(payload: dict) -> int:
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0

    mp = Path(args.model)
    if not mp.exists():
        return emit({"status": "skipped", "note": f"classeur absent: {mp}"})
    try:
        import joblib
        b = joblib.load(mp)
        model, feats, classes = b["model"], b["feature_columns"], b["classes"]
    except Exception as exc:
        return emit({"status": "skipped", "note": f"chargement échoué: {exc}"})

    manquants_contrat = [c for c in EXPOSURE if c not in feats]
    if manquants_contrat:
        return emit({"status": "error",
                     "note": f"le classeur n'attend pas {manquants_contrat} : contrat rompu entre "
                             "ce pont et le modèle servi"})

    try:
        cand = pd.read_csv(args.candidates)
    except Exception as exc:
        return emit({"status": "error", "note": f"lecture des candidats échouée: {exc}"})

    if args.profile and Path(args.profile).exists():
        try:
            pr = json.loads(Path(args.profile).read_text())
            extra = {k: v for block in ("profile_features", "design_geometry", "exposure_linearity")
                     for k, v in (pr.get(block) or {}).items()
                     if isinstance(v, (int, float)) and k not in cand.columns}
            if extra:
                cand = pd.concat([cand, pd.DataFrame({k: [v] * len(cand) for k, v in extra.items()},
                                                     index=cand.index)], axis=1)
        except Exception as exc:
            return emit({"status": "error", "note": f"lecture du profil échouée: {exc}"})

    # ── LE CONTRÔLE : les huit traits, présents ET finis, sinon on refuse ───────────────────────
    absents = [c for c in EXPOSURE if c not in cand.columns]
    if absents:
        return emit({"status": "skipped", "n_traits_exposition_absents": len(absents),
                     "traits_absents": absents,
                     "note": "traits d'exposition absents de la ligne — le classeur ne vaut que par "
                             "eux, et les remplacer par une sentinelle dirait « linéaire » très "
                             "fort au lieu de « je ne sais pas ». M2 garde la politique seule."})
    vals = cand.reindex(columns=EXPOSURE).apply(pd.to_numeric, errors="coerce")
    non_finis = [c for c in EXPOSURE if not np.isfinite(vals[c]).all()]
    if non_finis:
        return emit({"status": "skipped", "traits_non_finis": non_finis,
                     "note": "traits d'exposition non finis — même raison qu'une absence."})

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
                     "note": f"{absentes}/{len(feats)} traits numériques absents — repli politique"})
    X = X.fillna(-999999.0).clip(-1e6, 1e6)
    for f, v in onehot.items():
        X[f] = v
    X = X.reindex(columns=feats).astype("float32")

    try:
        p = model.predict_proba(X)
    except Exception as exc:
        return emit({"status": "error", "note": f"prédiction échouée: {exc}"})

    rows = []
    for i in range(len(cand)):
        d = {c: float(p[i, j]) for j, c in enumerate(classes)}
        rows.append({"candidate": (str(cand["candidate"].iloc[i])
                                   if "candidate" in cand.columns else ""),
                     "argmax": classes[int(np.argmax(p[i]))], "proba": d})
    return emit({"status": "ok", "classes": list(classes), "rows": rows,
                 "model_path": str(mp), "model_sha256": _empreinte(mp),
                 "n_features": len(feats), "traits_exposition_vus": len(EXPOSURE),
                 "exactitude_hors_pli_du_classeur": b.get("exactitude_hors_pli"),
                 "model_version": "classeur_elimination (binaire, linéaire contre MM)"})


if __name__ == "__main__":
    raise SystemExit(main())
