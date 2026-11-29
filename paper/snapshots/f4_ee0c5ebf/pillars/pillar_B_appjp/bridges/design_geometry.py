#!/usr/bin/env python3
"""
design_geometry.py — informativité du design, calculée depuis les TEMPS DE PRÉLÈVEMENT.

POURQUOI CE MODULE EXISTE
-------------------------
`train_xgboost_repair_policy_v074.py::add_phase_proxy_features` fabrique ces mêmes features par
**appariement textuel** sur les métadonnées de simulation :

    text = observation_anchor + design_name + scenario_id + scenario_description
    design_sparse_proxy      = text.contains("sparse|late")
    n_obs_before_2h_proxy    = max(3, 0.35 * n_obs)  si text.contains("q20|dense")   # inventé

Deux conséquences, vérifiées sur l'artefact v0.7.8.2 :

1. Ces features sont **massivement utilisées** par la politique entraînée — `*_x_terminal_window`
   est rang 2 de l'importance, `*_x_sparse_design` rang 7, 74 des 96 interactions sont utilisées.
2. Sur données réelles, `scenario_id` / `design_name` / `scenario_description` **n'existent pas**.
   Tous les proxies tombent à 0, donc les 65 interactions tombent à 0, et le modèle est évalué
   **hors distribution sur ses features les plus importantes**. Le docstring d'origine l'admet :
   « proxies until detailed time-resolved residual exports are available ».

Or ces quantités sont **géométriques** : « combien d'observations avant 2 h », « existe-t-il une
fenêtre terminale » se lisent directement dans les temps de prélèvement — dans le simulé comme
dans le réel, à l'identique. On les calcule donc honnêtement. Les NOMS sont conservés pour que le
contrat de features en aval (et ses interactions) reste inchangé.

⚠️ Les seuils absolus (1 h / 2 h / 3 h / 8 h) supposent que TIME est en **heures**, ce qui était la
convention d'entraînement. Ils sont doublés de variantes **relatives** (fractions de Tmax et de
l'horizon d'observation), invariantes d'unité, à préférer lors du réentraînement sur le KB Julia.
Research-only.
"""
from __future__ import annotations

import numpy as np

_TIME = ["TIME", "time", "Time", "T", "t"]
_DV = ["DV", "dv", "CONC", "conc", "Concentration", "concentration", "Y", "y"]
_ID = ["ID", "id", "SUBJ", "subject", "subject_id", "USUBJID"]
_AMT = ["AMT", "amt", "DOSE", "dose"]


def _col(df, cands):
    for c in cands:
        if c in df.columns:
            return c
    return None


def design_geometry_features(df) -> dict[str, float]:
    """Features de géométrie de design pour un jeu NONMEM-like. Mêmes noms que les proxies
    v0.7.4, mais mesurés au lieu d'être devinés depuis une étiquette de scénario."""
    import pandas as pd

    tcol, dvcol, idcol, acol = _col(df, _TIME), _col(df, _DV), _col(df, _ID), _col(df, _AMT)
    if tcol is None or dvcol is None:
        return {"design_geometry_error": "TIME ou DV introuvable"}

    d = df.copy()
    # Mêmes règles de filtrage que l'extracteur de profil v0.7.8, pour que les deux blocs de
    # features décrivent exactement le même sous-ensemble d'observations.
    if "EVID" in d.columns:
        d = d[pd.to_numeric(d["EVID"], errors="coerce").fillna(0) == 0]
    if "MDV" in d.columns:
        d = d[pd.to_numeric(d["MDV"], errors="coerce").fillna(0) == 0]
    t = pd.to_numeric(d[tcol], errors="coerce").to_numpy(float)
    y = pd.to_numeric(d[dvcol], errors="coerce").to_numpy(float)
    ok = np.isfinite(t) & np.isfinite(y) & (y > 0)
    t, y = t[ok], y[ok]
    if t.size == 0:
        return {"design_geometry_error": "aucune observation exploitable"}
    dsub = d[ok]

    n_obs = float(t.size)
    n_subj = float(dsub[idcol].nunique()) if idcol else 1.0
    tmax_h = float(t.max())
    # Tmax médian par sujet : ancre pour les fenêtres relatives (invariantes d'unité).
    if idcol:
        gg = pd.DataFrame({"_id": dsub[idcol].to_numpy(), "_t": t, "_y": y})
        tm = gg.loc[gg.groupby("_id")["_y"].idxmax(), "_t"].to_numpy(float)
        tmax_peak = float(np.median(tm)) if tm.size else float(t[np.argmax(y)])
    else:
        tmax_peak = float(t[np.argmax(y)])

    n_b1 = float(np.sum(t < 1.0))
    n_b2 = float(np.sum(t < 2.0))
    n_b3 = float(np.sum(t < 3.0))
    n_2_8 = float(np.sum((t >= 2.0) & (t <= 8.0)))
    n_a8 = float(np.sum(t > 8.0))

    # Densité par sujet : c'est elle qui distingue un design riche d'un design creux, pas un mot.
    per_subj = n_obs / max(n_subj, 1.0)
    uniq_t = float(np.unique(np.round(t, 6)).size)

    # Doses : multidose / multi-niveaux se lisent dans AMT, sans métadonnée de scénario.
    if acol is not None:
        amt = pd.to_numeric(df[acol], errors="coerce")
        dosing = amt[(amt.notna()) & (amt > 0)]
        n_dose_rows = float(dosing.size)
        n_dose_levels = float(dosing.round(6).nunique())
        n_dose_ev_per_subj = (float(dosing.size) / max(n_subj, 1.0)) if n_dose_rows else 1.0
    else:
        n_dose_rows, n_dose_levels, n_dose_ev_per_subj = 0.0, 1.0, 1.0
    # Un régime à l'équilibre (II/SS) est multidose même si une seule ligne de dose est codée.
    ss_flag = 0.0
    for c in ("SS", "ss", "II", "ii"):
        if c in df.columns and float(pd.to_numeric(df[c], errors="coerce").fillna(0).abs().max()) > 0:
            ss_flag = 1.0
            break

    f_b2, f_a8 = n_b2 / n_obs, n_a8 / n_obs
    # Fenêtres RELATIVES : « assez de points avant le pic » / « assez de queue après le pic ».
    n_pre_peak = float(np.sum(t < tmax_peak))
    n_post_2tmax = float(np.sum(t > 2.0 * tmax_peak)) if tmax_peak > 0 else 0.0
    span_ratio = tmax_h / tmax_peak if tmax_peak > 0 else np.nan

    g = {
        # ── comptes de fenêtres, MESURÉS (v0.7.4 les fabriquait) ──
        "n_obs_before_1h_proxy": n_b1,
        "n_obs_before_2h_proxy": n_b2,
        "n_obs_before_3h_proxy": n_b3,
        "n_obs_2_8h_proxy": n_2_8,
        "n_obs_after_8h_proxy": n_a8,
        "frac_obs_before_2h_proxy": f_b2,
        "frac_obs_after_8h_proxy": f_a8,
        "has_absorption_window_proxy": float(n_b2 >= 2),
        "has_distribution_window_proxy": float(n_2_8 >= 2),
        "has_terminal_window_proxy": float(n_a8 >= 2),
        # ── qualificatifs de design, DÉDUITS de la densité (v0.7.4 : regex) ──
        "design_absorption_informative_proxy": float(n_pre_peak / max(n_subj, 1.0) >= 2.0),
        "design_absorption_dense_proxy": float(n_b2 / max(n_subj, 1.0) >= 3.0),
        "design_absorption_hourly_proxy": float(1.0 <= n_b2 / max(n_subj, 1.0) < 3.0),
        "design_sparse_proxy": float(per_subj <= 5.0),
        "design_late_only_proxy": float(n_b2 == 0.0),
        "design_rich_proxy": float(per_subj >= 8.0),
        "design_multidose_proxy": float((n_dose_ev_per_subj > 1.0) or ss_flag > 0),
        "design_single_dose_proxy": float(not ((n_dose_ev_per_subj > 1.0) or ss_flag > 0)),
        "design_multilevel_dose_proxy": float(n_dose_levels > 1),
        # jitter : des temps quasi tous distincts trahissent un protocole non nominal
        "design_realistic_jittered_proxy": float(uniq_t / n_obs > 0.5),
        # ── tailles ──
        "n_observations": n_obs,
        "n_observations_log1p": float(np.log1p(n_obs)),
        "n_subjects": n_subj,
        "n_dose_rows_log1p": float(np.log1p(n_dose_rows)),
        "n_obs_per_dose_event_proxy": n_obs / max(n_dose_ev_per_subj, 1.0),
        "dose_levels_count_proxy": n_dose_levels,
        "subjects_per_dose_log1p": float(np.log1p(n_subj / max(n_dose_levels, 1.0))),
        "n_obs_per_subject": per_subj,
        # ── variantes RELATIVES, invariantes d'unité (à préférer au réentraînement) ──
        "rel_n_obs_pre_peak_per_subject": n_pre_peak / max(n_subj, 1.0),
        "rel_n_obs_after_2tmax_per_subject": n_post_2tmax / max(n_subj, 1.0),
        "rel_observation_span_over_tmax": float(span_ratio),
        "rel_frac_obs_pre_peak": n_pre_peak / n_obs,
        "median_tmax": tmax_peak,
        "observation_horizon": tmax_h,
    }
    return {k: float(v) for k, v in g.items()}


# Noms des proxies v0.7.4 que ce module remplace — sert de test de non-régression du contrat :
# toute clé absente ici signalerait une feature laissée à 0 en production.
V074_PROXY_NAMES = [
    "design_absorption_informative_proxy", "design_absorption_dense_proxy",
    "design_absorption_hourly_proxy", "design_sparse_proxy", "design_late_only_proxy",
    "design_rich_proxy", "design_multidose_proxy", "design_single_dose_proxy",
    "design_multilevel_dose_proxy", "design_realistic_jittered_proxy",
    "n_obs_before_1h_proxy", "n_obs_before_2h_proxy", "n_obs_before_3h_proxy",
    "n_obs_2_8h_proxy", "n_obs_after_8h_proxy", "frac_obs_before_2h_proxy",
    "frac_obs_after_8h_proxy", "has_absorption_window_proxy",
    "has_distribution_window_proxy", "has_terminal_window_proxy",
    "n_observations_log1p", "n_dose_rows_log1p", "n_obs_per_dose_event_proxy",
    "dose_levels_count_proxy", "subjects_per_dose_log1p",
]


# ─────────────────────────────────────────────────────────────────────────────────────────────────
# EXPOSITION NORMALISÉE PAR LA DOSE — le signe de non-linéarité, pour ne payer un MM que sur preuve
# ─────────────────────────────────────────────────────────────────────────────────────────────────
# POURQUOI. Un ajustement Michaelis-Menten coûte 45 à 85 fois un ajustement linéaire (mesuré le
# 2026-11-02 sur aadapt_f3 : 938 à 1 451 s contre 17 à 32 s), et la boucle séquentielle en propose
# sans aucun signe de saturation. Or la saturation se LIT dans les données, sans ajuster : pour un
# système linéaire, AUC/dose est CONSTANTE d'un niveau de dose à l'autre ; sous élimination
# saturable, elle CROÎT avec la dose. La pente de log(AUC/dose) contre log(dose) vaut donc 0 pour un
# modèle linéaire et > 0 pour un MM, et elle est sans dimension.
#
# ⚠️ LE CAS À UN SEUL NIVEAU DE DOSE EST UNE VALEUR DÉCLARÉE, PAS UNE ABSENCE. C'est une exigence
# explicite (propriétaire via O, 2026-11-02) et une mesure la justifie : sur le corpus kb_v8, la
# MANQUANCE de `dose_levels_count_proxy` porte de l'information — MM dans 64,9 % des cas quand le
# trait manque contre 43,5 % quand il est présent, I = 0,0197 nat. Un NaN laisserait donc XGBoost
# apprendre la manquance au lieu de la physique. La pente est posée à 0,0 — « aucun signe observé » —
# et `exposure_single_level_declared` dit que rien n'était MESURABLE. Deux flottants pour trois
# états, puisque le contrat de features n'accepte que des flottants.
#
# ⚠️ CE QUE CES TRAITS NE DISENT PAS. Avec trois niveaux (le corpus kb_v8 en a trois : 40, 100, 250),
# la pente repose sur trois points : elle ORDONNE, elle ne teste pas. Et sous régime d'équilibre la
# quantité comparable est AUCtau/dose, normalisée par la dose PAR ADMINISTRATION et non par la dose
# cumulée — `exposure_auc_is_tau_normalised` dit lequel des deux a été calculé, parce que comparer
# les deux bases entre jeux donnerait une pente qui ne mesure que le régime.

def exposure_linearity_features(df) -> dict[str, float]:
    """Signes de non-linéarité dose-exposition, lus sans ajuster un seul modèle.

    Rend toujours les mêmes clés : un jeu à un seul niveau de dose les rend DÉCLARÉES, et jamais
    manquantes (voir le commentaire ci-dessus).
    """
    import pandas as pd

    tcol, dvcol, idcol, acol = _col(df, _TIME), _col(df, _DV), _col(df, _ID), _col(df, _AMT)
    neutre = {
        "exposure_auc_over_dose_logslope": 0.0,
        "exposure_cmax_over_dose_logslope": 0.0,
        "exposure_auc_over_dose_ratio_high_low": 1.0,
        "exposure_dose_levels_used": 0.0,
        "exposure_single_level_declared": 1.0,
        "exposure_auc_is_tau_normalised": 0.0,
        "exposure_n_subjects_per_level_min": 0.0,
        "exposure_dose_is_subject_constant": 1.0,
    }
    if tcol is None or dvcol is None or acol is None or idcol is None:
        return neutre

    d = df.copy()
    amt = pd.to_numeric(d[acol], errors="coerce")
    # La dose du sujet = sa PREMIÈRE administration positive. Sous équilibre c'est la dose par
    # intervalle, qui est le bon normaliseur de AUCtau ; en dose unique c'est la dose totale.
    doses = (d.assign(_a=amt)[lambda x: x["_a"].notna() & (x["_a"] > 0)]
              .groupby(idcol)["_a"].first())
    if doses.empty:
        return neutre
    # ⚠️ UNE DOSE PAR SUJET N'EST PAS ACQUISE, et sans cela le regroupement est faux. Ce trait
    # attribue à chaque sujet sa PREMIÈRE dose positive ; si le sujet a été TITRÉ en cours de suivi,
    # son AUC couvre des occasions à des doses DIFFÉRENTES et se retrouve rangée sous la première.
    # Mesuré le 2026-11-02 : `pccp_final_clean` a 43,8 % de sujets à plus d'une dose distincte
    # (jusqu'à 5), `woillard_2011` et `aadapt_f3` aucun. Le champ DÉCLARE le cas au lieu de le taire.
    # Il est INERTE À L'ENTRAÎNEMENT — le corpus simulé assigne une dose par sujet, donc il vaut 1,0
    # partout — et sert au contrôle de DOMAINE à l'inférence, pas au modèle.
    _n_par_sujet = (d.assign(_a=amt)[lambda x: x["_a"].notna() & (x["_a"] > 0)]
                     .groupby(idcol)["_a"].nunique())
    neutre["exposure_dose_is_subject_constant"] = (
        float(bool((_n_par_sujet <= 1).all())) if len(_n_par_sujet) else 1.0)
    ss = 0.0
    for c in ("SS", "ss", "II", "ii", "ADDL", "addl"):
        if c in d.columns and float(pd.to_numeric(d[c], errors="coerce").fillna(0).abs().max()) > 0:
            ss = 1.0
            break
    neutre["exposure_auc_is_tau_normalised"] = ss

    obs = d
    if "EVID" in obs.columns:
        obs = obs[pd.to_numeric(obs["EVID"], errors="coerce").fillna(0) == 0]
    if "MDV" in obs.columns:
        obs = obs[pd.to_numeric(obs["MDV"], errors="coerce").fillna(0) == 0]
    tt = pd.to_numeric(obs[tcol], errors="coerce")
    yy = pd.to_numeric(obs[dvcol], errors="coerce")
    garde = tt.notna() & yy.notna() & (yy > 0)
    obs = obs.assign(_t=tt, _y=yy)[garde]
    if obs.empty:
        return neutre

    # AUC et Cmax PAR SUJET : le trapèze sur ses propres temps, donc sans hypothèse de grille.
    lignes = []
    for sid, g in obs.groupby(idcol):
        g = g.sort_values("_t")
        t, y = g["_t"].to_numpy(float), g["_y"].to_numpy(float)
        if t.size < 2 or sid not in doses.index:
            continue
        lignes.append({"dose": float(doses.loc[sid]), "auc": float(np.trapezoid(y, t)),
                       "cmax": float(y.max())})
    if not lignes:
        return neutre
    tab = pd.DataFrame(lignes)
    tab = tab[(tab["dose"] > 0) & (tab["auc"] > 0) & (tab["cmax"] > 0)]
    if tab.empty:
        return neutre

    tab["dose_r"] = tab["dose"].round(6)
    # La MÉDIANE par niveau, pas la moyenne : un AUC aberrant d'un sujet ne doit pas porter la pente.
    par_niveau = tab.groupby("dose_r").agg(
        auc_med=("auc", "median"), cmax_med=("cmax", "median"), n=("auc", "size"))
    niveaux = par_niveau.index.to_numpy(float)
    out = dict(neutre)
    out["exposure_dose_levels_used"] = float(niveaux.size)
    out["exposure_n_subjects_per_level_min"] = float(par_niveau["n"].min())
    if niveaux.size < 2:
        return out                      # un seul niveau : les valeurs DÉCLARÉES de `neutre`.

    out["exposure_single_level_declared"] = 0.0
    ld = np.log(niveaux)
    for cle, col in (("exposure_auc_over_dose_logslope", "auc_med"),
                     ("exposure_cmax_over_dose_logslope", "cmax_med")):
        # pente de log(X/dose) contre log(dose) : 0 si proportionnel, > 0 si saturable.
        ly = np.log(par_niveau[col].to_numpy(float) / niveaux)
        out[cle] = float(np.polyfit(ld, ly, 1)[0])
    rap = par_niveau["auc_med"].to_numpy(float) / niveaux
    out["exposure_auc_over_dose_ratio_high_low"] = float(rap[-1] / rap[0]) if rap[0] > 0 else 1.0
    return {k: float(v) for k, v in out.items()}


#: Les clés que `exposure_linearity_features` rend TOUJOURS — un jeu à un niveau les rend déclarées.
EXPOSURE_FEATURE_NAMES = [
    "exposure_auc_over_dose_logslope", "exposure_cmax_over_dose_logslope",
    "exposure_auc_over_dose_ratio_high_low", "exposure_dose_levels_used",
    "exposure_single_level_declared", "exposure_auc_is_tau_normalised",
    "exposure_n_subjects_per_level_min", "exposure_dose_is_subject_constant",
]
