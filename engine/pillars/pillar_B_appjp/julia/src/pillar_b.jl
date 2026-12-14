# ─────────────────────────────────────────────────────────────────────────────
# pillar_b.jl — POINT D'ENTRÉE UNIQUE de la couche de décision du Pilier B.
#
# Charge, dans l'ordre, le moteur puis la couche de décision. Tout script d'étape
# (`scripts/run_m*.jl`) et tout test n'a besoin que de cette ligne :
#
#     include(joinpath(SRC, "pillar_b.jl"))
#
# ORGANISATION (cf. docs/PILLAR_B_PIPELINE.md pour la sémantique des étapes)
#
#   MOTEUR — ne PAS modifier depuis la couche de décision
#     base_utils.jl, pk_engine.jl        moteur SAEM historique (AppJP)
#     engine/adapter.jl                  contrat PKEngine : legacy | saemude
#
#   ÉTAT
#     state/model_state.jl               ModelState + comparabilité + détection des décisions périmées
#
#   OUTILS
#     node_lasso.jl                      distillation LASSO sur bibliothèque PK (M6, M8)
#     appu.jl                            lecture des priors du Pilier A (M3, départage SEUL)
#     fit_diagnostics.jl                 contrat de diagnostics (CWRES compris) pour l'adjudicateur
#
#   ÉTAPES
#     stages.jl                          implémentation historique — les modules stages/ délèguent
#                                        dessus pendant la migration, puis la reprennent
#     stages/m0..m10                     une étape = un fichier = une décision traçable
#
# MIGRATION INCRÉMENTALE : `pipeline.jl` (l'ancien chemin, passe unique) reste fonctionnel et
# inchangé. Les nouveaux modules d'étape délèguent d'abord aux fonctions de `stages.jl`, puis en
# reprennent la logique une par une. Aucun fichier n'est déplacé tant que la bascule n'est pas faite —
# `pk_engine.jl` et `base_utils.jl` sont en cours de modification côté ESTIMATEUR par une autre
# session, et les déplacer provoquerait des conflits de fusion.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

using LinearAlgebra, Statistics, Random, Printf, Optim, CSV, DataFrames, JSON3

const PB_SRC = @__DIR__
"""Racine du pilier (`pillars/pillar_B_appjp`) et répertoire des ponts Python.
Définis UNE SEULE FOIS : les fichiers d'étape vivent dans `src/stages/`, un niveau plus profond que
`src/`, et un `../..` copié d'un fichier à l'autre pointe alors dans le vide — le pont répondait
`skipped` sans que rien ne le signale."""
const PB_ROOT = normpath(joinpath(PB_SRC, "..", ".."))   # src/ → julia/ → pillar_B_appjp/
const PB_BRIDGES = joinpath(PB_ROOT, "bridges")
isdir(PB_BRIDGES) || @warn "pillar_b : répertoire des ponts introuvable — les étapes qui appellent \
Python répondront `skipped` en silence" PB_BRIDGES

for _f in ("base_utils.jl", "pk_engine.jl", "node_lasso.jl", "appu.jl", "stages.jl",
           "fit_diagnostics.jl",
           # La règle d'admissibilité lit la MÊME ligne de traits que les diagnostics.
           "admissibilite.jl",
           # Le vocabulaire des replis ET la règle qui en fait un refus : AVANT les étapes,
           # qui l'appellent, et APRÈS `engine/adapter.jl`, dont il lit le mode reproductible.
           # AVANT `engine/adapter.jl`, qui appelle `git_head_disque`.
           "provenance_git.jl",
           joinpath("state", "model_state.jl"),
           joinpath("engine", "adapter.jl"),
           joinpath("engine", "iiv_ladder.jl"),   # l'unité de M2, partagée avec le KB
           joinpath("engine", "traits_reference.jl"),   # séries CWRES + spectre de Fisher (L14 B)
           joinpath("engine", "proposition_covariables.jl"),   # M3 v2 : proposer sans SAEM
           "voie_administration.jl",   # la voie DÉCLARÉE et le treillis de M1 qui en découle
           # LE POINT UNIQUE d'application d'un ajustement : APRÈS `state/model_state.jl` (il
           # prend un `ModelState`) et APRÈS `engine/adapter.jl` (il lit `EngineFit.native`),
           # AVANT les étapes, qui l'appellent toutes.
           "diagnostics_appliques.jl",
           # L29 — LE POINT UNIQUE de l'échéance par candidat : APRÈS `engine/adapter.jl` (il lit
           # `_fit_budget_seconds`, `set_fit_deadline!`, `fit_deadline_expired` et `_HORLOGE_A_COUPE`),
           # AVANT les étapes, qui l'appellent toutes.
           "echeance_candidat.jl",
           joinpath("engine", "nlmixr2.jl"),
           joinpath("engine", "bootstrap.jl"),
           "repli.jl")
    include(joinpath(PB_SRC, _f))
end

# ── LES ONZE ÉTAPES, CHARGÉES SANS CONDITION ────────────────────────────────────────────────────
# ⚠️ CE FICHIER PORTAIT `isfile(_p) && include(_p)`, et le motif de cette garde a EXPIRÉ. Elle
# datait de la migration du pilier vers des fichiers d'étape séparés : à l'époque un fichier pouvait
# manquer et il fallait que le chargement tienne quand même. Les onze existent aujourd'hui, et le
# coût de la garde est devenu un piège : un fichier absent ou mal nommé ne dit RIEN au chargement,
# puis la chaîne meurt bien plus loin sur un `UndefVarError` dont la trace ne nomme pas la cause —
# ou pire, une étape répond `skipped` et le vert ne vaut rien (c'est la classe de défaut déjà payée
# deux fois le 2026-10-26 avec les modèles non suivis qui manquaient d'un worktree).
# Un `include` nu lève à l'endroit exact, avec le chemin dans le message.
# Témoin : `test/onze_etapes_chargees.jl`, dont une cellule RETIRE une étape dans une copie et
# exige que le chargement échoue — sous l'ancienne garde, il réussissait.
const ETAPES_PILIER_B = ("m0_base.jl", "m1_propose.jl", "m2_structure.jl", "m3_covariates.jl",
                         "m4_iiv_iov.jl", "m5_residual.jl", "m6_cov_shapes.jl", "m7_reloop.jl",
                         "m8_flux.jl", "m9_verify.jl", "m10_export.jl")
for _f in ETAPES_PILIER_B
    include(joinpath(PB_SRC, "stages", _f))
end
