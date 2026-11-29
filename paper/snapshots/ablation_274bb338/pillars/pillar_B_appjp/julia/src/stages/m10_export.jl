# ─────────────────────────────────────────────────────────────────────────────
# M10 — contrat B→C et rapport machine.
#
# Le chemin legacy assemble le manifeste depuis les artefacts PIPE_V2_*. Le
# chemin staged dispose déjà d'une source de vérité plus propre: `ModelState`.
# M10 exporte donc directement ce que C doit consommer, en conservant les
# réserves de M9 au lieu de produire un manifeste qui ressemble à un succès.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

const M10_MANIFEST_VERSION = "1.0.0"
const M10_PILLAR_B_VERSION = "2.0.0-staged"

_m10_clean(x::Float64) = isfinite(x) ? x : nothing
_m10_clean(x::Number) = isfinite(Float64(x)) ? x : nothing
_m10_clean(x::Bool) = x
_m10_clean(x::AbstractString) = String(x)
_m10_clean(x::Symbol) = String(x)
_m10_clean(x::Nothing) = nothing
_m10_clean(x::Missing) = nothing
_m10_clean(x::AbstractVector) = Any[_m10_clean(v) for v in x]
_m10_clean(x::AbstractDict) = Dict{String,Any}(String(k) => _m10_clean(v) for (k, v) in x)
_m10_clean(x) = x

function _m10_dataset_id(s::ModelState, dataset_id::AbstractString)
    !isempty(strip(dataset_id)) && return String(strip(dataset_id))
    !isempty(strip(s.dataset)) && return String(splitext(basename(s.dataset))[1])
    return "dataset"
end

"""
    _m10_compound(s, compound, dataset_id; source) -> (nom, source)

Le composé, et l'AUTORITÉ dont le manifeste tient son nom — la même exigence que
`pkdt.pillar_b.bridges.manifest_export._resolve_compound`, que cet exportateur contournait :
un nom deviné sur le radical du fichier (`vancomycin_poc` → « vancomycin_poc ») arrivait chez C
sans dire qu'il était deviné. Sources, de la plus forte à la plus faible :
  · `compound_profile`        — `--profile configs/compounds/<x>.json`, le composé que la chaîne déclare ;
  · `operator_declared`       — `--compound` donné au lancement, non recoupé ;
  · `dataset_stem_heuristic`  — l'heuristique sur le radical, gardée pour les jeux simulés et les
                                bancs publics, et DITE comme telle.
Vocabulaire = l'énumération `compound_source` du contrat B→C."""
function _m10_compound(s::ModelState, compound::AbstractString, dataset_id::AbstractString;
                       source::AbstractString="operator_declared")
    !isempty(strip(compound)) && return String(strip(compound)), String(source)
    base = lowercase(_m10_dataset_id(s, dataset_id))
    if occursin("theoph", base)
        return "theophylline", "dataset_stem_heuristic"
    elseif occursin("tobra", base)
        return "tobramycin", "dataset_stem_heuristic"
    elseif occursin("warf", base)
        return "warfarin", "dataset_stem_heuristic"
    elseif occursin("tacro", base) || occursin("woillard", base)
        return "tacrolimus", "dataset_stem_heuristic"
    end
    return base, "dataset_stem_heuristic"
end

"""
    _m10_resolution(c) -> Dict

Le SENS de la covariable, ou son absence, DIT À LA SOURCE.

**Ce que l'exportateur staged résout : rien.** `resolved_covariate`, `semantic_type`,
`target_entity` et `expected_pk_domain` y sont nuls par construction — la résolution vit dans
`COVARIATE_DICTIONARY_<jeu>.json`, que le Pilier C lit, pas M10. Ce n'est donc pas un échec de
résolution, c'est une résolution QUI N'A PAS LIEU ICI, et les deux se ressemblaient dans le
manifeste : quatre champs nuls, à charge pour le consommateur de conclure.

**Pourquoi cela compte.** Mesuré sur `poc_v14/pccp` : l'effet `ST` sort avec β 2,35 et
**RSE 12,3 %** — une précision de 12 % sur une colonne brute dont personne n'a dit le sens, sans
prior biologique. Un nombre précis a l'apparence d'un résultat. `precision_without_meaning` nomme
exactement ce cas (RSE < 50 % et aucun sens attaché) pour que C le refuse au lieu de l'abstenir en
silence.

**Ce qui n'est PAS un défaut** : `blind_screen` sans prior. B doit pouvoir trouver une covariable que
la littérature ignore — c'est le statut `b_only_novel` de C. Ce qui est refusé, c'est de ne pas le
dire : une covariable dont le sens est inconnu ne peut pas être « mécaniquement soutenue », quelle
que soit sa RSE."""
function _m10_resolution(c)
    manques = String[]
    resolu = false
    push!(manques, "resolved_covariate non renseigné par l'exportateur staged (la résolution vit dans COVARIATE_DICTIONARY_<jeu>.json, lu par le Pilier C)")
    push!(manques, "semantic_type absent")
    push!(manques, "expected_pk_domain absent")
    c.prior_supported || push!(manques, "aucun prior biologique du Pilier A ne soutient cette paire")
    return Dict{String,Any}(
        "resolution_status" => resolu ? "resolved" : "unresolved_in_manifest",
        "resolution_missing" => manques,
        "resolution_authority" => "COVARIATE_DICTIONARY_<dataset>.json (Pilier C)",
        # Le cas à refuser : précis ET sans sens. Le seuil de 50 % est celui de la RSE au-delà de
        # laquelle un β n'est de toute façon plus un estimé (cf. STRUCT_RSE_MAX_PCT = 60 pour θ).
        "precision_without_meaning" => (!resolu && isfinite(c.rse_pct) && c.rse_pct < 50.0),
        "source" => c.source)
end

"""Qui a décidé la forme de l'erreur résiduelle : `imposed` | `discovered` | `not_decided`.

MIROIR de `_residual_error_origin` (`pkdt.pillar_b.bridges.manifest_export`), et il doit le rester :
ce pilier a DEUX producteurs de manifestes B→C et le Pilier C reçoit l'un ou l'autre sans savoir
lequel. Un champ posé sur un seul des deux est le défaut réparé le 2026-10-04 pour
`concentration_units`, et avant lui pour les priors de covariables et `source_dataset`.

Pourquoi trois valeurs et non un booléen : `residual_error` vaut « combined » dès la construction de
l'état, donc ce champ seul ne distingue pas une forme CHOISIE d'un défaut JAMAIS tranché."""
function _m10_origine_erreur_residuelle(s::ModelState)
    o = lowercase(strip(s.residual_error_origin))
    o in ("imposed", "discovered", "not_decided") || return "not_decided"
    return o
end

"""
    _m10_origine_covariables(effets) -> String

D'où vient le modèle de covariables : `"imposed_replication"`, `"discovered"`, `"mixed"` ou
`"none"`. Lu du champ `source` que chaque effet porte déjà.

POURQUOI UN CHAMP DE HAUT NIVEAU alors que `source` est sur chaque effet. Le Pilier C en a fait la
demande le 2026-10-04, et elle est juste : un manifeste de mode IMPOSÉ mesure le MOTEUR contre une
spécification publiée, il ne dit RIEN de la capacité du pilier à TROUVER des covariables. Les deux
se lisent différemment — un β imposé ne se discute pas comme un β retenu par un ΔBIC — et un
consommateur qui doit balayer la liste des effets pour s'en apercevoir s'en apercevra une fois sur
deux. L'avertissement de M3 le disait déjà, mais dans `warnings`, c'est-à-dire dans de la prose.
"""
function _m10_origine_covariables(effets::Vector{Dict{String,Any}})
    isempty(effets) && return "none"
    sources = unique(String[string(get(e, "source", "")) for e in effets])
    imposes = count(x -> x == "imposed_replication", sources)
    imposes == length(sources) && return "imposed_replication"
    imposes == 0 && return "discovered"
    return "mixed"
end

"""
    _m10_rejeu_m7(s) -> Union{Dict, Nothing}

LE MODÈLE FINAL A-T-IL ÉTÉ REJOUÉ JUSQU'AU BOUT ? (V17-8). Lu dans le dernier enregistrement `loop`
de M7. `status` vaut :
- `"clean"` : plus aucune décision périmée après M7 ;
- `"max_loops_reached"` : le budget de passes est épuisé et `final_stale` nomme les étages dont la
  décision porte sur un AUTRE modèle que celui publié (tobramycine v1.6.8 : M6 et M4, décidés sous
  une erreur proportionnelle quand le modèle final est en erreur combinée) ;
- `"not_replayed_replication"` : M7 ne rejoue rien PAR CONSTRUCTION (`max_loops = 0`, réplication
  imposée) — les étages périmés sont nommés, ce n'est pas un défaut de budget ;
- `"not_available_legacy"` : moteur legacy, sans rejeu ;
- `"cycle"` : une spécification de fin de passe s'est répétée avec des décisions encore périmées
  (`_m7_cycle`) ; `cycle` en nomme les membres et la passe où la répétition est vue, et le modèle
  publié est le dernier.
`nothing` sans enregistrement M7. Jusqu'au 10/11, cette information n'existait que dans la prose de
`warnings` (« décisions encore périmées après 2 passe(s) »). ⚠️ MIROIR de `_m7_replay` dans
`bridges/manifest_export.py` : C reçoit l'un ou l'autre producteur et ne sait pas lequel.
"""
function _m10_rejeu_m7(s)
    i = findlast(d -> d.stage == "M7" && d.basis == "loop", s.history)
    i === nothing && return nothing
    d = s.history[i].details
    if get(d, "replay", "") == "not_available_for_legacy_staged"
        status, perimees = "not_available_legacy", get(d, "perimees", String[])
    else
        perimees = get(d, "final_stale", String[])
        status = isempty(perimees) ? "clean" :
                 (haskey(s.verification, "m7_sans_rejeu_replication") ||
                  get(d, "max_loops", -1) == 0) ? "not_replayed_replication" :
                 get(d, "status", "") == "cycle" ? "cycle" : "max_loops_reached"
    end
    return Dict{String,Any}("status" => status,
                            "final_stale" => String[string(x) for x in perimees],
                            "initial_stale" => get(d, "initial_stale", nothing),
                            "n_passes" => get(d, "n_passes", nothing),
                            "max_loops" => get(d, "max_loops", nothing),
                            "cycle" => status == "cycle" ? get(d, "cycle", nothing) : nothing)
end

"""    _m10_rafraichir_covariables_depuis_l_ajustement_final!(s) -> Vector{String}

β ET RSE DES COVARIABLES, RELUS SUR L'AJUSTEMENT FINAL — EN UN SEUL ENDROIT.

⚠️ CE QUE CE RAFRAÎCHISSEMENT CORRIGE, MESURÉ LE 2026-10-30. `s.covariates` porte des
enregistrements dont `beta` et `rse_pct` sont posés par l'étage qui a SÉLECTIONNÉ l'effet, et M6
était le seul à les relire sur l'ajustement final — or M6 est SAUTÉ en mode réplication, et M7
réajuste APRÈS lui sans rien rafraîchir. Résultat sur `repl_pccp_T4_iov_n3` : le manifeste publiait
`beta = +0,2344` et `rse_beta_pct = 123,34` pour HT→CL, les valeurs de M3 (dont le BIC diffère de
1 758 points de celui du modèle final), tandis que l'ajustement final donnait `-0,9300` et `12,57`.
Le SIGNE était inversé, et Pilier C compare précisément le signe de β à celui de Pilier A : un
verdict de direction pouvait basculer sur un nombre périmé. L'écart touchait SEPT bras sur huit,
découverte comprise — ce n'est donc pas un défaut du seul mode réplication.

LA SOURCE EST `s.diagnostics`, et c'est voulu : chaque étage qui APPLIQUE un ajustement le remplace
(M2, M3, M4, M5, M6 y écrivent ; M7 ne l'écrit pas, son propre fichier le documente). Il est donc
par CONSTRUCTION le dernier ajustement appliqué, quel que soit l'étage qui l'a posé — ce qui évite
de nommer un étage dans une règle qui doit survivre au prochain réordonnancement.

IL REFUSE DE DEVINER. Les clés sont `beta_<cov>_on_<par>` et `rse_<cov>_on_<par>`, telles que le
moteur les nomme (`beta_name` dans SaemUDE.jl et engine/adapter.jl). Une clé absente ne retombe PAS
sur la valeur de l'étage antérieur : le champ passe à NaN, `diagnostic_status` devient
`rse_unavailable`, et la clé manquante est rendue à l'appelant pour qu'il l'avertisse. Garder
l'ancienne valeur serait republier le défaut sous un nom neuf. Mesuré sur les huit bras de la
campagne v16 au moment du correctif : 58 clés attendues, 58 résolues, zéro manquante.
"""
function _m10_rafraichir_covariables_depuis_l_ajustement_final!(s::ModelState)
    manquantes = String[]
    for c in s.covariates
        cle_b = "beta_$(c.covariate)_on_$(c.parameter)"
        cle_r = "rse_$(c.covariate)_on_$(c.parameter)"
        b = get(s.diagnostics, cle_b, nothing)
        r = get(s.diagnostics, cle_r, nothing)
        if b isa Real && isfinite(b)
            c.beta = Float64(b)
        else
            push!(manquantes, cle_b)
            c.beta = NaN
        end
        if r isa Real && isfinite(r)
            c.rse_pct = Float64(r)
        else
            push!(manquantes, cle_r)
            c.rse_pct = NaN
        end
    end
    return manquantes
end

function _m10_covariate_effects(s::ModelState)
    out = Dict{String,Any}[]
    for c in s.covariates
        push!(out, Dict{String,Any}(
            "model_id" => "B_FINAL",
            "raw_covariate" => c.covariate,
            "resolved_covariate" => nothing,
            "semantic_type" => nothing,
            "target_entity" => nothing,
            "expected_pk_domain" => nothing,
            "target_parameter" => c.parameter,
            "effect_form" => c.shape,
            "beta" => _m10_clean(c.beta),
            "delta_bic_vs_base" => _m10_clean(c.delta_bic),
            "bic" => _m10_clean(s.bic),
            "rse_beta_pct" => _m10_clean(c.rse_pct),
            "source" => c.source,
            "prior_supported" => c.prior_supported,
            # Le SENS de la covariable — ou son absence — est ajouté par `_m10_resolution` après
            # ce dictionnaire (`merge!` plus bas), pour qu'il tienne en un seul endroit.

            "permutation_p" => _m10_clean(c.permutation_p),
            "diagnostic_status" => !isfinite(c.rse_pct) ? "rse_unavailable" :
                                   (c.rse_pct > 100.0 ? "rse_high" : "ok"),
            "warnings" => String[],
            "interpretability_status" => c.shape == "linear" ? "atomic" : "transformed",
            # Ce sans quoi β ne se simule pas sur un patient nouveau : la transformation que le
            # SAEM a reçue, et ses constantes (voir `covariate_transform_reference`). `θ_i = θ ·
            # exp(β · z)` sur un paramètre à lien log. Constantes `nothing` = non mesurées par
            # l'étage qui a posé l'effet : le consommateur le voit, il ne les devine pas.
            "transformation" => let r = covariate_transform_reference(c.shape, c.center, c.reference)
                Dict{String,Any}("kind" => r["kind"], "z" => r["z"],
                                 "center" => _m10_clean(c.center), "scale" => _m10_clean(c.scale),
                                 "reference" => _m10_clean(c.reference),
                                 "parameter_i" => "parameter * exp(beta * z)")
            end,
        ))
        merge!(out[end], _m10_resolution(c))
    end
    return out
end

"""
    _m10_dimension(nom) -> String

Dimension physique du paramètre, dérivée de son nom dans la grammaire compositionnelle.

C'est ce que le portillon C1 du Pilier C contrôle, et c'est CONNAISSABLE sans connaître
les unités du jeu de données : une clairance est un volume par unité de temps quelle que
soit l'unité dans laquelle le volume et le temps sont exprimés. L'unité elle-même reste
`nothing` tant que le jeu ne déclare pas ses unités de base (AMT, DV, TIME) — voir
`_m10_parameter_records`. Une dimension inconnue rend `"unknown"` plutôt qu'une supposition.

⚠️ CE VOCABULAIRE N'APPARTIENT PAS AU PILIER B. Il est celui de `src/pkdt/pillar_c/units.py`,
que le Pilier A émet déjà dans ses `therapeutic_range` depuis 4a5c073. Une première version
de cette fonction rendait `volume_per_time`, `mass_per_volume` et `per_time` — les mêmes
grandeurs sous une seconde orthographe. Le Pilier C aurait alors reçu deux dimensions
identiques que rien ne rapproche, et son portillon serait passé à côté sans rien signaler :
exactement le défaut « le portillon existe, son entrée n'existe pas sous la forme attendue »
réparé ici même pour `parameters` et `residual_error`. Julia ne peut pas importer le module ;
`tests/test_pillar_b_dimension_vocabulary.py` vérifie que ces chaînes en restent un
sous-ensemble, et échoue si l'une des deux listes bouge sans l'autre.

`mass_concentration` pour Km n'est pas qu'un renommage : c'est la dimension des fenêtres
thérapeutiques émises par le Pilier A, donc la seule qui laisse C confronter un Km ajusté
à l'intervalle de concentrations réellement observé.
"""
function _m10_dimension(nom::AbstractString)
    n = uppercase(String(nom))
    n in ("CL", "Q", "CLD", "CL2", "Q2", "Q3") && return "clearance"
    (startswith(n, "V") && !startswith(n, "VMAX")) && return "volume"
    startswith(n, "VMAX") && return "mass_per_time"
    startswith(n, "KM") && return "mass_concentration"
    n in ("TLAG", "MTT", "ALAG", "TK0", "DUR", "D1") && return "time"
    (startswith(n, "K") || n in ("KTR", "KA", "KE", "KEL")) && return "rate"
    n in ("F", "FBIO", "F1") && return "fraction"
    return "unknown"
end

# ─────────────────────────────────────────────────────────────────────────────
# L'UNITÉ DE CHAQUE PARAMÈTRE — LE GARDE-FOU AVAL CONTRE UNE ERREUR D'UNITÉ
#
# Demandée par le Pilier C le 2026-10-04, et sa mesure est sans appel : **0 paramètre sur 326** dans
# tout l'arbre porte une unité. Sans elle, sa porte de magnitude ne peut pas trancher le facteur
# 1 000 de pccp — `CL = 0,0308` est ordinaire en L/h/kg et impossible en L/h, et la porte ne sait pas
# laquelle des deux lire.
#
# CE CHAMP ÉTAIT `nothing` DÉLIBÉRÉMENT, et sa raison est devenue fausse. Le commentaire disait : « le
# Pilier B ne reçoit nulle part les unités de AMT, DV et TIME ; écrire "L/h" serait une supposition ».
# C'était vrai jusqu'au 2026-09-21 et surtout jusqu'à `59ea0f4` : `exposure.concentration_units` du
# profil de composé arrive maintenant au manifeste, et `dv_scale` s'en DÉDUIT. La précondition posée
# est donc remplie — une précondition périmée de plus.
#
# CE QUE L'UNITÉ VAUT, ET SUR QUOI ELLE REPOSE. Le moteur travaille dans un repère : DV ramenée en
# **mg/L** par `dv_scale`, doses en **mg**, temps en **heures**. Les deux premières sont désormais
# déclarées et vérifiées (la garde d'unités de M0 refuse un volume implicite hors de [1, 50 000] L,
# ce qui contrôle le rapport dose/concentration). Le TEMPS, lui, n'est déclaré nulle part : aucun
# fichier NONMEM ne dit si TIME est en heures ou en jours.
#
# On n'invente donc pas : `unit` n'est émise que si l'unité des concentrations est DÉCLARÉE, et
# `unit_basis` dit toujours sur quoi elle repose — y compris « temps supposé en heures ». Le Pilier C
# reçoit ainsi une unité utilisable ET son assise, et peut décider de s'y fier. Le facteur 1 000 de
# pccp venait de la concentration, pas du temps : c'est exactement ce que cette unité attrape.
#
# APPARENT OU NON. Par voie orale, les paramètres publiés et ajustés sont APPARENTS (CL/F, V/F) —
# c'est ce qui rend l'exemption de biodisponibilité du Pilier C applicable au tacrolimus et
# inapplicable à la vancomycine. L'unité le dit (`L/h (apparent, /F)`), sans quoi C comparerait un
# CL/F ajusté à un CL de la littérature.
# ─────────────────────────────────────────────────────────────────────────────
"""
    _m10_unite(dimension, concentration_units, route) -> (unite, assise)

L'unité d'un paramètre dans le repère du moteur, et ce sur quoi elle repose. `(nothing, motif)`
quand elle n'est pas connaissable — jamais une supposition muette."""
function _m10_unite(dimension::AbstractString, concentration_units, route::AbstractString;
                    dose_units::AbstractString="")
    cu = concentration_units === nothing ? "" : strip(String(concentration_units))
    isempty(cu) && return (nothing,
        "unité des concentrations non déclarée par le profil de composé " *
        "(`exposure.concentration_units`) : aucune unité de paramètre n'est connaissable, et la " *
        "supposer est la mécanique de l'incident pccp")
    # Le repère du moteur après `dv_scale` : mg/L, mg, heures.
    apparent = lowercase(route) == "oral"
    suffixe = apparent ? " (apparent, /F)" : ""
    # ⚠️ L'UNITÉ DE DOSE CHANGE CELLE DE V ET DE CL, et le taire serait pire que de ne rien
    # publier : un jeu dosé en mg/kg rend V en L/kg et CL en L/h/kg (Monolix donne 0,47 sur la
    # théophylline), et un consommateur qui lit « L » multiplierait par le poids une seconde fois.
    du = lowercase(strip(String(dose_units)))
    par_kg = du == "mg/kg"
    suf_kg = par_kg ? "/kg" : ""
    base = "DV ramenée en mg/L depuis « $cu » (dv_scale), doses en " *
           (isempty(du) ? "mg (défaut, non déclarée)" : du) *
           ", TEMPS SUPPOSÉ EN HEURES (aucun fichier NONMEM ne déclare l'unité de TIME)" *
           (par_kg ? " ; DOSE PAR KILO, donc V et CL sont PAR KILO — un dosage par kilo revient à " *
                     "imposer V et CL proportionnels au poids, et ce modèle n'est pas celui du " *
                     "même jeu dosé en mg" : "")
    assise = apparent ?
        base * " ; voie orale, donc paramètres APPARENTS (/F)" :
        base * " ; voie $(route), paramètres non apparents"
    d = lowercase(String(dimension))
    d == "clearance"           && return ("L/h" * suf_kg * suffixe, assise)
    d == "volume"              && return ("L" * suf_kg * suffixe, assise)
    d == "rate"                && return ("1/h", assise)
    d == "time"                && return ("h", assise)
    d == "mass_concentration"  && return ("mg/L", assise)
    d == "mass_per_time"       && return ("mg/h" * suf_kg * suffixe, assise)
    d == "dimensionless"       && return ("", assise)
    return (nothing, "dimension « $dimension » sans unité définie dans le repère du moteur ; " *
                     "l'ajouter à `_m10_unite` plutôt que de la deviner en aval")
end

function _m10_parameter_records(s::ModelState; concentration_units=nothing)
    _du = s.dose_units
    # LA VOIE SE DÉDUIT DE LA STRUCTURE AJUSTÉE, et non du profil de composé. La structure est
    # l'autorité : elle dit ce qui a été ajusté, là où le profil dit ce que le composé prétend être.
    # Un `*_iv*` n'a pas de biodisponibilité à porter, tout le reste de la grammaire est oral.
    route = occursin("_iv", lowercase(String(s.structure))) ? "iv" : "oral"
    rows = Dict{String,Any}[]
    for (i, p) in enumerate(s.param_names)
        dim = _m10_dimension(p)
        unite, assise = _m10_unite(dim, concentration_units, route; dose_units=_du)
        push!(rows, Dict{String,Any}(
            "parameter" => p,
            "theta" => i <= length(s.theta) ? _m10_clean(s.theta[i]) : nothing,
            "omega" => i <= length(s.omega) ? _m10_clean(s.omega[i]) : nothing,
            "iiv" => i <= length(s.iiv_mask) ? s.iiv_mask[i] : false,
            "rse_pct" => i <= length(s.rse_pct) ? _m10_clean(s.rse_pct[i]) : nothing,
            "iov" => i <= length(s.omega_k) ? _m10_clean(s.omega_k[i]) : nothing,
            # LA CONVENTION DES EFFETS ALÉATOIRES, ÉCRITE, et les deux formes données.
            #
            # `omega` et `iov` sont des VARIANCES sur l'échelle du lien (log) — `omega_k` vient de
            # `iov_matrix[i,i]`, et `fit_feature_row_engine` calcule `cv = sqrt(omega)·100`. Rien
            # dans le manifeste ne le disait. Or la littérature publie des **CV%** : Woillard donne
            # une IOV de 33 % sur Ktr, qui vaut 0,1089 en variance. Un champ nommé `omega` sans
            # convention déclarée est exactement la manière dont un CV% finit comparé à une
            # variance — le même défaut que l'unité manquante, un cran plus loin.
            #
            # On donne donc LES DEUX, plutôt qu'une étiquette que le consommateur devrait
            # interpréter : la variance telle qu'ajustée, et le CV% qui se compare à la
            # littérature. Aucune mélecture ne reste possible.
            "random_effect_convention" => "variance_on_log_link_scale",
            "omega_cv_pct" => (i <= length(s.omega) && isfinite(s.omega[i]) && s.omega[i] > 0) ?
                              _m10_clean(100.0 * sqrt(s.omega[i])) : nothing,
            "iov_cv_pct" => (i <= length(s.omega_k) && isfinite(s.omega_k[i]) && s.omega_k[i] > 0) ?
                            _m10_clean(100.0 * sqrt(s.omega_k[i])) : nothing,
            "dimension" => dim,
            # L'unité, et l'ASSISE sur laquelle elle repose — voir `_m10_unite`. `nothing` quand
            # l'unité des concentrations n'est pas déclarée : `unit_basis` dit alors POURQUOI, pour
            # que le Pilier C distingue « pas d'avis » de « pas connaissable ».
            "unit" => unite,
            "unit_basis" => assise,
        ))
    end
    return rows
end

"""
    _m10_absorption_limitante(s) -> Union{Bool,Nothing}

Vrai quand l'ABSORPTION est l'étape limitante (cinétique « flip-flop »), `nothing` si indécidable.

À QUOI ÇA SERT, ET POURQUOI C'EST LE PILIER B QUI LE CALCULE. Le Pilier C ne bloque pas sur une
RSE élevée d'un paramètre d'absorption : une constante d'absorption mal estimée déplace la FORME
de la courbe, pas son AIRE, et l'exposition dérive de la clairance et du volume. La règle est
juste — sauf en flip-flop. Quand ka < ke, c'est l'absorption qui gouverne la pente terminale, et
un ka non estimé rend alors l'exposition arbitraire : le seul cas où la moitié non bloquante de
la règle a tort. C'est le Pilier B qui a les paramètres et leur incertitude ; C n'aurait que
leurs valeurs.

Comparaison faite sur les constantes, pas sur les noms : ka (ou ktr pour un modèle à transit)
contre ke = CL/V. Une élimination de Michaelis-Menten n'a pas de CL, donc pas de ke constante :
on rend `nothing` et C s'abstient, plutôt que de comparer ce qui n'est pas comparable.
"""
function _m10_absorption_limitante(s::ModelState)
    val = Dict{String,Float64}()
    for (i, p) in enumerate(s.param_names)
        i <= length(s.theta) && (val[uppercase(String(p))] = Float64(s.theta[i]))
    end
    ka = get(val, "KA", get(val, "KTR", NaN))
    cl = get(val, "CL", NaN)
    v  = get(val, "V1", get(val, "V", NaN))
    # Michaelis-Menten (Vmax/Km sans CL), voie IV, ou paramètre manquant : rien à comparer.
    (isfinite(ka) && isfinite(cl) && isfinite(v) && v > 0 && ka > 0) || return nothing
    return ka < cl / v
end

function _m10_model_entry(s::ModelState, covariate_effects::Vector{Dict{String,Any}};
                          concentration_units=nothing)
    score = Dict{String,Any}(
        "bic" => _m10_clean(s.bic),
        "ofv" => _m10_clean(s.ofv),
        "rse_max_pct" => _m10_clean(get(s.diagnostics, "rse_max_pct", NaN)),
        "cwres_mean" => _m10_clean(get(s.diagnostics, "cwres_mean", NaN)),
        "cwres_sd" => _m10_clean(get(s.diagnostics, "cwres_sd", NaN)),
        "verification_status" => get(s.verification, "status", "not_run"),
    )
    row = Dict{String,Any}(
        "model_id" => "B_FINAL",
        "covariate" => isempty(covariate_effects) ? "" : join([String(e["raw_covariate"]) for e in covariate_effects], "+"),
        "parameter" => isempty(covariate_effects) ? "" : join([String(e["target_parameter"]) for e in covariate_effects], "+"),
        "score" => score,
        "covariate_effects" => covariate_effects,
        "structural_model" => s.structure,
        # Objet et non chaîne : `pkdt.pillar_c.schemas` déclare depuis toujours
        # `residual_error: dict`, le Pilier B émettait une chaîne, et le portillon C
        # « sigma > 0 » n'avait donc aucune valeur à contrôler. La forme reste sous `form`.
        "residual_error" => Dict{String,Any}(
            "form" => s.residual_error,
            "sigma_prop" => _m10_clean(s.sigma_prop),
            "sigma_add" => _m10_clean(s.sigma_add),
        ),
        "parameters" => _m10_parameter_records(s; concentration_units=concentration_units),
        # Demandé par le Pilier C : quand il vaut `true`, il bascule la dimension `rate` de
        # rapportée à bloquante pour ce modèle. `nothing` = indécidable, C s'abstient.
        "absorption_rate_limiting" => _m10_absorption_limitante(s),
    )
    gains = [Float64(e["delta_bic_vs_base"]) for e in covariate_effects
             if e["delta_bic_vs_base"] !== nothing]
    isempty(gains) || (row["delta_bic"] = sum(gains))
    return row
end

"""
    _m10_definition_cohorte(chemin_jeu) -> Union{Dict,Nothing}

Définition de cohorte déclarée à côté du jeu de données (`<jeu>.resume.json`), ou `nothing`.

Le sous-ensemble ajusté par le Pilier B n'est PAS celui des autres piliers, et il n'a pas à
l'être : un ajustement popPK et un décodage d'états n'ont pas les mêmes exigences
d'identifiabilité. Ce qu'un manifeste doit en revanche à son consommateur, c'est de DÉCLARER
son sous-ensemble — critères d'inclusion, effectifs, exclusions et leur motif — pour que le
Pilier C le lise comme une note de transportabilité plutôt que de le supposer représentatif.

Sur la cohorte vancomycine MIMIC-IV, ce fichier porte les trois chiffres sans lesquels le
manifeste se surestime : 4 688 dosages écartés faute de dose tracée (une exclusion DIRIGÉE,
qui ne tire pas la clairance au hasard), 1 662 sujets éligibles pour 100 tirés, et 90,9 % des
dosages à six heures ou plus de la dose — un volume faiblement informé, donc un 2-cmt qui
n'est pas identifiable ici quoi qu'en dise le BIC.
"""
function _m10_definition_cohorte(chemin_jeu::AbstractString)
    isempty(chemin_jeu) && return nothing
    voisin = replace(String(chemin_jeu), r"\.csv$"i => ".resume.json")
    (voisin == chemin_jeu || !isfile(voisin)) && return nothing
    try
        return copy(JSON3.read(read(voisin, String), Dict{String,Any}))
    catch err
        # Un sidecar illisible ne doit pas emporter l'export : il doit se voir.
        return Dict{String,Any}("lecture_impossible" => voisin, "erreur" => string(err))
    end
end

"""
    _m10_backfill_references!(s) -> Vector{String}

Pose la référence de transformation des effets qui n'en ont pas (état écrit par un étage antérieur
au 2026-09-21, ou repris d'un point de reprise ancien). La référence est une propriété du JEU et de la
forme — médiane, écart-type sur les premières lignes des sujets retenus — pas de l'ajustement : la
recalculer ici donne exactement ce que M3/M6 auraient stocké. Rend les effets restés sans référence
(jeu illisible, covariable absente) — ils sont dits, pas devinés."""
function _m10_backfill_references!(s::ModelState)
    manquants = [e for e in s.covariates if isnan(e.center) && isnan(e.scale) && isnan(e.reference) &&
                 !(lowercase(e.shape) in ("binary", "constant"))]
    isempty(manquants) && return String[]
    rows = try
        df = CSV.read(s.dataset, DataFrame)
        _, kept = load_subjects(df; dv_scale=s.dv_scale > 0 ? s.dv_scale : 1.0)
        first_subject_covariates(df, kept)
    catch err
        @warn "M10 : références de transformation non recalculables — jeu illisible" dataset=s.dataset err
        return [string(e.covariate, "->", e.parameter) for e in manquants]
    end
    restes = String[]
    for e in manquants
        vals = col_as_float(rows, String(e.covariate))
        payload = all(isnan, vals) ? nothing :
                  _m6_shape_values(vals, _m6_normalized_shape(String(e.shape), vals))
        if payload === nothing
            push!(restes, string(e.covariate, "->", e.parameter)); continue
        end
        r = covariate_transform_reference(payload[2], payload[3], payload[4])
        e.center = r["center"]; e.scale = r["scale"]; e.reference = r["reference"]
    end
    return restes
end

_m10_by_parameter(s::ModelState) =
    isempty(s.estimability_by_parameter) ? nothing : Dict{String,Any}(s.estimability_by_parameter)

function _m10_summary(s::ModelState, dataset_id::String, compound::String;
                      compound_source::String="operator_declared")
    return Dict{String,Any}(
        "schema_version" => "pillar_b_staged_summary_v0.1",
        "dataset_id" => dataset_id,
        "source_dataset" => s.dataset,
        # `nothing` quand le jeu ne déclare rien : l'absence de définition de cohorte est une
        # information pour le consommateur, pas une clé à taire.
        "cohort_definition" => _m10_definition_cohorte(s.dataset),
        "compound" => compound,
        "compound_source" => compound_source,
        "engine" => s.engine,
        "structural_model" => s.structure,
        "structural_basis" => s.structure_basis,
        "parallel_structural_model" => isempty(s.structure_parallel) ? nothing : s.structure_parallel,
        # ── LES CANDIDATS NON ÉVALUÉS DANS LE BUDGET, DANS LE MANIFESTE ─────────────────────
        # Sans ce champ, un consommateur lit « structural_model » comme « la meilleure des 16 »,
        # alors que c'est « la meilleure des ÉVALUÉES ». Un candidat tronqué par la limite de
        # temps par candidat est exclu de l'arbitrage du BIC — le BIC d'une optimisation tronquée
        # n'est pas comparable à celui d'une convergée — et il doit traverser la frontière.
        # ⚠️ Une liste VIDE veut dire « aucun candidat tronqué », PAS « pas de limite » : la
        # limite employée est dans `structural_candidate_time_budget_s`, et 0 y signifie illimité.
        "structural_candidates_not_evaluated_within_budget" =>
            get(s.verification, "m2_non_evalues_dans_le_budget", Any[]),
        # ⚠️ LU DE L'ÉTAT, PAS DE L'ENVIRONNEMENT. M10 tourne souvent dans un autre process que
        # M2, où `PKDT_B_FIT_BUDGET_S` peut valoir autre chose : relire l'environnement ici
        # étiquetterait le run avec une limite qui n'est pas celle qui l'a produit. Même défaut
        # que `n_transit` avant le 2026-10-06. `nothing` dit « cet état ne la consigne pas »,
        # ce qui n'est pas « illimité » (0).
        "structural_candidate_time_budget_s" =>
            get(s.verification, "m2_budget_par_candidat_s", nothing),
        # ── D'OÙ VIENT LE PRIOR, ET PAR QUOI IL A ÉTÉ APPARIÉ ───────────────────────────────
        # `prior_supported = false` sur un effet avait deux causes que RIEN ne distinguait chez le
        # consommateur : le Pilier A ne soutient pas cette paire, ou bien aucun prior n'a été lu /
        # aucune colonne n'a pu être appariée au vocabulaire de A. Ce bloc nomme la cause :
        # l'origine du fichier de priors (`compound` / `dataset_stem` / `default` / `cli` /
        # `aucun_explicite` / `absent`), celle du COVARIATE_DICTIONARY qui porte le sens des
        # colonnes, la clé d'appariement, et le motif PAR COLONNE quand elle n'est soutenue par
        # rien. `nothing` dit « cet état ne le consigne pas », ce qui n'est pas « aucun prior ».
        "covariate_prior_source" => get(s.verification, "m3_priors", nothing),
        # ── PAR QUELLE MÉTHODE LE MODÈLE DE COVARIABLES A ÉTÉ CHOISI ────────────────────────
        # `covariate_model_origin` dit imposé/découvert ; ceci dit COMMENT. `atomic` est le
        # classement marginal un-à-un, `conditional` la sélection pas-à-pas dans le modèle JOINT :
        # deux méthodes, deux comportements de type I, et aucune clé ne les distinguait dans les
        # manifestes (relus le 18/10). `run_all.jl` n'expose pas les drapeaux de sélection — son M3
        # est donc toujours `atomic`, ce que ce champ rend lisible sans avoir à deviner le driver.
        "covariate_selection" => get(s.verification, "m3_selection", nothing),
        # ── LA RÉFÉRENCE DU ΔBIC, RÉSOLUE ICI PARCE QUE LE SUMMARY NE PORTE PAS `verification` ──
        # Mesuré le 2026-10-31 sur un `PIPE_V2_SUMMARY.json` réel : il n'a AUCUNE clé
        # `verification`. Le producteur Python lit pourtant `summary["verification"][...]` pour
        # plusieurs champs — un tel accès rend donc `nothing` sur un summary Julia, et le champ
        # serait INERTE. La convention de ce fichier est de RÉSOUDRE la sous-clé en une clé de
        # premier niveau (c'est ce que fait `covariate_prior_source` pour `m3_priors`), et c'est
        # celle-là que le lecteur doit prendre.
        "covariate_delta_bic_reference" => get(s.verification, "m3_reference_c1", nothing),
        # ── LES IMPUTATIONS, RÉSOLUES ICI POUR LA MÊME RAISON ───────────────────────────────
        # Mesuré le 2026-10-31 : `m3_imputations` n'était NI au premier niveau de ce summary NI
        # atteignable par une clé `verification` (ce summary n'en a pas). Le producteur Python la
        # lisait par `summary["verification"]["m3_imputations"]` et rendait donc toujours `nothing`
        # — un champ ajouté le matin même, et inerte le soir. C'est la variante la plus discrète du
        # défaut du 2026-10-04, parce que la règle d'imputation, elle, fonctionnait.
        "covariate_imputations" => get(s.verification, "m3_imputations", nothing),
        "param_estimability" => s.estimability,
        "param_estimability_by_parameter" => _m10_by_parameter(s),
        "M_FINAL_effects" => [string(c.covariate, "->", c.parameter) for c in s.covariates],
        "M_FINAL_betas" => Dict{String,Any}(string(c.covariate, "->", c.parameter) => _m10_clean(c.beta)
                                           for c in s.covariates),
        "M_FINAL_sigma" => Dict{String,Any}("residual_error" => s.residual_error,
                                            "sigma_add" => _m10_clean(s.sigma_add),
                                            "sigma_prop" => _m10_clean(s.sigma_prop)),
        "bic" => _m10_clean(s.bic),
        "ofv" => _m10_clean(s.ofv),
        "converged" => s.converged,
        # ⚠️ `converged` CONFOND cinq choses : la règle d'arrêt a-t-elle tiré, la marginale est-elle
        # finie, MM est-il identifié, aucun paramètre ne bute-t-il — et son complément y ajoute
        # « allé au bout de son budget ». Il est conservé parce que Pillar C le lit (I-C4) ; les
        # cinq faits sont publiés À CÔTÉ pour qu'un consommateur puisse lire LEQUEL a échoué.
        # `bic_interpretable` est celui dont dépend la sélection de structure depuis le 2026-10-11.
        "stopped_by_rule" => s.stopped_by_rule,
        "completed_budget" => s.completed_budget,
        "at_bound" => s.at_bound,
        "marginal_truncated" => s.marginal_truncated,
        "mm_not_identified" => s.mm_not_identified,
        "bic_interpretable" => s.bic_interpretable,
        "verification_status" => get(s.verification, "status", "not_run"),
    )
end

"""
    options_m10_cli(a::Dict{String,String}) -> NamedTuple

Les arguments nommés que `run_m10` doit recevoir d'une ligne de commande — composé, unité des
concentrations, et les deux drapeaux — assemblés UNE fois, dans `src`, pour que le câblage soit
testable.

POURQUOI CETTE FONCTION EXISTE, et c'est la troisième fois que le même défaut coûte un artefact :
une capacité de `src` dont le SITE D'APPEL ne passe pas l'argument est une capacité absente, et elle
se documente comme présente. Trois occurrences :
  · les priors de covariables — `run_m3` avait le paramètre, le chemin étagé ne le passait pas :
    treize manifestes v15 avec 0 effet `prior_supported` (roadmap, 2026-10-01) ;
  · `source_dataset` — M0 et M2 lisaient une autre vraisemblance que M3+ (2026-10-02) ;
  · l'unité des concentrations — `run_all.jl` la passait, `run_stage.jl` non, et le Pilier C a
    mesuré le 2026-10-04 que AUCUN des manifestes du disque n'en portait. Le profil vancomycine
    affirmait pourtant que « M10 l'écrit dans le manifeste quand on passe `--profile` » : vrai sur
    le chemin mono-passe, faux sur celui que la chaîne exécute.
`test/manifest_per_parameter.jl` éprouve cette fonction, pas la prose d'un commentaire.
"""
function options_m10_cli(a::Dict{String,String})
    cmpd, cmpd_source = compose_du_profil(a)
    unites, unites_source = unites_declarees(a)
    vrai(k, defaut) = lowercase(get(a, k, get(a, replace(k, "-" => "_"), defaut))) in
                      ("1", "true", "yes", "y")
    return (; dataset_id=get(a, "dataset-id", get(a, "dataset_id", "")),
            compound=cmpd, compound_source=cmpd_source,
            concentration_units=unites, concentration_units_source=unites_source,
            require_m9=vrai("require-m9", "true"),
            fail_on_unverified=vrai("fail-on-unverified", "false"))
end

"""M10 — exporte le manifeste B→C depuis l'état staged courant."""
function run_m10(s::ModelState; dataset_id::String="", compound::String="",
                 compound_source::String="operator_declared",
                 concentration_units::String="", concentration_units_source::String="",
                 require_m9::Bool=true,
                 fail_on_unverified::Bool=false)
    isempty(s.structure) && error("M10 : aucune structure — M2 doit avoir tourné")
    require_m9 && isempty(s.verification) &&
        error("M10 : M9 doit avoir tourné avant l'export final")

    dsid = _m10_dataset_id(s, dataset_id)
    cmpd, cmpd_source = _m10_compound(s, compound, dsid; source=compound_source)
    m9_status = String(get(s.verification, "status", "not_run"))
    reference_ready = Bool(get(s.verification, "reference_ready", false))
    fail_on_unverified && !reference_ready &&
        error("M10 : M9 n'est pas reference_ready (status=$m9_status)")

    sans_reference = _m10_backfill_references!(s)
    # ⚠️ AVANT TOUTE LECTURE DE `c.beta` / `c.rse_pct` — `_m10_covariate_effects` en dérive
    # `diagnostic_status` et `precision_without_meaning`, et `M_FINAL_betas` plus bas relit
    # `c.beta`. Un rafraîchissement place APRÈS l'un d'eux laisserait un champ dérivé du périmé.
    _cov_sans_ajustement_final = _m10_rafraichir_covariables_depuis_l_ajustement_final!(s)
    isempty(_cov_sans_ajustement_final) || push!(s.warnings,
        "M10 : $(length(_cov_sans_ajustement_final)) champ(s) de covariable introuvable(s) dans " *
        "les diagnostics de l'ajustement FINAL (" *
        join(first(_cov_sans_ajustement_final, 6), ", ") *
        ") — ils sortent à NaN plutôt que de porter la valeur d'un étage antérieur, qui serait " *
        "celle d'un AUTRE ajustement. Un consommateur qui compare un signe de β doit le savoir.")
    covariate_effects = _m10_covariate_effects(s)
    # L'unité des concentrations, déclarée par le profil de composé, descend jusqu'à CHAQUE
    # enregistrement de paramètre : c'est elle qui rend la porte de magnitude du Pilier C capable de
    # trancher un facteur 1 000 (`CL = 0,0308` est ordinaire en L/h/kg, impossible en L/h).
    models = [_m10_model_entry(s, covariate_effects;
                               concentration_units=isempty(concentration_units) ? nothing :
                                                   concentration_units)]
    # ── D'OÙ VIENT LE MODÈLE PARALLÈLE, ET POURQUOI ÇA DOIT SE DÉCLARER ──────────────────────
    # Le Pilier C n'ÉLÈVE un parallèle que s'il déclare être un prior de forme de données
    # (`reconciliation/engine.py` : `par_basis in ("xgboost_data_shape_prior",
    # "data_shape_xgboost")`), et refuse d'élever un parallèle muet — garde posée le 2026-08-24
    # après un incident mesuré sur la théophylline, où C réinstallait `1cmt_lag_Ffix` que
    # l'adjudicateur venait d'écarter au profit du modèle publié. CE PRODUCTEUR N'ÉCRIVAIT PAS LA
    # BASE : le pont Python l'écrivait (`bridges/manifest_export.py`), M10 jamais, et le champ
    # n'a jamais existé côté Julia. Un parallèle venu du chemin étagé arrivait donc muet chez C,
    # donc non élevable — non par circonstance mais par construction (diagnostiqué avec le
    # couloir C, 2026-10-23 ; même famille que `concentration_units` le 04/10 et que
    # `bootstrap_stability`).
    #
    # LE VOCABULAIRE EST CELUI DU PONT, mot pour mot — `bic`, `bic_runner_up`,
    # `xgboost_data_shape_prior` — parce que c'est celui que le verrou de C teste : un quatrième
    # synonyme ferait échouer l'élévation SILENCIEUSEMENT.
    #
    # La provenance est connue ici, elle n'était simplement pas écrite :
    #   · `basis == "adjudicator"` → l'adjudicateur a RENVERSÉ le choix BIC (`m2_structure.jl:355`,
    #     `runner_up = sel`), donc le primaire est la forme de données et l'ALTERNATIVE est le
    #     choix BIC : `"bic"`. Même règle que le pont, qui rend `"bic"` quand
    #     `primary_basis == "data_shape_xgboost"`.
    #   · sinon → le parallèle est le second d'un EX-AEQUO de BIC (`stages.jl:274-277`, à
    #     `BIC_TIE_TOL` près) : `"bic_runner_up"`.
    # On compare la base NUE : `s.structure_basis` peut porter un suffixe `+chain_length_searched`,
    # et `"adjudicator_agrees_bic"` ne doit PAS être pris pour `"adjudicator"` — l'accord laisse le
    # primaire au BIC, donc son parallèle est bien un ex-aequo.
    #
    # ⚠️ M10 NE PEUT PAS ÉMETTRE `xgboost_data_shape_prior`, ET CE N'EST PAS UN OUBLI.
    # Un `runner_up` n'existe que par un ex-aequo de BIC ou par un renversement de l'adjudicateur ;
    # le pick du prior de forme n'est JAMAIS conservé comme alternative quand l'adjudicateur ne
    # renverse pas. Donc ce commit rend le champ HONNÊTE et déclaré, il ne rend PAS l'élévation de
    # C atteignable sur le chemin étagé : il y faudrait que la boucle séquentielle garde le pick du
    # prior en parallèle, ce que la doctrine du pilier annonce et qu'aucun code ne fait. Décision
    # de politique de sélection, donc réservée au propriétaire.
    _base_nue = first(split(s.structure_basis, '+'))
    parallel_model = isempty(s.structure_parallel) ? nothing : Dict{String,Any}(
        "model_id" => "B_PARALLEL",
        "structural_model" => s.structure_parallel,
        "selection_basis" => _base_nue == "adjudicator" ? "bic" : "bic_runner_up",
        "primary_structure" => s.structure,
        "primary_basis" => s.structure_basis,
        "reason" => "conservé pour arbitrage aval; BIC absolu non recalculé ici",
    )
    # Un paramètre structurel au-dessus de 30 % de RSE est accepté jusqu'à 50 % mais SIGNALÉ
    # (propriétaire, 2026-11-06) : le signalement porte sur le modèle FINAL, pas sur celui de M3.
    _rse_sig = [string(n, " ", round(Float64(r), digits=1), " %")
                for (n, r) in zip(s.param_names, s.rse_pct)
                if r !== nothing && isfinite(Float64(r)) && Float64(r) > SEUIL_RSE_EFFETS_FIXES]
    s.verification["rse_parametre_signalee"] = _rse_sig
    isempty(_rse_sig) || push!(s.warnings, "RSE de paramètre structurel au-dessus de " *
                               string(SEUIL_RSE_EFFETS_FIXES) * " % : " * join(_rse_sig, ", "))
    warnings = unique(copy(s.warnings))
    isempty(sans_reference) ||
        push!(warnings, "M10 : référence de transformation non mesurable pour " *
                        join(sans_reference, ", ") * " — β non simulable hors du pilier pour ces effets.")
    if !reference_ready
        msg = "M10 : manifeste exporté avec réserves M9; calibration/benchmark requis avant usage référence."
        msg in warnings || push!(warnings, msg)
    end

    manifest = Dict{String,Any}(
        "manifest_id" => "B_TO_C_$(dsid)",
        "schema_version" => M10_MANIFEST_VERSION,
        "producer" => "pkdt.pillar_b",
        "consumer" => "pkdt.pillar_c",
        "mock_status" => "real_export",
        "validation_status" => "schema_validated",
        "coefficient_status" => "not_calibrated",
        "calibration_required" => true,
        "dataset_id" => dsid,
        "compound" => cmpd,
        "compound_source" => cmpd_source,
        # Promis au contrat (`8432d62`) et écrit dans le seul résumé : le manifeste vancomycine v14
        # portait `cohort_definition: null` avec le sidecar `.resume.json` à côté du jeu. C lit le
        # MANIFESTE, pas le résumé — la note de transportabilité doit être là où il la cherche.
        "source_dataset" => s.dataset,
        "cohort_definition" => _m10_definition_cohorte(s.dataset),
        # L'unité des concentrations : le jeu ne la porte pas et B ne la devine pas. Déclarée par
        # `--dv_units` ou par `exposure.concentration_units` du profil ; sinon `nothing`, et le
        # consommateur prend la sienne EN LE SACHANT (l'exposition la lisait de l'analyte du profil).
        "concentration_units" => isempty(concentration_units) ? nothing : concentration_units,
        "concentration_units_source" => isempty(concentration_units) ? nothing : concentration_units_source,
        # LA LONGUEUR DE LA CHAÎNE DE TRANSIT, ET QUI L'A DÉCIDÉE — ajouté le 2026-10-06.
        #
        # ⚠️ HYPOTHÈSE CACHÉE jusque-là. `PKDT_B_N_TRANSIT` (défaut **3**) façonne le modèle
        # d'absorption, n'est écrite par AUCUN étage, et n'apparaissait nulle part ici : **toute
        # campagne de découverte qui ne l'avait pas déclarée a tourné avec une chaîne à 3 sans que
        # son consommateur puisse le savoir**. Même défaut que les unités du 04/10 — un réglage qui
        # façonne le modèle et que le consommateur ne voit pas.
        #
        # ET CE N'EST PAS UNE COQUETTERIE DE TRAÇABILITÉ : mesuré par le couloir O le 2026-10-06 sur
        # ce jeu, sans IOV, une chaîne à 7 bat la chaîne à 4 de l'article de **168 points** en
        # échantillonnage d'importance (5 773,7 contre 5 941,3), covariables inchangées. La longueur
        # est donc un choix de modèle de premier ordre, et un manifeste qui la taisait laissait C
        # réconcilier des β issus d'une absorption dont il ignorait la forme.
        #
        # Lu de l'ÉTAT (posé par M0) et NON de l'environnement : M10 tourne souvent dans un autre
        # process, où la variable peut avoir changé. L'étiqueter depuis l'environnement décrirait un
        # réglage qui n'est pas celui qui a produit le modèle.
        "transit_chain" => occursin("transit", s.structure) ? Dict{String,Any}(
            "n_transit" => s.n_transit > 0 ? s.n_transit : nothing,
            # ⚠️ `null` DIT « JE NE SAIS PAS » ; IL NE DIT PAS POURQUOI, et la raison change ce que
            # le consommateur peut faire. Mesuré le 2026-10-11 sur les 53 états à structure de
            # transit du disque : **37 n'ont pas le champ, 15 l'ont à 0, UN porte une vraie
            # longueur**. La cause dominante n'est donc pas un oubli de l'opérateur mais une reprise
            # depuis un point de reprise ANTÉRIEUR au champ (ajouté le 2026-10-06) : le run a bien
            # tourné avec une chaîne précise, personne ne l'a consignée. Un consommateur qui lit
            # « inconnu parce que l'état précède le champ » sait qu'il peut retrouver la valeur dans
            # le journal du run ; un consommateur qui lit `null` seul ne sait rien.
            #
            # Et le coût est mesuré : ce même jour, un export d'EBE reconstruit avec la chaîne par
            # DÉFAUT (3) au lieu de celle de la campagne (4) a rendu un OFV à **305 points** de
            # celui de l'état. La longueur taisante n'est pas une imprécision de traçabilité, c'est
            # un autre modèle.
            "n_transit_source" => isempty(s.n_transit_source) ?
                (s.n_transit > 0 ? "recorded_without_source" : "unknown_state_predates_field") :
                s.n_transit_source,
            "mtt_relation" => "MTT = n_transit / KTR",
            "note" => "la dose entre dans le compartiment 1, donc n compartiments = n transferts",
        ) : nothing,
        "primary_structural_model" => s.structure,
        "structural_basis" => s.structure_basis,
        "bic_selected_model" => s.structure,
        "param_estimability" => s.estimability,
        # Par paramètre (noms AppJP) : ce que C lit pour juger une covariable sur le paramètre
        # qu'elle touche, au lieu du drapeau modèle-entier. `nothing` tant que M2 n'a pas jugé.
        "param_estimability_by_parameter" => _m10_by_parameter(s),
        "metric_name" => "delta_bic",
        "lower_metric_is_better" => false,
        "equivalence_delta" => 2.0,
        "models" => models,
        "pillar_b_version" => M10_PILLAR_B_VERSION,
        "engine" => s.engine,
        "engine_commit" => s.engine_commit,
        "model_state_schema_version" => s.schema_version,
        "comparability_key" => Dict{String,Any}(
            "dataset_fingerprint" => s.dataset_fingerprint,
            "n_subjects" => s.n_subjects,
            "n_obs" => s.n_obs,
            "iov" => s.iov,
            "n_burnin" => s.n_burnin,
            "n_conv" => s.n_conv,
            "engine" => s.engine,
        ),
        "selected_models" => Dict{String,Any}("final" => models[1]),
        "parallel_model" => parallel_model,
        # Rempli par M2 depuis le POOL COMPARABLE. Vide, le Pilier C rendait
        # `chosen_structure = null` (`reconciliation/engine.py:95-99`) : le handover était cassé.
        "structural_candidates" => Any[c for c in s.structural_candidates],
        "structural_rescued" => Any[c for c in s.structural_rescued],
        "covariate_effects" => covariate_effects,
        # IMPOSÉ ou DÉCOUVERT : voir `_m10_origine_covariables`. `"imposed_replication"` = ce
        # manifeste est une VALIDATION contre une spécification donnée, pas un criblage.
        "covariate_model_origin" => _m10_origine_covariables(covariate_effects),
        # V17-8 : le statut du rejeu de M7, en haut du manifeste et non dans `warnings` — voir
        # `_m10_rejeu_m7`. Miroir de `_m7_replay` côté Python.
        "m7_replay" => _m10_rejeu_m7(s),
        # QUI A DÉCIDÉ LA FORME DE L'ERREUR RÉSIDUELLE — même raison, même place, en haut du
        # manifeste. `imposed` = déclarée par `--residual-error`, donc ce manifeste valide une
        # spécification et n'a rien criblé sur l'erreur ; `discovered` = M5 a comparé les trois
        # formes par BIC ; `not_decided` = M5 n'a pas tourné, et la forme sous `models[].residual_error`
        # n'est que le défaut du champ. Un consommateur ne doit pas avoir à parcourir les artefacts
        # pour distinguer les trois, et il ne doit pas lire « combined choisie » là où personne n'a
        # choisi.
        "residual_error_origin" => _m10_origine_erreur_residuelle(s),
        # L'UNITÉ DE DOSE DÉCLARÉE, miroir de `concentration_units` : `mg` par défaut, `mg/kg`
        # quand le jeu est dosé par kilo. Elle n'est PAS cosmétique — elle décide l'unité de V et
        # de CL sous `parameters[]`, et un consommateur qui la rate multiplie par le poids deux
        # fois. `null` quand rien n'a été déclaré (donc `mg`, le défaut, et le dire).
        # LES OBSERVATIONS ECARTEES, ET LEUR MOTIF. Une exclusion muette est ce qui a permis au
        # BIC de penaliser sur un `n` que la vraisemblance n'avait pas lu : 132 contre 123 publies
        # sur `monolix_bench/theophylline.csv`, pour neuf lignes a `DV = 0` que le pilier ecartait
        # et que la relecture du noyau gardait (2026-10-26). `nothing` = non compte, a distinguer
        # de 0 : zero est une mesure.
        "observations_excluded" => s.dv_zero_ecartees < 0 ? nothing :
            Dict{String,Any}("dv_zero" => s.dv_zero_ecartees,
                             "reason" => "DV = 0 exactement : ecartee par les DEUX lecteurs " *
                                         "(predicat `observation_retenue`). Un zero mesure qui " *
                                         "doit entrer le fait comme donnee CENSUREE a gauche."),
        "dose_units" => isempty(s.dose_units) ? nothing : s.dose_units,
        "dose_units_source" => isempty(s.dose_units_source) ? nothing : s.dose_units_source,
        # ET SI CETTE FORME EST ADMISSIBLE. M5 est une étape de SÉCURITÉ : elle choisit entre
        # additif, proportionnel et combiné, et le BIC n'arbitre QU'ENTRE LES ADMISSIBLES. Quand
        # AUCUN des trois ne l'est, le modèle publié est retenu PAR DÉFAUT, et un consommateur ne
        # doit pas pouvoir le lire comme un choix (demande du propriétaire via O, 2026-10-26).
        # ⚠️ `nothing` et jamais `"admissible"` quand M5 n'a pas tourné : l'absence d'un verdict
        # n'est pas un verdict favorable. Le pendant Python lit le MÊME bloc d'état, et
        # `tests/test_pillar_b_origines_proposeur_politique.py` refuse un champ posé d'un seul côté.
        "residual_error_admissibility" => _m10_admissibilite_erreur(s, "statut"),
        "residual_error_admissibility_by_model" => _m10_admissibilite_erreur(s, "par_modele"),
        # QUI A DÉCIDÉ L'ORDRE DES CANDIDATS, ET AVEC QUEL MODÈLE (lignes 3 et 4 du gel).
        # ⚠️ `nothing` et jamais la valeur nominale quand rien n'a été décidé : l'absence d'une
        # trace n'est pas la preuve d'une décision. Le pendant Python
        # (`manifest_export._origine_depuis_etat`) rend `None` dans le même cas, et
        # `tests/test_pillar_b_origines_proposeur_politique.py` refuse un champ posé d'un seul côté.
        "proposer_origin" => s.proposer_origin == "not_decided" ? nothing : s.proposer_origin,
        "policy_origin" => s.policy_origin == "not_decided" ? nothing : s.policy_origin,
        "models_sha256" => isempty(s.modeles_sha256) ? nothing : s.modeles_sha256,
        "not_testable_appu_modules" => Any[],
        "equivalent_or_alternative_models" => Any[],
        # Produit par M9 sur les MÊMES rééchantillons pour le primaire et le parallèle. `nothing` en
        # dur ici faisait lire 0.0 au Pilier C (`engine.py:100-104`), donc le modèle parallèle ne
        # pouvait JAMAIS être élevé au-dessus du choix BIC : l'invariant « le BIC n'est pas le seul
        # critère » était désactivé sans que rien ne le signale.
        "bootstrap_stability" => isempty(s.bootstrap_stability) ? nothing : s.bootstrap_stability,
        "flux_ude_diagnostic" => isempty(s.flux_correction) ? nothing : s.flux_correction,
        "diagnostics" => Dict{String,Any}(
            "validation_status" => m9_status,
            "reference_ready" => reference_ready,
            "rse_available" => get(s.diagnostics, "rse_available", false),
            "shrinkage_available" => get(s.diagnostics, "eta_shrinkage_available", false),
            "cwres_available" => get(s.diagnostics, "cwres_available", false),
            "xgboost_feature_count" => length(s.diagnostics),
        ),
        # ── LIGNE 8 DU GEL : LES DIAGNOSTICS DU MODÈLE RETENU, NOMMÉS COMME TELS ────────────────
        # Ils transitaient déjà sous `xgboost_features` (le dict entier est exporté), mais un
        # consommateur qui cherche la qualité des modes du modèle RETENU ne va pas la chercher dans
        # un sac de traits d'apprentissage — et c'est en lisant `base_fit_diagnostics`, qui décrit
        # le PREMIER ajustement de M0, qu'une preuve a été citée sur le mauvais modèle le
        # 2026-10-26. Les deux blocs existent donc côte à côte, chacun disant de QUEL ajustement
        # il parle. Une clé absente rend `nothing` et non 0 : « non publié » n'est pas « zéro ».
        "retained_fit_mode_quality" => Dict{String,Any}(
            c => get(s.diagnostics, c, nothing) for c in CHAMPS_QUALITE_MODES),
        "retained_fit_steady_state" => Dict{String,Any}(
            c => get(s.diagnostics, c, nothing) for c in CHAMPS_SS_PAR_ETAGE),
        # ── LIGNE 9 : LA MÉTHODE DE CALCUL DE LA RSE DES ω, À CÔTÉ DE LA VALEUR ────────────────
        # Exigence du propriétaire (2026-10-27) : un consommateur qui lit `omega_rse_max_pct` doit
        # savoir d'OÙ il vient, sans quoi il le lira comme une précision comparable à celle d'une
        # FIM. Les DEUX producteurs le déclarent, et le garde de symétrie couvre ce champ.
        "omega_rse_method" => "sample_variance_wishart_approx_function_of_n_subjects_only",
        "omega_rse_method_declaration" => "La RSE des omega N'EST PAS une erreur-type de vraisemblance : elle vient d'une approximation de Wishart sur les EBE, se = sqrt(2*Omega^2/(n_sujets-1)), dont le RAPPORT a Omega s'annule exactement. Sur une Omega DIAGONALE elle vaut donc 100*sqrt(2/(n-1)), une fonction du SEUL nombre de sujets : elle ne mesure pas la precision de l'estimation de ce modele-ci et ne se compare pas a une RSE de FIM (Monolix, nlmixr2). Les termes HORS DIAGONALE d'une Omega pleine, eux, portent de l'information.",
        "base_fit_mode_quality_is_first_fit" => (
            "`base_fit_diagnostics` (prefixe `base_`) decrit le PREMIER ajustement de M0, pas le " *
            "modele retenu ; `retained_fit_*` ci-dessus decrit le modele que ce manifeste publie."),
        "verification" => s.verification,
        "xgboost_features" => s.diagnostics,
        # ── L29 : LES CANDIDATS ÉVALUÉS, COUPÉS ET EN ÉCHEC, PAR ÉTAGE ──────────────────────────
        # Exigence d'O (2026-10-31). Un étage qui annonce une structure ou un jeu de covariables
        # sans dire combien de candidats l'horloge lui a retirés laisse lire une comparaison
        # complète là où elle ne l'est pas — c'est le motif de `non_lisible_budget`, que
        # `resume_campagne.py` dérive déjà des tables de M2 et M7 et qui n'avait aucune source
        # pour M3 à M6. Les trois comptes plus leur total : « 0 évalué » ne distingue pas
        # « rien essayé » de « tout coupé » sans le total à côté.
        # ⚠️ CE CHAMP DOIT EXISTER DES DEUX CÔTÉS. Le manifeste a DEUX producteurs — celui-ci et
        # `bridges/manifest_export.py` — et C reçoit l'un ou l'autre sans pouvoir dire lequel : un
        # champ posé d'un seul côté est le défaut mesuré le 2026-10-04 sur `concentration_units`.
        "candidats_par_etage" => isempty(s.candidats_par_etage) ? nothing :
                                 _m10_clean(s.candidats_par_etage),
        "warnings" => warnings,
        "clinical_use" => false,
        "research_poc_only" => true,
    )

    summary = _m10_summary(s, dsid, cmpd; compound_source=cmpd_source)
    manifest_path = joinpath(s.outdir, "PIPE_V2_B_MODEL_MANIFEST.json")
    summary_path = joinpath(s.outdir, "PIPE_V2_SUMMARY.json")
    export_path = joinpath(s.outdir, "M10_export.json")
    mkpath(s.outdir)
    open(summary_path, "w") do io
        JSON3.pretty(io, _m10_clean(summary))
        write(io, "\n")
    end
    open(manifest_path, "w") do io
        JSON3.pretty(io, _m10_clean(manifest))
        write(io, "\n")
    end
    open(export_path, "w") do io
        JSON3.pretty(io, Dict{String,Any}(
            "schema_version" => "pillar_b_m10_export_v0.1",
            "manifest_path" => manifest_path,
            "summary_path" => summary_path,
            "m9_status" => m9_status,
            "reference_ready" => reference_ready,
        ))
        write(io, "\n")
    end

    record!(s, "M10", "manifest B→C exporté : $(basename(manifest_path))",
            "contract";
            details=Dict{String,Any}("manifest_path" => manifest_path,
                                     "summary_path" => summary_path,
                                     "m9_status" => m9_status,
                                     "reference_ready" => reference_ready))
    s.warnings = warnings
    save_state(s)
    return s
end

"""Le verdict d'admissibilité de l'erreur résiduelle, lu sur le bloc que M5 a écrit.

`champ` vaut `"statut"` ou `"par_modele"`. Rend `nothing` quand M5 n'a pas tourné ou n'a rien
écrit — PAS une valeur nominale : l'absence d'un verdict n'est pas un verdict favorable, et c'est
la même règle que `proposer_origin` / `policy_origin`. MIROIR de
`manifest_export._admissibilite_erreur_residuelle`, et il doit le rester : deux producteurs, un
consommateur qui ne sait pas lequel il reçoit (la classe de défaut de `concentration_units`)."""
function _m10_admissibilite_erreur(s::ModelState, champ::AbstractString)
    bloc = get(s.verification, "m5_admissibilite", nothing)
    bloc isa AbstractDict || return nothing
    v = get(bloc, champ, nothing)
    (v === nothing || (v isa AbstractDict && isempty(v))) && return nothing
    return v
end
