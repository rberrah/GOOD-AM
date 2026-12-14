# ─────────────────────────────────────────────────────────────────────────────
# base_utils.jl — utilitaires de base, AUTO-CONTENUS (repo indépendant).
#
# Chargement des données (format NONMEM-like), modèle 2-cmt oral de référence
# (état d'équilibre, décomposition propre), transformations de covariables,
# options SAEM, optimiseur robuste, helpers de sélection et JSON.
#
# Extrait/dérivé du moteur SAEM v0.19 validé (Kuhn & Lavielle 2005) — sans
# dépendance externe au dépôt d'origine.
# ─────────────────────────────────────────────────────────────────────────────
using CSV, DataFrames, JSON3, YAML, Optim
using LinearAlgebra, Statistics, Random, Printf

ensure_dir(p::AbstractString) = isdir(p) || mkpath(p)

function as_float(x; default=NaN)
    x isa Missing && return default
    try; return Float64(x)
    catch
        try; return parse(Float64, String(x)); catch; return default; end
    end
end

# ── Modèle 2-cmt oral 1er ordre à l'état d'équilibre (référence, eigen) ───────
function predict_ss(theta, times, dose, ii; n_ss::Int=20)
    ktr, cl, q, v1, v2, f = max.(Float64.(theta), 1e-9)
    k10 = cl/v1; k12 = q/v1; k21 = q/v2
    A = [-ktr 0.0 0.0; ktr -(k10+k12) k21; 0.0 k12 -k21]
    E = eigen(A); w = E.values; V = E.vectors; Vinv = inv(V)
    x0 = ComplexF64[f*dose, 0.0, 0.0]; c = Vinv*x0
    ks = collect(0:n_ss-1)
    geom = [sum(exp.(wm .* ii .* ks)) for wm in w]
    coef = V[2, :] .* c .* geom
    y = zeros(Float64, length(times))
    for (it, t) in enumerate(times)
        y[it] = max(real(sum(exp.(w .* t) .* coef)) / v1, 1e-12)
    end
    return y
end

function safe_predict_ss(theta, times, dose, ii; n_ss::Int=20)
    y = try predict_ss(theta, times, dose, ii; n_ss=n_ss) catch; fill(NaN, length(times)) end
    (length(y) != length(times) || any(!isfinite, y) || any(<=(0.0), y)) && return fill(NaN, length(times))
    return y
end

# ── Données ──────────────────────────────────────────────────────────────────
struct Subject
    id::String
    times::Vector{Float64}   # TIME SINCE THE MOST RECENT DOSE, not absolute study time
    y::Vector{Float64}
    dose::Float64
    ii::Float64
    n_ss::Int                # doses superposed: 1 = single dose, N_SS_STEADY = steady state
    # ── PERFUSION CONNUE (colonnes RATE / TINF) ──────────────────────────────────────────────
    # `RATE` et `TINF` étaient déclarées colonnes STRUCTURELLES — donc exclues des covariables, donc
    # reconnues — et pourtant JAMAIS LUES : une perfusion documentée dans les données était ajustée
    # comme un bolus, ou sa durée RE-ESTIMÉE alors que le protocole la donne.
    #
    # Ce n'est pas cosmétique. Mesuré sur des données simulées à entrée d'ordre zéro (10 sujets,
    # mêmes données des deux côtés) : ignorer la durée biaise **CL de −27 % et V de +33 %**, et le
    # mode d'échec est MUET — le fit converge. Un bolus compense l'absence de montée en gonflant le
    # volume, et le biais porte donc sur les deux paramètres qu'on cherche.
    # 0.0 = absent (bolus, ou durée à estimer si la structure le prévoit).
    rate::Float64            # débit de perfusion, unités de dose par unité de temps
    duration::Float64        # durée de perfusion ; redondante avec `rate` (durée = dose/débit)
end

# Constructeur historique à six arguments : tout le code existant, tests compris, construit des
# sujets sans perfusion. Le conserver explicitement évite de toucher des dizaines de sites pour y
# écrire deux zéros.
Subject(id::AbstractString, times::Vector{Float64}, y::Vector{Float64},
        dose::Real, ii::Real, n_ss::Integer) =
    Subject(String(id), times, y, Float64(dose), Float64(ii), Int(n_ss), 0.0, 0.0)

# Number of preceding doses superposed to represent steady state. The engine predicts by summing
# the contribution of `n_ss` equal doses spaced `ii` apart; 20 is far past accumulation plateau for
# any realistic half-life / interval ratio.
const N_SS_STEADY = 20

"""Derive (dose, ii, n_ss) and the time-since-last-dose for one subject's records.

The dosing regime has to come FROM THE DATA. The previous logic took `ii = median(II > 0)` with a
hardcoded 12 h fallback and kept absolute times, which silently mis-modelled two of the three
regimes that occur in practice: a single-dose study (no II column) was fitted as a 12-hourly steady
state with 20 phantom doses superposed, and an explicit q8h dose history was folded modulo 12 h.
Both produce a well-converged fit to the wrong regime, with no diagnostic that anything is wrong.

Recognised regimes, in order of evidence strength:
  SS = 1 on a dose record   → steady state; `ii` from the II column
  ≥ 2 explicit dose records → `ii` = median gap between dose times, `n_ss` = number of doses given
  II > 0 but no SS flag     → repeated dosing, treated as steady state
  a single dose record      → `n_ss` = 1; no accumulation, so `ii` is irrelevant
"""
function _dosing_regime(full::DataFrame, obs_times::Vector{Float64})
    n = nrow(full)
    getcol(sym) = sym in propertynames(full) ? [as_float(x, default=0.0) for x in full[!, sym]] : zeros(n)
    evid = getcol(:EVID); amt = getcol(:AMT); ss = getcol(:SS); iic = getcol(:II)
    ratec = getcol(:RATE); tinfc = getcol(:TINF)
    :TINF in propertynames(full) || (tinfc = getcol(:DUR))   # les deux noms se rencontrent
    ftime = [as_float(x) for x in full.TIME]

    dose_rows = [k for k in 1:n if isfinite(amt[k]) && amt[k] > 0 && evid[k] != 0.0]
    # Fall back to "any positive AMT" for datasets that omit EVID entirely.
    isempty(dose_rows) && (dose_rows = [k for k in 1:n if isfinite(amt[k]) && amt[k] > 0])

    dose = isempty(dose_rows) ? 5.0 : median(amt[dose_rows])
    dose_times = sort([ftime[k] for k in dose_rows if isfinite(ftime[k])])
    ii_pos = filter(x -> isfinite(x) && x > 0, [iic[k] for k in dose_rows])
    steady = any(k -> ss[k] == 1.0, dose_rows)

    ii, n_ss = if steady && !isempty(ii_pos)
        median(ii_pos), N_SS_STEADY
    elseif length(dose_times) >= 2
        gaps = filter(g -> isfinite(g) && g > 0, diff(dose_times))
        (isempty(gaps) ? (isempty(ii_pos) ? 12.0 : median(ii_pos)) : median(gaps)),
        min(length(dose_times), N_SS_STEADY)
    elseif !isempty(ii_pos)
        median(ii_pos), N_SS_STEADY
    else
        1.0e6, 1          # single dose: ii only scales an accumulation that never happens
    end

    # Re-express observations relative to the dose that preceded them, which is the time origin the
    # superposition solution assumes. A no-op for single-dose data recorded from t = 0.
    tad = copy(obs_times)
    if !isempty(dose_times)
        for k in eachindex(tad)
            j = searchsortedlast(dose_times, tad[k] + 1e-9)
            j >= 1 && (tad[k] -= dose_times[j])
        end
    end
    # At steady state the profile is periodic, so a sample recorded beyond one interval belongs at
    # the equivalent point of the interval.
    n_ss == N_SS_STEADY && ii > 0 && (tad = [mod(x, ii) for x in tad])
    # ── DÉBIT ET DURÉE DE PERFUSION, LUS DANS LA DONNÉE ─────────────────────────────────────
    # Convention NONMEM : `RATE > 0` est un débit ; `RATE = -1` ou `-2` signifie « durée (ou débit)
    # estimé PAR LE MODÈLE » et ne doit donc PAS être pris pour un débit. `TINF` (ou `DUR`) donne la
    # durée directement. La médiane sur les lignes de dose, comme pour `dose` : un protocole décrit
    # un régime, pas une ligne. Le membre manquant est COMPLÉTÉ — sans quoi `_is_infusion`, qui
    # exige débit ET durée strictement positifs, rejetterait une perfusion pourtant décrite.
    debits = filter(x -> isfinite(x) && x > 0, [ratec[k] for k in dose_rows])
    durees = filter(x -> isfinite(x) && x > 0, [tinfc[k] for k in dose_rows])
    rate = isempty(debits) ? 0.0 : median(debits)
    duration = isempty(durees) ? (rate > 0 && dose > 0 ? dose / rate : 0.0) : median(durees)
    rate == 0.0 && duration > 0 && dose > 0 && (rate = dose / duration)
    return dose, ii, n_ss, tad, rate, duration
end

"""Une observation NON CENSURÉE est-elle retenue comme donnée de vraisemblance ?

⚠️ JUMEAU DE `SaemUDE.observation_retenue` (engines/saem_ude_julia/src/SaemUDE.jl), ET LES DEUX
DOIVENT RENDRE LA MÊME DÉCISION. Ils ont divergé d'un seul caractère — ici `y > 0`, là-bas
`dv >= 0` — et la chaîne ajustait donc, sur `monolix_bench/theophylline.csv`, neuf observations à
`DV = 0` que ce fichier-ci croyait avoir écartées. Voir la docstring du jumeau pour ce que cela a
coûté, et `test/predicat_observation.jl`, qui exige la même décision des deux sur une table de cas.

Pourquoi le prédicat n'est pas UNE fonction appelée des deux côtés : elle devrait vivre dans le
NOYAU (le pilier en dépend, pas l'inverse) et `base_utils.jl` est chargé bien avant l'adaptateur qui
charge le noyau. Le refactor de l'interface du noyau est au registre (décision d'O, 2026-10-26) ;
d'ici là, deux prédicats NOMMÉS et un témoin qui refuse qu'ils divergent."""
observation_retenue(y::Float64)::Bool = isfinite(y) && y > 0.0

"""Combien d'observations sont ÉCARTÉES parce que `DV = 0` exactement, et donc jamais lues par la
vraisemblance.

Le motif est nommé pour qu'une exclusion ne soit pas muette : c'est une exclusion muette qui a
permis au BIC de pénaliser sur un `n` que la vraisemblance n'avait pas lu (132 contre 123 sur
`monolix_bench/theophylline.csv`, le 2026-10-26). Compte par le MÊME prédicat que
`load_subjects`, donc il ne peut pas en diverger.

Ne compte PAS les lignes de dose, ni les `MDV = 1`, ni les `DV` manquants : seulement une
observation déclarée dont la valeur est zéro."""
function compter_dv_zero(df::DataFrame; dv_scale::Float64=1.0)
    n = 0
    for sdf in groupby(df, :ID)
        sdf2 = sdf
        :EVID in propertynames(sdf2) && (sdf2 = sdf2[[as_float(x, default=0.0) != 1.0 for x in sdf2.EVID], :])
        :MDV in propertynames(sdf2) && (sdf2 = sdf2[[as_float(x, default=0.0) != 1.0 for x in sdf2.MDV], :])
        :DV in propertynames(sdf2) || continue
        for x in sdf2.DV
            y = as_float(x) * dv_scale
            isfinite(y) && !observation_retenue(y) && y == 0.0 && (n += 1)
        end
    end
    return n
end

function load_subjects(df::DataFrame; dv_scale::Float64=1.0)
    idsym = :ID in propertynames(df) ? :ID : propertynames(df)[1]
    subjects = Subject[]; kept = String[]
    for sdf in groupby(df, idsym)
        sdf2 = sort(DataFrame(sdf), :TIME)
        :EVID in propertynames(sdf2) && (sdf2 = sdf2[[as_float(x, default=0.0) != 1.0 for x in sdf2.EVID], :])
        :MDV in propertynames(sdf2) && (sdf2 = sdf2[[as_float(x, default=0.0) != 1.0 for x in sdf2.MDV], :])
        (:DV in propertynames(sdf2) && :TIME in propertynames(sdf2)) || continue
        t = [as_float(x) for x in sdf2.TIME]; y = [as_float(x)*dv_scale for x in sdf2.DV]
        mask = [isfinite(t[i]) && observation_retenue(y[i]) for i in eachindex(y)]
        any(mask) || continue
        full = DataFrame(sdf)
        dose, ii, n_ss, tad, rate, duration = _dosing_regime(full, t)
        sid = string(first(full[!, idsym]))
        push!(subjects, Subject(sid, tad[mask], y[mask], dose, ii, n_ss, rate, duration)); push!(kept, sid)
    end
    return subjects, kept
end

# IOV: map each kept OCCASION (row ID) to its real PATIENT group. pccp encodes one ID per
# (patient, occasion) with the true patient in ORIG_ID; without this the SAEM treats occasions as
# independent subjects (no IOV). Returns a 1-based patient index per occasion, aligned to kept_ids.
function patient_index_for(df::DataFrame, kept_ids::Vector{String})
    idsym = :ID in propertynames(df) ? :ID : propertynames(df)[1]
    patsym = :ORIG_ID in propertynames(df) ? :ORIG_ID : idsym   # fall back to ID = no grouping
    occ2pat = Dict{String,String}()
    for sdf in groupby(df, idsym)
        occ2pat[string(first(sdf[!, idsym]))] = string(first(sdf[!, patsym]))
    end
    pat_ids = unique(get(occ2pat, id, id) for id in kept_ids)
    pat_rank = Dict(p => i for (i, p) in enumerate(pat_ids))
    return [pat_rank[get(occ2pat, id, id)] for id in kept_ids], length(pat_ids)
end

function first_subject_covariates(df::DataFrame, kept_ids::Vector{String})
    idsym = :ID in propertynames(df) ? :ID : propertynames(df)[1]
    d = Dict{String,DataFrameRow}()
    for sdf in groupby(df, idsym)
        d[string(first(sdf[!, idsym]))] = first(eachrow(DataFrame(sdf)))
    end
    return [d[id] for id in kept_ids if haskey(d, id)]
end

# ── Transformations de covariables ───────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# LES UNITÉS — UN FACTEUR 1 000 EST PASSÉ EN SILENCE JUSQU'AU MANIFESTE
#
# Mesuré le 2026-10-01 (`docs/MVP_ACCEPTANCE.md` §2.2) : `pccp_final_clean.csv` porte des doses en
# **mg** (médiane 4) et des concentrations en **ng/mL** (médiane 12,9). Avec `--dv_scale 1.0` — la
# valeur que tous les sbatch v14 et v15 passaient à la main — le fit rend `CL = 0,0308` et
# `V1 = 0,689`, soit 30,8 L/h et 689 L au facteur 1 000 près. Rien dans la chaîne ne l'a vu : ni le
# moteur, ni M9, ni le manifeste, ni ma propre lecture des deux campagnes, que j'ai publiée.
#
# Deux pièces en réponse, ici et dans M0 :
#   1. `dv_scale` se DÉDUIT de l'unité déclarée (`exposure.concentration_units` du profil de
#      composé), au lieu d'être saisi dans un sbatch. Une unité MOLAIRE est refusée, pas devinée :
#      sans la masse molaire la conversion est impossible, et deviner rejouerait le même défaut.
#   2. M0 calcule le VOLUME IMPLICITE (dose médiane / concentration médiane) et refuse hors d'un
#      intervalle plausible — ce qui aurait arrêté pccp au premier étage.
# ─────────────────────────────────────────────────────────────────────────────

"""Unité de concentration normalisée : minuscules, µ/mcg unifiés, espaces retirés."""
function _unite_normalisee(u::AbstractString)
    v = lowercase(strip(String(u)))
    v = replace(v, " " => "", "μ" => "µ", "mcg" => "µg", "microg" => "µg", "ug" => "µg")
    return v
end

"""
    dv_scale_depuis_unite(unite) -> (facteur, raison)

Le facteur qui amène les concentrations du fichier en **mg/L**, l'unité implicite du moteur quand
les doses sont en mg et les volumes en L. `facteur = NaN` signifie REFUS, et `raison` le dit.

Une unité molaire (`nmol/L`, `µmol/L`) rend `NaN` : la conversion exige la masse molaire, que le
pilier n'a pas, et la deviner rejouerait exactement le facteur 1 000 de pccp."""
function dv_scale_depuis_unite(unite::AbstractString)
    u = _unite_normalisee(unite)
    isempty(u) && return (NaN, "aucune unité déclarée")
    table = Dict("mg/l" => 1.0, "µg/ml" => 1.0, "mg/dl" => 10.0,
                 "ng/ml" => 1.0e-3, "µg/l" => 1.0e-3,
                 "g/l" => 1.0e3, "mg/ml" => 1.0e3,
                 "ng/l" => 1.0e-6, "pg/ml" => 1.0e-6)
    haskey(table, u) && return (table[u], "unité déclarée « $unite » → ×$(table[u]) pour atteindre mg/L")
    (occursin("mol", u)) &&
        return (NaN, "unité MOLAIRE « $unite » : la conversion vers mg/L exige la masse molaire, " *
                     "que le Pilier B n'a pas — la deviner rejouerait le facteur 1 000 de pccp")
    return (NaN, "unité « $unite » inconnue de `dv_scale_depuis_unite` — l'ajouter à la table " *
                 "plutôt que de passer un facteur à la main")
end

"""L'unité des concentrations du jeu, et qui la déclare. Le jeu ne la porte pas (une colonne DV n'a
pas d'unité), et B ne la devine pas : `--dv_units mg/L` (opérateur) ou `exposure.concentration_units`
du profil. Rien → `nothing`, et le consommateur le voit."""
function unites_declarees(a::Dict{String,String})
    profil = get(a, "profile", "")
    if !isempty(profil) && isfile(profil)
        d = JSON3.read(read(profil, String), Dict{String,Any})
        e = get(d, "exposure", Dict{String,Any}())
        u = e isa AbstractDict ? strip(string(get(e, "concentration_units", ""))) : ""
        force = strip(get(a, "dv_units", ""))
        !isempty(u) && !isempty(force) && lowercase(u) != lowercase(force) &&
            error("--dv_units $(force) contredit le profil $(profil) (exposure.concentration_units = $(u))")
        isempty(u) || return String(u), "compound_profile"
    end
    u = strip(get(a, "dv_units", ""))
    return isempty(u) ? ("", "") : (String(u), "operator_declared")
end

"""Le composé que le manifeste portera, et l'autorité dont il le tient (voir `_m10_compound`).
`--profile configs/compounds/<x>.json` est la source forte : c'est le composé que la chaîne A→C→D0
déclare, et le manifeste ne doit pas en porter un autre. `--compound` seul est un mandat d'opérateur,
non recoupé. Ni l'un ni l'autre : M10 devine sur le radical du jeu et le DIT
(`dataset_stem_heuristic`).

⚠️ IL Y AVAIT DEUX VERSIONS DE CETTE FONCTION, et la seconde était permissive (2026-10-04).
`run_all.jl` portait celle-ci ; `run_stage.jl` — le chemin que la chaîne exécute — en portait une
copie qui IGNORAIT silencieusement un `--profile` dont le fichier n'existe pas, et qui laissait un
`--compound` contredire le profil sans rien dire. Sur un chemin où le composé décide quelles claims
du Pilier A seront réconciliées, « ignoré » est le pire des trois comportements possibles : un
manifeste nommé d'après le radical du jeu de données, alors que la règle de la maison est qu'un NOM
DE FICHIER N'EST PAS UN COMPOSÉ. Une seule version, dans `src`, appelée par les deux scripts."""
function compose_du_profil(a::Dict{String,String})
    profil = get(a, "profile", "")
    if !isempty(profil)
        isfile(profil) || error("--profile : fichier introuvable : $profil")
        d = JSON3.read(read(profil, String), Dict{String,Any})
        cmpd = strip(string(get(d, "compound", "")))
        isempty(cmpd) && error("--profile : $profil ne déclare pas de `compound`")
        force = strip(get(a, "compound", ""))
        !isempty(force) && lowercase(force) != lowercase(cmpd) &&
            error("--compound $(force) contredit le profil $(profil) (compound = $(cmpd)) : " *
                  "un manifeste qui porte le mauvais nom fait réconcilier au Pilier C des claims " *
                  "d'une autre molécule")
        return String(cmpd), "compound_profile"
    end
    cmpd = strip(get(a, "compound", ""))
    return isempty(cmpd) ? ("", "dataset_stem_heuristic") : (String(cmpd), "operator_declared")
end

"""Le facteur qui amène DV en mg/L, et qui le décide. Il se DÉDUIT de l'unité déclarée ; il ne se
saisit plus à la main.

`pccp_final_clean.csv` a tourné deux campagnes avec `--dv_scale 1.0` écrit dans un sbatch, pour des
concentrations en ng/mL : `CL` et `V1` en sont sortis convergés et faux d'un facteur 1 000, et
publiés. Un facteur d'échelle saisi à la main n'est vérifiable par personne ; déduit d'une unité
déclarée, il l'est par le profil.

Ce que la déduction SUPPOSE : les doses sont en mg et les volumes en L. Elle ne peut pas le
vérifier — c'est la garde de M0 (`_m0_garde_unites`) qui le fait, sur le rapport dose/concentration,
là où les deux unités se rencontrent enfin. Les deux pièces sont complémentaires : celle-ci supprime
la saisie, celle-là vérifie l'hypothèse qui reste."""
function dv_scale_declare(a::Dict{String,String}, unite::AbstractString, unite_source::AbstractString)
    saisi = haskey(a, "dv_scale") ? parse(Float64, a["dv_scale"]) : NaN
    if !isempty(unite)
        k, raison = dv_scale_depuis_unite(unite)
        isfinite(k) || error("--dv_scale ne peut pas être déduit : $raison. " *
                             "Refusé plutôt que deviné : c'est en devinant qu'on obtient pccp.")
        if isfinite(saisi) && !isapprox(saisi, k; rtol=1e-9)
            error("--dv_scale $(saisi) contredit l'unité déclarée ($unite, source $unite_source) " *
                  "qui impose $(k). Un facteur d'échelle saisi à la main a déjà coûté deux " *
                  "campagnes : corriger l'unité du profil, ou retirer --dv_scale.")
        end
        return k, "derive_de_" * String(unite_source)
    end
    isfinite(saisi) || return 1.0, "defaut_aucune_unite_declaree"
    return saisi, "operator_declared_sans_unite"
end

"""
    parse_theta_init("CL=21.2,V1=486") -> Dict

L'init DÉCLARÉE des paramètres de population, sur l'échelle naturelle. Mesuré le 2026-09-26 sur le
banc des trois moteurs : **l'init est elle-même une variable de comparaison** — un moteur qui échoue
sur un init défavorable n'a pas échoué sur son algorithme. Comparer deux moteurs exige donc de
DÉCLARER l'init, pas de laisser chacun partir de sa propre heuristique.

Contrairement à `parse_init` de `pipeline.jl`, une entrée malformée est **REFUSÉE** et non sautée en
silence : un réglage qui tombe dans le vide produit un résultat différent de celui qu'on croit avoir
demandé, et c'est ainsi que `--loop_budget` a fait ajuster seize structures pendant des campagnes
entières."""
function parse_theta_init(txt::AbstractString)
    d = Dict{String,Float64}()
    t0 = strip(String(txt))
    isempty(t0) && return d
    for kv in split(t0, ',')
        item = strip(String(kv)); isempty(item) && continue
        p = split(item, "=")
        length(p) == 2 ||
            error("--init : « $item » n'est pas une affectation `PARAM=valeur`")
        v = tryparse(Float64, strip(String(p[2])))
        v === nothing && error("--init : « $item » n'a pas une valeur numérique")
        isfinite(v) || error("--init : « $item » n'est pas fini")
        d[uppercase(strip(String(p[1])))] = v
    end
    return d
end

"""
    parse_beta_init(txt) -> Dict{String,Float64}

Les β de covariables DÉCLARÉS, pour `--cov-init "HT_on_CL=-1.425,CYP_on_CL=0.7784"`.

POURQUOI UN PARSEUR À PART, ET NON `parse_theta_init`. Celui-là met les clés en MAJUSCULES — ce qui
est juste pour `CL`, `OM2_KTR` ou `SIGMA_ADD`. Les clés de β du noyau, elles, s'écrivent
`<covariable>_on_<paramètre>` (`SaemUDE.jl`, `_beta_names`), avec `on` en minuscules : une clé
majusculisée ne trouverait RIEN et le réglage tomberait dans le vide, en silence. C'est le défaut
que ce pilier a payé trois fois ; il ne se répète pas pour gagner une fonction.

POURQUOI CE DRAPEAU EXISTE, et ce n'est pas pour tricher. `betas = zeros(nb)` dans le noyau : tout β
PART DE ZÉRO, et le pas M doit l'en faire sortir. Mesuré le 2026-10-04, il n'y arrive pas — nos
quatre β de Woillard sont atténués vers zéro et notre point est 90,1 points de vraisemblance sous
l'optimum que FeRx atteint sur la MÊME spécification. Un optimiseur dont le résultat dépend de son
départ doit pouvoir être ÉPROUVÉ depuis plusieurs départs : c'est la seule façon de distinguer
« l'algorithme n'arrive pas » de « l'algorithme maximise autre chose ». Un run qui s'en sert le
déclare dans son état (`cov_init_declaree`), comme toute init.

La forme est VÉRIFIÉE ici, pas plus loin : une clé qui ne contient pas `_on_` n'est pas un nom de β,
et l'accepter ferait croire qu'un β a été posé."""
function parse_beta_init(txt::AbstractString)
    d = Dict{String,Float64}()
    t0 = strip(String(txt))
    isempty(t0) && return d
    for kv in split(t0, ',')
        item = strip(String(kv)); isempty(item) && continue
        p = split(item, "=")
        length(p) == 2 ||
            error("--cov-init : « $item » n'est pas une affectation `<cov>_on_<param>=valeur`")
        cle = strip(String(p[1]))
        occursin("_on_", cle) || error(
            "--cov-init : « $cle » n'est pas un nom de β. Le noyau les nomme " *
            "`<covariable>_on_<paramètre>` (p. ex. `HT_on_CL`), `on` en minuscules. Refusé plutôt " *
            "qu'ignoré : une clé qui ne correspond à rien ferait croire qu'un β a été posé.")
        v = tryparse(Float64, strip(String(p[2])))
        v === nothing && error("--cov-init : « $item » n'a pas une valeur numérique")
        isfinite(v) || error("--cov-init : « $item » n'est pas fini")
        d[cle] = v
    end
    return d
end

"""
    volume_implicite(subjects) -> (volume, dose_med, conc_med)

Dose médiane ÷ concentration médiane, après application de `dv_scale`. Ce n'est pas un volume de
distribution — c'est l'ordre de grandeur qu'un volume devrait avoir, et il suffit à détecter une
erreur d'unité de plusieurs décades."""
function volume_implicite(subjects)
    isempty(subjects) && return (NaN, NaN, NaN)
    doses = Float64[Float64(s.dose) for s in subjects if isfinite(Float64(s.dose)) && Float64(s.dose) > 0]
    concs = Float64[]
    for s in subjects, y in s.y
        isfinite(y) && y > 0 && push!(concs, Float64(y))
    end
    (isempty(doses) || isempty(concs)) && return (NaN, NaN, NaN)
    d = median(doses); c = median(concs)
    return (d / c, d, c)
end

# Bornes du volume implicite jugées PLAUSIBLES, en litres, pour un médicament administré à l'humain :
# du volume plasmatique seul (~3 L, héparine) aux très grands volumes tissulaires (amiodarone,
# ~66 L/kg soit ~4 600 L ; quelques composés dépassent 10 000 L). La bande est volontairement LARGE :
# elle n'est pas là pour juger la pharmacologie mais pour attraper une erreur de DÉCADE. pccp donnait
# 0,31 — trois décades sous la borne basse.
#
# La bande absorbe aussi ce que le rapport ne sait pas corriger : à l'état d'équilibre les
# concentrations sont accumulées (facteur 2 à 5), et le rapport sous-estime donc le volume d'autant.
# C'est une raison de ne PAS resserrer les bornes, pas une raison de ne pas garder.
const VOLUME_IMPLICITE_MIN = 1.0
const VOLUME_IMPLICITE_MAX = 50_000.0

# ── LA MÊME BANDE QUAND LA DOSE EST DÉCLARÉE PAR KILO ───────────────────────────────────────────
# Un jeu dosé en mg/kg rend un volume implicite en L/kg, et la bande ci-dessus le refuse à tort :
# mesuré le 2026-10-26 sur `theophylline_monolix_demo.txt`, dont la colonne AMT est en mg/kg
# (médiane 4,53 pour un poids médian de 70,5 ; 4,53 × 70,5 = 319,4, soit exactement la médiane du
# même jeu en mg). Le volume implicite y vaut 0,8 L/kg — parfaitement plausible — et la garde le
# lisait comme 0,8 L, trois décades sous la borne basse.
# ⚠️ CE N'EST PAS UNE CONVERSION : les doses restent en mg/kg, et V et CL sortent alors en L/kg et
# L/h/kg, directement comparables à Monolix (qui donne V = 0,47 sur ce jeu). Un dosage par kilo
# revient à IMPOSER V et CL proportionnels au poids ; le modèle n'est donc pas celui de la chaîne
# en mg, et c'est à déclarer, pas à masquer.
# Les bornes : du volume plasmatique seul (~0,04 L/kg, héparine) aux très grands volumes
# tissulaires (amiodarone ~66 L/kg). Comme la bande en litres, elle est volontairement LARGE — elle
# attrape une erreur de DÉCADE, pas une pharmacologie inhabituelle. Elle refuse bien un facteur
# 1 000 dans les deux sens depuis les 0,47 L/kg de la théophylline.
const VOLUME_IMPLICITE_MIN_PAR_KG = 0.02
const VOLUME_IMPLICITE_MAX_PAR_KG = 100.0

const UNITES_DOSE_CONNUES = ("mg", "mg/kg")

"""La bande du volume implicite et son unité, pour l'unité de dose DÉCLARÉE.

Une unité non déclarée vaut `mg` : c'est le défaut historique, et il ne bouge pas. Une unité
déclarée mais inconnue fait LEVER — accepter `µg/kg` en silence en appliquant la bande des mg est
exactement la mécanique de l'incident pccp."""
function bande_volume_implicite(dose_units::AbstractString)
    u = lowercase(strip(dose_units))
    (isempty(u) || u == "mg") && return (VOLUME_IMPLICITE_MIN, VOLUME_IMPLICITE_MAX, "L")
    u == "mg/kg" && return (VOLUME_IMPLICITE_MIN_PAR_KG, VOLUME_IMPLICITE_MAX_PAR_KG, "L/kg")
    error("unité de dose « $dose_units » inconnue — attendu " *
          join(UNITES_DOSE_CONNUES, " ou ") * ". La deviner est la mécanique de l'incident pccp.")
end

"""Le volume implicite est-il dans la bande de l'unité DÉCLARÉE — et sinon, y en a-t-il une AUTRE
où il tomberait ?

Rend `(dans_la_bande, message)`. Le message nomme la bande employée, et quand la valeur est hors
d'elle MAIS dans celle d'une autre unité connue, il le DIT : « hors bande pour l'unité déclarée, mais
DANS celle de <u> ».

⚠️ POURQUOI CE SECOND MEMBRE EXISTE. Mesuré le 2026-10-31 par le couloir A : son outil recopiait la
bande des mg et a refusé une init JUSTE sur un jeu dosé en mg/kg — 0,541, qui n'est pas 0,541 L mais
0,541 L/kg, confortablement dans `[0,02 ; 100] L/kg`. Le bras est parti des constantes de son
catalogue et a rendu une RSE de 1,06e15 %. Son refus disait « l'échelle est fausse » alors que la
vérité était « l'unité déclarée est fausse », et il a fallu une demi-heure de recherche dans l'init
pour trouver que la cause était ailleurs.

Un refus qui NOMME l'autre bande transforme donc une recherche en indication, et cette fonction est
le seul endroit qui connaît les deux : le reimplémenter chez chaque appelant est ce qui a produit
l'incident (trois lanes, une fonction, quatre sites qui ne l'appelaient pas — dont trois de mes
tests qui comparaient des littéraux et ne pouvaient jamais rougir).

Elle ne LÈVE pas : c'est à l'appelant de décider si un hors-bande est un refus ou un avertissement.
Une unité inconnue, elle, fait lever `bande_volume_implicite` comme avant."""
function volume_dans_la_bande(volume::Real, dose_units::AbstractString)
    vmin, vmax, u = bande_volume_implicite(dose_units)
    v = Float64(volume)
    isfinite(v) || return (false, "volume implicite NON FINI ($v) : aucune bande ne s'applique")
    vmin <= v <= vmax &&
        return (true, "volume implicite $(round(v, sigdigits=4)) dans [$vmin ; $vmax] $u " *
                      "(unité de dose déclarée « $(isempty(strip(dose_units)) ? "mg (défaut)" : dose_units) »)")
    autres = String[]
    for ua in UNITES_DOSE_CONNUES
        lowercase(strip(ua)) == lowercase(strip(dose_units)) && continue
        amin, amax, au = bande_volume_implicite(ua)
        amin <= v <= amax && push!(autres, "$ua (bande [$amin ; $amax] $au)")
    end
    msg = "volume implicite $(round(v, sigdigits=4)) HORS de [$vmin ; $vmax] $u pour une dose " *
          "déclarée « $(isempty(strip(dose_units)) ? "mg (défaut)" : dose_units) »"
    isempty(autres) && return (false, msg * " — et dans AUCUNE autre bande connue : l'échelle est " *
                                      "en cause, pas l'unité déclarée")
    return (false, msg * " — mais DANS celle de " * join(autres, ", ") *
                   " : vérifier l'unité DÉCLARÉE avant de chercher le défaut dans l'init")
end

"""L'unité de dose que le manifeste portera, et l'autorité dont il la tient.

MIROIR de `unites_declarees` pour les concentrations, et il doit le rester : `--profile` est la
source forte (`exposure.dose_units`), `--dose-unit` seul est un mandat d'opérateur, et les deux qui
se contredisent font LEVER plutôt que l'une des deux gagner en silence. Rien de déclaré rend
`("", "")`, et l'appelant applique alors le défaut `mg` en le disant."""
function unite_dose_declaree(a::Dict{String,String})
    force = strip(get(a, "dose-unit", get(a, "dose_unit", "")))
    profil = get(a, "profile", "")
    if !isempty(profil) && isfile(profil)
        d = JSON3.read(read(profil, String), Dict{String,Any})
        e = get(d, "exposure", Dict{String,Any}())
        u = e isa AbstractDict ? strip(string(get(e, "dose_units", ""))) : ""
        !isempty(u) && !isempty(force) && lowercase(u) != lowercase(force) &&
            error("--dose-unit $(force) contredit le profil $(profil) (exposure.dose_units = $(u))")
        isempty(u) || return String(u), "compound_profile"
    end
    return isempty(force) ? ("", "") : (String(force), "operator_declared")
end

"""
    covariate_transform_reference(kind, center, scale) -> Dict{String,Any}

Ce qu'un consommateur doit savoir pour REFAIRE la transformation d'une covariable sur un patient
qu'il n'a pas vu — sans quoi un β ajusté ne se simule pas. Le SAEM reçoit une valeur transformée
`z` par sujet et applique `β·z` sur l'échelle du lien (log) : `θ_i = θ · exp(β·z)`.
  · `zscore` / `linear` : z = (x − center) / scale, center = médiane, scale = écart-type ;
  · `log_ratio` / `power` : z = log(x / reference), reference = médiane (> 0) → θ·(x/ref)^β ;
  · `exp` : z = x / reference − 1 ;  · `emax` : z = x / (reference + x) − 1/2 ;
  · `binary` : z = x ;  · `constant` : z = 0.
`center`, `scale`, `reference` valent `NaN` quand la forme ne les emploie pas."""
# ─────────────────────────────────────────────────────────────────────────────
# CE QUE β SIGNIFIE — PARCE QUE SANS CELA ON LIT UN FACTEUR 3,6 FOIS FAUX
#
# Le bloc portait déjà `kind`, `center`, `scale`, `reference` et la formule de `z`. Il manquait le
# plus important : ce que β VEUT DIRE. Le SAEM l'estime sur l'échelle du LIEN, qui est log, donc
# `θ = θ_pop · exp(β·z)` — et selon la transformation, cela fait de β un EXPOSANT ou le LOGARITHME
# d'un facteur. Les deux ne se lisent pas de la même façon :
#
#   · `log_ratio` : z = log(x/réf) ⟹ θ = θ_pop · (x/réf)^β — **β EST l'exposant**, tel quel.
#     Woillard publie CL = θ3 · (HT/35)^(−1,14) : notre β se compare DIRECTEMENT à −1,14.
#   · `binary`    : z = x ∈ {0,1} ⟹ θ = θ_pop · exp(β)^x — **exp(β) est le facteur multiplicatif**.
#     Woillard publie Ktr = θ1 · 1,53^study : notre β se compare à log(1,53) = 0,4253, PAS à 1,53.
#
# Mesuré le 2026-10-04 : sur les quatre effets de la Table 4, TROIS passent par `exp(β)` (CYP→CL,
# STUDY→KTR, STUDY→V1) et UN se compare directement (HT→CL). Comparer notre β de STUDY→KTR au 1,53
# publié donne « nous sommes à 3,6 fois de la cible » alors que nous serions juste. Le couloir O
# allait évaluer nos estimations : c'est exactement la mélecture que ce bloc empêche.
#
# On donne donc la FORMULE, pas une étiquette à interpréter — et `link` est nommé, puisque tout en
# dépend.
# ─────────────────────────────────────────────────────────────────────────────
function covariate_transform_reference(kind::AbstractString, center::Real, scale::Real)
    k = String(kind)
    c = Float64(center); sc = Float64(scale)
    if k in ("zscore", "linear")
        return Dict{String,Any}("kind" => k, "center" => c, "scale" => sc, "reference" => NaN,
                                "z" => "(x - center) / scale", "link" => "log",
                                "beta_role" => "log_factor_per_unit_of_z",
                                "theta_model" => "theta = theta_pop * exp(beta * (x - center) / scale)",
                                "beta_note" => "exp(beta) est le facteur par UNITÉ de z, donc par " *
                                               "`scale` unités de x — jamais par unité de x")
    elseif k in ("log_ratio", "power")
        return Dict{String,Any}("kind" => k, "center" => NaN, "scale" => NaN, "reference" => c,
                                "z" => "log(x / reference)", "link" => "log",
                                "beta_role" => "exponent",
                                "theta_model" => "theta = theta_pop * (x / reference)^beta",
                                "beta_note" => "beta EST l'exposant : il se compare DIRECTEMENT à un " *
                                               "exposant publié, sans exp(). Attention à la " *
                                               "RÉFÉRENCE : elle vaut la médiane du jeu, pas celle " *
                                               "de la publication")
    elseif k == "exp"
        return Dict{String,Any}("kind" => k, "center" => NaN, "scale" => NaN, "reference" => c,
                                "z" => "x / reference - 1", "link" => "log",
                                "beta_role" => "log_factor_per_unit_of_z",
                                "theta_model" => "theta = theta_pop * exp(beta * (x / reference - 1))",
                                "beta_note" => "exp(beta) est le facteur quand x vaut deux fois la référence")
    elseif k == "emax"
        return Dict{String,Any}("kind" => k, "center" => NaN, "scale" => NaN, "reference" => c,
                                "z" => "x / (reference + x) - 0.5", "link" => "log",
                                "beta_role" => "log_factor_per_unit_of_z",
                                "theta_model" => "theta = theta_pop * exp(beta * (x / (reference + x) - 0.5))",
                                "beta_note" => "z est borné dans [-0,5 ; 0,5] : exp(beta/2) borne " *
                                               "l'effet atteignable")
    elseif k == "binary"
        return Dict{String,Any}("kind" => k, "center" => NaN, "scale" => NaN, "reference" => NaN,
                                "z" => "x", "link" => "log",
                                "beta_role" => "log_factor",
                                "theta_model" => "theta = theta_pop * exp(beta)^x",
                                "beta_note" => "exp(beta) est le facteur multiplicatif du niveau 1 : " *
                                               "un facteur publié ×1,53 correspond à beta = log(1,53) " *
                                               "= 0,4253, et NON à 1,53")
    end
    return Dict{String,Any}("kind" => k, "center" => NaN, "scale" => NaN, "reference" => NaN,
                            "z" => "0", "link" => "log",
                            "beta_role" => "unknown",
                            "theta_model" => nothing,
                            "beta_note" => "transformation « $k » non décrite : ajouter sa formule " *
                                           "ici plutôt que de laisser un consommateur la deviner")
end

"""
    transform_covariate_full(vals) -> (z, kind, center, scale)

`transform_covariate` avec l'écart-type en plus : `zscore` divise par lui et ne le rendait pas,
si bien que la transformation ne pouvait pas être refaite hors du pilier (voir
`covariate_transform_reference`). `scale` vaut 1 pour toute forme qui ne divise pas."""
# ─────────────────────────────────────────────────────────────────────────────────────────────────
# UNE VALEUR MANQUANTE N'EST JAMAIS UN ZÉRO SILENCIEUX (règle du propriétaire, relayée par O le
# 2026-10-31, après le défaut « CORT fabriqué à 0 » sur AADAPT et le CYP vide de woillard_2011)
#
# CE QUE LE CODE FAISAIT, mesuré avant de le changer :
#   · BINAIRE : `isfinite(v) ? v : 0.0` — un manquant devenait 0, c'est-à-dire la catégorie de
#     RÉFÉRENCE, et non la plus fréquente. Sur woillard_2011, `CYP` est vide pour moins de 10 sujets sur 186
#     [GOOD AM : identifiants retirés] : ils étaient comptés « non-expresseurs » au lieu d'« inconnus ».
#   · CONTINU (`log_ratio` et `zscore`) : un manquant rendait z = 0, c'est-à-dire EXACTEMENT la
#     médiane (z = log(v/med) = 0 ⟺ v = med). L'imputation médiane était donc déjà là — ce qui
#     manquait était de la DÉCLARER.
#   · COLONNE ENTIÈREMENT VIDE : tout à 0 et la forme nommée « constant ». Or une colonne sans
#     aucune donnée n'est pas une constante : c'est une absence, et elle doit SORTIR des candidates.
#
# LA RÈGLE POSÉE : mode pour les catégorielles, médiane pour les continues, et le COMPTE est rendu
# pour que l'appelant le déclare et refuse au-delà de 5 % des sujets. La décision de refuser
# appartient à l'appelant, qui a l'état ; cette fonction reste une transformation pure.
#
# ⚠️ CINQ VALEURS DE RETOUR, ET NON UNE SECONDE FONCTION. Une règle recopiée dans un second
# calculateur dérive de l'original : le compte d'imputations doit venir de la MÊME passe que la
# transformation. Les trois sites qui destructuraient quatre valeurs sont mis à jour.
#
# ⚠️ CE QUE CE CHANGEMENT DÉPLACE, mesuré : sur les jeux de la campagne, RIEN. `CYP` de
# woillard_2011 a pour mode 0, donc ses 2 imputations gardent la même valeur ; aucune autre
# colonne de ce jeu n'a de vide. Le changement compte pour une colonne dont le mode serait 1 —
# `STUDY` l'est (1 632 lignes à 1 contre 530 à 0), et s'il avait des vides ils recevaient 0,
# la MINORITÉ.
# ─────────────────────────────────────────────────────────────────────────────────────────────────

"""Le MODE d'un vecteur de valeurs finies — la plus fréquente, et la plus PETITE en cas d'égalité.

L'égalité se tranche de façon déterministe : sans cela, deux exécutions sur les mêmes données
pourraient imputer des catégories différentes, et un résultat qui dépend de l'ordre d'itération
d'un dictionnaire ne s'écrit pas dans un article."""
function mode_fini(finite::Vector{Float64})
    isempty(finite) && return NaN
    c = Dict{Float64,Int}()
    for v in finite
        c[v] = get(c, v, 0) + 1
    end
    nmax = maximum(values(c))
    return minimum(k for (k, n) in c if n == nmax)
end

function transform_covariate_full(vals::Vector{Float64})
    finite = filter(isfinite, vals)
    n_manquants = length(vals) - length(finite)
    # ── COLONNE ENTIÈREMENT VIDE : une ABSENCE, pas une constante. L'appelant doit la SORTIR des
    # candidates avec le motif « aucune donnée » (règle d'O) ; on ne lui rend donc pas une forme
    # qui se lirait comme un résultat.
    isempty(finite) && return (fill(0.0, length(vals)), "aucune_donnee", NaN, 1.0,
                               (n = n_manquants, n_total = length(vals),
                                valeur = NaN, regle = "aucune_donnee"))
    u = sort(unique(finite))
    if length(u) <= 2 && all(v in [0.0, 1.0] for v in u)
        md = mode_fini(finite)
        return ([isfinite(v) ? v : md for v in vals], "binary", 0.0, 1.0,
                (n = n_manquants, n_total = length(vals), valeur = md, regle = "mode"))
    end
    med = median(finite)
    if med > 0 && all(v > 0 for v in finite)
        # Un manquant rend z = 0, qui EST la médiane sur cette échelle : l'imputation est la même
        # qu'en `zscore`, et c'est pourquoi la règle est annoncée « médiane » dans les deux cas.
        return ([isfinite(v) && v > 0 ? log(v/med) : 0.0 for v in vals], "log_ratio", med, 1.0,
                (n = n_manquants, n_total = length(vals), valeur = med, regle = "mediane"))
    end
    sc = std(finite); sc = sc > 0 ? sc : 1.0
    return ([isfinite(v) ? (v-med)/sc : 0.0 for v in vals], "zscore", med, sc,
            (n = n_manquants, n_total = length(vals), valeur = med, regle = "mediane"))
end

"""La part de sujets imputés dépasse-t-elle le seuil ? `0.05` est la décision du propriétaire
(2026-10-31) : au-delà, la covariable est REFUSÉE plutôt qu'imputée — une colonne dont un sujet sur
vingt est inventé ne porte plus une mesure."""
const SEUIL_IMPUTATION = 0.05
part_imputee(imp) = imp.n_total > 0 ? imp.n / imp.n_total : 0.0
imputation_excessive(imp) = part_imputee(imp) > SEUIL_IMPUTATION

function transform_covariate(vals::Vector{Float64})
    z, kind, center, _, _ = transform_covariate_full(vals)
    return z, kind, center
end

col_as_float(rows, name::String) = (sym = Symbol(name);
    [sym in propertynames(r) ? as_float(r[sym]) : NaN for r in rows])

# ── Bruit résiduel ───────────────────────────────────────────────────────────
residual_var(yhat, s_add, s_prop) = s_add^2 .+ (s_prop^2) .* max.(abs.(yhat), 1e-8).^2

# ── Options SAEM ─────────────────────────────────────────────────────────────
struct SAEMOptions
    n_burnin::Int; n_conv::Int; n_se::Int; mh_per_iter::Int
    sa_exponent::Float64; mstep_every::Int; mstep_maxiter::Int
    target_accept::Float64; seed::Int
    # ── LA TOLÉRANCE D'ARRÊT ANTICIPÉ, ET POURQUOI ELLE EST ICI ──────────────────────────────
    # `-1.0` = « ne rien déclarer, laisser le DÉFAUT DU NOYAU ». Ce n'est PAS une copie de 5e-3 :
    # recopier un défaut, c'est le périmer en silence le jour où il change — j'ai fait l'erreur le
    # 2026-10-11 avec une trace qui annonçait « plafond de Newton 4 » alors que le noyau était
    # passé à 50.
    #
    # ⚠️ CE QUE `0.0` FAIT, ET POURQUOI AUCUN CHAMP « no_early_stop » N'EST NÉCESSAIRE. Le critère
    # du noyau est `stable = last_raw_drift < convergence_tol && …`, et `last_raw_drift` est un
    # maximum de valeurs absolues, donc ≥ 0. Avec une tolérance de 0, le test est TOUJOURS faux,
    # `stable_steps` reste à 0 et l'arrêt ne tombe jamais. Une tolérance nulle désactive donc
    # l'arrêt anticipé, exactement.
    #
    # POURQUOI ON VEUT POUVOIR LE DÉSACTIVER (couloir O, 2026-10-11). Les trois conditions du
    # critère portent sur des VARIATIONS ENTRE ITÉRATIONS. Avec `sa_exponent = 1.0`, γ = 1/(it−K₁)
    # devient petit en quelques dizaines d'itérations, donc la dérive passe sous le seuil PAR
    # ARITHMÉTIQUE, et une fenêtre de 4 suffit : la règle mesure la décroissance de γ, pas la
    # convergence de la moyenne stochastique. La phase de lissage peut donc s'interrompre avant
    # d'avoir moyenné, ce qui laisserait les graines systématiquement en deçà du maximum. C'est une
    # explication candidate du plancher de +17,8 à +34 points, à côté de « exploration » et de
    # « biais du pas M », et elle se vérifie SANS test EM.
    convergence_tol::Float64
end
# `sa_exponent=1.0` : le pas de la phase de convergence est γₖ = (k−K₁)⁻¹, comme chez Kuhn & Lavielle
# (2005), Monolix et nlmixr2. Il valait 0,7 — admissible au sens de Robbins-Monro, mais 4,5 fois
# plus grand que le canon à la 150ᵉ itération (150⁻⁰·⁷ = 0,030 contre 0,0067) : les paramètres
# faiblement identifiés continuaient de marcher et le critère de convergence, qui a raison de le
# voir, les déclarait non convergés. Protocole apparié (4 jeux simulés × 3 graines, mêmes données,
# graines et calendrier, seule l'option change) : convergés 12/12 contre 8/12, erreur médiane
# identique (0,0222 contre 0,0219), OFV(θ̂) ≤ OFV(θ*) aux variances ajustées 12/12 dans les deux
# bras, 1,3 à 2 fois plus rapide.
default_saem_options(; n_burnin=200, n_conv=300, n_se=100, mh_per_iter=12, sa_exponent=1.0,
                     mstep_every=2, mstep_maxiter=60, target_accept=0.30, seed=2026,
                     convergence_tol=-1.0) =
    SAEMOptions(Int(n_burnin), Int(n_conv), Int(n_se), Int(mh_per_iter), Float64(sa_exponent),
                Int(mstep_every), Int(mstep_maxiter), Float64(target_accept), Int(seed),
                Float64(convergence_tol))

# ── Optimiseur robuste (BFGS → NelderMead) ───────────────────────────────────
function robust_optimize(obj, par0, maxiter::Int)
    best_x = copy(par0); best_f = try Float64(obj(par0)) catch; 1e30 end
    try
        res = optimize(obj, par0, BFGS(), Optim.Options(iterations=maxiter, allow_f_increases=true, g_tol=1e-4))
        f = Float64(Optim.minimum(res))
        if isfinite(f) && f < best_f; return Optim.minimizer(res), f, "BFGS"; end
    catch; end
    try
        res = optimize(obj, par0, NelderMead(), Optim.Options(iterations=max(200, 3*maxiter)))
        f = Float64(Optim.minimum(res))
        if isfinite(f) && f < best_f; return Optim.minimizer(res), f, "NELDER_MEAD"; end
    catch; end
    return best_x, best_f, "FALLBACK"
end

# ── Helpers de sélection / colonnes covariables ──────────────────────────────
"""Les noms de colonne que LE CHARGEUR DU NOYAU lit comme une étiquette d'occasion.

⚠️ C'EST UNE RECOPIE, ET ELLE EST SURVEILLÉE. La liste vit dans `engines/saem_ude_julia/src/
SaemUDE.jl` (`for k in ("OCC", "OCCASION", "OCCID", "VISIT")`, vers la ligne 373), et le noyau est
chargé PARESSEUSEMENT par `engine/adapter.jl` : au moment où ce fichier est lu, le module n'existe
pas encore, donc une référence directe n'est pas possible. `tests/` compare donc les deux littéraux.
Le pilier en portait DÉJÀ une recopie dans `stages/m4_iiv_iov.jl` ; celle-ci la remplace, pour qu'il
y en ait UNE et non deux. ⚠️ Et le noyau n'a PAS été modifié à dessein : un autre couloir (MetaPK,
L22) l'édite dans un worktree au moment où ceci est écrit, et deux éditions du même fichier se
détruisent.

POURQUOI CES NOMS SORTENT DES COVARIABLES CANDIDATES (décision d'O, 2026-10-30). L'indice
d'occasion est un FACTEUR DE PLAN, comme `VISITE` que F3 exclut sur AADAPT. Mesuré le même jour : le
bras 16 (`pccp_woillard2011_iov`) avait retenu `OCC->V1` comme effet FIXE sur un jeu où l'IOV est
demandée — c'est-à-dire là où κ est précisément censé porter la variation entre occasions. Les
résultats diagnostiques de ce bras portant `OCC->V1` ne se citent pas.

ÉCART DÉCLARÉ : sur `woillard_2011.csv` (un sujet par PROFIL), la colonne `PERI` n'est PAS une clé
d'occasion pour le chargeur et reste donc offerte — c'est la « période post-greffe » que Woillard a
testée. Mesuré : ce jeu garde ses 10 candidates, avant comme après la règle.
"""
const COLONNES_OCCASION_DU_NOYAU = ("OCC", "OCCASION", "OCCID", "VISIT")

const STRUCTURAL_COLS = Set(uppercase.([
    "ID","TIME","EVID","AMT","DV","CMT","SS","II","MDV","TOD","RATE","TINF","ADDL",
    "ROW_UID","ORIG_ID","DRUG","ETUDE","VISITE","DV_TYPE","EVENT_TYPE","SOURCE",
]))

function candidate_covariate_columns(df::DataFrame, rows)
    cols = String[]
    for c in propertynames(df)
        name = string(c)
        uppercase(name) in STRUCTURAL_COLS && continue
        # L'étiquette d'occasion n'est pas une covariable : c'est κ qui la porte.
        uppercase(name) in COLONNES_OCCASION_DU_NOYAU && continue
        startswith(name, "Column") && continue
        vals = col_as_float(rows, name); finite = filter(isfinite, vals)
        length(unique(finite)) >= 2 || continue
        push!(cols, name)
    end
    return cols
end

function _dir_consistency(beta::Float64, expected::String)
    isfinite(beta) || return "not_estimated"
    e = lowercase(expected)
    obs = beta > 0.05 ? "positive" : beta < -0.05 ? "negative" : "near_zero"
    ok = e == "positive" ? beta > 0.0 : e == "negative" ? beta < 0.0 : true
    return ok ? "consistent:$obs" : "conflict:$obs"
end

# Forme exacte (Pilier A) : décalage log(facteur) par sujet (M3a).
function compute_exact_offset(rows, form::String, m::Dict)
    getcol(name) = col_as_float(rows, string(name))
    medpos(v) = (f = filter(x->isfinite(x)&&x>0, v); isempty(f) ? NaN : median(f))
    if form == "allometric_power"
        cov = string(get(m, "covariate", "WT")); exp_ = Float64(get(m, "exponent", 0.75))
        v = getcol(cov); ref = haskey(m, "reference") ? Float64(m["reference"]) : medpos(v)
        (isfinite(ref) && ref > 0) || return nothing
        return [isfinite(x) && x > 0 ? exp_*log(x/ref) : 0.0 for x in v]
    elseif form == "ffm_janmahasatian"
        wt = getcol(string(get(m,"weight_col","WT"))); ht = getcol(string(get(m,"height_col","HT_M")))
        sex = getcol(string(get(m,"sex_col","SEX"))); exp_ = Float64(get(m,"exponent",1.0))
        ffm = similar(wt)
        for i in eachindex(wt)
            if isfinite(wt[i]) && isfinite(ht[i]) && ht[i] > 0
                bmi = wt[i]/(ht[i]^2); male = isfinite(sex[i]) && sex[i] >= 0.5
                ffm[i] = male ? (9.27e3*wt[i])/(6.68e3+216*bmi) : (9.27e3*wt[i])/(8.78e3+244*bmi)
            else; ffm[i] = NaN; end
        end
        ref = medpos(ffm); (isfinite(ref) && ref > 0) || return nothing
        return [isfinite(x) && x > 0 ? exp_*log(x/ref) : 0.0 for x in ffm]
    elseif form == "bmi_linear"
        wt = getcol(string(get(m,"weight_col","WT"))); ht = getcol(string(get(m,"height_col","HT_M")))
        bmi = [(isfinite(wt[i]) && isfinite(ht[i]) && ht[i]>0) ? wt[i]/(ht[i]^2) : NaN for i in eachindex(wt)]
        ref = medpos(bmi); (isfinite(ref) && ref>0) || return nothing
        exp_ = Float64(get(m,"exponent",1.0))
        return [isfinite(x) && x>0 ? exp_*log(x/ref) : 0.0 for x in bmi]
    end
    return nothing
end

# ── JSON sûr (NaN/Inf → null) ────────────────────────────────────────────────
json_safe(x) = x
json_safe(x::AbstractFloat) = isfinite(x) ? x : nothing
json_safe(d::AbstractDict) = Dict(string(k) => json_safe(v) for (k, v) in d)
json_safe(a::AbstractVector) = [json_safe(v) for v in a]
write_json(path, x) = open(io -> JSON3.write(io, json_safe(x)), path, "w")
