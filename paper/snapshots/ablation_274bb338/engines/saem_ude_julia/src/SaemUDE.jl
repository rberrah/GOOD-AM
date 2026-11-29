module SaemUDE

using LinearAlgebra
using Random
using Statistics
using Dates

export PKAxes, compose_pk_model, pk_axes_from_name, pk_name_from_axes,
       UDEFlux, CovariateEffect, NLMEModel, SAEMOptions, SAEMFit, load_nonmem_csv, builtin_model,
       fit_saem, fit_saem_replicates, predict_subject, write_fit_json

const SMALL = 1e-9
const _TIME_KEYS = ("TIME", "NOMTIME", "NTIME", "ELAPSED", "TAD", "TIMEAFTERDOSE")
const _DATETIME_KEYS = ("DATETIME", "DATETIMEUTC", "DATE_TIME", "DATEANDTIME")
const _DATE_KEYS = ("DATE", "DAT", "DAT1", "DATE1")
const _CLOCK_TIME_KEYS = ("TIME", "CLOCKTIME", "CLOCK")
const _INTERNAL_TIME_KEY = "__SAEMUDE_TIME"
# ─────────────────────────────────────────────────────────────────────────────
# LA LONGUEUR DE LA CHAÎNE DE TRANSIT EST UNE CONVENTION, ET ELLE DOIT ÊTRE DÉCLARÉE
#
# La dose entre dans le PREMIER compartiment de la chaîne, donc `n` compartiments valent `n`
# transferts à taux ktr avant le central, et `MTT = n / ktr`. Un « dépôt + 3 transits » n'est PAS
# une structure différente : un dépôt vidé au taux ktr EST un compartiment de transit, donc cette
# écriture-là vaut `n = 4` et `MTT = 4 / ktr`.
#
# Conséquence mesurable, et c'est le constat du couloir O du 2026-10-01 : pour un MÊME MTT, un ktr
# estimé sur une chaîne de 3 vaut 3/4 de celui qu'on estimerait sur une chaîne de 4. Comparer notre
# KTR à celui de Woillard sans dire quelle longueur chacun emploie n'est pas une comparaison.
#
# Le défaut reste 3 — RIEN NE CHANGE sans déclaration explicite. `PKDT_B_N_TRANSIT` le règle, et
# `n_transit()` est lu par TOUS les prédicteurs : le champ `PKAxes.transit_n` existait déjà, mais
# deux branches de `nlme_model_from_name` figeaient la constante globale et l'ignoraient — un bouton
# à moitié câblé est une façon silencieuse de croire qu'on a réglé quelque chose.
# ─────────────────────────────────────────────────────────────────────────────
const N_TRANSIT = 3

"""Longueur de la chaîne de transit = nombre de transferts à taux ktr avant le central
(`MTT = n / ktr`). Réglée par `PKDT_B_N_TRANSIT` ; défaut 3. Une valeur hors [1, 12] est refusée :
une chaîne d'un transfert est une absorption d'ordre 1 déguisée, et au-delà de douze la
décomposition propre perturbée (`_ktr_chain`) n'est plus fiable."""
function n_transit()
    v = get(ENV, "PKDT_B_N_TRANSIT", "")
    isempty(v) && return N_TRANSIT
    n = tryparse(Int, strip(v))
    n === nothing && error("PKDT_B_N_TRANSIT = « $v » n'est pas un entier")
    (1 <= n <= 12) || error("PKDT_B_N_TRANSIT = $n hors de [1, 12]")
    return n
end

struct DoseEvent
    time::Float64
    amt::Float64
    cmt::Int
    occasion::Int
    rate::Float64
    duration::Float64
    ii::Float64
    steady_state::Bool
    ss_backfill::Int
    ss_code::Int
end

DoseEvent(time::Real, amt::Real, cmt::Integer; rate::Real=0.0, duration::Real=0.0,
          ii::Real=NaN, steady_state::Bool=false, ss_backfill::Integer=0,
          occasion::Integer=1, ss_code::Integer=-1) =
    begin
        code = Int(ss_code)
        code < 0 && (code = steady_state ? 1 : 0)
        code in (0, 1, 2) || error("SS code must be 0, 1 or 2")
        DoseEvent(Float64(time), Float64(amt), Int(cmt), Int(occasion), Float64(rate),
                  Float64(duration), Float64(ii), code > 0, Int(ss_backfill), code)
    end

DoseEvent(time::Float64, amt::Float64, cmt::Int, rate::Float64, duration::Float64) =
    DoseEvent(time, amt, cmt; rate=rate, duration=duration)

# Constructeur RÉTRO-COMPATIBLE à 9 arguments (les 9 premiers champs, SANS `ss_code`).
# Le champ `ss_code` est le 10e, ajouté après coup. Les constructeurs du chemin IN-MEMORY
# (`adapter.jl` : `_saemude_subjects` / `_saemude_event_for_model`) ont été écrits contre la struct
# à 9 champs et passent 9 arguments positionnels. Ce chemin n'avait jamais été exercé — la
# production charge toujours saemude depuis un CSV (`load_nonmem_csv`), et `build_kb` (sujets
# simulés en mémoire) en est le PREMIER consommateur, d'où un `MethodError` bloquant. On restaure
# l'interface à 9 arguments en déléguant au constructeur à mots-clés, qui calcule
# `ss_code = steady_state ? 1 : 0` — exactement sa propre convention de défaut. Pur ajout : aucun
# appelant existant ne change de comportement.
DoseEvent(time::Real, amt::Real, cmt::Integer, occasion::Integer, rate::Real, duration::Real,
          ii::Real, steady_state::Bool, ss_backfill::Integer) =
    DoseEvent(time, amt, cmt; occasion=occasion, rate=rate, duration=duration, ii=ii,
              steady_state=steady_state, ss_backfill=ss_backfill)

struct Observation
    time::Float64
    dv::Float64
    cmt::Int
    dvid::Int
    occasion::Int
    censored::Bool
    loq::Float64
    censoring::Symbol
    uloq::Float64
end

Observation(time::Float64, dv::Float64, cmt::Int) =
    Observation(time, dv, cmt, cmt, 1, false, NaN, :none, NaN)

Observation(time::Float64, dv::Float64, cmt::Int, censored::Bool, loq::Float64) =
    Observation(time, dv, cmt, cmt, 1, censored, loq, censored ? :left : :none, NaN)

Observation(time::Real, dv::Real, cmt::Integer; dvid::Integer=cmt,
            occasion::Integer=1,
            censored::Bool=false, loq::Real=NaN, censoring::Symbol=censored ? :left : :none,
            uloq::Real=NaN) =
    Observation(Float64(time), Float64(dv), Int(cmt), Int(dvid), Int(occasion), censored,
                Float64(loq), censoring, Float64(uloq))

struct SubjectData
    id::String
    events::Vector{DoseEvent}
    observations::Vector{Observation}
    covariates::Dict{String,Float64}
    occasion_covariates::Dict{Int,Dict{String,Float64}}
    time_covariates::Dict{String,Vector{Tuple{Float64,Int,Float64}}}
    reset_times::Vector{Float64}
end

SubjectData(id::String, events::Vector{DoseEvent}, observations::Vector{Observation}) =
    SubjectData(id, events, observations, Dict{String,Float64}(),
                Dict{Int,Dict{String,Float64}}(),
                Dict{String,Vector{Tuple{Float64,Int,Float64}}}(), Float64[])

SubjectData(id::String, events::Vector{DoseEvent}, observations::Vector{Observation},
            covariates::Dict{String,Float64}) =
    SubjectData(id, events, observations, covariates, Dict{Int,Dict{String,Float64}}(),
                Dict{String,Vector{Tuple{Float64,Int,Float64}}}(), Float64[])

SubjectData(id::String, events::Vector{DoseEvent}, observations::Vector{Observation},
            covariates::Dict{String,Float64}, reset_times::Vector{Float64}) =
    SubjectData(id, events, observations, covariates, Dict{Int,Dict{String,Float64}}(),
                Dict{String,Vector{Tuple{Float64,Int,Float64}}}(), reset_times)

SubjectData(id::String, events::Vector{DoseEvent}, observations::Vector{Observation},
            covariates::Dict{String,Float64},
            occasion_covariates::Dict{Int,Dict{String,Float64}},
            reset_times::Vector{Float64}) =
    SubjectData(id, events, observations, covariates, occasion_covariates,
                Dict{String,Vector{Tuple{Float64,Int,Float64}}}(), reset_times)

struct UDEFlux
    kind::Symbol
    param_names::Vector{String}
    flux::Function
end

UDEFlux(flux::Function, kind::Symbol, param_names::Vector{String}) =
    UDEFlux(kind, param_names, flux)

struct CovariateEffect
    covariate::String
    parameter::String
    beta_name::String
    center::Float64
    scale::Float64
end

CovariateEffect(covariate::AbstractString, parameter::AbstractString;
                beta_name::AbstractString="$(covariate)_on_$(parameter)",
                center::Real=0.0, scale::Real=1.0) =
    CovariateEffect(String(covariate), String(parameter), String(beta_name),
                    Float64(center), Float64(scale))

# ⚠️ `rhs!` EST PARAMÉTRÉ, ET CE N'EST PAS COSMÉTIQUE. Déclaré `::Function` — un type ABSTRAIT —
# chaque `model.rhs!(…)` était une répartition DYNAMIQUE : Julia ne pouvait ni spécialiser ni
# inliner, et BOXAIT les arguments à chaque évaluation du second membre.
#
# MESURÉ le 2026-10-21 (job 1697683, `Profile.Allocs` agrégé par CADRE et non par type) sur
# `2cmt_transit_mm_Ffix`, woillard_2011 : la ligne `model.rhs!(du, u, theta, …)` de
# `_rhs_with_input!` portait **362 214 allocations et 5,527 MiB, soit 90,7 %** du total, à ~16
# octets l'unité — la signature même du boxage. Les tampons de `_advance!`, eux, pèsent 0,2 % :
# l'hypothèse « hisser les tampons » visait 0,2 % et non 90,7 %.
# Référence du même jour : un ajustement MM BORNÉ (10 burn-in + 10 conv, une graine) coûte
# **3 342,5 s et 264,288 GiB** d'allocations.
#
# Paramétrer le champ rend le site d'appel MONOMORPHE. Les signatures `::NLMEModel` existantes
# restent valides (`NLMEModel` est alors un UnionAll), et l'arithmétique est inchangée — c'est
# pourquoi la vérification attendue est la BIT-IDENTITÉ des prédictions, pas un accord approché.
struct NLMEModel{F,U}
    name::String
    param_names::Vector{String}
    links::Vector{Symbol}
    n_states::Int
    dose_state::Int
    obs_state::Int
    rhs!::F
    ude::U
end

struct SAEMOptions
    n_burnin::Int
    n_em::Int
    mh_per_iter::Int
    seed::Int
    gamma_exponent::Float64
    mstep_every::Int
    mstep_maxiter::Int
    dt_max::Float64
    trace_every::Int
    proposal_adapt_every::Int
    convergence_window::Int
    convergence_tol::Float64
    residual_error::Symbol
    omega_structure::Symbol
    iov_structure::Symbol
    compute_se::Bool
    vpc_nsim::Int
    # Recuit simulé sur Ω pendant le burn-in (mécanisme Monolix) : ω ne peut pas DÉCROÎTRE plus vite
    # qu'un facteur `omega_anneal_factor` par itération. 1.0 = désactivé.
    omega_anneal_factor::Float64
    # ⚠️ BUDGET DE TEMPS MURAL, EN SECONDES (0 = illimité).
    #
    # Le SAEM est un algorithme ANYTIME : il améliore son estimé itération après itération, donc
    # s'arrêter tôt rend un estimé utilisable et non une erreur. Sans borne, en revanche, UN candidat
    # pathologique bloque tout ce qui le suit — mesuré le 2026-08-24 : les six exécutions complètes
    # du pilier ont passé 3 h 28 dans l'étage structure sans écrire une ligne, théophylline comprise,
    # 12 sujets. Le KB ne s'en apercevait pas parce qu'il bornait chaque ajustement DEHORS, avec un
    # `timeout`, ce que le pipeline ne fait pas.
    #
    # Un dépassement est ENREGISTRÉ (`diagnostics["stopped_on_time_budget"]`) et devient une donnée
    # d'apprentissage — « structure trop coûteuse sur ces données » — au lieu d'un trou.
    max_seconds::Float64
    # ── PARAMÈTRES À CHARGER AU BIC EN PLUS DE CEUX QUE LE MODÈLE DÉCLARE ─────────────────────────
    # `k = np + nb + omega_npar + residual` compte UN β par effet de covariable. C'est juste pour
    # une covariable brute ou transformée : la transformation ne coûte aucun degré de liberté, ses
    # constantes (médiane, écart-type) étant des STATISTIQUES des données, non des paramètres
    # ajustés.
    #
    # ⚠️ ÇA CESSE D'ÊTRE JUSTE DÈS QU'UNE EXPRESSION DÉCOUVERTE ENTRE COMME COVARIABLE. Une forme
    # rendue par PySR — `WT·0,0429 + HT_M/(0,110·SEX − 0,581)` — porte des constantes AJUSTÉES SUR
    # CES DONNÉES. Ne charger que le β du lien, c'est offrir à l'expression tous ses degrés de
    # liberté gratuitement, et le ΔBIC qui la retiendrait comparerait un modèle à 1 paramètre de
    # plus à un modèle qui en a réellement k+1. La découverte gagnerait par construction.
    #
    # Ce champ porte donc le NOMBRE DE CONSTANTES AJUSTÉES qu'une expression réinsérée apporte, et
    # l'étage qui la réinsère le déclare. 0 = rien à charger, le cas de tout modèle ordinaire.
    # `diagnostics["bic_extra_params"]` le publie, pour qu'un consommateur voie la charge et non
    # seulement son effet.
    extra_bic_params::Int
    # VPC DIFFÉRÉE (levier (b), O, 2026-10-25) : `fit_saem` (chemin sans IOV) ne la calcule pas ; elle l'est
    # ensuite UNE fois, sur la graine retenue du multistart, par `vpc_apres_coup!`, à l'identique au bit.
    # Mesuré : 14 % exclusif d'un ajustement MM × équilibre, payés dans CHAQUE graine (profil, job 1700834).
    vpc_differee::Bool
    # K CHAÎNES DE MARKOV PAR SUJET AU PAS E (mesure MetaPK, O, 2026-10-26). La forme est celle de
    # nlmixr2 (`saemControl(nmc = 3)`, `saem.cpp` : `Statphi11/nmc`) et de Monolix (« le nombre de
    # chaînes dit combien de fois le jeu est répliqué ») : chaque chaîne tire ses η avec son propre
    # flux, et les statistiques suffisantes reçoivent la MOYENNE sur les chaînes. 1 = le noyau d'avant,
    # au bit. 0 = AUTOMATIQUE à la Monolix : le plus petit K tel que K × N ≥ `min_sujets_chaines`
    # (exemple documenté de Monolix : théophylline, 12 sujets, minimum 50 → 5 chaînes).
    n_chaines::Int
    min_sujets_chaines::Int
end

SAEMOptions(; n_burnin::Int=240, n_em::Int=760, mh_per_iter::Int=12, seed::Int=2026,
            gamma_exponent::Float64=1.0, mstep_every::Int=5, mstep_maxiter::Int=80,
            dt_max::Float64=0.05, trace_every::Int=10, proposal_adapt_every::Int=20,
            convergence_window::Int=4, convergence_tol::Float64=5e-3,
            residual_error::Symbol=:combined, omega_structure::Symbol=:diagonal,
            iov_structure::Symbol=:diagonal, compute_se::Bool=true, vpc_nsim::Int=40,
            omega_anneal_factor::Float64=0.98, max_seconds::Float64=0.0,
            extra_bic_params::Int=0, vpc_differee::Bool=false, n_chaines::Int=1,
            min_sujets_chaines::Int=50) =
    SAEMOptions(n_burnin, n_em, mh_per_iter, seed, gamma_exponent, mstep_every,
                mstep_maxiter, dt_max, trace_every, proposal_adapt_every,
                convergence_window, convergence_tol, residual_error, omega_structure,
                iov_structure, compute_se, vpc_nsim, omega_anneal_factor, max_seconds,
                extra_bic_params, vpc_differee, n_chaines, min_sujets_chaines)

"""Le nombre de chaînes RÉSOLU pour `N` sujets : `n_chaines` s'il vaut au moins 1, sinon la règle
de Monolix — répliquer jusqu'à `min_sujets_chaines` sujets."""
_n_chaines_resolu(o::SAEMOptions, N::Integer) =
    o.n_chaines >= 1 ? o.n_chaines : max(1, cld(o.min_sujets_chaines, max(Int(N), 1)))

struct SAEMFit
    model_name::String
    param_names::Vector{String}
    iiv_mask::Vector{Bool}
    beta_names::Vector{String}
    subject_ids::Vector{String}
    theta_pop::Vector{Float64}
    raw_pop::Vector{Float64}
    betas::Vector{Float64}
    omega::Vector{Float64}
    omega_matrix::Matrix{Float64}
    omega_structure::Symbol
    se_raw::Vector{Float64}
    se_theta::Vector{Float64}
    rse_theta_pct::Vector{Float64}
    se_beta::Vector{Float64}
    rse_beta_pct::Vector{Float64}
    omega_param_names::Vector{String}
    omega_param_values::Vector{Float64}
    se_omega::Vector{Float64}
    rse_omega_pct::Vector{Float64}
    sigma_names::Vector{String}
    sigma_values::Vector{Float64}
    se_sigma::Vector{Float64}
    rse_sigma_pct::Vector{Float64}
    covariance_raw::Matrix{Float64}
    covariance_theta::Matrix{Float64}
    covariance_fixed::Matrix{Float64}
    sigma_add::Float64
    sigma_prop::Float64
    objective::Float64
    bic::Float64
    eta_map::Matrix{Float64}
    individual_estimates::Vector{Dict{String,Any}}
    residuals::Vector{Dict{String,Any}}
    acceptance::Float64
    converged::Bool
    trace::Vector{Dict{String,Any}}
    warnings::Vector{String}
    diagnostics::Dict{String,Any}
end

_link(x::Float64, link::Symbol) = link === :identity ? x : exp(x)
_invlink(x::Float64, link::Symbol) = link === :identity ? x : log(max(x, SMALL))

"""Une observation NON CENSURÉE est-elle retenue comme donnée de vraisemblance ?

⚠️ CE PRÉDICAT A UN JUMEAU DANS LE PILIER (`observation_retenue`, base_utils.jl) ET LES DEUX
DOIVENT RENDRE LA MÊME DÉCISION. Ils ont divergé d'un seul caractère — ici `dv >= 0`, là-bas
`y > 0` — et ce caractère a coûté ceci, mesuré le 2026-10-26 : le pilier écartait les neuf
observations à `DV = 0` de `monolix_bench/theophylline.csv`, le noyau les GARDAIT à la relecture du
fichier source, et la chaîne ajustait donc une vraisemblance que le pilier croyait ne pas avoir
donnée. Ces lignes sont au temps 0 d'un modèle oral, donc la prédiction y vaut 0 : sous toute erreur
à composante proportionnelle la variance tombe au plancher de 1e-12, le terme vaut log(1e-12) pour
un résidu nul, et LA VRAISEMBLANCE N'EST PAS BORNÉE — l'ajustement est récompensé de pousser σ vers
zéro (σ_add mesuré à 9,9e-10, épinglé au plancher). Au même θ, le même jeu donnait 410,6076 sans la
relecture et 178,4693 avec. Le BIC, lui, pénalisait sur 132 pendant que la ligne de traits publiait
123 : deux nombres pour la même quantité dans le même enregistrement.
Un zéro mesuré n'est pas une absence de signal : s'il doit entrer, c'est comme donnée CENSURÉE à
gauche, par la branche au-dessus, et le registre le porte. Témoin : `predicat_observation.jl`.

⚠️ LA BRANCHE CENSURÉE N'EST PAS CONCERNÉE : un BLQ gauche à `DV = 0` avec sa LOQ est légitime et
reste GARDÉ. Ce prédicat ne juge que les observations non censurées."""
observation_retenue(dv::Float64)::Bool = isfinite(dv) && dv > 0.0

function load_nonmem_csv(path::AbstractString; dv_scale::Float64=1.0,
                         covariate_columns::AbstractVector{<:AbstractString}=String[],
                         ss_backfill::Int=10,
                         # Le COMPTE des observations écartées parce que `DV = 0`, remonté sans
                         # changer le type de retour : douze sondes appellent cette fonction.
                         compte_dv_zero::Union{Nothing,Base.RefValue{Int}}=nothing)
    ss_backfill >= 0 || error("ss_backfill must be non-negative")
    raw_rows = _read_csv_rows(path)
    rows = [row for row in raw_rows if !_row_excluded(row)]
    !isempty(raw_rows) && isempty(rows) &&
        error("No usable rows in $path after IGNORE/DROP filtering")
    required = ["ID", "DV"]
    missing = [c for c in required if isempty(rows) || !haskey(first(rows), c)]
    isempty(missing) || error("Missing required columns: $(missing)")
    (_has_time_key(first(rows)) || _has_absolute_time_key(first(rows))) ||
        error("Missing required time column: one of $(collect(_TIME_KEYS)) or DATE/DATETIME")
    has_amt = haskey(first(rows), "AMT")
    has_evid = haskey(first(rows), "EVID")
    has_cmt = haskey(first(rows), "CMT")
    has_dvid = haskey(first(rows), "DVID")
    has_mdv = haskey(first(rows), "MDV")
    has_cens = haskey(first(rows), "CENS") || haskey(first(rows), "BLQ")
    has_addl = haskey(first(rows), "ADDL")
    has_ii = haskey(first(rows), "II")
    has_ss = haskey(first(rows), "SS")
    has_rate = haskey(first(rows), "RATE")
    occasion_key = ""
    for k in ("OCC", "OCCASION", "OCCID", "VISIT")
        if haskey(first(rows), k)
            occasion_key = k
            break
        end
    end
    duration_key = ""
    for k in ("DURATION", "DUR", "TINF")
        if haskey(first(rows), k)
            duration_key = k
            break
        end
    end
    subjects = SubjectData[]
    ids = unique([r["ID"] for r in rows])
    for id in ids
        group = [r for r in rows if r["ID"] == id]
        _annotate_elapsed_times!(group)
        events = DoseEvent[]
        obs = Observation[]
        covariates = Dict{String,Float64}()
        occasion_covariates = Dict{Int,Dict{String,Float64}}()
        time_covariates = Dict{String,Vector{Tuple{Float64,Int,Float64}}}()
        reset_times = Float64[]
        for c in covariate_columns
            name = String(c)
            vals = [_parse_float(row[name]) for row in group
                    if haskey(row, name) && isfinite(_parse_float(row[name]))]
            isempty(vals) || (covariates[name] = median(vals))
            by_occ = Dict{Int,Vector{Float64}}()
            by_time_occ = Dict{Tuple{Float64,Int},Vector{Float64}}()
            for row in group
                haskey(row, name) || continue
                value = _parse_float(row[name])
                isfinite(value) || continue
                occ = isempty(occasion_key) ? 1 : _parse_int_default(row, occasion_key, 1)
                push!(get!(by_occ, occ, Float64[]), value)
                time = _row_time(row)
                isfinite(time) && push!(get!(by_time_occ, (time, occ), Float64[]), value)
            end
            for (occ, occ_vals) in by_occ
                isempty(occ_vals) && continue
                occasion_covariates[occ] = get(occasion_covariates, occ, Dict{String,Float64}())
                occasion_covariates[occ][name] = median(occ_vals)
            end
            timeline = Tuple{Float64,Int,Float64}[]
            for ((time, occ), vals_at_time) in by_time_occ
                isempty(vals_at_time) && continue
                push!(timeline, (time, occ, median(vals_at_time)))
            end
            sort!(timeline, by=x -> (x[2], x[1]))
            !isempty(timeline) && (time_covariates[name] = timeline)
        end
        for row in group
            amt = has_amt ? _parse_float_default(row, "AMT", 0.0) : 0.0
            evid = has_evid ? _parse_int_default(row, "EVID", 0) : (amt > 0.0 ? 1 : 0)
            time = _row_time(row)
            cmt = has_cmt ? _parse_int_default(row, "CMT", 1) : 1
            dvid = has_dvid ? _parse_int_default(row, "DVID", cmt) : cmt
            occasion = isempty(occasion_key) ? 1 : _parse_int_default(row, occasion_key, 1)
            if evid == 3 || evid == 4
                push!(reset_times, time)
            end
            if evid in (1, 4) && amt > 0
                ii = has_ii ? _parse_float_default(row, "II", NaN) : NaN
                ss_code = has_ss ? _parse_int_default(row, "SS", 0) : 0
                addl = has_addl ? max(0, _parse_int_default(row, "ADDL", 0)) : 0
                rate = has_rate ? _parse_float_default(row, "RATE", 0.0) : 0.0
                duration = isempty(duration_key) ? 0.0 : _parse_float_default(row, duration_key, 0.0)
                append!(events, _expand_dose_events(time, amt, cmt, ii, addl, ss_code,
                                                    rate, duration, ss_backfill, occasion))
            end
            # MDV ABSENTE : on la DÉDUIT de EVID, on ne la suppose pas nulle. La convention
            # NONMEM veut MDV=1 sur tout enregistrement qui n'est pas une observation ; supposer 0
            # partout fait d'une ligne de dose portant `DV=0` une OBSERVATION FANTÔME. Un zéro
            # artificiel entre alors dans la vraisemblance, le vecteur d'observations porte deux
            # `cmt` distincts, et la redirection de compartiment — qui exige un cmt unique — se
            # désarme sans rien dire. Les jeux du KB n'y échappaient que par la convention `DV=.`,
            # c'est-à-dire par chance et non par construction.
            # ⚠️ L'EXCEPTION MONOLIX, et elle est la seule. Voir `_declares_observation` pour la
            # mesure qui l'a imposée : la règle de `18bb2280` est juste et conservée, mais elle
            # rabattait sur « dose seule » une ligne portant une mesure que le fichier DÉCLARE.
            mdv = if has_mdv
                _parse_int_default(row, "MDV", 0)
            elseif evid == 0
                0
            else
                _declares_observation(row) ? 0 : 1
            end
            dv = _parse_float(row["DV"]) * dv_scale
            censoring = _censoring_from_row(row)
            censored = censoring !== :none
            limit = haskey(row, "LIMIT") ? _parse_float(row["LIMIT"]) * dv_scale : NaN
            loq = haskey(row, "LLOQ") ? _parse_float(row["LLOQ"]) * dv_scale :
                  (haskey(row, "LOQ") ? _parse_float(row["LOQ"]) * dv_scale : NaN)
            uloq = haskey(row, "ULOQ") ? _parse_float(row["ULOQ"]) * dv_scale :
                   (censoring === :right && haskey(row, "LOQ") ? _parse_float(row["LOQ"]) * dv_scale : NaN)
            if censored
                if censoring === :left && !isfinite(loq) && isfinite(dv)
                    loq = dv
                elseif censoring === :right && !isfinite(uloq) && isfinite(dv)
                    uloq = dv
                elseif censoring === :interval && isfinite(dv) && isfinite(limit) &&
                       (!isfinite(loq) || !isfinite(uloq))
                    loq = min(dv, limit)
                    uloq = max(dv, limit)
                end
            end
            if mdv == 0 && censored && _valid_censoring_bounds(censoring, loq, uloq)
                dv_cens = isfinite(dv) && dv >= 0.0 ? dv :
                          (censoring === :right ? uloq :
                           (censoring === :interval ? (loq + uloq) / 2 : loq))
                push!(obs, Observation(time, dv_cens, cmt; dvid=dvid,
                                       occasion=occasion,
                                       censored=true, loq=loq,
                                       censoring=censoring, uloq=uloq))
            elseif mdv == 0 && observation_retenue(dv)
                push!(obs, Observation(time, dv, cmt; dvid=dvid, occasion=occasion))
            elseif mdv == 0 && isfinite(dv) && dv == 0.0
                # ÉCARTÉE, ET COMPTÉE : une exclusion muette est ce qui a permis au BIC de pénaliser
                # sur un n que la vraisemblance n'avait pas lu.
                compte_dv_zero === nothing || (compte_dv_zero[] += 1)
            end
        end
        sort!(events, by=e -> e.time)
        sort!(obs, by=o -> o.time)
        sort!(reset_times)
        !isempty(obs) && push!(subjects, SubjectData(id, events, obs, covariates,
                                                     occasion_covariates, time_covariates,
                                                     reset_times))
    end
    isempty(subjects) && error("No usable subjects in $path")
    return subjects
end

function _normalize_rate_duration(amt::Float64, rate::Float64, duration::Float64)
    duration < 0.0 && error("Negative infusion duration is not supported")
    if rate < 0.0
        code = Int(round(rate))
        abs(rate - code) <= 1e-8 && code in (-1, -2) ||
            error("Only NONMEM/nlmixr2 RATE=-1 or RATE=-2 model-estimated infusions are supported")
        duration > 0.0 && return amt / max(duration, SMALL), duration
        return Float64(code), 0.0
    end
    if rate > 0.0 && duration <= 0.0
        duration = amt / max(rate, SMALL)
    elseif duration > 0.0 && rate <= 0.0
        rate = amt / duration
    end
    return rate, duration
end

function _expand_dose_events(time::Float64, amt::Float64, cmt::Int, ii::Float64,
                             addl::Int, ss_code::Int, rate::Float64,
                             duration::Float64, ss_backfill::Int, occasion::Int)
    ss_code in (0, 1, 2) || error("SS code must be 0, 1 or 2")
    ss = ss_code > 0
    addl > 0 && !(isfinite(ii) && ii > 0.0) && error("ADDL requires a positive II value")
    ss && !(isfinite(ii) && ii > 0.0) && error("SS steady-state expansion requires a positive II value")
    rate, duration = _normalize_rate_duration(amt, rate, duration)
    out = DoseEvent[]
    push!(out, DoseEvent(time, amt, cmt; rate=rate, duration=duration,
                         ii=ii, steady_state=ss, ss_backfill=ss_backfill,
                         occasion=occasion, ss_code=ss_code))
    for k in 0:addl
        k == 0 && continue
        push!(out, DoseEvent(time + k * ii, amt, cmt; rate=rate, duration=duration,
                             occasion=occasion))
    end
    return out
end

function _parse_float(x::AbstractString)
    s = strip(x)
    if isempty(s) || uppercase(s) in ("NA", "NAN", ".")
        return NaN
    end
    try
        return parse(Float64, s)
    catch err
        if occursin(",", s) && !occursin(".", s) && count(==(','), s) == 1
            return parse(Float64, replace(s, "," => "."))
        end
        rethrow(err)
    end
end

function _try_parse_float(x::AbstractString)
    try
        return _parse_float(x)
    catch
        return NaN
    end
end

const _ROW_FILTER_FALSE_VALUES = Set(["", ".", "0", "0.0", "FALSE", "F", "N", "NO",
                                      "NONE", "NA", "NAN"])

function _row_filter_active(value::AbstractString)::Bool
    raw = strip(value)
    up = uppercase(raw)
    up in _ROW_FILTER_FALSE_VALUES && return false
    numeric = _try_parse_float(raw)
    isfinite(numeric) && return abs(numeric) > 1e-12
    return true
end

function _row_excluded(row::Dict{String,String})::Bool
    for key in ("IGNORE", "DROP")
        haskey(row, key) && _row_filter_active(row[key]) && return true
    end
    return false
end

function _has_time_key(row::Dict{String,String})::Bool
    return any(k -> haskey(row, k), _TIME_KEYS)
end

function _has_absolute_time_key(row::Dict{String,String})::Bool
    return any(k -> haskey(row, k), _DATETIME_KEYS) ||
           any(k -> haskey(row, k), _DATE_KEYS) ||
           any(k -> haskey(row, k), _CLOCK_TIME_KEYS)
end

function _numeric_row_time(row::Dict{String,String})
    haskey(row, _INTERNAL_TIME_KEY) && return _try_parse_float(row[_INTERNAL_TIME_KEY])
    for key in _TIME_KEYS
        haskey(row, key) || continue
        value = _try_parse_float(row[key])
        isfinite(value) && return value
    end
    return nothing
end

function _row_time(row::Dict{String,String})::Float64
    value = _numeric_row_time(row)
    value === nothing || return value
    available = [k for k in vcat(collect(_TIME_KEYS), collect(_DATETIME_KEYS),
                                 collect(_DATE_KEYS), collect(_CLOCK_TIME_KEYS))
                 if haskey(row, k)]
    isempty(available) && error("Missing required time column: one of $(collect(_TIME_KEYS))")
    error("No numeric time value found in columns $(available)")
end

const _DATE_FORMATS = (
    dateformat"yyyy-mm-dd",
    dateformat"yyyy/mm/dd",
    dateformat"dd/mm/yyyy",
    dateformat"mm/dd/yyyy",
    dateformat"dd-mm-yyyy",
    dateformat"mm-dd-yyyy",
    dateformat"ddmmmyyyy",
)

function _parse_date_days(x::AbstractString)
    s = strip(x)
    isempty(s) && return nothing
    for fmt in _DATE_FORMATS
        try
            return Float64(Dates.value(Date(s, fmt)))
        catch
        end
    end
    return nothing
end

function _parse_clock_hours(x::AbstractString)
    s = uppercase(strip(x))
    isempty(s) && return nothing
    m = match(r"^(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?\s*([AP]M)?$", s)
    m === nothing && return nothing
    hour = parse(Int, m.captures[1])
    minute = parse(Int, m.captures[2])
    second = m.captures[3] === nothing ? 0.0 : parse(Float64, m.captures[3])
    suffix = m.captures[4]
    if suffix == "PM" && hour < 12
        hour += 12
    elseif suffix == "AM" && hour == 12
        hour = 0
    end
    0 <= hour < 24 || return nothing
    0 <= minute < 60 || return nothing
    0.0 <= second < 60.0 || return nothing
    return hour + minute / 60.0 + second / 3600.0
end

function _parse_datetime_hours(x::AbstractString)
    s = replace(strip(x), "T" => " ")
    s = replace(s, r"Z$" => "")
    parts = split(s)
    isempty(parts) && return nothing
    days = _parse_date_days(parts[1])
    days === nothing && return nothing
    clock = length(parts) >= 2 ? _parse_clock_hours(parts[2]) : 0.0
    clock === nothing && return nothing
    return days * 24.0 + clock
end

function _absolute_row_hours(row::Dict{String,String})
    for key in _DATETIME_KEYS
        haskey(row, key) || continue
        value = _parse_datetime_hours(row[key])
        value === nothing || return value
    end
    date_days = nothing
    for key in _DATE_KEYS
        haskey(row, key) || continue
        raw = strip(row[key])
        value = occursin(r"\s|T", raw) ? _parse_datetime_hours(raw) : nothing
        if value !== nothing
            return value
        end
        date_days = _parse_date_days(raw)
        date_days === nothing || break
    end
    date_days === nothing && return nothing
    clock = 0.0
    for key in _CLOCK_TIME_KEYS
        haskey(row, key) || continue
        parsed = _parse_clock_hours(row[key])
        if parsed !== nothing
            clock = parsed
            break
        end
    end
    return date_days * 24.0 + clock
end

function _clock_row_hours(row::Dict{String,String})
    for key in _CLOCK_TIME_KEYS
        haskey(row, key) || continue
        parsed = _parse_clock_hours(row[key])
        parsed === nothing || return parsed
    end
    return nothing
end

function _annotate_elapsed_times!(rows::Vector{Dict{String,String}})
    isempty(rows) && return rows
    numeric = [_numeric_row_time(row) for row in rows]
    all(x -> x !== nothing && isfinite(x), numeric) && return rows

    absolute = [_absolute_row_hours(row) for row in rows]
    if all(x -> x !== nothing && isfinite(x), absolute)
        origin = minimum(Float64[x for x in absolute])
        for (row, value) in zip(rows, absolute)
            row[_INTERNAL_TIME_KEY] = string(Float64(value) - origin)
        end
        return rows
    end

    clocks = [_clock_row_hours(row) for row in rows]
    if all(x -> x !== nothing && isfinite(x), clocks)
        values = Float64[]
        offset = 0.0
        prev = Float64(clocks[1])
        for value in clocks
            current = Float64(value)
            if current + offset < prev - 1e-8
                offset += 24.0
            end
            push!(values, current + offset)
            prev = current + offset
        end
        origin = first(values)
        for (row, value) in zip(rows, values)
            row[_INTERNAL_TIME_KEY] = string(value - origin)
        end
    end
    return rows
end

function _censoring_from_row(row::Dict{String,String})::Symbol
    blq = haskey(row, "BLQ") ? _try_parse_float(row["BLQ"]) : 0.0
    isfinite(blq) && blq > 0 && return :left
    haskey(row, "CENS") || return :none
    raw = strip(row["CENS"])
    isempty(raw) && return :none
    up = uppercase(raw)
    up in ("0", "0.0", "FALSE", "N", "NO", "NONE", "NA", "NAN", ".") && return :none
    up in ("1", "1.0", "TRUE", "Y", "YES", "LEFT", "L", "BLQ", "BQL", "BELOW") && return :left
    up in ("-1", "-1.0", "2", "2.0", "RIGHT", "R", "ABOVE", "ULOQ", "ALQ") && return :right
    up in ("3", "3.0", "INTERVAL", "I", "BETWEEN") && return :interval
    code = _try_parse_float(raw)
    if isfinite(code)
        rounded = Int(round(code))
        abs(code - rounded) <= 1e-8 || error("Unsupported non-integer CENS value: $raw")
        rounded == 0 && return :none
        rounded == -1 && return :right
        rounded == 1 && return :left
        rounded == 2 && return :right
        rounded == 3 && return :interval
    end
    error("Unsupported censoring value: $raw")
end

"""Une ligne SANS colonne `MDV` DÉCLARE-t-elle explicitement porter une observation ?

POURQUOI CETTE QUESTION EXISTE. `18bb2280` (2026-09-08) a posé une règle juste : MDV absente, on la
DÉDUIT de EVID, sinon une ligne de dose portant `DV = 0` devient une observation fantôme. Mesuré le
2026-10-18 sur les 55 fichiers des jeux de l'article : 186 lignes de woillard_2011 et 1 731 de
tobramycin sont exactement ce cas — des `DV` de remplissage sur des lignes de dose. La protection
vaut, et elle reste entière.

MAIS CETTE RÈGLE A CASSÉ UN CAS RÉEL, et la suite du noyau le disait depuis le 2026-09-08 sans que
personne ne la lance (`engines/saem_ude_julia/test/runtests.jl`, lignes 864-874 ; vert 455/455 au
commit parent `dda2c99c`, 447/5/3 à `18bb2280`). Le **format Monolix autorise une même ligne à
porter une dose ET une mesure** : `P1;12;100;1,3;0;.;1;2` est une dose de 100 et une observation de
1,3 dont `CENSORING = 0` déclare qu'elle n'est pas censurée. Rabattre cette ligne sur « dose
seule » PERD une observation réelle.

LA RÈGLE QUI CONCILIE LES DEUX (spécification arrêtée par le couloir O le 2026-10-18) : sans `MDV`,
une ligne de dose est une observation **seulement si** son champ d'observation porte un nombre fini
ET qu'une colonne de censure (`CENS` ou `BLQ`, après normalisation des alias Monolix) en déclare
EXPLICITEMENT le statut pour cette ligne. Un `DV = 0` sans colonne de censure reste une dose : la
déclaration de censure est ce qui distingue une mesure d'un remplissage, et c'est une DONNÉE du
fichier, non une heuristique sur la valeur.

⚠️ Une valeur de censure à `0` SUFFIT, et c'est voulu : `0` ne veut pas dire « pas de censure
déclarée », il veut dire « cette observation n'est pas censurée » — ce qui est une déclaration."""
function _declares_observation(row::Dict{String,String})::Bool
    haskey(row, "DV") || return false
    v = strip(row["DV"])
    (isempty(v) || v == "." || uppercase(v) in ("NA", "NAN")) && return false
    isfinite(_try_parse_float(v)) || return false
    for c in ("CENS", "BLQ")
        haskey(row, c) || continue
        d = strip(row[c])
        (isempty(d) || d == ".") && continue
        return true
    end
    return false
end

function _valid_censoring_bounds(censoring::Symbol, loq::Float64, uloq::Float64)::Bool
    if censoring === :left
        return isfinite(loq) && loq > 0.0
    elseif censoring === :right
        return isfinite(uloq) && uloq > 0.0
    elseif censoring === :interval
        return isfinite(loq) && isfinite(uloq) && 0.0 <= loq < uloq
    elseif censoring === :none
        return true
    end
    return false
end

function _parse_float_default(row::Dict{String,String}, key::AbstractString, default::Float64)
    haskey(row, key) || return default
    value = _parse_float(row[key])
    return isfinite(value) ? value : default
end

function _parse_int_default(row::Dict{String,String}, key::AbstractString, default::Int)
    value = _parse_float_default(row, key, NaN)
    return isfinite(value) ? Int(round(value)) : default
end

function _unquote_csv_token(x::AbstractString)
    s = strip(x)
    if length(s) >= 2 && first(s) == '"' && last(s) == '"'
        return replace(s[2:end-1], "\"\"" => "\"")
    end
    return s
end

function _split_csv_line(line::AbstractString, delimiter::Char=',')
    values = String[]
    buf = IOBuffer()
    in_quotes = false
    i = firstindex(line)
    while i <= lastindex(line)
        ch = line[i]
        if ch == '"'
            ni = nextind(line, i)
            if in_quotes && ni <= lastindex(line) && line[ni] == '"'
                print(buf, '"')
                i = nextind(line, ni)
                continue
            end
            in_quotes = !in_quotes
        elseif ch == delimiter && !in_quotes
            push!(values, strip(String(take!(buf))))
        else
            print(buf, ch)
        end
        i = nextind(line, i)
    end
    push!(values, strip(String(take!(buf))))
    return values
end

function _count_unquoted_delimiter(line::AbstractString, delimiter::Char)
    n = 0
    in_quotes = false
    i = firstindex(line)
    while i <= lastindex(line)
        ch = line[i]
        if ch == '"'
            ni = nextind(line, i)
            if in_quotes && ni <= lastindex(line) && line[ni] == '"'
                i = nextind(line, ni)
                continue
            end
            in_quotes = !in_quotes
        elseif ch == delimiter && !in_quotes
            n += 1
        end
        i = nextind(line, i)
    end
    return n
end

function _detect_csv_delimiter(line::AbstractString)
    candidates = [',', ';', '\t']
    counts = [_count_unquoted_delimiter(line, c) for c in candidates]
    idx = argmax(counts)
    counts[idx] > 0 || return ','
    return candidates[idx]
end

function _canonical_column_name(name::AbstractString)
    compact = replace(uppercase(strip(name)), r"[\s_\-/\.]" => "")
    aliases = Dict(
        "ID" => "ID",
        "SUBJ" => "ID",
        "SUBJECT" => "ID",
        "SUBJECTID" => "ID",
        "TIME" => "TIME",
        "T" => "TIME",
        "CLOCK" => "CLOCKTIME",
        "CLOCKTIME" => "CLOCKTIME",
        "NOMTIME" => "NOMTIME",
        "NOMINALTIME" => "NOMTIME",
        "NTIME" => "NTIME",
        "ELAPSED" => "ELAPSED",
        "ELAPSEDTIME" => "ELAPSED",
        "TAD" => "TAD",
        "TADTIME" => "TAD",
        "TIMEAFTERDOSE" => "TIMEAFTERDOSE",
        "TIMEAFTERLASTDOSE" => "TIMEAFTERDOSE",
        "DATETIME" => "DATETIME",
        "DATETIMEUTC" => "DATETIMEUTC",
        "DATEANDTIME" => "DATETIME",
        "DATE" => "DATE",
        "DAT" => "DAT",
        "DAT1" => "DAT1",
        "DATE1" => "DATE1",
        "EVID" => "EVID",
        "EVENT" => "EVID",
        "EVENTID" => "EVID",
        "AMT" => "AMT",
        "AMOUNT" => "AMT",
        "DOSE" => "AMT",
        "DV" => "DV",
        "Y" => "DV",
        "OBS" => "DV",
        "OBSERVATION" => "DV",
        "RESPONSE" => "DV",
        "CONC" => "DV",
        "CONCENTRATION" => "DV",
        "CMT" => "CMT",
        "COMP" => "CMT",
        "COMPARTMENT" => "CMT",
        "ADMID" => "CMT",
        "ADMINISTRATIONID" => "CMT",
        "DVID" => "DVID",
        "DVTYPE" => "DVID",
        "YTYPE" => "DVID",
        "OBSID" => "DVID",
        "OBSERVATIONID" => "DVID",
        "MDV" => "MDV",
        "RATE" => "RATE",
        "II" => "II",
        "ADDL" => "ADDL",
        "SS" => "SS",
        "DUR" => "DUR",
        "DURATION" => "DURATION",
        "TINF" => "TINF",
        "CENS" => "CENS",
        "CENSOR" => "CENS",
        "CENSORING" => "CENS",
        "CENSORED" => "CENS",
        "BLQ" => "BLQ",
        "BQL" => "BLQ",
        "BLOQ" => "BLQ",
        "BLLOQ" => "BLQ",
        "BELOWLOQ" => "BLQ",
        "BELOWLLOQ" => "BLQ",
        "LLOQ" => "LLOQ",
        "LOWERLOQ" => "LLOQ",
        "LOQ" => "LOQ",
        "ULOQ" => "ULOQ",
        "UPPERLOQ" => "ULOQ",
        "UQL" => "ULOQ",
        "LIMIT" => "LIMIT",
        "IGNORE" => "IGNORE",
        "IGNORED" => "IGNORE",
        "EXCLUDE" => "IGNORE",
        "EXCLUDED" => "IGNORE",
        "DROP" => "DROP",
        "SKIP" => "DROP",
    )
    return get(aliases, compact, strip(name))
end

function _column_aliases(name::AbstractString)
    raw = strip(name)
    return unique([raw, uppercase(raw), lowercase(raw), _canonical_column_name(raw)])
end

function _read_csv_rows(path::AbstractString)
    lines = [line for line in readlines(path) if !startswith(strip(line), "#") && !isempty(strip(line))]
    isempty(lines) && return Vector{Dict{String,String}}()
    delimiter = _detect_csv_delimiter(strip(first(lines)))
    header = [_column_aliases(_unquote_csv_token(h)) for h in _split_csv_line(strip(first(lines)), delimiter)]
    out = Dict{String,String}[]
    for line in lines[2:end]
        vals = _split_csv_line(strip(line), delimiter)
        row = Dict{String,String}()
        for (i, aliases) in enumerate(header)
            value = i <= length(vals) ? _unquote_csv_token(vals[i]) : ""
            for h in aliases
                isempty(h) || (row[h] = value)
            end
        end
        push!(out, row)
    end
    return out
end

function _linear_ude_flux(theta, names, _u, _t, _v, c)
    a = theta[findfirst(==("ALPHA_UDE"), names)]
    k = theta[findfirst(==("K_UDE"), names)]
    return max(a, 0.0) * k * c
end

function _resolve_ude(ude)
    if ude === nothing || ude === :none
        return nothing
    elseif ude === :linear_residual
        return UDEFlux(:linear_residual, ["ALPHA_UDE", "K_UDE"], _linear_ude_flux)
    elseif ude isa UDEFlux
        return ude
    end
    error("Unsupported UDE: $ude")
end

function _ude_elimination(ude::Union{Nothing,UDEFlux}, theta, names, u, t, v, c)
    ude === nothing && return 0.0
    value = ude.flux(theta, names, u, t, v, c)
    return isfinite(value) ? value : 1e30
end

# ── LE CACHE D'INDICES DE PARAMÈTRE ──────────────────────────────────────────────────────────────
# ⚠️ POURQUOI IL N'ÉTAIT PAS LÀ, alors que le commentaire du modèle le promettait. « Indices figés à
# la CONSTRUCTION : les recalculer dans le second membre coûterait une recherche par nom à chaque
# évaluation de l'EDO » — vrai des indices d'ÉTAT (central, periph, nt), qui le sont ; jamais vrai
# des indices de PARAMÈTRE, parce que `names` arrive en ARGUMENT du second membre et n'est donc pas
# connu à la construction. La fermeture générique faisait SIX recherches par nom par évaluation pour
# 2cmt_transit_mm (V, KTR, Vmax, Km, Q, VP), soit une vingtaine de comparaisons de chaînes sur un
# vecteur de six noms. Mesuré au profileur sur un ajustement complet (job 1699939, yaga-8, 1 fil) :
# la fermeture pèse ~23 % des échantillons et `_mm_elimination` ~9 %.
#
# PORTÉE : la fermeture GÉNÉRIQUE seule, celle que l'ajustement mesuré exécute. Les DOUZE fermetures
# écrites à la main (l. ~1700-1900) gardent leurs recherches par nom — 69 dans le fichier en tout.
# Ce prototype ne prétend pas les couvrir, et un chiffre pris sur une structure qui passe par elles
# ne vaut pas ce qui est mesuré ici.
#
# `names` est le MÊME objet pendant tout un ajustement : on résout une fois et on garde, par
# IDENTITÉ (`===`) et non par contenu — comparer le contenu rendrait la recherche qu'on retire.
# Le champ est `@atomic` parce que la fermeture est PARTAGÉE par les fils du balayage MH : tous
# calculent la même valeur, mais un champ ordinaire autoriserait une lecture déchirée. Le type est
# concret et sans `Union` (un `Union{Nothing,…}` n'est pas assignable atomiquement), d'où la
# sentinelle, dont le `names` vide ne peut être IDENTIQUE à aucun vecteur de noms réel.
const _IdxPK = NamedTuple{(:names, :v, :abs, :e1, :e2, :q, :vp),
                          Tuple{Vector{String},Int,Int,Int,Int,Vector{Int},Vector{Int}}}
const _IDX_SENTINELLE = _IdxPK((String[], 0, 0, 0, 0, Int[], Int[]))

mutable struct _ParamIdx
    @atomic slot::_IdxPK
end
_ParamIdx() = _ParamIdx(_IDX_SENTINELLE)

function _resoudre_indices!(cache::_ParamIdx, names, is_fo::Bool, is_tr::Bool, is_mm::Bool,
                            q_names::Vector{String}, vp_names::Vector{String})::_IdxPK
    s = @atomic cache.slot
    s.names === names && return s
    trouver(n) = (k = findfirst(==(n), names); k === nothing ? 0 : k)
    if is_mm
        e1 = trouver("Vmax"); e2 = trouver("Km")
        # Le MÊME refus que `_mm_elimination`, déplacé ici : prononcé une fois par ajustement au
        # lieu d'une fois par évaluation, et il dit la même chose.
        (e1 == 0 || e2 == 0) && error("Michaelis-Menten models require Vmax and Km parameters")
    else
        e1 = trouver("CL"); e2 = 0
    end
    nouveau = _IdxPK((names, trouver("V"),
                      is_fo ? trouver("KA") : is_tr ? trouver("KTR") : 0, e1, e2,
                      Int[trouver(n) for n in q_names], Int[trouver(n) for n in vp_names]))
    @atomic cache.slot = nouveau
    return nouveau
end

"Michaelis-Menten sur des indices DÉJÀ résolus. Arithmétique identique à `_mm_elimination`."
function _mm_elimination_idx(theta, ivmax::Int, ikm::Int, c)
    vmax = max(theta[ivmax], 0.0)
    km = max(theta[ikm], SMALL)
    return vmax * max(c, 0.0) / max(km + max(c, 0.0), SMALL)
end

function _mm_elimination(theta, names, c)
    vmax_idx = findfirst(==("Vmax"), names)
    km_idx = findfirst(==("Km"), names)
    (vmax_idx === nothing || km_idx === nothing) &&
        error("Michaelis-Menten models require Vmax and Km parameters")
    vmax = max(theta[vmax_idx], 0.0)
    km = max(theta[km_idx], SMALL)
    return vmax * max(c, 0.0) / max(km + max(c, 0.0), SMALL)
end

# ── LE MODÈLE PK COMME COMPOSITION D'AXES ────────────────────────────────────────────────────
#
# `builtin_model` énumère treize branches écrites à la main pour dix-huit structures, toutes à un ou
# deux compartiments. Chaque compartiment supplémentaire y coûterait une vingtaine de branches, et
# chacune serait une occasion de diverger sur un détail : l'ordre des paramètres, l'indice du
# compartiment observé, un signe dans un flux.
#
# Ici le modèle est ENGENDRÉ depuis ses axes. Trois compartiments, quatre compartiments, ou demain
# un bloc PD deviennent un ARGUMENT et non des branches nouvelles. Michaelis-Menten sur bolus aussi,
# qu'aucune des dix-huit structures n'offrait.
#
# ⚠️ Le risque est exactement l'inverse de l'intérêt : diverger silencieusement de l'ancien
# constructeur et se retrouver avec DEUX moteurs dans un même KB. `test/model_composition.jl`
# verrouille les trois façons de diverger — noms de paramètres ET LEUR ORDRE, disposition des états,
# et le second membre lui-même évalué sur des tirages au hasard.
Base.@kwdef struct PKAxes
    absorption::Symbol = :fo          # :bolus :infusion :fo :zero :transit
    n_cmt::Int = 1
    elimination::Symbol = :linear     # :linear :mm
    lag::Bool = false
    modelled_duration::Bool = false
    transit_n::Int = n_transit()
end

"Noms des paramètres de DISTRIBUTION. Deux compartiments gardent l'écriture historique `Q, V, VP` ;
au-delà, tout est indicé."
_dist_param_names(n::Int) = n == 1 ? ["V"] : n == 2 ? ["Q", "V", "VP"] :
    vcat(["Q$(i)" for i in 2:n], ["V"], ["VP$(i)" for i in 2:n])

"Nombre d'états d'ABSORPTION : un pour l'ordre 1, la chaîne entière pour un transit, zéro sinon."
_abs_states(a::PKAxes) = a.absorption === :fo ? 1 :
                         a.absorption === :transit ? a.transit_n : 0

"""Construit un `NLMEModel` à partir de ses axes. `name` sert d'étiquette et n'entre dans AUCUNE
décision — c'est précisément ce qui distingue ce constructeur de `builtin_model`.

Convention d'ordre des paramètres, à ne jamais changer : `[absorption][élimination][distribution][dose][UDE]`.
Disposition des états : `[états d'absorption…][central, périphérique 2 … N]`, la dose entrant en 1."""
function compose_pk_model(ax::PKAxes; name::AbstractString="", ude=:none)
    ax.n_cmt >= 1 || error("compose_pk_model : n_cmt doit valoir au moins 1 (reçu $(ax.n_cmt))")
    ax.absorption in (:bolus, :infusion, :fo, :zero, :transit) ||
        error("compose_pk_model : absorption inconnue $(ax.absorption)")
    ax.elimination in (:linear, :mm) ||
        error("compose_pk_model : élimination inconnue $(ax.elimination)")

    ude_flux = _resolve_ude(ude)
    extra = ude_flux === nothing ? String[] : ude_flux.param_names

    abs_p  = ax.absorption === :fo ? ["KA"] : ax.absorption === :transit ? ["KTR"] : String[]
    elim_p = ax.elimination === :linear ? ["CL"] : ["Vmax", "Km"]
    dist_p = _dist_param_names(ax.n_cmt)
    dose_p = vcat(ax.lag ? ["TLAG"] : String[], ax.modelled_duration ? ["DUR"] : String[])
    params = vcat(abs_p, elim_p, dist_p, dose_p, extra)

    na       = _abs_states(ax)
    central  = na + 1
    n_states = na + ax.n_cmt
    # Indices figés à la CONSTRUCTION : les recalculer dans le second membre coûterait une recherche
    # par nom à chaque évaluation de l'EDO, c'est-à-dire des milliards de fois.
    periph   = [central + i - 1 for i in 2:ax.n_cmt]
    nt       = ax.transit_n
    is_fo    = ax.absorption === :fo
    is_tr    = ax.absorption === :transit
    is_mm    = ax.elimination === :mm
    n_cmt    = ax.n_cmt
    q_names  = n_cmt == 1 ? String[] : n_cmt == 2 ? ["Q"]  : ["Q$(i)"  for i in 2:n_cmt]
    vp_names = n_cmt == 1 ? String[] : n_cmt == 2 ? ["VP"] : ["VP$(i)" for i in 2:n_cmt]

    cache_idx = _ParamIdx()

    rhs! = function (du, u, theta, names, t)
        ix = _resoudre_indices!(cache_idx, names, is_fo, is_tr, is_mm, q_names, vp_names)
        v = theta[ix.v]
        c = max(u[central] / max(v, SMALL), 0.0)

        # ── absorption ────────────────────────────────────────────────────────────────────────
        entree = 0.0
        if is_fo
            ka = theta[ix.abs]
            du[1] = -ka * u[1]
            entree = ka * u[1]
        elseif is_tr
            ktr = theta[ix.abs]
            du[1] = -ktr * u[1]
            @inbounds for j in 2:nt
                du[j] = ktr * u[j-1] - ktr * u[j]
            end
            entree = ktr * u[nt]
        end

        # ── élimination ───────────────────────────────────────────────────────────────────────
        elim = is_mm ? _mm_elimination_idx(theta, ix.e1, ix.e2, c) : theta[ix.e1] * c
        ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)

        # ── distribution : un échange par compartiment périphérique ───────────────────────────
        echanges = 0.0
        @inbounds for i in eachindex(periph)
            q  = theta[ix.q[i]]
            vp = theta[ix.vp[i]]
            cp = max(u[periph[i]] / max(vp, SMALL), 0.0)
            flux = q * c - q * cp
            du[periph[i]] = flux
            echanges += flux
        end

        du[central] = entree - elim - ude_elim - echanges
        return nothing
    end

    etiquette = isempty(name) ? "pk_$(ax.absorption)_$(ax.n_cmt)cmt_$(ax.elimination)" *
                                (ax.lag ? "_lag" : "") * (ax.modelled_duration ? "_dur" : "") :
                                String(name)
    return NLMEModel(etiquette, params, fill(:log, length(params)), n_states, 1, central,
                     rhs!, ude_flux)
end

# ── LA GRAMMAIRE DES NOMS DE STRUCTURE ───────────────────────────────────────────────────────
# Un nom de structure est une COORDONNÉE sur les axes, pas une étiquette arbitraire. Tant que la
# correspondance nom → modèle était une table tapée à la main, elle pouvait dire autre chose que le
# nom : c'est ainsi que le KB a perdu huit structures lag/zéro sans que rien ne le signale.
# En l'engendrant, `3cmt_oral_Ffix` existe du seul fait que trois compartiments existent.
#
#   <n>cmt_<absorption>[_lag][_mm][_Ffix]
#   absorption ∈ oral|fo (ordre 1) · lag (ordre 1 + latence) · iv (bolus) · inf (perfusion)
#                zero (ordre 0, durée estimée) · transit (chaîne de transit)
#
# `_Ffix` (biodisponibilité fixée à 1) ne change pas la structure, seulement les paramètres estimés :
# il est porté par le masque d'estimation, pas par les axes.
#
# ⚠️ `inf` ≠ `zero`, ET LA DIFFÉRENCE N'EST PAS DANS L'ÉQUATION. Une perfusion IV a une durée DONNÉE
# par le protocole (`RATE`/`TINF`) ; une absorption d'ordre zéro a une durée à ESTIMER (`DUR`).
# Déclarer `inf` avec une durée modélisée en ferait le modèle identique à `zero` — et un treillis où
# deux noms désignent le même modèle rend la métrique « structure exacte » indéfinie : le candidat
# juste peut perdre contre sa propre copie.
const _ABS_JETONS = Dict{String,Tuple{Symbol,Bool,Bool}}(   # jeton => (absorption, lag, durée estimée)
    "oral"    => (:fo,       false, false),
    "fo"      => (:fo,       false, false),
    "lag"     => (:fo,       true,  false),
    "iv"      => (:bolus,    false, false),
    "bolus"   => (:bolus,    false, false),
    "inf"     => (:infusion, false, false),
    "zero"    => (:zero,     false, true),
    "transit" => (:transit,  false, false),
)

"""
    application_em(model, subjects, raw0, betas0, omega0, sigma_add, sigma_prop; …)

L'APPLICATION EM, APPLIQUÉE UNE FOIS À UN POINT DÉCLARÉ. Rend le déplacement `M(E(θ)) − θ`.

À QUOI ELLE RÉPOND. Un point qui maximise la vraisemblance est un POINT FIXE de l'application EM :
l'espérance conditionnelle des statistiques suffisantes, suivie d'un pas M complet, le rend
inchangé. Si un point déclaré se DÉPLACE au-delà de l'erreur de Monte-Carlo, alors ou il n'est pas
le maximum, ou le pas M ne maximise pas ce qu'il prétend. C'est le seul test qui sépare « nos
graines convergent mal » de « notre pas M converge vers autre chose », et il ne demande AUCUN
réajustement : une chaîne et un pas.

CE QU'ELLE FAIT, dans l'ordre :
  1. part des MODES conditionnels (`_marginal_objective`) — le meilleur départ disponible, qui
     raccourcit le burn-in de chaîne sans biaiser la cible ;
  2. fait tourner la chaîne de Metropolis `n_burnin_chaine` fois SANS rien accumuler ;
  3. accumule `S1 = E[η]` et `S2 = E[ηη']` sur `n_tirages` balayages ;
  4. applique le pas M EXACT du moteur — `_mstep_effets_fixes!` puis le Ω des résidus recentrés —
     à γ = 1, c'est-à-dire l'application EM et non un pas d'approximation stochastique ;
  5. rend l'avant, l'après, et le déplacement par paramètre.

⚠️ γ = 1 EST LE POINT, et ce n'est pas un réglage. Avec γ < 1 on mesurerait un pas d'approximation
stochastique, dont le déplacement est petit PAR CONSTRUCTION — ce qui est exactement l'erreur que ce
pilier a faite le 2026-10-11 en lisant la règle d'arrêt comme un point fixe. L'application EM se
mesure à γ = 1 ou ne se mesure pas.

⚠️ ET LE RECUIT SUR Ω EST DÉSACTIVÉ ICI. Dans la boucle, il interdit à ω de décroître trop vite
pendant le burn-in ; appliqué à un pas unique il BORNERAIT le déplacement qu'on cherche à mesurer,
et un déplacement borné par un garde-fou ne dit plus rien du pas M.

⚠️ CE QU'ELLE NE MESURE PAS SEULE : son propre bruit. `S1` et `S2` sont des moyennes de Monte-Carlo,
donc le déplacement en porte l'erreur. Un déplacement ne veut rien dire sans elle — l'appelant doit
répéter avec des graines de chaîne différentes et comparer le déplacement à sa dispersion. Le
pilote `scripts/pillar_b/application_em.jl` le fait ; la fonction, elle, rend UN tirage et le dit.
"""
# ── LE PAS E DE L'APPLICATION EM, DÉCOUPABLE PAR SUJET ───────────────────────────────────────────
# MESURÉ le 2026-10-13 : le coût d'une itération de chaîne sur Woillard MONTE sans plafonner — ~2 min
# à l'itération 6, 8,2 à la 15, jusqu'à 32,9 à la 21 — soit ~53 h pour les 160 itérations du budget.
# Six jobs ont expiré avant d'en rendre un seul. À θ FIXÉ, l'étape E est indépendante entre sujets :
# on la découpe donc par PROCESSUS (les fils sont exclus — interblocage de saemude sous
# `Threads.@threads`, documenté le 26/07).
#
# CE QUI REND LE DÉCOUPAGE EXACT ET NON APPROCHÉ, et c'est la raison d'exposer ces trois fonctions
# plutôt que d'en écrire une seconde version ailleurs :
#   · `S1` et `S2` sont indexés PAR SUJET et divisés par un `n_ok` commun, donc les tranches se
#     CONCATÈNENT ;
#   · l'adaptation de `prop_sd` est confinée au rodage et ne dépend que de compteurs SOMMABLES mis
#     en commun tous les 10 pas, donc un coordinateur les somme et applique LA MÊME règle ;
#   · le générateur de chaque sujet est dérivé de (graine, index GLOBAL du sujet, itération) et
#     JAMAIS du processus ni de la tranche, donc le résultat ne dépend ni de K ni de la répartition.
#     Sans cette dernière condition, « bit pour bit » resterait « à l'aléa près » et le tourniquet
#     changerait la mesure au lieu de la durée (condition du couloir O, 13/10).
# `application_em` ci-dessous est l'orchestrateur à K = 1 : il n'existe donc QU'UNE implémentation,
# et le chemin scindé partage tout son code avec elle.

# La borne de la boîte sur η, et le seuil au-delà duquel une log-postérieure est tenue pour NON
# ÉVALUABLE. La sentinelle du moteur vaut -1e30 ; on compare à -1e29 pour ne pas dépendre d'une
# égalité exacte entre flottants.
const _ETA_BORNE = 5.0
const _EM_SENTINELLE = -1e29

# ── RÈGLE a′ : LES DÉPARTS DE LA RECHERCHE DU MODE CONDITIONNEL ──────────────────────────────────
# Au-dessus de ce gradient, le mode n'est pas tenu pour trouvé et des départs SUPPLÉMENTAIRES sont
# tirés. Le seuil est 1e-4 et non 1e-6 : le gradient est une différence CENTRÉE de pas h = 1e-3,
# dont l'erreur propre est d'ordre h² ≈ 1e-6, donc 1e-6 est quasi inatteignable par construction et
# ferait tirer des départs sur TOUS les sujets. 1e-4 est le seuil que `export_ebe.jl` emploie déjà
# pour dire « mode utilisable », et sur la base de `chaine_B4` il laisse 5 sujets sur 99 au-dessus.
_mode_seuil_grad() = something(tryparse(Float64, get(ENV, "PKDT_B_MODE_SEUIL_GRAD", "")), 1e-4)
_mode_departs_sup() = something(tryparse(Int, get(ENV, "PKDT_B_MODE_DEPARTS_SUP", "")), 2)
const _MODE_GRAINE = 20261024

"""Graine du générateur d'un sujet pour une itération. Le mélange est ARITHMÉTIQUE et non `hash`,
dont la valeur n'est pas garantie stable entre versions de Julia — une graine qui changerait avec la
version rendrait un run irreproductible sans que rien ne le dise."""
function _graine_sujet(seed::Integer, idx_global::Integer, iteration::Integer)
    # ⚠️ Le mélange linéaire ne suffit PAS : semer MersenneTwister avec des entiers voisins est un
    # piège connu, et deux sujets consécutifs auraient reçu des graines distantes de 7 919 sur 2^31.
    # On brasse donc les bits par une multiplication de Knuth avant de tronquer, pour que des
    # entrées voisines donnent des graines ÉLOIGNÉES.
    x = UInt64(Int64(seed) * 1_000_003 + Int64(idx_global) * 7_919 + Int64(iteration) * 104_729 + 1)
    x = (x * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x ⊻= x >> 29
    return UInt32(x & 0xFFFFFFFF)
end

"""Un balayage de Metropolis-Hastings sur une TRANCHE de sujets, à `prop_sd` fixé.

`idx_globaux[i]` est l'index du sujet `i` de la tranche dans la liste COMPLÈTE : c'est lui qui entre
dans la graine, pas la position dans la tranche. Renvoie `(n_acc, n_prop)` — des sommes, donc
indépendantes de l'ordre. L'ordre des boucles est sujet à l'extérieur, balayage à l'intérieur,
l'inverse de la boucle d'origine : c'est équivalent puisque les sujets ne partagent AUCUN état à
`prop_sd` fixé, et c'est ce qui permet au générateur d'être par sujet."""
function _em_balayage!(eta::AbstractMatrix{Float64}, subjects, idx_globaux,
                       model, raw0, betas0, covariate_effects, cov_idx, omega_matrix, iiv,
                       sigma_add, sigma_prop, dt_max, residual_error,
                       prop_sd::Vector{Float64}, mh_per_iter::Int, seed::Integer,
                       iteration::Integer;
                       rngs::Union{Nothing,Vector{MersenneTwister}}=nothing)
    np = length(prop_sd)
    n_acc = 0; n_prop = 0; n_bord = 0; n_sent_cand = 0; n_sent_ancien = 0
    for i in eachindex(subjects)
        # ⚠️ UN FLUX PAR SUJET POUR TOUT L'AJUSTEMENT, OU UNE GRAINE PAR ITÉRATION — ET LA
        # DIFFÉRENCE N'EST PAS COSMÉTIQUE. Semer à neuf à CHAQUE itération ne consomme que les
        # PREMIERS tirages d'un MersenneTwister, cent fois de suite. C'était sans conséquence pour
        # `application_em`, l'orchestrateur à K = 1, qui sème UNE fois par sujet et pour qui ce
        # chemin a été écrit ; ce l'est pour un ajustement de cent itérations.
        #
        # ⚠️ ET LE MÉCANISME DE CETTE CASSE N'EST PAS ÉTABLI. J'avais écrit ici que
        # l'initialisation d'état de MT19937, « son point faible connu », portait alors tout le
        # mélange de la chaîne. Mesuré à la demande du couloir O : cinq graines voisines donnent
        # cinq états DISTINCTS, et leurs premiers tirages ont pour moyenne +0,283 et pour
        # écart-type 0,762 — compatibles avec N(0,1). L'explication est donc RETIRÉE. Ce qui reste
        # est la mesure, et elle suffit à la décision : re-semer à chaque itération CASSE
        # l'estimateur (chiffres ci-dessous), et un flux par sujet ne le casse pas.
        #
        # MESURÉ le 2026-10-22 en routant `fit_saem` (100 itérations, 12 balayages) par ce même
        # appel : sur `init_omega_sigma` (1cmt_oral, 8 sujets, 50+50), σ_prop sortait à **0,2635**
        # d'un init et **0,00365** de l'autre pour une cible de 0,02121 — à la fois DIVERGENCE
        # (×12,4) et EFFONDREMENT (×5,8) —, et σ_add à **8,6e-9**, soit exactement l'effondrement
        # que ce témoin a été écrit pour attraper. L'estimateur était cassé, pas seulement décalé.
        #
        # `rngs` permet donc à l'appelant de fournir UN générateur par sujet, construit une fois et
        # avancé d'une itération à l'autre — c'est la pratique usuelle (les flux L'Ecuyer-CMRG de
        # `parallel` en R découpent le générateur en flux indépendants, ils ne le resèment pas).
        # Sans `rngs`, le comportement d'origine est conservé au bit : `application_em` ne bouge pas.
        rng_i = rngs === nothing ?
                MersenneTwister(_graine_sujet(seed, idx_globaux[i], iteration)) :
                rngs[idx_globaux[i]]
        # ── L'ÉTAT COURANT EST GARDÉ, PAS RECALCULÉ (levier (d), O, 2026-10-25) ─────────────────────────
        # Dans un balayage, θ (raw0, betas0), Ω et σ sont FIXES et η ne change qu'à l'acceptation : la
        # log-postérieure de l'état courant vaut donc exactement le `ln` du dernier candidat accepté, ou
        # le `lo` déjà calculé après un refus. La recalculer à chaque proposition coûtait UNE prédiction
        # complète de plus par proposition — 24 par sujet et par itération pour 12 propositions, au lieu
        # de 13 (profil, job 1700834 : le pas E pèse 58 % d'un MM × équilibre). Même valeur, mêmes
        # décisions, mêmes tirages : l'estimation est identique au bit. Le cache vit le temps du
        # balayage d'UN sujet — il repart vide à chaque appel, donc après chaque pas M — et se remplit
        # paresseusement, comme avant : une proposition hors boîte n'évalue toujours rien.
        lo_courant = nothing
        for _ in 1:mh_per_iter
            old = collect(@view eta[i, :])
            cand = old .+ prop_sd .* randn(rng_i, np)
            for p in 1:np
                iiv[p] || (cand[p] = 0.0)
            end
            n_prop += 1
            # ── (1) LE BORNAGE EST UN REFUS, PAS UN RABATTEMENT ──────────────────────────────────
            # ⚠️ Avant le 2026-10-13, le candidat ACCEPTÉ était rabattu par `clamp.(cand, -5, 5)` —
            # donc l'état retenu était un point dont la log-densité n'avait JAMAIS été évaluée dès
            # qu'une composante dépassait la borne, et rien ne garantissait qu'il fût évaluable.
            # C'était aussi une proposition NON SYMÉTRIQUE : l'équilibre détaillé tombait au bord, et
            # c'était une porte d'entrée vers des points non évaluables. Un Metropolis correct sur
            # une boîte REFUSE la sortie de boîte et compte la proposition. (Défaut relevé par le
            # couloir O.)
            if any(j -> abs(cand[j]) > _ETA_BORNE, 1:np)
                n_bord += 1
                continue
            end
            lo = lo_courant !== nothing ? lo_courant :
                 _subject_logpost(old, subjects[i], model, raw0, betas0, covariate_effects,
                                  cov_idx, omega_matrix, iiv, sigma_add, sigma_prop, dt_max,
                                  residual_error)
            ln = _subject_logpost(cand, subjects[i], model, raw0, betas0, covariate_effects,
                                  cov_idx, omega_matrix, iiv, sigma_add, sigma_prop, dt_max,
                                  residual_error)
            # ── (2) LA SENTINELLE EST UN FLOTTANT FINI, ET LE GARDE `isfinite` NE L'ATTRAPAIT PAS ─
            # ⚠️ `_subject_logpost` renvoie **-1e30** quand la prédiction n'est pas finie, et
            # `isfinite(-1e30) == true`. Donc, quand l'ancien ET le candidat étaient à la sentinelle,
            # `ln - lo` valait 0, `log(rand) < 0` était TOUJOURS vrai, et le pas était accepté
            # SYSTÉMATIQUEMENT : une marche aléatoire libre, sans rappel de la vraisemblance NI de
            # l'a priori. On traite donc la sentinelle explicitement, et les trois cas sont comptés
            # et rendus — un régime non évaluable qui ne se voit pas est un régime qu'on ne corrige
            # jamais.
            lo_ok = isfinite(lo) && lo > _EM_SENTINELLE
            ln_ok = isfinite(ln) && ln > _EM_SENTINELLE
            accepte = if !ln_ok
                n_sent_cand += 1
                false                       # candidat non évaluable → REFUS
            elseif !lo_ok
                n_sent_ancien += 1
                true                        # ancien non évaluable, candidat évaluable → on SORT
            else
                log(rand(rng_i)) < ln - lo
            end
            if accepte
                # Plus de rabattement : l'état stocké est EXACTEMENT celui qui a été évalué.
                eta[i, :] .= cand
                n_acc += 1
            end
            lo_courant = accepte ? ln : lo
        end
    end
    return (n_acc=n_acc, n_prop=n_prop, n_bord=n_bord,
            n_sent_cand=n_sent_cand, n_sent_ancien=n_sent_ancien)
end

"""La règle d'adaptation du pas de proposition, sur les compteurs du BLOC — la même pour
l'orchestrateur et pour le coordinateur du chemin scindé. Acceptation visée 0,15–0,45, facteurs 0,70
et 1,20, bornes 1e-4 et 1,25. Un paramètre sans IIV garde un pas nul."""
function _em_adapter!(prop_sd::Vector{Float64}, n_acc_bloc::Int, n_prop_bloc::Int, iiv)
    n_prop_bloc > 0 || return prop_sd
    taux = n_acc_bloc / n_prop_bloc
    if taux < 0.15
        prop_sd .*= 0.70
    elseif taux > 0.45
        prop_sd .*= 1.20
    end
    prop_sd .= clamp.(prop_sd, 1e-4, 1.25)
    for p in eachindex(prop_sd)
        iiv[p] || (prop_sd[p] = 0.0)
    end
    return prop_sd
end

function application_em(model::NLMEModel, subjects, raw0::Vector{Float64}, betas0::Vector{Float64},
                        omega0::Vector{Float64}, sigma_add::Float64, sigma_prop::Float64;
                        covariate_effects::Vector{CovariateEffect}=CovariateEffect[],
                        subject_covariates=Dict{String,Dict{String,Float64}}(),
                        iiv_mask::Union{Nothing,Vector{Bool}}=nothing,
                        residual_error::Symbol=:combined, dt_max::Float64=0.05,
                        n_burnin_chaine::Int=200, n_tirages::Int=2000, mh_per_iter::Int=12,
                        prop_sd_init::Float64=0.25, seed::Int=2026,
                        depart_modes::Bool=true)
    np = length(raw0)
    N = length(subjects)
    iiv = iiv_mask === nothing ? fill(true, np) : copy(iiv_mask)
    cov_idx = _covariate_indices(model, covariate_effects)
    Zcov, cov_cols = _design_covariables(subjects, covariate_effects, cov_idx, np)
    omega = [iiv[p] ? max(omega0[p], 1e-8) : 0.0 for p in 1:np]
    omega_matrix = Matrix(Diagonal(omega))
    # Plus de générateur unique ici : il est dérivé PAR SUJET et PAR ITÉRATION dans `_em_balayage!`,
    # ce qui rend le résultat indépendant de K et de la répartition. ⚠️ Cela CHANGE le flux aléatoire
    # par rapport aux runs d'avant le 13/10 : aucun n'avait abouti, donc rien n'est perdu, mais il
    # n'existe AUCUNE référence antérieure à laquelle comparer — la référence est le test d'identité
    # K = 1 contre K = 4.

    # 1. Le départ de chaîne. Les modes conditionnels sont le MEILLEUR départ disponible, mais ils
    #    ne sont QUE cela : la valeur de l'objectif est jetée et le rodage réécrit `eta`. Le critère
    #    EM ne les mesure pas. Et ils coûtent : mesuré le 2026-10-13 sur woillard_2011 (186 sujets,
    #    2cmt_transit_Ffix, plafond de Newton 4), la recherche va de 8,4 s à 123,1 s PAR SUJET — un
    #    facteur 15 sans rapport avec la portée du sujet, parce que la majorité des sujets épuisent
    #    le plafond de Newton (mesuré en F2 : jusqu'à 153/184 non convergés sous 50 pas). Soit 3 à
    #    5 h pour un seul départ, ce qui a fait expirer SEPT jobs avant de rendre un déplacement.
    #    `depart_modes=false` part donc de η=0 et paye le rodage à la place. Ce n'est JAMAIS un
    #    départ silencieux : le choix est imprimé ici et rendu dans le résultat (`depart`), parce
    #    qu'un déplacement M(E(θ)) mesuré depuis η=0 avec un rodage trop court n'est pas le même
    #    objet qu'un déplacement mesuré depuis les modes. La dispersion entre graines de chaîne est
    #    ce qui dit si le départ a été oublié.
    _t_modes = time()
    local eta::Matrix{Float64}
    if depart_modes
        println("    [application_em] départ = MODES conditionnels sur ", length(subjects),
                " sujets (plafond de Newton ", _marginal_newton_max(), ") — phase SANS progression…")
        flush(stdout)
        _, eta = _marginal_objective(subjects, model, raw0, betas0, covariate_effects, cov_idx,
                                     zeros(N, np), omega_matrix, iiv, sigma_add, sigma_prop,
                                     dt_max, residual_error)
        println("    [application_em] modes trouvés en ", round((time() - _t_modes) / 60, digits=1),
                " min — la chaîne commence")
    else
        println("    [application_em] départ = η=0, DÉCLARÉ (recherche des modes sautée : 3 à 5 h ",
                "pour un départ que le rodage réécrit). Le rodage de ", n_burnin_chaine,
                " itérations × ", mh_per_iter, " pas MH doit l'oublier — c'est la dispersion ",
                "entre graines qui le dira.")
        eta = zeros(N, np)
    end
    _t_depart_cout = time() - _t_modes
    flush(stdout)
    eta = copy(eta)
    prop_sd = [iiv[p] ? prop_sd_init : 0.0 for p in 1:np]

    # 2-3. Chaîne, puis accumulation des DEUX moments.
    S1 = zeros(N, np); S2 = zeros(N, np, np)
    n_acc = 0; n_prop = 0; n_ok = 0
    # L'itération GLOBALE (1 … n_burnin + n_tirages) entre dans la graine de chaque sujet : c'est
    # elle, et non le bloc, qui donne sa granularité au flux — sans quoi les dix itérations d'un
    # bloc seraient identiques.
    _iter_glob = Ref(0)
    _idx_tous = collect(1:N)
    n_bord = 0; n_sent = 0
    balaie!() = begin
        _iter_glob[] += 1
        r = _em_balayage!(eta, subjects, _idx_tous, model, raw0, betas0, covariate_effects,
                          cov_idx, omega_matrix, iiv, sigma_add, sigma_prop, dt_max,
                          residual_error, prop_sd, mh_per_iter, seed, _iter_glob[])
        n_acc += r.n_acc; n_prop += r.n_prop
        n_bord += r.n_bord; n_sent += r.n_sent_cand + r.n_sent_ancien
    end
    # ── L'ADAPTATION DU PAS DE PROPOSITION, SANS QUOI LA CHAÎNE EST GELÉE ─────────────────────────
    # ⚠️ Mesuré le 2026-10-12 : avec `prop_sd` fixé à 0,25, le taux d'acceptation tombait à **0,004**
    # — quatre propositions acceptées sur mille. La chaîne ne bougeait donc PAS, et `E[η]` valait en
    # pratique son point de départ, l'EBE. L'application EM mesurée était `M(EBE)` et non `M(E[η])`.
    #
    # ⚠️ ET LES DEUX CONTRÔLES PASSAIENT QUAND MÊME. Le positif rendait un déplacement quasi nul, le
    # négatif ramenait 99 % d'une perturbation : exactement ce qu'on attendait, parce que `M(EBE)` et
    # `M(E[η])` se ressemblent quand les modes sont bons. **Les contrôles ne pouvaient pas détecter
    # l'instrument cassé** — seul le taux d'acceptation l'a dit. C'est la raison pour laquelle il est
    # rendu, et pour laquelle le pilote REFUSE en dehors d'une plage.
    #
    # L'adaptation est celle de la boucle du moteur (acceptation visée 0,15–0,45, facteurs 0,70 et
    # 1,20), appliquée pendant le burn-in de chaîne SEULEMENT : après, le pas doit rester fixe, sinon
    # la chaîne n'a plus de loi invariante et la moyenne ne converge vers rien.
    # ⚠️ PROGRESSION. Sans elle, `application_em` ne dit RIEN pendant toute la chaîne : mesuré le
    # 2026-10-12, six heures et quarante minutes de CPU sans une ligne, sur une limite de dix heures,
    # et donc aucun moyen de savoir si la graine allait aboutir ni de dimensionner le budget. Le
    # cadencement est en TEMPS et non en itérations : sur 186 sujets à l'équilibre un balayage coûte
    # ~1 min, sur 60 sujets analytiques ~0,02 s, et un pas en itérations serait muet dans un cas et
    # bavard dans l'autre.
    _t_dern = time(); _t0_ch = time()
    _pas_s = something(tryparse(Float64, get(ENV, "PKDT_B_EM_PROGRES_S", "")), 120.0)
    _progres(phase, k, total) = begin
        if time() - _t_dern >= _pas_s
            _t_dern = time()
            _frac = k / max(total, 1)
            _ecoule = (time() - _t0_ch) / 60
            _reste = _frac > 0 ? round(_ecoule * (1 - _frac) / _frac, digits=0) : NaN
            println("    [application_em] ", phase, " ", k, "/", total,
                    " (", round(100 * _frac, digits=0), " %) · ",
                    round(_ecoule, digits=1), " min écoulées · reste ~", _reste, " min")
            flush(stdout)
        end
    end
    # ── LA TRAJECTOIRE DU PAS DE PROPOSITION EST IMPRIMÉE, parce que son absence a coûté six runs ──
    # MESURÉ le 2026-10-13 : six tâches EM arrêtées à l'itération ~20 pour un coût par itération qui
    # montait de 2 à 32,9 min, et AUCUN moyen de savoir si `prop_sd` avait enflé — l'adaptation
    # n'imprimait rien. Diagnostiquer la cause a demandé trois jobs de mesure séparés là où une ligne
    # par fenêtre aurait répondu. C'est la leçon du vidage de M2 du même matin, un cran plus loin :
    # ce qui n'est pas imprimé n'est pas diagnosticable.
    # ⚠️ Le taux lu par la règle est celui de la DERNIÈRE ITÉRATION, pas de la fenêtre de dix :
    # `n_acc_av` est remis à chaque tour de boucle. Sur 186 sujets × mh propositions c'est un
    # échantillon largement suffisant, donc ce n'est pas un défaut — mais la ligne le DIT, pour que
    # personne ne lise « taux de la fenêtre » là où il y a « taux d'une itération ».
    _t_fen = time()
    for b in 1:n_burnin_chaine
        n_acc_av, n_prop_av = n_acc, n_prop
        balaie!()
        _progres("burn-in de chaîne", b, n_burnin_chaine)
        if b % 10 == 0
            _taux = n_prop > n_prop_av ? (n_acc - n_acc_av) / (n_prop - n_prop_av) : NaN
            _av = copy(prop_sd)
            # LA MÊME règle que celle du coordinateur du chemin scindé — une seule implémentation.
            _em_adapter!(prop_sd, n_acc - n_acc_av, n_prop - n_prop_av, iiv)
            _geste = all(prop_sd .== _av) ? "inchangé" :
                     (maximum(prop_sd) > maximum(_av) ? "AGRANDI ×1,20" : "rétréci ×0,70")
            println("    [application_em] adaptation à l'itération ", b, "/", n_burnin_chaine,
                    " · taux de la dernière itération ", round(_taux, digits=4),
                    " (cible 0,15–0,45) · prop_sd max ", round(maximum(_av), digits=4), " → ",
                    round(maximum(prop_sd), digits=4), " (", _geste, ", plafond 1,25) · ",
                    round((time() - _t_fen) / 60, digits=1), " min pour ces 10 itérations")
            flush(stdout)
            _t_fen = time()
        end
    end
    # Le taux d'acceptation de l'ACCUMULATION seule : celui du burn-in melange les pas adaptes.
    n_acc_acc, n_prop_acc = n_acc, n_prop
    _t0_ch = time(); _t_dern = time()
    for _it in 1:n_tirages
        balaie!()
        _progres("accumulation", _it, n_tirages)
        n_ok += 1
        for i in 1:N
            for p in 1:np
                S1[i, p] += eta[i, p]
            end
            for p in 1:np, q in 1:np
                S2[i, p, q] += eta[i, p] * eta[i, q]
            end
        end
    end
    S1 ./= n_ok; S2 ./= n_ok

    # 4. LE PAS M EXACT DU MOTEUR, à γ = 1.
    raw = copy(raw0); betas = copy(betas0)
    ajuste, orphelins = _mstep_effets_fixes!(raw, betas, S1, Zcov, cov_cols, iiv;
                                             omega=omega_matrix, rendre_orphelins=true)
    s1 = copy(S1); s2 = copy(S2)
    @inbounds for i in 1:N
        old_s1 = collect(@view s1[i, :])
        fi = @view ajuste[i, :]
        for p in 1:np, q in 1:np
            s2[i, p, q] += fi[p] * fi[q] - fi[p] * old_s1[q] - old_s1[p] * fi[q]
        end
        for p in 1:np
            s1[i, p] -= fi[p]
        end
    end
    mu = [mean(@view s1[:, p]) for p in 1:np]
    omega_hat = [mean(@view s2[:, p, q]) - mu[p] * mu[q] for p in 1:np, q in 1:np]
    omega_new = [iiv[p] ? max(omega_hat[p, p], 1e-5) : 0.0 for p in 1:np]

    return (raw_avant=copy(raw0), raw_apres=copy(raw),
            prop_sd_finale=copy(prop_sd),
            acceptation_accumulation=(n_prop - n_prop_acc) > 0 ?
                (n_acc - n_acc_acc) / (n_prop - n_prop_acc) : NaN,
            theta_avant=_theta_from_raw(raw0, model), theta_apres=_theta_from_raw(raw, model),
            betas_avant=copy(betas0), betas_apres=copy(betas),
            omega_avant=copy(omega0), omega_apres=omega_new,
            deplacement_raw=raw .- raw0,
            deplacement_betas=isempty(betas0) ? Float64[] : betas .- betas0,
            deplacement_omega=omega_new .- omega0,
            acceptation=n_prop > 0 ? n_acc / n_prop : NaN,
            n_tirages=n_ok, n_burnin_chaine=n_burnin_chaine, mh_per_iter=mh_per_iter,
            orphelins=orphelins, param_names=copy(model.param_names), seed=seed,
            n_propositions_hors_boite=n_bord, n_propositions_non_evaluables=n_sent,
            depart=depart_modes ? "modes_conditionnels" : "eta_zero",
            depart_secondes=round(_t_depart_cout, digits=2))
end

"""
    _champ_moyen_z(h::AbstractVector{Float64}; rejeter_premier_lot::Bool=true)

La statistique de MOYENNES PAR LOTS du champ moyen de Robbins-Monro, et ce qu'elle dit.

À un POINT FIXE de la récursion stochastique, l'incrément BRUT `h = S_brut − s` est de moyenne
nulle : la statistique suffisante n'a plus de raison systématique de bouger. Tester « la moyenne de
h est-elle nulle ? » est donc un test de point fixe — et c'est le SEUL test de point fixe disponible
sans refaire l'ajustement.

⚠️ POURQUOI PAR LOTS, ET NON PAR UN z ORDINAIRE. Les `h_k` sont AUTOCORRÉLÉS, doublement : la chaîne
MCMC qui produit les η l'est, et la récursion elle-même porte son passé. Un `z = moyenne / (sd/√M)`
sur les M itérations traiterait M tirages dépendants comme M tirages indépendants et DIVISERAIT
l'erreur-type par un facteur trop grand — donc rejetterait le point fixe presque toujours. Les
moyennes par lots (Fishman, Glynn & Whitt) contournent l'autocorrélation sans la modéliser : des
lots assez longs ont des moyennes quasi indépendantes, et c'est sur ELLES qu'on fait le z.

⚠️ ET CE N'EST QU'UN DIAGNOSTIC. Il ne décide rien, ne gate rien, et n'entre dans aucun critère. Un
|z| grand dit « la récursion dérivait encore », ce qui est une information sur le run, pas un verdict
sur le modèle. L'invariant tient : le BIC décide, et aucun seuil n'est relaxé.

`rejeter_premier_lot` : le premier lot porte la transition du burn-in vers le lissage, où la dérive
est LÉGITIME, donc on l'écarte par défaut. Les deux variantes sont rendues parce que l'écart entre
elles mesure l'ampleur de cette transition.

⚠️ ET LE SENS DE CET ÉCART NE SE PRÉDIT PAS. J'avais écrit ici que garder le premier lot « biaise le
z vers le rejet ». Mesuré le 2026-10-11 sur dix sujets simulés : z passe de 1,336 à −0,465 sur V et
de −1,156 à −0,138 sur CL — garder le lot a RAPPROCHÉ le z de zéro dans les deux cas, l'inverse de
ce que j'annonçais. La dérive de transition peut être de n'importe quel signe et compenser la
moyenne des lots suivants. C'est précisément pourquoi les deux variantes sont publiées au lieu
qu'une règle décide : une intuition sur le sens d'un biais n'est pas une mesure.

⚠️ LES DEUX VARIANTES N'EXIGENT PAS LA MÊME QUANTITÉ DE DONNÉES, et cela se voit dans la sortie.
Écarter un lot demande d'en avoir cinq pour en garder quatre ; ne pas l'écarter n'en demande que
quatre. Sur un lissage court, `meanfield_z` vaut donc NaN avec `meanfield_batches = 0` pendant que
`meanfield_z_premier_lot_garde` porte un nombre. Ce n'est pas une incohérence : c'est le compte de
lots qui dit, pour la variante principale, que le lissage était trop court. Un consommateur lit
`meanfield_batches` avant le z — un z sans lots n'est pas un z.

Rend `(z, n_lots, taille_lot)` — et `(NaN, 0, 0)` quand il y a trop peu d'itérations pour que la
statistique veuille dire quelque chose, plutôt qu'un nombre qu'on lirait.
"""
function _champ_moyen_z(h::AbstractVector{Float64}; rejeter_premier_lot::Bool=true)
    v = [x for x in h if isfinite(x)]
    M = length(v)
    # B = √M est le choix usuel : les lots grandissent avec la série, donc leur dépendance
    # résiduelle décroît, et leur nombre croît assez pour que l'écart-type inter-lots ait un sens.
    B0 = floor(Int, sqrt(M))
    B0 >= 4 || return (NaN, 0, 0)          # moins de 4 lots : l'écart-type inter-lots ne veut rien dire
    m = div(M, B0)
    m >= 2 || return (NaN, 0, 0)
    lots = [mean(@view v[((b - 1) * m + 1):(b * m)]) for b in 1:B0]
    if rejeter_premier_lot
        length(lots) >= 5 || return (NaN, 0, 0)
        lots = lots[2:end]
    end
    B = length(lots)
    sd = std(lots)
    (isfinite(sd) && sd > 0) || return (NaN, B, m)
    return (mean(lots) / (sd / sqrt(B)), B, m)
end

"""Décompose un nom de structure AppJP en ses axes. Inverse de [`pk_name_from_axes`].

    pk_axes_from_name("2cmt_lag_mm_Ffix")  # PKAxes(:fo, 2, :mm, lag=true)

Lève sur un nom hors grammaire plutôt que de replier silencieusement sur une structure voisine — un
repli muet donnerait un ajustement plausible du MAUVAIS modèle, l'échec le plus coûteux qui soit
puisqu'il ne laisse aucune trace dans les diagnostics."""
function pk_axes_from_name(nom::AbstractString; transit_n::Int=n_transit())
    jetons = split(String(nom), '_')
    length(jetons) >= 2 || error("nom de structure hors grammaire : « $nom »")
    m = match(r"^(\d+)cmt$", jetons[1])
    m === nothing && error("nom de structure hors grammaire (préfixe `<n>cmt` attendu) : « $nom »")
    n_cmt = parse(Int, m.captures[1])

    reste = [j for j in jetons[2:end] if j != "Ffix"]
    isempty(reste) && error("nom de structure sans jeton d'absorption : « $nom »")

    # ── LE JETON `n<k>` : LA LONGUEUR DE CHAÎNE VOYAGE DANS LE NOM, DONC EN DONNÉE ───────────
    # `Bchaine` a besoin de comparer des chaînes de longueurs différentes dans un même run. La
    # longueur vivait UNIQUEMENT dans `PKDT_B_N_TRANSIT`, une variable d'environnement relue à
    # chaque résolution d'EDO (`pk_engine.jl:189, 406, 423`) : la faire varier entre candidats en
    # mutant cette variable aurait rendu le résultat dépendant de l'ORDRE D'EXÉCUTION, et le moteur
    # tourne à plusieurs fils. Une mesure qui dépend de l'ordre d'exécution ne s'écrit pas dans un
    # article (couloir O, 2026-10-11).
    #
    # Le champ `PKAxes.transit_n` existait déjà et `compose_pk_model` ne lit que lui (`:971`). Il ne
    # manquait qu'un moyen de le NOMMER : `2cmt_transit_Ffix_n5`. Un nom non répertorié tombe sur le
    # chemin de la grammaire (`_saemude_resolve_model`), donc aucun registre n'est à toucher.
    _jn = [j for j in reste if match(r"^n\d+$", j) !== nothing]
    reste = [j for j in reste if match(r"^n\d+$", j) === nothing]
    if !isempty(_jn)
        length(_jn) == 1 ||
            error("« $nom » : plusieurs jetons de longueur de chaîne ($(join(_jn, ", ")))")
        _k = parse(Int, _jn[1][2:end])
        (1 <= _k <= 12) ||
            error("« $nom » : longueur de chaîne $_k hors de [1, 12]")
        # ⚠️ SI LES DEUX SOURCES SE CONTREDISENT, ON LÈVE. Une précédence silencieuse — le nom
        # gagne, ou le mot-clé gagne — est exactement la classe de défaut qui a coûté la journée du
        # 2026-10-11 : un réglage accepté et ignoré. Ici l'appelant saura lequel il a voulu.
        if transit_n != n_transit() && transit_n != _k
            error("« $nom » déclare une chaîne de $_k mais `transit_n = $transit_n` est passé " *
                  "explicitement : les deux se contredisent. Ne fournir que l'un des deux.")
        end
        transit_n = _k
    end
    elim = "mm" in reste ? :mm : :linear
    reste = [j for j in reste if j != "mm"]
    # `lag` est un NIVEAU de l'axe absorption, pas un axe à part : seul, il vaut « ordre 1 avec
    # latence » (les dix-huit structures historiques l'écrivent ainsi) ; accolé à un autre jeton, il
    # le modifie — `zero_lag` est une absorption d'ordre zéro précédée d'une latence.
    lag_modif = length(reste) == 2 && "lag" in reste
    lag_modif && (reste = [j for j in reste if j != "lag"])
    length(reste) == 1 ||
        error("nom de structure ambigu, un seul jeton d'absorption attendu : « $nom » ($reste)")
    haskey(_ABS_JETONS, reste[1]) ||
        error("absorption inconnue « $(reste[1]) » dans « $nom » " *
              "(connues : $(join(sort(collect(keys(_ABS_JETONS))), ", ")))")
    a, lag, dur = _ABS_JETONS[reste[1]]
    lag_modif && (lag = true)
    # ⚠️ UNE LATENCE SUR UNE ADMINISTRATION INTRAVEINEUSE N'A PAS DE SENS PHYSIOLOGIQUE : le produit
    # est dans la circulation à l'instant de l'injection. La combinaison serait ajustable — le moteur
    # ne s'en apercevrait pas — et peuplerait le treillis de structures que le TLAG rend simplement
    # non identifiables. On refuse ici plutôt que d'en découvrir l'effet dans le KB.
    lag && a in (:bolus, :infusion) &&
        error("« $nom » : une latence sur une administration IV n'a pas de sens (absorption $a)")
    # Même refus que pour la latence sur IV, et pour la même raison : la combinaison serait
    # AJUSTABLE sans que le moteur s'en aperçoive. Une « chaîne de transit » sur une absorption
    # d'ordre 1 ou un bolus ne décrit rien ; `transit_n` y serait simplement ignoré, donc un réglage
    # tombé dans le vide.
    !isempty(_jn) && a !== :transit &&
        error("« $nom » : un jeton de longueur de chaîne `n$(transit_n)` n'a de sens qu'avec une " *
              "absorption par TRANSIT (absorption lue : $a). `transit_n` serait ignoré.")
    return PKAxes(absorption=a, n_cmt=n_cmt, elimination=elim,
                  lag=lag, modelled_duration=dur, transit_n=transit_n)
end

"""Nom canonique d'un jeu d'axes. Inverse de [`pk_axes_from_name`] à `_Ffix` près, que les axes ne
portent pas."""
function pk_name_from_axes(ax::PKAxes; ffix::Bool=true, n_explicite::Bool=false)
    jeton = ax.absorption === :fo       ? (ax.lag ? "lag" : "oral") :
            ax.absorption === :bolus    ? "iv" :
            ax.absorption === :infusion ? "inf" :
            ax.absorption === :zero     ? (ax.lag ? "zero_lag" : "zero") :
                                          (ax.lag ? "transit_lag" : "transit")
    # `n_explicite` n'est PAS le défaut : l'activer partout renommerait les structures
    # historiques et périmerait tous les artefacts qui les nomment. Les candidats de `Bchaine`
    # le demandent, le reste garde les noms d'avant.
    return "$(ax.n_cmt)cmt_$(jeton)" * (ax.elimination === :mm ? "_mm" : "") *
           (ffix && ax.absorption in (:fo, :zero, :transit) ? "_Ffix" : "") *
           (n_explicite && ax.absorption === :transit ? "_n$(ax.transit_n)" : "")
end

"""⚠️ `nt` : LA LONGUEUR DE CHAÎNE, EXPLICITE, et non lue dans l'environnement.

La valeur par défaut reste `n_transit()`, donc aucun appelant existant ne change de comportement.
Mais un appelant qui CONNAÎT la longueur peut désormais la dire — ce dont l'adaptateur a besoin pour
servir la forme close d'un nom suffixé (`2cmt_transit_Ffix_n4`) sans toucher à la variable globale.
La passer par la globale réintroduirait la dépendance à l'ORDRE D'EXÉCUTION que le nommage de la
longueur avait précisément fermée (`transit_n` est entré dans `PKAxes` pour cette raison, et le
moteur tourne à plusieurs fils)."""
function builtin_model(name::AbstractString; ude=:none, nt::Union{Nothing,Int}=nothing)
    # ⚠️ LE NOM RENDU PORTE LA LONGUEUR QUAND L'APPELANT L'A DITE, et c'est ce qui rend l'aller-retour
    # fidèle. `engine_predict` re-résout le modèle depuis `fit.native.model_name` : si un ajustement
    # fait à n = 4 rendait un modèle nommé « two_cmt_transit », la PRÉDICTION le re-résoudrait au
    # défaut, c'est-à-dire à n = 3 — silencieusement, et la VPC, les résidus et la reconstruction des
    # EBE avec elle. Avant ce correctif le problème n'existait pas : un nom suffixé tombait sur la
    # grammaire, dont le modèle porte le nom suffixé. Le correctif l'aurait donc INTRODUIT.
    # Le suffixe n'est ajouté que si `nt` a été passé : les appelants existants gardent leur nom, et
    # aucun artefact déjà écrit ne change d'étiquette.
    nom_rendu = nt === nothing ? String(name) : "$(name)_n$(nt)"
    nt = nt === nothing ? n_transit() : nt
    ude_flux = _resolve_ude(ude)
    extra = ude_flux === nothing ? String[] : ude_flux.param_names

    if name in ("one_cmt_oral", "one_cmt_oral_lag", "one_cmt_oral_tlag",
                "one_cmt_oral_alag")
        lag_params = name == "one_cmt_oral" ? String[] : ["TLAG"]
        params = vcat(["KA", "CL", "V"], lag_params, extra)
        rhs! = function (du, u, theta, names, t)
            ka = theta[findfirst(==("KA"), names)]
            cl = theta[findfirst(==("CL"), names)]
            v = theta[findfirst(==("V"), names)]
            c = max(u[2] / max(v, SMALL), 0.0)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[1] = -ka * u[1]
            du[2] = ka * u[1] - cl * c - ude_elim
            return nothing
        end
        return NLMEModel(String(name), params, fill(:log, length(params)), 2, 1, 2, rhs!, ude_flux)
    elseif name in ("one_cmt_oral_mm", "one_cmt_fo_mm",
                    "one_cmt_oral_lag_mm", "one_cmt_lag_mm")
        lag_params = name in ("one_cmt_oral_lag_mm", "one_cmt_lag_mm") ? ["TLAG"] : String[]
        params = vcat(["KA", "Vmax", "Km", "V"], lag_params, extra)
        rhs! = function (du, u, theta, names, t)
            ka = theta[findfirst(==("KA"), names)]
            v = theta[findfirst(==("V"), names)]
            c = max(u[2] / max(v, SMALL), 0.0)
            mm_elim = _mm_elimination(theta, names, c)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[1] = -ka * u[1]
            du[2] = ka * u[1] - mm_elim - ude_elim
            return nothing
        end
        return NLMEModel(String(name), params, fill(:log, length(params)), 2, 1, 2, rhs!, ude_flux)
    elseif name in ("one_cmt_oral_transit", "one_cmt_transit",
                    "one_cmt_transit_absorption")
        # `nt` vient de l'argument (défaut `n_transit()`) : voir la docstring.
        central = nt + 1
        params = vcat(["KTR", "CL", "V"], extra)
        rhs! = function (du, u, theta, names, t)
            ktr = theta[findfirst(==("KTR"), names)]
            cl = theta[findfirst(==("CL"), names)]
            v = theta[findfirst(==("V"), names)]
            du[1] = -ktr * u[1]
            for j in 2:nt
                du[j] = ktr * u[j-1] - ktr * u[j]
            end
            c = max(u[central] / max(v, SMALL), 0.0)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[central] = ktr * u[nt] - cl * c - ude_elim
            return nothing
        end
        return NLMEModel(nom_rendu, params, fill(:log, length(params)), nt + 1, 1,
                         central, rhs!, ude_flux)
    elseif name in ("one_cmt_oral_transit_mm", "one_cmt_transit_mm",
                    "one_cmt_transit_absorption_mm")
        # `nt` vient de l'argument (défaut `n_transit()`) : voir la docstring.
        central = nt + 1
        params = vcat(["KTR", "Vmax", "Km", "V"], extra)
        rhs! = function (du, u, theta, names, t)
            ktr = theta[findfirst(==("KTR"), names)]
            v = theta[findfirst(==("V"), names)]
            du[1] = -ktr * u[1]
            for j in 2:nt
                du[j] = ktr * u[j-1] - ktr * u[j]
            end
            c = max(u[central] / max(v, SMALL), 0.0)
            mm_elim = _mm_elimination(theta, names, c)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[central] = ktr * u[nt] - mm_elim - ude_elim
            return nothing
        end
        return NLMEModel(nom_rendu, params, fill(:log, length(params)), nt + 1, 1,
                         central, rhs!, ude_flux)
    elseif name in ("one_cmt_iv", "one_cmt_iv_duration", "one_cmt_iv_dur", "one_cmt_iv_rate")
        dose_params = name in ("one_cmt_iv_duration", "one_cmt_iv_dur") ? ["DUR"] :
                      (name == "one_cmt_iv_rate" ? ["RATE"] : String[])
        params = vcat(["CL", "V"], dose_params, extra)
        rhs! = function (du, u, theta, names, t)
            cl = theta[findfirst(==("CL"), names)]
            v = theta[findfirst(==("V"), names)]
            c = max(u[1] / max(v, SMALL), 0.0)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[1] = -cl * c - ude_elim
            return nothing
        end
        return NLMEModel(String(name), params, fill(:log, length(params)), 1, 1, 1, rhs!, ude_flux)
    elseif name in ("one_cmt_iv_duration_mm", "one_cmt_iv_dur_mm",
                    "one_cmt_iv_rate_mm")
        dose_params = name in ("one_cmt_iv_duration_mm", "one_cmt_iv_dur_mm") ? ["DUR"] :
                      ["RATE"]
        params = vcat(["Vmax", "Km", "V"], dose_params, extra)
        rhs! = function (du, u, theta, names, t)
            v = theta[findfirst(==("V"), names)]
            c = max(u[1] / max(v, SMALL), 0.0)
            mm_elim = _mm_elimination(theta, names, c)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[1] = -mm_elim - ude_elim
            return nothing
        end
        return NLMEModel(String(name), params, fill(:log, length(params)), 1, 1, 1, rhs!, ude_flux)
    elseif name in ("two_cmt_iv", "two_cmt_iv_duration", "two_cmt_iv_dur",
                    "two_cmt_iv_rate")
        dose_params = name in ("two_cmt_iv_duration", "two_cmt_iv_dur") ? ["DUR"] :
                      (name == "two_cmt_iv_rate" ? ["RATE"] : String[])
        params = vcat(["CL", "Q", "V", "VP"], dose_params, extra)
        rhs! = function (du, u, theta, names, t)
            cl = theta[findfirst(==("CL"), names)]
            q = theta[findfirst(==("Q"), names)]
            v = theta[findfirst(==("V"), names)]
            vp = theta[findfirst(==("VP"), names)]
            c = max(u[1] / max(v, SMALL), 0.0)
            cp = max(u[2] / max(vp, SMALL), 0.0)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[1] = -cl * c - q * c + q * cp - ude_elim
            du[2] = q * c - q * cp
            return nothing
        end
        return NLMEModel(String(name), params, fill(:log, length(params)), 2, 1, 1, rhs!, ude_flux)
    elseif name in ("two_cmt_iv_duration_mm", "two_cmt_iv_dur_mm",
                    "two_cmt_iv_rate_mm")
        dose_params = name in ("two_cmt_iv_duration_mm", "two_cmt_iv_dur_mm") ? ["DUR"] :
                      ["RATE"]
        params = vcat(["Vmax", "Km", "Q", "V", "VP"], dose_params, extra)
        rhs! = function (du, u, theta, names, t)
            q = theta[findfirst(==("Q"), names)]
            v = theta[findfirst(==("V"), names)]
            vp = theta[findfirst(==("VP"), names)]
            c = max(u[1] / max(v, SMALL), 0.0)
            cp = max(u[2] / max(vp, SMALL), 0.0)
            mm_elim = _mm_elimination(theta, names, c)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[1] = -mm_elim - q * c + q * cp - ude_elim
            du[2] = q * c - q * cp
            return nothing
        end
        return NLMEModel(String(name), params, fill(:log, length(params)), 2, 1, 1, rhs!, ude_flux)
    elseif name in ("two_cmt_oral_transit", "two_cmt_transit",
                    "two_cmt_transit_absorption")
        # `nt` vient de l'argument (défaut `n_transit()`) : voir la docstring.
        central = nt + 1
        peripheral = nt + 2
        params = vcat(["KTR", "CL", "Q", "V", "VP"], extra)
        rhs! = function (du, u, theta, names, t)
            ktr = theta[findfirst(==("KTR"), names)]
            cl = theta[findfirst(==("CL"), names)]
            q = theta[findfirst(==("Q"), names)]
            v = theta[findfirst(==("V"), names)]
            vp = theta[findfirst(==("VP"), names)]
            du[1] = -ktr * u[1]
            for j in 2:nt
                du[j] = ktr * u[j-1] - ktr * u[j]
            end
            c = max(u[central] / max(v, SMALL), 0.0)
            cp = max(u[peripheral] / max(vp, SMALL), 0.0)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[central] = ktr * u[nt] - cl * c - q * c + q * cp - ude_elim
            du[peripheral] = q * c - q * cp
            return nothing
        end
        return NLMEModel(nom_rendu, params, fill(:log, length(params)), nt + 2, 1,
                         central, rhs!, ude_flux)
    elseif name in ("two_cmt_oral_transit_mm", "two_cmt_transit_mm",
                    "two_cmt_transit_absorption_mm")
        # `nt` vient de l'argument (défaut `n_transit()`) : voir la docstring.
        central = nt + 1
        peripheral = nt + 2
        params = vcat(["KTR", "Vmax", "Km", "Q", "V", "VP"], extra)
        rhs! = function (du, u, theta, names, t)
            ktr = theta[findfirst(==("KTR"), names)]
            q = theta[findfirst(==("Q"), names)]
            v = theta[findfirst(==("V"), names)]
            vp = theta[findfirst(==("VP"), names)]
            du[1] = -ktr * u[1]
            for j in 2:nt
                du[j] = ktr * u[j-1] - ktr * u[j]
            end
            c = max(u[central] / max(v, SMALL), 0.0)
            cp = max(u[peripheral] / max(vp, SMALL), 0.0)
            mm_elim = _mm_elimination(theta, names, c)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[central] = ktr * u[nt] - mm_elim - q * c + q * cp - ude_elim
            du[peripheral] = q * c - q * cp
            return nothing
        end
        return NLMEModel(nom_rendu, params, fill(:log, length(params)), nt + 2, 1,
                         central, rhs!, ude_flux)
    elseif name in ("two_cmt_oral", "two_cmt_oral_lag", "two_cmt_oral_tlag",
                    "two_cmt_oral_alag")
        lag_params = name == "two_cmt_oral" ? String[] : ["TLAG"]
        params = vcat(["KA", "CL", "Q", "V", "VP"], lag_params, extra)
        rhs! = function (du, u, theta, names, t)
            ka = theta[findfirst(==("KA"), names)]
            cl = theta[findfirst(==("CL"), names)]
            q = theta[findfirst(==("Q"), names)]
            v = theta[findfirst(==("V"), names)]
            vp = theta[findfirst(==("VP"), names)]
            c = max(u[2] / max(v, SMALL), 0.0)
            cp = max(u[3] / max(vp, SMALL), 0.0)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[1] = -ka * u[1]
            du[2] = ka * u[1] - cl * c - q * c + q * cp - ude_elim
            du[3] = q * c - q * cp
            return nothing
        end
        return NLMEModel(String(name), params, fill(:log, length(params)), 3, 1, 2, rhs!, ude_flux)
    elseif name in ("two_cmt_oral_mm", "two_cmt_fo_mm",
                    "two_cmt_oral_lag_mm", "two_cmt_lag_mm")
        lag_params = name in ("two_cmt_oral_lag_mm", "two_cmt_lag_mm") ? ["TLAG"] : String[]
        params = vcat(["KA", "Vmax", "Km", "Q", "V", "VP"], lag_params, extra)
        rhs! = function (du, u, theta, names, t)
            ka = theta[findfirst(==("KA"), names)]
            q = theta[findfirst(==("Q"), names)]
            v = theta[findfirst(==("V"), names)]
            vp = theta[findfirst(==("VP"), names)]
            c = max(u[2] / max(v, SMALL), 0.0)
            cp = max(u[3] / max(vp, SMALL), 0.0)
            mm_elim = _mm_elimination(theta, names, c)
            ude_elim = _ude_elimination(ude_flux, theta, names, u, t, v, c)
            du[1] = -ka * u[1]
            du[2] = ka * u[1] - mm_elim - q * c + q * cp - ude_elim
            du[3] = q * c - q * cp
            return nothing
        end
        return NLMEModel(String(name), params, fill(:log, length(params)), 3, 1, 2, rhs!, ude_flux)
    end
    error("Unknown built-in model: $name")
end

function _rhs_with_input!(du, u, theta, model::NLMEModel, t::Float64,
                          input_rate::Union{Nothing,AbstractVector{<:Real}})
    model.rhs!(du, u, theta, model.param_names, t)
    input_rate === nothing && return nothing
    @inbounds for i in eachindex(du)
        du[i] += input_rate[i]
    end
    return nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# INTÉGRATION — tampons RÉUTILISÉS au lieu d'être réalloués à chaque pas.
#
# La version précédente allouait `k1, k2, k3, k4, tmp = zeros(n)` À CHAQUE PAS RK4. Sur une fenêtre
# de 24 h à `dt_max=0.05`, cela fait 480 pas × 5 tableaux, multipliés par le nombre de segments, de
# sujets, de propositions Metropolis-Hastings et d'itérations SAEM. C'est l'origine des
# **150 milliards d'allocations** relevées dans la trace du segfault du 2026-07-26.
#
# Mesuré (2cmt Michaelis-Menten, même algorithme, même pas, seule l'allocation change) :
#     RK4 allouant dans la boucle   1872 µs
#     RK4 à tampons réutilisés       170 µs      → facteur 11, sans rien changer à la numérique
#
# À comparer au gain de l'ADAPTATIVITÉ, mesuré sur le même cas avec OrdinaryDiffEq :
#     Tsit5, une résolution           42 µs      → encore un facteur 4 au-delà
# Les deux se cumulent, mais celui-ci est gratuit : ni dépendance, ni changement d'algorithme, ni
# risque numérique — la trajectoire produite est BIT POUR BIT la même.
#
# ⚠️ Les tampons sont alloués par `_advance!` et prêtés à `_rk4_step!`. Ils ne doivent donc jamais
# être partagés entre tâches concurrentes : chaque appel à `_advance!` a les siens.
# ─────────────────────────────────────────────────────────────────────────────

"""Un pas de RK4 classique. `buf` porte les cinq tampons de travail, prêtés par l'appelant."""
function _rk4_step!(u, theta, model::NLMEModel, t::Float64, dt::Float64,
                    buf::NTuple{5,Vector{Float64}};
                    input_rate::Union{Nothing,AbstractVector{<:Real}}=nothing)
    n = length(u)
    k1, k2, k3, k4, tmp = buf
    _rhs_with_input!(k1, u, theta, model, t, input_rate)
    @inbounds for i in 1:n; tmp[i] = u[i] + 0.5 * dt * k1[i]; end
    _rhs_with_input!(k2, tmp, theta, model, t + 0.5dt, input_rate)
    @inbounds for i in 1:n; tmp[i] = u[i] + 0.5 * dt * k2[i]; end
    _rhs_with_input!(k3, tmp, theta, model, t + 0.5dt, input_rate)
    @inbounds for i in 1:n; tmp[i] = u[i] + dt * k3[i]; end
    _rhs_with_input!(k4, tmp, theta, model, t + dt, input_rate)
    @inbounds for i in 1:n
        u[i] = max(u[i] + dt * (k1[i] + 2k2[i] + 2k3[i] + k4[i]) / 6, 0.0)
    end
    return u
end

"""Compatibilité : l'ancienne signature, qui alloue ses propres tampons.

Conservée pour tout appelant externe ; le chemin chaud (`_advance!`) ne passe plus par elle."""
_rk4_step!(u, theta, model::NLMEModel, t::Float64, dt::Float64;
           input_rate::Union{Nothing,AbstractVector{<:Real}}=nothing) =
    _rk4_step!(u, theta, model, t, dt, _rk4_buffers(length(u)); input_rate=input_rate)

@inline _rk4_buffers(n::Int) = (zeros(n), zeros(n), zeros(n), zeros(n), zeros(n))

# ─────────────────────────────────────────────────────────────────────────────
# PAS ADAPTATIF — Bogacki-Shampine 3(2), contrôle d'erreur par paire emboîtée.
#
# Le pas FIXE était le pire des deux mondes : ni contrôle d'erreur, ni contrôle de stabilité. Il
# imposait `dt_max=0.05` — soit 480 pas sur 24 h — parce que c'est le plancher exigé par les régimes
# les plus raides (mesuré le 2026-07-25 : à `dt=0.10` l'erreur atteint 100 %, à `dt=0.25` elle
# diverge). Ce plancher était donc payé PARTOUT, y compris là où la courbe est lisse et où quelques
# dizaines de pas suffiraient. Combiné au rejeu des cycles d'équilibre, cela donnait des fits à 6 h.
#
# Bogacki-Shampine fournit deux estimations d'ordre 3 et 2 pour le prix de trois évaluations du
# membre de droite (la quatrième est réutilisée au pas suivant — propriété FSAL). Leur différence
# estime l'erreur locale : on accepte le pas si elle tient sous la tolérance, sinon on le rejette et
# on le réduit. Le pas s'adapte alors tout seul à la raideur locale, sans réglage à deviner.
#
# `dt_max` reste un PLAFOND (jamais dépassé, ce qui préserve la résolution près des doses) et non
# plus le pas lui-même. Les tolérances par défaut (rel 1e-6, abs 1e-9) sont plus fines que la
# précision requise par la vraisemblance, donc le résultat est numériquement équivalent à l'ancien
# — c'est ce que la validation contre le pas fixe fin vérifie.
# ─────────────────────────────────────────────────────────────────────────────

# TOLÉRANCES : plus fines que ce que la vraisemblance exige (le bruit résiduel des données est de
# l'ordre de 15 %), pour que le résultat reste numériquement équivalent au pas fixe fin.
# Réglables : le bon point de fonctionnement se MESURE, il ne se devine pas. Une tolérance trop
# serrée rend le pas adaptatif plus lent que le pas fixe qu'il remplace — c'est ce qui est arrivé à
# 1e-6, où le solveur atteignait 1e-6 % d'erreur là où le pas fixe se contentait de 0,1 %.
const _ODE_TOL_REL = Ref(1e-4)
const _ODE_TOL_ABS = Ref(1e-7)
"""Règle les tolérances du pas adaptatif (erreur relative, erreur absolue)."""
set_ode_tolerances!(rel::Real, abs_::Real) = (_ODE_TOL_REL[] = Float64(rel); _ODE_TOL_ABS[] = Float64(abs_); nothing)

# ─────────────────────────────────────────────────────────────────────────────
# NON-CONVERGENCE DE LA SUPERPOSITION D'ÉQUILIBRE — elle doit SORTIR.
#
# `_apply_iterative_generic_ss!` rend `converged`, et ses QUATRE appelants jetaient cette valeur.
# Un état d'équilibre jamais atteint était donc rendu EN SILENCE après 500 cycles. Mesuré le
# 2026-10-21 sur `1cmt_lag_mm_Ffix` (lag + Michaelis-Menten, woillard_2011, θ FAISABLE au sens de
# l'invariant 12 du registre — débit max 0,75 contre 0,5·Vmax = 100) : la boucle n'atteint son
# critère à AUCUNE tolérance, pas même 1e-3, et consomme 500 cycles pour ~76 000 évaluations du
# second membre par appel. C'est une faute de JUSTESSE avant d'être une faute de vitesse.
#
# ⚠️ ATOMIQUES, PAS DE SIMPLES `Ref`. Le parallélisme par sujet est à l'ordre du jour, et un
# compteur incrémenté depuis plusieurs tâches perdrait des coups en silence — soit exactement le
# défaut qu'on est en train de fermer, déplacé dans l'instrument.
const _SS_APPELS = Threads.Atomic{Int}(0)
const _SS_NON_CONVERGES = Threads.Atomic{Int}(0)
const _SS_CYCLES = Threads.Atomic{Int}(0)
const _SS_AVERTI = Threads.Atomic{Bool}(false)
const _SS_ANDERSON_RETENUS = Threads.Atomic{Int}(0)
# Profondeur d'Anderson : 0 désactive et rend l'itération de Picard d'origine, ce qui permet au banc
# apparié de comparer les DEUX chemins dans le MÊME arbre — donc sans qu'une autre différence
# puisse s'y glisser.
"""Résout `A x = b` pour un A carré de taille n ≤ 4, EN PLACE, par élimination de Gauss à
pivot partiel. Rend `false` si le système est dégénéré — l'appelant retombe alors sur Picard.

Pourquoi pas `\\` : sur une matrice non carrée il passe par une QR qui réalloue son espace de
travail à chaque appel, et Anderson l'appelle à chaque pas accepté. Mesuré le 2026-10-22 : c'est
l'essentiel des ~69 KiB par appel qu'Anderson ajoutait."""
function _resoudre_petit!(A::Matrix{Float64}, b::Vector{Float64}, n::Int)
    @inbounds for col in 1:n
        piv = col; pmax = abs(A[col, col])
        for r in (col+1):n
            a = abs(A[r, col]); a > pmax && (pmax = a; piv = r)
        end
        pmax > 1e-300 || return false
        if piv != col
            for c in col:n; A[col, c], A[piv, c] = A[piv, c], A[col, c]; end
            b[col], b[piv] = b[piv], b[col]
        end
        inv_p = 1.0 / A[col, col]
        for r in (col+1):n
            f = A[r, col] * inv_p
            f == 0.0 && continue
            for c in col:n; A[r, c] -= f * A[col, c]; end
            b[r] -= f * b[col]
        end
    end
    @inbounds for col in n:-1:1
        acc = b[col]
        for c in (col+1):n; acc -= A[col, c] * b[c]; end
        A[col, col] == 0.0 && return false
        b[col] = acc / A[col, col]
    end
    return all(isfinite, @view b[1:n])
end

_ss_anderson_profondeur() =
    something(tryparse(Int, get(ENV, "PKDT_B_SS_ANDERSON", "")), 4)
reset_ss_compteurs!() = (_SS_APPELS[] = 0; _SS_NON_CONVERGES[] = 0; _SS_CYCLES[] = 0;
                         _SS_ANDERSON_RETENUS[] = 0; _SS_AVERTI[] = false; nothing)
ss_compteurs() = (appels = _SS_APPELS[], non_converges = _SS_NON_CONVERGES[],
                  cycles = _SS_CYCLES[], anderson = _SS_ANDERSON_RETENUS[])

# Tableau de Tsitouras 5(4) — Tsitouras, Comput. Math. Appl. 62 (2011) 770-775.
# ORDRE 5 avec estimation d'erreur d'ordre 4, 6 évaluations par pas (la 7e est réutilisée au pas
# suivant : propriété FSAL). C'est l'ordre qui fait la différence, pas l'adaptativité seule : une
# première tentative en Bogacki-Shampine 3(2) s'est révélée PLUS LENTE que le RK4 à pas fixe
# (mesuré le 2026-08-02 : `two_cmt_oral_transit_mm` à l'équilibre passait de 95 770 à 118 494 µs),
# parce qu'un schéma d'ordre 3 exige beaucoup plus de pas à tolérance serrée qu'un ordre 4.
const _TS_C  = (0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0)
const _TS_A21 = 0.161
const _TS_A31, _TS_A32 = -0.008480655492356989, 0.335480655492357
const _TS_A41, _TS_A42, _TS_A43 = 2.8971530571054935, -6.359448489975075, 4.3622954328695815
const _TS_A51, _TS_A52, _TS_A53, _TS_A54 =
    5.325864828439257, -11.748883564062828, 7.4955393428898365, -0.09249506636175525
const _TS_A61, _TS_A62, _TS_A63, _TS_A64, _TS_A65 =
    5.86145544294642, -12.92096931784711, 8.159367898576159, -0.071584973281401, -0.028269050394068383
const _TS_B1, _TS_B2, _TS_B3, _TS_B4, _TS_B5, _TS_B6 =
    0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774
# Différence b − b̂ : donne directement l'erreur locale estimée.
const _TS_E1, _TS_E2, _TS_E3, _TS_E4, _TS_E5, _TS_E6, _TS_E7 =
    -0.00178001105222577714, -0.0008164344596567469, 0.007880878010261995, -0.1447110071732629,
    0.5823571654525552, -0.45808210592918697, 0.015151515151515152

"""Tampons de travail du pas adaptatif : 7 étages + 2 vecteurs temporaires.

⚠️ RÉUTILISÉS, pas réalloués. `_advance!` est appelé une fois par SEGMENT (entre deux événements de
dose), lui-même dans chaque prédiction, elle-même dans chaque proposition Metropolis-Hastings de
chaque itération SAEM. Allouer 9 vecteurs à chaque appel donnait **98 milliards d'allocations** sur
un seul ajustement de KB (trace du 2026-08-05) — c'est exactement le défaut que j'avais corrigé pour
le RK4 et réintroduit en installant Tsit5.

Le cache est indexé par la dimension d'état, DANS le stockage local de la tâche courante.

L'HISTOIRE, parce qu'elle explique l'idiome. Ce docstring a affirmé pendant des mois « saemude est
appelé en mono-thread (le multi-thread interbloque, cf. 2026-07-26) », puis a conclu qu'un cache
global partagé « deviendrait une corruption silencieuse le jour où ce ne serait plus vrai ». Ce jour
est venu sans que la phrase soit relue : `stages.jl:191` (`_foreach_maybe_threaded`) appelle saemude
depuis `Threads.@threads` depuis que le repli série de l'IOV a été retiré.

Le cache était alors indexé par `Threads.threadid()`, qui est le piège Julia documenté : avec
`Threads.@threads` une tâche peut MIGRER d'un fil à l'autre en cours d'exécution, donc `threadid()`
n'est pas stable DANS une tâche, donc deux tâches peuvent tomber sur la même entrée — et se partager
les mêmes neuf tampons de travail.

✅ CORRIGÉ LE 2026-10-04 : le cache est désormais indexé PAR TÂCHE (`task_local_storage`), pas par
fil. Le stockage local de tâche SUIT la tâche quand elle migre, donc deux tâches ne peuvent plus
partager les mêmes neuf tampons — quel que soit l'ordonnanceur. C'était la condition posée par
l'item E5 du registre avant de paralléliser l'étape E (par sujet), qui imbriquerait les fils
(candidats × sujets) et multiplierait l'exposition, puisque c'est précisément dans la boucle MCMC
par sujet que `_ts5_buffers` est appelé.

Ce que la correction NE DOIT PAS devenir : une réallocation par appel. `_advance!` est appelé une
fois par segment, lui-même dans chaque prédiction, elle-même dans chaque proposition MH de chaque
itération SAEM — allouer là redonnerait les 98 milliards d'allocations. Le dictionnaire de tâche est
donc créé une fois par tâche et réutilisé, exactement comme l'était celui par fil.

Le banc qui l'a précédée (`scripts/slurm/iov_migration.sbatch`, job 1246371, mode D : `@spawn` non
collant, quatre fois plus de tâches que de fils, 277 ramasse-miettes forcés) n'avait rien déclenché
sur 32 ajustements — mais « n'a pas planté » n'est pas « est sûr », et c'est pour cela que le défaut
est corrigé plutôt que classé."""
const _TS5_CLE = :saemude_ts5_buffers
@inline function _ts5_buffers(n::Int)
    tls = task_local_storage()
    c = get(tls, _TS5_CLE, nothing)
    if c === nothing
        c = Dict{Int,NTuple{9,Vector{Float64}}}()
        tls[_TS5_CLE] = c
    end
    # L'annotation garde l'appel TYPE-STABLE : sans elle, le `get` sur un `IdDict{Any,Any}` rend
    # `Any` et chaque accès aux tampons devient une répartition dynamique, dans la boucle chaude.
    cc = c::Dict{Int,NTuple{9,Vector{Float64}}}
    b = get(cc, n, nothing)
    b === nothing || return b
    nb = ntuple(_ -> zeros(n), 9)
    cc[n] = nb
    return nb
end

"""Un pas de Tsitouras 5(4). `k1` doit valoir `f(t,u)` ; `k7` en sort égal à `f(t+dt,u5)` (FSAL).
Renvoie l'erreur locale normalisée ; `u5` porte la solution d'ordre 5."""
@inline function _ts5_step(u, theta, model::NLMEModel, t::Float64, dt::Float64, B;
                           input_rate::Union{Nothing,AbstractVector{<:Real}}=nothing)
    k1,k2,k3,k4,k5,k6,k7,tmp,u5 = B
    n = length(u)
    @inbounds for i in 1:n; tmp[i] = u[i] + dt*_TS_A21*k1[i]; end
    _rhs_with_input!(k2, tmp, theta, model, t + _TS_C[1]*dt, input_rate)
    @inbounds for i in 1:n; tmp[i] = u[i] + dt*(_TS_A31*k1[i] + _TS_A32*k2[i]); end
    _rhs_with_input!(k3, tmp, theta, model, t + _TS_C[2]*dt, input_rate)
    @inbounds for i in 1:n; tmp[i] = u[i] + dt*(_TS_A41*k1[i] + _TS_A42*k2[i] + _TS_A43*k3[i]); end
    _rhs_with_input!(k4, tmp, theta, model, t + _TS_C[3]*dt, input_rate)
    @inbounds for i in 1:n
        tmp[i] = u[i] + dt*(_TS_A51*k1[i] + _TS_A52*k2[i] + _TS_A53*k3[i] + _TS_A54*k4[i])
    end
    _rhs_with_input!(k5, tmp, theta, model, t + _TS_C[4]*dt, input_rate)
    @inbounds for i in 1:n
        tmp[i] = u[i] + dt*(_TS_A61*k1[i] + _TS_A62*k2[i] + _TS_A63*k3[i] + _TS_A64*k4[i] + _TS_A65*k5[i])
    end
    _rhs_with_input!(k6, tmp, theta, model, t + dt, input_rate)
    @inbounds for i in 1:n
        u5[i] = u[i] + dt*(_TS_B1*k1[i] + _TS_B2*k2[i] + _TS_B3*k3[i] +
                           _TS_B4*k4[i] + _TS_B5*k5[i] + _TS_B6*k6[i])
    end
    _rhs_with_input!(k7, u5, theta, model, t + dt, input_rate)
    err = 0.0
    @inbounds for i in 1:n
        e = dt*(_TS_E1*k1[i] + _TS_E2*k2[i] + _TS_E3*k3[i] + _TS_E4*k4[i] +
                _TS_E5*k5[i] + _TS_E6*k6[i] + _TS_E7*k7[i])
        sc = _ODE_TOL_ABS[] + _ODE_TOL_REL[]*max(abs(u[i]), abs(u5[i]))
        a = abs(e)/sc
        a > err && (err = a)
    end
    return err
end

function _advance!(u, theta, model::NLMEModel, t0::Float64, t1::Float64, dt_max::Float64;
                   input_rate::Union{Nothing,AbstractVector{<:Real}}=nothing,
                   buf::Union{Nothing,NTuple{5,Vector{Float64}}}=nothing)
    t1 <= t0 && return u
    n = length(u)
    B = _ts5_buffers(n)     # tampons RÉUTILISÉS (cf. `_ts5_buffers`)
    k1 = B[1]; k7 = B[7]; u5 = B[9]
    t = t0
    span = t1 - t0
    # ⚠️ `dt_max` n'est plus qu'une SUGGESTION DE PAS INITIAL, pas un plafond. Le plafonner revenait
    # à imposer au pas adaptatif exactement les pas du pas fixe, en payant 6 évaluations au lieu de
    # 4 : mesuré le 2026-08-02, le solveur adaptatif était alors 1,6× PLUS LENT, et la tolérance
    # n'avait aucun effet (4505 µs à 1e-5 comme à 1e-3) — signe que la contrainte n'était pas
    # l'erreur mais le plafond. `_advance!` étant appelé ENTRE deux événements de dose, la
    # trajectoire y est lisse : le pas peut légitimement aller jusqu'au bout du segment, c'est le
    # contrôle d'erreur qui décide.
    dt = min(dt_max, span)
    _rhs_with_input!(k1, u, theta, model, t, input_rate)     # FSAL : une seule évaluation initiale
    nrej = 0
    while t < t1 - 1e-14
        dt = min(dt, t1 - t)
        err = _ts5_step(u, theta, model, t, dt, B; input_rate=input_rate)
        if !isfinite(err) || err > 1.0
            nrej += 1
            if nrej > 60
                # Filet de sécurité : un système que le pas adaptatif ne dompte pas retombe sur un
                # pas fixe très fin. Comportement sûr, jamais silencieux dans son coût.
                b5 = _rk4_buffers(n)
                nst = max(1, ceil(Int, (t1 - t) / (dt_max / 64)))
                h = (t1 - t) / nst
                for _ in 1:nst
                    _rk4_step!(u, theta, model, t, h, b5; input_rate=input_rate)
                    t += h
                end
                return u
            end
            dt = max(dt * max(0.2, 0.9 * (1.0/max(err,1e-12))^0.2), 1e-12)
            continue
        end
        @inbounds for i in 1:n; u[i] = max(u5[i], 0.0); end
        t += dt
        @inbounds for i in 1:n; k1[i] = k7[i]; end            # FSAL
        nrej = 0
        dt = min(span, dt * min(5.0, 0.9 * (1.0/max(err,1e-12))^0.2))
    end
    return u
end

_is_infusion(e::DoseEvent)::Bool = e.rate > 0.0 && e.duration > 0.0
_is_modeled_rate(e::DoseEvent)::Bool = e.rate < 0.0
_is_exact_ss_bolus(e::DoseEvent)::Bool =
    e.steady_state && !_is_infusion(e) && isfinite(e.ii) && e.ii > 0.0
_is_exact_ss_infusion(e::DoseEvent)::Bool =
    e.steady_state && _is_infusion(e) && isfinite(e.ii) && e.ii > 0.0 &&
    e.duration <= e.ii
_is_iterative_generic_ss(e::DoseEvent)::Bool =
    e.steady_state && isfinite(e.ii) && e.ii > 0.0 &&
    (!_is_infusion(e) || e.duration <= e.ii)
_ss_adds_to_current_state(e::DoseEvent)::Bool = e.steady_state && e.ss_code == 2
_ss_replaces_current_state(e::DoseEvent)::Bool = e.steady_state && e.ss_code != 2

function _compact_param_name(name::AbstractString)
    return replace(uppercase(strip(name)), "_" => "", "-" => "", " " => "", "." => "")
end

function _param_index_any(model::NLMEModel, candidates::Vector{String})
    lookup = Dict(_compact_param_name(p) => i for (i, p) in enumerate(model.param_names))
    for c in candidates
        hit = get(lookup, _compact_param_name(c), 0)
        hit > 0 && return hit
    end
    return nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# RECHERCHE D'UN PARAMÈTRE PAR NOM, SANS ALLOUER — dans la boucle la plus chaude du moteur.
#
# `_duration_param_index`, `_rate_param_index` et `_lag_param_index` sont appelées PAR ÉVÉNEMENT DE
# DOSE et par prédiction (via `_event_lag_time`), et chacune construisait à CHAQUE APPEL : une
# quinzaine de chaînes interpolées (`"D$(cmt)"`…), le `Vector{String}` qui les porte, un `Dict`
# complet des noms de paramètres, et une chaîne compactée par nom. Mesuré le 2026-10-22 (job
# 1697724, `Profile.Allocs` par cadre), après la paramétrisation de `rhs!` et l'assainissement de la
# boucle d'équilibre : `_compact_param_name` 22,2 %, `_duration_param_index` 9,4 %,
# `_lag_param_index` 7,1 %, `_param_index_any` 6,0 % — soit **44,7 %** des allocations restantes,
# devenues la PREMIÈRE source, pour un résultat qui ne dépend que du MODÈLE et du compartiment.
#
# ⚠️ L'ORDRE DES CANDIDATS EST SÉMANTIQUE. L'original parcourt les CANDIDATS et rend le paramètre
# qui correspond au candidat le PLUS PRÉCOCE. Boucler sur les paramètres d'abord rendrait un autre
# index dès que deux paramètres correspondent à deux candidats différents — un changement muet de
# comportement. Les boucles ci-dessous restent donc candidat-majeures, dans l'ordre d'origine.
#
# Plutôt qu'un cache (une table mémoïsée demanderait un verrou, et le parallélisme par sujet est
# l'étape suivante), on supprime l'allocation : la comparaison se fait caractère par caractère, en
# sautant les séparateurs et en majuscules, contre un motif « base + chiffres éventuels ». Rien
# n'est construit, donc rien n'est à invalider.

@inline _est_separateur(c::Char) = c == '_' || c == '-' || c == ' ' || c == '.'

# Marqueur « aucun chiffre ». ⚠️ PAS `-1`, et c'est une équivalence exhaustive qui l'a imposé (job
# 1697928, 5 divergences sur 1 920 cas) : l'original construit `"D$(cmt)"`, donc `"D-1"` pour
# cmt = -1, et la compaction RETIRE le tiret — l'ancien code appariait donc `D1`. Un `-1` qui
# signifie « pas de suffixe » collisionne avec cette valeur. Aucun compartiment n'est négatif
# aujourd'hui, mais un marqueur qui peut être une entrée légitime est un défaut qui dort.
const _SANS_SUFFIXE = typemin(Int)

"""Vrai si la forme compactée de `nom` (majuscules, sans `_`, `-`, ` ` ni `.`) égale `base` suivi
des chiffres de `suffixe`. `_SANS_SUFFIXE` signifie « aucun chiffre ». Les chiffres sont ceux de
`abs(suffixe)`, parce que la compaction de l'original retire le signe. N'alloue RIEN : `base` est
parcourue par unité de code (elle est ASCII par construction, ce sont des littéraux du moteur)."""
function _compact_match(nom::AbstractString, base::String, suffixe::Int)
    nb = ncodeunits(base)
    a = suffixe == _SANS_SUFFIXE ? 0 : abs(suffixe)
    nd = suffixe == _SANS_SUFFIXE ? 0 : (a == 0 ? 1 : ndigits(a))
    ib = 1
    id = 1
    for c in nom
        _est_separateur(c) && continue
        u = uppercase(c)
        isascii(u) || return false          # un nom non ASCII ne peut égaler un motif ASCII
        b = UInt8(u)
        if ib <= nb
            codeunit(base, ib) == b || return false
            ib += 1
        elseif id <= nd
            chiffre = UInt8('0') + UInt8((a ÷ 10^(nd - id)) % 10)
            chiffre == b || return false
            id += 1
        else
            return false                    # `nom` est plus long que le motif
        end
    end
    return ib > nb && id > nd               # et pas plus court
end

"""Premier paramètre du modèle correspondant à l'un des motifs, dans l'ORDRE DES MOTIFS."""
function _index_par_motifs(model::NLMEModel, motifs)
    @inbounds for (base, suf) in motifs
        for i in eachindex(model.param_names)
            _compact_match(model.param_names[i], base, suf) && return i
        end
    end
    return nothing
end

function _duration_param_index(model::NLMEModel, cmt::Int)
    # Mêmes motifs, même ORDRE que la liste d'origine : `"D_CMT$(cmt)"` se compacte en
    # `"DCMT<cmt>"`, et `"DUR0"` est la base `DUR` suivie du chiffre 0.
    return _index_par_motifs(model, (
        ("D", cmt), ("DUR", cmt), ("DURATION", cmt), ("TINF", cmt),
        ("DCMT", cmt), ("DURCMT", cmt), ("DURATIONCMT", cmt), ("TINFCMT", cmt),
        ("DUR", _SANS_SUFFIXE), ("DURATION", _SANS_SUFFIXE), ("TINF", _SANS_SUFFIXE),
        ("DUR", 0), ("DURATION", 0), ("TINF", 0),
    ))
end

function _rate_param_index(model::NLMEModel, cmt::Int)
    return _index_par_motifs(model, (
        ("R", cmt), ("RATE", cmt), ("RCMT", cmt), ("RATECMT", cmt),
        ("R", _SANS_SUFFIXE), ("RATE", _SANS_SUFFIXE), ("R", 0), ("RATE", 0),
    ))
end

function _lag_param_index(model::NLMEModel, cmt::Int)
    # `"T_LAG"` se compacte en `"TLAG"`, donc en double du candidat précédent : gardé tel quel pour
    # que la liste reste celle d'origine, et sans effet puisque le premier gagne.
    return _index_par_motifs(model, (
        ("ALAG", cmt), ("TLAG", cmt), ("LAG", cmt),
        ("ALAGCMT", cmt), ("TLAGCMT", cmt), ("LAGCMT", cmt),
        ("ALAG", _SANS_SUFFIXE), ("TLAG", _SANS_SUFFIXE), ("TLAG", _SANS_SUFFIXE), ("LAG", _SANS_SUFFIXE), ("LAGTIME", _SANS_SUFFIXE),
    ))
end

function _event_lag_time(ev::DoseEvent, theta::Vector{Float64}, model::NLMEModel)
    idx = _lag_param_index(model, ev.cmt)
    idx === nothing && return 0.0
    lag = theta[idx]
    isfinite(lag) && lag >= 0.0 ||
        error("Lag parameter $(model.param_names[idx]) must be non-negative and finite")
    return lag
end

function _apply_event_lag(ev::DoseEvent, theta::Vector{Float64}, model::NLMEModel)
    lag = _event_lag_time(ev, theta, model)
    lag <= SMALL && return ev
    return DoseEvent(ev.time + lag, ev.amt, ev.cmt; rate=ev.rate,
                     duration=ev.duration, ii=ev.ii, steady_state=ev.steady_state,
                     ss_backfill=ev.ss_backfill, occasion=ev.occasion,
                     ss_code=ev.ss_code)
end

"""Nombre de doses `RATE = -2` repliées sur un BOLUS faute de paramètre de durée dans la structure.

⚠️ IL COMPTE DES RÉSOLUTIONS D'ÉVÉNEMENT, PAS DES DOSES : le résolveur est appelé à chaque
itération du SAEM, pour chaque sujet et chaque dose. Un 196 162 sur 12 sujets n'est donc pas une
anomalie — c'est la valeur que la version PERDUE écrivait sur ce même cas (ligne
`kb_1cmt_zero_Ffix_single_s10_c1cmt_lag_Ffix_covload.csv`), et la mienne en rend 73 793 sur le même
jeu. Ce qui se lit est son caractère NON NUL, pas sa grandeur.

Remis à zéro au début de chaque ajustement (les DEUX chemins, `fit_saem` et `_fit_saem_iov`) et
publié dans `diagnostics["dosing_fallback_rate_m2"]`. ⚠️ CETTE AFFIRMATION ÉTAIT FAUSSE, ET ELLE L'EST DEVENUE SANS QUE PERSONNE NE LA RELISE. Il était
écrit ici qu'« un `Ref` suffit : le noyau s'ajuste sur un seul fil (il interbloque sous
`Threads.@threads`) ». C'était vrai à l'écriture ; depuis l'optimisation du 2026-10-22, le balayage
MH de `fit_saem` tourne sous `Threads.@spawn` À UNE TÂCHE PAR SUJET, et `_marginal_fils()` vaut
`Threads.nthreads()` par défaut — soit 4 dans 14 des 22 sbatch de ce couloir. Un `+= 1` sur un `Ref`
y est une lecture-modification-écriture concurrente, donc des incréments PERDUS : exactement la
course corrigée le même jour sur `_pas_newton_sans_iov` (`35e3c9ff`), relevée ici en intégrant le
levier (d) de MetaPK, dont le témoin publie précisément ce compteur. Un diagnostic est atomique ou
il est faux : `Threads.Atomic{Int}`."""
const _RATE_M2_BOLUS = Threads.Atomic{Int}(0)

"""Idem pour `RATE = -1` (débit estimé par le modèle), publié dans
`diagnostics["dosing_fallback_rate_m1"]`.

⚠️ CE SECOND COMPTEUR N'EST PAS UNE SYMÉTRIE GRATUITE : les lignes de KB v8 portent les DEUX
colonnes, `dosing_fallback_rate_m1` ET `dosing_fallback_rate_m2` (la première à 0, parce qu'aucun
jeu de ce corpus n'écrit `RATE = -1`). La version perdue traitait donc les deux conventions, et ne
rétablir que `-2` laisserait l'autre branche lever exactement de la même façon au premier jeu qui
l'emploie. C'est le nom d'une colonne d'artefact qui l'a dit — le code, lui, ne le disait plus."""
const _RATE_M1_BOLUS = Threads.Atomic{Int}(0)

function _resolve_event_dosing(ev::DoseEvent, theta::Vector{Float64}, model::NLMEModel)
    # ── LA DURÉE EST UNE HYPOTHÈSE DE MODÈLE, PAS UNE DÉCLARATION DU FICHIER ────────────────────
    # ⚠️ DÉFAUT MESURÉ LE 2026-10-17, ET IL EST DE JUSTESSE AVANT D'ÊTRE DE VITESSE. `RATE = -2`
    # est une convention NONMEM que l'ANALYSTE écrit dans le fichier PARCE QU'il a choisi un modèle
    # d'ordre zéro. Un constructeur automatique qui ESSAIE ce candidat doit faire lui-même ce que
    # l'analyste ferait — sinon le paramètre de durée de la structure n'est jamais appliqué, et le
    # candidat d'ordre zéro est silencieusement un BOLUS avec un paramètre fantôme.
    # Mesuré sur AADAPT : faire varier `DUR` d'un facteur 10 000 (×0,01 à ×100) changeait les
    # prédictions de 0,000e+00 — `DUR` n'était PAS IDENTIFIABLE, et le BIC le pénalisait pour rien.
    # Sur le jeu kb, qui écrit `RATE = -2`, le même facteur change les prédictions de 7 % à 149 %.
    #
    # LA RÈGLE, décidée par le couloir O le 17/10 : quand la STRUCTURE déclare un paramètre de
    # durée pour ce compartiment, et que la dose ne porte NI débit fixé NI durée fixée, la durée de
    # la structure s'applique — c'est l'équivalent interne de `RATE = -2`.
    # ⚠️ ET CE QU'ELLE NE TOUCHE PAS, délibérément : une dose portant un `RATE > 0` ou une durée
    # explicite reste une perfusion à débit CONNU, parce que le fichier y fait autorité. C'est le
    # cas des jeux APOD (RATE 175, 3000, 500 selon le jeu) : leurs candidats d'ordre zéro restent
    # donc dégénérés après cette règle, et c'est voulu — mesuré, aucun n'y est retenu.
    # Une structure SANS paramètre de durée n'est pas concernée du tout.
    if !_is_modeled_rate(ev) && !(isfinite(ev.rate) && ev.rate > 0.0) &&
       !(isfinite(ev.duration) && ev.duration > 0.0) &&
       _duration_param_index(model, ev.cmt) !== nothing
        idx = _duration_param_index(model, ev.cmt)
        duration = theta[idx]
        if isfinite(duration) && duration > 0.0
            resolved = DoseEvent(ev.time, ev.amt, ev.cmt; rate=ev.amt / max(duration, SMALL),
                                 duration=duration, ii=ev.ii, steady_state=ev.steady_state,
                                 ss_backfill=ev.ss_backfill, occasion=ev.occasion,
                                 ss_code=ev.ss_code)
            return _apply_event_lag(resolved, theta, model)
        end
        # Une durée non finie ou nulle ne se corrige pas en silence : on laisse la dose telle
        # quelle, et le repli est le comportement d'avant cette règle.
    end
    !_is_modeled_rate(ev) && return _apply_event_lag(ev, theta, model)
    code = Int(round(ev.rate))
    if code == -2
        idx = _duration_param_index(model, ev.cmt)
        if idx === nothing
            # ── RATE = -2 SUR UNE STRUCTURE SANS PARAMÈTRE DE DURÉE : UN BOLUS, PAS UNE LEVÉE ───
            # `RATE = -2` est une convention NONMEM qui dit « la durée est un paramètre du MODÈLE ».
            # Sur un candidat qui n'en porte aucun, ce n'est donc pas une donnée invalide : c'est
            # une MAUVAISE SPÉCIFICATION, et c'est exactement ce qu'un treillis de structures
            # mesure. Lever ici retire 12 des 16 candidats de toute comparaison sur une vérité
            # d'ordre zéro, pour une raison de dosage que personne ne relit comme telle.
            #
            # ⚠️ CE REPLI EXISTAIT ET A DISPARU DU DÉPÔT. L'en-tête de `kb_v6_fit_one.sbatch` le
            # décrit comme acquis — « RATE=-2 NE LÈVE PLUS … le moteur replie désormais sur un
            # bolus, et le repli est compté dans le KB (`dosing_fallback_rate_m2`) », après
            # 960 ajustements perdus, 47 % des trous du v5 — et ni le repli ni le compteur ne sont
            # dans l'arbre. Mesuré le 2026-10-24 : quatre tâches de reproduction rendent « échec
            # d'ajustement » là où KB v8 porte des lignes CONVERGÉES (1cmt_lag_Ffix sur une vérité
            # 1cmt_zero_Ffix, BIC 13,5709). Troisième capacité de cette campagne dont le code
            # producteur manque, après le bras de covariable de l'ajusteur et l'extension du
            # simulateur. Rétabli ici, avec son compteur.
            #
            # Ce qui continue de lever, délibérément : une durée PRÉSENTE mais nulle ou non finie
            # (juste en dessous). Celle-là est un accident numérique, pas un fait de structure, et
            # la corriger en silence masquerait un θ parti à zéro.
            Threads.atomic_add!(_RATE_M2_BOLUS, 1)
            return _apply_event_lag(
                DoseEvent(ev.time, ev.amt, ev.cmt; rate=0.0, duration=0.0, ii=ev.ii,
                          steady_state=ev.steady_state, ss_backfill=ev.ss_backfill,
                          occasion=ev.occasion, ss_code=ev.ss_code), theta, model)
        end
        duration = theta[idx]
        isfinite(duration) && duration > 0.0 ||
            error("RATE=-2 duration parameter $(model.param_names[idx]) must be positive and finite")
        resolved = DoseEvent(ev.time, ev.amt, ev.cmt; rate=ev.amt / max(duration, SMALL),
                             duration=duration, ii=ev.ii, steady_state=ev.steady_state,
                             ss_backfill=ev.ss_backfill, occasion=ev.occasion,
                             ss_code=ev.ss_code)
        return _apply_event_lag(resolved, theta, model)
    elseif code == -1
        idx = _rate_param_index(model, ev.cmt)
        if idx === nothing
            # Même règle que pour `RATE = -2` ci-dessus, et pour la même raison : une structure
            # sans paramètre de débit n'est pas une donnée invalide, c'est une mauvaise
            # spécification, et le treillis est là pour la mesurer.
            Threads.atomic_add!(_RATE_M1_BOLUS, 1)
            return _apply_event_lag(
                DoseEvent(ev.time, ev.amt, ev.cmt; rate=0.0, duration=0.0, ii=ev.ii,
                          steady_state=ev.steady_state, ss_backfill=ev.ss_backfill,
                          occasion=ev.occasion, ss_code=ev.ss_code), theta, model)
        end
        rate = theta[idx]
        isfinite(rate) && rate > 0.0 ||
            error("RATE=-1 rate parameter $(model.param_names[idx]) must be positive and finite")
        resolved = DoseEvent(ev.time, ev.amt, ev.cmt; rate=rate,
                             duration=ev.amt / max(rate, SMALL), ii=ev.ii,
                             steady_state=ev.steady_state, ss_backfill=ev.ss_backfill,
                             occasion=ev.occasion, ss_code=ev.ss_code)
        return _apply_event_lag(resolved, theta, model)
    end
    error("Unsupported model-estimated RATE code $(ev.rate)")
end

function _event_state(model::NLMEModel, cmt::Int, fallback::Int)
    1 <= cmt <= model.n_states ? cmt : fallback
end

function _advance_generic_ss_cycle!(u::Vector{Float64}, theta::Vector{Float64},
                                    model::NLMEModel, ev::DoseEvent,
                                    dt_max::Float64, t0::Float64)
    active_rate = zeros(model.n_states)
    state = _event_state(model, ev.cmt, model.dose_state)
    t1 = t0 + ev.ii
    if _is_infusion(ev)
        active_rate[state] += ev.rate
        tend = t0 + ev.duration
        _advance!(u, theta, model, t0, tend, dt_max; input_rate=active_rate)
        active_rate[state] -= ev.rate
        abs(active_rate[state]) < 1e-10 && (active_rate[state] = 0.0)
        _advance!(u, theta, model, tend, t1, dt_max; input_rate=active_rate)
    else
        u[state] += ev.amt
        _advance!(u, theta, model, t0, t1, dt_max; input_rate=active_rate)
    end
    return u
end

"""Le cycle d'équilibre de `ev` depuis `t0` (l'instant de la dose), arrêté à `tstop` < `t0 + ii` : ce
qui reste, à `tstop`, de la dose posée à `t0`. Sert à ramener l'état périodique à la PHASE du dossier
d'une dose retardée (voir `predict_subject`, `:ss_dossier`). Une perfusion doit finir avant `tstop`."""
function _advance_partial_ss_cycle!(u::Vector{Float64}, theta::Vector{Float64},
                                    model::NLMEModel, ev::DoseEvent,
                                    dt_max::Float64, t0::Float64, tstop::Float64)
    active_rate = zeros(model.n_states)
    state = _event_state(model, ev.cmt, model.dose_state)
    if _is_infusion(ev)
        active_rate[state] += ev.rate
        tend = t0 + ev.duration
        _advance!(u, theta, model, t0, tend, dt_max; input_rate=active_rate)
        active_rate[state] -= ev.rate
        abs(active_rate[state]) < 1e-10 && (active_rate[state] = 0.0)
        _advance!(u, theta, model, tend, tstop, dt_max; input_rate=active_rate)
    else
        u[state] += ev.amt
        _advance!(u, theta, model, t0, tstop, dt_max; input_rate=active_rate)
    end
    return u
end

function _apply_iterative_generic_ss!(u::Vector{Float64}, active_rate::Vector{Float64},
                                      theta::Vector{Float64}, model::NLMEModel,
                                      ev::DoseEvent, dt_max::Float64;
                                      tol::Float64=0.1 * _ODE_TOL_REL[], max_repeats::Int=500,
                                      min_cycles::Int=3)
    _is_iterative_generic_ss(ev) || return false
    local_u = zeros(model.n_states)
    last_finite_u = copy(local_u)
    # ── PLANCHER DE CYCLES : c'est la convergence qui décide, plus `ss_backfill` ────────────────
    # Avant : `min_repeats = max(ev.ss_backfill, 1)`, donc **au moins 19 cycles** rejoués (défaut
    # `ss_backfill=10`, et 19 depuis l'adaptateur AppJP) même quand l'état d'équilibre était atteint
    # dès le 3ᵉ. Le test de convergence ci-dessous existait mais ne pouvait pas s'exercer avant ce
    # plancher : `ss_backfill` — un simple paramètre de CHARGEMENT des données — imposait le coût
    # d'intégration, alors qu'il ne dit rien de la vitesse à laquelle le système s'équilibre.
    # Le critère `delta/scale <= 1e-8` est autoritatif : au-delà, les cycles supplémentaires ne
    # changent plus l'état que dans le bruit d'arrondi. On garde un petit plancher (3) par prudence,
    # et le plafond `max_repeats` protège les systèmes qui ne s'équilibrent pas.
    min_repeats = clamp(ev.ss_backfill, 1, min_cycles)
    nmax = max(max_repeats, min_repeats)
    cycle_start = ev.time - ev.ii
    converged = false
    # ⚠️ `before` EST ALLOUÉ UNE FOIS, et `delta`/`scale` se calculent en UNE passe sans temporaire.
    # Mesuré le 2026-10-21 (job 1697698, `Profile.Allocs` par cadre) : les trois lignes de cette
    # boucle — `copy(local_u)`, `abs.(local_u .- before)` et les deux `abs.(…)` de `scale` —
    # portaient 66,4 % des allocations restantes du chemin numérique, parce qu'un `copy` et trois
    # diffusions allouent à CHAQUE cycle et que la boucle en fait jusqu'à 500.
    # L'arithmétique est inchangée : `maximum` d'un ensemble fini ne dépend pas de l'ordre, donc
    # la vérification attendue est la BIT-IDENTITÉ.
    before = zeros(model.n_states)
    k_fait = 0
    # ── ACCÉLÉRATION D'ANDERSON SUR LE POINT FIXE PÉRIODIQUE ───────────────────────────────────
    # La boucle résout u* = G(u*), où G intègre UN intervalle de dose. Rejouée telle quelle
    # (itération de Picard), elle converge géométriquement et lentement : mesuré le 2026-10-21,
    # ~200 cycles sur `2cmt_transit_mm_Ffix` et ~36 000 évaluations du second membre par appel.
    # Anderson combine les m derniers résidus pour extrapoler : l'extrapolation elle-même ne coûte
    # AUCUNE évaluation de G, là où la jacobienne par différences finies d'un Newton coûterait n+1
    # intégrations d'intervalle par pas.
    #
    # ⚠️ GARDE-FOU, ET IL A UN PRIX QU'IL FAUT DIRE. Anderson peut DIVERGER : on n'accepte son pas
    # que s'il RÉDUIT le résidu, et le vérifier demande d'évaluer G au candidat. Un cycle qui tente
    # Anderson coûte donc DEUX intégrations d'intervalle au lieu d'une, et le gain n'est réel que si
    # le nombre de cycles tombe de plus de moitié. C'est précisément ce que la référence bornée
    # mesure ; si elle ne le montre pas, l'accélération ne vaut pas son garde-fou.
    # En échange, le pire cas reste Picard : un candidat refusé laisse l'itération d'origine
    # intacte, donc la convergence garantie de l'original n'est jamais perdue.
    #
    # ⚠️ PROFONDEUR BORNÉE PAR LA DIMENSION. Avec m-1 > n colonnes pour n états, le moindre carré
    # est sous-déterminé et `\` rend une solution de norme minimale : une extrapolation que rien
    # ne contraint. On borne donc la profondeur à n (1cmt_lag_mm n'a que DEUX états).
    # ⚠️ ET IL NE TOUCHE PAS LE CRITÈRE D'ARRÊT : `delta/amax <= tol` reste mesuré sur le pas
    # EFFECTIVEMENT retenu, donc ce qu'on accélère est le chemin, pas la définition de l'arrivée.
    prof = min(_ss_anderson_profondeur(), model.n_states)
    hist_x = prof > 0 ? [zeros(model.n_states) for _ in 1:prof] : Vector{Vector{Float64}}()
    hist_f = prof > 0 ? [zeros(model.n_states) for _ in 1:prof] : Vector{Vector{Float64}}()
    nh = 0
    res_prec = Inf
    cand = prof > 0 ? zeros(model.n_states) : Float64[]
    f_cour = prof > 0 ? zeros(model.n_states) : Float64[]
    # Tampons d'Anderson : alloués UNE fois par appel, et non à chaque pas accepté.
    mcol = max(prof - 1, 1)
    dF = prof > 0 ? Matrix{Float64}(undef, model.n_states, mcol) : Matrix{Float64}(undef, 0, 0)
    dX = prof > 0 ? Matrix{Float64}(undef, model.n_states, mcol) : Matrix{Float64}(undef, 0, 0)
    ata = prof > 0 ? Matrix{Float64}(undef, mcol, mcol) : Matrix{Float64}(undef, 0, 0)
    gam = prof > 0 ? zeros(mcol) : Float64[]
    cols = prof > 0 ? zeros(Int, prof) : Int[]
    for k in 1:nmax
        k_fait = k
        copyto!(before, local_u)
        _advance_generic_ss_cycle!(local_u, theta, model, ev, dt_max, cycle_start)
        if all(isfinite, local_u)
            last_finite_u .= local_u
        else
            local_u .= last_finite_u
            break
        end
        delta = 0.0
        amax = 1.0
        @inbounds for i in eachindex(local_u)
            d = abs(local_u[i] - before[i]);  d > delta && (delta = d)
            a = abs(local_u[i]);              a > amax  && (amax = a)
            b = abs(before[i]);               b > amax  && (amax = b)
        end
        if k >= min_repeats && delta / amax <= tol
            converged = true
            break
        end
        if prof > 0
            # résidu du pas courant : f = G(x) - x, avec x = `before` et G(x) = `local_u`
            @inbounds for i in eachindex(f_cour); f_cour[i] = local_u[i] - before[i]; end
            res = delta
            if res < res_prec
                # l'historique ne retient que des pas qui ONT réduit le résidu : nourrir Anderson
                # d'une remontée, c'est lui faire extrapoler le long d'une divergence.
                j = (nh % prof) + 1
                copyto!(hist_x[j], before); copyto!(hist_f[j], f_cour)
                nh += 1
                m = min(nh, prof)
                if m >= 2
                    @inbounds for t in 0:(m-1); cols[t+1] = ((nh - 1 - t) % prof) + 1; end
                    mm = m - 1
                    @inbounds for t in 1:mm, i in 1:model.n_states
                        dF[i, t] = hist_f[cols[t]][i] - hist_f[cols[t+1]][i]
                        dX[i, t] = hist_x[cols[t]][i] - hist_x[cols[t+1]][i]
                    end
                    # Équations normales (dFᵗdF + crête·I) γ = dFᵗf, résolues sur place.
                    tr = 0.0
                    @inbounds for t in 1:mm
                        for v in 1:mm
                            acc = 0.0
                            for i in 1:model.n_states; acc += dF[i, t] * dF[i, v]; end
                            ata[t, v] = acc
                        end
                        acc = 0.0
                        for i in 1:model.n_states; acc += dF[i, t] * f_cour[i]; end
                        gam[t] = acc
                        tr += ata[t, t]
                    end
                    # La crête remplace la robustesse que la QR donnait gratuitement : relative à
                    # l'échelle du système, avec un plancher pour le cas tout-à-zéro.
                    crete = 1e-10 * (tr / mm) + 1e-300
                    @inbounds for t in 1:mm; ata[t, t] += crete; end
                    ok = _resoudre_petit!(ata, gam, mm)
                    if ok
                        @inbounds for i in 1:model.n_states
                            acc = before[i] + f_cour[i]
                            for t in 1:mm; acc -= (dX[i, t] + dF[i, t]) * gam[t]; end
                            cand[i] = acc
                        end
                        if all(isfinite, cand)
                            # GARDE-FOU : on n'adopte le candidat que s'il réduit le résidu.
                            copyto!(before, cand)
                            _advance_generic_ss_cycle!(cand, theta, model, ev, dt_max, cycle_start)
                            if all(isfinite, cand)
                                dcand = 0.0
                                @inbounds for i in eachindex(cand)
                                    d = abs(cand[i] - before[i]); d > dcand && (dcand = d)
                                end
                                if dcand < res
                                    copyto!(local_u, cand)
                                    last_finite_u .= cand
                                    res = dcand
                                    Threads.atomic_add!(_SS_ANDERSON_RETENUS, 1)
                                end
                            end
                        end
                    end
                end
                res_prec = res
            else
                nh = 0; res_prec = Inf      # remontée : on repart de Picard seul
            end
        end
    end
    if _ss_adds_to_current_state(ev)
        u .+= last_finite_u
    else
        u .= last_finite_u
        active_rate .= 0.0
    end
    Threads.atomic_add!(_SS_APPELS, 1)
    Threads.atomic_add!(_SS_CYCLES, k_fait)
    if !converged
        Threads.atomic_add!(_SS_NON_CONVERGES, 1)
        # ⚠️ UN SEUL AVERTISSEMENT PAR AJUSTEMENT, pas un par sujet et par proposition MH : la
        # boucle est appelée des centaines de milliers de fois, et un avertissement par appel
        # noierait le journal — donc ne serait pas lu, donc ne serait pas un avertissement. Le
        # drapeau est remis à zéro par `reset_ss_compteurs!()`, et le CAS atomique le rend juste
        # même sous plusieurs tâches. Le COMPTE, lui, sort dans l'état (`ss_non_converges`).
        if Threads.atomic_cas!(_SS_AVERTI, false, true) == false
            @warn("superposition d'équilibre NON CONVERGÉE : l'état rendu après $(k_fait) " *
                  "cycle(s) n'est PAS un équilibre, et les prédictions des sujets concernés ne " *
                  "sont pas ce qu'elles prétendent. Le compte complet sort dans l'état sous " *
                  "`ss_non_converges` / `ss_appels`. Cause connue (2026-10-21) : absorption à " *
                  "LAG plus élimination de Michaelis-Menten, où le critère n'est atteint à AUCUNE " *
                  "tolérance — vérifier d'abord la faisabilité (débit de dose contre Vmax, " *
                  "invariant 12 du registre B) avant d'incriminer le solveur.",
                  structure = model.name, cycles = k_fait, plafond = nmax, tol = tol)
        end
    end
    return converged
end

function _steady_state_input_summary(subjects::Vector{SubjectData}, model::NLMEModel,
                                     theta::Vector{Float64})
    n_ss = 0
    n_ss_replace = 0
    n_ss_additive = 0
    n_ss_with_ii = 0
    n_ss_infusion = 0
    n_ss_modeled_rate = 0
    n_ss_iterative_eligible = 0
    n_ss_finite_backfill_only = 0
    n_ss_unresolved = 0
    ss_backfill_max = 0
    for subj in subjects
        for ev0 in subj.events
            ev0.steady_state || continue
            n_ss += 1
            _ss_adds_to_current_state(ev0) ? (n_ss_additive += 1) : (n_ss_replace += 1)
            isfinite(ev0.ii) && ev0.ii > 0.0 && (n_ss_with_ii += 1)
            _is_modeled_rate(ev0) && (n_ss_modeled_rate += 1)
            ss_backfill_max = max(ss_backfill_max, ev0.ss_backfill)
            ev = try
                _resolve_event_dosing(ev0, theta, model)
            catch
                n_ss_unresolved += 1
                continue
            end
            _is_infusion(ev) && (n_ss_infusion += 1)
            if _is_iterative_generic_ss(ev)
                n_ss_iterative_eligible += 1
            else
                n_ss_finite_backfill_only += 1
            end
        end
    end
    status = n_ss == 0 ? "none" :
             n_ss_unresolved > 0 ? "unresolved" :
             n_ss_finite_backfill_only > 0 ? "finite_backfill" :
             "iterative_or_exact"
    return Dict{String,Any}(
        "steady_state_status" => status,
        "n_steady_state_events" => n_ss,
        "n_steady_state_replace_events" => n_ss_replace,
        "n_steady_state_additive_events" => n_ss_additive,
        "n_steady_state_with_ii" => n_ss_with_ii,
        "n_steady_state_infusion_events" => n_ss_infusion,
        "n_steady_state_modeled_rate_events" => n_ss_modeled_rate,
        "n_steady_state_iterative_eligible" => n_ss_iterative_eligible,
        "n_steady_state_finite_backfill_only" => n_ss_finite_backfill_only,
        "n_steady_state_unresolved" => n_ss_unresolved,
        "ss_backfill_max" => ss_backfill_max,
    )
end

function _lag_time_input_summary(subjects::Vector{SubjectData}, model::NLMEModel,
                                 theta::Vector{Float64})
    n_events = 0
    n_lagged = 0
    n_unresolved = 0
    lag_max = 0.0
    has_lag_param = any(_lag_param_index(model, e.cmt) !== nothing
                        for subj in subjects for e in subj.events)
    for subj in subjects
        for ev in subj.events
            n_events += 1
            lag = try
                _event_lag_time(ev, theta, model)
            catch
                n_unresolved += 1
                continue
            end
            if lag > SMALL
                n_lagged += 1
                lag_max = max(lag_max, lag)
            end
        end
    end
    status = n_unresolved > 0 ? "unresolved" :
             n_lagged > 0 ? "present" :
             has_lag_param ? "parameter_zero_or_absent" :
             "none"
    return Dict{String,Any}(
        "lag_time_status" => status,
        "has_lag_time" => Int(n_lagged > 0),
        "has_lag_parameter" => Int(has_lag_param),
        "n_lagged_dose_events" => n_lagged,
        "n_lag_time_events" => n_events,
        "n_lag_time_unresolved" => n_unresolved,
        "lag_time_max" => n_lagged == 0 ? 0.0 : lag_max,
    )
end

function _occasion_covariate_summary(subjects::Vector{SubjectData})
    cov_names = Set{String}()
    for subj in subjects
        foreach(name -> push!(cov_names, name), keys(subj.covariates))
        for covs in values(subj.occasion_covariates)
            foreach(name -> push!(cov_names, name), keys(covs))
        end
        foreach(name -> push!(cov_names, name), keys(subj.time_covariates))
    end
    n_occ_covariates = 0
    n_varying = 0
    max_range = 0.0
    n_time_covariates = 0
    n_time_varying = 0
    max_time_range = 0.0
    for name in cov_names
        has_occ = false
        varying = false
        has_time = false
        time_varying = false
        for subj in subjects
            vals = Float64[]
            for covs in values(subj.occasion_covariates)
                if haskey(covs, name) && isfinite(covs[name])
                    push!(vals, covs[name])
                    has_occ = true
                end
            end
            if length(vals) >= 2
                r = maximum(vals) - minimum(vals)
                max_range = max(max_range, r)
                r > 1e-8 && (varying = true)
            end
            time_vals_by_occ = Dict{Int,Vector{Float64}}()
            for (_t, occ, val) in get(subj.time_covariates, name,
                                      Tuple{Float64,Int,Float64}[])
                if isfinite(val)
                    push!(get!(time_vals_by_occ, occ, Float64[]), val)
                    has_time = true
                end
            end
            for vals_t in values(time_vals_by_occ)
                if length(vals_t) >= 2
                    r = maximum(vals_t) - minimum(vals_t)
                    max_time_range = max(max_time_range, r)
                    r > 1e-8 && (time_varying = true)
                end
            end
        end
        has_occ && (n_occ_covariates += 1)
        varying && (n_varying += 1)
        has_time && (n_time_covariates += 1)
        time_varying && (n_time_varying += 1)
    end
    return Dict{String,Any}(
        "n_covariates_loaded" => length(cov_names),
        "n_occasion_covariates" => n_occ_covariates,
        "n_occasion_varying_covariates" => n_varying,
        "has_occasion_varying_covariates" => Int(n_varying > 0),
        "max_occasion_covariate_range" => isempty(cov_names) ? NaN : max_range,
        "n_time_covariates" => n_time_covariates,
        "n_time_varying_covariates" => n_time_varying,
        "has_time_varying_covariates" => Int(n_time_varying > 0),
        "max_time_covariate_range" => isempty(cov_names) ? NaN : max_time_range,
    )
end

function _volume_index_for_state(model::NLMEModel, state::Int)
    if state == model.obs_state
        idx = findfirst(==("V"), model.param_names)
        idx !== nothing && return idx
    end
    for candidate in ("V$(state)", "V_CMT$(state)", "VOL$(state)")
        idx = findfirst(==(candidate), model.param_names)
        idx !== nothing && return idx
    end
    if state != model.obs_state
        idx = findfirst(==("VP"), model.param_names)
        idx !== nothing && return idx
    end
    return findfirst(==("V"), model.param_names)
end

function _prediction_from_state(model::NLMEModel, theta::Vector{Float64},
                                state_amount::Float64, state::Int=model.obs_state)
    vidx = _volume_index_for_state(model, state)
    vidx === nothing && return max(state_amount, SMALL)
    return max(state_amount / max(theta[vidx], SMALL), SMALL)
end

"""Le nom sous lequel DISPATCHER vers une forme close : sans sa longueur de chaîne.

⚠️ C'EST LA CAUSE DU FACTEUR ~41 ENTRE `base_v11` ET `base_v12`, et elle tenait à une correspondance
exacte. `predict_subject` choisissait ses formes closes par `model.name in (…)` à SEPT endroits, et
aucun ne dépouillait un suffixe. Or la recherche de longueur nomme la longueur retenue dans la
structure (`2cmt_transit_Ffix_n4`) — par conception, pour qu'elle puisse varier dans un même run.
Conséquence mesurée le 2026-10-20 :
  · v11, `2cmt_transit_Ffix` → clé de la table → built-in « two_cmt_transit » → DANS la liste →
    forme close → **70 s** par ajustement, l'ordre de grandeur de Monolix ;
  · v12, `2cmt_transit_Ffix_n4` → nom suffixé → grammaire → « 2cmt_transit_Ffix_n4 » → PAS dans la
    liste → chemin numérique → **~2 880 s** par graine, sans convergence.
Le moteur n'était donc pas lent : il n'ATTEIGNAIT plus sa forme close dès qu'on nommait la longueur.

Aucun nom des sept listes ne se termine par `_n<chiffres>`, donc le dépouillement ne peut pas
rapprocher deux structures distinctes."""
_nom_dispatch(nom::AbstractString) = replace(String(nom), r"_n\d+$" => "")

# ── LES SEPT LISTES DU DISPATCH, NOMMÉES UNE FOIS, ET LEUR UNION DÉRIVÉE ───────────────────────
# Elles étaient écrites EN LITTÉRAL dans les sept branches de `predict_subject`. Les nommer permet
# de répondre à une question qu'on ne pouvait pas poser : « ce modèle peut-il atteindre une forme
# close, pour UN sujet quelconque et UN θ quelconque ? »
#
# ⚠️ L'UNION EST DÉRIVÉE DES SEPT, PAS RECOPIÉE. Une union recopiée dériverait dès qu'on ajoute un
# nom à une branche, et c'est exactement le défaut que ce dépôt a payé quatre fois le 2026-10-31
# (une bande de volume dupliquée, trois « gardes » comparant des littéraux). Ajouter un nom à une
# branche l'ajoute à l'union PAR CONSTRUCTION.
const CF_1CMT_IV      = ("one_cmt_iv", "one_cmt_iv_duration", "one_cmt_iv_dur", "one_cmt_iv_rate")
const CF_1CMT_ORAL    = ("one_cmt_oral", "one_cmt_oral_lag", "one_cmt_oral_tlag", "one_cmt_oral_alag")
const CF_1CMT_TRANSIT = ("one_cmt_oral_transit", "one_cmt_transit", "one_cmt_transit_absorption")
const CF_2CMT_TRANSIT = ("two_cmt_oral_transit", "two_cmt_transit", "two_cmt_transit_absorption")
const CF_2CMT_PERF    = ("two_cmt_iv_duration", "two_cmt_iv_dur", "two_cmt_iv")
const CF_2CMT_BOLUS   = ("two_cmt_iv",)
const CF_2CMT_ORAL    = ("two_cmt_oral", "two_cmt_oral_lag", "two_cmt_oral_tlag", "two_cmt_oral_alag")
const NOMS_A_FORME_CLOSE = (CF_1CMT_IV..., CF_1CMT_ORAL..., CF_1CMT_TRANSIT..., CF_2CMT_TRANSIT...,
                            CF_2CMT_PERF..., CF_2CMT_BOLUS..., CF_2CMT_ORAL...)

"""`true` quand AUCUNE forme close n'existe pour ce modèle : il passe donc CERTAINEMENT par
l'intégrateur, pour TOUT sujet et TOUT θ.

⚠️ CE TEST EST VOLONTAIREMENT CONSERVATEUR, et il faut comprendre dans quel sens. Atteindre une
forme close dépend de CINQ conditions, dont TROIS ne sont pas statiques : `model.ude === nothing` et
le nom de dispatch le sont, mais `isempty(subj.reset_times)` et `all(e -> !_is_infusion(e), events)`
sont PAR SUJET, et la dégénérescence (`closed === nothing`, racine double, ka confondu avec α ou β)
est PAR POINT θ. On ne peut donc pas savoir d'avance qu'un modèle linéaire atteindra sa forme close.
Mais on peut savoir qu'un modèle N'EN A AUCUNE : vérifié par énumération le 2026-10-31, les 21 noms
des sept listes sont tous linéaires et AUCUN ne contient `mm`. Un modèle MM ou UDE est donc sur
l'intégrateur avec certitude.
Conséquence : un linéaire qui RETOMBE sur l'intégrateur (perfusion, reset, θ dégénéré) rend `false`
ici. C'est un gain MANQUÉ, jamais une décision fausse — et c'est le seul sens acceptable pour un
test qui gouverne une politique de parallélisme."""
_certainement_edo(model) = model.ude !== nothing ||
                           !(_nom_dispatch(model.name) in NOMS_A_FORME_CLOSE)

function predict_subject(model::NLMEModel, theta::Vector{Float64}, subj::SubjectData;
                         dt_max::Float64=0.05)
    events = [_resolve_event_dosing(e, theta, model) for e in subj.events]
    if model.ude === nothing && isempty(subj.reset_times) &&
       all(e -> !_is_infusion(e) || !e.steady_state || _is_exact_ss_infusion(e), events) &&
       _nom_dispatch(model.name) in CF_1CMT_IV
        return _predict_one_cmt_iv(theta, model, subj, events)
    elseif model.ude === nothing && isempty(subj.reset_times) &&
           all(e -> !_is_infusion(e), events) &&
           _nom_dispatch(model.name) in CF_1CMT_ORAL
        return _predict_one_cmt_oral(theta, model, subj, events)
    end
    # ── Deux compartiments : même dichotomie que ci-dessus ────────────────────
    # Le linéaire passe en forme close (facteur ~1800 mesuré sur un fit à l'équilibre) ; le MM, la
    # perfusion d'ordre 0, le transit et l'UDE restent numériques. Le repli est EXPLICITE : si la
    # forme close est dégénérée (racine double, ka confondu avec α ou β), la fonction renvoie
    # `nothing` et l'on poursuit vers le RK4 plutôt que de rendre une valeur fausse en silence.
    # Chaîne de transit (linéaire) : la dose unique passe en forme close, l'équilibre reste numérique.
    if model.ude === nothing && isempty(subj.reset_times) && all(e -> !_is_infusion(e), events)
        if _nom_dispatch(model.name) in CF_1CMT_TRANSIT
            closed = _predict_one_cmt_transit(theta, model, subj, events)
            closed === nothing || return closed
        elseif _nom_dispatch(model.name) in CF_2CMT_TRANSIT
            closed = _predict_two_cmt_transit(theta, model, subj, events)
            closed === nothing || return closed
        end
    end
    # Perfusion d'ordre 0 à deux compartiments (le 1-cmt est déjà couvert plus haut).
    # `two_cmt_iv` y est aussi : quand la perfusion est DONNÉE par le fichier (RATE/TINF), ses
    # événements sont des perfusions au même titre que celles d'un modèle à durée estimée, et la
    # même forme close s'applique. Elle n'était atteignable que pour `two_cmt_iv_duration` ; le
    # 2-cmt à durée connue tombait dans l'ODE. Mesuré sur la vancomycine MIMIC (100 sujets,
    # 1 064 perfusions) : 6,2 s par itération SAEM en ODE — un seul ajustement dépassait le plafond
    # de 30 min avant même le multistart — contre un écart relatif max de 4e-5 et un facteur 611
    # sur les 100 sujets pour la forme close. La forme close refuse d'elle-même (`nothing`) toute
    # dose sans durée finie, et l'ODE reprend : un jeu mêlant bolus et perfusions reste correct.
    if model.ude === nothing && isempty(subj.reset_times) &&
       _nom_dispatch(model.name) in CF_2CMT_PERF &&
       all(e -> _is_infusion(e), events)
        closed = _predict_two_cmt_infusion(theta, model, subj, events)
        closed === nothing || return closed
    end
    if model.ude === nothing && isempty(subj.reset_times) && all(e -> !_is_infusion(e), events)
        if _nom_dispatch(model.name) in CF_2CMT_BOLUS
            closed = _predict_two_cmt_iv(theta, model, subj, events)
            closed === nothing || return closed
        elseif _nom_dispatch(model.name) in CF_2CMT_ORAL
            closed = _predict_two_cmt_oral(theta, model, subj, events)
            closed === nothing || return closed
        end
    end
    # La priorité est un Float64 pour que `:ss_dossier` (−0,5) passe APRÈS une réinitialisation (−1) et
    # AVANT toute dose (0) au même instant, sans égalité : sur une égalité, l'ordre tiendrait à la
    # stabilité du tri, que `sort!` ne garantit pas par contrat (B). Les sortes existantes gardent leur
    # ordre, donc leurs prédictions, au bit.
    timeline = Tuple{Float64,Float64,Symbol,Int}[]
    for (i, time) in enumerate(subj.reset_times)
        push!(timeline, (time, -1, :reset, i))
    end
    for (i, e) in enumerate(events)
        if e.steady_state && isfinite(e.ii) && e.ii > 0.0 && !_is_iterative_generic_ss(e)
            for k in e.ss_backfill:-1:1
                tss = e.time - k * e.ii
                if _is_infusion(e)
                    push!(timeline, (tss, 0, :infusion_start, i))
                    push!(timeline, (tss + e.duration, 1, :infusion_end, i))
                else
                    push!(timeline, (tss, 0, :dose, i))
                end
            end
        end
        if _is_infusion(e)
            push!(timeline, (e.time, 0, :infusion_start, i))
            push!(timeline, (e.time + e.duration, 1, :infusion_end, i))
        else
            push!(timeline, (e.time, 0, :dose, i))
        end
    end
    # ── UNE DOSE D'ÉQUILIBRE RETARDÉE POSE SON ÉTAT AU DOSSIER, PAS À L'ARRIVÉE ─────────────────
    # `_resolve_event_dosing` déplace la dose à `t + TLAG` (`_apply_event_lag`) et l'équilibre n'était
    # posé qu'à cet instant : sur [t, t + TLAG), la boucle prédisait depuis `u = 0`, alors qu'à
    # l'équilibre il y reste la queue de la dose retardée PRÉCÉDENTE (mesuré 2026-10-25, MetaPK,
    # job 1700837 : 1e-9 au lieu de la vallée sur latence × MM, 12 cases sur 12, et 16 % des
    # observations des plans riches à l'équilibre dans cette fenêtre). L'état à la phase du dossier
    # vaut, par périodicité, l'état pré-dose P de `t + TLAG`, dose posée, avancé de `ii − TLAG` (B).
    # La RÉINITIALISATION appartient au dossier : à l'arrivée, la dose s'AJOUTE à l'état avancé depuis
    # t, sans reposer l'équilibre. Reposer P à `t + TLAG` aurait gardé l'identité au bit après TLAG,
    # mais effaçait toute dose arrivée dans [t, t + TLAG) — l'ancien code aussi (MetaPK, 2026-10-25).
    # L'écart à l'ancien après TLAG est le résidu de point fixe de P (≤ 4,1e-6 relatif mesuré, sous la
    # tolérance du solveur). Sans latence (lag ≤ SMALL, événement inchangé), rien ne change ; une
    # latence ≥ ii, ou une perfusion qui court encore au dossier, garde l'ancien comportement.
    ss_au_dossier = Set{Int}()
    for (i, e) in enumerate(events)
        lag = e.time - subj.events[i].time
        if _is_iterative_generic_ss(e) && lag > SMALL && lag < e.ii &&
           (!_is_infusion(e) || e.duration <= e.ii - lag)
            push!(timeline, (subj.events[i].time, -0.5, :ss_dossier, i))
        end
    end
    for (i, o) in enumerate(subj.observations); push!(timeline, (o.time, 2, :obs, i)); end
    sort!(timeline, by=x -> (x[1], x[2]))
    u = zeros(model.n_states)
    active_rate = zeros(model.n_states)
    out = fill(NaN, length(subj.observations))
    tprev = isempty(timeline) ? 0.0 : timeline[1][1]
    for (time, _priority, kind, idx) in timeline
        _advance!(u, theta, model, tprev, time, dt_max; input_rate=active_rate)
        if kind === :reset
            u .= 0.0
            active_rate .= 0.0
        elseif kind === :ss_dossier
            ev = events[idx]
            p = zeros(model.n_states)
            _apply_iterative_generic_ss!(p, zeros(model.n_states), theta, model, ev, dt_max)
            push!(ss_au_dossier, idx)
            s = _advance_partial_ss_cycle!(copy(p), theta, model, ev, dt_max, ev.time - ev.ii, time)
            if _ss_adds_to_current_state(ev)
                u .+= s
            else
                u .= s
                active_rate .= 0.0
            end
        elseif kind === :dose
            # une dose retardée dont l'équilibre est posé depuis son dossier arrive et s'AJOUTE
            !(idx in ss_au_dossier) && events[idx].steady_state &&
                _apply_iterative_generic_ss!(u, active_rate, theta, model, events[idx], dt_max)
            state = _event_state(model, events[idx].cmt, model.dose_state)
            u[state] += events[idx].amt
        elseif kind === :infusion_start
            !(idx in ss_au_dossier) && events[idx].steady_state &&
                _apply_iterative_generic_ss!(u, active_rate, theta, model, events[idx], dt_max)
            state = _event_state(model, events[idx].cmt, model.dose_state)
            active_rate[state] += events[idx].rate
        elseif kind === :infusion_end
            state = _event_state(model, events[idx].cmt, model.dose_state)
            active_rate[state] -= events[idx].rate
            abs(active_rate[state]) < 1e-10 && (active_rate[state] = 0.0)
        else
            state = _event_state(model, subj.observations[idx].cmt, model.obs_state)
            out[idx] = _prediction_from_state(model, theta, u[state], state)
        end
        tprev = time
    end
    return out
end

function _iv_infusion_contribution(ev::DoseEvent, dt::Float64, cl::Float64, v::Float64)
    ke = max(cl / max(v, SMALL), SMALL)
    r_over_ke = ev.rate / ke
    if _is_exact_ss_infusion(ev)
        denom = max(1.0 - exp(-ke * ev.ii), SMALL)
        trough = r_over_ke * (1.0 - exp(-ke * ev.duration)) *
                 exp(-ke * (ev.ii - ev.duration)) / denom
        if dt <= ev.duration
            amount = trough * exp(-ke * dt) + r_over_ke * (1.0 - exp(-ke * dt))
        else
            end_amount = trough * exp(-ke * ev.duration) +
                         r_over_ke * (1.0 - exp(-ke * ev.duration))
            amount = end_amount * exp(-ke * (dt - ev.duration))
        end
    elseif dt <= ev.duration
        amount = r_over_ke * (1.0 - exp(-ke * dt))
    else
        amount = r_over_ke * (1.0 - exp(-ke * ev.duration)) *
                 exp(-ke * (dt - ev.duration))
    end
    return amount / max(v, SMALL)
end

function _latest_replacing_ss_time(events::Vector{DoseEvent}, obs_time::Float64)
    cutoff = -Inf
    for ev in events
        if _ss_replaces_current_state(ev) && ev.time <= obs_time + 1e-9
            cutoff = max(cutoff, ev.time)
        end
    end
    return cutoff
end

"""Décalage temporel d'une observation par rapport à une dose, en tenant compte de l'ÉTAT D'ÉQUILIBRE.

⚠️ À l'équilibre, le profil est PÉRIODIQUE de période `II`. Un temps situé AVANT la latence de la
dose courante n'est donc pas « avant le début » : il appartient à la fin de l'intervalle PRÉCÉDENT,
et la concentration y est non nulle — c'est le produit des doses passées.

Le code renvoyait `nothing` (contribution nulle) dès que `dt < 0`, ce qui donnait une concentration
NULLE avant la latence à l'équilibre. Confronté à mrgsolve (2026-08-02, KA=1,1 CL=5 V=50 TLAG=0,8,
II=24) :

    t          0,25     0,50     0,75  |  1,00     1,50    ...   23,50
    mrgsolve  0,2319   0,2262   0,2206 | 0,6060   1,2373   ...  0,2500
    saemude   0        0        0      | 0,6060   1,2373   ...  0,2500

Identiques après la latence, nuls avant. mrgsolve a raison, et sa propre cohérence le montre :
C(23,5)=0,250 décroît vers C(0,25)=0,232 de l'intervalle suivant. Le repliage `mod(dt, II)` rétablit
la périodicité. Coût de ce défaut : les jeux à l'équilibre avec latence donnaient KA −54 % et
TLAG −66 % en récupération, le moteur déformant l'absorption pour compenser un zéro qu'il imposait.

Renvoie `nothing` si l'observation précède réellement la dose (hors équilibre)."""
@inline function _dose_elapsed(obs_time::Float64, ev::DoseEvent)
    dt = obs_time - ev.time
    # ⚠️ ON NE REPLIE QUE LES TEMPS NÉGATIFS, et la nuance est la sémantique NONMEM de `SS=1` :
    # cet indicateur fixe l'ÉTAT INITIAL à l'instant de la dose ; ensuite le système évolue
    # LIBREMENT, aucune dose supplémentaire n'étant administrée sans `ADDL`. Un temps postérieur à
    # l'intervalle (t=13 pour II=12) décroît donc, il ne revient PAS au début du cycle — replier
    # `mod(13,12)=1` serait faux, et le test `ss_iv` du moteur (runtests.jl:1109) le vérifie.
    # En revanche un temps ANTÉRIEUR à la dose (cas de la latence : obs à 0,25 pour une dose
    # latencée à 0,8) appartient bien à la fin du cycle précédent : `mod(−0,55, 24) = 23,45`.
    if dt < 0 && ev.steady_state && isfinite(ev.ii) && ev.ii > 0.0
        return mod(dt, ev.ii)
    end
    return dt >= 0 ? dt : nothing
end

function _predict_one_cmt_iv(theta, model::NLMEModel, subj::SubjectData,
                             events::Vector{DoseEvent}=subj.events)
    cl = theta[findfirst(==("CL"), model.param_names)]
    v = theta[findfirst(==("V"), model.param_names)]
    ke = cl / max(v, SMALL)
    out = Float64[]
    for obs in subj.observations
        c = 0.0
        ss_reset_time = _latest_replacing_ss_time(events, obs.time)
        for ev in events
            ev.time < ss_reset_time - 1e-9 && continue
            dt_ = _dose_elapsed(obs.time, ev)
            if dt_ !== nothing
                dt = dt_
                if _is_infusion(ev)
                    c += _iv_infusion_contribution(ev, dt, cl, v)
                elseif _is_exact_ss_bolus(ev)
                    denom = max(1.0 - exp(-ke * ev.ii), SMALL)
                    c += ev.amt / max(v, SMALL) * exp(-ke * dt) / denom
                else
                    c += ev.amt / max(v, SMALL) * exp(-ke * dt)
                end
            end
        end
        push!(out, max(c, SMALL))
    end
    return out
end

function _predict_one_cmt_oral(theta, model::NLMEModel, subj::SubjectData,
                               events::Vector{DoseEvent}=subj.events)
    ka = theta[findfirst(==("KA"), model.param_names)]
    cl = theta[findfirst(==("CL"), model.param_names)]
    v = theta[findfirst(==("V"), model.param_names)]
    ke = cl / max(v, SMALL)
    out = Float64[]
    for obs in subj.observations
        c = 0.0
        ss_reset_time = _latest_replacing_ss_time(events, obs.time)
        for ev in events
            ev.time < ss_reset_time - 1e-9 && continue
            dt_ = _dose_elapsed(obs.time, ev)
            if dt_ !== nothing
                dt = dt_
                if _is_exact_ss_bolus(ev)
                    if abs(ka - ke) < 1e-6
                        r = exp(-ke * ev.ii)
                        denom = max(1.0 - r, SMALL)
                        tail = exp(-ke * dt) * (dt / denom + ev.ii * r / denom^2)
                        c += ev.amt * ka / max(v, SMALL) * tail
                    else
                        denom_ke = max(1.0 - exp(-ke * ev.ii), SMALL)
                        denom_ka = max(1.0 - exp(-ka * ev.ii), SMALL)
                        c += ev.amt * ka / (v * (ka - ke)) *
                             (exp(-ke * dt) / denom_ke - exp(-ka * dt) / denom_ka)
                    end
                elseif abs(ka - ke) < 1e-6
                    c += ev.amt / max(v, SMALL) * ka * dt * exp(-ke * dt)
                else
                    c += ev.amt * ka / (v * (ka - ke)) * (exp(-ke * dt) - exp(-ka * dt))
                end
            end
        end
        push!(out, max(c, SMALL))
    end
    return out
end

# ─────────────────────────────────────────────────────────────────────────────
# FORMES CLOSES À DEUX COMPARTIMENTS.
#
# POURQUOI. `predict_subject` routait déjà `one_cmt_iv*` et `one_cmt_oral*` vers une solution
# analytique, mais tout le 2-compartiments retombait sur le RK4 à pas fixe. Mesuré le 2026-07-25 :
# un fit `two_cmt_oral` à l'état d'équilibre coûte **4778 s** contre **2,6 s** pour son homologue
# 1-compartiment — un facteur ~1800 qui ne vient PAS du modèle mais du chemin numérique. C'est ce
# qui rendait le KB structurel infaisable (~1700 h-cœur).
#
# C'est aussi la dichotomie des moteurs de référence : Monolix résout par forme close « quand une
# solution analytique existe, sinon intègre numériquement » ; NONMEM sépare ADVAN1-4 (analytiques)
# d'ADVAN6/8/13 (numériques) ; nlmixr2/rxode2 fait de même. Le linéaire est analytique, le
# Michaelis-Menten ne l'est pas.
#
# CE QUI EST COUVERT ICI : disposition bi-exponentielle avec entrée en bolus (IV) ou absorption
# d'ordre 1 (orale), y compris le TEMPS DE LATENCE (déjà appliqué en amont par `_apply_event_lag`,
# donc `ev.time` le porte) et l'ÉTAT D'ÉQUILIBRE EXACT (chaque terme exponentiel reçoit son facteur
# de série géométrique `1/(1-e^{-λ·II})`, au lieu de rejouer 19 doses).
# NON couvert, et volontairement laissé au numérique : perfusion d'ordre 0, chaîne de transit,
# élimination Michaelis-Menten, UDE. Ces cas retombent sur le RK4 — le routage les exclut.
#
# SÉCURITÉ. Les formules ont des dénominateurs qui s'annulent quand deux constantes de vitesse
# coïncident (α≈β racine double, ou ka≈α/β). Plutôt que d'y appliquer un ε arbitraire qui rendrait
# une valeur fausse en silence, on renvoie `nothing` et l'appelant retombe sur l'intégration
# numérique — un repli explicite, jamais une réponse plausible mais fausse.
# ─────────────────────────────────────────────────────────────────────────────

"""Constantes de disposition bicompartimentale : `(V, k21, α, β)`, ou `nothing` si dégénéré.

α et β sont les valeurs propres (α ≥ β > 0) de la matrice de disposition, racines de
`λ² − (k10+k12+k21)·λ + k10·k21 = 0`. Le discriminant est positif pour des vitesses physiques ; il
ne s'annule qu'à la racine double, cas où la forme close ci-dessous n'est plus valable."""
function _two_cmt_disposition(theta::Vector{Float64}, model::NLMEModel)
    icl = findfirst(==("CL"), model.param_names)
    iq  = findfirst(==("Q"), model.param_names)
    iv  = findfirst(==("V"), model.param_names)
    ivp = findfirst(==("VP"), model.param_names)
    (icl === nothing || iq === nothing || iv === nothing || ivp === nothing) && return nothing
    cl, q, v, vp = theta[icl], theta[iq], theta[iv], theta[ivp]
    (isfinite(cl) && isfinite(q) && isfinite(v) && isfinite(vp)) || return nothing
    (v > SMALL && vp > SMALL) || return nothing
    k10 = cl / v; k12 = q / v; k21 = q / vp
    (isfinite(k10) && isfinite(k12) && isfinite(k21)) || return nothing
    s = k10 + k12 + k21
    disc = s * s - 4.0 * k10 * k21
    disc > 1e-12 || return nothing              # racine double : hors du domaine de validité
    r = sqrt(disc)
    alpha = 0.5 * (s + r)
    beta  = 0.5 * (s - r)
    (beta > SMALL && (alpha - beta) > 1e-9) || return nothing
    return (v, k21, alpha, beta)
end

"""Facteur d'accumulation à l'état d'équilibre pour un terme `e^{-λt}` : `1/(1-e^{-λ·II})`.

C'est la somme de la série géométrique des doses passées — l'équivalent EXACT du rejeu de doses,
en une opération au lieu de `ss_backfill` cycles d'intégration."""
@inline _ss_factor(lambda::Float64, ii::Float64) =
    1.0 / max(1.0 - exp(-lambda * ii), SMALL)

"""Les formes closes ci-dessous ne décrivent QUE le compartiment central.

Si un enregistrement observe un autre compartiment (le périphérique, `DVID=2`), il faut retomber sur
l'intégration numérique : le périphérique suit `A₂(t) = D·k12/(α−β)·(e^{−βt} − e^{−αt})`, qui MONTE
puis redescend, alors que le central décroît. Renvoyer la concentration centrale pour une
observation périphérique donnerait une valeur plausible et fausse — c'est précisément ce que le test
`two_iv` du moteur (runtests.jl:347, `pred[4] > pred[2]`) a détecté.
Extension possible plus tard ; en attendant, repli explicite."""
_obs_all_on_central(model::NLMEModel, subj::SubjectData) =
    all(o -> o.cmt == model.obs_state, subj.observations)

"""Bolus IV dans un modèle à deux compartiments — forme close, équilibre exact inclus."""
function _predict_two_cmt_iv(theta, model::NLMEModel, subj::SubjectData,
                             events::Vector{DoseEvent}=subj.events)
    _obs_all_on_central(model, subj) || return nothing
    disp = _two_cmt_disposition(theta, model)
    disp === nothing && return nothing
    v, k21, alpha, beta = disp
    out = Float64[]
    for obs in subj.observations
        c = 0.0
        ss_reset_time = _latest_replacing_ss_time(events, obs.time)
        for ev in events
            ev.time < ss_reset_time - 1e-9 && continue
            dt_ = _dose_elapsed(obs.time, ev)
            dt_ === nothing && continue
            dt = dt_
            # Résidus de la décomposition en fractions simples ; ils somment à 1 en t=0.
            ca = (k21 - alpha) / (beta - alpha)
            cb = (k21 - beta) / (alpha - beta)
            if _is_exact_ss_bolus(ev)
                c += ev.amt / v * (ca * exp(-alpha * dt) * _ss_factor(alpha, ev.ii) +
                                   cb * exp(-beta * dt) * _ss_factor(beta, ev.ii))
            else
                c += ev.amt / v * (ca * exp(-alpha * dt) + cb * exp(-beta * dt))
            end
        end
        push!(out, max(c, SMALL))
    end
    return out
end

"""Absorption d'ordre 1 vers un modèle à deux compartiments — forme close, équilibre exact inclus.

Trois exponentielles (α, β, ka). Si `ka` coïncide avec α ou β, les résidus divergent : on renvoie
`nothing` pour retomber sur l'intégration numérique plutôt que de rendre une valeur fausse."""
function _predict_two_cmt_oral(theta, model::NLMEModel, subj::SubjectData,
                               events::Vector{DoseEvent}=subj.events)
    _obs_all_on_central(model, subj) || return nothing
    disp = _two_cmt_disposition(theta, model)
    disp === nothing && return nothing
    v, k21, alpha, beta = disp
    ika = findfirst(==("KA"), model.param_names)
    ika === nothing && return nothing
    ka = theta[ika]
    (isfinite(ka) && ka > SMALL) || return nothing
    # Dénominateurs de la décomposition : ka doit être distinct des deux valeurs propres.
    (abs(ka - alpha) > 1e-9 && abs(ka - beta) > 1e-9) || return nothing
    out = Float64[]
    for obs in subj.observations
        c = 0.0
        ss_reset_time = _latest_replacing_ss_time(events, obs.time)
        for ev in events
            ev.time < ss_reset_time - 1e-9 && continue
            dt_ = _dose_elapsed(obs.time, ev)
            dt_ === nothing && continue
            dt = dt_
            ca = (k21 - alpha) / ((ka - alpha) * (beta - alpha))
            cb = (k21 - beta) / ((ka - beta) * (alpha - beta))
            ck = (k21 - ka) / ((alpha - ka) * (beta - ka))
            coef = ev.amt * ka / v
            if _is_exact_ss_bolus(ev)
                c += coef * (ca * exp(-alpha * dt) * _ss_factor(alpha, ev.ii) +
                             cb * exp(-beta * dt) * _ss_factor(beta, ev.ii) +
                             ck * exp(-ka * dt) * _ss_factor(ka, ev.ii))
            else
                c += coef * (ca * exp(-alpha * dt) + cb * exp(-beta * dt) + ck * exp(-ka * dt))
            end
        end
        push!(out, max(c, SMALL))
    end
    return out
end

# ─────────────────────────────────────────────────────────────────────────────
# FORMES CLOSES — CHAÎNE DE TRANSIT et PERFUSION D'ORDRE 0.
#
# Ces deux entrées sont LINÉAIRES : elles admettent une solution exacte, exactement comme le bolus
# et l'absorption d'ordre 1 déjà traités. Elles restaient pourtant intégrées numériquement, et la
# mesure appariée du 2026-08-01 en donne le prix : `two_cmt_oral_transit` coûte **2408 µs** par
# prédiction contre ~250 µs pour ses voisins — six fois plus, et 1,45 million d'allocations par
# appel. À l'échelle du KB, `2cmt_transit` était le poste le plus lourd (1864 s pour un seul fit).
#
# LA CHAÎNE DE TRANSIT. Avec `N_TRANSIT` compartiments de rate `ktr` (chaîne u₁→…→u_n→central), la
# dose entre en u₁ et le débit d'entrée dans le compartiment central suit une loi d'ERLANG :
#     entrée(s) = D · ktr · (ktr·s)^{n-1} / (n-1)! · e^{-ktr·s}
# Convoluée avec une réponse impulsionnelle de disposition `Σ_j c_j e^{-λ_j τ}`, elle donne
#     A_c(t) = D · Σ_j c_j · (ktr/(ktr-λ_j))^n · [ e^{-λ_j t} − e^{-ktr t} · Σ_{k=0}^{n-1} ((ktr-λ_j)t)^k / k! ]
# Contrôle de cohérence : à n=1 (pas de transit) l'expression se réduit à
# `ktr/(ktr-ke)·(e^{-ke t} − e^{-ktr t})`, la formule d'absorption d'ordre 1 — comme attendu.
#
# PORTÉE VOLONTAIREMENT LIMITÉE À LA DOSE UNIQUE. À l'état d'équilibre, la somme sur les doses
# passées ne se réduit PAS à une simple série géométrique : les termes en `t^k·e^{-ktr t}` demandent
# des sommes de type polylogarithme. C'est faisable mais nettement plus fragile, et le KB est généré
# en dose unique (`--regime_mix 0.0`). On renvoie donc `nothing` pour l'équilibre, et l'intégration
# numérique reprend la main — repli explicite, jamais une valeur fausse.
# ─────────────────────────────────────────────────────────────────────────────

"""Somme un profil de DOSE UNIQUE sur toutes les doses passées, pour obtenir l'état d'équilibre.

Pourquoi cette fonction existe. Les formes closes de transit et de perfusion d'ordre 0 renvoyaient
`nothing` à l'état d'équilibre, faute d'expression close du cumul : l'intégration numérique reprenait
alors la main, et avec elle le REJEU DES CYCLES — jusqu'à 500 cycles de 480 pas chacun. C'est
l'origine des fits à 6 h mesurés le 2026-08-02 sur `2cmt_transit` et les branches MM à l'équilibre.

Or pour un système LINÉAIRE la superposition s'applique : `C_ss(t) = Σ_{m≥0} C_dose_unique(t + m·II)`.
Les termes décroissent géométriquement (constante d'élimination la plus lente), donc la somme
converge vite et on s'arrête quand l'incrément devient négligeable devant le cumul. Aucune série
spéciale n'est nécessaire — j'avais d'abord écarté cette voie en la croyant liée à des sommes
polylogarithmiques, ce qui était une complication inutile.

`f(dt)` est la contribution d'une dose unique à l'instant `dt` après elle. `tol` est le critère
d'arrêt RELATIF ; `max_terms` protège d'une élimination pathologiquement lente."""
function _ss_superpose(f::Function, dt0::Float64, ii::Float64;
                       tol::Float64=1e-10, max_terms::Int=2000)
    (isfinite(ii) && ii > 0) || return f(dt0)
    total = 0.0
    m = 0
    while m < max_terms
        term = f(dt0 + m * ii)
        isfinite(term) || break
        total += term
        # On ne s'arrête qu'après quelques termes : les tout premiers peuvent être petits (phase
        # d'absorption) sans que la somme ait convergé.
        m >= 3 && abs(term) <= tol * max(abs(total), 1e-30) && break
        m += 1
    end
    return total
end

"""Terme de transit pour UNE valeur propre de disposition `lam`, chaîne de `n` compartiments.

Renvoie `nothing` si `ktr` coïncide avec `lam` (la forme close dégénère : dénominateur nul)."""
function _transit_term(ktr::Float64, lam::Float64, t::Float64, n::Int)
    d = ktr - lam
    abs(d) < 1e-9 && return nothing
    # Σ_{k=0}^{n-1} (d·t)^k / k!, calculée par récurrence pour éviter factorielles et puissances.
    s = 1.0; term = 1.0
    for k in 1:(n-1)
        term *= d * t / k
        s += term
    end
    return (ktr / d)^n * (exp(-lam * t) - exp(-ktr * t) * s)
end

"""Chaîne de transit vers UN compartiment — forme close, dose unique seulement."""
function _predict_one_cmt_transit(theta, model::NLMEModel, subj::SubjectData,
                                  events::Vector{DoseEvent}=subj.events)
    _obs_all_on_central(model, subj) || return nothing
    iktr = findfirst(==("KTR"), model.param_names)
    icl = findfirst(==("CL"), model.param_names)
    iv = findfirst(==("V"), model.param_names)
    (iktr === nothing || icl === nothing || iv === nothing) && return nothing
    ktr, cl, v = theta[iktr], theta[icl], theta[iv]
    (isfinite(ktr) && isfinite(cl) && isfinite(v) && ktr > SMALL && v > SMALL) || return nothing
    ke = cl / v
    # ⚠️ LA LONGUEUR VIENT DU MODÈLE, PAS D'UNE CONSTANTE — et c'est la correction d'un défaut qui
    # a faussé un bras de l'article. Cette ligne liait `n = N_TRANSIT`, la CONSTANTE du module
    # (= 3), au lieu de la longueur du modèle qu'on lui passe. La forme close calculait donc
    # toujours 3 transferts, quelle que soit la chaîne demandée.
    # MESURÉ le 2026-10-21 sur un nom NU `2cmt_transit_Ffix` + `PKDT_B_N_TRANSIT=4`
    # (woillard_2011, 186 sujets, 1 976 observations) :
    #   · à nt = 3, la forme close et l'EDO s'accordent à **1,761e-06** — témoin négatif ;
    #   · à nt = 4, elles divergent de **0,1786**, soit 17,9 %.
    # Le modèle était bien construit à 4 (6 états, obs_state 5) et la garde `_obs_all_on_central`
    # laissait entrer la forme close : c'est bien la longueur du PRÉDICTEUR qui était fausse.
    # Les formes closes de transit existent depuis `a9ad35fe` (2026-08-01).
    #
    # ⚠️ CETTE CONFIGURATION N'EST PAS CELLE DE `export_ebe_woillard.sbatch`, ET LE COMMENTAIRE
    # L'A AFFIRMÉ À TORT. `export_ebe.jl` ÉPINGLE la longueur PAR LE NOM — il construit
    # `"$(STRUCT_ETAT)_n$(k)"`, vérifie `haskey(PK_MODELS, nom)` et LÈVE plutôt que de deviner —
    # et ses journaux impriment « structure épinglée : 2cmt_transit_Ffix_n4 » sur les trois
    # chemins, y compris `operator_declared_at_export`. Il n'a donc jamais passé de nom nu. La
    # sonde qui a produit 0,1786 déclarait reproduire cet appelant dans un commentaire, sans
    # l'avoir vérifié : elle portait l'env et pas le nom.
    #
    # ⚠️ ET LA PORTÉE RESTE À ÉTABLIR PAR LA MESURE, PAS PAR LA LECTURE. L'incident du 2026-10-11
    # (consigné plus haut dans `export_ebe.jl`) a trouvé 304,96 points entre l'OFV de la campagne
    # pccp — nom NU + env 4 via `run_stage`, que M0 n'épingle pas — et sa reconstruction au défaut
    # 3. Si ce chemin dégradait à 3 transferts, ces deux-là s'ACCORDERAIENT. Ils diffèrent. Donc
    # un run à nom nu et à longueur ≠ 3 est SUSPECT, il n'est pas convaincu : ce qui l'établit,
    # c'est l'OFV que son propre état a consigné.
    # `n_states` est la seule source qui ne puisse pas mentir : elle est posée à la CONSTRUCTION du
    # modèle, par le même `nt` que la chaîne elle-même.
    n = model.n_states - 1          # 1-cmt transit : n_states = nt + 1
    out = Float64[]
    for obs in subj.observations
        c = 0.0
        for ev in events
            dt_ = _dose_elapsed(obs.time, ev)
            dt_ === nothing && continue
            dt = dt_
            # À l'équilibre, on somme le profil de dose unique sur les doses passées (superposition
            # linéaire) au lieu de retomber sur le rejeu numérique de cycles.
            g(x) = begin
                t = _transit_term(ktr, ke, x, n)
                t === nothing ? NaN : t
            end
            term = _is_exact_ss_bolus(ev) ? _ss_superpose(g, dt, ev.ii) : g(dt)
            isfinite(term) || return nothing
            c += ev.amt / v * term
        end
        push!(out, max(c, SMALL))
    end
    return out
end

"""Chaîne de transit vers DEUX compartiments — forme close, dose unique seulement."""
function _predict_two_cmt_transit(theta, model::NLMEModel, subj::SubjectData,
                                  events::Vector{DoseEvent}=subj.events)
    _obs_all_on_central(model, subj) || return nothing
    disp = _two_cmt_disposition(theta, model)
    disp === nothing && return nothing
    v, k21, alpha, beta = disp
    iktr = findfirst(==("KTR"), model.param_names)
    iktr === nothing && return nothing
    ktr = theta[iktr]
    (isfinite(ktr) && ktr > SMALL) || return nothing
    # ⚠️ LA LONGUEUR VIENT DU MODÈLE, PAS D'UNE CONSTANTE — et c'est la correction d'un défaut qui
    # a faussé un bras de l'article. Cette ligne liait `n = N_TRANSIT`, la CONSTANTE du module
    # (= 3), au lieu de la longueur du modèle qu'on lui passe. La forme close calculait donc
    # toujours 3 transferts, quelle que soit la chaîne demandée.
    # MESURÉ le 2026-10-21 sur un nom NU `2cmt_transit_Ffix` + `PKDT_B_N_TRANSIT=4`
    # (woillard_2011, 186 sujets, 1 976 observations) :
    #   · à nt = 3, la forme close et l'EDO s'accordent à **1,761e-06** — témoin négatif ;
    #   · à nt = 4, elles divergent de **0,1786**, soit 17,9 %.
    # Le modèle était bien construit à 4 (6 états, obs_state 5) et la garde `_obs_all_on_central`
    # laissait entrer la forme close : c'est bien la longueur du PRÉDICTEUR qui était fausse.
    # Les formes closes de transit existent depuis `a9ad35fe` (2026-08-01).
    #
    # ⚠️ CETTE CONFIGURATION N'EST PAS CELLE DE `export_ebe_woillard.sbatch`, ET LE COMMENTAIRE
    # L'A AFFIRMÉ À TORT. `export_ebe.jl` ÉPINGLE la longueur PAR LE NOM — il construit
    # `"$(STRUCT_ETAT)_n$(k)"`, vérifie `haskey(PK_MODELS, nom)` et LÈVE plutôt que de deviner —
    # et ses journaux impriment « structure épinglée : 2cmt_transit_Ffix_n4 » sur les trois
    # chemins, y compris `operator_declared_at_export`. Il n'a donc jamais passé de nom nu. La
    # sonde qui a produit 0,1786 déclarait reproduire cet appelant dans un commentaire, sans
    # l'avoir vérifié : elle portait l'env et pas le nom.
    #
    # ⚠️ ET LA PORTÉE RESTE À ÉTABLIR PAR LA MESURE, PAS PAR LA LECTURE. L'incident du 2026-10-11
    # (consigné plus haut dans `export_ebe.jl`) a trouvé 304,96 points entre l'OFV de la campagne
    # pccp — nom NU + env 4 via `run_stage`, que M0 n'épingle pas — et sa reconstruction au défaut
    # 3. Si ce chemin dégradait à 3 transferts, ces deux-là s'ACCORDERAIENT. Ils diffèrent. Donc
    # un run à nom nu et à longueur ≠ 3 est SUSPECT, il n'est pas convaincu : ce qui l'établit,
    # c'est l'OFV que son propre état a consigné.
    # `n_states` est la seule source qui ne puisse pas mentir : elle est posée à la CONSTRUCTION du
    # modèle, par le même `nt` que la chaîne elle-même.
    n = model.n_states - 2          # 2-cmt transit : n_states = nt + 2
    ca = (k21 - alpha) / (beta - alpha)
    cb = (k21 - beta) / (alpha - beta)
    out = Float64[]
    for obs in subj.observations
        c = 0.0
        for ev in events
            dt_ = _dose_elapsed(obs.time, ev)
            dt_ === nothing && continue
            dt = dt_
            h(x) = begin
                a = _transit_term(ktr, alpha, x, n); b = _transit_term(ktr, beta, x, n)
                (a === nothing || b === nothing) ? NaN : ca * a + cb * b
            end
            term = _is_exact_ss_bolus(ev) ? _ss_superpose(h, dt, ev.ii) : h(dt)
            isfinite(term) || return nothing
            c += ev.amt / v * term
        end
        push!(out, max(c, SMALL))
    end
    return out
end

"""Perfusion d'ordre 0 vers DEUX compartiments — forme close, doses superposées.

Débit constant `R = amt/durée` sur `[t₀, t₀+durée]`. L'intégration de la réponse impulsionnelle
bi-exponentielle sur cette fenêtre est immédiate ; le 1-compartiment équivalent est déjà couvert par
`_predict_one_cmt_iv`."""
function _predict_two_cmt_infusion(theta, model::NLMEModel, subj::SubjectData,
                                   events::Vector{DoseEvent}=subj.events)
    _obs_all_on_central(model, subj) || return nothing
    disp = _two_cmt_disposition(theta, model)
    disp === nothing && return nothing
    v, k21, alpha, beta = disp
    ca = (k21 - alpha) / (beta - alpha)
    cb = (k21 - beta) / (alpha - beta)
    out = Float64[]
    for obs in subj.observations
        c = 0.0
        for ev in events
            dt_ = _dose_elapsed(obs.time, ev)
            dt_ === nothing && continue
            dt = dt_
            dur = ev.duration
            (isfinite(dur) && dur > SMALL) || return nothing
            rate = ev.amt / dur
            (alpha > SMALL && beta > SMALL) || return nothing
            inf1(x) = ca * (x <= dur ? (1.0 - exp(-alpha * x)) / alpha :
                            exp(-alpha * (x - dur)) * (1.0 - exp(-alpha * dur)) / alpha) +
                      cb * (x <= dur ? (1.0 - exp(-beta * x)) / beta :
                            exp(-beta * (x - dur)) * (1.0 - exp(-beta * dur)) / beta)
            term = ev.steady_state && isfinite(ev.ii) && ev.ii > 0 ?
                   _ss_superpose(inf1, dt, ev.ii) : inf1(dt)
            isfinite(term) || return nothing
            c += rate / v * term
        end
        push!(out, max(c, SMALL))
    end
    return out
end

function _theta_from_raw(raw, model::NLMEModel)
    [_link(Float64(raw[i]), model.links[i]) for i in eachindex(raw)]
end

function _covariate_indices(model::NLMEModel, effects::Vector{CovariateEffect})
    idx = Int[]
    for e in effects
        pidx = findfirst(==(e.parameter), model.param_names)
        pidx === nothing && error("Covariate effect $(e.beta_name) targets unknown parameter $(e.parameter)")
        isfinite(e.center) || error("Covariate effect $(e.beta_name) has non-finite center")
        isfinite(e.scale) && abs(e.scale) > SMALL ||
            error("Covariate effect $(e.beta_name) has zero/non-finite scale")
        push!(idx, pidx)
    end
    return idx
end

function _validate_covariates(subjects::Vector{SubjectData}, effects::Vector{CovariateEffect})
    for s in subjects, e in effects
        haskey(s.covariates, e.covariate) ||
            error("Subject $(s.id) is missing covariate $(e.covariate) required by $(e.beta_name)")
        isfinite(s.covariates[e.covariate]) ||
            error("Subject $(s.id) has non-finite covariate $(e.covariate)")
    end
end

"""
    _design_covariables(subjects, effects, cov_idx, np) -> (Z, colonnes_par_parametre)

La matrice de dessin du pas M canonique. `Z[i,k]` est le régresseur de l'effet `k` chez le sujet
`i` — exactement le `z` que `_covariate_shift` applique, donc `(x - center)/scale`. Les
transformations non linéaires (log-ratio, z-score) sont déjà appliquées AUX DONNÉES par le pilier
(`transform_covariate_full`), ce qui est précisément ce qui rend le modèle LINÉAIRE en β et donc le
pas M analytique.

`colonnes_par_parametre[p]` liste les indices d'effets qui agissent sur le paramètre `p`.
"""
function _design_covariables(subjects::Vector{SubjectData}, effects::Vector{CovariateEffect},
                             cov_idx::Vector{Int}, np::Int)
    N = length(subjects); nb = length(effects)
    Z = zeros(N, nb)
    for (k, e) in enumerate(effects), i in 1:N
        Z[i, k] = (subjects[i].covariates[e.covariate] - e.center) / e.scale
    end
    cols = [Int[] for _ in 1:np]
    for k in 1:nb
        push!(cols[cov_idx[k]], k)
    end
    return Z, cols
end

"""
    _mstep_effets_fixes!(raw, betas, s1, Z, cols, iiv_mask; omega, rendre_orphelins)

LE PAS M DES EFFETS FIXES, EN FORME CLOSE, pour les paramètres À IIV. Résout le système JOINT
pondéré par Ω⁻¹ :

    (Σ_i X_i' Ω⁻¹ X_i) c = Σ_i X_i' Ω⁻¹ s1_i

où `X_i` envoie les coefficients — un intercept par paramètre à IIV, puis les pentes des effets qui
agissent sur lui — vers le vecteur des paramètres. L'intercept rejoint `raw[p]`, chaque pente rejoint
`betas[k]`, et la fonction REND les valeurs ajustées par sujet.

⚠️ ELLE NE CENTRE PAS `s1` : c'est l'APPELANT qui soustrait les valeurs ajustées, parce qu'il a
besoin du nuage AVANT soustraction pour la comptabilité de `s2m`. Une première version de ce
docstring annonçait le centrage ici ; `test/pas_m_canonique.jl` l'a contredit (job 1246502), et
c'est bien le docstring qui avait tort. Une fonction documentée pour ce que fait son appelant est
une fonction qu'on utilisera mal.

POURQUOI UNE FORME CLOSE ET PAS UN OPTIMISEUR — c'est la correction d'une DÉVIATION DU CANON. Le
modèle est MU-RÉFÉRENCÉ : `log phi_i = log theta + X_i beta + eta_i`, linéaire en (log theta, beta).
Le pas M de Kuhn & Lavielle 2005 est alors la régression des statistiques suffisantes sur
`[1, covariables]` — aucune EDO, aucune recherche — et la corrélation entre `theta_pop` et les β qui
agissent sur le MÊME paramètre est résolue EXACTEMENT par l'inverse de `X'Ω⁻¹X`.

CE QUI SE FAISAIT AVANT, ET CE QUE ÇA A COÛTÉ (mesuré 2026-10-04). L'intercept ET Ω étaient déjà en
forme close ici — `c = mean(s1)` puis `raw .+= c` — mais **les β ne recevaient AUCUNE mise à jour
analytique** : ils étaient laissés à `_coordinate_optimize`, une descente AXE PAR AXE sur
`[theta ; beta]` concaténés, à une résolution d'EDO par sujet et par évaluation, dont le pas partagé
ne fait que décroître. Sur une vallée corrélée — et `beta_HT` avec `CL_pop` en est une — une telle
descente s'arrête là où aucun déplacement axe-par-axe n'améliore, ce qui n'est pas un optimum.
Partant de `betas = zeros(nb)`, les quatre β de la réplique Woillard restaient rapprochés de ZÉRO
et notre point était **90,1 points de vraisemblance sous l'optimum de sa propre spécification**.
En centrant tout le nuage sur sa seule MOYENNE, `raw[p]` absorbait en outre la moyenne des effets de
covariables au lieu de les laisser aux β.

LA PONDÉRATION PAR Ω⁻¹ N'EST PAS DÉCORATIVE, et c'est le diff contre `saemix::mstep` (CRAN 3.5,
`R/main_mstep.R`) qui l'a établi : saemix calcule `d1.omega = LCOV·Ω⁻¹` et
`comega = COV2 ⊙ (d1.omega·LCOV')`, puis un SEUL `solve`. Ma première version régressait
PARAMÈTRE PAR PARAMÈTRE — exact quand Ω est DIAGONALE, où le système se découple, et FAUX quand elle
est PLEINE. `omega_structure = :full` existe dans ce moteur. Il n'y a donc qu'UN chemin ici, le
général ; `test/pas_m_gls_pleine.jl` vérifie qu'il retombe exactement sur la régression par
paramètre quand Ω est diagonale, et qu'il retrouve à 1e-8 l'optimum d'un BFGS indépendant quand elle
ne l'est pas (ρ ≈ 0,8). Sans `omega`, la pondération est l'identité, ce qui EST la régression par
paramètre.

`rendre_orphelins = true` fait rendre, en second, la liste des effets posés sur un paramètre SANS
IIV. Ils ne sont PAS du ressort de cette fonction — il n'y a pas de nuage d'effets aléatoires à
régresser — et saemix les met dans `ind.fix10`, qu'il optimise numériquement
(`R/main_initialiseMainAlgo.R:172`). Les RENDRE au lieu de les taire est ce qui manquait : ma
première version les laissait à zéro EN SILENCE, soit une nouvelle occurrence du défaut même que ce
correctif ferme. Le cas est atteignable : M4 retire de l'IIV, donc un effet posé par M3 peut se
retrouver sur un paramètre qui n'en a plus.

Un paramètre SANS IIV n'a pas de nuage : son intercept est sauté ici et reste au pas numérique,
comme chez Monolix et saemix.
"""
function _mstep_effets_fixes!(raw::Vector{Float64}, betas::Vector{Float64},
                              s1::Matrix{Float64}, Z::Matrix{Float64},
                              cols::Vector{Vector{Int}}, iiv_mask::Vector{Bool};
                              omega::Union{Nothing,AbstractMatrix{Float64}}=nothing,
                              rendre_orphelins::Bool=false)
    N, np = size(s1)
    ajuste = zeros(N, np)
    actifs = [p for p in 1:np if iiv_mask[p]]
    # Les effets posés sur un paramètre sans IIV : rendus, jamais tus.
    orphelins = Int[]
    for p in 1:np
        iiv_mask[p] && continue
        append!(orphelins, cols[p])
    end
    sort!(orphelins)
    if isempty(actifs)
        return rendre_orphelins ? (ajuste, orphelins) : ajuste
    end

    # LE PLAN DES COEFFICIENTS : pour chaque paramètre actif, son intercept puis les pentes de ses
    # effets. L'ordre est celui que le test de référence reconstruit séparément.
    plan = Tuple{Symbol,Int,Int}[]
    for p in actifs
        push!(plan, (:intercept, p, 0))
        for k in cols[p]
            push!(plan, (:beta, p, k))
        end
    end
    nc = length(plan)
    ligne = Dict(p => r for (r, p) in enumerate(actifs))

    # W = Ω⁻¹ restreinte aux paramètres actifs. Sans Ω, l'identité — ce qui EST la régression par
    # paramètre. `pinv` et non `inv` : un Ω singulier (un ω effondré sur son plancher) ne doit pas
    # faire lever un pas M, sinon l'ajustement s'arrête au milieu.
    W = omega === nothing ? Matrix{Float64}(I, length(actifs), length(actifs)) :
        pinv(Matrix{Float64}(omega[actifs, actifs]))

    # ── LE CHEMIN DÉCOUPLÉ, ET IL N'EST PAS UNE OPTIMISATION DE CONFORT ──────────────────────
    # Quand Ω est DIAGONALE, `Σ Xᵢ'WXᵢ` est diagonale par BLOCS DE PARAMÈTRE — chaque coefficient
    # n'agit que sur un paramètre — donc le système se découple exactement, et la solution est la
    # régression par paramètre. Ce n'est pas un second ALGORITHME : c'est la même algèbre, écrite là
    # où elle se simplifie, et `test/pas_m_gls_pleine.jl` épingle l'accord des deux routes.
    #
    # ⚠️ POURQUOI C'EST NÉCESSAIRE, ET MESURÉ (job 1246506). La route générale passe par
    # `pinv(M)*v` ; sur un paramètre SANS covariable elle rend la moyenne à 3 ULP près et non au
    # BIT — `0.14450116716204572` contre `0.14450116716204575`. Or **M0 et M2 ajustent SANS
    # covariable** : c'est toute la sélection de structure, et tous les résultats de treillis
    # publiés. Un déplacement de dernier bit ne change pas un BIC à `BIC_TIE_TOL = 10` près, mais il
    # peut faire basculer un drapeau de convergence au point marginal, et il ôte la propriété qui
    # rend le contrôle apparié concluant : « aucun ajustement sans covariable n'a bougé ».
    # J'avais annoncé cette bit-identité au couloir O comme une propriété du correctif ; elle
    # n'était vraie que de ma PREMIÈRE version, par paramètre. Elle l'est de nouveau.
    diagonale = omega === nothing ||
                all(abs(omega[actifs[a], actifs[b]]) <= 0.0
                    for a in eachindex(actifs), b in eachindex(actifs) if a != b)
    if diagonale
        for p in actifs
            ks = cols[p]
            y = @view s1[:, p]
            if isempty(ks)
                # La solution EXACTE du système à une colonne, et le même flottant qu'avant.
                c = mean(y)
                raw[p] += c
                @inbounds for i in 1:N; ajuste[i, p] = c; end
            else
                A = hcat(ones(N), Z[:, ks])
                coef = pinv(A' * A) * (A' * collect(y))
                raw[p] += coef[1]
                for (j, k) in enumerate(ks)
                    betas[k] += coef[j + 1]
                end
                f = A * coef
                @inbounds for i in 1:N; ajuste[i, p] = f[i]; end
            end
        end
        return rendre_orphelins ? (ajuste, orphelins) : ajuste
    end

    # Σ_i X_i' W X_i et Σ_i X_i' W s1_i, assemblés sans jamais matérialiser X_i : chaque
    # coefficient n'agit que sur UN paramètre, donc `X_i[ligne[p], c] = (intercept ? 1 : Z[i,k])`.
    M = zeros(nc, nc)
    v = zeros(nc)
    xa = zeros(nc)                      # la colonne de X_i, par coefficient
    for i in 1:N
        @inbounds for (c, (kind, p, k)) in enumerate(plan)
            xa[c] = kind === :intercept ? 1.0 : Z[i, k]
        end
        @inbounds for a in 1:nc
            pa = ligne[plan[a][2]]
            # v[a] = Σ_q W[pa,q] · s1[i, actifs[q]] · xa[a]
            sa = 0.0
            for q in eachindex(actifs)
                sa += W[pa, q] * s1[i, actifs[q]]
            end
            v[a] += xa[a] * sa
            for b in 1:nc
                M[a, b] += xa[a] * xa[b] * W[pa, ligne[plan[b][2]]]
            end
        end
    end
    # `pinv` : deux covariables colinéaires, ou une binaire constante, rendent `M` singulière. `\`
    # lèverait, et un pas M qui lève arrête l'ajustement au milieu ; la pseudo-inverse rend la
    # solution de norme minimale, c'est-à-dire qu'elle ne met PAS d'effet là où les données n'en
    # identifient pas.
    coef = pinv(M) * v

    for (c, (kind, p, k)) in enumerate(plan)
        if kind === :intercept
            raw[p] += coef[c]
        else
            betas[k] += coef[c]
        end
    end
    @inbounds for i in 1:N
        for (c, (kind, p, k)) in enumerate(plan)
            ajuste[i, p] += coef[c] * (kind === :intercept ? 1.0 : Z[i, k])
        end
    end
    return rendre_orphelins ? (ajuste, orphelins) : ajuste
end

function _covariate_shift(subj::SubjectData, effects::Vector{CovariateEffect},
                          betas::Vector{Float64}, cov_idx::Vector{Int}, np::Int)
    shift = zeros(np)
    for (k, e) in enumerate(effects)
        z = (subj.covariates[e.covariate] - e.center) / e.scale
        shift[cov_idx[k]] += betas[k] * z
    end
    return shift
end

function _covariate_value_at(subj::SubjectData, name::String, time::Float64, occasion::Int)
    timeline = get(subj.time_covariates, name, Tuple{Float64,Int,Float64}[])
    fallback = get(subj.covariates, name, NaN)
    isempty(timeline) && return fallback

    best_time = -Inf
    best_val = NaN
    first_time = Inf
    first_val = NaN
    for (t, occ, val) in timeline
        occ == occasion || continue
        if t < first_time
            first_time = t
            first_val = val
        end
        if t <= time + 1e-9 && t >= best_time
            best_time = t
            best_val = val
        end
    end
    isfinite(best_val) && return best_val
    isfinite(first_val) && return first_val
    return fallback
end

function _covariate_shift_at(subj::SubjectData, effects::Vector{CovariateEffect},
                             betas::Vector{Float64}, cov_idx::Vector{Int}, np::Int,
                             time::Float64, occasion::Int)
    shift = zeros(np)
    for (k, e) in enumerate(effects)
        val = _covariate_value_at(subj, e.covariate, time, occasion)
        z = (val - e.center) / e.scale
        shift[cov_idx[k]] += betas[k] * z
    end
    return shift
end

function _time_varying_covariate_names(subjects::Vector{SubjectData})
    names = Set{String}()
    for subj in subjects
        for (name, timeline) in subj.time_covariates
            by_occ = Dict{Int,Vector{Float64}}()
            for (_t, occ, val) in timeline
                isfinite(val) && push!(get!(by_occ, occ, Float64[]), val)
            end
            if any(vals -> length(vals) >= 2 && maximum(vals) - minimum(vals) > 1e-8,
                   values(by_occ))
                push!(names, name)
            end
        end
    end
    return names
end

function _has_time_varying_effects(subj::SubjectData,
                                   effects::Vector{CovariateEffect})
    for e in effects
        timeline = get(subj.time_covariates, e.covariate, Tuple{Float64,Int,Float64}[])
        by_occ = Dict{Int,Vector{Float64}}()
        for (_t, occ, val) in timeline
            isfinite(val) && push!(get!(by_occ, occ, Float64[]), val)
        end
        any(vals -> length(vals) >= 2 && maximum(vals) - minimum(vals) > 1e-8,
            values(by_occ)) && return true
    end
    return false
end

function _rhs_with_input_dynamic!(du, u, theta_func, model::NLMEModel, t::Float64,
                                  input_rate::Union{Nothing,AbstractVector{<:Real}})
    theta = theta_func(t)
    _rhs_with_input!(du, u, theta, model, t, input_rate)
    return nothing
end

function _rk4_step_dynamic!(u, theta_func, model::NLMEModel, t::Float64, dt::Float64,
                            buf::NTuple{5,Vector{Float64}}=_rk4_buffers(length(u));
                            input_rate::Union{Nothing,AbstractVector{<:Real}}=nothing)
    n = length(u)
    # Même correctif que `_rk4_step!` : les tampons sont prêtés, pas réalloués à chaque pas.
    k1, k2, k3, k4, tmp = buf
    _rhs_with_input_dynamic!(k1, u, theta_func, model, t, input_rate)
    @inbounds for i in 1:n; tmp[i] = u[i] + 0.5 * dt * k1[i]; end
    _rhs_with_input_dynamic!(k2, tmp, theta_func, model, t + 0.5dt, input_rate)
    @inbounds for i in 1:n; tmp[i] = u[i] + 0.5 * dt * k2[i]; end
    _rhs_with_input_dynamic!(k3, tmp, theta_func, model, t + 0.5dt, input_rate)
    @inbounds for i in 1:n; tmp[i] = u[i] + dt * k3[i]; end
    _rhs_with_input_dynamic!(k4, tmp, theta_func, model, t + dt, input_rate)
    @inbounds for i in 1:n
        u[i] = max(u[i] + dt * (k1[i] + 2k2[i] + 2k3[i] + k4[i]) / 6, 0.0)
    end
    return u
end

function _advance_dynamic!(u, theta_func, model::NLMEModel, t0::Float64, t1::Float64,
                           dt_max::Float64;
                           input_rate::Union{Nothing,AbstractVector{<:Real}}=nothing)
    t1 <= t0 && return u
    nstep = max(1, ceil(Int, (t1 - t0) / dt_max))
    dt = (t1 - t0) / nstep
    t = t0
    b = _rk4_buffers(length(u))
    for _ in 1:nstep
        _rk4_step_dynamic!(u, theta_func, model, t, dt, b; input_rate=input_rate)
        t += dt
    end
    return u
end

function _predict_subject_dynamic_covariates(model::NLMEModel, raw_base::Vector{Float64},
                                             betas::Vector{Float64},
                                             covariate_effects::Vector{CovariateEffect},
                                             cov_idx::Vector{Int}, eta::Vector{Float64},
                                             subj::SubjectData; dt_max::Float64=0.05)
    np = length(model.param_names)
    occs = unique(vcat([e.occasion for e in subj.events], [o.occasion for o in subj.observations]))
    default_occ = length(occs) == 1 ? first(occs) : 1
    current_occ = Ref(default_occ)
    raw_at(time, occ) = raw_base .+ eta .+
                        _covariate_shift_at(subj, covariate_effects, betas, cov_idx,
                                            np, time, occ)
    theta_at(time, occ) = _theta_from_raw(raw_at(time, occ), model)
    theta_func = t -> theta_at(t, current_occ[])
    events = [_resolve_event_dosing(e, theta_at(e.time, e.occasion), model) for e in subj.events]

    timeline = Tuple{Float64,Float64,Symbol,Int}[]      # Float64 : voir `predict_subject`
    cov_changes = Tuple{Float64,Int}[]
    for e in covariate_effects
        for (t, occ, _val) in get(subj.time_covariates, e.covariate,
                                  Tuple{Float64,Int,Float64}[])
            push!(cov_changes, (t, occ))
        end
    end
    cov_change_points = unique(cov_changes)
    for (i, (time, occ)) in enumerate(cov_change_points)
        push!(timeline, (time, -2, :covariate, i))
    end
    for (i, time) in enumerate(subj.reset_times)
        push!(timeline, (time, -1, :reset, i))
    end
    for (i, e) in enumerate(events)
        if e.steady_state && isfinite(e.ii) && e.ii > 0.0 && !_is_iterative_generic_ss(e)
            for k in e.ss_backfill:-1:1
                tss = e.time - k * e.ii
                if _is_infusion(e)
                    push!(timeline, (tss, 0, :infusion_start, i))
                    push!(timeline, (tss + e.duration, 1, :infusion_end, i))
                else
                    push!(timeline, (tss, 0, :dose, i))
                end
            end
        end
        if _is_infusion(e)
            push!(timeline, (e.time, 0, :infusion_start, i))
            push!(timeline, (e.time + e.duration, 1, :infusion_end, i))
        else
            push!(timeline, (e.time, 0, :dose, i))
        end
    end
    # La dose d'équilibre retardée pose son état au DOSSIER : même construction que `predict_subject`
    # (son JUMEAU, que `_predict_subject_raw_cov` prend dès qu'une covariable varie dans l'occasion —
    # B, relecture de aaa44363). P est calculé avec le θ de l'ARRIVÉE (t + TLAG, son occasion), celui
    # que l'ancien code employait à cet instant, et l'équilibre suppose ce θ constant sur le cycle.
    ss_au_dossier = Set{Int}()
    for (i, e) in enumerate(events)
        lag = e.time - subj.events[i].time
        if _is_iterative_generic_ss(e) && lag > SMALL && lag < e.ii &&
           (!_is_infusion(e) || e.duration <= e.ii - lag)
            push!(timeline, (subj.events[i].time, -0.5, :ss_dossier, i))
        end
    end
    for (i, o) in enumerate(subj.observations)
        push!(timeline, (o.time, 2, :obs, i))
    end
    sort!(timeline, by=x -> (x[1], x[2]))

    u = zeros(model.n_states)
    active_rate = zeros(model.n_states)
    out = fill(NaN, length(subj.observations))
    tprev = isempty(timeline) ? 0.0 : timeline[1][1]
    for (time, _priority, kind, idx) in timeline
        _advance_dynamic!(u, theta_func, model, tprev, time, dt_max;
                          input_rate=active_rate)
        if kind === :covariate
            current_occ[] = cov_change_points[idx][2]
        elseif kind === :reset
            u .= 0.0
            active_rate .= 0.0
        elseif kind === :ss_dossier
            ev = events[idx]
            current_occ[] = ev.occasion
            theta_ev = theta_at(ev.time, ev.occasion)
            p = zeros(model.n_states)
            _apply_iterative_generic_ss!(p, zeros(model.n_states), theta_ev, model, ev, dt_max)
            push!(ss_au_dossier, idx)
            s = _advance_partial_ss_cycle!(copy(p), theta_ev, model, ev, dt_max, ev.time - ev.ii, time)
            if _ss_adds_to_current_state(ev)
                u .+= s
            else
                u .= s
                active_rate .= 0.0
            end
        elseif kind === :dose
            current_occ[] = events[idx].occasion
            theta_event = theta_at(time, current_occ[])
            !(idx in ss_au_dossier) && events[idx].steady_state &&
                _apply_iterative_generic_ss!(u, active_rate, theta_event, model, events[idx], dt_max)
            state = _event_state(model, events[idx].cmt, model.dose_state)
            u[state] += events[idx].amt
        elseif kind === :infusion_start
            current_occ[] = events[idx].occasion
            theta_event = theta_at(time, current_occ[])
            !(idx in ss_au_dossier) && events[idx].steady_state &&
                _apply_iterative_generic_ss!(u, active_rate, theta_event, model, events[idx], dt_max)
            state = _event_state(model, events[idx].cmt, model.dose_state)
            active_rate[state] += events[idx].rate
        elseif kind === :infusion_end
            current_occ[] = events[idx].occasion
            state = _event_state(model, events[idx].cmt, model.dose_state)
            active_rate[state] -= events[idx].rate
            abs(active_rate[state]) < 1e-10 && (active_rate[state] = 0.0)
        else
            current_occ[] = subj.observations[idx].occasion
            state = _event_state(model, subj.observations[idx].cmt, model.obs_state)
            out[idx] = _prediction_from_state(model, theta_at(time, current_occ[]), u[state],
                                              state)
        end
        tprev = time
    end
    return out
end

function _predict_subject_raw_cov(model::NLMEModel, raw_base::Vector{Float64},
                                  betas::Vector{Float64},
                                  covariate_effects::Vector{CovariateEffect},
                                  cov_idx::Vector{Int}, eta::Vector{Float64},
                                  subj::SubjectData; dt_max::Float64=0.05)
    np = length(model.param_names)
    if _has_time_varying_effects(subj, covariate_effects)
        return _predict_subject_dynamic_covariates(model, raw_base, betas, covariate_effects,
                                                   cov_idx, eta, subj; dt_max=dt_max)
    end
    raw_i = raw_base .+ _covariate_shift(subj, covariate_effects, betas, cov_idx, np) .+ eta
    return predict_subject(model, _theta_from_raw(raw_i, model), subj; dt_max=dt_max)
end

_beta_names(effects::Vector{CovariateEffect}) = [e.beta_name for e in effects]

function _residual_var(yhat, sigma_add::Float64, sigma_prop::Float64, mode::Symbol)
    if mode === :additive
        return fill(sigma_add^2 + 1e-12, length(yhat))
    elseif mode === :proportional
        return (sigma_prop .* max.(abs.(yhat), SMALL)) .^ 2 .+ 1e-12
    elseif mode === :combined
        return sigma_add^2 .+ (sigma_prop .* max.(abs.(yhat), SMALL)) .^ 2 .+ 1e-12
    end
    error("Unsupported residual error model: $mode")
end

function _normal_cdf(z::Float64)
    z >= 8.0 && return 1.0
    z <= -8.0 && return 0.0
    a = abs(z)
    t = 1.0 / (1.0 + 0.2316419 * a)
    poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 +
           t * (-1.821255978 + t * 1.330274429))))
    phi = exp(-0.5 * a^2) / sqrt(2π)
    c = 1.0 - phi * poly
    return z >= 0.0 ? c : 1.0 - c
end

function _obs_censor_probability(obs::Observation, pred::Float64, var::Float64)
    sd = sqrt(max(var, SMALL))
    kind = obs.censoring
    if kind === :left || (obs.censored && kind === :none)
        _valid_censoring_bounds(:left, obs.loq, obs.uloq) || return NaN
        return _normal_cdf((obs.loq - pred) / sd)
    elseif kind === :right
        _valid_censoring_bounds(:right, obs.loq, obs.uloq) || return NaN
        return 1.0 - _normal_cdf((obs.uloq - pred) / sd)
    elseif kind === :interval
        _valid_censoring_bounds(:interval, obs.loq, obs.uloq) || return NaN
        zlo = (obs.loq - pred) / sd
        zhi = (obs.uloq - pred) / sd
        return _normal_cdf(zhi) - _normal_cdf(zlo)
    end
    return NaN
end

function _obs_loglik(obs::Observation, pred::Float64, var::Float64)
    if obs.censored
        prob = _obs_censor_probability(obs, pred, var)
        isfinite(prob) || return -1e30
        return log(clamp(prob, 1e-300, 1.0))
    end
    return -0.5 * (log(2π * var) + (obs.dv - pred)^2 / var)
end

function _obs_objective(obs::Observation, pred::Float64, var::Float64)
    if obs.censored
        prob = _obs_censor_probability(obs, pred, var)
        isfinite(prob) || return 1e30
        return -2.0 * log(clamp(prob, 1e-300, 1.0))
    end
    return log(var) + (obs.dv - pred)^2 / var
end

_residual_error_npar(mode::Symbol)::Int =
    mode === :combined ? 2 :
    (mode === :additive || mode === :proportional ? 1 :
     error("Unsupported residual error model: $mode"))

_omega_npar(np::Int, structure::Symbol)::Int =
    structure === :diagonal ? np :
    (structure === :full ? div(np * (np + 1), 2) :
     error("Unsupported omega structure: $structure"))

_omega_npar_mask(iiv_mask::Vector{Bool}, structure::Symbol)::Int =
    _omega_npar(count(identity, iiv_mask), structure)

function _resolve_iiv_mask(model::NLMEModel, iiv_mask::Union{Nothing,Vector{Bool}})
    np = length(model.param_names)
    if iiv_mask === nothing
        return fill(true, np)
    end
    length(iiv_mask) == np || error("iiv_mask length $(length(iiv_mask)) does not match model parameter count $np")
    return copy(iiv_mask)
end

function _resolve_iov_mask(model::NLMEModel, iov_mask::Union{Nothing,Vector{Bool}})
    np = length(model.param_names)
    if iov_mask === nothing
        return fill(false, np)
    end
    length(iov_mask) == np || error("iov_mask length $(length(iov_mask)) does not match model parameter count $np")
    return copy(iov_mask)
end

function _occasion_slices(subjects::Vector{SubjectData})
    slice_subjects = SubjectData[]
    slice_patient = Int[]
    slice_occasion = Int[]
    slice_source_id = String[]
    for (pidx, subj) in enumerate(subjects)
        occs = sort(unique(vcat([e.occasion for e in subj.events],
                                [o.occasion for o in subj.observations])))
        isempty(occs) && (occs = [1])
        for occ in occs
            obs = [o for o in subj.observations if o.occasion == occ]
            isempty(obs) && continue
            events = [e for e in subj.events if e.occasion == occ]
            # ⚠️ LES `reset_times` NE SONT PAS FILTRÉS PAR OCCASION, ET C'EST UN REFUS PLUTÔT QU'UN
            # CORRECTIF. Les événements, les observations et les covariables temporelles sont filtrés
            # sur `occ` juste au-dessus et juste en dessous ; les remises à zéro, elles, sont copiées
            # EN ENTIER dans chaque tranche. Tant que les occasions d'un patient dosent au MÊME
            # instant local, c'est sans effet : la remise à zéro étrangère tombe là où est déjà celle
            # de la tranche. Mesuré le 2026-10-24 sur le codage validé de Woillard (celui qui donne
            # 6050,7 contre 6099 publiés) : les 186 lignes de dose portent UNE SEULE valeur de temps,
            # 0.0, et les 73 patients un seul temps de dose chacun — portée nulle, donc.
            #
            # Mais sous une horloge CUMULÉE (occasions dosant à des temps locaux différents), une
            # remise à zéro étrangère tomberait AU MILIEU de la tranche et remettrait l'état à zéro
            # en plein profil. On ne devine pas l'intention : on REFUSE, en nommant le patient et les
            # temps, parce que filtrer silencieusement changerait la vraisemblance d'un codage qui
            # marche peut-être déjà ailleurs, et rabattre serait pire.
            resets = if isempty(subj.reset_times)
                Float64[]
            else
                r = copy(subj.reset_times)
                length(unique(r)) == 1 || error(
                    "IOV : le sujet « $(subj.id) » porte $(length(unique(r))) temps de remise à " *
                    "zéro DISTINCTS ($(join(string.(sort(unique(r))[1:min(end, 6)]), ", "))" *
                    "$(length(unique(r)) > 6 ? ", …" : "")), et `_occasion_slices` les copie tous " *
                    "dans CHAQUE tranche d'occasion sans les filtrer sur l'occasion. Sous une " *
                    "horloge cumulée, la remise à zéro d'une autre occasion tomberait au milieu de " *
                    "celle-ci. Remède : coder chaque occasion avec son propre temps local (le " *
                    "codage NONMEM validé de Woillard met TOUTES ses doses à TIME = 0), ou filtrer " *
                    "les remises à zéro par occasion dans le chargeur avant d'arriver ici.")
                r
            end
            covariates = copy(subj.covariates)
            haskey(subj.occasion_covariates, occ) &&
                merge!(covariates, subj.occasion_covariates[occ])
            time_covariates = Dict{String,Vector{Tuple{Float64,Int,Float64}}}()
            for (name, timeline) in subj.time_covariates
                vals = [(t, o, v) for (t, o, v) in timeline if o == occ]
                !isempty(vals) && (time_covariates[name] = vals)
            end
            push!(slice_subjects,
                  SubjectData("$(subj.id)#OCC=$(occ)", events, obs, covariates,
                              Dict{Int,Dict{String,Float64}}(), time_covariates, resets))
            push!(slice_patient, pidx)
            push!(slice_occasion, occ)
            push!(slice_source_id, subj.id)
        end
    end
    return slice_subjects, slice_patient, slice_occasion, slice_source_id
end

function _active_omega_matrix(omega_matrix::AbstractMatrix{<:Real}, iiv_mask::Vector{Bool})
    active = findall(iiv_mask)
    isempty(active) ? zeros(0, 0) : Matrix{Float64}(omega_matrix[active, active])
end

function _omega_min_eigen(omega_matrix::AbstractMatrix{<:Real}, iiv_mask::Vector{Bool})
    active = _active_omega_matrix(omega_matrix, iiv_mask)
    isempty(active) && return NaN
    return minimum(eigvals(Symmetric(active)))
end

function _omega_condition_number(omega_matrix::AbstractMatrix{<:Real}, iiv_mask::Vector{Bool})
    active = _active_omega_matrix(omega_matrix, iiv_mask)
    isempty(active) && return NaN
    vals = [Float64(v) for v in eigvals(Symmetric(active)) if isfinite(v) && v > SMALL]
    isempty(vals) && return NaN
    return maximum(vals) / minimum(vals)
end

function _project_spd(mat::AbstractMatrix{<:Real}; floor::Float64=1e-5)
    sym = Symmetric((Matrix{Float64}(mat) + Matrix{Float64}(mat)') ./ 2)
    eig = eigen(sym)
    vals = max.(eig.values, floor)
    out = eig.vectors * Diagonal(vals) * eig.vectors'
    return Symmetric((out + out') ./ 2) |> Matrix
end

function _eta_logprior(eta::AbstractVector{<:Real}, omega_matrix::AbstractMatrix{<:Real})
    Ω = _project_spd(omega_matrix)
    chol = cholesky(Symmetric(Ω))
    z = chol.L \ Vector{Float64}(eta)
    logdet = 2 * sum(log, diag(chol.L))
    return -0.5 * (dot(z, z) + length(eta) * log(2π) + logdet)
end

function _diag_random_effect_logprior(x::AbstractVector{<:Real}, var::AbstractVector{<:Real},
                                      mask::Vector{Bool})
    idx = findall(mask)
    isempty(idx) && return 0.0
    total = 0.0
    for p in idx
        vp = max(Float64(var[p]), SMALL)
        total += x[p]^2 / vp + log(2π * vp)
    end
    return -0.5 * total
end

function _random_effect_logprior(x::AbstractVector{<:Real},
                                 covariance::AbstractMatrix{<:Real},
                                 mask::Vector{Bool})
    idx = findall(mask)
    isempty(idx) && return 0.0
    Ω = _project_spd(covariance[idx, idx])
    chol = cholesky(Symmetric(Ω))
    z = chol.L \ Vector{Float64}(x[idx])
    logdet = 2 * sum(log, diag(chol.L))
    return -0.5 * (dot(z, z) + length(idx) * log(2π) + logdet)
end

function _omega_corr_summary(omega_matrix::AbstractMatrix{<:Real},
                             iiv_mask::Vector{Bool}=fill(true, size(omega_matrix, 1)))
    active = _active_omega_matrix(omega_matrix, iiv_mask)
    d = sqrt.(max.(diag(active), SMALL))
    np = length(d)
    np <= 1 && return 0.0
    vals = Float64[]
    for i in 1:np, j in (i+1):np
        push!(vals, active[i, j] / max(d[i] * d[j], SMALL))
    end
    isempty(vals) ? 0.0 : maximum(abs.(vals))
end

function _subject_loglik_raw(subj, model, raw_i, sigma_add, sigma_prop, dt_max, residual_error)
    theta = _theta_from_raw(raw_i, model)
    yhat = predict_subject(model, theta, subj; dt_max=dt_max)
    any(!isfinite, yhat) && return -1e30
    var = _residual_var(yhat, sigma_add, sigma_prop, residual_error)
    return sum(_obs_loglik(obs, yhat[j], var[j]) for (j, obs) in enumerate(subj.observations))
end

function _subject_logpost(eta, subj, model, raw_pop, betas, covariate_effects, cov_idx,
                          omega_matrix, iiv_mask, sigma_add, sigma_prop, dt_max, residual_error)
    eta_i = collect(eta)
    yhat = _predict_subject_raw_cov(model, raw_pop, betas, covariate_effects, cov_idx,
                                    eta_i, subj; dt_max=dt_max)
    return _logpost_de_prediction(eta, yhat, subj, omega_matrix, iiv_mask, sigma_add, sigma_prop,
                                  residual_error)
end

"""Le log-postérieur d'un sujet à partir de sa prédiction DÉJÀ FAITE en `eta` : la seconde moitié de
`_subject_logpost`, séparée pour que la recherche du mode de la marginale réutilise une prédiction au
lieu de la refaire (levier 2, 31/10). Mêmes opérations dans le même ordre : le résultat est au bit près."""
function _logpost_de_prediction(eta, yhat, subj, omega_matrix, iiv_mask, sigma_add, sigma_prop,
                                residual_error)
    any(!isfinite, yhat) && return -1e30
    var = _residual_var(yhat, sigma_add, sigma_prop, residual_error)
    ll = sum(_obs_loglik(obs, yhat[j], var[j]) for (j, obs) in enumerate(subj.observations))
    prior = _random_effect_logprior(eta, omega_matrix, Vector{Bool}(iiv_mask))
    return ll + prior
end

"""
    _laplace_trace_demandee() -> Bool

`PKDT_B_LAPLACE_TRACE` demande-t-il la trace des ingrédients du terme de Laplace ?

POURQUOI CETTE TRACE EXISTE. Un corpus qui ne stocke que le BIC est DATÉ PAR LA FORMULE QUI L'A
PRODUIT. Le jour où le plancher du terme de Laplace a changé — parce qu'il RÉCOMPENSAIT la
non-identifiabilité d'environ 20 points par direction non identifiée — les 7 680 ajustements du
KB v7 sont devenus incomparables à ceux du v8, et la seule façon de les récupérer était de tout
réajuster : deux semaines de calcul perdues pour un changement de trois lignes.

Or `nll̂ᵢ`, le nombre d'η actifs, le spectre de la hessienne au mode et celui d'Ω ne dépendent
d'AUCUN choix de critère. Les stocker rend le corpus réutilisable sous un critère qui n'existe
pas encore — on recalcule l'OFV, et donc le BIC, sans refaire un seul ajustement.

ABSENTE PAR DÉFAUT : elle coûte N × na valeurs propres par ajustement, et le KB en compte des
milliers. C'est un instrument de campagne, pas de production.
"""
_laplace_trace_demandee()::Bool = get(ENV, "PKDT_B_LAPLACE_TRACE", "") in ("1", "true", "TRUE")

"""VRAISEMBLANCE MARGINALE par approximation de Laplace — intègre SUR les η au lieu de conditionner.

POURQUOI (R1). `_objective` calcule la vraisemblance CONDITIONNELLE aux EBE : les η y sont tenus
fixes et son argument `omega` n'est jamais lu. Deux conséquences, toutes deux fausses :
  · un modèle qui RÉDUIT Ω (une covariable qui explique de la variabilité) n'en tire aucun crédit,
    puisque l'objectif ne voit pas Ω du tout ;
  · comparer deux niveaux d'IIV revient à comparer deux quantités qui n'intègrent pas le même
    nombre de dimensions.
D'où : le ΔBIC de M3 (covariables), de M4 (retrait d'η), de M5 (erreur résiduelle), de M6 (formes)
et le critère d'arrêt de M7 reposaient tous sur une grandeur qui ne mesure pas ce qu'ils croient.

CE QUI EST CALCULÉ ICI, par sujet :
    log p(y_i) ≈ −nll(η̂_i) + (n_a/2)·log(2π) − ½·log|H_i|
avec `nll = −log p(y_i|η) − log p(η)` (c'est exactement `−_subject_logpost`, qui inclut déjà le
terme de prior), η̂ le mode, et H la hessienne de `nll` au mode.

Deux choix qui comptent :
  · la hessienne est **complète**, pas seulement diagonale : l'approximation diagonale ignore les
    corrélations entre η et pénalise injustement les modèles à effets aléatoires corrélés (le
    compromis Q/V1/V2 du 2-cmt) ;
  · le mode est cherché par **Newton amorti démarré sur les η du SAEM**, qui en sont déjà proches —
    la hessienne servant de toute façon au terme de Laplace, le pas de Newton est presque gratuit.
    Pas d'Optim : ce module ne dépend que de LinearAlgebra/Random/Statistics/Dates.

⚠️ PÉNALITÉ BIC : `log(n_obs)`, pas `log(N_sujets)`. Vérifié sur les références du dépôt —
théophylline nlmixr2 donne logLik 27,117, AIC −40,234, BIC −20,055, d'où k = 7 et n = 132, soit le
nombre d'OBSERVATIONS. Le moteur legacy utilise `log(N)` ; on suit nlmixr2, qui est notre référence.

Renvoie `(ofv_marginal, eta_map)` où `ofv_marginal = −2·Σᵢ log p(yᵢ)`."""
struct _DeadlinePassed <: Exception end

# Part du budget d'un ajustement laissée à sa boucle SAEM ; le reste va à la vraisemblance
# marginale de Laplace, calculée après. Voir la boucle principale de `fit_saem`.
const _LOOP_SHARE_OF_BUDGET = 0.8

"""Nombre de fils pour la boucle par sujet de la marginale. `1` rend le comportement SÉRIE, ce qui
permet au banc de comparer les deux dans le MÊME binaire. Par défaut, les fils de Julia."""
function _marginal_fils()
    return max(1, something(tryparse(Int, get(ENV, "PKDT_B_MARGINAL_FILS", "")),
                            Threads.nthreads()))
end

"""Le compte de fils EFFECTIF pour un modèle, et la BASE dont il le tient.

Rend `(fils, base)` avec `base` dans `operateur_declare` / `integrateur` / `nthreads`.

⚠️ `PKDT_B_MARGINAL_FILS` EXPLICITE GAGNE, ET CE N'EST PAS UNE POLITESSE. Une politique automatique
qui ne se laisse pas surcharger devient INFALSIFIABLE : le banc qui l'a établie ne pourrait plus
faire tourner son bras à quatre fils sur un modèle EDO, donc personne ne pourrait mesurer qu'elle a
raison. Une politique qui supprime la mesure de son propre bien-fondé est pire qu'un réglage manuel.

LA POLITIQUE : un fil quand le modèle passe CERTAINEMENT par l'intégrateur. Mesuré par le couloir
MetaPK le 2026-10-31, sur un même nœud, OFV identique au bit dans les quatre configurations :
    EDO           drug_09 2cmt_iv_mm (60 sujets)          -t 4 : 92,4 s  ·  -t 1 : 50,4 s   ×1,83
                  Woillard 2cmt_lag_mm_Ffix (186 sujets)  -t 4 : 411,4 s ·  -t 1 : 196,1 s  ×2,1
    forme close   drug_03 2cmt_iv                         -t 4 :  0,8 s  ·  -t 1 :  1,5 s   ×1,9 DANS L'AUTRE SENS
                  Woillard 2cmt_transit_Ffix (186 sujets)  -t 4 : 10,8 s ·  -t 1 : 24,0 s   ×2,2 DANS L'AUTRE SENS
Le discriminant n'est donc PAS le nombre de sujets — c'est l'intégrateur. `-t 1` partout aurait
DOUBLÉ les ajustements en forme close, ce qui est pourquoi la politique est par MODÈLE et pas par job.
La cause de la contention dans l'EDO reste ouverte : les comptes de l'intégrateur sont identiques à 1
et à 4 fils et le coût par appel est ×9, donc ce n'est pas le calcul ; et le temps GC est le même
(0,41 contre 0,45 s pour 2,0 Go), donc ce n'est pas la pause d'arrêt général."""
function _marginal_fils_effectif(model)
    declare = tryparse(Int, get(ENV, "PKDT_B_MARGINAL_FILS", ""))
    declare === nothing || return (max(1, declare), "operateur_declare")
    _certainement_edo(model) && return (1, "integrateur")
    return (max(1, Threads.nthreads()), "nthreads")
end

"""Découpe `1:n` en au plus `k` tranches contiguës de tailles aussi égales que possible. Des
tranches CONTIGUËS, et non un entrelacement : chaque tâche parcourt des sujets voisins, et surtout
le découpage ne change RIEN au résultat, puisque la réduction se fait ensuite dans l'ordre des
sujets."""
function _decouper_en_tranches(n::Int, k::Int)
    k = max(1, min(k, n))
    base, reste = divrem(n, k)
    out = Vector{Tuple{Int,Int}}(undef, k)
    lo = 1
    for t in 1:k
        len = base + (t <= reste ? 1 : 0)
        out[t] = (lo, lo + len - 1)
        lo += len
    end
    return out
end

"""
    _marginal_newton_max() -> Int

Le PLAFOND d'itérations de Newton par sujet dans la vraisemblance marginale. `PKDT_B_MARGINAL_NEWTON_MAX`,
**défaut 50** depuis le 2026-10-11, contre **4** auparavant. Le changement a été autorisé par
le couloir O sur un contrôle apparié à critère écrit AVANT la mesure (job 1437357,
`docs/pillar_b_measurements/bnewton_controle_apparie_2026-10-11.json`) : **θ, RSE et IC95 sont
IDENTIQUES aux plafonds 4, 50 et 200** — le plafond n'agit qu'après la boucle, donc il ne peut
pas déplacer un ajustement, seulement rendre son objectif rapporté plus exact. Aucune décision
de structure ne change sur le banc, et le surcoût est indiscernable du bruit d'horloge.

⚠️ TROIS RÉSERVES QUI ACCOMPAGNENT CE DÉFAUT, et qui sont au registre :
1. **tout OFV et tout BIC publiés avant le 2026-10-11 portent la troncature de l'ancien
   défaut**, qui dépend du point : mesurée −3,30 au point de campagne Woillard et +6,69 au
   point (b), donc une amplitude de ~10 points AVEC changement de signe ;
2. **le banc qui valide l'innocuité est 8 à 17 fois moins sensible que le cas qui a révélé le
   défaut** : le déplacement y vaut 0,11 à 0,40 point (théophylline, warfarine, tobramycine,
   vancomycine) contre 3,30 et 6,69 sur Woillard. L'innocuité est établie LÀ, pas partout ;
3. **les décisions de structure antérieures prises à moins de 10 points de BIC
   (`BIC_TIE_TOL`) sur des modèles de la classe Woillard sont à relire.**

⚠️ CE QU'IL Y AVAIT, ET CE QUE ÇA CACHE. La boucle porte DÉJÀ un critère de convergence
(`maximum(abs, g) < 1e-6 && break`), mais sous un plafond de **4**. C'est donc « s'arrêter tôt si
convergé, sinon ABANDONNER à 4 ». Depuis un départ CHAUD — la fin d'un ajustement, où les η sont
déjà près de leur mode — quatre pas suffisent souvent. Depuis η = 0, non : mesuré le 2026-10-06,
une évaluation à zéro itération de NOTRE PROPRE point de campagne rendait −10 829 au lieu de
−17 630, soit **6 804 points** d'écart, uniquement parce que l'optimisation INTERNE n'avait pas
convergé (job 1247607_2).

L'HYPOTHÈSE QUE CELA SOULEVAIT EST MESURÉE, ET ELLE EST FAUSSE EN L'ÉTAT (2026-10-11,
`docs/pillar_b_measurements/plafond_newton_et_troncature_2026-10-11.json`). Elle disait : « si nos
résidus face à l'IS sont eux aussi la troncature à 4 pas, un plafond plus haut les ferait
RÉTRÉCIR ». Au point de campagne, le résidu CROÎT — de 3,75 à 7,06 — parce que la troncature
déplaçait notre OFV VERS l'IS. Trois lectures du MÊME point le séparent :

  évaluation froide, plafond 4   : −10 829,06  (écart 6 804,25 · 186/186 sujets non convergés)
  évaluation froide, plafond 50  : −17 626,2485 (écart 7,06 · 139/186)   ← job 1247633_2
  évaluation froide, plafond 200 : −17 626,2484 (écart 7,06 · 137/186)   ← job 1247634_2
  l'AJUSTEMENT lui-même (chaud, 4) : −17 629,5488 (écart 3,75) ← le chiffre que nos manifestes portent

Donc : (i) le froid est CONVERGÉ dès 50 — le 200 achète 0,0001 point ; (ii) la troncature de
**3,3003 points** est dans l'AJUSTEMENT, pas dans l'évaluation ; (iii) le résidu d'une évaluation
froide convergée vaut 7,06 au point de campagne et **1,42** au point FeRx — non nul et DÉPENDANT DU
POINT, c'est donc l'écart Laplace-vs-IS authentique et non une troncature.

⚠️ CE QUE CELA NE DIT PAS, et c'est l'item `Bnewton` resté ouvert : rien sur ce qu'un plafond plus
haut ferait AUX AJUSTEMENTS. Le savoir demande de RE-AJUSTER à 50 et de regarder si le point atteint
est meilleur. Et la troncature de 3,30 n'est mesurée QU'AU point de campagne : si elle varie d'un
point à l'autre, elle entre dans nos comparaisons de BIC entre modèles.

Le nombre de sujets dont la boucle sort SANS avoir satisfait le critère est compté et rapporté
(`marginal_newton_not_converged`) : un plafond atteint en silence est ce qui a produit les 6 804
points.
"""
function _marginal_newton_max()
    v = get(ENV, "PKDT_B_MARGINAL_NEWTON_MAX", "")
    isempty(v) && return 50
    n = tryparse(Int, v)
    n === nothing && error("PKDT_B_MARGINAL_NEWTON_MAX = « $v » n'est pas un entier")
    (1 <= n <= 500) || error("PKDT_B_MARGINAL_NEWTON_MAX = $n hors de [1, 500]")
    return n
end

function _marginal_objective(subjects, model, raw_pop, betas, covariate_effects, cov_idx,
                             eta_start, omega_matrix, iiv_mask, sigma_add, sigma_prop,
                             dt_max, residual_error;
                             n_newton::Int=_marginal_newton_max(), h::Float64=1e-3,
                             trace::Union{Nothing,Vector{Dict{String,Any}}}=nothing,
                             resume::Union{Nothing,Dict{String,Any}}=nothing,
                             deadline::Float64=Inf)
    np = length(raw_pop)
    # Combien de sujets sortent de Newton SANS avoir satisfait `max|g| < 1e-6`. Un plafond atteint
    # en silence est exactement ce qui a produit les 6 804 points d'écart du 2026-10-06.
    n_newton_non_converge = 0
    # ── CE QUI DISTINGUE UN MODE EXCELLENT D'UN MODE INUTILISABLE ─────────────────────────────
    # Le COMPTE de non-convergés ne le distingue pas, et c'est mesuré (18/10, jobs 1619426 et
    # 1619434, base F3, 99 sujets) : à un plafond de 50 comme de 500, le compte vaut 68/99 — mais
    # le `max|g|∞` passe de **0,206 à 9,95e-05**, et le nombre de sujets sous 1e-4 de 94/99 à
    # 99/99. Le compte est donc la statistique MUETTE ; la DISTRIBUTION du gradient est celle qui
    # parle. Deux vecteurs de 99 flottants : le coût est nul, et il était déjà payé — ces valeurs
    # n'allaient que dans `trace`, qui n'existe que sous `PKDT_B_LAPLACE_TRACE=1`, donc jamais.
    _motifs_sortie = Dict{String,Int}()
    _grads_inf = Float64[]
    mask = Vector{Bool}(iiv_mask)
    act = findall(mask)
    na = length(act)
    N = length(subjects)
    eta_map = zeros(N, np)
    logmarg = 0.0

    # ── PARALLÉLISME PAR SUJET — et les CINQ états partagés qu'il fallait d'abord retirer ───────
    # Les sujets sont indépendants dans la marginale : chacun cherche son propre mode conditionnel
    # par Newton. Mesuré le 2026-10-22 (job 1697984, référence bornée, 186 sujets) : la marginale
    # pèse **250,5 s des 467,2 s** d'un ajustement, la FIM 4,9 s.
    #
    # ⚠️ LA BIT-IDENTITÉ EST LA CONDITION, et elle interdit trois raccourcis :
    #   · `logmarg += …` depuis plusieurs tâches donnerait un ordre de sommation variable, donc un
    #     OFV qui dépend du nombre de fils. Chaque sujet écrit SA case, et la somme se fait APRÈS,
    #     dans l'ordre des sujets — pas par `sum()`, qui somme par paires et ne rendrait pas le
    #     même dernier chiffre que l'accumulation série d'origine ;
    #   · le compte de non-convergés et les normes de gradient passaient par `+= 1` et `push!` :
    #     une case par sujet, réduites ensuite dans l'ordre ;
    #   · `return` depuis une tâche ne sort pas de la fonction. L'échéance lève donc un DRAPEAU et
    #     la fonction rend `+Inf` pour L'ENSEMBLE après la boucle, ce qui est aussi le contrat
    #     anytime du SAEM : un objectif partiel ne doit jamais passer pour un objectif.
    #   · un `rethrow()` dans une tâche remonterait en `TaskFailedException` et changerait le type
    #     d'erreur vu par l'appelant : les exceptions sont STOCKÉES et relancées après la boucle,
    #     dans l'ordre des sujets, donc de façon déterministe.
    # Les tampons d'intégration, eux, sont déjà PAR TÂCHE depuis le 2026-10-04
    # (`task_local_storage`, cf. `_ts5_buffers`) — c'était la condition posée par l'item E5.
    #
    # ⚠️ ET LE CHEMIN TRACÉ RESTE SÉRIE : `trace` est rempli par `push!`, dont l'ORDRE est la
    # lecture même du diagnostic. Un verrou le rendrait sûr mais pas ordonné. Une trace est un
    # chemin de diagnostic, pas le chemin chaud : elle ne perd rien à rester série.
    _contribs = zeros(N)
    # ⚠️ `Vector{Bool}` ET NON `falses(N)` : un `BitVector` empaquette 64 éléments par mot machine,
    # donc deux tâches qui écrivent des INDEX DISTINCTS du même mot font une lecture-modification-
    # écriture concurrente et PERDENT des bits. La boucle ci-dessous est `Threads.@spawn` avec UNE
    # TÂCHE PAR SUJET, et `marginal_modes_not_converged` est le compteur que le couloir O a pris
    # pour CRITÈRE de la bascule du terme de variance (2026-10-25) : un critère ne peut pas reposer
    # sur un conteneur qui perd des écritures. Un `Vector{Bool}` donne un octet par élément, et des
    # écritures sur des octets distincts ne se marchent pas dessus.
    _nonconv = fill(false, N)
    _grads_par_sujet = fill(NaN, N)
    # Les trois genres de pas de la recherche du mode, comptés TOUJOURS (pas sous une trace) :
    # Newton pur, Newton ridgé (une direction sans courbure), et le repli sur le gradient.
    # ⚠️ ATOMIQUES, ET MESURÉ AVANT D'ÊTRE ÉCRIT. Ces trois compteurs étaient des locaux CAPTURÉS
    # incrémentés par `+= 1` à l'intérieur du `Threads.@spawn` ci-dessous : une course franche, qui
    # PERD des incréments. Mesuré le 2026-10-25 sur 40 sujets, quatre répétitions à graine et entrée
    # identiques : à UN fil, `marginal_newton_steps` vaut 606 les quatre fois ; à HUIT fils,
    # 604 / 603 / 604 / 602 — toujours SOUS la valeur vraie, signature des incréments perdus.
    # L'objectif, lui, est resté identique AU BIT dans les huit runs : l'estimation est sûre aux
    # fils, c'était le DIAGNOSTIC qui ne l'était pas.
    # ⚠️ ET CE N'EST PAS QU'UN CHIFFRE DE CONFORT : un diagnostic qui varie à entrée constante
    # interdit tout témoin d'identité au bit qui inclut les diagnostics — donc celui de la VPC
    # différée et celui du levier (d), tous deux en cours. C'est ce qui a d'abord fait croire que le
    # différé de la VPC n'était pas neutre.
    _pas_newton_sans_iov = Threads.Atomic{Int}(0)
    _pas_ridge_sans_iov = Threads.Atomic{Int}(0)
    _replis_gradient_sans_iov = Threads.Atomic{Int}(0)
    # Combien de départs la recherche du mode a payés pour ce sujet (règle a′). Publié : un surcoût
    # qui ne se lit nulle part est un surcoût qu'on redécouvre en lisant une horloge.
    _departs_par_sujet = ones(Int, N)
    _seuil_mode = _mode_seuil_grad()
    _sup_mode = _mode_departs_sup()
    _err_par_sujet = Vector{Any}(nothing, N)
    _echeance_depassee = Threads.Atomic{Bool}(false)
    # La politique par MODÈLE (`_marginal_fils_effectif`) remplace `_marginal_fils()` ici : un
    # modèle sur l'intégrateur tourne à UN fil, les autres gardent `nthreads`. La BASE est exportée.
    _fils_eff, _base_fils = _marginal_fils_effectif(model)
    _nfils = (trace === nothing && N > 1) ? min(_fils_eff, N) : 1
    # ⚠️ UNE TÂCHE PAR SUJET, et NON une tranche par fil. Mesuré le 2026-10-22 (job 1698003) : avec
    # des tranches contiguës de 47 sujets, le gain plafonnait à **÷1,23 à 16 fils** là où la part
    # parallélisable (la marginale, 250,5 s sur 467,2) en promet ÷2 — signature d'un DÉSÉQUILIBRE
    # de charge. Et il était prévisible : le coût par sujet de Woillard s'étale sur un facteur **15**
    # (note « coût par sujet sur Woillard »), donc une tranche contiguë hérite de la queue coûteuse
    # et tous les autres fils l'attendent.
    # Une tâche par sujet laisse l'ordonnanceur équilibrer ; 186 tâches pour ~1,3 s de travail
    # chacune, l'ordre de grandeur d'une tâche Julia étant la microseconde. Et cela ne change RIEN
    # au résultat, puisque la réduction se fait dans l'ordre des sujets quoi qu'il arrive.
    _tranches = _decouper_en_tranches(N, _nfils == 1 ? 1 : N)

    @sync for (_lo, _hi) in _tranches
        Threads.@spawn for i in _lo:_hi
        # ── L'ÉCHÉANCE S'APPLIQUE ICI AUSSI, ET C'EST ICI QU'ELLE MANQUAIT LE PLUS ──────────────
        # Profilé le 2026-09-14 sur `1cmt_transit_mm` (24 sujets, Km effondré à 0 par une graine) :
        # 99,6 % du temps d'un ajustement était dans CETTE fonction, appelée une fois APRÈS la boucle
        # SAEM — la boucle, bornée par itération, n'en prenait que 0,25 %. Au point dégénéré, le
        # Tsit5 rejette ses pas et retombe sur le filet à dt_max/64 : des milliers de pas par
        # résolution, × 4 Newton × la hessienne par différences finies × N sujets. Un candidat
        # « borné à 1 800 s » en coûtait 6 232 sur warfarin, et deux jeux de la POC v13 ont atteint
        # les 48 heures. Passée l'échéance, l'objectif rend +Inf : le fit PERD l'arbitrage par
        # construction, et le drapeau `marginal_objective_truncated` dit pourquoi. Un −1e30 par sujet
        # manquant aurait produit un nombre qui ressemble à une vraisemblance sans en être une.
        if time() > deadline
            _echeance_depassee[] = true
            continue
        end
        subj = subjects[i]
        try
        nll_full(e) = -_subject_logpost(e, subj, model, raw_pop, betas, covariate_effects, cov_idx,
                                        omega_matrix, mask, sigma_add, sigma_prop,
                                        dt_max, residual_error)
        if na == 0
            # Aucun effet aléatoire : la marginale EST la vraisemblance.
            v = nll_full(zeros(np))
            _contribs[i] = isfinite(v) ? -v : -1e30
            trace === nothing || push!(trace, Dict{String,Any}(
                "id" => String(getfield(subj, :id)), "nll_hat" => v, "n_eta_actifs" => 0,
                "n_obs" => length(getfield(subj, :observations)),
                "eig_hessienne" => Float64[], "eig_omega" => Float64[],
                # Sans effet aléatoire il n'y a ni hessienne ni terme (na/2)·log 2π : un log|H|
                # nul laisse `−nll̂` seul, ce qui EST la contribution. Écrire autre chose ici
                # ferait diverger le recalcul de l'OFV du moteur sur les modèles sans IIV.
                "log_det_utilise" => 0.0, "contribution" => isfinite(v) ? -v : -1e30))
            continue
        end

        expand(z) = (e = zeros(np); @inbounds for (j, p) in enumerate(act); e[p] = z[j]; end; e)
        # `objr` et `predict_z` sont les DEUX portes vers l'ODE dans cette fonction (Newton et recherche
        # linéaire par `objr`, hessienne par `predict_z`), et chacune vérifie l'échéance (levier 2, 31/10 :
        # elles partagent `_pred_vue`, qui sert une prédiction déjà faite). Vérifier ICI donne une granularité d'UNE
        # résolution (~7 s au pire point mesuré) au lieu d'un sujet entier (~50 résolutions,
        # 369 s : mesuré, un plafond de 120 s rendait en 489). `_DeadlinePassed` remonte
        # proprement jusqu'au `return Inf` ci-dessous, sans laisser un NaN se faire passer pour
        # une vraisemblance.
        # ── LEVIER 2 (MetaPK, 31/10) : UNE PRÉDICTION PAR POINT, PAS DEUX ─────────────────────────
        # Mesuré (chrono_mm_levier_marginale_2026-10-31.json) : à chaque pas de Newton, `hess_gn` refaisait
        # en zl et zl ± h·e_j les 1 + 2·na prédictions que le gradient venait de faire aux MÊMES points —
        # 9,46 résolutions sur 19,14 par pas, 49 % de la marginale. `objr` et `predict_z` passent donc par
        # `_pred_vue`, qui sert la prédiction déjà faite quand un cache `vues` est fourni.
        # Le cache vit dans UN appel à `_descente`, jamais au-delà : `raw_pop`, `betas`, `subj`, `dt_max`
        # changent d'un sujet et d'une itération SAEM à l'autre, et un cache plus durable servirait les
        # valeurs d'un autre (B, 31/10). Clé AU BIT (les mots de 64 bits de z) ; une absence recalcule.
        _pred_brute(z) = _predict_subject_raw_cov(model, raw_pop, betas, covariate_effects, cov_idx,
                                                  expand(z), subj; dt_max=dt_max)
        _pred_vue(z, vues) = vues === nothing ? _pred_brute(z) :
                             get!(() -> _pred_brute(z), vues, collect(reinterpret(UInt64, z)))
        objr(z, vues=nothing) = (time() > deadline && throw(_DeadlinePassed()); -_logpost_de_prediction(
                                     expand(z), _pred_vue(z, vues), subj, omega_matrix, mask,
                                     sigma_add, sigma_prop, residual_error))
        # ── HESSIENNE DE GAUSS-NEWTON, PAS DE DIFFÉRENCES FINIES DU SECOND ORDRE ──────────────
        # Mesuré le 2026-09-20 sur `sim_2cmt_lag_cov` : un 2-cmt posé EXACTEMENT sur la solution
        # du 1-cmt (Q = 1e-6, prédictions identiques à 4e-7) recevait un OFV marginal de 15 points
        # MEILLEUR — invariant au nombre de pas de Newton (4 à 64), nul à ω effondré, croissant
        # avec ω des directions plates. La trace de Laplace le lisait sujet par sujet : les valeurs
        # propres des directions PARTAGÉES changeaient (21,4 → 13,3) alors que le mode est le même.
        # Sur une direction quasi dégénérée, la forme close biexponentielle est numériquement
        # instable, et `(f(z+h+h) − … )/(4h²)` amplifie ce bruit par 250 000 : la Hessienne était
        # corrompue là où le modèle est le moins identifiable, et −½·log|H| le récompensait.
        # Un modèle emboîté ne peut pas avoir une meilleure vraisemblance que celui qui le
        # contient ; ce critère (le 3 du protocole apparié) était violé de 15 points par le seul
        # calcul du terme de Laplace.
        #
        # J′WJ + Ω⁻¹ n'emploie que des dérivées PREMIÈRES des prédictions (bruit/h, pas bruit/h²),
        # est définie positive par construction (le plancher devient une sécurité, plus une
        # correction), et coûte 2·na prédictions au lieu de 2·na² évaluations de l'objectif. C'est
        # l'approximation de FOCE-I et de Monolix ; les termes de second ordre de l'erreur
        # proportionnelle sont négligés, comme chez eux. Une observation censurée ne porte pas de
        # courbure ici (poids nul) : approximation, dite.
        Ω_act_inv = try inv(Symmetric(_project_spd(omega_matrix[act, act]))) catch; Matrix{Float64}(I, na, na) .* SMALL end
        # L22 (d2) : la hessienne de Gauss-Newton faisait 2·na + 1 prédictions SANS l'échéance, que seul
        # `objr` vérifiait. Sous une superposition d'équilibre qui ne converge pas en 500 cycles, une
        # prédiction coûte des minutes et la marginale d'UN sujet durait des heures (7 892 s mesurées pour
        # un plafond de 3 600 s). Même test, même exception : un dépassement est borné par UNE prédiction.
        predict_z(z, vues=nothing) = (time() > deadline && throw(_DeadlinePassed()); _pred_vue(z, vues))
        function hess_gn(z, vues=nothing)
            y0 = predict_z(z, vues)
            any(!isfinite, y0) && return Matrix(Ω_act_inv)
            nobs_i = length(y0)
            J = zeros(nobs_i, na)
            for j in 1:na
                zp = copy(z); zp[j] += h; zm = copy(z); zm[j] -= h
                yp = predict_z(zp, vues); ym = predict_z(zm, vues)
                (all(isfinite, yp) && all(isfinite, ym)) || (J[:, j] .= 0.0; continue)
                J[:, j] .= (yp .- ym) ./ (2h)
            end
            var = _residual_var(y0, sigma_add, sigma_prop, residual_error)
            w = [subj.observations[k].censored ? 0.0 : 1.0 / max(Float64(var[k]), SMALL) for k in 1:nobs_i]
            # Le terme de variance de l'information attendue, s'il est armé : MÊME jacobienne, un
            # poids de plus. Il entre dans les pas ET dans le log|H|, parce que c'est cette matrice
            # qui sert aux deux — laisser deux approximations dans un même objectif est le défaut
            # que le correctif de `d68665c5` a justement retiré du chemin IOV.
            _focei_variance_term() &&
                (w = w .+ _poids_variance_focei(y0, var, sigma_prop, residual_error,
                                                subj.observations, nobs_i))
            return Matrix(Symmetric(J' * (w .* J) + Ω_act_inv))
        end

        # ── LES DÉPARTS DE LA RECHERCHE DU MODE (règle a′, 2026-10-24) ──────────────────────
        # Un SEUL départ — l'η du SAEM — laissait le mode dépendre de l'endroit d'où l'on partait.
        # Mesuré le 2026-10-24 (job 1700170) : sur la base de `chaine_B4`, le sujet « 2 » recevait
        # DEUX modes distincts selon le départ (Δnll au mode 1,144, Δlog|H| 0,602), et à lui seul il
        # déplaçait l'OFV de la base de 2,887 points — 99,9 % de l'écart entre les deux chemins,
        # pendant que les 98 autres s'accordaient à mieux que 0,003. Deux effets de bibliothèque de
        # l'article (−4,82 sur KTR, −2,35 sur V1) sont PLUS PETITS que ce décalage.
        #
        # ⚠️ LE MODE SE CHOISIT SUR L'OBJECTIF MAP, JAMAIS SUR LA CONTRIBUTION DE LAPLACE. `objr`
        # est le log-postérieur négatif au mode : c'est l'objectif que Newton minimise, donc le
        # critère légitime. Choisir sur la contribution (qui porte en plus le −½·log|H|) serait
        # CUEILLIR le meilleur OFV, c'est-à-dire fabriquer de la vraisemblance par le choix du
        # départ. Sur le sujet « 2 » les deux critères désignent le même départ ; la règle n'en
        # dépend pas (condition du couloir O).
        _depart_chaud = zeros(na)
        if eta_start !== nothing && size(eta_start, 1) >= i
            @inbounds for (j, p) in enumerate(act); _depart_chaud[j] = eta_start[i, p]; end
        end
        _depart_chaud = clamp.(_depart_chaud, -5.0, 5.0)
        # η = 0 est le mode du PRIOR : un départ qui ne dépend d'aucune histoire d'ajustement, donc
        # le seul qui rende la recherche comparable d'un chemin à l'autre.
        _departs = [_depart_chaud]
        all(iszero, _depart_chaud) || push!(_departs, zeros(na))

        # La descente, pour UN départ. Elle ne touche aucun état extérieur : elle RENVOIE son
        # résultat, et c'est le choix sur `f` qui décide ensuite. Sans cette séparation, un second
        # départ aurait écrasé les diagnostics du premier.
        function _descente(z_depart::Vector{Float64})
            vues = Dict{Vector{UInt64},Any}()           # levier 2 : le cache de CET appel, et de lui seul
            zl = clamp.(copy(z_depart), -5.0, 5.0)
            fl = objr(zl, vues)
            isfinite(fl) || (zl = zeros(na); fl = objr(zl, vues))
            grad_l = NaN
            motif_l = "plafond"
            crit_l = false
            for _ in 1:n_newton
                g = zeros(na)
                for j in 1:na
                    zp = copy(zl); zp[j] += h; zm = copy(zl); zm[j] -= h
                    fp = objr(zp, vues); fm = objr(zm, vues)
                    (isfinite(fp) && isfinite(fm)) || (g[j] = 0.0; continue)
                    g[j] = (fp - fm) / (2h)
                end
                Hl = hess_gn(zl, vues)
                grad_l = maximum(abs, g)
                if grad_l < 1e-6
                    crit_l = true
                    motif_l = "critere"
                    break
                end
                # Ridge si la hessienne n'est pas définie positive : on cherche un MINIMUM de nll.
                # Les trois genres de pas sont COMPTÉS : un repli silencieux est ce qui a laissé le
                # chemin IOV ramper pendant des mois (0 pas de Newton sur 2140, mesuré le 25/10).
                step = try
                    Hs = Symmetric(Hl)
                    ev = eigvals(Hs)
                    if minimum(ev) <= 1e-8
                        Threads.atomic_add!(_pas_ridge_sans_iov, 1)
                        Symmetric(Hl + (abs(minimum(ev)) + 1e-3) * I(na)) \ g
                    else
                        Threads.atomic_add!(_pas_newton_sans_iov, 1)
                        Hs \ g
                    end
                catch
                    Threads.atomic_add!(_replis_gradient_sans_iov, 1)
                    g .* 0.1
                end
                all(isfinite, step) || (motif_l = "pas_non_fini"; break)
                # Amortissement : on n'accepte un pas que s'il DIMINUE nll.
                accepted = false
                t = 1.0
                for _ in 1:6
                    zt = clamp.(zl .- t .* step, -5.0, 5.0)
                    ft = objr(zt, vues)
                    if isfinite(ft) && ft < fl
                        zl = zt; fl = ft; accepted = true; break
                    end
                    t *= 0.5
                end
                # ⚠️ ET ELLE SE NOMME. Sans cette affectation, une recherche linéaire calée sortait
                # avec le motif resté à "plafond" : le motif accusait le PLAFOND, et quiconque lit
                # `exit_reason` pour décider quoi faire aurait relevé le plafond — qui n'y change
                # rien, puisque la boucle n'a pas épuisé ses pas, elle a cessé de pouvoir descendre.
                accepted || (motif_l = "recherche_lineaire_calee"; break)
            end
            return (z = zl, f = fl, grad = grad_l, critere = crit_l, motif = motif_l)
        end

        # Les départs déclarés, puis des départs SUPPLÉMENTAIRES tant que le gradient reste au-dessus
        # du seuil. Ils sont tirés d'un générateur semé par (graine, index GLOBAL du sujet) : la
        # recherche reste DÉTERMINISTE et indépendante de tout découpage, comme `_graine_sujet`.
        _res = _descente(_departs[1])
        _n_dep = 1
        for k in 2:length(_departs)
            r = _descente(_departs[k]); _n_dep += 1
            isfinite(r.f) && (!isfinite(_res.f) || r.f < _res.f) && (_res = r)
        end
        if isfinite(_res.grad) && _res.grad > _seuil_mode && _sup_mode > 0
            _rng_mode = MersenneTwister(_graine_sujet(_MODE_GRAINE, i, 0))
            for _ in 1:_sup_mode
                r = _descente(clamp.(randn(_rng_mode, na) .* 0.5, -5.0, 5.0)); _n_dep += 1
                isfinite(r.f) && (!isfinite(_res.f) || r.f < _res.f) && (_res = r)
                (isfinite(_res.grad) && _res.grad <= _seuil_mode) && break
            end
        end
        z = _res.z
        f0 = _res.f
        _departs_par_sujet[i] = _n_dep

        # ── Newton amorti sur le sous-espace actif ──
        H = zeros(na, na)
        _critere_atteint = false
        # ⚠️ QUATRE SORTIES, ET LE BOOLÉEN N'EN DISTINGUE AUCUNE : (1) le critère `max|g| < 1e-6`,
        # (2) un pas non fini, (3) la recherche linéaire amortie calée après six divisions par deux,
        # (4) le plafond de pas réellement épuisé. L'avertissement attribue pourtant tout au PLAFOND
        # (« sous le plafond de N pas de Newton »), faux dans les cas (2) et (3). `exit_reason` les
        # sépare — et ce commentaire a lui-même CITÉ le correctif du cas (3) comme s'il était le
        # code pendant que la ligne disait encore `accepted || break`.
        #
        # ET LE CRITÈRE EST QUASI INATTEIGNABLE PAR CONSTRUCTION : `g` est une différence CENTRÉE de
        # pas `h = 1e-3`, dont l'erreur propre est d'ordre h² ≈ 1e-6, soit le seuil lui-même.
        # Mesuré : 0/6 modes « convergés » au plafond 4 et seulement 3/6 au plafond 500 sur six
        # sujets simulés. Multiplier le plafond par 125 n'en corrige que la moitié : la cause n'est
        # pas le plafond.
        #
        # Donc « n sujets non convergés » ne veut PAS dire « n modes mauvais ». Ce qui mesure la
        # qualité d'un mode est la NORME ATTEINTE du gradient, pas un booléen.
        # Les diagnostics sont ceux du départ RETENU, pas du dernier essayé.
        _grad_inf = _res.grad
        _motif_sortie = _res.motif
        _critere_atteint = _res.critere
        # (Levier 3, 31/10 : un premier `H = hess_gn(z)` se tenait ici, au MÊME z que la hessienne finale
        # ci-dessous, et aucune ligne entre les deux ne lit H ni ne change z : 1 + 2·na prédictions jetées par
        # sujet et par évaluation. Retiré. L'échéance que `hess_gn` vérifie (L22 d2) l'est par l'appel qui reste,
        # 1 + 2·na prédictions plus loin.)

        _critere_atteint || (_nonconv[i] = true)
        _motifs_sortie[_motif_sortie] = get(_motifs_sortie, _motif_sortie, 0) + 1
        isfinite(_grad_inf) && (_grads_par_sujet[i] = _grad_inf)
        eta_map[i, :] .= expand(z)
        nll_hat = f0

        # Hessienne finale au mode : Gauss-Newton (voir `hess_gn`).
        H = hess_gn(z)

        # ── log|H| — ET LE PLANCHER EST LA COURBURE DU PRIOR, PAS 1e-8 ─────────────────────────
        #
        # CE QUI ÉTAIT FAUX, ET CE QUE ÇA COÛTAIT. Sur un modèle SUR-PARAMÉTRÉ, la hessienne du
        # log-postérieur est quasi singulière dans les directions non identifiées. Deux défauts s'y
        # ajoutaient : la voie Cholesky n'appliquait AUCUN plancher, et la voie de repli en posait un
        # à `1e-8`, soit log ≈ −18,4 au lieu d'une courbure légitime de l'ordre de 1 à 12. Comme le
        # terme entre en `−0,5·log|H|`, **chaque direction non identifiée RAPPORTAIT environ
        # 20 points de −2 log L** au lieu d'être neutre.
        #
        # Mesuré sur le KB v7 (7 680 ajustements, 480 groupes) : un paramètre structurel
        # supplémentaire rapportait **21,8 points** de vraisemblance et n'en coûtait que **11** de
        # pénalité BIC. En cascade — dans 69 % des groupes le BIC s'améliorait quand le nombre de
        # paramètres augmentait, dans 62 % quand ω augmentait, dans 60 % quand le modèle NE
        # convergeait pas. Quand la vraie structure était battue, le gagnant était moins bon sur tous
        # les diagnostics et gagnait quand même 71 points. Réajuster la vérité avec trois fois plus
        # d'effort ne renversait AUCUN des 21 cas testés : ce n'était pas l'ajustement, c'était le
        # critère.
        #
        # LA CORRECTION. Le log-postérieur négatif a pour hessienne `H = H_vraisemblance + Ω⁻¹`, et
        # `H_vraisemblance ⪰ 0` au mode. Les valeurs propres de `H` ne peuvent donc pas descendre
        # sous la plus petite valeur propre de `Ω⁻¹` : tout ce qui passe dessous est du bruit
        # numérique. Le plancher est cette courbure-là, et il s'applique TOUJOURS — la voie Cholesky
        # est abandonnée, car une matrice techniquement définie positive mais quasi singulière
        # produit exactement le bonus qu'on cherche à supprimer.
        Ω_act = _project_spd(omega_matrix[act, act])
        ev_om = try eigvals(Symmetric(Ω_act)) catch; Float64[] end
        plancher = isempty(ev_om) ? SMALL : 1.0 / max(maximum(ev_om), SMALL)
        # Les valeurs propres AVANT plancher : ce sont elles l'ingrédient réutilisable. Stocker
        # le log|H| déjà planché daterait la trace du plancher qui l'a produite, c'est-à-dire
        # exactement le défaut qu'elle existe pour éviter.
        ev_H = try
            eigvals(Symmetric(H))
        catch
            copy(diag(H))
        end
        ld = sum(log, max.(ev_H, plancher))
        if !isfinite(ld)
            # Repli : la courbure du prior seul, i.e. |Ω_actif|⁻¹.
            ld = -sum(log(max(Float64(omega_matrix[p, p]), SMALL)) for p in act)
        end
        contrib = -nll_hat + (na / 2) * log(2π) - 0.5 * ld
        _contribs[i] = isfinite(contrib) ? contrib : -1e30
        trace === nothing || push!(trace, Dict{String,Any}(
            "id" => String(getfield(subj, :id)), "nll_hat" => nll_hat, "n_eta_actifs" => na,
            "n_obs" => length(getfield(subj, :observations)),
            "eig_hessienne" => collect(Float64, ev_H), "eig_omega" => collect(Float64, ev_om),
            "log_det_utilise" => ld, "n_departs_mode" => _departs_par_sujet[i],
            # ── LA CONVERGENCE DU MODE, PAR SUJET ────────────────────────────────────────────
            # Seul le COMPTE s'échappait (`n_newton_non_converge`) : `_critere_atteint` était
            # calculé par sujet puis jeté. Or la couche de découverte NN+PySR apprend
            # η_p = f(covariables) SUR CES MODES, et mesuré sur Woillard au plafond 50, **132 à 144
            # sujets sur 186** ne satisfont pas `max|g| < 1e-6`. Apprendre une forme sur des modes
            # non trouvés pour trois quarts des sujets, c'est en découvrir une qui n'existe pas — et
            # l'échec est STRUCTURÉ, les sujets les moins informatifs convergeant le moins bien,
            # donc le bruit est corrélé aux covariables qu'on cherche.
            #
            # Le consommateur doit pouvoir exclure, pondérer, ou au minimum RAPPORTER sur quels
            # sujets sa forme a été apprise. D'où ce drapeau, et le plafond employé à côté.
            "mode_converged" => _critere_atteint,
            # CE QUI MESURE LA QUALITÉ DU MODE, et ce que le consommateur doit lire : la norme
            # infinie ATTEINTE du gradient, et POURQUOI la boucle est sortie. Un sujet
            # `recherche_lineaire_calee` à `grad_inf = 3e-6` a un mode excellent ; le même motif à
            # `grad_inf = 1e-1` a un mode inutilisable. Le booléen les confond.
            "grad_inf_norm" => _grad_inf,
            "exit_reason" => _motif_sortie,
            "newton_cap" => n_newton,
            "contribution" => isfinite(contrib) ? contrib : -1e30))
        catch e
            if e isa _DeadlinePassed
                _echeance_depassee[] = true
            else
                _err_par_sujet[i] = e
            end
        end
        end
    end

    # ── LA RÉDUCTION, DANS L'ORDRE DES SUJETS ──────────────────────────────────────────────────
    # L'échéance d'abord : un objectif partiel ne doit jamais passer pour un objectif.
    _echeance_depassee[] && return Inf, eta_map
    # Puis les erreurs, relancées dans l'ordre des sujets pour que deux exécutions rendent la MÊME.
    for i in 1:N
        _err_par_sujet[i] === nothing || throw(_err_par_sujet[i])
    end
    # Puis la somme, sujet par sujet dans l'ordre — et NON par `sum()`, qui somme par paires.
    @inbounds for i in 1:N
        logmarg += _contribs[i]
    end
    n_newton_non_converge = count(_nonconv)
    @inbounds for i in 1:N
        isfinite(_grads_par_sujet[i]) && push!(_grads_inf, _grads_par_sujet[i])
    end

    # ⚠️ LE PLAFOND ATTEINT NE DOIT PAS ÊTRE SILENCIEUX. C'est un plafond tu qui a produit les
    # 6 804 points d'écart du 2026-10-06 : la vraisemblance marginale était calculée à des modes
    # conditionnels NON TROUVÉS, et rien ne le disait. Le compte sort donc dans le journal, avec le
    # plafond en vigueur et de quoi le relever.
    _g_tri = sort(_grads_inf)
    _quant(p) = isempty(_g_tri) ? NaN :
                _g_tri[clamp(ceil(Int, p * length(_g_tri)), 1, length(_g_tri))]
    _g_med, _g_q90 = _quant(0.5), _quant(0.9)
    _g_max = isempty(_g_tri) ? NaN : last(_g_tri)
    _n_plafond = get(_motifs_sortie, "plafond", 0)
    if n_newton_non_converge > 0
        # ⚠️ CE TEXTE A ÉTÉ RÉÉCRIT PARCE QUE L'ANCIEN DONNAIT UN CONSEIL QUE LA MESURE FALSIFIE.
        # Il disait : « les modes n'ont PAS convergé pour n/N sujet(s) SOUS LE PLAFOND de k pas […]
        # Relever avec PKDT_B_MARGINAL_NEWTON_MAX. » Mesuré le 18/10 sur la base F3 : à un plafond
        # de 50, **5 sujets seulement** sortaient par le plafond — 63 par une recherche linéaire
        # calée, qui n'a RIEN à voir avec le nombre de pas autorisés. Et relever à 500 laissait le
        # compte À 68/99. Le lecteur était donc envoyé régler un bouton qui explique 5 cas sur 68,
        # et la statistique qu'on lui montrait ne bougeait pas quand il le réglait.
        # Ce qui BOUGE, lui, c'est la qualité : `max|g|∞` 0,206 → 9,95e-05, et 94/99 → 99/99 sous
        # 1e-4. L'avertissement nomme donc les MOTIFS et la DISTRIBUTION, et ne parle du plafond
        # que lorsqu'il est effectivement en cause.
        _motifs_txt = join(["$(k) : $(v)" for (k, v) in
                            sort(collect(_motifs_sortie), by=x -> -x[2])], " · ")
        _conseil = _n_plafond > 0 ?
            "$(_n_plafond) sujet(s) ont épuisé le plafond de $(n_newton) pas : pour CEUX-LÀ, " *
            "relever PKDT_B_MARGINAL_NEWTON_MAX peut aider." :
            "AUCUN sujet n'a épuisé le plafond de $(n_newton) pas : relever " *
            "PKDT_B_MARGINAL_NEWTON_MAX ne changerait rien ici."
        @warn("vraisemblance marginale : le critère strict max|g| < 1e-6 n'est pas atteint pour " *
              "$(n_newton_non_converge)/$(N) sujet(s). ⚠️ LE COMPTE NE DIT PAS LA QUALITÉ DES " *
              "MODES — lire le gradient : médiane $(round(_g_med, sigdigits=3)), " *
              "q90 $(round(_g_q90, sigdigits=3)), MAX $(round(_g_max, sigdigits=3)). " *
              "Motifs de sortie — $(_motifs_txt). " * _conseil,
              n_sujets_non_converges=n_newton_non_converge, n_sujets=N, plafond=n_newton,
              grad_inf_median=_g_med, grad_inf_q90=_g_q90, grad_inf_max=_g_max,
              motifs=_motifs_sortie)
    end
    # ⚠️ ET LE COMPTE DOIT SORTIR, PAS SEULEMENT S'ENTENDRE. Mesuré le 18/10 sur la base F3 de
    # l'article : 68 sujets sur 99 n'atteignaient pas le critère, et AUCUN champ ne le portait. Le
    # `@warn` ci-dessus part dans un journal que personne ne relit six mois plus tard ; le détail
    # par sujet (`trace`) n'est collecté que sous `PKDT_B_LAPLACE_TRACE=1`, donc JAMAIS en
    # production, parce qu'il pèse un enregistrement par sujet. Et `marginal_truncated`, le seul
    # drapeau voisin, ne dit que « l'objectif n'est pas fini » : un ajustement dont tous les modes
    # sont introuvables mais dont la somme est finie passait pour sain.
    # Trois scalaires suffisent, et ils coûtent zéro : ils sont déjà calculés.
    resume === nothing || begin
        resume["modes_non_converges"] = n_newton_non_converge
        resume["n_sujets"] = N
        resume["newton_cap"] = n_newton
        # La DISTRIBUTION, parce que le compte est muet : voir l'avertissement ci-dessus et les
        # deux mesures qui l'ont établi (jobs 1619426 et 1619434).
        resume["grad_inf_median"] = _g_med
        resume["grad_inf_q90"] = _g_q90
        resume["grad_inf_max"] = _g_max
        # ── LE COMPTE AU SEUIL QUI DÉCIDE, 1e-4, et pas seulement au seuil strict 1e-6 ───────────
        # 1e-4 est le seuil de « mode UTILISABLE » de la règle a′ : c'est au-dessus de lui qu'elle
        # tire des départs supplémentaires. Le compte à 1e-6 dit donc « combien n'ont pas atteint le
        # critère STRICT », une question dont la réponse est presque toujours « beaucoup » et qui
        # n'informe personne (mesuré le 18/10 : compte identique à deux plafonds de Newton pendant
        # que `max|g|∞` passait de 0,206 à 9,95e-05). Le compte à 1e-4 dit « sur combien de sujets
        # a′ n'a PAS SUFFI », ce qui est la question. Demandé par le couloir O le 2026-10-25 après
        # qu'un `max|g|` de 49,86 est sorti d'un ajustement où a′ avait pourtant tiré ses départs
        # supplémentaires : à publier dans chaque résultat de l'article.
        resume["modes_au_dessus_1e4"] = count(>(1e-4), _grads_inf)
        resume["modes_au_dessus_1e2"] = count(>(1e-2), _grads_inf)
        resume["n_grads_finis"] = length(_grads_inf)
        resume["mode_exit_reasons"] = _motifs_sortie
        resume["pas_newton"] = _pas_newton_sans_iov[]
        resume["terme_variance_focei"] = _focei_variance_term()
        resume["pas_ridge"] = _pas_ridge_sans_iov[]
        resume["replis_gradient"] = _replis_gradient_sans_iov[]
    end
    return -2 * logmarg, eta_map
end


"""MODE REPRODUCTIBLE : aucune limite de temps ne décide d'un résultat.

⚠️ L'HORLOGE ATTEINT SEPT POINTS DE DÉCISION, pas un, et le chemin IOV en porte MOINS que l'autre —
c'est l'inventaire qui a décidé de la forme de cette garde (2026-10-25) :
  1. `adapter.jl` — `fit_deadline_expired()` entre deux graines de multistart décide si la graine k
     PART. Ce test exclut la première graine, par choix documenté ;
  2. `_fit_saem_iov` — `max_seconds × 0,8` en tête d'itération coupe la boucle ;
  3. `fit_saem` — le même test, et c'est le SEUL que porte aussi le chemin IOV ;
  4. `fit_saem`, pas M — une échéance à la maille du SUJET : `_coordinate_optimize` lève
     `_DeadlinePassed`, θ reste INCHANGÉ et la boucle casse. L'horloge choisit donc un θ À
     L'INTÉRIEUR d'une itération ;
  5. `_marginal_objective` — `objr` lève `_DeadlinePassed` par sujet : la recherche du mode d'un
     sujet peut être abandonnée, et la contribution de Laplace prise où elle en est ;
  6. `fit_saem` — les ERREURS-TYPES sont sautées si l'échéance est passée, `cov_status` devenant
     « skipped_time_budget ». Une horloge décide alors s'il EXISTE des RSE — donc l'estimabilité,
     donc ce que le Pilier C lit. C'est le site le plus lourd de conséquences et le moins visible ;
  7. `fit_saem` — la VPC reçoit la même échéance et peut se déclarer sautée.

POURQUOI DÉSARMER PLUTÔT QUE LEVER AUX SEPT SITES. Une garde qui doit lever à sept endroits peut se
déclencher à moitié, et un déterminisme partiel ressemble à du déterminisme. En mode reproductible,
AUCUNE horloge du moteur n'est donc armée : les échéances valent `Inf` et les tests de tête
d'itération ne s'exécutent pas. Le seul filet restant est le MUR SLURM, dont le déclenchement est un
ÉCHEC VISIBLE — tâche tuée, rien d'écrit — et non une troncature silencieuse. C'est la forme que le
couloir O a retenue le 2026-10-25 après avoir vu que la calibration ne pouvait PAS dimensionner un
filet : 11 des 47 cases MM × équilibre y sont censurées par la limite même qu'on cherchait à régler
(23,4 %), contre 0 % sur les cases linéaires hors équilibre — un biais de survie, donc un chiffre
qui rassure sans mesurer.

CE QUE CELA GARANTIT, et qu'un test épingle : en mode reproductible `stopped_on_time_budget` ne peut
PAS devenir vrai, et `cov_status` ne peut pas valoir « skipped_time_budget ». Si un budget est
néanmoins armé, il est IGNORÉ et un avertissement le dit — une seule fois, au début — plutôt que de
faire échouer tous les scripts qui exportent `PKDT_B_FIT_BUDGET_S`.

⚠️ ET L'HORLOGE DÉCIDE DÉJÀ, AUJOURD'HUI, hors de ce mode : `stopped_on_time_budget = 1` sur 423 des
5 350 lignes de KB v8 qui portent la colonne (7,9 %), et `tronque_par_budget = 1` sur 25 des 145
lignes rendues de la calibration (17,2 %). Ce mode ne prévient donc pas un risque futur : il corrige
un présent."""
function _mode_deterministe()
    v = lowercase(strip(get(ENV, "PKDT_B_DETERMINISTE", "")))
    isempty(v) && return false
    v in ("1", "true", "oui", "on") && return true
    v in ("0", "false", "non", "off") && return false
    error("PKDT_B_DETERMINISTE = « $v » : attendu 1/0, true/false, on/off, ou vide")
end

"""Dit UNE fois qu'un budget armé est ignoré en mode reproductible. Rend le mode, pour le publier."""
function _mode_horloge(max_seconds::Float64)
    det = _mode_deterministe()
    if det && max_seconds > 0
        @warn("PKDT_B_DETERMINISTE=1 : le budget moteur est IGNORÉ, aucune horloge ne décidera " *
              "d'un résultat. Le seul filet est le mur SLURM, dont le déclenchement est un échec " *
              "visible. Retirer PKDT_B_DETERMINISTE pour revenir au mode COÛT, où la limite " *
              "tronque et la ligne le déclare.", budget_ignore_s = max_seconds)
    end
    return det ? "reproductible" : "cout"
end

"""Terme de VARIANCE de l'information attendue — le second terme de l'information de Fisher d'une
gaussienne HÉTÉROSCÉDASTIQUE — derrière un drapeau, le temps de le mesurer.

`I = Jᵀ V⁻¹ J + ½·Jvᵀ V⁻² Jv`, où `Jv = ∂V/∂z` est la dérivée de la variance résiduelle par rapport
aux effets aléatoires. Nos DEUX hessiennes de Gauss-Newton (`hess_gn` et `hess_gn_iov`) ne portent
que le PREMIER terme. Omettre le second ABAISSE log|H|, donc l'objectif — et c'est le SENS de
l'écart mesuré contre nlmixr2 à θ fixé : −12,232713 sur `woillard_ferx.csv`, notre objectif étant
plus bas (`f3_identite_t4_iov_2026-10-25.json`).

ADOPTÉ LE 2026-10-25, DÉFAUT ACTIF, et le drapeau est GARDÉ À L'ENVERS (`=0` le désarme) pour
pouvoir rejouer un résultat de l'ancien régime sans remonter dans l'historique. Les mesures qui
l'ont décidé, à θ FIXÉ sur `woillard_ferx.csv` puis en AJUSTEMENT RÉEL sur `woillard_2011.csv` :
  · identité T4 : Δ contre nlmixr2 de −12,232713 à +0,393854 (tolérance 5 points écrite avant) ;
  · identité T2 : Δ de −4,517 à +0,616 — modèle DIFFÉRENT (θ autre, IIV sur quatre paramètres et
    non cinq, σ publiée, aucune covariable), donc le terme n'a pas été réglé sur le cas qui l'a
    motivé ;
  · ORDRE ΔOFV(T2 − T4) : écart au Δ de la réplique de +3,61 % à +0,10 % ;
  · ajustement réel, deux structures, seul le drapeau différant (job 1700898) : θ, Ω, σ ET les RSE
    IDENTIQUES AU BIT — le terme n'entre que dans la marginale FINALE, ni le balayage MH ni le pas M
    ne l'appellent, donc une estimation à structure imposée est intacte et seuls OFV et BIC bougent
    (+11,0287 sur n4, +14,9491 sur n5). L'ordre n4/n5 tient (n5 gagne des deux côtés), et le COMPTE
    de modes non convergés S'AMÉLIORE : 143/186 -> 139/186 sur n4, 142/186 -> 135/186 sur n5.
⚠️ CE QUI RESTE À SURVEILLER, consigné et non masqué : sur n5 le PIRE mode se dégrade d'un facteur
10,6 (max|g| 0,0233 -> 0,246) pendant que le compte s'améliore. Le critère du couloir O lit le
COMPTE ; le pire sujet est un DIAGNOSTIC à instrumenter, pas une porte. Et le terme SUR-CORRIGE
légèrement des deux côtés (+0,394 et +0,616) : notre ½·Jvᵀ V⁻² Jv et celui de nlmixr2 ne sont pas la
même implémentation au dernier chiffre.

LE CALCUL NE COÛTE AUCUNE PRÉDICTION DE PLUS. Avec `V = σ_add² + (σ_prop·|ŷ|)²`, on a
`∂V/∂z = 2σ_prop²·ŷ·J`, donc le second terme vaut `Jᵀ·diag(2σ_prop⁴·ŷ²/V²)·J` : la MÊME jacobienne,
un poids de plus. En erreur purement additive il s'annule de lui-même."""
function _focei_variance_term()
    v = lowercase(strip(get(ENV, "PKDT_B_FOCEI_VARIANCE_TERM", "")))
    isempty(v) && return true          # ADOPTÉ : le défaut est ACTIF depuis le 2026-10-25
    v in ("1", "true", "oui", "on") && return true
    v in ("0", "false", "non", "off") && return false
    error("PKDT_B_FOCEI_VARIANCE_TERM = « $v » : attendu 1/0, true/false, on/off, ou vide")
end

"""Poids par observation du terme de variance, `(1/(2V²))·(∂V/∂ŷ)²`, factorisé sur la jacobienne.

⚠️ LE MODE DÉCIDE, PAS σ_prop. `_residual_var(:additive)` IGNORE `sigma_prop` : la variance ne
dépend alors pas de ŷ, et le terme est nul même si `sigma_prop` est non nul dans les options. Lire
le mode plutôt que le σ est ce qui évite d'ajouter une courbure qu'aucune variance ne porte.

Et `_residual_var` borne |ŷ| par `SMALL` : sous cette borne la variance est CONSTANTE en ŷ, donc sa
dérivée est nulle. On respecte la borne au lieu de dériver la formule non bornée.

Une observation censurée ne porte pas de courbure ici, comme pour le terme de moyenne."""
function _poids_variance_focei(y0, var, sigma_prop::Float64, mode::Symbol, observations, n::Int)
    mode === :additive && return zeros(n)
    s4 = 2.0 * sigma_prop^4
    s4 == 0.0 && return zeros(n)
    return [(observations[k].censored || abs(Float64(y0[k])) <= SMALL) ? 0.0 :
            s4 * Float64(y0[k])^2 / max(Float64(var[k]), SMALL)^2 for k in 1:n]
end

"""Plafond de pas de Newton pour les modes CONJOINTS (η patient + κ occasion).

IL VAUT 50, COMME LE CHEMIN SANS IOV — porté de 4 à 50 le 2026-10-25 sur DEUX mesures, et non sur
une préférence :
  · en ajustement CHAUD il est NEUTRE : ΔOFV = −0,003355 entre les plafonds 4 et 50 sur
    `woillard_ferx.csv`, contre 0,1 déclaré (d68665c5) ;
  · à FROID il est INDISPENSABLE : sous `evaluate_only`, s1 reste à zéro et la recherche part du
    prior ; au plafond de 4, les 73 patients l'ÉPUISAIENT avec max|g| = 453,6 et l'objectif valait
    6 445,81 points de plus qu'au plafond 500 (f3_identite_t4_iov_2026-10-25.json).
Là où Newton converge avant, un plafond plus haut ne coûte rien : la sortie se fait sur le critère
ou sur la recherche linéaire, pas sur le plafond. L'asymétrie 4/50 était dans le code depuis
l'origine et n'était pas LISIBLE — rien ne la publiait."""
function _marginal_newton_max_iov()
    v = get(ENV, "PKDT_B_MARGINAL_NEWTON_MAX_IOV", "")
    isempty(v) && return 50
    n = tryparse(Int, v)
    n === nothing && error("PKDT_B_MARGINAL_NEWTON_MAX_IOV = « $v » n'est pas un entier")
    (1 <= n <= 500) || error("PKDT_B_MARGINAL_NEWTON_MAX_IOV = $n hors de [1, 500]")
    return n
end

"""VRAISEMBLANCE MARGINALE **PAR PATIENT** pour un modèle à variabilité inter-occasion.

⚠️ POURQUOI CETTE FONCTION EXISTE. La version par OCCASION (`_marginal_objective`) intègre un effet
aléatoire indépendant par occasion, de prior Ω seule — `iov_matrix` ne lui est jamais passé — tandis
que le décompte de paramètres du BIC inclut bien `iov_npar`. Un modèle IOV payait donc la pénalité
de ses paramètres κ **sans que son information soit calculée**, et ne pouvait que perdre. Mesuré le
2026-08-30 sur des données simulées portant une IOV forte (κ CV = 0,35) : le modèle IOV perdait de
**152,5 points de BIC** alors qu'il devait gagner.

Et passer Ω + Ω_κ comme prior d'occasion n'y suffirait pas : le modèle SANS IOV absorbe déjà toute
la variabilité dans une variance unique, si bien que les deux vraisemblances deviendraient
numériquement identiques. À ce niveau d'intégration, **l'IOV est structurellement non identifiable**.

CE QUI CHANGE ICI. On intègre par PATIENT, conjointement sur (η, κ₁ … κ_J) :

    log p(y_p) ≈ −nll(ẑ) + (d/2)·log(2π) − ½·log|H|,   d = n_η + J·n_κ

avec le prior bloc-diagonal `diag(Ω, Ω_κ, …, Ω_κ)`. C'est le PARTAGE de η entre les occasions d'un
même patient qui porte toute l'information séparant variabilité inter-patient et inter-occasion :
sans ce partage, aucune donnée ne distingue l'une de l'autre.

Le plancher du terme de Laplace suit la même règle que la version par occasion — la courbure du
prior, jamais 1e-8 — mais prise sur le prior JOINT : une direction non identifiée doit rester
neutre, ni punie ni récompensée."""
function _marginal_objective_iov(slice_subjects, slice_patient::Vector{Int}, n_patients::Int,
                                 model, raw_pop, betas, covariate_effects, cov_idx,
                                 eta_pat, kappa_occ, omega_matrix, iov_matrix,
                                 iiv_mask, iov_mask, sigma_add, sigma_prop,
                                 dt_max, residual_error;
                                 n_newton::Int=_marginal_newton_max_iov(), h::Float64=1e-3,
                                 resume::Union{Nothing,Dict{String,Any}}=nothing)
    np = length(raw_pop)
    # ── LA QUALITÉ DES MODES, SUR CE CHEMIN AUSSI ───────────────────────────────────────────────
    # ⚠️ ELLE N'Y ÉTAIT PAS. La famille `marginal_grad_inf_*` n'était écrite que dans `fit_saem` :
    # un ajustement AVEC IOV ne portait RIEN sur la qualité de ses modes, donc un ΔBIC entre deux
    # modèles IOV ne disait pas s'il comparait des modes atteints. Sur données à occasions, où
    # chaque sujet porte moins d'information par effet aléatoire, c'est précisément là que ça
    # compte — et le tour de validation à venir y comparera deux ajustements IOV. Même asymétrie
    # que celle qui a produit l'`UndefVarError` de `_marginal_truncated` (voir le commentaire au
    # site d'appel) : ce qui n'est écrit que d'un côté se découvre en production.
    _g_par_patient = Float64[]
    _motifs_iov = Dict{String,Int}()
    # Trace de la boucle de Newton conjointe, OPT-IN : un enregistrement par patient et par
    # itération, pour distinguer « pas assez de pas » de « mauvaise direction ».
    _trace_newton_iov = get(ENV, "PKDT_B_IOV_NEWTON_TRACE", "") in ("1", "true")
    # Les pas qui N'ÉTAIENT PAS des pas de Newton, comptés toujours — pas seulement sous la trace.
    _replis_gradient = 0
    _pas_newton = 0
    _trace_iov = Dict{String,Any}[]
    me = Vector{Bool}(iiv_mask)
    mk = Vector{Bool}(iov_mask)
    ae = findall(me); ak = findall(mk)
    ne = length(ae); nk = length(ak)
    n_occ = length(slice_subjects)
    eta_map = zeros(n_occ, np)

    occ_de = [Int[] for _ in 1:n_patients]
    for (i, p) in enumerate(slice_patient)
        1 <= p <= n_patients && push!(occ_de[p], i)
    end

    # Vraisemblance des OBSERVATIONS seules : les priors sont ajoutés à part, car ils portent ici
    # sur deux niveaux distincts et ne peuvent plus être repliés dans un unique `_subject_logpost`.
    ll_obs = function (e_full::Vector{Float64}, subj)
        yhat = _predict_subject_raw_cov(model, raw_pop, betas, covariate_effects, cov_idx,
                                        e_full, subj; dt_max=dt_max)
        any(!isfinite, yhat) && return -1e30
        var = _residual_var(yhat, sigma_add, sigma_prop, residual_error)
        return sum(_obs_loglik(obs, yhat[j], var[j]) for (j, obs) in enumerate(subj.observations))
    end

    logmarg = 0.0
    for p in 1:n_patients
        occs = occ_de[p]
        isempty(occs) && continue
        J = length(occs)
        d = ne + J * nk

        # Dépliage : z = [η_actifs ; κ¹_actifs ; … ; κᴶ_actifs] -> vecteurs complets de longueur np.
        deplie = function (z::Vector{Float64})
            eta = zeros(np); nk > 0 || nothing
            @inbounds for (r, i) in enumerate(ae); eta[i] = z[r]; end
            kaps = [zeros(np) for _ in 1:J]
            @inbounds for j in 1:J, (r, i) in enumerate(ak)
                kaps[j][i] = z[ne + (j - 1) * nk + r]
            end
            return eta, kaps
        end

        # ── LA HESSIENNE DE GAUSS-NEWTON DU VECTEUR CONJOINT ────────────────────────────────────
        # ⚠️ CE QUI ÉTAIT LÀ, ET POURQUOI IL FALLAIT LE REMPLACER. La boucle de Newton calculait
        # `H[j,j]` par SECONDES DIFFÉRENCES de l'objectif, et rien n'y garantissait la positivité.
        # Mesuré le 2026-10-25 sur `woillard_ferx.csv` (1cmt_oral + IOV, 73 patients) :
        #   · 100 % des itérations portaient au moins une courbure diagonale NÉGATIVE, jusqu'à
        #     −4,694e+08 (médiane −1,19e+08) ;
        #   · la factorisation de Cholesky échouait donc, et le pas tombait sur le repli SILENCIEUX
        #     `g .* 0.1` — une descente de gradient à pas FIXE ;
        #   · d'où les trois symptômes : la direction descendait toujours (c'était le gradient,
        #     `g·(0,1 g) > 0` sur 0/208 puis 0/2140 non-descentes), AUCUN des 73 modes ne passait
        #     sous 1e-2 même en 50 pas, et l'objectif gagnait quand même 17,68 points entre les
        #     plafonds 4 et 50 — le profil d'un crawl, pas d'un Newton.
        #   · et ce n'était NI un plancher de bruit du gradient (|g(h) − g(h/10)|/|g| : médiane
        #     3,3e-05, max 3,3e-03, zéro itération au-dessus de 10 %), NI une faute de forme dans la
        #     seconde différence (centre et h² à leur place).
        # LE CHEMIN SANS IOV, lui, n'a jamais eu ce défaut : il utilise Gauss-Newton (`hess_gn`,
        # « l'approximation de FOCE-I et de Monolix »), donc `Jᵀ·diag(1/var)·J + Ω⁻¹`, définie
        # positive PAR CONSTRUCTION. Il n'y avait rien à inventer : seulement à l'étendre.
        #
        # LA STRUCTURE DU VECTEUR CONJOINT. La prédiction de l'occasion j dépend de (η + κ_j), donc
        # la dérivée par rapport à κ_j,i est LA MÊME que celle par rapport à η_i — on la réutilise
        # au lieu de la recalculer — et les autres blocs κ sont nuls. Le prior est bloc-diagonal :
        # Ω⁻¹ sur le bloc η, Ω_κ⁻¹ sur CHAQUE bloc κ. La somme est un Gram plus des blocs définis
        # positifs : définie positive par construction, et il n'y a plus rien à projeter.
        Ω_inv_gn = ne > 0 ?
            (try inv(Symmetric(_project_spd(omega_matrix[ae, ae])))
             catch; Matrix{Float64}(I, ne, ne) .* SMALL end) : zeros(0, 0)
        Ωk_inv_gn = nk > 0 ?
            (try inv(Symmetric(_project_spd(iov_matrix[ak, ak])))
             catch; Matrix{Float64}(I, nk, nk) .* SMALL end) : zeros(0, 0)
        hess_gn_iov = function (z::Vector{Float64})
            eta, kaps = deplie(z)
            Hgn = zeros(d, d)
            for j in 1:J
                subj = slice_subjects[occs[j]]
                e0 = eta .+ kaps[j]
                y0 = _predict_subject_raw_cov(model, raw_pop, betas, covariate_effects, cov_idx,
                                              e0, subj; dt_max=dt_max)
                (isempty(y0) || any(!isfinite, y0)) && continue
                n_j = length(y0)
                Jj = zeros(n_j, d)
                # Colonnes η : dérivée centrée de la PRÉDICTION, pas de l'objectif.
                for (r, i) in enumerate(ae)
                    ep = copy(e0); ep[i] += h; em = copy(e0); em[i] -= h
                    yp = _predict_subject_raw_cov(model, raw_pop, betas, covariate_effects,
                                                  cov_idx, ep, subj; dt_max=dt_max)
                    ym = _predict_subject_raw_cov(model, raw_pop, betas, covariate_effects,
                                                  cov_idx, em, subj; dt_max=dt_max)
                    (all(isfinite, yp) && all(isfinite, ym)) || continue
                    Jj[:, r] .= (yp .- ym) ./ (2h)
                end
                # Colonnes κ_j : la même dérivée, réutilisée quand le paramètre porte aussi un η.
                for (r, i) in enumerate(ak)
                    col = ne + (j - 1) * nk + r
                    pos = findfirst(==(i), ae)
                    if pos !== nothing
                        Jj[:, col] .= Jj[:, pos]
                    else
                        ep = copy(e0); ep[i] += h; em = copy(e0); em[i] -= h
                        yp = _predict_subject_raw_cov(model, raw_pop, betas, covariate_effects,
                                                      cov_idx, ep, subj; dt_max=dt_max)
                        ym = _predict_subject_raw_cov(model, raw_pop, betas, covariate_effects,
                                                      cov_idx, em, subj; dt_max=dt_max)
                        (all(isfinite, yp) && all(isfinite, ym)) || continue
                        Jj[:, col] .= (yp .- ym) ./ (2h)
                    end
                end
                vj = _residual_var(y0, sigma_add, sigma_prop, residual_error)
                # Une observation censurée ne porte pas de courbure (poids nul), comme sur l'autre
                # chemin : approximation, dite.
                wj = [subj.observations[k].censored ? 0.0 : 1.0 / max(Float64(vj[k]), SMALL)
                      for k in 1:n_j]
                _focei_variance_term() &&
                    (wj = wj .+ _poids_variance_focei(y0, vj, sigma_prop, residual_error,
                                                      subj.observations, n_j))
                Hgn .+= Jj' * (wj .* Jj)
            end
            ne > 0 && (Hgn[1:ne, 1:ne] .+= Ω_inv_gn)
            if nk > 0
                for j in 1:J
                    a = ne + (j - 1) * nk + 1
                    b = ne + j * nk
                    Hgn[a:b, a:b] .+= Ωk_inv_gn
                end
            end
            return Matrix(Symmetric(Hgn))
        end

        nll = function (z::Vector{Float64})
            eta, kaps = deplie(z)
            total = _random_effect_logprior(eta, omega_matrix, me)
            for j in 1:J
                nk > 0 && (total += _random_effect_logprior(kaps[j], iov_matrix, mk))
                total += ll_obs(eta .+ kaps[j], slice_subjects[occs[j]])
            end
            return -total
        end

        if d == 0
            for j in 1:J; eta_map[occs[j], :] .= 0.0; end
            contrib = -nll(Float64[])
            logmarg += isfinite(contrib) ? contrib : -1e30
            continue
        end

        # Départ : les η et κ que le SAEM vient d'estimer — ils sont déjà proches du mode.
        z = zeros(d)
        @inbounds for (r, i) in enumerate(ae); z[r] = eta_pat[p, i]; end
        @inbounds for j in 1:J, (r, i) in enumerate(ak)
            z[ne + (j - 1) * nk + r] = kappa_occ[occs[j], i]
        end
        z .= clamp.(z, -5.0, 5.0)
        f0 = nll(z)
        isfinite(f0) || (z .= 0.0; f0 = nll(z))

        # Newton amorti : gradient et hessienne par différences finies, pas accepté seulement s'il
        # DIMINUE l'objectif. Même schéma que la version par occasion, en dimension `d`.
        H = zeros(d, d)
        # Hissés hors de la boucle : le corps d'un `for` est une portée, donc un `g` assigné
        # dedans n'existe plus après. On ENREGISTRE seulement — aucun `break` n'est ajouté sur le
        # gradient, car cela changerait le résultat de tout ajustement IOV existant.
        _g_inf = NaN
        _motif = "plafond"
        for _ in 1:n_newton
            g = zeros(d)
            for j in 1:d
                zp = copy(z); zp[j] += h; zm = copy(z); zm[j] -= h
                fp = nll(zp); fm = nll(zm)
                g[j] = (isfinite(fp) && isfinite(fm)) ? (fp - fm) / (2h) : 0.0
            end
            # Gauss-Newton, à la place des secondes différences de l'objectif : voir le bloc en
            # tête de cette fonction, et les mesures qui l'ont imposé.
            H = hess_gn_iov(z)
            # ⚠️ LE REPLI EST SILENCIEUX, et la trace doit dire s'il a servi. Mesuré le 25/10 : la
            # diagonale de `H` porte des entrées jusqu'à −4,7e+08, donc `cholesky` d'une matrice
            # diagonale à entrée négative LÈVE, et le pas devient `g .* 0.1` — une descente de
            # gradient à pas FIXE. Cela explique d'un coup les trois mesures : la direction descend
            # toujours (c'est le gradient), aucun mode ne converge en 50 pas, et l'objectif progresse
            # de 17,68 points entre les plafonds. Sans ce drapeau, rien ne distingue « pas de Newton »
            # de « repli sur le gradient », et c'est la différence entre une convergence quadratique
            # et un crawl.
            # ⚠️ LE REPLI EST COMPTÉ, SUR LES DEUX CHEMINS (exigence du couloir O, 2026-10-25).
            # Un pas qui n'est pas un pas de Newton n'est pas une variante de réglage : c'est la
            # différence entre une convergence quadratique et un crawl, et elle était INVISIBLE.
            # Avec Gauss-Newton la factorisation doit réussir par construction ; si elle échoue, le
            # compteur le dira au lieu de le taire.
            _chol_ok = false
            step = try
                if all(isfinite, H)
                    _s = cholesky(Symmetric(H)) \ g
                    _chol_ok = true
                    _s
                else
                    g .* 0.1
                end
            catch
                g .* 0.1
            end
            _chol_ok ? (_pas_newton += 1) : (_replis_gradient += 1)
            _g_inf = maximum(abs, g)
            # ── DIAGNOSTIC OPTIONNEL : LA DIRECTION EST-ELLE UNE DIRECTION DE DESCENTE ? ─────────
            # ⚠️ POURQUOI CETTE QUESTION. Sur `woillard_ferx.csv` avec IOV, 31 patients sur 73
            # sortent de Newton sur « recherche linéaire calée » (et 42 sur le plafond). Un plafond
            # plus haut ne guérit PAS une recherche linéaire qui cale : elle cale quand la direction
            # n'est pas une direction de descente (couloir O, 2026-10-25). Or la boucle ci-dessus ne
            # remplit QUE la DIAGONALE de `H` — les termes croisés ne sont posés qu'APRÈS la boucle,
            # pour le `logdet` — et le commentaire de cette fonction dit lui-même que
            # « l'approximation diagonale ignorerait la corrélation entre η et κ, qui est précisément
            # ce que le partage entre occasions crée ». Une entrée diagonale NÉGATIVE (courbure
            # négative, possible hors du mode) donne alors un pas d'ASCENSION dans cette coordonnée,
            # et `+ 1e-6I` ne la corrige pas si elle dépasse 1e-6 en module.
            # LE TEST qui tranche « pas assez de pas » contre « mauvaise direction » est
            # `g · step > 0` : le pas étant `z - t·step`, il décroît l'objectif au premier ordre si
            # et seulement si ce produit est POSITIF.
            # Diagnostic seul, sous `PKDT_B_IOV_NEWTON_TRACE=1` : aucun contrôle de flux ne change.
            if _trace_newton_iov
                _d_diag = [H[j, j] for j in 1:d]
                # ── ET LE PLANCHER DE BRUIT DU GRADIENT (couloir O, 2026-10-25) ─────────────────
                # ⚠️ TROISIÈME CANDIDAT, et je l'avais écarté trop vite. Un gradient par différence
                # centrée porte une erreur d'ordre h², et sur une postérieure RAIDE — erreur
                # proportionnelle, σ petit — cette erreur à h = 1e-3 peut être du même ordre que le
                # |g| là où les patients calent. Un plancher de bruit vers 1e-2 donnerait exactement
                # des recherches linéaires qui calent, avec une direction qui descend EN APPARENCE.
                # Le test : recalculer g à h/10 et comparer. Si les deux g diffèrent du même ordre
                # que |g|, c'est le PLANCHER et non la diagonale. Coût : d évaluations de plus par
                # itération, et seulement sous la trace.
                _h2 = h / 10
                _g2 = zeros(d)
                for j in 1:d
                    zp = copy(z); zp[j] += _h2; zm = copy(z); zm[j] -= _h2
                    fp2 = nll(zp); fm2 = nll(zm)
                    _g2[j] = (isfinite(fp2) && isfinite(fm2)) ? (fp2 - fm2) / (2_h2) : 0.0
                end
                _ecart_g = maximum(abs.(g .- _g2))
                push!(_trace_iov, Dict{String,Any}(
                    "patient" => p, "iteration" => length(_trace_iov) + 1, "d" => d,
                    "grad_inf" => _g_inf, "f0" => f0,
                    "diag_min" => minimum(_d_diag), "diag_max" => maximum(_d_diag),
                    "n_diag_negatives" => count(<(0.0), _d_diag),
                    "produit_g_step" => sum(g .* step),
                    "descente" => sum(g .* step) > 0.0,
                    # Le plancher : écart entre les deux pas de différenciation, et son RAPPORT au
                    # gradient lui-même — c'est le rapport qui dit si le gradient est du bruit.
                    "cholesky_ok" => _chol_ok,
                    "h" => h, "h2" => _h2, "grad_inf_h2" => maximum(abs, _g2),
                    "ecart_g_h_h2" => _ecart_g,
                    "rapport_ecart_sur_grad" => _g_inf > 0 ? _ecart_g / _g_inf : NaN))
            end
            if !all(isfinite, step)
                _motif = "pas_non_fini"
                break
            end
            accepte = false; t = 1.0
            for _ in 1:6
                zt = clamp.(z .- t .* step, -5.0, 5.0)
                ft = nll(zt)
                if isfinite(ft) && ft < f0
                    z = zt; f0 = ft; accepte = true; break
                end
                t *= 0.5
            end
            if !accepte
                _motif = "recherche_lineaire_calee"
                break
            end
        end
        isfinite(_g_inf) && push!(_g_par_patient, _g_inf)
        _motifs_iov[_motif] = get(_motifs_iov, _motif, 0) + 1
        nll_hat = f0

        # ⚠️ LA MÊME MATRICE QUE LES PAS, exigence du couloir O : corriger les pas en gardant un
        # `log|H|` tiré de secondes différences laisserait DEUX approximations dans un même
        # objectif. Gauss-Newton porte la corrélation η-κ dans ses termes croisés — la jacobienne
        # d'une occasion remplit à la fois ses colonnes η et ses colonnes κ — donc rien n'est perdu
        # de ce que l'ancienne hessienne complète cherchait, et la positivité est acquise.
        H = hess_gn_iov(z)

        # Plancher = courbure du prior JOINT, jamais 1e-8. Une direction non identifiée devient
        # neutre : ni punie, ni — surtout — récompensée.
        ld = begin
            ev = Float64[]
            if ne > 0
                Ωa = _project_spd(omega_matrix[ae, ae])
                append!(ev, try eigvals(Symmetric(Ωa)) catch; Float64[] end)
            end
            if nk > 0
                Ωk = _project_spd(iov_matrix[ak, ak])
                append!(ev, try eigvals(Symmetric(Ωk)) catch; Float64[] end)
            end
            plancher = isempty(ev) ? SMALL : 1.0 / max(maximum(ev), SMALL)
            try
                sum(log, max.(eigvals(Symmetric(H)), plancher))
            catch
                sum(log, max.(diag(H), plancher))
            end
        end
        if !isfinite(ld)
            ld = -sum(log(max(Float64(omega_matrix[i, i]), SMALL)) for i in ae; init=0.0)
        end

        eta, kaps = deplie(z)
        for j in 1:J
            eta_map[occs[j], :] .= eta .+ kaps[j]
        end
        contrib = -nll_hat + (d / 2) * log(2π) - 0.5 * ld
        logmarg += isfinite(contrib) ? contrib : -1e30

    end

    # Le MÊME résumé que la version sans IOV, aux MÊMES seuils, pour que les deux chemins se lisent
    # avec la même règle. L'unité est ici le PATIENT (η partagé + ses κ), pas l'occasion : c'est sur
    # le vecteur conjoint que Newton cherche, donc c'est de lui que la qualité se dit.
    if resume !== nothing
        _gt = sort(_g_par_patient)
        _q(pr) = isempty(_gt) ? NaN : _gt[clamp(ceil(Int, pr * length(_gt)), 1, length(_gt))]
        resume["modes_non_converges"] = count(>(1e-6), _g_par_patient)
        resume["modes_au_dessus_1e4"] = count(>(1e-4), _g_par_patient)
        resume["modes_au_dessus_1e2"] = count(>(1e-2), _g_par_patient)
        resume["n_grads_finis"] = length(_g_par_patient)
        resume["n_sujets"] = n_patients
        resume["newton_cap"] = n_newton
        resume["grad_inf_median"] = _q(0.5)
        resume["grad_inf_q90"] = _q(0.9)
        resume["grad_inf_max"] = isempty(_gt) ? NaN : _gt[end]
        resume["mode_exit_reasons"] = _motifs_iov
        # ⚠️ L'UNITÉ EST DÉCLARÉE, parce qu'elle DIFFÈRE de celle du chemin sans IOV (où le sujet est
        # l'occasion). Comparer « 116/170 sujets » à « 12/42 patients » sans le savoir serait une
        # faute de dénominateur, et c'est le genre de faute qui se publie.
        resume["unite"] = "patient"
        resume["pas_newton"] = _pas_newton
        resume["terme_variance_focei"] = _focei_variance_term()
        resume["replis_gradient"] = _replis_gradient
        isempty(_trace_iov) || (resume["newton_trace"] = _trace_iov)
    end

    return -2 * logmarg, eta_map
end

"Valeurs propres du bloc actif de Ω — extrait pour que la trace reste lisible."
ev_placeholder(Ω, ae) = isempty(ae) ? Float64[] :
    (try collect(eigvals(Symmetric(_project_spd(Ω[ae, ae])))) catch; Float64[] end)

function _objective(subjects, model, raw_pop, betas, covariate_effects, cov_idx, eta_mean,
                    omega, sigma_add, sigma_prop, dt_max, residual_error)
    total = 0.0
    for (i, subj) in enumerate(subjects)
        eta_i = collect(@view eta_mean[i, :])
        yhat = _predict_subject_raw_cov(model, raw_pop, betas, covariate_effects, cov_idx,
                                        eta_i, subj; dt_max=dt_max)
        any(!isfinite, yhat) && return 1e30
        var = _residual_var(yhat, sigma_add, sigma_prop, residual_error)
        total += sum(_obs_objective(obs, yhat[j], var[j]) for (j, obs) in enumerate(subj.observations))
    end
    return isfinite(total) ? total : 1e30
end

function _ols_slope(x::Vector{Float64}, y::Vector{Float64})
    length(x) < 3 && return NaN
    mx, my = mean(x), mean(y)
    sxx = sum((x .- mx) .^ 2)
    sxx <= 0.0 && return NaN
    return sum((x .- mx) .* (y .- my)) / sxx
end

function _pearson(x::Vector{Float64}, y::Vector{Float64})
    length(x) < 3 && return NaN
    mx, my = mean(x), mean(y)
    dx, dy = x .- mx, y .- my
    den = sqrt(sum(dx .^ 2) * sum(dy .^ 2))
    den <= 0.0 && return NaN
    return sum(dx .* dy) / den
end

_finite_values(x) = [Float64(v) for v in x if isfinite(v)]
_maybe_mean(x) = isempty(x) ? NaN : mean(x)
_maybe_std(x) = length(x) > 1 ? std(x) : NaN
_maybe_median(x) = isempty(x) ? NaN : median(x)
_maybe_rmse(x) = isempty(x) ? NaN : sqrt(mean(x .^ 2))

function _linear_slope_intercept(x::Vector{Float64}, y::Vector{Float64})
    length(x) == length(y) && length(x) >= 2 || return NaN, NaN
    mx, my = mean(x), mean(y)
    sxx = sum((x .- mx) .^ 2)
    sxx <= 0.0 && return NaN, NaN
    slope = sum((x .- mx) .* (y .- my)) / sxx
    intercept = my - slope * mx
    return slope, intercept
end

function _segment_sse(x::Vector{Float64}, y::Vector{Float64})
    slope, intercept = _linear_slope_intercept(x, y)
    isfinite(slope) || return 0.0
    return sum((y .- (slope .* x .+ intercept)) .^ 2)
end

function _best_kseg(x::Vector{Float64}, y::Vector{Float64}, k::Int)
    n = length(x)
    if k == 1 || n < 2k
        slope, _ = _linear_slope_intercept(x, y)
        return _segment_sse(x, y), isfinite(slope) ? [slope] : Float64[]
    end
    best_sse = Inf
    best_slopes = Float64[]
    if k == 2
        for cut in 2:(n - 2)
            ranges = (1:cut, (cut + 1):n)
            sse, slopes, ok = 0.0, Float64[], true
            for r in ranges
                slope, _ = _linear_slope_intercept(x[r], y[r])
                if !isfinite(slope)
                    ok = false
                    break
                end
                sse += _segment_sse(x[r], y[r])
                push!(slopes, slope)
            end
            if ok && sse < best_sse
                best_sse, best_slopes = sse, slopes
            end
        end
    elseif k == 3
        for cut1 in 2:(n - 4), cut2 in (cut1 + 2):(n - 2)
            ranges = (1:cut1, (cut1 + 1):cut2, (cut2 + 1):n)
            sse, slopes, ok = 0.0, Float64[], true
            for r in ranges
                slope, _ = _linear_slope_intercept(x[r], y[r])
                if !isfinite(slope)
                    ok = false
                    break
                end
                sse += _segment_sse(x[r], y[r])
                push!(slopes, slope)
            end
            if ok && sse < best_sse
                best_sse, best_slopes = sse, slopes
            end
        end
    end
    if isempty(best_slopes)
        slope, _ = _linear_slope_intercept(x, y)
        return _segment_sse(x, y), isfinite(slope) ? [slope] : Float64[]
    end
    return best_sse, best_slopes
end

function _count_loglinear_breaks(times::Vector{Float64}, conc::Vector{Float64}; max_segments::Int=3)
    order = sortperm(times)
    t = Float64[]
    c = Float64[]
    for idx in order
        if isfinite(times[idx]) && isfinite(conc[idx]) && conc[idx] > 0.0
            push!(t, times[idx])
            push!(c, conc[idx])
        end
    end
    if length(t) < 3
        return Dict{String,Any}(
            "elim_n_segments" => 1,
            "elim_n_breaks" => 0,
            "terminal_slope" => NaN,
            "decline_slope_ratio" => 1.0,
        )
    end
    kmax = argmax(c)
    td = t[kmax:end]
    cd = log.(c[kmax:end])
    n = length(td)
    if n < 3
        slope, _ = _linear_slope_intercept(td, cd)
        return Dict{String,Any}(
            "elim_n_segments" => 1,
            "elim_n_breaks" => 0,
            "terminal_slope" => slope,
            "decline_slope_ratio" => 1.0,
        )
    end
    best_segments = 1
    best_bic = Inf
    best_slopes = Float64[]
    for k in 1:min(max_segments, div(n, 2))
        sse, slopes = _best_kseg(td, cd, k)
        isempty(slopes) && continue
        sigma2 = max(sse / n, 1e-12)
        bic = n * log(sigma2) + (2 * k) * log(n)
        if bic < best_bic - 1e-6
            best_segments = k
            best_bic = bic
            best_slopes = slopes
        end
    end
    terminal = isempty(best_slopes) ? NaN : best_slopes[end]
    ratio = length(best_slopes) >= 2 ? best_slopes[1] / (best_slopes[end] + 1e-9) : 1.0
    return Dict{String,Any}(
        "elim_n_segments" => best_segments,
        "elim_n_breaks" => best_segments - 1,
        "terminal_slope" => terminal,
        "decline_slope_ratio" => ratio,
    )
end

function _absorption_curve_features(times::Vector{Float64}, conc::Vector{Float64})
    order = sortperm(times)
    t = Float64[]
    c = Float64[]
    for idx in order
        if isfinite(times[idx]) && isfinite(conc[idx]) && conc[idx] > 0.0
            push!(t, times[idx])
            push!(c, conc[idx])
        end
    end
    if length(t) < 3
        return Dict{String,Any}(
            "rise_curvature" => NaN,
            "frac_before_tmax" => NaN,
            "rise_slope" => NaN,
        )
    end
    kmax = argmax(c)
    if kmax <= 2
        return Dict{String,Any}(
            "rise_curvature" => 0.0,
            "frac_before_tmax" => (kmax - 1) / length(t),
            "rise_slope" => NaN,
        )
    end
    tr = t[1:kmax]
    cr = log.(c[1:kmax])
    x = tr .- tr[1]
    slope, _ = _linear_slope_intercept(x, cr)
    curvature = 0.0
    if length(x) >= 3
        X = hcat(x .^ 2, x, ones(length(x)))
        coef = X \ cr
        curvature = Float64(coef[1])
    end
    return Dict{String,Any}(
        "rise_curvature" => curvature,
        "frac_before_tmax" => (kmax - 1) / length(t),
        "rise_slope" => slope,
    )
end

function _representative_profile(subjects::Vector{SubjectData})
    by_time = Dict{Float64,Vector{Float64}}()
    for subj in subjects, obs in subj.observations
        obs.censored && continue
        if isfinite(obs.time) && isfinite(obs.dv) && obs.dv > 0.0
            push!(get!(by_time, obs.time, Float64[]), obs.dv)
        end
    end
    times = sort(collect(keys(by_time)))
    conc = [median(by_time[t]) for t in times]
    return times, conc
end

function _curve_shape_features(subjects::Vector{SubjectData})
    times, conc = _representative_profile(subjects)
    features = Dict{String,Any}()
    merge!(features, _count_loglinear_breaks(times, conc))
    merge!(features, _absorption_curve_features(times, conc))
    if length(times) >= 2 && length(conc) >= 2
        cmax, imax = findmax(conc)
        auc = 0.0
        for i in 1:(length(times) - 1)
            dt = times[i + 1] - times[i]
            dt > 0.0 && (auc += 0.5 * (conc[i] + conc[i + 1]) * dt)
        end
        features["Cmax"] = cmax
        features["Tmax"] = times[imax]
        features["AUC_trapz"] = auc
        features["Cmax_over_AUC"] = cmax / (auc + 1e-9)
    else
        features["Cmax"] = NaN
        features["Tmax"] = NaN
        features["AUC_trapz"] = NaN
        features["Cmax_over_AUC"] = NaN
    end
    return Dict{String,Any}("curve_$k" => v for (k, v) in features)
end

function _covariance_max_abs_corr(cov::AbstractMatrix{<:Real})
    n = size(cov, 1)
    n <= 1 && return 0.0
    vals = Float64[]
    for i in 1:n, j in (i+1):n
        vi, vj = cov[i, i], cov[j, j]
        if isfinite(vi) && isfinite(vj) && vi > 0.0 && vj > 0.0 && isfinite(cov[i, j])
            push!(vals, abs(cov[i, j] / sqrt(vi * vj)))
        end
    end
    return isempty(vals) ? NaN : maximum(vals)
end

function _omega_parameterization(param_names::Vector{String},
                                 omega_matrix::AbstractMatrix{<:Real},
                                 structure::Symbol,
                                 iiv_mask::Vector{Bool}=fill(true, length(param_names)))
    names = String[]
    values = Float64[]
    active = findall(iiv_mask)
    if structure === :diagonal
        for i in active
            push!(names, "OMEGA_$(param_names[i])")
            push!(values, Float64(omega_matrix[i, i]))
        end
    elseif structure === :full
        for ai in eachindex(active), aj in 1:ai
            i = active[ai]
            j = active[aj]
            if i == j
                push!(names, "OMEGA_$(param_names[i])")
            else
                push!(names, "OMEGA_$(param_names[i])__$(param_names[j])")
            end
            push!(values, Float64(omega_matrix[i, j]))
        end
    else
        error("Unsupported omega structure: $structure")
    end
    return names, values
end

function _omega_inference(param_names::Vector{String}, omega_matrix::Matrix{Float64},
                          structure::Symbol, n_subjects::Int, compute_se::Bool,
                          iiv_mask::Vector{Bool}=fill(true, length(param_names)))
    names, values = _omega_parameterization(param_names, omega_matrix, structure, iiv_mask)
    if !compute_se || n_subjects <= 1
        return names, values, fill(NaN, length(values)), fill(NaN, length(values)),
               compute_se ? "insufficient_subjects" : "not_computed"
    end
    se = Float64[]
    active = findall(iiv_mask)
    denom = max(n_subjects - 1, 1)
    if structure === :diagonal
        for i in active
            push!(se, sqrt(max(2.0 * omega_matrix[i, i]^2 / denom, 0.0)))
        end
    else
        for ai in eachindex(active), aj in 1:ai
            i = active[ai]
            j = active[aj]
            var_ij = (omega_matrix[i, j]^2 + omega_matrix[i, i] * omega_matrix[j, j]) / denom
            push!(se, sqrt(max(var_ij, 0.0)))
        end
    end
    rse = [abs(values[i]) > SMALL ? 100.0 * se[i] / abs(values[i]) : NaN
           for i in eachindex(values)]
    return names, values, se, rse, "approx_wishart_ebe"
end

function _iov_parameterization(param_names::Vector{String},
                               iov_matrix::AbstractMatrix{<:Real},
                               structure::Symbol,
                               iov_mask::Vector{Bool})
    names = String[]
    values = Float64[]
    active = findall(iov_mask)
    if structure === :diagonal
        for i in active
            push!(names, "IOV_$(param_names[i])")
            push!(values, Float64(iov_matrix[i, i]))
        end
    elseif structure === :full
        for ai in eachindex(active), aj in 1:ai
            i = active[ai]
            j = active[aj]
            if i == j
                push!(names, "IOV_$(param_names[i])")
            else
                push!(names, "IOV_$(param_names[i])__$(param_names[j])")
            end
            push!(values, Float64(iov_matrix[i, j]))
        end
    else
        error("Unsupported IOV structure: $structure")
    end
    return names, values
end

function _iov_inference(param_names::Vector{String}, iov_matrix::AbstractMatrix{<:Real},
                        structure::Symbol, iov_mask::Vector{Bool},
                        n_occasions::Int, compute_se::Bool)
    names, values = _iov_parameterization(param_names, iov_matrix, structure, iov_mask)
    if !compute_se || n_occasions <= 1
        return names, values, fill(NaN, length(values)), fill(NaN, length(values)),
               compute_se ? "insufficient_occasions" : "not_computed"
    end
    active = findall(iov_mask)
    denom = max(n_occasions - 1, 1)
    se = Float64[]
    if structure === :diagonal
        for i in active
            push!(se, sqrt(max(2.0 * iov_matrix[i, i]^2 / denom, 0.0)))
        end
    else
        for ai in eachindex(active), aj in 1:ai
            i = active[ai]
            j = active[aj]
            var_ij = (iov_matrix[i, j]^2 + iov_matrix[i, i] * iov_matrix[j, j]) / denom
            push!(se, sqrt(max(var_ij, 0.0)))
        end
    end
    rse = [abs(values[i]) > SMALL ? 100.0 * se[i] / abs(values[i]) : NaN
           for i in eachindex(values)]
    return names, values, se, rse, "approx_wishart_ebe"
end

function _sigma_parameterization(sigma_add::Float64, sigma_prop::Float64, residual_error::Symbol)
    if residual_error === :additive
        return ["sigma_add"], [sigma_add]
    elseif residual_error === :proportional
        return ["sigma_prop"], [sigma_prop]
    elseif residual_error === :combined
        return ["sigma_add", "sigma_prop"], [sigma_add, sigma_prop]
    end
    error("Unsupported residual error model: $residual_error")
end

function _sigma_inference(residual_records::Vector{Dict{String,Any}},
                          sigma_add::Float64, sigma_prop::Float64,
                          residual_error::Symbol, compute_se::Bool;
                          fd_step::Float64=1e-3)
    names, values = _sigma_parameterization(sigma_add, sigma_prop, residual_error)
    npar = length(values)
    if !compute_se
        return names, values, fill(NaN, npar), fill(NaN, npar), "not_computed"
    end
    rows = [r for r in residual_records
            if !Bool(get(r, "censored", false)) &&
               isfinite(Float64(get(r, "ires", NaN))) &&
               isfinite(Float64(get(r, "ipred", NaN)))]
    if length(rows) <= npar + 1
        return names, values, fill(NaN, npar), fill(NaN, npar), "insufficient_residuals"
    end
    function unpack(log_sigma)
        if residual_error === :additive
            return exp(log_sigma[1]), 0.0
        elseif residual_error === :proportional
            return 0.0, exp(log_sigma[1])
        end
        return exp(log_sigma[1]), exp(log_sigma[2])
    end
    function objective_logsigma(log_sigma)
        sa, sp = unpack(log_sigma)
        total = 0.0
        for row in rows
            ipred = Float64(row["ipred"])
            ires = Float64(row["ires"])
            var = sa^2 + (sp * max(abs(ipred), SMALL))^2 + 1e-12
            total += log(var) + ires^2 / var
        end
        return isfinite(total) ? total : 1e30
    end
    x0 = log.(max.(values, 1e-8))
    f0 = objective_logsigma(x0)
    isfinite(f0) || return names, values, fill(NaN, npar), fill(NaN, npar), "nonfinite_objective"
    h = [fd_step * max(abs(x0[i]), 1.0) for i in 1:npar]
    H = zeros(npar, npar)
    for i in 1:npar
        xp = copy(x0); xm = copy(x0)
        xp[i] += h[i]; xm[i] -= h[i]
        fp = objective_logsigma(xp); fm = objective_logsigma(xm)
        if !(isfinite(fp) && isfinite(fm))
            return names, values, fill(NaN, npar), fill(NaN, npar), "nonfinite_hessian"
        end
        # ⚠️ `2f0` EST UN LITTÉRAL Float32 EN JULIA, PAS `2 * f0`. `Meta.parse("2f0")` rend le
        # NOMBRE 2.0, de type Float32 : cette diagonale n'a donc JAMAIS soustrait 2·f0, elle
        # calculait `(fp + fm - 2.0)`. Le code est valide, il compile, il ne prévient pas, et le
        # résultat reste du bon ORDRE DE GRANDEUR en valeur absolue — c'est ce qui l'a rendu
        # invisible. Mesuré le 2026-10-26 sur une case additive à 120 observations : la diagonale
        # sortait à −1,50e8 là où la théorie donne 4·Σr²/σ² = 442,84 (le signe compris), donc
        # `minimum(eigvals) <= floor` était vrai SUR TOUT AJUSTEMENT et `sigma_inference_status`
        # ne pouvait valoir que `projected_spd`, jamais `approx_hessian`. Toute RSE de σ publiée
        # jusqu'ici valait 2/plancher : un artefact isotrope — et c'est la cause racine du
        # `rse_sigma_add == rse_sigma_prop` à douze décimales mesuré sur théophylline (job
        # 1701182), dont je n'avais donné que le mécanisme proximal.
        # L'off-diagonale ci-dessous est SAINE : sa formule à quatre points ne porte pas le motif.
        # Vérifié à trois niveaux, chacun retrouvant 442,84 : la dérivée analytique de
        # f(θ) = 2nθ + Σr²·e^(−2θ), la même différence seconde recalculée hors de Julia, et
        # `(fp - 2 * f0 + fm) / h^2` sur les mêmes fp, f0, fm, h.
        H[i, i] = (fp - 2 * f0 + fm) / h[i]^2
    end
    for i in 1:npar, j in (i+1):npar
        xpp = copy(x0); xpm = copy(x0); xmp = copy(x0); xmm = copy(x0)
        xpp[i] += h[i]; xpp[j] += h[j]
        xpm[i] += h[i]; xpm[j] -= h[j]
        xmp[i] -= h[i]; xmp[j] += h[j]
        xmm[i] -= h[i]; xmm[j] -= h[j]
        fpp = objective_logsigma(xpp); fpm = objective_logsigma(xpm)
        fmp = objective_logsigma(xmp); fmm = objective_logsigma(xmm)
        if !(isfinite(fpp) && isfinite(fpm) && isfinite(fmp) && isfinite(fmm))
            return names, values, fill(NaN, npar), fill(NaN, npar), "nonfinite_hessian"
        end
        v = (fpp - fpm - fmp + fmm) / (4 * h[i] * h[j])
        H[i, j] = v; H[j, i] = v
    end
    eig = eigen(Symmetric((H + H') ./ 2))
    if any(!isfinite, eig.values)
        return names, values, fill(NaN, npar), fill(NaN, npar), "nonfinite_hessian_eigen"
    end
    maxev = maximum(abs.(eig.values))
    floor = max(maxev * 1e-8, 1e-8)
    status = minimum(eig.values) <= floor ? "projected_spd" : "approx_hessian"
    vals = max.(eig.values, floor)
    cov_log = 2.0 .* (eig.vectors * Diagonal(1.0 ./ vals) * eig.vectors')
    se_log = sqrt.(max.(diag(cov_log), 0.0))
    se = values .* se_log
    rse = [abs(values[i]) > SMALL ? 100.0 * se[i] / abs(values[i]) : NaN
           for i in eachindex(values)]
    return names, values, se, rse, status
end

function _residual_diagnostics(subjects, model::NLMEModel, raw::Vector{Float64},
                               betas::Vector{Float64},
                               covariate_effects::Vector{CovariateEffect},
                               cov_idx::Vector{Int}, eta_mean,
                               omega_matrix::Matrix{Float64},
                               sigma_add::Float64, sigma_prop::Float64,
                               dt_max::Float64, residual_error::Symbol;
                               hfd::Float64=1e-4)
    np = length(model.param_names)
    rows = Dict{String,Any}[]
    iw, cw, preds, tims = Float64[], Float64[], Float64[], Float64[]
    design_times = Float64[]
    phase_names = ("absorption", "distribution", "elimination")
    phase_cw = Dict(name => Float64[] for name in phase_names)
    phase_res = Dict(name => Float64[] for name in phase_names)
    phase_time = Dict(name => Float64[] for name in phase_names)
    for (i, subj) in enumerate(subjects)
        eta_i = i <= size(eta_mean, 1) ? collect(@view eta_mean[i, :]) : zeros(np)
        raw_i = raw .+ eta_i
        y_i = _predict_subject_raw_cov(model, raw, betas, covariate_effects, cov_idx,
                                       eta_i, subj; dt_max=dt_max)
        any(!isfinite, y_i) && continue
        var = _residual_var(y_i, sigma_add, sigma_prop, residual_error)

        Z = zeros(length(subj.observations), np)
        ok = true
        for k in 1:np
            step = hfd * max(abs(raw_i[k]), 1.0)
            ep = copy(eta_i)
            ep[k] += step
            yk = _predict_subject_raw_cov(model, raw, betas, covariate_effects, cov_idx,
                                          ep, subj; dt_max=dt_max)
            if any(!isfinite, yk)
                ok = false
                break
            end
            @views Z[:, k] = (yk .- y_i) ./ step
        end

        keep = Int[]
        for (j, obs) in enumerate(subj.observations)
            obs.censored && continue
            isfinite(obs.dv) && isfinite(y_i[j]) && isfinite(var[j]) && var[j] > 0.0 || continue
            all(isfinite, @view Z[j, :]) || continue
            push!(keep, j)
        end
        isempty(keep) && continue
        keep_times = [subj.observations[j].time for j in keep]
        peak_time = keep_times[argmax(y_i[keep])]
        terminal_threshold = length(keep_times) >= 4 ? quantile(keep_times, 0.75) : maximum(keep_times)

        cwres = fill(NaN, length(keep))
        if ok
            Zk = Z[keep, :]
            V = Zk * omega_matrix * Zk'
            for (a, j) in enumerate(keep)
                V[a, a] += var[j]
            end
            rlin = [subj.observations[j].dv for j in keep] .- (y_i[keep] .- Zk * eta_i)
            z = try
                cholesky(Symmetric(V)).L \ rlin
            catch
            jitter = 1e-10 * max(tr(V) / max(length(keep), 1), 1.0)
            try
                cholesky(Symmetric(V + jitter * Matrix{Float64}(I, length(keep), length(keep)))).L \ rlin
            catch
                nothing
            end
            end
            z !== nothing && (cwres .= z)
        end

        for (a, j) in enumerate(keep)
            obs = subj.observations[j]
            residual = obs.dv - y_i[j]
            sd = sqrt(max(var[j], SMALL))
            iwres = residual / sd
            cwv = cwres[a]
            phase = obs.time <= peak_time ? "absorption" :
                    (obs.time >= terminal_threshold ? "elimination" : "distribution")
            push!(design_times, obs.time)
            if sd > 1e-6
                push!(iw, iwres)
                isfinite(cwv) && push!(cw, cwv)
                isfinite(cwv) && push!(preds, y_i[j])
                isfinite(cwv) && push!(tims, obs.time)
                isfinite(cwv) && push!(phase_cw[phase], cwv)
                push!(phase_res[phase], residual)
                push!(phase_time[phase], obs.time)
            end
            push!(rows, Dict{String,Any}(
                "id" => subj.id,
                "time" => obs.time,
                "phase" => phase,
                "cmt" => obs.cmt,
                "dvid" => obs.dvid,
                "occasion" => obs.occasion,
                "dv" => obs.dv,
                "pred" => y_i[j],
                "residual" => residual,
                "iwres" => iwres,
                "cwres" => cwv,
                "censored" => false,
                "loq" => obs.loq,
                "uloq" => obs.uloq,
                "censoring" => string(obs.censoring),
            ))
        end
    end

    terminal = if length(tims) >= 4
        threshold = quantile(tims, 0.75)
        [i for i in eachindex(tims) if tims[i] >= threshold]
    else
        Int[]
    end
    obs_per_subject = [count(o -> !o.censored, s.observations) for s in subjects]
    median_obs_per_subject = isempty(obs_per_subject) ? NaN : median(obs_per_subject)
    sparse_proxy = isfinite(median_obs_per_subject) && median_obs_per_subject <= 5 ? 1.0 : 0.0
    n_design = length(design_times)
    n_before_1 = count(t -> t <= 1.0, design_times)
    n_before_2 = count(t -> t <= 2.0, design_times)
    n_before_3 = count(t -> t <= 3.0, design_times)
    n_2_8 = count(t -> 2.0 <= t <= 8.0, design_times)
    n_after_8 = count(t -> t >= 8.0, design_times)
    frac_before_2 = n_design == 0 ? NaN : n_before_2 / n_design
    frac_after_8 = n_design == 0 ? NaN : n_after_8 / n_design
    early_sorted = sort(unique([t for t in design_times if t <= 3.0]))
    early_spacing = length(early_sorted) >= 2 ? minimum(diff(early_sorted)) : Inf
    has_abs_window = n_before_3 >= max(2, ceil(Int, 0.10 * max(n_design, 1))) ? 1.0 : 0.0
    has_dist_window = n_2_8 >= max(2, ceil(Int, 0.10 * max(n_design, 1))) ? 1.0 : 0.0
    has_term_window = n_after_8 >= max(2, ceil(Int, 0.10 * max(n_design, 1))) ? 1.0 : 0.0
    absorption_dense = n_before_3 >= 4 ? 1.0 : 0.0
    absorption_hourly = isfinite(early_spacing) && early_spacing <= 1.1 ? 1.0 : 0.0
    rich_proxy = isfinite(median_obs_per_subject) && median_obs_per_subject >= 8 ? 1.0 : 0.0
    late_only_proxy = n_before_3 == 0 && n_after_8 > 0 ? 1.0 : 0.0
    realistic_jittered = any(t -> abs(t - round(t)) > 1e-3, design_times) ? 1.0 : 0.0

    # ── L'ERREUR PROPORTIONNELLE EST INDÉFINIE LÀ OÙ LA PRÉDICTION EST NULLE ────────────────────
    # ⚠️ ET LE NOYAU RENDAIT UN NOMBRE FINI AU LIEU DE LE DIRE. Mesuré par le couloir MetaPK le
    # 2026-10-26 sur `theophylline.csv` (préflight 1701190) : en erreur PROPORTIONNELLE le noyau
    # rend un OFV de 6,3e11 avec σ_prop collé à sa borne de 2, au lieu de refuser. La cause est
    # chiffrée : `_residual_var` donne `var = (σ_prop · max(|ŷ|, SMALL))² + 1e-12`, et pour ŷ = 0
    # avec SMALL = 1e-9 le premier terme vaut 4e-18 — SIX ordres de grandeur sous le brouillage de
    # 1e-12, qui domine donc entièrement. La variance est plafonnée à 1e-12 quel que soit σ_prop, et
    # le terme de vraisemblance d'une telle observation vaut `log(1e-12) + ires²/1e-12 ≈ 5,5e11`.
    #
    # DEUX CONSÉQUENCES, ET LA SECONDE EST LA PLUS INSTRUCTIVE :
    #   - les DEUX gardes censées empêcher une division par zéro — le plancher `max(|ŷ|, SMALL)` et
    #     le brouillage `+ 1e-12` — sont exactement ce qui convertit « indéfini » en « fini et
    #     absurde ». Un filet numérique qui masque un échec d'identifiabilité ;
    #   - σ_prop n'a AUCUNE influence sur ces points (4e-18 contre 1e-12), donc leur contribution est
    #     une CONSTANTE que rien ne peut réduire, et l'optimiseur pousse σ_prop à sa borne pour les
    #     AUTRES observations. Le paramètre est piloté par des points sur lesquels il n'agit pas.
    #
    # ON SIGNALE, ON NE REFUSE PAS ENCORE (décision du propriétaire, même forme que `projected_spd`) :
    # un compte nommé, que la règle d'admissibilité lira pour déclarer le modèle d'erreur
    # INADMISSIBLE sans avoir à lire son BIC. Un refus changerait des résultats déjà produits, et sa
    # portée se mesure d'abord sur les lignes du rejeu. Ce compte ne change AUCUN nombre publié.
    #
    # LE COMPTE VISE LES OBSERVATIONS QUI RENDENT LA VRAISEMBLANCE INDÉFINIE, et pas une autre
    # population : prédiction sous le plancher, observation NON nulle (une observation nulle face à
    # une prédiction nulle n'a pas d'information mais ne divise pas par zéro), et non censurée (une
    # ligne censurée passe par la fonction de répartition, pas par la densité).
    _n_prop_indef = residual_error === :proportional ?
        count(r -> !Bool(get(r, "censored", false)) &&
                   abs(Float64(get(r, "pred", NaN))) <= SMALL &&
                   abs(Float64(get(r, "dv", 0.0))) > SMALL, rows) : 0

    summary = Dict{String,Any}(
        "n" => length(iw),
        # Le nom dit la CAUSE et non le symptôme : ce n'est pas « σ_prop à sa borne », c'est une
        # vraisemblance qui n'est pas définie à ces points-là.
        "residual_error_undefined_at_zero_prediction" => _n_prop_indef,
        "iwres_mean" => _maybe_mean(iw),
        "iwres_sd" => _maybe_std(iw),
        "iwres_abs_mean" => _maybe_mean(abs.(iw)),
        "iwres_frac_within_2" => isempty(iw) ? NaN : mean(abs.(iw) .< 2.0),
        "iwres_mean_bias" => _maybe_mean(iw),
        "cwres_mean" => _maybe_mean(cw),
        "cwres_sd" => _maybe_std(cw),
        "cwres_abs_mean" => _maybe_mean(abs.(cw)),
        "cwres_abs_median" => _maybe_median(abs.(cw)),
        "cwres_frac_within_2" => isempty(cw) ? NaN : mean(abs.(cw) .< 2.0),
        "cwres_time_slope" => _ols_slope(tims, cw),
        "cwres_pred_slope" => _ols_slope(preds, cw),
        "cwres_time_corr" => _pearson(tims, cw),
        "cwres_pred_corr" => _pearson(preds, cw),
        "cwres_pred_slope_x_terminal_window" =>
            length(terminal) >= 3 ? _ols_slope(preds[terminal], cw[terminal]) : NaN,
        "cwres_sd_x_sparse_design" => sparse_proxy * _maybe_std(cw),
        "median_obs_per_subject" => median_obs_per_subject,
        "sparse_design_proxy" => sparse_proxy,
        "design_absorption_informative_proxy" => has_abs_window,
        "design_absorption_dense_proxy" => absorption_dense,
        "design_absorption_hourly_proxy" => absorption_hourly,
        "design_sparse_proxy" => sparse_proxy,
        "design_late_only_proxy" => late_only_proxy,
        "design_rich_proxy" => rich_proxy,
        "design_realistic_jittered_proxy" => realistic_jittered,
        "n_obs_before_1h_proxy" => n_before_1,
        "n_obs_before_2h_proxy" => n_before_2,
        "n_obs_before_3h_proxy" => n_before_3,
        "n_obs_2_8h_proxy" => n_2_8,
        "n_obs_after_8h_proxy" => n_after_8,
        "frac_obs_before_2h_proxy" => frac_before_2,
        "frac_obs_after_8h_proxy" => frac_after_8,
        "has_absorption_window_proxy" => has_abs_window,
        "has_distribution_window_proxy" => has_dist_window,
        "has_terminal_window_proxy" => has_term_window,
    )
    for phase in phase_names
        cwv = phase_cw[phase]
        resv = phase_res[phase]
        tv = phase_time[phase]
        summary["n_obs_$phase"] = length(resv)
        summary["cwres_$(phase)_mean"] = _maybe_mean(cwv)
        summary["cwres_$(phase)_sd"] = _maybe_std(cwv)
        summary["cwres_$(phase)_abs_mean"] = _maybe_mean(abs.(cwv))
        summary["cwres_$(phase)_time_slope"] = _ols_slope(tv, cwv)
        summary["pred_error_$(phase)_mean"] = _maybe_mean(resv)
        summary["pred_error_$(phase)_rmse"] = _maybe_rmse(resv)
    end
    early_rmse = summary["pred_error_absorption_rmse"]
    late_rmse = summary["pred_error_elimination_rmse"]
    summary["early_vs_late_rmse_ratio"] =
        isfinite(early_rmse) && isfinite(late_rmse) && late_rmse > 0.0 ? early_rmse / late_rmse : NaN
    abias = summary["pred_error_absorption_mean"]
    ebias = summary["pred_error_elimination_mean"]
    summary["absorption_vs_elimination_bias"] =
        isfinite(abias) && isfinite(ebias) ? abias - ebias : NaN
    return rows, summary
end

function _sample_eta(rng::AbstractRNG, omega_matrix::Matrix{Float64}, iiv_mask::Vector{Bool})
    eta = zeros(length(iiv_mask))
    active = findall(iiv_mask)
    isempty(active) && return eta
    Ω = _project_spd(omega_matrix[active, active])
    eta[active] .= cholesky(Symmetric(Ω)).L * randn(rng, length(active))
    return eta
end

function _empty_vpc_summary(nsim::Int)
    return Dict{String,Any}(
        "vpc_nsim" => nsim,
        "vpc_n_obs" => 0,
        "vpc_coverage" => NaN,
        "vpc_coverage_90" => NaN,
        "vpc_coverage_50" => NaN,
        "vpc_median_abs_error" => NaN,
        "vpc_rmse_median" => NaN,
        "vpc_low_miss_frac" => NaN,
        "vpc_high_miss_frac" => NaN,
        "vpc_n_bins" => 0,
        "vpc_bin_min_n" => 0,
        "vpc_bin_max_n" => 0,
        "vpc_bin_coverage_90_min" => NaN,
        "vpc_bin_coverage_90_max" => NaN,
        "vpc_bin_coverage_90_rmse" => NaN,
        "vpc_bin_coverage_50_min" => NaN,
        "vpc_bin_coverage_50_max" => NaN,
        "vpc_bin_coverage_50_rmse" => NaN,
        "vpc_bin_low_miss_max_frac" => NaN,
        "vpc_bin_high_miss_max_frac" => NaN,
        "vpc_bin_median_abs_error_max" => NaN,
        "vpc_dvid_n_groups" => 0,
        "vpc_dvid_min_n" => 0,
        "vpc_dvid_max_n" => 0,
        "vpc_dvid_coverage_90_min" => NaN,
        "vpc_dvid_coverage_90_max" => NaN,
        "vpc_dvid_coverage_90_rmse" => NaN,
        "vpc_dvid_coverage_50_min" => NaN,
        "vpc_dvid_coverage_50_max" => NaN,
        "vpc_dvid_coverage_50_rmse" => NaN,
        "vpc_dvid_low_miss_max_frac" => NaN,
        "vpc_dvid_high_miss_max_frac" => NaN,
        "vpc_dvid_median_abs_error_max" => NaN,
        "vpc_occasion_n_groups" => 0,
        "vpc_occasion_min_n" => 0,
        "vpc_occasion_max_n" => 0,
        "vpc_occasion_coverage_90_min" => NaN,
        "vpc_occasion_coverage_90_max" => NaN,
        "vpc_occasion_coverage_90_rmse" => NaN,
        "vpc_occasion_coverage_50_min" => NaN,
        "vpc_occasion_coverage_50_max" => NaN,
        "vpc_occasion_coverage_50_rmse" => NaN,
        "vpc_occasion_low_miss_max_frac" => NaN,
        "vpc_occasion_high_miss_max_frac" => NaN,
        "vpc_occasion_median_abs_error_max" => NaN,
        "vpc_iov_enabled" => 0,
        "vpc_kind" => "not_computed",
    )
end

function _empty_pcvpc_summary(nsim::Int)
    return Dict{String,Any}(
        "pcvpc_nsim" => nsim,
        "pcvpc_n_obs" => 0,
        "pcvpc_coverage" => NaN,
        "pcvpc_coverage_90" => NaN,
        "pcvpc_coverage_50" => NaN,
        "pcvpc_median_abs_error" => NaN,
        "pcvpc_rmse_median" => NaN,
        "pcvpc_low_miss_frac" => NaN,
        "pcvpc_high_miss_frac" => NaN,
        "pcvpc_ref_pred" => NaN,
        "pcvpc_n_bins" => 0,
        "pcvpc_bin_min_n" => 0,
        "pcvpc_bin_max_n" => 0,
        "pcvpc_bin_coverage_90_min" => NaN,
        "pcvpc_bin_coverage_90_max" => NaN,
        "pcvpc_bin_coverage_90_rmse" => NaN,
        "pcvpc_bin_coverage_50_min" => NaN,
        "pcvpc_bin_coverage_50_max" => NaN,
        "pcvpc_bin_coverage_50_rmse" => NaN,
        "pcvpc_bin_low_miss_max_frac" => NaN,
        "pcvpc_bin_high_miss_max_frac" => NaN,
        "pcvpc_bin_median_abs_error_max" => NaN,
        "pcvpc_dvid_n_groups" => 0,
        "pcvpc_dvid_min_n" => 0,
        "pcvpc_dvid_max_n" => 0,
        "pcvpc_dvid_coverage_90_min" => NaN,
        "pcvpc_dvid_coverage_90_max" => NaN,
        "pcvpc_dvid_coverage_90_rmse" => NaN,
        "pcvpc_dvid_coverage_50_min" => NaN,
        "pcvpc_dvid_coverage_50_max" => NaN,
        "pcvpc_dvid_coverage_50_rmse" => NaN,
        "pcvpc_dvid_low_miss_max_frac" => NaN,
        "pcvpc_dvid_high_miss_max_frac" => NaN,
        "pcvpc_dvid_median_abs_error_max" => NaN,
        "pcvpc_occasion_n_groups" => 0,
        "pcvpc_occasion_min_n" => 0,
        "pcvpc_occasion_max_n" => 0,
        "pcvpc_occasion_coverage_90_min" => NaN,
        "pcvpc_occasion_coverage_90_max" => NaN,
        "pcvpc_occasion_coverage_90_rmse" => NaN,
        "pcvpc_occasion_coverage_50_min" => NaN,
        "pcvpc_occasion_coverage_50_max" => NaN,
        "pcvpc_occasion_coverage_50_rmse" => NaN,
        "pcvpc_occasion_low_miss_max_frac" => NaN,
        "pcvpc_occasion_high_miss_max_frac" => NaN,
        "pcvpc_occasion_median_abs_error_max" => NaN,
        "pcvpc_iov_enabled" => 0,
        "pcvpc_kind" => "not_computed",
    )
end

function _as_bool(x)
    x isa Bool && return x
    x isa Number && return x != 0
    return false
end

function _vpc_bin_summary!(rows::Vector{Dict{String,Any}}, prefix::String)
    n = length(rows)
    base = Dict{String,Any}(
        "$(prefix)_n_bins" => 0,
        "$(prefix)_bin_min_n" => 0,
        "$(prefix)_bin_max_n" => 0,
        "$(prefix)_bin_coverage_90_min" => NaN,
        "$(prefix)_bin_coverage_90_max" => NaN,
        "$(prefix)_bin_coverage_90_rmse" => NaN,
        "$(prefix)_bin_coverage_50_min" => NaN,
        "$(prefix)_bin_coverage_50_max" => NaN,
        "$(prefix)_bin_coverage_50_rmse" => NaN,
        "$(prefix)_bin_low_miss_max_frac" => NaN,
        "$(prefix)_bin_high_miss_max_frac" => NaN,
        "$(prefix)_bin_median_abs_error_max" => NaN,
        "$(prefix)_bin_method" => "equal_count_time",
    )
    n == 0 && return base

    nbins = min(8, max(1, Int(ceil(sqrt(n)))))
    sorted_idx = sortperm(collect(eachindex(rows)); by=i -> begin
        row = rows[i]
        (Float64(get(row, "time", NaN)), Int(get(row, "dvid", get(row, "cmt", 1))),
         String(get(row, "id", "")))
    end)
    by_bin = [Int[] for _ in 1:nbins]
    for (rank, idx) in enumerate(sorted_idx)
        bin = min(nbins, Int(floor((rank - 1) * nbins / n)) + 1)
        rows[idx]["$(prefix)_bin"] = bin
        rows[idx]["$(prefix)_bin_method"] = "equal_count_time"
        push!(by_bin[bin], idx)
    end

    counts = Int[]
    cov90 = Float64[]
    cov50 = Float64[]
    low = Float64[]
    high = Float64[]
    med_abs = Float64[]
    for idxs in by_bin
        isempty(idxs) && continue
        push!(counts, length(idxs))
        push!(cov90, mean([_as_bool(rows[i]["$(prefix)_in_90"]) for i in idxs]))
        push!(cov50, mean([_as_bool(rows[i]["$(prefix)_in_50"]) for i in idxs]))
        push!(low, mean([_as_bool(rows[i]["$(prefix)_miss_low"]) for i in idxs]))
        push!(high, mean([_as_bool(rows[i]["$(prefix)_miss_high"]) for i in idxs]))
        errs = Float64[]
        for i in idxs
            obs_key = prefix == "pcvpc" ? "pcvpc_dv" : "dv"
            obs = Float64(get(rows[i], obs_key, NaN))
            p50 = Float64(get(rows[i], "$(prefix)_p50", NaN))
            isfinite(obs) && isfinite(p50) && push!(errs, abs(obs - p50))
        end
        push!(med_abs, _maybe_median(errs))
    end
    base["$(prefix)_n_bins"] = length(counts)
    base["$(prefix)_bin_min_n"] = isempty(counts) ? 0 : minimum(counts)
    base["$(prefix)_bin_max_n"] = isempty(counts) ? 0 : maximum(counts)
    base["$(prefix)_bin_coverage_90_min"] = isempty(cov90) ? NaN : minimum(cov90)
    base["$(prefix)_bin_coverage_90_max"] = isempty(cov90) ? NaN : maximum(cov90)
    base["$(prefix)_bin_coverage_90_rmse"] = _maybe_rmse(cov90 .- 0.90)
    base["$(prefix)_bin_coverage_50_min"] = isempty(cov50) ? NaN : minimum(cov50)
    base["$(prefix)_bin_coverage_50_max"] = isempty(cov50) ? NaN : maximum(cov50)
    base["$(prefix)_bin_coverage_50_rmse"] = _maybe_rmse(cov50 .- 0.50)
    base["$(prefix)_bin_low_miss_max_frac"] = isempty(low) ? NaN : maximum(low)
    base["$(prefix)_bin_high_miss_max_frac"] = isempty(high) ? NaN : maximum(high)
    finite_med_abs = _finite_values(med_abs)
    base["$(prefix)_bin_median_abs_error_max"] =
        isempty(finite_med_abs) ? NaN : maximum(finite_med_abs)
    return base
end

function _vpc_group_summary(rows::Vector{Dict{String,Any}}, prefix::String,
                            group_field::String, label::String)
    base = Dict{String,Any}(
        "$(prefix)_$(label)_n_groups" => 0,
        "$(prefix)_$(label)_min_n" => 0,
        "$(prefix)_$(label)_max_n" => 0,
        "$(prefix)_$(label)_coverage_90_min" => NaN,
        "$(prefix)_$(label)_coverage_90_max" => NaN,
        "$(prefix)_$(label)_coverage_90_rmse" => NaN,
        "$(prefix)_$(label)_coverage_50_min" => NaN,
        "$(prefix)_$(label)_coverage_50_max" => NaN,
        "$(prefix)_$(label)_coverage_50_rmse" => NaN,
        "$(prefix)_$(label)_low_miss_max_frac" => NaN,
        "$(prefix)_$(label)_high_miss_max_frac" => NaN,
        "$(prefix)_$(label)_median_abs_error_max" => NaN,
    )
    isempty(rows) && return base

    by_group = Dict{Any,Vector{Int}}()
    for (i, row) in enumerate(rows)
        key = get(row, group_field, missing)
        ismissing(key) && continue
        push!(get!(by_group, key, Int[]), i)
    end
    isempty(by_group) && return base

    counts = Int[]
    cov90 = Float64[]
    cov50 = Float64[]
    low = Float64[]
    high = Float64[]
    med_abs = Float64[]
    obs_key = prefix == "pcvpc" ? "pcvpc_dv" : "dv"
    for idxs in values(by_group)
        isempty(idxs) && continue
        push!(counts, length(idxs))
        push!(cov90, mean([_as_bool(rows[i]["$(prefix)_in_90"]) for i in idxs]))
        push!(cov50, mean([_as_bool(rows[i]["$(prefix)_in_50"]) for i in idxs]))
        push!(low, mean([_as_bool(rows[i]["$(prefix)_miss_low"]) for i in idxs]))
        push!(high, mean([_as_bool(rows[i]["$(prefix)_miss_high"]) for i in idxs]))
        errs = Float64[]
        for i in idxs
            obs = Float64(get(rows[i], obs_key, NaN))
            p50 = Float64(get(rows[i], "$(prefix)_p50", NaN))
            isfinite(obs) && isfinite(p50) && push!(errs, abs(obs - p50))
        end
        push!(med_abs, _maybe_median(errs))
    end
    base["$(prefix)_$(label)_n_groups"] = length(counts)
    base["$(prefix)_$(label)_min_n"] = isempty(counts) ? 0 : minimum(counts)
    base["$(prefix)_$(label)_max_n"] = isempty(counts) ? 0 : maximum(counts)
    base["$(prefix)_$(label)_coverage_90_min"] = isempty(cov90) ? NaN : minimum(cov90)
    base["$(prefix)_$(label)_coverage_90_max"] = isempty(cov90) ? NaN : maximum(cov90)
    base["$(prefix)_$(label)_coverage_90_rmse"] = _maybe_rmse(cov90 .- 0.90)
    base["$(prefix)_$(label)_coverage_50_min"] = isempty(cov50) ? NaN : minimum(cov50)
    base["$(prefix)_$(label)_coverage_50_max"] = isempty(cov50) ? NaN : maximum(cov50)
    base["$(prefix)_$(label)_coverage_50_rmse"] = _maybe_rmse(cov50 .- 0.50)
    base["$(prefix)_$(label)_low_miss_max_frac"] = isempty(low) ? NaN : maximum(low)
    base["$(prefix)_$(label)_high_miss_max_frac"] = isempty(high) ? NaN : maximum(high)
    finite_med_abs = _finite_values(med_abs)
    base["$(prefix)_$(label)_median_abs_error_max"] =
        isempty(finite_med_abs) ? NaN : maximum(finite_med_abs)
    return base
end

function _vpc_diagnostics(subjects::Vector{SubjectData}, model::NLMEModel,
                          raw::Vector{Float64}, betas::Vector{Float64},
                          covariate_effects::Vector{CovariateEffect},
                          cov_idx::Vector{Int}, omega_matrix::Matrix{Float64},
                          iiv_mask::Vector{Bool}, sigma_add::Float64, sigma_prop::Float64,
                          dt_max::Float64, residual_error::Symbol;
                          seed::Int=2026, nsim::Int=40, deadline::Float64=Inf)
    nsim = max(nsim, 0)
    rows = Dict{String,Any}[]
    pc_rows = Dict{String,Any}[]
    nsim <= 0 && return rows, _empty_vpc_summary(nsim), pc_rows, _empty_pcvpc_summary(nsim)
    # ── LA VPC EST LA QUATRIÈME PORTE VERS L'ODE, ET ELLE N'AVAIT PAS D'ÉCHÉANCE ──────────────
    # Mesuré sur la v15 (`sim_1cmt_iv_cov`, tâche 1182572_4) : le candidat `2cmt_oral` a coûté
    # 60 692 s sous un budget de 1 800 s. La boucle E, la marginale et le pas M sont bornés ; la VPC
    # qui suit ne l'était pas — 500 simulations × 60 sujets, chacune une intégration que le modèle
    # rend raide (KA → ∞ sur une donnée bolus). Deux barreaux de l'échelle IIV, deux VPC de ~8 h.
    # Passé l'échéance absolue du fit, la VPC est sautée et le résumé le DIT ; atteinte en cours de
    # route, elle est tronquée aux sujets déjà simulés et le dit aussi. Le critère n'est pas privé de
    # VPC pour un candidat sain : son échéance est encore devant lui.
    if time() > deadline
        vs = _empty_vpc_summary(nsim); vs["vpc_status"] = "skipped_time_budget"
        # L22 (b) : l'appelant (`fit_saem`) écrit « n/N sujets simulés » dès que le statut n'est pas
        # « ok » ; sans cette clé il levait KeyError, et la graine ENTIÈRE était perdue. Atteint dès
        # que l'échéance de la graine tombe avant la VPC — rare tant que les graines 2 et 3
        # repartaient avec le budget entier, courant depuis qu'elles sont bornées par l'échéance.
        vs["vpc_n_subjects_done"] = 0
        ps = _empty_pcvpc_summary(nsim); ps["pcvpc_status"] = "skipped_time_budget"
        return rows, vs, pc_rows, ps
    end
    vpc_status = "ok"; n_subjects_done = 0

    np = length(model.param_names)
    typical_pred_by_obs = Dict{Tuple{String,Int},Float64}()
    typical_positive = Float64[]
    for subj in subjects
        pred_typical = _predict_subject_raw_cov(model, raw, betas, covariate_effects,
                                                cov_idx, zeros(np), subj; dt_max=dt_max)
        for (j, obs) in pairs(subj.observations)
            if !obs.censored && isfinite(obs.dv) && j <= length(pred_typical) &&
               isfinite(pred_typical[j]) && pred_typical[j] > SMALL
                typical_pred_by_obs[(subj.id, j)] = pred_typical[j]
                push!(typical_positive, pred_typical[j])
            end
        end
    end
    pc_ref_pred = isempty(typical_positive) ? NaN : median(typical_positive)

    rng = MersenneTwister(seed)
    cover90 = Bool[]
    cover50 = Bool[]
    low_miss = Bool[]
    high_miss = Bool[]
    abs_err = Float64[]
    med_err = Float64[]
    pc_cover90 = Bool[]
    pc_cover50 = Bool[]
    pc_low_miss = Bool[]
    pc_high_miss = Bool[]
    pc_abs_err = Float64[]
    pc_med_err = Float64[]
    for subj in subjects
        if time() > deadline
            vpc_status = "truncated_time_budget"; break
        end
        n_subjects_done += 1
        obs_keep = [j for j in eachindex(subj.observations) if !subj.observations[j].censored &&
                    isfinite(subj.observations[j].dv)]
        isempty(obs_keep) && continue
        sims = [Float64[] for _ in obs_keep]
        pc_sims = [Float64[] for _ in obs_keep]
        for _ in 1:nsim
            eta = _sample_eta(rng, omega_matrix, iiv_mask)
            pred = _predict_subject_raw_cov(model, raw, betas, covariate_effects,
                                            cov_idx, eta, subj; dt_max=dt_max)
            any(!isfinite, pred) && continue
            var = _residual_var(pred, sigma_add, sigma_prop, residual_error)
            for (slot, j) in enumerate(obs_keep)
                sd = sqrt(max(var[j], SMALL))
                sim_y = pred[j] + sd * randn(rng)
                push!(sims[slot], sim_y)
                typ = get(typical_pred_by_obs, (subj.id, j), NaN)
                if isfinite(pc_ref_pred) && isfinite(typ) && typ > SMALL
                    push!(pc_sims[slot], sim_y * pc_ref_pred / typ)
                end
            end
        end
        for (slot, j) in enumerate(obs_keep)
            vals = sims[slot]
            obs = subj.observations[j]
            if length(vals) < 5
                continue
            end
            q05 = quantile(vals, 0.05)
            q25 = quantile(vals, 0.25)
            q50 = quantile(vals, 0.50)
            q75 = quantile(vals, 0.75)
            q95 = quantile(vals, 0.95)
            in90 = q05 <= obs.dv <= q95
            in50 = q25 <= obs.dv <= q75
            miss_low = obs.dv < q05
            miss_high = obs.dv > q95
            push!(cover90, in90)
            push!(cover50, in50)
            push!(low_miss, miss_low)
            push!(high_miss, miss_high)
            push!(abs_err, abs(obs.dv - q50))
            push!(med_err, obs.dv - q50)
            push!(rows, Dict{String,Any}(
                "id" => subj.id,
                "time" => obs.time,
                "cmt" => obs.cmt,
                "dvid" => obs.dvid,
                "occasion" => obs.occasion,
                "dv" => obs.dv,
                "vpc_p05" => q05,
                "vpc_p25" => q25,
                "vpc_p50" => q50,
                "vpc_p75" => q75,
                "vpc_p95" => q95,
                "vpc_in_90" => in90,
                "vpc_in_50" => in50,
                "vpc_miss_low" => miss_low,
                "vpc_miss_high" => miss_high,
            ))
            pc_vals = pc_sims[slot]
            typ = get(typical_pred_by_obs, (subj.id, j), NaN)
            if length(pc_vals) >= 5 && isfinite(pc_ref_pred) && isfinite(typ) && typ > SMALL
                pc_obs = obs.dv * pc_ref_pred / typ
                pc_q05 = quantile(pc_vals, 0.05)
                pc_q25 = quantile(pc_vals, 0.25)
                pc_q50 = quantile(pc_vals, 0.50)
                pc_q75 = quantile(pc_vals, 0.75)
                pc_q95 = quantile(pc_vals, 0.95)
                pc_in90 = pc_q05 <= pc_obs <= pc_q95
                pc_in50 = pc_q25 <= pc_obs <= pc_q75
                pc_miss_low = pc_obs < pc_q05
                pc_miss_high = pc_obs > pc_q95
                push!(pc_cover90, pc_in90)
                push!(pc_cover50, pc_in50)
                push!(pc_low_miss, pc_miss_low)
                push!(pc_high_miss, pc_miss_high)
                push!(pc_abs_err, abs(pc_obs - pc_q50))
                push!(pc_med_err, pc_obs - pc_q50)
                push!(pc_rows, Dict{String,Any}(
                    "id" => subj.id,
                    "time" => obs.time,
                    "cmt" => obs.cmt,
                    "dvid" => obs.dvid,
                    "occasion" => obs.occasion,
                    "dv" => obs.dv,
                    "pcvpc_dv" => pc_obs,
                    "pcvpc_typical_pred" => typ,
                    "pcvpc_ref_pred" => pc_ref_pred,
                    "pcvpc_p05" => pc_q05,
                    "pcvpc_p25" => pc_q25,
                    "pcvpc_p50" => pc_q50,
                    "pcvpc_p75" => pc_q75,
                    "pcvpc_p95" => pc_q95,
                    "pcvpc_in_90" => pc_in90,
                    "pcvpc_in_50" => pc_in50,
                    "pcvpc_miss_low" => pc_miss_low,
                    "pcvpc_miss_high" => pc_miss_high,
                ))
            end
        end
    end
    n = length(cover90)
    pc_n = length(pc_cover90)
    vpc_bin_summary = _vpc_bin_summary!(rows, "vpc")
    pcvpc_bin_summary = _vpc_bin_summary!(pc_rows, "pcvpc")
    vpc_dvid_summary = _vpc_group_summary(rows, "vpc", "dvid", "dvid")
    vpc_occasion_summary = _vpc_group_summary(rows, "vpc", "occasion", "occasion")
    pcvpc_dvid_summary = _vpc_group_summary(pc_rows, "pcvpc", "dvid", "dvid")
    pcvpc_occasion_summary = _vpc_group_summary(pc_rows, "pcvpc", "occasion", "occasion")
    summary = Dict{String,Any}(
        "vpc_nsim" => nsim,
        "vpc_n_obs" => n,
        "vpc_coverage" => n == 0 ? NaN : mean(cover90),
        "vpc_coverage_90" => n == 0 ? NaN : mean(cover90),
        "vpc_coverage_50" => n == 0 ? NaN : mean(cover50),
        "vpc_median_abs_error" => _maybe_median(abs_err),
        "vpc_rmse_median" => _maybe_rmse(med_err),
        "vpc_low_miss_frac" => n == 0 ? NaN : mean(low_miss),
        "vpc_high_miss_frac" => n == 0 ? NaN : mean(high_miss),
        "vpc_iov_enabled" => 0,
        "vpc_kind" => "parametric_population_vpc",
        "vpc_status" => vpc_status,
        "vpc_n_subjects_done" => n_subjects_done,
        "vpc_n_subjects" => length(subjects),
    )
    for (k, v) in vpc_bin_summary
        summary[k] = v
    end
    for group_summary in (vpc_dvid_summary, vpc_occasion_summary)
        for (k, v) in group_summary
            summary[k] = v
        end
    end
    pc_summary = Dict{String,Any}(
        "pcvpc_status" => vpc_status,
        "pcvpc_nsim" => nsim,
        "pcvpc_n_obs" => pc_n,
        "pcvpc_coverage" => pc_n == 0 ? NaN : mean(pc_cover90),
        "pcvpc_coverage_90" => pc_n == 0 ? NaN : mean(pc_cover90),
        "pcvpc_coverage_50" => pc_n == 0 ? NaN : mean(pc_cover50),
        "pcvpc_median_abs_error" => _maybe_median(pc_abs_err),
        "pcvpc_rmse_median" => _maybe_rmse(pc_med_err),
        "pcvpc_low_miss_frac" => pc_n == 0 ? NaN : mean(pc_low_miss),
        "pcvpc_high_miss_frac" => pc_n == 0 ? NaN : mean(pc_high_miss),
        "pcvpc_ref_pred" => pc_ref_pred,
        "pcvpc_iov_enabled" => 0,
        "pcvpc_kind" => "prediction_corrected_population_vpc",
    )
    for (k, v) in pcvpc_bin_summary
        pc_summary[k] = v
    end
    for group_summary in (pcvpc_dvid_summary, pcvpc_occasion_summary)
        for (k, v) in group_summary
            pc_summary[k] = v
        end
    end
    return rows, summary, pc_rows, pc_summary
end

function _vpc_diagnostics_iov(slice_subjects::Vector{SubjectData}, slice_patient::Vector{Int},
                              model::NLMEModel, raw::Vector{Float64}, betas::Vector{Float64},
                              covariate_effects::Vector{CovariateEffect},
                              cov_idx::Vector{Int}, omega_matrix::Matrix{Float64},
                              iiv_mask::Vector{Bool}, iov_matrix::Matrix{Float64},
                              iov_mask::Vector{Bool}, sigma_add::Float64,
                              sigma_prop::Float64, dt_max::Float64,
                              residual_error::Symbol; seed::Int=2026, nsim::Int=40)
    nsim = max(nsim, 0)
    rows = Dict{String,Any}[]
    pc_rows = Dict{String,Any}[]
    if nsim <= 0
        vpc = _empty_vpc_summary(nsim)
        pcvpc = _empty_pcvpc_summary(nsim)
        vpc["vpc_kind"] = "not_computed_iov"
        pcvpc["pcvpc_kind"] = "not_computed_iov"
        vpc["vpc_iov_enabled"] = 1
        pcvpc["pcvpc_iov_enabled"] = 1
        return rows, vpc, pc_rows, pcvpc
    end

    np = length(model.param_names)
    n_pat = isempty(slice_patient) ? 0 : maximum(slice_patient)
    obs_keep_by_slice = Vector{Vector{Int}}(undef, length(slice_subjects))
    sims_by_slice = Vector{Vector{Vector{Float64}}}(undef, length(slice_subjects))
    pc_sims_by_slice = Vector{Vector{Vector{Float64}}}(undef, length(slice_subjects))
    typical_pred_by_obs = Dict{Tuple{Int,Int},Float64}()
    typical_positive = Float64[]
    for (i, subj) in enumerate(slice_subjects)
        obs_keep = [j for j in eachindex(subj.observations)
                    if !subj.observations[j].censored && isfinite(subj.observations[j].dv)]
        obs_keep_by_slice[i] = obs_keep
        sims_by_slice[i] = [Float64[] for _ in obs_keep]
        pc_sims_by_slice[i] = [Float64[] for _ in obs_keep]
        pred_typical = _predict_subject_raw_cov(model, raw, betas, covariate_effects,
                                                cov_idx, zeros(np), subj; dt_max=dt_max)
        for j in obs_keep
            if j <= length(pred_typical) && isfinite(pred_typical[j]) && pred_typical[j] > SMALL
                typical_pred_by_obs[(i, j)] = pred_typical[j]
                push!(typical_positive, pred_typical[j])
            end
        end
    end
    pc_ref_pred = isempty(typical_positive) ? NaN : median(typical_positive)

    rng = MersenneTwister(seed)
    for _ in 1:nsim
        eta_by_patient = [_sample_eta(rng, omega_matrix, iiv_mask) for _ in 1:n_pat]
        for (i, subj) in enumerate(slice_subjects)
            obs_keep = obs_keep_by_slice[i]
            isempty(obs_keep) && continue
            pidx = slice_patient[i]
            eta = 1 <= pidx <= length(eta_by_patient) ? eta_by_patient[pidx] : zeros(np)
            kappa = _sample_eta(rng, iov_matrix, iov_mask)
            pred = _predict_subject_raw_cov(model, raw, betas, covariate_effects,
                                            cov_idx, eta .+ kappa, subj; dt_max=dt_max)
            any(!isfinite, pred) && continue
            var = _residual_var(pred, sigma_add, sigma_prop, residual_error)
            for (slot, j) in enumerate(obs_keep)
                sd = sqrt(max(var[j], SMALL))
                sim_y = pred[j] + sd * randn(rng)
                push!(sims_by_slice[i][slot], sim_y)
                typ = get(typical_pred_by_obs, (i, j), NaN)
                if isfinite(pc_ref_pred) && isfinite(typ) && typ > SMALL
                    push!(pc_sims_by_slice[i][slot], sim_y * pc_ref_pred / typ)
                end
            end
        end
    end

    cover90 = Bool[]
    cover50 = Bool[]
    low_miss = Bool[]
    high_miss = Bool[]
    abs_err = Float64[]
    med_err = Float64[]
    pc_cover90 = Bool[]
    pc_cover50 = Bool[]
    pc_low_miss = Bool[]
    pc_high_miss = Bool[]
    pc_abs_err = Float64[]
    pc_med_err = Float64[]
    for (i, subj) in enumerate(slice_subjects)
        obs_keep = obs_keep_by_slice[i]
        for (slot, j) in enumerate(obs_keep)
            vals = sims_by_slice[i][slot]
            obs = subj.observations[j]
            if length(vals) < 5
                continue
            end
            q05 = quantile(vals, 0.05)
            q25 = quantile(vals, 0.25)
            q50 = quantile(vals, 0.50)
            q75 = quantile(vals, 0.75)
            q95 = quantile(vals, 0.95)
            in90 = q05 <= obs.dv <= q95
            in50 = q25 <= obs.dv <= q75
            miss_low = obs.dv < q05
            miss_high = obs.dv > q95
            push!(cover90, in90)
            push!(cover50, in50)
            push!(low_miss, miss_low)
            push!(high_miss, miss_high)
            push!(abs_err, abs(obs.dv - q50))
            push!(med_err, obs.dv - q50)
            push!(rows, Dict{String,Any}(
                "id" => subj.id,
                "time" => obs.time,
                "cmt" => obs.cmt,
                "dvid" => obs.dvid,
                "occasion" => obs.occasion,
                "dv" => obs.dv,
                "vpc_p05" => q05,
                "vpc_p25" => q25,
                "vpc_p50" => q50,
                "vpc_p75" => q75,
                "vpc_p95" => q95,
                "vpc_in_90" => in90,
                "vpc_in_50" => in50,
                "vpc_miss_low" => miss_low,
                "vpc_miss_high" => miss_high,
            ))

            pc_vals = pc_sims_by_slice[i][slot]
            typ = get(typical_pred_by_obs, (i, j), NaN)
            if length(pc_vals) >= 5 && isfinite(pc_ref_pred) && isfinite(typ) && typ > SMALL
                pc_obs = obs.dv * pc_ref_pred / typ
                pc_q05 = quantile(pc_vals, 0.05)
                pc_q25 = quantile(pc_vals, 0.25)
                pc_q50 = quantile(pc_vals, 0.50)
                pc_q75 = quantile(pc_vals, 0.75)
                pc_q95 = quantile(pc_vals, 0.95)
                pc_in90 = pc_q05 <= pc_obs <= pc_q95
                pc_in50 = pc_q25 <= pc_obs <= pc_q75
                pc_miss_low = pc_obs < pc_q05
                pc_miss_high = pc_obs > pc_q95
                push!(pc_cover90, pc_in90)
                push!(pc_cover50, pc_in50)
                push!(pc_low_miss, pc_miss_low)
                push!(pc_high_miss, pc_miss_high)
                push!(pc_abs_err, abs(pc_obs - pc_q50))
                push!(pc_med_err, pc_obs - pc_q50)
                push!(pc_rows, Dict{String,Any}(
                    "id" => subj.id,
                    "time" => obs.time,
                    "cmt" => obs.cmt,
                    "dvid" => obs.dvid,
                    "occasion" => obs.occasion,
                    "dv" => obs.dv,
                    "pcvpc_dv" => pc_obs,
                    "pcvpc_typical_pred" => typ,
                    "pcvpc_ref_pred" => pc_ref_pred,
                    "pcvpc_p05" => pc_q05,
                    "pcvpc_p25" => pc_q25,
                    "pcvpc_p50" => pc_q50,
                    "pcvpc_p75" => pc_q75,
                    "pcvpc_p95" => pc_q95,
                    "pcvpc_in_90" => pc_in90,
                    "pcvpc_in_50" => pc_in50,
                    "pcvpc_miss_low" => pc_miss_low,
                    "pcvpc_miss_high" => pc_miss_high,
                ))
            end
        end
    end
    n = length(cover90)
    pc_n = length(pc_cover90)
    vpc_bin_summary = _vpc_bin_summary!(rows, "vpc")
    pcvpc_bin_summary = _vpc_bin_summary!(pc_rows, "pcvpc")
    vpc_dvid_summary = _vpc_group_summary(rows, "vpc", "dvid", "dvid")
    vpc_occasion_summary = _vpc_group_summary(rows, "vpc", "occasion", "occasion")
    pcvpc_dvid_summary = _vpc_group_summary(pc_rows, "pcvpc", "dvid", "dvid")
    pcvpc_occasion_summary = _vpc_group_summary(pc_rows, "pcvpc", "occasion", "occasion")
    summary = Dict{String,Any}(
        "vpc_nsim" => nsim,
        "vpc_n_obs" => n,
        "vpc_coverage" => n == 0 ? NaN : mean(cover90),
        "vpc_coverage_90" => n == 0 ? NaN : mean(cover90),
        "vpc_coverage_50" => n == 0 ? NaN : mean(cover50),
        "vpc_median_abs_error" => _maybe_median(abs_err),
        "vpc_rmse_median" => _maybe_rmse(med_err),
        "vpc_low_miss_frac" => n == 0 ? NaN : mean(low_miss),
        "vpc_high_miss_frac" => n == 0 ? NaN : mean(high_miss),
        "vpc_iov_enabled" => 1,
        "vpc_kind" => "parametric_population_iov_vpc",
    )
    for (k, v) in vpc_bin_summary
        summary[k] = v
    end
    for group_summary in (vpc_dvid_summary, vpc_occasion_summary)
        for (k, v) in group_summary
            summary[k] = v
        end
    end
    pc_summary = Dict{String,Any}(
        "pcvpc_nsim" => nsim,
        "pcvpc_n_obs" => pc_n,
        "pcvpc_coverage" => pc_n == 0 ? NaN : mean(pc_cover90),
        "pcvpc_coverage_90" => pc_n == 0 ? NaN : mean(pc_cover90),
        "pcvpc_coverage_50" => pc_n == 0 ? NaN : mean(pc_cover50),
        "pcvpc_median_abs_error" => _maybe_median(pc_abs_err),
        "pcvpc_rmse_median" => _maybe_rmse(pc_med_err),
        "pcvpc_low_miss_frac" => pc_n == 0 ? NaN : mean(pc_low_miss),
        "pcvpc_high_miss_frac" => pc_n == 0 ? NaN : mean(pc_high_miss),
        "pcvpc_ref_pred" => pc_ref_pred,
        "pcvpc_iov_enabled" => 1,
        "pcvpc_kind" => "prediction_corrected_population_iov_vpc",
    )
    for (k, v) in pcvpc_bin_summary
        pc_summary[k] = v
    end
    for group_summary in (pcvpc_dvid_summary, pcvpc_occasion_summary)
        for (k, v) in group_summary
            pc_summary[k] = v
        end
    end
    return rows, summary, pc_rows, pc_summary
end

function _xgboost_features(fit_fields::Dict{String,Any}, model::NLMEModel,
                           theta::Vector{Float64}, omega::Vector{Float64},
                           iiv_mask::Vector{Bool},
                           se_theta::Vector{Float64}, rse_theta::Vector{Float64},
                           beta_names::Vector{String}, betas::Vector{Float64},
                           se_beta::Vector{Float64}, rse_beta::Vector{Float64},
                           omega_param_names::Vector{String}, omega_param_values::Vector{Float64},
                           se_omega::Vector{Float64}, rse_omega::Vector{Float64},
                           sigma_names::Vector{String}, sigma_values::Vector{Float64},
                           se_sigma::Vector{Float64}, rse_sigma::Vector{Float64},
                           covariance_theta::Matrix{Float64},
                           residual_summary::Dict{String,Any},
                           curve_summary::Dict{String,Any},
                           vpc_summary::Dict{String,Any},
                           pcvpc_summary::Dict{String,Any})
    rse_all = _finite_values(vcat(rse_theta, rse_beta, rse_omega, rse_sigma))
    rse_fixed = _finite_values(vcat(rse_theta, rse_beta))
    rse_omega_vals = _finite_values(rse_omega)
    rse_sigma_vals = _finite_values(rse_sigma)
    omega_active = [omega[i] for i in eachindex(omega) if iiv_mask[i]]
    cv = sqrt.(max.(omega_active, 0.0)) .* 100.0
    n_par = fit_fields["bic_parameter_count"]
    cov_eigs = try
        vals = eigvals(Symmetric(covariance_theta))
        [Float64(v) for v in vals if isfinite(v)]
    catch
        Float64[]
    end
    cov_available = fit_fields["covariance_status"] in ("ok", "projected_spd")
    cov_status = String(fit_fields["covariance_status"])
    fim_cond = Float64(get(fit_fields, "fim_condition_number", NaN))
    cor_cond = Float64(get(fit_fields, "correlation_condition_number", NaN))
    cov_diag = [Float64(covariance_theta[i, i]) for i in 1:size(covariance_theta, 1)
                if isfinite(covariance_theta[i, i])]
    se_theta_vals = _finite_values(se_theta)
    se_omega_vals = _finite_values(se_omega)
    se_sigma_vals = _finite_values(se_sigma)
    residual_n = Float64(get(residual_summary, "n", NaN))
    n_dose_events = Float64(get(fit_fields, "n_dose_events", NaN))
    n_subjects = Float64(get(fit_fields, "n_subjects", NaN))
    out = Dict{String,Any}(
        "candidate" => model.name,
        "success" => Int(fit_fields["converged"] && isfinite(fit_fields["objective"])),
        "fit_converged" => Int(fit_fields["converged"]),
        "diagnostics_converged" => Int(isfinite(residual_n) && residual_n > 0.0),
        "objective" => fit_fields["objective"],
        "ofv" => fit_fields["objective"],
        "logLik" => -fit_fields["objective"] / 2,
        "BIC" => fit_fields["bic"],
        "bic" => fit_fields["bic"],
        "AIC" => fit_fields["objective"] + 2 * n_par,
        "n_par" => n_par,
        "n_params" => length(model.param_names),
        "n_observations" => fit_fields["n_observations"],
        "n_subjects" => fit_fields["n_subjects"],
        "n_dvid" => get(fit_fields, "n_dvid", NaN),
        "has_multiple_dvid" => Int(get(fit_fields, "n_dvid", 1) > 1),
        "rse_available" => Int(!isempty(rse_all)),
        "max_rse_pct" => isempty(rse_all) ? NaN : maximum(rse_all),
        "rse_max_pct" => isempty(rse_all) ? NaN : maximum(rse_all),
        "rse_median_pct" => _maybe_median(rse_all),
        "rse_median" => _maybe_median(rse_all),
        "n_rse_gt50" => count(>(50.0), rse_all),
        "n_rse_gt100" => count(>(100.0), rse_all),
        "frac_rse_under_50" => isempty(rse_all) ? NaN : mean(rse_all .< 50.0),
        "fixed_rse_max_pct" => isempty(rse_fixed) ? NaN : maximum(rse_fixed),
        "omega_rse_max_pct" => isempty(rse_omega_vals) ? NaN : maximum(rse_omega_vals),
        "sigma_rse_max_pct" => isempty(rse_sigma_vals) ? NaN : maximum(rse_sigma_vals),
        "cwres_available" => Int(isfinite(get(residual_summary, "cwres_sd", NaN))),
        "n_table_rows" => get(residual_summary, "n", NaN),
        # ── LE COMPTE D'OBSERVATIONS A VRAISEMBLANCE INDEFINIE, PUBLIE ──────────────────────────
        # Calcule dans `_residual_diagnostics` ; sans ce transport il resterait dans un resume que
        # personne ne relit. La regle d'admissibilite doit pouvoir le lire pour declarer un modele
        # d'erreur INADMISSIBLE sans lire son BIC -- un BIC de 6,3e11 n'est pas un BIC.
        "residual_error_undefined_at_zero_prediction" =>
            get(residual_summary, "residual_error_undefined_at_zero_prediction", 0),
        "omega_available" => Int(!isempty(omega_active)),
        "omega_size" => length(omega_param_values),
        "n_iiv_active" => count(identity, iiv_mask),
        "omega_diag_max" => isempty(omega_active) ? NaN : maximum(omega_active),
        "omega_cv_median_pct" => isempty(cv) ? NaN : median(cv),
        "omega_cv_max_pct" => isempty(cv) ? NaN : maximum(cv),
        "n_omega_cv_gt100" => count(>(100.0), cv),
        "n_omega_cv_gt150" => count(>(150.0), cv),
        "n_omega_cv_gt200" => count(>(200.0), cv),
        "omega_matrix_pd" => Int(fit_fields["omega_min_eigen"] > 0.0),
        "omega_matrix_min_eigen" => fit_fields["omega_min_eigen"],
        "omega_matrix_max_abs_corr" => fit_fields["omega_max_abs_corr"],
        "omega_condition" => fit_fields["omega_condition"],
        "sigma_available" => 1,
        "sigma_size" => fit_fields["residual_error_npar"],
        "covariance_max_abs_corr" => _covariance_max_abs_corr(covariance_theta),
        "covariance_available" => Int(cov_available),
        "covariance_usable" => Int(cov_available),
        "covariance_converged" => Int(cov_status == "ok"),
        "covariance_projected_spd" => Int(cov_status == "projected_spd"),
        "covariance_not_computed" => Int(cov_status == "not_computed"),
        "covariance_failed" => Int(!(cov_status in ("ok", "projected_spd", "not_computed"))),
        "covariance_param_count" => size(covariance_theta, 1),
        "covariance_rank_proxy" => count(>(1e-10), cov_eigs),
        "covariance_diag_min" => isempty(cov_diag) ? NaN : minimum(cov_diag),
        "covariance_diag_max" => isempty(cov_diag) ? NaN : maximum(cov_diag),
        "covariance_min_eigen" => isempty(cov_eigs) ? NaN : minimum(cov_eigs),
        "fim_cond" => fim_cond,
        "fim_condition_number" => fim_cond,
        "correlation_condition_number" => cor_cond,
        "fim_log10_condition" => isfinite(fim_cond) && fim_cond > 0.0 ? log10(fim_cond) : NaN,
        "fim_ill_conditioned" => Int(isfinite(fim_cond) && fim_cond > 1e8),
        # ⚠️ `missing` ET PAS 0 QUAND LE NOMBRE N'EST PAS LISIBLE. Mesuré sur les points de
        # reprise du 2026-10-26 (job 1701351) : M3 et M6 ne calculent pas les erreurs-types,
        # `correlation_condition_number` y sort donc `null` — et ce drapeau sortait 0, qui se lit
        # « bien conditionné ». C'est la faute que je venais de nommer pour le NOMBRE, répétée
        # sur le DRAPEAU : 0 comme Inf sont lus comme un verdict, `missing` ne l'est pas.
        # `fim_ill_conditioned`, juste au-dessus, a la même forme — il n'est PAS touché ici :
        # c'est un trait sur lequel des modèles sont déjà entraînés. Signalé, pas changé.
        "correlation_ill_conditioned" => isfinite(cor_cond) ?
                                         Int(cor_cond > SEUIL_COND_CORRELATION_NOYAU) : missing,
        "se_available" => Int(!isempty(se_theta_vals) || !isempty(se_omega_vals) || !isempty(se_sigma_vals)),
        "theta_se_available" => Int(!isempty(se_theta_vals)),
        "omega_se_available" => Int(!isempty(se_omega_vals)),
        "sigma_se_available" => Int(!isempty(se_sigma_vals)),
        "covariance_pd" => Int(cov_available && !isempty(cov_eigs) && minimum(cov_eigs) > 0.0),
        "sigma_median" => min(fit_fields["sigma_add"], fit_fields["sigma_prop"]),
        "sigma_max" => max(fit_fields["sigma_add"], fit_fields["sigma_prop"]),
        "sigma" => max(fit_fields["sigma_add"], fit_fields["sigma_prop"]),
        "sigma_prop" => fit_fields["sigma_prop"],
        "sigma_add" => fit_fields["sigma_add"],
        "s_prop" => fit_fields["sigma_prop"],
        "s_add" => fit_fields["sigma_add"],
        "sigma_npar" => fit_fields["residual_error_npar"],
        "residual_error_model" => fit_fields["residual_error"],
        "mh_acceptance" => fit_fields["acceptance"],
        "acceptance" => fit_fields["acceptance"],
        "converged" => Int(fit_fields["converged"]),
        "fit_valid_for_bic" => Int(isfinite(fit_fields["bic"]) && isfinite(fit_fields["objective"])),
        "seed" => get(fit_fields, "seed", NaN),
        "n_dose_rows" => get(fit_fields, "n_dose_events", NaN),
        "n_infusion_events" => get(fit_fields, "n_infusion_events", NaN),
        "n_reset_events" => get(fit_fields, "n_reset_events", NaN),
        "n_covariates_loaded" => get(fit_fields, "n_covariates_loaded", NaN),
        "n_occasion_covariates" => get(fit_fields, "n_occasion_covariates", NaN),
        "n_occasion_varying_covariates" => get(fit_fields, "n_occasion_varying_covariates", NaN),
        "has_occasion_varying_covariates" => get(fit_fields, "has_occasion_varying_covariates", 0),
        "max_occasion_covariate_range" => get(fit_fields, "max_occasion_covariate_range", NaN),
        "n_time_covariates" => get(fit_fields, "n_time_covariates", NaN),
        "n_time_varying_covariates" => get(fit_fields, "n_time_varying_covariates", NaN),
        "has_time_varying_covariates" => get(fit_fields, "has_time_varying_covariates", 0),
        "max_time_covariate_range" => get(fit_fields, "max_time_covariate_range", NaN),
        "has_steady_state" => Int(get(fit_fields, "n_steady_state_events", 0) > 0),
        "n_steady_state_events" => get(fit_fields, "n_steady_state_events", NaN),
        "n_steady_state_replace_events" => get(fit_fields, "n_steady_state_replace_events", NaN),
        "n_steady_state_additive_events" => get(fit_fields, "n_steady_state_additive_events", NaN),
        "n_steady_state_with_ii" => get(fit_fields, "n_steady_state_with_ii", NaN),
        "n_steady_state_infusion_events" => get(fit_fields, "n_steady_state_infusion_events", NaN),
        "n_steady_state_modeled_rate_events" => get(fit_fields, "n_steady_state_modeled_rate_events", NaN),
        "n_steady_state_iterative_eligible" => get(fit_fields, "n_steady_state_iterative_eligible", NaN),
        "n_steady_state_finite_backfill_only" => get(fit_fields, "n_steady_state_finite_backfill_only", NaN),
        "n_steady_state_unresolved" => get(fit_fields, "n_steady_state_unresolved", NaN),
        "ss_backfill_max" => get(fit_fields, "ss_backfill_max", NaN),
        "has_lag_time" => get(fit_fields, "has_lag_time", 0),
        "has_lag_parameter" => get(fit_fields, "has_lag_parameter", 0),
        "n_lagged_dose_events" => get(fit_fields, "n_lagged_dose_events", NaN),
        "n_lag_time_events" => get(fit_fields, "n_lag_time_events", NaN),
        "n_lag_time_unresolved" => get(fit_fields, "n_lag_time_unresolved", NaN),
        "lag_time_max" => get(fit_fields, "lag_time_max", NaN),
        "n_censored" => get(fit_fields, "n_censored", NaN),
        "n_censored_left" => get(fit_fields, "n_censored_left", NaN),
        "n_censored_right" => get(fit_fields, "n_censored_right", NaN),
        "n_censored_interval" => get(fit_fields, "n_censored_interval", NaN),
        "n_dose_events_per_subject" =>
            isfinite(n_dose_events) && isfinite(n_subjects) && n_subjects > 0.0 ? n_dose_events / n_subjects : NaN,
        "subjects_per_dose" =>
            isfinite(n_dose_events) && n_dose_events > 0.0 && isfinite(n_subjects) ? n_subjects / n_dose_events : NaN,
        "parameter_jitter_sd" => 0.0,
        "observation_jitter_sd_h" => 0.0,
        "residual_cv" => fit_fields["sigma_prop"],
        "residual_additive" => fit_fields["sigma_add"],
        "population_iiv_sd" => isempty(omega_active) ? NaN : median(sqrt.(max.(omega_active, 0.0))),
        "include_iiv" => Int(any(iiv_mask)),
        "iov_enabled" => Int(get(fit_fields, "iov_enabled", false)),
        "iov_available" => Int(get(fit_fields, "n_iov_active", 0) > 0),
        "n_iov_active" => get(fit_fields, "n_iov_active", 0),
        "iov_npar" => get(fit_fields, "iov_npar", 0),
        "iov_size" => get(fit_fields, "iov_npar", 0),
        "iov_diag_max" => get(fit_fields, "iov_diag_max", NaN),
        "iov_cv_median_pct" => get(fit_fields, "iov_cv_median_pct", NaN),
        "iov_cv_max_pct" => get(fit_fields, "iov_cv_max_pct", NaN),
        "iov_matrix_min_eigen" => get(fit_fields, "iov_min_eigen", NaN),
        "iov_condition" => get(fit_fields, "iov_condition", NaN),
        "iov_matrix_max_abs_corr" => get(fit_fields, "iov_max_abs_corr", NaN),
        "n_occasions" => get(fit_fields, "n_occasions", NaN),
        "vpc_coverage" => get(vpc_summary, "vpc_coverage_90", NaN),
        "pcvpc_coverage" => get(pcvpc_summary, "pcvpc_coverage_90", NaN),
        "parameter_recovery_error" => NaN,
        "delta_bic_vs_best" => 0.0,
    )
    for (k, v) in residual_summary
        out[k] = v
    end
    for (k, v) in curve_summary
        out[k] = v
    end
    for (k, v) in vpc_summary
        out[k] = v
    end
    for (k, v) in pcvpc_summary
        out[k] = v
    end
    multidose_proxy =
        isfinite(n_dose_events) && isfinite(n_subjects) && n_subjects > 0.0 && n_dose_events > n_subjects ? 1.0 : 0.0
    single_dose_proxy =
        isfinite(n_dose_events) && isfinite(n_subjects) && n_subjects > 0.0 && n_dose_events <= n_subjects ? 1.0 : 0.0
    out["design_multidose_proxy"] = multidose_proxy
    out["design_single_dose_proxy"] = single_dose_proxy
    out["design_multilevel_dose_proxy"] = get(out, "design_multilevel_dose_proxy", 0.0)
    out["n_observations_log1p"] = log1p(Float64(fit_fields["n_observations"]))
    out["n_dose_rows_log1p"] = isfinite(n_dose_events) ? log1p(n_dose_events) : NaN
    out["n_obs_per_dose_event_proxy"] =
        isfinite(n_dose_events) && n_dose_events > 0.0 ? Float64(fit_fields["n_observations"]) / n_dose_events : NaN
    out["dose_levels_count_proxy"] = get(out, "dose_levels_count_proxy", 1.0)
    out["subjects_per_dose_log1p"] =
        isfinite(n_dose_events) && n_dose_events > 0.0 && isfinite(n_subjects) ? log1p(n_subjects / n_dose_events) : NaN
    sparse_flag = Float64(get(out, "design_sparse_proxy", get(out, "sparse_design_proxy", NaN)))
    out["residual_cv_x_sparse"] =
        isfinite(fit_fields["sigma_prop"]) && isfinite(sparse_flag) ? fit_fields["sigma_prop"] * sparse_flag : NaN
    absorption_informative = Float64(get(out, "design_absorption_informative_proxy", NaN))
    absorption_poor = isfinite(absorption_informative) ? 1.0 - absorption_informative : NaN
    terminal_window = Float64(get(out, "has_terminal_window_proxy", NaN))
    interaction_flags = Dict(
        "absorption_informative" => absorption_informative,
        "absorption_poor" => absorption_poor,
        "sparse_design" => sparse_flag,
        "multidose_design" => multidose_proxy,
        "terminal_window" => terminal_window,
    )
    for metric in ("cwres_time_slope", "cwres_pred_slope", "cwres_abs_mean", "cwres_sd",
                   "cwres_mean", "BIC", "AIC", "objective", "logLik", "rse_max_pct",
                   "rse_median_pct", "omega_cv_max_pct", "omega_diag_max")
        val = Float64(get(out, metric, NaN))
        for (suffix, flag) in interaction_flags
            out["$(metric)_x_$(suffix)"] = isfinite(val) && isfinite(flag) ? val * flag : NaN
        end
    end
    out["iwres_within2"] = get(residual_summary, "iwres_frac_within_2", NaN)
    out["iwres_bias"] = get(residual_summary, "iwres_mean_bias", NaN)
    for (p, val) in zip(model.param_names, theta)
        out["theta_$p"] = val
    end
    for (idx, p) in pairs(model.param_names)
        val = omega[idx]
        out["iiv_$p"] = Int(iiv_mask[idx])
        out["omega_$p"] = val
        out["cv_$p"] = sqrt(max(val, 0.0)) * 100.0
    end
    for (p, se, rse) in zip(model.param_names, se_theta, rse_theta)
        out["se_$p"] = se
        out["rse_$p"] = rse
    end
    for (b, val, se, rse) in zip(beta_names, betas, se_beta, rse_beta)
        out["beta_$b"] = val
        out["se_$b"] = se
        out["rse_$b"] = rse
    end
    for (name, val, se, rse) in zip(omega_param_names, omega_param_values, se_omega, rse_omega)
        out[lowercase(name)] = val
        out["se_$name"] = se
        out["rse_$name"] = rse
    end
    for (name, val, se, rse) in zip(sigma_names, sigma_values, se_sigma, rse_sigma)
        out["se_$name"] = se
        out["rse_$name"] = rse
    end
    return out
end

function _add_iov_xgboost_features!(out::Dict{String,Any}, iov_param_names::Vector{String},
                                    iov_param_values::Vector{Float64},
                                    se_iov::Vector{Float64}, rse_iov::Vector{Float64})
    diag_vals = Float64[]
    for (name, val) in zip(iov_param_names, iov_param_values)
        if !occursin("__", name) && isfinite(val)
            push!(diag_vals, val)
        end
    end
    vals = _finite_values(iov_param_values)
    cv = sqrt.(max.(diag_vals, 0.0)) .* 100.0
    rse_vals = _finite_values(rse_iov)
    out["iov_available"] = Int(!isempty(iov_param_values))
    out["iov_size"] = length(iov_param_values)
    out["iov_diag_max"] = isempty(diag_vals) ? NaN : maximum(diag_vals)
    out["iov_cv_median_pct"] = isempty(cv) ? NaN : median(cv)
    out["iov_cv_max_pct"] = isempty(cv) ? NaN : maximum(cv)
    out["n_iov_cv_gt100"] = count(>(100.0), cv)
    out["n_iov_cv_gt150"] = count(>(150.0), cv)
    out["n_iov_cv_gt200"] = count(>(200.0), cv)
    out["iov_rse_max_pct"] = isempty(rse_vals) ? NaN : maximum(rse_vals)
    for (name, val, se, rse) in zip(iov_param_names, iov_param_values, se_iov, rse_iov)
        out[lowercase(name)] = val
        out[name] = val
        if startswith(name, "IOV_")
            out["iov_$(name[5:end])"] = val
        end
        out["se_$name"] = se
        out["rse_$name"] = rse
    end
    return out
end

function _add_shrinkage_xgboost_features!(out::Dict{String,Any},
                                          posthoc_diagnostics::Dict{String,Any})
    shrink = get(posthoc_diagnostics, "eta_shrinkage", Dict{String,Any}())
    vals = Float64[]
    if shrink isa AbstractDict
        for (name, raw) in shrink
            val = try
                Float64(raw)
            catch
                NaN
            end
            out["eta_shrinkage_$(name)"] = val
            out["eta_shrinkage_pct_$(name)"] = isfinite(val) ? 100.0 * val : NaN
            isfinite(val) && push!(vals, val)
        end
    end
    out["eta_shrinkage_available"] = Int(!isempty(vals))
    out["n_eta_shrinkage_available"] = length(vals)
    out["eta_shrinkage_mean"] = _maybe_mean(vals)
    out["eta_shrinkage_median"] = _maybe_median(vals)
    out["eta_shrinkage_min"] = isempty(vals) ? NaN : minimum(vals)
    out["eta_shrinkage_max"] = isempty(vals) ? NaN : maximum(vals)
    out["eta_shrinkage_abs_max"] = isempty(vals) ? NaN : maximum(abs.(vals))
    out["eta_shrinkage_median_pct"] = isempty(vals) ? NaN : 100.0 * median(vals)
    out["eta_shrinkage_max_pct"] = isempty(vals) ? NaN : 100.0 * maximum(vals)
    out["n_eta_shrinkage_gt30"] = count(>(0.30), vals)
    out["n_eta_shrinkage_gt50"] = count(>(0.50), vals)
    frac_under_30 = get(posthoc_diagnostics, "frac_shrinkage_under_30", NaN)
    out["frac_shrinkage_under_30"] = frac_under_30
    out["frac_eta_shrinkage_under_30"] = frac_under_30
    return out
end

function _estimate_residual_error(subjects, model, raw, betas, covariate_effects, cov_idx,
                                  eta_mean, dt_max, residual_error;
                                  courant::Union{Nothing,Tuple{Float64,Float64}}=nothing)
    residuals = Float64[]
    pred = Float64[]
    for (i, subj) in enumerate(subjects)
        eta_i = collect(@view eta_mean[i, :])
        yhat = _predict_subject_raw_cov(model, raw, betas, covariate_effects, cov_idx,
                                        eta_i, subj; dt_max=dt_max)
        if all(isfinite, yhat)
            for (j, obs) in enumerate(subj.observations)
                obs.censored && continue
                push!(residuals, obs.dv - yhat[j])
                push!(pred, yhat[j])
            end
        end
    end
    length(residuals) < 3 && return 0.0, 0.3
    ap = max.(abs.(pred), SMALL)
    sd_abs = max(std(residuals), 1e-6)
    sd_rel = max(std(residuals ./ ap), 1e-6)

    function nll(x)
        sa = residual_error === :proportional ? 1e-8 : exp(x[1])
        sp = residual_error === :additive ? 1e-8 : exp(x[2])
        var = sa^2 .+ (sp^2) .* ap .^ 2
        val = 0.5 * sum(log.(var) .+ (residuals .^ 2) ./ var)
        isfinite(val) ? val : 1e30
    end

    # LE DÉPART DE L'OPTIMISATION EST LE σ COURANT quand l'appelant le fournit — c'est ce que fait
    # saemix (`optim(par = varList$pres, fn = ssq, …)`, `R/main_mstep.R:124`). Sans lui, chaque pas
    # M repart des résidus et le σ courant n'a AUCUN poids : c'est ainsi qu'un σ déclaré à 0,9
    # tombait à 2e-8 en deux itérations (mesure du 2026-10-05, job 1246517).
    x0 = if courant === nothing
        [log(sd_abs), log(sd_rel)]
    else
        ca, cp = courant
        [log(max(ca, 1e-8)), log(max(cp, 1e-8))]
    end
    xh, fh = _coordinate_optimize(nll, x0; maxiter=120, step0=0.35)
    isfinite(fh) || (xh = x0)
    sigma_add = residual_error === :proportional ? 0.0 : exp(xh[1])
    sigma_prop = residual_error === :additive ? 0.0 : exp(xh[2])
    return clamp(sigma_add, 0.0, 10.0), clamp(sigma_prop, 0.0, 2.0)
end

"""
    _recenter_first_second!(S1, S2, F)

Recentre les statistiques suffisantes d'ordre 1 et 2 sur leur valeur AJUSTÉE, ligne par ligne :
`E[(x−f)(x−f)'] = E[xx'] − f·x' − x·f' + f·f'`.

`F[i, p]` est la valeur absorbée par les effets fixes pour la ligne `i` et le paramètre `p`. La
version précédente prenait un VECTEUR `c` — une constante par paramètre — ce qui suffisait quand le
pas M ne posait qu'une moyenne. Avec les covariables, ce qui est absorbé dépend de la ligne, et une
constante recentrerait le nuage ailleurs qu'à l'endroit où la régression l'a posé : Ω serait alors
calculée sur des résidus qui ne sont pas ceux du modèle. Avec `F[i, :] ≡ c` on retombe sur la
formule précédente, ligne pour ligne.
"""
function _recenter_first_second!(S1::Matrix{Float64}, S2::Array{Float64,3},
                                 F::Matrix{Float64})
    isempty(S1) && return nothing
    size(F) == size(S1) || error("_recenter_first_second! : F $(size(F)) ≠ S1 $(size(S1))")
    np = size(S1, 2)
    @inbounds for i in 1:size(S1, 1)
        old_s1 = copy(@view S1[i, :])
        f = @view F[i, :]
        for p in 1:np, q in 1:np
            S2[i, p, q] += f[p] * f[q] - f[p] * old_s1[q] - old_s1[p] * f[q]
        end
        for p in 1:np
            S1[i, p] -= f[p]
        end
    end
    return nothing
end

"""
    _mstep_effets_fixes_iov!(raw, betas, S1e, S1k, Z_occ, cols, slice_patient, pat_occ,
                             iiv_mask, iov_mask, effects, param_names; omega, iov)

Le pas M canonique des effets fixes POUR LE CHEMIN IOV — ce que `_mstep_effets_fixes!` est au
chemin sans IOV. Mêmes raisons, même algèbre, une variance différente.

CE QU'IL Y AVAIT. `raw .+= c_eta .+ c_iov`, soit la moyenne des η par patient plus la moyenne des κ
par occasion, et **les β laissés entiers à `_coordinate_optimize`**. C'est exactement la déviation
du canon que le chemin sans IOV portait et qui laissait les β à mi-chemin de zéro : sur la réplique
Woillard, β_HT est passé de −0,577 à −1,42 (publié : −1,425) le jour où la forme close a été posée.
Aucun chiffre IOV n'était donc comparable à un chiffre non-IOV, puisque les deux chemins
n'estimaient pas les β de la même façon.

CE QUI CHANGE PAR RAPPORT AU CHEMIN SANS IOV, et ce n'est pas un détail de forme : le régresseur
peut varier DANS un patient. `_occasion_slices` fusionne `occasion_covariates` dans les covariables
de chaque tranche, et le chargeur CSV remplit `occasion_covariates` pour CHAQUE covariable et CHAQUE
occasion (médiane des lignes de l'occasion) — `test/runtests.jl` l'épingle avec un HCT à 30 puis 50.
Un dessin au niveau PATIENT serait donc faux sur le jeu même qui motive l'IOV. Le dessin est bâti
sur `slice_subjects`, par occasion.

LA VARIANCE, et pourquoi elle ne s'annule pas ici. Sans IOV, le résidu est η_i et la pondération par
Ω⁻¹ se simplifie en une régression par paramètre (Ω diagonale) — le poids est un scalaire et il
sort. Avec IOV, le résidu de l'occasion (i,k) est `η_ip + κ_ikp` : des occasions du même patient
partagent η, donc la matrice de covariance par patient est `Γ_pp·I + Ω_pp·J` — une symétrie
composée, PAS un multiple de l'identité. Son inverse est exact et fermé :

    (Γ·I_n + Ω·J_n)⁻¹ = (1/Γ)·(I_n − a·J_n),   a = Ω / (Γ + n·Ω)

Le facteur 1/Γ est global et sort des équations normales ; il reste `M = Σᵢ (Xᵢ'Xᵢ − a·uᵢuᵢ')` et
`v = Σᵢ (Xᵢ'rᵢ − a·uᵢ·(1'rᵢ))` avec `uᵢ = Xᵢ'1`. C'est la MLE des effets fixes du modèle mixte
linéaire sur les résidus, donc la même règle canonique que le chemin sans IOV — les moindres carrés
généralisés des statistiques suffisantes pondérés par l'inverse de leur variance.

LE PARTAGE DE CE QUI EST ABSORBÉ. La valeur ajustée `f_ikp` est répartie en une part PATIENT (sa
moyenne sur les occasions du patient) et une part OCCASION (le reste). Ce partage conserve
`η_i + κ_ik = r − f` exactement et laisse κ centré DANS chaque patient, ce qui est la définition de
l'IOV ; sans lui, une partie de l'effet de covariable se retrouverait dans Γ.

⚠️ UN CAS EST REFUSÉ, PAS APPROXIMÉ. Pour un paramètre à IIV mais SANS IOV, le résidu `η_ip` ne
varie pas d'une occasion à l'autre : la forme close ne peut pas voir la variation INTRA-patient du
régresseur, et l'absorber en silence serait un réglage qui tombe dans le vide. Le dessin est alors
pris au niveau patient, et si un régresseur varie réellement dans un patient la fonction LÈVE, en
nommant la covariable et le paramètre. Le chemin sans IOV n'a pas ce cas : il n'a qu'une ligne par
patient.

`orphelins` = les effets posés sur un paramètre SANS IIV, rendus et confiés au pas numérique —
la partition de `saemix` (`ind.fix11` en forme close, `ind.fix10` par `optim`).

Rend `(f_pat, f_occ, orphelins)`.
"""
function _mstep_effets_fixes_iov!(raw::Vector{Float64}, betas::Vector{Float64},
                                  S1e::Matrix{Float64}, S1k::Matrix{Float64},
                                  Z_occ::Matrix{Float64}, cols::Vector{Vector{Int}},
                                  slice_patient::Vector{Int}, pat_occ::Vector{Vector{Int}},
                                  iiv_mask::Vector{Bool}, iov_mask::Vector{Bool},
                                  effects::Vector{CovariateEffect},
                                  param_names::Vector{String};
                                  omega::Union{Nothing,AbstractMatrix{Float64}}=nothing,
                                  iov::Union{Nothing,AbstractMatrix{Float64}}=nothing)
    n_pat, np = size(S1e)
    n_occ = size(S1k, 1)
    f_pat = zeros(n_pat, np)
    f_occ = zeros(n_occ, np)

    orphelins = Int[]
    for p in 1:np
        iiv_mask[p] && continue
        append!(orphelins, cols[p])
    end
    sort!(orphelins)

    for p in 1:np
        iiv_mask[p] || continue
        ks = cols[p]
        ck = iov_mask[p] ? mean(@view S1k[:, p]) : 0.0
        g2 = iov === nothing ? 0.0 : max(iov[p, p], 0.0)
        w2 = omega === nothing ? 0.0 : max(omega[p, p], 0.0)

        if isempty(ks)
            # LA SOLUTION EXACTE DU SYSTÈME À UNE COLONNE, et le même flottant qu'avant : sans
            # covariable sur ce paramètre, `c_eta[p] + c_iov[p]`, bit pour bit. C'est ce qui rend le
            # contrôle apparié concluant — « aucun ajustement sans covariable n'a bougé ».
            ce = mean(@view S1e[:, p])
            raw[p] += ce + ck
            @inbounds for i in 1:n_pat; f_pat[i, p] = ce; end
            @inbounds for k in 1:n_occ; f_occ[k, p] = ck; end
            continue
        end

        # ⚠️ CE QUI EST REFUSÉ, ET NON APPROXIMÉ : une Ω ou une Γ PLEINE sous covariables.
        # Le chemin sans IOV résout le système JOINT pondéré par Ω⁻¹ quand Ω est pleine (c'est le
        # diff contre `saemix::mstep`, et `test/pas_m_gls_pleine.jl` l'épingle). Ici la résolution
        # est PAR PARAMÈTRE : exacte quand Ω et Γ sont DIAGONALES — le défaut du moteur et le cas de
        # tous les ajustements réels — et fausse si elles sont pleines, puisque c'est précisément là
        # que les paramètres se couplent. Le bloc joint existe en forme close
        # (`(I⊗Γ + J⊗Ω)⁻¹ = I⊗Γ⁻¹ − J⊗(Γ+nΩ)⁻¹ΩΓ⁻¹`) mais demande Γ inversible, donc une partition
        # supplémentaire pour les paramètres sans IOV. Tant qu'il n'est pas écrit ET mesuré, ce
        # chemin LÈVE : un résultat faux qui s'annonce juste coûte plus cher qu'un refus.
        for q in 1:np
            q == p && continue
            iiv_mask[q] || continue
            hors_o = omega === nothing ? 0.0 : abs(omega[p, q])
            hors_g = iov === nothing ? 0.0 : abs(iov[p, q])
            (hors_o > 0.0 || hors_g > 0.0) &&
                error("pas M IOV : une covariable agit sur « $(param_names[p]) » alors que " *
                      "$(hors_o > 0.0 ? "Ω" : "Γ") est PLEINE (terme hors-diagonale " *
                      "($(param_names[p]), $(param_names[q])) non nul). La forme close de ce " *
                      "chemin résout par paramètre, ce qui est exact pour une structure DIAGONALE " *
                      "seulement. Utiliser `omega_structure = :diagonal` et " *
                      "`iov_structure = :diagonal`, ou écrire le bloc joint.")
        end

        nc = 1 + length(ks)
        if iov_mask[p] && g2 > 0.0
            # ── GLS À SYMÉTRIE COMPOSÉE, exacte (voir le docstring) ──────────────────────
            M = zeros(nc, nc)
            v = zeros(nc)
            x = Vector{Float64}(undef, nc)
            u = Vector{Float64}(undef, nc)
            xr = Vector{Float64}(undef, nc)
            for occs in pat_occ
                isempty(occs) && continue
                ni = length(occs)
                a = w2 / (g2 + ni * w2)
                fill!(u, 0.0); fill!(xr, 0.0); sr = 0.0
                for k in occs
                    x[1] = 1.0
                    @inbounds for (j, kk) in enumerate(ks); x[j + 1] = Z_occ[k, kk]; end
                    r = S1e[slice_patient[k], p] + S1k[k, p]
                    @inbounds for c in 1:nc
                        u[c] += x[c]
                        xr[c] += x[c] * r
                        for d in 1:nc
                            M[c, d] += x[c] * x[d]
                        end
                    end
                    sr += r
                end
                @inbounds for c in 1:nc
                    v[c] += xr[c] - a * u[c] * sr
                    for d in 1:nc
                        M[c, d] -= a * u[c] * u[d]
                    end
                end
            end
            coef = pinv(M) * v
            raw[p] += coef[1]
            for (j, kk) in enumerate(ks)
                betas[kk] += coef[j + 1]
            end
            # Le partage patient / occasion de ce qui vient d'être absorbé.
            fo = zeros(n_occ)
            for k in 1:n_occ
                acc = coef[1]
                @inbounds for (j, kk) in enumerate(ks); acc += coef[j + 1] * Z_occ[k, kk]; end
                fo[k] = acc
            end
            for (i, occs) in enumerate(pat_occ)
                isempty(occs) && continue
                mi = mean(@view fo[occs])
                f_pat[i, p] = mi
                for k in occs; f_occ[k, p] = fo[k] - mi; end
            end
        else
            # ── NIVEAU PATIENT, et REFUS si un régresseur varie DANS un patient ──────────
            for kk in ks
                for occs in pat_occ
                    length(occs) <= 1 && continue
                    z0 = Z_occ[occs[1], kk]
                    for k in occs
                        if abs(Z_occ[k, kk] - z0) > 1e-12
                            error("pas M IOV : la covariable « $(effects[kk].covariate) » varie " *
                                  "entre les occasions d'un même patient, mais le paramètre " *
                                  "« $(param_names[p]) » n'a pas d'IOV. La forme close ne peut pas " *
                                  "voir cette variation intra-patient (le résidu η est constant sur " *
                                  "les occasions) et l'absorber en silence serait un réglage qui " *
                                  "tombe dans le vide. Poser une IOV sur $(param_names[p]), ou " *
                                  "agréger la covariable au niveau patient en amont.")
                        end
                    end
                end
            end
            A = ones(n_pat, nc)
            for (j, kk) in enumerate(ks), i in 1:n_pat
                occs = pat_occ[i]
                A[i, j + 1] = isempty(occs) ? 0.0 : Z_occ[occs[1], kk]
            end
            y = collect(@view S1e[:, p])
            coef = pinv(A' * A) * (A' * y)
            raw[p] += coef[1] + ck
            for (j, kk) in enumerate(ks)
                betas[kk] += coef[j + 1]
            end
            fp = A * coef
            @inbounds for i in 1:n_pat; f_pat[i, p] = fp[i]; end
            @inbounds for k in 1:n_occ; f_occ[k, p] = ck; end
        end
    end
    return f_pat, f_occ, orphelins
end

"""Refuse un ajustement IOV sur des occasions INDISTINCTES, à l'entrée du moteur.

LE CRITÈRE EST ÉTROIT, ET SA PORTÉE EST MESURÉE. Il refuse une collision sur le couple
`(temps, occasion)` pour les doses, ou `(temps, cmt, occasion)` pour les observations. Rien d'autre :
une horloge PARTAGÉE entre occasions n'est pas un défaut dès que les occasions sont ÉTIQUETÉES,
parce que le découpage se fait par étiquette et jamais par temps. Le cas « sans étiquette » est inclus
sans clause supplémentaire — les occasions valent alors toutes 1 et deux doses au même instant
collisionnent sur `(t, 1)`.

⚠️ CE CRITÈRE EST LE SECOND. Le premier, écrit la veille, refusait « plusieurs doses au même instant
ET des temps d'observation répétés » — la règle de la garde M0. Mesuré AVANT son commit : il refusait
**31 des 73 patients de `woillard_ferx.csv`**, le jeu de la RÉFÉRENCE sur lequel l'identité T4 se
compare à son −2LL publié, et il faisait échouer la suite du noyau sur sa PROPRE fixture IOV. La
raison est structurelle : la garde M0 protège un lecteur — le `Subject` du pilier — qui n'a pas de
liste d'événements et ne PEUT porter aucune occasion ; le chemin IOV passe par le lecteur du noyau,
qui les porte toutes. Une garde juste chez l'un est absurde chez l'autre, et je l'ai retirée.

PORTÉE MESURÉE SUR CINQ TABLES, attendu écrit avant la mesure : AADAPT empilée 0 coupable, AADAPT
convertie 0, `woillard_ferx.csv` 0, pccp converti 0, et la MÊME table AADAPT dont on efface la
colonne d'occasion : **33 coupables sur 34 sujets**. C'est ce dernier cas qui donne à la garde une
portée réelle — le danger qu'elle couvre est une sonde qui passe à `engine_fit` une table dont les
occasions ne sont pas étiquetées, et c'est exactement ce que ma sonde de coût a fait."""
function _garde_occasions_indistinctes(subjects::Vector{SubjectData})
    coupables = String[]
    for s in subjects
        c = Dict{Tuple{Float64,Int},Int}()
        for e in s.events; k = (e.time, e.occasion); c[k] = get(c, k, 0) + 1; end
        co = Dict{Tuple{Float64,Int,Int},Int}()
        for o in s.observations
            k = (o.time, o.cmt, o.occasion); co[k] = get(co, k, 0) + 1
        end
        if (!isempty(c) && maximum(values(c)) > 1) || (!isempty(co) && maximum(values(co)) > 1)
            push!(coupables, String(s.id))
        end
    end
    isempty(coupables) && return nothing
    error("OCCASIONS INDISTINCTES À L'ENTRÉE DE L'AJUSTEMENT IOV : $(length(coupables)) sujet(s) " *
          "portent deux doses au même instant DANS LA MÊME occasion, ou deux observations au même " *
          "instant dans le même compartiment ET la même occasion " *
          "($(join(first(sort(coupables), 5), ", "))…). Rien ne les sépare, donc un κ par " *
          "occasion n'a pas de support. CAUSE LA PLUS FRÉQUENTE : une colonne d'occasion absente " *
          "ou non reconnue — le lecteur n'accepte que OCC, OCCASION, OCCID ou VISIT. Une horloge " *
          "partagée entre occasions, elle, n'est PAS un défaut : les étiquettes suffisent à les " *
          "distinguer, et c'est l'écriture de `woillard_ferx.csv`.")
end

function _fit_saem_iov(model::NLMEModel, subjects::Vector{SubjectData};
                       init::Union{Nothing,Dict{String,Float64}}=nothing,
                       iiv_mask::Union{Nothing,Vector{Bool}}=nothing,
                       iov_mask::Union{Nothing,Vector{Bool}}=nothing,
                       covariate_effects::Vector{CovariateEffect}=CovariateEffect[],
                       options::SAEMOptions=SAEMOptions())
    options.residual_error in (:additive, :proportional, :combined) ||
        error("Unsupported residual error model: $(options.residual_error)")
    options.omega_structure in (:diagonal, :full) ||
        error("Unsupported omega structure: $(options.omega_structure)")
    options.iov_structure in (:diagonal, :full) ||
        error("Unsupported IOV structure: $(options.iov_structure)")
    rng = MersenneTwister(options.seed)
    np = length(model.param_names)
    iiv_mask_v = _resolve_iiv_mask(model, iiv_mask)
    iov_mask_v = _resolve_iov_mask(model, iov_mask)
    # Les compteurs de la superposition d'équilibre sont GLOBAUX : sans remise à zéro ici, un
    # second ajustement dans le même process publierait la somme des deux.
    reset_ss_compteurs!()
    any(iov_mask_v) || error("iov_mask must activate at least one parameter for IOV fitting")
    _garde_occasions_indistinctes(subjects)
    active_iiv = findall(iiv_mask_v)
    active_iov = findall(iov_mask_v)
    cov_idx = _covariate_indices(model, covariate_effects)
    _validate_covariates(subjects, covariate_effects)
    slice_subjects, slice_patient, slice_occasion, slice_source_id = _occasion_slices(subjects)
    isempty(slice_subjects) && error("No usable occasion slices for IOV fitting")

    # ── REFUS : UNE IOV SANS OCCASIONS N'EST PAS UNE IOV ─────────────────────────────────────
    # Mesuré le 2026-10-11 (job 1435993_4, 4 h 57 de calcul) : avec une occasion par sujet, κ est
    # inidentifiable et cette fonction rendait la réponse NON-IOV sous l'étiquette IOV — BIC
    # identique AU BIT à la ligne `iiv_baseline`, `delta_bic = 0.0`, `omega_k_max = NaN`, et l'état
    # écrivait `iov = false`. Rien ne plantait. Le bras annulé du 10-04 (17 h 51) portait le même
    # défaut.
    #
    # LA CAUSE, pour que le message serve : `woillard_2011.csv` est clé par PROFIL (186 `ID`, le
    # patient étant dans `ORIG_ID`, 73), et sa colonne d'occasion s'appelle `PERI` — que le chargeur
    # ne cherche pas (il lit `OCC`/`OCCASION`/`OCCID`/`VISIT`). M4 calculait bien le regroupement
    # 186 → 73 et le passait en `occ_pat`, mais `occ_pat` est accepté par la signature de
    # `engine_fit` et JETÉ : il n'existe nulle part dans ce noyau. Le regroupement doit donc venir
    # des DONNÉES, pas d'un argument que personne ne lit.
    if any(iov_mask_v)
        _n_occ_par_patient = Dict{Int,Int}()
        for pp in slice_patient
            _n_occ_par_patient[pp] = get(_n_occ_par_patient, pp, 0) + 1
        end
        _max_occ = isempty(_n_occ_par_patient) ? 0 : maximum(values(_n_occ_par_patient))
        _max_occ > 1 || error(
            "IOV demandée (κ sur " *
            join(model.param_names[findall(iov_mask_v)], ", ") *
            ") mais AUCUN sujet ne porte plus d'une occasion : " *
            "$(length(subjects)) sujets, $(length(slice_subjects)) tranches d'occasion. " *
            "κ est alors inidentifiable et un ajustement rendrait la reponse NON-IOV sous " *
            "l'etiquette IOV. Cause habituelle : le jeu est cle par PROFIL (un ID par " *
            "patient x occasion) et/ou sa colonne d'occasion ne s'appelle pas OCC/OCCASION/OCCID/" *
            "VISIT - le chargeur ne cherche que ces quatre noms. Remede : fournir un jeu ou ID est " *
            "le PATIENT et la colonne d'occasion porte l'un de ces noms. `occ_pat` ne sert a rien " *
            "ici : ce noyau ne le lit pas.")
    end
    nb = length(covariate_effects)
    beta_names = _beta_names(covariate_effects)
    raw = _auto_init(subjects, model)
    raw_lo, raw_hi = _raw_param_bounds(model)
    raw .= clamp.(raw, raw_lo, raw_hi)
    betas = zeros(nb)
    if init !== nothing
        for (i, p) in enumerate(model.param_names)
            haskey(init, p) && (raw[i] = _invlink(Float64(init[p]), model.links[i]))
        end
        for (k, b) in enumerate(beta_names)
            haskey(init, b) && (betas[k] = Float64(init[b]))
        end
    end

    n_pat = length(subjects)
    n_occ = length(slice_subjects)
    pat_occ = [findall(==(p), slice_patient) for p in 1:n_pat]
    # Le dessin est bâti sur les TRANCHES D'OCCASION, pas sur les patients : `_occasion_slices`
    # fusionne `occasion_covariates` dans chaque tranche, donc un régresseur peut varier dans un
    # patient. Voir `_mstep_effets_fixes_iov!`.
    Zcov_occ, cov_cols = _design_covariables(slice_subjects, covariate_effects, cov_idx, np)
    orphelins_iov = Int[]
    _mstep_closed_form_only_iov = 0
    eta_pat = zeros(n_pat, np)
    kappa = zeros(n_occ, np)
    S1e = zeros(n_pat, np)
    S2e = zeros(n_pat, np, np)
    S1k = zeros(n_occ, np)
    S2k = zeros(n_occ, np, np)
    for p in 1:n_pat, q in 1:np
        iiv_mask_v[q] && (S2e[p, q, q] = 0.04)
    end
    for i in 1:n_occ, q in 1:np
        iov_mask_v[q] && (S2k[i, q, q] = 0.02)
    end

    # Même porte que `fit_saem` : `OM2_<PARAM>` (variance), `IOV2_<PARAM>`, `SIGMA_ADD`,
    # `SIGMA_PROP` dans le `init` existant. Un init apparié doit l'être sur CE chemin aussi — c'est
    # celui que la réplique Woillard emprunte (IOV sur Ktr et CL), et un init posé seulement sur le
    # chemin sans IOV serait un demi-réglage de plus.
    omega = [iiv_mask_v[p] ? 0.04 : 0.0 for p in 1:np]
    iov = [iov_mask_v[p] ? 0.02 : 0.0 for p in 1:np]
    if init !== nothing
        for (i, pn) in enumerate(model.param_names)
            ko = "OM2_" * uppercase(pn); kk = "IOV2_" * uppercase(pn)
            if iiv_mask_v[i] && haskey(init, ko)
                v = Float64(init[ko])
                (isfinite(v) && v > 0) || error("init $ko = $v : variance finie et > 0 attendue")
                omega[i] = v
            end
            if iov_mask_v[i] && haskey(init, kk)
                v = Float64(init[kk])
                (isfinite(v) && v > 0) || error("init $kk = $v : variance finie et > 0 attendue")
                iov[i] = v
            end
        end
    end
    omega_matrix = Diagonal(omega) |> Matrix
    iov_matrix = Diagonal(iov) |> Matrix
    # Les statistiques suffisantes repartent du MÊME point que Ω et IOV : initialisées plus haut aux
    # constantes, elles sont réalignées ici quand un init les déplace. Les laisser à 0,04/0,02 avec
    # un Ω déclaré à 0,36 ferait partir le pas M d'une contradiction.
    for p in 1:n_pat, q in 1:np
        iiv_mask_v[q] && (S2e[p, q, q] = omega[q])
    end
    for i in 1:n_occ, q in 1:np
        iov_mask_v[q] && (S2k[i, q, q] = iov[q])
    end
    y_all = [o.dv for s in subjects for o in s.observations if !o.censored && o.dv > 0]
    sigma_add = isempty(y_all) ? 0.1 : max(0.05 * median(y_all), 1e-4)
    sigma_prop = 0.3
    if init !== nothing
        haskey(init, "SIGMA_ADD") && (sigma_add = Float64(init["SIGMA_ADD"]))
        haskey(init, "SIGMA_PROP") && (sigma_prop = Float64(init["SIGMA_PROP"]))
        (isfinite(sigma_add) && sigma_add >= 0) || error("init SIGMA_ADD = $sigma_add : fini et >= 0 attendu")
        (isfinite(sigma_prop) && sigma_prop >= 0) || error("init SIGMA_PROP = $sigma_prop : fini et >= 0 attendu")
    end
    prop_sd_e = [iiv_mask_v[p] ? 0.25 : 0.0 for p in 1:np]
    prop_sd_k = [iov_mask_v[p] ? 0.20 : 0.0 for p in 1:np]
    total_acc = 0
    total_prop = 0
    # ── LES TROIS RÉGIMES, COMPTÉS ICI MAIS **PAS CORRIGÉS**, ET C'EST DÉLIBÉRÉ ──────────────
    # Ce chemin porte les deux mêmes défauts que `fit_saem` portait — bornage qui RABAT après
    # acceptation, sentinelle finie que `isfinite` ne voit pas — sur SES DEUX balayages (κ puis
    # η_patient). `fit_saem` a été corrigé parce que sa neutralité était MESURÉE : 719 568
    # propositions, trois compteurs à zéro, deux jeux dont le jeu réel. ICI ELLE NE L'EST PAS :
    # aucun des sbatch de mesure ne passait `--iov`, donc cette fonction n'a jamais tourné sous
    # instrumentation. On compte d'abord ; on corrigera quand on saura ce que la correction coûte.
    # (Mesuré le 2026-10-17 : 0 état sur 546 du dépôt porte `iov = true`, donc AUCUN chiffre ne
    #  dépend de ce chemin aujourd'hui — ce qui rend l'attente sans conséquence.)
    # Les compteurs sont SÉPARÉS par balayage : κ et η n'ont ni le même a priori ni la même
    # échelle de proposition, et les confondre masquerait lequel des deux se comporte mal.
    n_bord_k = 0; n_sent_k = 0
    _n_controles_cache = 0     # L24 : occasions recalculées par le contrôle de l'invariant (un zéro sans dénominateur ne prouve rien)
    n_bord_e = 0; n_sent_e = 0
    window_acc = 0
    window_prop = 0
    trace = Dict{String,Any}[]
    raw_prev = copy(raw)
    sigma_prev = [sigma_add, sigma_prop]
    last_objective = Inf
    last_objective_rel_change = Inf
    last_raw_drift = Inf
    # Par paramètre aussi : le maximum dit QUE le SAEM bouge encore, pas QUEL θ bouge. Sur
    # warfarin KA oscillait 0,54–1,83 avec la graine quand CL et V étaient justes à 1 % — un
    # verdict d'estimabilité par paramètre a besoin de la dérive de chacun.
    last_raw_drift_by_param = fill(Inf, length(model.param_names))
    last_sigma_rel_change = Inf
    stable_steps = 0
    converged = false
    # ⚠️ UNE VARIABLE PROPRE, QUI N'EST JAMAIS ÉCRASÉE. `converged` sert deux usages à la fois : il
    # dit que la règle d'arrêt a tiré, PUIS il est remis à `false` par trois conditions de qualité
    # (marginale non finie, Michaelis-Menten non identifié, paramètre en butée). Son complément
    # mélange donc « allé au bout de son budget » avec ces trois échecs, et M2 filtrait sa sélection
    # de structure là-dessus — mesuré le 2026-10-11. On sépare : ce drapeau-ci ne dit QUE « la règle
    # a tiré », et les autres faits sont publiés à côté.
    stopped_by_rule = false
    completed_iterations = 0

    function slice_loglik(raw_pop, bt, pat_eta, occ_kappa, slice_idx)
        subj = slice_subjects[slice_idx]
        yhat = _predict_subject_raw_cov(model, raw_pop, bt, covariate_effects, cov_idx,
                                        pat_eta .+ occ_kappa, subj; dt_max=options.dt_max)
        any(!isfinite, yhat) && return -1e30
        var = _residual_var(yhat, sigma_add, sigma_prop, options.residual_error)
        return sum(_obs_loglik(obs, yhat[j], var[j]) for (j, obs) in enumerate(subj.observations))
    end

    # Le champ moyen par paramètre, collecté pendant le LISSAGE seulement : pendant le burn-in
    # γ = 1 et la récursion est CENSÉE dériver, donc y tester un point fixe n'aurait aucun sens.
    _mf_h = zeros(np)
    _mf_trace = [Float64[] for _ in 1:np]

    n_total = options.n_burnin + options.n_em
    # Horloge et drapeau du budget. Déclarés AVANT la boucle pour rester lisibles après elle : le
    # dépassement doit atteindre les diagnostics, sans quoi un ajustement tronqué serait rendu comme
    # un ajustement ordinaire — et son BIC comparé à celui d'un ajustement complet.
    _t_saem0 = time()
    _time_budget_hit = false
    _RATE_M2_BOLUS[] = 0
    _RATE_M1_BOLUS[] = 0
    # ── LE TRAVAIL D'ÉQUILIBRE DE LA BOUCLE EST PRÉLEVÉ ICI, OU IL EST PERDU ───────────────────
    # MESURÉ le 2026-10-25 (job 1701032, `f3_portee_ss_appels_2026-10-25.json`) : `ss_appels` tel
    # qu'il était publié NE VOYAIT PAS LE PAS E. Sur un MM × équilibre, faire varier `mh_per_iter`
    # de 1 à 24 — donc les propositions d'un facteur 12 puis 2 — le déplaçait de −12 % puis +6 %,
    # tandis qu'il suivait `marginal_newton_steps` à ~24 appels par pas. La cause, trouvée par le
    # couloir MetaPK et vérifiée ici : `reset_ss_compteurs!()` est appelé après la boucle et juste
    # avant la marginale, donc le pas E ÉMET bien ses appels — chemin partagé `_subject_logpost` →
    # `_predict_subject_raw_cov` → `predict_subject` — et ils sont EFFACÉS avant publication. Le
    # coût d'équilibre de la boucle est donc invisible dans CHAQUE ligne déjà produite : effacé,
    # pas absent. On le prélève par DIFFÉRENCE et non par une remise à zéro de plus — un `reset`
    # ici changerait ce que publient les lignes existantes, une différence ne change rien.
    _ss_av_boucle = ss_compteurs()
    for it in 1:n_total
        # ⚠️ LA BORNE EST TESTÉE EN TÊTE D'ITÉRATION, ET AUSSI À LA MAILLE DU SUJET plus bas. Un
        # test entre itérations seulement ne borne rien quand UNE itération tardive coûte plus de
        # deux minutes à elle seule — mesuré sur la tobramycine (97 sujets, `1cmt_lag_mm`) : le SAEM
        # s'est arrêté à 145 s pour un budget de 60 s, en six itérations. Il ratifie alors après
        # coup au lieu de borner.
        #
        # ⚠️ ET LA RÉSERVE DE `_LOOP_SHARE_OF_BUDGET` MANQUAIT ICI (corrigé 2026-10-11). Ce chemin
        # donnait à la boucle le budget ENTIER, alors que `fit_saem` ne lui en donne que 80 % et
        # garde 20 % pour l'après-boucle — la marginale de Laplace, la FIM, la VPC. Le commentaire
        # de `fit_saem` dit pourquoi : sans la réserve, un ajustement ABOUTI perdait son BIC
        # (`test/fit_time_budget.jl`). ⚠️ CE MOTIF EST PÉRIMÉ ET MÊME INVERSÉ DEPUIS L22 — voir le
        # commentaire de `fit_saem`, qui porte la chaîne mesurée : le `break` pose
        # `_time_budget_hit`, et `objective` vaut alors `Inf` (ligne 8220 pour CE chemin). La
        # réserve ne protège plus un BIC, elle avance de 20 % le verdict « non évalué ». La raison
        # de la SYMÉTRIE entre les deux chemins, elle, tient toujours. La même protection était
        # absente du chemin IOV, **où
        # l'après-boucle coûte PLUS CHER** : sa marginale intègre η ET κ par patient, jusqu'à
        # n_η + J·n_κ dimensions (huit pour un patient à cinq occasions, cf. `_marginal_objective_iov`).
        # Un budget posé sur ce chemin aurait donc été consommé en entier par la boucle, et le
        # résultat serait mort pendant son post-traitement — exactement le défaut que la réserve
        # avait fermé de l'autre côté. C'est le même motif que les quatre arguments « acceptés et
        # jetés » du jour : une protection posée sur un chemin et pas sur son jumeau.
        if options.max_seconds > 0 && !_mode_deterministe() &&
           (time() - _t_saem0) > _LOOP_SHARE_OF_BUDGET * options.max_seconds
            _time_budget_hit = true
            break
        end
        completed_iterations = it
        gamma = it <= options.n_burnin ? 1.0 : Float64(it - options.n_burnin)^(-options.gamma_exponent)
        # ── L24 — LA LOG-VRAISEMBLANCE COURANTE DE CHAQUE OCCASION, EN CACHE (O, 31/10) ─────────────────
        # Les deux balayages recalculaient `slice_loglik` de l'état COURANT à CHAQUE proposition (κ : deux
        # évaluations par proposition ; η : deux par occasion du patient), alors que θ, β et σ sont FIXES
        # pendant le pas E et que l'état ne change qu'à une acceptation — le chemin sans IOV réutilise cette
        # valeur depuis le 25/10. Le cache est reconstruit à chaque itération (le pas M a changé θ, β, σ) et
        # mis à jour à chaque acceptation, à la valeur ACCEPTÉE (rognée à ±5 : recalculée si le rognage l'a
        # changée). Mêmes valeurs, sommées dans le même ordre, mêmes tirages : identique AU BIT.
        # ⚠️ Les tests `kappa_new == cand` / `eta_new == cand` rendent FAUX si un vecteur porte un NaN : le repli
        # est alors un RECALCUL, donc du bon côté. Ne pas les « optimiser » en réutilisant la valeur du candidat.
        # Le masque est appliqué au candidat AVANT son évaluation : seul le rognage à ±5 peut faire différer la
        # valeur acceptée (0 proposition hors boîte sur les deux témoins du 31/10 : branche non exercée).
        _ll_occ = [slice_loglik(raw, betas, collect(@view eta_pat[slice_patient[i], :]),
                                collect(@view kappa[i, :]), i) for i in 1:n_occ]
        for _ in 1:options.mh_per_iter
            for i in 1:n_occ
                old = view(kappa, i, :)
                cand = collect(old) .+ prop_sd_k .* randn(rng, np)
                for p in 1:np
                    iov_mask_v[p] || (cand[p] = 0.0)
                end
                pidx = slice_patient[i]
                eta_i = collect(@view eta_pat[pidx, :])
                lo = _ll_occ[i] + _random_effect_logprior(old, iov_matrix, iov_mask_v)
                _ll_cand = slice_loglik(raw, betas, eta_i, cand, i)
                ln = _ll_cand + _random_effect_logprior(cand, iov_matrix, iov_mask_v)
                total_prop += 1
                window_prop += 1
                # Compteurs SEULS : aucun changement de comportement sur ce chemin (voir en tête
                # de fonction). `n_sent_k` compte le régime d'acceptation systématique, celui où
                # l'ancien ET le candidat sont à la sentinelle et `ln - lo` vaut 0.
                any(j -> abs(cand[j]) > _ETA_BORNE, 1:np) && (n_bord_k += 1)
                (lo <= _EM_SENTINELLE && ln <= _EM_SENTINELLE) && (n_sent_k += 1)
                if isfinite(ln) && isfinite(lo) && log(rand(rng)) < ln - lo
                    kappa_new = clamp.(cand, -5.0, 5.0)
                    for p in 1:np
                        iov_mask_v[p] || (kappa_new[p] = 0.0)
                    end
                    kappa[i, :] .= kappa_new
                    _ll_occ[i] = kappa_new == cand ? _ll_cand : slice_loglik(raw, betas, eta_i, kappa_new, i)
                    total_acc += 1
                    window_acc += 1
                end
            end
            for pidx in 1:n_pat
                old = view(eta_pat, pidx, :)
                cand = collect(old) .+ prop_sd_e .* randn(rng, np)
                for p in 1:np
                    iiv_mask_v[p] || (cand[p] = 0.0)
                end
                lo = _random_effect_logprior(old, omega_matrix, iiv_mask_v)
                ln = _random_effect_logprior(cand, omega_matrix, iiv_mask_v)
                _occs = pat_occ[pidx]
                _ll_c = Vector{Float64}(undef, length(_occs))
                for (j, i) in enumerate(_occs)
                    kap = collect(@view kappa[i, :])
                    lo += _ll_occ[i]
                    _ll_c[j] = slice_loglik(raw, betas, cand, kap, i)
                    ln += _ll_c[j]
                end
                total_prop += 1
                window_prop += 1
                # Compteurs seuls, même raison.
                any(j -> abs(cand[j]) > _ETA_BORNE, 1:np) && (n_bord_e += 1)
                (lo <= _EM_SENTINELLE && ln <= _EM_SENTINELLE) && (n_sent_e += 1)
                if isfinite(ln) && isfinite(lo) && log(rand(rng)) < ln - lo
                    eta_new = clamp.(cand, -5.0, 5.0)
                    for p in 1:np
                        iiv_mask_v[p] || (eta_new[p] = 0.0)
                    end
                    eta_pat[pidx, :] .= eta_new
                    for (j, i) in enumerate(_occs)
                        _ll_occ[i] = eta_new == cand ? _ll_c[j] :
                                     slice_loglik(raw, betas, eta_new, collect(@view kappa[i, :]), i)
                    end
                    total_acc += 1
                    window_acc += 1
                end
            end
        end
        # ── L24 — L'INVARIANT DU CACHE EST VÉRIFIÉ, PAS SEULEMENT TENU (B, relecture du 31/10) ──────────────
        # `_ll_occ[i]` doit valoir `slice_loglik` à l'η COURANT du patient et au κ COURANT de l'occasion. Trois
        # sites le tiennent à la main ; un quatrième, ou une retouche d'un balayage, le casserait EN SILENCE, et la
        # conséquence serait un ajustement FAUX qui converge quand même. En mode reproductible, à la première
        # itération puis toutes les 50, on recalcule chaque occasion et on exige l'égalité AU BIT (`isequal`). Coût
        # nul en mode coût ; n_occ évaluations par contrôle sinon.
        if _mode_deterministe() && (it == 1 || it % 50 == 0)
            for i in 1:n_occ
                v = slice_loglik(raw, betas, collect(@view eta_pat[slice_patient[i], :]), collect(@view kappa[i, :]), i)
                isequal(v, _ll_occ[i]) ||
                    error("L24 : cache IOV INCOHÉRENT à l'itération $it, occasion $i : recalcul $v, cache $(_ll_occ[i])")
                _n_controles_cache += 1
            end
        end
        if options.proposal_adapt_every > 0 && it <= options.n_burnin &&
           it % options.proposal_adapt_every == 0 && window_prop > 0
            win_accept = window_acc / window_prop
            if win_accept < 0.15
                prop_sd_e .*= 0.70
                prop_sd_k .*= 0.70
            elseif win_accept > 0.45
                prop_sd_e .*= 1.20
                prop_sd_k .*= 1.20
            end
            prop_sd_e .= clamp.(prop_sd_e, 0.02, 1.25)
            prop_sd_k .= clamp.(prop_sd_k, 0.02, 1.25)
            for p in 1:np
                iiv_mask_v[p] || (prop_sd_e[p] = 0.0)
                iov_mask_v[p] || (prop_sd_k[p] = 0.0)
            end
            window_acc = 0
            window_prop = 0
        end

        for i in 1:n_pat
            for p in 1:np
                S1e[i, p] += gamma * (eta_pat[i, p] - S1e[i, p])
            end
            for p in 1:np, q in 1:np
                S2e[i, p, q] += gamma * (eta_pat[i, p] * eta_pat[i, q] - S2e[i, p, q])
            end
        end
        for i in 1:n_occ
            for p in 1:np
                S1k[i, p] += gamma * (kappa[i, p] - S1k[i, p])
            end
            for p in 1:np, q in 1:np
                S2k[i, p, q] += gamma * (kappa[i, p] * kappa[i, q] - S2k[i, p, q])
            end
        end
        # Régression des statistiques suffisantes sur `[1, covariables]`, par paramètre à IIV :
        # l'ordonnée rejoint `raw`, les pentes rejoignent `betas`. Remplace `raw .+= c_eta .+ c_iov`,
        # qui ne posait QUE des moyennes et laissait les β entiers au pas numérique — la déviation
        # du canon déjà fermée sur le chemin sans IOV. `omega_matrix`/`iov_matrix` sont celles de
        # l'itération PRÉCÉDENTE, comme dans `fit_saem` : la pondération par l'inverse de la
        # variance n'est pas décorative, et avec IOV elle ne se simplifie pas (symétrie composée).
        f_pat, f_occ, orphelins_iov =
            _mstep_effets_fixes_iov!(raw, betas, S1e, S1k, Zcov_occ, cov_cols,
                                     slice_patient, pat_occ, iiv_mask_v, iov_mask_v,
                                     covariate_effects, model.param_names;
                                     omega=omega_matrix, iov=iov_matrix)
        _recenter_first_second!(S1e, S2e, f_pat)
        _recenter_first_second!(S1k, S2k, f_occ)

        omega_hat = zeros(np, np)
        mu_eta = [mean(@view S1e[:, p]) for p in 1:np]
        for p in 1:np, q in 1:np
            omega_hat[p, q] = mean(@view S2e[:, p, q]) - mu_eta[p] * mu_eta[q]
        end
        if options.omega_structure === :full
            omega_matrix = zeros(np, np)
            if !isempty(active_iiv)
                omega_matrix[active_iiv, active_iiv] =
                    _project_spd(omega_hat[active_iiv, active_iiv])
            end
        else
            omega = [iiv_mask_v[p] ? max(omega_hat[p, p], 1e-5) : 0.0 for p in 1:np]
            omega_matrix = Diagonal(omega) |> Matrix
        end
        omega = diag(omega_matrix)
        mu_iov = [mean(@view S1k[:, p]) for p in 1:np]
        iov_hat = zeros(np, np)
        for p in 1:np, q in 1:np
            iov_hat[p, q] = mean(@view S2k[:, p, q]) - mu_iov[p] * mu_iov[q]
        end
        if options.iov_structure === :full
            iov_matrix = zeros(np, np)
            if !isempty(active_iov)
                iov_matrix[active_iov, active_iov] =
                    _project_spd(iov_hat[active_iov, active_iov])
            end
        else
            iov = [iov_mask_v[p] ? max(iov_hat[p, p], 1e-5) : 0.0 for p in 1:np]
            iov_matrix = Diagonal(iov) |> Matrix
        end
        iov = diag(iov_matrix)

        if it % options.mstep_every == 0
            eta_total = zeros(n_occ, np)
            for i in 1:n_occ
                eta_total[i, :] .= @view(S1e[slice_patient[i], :]) .+ @view(S1k[i, :])
            end
            # ── CE QUI RESTE AU PAS NUMÉRIQUE, ET POURQUOI SI PEU ───────────────────────
            # La MÊME partition que `fit_saem`, pour la même raison : les paramètres à IIV et leurs
            # β viennent d'être posés en forme close ci-dessus. Les ré-optimiser axe par axe
            # reviendrait à défaire une solution analytique — c'est la déviation qui laissait les β
            # à mi-chemin de zéro. Ne restent que les paramètres SANS IIV, qu'un nuage d'effets
            # aléatoires ne renseigne pas, et les β posés sur eux (`orphelins_iov`). Les oublier
            # les laisserait à zéro en silence, le défaut même que ce correctif ferme.
            libres = [p for p in 1:np if !iiv_mask_v[p]]
            nl = length(libres)
            if isempty(libres) && isempty(orphelins_iov)
                # Un pas M qui ne fait rien doit se lire comme un choix, pas comme un oubli.
                _mstep_closed_form_only_iov += 1
            else
            function nll(x)
                rp = copy(raw)
                bt = copy(betas)
                for (j, pp) in enumerate(libres); rp[pp] = x[j]; end
                for (j, kk) in enumerate(orphelins_iov); bt[kk] = x[nl + j]; end
                _objective(slice_subjects, model, rp, bt, covariate_effects, cov_idx, eta_total,
                           omega, sigma_add, sigma_prop, options.dt_max, options.residual_error)
            end
            fixed0 = vcat(Float64[raw[pp] for pp in libres],
                          Float64[betas[kk] for kk in orphelins_iov])
            xmin, fmin = _coordinate_optimize(nll, fixed0; maxiter=options.mstep_maxiter)
            if isfinite(fmin) && fmin <= nll(fixed0)
                for (j, pp) in enumerate(libres)
                    # Borne ABSOLUE, en plus de la borne de dérive par itération : sans elle un
                    # paramètre marche indéfiniment le long d'une crête plate de la vraisemblance
                    # (cf. Vmax/Km, `PARAM_PHYS_BOUNDS`). Le clamp par itération ne l'en empêche
                    # pas, il le ralentit.
                    raw[pp] = clamp(xmin[j], raw[pp] - 2.0, raw[pp] + 2.0)
                    raw[pp] = clamp(raw[pp], raw_lo[pp], raw_hi[pp])
                end
                for (j, kk) in enumerate(orphelins_iov)
                    betas[kk] = clamp(xmin[nl + j], -5.0, 5.0)
                end
            end
            end
            sigma_add, sigma_prop = _estimate_residual_error(slice_subjects, model, raw, betas,
                                                             covariate_effects, cov_idx, eta_total,
                                                             options.dt_max, options.residual_error)
            if it > options.n_burnin
                # ⚠️ PAS `nll` ICI, ET POUR DEUX RAISONS MESURÉES (2026-10-11). Depuis que le pas
                # numérique est restreint aux paramètres SANS IIV, `nll` (i) n'existe que dans la
                # branche `else` — l'appeler ici levait `UndefVarError: nll not defined` dès qu'un
                # paramètre n'avait pas d'IIV, et le multistart avalait l'exception ; et (ii) ne
                # prend plus que les coordonnées LIBRES, alors que cette ligne lui passait le
                # vecteur COMPLET `vcat(raw, betas)`. Le bug est resté invisible sur la réplique
                # Woillard parce que ses cinq paramètres portent tous une IIV : la branche n'était
                # jamais prise. Il est tombé sur `1cmt_oral_Ffix`, dont un paramètre n'a pas d'IIV.
                objective_now = _objective(slice_subjects, model, raw, betas, covariate_effects,
                                           cov_idx, eta_total, omega, sigma_add, sigma_prop,
                                           options.dt_max, options.residual_error)
                last_raw_drift_by_param .= abs.(raw .- raw_prev)
                last_raw_drift = maximum(last_raw_drift_by_param)
                last_objective_rel_change = isfinite(last_objective) ?
                    abs(objective_now - last_objective) / max(abs(last_objective), 1.0) : Inf
                last_sigma_rel_change = maximum(abs.([sigma_add, sigma_prop] .- sigma_prev) ./
                                                max.(abs.(sigma_prev), SMALL))
                raw_prev .= raw
                sigma_prev .= [sigma_add, sigma_prop]
                last_objective = objective_now
                stable = last_raw_drift < options.convergence_tol &&
                         last_sigma_rel_change < 0.05 &&
                         (!isfinite(last_objective_rel_change) || last_objective_rel_change < 0.02)
                stable_steps = stable ? stable_steps + 1 : 0
                stable_steps >= options.convergence_window &&
                    (converged = true; stopped_by_rule = true; break)
            end
        end
        if it == 1 || it % options.trace_every == 0
            push!(trace, Dict{String,Any}(
                "iter" => it,
                "theta" => _theta_from_raw(raw, model),
                "omega" => copy(omega),
                "omega_matrix" => copy(omega_matrix),
                "omega_structure" => string(options.omega_structure),
                "iov" => copy(iov),
                "iov_matrix" => copy(iov_matrix),
                "iov_structure" => string(options.iov_structure),
                "sigma_add" => sigma_add,
                "sigma_prop" => sigma_prop,
                "acceptance" => total_acc / max(total_prop, 1),
                "proposal_sd" => copy(prop_sd_e),
                "proposal_sd_iov" => copy(prop_sd_k),
                "residual_error" => string(options.residual_error),
                "stable_steps" => stable_steps,
                "beta_names" => copy(beta_names),
                "betas" => copy(betas),
            ))
        end
    end

    eta_total = zeros(n_occ, np)
    for i in 1:n_occ
        eta_total[i, :] .= @view(S1e[slice_patient[i], :]) .+ @view(S1k[i, :])
    end
    # R1 — vraisemblance MARGINALE (Laplace) et non plus conditionnelle aux EBE. L'ancienne
    # `_objective` ne lisait jamais son argument `omega` : un modèle qui RÉDUIT Ω n'en tirait aucun
    # crédit, et comparer deux niveaux d'IIV comparait deux quantités hétérogènes.
    # ⚠️ MARGINALE **PAR PATIENT**, pas par occasion. La version par occasion intégrait un effet
    # aléatoire indépendant par occasion avec le prior Ω SEUL — `iov_matrix` ne lui était jamais
    # passé — alors que `k` inclut `iov_npar` : le modèle IOV payait la pénalité de ses paramètres κ
    # sans que son information soit calculée. Mesuré sur des données à IOV forte (κ CV = 0,35), il
    # perdait 152,5 points de BIC quand il devait gagner.
    #
    # C'est le PARTAGE de η entre les occasions d'un même patient qui porte toute l'information
    # séparant variabilité inter-patient et inter-occasion. Sans lui, rien ne les distingue — et
    # passer Ω + Ω_κ comme prior d'occasion n'y suffirait pas : les deux vraisemblances deviendraient
    # numériquement identiques.
    _h_saem_fin = time()      # HORLOGE DE LECTURE (O, 2026-10-25) : fin de la boucle ; rien n'en dépend
    _marg_resume_iov = Dict{String,Any}()
    # Même prélèvement que sans IOV, mais ce chemin ne remet JAMAIS à zéro après son entrée : les
    # deux étages se prennent donc tous les deux en différence.
    _ss_pas_e = (appels = ss_compteurs().appels - _ss_av_boucle.appels,
                 cycles = ss_compteurs().cycles - _ss_av_boucle.cycles,
                 non_converges = ss_compteurs().non_converges - _ss_av_boucle.non_converges)
    _ss_av_marginal = ss_compteurs()
    # L22 (d1), même règle sur le chemin IOV — dont la marginale n'a, elle, AUCUNE échéance.
    objective, eta_laplace = (_time_budget_hit && !_mode_deterministe()) ? (Inf, zeros(n_occ, np)) :
                             _marginal_objective_iov(slice_subjects, slice_patient, n_pat,
                                                     model, raw, betas, covariate_effects, cov_idx,
                                                     S1e, S1k, omega_matrix, iov_matrix,
                                                     iiv_mask_v, iov_mask_v,
                                                     sigma_add, sigma_prop, options.dt_max,
                                                     options.residual_error;
                                                     resume=_marg_resume_iov)
    _h_laplace_fin = time()
    _ss_marginal = (appels = ss_compteurs().appels - _ss_av_marginal.appels,
                    cycles = ss_compteurs().cycles - _ss_av_marginal.cycles,
                    non_converges = ss_compteurs().non_converges - _ss_av_marginal.non_converges)
    # ⚠️ `_marginal_truncated` N'EXISTAIT QUE DANS `fit_saem`. En publiant les cinq faits j'ai
    # d'abord référencé cette variable ICI, où elle n'est pas définie : `UndefVarError` à la FIN
    # de chaque ajustement IOV, invisible au chargement (Julia résout les locales à l'exécution)
    # et invisible à un test qui n'exerce que le chemin sans IOV. C'est la même asymétrie entre
    # les deux chemins que je passe la journée à fermer, cette fois introduite par moi.
    _marginal_truncated = !isfinite(objective)
    nobs = sum(length(s.observations) for s in slice_subjects)
    n_censored = count(o -> o.censored, (o for s in slice_subjects for o in s.observations))
    n_censored_left = count(o -> o.censored && o.censoring === :left,
                            (o for s in slice_subjects for o in s.observations))
    n_censored_right = count(o -> o.censored && o.censoring === :right,
                             (o for s in slice_subjects for o in s.observations))
    n_censored_interval = count(o -> o.censored && o.censoring === :interval,
                                (o for s in slice_subjects for o in s.observations))
    dvid_values = sort(unique([o.dvid for s in slice_subjects for o in s.observations]))
    n_dvid = length(dvid_values)
    n_events = sum(length(s.events) for s in slice_subjects)
    n_infusion_events = count(e -> _is_infusion(e) || _is_modeled_rate(e),
                              (e for s in slice_subjects for e in s.events))
    n_reset_events = sum(length(s.reset_times) for s in slice_subjects)
    theta_pop_final = _theta_from_raw(raw, model)
    ss_summary = _steady_state_input_summary(slice_subjects, model, theta_pop_final)
    lag_summary = _lag_time_input_summary(subjects, model, theta_pop_final)
    cov_summary = _occasion_covariate_summary(subjects)
    omega_npar = _omega_npar_mask(iiv_mask_v, options.omega_structure)
    iov_npar = _omega_npar_mask(iov_mask_v, options.iov_structure)
    # Même charge que sur le chemin sans IOV : une expression réinsérée coûte ses constantes
    # ajustées, que le modèle porte une IOV ou non. Un compte posé sur un seul des deux
    # chemins ferait gagner la découverte dès qu'on active `--iov`.
    k = np + nb + omega_npar + iov_npar + _residual_error_npar(options.residual_error) +
        max(0, options.extra_bic_params)
    bic = objective + k * log(max(nobs, 1))
    if options.compute_se
        se_raw, se_theta, rse_theta, se_beta, rse_beta, cov_raw, cov_theta, cov_fixed,
            cov_status, fim_cond =
            _population_covariance(slice_subjects, model, raw, betas, covariate_effects, cov_idx,
                                   eta_total, sigma_add, sigma_prop, options.dt_max,
                                   options.residual_error;
                                   omega_matrix=omega_matrix, iiv_mask=iiv_mask_v)
    else
        se_raw = fill(NaN, np)
        se_theta = fill(NaN, np)
        rse_theta = fill(NaN, np)
        se_beta = fill(NaN, nb)
        rse_beta = fill(NaN, nb)
        cov_raw = fill(NaN, np, np)
        cov_theta = fill(NaN, np, np)
        cov_fixed = fill(NaN, np + nb, np + nb)
        cov_status = "not_computed"
        fim_cond = NaN
    end
    cor_cond = _cond_correlation(cov_fixed)
    _h_fim_fin = time()
    # ── LES COMPTEURS DES DEUX BALAYAGES IOV, AU JOURNAL ─────────────────────────────────────
    # Ce chemin n'est PAS corrigé (voir en tête de fonction) : ces comptes sont la mesure qui
    # DÉCIDERA s'il peut l'être sans rejeu. Séparés par balayage, parce que κ et η n'ont ni le
    # même a priori ni la même échelle de proposition.
    println("    [mh/iov] propositions ", total_prop,
            " · κ : hors boîte ", n_bord_k, ", sentinelle des DEUX côtés ", n_sent_k,
            " · η_patient : hors boîte ", n_bord_e, ", sentinelle des DEUX côtés ", n_sent_e, " · ", Libc.strftime("%Y-%m-%dT%H:%M:%S", time()))
    flush(stdout)
    acceptance = total_acc / max(total_prop, 1)
    omega_min_eigen = _omega_min_eigen(omega_matrix, iiv_mask_v)
    omega_condition = _omega_condition_number(omega_matrix, iiv_mask_v)
    omega_max_abs_corr = _omega_corr_summary(omega_matrix, iiv_mask_v)
    iov_active = [iov[i] for i in eachindex(iov) if iov_mask_v[i]]
    iov_cv = sqrt.(max.(iov_active, 0.0)) .* 100.0
    iov_min_eigen = _omega_min_eigen(iov_matrix, iov_mask_v)
    iov_condition = _omega_condition_number(iov_matrix, iov_mask_v)
    iov_max_abs_corr = _omega_corr_summary(iov_matrix, iov_mask_v)
    warnings = String[]
    acceptance < 0.05 && push!(warnings, "Low MH acceptance; increase burn-in, reduce proposal scale, or improve initial parameters.")
    acceptance > 0.65 && push!(warnings, "High MH acceptance; posterior exploration may be too local.")
    !converged && push!(warnings, "SAEM stability criterion was not reached before max iterations.")
    # UN PARAMETRE BUTE N EST PAS UN PARAMETRE ESTIME. Le critere de stabilite ne regarde que la
    # derive INCREMENTALE : un parametre colle a sa borne ne bouge plus, donc il paraissait STABLE et
    # le fit se declarait convergé. C est ainsi que Vmax et Km, a 1e9 fois leur vraie valeur, sont
    # sortis avec `converged=true` (test de recuperation du 2026-07-27). Buter sur une borne
    # physique signale au contraire une NON-IDENTIFIABILITE : le drapeau doit le dire, pas la taire.
    # NON-IDENTIFIABILITE MICHAELIS-MENTEN : la condition qui compte vraiment.
    # Une borne numerique ne la capture pas (mesure : Vmax s arrete a 2e4 sans buter sur 1e5, donc
    # sans alerte). La condition est PHARMACOLOGIQUE : si Km depasse largement la concentration
    # observee, la saturation n est pas exprimee et seul Vmax/Km est identifie.
    _mm_flat, _mm_msg = _mm_saturation_expressed(model, subjects, _theta_from_raw(raw, model))
    if _mm_flat
        converged = false
        push!(warnings, "Michaelis-Menten not identified: " * _mm_msg)
    end
    _at_bound = _params_at_bound(raw, raw_lo, raw_hi, model.param_names)
    if !isempty(_at_bound)
        converged = false
        push!(warnings, "Fixed effects at physical bound (not identified): " *
                        join(_at_bound, ", ") * ". Estimates are not interpretable for these " *
                        "parameters; check design identifiability (for Michaelis-Menten, only the " *
                        "ratio Vmax/Km is identified when concentrations stay well below Km).")
    end
    cov_status != "ok" && cov_status != "not_computed" &&
        push!(warnings, "Population covariance status: $cov_status.")
    maximum([length(v) for v in pat_occ]) <= 1 &&
        push!(warnings, "IOV is enabled but no patient has repeated occasions; IOV variance may be weakly identified.")

    omega_total_matrix = copy(omega_matrix)
    omega_total_matrix .+= iov_matrix
    total_random_mask = [iiv_mask_v[p] || iov_mask_v[p] for p in 1:np]
    residual_rows, residual_summary = _residual_diagnostics(
        slice_subjects, model, raw, betas, covariate_effects, cov_idx, eta_total,
        omega_total_matrix, sigma_add, sigma_prop, options.dt_max, options.residual_error,
    )
    curve_summary = _curve_shape_features(slice_subjects)
    _h_vpc0 = time()
    vpc_records, vpc_summary, pcvpc_records, pcvpc_summary = _vpc_diagnostics_iov(
        slice_subjects, slice_patient, model, raw, betas, covariate_effects, cov_idx,
        omega_matrix, iiv_mask_v, iov_matrix, iov_mask_v, sigma_add, sigma_prop,
        options.dt_max, options.residual_error; seed=options.seed + 7919,
        nsim=options.vpc_nsim,
    )
    _duree_vpc = time() - _h_vpc0
    subject_ids, individual_estimates, residual_records, posthoc_diagnostics =
        _posthoc_tables(slice_subjects, model, raw, betas, covariate_effects, cov_idx, eta_total,
                        omega_total_matrix, total_random_mask, sigma_add, sigma_prop,
                        options.dt_max, options.residual_error)
    for (i, row) in enumerate(individual_estimates)
        row["patient_id"] = slice_source_id[i]
        row["occasion"] = slice_occasion[i]
        row["eta_patient"] = Dict(model.param_names .=> vec(S1e[slice_patient[i], :]))
        row["kappa_occasion"] = Dict(model.param_names .=> vec(S1k[i, :]))
    end
    cwres_by_key = Dict{Tuple{String,Float64,Int,Int,Int},Vector{Any}}()
    phase_by_key = Dict{Tuple{String,Float64,Int,Int,Int},Vector{Any}}()
    for row in residual_rows
        key = (String(row["id"]), Float64(row["time"]), Int(row["cmt"]),
               Int(get(row, "dvid", row["cmt"])), Int(get(row, "occasion", 1)))
        push!(get!(cwres_by_key, key, Any[]), row["cwres"])
        push!(get!(phase_by_key, key, Any[]), get(row, "phase", "unknown"))
    end
    # ⚠️ UNE CLÉ DUPLIQUÉE QUI MÉLANGE CENSURE ET NON-CENSURE NE S'APPARIE PAS PAR L'ORDRE.
    # La recherche ci-dessous est PAR CLÉ, donc un jeu de lignes différent entre les deux tables ne
    # décale rien : celle du CWRES itère un `keep` FILTRÉ (`obs.censored && continue`), celle des
    # enregistrements itère TOUTES les observations. L'ordre ne compte donc qu'À L'INTÉRIEUR d'une
    # clé dupliquée — et là il est juste par construction, les deux tables parcourant les sujets
    # puis les observations dans l'ordre d'index — SAUF si un membre de la clé est filtré hors du
    # `keep` et l'autre non, c'est-à-dire si la clé mélange censuré et non censuré. Alors le CWRES
    # survivant s'attacherait au PREMIER membre, qui n'est pas forcément le bon.
    # Mesuré le 2026-10-27 : sur les 17 jeux de la campagne, `monolix_warfarin` porte 4 clés
    # dupliquées (8 observations sur 251, toutes sur le sujet 9) et AUCUNE n'est mixte, ce fichier
    # n'ayant pas de colonne de censure ; zéro clé dupliquée sur 120 jeux du corpus v1. Le défaut
    # est donc LATENT, et on le rend VISIBLE au lieu de l'attendre : une absence déclarée vaut mieux
    # qu'un mauvais appariement silencieux (décision d'O, 27/10).
    # DEUX champs et non un drapeau à double sens : `cwres_cle_dupliquee` dit que la clé est
    # dupliquée — un consommateur peut écarter ces lignes — et `cwres = NaN` dit que l'appariement
    # a été refusé. Un seul drapeau pour les deux faits ne se lirait dans aucun des deux sens.
    cens_par_cle = Dict{Tuple{String,Float64,Int,Int,Int},Set{Bool}}()
    n_par_cle = Dict{Tuple{String,Float64,Int,Int,Int},Int}()
    for row in residual_records
        key = (String(row["id"]), Float64(row["time"]), Int(row["cmt"]),
               Int(get(row, "dvid", row["cmt"])), Int(get(row, "occasion", 1)))
        push!(get!(cens_par_cle, key, Set{Bool}()), Bool(get(row, "censored", false)))
        n_par_cle[key] = get(n_par_cle, key, 0) + 1
    end
    for row in residual_records
        key = (String(row["id"]), Float64(row["time"]), Int(row["cmt"]),
               Int(get(row, "dvid", row["cmt"])), Int(get(row, "occasion", 1)))
        vals = get(cwres_by_key, key, Any[])
        pvals = get(phase_by_key, key, Any[])
        dupliquee = get(n_par_cle, key, 1) > 1
        melange = dupliquee && length(get(cens_par_cle, key, Set{Bool}())) > 1
        row["cwres_cle_dupliquee"] = dupliquee ? 1 : 0
        row["cwres"] = melange ? NaN : (isempty(vals) ? NaN : popfirst!(vals))
        row["phase"] = isempty(pvals) ? "unknown" : popfirst!(pvals)
    end
    omega_param_names, omega_param_values, se_omega, rse_omega, omega_inference_status =
        _omega_inference(model.param_names, omega_matrix, options.omega_structure,
                         n_pat, options.compute_se, iiv_mask_v)
    iov_param_names, iov_param_values, se_iov, rse_iov, iov_inference_status =
        _iov_inference(model.param_names, iov_matrix, options.iov_structure, iov_mask_v,
                       n_occ, options.compute_se)
    sigma_names, sigma_values, se_sigma, rse_sigma, sigma_inference_status =
        _sigma_inference(residual_records, sigma_add, sigma_prop,
                         options.residual_error, options.compute_se)
    fit_fields = Dict{String,Any}(
        "seed" => options.seed,
        "objective" => objective,
        "bic" => bic,
        "bic_parameter_count" => k,
        "n_observations" => nobs,
        "n_subjects" => n_pat,
        "n_occasions" => n_occ,
        "n_dvid" => n_dvid,
        "n_dose_events" => n_events,
        "n_infusion_events" => n_infusion_events,
        "n_reset_events" => n_reset_events,
        "steady_state_status" => ss_summary["steady_state_status"],
        "n_steady_state_events" => ss_summary["n_steady_state_events"],
        "n_steady_state_replace_events" => ss_summary["n_steady_state_replace_events"],
        "n_steady_state_additive_events" => ss_summary["n_steady_state_additive_events"],
        "n_steady_state_with_ii" => ss_summary["n_steady_state_with_ii"],
        "n_steady_state_infusion_events" => ss_summary["n_steady_state_infusion_events"],
        "n_steady_state_modeled_rate_events" => ss_summary["n_steady_state_modeled_rate_events"],
        "n_steady_state_iterative_eligible" => ss_summary["n_steady_state_iterative_eligible"],
        "n_steady_state_finite_backfill_only" => ss_summary["n_steady_state_finite_backfill_only"],
        "n_steady_state_unresolved" => ss_summary["n_steady_state_unresolved"],
        "ss_backfill_max" => ss_summary["ss_backfill_max"],
        "lag_time_status" => lag_summary["lag_time_status"],
        "has_lag_time" => lag_summary["has_lag_time"],
        "has_lag_parameter" => lag_summary["has_lag_parameter"],
        "n_lagged_dose_events" => lag_summary["n_lagged_dose_events"],
        "n_lag_time_events" => lag_summary["n_lag_time_events"],
        "n_lag_time_unresolved" => lag_summary["n_lag_time_unresolved"],
        "lag_time_max" => lag_summary["lag_time_max"],
        "n_censored" => n_censored,
        "n_censored_left" => n_censored_left,
        "n_censored_right" => n_censored_right,
        "n_censored_interval" => n_censored_interval,
        "residual_error" => string(options.residual_error),
        "residual_error_npar" => _residual_error_npar(options.residual_error),
        "sigma_add" => sigma_add,
        "sigma_prop" => sigma_prop,
        "omega_min_eigen" => omega_min_eigen,
        "omega_condition" => omega_condition,
        "omega_max_abs_corr" => omega_max_abs_corr,
        "iov_enabled" => true,
        "iov_structure" => string(options.iov_structure),
        "n_iov_active" => count(identity, iov_mask_v),
        "iov_npar" => iov_npar,
        "iov_diag_max" => isempty(iov_active) ? NaN : maximum(iov_active),
        "iov_cv_median_pct" => isempty(iov_cv) ? NaN : median(iov_cv),
        "iov_cv_max_pct" => isempty(iov_cv) ? NaN : maximum(iov_cv),
        "iov_min_eigen" => iov_min_eigen,
        "iov_condition" => iov_condition,
        "iov_max_abs_corr" => iov_max_abs_corr,
        "covariance_status" => cov_status,
        "fim_condition_number" => fim_cond,
        "correlation_condition_number" => cor_cond,
        "acceptance" => acceptance,
        "converged" => converged,
        # Exposé comme diagnostic : le KB et l adjudicateur doivent pouvoir distinguer « non convergé
        # parce que le SAEM errait » de « non convergé parce que le parametre n est pas identifiable ».
        "params_at_bound" => _at_bound,
        "n_params_at_bound" => length(_at_bound),
        # Distinction que le KB et l adjudicateur doivent pouvoir faire : un MM non identifiable
        # n est pas un fit rate, c est un fit dont DEUX parametres sont confondus par le design.
        "mm_not_identified" => _mm_flat,
    )
    for (kcov, vcov) in cov_summary
        fit_fields[kcov] = vcov
    end
    xgb_features = _xgboost_features(fit_fields, model, theta_pop_final, omega,
                                     iiv_mask_v, se_theta, rse_theta, beta_names, betas, se_beta,
                                     rse_beta, omega_param_names, omega_param_values,
                                     se_omega, rse_omega, sigma_names, sigma_values,
                                     se_sigma, rse_sigma, cov_theta, residual_summary,
                                     curve_summary, vpc_summary, pcvpc_summary)
    _add_iov_xgboost_features!(xgb_features, iov_param_names, iov_param_values, se_iov, rse_iov)
    _add_shrinkage_xgboost_features!(xgb_features, posthoc_diagnostics)
    diagnostics = Dict{String,Any}(
        "seed" => options.seed,
        # ── ONZE CLÉS QUE SEUL LE CHEMIN NON-IOV PUBLIAIT, mesuré le 2026-10-31 ────────────────
        # `SAEMFit` porte `diagnostics` ; `fit_fields` est le résumé XGBoost, un dict SÉPARÉ. Sur ce
        # chemin, onze clés n'existaient QUE dans `fit_fields`, et l'adaptateur lit `diagnostics` :
        #
        #   · `bic_parameter_count` — le lecteur du pilier (`adapter.jl:1507`) replie en silence sur
        #     `length(theta_pop)` quand la clé manque. MESURÉ sur les trois bras IOV de la campagne
        #     v16 : `n_par = 5` dans les trois manifestes, alors que le BIC avait pénalisé 15, 17 et
        #     19 paramètres — (BIC − OFV)/ln(1976) rend 14,996, 17,01 et 19,00. Le BIC était JUSTE
        #     et le compte publié à côté était FAUX, donc tout BICc recalculé en aval l'était aussi.
        #     Les deux bras sans IOV portent 16 et 17, corrects : le défaut est propre à ce chemin.
        #   · les huit clés `n_steady_state_*` et `ss_backfill_max` — le recensement des entrées à
        #     l'équilibre. Elles viennent de `ss_summary` (ligne 8253), LE MÊME producteur
        #     `_steady_state_input_summary` que le chemin non-IOV : la valeur existait, seule la
        #     publication manquait. C'est ce recensement qu'il a fallu reconstituer à la main pour
        #     répondre à la question d'équilibre du 2026-10-31.
        #
        # ⚠️ ONZE ET NON UNE. Je n'ai cherché que `bic_parameter_count`, et ajouter la seule ligne
        # vue aurait laissé les dix autres. Le diff des DEUX littéraux, clé par clé, est ce qui les
        # a nommées — témoin `test/diagnostics_iov_publie_comme_non_iov.jl`, qui refuse une clé
        # présente d'un seul côté.
        "bic_parameter_count" => k,
        "n_steady_state_events" => ss_summary["n_steady_state_events"],
        "n_steady_state_with_ii" => ss_summary["n_steady_state_with_ii"],
        "n_steady_state_infusion_events" => ss_summary["n_steady_state_infusion_events"],
        "n_steady_state_modeled_rate_events" => ss_summary["n_steady_state_modeled_rate_events"],
        "n_steady_state_iterative_eligible" => ss_summary["n_steady_state_iterative_eligible"],
        "n_steady_state_finite_backfill_only" => ss_summary["n_steady_state_finite_backfill_only"],
        "n_steady_state_unresolved" => ss_summary["n_steady_state_unresolved"],
        "ss_backfill_max" => ss_summary["ss_backfill_max"],
        # LA VOIE IOV N'EST PAS TRACÉE, et elle le DIT plutôt que de rendre `nothing`. La marginale
        # par patient y porte (η, κ₁…κ_J) sous un prior bloc-diagonal : ses ingrédients ne sont pas
        # ceux de `_marginal_objective`, et les rendre sous la même clé laisserait recalculer un
        # OFV qui ne serait pas celui-là. Un `nothing` se lirait « trace non demandée » ; cette
        # chaîne se lit « demandée, et pas disponible ici » — la différence est tout l'intérêt.
        "laplace_trace" => _laplace_trace_demandee() ? "non_implementee_pour_iov" : nothing,
        # Un ajustement arrêté au budget reste un ajustement ABOUTI (le SAEM est anytime) : il est
        # rendu, MARQUÉ, et l'aval décide. Ce qu'il ne doit jamais être, c'est silencieux.
        "stopped_on_time_budget" => _time_budget_hit,
        "cache_iov_controles" => _n_controles_cache,   # L24 : occasions recalculées par le contrôle
        "mode_horloge" => _mode_horloge(options.max_seconds),
        # ⚠️ LA LIGNE DÉCLARE SA CONCURRENCE. Les compteurs de pas de la marginale sont
        # accumulés depuis une boucle `Threads.@spawn` : ils étaient RACÉS avant ce commit, et
        # même corrigés, un lecteur ne peut juger un diagnostic de concurrence sans savoir sous
        # combien de fils il a été produit. Mesuré le 2026-10-25 : NI les lignes du corpus NI
        # les colonnes de KB v8 ne portaient cette information, et 14 des 22 sbatch donnaient
        # `-t 4` — la portée du sous-comptage sur les données existantes est donc
        # INCONNAISSABLE depuis les données. Même famille que « un JSON ne porte pas sa version
        # de code » : ici la ligne ne portait pas sa concurrence.
        "julia_threads" => Threads.nthreads(),
        # ⚠️ LE COMPTE EFFECTIF ET SA BASE, PAS LE PLAFOND DE L'OPÉRATEUR. Ce champ valait
        # `_marginal_fils()` évalué À L'EXPORT : depuis que la politique dépend du MODÈLE, ça
        # MENTIRAIT — un lecteur voyant 1 ne pourrait pas distinguer « l'opérateur l'a demandé » de
        # « la politique l'a décidé ». Condition posée avant d'écrire la politique.
        "marginal_threads" => _marginal_fils_effectif(model)[1],
        "marginal_threads_basis" => _marginal_fils_effectif(model)[2],
        # ── LA QUALITÉ DES MODES CONJOINTS, aux mêmes seuils que le chemin sans IOV ──────────────
        # Elle n'était publiée NULLE PART sur ce chemin : un ΔBIC entre deux modèles IOV ne disait
        # pas s'il comparait des modes atteints. L'UNITÉ est DÉCLARÉE parce qu'elle diffère (ici le
        # patient, là-bas l'occasion) : comparer « 116/170 sujets » à « 12/42 patients » sans le
        # savoir serait une faute de dénominateur.
        "marginal_modes_not_converged" => get(_marg_resume_iov, "modes_non_converges", nothing),
        "marginal_modes_au_dessus_1e4" => get(_marg_resume_iov, "modes_au_dessus_1e4", nothing),
        "marginal_modes_au_dessus_1e2" => get(_marg_resume_iov, "modes_au_dessus_1e2", nothing),
        "marginal_n_grads_finis" => get(_marg_resume_iov, "n_grads_finis", nothing),
        "marginal_n_subjects" => get(_marg_resume_iov, "n_sujets", nothing),
        "marginal_newton_cap" => get(_marg_resume_iov, "newton_cap", nothing),
        "marginal_grad_inf_median" => get(_marg_resume_iov, "grad_inf_median", nothing),
        "marginal_grad_inf_q90" => get(_marg_resume_iov, "grad_inf_q90", nothing),
        "marginal_grad_inf_max" => get(_marg_resume_iov, "grad_inf_max", nothing),
        # Les deux dernières des onze. `_marginal_truncated` est calculé ligne 8237 sur CE chemin
        # (il n'y existait pas avant), et le pas de ridge sort du même résumé que ses voisines.
        "marginal_objective_truncated" => _marginal_truncated,
        "marginal_ridge_steps" => get(_marg_resume_iov, "pas_ridge", nothing),
        "marginal_mode_exit_reasons" => get(_marg_resume_iov, "mode_exit_reasons", nothing),
        "marginal_mode_unit" => get(_marg_resume_iov, "unite", nothing),
        "marginal_newton_steps" => get(_marg_resume_iov, "pas_newton", nothing),
        "marginal_focei_variance_term" => get(_marg_resume_iov, "terme_variance_focei", nothing),
        "marginal_gradient_fallbacks" => get(_marg_resume_iov, "replis_gradient", nothing),
        # ⚠️ QUATRIÈME TRANSPORT MANQUANT DE LA MÊME FAMILLE EN UNE NUIT. La trace de Newton était
        # posée dans le `resume` de `_marginal_objective_iov` et PAS ici : la sonde la cherchait dans
        # les diagnostics et ne trouvait rien, donc le test de direction de descente n'a pas eu lieu
        # alors que le code qui le calcule tournait. Une règle écrite d'un côté de la frontière et
        # non transportée est inerte, et c'est la troisième fois que je le refais cette nuit.
        "marginal_newton_trace" => get(_marg_resume_iov, "newton_trace", nothing),
        # Les doses `RATE = -2` repliées sur un bolus faute de paramètre de durée :
        # un candidat ajusté sous ce repli est MAL SPÉCIFIÉ par construction, et
        # l'aval doit pouvoir le lire au lieu de le déduire du nom de la structure.
        "dosing_fallback_rate_m2" => _RATE_M2_BOLUS[],
        "dosing_fallback_rate_m1" => _RATE_M1_BOLUS[],
        "completed_iterations" => completed_iterations,
        # La charge BIC des constantes d'une expression réinsérée (0 hors ce cas) : un
        # consommateur doit voir ce qui a été facturé, pas seulement son effet sur le BIC.
        "bic_extra_params" => max(0, options.extra_bic_params),
        # ── LE TEST DE POINT FIXE DE LA RÉCURSION, PAR MOYENNES PAR LOTS ─────────────────────
        # À un point fixe, l'incrément BRUT `h = S_brut − s` est de moyenne nulle. Le z par lots le
        # teste sans modéliser l'autocorrélation (double : la chaîne MCMC et la récursion
        # elle-même), là où un z ordinaire diviserait l'erreur-type par un facteur trop grand et
        # rejetterait presque toujours le point fixe.
        #
        # ⚠️ DIAGNOSTIC SEUL. Il ne décide rien et n'entre dans aucun critère. Un |z| grand dit « la
        # récursion dérivait encore », ce qui renseigne sur le RUN, pas sur le modèle.
        #
        # Les DEUX variantes sont publiées : le premier lot porte la transition burn-in → lissage,
        # où la dérive est légitime, donc le garder biaise vers le rejet. L'écart entre les deux
        # mesure l'ampleur de cette transition, et c'est une information en soi.
        "meanfield_z" => Dict(model.param_names[p] => _champ_moyen_z(_mf_trace[p])[1]
                              for p in 1:np if iiv_mask_v[p]),
        "meanfield_z_premier_lot_garde" =>
            Dict(model.param_names[p] => _champ_moyen_z(_mf_trace[p];
                                                        rejeter_premier_lot=false)[1]
                 for p in 1:np if iiv_mask_v[p]),
        "meanfield_batches" => Dict(model.param_names[p] => _champ_moyen_z(_mf_trace[p])[2]
                                    for p in 1:np if iiv_mask_v[p]),
        "meanfield_batch_size" => Dict(model.param_names[p] => _champ_moyen_z(_mf_trace[p])[3]
                                       for p in 1:np if iiv_mask_v[p]),
        "meanfield_n_iterations" => Dict(model.param_names[p] => length(_mf_trace[p])
                                         for p in 1:np if iiv_mask_v[p]),
        # ── LES MODES CONDITIONNELS, QUI ÉTAIENT CALCULÉS PUIS JETÉS ─────────────────────────
        # ⚠️ `eta_map` DU `SAEMFit` N'EST PAS LE MODE : il reçoit `copy(s1)`, la statistique
        # suffisante de l'approximation stochastique. En évaluation seule (zéro itération) `s1` n'est
        # jamais mis à jour, donc `eta_map` ne contient que des ZÉROS — ce qu'un export d'EBE a
        # silencieusement produit le 2026-10-11 avant qu'on lise ses colonnes.
        #
        # Les vrais modes conditionnels sont `eta_laplace`, trouvés par la recherche de Newton et
        # rendus par `_marginal_objective`. Ils servaient à l'objectif puis disparaissaient. C'est la
        # troisième quantité calculée-puis-jetée de la journée, après `_mstep_closed_form_only` et
        # `completed_iterations`. La couche de découverte NN+PySR apprend SUR CES MODES : sans eux
        # elle n'a pas d'entrée.
        "eta_laplace" => eta_laplace,
        # ── LES CINQ FAITS QUE `converged` CONFONDAIT ────────────────────────────────────────
        # `converged = true` valait « la règle d'arrêt a tiré ET la marginale est finie ET MM est
        # identifié ET aucun paramètre ne bute ». Un consommateur ne pouvait lire NI laquelle de ces
        # conditions avait échoué, NI distinguer un ajustement allé au bout d'un ajustement raté. M2
        # filtrait son pool ET choisissait son niveau d'IIV de référence là-dessus (2026-10-11).
        #
        # ⚠️ ILS SONT ICI, DANS `diagnostics`, ET NON DANS `fit_fields` : c'est `diagnostics` que
        # l'adaptateur expose en `native_fit.diagnostics`. Posés d'abord à côté de
        # `params_at_bound`, ils étaient dans `fit_fields` — le résumé XGBoost — et un ajustement
        # réel les a rendus ABSENTS. Deux dictionnaires voisins ne sont pas le même destinataire.
        #
        # Non mutuellement exclusifs : un ajustement peut aller au bout ET buter. `converged` est
        # CONSERVÉ tel quel — Pillar C le lit (I-C4), et le changer est un changement de contrat
        # `B_TO_C`, pas un effet de bord.
        "stopped_by_rule" => stopped_by_rule,
        "completed_budget" => completed_iterations >= n_total,
        "at_bound" => !isempty(_at_bound),
        # ── LA SUPERPOSITION D'ÉQUILIBRE QUI N'A PAS CONVERGÉ, PUBLIÉE ──────────────────────
        # `_apply_iterative_generic_ss!` rend `converged`, et ses QUATRE appelants le jetaient : un
        # équilibre jamais atteint sortait EN SILENCE après 500 cycles. `ss_non_converges > 0` dit
        # qu'au moins un événement d'équilibre a été rendu SANS être un équilibre — donc que les
        # prédictions de ces sujets ne sont pas ce qu'elles prétendent. Mesuré le 2026-10-21 sur
        # `1cmt_lag_mm_Ffix` : aucune tolérance n'est atteinte, pas même 1e-3, à θ FAISABLE.
        # `ss_cycles_par_appel` est là pour le COÛT : le nombre de cycles rejoués gouverne le temps
        # du chemin numérique bien plus que les allocations.
        # ⚠️ PUBLIÉ PAR LES DEUX CHEMINS D'AJUSTEMENT (`fit_saem` ET `_fit_saem_iov`). Un champ
        # ajouté d'un seul côté est le défaut mesuré le 2026-10-04 sur `concentration_units` : le
        # consommateur reçoit l'un ou l'autre et ne peut pas savoir lequel.
        # ── TROIS ÉTAGES, NOMMÉS, PARCE QUE LA MÊME CLÉ EN DÉSIGNAIT DEUX SELON LE CHEMIN ──────
        # ⚠️ `ss_appels` NE COUVRE PAS LA MÊME CHOSE SUR LES DEUX CHEMINS, et rien sur la ligne ne
        # le disait : `_fit_saem_iov` remet à zéro à son ENTRÉE et ne le refait jamais, donc sa
        # valeur couvre tout l'ajustement, tandis que `fit_saem` remet à zéro avant la marginale,
        # donc la sienne couvre la marginale et ce qui la suit. Même famille exacte que
        # `concentration_units`, qu'un seul des deux producteurs passait (CLAUDE.md). Les clés
        # d'étage sont donc publiées par les DEUX chemins, et `ss_portee` nomme ce que couvre la
        # clé historique — on AJOUTE la déclaration, on ne change aucun nombre déjà publié.
        "ss_appels_pas_e" => _ss_pas_e.appels,
        "ss_non_converges_pas_e" => _ss_pas_e.non_converges,
        "ss_cycles_par_appel_pas_e" => _ss_pas_e.appels > 0 ?
            round(_ss_pas_e.cycles / _ss_pas_e.appels, digits=1) : nothing,
        "ss_appels_marginal" => _ss_marginal.appels,
        # ⚠️ LE COMPTE DE NON-CONVERGENCE *DE LA MARGINALE* ÉTAIT CALCULÉ PUIS JETÉ.
        # `_ss_marginal` porte `appels`, `cycles` ET `non_converges` sur LES DEUX chemins — par
        # différence sur le chemin IOV, en relevé absolu après remise à zéro sur `fit_saem` — et
        # seul `appels` était publié. Or c'est `non_converges` AU POINT FINAL qui décide si les
        # chiffres d'un ajustement se citent : un équilibre non atteint là veut dire que les
        # prédictions du modèle RETENU ne sont pas ce qu'elles prétendent, tandis qu'un compte non
        # nul sur le chemin d'optimisation peut n'être qu'un point d'essai (demande d'O, 27/10).
        # On AJOUTE la clé, on ne remet RIEN à zéro : ajouter un `reset` au chemin IOV changerait ce
        # que `ss_appels` y publie depuis le 2026-10-25, et la règle de ce fichier est qu'on ajoute
        # une déclaration sans changer un nombre déjà publié.
        "ss_non_converges_marginal" => _ss_marginal.non_converges,
        "ss_portee" => "ajustement_complet",
        # ── LES HORLOGES DE LECTURE (O, 2026-10-25) ─────────────────────────────────────────────
        # Durées de CETTE graine, en secondes de mur, par phase : la queue de 7 h 06 de lag_mm-12 ne
        # se décomposait pas faute d'elles. Lues, jamais décisives : aucune décision n'en dépend,
        # donc le mode reproductible les tolère. Publiées par les DEUX chemins. `duree_vpc_s` vaut
        # `nothing` sous VPC différée ; `vpc_apres_coup!` la pose alors.
        "duree_saem_s" => _h_saem_fin - _t_saem0,
        "duree_laplace_s" => _h_laplace_fin - _h_saem_fin,
        "duree_fim_s" => _h_fim_fin - _h_laplace_fin,
        "duree_vpc_s" => _duree_vpc,
        "saem_n_chaines" => 1,
        "ss_appels" => ss_compteurs().appels,
        "ss_non_converges" => ss_compteurs().non_converges,
        "ss_cycles_par_appel" => ss_compteurs().appels > 0 ?
            round(ss_compteurs().cycles / ss_compteurs().appels, digits=1) : nothing,
        "marginal_truncated" => _marginal_truncated,
        "mm_not_identified" => _mm_flat,
        # Dérivé, et c'est CE drapeau que M2 doit lire : « le NOMBRE de ce candidat est-il
        # interprétable ». AUCUN diagnostic de qualité (RSE, IWRES, VPC) n'y entre : ceux-là restent
        # au départage des ex æquo, où `_struct_gate_verdict` les documente — une VRAIE structure a
        # mesuré 0,784 de couverture VPC, donc un seuil diagnostique hors de la fenêtre d'ex æquo
        # peut rejeter la vérité.
        "bic_interpretable" => isempty(_at_bound) && !_marginal_truncated && !_mm_flat,
        "n_observations" => nobs,
        "n_subjects" => n_pat,
        "n_occasions" => n_occ,
        "occasion_ids" => slice_occasion,
        "occasion_patient_ids" => slice_source_id,
        "dvid_values" => dvid_values,
        "n_dvid" => n_dvid,
        "has_multiple_dvid" => n_dvid > 1,
        "n_censored" => n_censored,
        "n_censored_left" => n_censored_left,
        "n_censored_right" => n_censored_right,
        "n_censored_interval" => n_censored_interval,
        "n_dose_events" => n_events,
        "n_infusion_events" => n_infusion_events,
        "n_reset_events" => n_reset_events,
        "steady_state_status" => ss_summary["steady_state_status"],
        "steady_state_summary" => ss_summary,
        "n_steady_state_replace_events" => ss_summary["n_steady_state_replace_events"],
        "n_steady_state_additive_events" => ss_summary["n_steady_state_additive_events"],
        "lag_time_status" => lag_summary["lag_time_status"],
        "lag_time_summary" => lag_summary,
        "residual_error" => string(options.residual_error),
        "residual_error_npar" => _residual_error_npar(options.residual_error),
        "omega_structure" => string(options.omega_structure),
        "iiv_mask" => Dict(model.param_names .=> iiv_mask_v),
        "iov_enabled" => true,
        "iov_structure" => string(options.iov_structure),
        "iov_mask" => Dict(model.param_names .=> iov_mask_v),
        # κ² PAR PARAMÈTRE, et non seulement son maximum.
        #
        # ⚠️ LE TROISIÈME CHAÎNON DU MÊME DÉFAUT (2026-10-11). `SAEMFit` ne porte **aucun** champ
        # d'IOV — vérifié, le struct n'en contient pas un seul — et `fit_fields` ne publiait que
        # `iov_diag_max`, un maximum. L'adaptateur cherchait donc `native_fit.omega_k`, propriété
        # qui n'existe pas, et rendait `Float64[]` : un ajustement IOV réussi ne pouvait PAS sortir
        # ses κ. Les deux premiers chaînons étaient la signature de `engine_fit` et son appel au
        # multistart, tous deux sans `iov_mask`. Les trois devaient tomber ensemble.
        #
        # Clé par NOM, comme `iov_mask` juste au-dessus : une permutation AppJP↔natif de plus serait
        # une occasion de poser κ sur le mauvais paramètre.
        "iov_diag" => Dict(model.param_names .=> iov),
        "n_iiv_active" => count(identity, iiv_mask_v),
        "n_iov_active" => count(identity, iov_mask_v),
        "omega_npar" => omega_npar,
        "iov_npar" => iov_npar,
        "omega_min_eigen" => omega_min_eigen,
        "omega_condition" => omega_condition,
        "omega_max_abs_corr" => omega_max_abs_corr,
        "iov_param_values" => Dict(iov_param_names .=> iov_param_values),
        "iov_matrix" => iov_matrix,
        "iov_min_eigen" => iov_min_eigen,
        "iov_condition" => iov_condition,
        "iov_max_abs_corr" => iov_max_abs_corr,
        "se_iov" => Dict(iov_param_names .=> se_iov),
        "rse_iov_pct" => Dict(iov_param_names .=> rse_iov),
        "iov_inference_status" => iov_inference_status,
        "n_covariate_effects" => nb,
        "occasion_covariate_summary" => cov_summary,
        "covariate_effects" => [Dict("covariate" => e.covariate, "parameter" => e.parameter,
                                     "beta_name" => e.beta_name, "center" => e.center,
                                     "scale" => e.scale) for e in covariate_effects],
        "betas" => Dict(beta_names .=> betas),
        "covariance_status" => cov_status,
        "omega_inference_status" => omega_inference_status,
        "sigma_inference_status" => sigma_inference_status,
        "fim_condition_number" => fim_cond,
        "correlation_condition_number" => cor_cond,
        "rse_theta_pct" => Dict(model.param_names .=> rse_theta),
        "rse_beta_pct" => Dict(beta_names .=> rse_beta),
        "omega_param_values" => Dict(omega_param_names .=> omega_param_values),
        "se_omega" => Dict(omega_param_names .=> se_omega),
        "rse_omega_pct" => Dict(omega_param_names .=> rse_omega),
        "sigma_values" => Dict(sigma_names .=> sigma_values),
        "se_sigma" => Dict(sigma_names .=> se_sigma),
        "rse_sigma_pct" => Dict(sigma_names .=> rse_sigma),
        "proposal_sd" => copy(prop_sd_e),
        "proposal_sd_iov" => copy(prop_sd_k),
        "last_raw_drift" => last_raw_drift,
        "last_raw_drift_by_param" => Dict(model.param_names[p] => last_raw_drift_by_param[p]
                                          for p in eachindex(model.param_names)),
        "convergence_tol" => options.convergence_tol,
        "last_objective_rel_change" => last_objective_rel_change,
        "last_sigma_rel_change" => last_sigma_rel_change,
        "stable_steps" => stable_steps,
        "curve_features" => curve_summary,
        "vpc_summary" => vpc_summary,
        "vpc_diagnostics" => vpc_records,
        "pcvpc_summary" => pcvpc_summary,
        "pcvpc_diagnostics" => pcvpc_records,
        "residual_summary" => residual_summary,
        "residual_diagnostics_n" => length(residual_records),
        "residual_diagnostics" => residual_records,
        "xgboost_features" => xgb_features,
    )
    for (kdiag, vdiag) in posthoc_diagnostics
        if kdiag == "n_subjects"
            diagnostics["n_occasion_subjects"] = vdiag
        else
            diagnostics[kdiag] = vdiag
        end
    end
    for (kdiag, vdiag) in residual_summary
        diagnostics[kdiag] = vdiag
    end
    return SAEMFit(model.name, model.param_names, copy(iiv_mask_v), copy(beta_names), copy(subject_ids),
                   theta_pop_final, copy(raw), copy(betas), copy(omega), copy(omega_matrix),
                   options.omega_structure, copy(se_raw), copy(se_theta), copy(rse_theta),
                   copy(se_beta), copy(rse_beta), copy(omega_param_names), copy(omega_param_values),
                   copy(se_omega), copy(rse_omega), copy(sigma_names), copy(sigma_values),
                   copy(se_sigma), copy(rse_sigma), copy(cov_raw), copy(cov_theta),
                   copy(cov_fixed), sigma_add, sigma_prop, objective, bic, copy(eta_total),
                   individual_estimates, residual_records, acceptance, converged, trace,
                   warnings, diagnostics)
end

function _auto_init(subjects, model::NLMEModel)
    dose_vals = [e.amt for s in subjects for e in s.events if e.amt > 0]
    y_vals = [o.dv for s in subjects for o in s.observations if !o.censored && o.dv > 0]
    dose = isempty(dose_vals) ? 100.0 : median(dose_vals)
    cmax = isempty(y_vals) ? 1.0 : quantile(y_vals, 0.9)
    tmaxs = Float64[]
    for s in subjects
        ys = [o.dv for o in s.observations if !o.censored]
        ts = [o.time for o in s.observations if !o.censored]
        !isempty(ys) && push!(tmaxs, ts[argmax(ys)] - (isempty(s.events) ? 0.0 : first(s.events).time))
    end
    tmax = isempty(tmaxs) ? 1.0 : max(median(filter(isfinite, tmaxs)), 0.25)
    v = clamp(dose / max(cmax, SMALL), 1.0, 1000.0)
    cl = clamp(0.15 * v, 0.01, 100.0)
    ka = clamp(log(4) / max(tmax, 0.25), 0.05, 8.0)
    km = max(cmax, SMALL)
    vmax = max(cl * km, 0.01)
    d = Dict("KA" => ka, "KTR" => ka, "CL" => cl, "Q" => max(0.5 * cl, 0.01),
             "V" => v, "VP" => max(1.5 * v, 1.0),
             "Vmax" => vmax, "Km" => km,
             "DUR" => 2.0, "RATE" => dose / 2.0,
             "TLAG" => 0.5, "ALAG" => 0.5, "ALAG1" => 0.5,
             "ALPHA_UDE" => 0.1, "K_UDE" => cl)
    return [_invlink(d[p], model.links[i]) for (i, p) in enumerate(model.param_names)]
end

# ─────────────────────────────────────────────────────────────────────────────
# BORNES PHYSIQUES DES EFFETS FIXES — et un drapeau de convergence qui ne ment pas.
#
# POURQUOI. Le M-step ne bornait que la DÉRIVE PAR ITÉRATION (`clamp.(x, raw .- 2, raw .+ 2)` sur
# l'échelle log, soit un facteur 7,4 par pas), jamais la VALEUR ABSOLUE. Un paramètre pouvait donc
# marcher indéfiniment, pas après pas, tant que chaque pas restait petit.
#
# Ce n'est pas théorique : le test de récupération du 2026-07-27 le montre sur Michaelis-Menten.
# À concentration faible devant Km, l'élimination MM vaut `(Vmax/Km)·C` — indiscernable d'une
# élimination linéaire de clairance `Vmax/Km`. La vraisemblance a donc une CRÊTE EXACTEMENT PLATE le
# long de `Vmax/Km = cte`, et l'estimateur la parcourt. Mesuré sur `1cmt_fo_mm` (vérité Vmax=7,
# Km=0,65) :
#
#     bras                 Vmax        Km        Vmax/Km   drapeau
#     dose unique        8,99e3     2,08e3         4,32    converged=true
#     + gamme de doses   6,29e9     1,63e9         3,86    converged=true
#     + équilibre        2,08e4     4,43e3         4,70    converged=true
#
# Les deux paramètres dérivent sur NEUF ordres de grandeur en gardant leur rapport — signature
# manifeste de la crête — et le fit se déclare CONVERGÉ. `1cmt_transit_mm` sort par l'autre bout
# (Km = 5,9e-11).
#
# CE QUI EST, ET N'EST PAS, UN DÉFAUT DU MOTEUR. La crête est une propriété MATHÉMATIQUE du modèle
# et des données : aucun estimateur ne peut identifier Vmax et Km séparément quand la saturation
# n'est pas exprimée. Ce qui EST un défaut, c'est (a) laisser les paramètres quitter le domaine
# physique, et (b) certifier `converged=true` en le faisant. Monolix et NONMEM butent sur leurs
# bornes et le signalent ; c'est ce comportement qu'on rétablit ici.
#
# Les bornes sont VOLONTAIREMENT LARGES : elles ne doivent jamais mordre sur un ajustement légitime
# (tacrolimus a un V de l'ordre de 1000 L), seulement empêcher la fuite. Quand elles mordent, ce
# n'est pas un détail de calcul — c'est l'information que le paramètre n'est pas identifié, et le
# drapeau de convergence doit le dire.
const PARAM_PHYS_BOUNDS = Dict{String,Tuple{Float64,Float64}}(
    "CL" => (1e-4, 1e4), "Q" => (1e-5, 1e4), "CLD" => (1e-5, 1e4),
    "V" => (1e-3, 1e5), "V1" => (1e-3, 1e5), "V2" => (1e-3, 1e6),
    "VP" => (1e-3, 1e6), "VC" => (1e-3, 1e5),
    "KA" => (1e-4, 1e3), "KTR" => (1e-4, 1e3), "KE" => (1e-5, 1e3),
    "TLAG" => (1e-6, 48.0), "DUR" => (1e-4, 240.0), "RATE" => (1e-4, 1e6),
    # Michaelis-Menten : c'est ici que la crête plate opère.
    "Vmax" => (1e-4, 1e5), "Km" => (1e-5, 1e4),
)

"""Bornes des effets fixes SUR L'ÉCHELLE DU LIEN (celle où le M-step travaille).

Un paramètre inconnu de la table reçoit des bornes très larges : on borne pour empêcher la fuite,
pas pour imposer une opinion sur la valeur."""
function _raw_param_bounds(model::NLMEModel)
    n = length(model.param_names)
    lo = fill(-Inf, n); hi = fill(Inf, n)
    for (i, p) in enumerate(model.param_names)
        b = get(PARAM_PHYS_BOUNDS, p, nothing)
        b === nothing && (b = get(PARAM_PHYS_BOUNDS, _compact_param_name(p), (1e-8, 1e8)))
        lo[i] = _invlink(b[1], model.links[i])
        hi[i] = _invlink(b[2], model.links[i])
    end
    return lo, hi
end

"""Quels effets fixes sont COLLÉS à une borne ? Renvoie leurs noms.

`tol` est une marge relative sur l'échelle du lien : un paramètre à moins de `tol` de sa borne est
considéré comme buté, car l'optimiseur ne peut plus s'en éloigner que d'un côté."""
function _params_at_bound(raw::Vector{Float64}, lo::Vector{Float64}, hi::Vector{Float64},
                          names::Vector{String}; tol::Float64=1e-6)
    out = String[]
    for i in eachindex(raw)
        (isfinite(lo[i]) && isfinite(hi[i])) || continue
        span = max(hi[i] - lo[i], 1e-12)
        (raw[i] <= lo[i] + tol * span || raw[i] >= hi[i] - tol * span) && push!(out, names[i])
    end
    return out
end

"""Michaelis-Menten : la saturation est-elle EXPRIMÉE par les données ?

Les bornes numériques ne suffisent pas, et l'expérience du 2026-07-27 le montre : élargies pour ne
pas mordre sur un ajustement légitime, elles laissent `Vmax` s'arrêter vers 2×10⁴ (soit 3000 fois la
vérité) sans jamais buter — donc sans jamais déclencher d'alerte. Il faut la condition
PHARMACOLOGIQUE, pas une borne arbitraire.

L'élimination MM vaut `Vmax·C/(Km+C)`. Quand `C ≪ Km`, elle se réduit à `(Vmax/Km)·C` : une
élimination LINÉAIRE de clairance `Vmax/Km`. Dans ce régime, multiplier `Vmax` et `Km` par le même
facteur laisse la vraisemblance RIGOUREUSEMENT inchangée — c'est une crête plate exacte, et aucun
estimateur ne peut en extraire les deux paramètres séparément. Seul leur RAPPORT est identifié.

On compare donc `Km` à la concentration observée. Si `Km` dépasse largement le maximum observé, la
courbure saturante n'est pas dans les données : le fit peut être excellent en prédiction tout en
ayant des `Vmax`/`Km` dénués de sens individuellement. C'est exactement ce que le test de
récupération a mis en évidence (`1cmt_fo_mm` : Vmax et Km dérivant ensemble sur neuf ordres de
grandeur, rapport constant ≈ 4).

Renvoie `(non_identifie::Bool, message)`."""
function _mm_saturation_expressed(model::NLMEModel, subjects::Vector{SubjectData},
                                  theta::Vector{Float64}; factor::Float64=3.0)
    ivmax = findfirst(==("Vmax"), model.param_names)
    ikm = findfirst(==("Km"), model.param_names)
    (ivmax === nothing || ikm === nothing) && return (false, "")
    km = theta[ikm]
    isfinite(km) || return (true, "Km non fini")
    cmax = 0.0
    for s in subjects, o in s.observations
        isfinite(o.dv) && (cmax = max(cmax, abs(o.dv)))
    end
    cmax > 0 || return (false, "")
    if km > factor * cmax
        ratio = km / cmax
        # Pas de `@sprintf` ici : `Printf` n'est pas importé dans ce module, et l'y ajouter pour un
        # message d'avertissement ferait payer une dépendance au noyau.
        r3(x) = round(x, sigdigits=3)
        return (true, "Km = $(r3(km)) depasse $(r3(ratio))x la concentration maximale observee " *
                      "($(r3(cmax))) : la saturation n est pas exprimee, donc seul le rapport " *
                      "Vmax/Km = $(r3(theta[ivmax] / max(km, SMALL))) est identifie -- Vmax et Km " *
                      "pris separement ne sont PAS interpretables")
    end
    return (false, "")
end

function _coordinate_optimize(f, x0::Vector{Float64}; maxiter::Int=80, step0::Float64=0.25)
    x = copy(x0)
    fx = f(x)
    step = fill(step0, length(x))
    for _ in 1:maxiter
        improved = false
        for j in eachindex(x)
            best_xj = x[j]
            best_fx = fx
            for dir in (-1.0, 1.0)
                xt = copy(x)
                xt[j] += dir * step[j]
                ft = f(xt)
                if isfinite(ft) && ft < best_fx
                    best_fx = ft
                    best_xj = xt[j]
                end
            end
            if best_fx < fx
                x[j] = best_xj
                fx = best_fx
                improved = true
            end
        end
        if !improved
            step .*= 0.5
            maximum(step) < 1e-4 && break
        end
    end
    return x, fx
end

"""Le conditionnement de la matrice de CORRÉLATION des estimations, INVARIANT D'ÉCHELLE.

⚠️ POURQUOI IL S'AJOUTE À `fim_condition_number` AU LIEU DE LE REMPLACER. Celui-là est
`cond(Symmetric(FIM))`, la FIM BRUTE. Elle est bâtie sur les sensibilités `∂ŷ/∂(raw, β)` où `raw`
est l'échelle LOG, donc elle est DÉJÀ largement invariante d'échelle pour les paramètres
structuraux — mais les β ne sont PAS en log, et sur un modèle en puissance il s'agit d'un exposant.
Mesuré le 2026-10-26 : `fim_condition_number` passe de 29,45 (sans covariable) à 1 306,49 (avec
`WT -> ka`), un facteur 44, et IMPOSSIBLE à imputer — colinéarité réelle ou échelle du β ? La
version sur la corrélation lève l'ambiguïté par construction, et GARDER LES DEUX permet de LIRE la
différence : un saut présent sur la brute et absent sur la corrélation est un effet d'échelle ;
présent sur les deux, une colinéarité.

Et un précédent était déjà consigné dans ce fichier : des RSE de 62,82 % sur CL et V avec un
conditionnement de 1,0 EXACT, quand la FIM linéarisée de nlmixr2 donnait 2,01 sur les mêmes données.
Ce nombre a donc déjà été pris en défaut d'information ; un seuil posé sur lui seul en hériterait.
C'est pourquoi le seuil d'admissibilité du propriétaire porte sur CETTE version.

Rend `NaN` plutôt qu'un nombre plausible quand la diagonale porte un zéro ou un non-fini : « je ne
sais pas » n'est pas « bien conditionné »."""
#: Le seuil d'admissibilité du propriétaire (2026-10-26). Nommé ici parce que le drapeau se pose
#: dans le noyau ; la règle, elle, le relit sous `SEUIL_COND_CORRELATION` côté pilier.
const SEUIL_COND_CORRELATION_NOYAU = 1000.0

function _cond_correlation(cov::AbstractMatrix{Float64})
    n = size(cov, 1)
    n == 0 && return NaN
    d = sqrt.(max.(diag(cov), 0.0))
    any(x -> !isfinite(x) || x <= SMALL, d) && return NaN
    R = Matrix{Float64}(undef, n, n)
    @inbounds for a in 1:n, b in 1:n
        R[a, b] = cov[a, b] / (d[a] * d[b])
    end
    any(!isfinite, R) && return NaN
    return try cond(Symmetric((R + R') ./ 2)) catch; Inf end
end

"""FIM DE POPULATION (marginale) — remplace la hessienne conditionnelle aux EBE.

POURQUOI CE CHANGEMENT
L'ancienne version prenait la hessienne de `_objective(..., eta_mean, ...)` : les η étaient TENUS
FIXES aux EBE, et `_objective` n'intègre pas sur les η (son argument `omega` était déclaré mais
jamais lu). Perturber θ sans laisser les effets individuels se réajuster rend l'objective très
pointue ⟹ hessienne énorme ⟹ SE minuscules. Mesuré : RSE de **0,007 à 0,06 %** sur théophylline et
warfarine — KA connu à cinq chiffres significatifs sur 12 sujets, ce qui est impossible.
C'est le même défaut que le bug E3 du moteur historique (commit `bb2db59`), dont la correction avait
gonflé les SE de CL ×3,95, V ×2,79, KA ×1,69.

CE QUI EST CALCULÉ MAINTENANT — la FIM de population FO/FOCE (Retout & Mentré), c'est-à-dire ce que
calculent PFIM/PopED, ce que Monolix approche stochastiquement, et **exactement la méthode que
nlmixr2 emploie sur nos jeux de référence** (`fit\$covMethod == "linFim"`, lu dans les RDS) :

    V_i  = Z_i · Ω · Z_iᵀ + Σ_i        Ω = Diagonal(variances IIV), Σ_i = Diagonal(var résiduelle)
    FIM  = Σ_i  G_iᵀ · V_i⁻¹ · G_i
    Cov  = FIM⁻¹                        ← PAS de facteur 2 : c'est une information de Fisher,
                                          pas la hessienne d'une déviance

⚠️ Le facteur `2.0` de l'ancienne version n'était PAS une erreur : `_obs_objective` renvoie
`log(var) + res²/var`, donc l'objective est sur l'échelle −2·logL et `cov = 2·H⁻¹` y était juste.
Il disparaît ici parce qu'on ne part plus d'une hessienne de déviance. Ne pas le « rétablir ».

`Z_i = ∂ŷ/∂η` n'est pas recalculé : le modèle s'écrit `raw_i = raw + effet_covariable + η`, donc
dériver par `raw` ou par `η` donne la même chose — le bloc structurel de `G_i` EST `Z_i`.

Portage de `fisher_se_g` (pillars/pillar_B_appjp/julia/src/pk_engine.jl), qui a déjà résolu ce
problème dans l'autre moteur."""
function _population_covariance(subjects, model::NLMEModel, raw::Vector{Float64},
                                betas::Vector{Float64}, covariate_effects::Vector{CovariateEffect},
                                cov_idx::Vector{Int}, eta_mean,
                                sigma_add::Float64, sigma_prop::Float64,
                                dt_max::Float64, residual_error::Symbol;
                                omega_matrix::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                                iiv_mask::Union{Nothing,Vector{Bool}}=nothing,
                                fd_step::Float64=1e-4)
    np = length(raw)
    nb = length(betas)
    nf = np + nb
    theta = _theta_from_raw(raw, model)
    nan_raw = fill(NaN, np)
    nan_beta = fill(NaN, nb)
    nan_raw_mat = fill(NaN, np, np)
    nan_fixed_mat = fill(NaN, nf, nf)
    nf == 0 && return nan_raw, nan_raw, nan_raw, nan_beta, nan_beta, nan_raw_mat,
                    nan_raw_mat, nan_fixed_mat, "empty_parameter_vector", NaN

    # ── Ω : variances IIV. Un paramètre sans effet aléatoire contribue une variance NULLE, il ne
    # ── disparaît pas de la FIM — il reste estimable au niveau population.
    om = zeros(np)
    if omega_matrix !== nothing
        for p in 1:min(np, size(omega_matrix, 1))
            o = Float64(omega_matrix[p, p])
            actif = iiv_mask === nothing || (p <= length(iiv_mask) && iiv_mask[p])
            om[p] = (actif && isfinite(o) && o > 0) ? o : 0.0
        end
    end

    hfd = fd_step
    FIM = zeros(nf, nf)
    n_used = 0
    for (i, subj) in enumerate(subjects)
        eta_i = eta_mean === nothing ? zeros(np) : collect(@view eta_mean[i, :])
        yhat_of(rp, bt) = _predict_subject_raw_cov(model, rp, bt, covariate_effects, cov_idx,
                                                   eta_i, subj; dt_max=dt_max)
        y0 = yhat_of(raw, betas)
        any(!isfinite, y0) && continue
        nt = length(y0)
        var = _residual_var(y0, sigma_add, sigma_prop, residual_error)

        # Sensibilités G_i = ∂ŷ/∂(raw, β), différences finies AVANT.
        G = zeros(nt, nf); ok = true
        for k in 1:np
            rp = copy(raw); rp[k] += hfd
            yk = yhat_of(rp, betas)
            if any(!isfinite, yk); ok = false; break; end
            @views G[:, k] = (yk .- y0) ./ hfd
        end
        ok || continue
        for k in 1:nb
            bt = copy(betas); bt[k] += hfd
            yk = yhat_of(raw, bt)
            if any(!isfinite, yk); ok = false; break; end
            @views G[:, np+k] = (yk .- y0) ./ hfd
        end
        ok || continue

        keep = [j for j in 1:nt if isfinite(var[j]) && var[j] > 0 && all(isfinite, @view G[j, :])]
        isempty(keep) && continue
        Gk = G[keep, :]
        # Z_i = ∂ŷ/∂η EST le bloc structurel de G : raw_i = raw + effet_cov + η.
        Zk = @view Gk[:, 1:np]

        V = Zk * Diagonal(om) * Zk'
        for (a, j) in enumerate(keep); V[a, a] += var[j]; end

        # V_i est SPD par construction ; le repli jitté évite de perdre le sujet en silence.
        sol = try
            cholesky(Symmetric(V)) \ Gk
        catch
            jit = 1e-10 * max(tr(V) / length(keep), 1.0)
            try Symmetric(V + jit * I(length(keep))) \ Gk catch; nothing end
        end
        sol === nothing && continue
        contrib = Gk' * sol
        all(isfinite, contrib) || continue
        FIM .+= contrib
        n_used += 1
    end

    n_used == 0 && return nan_raw, nan_raw, nan_raw, nan_beta, nan_beta, nan_raw_mat,
                          nan_raw_mat, nan_fixed_mat, "no_subject_contributed", NaN

    Fsym = Symmetric(FIM)
    fim_cond = try cond(Fsym) catch; Inf end
    status = "ok"
    # Ridge de Tikhonov proportionnel à la trace, UNIQUEMENT si la FIM est réellement mal
    # conditionnée. À la différence du plafonnement de valeurs propres qu'on remplace ici, il ne
    # peut pas transformer une FIM singulière en une covariance proportionnelle à l'identité —
    # c'est ce mécanisme qui produisait des RSE IDENTIQUES sur tous les paramètres (tobramycine
    # 62,82 % sur CL et V à 12 décimales, avec un conditionnement de 1,0 EXACT) alors que la FIM
    # linéarisée de nlmixr2 sur les mêmes données a un conditionnement de 2,01.
    ridge = 0.0
    if !isfinite(fim_cond) || fim_cond > 1e10
        ridge = 1e-6 * (tr(FIM) / max(nf, 1))
        status = "ridged"
    end
    cov_fixed = try
        inv(ridge > 0 ? Symmetric(FIM + ridge * I(nf)) : Fsym)
    catch
        try inv(Symmetric(FIM) + 1e-8 * I(nf)) catch; nothing end
    end
    # Échec = NaN, PAS un nombre plausible. Le consommateur doit voir « je ne sais pas ».
    cov_fixed === nothing && return nan_raw, nan_raw, nan_raw, nan_beta, nan_beta, nan_raw_mat,
                                   nan_raw_mat, nan_fixed_mat, "singular_fim", fim_cond
    cov_fixed = Symmetric((cov_fixed + cov_fixed') ./ 2) |> Matrix
    cov_raw = cov_fixed[1:np, 1:np]
    se_raw = sqrt.(max.(diag(cov_raw), 0.0))

    jac = [model.links[j] === :identity ? 1.0 : theta[j] for j in 1:np]
    J = Diagonal(jac)
    cov_theta = Matrix(J * cov_raw * J)
    cov_theta = Symmetric((cov_theta + cov_theta') ./ 2) |> Matrix
    se_theta = sqrt.(max.(diag(cov_theta), 0.0))
    # RSE sur l'échelle NATURELLE (convention Monolix) : pour un lien log, se_theta = θ·se_raw donc
    # rse = 100·se_raw. ⚠️ La colonne « %RSE » de nlmixr2 est sur l'échelle LOG (SE(logθ)/|logθ|) :
    # la cible opposable est 100 × la colonne SE, PAS la colonne %RSE.
    rse = 100 .* se_theta ./ max.(abs.(theta), SMALL)
    se_beta = nb == 0 ? Float64[] : sqrt.(max.(diag(cov_fixed[np+1:nf, np+1:nf]), 0.0))
    rse_beta = nb == 0 ? Float64[] : 100 .* se_beta ./ max.(abs.(betas), SMALL)
    return se_raw, se_theta, rse, se_beta, rse_beta, cov_raw, cov_theta, cov_fixed, status, fim_cond
end

function _posthoc_tables(subjects::Vector{SubjectData}, model::NLMEModel,
                         raw::Vector{Float64}, betas::Vector{Float64},
                         covariate_effects::Vector{CovariateEffect},
                         cov_idx::Vector{Int}, eta_mean,
                         omega_matrix::AbstractMatrix{<:Real},
                         iiv_mask::Vector{Bool},
                         sigma_add::Float64, sigma_prop::Float64,
                         dt_max::Float64, residual_error::Symbol)
    np = length(model.param_names)
    subject_ids = [s.id for s in subjects]
    individual_estimates = Dict{String,Any}[]
    residuals = Dict{String,Any}[]
    iwres_values = Float64[]

    for (i, subj) in enumerate(subjects)
        cov_shift = _covariate_shift(subj, covariate_effects, betas, cov_idx, np)
        raw_cov = raw .+ cov_shift
        eta_i = vec(eta_mean[i, :])
        theta_cov = _theta_from_raw(raw_cov, model)
        theta_i = _theta_from_raw(raw_cov .+ eta_i, model)
        pred = _predict_subject_raw_cov(model, raw, betas, covariate_effects, cov_idx,
                                        zeros(np), subj; dt_max=dt_max)
        ipred = _predict_subject_raw_cov(model, raw, betas, covariate_effects, cov_idx,
                                         eta_i, subj; dt_max=dt_max)
        var = _residual_var(ipred, sigma_add, sigma_prop, residual_error)
        push!(individual_estimates, Dict{String,Any}(
            "id" => subj.id,
            "eta" => Dict(model.param_names .=> eta_i),
            "theta" => Dict(model.param_names .=> theta_i),
            "theta_population_covariate" => Dict(model.param_names .=> theta_cov),
        ))
        for (j, obs) in enumerate(subj.observations)
            sd = sqrt(max(var[j], SMALL))
            res = obs.censored ? NaN : obs.dv - pred[j]
            ires = obs.censored ? NaN : obs.dv - ipred[j]
            iwres = obs.censored ? NaN : ires / sd
            isfinite(iwres) && push!(iwres_values, iwres)
            push!(residuals, Dict{String,Any}(
                "id" => subj.id,
                "time" => obs.time,
                "cmt" => obs.cmt,
                "dvid" => obs.dvid,
                "occasion" => obs.occasion,
                "dv" => obs.censored ? NaN : obs.dv,
                "censored" => obs.censored,
                "loq" => obs.loq,
                "uloq" => obs.uloq,
                "censoring" => string(obs.censoring),
                "pred" => pred[j],
                "ipred" => ipred[j],
                "res" => res,
                "ires" => ires,
                "iwres" => iwres,
            ))
        end
    end

    shrink_values = Float64[]
    eta_shrinkage = Dict{String,Float64}()
    for p in 1:np
        val = iiv_mask[p] && size(eta_mean, 1) > 1 ?
            1.0 - std(@view eta_mean[:, p]) / sqrt(max(omega_matrix[p, p], SMALL)) : NaN
        eta_shrinkage[model.param_names[p]] = val
        isfinite(val) && push!(shrink_values, val)
    end
    iwres_mean = isempty(iwres_values) ? NaN : mean(iwres_values)
    iwres_sd = length(iwres_values) <= 1 ? NaN : std(iwres_values)
    iwres_abs_median = isempty(iwres_values) ? NaN : median(abs.(iwres_values))
    iwres_frac_within_2 = isempty(iwres_values) ? NaN : mean(abs.(iwres_values) .<= 2.0)
    posthoc_diagnostics = Dict{String,Any}(
        "n_subjects" => length(subjects),
        "n_residual_records" => length(residuals),
        "eta_shrinkage" => eta_shrinkage,
        "eta_shrinkage_pct" => Dict(k => 100.0 * v for (k, v) in eta_shrinkage),
        "frac_shrinkage_under_30" => isempty(shrink_values) ? NaN : mean(shrink_values .< 0.30),
        "iwres_mean" => iwres_mean,
        "iwres_sd" => iwres_sd,
        "iwres_abs_median" => iwres_abs_median,
        "iwres_frac_within_2" => iwres_frac_within_2,
    )
    return subject_ids, individual_estimates, residuals, posthoc_diagnostics
end

function fit_saem(model::NLMEModel, subjects::Vector{SubjectData};
                  init::Union{Nothing,Dict{String,Float64}}=nothing,
                  iiv_mask::Union{Nothing,Vector{Bool}}=nothing,
                  iov_mask::Union{Nothing,Vector{Bool}}=nothing,
                  covariate_effects::Vector{CovariateEffect}=CovariateEffect[],
                  eta_init::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                  options::SAEMOptions=SAEMOptions())
    if iov_mask !== nothing && any(_resolve_iov_mask(model, iov_mask))
        # ⚠️ `eta_init` N'EST PAS PORTÉ PAR LE CHEMIN IOV, et on le DIT plutôt que de l'ignorer.
        # `_fit_saem_iov` tient son état sous une autre forme (η_patient + κ_occasion), donc un
        # départ matriciel à np colonnes n'y a pas de sens direct. Un argument accepté et ignoré est
        # le défaut qu'on a corrigé trois fois le 2026-10-24.
        eta_init === nothing ||
            error("`eta_init` n'est pas pris en charge sur le chemin IOV (`_fit_saem_iov`) : " *
                  "poser un départ d'η y demande de séparer η_patient et κ_occasion")
        # Même règle pour les K chaînes : écrites sur le chemin sans IOV seulement, donc refusées
        # ici plutôt qu'ignorées.
        _n_chaines_resolu(options, length(subjects)) == 1 ||
            error("K chaînes ($(_n_chaines_resolu(options, length(subjects)))) non prises en charge " *
                  "sur le chemin IOV (`_fit_saem_iov`)")
        return _fit_saem_iov(model, subjects; init=init, iiv_mask=iiv_mask,
                             iov_mask=iov_mask, covariate_effects=covariate_effects,
                             options=options)
    end
    options.residual_error in (:additive, :proportional, :combined) ||
        error("Unsupported residual error model: $(options.residual_error)")
    options.omega_structure in (:diagonal, :full) ||
        error("Unsupported omega structure: $(options.omega_structure)")
    options.iov_structure in (:diagonal, :full) ||
        error("Unsupported IOV structure: $(options.iov_structure)")
    rng = MersenneTwister(options.seed)
    np = length(model.param_names)
    iiv_mask_v = _resolve_iiv_mask(model, iiv_mask)
    active_iiv = findall(iiv_mask_v)
    cov_idx = _covariate_indices(model, covariate_effects)
    _validate_covariates(subjects, covariate_effects)
    nb = length(covariate_effects)
    beta_names = _beta_names(covariate_effects)
    raw = _auto_init(subjects, model)
    raw_lo, raw_hi = _raw_param_bounds(model)
    raw .= clamp.(raw, raw_lo, raw_hi)
    betas = zeros(nb)
    if init !== nothing
        for (i, p) in enumerate(model.param_names)
            haskey(init, p) && (raw[i] = _invlink(Float64(init[p]), model.links[i]))
        end
        for (k, b) in enumerate(beta_names)
            haskey(init, b) && (betas[k] = Float64(init[b]))
        end
    end
    N = length(subjects)
    eta = zeros(N, np)
    s1 = zeros(N, np)
    # ── LE DÉPART DE LA RECHERCHE DES MODES, POSABLE DE L'EXTÉRIEUR ──────────────────────────────
    # ⚠️ C'EST CE QUI MANQUAIT POUR RÉÉVALUER UNE ESTIMATION. La marginale finale part de `s1`
    # (ligne ~8838, 7ᵉ argument de `_marginal_objective`), et sous `evaluate_only` le moteur fait
    # ZÉRO itération : `s1` reste donc à zéro et la recherche de Newton part FROID. Mesuré par le
    # couloir MetaPK le 2026-10-25 sur un jeu de 170 sujets à 3 observations : OFV persisté
    # −720,4506 contre −313,6116 réévalué, soit 406,84 points, et 2,39 par sujet — l'ordre de
    # grandeur d'un mode qui a bougé, pas d'un terme de comptage (la pénalité du BIC était identique
    # des deux côtés). Sur des jeux à 10 observations et plus la postérieure est piquée, les deux
    # départs trouvent le même mode, et l'écart ne se voit pas : c'est pourquoi trois témoins sur
    # quatre passaient.
    # L'appelant qui a persisté `eta_map` (= `s1`) peut donc le reposer ici, et c'est le SEUL départ
    # qui reproduit l'appel de l'ajustement. `eta_laplace` (les modes) vaudrait mieux que zéro mais
    # ne reproduirait pas le site d'appel.
    if eta_init !== nothing
        size(eta_init) == (N, np) || error(
            "eta_init : dimensions $(size(eta_init)) pour $N sujet(s) et $np paramètre(s) — " *
            "un départ d'η se pose sujet par sujet, dans l'ORDRE des sujets chargés")
        all(isfinite, eta_init) || error("eta_init porte des valeurs non finies")
        s1 .= eta_init
        eta .= eta_init
    end
    # Ω ET σ S'INITIALISENT AUSSI, ET PAR LA MÊME PORTE QUE θ.
    #
    # Ils partaient de constantes : ω² = 0,04 pour chaque η, σ_add = 0,05 × médiane(y), σ_prop = 0,3.
    # Comparer deux moteurs sur un même jeu exige un init APPARIÉ (cap §10.2, portillon du 01/10) — et
    # un init qui couvre θ sans couvrir Ω n'est apparié qu'à moitié : sur la réplique Woillard, ω²
    # va de 0,06 à 0,36 selon le paramètre, loin du 0,04 uniforme.
    #
    # Pas de nouvel argument : les clés réservées `OM2_<PARAM>` (une VARIANCE), `SIGMA_ADD` et
    # `SIGMA_PROP` voyagent dans le `init` existant, donc de `--init` jusqu'ici sans qu'aucune
    # signature change. Une clé qui ne désigne aucun paramètre est refusée en amont (M0), là où les
    # noms sont connus : un init qui tombe dans le vide est le défaut que cette porte doit éviter.
    om_defaut = 0.04
    omega = [iiv_mask_v[p] ? om_defaut : 0.0 for p in 1:np]
    if init !== nothing
        for (i, pn) in enumerate(model.param_names)
            k = "OM2_" * uppercase(pn)
            if iiv_mask_v[i] && haskey(init, k)
                v = Float64(init[k])
                (isfinite(v) && v > 0) ||
                    error("init $k = $v : une variance d'effet aléatoire doit être finie et > 0")
                omega[i] = v
            end
        end
    end
    omega_matrix = Diagonal(omega) |> Matrix
    # Le dessin du pas M canonique, calculé UNE fois : les covariables d'un sujet ne changent pas
    # au fil des itérations, et le recalculer dans la boucle serait N×nb multiplications par
    # itération pour rien.
    Zcov, cov_cols = _design_covariables(subjects, covariate_effects, cov_idx, np)
    # Combien de pas M n'ont RIEN eu à optimiser numériquement (tous les paramètres à IIV). Un pas
    # qui ne fait rien doit se lire comme un choix, pas comme un oubli.
    _mstep_closed_form_only = 0
    s2m = zeros(N, np, np)
    for i in 1:N, p in 1:np
        iiv_mask_v[p] && (s2m[i, p, p] = omega[p])
    end
    y_all = [o.dv for s in subjects for o in s.observations if !o.censored && o.dv > 0]
    sigma_add = isempty(y_all) ? 0.1 : max(0.05 * median(y_all), 1e-4)
    sigma_prop = 0.3
    if init !== nothing
        if haskey(init, "SIGMA_ADD")
            v = Float64(init["SIGMA_ADD"])
            (isfinite(v) && v >= 0) || error("init SIGMA_ADD = $v : doit être fini et >= 0")
            sigma_add = v
        end
        if haskey(init, "SIGMA_PROP")
            v = Float64(init["SIGMA_PROP"])
            (isfinite(v) && v >= 0) || error("init SIGMA_PROP = $v : doit être fini et >= 0")
            sigma_prop = v
        end
    end
    prop_sd = [iiv_mask_v[p] ? 0.25 : 0.0 for p in 1:np]
    # UN flux par sujet, construit ICI et avancé d'une itération à l'autre — jamais resemé. La
    # graine de départ passe par `_graine_sujet`, qui brasse les bits ARITHMÉTIQUEMENT et non par
    # `hash` (instable d'une version de Julia à l'autre). Déterministe par sujet, donc indépendant
    # de l'ordonnanceur : c'est ce qui rend le résultat bit-identique quel que soit le nombre de
    # fils — et c'est CETTE propriété qui justifie le brassage, non une faiblesse supposée des
    # graines voisines de MersenneTwister, que la mesure n'a pas montrée.
    _rngs_sujets = [MersenneTwister(_graine_sujet(options.seed, i, 0)) for i in 1:N]
    # LES CHAÎNES 2..K : même départ que la chaîne 1, un flux PROPRE par sujet et par chaîne. Le
    # troisième argument négatif ne rencontre aucun flux existant : la chaîne 1 prend 0, les
    # appelants sans `rngs` prennent l'itération (≥ 1). La chaîne 1 reste `eta` et son flux, donc
    # K = 1 ne tire RIEN de plus et rend le noyau d'avant au bit.
    _K = _n_chaines_resolu(options, N)
    _eta_ch = [copy(eta) for _ in 2:_K]
    _rngs_ch = [[MersenneTwister(_graine_sujet(options.seed, i, -(c - 1))) for i in 1:N] for c in 2:_K]
    omega_prev_anneal = copy(diag(omega_matrix))   # recuit simulé sur Ω (cf. la boucle)
    total_acc = 0
    total_prop = 0
    # ── LES TROIS RÉGIMES DU BALAYAGE, COMPTÉS ET RENDUS AU JOURNAL ──────────────────────────
    # Mesurés AVANT d'être corrigés, sur deux jeux dont le jeu réel : 719 568 propositions, les
    # trois compteurs à ZÉRO (Woillard 584 784 ; 1cmt_lag_mm_Ffix_ss 134 784, les 2026-10-14).
    # C'est cette mesure qui rend la correction PROUVABLEMENT NEUTRE sur ce chemin, donc sans
    # rejeu — et c'est pourquoi les compteurs RESTENT : la neutralité se revérifie, elle ne se
    # retient pas. Un compte non nul dans un run futur dit que ce run-là n'est pas comparable.
    n_bord = 0; n_sent_cand = 0; n_sent_ancien = 0
    window_acc = 0
    window_prop = 0
    trace = Dict{String,Any}[]
    raw_prev = copy(raw)
    sigma_prev = [sigma_add, sigma_prop]
    last_objective = Inf
    last_objective_rel_change = Inf
    last_raw_drift = Inf
    # Par paramètre aussi : le maximum dit QUE le SAEM bouge encore, pas QUEL θ bouge. Sur
    # warfarin KA oscillait 0,54–1,83 avec la graine quand CL et V étaient justes à 1 % — un
    # verdict d'estimabilité par paramètre a besoin de la dérive de chacun.
    last_raw_drift_by_param = fill(Inf, length(model.param_names))
    last_sigma_rel_change = Inf
    stable_steps = 0
    converged = false
    # ⚠️ UNE VARIABLE PROPRE, QUI N'EST JAMAIS ÉCRASÉE. `converged` sert deux usages à la fois : il
    # dit que la règle d'arrêt a tiré, PUIS il est remis à `false` par trois conditions de qualité
    # (marginale non finie, Michaelis-Menten non identifié, paramètre en butée). Son complément
    # mélange donc « allé au bout de son budget » avec ces trois échecs, et M2 filtrait sa sélection
    # de structure là-dessus — mesuré le 2026-10-11. On sépare : ce drapeau-ci ne dit QUE « la règle
    # a tiré », et les autres faits sont publiés à côté.
    stopped_by_rule = false
    completed_iterations = 0

    # Le champ moyen par paramètre, collecté pendant le LISSAGE seulement : pendant le burn-in
    # γ = 1 et la récursion est CENSÉE dériver, donc y tester un point fixe n'aurait aucun sens.
    _mf_h = zeros(np)
    _mf_trace = [Float64[] for _ in 1:np]

    n_total = options.n_burnin + options.n_em
    # Horloge et drapeau du budget. Déclarés AVANT la boucle pour rester lisibles après elle : le
    # dépassement doit atteindre les diagnostics, sans quoi un ajustement tronqué serait rendu comme
    # un ajustement ordinaire — et son BIC comparé à celui d'un ajustement complet.
    _t_saem0 = time()
    _time_budget_hit = false
    _RATE_M2_BOLUS[] = 0
    _RATE_M1_BOLUS[] = 0
    # ── LE TRAVAIL D'ÉQUILIBRE DE LA BOUCLE EST PRÉLEVÉ ICI, OU IL EST PERDU ───────────────────
    # MESURÉ le 2026-10-25 (job 1701032, `f3_portee_ss_appels_2026-10-25.json`) : `ss_appels` tel
    # qu'il était publié NE VOYAIT PAS LE PAS E. Sur un MM × équilibre, faire varier `mh_per_iter`
    # de 1 à 24 — donc les propositions d'un facteur 12 puis 2 — le déplaçait de −12 % puis +6 %,
    # tandis qu'il suivait `marginal_newton_steps` à ~24 appels par pas. La cause, trouvée par le
    # couloir MetaPK et vérifiée ici : `reset_ss_compteurs!()` est appelé après la boucle et juste
    # avant la marginale, donc le pas E ÉMET bien ses appels — chemin partagé `_subject_logpost` →
    # `_predict_subject_raw_cov` → `predict_subject` — et ils sont EFFACÉS avant publication. Le
    # coût d'équilibre de la boucle est donc invisible dans CHAQUE ligne déjà produite : effacé,
    # pas absent. On le prélève par DIFFÉRENCE et non par une remise à zéro de plus — un `reset`
    # ici changerait ce que publient les lignes existantes, une différence ne change rien.
    _ss_av_boucle = ss_compteurs()
    for it in 1:n_total
        # ⚠️ LA BORNE EST TESTÉE EN TÊTE D'ITÉRATION, ET AUSSI À LA MAILLE DU SUJET plus bas. Un
        # test entre itérations seulement ne borne rien quand UNE itération tardive coûte plus de
        # deux minutes à elle seule — mesuré sur la tobramycine (97 sujets, `1cmt_lag_mm`) : le SAEM
        # s'est arrêté à 145 s pour un budget de 60 s, en six itérations. Il ratifie alors après
        # coup au lieu de borner.
        # LA BOUCLE S'ARRÊTE À 80 % DU BUDGET, LA VRAISEMBLANCE MARGINALE DISPOSE DU RESTE. Le budget
        # borne l'AJUSTEMENT, pas sa seule boucle : profilé le 2026-09-14, 99,6 % du temps d'un fit
        # pathologique était dans `_marginal_objective`, APRÈS la boucle, hors de tout contrôle.
        # Lui donner une échéance sur la même horloge ne suffisait pas : un SAEM coupé au budget
        # laissait zéro seconde à la marginale, qui rendait +Inf — et un ajustement borné, qui était
        # alors tenu pour ABOUTI (le SAEM est anytime), perdait son BIC (`fit_time_budget.jl`). D'où
        # la réserve. Un Laplace qui ne tient pas dans ses 20 % est signalé tronqué, pas tu.
        #
        # ⚠️ CE MOTIF EST PÉRIMÉ DEPUIS L22, ET PAS SEULEMENT PÉRIMÉ : IL EST INVERSÉ. Signalé par
        # le couloir MetaPK le 2026-10-31, vérifié ici en lisant la chaîne entière. Le `break`
        # ci-dessous pose `_time_budget_hit = true` ; et depuis L22, `objective` vaut `Inf` dès que
        # `_time_budget_hit && !_mode_deterministe()` (lignes 8220 et 9818, les deux chemins).
        # Donc la réserve DÉCLENCHE elle-même le verdict « non évalué », et les 20 % qu'elle garde
        # pour la marginale ne sont JAMAIS dépensés par la marginale sur un ajustement coupé. Elle
        # ne protège plus le BIC d'un ajustement borné : elle le lui retire, 20 % plus tôt.
        #
        # CE QU'ELLE FAIT ENCORE, ET QUI EST UNE QUESTION DE RÈGLE, PAS DE CODE. Son seul effet
        # mesurable aujourd'hui est de couper la boucle à 80 % au lieu de 100 % : un ajustement qui
        # aurait fini sa boucle entre 80 % et 100 % de son budget est déclaré non évalué, là où sans
        # la réserve il aurait fini puis payé sa marginale AU-DELÀ du budget. Les deux comportements
        # sont défendables et L22 a tranché pour « ce que l'horloge a coupé n'est pas évalué », ce qui
        # va dans le sens de la réserve. ON NE TOUCHE DONC À RIEN ICI : le motif est corrigé, le
        # choix des 80 % est une décision du couloir qui porte L22 et du propriétaire, pas un
        # nettoyage de commentaire. (B, 2026-10-31.)
        if options.max_seconds > 0 && !_mode_deterministe() &&
           (time() - _t_saem0) > _LOOP_SHARE_OF_BUDGET * options.max_seconds
            _time_budget_hit = true
            break
        end
        completed_iterations = it
        gamma = it <= options.n_burnin ? 1.0 : Float64(it - options.n_burnin)^(-options.gamma_exponent)
        # ── LE BALAYAGE MH, UNIFIÉ SUR `_em_balayage!` ET TRANCHÉ PAR SUJET ────────────────
        # La boucle en ligne qui était ici dupliquait la règle de `_em_balayage!`, et son propre
        # commentaire le redoutait : « deux variantes de la même règle divergeraient ». Elle est
        # remplacée par un appel à la variante déjà conçue pour le parallélisme : générateur PAR
        # SUJET ET PAR ITÉRATION (`_graine_sujet`), retours en SOMMES donc indépendants de l'ordre,
        # et aucun état partagé entre sujets.
        #
        # ⚠️ L'ÉCHANGE D'ORDRE DES BOUCLES (sujet dehors, balayage dedans) n'est équivalent qu'à
        # `prop_sd` FIXÉ. Vérifié ici et non présumé : l'adaptation est APRÈS la fermeture des
        # boucles et gardée par `it % proposal_adapt_every == 0`, donc `prop_sd` est constant sur
        # tout le bloc `mh_per_iter × N` d'une itération.
        #
        # ⚠️ ET LES TIRAGES NE SONT PLUS LES MÊMES : un générateur par sujet au lieu d'un
        # `MersenneTwister` partagé consommé en séquence. C'est ce qui rend le résultat indépendant
        # de l'ordonnanceur — donc BIT-IDENTIQUE à 1, 4, 8 ou 16 fils — au prix de ne plus
        # reproduire au bit les ajustements d'avant ce commit. `_graine_sujet` mélange
        # ARITHMÉTIQUEMENT (et non par `hash`, instable entre versions de Julia) ; le brassage de
        # Knuth qu'il applique est une PRÉCAUTION, pas la correction d'un défaut mesuré.
        _fils_mh, _base_mh = _marginal_fils_effectif(model)
        _nf_mh = (_fils_mh > 1 && N > 1) ? min(_fils_mh, N) : 1
        _tr_mh = _decouper_en_tranches(N, _nf_mh == 1 ? 1 : N)
        # Chaque chaîne balaie à θ, Ω, σ et `prop_sd` FIXÉS, avec son propre flux : les chaînes ne
        # partagent aucun état, et leurs comptes d'acceptation s'additionnent (l'adaptation lit un
        # TAUX, que K chaînes estiment mieux qu'une).
        for _c in 1:_K
        _eta_c = _c == 1 ? eta : _eta_ch[_c - 1]
        _rngs_c = _c == 1 ? _rngs_sujets : _rngs_ch[_c - 1]
        _res_mh = Vector{Any}(nothing, length(_tr_mh))
        @sync for (_t, _b) in enumerate(_tr_mh)
            Threads.@spawn begin
                _lo, _hi = _b
                _res_mh[_t] = _em_balayage!(view(_eta_c, _lo:_hi, :), view(subjects, _lo:_hi),
                    _lo:_hi, model, raw, betas, covariate_effects, cov_idx, omega_matrix,
                    iiv_mask_v, sigma_add, sigma_prop, options.dt_max, options.residual_error,
                    prop_sd, options.mh_per_iter, options.seed, it; rngs=_rngs_c)
            end
        end
        # Réduction dans l'ordre des tranches. Ce sont des sommes, donc l'ordre ne change rien au
        # total — on le fixe quand même, pour qu'un compteur ne dépende jamais de l'ordonnanceur.
        for _r in _res_mh
            total_prop += _r.n_prop; window_prop += _r.n_prop
            total_acc  += _r.n_acc;  window_acc  += _r.n_acc
            n_bord += _r.n_bord
            n_sent_cand += _r.n_sent_cand; n_sent_ancien += _r.n_sent_ancien
        end
        end
        if options.proposal_adapt_every > 0 && it <= options.n_burnin &&
           it % options.proposal_adapt_every == 0 && window_prop > 0
            win_accept = window_acc / window_prop
            if win_accept < 0.15
                prop_sd .*= 0.70
            elseif win_accept > 0.45
                prop_sd .*= 1.20
            end
            prop_sd .= clamp.(prop_sd, 0.02, 1.25)
            for p in 1:np
                iiv_mask_v[p] || (prop_sd[p] = 0.0)
            end
            window_acc = 0
            window_prop = 0
        end
        # ── LE CHAMP MOYEN, RAMASSÉ AU PASSAGE ────────────────────────────────────────────
        # `h_p = (1/N) Σᵢ (ηᵢₚ − s1ᵢₚ)` est l'incrément BRUT de la récursion, avant que γ ne le
        # rétrécisse. ⚠️ C'est lui qu'il faut, et non l'incrément APPLIQUÉ `γ·h` : avec γ = 1/it,
        # `γ·h` tend vers zéro par ARITHMÉTIQUE, que la récursion ait convergé ou non. Mesurer la
        # convergence sur l'incrément appliqué revient à mesurer la décroissance de γ — c'est
        # l'erreur que j'ai faite le 2026-10-11 en lisant la règle d'arrêt comme un point fixe, et
        # que le couloir O a corrigée.
        #
        # Ramassé DANS la boucle qui met à jour s1, donc sans passe supplémentaire : la somme se
        # fait avec la soustraction qui a lieu de toute façon.
        _h_somme = 0.0
        # K chaînes : la statistique reçoit la MOYENNE sur les chaînes de η et de ηη' (nlmixr2 :
        # `statphi11 += pas·(Statphi11/nmc − statphi11)`). À K = 1 la somme n'a qu'un terme et la
        # division par 1 est exacte : le noyau d'avant au bit.
        for i in 1:N
            for p in 1:np
                _e = eta[i, p]
                for _c in 1:_K-1; _e += _eta_ch[_c][i, p]; end
                _d = _e / _K - s1[i, p]
                iiv_mask_v[p] && (_mf_h[p] += _d)
                s1[i, p] += gamma * _d
            end
            for p in 1:np, q in 1:np
                _ee = eta[i, p] * eta[i, q]
                for _c in 1:_K-1; _ee += _eta_ch[_c][i, p] * _eta_ch[_c][i, q]; end
                s2m[i, p, q] += gamma * (_ee / _K - s2m[i, p, q])
            end
        end
        if it > options.n_burnin
            for p in 1:np
                push!(_mf_trace[p], _mf_h[p] / max(N, 1))
            end
        end
        fill!(_mf_h, 0.0)
        # ── LE PAS M DES EFFETS FIXES, EN FORME CLOSE (Kuhn & Lavielle 2005) ─────────────
        # Régression des statistiques suffisantes sur `[1, covariables]`, par paramètre à IIV :
        # l'ordonnée rejoint `raw`, les pentes rejoignent `betas`, et le nuage est centré sur ses
        # valeurs AJUSTÉES — donc Ω se calcule ci-dessous sur les résidus de cette régression.
        # Voir `_mstep_effets_fixes!` pour ce que ceci corrige : les β ne recevaient AUCUNE mise à
        # jour analytique et étaient laissés à une descente par coordonnées, qui les laissait à
        # mi-chemin de zéro. Sans covariable sur un paramètre, le dessin est `[1]` et le résultat
        # est EXACTEMENT la moyenne d'avant : bit-identique.
        # `omega_matrix` est passée : la pondération par Ω⁻¹ n'est pas décorative, et sans elle le
        # système ne serait juste que pour Ω diagonale (diff contre `saemix::mstep`, 2026-10-05).
        # `orphelins` = les effets posés sur un paramètre SANS IIV : rendus ici, confiés au pas
        # numérique plus bas. Les taire les laisserait à zéro, ce qui était le défaut.
        ajuste, orphelins = _mstep_effets_fixes!(raw, betas, s1, Zcov, cov_cols, iiv_mask_v;
                                                 omega=omega_matrix, rendre_orphelins=true)
        @inbounds for i in 1:N
            old_s1 = copy(@view s1[i, :])
            fi = @view ajuste[i, :]
            # La même comptabilité qu'avant, généralisée d'une constante `c` à une valeur ajustée
            # PAR SUJET : E[(η−f)(η−f)'] = E[ηη'] − f·s1' − s1·f' + f·f'. Avec `f ≡ c` on retombe
            # sur la formule précédente, ligne pour ligne.
            for p in 1:np, q in 1:np
                s2m[i, p, q] += fi[p] * fi[q] - fi[p] * old_s1[q] - old_s1[p] * fi[q]
            end
            for p in 1:np
                s1[i, p] -= fi[p]
            end
        end
        omega_hat = zeros(np, np)
        mu = [mean(@view s1[:, p]) for p in 1:np]
        for p in 1:np, q in 1:np
            omega_hat[p, q] = mean(@view s2m[:, p, q]) - mu[p] * mu[q]
        end
        if options.omega_structure === :full
            omega_matrix = zeros(np, np)
            if !isempty(active_iiv)
                omega_matrix[active_iiv, active_iiv] =
                    _project_spd(omega_hat[active_iiv, active_iiv])
            end
        else
            omega = [iiv_mask_v[p] ? max(omega_hat[p, p], 1e-5) : 0.0 for p in 1:np]
            omega_matrix = Diagonal(omega) |> Matrix
        end
        omega = diag(omega_matrix)
        # ── RECUIT SIMULÉ SUR Ω pendant le burn-in ────────────────────────────────────────
        # Sans lui, ω peut s'effondrer dès les premières itérations et ne jamais remonter : le
        # M-step pose ω = var(nuage d'η), un nuage étroit donne un ω petit, un ω petit rend le prior
        # étroit, donc le nuage reste étroit. La boucle est auto-entretenue et se termine sur le
        # plancher `max(·, 1e-5)`, soit un CV de 0,316 % — la valeur EXACTE mesurée pour V sur
        # théophylline (cible nlmixr2 : 11,0 %).
        #
        # Le remède est celui de Monolix : pendant le burn-in, on interdit à ω de DÉCROÎTRE plus vite
        # qu'un facteur τ par itération. Le prior reste assez large pour que l'échantillonneur puisse
        # proposer des η étendus et que les données expriment une préférence ; ω converge ensuite
        # vers ce que les données soutiennent, au lieu de tomber dans le premier minimum étroit.
        # La contrainte ne porte que sur la DÉCROISSANCE : ω peut monter librement, donc le recuit ne
        # peut pas empêcher un ω légitimement grand de l'être.
        # Aucun effet après le burn-in : à partir de là, l'approximation stochastique décide seule.
        if it <= options.n_burnin && options.omega_anneal_factor < 1.0
            for p in 1:np
                iiv_mask_v[p] || continue
                prev = p <= length(omega_prev_anneal) ? omega_prev_anneal[p] : 0.0
                prev > 0 && (omega[p] = max(omega[p], options.omega_anneal_factor * prev))
            end
            omega_matrix = Diagonal(omega) |> Matrix
        end
        omega_prev_anneal = copy(omega)
        if it % options.mstep_every == 0
            # ── L'ÉCHÉANCE ENTRE DANS LE PAS M ────────────────────────────────────────────────
            # Le contrôle en tête d'itération ne peut pas interrompre un pas M en cours, et UN pas
            # M — `mstep_maxiter` évaluations de l'objectif, chacune une résolution ODE par sujet —
            # dépasse à lui seul le plafond entier au point dégénéré d'une structure MM. Mesuré le
            # 2026-09-20 sur `2cmt_fo_mm_Ffix` (36 sujets, KB v6) : sous plafond de 1 800 s le
            # candidat tournait encore à 57 min, 98,9 % CPU, sur un nœud sain, moteur avec
            # l'échéance post-boucle ; sous plafond de 120 s, le profil mettait la masse dans
            # `_coordinate_optimize`. C'est la troisième porte vers l'ODE après la boucle E et la
            # marginale ; elle reçoit le même contrôle, par évaluation. Un pas M coupé laisse θ
            # tel quel — le SAEM est anytime, ce point est un point légitime — et la boucle sort
            # par le même chemin qu'un budget atteint en tête d'itération.
            _deadline_m = (options.max_seconds > 0 && !_mode_deterministe()) ?
                          _t_saem0 + _LOOP_SHARE_OF_BUDGET * options.max_seconds : Inf
            # ── CE QUI RESTE AU PAS NUMÉRIQUE, ET POURQUOI SI PEU ────────────────────────
            # Les paramètres à IIV et TOUS les β viennent d'être posés en forme close ci-dessus
            # (`_mstep_effets_fixes!`). Les ré-optimiser ici reviendrait à défaire une solution
            # analytique par une recherche axe-par-axe — c'est exactement la déviation du canon qui
            # laissait les β à mi-chemin de zéro. Ne reste donc que ce qui n'a PAS de forme close :
            # les paramètres SANS IIV, qu'un nuage d'effets aléatoires ne renseigne pas. Monolix et
            # saemix les traitent de la même façon, à part.
            #
            # Conséquence mesurable : quand TOUS les paramètres portent une IIV — le cas de la
            # réplique Woillard, cinq sur cinq — il ne reste RIEN à optimiser et le pas M ne résout
            # plus AUCUNE EDO. C'est la principale source du coût fixe de M0 (41 min mesurées, job
            # 1246138) qui disparaît, et il faudra le remesurer plutôt que l'annoncer.
            # CE QUI RESTE AU NUMÉRIQUE : les intercepts des paramètres SANS IIV, ET les β posés
            # sur eux (`orphelins`). C'est la partition de saemix — `ind.fix11` en forme close,
            # `ind.fix10` par `optim` — et ces β doivent y être : les oublier les laissait à zéro
            # en silence, le défaut même que ce correctif ferme.
            libres = [p for p in 1:np if !iiv_mask_v[p]]
            nl = length(libres)
            if isempty(libres) && isempty(orphelins)
                # Rien à faire : la forme close a tout posé. On garde la trace, parce qu'un pas M
                # qui ne fait rien doit se lire dans un journal comme un choix et non comme un oubli.
                _mstep_closed_form_only += 1
            else
                function nll(x)
                    time() > _deadline_m && throw(_DeadlinePassed())
                    rp = copy(raw)
                    bt = copy(betas)
                    for (j, pp) in enumerate(libres); rp[pp] = x[j]; end
                    for (j, kk) in enumerate(orphelins); bt[kk] = x[nl + j]; end
                    _objective(subjects, model, rp, bt, covariate_effects, cov_idx, s1,
                               omega, sigma_add, sigma_prop, options.dt_max, options.residual_error)
                end
                fixed0 = vcat(Float64[raw[pp] for pp in libres],
                              Float64[betas[kk] for kk in orphelins])
                xmin, fmin = try
                    _coordinate_optimize(nll, fixed0; maxiter=options.mstep_maxiter)
                catch e
                    e isa _DeadlinePassed || rethrow()
                    _time_budget_hit = true
                    (fixed0, Inf)                   # pas M abandonné : θ inchangé, sortie ci-dessous
                end
                _time_budget_hit && break
                if isfinite(fmin) && fmin <= nll(fixed0)
                    for (j, pp) in enumerate(libres)
                        raw[pp] = clamp(xmin[j], raw[pp] - 2.0, raw[pp] + 2.0)
                    end
                    for (j, kk) in enumerate(orphelins)
                        betas[kk] = xmin[nl + j]
                    end
                end
            end
            if true
                # Les bornes s'appliquent au vecteur COMPLET : la forme close a bougé les
                # paramètres à IIV, et une borne physique ne regarde pas d'où vient la valeur.
                # Borne ABSOLUE, en plus de la borne de dérive par itération : sans elle un paramètre
                # marche indéfiniment le long d'une crête plate de la vraisemblance (cf. Vmax/Km,
                # `PARAM_PHYS_BOUNDS`). Le clamp par itération ne l'en empêche pas, il le ralentit.
                raw .= clamp.(raw, raw_lo, raw_hi)
                # Les β sortent de la forme close : on les BORNE sur place, on ne les relit pas
                # d'un vecteur d'optimiseur qui ne les porte plus. La borne ±5 reste large — un
                # exposant de 5 est déjà non physique — et elle n'a jamais mordu sur les réplique
                # Woillard (|β| ≤ 1,5).
                nb > 0 && (betas .= clamp.(betas, -5.0, 5.0))
            end
            # ── σ : LES TROIS PHASES DU CANON (saemix 3.5, `R/main_mstep.R:96-134`) ──────────
            # NOTRE VERSION REMPLAÇAIT σ À CHAQUE PAS M, sans recuit, sans moyenne et sans partir du
            # σ courant. Conséquence mesurée le 2026-10-05 (job 1246517) : un σ_prop déclaré à 0,9
            # tombait à 2,13e-8 en DEUX itérations. saemix, lui, ne pourrait pas descendre sous
            # 0,9·0,97² = 0,847 sur le même budget.
            #
            # ⚠️ CETTE DÉVIATION N'EST PAS CRÉÉE PAR LE PAS M CANONIQUE — elle était MASQUÉE par
            # lui. L'ancien raffinement numérique de θ rendait les prédictions bonnes dès la
            # première itération, donc les résidus ne poussaient pas σ vers zéro. En retirant ce
            # raffinement (les paramètres à IIV n'en ont plus besoin, leur forme close les pose), le
            # correctif a DÉVOILÉ la déviation suivante. C'est la piste du couloir O, vérifiée sur
            # pièce avant d'écrire une ligne.
            #
            # Les trois phases, dans ses termes :
            #   `kiter <= nbiter.sa` (moitié du burn-in)  → `pres = max(pres·alpha.sa, ABres)`
            #   jusqu'à la fin du burn-in                 → `pres = ABres` (remplacement franc)
            #   après                                     → `pres += stepsize·(ABres - pres)`
            # `alpha.sa = 0,97` chez saemix ; on réutilise `omega_anneal_factor` (0,98 par défaut),
            # qui est le même recuit appliqué à Ω dans ce moteur — un seul réglage de recuit plutôt
            # que deux qui divergeraient.
            sa_cand, sp_cand = _estimate_residual_error(subjects, model, raw, betas,
                                                        covariate_effects, cov_idx, s1,
                                                        options.dt_max, options.residual_error;
                                                        courant=(sigma_add, sigma_prop))
            _n_sa = max(1, options.n_burnin ÷ 2)
            if it <= _n_sa && options.omega_anneal_factor < 1.0
                # Le PLANCHER décroissant : σ ne peut pas chuter plus vite que le recuit.
                sigma_add = max(sigma_add * options.omega_anneal_factor, sa_cand)
                sigma_prop = max(sigma_prop * options.omega_anneal_factor, sp_cand)
            elseif it <= options.n_burnin
                sigma_add, sigma_prop = sa_cand, sp_cand
            else
                # `gamma` est le pas d'approximation stochastique de cette itération, celui-là même
                # qui moyenne les statistiques suffisantes : σ suit la même horloge.
                sigma_add += gamma * (sa_cand - sigma_add)
                sigma_prop += gamma * (sp_cand - sigma_prop)
            end
            if it > options.n_burnin
                objective_now = _objective(subjects, model, raw, betas, covariate_effects, cov_idx,
                                           s1, omega, sigma_add, sigma_prop, options.dt_max,
                                           options.residual_error)
                last_raw_drift_by_param .= abs.(raw .- raw_prev)
                last_raw_drift = maximum(last_raw_drift_by_param)
                last_objective_rel_change = isfinite(last_objective) ?
                    abs(objective_now - last_objective) / max(abs(last_objective), 1.0) : Inf
                last_sigma_rel_change = maximum(abs.([sigma_add, sigma_prop] .- sigma_prev) ./
                                                max.(abs.(sigma_prev), SMALL))
                raw_prev .= raw
                sigma_prev .= [sigma_add, sigma_prop]
                last_objective = objective_now
                stable = last_raw_drift < options.convergence_tol &&
                         last_sigma_rel_change < 0.05 &&
                         (!isfinite(last_objective_rel_change) || last_objective_rel_change < 0.02)
                stable_steps = stable ? stable_steps + 1 : 0
                stable_steps >= options.convergence_window &&
                    (converged = true; stopped_by_rule = true; break)
            end
        end
        if it == 1 || it % options.trace_every == 0
            push!(trace, Dict{String,Any}(
                "iter" => it,
                "theta" => _theta_from_raw(raw, model),
                "omega" => copy(omega),
                "omega_matrix" => copy(omega_matrix),
                "omega_structure" => string(options.omega_structure),
                "sigma_add" => sigma_add,
                "sigma_prop" => sigma_prop,
                "acceptance" => total_acc / max(total_prop, 1),
                "proposal_sd" => copy(prop_sd),
                "residual_error" => string(options.residual_error),
                "stable_steps" => stable_steps,
                "beta_names" => copy(beta_names),
                "betas" => copy(betas),
                "objective" => _objective(subjects, model, raw, betas, covariate_effects, cov_idx,
                                          s1, omega, sigma_add, sigma_prop, options.dt_max,
                                          options.residual_error),
            ))
        end
    end

    # R1 — vraisemblance MARGINALE (Laplace) et non plus conditionnelle aux EBE. L'ancienne
    # `_objective` ne lisait jamais son argument `omega` : un modèle qui RÉDUIT Ω n'en tirait aucun
    # crédit, et comparer deux niveaux d'IIV comparait deux quantités hétérogènes.
    # La trace n'est collectée QUE sur demande : elle coûte N × na valeurs propres par ajustement,
    # et le KB en compte des milliers. Voir `_laplace_trace_demandee`.
    laplace_trace = _laplace_trace_demandee() ? Dict{String,Any}[] : nothing
    # Les compteurs de la superposition d'équilibre sont GLOBAUX : sans remise à zéro ici, un
    # second ajustement dans le même process publierait la somme des deux.
    # Le prélèvement AVANT la remise à zéro qui l'effacerait. Couvre de l'entrée de la boucle au
    # seuil de la marginale : la boucle SAEM et ce qui la suit immédiatement, ni la marginale ni
    # la FIM.
    _h_saem_fin = time()      # HORLOGE DE LECTURE (O, 2026-10-25) : fin de la boucle ; rien n'en dépend
    _ss_pas_e = (appels = ss_compteurs().appels - _ss_av_boucle.appels,
                 cycles = ss_compteurs().cycles - _ss_av_boucle.cycles,
                 non_converges = ss_compteurs().non_converges - _ss_av_boucle.non_converges)
    reset_ss_compteurs!()
    # Échéance ABSOLUE du fit : le budget compte depuis le début du SAEM, pas depuis la fin de la
    # boucle — sinon un fit qui a épuisé son budget dans la boucle en recevrait un second ici.
    # La marginale dispose d'au moins `max(20 % du budget, 10 s)` À PARTIR DE LA FIN DE LA BOUCLE :
    # relatif pour que le pathologique reste borné à ~budget, plancher pour qu'un petit budget
    # (1 s dans `fit_time_budget.jl`) ne lui laisse pas moins que sa compilation. Sans plancher, un
    # ajustement coupé au budget rendait +Inf, et le contrat anytime du SAEM ne tenait plus.
    _deadline = (options.max_seconds > 0 && !_mode_deterministe()) ?
                max(_t_saem0 + options.max_seconds,
                    time() + max((1 - _LOOP_SHARE_OF_BUDGET) * options.max_seconds, 10.0)) : Inf
    # Trois scalaires, toujours collectés — contrairement à `laplace_trace`, qui pèse un
    # enregistrement par sujet et n'est donc demandé qu'à la main. Voir la fin de
    # `_marginal_objective` pour ce que leur absence a laissé passer.
    _marg_resume = Dict{String,Any}()
    # L22 (d1) : une graine dont l'horloge a arrêté la boucle rend le candidat NON ÉVALUÉ (règle de validité
    # du 27/10) ; sa marginale ne serait lue par personne et c'était le dépassement le plus long. Objectif
    # +Inf, la convention du noyau pour une marginale tronquée. Sans coupure, rien ne change.
    objective, eta_laplace = (_time_budget_hit && !_mode_deterministe()) ? (Inf, zeros(size(s1))) :
                             _marginal_objective(subjects, model, raw, betas, covariate_effects,
                                                 cov_idx, s1, omega_matrix, iiv_mask_v,
                                                 sigma_add, sigma_prop, options.dt_max,
                                                 options.residual_error; trace=laplace_trace,
                                                 resume=_marg_resume, deadline=_deadline)
    _h_laplace_fin = time()
    _marginal_truncated = !isfinite(objective)
    if _marginal_truncated
        _time_budget_hit = true
        converged = false
    end
    # Les compteurs ont été remis à zéro juste avant l'appel ci-dessus : ce relevé EST la marginale
    # seule, et `ss_appels - ss_appels_marginal` donne la FIM, les erreurs-types et les tables
    # post-hoc sans un troisième prélèvement.
    _ss_marginal = ss_compteurs()
    nobs = sum(length(s.observations) for s in subjects)
    n_censored = count(o -> o.censored, (o for s in subjects for o in s.observations))
    n_censored_left = count(o -> o.censored && o.censoring === :left,
                            (o for s in subjects for o in s.observations))
    n_censored_right = count(o -> o.censored && o.censoring === :right,
                             (o for s in subjects for o in s.observations))
    n_censored_interval = count(o -> o.censored && o.censoring === :interval,
                                (o for s in subjects for o in s.observations))
    dvid_values = sort(unique([o.dvid for s in subjects for o in s.observations]))
    n_dvid = length(dvid_values)
    n_events = sum(length(s.events) for s in subjects)
    n_infusion_events = count(e -> _is_infusion(e) || _is_modeled_rate(e),
                              (e for s in subjects for e in s.events))
    n_reset_events = sum(length(s.reset_times) for s in subjects)
    theta_pop_final = _theta_from_raw(raw, model)
    ss_summary = _steady_state_input_summary(subjects, model, theta_pop_final)
    lag_summary = _lag_time_input_summary(subjects, model, theta_pop_final)
    cov_summary = _occasion_covariate_summary(subjects)
    omega_npar = _omega_npar_mask(iiv_mask_v, options.omega_structure)
    k = np + nb + omega_npar + _residual_error_npar(options.residual_error) +
        max(0, options.extra_bic_params)
    bic = objective + k * log(max(nobs, 1))
    if options.compute_se && !_marginal_truncated && time() <= _deadline
        se_raw, se_theta, rse_theta, se_beta, rse_beta, cov_raw, cov_theta, cov_fixed,
            cov_status, fim_cond =
            _population_covariance(subjects, model, raw, betas, covariate_effects, cov_idx,
                                   s1, sigma_add, sigma_prop, options.dt_max,
                                   options.residual_error;
                                   omega_matrix=omega_matrix, iiv_mask=iiv_mask_v)
    else
        se_raw = fill(NaN, np)
        se_theta = fill(NaN, np)
        rse_theta = fill(NaN, np)
        se_beta = fill(NaN, nb)
        rse_beta = fill(NaN, nb)
        cov_raw = fill(NaN, np, np)
        cov_theta = fill(NaN, np, np)
        cov_fixed = fill(NaN, np + nb, np + nb)
        cov_status = (options.compute_se && (_marginal_truncated || time() > _deadline)) ?
                     "skipped_time_budget" : "not_computed"
        fim_cond = NaN
    end
    cor_cond = _cond_correlation(cov_fixed)
    _h_fim_fin = time()
    # ── LES COMPTEURS DU BALAYAGE, AU JOURNAL ────────────────────────────────────────────────
    # ⚠️ Ils ne vont PAS dans le dict de diagnostics : celui-ci alimente `fit_feature_row_engine`,
    # la ligne de caractéristiques que XGBoost consomme, et le modèle est entraîné sur un jeu de
    # colonnes DONNÉ — y en ajouter n'est pas gratuit. Le journal suffit : ce qu'on veut est
    # pouvoir REVÉRIFIER la neutralité sur un run futur, pas la rendre à un consommateur.
    println("    [mh] propositions ", total_prop, " · refusées au bord |η|>", _ETA_BORNE, " : ",
            n_bord, " · candidat non évaluable : ", n_sent_cand,
            " · ancien non évaluable (sortie) : ", n_sent_ancien, " · ", Libc.strftime("%Y-%m-%dT%H:%M:%S", time()))
    flush(stdout)
    acceptance = total_acc / max(total_prop, 1)
    omega_min_eigen = _omega_min_eigen(omega_matrix, iiv_mask_v)
    omega_condition = _omega_condition_number(omega_matrix, iiv_mask_v)
    omega_max_abs_corr = _omega_corr_summary(omega_matrix, iiv_mask_v)
    warnings = String[]
    acceptance < 0.05 && push!(warnings, "Low MH acceptance; increase burn-in, reduce proposal scale, or improve initial parameters.")
    acceptance > 0.65 && push!(warnings, "High MH acceptance; posterior exploration may be too local.")
    !converged && push!(warnings, "SAEM stability criterion was not reached before max iterations.")
    # UN PARAMETRE BUTE N EST PAS UN PARAMETRE ESTIME. Le critere de stabilite ne regarde que la
    # derive INCREMENTALE : un parametre colle a sa borne ne bouge plus, donc il paraissait STABLE et
    # le fit se declarait convergé. C est ainsi que Vmax et Km, a 1e9 fois leur vraie valeur, sont
    # sortis avec `converged=true` (test de recuperation du 2026-07-27). Buter sur une borne
    # physique signale au contraire une NON-IDENTIFIABILITE : le drapeau doit le dire, pas la taire.
    # NON-IDENTIFIABILITE MICHAELIS-MENTEN : la condition qui compte vraiment.
    # Une borne numerique ne la capture pas (mesure : Vmax s arrete a 2e4 sans buter sur 1e5, donc
    # sans alerte). La condition est PHARMACOLOGIQUE : si Km depasse largement la concentration
    # observee, la saturation n est pas exprimee et seul Vmax/Km est identifie.
    _mm_flat, _mm_msg = _mm_saturation_expressed(model, subjects, _theta_from_raw(raw, model))
    if _mm_flat
        converged = false
        push!(warnings, "Michaelis-Menten not identified: " * _mm_msg)
    end
    _at_bound = _params_at_bound(raw, raw_lo, raw_hi, model.param_names)
    if !isempty(_at_bound)
        converged = false
        push!(warnings, "Fixed effects at physical bound (not identified): " *
                        join(_at_bound, ", ") * ". Estimates are not interpretable for these " *
                        "parameters; check design identifiability (for Michaelis-Menten, only the " *
                        "ratio Vmax/Km is identified when concentrations stay well below Km).")
    end
    cov_status != "ok" && cov_status != "not_computed" &&
        push!(warnings, "Population covariance status: $cov_status.")
    ss_summary["steady_state_status"] == "finite_backfill" &&
        push!(warnings, "Some steady-state events require finite backfill replay; increase ss_backfill or use an exact/iterative-supported regimen.")
    ss_summary["steady_state_status"] == "unresolved" &&
        push!(warnings, "Some steady-state model-estimated RATE events could not be resolved for diagnostics.")
    residual_rows, residual_summary = _residual_diagnostics(
        subjects, model, raw, betas, covariate_effects, cov_idx, s1, omega_matrix,
        sigma_add, sigma_prop, options.dt_max, options.residual_error,
    )
    curve_summary = _curve_shape_features(subjects)
    _h_vpc0 = time()
    vpc_records, vpc_summary, pcvpc_records, pcvpc_summary = options.vpc_differee ?
        (Dict{String,Any}[], merge(_empty_vpc_summary(options.vpc_nsim), Dict{String,Any}("vpc_status" => "differee")),
         Dict{String,Any}[], merge(_empty_pcvpc_summary(options.vpc_nsim), Dict{String,Any}("pcvpc_status" => "differee"))) :
        _vpc_diagnostics(
        subjects, model, raw, betas, covariate_effects, cov_idx, omega_matrix, iiv_mask_v,
        sigma_add, sigma_prop, options.dt_max, options.residual_error;
        seed=options.seed + 7919, nsim=options.vpc_nsim, deadline=_deadline,
    )
    _duree_vpc = options.vpc_differee ? nothing : time() - _h_vpc0
    options.vpc_differee || get(vpc_summary, "vpc_status", "ok") == "ok" ||
        push!(warnings, "VPC $(vpc_summary["vpc_status"]) : échéance du fit atteinte " *
                        "($(vpc_summary["vpc_n_subjects_done"])/$(length(subjects)) sujets simulés).")
    subject_ids, individual_estimates, residual_records, posthoc_diagnostics =
        _posthoc_tables(subjects, model, raw, betas, covariate_effects, cov_idx, s1,
                        omega_matrix, iiv_mask_v, sigma_add, sigma_prop, options.dt_max,
                        options.residual_error)
    cwres_by_key = Dict{Tuple{String,Float64,Int,Int,Int},Vector{Any}}()
    phase_by_key = Dict{Tuple{String,Float64,Int,Int,Int},Vector{Any}}()
    for row in residual_rows
        key = (String(row["id"]), Float64(row["time"]), Int(row["cmt"]),
               Int(get(row, "dvid", row["cmt"])), Int(get(row, "occasion", 1)))
        push!(get!(cwres_by_key, key, Any[]), row["cwres"])
        push!(get!(phase_by_key, key, Any[]), get(row, "phase", "unknown"))
    end
    # ⚠️ UNE CLÉ DUPLIQUÉE QUI MÉLANGE CENSURE ET NON-CENSURE NE S'APPARIE PAS PAR L'ORDRE.
    # La recherche ci-dessous est PAR CLÉ, donc un jeu de lignes différent entre les deux tables ne
    # décale rien : celle du CWRES itère un `keep` FILTRÉ (`obs.censored && continue`), celle des
    # enregistrements itère TOUTES les observations. L'ordre ne compte donc qu'À L'INTÉRIEUR d'une
    # clé dupliquée — et là il est juste par construction, les deux tables parcourant les sujets
    # puis les observations dans l'ordre d'index — SAUF si un membre de la clé est filtré hors du
    # `keep` et l'autre non, c'est-à-dire si la clé mélange censuré et non censuré. Alors le CWRES
    # survivant s'attacherait au PREMIER membre, qui n'est pas forcément le bon.
    # Mesuré le 2026-10-27 : sur les 17 jeux de la campagne, `monolix_warfarin` porte 4 clés
    # dupliquées (8 observations sur 251, toutes sur le sujet 9) et AUCUNE n'est mixte, ce fichier
    # n'ayant pas de colonne de censure ; zéro clé dupliquée sur 120 jeux du corpus v1. Le défaut
    # est donc LATENT, et on le rend VISIBLE au lieu de l'attendre : une absence déclarée vaut mieux
    # qu'un mauvais appariement silencieux (décision d'O, 27/10).
    # DEUX champs et non un drapeau à double sens : `cwres_cle_dupliquee` dit que la clé est
    # dupliquée — un consommateur peut écarter ces lignes — et `cwres = NaN` dit que l'appariement
    # a été refusé. Un seul drapeau pour les deux faits ne se lirait dans aucun des deux sens.
    cens_par_cle = Dict{Tuple{String,Float64,Int,Int,Int},Set{Bool}}()
    n_par_cle = Dict{Tuple{String,Float64,Int,Int,Int},Int}()
    for row in residual_records
        key = (String(row["id"]), Float64(row["time"]), Int(row["cmt"]),
               Int(get(row, "dvid", row["cmt"])), Int(get(row, "occasion", 1)))
        push!(get!(cens_par_cle, key, Set{Bool}()), Bool(get(row, "censored", false)))
        n_par_cle[key] = get(n_par_cle, key, 0) + 1
    end
    for row in residual_records
        key = (String(row["id"]), Float64(row["time"]), Int(row["cmt"]),
               Int(get(row, "dvid", row["cmt"])), Int(get(row, "occasion", 1)))
        vals = get(cwres_by_key, key, Any[])
        pvals = get(phase_by_key, key, Any[])
        dupliquee = get(n_par_cle, key, 1) > 1
        melange = dupliquee && length(get(cens_par_cle, key, Set{Bool}())) > 1
        row["cwres_cle_dupliquee"] = dupliquee ? 1 : 0
        row["cwres"] = melange ? NaN : (isempty(vals) ? NaN : popfirst!(vals))
        row["phase"] = isempty(pvals) ? "unknown" : popfirst!(pvals)
    end
    omega_param_names, omega_param_values, se_omega, rse_omega, omega_inference_status =
        _omega_inference(model.param_names, omega_matrix, options.omega_structure,
                         length(subjects), options.compute_se, iiv_mask_v)
    sigma_names, sigma_values, se_sigma, rse_sigma, sigma_inference_status =
        _sigma_inference(residual_records, sigma_add, sigma_prop,
                         options.residual_error, options.compute_se)
    fit_fields = Dict{String,Any}(
        "seed" => options.seed,
        "objective" => objective,
        "bic" => bic,
        "bic_parameter_count" => k,
        "n_observations" => nobs,
        "n_subjects" => length(subjects),
        "n_occasions" => length(subjects),
        "n_dvid" => n_dvid,
        "n_dose_events" => n_events,
        "n_infusion_events" => n_infusion_events,
        "n_reset_events" => n_reset_events,
        "steady_state_status" => ss_summary["steady_state_status"],
        "n_steady_state_events" => ss_summary["n_steady_state_events"],
        "n_steady_state_replace_events" => ss_summary["n_steady_state_replace_events"],
        "n_steady_state_additive_events" => ss_summary["n_steady_state_additive_events"],
        "n_steady_state_with_ii" => ss_summary["n_steady_state_with_ii"],
        "n_steady_state_infusion_events" => ss_summary["n_steady_state_infusion_events"],
        "n_steady_state_modeled_rate_events" => ss_summary["n_steady_state_modeled_rate_events"],
        "n_steady_state_iterative_eligible" => ss_summary["n_steady_state_iterative_eligible"],
        "n_steady_state_finite_backfill_only" => ss_summary["n_steady_state_finite_backfill_only"],
        "n_steady_state_unresolved" => ss_summary["n_steady_state_unresolved"],
        "ss_backfill_max" => ss_summary["ss_backfill_max"],
        "lag_time_status" => lag_summary["lag_time_status"],
        "has_lag_time" => lag_summary["has_lag_time"],
        "has_lag_parameter" => lag_summary["has_lag_parameter"],
        "n_lagged_dose_events" => lag_summary["n_lagged_dose_events"],
        "n_lag_time_events" => lag_summary["n_lag_time_events"],
        "n_lag_time_unresolved" => lag_summary["n_lag_time_unresolved"],
        "lag_time_max" => lag_summary["lag_time_max"],
        "n_censored" => n_censored,
        "n_censored_left" => n_censored_left,
        "n_censored_right" => n_censored_right,
        "n_censored_interval" => n_censored_interval,
        "residual_error" => string(options.residual_error),
        "residual_error_npar" => _residual_error_npar(options.residual_error),
        "sigma_add" => sigma_add,
        "sigma_prop" => sigma_prop,
        "omega_min_eigen" => omega_min_eigen,
        "omega_condition" => omega_condition,
        "omega_max_abs_corr" => omega_max_abs_corr,
        "iov_enabled" => false,
        "iov_structure" => string(options.iov_structure),
        "n_iov_active" => 0,
        "iov_npar" => 0,
        "iov_diag_max" => NaN,
        "iov_cv_median_pct" => NaN,
        "iov_cv_max_pct" => NaN,
        "iov_min_eigen" => NaN,
        "iov_condition" => NaN,
        "iov_max_abs_corr" => NaN,
        "covariance_status" => cov_status,
        "fim_condition_number" => fim_cond,
        "correlation_condition_number" => cor_cond,
        "acceptance" => acceptance,
        "converged" => converged,
        # Exposé comme diagnostic : le KB et l adjudicateur doivent pouvoir distinguer « non convergé
        # parce que le SAEM errait » de « non convergé parce que le parametre n est pas identifiable ».
        "params_at_bound" => _at_bound,
        "n_params_at_bound" => length(_at_bound),
        # Distinction que le KB et l adjudicateur doivent pouvoir faire : un MM non identifiable
        # n est pas un fit rate, c est un fit dont DEUX parametres sont confondus par le design.
        "mm_not_identified" => _mm_flat,
    )
    for (kcov, vcov) in cov_summary
        fit_fields[kcov] = vcov
    end
    xgb_features = _xgboost_features(fit_fields, model, theta_pop_final, omega,
                                     iiv_mask_v, se_theta, rse_theta, beta_names, betas, se_beta,
                                     rse_beta, omega_param_names, omega_param_values,
                                     se_omega, rse_omega, sigma_names, sigma_values,
                                     se_sigma, rse_sigma, cov_theta, residual_summary,
                                     curve_summary,
                                     options.vpc_differee ? Dict{String,Any}() : vpc_summary,
                                     options.vpc_differee ? Dict{String,Any}() : pcvpc_summary)
    _add_iov_xgboost_features!(xgb_features, String[], Float64[], Float64[], Float64[])
    _add_shrinkage_xgboost_features!(xgb_features, posthoc_diagnostics)
    diagnostics = Dict{String,Any}(
        "seed" => options.seed,
        # `nothing` par défaut : la clé EXISTE toujours, pour qu'un lecteur distingue « trace non
        # demandée » d'« une version du moteur qui l'ignore ». Voir `_laplace_trace_demandee`.
        "laplace_trace" => laplace_trace,
        # Un ajustement arrêté au budget reste un ajustement ABOUTI (le SAEM est anytime) : il est
        # rendu, MARQUÉ, et l'aval décide. Ce qu'il ne doit jamais être, c'est silencieux.
        "stopped_on_time_budget" => _time_budget_hit,
        "mode_horloge" => _mode_horloge(options.max_seconds),
        # ⚠️ LA LIGNE DÉCLARE SA CONCURRENCE. Les compteurs de pas de la marginale sont
        # accumulés depuis une boucle `Threads.@spawn` : ils étaient RACÉS avant ce commit, et
        # même corrigés, un lecteur ne peut juger un diagnostic de concurrence sans savoir sous
        # combien de fils il a été produit. Mesuré le 2026-10-25 : NI les lignes du corpus NI
        # les colonnes de KB v8 ne portaient cette information, et 14 des 22 sbatch donnaient
        # `-t 4` — la portée du sous-comptage sur les données existantes est donc
        # INCONNAISSABLE depuis les données. Même famille que « un JSON ne porte pas sa version
        # de code » : ici la ligne ne portait pas sa concurrence.
        "julia_threads" => Threads.nthreads(),
        # ⚠️ LE COMPTE EFFECTIF ET SA BASE, PAS LE PLAFOND DE L'OPÉRATEUR. Ce champ valait
        # `_marginal_fils()` évalué À L'EXPORT : depuis que la politique dépend du MODÈLE, ça
        # MENTIRAIT — un lecteur voyant 1 ne pourrait pas distinguer « l'opérateur l'a demandé » de
        # « la politique l'a décidé ». Condition posée avant d'écrire la politique.
        "marginal_threads" => _marginal_fils_effectif(model)[1],
        "marginal_threads_basis" => _marginal_fils_effectif(model)[2],
        # Les doses `RATE = -2` repliées sur un bolus faute de paramètre de durée :
        # un candidat ajusté sous ce repli est MAL SPÉCIFIÉ par construction, et
        # l'aval doit pouvoir le lire au lieu de le déduire du nom de la structure.
        "dosing_fallback_rate_m2" => _RATE_M2_BOLUS[],
        "dosing_fallback_rate_m1" => _RATE_M1_BOLUS[],
        # Vrai quand l'échéance a coupé la vraisemblance marginale APRÈS la boucle : l'OFV et le
        # BIC valent alors +Inf, et ce fit ne peut gagner aucun arbitrage. Distinct de
        # `stopped_on_time_budget` seul, qui dit que la BOUCLE a été coupée.
        "marginal_objective_truncated" => _marginal_truncated,
        "completed_iterations" => completed_iterations,
        # La charge BIC des constantes d'une expression réinsérée (0 hors ce cas) : un
        # consommateur doit voir ce qui a été facturé, pas seulement son effet sur le BIC.
        "bic_extra_params" => max(0, options.extra_bic_params),
        # ── LE TEST DE POINT FIXE DE LA RÉCURSION, PAR MOYENNES PAR LOTS ─────────────────────
        # À un point fixe, l'incrément BRUT `h = S_brut − s` est de moyenne nulle. Le z par lots le
        # teste sans modéliser l'autocorrélation (double : la chaîne MCMC et la récursion
        # elle-même), là où un z ordinaire diviserait l'erreur-type par un facteur trop grand et
        # rejetterait presque toujours le point fixe.
        #
        # ⚠️ DIAGNOSTIC SEUL. Il ne décide rien et n'entre dans aucun critère. Un |z| grand dit « la
        # récursion dérivait encore », ce qui renseigne sur le RUN, pas sur le modèle.
        #
        # Les DEUX variantes sont publiées : le premier lot porte la transition burn-in → lissage,
        # où la dérive est légitime, donc le garder biaise vers le rejet. L'écart entre les deux
        # mesure l'ampleur de cette transition, et c'est une information en soi.
        "meanfield_z" => Dict(model.param_names[p] => _champ_moyen_z(_mf_trace[p])[1]
                              for p in 1:np if iiv_mask_v[p]),
        "meanfield_z_premier_lot_garde" =>
            Dict(model.param_names[p] => _champ_moyen_z(_mf_trace[p];
                                                        rejeter_premier_lot=false)[1]
                 for p in 1:np if iiv_mask_v[p]),
        "meanfield_batches" => Dict(model.param_names[p] => _champ_moyen_z(_mf_trace[p])[2]
                                    for p in 1:np if iiv_mask_v[p]),
        "meanfield_batch_size" => Dict(model.param_names[p] => _champ_moyen_z(_mf_trace[p])[3]
                                       for p in 1:np if iiv_mask_v[p]),
        "meanfield_n_iterations" => Dict(model.param_names[p] => length(_mf_trace[p])
                                         for p in 1:np if iiv_mask_v[p]),
        # ── LES MODES CONDITIONNELS, QUI ÉTAIENT CALCULÉS PUIS JETÉS ─────────────────────────
        # ⚠️ `eta_map` DU `SAEMFit` N'EST PAS LE MODE : il reçoit `copy(s1)`, la statistique
        # suffisante de l'approximation stochastique. En évaluation seule (zéro itération) `s1` n'est
        # jamais mis à jour, donc `eta_map` ne contient que des ZÉROS — ce qu'un export d'EBE a
        # silencieusement produit le 2026-10-11 avant qu'on lise ses colonnes.
        #
        # Les vrais modes conditionnels sont `eta_laplace`, trouvés par la recherche de Newton et
        # rendus par `_marginal_objective`. Ils servaient à l'objectif puis disparaissaient. C'est la
        # troisième quantité calculée-puis-jetée de la journée, après `_mstep_closed_form_only` et
        # `completed_iterations`. La couche de découverte NN+PySR apprend SUR CES MODES : sans eux
        # elle n'a pas d'entrée.
        "eta_laplace" => eta_laplace,
        # ── LES CINQ FAITS QUE `converged` CONFONDAIT ────────────────────────────────────────
        # `converged = true` valait « la règle d'arrêt a tiré ET la marginale est finie ET MM est
        # identifié ET aucun paramètre ne bute ». Un consommateur ne pouvait lire NI laquelle de ces
        # conditions avait échoué, NI distinguer un ajustement allé au bout d'un ajustement raté. M2
        # filtrait son pool ET choisissait son niveau d'IIV de référence là-dessus (2026-10-11).
        #
        # ⚠️ ILS SONT ICI, DANS `diagnostics`, ET NON DANS `fit_fields` : c'est `diagnostics` que
        # l'adaptateur expose en `native_fit.diagnostics`. Posés d'abord à côté de
        # `params_at_bound`, ils étaient dans `fit_fields` — le résumé XGBoost — et un ajustement
        # réel les a rendus ABSENTS. Deux dictionnaires voisins ne sont pas le même destinataire.
        #
        # Non mutuellement exclusifs : un ajustement peut aller au bout ET buter. `converged` est
        # CONSERVÉ tel quel — Pillar C le lit (I-C4), et le changer est un changement de contrat
        # `B_TO_C`, pas un effet de bord.
        "stopped_by_rule" => stopped_by_rule,
        "completed_budget" => completed_iterations >= n_total,
        "at_bound" => !isempty(_at_bound),
        # ── LA SUPERPOSITION D'ÉQUILIBRE QUI N'A PAS CONVERGÉ, PUBLIÉE ──────────────────────
        # `_apply_iterative_generic_ss!` rend `converged`, et ses QUATRE appelants le jetaient : un
        # équilibre jamais atteint sortait EN SILENCE après 500 cycles. `ss_non_converges > 0` dit
        # qu'au moins un événement d'équilibre a été rendu SANS être un équilibre — donc que les
        # prédictions de ces sujets ne sont pas ce qu'elles prétendent. Mesuré le 2026-10-21 sur
        # `1cmt_lag_mm_Ffix` : aucune tolérance n'est atteinte, pas même 1e-3, à θ FAISABLE.
        # `ss_cycles_par_appel` est là pour le COÛT : le nombre de cycles rejoués gouverne le temps
        # du chemin numérique bien plus que les allocations.
        # ⚠️ PUBLIÉ PAR LES DEUX CHEMINS D'AJUSTEMENT (`fit_saem` ET `_fit_saem_iov`). Un champ
        # ajouté d'un seul côté est le défaut mesuré le 2026-10-04 sur `concentration_units` : le
        # consommateur reçoit l'un ou l'autre et ne peut pas savoir lequel.
        # ── TROIS ÉTAGES, NOMMÉS, PARCE QUE LA MÊME CLÉ EN DÉSIGNAIT DEUX SELON LE CHEMIN ──────
        # ⚠️ `ss_appels` NE COUVRE PAS LA MÊME CHOSE SUR LES DEUX CHEMINS, et rien sur la ligne ne
        # le disait : `_fit_saem_iov` remet à zéro à son ENTRÉE et ne le refait jamais, donc sa
        # valeur couvre tout l'ajustement, tandis que `fit_saem` remet à zéro avant la marginale,
        # donc la sienne couvre la marginale et ce qui la suit. Même famille exacte que
        # `concentration_units`, qu'un seul des deux producteurs passait (CLAUDE.md). Les clés
        # d'étage sont donc publiées par les DEUX chemins, et `ss_portee` nomme ce que couvre la
        # clé historique — on AJOUTE la déclaration, on ne change aucun nombre déjà publié.
        "ss_appels_pas_e" => _ss_pas_e.appels,
        "ss_non_converges_pas_e" => _ss_pas_e.non_converges,
        "ss_cycles_par_appel_pas_e" => _ss_pas_e.appels > 0 ?
            round(_ss_pas_e.cycles / _ss_pas_e.appels, digits=1) : nothing,
        "ss_appels_marginal" => _ss_marginal.appels,
        # ⚠️ LE COMPTE DE NON-CONVERGENCE *DE LA MARGINALE* ÉTAIT CALCULÉ PUIS JETÉ.
        # `_ss_marginal` porte `appels`, `cycles` ET `non_converges` sur LES DEUX chemins — par
        # différence sur le chemin IOV, en relevé absolu après remise à zéro sur `fit_saem` — et
        # seul `appels` était publié. Or c'est `non_converges` AU POINT FINAL qui décide si les
        # chiffres d'un ajustement se citent : un équilibre non atteint là veut dire que les
        # prédictions du modèle RETENU ne sont pas ce qu'elles prétendent, tandis qu'un compte non
        # nul sur le chemin d'optimisation peut n'être qu'un point d'essai (demande d'O, 27/10).
        # On AJOUTE la clé, on ne remet RIEN à zéro : ajouter un `reset` au chemin IOV changerait ce
        # que `ss_appels` y publie depuis le 2026-10-25, et la règle de ce fichier est qu'on ajoute
        # une déclaration sans changer un nombre déjà publié.
        "ss_non_converges_marginal" => _ss_marginal.non_converges,
        "ss_portee" => "marginale_et_apres",
        # ── LES HORLOGES DE LECTURE (O, 2026-10-25) ─────────────────────────────────────────────
        # Durées de CETTE graine, en secondes de mur, par phase : la queue de 7 h 06 de lag_mm-12 ne
        # se décomposait pas faute d'elles. Lues, jamais décisives : aucune décision n'en dépend,
        # donc le mode reproductible les tolère. Publiées par les DEUX chemins. `duree_vpc_s` vaut
        # `nothing` sous VPC différée ; `vpc_apres_coup!` la pose alors.
        "duree_saem_s" => _h_saem_fin - _t_saem0,
        "duree_laplace_s" => _h_laplace_fin - _h_saem_fin,
        "duree_fim_s" => _h_fim_fin - _h_laplace_fin,
        "duree_vpc_s" => _duree_vpc,
        "saem_n_chaines" => _K,
        "ss_appels" => ss_compteurs().appels,
        "ss_non_converges" => ss_compteurs().non_converges,
        "ss_cycles_par_appel" => ss_compteurs().appels > 0 ?
            round(ss_compteurs().cycles / ss_compteurs().appels, digits=1) : nothing,
        # ── LES MODES CONDITIONNELS NON TROUVÉS, PUBLIÉS ────────────────────────────────────
        # `marginal_truncated` ne dit que « l'objectif n'est pas fini ». Un ajustement dont les
        # modes conditionnels de 68 sujets sur 99 n'ont pas convergé, mais dont la somme est
        # finie, le laisse à `false` — et `bic_interpretable` en dépend. Le compte, l'effectif et
        # le plafond traversent donc jusqu'ici, pour qu'un consommateur puisse juger un BIC calculé
        # à des modes non trouvés au lieu de le prendre pour un BIC sain.
        # ⚠️ Ils ne CHANGENT encore aucune décision : coupler `bic_interpretable` à ce compte
        # déplacerait l'arbitrage de structure, et cela se décide à part.
        "marginal_modes_not_converged" => get(_marg_resume, "modes_non_converges", nothing),
        "marginal_n_subjects" => get(_marg_resume, "n_sujets", nothing),
        "marginal_newton_cap" => get(_marg_resume, "newton_cap", nothing),
        # La DISTRIBUTION du gradient et les MOTIFS de sortie : le compte seul est muet sur la
        # qualité des modes (mesuré le 18/10 — compte identique à deux plafonds, `max|g|∞` de
        # 0,206 à 9,95e-05). C'est ce couple-là qu'un consommateur doit lire.
        "marginal_grad_inf_median" => get(_marg_resume, "grad_inf_median", nothing),
        "marginal_grad_inf_q90" => get(_marg_resume, "grad_inf_q90", nothing),
        "marginal_grad_inf_max" => get(_marg_resume, "grad_inf_max", nothing),
        # Les comptes aux seuils qui DÉCIDENT : 1e-4 est le seuil de mode utilisable de la règle a′,
        # 1e-2 celui au-delà duquel un mode n'est plus un mode. Voir `_marginal_objective`.
        "marginal_modes_au_dessus_1e4" => get(_marg_resume, "modes_au_dessus_1e4", nothing),
        "marginal_modes_au_dessus_1e2" => get(_marg_resume, "modes_au_dessus_1e2", nothing),
        "marginal_n_grads_finis" => get(_marg_resume, "n_grads_finis", nothing),
        "marginal_mode_exit_reasons" => get(_marg_resume, "mode_exit_reasons", nothing),
        # Les trois genres de pas : un repli qui ne se compte pas ne se voit pas.
        "marginal_newton_steps" => get(_marg_resume, "pas_newton", nothing),
        "marginal_focei_variance_term" => get(_marg_resume, "terme_variance_focei", nothing),
        "marginal_ridge_steps" => get(_marg_resume, "pas_ridge", nothing),
        "marginal_gradient_fallbacks" => get(_marg_resume, "replis_gradient", nothing),
        "marginal_truncated" => _marginal_truncated,
        "mm_not_identified" => _mm_flat,
        # Dérivé, et c'est CE drapeau que M2 doit lire : « le NOMBRE de ce candidat est-il
        # interprétable ». AUCUN diagnostic de qualité (RSE, IWRES, VPC) n'y entre : ceux-là restent
        # au départage des ex æquo, où `_struct_gate_verdict` les documente — une VRAIE structure a
        # mesuré 0,784 de couverture VPC, donc un seuil diagnostique hors de la fenêtre d'ex æquo
        # peut rejeter la vérité.
        "bic_interpretable" => isempty(_at_bound) && !_marginal_truncated && !_mm_flat,
        "n_observations" => nobs,
        "n_subjects" => length(subjects),
        "n_occasions" => length(subjects),
        "dvid_values" => dvid_values,
        "n_dvid" => n_dvid,
        "has_multiple_dvid" => n_dvid > 1,
        "n_censored" => n_censored,
        "n_censored_left" => n_censored_left,
        "n_censored_right" => n_censored_right,
        "n_censored_interval" => n_censored_interval,
        "n_dose_events" => n_events,
        "n_infusion_events" => n_infusion_events,
        "n_reset_events" => n_reset_events,
        "steady_state_status" => ss_summary["steady_state_status"],
        "steady_state_summary" => ss_summary,
        "lag_time_status" => lag_summary["lag_time_status"],
        "lag_time_summary" => lag_summary,
        "n_steady_state_events" => ss_summary["n_steady_state_events"],
        "n_steady_state_replace_events" => ss_summary["n_steady_state_replace_events"],
        "n_steady_state_additive_events" => ss_summary["n_steady_state_additive_events"],
        "n_steady_state_with_ii" => ss_summary["n_steady_state_with_ii"],
        "n_steady_state_infusion_events" => ss_summary["n_steady_state_infusion_events"],
        "n_steady_state_modeled_rate_events" => ss_summary["n_steady_state_modeled_rate_events"],
        "n_steady_state_iterative_eligible" => ss_summary["n_steady_state_iterative_eligible"],
        "n_steady_state_finite_backfill_only" => ss_summary["n_steady_state_finite_backfill_only"],
        "n_steady_state_unresolved" => ss_summary["n_steady_state_unresolved"],
        "ss_backfill_max" => ss_summary["ss_backfill_max"],
        "residual_error" => string(options.residual_error),
        "residual_error_npar" => _residual_error_npar(options.residual_error),
        "omega_structure" => string(options.omega_structure),
        "iiv_mask" => Dict(model.param_names .=> iiv_mask_v),
        "iov_enabled" => false,
        "iov_structure" => string(options.iov_structure),
        "iov_mask" => Dict(model.param_names .=> fill(false, length(model.param_names))),
        "n_iiv_active" => count(identity, iiv_mask_v),
        "n_iov_active" => 0,
        "omega_npar" => omega_npar,
        "iov_npar" => 0,
        "omega_min_eigen" => omega_min_eigen,
        "omega_condition" => omega_condition,
        "omega_max_abs_corr" => omega_max_abs_corr,
        "iov_param_values" => Dict{String,Any}(),
        "iov_matrix" => zeros(length(model.param_names), length(model.param_names)),
        "iov_min_eigen" => NaN,
        "iov_condition" => NaN,
        "iov_max_abs_corr" => NaN,
        "se_iov" => Dict{String,Any}(),
        "rse_iov_pct" => Dict{String,Any}(),
        "iov_inference_status" => "not_enabled",
        "bic_parameter_count" => k,
        "n_covariate_effects" => nb,
        "occasion_covariate_summary" => cov_summary,
        "covariate_effects" => [Dict("covariate" => e.covariate, "parameter" => e.parameter,
                                     "beta_name" => e.beta_name, "center" => e.center,
                                     "scale" => e.scale) for e in covariate_effects],
        "betas" => Dict(beta_names .=> betas),
        "covariance_status" => cov_status,
        "omega_inference_status" => omega_inference_status,
        "sigma_inference_status" => sigma_inference_status,
        "fim_condition_number" => fim_cond,
        "correlation_condition_number" => cor_cond,
        "rse_theta_pct" => Dict(model.param_names .=> rse_theta),
        "rse_beta_pct" => Dict(beta_names .=> rse_beta),
        "omega_param_values" => Dict(omega_param_names .=> omega_param_values),
        "se_omega" => Dict(omega_param_names .=> se_omega),
        "rse_omega_pct" => Dict(omega_param_names .=> rse_omega),
        "sigma_values" => Dict(sigma_names .=> sigma_values),
        "se_sigma" => Dict(sigma_names .=> se_sigma),
        "rse_sigma_pct" => Dict(sigma_names .=> rse_sigma),
        "proposal_sd" => copy(prop_sd),
        "last_raw_drift" => last_raw_drift,
        "last_raw_drift_by_param" => Dict(model.param_names[p] => last_raw_drift_by_param[p]
                                          for p in eachindex(model.param_names)),
        "convergence_tol" => options.convergence_tol,
        "last_objective_rel_change" => last_objective_rel_change,
        "last_sigma_rel_change" => last_sigma_rel_change,
        "stable_steps" => stable_steps,
        "curve_features" => curve_summary,
        "vpc_summary" => vpc_summary,
        "vpc_diagnostics" => vpc_records,
        "pcvpc_summary" => pcvpc_summary,
        "pcvpc_diagnostics" => pcvpc_records,
        "residual_summary" => residual_summary,
        "residual_diagnostics_n" => length(residual_records),
        "residual_diagnostics" => residual_records,
        "xgboost_features" => xgb_features,
    )
    for (kdiag, vdiag) in posthoc_diagnostics
        diagnostics[kdiag] = vdiag
    end
    for (kdiag, vdiag) in residual_summary
        diagnostics[kdiag] = vdiag
    end
    # VPC différée : les compteurs GLOBAUX bruts tels que relevés ici, pour que `vpc_apres_coup!` y ajoute
    # ceux de ses propres prédictions — la VPC en ligne les incrémentait AVANT ce relevé (replis RATE=-2/-1,
    # appels, cycles et non-convergences d'équilibre ; `ss_cycles_par_appel` est un rapport arrondi, qu'on
    # ne recompose pas depuis lui-même). Clé privée, retirée par `vpc_apres_coup!`.
    options.vpc_differee && (diagnostics["_vpc_differee_compteurs"] = Dict{String,Int}(
        "appels" => ss_compteurs().appels, "cycles" => ss_compteurs().cycles,
        "non_converges" => ss_compteurs().non_converges, "m2" => _RATE_M2_BOLUS[], "m1" => _RATE_M1_BOLUS[]))
    return SAEMFit(model.name, model.param_names, copy(iiv_mask_v), copy(beta_names), copy(subject_ids),
                   theta_pop_final, copy(raw), copy(betas), copy(omega), copy(omega_matrix),
                   options.omega_structure, copy(se_raw), copy(se_theta), copy(rse_theta),
                   copy(se_beta), copy(rse_beta), copy(omega_param_names), copy(omega_param_values),
                   copy(se_omega), copy(rse_omega), copy(sigma_names), copy(sigma_values),
                   copy(se_sigma), copy(rse_sigma), copy(cov_raw), copy(cov_theta),
                   copy(cov_fixed), sigma_add, sigma_prop,
                   objective, bic, copy(s1), individual_estimates, residual_records,
                   acceptance, converged, trace, warnings, diagnostics)
end

"""VPC d'un ajustement ACHEVÉ sans IOV, identique au bit à celle que `fit_saem` calcule en ligne : même
générateur local (`MersenneTwister(options.seed + 7919)` dans `_vpc_diagnostics`), mêmes entrées (θ brut,
β, Ω, masque d'IIV, σ de l'ajustement), mêmes clés reposées dans le même ordre (les deux résumés, puis
leurs fusions dans les traits xgboost, comme `_xgboost_features`), et le delta des compteurs d'équilibre
de ses propres prédictions ajouté à ceux que l'ajustement a relevés. Sert le levier (b) : la VPC d'une
graine que le multistart va JETER n'est pas calculée. `options` est celui de la graine (sa graine
comprise) ; sans effet si la VPC n'a pas été différée. Aucune échéance : aucune horloge ne décide d'un
résultat (O). Le chemin IOV garde sa VPC en ligne."""
function vpc_apres_coup!(fit::SAEMFit, model::NLMEModel, subjects::Vector{SubjectData};
                         options::SAEMOptions, covariate_effects::Vector{CovariateEffect}=CovariateEffect[])
    d = fit.diagnostics
    get(get(d, "vpc_summary", Dict{String,Any}()), "vpc_status", "") == "differee" || return fit
    cov_idx = _covariate_indices(model, covariate_effects)
    c = pop!(d, "_vpc_differee_compteurs")
    a0, y0, n0 = ss_compteurs().appels, ss_compteurs().cycles, ss_compteurs().non_converges
    m20, m10 = _RATE_M2_BOLUS[], _RATE_M1_BOLUS[]
    _h_vpc0 = time()
    vr, vs, pr, ps = _vpc_diagnostics(subjects, model, fit.raw_pop, fit.betas, covariate_effects, cov_idx,
                                      fit.omega_matrix, fit.iiv_mask, fit.sigma_add, fit.sigma_prop,
                                      options.dt_max, options.residual_error;
                                      seed=options.seed + 7919, nsim=options.vpc_nsim)
    d["duree_vpc_s"] = time() - _h_vpc0
    d["vpc_summary"] = vs
    d["vpc_diagnostics"] = vr
    d["pcvpc_summary"] = ps
    d["pcvpc_diagnostics"] = pr
    x = d["xgboost_features"]
    x["vpc_coverage"] = get(vs, "vpc_coverage_90", NaN)
    x["pcvpc_coverage"] = get(ps, "pcvpc_coverage_90", NaN)
    for (k, v) in vs; x[k] = v; end
    for (k, v) in ps; x[k] = v; end
    appels = c["appels"] + ss_compteurs().appels - a0
    cycles = c["cycles"] + ss_compteurs().cycles - y0
    d["ss_appels"] = appels
    d["ss_non_converges"] = c["non_converges"] + ss_compteurs().non_converges - n0
    d["ss_cycles_par_appel"] = appels > 0 ? round(cycles / appels, digits=1) : nothing
    d["dosing_fallback_rate_m2"] = c["m2"] + _RATE_M2_BOLUS[] - m20
    d["dosing_fallback_rate_m1"] = c["m1"] + _RATE_M1_BOLUS[] - m10
    return fit
end

# `vpc_differee` se pose ICI, et nulle part ailleurs : c'est l'UNIQUE site de recopie des options, et
# un second (dans l'adaptateur) serait le mécanisme qui a perdu extra_bic_params, max_seconds et
# omega_anneal_factor. Avec `seed = options.seed`, la fonction rend `options` au bit (test du re-semage) :
# le multistart y route donc TOUTES ses graines, la première comprise (B, 2026-10-25).
function _options_with_seed(options::SAEMOptions, seed::Int; vpc_differee::Bool=options.vpc_differee,
                            max_seconds::Float64=options.max_seconds)
    return SAEMOptions(
        n_burnin=options.n_burnin,
        n_em=options.n_em,
        mh_per_iter=options.mh_per_iter,
        seed=seed,
        gamma_exponent=options.gamma_exponent,
        mstep_every=options.mstep_every,
        mstep_maxiter=options.mstep_maxiter,
        dt_max=options.dt_max,
        trace_every=options.trace_every,
        proposal_adapt_every=options.proposal_adapt_every,
        convergence_window=options.convergence_window,
        convergence_tol=options.convergence_tol,
        residual_error=options.residual_error,
        omega_structure=options.omega_structure,
        iov_structure=options.iov_structure,
        compute_se=options.compute_se,
        vpc_nsim=options.vpc_nsim,
        # ⚠️ CES DEUX-LÀ ÉTAIENT PERDUS AU RE-SEMAGE : chaque réplique du multistart repartait sur
        # les valeurs PAR DÉFAUT. Pour `omega_anneal_factor` la défaillance était invisible (la
        # valeur par défaut est la même) ; pour le budget elle ne l'aurait pas été — cinq répliques
        # sans borne là où on croyait en avoir posé une.
        omega_anneal_factor=options.omega_anneal_factor,
        # L22 (2026-10-30) : l'appelant peut BORNER ce budget par le temps qui reste au candidat ; par
        # défaut il est recopié tel quel, comme avant.
        max_seconds=max_seconds,
        # ⚠️ ET CELUI-CI L'ÉTAIT ENCORE (MetaPK, 2026-10-25) : les graines 2 et 3 repartaient avec ZÉRO
        # paramètre de pénalité BIC supplémentaire. Inerte tant que le multistart gardait la graine 1 ;
        # depuis que la sélection compare les BIC (32695364), la graine 1 payait la charge des
        # constantes découvertes (`reinsert_discovered.jl`, extra_bic_params=charge) et les autres non :
        # la sélection les favorisait, et le BIC rendu perdait la pénalité qu'il devait porter.
        extra_bic_params=options.extra_bic_params,
        vpc_differee=vpc_differee,
        n_chaines=options.n_chaines,
        min_sujets_chaines=options.min_sujets_chaines,
    )
end

function fit_saem_replicates(model::NLMEModel, subjects::Vector{SubjectData};
                             seeds::Vector{Int}=[2026, 2027, 2028],
                             init::Union{Nothing,Dict{String,Float64}}=nothing,
                             iiv_mask::Union{Nothing,Vector{Bool}}=nothing,
                             iov_mask::Union{Nothing,Vector{Bool}}=nothing,
                             covariate_effects::Vector{CovariateEffect}=CovariateEffect[],
                             options::SAEMOptions=SAEMOptions())
    isempty(seeds) && error("At least one seed is required")
    fits = SAEMFit[]
    for seed in seeds
        push!(fits, fit_saem(model, subjects; init=init, iiv_mask=iiv_mask,
                             iov_mask=iov_mask,
                             covariate_effects=covariate_effects,
                             options=_options_with_seed(options, seed)))
    end
    converged_fits = [f for f in fits if f.converged]
    candidates = isempty(converged_fits) ? fits : converged_fits
    best = candidates[argmin([f.objective for f in candidates])]
    theta_rsd_pct = Dict{String,Float64}()
    for (j, p) in enumerate(model.param_names)
        vals = [f.theta_pop[j] for f in fits if isfinite(f.theta_pop[j])]
        theta_rsd_pct[p] = length(vals) <= 1 ? 0.0 : 100 * std(vals) / max(abs(mean(vals)), SMALL)
    end
    beta_rsd_pct = Dict{String,Float64}()
    for (j, b) in enumerate(best.beta_names)
        vals = [f.betas[j] for f in fits if j <= length(f.betas) && isfinite(f.betas[j])]
        beta_rsd_pct[b] = length(vals) <= 1 ? 0.0 : 100 * std(vals) / max(abs(mean(vals)), SMALL)
    end
    diagnostics = Dict{String,Any}(
        "n_replicates" => length(fits),
        "n_converged" => length(converged_fits),
        "selected_seed" => best.diagnostics["seed"],
        "theta_rsd_pct" => theta_rsd_pct,
        "beta_rsd_pct" => beta_rsd_pct,
        "objectives" => [f.objective for f in fits],
        "acceptance" => [f.acceptance for f in fits],
    )
    return (best=best, fits=fits, diagnostics=diagnostics)
end

function write_fit_json(path::AbstractString, fit::SAEMFit)
    payload = Dict{String,Any}(
        "clinical_use" => false,
        "research_poc_only" => true,
        "model" => fit.model_name,
        "residual_error" => get(fit.diagnostics, "residual_error", "unknown"),
        "subject_ids" => fit.subject_ids,
        "dvid_values" => get(fit.diagnostics, "dvid_values", Int[]),
        "parameters" => Dict(fit.param_names .=> fit.theta_pop),
        "iiv_mask" => Dict(fit.param_names .=> fit.iiv_mask),
        "betas" => Dict(fit.beta_names .=> fit.betas),
        "covariate_effects" => get(fit.diagnostics, "covariate_effects", Any[]),
        "se_theta" => Dict(fit.param_names .=> fit.se_theta),
        "rse_theta_pct" => Dict(fit.param_names .=> fit.rse_theta_pct),
        "se_beta" => Dict(fit.beta_names .=> fit.se_beta),
        "rse_beta_pct" => Dict(fit.beta_names .=> fit.rse_beta_pct),
        "omega_param_values" => Dict(fit.omega_param_names .=> fit.omega_param_values),
        "se_omega" => Dict(fit.omega_param_names .=> fit.se_omega),
        "rse_omega_pct" => Dict(fit.omega_param_names .=> fit.rse_omega_pct),
        "sigma_values" => Dict(fit.sigma_names .=> fit.sigma_values),
        "se_sigma" => Dict(fit.sigma_names .=> fit.se_sigma),
        "rse_sigma_pct" => Dict(fit.sigma_names .=> fit.rse_sigma_pct),
        "covariance_theta" => fit.covariance_theta,
        "covariance_fixed" => fit.covariance_fixed,
        "covariance_status" => get(fit.diagnostics, "covariance_status", "unknown"),
        "omega_var" => Dict(fit.param_names .=> fit.omega),
        "omega_structure" => string(fit.omega_structure),
        "omega_matrix" => fit.omega_matrix,
        "omega_max_abs_corr" => get(fit.diagnostics, "omega_max_abs_corr", nothing),
        "omega_cv_pct" => Dict(fit.param_names .=> (sqrt.(max.(fit.omega, 0.0)) .* 100)),
        "iov_enabled" => get(fit.diagnostics, "iov_enabled", false),
        "iov_structure" => get(fit.diagnostics, "iov_structure", "diagonal"),
        "iov_mask" => get(fit.diagnostics, "iov_mask", Dict{String,Any}()),
        "iov_param_values" => get(fit.diagnostics, "iov_param_values", Dict{String,Any}()),
        "iov_matrix" => get(fit.diagnostics, "iov_matrix", Any[]),
        "iov_min_eigen" => get(fit.diagnostics, "iov_min_eigen", nothing),
        "iov_condition" => get(fit.diagnostics, "iov_condition", nothing),
        "iov_max_abs_corr" => get(fit.diagnostics, "iov_max_abs_corr", nothing),
        "se_iov" => get(fit.diagnostics, "se_iov", Dict{String,Any}()),
        "rse_iov_pct" => get(fit.diagnostics, "rse_iov_pct", Dict{String,Any}()),
        "iov_inference_status" => get(fit.diagnostics, "iov_inference_status", "unknown"),
        "sigma_add" => fit.sigma_add,
        "sigma_prop" => fit.sigma_prop,
        "objective_internal" => fit.objective,
        "bic_internal" => fit.bic,
        "acceptance" => fit.acceptance,
        "converged" => fit.converged,
        "fit_converged" => fit.converged,
        "covariance_converged" => get(fit.diagnostics, "covariance_status", "unknown") == "ok",
        "covariance_usable" => get(fit.diagnostics, "covariance_status", "unknown") in ("ok", "projected_spd"),
        "diagnostics_converged" => get(get(fit.diagnostics, "xgboost_features", Dict{String,Any}()),
                                       "diagnostics_converged", 0) == 1,
        "fim_condition_number" => get(fit.diagnostics, "fim_condition_number", nothing),
        "correlation_condition_number" => get(fit.diagnostics, "correlation_condition_number", nothing),
        "eta_map" => fit.eta_map,
        "eta_shrinkage" => get(fit.diagnostics, "eta_shrinkage", Dict{String,Any}()),
        "eta_shrinkage_pct" => get(fit.diagnostics, "eta_shrinkage_pct", Dict{String,Any}()),
        "individual_estimates" => fit.individual_estimates,
        "residuals" => fit.residuals,
        "residual_diagnostics" => get(fit.diagnostics, "residual_diagnostics", Any[]),
        "residual_summary" => get(fit.diagnostics, "residual_summary", Dict{String,Any}()),
        "curve_features" => get(fit.diagnostics, "curve_features", Dict{String,Any}()),
        "vpc_summary" => get(fit.diagnostics, "vpc_summary", Dict{String,Any}()),
        "vpc_diagnostics" => get(fit.diagnostics, "vpc_diagnostics", Any[]),
        "pcvpc_summary" => get(fit.diagnostics, "pcvpc_summary", Dict{String,Any}()),
        "pcvpc_diagnostics" => get(fit.diagnostics, "pcvpc_diagnostics", Any[]),
        "xgboost_features" => get(fit.diagnostics, "xgboost_features", Dict{String,Any}()),
        "occasion_covariate_summary" => get(fit.diagnostics, "occasion_covariate_summary", Dict{String,Any}()),
        "lag_time_status" => get(fit.diagnostics, "lag_time_status", "unknown"),
        "lag_time_summary" => get(fit.diagnostics, "lag_time_summary", Dict{String,Any}()),
        "steady_state_status" => get(fit.diagnostics, "steady_state_status", "unknown"),
        "steady_state_summary" => get(fit.diagnostics, "steady_state_summary", Dict{String,Any}()),
        "diagnostics" => fit.diagnostics,
        "trace" => fit.trace,
        "warnings" => fit.warnings,
    )
    mkpath(dirname(path))
    open(path, "w") do io
        write(io, _json(payload))
        write(io, "\n")
    end
    return payload
end

function _json(x)
    if x === nothing
        return "null"
    elseif x isa Bool
        return x ? "true" : "false"
    elseif x isa Number
        return isfinite(Float64(x)) ? string(x) : "null"
    elseif x isa AbstractString
        return "\"" * replace(x, "\\" => "\\\\", "\"" => "\\\"") * "\""
    elseif x isa AbstractMatrix
        return "[" * join((_json(collect(x[i, :])) for i in 1:size(x, 1)), ",") * "]"
    elseif x isa AbstractVector
        return "[" * join((_json(v) for v in x), ",") * "]"
    elseif x isa AbstractDict
        parts = String[]
        for k in sort(collect(keys(x)); by=string)
            push!(parts, _json(string(k)) * ":" * _json(x[k]))
        end
        return "{" * join(parts, ",") * "}"
    else
        return _json(string(x))
    end
end

end
