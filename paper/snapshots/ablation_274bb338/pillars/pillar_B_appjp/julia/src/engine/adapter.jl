# ─────────────────────────────────────────────────────────────────────────────
# engine/adapter.jl — LE CONTRAT DE MOTEUR.
#
# POURQUOI
# La couche de décision (M0→M10) ne doit JAMAIS appeler un moteur SAEM en direct. Sans contrat,
# chaque changement de moteur réécrit le Pilier B — et c'est exactement la dérive consignée au §2 du
# roadmap. Deux moteurs coexistent :
#
#   · `LegacyAppJPEngine`  — `pillars/pillar_B_appjp/julia` (pk_engine.jl). Couplé au pipeline, mais
#     c'est le seul qui possède AUJOURD'HUI : RSE/FIM, IOV, état d'équilibre, les 16 structures.
#     Il reste donc le moteur de PRODUCTION tant que la parité n'est pas MESURÉE.
#   · `SaemUDEEngine`      — `engines/saem_ude_julia`. Noyau propre et généraliste, validé à ≤ 4,5 %
#     vs nlmixr2 sur théophylline/warfarine/tobramycine. Il supporte maintenant SS/II/ADDL,
#     covariables, SE/RSE approximatives, Ω diagonale/pleine et IOV dans son API native. Le pont
#     AppJP ci-dessous expose un sous-ensemble volontairement strict du treillis legacy.
#
# RÈGLE DE COMPARAISON — les BIC absolus ne se comparent JAMAIS entre moteurs (conventions de
# pénalité différentes). Seuls les ΔBIC intra-moteur ont un sens. `ComparabilityKey`
# (state/model_state.jl) inclut le moteur précisément pour rendre cette règle exécutable.
#
# CE QUE L'ADAPTATEUR CALCULE LUI-MÊME, donc disponible sur les DEUX moteurs immédiatement :
# les CWRES (via `∂ŷ/∂η` par différences finies sur `engine_predict`), la géométrie de design et les
# features de profil. Aucune de ces quantités n'exige de toucher au noyau d'un moteur.
#
# ⚠️ CHARGEMENT PARESSEUX du backend SaemUDE : plusieurs conversations committent sur cette branche
# et `engines/saem_ude_julia/src/SaemUDE.jl` est en cours d'écriture. Le charger au démarrage ferait
# tomber TOUT le Pilier B sur une erreur de syntaxe transitoire chez le voisin. On ne le charge donc
# qu'au premier appel effectif, et un échec de chargement est une erreur explicite, pas un crash au
# `include`.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

abstract type PKEngine end

"""Moteur historique AppJP. Production tant que la parité n'est pas mesurée."""
struct LegacyAppJPEngine <: PKEngine end

"""Noyau SAEM généraliste `engines/saem_ude_julia`."""
struct SaemUDEEngine <: PKEngine end

engine_name(::LegacyAppJPEngine) = "legacy"
engine_name(::SaemUDEEngine) = "saemude"

"""Résout un moteur depuis son nom (CLI, état persisté)."""
function engine_from_name(name::AbstractString)::PKEngine
    n = lowercase(strip(String(name)))
    n in ("legacy", "appjp", "") && return LegacyAppJPEngine()
    n in ("saemude", "saem_ude", "saem_ude_julia") && return SaemUDEEngine()
    # Troisième cas de l'union (item 2 du cap) : le type vit dans `engine/nlmixr2.jl`, inclus après
    # ce fichier. `isdefined` plutôt qu'une référence directe, pour que l'adaptateur reste chargeable
    # seul — et pour qu'un dépôt sans le fichier dise « moteur inconnu » au lieu de ne pas charger.
    if n in ("nlmixr2", "nlmixr")
        isdefined(@__MODULE__, :Nlmixr2Engine) ||
            error("moteur nlmixr2 : engine/nlmixr2.jl n'est pas chargé")
        return Base.invokelatest(getfield(@__MODULE__, :Nlmixr2Engine))
    end
    error("moteur inconnu : '$name' (attendu: legacy | saemude | nlmixr2)")
end

"""Résultat d'ajustement NORMALISÉ — ce dont la couche de décision a besoin, et rien de plus.

Les champs d'incertitude sont **optionnels** (`missing`) parce qu'un moteur peut légitimement ne pas
les fournir. C'est voulu, et c'est sûr : le gate structural rend `:unknown` sur un diagnostic
manquant, et non `:pass` — un diagnostic non calculé ne vaut pas un succès.

`native` porte l'objet du moteur d'origine. Il existe pour la MIGRATION INCRÉMENTALE : les fonctions
pas encore portées (SCM, bootstrap, VPC) continuent de travailler sur `SAEMResultG`. À retirer une
fois la migration terminée — sa présence dans du code neuf est un signal de fuite du contrat."""
Base.@kwdef struct EngineFit
    engine::String
    model_name::String
    param_names::Vector{String}
    theta::Vector{Float64}                      # échelle naturelle
    raw::Vector{Float64}                        # échelle du lien (log/unit)
    omega::Vector{Float64}                      # variances, Ω diagonale
    iiv_mask::Vector{Bool}                      # quels paramètres portent un η
    sigma_add::Float64 = NaN
    sigma_prop::Float64 = NaN
    err_model::Symbol = :combined
    ofv::Float64 = NaN
    bic::Float64 = NaN
    n_par::Int = 0
    eta_map::Matrix{Float64} = zeros(0, 0)
    # ⚠️ `eta_map` N'EST PAS LE MODE CONDITIONNEL : le noyau y met `s1`, sa statistique
    # d'approximation stochastique, qui vaut ZÉRO en évaluation seule. `eta_laplace` porte les vrais
    # modes, que le noyau calculait puis jetait. Les deux sont gardés : `s1` est la moyenne a
    # posteriori approchée, le mode en est le maximum — ce ne sont pas la même quantité, et un
    # consommateur doit pouvoir choisir.
    eta_laplace::Matrix{Float64} = zeros(0, 0)
    n_obs::Int = 0
    acceptance::Float64 = NaN
    converged::Bool = false
    # ── EFFETS DE COVARIABLES ────────────────────────────────────────────────────────────────
    # Sans ces trois champs, l'étage M3 lève sur `fit.betas` : la recherche de covariables ne peut
    # pas rendre un coefficient, donc pas de sélection, donc aucune covariable n'atteint le
    # Pilier C. Ils portent le coefficient de chaque effet déclaré dans `covariate_effects`, son
    # erreur-type et sa RSE — dans le MÊME ordre que les effets fournis, car M3 lit `betas[1]` pour
    # le candidat atomique qu'il vient de poser.
    # ── VARIABILITÉ INTER-OCCASION ───────────────────────────────────────────────────────────
    # M3 lit `any(final_fit.iov_mask)` pour dire si le modèle retenu porte une IOV, et `omega_k`
    # pour la transmettre. Sans ces champs l'étage lève, et l'information n'atteint jamais l'état
    # ni le Pilier C — un modèle IOV y serait indiscernable d'un modèle sans.
    # Vides quand le moteur n'a pas ajusté d'IOV : `any([])` vaut `false`, ce qui est la réponse
    # juste et non un repli.
    iov_mask::Vector{Bool} = Bool[]
    omega_k::Vector{Float64} = Float64[]
    beta_names::Vector{String} = String[]
    betas::Vector{Float64} = Float64[]
    se_beta::Union{Vector{Float64},Missing} = missing
    rse_beta::Union{Vector{Float64},Missing} = missing
    # ── optionnels : `missing` quand le moteur ne les fournit pas ──
    rse::Union{Vector{Float64},Missing} = missing
    se::Union{Vector{Float64},Missing} = missing
    fim_cond::Union{Float64,Missing} = missing
    max_abs_corr::Union{Float64,Missing} = missing
    # ── incertitude de repli, quand il n'y a pas de RSE ──
    # `fit_saem_replicates` du nouveau moteur expose `theta_rsd_pct` : une dispersion multi-graines,
    # pas un bootstrap. C'est moins qu'un RSE, mais c'est une mesure d'incertitude DISPONIBLE, et le
    # banc montre qu'un RSE mono-run sous-estime (16 % contre 32,5 % de CV bootstrap sur V1).
    # À émettre EN PLUS du RSE, jamais à sa place.
    theta_rsd_pct::Union{Vector{Float64},Missing} = missing
    warnings::Vector{String} = String[]
    native::Any = nothing
end

"""Le moteur fournit-il l'incertitude ? Détermine si le gate pourra conclure ou rendra `:unknown`."""
provides_uncertainty(f::EngineFit) = !(f.rse === missing)

# ─────────────────────────────────────────────────────────────────────────────
# Backend LEGACY — délègue à pk_engine.jl / stages.jl SANS les modifier.
# ─────────────────────────────────────────────────────────────────────────────

"""Ajuste `structure` sur `subjects`. Contrat commun aux deux moteurs.

`iiv_mask` : quels paramètres portent un η. C'est un ARGUMENT du fit, pas un réglage interne —
retirer un η peut être ce qui rend la convergence possible (un paramètre sans variabilité réelle à
qui on impose un η donne une vraisemblance plate et le SAEM erre). M2 s'en sert comme échelle de
repli avant de déclarer une structure inajustable."""
function engine_fit(::LegacyAppJPEngine, structure::AbstractString, subjects, init_overrides;
                    opts, iiv_mask::Union{AbstractVector{Bool},Nothing}=nothing,
                    compute_se::Bool=true, n_perturb::Int=2,
                    # ⚠️ `:auto` ET NON `:combined` : LE CHEMIN LEGACY CHOISIT SON MODÈLE
                    # D'ERREUR LUI-MÊME (`select_residual_error_g`, `stages.jl:412`), il ne peut
                    # pas en recevoir un. L'argument était accepté et JAMAIS LU — corps de 11
                    # lignes, zéro occurrence — donc un appelant demandant `:additive` obtenait en
                    # silence celui que la sélection retenait. Même classe que `iov_mask` et
                    # `occ_pat` sur le moteur saemude (2026-10-11), trouvée par le garde
                    # `tests/test_pillar_b_engine_fit_args.py` dans la minute qui a suivi son
                    # écriture. Le défaut `:auto` dit la vérité et ne change rien : aucun appelant
                    # ne passait cet argument.
                    residual_error::Symbol=:auto)
    # ⚠️ AVERTIR, PAS LEVER — ET J'AI FAILLI FAIRE L'INVERSE.
    # Ma première version levait. Vérification des appelants AVANT de la garder : `m3_covariates`
    # (quatre appels), `m5_residual`, `m6_cov_shapes` et `engine/bootstrap` passent TOUS
    # `residual_error=` de façon générique, sans savoir quel moteur ils tiennent — et
    # `adapter.jl:48` rend un `LegacyAppJPEngine()` pour un nom de moteur VIDE. Une levée aurait
    # donc cassé le chemin legacy de M3/M5/M6. C'est précisément le contrôle qui manquait quand
    # `iov_mask` et `occ_pat` ont été laissés muets : regarder qui appelle.
    #
    # Un avertissement retire le SILENCE sans rien casser, et `maxlog=1` évite d'en faire du bruit
    # dans un balayage de seize structures.
    residual_error === :auto || @warn(
        "engine_fit(LegacyAppJPEngine) ignore `residual_error` : ce chemin SÉLECTIONNE son modèle " *
        "d'erreur sur les résidus (`select_residual_error_g`, stages.jl:412) et n'en accepte " *
        "aucun. Pour IMPOSER un modèle d'erreur, utiliser SaemUDEEngine, qui le transporte " *
        "jusqu'au noyau.", demande = residual_error, maxlog = 1)
    haskey(PK_MODELS, structure) || error("structure inconnue dans PK_MODELS : $structure")
    m = PK_MODELS[String(structure)]
    mask = iiv_mask === nothing ? fill(true, length(m.params)) : Vector{Bool}(iiv_mask)
    length(mask) == length(m.params) ||
        error("iiv_mask de longueur $(length(mask)) pour $(length(m.params)) paramètres ($structure)")

    res = fit_structure_multistart(subjects, m, init_overrides;
                                   opts=opts, n_perturb=n_perturb, compute_se=compute_se,
                                   iiv_mask=mask)
    res === nothing && return nothing
    return _fit_from_legacy(res, m, mask, subjects)
end

function _fit_from_legacy(res, m, mask::Vector{Bool}, subjects)
    rse = (res.rse === nothing || isempty(res.rse)) ? missing : Vector{Float64}(res.rse)
    se = (res.se === nothing || isempty(res.se)) ? missing : Vector{Float64}(res.se)
    n_par = length(m.params) + length(res.cov_names) + count(mask) +
            (hasproperty(res, :sigma_npar) ? res.sigma_npar : 1)
    return EngineFit(
        engine="legacy", model_name=res.model_name, param_names=copy(m.params),
        theta=copy(res.theta_pop), raw=copy(res.raw_pop), omega=copy(res.omega),
        iiv_mask=copy(mask), sigma_add=res.s_add, sigma_prop=res.s_prop,
        err_model=hasproperty(res, :err_model) ? res.err_model : :combined,
        ofv=res.ofv_marginal, bic=res.bic_marginal, n_par=n_par,
        eta_map=copy(res.eta_map), n_obs=res.n_obs, acceptance=res.acceptance,
        converged=res.converged, rse=rse, se=se,
        fim_cond=isfinite(res.fim_cond) ? res.fim_cond : missing,
        max_abs_corr=isfinite(res.max_abs_corr) ? res.max_abs_corr : missing,
        native=res)
end

function _finite_values_or_empty(x)
    vals = Float64[]
    x === missing && return vals
    for v in x
        fv = _num(v)
        isfinite(fv) && push!(vals, fv)
    end
    return vals
end

function _dict_string_any(x)
    out = Dict{String,Any}()
    x isa AbstractDict || return out
    for (k, v) in pairs(x)
        out[String(k)] = v
    end
    return out
end

function _diag_dict(fit::EngineFit, key::AbstractString)
    fit.native === nothing && return Dict{String,Any}()
    hasproperty(fit.native, :diagnostics) || return Dict{String,Any}()
    return _dict_string_any(get(fit.native.diagnostics, key, Dict{String,Any}()))
end

function _diag_value(fit::EngineFit, key::AbstractString, default=NaN)
    fit.native === nothing && return default
    hasproperty(fit.native, :diagnostics) || return default
    return get(fit.native.diagnostics, key, default)
end

function _lookup_num(d::AbstractDict, keys::AbstractString...)
    for key in keys
        haskey(d, key) || continue
        v = _num(d[key])
        isfinite(v) && return v
    end
    return NaN
end

"""Une clé du PREMIER niveau des diagnostics natifs, ou `nothing` si l'ajustement ne la porte pas.

`nothing` et non `""` : « cet ajustement ne consigne pas ce statut » n'est pas « statut vide », et
les confondre est la faute que ce couloir a payée quatre fois le 2026-10-26."""
function _diag_value(fit::EngineFit, cle::AbstractString)
    (fit.native !== nothing && hasproperty(fit.native, :diagnostics)) || return nothing
    return get(fit.native.diagnostics, String(cle), nothing)
end

function _xgb_dict(fit::EngineFit)
    return _diag_dict(fit, "xgboost_features")
end

function scorecard_engine(subjects, m::PKStructModel, fit::EngineFit, cm::CovModelG;
                          dbic::Float64=NaN)
    fit.engine == "legacy" && return scorecard_g(subjects, m, fit.native, cm; dbic=dbic)
    xgb = _xgb_dict(fit)
    residual = _diag_dict(fit, "residual_summary")
    all_rse = _finite_values_or_empty(fit.rse)
    shrink = _lookup_num(xgb, "frac_shrinkage_under_30")
    iwres_within = _lookup_num(residual, "iwres_frac_within_2")
    isfinite(iwres_within) || (iwres_within = _lookup_num(xgb, "iwres_frac_within_2", "iwres_within2"))
    iwres_bias = _lookup_num(residual, "iwres_mean")
    isfinite(iwres_bias) || (iwres_bias = _lookup_num(xgb, "iwres_mean_bias", "iwres_mean"))
    n_rse_over_50 = _lookup_num(xgb, "n_rse_gt50", "n_rse_over_50")
    return Dict{String,Any}(
        "n_effects" => 0,
        "effects" => String[],
        "bic_marginal" => fit.bic,
        "delta_bic_vs_m0" => dbic,
        "max_rse_pct" => isempty(all_rse) ? _lookup_num(xgb, "rse_max_pct", "max_rse_pct") : maximum(all_rse),
        "n_rse_over_50" => isempty(all_rse) ? (isfinite(n_rse_over_50) ? Int(round(n_rse_over_50)) : 0) : count(>(50.0), all_rse),
        "frac_rse_under_50" => isempty(all_rse) ? _lookup_num(xgb, "frac_rse_under_50") : mean(all_rse .< 50.0),
        "frac_shrinkage_under_30" => shrink,
        "iwres_frac_within_2" => iwres_within,
        "iwres_mean_bias" => iwres_bias,
        "mh_acceptance" => fit.acceptance,
        "converged" => fit.converged,
        "s_prop" => fit.sigma_prop,
        "s_add" => fit.sigma_add,
        "residual_error_model" => String(fit.err_model),
        "sigma_npar" => fit.err_model === :combined ? 2 : 1,
    )
end

function core_max_rse_engine(m::PKStructModel, fit::EngineFit)::Union{Float64,Missing}
    fit.engine == "legacy" && return _core_max_rse(m, fit.native)
    fit.rse === missing && return missing
    vals = Float64[]
    for (i, p) in enumerate(fit.param_names)
        (p in _PERIPHERAL_PARAMS || p == "F") && continue
        i <= length(fit.rse) && isfinite(fit.rse[i]) && push!(vals, fit.rse[i])
    end
    return isempty(vals) ? missing : maximum(vals)
end

function peripheral_max_rse_engine(m::PKStructModel, fit::EngineFit)::Union{Float64,Missing}
    fit.engine == "legacy" && return _peripheral_max_rse(m, fit.native)
    fit.rse === missing && return missing
    vals = Float64[]
    for (i, p) in enumerate(fit.param_names)
        p in _PERIPHERAL_PARAMS || continue
        i <= length(fit.rse) && isfinite(fit.rse[i]) && push!(vals, fit.rse[i])
    end
    return isempty(vals) ? missing : maximum(vals)
end

function vpc_coverage_engine(subjects, m::PKStructModel, fit::EngineFit, cm::CovModelG;
                             level::Float64=0.90, seed::Int=2026)
    fit.engine == "legacy" && return vpc_coverage_g(subjects, m, fit.native, cm;
                                                    level=level, seed=seed)
    vpc = _diag_dict(fit, "vpc_summary")
    return _lookup_num(vpc, "vpc_coverage_90", "vpc_coverage")
end

function _add_appjp_parameter_feature_aliases!(d::Dict{String,Any}, fit::EngineFit)
    for (i, p) in enumerate(fit.param_names)
        i <= length(fit.theta) && (d["theta_$p"] = fit.theta[i])
        i <= length(fit.raw) && (d["raw_$p"] = fit.raw[i])
        i <= length(fit.omega) && begin
            val = fit.omega[i]
            d["omega_$p"] = val
            d["cv_$p"] = sqrt(max(val, 0.0)) * 100.0
        end
        i <= length(fit.iiv_mask) && (d["iiv_$p"] = Int(fit.iiv_mask[i]))
        if !(fit.se === missing) && i <= length(fit.se)
            d["se_$p"] = fit.se[i]
        end
        if !(fit.rse === missing) && i <= length(fit.rse)
            d["rse_$p"] = fit.rse[i]
        end
    end

    if fit.native !== nothing && hasproperty(fit.native, :param_names)
        perm = try
            _saemude_param_permutation(fit.native.param_names, fit.param_names)
        catch
            Int[]
        end
        if length(perm) == length(fit.param_names)
            for (app_idx, native_idx) in enumerate(perm)
                app = fit.param_names[app_idx]
                native = fit.native.param_names[native_idx]
                app == native && continue
                for prefix in ("theta_", "raw_", "iiv_", "omega_", "cv_", "se_", "rse_")
                    src = "$prefix$native"
                    dst = "$prefix$app"
                    haskey(d, src) && !haskey(d, dst) && (d[dst] = d[src])
                end
                for prefix in ("se_OMEGA_", "rse_OMEGA_")
                    src = "$prefix$native"
                    dst = "$prefix$app"
                    haskey(d, src) && !haskey(d, dst) && (d[dst] = d[src])
                end
                lower_src = lowercase("OMEGA_$native")
                lower_dst = lowercase("OMEGA_$app")
                haskey(d, lower_src) && !haskey(d, lower_dst) && (d[lower_dst] = d[lower_src])
            end
        end
    end
    return d
end

# ─────────────────────────────────────────────────────────────────────────────
# LES SUJETS DONT L'ÉTAPE INDIVIDUELLE N'A PAS BOUGÉ — À COMPTER, PAS À ABSORBER
#
# Signalé par le couloir O le 2026-10-02, et le défaut est chez lui comme chez nous. Son évaluation
# FOCEi de la Table 4 de Woillard rendait 9 544 contre 6 099 publiés — un désastre apparent. La cause
# n'était pas le modèle : un sujet avait `OBJI = NA` et TOUS ses η nuls (`IPRED = PRED`), donc
# l'optimisation interne avait échoué, et les 21 sujets les plus dégradés étaient tous des Prograf —
# ceux à plusieurs occasions, jusqu'à vingt η à optimiser. La vraisemblance totale absorbait l'échec
# et le rendait invisible.
#
# Le shrinkage ne le dit PAS : c'est une mesure de POPULATION (1 − SD(EBE)/ω). Un shrinkage de 95 %
# dit « les η sont peu informés » ; il ne dit pas « trois sujets n'ont jamais bougé ». Deux choses
# différentes, et seule la seconde accuse l'optimiseur.
#
# Conséquence pour le portillon du cap : une évaluation à zéro itération n'est un ÉTALON que si elle
# rapporte aussi combien de sujets ont un problème interne non résolu — sinon elle note un moteur sur
# l'échec de l'optimiseur de l'évaluateur. Le compteur vaut donc des deux côtés.
#
# Pourquoi un seuil et pas « exactement zéro » : avec un postérieur continu, un η rigoureusement nul
# sur TOUS les paramètres actifs est de mesure nulle — c'est la signature d'une étape qui n'a pas
# tourné, pas d'un sujet moyen. Et le compteur ne vaut que si le modèle a une IIV ACTIVE : sans η
# libre, zéro est la bonne réponse et non un échec.
# ─────────────────────────────────────────────────────────────────────────────
const ETA_NUL_SEUIL = 1.0e-10

"""
    sujets_eta_immobiles(fit) -> (n, frac, n_evaluable)

Combien de sujets ont TOUS leurs η (sur les paramètres à IIV active) sous `ETA_NUL_SEUIL`. Rend
`(0, NaN, 0)` quand la question ne se pose pas — pas de carte d'η, ou aucune IIV active."""
function sujets_eta_immobiles(fit::EngineFit)
    em = fit.eta_map
    (isempty(em) || size(em, 1) == 0) && return (0, NaN, 0)
    actifs = findall(fit.iiv_mask)
    isempty(actifs) && return (0, NaN, 0)
    actifs = [p for p in actifs if p <= size(em, 2)]
    isempty(actifs) && return (0, NaN, 0)
    n = 0
    for i in 1:size(em, 1)
        all(p -> !isfinite(em[i, p]) || abs(em[i, p]) < ETA_NUL_SEUIL, actifs) && (n += 1)
    end
    return (n, n / size(em, 1), size(em, 1))
end

function fit_feature_row_engine(subjects, m::PKStructModel, fit::EngineFit, cm::CovModelG)
    fit.engine == "legacy" && return fit_feature_row_g(subjects, m, fit.native, cm)
    xgb = _xgb_dict(fit)
    all_rse = _finite_values_or_empty(fit.rse)
    cv = sqrt.(max.(fit.omega, 0.0)) .* 100.0
    d = Dict{String,Any}(xgb)
    # ── LES STATUTS D'INFÉRENCE, QUI QUALIFIENT LES ERREURS-TYPES ────────────────────────────────
    # `xgb` est le SOUS-dict `xgboost_features` ; les statuts, eux, sont au PREMIER niveau des
    # diagnostics du noyau et n'arrivaient donc NULLE PART. Sans `sigma_inference_status`, une RSE
    # de 131 % ne se distingue pas d'un artefact de hessienne rabattue (voir
    # `CHAMPS_STATUT_INFERENCE`). Cette ligne de traits suit le modèle COURANT à chaque étage —
    # c'est donc ici, et non dans `base_fit_diagnostics` qui décrit le PREMIER ajustement, que la
    # règle d'admissibilité doit les trouver.
    for _c in CHAMPS_STATUT_INFERENCE
        _v = _diag_value(fit, _c)
        _v === nothing || (d[_c] = _v)
    end
    # ── LIGNE 8 DU GEL : LES DIAGNOSTICS DE MODES DU MODÈLE *RETENU*, PAS DU PREMIER AJUSTEMENT ──
    # `base_fit_diagnostics` porte ces deux familles préfixées `base_` et décrit le PREMIER
    # ajustement de M0 — un 1-cmt oral. Le 2026-10-26 j'ai cité son écart max de 8e-5 comme preuve
    # que la latence était stationnaire sur le modèle RETENU, qui était un autre modèle : la preuve
    # ne portait pas sur l'objet. La ligne de traits, elle, suit le modèle COURANT à chaque étage,
    # donc c'est ici que les deux familles doivent aussi voyager — même mécanisme que les statuts
    # d'inférence juste au-dessus, et pour la même raison.
    for _c in (CHAMPS_SS_PAR_ETAGE..., CHAMPS_QUALITE_MODES...)
        _v = _diag_value(fit, _c)
        _v === nothing || (d[_c] = _v)
    end
    d["objective"] = fit.ofv
    d["logLik"] = -fit.ofv / 2
    d["BIC"] = fit.bic
    d["AIC"] = fit.ofv + 2 * fit.n_par
    d["n_par"] = fit.n_par
    d["n_observations"] = fit.n_obs
    d["n_subjects"] = length(subjects)
    # Les sujets dont l'étape individuelle n'a pas bougé : COMPTÉS, pour qu'un échec d'optimisation
    # interne ne soit pas absorbé dans la vraisemblance (cf. l'entête de `sujets_eta_immobiles`).
    n_imm, frac_imm, n_eval = sujets_eta_immobiles(fit)
    d["n_sujets_eta_immobiles"] = n_imm
    d["frac_sujets_eta_immobiles"] = frac_imm
    d["n_sujets_eta_evaluables"] = n_eval
    d["rse_max_pct"] = isempty(all_rse) ? get(d, "rse_max_pct", NaN) : maximum(all_rse)
    d["rse_median_pct"] = isempty(all_rse) ? get(d, "rse_median_pct", NaN) : median(all_rse)
    d["n_rse_gt50"] = isempty(all_rse) ? get(d, "n_rse_gt50", NaN) : count(>(50.0), all_rse)
    d["n_rse_gt100"] = isempty(all_rse) ? get(d, "n_rse_gt100", NaN) : count(>(100.0), all_rse)
    d["omega_diag_max"] = isempty(fit.omega) ? NaN : maximum(fit.omega)
    d["omega_cv_median_pct"] = isempty(cv) ? NaN : median(cv)
    d["omega_cv_max_pct"] = isempty(cv) ? NaN : maximum(cv)
    d["omega_matrix_pd"] = Int(_num(_diag_value(fit, "omega_min_eigen", NaN)) > 0.0)
    d["omega_matrix_min_eigen"] = _diag_value(fit, "omega_min_eigen", NaN)
    d["omega_matrix_max_abs_corr"] = _diag_value(fit, "omega_max_abs_corr", NaN)
    d["covariance_max_abs_corr"] = fit.max_abs_corr === missing ? NaN : fit.max_abs_corr
    d["fim_cond"] = fit.fim_cond === missing ? NaN : fit.fim_cond
    d["covariance_pd"] = Int(!(fit.fim_cond === missing) && isfinite(fit.fim_cond) && fit.fim_cond < 1e10)
    d["sigma_median"] = min(fit.sigma_add, fit.sigma_prop)
    d["sigma_max"] = max(fit.sigma_add, fit.sigma_prop)
    d["sigma_prop"] = fit.sigma_prop
    d["sigma_add"] = fit.sigma_add
    d["sigma_npar"] = fit.err_model === :combined ? 2 : 1
    d["residual_error_model"] = String(fit.err_model)
    d["mh_acceptance"] = fit.acceptance
    d["converged"] = Int(fit.converged)
    # ── LE COMPTE D'ITÉRATIONS ET SES TROIS VOISINS, QUI S'ARRÊTAIENT AVANT LA LIGNE (2026-10-31) ─
    # Demandé par le couloir MetaPK comme PRÉALABLE à un chiffre : le coût de la réserve des 20 %
    # (`_LOOP_SHARE_OF_BUDGET`) est le nombre d'ajustements dont la boucle aurait fini entre 80 % et
    # 100 % du budget, et il n'est pas calculable sans savoir où la boucle s'est arrêtée.
    #
    # ⚠️ QUATRE CHAMPS, ET LA PORTÉE A ÉTÉ MESURÉE AVANT DE L'ÉCRIRE. Première lecture : « cette
    # fonction ne porte aucun champ d'horloge », ce qui est vrai d'ELLE et FAUX de la ligne du KB.
    # Mesuré sur les 5 354 lignes de `artifacts/corpus_v1_tenus/rows/` : la ligne porte déjà
    # `stopped_on_time_budget` (posé par `scripts/kb_fit_dataset.jl:171`, APRÈS cet appel, donc il
    # écraserait ce qu'on mettrait ici), `tronque_par_budget`, `budget_candidat_s`,
    # `fit_budget_s_env` et les quatre `duree_*_graines` sommées sur `multistart_seeds`. Ce qui
    # manque vraiment, ce sont ces quatre-ci — et rien d'autre.
    # Les `duree_*` PAR AJUSTEMENT ne sont délibérément PAS ajoutées : elles doubleraient les
    # sommées sous un nom voisin, et deux dénominateurs qui se ressemblent sont une faute qui
    # attend son lecteur.
    #
    # ⚠️ `-1` SIGNIFIE « ABSENT », PAS « FAUX ». Un booléen rendu 0 par défaut ferait lire
    # « l'horloge n'a pas coupé » là où le noyau n'a RIEN dit. Trois états, pas deux — c'est
    # d'ailleurs le défaut que porte la ligne 171 de `kb_fit_dataset.jl`, et qui n'a JAMAIS tiré sur
    # cette table (les 64 lignes dépourvues des deux drapeaux n'atteignent même pas cette ligne) :
    # mesuré « non exercé », donc laissé tel quel plutôt que modifié sur une colonne publiée.
    _bool_kb(v) = v === nothing ? -1 : (v === true ? 1 : (v === false ? 0 : -1))
    d["completed_iterations"] = _num(_diag_value(fit, "completed_iterations", NaN))
    d["completed_budget"] = _bool_kb(_diag_value(fit, "completed_budget", nothing))
    d["marginal_objective_truncated"] = _bool_kb(_diag_value(fit, "marginal_objective_truncated", nothing))
    _mh = _diag_value(fit, "mode_horloge", nothing)
    d["mode_horloge"] = _mh === nothing ? "" : String(_mh)
    merge!(d, design_geometry_kb(subjects))
    _add_appjp_parameter_feature_aliases!(d, fit)
    return d
end

function base_fit_residual_signature_engine(subjects, m::PKStructModel, fit::EngineFit, cm::CovModelG)
    fit.engine == "legacy" && return base_fit_residual_signature(subjects, m, fit.native, cm)
    residuals = hasproperty(fit.native, :residuals) ? fit.native.residuals : Dict{String,Any}[]
    by_id_tmax = Dict{String,Float64}()
    for s in subjects
        isempty(s.y) && continue
        by_id_tmax[String(s.id)] = s.times[argmax(s.y)]
    end
    cw = Float64[]; tt = Float64[]; pp = Float64[]; tmax_rel = Float64[]
    for row in residuals
        z = _num(get(row, "cwres", NaN))
        t = _num(get(row, "time", NaN))
        p = _num(get(row, "pred", NaN))
        id = String(get(row, "id", ""))
        isfinite(z) && isfinite(t) && isfinite(p) || continue
        push!(cw, z)
        push!(tt, t)
        push!(pp, p)
        tmax = get(by_id_tmax, id, NaN)
        push!(tmax_rel, isfinite(tmax) && tmax > 0.0 ? t / tmax : NaN)
    end
    isempty(cw) && return Dict{String,Any}("base_residual_error" => "aucun CWRES calculable")
    early = [cw[k] for k in eachindex(cw) if isfinite(tmax_rel[k]) && tmax_rel[k] < 0.9]
    peak = [cw[k] for k in eachindex(cw) if isfinite(tmax_rel[k]) && 0.9 <= tmax_rel[k] <= 1.5]
    late = [cw[k] for k in eachindex(cw) if isfinite(tmax_rel[k]) && tmax_rel[k] > 2.0]
    curv = NaN
    idx = [k for k in eachindex(cw) if isfinite(tmax_rel[k])]
    if length(idx) >= 6
        x = tmax_rel[idx]; y = cw[idx]
        X = hcat(ones(length(x)), x, x .^ 2)
        curv = try (X \ y)[3] catch; NaN end
    end
    return Dict{String,Any}(
        "base_cwres_mean" => mean(cw),
        "base_cwres_sd" => length(cw) > 1 ? std(cw) : NaN,
        "base_cwres_abs_mean" => mean(abs.(cw)),
        "base_cwres_early_bias" => isempty(early) ? NaN : mean(early),
        "base_cwres_peak_bias" => isempty(peak) ? NaN : mean(peak),
        "base_cwres_late_bias" => isempty(late) ? NaN : mean(late),
        "base_cwres_n_early" => length(early),
        "base_cwres_n_peak" => length(peak),
        "base_cwres_n_late" => length(late),
        "base_cwres_time_corr" => _pearson(tt, cw),
        "base_cwres_pred_corr" => _pearson(pp, cw),
        "base_cwres_curvature" => curv,
        "hint_peripheral_missing" => (isempty(late) ? 0.0 : Float64(mean(late) > 0.5)),
        "hint_absorption_missing" => (isempty(early) ? 0.0 : Float64(abs(mean(early)) > 0.5)),
        "hint_nonlinearity" => Float64(abs(_pearson(pp, cw)) > 0.3),
        "base_cwres_n" => length(cw))
end

"""Prédiction individuelle. Sert notamment à calculer les CWRES DANS L'ADAPTATEUR, donc de façon
agnostique du moteur : `Z_i = ∂ŷ/∂η` s'obtient par différences finies sur cette seule fonction."""
function engine_predict(::LegacyAppJPEngine, fit::EngineFit, subject;
                        eta::Union{Vector{Float64},Nothing}=nothing)
    m = PK_MODELS[fit.model_name]
    e = eta === nothing ? zeros(length(fit.raw)) : eta
    raw_i = fit.raw .+ e
    theta = [link_to_theta(raw_i[p], m.links[p]) for p in eachindex(m.params)]
    return safe_predict_model(m, theta, subject)
end

# ─────────────────────────────────────────────────────────────────────────────
# Backend SAEM-UDE — chargement PARESSEUX (cf. entête).
# ─────────────────────────────────────────────────────────────────────────────

const _SAEMUDE_MOD = Ref{Union{Module,Nothing}}(nothing)
const SAEMUDE_ROOT = normpath(joinpath(@__DIR__, "..", "..", "..", "..", "..",
                                       "engines", "saem_ude_julia"))

"""Charge `SaemUDE` au premier usage. Un échec est une erreur EXPLICITE (le moteur demandé n'est pas
disponible), jamais une dégradation silencieuse vers l'autre moteur : basculer de moteur en douce
rendrait les BIC incomparables sans que personne ne le voie."""
function _saemude_module()
    _SAEMUDE_MOD[] !== nothing && return _SAEMUDE_MOD[]
    src = joinpath(SAEMUDE_ROOT, "src", "SaemUDE.jl")
    isfile(src) || error("moteur saemude introuvable : $src")
    try
        isdefined(Main, :SaemUDE) || Base.include(Main, src)
        mod = getfield(Main, :SaemUDE)
        _SAEMUDE_MOD[] = mod
        return mod
    catch err
        error("chargement du moteur saemude échoué ($src) : $err")
    end
end

"""Le built-in du noyau, avec sa longueur de chaîne quand l'appelant la connaît.

`nt === nothing` laisse le noyau prendre son défaut (`n_transit()`), ce qui est le comportement de
tous les appelants existants. Un entier la DIT, et c'est ce qui permet de servir la forme close d'un
nom suffixé sans toucher à la variable globale."""
_saemude_builtin_model(mod::Module, name::AbstractString; nt::Union{Nothing,Int}=nothing) =
    nt === nothing ? Base.invokelatest(getfield(mod, :builtin_model), name) :
                     Base.invokelatest(getfield(mod, :builtin_model), name; nt=nt)

"""Résout un nom de structure en modèle du moteur.

Trois entrées possibles, dans cet ordre : le nom AppJP des structures historiques (table
`SAEMUDE_STRUCTURES`), le nom natif du moteur, puis — pour tout le reste — LA GRAMMAIRE. C'est elle
qui rend le treillis entier atteignable sans qu'une ligne soit consacrée à chaque structure, et
`3cmt_oral_Ffix` ou `1cmt_iv_mm` avec lui.

La table garde la priorité alors que `test/model_composition.jl` la prouve redondante au 1e-12
près : tant que des ajustements produits par elle circulent, c'est elle qui définit ce qu'ils
mesurent. `PKDT_B_FORCE_GRAMMAIRE=1` la court-circuite — sans cet interrupteur, l'égalité des deux
chemins ne serait jamais mesurée, seulement supposée."""
function _saemude_resolve_model(mod::Module, name::AbstractString)
    forcer = get(ENV, "PKDT_B_FORCE_GRAMMAIRE", "") in ("1", "true", "TRUE")
    !forcer && haskey(SAEMUDE_STRUCTURES, name) &&
        return _saemude_builtin_model(mod, SAEMUDE_STRUCTURES[name])
    !forcer && name in values(SAEMUDE_STRUCTURES) &&
        return _saemude_builtin_model(mod, name)
    # ── UN NOM SUFFIXÉ `_n<k>` GARDE DROIT À LA FORME CLOSE ──────────────────────────────────
    # ⚠️ MESURÉ LE 20/10, ET C'EST MON PROPRE CORRECTIF QUI AVAIT OUVERT CE TROU. La recherche de
    # longueur nomme la longueur retenue dans la structure (`2cmt_transit_Ffix_n4`) — par
    # conception, pour qu'elle puisse varier dans un même run. Mais la sélection ci-dessus se fait
    # par correspondance EXACTE : un nom suffixé manque la table et tombe sur la grammaire, donc sur
    # l'EDO. Mesuré sur la base F3 : le MÊME modèle coûte **70 s** sous le nom nu `2cmt_transit_Ffix`
    # (forme close, barreaux d'IIV compris) contre **103 et 119 minutes** sous `_n2`, `_n4`, `_n5`
    # (horodatages du journal `M2_chaine`), soit **≥ 88×** ; et M2→M4 passait de 8 min en v11 à
    # 7 h 27 en v12. Les 12 h 37 de `base_v12` viennent de là, et non du candidat MM.
    #
    # La forme close SAIT servir n'importe quelle longueur — elle lisait `n_transit()`. On lui passe
    # donc la longueur du NOM, EXPLICITEMENT. Jamais par la variable d'environnement : la globale ne
    # peut pas varier dans un run à plusieurs fils, et c'est exactement pour cela que la longueur
    # voyage dans le nom depuis `b4359df5`.
    if !forcer
        m = match(r"^(.*)_n(\d+)$", name)
        if m !== nothing
            base, k = m.captures[1], parse(Int, m.captures[2])
            cible = get(SAEMUDE_STRUCTURES, base, base in values(SAEMUDE_STRUCTURES) ? base : "")
            if !isempty(cible) && occursin("transit", cible)
                return _saemude_builtin_model(mod, cible; nt=k)
            end
        end
    end
    ax = Base.invokelatest(getfield(mod, :pk_axes_from_name), name)
    return Base.invokelatest(getfield(mod, :compose_pk_model), ax; name=name)
end

# ── L'ÉCHÉANCE D'UN AJUSTEMENT ───────────────────────────────────────────────────────────────
# Le budget de `SAEMOptions` borne UNE exécution du SAEM. Il ne borne pas un CANDIDAT de M2, qui en
# lance plusieurs : l'échelle d'IIV en tente jusqu'à trois, et chacune un multistart. Un candidat
# ayant épuisé son budget au premier barreau repartait donc pour deux ajustements de plus — sur
# 97 sujets, cela se compte en minutes. Le budget n'était pas dépassé une fois, il était payé trois
# fois. L'échéance est donc ABSOLUE et partagée : posée une fois par candidat, lue par tous.
const _FIT_DEADLINE = Ref(0.0)

#: L22 (a) — L'HORLOGE A COUPÉ UNE GRAINE DE CE CANDIDAT. Posé par le multistart quand une échéance de
#: candidat est armée ; remis à faux par `fit_with_iiv_ladder` au début de chaque candidat, et lu dans son
#: `finally` : un candidat dont une graine a été arrêtée par l'horloge, dans n'importe quel barreau, n'est
#: pas évalué (règle de validité du 27/10 : ce que l'horloge a décidé n'est pas une décision des données).
#: UN `Ref` PARTAGÉ AU NIVEAU DU MODULE EST ADMISSIBLE ICI, et pour une raison mesurée (B, relecture du 31/10) :
#: M2 ajuste ses candidats en boucle SÉQUENTIELLE, et `kb_fit_dataset.jl` est mono-thread par obligation
#: (saemude sous `Threads.@threads` interbloque, mesuré le 2026-07-26) — le parallélisme est au niveau SLURM.
#: C'est le motif de `_FIT_DEADLINE` et de `_M2_TRONQUE_PAR_BUDGET` ; un appelant parallèle devrait le revoir.
const _HORLOGE_A_COUPE = Ref(false)

"Arme l'échéance : `budget` secondes à partir de maintenant. 0 la désarme."
set_fit_deadline!(budget::Real) = (_FIT_DEADLINE[] = budget > 0 ? time() + Float64(budget) : 0.0)

# ── L'ÉCHÉANCE D'UN ÉTAGE ────────────────────────────────────────────────────────────────────
# Le plafond par candidat (ci-dessus) borne M2, où l'on sait combien de candidats on paie. Il ne
# borne pas M3 ni M6, dont le NOMBRE d'ajustements est combinatoire — covariables × paramètres ×
# formes, puis un pas de sélection par effet retenu. Mesuré sur la POC v13 : M3 + M6 font 70 à
# 80 % du temps du pilier (vancomycine : 36 h sur 44), avec 26 à 43 ajustements dont chacun
# peut buter sur son propre plafond. Une borne d'ÉTAGE dit : « au-delà de tant, on arrête de
# proposer, on garde ce qu'on a, et on ÉCRIT ce qu'on n'a pas essayé ». Lue via
# `PKDT_B_STAGE_BUDGET_S` (0 ou absent = pas de borne).
const _STAGE_DEADLINE = Ref{Float64}(0.0)
set_stage_deadline!(budget::Real) = (_STAGE_DEADLINE[] = budget > 0 ? time() + Float64(budget) : 0.0)
stage_deadline_expired()::Bool = _STAGE_DEADLINE[] > 0 && time() > _STAGE_DEADLINE[]
function _stage_budget_seconds()::Float64
    v = get(ENV, "PKDT_B_STAGE_BUDGET_S", "")
    isempty(v) && return 0.0
    b = tryparse(Float64, v)
    return (b === nothing || b < 0) ? 0.0 : b
end

"Désarme l'échéance. À appeler dans un `finally` : une échéance survivante ferait lever le candidat
SUIVANT, immédiatement et sans raison lisible."
clear_fit_deadline!() = (_FIT_DEADLINE[] = 0.0)

"L'échéance est-elle dépassée ?"
fit_deadline_expired()::Bool = _FIT_DEADLINE[] > 0 && time() >= _FIT_DEADLINE[]

"""Temps mural encore alloué à l'ajustement qui va partir (0 = illimité).

Réglable aussi par `PKDT_B_FIT_BUDGET_S` pour les campagnes, où le budget est une propriété du plan
et non de l'appelant."""
function _fit_budget_seconds()::Float64
    if _FIT_DEADLINE[] > 0
        # Jamais 0 : zéro voudrait dire « illimité », soit l'inverse de ce qu'on demande. Une
        # seconde suffit à faire échouer le test d'échéance dès la première itération.
        return max(1.0, _FIT_DEADLINE[] - time())
    end
    v = get(ENV, "PKDT_B_FIT_BUDGET_S", "")
    isempty(v) && return 0.0
    b = tryparse(Float64, v)
    return (b === nothing || b < 0) ? 0.0 : b
end

"Réglage numérique lu dans l'environnement, avec repli sur le défaut."
function _reglage_float(nom::AbstractString, defaut::Float64)::Float64
    v = tryparse(Float64, get(ENV, nom, ""))
    return (v === nothing || v < 0) ? defaut : v
end

"""Nombre de graines par ajustement (`PKDT_B_N_GRAINES`, défaut 3).

⚠️ POURQUOI 3 ET PAS 1. Le SAEM est stochastique et, sur un modèle mal identifié, MULTIMODAL : la
valeur du critère dépend de la graine. Mesuré sur warfarin aux réglages de la POC (4 graines) — le
BIC du 1-cmt s'étend sur **167,8 points** quand l'écart à départager entre 1-cmt et 2-cmt vaut
**42,6**. Le critère était donc ≈ 4 fois plus bruyant que le signal, et **l'effort n'y changeait
rien** : 161,9 → 180,4 → 167,8 en sextuplant les itérations. Ce n'est pas une convergence
incomplète, c'est une bimodalité.

Le minimum sur trois graines ramène l'étendue à **17,3 points** (−90 %), soit 0,40 fois l'écart au
lieu de 3,9 : le critère redevient capable de trancher ce qu'on lui demande de trancher. Coût ×3 par
candidat, réglable (`=1` restaure l'ancien comportement), jamais sous 1."""
_n_graines()::Int = max(1, something(tryparse(Int, get(ENV, "PKDT_B_N_GRAINES", "3")), 3))
# K chaînes MH par sujet au pas E (mesure MetaPK, 2026-10-26). « auto » = la règle de Monolix,
# répliquer jusqu'à `PKDT_B_MIN_SUJETS_CHAINES` sujets (0 au noyau).
function _n_chaines_env()::Int
    # ── LE DÉFAUT EST AUTOMATIQUE : ⌈min_sujets / N⌉, donc K = 1 dès N ≥ 50 ────────────────────
    # Adopté le 2026-10-26 après le repère externe sur le fichier de Monolix, et après le bras
    # K5 × 3 du couloir MetaPK (job 1701268) : à K5 × 3 l'étendue du BIC tombe à 1,61 contre 80,40
    # à K1 × 3, sans aucun mode TLAG → 0, pour un mur de 1,95 fois celui de K1 × 3 sur 12 sujets.
    # « auto » rend 0, que le noyau lit comme la règle de réplication.
    v = strip(get(ENV, "PKDT_B_N_CHAINES", "auto"))
    v == "auto" && return 0
    return max(1, something(tryparse(Int, v), 1))
end
_min_sujets_chaines_env()::Int =
    max(1, something(tryparse(Int, get(ENV, "PKDT_B_MIN_SUJETS_CHAINES", "50")), 50))

"""K chaînes RÉSOLU pour `n_sujets`, tel que LE NOYAU le résoudra.

Même règle que `SaemUDE._n_chaines_resolu` : `n_chaines` s'il vaut au moins 1, sinon la règle de
Monolix — répliquer jusqu'à `min_sujets_chaines` sujets. Elle est exposée ici pour qu'un ÉTAGE
puisse répondre « le noyau refusera » AVANT de payer les ajustements : `fit_saem` n'accepte l'IOV
qu'à K = 1, et le découvrir en M4 coûte M0 → M3 (2 h 45 de nœud le 2026-10-27, bras `aadapt_iov`).

Une règle recopiée est une règle qui dérive : `tests/test_pillar_b_k_chaines_iov.py` épingle cette
expression contre celle du noyau, caractère par caractère et sur une plage de `n_sujets`."""
function k_chaines_resolu(n_sujets::Integer)::Int
    k = _n_chaines_env()
    return k >= 1 ? k : max(1, cld(_min_sujets_chaines_env(), max(Int(n_sujets), 1)))
end

"""Pas maximal d'intégration (`PKDT_B_DT_MAX`, défaut 0,05).

Réglable pour que la question « notre RK4 à pas fixe suffit-il là où rxode2 emploie LSODA ? » soit
MESURABLE plutôt que débattue. Réponse obtenue : sur `1cmt_iv_mm`, 59,5 % d'écart à 0,05, 0,01 ET
0,002 — identique à la décimale. L'intégration était déjà convergée."""
_dt_max_integration()::Float64 = _reglage_float("PKDT_B_DT_MAX", 0.05)

"""Attache à chaque sujet les valeurs de covariables TRANSFORMÉES.

Les sujets sont reconstruits plutôt que mutés : `SubjectData` est immuable, et le rester est ce qui
garantit qu'un ajustement ne modifie pas les données d'un autre. Un sujet absent de la table
conserve ses covariables d'origine — c'est le cas d'un jeu relu par `load_nonmem_csv`, où elles
viennent déjà du fichier."""
function _saemude_attach_covariates(mod::Module, sujets, table::AbstractDict)
    isempty(table) && return sujets
    SubjectData = getfield(mod, :SubjectData)
    return [begin
                add = get(table, s.id, nothing)
                if add === nothing
                    s
                else
                    Base.invokelatest(SubjectData, s.id, s.events, s.observations,
                                      merge(copy(s.covariates),
                                            Dict{String,Float64}(String(k) => Float64(v)
                                                                 for (k, v) in add)),
                                      s.occasion_covariates, s.time_covariates, s.reset_times)
                end
            end for s in sujets]
end

"""
    _saemude_cov_effects(mod, effets, model, structure) -> Vector{CovariateEffect}

Traduit les effets de covariables AppJP en effets du moteur — Y COMPRIS LE NOM DU PARAMÈTRE.

CE QUI ÉTAIT FAUX. Le pilier nomme les volumes d'un 2-cmt `V1`/`V2` ; le moteur les nomme
`V`/`VP`. Cette fonction passait le nom AppJP tel quel, et le moteur levait « targets unknown
parameter V1 ». Mesuré sur la POC v13 : sur vancomycine, `WT->V1`, `CRE->V1` et `AGE->V2` sont
sortis en FIT_FAILED — le couple attendu `WT->V1` n'a jamais été testé, et la sélection est allée
chercher `CRE->Q`, un effet de la créatinine sur la clairance intercompartimentale. Sur TOUTE
structure à deux compartiments, aucun effet sur un volume ne pouvait aboutir, et l'échec se
lisait comme un verdict statistique alors qu'il était un défaut de nommage.

La carte native→AppJP existait (`_saemude_appjp_param_names`) ; il manquait de l'appliquer dans
l'autre sens. Le `beta_name` garde la forme AppJP (`WT_on_V1`) : c'est lui que les exports lisent,
et il doit parler le vocabulaire du pilier. Les β reviennent par INDICE, pas par nom, donc le
chemin retour n'a rien à traduire.

Un paramètre qui n'est dans aucune des deux cartes lève ici, avec les deux listes : le moteur
lèverait de toute façon, mais sans dire ce qu'il attendait.

Traduit les effets de covariables AppJP en `CovariateEffect` du MOTEUR.

Les deux types portent le même nom et ne disent pas la même chose. Celui d'AppJP
(`state/model_state.jl`) décrit un effet à CHERCHER : il porte une `shape`, une source, un β estimé.
Celui du moteur décrit un effet à AJUSTER : `(covariate, parameter; beta_name, center, scale)`,
sans forme — parce que la TRANSFORMATION est déjà appliquée en amont (`transform_covariate`) et que
le moteur reçoit des valeurs déjà transformées dans `subject_covariates`. D'où `center = 0` et
`scale = 1` : recentrer une seconde fois décalerait l'effet d'un facteur que personne ne trace.
"""
function _saemude_cov_effects(mod::Module, effets, model=nothing, structure::AbstractString="")
    CovEff = getfield(mod, :CovariateEffect)
    isempty(effets) && return CovEff[]
    natifs = model === nothing ? String[] : collect(String, model.param_names)
    appjp = (model === nothing || isempty(structure)) ? natifs :
            _saemude_appjp_param_names(structure, natifs)
    # PAR PERMUTATION, PAS PAR POSITION. `_saemude_appjp_param_names` rend l'ordre canonique du
    # pilier (KA, CL, Q, V1, V2…), qui n'est pas celui du moteur : sur `2cmt_lag_Ffix` un zip
    # position par position envoyait V1 sur VP, V2 sur TLAG et CL sur Q. La permutation est celle
    # que `_fit_from_saemude` utilise déjà pour remettre θ dans l'ordre du pilier.
    perm = isempty(natifs) ? Int[] : _saemude_param_permutation(natifs, appjp)
    vers_natif = Dict{String,String}(appjp[i] => natifs[perm[i]] for i in eachindex(appjp))
    for n in natifs; get!(vers_natif, n, n); end          # un nom déjà natif passe tel quel
    out = CovEff[]
    for e in effets
        if e isa CovEff
            push!(out, e); continue
        end
        cov = String(getfield(e, :covariate)); par = String(getfield(e, :parameter))
        if !isempty(natifs) && !haskey(vers_natif, par)
            error("effet de covariable $(cov)->$(par) : paramètre inconnu de la structure " *
                  "$(structure) — noms AppJP $(appjp), noms moteur $(natifs)")
        end
        push!(out, Base.invokelatest(CovEff, cov, get(vers_natif, par, par);
                                     beta_name="$(cov)_on_$(par)", center=0.0, scale=1.0))
    end
    return out
end

"""
    _saemude_iov_bool_appjp(native_fit, perm, appjp) / _saemude_iov_float_appjp(…)

Lisent l'IOV dans `native_fit.diagnostics`, où le noyau la publie **clé par NOM de paramètre**
(`"iov_mask"`, `"iov_diag"`), et la rendent dans l'ordre AppJP.

Pourquoi par nom et non par permutation : `perm` donne l'indice NATIF d'une position AppJP, donc on
peut nommer le paramètre et interroger le dictionnaire. Une permutation de vecteur de plus serait
une occasion supplémentaire de poser κ sur le mauvais paramètre — et c'est exactement le genre de
décalage silencieux que ce chemin a déjà produit deux fois.

Absentes des diagnostics (ajustement SANS IOV), elles rendent vide : `any(fit.iov_mask)` reste
faux, et M3 continue de lire « pas d'IOV » comme avant.
"""
function _saemude_iov_bool_appjp(native_fit, perm::Vector{Int}, appjp::Vector{String})
    d = get(native_fit.diagnostics, "iov_mask", nothing)
    d isa AbstractDict || return Bool[]
    noms = native_fit.param_names
    return Bool[(1 <= perm[i] <= length(noms)) ? Bool(get(d, noms[perm[i]], false)) : false
                for i in eachindex(appjp)]
end

function _saemude_iov_float_appjp(native_fit, perm::Vector{Int}, appjp::Vector{String})
    d = get(native_fit.diagnostics, "iov_diag", nothing)
    d isa AbstractDict || return Float64[]
    noms = native_fit.param_names
    return Float64[(1 <= perm[i] <= length(noms)) ? Float64(get(d, noms[perm[i]], 0.0)) : 0.0
                   for i in eachindex(appjp)]
end

function _saemude_fit_saem(mod::Module, model, subjects; init, iiv_mask, options,
                           iov_mask=nothing, covariate_effects=nothing, eta_init=nothing)
    CovEff = getfield(mod, :CovariateEffect)
    eff = covariate_effects === nothing ? CovEff[] : Vector{CovEff}(collect(covariate_effects))
    return Base.invokelatest(getfield(mod, :fit_saem), model, subjects;
                             init=init, iiv_mask=iiv_mask, iov_mask=iov_mask,
                             covariate_effects=eff, eta_init=eta_init, options=options)
end

_saemude_predict_subject(mod::Module, model, theta, subject) =
    Base.invokelatest(getfield(mod, :predict_subject), model, theta, subject)

"""Les structures que le moteur SaemUDE expose AUJOURD'HUI. Le treillis 16 y sera exprimé par
`stages`/`lattice_saemude.jl` ; en attendant, toute autre structure demandée est un refus explicite
plutôt qu'un repli muet sur une structure voisine."""
const SAEMUDE_STRUCTURES = Dict(
    "1cmt_oral_Ffix" => "one_cmt_oral",
    "1cmt_lag_Ffix"  => "one_cmt_oral_lag",
    "1cmt_iv"        => "one_cmt_iv",
    "2cmt_oral_Ffix" => "two_cmt_oral",
    "2cmt_lag_Ffix"  => "two_cmt_oral_lag",
    "2cmt_iv"        => "two_cmt_iv",
    # ── TROIS TRADUCTIONS AJOUTÉES LE 2026-10-17, ET CE QU'ELLES CHANGENT ────────────────────
    # Le noyau porte 42 modèles intégrés, dont QUATRE formes closes gardées par
    # `_obs_all_on_central` ; leur dispatch (SaemUDE.jl:2434-2456) compare `model.name` à des noms
    # NATIFS. Cette table n'en traduisait que SIX, et `_saemude_resolve_model` composait tout le
    # reste par la grammaire EN GARDANT LE NOM APPJP — qui ne matche aucun nom du dispatch. Les
    # formes closes, et avec elles la SUPERPOSITION à l'équilibre de d5057a2 (« les fits de 6 h
    # tombent à quelques minutes »), étaient donc HORS D'ATTEINTE pour 36 structures, dont celle
    # de Woillard et celle du premier candidat M2 d'AADAPT.
    #
    # Coût mesuré le 2026-10-17, médiane par profil, chemin RÉEL du pilier (réécriture du `cmt`
    # comprise), et IDENTIQUE sur AADAPT, kb et Woillard — le jeu n'y est pour rien :
    #     2cmt_transit_Ffix  1264 µs → 33,6 µs   (×34)
    #     1cmt_transit_Ffix   289 µs → 12,8 µs   (×23)
    #     2cmt_zero_Ffix      377 µs → 33,9 µs   (×11)
    #
    # ⚠️ CES TROIS-LÀ ET PAS LES 36. Les structures MM n'ont de forme close dans AUCUNE des deux
    # voies : à θ identique elles rendent le MÊME résultat (écart 0 et 8e-16) et la voie native est
    # jusqu'à 6 fois PLUS LENTE. Il n'y a rien à y gagner. Peupler la table en bloc serait une
    # dépense sans contrepartie — et l'« écart de sémantique » de 974 que j'avais d'abord rapporté
    # était mon propre θ mal construit (`Vmax` au repli 1,0 d'un côté, 50 de l'autre).
    #
    # ÉPROUVÉ PAR `scripts/pillar_b/paire_formes_closes_lineaires.jl` : grille 0,4/0,7/1,0/1,5/2,5
    # sur CHAQUE paramètre, 10 800 / 6 480 / 10 800 points, ZÉRO repli `nothing`, pires écarts
    # 2,26e-05 / 5,51e-06 / 4,18e-05 contre une tolérance de 1e-4 déclarée avant la première
    # exécution. La comparaison se fait à solveur CONVERGÉ (dt_max = 0,005) : au 0,05 par défaut du
    # pilier, l'EDO porte SA PROPRE erreur de 1,29e-04, et c'est elle que le banc comptait d'abord
    # comme un désaccord. Brancher la forme close AMÉLIORE donc l'exactitude d'un facteur ~4.
    #
    # La LONGUEUR DE CHAÎNE est la même des deux côtés — `pk_axes_from_name` prend
    # `transit_n = n_transit()` par défaut et le natif appelle `n_transit()` : une seule source.
    # Et `model_name` de sortie reste le nom APPJP (adapter:1368, `model_name=String(structure)`),
    # donc aucun consommateur ne voit le nom natif.
    "2cmt_transit_Ffix" => "two_cmt_transit",
    "1cmt_transit_Ffix" => "one_cmt_transit",
    "2cmt_zero_Ffix"    => "two_cmt_iv_duration",
)

function _saemude_native_candidates(native::AbstractString)
    native == "V"  && return ("V", "V1")
    native == "VP" && return ("VP", "V2")      # 2 cmt : le périphérique unique est V2 côté AppJP
    m = match(r"^VP(\d+)$", native)           # 3 cmt et au-delà : VPk <-> Vk, sans nouvelle ligne
    m === nothing || return (String(native), "V" * m.captures[1])
    return (String(native),)
end

"""Noms AppJP des paramètres d'une structure, dans l'ORDRE AppJP.

Pour les structures enregistrées, la réponse est celle de `PK_MODELS` — c'est elle qui fait foi,
puisque c'est elle que lisent les masques d'IIV, les priors de covariables et le KB.

Pour les autres, la convention est ENGENDRÉE depuis les axes, dans l'ordre que `PK_MODELS` suit :
absorption, puis retard de dose, puis élimination, puis distribution. Le repli précédent rendait les
noms NATIFS (`V`, `VP2`) au lieu des noms AppJP (`V1`, `V2`) ; il ne s'en apercevait pas parce
qu'aucune structure hors `PK_MODELS` n'existait pour l'exercer."""
function _saemude_appjp_param_names(structure::AbstractString, native_param_names::Vector{String})
    if haskey(PK_MODELS, String(structure))
        return copy(PK_MODELS[String(structure)].params)
    end
    ax = try
        Base.invokelatest(getfield(_saemude_module(), :pk_axes_from_name), String(structure))
    catch
        nothing
    end
    ax === nothing && return [first(_saemude_native_candidates(p)) for p in native_param_names]

    n = ax.n_cmt
    abs_p  = ax.absorption === :fo ? ["KA"] : ax.absorption === :transit ? ["KTR"] : String[]
    dose_p = vcat(ax.lag ? ["TLAG"] : String[], ax.modelled_duration ? ["DUR"] : String[])
    elim_p = ax.elimination === :linear ? ["CL"] : ["Vmax", "Km"]
    # Un seul compartiment : le volume reste « V ». Deux : « Q, V1, V2 ». Au-delà, tout est indicé.
    dist_p = n == 1 ? ["V"] :
             n == 2 ? ["Q", "V1", "V2"] :
             vcat(["Q$(i)" for i in 2:n], ["V$(i)" for i in 1:n])
    return vcat(abs_p, dose_p, elim_p, dist_p)
end

"""Permutation qui transforme un vecteur en ordre natif SaemUDE vers l'ordre AppJP.

Exemple : `two_cmt_oral_lag` natif = [KA,CL,Q,V,VP,TLAG] alors qu'AppJP attend
[KA,TLAG,CL,Q,V1,V2]. La permutation vaut donc [1,6,2,3,4,5]."""
function _saemude_param_permutation(native_param_names::Vector{String},
                                    appjp_param_names::Vector{String})::Vector{Int}
    lookup = Dict{String,Int}()
    appjp_set = Set(appjp_param_names)
    for (i, native) in enumerate(native_param_names)
        for candidate in _saemude_native_candidates(native)
            candidate in appjp_set || continue
            haskey(lookup, candidate) || (lookup[candidate] = i)
        end
    end
    perm = Int[]
    for p in appjp_param_names
        haskey(lookup, p) ||
            error("saemude: aucun paramètre natif ne correspond au paramètre AppJP '$p' " *
                  "(natifs=$(join(native_param_names, ",")))")
        push!(perm, lookup[p])
    end
    length(unique(perm)) == length(perm) ||
        error("saemude: mapping de paramètres ambigu pour $(join(appjp_param_names, ","))")
    return perm
end

_saemude_reorder(v::AbstractVector, perm::Vector{Int}) = [Float64(v[i]) for i in perm]
_saemude_reorder_bool(v::AbstractVector{Bool}, perm::Vector{Int}) = [Bool(v[i]) for i in perm]

function _saemude_reorder_optional(v, perm::Vector{Int})
    if all(!isfinite, v)
        return missing
    end
    return _saemude_reorder(v, perm)
end

function _saemude_appjp_mask_to_native(mask::Vector{Bool}, perm::Vector{Int},
                                       native_n::Int)::Vector{Bool}
    native = fill(false, native_n)
    for (appjp_idx, native_idx) in enumerate(perm)
        native[native_idx] = mask[appjp_idx]
    end
    return native
end

"""
    _verifier_cles_init(init_overrides, effets_noyau, native_param_names, structure)

REFUSE au démarrage toute clé d'init qui ne correspond à RIEN dans le moteur, en listant ce qu'il
attend. Appelée par `engine_fit` une fois les effets de covariables CONVERTIS, donc quand les
`beta_name` que le noyau lira sont connus.

POURQUOI CE CONTRÔLE EST DANS LE CODE ET NON DANS UNE RELECTURE. Exigence du couloir O le
2026-10-05, après la SIXIÈME clé tombée dans le vide en une journée : j'avais écrit
`STUDY_on_V` au lieu de `STUDY_on_V1` dans un sbatch d'évaluation, en traduisant les noms de
paramètres vers les noms moteur. C'est faux — `_saemude_cov_effects` construit
`beta_name = "\$(cov)_on_\$(par)"` avec le nom **AppJP**, seul le champ `parameter` étant traduit —
et `parse_beta_init` ne pouvait pas le voir, les deux orthographes contenant `_on_`. La lecture de
la source m'a sauvé CETTE fois, mais, comme le couloir C l'a écrit pour le pathspec : **une règle
qu'il faut se rappeler n'est pas une règle en vigueur**. La septième occurrence doit tomber au
démarrage, pas coûter une mesure.

Les deux conventions COEXISTENT légitimement, et c'est précisément ce qui rend l'erreur facile :
  · les clés de β gardent les noms **AppJP** (`STUDY_on_V1`), par construction de `beta_name` ;
  · les clés `OM2_`/`IOV2_` et les θ sont TRADUITES vers les noms **natifs** par `_saemude_init`
    (`OM2_V1` → `OM2_V`), donc les deux orthographes y passent.
Ce contrôle accepte donc les deux pour `OM2_`/`IOV2_` et exige le nom du noyau pour les β.
"""
function _verifier_cles_init(init_overrides, effets_noyau, native_param_names::Vector{String},
                             structure::AbstractString)
    isempty(init_overrides) && return nothing
    attendus_beta = Set(String(getfield(e, :beta_name)) for e in effets_noyau)
    # Les deux orthographes admises pour une variance : native et AppJP.
    noms_var = Set{String}()
    for n in native_param_names
        push!(noms_var, uppercase(n))
        for a in _saemude_native_candidates(n)
            push!(noms_var, uppercase(a))
        end
    end
    inconnues = String[]
    for k in keys(init_overrides)
        ks = String(k)
        if occursin("_on_", ks)
            # ⚠️ UN AJUSTEMENT SANS EFFET NE JUGE PAS LES CLÉS DE β, et c'est ce qui manquait à ma
            # première version — elle a cassé trois jobs la nuit du 2026-10-05/06 (1246784_0/_1,
            # 1246787_1, code retour 1). M3 appelle `engine_fit` PLUSIEURS FOIS avec le MÊME
            # dictionnaire d'init et des ensembles d'effets DIFFÉRENTS : son `base_fit` est le
            # modèle SANS covariable. Les quatre β déclarés y sont donc légitimement inertes, et les
            # refuser refusait un appel juste. Le dictionnaire d'init est partagé par construction ;
            # une garde qui l'ignore interdit le motif au lieu de protéger contre une faute de
            # frappe.
            #
            # La garantie n'est pas perdue : le contrôle STRICT, qui liste les effets attendus, est
            # fait UNE FOIS par l'étage (`_m3_verifier_cles_beta`) contre les effets qu'il va
            # réellement ajuster, AVANT le premier ajustement. Et ici, tout ajustement QUI PORTE des
            # effets vérifie encore ses propres clés.
            isempty(attendus_beta) && continue
            ks in attendus_beta || push!(inconnues,
                "« $ks » n'est le beta_name d'AUCUN effet de covariable de ce modèle")
        elseif startswith(ks, "OM2_") || startswith(ks, "IOV2_")
            cible = startswith(ks, "IOV2_") ? uppercase(ks[6:end]) : uppercase(ks[5:end])
            cible in noms_var || push!(inconnues,
                "« $ks » ne désigne aucun paramètre de « $structure »")
        end
    end
    isempty(inconnues) && return nothing
    error("engine_fit : clé(s) d'init qui ne correspondent à RIEN dans le moteur — refusées au " *
          "démarrage plutôt qu'ignorées en silence :\n  " * join(inconnues, "\n  ") *
          "\n\nLe moteur attend, pour les β : " *
          (isempty(attendus_beta) ? "(aucun effet de covariable dans ce run)" :
           join(sort(collect(attendus_beta)), ", ")) *
          "\nEt pour les variances `OM2_<P>` / `IOV2_<P>`, l'un de ces noms : " *
          join(sort(collect(noms_var)), ", ") *
          "\n⚠️ Les β gardent les noms AppJP (`STUDY_on_V1`), les variances acceptent les deux " *
          "orthographes. C'est cette asymétrie qui a produit six clés dans le vide le 2026-10-05.")
end

function _saemude_init(native_param_names::Vector{String}, init_overrides)
    init = Dict{String,Float64}()
    for native in native_param_names
        if haskey(init_overrides, native)
            init[native] = Float64(init_overrides[native])
            continue
        end
        for appjp in _saemude_native_candidates(native)
            if haskey(init_overrides, appjp)
                init[native] = Float64(init_overrides[appjp])
                break
            end
        end
    end
    # LES CLÉS RÉSERVÉES PASSENT AUSSI, et sous le nom NATIF.
    #
    # `OM2_<PARAM>` (une variance d'effet aléatoire), `IOV2_<PARAM>` et `SIGMA_ADD` / `SIGMA_PROP`
    # initialisent Ω, l'IOV et l'erreur résiduelle, parce qu'un init apparié ne peut pas couvrir θ
    # seul (cap §10.2). Cette fonction filtrait sur les noms de paramètres : sans ce bloc, elles
    # étaient SILENCIEUSEMENT jetées en route, et `--init OM2_CL=0.08` n'aurait rien fait tout en
    # paraissant accepté. La traduction de noms s'applique : un `OM2_V1` déclaré côté AppJP devient
    # `OM2_V` côté natif, comme θ.
    # ⚠️ LA CASSE : ON NORMALISE LA CLÉ DE L'APPELANT AVANT DE LA CHERCHER (correctif du 2026-11-11).
    #
    # Cette boucle construisait la clé qu'elle CHERCHE en la mettant en capitales
    # (`prefixe * uppercase(native)`), puis la cherchait telle quelle chez l'appelant. Un appelant
    # qui écrit `OM2_Vmax` — c'est-à-dire tout appelant qui bâtit la clé depuis `param_names` —
    # n'était donc JAMAIS trouvé : la clé n'entrait pas dans `init`, le noyau ne la voyait pas, et
    # ω² retombait sur son défaut de 0,04 SANS ERREUR. `Vmax` et `Km` sont les seuls paramètres à
    # casse mixte du registre, donc seules les DIX structures à élimination saturable étaient
    # touchées — ce qui imitait un partage « forme close contre EDO » et a coûté huit hypothèses.
    #
    # MESURÉ le 2026-11-10 : sur le point de M2 de `sim_2cmt_oral_cov`, ω²_Vmax donné
    # 0.16883915440426286 et ÉVALUÉ 0.04, pour **85,74 points d'OFV** ; clé en capitales, l'écart
    # tombe à −2,295e-04, dans la bande de l'exactitude d'intégration mesurée à part (2,8e-04 à
    # 3,3e-04). Confirmé hors échantillon sur `sim_2cmt_oral_single` (−1,26e-08), où c'est Km qui
    # porte l'η : les deux paramètres à casse mixte sont exercés.
    #
    # ⚠️ ET LA GARDE DE 1068-1080 LAISSAIT PASSER, parce qu'elle compare `uppercase(ks[5:end])` aux
    # noms de paramètres : `OM2_Vmax` DÉSIGNE un paramètre réel, donc elle l'acceptait, puis le
    # consommateur la jetait. Une garde qui valide la clé que son consommateur abandonne. Le
    # correctif est donc CHEZ LE CONSOMMATEUR, pas dans les copies : seize sites bâtissaient cette
    # clé sans capitales, et deux rustines locales l'avaient déjà corrigée chacune pour soi.
    var_val = Dict{String,Float64}()      # clé EN CAPITALES -> valeur
    var_orth = Dict{String,String}()      # clé EN CAPITALES -> orthographe de l'appelant
    for kb in keys(init_overrides)
        ks = String(kb)
        (startswith(ks, "OM2_") || startswith(ks, "IOV2_")) || continue
        prefixe, nom = startswith(ks, "IOV2_") ? ("IOV2_", ks[6:end]) : ("OM2_", ks[5:end])
        kmaj = prefixe * uppercase(nom)
        # Deux clés qui ne diffèrent que par la casse : on REFUSE, au lieu d'en garder une au hasard
        # de l'ordre d'itération d'un Dict. Laquelle serait la bonne n'est pas devinable.
        if haskey(var_orth, kmaj) && var_orth[kmaj] != ks
            error("engine_fit : deux clés d'init ne diffèrent que par la CASSE — « " *
                  var_orth[kmaj] * " » et « " * ks * " ». Laquelle vaut n'est pas devinable : " *
                  "n'en passer QU'UNE.")
        end
        var_val[kmaj] = Float64(init_overrides[kb]); var_orth[kmaj] = ks
    end
    consommees = Set{String}()
    for prefixe in ("OM2_", "IOV2_")
        for native in native_param_names
            kn = prefixe * uppercase(native)
            if haskey(var_val, kn)
                init[kn] = var_val[kn]; push!(consommees, kn); continue
            end
            for appjp in _saemude_native_candidates(native)
                ka = prefixe * uppercase(appjp)
                if haskey(var_val, ka)
                    init[kn] = var_val[ka]; push!(consommees, ka); break
                end
            end
        end
    end
    # ET UNE CLÉ QUE PERSONNE N'A CONSOMMÉE LÈVE, en se nommant. C'est la garde qui manquait : sans
    # elle, la seule trace d'une clé perdue est un ω² au défaut, indistinguable d'un ω² voulu.
    # ⚠️ Une clé dont le paramètre EXISTE est consommée ici même si son masque d'IIV est faux —
    # c'est le noyau qui applique le masque, plus tard. Le refus ne vise donc que les clés qui ne
    # désignent AUCUN paramètre du modèle, dans aucune orthographe : le même ensemble que la garde
    # de 1068-1080, qu'elle ne vérifie que lorsque la structure est déclarée.
    orphelines = sort(collect(setdiff(keys(var_val), consommees)))
    isempty(orphelines) || error(
        "engine_fit : clé(s) de variance d'init qu'AUCUN paramètre du modèle ne consomme — " *
        "refusées plutôt qu'ignorées, parce qu'une clé perdue ne laisse pour trace qu'un ω² au " *
        "défaut :\n  " * join(orphelines, "\n  ") *
        "\nLes paramètres natifs de ce modèle : " * join(native_param_names, ", "))
    for k in ("SIGMA_ADD", "SIGMA_PROP")
        haskey(init_overrides, k) && (init[k] = Float64(init_overrides[k]))
    end
    # LES β DÉCLARÉS PASSENT, VERBATIM, et c'est le correctif du 2026-10-05 au soir.
    #
    # ⚠️ ILS NE PASSAIENT PAS. Cette fonction filtrait sur les noms de paramètres, les deux préfixes
    # de variance et les deux σ — jamais sur les clés de β. Le noyau sait pourtant les lire
    # (`SaemUDE.jl`, `haskey(init, b)` sur `beta_names`), et `--cov-init` les acheminait jusqu'ici :
    # elles mouraient à CETTE frontière. SEPTIÈME clé tombée dans le vide en une journée, et celle
    # que J'AI introduite ce matin en écrivant `--cov-init`.
    #
    # CE QUI L'A CACHÉE : le pas M canonique trouve β en UN pas de forme close depuis zéro. Les
    # rejeux arrivaient donc à β_HT ≈ −1,42 avec ou sans init honorée, et rien ne distinguait les
    # deux. Elle n'est apparue qu'à ZÉRO itération, où plus aucun pas M ne vient réparer l'oubli :
    # l'évaluation au point de FeRx a rendu β = 0,000000 sur les quatre effets (job 1246773), donc
    # un objectif calculé en un point qui n'était PAS celui déclaré.
    #
    # Les β gardent leur nom AppJP (`STUDY_on_V1`) : c'est `beta_name` qui le veut, et la
    # vérification de correspondance est faite par `_verifier_cles_init` AVANT d'arriver ici.
    for (k, v) in init_overrides
        occursin("_on_", String(k)) && (init[String(k)] = Float64(v))
    end
    return init
end

"""
    _saemude_options(mod, opts; …, evaluate_only)

⚠️ `evaluate_only = true` : ZÉRO itération, donc une ÉVALUATION de l'objectif au point déclaré, et
rien d'autre. Ni pas M, ni FIM, ni VPC.

POURQUOI CE MODE A DÛ ÊTRE ÉCRIT, et pourquoi il ne pouvait PAS être obtenu par un réglage. La
ligne qui suit valait `n_em = max(1, n_conv + n_se)`, et `n_se` vaut 100 par défaut sans être
réglable depuis la ligne de commande. Un `--n_burnin 0 --n_conv 0` donnait donc
`n_em = max(1, 0 + 100) = 100` : CENT itérations. Mesuré le 2026-10-05 sur le job 1246665, qui
annonçait une évaluation et a fait un réajustement — son point avait bougé sur θ, β ET σ, et il
rapportait `convergé = true`, ce que seule la boucle peut poser. Et même avec `n_se = 0` le
`max(1, …)` imposait UNE itération : **zéro était inatteignable**. C'est la seconde moitié de
l'avertissement du couloir O — « la garde couvre le NOM du drapeau, pas sa VALEUR ».

À QUOI IL SERT, au-delà du job qui l'a motivé : évaluer NOTRE objectif en un point DÉCLARÉ, donc
comparer notre vraisemblance à celle d'un moteur tiers AU MÊME POINT. C'est l'instrument de
l'évaluateur commun, et il sépare deux questions que rien ne séparait : « notre SAEM n'atteint pas
son optimum » et « notre objectif n'est pas la vraisemblance ».

Le `max(1, …)` est CONSERVÉ hors de ce mode : un budget nul demandé par inadvertance resterait un
ajustement d'une itération plutôt qu'une évaluation muette.
"""
function _saemude_options(mod::Module, opts; compute_se::Bool=true,
                          residual_error::Symbol=:combined,
                          extra_bic_params::Int=0,
                          vpc_nsim::Int=VPC_NSIM,
                          evaluate_only::Bool=false,
                          iov_structure::Symbol=:diagonal)
    n_em = evaluate_only ? 0 :
           max(1, Int(getproperty(opts, :n_conv)) + Int(getproperty(opts, :n_se)))
    # ── LA TOLÉRANCE D'ARRÊT N'EST TRANSMISE QUE SI ELLE EST DÉCLARÉE ────────────────────────
    # `-1.0` dans les options du pilier signifie « ne rien déclarer » : on ne passe alors PAS le
    # mot-clé, et le noyau garde SON défaut. Poser ici une valeur en dur la périmerait le jour où
    # le noyau change la sienne — l'erreur que j'ai faite le 2026-10-11 avec une trace annonçant
    # « plafond de Newton 4 » quand le noyau était à 50.
    _tol = Float64(getproperty(opts, :convergence_tol))
    _kw_tol = _tol >= 0.0 ? (; convergence_tol = _tol) : (;)
    return Base.invokelatest(getfield(mod, :SAEMOptions); _kw_tol...,
        n_burnin=evaluate_only ? 0 : Int(getproperty(opts, :n_burnin)),
        n_em=n_em,
        mh_per_iter=Int(getproperty(opts, :mh_per_iter)),
        # `iov_structure` ne vivait QUE dans la signature de `engine_fit` : il n'arrivait pas aux
        # options, donc le noyau prenait son défaut. Transporté ici avec `iov_mask` (2026-10-11).
        iov_structure=iov_structure,
        seed=Int(getproperty(opts, :seed)),
        gamma_exponent=Float64(getproperty(opts, :sa_exponent)),
        mstep_every=Int(getproperty(opts, :mstep_every)),
        mstep_maxiter=Int(getproperty(opts, :mstep_maxiter)),
        dt_max=_dt_max_integration(),
        residual_error=residual_error,
        compute_se=compute_se,
        # `0` désactivait la VPC ET la pcVPC (`nsim <= 0` court-circuite vers des résumés NaN,
        # SaemUDE.jl:3166) : le gate structural rendait donc `:unknown` sur TOUS les candidats
        # saemude — jamais `:pass`, quelle que soit la qualité du modèle — et M9 marquait
        # `vpc_coverage_90` / `pcvpc_coverage_90` « missing ». Le moteur savait pourtant les
        # calculer. Nombre partagé avec la VPC legacy pour que les deux moteurs soient jugés à la
        # même aune — cf. `VPC_NSIM` (stages.jl).
        # En évaluation seule, la VPC est inutile — elle simule `vpc_nsim` jeux pour des
        # diagnostics qu'on ne lira pas — et c'est elle, avec la FIM, qui faisait les cinq heures.
        vpc_nsim=evaluate_only ? 0 : vpc_nsim,
        max_seconds=_fit_budget_seconds(),
        # ⚠️ LES CONSTANTES D'UNE EXPRESSION DÉCOUVERTE SE PAIENT AU BIC. Sans ce transport, l'option
        # existe dans le noyau et personne ne la pose : une forme rendue par PySR entrerait avec un
        # seul paramètre facturé (le β du lien) alors qu'elle en porte k+1, et le ΔBIC la retiendrait
        # par construction. C'est la quatrième fois aujourd'hui qu'un argument existe des deux côtés
        # et ne traverse pas — après `iov_mask`, `iov_structure` et `convergence_tol`.
        extra_bic_params=max(0, extra_bic_params),
        n_chaines=_n_chaines_env(),
        min_sujets_chaines=_min_sujets_chaines_env(),
    )
end

_saemude_link(raw::Float64, link::Symbol) = link === :identity ? raw : exp(raw)

"""Construit l'événement de dose d'un sujet pour ce modèle.

⚠️ **UNE PERFUSION CONNUE PRIME SUR UNE DURÉE ESTIMÉE.** Trois régimes se rencontrent, et ils ne se
valent pas :

| donnée | ce qu'on sait | événement |
| --- | --- | --- |
| `RATE`/`TINF` renseignés | la durée est **connue** | débit et durée réels |
| structure à durée modélisée, rien dans la donnée | la durée est **à estimer** | `rate = -2` (NONMEM) |
| ni l'un ni l'autre | bolus | `rate = 0` |

Le cas qui manquait est le premier : `RATE` et `TINF` étaient déclarées colonnes structurelles — donc
exclues des covariables — et pourtant jamais lues. Estimer un paramètre que la donnée AFFIRME dépense
un degré de liberté pour retrouver un nombre déjà possédé, et déplace l'erreur sur les autres :
mesuré à −27 % sur CL et +33 % sur V."""
function _saemude_event_for_model(mod::Module, event_type, model, time::Float64, amt::Float64,
                                  cmt::Int, occasion::Int, ii::Float64,
                                  steady_state::Bool, ss_backfill::Int,
                                  modeled_duration_input::Bool;
                                  known_rate::Float64=0.0, known_duration::Float64=0.0)
    dose_cmt = Int(getfield(model, :dose_state))
    perfusion_connue = (isfinite(known_rate) && known_rate > 0) ||
                       (isfinite(known_duration) && known_duration > 0)
    event_cmt = (modeled_duration_input || perfusion_connue) ? dose_cmt : cmt
    rate, duration = if perfusion_connue
        (max(known_rate, 0.0), max(known_duration, 0.0))
    elseif modeled_duration_input
        (-2.0, 0.0)
    else
        (0.0, 0.0)
    end
    return Base.invokelatest(event_type, time, amt, event_cmt, occasion,
                             rate, duration, ii, steady_state, ss_backfill)
end

"""
    engine_obs_state(engine, structure) -> Int ou missing

L'état que le modèle de CE moteur observerait pour cette structure. `missing` quand le moteur ne
sait pas le dire (le legacy n'expose pas ses états).

Sert au diagnostic de M0 : comparer cet état au `CMT` que le FICHIER déclare. Voir
`_saemude_rewrite_observations` juste dessous — elle redirige l'un vers l'autre, pour de bonnes
raisons, et c'est cette redirection qui a rendu la contradiction muette sur pccp pendant des mois.
"""
engine_obs_state(::PKEngine, ::AbstractString) = missing
function engine_obs_state(::SaemUDEEngine, structure::AbstractString)
    try
        mod = _saemude_module()
        m = _saemude_resolve_model(mod, String(structure))
        return Int(getfield(m, :obs_state))
    catch
        return missing
    end
end

"""
    _saemude_rewrite_observations(mod, obs, model) -> même vecteur, ou un vecteur redirigé

Redirige le compartiment OBSERVÉ vers celui que la structure candidate observe réellement.

LE DÉFAUT QUE CECI ARRÊTE. Le `CMT` d'un fichier NONMEM numérote les compartiments du modèle qui a
PRODUIT les données ; il n'a aucun sens pour une autre structure candidate. `_event_state` accepte
pourtant tout indice de `1..n_states`. Mesuré le 2026-08-06 sur le treillis de 16 : **48 des 256
paires (jeu × candidat), soit 18,75 %, étaient ajustées EN LISANT LE MAUVAIS COMPARTIMENT** — un
candidat à transit (`obs_state = 4`) lisant l'état 2, c'est-à-dire le deuxième maillon de sa propre
chaîne d'absorption, sur des données orales à `CMT = 2`. Les candidats mal spécifiés étaient alors
pénalisés par un câblage faux et non par leur structure : le treillis comparait autre chose que ce
qu'il croyait comparer. Effet second, `_obs_all_on_central` échouait, la forme close était refusée,
et `2cmt_transit` passait de 27 s à 374 s.

QUAND ON NE TOUCHE À RIEN. Deux compartiments observés DISTINCTS sont une vraie multi-sortie : le
fichier fait autorité et la redirection ne s'applique pas — elle exige un `cmt` unique pour être
sans ambiguïté. Un `cmt` déjà correct rend le vecteur d'origine TEL QUEL, sans reconstruction.

⚠️ CE QU'ELLE REND MUET, et qu'il faut savoir en la lisant. Nécessaire pour la RECHERCHE de
structure, elle est aveugle pour la VÉRIFICATION d'une structure IMPOSÉE : la déclaration du fichier
ne peut plus contredire le modèle. Mesuré le 2026-10-01 sur `pccp_final_clean.csv` — 186 doses en
`CMT = 1`, 1 976 observations en `CMT = 5`, donc un central en 5 et une chaîne de QUATRE transferts,
alors que le candidat tournait avec un central en 4. Le fichier le disait depuis le début. On ne
retire pas la redirection — 18,75 % des paires en dépendent — on la fait PARLER : `_m0_diagnostic_cmt`
compare le `CMT` du fichier à `engine_obs_state` une fois, là où la structure est déclarée, et nomme
la longueur de chaîne qui aurait concordé.

⚠️ Cette fonction reconstruit champ par champ, jamais par le constructeur à trois arguments :
celui-ci remet `dvid`, `occasion`, la censure et les bornes de quantification à leurs valeurs par
défaut. Perdre une censure en corrigeant un compartiment échangerait un défaut contre un autre.
"""
function _saemude_rewrite_observations(mod::Module, obs, model)
    isempty(obs) && return obs
    cible = Int(getfield(model, :obs_state))
    cmts = unique(Int(getfield(o, :cmt)) for o in obs)
    # Multi-sortie réelle : le fichier fait autorité. Un cmt déjà juste : rien à reconstruire.
    (length(cmts) == 1 && first(cmts) != cible) || return obs
    Observation = getfield(mod, :Observation)
    return [Base.invokelatest(Observation,
                              Float64(getfield(o, :time)), Float64(getfield(o, :dv)), cible,
                              Int(getfield(o, :dvid)), Int(getfield(o, :occasion)),
                              Bool(getfield(o, :censored)), Float64(getfield(o, :loq)),
                              getfield(o, :censoring), Float64(getfield(o, :uloq)))
            for o in obs]
end

"""
    _saemude_rewrite_dose_events(mod, ev, model) -> même vecteur, ou un vecteur redirigé

Même règle pour l'ENTRÉE de la dose, et elle est tout aussi nécessaire.

La convention de `data/monolix_bench/tobramycin.csv` met la dose ET l'observation en `CMT = 2`.
Pour un `two_cmt_iv_duration` (`n_states = 2`, `dose_state = 1`), `_event_state` acceptait ce 2 et
plaçait le bolus dans le compartiment PÉRIPHÉRIQUE : le modèle était faux aux deux bouts. Plusieurs
`cmt` de dose distincts sont une administration multi-site, et là encore le fichier fait autorité.

Le débit, la durée, l'intervalle, l'état d'équilibre et son remplissage sont recopiés : ce sont eux
qui portent la perfusion documentée, dont l'ignorance biaise CL de −27 % et V de +33 %.
"""
function _saemude_rewrite_dose_events(mod::Module, ev, model)
    isempty(ev) && return ev
    cible = Int(getfield(model, :dose_state))
    cmts = unique(Int(getfield(e, :cmt)) for e in ev)
    (length(cmts) == 1 && first(cmts) != cible) || return ev
    DoseEvent = getfield(mod, :DoseEvent)
    return [Base.invokelatest(DoseEvent,
                              Float64(getfield(e, :time)), Float64(getfield(e, :amt)), cible,
                              Int(getfield(e, :occasion)), Float64(getfield(e, :rate)),
                              Float64(getfield(e, :duration)), Float64(getfield(e, :ii)),
                              Bool(getfield(e, :steady_state)), Int(getfield(e, :ss_backfill)),
                              Int(getfield(e, :ss_code)))
            for e in ev]
end

"""Applique les deux redirections aux sujets relus depuis le jeu SOURCE.

La voie « sujets AppJP » (`_saemude_subjects`) impose déjà `obs_state`/`dose_state` en
construisant les événements. La voie « jeu source » délègue à `load_nonmem_csv`, qui conserve
FIDÈLEMENT le `CMT` du fichier — c'est ce qu'on veut d'un lecteur, et c'est pourquoi la correction
appartient ici et non au lecteur. Sans elle, les étages qui relisent le jeu source ajustaient sur le
mauvais compartiment.

⚠️ CETTE PHRASE DISAIT « les étages de covariables, qui sont précisément ceux qui relisent le jeu
source ». C'EST FAUX, et ça m'a coûté une mesure le 2026-10-27 : M0 ET M2 relisent le fichier eux
aussi, depuis le 2026-10-02, et `test/lecture_source_m0_m2.jl` existe pour ça — son titre le dit
dans sa première ligne. La branche est `if isempty(source_dataset)`, donc TOUT appel du moteur
saemude avec un jeu passe par la relecture, M2 comprise ; le cache juste en dessous existe
précisément parce que M2 relit à CHAQUE ajustement (+33 % de temps sur un 1-cmt, mesuré le
2026-10-02). Lire cette phrase m'a fait croire que les ajustements candidats de M2 voyaient la
version RÉSUMÉE de `load_subjects` — ils voient le fichier : 34 sujets, 855 observations, 99
événements de dose et 99 remises à zéro sur `aadapt_occ_evid4.csv`, identiques à la table.
"""
function _saemude_remap_subjects(mod::Module, subjects, model)
    SubjectData = getfield(mod, :SubjectData)
    out = similar(subjects, 0)
    change = false
    for s in subjects
        ev0 = getfield(s, :events); ob0 = getfield(s, :observations)
        ev = _saemude_rewrite_dose_events(mod, ev0, model)
        ob = _saemude_rewrite_observations(mod, ob0, model)
        if ev === ev0 && ob === ob0
            push!(out, s); continue
        end
        change = true
        push!(out, Base.invokelatest(SubjectData, getfield(s, :id), ev, ob,
                                     getfield(s, :covariates), getfield(s, :occasion_covariates),
                                     getfield(s, :time_covariates), getfield(s, :reset_times)))
    end
    return change ? out : subjects
end

"""Le moteur doit-il collecter la trace des ingrédients du terme de Laplace ?

Relais côté Pilier B de `SaemUDE._laplace_trace_demandee`, qui lit `PKDT_B_LAPLACE_TRACE`. Le
pilier a besoin de le savoir SANS ajuster — pour dimensionner une campagne de KB, par exemple —
et la variable d'environnement est le seul interrupteur : la dupliquer en constante Julia ferait
diverger la question de la réponse."""
_laplace_trace_demandee()::Bool = get(ENV, "PKDT_B_LAPLACE_TRACE", "") in ("1", "true", "TRUE")

"""Relit le jeu de données SOURCE et en fait des sujets du moteur.

Délègue à `load_nonmem_csv` du moteur plutôt que de réimplémenter un lecteur : deux lecteurs
NONMEM dans un même dépôt finissent par diverger sur un détail — une colonne `ADDL`, une ligne
`EVID=2`, une concentration nulle — et l'écart devient un biais qu'aucun diagnostic ne montre."""
# Cache de la LECTURE du jeu source : des paires `(clé, sujets)`, au plus `_CACHE_LECTURE_MAX`, FIFO.
#
# M2 ajuste jusqu'à seize structures, chacune en plusieurs ajustements (échelle IIV × multistart), et
# chaque ajustement relit le fichier. Mesuré le 2026-10-02 sur `woillard_2011.csv` : relire le fichier
# coûte +33 % de temps sur un 1-cmt (47,0 s → 62,3 s) — un coût de LECTURE, pas de vraisemblance. Les
# sujets sont immuables (`SubjectData`) et jamais mutés (`_saemude_attach_covariates` reconstruit), donc
# partager l'objet lu entre ajustements est sûr, à une condition qu'il faut tenir : RIEN EN AVAL NE MUTE
# les observations partagées. C'est vrai parce que `_saemude_remap_subjects` est purement fonctionnel
# (adapter.jl, plus bas) : il construit de nouveaux `SubjectData` quand il réécrit un compartiment, et
# rend l'entrée inchangée sinon. Si un étage mutait ces objets, le cache deviendrait faux EN SILENCE.
# La clé inclut la date et la taille du fichier, si bien qu'un fichier réécrit pendant une session se relit.
#
# Pourquoi FIFO borné et non une entrée unique : aujourd'hui `covariate_columns` ne varie jamais dans
# un étage (aucun appelant ne le passe), et une entrée suffirait. Mais si un appelant le faisait varier
# d'un ajustement à l'autre, une entrée unique s'évincerait à chaque ajustement et le cache deviendrait
# une pessimisation (une relecture complète de plus à chaque fois). Huit entrées couvrent ce cas pour
# le même code. Le module SaemUDE n'entre pas dans la clé : c'est un singleton chargé une fois.
const _CACHE_LECTURE_MAX = 8
const _CACHE_LECTURE_SOURCE = Vector{Tuple{Any,Any}}()

function _saemude_subjects_from_dataset(mod::Module, source_dataset::AbstractString;
                                        dv_scale::Float64=1.0,
                                        covariate_columns::AbstractVector{<:AbstractString}=String[],
                                        ss_backfill::Int=max(N_SS_STEADY - 1, 0))
    isfile(source_dataset) || error("jeu source introuvable : $source_dataset")
    st = stat(source_dataset)
    cle = (abspath(source_dataset), st.mtime, st.size, dv_scale,
           collect(String, covariate_columns), ss_backfill)
    k = findfirst(e -> e[1] == cle, _CACHE_LECTURE_SOURCE)
    k === nothing || return _CACHE_LECTURE_SOURCE[k][2]
    sujets = Base.invokelatest(getfield(mod, :load_nonmem_csv), source_dataset;
                               dv_scale=dv_scale,
                               covariate_columns=collect(String, covariate_columns),
                               ss_backfill=ss_backfill)
    push!(_CACHE_LECTURE_SOURCE, (cle, sujets))
    length(_CACHE_LECTURE_SOURCE) > _CACHE_LECTURE_MAX && popfirst!(_CACHE_LECTURE_SOURCE)
    return sujets
end

"""Arguments de relecture du FICHIER SOURCE à passer à `engine_fit`, selon le moteur.

Le moteur qui relit le fichier (SaemUDE, nlmixr2) reçoit `source_dataset` : un événement par
administration, et non le régime résumé. Le moteur legacy n'accepte pas ce mot-clé et ajuste le
résumé — c'est son chemin historique, et il est gardé tel quel. Le choix est explicite ici plutôt
que laissé à un `MethodError` ou à un argument ignoré en silence."""
fichier_source_kw(::PKEngine, ::AbstractString, ::Float64) = (;)
function fichier_source_kw(::SaemUDEEngine, dataset::AbstractString, dv_scale::Float64)
    isempty(strip(String(dataset))) && return (;)
    return (source_dataset=String(dataset), source_dv_scale=dv_scale)
end

"""Étiquette de la lecture qui a servi à un ajustement : `fichier` ou `regime_resume`.

Elle s'écrit dans l'historique de l'état. Deux BIC ne se comparent que s'ils ont été calculés sur la
MÊME lecture (invariant §5.6) : un lecteur qui ne dit pas laquelle il a utilisée rend deux nombres
incomparables côte à côte, et c'est précisément le défaut que ce correctif referme."""
lecture_source_etiquette(kw::NamedTuple) = isempty(kw) ? "regime_resume" : "fichier"

function _saemude_subjects(mod::Module, model, subjects;
                           modeled_duration_input::Bool=false)
    DoseEvent = getfield(mod, :DoseEvent)
    Observation = getfield(mod, :Observation)
    SubjectData = getfield(mod, :SubjectData)
    out = Vector{SubjectData}()
    dose_cmt = Int(getfield(model, :dose_state))
    obs_cmt = Int(getfield(model, :obs_state))
    for s in subjects
        events = Vector{DoseEvent}()
        dose = Float64(getfield(s, :dose))
        ii = Float64(getfield(s, :ii))
        n_ss = Int(getfield(s, :n_ss))
        # Un sujet peut venir d'ailleurs que de `load_subjects` (fixtures, simulateurs) et n'avoir
        # aucun champ de perfusion : l'absence vaut « bolus », pas une erreur.
        kr = hasproperty(s, :rate)     ? Float64(getfield(s, :rate))     : 0.0
        kd = hasproperty(s, :duration) ? Float64(getfield(s, :duration)) : 0.0
        if isfinite(dose) && dose > 0.0
            if n_ss >= N_SS_STEADY && isfinite(ii) && ii > 0.0
                push!(events, _saemude_event_for_model(mod, DoseEvent, model, 0.0, dose,
                                                       dose_cmt, 1, ii, true, max(n_ss - 1, 0),
                                                       modeled_duration_input;
                                                       known_rate=kr, known_duration=kd))
            elseif n_ss > 1 && isfinite(ii) && ii > 0.0
                for k in reverse(0:n_ss-1)
                    push!(events, _saemude_event_for_model(mod, DoseEvent, model, -k * ii, dose,
                                                           dose_cmt, 1, NaN, false, 0,
                                                           modeled_duration_input;
                                                           known_rate=kr, known_duration=kd))
                end
            else
                push!(events, _saemude_event_for_model(mod, DoseEvent, model, 0.0, dose,
                                                       dose_cmt, 1, NaN, false, 0,
                                                       modeled_duration_input;
                                                       known_rate=kr, known_duration=kd))
            end
        end
        obs = Vector{Observation}()
        for (t, y) in zip(getfield(s, :times), getfield(s, :y))
            if isfinite(Float64(t)) && isfinite(Float64(y))
                push!(obs, Base.invokelatest(Observation, Float64(t), Float64(y), obs_cmt,
                                             obs_cmt, 1, false, NaN, :none, NaN))
            end
        end
        if !isempty(obs)
            push!(out, Base.invokelatest(SubjectData, String(getfield(s, :id)), events, obs,
                                         Dict{String,Float64}(),
                                         Dict{Int,Dict{String,Float64}}(),
                                         Dict{String,Vector{Tuple{Float64,Int,Float64}}}(),
                                         Float64[]))
        end
    end
    isempty(out) && error("saemude: aucun sujet AppJP convertible")
    return out
end

function _max_abs_corr_from_cov(cov::AbstractMatrix{<:Real})
    n = size(cov, 1)
    n <= 1 && return NaN
    vals = Float64[]
    for i in 1:n, j in (i+1):n
        denom = sqrt(max(Float64(cov[i, i]), 0.0) * max(Float64(cov[j, j]), 0.0))
        denom > 0.0 || continue
        c = Float64(cov[i, j]) / denom
        isfinite(c) && push!(vals, abs(c))
    end
    return isempty(vals) ? NaN : maximum(vals)
end

"""
    _correction_bic_covariables(effets, noms, masque, k_constantes, log_nobs, n_sujets) -> points à retirer

Un coefficient de covariable sur un paramètre PORTANT un effet aléatoire se paie log(sujets), pas
log(observations) : c'est la partition de Delattre, Lavielle et Poursat (2014), que Monolix suit, et un
tel coefficient s'estime à la vitesse du nombre de sujets. Un effet sur un paramètre sans η garde
log(observations). Les constantes d'une expression découverte se paient comme le coefficient de cette
expression, qui agit au niveau du sujet. Décision du propriétaire du 2026-11-07, pour les covariables
seules en v1.6 ; les paramètres structurels restent à log(observations) jusqu'à la v1.7, parce que la
politique structurelle a été entraînée sur ce BIC.
"""
function _correction_bic_covariables(effets, noms::AbstractVector{<:AbstractString},
                                     masque::AbstractVector{Bool}, k_constantes::Integer,
                                     log_nobs::Real, n_sujets::Integer)
    (isfinite(log_nobs) && n_sujets > 0) || return 0.0
    d = log_nobs - log(n_sujets)
    d > 0 || return 0.0
    avec_eta = Set(String(n) for (n, m) in zip(noms, masque) if m)
    n_coef = count(e -> String(e.parameter) in avec_eta, effets)
    return (n_coef + max(0, k_constantes)) * d
end

function _fit_from_saemude(native_fit, structure::AbstractString, appjp_param_names::Vector{String};
                           correction_bic::Float64=0.0)
    perm = _saemude_param_permutation(native_fit.param_names, appjp_param_names)
    rse = _saemude_reorder_optional(native_fit.rse_theta_pct, perm)
    se = _saemude_reorder_optional(native_fit.se_theta, perm)
    n_par = Int(get(native_fit.diagnostics, "bic_parameter_count", length(native_fit.theta_pop)))
    fim_cond = get(native_fit.diagnostics, "fim_condition_number", NaN)
    max_abs_corr = _max_abs_corr_from_cov(native_fit.covariance_theta)
    eta_map = size(native_fit.eta_map, 2) == length(native_fit.param_names) ?
              Matrix(native_fit.eta_map[:, perm]) :
              copy(native_fit.eta_map)
    return EngineFit(
        engine="saemude", model_name=String(structure), param_names=copy(appjp_param_names),
        theta=_saemude_reorder(native_fit.theta_pop, perm),
        raw=_saemude_reorder(native_fit.raw_pop, perm),
        omega=_saemude_reorder(native_fit.omega, perm),
        iiv_mask=_saemude_reorder_bool(native_fit.iiv_mask, perm), sigma_add=native_fit.sigma_add,
        sigma_prop=native_fit.sigma_prop,
        err_model=Symbol(get(native_fit.diagnostics, "residual_error", "combined")),
        ofv=native_fit.objective, bic=native_fit.bic - correction_bic, n_par=n_par,
        eta_map=eta_map,
        # Permuté comme `eta_map` : le noyau rend l'ordre NATIF, l'EngineFit expose l'ordre AppJP.
        eta_laplace=(let el = get(native_fit.diagnostics, "eta_laplace", nothing)
                         (el isa AbstractMatrix && size(el, 2) == length(native_fit.param_names)) ?
                             Matrix(el[:, perm]) : zeros(0, 0)
                     end),
        n_obs=Int(get(native_fit.diagnostics, "n_observations", 0)),
        acceptance=native_fit.acceptance, converged=native_fit.converged,
        # Les coefficients de covariables, dans l'ORDRE des effets fournis : M3 lit `betas[1]` pour
        # le candidat atomique qu'il vient de poser, et sans eux il lève.
        # ⚠️ LUS DANS LES DIAGNOSTICS, PAS COMME PROPRIÉTÉS. `hasproperty(native_fit, :iov_mask)`
        # et `:omega_k` étaient TOUJOURS faux : `SAEMFit` ne porte aucun champ d'IOV. Un ajustement
        # IOV réussi rendait donc `Bool[]` et `Float64[]`, et `_m4_omega_k_max` en tirait un NaN
        # qu'on lisait comme « κ non estimé ». Le noyau publie ces deux valeurs dans
        # `diagnostics`, clés par NOM de paramètre — donc aucune permutation à refaire ici.
        iov_mask=_saemude_iov_bool_appjp(native_fit, perm, appjp_param_names),
        omega_k=_saemude_iov_float_appjp(native_fit, perm, appjp_param_names),
        beta_names=copy(native_fit.beta_names), betas=copy(native_fit.betas),
        se_beta=isempty(native_fit.se_beta) ? missing : copy(native_fit.se_beta),
        rse_beta=isempty(native_fit.rse_beta_pct) ? missing : copy(native_fit.rse_beta_pct),
        rse=rse, se=se,
        fim_cond=isfinite(fim_cond) ? Float64(fim_cond) : missing,
        max_abs_corr=isfinite(max_abs_corr) ? max_abs_corr : missing,
        warnings=copy(native_fit.warnings), native=native_fit)
end

"""Ajuste une structure sur des sujets, par le moteur SaemUDE.

⚠️ `source_dataset` N'EST PAS UN CONFORT. Sans lui, les sujets viennent de `load_subjects`, qui
RÉSUME l'historique de doses en un régime unique — dose médiane, intervalle médian, nombre de doses
superposées. Une posologie irrégulière, une dose de charge, une perfusion documentée y disparaissent,
et le modèle est alors ajusté à un protocole qui n'a jamais eu lieu. Avec lui, le fichier est relu
tel quel par `load_nonmem_csv` et chaque administration devient un événement.

Cela compte dès qu'un jeu porte plus d'une dose par sujet : la cohorte vancomycine MIMIC-IV en compte
10,6 par sujet, à intervalles irréguliers."""
function engine_fit(::SaemUDEEngine, structure::AbstractString, subjects, init_overrides;
                    opts, iiv_mask::Union{AbstractVector{Bool},Nothing}=nothing,
                    compute_se::Bool=true, n_perturb::Int=2,
                    residual_error::Symbol=:combined,
                    extra_bic_params::Int=0,
                    iov_mask::Union{AbstractVector{Bool},Nothing}=nothing,
                    iov_structure::Symbol=:diagonal,
                    # ⚠️ ACCEPTÉ ET JAMAIS CÂBLÉ — il LÈVE désormais, voir le corps. La signature
                    # est conservée parce que le chemin legacy de `pipeline.jl` la passe encore ;
                    # le retrait viendra avec le nettoyage du legacy (couloir O, 2026-10-11).
                    occ_pat::Union{AbstractVector{<:Integer},Nothing}=nothing,
                    covariate_effects::AbstractVector=Any[],
                    subject_covariates::AbstractDict=Dict{String,Dict{String,Float64}}(),
                    source_dataset::AbstractString="",
                    source_dv_scale::Float64=1.0,
                    source_covariate_columns::AbstractVector{<:AbstractString}=String[],
                    # DÉPART DES MODES CONDITIONNELS, posable de l'extérieur. Sous `evaluate_only`
                    # le noyau fait zéro itération, donc `s1` — le point de départ de la recherche
                    # de Newton dans la marginale finale — reste à ZÉRO : réévaluer une estimation
                    # part froid et ne retrouve pas ses modes sur des sujets peu informatifs
                    # (mesuré le 2026-10-25 : 406,84 points d'écart sur 170 sujets à 3 obs, soit
                    # 2,39 par sujet). L'appelant qui a persisté `eta_map` le repose ici, et c'est
                    # le seul départ qui REPRODUISE l'appel de l'ajustement.
                    eta_init::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                    source_ss_backfill::Int=max(N_SS_STEADY - 1, 0),
                    # ÉVALUATION SEULE : zéro itération, pas de FIM, pas de VPC. Voir
                    # `_saemude_options`. Le multistart est incompatible avec ce mode — perturber
                    # un point qu'on vient de DÉCLARER n'évalue plus ce point — donc il est forcé
                    # à zéro et on le DIT plutôt que de l'ignorer.
                    evaluate_only::Bool=false)
    if evaluate_only && n_perturb != 0
        @warn "engine_fit : évaluation seule — `n_perturb` forcé à 0, un point déclaré ne se perturbe pas" n_perturb_demande=n_perturb
        n_perturb = 0
    end
    # ── `occ_pat` LÈVE : ACCEPTÉ MAIS JAMAIS CÂBLÉ AU NOYAU ──────────────────────────────────
    # Mesuré le 2026-10-11 : `occ_pat` n'existait QUE dans cette signature — zéro occurrence dans ce
    # corps, zéro dans tout `SaemUDE.jl`. M4 calculait pourtant le regroupement 186 profils → 73
    # patients (`patient_index_for`, qui lit `ORIG_ID`) et le passait ici, où il était jeté. Le
    # noyau dérivait donc ses patients de `_occasion_slices`, c'est-à-dire de l'occasion portée par
    # chaque sujet — 1 partout, faute d'une colonne `OCC` — et `_fit_saem_iov` rendait la réponse
    # NON-IOV sous l'étiquette IOV : 4 h 57 de calcul (job 1435993_4) à `code retour = 0`, BIC
    # identique AU BIT à la ligne `iiv_baseline`, `omega_k_max = NaN`, état `iov = false`. Le bras
    # annulé du 10-04 (17 h 51) portait le même défaut.
    #
    # Le regroupement doit venir des DONNÉES (ID = patient, colonne d'occasion nommée OCC) et non
    # d'un argument que le noyau ne lit pas. La signature est CONSERVÉE — `pipeline.jl` la passe
    # encore sur le chemin legacy — mais un `occ_pat` non vide est désormais un REFUS, jamais un
    # abandon silencieux.
    if occ_pat !== nothing && !isempty(occ_pat)
        error("engine_fit(SaemUDEEngine) : `occ_pat` est un parametre ACCEPTE MAIS NON CABLE au " *
              "noyau - il n'est lu nulle part dans SaemUDE.jl, et le passer a produit un " *
              "ajustement NON-IOV presente comme IOV (job 1435993_4, 4 h 57). Le regroupement " *
              "patient/occasion doit venir des DONNEES : fournir un jeu ou ID est le PATIENT et " *
              "la colonne d'occasion s'appelle OCC (ou OCCASION/OCCID/VISIT), et ne pas passer " *
              "`occ_pat`. Pour la replique Woillard : woillard_2011.csv est cle par PROFIL " *
              "(186 ID, patient dans ORIG_ID, occasion dans PERI) et ne convient donc pas a un " *
              "ajustement IOV tel quel.")
    end

    mod = _saemude_module()
    model = _saemude_resolve_model(mod, String(structure))
    appjp_param_names = _saemude_appjp_param_names(structure, model.param_names)
    perm = _saemude_param_permutation(model.param_names, appjp_param_names)
    # ⚠️ PAS D'IIV SUR `Km` PAR DÉFAUT.
    #
    # `Km` individuel n'est quasiment jamais estimable : il n'y a pas assez d'information par sujet
    # pour séparer un `Km` propre à l'individu de son `Vmax`. Avec η_Km libre, population et
    # individus s'échangent la valeur indéfiniment — une crête dans l'espace (Km, η_Km, Vmax) que ni
    # le solveur, ni les noyaux MCMC, ni l'étape M ne touchent : les trois ont été testés et écartés.
    #
    # Mesure (4 graines par structure, plan de référence, 60 sujets, bruit 5 %) :
    #   1cmt_iv_mm         59,5 % · 3/4 convergés  ->   48,3 % · 4/4
    #   2cmt_iv_mm       5444,3 % · 1/4            ->  160,8 % · 4/4
    #   1cmt_oral_mm    78647,1 % · 0/4            ->  416,4 % · 4/4
    # Convergence 7/16 -> 15/16. C'est aussi la pratique pharmacométrique établie.
    #
    # ⚠️ Le défaut n'est PAS entièrement réglé : `Km` reste biaisé (161 %, 416 %) même sans η. Ce qui
    # est réglé, c'est l'EFFONDREMENT de la convergence — à ne pas confondre. Un appelant qui passe
    # explicitement `iiv_mask` reste maître de son masque.
    mask = if iiv_mask === nothing
        [p != "Km" for p in appjp_param_names]
    else
        Vector{Bool}(iiv_mask)
    end
    length(mask) == length(appjp_param_names) ||
        error("iiv_mask de longueur $(length(mask)) pour $(length(appjp_param_names)) paramètres ($structure)")
    native_mask = _saemude_appjp_mask_to_native(mask, perm, length(model.param_names))
    saem_subjects = if isempty(source_dataset)
        _saemude_subjects(mod, model, subjects)
    else
        # Le FICHIER fait foi sur les DOSES : un événement par administration, avec son débit et
        # sa durée. Il ne fait PAS foi sur le NUMÉRO de compartiment, qui décrit le modèle ayant
        # produit les données et non la structure qu'on essaie — d'où la redirection ci-dessous,
        # sans laquelle 18,75 % des paires (jeu × candidat) s'ajustaient sur le mauvais état.
        _saemude_remap_subjects(mod,
            _saemude_subjects_from_dataset(mod, source_dataset; dv_scale=source_dv_scale,
                                           covariate_columns=source_covariate_columns,
                                           ss_backfill=source_ss_backfill),
            model)
    end
    # GARDE DE COHÉRENCE DES SUJETS (couloir B, 03/10). `load_subjects` écarte des sujets (`kept_ids`),
    # alors que `load_nonmem_csv` lit tout le fichier. Mesuré le 02/10 : 186/186 sur woillard_2011.csv
    # et 100/100 sur la vancomycine — les deux s'accordent en pratique. Si un jeu les sépare, la
    # vraisemblance porterait sur un jeu que les diagnostics de l'étage ne décrivent pas, et `n_obs`
    # changerait sans bruit : on le dit ici.
    if !isempty(source_dataset) && length(saem_subjects) != length(subjects)
        @warn "engine_fit : jeu relu et sujets de l'étage diffèrent — la vraisemblance et les diagnostics ne portent pas sur le même jeu" n_fichier=length(saem_subjects) n_etage=length(subjects) source=source_dataset
    end
    init = _saemude_init(model.param_names, init_overrides)
    # Les effets CONVERTIS, construits une fois ici pour que le contrôle des clés d'init porte sur
    # les `beta_name` que le noyau lira réellement — et non sur ceux qu'on croit qu'il lira.
    effets_noyau = _saemude_cov_effects(mod, covariate_effects, model, structure)
    _verifier_cles_init(init_overrides, effets_noyau, collect(String, model.param_names),
                        String(structure))
    # ⚠️ ET ON VÉRIFIE L'ARRIVÉE, PAS SEULEMENT L'ORTHOGRAPHE. `_verifier_cles_init` compare les
    # clés aux `beta_name` ATTENDUS : `STUDY_on_V1` y passait, et mourait ensuite dans
    # `_saemude_init`, qui ne les transmettait pas. Une garde qui valide un nom sans vérifier que la
    # valeur ARRIVE est exactement le défaut qu'elle prétend fermer — c'est ce qui a rendu void
    # l'évaluation du job 1246773. On confronte donc le dictionnaire REMIS AU NOYAU à ce qui a été
    # déclaré.
    for (k, v) in init_overrides
        ks = String(k)
        occursin("_on_", ks) || continue
        (haskey(init, ks) && init[ks] == Float64(v)) || error(
            "engine_fit : le β déclaré « $ks » = $v N'EST PAS ARRIVÉ au noyau (présent dans " *
            "l'init remise : $(haskey(init, ks))). Une clé acceptée à l'orthographe mais perdue " *
            "en route est le défaut que la garde doit fermer, pas produire.")
    end
    native_options = _saemude_options(mod, opts; compute_se=compute_se,
                                      residual_error=residual_error,
                                      extra_bic_params=extra_bic_params,
                                      evaluate_only=evaluate_only,
                                      iov_structure=iov_structure)
    # ⚠️ LES VALEURS DE COVARIABLES DOIVENT ÊTRE ATTACHÉES AUX SUJETS, et ce sont les valeurs
    # TRANSFORMÉES qui comptent. `subject_covariates` porte le résultat de `transform_covariate`
    # (log-ratio centré sur la médiane, z-score, ou binaire) ; la colonne brute du fichier porte,
    # elle, les unités d'origine. Attacher la mauvaise décalerait l'effet d'un facteur que rien ne
    # trace — et ne rien attacher fait lever le moteur : « Subject 1 is missing covariate WT ».
    saem_subjects = _saemude_attach_covariates(mod, saem_subjects, subject_covariates)

    # ── LE MASQUE D'IOV EST TRADUIT ET TRANSMIS ──────────────────────────────────────────────
    # ⚠️ IL NE L'ÉTAIT PAS. Mesuré le 2026-10-11 : cet appel passait `iiv_mask`, `options`,
    # `n_seeds` et `covariate_effects` — et NI `iov_mask`, NI `iov_structure`, NI `occ_pat`. Les
    # trois étaient acceptés par la signature et jetés. **Le moteur saemude n'avait donc JAMAIS
    # ajusté d'IOV par ce chemin**, ce qui explique exactement ce que M4 a écrit le même jour : la
    # ligne `iov,imposed_replication` portait un BIC identique AU BIT à la ligne `iiv_baseline`
    # (−17577,737246336073 des deux côtés), `delta_bic = 0.0`, `omega_k_max = NaN`. Ce n'était pas
    # un ajustement IOV dégénéré : c'était le MÊME ajustement non-IOV, relancé.
    #
    # Le masque arrive en ordre AppJP et le noyau attend l'ordre natif — la même traduction que
    # `native_mask`, par la même fonction. L'oublier aurait posé κ sur le mauvais paramètre.
    native_iov = nothing
    if iov_mask !== nothing
        length(iov_mask) == length(appjp_param_names) ||
            error("engine_fit : `iov_mask` a $(length(iov_mask)) entrées pour " *
                  "$(length(appjp_param_names)) paramètres AppJP ($(join(appjp_param_names, ", ")))")
        native_iov = _saemude_appjp_mask_to_native(collect(Bool, iov_mask), perm,
                                                   length(model.param_names))
    end

    # ── PRÉ-CONTRÔLE, ET IL EST ICI PARCE QUE LE MULTISTART AVALE LES EXCEPTIONS ─────────────
    # `_saemude_fit_multistart` entoure chaque graine d'un `try/catch` : un refus levé par le noyau
    # y serait transformé en « cette graine a échoué », et le refus que je viens d'y poser ne
    # remonterait jamais. Le contrôle est donc fait AVANT, sur les sujets CONVERTIS — ce que le
    # noyau verra réellement, et non ce que le pilier peut déduire d'`ORIG_ID`.
    if native_iov !== nothing && any(native_iov)
        _occ_max = 0
        for sj in saem_subjects
            _occ_max = max(_occ_max, length(unique(o.occasion for o in sj.observations)))
        end
        _occ_max > 1 || error(
            "engine_fit : IOV demandée (κ sur " *
            join([appjp_param_names[i] for i in eachindex(iov_mask) if iov_mask[i]], ", ") *
            ") mais AUCUN des $(length(saem_subjects)) sujets convertis ne porte plus d'une " *
            "occasion : κ serait inidentifiable et l'ajustement rendrait la reponse NON-IOV sous " *
            "l'etiquette IOV. Le chargeur ne reconnait comme colonne d'occasion que OCC, " *
            "OCCASION, OCCID, VISIT. REMEDE : un jeu ou ID est le PATIENT et la colonne " *
            "d'occasion porte l'un de ces noms. `woillard_2011.csv` est cle par PROFIL " *
            "(186 ID, patient dans ORIG_ID, occasion dans PERI) et ne convient donc pas tel quel.")
    end

    # ⚠️ `eta_init` ARRIVAIT EN ORDRE APPJP DANS UN NOYAU QUI ATTEND L'ORDRE NATIF. La sortie est
    # permutée (`eta_map = native_fit.eta_map[:, perm]`, ligne 1430) et l'entrée ne l'était PAS :
    # dès que `perm` n'est pas l'identité — latence [KA,TLAG,CL,V] -> [1,4,2,3], ordre zéro
    # [DUR,CL,V] -> [3,1,2] et [DUR,CL,Q,V1,V2] -> [5,1,2,3,4] — le départ chaud arrivait avec
    # ses colonnes MÉLANGÉES. C'est la cause des 19 refus du témoin de persistance de MetaPK sur
    # latence et ordre zéro, quand fo et transit (permutation identité) tenaient 38 sur 38 ;
    # son contrôle falsifiant (job 1700809) ramène les 19 à |Δ| ≤ 4,5e-7, dont un cas à +58 328.
    # `Mn[:, perm] = M` est l'inverse exact de `M = natif[:, perm]`. La garde de taille est celle
    # de la sortie : une matrice dont les colonnes ne sont pas les paramètres passe inchangée.
    eta_init_natif = eta_init
    if eta_init !== nothing && size(eta_init, 2) == length(model.param_names) && perm != 1:length(perm)
        eta_init_natif = Matrix{Float64}(undef, size(eta_init, 1), size(eta_init, 2))
        eta_init_natif[:, perm] = eta_init
    end
    native_fit = _saemude_fit_multistart(mod, model, saem_subjects; init=init,
                                        iiv_mask=native_mask, options=native_options,
                                        n_seeds=_n_graines_effectif(evaluate_only),
                                        iov_mask=native_iov,
                                        covariate_effects=effets_noyau,
                                        eta_init=eta_init_natif)
    # La pénalité du noyau reste k·log(n_obs) ; ce pilier corrige ici, en un seul endroit, la part des
    # covariables. log(n_obs) est relu sur ce que le noyau a facturé, pour ne pas recompter autrement.
    _n_par = Int(get(native_fit.diagnostics, "bic_parameter_count", 0))
    _log_nobs = _n_par > 0 ? (native_fit.bic - native_fit.objective) / _n_par : NaN
    _masque = iiv_mask === nothing ? fill(true, length(appjp_param_names)) : collect(Bool, iiv_mask)
    _corr = _correction_bic_covariables(covariate_effects, appjp_param_names, _masque,
                                        extra_bic_params, _log_nobs, length(saem_subjects))
    return _fit_from_saemude(native_fit, structure, appjp_param_names; correction_bic=_corr)
end

"""Le mode reproductible, LU ICI AUSSI. Deux lecteurs pour UNE variable, et c'est délibéré :
`PKDT_B_DETERMINISTE` gouverne des sites dans les DEUX couches — le saut de graine est ici, les six
autres sont dans le noyau — et faire traverser la frontière à un appel pour lire une variable
d'environnement coûterait un `invokelatest` là où cinq lignes suffisent. Le nom porte le suffixe
`_appjp` pour qu'un `grep` ne les confonde pas. La SÉMANTIQUE est celle de `SaemUDE._mode_deterministe`,
et c'est la docstring de celui-là qui porte l'inventaire des sept sites et la raison du désarmement."""
function _mode_deterministe_appjp()
    v = lowercase(strip(get(ENV, "PKDT_B_DETERMINISTE", "")))
    isempty(v) && return false
    v in ("1", "true", "oui", "on") && return true
    v in ("0", "false", "non", "off") && return false
    error("PKDT_B_DETERMINISTE = « $v » : attendu 1/0, true/false, on/off, ou vide")
end

"""Nombre de graines EFFECTIF : une seule sous `evaluate_only`.

L'argument est celui qui force déjà `n_perturb` à zéro dans `engine_fit` — perturber un point
qu'on vient de DÉCLARER n'évalue plus ce point — et il vaut pour les graines : sous
`evaluate_only`, `n_em` et `n_burnin` valent 0, donc aucun tirage MH n'a lieu et les trois graines
évaluent le MÊME objectif au MÊME θ. MESURÉ avant d'être écrit (job 1700826, identité T4+IOV au
plafond 500) : une graine rend 6038.476449036043 contre 6038.476449036043 à trois graines, écart
+0,000000000000. Le gain est d'un facteur 3 sur toute évaluation à θ fixe.

⚠️ CELA NE VAUT QUE POUR UNE ÉVALUATION. Pour un AJUSTEMENT, les graines comptent : sur les 75
ajustements linéaires de la calibration de MetaPK, une graine 2 ou 3 gagne dans 58,7 % des cas.
Les deux phrases vont ensemble ; séparées, elles se contredisent."""
_n_graines_effectif(evaluate_only::Bool) = evaluate_only ? 1 : _n_graines()

# ⚠️ `_n_graines_pour_chaines` A ÉTÉ RETIRÉE, et son absence est une décision.
#
# Elle liait le nombre de graines à K — « une seule graine si K > 1 » — sur l'idée que les deux
# mécanismes répondent au même risque et que les empiler le paie deux fois. MESURÉ, c'est FAUX : le
# bras K5 × 3 de MetaPK (job 1701268) montre que la sélection du multistart RATTRAPE tous les mauvais
# modes de K5 × 1 — étendue du BIC 1,61 contre 80,40 à K1 × 3, aucun mode TLAG → 0 — pour un mur de
# 1,95 fois seulement. Les deux mécanismes sont donc COMPLÉMENTAIRES et non redondants : les chaînes
# trouvent le maximum, la sélection écarte les départs qui l'ont manqué.
#
# D'où la règle adoptée : TROIS GRAINES QUEL QUE SOIT K, c'est-à-dire `_n_graines_effectif`, qu'une
# déclaration `PKDT_B_N_GRAINES` continue de court-circuiter. Ce commentaire reste pour que personne
# ne « réoptimise » en re-liant les deux : `kchaines_regles_adoptees.jl` le refuse désormais.

"""Le BIC d'une graine, LU OÙ IL EST : le champ de la structure, pas une clé de diagnostics.

Le repli sur les diagnostics est gardé pour un noyau qui publierait la clé, mais il ne peut plus
MASQUER l'absence : un retour non fini fait lever l'appelant au lieu de garder la graine 1."""
function _saemude_bic_de_graine(f)
    hasproperty(f, :bic) && isfinite(Float64(f.bic)) && return Float64(f.bic)
    return Float64(get(f.diagnostics, "bic", NaN))
end

"""Une graine ARRÊTÉE PAR L'HORLOGE (L22 a) : son SAEM s'est arrêté sur son budget
(`stopped_on_time_budget`), ou elle a levé une exception l'échéance du candidat passée. Une marginale non
finie (`marginal_truncated`) n'est PAS une coupure d'horloge et n'est pas comptée."""
function _graine_coupee_par_horloge(f, err)
    f === nothing && return err !== nothing && fit_deadline_expired()
    d = hasproperty(f, :diagnostics) ? f.diagnostics : Dict{String,Any}()
    return get(d, "stopped_on_time_budget", false) === true
end

"""Le budget d'une graine du multistart : le sien, borné par le temps qui reste à l'échéance du CANDIDAT
quand elle est armée (L22). Sans échéance, ou en mode reproductible, il est rendu tel quel."""
function _budget_graine(b::Float64)
    (_FIT_DEADLINE[] > 0 && b > 0 && !_mode_deterministe_appjp()) || return b
    return min(b, max(1.0, _FIT_DEADLINE[] - time()))
end

"""Ajuste sur `n_seeds` graines et garde le MEILLEUR BIC.

Comparer entre eux des minimums sur k tirages est légitime tant que k est le MÊME pour tous les
candidats — même argument que le pool d'IIV comparable : le biais vers le bas est réel, mais
identique partout. Comparer un min-sur-3 à un tirage unique ne le serait pas.

Un ajustement qui échoue ne fait pas échouer les autres : on rend le meilleur de ce qui a abouti.
Une graine dont le BIC n'est pas fini sert quand même de repli si AUCUNE ne l'est, faute de quoi
trois graines dégénérées rendraient `nothing` là où une seule rendait un ajustement exploitable."""
function _saemude_fit_multistart(mod::Module, model, subjects; init, iiv_mask, options,
                                 n_seeds::Int=3, iov_mask=nothing, covariate_effects=nothing,
                                 eta_init=nothing)
    meilleur = nothing
    meilleur_bic = Inf
    derniere_erreur = nothing
    graines_sautees = 0
    # θ de CHAQUE graine, pas seulement de la meilleure : l'étendue inter-graines d'un paramètre
    # est ce qui permet d'attribuer une non-convergence à CE paramètre plutôt qu'au modèle
    # entier (voir `parameter_estimability`).
    graines = Dict{String,Any}[]
    candidat_borne = _FIT_DEADLINE[] > 0 && !_mode_deterministe_appjp()
    coupe_ici = false
    for k in 1:max(1, n_seeds)
        # L'ÉCHÉANCE DU CANDIDAT S'APPLIQUE ENTRE LES GRAINES. Sans ce test, `max_seconds` bornait
        # chaque graine séparément et le budget se payait `n_seeds` fois : 30 minutes demandées,
        # 90 dépensées pour le seul multistart, et jusqu'à 4 h 30 en comptant les barreaux d'IIV.
        # On ne saute jamais la PREMIÈRE graine — un candidat sans aucun ajustement n'est pas un
        # candidat, et rendre `nothing` ici ferait disparaître une structure de la comparaison
        # pour une raison de temps, ce qui est exactement le genre de silence qu'on refuse.
        # ⚠️ EN MODE REPRODUCTIBLE, L'ÉCHÉANCE NE SAUTE AUCUNE GRAINE. Sans cela l'horloge
        # choisirait le MODÈLE : MetaPK a mesuré la même paire achevant 2 graines en calibration et
        # 3 au profil, donc deux résultats selon le nœud — et depuis que la sélection fonctionne
        # (32695364) c'est le BIC retenu qui en dépend. Les sept sites de l'horloge sont désarmés
        # ensemble, côté noyau comme ici : voir `_mode_deterministe` dans SaemUDE.jl.
        # L22 (a) : une graine déjà coupée par l'horloge rend le candidat non évalué ; payer les suivantes
        # ne changerait plus ce verdict.
        #
        # ⚠️ `meilleur !== nothing` CONTREDISAIT LA PHRASE CI-DESSUS, et seulement dans le cas qui
        # coûte le plus. Signalé par le couloir MetaPK le 2026-10-31, puis MESURÉ par un contrôle
        # APPARIÉ, même machine et même sonde, l'échéance de candidat ARMÉE (`set_fit_deadline!(1.0)`,
        # 80 sujets, 500+500 itérations) pour que la coupure se détecte et que la seule chose qui
        # puisse trancher soit cette clause :
        #     avant : **3 graines payées** (message « 3 graine(s) ont abouti », BIC NaN, NaN, NaN)
        #     après : **1 graine payée**
        # Quand l'horloge coupe la graine 1, `meilleur` reste `nothing` : la conjonction désarmait
        # la sortie et l'on payait deux graines dont le verdict était DÉJÀ fixé — « non évalué » ne
        # redevient pas « évalué » parce qu'on insiste.
        # ⚠️ LE COMPTE EST LE SIGNAL, PAS LA DURÉE. Les deux bras mesurent 27,9 s et 23,7 s de bout
        # en bout, et l'écart y est noyé dans la compilation : sur ce fichier, une durée de premier
        # appel ne mesure pas un coût (même piège que le facteur 66 payé le matin même).
        #
        # LES DEUX DÉCLENCHEURS N'ONT DONC PAS LA MÊME CONDITION, et c'est le fond :
        #   · `coupe_ici` — une graine a été coupée par l'horloge. Le candidat est non évalué par la
        #     règle L22 elle-même, donc on sort SANS exiger d'avoir déjà un `meilleur`.
        #   · `fit_deadline_expired()` seul — l'échéance est passée mais rien n'a été coupé. Là on
        #     exige `meilleur !== nothing`, pour la raison écrite plus haut : sortir les mains vides
        #     ferait disparaître une structure de la comparaison pour un motif de TEMPS.
        # Le `k > 1` reste dans les deux cas : la première graine tourne toujours.
        if k > 1 && !_mode_deterministe_appjp() &&
           (coupe_ici || (fit_deadline_expired() && meilleur !== nothing))
            graines_sautees = max(1, n_seeds) - k + 1
            break
        end
        # ⚠️ L22 — LE BUDGET D'UNE GRAINE EST BORNÉ PAR LE TEMPS QUI RESTE AU CANDIDAT. `options.max_seconds`
        # est calculé UNE fois, avant la graine 1 ; la graine 2 ou 3 repartait donc avec le budget ENTIER
        # même lancée à une minute de l'échéance, et le test ci-dessus ne coupe qu'ENTRE les graines.
        # Mesuré sur la table des tenus à part (corpus v1) : les paires coupées à 3 600 s duraient ~6 000 s
        # en moyenne, une graine de l'élagage finissant 40 min APRÈS l'échéance ; elles faisaient 85 % du
        # CPU de la table. Une paire qui ne s'approche pas de l'échéance est inchangée au bit : seule la
        # coupure, qui ne joue que près de l'échéance, voit la nouvelle valeur. Mode reproductible :
        # inchangé (le noyau y ignore tout budget).
        opts_k = k == 1 ? options :
                 Base.invokelatest(getfield(mod, :_options_with_seed), options, options.seed + k - 1;
                                   max_seconds=_budget_graine(options.max_seconds))
        f = try
            _saemude_fit_saem(mod, model, subjects; init=init, iiv_mask=iiv_mask, options=opts_k,
                              iov_mask=iov_mask, covariate_effects=covariate_effects,
                              eta_init=eta_init)
        catch err
            derniere_erreur = err
            nothing
        end
        if candidat_borne && _graine_coupee_par_horloge(f, f === nothing ? derniere_erreur : nothing)
            coupe_ici = true
            _HORLOGE_A_COUPE[] = true
        end
        f === nothing && continue
        # ⚠️ CETTE SÉLECTION ÉTAIT INERTE, ET ELLE L'ÉTAIT SUR LES DEUX CHEMINS. Elle lisait
        # `get(f.diagnostics, "bic", NaN)` : or le BIC est le CHAMP `bic::Float64` de la structure
        # rendue (SaemUDE.jl:294), et la clé « bic » n'existe dans AUCUN des deux dicts de
        # diagnostics — vérifié par comptage, 0 occurrence dans le bloc du chemin sans IOV
        # (SaemUDE.jl:9394-9560) comme dans celui du chemin IOV (:8020-8140). Les quatre sites qui
        # publient « bic » sont `fit_fields` (:9323, :7949) et `_xgboost_features` (:6705-6706),
        # qui est un dict de TRAITS. `b` valait donc NaN à chaque graine, `isfinite(b)` était
        # toujours faux, et la branche de repli gardait la graine 1 : les graines 2 et 3 étaient
        # payées puis JETÉES. Trouvé par le couloir MetaPK le 2026-10-25 (job 1700805), mesuré sur
        # un cas où la graine 1 est la PIRE (BIC 163,76 contre 130,81, 33 points) et chiffré sur
        # les 75 ajustements linéaires de sa calibration : une graine 2 ou 3 gagnerait dans
        # 58,7 % des cas [47,3 ; 69,4], gain moyen 9,2 points de BIC [5,6 ; 13,4], 23 % au-delà
        # de 10 points. Corriger la clé CHANGE donc beaucoup de résultats, et c'est le but.
        b = _saemude_bic_de_graine(f)
        push!(graines, Dict{String,Any}(
            "seed" => opts_k.seed, "bic" => b, "converged" => Bool(f.converged),
            "objective" => Float64(f.objective),
            # ⚠️ POURQUOI CETTE GRAINE N'A PAS DE BIC, PAR GRAINE. Sans ce champ, la table disait
            # « bic = NaN » sans distinguer « coupée par l'horloge » (attendu depuis L22, qui rend
            # `+Inf` sans marginale) de « dégénérée » (un vrai défaut). C'est aussi ce qui permet au
            # message d'échec de nommer la cause MESURÉE plutôt qu'une cause plausible.
            "stopped_on_time_budget" => get(f.diagnostics, "stopped_on_time_budget", nothing),
            # ⚠️ LES COMPTEURS D'ÉQUILIBRE PAR GRAINE, parce que les globaux ne permettent pas
            # d'attribuer un coût : MetaPK a mesuré 61 s / 3 017 s / 588 s sur trois graines d'une
            # même paire — un facteur 50 — sans pouvoir dire d'où il venait, `ss_appels` et
            # `ss_cycles` étant remis à zéro avant chaque marginale et jamais rendus par graine.
            "ss_appels" => get(f.diagnostics, "ss_appels", nothing),
            "ss_cycles" => get(f.diagnostics, "ss_cycles", nothing),
            "ss_non_converges" => get(f.diagnostics, "ss_non_converges", nothing),
            # les horloges de LECTURE de la graine (O, 2026-10-25) : la ligne de KB les somme
            "duree_saem_s" => get(f.diagnostics, "duree_saem_s", nothing),
            "duree_laplace_s" => get(f.diagnostics, "duree_laplace_s", nothing),
            "duree_fim_s" => get(f.diagnostics, "duree_fim_s", nothing),
            "duree_vpc_s" => get(f.diagnostics, "duree_vpc_s", nothing),
            "theta" => Dict{String,Float64}(model.param_names[p] =>
                _saemude_link(Float64(f.raw_pop[p]), model.links[p]) for p in eachindex(model.param_names))))
        # UN CRITÈRE NON FINI NE GAGNE JAMAIS, et il ne sert plus de repli silencieux : si AUCUNE
        # graine n'a de BIC fini, on LÈVE. Garder la première en silence, c'est rendre un
        # ajustement dont rien ne dit qu'il a été choisi (exigence du couloir O, 2026-10-25).
        if isfinite(b) && b < meilleur_bic
            meilleur, meilleur_bic = f, b
        end
    end
    if meilleur === nothing
        isempty(graines) && (derniere_erreur === nothing ? error("aucune graine n'a abouti") :
                             throw(derniere_erreur))
        # ⚠️ LE MESSAGE NOMME LA CAUSE MESURÉE, PAS UNE CAUSE PLAUSIBLE. Il renvoyait vers
        # `objective` et `bic_parameter_count` du noyau en toute circonstance. Or quand l'horloge a
        # coupé, la cause n'est NI l'un NI l'autre : L22 rend `+Inf` sans marginale pour une graine
        # coupée, donc le BIC est non fini PAR CONSTRUCTION et tout est normal sauf le budget. Lu
        # sous la suite complète le 2026-10-31, ce message m'a envoyé vérifier un compte de
        # paramètres qui était juste. Deux causes, deux phrases.
        # ⚠️ LA QUESTION EST « CES GRAINES-CI », PAS « CE PROCESSUS ». Premier jet : `coupe_ici ||
        # _HORLOGE_A_COUPE[]`. Or `_HORLOGE_A_COUPE` est un `Ref` global et COLLANT — un témoin qui
        # enchaîne deux montages dans un même processus le voit rester vrai, et le message accusait
        # l'horloge pour un ajustement qu'elle n'avait pas touché (mesuré le 2026-10-31, c'est le
        # témoin `multistart_coupure_sort_sans_meilleur.jl` qui l'a attrapé).
        # ⚠️ ET `coupe_ici` NE SUFFIT PAS NON PLUS : il exige `candidat_borne`, donc une échéance de
        # CANDIDAT armée (M2, M7, l'échelle d'IIV — pas M3 à M6). Sans échéance, une graine est quand
        # même coupée par son propre `max_seconds` et `coupe_ici` reste faux : le message aurait
        # alors envoyé chercher ailleurs. On lit donc ce que les GRAINES ont publié, qui est vrai
        # dans les deux configurations.
        _coupe = any(g -> get(g, "stopped_on_time_budget", nothing) === true, graines)
        error("multistart : $(length(graines)) graine(s) ont abouti et AUCUNE ne porte un BIC " *
              "fini (" * join(string.(get.(graines, "bic", NaN)), ", ") * "). Un ajustement " *
              "sans critère comparable ne peut pas être « le meilleur » : on ne rend pas la " *
              "première en silence. " *
              (_coupe ?
               "CAUSE IDENTIFIÉE : L'HORLOGE A COUPÉ. Une graine coupée rend `+Inf` sans " *
               "marginale (L22), donc le BIC non fini est ATTENDU et le noyau n'est pas en " *
               "cause — c'est le budget du candidat qui est trop court. Remèdes : augmenter " *
               "`PKDT_B_FIT_BUDGET_S`, ou poser `PKDT_B_DETERMINISTE=1`, qui désarme l'horloge." :
               "Aucune graine n'a été coupée par l'horloge : la cause est ailleurs, et c'est là " *
               "qu'il faut vérifier `objective` et `bic_parameter_count` du noyau."))
    end
    # Un multistart écourté N'EST PLUS UN MULTISTART, et le BIC qui en sort n'a plus la stabilité
    # qu'on lui prête : l'étendue inter-graines mesurée est de 167,8 points sur une graine contre
    # 17,3 sur trois. Le fit le DIT, pour qu'un arbitrage ne s'appuie pas dessus sans le savoir.
    meilleur.diagnostics["multistart_seeds"] = graines
    # ── LE NOMBRE DE GRAINES, DÉCLARÉ À CÔTÉ DU NOMBRE DE CHAÎNES (O, 2026-10-26) ───────────────
    # Le noyau publie `saem_n_chaines` ; il ne peut PAS publier le nombre de graines, qui est une
    # décision de l'ADAPTATEUR. Les deux vont ensemble : la règle adoptée est trois graines quel que
    # soit K, et un lecteur qui verrait `saem_n_chaines = 5` sans savoir combien de graines l'ont
    # accompagné ne pourrait pas refaire le coût ni comparer deux lignes. `length(graines)` est le
    # compte RÉELLEMENT payé, pas celui demandé : une graine dont l'ajustement a échoué n'y est pas.
    meilleur.diagnostics["saem_n_graines"] = length(graines)
    if graines_sautees > 0
        meilleur.diagnostics["multistart_graines_sautees"] = graines_sautees
        meilleur.diagnostics["multistart_ecourte_par_budget"] = true
        @info "multistart écourté par le budget du candidat" graines_utilisees=(max(1, n_seeds) - graines_sautees) demandees=n_seeds
    end
    return meilleur
end

# ── ESTIMABILITÉ PAR PARAMÈTRE ───────────────────────────────────────────────────────────────
#
# `param_estimability` est MODÈLE-ENTIER, et une covariable agit sur UN paramètre. Mesuré sur
# warfarin : `not_converged` était vrai pour la constante d'absorption (KA 0,54–1,83 selon la
# graine) quand CL et V étaient justes à 1 % et l'effet WT→V avait 16 % de RSE — et le Pilier C
# refusait l'effet sur le drapeau global, faute de pouvoir l'attribuer lui-même (I-C4 : C ne
# réattribue jamais une non-convergence depuis une RSE ; KA porte 21 % de RSE en oscillant).
#
# Ce que B sait par paramètre, et que C ne sait pas :
#   · l'ÉTENDUE INTER-GRAINES de log θ (le multistart garde θ de chaque graine) ;
#   · la DÉRIVE de chaque θ à la dernière itération (`last_raw_drift_by_param`) contre la
#     tolérance de convergence du moteur ;
#   · la RSE de chaque θ, et les paramètres arrivés sur une BORNE.
#
# Vocabulaire = celui du drapeau global, pour que C n'ait qu'une règle : seul `identified`
# rend l'effet utilisable.
#   not_converged           — le modèle n'a pas convergé ET ce paramètre bouge (étendue
#                             inter-graines > `PARAM_SEED_SPREAD_MAX`, ou dérive > tolérance) ;
#                             sans aucune mesure par paramètre, on ne peut pas attribuer : tous
#                             `not_converged`, comme le drapeau global — jamais mieux que lui.
#   undetermined_diagnostics — pas de RSE pour ce paramètre ;
#   weak_or_collapsed       — RSE > `rse_max` ou paramètre sur une borne ;
#   identified              — sinon.
#
# `PARAM_SEED_SPREAD_MAX` : 0,2 sur log θ (rapport max/min ≈ 1,22). Warfarin : KA 1,22
# d'étendue, CL et V ≈ 0,01 — la borne sépare d'un ordre de grandeur des deux côtés.
const PARAM_SEED_SPREAD_MAX = 0.2

"""
    parameter_estimability(fit::EngineFit; rse_max, converged=fit.converged) -> Dict{String,String}

Verdict d'estimabilité de CHAQUE paramètre (noms AppJP), voir le bloc ci-dessus. `rse_max` est
le seuil de RSE de l'étage appelant (M2 : `STRUCT_RSE_MAX_PCT`)."""
function parameter_estimability(fit::EngineFit; rse_max::Float64, converged::Bool=fit.converged)
    out = Dict{String,String}()
    natif = fit.native
    diag = natif === nothing ? Dict{String,Any}() : natif.diagnostics
    natifs = natif === nothing ? String[] : collect(String, natif.param_names)
    appjp = collect(String, fit.param_names)
    # nom AppJP → nom moteur (V1→V, V2→VP), par la permutation de `_fit_from_saemude`
    vers_natif = Dict{String,String}(n => n for n in appjp)
    if !isempty(natifs) && length(natifs) == length(appjp)
        perm = try _saemude_param_permutation(natifs, appjp) catch; Int[] end
        isempty(perm) || (vers_natif = Dict{String,String}(appjp[i] => natifs[perm[i]] for i in eachindex(appjp)))
    end
    graines = get(diag, "multistart_seeds", Any[])
    drift = get(diag, "last_raw_drift_by_param", Dict{String,Any}())
    tol = Float64(get(diag, "convergence_tol", NaN))
    bornes = Set(String(x) for x in get(diag, "params_at_bound", Any[]))
    for (i, p) in enumerate(appjp)
        n = vers_natif[p]
        rse = (fit.rse === missing || i > length(fit.rse)) ? NaN : Float64(fit.rse[i])
        if !converged
            logs = Float64[]
            for g in graines
                th = get(g, "theta", Dict{String,Any}())
                v = get(th, n, nothing)
                v === nothing || !(v isa Real) || !isfinite(v) || v <= 0 || push!(logs, log(Float64(v)))
            end
            etendue = length(logs) >= 2 ? maximum(logs) - minimum(logs) : NaN
            d = Float64(get(drift, n, NaN))
            bouge = (isfinite(etendue) && etendue > PARAM_SEED_SPREAD_MAX) ||
                    (isfinite(d) && isfinite(tol) && d > tol)
            mesure = isfinite(etendue) || (isfinite(d) && isfinite(tol))
            if bouge || !mesure
                out[p] = "not_converged"; continue
            end
        end
        if !isfinite(rse)
            out[p] = "undetermined_diagnostics"
        elseif n in bornes || p in bornes || rse > rse_max
            out[p] = "weak_or_collapsed"
        else
            out[p] = "identified"
        end
    end
    return out
end

function engine_predict(::SaemUDEEngine, fit::EngineFit, subject;
                        eta::Union{Vector{Float64},Nothing}=nothing)
    fit.native === nothing && error("engine_predict(SaemUDEEngine) requiert fit.native")
    mod = _saemude_module()
    model = _saemude_resolve_model(mod, fit.native.model_name)
    saem_subject = _saemude_subjects(mod, model, [subject])[1]
    e = eta === nothing ? zeros(length(fit.native.raw_pop)) : eta
    length(e) == length(fit.native.raw_pop) ||
        error("eta de longueur $(length(e)) pour $(length(fit.native.raw_pop)) paramètres")
    raw_i = fit.native.raw_pop .+ e
    theta = [_saemude_link(Float64(raw_i[p]), model.links[p]) for p in eachindex(model.param_names)]
    return _saemude_predict_subject(mod, model, theta, saem_subject)
end


"""Identité du moteur, à graver dans l'état et dans chaque ligne du KB : un jeu de diagnostics n'a de
sens que rapporté au moteur qui l'a produit."""
function engine_id(e::PKEngine)
    # LU SUR LE DISQUE, jamais par un sous-processus : voir `git_head_disque`.
    return (name=engine_name(e), commit=git_head_disque(dirname(@__DIR__)))
end

"""Le moteur peut-il, en principe, traiter ce jeu ? Vérification AVANT d'ajuster 16 structures.

Cette vérification porte seulement sur les invariants visibles dans `Subject`. Le support par
structure est vérifié dans `engine_fit`, car c'est là que le mapping vers les built-ins SAEM-UDE est
connu."""
function engine_supports(e::PKEngine, subjects)::Tuple{Bool,String}
    e isa LegacyAppJPEngine && return (true, "")
    isempty(subjects) && return (false, "aucun sujet")
    any(s -> !isfinite(s.dose) || s.dose <= 0.0, subjects) &&
        return (false, "dose absente ou non positive")
    any(s -> isempty(s.times) || isempty(s.y), subjects) &&
        return (false, "observations absentes")
    return (true, "")
end
