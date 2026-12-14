# -----------------------------------------------------------------------------
# ⚠️ `occ_pat` N'EST PLUS PASSE : le noyau saemude ne le lit NULLE PART (mesure du
# 2026-10-11) et l'adaptateur REFUSE desormais un `occ_pat` non vide, parce que le passer a
# produit un ajustement NON-IOV presente comme IOV (job 1435993_4, 4 h 57). Le regroupement
# patient/occasion vient des DONNEES (ID = patient, colonne OCC). Mesure du 2026-10-28 : les
# bras IOV mouraient en M8 apres 7 h 42 de travail utile sur ce seul argument.
# M6 - covariate shape SCM for the staged SAEM-UDE path.
#
# M3 answers "which covariate can explain which eta?". M6 answers "which
# transformed form should enter the final covariate model?", then performs a
# greedy forward/backward selection with like-for-like SAEM-UDE refits.
#
# clinical_use=false - research_poc_only=true
# -----------------------------------------------------------------------------

const M6_DEFAULT_SHAPES = ["linear", "power", "exp", "emax"]

_m6_shape_token(x::AbstractString) = lowercase(strip(String(x)))
_m6_effect_id(cov::AbstractString, par::AbstractString, shape::AbstractString) =
    string(cov, "->", par, ":", _m6_shape_token(shape))
_m6_effect_id(e::CovariateEffect) = _m6_effect_id(e.covariate, e.parameter, e.shape)

function _m6_normalized_shape(shape::AbstractString, vals::Vector{Float64})
    s = _m6_shape_token(shape)
    s in ("log_ratio", "power", "allometric_power") && return "power"
    s in ("zscore", "standardized", "std") && return "linear"
    s in ("binary", "categorical") && return "binary"
    s in ("linear", "exp", "emax") && return s
    # Fall back to the same transform used by M3.
    _, kind, _ = transform_covariate(vals)
    return kind == "log_ratio" ? "power" : (kind == "zscore" ? "linear" : kind)
end

function _m6_shape_values(vals::Vector{Float64}, shape::AbstractString)
    finite = filter(isfinite, vals)
    isempty(finite) && return nothing
    u = sort(unique(finite))
    if length(u) <= 2 && all(v in (0.0, 1.0) for v in u)
        return Float64[isfinite(v) ? v : 0.0 for v in vals], "binary", 0.0, 1.0
    end

    s = _m6_shape_token(shape)
    s in ("log_ratio", "zscore", "binary", "constant") && begin
        z, kind, center, scale, imp = transform_covariate_full(vals)
        kind == "log_ratio" && (kind = "power")
        kind == "zscore" && (kind = "linear")
        return Float64.(z), String(kind), center, scale
    end

    med = median(finite)
    sc = std(finite)
    sc = sc > 0.0 ? sc : 1.0
    if s == "linear"
        return Float64[isfinite(v) ? (v - med) / sc : 0.0 for v in vals], "linear", med, sc
    end

    all(v -> v > 0.0, finite) || return nothing
    ref = med > 0.0 ? med : mean(finite)
    ref > 0.0 || return nothing
    if s == "power"
        return Float64[isfinite(v) && v > 0.0 ? log(v / ref) : 0.0 for v in vals], "power", ref, 1.0
    elseif s == "exp"
        return Float64[isfinite(v) && v > 0.0 ? (v / ref) - 1.0 : 0.0 for v in vals], "exp", ref, 1.0
    elseif s == "emax"
        # Emax with EC50 fixed to the observed median. The fitted beta remains a
        # fixed effect on the link scale; M6 reports the EC50 proxy in the trace.
        return Float64[isfinite(v) && v > 0.0 ? (v / (ref + v)) - 0.5 : 0.0 for v in vals],
               "emax", ref, 1.0
    end
    return nothing
end

function _m6_shape_candidates(vals::Vector{Float64}, shapes::Vector{String})
    finite = filter(isfinite, vals)
    isempty(finite) && return String[]
    u = sort(unique(finite))
    if length(u) <= 2 && all(v in (0.0, 1.0) for v in u)
        return ["binary"]
    end
    positive = all(v -> v > 0.0, finite)
    out = String[]
    for sh in shapes
        s = _m6_shape_token(sh)
        if s == "linear" || (positive && s in ("power", "exp", "emax"))
            push!(out, s)
        end
    end
    return unique(out)
end

function _covariate_map_for_effects(df::DataFrame, kept_ids::Vector{String},
                                    effects::AbstractVector; context::AbstractString="covariates")
    isempty(effects) && return Dict{String,Dict{String,Float64}}()
    rows = _m3_subject_rows(df, kept_ids)
    by_cov = Dict{String,String}()
    for e in effects
        cov = String(getproperty(e, :covariate))
        vals = col_as_float(rows, cov)
        shape = _m6_normalized_shape(String(getproperty(e, :shape)), vals)
        if haskey(by_cov, cov) && by_cov[cov] != shape
            error("$context : formes incompatibles pour $cov ($(by_cov[cov]) vs $shape). " *
                  "Le SAEM-UDE staged encode une valeur transformee par covariable; " *
                  "deux formes differentes du meme covariate doivent etre departagees en M6.")
        end
        by_cov[cov] = shape
    end

    transformed = Dict{String,Vector{Float64}}()
    for (cov, shape) in by_cov
        vals = col_as_float(rows, cov)
        payload = _m6_shape_values(vals, shape)
        payload === nothing && error("$context : covariable $cov non transformable en forme $shape")
        z, _, _, _ = payload
        std(z) < 1e-10 && error("$context : covariable $cov constante apres transformation $shape")
        transformed[cov] = z
    end

    out = Dict{String,Dict{String,Float64}}()
    for (i, id) in enumerate(kept_ids)
        vals = Dict{String,Float64}()
        for (cov, z) in transformed
            vals[cov] = z[i]
        end
        out[String(id)] = vals
    end
    return out
end

function _m6_residual_symbol(s::ModelState)::Symbol
    r = lowercase(strip(s.residual_error))
    r in ("add", "additive") && return :additive
    r in ("prop", "proportional") && return :proportional
    return :combined
end

function _m6_iov_context(s::ModelState, df, kept_ids::Vector{String})
    iov_mask = s.iov && !isempty(s.omega_k) ? [isfinite(x) && x > 0.0 for x in s.omega_k] : nothing
    if iov_mask !== nothing && any(iov_mask)
        df === nothing && error("M6/saemude : df requis pour conserver l'IOV selectionnee en M4")
        isempty(kept_ids) && error("M6/saemude : kept_ids requis pour conserver l'IOV selectionnee en M4")
        occ_pat, _ = patient_index_for(df, kept_ids)
        return iov_mask, occ_pat
    end
    return iov_mask, nothing
end

function _m6_beta_rse(fit::EngineFit, idx::Int)
    fit.rse_beta === missing && return NaN
    idx <= length(fit.rse_beta) ? Float64(fit.rse_beta[idx]) : NaN
end

function _m6_build_candidates(base_fit::EngineFit, rows, cov_cols::Vector{String},
                              params::Vector{String};
                              existing::AbstractVector=CovariateEffect[],
                              shapes::Vector{String}=copy(M6_DEFAULT_SHAPES),
                              corr_threshold::Float64=0.10,
                              max_candidates::Int=16)
    out = NamedTuple[]
    seen = Set{String}()

    for e in existing
        cov = String(e.covariate)
        par = String(e.parameter)
        par in params || continue
        vals = col_as_float(rows, cov)
        shape = _m6_normalized_shape(String(e.shape), vals)
        payload = _m6_shape_values(vals, shape)
        payload === nothing && continue
        z, used_shape, center, scale = payload
        std(z) < 1e-10 && continue
        key = _m6_effect_id(cov, par, used_shape)
        key in seen && continue
        push!(seen, key)
        push!(out, (cov=cov, par=par, shape=used_shape, corr=NaN,
                    rank=Inf, center=center, scale=scale, source=String(e.source)))
    end

    for cov in cov_cols
        vals = col_as_float(rows, cov)
        for shape in _m6_shape_candidates(vals, shapes)
            payload = _m6_shape_values(vals, shape)
            payload === nothing && continue
            z, used_shape, center, scale = payload
            std(z) < 1e-10 && continue
            for (pi, par) in enumerate(params)
                corr = NaN
                if size(base_fit.eta_map, 1) == length(z) && pi <= size(base_fit.eta_map, 2) &&
                   std(@view base_fit.eta_map[:, pi]) > 1e-10
                    corr = try cor(z, base_fit.eta_map[:, pi]) catch; NaN end
                end
                include = !isfinite(corr) || abs(corr) >= corr_threshold
                include || continue
                key = _m6_effect_id(cov, par, used_shape)
                key in seen && continue
                push!(seen, key)
                push!(out, (cov=cov, par=par, shape=used_shape, corr=corr,
                            rank=isfinite(corr) ? abs(corr) : 0.0, center=center, scale=scale,
                            source="m6_shape_scm"))
            end
        end
    end
    sort!(out, by=x -> x.rank, rev=true)
    if max_candidates > 0 && length(out) > max_candidates
        out = out[1:max_candidates]
    end
    return out
end

function _m6_effect_from_candidate(c)::CovariateEffect
    r = covariate_transform_reference(String(c.shape), c.center, get(c, :scale, 1.0))
    return CovariateEffect(covariate=String(c.cov), parameter=String(c.par),
                           shape=String(c.shape), source=String(c.source),
                           center=r["center"], scale=r["scale"], reference=r["reference"])
end

"""L'effet de M3 repris comme tenant : même forme normalisée, et la référence de transformation
RE-MESURÉE sur ces valeurs (M6 transforme lui-même la covariable ; la référence doit être celle
de SA transformation, pas celle de M3, même si elles coïncident sur le même jeu)."""
function _m6_tenant_effect(e::CovariateEffect, vals::Vector{Float64})::CovariateEffect
    shape = _m6_normalized_shape(String(e.shape), vals)
    payload = _m6_shape_values(vals, shape)
    r = payload === nothing ? covariate_transform_reference(shape, NaN, NaN) :
        covariate_transform_reference(payload[2], payload[3], payload[4])
    return CovariateEffect(covariate=String(e.covariate), parameter=String(e.parameter),
                           shape=shape, source=String(e.source),
                           center=r["center"], scale=r["scale"], reference=r["reference"])
end

function _m6_no_shape_conflict(effects::AbstractVector)::Bool
    by_cov = Dict{String,String}()
    for e in effects
        cov = e.covariate
        shape = _m6_shape_token(e.shape)
        if haskey(by_cov, cov) && by_cov[cov] != shape
            return false
        end
        by_cov[cov] = shape
    end
    return true
end

function _m6_fit_effects(engine::SaemUDEEngine, s::ModelState, subjects, df, kept_ids::Vector{String},
                         effects::AbstractVector;
                         opts, init, mask, residual_error::Symbol,
                         iov_mask=nothing,
                         compute_se::Bool=false,
                         source_dataset::AbstractString=s.dataset,
                         source_dv_scale::Float64=s.dv_scale)
    effv = CovariateEffect[e for e in effects]
    _m6_no_shape_conflict(effv) || return nothing
    subject_covariates = isempty(effv) ? Dict{String,Dict{String,Float64}}() :
                         _covariate_map_for_effects(df, kept_ids, effv; context="M6/saemude")
    # ── L29 : L'ÉCHÉANCE DE CANDIDAT, par le point unique (`ajuster_candidat`) ────────────────
    # M6 bornait l'ÉTAGE (`set_stage_deadline!`) et pas le candidat : l'étage s'arrêtait APRÈS un
    # candidat qui avait tout mangé. Et l'échéance d'étage lit `PKDT_B_STAGE_BUDGET_S`, une variable
    # DIFFÉRENTE qui valait 0 sur le run F3 — donc rien ne bornait. Une forme coupée rend `nothing`,
    # comme un conflit de formes juste au-dessus ; le COMPTE par étage, lui, les distingue
    # (`compteurs_candidats()`, porté par le manifeste).
    _f6, _, _, _ = ajuster_candidat(etage="M6",
                                 quoi=isempty(effv) ? "le modèle de base" :
                                      "la forme de " * join([e.covariate for e in effv], "+")) do
        engine_fit(engine, s.structure, subjects, init; opts=opts, iiv_mask=mask,
                   iov_mask=iov_mask, residual_error=residual_error,
                   compute_se=compute_se, covariate_effects=effv,
                   subject_covariates=subject_covariates,
                   source_dataset=source_dataset, source_dv_scale=source_dv_scale)
    end
    return _f6
end

function _m6_trial_row(; phase::AbstractString, step::Int, candidate::AbstractString,
                       combination::AbstractString="", status::AbstractString="not_run",
                       bic::Real=NaN, delta_bic_vs_base::Real=NaN,
                       bic_gain::Real=NaN, beta::Real=NaN, rse_beta_pct::Real=NaN,
                       eta_corr::Real=NaN, selected::Bool=false,
                       note::AbstractString="")
    return (phase=String(phase), step=step, candidate=String(candidate),
            combination=String(combination), status=String(status),
            bic=Float64(bic), delta_bic_vs_base=Float64(delta_bic_vs_base),
            bic_gain=Float64(bic_gain), beta=Float64(beta),
            rse_beta_pct=Float64(rse_beta_pct), eta_corr=Float64(eta_corr),
            selected=selected, note=String(note))
end

function _m6_apply_fit!(s::ModelState, subjects, m::PKStructModel, fit::EngineFit,
                        effects::Vector{CovariateEffect}, base_bic::Float64,
                        effect_delta::Dict{String,Float64}=Dict{String,Float64}())
    for i in eachindex(effects)
        i <= length(fit.betas) && (effects[i].beta = fit.betas[i])
        rse = _m6_beta_rse(fit, i)
        isfinite(rse) && (effects[i].rse_pct = rse)
        eid = _m6_effect_id(effects[i])
        if haskey(effect_delta, eid)
            effects[i].delta_bic = effect_delta[eid]
        elseif isfinite(base_bic) && isfinite(fit.bic)
            effects[i].delta_bic = base_bic - fit.bic
        end
    end
    s.covariates = effects
    s.theta = copy(fit.theta)
    s.omega = copy(fit.omega)
    s.iiv_mask = copy(fit.iiv_mask)
    s.iov = any(fit.iov_mask)
    s.omega_k = copy(fit.omega_k)
    s.rse_pct = fit.rse === missing ? Float64[] : copy(fit.rse)
    s.sigma_add = fit.sigma_add
    s.sigma_prop = fit.sigma_prop
    _poser_erreur_residuelle!(s, fit.err_model, "M6")
    s.bic = fit.bic
    s.ofv = fit.ofv
    s.converged = fit.converged
    appliquer_diagnostics!(s, fit_feature_row_engine(subjects, m, fit, empty_covmodel_g(length(subjects))), fit)
    return s
end

"""M6 - select covariate shapes and a multi-effect covariate model with SAEM-UDE."""
function run_m6(s::ModelState, subjects, df::DataFrame, kept_ids::Vector{String};
                opts, engine::PKEngine=engine_from_name(s.engine),
                shapes::Vector{String}=copy(M6_DEFAULT_SHAPES),
                parameters::Union{Nothing,Vector{String}}=nothing,
                corr_threshold::Float64=0.10,
                min_bic_gain::Float64=2.0,
                # Seuil pour MODIFIER le modèle de M3 — remplacer la forme d'un effet tenu, ou en
                # ajouter un. `min_bic_gain` (2) ne sert plus qu'à l'élagage arrière, où une
                # tolérance plus large élaguerait les effets de M3 eux-mêmes.
                # Mesuré sur la POC v14 : le même modèle sans covariable diffère de +5, −27, −2, +7
                # et +8 points de BIC entre le fitter de M3 et celui de M6 ; le même effet sous la
                # même forme vaut 11,7 chez l'un et 3,4 chez l'autre ; et `LWT->KA` vaut −6,3 en M3
                # puis +5,1 en M6. À ce bruit, décider à 2 points prend le maximum de tirages bruités
                # et couronne la forme la plus souple ou l'effet que M3 venait de refuser : sur
                # tobramycine, `emax` battait `power` de 0,7 point et changeait le sens de β de 0,86
                # à 3,73. Dix points est l'évidence « très forte » de Kass & Raftery ; sur les cinq
                # jeux mesurés, seule warfarin (11,2) franchit ce seuil.
                min_bic_gain_change::Float64=10.0,
                rse_beta_max::Float64=75.0,
                beta_guard::Float64=4.75,
                max_candidates::Int=16,
                max_select::Int=4,
                backward::Bool=true,
                compute_se::Bool=true,
                screen_compute_se::Bool=false)
    engine isa SaemUDEEngine ||
        error("M6 : la selection de formes staged est disponible pour SaemUDEEngine seulement")
    isempty(s.structure) && error("M6 : aucune structure - M2 doit avoir tourne")
    df === nothing && error("M6/saemude : df requis pour lire les covariables")
    isempty(kept_ids) && error("M6/saemude : kept_ids requis pour aligner les covariables")
    # LIGNE 8 DU GEL : le BIC du modèle REÇU, capturé avant tout ajustement de cet étage.
    bic_entree = s.bic

    m = PK_MODELS[s.structure]
    rows_cov = _m3_subject_rows(df, kept_ids)
    cov_cols = candidate_covariate_columns(df, rows_cov)
    params = parameters === nothing ? copy(s.param_names) : copy(parameters)
    filter!(p -> p in m.params, params)
    init = _init_from_state(s)
    mask = isempty(s.iiv_mask) ? nothing : copy(s.iiv_mask)
    residual_error = _m6_residual_symbol(s)
    iov_mask, occ_pat = _m6_iov_context(s, df, kept_ids)

    base_fit = _m6_fit_effects(engine, s, subjects, df, kept_ids, CovariateEffect[];
                               opts=opts, init=init, mask=mask,
                               residual_error=residual_error, iov_mask=iov_mask,
                               compute_se=false)
    base_fit === nothing && error("M6/saemude : fit de reference sans covariable impossible")
    base_bic = base_fit.bic

    candidates = _m6_build_candidates(base_fit, rows_cov, cov_cols, params;
                                      existing=s.covariates, shapes=shapes,
                                      corr_threshold=corr_threshold,
                                      max_candidates=max_candidates)

    trials = NamedTuple[]
    trace = NamedTuple[]
    if isempty(candidates) || max_select <= 0
        CSV.write(joinpath(s.outdir, "M6_covariate_shapes.csv"), DataFrame())
        CSV.write(joinpath(s.outdir, "M6_covariate_shapes_trace.csv"), DataFrame())
        # AUCUN CANDIDAT — et cette sortie précoce publiait `base_fit`, ajusté `compute_se=false`.
        # ⚠️ C'EST LA SECONDE INSTANCE DU MÊME DÉFAUT, ET ELLE A ÉTÉ TROUVÉE PAR SONDE, PAS PAR
        # LECTURE : j'avais corrigé la seule branche « aucune forme retenue » plus bas, et le
        # montage de contrôle passait ICI. Un étage a autant de sorties que de raisons de sortir.
        _m6_apply_fit!(s, subjects, m,
                       compute_se ?
                       ajustement_lisible(s, "M6", base_fit,
                                          () -> _m6_fit_effects(engine, s, subjects, df, kept_ids,
                                                                CovariateEffect[];
                                                                opts=opts, init=init, mask=mask,
                                                                residual_error=residual_error,
                                                                iov_mask=iov_mask,
                                                                compute_se=true)) :
                       base_fit,
                       CovariateEffect[], base_bic)
        record!(s, "M6", "aucune forme de covariable retenue", "data";
                details=Dict{String,Any}("n_candidates" => 0,
                                         "baseline_bic" => base_bic))
        save_state(s)
        return s
    end

    # ── M3 EST LE TENANT. M6 RAFFINE, IL NE RECOMMENCE PAS ────────────────────────────────────
    # Mesuré sur la POC v14, `sim_2cmt_lag_cov` (vérité connue) : M3 avait sélectionné `WT->V`
    # log-ratio — bon couple, bon signe — à BIC −631,9. M6 repartait d'un ajustement de base SANS
    # covariable (−615,1, cinq points de bruit multistart au-dessus de celui de M3), remettait
    # `WT->V` en simple candidat parmi treize, et à l'étape 1 `WT->CL:emax` (gain 9,80) battait
    # `WT->V:exp` (9,66) de 0,15 point. Il retenait un modèle à −624,9 — sept points PLUS MAUVAIS
    # que celui que M3 tenait déjà — avec un β à 437 % de RSE. Même mécanique sur les quatre jeux
    # réels : partout M3 trouvait l'effet publié en log-ratio, partout M6 le remplaçait par un
    # `emax` dont le gain est celui du bruit entre graines. M6 ne comparait pas ce qu'il croyait
    # comparer, parce que le modèle de M3 n'était pas dans la comparaison.
    #
    # Désormais : `selected` PART des effets de M3, `current_fit` est leur ajustement sous le même
    # ajusteur que les candidats (mêmes graines, donc comparable), et une forme ne remplace celle
    # de M3 que si elle la BAT de `min_bic_gain`. Un effet de M3 ne disparaît que par l'élagage
    # arrière, au même seuil. Sans effet de M3, M6 se comporte comme avant.
    selected = CovariateEffect[]
    current_fit = base_fit
    current_dbic = 0.0
    if !isempty(s.covariates)
        tenant = [_m6_tenant_effect(e, col_as_float(rows_cov, String(e.covariate)))
                  for e in s.covariates if String(e.parameter) in params]
        fit_tenant = try
            _m6_fit_effects(engine, s, subjects, df, kept_ids, tenant;
                            opts=opts, init=init, mask=mask, residual_error=residual_error,
                            iov_mask=iov_mask, compute_se=screen_compute_se)
        catch err
            @warn "M6 : l'ajustement du modèle de M3 a échoué — M6 repart sans tenant" err
            nothing
        end
        if fit_tenant !== nothing && isfinite(fit_tenant.bic)
            selected = tenant
            current_fit = fit_tenant
            current_dbic = base_bic - fit_tenant.bic
            push!(trials, _m6_trial_row(phase="incumbent", step=0,
                candidate=join([_m6_effect_id(e) for e in tenant], "+"),
                combination=join([_m6_effect_id(e) for e in tenant], "+"),
                status=fit_tenant.converged ? "converged" : "not_converged",
                bic=fit_tenant.bic, delta_bic_vs_base=current_dbic, bic_gain=current_dbic,
                selected=true, note="modèle de M3, tenant du titre"))
            push!(trace, (phase="incumbent", step=0, action="keep_m3",
                          effect=join([_m6_effect_id(e) for e in tenant], "+"),
                          delta_bic_vs_base=current_dbic, bic_gain=current_dbic,
                          n_effects=length(selected)))
        end
    end
    # Les candidats déjà tenus ne sont plus des candidats ; les autres formes du MÊME couple le
    # restent, et seront essayées en REMPLACEMENT (voir la boucle).
    tenus = Set(_m6_effect_id(e) for e in selected)
    remaining = [c for c in candidates if !(_m6_effect_id(c.cov, c.par, c.shape) in tenus)]
    step = 0
    # Borne d'étage, armée après l'ajustement de base — voir `set_stage_deadline!` (adapter.jl).
    # M6 est l'étage le plus cher du pilier : 26 à 43 ajustements sur la POC v13, 28 h 30 sur la
    # vancomycine. Consultée avant CHAQUE essai ; un essai sauté est écrit, pas tu.
    set_stage_deadline!(_stage_budget_seconds())
    budget_epuise = false
    while length(selected) < max_select && !isempty(remaining) && !budget_epuise
        step += 1
        best = nothing
        for cand in remaining
            if stage_deadline_expired()
                budget_epuise = true
                push!(trials, _m6_trial_row(phase="forward", step=step,
                    candidate=_m6_effect_id(cand.cov, cand.par, cand.shape),
                    combination="", status="not_tested_stage_budget",
                    note="budget d'étage M6 épuisé avant cet essai"))
                continue
            end
            # Même couple (covariable, paramètre) qu'un effet tenu → on REMPLACE sa forme, on
            # n'ajoute pas ; c'est ainsi qu'une forme de M6 peut battre celle de M3 sans qu'un
            # « conflit de forme » interdise l'essai.
            meme = findfirst(e -> String(e.covariate) == String(cand.cov) &&
                                  String(e.parameter) == String(cand.par), selected)
            trial_effects = if meme === nothing
                vcat(selected, [_m6_effect_from_candidate(cand)])
            else
                t = copy(selected); t[meme] = _m6_effect_from_candidate(cand); t
            end
            action_cand = meme === nothing ? "add" : "reshape"
            if !_m6_no_shape_conflict(trial_effects)
                push!(trials, _m6_trial_row(phase="forward", step=step,
                    candidate=_m6_effect_id(cand.cov, cand.par, cand.shape),
                    combination=join([_m6_effect_id(e) for e in trial_effects], "+"),
                    status="shape_conflict", eta_corr=cand.corr,
                    note="une autre forme de cette covariable est deja dans le modele"))
                continue
            end
            fit = try
                _m6_fit_effects(engine, s, subjects, df, kept_ids, trial_effects;
                                opts=opts, init=init, mask=mask,
                                residual_error=residual_error, iov_mask=iov_mask,
                                compute_se=screen_compute_se)
            catch err
                push!(trials, _m6_trial_row(phase="forward", step=step,
                    candidate=_m6_effect_id(cand.cov, cand.par, cand.shape),
                    combination=join([_m6_effect_id(e) for e in trial_effects], "+"),
                    status="exception", eta_corr=cand.corr, note=sprint(showerror, err)))
                nothing
            end
            fit === nothing && continue
            dbic = base_bic - fit.bic
            gain = dbic - current_dbic
            # L'indice du candidat : le dernier pour un ajout, `meme` pour un remplacement.
            idx_cand = meme === nothing ? length(trial_effects) : meme
            beta = idx_cand <= length(fit.betas) ? fit.betas[idx_cand] : NaN
            rse = _m6_beta_rse(fit, idx_cand)
            beta_ok = !isfinite(beta) || abs(beta) < beta_guard
            rse_ok = !isfinite(rse) || rse <= rse_beta_max
            # Toute modification du modèle de M3 — forme OU ajout — au seuil fort ; sans effet
            # de M3 (tenant vide), M6 est un SCM ordinaire au seuil ordinaire.
            seuil = isempty(s.covariates) ? min_bic_gain : min_bic_gain_change
            admissible = isfinite(gain) && gain > seuil && beta_ok && rse_ok &&
                         (fit.converged || !current_fit.converged)
            push!(trials, _m6_trial_row(phase="forward", step=step,
                candidate=_m6_effect_id(cand.cov, cand.par, cand.shape),
                combination=join([_m6_effect_id(e) for e in trial_effects], "+"),
                status=fit.converged ? "converged" : "not_converged",
                bic=fit.bic, delta_bic_vs_base=dbic, bic_gain=gain,
                beta=beta, rse_beta_pct=rse, eta_corr=cand.corr,
                selected=false,
                note=admissible ? "" : (!beta_ok ? "beta_guard" :
                     (!rse_ok ? "rse_beta_guard" : "insufficient_bic_gain"))))
            if admissible && (best === nothing || gain > best.gain)
                best = (candidate=cand, effect=_m6_effect_from_candidate(cand), fit=fit,
                        dbic=dbic, gain=gain, effects=trial_effects, action=action_cand)
            end
        end
        best === nothing && break
        selected = best.effects                     # ajout OU remplacement de forme
        current_fit = best.fit
        current_dbic = best.dbic
        filter!(c -> _m6_effect_id(c.cov, c.par, c.shape) !=
                     _m6_effect_id(best.candidate.cov, best.candidate.par, best.candidate.shape),
                remaining)
        push!(trace, (phase="forward", step=step, action=best.action,
                      effect=_m6_effect_id(best.effect),
                      delta_bic_vs_base=best.dbic, bic_gain=best.gain,
                      n_effects=length(selected)))
    end

    if backward
        pruned = true
        while pruned && length(selected) > 1
            pruned = false
            for idx in eachindex(selected)
                removed = selected[idx]
                trial_effects = CovariateEffect[selected[j] for j in eachindex(selected) if j != idx]
                fit = try
                    _m6_fit_effects(engine, s, subjects, df, kept_ids, trial_effects;
                                    opts=opts, init=init, mask=mask,
                                    residual_error=residual_error, iov_mask=iov_mask,
                                    compute_se=screen_compute_se)
                catch err
                    push!(trials, _m6_trial_row(phase="backward", step=0,
                        candidate="remove:" * _m6_effect_id(removed),
                        combination=join([_m6_effect_id(e) for e in trial_effects], "+"),
                        status="exception", note=sprint(showerror, err)))
                    nothing
                end
                fit === nothing && continue
                dbic = base_bic - fit.bic
                gain_loss = current_dbic - dbic
                keep_removed = dbic >= current_dbic - min_bic_gain
                push!(trials, _m6_trial_row(phase="backward", step=0,
                    candidate="remove:" * _m6_effect_id(removed),
                    combination=join([_m6_effect_id(e) for e in trial_effects], "+"),
                    status=fit.converged ? "converged" : "not_converged",
                    bic=fit.bic, delta_bic_vs_base=dbic, bic_gain=-gain_loss,
                    selected=keep_removed,
                    note=keep_removed ? "removed" : "kept"))
                if keep_removed
                    selected = trial_effects
                    current_fit = fit
                    current_dbic = dbic
                    pruned = true
                    push!(trace, (phase="backward", step=0, action="remove",
                                  effect=_m6_effect_id(removed),
                                  delta_bic_vs_base=dbic, bic_gain=-gain_loss,
                                  n_effects=length(selected)))
                    break
                end
            end
        end
    end

    final_fit = if isempty(selected)
        # AUCUNE FORME RETENUE : même défaut que M3, même correction. `base_fit` est ajusté
        # `compute_se=false` (c'est la référence du criblage) et serait publié comme le modèle de
        # l'étage, sans une seule erreur-type. Voir `admissibilite.jl::ajustement_lisible`.
        compute_se ?
        ajustement_lisible(s, "M6", base_fit,
                           () -> _m6_fit_effects(engine, s, subjects, df, kept_ids,
                                                 CovariateEffect[];
                                                 opts=opts, init=init, mask=mask,
                                                 residual_error=residual_error,
                                                 iov_mask=iov_mask,
                                                 compute_se=true)) :
        base_fit
    else
        f = try
            _m6_fit_effects(engine, s, subjects, df, kept_ids, selected;
                            opts=opts, init=init, mask=mask,
                            residual_error=residual_error, iov_mask=iov_mask,
                            compute_se=compute_se)
        catch err
            push!(s.warnings, "M6 : refit final avec formes selectionnees echoue; " *
                              "modele courant conserve sans SE finales. $(sprint(showerror, err))")
            nothing
        end
        f === nothing ? current_fit : f
    end

    # ── LIGNE 8 DU GEL EN M6 : LE REPLI EST LE MODÈLE REÇU, PAS LA BASE DE CRIBLAGE ─────────────
    # ⚠️ MA PREMIÈRE VERSION DE CETTE GARDE A DÉTRUIT UN MODÈLE IMPOSÉ, et c'est une FAUSSE
    # RÉPARATION mesurée sur une chaîne réelle (campagne diagnostique, bras `repl_pccp_T4_iov_n3`).
    # Elle refusait des formes dont l'ajustement joint rendait −17 412,9 contre −17 416,23 reçu de
    # M3 — 3,3 points de trop — puis « reprenait la base », c'est-à-dire la base de CRIBLAGE de cet
    # étage, qui ne porte AUCUNE covariable et vaut −17 297,87. La garde échangeait donc une
    # régression de 3,3 points contre une régression de 118, et faisait disparaître les QUATRE
    # covariables imposées du bras : `covariate_model_origin` sortait à `none` là où son jumeau
    # disait `imposed_replication`.
    # LA CAUSE EXACTE : « le modèle de base » ne désigne pas la même chose dans les deux étages.
    # En M3, la base EST le modèle reçu (M3 AJOUTE des covariables, donc refuser = ne pas en
    # ajouter) et le repli y est correct. En M6, le modèle reçu PORTE des covariables, et la base de
    # criblage n'est pas lui. Une garde partagée par deux étages doit voir son repli vérifié DANS
    # CHAQUE étage.
    # LA FORME CORRECTE est aussi la plus simple : ne RIEN appliquer. Si l'ajustement joint des
    # formes est pire que le modèle reçu, cet étage n'a rien à dire, et laisser l'état tel que M3 l'a
    # laissé garantit par construction qu'un modèle final n'est jamais pire que son départ. Les
    # traces de l'étage sont déjà écrites.
    if !isempty(selected) && isfinite(final_fit.bic) && isfinite(bic_entree) &&
       final_fit.bic > bic_entree
        noms = join([_m6_effect_id(e) for e in selected], ", ")
        motif = "les formes retenues ajustées ENSEMBLE ($noms) rendent un BIC de " *
                "$(round(final_fit.bic, digits=2)), PIRE que le modèle REÇU de M3 " *
                "($(round(bic_entree, digits=2))). Cet étage n'applique RIEN : le modèle de M3, " *
                "covariables comprises, est conservé tel quel. (La base de criblage de M6, sans " *
                "covariable, vaut $(round(base_bic, digits=2)) et n'est PAS le repli.)"
        println("[M6] ⛔ LIGNE 8 : $motif")
        push!(s.warnings, "M6/ligne 8 : $motif")
        s.verification["m6_ligne8"] = Dict{String,Any}(
            "declenchee" => true,
            "repli" => "aucune_application_le_modele_de_m3_est_conserve",
            "bic_formes_jointes_rejete" => isfinite(final_fit.bic) ? final_fit.bic : nothing,
            "bic_entree_m3" => isfinite(bic_entree) ? bic_entree : nothing,
            "bic_base_criblage_NON_utilisee_comme_repli" => isfinite(base_bic) ? base_bic : nothing,
            "formes_abandonnees" => [_m6_effect_id(e) for e in selected],
            "covariables_conservees" => [string(e.covariate, "->", e.parameter) for e in s.covariates])
        record!(s, "M6", "formes ABANDONNÉES — ligne 8 : ajustement joint pire que le modèle reçu",
                "scm"; details=s.verification["m6_ligne8"])
        save_state(s)
        return s
    end
    s.verification["m6_ligne8"] = Dict{String,Any}(
        "declenchee" => false,
        "bic_formes_jointes" => isfinite(final_fit.bic) ? final_fit.bic : nothing,
        "bic_entree_m3" => isfinite(bic_entree) ? bic_entree : nothing,
        "marge" => (isfinite(bic_entree) && isfinite(final_fit.bic)) ?
                   bic_entree - final_fit.bic : nothing)

    final_dbic = base_bic - final_fit.bic

    effect_delta = Dict{String,Float64}()
    for idx in eachindex(selected)
        eff = selected[idx]
        trial_effects = CovariateEffect[selected[j] for j in eachindex(selected) if j != idx]
        fit_without = try
            _m6_fit_effects(engine, s, subjects, df, kept_ids, trial_effects;
                            opts=opts, init=init, mask=mask,
                            residual_error=residual_error, iov_mask=iov_mask,
                            compute_se=false)
        catch err
            push!(trials, _m6_trial_row(phase="support", step=0,
                candidate="remove:" * _m6_effect_id(eff),
                combination=join([_m6_effect_id(e) for e in trial_effects], "+"),
                status="exception", note=sprint(showerror, err)))
            nothing
        end
        fit_without === nothing && continue
        individual_gain = fit_without.bic - final_fit.bic
        effect_delta[_m6_effect_id(eff)] = individual_gain
        push!(trials, _m6_trial_row(phase="support", step=0,
            candidate=_m6_effect_id(eff),
            combination=join([_m6_effect_id(e) for e in selected], "+"),
            status=fit_without.converged ? "converged" : "not_converged",
            bic=fit_without.bic, delta_bic_vs_base=base_bic - fit_without.bic,
            bic_gain=individual_gain,
            selected=true,
            note="individual_delta_bic_if_removed"))
    end

    if budget_epuise
        n_np = count(t -> t.status == "not_tested_stage_budget", trials)
        push!(s.warnings,
            "M6 : BUDGET D'ÉTAGE ÉPUISÉ — $(n_np) essai(s) de forme non lancé(s). Les formes " *
            "retenues sont les meilleures parmi celles ESSAYÉES, pas parmi toutes les candidates.")
    end
    set_stage_deadline!(0)
    CSV.write(joinpath(s.outdir, "M6_covariate_shapes.csv"), DataFrame(trials))
    CSV.write(joinpath(s.outdir, "M6_covariate_shapes_trace.csv"), DataFrame(trace))
    CSV.write(joinpath(s.outdir, "M6_covariate_shapes_selected.csv"),
              DataFrame(effect=[_m6_effect_id(e) for e in selected],
                        covariate=[e.covariate for e in selected],
                        parameter=[e.parameter for e in selected],
                        shape=[e.shape for e in selected],
                        beta=[i <= length(final_fit.betas) ? final_fit.betas[i] : NaN
                              for i in eachindex(selected)],
                        rse_beta_pct=[_m6_beta_rse(final_fit, i) for i in eachindex(selected)],
                        individual_delta_bic=[get(effect_delta, _m6_effect_id(e), NaN)
                                              for e in selected]))

    _m6_apply_fit!(s, subjects, m, final_fit, copy(selected), base_bic, effect_delta)
    decision = isempty(selected) ? "aucune forme de covariable retenue" :
               "formes retenues : " * join([_m6_effect_id(e) for e in selected], ", ")
    record!(s, "M6", decision, "scm";
            delta_bic=isfinite(final_dbic) ? final_dbic : NaN,
            details=Dict{String,Any}(
                "engine" => "saemude",
                "n_candidates_tested" => length(trials),
                "n_effects" => length(selected),
                "baseline_bic" => base_bic,
                "final_bic" => final_fit.bic,
                "delta_bic_vs_baseline" => final_dbic,
                "min_bic_gain" => min_bic_gain,
                "rse_beta_max" => rse_beta_max,
                "max_select" => max_select,
                "backward" => backward,
                "selected_effects" => [Dict("covariate" => e.covariate,
                                            "parameter" => e.parameter,
                                            "shape" => e.shape,
                                            "beta" => _jn(e.beta),
                                            "rse_pct" => _jn(e.rse_pct),
                                            "delta_bic" => _jn(e.delta_bic),
                                            "source" => e.source)
                                       for e in selected]))
    save_state(s)
    return s
end
