# -----------------------------------------------------------------------------
# ⚠️ `occ_pat` N'EST PLUS PASSE : le noyau saemude ne le lit NULLE PART (mesure du
# 2026-10-11) et l'adaptateur REFUSE desormais un `occ_pat` non vide, parce que le passer a
# produit un ajustement NON-IOV presente comme IOV (job 1435993_4, 4 h 57). Le regroupement
# patient/occasion vient des DONNEES (ID = patient, colonne OCC). Mesure du 2026-10-28 : les
# bras IOV mouraient en M8 apres 7 h 42 de travail utile sur ce seul argument.
# M8 - flux/UDE diagnostic for the staged SAEM-UDE path.
#
# This stage is deliberately a post-hoc structural-bias screen, not a trainable
# UDE reinjection. It refits the current SAEM-UDE model exactly as specified by
# the staged state, extracts native residual diagnostics, and distils the
# individual relative residual signal onto a small PK-shaped feature library.
#
# clinical_use=false - research_poc_only=true
# -----------------------------------------------------------------------------

const M8_MIN_POINTS = 6
const M8_MIN_IPRED_ABS = 1e-6

_m8_num(x) = x isa Number ? Float64(x) : NaN
_m8_num(row::Dict{String,Any}, key::AbstractString, default=NaN) =
    haskey(row, String(key)) ? _m8_num(row[String(key)]) : default

function _m8_jsonable(x)
    if x isa AbstractFloat
        return isfinite(x) ? x : nothing
    elseif x isa Integer || x isa Bool || x isa AbstractString || x === nothing
        return x
    elseif x isa Dict
        return Dict{String,Any}(string(k) => _m8_jsonable(v) for (k, v) in x)
    elseif x isa Tuple
        return [_m8_jsonable(v) for v in x]
    elseif x isa AbstractVector
        return Any[_m8_jsonable(v) for v in x]
    else
        return x
    end
end

function _m8_refit_current(s::ModelState, subjects; opts, engine::SaemUDEEngine,
                           df=nothing, kept_ids::Vector{String}=String[],
                           compute_se::Bool=false)
    isempty(s.structure) && error("M8/saemude : aucune structure - M2 doit avoir tourne")
    init = _init_from_state(s)
    mask = isempty(s.iiv_mask) ? nothing : copy(s.iiv_mask)
    residual_error = _m6_residual_symbol(s)
    iov_mask, occ_pat = _m6_iov_context(s, df, kept_ids)
    cov_effects = copy(s.covariates)
    subject_covariates = isempty(cov_effects) ? Dict{String,Dict{String,Float64}}() :
                         _covariate_map_for_effects(df, kept_ids, cov_effects;
                                                     context="M8/saemude")
    return engine_fit(engine, s.structure, subjects, init; opts=opts,
                      iiv_mask=mask, iov_mask=iov_mask,
                      residual_error=residual_error, compute_se=compute_se,
                      covariate_effects=cov_effects,
                      subject_covariates=subject_covariates,
                      source_dataset=s.dataset, source_dv_scale=s.dv_scale)
end

function _m8_empty_signal_table()
    return DataFrame(id=String[], time=Float64[], dvid=Int[], occasion=Int[],
                     dv=Float64[], pred=Float64[], ipred=Float64[],
                     ires=Float64[], iwres=Float64[], conc=Float64[],
                     signal=Float64[])
end

function _m8_residual_signal(fit::EngineFit; min_ipred_abs::Float64=M8_MIN_IPRED_ABS)
    fit.native === nothing && return _m8_empty_signal_table()
    rows = getproperty(fit.native, :residuals)
    out = NamedTuple[]
    for row in rows
        censored = Bool(get(row, "censored", false))
        censored && continue
        dv = _m8_num(row, "dv")
        pred = _m8_num(row, "pred")
        ipred = _m8_num(row, "ipred")
        ires = _m8_num(row, "ires")
        iwres = _m8_num(row, "iwres")
        time = _m8_num(row, "time")
        id = String(get(row, "id", ""))
        dvid = Int(round(_m8_num(row, "dvid", 1.0)))
        occasion = Int(round(_m8_num(row, "occasion", 1.0)))
        isfinite(dv) && isfinite(ipred) && isfinite(ires) || continue
        abs(ipred) > min_ipred_abs || continue
        conc = max(abs(ipred), 1e-9)
        signal = ires / conc
        isfinite(signal) || continue
        push!(out, (id=id, time=time, dvid=dvid, occasion=occasion, dv=dv,
                    pred=pred, ipred=ipred, ires=ires, iwres=iwres,
                    conc=conc, signal=signal))
    end
    return isempty(out) ? _m8_empty_signal_table() : DataFrame(out)
end

function _m8_feature_matrix(conc::Vector{Float64})
    isempty(conc) && return String[], zeros(0, 0)
    cscale = maximum(abs, conc)
    cscale = isfinite(cscale) && cscale > 0.0 ? cscale : 1.0
    names = String["CONC"]
    cols = Vector{Float64}[copy(conc)]
    for km in (0.1, 0.3, 1.0) .* cscale
        push!(names, "CONC/(CONC+$(round(km, sigdigits=4)))")
        push!(cols, conc ./ (conc .+ km))
    end
    push!(names, "log1p(CONC/$(round(cscale, sigdigits=4)))")
    push!(cols, log1p.(conc ./ cscale))
    return names, reduce(hcat, cols)
end

function _m8_r2(signal::Vector{Float64}, fitted::Vector{Float64})::Float64
    length(signal) == length(fitted) || return NaN
    length(signal) >= 2 || return NaN
    denom = sum((signal .- mean(signal)) .^ 2)
    denom > 0.0 || return NaN
    return 1.0 - sum((signal .- fitted) .^ 2) / denom
end

function _m8_detect_nonlinear(terms)::Bool
    for t in terms
        name = String(t[1])
        if occursin("CONC/(CONC+", name) || startswith(name, "log1p(")
            return true
        end
    end
    return false
end

"""L'axe saturable a-t-il été EXAMINÉ pour ce modèle ? Lu dans la trace de M7, pas supposé."""
function _m8_axe_mm_examine(s::ModelState)
    occursin("_mm", s.structure) && return "structure_deja_saturable"
    f = joinpath(s.outdir, "M7_structure_recheck_pass$(s.loop_pass).csv")
    isfile(f) || (f = joinpath(s.outdir, "M7_structure_recheck_pass1.csv"))
    isfile(f) || return "m7_non_execute"
    t = try CSV.read(f, DataFrame) catch; return "trace_m7_illisible" end
    "structure" in names(t) || return "trace_m7_sans_structure"
    any(x -> occursin("_mm", String(x)), t.structure) ? "teste_par_m7" : "non_teste"
end

"""La note d'un signal non linéaire : ce qui a été FAIT, avec le chiffre quand il existe."""
function _m8_note_nonlineaire(s::ModelState)
    etat = _m8_axe_mm_examine(s)
    etat == "structure_deja_saturable" &&
        return "signal non lineaire detecte et la structure retenue EST saturable ($(s.structure)) : " *
               "residu restant, pas axe manquant"
    if etat == "teste_par_m7"
        f = joinpath(s.outdir, "M7_structure_recheck_pass$(s.loop_pass).csv")
        isfile(f) || (f = joinpath(s.outdir, "M7_structure_recheck_pass1.csv"))
        gain = try
            t = CSV.read(f, DataFrame)
            i = findfirst(x -> occursin("_mm", String(x)), t.structure)
            (i === nothing || !("gain_vs_courante" in names(t))) ? NaN : Float64(t.gain_vs_courante[i])
        catch; NaN end
        return isfinite(gain) ?
            "signal non lineaire detecte; l'homologue saturable A ETE TESTE par le re-controle M7 a " *
            "jeu d'effets egal et REJETE (gain $(round(gain, digits=2)) BIC, seuil 10)" :
            "signal non lineaire detecte; l'homologue saturable a ete teste par M7 (gain non lisible " *
            "dans la trace)"
    end
    return "signal non lineaire detecte; l'axe saturable N'A PAS ete examine ($(etat)) — " *
           "M7 doit tourner pour que l'homologue MM entre dans les candidats"
end

"""M8 — distille un signal de misspécification de flux depuis les résidus SAEM-UDE.

L'étape produit `M8_ude_flux.json` et `M8_ude_flux_data.csv`, et ne réinjecte AUCUN terme UDE dans
l'ODE : `reinjected = false` reste explicite dans l'état.

⚠️ La phrase « la réinjection n'est pas automatisée » que cette étape écrivait depuis des mois est
devenue FAUSSE le 2026-09-26 sur l'axe saturable : l'homologue MM de la structure courante est
désormais un candidat du re-contrôle M7 (`_m7_homologue_mm`), comparé à jeu d'effets égal. M8 dit donc
l'ISSUE de son signal (`mm_axis_examined`, `note`) au lieu de déclarer qu'il n'est pas écouté. Ce qui
reste non automatisé est la réinjection d'un terme UDE **appris** dans un flux — autre chose.
"""
function run_m8(s::ModelState, subjects; opts, engine::PKEngine=engine_from_name(s.engine),
                df=nothing, kept_ids::Vector{String}=String[],
                compute_se::Bool=false,
                min_points::Int=M8_MIN_POINTS,
                min_ipred_abs::Float64=M8_MIN_IPRED_ABS)
    engine isa SaemUDEEngine ||
        error("M8 : migration staged disponible uniquement pour le moteur saemude. " *
              "Le chemin legacy reste dans scripts/run_pipeline.jl.")

    fit = _m8_refit_current(s, subjects; opts=opts, engine=engine, df=df,
                            kept_ids=kept_ids, compute_se=compute_se)
    fit === nothing && error("M8/saemude : impossible de reconstruire le fit courant")

    data = _m8_residual_signal(fit; min_ipred_abs=min_ipred_abs)
    if nrow(data) < min_points
        result = Dict{String,Any}(
            "schema_version" => "pillar_b_m8_flux_v0.1",
            "stage" => "M8",
            "engine" => "saemude",
            "kind" => "posthoc_flux_screen",
            "trainable_ude" => false,
            "reinjected" => false,
            "status" => "insufficient_data",
            "n_points" => nrow(data),
            "min_points" => min_points,
            "min_ipred_abs" => min_ipred_abs,
            "note" => "pas assez de residus non censures avec IPRED fini pour distiller un flux")
        s.flux_correction = result
        CSV.write(joinpath(s.outdir, "M8_ude_flux_data.csv"), data)
        open(joinpath(s.outdir, "M8_ude_flux.json"), "w") do io
            JSON3.pretty(io, _m8_jsonable(result)); write(io, "\n")
        end
        record!(s, "M8", "diagnostic flux non calculable : $(nrow(data)) points", "diagnostic";
                details=result)
        save_state(s)
        return s
    end

    conc = Float64.(data.conc)
    signal = Float64.(data.signal)
    names, feats = _m8_feature_matrix(conc)
    terms, fitted, expr = lasso_distill(signal, feats, names)
    data.fitted_signal = fitted
    nonlinear = _m8_detect_nonlinear(terms)
    r2 = _m8_r2(signal, fitted)
    mean_abs_signal = mean(abs.(signal))
    max_abs_signal = maximum(abs.(signal))
    status = isempty(terms) ? "no_signal" : (nonlinear ? "nonlinear_signal" : "linear_signal")
    term_dicts = [Dict{String,Any}("feature" => String(t[1]), "coefficient" => Float64(t[2]))
                  for t in terms]
    result = Dict{String,Any}(
        "schema_version" => "pillar_b_m8_flux_v0.1",
        "stage" => "M8",
        "engine" => "saemude",
        "kind" => "posthoc_flux_screen",
        "basis" => "native_residuals_lasso_distillation",
        "target_flux" => "elimination",
        "trainable_ude" => false,
        "reinjected" => false,
        "status" => status,
        "n_points" => nrow(data),
        "min_ipred_abs" => min_ipred_abs,
        "expression" => expr,
        "terms" => term_dicts,
        "nonlinear_detected" => nonlinear,
        "r2" => r2,
        "mean_abs_relative_ires" => mean_abs_signal,
        "max_abs_relative_ires" => max_abs_signal,
        "source_fit" => Dict{String,Any}(
            "structure" => s.structure,
            "residual_error" => s.residual_error,
            "n_covariate_effects" => length(s.covariates),
            "iov" => s.iov,
            "bic" => fit.bic,
            "converged" => fit.converged),
        # ── CE QUE M7 A FAIT DU SIGNAL, ET NON PLUS « NON AUTOMATISÉE » ──────────────────────
        # Depuis le 2026-09-26, l'homologue saturable de la structure courante est un CANDIDAT du
        # re-contrôle M7 (`_m7_homologue_mm`), comparé à jeu d'effets égal. M8 n'a donc plus à
        # déclarer que la réinjection n'existe pas : elle existe, et cette note dit son ISSUE —
        # structure saturable retenue, ou testée et rejetée, ou axe déjà saturable. Laisser
        # « non automatisée » quand l'axe a été examiné serait faux dans l'autre sens.
        "mm_axis_examined" => _m8_axe_mm_examine(s),
        "note" => nonlinear ? _m8_note_nonlineaire(s) :
                  "diagnostic post-hoc uniquement; aucune modification de structure")

    CSV.write(joinpath(s.outdir, "M8_ude_flux_data.csv"), data)
    open(joinpath(s.outdir, "M8_ude_flux.json"), "w") do io
        JSON3.pretty(io, _m8_jsonable(result)); write(io, "\n")
    end
    # Alias legacy for downstream scripts that still look for the old M8 artefact name.
    open(joinpath(s.outdir, "PIPE_V2_M8_FLUX.json"), "w") do io
        JSON3.pretty(io, _m8_jsonable(result)); write(io, "\n")
    end

    s.flux_correction = result
    if nonlinear
        msg = "M8 : " * _m8_note_nonlineaire(s)
        msg in s.warnings || push!(s.warnings, msg)
    end
    decision = isempty(terms) ? "aucun signal de flux distillable" :
               "flux $(status) : $(expr)"
    record!(s, "M8", decision, "diagnostic";
            details=Dict{String,Any}(
                "engine" => "saemude",
                "trainable_ude" => false,
                "reinjected" => false,
                "status" => status,
                "n_points" => nrow(data),
                "nonlinear_detected" => nonlinear,
                "r2" => r2,
                "mean_abs_relative_ires" => mean_abs_signal))
    save_state(s)
    return s
end
