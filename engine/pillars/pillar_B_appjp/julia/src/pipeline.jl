# ─────────────────────────────────────────────────────────────────────────────
# pipeline.jl — Pipeline Pilier B v2 (auto-contenu, multithread).
#
# Chaîne : M0 → structure (XGBoost top-k/BIC, fo/transit × 1/2cmt, élim.
# linéaire/MM, F fixé=1) → covariables simples (M2a) → sauvetage résiduel
# L1/NN (M2_rescue) → AppPU (M2b) → formes exactes (M3a) → NN+PySR (M3c,
# guard flags, comparaison atomique) → sélection STEPWISE (forward+backward,
# multithread) → flux NN+PySR (M4) → boucle UDE → manifest Pilier C.
#
# Pilier B = générateur de CANDIDATS EMPIRIQUES. Pilier C fait la
# réconciliation sémantique. clinical_use=false, research_poc_only=true.
#
# Dépendances internes : base_utils.jl, pk_engine.jl, appu.jl, stages.jl
# (incluses par scripts/run_pipeline.jl). REPO = racine du dépôt.
# ─────────────────────────────────────────────────────────────────────────────
const REPO = normpath(joinpath(@__DIR__, "..", ".."))
_bridge(name) = joinpath(REPO, "bridges", name)

write_json2(path, x) = write_json(path, x)

get_F(m, res) = begin
    idx = findfirst(==("F"), m.params)
    idx === nothing ? 1.0 : res.theta_pop[idx]
end

# ── M3c : covariate SHAPE discovery via native-Julia LASSO distillation ───────
# Replaces the fragile Python PySR/sklearn bridge with `lasso_distill` (node_lasso.jl): LASSO over a
# PK candidate library (linear/log/quadratic) of the covariates onto the η residual → reveals whether
# a covariate effect is non-linear. Writes a PySR-compatible response so the downstream guard/compare
# steps are unchanged. (`dataset`/`python_exe` kept for call compatibility.)
function run_pysr_m3c(dataset, rows, m, res0, cand_cols, outdir;
                       target_param="CL", python_exe="python")
    pidx = findfirst(==(target_param), m.params)
    pidx === nothing && return Dict{String,Vector{Float64}}(), Tuple{String,String}[]
    vals = Dict{String,Vector{Float64}}()
    for c in cand_cols; vals[c] = col_as_float(rows, c); end
    names, feats = covariate_shape_features(vals)
    isempty(names) && return Dict{String,Vector{Float64}}(), Tuple{String,String}[]
    signal = Float64.(res0.eta_map[:, pidx])
    terms, fitted, expr = lasso_distill(signal, feats, names)
    isempty(terms) && return Dict{String,Vector{Float64}}(), Tuple{String,String}[]
    name = "PYSR_$(target_param)"
    write_json2(joinpath(outdir, "PYSR_response_$(target_param).json"),
        Dict("status"=>"ok", "engine"=>"node_lasso_julia",
             "discovered_equations"=>[Dict("expression"=>expr)],
             "fitted_values"=>collect(fitted)))
    println("[M3c] forme LASSO ($target_param): ", expr)
    fv = fitted .- mean(fitted)
    (length(fv) == length(rows) && std(fv) > 1e-10) ?
        (Dict(name=>fv), [(name, target_param)]) :
        (Dict{String,Vector{Float64}}(), Tuple{String,String}[])
end

# ── Guard flags PySR (section 7) ─────────────────────────────────────────────
const _NOISE_VARS = Set(["NOISE","RANDOM","ID","SUBJ","PATIENT","SUBJID","PATIENTID"])

function write_pysr_guard_flags(pysr_pairs, outdir)
    isempty(pysr_pairs) && return
    flags = Dict{String,Any}[]
    for (name, par) in pysr_pairs
        respp = joinpath(outdir, "PYSR_response_$(par).json")
        isfile(respp) || continue
        resp = try JSON3.read(read(respp, String)) catch; continue end
        eqs  = get(resp, :discovered_equations, [])
        expr = isempty(eqs) ? "" : String(get(eqs[1], :expression, ""))
        toks = [t for t in split(replace(expr, r"[^A-Za-z0-9_]" => " "), " ") if !isempty(t)]
        noise_found = [t for t in toks if uppercase(t) in _NOISE_VARS || occursin("NOISE", uppercase(t))]
        push!(flags, Dict{String,Any}(
            "effect"                          => "$(name)->$(par)",
            "target_parameter"                => par,
            "pysr_expression"                 => expr,
            "uses_noise_like_variable"        => !isempty(noise_found),
            "noise_like_variables_found"      => noise_found,
            "symbolic_proxy_of_existing_covariate" => false,
            "requires_holdout_validation"     => true,
            "bootstrap_stability_per_candidate_missing" => true,  # final model: PIPE_V2_BOOTSTRAP_STABILITY.json
            "permutation_test_missing"        => true,
            "diagnostic_status"               => "rse_unavailable",
            "warnings" => !isempty(noise_found) ? ["pysr_suspicious_noise_like_variable"] : String[],
        ))
    end
    write_json2(joinpath(outdir, "PIPE_V2_PYSR_GUARD_FLAGS.json"), flags)
end

# ── PySR vs décomposition atomique (section 8.3) ─────────────────────────────
function compare_pysr_vs_atomic_g(subjects, rows, kept_ids, m, res_base, pairs_current,
                                   pysr_pairs, extra_cols, outdir, stem; opts)
    isempty(pysr_pairs) && return
    cov_cols = isempty(rows) ? String[] : [string(k) for k in propertynames(first(rows))]
    rows_out = NamedTuple[]
    for (pysr_col, target_par) in pysr_pairs
        respp = joinpath(outdir, "PYSR_response_$(target_par).json")
        isfile(respp) || continue
        resp = try JSON3.read(read(respp, String)) catch; continue end
        eqs  = get(resp, :discovered_equations, [])
        expr = isempty(eqs) ? "" : String(get(eqs[1], :expression, ""))
        # Covariables réelles citées dans l'expression PySR
        comp_covs = [c for c in cov_cols
                     if length(c) > 1 && occursin(c, expr)
                        && !startswith(c, "PYSR") && !startswith(c, "EXACT")]
        isempty(comp_covs) && continue
        base_pairs = filter(p -> !startswith(p[1], "PYSR"), pairs_current)
        # BIC du composite PySR ajouté au modèle courant
        res_pysr, _, _, _ = _fit_combo_g(subjects, rows, kept_ids, m, res_base,
                                          vcat(base_pairs, [(pysr_col, target_par)]);
                                          opts=opts, extra_cols=extra_cols)
        pysr_bic = res_pysr === nothing ? NaN : res_pysr.bic_marginal
        # Meilleur BIC atomique (un seul cov composant)
        best_atomic_bic = Inf
        for cov in comp_covs
            ra, _, _, _ = _fit_combo_g(subjects, rows, kept_ids, m, res_base,
                                        vcat(base_pairs, [(cov, target_par)]);
                                        opts=opts, extra_cols=extra_cols)
            ra !== nothing && (best_atomic_bic = min(best_atomic_bic, ra.bic_marginal))
        end
        # BIC groupe atomique (tous les composants ensemble)
        rg, _, _, _ = _fit_combo_g(subjects, rows, kept_ids, m, res_base,
                                    vcat(base_pairs, [(c, target_par) for c in comp_covs]);
                                    opts=opts, extra_cols=extra_cols)
        group_bic = rg === nothing ? NaN : rg.bic_marginal
        # Décision (seuils : <3 → atomique, 3-6 → équivalent, >6 → PySR préféré)
        delta_a = isfinite(best_atomic_bic) && isfinite(pysr_bic) ? best_atomic_bic - pysr_bic : NaN
        delta_g = isfinite(group_bic) && isfinite(pysr_bic) ? group_bic - pysr_bic : NaN
        preferred = if !isfinite(delta_a);  "near_equivalent"
            elseif delta_a < 3.0;           "atomic"
            elseif delta_a <= 6.0;          "near_equivalent"
            else;                           "pysr_composite" end
        reason = if preferred == "atomic";          "pysr_improvement_less_than_3_bic"
            elseif preferred == "near_equivalent";  "pysr_and_atomic_within_3_to_6_bic"
            else;                                   "pysr_clearly_outperforms_atomic" end
        push!(rows_out, (
            dataset_id=stem, target_parameter=target_par,
            pysr_candidate_id=pysr_col, pysr_equation=expr,
            component_covariates=join(comp_covs, ","),
            pysr_bic=isfinite(pysr_bic) ? round(pysr_bic, digits=1) : missing,
            atomic_bic=isfinite(best_atomic_bic) ? round(best_atomic_bic, digits=1) : missing,
            group_bic=isfinite(group_bic) ? round(group_bic, digits=1) : missing,
            delta_bic_pysr_vs_atomic=isfinite(delta_a) ? round(delta_a, digits=2) : missing,
            delta_bic_pysr_vs_group=isfinite(delta_g)  ? round(delta_g,  digits=2) : missing,
            preferred_representation=preferred,
            decision_reason=reason,
            warnings="bootstrap_stability_final_only;permutation_test_missing",
        ))
    end
    !isempty(rows_out) &&
        CSV.write(joinpath(outdir, "PIPE_V2_PYSR_VS_ATOMIC_DECOMPOSITION.csv"), DataFrame(rows_out))
end

# ── M2_rescue : sauvetage résiduel par L1/ElasticNet (section 8) ─────────────
function run_residual_rescue(subjects, rows, kept_ids, m, res0, pairs_blind,
                              cand_cols, outdir, stem; opts, python_exe="python",
                              prior_pairs=Tuple{String,String}[], beta_guard=3.5,
                              prior_dbic_floor=-6.0)
    np = length(m.params)
    sfx = occursin("parallel", stem) ? "_parallel" : ""   # don't clobber primary artifacts
    # Export ETAs M0 + covariables pour le détecteur Python
    rescue_in = joinpath(outdir, "PIPE_V2_RESIDUAL_ETA_COVARIATES$(sfx).csv")
    eta_df = DataFrame()
    for pi in 1:np
        size(res0.eta_map, 1) >= 1 || continue
        eta_df[!, "ETA_$(m.params[pi])"] = res0.eta_map[:, pi]
    end
    for c in cand_cols; eta_df[!, c] = col_as_float(rows, c); end
    CSV.write(rescue_in, eta_df)
    detector_csv = joinpath(outdir, "PIPE_V2_RESIDUAL_COVARIATE_DETECTOR$(sfx).csv")
    bridge = _bridge("residual_covariate_detector.py")
    try; run(`$python_exe $bridge --input $rescue_in --output $detector_csv`)
    catch err; @warn "Residual detector échoué" err; return Tuple{String,String}[] end
    isfile(detector_csv) || return Tuple{String,String}[]
    det_df = try CSV.read(detector_csv, DataFrame) catch; return Tuple{String,String}[] end
    # Candidate set for the atomic CONFIRMATION retest = NN/L1-detector candidates ∪ biological
    # priors (priors enter via the NN, not by biasing the atomic BIC search). Each is confirmed
    # atomically with a BIC + RSE + β-clamp (identifiability) guard. PySR (M3c) separately checks
    # whether the shape is non-linear.
    nn_cands = Tuple{String,String}[]; sources = Dict{Tuple{String,String},String}()
    for r in eachrow(det_df)
        string(get(r, :status, "")) == "candidate_for_saem_retest" || continue
        cov = String(string(r.raw_covariate)); par = String(string(r.target_parameter))
        push!(nn_cands, (cov, par)); sources[(cov, par)] = "residual_nn_l1"
    end
    for (cov, par) in prior_pairs
        haskey(sources, (cov, par)) || (sources[(cov, par)] = "prior_via_nn"; push!(nn_cands, (cov, par)))
    end
    rescue_candidates = Tuple{String,String}[]; retest_rows = NamedTuple[]
    for (cov, par) in unique(nn_cands)
        (cov, par) in pairs_blind && continue   # déjà retenu par le blind
        par in m.params || continue
        res, cm = fit_atomic_g(subjects, rows, kept_ids, m, res0, (cov, par); opts=opts)
        res === nothing && continue
        dbic     = res0.bic_marginal - res.bic_marginal
        rse_beta = length(res.rse) >= np+1 ? res.rse[np+1] : NaN
        beta_ok  = abs(res.betas[1]) < beta_guard            # reject β at the ±4 clamp (degenerate)
        rse_ok   = !isfinite(rse_beta) || rse_beta < 75.0
        # HYBRID acceptance: data-driven (NN/L1) candidates need ΔBIC>2 (≈ SCM p<0.05); a candidate
        # CONFIRMED BY THE BIOLOGICAL PRIOR needs only a credible, well-estimated effect (β not at
        # clamp, β-RSE OK) with a relaxed ΔBIC floor — so a true but under-powered prior effect
        # (e.g. WT→V1, β≈1, ΔBIC=−4) is kept (relevance over raw significance), without admitting
        # weak data-driven pairs. Final call (clinical relevance) is Pillar C's.
        is_prior = get(sources, (cov, par), "") == "prior_via_nn"
        accepted = beta_ok && rse_ok && (is_prior ? dbic > prior_dbic_floor : dbic > 2.0)
        accepted && push!(rescue_candidates, (cov, par))
        push!(retest_rows, (
            dataset_id=stem, candidate_id="$(cov)->$(par)__rescue",
            raw_covariate=cov, target_parameter=par, source=get(sources, (cov, par), "residual_l1"),
            delta_bic_vs_current=round(dbic, digits=2), delta_bic_vs_base=missing,
            beta=round(res.betas[1], digits=4),
            se=missing, rse=isfinite(rse_beta) ? round(rse_beta, digits=1) : missing,
            bic=round(res.bic_marginal, digits=1),
            accepted_by_bic=accepted, accepted_by_diagnostics=beta_ok,
            status=accepted ? (is_prior && dbic <= 2.0 ? "accepted_prior_relaxed" : "accepted") :
                   (!beta_ok ? "rejected_beta_at_clamp" : (!rse_ok ? "rejected_rse" : "rejected")),
            warnings="bootstrap_stability_final_only;permutation_test_missing",
        ))
    end
    CSV.write(joinpath(outdir, "PIPE_V2_RESIDUAL_RESCUE_RETESTS$(sfx).csv"), DataFrame(retest_rows))
    !isempty(rescue_candidates) &&
        println("[M2_rescue] $(length(rescue_candidates)) sauvé(s): ",
                join(["$(c)->$(p)" for (c,p) in rescue_candidates], ", "))
    return rescue_candidates
end

# ── S0 bis : sélection de structure par XGBoost top-k (section 1) ────────────
"""Traduction des étiquettes du proposeur vers `PK_MODELS`. Le pont v0.7.8
(`xgb_profile_structure_bridge.py`) émet DÉJÀ les noms Julia : les 16 entrées identité rendent
la traduction transparente. Les 4 clés héritées restent pour l'ancien pont.
⚠️ Une étiquette absente de ce Dict est **silencieusement perdue** (voir la boucle de
`xgb_select_structure`) : c'est ce goulot qui plafonnait le pont à 4 structures alors que le
treillis en compte 16. Toute nouvelle étiquette DOIT être ajoutée ici."""
const XGB_TO_MODEL = Dict(
    # héritage (ancien pont à 4 structures)
    "1cmt_fo"      => "1cmt_oral_Ffix",
    "2cmt_fo"      => "2cmt_oral_Ffix",
    "1cmt_transit" => "1cmt_transit_Ffix",
    "2cmt_transit" => "2cmt_transit_Ffix",
    # treillis 16 — identité
    ("$s" => "$s" for s in LATTICE_16)...,
)
"""Run the XGBoost data-shape structural bridge. Returns `(models, status)` where `status ∈
{"ok","skipped","error"}`. A "skipped" status (e.g. xgboost not importable in `python_exe`) is
surfaced so the caller can FAIL LOUDLY instead of silently degrading to a BIC-only run that is
mislabeled as having used the data-shape prior."""
function xgb_select_structure(dataset, dv_scale, outdir, topk=3; python_exe="python")
    respp  = joinpath(outdir, "XGB_structural_response.json")
    # v0.7.8 : classifieur PERSISTÉ (279 features de profil, 16 structures). L'ancien pont
    # `xgb_structural_bridge.py` RÉ-ENTRAÎNAIT un XGBoost à chaque appel sur 9 features et 4
    # structures — la forme la plus concrète de la dérive consignée au §2 du roadmap.
    bridge = _bridge("xgb_profile_structure_bridge.py")
    try; run(`$python_exe $bridge --dataset $dataset --dv_scale $dv_scale --response $respp`)
    catch err; @warn "XGB structural bridge échoué" err; return String[], "error" end
    isfile(respp) || return String[], "error"
    r  = JSON3.read(read(respp, String))
    status = String(get(r, :status, "error"))
    if status != "ok"
        @warn "[S0/XGB] bridge status=$status" note=String(get(r, :note, ""))
        return String[], status
    end
    rk = get(r, :ranking, [])
    result = String[]
    for entry in rk
        mname = get(XGB_TO_MODEL, String(get(entry, :structure, "")), nothing)
        mname !== nothing && !(mname in result) && push!(result, mname)
        length(result) >= topk && break
    end
    if !isempty(rk)
        top1 = String(get(rk[1], :structure, "?"))
        p1   = round(Float64(get(rk[1], :prob, 0.0)), digits=2)
        println("[S0/XGB] top-$(topk): ", join(result, ", "), "  (1er=$top1, p=$p1)")
    end
    return result, "ok"
end

# ── M4 : flux correction via native-Julia LASSO (saturable-elimination detection) ────
# Replaces the PySR flux bridge: distil the FINAL model's relative residual onto candidate fluxes of
# CONC — linear vs MM/Emax saturation CONC/(km+CONC). A selected saturation term ⇒ non-linear
# elimination, triggering the mechanistic MM reinjection (ude_m4_reinject).
# NOTE (honesty): this is a POST-HOC, opt-in (`--use_flux`) LASSO SCREEN of the residual; it does NOT
# train a neural ODE in the pipeline path (the NODE/UDE code in node_lasso.jl is exercised only by
# scripts/node_lasso_demo.jl), and it runs AFTER covariate selection — it flags MM but does not
# replace the fitted structure `m`. Saturable structures are otherwise reachable directly via the
# 1cmt_mm/2cmt_mm candidates in the structural lattice. See docs/PILLAR_B_PIPELINE.md.
function run_flux_m4(subjects, m, res_fin, cm_fin, dataset, outdir; python_exe="python")
    np = length(m.params); concs = Float64[]; times = Float64[]; sigs = Float64[]
    for (i, s) in enumerate(subjects)
        eff   = cm_fin.K > 0 ? cov_effect_g(cm_fin, res_fin.betas, i, np) : zeros(np)
        eta_i = i <= size(res_fin.eta_map,1) ? res_fin.eta_map[i,:] : zeros(np)
        theta = [link_to_theta(res_fin.raw_pop[p] + eff[p] + eta_i[p], m.links[p]) for p in 1:np]
        yi    = safe_predict_model(m, theta, s)
        for j in eachindex(s.y)
            isfinite(yi[j]) || continue
            push!(concs, yi[j]); push!(times, s.ii > 0 ? mod(s.times[j], s.ii) : s.times[j])
            push!(sigs, (s.y[j] - yi[j]) / max(yi[j], 1e-8))
        end
    end
    isempty(sigs) && return Dict{String,Any}()
    CSV.write(joinpath(outdir, "FLUX_data.csv"), DataFrame(TIME=times, CONC=concs, SIGNAL=sigs))
    cmax = maximum(abs, concs) + 1e-9
    names = ["CONC"]; cols = Vector{Float64}[copy(concs)]                       # linear elimination
    for km in (0.1, 0.3, 1.0) .* cmax
        push!(names, "CONC/(CONC+$(round(km,digits=3)))"); push!(cols, concs ./ (km .+ concs))  # MM saturation
    end
    terms, _, expr = lasso_distill(sigs, reduce(hcat, cols), names)
    nonlinear = any(occursin("CONC/(", n) for (n, _) in terms)
    println("[M4] flux_elimination LASSO: ", expr, nonlinear ? "  → saturable (MM)" : "  → linear")
    results = Dict{String,Any}("flux_elimination" => Dict{String,Any}(
        "discovered_equations" => [Dict("expression" => expr)],
        "nonlinear_detected" => nonlinear, "engine" => "node_lasso_julia"))
    write_json2(joinpath(outdir, "PIPE_V2_M4_FLUX.json"), results); return results
end

# ── Boucle UDE M4 ─────────────────────────────────────────────────────────────
function ude_m4_reinject(subjects, m, res0, flux_results, init_overrides, outdir; opts)
    elim = get(flux_results, "flux_elimination", nothing); elim === nothing && return
    eqs  = get(elim, "discovered_equations", [])
    expr = isempty(eqs) ? "" : String(get(eqs[1], "expression", ""))
    nonlinear = Bool(get(elim, "nonlinear_detected", false)) ||
                occursin("CONC/(", expr) || occursin("/CONC", expr) || occursin("square", expr)
    mm_name = startswith(m.name, "2cmt") ? "2cmt_fo_mm_Ffix" : "1cmt_fo_mm_Ffix"
    mm = PK_MODELS[mm_name]
    allconc = vcat([s.y for s in subjects]...)
    km0 = max(median(filter(x->x>0, allconc)), 1e-4)
    cl_idx = findfirst(==("CL"), m.params)
    cl_lin = cl_idx === nothing ? 20.0 : res0.theta_pop[cl_idx]
    ov = copy(init_overrides)
    ov["KA"] = get(ov,"KA",get(ov,"KTR",1.5)); ov["Km"] = km0; ov["Vmax"] = cl_lin*km0
    raw0   = init_raw_for(mm; overrides=ov)
    res_mm = try
        stochastic_saem_g(subjects, mm, empty_covmodel_g(length(subjects)), raw0,
            fill(0.04, length(mm.params)), res0.s_add, res0.s_prop;
            opts=opts, fix_s_prop=true, compute_se=false, err_model=res0.err_model)
    catch err; @warn "UDE MM refit échoué" err; nothing end
    res_mm === nothing && return
    improved = res_mm.bic_marginal < res0.bic_marginal
    report = Dict(
        "trigger"         => Dict("flux"=>"elimination","expression"=>expr,"nonlinear_detected"=>nonlinear),
        "reinjected_model"=> mm_name, "linear_model"=>m.name,
        "bic_linear"      => res0.bic_marginal, "bic_mm_reinjected"=>res_mm.bic_marginal,
        "delta_bic_mm_vs_linear" => res0.bic_marginal - res_mm.bic_marginal,
        "mm_theta_pop"    => Dict(mm.params[i]=>res_mm.theta_pop[i] for i in 1:length(mm.params)),
        "decision"        => improved ? "MM_REINJECTION_IMPROVES" : "LINEAR_ELIMINATION_SUFFICIENT",
        "note"            => "UDE : NN(C)→PySR a suggéré une élimination saturable ; modèle MM réinjecté.",
    )
    write_json2(joinpath(outdir, "PIPE_V2_UDE_M4_LOOP.json"), report)
    @printf("[UDE] %s : BIC_lin=%.1f vs BIC_MM=%.1f → %s\n",
            mm_name, res0.bic_marginal, res_mm.bic_marginal, report["decision"])
    return report
end

# ── CLI ────────────────────────────────────────────────────────────────────────
function parse_cli2(args)
    d = Dict{String,Any}(); i = 1
    while i <= length(args)
        a = args[i]
        if startswith(a, "--")
            k = replace(a[3:end], "-" => "_")
            if i == length(args) || startswith(args[i+1], "--"); d[k] = true; i += 1
            else; d[k] = args[i+1]; i += 2 end
        else; i += 1 end
    end
    return d
end

function parse_init(s::String)
    d = Dict{String,Float64}()
    for kv in split(s, ",")
        p = split(strip(kv), "="); length(p) == 2 || continue
        v = tryparse(Float64, strip(p[2])); v === nothing && continue
        d[uppercase(strip(p[1]))] = v
    end
    return d
end

# ── main2 ─────────────────────────────────────────────────────────────────────
function main2()
    cli        = parse_cli2(ARGS)
    dataset    = String(get(cli, "dataset", "")); isempty(dataset) && error("--dataset requis")
    dv_scale   = parse(Float64, string(get(cli, "dv_scale",  "1.0")))
    outroot    = String(get(cli, "outdir", "results_pipeline_v2"))
    appu_yaml  = String(get(cli, "appu_yaml", ""))
    use_appu   = !isempty(appu_yaml) && isfile(appu_yaml)
    python_exe = String(get(cli, "python", "python"))
    # Le treillis CANONIQUE des 16, pas un sous-ensemble (invariant §5.2 du roadmap). L'ancien
    # défaut à 4 structures rendait MM / lag / zero inatteignables par construction.
    default_models = join(LATTICE_16, ",")
    models     = split(String(get(cli, "models", default_models)), ",")
    cli_init   = haskey(cli, "init") ? parse_init(string(cli["init"])) : Dict{String,Float64}()
    opts       = default_saem_options(
        n_burnin = parse(Int, string(get(cli,"n_burnin","100"))),
        n_conv   = parse(Int, string(get(cli,"n_conv","150"))),
        seed     = parse(Int, string(get(cli,"seed","2026"))))

    stem   = replace(basename(dataset), r"\.csv$" => "")
    outdir = joinpath(outroot, stem); ensure_dir(outdir)
    println("\n","═"^70,"\n[PIPELINE B v2] $stem  use_appu=$use_appu  models=$(join(models,","))\n","═"^70)

    df = CSV.read(dataset, DataFrame; comment="#")
    # --freeze_sigma: paired-protocol arm reproducing the pre-660fd11 behaviour (σ held at its init).
    haskey(cli, "freeze_sigma") && (_INLOOP_SIGMA[] = false;
        println("[σ] PROTOCOLE APPARIÉ : estimation en boucle DÉSACTIVÉE (σ figé à l'init)"))
    subjects, kept_ids = load_subjects(df; dv_scale=dv_scale)
    # La garde d'unités vaut ICI AUSSI. Ce chemin (`main2`, une seule passe) ne passe pas par
    # `run_m0` : une garde posée dans un seul des deux points d'entrée, c'est une chance sur deux de
    # ne pas voir le facteur 1 000 de pccp (2026-10-01, invariant §5.11).
    let (u_ok, u_motif, _) = _m0_garde_unites(subjects, dv_scale)
        if !u_ok && get(ENV, "APPJP_UNITES_FORCE", "0") != "1"
            error("PIPELINE/unités : $u_motif. Rien n'est ajusté : un fit convergé en unités " *
                  "incohérentes est indétectable en aval. Déduire `dv_scale` de l'unité déclarée, " *
                  "ou poser APPJP_UNITES_FORCE=1 si le jeu est légitimement hors bande.")
        end
        !u_ok && @warn "PIPELINE/unités : REFUS LEVÉ par APPJP_UNITES_FORCE — $u_motif"
    end
    # Route detection replaces the ORAL default candidate set when the profiles show no absorption
    # phase. Only the DEFAULT is overridden — an explicit --models always wins, so fit-truth runs
    # and ablations keep full control.
    if !haskey(cli, "models") && looks_iv_bolus(df, subjects)
        models = split("1cmt_iv,2cmt_iv", ",")
        println("[route] bolus IV détecté (Cmax au 1er prélèvement) → candidats $(join(models, ", "))")
    end
    isempty(subjects) && error("Aucun sujet valide.")
    rows      = first_subject_covariates(df, kept_ids)
    # IOV is ON BY DEFAULT when the data has repeated occasions per patient (ORIG_ID groups several
    # ID rows): the SAEM then fits η_patient + κ_occasion, as the human method does — Woillard 2011
    # reports IOV on Ktr/Vc/CL, 79% on Vc/F (his largest variability component). A non-IOV base on
    # multi-occasion data forces occasion variance into the structural θ and collapses V1. Opt out
    # with --no-iov. IIV (η_patient) is always estimated, IOV or not.
    occ_pat = nothing
    if !haskey(cli, "no-iov")
        cand_occ, n_pat = patient_index_for(df, kept_ids)
        n_pat < length(kept_ids) ?
            (occ_pat = cand_occ; println("[IOV] default ON: $(length(kept_ids)) occasions → $(n_pat) patients (ORIG_ID); SAEM η_patient+κ_occasion")) :
            println("[IOV] no repeated occasions (ORIG_ID==ID) → IIV-only SAEM")
    else
        println("[IOV] disabled by --no-iov → IIV-only SAEM")
    end
    # Both M0/structure (discover_structure(occ_pat=…) below) and the covariate search (the candidate
    # fits read _IOV_OCC[]) use the SAME IOV likelihood, so ΔBIC compares IOV to IOV — subtracting a
    # non-IOV M0 from IOV candidates made every covariate look catastrophic (−85…−437 on pccp).
    # The search runs THREADED: stochastic_saem_iov_g / laplace_bic_iov_g are all-local (per-call RNG
    # + buffers); test/iov_threadsafety.jl ran 8 concurrent fits ×5, bit-identical to serial, no
    # crash — retiring the old "IOV not thread-safe → serial → 8h timeout" workaround.
    _IOV_OCC[] = occ_pat
    cand_cols = candidate_covariate_columns(df, rows)
    appu      = use_appu ? load_appu_export_v021(appu_yaml) : nothing
    println("[v2] N=$(length(subjects)) ; covariables=$(join(cand_cols,", "))")

    init_overrides = merge(auto_init_natural(subjects), cli_init)
    # Biological covariate priors as covariate -> PK PROCESS/DOMAIN (CYP->elimination,
    # ST->absorption, WT->distribution). `expand_cov_priors(model)` maps each domain to THAT
    # structure's parameters in the domain (so WT->distribution covers V1, V2 AND Q), softly
    # prioritised in the SCM so domain-consistent pairs beat spurious ones (CYP->V1). MOCK now;
    # replace with Pillar-A-claim-derived domains once Pillar A is reliable.
    cov_domains = Dict{String,String}(); cov_pairs = Set{Tuple{String,String}}()
    # NB: REPO = <root>/pillars/pillar_B_appjp (correct for bridges); the priors live under the
    # actual repo root, two levels up — otherwise the file is never found and priors silently
    # never load (this previously disabled the domain filter, leaving spurious HT→V1/CYP→V1).
    _repo_root = normpath(joinpath(REPO, "..", ".."))
    cpp = String(get(cli, "cov_priors", ""))
    if isempty(cpp)
        cpp = joinpath(_repo_root, "artifacts", "pillar_c", "input", "covariate_priors_$(stem).json")
        # Fall back to the generic default (covariate->domain rules are dataset-agnostic by name).
        isfile(cpp) || (cpp = joinpath(_repo_root, "artifacts", "pillar_c", "input", "covariate_priors_default.json"))
    end
    if isfile(cpp)
        try
            pj = JSON3.read(read(cpp, String))
            for (k, v) in get(pj, :domains, Dict()); cov_domains[String(k)] = lowercase(String(v)); end
            for pr in get(pj, :pairs, []); push!(cov_pairs, (String(pr[1]), String(pr[2]))); end
            println("[priors] $(length(cov_domains)) covariate-domain priors + $(length(cov_pairs)) explicit pairs from $(basename(cpp))")
        catch err; @warn "cov_priors load failed" err end
    end
    _DOMAIN_PARAMS = Dict("elimination"=>["CL","VMAX","KM"], "absorption"=>["KA","KTR","MTT","TLAG","ALAG"],
                          "distribution"=>["V","V1","V2","VP","Q"])
    expand_cov_priors(mp::Vector{String}) = begin
        s = Set{Tuple{String,String}}()
        for (cov, dom) in cov_domains, p in get(_DOMAIN_PARAMS, dom, String[])
            p in mp && push!(s, (cov, p))
        end
        union(s, Set((c, p) for (c, p) in cov_pairs if p in mp))
    end
    # SOFT biological preference (generic, by covariate name — not compound-specific): a covariate
    # with a known domain (e.g. HT→elimination) is PREFERRED on that domain's params (CL) and
    # DEMOTED (not blocked) on cross-domain params (V1). Strong data can still override; the real
    # safeguards against degenerate effects are the β-clamp guard + β-RSE gate. Covariates without
    # a prior domain are unconstrained (data-driven).
    _param_domain = Dict(p => dom for (dom, ps) in _DOMAIN_PARAMS for p in ps)
    is_cross_domain((cov, par)::Tuple{String,String}) =
        haskey(cov_domains, cov) && haskey(_param_domain, par) && _param_domain[par] != cov_domains[cov]
    cross_of(pairs) = Set(p for p in pairs if is_cross_domain(p))
    println("[v2] init auto = ", Dict(k=>round(v,digits=2) for (k,v) in init_overrides
                                     if k in ("CL","V1","V","KA","KTR","Q","V2")))

    # ── S0 : découverte du modèle structural ──────────────────────────────────
    xgb_ranking = String[]
    if haskey(cli, "use_xgb")
        # Défaut = 16 : on veut l'ORDRE COMPLET du treillis, pas un top-3. Depuis que le
        # classement priorise au lieu de tronquer, un topk court ne fait que perdre de
        # l'information de priorisation sur la queue du classement.
        topk = parse(Int, string(get(cli, "xgb_topk", "16")))
        println("\n[S0/XGB] sélection de structure par XGBoost (top-$(topk))…")
        xgb_ranking, xgb_status = xgb_select_structure(dataset, dv_scale, outdir, topk; python_exe=python_exe)
        if xgb_status != "ok"
            msg = "XGBoost structural prior requested (--use_xgb) but the bridge returned " *
                  "status=$(xgb_status) (python_exe=$(python_exe)). The data-shape structure " *
                  "selection did NOT run; a fit produced now would be BIC-only yet mislabeled. " *
                  "Fix: pass --python <a Python with xgboost installed> (e.g. the project .venv), " *
                  "or pass --xgb_optional to explicitly allow the BIC-only fallback."
            if haskey(cli, "xgb_optional")
                @warn "[S0/XGB] $msg — proceeding BIC-only (--xgb_optional set)."
            else
                error(msg)
            end
        end
        # ⚠️ Le classement du proposeur est un ORDRE DE PRIORITÉ, JAMAIS une troncature de
        # l'espace de recherche. Mesuré le 2026-07-02 sur les 11 sims à vérité connue : la vérité
        # n'est dans le top-3 du proposeur persisté que dans **36 %** des cas (exact 9 %,
        # axe distribution 73 %, axe élimination 45 % avec un biais massif vers `mm`).
        # L'ancien code remplaçait `models` par `xgb_ranking[1:topk]` — il retirait donc la vraie
        # structure de l'espace de recherche 2 fois sur 3, fabriquant mécaniquement le symptôme
        # « la bonne réponse n'était pas dans l'espace de recherche » (roadmap §2) et violant
        # l'invariant §5.2 (ne jamais réduire le treillis). Voir `docs/ROADMAP_PILLAR_B.md`.
        if !isempty(xgb_ranking)
            candidates = haskey(cli, "models") ?
                [String(strip(s)) for s in split(String(cli["models"]), ",")] : Vector{String}(models)
            # priorisés d'abord (dans l'ordre du proposeur), puis TOUS les autres candidats.
            ordered = [mm for mm in xgb_ranking if mm in candidates]
            append!(ordered, [mm for mm in candidates if !(mm in ordered)])
            models = ordered
        end
    end
    println("\n[S0] découverte du modèle structural (candidats: $(join(models,", ")))…")
    xgb_pick = isempty(xgb_ranking) ? "" : String(first(xgb_ranking))
    # Structure selection is NON-IOV: the compartmental structure follows the concentration-time
    # shape and is robustly picked by the marginal fit (2cmt+transit for tacrolimus, on all seeds),
    # as the human does FIRST (Woillard: "tested different structural models; retained 2cmt+Erlang-3"
    # THEN "IIV/IOV added"). The IOV Laplace BIC's finite-difference Hessian (d = np·(1+occasions),
    # up to 30) is too fragile to compare structures of different dimension — with IOV on it inverted
    # the ranking and chose 1cmt over 2cmt+transit. IOV is applied AFTER, on the chosen structure.
    m, res0, struct_df, parallel, bic_pick, param_estimability =
        discover_structure(subjects, Vector{String}(models), init_overrides; opts=opts, xgb_pick=xgb_pick,
                           occ_pat=nothing, outdir=outdir, python_exe=python_exe)
    CSV.write(joinpath(outdir, "PIPE_V2_STRUCTURAL_SELECTION.csv"), struct_df)
    # Primary = data-shape (XGBoost) pick when it decided over BIC; the alternative model
    # (the BIC pick) is kept in parallel for review. `param_estimability` (identified /
    # weak_or_collapsed / not_converged) reports the SAEM fit quality of the primary SEPARATELY —
    # the structure is data-shape-driven, the fit quality is a flag for Pillar C, not a veto.
    primary_basis = (m.name == xgb_pick && xgb_pick != bic_pick) ? "data_shape_xgboost" : "bic"
    println("[S0] primary=$(m.name) basis=$(primary_basis) param_estimability=$(param_estimability)")
    if parallel !== nothing
        pm, pres = parallel.m, parallel.res
        CSV.write(joinpath(outdir, "PIPE_V2_PARALLEL_XGB_PARAMETERS.csv"), DataFrame(
            parameter=pm.params, theta_pop=pres.theta_pop, omega_var=pres.omega,
            cv_pct=sqrt.(pres.omega).*100, rse_pct=pres.rse[1:length(pm.params)]))
        write_json2(joinpath(outdir, "PIPE_V2_PARALLEL_XGB_MODEL.json"), Dict(
            "structural_model"=>pm.name,                # the parallel/alternative model's own structure
            "primary_structure"=>m.name, "primary_basis"=>primary_basis,
            "xgb_structure"=>xgb_pick, "bic_selected_structure"=>bic_pick,
            "xgb_bic"=>pres.bic_marginal, "xgb_max_rse_pct"=>parallel.rse,
            "xgb_converged"=>pres.converged, "xgb_prob_top1"=>(isempty(xgb_ranking) ? nothing : xgb_pick),
            "reason"=>"BIC ($(bic_pick)) and data-shape XGBoost ($(xgb_pick)) disagree; primary=$(m.name) by $(primary_basis); alternative kept for review (BIC not sole criterion).",
            "clinical_use"=>false, "research_poc_only"=>true))
        println("[S0] structure: BIC=$(bic_pick) vs data-shape=$(xgb_pick) → primary=$(m.name) ($(primary_basis)); parallèle=$(pm.name)")
    end
    # IOV M0 refit on the CHOSEN structure (η_patient + κ_occasion). Structure was fixed non-IOV
    # above; now M0 and the covariate search (which read _IOV_OCC[]) share ONE IOV likelihood, so
    # their ΔBIC is like-with-like (a non-IOV M0 minus IOV candidates made every covariate look
    # catastrophic, −85…−437). Warm-started from the non-IOV M0's η (decomposed into η_patient+κ).
    if occ_pat !== nothing
        println("[M0-IOV] refit du modèle retenu ($(m.name)) avec η_patient + κ_occasion…")
        np0 = length(m.params); cm0 = empty_covmodel_g(length(subjects))
        volidx = findall(p -> m.params[p] in ("V1", "V2", "V", "Vp", "Vc"), 1:np0)
        init_anchor = init_raw_for(m; overrides=init_overrides)   # physiological (NCA/sequential) init
        # DETECTOR: fit M0-IOV under several seeds, each started from a seed-perturbed VOLUME init so
        # the seeds probe different basins. A volume whose fitted value swings across seeds is
        # non-identifiable (the classic 2-cmt V1/V2 swap) → we PIN it to the physiological init,
        # exactly as Woillard FIXED Vp/F=500 before releasing it in the final model.
        r0iov, spread = try
            _seeds_and_spread(opts, np0; n=5) do sopts
                start = copy(res0.raw_pop)
                for v in volidx; start[v] += (Float64(sopts.seed % 7) - 3.0) * 0.4; end   # ±1.2 log swing
                stochastic_saem_iov_g(subjects, occ_pat, m, cm0, start, res0.omega, res0.s_add,
                                      res0.s_prop; opts=sopts, compute_se=false,
                                      anchor_raw=copy(res0.raw_pop), init_eta=res0.eta_map,
                                      err_model=res0.err_model)
            end
        catch err; @warn "M0 IOV detector échoué; on garde le M0 non-IOV" err; (nothing, zeros(np0)) end
        unstable_vol = [p for p in volidx if spread[p] > 1.1]     # >3x swing across seeds
        pin = isempty(unstable_vol) ? Int[] :
              (let j = findfirst(p -> m.params[p] == "V2", unstable_vol)   # prefer the peripheral (Woillard)
                   j !== nothing ? [unstable_vol[j]] : [unstable_vol[argmax(spread[unstable_vol])]]
               end)
        if !isempty(pin)
            println("[M0-IOV] non identifiable (multi-seed, range log " *
                    "$(round(maximum(spread[pin]), digits=2))): $(join([m.params[p] for p in pin], ",")) " *
                    "→ fixé sur l'init physiologique (façon Woillard V2)")
            # ALL volumes return to the physiological init, not only the pinned one. Once the volume
            # degeneracy is detected, res0's volumes are untrustworthy: on seed 202 the non-IOV M0
            # already sat at V1=36.9, and a ±2 log clamp around THAT still permits V1=9.2 (measured).
            # Anchoring every volume at the NCA/sequential init reproduces Woillard's setup — V2 held
            # at a physiological value, V1 estimated from a sensible starting point (seed 101, whose
            # res0 was in the good basin, then reaches V1=287.8 vs his 238-486).
            hybrid = copy(res0.raw_pop); for p in volidx; hybrid[p] = init_anchor[p]; end
            rp = try
                # `hybrid` doubles as the plausibility reference: the pinned parameter is clamped
                # anyway, but the UNPINNED volumes still roam ±2 log, which is what let V1 reach
                # 9.2 L. Rejecting modes >5× from the physiological init closes that door.
                _best_of_seeds(opts; anchor_raw=hybrid) do sopts
                    stochastic_saem_iov_g(subjects, occ_pat, m, cm0, hybrid, res0.omega, res0.s_add,
                                          res0.s_prop; opts=sopts, compute_se=true, anchor_raw=hybrid,
                                          init_eta=res0.eta_map, pin_idx=pin,
                                          err_model=res0.err_model)
                end
            catch err; @warn "M0 IOV pinned refit échoué" err; nothing end
            rp !== nothing && (r0iov = rp)
        end
        r0iov !== nothing && (res0 = r0iov)
    end
    # IIV structure refinement, BEFORE covariates: an ω the data cannot inform is a BIC parameter
    # spent for nothing and a source of instability, and it distorts every comparison downstream.
    # Runs on the non-IOV M0 for the same reason structure selection does — one decision at a time.
    iiv_mask = trues(length(m.params))
    if occ_pat === nothing
        iiv_mask, res_iiv, iiv_trace = refine_iiv_structure_g(
            subjects, m, res0, empty_covmodel_g(length(subjects)),
            init_raw_for(m; overrides=init_overrides), fill(0.04, length(m.params));
            opts=opts, anchor_raw=init_raw_for(m; overrides=init_overrides))
        nrow(iiv_trace) > 0 && CSV.write(joinpath(outdir, "PIPE_V2_IIV_STRUCTURE.csv"), iiv_trace)
        if !all(iiv_mask)
            dropped = [m.params[p] for p in 1:length(m.params) if !iiv_mask[p]]
            println("[IIV] structure retenue : η sur $(join([m.params[p] for p in 1:length(m.params) if iiv_mask[p]], ", ")) " *
                    "— retirée sur $(join(dropped, ", "))")
            res0 = res_iiv
        end
    end
    bic_m0 = res0.bic_marginal
    println("[S0] modèle retenu = $(m.name)  BIC=$(round(bic_m0,digits=1))  F=$(round(get_F(m,res0),digits=3))")
    CSV.write(joinpath(outdir, "PIPE_V2_M0_PARAMETERS.csv"), DataFrame(
        parameter=m.params, theta_pop=res0.theta_pop, omega_var=res0.omega,
        cv_pct=sqrt.(res0.omega).*100, rse_pct=res0.rse[1:length(m.params)]))

    # ── M2a : covariables blind ────────────────────────────────────────────────
    println("\n[M2a] covariables blind…")
    blind_df, blind_sel = screen_blind_g(subjects, rows, kept_ids, m, res0, cand_cols; opts=opts)
    CSV.write(joinpath(outdir, "PIPE_V2_M2a_BLIND.csv"), blind_df)
    println("[M2a] blind: ", join(["$(c)->$(p)" for (c,p) in blind_sel], ", "))

    # ── M2_rescue : détecteur résiduel L1 (section 8) ─────────────────────────
    println("\n[M2_rescue] détecteur résiduel L1/ElasticNet…")
    rescue_pairs = run_residual_rescue(subjects, rows, kept_ids, m, res0, blind_sel,
                                       cand_cols, outdir, stem;
                                       opts=opts, python_exe=python_exe,
                                       prior_pairs=collect(expand_cov_priors(m.params)))

    # ── M2b AppPU + M3a formes exactes ────────────────────────────────────────
    appu_sel = Tuple{String,String}[]; covered = Set{String}()
    extra_cols = Dict{String,Vector{Float64}}(); exact_pairs = Tuple{String,String}[]
    not_testable_mods = NamedTuple[]
    if use_appu
        println("\n[M2b] modules AppPU…")
        appu_df, appu_sel, covered, not_testable_mods = test_appu_g(
            subjects, rows, kept_ids, m, res0, appu, stem, outdir; opts=opts)
        CSV.write(joinpath(outdir, "PIPE_V2_M2b_APPU.csv"), appu_df)
        println("[M2b] appu: ", join(["$(c)->$(p)" for (c,p) in appu_sel], ", "))
        println("\n[M3a] formes exactes intégrées…")
        exact_df, extra_cols, exact_pairs = build_exact_candidates_g(
            subjects, rows, kept_ids, m, res0, appu; opts=opts)
        CSV.write(joinpath(outdir, "PIPE_V2_M3a_EXACT.csv"), exact_df)
        println("[M3a] retenus: ", join(["$(c)->$(p)" for (c,p) in exact_pairs], ", "))
    end

    # ── M3c : NN+PySR — optionnel ─────────────────────────────────────────────
    pysr_pairs = Tuple{String,String}[]
    if haskey(cli, "use_pysr")
        println("\n[M3c] NN(cov)+PySR…")
        for tp in split(String(get(cli, "pysr_params", "CL")), ",")
            ec, pp = run_pysr_m3c(dataset, rows, m, res0, cand_cols, outdir;
                                  target_param=strip(tp), python_exe=python_exe)
            merge!(extra_cols, ec); append!(pysr_pairs, pp)
        end
        println("[M3c] candidats PySR: ", join(["$(c)->$(p)" for (c,p) in pysr_pairs], ", "))
        write_pysr_guard_flags(pysr_pairs, outdir)
    end

    # ── M_FINAL : sélection stepwise blind + guidée ────────────────────────────
    scards = Dict{String,Any}[]; all_trials = DataFrame()
    sc0 = scorecard_g(subjects, m, res0, empty_covmodel_g(length(subjects)); dbic=0.0)
    sc0["label"] = "M0"; push!(scards, sc0)

    # Pool = blind ∪ NN/prior-confirmed rescue (no hard filter). Domain-consistent pairs are softly
    # PREFERRED (priority bonus); cross-domain pairs are softly DEMOTED (malus) but kept so strong
    # data can still win. NN-confirmed rescue pairs also get the priority bonus.
    # Prior-confirmed = prior-derived pairs that survived the (relaxed) rescue → kept on relevance
    # grounds in forward_select even at marginal/negative ΔBIC (hybrid threshold).
    prior_confirmed_m = intersect(Set(rescue_pairs), expand_cov_priors(m.params))
    blind_pool = unique(vcat(blind_sel, rescue_pairs))
    res_b, cm_b, pairs_b, dbic_b, trace_b, trials_b, ties_b = forward_select_g(
        subjects, rows, kept_ids, m, res0, blind_pool; opts=opts, label="blind",
        priority=union(Set(rescue_pairs), expand_cov_priors(m.params)), demote=cross_of(blind_pool),
        prior_confirmed=prior_confirmed_m)
    scb = scorecard_g(subjects, m, res_b, cm_b; dbic=dbic_b)
    scb["label"] = "M_FINAL_BLIND"; push!(scards, scb)
    all_trials = vcat(all_trials, trials_b)
    CSV.write(joinpath(outdir, "PIPE_V2_MFINAL_BLIND_TRACE.csv"), trace_b)

    res_fin, cm_fin, pairs_fin, dbic_fin, ties_fin = res_b, cm_b, pairs_b, dbic_b, ties_b
    if use_appu
        # Pool guidé = union (AppPU ∪ blind ∪ rescue ∪ exact ∪ PySR), no hard filter.
        # Priority bonus to AppPU/exact/NN-confirmed rescue + domain-consistent pairs; cross-domain demoted.
        pool_guided = unique(vcat(appu_sel, blind_sel, rescue_pairs, exact_pairs, pysr_pairs))
        prio = union(Set(vcat(appu_sel, exact_pairs, rescue_pairs)), expand_cov_priors(m.params))
        res_g, cm_g, pairs_g, dbic_g, trace_g, trials_g, ties_g = forward_select_g(
            subjects, rows, kept_ids, m, res0, pool_guided;
            opts=opts, extra_cols=extra_cols, label="guided", priority=prio, demote=cross_of(pool_guided),
            prior_confirmed=prior_confirmed_m)
        scg = scorecard_g(subjects, m, res_g, cm_g; dbic=dbic_g)
        scg["label"] = "M_FINAL_GUIDED"; push!(scards, scg)
        all_trials = vcat(all_trials, trials_g)
        CSV.write(joinpath(outdir, "PIPE_V2_MFINAL_GUIDED_TRACE.csv"), trace_g)
        res_fin, cm_fin, pairs_fin, dbic_fin, ties_fin = res_g, cm_g, pairs_g, dbic_g, ties_g
        # PySR vs décomposition atomique — après que les paires guidées sont connues
        if haskey(cli, "use_pysr") && !isempty(pysr_pairs)
            println("\n[M3c/compare] PySR vs atomiques…")
            compare_pysr_vs_atomic_g(subjects, rows, kept_ids, m, res0,
                                     pairs_g, pysr_pairs, extra_cols, outdir, stem; opts=opts)
        end
    end
    CSV.write(joinpath(outdir, "PIPE_V2_COMBINATION_TRIALS.csv"), all_trials)

    # ── IOV final refit (--iov) ───────────────────────────────────────────────
    # The covariate SEARCH ran on the standard SAEM (stable, multithreaded). Now refit the SELECTED
    # model ONCE with IOV (η_patient + κ_occasion), single-threaded, so the reported θ and covariate
    # β are IOV-estimated — matching Woillard. (Running IOV inside the threaded search segfaulted.)
    if occ_pat !== nothing
        println("[IOV] refit of the final selected model (η_patient + κ_occasion)…")
        riov = try
            stochastic_saem_iov_g(subjects, occ_pat, m, cm_fin, res_fin.raw_pop, res_fin.omega,
                                  res_fin.s_add, res_fin.s_prop; opts=opts,
                                  compute_se=true, anchor_raw=copy(res_fin.raw_pop),
                                  init_eta=res_fin.eta_map, init_betas=res_fin.betas,
                                  init_omega_k=res_fin.omega_k, err_model=res_fin.err_model)
        catch err; @warn "IOV final refit failed; keeping non-IOV final model" err; nothing end
        riov !== nothing && (res_fin = riov)
    end

    # ── Égalités non résolues : on garde les deux ─────────────────────────────
    if !isempty(ties_fin)
        write_json2(joinpath(outdir, "PIPE_V2_TIES.json"),
            [Dict("step"=>t.step, "chosen"=>t.chosen, "alternative"=>t.alternative,
                  "gain_chosen"=>t.gain_chosen, "gain_alt"=>t.gain_alt) for t in ties_fin])
        alts = Any[]
        for (k, t) in enumerate(ties_fin)
            length(alts) >= 3 && break
            alt_pairs = [p == t.chosen_pair ? t.alt_pair : p for p in pairs_fin]
            # _fit_combo_g returns (res, dbic, max_rse, covmodel) — keep da=dbic, ca=covmodel.
            ra, da, _, ca = _fit_combo_g(subjects, rows, kept_ids, m, res0, alt_pairs;
                                          opts=opts, extra_cols=extra_cols)
            ra === nothing && continue
            CSV.write(joinpath(outdir, "PIPE_V2_MFINAL_ALT$(k)_BETAS.csv"),
                DataFrame(effect=ca.cov_names, beta=ra.betas))
            push!(alts, Dict("swap"=>"$(t.chosen)⇄$(t.alternative)", "effects"=>ca.cov_names,
                             "betas"=>Dict(ca.cov_names[i]=>ra.betas[i] for i in 1:ca.K),
                             "delta_bic_vs_m0"=>da))
            println("[TIE] ex-aequo $(t.chosen) ⇄ $(t.alternative) → alternatif gardé")
        end
        write_json2(joinpath(outdir, "PIPE_V2_MFINAL_ALTERNATIVES.json"), alts)
    end

    np = length(m.params)
    CSV.write(joinpath(outdir, "PIPE_V2_MFINAL_PARAMETERS.csv"), DataFrame(
        parameter=m.params, theta_pop=res_fin.theta_pop, omega_var=res_fin.omega,
        cv_pct=sqrt.(res_fin.omega).*100, rse_pct=res_fin.rse[1:np]))
    cm_fin.K > 0 && CSV.write(joinpath(outdir, "PIPE_V2_MFINAL_BETAS.csv"), DataFrame(
        effect=cm_fin.cov_names, beta=res_fin.betas,
        rse_beta_pct=[np+k<=length(res_fin.rse) ? res_fin.rse[np+k] : NaN for k in 1:cm_fin.K]))
    # GOF diagnostics (residual criteria, not BIC alone) for M0 and the final model.
    write_gof_g(subjects, m, res0, empty_covmodel_g(length(subjects)), joinpath(outdir, "PIPE_V2_M0_GOF.csv"))
    write_gof_g(subjects, m, res_fin, cm_fin, joinpath(outdir, "PIPE_V2_MFINAL_GOF.csv"))

    # FINAL stage: the residual error model, chosen from the SHAPE of the residuals and arbitrated
    # by BIC. Deliberately last — σ absorbs whatever the structure, the IIV and the covariates have
    # not explained, so fitting it earlier lets it soak up misspecification and hides it. Until now
    # s_add was never estimated at all (a literal 0.01 carried through and exported beside fitted
    # parameters) and s_prop came from a moment estimator that hit its own clamp bound on
    # theophylline.
    err_model, err_add, err_prop, err_trace = select_residual_error_g(subjects, m, res_fin, cm_fin)
    nrow(err_trace) > 0 && CSV.write(joinpath(outdir, "PIPE_V2_RESIDUAL_ERROR.csv"), err_trace)
    res_fin, sigma_refit_applied = refit_residual_error_final_g(
        subjects, m, res_fin, cm_fin; opts=opts, err_model=err_model,
        occ_pat=occ_pat, anchor_raw=copy(res_fin.raw_pop))
    err_model = res_fin.err_model; err_add = res_fin.s_add; err_prop = res_fin.s_prop
    dbic_fin = res0.bic_marginal - res_fin.bic_marginal
    final_label = use_appu ? "M_FINAL_GUIDED" : "M_FINAL_BLIND"
    sc_final = scorecard_g(subjects, m, res_fin, cm_fin; dbic=dbic_fin)
    sc_final["label"] = final_label
    for i in eachindex(scards)
        if scards[i]["label"] == final_label
            scards[i] = sc_final
        end
    end
    # Re-write the final exports after the sigma-family refit so parameters, GOF and summary share
    # one fitted likelihood. The earlier write is intentionally overwritten for compatibility.
    CSV.write(joinpath(outdir, "PIPE_V2_MFINAL_PARAMETERS.csv"), DataFrame(
        parameter=m.params, theta_pop=res_fin.theta_pop, omega_var=res_fin.omega,
        cv_pct=sqrt.(res_fin.omega).*100, rse_pct=res_fin.rse[1:np]))
    cm_fin.K > 0 && CSV.write(joinpath(outdir, "PIPE_V2_MFINAL_BETAS.csv"), DataFrame(
        effect=cm_fin.cov_names, beta=res_fin.betas,
        rse_beta_pct=[np+k<=length(res_fin.rse) ? res_fin.rse[np+k] : NaN for k in 1:cm_fin.K]))
    write_gof_g(subjects, m, res_fin, cm_fin, joinpath(outdir, "PIPE_V2_MFINAL_GOF.csv"))

    # ── B1 : recherche de covariables AUSSI sur le modèle parallèle XGBoost ────────
    # (le 2cmt_transit a KTR → permet ST→KTR, HT→CL pour pccp/Woillard, introuvables sur 1cmt)
    if parallel !== nothing
        pm, pres = parallel.m, parallel.res
        try
            # NN/prior-confirmed candidates on the parallel model + blind, domain-filtered.
            prescue = run_residual_rescue(subjects, rows, kept_ids, pm, pres, Tuple{String,String}[],
                                          cand_cols, outdir, "$(stem)_parallel";
                                          opts=opts, python_exe=python_exe,
                                          prior_pairs=collect(expand_cov_priors(pm.params)))
            _, pbl_sel = screen_blind_g(subjects, rows, kept_ids, pm, pres, cand_cols; opts=opts)
            ppool = unique(vcat(pbl_sel, prescue))
            pres_f, pcm_f, _, _, _, _, _ = forward_select_g(
                subjects, rows, kept_ids, pm, pres, ppool; opts=opts, label="parallel",
                priority=union(Set(prescue), expand_cov_priors(pm.params)), demote=cross_of(ppool),
                prior_confirmed=intersect(Set(prescue), expand_cov_priors(pm.params)))
            pnp = length(pm.params)
            pcm_f.K > 0 && CSV.write(joinpath(outdir, "PIPE_V2_PARALLEL_XGB_BETAS.csv"), DataFrame(
                effect=pcm_f.cov_names, beta=pres_f.betas,
                rse_beta_pct=[pnp+k<=length(pres_f.rse) ? pres_f.rse[pnp+k] : NaN for k in 1:pcm_f.K]))
            println("[parallel] covariables ($(pm.name)): ", join(pcm_f.cov_names, ", "))
        catch err
            @warn "parallel covariate search failed" err
        end
    end

    # ── B2 : stabilité bootstrap du/des modèle(s) final/aux ───────────────────────
    nboot = parse(Int, string(get(cli, "n_boot", "20")))
    stab = Dict{String,Any}("primary" => bootstrap_stability_g(
        subjects, m, res_fin, init_overrides; opts=opts, n_boot=nboot))
    parallel !== nothing && (stab["parallel"] = bootstrap_stability_g(
        subjects, parallel.m, parallel.res, init_overrides; opts=opts, n_boot=nboot))
    write_json2(joinpath(outdir, "PIPE_V2_BOOTSTRAP_STABILITY.json"), stab)
    println("[B2] stabilité bootstrap → primary conv=$(stab["primary"]["convergence_rate"])")

    cmp = [(label=sc["label"], n_effects=sc["n_effects"],
            bic=round(sc["bic_marginal"],digits=1),
            delta_bic_vs_m0=isfinite(sc["delta_bic_vs_m0"]) ? round(sc["delta_bic_vs_m0"],digits=1) : missing,
            max_rse_pct=isfinite(sc["max_rse_pct"]) ? round(sc["max_rse_pct"],digits=1) : missing,
            iwres_within2=isfinite(sc["iwres_frac_within_2"]) ? round(sc["iwres_frac_within_2"],digits=3) : missing,
            converged=sc["converged"]) for sc in scards]
    CSV.write(joinpath(outdir, "PIPE_V2_MODEL_COMPARISON.csv"), DataFrame(cmp))
    write_json2(joinpath(outdir, "PIPE_V2_SCORECARDS.json"), scards)

    # ── M4 : correction de flux ────────────────────────────────────────────────
    if haskey(cli, "use_flux")
        println("\n[M4] correction de flux (NN(t)/NN(C)/NN(C,t) → PySR)…")
        flux_res  = run_flux_m4(subjects, m, res_fin, cm_fin, dataset, outdir; python_exe=python_exe)
        println("[UDE] boucle de réinjection…")
        ude_opts  = default_saem_options(n_burnin=40, n_conv=60, seed=opts.seed)
        ude_m4_reinject(subjects, m, res_fin, flux_res, init_overrides, outdir; opts=ude_opts)
    end

    # ── Résumé (conserve les anciens champs pour compatibilité) ────────────────
    summary = Dict(
        "dataset"            => stem,
        "structural_model"   => m.name,
        "structural_basis"   => primary_basis,        # data_shape_xgboost | bic
        "bic_selected_model" => bic_pick,
        "param_estimability" => param_estimability,   # identified | weak_or_collapsed | not_converged
        # Identifiability read off the FIM — the criteria mode selection uses to reject a
        # degenerate basin BEFORE ranking by BIC (see _mode_acceptable). Reported so a reviewer can
        # apply the same check by hand: Woillard 2011 quotes a condition number of 962 for his.
        "residual_error"     => Dict(
            "model"          => String(err_model),      # prop | add | combined
            "s_add"          => err_add,
            "s_prop"         => err_prop,
            "sigma_npar"     => res_fin.sigma_npar,
            "refit_applied"  => sigma_refit_applied,
            "selected_by"    => "residual_shape_then_bic",
            "s_add_estimated" => err_model !== :prop,   # false ⇒ structurally absent, not fitted
        ),
        "identifiability"    => Dict(
            "M0_fim_condition_number"     => res0.fim_cond,
            "M0_max_abs_param_corr"       => res0.max_abs_corr,
            "MFINAL_fim_condition_number" => res_fin.fim_cond,
            "MFINAL_max_abs_param_corr"   => res_fin.max_abs_corr,
        ),
        "models_tested"      => collect(models),
        "xgb_ranking"        => xgb_ranking,
        "F_bounded_0_1"      => get_F(m, res_fin),
        "M0_bic"             => bic_m0,
        "M0_theta_pop"       => Dict(m.params[i]=>res0.theta_pop[i] for i in 1:np),
        "M_FINAL_effects"    => cm_fin.cov_names,
        "M_FINAL_betas"      => Dict(cm_fin.cov_names[k]=>res_fin.betas[k] for k in 1:cm_fin.K),
        "M_FINAL_theta_pop"  => Dict(m.params[i]=>res_fin.theta_pop[i] for i in 1:np),
        # Variability + residual error + parameter precision (for RSE tables / diagnostics).
        "M_FINAL_omega_var"  => Dict(m.params[i]=>res_fin.omega[i] for i in 1:np),
        "M_FINAL_iiv_cv_pct" => Dict(m.params[i]=>100*sqrt(max(res_fin.omega[i],0.0)) for i in 1:np),
        "M_FINAL_iov_cv_pct" => isempty(res_fin.omega_k) ? nothing :
                                Dict(m.params[i]=>100*sqrt(max(res_fin.omega_k[i],0.0)) for i in 1:min(np,length(res_fin.omega_k))),
        "M_FINAL_theta_rse_pct" => Dict(m.params[i]=>(i<=length(res_fin.rse) ? res_fin.rse[i] : NaN) for i in 1:np),
        "M_FINAL_sigma"      => Dict("model"=>String(res_fin.err_model), "s_add"=>res_fin.s_add,
                                      "s_prop"=>res_fin.s_prop, "sigma_npar"=>res_fin.sigma_npar),
        "M_FINAL_delta_bic_vs_m0" => dbic_fin,
        "note" => "v2: empirical candidates for Pillar C — clinical_use=false, research_poc_only=true.",
    )
    write_json2(joinpath(outdir, "PIPE_V2_SUMMARY.json"), summary)

    # ── Manifest Pilier C ──────────────────────────────────────────────────────
    println("\n[manifest] export PIPE_V2_B_MODEL_MANIFEST.json…")
    manifest_bridge = _bridge("manifest_export.py")
    cov_dict_path = String(get(cli, "covariate_dictionary", ""))
    if isempty(cov_dict_path)
        default_dict = normpath(joinpath(REPO, "artifacts", "pillar_c", "input", "COVARIATE_DICTIONARY.json"))
        isfile(default_dict) && (cov_dict_path = default_dict)
    end
    try
        margs = [python_exe, manifest_bridge, "--outdir", outdir, "--dataset_id", stem]
        !isempty(cov_dict_path) && append!(margs, ["--covariate_dictionary", cov_dict_path])
        run(`$margs`)
    catch err
        @warn "Manifest export échoué (pipeline complet, sortie manifest manquante)" err
    end

    final_str = join(cm_fin.cov_names, ", ")
    println("\n[v2] terminé → $outdir")
    println("  structure : $(m.name)  F=$(round(get_F(m,res_fin),digits=3))")
    println("  M_B_GUIDED_BEST / M_B_BLIND_BEST : [$final_str]  ΔBIC=$(round(dbic_fin,digits=1))")
end
