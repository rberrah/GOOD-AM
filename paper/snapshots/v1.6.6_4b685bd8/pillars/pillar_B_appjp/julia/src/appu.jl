# ─────────────────────────────────────────────────────────────────────────────
# appu_bridge_v021.jl — AppPU-Q → AppJP atomic module bridge
#
# v0.21 rule: one AppPU module = one covariate on one parameter.
# Each module can be tested with:
#   (1) the fixed AppPU/NetPK-like beta value, if available;
#   (2) an estimated beta through SAEM, if the covariate exists.
# AppPU values remain proposal_only; they never force acceptance.
# ─────────────────────────────────────────────────────────────────────────────

using CSV, DataFrames, YAML

const APPU_V021_REQUIRED_TOP = [
    "schema_version", "export_id", "drug", "global_rules", "naming_conventions",
    "netpk_reference_values", "candidate_covariate_modules", "audit"
]

function load_appu_export_v021(path::String)::Dict
    isfile(path) || error("AppPU v0.21 export non trouvé : $path")
    d = YAML.load_file(path)
    return d
end

function _effect_refs(appu::Dict)::Dict
    nrv = get(appu, "netpk_reference_values", Dict())
    return get(nrv, "covariate_effect_references", Dict())
end

function _aliases(appu::Dict)::Dict
    return get(get(appu, "naming_conventions", Dict()), "covariate_aliases", Dict())
end

function _as_str_vec(x)
    x === nothing && return String[]
    if x isa AbstractVector
        return [string(v) for v in x]
    else
        return [string(x)]
    end
end

function validate_appu_export_v021(appu::Dict)
    errors = String[]
    warnings = String[]
    for k in APPU_V021_REQUIRED_TOP
        haskey(appu, k) || push!(errors, "missing_top_level_key:$k")
    end
    schema = string(get(appu, "schema_version", ""))
    schema == "appu_to_appjp.v0.21" || push!(errors, "schema_version_must_be_appu_to_appjp.v0.21")

    rules = get(appu, "global_rules", Dict())
    get(rules, "one_module_per_covariate_parameter_effect", false) == true ||
        push!(errors, "global_rules.one_module_per_covariate_parameter_effect must be true")
    get(rules, "proposal_only", false) == true || push!(warnings, "proposal_only_not_true")
    get(rules, "appu_can_force_acceptance", true) == false || push!(errors, "appu_can_force_acceptance must be false")
    get(rules, "appu_can_force_sign", true) == false || push!(errors, "appu_can_force_sign must be false")

    refs = _effect_refs(appu)
    mods = get(appu, "candidate_covariate_modules", Any[])
    isempty(mods) && push!(errors, "no_candidate_covariate_modules")
    seen = Set{String}()
    for (i,m) in enumerate(mods)
        mid = string(get(m, "module_id", ""))
        isempty(mid) && push!(errors, "module_$i missing module_id")
        mid in seen && push!(errors, "duplicate_module_id:$mid")
        push!(seen, mid)
        string(get(m, "module_type", "")) == "atomic_covariate_effect" ||
            push!(errors, "$mid module_type must be atomic_covariate_effect")
        haskey(m, "target_parameter") || push!(errors, "$mid missing target_parameter")
        haskey(m, "covariate") || push!(errors, "$mid missing covariate")
        # Explicitly reject v0.20 block-style modules.
        haskey(m, "target_parameters") && push!(errors, "$mid uses block field target_parameters; v0.21 requires singular target_parameter")
        haskey(m, "covariates") && push!(errors, "$mid uses block field covariates; v0.21 requires singular covariate")
        qref = string(get(m, "quantitative_reference", ""))
        if !isempty(qref) && !haskey(refs, qref)
            push!(errors, "$mid quantitative_reference not found: $qref")
        end
    end

    audit = get(appu, "audit", Dict())
    ct = string(get(audit, "contract_type", ""))
    occursin("proposal_only", ct) || push!(warnings, "audit.contract_type should contain proposal_only")

    return (
        is_valid = isempty(errors),
        errors = errors,
        warnings = warnings,
        n_modules = length(mods),
        n_quantitative_references = length(refs),
    )
end

function validate_appu_export_v021(path::String)
    return validate_appu_export_v021(load_appu_export_v021(path))
end

function _find_column_v021(canonical::String, aliases::Dict, dataset_cols::Vector{String})
    for col in dataset_cols
        uppercase(col) == uppercase(canonical) && return col, "matched_exact", canonical
    end
    alias_list = String[]
    for (k, v) in aliases
        if uppercase(string(k)) == uppercase(canonical)
            alias_list = [string(a) for a in v]
            break
        end
    end
    for al in alias_list
        for col in dataset_cols
            uppercase(col) == uppercase(al) && return col, "matched_alias", join(alias_list, ";")
        end
    end
    return "", "not_found", join(alias_list, ";")
end

function _ref_seed(appu::Dict, qref::String)
    refs = _effect_refs(appu)
    !haskey(refs, qref) && return missing
    v = get(refs[qref], "netpk_like_beta_seed", missing)
    return v === nothing ? missing : v
end

function _ref_fold(appu::Dict, qref::String)
    refs = _effect_refs(appu)
    !haskey(refs, qref) && return missing
    v = get(refs[qref], "fold_change_seed", missing)
    return v === nothing ? missing : v
end

function resolve_appu_covariates_v021(appu::Dict, dataset_cols::Vector{String}, dataset_stem::String, outdir::String)::DataFrame
    mods = get(appu, "candidate_covariate_modules", Any[])
    aliases = _aliases(appu)
    rows = NamedTuple[]
    for m in mods
        mid = string(m["module_id"])
        cov = string(m["covariate"])
        par = string(m["target_parameter"])
        qref = string(get(m, "quantitative_reference", ""))
        matched, status, aliases_checked = _find_column_v021(cov, aliases, dataset_cols)
        push!(rows, (
            dataset = dataset_stem,
            module_id = mid,
            covariate = cov,
            target_parameter = par,
            matched_column = matched,
            status = status,
            aliases_checked = aliases_checked,
            expected_direction = string(get(m, "expected_direction", "any")),
            quantitative_reference = qref,
            netpk_like_beta_seed = _ref_seed(appu, qref),
            evidence_level = string(get(m, "evidence_level", "UNKNOWN")),
            priority = Int(get(m, "priority", 999)),
        ))
    end
    df = DataFrame(rows)
    isdir(outdir) || mkpath(outdir)
    CSV.write(joinpath(outdir, "SAEM_V021_APPU_COVARIATE_MAPPING.csv"), df)
    return df
end

function build_appu_module_candidates_v021(appu::Dict, mapping_df::DataFrame, model_params::Vector{String}, dataset_stem::String, outdir::String)
    rows = NamedTuple[]
    candidates = NamedTuple[]
    mods_by_id = Dict(string(m["module_id"]) => m for m in get(appu, "candidate_covariate_modules", Any[]))
    param_set = Set(model_params)

    for r in eachrow(mapping_df)
        mid = string(r.module_id)
        m = mods_by_id[mid]
        cov = string(r.covariate)
        par = string(r.target_parameter)
        matched = string(r.matched_column)
        qref = string(r.quantitative_reference)
        seed = r.netpk_like_beta_seed
        has_seed = !(ismissing(seed) || seed === nothing || string(seed) == "")
        status = if !(par in param_set)
            "not_testable_missing_parameter"
        elseif string(r.status) == "not_found" || isempty(matched)
            "not_testable_missing_covariate"
        else
            "testable_atomic_effect"
        end
        fixed_requested = get(m, "test_fixed_value", false) == true
        estimated_requested = get(m, "test_estimated_beta", true) == true
        fixed_testable = status == "testable_atomic_effect" && fixed_requested && has_seed
        estimated_testable = status == "testable_atomic_effect" && estimated_requested

        push!(rows, (
            dataset = dataset_stem,
            module_id = mid,
            candidate_id_fixed = "$(dataset_stem)__$(mid)__FIXED_APPU_VALUE",
            candidate_id_estimated = "$(dataset_stem)__$(mid)__ESTIMATED_SAEM",
            target_parameter = par,
            canonical_covariate = cov,
            matched_column = matched,
            candidate_effect = isempty(matched) ? "" : "$(matched)->$(par)",
            allowed_form = string(get(m, "allowed_form", "log_linear")),
            quantitative_reference = qref,
            netpk_like_beta_seed = seed,
            netpk_like_fold_change_seed = _ref_fold(appu, qref),
            expected_direction = string(get(m, "expected_direction", "any")),
            evidence_level = string(get(m, "evidence_level", "UNKNOWN")),
            priority = Int(get(m, "priority", 999)),
            test_fixed_value = fixed_testable,
            test_estimated_beta = estimated_testable,
            status = status,
        ))
        if status == "testable_atomic_effect"
            push!(candidates, (
                module_id = mid,
                covariate = matched,
                canonical_covariate = cov,
                parameter = par,
                effect = (matched, par),
                quantitative_reference = qref,
                beta_seed = has_seed ? Float64(seed) : NaN,
                fold_change_seed = _ref_fold(appu, qref),
                expected_direction = string(get(m, "expected_direction", "any")),
                evidence_level = string(get(m, "evidence_level", "UNKNOWN")),
                priority = Int(get(m, "priority", 999)),
                test_fixed_value = fixed_testable,
                test_estimated_beta = estimated_testable,
            ))
        end
    end
    df = DataFrame(rows)
    isdir(outdir) || mkpath(outdir)
    CSV.write(joinpath(outdir, "SAEM_V021_APPU_ATOMIC_CANDIDATES.csv"), df)
    # Backward-compatible alias with explicit v021 content.
    CSV.write(joinpath(outdir, "SAEM_V021_APPU_MODULE_CANDIDATES.csv"), df)
    return df, candidates
end
