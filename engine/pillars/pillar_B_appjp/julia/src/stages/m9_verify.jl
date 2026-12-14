# ─────────────────────────────────────────────────────────────────────────────
# M9 — vérification totale du modèle final.
#
# M9 ne ré-estime rien : elle qualifie le modèle courant et rend explicites les
# manques qui empêchent une comparaison propre avec Monolix/nlmixr2/Pumas. Le
# pipeline peut donc produire un état de recherche exploitable, mais ne laisse
# plus passer silencieusement un modèle sans RSE, CWRES, VPC ou contrat XGBoost.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

const M9_SCHEMA_PATH = normpath(joinpath(PB_ROOT, "..", "..", "engines",
                                         "saem_ude_julia", "xgb_features_schema.json"))

const M9_FALLBACK_REQUIRED_XGB = [
    "objective", "logLik", "AIC", "BIC", "fit_converged", "fit_valid_for_bic",
    "rse_available", "rse_max_pct", "rse_median_pct",
    "cwres_available", "cwres_mean", "cwres_sd", "cwres_abs_mean",
    "iwres_frac_within_2", "eta_shrinkage_available",
    "omega_matrix_pd", "omega_matrix_min_eigen", "omega_cv_max_pct",
    "sigma_available", "sigma_add", "sigma_prop",
    "covariance_usable", "fim_condition_number",
    "vpc_coverage_90", "pcvpc_coverage_90",
    "has_steady_state", "n_steady_state_events", "n_steady_state_with_ii",
    "n_lag_time_events", "n_dvid", "n_censored",
]

_m9_num(x) = x isa Number ? Float64(x) : NaN
_m9_num(d::Dict{String,Any}, k::AbstractString, default=NaN) =
    haskey(d, String(k)) ? _m9_num(d[String(k)]) : default

"""Les clés que M9 POSSÈDE dans `ModelState.verification`, déclarées une seule fois.

Elles sont remplacées EN BLOC d'une passe de M9 à la suivante ; tout le reste du bloc — ce que M2 et
M3 y ont écrit, dont `m2_chemin` et `m3_priors` — est CONSERVÉ. Une clé construite par M9 et absente
de cette liste fait lever `run_m9` : la déclaration n'est pas documentaire, elle est la règle."""
const CLES_M9 = Set([
    "schema_version", "stage", "status", "reference_ready",
    "n_pass", "n_warn", "n_fail", "checks", "xgboost", "comparability_key",
])

function _m9_bool_feature(d::Dict{String,Any}, k::AbstractString)::Bool
    haskey(d, String(k)) || return false
    v = d[String(k)]
    v isa Bool && return v
    v isa Number && return Float64(v) != 0.0
    v isa AbstractString && return lowercase(strip(String(v))) in ("1", "true", "yes", "y", "ok")
    return false
end

function _m9_required_xgb_features()::Vector{String}
    isfile(M9_SCHEMA_PATH) || return copy(M9_FALLBACK_REQUIRED_XGB)
    payload = JSON3.read(read(M9_SCHEMA_PATH, String))
    arr = get(payload, :required_xgboost_features, String[])
    return String[String(x) for x in arr]
end

function _m9_push!(rows, gate::AbstractString, status::AbstractString,
                   value, threshold, message::AbstractString)
    push!(rows, (gate=String(gate), status=String(status),
                 value=string(value), threshold=string(threshold),
                 message=String(message)))
    return rows
end

function _m9_status(n_fail::Int, n_warn::Int)::String
    n_fail > 0 && return "fail"
    n_warn > 0 && return "warn"
    return "pass"
end

function _m9_check_finite!(rows, d::Dict{String,Any}, key::AbstractString;
                           required::Bool=true)
    value = _m9_num(d, key)
    if isfinite(value)
        _m9_push!(rows, key, "pass", value, "finite", "diagnostic numérique présent")
    elseif required
        _m9_push!(rows, key, "fail", get(d, String(key), "missing"), "finite",
                  "diagnostic obligatoire absent ou non fini")
    else
        _m9_push!(rows, key, "warn", get(d, String(key), "missing"), "finite",
                  "diagnostic non fini")
    end
end

"""M9 — qualifie le modèle courant.

`strict_xgboost=true` vérifie tout le schéma `xgb_features_schema.json` quand il est disponible.
`fail_on_error=true` transforme un statut M9 `fail` en exception CLI; par défaut l'état est écrit
avec ses avertissements pour permettre les runs exploratoires et les tests à très petit budget.
"""
function run_m9(s::ModelState; strict_xgboost::Bool=true,
                require_uncertainty::Bool=true,
                require_vpc::Bool=false,
                require_reference_ready::Bool=true,
                max_rse_pct::Float64=100.0,
                max_abs_cwres_mean::Float64=0.50,
                min_iwres_within2::Float64=0.70,
                max_fim_condition::Float64=1.0e10,
                fail_on_error::Bool=false,
                subjects=nothing, opts=nothing,
                engine::PKEngine=engine_from_name(s.engine),
                n_boot::Int=20)
    isempty(s.structure) && error("M9 : aucune structure — M2 doit avoir tourné")
    isempty(s.diagnostics) && error("M9 : aucun diagnostic — M5 doit avoir produit le fit final")

    # ── Stabilité bootstrap ───────────────────────────────────────────────────
    # M9 est la seule étape qui ne recevait pas les données ; sans elles, aucun rééchantillonnage
    # n'est possible et le manifeste exportait `bootstrap_stability = nothing`. Le Pilier C lisant
    # `parallel.convergence_rate >= 0.8` pour élever le modèle parallèle, ce `nothing` désactivait
    # l'invariant « le BIC n'est pas le seul critère » en silence.
    # Optionnel et TRACÉ : si l'appelant ne passe pas les données, on le dit au lieu de laisser
    # croire que la stabilité a été mesurée et jugée nulle.
    if n_boot > 0 && subjects !== nothing && opts !== nothing
        # Repartir du θ ESTIMÉ, comme le faisait le legacy (`res0.raw_pop`). Repartir des valeurs par
        # défaut rendrait chaque réajustement plus lent ET moins convergent, ce qui fausserait vers le
        # bas le `convergence_rate` que le Pilier C compare à 0,8 : on mesurerait la difficulté de
        # l'initialisation, pas la stabilité de la structure. `init_raw_for` tolère les overrides
        # partiels (`get(overrides, p, nat[p])`), donc ce dictionnaire sert aussi au modèle parallèle
        # — les paramètres de même nom héritent du point estimé, les autres gardent leur défaut.
        init_ov = Dict{String,Float64}()
        for (i, p) in enumerate(s.param_names)
            i <= length(s.theta) && isfinite(s.theta[i]) && (init_ov[p] = s.theta[i])
        end
        try
            s.bootstrap_stability = bootstrap_stability_models(
                engine, subjects, init_ov;
                opts=opts, primary=s.structure, parallel=s.structure_parallel,
                iiv_mask=isempty(s.iiv_mask) ? nothing : s.iiv_mask,
                residual_error=Symbol(s.residual_error), n_boot=n_boot)
        catch err
            push!(s.warnings, "M9 : stabilité bootstrap non calculée ($err) — le Pilier C ne pourra " *
                              "pas élever le modèle parallèle (seuil de convergence 0,8 manqué par absence de mesure)")
        end
    elseif n_boot > 0
        push!(s.warnings, "M9 : stabilité bootstrap NON mesurée (données ou options absentes à " *
                          "l'appel) — `bootstrap_stability` sera vide, donc le Pilier C ne pourra pas " *
                          "élever le modèle parallèle. Ce n'est PAS un verdict de stabilité nulle.")
    end

    rows = NamedTuple{(:gate, :status, :value, :threshold, :message),
                      Tuple{String,String,String,String,String}}[]
    d = s.diagnostics

    # Contrat minimal du fit final.
    _m9_push!(rows, "model_state", s.n_subjects > 0 && s.n_obs > 0 ? "pass" : "fail",
              "$(s.n_subjects)/$(s.n_obs)", "n_subjects>0,n_obs>0",
              "taille du jeu dans l'état")
    _m9_push!(rows, "parameter_vector",
              length(s.param_names) == length(s.theta) && all(isfinite, s.theta) ? "pass" : "fail",
              "params=$(length(s.param_names)), theta=$(length(s.theta))", "same length, finite",
              "vecteur theta final cohérent")
    _m9_check_finite!(rows, d, "objective")
    _m9_check_finite!(rows, d, "BIC")
    _m9_check_finite!(rows, d, "AIC")
    _m9_push!(rows, "fit_converged", s.converged ? "pass" : "fail",
              s.converged, "true", "critère de convergence du moteur")

    # Incertitude et stabilité numérique.
    rse_available = _m9_bool_feature(d, "rse_available") || !isempty(s.rse_pct)
    rse_vals = [x for x in s.rse_pct if isfinite(x)]
    rse_max = isempty(rse_vals) ? _m9_num(d, "rse_max_pct") : maximum(rse_vals)
    if rse_available && isfinite(rse_max)
        _m9_push!(rows, "rse", rse_max <= max_rse_pct ? "pass" : "warn",
                  rse_max, "<=$(max_rse_pct)%",
                  "RSE max theta/beta disponible pour qualification")
    elseif require_uncertainty
        _m9_push!(rows, "rse", "fail", rse_available, "available",
                  "RSE absents : modèle non comparable au niveau Monolix/nlmixr2")
    else
        _m9_push!(rows, "rse", "warn", rse_available, "available",
                  "RSE non requis pour ce run exploratoire")
    end
    cov_usable = _m9_bool_feature(d, "covariance_usable")
    _m9_push!(rows, "covariance_usable",
              cov_usable || !require_uncertainty ? (cov_usable ? "pass" : "warn") : "fail",
              cov_usable, "true", "covariance post-fit exploitable")
    fim = _m9_num(d, "fim_condition_number", _m9_num(d, "fim_cond"))
    if isfinite(fim)
        _m9_push!(rows, "fim_condition", fim <= max_fim_condition ? "pass" : "warn",
                  fim, "<=$(max_fim_condition)", "conditionnement de la matrice d'information")
    else
        _m9_push!(rows, "fim_condition", require_uncertainty ? "fail" : "warn",
                  "missing", "finite", "conditionnement FIM absent")
    end

    # Diagnostics résiduels, indispensables aux GOF et aux facteurs XGBoost.
    cwres_available = _m9_bool_feature(d, "cwres_available") ||
                      isfinite(_m9_num(d, "cwres_sd"))
    cwres_mean = _m9_num(d, "cwres_mean")
    iwres_within2 = _m9_num(d, "iwres_frac_within_2")
    _m9_push!(rows, "cwres_available", cwres_available ? "pass" : "fail",
              cwres_available, "true", "CWRES présents dans le contrat final")
    if isfinite(cwres_mean)
        _m9_push!(rows, "cwres_mean",
                  abs(cwres_mean) <= max_abs_cwres_mean ? "pass" : "warn",
                  cwres_mean, "abs <= $(max_abs_cwres_mean)",
                  "biais moyen des CWRES")
    else
        _m9_push!(rows, "cwres_mean", "fail", "missing", "finite",
                  "moyenne CWRES absente")
    end
    if isfinite(iwres_within2)
        _m9_push!(rows, "iwres_within2",
                  iwres_within2 >= min_iwres_within2 ? "pass" : "warn",
                  iwres_within2, ">=$(min_iwres_within2)",
                  "fraction des IWRES dans [-2,2]")
    else
        _m9_push!(rows, "iwres_within2", "warn", "missing", "finite",
                  "IWRES non disponible")
    end

    # VPC/pcVPC : requis pour le grade référence, optionnel sur smokes rapides.
    vpc = _m9_num(d, "vpc_coverage_90", _m9_num(d, "vpc_coverage"))
    pcvpc = _m9_num(d, "pcvpc_coverage_90", _m9_num(d, "pcvpc_coverage"))
    for (gate, value) in (("vpc_coverage_90", vpc), ("pcvpc_coverage_90", pcvpc))
        if isfinite(value)
            _m9_push!(rows, gate, "pass", value, "finite", "diagnostic simulationnel disponible")
        else
            _m9_push!(rows, gate, require_vpc ? "fail" : "warn", "missing", "finite",
                      "diagnostic simulationnel non calculé sur ce run")
        end
    end

    # Entrées de type référence : présence et traçabilité dans les features.
    for key in ("has_steady_state", "n_steady_state_events", "n_steady_state_with_ii",
                "n_infusion_events", "n_lagged_dose_events", "n_lag_time_events",
                "n_dvid", "has_multiple_dvid", "n_censored", "n_reset_events")
        _m9_check_finite!(rows, d, key; required=false)
    end

    # Contrat XGBoost complet : les colonnes peuvent être non finies, mais elles doivent exister.
    required_xgb = strict_xgboost ? _m9_required_xgb_features() : copy(M9_FALLBACK_REQUIRED_XGB)
    missing_xgb = [k for k in required_xgb if !haskey(d, k)]
    _m9_push!(rows, "xgboost_schema", isempty(missing_xgb) ? "pass" : "fail",
              "missing=$(length(missing_xgb))/$(length(required_xgb))",
              "0 missing",
              isempty(missing_xgb) ? "toutes les features attendues sont présentes" :
              "features manquantes : $(join(missing_xgb[1:min(end, 12)], ", "))")

    n_fail = count(r -> r.status == "fail", rows)
    n_warn = count(r -> r.status == "warn", rows)
    n_pass = count(r -> r.status == "pass", rows)
    status = _m9_status(n_fail, n_warn)
    reference_ready = status == "pass"
    if require_reference_ready && !reference_ready
        msg = "M9 : vérification $(status) ($(n_fail) échec(s), $(n_warn) avertissement(s)) — " *
              "ne pas présenter ce run comme référence Monolix/nlmixr2/Pumas."
        msg in s.warnings || push!(s.warnings, msg)
    end

    verification = Dict{String,Any}(
        "schema_version" => "pillar_b_m9_verification_v0.1",
        "stage" => "M9",
        "status" => status,
        "reference_ready" => reference_ready,
        "n_pass" => n_pass,
        "n_warn" => n_warn,
        "n_fail" => n_fail,
        "checks" => [Dict{String,Any}("gate" => r.gate, "status" => r.status,
                                      "value" => r.value, "threshold" => r.threshold,
                                      "message" => r.message) for r in rows],
        "xgboost" => Dict{String,Any}(
            "strict" => strict_xgboost,
            "schema_path" => M9_SCHEMA_PATH,
            "required_count" => length(required_xgb),
            "missing_count" => length(missing_xgb),
            "missing" => missing_xgb,
        ),
        "comparability_key" => Dict{String,Any}(
            "dataset_fingerprint" => s.dataset_fingerprint,
            "n_subjects" => s.n_subjects,
            "n_obs" => s.n_obs,
            "iov" => s.iov,
            "n_burnin" => s.n_burnin,
            "n_conv" => s.n_conv,
            "engine" => s.engine,
        ),
    )
    # ── L'AFFECTATION DÉTRUISAIT CE QUE M2 ET M3 AVAIENT ÉCRIT, SUR CHAQUE RUN COMPLET ──────────
    # ⚠️ MESURÉ le 2026-10-26 par le test de bout en bout (job 1701136) : `s.verification =
    # verification` est une AFFECTATION. Après M3, le bloc portait
    # `['m2_budget_par_candidat_s', 'm2_chemin', 'm3_priors', 'm3_selection']` ; après M9, les dix
    # clés de M9 et plus rien d'autre. Le manifeste exportait donc
    # `covariate_prior_source = null` (m10_export.jl:490 lit `verification["m3_priors"]`) ALORS QUE
    # M3 imprime « le manifeste le nomme (`covariate_prior_source.prior_origin = default`) » :
    # le champ existait, le code qui l'écrit existait, le code qui le lit existait, et la valeur
    # était nulle. Le pont Python de reconstruction lit la même clé, donc les DEUX producteurs de
    # manifeste étaient touchés. Le plus coûteux était `m2_chemin` — le CHEMIN de la boucle
    # séquentielle, ce qui distingue la méthode du minimum de BIC sur les seize —, exigé par le
    # protocole pour chaque résultat de l'article et détruit avant l'export.
    #
    # ⚠️ ET UN `merge!` SEUL AURAIT ÉTÉ FAUX. M9 tourne en DEUX PASSES : une clé que la passe 1
    # écrit et que la passe 2 n'écrit plus doit DISPARAÎTRE, pas survivre par la fusion. On
    # remplace donc l'espace de noms de M9 EN BLOC — en retirant d'abord ses clés déclarées — et on
    # conserve celui des autres étages. `CLES_M9` est la déclaration UNIQUE de ce que M9 possède, et
    # la garde ci-dessous refuse qu'une clé construite ici lui échappe : sans elle, une clé ajoutée
    # demain à ce bloc ne serait plus remplacée mais fusionnée, et le défaut reviendrait à l'envers.
    _inconnues = setdiff(keys(verification), CLES_M9)
    isempty(_inconnues) || error(
        "M9 : clé(s) $(sort(collect(_inconnues))) construite(s) ici et ABSENTE(S) de `CLES_M9`. " *
        "Sans déclaration, elles ne seraient pas remplacées d'une passe à l'autre mais fusionnées, " *
        "et une clé de la passe 1 survivrait à une passe 2 qui ne l'écrit plus.")
    for _k in CLES_M9
        delete!(s.verification, _k)
    end
    merge!(s.verification, verification)

    CSV.write(joinpath(s.outdir, "M9_verification.csv"), DataFrame(rows))
    open(joinpath(s.outdir, "M9_verification.json"), "w") do io
        JSON3.pretty(io, verification)
        write(io, "\n")
    end
    record!(s, "M9", "vérification finale : $status", "gate";
            details=Dict{String,Any}("n_fail" => n_fail, "n_warn" => n_warn,
                                     "n_pass" => n_pass,
                                     "reference_ready" => reference_ready,
                                     "xgboost_missing" => length(missing_xgb)))
    save_state(s)
    fail_on_error && status == "fail" &&
        error("M9 : vérification en échec — voir $(joinpath(s.outdir, "M9_verification.json"))")
    return s
end
