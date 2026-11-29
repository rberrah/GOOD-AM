include(joinpath(@__DIR__, "..", "src", "SaemUDE.jl"))

using .SaemUDE
using LinearAlgebra
using Random
using Test

function synthetic_oral_subjects(; n=16, seed=1)
    rng = MersenneTwister(seed)
    model = builtin_model("one_cmt_oral")
    subjects = SaemUDE.SubjectData[]
    times = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
    theta_pop = [1.2, 4.5, 55.0]
    omega = [0.03, 0.02, 0.02]
    for i in 1:n
        eta = sqrt.(omega) .* randn(rng, 3)
        theta = theta_pop .* exp.(eta)
        events = [SaemUDE.DoseEvent(0.0, 100.0, 1)]
        obs = SaemUDE.Observation[]
        tmp_subj = SaemUDE.SubjectData(string(i), events, [SaemUDE.Observation(t, 1.0, 2) for t in times])
        pred = predict_subject(model, theta, tmp_subj; dt_max=0.02)
        for (t, p) in zip(times, pred)
            y = max(p * (1 + 0.08 * randn(rng)), 1e-6)
            push!(obs, SaemUDE.Observation(t, y, 2))
        end
        push!(subjects, SaemUDE.SubjectData(string(i), events, obs))
    end
    return model, subjects
end

function synthetic_covariate_subjects(; n=10, seed=2)
    rng = MersenneTwister(seed)
    model = builtin_model("one_cmt_iv")
    subjects = SaemUDE.SubjectData[]
    times = [0.5, 1.0, 2.0, 4.0, 8.0]
    theta_pop = [2.0, 30.0]
    beta_cl = 0.45
    for i in 1:n
        wt = i <= div(n, 2) ? 60.0 + randn(rng) : 80.0 + randn(rng)
        z = (wt - 70.0) / 10.0
        theta = [theta_pop[1] * exp(beta_cl * z), theta_pop[2]]
        events = [SaemUDE.DoseEvent(0.0, 100.0, 1)]
        tmp_subj = SaemUDE.SubjectData(string(i), events,
                                       [SaemUDE.Observation(t, 1.0, 1) for t in times],
                                       Dict("WT" => wt))
        pred = predict_subject(model, theta, tmp_subj)
        obs = SaemUDE.Observation[]
        for (t, p) in zip(times, pred)
            push!(obs, SaemUDE.Observation(t, max(p * (1 + 0.02 * randn(rng)), 1e-6), 1))
        end
        push!(subjects, SaemUDE.SubjectData(string(i), events, obs, Dict("WT" => wt)))
    end
    return model, subjects, beta_cl
end

@testset "SAEM-UDE core" begin
    model, subjects = synthetic_oral_subjects()
    fit = fit_saem(model, subjects; options=SAEMOptions(n_burnin=20, n_em=40, mh_per_iter=4, seed=11, dt_max=0.05))
    @test fit.model_name == "one_cmt_oral"
    # VPC DIFFÉRÉE (levier (b), MetaPK, 2026-10-25) : différée puis recalculée par `vpc_apres_coup!`, elle
    # rend le MÊME ajustement, AU BIT, sur tous ses champs — diagnostics, traits et compteurs compris.
    let o_d = SAEMOptions(n_burnin=20, n_em=40, mh_per_iter=4, seed=11, dt_max=0.05, vpc_differee=true)
        f_d = fit_saem(model, subjects; options=o_d)
        @test f_d.diagnostics["vpc_summary"]["vpc_status"] == "differee"
        SaemUDE.vpc_apres_coup!(f_d, model, subjects; options=o_d)
        @test f_d.diagnostics["vpc_summary"]["vpc_status"] == fit.diagnostics["vpc_summary"]["vpc_status"]
        # Les horloges de LECTURE (`duree_*`, O, 2026-10-25) sont du temps de mur : elles diffèrent d'une
        # exécution à l'autre par nature. Tout le reste reste exigé AU BIT, et elles doivent EXISTER des deux côtés.
        sans_horloges(d) = Dict(k => v for (k, v) in d if !startswith(String(k), "duree_"))
        @test all(c === :diagnostics ? isequal(sans_horloges(f_d.diagnostics), sans_horloges(fit.diagnostics)) :
                  isequal(getfield(f_d, c), getfield(fit, c)) for c in fieldnames(SaemUDE.SAEMFit))
        @test all(haskey(f.diagnostics, k) for f in (fit, f_d)
                  for k in ("duree_saem_s", "duree_laplace_s", "duree_fim_s", "duree_vpc_s"))
        @test fit.diagnostics["duree_vpc_s"] isa Float64 && f_d.diagnostics["duree_vpc_s"] isa Float64
    end
    @test length(fit.theta_pop) == 3
    @test all(isfinite, fit.theta_pop)
    @test all(>(0), fit.theta_pop)
    @test isfinite(fit.bic)
    @test 0.0 < fit.acceptance < 1.0
    @test fit.omega_structure === :diagonal
    @test fit.omega_matrix ≈ Diagonal(fit.omega)
    @test fit.diagnostics["omega_npar"] == length(fit.param_names)
    @test fit.diagnostics["residual_error_npar"] == 2
    @test length(fit.se_theta) == length(fit.param_names)
    @test length(fit.rse_theta_pct) == length(fit.param_names)
    @test size(fit.covariance_theta) == (length(fit.param_names), length(fit.param_names))
    @test fit.diagnostics["covariance_status"] in ("ok", "projected_spd")
    @test all(isfinite, fit.se_theta)
    @test all(isfinite, fit.rse_theta_pct)
    @test all(>=(0.0), fit.se_theta)
    @test fit.omega_param_names == ["OMEGA_KA", "OMEGA_CL", "OMEGA_V"]
    @test length(fit.se_omega) == length(fit.omega_param_names)
    @test length(fit.rse_omega_pct) == length(fit.omega_param_names)
    @test fit.sigma_names == ["sigma_add", "sigma_prop"]
    @test length(fit.se_sigma) == 2
    @test length(fit.rse_sigma_pct) == 2
    @test all(isfinite, fit.se_omega)
    @test all(isfinite, fit.rse_omega_pct)
    @test all(isfinite, fit.se_sigma)
    @test all(isfinite, fit.rse_sigma_pct)
    @test fit.subject_ids == [s.id for s in subjects]
    @test length(fit.individual_estimates) == length(subjects)
    @test length(fit.residuals) == sum(length(s.observations) for s in subjects)
    @test haskey(fit.diagnostics, "eta_shrinkage")
    @test haskey(fit.diagnostics, "iwres_frac_within_2")
    mktempdir() do dir
        path = joinpath(dir, "fit.json")
        payload = write_fit_json(path, fit)
        txt = read(path, String)
        @test payload["covariance_status"] == fit.diagnostics["covariance_status"]
        @test payload["fit_converged"] == fit.converged
        @test payload["covariance_usable"] == (payload["covariance_status"] in ("ok", "projected_spd"))
        @test payload["covariance_converged"] == (payload["covariance_status"] == "ok")
        @test haskey(payload, "diagnostics_converged")
        @test haskey(payload, "fim_condition_number")
        @test haskey(payload, "xgboost_features")
        @test payload["xgboost_features"]["fit_converged"] == Int(fit.converged)
        @test payload["xgboost_features"]["covariance_usable"] == Int(payload["covariance_usable"])
        @test payload["xgboost_features"]["covariance_converged"] == Int(payload["covariance_converged"])
        @test haskey(payload["xgboost_features"], "fim_condition_number")
        @test haskey(payload["xgboost_features"], "fim_log10_condition")
        @test haskey(payload["xgboost_features"], "iwres_frac_within_2")
        @test haskey(payload["xgboost_features"], "cwres_pred_slope")
        @test haskey(payload, "eta_shrinkage")
        @test haskey(payload, "eta_shrinkage_pct")
        @test haskey(payload["eta_shrinkage"], "KA")
        @test haskey(payload["xgboost_features"], "eta_shrinkage_available")
        @test haskey(payload["xgboost_features"], "eta_shrinkage_median")
        @test haskey(payload["xgboost_features"], "eta_shrinkage_KA")
        @test haskey(payload["xgboost_features"], "eta_shrinkage_pct_KA")
        @test haskey(payload["xgboost_features"], "rse_KA")
        @test haskey(payload["xgboost_features"], "rse_OMEGA_KA")
        @test haskey(payload["xgboost_features"], "rse_sigma_add")
        @test haskey(payload["xgboost_features"], "omega_rse_max_pct")
        @test haskey(payload["xgboost_features"], "sigma_rse_max_pct")
        @test haskey(payload["xgboost_features"], "curve_Cmax")
        @test haskey(payload["xgboost_features"], "curve_elim_n_breaks")
        @test haskey(payload["xgboost_features"], "curve_rise_curvature")
        @test payload["xgboost_features"]["rse_median"] == payload["xgboost_features"]["rse_median_pct"]
        @test haskey(payload["xgboost_features"], "cwres_abs_median")
        @test haskey(payload["xgboost_features"], "omega_condition")
        @test haskey(payload["xgboost_features"], "sigma")
        @test haskey(payload["xgboost_features"], "vpc_coverage")
        @test haskey(payload["xgboost_features"], "vpc_coverage_90")
        @test haskey(payload["xgboost_features"], "vpc_coverage_50")
        @test haskey(payload["xgboost_features"], "vpc_median_abs_error")
        @test haskey(payload["xgboost_features"], "vpc_n_bins")
        @test haskey(payload["xgboost_features"], "vpc_bin_coverage_90_rmse")
        @test haskey(payload["xgboost_features"], "vpc_dvid_n_groups")
        @test haskey(payload["xgboost_features"], "vpc_occasion_n_groups")
        @test haskey(payload["xgboost_features"], "pcvpc_coverage")
        @test haskey(payload["xgboost_features"], "pcvpc_coverage_90")
        @test haskey(payload["xgboost_features"], "pcvpc_coverage_50")
        @test haskey(payload["xgboost_features"], "pcvpc_median_abs_error")
        @test haskey(payload["xgboost_features"], "pcvpc_n_bins")
        @test haskey(payload["xgboost_features"], "pcvpc_bin_coverage_90_rmse")
        @test haskey(payload["xgboost_features"], "pcvpc_dvid_n_groups")
        @test haskey(payload["xgboost_features"], "pcvpc_occasion_n_groups")
        @test haskey(payload["xgboost_features"], "n_time_covariates")
        @test haskey(payload["xgboost_features"], "has_time_varying_covariates")
        @test haskey(payload["xgboost_features"], "parameter_recovery_error")
        @test haskey(payload["xgboost_features"], "delta_bic_vs_best")
        expected_xgb_numeric = [
            "success", "objective", "logLik", "AIC", "BIC",
            "rse_available", "rse_median_pct", "rse_max_pct", "n_rse_gt50", "n_rse_gt100",
            "rse_median", "cwres_available", "cwres_mean", "cwres_sd", "cwres_abs_mean",
            "cwres_time_slope", "cwres_pred_slope", "iwres_frac_within_2",
            "eta_shrinkage_available", "n_eta_shrinkage_available",
            "eta_shrinkage_mean", "eta_shrinkage_median", "eta_shrinkage_min",
            "eta_shrinkage_max", "eta_shrinkage_abs_max",
            "eta_shrinkage_median_pct", "eta_shrinkage_max_pct",
            "n_eta_shrinkage_gt30", "n_eta_shrinkage_gt50",
            "frac_shrinkage_under_30", "frac_eta_shrinkage_under_30",
            "n_table_rows",
            "omega_available", "omega_size", "omega_diag_max", "omega_cv_median_pct",
            "omega_cv_max_pct", "n_omega_cv_gt100", "n_omega_cv_gt150", "n_omega_cv_gt200",
            "omega_matrix_pd", "omega_matrix_min_eigen", "omega_matrix_max_abs_corr",
            "omega_condition", "sigma_available", "sigma_size", "sigma_median", "sigma_max", "sigma",
            "covariance_available", "covariance_pd", "covariance_min_eigen",
            "covariance_max_abs_corr", "covariance_usable", "covariance_converged",
            "covariance_projected_spd", "covariance_not_computed", "covariance_failed",
            "covariance_param_count", "covariance_rank_proxy",
            "covariance_diag_min", "covariance_diag_max",
            "fim_condition_number", "fim_log10_condition", "fim_ill_conditioned",
            "se_available", "theta_se_available", "omega_se_available",
            "sigma_se_available", "fit_converged", "diagnostics_converged",
            "fit_valid_for_bic", "seed", "n_subjects",
            "n_observations", "n_dvid", "has_multiple_dvid",
            "n_dose_rows", "n_dose_events_per_subject",
            "n_infusion_events", "n_reset_events", "n_censored",
            "n_censored_left", "n_censored_right", "n_censored_interval",
            "has_steady_state", "n_steady_state_events", "n_steady_state_replace_events",
            "n_steady_state_additive_events", "n_steady_state_with_ii",
            "n_steady_state_infusion_events", "n_steady_state_modeled_rate_events",
            "n_steady_state_iterative_eligible", "n_steady_state_finite_backfill_only",
            "n_steady_state_unresolved", "ss_backfill_max",
            "has_lag_time", "has_lag_parameter", "n_lagged_dose_events",
            "n_lag_time_events", "n_lag_time_unresolved", "lag_time_max",
            "n_covariates_loaded", "n_occasion_covariates",
            "n_occasion_varying_covariates", "has_occasion_varying_covariates",
            "max_occasion_covariate_range", "n_time_covariates",
            "n_time_varying_covariates", "has_time_varying_covariates",
            "max_time_covariate_range",
            "parameter_jitter_sd", "residual_cv", "residual_additive", "subjects_per_dose",
            "population_iiv_sd", "include_iiv", "observation_jitter_sd_h", "vpc_coverage",
            "vpc_coverage_90", "vpc_coverage_50", "vpc_median_abs_error",
            "vpc_rmse_median", "vpc_low_miss_frac", "vpc_high_miss_frac",
            "vpc_iov_enabled", "vpc_nsim", "vpc_n_obs", "vpc_n_bins",
            "vpc_bin_min_n", "vpc_bin_max_n", "vpc_bin_coverage_90_min",
            "vpc_bin_coverage_90_max", "vpc_bin_coverage_90_rmse",
            "vpc_bin_coverage_50_min", "vpc_bin_coverage_50_max",
            "vpc_bin_coverage_50_rmse", "vpc_bin_low_miss_max_frac",
            "vpc_bin_high_miss_max_frac", "vpc_bin_median_abs_error_max",
            "vpc_dvid_n_groups", "vpc_dvid_min_n", "vpc_dvid_max_n",
            "vpc_dvid_coverage_90_min", "vpc_dvid_coverage_90_max",
            "vpc_dvid_coverage_90_rmse", "vpc_dvid_coverage_50_min",
            "vpc_dvid_coverage_50_max", "vpc_dvid_coverage_50_rmse",
            "vpc_dvid_low_miss_max_frac", "vpc_dvid_high_miss_max_frac",
            "vpc_dvid_median_abs_error_max", "vpc_occasion_n_groups",
            "vpc_occasion_min_n", "vpc_occasion_max_n",
            "vpc_occasion_coverage_90_min", "vpc_occasion_coverage_90_max",
            "vpc_occasion_coverage_90_rmse", "vpc_occasion_coverage_50_min",
            "vpc_occasion_coverage_50_max", "vpc_occasion_coverage_50_rmse",
            "vpc_occasion_low_miss_max_frac", "vpc_occasion_high_miss_max_frac",
            "vpc_occasion_median_abs_error_max",
            "pcvpc_coverage",
            "pcvpc_coverage_90", "pcvpc_coverage_50", "pcvpc_median_abs_error",
            "pcvpc_rmse_median", "pcvpc_low_miss_frac", "pcvpc_high_miss_frac",
            "pcvpc_iov_enabled", "pcvpc_nsim", "pcvpc_n_obs", "pcvpc_n_bins",
            "pcvpc_bin_min_n", "pcvpc_bin_max_n", "pcvpc_bin_coverage_90_min",
            "pcvpc_bin_coverage_90_max", "pcvpc_bin_coverage_90_rmse",
            "pcvpc_bin_coverage_50_min", "pcvpc_bin_coverage_50_max",
            "pcvpc_bin_coverage_50_rmse", "pcvpc_bin_low_miss_max_frac",
            "pcvpc_bin_high_miss_max_frac", "pcvpc_bin_median_abs_error_max",
            "pcvpc_dvid_n_groups", "pcvpc_dvid_min_n", "pcvpc_dvid_max_n",
            "pcvpc_dvid_coverage_90_min", "pcvpc_dvid_coverage_90_max",
            "pcvpc_dvid_coverage_90_rmse", "pcvpc_dvid_coverage_50_min",
            "pcvpc_dvid_coverage_50_max", "pcvpc_dvid_coverage_50_rmse",
            "pcvpc_dvid_low_miss_max_frac", "pcvpc_dvid_high_miss_max_frac",
            "pcvpc_dvid_median_abs_error_max", "pcvpc_occasion_n_groups",
            "pcvpc_occasion_min_n", "pcvpc_occasion_max_n",
            "pcvpc_occasion_coverage_90_min", "pcvpc_occasion_coverage_90_max",
            "pcvpc_occasion_coverage_90_rmse", "pcvpc_occasion_coverage_50_min",
            "pcvpc_occasion_coverage_50_max", "pcvpc_occasion_coverage_50_rmse",
            "pcvpc_occasion_low_miss_max_frac", "pcvpc_occasion_high_miss_max_frac",
            "pcvpc_occasion_median_abs_error_max",
            "pcvpc_ref_pred", "parameter_recovery_error",
            "delta_bic_vs_best", "cwres_abs_median",
            "n_obs_absorption", "n_obs_distribution", "n_obs_elimination",
            "cwres_absorption_mean", "cwres_absorption_sd", "cwres_absorption_abs_mean",
            "cwres_absorption_time_slope", "cwres_distribution_mean",
            "cwres_distribution_sd", "cwres_distribution_abs_mean",
            "cwres_distribution_time_slope", "cwres_elimination_mean",
            "cwres_elimination_sd", "cwres_elimination_abs_mean",
            "cwres_elimination_time_slope", "pred_error_absorption_mean",
            "pred_error_absorption_rmse", "pred_error_distribution_mean",
            "pred_error_distribution_rmse", "pred_error_elimination_mean",
            "pred_error_elimination_rmse", "early_vs_late_rmse_ratio",
            "absorption_vs_elimination_bias", "curve_Cmax", "curve_Tmax",
            "curve_AUC_trapz", "curve_Cmax_over_AUC", "curve_elim_n_segments",
            "curve_elim_n_breaks", "curve_terminal_slope", "curve_decline_slope_ratio",
            "curve_rise_curvature", "curve_frac_before_tmax", "curve_rise_slope",
            "design_absorption_informative_proxy", "design_sparse_proxy",
            "design_multidose_proxy", "design_single_dose_proxy",
            "n_obs_before_2h_proxy", "frac_obs_after_8h_proxy",
            "n_observations_log1p", "n_obs_per_dose_event_proxy",
            "residual_cv_x_sparse", "cwres_time_slope_x_sparse_design",
            "BIC_x_terminal_window", "omega_diag_max_x_absorption_poor",
        ]
        @test all(k -> haskey(payload["xgboost_features"], k), expected_xgb_numeric)
        @test haskey(payload, "rse_omega_pct")
        @test haskey(payload, "rse_sigma_pct")
        @test haskey(payload["rse_omega_pct"], "OMEGA_KA")
        @test haskey(payload["rse_sigma_pct"], "sigma_prop")
        @test haskey(payload, "residual_summary")
        @test haskey(payload["residual_summary"], "cwres_mean")
        @test haskey(payload, "curve_features")
        @test payload["curve_features"]["curve_Cmax"] > 0.0
        @test haskey(payload, "vpc_summary")
        @test payload["vpc_summary"]["vpc_nsim"] == 40
        @test payload["vpc_summary"]["vpc_n_obs"] == sum(!o.censored for s in subjects for o in s.observations)
        @test payload["vpc_summary"]["vpc_n_bins"] > 0
        @test payload["vpc_summary"]["vpc_bin_min_n"] > 0
        @test payload["vpc_summary"]["vpc_dvid_n_groups"] == 1
        @test payload["vpc_summary"]["vpc_occasion_n_groups"] == 1
        @test payload["xgboost_features"]["vpc_n_bins"] == payload["vpc_summary"]["vpc_n_bins"]
        @test 0.0 <= payload["vpc_summary"]["vpc_coverage_90"] <= 1.0
        @test payload["xgboost_features"]["vpc_coverage"] == payload["vpc_summary"]["vpc_coverage_90"]
        @test length(payload["vpc_diagnostics"]) == payload["vpc_summary"]["vpc_n_obs"]
        @test haskey(first(payload["vpc_diagnostics"]), "vpc_bin")
        @test haskey(payload, "pcvpc_summary")
        @test payload["pcvpc_summary"]["pcvpc_nsim"] == 40
        @test 0 < payload["pcvpc_summary"]["pcvpc_n_obs"] <= payload["vpc_summary"]["vpc_n_obs"]
        @test payload["pcvpc_summary"]["pcvpc_n_bins"] > 0
        @test payload["pcvpc_summary"]["pcvpc_bin_min_n"] > 0
        @test payload["pcvpc_summary"]["pcvpc_dvid_n_groups"] == 1
        @test payload["pcvpc_summary"]["pcvpc_occasion_n_groups"] == 1
        @test payload["xgboost_features"]["pcvpc_n_bins"] == payload["pcvpc_summary"]["pcvpc_n_bins"]
        @test 0.0 <= payload["pcvpc_summary"]["pcvpc_coverage_90"] <= 1.0
        @test isfinite(payload["pcvpc_summary"]["pcvpc_ref_pred"])
        @test payload["xgboost_features"]["pcvpc_coverage"] == payload["pcvpc_summary"]["pcvpc_coverage_90"]
        @test length(payload["pcvpc_diagnostics"]) == payload["pcvpc_summary"]["pcvpc_n_obs"]
        @test haskey(first(payload["pcvpc_diagnostics"]), "pcvpc_bin")
        @test length(payload["individual_estimates"]) == length(subjects)
        @test length(payload["residuals"]) == sum(length(s.observations) for s in subjects)
        @test length(payload["residual_diagnostics"]) > 0
        @test haskey(first(payload["residual_diagnostics"]), "cwres")
        @test haskey(first(payload["residual_diagnostics"]), "phase")
        @test haskey(first(payload["residuals"]), "censoring")
        @test haskey(first(payload["residuals"]), "uloq")
        @test occursin("\"rse_theta_pct\"", txt)
        @test occursin("\"rse_omega_pct\"", txt)
        @test occursin("\"rse_sigma_pct\"", txt)
        @test occursin("\"covariance_theta\"", txt)
        @test occursin("\"omega_matrix\"", txt)
        @test occursin("\"individual_estimates\"", txt)
        @test occursin("\"residuals\"", txt)
        @test occursin("\"xgboost_features\"", txt)
        @test occursin("\"residual_diagnostics\"", txt)
        @test occursin("\"curve_features\"", txt)
        @test occursin("\"vpc_summary\"", txt)
        @test occursin("\"pcvpc_summary\"", txt)
    end

    ude_model = builtin_model("one_cmt_oral"; ude=:linear_residual)
    @test "ALPHA_UDE" in ude_model.param_names
    @test "K_UDE" in ude_model.param_names
    ude_fit = fit_saem(ude_model, subjects[1:4];
                       options=SAEMOptions(n_burnin=4, n_em=6, mh_per_iter=2, seed=12, dt_max=0.2))
    @test length(ude_fit.theta_pop) == 5
    @test all(isfinite, ude_fit.theta_pop)

    custom = UDEFlux(:custom_linear_sink, ["K_UDE"]) do theta, names, _u, _t, _v, c
        k = theta[findfirst(==("K_UDE"), names)]
        return k * c
    end
    custom_model = builtin_model("one_cmt_iv"; ude=custom)
    @test custom_model.ude.kind == :custom_linear_sink
    custom_subj = SaemUDE.SubjectData(
        "custom",
        [SaemUDE.DoseEvent(0.0, 100.0, 1)],
        [SaemUDE.Observation(1.0, 1.0, 1), SaemUDE.Observation(2.0, 1.0, 1)],
    )
    no_ude_pred = predict_subject(builtin_model("one_cmt_iv"), [3.0, 30.0], custom_subj)
    custom_pred = predict_subject(custom_model, [3.0, 30.0, 1.0], custom_subj; dt_max=0.05)
    @test all(custom_pred .< no_ude_pred)

    two_iv = builtin_model("two_cmt_iv")
    @test two_iv.param_names == ["CL", "Q", "V", "VP"]
    two_iv_subj = SaemUDE.SubjectData(
        "two_iv",
        [SaemUDE.DoseEvent(0.0, 100.0, 1)],
        [SaemUDE.Observation(0.5, 0.0, 1; dvid=1),
         SaemUDE.Observation(0.5, 0.0, 2; dvid=2),
         SaemUDE.Observation(2.0, 0.0, 1; dvid=1),
         SaemUDE.Observation(2.0, 0.0, 2; dvid=2)],
    )
    two_iv_pred = predict_subject(two_iv, [1.0, 0.8, 10.0, 20.0], two_iv_subj;
                                  dt_max=0.002)
    @test two_iv_pred[1] > two_iv_pred[3]
    @test two_iv_pred[2] > 0.0
    @test two_iv_pred[4] > two_iv_pred[2]
    two_iv_obs = [SaemUDE.Observation(o.time, p, o.cmt; dvid=o.dvid)
                  for (o, p) in zip(two_iv_subj.observations, two_iv_pred)]
    two_iv_fit = fit_saem(two_iv, [SaemUDE.SubjectData("two_iv", two_iv_subj.events, two_iv_obs)];
                          init=Dict("CL" => 1.0, "Q" => 0.8, "V" => 10.0, "VP" => 20.0),
                          iiv_mask=[false, false, false, false],
                          options=SAEMOptions(n_burnin=1, n_em=1, mh_per_iter=1,
                                              seed=18, dt_max=0.02, compute_se=false,
                                              residual_error=:additive, vpc_nsim=8))
    @test two_iv_fit.model_name == "two_cmt_iv"
    @test haskey(two_iv_fit.diagnostics["xgboost_features"], "theta_Q")
    @test haskey(two_iv_fit.diagnostics["xgboost_features"], "theta_VP")
    @test two_iv_fit.diagnostics["n_dvid"] == 2

    two_iv_duration = builtin_model("two_cmt_iv_duration")
    @test two_iv_duration.param_names == ["CL", "Q", "V", "VP", "DUR"]
    two_iv_inf_subject = SaemUDE.SubjectData(
        "two_iv_infusion",
        [SaemUDE.DoseEvent(0.0, 100.0, 1; rate=50.0, duration=2.0)],
        [SaemUDE.Observation(1.0, 0.0, 1; dvid=1),
         SaemUDE.Observation(2.0, 0.0, 1; dvid=1),
         SaemUDE.Observation(4.0, 0.0, 1; dvid=1)],
    )
    two_iv_modeled_duration_subject = SaemUDE.SubjectData(
        "two_iv_modeled_duration",
        [SaemUDE.DoseEvent(0.0, 100.0, 1; rate=-2.0)],
        two_iv_inf_subject.observations,
    )
    # Ce test compare DEUX SPECIFICATIONS de la meme perfusion (debit fixe / duree modelisee) : elles
    # sont mathematiquement identiques, tout ecart est du bruit numerique. Depuis le passage au pas
    # ADAPTATIF, l accord n est plus garanti qu a la tolerance du solveur (1e-4 par defaut) et non
    # plus a 1e-8 : deux chemins peuvent choisir des pas legerement differents, surtout a t=2.0 qui
    # tombe exactement sur la fin de perfusion. On resserre donc la tolerance POUR CETTE COMPARAISON,
    # ce qui preserve la force de l assertion (1e-8) tout en testant ce qu elle vise vraiment --
    # l equivalence des specifications, pas le reglage par defaut du solveur.
    SaemUDE.set_ode_tolerances!(1e-12, 1e-15)
    two_iv_fixed_inf_pred = predict_subject(two_iv, [1.0, 0.8, 10.0, 20.0],
                                            two_iv_inf_subject; dt_max=0.002)
    two_iv_duration_pred = predict_subject(two_iv_duration,
                                           [1.0, 0.8, 10.0, 20.0, 2.0],
                                           two_iv_modeled_duration_subject;
                                           dt_max=0.002)
    @test two_iv_duration_pred ≈ two_iv_fixed_inf_pred rtol=1e-8
    SaemUDE.set_ode_tolerances!(1e-4, 1e-7)

    two_oral = builtin_model("two_cmt_oral")
    @test two_oral.param_names == ["KA", "CL", "Q", "V", "VP"]
    two_oral_subj = SaemUDE.SubjectData(
        "two_oral",
        [SaemUDE.DoseEvent(0.0, 100.0, 1)],
        [SaemUDE.Observation(0.5, 0.0, 2; dvid=1),
         SaemUDE.Observation(2.0, 0.0, 2; dvid=1)],
    )
    two_oral_pred = predict_subject(two_oral, [1.2, 1.0, 0.8, 10.0, 20.0],
                                    two_oral_subj; dt_max=0.002)
    @test all(isfinite, two_oral_pred)
    @test all(two_oral_pred .> 0.0)

    one_transit = builtin_model("one_cmt_oral_transit")
    @test one_transit.param_names == ["KTR", "CL", "V"]
    transit_times = [0.2, 0.8, 2.0, 6.0, 12.0]
    one_transit_subj = SaemUDE.SubjectData(
        "one_transit",
        [SaemUDE.DoseEvent(0.0, 100.0, 1)],
        [SaemUDE.Observation(t, 0.0, one_transit.obs_state; dvid=1)
         for t in transit_times],
    )
    one_transit_pred = predict_subject(one_transit, [1.2, 4.0, 50.0],
                                       one_transit_subj; dt_max=0.002)
    @test all(isfinite, one_transit_pred)
    @test all(one_transit_pred .> 0.0)
    @test argmax(one_transit_pred) > 1
    one_transit_obs = [SaemUDE.Observation(o.time, p, o.cmt; dvid=o.dvid)
                       for (o, p) in zip(one_transit_subj.observations, one_transit_pred)]
    one_transit_fit = fit_saem(one_transit,
                               [SaemUDE.SubjectData("one_transit",
                                                     one_transit_subj.events,
                                                     one_transit_obs)];
                               init=Dict("KTR" => 1.2, "CL" => 4.0, "V" => 50.0),
                               iiv_mask=[false, false, false],
                               options=SAEMOptions(n_burnin=1, n_em=1,
                                                   mh_per_iter=1, seed=19,
                                                   dt_max=0.05, compute_se=false,
                                                   residual_error=:additive))
    @test one_transit_fit.model_name == "one_cmt_oral_transit"
    @test haskey(one_transit_fit.diagnostics["xgboost_features"], "theta_KTR")

    two_transit = builtin_model("two_cmt_oral_transit")
    @test two_transit.param_names == ["KTR", "CL", "Q", "V", "VP"]
    two_transit_subj = SaemUDE.SubjectData(
        "two_transit",
        [SaemUDE.DoseEvent(0.0, 100.0, 1)],
        [SaemUDE.Observation(t, 0.0, two_transit.obs_state; dvid=1)
         for t in transit_times],
    )
    two_transit_pred = predict_subject(two_transit, [1.2, 4.0, 2.0, 50.0, 80.0],
                                       two_transit_subj; dt_max=0.002)
    @test all(isfinite, two_transit_pred)
    @test all(two_transit_pred .> 0.0)

    one_mm = builtin_model("one_cmt_oral_mm")
    @test one_mm.param_names == ["KA", "Vmax", "Km", "V"]
    one_lag_mm = builtin_model("one_cmt_oral_lag_mm")
    @test one_lag_mm.param_names == ["KA", "Vmax", "Km", "V", "TLAG"]
    one_mm_subj = SaemUDE.SubjectData(
        "one_mm",
        [SaemUDE.DoseEvent(0.0, 100.0, 1)],
        [SaemUDE.Observation(t, 0.0, one_mm.obs_state; dvid=1)
         for t in transit_times],
    )
    one_mm_theta = [1.2, 12.0, 0.4, 50.0]
    one_mm_pred = predict_subject(one_mm, one_mm_theta, one_mm_subj; dt_max=0.002)
    @test all(isfinite, one_mm_pred)
    @test all(one_mm_pred .> 0.0)
    one_lag_mm_pred = predict_subject(one_lag_mm, vcat(one_mm_theta, 0.4),
                                      one_mm_subj; dt_max=0.002)
    @test all(isfinite, one_lag_mm_pred)

    two_mm = builtin_model("two_cmt_oral_mm")
    @test two_mm.param_names == ["KA", "Vmax", "Km", "Q", "V", "VP"]
    two_lag_mm = builtin_model("two_cmt_oral_lag_mm")
    @test two_lag_mm.param_names == ["KA", "Vmax", "Km", "Q", "V", "VP", "TLAG"]
    two_mm_subj = SaemUDE.SubjectData(
        "two_mm",
        [SaemUDE.DoseEvent(0.0, 100.0, 1)],
        [SaemUDE.Observation(t, 0.0, two_mm.obs_state; dvid=1)
         for t in transit_times],
    )
    two_mm_pred = predict_subject(two_mm, [1.2, 12.0, 0.4, 2.0, 50.0, 80.0],
                                  two_mm_subj; dt_max=0.002)
    @test all(isfinite, two_mm_pred)
    @test all(two_mm_pred .> 0.0)

    one_zero_mm = builtin_model("one_cmt_iv_duration_mm")
    @test one_zero_mm.param_names == ["Vmax", "Km", "V", "DUR"]
    fixed_zero_mm_subj = SaemUDE.SubjectData(
        "zero_mm_fixed",
        [SaemUDE.DoseEvent(0.0, 100.0, 1; rate=50.0, duration=2.0)],
        [SaemUDE.Observation(t, 0.0, one_zero_mm.obs_state; dvid=1)
         for t in [1.0, 2.0, 4.0]],
    )
    modeled_zero_mm_subj = SaemUDE.SubjectData(
        "zero_mm_modeled",
        [SaemUDE.DoseEvent(0.0, 100.0, 1; rate=-2.0)],
        fixed_zero_mm_subj.observations,
    )
    zero_mm_theta = [12.0, 0.4, 50.0, 2.0]
    zero_mm_modeled_pred = predict_subject(one_zero_mm, zero_mm_theta,
                                           modeled_zero_mm_subj; dt_max=0.002)
    zero_mm_fixed_pred = predict_subject(one_zero_mm, zero_mm_theta,
                                         fixed_zero_mm_subj; dt_max=0.002)
    @test zero_mm_modeled_pred ≈ zero_mm_fixed_pred rtol=1e-8

    two_zero_mm = builtin_model("two_cmt_iv_duration_mm")
    @test two_zero_mm.param_names == ["Vmax", "Km", "Q", "V", "VP", "DUR"]
    one_transit_mm = builtin_model("one_cmt_oral_transit_mm")
    @test one_transit_mm.param_names == ["KTR", "Vmax", "Km", "V"]
    @test one_transit_mm.obs_state == 4
    two_transit_mm = builtin_model("two_cmt_oral_transit_mm")
    @test two_transit_mm.param_names == ["KTR", "Vmax", "Km", "Q", "V", "VP"]
    @test two_transit_mm.obs_state == 4
    one_transit_mm_subj = SaemUDE.SubjectData(
        "one_transit_mm",
        [SaemUDE.DoseEvent(0.0, 100.0, 1)],
        [SaemUDE.Observation(t, 0.0, one_transit_mm.obs_state; dvid=1)
         for t in transit_times],
    )
    one_transit_mm_pred = predict_subject(one_transit_mm, [1.2, 12.0, 0.4, 50.0],
                                          one_transit_mm_subj; dt_max=0.002)
    @test all(isfinite, one_transit_mm_pred)
    @test all(one_transit_mm_pred .> 0.0)

    one_mm_obs = [SaemUDE.Observation(o.time, p, o.cmt; dvid=o.dvid)
                  for (o, p) in zip(one_mm_subj.observations, one_mm_pred)]
    one_mm_fit = fit_saem(one_mm,
                          [SaemUDE.SubjectData("one_mm", one_mm_subj.events,
                                                one_mm_obs)];
                          init=Dict("KA" => 1.2, "Vmax" => 12.0,
                                    "Km" => 0.4, "V" => 50.0),
                          iiv_mask=[false, false, false, false],
                          options=SAEMOptions(n_burnin=1, n_em=1,
                                              mh_per_iter=1, seed=20,
                                              dt_max=0.05, compute_se=false,
                                              residual_error=:additive))
    @test one_mm_fit.model_name == "one_cmt_oral_mm"
    @test haskey(one_mm_fit.diagnostics["xgboost_features"], "theta_Vmax")

    reps = fit_saem_replicates(model, subjects[1:6]; seeds=[21, 22],
                               options=SAEMOptions(n_burnin=4, n_em=6, mh_per_iter=2, dt_max=0.2))
    @test length(reps.fits) == 2
    @test reps.best isa SAEMFit
    @test reps.diagnostics["n_replicates"] == 2
    @test haskey(reps.diagnostics["theta_rsd_pct"], "CL")

    cov_subjects = SaemUDE.SubjectData[]
    for (i, s) in enumerate(subjects[1:8])
        push!(cov_subjects, SaemUDE.SubjectData(
            s.id, s.events, s.observations,
            Dict("WT" => 55.0 + 4.0 * i),
        ))
    end
    cov_eff = [CovariateEffect("WT", "CL"; center=70.0, scale=10.0)]
    cov_fit = fit_saem(model, cov_subjects; covariate_effects=cov_eff,
                       options=SAEMOptions(n_burnin=6, n_em=8, mh_per_iter=2,
                                           seed=25, dt_max=0.1))
    @test cov_fit.beta_names == ["WT_on_CL"]
    @test length(cov_fit.betas) == 1
    @test length(cov_fit.se_beta) == 1
    @test length(cov_fit.rse_beta_pct) == 1
    @test size(cov_fit.covariance_fixed) == (length(model.param_names) + 1, length(model.param_names) + 1)
    @test cov_fit.diagnostics["n_covariate_effects"] == 1
    @test haskey(cov_fit.diagnostics["betas"], "WT_on_CL")

    full_fit = fit_saem(model, subjects[1:8];
                        options=SAEMOptions(n_burnin=8, n_em=12, mh_per_iter=3,
                                            seed=31, dt_max=0.08,
                                            omega_structure=:full,
                                            residual_error=:proportional))
    np = length(full_fit.param_names)
    @test full_fit.omega_structure === :full
    @test size(full_fit.omega_matrix) == (np, np)
    @test full_fit.omega == diag(full_fit.omega_matrix)
    @test isapprox(full_fit.omega_matrix, full_fit.omega_matrix'; atol=1e-10)
    @test minimum(eigvals(Symmetric(full_fit.omega_matrix))) > 0.0
    @test full_fit.diagnostics["omega_npar"] == div(np * (np + 1), 2)
    @test full_fit.diagnostics["residual_error_npar"] == 1
    @test full_fit.diagnostics["covariance_status"] in ("ok", "projected_spd")
    @test all(isfinite, full_fit.rse_theta_pct)
    @test length(full_fit.omega_param_names) == div(np * (np + 1), 2)
    @test "OMEGA_CL__KA" in full_fit.omega_param_names
    @test length(full_fit.rse_omega_pct) == div(np * (np + 1), 2)
    @test full_fit.sigma_names == ["sigma_prop"]
    @test length(full_fit.rse_sigma_pct) == 1
    @test full_fit.sigma_add == 0.0
    @test full_fit.sigma_prop > 0.0

    no_se = fit_saem(model, subjects[1:4];
                     options=SAEMOptions(n_burnin=3, n_em=4, mh_per_iter=2,
                                         seed=41, dt_max=0.2, compute_se=false))
    @test no_se.diagnostics["covariance_status"] == "not_computed"
    @test all(isnan, no_se.se_theta)
    @test all(isnan, no_se.se_omega)
    @test all(isnan, no_se.se_sigma)
    @test haskey(no_se.diagnostics["xgboost_features"], "max_rse_pct")

    masked_prior = SaemUDE._random_effect_logprior([0.1, -0.2, 0.0],
                                                   Diagonal([0.04, 0.09, 0.0]) |> Matrix,
                                                   [true, true, false])
    active_prior = SaemUDE._random_effect_logprior([0.1, -0.2],
                                                   Diagonal([0.04, 0.09]) |> Matrix,
                                                   [true, true])
    @test masked_prior ≈ active_prior

    masked_fit = fit_saem(model, subjects[1:5]; iiv_mask=[true, true, false],
                          options=SAEMOptions(n_burnin=3, n_em=4, mh_per_iter=2,
                                              seed=43, dt_max=0.2, compute_se=false))
    @test masked_fit.iiv_mask == [true, true, false]
    @test all(masked_fit.eta_map[:, 3] .== 0.0)
    @test masked_fit.omega[3] == 0.0
    @test all(masked_fit.omega_matrix[3, :] .== 0.0)
    @test all(masked_fit.omega_matrix[:, 3] .== 0.0)
    @test masked_fit.omega_param_names == ["OMEGA_KA", "OMEGA_CL"]
    @test masked_fit.diagnostics["omega_npar"] == 2
    @test masked_fit.diagnostics["n_iiv_active"] == 2
    @test masked_fit.diagnostics["bic_parameter_count"] == 7
    @test masked_fit.diagnostics["iiv_mask"]["V"] == false
    @test isnan(masked_fit.diagnostics["eta_shrinkage"]["V"])
    @test masked_fit.diagnostics["xgboost_features"]["omega_size"] == 2
    @test masked_fit.diagnostics["xgboost_features"]["n_iiv_active"] == 2
    @test masked_fit.diagnostics["xgboost_features"]["iiv_V"] == 0
    mktempdir() do dir
        payload = write_fit_json(joinpath(dir, "masked.json"), masked_fit)
        @test payload["iiv_mask"]["V"] == false
        @test payload["omega_var"]["V"] == 0.0
        @test payload["xgboost_features"]["omega_size"] == 2
    end

    masked_full = fit_saem(model, subjects[1:5]; iiv_mask=[true, true, false],
                           options=SAEMOptions(n_burnin=3, n_em=4, mh_per_iter=2,
                                               seed=44, dt_max=0.2, compute_se=false,
                                               omega_structure=:full,
                                               residual_error=:proportional))
    @test masked_full.omega_structure === :full
    @test masked_full.diagnostics["omega_npar"] == 3
    @test masked_full.diagnostics["bic_parameter_count"] == 7
    @test "OMEGA_CL__KA" in masked_full.omega_param_names
    @test !any(name -> occursin("V", name), masked_full.omega_param_names)
    @test all(masked_full.omega_matrix[3, :] .== 0.0)
    @test all(masked_full.omega_matrix[:, 3] .== 0.0)
    @test minimum(eigvals(Symmetric(masked_full.omega_matrix[1:2, 1:2]))) > 0.0
    @test_throws ErrorException fit_saem(model, subjects[1:2]; iiv_mask=[true, false],
                                         options=SAEMOptions(n_burnin=1, n_em=1,
                                                             compute_se=false))

    cov_model, cov_subjects, beta_cl = synthetic_covariate_subjects()
    cov_eff = [CovariateEffect("WT", "CL"; center=70.0, scale=10.0)]
    cov_eta0 = zeros(length(cov_subjects), length(cov_model.param_names))
    cov_raw = log.([2.0, 30.0])
    obj_no_cov = SaemUDE._objective(cov_subjects, cov_model, cov_raw, [0.0],
                                    cov_eff, [1], cov_eta0, zeros(length(cov_model.param_names)),
                                    0.0, 0.05, 0.05, :proportional)
    obj_true_cov = SaemUDE._objective(cov_subjects, cov_model, cov_raw, [beta_cl],
                                      cov_eff, [1], cov_eta0, zeros(length(cov_model.param_names)),
                                      0.0, 0.05, 0.05, :proportional)
    @test obj_true_cov < obj_no_cov
    cov_fit = fit_saem(cov_model, cov_subjects; covariate_effects=cov_eff,
                       init=Dict("CL" => 2.0, "V" => 30.0),
                       options=SAEMOptions(n_burnin=4, n_em=6, mh_per_iter=2,
                                           seed=61, dt_max=0.1, compute_se=false,
                                           residual_error=:proportional))
    @test cov_fit.beta_names == ["WT_on_CL"]
    @test length(cov_fit.betas) == 1
    @test cov_fit.diagnostics["n_covariate_effects"] == 1
    @test cov_fit.diagnostics["bic_parameter_count"] == 6
    @test all(isnan, cov_fit.se_beta)
    @test size(cov_fit.covariance_fixed) == (3, 3)

    tmp = mktempdir()
    payload = write_fit_json(joinpath(tmp, "fit.json"), full_fit)
    txt = read(joinpath(tmp, "fit.json"), String)
    @test payload["covariance_status"] == full_fit.diagnostics["covariance_status"]
    @test occursin("\"omega_matrix\"", txt)
    @test occursin("\"covariance_theta\"", txt)
    @test occursin("\"rse_theta_pct\"", txt)

    mktempdir() do dir
        path = joinpath(dir, "blq.csv")
        write(path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV,CENS,LLOQ",
            "1,0,1,100,.,1,1,0,0.05",
            "1,1,0,0,0,1,0,1,0.05",
            "1,2,0,0,0.12,1,0,0,0.05",
        ], "\n") * "\n")
        blq_subjects = load_nonmem_csv(path)
        @test length(blq_subjects) == 1
        @test blq_subjects[1].observations[1].censored
        @test blq_subjects[1].observations[1].censoring === :left
        @test blq_subjects[1].observations[1].loq == 0.05
        bql_path = joinpath(dir, "bql_alias.csv")
        write(bql_path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV,BQL,LLOQ",
            "1,0,1,100,.,1,1,0,0.05",
            "1,1,0,0,0,1,0,1,0.05",
        ], "\n") * "\n")
        bql_subjects = load_nonmem_csv(bql_path)
        @test bql_subjects[1].observations[1].censored
        @test bql_subjects[1].observations[1].censoring === :left
        blq_fit = fit_saem(builtin_model("one_cmt_iv"), blq_subjects;
                           options=SAEMOptions(n_burnin=2, n_em=3, mh_per_iter=2,
                                               seed=51, dt_max=0.2, compute_se=false,
                                               residual_error=:proportional))
        @test blq_fit.diagnostics["n_censored"] == 1
        @test blq_fit.diagnostics["n_censored_left"] == 1
        @test isfinite(blq_fit.objective)
    end

    mktempdir() do dir
        path = joinpath(dir, "censoring.csv")
        write(path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV,CENS,LLOQ,ULOQ",
            "1,0,1,100,.,1,1,0,0.05,10",
            "1,1,0,0,0,1,0,1,0.05,10",
            "1,2,0,0,10,1,0,2,0.05,10",
            "1,3,0,0,.,1,0,3,0.08,0.20",
            "1,4,0,0,0.35,1,0,0,0.05,10",
        ], "\n") * "\n")
        cens_subjects = load_nonmem_csv(path)
        obs = cens_subjects[1].observations
        @test [o.censoring for o in obs[1:3]] == [:left, :right, :interval]
        @test obs[2].uloq == 10.0
        @test obs[3].loq == 0.08
        @test obs[3].uloq == 0.20
        @test SaemUDE._obs_loglik(obs[1], 0.10, 0.01) < 0.0
        @test SaemUDE._obs_loglik(obs[2], 8.0, 1.0) < 0.0
        @test SaemUDE._obs_loglik(obs[3], 0.12, 0.01) < 0.0
        cens_fit = fit_saem(builtin_model("one_cmt_iv"), cens_subjects;
                            options=SAEMOptions(n_burnin=2, n_em=3, mh_per_iter=2,
                                                seed=52, dt_max=0.2, compute_se=false,
                                                residual_error=:combined))
        @test cens_fit.diagnostics["n_censored"] == 3
        @test cens_fit.diagnostics["n_censored_left"] == 1
        @test cens_fit.diagnostics["n_censored_right"] == 1
        @test cens_fit.diagnostics["n_censored_interval"] == 1
        @test cens_fit.diagnostics["xgboost_features"]["n_censored_interval"] == 1
        mktempdir() do outdir
            payload = write_fit_json(joinpath(outdir, "censored_fit.json"), cens_fit)
            @test payload["residuals"][1]["censoring"] == "left"
            @test payload["residuals"][2]["censoring"] == "right"
            @test payload["residuals"][3]["censoring"] == "interval"
        end
    end

    mktempdir() do dir
        path = joinpath(dir, "covariate.csv")
        write(path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV,WT",
            "1,0,1,100,.,1,1,68",
            "1,1,0,0,2.4,1,0,68",
            "1,2,0,0,2.1,1,0,70",
        ], "\n") * "\n")
        loaded = load_nonmem_csv(path; covariate_columns=["WT"])
        @test loaded[1].covariates["WT"] == 68.0
        @test_throws ErrorException fit_saem(cov_model, subjects[1:2]; covariate_effects=cov_eff,
                                             options=SAEMOptions(n_burnin=1, n_em=1,
                                                                 compute_se=false))

        lower_path = joinpath(dir, "nlmixr_lowercase.csv")
        write(lower_path, join([
            "\"id\",\"time\",\"evid\",\"amt\",\"dv\",\"cmt\",\"mdv\",\"addl\",\"ii\",\"ss\",\"rate\",\"dur\",\"wt\"",
            "\"subj,1\",0,1,100,.,1,1,1,12,0,0,.,70",
            "\"subj,1\",12,0,0,0.5,1,0,.,.,.,.,.,71",
        ], "\n") * "\n")
        lower_loaded = load_nonmem_csv(lower_path; covariate_columns=["WT"])
        @test length(lower_loaded) == 1
        @test lower_loaded[1].id == "subj,1"
        @test [e.time for e in lower_loaded[1].events] == [0.0, 12.0]
        @test lower_loaded[1].covariates["WT"] == 70.5
        lower_loaded_native_cov = load_nonmem_csv(lower_path; covariate_columns=["wt"])
        @test lower_loaded_native_cov[1].covariates["wt"] == 70.5

        nomtime_path = joinpath(dir, "nomtime_clock.csv")
        write(nomtime_path, join([
            "ID,TIME,NOMTIME,EVID,AMT,DV,CMT,MDV,HCT",
            "1,08:00,0,1,100,.,1,1,30",
            "1,09:00,1,0,0,1.0,1,0,30",
            "1,20:00,12,1,50,.,1,1,40",
            "1,21:00,13,0,0,0.8,1,0,40",
        ], "\n") * "\n")
        nomtime_loaded = load_nonmem_csv(nomtime_path; covariate_columns=["HCT"])
        @test [e.time for e in nomtime_loaded[1].events] == [0.0, 12.0]
        @test [o.time for o in nomtime_loaded[1].observations] == [1.0, 13.0]
        @test nomtime_loaded[1].time_covariates["HCT"][1] == (0.0, 1, 30.0)
        @test nomtime_loaded[1].time_covariates["HCT"][end] == (13.0, 1, 40.0)

        nominal_path = joinpath(dir, "nominal_time_alias.csv")
        write(nominal_path, join([
            "ID,NOMINAL TIME,AMT,OBSERVATION",
            "1,0,100,.",
            "1,2,.,1.4",
        ], "\n") * "\n")
        nominal_loaded = load_nonmem_csv(nominal_path)
        @test [e.time for e in nominal_loaded[1].events] == [0.0]
        @test [o.time for o in nominal_loaded[1].observations] == [2.0]

        tad_path = joinpath(dir, "tad_only.csv")
        write(tad_path, join([
            "ID,TAD,AMT,OBS",
            "1,0,100,.",
            "1,1,.,1.2",
        ], "\n") * "\n")
        tad_loaded = load_nonmem_csv(tad_path)
        @test [e.time for e in tad_loaded[1].events] == [0.0]
        @test [o.time for o in tad_loaded[1].observations] == [1.0]

        datetime_path = joinpath(dir, "datetime_only.csv")
        write(datetime_path, join([
            "ID,DATETIME,EVID,AMT,DV,CMT,MDV",
            "1,2026-07-21T08:00:00,1,100,.,1,1",
            "1,2026-07-21 09:30:00,0,0,1.0,1,0",
            "1,2026-07-22 08:00:00,0,0,0.4,1,0",
        ], "\n") * "\n")
        datetime_loaded = load_nonmem_csv(datetime_path)
        @test [e.time for e in datetime_loaded[1].events] == [0.0]
        @test [o.time for o in datetime_loaded[1].observations] == [1.5, 24.0]

        date_clock_path = joinpath(dir, "date_clock.csv")
        write(date_clock_path, join([
            "ID,DATE,TIME,EVID,AMT,DV,CMT,MDV",
            "1,21/07/2026,23:00,1,100,.,1,1",
            "1,22/07/2026,01:00,0,0,1.0,1,0",
            "1,22/07/2026,02:30,0,0,0.7,1,0",
        ], "\n") * "\n")
        date_clock_loaded = load_nonmem_csv(date_clock_path)
        @test [e.time for e in date_clock_loaded[1].events] == [0.0]
        @test [o.time for o in date_clock_loaded[1].observations] == [2.0, 3.5]

        clock_rollover_path = joinpath(dir, "clock_rollover.csv")
        write(clock_rollover_path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV",
            "1,23:00,1,100,.,1,1",
            "1,01:00,0,0,1.0,1,0",
            "1,02:30,0,0,0.7,1,0",
        ], "\n") * "\n")
        clock_rollover_loaded = load_nonmem_csv(clock_rollover_path)
        @test [e.time for e in clock_rollover_loaded[1].events] == [0.0]
        @test [o.time for o in clock_rollover_loaded[1].observations] == [2.0, 3.5]

        semicolon_path = joinpath(dir, "monolix_like_semicolon.csv")
        write(semicolon_path, join([
            " id ; time ; event ; dose ; y ; comp ; mdv ; addl ; ii ; ss ; rate ; tinf ; ytype ; blq ; lower loq ; upper loq ",
            " P1 ; 0 ; 1 ; 100 ; . ; 1 ; 1 ; 1 ; 12 ; 0 ; -2 ; 2,0 ; . ; 0 ; 0,05 ; 10,0 ",
            " P1 ; 1 ; 0 ; 0 ; 0,0 ; 2 ; 0 ; . ; . ; . ; . ; . ; 7 ; 1 ; 0,05 ; 10,0 ",
            " P1 ; 13 ; 0 ; 0 ; 1,2 ; 2 ; 0 ; . ; . ; . ; . ; . ; 7 ; 0 ; 0,05 ; 10,0 ",
        ], "\n") * "\n")
        semicolon_loaded = load_nonmem_csv(semicolon_path)
        @test length(semicolon_loaded) == 1
        @test semicolon_loaded[1].id == "P1"
        @test [e.time for e in semicolon_loaded[1].events] == [0.0, 12.0]
        @test all(e -> e.rate == 50.0, semicolon_loaded[1].events)
        @test all(e -> e.duration == 2.0, semicolon_loaded[1].events)
        @test length(semicolon_loaded[1].observations) == 2
        @test semicolon_loaded[1].observations[1].censored
        @test semicolon_loaded[1].observations[1].loq == 0.05
        @test semicolon_loaded[1].observations[1].dvid == 7

        inferred_monolix_path = joinpath(dir, "monolix_inferred_events.csv")
        write(inferred_monolix_path, join([
            "ID;TIME;AMT;OBSERVATION;CENSORING;LIMIT;OBS ID;OCC",
            "P1;0;100;.;.;.;1;1",
            "P1;1;.;0,05;1;.;1;1",
            "P1;12;100;1,3;0;.;1;2",
            "P1;13;.;10,0;-1;.;1;2",
            "P1;14;.;0,2;3;0,8;1;2",
        ], "\n") * "\n")
        inferred_monolix = load_nonmem_csv(inferred_monolix_path)
        @test length(inferred_monolix) == 1
        @test [e.time for e in inferred_monolix[1].events] == [0.0, 12.0]
        @test [o.time for o in inferred_monolix[1].observations] == [1.0, 12.0, 13.0, 14.0]
        @test inferred_monolix[1].observations[1].censoring === :left
        @test inferred_monolix[1].observations[1].loq == 0.05
        @test !inferred_monolix[1].observations[2].censored
        @test inferred_monolix[1].observations[2].dv == 1.3
        @test inferred_monolix[1].observations[2].occasion == 2
        @test inferred_monolix[1].observations[3].censoring === :right
        @test inferred_monolix[1].observations[3].uloq == 10.0
        @test inferred_monolix[1].observations[4].censoring === :interval
        @test inferred_monolix[1].observations[4].loq == 0.2
        @test inferred_monolix[1].observations[4].uloq == 0.8
        @test all(o -> o.dvid == 1, inferred_monolix[1].observations)

        ignore_drop_path = joinpath(dir, "ignore_drop.csv")
        write(ignore_drop_path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV,IGNORE,DROP",
            "1,0,1,100,.,1,1,0,N",
            "1,0.5,0,0,9.9,1,0,1,N",
            "1,1,0,0,1.0,1,0,0,N",
            "1,2,1,50,.,1,1,0,Y",
            "1,3,0,0,0.5,1,0,N,N",
        ], "\n") * "\n")
        ignore_drop_loaded = load_nonmem_csv(ignore_drop_path)
        @test [e.time for e in ignore_drop_loaded[1].events] == [0.0]
        @test [o.time for o in ignore_drop_loaded[1].observations] == [1.0, 3.0]
        @test [o.dv for o in ignore_drop_loaded[1].observations] == [1.0, 0.5]

        all_ignored_path = joinpath(dir, "all_ignored.csv")
        write(all_ignored_path, join([
            "ID,TIME,DV,IGNORE",
            "1,0,1.0,1",
        ], "\n") * "\n")
        @test_throws ErrorException load_nonmem_csv(all_ignored_path)

        dvid_path = joinpath(dir, "dvid.csv")
        write(dvid_path, join([
            "ID,TIME,EVID,AMT,DV,CMT,DVID,MDV",
            "1,0,1,100,.,1,.,1",
            "1,1,0,0,2.0,1,1,0",
            "1,1,0,0,2.2,1,2,0",
            "1,2,0,0,1.8,1,1,0",
        ], "\n") * "\n")
        dvid_subjects = load_nonmem_csv(dvid_path)
        @test [o.dvid for o in dvid_subjects[1].observations] == [1, 2, 1]
        dvid_fit = fit_saem(builtin_model("one_cmt_iv"), dvid_subjects;
                            options=SAEMOptions(n_burnin=1, n_em=1, mh_per_iter=1,
                                                seed=53, dt_max=0.1, compute_se=false,
                                                residual_error=:additive, vpc_nsim=5))
        @test dvid_fit.diagnostics["dvid_values"] == [1, 2]
        @test dvid_fit.diagnostics["n_dvid"] == 2
        @test dvid_fit.diagnostics["has_multiple_dvid"]
        @test dvid_fit.diagnostics["xgboost_features"]["n_dvid"] == 2
        @test dvid_fit.diagnostics["xgboost_features"]["has_multiple_dvid"] == 1
        mktempdir() do dvid_dir
            payload = write_fit_json(joinpath(dvid_dir, "dvid_fit.json"), dvid_fit)
            @test payload["dvid_values"] == [1, 2]
            @test all(haskey(row, "dvid") for row in payload["residuals"])
            @test all(haskey(row, "dvid") for row in payload["residual_diagnostics"])
            @test all(haskey(row, "dvid") for row in payload["vpc_diagnostics"])
        end
    end

    mktempdir() do dir
        addl_path = joinpath(dir, "addl.csv")
        write(addl_path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV,ADDL,II,SS",
            "1,0,1,100,.,1,1,2,12,0",
            # ⚠️ 0,9 ET NON 0 (ca57d2b2, 2026-10-26) : `observation_retenue(v) = isfinite(v) &&
            # v > 0` écarte désormais un `DV = 0` non censuré, et cette fixture perdait alors son
            # observation de t = 0 — le test tombait à une observation et échouait. Le sujet testé
            # ici est l'EXPANSION de `ADDL`, pas la règle d'observation : on donne donc à la ligne
            # une valeur que la règle garde, plutôt que d'accorder le compte attendu à l'exclusion,
            # ce qui aurait fait dépendre un test d'ADDL d'un prédicat qui ne le concerne pas.
            "1,0,0,0,0.9,1,0,.,.,.",
            "1,25,0,0,0.5,1,0,.,.,.",
        ], "\n") * "\n")
        addl_subjects = load_nonmem_csv(addl_path)
        @test [e.time for e in addl_subjects[1].events] == [0.0, 12.0, 24.0]
        @test length(addl_subjects[1].observations) == 2
        @test addl_subjects[1].observations[1].dv == 0.9
        explicit = SaemUDE.SubjectData(
            "1",
            [SaemUDE.DoseEvent(0.0, 100.0, 1),
             SaemUDE.DoseEvent(12.0, 100.0, 1),
             SaemUDE.DoseEvent(24.0, 100.0, 1)],
            addl_subjects[1].observations,
        )
        @test predict_subject(builtin_model("one_cmt_iv"), [5.0, 50.0], addl_subjects[1]) ≈
              predict_subject(builtin_model("one_cmt_iv"), [5.0, 50.0], explicit)

        ss_path = joinpath(dir, "ss.csv")
        write(ss_path, join([
            "\"ID\",\"TIME\",\"EVID\",\"AMT\",\"DV\",\"CMT\",\"MDV\",\"ADDL\",\"II\",\"SS\",\"RATE\",\"DUR\"",
            "1,0,1,100,.,1,1,0,12,1,50,.",
            "1,1,0,0,0.5,1,0,.,.,.",
        ], "\n") * "\n")
        ss_subjects = load_nonmem_csv(ss_path; ss_backfill=3)
        @test [e.time for e in ss_subjects[1].events] == [0.0]
        @test ss_subjects[1].events[1].steady_state
        @test ss_subjects[1].events[1].occasion == 1
        @test ss_subjects[1].events[1].ii == 12.0
        @test ss_subjects[1].events[1].ss_code == 1
        @test ss_subjects[1].events[1].ss_backfill == 3
        @test all(e -> e.rate == 50.0, ss_subjects[1].events)
        @test all(e -> e.duration == 2.0, ss_subjects[1].events)

        ss2_path = joinpath(dir, "ss2.csv")
        write(ss2_path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV,II,SS",
            "1,6,1,50,.,1,1,.,0",
            "1,12,1,100,.,1,1,12,2",
            "1,13,0,0,0.5,1,0,.,.",
        ], "\n") * "\n")
        ss2_subjects = load_nonmem_csv(ss2_path)
        @test [e.ss_code for e in ss2_subjects[1].events] == [0, 2]

        occ_path = joinpath(dir, "occ.csv")
        write(occ_path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV,OCC",
            "1,0,1,100,.,1,1,1",
            "1,1,0,0,1.0,1,0,1",
            "1,0,1,120,.,1,1,2",
            "1,1,0,0,1.2,1,0,2",
        ], "\n") * "\n")
        occ_subjects = load_nonmem_csv(occ_path)
        @test [e.occasion for e in occ_subjects[1].events] == [1, 2]
        @test [o.occasion for o in occ_subjects[1].observations] == [1, 2]

        occ_cov_path = joinpath(dir, "occ_cov.csv")
        write(occ_cov_path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV,OCC,HCT",
            "1,0,1,100,.,1,1,1,30",
            "1,1,0,0,1.0,1,0,1,30",
            "1,0,1,100,.,1,1,2,50",
            "1,1,0,0,1.2,1,0,2,50",
        ], "\n") * "\n")
        occ_cov_subjects = load_nonmem_csv(occ_cov_path; covariate_columns=["HCT"])
        @test occ_cov_subjects[1].covariates["HCT"] == 40.0
        @test occ_cov_subjects[1].occasion_covariates[1]["HCT"] == 30.0
        @test occ_cov_subjects[1].occasion_covariates[2]["HCT"] == 50.0
        occ_slices, _, occ_ids, _ = SaemUDE._occasion_slices(occ_cov_subjects)
        @test occ_ids == [1, 2]
        @test [s.covariates["HCT"] for s in occ_slices] == [30.0, 50.0]
        occ_cov_summary = SaemUDE._occasion_covariate_summary(occ_cov_subjects)
        @test occ_cov_summary["n_covariates_loaded"] == 1
        @test occ_cov_summary["n_occasion_covariates"] == 1
        @test occ_cov_summary["n_occasion_varying_covariates"] == 1
        @test occ_cov_summary["has_occasion_varying_covariates"] == 1
        @test occ_cov_summary["n_time_covariates"] == 1

        tv_cov_path = joinpath(dir, "time_varying_cov.csv")
        write(tv_cov_path, join([
            # ⚠️ DES `DV` STRICTEMENT POSITIFS (ca57d2b2, 2026-10-26). Avec les trois `0.0`
            # d'origine, `observation_retenue` écartait TOUTES les observations, le sujet n'était
            # plus empilé et `load_nonmem_csv` levait « No usable subjects in time_varying_cov.csv »
            # — une ERREUR, pas un échec d'assertion, qui emportait la suite du fichier. Ce que
            # cette fixture teste est la covariable VARIABLE DANS LE TEMPS (HCT 30 → 40), et les
            # temps 0,5 / 1 / 2 portent les prédictions attendues plus bas : on ne touche donc ni
            # les temps ni `HCT`, seulement les valeurs mesurées.
            "ID,TIME,EVID,AMT,DV,CMT,MDV,HCT",
            "1,0,1,100,.,1,1,30",
            "1,0.5,0,0,9.5,1,0,30",
            "1,1,0,0,9.0,1,0,40",
            "1,2,0,0,7.4,1,0,40",
        ], "\n") * "\n")
        tv_subjects = load_nonmem_csv(tv_cov_path; covariate_columns=["HCT"])
        @test tv_subjects[1].covariates["HCT"] == 35.0
        @test tv_subjects[1].time_covariates["HCT"][1] == (0.0, 1, 30.0)
        @test tv_subjects[1].time_covariates["HCT"][end] == (2.0, 1, 40.0)
        tv_summary = SaemUDE._occasion_covariate_summary(tv_subjects)
        @test tv_summary["n_time_covariates"] == 1
        @test tv_summary["n_time_varying_covariates"] == 1
        @test tv_summary["has_time_varying_covariates"] == 1
        @test tv_summary["max_time_covariate_range"] == 10.0

        tv_model = builtin_model("one_cmt_iv")
        tv_effects = [CovariateEffect("HCT", "CL"; center=30.0, scale=10.0)]
        tv_raw = log.([1.0, 10.0])
        tv_beta = [log(2.0)]
        tv_pred = SaemUDE._predict_subject_raw_cov(tv_model, tv_raw, tv_beta,
                                                   tv_effects, [1], zeros(2),
                                                   tv_subjects[1]; dt_max=0.002)
        @test tv_pred[1] ≈ 10.0 * exp(-0.1 * 0.5) rtol=1e-3
        @test tv_pred[end] ≈ 10.0 * exp(-0.1 * 1.0) * exp(-0.2 * 1.0) rtol=1e-3
        tv_fit = fit_saem(tv_model, tv_subjects; covariate_effects=tv_effects,
                          init=Dict("CL" => 1.0, "V" => 10.0, "HCT_on_CL" => log(2.0)),
                          iiv_mask=[false, false],
                          options=SAEMOptions(n_burnin=1, n_em=0, mh_per_iter=1,
                                              seed=62, dt_max=0.01, compute_se=false,
                                              residual_error=:additive, vpc_nsim=0))
        @test tv_fit.diagnostics["occasion_covariate_summary"]["n_time_varying_covariates"] == 1
        @test tv_fit.diagnostics["xgboost_features"]["has_time_varying_covariates"] == 1
        @test tv_fit.diagnostics["xgboost_features"]["max_time_covariate_range"] == 10.0

        rate_minus2_explicit_path = joinpath(dir, "rate_minus2_explicit_duration.csv")
        write(rate_minus2_explicit_path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV,RATE,DUR",
            "1,0,1,100,.,1,1,-2,2",
            "1,1,0,0,0.5,1,0,.,.",
        ], "\n") * "\n")
        rate_minus2_explicit = load_nonmem_csv(rate_minus2_explicit_path)
        @test rate_minus2_explicit[1].events[1].rate == 50.0
        @test rate_minus2_explicit[1].events[1].duration == 2.0

        rate_minus2_model_path = joinpath(dir, "rate_minus2_model_duration.csv")
        write(rate_minus2_model_path, join([
            "ID,TIME,EVID,AMT,DV,CMT,MDV,RATE",
            "1,0,1,100,.,1,1,-2",
            "1,1,0,0,0.5,1,0,.",
        ], "\n") * "\n")
        rate_minus2_model = load_nonmem_csv(rate_minus2_model_path)
        @test rate_minus2_model[1].events[1].rate == -2.0
        @test rate_minus2_model[1].events[1].duration == 0.0
        # ⚠️ ATTENTE INVERSÉE LE 2026-10-25, ET PAS À LA LÉGÈRE. Ce test exigeait que `RATE = -2`
        # LÈVE sur une structure SANS paramètre de durée. Trois pièces disent que le comportement
        # VOULU est le repli sur un bolus :
        #  · l'en-tête de `kb_v6_fit_one.sbatch` le décrit comme ACQUIS — « RATE=-2 NE LÈVE PLUS …
        #    le moteur replie désormais sur un bolus, et le repli est compté dans le KB
        #    (dosing_fallback_rate_m2) » — après 960 ajustements perdus sur CETTE levée, 47 % des
        #    trous du v5 ;
        #  · les lignes de KB v8 portent la colonne, et les cas concernés y sont CONVERGÉS
        #    (`kb_1cmt_zero_Ffix_single_s10_c1cmt_lag_Ffix_covload.csv`, BIC 13,5709) ;
        #  · la VALEUR de cette colonne tranche l'ENDROIT où vivait le repli : 196 162 sur 12
        #    sujets ne peut pas venir d'une réécriture du CSV au chargement — elle vaudrait ~27,
        #    le nombre de lignes de dose — mais seulement d'un compteur INTERNE à la boucle
        #    d'ajustement, donc du résolveur d'événements, là où le repli est désormais posé.
        # Le fond : une structure sans paramètre de durée face à `RATE = -2` est MAL SPÉCIFIÉE, et
        # c'est ce qu'un treillis de structures est là pour mesurer. Lever retirait 12 des 16
        # candidats de toute comparaison sur une vérité d'ordre zéro, pour une raison de convention
        # de dosage que personne ne relit comme telle.
        SaemUDE._RATE_M2_BOLUS[] = 0
        _pred_bolus = predict_subject(builtin_model("one_cmt_iv"), [5.0, 50.0], rate_minus2_model[1])
        @test all(isfinite, _pred_bolus)
        @test SaemUDE._RATE_M2_BOLUS[] > 0

        # ET CE QUI DOIT ENCORE LEVER, épinglé ici pour que l'inversion ci-dessus ne devienne pas
        # une permission générale : une durée PRÉSENTE dans la structure mais nulle ou non finie est
        # un accident NUMÉRIQUE (un θ parti à zéro), pas un fait de structure, et la corriger en
        # silence masquerait l'accident.
        _m_dur = builtin_model("one_cmt_iv_duration")
        _theta_dur = fill(1.0, length(_m_dur.param_names))
        _i_dur = findfirst(==("DUR"), _m_dur.param_names)
        @test _i_dur !== nothing
        _theta_dur[_i_dur] = 0.0
        @test_throws ErrorException predict_subject(_m_dur, _theta_dur, rate_minus2_model[1])

        lag_path = joinpath(dir, "oral_lag.csv")
        write(lag_path, join([
            # ⚠️ LE ZÉRO DE t = 0,25 EST LE POINT QUI SONDE LE DÉLAI, et il s'était tu.
            # Avec un TLAG de 0,5 la concentration à 0,25 h vaut exactement 0 : cette ligne est
            # l'observation la plus informative du fichier. Depuis `ca57d2b2` (26/10),
            # `observation_retenue` l'écartait — et le test PASSAIT QUAND MÊME, sur deux
            # observations au lieu de trois : il s'est affaibli SANS ROUGIR, ce qui est le mode
            # d'échec le plus coûteux. Déclaré censuré avec sa LLOQ (décision d'O, 27/10), il
            # revient dans la comparaison modèle-à-dose-décalée et sonde de nouveau le délai.
            "ID,TIME,EVID,AMT,DV,CMT,MDV,CENSORING,LLOQ",
            "1,0,1,100,.,1,1,.,.",
            "1,0.25,0,0,0.0,2,0,1,0.01",
            "1,1,0,0,0.7,2,0,0,.",
            "1,2,0,0,1.4,2,0,0,.",
        ], "\n") * "\n")
        lag_subjects = load_nonmem_csv(lag_path)
        lag_model = builtin_model("one_cmt_oral_lag")
        lag_theta = [1.2, 5.0, 50.0, 0.5]
        shifted_dose_subject = SaemUDE.SubjectData(
            "lag_shift",
            [SaemUDE.DoseEvent(0.5, 100.0, 1)],
            lag_subjects[1].observations,
        )
        @test predict_subject(lag_model, lag_theta, lag_subjects[1]; dt_max=0.002) ≈
              predict_subject(builtin_model("one_cmt_oral"), lag_theta[1:3],
                              shifted_dose_subject; dt_max=0.002)
        lag_fit = fit_saem(lag_model, lag_subjects;
                           init=Dict("KA" => 1.2, "CL" => 5.0, "V" => 50.0, "TLAG" => 0.5),
                           iiv_mask=[false, false, false, false],
                           options=SAEMOptions(n_burnin=1, n_em=0, mh_per_iter=1,
                                               seed=77, dt_max=0.05, compute_se=false,
                                               residual_error=:additive, vpc_nsim=0))
        @test lag_fit.diagnostics["lag_time_status"] == "present"
        @test lag_fit.diagnostics["lag_time_summary"]["n_lagged_dose_events"] == 1
        @test lag_fit.diagnostics["lag_time_summary"]["n_lag_time_events"] == 1
        @test lag_fit.diagnostics["xgboost_features"]["has_lag_time"] == 1
        @test lag_fit.diagnostics["xgboost_features"]["has_lag_parameter"] == 1
        @test lag_fit.diagnostics["xgboost_features"]["n_lagged_dose_events"] == 1
        @test lag_fit.diagnostics["xgboost_features"]["lag_time_max"] > 0.0
        mktempdir() do lag_out
            payload = write_fit_json(joinpath(lag_out, "lag_fit.json"), lag_fit)
            @test payload["lag_time_status"] == "present"
            @test payload["lag_time_summary"]["has_lag_time"] == 1
            @test payload["xgboost_features"]["n_lag_time_unresolved"] == 0
        end
    end

    ss_iv = SaemUDE.SubjectData(
        "ss_iv",
        [SaemUDE.DoseEvent(0.0, 100.0, 1; ii=12.0, steady_state=true, ss_backfill=0)],
        [SaemUDE.Observation(1.0, 0.0, 1), SaemUDE.Observation(13.0, 0.0, 1)],
    )
    ss_iv_theta = [5.0, 50.0]
    ss_iv_ke = ss_iv_theta[1] / ss_iv_theta[2]
    ss_iv_expected = [
        100.0 / 50.0 * exp(-ss_iv_ke * 1.0) / (1.0 - exp(-ss_iv_ke * 12.0)),
        100.0 / 50.0 * exp(-ss_iv_ke * 13.0) / (1.0 - exp(-ss_iv_ke * 12.0)),
    ]
    @test predict_subject(builtin_model("one_cmt_iv"), ss_iv_theta, ss_iv) ≈ ss_iv_expected

    ss_oral = SaemUDE.SubjectData(
        "ss_oral",
        [SaemUDE.DoseEvent(0.0, 100.0, 1; ii=12.0, steady_state=true, ss_backfill=0)],
        [SaemUDE.Observation(2.0, 0.0, 2)],
    )
    ka, cl, v = 1.2, 5.0, 50.0
    ke = cl / v
    ss_oral_expected = 100.0 * ka / (v * (ka - ke)) *
        (exp(-ke * 2.0) / (1.0 - exp(-ke * 12.0)) -
         exp(-ka * 2.0) / (1.0 - exp(-ka * 12.0)))
    @test predict_subject(builtin_model("one_cmt_oral"), [ka, cl, v], ss_oral)[1] ≈ ss_oral_expected

    # Le RE-SEMAGE du multistart garde TOUTES les options, la pénalité BIC supplémentaire comprise : sans
    # elle, des graines comparées sur leur BIC ne paieraient pas la même charge (MetaPK, 2026-10-25).
    let o = SAEMOptions(extra_bic_params=3, max_seconds=12.5, omega_anneal_factor=0.9, vpc_nsim=7, seed=1),
        r = SaemUDE._options_with_seed(o, 42)
        @test r.seed == 42
        @test all(getfield(r, f) == getfield(o, f) for f in fieldnames(SAEMOptions) if f != :seed)
        # même graine : les options rendues AU BIT (le multistart y route aussi sa première graine)
        s = SaemUDE._options_with_seed(o, o.seed)
        @test all(isequal(getfield(s, f), getfield(o, f)) for f in fieldnames(SAEMOptions))
        # le seul champ qu'on peut poser à la recopie, sans toucher aux autres
        d = SaemUDE._options_with_seed(o, o.seed; vpc_differee=true)
        @test d.vpc_differee && !o.vpc_differee
        @test all(isequal(getfield(d, f), getfield(o, f)) for f in fieldnames(SAEMOptions) if f != :vpc_differee)
    end

    # ── LATENCE × MM À L'ÉQUILIBRE : l'état au DOSSIER porte la queue de la dose retardée précédente ──
    # (MetaPK, 2026-10-25.) La dose retardée est déplacée à t + TLAG et l'équilibre n'y était posé qu'à
    # cet instant : la fenêtre [t, t + TLAG) partait de u = 0 (1e-9 au lieu de la vallée). Référence :
    # 400 doses explicites, à débit/Vmax = 0,5 ; observations juste après t, et de part et d'autre de
    # t + TLAG — ce qui sépare la correction de phase d'une simple recopie de l'état de t + TLAG à t.
    let m = builtin_model("one_cmt_oral_lag_mm"),
        th = Dict("KA" => 0.8, "TLAG" => 1.5, "Vmax" => 30.0, "Km" => 1.0, "V" => 40.0)
        theta = [th[n] for n in m.param_names]
        ii = 12.0
        amt = 0.5 * th["Vmax"] * ii
        rel = [0.05, 0.75, 1.499, 1.501, 6.0, 11.9]
        ss_lag = SaemUDE.SubjectData("ss_lag_mm",
            [SaemUDE.DoseEvent(0.0, amt, 1; ii=ii, steady_state=true, ss_backfill=0)],
            [SaemUDE.Observation(t, 0.0, 2) for t in rel])
        n = 400
        brut_lag = SaemUDE.SubjectData("brut_lag_mm", [SaemUDE.DoseEvent(k * ii, amt, 1) for k in 0:n-1],
            [SaemUDE.Observation((n - 1) * ii + t, 0.0, 2) for t in rel])
        p_ss = predict_subject(m, theta, ss_lag)
        p_brut = predict_subject(m, theta, brut_lag)
        @test maximum(abs.(p_ss .- p_brut) ./ p_brut) < 1e-3
        @test p_ss[1] > 0.5 * p_brut[1]
        # Le JUMEAU (covariables dynamiques, pris par `_predict_subject_raw_cov` dès qu'une covariable
        # varie dans l'occasion) porte la même construction : sans covariable, il rend la même chose.
        p_jumeau = SaemUDE._predict_subject_dynamic_covariates(m, log.(theta), Float64[], CovariateEffect[],
                                                               Int[], zeros(length(theta)), ss_lag)
        @test maximum(abs.(p_jumeau .- p_brut) ./ p_brut) < 1e-3
        # UNE AUTRE DOSE QUI ARRIVE DANS [t, t + TLAG) (TLAG porte sur TOUT compartiment, donc on la
        # retarde aussi) : exactement à t — l'égalité avec le dossier, qui doit passer AVANT elle
        # (priorité −0,5 contre 0, B) — puis à l'intérieur de la fenêtre. Ni l'une ni l'autre ne doit
        # être effacée : la réinitialisation appartient au DOSSIER, pas à l'arrivée. Temps binaires exacts.
        t_ss = 2.0
        T = (n - 1) * ii
        for (nom, decal) in (("egalite", th["TLAG"]), ("fenetre", th["TLAG"] - 0.75))
            extra = 0.5 * amt
            ss_x = SaemUDE.SubjectData("ss_lag_mm_$nom",
                [SaemUDE.DoseEvent(t_ss, amt, 1; ii=ii, steady_state=true, ss_backfill=0),
                 SaemUDE.DoseEvent(t_ss - decal, extra, 1)],
                [SaemUDE.Observation(t_ss + t, 0.0, 2) for t in rel])
            brut_x = SaemUDE.SubjectData("brut_lag_mm_$nom",
                vcat([SaemUDE.DoseEvent(k * ii, amt, 1) for k in 0:n-1], [SaemUDE.DoseEvent(T - decal, extra, 1)]),
                [SaemUDE.Observation(T + t, 0.0, 2) for t in rel])
            p_x = predict_subject(m, theta, ss_x)
            p_x_brut = predict_subject(m, theta, brut_x)
            @test maximum(abs.(p_x .- p_x_brut) ./ p_x_brut) < 1e-3
        end
    end

    generic_iv_rhs! = function (du, u, theta, names, _t)
        cl = theta[findfirst(==("CL"), names)]
        v = theta[findfirst(==("V"), names)]
        du[1] = -cl * max(u[1] / max(v, SaemUDE.SMALL), 0.0)
        return nothing
    end
    generic_iv = SaemUDE.NLMEModel("generic_one_cmt_iv", ["CL", "V"], [:log, :log],
                                   1, 1, 1, generic_iv_rhs!, nothing)
    generic_ss_bolus_pred = predict_subject(generic_iv, ss_iv_theta, ss_iv; dt_max=0.002)
    @test generic_ss_bolus_pred ≈ ss_iv_expected rtol=2e-4

    ss1_after_prior = SaemUDE.SubjectData(
        "ss1_after_prior",
        [SaemUDE.DoseEvent(6.0, 50.0, 1),
         SaemUDE.DoseEvent(12.0, 100.0, 1; ii=12.0, ss_code=1)],
        [SaemUDE.Observation(13.0, 0.0, 1)],
    )
    ss2_after_prior = SaemUDE.SubjectData(
        "ss2_after_prior",
        [SaemUDE.DoseEvent(6.0, 50.0, 1),
         SaemUDE.DoseEvent(12.0, 100.0, 1; ii=12.0, ss_code=2)],
        [SaemUDE.Observation(13.0, 0.0, 1)],
    )
    ss_only_at_13 = 100.0 / 50.0 * exp(-ss_iv_ke * 1.0) /
        (1.0 - exp(-ss_iv_ke * 12.0))
    prior_at_13 = 50.0 / 50.0 * exp(-ss_iv_ke * 7.0)
    @test predict_subject(builtin_model("one_cmt_iv"), ss_iv_theta, ss1_after_prior)[1] ≈
          ss_only_at_13
    @test predict_subject(builtin_model("one_cmt_iv"), ss_iv_theta, ss2_after_prior)[1] ≈
          ss_only_at_13 + prior_at_13
    @test predict_subject(generic_iv, ss_iv_theta, ss1_after_prior; dt_max=0.002)[1] ≈
          ss_only_at_13 rtol=2e-4
    @test predict_subject(generic_iv, ss_iv_theta, ss2_after_prior; dt_max=0.002)[1] ≈
          ss_only_at_13 + prior_at_13 rtol=2e-4

    ss_infusion_subject = SaemUDE.SubjectData(
        "ss_infusion",
        [SaemUDE.DoseEvent(0.0, 100.0, 1; rate=50.0, duration=2.0,
                           ii=12.0, steady_state=true, ss_backfill=0)],
        [SaemUDE.Observation(0.0, 0.0, 1),
         SaemUDE.Observation(1.0, 0.0, 1),
         SaemUDE.Observation(2.0, 0.0, 1),
         SaemUDE.Observation(4.0, 0.0, 1)],
    )
    trough = 50.0 / ke * (1 - exp(-ke * 2.0)) * exp(-ke * 10.0) /
        (1 - exp(-ke * 12.0))
    ss_inf_amount(t) = t <= 2.0 ?
        trough * exp(-ke * t) + 50.0 / ke * (1 - exp(-ke * t)) :
        (trough * exp(-ke * 2.0) + 50.0 / ke * (1 - exp(-ke * 2.0))) *
        exp(-ke * (t - 2.0))
    ss_infusion_expected = [ss_inf_amount(t) / v for t in [0.0, 1.0, 2.0, 4.0]]
    @test predict_subject(generic_iv, [cl, v], ss_infusion_subject; dt_max=0.002) ≈
          ss_infusion_expected rtol=2e-4

    continuous_ss = SaemUDE.SubjectData(
        "continuous_ss",
        [SaemUDE.DoseEvent(0.0, 120.0, 1; rate=10.0, duration=12.0,
                           ii=12.0, steady_state=true, ss_backfill=0)],
        [SaemUDE.Observation(0.0, 0.0, 1),
         SaemUDE.Observation(6.0, 0.0, 1),
         SaemUDE.Observation(12.0, 0.0, 1)],
    )
    @test predict_subject(generic_iv, [cl, v], continuous_ss; dt_max=0.002) ≈
          fill(10.0 / cl, 3) rtol=2e-4

    infusion_subject = SaemUDE.SubjectData(
        "infusion",
        [SaemUDE.DoseEvent(0.0, 100.0, 1; rate=50.0, duration=2.0)],
        [SaemUDE.Observation(1.0, 0.0, 1),
         SaemUDE.Observation(2.0, 0.0, 1),
         SaemUDE.Observation(4.0, 0.0, 1)],
    )
    cl = 5.0
    v = 50.0
    ke = cl / v
    infusion_expected = [
        50.0 / cl * (1 - exp(-ke * 1.0)),
        50.0 / cl * (1 - exp(-ke * 2.0)),
        50.0 / cl * (1 - exp(-ke * 2.0)) * exp(-ke * 2.0),
    ]
    infusion_pred = predict_subject(builtin_model("one_cmt_iv"), [cl, v], infusion_subject;
                                    dt_max=0.002)
    @test infusion_pred ≈ infusion_expected rtol=1e-4

    modeled_duration_subject = SaemUDE.SubjectData(
        "modeled_duration",
        [SaemUDE.DoseEvent(0.0, 100.0, 1; rate=-2.0)],
        infusion_subject.observations,
    )
    modeled_duration_pred = predict_subject(builtin_model("one_cmt_iv_duration"),
                                            [cl, v, 2.0], modeled_duration_subject;
                                            dt_max=0.5)
    @test modeled_duration_pred ≈ infusion_expected rtol=1e-8

    modeled_rate_subject = SaemUDE.SubjectData(
        "modeled_rate",
        [SaemUDE.DoseEvent(0.0, 100.0, 1; rate=-1.0)],
        infusion_subject.observations,
    )
    modeled_rate_pred = predict_subject(builtin_model("one_cmt_iv_rate"),
                                        [cl, v, 50.0], modeled_rate_subject;
                                        dt_max=0.5)
    @test modeled_rate_pred ≈ infusion_expected rtol=1e-8

    modeled_duration_fit = fit_saem(builtin_model("one_cmt_iv_duration"),
                                    [modeled_duration_subject];
                                    init=Dict("CL" => cl, "V" => v, "DUR" => 2.0),
                                    iiv_mask=[true, true, false],
                                    options=SAEMOptions(n_burnin=1, n_em=1, mh_per_iter=1,
                                                        seed=72, dt_max=0.05,
                                                        compute_se=false,
                                                        residual_error=:additive))
    @test "DUR" in modeled_duration_fit.param_names
    @test modeled_duration_fit.iiv_mask == [true, true, false]
    @test modeled_duration_fit.diagnostics["n_infusion_events"] == 1

    @test predict_subject(builtin_model("one_cmt_iv"), [cl, v], ss_infusion_subject;
                          dt_max=0.5) ≈ ss_infusion_expected
    ss_fit = fit_saem(builtin_model("one_cmt_iv"), [ss_infusion_subject];
                      options=SAEMOptions(n_burnin=1, n_em=1, mh_per_iter=1,
                                          seed=73, dt_max=0.05, compute_se=false,
                                          residual_error=:additive))
    @test ss_fit.diagnostics["steady_state_status"] == "iterative_or_exact"
    @test ss_fit.diagnostics["steady_state_summary"]["n_steady_state_events"] == 1
    @test ss_fit.diagnostics["steady_state_summary"]["n_steady_state_infusion_events"] == 1
    @test ss_fit.diagnostics["xgboost_features"]["has_steady_state"] == 1
    @test ss_fit.diagnostics["xgboost_features"]["n_steady_state_events"] == 1

    infusion_fit = fit_saem(builtin_model("one_cmt_iv"), [infusion_subject];
                            options=SAEMOptions(n_burnin=1, n_em=1, mh_per_iter=1,
                                                seed=71, dt_max=0.05, compute_se=false,
                                                residual_error=:additive))
    @test infusion_fit.diagnostics["n_dose_events"] == 1
    @test infusion_fit.diagnostics["n_infusion_events"] == 1

    iov_subjects = SaemUDE.SubjectData[]
    for pid in 1:2
        events = SaemUDE.DoseEvent[]
        obs = SaemUDE.Observation[]
        for occ in 1:2
            push!(events, SaemUDE.DoseEvent(0.0, 100.0, 1; occasion=occ))
            occ_shift = occ == 1 ? -0.12 : 0.12
            theta = [cl * exp(occ_shift), v]
            tmp = SaemUDE.SubjectData("P$(pid)", [last(events)],
                                      [SaemUDE.Observation(t, 0.0, 1; occasion=occ)
                                       for t in (1.0, 2.0, 4.0)])
            pred = predict_subject(builtin_model("one_cmt_iv"), theta, tmp; dt_max=0.02)
            for (t, y) in zip((1.0, 2.0, 4.0), pred)
                push!(obs, SaemUDE.Observation(t, y, 1; occasion=occ))
            end
        end
        push!(iov_subjects, SaemUDE.SubjectData("P$(pid)", events, obs))
    end
    iov_fit = fit_saem(builtin_model("one_cmt_iv"), iov_subjects;
                       init=Dict("CL" => cl, "V" => v),
                       iiv_mask=[true, true], iov_mask=[true, false],
                       options=SAEMOptions(n_burnin=2, n_em=2, mh_per_iter=1,
                                           mstep_every=1, seed=74, dt_max=0.05,
                                           compute_se=false,
                                           residual_error=:additive, vpc_nsim=8))
    @test iov_fit.diagnostics["iov_enabled"]
    @test iov_fit.diagnostics["n_subjects"] == 2
    @test iov_fit.diagnostics["n_occasions"] == 4
    @test iov_fit.diagnostics["n_iov_active"] == 1
    @test haskey(iov_fit.diagnostics["iov_param_values"], "IOV_CL")
    @test iov_fit.diagnostics["xgboost_features"]["iov_available"] == 1
    @test iov_fit.diagnostics["xgboost_features"]["n_iov_active"] == 1
    @test haskey(iov_fit.diagnostics["xgboost_features"], "iov_CL")
    @test haskey(iov_fit.diagnostics["xgboost_features"], "rse_IOV_CL")
    @test iov_fit.diagnostics["vpc_summary"]["vpc_kind"] == "parametric_population_iov_vpc"
    @test iov_fit.diagnostics["pcvpc_summary"]["pcvpc_kind"] == "prediction_corrected_population_iov_vpc"
    @test iov_fit.diagnostics["xgboost_features"]["vpc_iov_enabled"] == 1
    @test iov_fit.diagnostics["xgboost_features"]["pcvpc_iov_enabled"] == 1
    @test iov_fit.diagnostics["vpc_summary"]["vpc_occasion_n_groups"] == 2
    @test iov_fit.diagnostics["pcvpc_summary"]["pcvpc_occasion_n_groups"] == 2
    @test iov_fit.diagnostics["vpc_summary"]["vpc_dvid_n_groups"] == 1
    @test iov_fit.diagnostics["pcvpc_summary"]["pcvpc_dvid_n_groups"] == 1
    @test all(haskey(row, "occasion") for row in iov_fit.residuals)
    @test all(haskey(row, "kappa_occasion") for row in iov_fit.individual_estimates)
    iov_fit_se = fit_saem(builtin_model("one_cmt_iv"), iov_subjects;
                          init=Dict("CL" => cl, "V" => v),
                          iiv_mask=[true, true], iov_mask=[true, false],
                          options=SAEMOptions(n_burnin=1, n_em=1, mh_per_iter=1,
                                              mstep_every=1, seed=75, dt_max=0.05,
                                              compute_se=true,
                                              residual_error=:additive, vpc_nsim=0))
    @test iov_fit_se.diagnostics["iov_inference_status"] == "approx_wishart_ebe"
    @test isfinite(iov_fit_se.diagnostics["rse_iov_pct"]["IOV_CL"])
    @test isfinite(iov_fit_se.diagnostics["xgboost_features"]["rse_IOV_CL"])
    iov_full_fit = fit_saem(builtin_model("one_cmt_iv"), iov_subjects;
                            init=Dict("CL" => cl, "V" => v),
                            iiv_mask=[true, true], iov_mask=[true, true],
                            options=SAEMOptions(n_burnin=1, n_em=1, mh_per_iter=1,
                                                mstep_every=1, seed=76, dt_max=0.05,
                                                compute_se=false,
                                                residual_error=:additive, vpc_nsim=0,
                                                iov_structure=:full))
    @test iov_full_fit.diagnostics["iov_structure"] == "full"
    @test iov_full_fit.diagnostics["iov_npar"] == 3
    @test haskey(iov_full_fit.diagnostics["iov_param_values"], "IOV_V__CL")
    @test haskey(iov_full_fit.diagnostics["xgboost_features"], "iov_V__CL")
    @test size(iov_full_fit.diagnostics["iov_matrix"]) == (2, 2)
    iov_cov_subjects = SaemUDE.SubjectData[]
    events = SaemUDE.DoseEvent[]
    obs = SaemUDE.Observation[]
    occ_covariates = Dict{Int,Dict{String,Float64}}(
        1 => Dict("HCT" => 30.0),
        2 => Dict("HCT" => 50.0),
    )
    for occ in 1:2
        push!(events, SaemUDE.DoseEvent(0.0, 100.0, 1; occasion=occ))
        push!(obs, SaemUDE.Observation(1.0, 1.0 + 0.1occ, 1; occasion=occ))
        push!(obs, SaemUDE.Observation(2.0, 0.9 + 0.1occ, 1; occasion=occ))
    end
    push!(iov_cov_subjects, SaemUDE.SubjectData("cov_iov", events, obs,
                                                Dict("HCT" => 40.0), occ_covariates,
                                                Float64[]))
    cov_iov_fit = fit_saem(builtin_model("one_cmt_iv"), iov_cov_subjects;
                           init=Dict("CL" => cl, "V" => v, "HCT_on_CL" => 0.2),
                           iiv_mask=[true, true], iov_mask=[true, false],
                           covariate_effects=[CovariateEffect("HCT", "CL";
                                                              center=40.0, scale=10.0)],
                           options=SAEMOptions(n_burnin=1, n_em=0, mh_per_iter=1,
                                               seed=77, dt_max=0.05, compute_se=false,
                                               residual_error=:additive, vpc_nsim=0))
    cov_rows = sort(cov_iov_fit.individual_estimates, by=r -> r["occasion"])
    @test cov_rows[1]["theta_population_covariate"]["CL"] <
          cov_rows[2]["theta_population_covariate"]["CL"]
    @test cov_iov_fit.diagnostics["occasion_covariate_summary"]["n_occasion_varying_covariates"] == 1
    @test cov_iov_fit.diagnostics["xgboost_features"]["has_occasion_varying_covariates"] == 1
    @test cov_iov_fit.diagnostics["xgboost_features"]["max_occasion_covariate_range"] == 20.0
    mktempdir() do dir
        out = write_fit_json(joinpath(dir, "iov_fit.json"), iov_fit)
        @test out["iov_enabled"] == true
        @test haskey(out["iov_param_values"], "IOV_CL")
        @test out["xgboost_features"]["iov_available"] == 1
    end

    mktempdir() do dir
        reset_path = joinpath(dir, "reset.csv")
        write(reset_path, join([
            # ⚠️ CE ZÉRO EST DÉCLARÉ CENSURÉ, ET C'EST LE SEUL ENCODAGE JUSTE (ca57d2b2, 26/10).
            # `observation_retenue(v) = isfinite(v) && v > 0` écarte un `DV = 0` non censuré, et
            # cette fixture perdait alors son unique point d'évaluation. Lui donner un DV POSITIF
            # aurait été pire qu'un refus : l'assertion ci-dessous exige justement que la prédiction
            # y vaille ~0, donc on aurait inscrit une mesure que le modèle contredit. Un zéro sous
            # la limite de quantification est ce que `ca57d2b2` garde par la branche CENSURÉE
            # (« un BLQ gauche à DV = 0 avec sa LOQ reste GARDÉ »), et `_valid_censoring_bounds`
            # exige pour cela une LOQ finie et STRICTEMENT positive — d'où la colonne `LLOQ`.
            "ID,TIME,EVID,AMT,DV,CMT,MDV,CENSORING,LLOQ",
            "1,0,1,100,.,1,1,.,.",
            "1,1,0,0,1.0,1,0,0,.",
            "1,2,3,0,.,1,1,.,.",
            "1,3,0,0,0.0,1,0,1,0.01",
        ], "\n") * "\n")
        reset_subjects = load_nonmem_csv(reset_path)
        @test reset_subjects[1].reset_times == [2.0]
        reset_pred = predict_subject(builtin_model("one_cmt_iv"), [5.0, 50.0],
                                     reset_subjects[1]; dt_max=0.01)
        @test reset_pred[1] > 0.0
        @test reset_pred[2] <= 1e-8

        reset_dose_path = joinpath(dir, "reset_dose.csv")
        write(reset_dose_path, join([
            # ⚠️ CE ZÉRO EST DÉCLARÉ CENSURÉ, ET C'EST LE SEUL ENCODAGE JUSTE (ca57d2b2, 26/10).
            # `observation_retenue(v) = isfinite(v) && v > 0` écarte un `DV = 0` non censuré, et
            # cette fixture perdait alors son unique point d'évaluation. Lui donner un DV POSITIF
            # aurait été pire qu'un refus : l'assertion ci-dessous exige justement que la prédiction
            # y vaille ~0, donc on aurait inscrit une mesure que le modèle contredit. Un zéro sous
            # la limite de quantification est ce que `ca57d2b2` garde par la branche CENSURÉE
            # (« un BLQ gauche à DV = 0 avec sa LOQ reste GARDÉ »), et `_valid_censoring_bounds`
            # exige pour cela une LOQ finie et STRICTEMENT positive — d'où la colonne `LLOQ`.
            "ID,TIME,EVID,AMT,DV,CMT,MDV,CENSORING,LLOQ",
            "1,0,1,100,.,1,1,.,.",
            "1,2,4,50,.,1,1,.,.",
            "1,3,0,0,0.0,1,0,1,0.01",
        ], "\n") * "\n")
        reset_dose_subject = load_nonmem_csv(reset_dose_path)[1]
        @test reset_dose_subject.reset_times == [2.0]
        @test [e.time for e in reset_dose_subject.events] == [0.0, 2.0]
        pred_after_evid4 = predict_subject(builtin_model("one_cmt_iv"), [5.0, 50.0],
                                           reset_dose_subject; dt_max=0.01)[1]
        expected_after_evid4 = 50.0 / 50.0 * exp(-(5.0 / 50.0) * 1.0)
        @test pred_after_evid4 ≈ expected_after_evid4 rtol=2e-4
    end

    blq_subj = SaemUDE.SubjectData(
        "blq",
        [SaemUDE.DoseEvent(0.0, 100.0, 1)],
        [SaemUDE.Observation(1.0, 0.0, 1, true, 0.05)],
    )
    iv = builtin_model("one_cmt_iv")
    eta0 = zeros(1, length(iv.param_names))
    obj_low = SaemUDE._objective([blq_subj], iv, log.([0.1, 10000.0]), Float64[],
                                 CovariateEffect[], Int[], eta0, zeros(length(iv.param_names)),
                                 0.0, 0.25, 0.05, :proportional)
    obj_high = SaemUDE._objective([blq_subj], iv, log.([0.1, 10.0]), Float64[],
                                  CovariateEffect[], Int[], eta0, zeros(length(iv.param_names)),
                                  0.0, 0.25, 0.05, :proportional)
    @test obj_low < obj_high
end
