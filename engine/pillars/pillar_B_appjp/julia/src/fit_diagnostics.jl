# ─────────────────────────────────────────────────────────────────────────────
# fit_diagnostics.jl — les diagnostics de fit que l'ADJUDICATEUR consomme en features.
#
# POURQUOI CE FICHIER EXISTE (et pas dans pk_engine.jl)
# La politique v0.7.8 a été entraînée sur des diagnostics issus de fits **nlmixr2/R**. Le
# déploiement fournit ceux du **SAEM Julia**. Pour réentraîner sur le KB Julia il faut donc que
# le moteur émette le MÊME jeu de diagnostics. Inventaire (2026-07-02) : 7 disponibles,
# 16 calculables trivialement, et **5 manquants — les CWRES, aucune occurrence dans tout julia/**.
#
# Les CWRES sont dans le contrat de la politique (`cwres_pred_slope_x_terminal_window` est rang 5
# de l'importance des features, `cwres_sd_x_sparse_design` rang 7) : sans eux, impossible de
# réentraîner à isopérimètre.
#
# Ils vivent ICI plutôt que dans `fisher_se_g` — qui assemble pourtant déjà V_i et Z_i — parce que
# plusieurs conversations committent sur la même branche et que `pk_engine.jl` est en cours de
# modification côté ESTIMATEUR (E3 FIM, E7 ODE, E9 recentrage des η, E10 NaN à l'init). Recalculer
# Z_i coûte quelques différences finies par sujet ; une collision sur la FIM coûterait bien plus.
# À fusionner dans `fisher_se_g` une fois la file estimateur stabilisée.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

"""CWRES (residus conditionnels pondérés, linéarisation FOCE) et leurs 5 résumés.

    CWRES_i = V_i^{-1/2} · (y_i − [f(η̂_i) − Z_i·η̂_i])
    Z_i = ∂f/∂η |_{η̂_i}     V_i = Z_i·Ω·Z_i' + Σ_i

Pourquoi eux plutôt que l'IWRES déjà calculé : l'IWRES conditionne sur l'η MAP du sujet et absorbe
donc la misspécification structurelle dans les effets aléatoires — un modèle faux avec un ω large
produit des IWRES d'allure correcte. Le CWRES pondère par la variance MARGINALE (Ω incluse) et
reste sensible à une structure fausse. C'est la raison pour laquelle NONMEM/Monolix diagnostiquent
sur les CWRES et pas sur les IWRES.

`cwres_pred_slope` / `cwres_time_slope` sont les pentes OLS du CWRES sur PRED et sur TIME : une
pente non nulle est la signature d'une misspécification (mauvais nombre de compartiments, mauvais
modèle d'erreur résiduelle) là où une moyenne nulle ne dit rien."""
function cwres_diagnostics_g(subjects, m::PKStructModel, res::SAEMResultG, cm::CovModelG;
                             hfd::Float64=1e-4)
    np = length(m.params)
    om = [max(res.omega[p], 1e-12) for p in 1:np]
    cw = Float64[]; preds = Float64[]; tims = Float64[]

    for (i, s) in enumerate(subjects)
        eff   = cm.K > 0 ? cov_effect_g(cm, res.betas, i, np) : zeros(np)
        eta_i = i <= size(res.eta_map, 1) ? res.eta_map[i, :] : zeros(np)
        base  = res.raw_pop .+ eff
        yhat_of(raw) = safe_predict_model(
            m, [link_to_theta(raw[p], m.links[p]) for p in 1:np], s)

        y_i = yhat_of(base .+ eta_i)
        any(!isfinite, y_i) && continue
        nt = length(s.y)

        # Z_i = ∂ŷ/∂η par différences finies AU POINT η̂_i (linéarisation FOCE, pas FO).
        Z = zeros(nt, np); ok = true
        for k in 1:np
            e2 = copy(eta_i); e2[k] += hfd
            yk = yhat_of(base .+ e2)
            if any(!isfinite, yk); ok = false; break; end
            @views Z[:, k] = (yk .- y_i) ./ hfd
        end
        ok || continue

        var = residual_var(y_i, res.s_add, res.s_prop)
        keep = [j for j in 1:nt if isfinite(var[j]) && var[j] > 0 &&
                isfinite(y_i[j]) && isfinite(s.y[j]) && all(isfinite, @view Z[j, :])]
        length(keep) < 1 && continue
        Zk = Z[keep, :]

        V = Zk * Diagonal(om) * Zk'
        for (a, j) in enumerate(keep); V[a, a] += var[j]; end
        # Résidu linéarisé : on retire la part expliquée par l'η individuel, pour revenir au
        # niveau POPULATION tout en gardant la pondération marginale.
        r = s.y[keep] .- (y_i[keep] .- Zk * eta_i)

        # V^{-1/2}·r par Cholesky : L·L' = V ⟹ L\r a pour covariance I.
        z = try
            cholesky(Symmetric(V)).L \ r
        catch
            jit = 1e-10 * max(tr(V) / length(keep), 1.0)
            try cholesky(Symmetric(V + jit * I(length(keep)))).L \ r catch; nothing end
        end
        z === nothing && continue
        for (a, j) in enumerate(keep)
            isfinite(z[a]) || continue
            push!(cw, z[a]); push!(preds, y_i[j]); push!(tims, s.times[j])
        end
    end

    isempty(cw) && return Dict{String,Any}(
        "cwres_mean" => NaN, "cwres_sd" => NaN, "cwres_abs_mean" => NaN,
        "cwres_time_slope" => NaN, "cwres_pred_slope" => NaN, "cwres_n" => 0)

    return Dict{String,Any}(
        "cwres_mean"       => mean(cw),
        "cwres_sd"         => length(cw) > 1 ? std(cw) : NaN,
        "cwres_abs_mean"   => mean(abs.(cw)),
        "cwres_time_slope" => _ols_slope(tims, cw),
        "cwres_pred_slope" => _ols_slope(preds, cw),
        # ── variantes SANS ÉCHELLE (corrélations de Pearson, bornées à [-1,1]) ──
        # `cwres_pred_slope` est en unités de CWRES par unité de concentration : sur ces sims elle
        # vaut ~35 simplement parce que les concentrations y sont petites. Entre warfarine,
        # tobramycine et tacrolimus les échelles diffèrent d'ordres de grandeur — la pente brute
        # ne se transporte donc PAS d'un jeu à l'autre, alors que la politique doit généraliser
        # exactement là. La corrélation mesure le même défaut (tendance du résidu avec la
        # prédiction ⟹ misspécification) en restant comparable entre molécules. Les pentes brutes
        # sont conservées pour la compatibilité avec le contrat de features d'origine.
        "cwres_pred_corr"  => _pearson(preds, cw),
        "cwres_time_corr"  => _pearson(tims, cw),
        "cwres_n"          => length(cw))
end

"""Corrélation de Pearson, NaN si l'une des deux séries est dégénérée."""
function _pearson(x::Vector{Float64}, y::Vector{Float64})
    length(x) < 3 && return NaN
    mx, my = mean(x), mean(y)
    dx, dy = x .- mx, y .- my
    den = sqrt(sum(dx .^ 2) * sum(dy .^ 2))
    den <= 0 && return NaN
    return sum(dx .* dy) / den
end

"""GÉOMÉTRIE DE DESIGN mesurée sur les temps de prélèvement — le pendant Julia exact de
`bridges/design_geometry.py`.

Pourquoi ces features existent : la v0.7.4 les fabriquait par **appariement textuel** sur
`scenario_id`/`design_name`/`scenario_description`, avec des « comptes d'observations » qui étaient
des fractions inventées de `n_obs`. Elles sont pourtant massivement utilisées par la politique
(rangs 2, 5 et 7 de l'importance). Sur données réelles ces textes n'existent pas → tout tombe à zéro
→ la politique est évaluée hors distribution sur ses features les plus importantes. Or ces quantités
sont **géométriques** : on les mesure, identiquement en simulé et en réel.

⚠️ **PARITÉ TRAIN/SERVE OBLIGATOIRE avec `design_geometry.py`.** Un écart entre les deux
implémentations signifierait que la politique est entraînée sur des features Julia et servie sur des
features Python différentes. La vérification du 2026-07-20 a relevé **18 clés ici contre 34 côté
Python** — dont toute la famille dose/multidose, l'axe le plus discriminant pour l'absorption.
Les 34 sont désormais émises. `test/design_geometry_parity.jl` verrouille l'égalité des noms."""
function design_geometry_kb(subjects)
    isempty(subjects) && return Dict{String,Any}()
    t = Float64[]
    for s in subjects, x in s.times; push!(t, x); end
    isempty(t) && return Dict{String,Any}()
    ns = length(subjects)
    n = length(t)
    per = n / max(ns, 1)

    tmaxs = Float64[]
    for s in subjects
        isempty(s.y) && continue
        push!(tmaxs, s.times[argmax(s.y)])
    end
    tpk = isempty(tmaxs) ? NaN : median(tmaxs)

    nb1 = count(<(1.0), t); nb2 = count(<(2.0), t); nb3 = count(<(3.0), t)
    n28 = count(x -> 2.0 <= x <= 8.0, t); na8 = count(>(8.0), t)
    n_pre_peak = isfinite(tpk) ? count(<(tpk), t) : 0
    n_post_2tmax = isfinite(tpk) && tpk > 0 ? count(>(2.0 * tpk), t) : 0

    # Régime de dose : lu sur les sujets, pas sur une étiquette de scénario.
    doses = unique(round.([s.dose for s in subjects], digits=6))
    n_dose_levels = length(doses)
    # `n_ss > 1` = doses superposées (état d'équilibre) ⟹ multidose, même si une seule ligne de dose
    # est codée dans le CSV.
    multidose = any(s -> s.n_ss > 1 || s.ii > 0, subjects)
    n_dose_events = mean([max(s.n_ss, 1) for s in subjects])
    n_dose_rows = ns * n_dose_events
    uniq_t = length(unique(round.(t, digits=6)))

    return Dict{String,Any}(
        # ── comptes de fenêtres, MESURÉS ──
        "n_obs_before_1h_proxy" => nb1,
        "n_obs_before_2h_proxy" => nb2,
        "n_obs_before_3h_proxy" => nb3,
        "n_obs_2_8h_proxy"      => n28,
        "n_obs_after_8h_proxy"  => na8,
        "frac_obs_before_2h_proxy" => nb2 / n,
        "frac_obs_after_8h_proxy"  => na8 / n,
        "has_absorption_window_proxy"   => Int(nb2 >= 2),
        "has_distribution_window_proxy" => Int(n28 >= 2),
        "has_terminal_window_proxy"     => Int(na8 >= 2),
        # ── qualificatifs de design, déduits de la DENSITÉ ──
        "design_absorption_informative_proxy" => Int(n_pre_peak / max(ns, 1) >= 2.0),
        "design_absorption_dense_proxy"  => Int(nb2 / max(ns, 1) >= 3.0),
        "design_absorption_hourly_proxy" => Int(1.0 <= nb2 / max(ns, 1) < 3.0),
        "design_sparse_proxy"            => Int(per <= 5.0),
        "design_late_only_proxy"         => Int(nb2 == 0),
        "design_rich_proxy"              => Int(per >= 8.0),
        "design_realistic_jittered_proxy" => Int(uniq_t / n > 0.5),
        # ── régime de dose ──
        "design_multidose_proxy"      => Int(multidose),
        "design_single_dose_proxy"    => Int(!multidose),
        "design_multilevel_dose_proxy" => Int(n_dose_levels > 1),
        "dose_levels_count_proxy"     => n_dose_levels,
        "n_dose_rows_log1p"           => log1p(n_dose_rows),
        "n_obs_per_dose_event_proxy"  => n / max(n_dose_events, 1.0),
        "subjects_per_dose_log1p"     => log1p(ns / max(n_dose_levels, 1)),
        # ── tailles ──
        "n_observations"      => n,
        "n_observations_log1p" => log1p(n),
        "n_subjects"          => ns,
        "n_obs_per_subject"   => per,
        # ── variantes RELATIVES, invariantes d'unité de temps ──
        "rel_n_obs_pre_peak_per_subject"    => n_pre_peak / max(ns, 1),
        "rel_n_obs_after_2tmax_per_subject" => n_post_2tmax / max(ns, 1),
        "rel_observation_span_over_tmax"    => isfinite(tpk) && tpk > 0 ? maximum(t) / tpk : NaN,
        "rel_frac_obs_pre_peak"             => n_pre_peak / n,
        "median_tmax"         => tpk,
        "observation_horizon" => maximum(t))
end

"""Pente OLS de `y` sur `x`, NaN si `x` est dégénéré (pas de variance ⟹ pente non définie)."""
function _ols_slope(x::Vector{Float64}, y::Vector{Float64})
    n = length(x)
    n < 3 && return NaN
    mx, my = mean(x), mean(y)
    sxx = sum((x .- mx) .^ 2)
    sxx <= 0 && return NaN
    return sum((x .- mx) .* (y .- my)) / sxx
end

"""Le reste du contrat de features de l'adjudicateur, dérivé de `SAEMResultG`.

`omega_matrix_max_abs_corr` est émis à **0.0 CONSTANT et documenté** : Ω est diagonale par
construction dans ce moteur. L'émettre comme un vrai diagnostic donnerait une feature morte à
l'adjudicateur (variance nulle) tout en laissant croire qu'une corrélation inter-η a été testée.

`sigma_median`/`sigma_max` ont une **sémantique dégradée** : le contrat R attend une matrice de
résiduels, le moteur Julia n'a que deux scalaires (s_add, s_prop) — donc médiane = min et
max = max sur une paire. À ne pas interpréter comme la statistique R du même nom."""
function fit_feature_row_g(subjects, m::PKStructModel, res::SAEMResultG, cm::CovModelG;
                           sc::Union{Nothing,Dict{String,Any}}=nothing)
    np = length(m.params); K = cm.K
    card = sc === nothing ? scorecard_g(subjects, m, res, cm; dbic=NaN) : sc
    all_rse = filter(isfinite, res.rse)
    cv = isempty(res.omega) ? Float64[] : sqrt.(max.(res.omega, 0.0)) .* 100
    # k du BIC/AIC : structurels + covariables + η actifs + σ. Sans lui l'AIC n'est pas
    # reproductible hors du fit (le nombre d'η actifs n'est pas déductible de `params`).
    n_par = np + K + count(>(1e-10), res.omega) + res.sigma_npar

    d = Dict{String,Any}(
        "objective"                => res.ofv_marginal,
        "logLik"                   => -res.ofv_marginal / 2,
        "BIC"                      => res.bic_marginal,
        "AIC"                      => res.ofv_marginal + 2 * n_par,
        "n_par"                    => n_par,
        "n_observations"           => res.n_obs,
        "n_subjects"               => length(subjects),
        "rse_max_pct"              => card["max_rse_pct"],
        "rse_median_pct"           => isempty(all_rse) ? NaN : median(all_rse),
        "n_rse_gt50"               => card["n_rse_over_50"],
        "n_rse_gt100"              => count(>(100.0), all_rse),
        "core_rse_pct"             => (x -> x === missing ? NaN : x)(_core_max_rse(m, res)),
        "omega_diag_max"           => isempty(res.omega) ? NaN : maximum(res.omega),
        "omega_cv_median_pct"      => isempty(cv) ? NaN : median(cv),
        "omega_cv_max_pct"         => isempty(cv) ? NaN : maximum(cv),
        "n_omega_cv_gt100"         => count(>(100.0), cv),
        "n_omega_cv_gt150"         => count(>(150.0), cv),
        "n_omega_cv_gt200"         => count(>(200.0), cv),
        "omega_matrix_pd"          => Int(all(>(0.0), res.omega)),
        "omega_matrix_min_eigen"   => isempty(res.omega) ? NaN : minimum(res.omega),
        "omega_matrix_max_abs_corr" => 0.0,          # Ω diagonale par construction — cf. docstring
        "covariance_max_abs_corr"  => res.max_abs_corr,
        "fim_cond"                 => res.fim_cond,
        # La covariance n'est pas retournée par `fisher_se_g` ; `fim_cond` fini est le proxy
        # disponible de sa définie-positivité (une FIM inversible et bien conditionnée donne une
        # covariance PD). À remplacer par le vrai test dès que `fisher_se_g` renverra `cov`.
        "covariance_pd"            => Int(isfinite(res.fim_cond) && res.fim_cond < 1e10),
        "sigma_median"             => min(res.s_add, res.s_prop),
        "sigma_max"                => max(res.s_add, res.s_prop),
        "sigma_prop"               => res.s_prop,
        "sigma_add"                => res.s_add,
        "sigma_npar"               => res.sigma_npar,
        "residual_error_model"     => String(res.err_model),
        "iwres_frac_within_2"      => card["iwres_frac_within_2"],
        "iwres_mean_bias"          => card["iwres_mean_bias"],
        "frac_shrinkage_under_30"  => card["frac_shrinkage_under_30"],
        "mh_acceptance"            => res.acceptance,
        "converged"                => Int(res.converged),
    )
    merge!(d, cwres_diagnostics_g(subjects, m, res, cm))
    return d
end

# ─────────────────────────────────────────────────────────────────────────────
# LES DEUX FAMILLES QUE LES CONSOMMATEURS TRANSPORTENT, DÉCLARÉES UNE SEULE FOIS.
#
# POURQUOI ICI ET PAS TROIS FOIS. Ce dépôt a payé la même faute de forme trois fois : une famille de
# champs transportée CHAMP PAR CHAMP finit par en perdre un, en silence, et le consommateur lit un
# `missing` qu'il ne distingue pas d'un zéro. `dosing_fallback_rate_m1` ajouté au noyau et pas à la
# ligne (le commentaire de `kb_fit_dataset.jl` le consigne), `concentration_units` passé par un seul
# des deux producteurs de manifeste (CLAUDE.md), et le 2026-10-25 `ss_appels` / `ss_non_converges`
# qui n'arrivaient dans AUCUNE ligne de KB alors que le corpus les portait. Ces deux tuples sont donc
# la SOURCE UNIQUE pour tout nouveau consommateur, et `tests/test_pillar_b_steady_state_stage_
# transport.py` vérifie que chacun de leurs membres est bien PUBLIÉ par le noyau — un nom périmé ou
# mal orthographié transporterait un `missing` pour toujours sans que rien ne devienne rouge.
#
# `ss_portee` n'est pas un compteur : c'est la clé qui NOMME ce que couvre `ss_appels` sur le chemin
# qui a produit la ligne (`_fit_saem_iov` remet à zéro à son entrée et jamais ensuite, donc tout
# l'ajustement ; `fit_saem` remet à zéro avant la marginale, donc la marginale et ce qui la suit).
# Elle voyage avec la famille parce qu'un compte sans sa portée n'est pas lisible.
# ─────────────────────────────────────────────────────────────────────────────

"""Les compteurs du point fixe d'équilibre, PAR ÉTAGE, plus la portée de la clé historique.

⚠️ Les trois premiers décrivent la MARGINALE plus la FIM, au θ FINAL — pas le pas E : mesuré le
2026-10-25 (job 1701032), `reset_ss_compteurs!()` est appelé après la boucle SAEM et juste avant
`_marginal_objective`, donc les appels du pas E sont EFFACÉS avant publication. Ce sont les clés en
`_pas_e` qui portent la boucle, et sans elles le coût d'équilibre du pas E est invisible dans chaque
ligne produite."""
const CHAMPS_SS_PAR_ETAGE = ("ss_appels", "ss_non_converges", "ss_cycles_par_appel",
                             "ss_appels_pas_e", "ss_non_converges_pas_e",
                             "ss_cycles_par_appel_pas_e", "ss_appels_marginal",
                             "ss_non_converges_marginal", "ss_portee")

"""La QUALITÉ des modes conditionnels — la distribution du gradient, pas seulement le compte.

⚠️ Le COMPTE seul est muet, et c'est mesuré (18/10, base F3, 99 sujets) : à deux plafonds de Newton
le compte de non-convergés vaut 68/99 dans les deux cas, tandis que `max|g|∞` passe de 0,206 à
9,95e-05. Un BIC calculé à des modes que Newton n'a pas atteints n'est pas comparable à un BIC
calculé à des modes atteints, et l'adjudicateur doit pouvoir le lire sur la ligne."""
const CHAMPS_QUALITE_MODES = ("marginal_grad_inf_median", "marginal_grad_inf_q90",
                              "marginal_grad_inf_max", "marginal_modes_not_converged",
                              "marginal_n_subjects", "marginal_newton_cap", "marginal_truncated",
                              "marginal_modes_au_dessus_1e4", "marginal_modes_au_dessus_1e2",
                              "marginal_n_grads_finis")

"""Les deux familles ci-dessus, tirées des diagnostics NATIFS d'un ajustement et préfixées `base_`,
pour entrer dans `ModelState.base_fit_diagnostics`.

POURQUOI UNE FONCTION ET PAS UNE BOUCLE SUR PLACE : `base_fit_diagnostics` est recopié tel quel par
`m1_enriched_features` dans `M1_features.json`, le vecteur que le réentraînement lira. Un champ
oublié ici est un champ que le KB ne portera jamais, et c'est la faute de forme que ce dépôt a payée
trois fois. Le préfixe `base_` est celui que M1 attend (les provenances y sont séparées par
`prof_`, `nca_`, `base_`) et qu'il n'ajoute donc pas une seconde fois.

Une clé que le moteur ne publie pas rend `nothing` — et non 0, qui se lirait comme une mesure. Un
moteur sans diagnostics natifs (nlmixr2) rend donc la famille entière à `nothing` plutôt que de
faire échouer l'étape."""
function diagnostics_etage_base(fit)
    d = (fit !== nothing && hasproperty(fit, :native) && fit.native !== nothing &&
         hasproperty(fit.native, :diagnostics)) ? fit.native.diagnostics : Dict{String,Any}()
    out = Dict{String,Any}()
    for c in (CHAMPS_SS_PAR_ETAGE..., CHAMPS_QUALITE_MODES...)
        out["base_" * c] = get(d, c, nothing)
    end
    return out
end

"""Les STATUTS d'inférence que le noyau publie au PREMIER NIVEAU de ses diagnostics, et qui
qualifient les erreurs-types avant qu'on les lise.

⚠️ SANS EUX, UNE RSE N'EST PAS UNE MESURE. Mesuré le 2026-10-26 sur théophylline : `rse_sigma_add`
et `rse_sigma_prop` sortent IDENTIQUES (131,63 % en M2, 129,92 % en M3) parce que `_sigma_inference`
calcule `se = values .* se_log` puis `rse = 100·se/|values|` — la valeur du paramètre S'ANNULE, donc
chaque RSE vaut exactement `100 × se_log[i]`, l'erreur-type sur l'échelle log. Les deux ne peuvent
être égales que si la covariance log est ISOTROPE, ce que produit `vals = max.(eig.values, floor)`
quand les valeurs propres sont rabattues au plancher. Le statut — `projected_spd` contre
`approx_hessian` — est donc la SEULE chose qui distingue une erreur-type mesurée d'un artefact de
hessienne dégénérée, et il n'atteignait l'état NULLE PART.

`fim_condition_number` arrive déjà par la ligne de traits ; c'est son STATUT qui manquait. La famille
voyage en bloc : un nombre de conditionnement sans le statut qui dit si la FIM a été ridgée ne permet
pas de juger « définie positive sans ridge »."""
const CHAMPS_STATUT_INFERENCE = ("sigma_inference_status", "omega_inference_status",
                                 "covariance_status")

"""Le nombre de CHAÎNES et le nombre de GRAINES réellement payés par un ajustement.

⚠️ CES DEUX CHAMPS ONT DEUX MAISONS, et c'est pour cela qu'ils forment une famille déclarée :
`saem_n_chaines` est publié par le NOYAU (les deux chemins) et `saem_n_graines` par l'ADAPTATEUR,
qui seul connaît le multistart. Un lecteur qui verrait K = 5 sans savoir combien de graines l'ont
accompagné ne pourrait ni refaire le coût ni comparer deux lignes.

⚠️ ET ILS N'ATTEIGNAIENT AUCUNE LIGNE : mesuré le 2026-10-26 par le couloir MetaPK juste après
l'adoption, `saem_n` ne figurait dans AUCUN des trois écrivains (`kb_fit_dataset.jl`, `estimate.jl`,
`fits.py`), et le noyau ne journalise pas K non plus. Conséquence qu'ils ont nommée : une analyse de
coût aurait INFÉRÉ K = ⌈min_sujets / N⌉ au lieu de le LIRE — c'est-à-dire aurait mesuré la règle
qu'elle teste au lieu de son application. C'est exactement la faute de forme que ce fichier combat,
commise par moi le jour même où je la corrigeais pour trois autres familles.

Une valeur ABSENTE rend `missing`, jamais 0 : un noyau antérieur ne publie pas ces clés, et 0 chaîne
n'existe pas."""
const CHAMPS_K_CHAINES = ("saem_n_chaines", "saem_n_graines")
