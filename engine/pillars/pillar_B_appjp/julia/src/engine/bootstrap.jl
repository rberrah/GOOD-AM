# ─────────────────────────────────────────────────────────────────────────────
# engine/bootstrap.jl — STABILITÉ BOOTSTRAP, à travers le contrat de moteur.
#
# POURQUOI CE FICHIER EXISTE
# `bootstrap_stability_g` (stages.jl) ne sait travailler que sur un `SAEMResultG`, c'est-à-dire sur
# le moteur legacy. Le pipeline par étapes tourne en `saemude` : il exportait donc
# `"bootstrap_stability" => nothing` en dur (m10_export.jl), et ce `nothing` n'était pas inerte.
#
# Le Pilier C lit ce champ pour décider s'il ÉLÈVE le modèle parallèle (le prior de forme XGBoost)
# au-dessus du choix BIC :
#
#     par_conv = float((stab.get("parallel") or {}).get("convergence_rate") or 0.0)
#     if xgb_struct and xgb_struct != bic_pick and par_conv >= 0.8:   # engine.py:104
#
# Sans bootstrap, `par_conv` vaut 0.0, la condition est TOUJOURS fausse, et le modèle parallèle ne
# peut JAMAIS être promu. Autrement dit l'invariant « BIC must not be the sole criterion » était
# désactivé en silence — non pas débattu, juste privé de la mesure dont il dépend.
#
# CE QUI EST MESURÉ, ET CE QUI NE L'EST PAS
# Le rééchantillonnage est fait AU NIVEAU DU SUJET (tirage avec remise de N sujets parmi N) : en
# NLME le sujet est l'unité d'indépendance, rééchantillonner des observations casserait la
# corrélation intra-individuelle et sous-estimerait la dispersion.
#
# ⚠️ `cv_pct` n'est PAS une erreur-type bootstrap tant que `screen=true`. Les réajustements sont
# volontairement courts (`_screen_opts` : burn-in et convergence tronqués, comme le faisait le
# legacy) pour que 20 refits restent payables. Ce raccourci ajoute du bruit d'OPTIMISATION à la
# dispersion d'ÉCHANTILLONNAGE : le chiffre est un indicateur de STABILITÉ, pas une incertitude
# opposable. `convergence_rate` — la seule quantité que le Pilier C lit — reste, lui, exactement ce
# qu'il prétend être : la fraction de rééchantillons sur lesquels le modèle converge.
# Passer `screen=false` rend les refits complets et `cv_pct` interprétable comme un CV bootstrap.
#
# POURQUOI PAS DANS `adapter.jl`
# Même raison que les CWRES : cette quantité se calcule ENTIÈREMENT à travers `engine_fit`, donc
# elle est disponible sur les DEUX moteurs le jour où elle est écrite, sans toucher au noyau
# d'aucun des deux. Fichier séparé pour que le contrat reste lisible.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

"""Les indices de rééchantillonnage, tirés UNE FOIS et réutilisés pour toutes les structures.

C'est délibéré et ce n'est pas un détail d'implémentation : comparer la stabilité du modèle primaire
et celle du modèle parallèle sur des rééchantillons DIFFÉRENTS mesurerait en partie l'écart entre
deux tirages. Sur les mêmes rééchantillons la comparaison est APPARIÉE, donc la différence de taux
de convergence porte sur les structures et non sur le hasard — et c'est bien une différence entre
structures que le Pilier C interprète (seuil 0,8)."""
function bootstrap_resamples(n_subjects::Int, n_boot::Int; seed::Int=2026)
    rng = MersenneTwister(seed + 13)
    return [rand(rng, 1:n_subjects, n_subjects) for _ in 1:n_boot]
end

"""Stabilité bootstrap d'UNE structure, via le contrat de moteur (donc les deux moteurs).

Renvoie la même forme que `bootstrap_stability_g` — le Pilier C et le manifeste B→C ne voient donc
aucune différence selon le moteur qui l'a produite :
`Dict("model", "n_boot", "n_converged", "convergence_rate", "theta_bootstrap" => param => (median, cv_pct))`.

`iiv_mask` doit être celui du modèle retenu : rééchantillonner un modèle dont on aurait relâché les
η ne mesurerait pas la stabilité du modèle qu'on exporte."""
function bootstrap_stability_engine(engine::PKEngine, structure::AbstractString, subjects,
                                    init_overrides; opts, resamples::Vector{Vector{Int}},
                                    iiv_mask::Union{AbstractVector{Bool},Nothing}=nothing,
                                    residual_error::Symbol=:combined,
                                    screen::Bool=true)
    m = PK_MODELS[String(structure)]
    np = length(m.params)
    fit_opts = screen ? _screen_opts(opts) : opts
    thetas = [Float64[] for _ in 1:np]
    n_conv = 0
    n_failed = 0

    for idx in resamples
        bs = subjects[idx]
        f = try
            engine_fit(engine, structure, bs, init_overrides;
                       opts=fit_opts, iiv_mask=iiv_mask, compute_se=false,
                       n_perturb=0, residual_error=residual_error)
        catch err
            n_failed += 1
            nothing
        end
        f === nothing && continue
        f.converged && (n_conv += 1)
        # On empile le θ de TOUS les réajustements aboutis, convergés ou non — c'est ce que fait le
        # legacy, et retenir les seuls convergés biaiserait la dispersion vers le bas (on ne garderait
        # que les rééchantillons faciles).
        for p in 1:np
            p <= length(f.theta) && isfinite(f.theta[p]) && push!(thetas[p], f.theta[p])
        end
    end

    pstats = Dict{String,Any}()
    for p in 1:np
        v = thetas[p]
        isempty(v) && continue
        mu = mean(v)
        pstats[m.params[p]] = Dict{String,Any}(
            "median" => round(median(v), digits=3),
            "cv_pct" => round(100 * std(v) / max(abs(mu), 1e-9), digits=1),
            "n" => length(v))
    end

    n_boot = length(resamples)
    d = Dict{String,Any}(
        "model" => String(structure),
        "n_boot" => n_boot,
        "n_converged" => n_conv,
        "convergence_rate" => round(n_conv / max(n_boot, 1), digits=3),
        "n_failed" => n_failed,
        "theta_bootstrap" => pstats,
        # Sans cette clé, un lecteur en aval prendrait `cv_pct` pour une erreur-type bootstrap.
        "screened_fits" => screen,
        "cv_interpretable_as_se" => !screen)
    return d
end

"""Stabilité du modèle PRIMAIRE et du modèle PARALLÈLE, sur les MÊMES rééchantillons.

Forme de sortie attendue par `pkdt.pillar_c.reconciliation.engine.structural_decision` :
`Dict("primary" => ..., "parallel" => ...)`. La clé `"parallel"` est absente s'il n'y a pas de
modèle parallèle — et son absence vaut alors 0.0 côté C, ce qui est le comportement correct : pas
de mesure, pas de promotion."""
function bootstrap_stability_models(engine::PKEngine, subjects, init_overrides;
                                    opts, primary::AbstractString, parallel::AbstractString="",
                                    iiv_mask::Union{AbstractVector{Bool},Nothing}=nothing,
                                    residual_error::Symbol=:combined,
                                    n_boot::Int=20, screen::Bool=true)
    n_boot <= 0 && return Dict{String,Any}()
    resamples = bootstrap_resamples(length(subjects), n_boot; seed=opts.seed)
    out = Dict{String,Any}()
    out["primary"] = bootstrap_stability_engine(engine, primary, subjects, init_overrides;
                                                opts=opts, resamples=resamples, iiv_mask=iiv_mask,
                                                residual_error=residual_error, screen=screen)
    if !isempty(String(parallel)) && String(parallel) != String(primary)
        # ⚠️ PAS d'`iiv_mask` du primaire ici : le modèle parallèle a sa propre liste de paramètres
        # (2cmt n'a pas les mêmes que 1cmt), un masque de la mauvaise longueur ferait échouer le fit.
        out["parallel"] = bootstrap_stability_engine(engine, parallel, subjects, init_overrides;
                                                     opts=opts, resamples=resamples,
                                                     residual_error=residual_error, screen=screen)
    end
    return out
end
