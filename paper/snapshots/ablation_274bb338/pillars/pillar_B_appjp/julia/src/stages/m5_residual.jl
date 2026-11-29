# ─────────────────────────────────────────────────────────────────────────────
# M5 — MODÈLE D'ERREUR RÉSIDUELLE : additif / proportionnel / combiné.
#
# CE QUE M5 DÉCIDE. La forme du bruit d'observation, arbitrée en deux temps :
#   1. la FORME est lue sur les résidus — régression de |résidu| sur la prédiction :
#        pente ≈ 0, ordonnée > 0  → l'erreur ne croît pas avec la concentration → ADDITIF
#        ordonnée ≈ 0, pente > 0  → l'erreur croît proportionnellement          → PROPORTIONNEL
#        les deux > 0             → les deux régimes coexistent                 → COMBINÉ
#      C'est la lecture pharmacologique, et elle est toujours rapportée ;
#   2. le BIC arbitre entre les trois ajustements par maximum de vraisemblance, de sorte qu'une forme
#      lue sur des résidus bruités ne peut pas à elle seule imposer un modèle que la vraisemblance
#      rejette.
#
# POURQUOI M5 EST MIGRÉE EN PREMIER (avant M4 et M3)
# C'est l'étape la plus AUTONOME : elle ne dépend que du fit courant, ne touche ni à la structure ni
# aux covariables, et — c'est décisif — **son ΔBIC compare des modèles à niveau d'IIV CONSTANT**.
# Elle échappe donc à E11 (« la vraisemblance marginale dégénère quand l'IIV est réduite »), qui
# bloque M4 puisque le critère de retrait d'un η *est* un ΔBIC entre deux niveaux d'IIV.
#
# LE DÉFAUT HISTORIQUE, ET SA CORRECTION
# `select_residual_error_g` choisissait la forme mais le modèle n'était **jamais réajusté** : les
# paramètres finaux, les GOF, la FIM/RSE et le BIC restaient ceux du fit précédent, et le BIC de
# Laplace ne comptait qu'UN paramètre d'erreur même en modèle combiné, qui en a deux. L'erreur
# résiduelle déclarée dans le manifeste n'était donc pas celle du modèle ajusté (défaut H1 de
# l'audit). `refit_residual_error_final_g` et le champ `sigma_npar` de `SAEMResultG` le corrigent ;
# M5 les appelle et **vérifie que le refit a bien eu lieu** avant de mettre l'état à jour.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

"""M5 — choisit le modèle d'erreur résiduelle ET réajuste le modèle avec.

Sans le refit, tout ce qui suit (RSE, GOF, ΔBIC des covariables) porterait sur un modèle dont
l'erreur résiduelle n'est pas celle qu'on annonce."""
function run_m5(s::ModelState, subjects; opts, engine::PKEngine=engine_from_name(s.engine),
                df=nothing, kept_ids::Vector{String}=String[])
    isempty(s.structure) && error("M5 : aucune structure — M2 doit avoir tourné")
    m = PK_MODELS[s.structure]

    # ── UNE FORME IMPOSÉE NE SE RE-CHOISIT PAS ────────────────────────────────────────────────────
    # `--residual-error` déclare la forme ; cette étape la CHOISIRAIT par BIC. Les deux ensemble
    # donnent une campagne qui annonce valider une spécification et qui en retient une autre —
    # exactement ce que `--covariates` évite côté covariables. On sort donc sans rien re-choisir, et
    # l'état garde `imposed` : le manifeste dira que cette forme n'est pas un résultat de criblage.
    #
    # ⚠️ ON NE RÉAJUSTE PAS NON PLUS « pour vérifier ». M2, M3 et M6 ont déjà ajusté SOUS cette
    # forme, puisque le CLI la pose avant toute étape ; l'état porte donc déjà le modèle sous
    # l'erreur demandée. Un réajustement ici ne changerait pas la forme et coûterait un SAEM entier.
    if lowercase(strip(s.residual_error_origin)) == "imposed"
        record!(s, "M5", "erreur résiduelle IMPOSÉE (« $(s.residual_error) ») — aucune sélection",
                "none";
                details=Dict{String,Any}(
                    "residual_error_origin" => "imposed",
                    "pourquoi" => ("la forme a été déclarée par `--residual-error` ; la choisir " *
                                   "par BIC contredirait la déclaration"),
                    "formes_non_comparees" => ["additive", "proportional", "combined"],
                    "sigma_add" => s.sigma_add, "sigma_prop" => s.sigma_prop))
        println("[M5] erreur résiduelle IMPOSÉE : $(s.residual_error) — aucune sélection, " *
                "aucun réajustement (M2/M3/M6 ont déjà ajusté sous cette forme)")
        s.stage = "M5"
        return s
    end

    # Reconstruire le fit courant depuis l'état. Tant que M3/M4 ne sont pas migrées, le modèle de
    # covariables est vide : on le dit explicitement plutôt que de le supposer.
    cm = empty_covmodel_g(length(subjects))
    # ⚠️ LE MODÈLE DE COVARIABLES DOIT ÊTRE REPORTÉ SUR LES TROIS AJUSTEMENTS.
    #
    # Cette étape choisit la forme de l'erreur résiduelle en comparant trois ajustements du MÊME
    # modèle. Si les covariables retenues par M3 et M6 n'y sont pas, les trois portent un modèle
    # DIFFÉRENT de celui que le pilier a construit — et le BIC qui les départage compare autre
    # chose. Un garde-fou refusait autrefois de tourner quand des covariables existaient, du temps
    # où M3 n'était pas migrée ; M3 l'est, et le garde-fou bloquait désormais tout jeu ayant une
    # covariable retenue.
    cov_eff, cov_map = _m5_covariate_model(s, df, kept_ids)

    if engine isa SaemUDEEngine
        return run_m5_saemude(s, subjects, m; opts=opts, engine=engine, cm=cm,
                              cov_eff=cov_eff, cov_map=cov_map)
    end
    isempty(s.covariates) ||
        error("M5 (legacy) : des covariables sont présentes mais le chemin legacy ne sait pas les " *
              "reconstruire — employer le moteur saemude.")

    fit = engine_fit(engine, s.structure, subjects, _init_from_state(s);
                     opts=opts, iiv_mask=isempty(s.iiv_mask) ? nothing : s.iiv_mask)
    fit === nothing && error("M5 : impossible de réajuster « $(s.structure) » depuis l'état")
    res = fit.native

    # 1) FORME lue sur les résidus, puis BIC entre les trois ajustements ML.
    err_model, s_add, s_prop, trace = select_residual_error_g(subjects, m, res, cm)
    isempty(trace) || CSV.write(joinpath(s.outdir, "M5_residual_error.csv"), trace)

    # 2) RÉINJECTION — sans elle, le modèle final ne porte pas l'erreur qu'on lui attribue.
    res_fin, refitted = refit_residual_error_final_g(subjects, m, res, cm;
                                                     opts=opts, err_model=err_model)
    if !refitted && err_model !== res.err_model
        push!(s.warnings, "M5 : le refit avec « $err_model » a échoué — le modèle conserve " *
                          "« $(res.err_model) ». Ne pas rapporter $err_model comme erreur du modèle.")
        err_model = res_fin.err_model
    end

    # Le ΔBIC n'est valable que parce que les deux ajustements partagent le même niveau d'IIV, la
    # même structure et les mêmes données — la comparabilité est vérifiée, pas supposée.
    dbic = res_fin.bic_marginal - res.bic_marginal

    prev_err = s.residual_error
    s.residual_error = String(err_model)
    # La forme vient d'être CHOISIE par BIC entre les trois ajustements : l'origine cesse d'être
    # `not_decided`, qui n'était qu'un aveu que personne n'avait tranché.
    s.residual_error_origin = "discovered"
    s.sigma_add = res_fin.s_add
    s.sigma_prop = res_fin.s_prop
    s.theta = copy(res_fin.theta_pop); s.omega = copy(res_fin.omega)
    s.rse_pct = isempty(res_fin.rse) ? Float64[] : Vector{Float64}(res_fin.rse)
    s.bic = res_fin.bic_marginal; s.ofv = res_fin.ofv_marginal
    s.converged = res_fin.converged
    # LES MODES, APRÈS σ ET θ (V17-7) : la clé des modes porte θ, Ω, σ et la spécification, donc
    # l'appel doit venir quand les quatre sont posés. Un appel trop tôt keyerait sur un point
    # incomplet — et `poser_modes!` le refuserait, ce qui serait correct mais muet.
    s.verification["modes_poses"] = "M5 : " * poser_modes!(s, res_fin, subjects)
    appliquer_diagnostics!(s, fit_feature_row_g(subjects, m, res_fin, cm), res_fin)

    record!(s, "M5", "erreur résiduelle : $prev_err → $(s.residual_error)" *
            (refitted ? " (modèle réajusté)" : " (inchangée)"), "bic";
            delta_bic=round(dbic, digits=2),
            details=Dict{String,Any}(
                "forme_lue_sur_residus" => isempty(trace) ? "non calculable" : string(trace[1, 1]),
                "refit_effectue" => refitted,
                "sigma_add" => res_fin.s_add, "sigma_prop" => res_fin.s_prop,
                "sigma_npar" => hasproperty(res_fin, :sigma_npar) ? res_fin.sigma_npar : 1,
                "niveau_iiv" => count(s.iiv_mask),
                "convergé" => res_fin.converged))
    save_state(s)
    return s
end

"""Reconstruit les effets de covariables de l'état et leurs valeurs par sujet.

Les valeurs doivent être TRANSFORMÉES comme elles l'étaient en M3 : c'est la même transformation qui
a produit le β retenu, et en réappliquer une autre déplacerait l'effet sans que rien ne le dise."""
function _m5_covariate_model(s::ModelState, df, kept_ids::Vector{String})
    (isempty(s.covariates) || df === nothing || isempty(kept_ids)) &&
        return (CovariateEffect[], Dict{String,Dict{String,Float64}}())
    eff = CovariateEffect[]
    vals = Dict{String,Dict{String,Float64}}(id => Dict{String,Float64}() for id in kept_ids)
    rows = first_subject_covariates(df, kept_ids)
    for c in s.covariates
        push!(eff, c)
        v, _, _ = transform_covariate(col_as_float(rows, String(c.covariate)))
        for (i, id) in enumerate(kept_ids)
            i <= length(v) && (vals[id][String(c.covariate)] = v[i])
        end
    end
    return (eff, vals)
end

# ── L17 : « MAL ESTIMÉ », DÉFINI AVANT LA MESURE ────────────────────────────────────────────────
# Les trois conditions viennent du propriétaire (relayées par O, protocole 7210ed19) et sont
# pré-enregistrées dans `docs/pillar_b_measurements/L17_M5_preregistrement_2026-10-27.json` : une
# règle dont le seuil s'écrit après la mesure n'est pas une règle.
#   · EFFONDRÉ : sous 1e-3 de SON ÉCHELLE ;
#   · RSE NON FINIE : la Fisher n'a pas rendu d'erreur-type lisible ;
#   · RSE > 50 %.
# L'une suffit.
# ⚠️ L'ÉCHELLE DE σ_add N'EST PAS 1. σ_prop est sans dimension — c'est un CV — donc son échelle est
# 1. σ_add est dans l'unité de la concentration : son échelle est celle des DV, et un seuil ABSOLU
# serait faux, 1e-3 ng/mL et 1e-3 g/L n'étant pas la même chose alors que le pilier tourne sur les
# deux. Lecture confirmée par O le 2026-10-27 avant d'être codée.
const L17_SEUIL_EFFONDRE = 1e-3
const L17_SEUIL_RSE_PCT = 50.0

"""La médiane des DV RETENUS — l'échelle de σ_add. Vide ⇒ `NaN`, et la règle s'abstient alors.

⚠️ CE SONT LES `Subject` DU PILIER, PAS LES `SubjectData` DU NOYAU. Ma première version lisait
`s.observations` et `o.censored` — la forme du NOYAU — et aurait levé « type Subject has no field
observations » à l'exécution de M5, sur CHAQUE run. Le `Subject` du pilier porte `times` et `y`
(base_utils.jl), et `load_subjects` y a DÉJÀ appliqué `observation_retenue` (le même prédicat que le
noyau) : `y` ne contient donc que les observations retenues, finies et strictement positives. Le
filtre ci-dessous est redondant et explicite, il ne corrige rien.

Et l'échelle est la bonne : `y` porte le `dv_scale` du run, et le σ_add de l'ajustement est dans ces
mêmes unités mises à l'échelle — les comparer sans ça mélangerait deux unités."""
function _l17_echelle_sigma_add(subjects)::Float64
    v = Float64[]
    for s in subjects
        for y in getfield(s, :y)
            isfinite(y) && y > 0 && push!(v, y)
        end
    end
    return isempty(v) ? NaN : median(v)
end

const L17_SEUIL_PART_NEGLIGEABLE = 0.05

"""    l17_arbitre(adm_red, adm_comb, b_red, b_comb) -> (garde_ok, clause)

L'ARBITRAGE DE LA GARDE L17, SYMÉTRIQUE — la règle du propriétaire du 2026-10-26.

Extrait de `run_m5` le 2026-10-29 pour une raison précise : cette décision est un levier PUR (une
fonction de deux booléens et de deux nombres) et un levier pur se juge AU BIT, sur des cas écrits.
Tant qu'elle vivait dans l'étage, la vérifier demandait deux ajustements SAEM par cas, et c'est
pourquoi son asymétrie a vécu deux jours sans être vue.

Les trois clauses :
  · `adm_red != adm_comb` (XOR) — une SEULE forme est admissible : elle est retenue, quel que soit
    son BIC. On ne publie pas un modèle dont la vraisemblance est indéfinie parce qu'il gagne des
    points (décision du 2026-10-26) ;
  · sinon, si les deux BIC sont finis, le BIC arbitre et la réduite gagne sur `b_red <= b_comb`.
    L'égalité exacte donne la réduction : parcimonie assumée, écrite parce qu'un critère formulé
    « pas pire » est franchi par l'égalité ;
  · sinon, aucune comparaison n'existe : la combinée est conservée, et ce n'est pas un verdict sur
    les formes.
"""
function l17_arbitre(adm_red::Bool, adm_comb::Bool, b_red::Real, b_comb::Real)
    adm_red != adm_comb && return (adm_red, "une_seule_admissible")
    (isfinite(b_comb) && isfinite(b_red)) || return (false, "bic_non_fini")
    return (b_red <= b_comb, "le_bic_arbitre")
end

"""Les PARTS de variance résiduelle des deux composantes, à la prédiction médiane `c_med`.

⚠️ QUATRIÈME CONDITION, amendement d'O du 2026-10-29. Les trois premières portent sur la QUALITÉ
d'estimation d'un σ ; celle-ci porte sur sa PART, et c'est une quantité différente : un terme peut
être parfaitement estimé ET négligeable. Mesuré le 29/10 : sur 15 des 20 jeux additifs purs, AUCUN
σ n'était mal estimé — un ajustement combiné sur données additives estime un petit σ_prop BIEN
déterminé — donc la règle initiale ne déclenchait jamais sur une forme pure (23/60, diagonale portée
entièrement par la ligne « combinée »).

`c_med` est la médiane des DV RETENUS, employée comme PROXY de la prédiction médiane : les
prédictions par observation n'atteignent pas le disque (mesure du 27/10). À la médiane, DV et
prédiction ne diffèrent que du résidu, et la part est un RAPPORT, donc peu sensible à ce décalage.
Le pré-enregistrement déclare ce proxy."""
function _l17_parts_de_variance(sigma_add::Float64, sigma_prop::Float64, c_med::Float64)
    (isfinite(c_med) && c_med > 0 && isfinite(sigma_add) && isfinite(sigma_prop)) ||
        return (NaN, NaN)
    v_prop = (sigma_prop * c_med)^2
    v_add = sigma_add^2
    tot = v_prop + v_add
    tot > 0 || return (NaN, NaN)
    return (v_prop / tot, v_add / tot)
end

"""(mal_estimé, motif) pour un σ. Un motif vide signifie « bien estimé »."""
function _l17_mal_estime(valeur::Float64, rse_pct, echelle::Float64)
    isfinite(echelle) && echelle > 0 || return (false, "")
    if isfinite(valeur) && valeur < L17_SEUIL_EFFONDRE * echelle
        return (true, "effondré ($(valeur) < $(L17_SEUIL_EFFONDRE) × $(echelle))")
    end
    r = rse_pct === missing || rse_pct === nothing ? NaN : Float64(rse_pct)
    isfinite(r) || return (true, "RSE non finie")
    r > L17_SEUIL_RSE_PCT && return (true, "RSE $(round(r, digits=1)) % > $(L17_SEUIL_RSE_PCT) %")
    return (false, "")
end

function run_m5_saemude(s::ModelState, subjects, m::PKStructModel;
                        opts, engine::SaemUDEEngine, cm::CovModelG,
                        cov_eff::Vector{CovariateEffect}=CovariateEffect[],
                        cov_map::AbstractDict=Dict{String,Dict{String,Float64}}())
    init = _init_from_state(s)
    mask = isempty(s.iiv_mask) ? nothing : s.iiv_mask
    rows = NamedTuple[]
    fits = EngineFit[]
    # ── RÈGLE (b) DU PROPRIÉTAIRE, 2026-10-26 ───────────────────────────────────────────────────
    # Cette étape ajustait DÉJÀ les trois modèles d'erreur et choisissait par `argmin(BIC)` SEUL.
    # Deux choses manquaient, et elles changent le choix :
    #   1. LE COMPTE D'OBSERVATIONS À VRAISEMBLANCE INDÉFINIE. Sous erreur proportionnelle, une
    #      prédiction nulle face à une observation non nulle rend la vraisemblance indéfinie ; le
    #      noyau rendait alors un OFV fini de 6,3e11. Un BIC bâti là-dessus n'est pas un BIC, et
    #      l'ORDRE arrêté est : réajuster, LIRE le compte, ne comparer les BIC que s'il est NUL.
    #      Un compte non nul rend le modèle inadmissible SANS que son BIC soit comparé — et on ne
    #      retire JAMAIS une observation pour rendre un modèle admissible.
    #   2. L'ADMISSIBILITÉ. Sur théophylline, `sigma_inference_status = projected_spd` à neuf
    #      étages sur onze (job 1701351) : les deux RSE de σ y sortent identiques à 12 décimales
    #      parce que la covariance log est isotrope. C'est précisément la case où cette règle
    #      engage, et le BIC n'arbitre QU'ENTRE LES ADMISSIBLES.
    # Le compte, l'admissibilité et les motifs sont publiés POUR CHAQUE modèle essayé, pas
    # seulement pour le retenu : sans cela la décision ne se relit pas.
    lignes = Dict{String,Any}[]
    # ── L17 : LA COMBINÉE D'ABORD, PUIS AU PLUS UNE RÉDUCTION ───────────────────────────────────
    # Règle du propriétaire (relayée par O, 2026-10-27) : ajuster la COMBINÉE, puis réduire selon
    # LEQUEL des deux σ est mal estimé, et ne retenir la forme réduite que si son BIC n'est pas
    # pire. Elle REMPLACE l'ajustement systématique des trois formes : on en paye DEUX quand on
    # réduit, UNE sinon, contre trois auparavant.
    # ⚠️ LA GARDE COMPOSE DEUX DÉCISIONS, et la seconde n'est pas dans l'énoncé de la règle.
    # « Son BIC n'est pas pire » suppose deux BIC COMPARABLES — or la décision du 2026-10-26
    # interdit de comparer les BIC dès qu'une observation a une vraisemblance indéfinie, et réserve
    # l'arbitrage aux ADMISSIBLES. Une garde sur le seul BIC pourrait donc retenir une forme réduite
    # dont la vraisemblance est indéfinie, ce que cette décision proscrit. La garde exige donc
    # l'admissibilité ET le BIC : c'est la composition conservatrice des deux règles, et elle est
    # signalée comme telle plutôt que supposée.
    echelle_add = _l17_echelle_sigma_add(subjects)
    formes = Symbol[:combined]
    trace_l17 = Dict{String,Any}("echelle_sigma_add" => isfinite(echelle_add) ? echelle_add : nothing,
                                 "seuil_effondre" => L17_SEUIL_EFFONDRE,
                                 "seuil_rse_pct" => L17_SEUIL_RSE_PCT)
    # ⚠️ `while` INDEXÉ et non `for` : `formes` GRANDIT pendant le parcours (la réduction est
    # décidée après le premier ajustement), et itérer un vecteur qu'on mute est indéfini en Julia.
    i_forme = 1
    while i_forme <= length(formes)
        err = formes[i_forme]
        i_forme += 1
        # ── L29 : L'ÉCHÉANCE DE CANDIDAT, par le point unique (`ajuster_candidat`) ────────────
        # M5 ne bornait RIEN avant le 2026-10-31 — ni l'étage ni le candidat (relevé des deux
        # échéances ce jour-là). Une forme coupée par l'horloge est NON ÉVALUÉE : son BIC n'est pas
        # comparable à celui d'une convergée, et le départage des trois formes se ferait sur un
        # chiffre tronqué. La ligne le DIT, au même endroit et sous la même forme qu'une exception —
        # mais avec un statut DIFFÉRENT, parce qu'une coupure et une exception ne se décident pas
        # pareil en aval (`resume_campagne.py` dérive `non_lisible_budget` de la première).
        fit, _coupe_f, _motif_f, _ = ajuster_candidat(etage="M5", quoi="la forme « $(err) »") do
            engine_fit(engine, s.structure, subjects, init; opts=opts, iiv_mask=mask,
                       residual_error=err, covariate_effects=cov_eff,
                       subject_covariates=cov_map, source_dataset=s.dataset,
                       source_dv_scale=s.dv_scale)
        end
        if fit === nothing
            push!(rows, (residual_error=String(err),
                         status=_coupe_f ? "not_evaluated_within_budget" : "exception",
                         bic=NaN, sigma_add=NaN, sigma_prop=NaN, converged=false,
                         n_indefinies=missing, admissible=missing, motifs="",
                         note=_motif_f))
        end
        if fit !== nothing
            ligne = fit_feature_row_engine(subjects, m, fit, cm)
            v = admissibilite(ligne)
            push!(fits, fit)
            push!(lignes, ligne)
            push!(rows, (residual_error=String(err),
                         status=fit.converged ? "convergé" : "non convergé",
                         bic=fit.bic, sigma_add=fit.sigma_add,
                         sigma_prop=fit.sigma_prop, converged=fit.converged,
                         n_indefinies=get(ligne, "residual_error_undefined_at_zero_prediction",
                                          missing),
                         admissible=v.admissible, motifs=join(v.motifs, " · "),
                         note=""))
            # ── LA DÉCISION L17, prise APRÈS la combinée et UNE SEULE FOIS ───────────────────
            if err === :combined && length(formes) == 1
                add_mal, motif_add = _l17_mal_estime(Float64(fit.sigma_add),
                                                     get(ligne, "rse_sigma_add", missing),
                                                     echelle_add)
                prop_mal, motif_prop = _l17_mal_estime(Float64(fit.sigma_prop),
                                                       get(ligne, "rse_sigma_prop", missing), 1.0)
                trace_l17["sigma_add_mal_estime"] = add_mal
                trace_l17["sigma_add_motif"] = motif_add
                trace_l17["sigma_prop_mal_estime"] = prop_mal
                trace_l17["sigma_prop_motif"] = motif_prop
                # Un SEUL des deux : si les deux le sont, ou aucun, on reste en combinée — réduire
                # sur deux σ douteux ne dit pas lequel était en cause.
                # LA QUATRIEME CONDITION : une composante NEGLIGEABLE declenche aussi.
                part_prop, part_add = _l17_parts_de_variance(Float64(fit.sigma_add),
                                                             Float64(fit.sigma_prop), echelle_add)
                prop_negl = isfinite(part_prop) && part_prop < L17_SEUIL_PART_NEGLIGEABLE
                add_negl = isfinite(part_add) && part_add < L17_SEUIL_PART_NEGLIGEABLE
                trace_l17["part_variance_proportionnelle"] = isfinite(part_prop) ? part_prop : nothing
                trace_l17["part_variance_additive"] = isfinite(part_add) ? part_add : nothing
                trace_l17["seuil_part_negligeable"] = L17_SEUIL_PART_NEGLIGEABLE
                trace_l17["sigma_prop_negligeable"] = prop_negl
                trace_l17["sigma_add_negligeable"] = add_negl
                # Les quatre conditions sont en OU : un sigma est « en cause » s'il est MAL ESTIME
                # ou NEGLIGEABLE. Les deux parts sommant a 1, elles ne peuvent etre negligeables
                # ensemble — mais un sigma mal estime et l'AUTRE negligeable rendent les deux en
                # cause, et on reste alors en combinee.
                add_en_cause = add_mal || add_negl
                prop_en_cause = prop_mal || prop_negl
                reduite = add_en_cause && !prop_en_cause ? :proportional :
                          (prop_en_cause && !add_en_cause ? :additive : nothing)
                trace_l17["forme_reduite_proposee"] = reduite === nothing ? nothing : String(reduite)
                if reduite === nothing
                    trace_l17["pourquoi_aucune_reduction"] =
                        add_en_cause && prop_en_cause ?
                            "les DEUX σ sont en cause (mal estimé ou négligeable) : réduire ne dirait pas lequel" :
                            "aucun σ n'est en cause : ni mal estimé, ni négligeable (parts " *
                            string(round(part_prop, digits=4)) * " / " *
                            string(round(part_add, digits=4)) * ")"
                else
                    push!(formes, reduite)
                end
            end
        end
    end
    # La table est écrite AVANT le test d'échec : quand les trois modèles échouent, c'est elle
    # qui porte les trois raisons. L'écrire après laissait un `error()` muet, sans le moindre
    # indice sur la cause — trois exceptions distinctes s'y confondaient en une seule phrase.
    isempty(rows) || CSV.write(joinpath(s.outdir, "M5_residual_error.csv"), DataFrame(rows))
    isempty(fits) && error(
        "M5/saemude : aucun des trois modèles d'erreur résiduelle n'a pu être ajusté. Raisons : " *
        join([string(r.residual_error, " → ", r.note) for r in rows], " · "))

    i_sel, statut_adm, verdicts = arbitre_par_bic(lignes)

    # ── LA GARDE L17, SYMÉTRIQUE — la règle d'arbitrage du 2026-10-26 ────────────────────────────
    # `arbitre_par_bic` a produit les verdicts d'admissibilité ci-dessus ; la SÉLECTION, elle, suit
    # la règle du propriétaire et non le minimum de BIC :
    #   · si UNE SEULE des deux formes est admissible, elle est retenue — QUEL QUE SOIT son BIC.
    #     On ne publie pas un modèle dont la vraisemblance est indéfinie parce qu'il gagne des
    #     points (décision du 2026-10-26) ;
    #   · si les DEUX le sont, ou si AUCUNE ne l'est, le BIC arbitre, en faveur de la réduite quand
    #     `bic_red <= bic_comb`. L'égalité exacte donne la réduction : choix de parcimonie assumé,
    #     écrit parce qu'un critère formulé « pas pire » est franchi par l'égalité ;
    #   · si un des deux BIC n'est pas fini, aucune comparaison n'existe : la combinée est conservée
    #     et le refus dit que ce n'est PAS un verdict sur les formes.
    #
    # ⚠️ ELLE ÉTAIT ASYMÉTRIQUE JUSQU'AU 2026-10-29, et c'est la mesure qui l'a montré. La version
    # précédente exigeait l'admissibilité de la RÉDUITE sans jamais lire celle de la combinée.
    # Mesuré sur le job 1704353 : 22 des 24 refus portaient ce motif, et dans les 22 cas la forme
    # CONSERVÉE était elle-même inadmissible — 22 sur 22, zéro contre-exemple, le même motif
    # (`rse_effets_fixes > 30`) des deux côtés. La garde exigeait du candidat un critère que le
    # sortant échouait aussi, et le BIC allait dans l'AUTRE sens dans 19 de ces 22, dont 13 où la
    # réduite était la forme VRAIE du corpus. Une clause de qualité appliquée au seul candidat
    # n'arbitre pas entre deux modèles : elle protège le sortant.
    # `apod_drug_08` est le cas témoin, et il tient SOUS LA RÈGLE SYMÉTRIQUE : les deux formes y
    # sont inadmissibles, donc la clause 2 s'applique, donc le BIC arbitre — et la réduite PERD
    # 638,9050 points (1451,8578 contre 812,9528). Le σ_add libre n'y sert pas le MODÈLE, il change
    # le CHEMIN de l'optimiseur (E11). ⚠️ LES CHIFFRES À CITER SONT CEUX DU BRAS DE DÉCOUVERTE.
    # Ce commentaire portait 434,84 points (1718,9351 contre 1284,0924), qui sont ceux du bras
    # `repl_apod_drug_08` — un bras de RÉPLICATION, où la forme d'erreur est IMPOSÉE et où M5 est
    # donc SAUTÉ. Un bras qui ne fait pas tourner l'étage ne peut pas en être le témoin.
    if length(lignes) == 2 && length(fits) == 2
        i_comb = findfirst(i -> fits[i].err_model === :combined, 1:length(fits))
        i_red = findfirst(i -> fits[i].err_model !== :combined, 1:length(fits))
        if i_comb !== nothing && i_red !== nothing
            adm_red = i_red <= length(verdicts) ? verdicts[i_red].admissible : false
            adm_comb = i_comb <= length(verdicts) ? verdicts[i_comb].admissible : false
            b_comb, b_red = fits[i_comb].bic, fits[i_red].bic
            comparables = isfinite(b_comb) && isfinite(b_red)
            garde_ok, clause = l17_arbitre(adm_red, adm_comb, b_red, b_comb)
            une_seule = adm_red != adm_comb
            trace_l17["bic_combinee"] = isfinite(b_comb) ? b_comb : nothing
            trace_l17["bic_reduite"] = isfinite(b_red) ? b_red : nothing
            trace_l17["delta_bic_reduite_moins_combinee"] = comparables ? b_red - b_comb : nothing
            trace_l17["reduite_admissible"] = adm_red
            # ⚠️ L'admissibilité de la CONSERVÉE est dans la trace depuis le 2026-10-29. Son absence
            # est ce qui a rendu l'asymétrie invisible : un consommateur lisait « la réduite n'est
            # pas admissible » sans pouvoir voir que la combinée ne l'était pas non plus.
            trace_l17["combinee_admissible"] = adm_comb
            trace_l17["clause_appliquee"] = clause
            trace_l17["garde_accepte"] = garde_ok
            trace_l17["retenu"] = String(fits[garde_ok ? i_red : i_comb].err_model)
            if !garde_ok
                # ⚠️ UNE SEULE RAISON, ET C'EST LA CLAUSE QUI LA CHOISIT — ce bloc en accumulait
                # plusieurs jusqu'au 2026-10-29, et c'est ce cumul qui a caché l'asymétrie. Sur
                # `apod_drug_08`, l'ancienne version rapportait « la réduite n'est pas ADMISSIBLE »
                # ET « elle perd 638,90 points » : le premier motif n'est plus un motif de refus
                # quand la combinée est inadmissible aussi, et le lecteur ne pouvait pas savoir
                # lequel des deux décidait. La clause appliquée est maintenant dans la trace
                # (`clause_appliquee`), et la raison nomme le fait qui a VRAIMENT tranché.
                raisons = String[]
                # Les trois branches sont EXHAUSTIVES pour un refus : la garde ne peut refuser sous
                # la clause 1 que si c'est la COMBINÉE qui est la seule admissible (si la réduite
                # l'était seule, la clause 1 l'accepterait).
                if une_seule
                    push!(raisons,
                        "la COMBINÉE est la SEULE forme admissible : elle est retenue quel que " *
                        "soit le BIC (clause 1)")
                elseif !comparables
                    push!(raisons,
                        "un des deux BIC n'est pas fini : la comparaison est refusée, pas perdue " *
                        "— la combinée est conservée sans qu'un verdict soit rendu sur les formes")
                else
                    push!(raisons,
                        "la forme réduite PERD $(round(b_red - b_comb, digits=4)) points de BIC, " *
                        "et c'est le BIC qui arbitre ici parce que les deux formes sont " *
                        (adm_red ? "ADMISSIBLES" : "INADMISSIBLES") * " (clause 2)")
                end
                trace_l17["raisons_du_refus"] = raisons
                trace_l17["pourquoi_la_garde_refuse"] = join(raisons, " ET ")
                push!(s.warnings,
                      "M5/L17 : la règle proposait « $(String(fits[i_red].err_model)) » et la GARDE " *
                      "l'a refusée — $(trace_l17["pourquoi_la_garde_refuse"]). La combinée est " *
                      "retenue, et ce n'est pas un défaut de réduction : c'est la garde qui tient.")
                println("[M5/L17] ⚠️ réduction REFUSÉE vers $(String(fits[i_red].err_model)) : " *
                        trace_l17["pourquoi_la_garde_refuse"])
            end
            i_sel = garde_ok ? i_red : i_comb
        end
    else
        trace_l17["retenu"] = isempty(fits) ? nothing : String(fits[i_sel == 0 ? 1 : i_sel].err_model)
        trace_l17["garde_accepte"] = nothing
    end
    s.verification["m5_l17"] = trace_l17
    # ⚠️ LA CAUSE EST NOMMÉE PAR LE STATUT, PAS PAR UNE PHRASE FIXE. Ce message affirmait toujours
    # « la vraisemblance est indéfinie », y compris quand la vraie cause était un BIC absent de la
    # ligne — un diagnostic faux envoie son lecteur chercher au mauvais endroit (mesuré sur moi-même
    # le 2026-10-26).
    i_sel == 0 && error(
        "M5/saemude : aucun modèle d'erreur résiduelle n'est comparable — statut « $(statut_adm) ». " *
        (statut_adm == "aucun_a_vraisemblance_definie" ?
         "Les BIC ne sont PAS comparés quand la vraisemblance est indéfinie. " :
         "Aucune des lignes ne porte de BIC lisible (ni `BIC` ni `bic`). ") *
        "Détail par modèle : " *
        join([string(r.residual_error, " → indéfinies=", r.n_indefinies, " · ", r.motifs)
              for r in rows], " · "))
    # ── CE QUE LE MANIFESTE DOIT PORTER (demande du propriétaire via O, 2026-10-26) ─────────────
    # « AUCUN DES TROIS ADMISSIBLE : statut explicite dans le manifeste et la table M5, avec les
    # motifs PAR MODÈLE. Jamais un retenu par défaut qui aurait l'air d'un choix. »
    # Le bloc va dans `s.verification`, que M9 conserve et que le manifeste publie : un consommateur
    # lit le statut ET les trois motifs sans rejouer la règle ni ouvrir la table CSV.
    par_modele = Dict{String,Any}()
    for (k, r) in enumerate(rows)
        r.status == "exception" && continue
        k <= length(verdicts) || continue
        par_modele[String(r.residual_error)] = Dict{String,Any}(
            "admissible" => verdicts[k].admissible,
            "motifs" => verdicts[k].motifs,
            "bic" => isfinite(r.bic) ? r.bic : nothing,
            "observations_a_vraisemblance_indefinie" => r.n_indefinies,
            "lu" => verdicts[k].lu)
    end
    n_adm = count(v -> v.admissible, verdicts)
    s.verification["m5_admissibilite"] = Dict{String,Any}(
        "statut" => statut_adm,
        "retenu" => String(fits[i_sel].err_model),
        "n_admissibles" => n_adm,
        "n_essayes" => length(rows),
        "par_modele" => par_modele)
    if n_adm == 0
        # DIT, et pas seulement encodé : un `retenu_par_defaut` dans un champ se lit comme un choix
        # par qui ne connaît pas le vocabulaire.
        # ⚠️ « PAR DÉFAUT » SERAIT FAUX QUAND LA GARDE L17 A TRANCHÉ. Mesuré sur `apod_drug_08` :
        # AUCUNE des formes n'est admissible — la combinée porte `rse_erreur = 91,49 > 50`, qui est
        # la RSE de son σ_add effondré — et pourtant la garde a REFUSÉ une réduction délibérément,
        # sur une perte de 638,90 points de BIC. Dire « par défaut » effacerait cette décision.
        decision_l17 = get(trace_l17, "garde_accepte", nothing)
        println(decision_l17 === nothing ?
                "[M5] ⚠️ AUCUN MODÈLE D'ERREUR RÉSIDUELLE ADMISSIBLE — le modèle publié est retenu " *
                "PAR DÉFAUT, ce n'est pas un choix entre candidats valides. Motifs par modèle :" :
                "[M5] ⚠️ AUCUN MODÈLE D'ERREUR RÉSIDUELLE ADMISSIBLE, mais la garde L17 a TRANCHÉ " *
                "(" * string(get(trace_l17, "pourquoi_la_garde_refuse", "réduction acceptée")) *
                ") — le retenu n'est donc PAS un défaut. Motifs par modèle :")
        for (k, r) in enumerate(rows)
            k <= length(verdicts) || continue
            println("[M5]   $(r.residual_error) : $(join(verdicts[k].motifs, " · "))")
        end
        push!(s.warnings,
              "M5 : AUCUN des $(length(rows)) modèles d'erreur résiduelle n'est admissible — " *
              "« $(String(fits[i_sel].err_model)) » est retenu PAR DÉFAUT. " *
              join([string(r.residual_error, " → ",
                           join(k <= length(verdicts) ? verdicts[k].motifs : String[], " · "))
                    for (k, r) in enumerate(rows)], " ; "))
    end

    best = fits[i_sel]
    prev_err = s.residual_error
    prev_bic = s.bic
    s.residual_error = String(best.err_model)
    # Choisie par BIC entre les trois ajustements : l'origine cesse d'être `not_decided`. Le chemin
    # SaemUDE le dit comme le chemin legacy — un champ posé sur un seul des deux chemins est le
    # défaut de forme que ce pilier a déjà réparé quatre fois.
    s.residual_error_origin = "discovered"
    s.sigma_add = best.sigma_add
    s.sigma_prop = best.sigma_prop
    s.theta = copy(best.theta)
    s.omega = copy(best.omega)
    s.rse_pct = best.rse === missing ? Float64[] : copy(best.rse)
    s.bic = best.bic
    s.ofv = best.ofv
    s.converged = best.converged
    s.verification["modes_poses"] = "M5 : " * poser_modes!(s, best, subjects)   # V17-7, après σ et θ
    # Déjà construite pour l'arbitrage : la refaire ici serait un second calcul du même dict.
    appliquer_diagnostics!(s, lignes[i_sel], fits[i_sel])
    # Le STATUT de la décision voyage avec la ligne : un modèle retenu par défaut n'est pas un
    # modèle admissible, et un consommateur ne doit pas avoir à rejouer la règle pour le savoir.
    s.diagnostics["admissibilite_statut"] = statut_adm
    s.diagnostics["admissibilite_motifs"] = join(verdicts[i_sel].motifs, " · ")
    ref_bic = isfinite(s.bic) ? s.bic : NaN
    dbic = isfinite(prev_bic) && isfinite(best.bic) ? best.bic - prev_bic : NaN

    record!(s, "M5", "erreur résiduelle : $prev_err → $(s.residual_error) (SAEM-UDE refit)",
            "bic"; delta_bic=round(dbic, digits=2),
            details=Dict{String,Any}(
                "engine" => "saemude",
                "residual_error_bics" => Dict(String(f.err_model) => f.bic for f in fits),
                "residual_error_indefinies" => Dict(String(r.residual_error) => r.n_indefinies
                                                    for r in rows),
                "residual_error_admissible" => Dict(String(r.residual_error) => r.admissible
                                                    for r in rows),
                "admissibilite_statut" => statut_adm,
                "admissibilite_motifs" => join(verdicts[i_sel].motifs, " · "),
                "admissibilite_n_admissibles" => n_adm,
                "residual_error_motifs" => Dict(String(r.residual_error) =>
                                                join(k <= length(verdicts) ?
                                                     verdicts[k].motifs : String[], " · ")
                                                for (k, r) in enumerate(rows)),
                "selected_bic" => ref_bic,
                "sigma_add" => best.sigma_add,
                "sigma_prop" => best.sigma_prop,
                "niveau_iiv" => count(s.iiv_mask),
                "convergé" => best.converged))
    save_state(s)
    return s
end

"""Reconstruit les valeurs d'initialisation depuis l'état : on repart du modèle courant, pas d'une
auto-init neuve, pour que le refit soit un RAFFINEMENT et non un nouveau départ."""
function _init_from_state(s::ModelState)
    ov = Dict{String,Float64}()
    for (p, v) in zip(s.param_names, s.theta)
        isfinite(v) && v > 0 && (ov[p] = v)
    end
    return ov
end
