# ─────────────────────────────────────────────────────────────────────────────
# ⚠️ `occ_pat` N'EST PLUS PASSE : le noyau saemude ne le lit NULLE PART (mesure du
# 2026-10-11) et l'adaptateur REFUSE desormais un `occ_pat` non vide, parce que le passer a
# produit un ajustement NON-IOV presente comme IOV (job 1435993_4, 4 h 57). Le regroupement
# patient/occasion vient des DONNEES (ID = patient, colonne OCC). Mesure du 2026-10-28 : les
# bras IOV mouraient en M8 apres 7 h 42 de travail utile sur ce seul argument.
# M7 — boucle de rejeu pour décisions périmées.
#
# Cette migration reste volontairement bornée aux étapes staged déjà portées
# sur SAEM-UDE: M3 atomique, M4 IIV/IOV et M5 erreur résiduelle. Elle rend
# opérationnelle la détection `stale_stages`: une décision prise avant un
# changement de covariable, d'IIV/IOV ou d'erreur résiduelle est rejouée au
# niveau courant plutôt que seulement signalée. Une fois M6 exécutée, elle
# supersède le screen atomique M3 comme étape rejouable des covariables.
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────


# ── LE RE-CONTRÔLE STRUCTURAL : la structure est rejugée AVEC le modèle final ─────────────────
#
# POURQUOI. M2 choisit la structure SANS covariable, avec l'IIV et l'erreur résiduelle par défaut.
# Puis M3/M6 posent les covariables, M4 règle l'IIV/IOV, M5 l'erreur résiduelle — et personne ne
# revenait sur la structure. Or une covariable change ce qui est identifiable et ce qui converge :
# un `WT->V` expliqué rend un second compartiment lisible, ou au contraire absorbe ce qu'il
# mimait. Demandé par l'utilisateur le 2026-09-20 : « un rechecking complet (IIV, IOV, erreur
# résiduelle, structural) une fois les covariables fixées ». M7 le fait au DÉBUT de chaque passe :
# les candidats que M2 a réellement ajustés (son chemin) sont réajustés chacun avec le modèle
# courant — covariables traduites, IIV par nom, erreur résiduelle — sur le même pied et les mêmes
# graines ; si une autre structure l'emporte de `min_bic_gain_structure`, elle devient la
# structure, les décisions aval sont périmées par construction et la passe les rejoue dessus.
#
# Le seuil est celui de M6 (10, Kass & Raftery « très forte ») : on a mesuré des écarts de 5 à 27
# points de BIC entre deux ajustements du MÊME modèle par deux étages ; changer de structure sur
# moins serait changer sur le bruit.

"""Le chemin de M2 — les structures qu'il a réellement ajustées — lu là où il survit.

`s.diagnostics` est REMPLACÉ par chaque étage (M3, M6, M4, M5 y écrivent leurs propres
diagnostics) : `m2_chemin` y est perdu dès M3. La décision M2 de l'historique le porte depuis
le 2026-09-08 ; les états antérieurs ne l'ont pas, mais `M2_candidates.csv` est dans le dossier et
dit la même chose. Sans l'un ni l'autre, le re-contrôle n'a qu'un candidat et ne fait rien — et
le dit."""
function _m7_chemin_m2(s::ModelState)::Vector{String}
    d = get(s.diagnostics, "m2_chemin", nothing)
    d !== nothing && !isempty(d) && return String[String(x) for x in d]
    i = findlast(h -> h.stage == "M2", s.history)
    if i !== nothing
        c = get(s.history[i].details, "chemin", nothing)
        c !== nothing && !isempty(c) && return String[String(x) for x in c]
    end
    f = joinpath(s.outdir, "M2_candidates.csv")
    if isfile(f)
        t = CSV.read(f, DataFrame)
        "model" in names(t) && return String[String(x) for x in t.model]
    end
    push!(s.warnings, "M7 : chemin de M2 introuvable (ni diagnostics, ni historique, ni M2_candidates.csv) — re-contrôle structural impossible")
    return String[]
end

"""Résumé modèle-entier des verdicts par paramètre, dans le vocabulaire de M2 : `not_converged` si un
paramètre bouge, `undetermined_diagnostics` si l'un n'a pas de RSE, `weak_or_collapsed` si un
paramètre de DISPOSITION (CL, V, V1, Vmax) est faible, `core_identified_periphery_weak` si seul un
autre l'est, `identified` sinon."""
function _m7_estimability_summary(byparam::Dict{String,String})
    isempty(byparam) && return "unknown"
    vals = collect(values(byparam))
    "not_converged" in vals && return "not_converged"
    "undetermined_diagnostics" in vals && return "undetermined_diagnostics"
    coeur = ("CL", "V", "V1", "Vmax")
    any(p in coeur && v == "weak_or_collapsed" for (p, v) in byparam) && return "weak_or_collapsed"
    "weak_or_collapsed" in vals && return "core_identified_periphery_weak"
    return "identified"
end

"""Traduit un nom de paramètre d'une structure vers une autre, ou `nothing` s'il n'y a pas
d'équivalent. Le volume central s'appelle `V` en 1-cmt et `V1` en 2-cmt ; l'absorption d'ordre 1
`KA` et le transit `KTR` sont le même axe. Un effet sur `Q` ou `V2` n'a pas de sens en 1-cmt."""
function _m7_traduit_param(nom::AbstractString, cibles::Vector{String})
    n = String(nom)
    n in cibles && return n
    n == "V"  && "V1" in cibles && return "V1"
    n == "V1" && "V"  in cibles && return "V"
    n == "KA" && "KTR" in cibles && return "KTR"
    n == "KTR" && "KA" in cibles && return "KA"
    return nothing
end

_m7_effect_id(e::CovariateEffect) = string(e.covariate, "->", e.parameter)

"""
    _m7_masque_traduit(noms_courants, iiv_courant, cibles) -> (masque, n_courant, n_rivale, perdus, nouveaux)

L'IIV d'une rivale : traduite par RÔLE, et AUCUN η sur un paramètre NOUVEAU.

Décision du propriétaire via O (gel du 2026-11-02, option (i)). Isolée de l'ajustement pour être
épinglable : ce qui doit être témoigné est la RÈGLE, pas un optimiseur.

⚠️ CE QUE LA RÈGLE PRÉCÉDENTE FAISAIT. Elle donnait un η à tout paramètre nouveau sauf `Km`, donc une
rivale 2 cmt recevait des η sur Q et V2 que le courant n'avait pas, et son BIC était opposé à celui
du courant avec DEUX η de plus. `comparable_pool` existe pour empêcher exactement cela — les 310
points qu'il corrige sont mesurés entre deux RÈGLES d'IIV — et M7 le faisait hors de son contrôle.

⚠️ L'ÉGALITÉ DES COMPTES EST UNE CONSÉQUENCE, PAS UNE GARANTIE : elle tient dès que chaque η courant
trouve son rôle chez la rivale, et pas quand un porteur d'η n'en a aucun. On rend donc les deux
comptes et la liste des η perdus : un compte inégal QUALIFIE la comparaison, il ne l'annule pas.
"""
function _m7_masque_traduit(noms_courants::Vector{String}, iiv_courant, cibles::Vector{String})
    # ⚠️ `zip` TRONQUE EN SILENCE, et c'est ce qui a fait passer un masque FAUX pour un masque
    # traduit. Mesuré le 2026-11-03 sur `aadapt_f3` (campagne v1.6.4) : M2 appelait cette fonction
    # avec `s.param_names` de la structure d'ENTRÉE (`1cmt_oral_Ffix`, [KA, CL, V]) et le masque de
    # la latence SÉLECTIONNÉE (`2cmt_lag_Ffix`, 6 éléments). Les trois premières paires seules
    # étaient lues, `avec_eta` valait {KA, CL, V}, et le transit a été opposé à la latence avec
    # 3 η au lieu des 5 que la règle par rôle donne — `perdus` rendant [] au lieu de ["TLAG"].
    # Le masque et les noms sont DEUX FACES DU MÊME MODÈLE : les désaccorder est une erreur de
    # programmation, jamais une entrée valide, donc on LÈVE au lieu de rendre un masque plausible.
    length(noms_courants) == length(iiv_courant) || error(
        "_m7_masque_traduit : $(length(noms_courants)) nom(s) contre " *
        "$(length(iiv_courant)) élément(s) de masque — le masque doit venir du MÊME modèle " *
        "que les noms (noms = $(noms_courants))")
    avec_eta = Set(p for (p, ok) in zip(noms_courants, iiv_courant) if ok)
    eta_de(c) = let t = _m7_traduit_param(c, noms_courants)
        t === nothing ? false : (t in avec_eta)
    end
    masque = Bool[eta_de(c) for c in cibles]
    perdus = [p for (p, ok) in zip(noms_courants, iiv_courant)
              if ok && _m7_traduit_param(p, cibles) === nothing]
    nouveaux = [c for c in cibles if _m7_traduit_param(c, noms_courants) === nothing]
    return (masque, count(iiv_courant), count(masque), perdus, nouveaux)
end

# La fenêtre de la ré-attribution, en points de BIC (propriétaire via O, 2026-11-02) : une rivale
# plus mauvaise que cela ne perd pas pour une question de CIBLE d'effet, et la passe ne serait qu'une
# dépense. Ce n'est PAS un seuil de décision — celui-là reste `min_bic_gain_structure`.
const _M7_REATTRIBUTION_FENETRE = 30.0

"""
    _m7_reattribution(effets, nouveaux, bic_depart, ajuster; plafond_fits) -> (meilleur, enregistrement)

LA PASSE DE RÉ-ATTRIBUTION de 1(a) (propriétaire via O, gel du 2026-11-02).

Chaque effet retenu est essayé sur les paramètres NOUVEAUX de la rivale : un `SEX->V` traduit en
`SEX->V1` est aussi tenté en `SEX->Q` et `SEX->V2`. C'est un DÉPLACEMENT, pas un ajout — l'effet
reste unique, seule sa cible change —, et la meilleure variante est retenue si elle améliore le BIC.

POURQUOI CETTE PASSE EXISTE. Une rivale 2 cmt a des paramètres que le modèle courant n'avait pas, et
un effet découvert sur `V` peut appartenir à `Q` ou `V2` dans la nouvelle paramétrisation. Sans cette
passe, la rivale est jugée avec des effets forcés sur les seuls rôles traduits, ce qui la défavorise
pour une raison de nomenclature et non de modèle.

⚠️ CE N'EST PAS UN M3 COMPLET, et la différence est le coût : M3 cherche parmi toutes les covariables
et toutes les formes ; ici le JEU D'EFFETS EST FIXÉ et seule la CIBLE bouge. Le nombre d'ajustements
est donc `n_effets × n_nouveaux`, borné par `plafond_fits`, et l'enregistrement dit combien ont été
payés — un plafond atteint en silence serait une recherche tronquée présentée comme complète.

`ajuster(effets_modifies)` rend un objet à champ `.bic` ou `nothing`. Injecté pour que la RÈGLE soit
épinglable sans payer d'optimiseur.
"""
function _m7_reattribution(effets::Vector{CovariateEffect}, nouveaux::Vector{String},
                           bic_depart::Float64, ajuster; plafond_fits::Int=12)
    rec = Dict{String,Any}("tentee" => false, "n_fits" => 0, "n_echecs" => 0,
                           "plafond" => plafond_fits,
                           "plafond_atteint" => false, "retenue" => false,
                           "parametres_nouveaux" => copy(nouveaux))
    if isempty(effets) || isempty(nouveaux) || !isfinite(bic_depart)
        rec["motif"] = isempty(effets) ? "la rivale ne retient aucun effet à déplacer" :
                       isempty(nouveaux) ? "la rivale n'a aucun paramètre nouveau" :
                       "le BIC de départ de la rivale n'est pas fini"
        return (nothing, rec)
    end
    rec["tentee"] = true
    meilleur = nothing; meilleur_bic = bic_depart
    essais = Dict{String,Any}[]
    for (i, e) in enumerate(effets), np in nouveaux
        String(e.parameter) == np && continue          # déjà sur cette cible
        if rec["n_fits"] >= plafond_fits
            rec["plafond_atteint"] = true
            break
        end
        variante = copy(effets)
        variante[i] = CovariateEffect(covariate=String(e.covariate), parameter=np,
                                      shape=String(e.shape), source=String(e.source),
                                      center=e.center, scale=e.scale, reference=e.reference)
        rec["n_fits"] += 1
        # UN enregistrement par ajustement payé : la version du 02/11 en poussait DEUX quand
        # `ajuster` levait, si bien que `length(essais)` dépassait `n_fits` et qu'un audit comptant
        # les essais contre les ajustements voyait deux chiffres en désaccord sur le même fait.
        err_essai = nothing
        f = try ajuster(variante) catch err; err_essai = string(err); nothing end
        b = (f === nothing || !isfinite(f.bic)) ? NaN : f.bic
        if !isfinite(b)
            rec["n_echecs"] += 1
            err_essai === nothing &&
                (err_essai = f === nothing ? "l'ajustement n'a rien rendu" : "BIC non fini")
        end
        push!(essais, Dict{String,Any}("effet" => string(e.covariate, "->", np),
                                       "depuis" => String(e.parameter), "bic" => isfinite(b) ? b : nothing,
                                       "delta_vs_depart" => isfinite(b) ? round(b - bic_depart, digits=3) : nothing,
                                       "erreur" => err_essai))
        if isfinite(b) && b < meilleur_bic
            meilleur = (fit=f, effets=variante,
                        deplace=string(e.covariate, "->", String(e.parameter), " ⇒ ", np))
            meilleur_bic = b
        end
        rec["plafond_atteint"] && break
    end
    rec["essais"] = essais
    # L'ABSENCE NOMME SA RACINE. Sans ce motif, « aucune cible nouvelle ne fait mieux » couvrait
    # aussi le cas où CHAQUE essai a levé : une comparaison qui n'a jamais eu lieu, rendue sous une
    # phrase qui affirme qu'elle a eu lieu et qu'elle a tranché.
    if meilleur === nothing
        rec["motif"] = rec["n_fits"] == 0 ? "aucune cible nouvelle à essayer" :
            rec["n_echecs"] == rec["n_fits"] ?
                "les $(rec["n_fits"]) essai(s) ont tous ÉCHOUÉ : aucune comparaison n'a eu lieu" :
                "aucune cible nouvelle ne fait mieux ($(rec["n_fits"] - rec["n_echecs"]) comparaison(s))"
    end
    if meilleur !== nothing
        rec["retenue"] = true
        rec["deplacement"] = meilleur.deplace
        rec["bic_depart"] = bic_depart
        rec["bic_retenu"] = meilleur_bic
        rec["gain"] = round(bic_depart - meilleur_bic, digits=3)
    end
    return (meilleur, rec)
end

"""Réajuste `structure` avec le modèle courant (covariables, IIV, erreur résiduelle, IOV) traduit.
Rend `(fit, effets_traduits, effets_perdus)` ou `(nothing, …)` si l'ajustement échoue. `exclure`
retire des effets (`COV->PAR`) AVANT traduction : c'est ce qui permet de réajuster la structure
courante au jeu d'effets qu'une candidate peut porter (voir `_m7_recheck_structure!`)."""
function _m7_fit_structure(engine::PKEngine, s::ModelState, structure::AbstractString,
                           subjects, df, kept_ids::Vector{String}; opts, compute_se::Bool=false,
                           exclure::Vector{String}=String[],
                           effets_imposes::Union{Nothing,Vector{CovariateEffect}}=nothing,
                           etage::AbstractString="M7")
    m = PK_MODELS[String(structure)]
    cibles = collect(String, m.params)
    effets = CovariateEffect[]; perdus = String[]
    for e in s.covariates
        _m7_effect_id(e) in exclure && continue
        cible = _m7_traduit_param(e.parameter, cibles)
        if cible === nothing
            push!(perdus, string(e.covariate, "->", e.parameter)); continue
        end
        push!(effets, CovariateEffect(covariate=String(e.covariate), parameter=cible,
                                      shape=String(e.shape), source=String(e.source),
                                      center=e.center, scale=e.scale, reference=e.reference))
    end
    # `effets_imposes` : la RÉ-ATTRIBUTION passe par ici plutôt qu'en mutant `s.covariates`, qui est
    # l'état partagé du modèle courant — une mutation que l'on « remet après » survit à toute
    # exception levée entre les deux. `perdus` reste celui de la traduction : un effet sans aucun
    # rôle chez la rivale est perdu avant la ré-attribution, qui ne déplace que ce qui a survécu.
    effets_imposes === nothing || (effets = effets_imposes)
    # L'IIV de la rivale : règle du gel, dans `_m7_masque_traduit` (témoin : m7_iiv_traduite.jl).
    noms_courants = collect(String, s.param_names)
    mask, _n_eta_courant, _n_eta_rivale, _eta_perdus, _nouveaux =
        _m7_masque_traduit(noms_courants, s.iiv_mask, cibles)
    push!(get!(s.verification, "m7_iiv_traduite", Dict{String,Any}[]), Dict{String,Any}(
        "structure" => String(structure),
        "n_eta_courant" => _n_eta_courant, "n_eta_rivale" => _n_eta_rivale,
        "comptes_egaux" => _n_eta_courant == _n_eta_rivale,
        "eta_sans_role_chez_la_rivale" => _eta_perdus,
        "parametres_nouveaux_sans_eta" => _nouveaux,
        "regle" => "η traduit par rôle ; AUCUN η sur un paramètre nouveau (propriétaire via O, 02/11)"))
    _n_eta_courant == _n_eta_rivale ||
        @warn "M7 : comptes d'η INÉGAUX entre le courant et la rivale — comparaison qualifiée, \
pas annulée" structure=String(structure) courant=_n_eta_courant rivale=_n_eta_rivale perdus=_eta_perdus
    # Init : l'auto-init du jeu, recouverte par les θ courants quand le nom se traduit.
    init = try auto_init_natural(subjects) catch; Dict{String,Float64}() end
    for (pn, v) in zip(s.param_names, s.theta)
        t = _m7_traduit_param(pn, cibles)
        t === nothing || !(isfinite(v) && v > 0) || (init[t] = v)
    end
    residual_error = _m6_residual_symbol(s)
    iov_mask, occ_pat = _m6_iov_context(s, df, kept_ids)
    _derniere_erreur = Ref("")      # la cause du dernier échec d'ajustement, pour l'appelant
    function kappa_pour(c::String)
        t = _m7_traduit_param(c, noms_courants)
        i = t === nothing ? nothing : findfirst(==(t), noms_courants)
        i === nothing ? false : Bool(iov_mask[i])
    end
    iov_mask_c = iov_mask === nothing ? nothing : Bool[kappa_pour(c) for c in cibles]
    subject_covariates = isempty(effets) ? Dict{String,Dict{String,Float64}}() :
                         _covariate_map_for_effects(df, kept_ids, effets; context="M7/structure")
    # ── LA MÊME REPRISE QU'EN M2, À BUDGET FIXE DE 4 H (`budget_de_reprise`) : un réajustement coupé par l'horloge se lisait
    # ici comme un ÉCHEC — le multistart lève quand aucune graine n'a de BIC fini (L22) — et la structure
    # sortait de la comparaison sans que rien ne dise que c'était le temps (O, 31/10).
    function _essai(b)
        # `_HORLOGE_A_COUPE` est un global COLLANT : on le remet à zéro pour lire CET essai, puis on
        # RESTAURE ce qu'une opération englobante avait signalé (relecture de B, 31/10 — le piège qu'il
        # a payé en écrivant `ajuster_candidat`).
        _avant = _HORLOGE_A_COUPE[]
        _HORLOGE_A_COUPE[] = false
        b > 0 && set_fit_deadline!(b)
        coupe = false
        f = try
            engine_fit(engine, structure, subjects, init; opts=opts, iiv_mask=mask,
                       iov_mask=iov_mask_c, residual_error=residual_error,
                       compute_se=compute_se, covariate_effects=effets,
                       subject_covariates=subject_covariates,
                       source_dataset=s.dataset, source_dv_scale=s.dv_scale)
        catch err
            # ⚠️ L'ERREUR JOURNALISÉE NOMME L'ÉTAPE QUI A REMARQUÉ, pas celle qui a échoué (O,
            # 02/11). Avalée ici, elle n'atteignait que le journal : la passe de ré-attribution,
            # qui n'en voit qu'un `nothing`, ne pouvait écrire dans son enregistrement que
            # « l'ajustement n'a rien rendu » — vrai, et muet sur la cause.
            _derniere_erreur[] = string(err)
            @warn "M7 : réajustement structural échoué" structure err
            nothing
        finally
            coupe = !_mode_deterministe_appjp() && (fit_deadline_expired() || _HORLOGE_A_COUPE[])
            set_fit_deadline!(0)
            _HORLOGE_A_COUPE[] = _avant || _HORLOGE_A_COUPE[]
        end
        return f, coupe
    end
    budget = _fit_budget_seconds()
    t0 = time()
    fit, coupe = _essai(budget)
    b2 = budget_de_reprise(budget)
    _coupe_1 = coupe            # l'horloge a-t-elle mordu AVANT la reprise ?
    if coupe && b2 > 0
        println("[M7] ", structure, " : coupé par l'horloge après ", round(Int, time() - t0),
                " s — REPRISE avec ", round(Int, b2), " s")
        flush(stdout)
        t1 = time()
        fit, coupe = _essai(b2)
        push!(get!(s.verification, "m7_reprises", Dict{String,Any}[]),
              Dict{String,Any}("structure" => String(structure), "budget_s" => budget, "budget_reprise_s" => b2,
                               "duree_reprise_s" => round(time() - t1, digits=1), "encore_coupe" => coupe))
    end
    # L'issue entre dans le compte par étage, pour la même raison qu'en M2 : M7 arme son échéance
    # dans `_essai`, donc il ne passe pas par `ajuster_candidat` et était absent du compte.
    noter_candidat!(etage; coupe=coupe, echec=(fit === nothing), budget_arme=(budget > 0),
                   repris=(_coupe_1 && b2 > 0))
    # Une issue NULLE est consignée avec sa cause : « coupé par l'horloge » et « le solveur a levé »
    # ne sont pas le même fait, et un enregistrement qui ne les distingue pas laisse relire un
    # budget trop court comme une structure inajustable.
    fit === nothing && push!(get!(s.verification, "m7_echecs_ajustement", Dict{String,Any}[]),
        Dict{String,Any}("structure" => String(structure), "etage" => String(etage),
                         "cause" => coupe ? "budget" : "erreur",
                         "erreur" => coupe ? "coupé par l'horloge" :
                                     (isempty(_derniere_erreur[]) ? "l'ajustement n'a rien rendu" :
                                      _derniere_erreur[])))
    if coupe
        push!(s.warnings, "M7 : le réajustement de $(structure) est NON LISIBLE (budget)" *
                          (b2 > 0 ? ", coupé à la reprise ($(round(Int, b2)) s)" : "") * " — exclu, et ce n'est pas un échec.")
        fit = nothing
    end
    return fit, effets, perdus
end

"""L'homologue à élimination saturable d'une structure, ou `nothing`.

⚠️ **L'AXE ÉLIMINATION EST SYSTÉMATIQUEMENT SOUS-VISITÉ PAR LE CHEMIN, et M8 le disait depuis des
mois sans que rien ne l'écoute.** Trois mesures du 2026-09-26 :
  · `sim_1cmt_mm_cov` (vérité `1cmt_oral_mm`) : le chemin paie 1cmt_lag, 2cmt_oral, 2cmt_transit,
    2cmt_fo_mm, 2cmt_lag — la vérité n'est JAMAIS visitée, le pilier rend un linéaire là où la donnée
    sature (Vmax/Km = 10,1 à concentration nulle contre CL linéaire 1,64), et M8 crie
    `nonlinear_signal` dans le vide ;
  · la tobramycine : même `nonlinear_signal`, aucune remontée ;
  · `flux_ude_diagnostic` porte « reinjection MM/UDE non automatisee » sur 3 jeux sur 13.
Le proposeur ne peut pas corriger cela : mesuré, son axe élimination vaut 0,65 hors échantillon, et
sur un jeu IV il classe la vérité DERNIÈRE.

La réponse retenue est un correctif de CHEMIN, pas un second point de décision : l'homologue MM de la
structure COURANTE entre dans les candidats du re-contrôle M7, où la comparaison à jeu d'effets égal
existe déjà. Un fit de plus, et l'axe saturable est enfin examiné avec le modèle final en main.

**Ce que ce correctif NE fait pas, et il faut le dire** : sur `sim_1cmt_mm_cov` il proposerait
`1cmt_lag_mm` et non la vérité `1cmt_oral_mm`, parce que l'axe ABSORPTION y est faux aussi. Il corrige
l'axe élimination, pas le chemin entier."""
function _m7_homologue_mm(structure::AbstractString)
    st = String(structure)
    occursin("_mm", st) && return nothing          # déjà saturable
    # ⚠️ LE SUFFIXE DE LONGUEUR EST DÉTACHÉ AVANT LA COMPARAISON, ET RATTACHÉ ENSUITE.
    # MESURÉ LE 2026-11-04 : cette fonction comparait `st == lin` EXACTEMENT, donc un
    # `2cmt_transit_Ffix_n5` ne correspondait à AUCUNE entrée et elle rendait `nothing` — en
    # silence. M7 n'ajoutait donc PAS l'homologue saturable dès que la structure retenue portait
    # une longueur nommée, c'est-à-dire exactement ce que la recherche de longueur produit : « l'axe
    # élimination est celui que le chemin sous-visite », dit le commentaire de l'appelant, et il
    # était perdu là où il comptait. Le défaut PRÉEXISTE à la symétrisation du 04/11 — il est né
    # avec le câblage de la recherche de longueur le 18/10 — et il touche les runs dont la
    # structure retenue est `2cmt_transit_Ffix_n5`, dont le bras Woillard du tag v1.6.
    # Le registre porte bien les variantes MM suffixées (`pk_engine.jl` enregistre les QUATRE bases
    # de transit × 12 longueurs), donc le rattachement résout.
    _msuf = match(r"^(.*?)(_n\d+)$", st)
    _base = _msuf === nothing ? st : String(_msuf.captures[1])
    _suf = _msuf === nothing ? "" : String(_msuf.captures[2])
    for (lin, mm) in ("1cmt_oral_Ffix" => "1cmt_fo_mm_Ffix", "2cmt_oral_Ffix" => "2cmt_fo_mm_Ffix",
                      "1cmt_lag_Ffix" => "1cmt_lag_mm_Ffix", "2cmt_lag_Ffix" => "2cmt_lag_mm_Ffix",
                      "1cmt_transit_Ffix" => "1cmt_transit_mm_Ffix", "2cmt_transit_Ffix" => "2cmt_transit_mm_Ffix",
                      "1cmt_zero_Ffix" => "1cmt_zero_mm_Ffix", "2cmt_zero_Ffix" => "2cmt_zero_mm_Ffix",
                      "1cmt_iv" => "1cmt_iv_mm", "2cmt_iv" => "2cmt_iv_mm")
        _base == lin && return haskey(PK_MODELS, mm * _suf) ? mm * _suf : nothing
    end
    return nothing
end

"""La RÉFÉRENCE du sortant à jeu d'effets COMPLET : le meilleur de son réajustement CONVERGÉ et de
son propre ajustement, celui que l'état porte en entrant dans M7.

V17-6, intégré à la v1.6 (propriétaire, 08/11). Mesuré sur la campagne `ff096a8d` : à l'entrée de
M7, l'état de `apod_drug_06` portait `2cmt_lag_Ffix` à BIC −6 256,14 ; son réajustement par la
boucle rendait −5 708,10, et c'est CE nombre qui servait de référence. `2cmt_transit_Ffix_n6`
(−6 052,78) « gagnait » donc 344,7 points contre un modèle qu'il PERDAIT de 203, la structure
basculait, et la passe suivante la ramenait. Sur `apod_drug_07`, la référence était un
réajustement NON CONVERGÉ (−522,93 contre −1 038,92 dans l'état) : le correctif du 31/10, qui refuse
un sortant non convergé comme référence, ne couvrait que `bic_courante_sans`, le chemin à effets
PERDUS, pas la ligne du sortant lui-même.

À jeu d'effets complet, l'ajustement de l'état EST le même modèle — même structure, mêmes effets,
même masque d'IIV, même erreur — donc sa valeur est une référence légitime, et la garder quand
elle est meilleure est la règle de l'article : « un redémarrage ne protège une décision que si la
meilleure valeur est gardée ». Rend `(bic, origine)` ; `NaN` si aucun des deux n'est utilisable."""
function _m7_reference_sortant(fit, bic_etat::Float64)
    refit = (fit === nothing || !fit.converged || !isfinite(fit.bic)) ? NaN : Float64(fit.bic)
    etat = isfinite(bic_etat) ? bic_etat : NaN
    if isfinite(refit) && isfinite(etat)
        return refit <= etat ? (refit, "reajustement") : (etat, "etat")
    end
    isfinite(etat) && return (etat, "etat")
    isfinite(refit) && return (refit, "reajustement")
    return (NaN, "aucune")
end

"""Le SORTANT est-il préféré à une rivale SIGNALÉE ? La règle de M3, appliquée à la bascule.

V17-2, intégré à la v1.6 (propriétaire, 08/11). M3 accepte un paramètre structurel jusqu'à 50 % de
RSE, le signale au-dessus de 30 % et préfère un modèle non signalé de −2LL similaire
(`_m3_prefere_le_non_signale`). M7 refusait au-dessus de 30 % : mesuré sur la tobramycine, il
écartait `2cmt_iv` (gain 17,6 points, RSE d'effet fixe 44,75 %), un modèle que M3 aurait accepté.
Ici la rivale est l'ajustement « avec », le sortant le « réduit »."""
_m7_prefere_le_sortant(rivale, rse_sortant::Vector{Float64}, ofv_sortant::Float64) =
    _m3_prefere_le_non_signale(rivale, (rse=isempty(rse_sortant) ? missing : rse_sortant,
                                        ofv=ofv_sortant))

"""Rejuge la structure avec le modèle final. Rend `true` si elle a changé."""
function _m7_recheck_structure!(s::ModelState, subjects, df, kept_ids::Vector{String};
                                opts, engine::PKEngine, min_bic_gain_structure::Float64=MIN_BIC_GAIN_STRUCTURE,
                                compute_se::Bool=true)
    chemin = _m7_chemin_m2(s)
    # L'homologue saturable de la structure courante est AJOUTÉ aux candidats : l'axe élimination est
    # celui que le chemin sous-visite, et M8 le signalait sans être écouté (`_m7_homologue_mm`).
    mm = _m7_homologue_mm(s.structure)
    candidats = unique(vcat([s.structure], chemin, mm === nothing ? String[] : [mm]))
    length(candidats) <= 1 && return false
    lignes = NamedTuple[]
    meilleur = nothing; meilleur_gain = -Inf
    # ── À JEU D'EFFETS ÉGAL ──────────────────────────────────────────────────────────────────
    # Un effet sur Vmax ou Km n'a pas d'équivalent dans une structure linéaire ; sur Q ou V2, pas
    # en 1-cmt. La candidate qui les PERD ajustait moins d'effets que la courante, et son BIC
    # portait la différence : mesuré sur la v15 (`sim_1cmt_iv_cov`, vérité 1cmt linéaire), le
    # `1cmt_zero_mm` retenu à tort par M2 se faisait confirmer à −1603 contre −1474 pour le
    # `1cmt_zero` — 3 effets contre 1. La comparaison se fait donc au jeu d'effets que la candidate
    # peut porter : la courante est réajustée SANS les effets perdus (une fois par jeu perdu, mis en
    # cache), et le gain se lit entre ces deux-là. Si la candidate gagne, M3/M6 sont rejouées sur
    # elle et lui rendent ses covariables.
    ref_cache = Dict{Vector{String},Float64}()
    # ── UNE NON-CONVERGENCE DU SORTANT NE COMPTE PAS CONTRE LUI ─────────────────────────────
    # Défaut 1 du propriétaire (via O, 2026-10-31), mesuré sur `apod_drug_07` : M2 avait retenu
    # `2cmt_oral_Ffix` — la vérité, estimabilité `identified`, RSE 6 % — et M7 a basculé sur
    # `2cmt_lag_Ffix`, dont le TLAG porte **358,1 % de RSE**, en publiant le statut `clean`.
    #
    # LA CAUSE ÉTAIT ICI. Cette fonction rendait `fit_ref.bic` SANS REGARDER `converged`. Un
    # réajustement non convergé du sortant donne un BIC dégradé, ce BIC devient la RÉFÉRENCE du
    # gain, et tout candidat le bat — la non-convergence du sortant comptait donc contre lui.
    # Un ÉCHEC, lui, était déjà neutre (il rendait NaN, donc un gain non fini, donc un candidat
    # écarté) : c'est la non-convergence qui passait, et les deux doivent se traiter pareil.
    #
    # LE CHOIX : on rend NaN, donc la comparaison N'EST PAS FAITE pour ce jeu d'effets. Un candidat
    # ne peut pas gagner contre une référence qu'on n'a pas pu établir. Substituer « la dernière
    # évaluation valide » du sortant serait l'autre lecture, mais son BIC a été obtenu à un AUTRE
    # jeu d'effets — et comparer à jeu d'effets inégal est précisément ce que cette fonction
    # existe pour éviter. Le motif est consigné, pour qu'un lecteur voie une comparaison SAUTÉE au
    # lieu d'un candidat mystérieusement écarté.
    ref_motifs = Dict{Vector{String},String}()
    function bic_courante_sans(perdus::Vector{String})
        cle = sort(perdus)
        haskey(ref_cache, cle) && return ref_cache[cle]
        fit_ref, _, _ = _m7_fit_structure(engine, s, s.structure, subjects, df, kept_ids;
                                          opts=opts, compute_se=false, exclure=cle)
        if fit_ref === nothing
            ref_cache[cle] = NaN
            # ⚠️ « RIEN RENDU » N'EST PAS « ÉCHOUÉ », et ce motif le disait à tort. Le couloir
            # MetaPK ajoute à `_m7_fit_structure` une reprise ×4 du candidat coupé par l'horloge,
            # après laquelle un réajustement ENCORE coupé rend `nothing` — avec son propre
            # avertissement « NON LISIBLE (budget) … ce n'est pas un échec ». Mon motif aurait donc
            # étiqueté une coupure d'horloge comme un échec d'ajustement, et envoyé son lecteur
            # chercher du côté du modèle. On nomme les DEUX causes possibles et on dit où la
            # distinction se lit, plutôt que d'en choisir une.
            ref_motifs[cle] = "le réajustement du sortant n'a RIEN RENDU — échec d'ajustement, " *
                              "ou coupure par l'horloge : la distinction se lit dans " *
                              "`verification[\"m7_reprises\"]` et dans les avertissements de l'étage"
        elseif !fit_ref.converged
            ref_cache[cle] = NaN
            ref_motifs[cle] = "le réajustement du sortant n'a PAS CONVERGÉ — sa non-convergence " *
                              "ne compte pas contre lui, donc la comparaison est sautée"
        else
            ref_cache[cle] = fit_ref.bic
            ref_motifs[cle] = ""
        end
        return ref_cache[cle]
    end
    for st in candidats
        haskey(PK_MODELS, st) || continue
        fit, effets, perdus = _m7_fit_structure(engine, s, st, subjects, df, kept_ids;
                                                opts=opts, compute_se=false)
        courante = st == s.structure
        origine_ref = ""
        if courante
            # La courante à effets complets : déjà payée, et comparée à l'ajustement de l'état
            # (`_m7_reference_sortant`, V17-6). Posée même sans réajustement, pour que
            # `bic_courante_sans(String[])` lise la même référence et ne réajuste pas une seconde fois.
            ref_cache[String[]], origine_ref = _m7_reference_sortant(fit, s.bic)
            ref_motifs[String[]] = isfinite(ref_cache[String[]]) ? "" :
                "ni le réajustement du sortant (absent ou non convergé) ni l'ajustement de l'état " *
                "ne sont utilisables : la comparaison est sautée"
        end
        bic_ref = courante ? ref_cache[String[]] : bic_courante_sans(perdus)
        gain = (fit === nothing || !isfinite(fit.bic) || !isfinite(bic_ref)) ? NaN : bic_ref - fit.bic
        push!(lignes, (structure=st, courante=courante,
                       status=fit === nothing ? "échec" : (fit.converged ? "convergé" : "non convergé"),
                       bic=fit === nothing ? NaN : fit.bic,
                       bic_courante_meme_effets=bic_ref, gain_vs_courante=gain,
                       n_effets=length(effets), effets_perdus=join(perdus, "+"),
                       # Pourquoi la comparaison n'a pas eu lieu, quand elle n'a pas eu lieu.
                       motif_reference=courante ? get(ref_motifs, String[], "") :
                                                  get(ref_motifs, sort(perdus), ""),
                       # V17-6 : d'où vient la référence du sortant, et ce que l'état portait.
                       bic_etat_courant=courante ? s.bic : NaN,
                       origine_reference_sortant=origine_ref))
        # ⚠️ UN CANDIDAT NON CONVERGÉ N'EST PAS ÉLIGIBLE. Il ne l'était pas vérifié : la garde ne
        # testait que `fit === nothing` et la finitude du gain, donc un ajustement non convergé
        # pouvait emporter la bascule. « Un changement de structure exige un candidat convergé,
        # admissible et meilleur » (O, 2026-10-31) — voici le premier des trois ; l'admissibilité
        # est contrôlée plus bas, sur le gagnant, là où les erreurs-types existent.
        (courante || fit === nothing || !fit.converged || !isfinite(gain)) && continue
        gain > meilleur_gain && (meilleur = (structure=st, fit=fit, effets=effets, perdus=perdus,
                                            bic_ref=bic_ref); meilleur_gain = gain)
    end
    CSV.write(joinpath(s.outdir, "M7_structure_recheck_pass$(s.loop_pass).csv"), DataFrame(lignes))
    gain = meilleur_gain
    # ── LA PASSE DE RÉ-ATTRIBUTION (correction 1(a) du gel, propriétaire via O, 2026-11-02) ────────
    # Elle ne s'adresse qu'à la MEILLEURE rivale, et seulement si elle est à moins de 30 points du
    # modèle courant : au-delà, ce n'est pas une question de cible d'effet. Le seuil est une borne de
    # COÛT, pas un critère — la décision reste `min_bic_gain_structure`, appliqué au gain RECALCULÉ.
    if meilleur !== nothing && isfinite(gain) && gain <= min_bic_gain_structure &&
       gain > -_M7_REATTRIBUTION_FENETRE
        cibles_r = collect(String, PK_MODELS[meilleur.structure].params)
        _, _, _, _, nouveaux_r = _m7_masque_traduit(collect(String, s.param_names), s.iiv_mask, cibles_r)
        ajuster_r = function (eff)
            f = first(_m7_fit_structure(engine, s, meilleur.structure, subjects, df, kept_ids;
                                        opts=opts, compute_se=false, effets_imposes=eff,
                                        etage="M7_reattribution"))
            # Relever la cause consignée par l'ajustement : sans cela l'enregistrement de la passe
            # ne dit que « rien rendu » et la cause reste dans le journal du job.
            if f === nothing
                ech = get(s.verification, "m7_echecs_ajustement", Dict{String,Any}[])
                error(isempty(ech) ? "l'ajustement n'a rien rendu" : String(ech[end]["erreur"]))
            end
            return f
        end
        mieux, rec_r = _m7_reattribution(meilleur.effets, nouveaux_r, meilleur.fit.bic, ajuster_r)
        rec_r["structure"] = String(meilleur.structure)
        rec_r["fenetre"] = _M7_REATTRIBUTION_FENETRE
        rec_r["gain_avant"] = round(gain, digits=3)
        # Convergence exigée ici AUSSI : la règle d'O du 31/10 (« convergé, admissible et meilleur »)
        # ne connaît pas d'exception pour un ajustement produit par une passe interne.
        if mieux !== nothing && mieux.fit.converged
            g2 = isfinite(meilleur.bic_ref) ? meilleur.bic_ref - mieux.fit.bic : NaN
            rec_r["gain_apres"] = isfinite(g2) ? round(g2, digits=3) : nothing
            rec_r["bascule_debloquee"] = isfinite(g2) && g2 > min_bic_gain_structure
            meilleur = (structure=meilleur.structure, fit=mieux.fit, effets=mieux.effets,
                        perdus=meilleur.perdus, bic_ref=meilleur.bic_ref)
            gain = meilleur_gain = g2
        elseif mieux !== nothing
            rec_r["retenue"] = false
            rec_r["refus"] = "la variante gagnante n'a pas convergé"
        end
        s.verification["m7_reattribution"] = rec_r
        record!(s, "M7", rec_r["retenue"] === true ?
                "ré-attribution : $(get(rec_r, "deplacement", "?")) gagne $(get(rec_r, "gain", "?")) point(s) sur la rivale" :
                "ré-attribution sur « $(meilleur.structure) » : $(get(rec_r, "motif", "non tentée"))",
                "bic"; details=rec_r)
    end
    if meilleur === nothing || !isfinite(gain) || gain <= min_bic_gain_structure
        record!(s, "M7", "structure confirmée avec covariables : $(s.structure)", "bic";
                details=Dict{String,Any}("candidats" => candidats,
                                         "meilleur" => meilleur === nothing ? s.structure : meilleur.structure,
                                         "gain_vs_courante" => gain,
                                         # ⚠️ UN `null` ICI N'EST PAS UNE DONNÉE ABSENTE. `gain`
                                         # vaut `-Inf` quand AUCUN candidat n'a de gain fini —
                                         # chaque réajustement du sortant à jeu d'effets égal ayant
                                         # échoué ou n'ayant pas convergé — et le sérialiseur
                                         # l'écrit `null`. Sans ce champ, « aucune comparaison n'a
                                         # pu être établie » et « le gain n'a pas été consigné » se
                                         # liraient pareil. Les deux autres sites qui écrivent
                                         # `gain` exigent `gain > seuil`, donc fini : celui-ci est
                                         # le SEUL que le non-fini atteint.
                                         "gain_mesurable" => isfinite(gain),
                                         "comparaison" => "à jeu d'effets égal",
                                         "seuil" => min_bic_gain_structure))
        return false
    end
    # Bascule : l'état reçoit le nouveau modèle. Les décisions M3/M6/M4/M5 deviennent périmées par
    # construction (leur empreinte ne correspond plus) et la passe les rejoue sur cette structure.
    #
    # Le re-contrôle ajuste SANS erreurs-types (cinq structures, une FIM chacune serait le prix d'un
    # M2). La gagnante en a besoin : sans RSE, `parameter_estimability` ne peut rendre que
    # `undetermined_diagnostics`, et C bloquerait chaque covariable du nouveau modèle. Une bascule
    # est rare ; elle paie UN ajustement de plus, avec erreurs-types, pour la seule structure retenue.
    if compute_se && meilleur.fit.rse === missing
        fit_se, effets_se, perdus_se = _m7_fit_structure(engine, s, meilleur.structure, subjects, df,
                                                         kept_ids; opts=opts, compute_se=true)
        if fit_se !== nothing && isfinite(fit_se.bic)
            meilleur = (structure=meilleur.structure, fit=fit_se, effets=effets_se, perdus=perdus_se)
        end
    end
    f = meilleur.fit

    # ── (c) UN CHANGEMENT DE STRUCTURE EXIGE UN CANDIDAT ADMISSIBLE ──────────────────────────
    # Troisième et dernier membre de la règle d'O : « convergé, admissible et meilleur ». Le gain
    # de BIC et la convergence sont déjà exigés plus haut ; l'admissibilité se contrôle ICI, et
    # pas dans la boucle, parce que c'est ici que les erreurs-types existent — la boucle ajuste
    # avec `compute_se=false` (cinq structures, une FIM chacune serait le prix d'un M2), et le
    # gagnant seul paie un ajustement avec erreurs-types juste au-dessus.
    #
    # CE QUE ÇA FERME, mesuré sur `apod_drug_07` : M7 y a basculé vers `2cmt_lag_Ffix` dont le
    # TLAG porte 358,1 % de RSE, en publiant `statut = clean`. Rien ne regardait l'admissibilité
    # du gagnant — seulement son gain de BIC, qui était réel (−1020,94 contre −1019,12).
    # Un gain de BIC acheté par un paramètre inestimable n'est pas une amélioration du modèle.
    #
    # ⚠️ « L'APPELANT N'A PAS DEMANDÉ LES ERREURS-TYPES » N'EST PAS « ON LES A DEMANDÉES ET ON NE
    # LES A PAS », et ma première version confondait les deux. Elle refusait la bascule dès que
    # `f.rse === missing`, donc aussi quand l'appelant avait passé `compute_se=false` — ce qui
    # transformait un drapeau de COÛT en drapeau de COMPORTEMENT : sous `compute_se=false`, M7 ne
    # basculait PLUS JAMAIS. Trouvé par le couloir MetaPK sur `m2_bic_arbitre.jl` (testset « M7
    # compare à jeu d'effets égal », 4 échecs), avec le bon contrôle : le même fichier sur HEAD
    # SANS son diff rendait les mêmes échecs, donc le rouge était le mien.
    #
    # LES DEUX CAS SONT DONC SÉPARÉS :
    #   · `compute_se == false` : l'appelant a DÉCLARÉ ne pas vouloir les erreurs-types (le cas des
    #     témoins à moteur factice, et de tout appelant qui ne paie pas de FIM). Le contrôle est
    #     SAUTÉ et déclaré sauté — on ne refuse pas une bascule parce qu'on n'a pas posé la
    #     question ;
    #   · `compute_se == true` et la ligne reste illisible : on a demandé les erreurs-types et on
    #     ne les a pas. C'est une ANOMALIE, pas un choix, et là on refuse.
    # En production `compute_se` vaut `true` par défaut, donc la garde reste armée là où elle
    # décide — et c'est sur ce chemin qu'elle refuse le TLAG à 358,1 % d'apod_drug_07.
    _ligne_gagnant = (!compute_se || f.rse === missing) ? nothing :
        fit_feature_row_engine(subjects, PK_MODELS[meilleur.structure], f,
                               empty_covmodel_g(length(subjects)))
    # V17-2 : le plafond d'une bascule est celui de M3 (50 %), le signalement à 30 % suit plus bas.
    _adm_gagnant = _ligne_gagnant === nothing ? nothing :
        admissibilite(_ligne_gagnant; plafond_rse_effets_fixes=SEUIL_RSE_PARAMETRE_M3)
    if !compute_se
        push!(s.warnings,
              "M7 : l'admissibilité du candidat « $(meilleur.structure) » n'a PAS été contrôlée — " *
              "l'appelant a passé `compute_se=false`, donc aucune erreur-type n'a été calculée. " *
              "La bascule n'est pas refusée pour autant : on ne refuse pas sur une question qu'on " *
              "n'a pas posée.")
    end
    if compute_se && (_adm_gagnant === nothing || !_adm_gagnant.admissible)
        _motif_adm = _adm_gagnant === nothing ?
            "erreurs-types indisponibles sur le gagnant — l'admissibilité n'est pas JUGEABLE" :
            join(_adm_gagnant.motifs, " · ")
        record!(s, "M7",
                "structure CONSERVÉE : « $(s.structure) » — le candidat « $(meilleur.structure) » " *
                "gagnait $(round(gain, digits=2)) point(s) de BIC mais n'est PAS admissible " *
                "($_motif_adm). Un gain de BIC acheté par un paramètre inestimable n'est pas une " *
                "amélioration du modèle (règle d'O du 2026-10-31 : convergé, admissible ET meilleur).",
                "admissibilite";
                details=Dict{String,Any}("candidats" => candidats,
                                         "candidat_refuse" => meilleur.structure,
                                         "gain_vs_courante" => gain,
                                         "motifs_admissibilite" => _motif_adm,
                                         "seuil" => min_bic_gain_structure))
        push!(s.warnings,
              "M7 : « $(meilleur.structure) » gagnait $(round(gain, digits=2)) point(s) de BIC " *
              "sur « $(s.structure) » mais a été REFUSÉE comme non admissible ($_motif_adm). " *
              "La structure de l'étage précédent est conservée.")
        return false
    end

    # ── (d) LE SIGNALEMENT DE M3, APPLIQUÉ À LA BASCULE (V17-2, propriétaire, 08/11) ─────────────
    # Une rivale admissible au plafond de 50 % mais au-dessus de 30 % est SIGNALÉE ; un sortant non
    # signalé de −2LL similaire (≤ TOL_M2LL_SIMILAIRE) lui est préféré. La comparaison de −2LL n'a de
    # sens qu'à jeu d'effets ÉGAL : si la rivale a perdu des effets, la préférence n'est pas jugée, et
    # l'enregistrement le dit.
    if compute_se && f.rse !== missing
        _sig_r = _m3_parametre_signale(f)
        _pref = isempty(meilleur.perdus) && _m7_prefere_le_sortant(f, s.rse_pct, s.ofv)
        s.verification["m7_signalement_bascule"] = Dict{String,Any}(
            "rivale" => String(meilleur.structure), "rivale_signalee" => _sig_r,
            "plafond_pct" => SEUIL_RSE_PARAMETRE_M3, "signalement_pct" => SEUIL_RSE_EFFETS_FIXES,
            "tolerance_m2ll" => TOL_M2LL_SIMILAIRE,
            "ofv_rivale" => _jn(f.ofv), "ofv_sortant" => _jn(s.ofv),
            "preference_jugee" => isempty(meilleur.perdus),
            "sortant_prefere" => _pref)
        if _pref
            record!(s, "M7",
                    "structure CONSERVÉE : « $(s.structure) » — « $(meilleur.structure) » gagnait " *
                    "$(round(gain, digits=2)) point(s) de BIC mais est SIGNALÉE (RSE > " *
                    "$(SEUIL_RSE_EFFETS_FIXES) %), et le sortant, non signalé, a un −2LL similaire " *
                    "(écart ≤ $(TOL_M2LL_SIMILAIRE)) : la règle de M3 le préfère.",
                    "admissibilite"; details=s.verification["m7_signalement_bascule"])
            return false
        end
        _sig_r && push!(s.warnings,
            "M7 : la bascule vers « $(meilleur.structure) » est retenue SIGNALÉE : une RSE d'effet " *
            "fixe dépasse $(SEUIL_RSE_EFFETS_FIXES) % (plafond $(SEUIL_RSE_PARAMETRE_M3) %).")
    end

    ancienne = s.structure
    s.structure = meilleur.structure
    s.structure_basis = "m7_recheck_with_covariates"
    s.param_names = copy(f.param_names)
    s.theta = copy(f.theta); s.omega = copy(f.omega); s.iiv_mask = copy(f.iiv_mask)
    s.iov = any(f.iov_mask); s.omega_k = copy(f.omega_k)
    s.rse_pct = f.rse === missing ? Float64[] : copy(f.rse)
    s.sigma_add = f.sigma_add; s.sigma_prop = f.sigma_prop
    s.bic = f.bic; s.ofv = f.ofv; s.converged = f.converged
    # LES MODES DU NOUVEAU POINT (V17-7). M7 est le DERNIER à écrire θ quand il adopte une autre
    # structure ; sans cet appel, l'état garderait les modes de M5 — que la clé refuserait (elle
    # porte la spécification), donc le départ chaud s'éteindrait en silence après une adoption.
    s.verification["modes_poses"] = "M7 : " * poser_modes!(s, f, subjects)
    # Les verdicts d'estimabilité sont ceux de CE fit : laisser ceux de M2 ferait juger par C
    # une structure que le pilier n'a plus. Le drapeau global est résumé des verdicts par paramètre
    # (M2 dispose en plus de la porte IWRES/VPC ; ici on ne l'a pas, et on ne l'invente pas).
    s.estimability_by_parameter = parameter_estimability(f; rse_max=STRUCT_RSE_MAX_PCT,
                                                         converged=f.converged)
    s.estimability = _m7_estimability_summary(s.estimability_by_parameter)
    for (i, e) in enumerate(meilleur.effets)
        i <= length(f.betas) && (e.beta = f.betas[i])
    end
    s.covariates = meilleur.effets
    appliquer_diagnostics!(s, fit_feature_row_engine(subjects, PK_MODELS[s.structure], f, empty_covmodel_g(length(subjects))), f)
    s.diagnostics["m2_chemin"] = chemin
    isempty(meilleur.perdus) || push!(s.warnings,
        "M7 : effet(s) sans équivalent sur $(s.structure), abandonné(s) : $(join(meilleur.perdus, ", "))")
    record!(s, "M7", "structure RE-CHOISIE avec covariables : $ancienne → $(s.structure)", "bic";
            delta_bic=round(gain, digits=2),
            details=Dict{String,Any}("candidats" => candidats, "gain_vs_courante" => gain,
                                     "seuil" => min_bic_gain_structure,
                                     "effets_perdus" => meilleur.perdus))
    return true
end

function _m7_replay_order(stale::Vector{String})::Vector{String}
    ss = Set(stale)
    "M3" in ss && return ["M3", "M6", "M4", "M5"]
    "M6" in ss && return ["M6", "M4", "M5"]
    "M4" in ss && return ["M4", "M5"]
    "M5" in ss && return ["M5"]
    return String[]
end

"""
    _m7_cle_cycle(s) -> String

LA CLÉ DU CYCLE = `model_digest` + `n_transit` (O, 10/11). `model_digest` ignore la longueur de
chaîne quand le nom de structure ne la porte pas (`2cmt_transit_Ffix` avec n = 3 ou 4 dans
`n_transit`, campagne v1.6.8), et c'est CONSERVATEUR pour la péremption — au pire on rejoue pour
rien —, mais FAUX pour un cycle : deux fins de passe de même empreinte et de longueur différente
seraient déclarées « cycle » sans que le modèle soit revenu sur lui-même, et ce faux statut serait
publié dans le manifeste. Depuis la décision d'O du 10/11, la péremption compare la MÊME clé
(`cle_specification`, state/model_state.jl) : l'omission y faisait MANQUER un rejeu.
"""
_m7_cle_cycle(s) = cle_specification(s)

"""
    _m7_cycle(fins, courante, perimees, passe) -> Union{Dict, Nothing}

V17-8 (a), O le 10/11 : M7 TOURNE-T-IL EN ROND ? `fins[k+1]` est la spécification du modèle
(`_m7_cle_cycle` : structure, longueur de chaîne, η, IOV, erreur, effets avec leur forme, flux — pas
les estimations, qui bougent d'une passe à l'autre sans que le modèle change) en fin de passe `k`, `fins[1]` celle de
l'entrée de M7. Si la spécification de fin de la passe `passe` en répète une déjà vue ET que des
décisions restent périmées, rejouer referait le même chemin : c'est un cycle. Rend les membres
(spécifications de fin de passe, de la répétée à la dernière), la passe où la répétition est vue et
celle à laquelle elle revient. Une spécification répétée SANS décision périmée est une convergence,
jamais un cycle. Aucune règle de verdict ici : le modèle publié reste le dernier (le choix d'un
membre au BIC attend une règle pré-enregistrée, O le 10/11).

Mesuré sur la tobramycine v1.6.8 : en passe 2, M5 rebascule l'erreur de proportionnelle à combinée
et périme de nouveau M6 et M4 — le cas qui a fait poser la question.
"""
function _m7_cycle(fins::Vector{String}, courante::String, perimees::Vector{String}, passe::Int)
    isempty(perimees) && return nothing
    j = findfirst(==(courante), fins)
    j === nothing && return nothing
    return Dict{String,Any}("vu_a_la_passe" => passe, "retour_a_la_passe" => j - 1,
                            "longueur" => passe - (j - 1), "membres" => fins[j:end],
                            "perimees" => copy(perimees))
end

function _m7_watched_stages(s::ModelState)::Vector{String}
    any(d -> d.stage == "M6", s.history) && return ["M6", "M4", "M5"]
    return ["M3", "M4", "M5"]
end

# ── LE PLAFOND DE PRÉCISION VAUT POUR LE MODÈLE PUBLIÉ (propriétaire, 2026-11-07) ──────────────────
# M3 juge ses effets sur SON ajustement, et M6, M4, M5 réajustent ensuite. Mesuré sur Woillard au
# commit faafad10 : STUDY→V2 entre avec V2 à 42 %, et le modèle final porte V2 = 5 060 L (RSE 226 %)
# et ce β à 81 %. Un pharmacométricien simplifie un tel modèle. Le retrait se fait donc UNE fois le
# modèle complet, et il n'est jamais ré-essayé : l'effet ne peut pas revenir par un rejeu de M3.

"""
    _m7_effet_a_retirer(effets, rse_parametres) -> indice ou nothing

Quel effet retirer pour que le modèle final respecte son plafond ? D'abord le β le plus imprécis s'il
atteint le plafond. Sinon, si un paramètre structurel le dépasse, le β le plus imprécis parmi ceux qui
agissent SUR CE paramètre : retirer un effet sain ailleurs ne le réparerait pas (mesuré sur le bras IOV,
où V2 porte 120 % sans aucun effet et où la règle de M3 retirait tout). Sans RSE finie, le critère n'est
pas évaluable et ne retire rien, comme en M3.
"""
function _m7_effet_a_retirer(effets, rse_parametres)
    isempty(effets) && return nothing
    rb = [isfinite(e.rse) ? e.rse : -Inf for e in effets]
    i = argmax(rb)
    rb[i] >= SEUIL_RSE_PARAMETRE_M3 && return i
    hors = Set(String(p) for (p, r) in rse_parametres if isfinite(r) && r > SEUIL_RSE_PARAMETRE_M3)
    cand = [j for (j, e) in enumerate(effets) if String(e.parameter) in hors]
    isempty(cand) && return nothing
    return cand[argmax(rb[cand])]
end

function _m7_garde_precision_finale!(s::ModelState, subjects, df, kept_ids::Vector{String};
                                     opts, engine::PKEngine)
    retraits = Dict{String,Any}[]
    m = PK_MODELS[s.structure]
    cm = empty_covmodel_g(length(subjects))
    while true
        _m10_rafraichir_covariables_depuis_l_ajustement_final!(s)
        effets = [(parameter=c.parameter, rse=c.rse_pct) for c in s.covariates]
        i = _m7_effet_a_retirer(effets, zip(s.param_names, s.rse_pct))
        i === nothing && break
        c = s.covariates[i]
        avant = s.covariates
        bic_avant, ofv_avant = s.bic, s.ofv
        s.covariates = avant[setdiff(1:length(avant), [i])]
        cov_eff, cov_map = _m5_covariate_model(s, df, kept_ids)
        err = Symbol(s.residual_error)
        fit = first(ajuster_candidat(etage="M7", quoi="le retrait de $(c.covariate)->$(c.parameter)") do
            engine_fit(engine, s.structure, subjects, _init_from_state(s); opts=opts,
                       iiv_mask=isempty(s.iiv_mask) ? nothing : s.iiv_mask, compute_se=true,
                       residual_error=err, covariate_effects=cov_eff, subject_covariates=cov_map,
                       source_dataset=s.dataset, source_dv_scale=s.dv_scale)
        end)
        if fit === nothing || !isfinite(fit.bic)
            s.covariates = avant
            push!(s.warnings, "M7/précision : le retrait de $(c.covariate)->$(c.parameter) n'a pas " *
                              "abouti ; l'effet reste, au-dessus du plafond")
            break
        end
        s.sigma_add = fit.sigma_add
        s.sigma_prop = fit.sigma_prop
        s.theta = copy(fit.theta)
        s.omega = copy(fit.omega)
        s.rse_pct = fit.rse === missing ? Float64[] : copy(fit.rse)
        s.bic = fit.bic
        s.ofv = fit.ofv
        s.converged = fit.converged
        appliquer_diagnostics!(s, fit_feature_row_engine(subjects, m, fit, cm), fit)
        push!(retraits, Dict{String,Any}("effet" => "$(c.covariate)->$(c.parameter)",
                                         "rse_beta_pct" => _jn(c.rse_pct),
                                         "bic_avant" => _jn(bic_avant), "bic_apres" => _jn(s.bic),
                                         "ofv_avant" => _jn(ofv_avant), "ofv_apres" => _jn(s.ofv)))
        println("[M7/précision] RETIRE $(c.covariate)->$(c.parameter) (RSE $(round(c.rse_pct, digits=1)) %) · " *
                "BIC $(round(bic_avant, digits=2)) → $(round(s.bic, digits=2))")
        flush(stdout)
    end
    s.verification["m7_precision_finale"] = Dict{String,Any}(
        "plafond_rse_pct" => SEUIL_RSE_PARAMETRE_M3, "n_retraits" => length(retraits),
        "retraits" => retraits)
    isempty(retraits) && return nothing
    push!(s.warnings, "M7/précision : effet(s) retiré(s) du modèle final, au-dessus du plafond de " *
                      "$(SEUIL_RSE_PARAMETRE_M3) % : " * join([r["effet"] for r in retraits], ", "))
    # Les décisions précédentes portent sur le modèle d'avant le retrait : elles sont ré-estampillées
    # ici, sans être rejouées, pour que l'état ne se dise pas périmé.
    for w in _m7_watched_stages(s)
        record!(s, w, "modèle simplifié par la garde de précision finale", "precision";
                details=Dict{String,Any}("retraits" => retraits, "decision_rejouee" => false))
    end
    save_state(s)
    return nothing
end

function run_m7(s::ModelState, subjects, df, kept_ids::Vector{String};
                opts, engine::PKEngine=engine_from_name(s.engine),
                max_loops::Int=3,
                m3_dbic_threshold::Float64=2.0,
                # ⚠️ PAS DE LITTÉRAL ICI : c'était 75.0, la valeur que la ligne 9 (c) du gel a
                # remplacée par 50 dans `run_m3`. M7 rejoue M3 avec SES défauts, et `run_all.jl`
                # ne lui passe pas celui-là : chaque re-boucle RE-RELÂCHAIT donc la règle, et une
                # covariable écartée à 50 par M3 pouvait rentrer à 75 par M7. Cinquième fois que
                # deux points d'entrée du pilier divergent sur un réglage ; la constante partagée
                # est le seul remède, un littéral recopié se périme en silence.
                m3_rse_max::Float64=SEUIL_RSE_OMEGA_ERREUR,
                m3_corr_threshold::Float64=0.15,
                m3_max_candidates::Int=12,
                # ⚠️ LA MÊME CONSTANTE QUE LE PREMIER PASSAGE. Ce défaut valait 1, contre 6
                # pour `run_m3`, et aucun lanceur ne le passait : tous les rejeux étaient donc
                # plafonnés à UN effet. Un plafond qui diffère entre un passage et son rejeu est
                # un choix de modèle que personne n'a écrit (O, 2026-10-31).
                m3_max_select::Int=M3_MAX_SELECT_PAR_DEFAUT,
                # ⚠️ ET LE MODE DE SÉLECTION SE PROPAGE, pour la même raison. Il n'était pas
                # passé du tout : le rejeu prenait le défaut de `run_m3`. Les deux coïncidaient
                # par accident depuis L30, mais un lanceur qui passe `--selection conditional`
                # au premier passage laissait le rejeu en `proposition` — et le MODE change
                # l'algorithme, pas seulement un plafond.
                m3_selection::AbstractString=M3_SELECTION_PAR_DEFAUT,
                m6_shapes::Vector{String}=copy(M6_DEFAULT_SHAPES),
                m6_corr_threshold::Float64=0.10,
                m6_min_bic_gain::Float64=2.0,
                m6_rse_beta_max::Float64=75.0,
                m6_max_candidates::Int=16,
                m6_max_select::Int=4,
                m6_backward::Bool=true,
                m4_max_iov_candidates::Int=0,
                m4_min_bic_gain::Float64=2.0,
                m4_refine_iiv::Bool=true,
                m4_iiv_shrinkage_threshold::Float64=0.50,
                m4_min_iiv_bic_gain::Float64=2.0,
                m4_max_iiv_drop_candidates::Int=0,
                recheck_structure::Bool=true,
                min_bic_gain_structure::Float64=MIN_BIC_GAIN_STRUCTURE,
                compute_se::Bool=true)
    engine isa SaemUDEEngine ||
        error("M7 : le rejeu automatique staged est disponible pour SaemUDEEngine seulement")
    max_loops >= 0 || error("M7 : max_loops doit être >= 0")

    watched = _m7_watched_stages(s)
    initial_stale = stale_stages(s, watched)
    replay_log = Dict{String,Any}[]
    if isempty(initial_stale) && !recheck_structure
        record!(s, "M7", "aucune décision périmée", "loop";
                details=Dict{String,Any}("initial_stale" => String[],
                                         "final_stale" => String[],
                                         "n_passes" => 0,
                                         "max_loops" => max_loops,
                                         "status" => "clean",
                                         "watched" => watched))
        save_state(s)
        return s
    end

    fins = String[_m7_cle_cycle(s)]     # spécification en fin de passe ; [1] = entrée de M7
    cycle = nothing
    for pass in 1:max_loops
        s.loop_pass = pass
        # Re-contrôle structural EN TÊTE de passe, avec le modèle courant. Une bascule périme
        # M3/M6/M4/M5 par construction : la passe les rejoue toutes sur la nouvelle structure.
        bascule = recheck_structure && _m7_recheck_structure!(s, subjects, df, kept_ids;
                                                            opts=opts, engine=engine,
                                                            min_bic_gain_structure=min_bic_gain_structure,
                                                            compute_se=compute_se)
        watched = _m7_watched_stages(s)
        stale = stale_stages(s, watched)
        bascule && (stale = unique(vcat(["M3"], stale)))
        isempty(stale) && break
        order = _m7_replay_order(stale)
        isempty(order) && break
        push!(replay_log, Dict{String,Any}("pass" => pass,
                                           "stale_before" => copy(stale),
                                           "replayed" => copy(order)))
        for stage in order
            if stage == "M3"
                s = run_m3(s, subjects, df, kept_ids; opts=opts, engine=engine,
                           dbic_threshold=m3_dbic_threshold,
                           rse_max=m3_rse_max,
                           corr_threshold=m3_corr_threshold,
                           max_candidates=m3_max_candidates,
                           max_select=m3_max_select,
                           selection=m3_selection,
                           compute_se=compute_se)
            elseif stage == "M6"
                s = run_m6(s, subjects, df, kept_ids; opts=opts, engine=engine,
                           shapes=m6_shapes,
                           corr_threshold=m6_corr_threshold,
                           min_bic_gain=m6_min_bic_gain,
                           rse_beta_max=m6_rse_beta_max,
                           max_candidates=m6_max_candidates,
                           max_select=m6_max_select,
                           backward=m6_backward,
                           compute_se=compute_se)
            elseif stage == "M4"
                s = run_m4(s, subjects, df, kept_ids; opts=opts, engine=engine,
                           max_iov_candidates=m4_max_iov_candidates,
                           min_bic_gain=m4_min_bic_gain,
                           refine_iiv=m4_refine_iiv,
                           iiv_shrinkage_threshold=m4_iiv_shrinkage_threshold,
                           min_iiv_bic_gain=m4_min_iiv_bic_gain,
                           max_iiv_drop_candidates=m4_max_iiv_drop_candidates,
                           compute_se=compute_se)
            elseif stage == "M5"
                s = run_m5(s, subjects; opts=opts, engine=engine, df=df,
                           kept_ids=kept_ids)
            end
        end
        # V17-8 (a) : une spécification de fin de passe déjà vue, avec des décisions encore
        # périmées, ferait rejouer le même chemin. On s'arrête et on le dit (`_m7_cycle`).
        courante = _m7_cle_cycle(s)     # PAS model_digest seul : voir `_m7_cle_cycle`
        cycle = _m7_cycle(fins, courante, stale_stages(s, _m7_watched_stages(s)), pass)
        push!(fins, courante)
        cycle === nothing || break
    end

    watched = _m7_watched_stages(s)
    final_stale = stale_stages(s, watched)
    status = cycle !== nothing ? "cycle" : isempty(final_stale) ? "clean" : "max_loops_reached"
    if cycle !== nothing
        push!(s.warnings, "M7 : CYCLE de spécifications vu à la passe $(cycle["vu_a_la_passe"]) " *
                          "(retour à la passe $(cycle["retour_a_la_passe"]), $(cycle["longueur"]) " *
                          "membre(s)) ; le modèle publié est le dernier, décisions périmées : " *
                          join(final_stale, ", "))
    elseif !isempty(final_stale)
        push!(s.warnings, "M7 : décisions encore périmées après $(max_loops) passe(s) : " *
                          join(final_stale, ", "))
    end
    record!(s, "M7",
            isempty(final_stale) ? "rejeu terminé" :
            cycle !== nothing ? "cycle vu à la passe $(cycle["vu_a_la_passe"]) : " *
                                "$(join(final_stale, ", ")) encore périmées" :
            "rejeu incomplet : $(join(final_stale, ", ")) encore périmées",
            "loop";
            details=Dict{String,Any}("initial_stale" => initial_stale,
                                     "final_stale" => final_stale,
                                     "n_passes" => length(replay_log),
                                     # V17-8 : le budget que ce statut juge. `n_passes` seul ne
                                     # distingue pas « 2 passes sur 2 » de « 2 passes sur 5,
                                     # arrêté propre », ni une réplication (`max_loops = 0`).
                                     "max_loops" => max_loops,
                                     "status" => status,
                                     "cycle" => cycle,
                                     "fins_de_passe" => fins,
                                     "watched" => watched,
                                     "replay_log" => replay_log))
    # Sous `max_loops = 0`, le modèle est imposé (réplication) : il se rapporte tel quel, imprécis ou non.
    if engine isa SaemUDEEngine && max_loops > 0 && !isempty(s.covariates)
        _m7_garde_precision_finale!(s, subjects, df, kept_ids; opts=opts, engine=engine)
    end
    save_state(s)
    return s
end
