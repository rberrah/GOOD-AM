# ─────────────────────────────────────────────────────────────────────────────
# M4 — IIV / IOV staged.
#
# Migration SAEM-UDE : M4 affine d'abord le masque IIV sur une structure fixe,
# puis teste l'IOV quand les données portent plusieurs occasions par patient
# (`ORIG_ID`). Les comparaisons restent intra-moteur, même structure, même
# modèle d'erreur résiduelle et même budget SAEM.
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

function _m4_residual_symbol(s::ModelState)::Symbol
    r = lowercase(strip(s.residual_error))
    r in ("add", "additive") && return :additive
    r in ("prop", "proportional") && return :proportional
    return :combined
end

function _m4_subject_covariates(s::ModelState, df, kept_ids::Vector{String})
    isempty(s.covariates) && return Dict{String,Dict{String,Float64}}()
    df === nothing && error("M4/saemude : df requis pour reconstruire les covariables M3")
    isempty(kept_ids) && error("M4/saemude : kept_ids requis pour reconstruire les covariables M3")
    return _covariate_map_for_effects(df, kept_ids, s.covariates; context="M4/saemude")
end

"""    message_aucune_occasion(col_occ, candidats, demande) -> String

LE MESSAGE DE REFUS QUAND LE NOYAU NE VERRA AUCUNE OCCASION — un seul, pour les DEUX chemins.

⚠️ POURQUOI IL EST PARTAGE. Jusqu'au 2026-10-29 ce diagnostic n'existait que sur le chemin de l'IOV
IMPOSEE. Sur le chemin de DECOUVERTE, le meme test ecrivait silencieusement
`status = not_applicable` — et la passe L16 (job 1704354) a consomme des heures de noeud pour rendre
ZERO IOV sur 39 jeux, parce que le corpus encode UN ID PAR OCCASION (140 ID, une seule valeur d'OCC
chacun, le patient dans ORIG_ID). « Aucune IOV trouvee » et « aucune IOV CHERCHABLE » s'ecrivaient
pareil. Un refus pose sur une branche n'est pas une garde : la branche soeur herite du silence.
"""
function message_aucune_occasion(col_occ::AbstractString, candidats::Vector{String},
                                 demande::AbstractString; etape::AbstractString="M4")
    # ⚠️ L'ÉTAPE EST UN ARGUMENT. Le message est partagé par deux chemins levés à deux endroits —
    # après M0 pour la découverte, dans M4 pour l'IOV imposée — et un diagnostic qui nomme la
    # mauvaise étape envoie son lecteur chercher au mauvais endroit. Défaut déjà payé ici sur un
    # message qui affirmait toujours « la vraisemblance est indéfinie ».
    return etape * " : " * demande * " mais LE NOYAU NE VERRA AUCUNE OCCASION. Son chargeur ne cherche " *
        "que OCC, OCCASION, OCCID, VISIT ; " *
        (isempty(col_occ) ? "aucune de ces colonnes n'est presente. " :
         "la colonne `$col_occ` existe mais aucun ID n'en porte plus d'une valeur. ") *
        (isempty(candidats) ? "" :
         "Colonne(s) qui RESSEMBLENT a une etiquette d'occasion (constantes dans chaque ID, " *
         "variables entre les ID d'un meme ORIG_ID) : " * join(candidats, ", ") * ". ") *
        "Avec une occasion par sujet, kappa est inidentifiable et l'ajustement rendrait la " *
        "reponse NON-IOV sous l'etiquette IOV - c'est ce qui s'est produit le 2026-10-11 (job " *
        "1435993_4, 4 h 57, BIC identique au bit a la ligne iiv_baseline, omega_k_max = NaN, etat " *
        "iov = false) puis le 2026-10-29 (job 1704354, ZERO IOV sur 39 jeux, 24 fichiers " *
        "M4_iiv_iov.csv sur 24 a `not_applicable`). REMEDE : fournir un jeu ou ID est le PATIENT " *
        "et la colonne d'occasion s'appelle OCC. Pour le corpus, " *
        "`scripts/pillar_b/reclefer_corpus_occasions.py` ecrit cette copie derivee dans " *
        "artifacts/corpus_v1_occ/. Pour la replique Woillard, ce jeu existe deja au codage NONMEM " *
        "(ID = patient, OCC = PERI, EVID = 4 a la premiere dose de chaque occasion, 73 sujets)."
end

"""
    _m4_occasions_lues_par_le_noyau(df) -> (colonne, n_occ_max, candidats)

Ce que le NOYAU verra comme occasions — pas ce que M4 peut DÉDUIRE.

⚠️ POURQUOI CETTE DISTINCTION EXISTE, et elle a coûté 4 h 57 (job 1435993_4) plus un bras annulé de
17 h 51. La porte d'entrée de l'IOV était `_m4_occ_pat`, qui lit `ORIG_ID` et rendait « 186 profils
→ 73 patients ». M4 concluait donc que l'IOV était applicable et passait ce regroupement en
`occ_pat`. Mais `occ_pat` n'est lu NULLE PART dans le noyau : le noyau dérive ses occasions de la
colonne que SON chargeur cherche — `OCC`, `OCCASION`, `OCCID`, `VISIT` — et de rien d'autre. Sur
`woillard_2011.csv`, dont la colonne d'occasion s'appelle `PERI`, il voyait donc un sujet par profil
et une occasion chacun : κ inidentifiable, et la réponse NON-IOV rendue sous l'étiquette IOV, sans
que rien ne plante.

La porte doit donc interroger le CHARGEUR, pas `ORIG_ID`. `candidats` nomme les colonnes qui
ressemblent à une étiquette d'occasion — constantes DANS chaque `ID` mais prenant plusieurs valeurs
parmi les `ID` d'un même `ORIG_ID` — pour que le refus dise quoi renommer.
"""
function _m4_occasions_lues_par_le_noyau(df)
    df === nothing && return ("", 0, String[])
    noms = String.(propertynames(df))
    idsym = :ID in propertynames(df) ? :ID : propertynames(df)[1]
    col = ""
    # La liste vient de `base_utils.jl` : une seule recopie de celle du chargeur, pas deux.
    for k in COLONNES_OCCASION_DU_NOYAU
        if k in noms
            col = k
            break
        end
    end
    n_max = 0
    if !isempty(col)
        for sdf in groupby(df, idsym)
            n_max = max(n_max, length(unique(sdf[!, Symbol(col)])))
        end
    end
    candidats = String[]
    if :ORIG_ID in propertynames(df)
        for nm in noms
            (nm == String(idsym) || nm == "ORIG_ID" || nm == col) && continue
            sym = Symbol(nm)
            all(length(unique(sdf[!, sym])) == 1 for sdf in groupby(df, idsym)) || continue
            any(length(unique(sdf[!, sym])) > 1 for sdf in groupby(df, :ORIG_ID)) &&
                push!(candidats, nm)
        end
    end
    return (col, n_max, candidats)
end

function _m4_occ_pat(df, kept_ids::Vector{String})
    df === nothing && return nothing, 0
    isempty(kept_ids) && return nothing, 0
    occ_pat, n_pat = patient_index_for(df, kept_ids)
    if length(occ_pat) == length(kept_ids) && n_pat < length(kept_ids)
        return occ_pat, n_pat
    end
    return nothing, n_pat
end

# ─────────────────────────────────────────────────────────────────────────────
# L'IOV IMPOSÉE — PARCE QUE NOTRE MOTEUR EST LE SEUL À POUVOIR L'ESTIMER ICI
#
# Mesuré par le couloir O le 2026-10-03 sur `woillard_2011.csv` en codage NONMEM : nlmixr2 5.0.2 ne
# sait PAS estimer le modèle complet de Woillard. Son SAEM avec IOV diverge dès la première
# itération (`add.sd` 0,32 → 17, paramètres à 1e20 à l'itération 100) parce que les termes d'IOV y
# entrent comme des paramètres fixes ; son FOCEi coûte ~35 min par ÉVALUATION — l'optimisation
# interne de jusqu'à vingt η par patient tourne sur un seul cœur — soit ~12 h par itération externe,
# et le job a été annulé après neuf heures sans une itération. nlmixr2 ÉVALUE en revanche très bien
# un jeu de paramètres IOV FIXÉ (Table 4 publiée → 6050,7 pour 6099, aucun sujet en échec).
#
# Donc : notre moteur estime, nlmixr2 évalue. C'est exactement l'évaluateur commun du cap §10.2, et
# cela fait de ce bras la SEULE estimation du modèle complet publié. Pour qu'il soit évaluable, il
# faut une spécification ÉCRITE, pas découverte — d'où l'imposition, calquée sur `--covariates` de
# M3 : mode de VALIDATION contre un modèle publié, jamais de découverte, et l'état le dit.
#
# `_m4_iov_candidates` propose déjà un masque `all_active` qui, restreint par `parameters`, est la
# bonne spécification — mais il la soumet au BIC. Un BIC qui la rejette ne rendrait AUCUNE estimation
# du modèle publié, et c'est précisément ce qu'on doit livrer.
# ─────────────────────────────────────────────────────────────────────────────
"""Le masque d'IOV imposé, résolu contre la structure RÉELLE, ou un refus qui nomme le manque."""
function _m4_iov_masque_impose(param_names::Vector{String}, demandes::Vector{String})
    pars = Dict(uppercase(p) => i for (i, p) in enumerate(param_names))
    masque = falses(length(param_names))
    retenus = String[]
    for d in demandes
        cle = uppercase(strip(d))
        isempty(cle) && continue
        haskey(pars, cle) || error(
            "M4/IOV imposée : la structure n'a pas de paramètre « $d » (paramètres : " *
            join(param_names, ", ") * "). Un terme d'IOV n'est PAS rabattu sur un paramètre " *
            "voisin : le modèle évalué ne serait plus celui qu'on croit comparer.")
        masque[pars[cle]] = true
        push!(retenus, param_names[pars[cle]])
    end
    isempty(retenus) && error("M4/IOV imposée : aucun paramètre valide dans « $(join(demandes, ",")) »")
    return masque, retenus
end

function _m4_iov_candidates(param_names::Vector{String}, iiv_mask::Vector{Bool};
                            parameters::Vector{String}=String[],
                            max_candidates::Int=0)
    active = collect(eachindex(param_names))
    requested = Set(parameters)
    if !isempty(requested)
        active = [i for i in active if param_names[i] in requested]
    end
    priority = Dict("CL" => 1, "V" => 2, "V1" => 2, "KA" => 3, "Q" => 4, "V2" => 5)
    sort!(active, by=i -> get(priority, param_names[i], 100 + i) +
                          ((i <= length(iiv_mask) && iiv_mask[i]) ? 0 : 50))
    masks = Vector{Bool}[]
    labels = String[]
    for i in active
        mask = falses(length(param_names)); mask[i] = true
        push!(masks, mask); push!(labels, param_names[i])
    end
    if length(active) > 1
        mask = falses(length(param_names)); mask[active] .= true
        push!(masks, mask); push!(labels, "all_active")
    end
    if max_candidates > 0 && length(masks) > max_candidates
        masks = masks[1:max_candidates]
        labels = labels[1:max_candidates]
    end
    return collect(zip(labels, masks))
end

_m4_mask_string(mask::AbstractVector{Bool}) = join(Int.(mask), "")

function _m4_fit_status(fit::EngineFit)
    return fit.converged ? "convergé" : "non convergé"
end

function _m4_omega_max(fit::EngineFit)
    vals = [x for x in fit.omega if isfinite(x)]
    return isempty(vals) ? NaN : maximum(vals)
end

function _m4_omega_k_max(fit::EngineFit, iov_mask::AbstractVector{Bool})
    vals = [fit.omega_k[i] for i in eachindex(fit.omega_k)
            if i <= length(iov_mask) && iov_mask[i] && isfinite(fit.omega_k[i])]
    return isempty(vals) ? NaN : maximum(vals)
end

function _m4_row(; decision_type::AbstractString, candidate::AbstractString,
                 status::AbstractString, bic::Real=NaN,
                 delta_bic_vs_current::Real=NaN, converged::Bool=false,
                 iiv_mask::AbstractString="", iov_mask::AbstractString="",
                 n_iiv_active::Int=0, n_iov_active::Int=0,
                 omega_max::Real=NaN, omega_k_max::Real=NaN,
                 shrinkage_pct::Real=NaN, dropped::Bool=false,
                 note::AbstractString="")
    return (decision_type=String(decision_type), candidate=String(candidate),
            status=String(status), bic=Float64(bic),
            delta_bic_vs_current=Float64(delta_bic_vs_current),
            converged=converged, iiv_mask=String(iiv_mask), iov_mask=String(iov_mask),
            n_iiv_active=n_iiv_active, n_iov_active=n_iov_active,
            omega_max=Float64(omega_max), omega_k_max=Float64(omega_k_max),
            shrinkage_pct=Float64(shrinkage_pct), dropped=dropped, note=String(note))
end

function _m4_jsonable_details(d::Dict{String,Any})
    out = Dict{String,Any}()
    for (k, v) in d
        out[k] = v isa Float64 ? _jn(v) :
                 v isa Vector{Float64} ? [_jn(x) for x in v] :
                 v
    end
    return out
end

function _m4_shrinkage_vector(subjects, m::PKStructModel, fit::EngineFit)::Vector{Float64}
    row = fit_feature_row_engine(subjects, m, fit, empty_covmodel_g(length(subjects)))
    return [_num(get(row, "eta_shrinkage_$p", NaN)) for p in fit.param_names]
end

function _m4_apply_fit!(s::ModelState, subjects, m::PKStructModel, fit::EngineFit)
    s.theta = copy(fit.theta)
    s.omega = copy(fit.omega)
    s.iiv_mask = copy(fit.iiv_mask)
    s.iov = any(fit.iov_mask)
    s.omega_k = copy(fit.omega_k)
    s.rse_pct = fit.rse === missing ? Float64[] : copy(fit.rse)
    s.sigma_add = fit.sigma_add
    s.sigma_prop = fit.sigma_prop
    s.bic = fit.bic
    s.ofv = fit.ofv
    s.converged = fit.converged
    appliquer_diagnostics!(s, fit_feature_row_engine(subjects, m, fit, empty_covmodel_g(length(subjects))), fit)
    return s
end

function _m4_refine_iiv_saemude(engine::SaemUDEEngine, s::ModelState, subjects,
                                m::PKStructModel, init, base_fit::EngineFit;
                                opts, residual_error::Symbol,
                                cov_effects::AbstractVector,
                                subject_covariates::AbstractDict,
                                shrinkage_threshold::Float64=0.50,
                                min_bic_gain::Float64=2.0,
                                max_drop_candidates::Int=0)
    rows = NamedTuple[]
    best = base_fit
    mask = copy(best.iiv_mask)
    dropped = String[]
    count(mask) <= 1 && return best, mask, rows, dropped

    while count(mask) > 1
        shrink = _m4_shrinkage_vector(subjects, m, best)
        order = [i for i in eachindex(mask)
                 if mask[i] && i <= length(shrink) && isfinite(shrink[i]) &&
                    shrink[i] >= shrinkage_threshold]
        # ⚠️ MESURÉ LE 2026-10-13 : le seuil de shrinkage écartait des retraits que le BIC acceptait
        # LARGEMENT, et sur un jeu où la vérité du générateur est connue. APOD drug_06 (2cmt_lag,
        # générateur à sd = 0 sur KA et TLAG) : les shrinkages valaient KA 0,172, TLAG 0,370,
        # CL 0,000, Q 0,079, V1 0,409, V2 0,086 — **aucune n'atteint 0,50**, donc `order` était VIDE
        # et la boucle sortait sans RIEN essayer (« IIV active=6 »). Or le BIC, interrogé
        # directement, accepte les deux retraits que le générateur demande : **ΔBIC −12,32** pour KA
        # et **−30,42** pour TLAG, soit six et quinze fois le gain minimal de 2,0.
        #
        # La shrinkage répond « les estimations individuelles se sont-elles effondrées sur la
        # population ? ». Le BIC répond « cet ω se paie-t-il ? ». Ce sont DEUX QUESTIONS, et seule
        # la seconde décide — mais la première l'empêchait d'être posée.
        #
        # LE CORRECTIF EST BORNÉ : essayer tous les ω coûterait un ajustement par paramètre et par
        # passe, tenable sur 60 sujets et non sur Woillard (3 h 30 l'ajustement). On ajoute donc
        # EXACTEMENT UN candidat par passe — celui de plus petit ω², le plus susceptible de ne pas
        # se payer. Sur drug_06 cela suffit : TLAG (ω² = 0,00175) est le plus petit, son retrait est
        # accepté, puis KA (0,0209) devient le plus petit à la passe suivante. `min_bic_gain = 2,0`
        # continue de protéger contre un retrait marginal, et c'est lui qui décide, pas le seuil.
        #
        # C'est la leçon que M1 a déjà apprise au niveau des structures : le classement PRIORISE, il
        # ne RETIRE pas (« tous les candidats restent »).
        # (le candidat de plus petit ω² est ajouté APRÈS le tri et la troncature, voir plus bas)
        sort!(order, by=i -> (-shrink[i], i))
        max_drop_candidates > 0 && length(order) > max_drop_candidates &&
            (order = order[1:max_drop_candidates])
        # APRÈS la troncature, et c'est voulu : ce candidat a par construction la shrinkage la plus
        # basse, donc il trierait EN DERNIER et `max_drop_candidates` l'écarterait — le correctif
        # s'annulerait lui-même chez tout appelant qui borne le nombre de candidats.
        # ── INTERRUPTEUR DE VALIDATION APPARIÉE (protocole §9 (2), critère (b)) ──────────────────
        # Le protocole exige que ce correctif soit validé sur des simulations INDÉPENDANTES d'APOD et
        # ne soit GARDÉ que s'il améliore l'exactitude de l'ensemble d'IIV. Pour que la comparaison
        # soit appariée par construction — mêmes données, même graine, même binaire — les DEUX
        # comportements sortent d'ici. Défaut `1` : le comportement de a2f2bfe, donc aucun appelant
        # existant ne change. `PKDT_B_M4_CANDIDAT_MIN_OMEGA=0` restaure l'avant, où `order` restait
        # vide quand aucune shrinkage n'atteignait le seuil.
        if get(ENV, "PKDT_B_M4_CANDIDAT_MIN_OMEGA", "1") != "0"
            let actifs = [i for i in eachindex(mask) if mask[i]]
                if !isempty(actifs)
                    i_min = actifs[argmin([best.omega[i] for i in actifs])]
                    i_min in order || push!(order, i_min)
                end
            end
        end
        isempty(order) && break

        trials = NamedTuple[]
        for i in order
            trial = copy(mask)
            trial[i] = false
            # L29 — l'échéance de candidat, par le point unique. Un retrait d'η coupé par
            # l'horloge est NON ÉVALUÉ : son BIC ne peut pas décider de garder ou retirer l'η.
            fit, _coupe_i, _motif_i, _ = ajuster_candidat(etage="M4",
                                                       quoi="le retrait de l'η sur $(m.params[i])") do
                engine_fit(engine, s.structure, subjects, init; opts=opts, iiv_mask=trial,
                           compute_se=false, residual_error=residual_error,
                           covariate_effects=cov_effects,
                           subject_covariates=subject_covariates,
                           source_dataset=s.dataset, source_dv_scale=s.dv_scale)
            end
            if fit === nothing
                push!(rows, _m4_row(decision_type="iiv_drop", candidate=m.params[i],
                                    status=_coupe_i ? "not_evaluated_within_budget" : "exception",
                                    iiv_mask=_m4_mask_string(trial),
                                    n_iiv_active=count(identity, trial),
                                    shrinkage_pct=100.0 * shrink[i],
                                    note=_motif_i))
            end
            fit === nothing && continue
            dbic = fit.bic - best.bic
            gain = -dbic
            comparable_convergence = fit.converged || !best.converged
            admissible = isfinite(gain) && gain >= min_bic_gain && comparable_convergence
            push!(trials, (idx=i, fit=fit, mask=trial, dbic=dbic, gain=gain,
                           shrink=shrink[i], admissible=admissible,
                           note=comparable_convergence ? "" :
                                "essai non convergé contre une référence convergée"))
        end

        accepted = [t for t in trials if t.admissible]
        selected = isempty(accepted) ? nothing :
                   accepted[argmax([t.gain for t in accepted])]
        for t in trials
            is_selected = selected !== nothing && t.idx == selected.idx
            note = is_selected ? "dropped" : (t.admissible ? "accepted_not_best" : t.note)
            push!(rows, _m4_row(decision_type="iiv_drop", candidate=m.params[t.idx],
                                status=_m4_fit_status(t.fit), bic=t.fit.bic,
                                delta_bic_vs_current=t.dbic,
                                converged=t.fit.converged,
                                iiv_mask=_m4_mask_string(t.mask),
                                n_iiv_active=count(identity, t.mask),
                                omega_max=_m4_omega_max(t.fit),
                                shrinkage_pct=100.0 * t.shrink,
                                dropped=is_selected, note=note))
        end

        selected === nothing && break
        push!(dropped, m.params[selected.idx])
        mask = copy(selected.mask)
        best = selected.fit
    end
    return best, mask, rows, dropped
end

function run_m4(s::ModelState, subjects, df, kept_ids::Vector{String};
                opts, engine::PKEngine=engine_from_name(s.engine),
                max_iov_candidates::Int=0,
                min_bic_gain::Float64=2.0,
                refine_iiv::Bool=true,
                iiv_shrinkage_threshold::Float64=0.50,
                min_iiv_bic_gain::Float64=2.0,
                max_iiv_drop_candidates::Int=0,
                compute_se::Bool=true,
                parameters::Vector{String}=String[],
                iov_imposee::Vector{String}=String[],
                iov_init::Dict{String,Float64}=Dict{String,Float64}())
    engine isa SaemUDEEngine ||
        error("M4 : pas encore migrée pour le moteur legacy staged — utiliser scripts/run_pipeline.jl")
    isempty(s.structure) && error("M4 : aucune structure — M2 doit avoir tourné")
    m = PK_MODELS[s.structure]
    mask = isempty(s.iiv_mask) ? trues(length(s.param_names)) : copy(s.iiv_mask)
    init = _init_from_state(s)
    # Les variances d'IOV DÉCLARÉES voyagent par les clés réservées `IOV2_<PARAM>` que le noyau lit
    # sur le chemin `_fit_saem_iov` (cf. `SaemUDE.jl`). M0 les REFUSE — il n'ajuste pas d'IOV — donc
    # c'est ici, et seulement ici, qu'elles ont un sens.
    isempty(iov_init) || (init = merge(init, iov_init))
    # ── UN MASQUE D'IIV IMPOSÉ DÉSARME LA RECHERCHE D'IIV DE CET ÉTAGE ──────────────────────
    # Sinon M2 reçoit la spécification publiée et M4 la ré-cherche derrière lui : c'est exactement
    # le défaut déjà payé sur la longueur de chaîne (`_n4` imposé, M2 cherche quand même et rend
    # `_n2`). Imposer un NOM ne pince pas ce que le nom encode tant que l'étage qui le RE-CHERCHE
    # n'est pas désarmé. Le refus n'est pas silencieux : la ligne `iiv_baseline` porte la note.
    _iiv_imp_m4 = let v = get(s.verification, "iiv_imposee", nothing)
        v === nothing ? String[] :
        v isa AbstractString ? [String(strip(x)) for x in split(v, ",") if !isempty(strip(x))] :
        [String(x) for x in v]
    end
    _iiv_desarme_par_imposition = false
    if !isempty(_iiv_imp_m4) && refine_iiv
        refine_iiv = false
        _iiv_desarme_par_imposition = true
    end
    cov_effects = copy(s.covariates)
    subject_covariates = _m4_subject_covariates(s, df, kept_ids)
    residual_error = _m4_residual_symbol(s)
    rows = NamedTuple[]

    # ── L29 — L'AJUSTEMENT DE BASE DE L'ÉTAGE, ET LA RÈGLE QUI LUI EST PROPRE ─────────────────
    # Décision du propriétaire relayée par O le 2026-10-31 : « si l'ajustement de BASE d'un étage
    # est coupé, l'étage n'applique RIEN : il garde le modèle de l'étage précédent et se déclare
    # non lisible (budget) ». On ne LÈVE donc pas sur une coupure — lever ferait échouer tout le run
    # pour un motif de temps, alors que le modèle de l'étage précédent reste valide et publiable.
    # Une base qui MANQUE pour une autre raison reste une erreur : les deux ne se décident pas
    # pareil, et c'est pourquoi `ajuster_candidat` rend le drapeau séparément du `nothing`.
    base_fit, _coupe_b, _motif_b, _ = ajuster_candidat(etage="M4", quoi="l'ajustement de référence IIV") do
        engine_fit(engine, s.structure, subjects, init; opts=opts,
                   iiv_mask=Vector{Bool}(mask), compute_se=compute_se,
                   residual_error=residual_error,
                   covariate_effects=cov_effects,
                   subject_covariates=subject_covariates,
                   source_dataset=s.dataset, source_dv_scale=s.dv_scale)
    end
    if base_fit === nothing && _coupe_b
        record!(s, "M4", "NON LISIBLE (budget) : l'ajustement de référence a été coupé — " *
                "aucune décision d'IIV ni d'IOV n'est prise, le modèle de l'étage précédent est " *
                "conservé", "budget";
                details=Dict{String,Any}("motif" => _motif_b,
                                         "compteurs_candidats" => compteurs_candidats()))
        # ⚠️ ET ON SAUVE. Mesuré le 2026-10-31 en poursuivant une anomalie du contrôle apparié :
        # chaque étage appelle `save_state` à des points PRÉCIS, et un retour anticipé n'en traverse
        # aucun — la déclaration « non lisible (budget) » restait donc en mémoire et mourait avec le
        # processus. Une déclaration qui ne survit pas au disque est inerte, et `run_stage.jl`
        # exécute chaque étape dans un processus séparé. Le `isempty(s.outdir)` est pour les sondes
        # et les témoins, qui tournent sans répertoire de sortie.
        isempty(s.outdir) || save_state(s)
        return s
    end
    base_fit === nothing && error("M4/saemude : fit de référence IIV impossible — $_motif_b")
    push!(rows, _m4_row(decision_type="iiv_baseline", candidate="current",
                        status=_m4_fit_status(base_fit), bic=base_fit.bic,
                        delta_bic_vs_current=isfinite(s.bic) ? base_fit.bic - s.bic : NaN,
                        converged=base_fit.converged,
                        iiv_mask=_m4_mask_string(base_fit.iiv_mask),
                        n_iiv_active=count(identity, base_fit.iiv_mask),
                        omega_max=_m4_omega_max(base_fit),
                        note=refine_iiv ? "" :
                             _iiv_desarme_par_imposition ?
                             "iiv_refinement_disabled_car_masque_impose($(join(_iiv_imp_m4, "+")))" :
                             "iiv_refinement_disabled"))

    iiv_fit = base_fit
    iiv_dropped = String[]
    if refine_iiv
        iiv_fit, mask, iiv_rows, iiv_dropped =
            _m4_refine_iiv_saemude(engine, s, subjects, m, init, base_fit;
                                   opts=opts, residual_error=residual_error,
                                   cov_effects=cov_effects,
                                   subject_covariates=subject_covariates,
                                   shrinkage_threshold=iiv_shrinkage_threshold,
                                   min_bic_gain=min_iiv_bic_gain,
                                   max_drop_candidates=max_iiv_drop_candidates)
        append!(rows, iiv_rows)
        if !isempty(iiv_dropped) && compute_se
            # L29 — ce réajustement ne sert qu'à OBTENIR LES ERREURS-TYPES du modèle déjà
            # décidé. Coupé, il ne doit donc PAS effacer `iiv_fit` : on garderait sinon un
            # `nothing` là où une décision valide existe, et `_m4_apply_fit!` n'aurait plus rien à
            # appliquer. On conserve l'ajustement précédent, sans ses SE, ce qui est exactement la
            # dégradation attendue d'un budget trop court.
            _f_se, _, _motif_se, _ = ajuster_candidat(etage="M4",
                                                   quoi="le réajustement pour les erreurs-types") do
                engine_fit(engine, s.structure, subjects, init; opts=opts,
                           iiv_mask=Vector{Bool}(mask), compute_se=compute_se,
                           residual_error=residual_error,
                           covariate_effects=cov_effects,
                           subject_covariates=subject_covariates,
                           source_dataset=s.dataset, source_dv_scale=s.dv_scale)
            end
            if _f_se === nothing
                push!(rows, _m4_row(decision_type="iiv_se_refit", candidate="current",
                                    status="not_evaluated_within_budget",
                                    iiv_mask=_m4_mask_string(Vector{Bool}(mask)),
                                    n_iiv_active=count(identity, mask), note=_motif_se))
            else
                iiv_fit = _f_se
            end
        end
    end

    _m4_apply_fit!(s, subjects, m, iiv_fit)
    iiv_msg = isempty(iiv_dropped) ? "IIV conservée" :
              "IIV réduite : η retiré sur $(join(iiv_dropped, ", "))"

    # `occ_pat` n'est gardé QUE pour le compte rendu : il n'est plus passé au moteur, qui le REFUSE
    # (il n'a jamais été câblé). Le regroupement vient des DONNÉES.
    _, n_pat = _m4_occ_pat(df, kept_ids)
    col_occ, n_occ_max, candidats_occ = _m4_occasions_lues_par_le_noyau(df)
    if isempty(col_occ) || n_occ_max <= 1
        isempty(iov_imposee) ||
            error(message_aucune_occasion(col_occ, candidats_occ,
                                          "IOV IMPOSEE sur " * join(iov_imposee, ", ")))
        s.iov = false
        s.omega_k = Float64[]
        push!(rows, _m4_row(decision_type="iov", candidate="none",
                            status="not_applicable",
                            iiv_mask=_m4_mask_string(s.iiv_mask),
                            n_iiv_active=count(identity, s.iiv_mask),
                            note="aucun regroupement ORIG_ID multi-occasion"))
        CSV.write(joinpath(s.outdir, "M4_iiv_iov.csv"), DataFrame(rows))
        record!(s, "M4", "$iiv_msg ; IOV non applicable", "data";
                details=_m4_jsonable_details(Dict{String,Any}(
                    "n_patients" => n_pat,
                    "n_occasions" => length(kept_ids),
                    "reason" => "no_multi_occasion_grouping",
                    "refine_iiv" => refine_iiv,
                    "iiv_shrinkage_threshold" => iiv_shrinkage_threshold,
                    "min_iiv_bic_gain" => min_iiv_bic_gain,
                    "iiv_dropped" => iiv_dropped,
                    "iiv_mask" => _m4_mask_string(s.iiv_mask))))
        save_state(s)
        return s
    end

    impose = !isempty(iov_imposee)
    candidates = if impose
        masque, retenus = _m4_iov_masque_impose(copy(s.param_names), iov_imposee)
        println("[M4/IOV] spécification IMPOSÉE : κ sur ", join(retenus, ", "),
                " — mode de VALIDATION, pas de découverte")
        [("imposed_replication", masque)]
    else
        _m4_iov_candidates(copy(s.param_names), mask;
                           parameters=parameters, max_candidates=max_iov_candidates)
    end
    if isempty(candidates)
        push!(rows, _m4_row(decision_type="iov", candidate="none",
                            status="not_applicable",
                            iiv_mask=_m4_mask_string(s.iiv_mask),
                            n_iiv_active=count(identity, s.iiv_mask),
                            note="aucun paramètre IOV candidat"))
        CSV.write(joinpath(s.outdir, "M4_iiv_iov.csv"), DataFrame(rows))
        record!(s, "M4", "$iiv_msg ; IOV non testable", "data";
                details=Dict{String,Any}("n_patients" => n_pat,
                                         "n_occasions" => length(kept_ids),
                                         "reason" => "no_iov_candidate",
                                         "iiv_dropped" => iiv_dropped,
                                         "iiv_mask" => _m4_mask_string(s.iiv_mask)))
        save_state(s)
        return s
    end

    fits = Tuple{String,EngineFit,Vector{Bool}}[]
    current_bic = iiv_fit.bic
    for (label, iov_mask) in candidates
        # L29 — l'échéance de candidat. ⚠️ UNE COUPURE N'EST PAS UNE EXCEPTION, et sous
        # `--iov-imposed` la distinction compte : le noyau qui REFUSE une spécification est un
        # échec du run (voir le `catch` ci-dessous) ; l'horloge qui coupe la MÊME spécification
        # n'en dit rien, elle dit seulement que le budget ne suffisait pas. Les confondre
        # reproduirait, dans l'autre sens, le job de 4 h 57 à code 0 du 2026-10-11.
        fit, _coupe_v, _motif_v, _err_v = ajuster_candidat(etage="M4", quoi="le candidat d'IOV « $label »") do
            engine_fit(engine, s.structure, subjects, init; opts=opts, iiv_mask=mask,
                       iov_mask=iov_mask, iov_structure=:diagonal,
                       compute_se=compute_se, residual_error=residual_error,
                       covariate_effects=cov_effects, subject_covariates=subject_covariates,
                       source_dataset=s.dataset, source_dv_scale=s.dv_scale)
        end
        if _coupe_v
            if impose
            # ── CONDITION D'O (2026-10-31) : LE REFUS SE LIT AUSSI SUR LE DISQUE ────────────
            # Mes deux exceptions à la règle « base coupée ⇒ l'étage n'applique rien » sont
            # acceptées — un repli silencieux publierait une non-réplication sous l'étiquette
            # « réplication » — À UNE CONDITION : enregistrer l'état AVANT de lever, avec
            # `basis = "budget"`, et nommer le budget ET le candidat dans le message. Sans cela le
            # refus n'existe que dans le journal du job, et un journal ne se relit pas comme un
            # artefact : c'est la même raison qui a fait ajouter `save_state` aux trois retours
            # anticipés, après qu'une déclaration « non lisible (budget) » soit morte avec son
            # processus.
                record!(s, "M4", "REFUS (budget) : la spécification d'IOV IMPOSÉE « $label » n'a " *
                        "pas pu être ÉVALUÉE dans le budget par candidat — le run échoue, il ne " *
                        "se rabat pas sur l'absence d'IOV", "budget";
                        details=Dict{String,Any}("motif" => _motif_v, "candidat" => label,
                                                 "compteurs_candidats" => compteurs_candidats()))
                isempty(s.outdir) || save_state(s)
                error("M4 : la spécification d'IOV IMPOSÉE « $label » n'a pas pu être " *
                      "ÉVALUÉE dans le budget par candidat — le run échoue plutôt que de " *
                      "se rabattre sur l'absence d'IOV. $_motif_v")
            end
            push!(rows, _m4_row(decision_type="iov_candidate", candidate=label,
                                status="not_evaluated_within_budget", note=_motif_v))
            continue
        end
        if fit === nothing
            # UNE SPÉCIFICATION IMPOSÉE QUI ÉCHOUE EST UN ÉCHEC DU RUN, PAS UN CANDIDAT QUI PERD.
            # En DÉCOUVERTE, une exception est un candidat de moins et la recherche continue — c'est
            # juste. En VALIDATION (`--iov-imposed`), avaler l'exception a produit le 2026-10-11 un
            # job de 4 h 57 à `code retour = 0` qui rapportait `iov = false` : le refus du noyau
            # serait tombé dans l'ancien `catch` et le bras aurait continué comme si de rien n'était.
            # L'exception vient du point unique (`_err_v`) et non d'un `catch` local : on la RELANCE
            # telle quelle, pour ne pas remplacer sa trace par celle d'une exception fabriquée.
            if impose
                @error "M4 : la spécification d'IOV IMPOSÉE n'a pas pu être honorée — le run échoue, il ne se rabat pas sur l'absence d'IOV" candidat=label motif=_motif_v
                _err_v === nothing ? error(_motif_v) : throw(_err_v)
            end
            push!(rows, _m4_row(decision_type="iov", candidate=label,
                                status="exception",
                                iiv_mask=_m4_mask_string(mask),
                                iov_mask=_m4_mask_string(iov_mask),
                                n_iiv_active=count(identity, mask),
                                n_iov_active=count(identity, iov_mask),
                                note=_motif_v))
        end
        fit === nothing && continue
        push!(fits, (label, fit, iov_mask))
        dbic = isfinite(current_bic) && isfinite(fit.bic) ? fit.bic - current_bic : NaN
        push!(rows, _m4_row(decision_type="iov", candidate=label,
                            status=_m4_fit_status(fit), bic=fit.bic,
                            delta_bic_vs_current=dbic, converged=fit.converged,
                            iiv_mask=_m4_mask_string(mask),
                            iov_mask=_m4_mask_string(iov_mask),
                            n_iiv_active=count(identity, mask),
                            n_iov_active=count(identity, iov_mask),
                            omega_max=_m4_omega_max(fit),
                            omega_k_max=_m4_omega_k_max(fit, iov_mask)))
    end
    CSV.write(joinpath(s.outdir, "M4_iiv_iov.csv"), DataFrame(rows))
    isempty(fits) && error("M4/saemude : aucun candidat IOV ajustable")

    usable = [x for x in fits if x[2].converged]
    pool = isempty(usable) ? fits : usable
    best_tuple = pool[argmin([x[2].bic for x in pool])]
    best_label, best, best_mask = best_tuple
    gain = isfinite(current_bic) && isfinite(best.bic) ? current_bic - best.bic : NaN
    # Une spécification IMPOSÉE est retenue quoi qu'en dise le BIC : c'est le modèle publié qu'on
    # estime, pas un candidat qu'on départage. Le gain reste ÉCRIT, pour qu'on sache ce que le BIC
    # en aurait pensé — et s'il est négatif, c'est une information sur le modèle publié, pas une
    # raison de le jeter.
    accept = impose || (isfinite(gain) && gain >= min_bic_gain)

    if accept
        _m4_apply_fit!(s, subjects, m, best)
        impose && push!(s.warnings,
            "M4 : IOV IMPOSÉE ($(join(iov_imposee, ", "))), non découverte. Ce run mesure le MOTEUR " *
            "contre une spécification publiée ; il ne dit RIEN de la capacité du pilier à trouver " *
            "une IOV, et le gain de BIC écrit ici n'est pas un critère de sélection puisque rien " *
            "n'a été sélectionné.")
        record!(s, "M4", impose ?
                "$iiv_msg ; IOV IMPOSÉE : $(join(iov_imposee, ", "))" :
                "$iiv_msg ; IOV retenue : $best_label", impose ? "operator" : "bic";
                delta_bic=-gain,
                details=_m4_jsonable_details(Dict{String,Any}(
                    "n_patients" => n_pat,
                    "n_occasions" => length(kept_ids),
                    "min_bic_gain" => min_bic_gain,
                    "refine_iiv" => refine_iiv,
                    "iiv_shrinkage_threshold" => iiv_shrinkage_threshold,
                    "min_iiv_bic_gain" => min_iiv_bic_gain,
                    "iiv_dropped" => iiv_dropped,
                    "iiv_mask" => _m4_mask_string(s.iiv_mask),
                    "best_candidate" => best_label,
                    "best_iov_mask" => join(Int.(best_mask), ""),
                    "iov_mode" => impose ? "imposed_replication" : "discovered",
                    "iov_imposee" => copy(iov_imposee),
                    "iov_init_declaree" => sort(collect(keys(iov_init))),
                    "gain_bic" => gain,
                    "omega_k" => copy(best.omega_k))))
    else
        s.iov = false
        s.omega_k = Float64[]
        record!(s, "M4", "$iiv_msg ; IOV non retenue", "bic";
                delta_bic=isfinite(gain) ? -gain : NaN,
                details=_m4_jsonable_details(Dict{String,Any}(
                    "n_patients" => n_pat,
                    "n_occasions" => length(kept_ids),
                    "min_bic_gain" => min_bic_gain,
                    "refine_iiv" => refine_iiv,
                    "iiv_shrinkage_threshold" => iiv_shrinkage_threshold,
                    "min_iiv_bic_gain" => min_iiv_bic_gain,
                    "iiv_dropped" => iiv_dropped,
                    "iiv_mask" => _m4_mask_string(s.iiv_mask),
                    "best_candidate" => best_label,
                    "gain_bic" => gain)))
    end
    save_state(s)
    return s
end
