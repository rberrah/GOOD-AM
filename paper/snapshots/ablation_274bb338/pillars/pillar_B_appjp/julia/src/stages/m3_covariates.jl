# ─────────────────────────────────────────────────────────────────────────────
# M3 — COVARIABLES via le contrat EngineFit, en mode ATOMIQUE ou CONDITIONNEL.
#
# ⚠️ CET EN-TÊTE DISAIT « ne remplace pas encore le SCM legacy complet (AppPU,
# forward/backward, formes exactes) ». C'ÉTAIT VRAI À LA PREMIÈRE MIGRATION ET CE NE L'EST PLUS :
# le pas avant/arrière dans le modèle JOINT a été ajouté depuis, sous `selection="conditional"`
# (l. ~768-930), avec δ_in (`dbic_threshold`), δ_out (`dbic_out`), une garde qui REFUSE δ_out ≥ δ_in
# pour que la boucle ne cycle pas, un pas arrière qui reboucle jusqu'à épuisement, un journal pas à
# pas et un motif d'arrêt. Le commentaire périmé a fait conclure à DEUX lecteurs, le 2026-10-24,
# qu'il fallait recâbler `forward_select_g` depuis ici — ce qui aurait mis la SÉLECTION sur
# l'estimateur natif `pk_engine` (il exige `SAEMResultG`, que ce chemin ne construit nulle part) et
# l'AJUSTEMENT final sur saemude. Deux estimateurs dans une même décision : la forme exacte du
# défaut qui a invalidé le run v12. Un en-tête qui décrit un état dépassé coûte plus qu'un
# en-tête absent.
#
# CE QUI MANQUE VRAIMENT, et c'est à lire avant de promettre un SCM canonique :
#   · LES FORMES. Une covariable reçoit UNE transformation, choisie par la VALEUR de sa colonne
#     (`transform_covariate_full`, base_utils.jl:508-520) : `binary` si elle ne prend que 0 et 1,
#     `log_ratio` = log(v/médiane) si elle est strictement positive — donc, avec un β linéaire sur
#     z, exactement la forme canonique (v/médiane)^β — et `zscore` sinon. Il n'y a AUCUNE recherche
#     sur les formes, là où la bibliothèque de référence balaie {linear, power, exp, emax} par
#     covariable. Deux conséquences mesurées sur AADAPT (99 sujets, 2026-10-24) : `ABCB1` prend
#     TROIS valeurs (0, 1, 2) et tombe donc en `zscore`, c'est-à-dire qu'un génotype est traité en
#     covariable CONTINUE à pas égaux, sans que personne l'ait déclaré ; et `POD` va de -283 à 373,
#     donc aucune puissance n'y est définissable. Corollaire général : la détection du binaire se
#     fait sur la VALEUR, pas sur un type déclaré — une catégorielle codée 1/2 ou 1/2/3 devient
#     silencieusement un effet de PUISSANCE.
#   · L'intégration AppPU au-delà de la liste de paires (`charger_priors_covariables` apporte les
#     paires que A nomme ; le reste de l'arbitrage reste au Pilier C).
# CE QUI N'EST PLUS À FAIRE : la dépendance `SAEMResultG` est supprimée pour le chemin SAEM-UDE.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

function _m3_subject_rows(df::DataFrame, kept_ids::Vector{String})
    rows = first_subject_covariates(df, kept_ids)
    length(rows) == length(kept_ids) ||
        error("M3 : impossible d'aligner covariables et sujets ($(length(rows)) lignes pour " *
              "$(length(kept_ids)) sujets conservés)")
    return rows
end

"""Les covariables transformées, ET LE JOURNAL DE CE QUI A ÉTÉ IMPUTÉ OU ÉCARTÉ.

⚠️ CE HELPER ÉCARTAIT DÉJÀ EN SILENCE. Le `std(z) < 1e-10` retirait une colonne constante — et une
colonne ENTIÈREMENT VIDE en est une, puisque tous ses `z` valent la valeur imputée. Elle sortait
donc des candidates sans qu'aucun artefact ne dise pourquoi, ce qui est exactement ce que le
propriétaire a demandé de corriger le 2026-10-31 : « une colonne entièrement vide n'est pas
constante, elle SORT des covariables candidates avec le motif aucune donnée, inscrit dans l'état ».
Les deux motifs d'écart sont désormais DISTINGUÉS : `aucune_donnee` (rien à lire),
`constante` (une seule valeur, lisible mais sans contraste) et `imputation_excessive` (au-delà de
5 % des sujets — une colonne dont un sujet sur vingt est inventé ne porte plus une mesure).

Rend `(transformées, journal)`, le journal portant une entrée PAR COLONNE CANDIDATE — y compris
celles qui sortent, sans quoi « aucune imputation » et « la colonne n'a pas été regardée » se
liraient pareil."""
function _m3_transformed_covariates(rows, covariates::AbstractVector{<:AbstractString})
    out = Dict{String,NamedTuple}()
    journal = Dict{String,Any}()
    for cov in covariates
        c = String(cov)
        z, kind, center, scale, imp = transform_covariate_full(col_as_float(rows, c))
        entree = Dict{String,Any}("n_imputes" => imp.n, "n_sujets" => imp.n_total,
                                  "part_imputee" => part_imputee(imp),
                                  "regle_imputation" => imp.regle,
                                  "valeur_imputee" => isfinite(imp.valeur) ? imp.valeur : nothing,
                                  "forme" => String(kind))
        if kind == "aucune_donnee"
            entree["retenue"] = false; entree["motif"] = "aucune_donnee"
        elseif imputation_excessive(imp)
            entree["retenue"] = false
            entree["motif"] = "imputation_excessive"
            entree["seuil"] = SEUIL_IMPUTATION
        elseif std(z) < 1e-10
            entree["retenue"] = false; entree["motif"] = "constante"
        else
            entree["retenue"] = true; entree["motif"] = ""
            out[c] = (z=Vector{Float64}(z), kind=String(kind), center=center, scale=scale)
        end
        journal[c] = entree
    end
    return out, journal
end

"""Pose sur un effet la référence de la transformation qui a produit son `z` (voir
`covariate_transform_reference`) : sans elle, β ne se simule pas hors du pilier."""
function _m3_pose_reference!(e::CovariateEffect, transformed::Dict{String,NamedTuple})
    haskey(transformed, e.covariate) || return e
    t = transformed[e.covariate]
    r = covariate_transform_reference(t.kind, t.center, get(t, :scale, 1.0))
    e.center = r["center"]; e.scale = r["scale"]; e.reference = r["reference"]
    return e
end

function _m3_covariate_map(kept_ids::Vector{String}, transformed::Dict{String,NamedTuple},
                           effects::AbstractVector)
    needed = unique(String(getproperty(e, :covariate)) for e in effects)
    out = Dict{String,Dict{String,Float64}}()
    for (i, id) in enumerate(kept_ids)
        vals = Dict{String,Float64}()
        for cov in needed
            haskey(transformed, cov) || error("M3 : covariable transformée absente : $cov")
            vals[cov] = transformed[cov].z[i]
        end
        out[String(id)] = vals
    end
    return out
end

function _m3_beta_rse(fit::EngineFit, idx::Int=1)
    fit.rse_beta === missing && return NaN
    idx <= length(fit.rse_beta) ? Float64(fit.rse_beta[idx]) : NaN
end

function _m3_beta_se(fit::EngineFit, idx::Int=1)
    fit.se_beta === missing && return NaN
    idx <= length(fit.se_beta) ? Float64(fit.se_beta[idx]) : NaN
end

# ─────────────────────────────────────────────────────────────────────────────
# LES PRIORS BIOLOGIQUES DU PILIER A — ABSENTS DU CHEMIN QUI TOURNE
#
# Mesuré le 2026-10-01 sur les treize manifestes de la campagne v15 : **20 effets de covariable
# retenus, 0 avec `prior_supported = true`**. La cause n'est pas un seuil : `forward_select_g`, le
# SCM guidé par les priors, n'est appelé que depuis `pipeline.jl::main2` — le chemin une-passe que
# la chaîne ne lance plus. `run_m3`, l'étage canonique, n'avait AUCUN paramètre de prior, et
# `CovariateEffect.prior_supported` restait à son défaut `false` pour tout le monde. Le mécanisme que
# CLAUDE.md décrit (« SCM softly guided by biological covariate priors ») existait dans le code mort.
#
# Et la clé était fausse là où elle existait : `pipeline.jl:458` lit
# `covariate_priors_$(stem).json`. Les deux fichiers EXISTENT, et ils ne disent pas la même chose —
# `covariate_priors_pccp_final_clean.json` porte **3 domaines mock et 0 paire**,
# `covariate_priors_tacrolimus.json`, dérivé du Pilier A, porte **182 domaines et 14 paires**, dont
# `CYP → CL`. Lire par radical de fichier ne manquait pas le prior : il en chargeait un autre, plus
# pauvre, sans le dire. Un nom de fichier n'est pas un composé — la règle du cockpit, qui vaut ici.
#
# CE QUE LE PRIOR NE FAIT PAS (invariant §5.5, et la note de l'utilisateur) : il ne décide pas. Il
# ne relâche ni `dbic_threshold` ni `rse_max`. Il GARANTIT qu'une paire que le Pilier A soutient est
# ESSAYÉE — l'écran de corrélation et la troncature `max_candidates` ne peuvent plus la jeter — et
# le BIC tranche ensuite comme pour n'importe quelle autre. Une paire soutenue qui n'améliore pas
# le BIC est rejetée, et la table le dit.
# ─────────────────────────────────────────────────────────────────────────────

const M3_DOMAIN_PARAMS = Dict{String,Vector{String}}(
    "elimination"  => ["CL", "VMAX", "KM"],
    "absorption"   => ["KA", "KTR", "MTT", "TLAG", "ALAG", "DUR"],
    "distribution" => ["V", "V1", "V2", "VP", "Q"])

"""Le fichier de priors à lire, et l'autorité dont il le tient. Le COMPOSÉ d'abord ; le radical du
jeu n'est qu'un repli, nommé comme tel."""
function _m3_chemin_priors(compound::AbstractString, stem::AbstractString, racine::AbstractString;
                           explicite::AbstractString="")
    # `--cov_priors none` : un « aucun prior » EXPLICITE (demandé par le couloir O, 18/10). Sans
    # lui, « on a voulu cribler sans prior » et « le fichier est introuvable » se lisent de la même
    # façon dans le manifeste, et une mesure prior-libre VOULUE ne se distingue pas d'un chemin
    # cassé. Le manifeste porte `aucun_explicite`, qui est une décision, contre `absent`, qui est
    # un constat.
    lowercase(strip(String(explicite))) in ("none", "aucun") && return ("", "aucun_explicite")
    isempty(explicite) || return (String(explicite), "cli")
    base = joinpath(racine, "artifacts", "pillar_c", "input")
    # ── SANS COMPOSÉ, AUCUN PRIOR — ET « AVEUGLE » EST UNE RÈGLE, PAS UN ACCIDENT ───────────────
    # Décision du propriétaire relayée par O le 2026-10-31 (protocole 98060bf4) : pour l'article,
    # B tourne SANS A dans tous les cas. Un prior ne peut donc être chargé que si l'appelant NOMME
    # le composé — ou le demande explicitement par `--cov_priors`, qui reste une décision d'opérateur
    # et passe plus haut.
    #
    # ⚠️ CE QUI ÉTAIT FAUX, mesuré le 2026-10-31. Deux branches tiraient sans qu'aucun composé soit
    # nommé. La seconde est la pire : `covariate_priors_default.json` est un MOCK — il se déclare
    # `source = "mock_biological_prior"`, `compound = "tacrolimus"`, et porte 10 domaines pour
    # 0 paire. Sur un jeu quelconque sans composé, il ordonnait donc les paires depuis les domaines
    # du TACROLIMUS. (Trouvé par le couloir MetaPK, vérifié ici sur le fichier lui-même.)
    #
    # POURQUOI C'ÉTAIT INOFFENSIF HIER, ET POURQUOI ON LE CORRIGE QUAND MÊME. L'appariement exige
    # le PONT `pillar_a_covariate`, que le dictionnaire déclare colonne par colonne, et
    # `_m3_paires_soutenues` s'abstient sans lui (`sens_declare_sans_pont`). Mesuré le même jour :
    # AUCUN des dictionnaires présents ne porte ce pont — celui d'aadapt_f3_v16 a onze entrées et
    # zéro pont, et woillard_2011 comme warfarin n'ont pas de dictionnaire du tout. D'où les
    # « 0 paire(s) testable(s) » des seize passages par M3 de la campagne v16. Ce qui protégeait
    # était donc l'ABSENCE d'un fichier, pas une règle : exactement ce qui se répare avant une
    # campagne et non après.
    if isempty(compound)
        return ("", "aveugle")
    end
    c = joinpath(base, "covariate_priors_$(lowercase(compound)).json")
    isfile(c) && return (c, "compound")
    # Le repli par STEM reste, et il ne vaut QUE sous un composé nommé : un jeu dont le nom porte le
    # composé est une désignation de l'appelant, pas une devinette. Le MOCK par défaut, lui, est
    # supprimé — il n'existe aucun cas où ordonner des paires depuis un prior déclaré `mock` soit
    # ce qu'un appelant voulait.
    if !isempty(stem)
        d = joinpath(base, "covariate_priors_$(stem).json")
        isfile(d) && return (d, "dataset_stem")
    end
    return ("", "absent")
end

"""
    charger_priors_covariables(compound, stem, racine; explicite) -> (domaines, paires, chemin, origine)

`domaines` : covariable → domaine PK (`elimination` / `absorption` / `distribution`).
`paires` : les (covariable, paramètre) que le Pilier A nomme explicitement.
Les clés sont mises en MAJUSCULES : les colonnes du jeu et les exports de A ne s'accordent pas sur
la casse, et une comparaison sensible à la casse est une façon silencieuse de ne rien trouver."""
function charger_priors_covariables(compound::AbstractString, stem::AbstractString,
                                    racine::AbstractString; explicite::AbstractString="")
    chemin, origine = _m3_chemin_priors(compound, stem, racine; explicite=explicite)
    domaines = Dict{String,String}(); paires = Set{Tuple{String,String}}()
    isempty(chemin) && return (domaines, paires, "", origine)
    try
        pj = JSON3.read(read(chemin, String))
        for (k, v) in get(pj, :domains, Dict())
            dom = lowercase(String(v))
            haskey(M3_DOMAIN_PARAMS, dom) && (domaines[uppercase(String(k))] = dom)
        end
        for pr in get(pj, :pairs, [])
            length(pr) >= 2 && push!(paires, (uppercase(String(pr[1])), uppercase(String(pr[2]))))
        end
    catch err
        @warn "M3/priors : fichier illisible, B continue SANS prior (invariant §5.5)" chemin err
        return (Dict{String,String}(), Set{Tuple{String,String}}(), String(chemin), "illisible")
    end
    return (domaines, paires, String(chemin), origine)
end

const M3_SENS = NamedTuple{(:sens, :pont),Tuple{String,String}}

"""Le DICTIONNAIRE de covariables du jeu — l'autorité sur ce qu'une colonne VEUT DIRE.

Il est produit par le Pilier C et par la page B du cockpit, et M10 le nomme déjà comme tel
(`resolution_authority => "COVARIATE_DICTIONARY_<dataset>.json (Pilier C)"`). Il porte, colonne par
colonne, `semantic_type` (le SENS, validé par l'utilisateur) et, quand la résolution a été faite,
`pillar_a_covariate` (le PONT vers le vocabulaire du Pilier A). B ne le réécrit pas et n'en infère
rien : il le lit.

Rend `COLONNE => (sens, pont)`, le chemin, et l'origine (`jeu` / `absent` / `illisible`)."""
function charger_sens_colonnes(stem::AbstractString, racine::AbstractString)
    sens = Dict{String,M3_SENS}()
    isempty(stem) && return (sens, "", "absent")
    chemin = joinpath(racine, "artifacts", "pillar_c", "input",
                      "COVARIATE_DICTIONARY_$(stem).json")
    isfile(chemin) || return (sens, "", "absent")
    try
        dj = JSON3.read(read(chemin, String))
        for e in get(dj, :mappings, [])
            nom = String(something(get(e, :raw_covariate_name, ""), ""))
            isempty(nom) && continue
            st = String(something(get(e, :semantic_type, ""), ""))
            pa = String(something(get(e, :pillar_a_covariate, ""), ""))
            sens[uppercase(nom)] = (sens=lowercase(st), pont=uppercase(pa))
        end
    catch err
        @warn "M3/priors : dictionnaire illisible — AUCUNE colonne n'est appariée" chemin err
        return (Dict{String,M3_SENS}(), String(chemin), "illisible")
    end
    return (sens, String(chemin), "jeu")
end

"""Les paires (covariable, paramètre) que A soutient ET qui sont testables ici : la covariable est
une colonne du jeu, le paramètre appartient à la structure retenue.

⚠️ L'APPARIEMENT PASSE PAR LE SENS DÉCLARÉ, JAMAIS PAR LE NOM DE LA COLONNE. Mesuré le 18/10 sur
`pccp_final_clean` : `covariate_priors_tacrolimus.json` nomme **182 covariables, dont 140 en
`elimination`**, et l'ancienne règle appariait la colonne à la clé de A de même orthographe
(`pcov == cu`). **Dix des onze colonnes** offertes au criblage du protocole §5ter recevaient ainsi
`elimination` → CL/VMAX/KM — y compris `ST`, que `COVARIATE_DICTIONARY_pccp_final_clean.json`
déclare `semantic_type: formulation` (0 = Advagraf, 1 = Prograf, correspondance 2×2 parfaite avec
DRUG) : la clé `ST` du Pilier A est un stéroïde, la colonne `ST` du jeu est une galénique. Un prior
qui soutient dix colonnes sur onze n'est pas un prior, c'est une constante — et le
`prior_supported` qu'il posait au manifeste était une fausse attribution, pas un résultat.

LA RÈGLE : le pont est `pillar_a_covariate`, que le dictionnaire déclare colonne par colonne. Trois
cas donnent « aucun prior », et `motifs` dit lequel : pas de dictionnaire pour ce jeu
(`dictionnaire_absent`), colonne absente du dictionnaire (`hors_dictionnaire`), sens déclaré mais
pont non résolu (`sens_declare_sans_pont:<sens>`). B n'invente pas le pont depuis le nom : c'est
exactement le défaut qu'on corrige. Une colonne sans prior n'est pas une colonne écartée — elle est
criblée par la donnée seule, ce qui est le mode normal du pilier (invariant §5.5)."""
function _m3_paires_soutenues(domaines::Dict{String,String}, paires::Set{Tuple{String,String}},
                              cov_cols::AbstractVector{<:AbstractString},
                              params::AbstractVector{<:AbstractString},
                              sens::Dict{String,M3_SENS},
                              origine_dico::AbstractString)
    cols = Dict(uppercase(String(c)) => String(c) for c in cov_cols)
    pars = Dict(uppercase(String(p)) => String(p) for p in params)
    out = Set{Tuple{String,String}}()
    motifs = Dict{String,String}()
    for (cu, cv) in sort(collect(cols))
        if origine_dico != "jeu"
            motifs[cv] = "dictionnaire_absent"
            continue
        end
        if !haskey(sens, cu)
            motifs[cv] = "hors_dictionnaire"
            continue
        end
        e = sens[cu]
        if isempty(e.pont)
            # Le sens est connu et le pont ne l'est pas. Deviner la clé de A depuis le nom est
            # précisément le défaut : `ST` le prouve. On s'abstient, et on dit le sens qu'on avait.
            motifs[cv] = (isempty(e.sens) || e.sens == "unknown") ?
                "sens_indetermine" : "sens_declare_sans_pont:$(e.sens)"
            continue
        end
        cle = e.pont            # LA clé dans le vocabulaire de A — jamais le nom de la colonne
        n0 = length(out)
        # Paire explicite de A : elle prime, et elle désigne un paramètre précis.
        for (pcov, ppar) in paires
            pcov == cle && haskey(pars, ppar) && push!(out, (cv, pars[ppar]))
        end
        # Domaine : A dit « cette covariable agit sur l'élimination », donc TOUS les paramètres
        # d'élimination de CETTE structure sont soutenus (CL, et VMAX/KM si MM).
        dom = get(domaines, cle, "")
        if !isempty(dom)
            for pu in get(M3_DOMAIN_PARAMS, dom, String[])
                haskey(pars, pu) && push!(out, (cv, pars[pu]))
            end
        end
        motifs[cv] = if length(out) > n0
            "pont:$cle"
        elseif isempty(dom)
            "pont:$cle,inconnu_du_prior"
        else
            "pont:$cle,domaine_$(dom)_hors_structure"
        end
    end
    return (out, motifs)
end

# ─────────────────────────────────────────────────────────────────────────────
# LE MODE RÉPLICATION — AJUSTER UN MODÈLE DE COVARIABLES IMPOSÉ
#
# Demandé par le couloir O le 2026-10-01, et c'est une mesure qu'on ne peut pas faire autrement :
# comparer notre moteur à nlmixr2 ou au modèle publié de Woillard exige d'ajuster LA MÊME
# spécification, pas celle que chaque chercheur découvre de son côté.
#
# ⚠️ C'est un mode de VALIDATION, PAS de découverte. Rien de ce qu'il produit ne dit que le Pilier B
# a TROUVÉ ces covariables : elles lui ont été dictées. L'état en garde un avertissement et la table
# porte `IMPOSED_REPLICATION`, pour qu'un manifeste issu de ce mode ne se lise jamais comme un
# résultat de criblage. La découverte, elle, reste indépendante des priors (invariant §5.5).
#
# Il REFUSE en nommant le manque. En v15, M3 a posé `ST` sur CL, Q et KA parce que la structure
# retenue était `2cmt_lag`, qui n'a pas de KTR : demander `ST->KTR` sur cette structure doit dire
# « cette structure n'a pas ce paramètre », pas rabattre l'effet sur un paramètre voisin.
# ─────────────────────────────────────────────────────────────────────────────

# Les trois formes que `transform_covariate_full` sait produire. Un exposant FIXE (le « power35 »
# d'un modèle publié) n'en fait pas partie : ici β est TOUJOURS estimé, et un log_ratio avec β
# estimé est un modèle puissance à exposant libre. Demander un exposant fixe doit être refusé, pas
# silencieusement remplacé par son cousin estimé — les deux n'ont pas le même nombre de paramètres,
# donc pas le même BIC, donc la comparaison au modèle publié serait fausse.
const M3_FORMES_CONNUES = ["log_ratio", "zscore", "binary"]

"""Lit `--covariates CYP->CL,HT->CL:log_ratio,ST->KTR`. Casse libre ; la forme est optionnelle et
vaut par défaut celle que la donnée dicte."""
function parse_covariables_imposees(txt::AbstractString)
    out = NamedTuple{(:cov, :par, :forme),Tuple{String,String,String}}[]
    t0 = strip(String(txt))
    isempty(t0) && return out
    for item in split(t0, ',')
        t = strip(String(item)); isempty(t) && continue
        occursin("->", t) ||
            error("--covariates : « $t » n'est pas une paire `COV->PARAM[:forme]`. " *
                  "Refusé plutôt qu'ignoré : un effet qui tombe dans le vide produit un modèle " *
                  "différent de celui qu'on croit comparer.")
        gauche, droite = split(t, "->"; limit=2)
        forme = ""
        if occursin(":", droite)
            droite, forme = split(droite, ":"; limit=2)
        end
        forme = lowercase(strip(String(forme)))
        isempty(forme) || forme in M3_FORMES_CONNUES ||
            error("--covariates : forme « $forme » inconnue pour « $t ». Formes disponibles : " *
                  join(M3_FORMES_CONNUES, ", ") * ". Un exposant FIXE (`power35`) n'est pas " *
                  "disponible : β est toujours estimé ici, et imposer l'exposant changerait le " *
                  "nombre de paramètres, donc le BIC, donc la comparaison.")
        cov = strip(String(gauche)); par = strip(String(droite))
        (isempty(cov) || isempty(par)) && error("--covariates : paire incomplète « $t »")
        push!(out, (cov=String(cov), par=String(par), forme=forme))
    end
    return out
end

function _m3_ranked_candidates(base_fit::EngineFit, transformed::Dict{String,NamedTuple},
                               param_names::Vector{String};
                               corr_threshold::Float64=0.15)
    cands = NamedTuple[]
    for (cov, payload) in transformed
        z = payload.z
        for (pi, par) in enumerate(param_names)
            corr = NaN
            if size(base_fit.eta_map, 1) == length(z) && pi <= size(base_fit.eta_map, 2) &&
               std(@view base_fit.eta_map[:, pi]) > 1e-10 && std(z) > 1e-10
                corr = try cor(z, base_fit.eta_map[:, pi]) catch; NaN end
            end
            if isfinite(corr)
                abs(corr) >= corr_threshold && push!(cands, (cov=cov, par=par,
                                                             kind=payload.kind,
                                                             corr=corr,
                                                             rank=abs(corr)))
            end
        end
    end
    if isempty(cands)
        # Fallback assumé: designs sans eta exploitable ou IIV désactivée. On teste quand même les
        # effets de base, mais le rapport garde `eta_corr=missing`.
        for (cov, payload) in transformed, par in param_names
            push!(cands, (cov=cov, par=par, kind=payload.kind, corr=NaN, rank=0.0))
        end
    end
    sort!(cands, by=x -> x.rank, rev=true)
    return cands
end

"""Résout une paire imposée contre la RÉALITÉ du jeu et de la structure, ou refuse en nommant le
manque. `transformed` porte les colonnes effectivement exploitables, `params` les paramètres de la
structure retenue."""
function _m3_resoudre_imposee(spec, transformed::Dict{String,NamedTuple},
                              params::AbstractVector{<:AbstractString}, structure::AbstractString)
    cols = Dict(uppercase(k) => k for k in keys(transformed))
    pars = Dict(uppercase(String(p)) => String(p) for p in params)
    cu = uppercase(spec.cov); pu = uppercase(spec.par)
    haskey(cols, cu) ||
        error("--covariates : la covariable « $(spec.cov) » n'est pas une colonne exploitable de " *
              "ce jeu. Colonnes disponibles : " * join(sort(collect(keys(transformed))), ", "))
    haskey(pars, pu) ||
        error("--covariates : la structure retenue « $structure » n'a pas de paramètre " *
              "« $(spec.par) ». Paramètres disponibles : " * join(sort(collect(params)), ", ") *
              ". Un effet n'est PAS rabattu sur un paramètre voisin : en v15, `ST` s'est posée sur " *
              "CL, Q et KA faute de KTR dans `2cmt_lag`, et le modèle comparé n'était plus celui " *
              "qu'on croyait comparer.")
    cov = cols[cu]; par = pars[pu]
    forme_donnee = transformed[cov].kind
    forme = isempty(spec.forme) ? forme_donnee : spec.forme
    forme == forme_donnee || @warn(
        "--covariates : forme IMPOSÉE différente de celle que la donnée dicte",
        covariate=cov, imposee=forme, donnee=forme_donnee)
    return (cov=cov, par=par, forme=forme)
end

"""Consigne un passage de M3 qui N'A PAS ATTEINT la sélection, avec SA racine.

⚠️ POURQUOI CECI EXISTE. `m3_passages` n'était poussé qu'au point unique d'après la chaîne de
sélection, et QUATRE retours anticipés le précèdent. MESURÉ le 2026-10-31 sur le bras 6 de la sonde
(`apod_drug_04`, job 1714159) : M3 a tourné, écrit son point de reprise et son `m3_imputations`, et
`m3_passages` était ABSENT — parce que `drug_04.csv` ne porte AUCUNE colonne de covariable
(ID, TIME, EVID, AMT, RATE, DV, CMT, SS, II, ADDL, MDV) et que l'étage sort sur « aucune covariable
testable ». La raison était lisible dans `history`, mais un lecteur de `m3_passages` ne voyait qu'une
absence, et une absence ne distingue pas « conditions non réunies » de « le champ n'arrive jamais ».
Le champ est donc TOUJOURS écrit quand M3 tourne, et son `motif_arret` porte la racine."""
function _m3_consigner_passage_avorte!(s::ModelState, motif::String;
                                       selection::String="", max_select::Union{Int,Nothing}=nothing,
                                       details::Dict{String,Any}=Dict{String,Any}())
    e = Dict{String,Any}("loop_pass" => s.loop_pass, "motif_arret" => motif,
                         "a_atteint_la_selection" => false,
                         "n_termes_retenus" => 0,
                         "effets_repris_au_depart" => String[],
                         "effets_perdus_au_depart" => Dict{String,String}())
    isempty(selection) || (e["selection"] = selection)
    max_select === nothing || (e["max_select"] = max_select)
    merge!(e, details)
    push!(get!(s.verification, "m3_passages", Dict{String,Any}[]), e)
    return nothing
end

# Propriétaire, 2026-11-06. Un paramètre structurel est REFUSÉ au-dessus de 50 % de RSE et SIGNALÉ
# au-dessus de 30 %, et un modèle non signalé est préféré à un modèle signalé si leurs −2LL sont
# similaires. Mesuré sur la warfarine sans doublons : le seuil de 30 % retirait WT→V (RSE 15 %, coût
# 23,4 points) parce que KA valait 31 à 33 %, et Monolix porte lui-même 38,5 % sur ka.
const SEUIL_RSE_PARAMETRE_M3 = 50.0
# « Similaire » : pour un paramètre de différence, sous le χ² à 1 ddl et 5 %. Choix d'O, à relire.
const TOL_M2LL_SIMILAIRE = 3.84

"""LIGNE 9 (c), seconde moitié : l'effet ne fait passer AUCUN paramètre au-dessus de son seuil.

`rse_max` protège le β lui-même. Il ne dit rien du reste du modèle — or un effet peut être
précisément estimé tout en rendant le paramètre qu'il touche, ou un voisin, inestimable. C'est le cas
mesuré sur théophylline : WT → ka portait une RSE de β de 61 % ET un exposant de 3,6, pendant que
rien ne regardait les θ.

Rend `(ok, motif)`. `fit.rse` porte les RSE des effets FIXES (les β ont leur propre `rse_beta`), donc
le maximum fini de ce vecteur est bien « le pire paramètre structurel après ajout de l'effet ». Un
vecteur vide ou tout NaN rend `ok = true` AVEC un motif qui le dit : refuser faute d'erreurs-types
reviendrait à refuser tout fit non inversible, ce qui n'est pas la règle demandée."""
function _m3_aucun_parametre_hors_seuil(fit)
    fit.rse === missing && return (true, "aucune erreur-type disponible — critère non évaluable")
    vals = [Float64(x) for x in fit.rse if isfinite(x)]
    isempty(vals) && return (true, "aucune RSE finie — critère non évaluable")
    pire = maximum(vals)
    pire <= SEUIL_RSE_PARAMETRE_M3 && return (true, "")
    return (false, "RSE d'un paramètre structurel = " * string(round(pire, digits=1)) *
                   " % > " * string(SEUIL_RSE_PARAMETRE_M3) * " % après ajout de l'effet")
end

"""Le pire paramètre structurel dépasse-t-il le seuil de SIGNALEMENT (30 %) ? Sans RSE finie, non."""
function _m3_parametre_signale(fit)
    fit.rse === missing && return false
    vals = [Float64(x) for x in fit.rse if isfinite(x)]
    return !isempty(vals) && maximum(vals) > SEUIL_RSE_EFFETS_FIXES
end

"""Le modèle réduit n'est plus signalé et son −2LL est similaire : il est préféré."""
_m3_prefere_le_non_signale(fit, reduit) =
    _m3_parametre_signale(fit) && !_m3_parametre_signale(reduit) &&
    isfinite(fit.ofv) && isfinite(reduit.ofv) && abs(reduit.ofv - fit.ofv) <= TOL_M2LL_SIMILAIRE

"""Pose dans l'état le MODÈLE DE BASE (aucune covariable), dans sa version LISIBLE, et rend
l'ajustement retenu.

POURQUOI UNE FONCTION. Deux chemins de M3 doivent le faire : « aucune covariable retenue » et la
garde de la ligne 8 du gel (un modèle final jamais pire que son départ). Les deux écrivaient — ou
auraient écrit — les mêmes quinze affectations, et deux copies dérivent : la première a déjà dû être
corrigée seule le 2026-10-26, quand elle publiait une ligne sans erreurs-types.

`ajustement_lisible` réajuste le MÊME modèle au MÊME init avec les erreurs-types, et garde `base_fit`
si le θ n'est pas identique au bit — un modèle publié sans incertitude est illisible pour la règle
d'admissibilité (mesuré : `covariance_status = not_computed` et neuf champs nuls sur theophylline)."""
function _m3_poser_modele_de_base!(s::ModelState, subjects, m, base_fit::EngineFit, init, mask,
                                   current_err; opts, engine::PKEngine, compute_se::Bool)
    retenu = compute_se ?
             ajustement_lisible(s, "M3", base_fit,
                                () -> first(ajuster_candidat(etage="M3",
                                        quoi="le réajustement pour les erreurs-types") do
                                    engine_fit(engine, s.structure, subjects, init;
                                               opts=opts, iiv_mask=mask, compute_se=true,
                                               residual_error=current_err,
                                               source_dataset=s.dataset,
                                               source_dv_scale=s.dv_scale)
                                end)) :
             base_fit
    s.covariates = CovariateEffect[]
    s.theta = copy(retenu.theta)
    s.omega = copy(retenu.omega)
    s.iiv_mask = copy(retenu.iiv_mask)
    s.iov = any(retenu.iov_mask)
    s.omega_k = copy(retenu.omega_k)
    s.rse_pct = retenu.rse === missing ? Float64[] : copy(retenu.rse)
    s.sigma_add = retenu.sigma_add
    s.sigma_prop = retenu.sigma_prop
    s.bic = retenu.bic
    s.ofv = retenu.ofv
    s.converged = retenu.converged
    appliquer_diagnostics!(s, fit_feature_row_engine(subjects, m, retenu, empty_covmodel_g(length(subjects))), retenu)
    return retenu
end

"""M3, mode RÉPLICATION : ajuste UNE fois le modèle de covariables imposé, sans criblage ni
sélection. Ce que ça mesure : notre moteur contre une spécification donnée. Ce que ça ne mesure
PAS : la capacité du pilier à TROUVER des covariables."""
function _m3_replication(s::ModelState, subjects, df::DataFrame, kept_ids::Vector{String},
                         transformed::Dict{String,NamedTuple}, params::Vector{String},
                         m, init, mask, current_err, base_fit::EngineFit, specs;
                         # ⚠️ `base_ref` EST UN PARAMÈTRE, ET IL DOIT L'ÊTRE. La règle (c1) a
                         # introduit `base_ref` comme LOCAL de `run_m3` et rebindé trois sites de
                         # ΔBIC ; l'un des trois est ICI, dans une AUTRE fonction, où le nom se
                         # résolvait donc en global inexistant. Julia ne le dit pas au chargement :
                         # `UndefVarError: base_ref not defined` tombe À L'EXÉCUTION, et seulement
                         # sur le chemin RÉPLICATION. Mesuré le 2026-10-27 par la campagne
                         # elle-même (job 1702018, bras repl_pccp_T4_iov_n4), après 440 s de
                         # calcul : M0, M1, M2 et le criblage étaient déjà payés.
                         base_ref::EngineFit,
                         opts, engine::PKEngine, compute_se::Bool=true,
                         evaluate_only::Bool=false)
    resolues = [_m3_resoudre_imposee(sp, transformed, params, s.structure) for sp in specs]
    effets = CovariateEffect[]
    for r in resolues
        push!(effets, CovariateEffect(covariate=r.cov, parameter=r.par, shape=r.forme,
                                      source="imposed_replication", prior_supported=false))
        _m3_pose_reference!(effets[end], transformed)
    end
    covmap = _m3_covariate_map(kept_ids, transformed, effets)
    # ── L29 : L'ÉCHÉANCE DE CANDIDAT, ET POURQUOI CE SITE-CI LÈVE ─────────────────────────────
    # La règle générale d'O est « base coupée ⇒ l'étage n'applique rien et se déclare non lisible
    # (budget) ». Elle ne s'applique PAS ici, et c'est délibéré : ce chemin est la RÉPLICATION d'une
    # spécification imposée. Garder le modèle de l'étage précédent y publierait une NON-réplication
    # sous une étiquette de réplication — exactement ce que l'ancien message refusait déjà, et le
    # même raisonnement que pour `--iov-imposed` en M4, où une spécification qui ne peut pas être
    # honorée fait ÉCHOUER le run au lieu de se rabattre.
    fit, _coupe_r, _motif_r, _ = ajuster_candidat(etage="M3",
                                                  quoi="le modèle de covariables IMPOSÉ") do
        engine_fit(engine, s.structure, subjects, init; opts=opts, iiv_mask=mask,
                   compute_se=compute_se, residual_error=current_err,
                   evaluate_only=evaluate_only,
                   covariate_effects=effets, subject_covariates=covmap,
                   source_dataset=s.dataset, source_dv_scale=s.dv_scale)
    end
    if fit === nothing && _coupe_r
        # ── CONDITION D'O (2026-10-31) : LE REFUS SE LIT AUSSI SUR LE DISQUE ────────────
        # Mes deux exceptions à la règle « base coupée ⇒ l'étage n'applique rien » sont
        # acceptées — un repli silencieux publierait une non-réplication sous l'étiquette
        # « réplication » — À UNE CONDITION : enregistrer l'état AVANT de lever, avec
        # `basis = "budget"`, et nommer le budget ET le candidat dans le message. Sans cela le
        # refus n'existe que dans le journal du job, et un journal ne se relit pas comme un
        # artefact : c'est la même raison qui a fait ajouter `save_state` aux trois retours
        # anticipés, après qu'une déclaration « non lisible (budget) » soit morte avec son
        # processus.
        _m3_consigner_passage_avorte!(s, "modele_impose_non_evalue_dans_le_budget";
            selection="imposed_replication",
            details=Dict{String,Any}("motif" => _motif_r,
                "candidat" => join(["$(e.covariate)->$(e.parameter)" for e in effets], ", ")))
        record!(s, "M3", "REFUS (budget) : le modèle de covariables IMPOSÉ n'a pas pu être " *
                "ÉVALUÉ dans le budget par candidat — le run échoue, il ne se rabat pas sur le " *
                "modèle de l'étage précédent", "budget";
                details=Dict{String,Any}("motif" => _motif_r,
                                         "candidat" => join(["$(e.covariate)->$(e.parameter)"
                                                             for e in effets], ", "),
                                         "compteurs_candidats" => compteurs_candidats()))
        isempty(s.outdir) || save_state(s)
        error("M3/réplication : le modèle imposé « " *
              join(["$(e.covariate)->$(e.parameter)" for e in effets], ", ") *
              " » n'a pas pu être ÉVALUÉ dans le budget par candidat. Le run échoue plutôt que " *
              "de garder le modèle de l'étage précédent : publier celui-ci sous une étiquette de " *
              "réplication serait une non-réplication silencieuse. Remède : augmenter le budget. " *
              "$_motif_r")
    end
    fit === nothing &&
        error("M3/réplication : le modèle imposé n'a pas pu être ajusté. Ce n'est PAS un verdict " *
              "sur la spécification — c'est un échec d'ajustement, et il doit être traité comme " *
              "tel. $_motif_r")

    dbic_total = base_ref.bic - fit.bic
    for i in eachindex(effets)
        i <= length(fit.betas) && (effets[i].beta = fit.betas[i])
        rse = _m3_beta_rse(fit, i)
        isfinite(rse) && (effets[i].rse_pct = rse)
        # `delta_bic` d'un effet SEUL n'a pas de sens ici : les effets sont ajustés ENSEMBLE. On
        # porte le ΔBIC du modèle complet contre la base, une fois, et NaN par effet plutôt qu'un
        # nombre qui se lirait comme une contribution individuelle.
        effets[i].delta_bic = NaN
    end

    rows = [(effect="$(e.covariate)->$(e.parameter)", covariate=e.covariate, parameter=e.parameter,
             transform=e.shape,
             eta_corr=missing,
             beta=isfinite(e.beta) ? e.beta : missing,
             se_beta=missing,
             rse_beta_pct=isfinite(e.rse_pct) ? e.rse_pct : missing,
             delta_bic_vs_current=missing,
             bic=fit.bic,
             decision="IMPOSED_REPLICATION",
             prior_supported=false,
             note="modèle imposé, ajusté ensemble ; ΔBIC du MODÈLE COMPLET = " *
                  "$(round(dbic_total, digits=2))") for e in effets]
    # `DataFrame` d'une liste VIDE n'a pas de colonnes : on écrit une table à l'en-tête connu pour
    # qu'un lecteur distingue « aucun effet imposé » d'un fichier tronqué.
    isempty(rows) ? CSV.write(joinpath(s.outdir, "M3_covariates.csv"),
                              DataFrame(effect=String[], covariate=String[], parameter=String[],
                                        decision=String[], bic=Float64[])) :
                    CSV.write(joinpath(s.outdir, "M3_covariates.csv"), DataFrame(rows))

    s.covariates = effets
    s.theta = copy(fit.theta); s.omega = copy(fit.omega); s.iiv_mask = copy(fit.iiv_mask)
    s.iov = any(fit.iov_mask); s.omega_k = copy(fit.omega_k)
    s.rse_pct = fit.rse === missing ? Float64[] : copy(fit.rse)
    s.sigma_add = fit.sigma_add; s.sigma_prop = fit.sigma_prop
    s.bic = fit.bic; s.ofv = fit.ofv; s.converged = fit.converged
    _noter_iterations!(s, fit, opts)
    appliquer_diagnostics!(s, fit_feature_row_engine(subjects, m, fit, empty_covmodel_g(length(subjects))), fit)

    _desc = isempty(effets) ? "AUCUNE covariable (modèle « covariate-free » de la référence)" :
            "($(join(["$(e.covariate)->$(e.parameter)" for e in effets], ", ")))"
    push!(s.warnings,
        "M3 : MODE RÉPLICATION — le modèle de covariables a été IMPOSÉ " *
        "$_desc, non découvert. " *
        "Ce run mesure le MOTEUR contre une spécification donnée ; il ne dit RIEN de la capacité " *
        "du pilier à trouver des covariables, et aucun chiffre qui en sort ne doit être lu comme " *
        "un résultat de criblage.")
    _m3_consigner_passage_avorte!(s, "modele_impose_applique";
        selection="imposed_replication",
        details=Dict{String,Any}("n_termes_imposes" => length(effets),
            "pourquoi" => "mode VALIDATION : la spécification est imposée, aucune sélection n'a " *
                          "lieu. `a_atteint_la_selection=false` dit l'absence de criblage, pas un échec"))
    record!(s, "M3", "modèle de covariables IMPOSÉ (réplication) : " * _desc, "operator";
            details=Dict{String,Any}(
                "mode" => "imposed_replication",
                "is_discovery" => false,
                "delta_bic_modele_complet" => _jn(dbic_total),
                "bic_base" => _jn(base_fit.bic),
                "effets" => [Dict("covariate" => e.covariate, "parameter" => e.parameter,
                                  "shape" => e.shape, "beta" => _jn(e.beta),
                                  "rse_pct" => _jn(e.rse_pct)) for e in effets]))
    save_state(s)
    return s
end

"""
    _noter_iterations!(s, fit, opts)

Fait remonter `completed_iterations` des diagnostics DU NOYAU vers l'état, découpé par phase.

⚠️ POURQUOI CE HELPER EXISTE PLUTÔT QU'UNE LIGNE RECOPIÉE. Sept endroits écrivent `s.bic`/`s.ofv`
(M2, M3, M4, M5, M6, M7), et il n'y avait aucun helper partagé : recopier le calcul de phase à
chacun, c'est se garantir qu'un site divergera. Celui-ci est posé d'abord là où la question se joue
— M3, l'étage dont on évalue le point — et il est prêt pour les autres.

Le découpage : le noyau compte les itérations TOTALES. La phase se déduit de `n_burnin`, que seul
l'appelant connaît (le noyau reçoit `n_burnin` et `n_em`, pas la sémantique du pilier). Un arrêt
pendant le burn-in et un arrêt pendant le lissage ne disent pas la même chose : le premier veut dire
que l'exploration n'a pas eu lieu, le second que la moyenne stochastique a été interrompue.
"""
function _noter_iterations!(s::ModelState, fit::EngineFit, opts)
    d = try fit.native.diagnostics catch; nothing end
    d isa AbstractDict || return s
    tot = get(d, "completed_iterations", -1)
    tot isa Number || return s
    tot = Int(tot)
    nb = Int(getproperty(opts, :n_burnin))
    s.iterations_total = tot
    s.iterations_burnin = min(tot, nb)
    s.iterations_lissage = max(0, tot - nb)
    # Un budget total que le noyau a reçu : n_burnin + n_em. S'arrêter avant, c'est l'arrêt anticipé.
    budget = nb + max(1, Int(getproperty(opts, :n_conv)) + Int(getproperty(opts, :n_se)))
    s.arret_anticipe = tot > 0 && tot < budget
    # Les cinq faits, lus là où le noyau les publie — `diagnostics`, et non `fit_fields` : posés
    # d'abord à côté de `params_at_bound` ils étaient dans le résumé XGBoost, et un ajustement réel
    # les rendait ABSENTS. Deux dictionnaires voisins ne sont pas le même destinataire.
    _b(k, déf) = (v = get(d, k, nothing); v isa Bool ? v : déf)
    s.stopped_by_rule    = _b("stopped_by_rule", false)
    s.completed_budget   = _b("completed_budget", false)
    s.at_bound           = _b("at_bound", false)
    s.marginal_truncated = _b("marginal_truncated", false)
    s.mm_not_identified  = _b("mm_not_identified", false)
    # Repli SIGNIFIANT et non vide : sans le champ (moteur legacy), on garde l'ancien verdict.
    s.bic_interpretable  = _b("bic_interpretable", Bool(fit.converged))
    println("[état du fit] règle=$(s.stopped_by_rule) · budget=$(s.completed_budget) · " *
            "butée=$(s.at_bound) · marginale tronquée=$(s.marginal_truncated) · " *
            "MM non identifié=$(s.mm_not_identified) · BIC interprétable=$(s.bic_interpretable)")
    println("[itérations] total=$(tot) · burn-in=$(s.iterations_burnin) · " *
            "lissage=$(s.iterations_lissage) · budget=$(budget) · " *
            "arrêt anticipé=$(s.arret_anticipe)")
    return s
end

"""Le seuil au-delà duquel l'évaluation à point fixe et l'optimisation séparée sont DIVERGENTES.

1e-3 (O, 2026-10-31). ⚠️ LA VALEUR EST CONSERVÉE (décision d'O, 2026-11-11) ; CE QUI A CHANGÉ, C'EST
CE QU'ON PEUT DIRE DE SA MARGE — ET LES NOMBRES QUI LA JUSTIFIAIENT VENAIENT D'UN AUTRE ÉTAGE.

CE QUE CE BLOC DISAIT, ET POURQUOI C'ÉTAIT FAUX. Il affirmait « très au-dessus du plus grand écart
mesuré SANS Michaelis-Menten (1,11e-06) et très en dessous du plus petit mesuré AVEC (28,72) : plus
de quatre ordres de grandeur de marge de chaque côté », en citant les jobs 1713834, 1713872, 1713938.
Relus par `sacct -o SubmitLine` : les TROIS ont lancé `scripts/pillar_b/f3/balayage_plafond_modes.jl`,
la sonde de balayage du plafond de Newton, sur des points de reprise M2. **Aucun n'a mesuré la
divergence c1.** Le seuil qui gouverne `bic_point_fixe - bic_optimisation_separee` était donc calibré
sur des écarts d'OFV d'un autre étage. Pas un chiffre périmé : un chiffre d'un autre objet.

LA MARGE RÉELLE, MESURÉE SUR LA QUANTITÉ GOUVERNÉE (job 1750868, 1 081 répertoires porteurs de
`m3_reference_c1`, un par run, classés par `param_names`) :
  · CÔTÉ FORME CLOSE (non-MM) — 1 078 écarts : médiane 0, q90 2,6e-12, **1 077 sous le seuil**.
    Le plus grand SOUS : 1,674e-04. Le plus petit AU-DESSUS : 80,263. Entre les deux, RIEN :
    le seuil est posé dans un vide de près de six ordres de grandeur, ~6× au-dessus du plus grand
    cas inerte. La distribution est franchement bimodale.
  · CÔTÉ CHEMIN INTÉGRÉ — il n'y a PAS de marge, et c'est mesuré deux fois (job 1750872 et 1750873,
    bras A/B/C avec contrôle de déterminisme) : le bruit d'intégration au réglage par défaut vaut
    **5,673e-03 sur `2cmt_fo_mm_Ffix`** (donc AU-DESSUS du seuil) et **7,087e-04 sur le chemin
    grammaire de `1cmt_iv`** (0,709× le seuil, juste en dessous). Un facteur 8 entre deux structures :
    ce bruit ne s'extrapole pas, et le seuil est à moins d'un facteur 6 de lui des deux côtés.

POURQUOI L'ABSENCE DE MARGE NE REND PAS LA RÈGLE DANGEREUSE, et il faut dire les deux ensemble.
`dbic_total = base_ref.bic - fit.bic` : changer de référence déplace le ΔBIC de
`|bic_point_fixe - bic_optimisation_separee|`, c'est-à-dire DE L'ÉCART LUI-MÊME. **La conséquence
d'un branchement parasite est donc exactement l'écart qui l'a causé** : un écart au niveau du bruit a
une conséquence au niveau du bruit, par construction. Face à `dbic > 2.0` (le plus petit seuil de
décision du pilier, pipeline.jl:200), 5,673e-03 est **352× plus petit** — et 1 763× plus petit que
les marges de 10 points. Les grands écarts (82, 192, 363), eux, ne sont pas pilotés par le bruit.

DEUX CAUSES AU MOINS, DONT E13 SUR LES MM ; LA SECONDE EST OUVERTE.
  · E13 — un init `OM2_<param>` perdu quand le nom du paramètre n'est pas déjà en capitales, `Vmax`
    et `Km` étant les seuls paramètres à casse mixte du registre — est ATTRIBUÉ sur CE chemin, et pas
    seulement sur la sonde (job 1750900, apparié sur le seul commit moteur de l'intervalle, structure
    imposée `2cmt_fo_mm_Ffix`) : l'écart passe de **+82,24039589149004** à **−2,158e-07**, et
    `origine` de `optimisation_separee_divergence` à `point_fixe_eta_map`. Le mécanisme est confirmé
    par le côté qui bouge : `bic_optimisation_separee` est IDENTIQUE au bit entre les deux bras
    (371,023929586694) tandis que `bic_point_fixe` passe de 453,264 à 371,024. C'est bien
    l'ÉVALUATION À POINT FIXE — ligne 1116 ci-dessous, `evaluate_only=true` à la 1126 — qui perdait
    l'init. Le résidu est 26 286× plus petit que le bruit d'intégration de ce chemin : indistinguable
    de la quadrature, ce qui est tout ce qu'on peut en dire.
  · LA SECONDE CAUSE EST ÉTABLIE INDÉPENDAMMENT, et elle interdit d'attribuer toute la divergence c1
    à la casse : `pillar_b_bootstrap_patient/woillard_gel_v166/rep_127` porte un écart de **80,263**
    sur `2cmt_transit_Ffix`, dont les paramètres sont KTR, CL, Q, V1, V2 — **aucun à casse mixte**.
    Ni E13 ni la quadrature de ce bras ne peuvent l'expliquer. Cause OUVERTE.
  · L'HYPOTHÈSE DU MAUVAIS CONDITIONNEMENT NE SÉPARE PAS, et un résultat qui ne sépare pas ne se
    raconte pas : p(|écart| > 1e-3) chez `rse_max > 100 %` moins la même chez `≤ 100 %`, intervalle
    rééchantillonné PAR JEU (des centaines de lignes sont des réplicats bootstrap du même jeu),
    rend IC95 [−0,0112 ; +0,0311] toutes familles et [+0 ; +0,0345] sur les non-MM seuls. Le
    contraste repose sur UN SEUL événement parmi 91 lignes à RSE élevé. Ce n'est pas une demi-cause.

Détail et provenance : `docs/pillar_b_measurements/distribution_divergence_c1_quantite_gouvernee_2026-11-11.json`,
`divergence_c1_apparie_MM_impose_2026-11-11.json`, `E13_attribution_appariee_correctif_casse_2026-11-11.json`.
"""
const SEUIL_DIVERGENCE_C1 = 1e-3

"""
    choisir_reference_c1(bic_point_fixe, bic_optimisation_separee; seuil=SEUIL_DIVERGENCE_C1)

Laquelle des deux bases sert de référence au ΔBIC, et pourquoi. Fonction PURE : elle ne lit rien
et n'écrit rien, donc un témoin l'épuise au bit sans payer d'ajustement.

LA RÈGLE (L32, décision d'O du 2026-10-31), ET ELLE EST GÉNÉRIQUE, PAS « SI MM ». Quand
l'évaluation à point fixe et l'optimisation séparée de la base DIVERGENT au-delà du seuil, la
référence est **LA MEILLEURE DES DEUX, c'est-à-dire le BIC le plus BAS**. La règle n'a pas besoin
de connaître la cause de la divergence — et c'est ce qui la rend juste : elle se déclenche sur le
SYMPTÔME.

⚠️ LA PREMIÈRE FORMULATION DISAIT « L'OPTIMISATION SÉPARÉE », ET ELLE AVAIT UN TROU DE SIGNE.
L'intention écrite était « elle ne fait entrer aucune covariable de plus » ; or prendre
systématiquement l'optimisation séparée RELÂCHE de |écart| quand l'écart est NÉGATIF, puisque la
base retenue est alors la pire des deux et que le ΔBIC mesuré contre elle est plus grand. Le cas
n'était pas théorique : `apod_drug_08` sous `2cmt_iv` a rendu −0,125441, donc au-delà du seuil.
Le témoin a montré le trou, O a tranché pour « le plus bas », et la règle resserre désormais dans
les DEUX sens. C'est le genre de défaut qu'un témoin épinglant le COMPORTEMENT trouve, là où un
témoin qui vérifierait « la règle fait quelque chose » l'aurait laissé passer.

DEUX VALEURS DISTINCTES POUR LA DIVERGENCE, et la distinction coûte un mot : `point_fixe_divergence`
et `optimisation_separee_divergence`. Le mot NU `optimisation_separee` est déjà pris — c'est la
valeur posée quand l'évaluation à point fixe n'a PAS abouti du tout (ligne ~985), et
`optimisation_separee_iov` quand le noyau la refuse. « On n'a pas pu évaluer » n'est pas « on a
évalué et choisi l'autre », et un consommateur doit pouvoir les séparer. Les deux gardent le
préfixe de l'OBJET retenu, donc un `startswith("point_fixe")` reste suffisant pour savoir lequel
a servi.

⚠️ LES NOMBRES QUI DÉCRIVAIENT ICI LE DOMAINE DE LA RÈGLE ÉTAIENT LA SIGNATURE D'UN DÉFAUT, ET
ILS SONT RETIRÉS (2026-11-11). Ce bloc disait « cinq cellules SANS Michaelis-Menten : 0,0 EXACT ·
2,27e-12 · 1,11e-06 · 0,0 EXACT · 4,72e-08 ; cinq cellules AVEC MM : +28,72 · +45,98 · +124,27 ·
+362,84 », et en concluait que l'écart « apparaît sur les structures de Michaelis-Menten et non sur
les autres ». La CAUSE est maintenant trouvée : c'est **E13**, un init de variance `OM2_<param>`
perdu quand le nom du paramètre n'est pas déjà en capitales, et `Vmax`/`Km` sont les seuls
paramètres à casse mixte du registre — donc les seules structures MM étaient touchées. Ce n'était
pas une propriété du Michaelis-Menten, c'était une faute de casse qui ne pouvait frapper que lui.
L'attribution est établie par un A/B apparié sur le seul commit moteur de l'intervalle
(`7f936a4a`), les deux bras dans la même tâche : sur les témoins sans paramètre à casse mixte le
correctif est un no-op **identique au bit**, et sur les cellules MM l'écart se ferme.

CE QUI N'EST PAS REMESURÉ, ET NE DOIT PAS ÊTRE REMPLACÉ PAR UN NOMBRE EMPRUNTÉ. La valeur du seuil,
1e-3, est CONSERVÉE. Mais la divergence c1 elle-même — `bic_point_fixe - bic_optimisation_separee`,
telle que M3 la rend sur une structure MM AVEC covariables — **n'a pas été remesurée après
`7f936a4a`**. L'écart de la sonde de balayage et le −2,3e-04 d'une réévaluation à point fixe
mesurent d'AUTRES étages : les mettre ici serait décrire ce chemin avec le chiffre d'un autre.
Tant que la remesure n'existe pas, ce bloc ne porte aucun chiffre de domaine.

LE SENS DU CHOIX EST UN RESSERREMENT, PAR CONSTRUCTION. La référence retenue est celle dont le BIC
est le plus BAS, et `dbic_total = base_ref.bic - fit.bic` : une référence plus basse rend donc un
ΔBIC plus PETIT, dans les deux sens de l'écart. La règle ne peut pas faire entrer une covariable
de plus. Mesuré sur F3 : le ΔBIC d'entrée de `CYP->Vmax` passe de 376,89 à 14,05 — plus petit, et
il entre quand même, puisque δ_in vaut 2,0.

⚠️ UN NaN N'EST PAS UNE DIVERGENCE. Si l'un des deux BIC n'est pas fini, il n'y a rien à
comparer : la référence est l'optimisation séparée et le motif le DIT, plutôt que de laisser un
`NaN > seuil` décider à `false` et choisir le point fixe en silence.
"""
function choisir_reference_c1(bic_point_fixe::Float64, bic_optimisation_separee::Float64;
                              seuil::Float64=SEUIL_DIVERGENCE_C1)
    isfinite(bic_optimisation_separee) ||
        return (bic_optimisation_separee, "optimisation_separee_bic_non_fini", NaN)
    isfinite(bic_point_fixe) ||
        return (bic_optimisation_separee, "optimisation_separee_point_fixe_non_fini", NaN)
    ecart = bic_point_fixe - bic_optimisation_separee
    if abs(ecart) > seuil
        # DIVERGENCE : le MEILLEUR des deux, c'est-à-dire le BIC le plus BAS (O, 2026-10-31,
        # après que le témoin a montré le trou de signe de la première formulation).
        return ecart < 0 ? (bic_point_fixe, "point_fixe_divergence", ecart) :
                           (bic_optimisation_separee, "optimisation_separee_divergence", ecart)
    end
    return (bic_point_fixe, "point_fixe_eta_map", ecart)
end


"""M3 — teste des covariables atomiques avec SAEM-UDE.

`df` et `kept_ids` sont nécessaires parce que `Subject` ne porte que dose/profil; les valeurs de
covariables restent dans le jeu NONMEM-like original. Les covariables sont transformées exactement
comme dans le legacy (`log_ratio`, `zscore`, binaire), puis passées au moteur avec `center=0`,
`scale=1`: le beta estimé est donc directement l'effet sur l'échelle du lien.
"""
# ── LIGNE 30 DU GEL (O, 5d37db23) : LE DÉFAUT DE M3 EST `proposition` ─────────────────────────────
# Motif écrit : NON-INFÉRIORITÉ mesurée et COÛT, pas supériorité — l'A/B (b) n'a pas de puissance
# (8727dd58 : mêmes effets sur 18/20 réplicats du bras C et 15/20 de F1b, DECOY final 1/20 dans les deux
# bras, 93 % d'ajustements SAEM en moins). `conditional` reste disponible et l'état écrit lequel a tourné
# (`verification["m3_selection"]["method"]`). UN SEUL point : `run_m3` et les deux lanceurs le lisent ici.
const M3_SELECTION_PAR_DEFAUT = "proposition"

"""Le plafond de BUDGET du nombre de termes, EN UN SEUL ENDROIT (décision d'O, 2026-10-31).

⚠️ IL Y AVAIT DEUX DÉFAUTS, ET ILS DIFFÉRAIENT. `run_m3` prenait 6, `run_m7` prenait **1** dans
sa signature (`m3_max_select::Int=1`) et AUCUN des deux lanceurs ne le passait — donc tous les
rejeux de la campagne étaient plafonnés à UN effet, là où le premier passage pouvait en garder
six. Mesuré sur la tobramycine : le premier passage retient CRCL->CL et WT->V, le rejeu s'arrête
sur `plafond_budget` après un pas.

Un plafond qui diffère entre un passage et son rejeu est un choix de modèle que personne n'a
écrit. Une seule constante, lue par les deux, et `--max-select` la remplace pour les DEUX.
"""
const M3_MAX_SELECT_PAR_DEFAUT = 6

function run_m3(s::ModelState, subjects, df::DataFrame, kept_ids::Vector{String};
                opts, engine::PKEngine=engine_from_name(s.engine),
                # ── LIGNE 9 (c) : LE SEUIL DE RSE D'UN β PASSE DE 75 À 50 % ─────────────────
                # « Une covariable est retenue seulement si l'OFV baisse au-delà du seuil contre la
                # MÊME base, si sa RSE est ≤ 50 %, et si elle ne fait passer AUCUN paramètre
                # au-dessus de son seuil (la RSE du paramètre cible comprise). » (propriétaire,
                # 2026-10-26 ; seuils posés avant toute mesure.) Le défaut était 75 %, qui ne vient
                # d'aucune décision écrite.
                dbic_threshold::Float64=2.0, rse_max::Float64=SEUIL_RSE_OMEGA_ERREUR,
                corr_threshold::Float64=0.15, max_candidates::Int=12,
                # ── LIGNE 11 DU GEL (propriétaire 13/10, gelé le 26/10) ──────────────────────
                # `max_select` passe de 1 à 6, et il n'est plus un CHOIX de modèle : c'est un
                # PLAFOND DE BUDGET. La sélection conditionnelle décide combien d'effets entrent,
                # par ses deux seuils ; ce nombre borne seulement le travail.
                # ⚠️ CE DÉFAUT EST RESTÉ À 1 PENDANT TREIZE JOURS APRÈS LA DÉCISION, et la mesure
                # qui l'a rendu visible est la référence publiée de la warfarine : elle retient
                # TROIS effets (V~logtWT, CL~logtWT, CL~logtAGE) là où la chaîne en retenait un
                # seul, par plafond et non par critère.
                max_select::Int=M3_MAX_SELECT_PAR_DEFAUT,
                parameters::Union{Nothing,Vector{String}}=nothing,
                # ── LE MODE DE SÉLECTION, ET POURQUOI IL EST UN ARGUMENT ─────────────────────
                # `atomic` (défaut, le comportement historique) : chaque paire est jugée SEULE
                # contre la base, puis les `max_select` meilleures sont prises — un top-k. Mesuré
                # sur le bras C le 13/10 : DECOY, un effet partiel NUL, est retenu 11 fois sur 20,
                # parce qu'un classement par ΔBIC atomique ne demande JAMAIS si une paire apporte
                # quelque chose EN PLUS des autres.
                # `conditional` : avant/arrière dans le modèle JOINT, critère pré-enregistré au
                # §5 du protocole AVANT ce code. Le défaut reste `atomic` pour que rien de ce qui
                # a déjà été mesuré ne bouge sans qu'on le demande.
                # LIGNE 11 DU GEL : le défaut est `conditional`, la décision du propriétaire du
                # 13/10. L'atomique juge chaque paire SEULE puis prend les k meilleures, et ne
                # demande JAMAIS si une paire apporte quelque chose EN PLUS des autres — mesuré sur
                # le bras C : DECOY, un effet partiel NUL, est retenu 11 fois sur 20.
                # Le conditionnel reste disponible par `--selection atomic` pour rejouer une mesure
                # ancienne, et l'état le DIT.
                selection::AbstractString=M3_SELECTION_PAR_DEFAUT, dbic_out::Float64=1.0,
                compute_se::Bool=true, screen_compute_se::Bool=false,
                compound::AbstractString="", cov_priors::AbstractString="",
                # M3 v2 (`proposition`) : la colonne du PATIENT quand il porte plusieurs sujets.
                colonne_patient::AbstractString="",
                covariables_imposees::AbstractString="",
                cov_init::Dict{String,Float64}=Dict{String,Float64}(),
                evaluate_only::Bool=false,
                init_overrides::Dict{String,Float64}=Dict{String,Float64}(),
                repo_root::AbstractString=normpath(joinpath(@__DIR__, "..", "..", "..", "..", "..")))
    engine isa SaemUDEEngine ||
        error("M3 : la migration par étapes des covariables est disponible pour SaemUDEEngine. " *
              "Le moteur legacy garde son SCM dans `scripts/run_pipeline.jl`.")
    isempty(s.structure) && error("M3 : aucune structure — M2 doit avoir tourné")
    # ── LIGNE 8 DU GEL, PIÈCE 1/3 : LE BIC DU MODÈLE REÇU ───────────────────────────────────────
    # Capturé AVANT tout ajustement de cet étage. C'est le modèle que M2 a retenu, et la règle dit
    # qu'un modèle final n'est jamais PIRE que son modèle de départ. Mesuré le 2026-10-26 sur
    # théophylline : M3 a retenu WT → ka et rendu un BIC de 326,43 contre 324,47 à l'entrée — la
    # covariable était jugée contre une base RÉÀJUSTÉE moins bonne, pas contre le modèle reçu. La
    # règle (c1) a réglé la RÉFÉRENCE du ΔBIC ; elle ne garantit pas que le modèle SORTANT soit
    # meilleur que l'entrant, parce que l'ajustement JOINT final est une optimisation de plus.
    bic_entree = s.bic
    # ── PIÈCE 2/3 : LES COVARIABLES REÇUES, capturées au MÊME endroit et pour la même raison ────
    # Défaut 2 (O, 2026-10-31) : le M3 relancé par M7 doit partir de l'ensemble DÉJÀ retenu. Il
    # faut donc le lire AVANT que cet étage ne touche à l'état.
    #
    # ⚠️ ET C'EST OBLIGATOIRE, mesuré : `_m3_poser_modele_de_base!` fait
    # `s.covariates = CovariateEffect[]` (ligne 484) — légitimement, puisqu'elle installe le
    # modèle de BASE, qui n'en porte aucune. Ma première version lisait `s.covariates` au moment
    # de la sélection, et le témoin a rendu « 0 effet(s) REPRIS » sans aucune perte déclarée sur
    # un état qui portait pourtant CRCL->CL et WT->V. Un ensemble lu APRÈS une remise à zéro est
    # vide, et un amorçage qui lit vide est inerte sans le dire.
    #
    # Le nom dit ce que c'est : ce que l'étage a REÇU, pas ce que l'état porte à l'instant de la
    # lecture. Les deux diffèrent, et c'est tout l'objet de cette ligne.
    covariables_recues = copy(s.covariates)
    isempty(covariables_recues) ||
        println("[M3] covariables REÇUES à l'entrée de l'étage : ",
                join([string(e.covariate, "->", e.parameter) for e in covariables_recues], ", "))
    selection in ("atomic", "conditional", "proposition") ||
        error("M3 : mode de sélection « $selection » inconnu — `atomic`, `conditional` ou " *
              "`proposition`.")
    # δ_out < δ_in STRICTEMENT : c'est ce qui empêche le cyclage (une paire qui entre pour un gain
    # > δ_in a un coût de retrait égal à ce gain, donc > δ_out, donc elle ne ressort pas au pas
    # arrière qui suit). Pré-enregistré au §5 ; vérifié ici plutôt que supposé.
    selection in ("conditional", "proposition") && !(dbic_out < dbic_threshold) &&
        error("M3 conditionnel : δ_out = $dbic_out doit être STRICTEMENT sous δ_in = " *
              "$dbic_threshold, sinon la boucle peut cycler (une paire entre, ressort, rentre).")

    rows = _m3_subject_rows(df, kept_ids)
    cov_cols = candidate_covariate_columns(df, rows)
    transformed, journal_cov = _m3_transformed_covariates(rows, cov_cols)
    # ── LES IMPUTATIONS ET LES ÉCARTS, DANS L'ÉTAT DONC DANS LE MANIFESTE (règle d'O) ───────────
    # « compte d'imputations par covariable, dans l'état et dans le manifeste ». Sans cela, la
    # phrase de Méthodes de l'article — « valeurs manquantes : mode (catégorielles) ou médiane
    # (continues), au plus 5 % des sujets, nombre rapporté par covariable » — n'aurait aucune
    # source : elle serait une intention, pas un relevé.
    s.verification["m3_imputations"] = Dict{String,Any}(
        "seuil_part_imputee" => SEUIL_IMPUTATION,
        "regles" => Dict{String,Any}("binary" => "mode", "log_ratio" => "mediane",
                                     "zscore" => "mediane",
                                     "aucune_donnee" => "ecartee, aucune imputation"),
        "n_colonnes_candidates" => length(cov_cols),
        "n_colonnes_retenues" => length(transformed),
        "n_colonnes_avec_imputation" => count(e -> get(e, "n_imputes", 0) > 0,
                                              values(journal_cov)),
        "par_colonne" => journal_cov)
    for c in sort(collect(keys(journal_cov)))
        e = journal_cov[c]
        get(e, "n_imputes", 0) > 0 && push!(s.warnings,
            "M3/imputation : « $c » — $(e["n_imputes"]) sujet(s) sur $(e["n_sujets"]) imputé(s) " *
            "par $(e["regle_imputation"]) (valeur $(e["valeur_imputee"]))" *
            (e["retenue"] ? "" : " — ÉCARTÉE : $(e["motif"])"))
        (!e["retenue"] && e["motif"] == "aucune_donnee") && push!(s.warnings,
            "M3/imputation : « $c » est ÉCARTÉE — aucune donnée dans cette colonne. Ce n'est pas " *
            "une covariable constante : c'est une absence, et aucun β n'y est estimable.")
    end
    m = PK_MODELS[s.structure]
    isempty(transformed) && begin
        s.covariates = CovariateEffect[]
        CSV.write(joinpath(s.outdir, "M3_covariates.csv"), DataFrame())
        _m3_consigner_passage_avorte!(s, "aucune_covariable_testable";
            details=Dict{String,Any}("n_covariables_candidates" => 0,
                "pourquoi" => "le jeu ne porte aucune colonne de covariable candidate : il n'y a " *
                              "rien à cribler, et ce n'est pas un criblage qui n'a rien retenu"))
        record!(s, "M3", "aucune covariable testable", "data";
                details=Dict{String,Any}("n_covariables_candidates" => 0))
        save_state(s)
        return s
    end

    params = parameters === nothing ? copy(s.param_names) : copy(parameters)
    filter!(p -> p in m.params, params)
    isempty(params) && error("M3 : aucun paramètre cible testable dans la structure $(s.structure)")

    # L'évaluation seule n'a de sens QUE sur un modèle de covariables déclaré. Sur le chemin de
    # découverte, zéro itération ne découvrirait rien et rendrait un modèle vide : on REFUSE plutôt
    # que de rendre un artefact muet. (Le chemin imposé est choisi plus bas, sur `specs`.)
    if evaluate_only && isempty(strip(String(covariables_imposees)))
        error("M3 : `--evaluate-only` demande un modèle de covariables DÉCLARÉ (`--covariates`). " *
              "À zéro itération, une recherche de covariables ne chercherait rien et rendrait un " *
              "modèle vide sans le dire. Refusé plutôt qu'ignoré.")
    end
    # LE CONTRÔLE STRICT DES CLÉS DE β, UNE FOIS, AVANT TOUT AJUSTEMENT.
    #
    # Il est ICI et non dans `engine_fit` parce que M3 appelle `engine_fit` plusieurs fois avec le
    # MÊME init et des ensembles d'effets différents (son `base_fit` n'en a aucun) : une garde par
    # ajustement refuse des appels justes, ce qu'elle a fait la nuit du 2026-10-05/06. L'étage, lui,
    # connaît les effets qu'il VA ajuster, donc il peut juger les clés — et le faire au démarrage.
    if !isempty(cov_init)
        attendus = Set{String}()
        # `parse_covariables_imposees` rend des `(cov, par, forme)` — vérifié dans la source
        # (ligne 191) et non supposé : j'avais écrit `sp.covariate`/`sp.parameter`, qui n'existent
        # pas. Une garde qui ne compile pas ne garde rien.
        for sp in parse_covariables_imposees(covariables_imposees)
            push!(attendus, "$(sp.cov)_on_$(sp.par)")
        end
        if isempty(attendus)
            error("M3 : des β sont déclarés par `--cov-init` (" *
                  join(sort(collect(keys(cov_init))), ", ") * ") mais AUCUNE covariable n'est " *
                  "imposée. Un β ne se déclare que sur un effet que ce run va ajuster : passer " *
                  "`--covariates`, ou retirer `--cov-init`. Refusé plutôt qu'ignoré.")
        end
        mauvaises = sort([k for k in keys(cov_init) if !(k in attendus)])
        isempty(mauvaises) || error(
            "M3 : clé(s) de `--cov-init` qui ne correspondent à AUCUN effet imposé : " *
            join(mauvaises, ", ") * ".\nCe run ajuste : " * join(sort(collect(attendus)), ", ") *
            ".\n⚠️ Les β gardent les noms AppJP (`STUDY_on_V1`), PAS les noms moteur " *
            "(`STUDY_on_V`) : c'est `beta_name` qui le décide, et cette asymétrie a produit sept " *
            "clés dans le vide le 2026-10-05.")
    end
    init = _init_from_state(s)
    # θ, ω² et σ DÉCLARÉS par l'opérateur. ⚠️ `--init` n'était lu QUE par M0 : passé à M3 il tombait
    # dans le vide, et une évaluation censée se faire « au point d'un moteur tiers » évaluait en fait
    # un point HYBRIDE — les β visés, mais les θ/ω²/σ du point de reprise de M0. Une mesure a été
    # annulée pour cela le 2026-10-04 (job 1246434), et c'est la quatrième fois en deux semaines
    # qu'un réglage tombait dans le vide sur ce chemin. La garde d'arguments inconnus de
    # `run_stage.jl` ferme la classe ; ce paramètre ferme le cas.
    if !isempty(init_overrides)
        pnoms = Set(uppercase.(PK_MODELS[s.structure].params))
        for k in keys(init_overrides)
            # Même refus que M0 : une clé réservée doit désigner un paramètre de CETTE structure.
            for pfx in ("OM2_", "IOV2_")
                startswith(k, pfx) || continue
                cible = k[length(pfx)+1:end]
                cible in pnoms || error(
                    "M3/init : « $k » ne désigne aucun paramètre de « $(s.structure) » " *
                    "(paramètres : $(join(sort(collect(pnoms)), ", "))). Refusé plutôt qu'ignoré.")
            end
            startswith(k, "IOV2_") && error(
                "M3/init : « $k » initialise une variance INTER-OCCASION, que M3 n'ajuste pas. " *
                "La passer à M4 par `--iov-init`. Refusé plutôt qu'ignoré.")
            # Sur la clé MAJUSCULISÉE : `parse_theta_init` majusculise, donc `HT_on_CL` arrive
            # en `HT_ON_CL` et un test sur « _on_ » ne matcherait jamais.
            occursin("_ON_", uppercase(k)) && error(
                "M3/init : « $k » est un β de covariable — le passer par `--cov-init`, pas par " *
                "`--init`, pour que le journal distingue les deux. Refusé plutôt qu'ignoré.")
        end
        init = merge(init, init_overrides)
    end
    # Les β DÉCLARÉS, par les clés réservées `<cov>_on_<param>` que le noyau lit (`_beta_names`).
    # M0 les REFUSE — il ajuste le modèle sans covariable — donc c'est ici, et seulement ici,
    # qu'elles ont un sens. `_m3_replication` reçoit CETTE init, donc le mode imposé en profite
    # aussi : c'est exactement le cas qui a besoin de partir d'un point publié.
    if !isempty(cov_init)
        init = merge(init, cov_init)
        decl = sort(["$k=$v" for (k, v) in cov_init])
        println("[M3/init] $(length(decl)) β DÉCLARÉ(S) : " * join(decl, ", "))
        # ⚠️ Un β déclaré n'est PAS un β fixé : le SAEM l'estime à partir de ce départ. Le dire,
        # parce que la différence est exactement celle que ce pilier ne sait pas encore faire.
        println("[M3/init] ces β sont des DÉPARTS, pas des contraintes — le pas M les estime")
        push!(s.warnings,
              "M3 : β de covariables INITIALISÉS par l'opérateur (" * join(decl, ", ") * "). " *
              "Ce sont des POINTS DE DÉPART, estimés ensuite par le SAEM, et non des valeurs " *
              "fixées. Un run qui s'en sert éprouve l'optimiseur depuis un autre départ ; ses β " *
              "ne se comparent à ceux d'un run parti de zéro qu'en le sachant.")
    end
    # LE JOURNAL IMPRIME LE POINT EFFECTIVEMENT POSÉ, après tous les écrasements. Demandé par le
    # couloir O le 2026-10-04 : « si θ, ω² ou σ viennent du point de reprise et non du point visé,
    # l'évaluation porte sur un point hybride et son chiffre ne dit rien ». Un point qu'on ne lit
    # pas dans le journal n'est pas un point déclaré.
    if !isempty(init_overrides) || !isempty(cov_init)
        origine(k) = haskey(init_overrides, k) || haskey(cov_init, k) ? "déclaré" : "état (M0…)"
        println("[M3/point] le point de DÉPART effectivement posé :")
        for k in sort(collect(keys(init)))
            println("[M3/point]   $k = $(init[k])   ← $(origine(k))")
        end
        manquants = [b for b in keys(cov_init) if !haskey(init, b)]
        isempty(manquants) || println("[M3/point] ⚠️ β déclaré(s) que l'init ne porte pas : " *
                                      join(sort(manquants), ", "))
    end
    mask = isempty(s.iiv_mask) ? nothing : s.iiv_mask
    current_err = Symbol(s.residual_error)
    # ── L29 : BASE COUPÉE ⇒ L'ÉTAGE N'APPLIQUE RIEN (règle d'O, 2026-10-31) ───────────────────
    # Lever ferait échouer tout le run pour un motif de TEMPS, alors que le modèle reçu de M2 reste
    # valide et publiable. On le garde, et on DIT que le criblage de covariables n'a pas eu lieu.
    base_fit, _coupe_b3, _motif_b3, _ = ajuster_candidat(etage="M3",
                                                         quoi="l'ajustement de référence") do
        engine_fit(engine, s.structure, subjects, init; opts=opts, iiv_mask=mask,
                   compute_se=false, residual_error=current_err,
                   source_dataset=s.dataset, source_dv_scale=s.dv_scale)
    end
    if base_fit === nothing && _coupe_b3
        _m3_consigner_passage_avorte!(s, "reference_coupee_par_le_budget";
            details=Dict{String,Any}("motif" => _motif_b3,
                "pourquoi" => "sans ajustement de référence il n'y a pas de BIC de départ : aucune " *
                              "covariable n'est criblée, et le modèle de l'étage précédent est gardé"))
        record!(s, "M3", "NON LISIBLE (budget) : l'ajustement de référence a été coupé — " *
                "aucune covariable n'est criblée, le modèle de l'étage précédent est conservé",
                "budget";
                details=Dict{String,Any}("motif" => _motif_b3,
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
    base_fit === nothing && error("M3 : fit de référence SAEM-UDE impossible — $_motif_b3")

    # ── RÈGLE (c1) DU PROPRIÉTAIRE, PRÉ-ENREGISTRÉE LE 2026-10-26 ───────────────────────────────
    # UNE COVARIABLE EST JUGÉE CONTRE LE MODÈLE DE DÉPART ÉVALUÉ À SON PROPRE POINT, et non contre
    # une OPTIMISATION SÉPARÉE de ce modèle. Le ΔBIC doit mesurer l'apport de la covariable, pas
    # l'écart entre deux optimisations.
    # MESURÉ AVANT D'ÉCRIRE CECI (job 1701756, warfarin, budget 60/100 de `run_all.jl`, cinq
    # graines) : l'étendue du ΔBIC vaut 2,4054 points pour un seuil de 2,0 — la résolution du
    # critère est du même ordre que son seuil — et l'étendue de la BASE SEULE en vaut 1,6905, donc
    # l'essentiel. Conséquence nommable : sur warfarin, `WT -> CL` vaut +1,9494 contre δ_in = 2,0,
    # soit un rejet qui tient à 0,05 point, à l'intérieur du bruit.
    # LE MÉCANISME : `evaluate_only` + le point complet (θ, OM2_, SIGMA_) + `eta_init = eta_map`.
    # ⚠️ `eta_map` ET NON `eta_laplace`, et ce n'est pas le choix intuitif : le noyau documente que
    # `eta_map` (= `s1`) est « le SEUL départ qui reproduit l'appel de l'ajustement », là où les
    # modes « vaudraient mieux que zéro mais ne reproduiraient pas le site d'appel »
    # (SaemUDE.jl:9193). Sans `eta_init`, `s1` reste à ZÉRO et la réévaluation part froid : 406,84
    # points d'écart mesurés sur 170 sujets à 3 observations (adapter.jl, 2026-10-25).
    # SI LA RÉÉVALUATION ÉCHOUE OU DÉRIVE, on garde `base_fit.bic` et on le DIT : un ΔBIC calculé
    # contre une référence qu'on n'a pas pu poser n'est pas celui que la règle demande.
    base_ref = base_fit
    base_ref_origine = "optimisation_separee"
    if !any(base_fit.iov_mask)        # le noyau REFUSE `eta_init` sur le chemin IOV
        pt = Dict{String,Float64}()
        for (p, v) in zip(s.param_names, base_fit.theta)
            isfinite(v) && v > 0 && (pt[p] = v)
        end
        for (i, p) in enumerate(s.param_names)
            i <= length(base_fit.omega) && isfinite(base_fit.omega[i]) && base_fit.omega[i] > 0 &&
                (pt["OM2_" * p] = base_fit.omega[i])
        end
        isfinite(base_fit.sigma_add) && base_fit.sigma_add > 0 && (pt["SIGMA_ADD"] = base_fit.sigma_add)
        isfinite(base_fit.sigma_prop) && base_fit.sigma_prop > 0 && (pt["SIGMA_PROP"] = base_fit.sigma_prop)
        # L29 — bornée comme les autres. Coupée, le ΔBIC reste mesuré contre l'optimisation
        # séparée : c'est la même dégradation que celle déjà prévue pour une exception, et le
        # motif le DIT (il nomme la coupure, là où l'ancien texte parlait d'« impossible »).
        r, _, _motif_c1, _ = ajuster_candidat(etage="M3",
                                              quoi="la réévaluation à point fixe (règle c1)") do
            engine_fit(engine, s.structure, subjects, pt; opts=opts, iiv_mask=mask,
                       compute_se=false, residual_error=current_err, evaluate_only=true,
                       eta_init=isempty(base_fit.eta_map) ? nothing : base_fit.eta_map,
                       source_dataset=s.dataset, source_dv_scale=s.dv_scale)
        end
        r === nothing &&
            push!(s.warnings, "M3/(c1) : réévaluation à point fixe non aboutie — le ΔBIC reste " *
                              "mesuré contre l'optimisation séparée. $_motif_c1")
        if r !== nothing
            # L32 : la règle décide, et elle est TESTABLE séparément de cet appel.
            _bic_c1, base_ref_origine, _ecart_c1 = choisir_reference_c1(r.bic, base_fit.bic)
            base_ref = (base_ref_origine == "point_fixe_eta_map") ? r : base_fit
            # Garde de cohérence INTERNE, et elle est gratuite : la règle rend un BIC, et l'objet
            # choisi ici doit porter le MÊME. Un désaccord ne serait pas un écart numérique mais
            # un défaut de CÂBLAGE entre la règle et son site d'appel — le genre de chose qui
            # passe inaperçue parce que les deux nombres sont plausibles séparément.
            (isnan(_bic_c1) && isnan(base_ref.bic)) || _bic_c1 == base_ref.bic ||
                error("M3/(c1) : la règle rend $(_bic_c1) et le site d'appel a choisi " *
                      "$(base_ref.bic) — câblage incohérent")
            s.verification["m3_reference_c1"] = Dict{String,Any}(
                "origine" => base_ref_origine,
                "bic_retenu" => base_ref.bic,
                "bic_point_fixe" => r.bic,
                "bic_optimisation_separee" => base_fit.bic,
                "ecart" => _ecart_c1,
                "seuil_de_divergence" => SEUIL_DIVERGENCE_C1,
                # ⚠️ CETTE CHAÎNE EST LA DESCRIPTION QUE L'ARTEFACT PORTE, et elle a contredit
                # son propre corps pendant une version : j'avais corrigé la docstring et
                # l'avertissement pour « le BIC le plus bas » en laissant ici le texte de la
                # première règle (« l'optimisation séparée »). Un run l'a écrite telle quelle dans
                # son summary. C'est la description qu'un lecteur prend pour la règle, donc elle
                # se corrige AVEC le code, jamais après.
                "regle" => "L32 (O, 2026-10-31) : au-delà du seuil de divergence, la référence " *
                           "est la MEILLEURE des deux, c'est-à-dire le BIC le plus BAS — donc le " *
                           "ΔBIC est resserré quel que soit le signe de l'écart. Générique, " *
                           "pas « si MM ».",
            )
            if endswith(base_ref_origine, "_divergence")
                _retenu = startswith(base_ref_origine, "point_fixe") ?
                          "l'évaluation à point fixe" : "l'optimisation séparée"
                push!(s.warnings,
                      "M3/(c1) : l'évaluation à point fixe DIVERGE de l'optimisation séparée de " *
                      "$(round(_ecart_c1, digits=4)) point(s), au-delà du seuil de " *
                      "$(SEUIL_DIVERGENCE_C1) — la référence du ΔBIC est $(_retenu), qui est la " *
                      "MEILLEURE des deux (BIC le plus bas), donc le ΔBIC est resserré quel que " *
                      "soit le signe de l'écart (L32). La règle se déclenche sur le SYMPTÔME, pas " *
                      "sur la structure, et c'est ce qui la rend juste. ⚠️ La description portée " *
                      "ici jusqu'au 2026-11-10 disait « cet écart apparaît sur les structures de " *
                      "Michaelis-Menten et non sur les autres » et « la CAUSE reste ouverte » : " *
                      "les deux sont PÉRIMÉES. La cause est E13 — un init `OM2_<param>` perdu " *
                      "quand le nom n'est pas déjà en capitales, Vmax/Km étant les seuls " *
                      "paramètres à casse mixte, donc les seules structures MM atteignables — " *
                      "attribuée le 2026-11-11 par un A/B apparié sur le correctif 7f936a4a. La " *
                      "divergence c1 des structures MM n'est PAS remesurée depuis ce correctif : " *
                      "si cet avertissement apparaît, l'écart ci-dessus est à prendre pour " *
                      "lui-même et non comparé aux chiffres du 2026-10-31.")
            end
        end
    else
        push!(s.warnings, "M3/(c1) : chemin IOV — le noyau refuse `eta_init` (η_patient et " *
                          "κ_occasion sous une autre forme), donc le ΔBIC reste mesuré contre " *
                          "l'optimisation séparée. Dit, pas ignoré.")
        base_ref_origine = "optimisation_separee_iov"
    end
    println("[M3/(c1)] référence du ΔBIC : $(base_ref_origine) · BIC = " *
            "$(round(base_ref.bic, digits=4)) (optimisation séparée : " *
            "$(round(base_fit.bic, digits=4)) · écart " *
            "$(round(base_ref.bic - base_fit.bic, digits=4)))")

    # MODE RÉPLICATION : la spécification est dictée, il n'y a rien à cribler.
    # ⚠️ UNE RÉFÉRENCE SANS COVARIABLE EST AUSSI UNE SPÉCIFICATION À RÉPLIQUER : la démo
    # théophylline de Monolix n'en retient aucune (le WT → V testé y est non significatif), et la
    # Table 2 de Woillard est le modèle « covariate-free ». `--covariates none` l'impose.
    # VIDE N'EST PAS « AUCUNE » : vide est la DÉCOUVERTE. Les confondre ferait d'une réplication
    # sans covariable un criblage déguisé, dont le BIC ne se compare plus à celui de la référence
    # — et c'est précisément le chiffre que la comparaison « même / semblable / meilleur / pire »
    # repose dessus.
    if lowercase(strip(String(covariables_imposees))) == "none"
        return _m3_replication(s, subjects, df, kept_ids, transformed, params, m, init, mask,
                               current_err, base_fit,
                               NamedTuple{(:cov, :par, :forme),Tuple{String,String,String}}[];
                               base_ref=base_ref,
                               opts=opts, engine=engine, compute_se=compute_se,
                               evaluate_only=evaluate_only)
    end
    specs = parse_covariables_imposees(covariables_imposees)
    isempty(specs) ||
        # ÉVALUATION SEULE : seul le chemin IMPOSÉ la porte, et c'est voulu. Évaluer un point
        # déclaré n'a de sens que sur un modèle de covariables DÉCLARÉ ; une « découverte » à zéro
        # itération ne découvrirait rien et rendrait un modèle vide sans le dire.
        return _m3_replication(s, subjects, df, kept_ids, transformed, params, m, init, mask,
                               current_err, base_fit, specs;
                               base_ref=base_ref,
                               opts=opts, engine=engine, compute_se=compute_se,
                               evaluate_only=evaluate_only)

    candidates = _m3_ranked_candidates(base_fit, transformed, params;
                                       corr_threshold=corr_threshold)
    max_candidates > 0 && length(candidates) > max_candidates &&
        (candidates = candidates[1:max_candidates])

    # Les priors du Pilier A, lus PAR COMPOSÉ. Ils ne décident pas : ils garantissent l'essai.
    stem = replace(basename(s.dataset), r"\.csv$" => "")
    pdom, ppairs, pchemin, porigine =
        charger_priors_covariables(compound, stem, repo_root; explicite=cov_priors)
    # Le SENS des colonnes, lu dans le dictionnaire du jeu : c'est LUI qui autorise l'appariement.
    psens, dchemin, dorigine = charger_sens_colonnes(stem, repo_root)
    soutenues, pmotifs = _m3_paires_soutenues(pdom, ppairs, cov_cols, params, psens, dorigine)
    essayees = Set((c.cov, c.par) for c in candidates)
    ajoutees = Tuple{String,String}[]
    for (cov, par) in sort(collect(soutenues))
        (cov, par) in essayees && continue
        haskey(transformed, cov) || continue
        # La corrélation η peut être sous le seuil, ou la troncature avoir coupé : une paire que A
        # soutient est essayée quand même, et le BIC tranche. C'est la seule faveur qu'elle reçoit.
        # `rank = -1` : essayée en DERNIER. Le prior ne la fait pas passer devant une paire que la
        # donnée désigne — il l'empêche seulement d'être jetée sans essai.
        push!(candidates, (cov=cov, par=par, kind=transformed[cov].kind, corr=NaN, rank=-1.0))
        push!(ajoutees, (cov, par))
    end
    if !isempty(pdom) || !isempty(ppairs)
        println("[M3/priors] $(length(pdom)) domaine(s) + $(length(ppairs)) paire(s) de " *
                "$(basename(pchemin)) (clé : $porigine) → $(length(soutenues)) paire(s) testable(s), " *
                "dont $(length(ajoutees)) ajoutée(s) que l'écran avait écartée(s)")
    else
        println("[M3/priors] aucun prior biologique ($porigine) — criblage aveugle, ce qui est " *
                "un mode VALIDE du pilier, pas un défaut (invariant §5.5)")
    end
    println("[M3/priors] dictionnaire : " *
            (dorigine == "jeu" ? basename(dchemin) : dorigine) *
            " → $(length(psens)) colonne(s) de sens déclaré ; appariement PAR LE PONT " *
            "`pillar_a_covariate`, jamais par le nom de la colonne")
    for (cv, mt) in sort(collect(pmotifs))
        startswith(mt, "pont:") || println("[M3/priors]   $cv : aucun prior ($mt)")
    end
    porigine == "dataset_stem" && push!(s.warnings,
        "M3/priors : priors lus sur le RADICAL DU JEU ($(basename(pchemin))) faute de fichier " *
        "par composé. Un nom de fichier n'est pas un composé : vérifier que ce fichier décrit " *
        "bien le composé de ce jeu.")
    # Le repli GÉNÉRIQUE, nommé comme l'est déjà le repli par radical de jeu. Il ne l'était nulle
    # part : `porigine` n'était qu'imprimé sur la sortie standard, que personne ne relit (couloir O,
    # 18/10 — la prémisse « comme dataset_stem l'est déjà » visait cet avertissement, pas le
    # manifeste, qui ne portait AUCUNE origine de prior).
    porigine == "default" && push!(s.warnings,
        "M3/priors : priors lus sur le fichier GÉNÉRIQUE ($(basename(pchemin))) faute de fichier " *
        "par composé ET par radical de jeu. Un prior générique ne décrit aucun composé en " *
        "particulier ; `PIPE_V2_SUMMARY.json` le nomme " *
        "(`covariate_prior_source.prior_origin = default`). ⚠️ CE MESSAGE DISAIT « le manifeste », " *
        "et c'est FAUX : `_m10_summary` est écrit dans PIPE_V2_SUMMARY.json, pas dans " *
        "PIPE_V2_B_MODEL_MANIFEST.json, qui ne porte pas cette clé du tout. Un avertissement qui " *
        "renvoie au mauvais artefact envoie son lecteur chercher un champ absent et conclure au " *
        "défaut (mesuré le 2026-10-26 : j'y ai moi-même conclu).")
    (dorigine != "jeu" && (!isempty(pdom) || !isempty(ppairs))) && push!(s.warnings,
        "M3/priors : un fichier de priors a été lu ($(basename(pchemin))) mais ce jeu n'a pas de " *
        "COVARIATE_DICTIONARY_$(stem).json. Aucune colonne ne peut donc être appariée au " *
        "vocabulaire du Pilier A, et le criblage est aveugle — un mode VALIDE du pilier " *
        "(invariant §5.5), mais un manifeste sans `prior_supported` a ici une cause nommée, " *
        "et ce n'est pas « A ne soutient rien ».")
    # Dans l'ÉTAT, donc dans le manifeste : sans cela, « aucun prior ne soutenait cette paire » et
    # « aucun prior n'a été lu » se lisent pareil chez le consommateur.
    s.verification["m3_priors"] = Dict{String,Any}(
        "prior_path" => isempty(pchemin) ? "" : basename(pchemin),
        "prior_origin" => porigine,
        "dictionary_path" => dorigine == "jeu" ? basename(dchemin) : "",
        "dictionary_origin" => dorigine,
        "pairing_key" => "pillar_a_covariate",
        "n_domains" => length(pdom),
        "n_explicit_pairs" => length(ppairs),
        "n_supported_pairs" => length(soutenues),
        "n_added_by_prior" => length(ajoutees),
        "per_column" => Dict{String,Any}(cv => mt for (cv, mt) in pmotifs))

    error_rows = NamedTuple[]
    trial_records = NamedTuple[]
    # Borne d'étage : armée ici, après l'ajustement de base, qui n'est jamais sacrifié.
    set_stage_deadline!(_stage_budget_seconds())
    non_essayes = String[]
    rows_cond = NamedTuple[]
    trace_sel = Dict{String,Any}("selection" => selection)
    # LA MÉTHODE, DANS LE MANIFESTE. `covariate_model_origin` dit imposé/découvert ; il ne dit pas
    # COMMENT on a découvert. Le classement marginal (`atomic`) et la sélection conditionnelle
    # pas-à-pas (`conditional`) sont deux méthodes aux comportements de type I différents, et les
    # trois manifestes relus le 18/10 ne portaient aucune clé qui les distingue. Un lecteur ne
    # pouvait pas savoir laquelle a produit le modèle qu'il lit — y compris pour un run lancé par
    # `run_all.jl`, qui n'expose pas ces drapeaux et retombe donc TOUJOURS sur `atomic`.
    s.verification["m3_selection"] = Dict{String,Any}(
        "method" => selection,
        "corr_threshold" => corr_threshold,
        "dbic_in" => dbic_threshold,
        "dbic_out" => selection in ("conditional", "proposition") ? dbic_out : nothing,
        "max_select" => max_select,
        "max_candidates" => max_candidates,
        # LIGNE 9 (c) : les DEUX moitiés du critère, publiées avec leur valeur appliquée.
        "rse_beta_max_pct" => rse_max,
        "rse_parametre_max_pct" => SEUIL_RSE_PARAMETRE_M3,
        "rse_parametre_signal_pct" => SEUIL_RSE_EFFETS_FIXES,
        "tolerance_m2ll_similaire" => TOL_M2LL_SIMILAIRE,
        "critere_ligne9c" => "un effet est retenu si ΔBIC > δ_in contre la MÊME base, si la RSE " *
                             "de son β est ≤ " * string(rse_max) * " %, et s'il ne fait passer " *
                             "AUCUN paramètre structurel au-dessus de " *
                             string(SEUIL_RSE_PARAMETRE_M3) * " % ; au-dessus de " *
                             string(SEUIL_RSE_EFFETS_FIXES) * " % le modèle est signalé, et un " *
                             "modèle non signalé de −2LL similaire lui est préféré")

    # Les DEUX chemins ajustent par le même appel et construisent leurs effets de la même façon :
    # deux copies divergeraient, et l'attribution entre « atomique » et « conditionnel » exige que
    # ce soit la SEULE chose qui change entre eux.
    # L29 — LA fermeture d'ajustement des deux chemins, bornée EN UN SEUL endroit : c'est
    # justement parce que les deux chemins partagent cet appel que la borne n'a pas à être posée
    # deux fois. Elle garde son contrat — elle rend un ajustement ou `nothing` —, et le COMPTE par
    # étage est ce qui distingue une coupure d'un échec (`compteurs_candidats()`).
    _ajuster = eff -> first(ajuster_candidat(etage="M3",
                                quoi=isempty(eff) ? "le modèle sans covariable" :
                                     join(["$(e.covariate)->$(e.parameter)" for e in eff], "+")) do
        engine_fit(engine, s.structure, subjects, init; opts=opts, iiv_mask=mask,
                   compute_se=screen_compute_se, residual_error=current_err,
                   covariate_effects=eff,
                   subject_covariates=_m3_covariate_map(kept_ids, transformed, eff),
                   source_dataset=s.dataset, source_dv_scale=s.dv_scale)
    end)
    _effets = cands -> CovariateEffect[
        _m3_pose_reference!(CovariateEffect(covariate=c.cov, parameter=c.par, shape=c.kind,
                                            source=((c.cov, c.par) in soutenues) ? "prior_guided" :
                                                   "blind_screen",
                                            prior_supported=(c.cov, c.par) in soutenues),
                            transformed) for c in cands]

    # ── LES EFFETS À REPRENDRE, TRADUITS, EN UN SEUL ENDROIT ────────────────────────────────────
    # Défaut 2 (O, 2026-10-31). Les DEUX branches de sélection partaient d'un ensemble VIDE —
    # `conditional` et `proposition` ont chacune leur `courant = NamedTuple[]` — et j'avais d'abord
    # amorcé la seule `conditional`. Or depuis L30 le défaut est `proposition` : mon correctif était
    # donc INERTE sur le chemin que la chaîne emploie, et c'est le témoin qui l'a dit
    # (`m3_passages` portait `selection: "proposition"` et `effets_repris_au_depart: []`).
    # D'où UN point de traduction, et deux adaptateurs de forme — plutôt que deux copies qui
    # dérivent, ce qui est exactement la faute que cette session a payée trois fois.
    #
    # ⚠️ UN EFFET DONT LE PARAMÈTRE CIBLE A DISPARU EST DÉCLARÉ PERDU, jamais réaffecté en silence
    # à un autre paramètre (exigence d'O). La traduction passe par `_m7_traduit_param` (V↔V1,
    # KA↔KTR) : une seule copie de cette règle, celle de M7. Et les deux motifs de perte sont
    # DISTINCTS — « le paramètre n'existe pas dans cette structure » n'est pas « la paire n'est
    # plus candidate ici ».
    # ⚠️ ET LA SOURCE DE L'ÉTAT N'EST PAS CELLE QU'ON CROIT, ce qui a coûté trois montages de
    # témoin. `run_stage.jl:380-393` choisit l'état de départ dans CET ordre : `--from <étape>`,
    # puis LE POINT DE REPRISE DE L'ÉTAPE PRÉCÉDENTE s'il existe, et `model_state.json` seulement
    # en DERNIER RECOURS. Un témoin qui copie les points M0 à M6 puis lance `--stage M3` sans
    # `--from` charge donc M2.json — aucune covariable, `loop_pass = 0` — et le `model_state.json`
    # qu'il a préparé n'est jamais lu. L'amorçage ne reprend alors rien, et c'est le MONTAGE qui
    # est en cause, pas cette fonction.
    function _effets_a_reprendre()
        base = NamedTuple[]
        perdus = Dict{String,String}()
        isempty(covariables_recues) && return (base, perdus)
        for e in covariables_recues
            id = string(e.covariate, "->", e.parameter)
            cible = _m7_traduit_param(e.parameter, params)
            if cible === nothing
                perdus[id] = "le paramètre « $(e.parameter) » n'existe pas dans " *
                             "« $(s.structure) » et n'a pas d'homologue"
                continue
            end
            k = findfirst(c -> c.cov == e.covariate && c.par == cible, candidates)
            if k === nothing
                perdus[id] = "la paire ($(e.covariate) -> $cible) n'est pas candidate ici " *
                             "(colonne absente, constante, ou écartée)"
                continue
            end
            c = candidates[k]
            push!(base, (cov=c.cov, par=c.par, kind=c.kind, corr=c.corr, rank=c.rank,
                         dbic=e.delta_bic, beta=e.beta, rse=e.rse_pct))
        end
        return (base, perdus)
    end

    if selection == "conditional"
        # ── SÉLECTION CONDITIONNELLE : AVANT / ARRIÈRE DANS LE MODÈLE JOINT ──────────────────
        # Critère pré-enregistré au §5 du protocole le 13/10 au soir, AVANT ce code, et il ne
        # change qu'UNE chose par rapport à l'atomique : les effets sont jugés dans le modèle
        # JOINT. Les seuils sont ceux de l'atomique (δ_in = `dbic_threshold`, garde de RSE).
        #   · pas avant  : depuis M, chaque paire absente est ajustée dans M + paire ;
        #                  ΔBIC_entrée = BIC(M) − BIC(M + paire) ; la MEILLEURE entre si > δ_in.
        #                  UNE SEULE paire par pas.
        #   · pas arrière: après chaque entrée, un terme t sort si BIC(M − t) − BIC(M) < δ_out.
        #   · arrêt      : quand aucune candidate n'atteint δ_in. PAS DE TOP-K. `max_select` ne
        #                  survit qu'en PLAFOND DE BUDGET, et l'arrêt par budget est ÉCRIT.
        # ── LE M3 RELANCÉ PART DE L'ENSEMBLE DÉJÀ RETENU (branche conditionnelle) ──────────
        # La traduction est faite UNE fois, par `_effets_a_reprendre` ; ici on n'adapte que la
        # FORME des entrées de cette branche (elle porte `bic`, que l'ajustement de départ remplit).
        _repris, _perdus_depart = _effets_a_reprendre()
        _n_ajust_depart = 0          # l'ajustement de l'ensemble repris est COMPTÉ, pas offert
        courant = NamedTuple[(cov=t.cov, par=t.par, kind=t.kind, corr=t.corr, rank=t.rank,
                              dbic=t.dbic, beta=t.beta, rse=t.rse, bic=NaN) for t in _repris]
        bic_courant = base_ref.bic
        if !isempty(courant)
            # Le BIC de DÉPART est celui du modèle AVEC les effets repris : le mesurer coûte UN
            # ajustement, et sans lui les ΔBIC du premier pas se mesureraient contre une base qui
            # ne porte pas ces effets — donc contre autre chose que le modèle courant.
            _n_ajust_depart += 1
            _fit_depart = try
                _ajuster(_effets(courant))
            catch err
                @warn "M3 : l'ajustement de l'ensemble REPRIS a échoué — on repart de la base" err
                nothing
            end
            if _fit_depart !== nothing && isfinite(_fit_depart.bic)
                bic_courant = _fit_depart.bic
                for (i, t) in enumerate(courant)
                    courant[i] = (cov=t.cov, par=t.par, kind=t.kind, corr=t.corr, rank=t.rank,
                                  dbic=t.dbic, beta=t.beta, rse=t.rse, bic=_fit_depart.bic)
                end
            else
                # On ne garde PAS un ensemble dont on ne sait pas lire le BIC : les ΔBIC du
                # premier pas seraient mesurés contre une base inconnue. On le DIT.
                for t in courant
                    _perdus_depart[string(t.cov, "->", t.par)] =
                        "l'ajustement de l'ensemble repris n'a pas rendu de BIC fini"
                end
                empty!(courant)
            end
        end
        println("[M3] départ : $(length(courant)) effet(s) REPRIS" *
                (isempty(_perdus_depart) ? "" : " · $(length(_perdus_depart)) perdu(s) : " *
                 join(["$k ($v)" for (k, v) in _perdus_depart], " | ")))
        flush(stdout)
        trace_sel["effets_repris_au_depart"] = [string(t.cov, "->", t.par) for t in courant]
        trace_sel["effets_perdus_au_depart"] = _perdus_depart
        restantes = [c for c in candidates
                     if !any(t -> t.cov == c.cov && t.par == c.par, courant)]
        pas = 0
        motif_arret = "critere"
        n_ajustements = _n_ajust_depart
        journal = Dict{String,Any}[]
        # ── LE PAS ARRIÈRE, EN FERMETURE — parce qu'il doit tourner AVANT la boucle avant ────
        # Il était écrit EN LIGNE dans le corps de la boucle avant, donc il ne tournait qu'APRÈS
        # une entrée. Sur un ensemble AMORCÉ (le M3 relancé par M7), la boucle avant casse sur
        # « critere » dès que plus rien n'atteint δ_in — c'est le cas normal, puisque les bons
        # effets sont déjà dedans — et l'arrière n'était alors JAMAIS atteint. Un effet retenu
        # sur l'ANCIENNE structure ne pouvait donc pas sortir sur la nouvelle.
        # La règle d'O (31/10) est « en retour arrière d'abord puis en avant » : une fermeture
        # permet les deux appels sans écrire deux fois la même boucle.
        function _pas_arriere!(pas_courant::Int)
        # ── PAS ARRIÈRE ──────────────────────────────────────────────────────────────────
        # Chaque terme est réévalué CONTRE LE MODÈLE COURANT, et un retrait change le coût
        # des autres : on reboucle donc jusqu'à ce qu'aucun ne qualifie, au lieu d'une passe
        # unique qui lirait des coûts périmés.
        while length(courant) > 1
            sortant = nothing
            for (idx, t) in enumerate(courant)
                stage_deadline_expired() && break
                reste = courant[setdiff(1:length(courant), idx)]
                fit = try
                    n_ajustements += 1
                    _ajuster(_effets(reste))
                catch
                    continue
                end
                cout = fit.bic - bic_courant       # ce que le RETRAIT coûte en BIC
                push!(rows_cond, (effect="$(t.cov)->$(t.par)", covariate=t.cov,
                                  parameter=t.par, transform=t.kind, eta_corr=missing,
                                  beta=missing, se_beta=missing, rse_beta_pct=missing,
                                  delta_bic_vs_current=isfinite(cout) ? cout : missing,
                                  bic=fit.bic,
                                  decision=(isfinite(cout) && cout < dbic_out) ?
                                           "REMOVED_BACKWARD" : "KEPT_BACKWARD",
                                  prior_supported=(t.cov, t.par) in soutenues,
                                  note="pas $pas_courant, arrière : coût du RETRAIT, seuil δ_out " *
                                       "$dbic_out"))
                if isfinite(cout) && cout < dbic_out &&
                   (sortant === nothing || cout < sortant.cout)
                    sortant = (idx=idx, cout=cout, bic=fit.bic, t=t)
                end
            end
            sortant === nothing && break
            t = sortant.t
            println("[M3/conditionnel] pas $pas_courant : RETIRE $(t.cov)->$(t.par) · " *
                    "coût du retrait $(round(sortant.cout, digits=2)) < δ_out $dbic_out")
            flush(stdout)
            push!(journal, Dict{String,Any}("pas" => pas_courant, "sens" => "arriere",
                                            "effet" => "$(t.cov)->$(t.par)",
                                            "cout_retrait" => sortant.cout,
                                            "bic_apres" => sortant.bic))
            deleteat!(courant, sortant.idx)
            bic_courant = sortant.bic
            push!(restantes, (cov=t.cov, par=t.par, kind=t.kind, corr=t.corr, rank=t.rank))
        end
        end

        # ── EN RETOUR ARRIÈRE D'ABORD (règle d'O du 2026-10-31) ──────────────────────────────
        # Sur un ensemble AMORCÉ, un effet retenu sur l'ANCIENNE structure peut ne plus tenir sur
        # la nouvelle. Si on entrait directement dans la boucle avant, elle casserait sur
        # « critere » dès que plus rien n'atteint δ_in — le cas NORMAL, puisque les bons effets
        # sont déjà dedans — et l'arrière ne tournerait jamais. Le pas 0 nomme ce passage dans le
        # journal, pour qu'un retrait d'avant la première entrée se distingue des suivants.
        if !isempty(courant)
            _pas_arriere!(0)
        end
        while true
            pas += 1
            meilleure = nothing
            for cand in restantes
                if stage_deadline_expired()
                    push!(non_essayes, string(cand.cov, "->", cand.par))
                    motif_arret = "budget_etage"
                    continue
                end
                eff = _effets(vcat(courant, [cand]))
                fit = try
                    n_ajustements += 1
                    _ajuster(eff)
                catch err
                    push!(rows_cond, (effect="$(cand.cov)->$(cand.par)", covariate=cand.cov,
                                      parameter=cand.par, transform=cand.kind,
                                      eta_corr=isfinite(cand.corr) ? round(cand.corr, digits=3) :
                                               missing,
                                      beta=missing, se_beta=missing, rse_beta_pct=missing,
                                      delta_bic_vs_current=missing, bic=missing,
                                      decision="FIT_FAILED",
                                      prior_supported=(cand.cov, cand.par) in soutenues,
                                      note="pas $pas, avant : " * sprint(showerror, err)))
                    continue
                end
                k = length(eff)
                dbic = bic_courant - fit.bic
                beta = length(fit.betas) >= k ? fit.betas[k] : NaN
                rse = _m3_beta_rse(fit, k)
                hors_seuil, motif_hors = _m3_aucun_parametre_hors_seuil(fit)
                adm = isfinite(dbic) && dbic > dbic_threshold &&
                      (!isfinite(rse) || rse < rse_max) && hors_seuil
                push!(rows_cond, (effect="$(cand.cov)->$(cand.par)", covariate=cand.cov,
                                  parameter=cand.par, transform=cand.kind,
                                  eta_corr=isfinite(cand.corr) ? round(cand.corr, digits=3) :
                                           missing,
                                  beta=isfinite(beta) ? beta : missing,
                                  se_beta=(v -> isfinite(v) ? v : missing)(_m3_beta_se(fit, k)),
                                  rse_beta_pct=isfinite(rse) ? rse : missing,
                                  delta_bic_vs_current=isfinite(dbic) ? dbic : missing,
                                  bic=fit.bic,
                                  decision=adm ? "TRIED_FORWARD_ADMISSIBLE" : "TRIED_FORWARD_BELOW",
                                  prior_supported=(cand.cov, cand.par) in soutenues,
                                  note="pas $pas, avant, dans un modèle à $(length(courant)) " *
                                       "terme(s) · ΔBIC_entrée contre le modèle COURANT"))
                if adm && (meilleure === nothing || dbic > meilleure.dbic)
                    meilleure = (cand=cand, dbic=dbic, bic=fit.bic, beta=beta, rse=rse)
                end
            end
            if meilleure === nothing
                motif_arret = motif_arret == "budget_etage" ? "budget_etage" : "critere"
                break
            end
            c = meilleure.cand
            push!(courant, (cov=c.cov, par=c.par, kind=c.kind, corr=c.corr, rank=c.rank,
                            dbic=meilleure.dbic, beta=meilleure.beta, rse=meilleure.rse,
                            bic=meilleure.bic))
            bic_courant = meilleure.bic
            filter!(x -> !(x.cov == c.cov && x.par == c.par), restantes)
            push!(journal, Dict{String,Any}("pas" => pas, "sens" => "avant",
                                            "effet" => "$(c.cov)->$(c.par)",
                                            "dbic_entree" => meilleure.dbic,
                                            "bic_apres" => meilleure.bic,
                                            "n_termes" => length(courant)))
            println("[M3/conditionnel] pas $pas : ENTRE $(c.cov)->$(c.par) · " *
                    "ΔBIC_entrée $(round(meilleure.dbic, digits=2)) > δ_in $dbic_threshold · " *
                    "modèle à $(length(courant)) terme(s) · BIC $(round(meilleure.bic, digits=2))")
            flush(stdout)

            _pas_arriere!(pas)

            if max_select > 0 && length(courant) >= max_select
                motif_arret = "plafond_budget"
                break
            end
        end
        # Les β et RSE portés ici sont ceux du pas qui a fait ENTRER chaque terme, donc d'un
        # modèle qui n'avait pas encore les suivants. L'ajustement joint FINAL, commun aux deux
        # chemins, les réécrit juste après — c'est lui qui fait foi.
        selected_records = NamedTuple[
            (effect="$(t.cov)->$(t.par)", covariate=t.cov, parameter=t.par, transform=t.kind,
             eta_corr=t.corr, beta=t.beta, se_beta=NaN, rse_beta=t.rse, dbic=t.dbic, bic=t.bic,
             admissible=true, prior_supported=(t.cov, t.par) in soutenues) for t in courant]
        trace_sel["dbic_in"] = dbic_threshold
        trace_sel["dbic_out"] = dbic_out
        trace_sel["n_pas"] = pas
        trace_sel["n_ajustements"] = n_ajustements
        trace_sel["journal"] = journal
        trace_sel["motif_arret"] = motif_arret
        trace_sel["max_select_plafond_budget"] = max_select
        # ⚠️ UN ARRÊT PAR BUDGET N'EST PAS UN ARRÊT PAR LE CRITÈRE, et le §5 exige qu'il soit écrit
        # comme tel : sans cela, un modèle coupé au plafond se lit comme un modèle où plus rien
        # n'atteignait δ_in.
        if motif_arret == "plafond_budget"
            push!(s.warnings,
                  "M3 conditionnel : ARRÊT PAR PLAFOND DE BUDGET à $max_select terme(s), PAS par " *
                  "le critère. Des candidates pouvaient encore franchir δ_in = $dbic_threshold : " *
                  "le modèle retenu n'est pas celui où la sélection s'épuise.")
        elseif motif_arret == "budget_etage"
            push!(s.warnings,
                  "M3 conditionnel : ARRÊT PAR BUDGET D'ÉTAGE (temps), PAS par le critère.")
        end
        println("[M3/conditionnel] arrêt : $motif_arret · $(length(courant)) terme(s) retenu(s) " *
                "en $pas pas et $n_ajustements ajustement(s)")
        flush(stdout)
    elseif selection == "proposition"
        # ── M3 v2 : PROPOSER SANS SAEM, CONFIRMER PAR LE SAEM (O, 31/10) ─────────────────────────
        # Le pas avant de `conditional` paie un SAEM complet par candidate et par pas : sur F3, UN pas a
        # coûté 11 h 40. Ici la proposition vient des MODES du modèle courant, sans SAEM
        # (`proposer_covariables` ; rejeu a0b072f4, seconde lecture cdad5cbd), et le SAEM confirme :
        #   · le modèle JOINT des propositions est ajusté, erreurs-types comprises ;
        #   · retrait arrière, UN ajustement réduit par tour, le terme le plus faible au Wald d'abord.
        #     Seuils du conditionnel : une proposition de CETTE itération doit valoir > δ_in (elle entre),
        #     un terme d'une itération antérieure sort sous δ_out ; un β de RSE ≥ rse_max, ou un
        #     paramètre structurel au-dessus de son seuil, fait sortir le plus faible sans condition ;
        #   · on repropose depuis les modes du modèle obtenu, 3 itérations au plus, jusqu'à stabilité.
        # ⚠️ APPROXIMATION DÉCLARÉE : chaque tour ne teste que le terme le plus faible au Wald. Un terme
        # fort au Wald dont le coût BIC serait sous le seuil resterait. Elle coûte 1 ajustement par tour
        # au lieu de k. Un terme sans erreur-type finie est testé EN PREMIER (sa précision n'est pas
        # mesurable, ce qui n'est pas une évidence faible : c'est le coût BIC qui décide), et entre
        # plusieurs tels termes l'ordre est celui du modèle — déterministe, arbitraire, et déclaré.
        # ⚠️ CE QUI BORNE CETTE BRANCHE est l'échéance par CANDIDAT de L29, via `ajuster_candidat` :
        # `stage_deadline_expired()` ne tire que sous `PKDT_B_STAGE_BUDGET_S`, que la campagne ne pose pas
        # (relecture de B, 31/10 : F3 1711179_35 ne passe que `--fit-budget-s`).
        if !isempty(colonne_patient)
            Symbol(colonne_patient) in propertynames(df) ||
                error("M3 proposition : colonne patient « $colonne_patient » absente du jeu")
            if haskey(transformed, colonne_patient)
                delete!(transformed, colonne_patient)
                println("[M3/proposition] la colonne patient $colonne_patient n'est pas une covariable : retirée")
            end
        end
        groupes = isempty(colonne_patient) ? String.(kept_ids) :
                  [string(getproperty(r, Symbol(colonne_patient))) for r in rows]
        brutes = Dict(c => col_as_float(rows, c) for c in keys(transformed))
        _ajuster_se = eff -> first(ajuster_candidat(etage="M3",
                                       quoi=isempty(eff) ? "le modèle sans covariable (proposition)" :
                                            join(["$(e.covariate)->$(e.parameter)" for e in eff], "+")) do
            engine_fit(engine, s.structure, subjects, init; opts=opts, iiv_mask=mask,
                       compute_se=true, residual_error=current_err, covariate_effects=eff,
                       subject_covariates=_m3_covariate_map(kept_ids, transformed, eff),
                       source_dataset=s.dataset, source_dv_scale=s.dv_scale)
        end)
        _ligne(t, fit, i, cout, decision, note) = (effect="$(t.cov)->$(t.par)", covariate=t.cov,
            parameter=t.par, transform=t.kind, eta_corr=missing,
            beta=(fit !== nothing && i <= length(fit.betas) && isfinite(fit.betas[i])) ? fit.betas[i] : missing,
            se_beta=fit === nothing ? missing : (v -> isfinite(v) ? v : missing)(_m3_beta_se(fit, i)),
            rse_beta_pct=fit === nothing ? missing : (v -> isfinite(v) ? v : missing)(_m3_beta_rse(fit, i)),
            delta_bic_vs_current=isfinite(cout) ? cout : missing,
            bic=fit === nothing ? missing : fit.bic, decision=decision,
            prior_supported=(t.cov, t.par) in soutenues, note=note)
        # ── LE M3 RELANCÉ PART DE L'ENSEMBLE DÉJÀ RETENU (branche proposition) ─────────────
        # La MÊME traduction que la branche conditionnelle, par `_effets_a_reprendre` ; seule la
        # FORME des entrées change (celle-ci porte `iter`, pas `bic`). `iter = 0` marque un effet
        # ANTÉRIEUR à ce passage : le proposeur ne le repropose pas (son `filter!` écarte les
        # paires déjà dans `courant`), et les seuils de cette branche distinguent déjà « une
        # proposition de CETTE itération » d'« un terme d'une itération antérieure ».
        _repris, _perdus_depart = _effets_a_reprendre()
        # ⚠️ LA FORME DOIT ÊTRE CELLE QUE LA BOUCLE RECONSTRUIT, LES DIX CHAMPS. Ma première
        # version n'en portait que six — (cov, par, kind, corr, rank, iter) — et M3 a LEVÉ cent
        # lignes plus loin : « type NamedTuple has no field dbic », à `_ligne(t, …, t.dbic, …)`.
        # L'original ne pouvait pas le voir : son `courant` partait VIDE, donc la boucle
        # `for (i, t) in enumerate(courant)` ne s'exécutait pas quand rien n'était proposé.
        # L'amorçage expose donc une exigence de forme qui n'était jamais éprouvée.
        # `iter = 0` marque un effet ANTÉRIEUR à ce passage ; `bic` est rempli par l'ajustement
        # de départ juste en dessous.
        courant = NamedTuple[(cov=t.cov, par=t.par, kind=t.kind, corr=t.corr, rank=t.rank,
                              iter=0, beta=t.beta, rse=t.rse, dbic=t.dbic, bic=NaN)
                             for t in _repris]
        # ⚠️ ET `fit_courant` DOIT ÊTRE L'AJUSTEMENT DE L'ENSEMBLE REPRIS, pas `base_fit`. C'est
        # lui qui fournit les MODES dont le proposeur tire ses propositions : les prendre sur la
        # base NUE ferait proposer contre un modèle qui ne porte pas les effets déjà retenus,
        # donc reproposer ce qui y est déjà expliqué.
        fit_courant = base_fit
        _n_ajust_depart = 0
        if !isempty(courant)
            _n_ajust_depart += 1
            _f0 = try
                _ajuster_se(_effets(courant))
            catch err
                @warn "M3/proposition : l'ajustement de l'ensemble REPRIS a échoué" err
                nothing
            end
            if _f0 !== nothing && isfinite(_f0.bic)
                fit_courant = _f0
                for (i, t) in enumerate(courant)
                    courant[i] = (cov=t.cov, par=t.par, kind=t.kind, corr=t.corr, rank=t.rank,
                                  iter=t.iter, beta=t.beta, rse=t.rse, dbic=t.dbic, bic=_f0.bic)
                end
            else
                # On ne garde PAS un ensemble dont on ne sait pas lire l'ajustement : les modes
                # viendraient d'un autre modèle que celui qu'on prétend porter.
                for t in courant
                    _perdus_depart[string(t.cov, "->", t.par)] =
                        "l'ajustement de l'ensemble repris n'a pas abouti"
                end
                empty!(courant)
            end
        end
        # GARDE DE FORME, et elle aurait nommé la faute ci-dessus à l'endroit où elle se commet.
        # Les champs d'une entrée amorcée doivent être EXACTEMENT ceux que la boucle reconstruit :
        # sinon l'erreur sort cent lignes plus loin, sur un `t.dbic` qui ne dit pas d'où vient le
        # problème. Un ensemble vide passe (rien à vérifier).
        isempty(courant) || keys(first(courant)) ===
            (:cov, :par, :kind, :corr, :rank, :iter, :beta, :rse, :dbic, :bic) ||
            error("M3/proposition : la forme des effets REPRIS est $(keys(first(courant))), " *
                  "elle doit être celle que la boucle reconstruit : (:cov, :par, :kind, :corr, " *
                  ":rank, :iter, :beta, :rse, :dbic, :bic)")
        println("[M3/proposition] départ : $(length(courant)) effet(s) REPRIS" *
                (isempty(_perdus_depart) ? "" : " · $(length(_perdus_depart)) perdu(s) : " *
                 join(["$k ($v)" for (k, v) in _perdus_depart], " | ")))
        flush(stdout)
        trace_sel["effets_repris_au_depart"] = [string(t.cov, "->", t.par) for t in courant]
        trace_sel["effets_perdus_au_depart"] = _perdus_depart
        deja = Set{Tuple{String,String}}()
        journal = Dict{String,Any}[]
        n_ajustements = _n_ajust_depart
        motif_arret = "stable"
        n_iter = 0
        couts = Dict{Tuple{String,String},Float64}()
        for it in 1:3
            n_iter = it
            eta = fit_courant.eta_laplace
            # Comparé à l'ajustement LU, pas à l'état (relecture de B) : sur le chemin IOV le noyau rend
            # ses modes par OCCASION (n_occ lignes), et la proposition n'est pas définie dessus.
            if size(eta) != (length(kept_ids), length(fit_courant.param_names))
                motif_arret = "modes_absents"
                break
            end
            prop = proposer_covariables(Matrix{Float64}(eta), fit_courant.param_names,
                                        Vector{Bool}(fit_courant.iiv_mask), transformed, brutes, groupes)
            nouv = unique([(String(x["cov"]), String(x["par"])) for x in prop["propositions"]
                           if !x["doublon"] && haskey(transformed, x["cov"]) && x["par"] in params])
            filter!(p -> !(p in deja) && !any(t -> (t.cov, t.par) == p, courant), nouv)
            push!(journal, Dict{String,Any}("iteration" => it, "sens" => "proposition",
                                            "paires" => ["$c->$p" for (c, p) in nouv],
                                            "n_patients" => prop["n_patients"],
                                            "agregation" => prop["agregation"]))
            println("[M3/proposition] itération $it : $(length(nouv)) paire(s) proposée(s) sans SAEM — " *
                    join(["$c->$p" for (c, p) in nouv], ", "))
            flush(stdout)
            isempty(nouv) && break
            union!(deja, nouv)
            if stage_deadline_expired()
                append!(non_essayes, ["$c->$p" for (c, p) in nouv])
                motif_arret = "budget_etage"
                break
            end
            modele = vcat(courant, [(cov=c, par=p, kind=transformed[c].kind, corr=NaN, rank=0.0, iter=it)
                                    for (c, p) in nouv])
            n_ajustements += 1
            fit = _ajuster_se(_effets(modele))
            if fit === nothing
                motif_arret = "joint_non_abouti"
                break
            end
            while !isempty(modele)
                k = length(modele)
                rse = [_m3_beta_rse(fit, i) for i in 1:k]
                hors_ok, _ = _m3_aucun_parametre_hors_seuil(fit)
                i = argmax([isfinite(r) ? r : Inf for r in rse])       # le plus faible au Wald
                t = modele[i]
                force = (isfinite(rse[i]) && rse[i] >= rse_max) || !hors_ok
                if stage_deadline_expired()
                    motif_arret = "budget_etage"
                    break
                end
                reste = modele[setdiff(1:k, [i])]
                n_ajustements += 1
                fr = _ajuster_se(_effets(reste))
                if fr === nothing
                    motif_arret = "reduit_non_abouti"
                    break
                end
                cout = fr.bic - fit.bic                          # ce que le RETRAIT coûte en BIC
                entre = t.iter == it
                prefere = _m3_prefere_le_non_signale(fit, fr)
                sort_ = force || prefere || !isfinite(cout) || (entre ? cout <= dbic_threshold : cout < dbic_out)
                push!(rows_cond, _ligne(t, fit, i, cout, sort_ ? "REMOVED_BACKWARD" : "KEPT_BACKWARD",
                                        "itération $it, arrière, le plus faible au Wald · coût du retrait " *
                                        "contre " * (entre ? "δ_in $dbic_threshold (entrée)" : "δ_out $dbic_out") *
                                        (force ? " · retrait FORCÉ (RSE du β ou paramètre hors seuil)" : "") *
                                        (prefere ? " · retrait PRÉFÉRÉ (réduit non signalé, −2LL similaire)" : "")))
                push!(journal, Dict{String,Any}("iteration" => it, "sens" => "arriere",
                                                "effet" => "$(t.cov)->$(t.par)", "cout_retrait" => _jn(cout),
                                                "force" => force, "prefere" => prefere, "retire" => sort_))
                if !sort_
                    couts[(t.cov, t.par)] = cout
                    break
                end
                println("[M3/proposition] itération $it : RETIRE $(t.cov)->$(t.par) · coût $(round(cout, digits=2))" *
                        (force ? " (forcé)" : ""))
                flush(stdout)
                modele = reste
                fit = fr
            end
            courant = [(cov=t.cov, par=t.par, kind=t.kind, corr=t.corr, rank=t.rank, iter=t.iter,
                        beta=i <= length(fit.betas) ? fit.betas[i] : NaN, rse=_m3_beta_rse(fit, i),
                        dbic=get(couts, (t.cov, t.par), NaN), bic=fit.bic) for (i, t) in enumerate(modele)]
            fit_courant = fit
            motif_arret in ("budget_etage", "reduit_non_abouti") && break
        end
        n_iter == 3 && motif_arret == "stable" && !isempty(journal) &&
            journal[end]["sens"] != "proposition" && (motif_arret = "plafond_iterations")
        for (i, t) in enumerate(courant)
            push!(rows_cond, _ligne(t, fit_courant, i, t.dbic, "SELECTED_PROPOSITION",
                                    "retenu après $(n_iter) itération(s) de proposition et de retrait"))
        end
        selected_records = NamedTuple[
            (effect="$(t.cov)->$(t.par)", covariate=t.cov, parameter=t.par, transform=t.kind,
             eta_corr=t.corr, beta=t.beta, se_beta=NaN, rse_beta=t.rse, dbic=t.dbic, bic=t.bic,
             admissible=true, prior_supported=(t.cov, t.par) in soutenues) for t in courant]
        trace_sel["dbic_in"] = dbic_threshold
        trace_sel["dbic_out"] = dbic_out
        trace_sel["n_iterations"] = n_iter
        trace_sel["n_ajustements"] = n_ajustements
        trace_sel["journal"] = journal
        trace_sel["motif_arret"] = motif_arret
        trace_sel["colonne_patient"] = colonne_patient
        trace_sel["approximation"] = "retrait arrière : seul le terme le plus faible au Wald est testé par " *
                                     "tour ; un terme sans erreur-type finie est testé en premier, et entre " *
                                     "plusieurs tels termes l'ordre est celui du modèle"
        # ⚠️ DANS LE MANIFESTE, et pas seulement dans l'historique (relecture de B, 31/10) :
        # `verification["m3_selection"]` est un Dict NEUF, et `m10_export.jl` ne lit pas `history`. Sans
        # cette ligne, le motif d'arrêt, le journal et l'approximation n'atteignaient aucun artefact.
        # Modes absents dès la première itération (chemin IOV) : l'étage N'APPLIQUE RIEN et le dit,
        # plutôt que de publier un modèle à zéro covariable qui se lirait comme un résultat de criblage.
        if motif_arret == "modes_absents" && isempty(courant)
            set_stage_deadline!(0)
            _m3_consigner_passage_avorte!(s, "modes_absents";
                selection=String(selection), max_select=max_select, details=trace_sel)
            record!(s, "M3", "NON LISIBLE : la proposition n'a pas de modes par sujet (" *
                    "$(size(fit_courant.eta_laplace, 1)) lignes pour $(length(kept_ids)) sujets) — " *
                    "aucune covariable n'est criblée, le modèle de l'étape précédente est conservé",
                    "data"; details=trace_sel)
            isempty(s.outdir) || save_state(s)
            return s
        end
        motif_arret in ("budget_etage", "joint_non_abouti", "reduit_non_abouti", "modes_absents") &&
            push!(s.warnings, "M3 proposition : arrêt « $motif_arret », PAS par stabilité de la proposition.")
        println("[M3/proposition] arrêt : $motif_arret · $(length(courant)) terme(s) retenu(s) en " *
                "$n_iter itération(s) et $n_ajustements ajustement(s)")
        flush(stdout)
    else
        error_rows = NamedTuple[]
        trial_records = NamedTuple[]
        # Borne d'étage : armée ici, après l'ajustement de base, qui n'est jamais sacrifié.
        set_stage_deadline!(_stage_budget_seconds())
        non_essayes = String[]
        for cand in candidates
            if stage_deadline_expired()
                push!(non_essayes, string(cand.cov, "->", cand.par))
                continue
            end
            soutenue = (cand.cov, cand.par) in soutenues
            eff = [_m3_pose_reference!(CovariateEffect(covariate=cand.cov, parameter=cand.par,
                                                       shape=cand.kind,
                                                       source=soutenue ? "prior_guided" : "blind_screen",
                                                       prior_supported=soutenue), transformed)]
            covmap = _m3_covariate_map(kept_ids, transformed, eff)
            fit, _coupe_a, _motif_a, _err_a = ajuster_candidat(etage="M3",
                                        quoi="$(cand.cov)->$(cand.par)") do
                engine_fit(engine, s.structure, subjects, init; opts=opts, iiv_mask=mask,
                           compute_se=screen_compute_se, residual_error=current_err,
                           covariate_effects=eff, subject_covariates=covmap,
                           source_dataset=s.dataset, source_dv_scale=s.dv_scale)
            end
            # L29 — une COUPURE n'est pas un `FIT_FAILED` : la paire n'a pas perdu, elle n'a pas
            # été jugée. Deux décisions différentes, deux étiquettes.
            if fit === nothing
                push!(error_rows, (effect="$(cand.cov)->$(cand.par)", covariate=cand.cov,
                                   parameter=cand.par, transform=cand.kind,
                                   eta_corr=isfinite(cand.corr) ? round(cand.corr, digits=3) : missing,
                                   beta=missing, se_beta=missing, rse_beta_pct=missing,
                                   delta_bic_vs_current=missing, bic=missing,
                                   decision=_coupe_a ? "NOT_EVALUATED_WITHIN_BUDGET" : "FIT_FAILED",
                                   prior_supported=soutenue, note=_motif_a))
                continue
            end
            beta = isempty(fit.betas) ? NaN : fit.betas[1]
            se_beta = _m3_beta_se(fit, 1)
            rse_beta = _m3_beta_rse(fit, 1)
            dbic = base_ref.bic - fit.bic
            hors_seuil, motif_hors = _m3_aucun_parametre_hors_seuil(fit)
            admissible = isfinite(dbic) && dbic > dbic_threshold &&
                         (!isfinite(rse_beta) || rse_beta < rse_max) && hors_seuil
            isempty(motif_hors) || println("[M3] $(cand.cov)->$(cand.par) écarté — ligne 9 (c) : " *
                                           motif_hors)
            push!(trial_records, (effect="$(cand.cov)->$(cand.par)", covariate=cand.cov,
                                  parameter=cand.par, transform=cand.kind,
                                  eta_corr=cand.corr, beta=beta, se_beta=se_beta,
                                  rse_beta=rse_beta, dbic=dbic, bic=fit.bic,
                                  admissible=admissible, prior_supported=soutenue))
        end

        eligible = [r for r in trial_records if r.admissible]
        sort!(eligible, by=r -> r.dbic, rev=true)
        selected_records = max_select <= 0 ? NamedTuple[] : eligible[1:min(max_select, length(eligible))]
    end
    # ── LA TRACE DE SÉLECTION REMONTE AU MANIFESTE, POUR LES TROIS BRANCHES ─────────────────────
    # ⚠️ `s.verification["m3_selection"]` est construit AVANT la chaîne (un Dict NEUF, pas
    # `trace_sel`), et tout ce que les branches ajoutent ensuite — `motif_arret`, `journal`,
    # `approximation`, les comptes d'ajustements — n'y arrivait PAS. Ça ne passait que par
    # `record!(details=merge(trace_sel, …))`, donc dans `s.history`, et `m10_export.jl` ne
    # mentionne `history` AUCUNE FOIS : mesuré sur un manifeste réel, `m3_selection` portait six
    # clés et ni `motif_arret` ni `journal`. Le motif d'arrêt du conditionnel et l'approximation
    # déclarée de `proposition` étaient donc invisibles au lecteur du manifeste.
    # Le couloir MetaPK l'avait fermé pour sa seule branche (f7023581) ; le défaut était le MÊME
    # pour `conditional` et `atomic`. Un point unique après la chaîne les couvre tous les trois —
    # aucune branche ne sort avant ce point, vérifié.
    merge!(s.verification["m3_selection"], trace_sel)
    # ── CE QUE CHAQUE PASSAGE A UTILISÉ, et pas seulement le dernier (O, 2026-10-31) ────────────
    # `m3_selection` est MERGÉ, donc un rejeu écrase les valeurs du premier passage : l'état ne
    # pouvait pas dire sous quel plafond ni sous quel mode le premier avait tourné. Or c'est
    # exactement la question que le défaut 2 a posée — « le rejeu a-t-il tourné avec les mêmes
    # réglages ? » — et elle ne se lisait nulle part. Une LISTE, un élément par passage.
    push!(get!(s.verification, "m3_passages", Dict{String,Any}[]), Dict{String,Any}(
        "loop_pass" => s.loop_pass,
        "selection" => String(selection),
        "max_select" => max_select,
        "dbic_in" => dbic_threshold,
        "dbic_out" => dbic_out,
        "motif_arret" => get(trace_sel, "motif_arret", nothing),
        # ⚠️ `selected_records`, PAS `selected_keys` : celui-ci est défini DIX-NEUF lignes PLUS
        # BAS, et le lire ici serait un `UndefVarError` à l'EXÉCUTION que le parse ne voit pas.
        # Les deux portent le même compte ; c'est la portée qui diffère.
        "n_termes_retenus" => length(selected_records),
        "effets_repris_au_depart" => get(trace_sel, "effets_repris_au_depart", String[]),
        "effets_perdus_au_depart" => get(trace_sel, "effets_perdus_au_depart",
                                         Dict{String,String}()),
        "n_ajustements" => get(trace_sel, "n_ajustements", nothing),
    ))
    selected_keys = Set(r.effect for r in selected_records)
    rows_out = copy(error_rows)
    # ⚠️ LA TABLE DU CONDITIONNEL EST DÉJÀ ÉCRITE, et elle ne peut PAS passer par la boucle
    # ci-dessous : une même paire y est essayée à PLUSIEURS pas, dans des modèles différents, donc
    # `effect` n'y est pas une clé. La boucle atomique, elle, suppose un essai par paire.
    append!(rows_out, rows_cond)
    for rec in (selection in ("conditional", "proposition") ? NamedTuple[] : trial_records)
        keep = rec.effect in selected_keys
        push!(rows_out, (effect=rec.effect, covariate=rec.covariate,
                         parameter=rec.parameter, transform=rec.transform,
                         eta_corr=isfinite(rec.eta_corr) ? round(rec.eta_corr, digits=3) : missing,
                         beta=isfinite(rec.beta) ? rec.beta : missing,
                         se_beta=isfinite(rec.se_beta) ? rec.se_beta : missing,
                         rse_beta_pct=isfinite(rec.rse_beta) ? rec.rse_beta : missing,
                         delta_bic_vs_current=isfinite(rec.dbic) ? rec.dbic : missing,
                         bic=rec.bic,
                         decision=keep ? "SELECTED_SAEMUDE_ATOMIC" :
                                  (isfinite(rec.dbic) && rec.dbic > 0 ? "WEAK" : "NOT_SUPPORTED"),
                         # La table DIT quelles paires le prior a garanties. Sans cette colonne,
                         # « le prior a servi » n'est vérifiable que dans l'état, et une paire
                         # ajoutée puis rejetée par le BIC — le cas le plus instructif — disparaît.
                         prior_supported=rec.prior_supported,
                         note=rec.prior_supported ?
                              "paire soutenue par un prior du Pilier A : essai GARANTI, décision au BIC" : ""))
    end
    # Les candidats que le budget d'étage a empêché d'essayer sont ÉCRITS dans la table, avec une
    # décision qui ne se confond ni avec un rejet ni avec un échec : « pas testé » n'est pas
    # « non soutenu ». Et l'état en garde un avertissement, pour que le manifeste le porte.
    # ⚠️ DÉDOUBLONNAGE OBLIGATOIRE DEPUIS LE CHEMIN CONDITIONNEL. L'atomique fait UNE passe, donc
    # une candidate n'y tombe au plus qu'une fois. Le conditionnel repasse les candidates à CHAQUE
    # pas : si la borne d'étage expire alors qu'une entrée vient d'être faite, le pas suivant les
    # déclare toutes non essayées À NOUVEAU. Sans cette ligne, l'avertissement ci-dessous annonce
    # PLUS de candidates non essayées qu'il n'en existe, et la table porte des lignes en double.
    unique!(non_essayes)
    for nom in non_essayes
        cov, par = split(nom, "->")
        push!(rows_out, (effect=nom, covariate=String(cov), parameter=String(par),
                         transform=missing, eta_corr=missing, beta=missing, se_beta=missing,
                         rse_beta_pct=missing, delta_bic_vs_current=missing, bic=missing,
                         decision="NOT_TESTED_STAGE_BUDGET",
                         prior_supported=(String(cov), String(par)) in soutenues,
                         note="budget d'étage M3 épuisé avant cet essai"))
    end
    isempty(non_essayes) || push!(s.warnings,
        "M3 : BUDGET D'ÉTAGE ÉPUISÉ — $(length(non_essayes)) candidat(s) non essayé(s) sur " *
        "$(length(candidates)) ($(join(non_essayes, ", "))). Les covariables retenues sont les " *
        "meilleures parmi celles ESSAYÉES, pas parmi toutes les candidates.")
    set_stage_deadline!(0)
    CSV.write(joinpath(s.outdir, "M3_covariates.csv"), DataFrame(rows_out))

    if isempty(selected_records)
        # AUCUNE COVARIABLE RETENUE — et l'étage publiait ici `base_fit`, ajusté `compute_se=false`
        # parce qu'il sert de référence à des dizaines de candidats. L'état sortait donc SANS
        # incertitude (mesuré le 2026-10-26 : `covariance_status = not_computed` et neuf champs nuls
        # sur theophylline.csv), et la règle d'admissibilité ne pouvait que le lire comme illisible.
        # `ajustement_lisible` réajuste le MÊME modèle au MÊME init avec les erreurs-types, et garde
        # `base_fit` si le θ n'est pas identique au bit. Voir `admissibilite.jl`.
        _m3_poser_modele_de_base!(s, subjects, m, base_fit, init, mask, current_err;
                                  opts=opts, engine=engine, compute_se=compute_se)
        record!(s, "M3", "aucune covariable retenue", "bic";
                details=merge(Dict{String,Any}("n_candidates_tested" => length(rows_out),
                                               "dbic_threshold" => dbic_threshold,
                                               "rse_max" => rse_max), trace_sel))
        save_state(s)
        return s
    end

    selected_effects = CovariateEffect[]
    for row in selected_records
        push!(selected_effects, CovariateEffect(
            covariate=String(row.covariate), parameter=String(row.parameter),
            beta=isfinite(row.beta) ? Float64(row.beta) : NaN,
            rse_pct=isfinite(row.rse_beta) ? Float64(row.rse_beta) : NaN,
            shape=String(row.transform),
            delta_bic=isfinite(row.dbic) ? Float64(row.dbic) : NaN,
            source=row.prior_supported ? "prior_guided" : "blind_screen",
            prior_supported=row.prior_supported))
        _m3_pose_reference!(selected_effects[end], transformed)
    end
    covmap = _m3_covariate_map(kept_ids, transformed, selected_effects)
    # ── L29 : L'AJUSTEMENT FINAL COUPÉ ⇒ L'ÉTAGE N'APPLIQUE RIEN (règle d'O) ──────────────────
    # Sans cette garde, `final_fit.betas` lèverait sur `nothing` — un plantage là où la règle
    # demande une déclaration. Les covariables sélectionnées ne sont PAS appliquées : elles ont été
    # criblées, mais le modèle qui les porte n'a pas pu être ajusté dans le budget, et un β sans son
    # ajustement n'est pas un résultat.
    final_fit, _coupe_f3, _motif_f3, _ = ajuster_candidat(etage="M3",
                                                          quoi="l'ajustement final des covariables") do
        engine_fit(engine, s.structure, subjects, init; opts=opts, iiv_mask=mask,
                   compute_se=compute_se, residual_error=current_err,
                   covariate_effects=selected_effects, subject_covariates=covmap,
                   source_dataset=s.dataset, source_dv_scale=s.dv_scale)
    end
    if final_fit === nothing
        record!(s, "M3", (_coupe_f3 ? "NON LISIBLE (budget) : " : "") *
                "l'ajustement final des covariables n'a pas abouti — aucune covariable n'est " *
                "appliquée, le modèle de l'étape précédente est conservé",
                _coupe_f3 ? "budget" : "data";
                details=Dict{String,Any}("motif" => _motif_f3,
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
    for i in eachindex(selected_effects)
        i <= length(final_fit.betas) && (selected_effects[i].beta = final_fit.betas[i])
        rse = _m3_beta_rse(final_fit, i)
        isfinite(rse) && (selected_effects[i].rse_pct = rse)
    end

    # ── LIGNE 8 DU GEL, PIÈCE 2/3 : UN MODÈLE FINAL N'EST JAMAIS PIRE QUE SON DÉPART ────────────
    # Le repère est le MEILLEUR départ disponible — le modèle reçu de M2 et la référence (c1) — et
    # non l'un des deux au choix : prendre le pire des deux rendrait la garde contournable par un
    # intermédiaire médiocre.
    # ⚠️ CE N'EST PAS UN DOUBLON DU SEUIL DE SÉLECTION. Chaque effet a passé son ΔBIC contre
    # `base_ref`, un par un ou pas à pas ; le modèle JOINT final est une optimisation
    # SUPPLÉMENTAIRE, qui peut atterrir plus mal que chacun de ses pas — la surface est multimodale
    # (mesuré : réajuster la même base sur 8 graines donne un BIC de 324,12 à 349,76). C'est
    # exactement ce qui s'est produit sur théophylline, et le résultat a été PUBLIÉ.
    repere_depart = min(isfinite(bic_entree) ? bic_entree : Inf,
                        isfinite(base_ref.bic) ? base_ref.bic : Inf)
    if isfinite(final_fit.bic) && isfinite(repere_depart) && final_fit.bic > repere_depart
        noms = join(["$(e.covariate)->$(e.parameter)" for e in selected_effects], ", ")
        motif = "le modèle de covariables ajusté ENSEMBLE ($noms) rend un BIC de " *
                "$(round(final_fit.bic, digits=2)), PIRE que son modèle de départ " *
                "($(round(repere_depart, digits=2)) — reçu de M2 : " *
                "$(round(bic_entree, digits=2)) · référence (c1) : " *
                "$(round(base_ref.bic, digits=2))). Les effets passaient chacun leur seuil ; " *
                "l'ajustement JOINT, non. Le modèle de base est retenu."
        println("[M3] ⛔ LIGNE 8 : $motif")
        push!(s.warnings, "M3/ligne 8 : $motif")
        retenu = _m3_poser_modele_de_base!(s, subjects, m, base_fit, init, mask, current_err;
                                           opts=opts, engine=engine, compute_se=compute_se)
        s.verification["m3_ligne8"] = Dict{String,Any}(
            "declenchee" => true,
            "bic_modele_joint_rejete" => _jn(final_fit.bic),
            "bic_entree_m2" => _jn(bic_entree),
            "bic_reference_c1" => _jn(base_ref.bic),
            "bic_retenu" => _jn(retenu.bic),
            "effets_abandonnes" => [Dict("covariate" => e.covariate, "parameter" => e.parameter,
                                         "beta" => _jn(e.beta), "delta_bic" => _jn(e.delta_bic))
                                    for e in selected_effects])
        record!(s, "M3", "covariables ABANDONNÉES — ligne 8 : modèle joint pire que le départ",
                "bic"; details=merge(trace_sel, s.verification["m3_ligne8"]))
        save_state(s)
        return s
    end
    s.verification["m3_ligne8"] = Dict{String,Any}(
        "declenchee" => false,
        "bic_modele_joint" => _jn(final_fit.bic),
        "bic_entree_m2" => _jn(bic_entree),
        "bic_reference_c1" => _jn(base_ref.bic),
        "marge" => _jn(repere_depart - final_fit.bic))

    s.covariates = selected_effects
    s.theta = copy(final_fit.theta)
    s.omega = copy(final_fit.omega)
    s.iiv_mask = copy(final_fit.iiv_mask)
    s.iov = any(final_fit.iov_mask)
    s.omega_k = copy(final_fit.omega_k)
    s.rse_pct = final_fit.rse === missing ? Float64[] : copy(final_fit.rse)
    s.sigma_add = final_fit.sigma_add
    s.sigma_prop = final_fit.sigma_prop
    s.bic = final_fit.bic
    s.ofv = final_fit.ofv
    s.converged = final_fit.converged
    appliquer_diagnostics!(s, fit_feature_row_engine(subjects, m, final_fit, empty_covmodel_g(length(subjects))), final_fit)

    record!(s, "M3", "covariables retenues : " *
            join(["$(e.covariate)->$(e.parameter)" for e in selected_effects], ", "),
            "bic"; delta_bic=minimum(e.delta_bic for e in selected_effects),
            details=merge(trace_sel, Dict{String,Any}(
                "engine" => "saemude",
                "n_candidates_tested" => length(rows_out),
                "selected_effects" => [Dict("covariate" => e.covariate,
                                            "parameter" => e.parameter,
                                            "beta" => _jn(e.beta),
                                            "rse_pct" => _jn(e.rse_pct),
                                            "delta_bic" => _jn(e.delta_bic),
                                            "shape" => e.shape)
                                       for e in selected_effects])))
    save_state(s)
    return s
end
