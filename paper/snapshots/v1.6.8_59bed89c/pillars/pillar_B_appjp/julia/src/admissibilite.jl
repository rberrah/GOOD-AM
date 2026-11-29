# ─────────────────────────────────────────────────────────────────────────────
# admissibilite.jl — LA RÈGLE D'ADMISSIBILITÉ D'UN MODÈLE AJUSTÉ (propriétaire, 2026-10-26).
#
# CE QU'ELLE EST. Un BIC ne dit rien si les erreurs-types qui l'accompagnent n'en sont pas. La règle
# décide d'abord si un ajustement est LISIBLE, et le BIC n'arbitre QU'ENTRE LES ADMISSIBLES. Si
# aucun ne l'est, on garde quand même et on l'ÉTIQUETTE : refuser tout n'est pas un résultat.
#
# ⚠️ ELLE SE LIT SUR LA LIGNE DE TRAITS, PAS SUR L'OBJET D'AJUSTEMENT. C'est la condition pour
# qu'elle s'évalue HORS LIGNE sur les lignes déjà produites (le corpus en porte 562 colonnes) avant
# d'être branchée sur une décision. Une règle qu'on ne peut rejouer sur l'existant ne se mesure pas.
#
# LES QUATRE CRITÈRES, ET CE QUE CHACUN A COÛTÉ EN LECTURE DU CODE :
#
#  (i) `covariance_status == "ok"`. Le vocabulaire RÉEL est {ok, ridged, singular_fim,
#      no_subject_contributed, not_computed, skipped_time_budget} — lu dans `_population_covariance`
#      (SaemUDE.jl:8955-8990). `ridged` n'est PAS `ok` : le ridge de Tikhonov ne se pose que si la
#      FIM est réellement mal conditionnée, et c'est le mécanisme qu'il a REMPLACÉ (plafonnement des
#      valeurs propres) qui produisait des RSE identiques à 12 décimales sur tobramycine.
#      ⚠️ MESURE DE PASSAGE : `covariance_status` ne vaut JAMAIS "projected_spd" depuis ce
#      remplacement, donc le trait publié `covariance_projected_spd` vaut TOUJOURS 0, et
#      `covariance_failed` vaut 1 sur un `ridged`. Signalé, pas utilisé ici.
#
#  (ii) LES STATUTS D'INFÉRENCE, et ils ne sont PAS symétriques entre σ et ω :
#       • σ : `_sigma_inference` rend "projected_spd" quand une valeur propre est AU PLANCHER, et
#         "approx_hessian" sinon (SaemUDE.jl:6024). Sous "projected_spd", la covariance log est
#         isotrope et chaque RSE vaut exactement 100·se_log : `rse_sigma_add` et `rse_sigma_prop`
#         sortent IDENTIQUES (131,63 % sur théophylline, job 1701182). Lire cette RSE comme une
#         mesure est l'erreur que ce critère interdit. Seul "approx_hessian" rend σ lisible.
#       • ω : `_omega_inference` ne rend QUE {not_computed, insufficient_subjects,
#         approx_wishart_ebe} (SaemUDE.jl:5859-5884). "approx_wishart_ebe" est son UNIQUE valeur de
#         succès. ⚠️ UN CRITÈRE QUI REFUSERAIT UN STATUT « APPROCHÉ » SUR ω REFUSERAIT DONC TOUT
#         AJUSTEMENT QUE CE MOTEUR PEUT PRODUIRE. Le propriétaire l'a posé ainsi : sur ω le statut
#         est PUBLIÉ, il ne refuse pas — il rend seulement la RSE de ω lisible ou non.
#
#  (iii) CONDITIONNEMENT ≤ 1 000 SUR LA CORRÉLATION des estimations, pas sur la FIM brute. La FIM
#        est bâtie sur l'échelle LOG pour les paramètres structuraux mais PAS pour les β : son
#        conditionnement confond une colinéarité avec un changement d'unité du β (29,45 → 1 306,49
#        sur théophylline entre « sans covariable » et `WT -> ka`, sans pouvoir trancher). Le
#        conditionnement de la corrélation est invariant par re-paramétrage d'échelle
#        (`_cond_correlation`, témoin `conditionnement_correlation.jl`). La FIM brute reste publiée
#        à côté, et l'écart entre les deux se lit.
#
#  (iv) RSE : effets fixes ≤ 30 %, ω et erreur résiduelle ≤ 50 %. `fixed_rse_max_pct` porte bien
#       `vcat(rse_theta, rse_beta)` — les β EN SONT (SaemUDE.jl:6979).
#       ⚠️ PIÈGE DE CLÉ, MESURÉ : `omega_cv_max_pct` n'est PAS une RSE, c'est le CV du effet
#       aléatoire lui-même. Sur la ligne lue le 2026-10-26, cv = 53,49 % et rse = 21,57 % : lire la
#       mauvaise clé aurait refusé ce modèle sur un nombre qui ne mesure pas l'incertitude.
#       La clé est `omega_rse_max_pct`.
#
#  (v) ET LE COMPTE D'OBSERVATIONS À VRAISEMBLANCE INDÉFINIE. Sous erreur proportionnelle, une
#      prédiction nulle face à une observation non nulle rend la vraisemblance indéfinie et le noyau
#      rendait un OFV fini de 6,3e11. Ordre arrêté avec le propriétaire : un compte NON NUL rend le
#      modèle inadmissible SANS QUE SON BIC SOIT LU — on ne compare pas des vraisemblances dont
#      l'une n'est pas définie, et on ne retire JAMAIS une observation pour rendre un modèle
#      admissible.
#
# UNE CLÉ ABSENTE OU NaN NE PASSE PAS. Elle ne se distingue pas d'un critère tenu si on la laisse
# filer, et un noyau antérieur ne publie pas ces champs : le motif dit `_illisible`, jamais
# « dépassé ». Les deux ne se confondent pas dans le verdict.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

# ── LA ZONE INDÉCIDABLE DU BIC, DÉJÀ DÉCLARÉE — PAS UN NOUVEAU RÉGLAGE ─────────────────────────
# 2σ de l'étendue du BIC entre graines, mesurée le 2026-10-12 sur F1 (job 1476984). À l'intérieur,
# deux BIC ne se distinguent pas du bruit de graine : c'est là, et SEULEMENT là, que l'admissibilité
# DÉPARTAGE (décision du propriétaire, 2026-10-27, après la mesure sur KB v8). Au-delà, le BIC
# décide seul.
const FENETRE_INDECIDABLE_BIC  = 4.194
const SEUIL_COND_CORRELATION   = 1000.0
const SEUIL_RSE_EFFETS_FIXES   = 30.0
const SEUIL_RSE_OMEGA_ERREUR   = 50.0

"""Le verdict d'admissibilité d'un ajustement.

`motifs` est VIDE si et seulement si `admissible`. `lu` porte chaque valeur effectivement lue sur la
ligne, pour qu'un verdict se relise sans rejouer l'ajustement — et pour qu'une clé absente se voie.

⚠️ `motifs_taille` EST SÉPARÉ DE `motifs_qualite`, ET CE N'EST PAS UNE COQUETTERIE (décision du
propriétaire, 2026-10-27, après la mesure de la RSE des ω). Quatre critères portent sur la QUALITÉ
de l'ajustement ; le cinquième, la RSE des ω, est une CONDITION DE TAILLE D'ÉTUDE, parce que sur une
Ω diagonale il vaut `100·√(2/(n−1))` — une fonction du seul nombre de sujets, équivalente à
« n ≥ 9 ». Un repli motivé par la taille de la cohorte ne doit JAMAIS se lire « ce modèle est
mauvais » : ce sont deux informations différentes, pour deux lecteurs différents, et les mélanger
dans une seule liste de motifs était la façon la plus simple de les confondre.
`motifs` reste l'UNION des deux, pour tous les lecteurs déjà écrits."""
struct VerdictAdmissibilite
    admissible::Bool
    motifs::Vector{String}
    lu::Dict{String,Any}
    motifs_qualite::Vector{String}
    motifs_taille::Vector{String}
end

# Constructeur rétro-compatible : un appelant qui ne connaît pas la séparation obtient tout en
# qualité, ce qui est le cas de tous les verdicts construits à la main dans les témoins.
VerdictAdmissibilite(ok::Bool, motifs::Vector{String}, lu::Dict{String,Any}) =
    VerdictAdmissibilite(ok, motifs, lu, copy(motifs), String[])

"""LE SEUL critère qui FILTRE l'arbitrage structurel : la covariance des effets fixes.

POURQUOI UN SEUL, ET CELUI-LÀ. Évalué sur KB v8 (480 groupes, 2026-10-27), le filtre COMPLET fait
passer la récupération exacte de 0,3833 à 0,3167 — 48 paires discordantes dont 8 seulement gagnées,
p = 3,3e-06, puissance 0,93. Décomposé : la RSE des effets fixes seule coûte 5,2 points
(p = 1,1e-04), et la covariance utilisable seule en rend +0,2 (3 paires, p = 1,0). Le mécanisme est
nommé : un modèle peut être VRAI et mal estimé sur un jeu, et l'admissibilité ne distingue pas « ce
modèle est faux » de « ce jeu n'identifie pas ce modèle ».

Les quatre autres critères restent une ÉTIQUETTE publiée et un DÉPARTAGE dans la fenêtre
indécidable — mesuré NON DÉGRADANT (0,3875 contre 0,3833, 3 gains contre 1 perte), et publié comme
tel, jamais comme un gain : à 4 paires discordantes la puissance est nulle."""
function verdict_filtre(ligne::AbstractDict)
    motifs = String[]
    lu = Dict{String,Any}()
    _adm_statut!(motifs, lu, ligne, "covariance_status", ("ok",), "covariance")
    return VerdictAdmissibilite(isempty(motifs), motifs, lu, copy(motifs), String[])
end

_adm_nombre(l::AbstractDict, c::AbstractString) = begin
    v = get(l, c, nothing)
    (v === nothing || v === missing) && return nothing
    v isa Real ? Float64(v) : (x = tryparse(Float64, string(v)); x)
end
_adm_texte(l::AbstractDict, c::AbstractString) = begin
    v = get(l, c, nothing)
    (v === nothing || v === missing) ? nothing : string(v)
end

"""Un critère de SEUIL : absent ou NaN rend un motif `_illisible`, jamais un passage silencieux."""
function _adm_plafond!(motifs, lu, l, cle, plafond, etiquette)
    v = _adm_nombre(l, cle)
    lu[cle] = v === nothing ? "absente" : v
    if v === nothing
        push!(motifs, "$(cle)_illisible : absente de la ligne")
    elseif !isfinite(v)
        push!(motifs, "$(cle)_illisible : $(v)")
    elseif v > plafond
        push!(motifs, "$(etiquette) = $(round(v, digits=2)) > $(plafond)")
    end
    return nothing
end

"""Un critère de STATUT : la ou les valeurs attendues sont nommées dans le motif."""
function _adm_statut!(motifs, lu, l, cle, attendues, etiquette)
    v = _adm_texte(l, cle)
    lu[cle] = v === nothing ? "absente" : v
    if v === nothing
        push!(motifs, "$(cle)_illisible : absente de la ligne")
    elseif !(v in attendues)
        push!(motifs, "$(etiquette) : $(cle) = $(v), attendu $(join(attendues, " ou "))")
    end
    return nothing
end

"""L'admissibilité d'un ajustement, lue sur sa ligne de traits.

Les cinq critères du propriétaire (2026-10-26), chacun nommant son nombre dans le motif. Voir
l'en-tête du fichier pour ce que chacun a coûté en lecture du code."""
function admissibilite(ligne::AbstractDict;
                       plafond_rse_effets_fixes::Float64=SEUIL_RSE_EFFETS_FIXES)
    motifs = String[]
    lu = Dict{String,Any}()

    # (i) la covariance des effets fixes
    _adm_statut!(motifs, lu, ligne, "covariance_status", ("ok",), "covariance")

    # (ii) les statuts d'inférence — asymétriques entre σ et ω, voir l'en-tête
    _adm_statut!(motifs, lu, ligne, "sigma_inference_status", ("approx_hessian",),
                 "erreur_residuelle_non_estimable")
    _adm_statut!(motifs, lu, ligne, "omega_inference_status", ("approx_wishart_ebe",),
                 "omega_non_estimable")

    # (iii) le conditionnement, SUR LA CORRÉLATION
    _adm_plafond!(motifs, lu, ligne, "correlation_condition_number", SEUIL_COND_CORRELATION,
                  "conditionnement_correlation")
    # la FIM brute n'est PAS un critère : elle est LUE et publiée, pour que l'écart se voie
    lu["fim_condition_number"] = let v = _adm_nombre(ligne, "fim_condition_number")
        v === nothing ? "absente" : v
    end

    # (iv) les RSE
    # Le plafond est un ARGUMENT depuis le 08/11 : M7 juge une bascule au plafond de M3 (50 %, signalé
    # au-dessus de 30 %, V17-2) ; M2 et M5 gardent le défaut. Le motif nomme le plafond appliqué.
    _adm_plafond!(motifs, lu, ligne, "fixed_rse_max_pct", plafond_rse_effets_fixes, "rse_effets_fixes")
    # LA CONDITION DE TAILLE D'ÉTUDE, dans sa propre liste et avec son propre mot.
    motifs_taille = String[]
    _adm_plafond!(motifs_taille, lu, ligne, "omega_rse_max_pct", SEUIL_RSE_OMEGA_ERREUR,
                  "TAILLE D'ÉTUDE INSUFFISANTE (ce n'est PAS un défaut du modèle) · rse_omega")
    # ⚠️ LA NATURE DU CRITÈRE ω, DÉCLARÉE ICI ET NON LAISSÉE À LIRE (mesuré le 2026-10-27, témoin
    # `engines/saem_ude_julia/test/rse_omega_fonction_du_compte.jl`, 89 assertions).
    # `_omega_inference` pose `se = √(2·Ω²/(n−1))` puis `rse = 100·se/|Ω|` : **Ω s'annule
    # exactement**, et la RSE vaut `100·√(2/(n−1))` — une fonction du NOMBRE DE SUJETS et de rien
    # d'autre. Sur une Ω diagonale, le cas de la chaîne, ce critère équivaut donc à « n ≥ 9 sujets »
    # (pivot au bit : 50,000000 % à n = 9). Il ne peut PAS distinguer deux modèles d'un même jeu.
    # Vérifié sur SIX comptes de sujets (12, 24, 32, 36, 60, 97) dans des manifestes de campagnes
    # antérieures, écart relatif maximal 1,9e-16. Le garder est une décision du propriétaire ; le
    # LIRE comme un critère de qualité d'ajustement serait une faute, et compter cinq critères
    # quand quatre portent sur le modèle en serait une autre. D'où cette ligne, qui voyage avec le
    # verdict.
    lu["omega_rse_nature"] = let n = _adm_nombre(ligne, "n_subjects")
        n === nothing || !isfinite(n) || n <= 1 ?
            "n_subjects absent ou inexploitable — nature du critère non calculable" :
            "sur une Ω diagonale, 100·√(2/(n−1)) = " *
            string(round(100 * sqrt(2 / (n - 1)); digits=4)) * " % pour n = " *
            string(Int(round(n))) * " sujets : ce critère reflète la TAILLE DE L'ÉTUDE, pas " *
            "l'ajustement (équivalent exact : n ≥ 9). Les termes HORS DIAGONALE d'une Ω pleine, " *
            "eux, portent de l'information."
    end
    _adm_plafond!(motifs, lu, ligne, "sigma_rse_max_pct", SEUIL_RSE_OMEGA_ERREUR, "rse_erreur")

    # (v) le compte d'observations à vraisemblance indéfinie — AVANT tout BIC
    _adm_plafond!(motifs, lu, ligne, "residual_error_undefined_at_zero_prediction", 0.0,
                  "observations_a_vraisemblance_indefinie")

    # `motifs` est l'UNION, dans cet ordre : la qualité d'abord, la taille ensuite, pour qu'un
    # lecteur qui tronque voie d'abord ce qui concerne le modèle.
    tous = vcat(motifs, motifs_taille)
    return VerdictAdmissibilite(isempty(tous), tous, lu, motifs, motifs_taille)
end

"""Vrai si un critère n'a pas pu être LU — à distinguer d'un critère lu et dépassé."""
a_un_critere_illisible(v::VerdictAdmissibilite) = any(m -> occursin("_illisible", m), v.motifs)

"""Vrai si la ligne porte un compte NON NUL d'observations à vraisemblance indéfinie.

⚠️ `nothing` SI LE COMPTE EST ILLISIBLE, ET PAS `true`. « On ne sait pas » n'est pas « il y en a » :
un noyau antérieur ne publie pas ce champ, et une ligne ancienne ne doit pas être exclue d'une
comparaison pour un fait qu'elle ne porte pas. Elle est déjà pénalisée comme `_illisible`."""
function vraisemblance_indefinie(ligne::AbstractDict)
    v = _adm_nombre(ligne, "residual_error_undefined_at_zero_prediction")
    (v === nothing || !isfinite(v)) && return nothing
    return v > 0.0
end

"""Le BIC arbitre ENTRE LES ADMISSIBLES ; si aucun ne l'est, un repli ÉTIQUETÉ est retenu.

⚠️ « LE MOINS MAUVAIS » N'EST PAS UN COMPTE DE MOTIFS. Un modèle qui manque un seul critère de peu
n'est pas comparable à un modèle qui en manque trois : ces motifs ne sont pas commensurables, et les
ranger inventerait un critère que personne n'a posé.

MAIS UNE DISTINCTION N'EST PAS UN RANGEMENT, et celle-là a été MESURÉE. Appliquée aux onze points de
reprise d'une chaîne réelle sur théophylline (job 1701351, 2026-10-26), la règle refuse 11/11 : neuf
étages sur les DEUX critères de σ, et M3 et M6 sur SEPT critères — parce que ces deux étages ne
calculent pas d'erreurs-types du tout. Le repli « meilleur BIC parmi tous » retenait alors M6
(BIC 327,05), c'est-à-dire l'étage le MOINS MESURÉ de la chaîne : un modèle dont on ne sait rien
battait un modèle dont on sait précisément ce qui cloche. Le repli préfère donc d'abord les lignes
dont tous les critères sont LISIBLES — un échec mesuré, pas une absence de mesure — et le BIC
arbitre à l'intérieur de ce groupe.

Rend `(indice, statut, verdicts)` où `statut` ∈ {`admissible`, `retenu_par_defaut`, `aucun`}."""
function arbitre_par_bic(lignes::AbstractVector)
    verdicts = [admissibilite(l) for l in lignes]
    isempty(lignes) && return (0, "aucun", verdicts)
    # ⚠️ DEUX ORTHOGRAPHES, ET LA LIGNE RÉELLE PORTE LES DEUX : `fit_feature_row_*` écrit `"BIC"`
    # (fit_diagnostics.jl:243) et le même nombre sous `"bic"` ailleurs dans la ligne — vérifié sur
    # le point de reprise M5 d'une chaîne complète, 327.6949632544209 aux deux clés. Ne lire que
    # `"BIC"` marchait sur la chaîne et rendait `Inf` sur toute ligne qui ne porte que l'autre, donc
    # `(0, "aucun")` et un `error()` dont le message accusait la vraisemblance indéfinie — la
    # mauvaise cause. On lit les deux, en nommant la priorité.
    bic = [let v = something(_adm_nombre(l, "BIC"), _adm_nombre(l, "bic"), Inf)
               isfinite(v) ? v : Inf
           end for l in lignes]
    # ⚠️ EXCLUES DE TOUTE COMPARAISON DE BIC, Y COMPRIS DU REPLI. Un BIC se lit sur une
    # vraisemblance ; là où elle est indéfinie, ce n'en est pas un. La règle du propriétaire dit
    # « inadmissible SANS que son BIC soit lu » — donc ces lignes ne rentrent dans AUCUN des trois
    # tours, pas même le dernier, qui est lui aussi un argmin sur le BIC. Si plus rien ne reste,
    # on le DIT au lieu de retenir un nombre qui n'en est pas un.
    comparables = [i for i in eachindex(lignes) if vraisemblance_indefinie(lignes[i]) !== true]
    isempty(comparables) && return (0, "aucun_a_vraisemblance_definie", verdicts)
    choisir(indices, statut) = begin
        indices = [i for i in indices if i in comparables]
        isempty(indices) && return nothing
        i = indices[argmin(bic[indices])]
        bic[i] === Inf ? nothing : (i, statut, verdicts)
    end
    for (indices, statut) in ((findall(v -> v.admissible, verdicts), "admissible"),
                              (findall(v -> !v.admissible && !a_un_critere_illisible(v), verdicts),
                               "retenu_par_defaut"),
                              (collect(eachindex(lignes)), "retenu_par_defaut"))
        r = choisir(indices, statut)
        r === nothing || return r
    end
    # Plus rien n'est comparable ALORS QUE la vraisemblance d'au moins une ligne est définie : c'est
    # qu'aucune ne porte de BIC lisible. Une cause nommée, et pas le « aucun » qui se confondait
    # avec le cas de la vraisemblance indéfinie.
    return (0, "aucun_bic_lisible", verdicts)
end

# ─────────────────────────────────────────────────────────────────────────────
"""
    ajustement_lisible(s, etage, base_fit, refit) -> fit

CE QUE CELA CORRIGE. Un étage de criblage qui ne retient RIEN publiait la ligne de son ajustement
de RÉFÉRENCE, et cet ajustement est lancé `compute_se=false` parce qu'il sert de point de
comparaison à des dizaines de candidats. L'état sortait donc de l'étage sans AUCUNE incertitude, et
la règle d'admissibilité ne pouvait que le déclarer illisible — non parce que l'ajustement est
mauvais, mais parce que personne n'avait demandé les erreurs-types.

MESURÉ le 2026-10-26 sur `monolix_bench/theophylline.csv` (job 1701424, chaîne complète, rc 0) :
M3 et M6 publient `covariance_status = not_computed` et NEUF champs nuls — ceux-là mêmes que la
règle lit — pendant que M0, M1, M2, M4, M5 et M7→M10 publient `ok` avec un conditionnement de
corrélation de 1,24 à 1,29. Les clés ÉTAIENT là : ce n'est pas un transport manquant, c'est un
`compute_se` qui ne vaut `true` que sur la branche où une covariable est retenue.

DÉCISION D'O (2026-10-26), qui clôt la question ouverte de `6202f089` : ces étages calculent les SE
pour le modèle que chacun RETIENT. M3 est l'étage où naissent les β, et admettre une covariable sans
jamais lire son incertitude est exclu par le propriétaire (`WT` sur `ka` gonfle la RSE dans
Monolix) ; M6 ajoute des paramètres de forme, même raison. Le coût est UN ajustement de plus, sur le
seul modèle retenu — jamais sur les candidats du pas à pas.

LA GARDE, ET POURQUOI ELLE EST POSSIBLE. Le réajustement part du MÊME init avec les MÊMES options,
et le noyau sème son générateur par (graine, sujet, itération) — `_graine_sujet`, SaemUDE.jl:1338,
branche `rngs === nothing` — et non sur un générateur partagé qui aurait avancé. Il doit donc rendre
le même θ au bit. S'il ne le rend pas, le modèle de l'état CHANGERAIT sous couvert d'ajouter une
incertitude : on garde alors `base_fit` et on le dit dans les avertissements. Un étage ne troque pas
son modèle contre des erreurs-types.
"""
function ajustement_lisible(s, etage::AbstractString, base_fit, refit)
    nouveau = try
        refit()
    catch err
        push!(s.warnings,
              "$etage : le réajustement destiné à produire les erreurs-types du modèle retenu a " *
              "échoué — le modèle est publié SANS incertitude, et la règle d'admissibilité le " *
              "lira donc comme illisible. $(sprint(showerror, err))")
        nothing
    end
    nouveau === nothing && return base_fit
    if length(nouveau.theta) != length(base_fit.theta) || nouveau.theta != base_fit.theta
        ecart = length(nouveau.theta) == length(base_fit.theta) && !isempty(base_fit.theta) ?
                maximum(abs.(nouveau.theta .- base_fit.theta)) : NaN
        push!(s.warnings,
              "$etage : le réajustement avec erreurs-types n'a pas rendu le même θ que " *
              "l'ajustement de référence (écart max $(ecart)) — ajustement de référence CONSERVÉ, " *
              "donc sans incertitude. Un étage ne change pas de modèle pour gagner une RSE.")
        return base_fit
    end
    return nouveau
end
