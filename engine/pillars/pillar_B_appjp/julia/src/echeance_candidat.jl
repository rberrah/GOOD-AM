# ─────────────────────────────────────────────────────────────────────────────
# echeance_candidat.jl — L29 : UN CANDIDAT NE PEUT PAS MANGER SON ÉTAGE
#
# POURQUOI CE FICHIER EXISTE. Décision du propriétaire relayée par O le 2026-10-31 : la règle du
# 27/10 — « ce que l'horloge a coupé n'est pas évalué » — vaut pour TOUS les étages, et pas seulement
# pour M2 et M7.
#
# LE DÉFAUT, MESURÉ ET NON SUPPOSÉ. Relevé des deux échéances par étage le 2026-10-31 :
#
#     étage   échéance d'ÉTAGE        échéance de CANDIDAT     appels à engine_fit
#     M2      —                       3                        4
#     M3      3 (set_stage_deadline!) 0                        7
#     M4      —                       0                        4
#     M5      —                       0                        2
#     M6      3 (set_stage_deadline!) 0                        1
#     M7      —                       2                        1
#
# M3 et M6 bornent l'ÉTAGE, pas le candidat : l'étage s'arrête APRÈS un candidat qui a tout mangé.
# M4 et M5 ne bornent rien. Et l'échéance d'étage lit `PKDT_B_STAGE_BUDGET_S`, une variable
# DIFFÉRENTE qui rend 0 quand elle est absente — ce qui était le cas du run F3 (job 1711179_35,
# `--fit-budget-s 8600`, aucun `PKDT_B_STAGE_BUDGET_S`). Dans ce run, M2 a fini à 02:15 puis M3 a
# tourné **11 h 40 pour un seul pas** (CYP->Vmax). La cause est celle que L28 a mesurée : sans
# échéance de CANDIDAT, `candidat_borne` est faux, `_budget_graine` rend le budget tel quel, et
# chaque candidat paie jusqu'à `PKDT_B_N_GRAINES` × budget — 3 × 8 600 s ici, par candidat essayé.
#
# POURQUOI UN POINT UNIQUE ET NON QUATORZE BLOCS. L'idiome existe déjà, copié deux fois à la main
# (`m2_structure.jl:1037`, `m7_reloop.jl:135`), et deux de ces quatorze sites sont des FERMETURES
# (`m3_covariates.jl:420` et `:963`). Le recopier quatorze fois, c'est préparer la quinzième
# occurrence qui l'oubliera — la classe de défaut que ce dépôt a déjà payée avec
# `concentration_units`, passé par un seul des deux producteurs du manifeste, et avec la réserve de
# `_LOOP_SHARE_OF_BUDGET`, posée sur un chemin et pas sur son jumeau.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

"""Les candidats ÉVALUÉS et les candidats COUPÉS, par étage.

Le manifeste les porte par étage (exigence d'O) : un étage qui annonce une structure retenue sans
dire combien de candidats l'horloge lui a retirés laisse lire une comparaison complète là où elle
ne l'est pas."""
# ⚠️ TROIS COMPTES ET NON DEUX. Premier jet : « évalués » et « coupés ». Mais une exception
# n'incrémente NI l'un NI l'autre, donc un étage dont tous les candidats lèvent n'avait AUCUNE
# entrée — indistinguable d'un étage qui n'a pas tourné. C'est le témoin de ce fichier qui l'a
# attrapé, en posant le cas « le candidat lève ». Les trois somment au nombre de candidats ESSAYÉS,
# et c'est ce total qui rend les deux autres lisibles.
const _CAND_EVALUES = Dict{String,Int}()
const _CAND_COUPES = Dict{String,Int}()
const _CAND_ECHECS = Dict{String,Int}()
#: ⚠️ COMBIEN DE CANDIDATS ONT ÉTÉ ESSAYÉS SANS QU'AUCUNE HORLOGE SOIT ARMÉE. « 0 coupé » ne veut
#: pas la même chose selon qu'un budget était posé ou non : sans ce compte, un étage dont le budget
#: valait 0 — ou un ajustement qui ne passe pas par l'échéance, comme la sonde η_Km — rend « 0 coupé
#: sur n » et se lit « l'horloge n'a rien mordu », alors que l'horloge n'existait pas. C'est la même
#: faute qu'un zéro sans son dénominateur, d'un cran plus profond.
const _CAND_SANS_BUDGET = Dict{String,Int}()
#: ⚠️ COMBIEN DE CANDIDATS L'HORLOGE A MORDUS SANS LES PERDRE. M2 et M7 REPRENNENT une fois un
#: candidat coupé, à budget fixe de 4 h : l'issue FINALE est alors « évalué », et c'est juste — le
#: candidat a bien été évalué. Mais « 0 coupé » devient vrai pour un étage où l'horloge a mordu
#: partout, et c'est précisément ce que la contrainte du propriétaire veut voir. Mesuré en écrivant
#: ce témoin : un budget injecté d'UNE SECONDE donne 0 coupé et 1 repris, et sans ce compte le
#: manifeste aurait dit « l'horloge n'a rien mordu » sur un candidat qu'elle a mordu.
const _CAND_REPRIS = Dict{String,Int}()
#: Ce qui a DÉJÀ été fusionné dans l'état, pour n'ajouter que le delta (voir
#: `fusionner_compteurs_candidats!`).
const _CAND_FUSIONNES = Dict{String,Dict{String,Int}}()

reinitialiser_compteurs_candidats!() =
    (empty!(_CAND_EVALUES); empty!(_CAND_COUPES); empty!(_CAND_ECHECS);
     empty!(_CAND_SANS_BUDGET); empty!(_CAND_REPRIS); empty!(_CAND_FUSIONNES); nothing)

"""Les trois comptes par étage, sous une forme sérialisable. Un étage qui a APPELÉ le point unique
a toujours une entrée, même si aucun de ses candidats n'a abouti."""
function compteurs_candidats()
    etages = sort(collect(union(keys(_CAND_EVALUES), keys(_CAND_COUPES), keys(_CAND_ECHECS),
                                keys(_CAND_SANS_BUDGET), keys(_CAND_REPRIS))))
    return Dict{String,Any}(e => Dict{String,Any}(
        "candidats_evalues" => get(_CAND_EVALUES, e, 0),
        "candidats_coupes"  => get(_CAND_COUPES, e, 0),
        "candidats_en_echec" => get(_CAND_ECHECS, e, 0),
        "candidats_sans_budget_arme" => get(_CAND_SANS_BUDGET, e, 0),
        "candidats_repris_apres_coupure" => get(_CAND_REPRIS, e, 0),
        "candidats_essayes" => get(_CAND_EVALUES, e, 0) + get(_CAND_COUPES, e, 0) +
                               get(_CAND_ECHECS, e, 0)) for e in etages)
end

"""Fusionne les compteurs de CE processus dans `cible`, en n'ajoutant que ce qui n'y est pas déjà.

⚠️ LE DELTA, ET NON LA SOMME NI L'ÉCRASEMENT. `compteurs_candidats()` est CUMULATIF dans le
processus : additionner à chaque appel ferait compter M3 une fois par étage suivant (défaut vu en
écrivant ce code, avant de l'exécuter — `record!` est appelé par CHAQUE étage). Écraser serait faux
dans l'autre sens : `run_stage.jl` exécute chaque étape dans un processus SÉPARÉ, où les compteurs
repartent de zéro, et M7 peut rejouer M3 — la seconde passe effacerait la première. On garde donc
une empreinte de ce qui a déjà été fusionné et on n'ajoute que la différence : juste dans les deux
montages, et sans supposer lequel tourne.
"""
function fusionner_compteurs_candidats!(cible::AbstractDict)
    for (e, v) in compteurs_candidats()
        deja = get(_CAND_FUSIONNES, e, Dict{String,Int}())
        anc = get(cible, e, nothing)
        cible[e] = Dict{String,Any}(
            k => (anc isa AbstractDict ? Int(get(anc, k, 0)) : 0) +
                 Int(v[k]) - Int(get(deja, k, 0)) for k in keys(v))
        _CAND_FUSIONNES[e] = Dict{String,Int}(k => Int(v[k]) for k in keys(v))
    end
    return cible
end

"""
    noter_candidat!(etage; coupe, echec=false, budget_arme=true)

Consigne l'issue d'un candidat ajusté **hors** du point unique, sans armer d'échéance.

POURQUOI UNE SECONDE PORTE, ET NON UN DÉTOUR PAR `ajuster_candidat`. Celui-là ARME le budget autour
de l'ajustement. Or M2 et M7 l'arment déjà eux-mêmes — `fit_with_iiv_ladder` pose
`set_fit_deadline!` autour de CHAQUE candidat, et M7 passe par son propre `_essai` — donc les y
envoyer armerait deux fois, et la seconde échéance ferait lever le candidat suivant.

ET SANS CETTE PORTE, LES DEUX ÉTAGES SONT ABSENTS DU COMPTE. Mesuré le 2026-11-02 sur trois
manifestes de campagne (`artifacts/pillar_b_campagne_v16_tag/aadapt_f3`, et les deux de
`…_v163_prolongation`) : `candidats_par_etage` ne porte que M3, M4, M5 et M6, tous à « 0 coupé ».
M2 — l'étage qui ajuste LE PLUS de candidats, tout le treillis — et M7 n'y figurent pas du tout. Un
manifeste qui annonce « 0 coupé » sur quatre étages en TAISANT les deux autres se lit « aucun
candidat n'a été coupé » : le zéro y est vrai, et sa portée est fausse.

`repris` dit que l'horloge a MORDU ce candidat même si la reprise l'a sauvé : sans lui, un étage où
l'horloge a mordu partout annonce « 0 coupé », ce qui est vrai de l'issue et faux de l'horloge.

`coupe` l'emporte sur `echec`, comme dans `ajuster_candidat` : un candidat non évalué dans son
budget n'est pas un candidat qui a échoué, et les deux ne se décident pas pareil en aval.
"""
function noter_candidat!(etage::AbstractString; coupe::Bool, echec::Bool=false,
                         budget_arme::Bool=true, repris::Bool=false)
    e = String(etage)
    d = coupe ? _CAND_COUPES : (echec ? _CAND_ECHECS : _CAND_EVALUES)
    d[e] = get(d, e, 0) + 1
    budget_arme || (_CAND_SANS_BUDGET[e] = get(_CAND_SANS_BUDGET, e, 0) + 1)
    repris && (_CAND_REPRIS[e] = get(_CAND_REPRIS, e, 0) + 1)
    return nothing
end

"""
    ajuster_candidat(faire; etage, quoi="") -> (fit, coupe::Bool, motif::String, err)

LE POINT UNIQUE par lequel un étage ajuste UN candidat sous l'échéance de candidat.

`faire` est une fermeture sans argument qui rend un `EngineFit` ou lève. La fonction rend
`(nothing, true, motif, nothing)` quand l'horloge a coupé — **un candidat coupé n'est jamais
retenu**, c'est la règle du 27/10 — et `(nothing, false, motif, err)` quand il a levé pour une autre
raison. L'EXCEPTION ELLE-MÊME est rendue parce qu'un appelant doit parfois la RELANCER : sous
`--iov-imposed`, le refus du noyau est un échec du run, et la relancer sous une exception
FABRIQUÉE perdrait sa trace (c'est ce que faisait mon premier jet). Le motif est
toujours une phrase lisible : un `nothing` sans motif se lit « pas de candidat » et non « candidat
retiré par l'horloge », et ces deux-là ne se décident pas pareil en aval.

⚠️ `_HORLOGE_A_COUPE` EST UN Ref COLLANT, et le neutraliser est la moitié du travail. Mesuré le
2026-10-31 : il reste vrai d'un ajustement à l'autre dans un même processus, donc le lire sans le
remettre à zéro ferait déclarer COUPÉ un candidat que l'horloge n'a pas touché — exactement la faute
qu'un message d'erreur du multistart commettait le matin même. On le neutralise pour la durée de CE
candidat, et on le restaure ensuite : une coupure ANTÉRIEURE ne doit pas être perdue non plus,
puisqu'un étage amont s'en sert.

⚠️ `set_fit_deadline!(0)` est appelé sur TOUS les chemins, y compris après une exception : une
échéance survivante ferait lever le candidat SUIVANT, immédiatement et sans raison lisible (c'est
l'avertissement que porte déjà `clear_fit_deadline!`).
"""
function ajuster_candidat(faire::Function; etage::AbstractString, quoi::AbstractString="")
    b = _fit_budget_seconds()
    _avant = _HORLOGE_A_COUPE[]
    _HORLOGE_A_COUPE[] = false
    b > 0 && set_fit_deadline!(b)
    fit = nothing
    err = nothing
    try
        fit = faire()
    catch e
        err = e
    end
    coupe = b > 0 && (fit_deadline_expired() || _HORLOGE_A_COUPE[])
    set_fit_deadline!(0)
    _HORLOGE_A_COUPE[] = _avant || _HORLOGE_A_COUPE[]
    e = String(etage)
    # ⚠️ `b <= 0` : AUCUNE horloge n'a été armée (ligne `b > 0 && set_fit_deadline!(b)`). Le candidat
    # compte comme essayé, mais son « 0 coupé » ne dit rien de l'horloge — il le DIT maintenant.
    b > 0 || (_CAND_SANS_BUDGET[e] = get(_CAND_SANS_BUDGET, e, 0) + 1)
    quoi_ = isempty(quoi) ? "le candidat" : quoi
    if coupe
        _CAND_COUPES[e] = get(_CAND_COUPES, e, 0) + 1
        return (nothing, true,
                "$e : $quoi_ est NON ÉVALUÉ dans le budget par candidat ($(round(b, digits=1)) s) — " *
                "un candidat coupé par l'horloge n'est pas retenu (règle du 2026-10-27, étendue à " *
                "tous les étages le 2026-10-31). Le BIC d'une optimisation tronquée n'est pas " *
                "comparable à celui d'une convergée : l'opposer aux autres serait pire que de " *
                "l'écarter, puisqu'il paraîtrait simplement mauvais.", nothing)
    end
    if err !== nothing
        _CAND_ECHECS[e] = get(_CAND_ECHECS, e, 0) + 1
        return (nothing, false, "$e : $quoi_ a levé — $(err)", err)
    end
    if fit === nothing
        _CAND_ECHECS[e] = get(_CAND_ECHECS, e, 0) + 1
        return (nothing, false, "$e : $quoi_ n'a rien rendu, sans exception et sans coupure", nothing)
    end
    _CAND_EVALUES[e] = get(_CAND_EVALUES, e, 0) + 1
    return (fit, false, "", nothing)
end
