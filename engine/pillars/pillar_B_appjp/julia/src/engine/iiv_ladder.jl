# ─────────────────────────────────────────────────────────────────────────────
# L'ÉCHELLE DE REPLI IIV D'UN CANDIDAT — l'UNITÉ d'ajustement de M2, partagée avec le KB.
#
# DÉPLACÉ TEL QUEL de `stages/m2_structure.jl` le 2026-10-27 (O, protocole 29c40bea ; couloir MetaPK),
# sans changer un caractère des deux blocs ci-dessous. POURQUOI : la table des tenus à part du corpus v1
# rejoue M2 hors ligne, et `kb_fit_dataset.jl` faisait UN `engine_fit` là où M2 descend cette échelle
# (pleine, élaguée, réduite, minimale) sous UNE échéance par candidat. Mesuré sur les 134 lignes de
# calibration : 13 non convergées (M2 aurait descendu l'échelle) et 47 convergées avec un ω dilaté
# partiel (M2 aurait tenté l'élagage), 60/134 dont l'ajustement n'était pas celui de M2. Une copie
# divergerait au premier correctif : il n'y a donc qu'UNE définition, ici, et deux appelants.
# Inclus après `engine/adapter.jl` (`engine_fit`, `set_fit_deadline!`, `fit_deadline_expired`,
# `_fit_budget_seconds`) et `pk_engine.jl` (`PK_MODELS`).
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

# ── ω DILATÉ : l'autre façon, pour un ajustement, de désigner un η que la donnée ne porte pas ──
#
# L'échelle ne connaissait que l'EFFONDREMENT d'ω (barreau 2 : ω ≈ 0 → η retiré). Mesuré le
# 2026-09-20 sur `2cmt_lag_Ffix_single_s4` (KB v6, la `sim_2cmt_lag_cov` de la v14) : le 2-cmt à IIV
# pleine « converge » avec ω_V2 = 1,47 et ω_Q = 0,32 sur des directions que trois points tardifs ne
# bornent pas ; chaque sujet se sert de son Q/V2 individuel pour absorber du résidu (σ_prop 0,094 →
# 0,071), et le point (ω, σ) où le SAEM s'arrête est un point PIRE de la même surface marginale :
# OFV +22,4 au-dessus du 1-cmt EMBOÎTÉ, alors qu'au même (θ, ω, σ) l'emboîtement est exact à 1e-3
# (Hessienne de Gauss-Newton). Sans ces deux η le même 2-cmt fait −692 (init pipeline) et −701,9
# (init vérité) contre −701,0 pour le 1-cmt : le critère 3 du protocole apparié est respecté par
# l'AJUSTEMENT, plus seulement par le calcul.
#
# Le seuil est une variance sur l'échelle log : 1,0 ≡ CV ≈ 131 %. Il ne décide RIEN — il décide
# seulement quand payer un ajustement de plus ; c'est le BIC qui retient ou non le modèle élagué.
const OMEGA_DILATEE = 1.0

"""L'horloge a-t-elle coupé dans CE candidat (L22 a) ? Échéance passée, ou une graine arrêtée sur son budget.
Jamais en mode reproductible, où le noyau ignore tout budget."""
_coupe_horloge(f) = !_mode_deterministe_appjp() && _FIT_DEADLINE[] > 0 &&
                    (fit_deadline_expired() || _HORLOGE_A_COUPE[] ||
                     (f !== nothing && _graine_coupee_par_horloge(_objet_natif(f), nothing)))

# L'objet qui porte les diagnostics : `native` d'un `EngineFit`, ou l'ajustement lui-même (un `SAEMResultG`
# legacy n'a pas de champ `native` — `hasproperty`, et non un accès direct, B 31/10).
_objet_natif(f) = (hasproperty(f, :native) && getfield(f, :native) !== nothing) ? getfield(f, :native) : f

"""Ce que l'échelle rend quand l'horloge a coupé : le dernier ajustement obtenu, marqué. Le candidat est
NON ÉVALUÉ (le `finally` pose `_M2_TRONQUE_PAR_BUDGET`) : un barreau inférieur atteint PARCE QUE l'horloge a
coupé au-dessus serait une décision de l'horloge, pas des données, donc on ne descend pas."""
function _rendu_horloge(f, trace)
    _HORLOGE_A_COUPE[] = true             # lu par le `finally` : le candidat est non évalué
    push!(trace, "horloge : une graine coupée par l'échéance du candidat — non évalué, l'échelle s'arrête")
    return f, "tronque_par_horloge", trace
end

"""Ajuste un candidat, en descendant l'ÉCHELLE DE REPLI IIV si la convergence échoue.

Échelons, du plus riche au plus pauvre :
  1. IIV pleine (η sur tous les paramètres) ;
  1 bis. si elle converge avec un ω DILATÉ (> `OMEGA_DILATEE`), le même modèle sans ces η — retenu
     seulement si son BIC est plus bas (niveau `full_pruned`, comparable au niveau plein) ;
  2. IIV réduite : on retire l'η des paramètres dont la variance s'est effondrée (ω ≈ 0), c'est-à-dire
     ceux que le fit lui-même désigne comme n'ayant pas de variabilité réelle ;
  3. IIV minimale : η sur les seuls paramètres de disposition (CL et volume central), le socle
     pharmacocinétique qui porte presque toujours une vraie variabilité.
On s'arrête au PREMIER échelon qui converge. Renvoie `(EngineFit, niveau_iiv, trace)`."""
# ── LE CANDIDAT A-T-IL ÉTÉ TRONQUÉ PAR SON BUDGET ? ─────────────────────────────────────────
# `fit_with_iiv_ladder` RELÂCHE l'échéance dans son `finally` : au retour, `fit_deadline_expired()`
# est donc toujours faux, et l'appelant ne peut pas distinguer un candidat TRONQUÉ d'un candidat
# ÉCHOUÉ. Or ce sont deux choses opposées — l'un n'a pas été évalué, l'autre l'a été et a échoué.
# On capture donc l'état de l'échéance AVANT de la relâcher, dans un drapeau que l'appelant lit.
# ⚠️ Un `Ref` plutôt qu'une quatrième valeur de retour : cinq témoins destructurent déjà
# `(f, level, trace)`, et changer l'arité les casserait pour un signal qui n'intéresse que M2.
const _M2_TRONQUE_PAR_BUDGET = Ref(false)

# ── LA REPRISE D'UN CANDIDAT COUPÉ PAR L'HORLOGE (O, 31/10 : le chronomètre contre le MM) ─────────────
# Mesuré : sur la table des tenus à part, 43 % des paires MM sont non évaluées contre 3 % des linéaires,
# et les 2 exclusions par le budget de la campagne v16 sont des `2cmt_iv_mm`. L'horloge excluait donc une
# FAMILLE, en silence. Un candidat coupé sur le chemin est réajusté UNE fois ; encore coupé, il est « non
# lisible (budget) », et c'est écrit.
# ⚠️ LE BUDGET DE LA REPRISE EST FIXE : 4 h, quel que soit le budget initial (O, 01/11, demande du
# propriétaire). La règle d'avant, min(4 × budget, 4 h), donnait 3 600 s pour un budget de 900 s, et
# 2cmt_iv_mm y était COUPÉ sur drug_09 et drug_10 (chrono_mm_b2_resultat_2026-11-01.json). Une durée de coupure ne
# dit pas ce qu'il restait à faire : rien de mesuré ne dit que 4 h suffiront (B, 01/11), d'où un critère qui prévoit
# l'échec (reprise_4h_preenregistrement_2026-11-01.json).
# `PKDT_B_REPRISE_BUDGET_S` le règle, 0 désactive la reprise (le bras « avant » d'une mesure appariée).
# L'ancien réglage `PKDT_B_REPRISE_FACTEUR` est REFUSÉ, pas ignoré : posé, il ne ferait plus rien en silence.
const REPRISE_BUDGET_DEFAUT_S = 14_400.0
function _reprise_budget_s()
    haskey(ENV, "PKDT_B_REPRISE_FACTEUR") &&
        error("PKDT_B_REPRISE_FACTEUR n'existe plus : la reprise a un budget FIXE (PKDT_B_REPRISE_BUDGET_S, " *
              "défaut 14 400 s, 0 la désactive). Refusé plutôt qu'ignoré.")
    return _reglage_float("PKDT_B_REPRISE_BUDGET_S", REPRISE_BUDGET_DEFAUT_S)
end
"""Le budget de la reprise d'un candidat coupé sous le budget `b`, ou 0 s'il n'y a pas de reprise (pas
de budget, reprise désactivée, ou budget initial déjà au moins égal : une reprise ne changerait rien).

⚠️ « NE CHANGERAIT RIEN » EST VRAI PARCE QUE LA REPRISE REPART À FROID : M2 (et M7) rappellent
`fit_with_iiv_ladder` avec le MÊME `init_ov`, sans état du premier essai, donc une reprise au même budget
refait le même travail et serait coupée au même endroit (B, 01/11). Rendre la reprise CHAUDE un jour
(`fit_pret`, un init tiré du premier essai) rendrait ce prédicat faux : il faudrait alors le revoir."""
function budget_de_reprise(b::Real)
    r = _reprise_budget_s()
    return (b > 0 && r > b) ? Float64(r) : 0.0
end

"""    masque_iiv_depuis_noms(m, noms) -> (masque, retenus, absents)

Le masque d'IIV d'une structure, depuis des NOMS de paramètres (insensible à la casse : la
publication écrit `Ka`, nos structures `KA`).

Un nom ABSENT de la structure est RENDU, pas levé. M2 ajuste plusieurs candidats, et un masque
nommé pour la structure publiée ne peut pas nommer les paramètres des quinze autres : `{CL, V1}`
n'a pas de `V1` sur un `1cmt_iv`, dont le volume s'appelle `V`. C'est l'appelant qui tranche —
`verifier_masque_iiv` REFUSE un nom inconnu de la structure IMPOSÉE (là, c'est une faute de
frappe), et la projection sur les AUTRES candidats déclare ce qu'elle laisse tomber.
"""
function masque_iiv_depuis_noms(m, noms)
    haut(x) = uppercase(String(x))
    demandes = Set(haut(n) for n in noms)
    presents = Set(haut(p) for p in m.params)
    masque = Bool[haut(p) in demandes for p in m.params]
    retenus = [String(p) for p in m.params if haut(p) in demandes]
    absents = [String(n) for n in noms if !(haut(n) in presents)]
    return (masque, retenus, absents)
end

"""    verifier_masque_iiv(noms, structure) -> Vector{Bool}

Le masque imposé à une structure NOMMÉE, ou une erreur. Deux refus, et aucun rabattement :

1. un nom que la structure n'a pas — c'est une faute de frappe dans la déclaration, pas une
   projection. En v15, un effet rabattu sur un paramètre voisin (ST posée sur CL, Q et KA faute de
   KTR) a fait comparer un AUTRE modèle que celui qu'on croyait ; la même règle vaut ici ;
2. un masque qui ne retient AUCUN paramètre — un modèle sans aucun effet aléatoire n'est pas un
   modèle de population, et son OFV ne se compare à celui d'aucun candidat de cette campagne.

Le compte des paramètres est contrôlé par construction : le masque est bâti SUR `m.params`, donc sa
longueur est celle de la structure. Contrôler les NOMS est strictement plus fort que contrôler la
longueur — `{CL, V}` et `{Q, V2}` ont la même longueur sur un 2-cmt et ne sont pas le même modèle.
"""
function verifier_masque_iiv(noms, structure::AbstractString)
    haskey(PK_MODELS, String(structure)) ||
        error("--iiv : structure inconnue « $structure ». Rien n'est imposé à une structure qui n'existe pas.")
    m = PK_MODELS[String(structure)]
    masque, retenus, absents = masque_iiv_depuis_noms(m, noms)
    isempty(absents) ||
        error("--iiv nomme $(join(absents, ", ")), que la structure « $structure » n'a pas. Ses " *
              "paramètres sont : $(join(m.params, ", ")). Un masque qui ne tient pas sur sa " *
              "structure est REFUSÉ, jamais rabattu sur un paramètre voisin.")
    isempty(retenus) &&
        error("--iiv ne retient aucun paramètre de « $structure » : un modèle sans effet aléatoire " *
              "n'est pas un modèle de population.")
    return masque
end

function fit_with_iiv_ladder(engine::PKEngine, name::AbstractString, subjects, init_overrides;
                             opts, n_perturb::Int=2, fichier::NamedTuple=(;),
                             budget_s::Float64=_fit_budget_seconds(),
                             iiv_impose::Union{Nothing,AbstractVector{Bool}}=nothing)
    m = PK_MODELS[String(name)]
    np = length(m.params)
    trace = String[]

    # ── L'ÉCHÉANCE EST POSÉE ICI, ET UNE SEULE FOIS ──────────────────────────────────────────
    # `max_seconds` de `SAEMOptions` borne UNE exécution du SAEM. Il ne borne pas un CANDIDAT, qui
    # en lance plusieurs : cette échelle tente jusqu'à TROIS barreaux, et chacun un multistart de
    # trois graines. Un candidat pathologique payait donc son budget jusqu'à NEUF fois — 30 minutes
    # demandées, quatre heures et demie dépensées. Mesuré sur la v13 : un candidat de
    # `sim_2cmt_lag_cov` tournait encore après 56 minutes sous un plafond de 1800 s.
    #
    # `set_fit_deadline!` existait, documentait exactement ce problème, et n'était appelé de NULLE
    # PART dans le pipeline par étapes. L'échéance est absolue et partagée : posée une fois par
    # candidat, lue par tous les ajustements qu'il déclenche.
    #
    # Elle est TOUJOURS relâchée en sortie, y compris sur exception : une échéance qui survit à son
    # candidat ferait échouer le suivant sur un budget qui n'était pas le sien.
    budget_candidat = budget_s
    _M2_TRONQUE_PAR_BUDGET[] = false
    _HORLOGE_A_COUPE[] = false
    budget_candidat > 0 && set_fit_deadline!(budget_candidat)
    try

    # ── MASQUE IMPOSÉ : L'ÉCHELLE NE DESCEND PAS ────────────────────────────────────────────
    # Un masque PUBLIÉ est une spécification, pas un point de départ à élaguer. Les trois barreaux
    # ci-dessous retirent des η que la DONNÉE ne porte pas, et le BIC retient l'élagage ; appliqués à
    # un masque publié, ils rendraient un modèle que la publication ne décrit pas — la réplication ne
    # répliquerait plus. Un seul ajustement, donc, au masque demandé, convergé ou non.
    #
    # LE NIVEAU PORTE LE COMPTE (`imposed:2`), et ce n'est pas cosmétique : `_niveau_comparable`
    # (m2_structure.jl) regroupe les candidats par la CHAÎNE de niveau, et E11 a mesuré que comparer
    # deux modèles à nombres d'η différents est faux. Un `imposed` nu mettrait dans le même pool un
    # candidat à 2 η et un à 4 — exactement ce que ce pool existe pour empêcher.
    if iiv_impose !== nothing
        masque = Vector{Bool}(iiv_impose)
        length(masque) == np ||
            error("masque d'IIV imposé de longueur $(length(masque)) pour « $name », qui a $np " *
                  "paramètres ($(join(m.params, ", "))).")
        any(masque) ||
            error("masque d'IIV imposé vide pour « $name » : un modèle sans effet aléatoire n'est " *
                  "pas un modèle de population.")
        portes = [m.params[p] for p in 1:np if masque[p]]
        sans = [m.params[p] for p in 1:np if !masque[p]]
        f = try
            engine_fit(engine, name, subjects, init_overrides;
                       opts=opts, n_perturb=n_perturb, iiv_mask=masque, fichier...)
        catch err
            push!(trace, "IIV IMPOSÉE sur $(join(portes, ", ")) : exception ($err)")
            return nothing, "imposed:$(count(masque))", trace
        end
        _coupe_horloge(f) && return _rendu_horloge(f, trace)
        push!(trace, "IIV IMPOSÉE : η sur $(join(portes, ", "))" *
                     (isempty(sans) ? " (tous les paramètres)" : ", aucun sur $(join(sans, ", "))") *
                     " — l'échelle n'est PAS descendue (un masque publié ne s'élague pas)" *
                     (f.converged ? "" : " ; NON CONVERGÉ, et le masque est gardé tel quel"))
        return f, "imposed:$(count(masque))", trace
    end

    # Échelon 1 — IIV pleine.
    f = try
        engine_fit(engine, name, subjects, init_overrides; opts=opts, n_perturb=n_perturb, fichier...)
    catch err
        push!(trace, "IIV pleine : exception ($err)"); nothing
    end
    _coupe_horloge(f) && return _rendu_horloge(f, trace)
    if f !== nothing && f.converged
        # Échelon 1 bis — un ω dilaté désigne un η que la donnée ne borne pas (voir `OMEGA_DILATEE`).
        # On garde au moins un η, et c'est le BIC qui retient l'élagage, jamais le seuil.
        dilated = [f.omega[p] > OMEGA_DILATEE for p in 1:np]
        if any(dilated) && !all(dilated)
            noms = join(["$(m.params[p]) (ω=$(round(f.omega[p], digits=2)))" for p in 1:np if dilated[p]], ", ")
            fd = try
                engine_fit(engine, name, subjects, init_overrides;
                           opts=opts, n_perturb=n_perturb, iiv_mask=.!dilated, fichier...)
            catch err
                push!(trace, "IIV élaguée (η dilaté sur $noms) : exception ($err)"); nothing
            end
            _coupe_horloge(fd) && return _rendu_horloge(f, trace)
            if fd !== nothing && fd.converged && isfinite(fd.bic) && fd.bic < f.bic
                push!(trace, "IIV élaguée (η dilaté retiré sur $noms) : BIC $(round(fd.bic, digits=1)) " *
                             "< $(round(f.bic, digits=1)), retenue")
                return fd, "full_pruned", trace
            end
            push!(trace, fd === nothing ? "IIV élaguée (η dilaté sur $noms) : échec, IIV pleine gardée" :
                  "IIV élaguée (η dilaté sur $noms) : BIC $(round(fd.bic, digits=1)) ≥ " *
                  "$(round(f.bic, digits=1))$(fd.converged ? "" : ", non convergée"), IIV pleine gardée")
        end
        return f, "full", trace
    end
    push!(trace, f === nothing ? "IIV pleine : échec" :
          "IIV pleine : non convergé (BIC $(round(f.bic, digits=1)))")

    # Échelon 2 — retirer les η dont la variance s'est effondrée. C'est le fit lui-même qui désigne
    # les paramètres sans variabilité : on ne devine pas, on lit ω.
    if f !== nothing && !isempty(f.omega)
        mask2 = [f.omega[p] > 1e-8 for p in 1:np]
        if any(mask2) && !all(mask2)
            f2 = try
                engine_fit(engine, name, subjects, init_overrides;
                           opts=opts, n_perturb=n_perturb, iiv_mask=mask2, fichier...)
            catch err
                push!(trace, "IIV réduite : exception ($err)"); nothing
            end
            _coupe_horloge(f2) && return _rendu_horloge(f, trace)
            dropped = [m.params[p] for p in 1:np if !mask2[p]]
            if f2 !== nothing && f2.converged
                push!(trace, "IIV réduite (η retiré sur $(join(dropped, ", "))) : convergé")
                return f2, "reduced", trace
            end
            push!(trace, "IIV réduite (η retiré sur $(join(dropped, ", "))) : non convergé")
        end
    end

    # Échelon 3 — socle de disposition uniquement.
    core = ("CL", "V", "V1", "Vmax")
    mask3 = [m.params[p] in core for p in 1:np]
    if any(mask3) && !all(mask3)
        f3 = try
            engine_fit(engine, name, subjects, init_overrides;
                       opts=opts, n_perturb=n_perturb, iiv_mask=mask3, fichier...)
        catch err
            push!(trace, "IIV minimale : exception ($err)"); nothing
        end
        _coupe_horloge(f3) && return _rendu_horloge(f, trace)
        kept = [m.params[p] for p in 1:np if mask3[p]]
        if f3 !== nothing && f3.converged
            push!(trace, "IIV minimale (η sur $(join(kept, ", ")) seulement) : convergé")
            return f3, "minimal", trace
        end
        push!(trace, "IIV minimale : non convergé")
    end

    # Rien n'a convergé : on renvoie le meilleur fit obtenu, marqué comme non convergé. Le rejeter
    # ici priverait `_select_structure` d'un candidat qu'il sait déjà classer en dernier recours.
    return f, "full_not_converged", trace
    finally
        # L'ORDRE COMPTE : on lit l'échéance AVANT de la relâcher, sinon le drapeau est toujours faux.
        # ⚠️ EN MODE REPRODUCTIBLE, RIEN N'EST COUPÉ (le noyau ignore l'horloge à ses sept sites) : une
        # échéance DÉPASSÉE n'y dit donc pas qu'un ajustement a été tronqué. Sans cette garde, un
        # ajustement COMPLET fini après l'échéance était marqué tronqué, puis exclu (relevé le 31/10 en
        # écrivant la reprise ×4, qui l'aurait réajusté pour rien).
        _M2_TRONQUE_PAR_BUDGET[] = !_mode_deterministe_appjp() && (fit_deadline_expired() || _HORLOGE_A_COUPE[])
        set_fit_deadline!(0)
    end
end
