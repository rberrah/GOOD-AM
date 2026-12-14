# ─────────────────────────────────────────────────────────────────────────────
# M2 — REFIT SAEM et CHOIX DE LA STRUCTURE.
#
# C'est ici que la décision structurelle se prend. M1 a proposé un ORDRE sans payer de fit ; M2 paie
# les fits et tranche.
#
# HIÉRARCHIE D'ARBITRAGE (dans cet ordre, et l'ordre est le fond du sujet)
#   1. La VRAISEMBLANCE décide (BIC). Hors de la fenêtre `BIC_TIE_TOL`, aucun seuil diagnostique ne
#      peut la renverser : une vraie structure gagnante de 725 points de BIC a déjà été écartée pour
#      une VPC ratée de 1,6 point.
#   2. Le GATE ne départage que les ex æquo, et rend `:pass` / `:fail` / `:unknown` — un diagnostic
#      non calculé n'est pas un succès.
#   3. L'ADJUDICATEUR entraîné arbitre dès qu'il existe ; sinon repli BIC **tracé**.
#   4. Le modèle perdant est CONSERVÉ en parallèle et transmis à C. Jamais d'élimination silencieuse.
#
# L'ÉCHELLE DE REPLI IIV — la nouveauté de M2, et elle change la nature de l'étape.
# Un paramètre sans variabilité inter-individuelle réelle auquel on impose un η crée une
# vraisemblance plate : le SAEM erre. Retirer cet η n'est pas de la parcimonie, c'est ce qui **rend
# le fit possible**. Mesuré sur théophylline : retirer l'η sur KA fait passer le BIC de 374,4 à
# **221,4** — 153 points.
# Conséquence : avant de déclarer une structure inajustable, on RÉESSAIE avec une IIV réduite. Sans
# cela on rejette une structure pour une raison d'ESTIMATEUR et non de MODÈLE — exactement le travers
# du §2 du roadmap.
#
# ⚠️ LE PIÈGE QUI VA AVEC — et j'y suis tombé. J'avais écrit que comparer le BIC d'un candidat à IIV
# pleine et d'un autre à IIV réduite « reste légitime, le BIC pénalise le nombre de paramètres, c'est
# son rôle ». **C'est faux, et c'est mesuré** (théophylline, 2026-07-21) :
#
#   structure           BIC     niveau IIV
#   1cmt_lag_Ffix       20,6    minimal      ← gagne de 310 points
#   1cmt_oral_Ffix     373,7    full         ← la VÉRITÉ
#   1cmt_transit_Ffix  338,9    full
#   2cmt_transit_Ffix  346,4    full
#
# La pénalité BIC théorique pour 2 η de moins sur 132 observations vaut ~20 points. L'écart de 310
# ne vient donc PAS du modèle mais du NIVEAU D'IIV : le seul candidat descendu à l'échelon minimal
# gagne mécaniquement, et l'échelle de repli — censée éviter qu'on rejette une structure pour une
# raison d'estimateur — se met à SÉLECTIONNER pour une raison d'estimateur. Le symptôme s'inverse
# mais la maladie est la même.
#
# RÈGLE RETENUE, et elle est CONTEXTUELLE :
#   · en M4 (raffinement de l'IIV sur une structure FIXE), comparer des niveaux d'IIV est le but même
#     de l'étape — c'est une comparaison de modèles légitime ;
#   · en M2 (choix de STRUCTURE), le niveau d'IIV doit être TENU CONSTANT, sinon on confond l'axe
#     structure et l'axe IIV.
# D'où le pool comparable ci-dessous : l'arbitrage BIC ne porte que sur les candidats ajustés au MÊME
# niveau. Les candidats rescapés par l'échelle sont conservés et transmis à C — jamais éliminés en
# silence — mais ils ne peuvent pas gagner sur un BIC qui n'est pas comparable.
#
# (L'ampleur de l'écart — 153 points pour UN seul η retiré sur 1cmt_oral — dépasse largement une
# pénalité de paramètre et relève de la file ESTIMATEUR : la vraisemblance marginale de Laplace
# semble hypersensible au nombre d'effets aléatoires. Signalé au bus.)
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

# `OMEGA_DILATEE` (le seuil d'ω dilaté de l'échelon 1 bis) vit dans `engine/iiv_ladder.jl` depuis le
# 2026-10-27 : partagé avec `kb_fit_dataset.jl`, qui doit ajuster l'unité même de M2.

"""Niveau d'IIV au sens du POOL COMPARABLE. Un candidat élagué de ses seuls η dilatés garde le jeu
d'η des candidats pleins plus simples (2-cmt sans η_V2/η_Q = les η du 1-cmt plein) : il leur est
opposable au BIC, et l'étiquette `full_pruned` ne doit pas l'en exclure."""
# ⚠️ LE NIVEAU EST UNE RÈGLE, PAS UN COMPTE D'η — et c'est ce qui rend `full_km_si_converge`
# comparable à `full`. Au niveau « full », les comptes d'η s'étalent DÉJÀ de 2 à 6 selon la
# structure (`1cmt_iv` 2 · `1cmt_oral_Ffix` 3 · `2cmt_iv` 4 · `2cmt_fo_mm_Ffix` 6) : le pool compare
# donc depuis toujours des BIC à comptes différents, parce que « full » veut dire « η sur tout
# paramètre ». Et les 310 points que cette fonction corrige sont mesurés entre l'échelon MINIMAL et
# le plein — un écart entre deux RÈGLES, pas entre deux comptes (voir l'en-tête de ce fichier).
# `full_km_si_converge` est la règle « η partout, Km compris SI l'ajustement avec η_Km converge et
# améliore le BIC à structure fixe » : elle s'applique à TOUS les candidats, vide pour ceux qui
# n'ont pas de Km. Elle se groupe donc avec `full`, et l'état garde l'étiquette PRÉCISE par candidat.
# ⚠️ `full_traduit_par_role` APPARTIENT AU POOL « full », et ce n'est pas un détail d'étiquette.
# Le jumeau transit d'une latence est ajusté sous un masque d'η TRADUIT PAR RÔLE depuis celui de la
# latence (`_m7_masque_traduit`) : un η peut y perdre son rôle (TLAG n'a pas de contrepartie dans un
# transit), donc le masque n'est pas forcément plein. Hors du pool, son BIC serait déclaré « non
# opposable » et le remplacement qu'on vient de décider ne pourrait PAS s'appliquer — la passe
# latence-contre-transit n'a de sens que si les deux sont comparables. Et l'étiquette est à ELLE,
# pas `full_pruned` : là, des η DILATÉS ont été élagués, ce qui est une autre cause.
_niveau_comparable(lvl::AbstractString) =
    lvl in ("full_pruned", "full_km_si_converge", "full_traduit_par_role") ? "full" : String(lvl)

"""La recherche de longueur de chaîne est-elle allumée ? ACTIVÉE PAR DÉFAUT depuis le 18/10.

`PKDT_B_CHAINE_RECHERCHE=0` (ou `--chaine-recherche false`) l'éteint, et c'est le seul moyen de
l'éteindre : tout le reste, y compris l'absence de variable, l'allume. Une campagne qui veut la
longueur FIXÉE le déclare donc, et son état porte l'avertissement qui le dit."""
_chaine_recherche_active() = !(lowercase(get(ENV, "PKDT_B_CHAINE_RECHERCHE", "1")) in
                               ("0", "false", "non", "no"))
"""Le nombre d'ajustements que la recherche peut payer. 6 par défaut : mesuré le 18/10,
`2cmt_transit_Ffix` coûte 70 s sur AADAPT à IIV pleine, donc six pas valent ~7 min — négligeable
devant les 5876 s qu'un seul candidat MM a consommés dans le même M2."""
_chaine_max_fits() = max(1, something(tryparse(Int, get(ENV, "PKDT_B_CHAINE_MAX_FITS", "6")), 6))

# `fit_with_iiv_ladder` et `_M2_TRONQUE_PAR_BUDGET` vivent dans `engine/iiv_ladder.jl` depuis le
# 2026-10-27, déplacés tels quels : `kb_fit_dataset.jl` appelle la MÊME fonction, pour que la table
# du corpus v1 rejoue l'unité d'ajustement de M2 et non un seul `engine_fit` (O, protocole 29c40bea).


"""Le POOL COMPARABLE : les candidats dont les BIC peuvent légitimement être opposés.

Renvoie `(niveau, pool, hors_pool)`. Un ΔBIC entre deux niveaux d'IIV ne mesure pas la structure
mais le niveau d'IIV — mesuré : 310 points d'écart entre un candidat à l'échelon minimal et la
vérité à l'échelon plein, pour une pénalité théorique de ~20 points (cf. l'entête et E11).

Niveau de référence = celui où le PLUS de candidats ont convergé ; à égalité, « full » gagne, parce
que c'est le niveau le plus riche et donc le moins susceptible d'avoir été atteint par dégradation.
Si RIEN n'a convergé, on classe tout — et on le signale par le niveau `"aucun"`."""
function comparable_pool(cands)
    # ⚠️ LES DEUX USAGES BASCULENT, PAS UN SEUL. `converged` servait ICI à choisir le niveau d'IIV
    # de RÉFÉRENCE, et dans `_select_structure` à restreindre le pool. N'en corriger qu'un
    # laisserait la moitié du défaut : le niveau de référence tomberait encore à « aucun » dès que
    # la règle d'arrêt ne tire pas, et des candidats ajustés à des niveaux d'IIV DIFFÉRENTS
    # seraient comparés ensemble — précisément ce que cette fonction existe pour empêcher.
    conv = [c for c in cands if _utilisable(c)]
    if isempty(conv)
        return ("aucun", collect(cands), String[])
    end
    counts = Dict{String,Int}()
    for c in conv
        k = _niveau_comparable(c.iiv_level); counts[k] = get(counts, k, 0) + 1
    end
    lvl = argmax(k -> (counts[k], k == "full" ? 1 : 0), collect(keys(counts)))
    pool = [c for c in conv if _niveau_comparable(c.iiv_level) == lvl]
    noms = Set(p.mname for p in pool)
    hors = [c.mname for c in cands if !(c.mname in noms)]
    return (lvl, pool, hors)
end

"""
    _m2_politique(cand, subjects, outdir, python_exe; expo) -> (Dict{String,Float64}, origine, sha)

Loi de la politique de réparation sur les seize structures, à partir d'UN ajustement payé.

Ce n'est ni le proposeur ni l'adjudicateur, et les confondre coûte cher. Le PROPOSEUR devine sur
la seule forme des données, sans aucun ajustement : sa précision hors échantillon mesurée vaut
0,125 sur 40 jeux tenus à l'écart, à peine mieux que le hasard à 1/16 — il ORDONNE, il ne décide
pas. L'ADJUDICATEUR répond en binaire « ce candidat est-il la vérité ? » et suppose donc les seize
déjà ajustés. La POLITIQUE, elle, lit les diagnostics d'un ajustement qu'on vient de payer et dit
où aller ensuite : c'est la seule des trois qui rende la boucle possible.

Un pont indisponible rend un dictionnaire VIDE, jamais une erreur : la boucle retombe alors sur
l'ordre de M1 et continue. Perdre la priorisation coûte du temps de calcul ; s'arrêter coûterait
un résultat.
"""
function _m2_politique(cand, subjects, outdir::String, python_exe::String;
                       expo::Dict{String,Float64}=Dict{String,Float64}())
    vide = Dict{String,Float64}()
    # ⚠️ NEUF SORTIES ANTICIPÉES RENDAIENT LE MÊME DICTIONNAIRE VIDE, et la boucle suivait alors
    # l'ordre de M1 sans que rien ne dise POURQUOI. Chacune nomme désormais sa cause : une absence
    # de pont n'est pas un JSON illisible, et un statut `skipped` n'est pas un appel échoué.
    isempty(outdir) && return (vide, "fallback_sans_outdir", "")
    pont = joinpath(@isdefined(PB_BRIDGES) ? PB_BRIDGES : joinpath(@__DIR__, "..", "..", "bridges"),
                    "xgb_repair_policy_bridge.py")
    isfile(pont) || return (vide, "fallback_pont_absent", "")
    d = try candidate_feature_row(cand, subjects) catch; nothing end
    d === nothing && return (vide, "fallback_traits_indisponibles", "")
    geom = subjects === nothing ? Dict{String,Any}() : (try design_geometry_kb(subjects) catch; Dict{String,Any}() end)
    # ⚠️ L'EXPOSITION VIENT DE L'ÉTAT, PAS D'UN CALCUL ICI. Elle a été mesurée en M1 par le pont,
    # sur le CSV BRUT, et voyage dans le point de reprise. La recalculer depuis `subjects` donnerait
    # une autre valeur à l'équilibre — `Subject.times` est le temps depuis la dernière dose, donc le
    # trapèze y intègre un profil REPLIÉ — et le modèle serait servi avec des valeurs que son
    # entraînement n'a jamais vues, sur la moitié du corpus, en silence. Vide si M1 n'a pas répondu :
    # le pont le dira, et c'est son contrôle qui refuse, pas un remplissage muet.
    ligne = merge(geom, d, Dict{String,Any}(k => v for (k, v) in expo))
    csvp = joinpath(outdir, "M2_policy_candidates.csv")
    respp = joinpath(outdir, "M2_policy_response.json")
    profp = joinpath(outdir, "XGB_structural_response.json")
    try
        cols = sort(collect(keys(ligne)))
        CSV.write(csvp, DataFrame([c => [ligne[c]] for c in cols]))
        cmd = `$python_exe $pont --candidates $csvp --response $respp`
        isfile(profp) && (cmd = `$python_exe $pont --candidates $csvp --profile $profp --response $respp`)
        run(cmd)
    catch err
        @warn "M2 : politique de réparation injoignable — la boucle suit l'ordre de M1" err
        return (vide, "fallback_appel_echoue", "")
    end
    isfile(respp) || return (vide, "fallback_reponse_absente", "")
    r = try JSON3.read(read(respp, String)) catch; nothing end
    r === nothing && return (vide, "fallback_json_illisible", "")
    String(get(r, :status, "error")) == "ok" || begin
        @info "M2 : politique indisponible — la boucle suit l'ordre de M1" statut=String(get(r, :status, "?")) note=String(get(r, :note, ""))
        return (vide, "fallback_statut_" * String(get(r, :status, "inconnu")), "")
    end
    lignes = get(r, :rows, [])
    isempty(lignes) && return (vide, "fallback_sans_lignes", "")
    proba = get(first(lignes), :proba, Dict())
    loi = Dict{String,Float64}(String(k) => Float64(v) for (k, v) in pairs(proba))
    sha = String(get(r, :model_sha256, ""))

    # ── LA CONCEPTION FACTORISÉE : la marge d'élimination est REMPLACÉE, pas la politique ────────
    loi2, origine2 = _m2_factoriser(loi, csvp, profp, respp, outdir, python_exe)
    return (loi2, origine2, sha)
end

"""
    _m2_decomposer(nom) -> (compartiments, absorption, elimination)

Les trois axes d'un nom du treillis.

⚠️ `oral` ET `fo` SONT LA MÊME ABSORPTION DU PREMIER ORDRE, et les séparer fausse l'axe. Le pilier
le dit à trois endroits : `pipeline.jl` alias `"1cmt_fo" => "1cmt_oral_Ffix"` ; les deux modèles
portent `KA` (`1cmt_oral_Ffix` = [KA, CL, V], `1cmt_fo_mm_Ffix` = [KA, Vmax, Km, V]) ; et
`m7_reloop.jl` les APPARIE comme le couple linéaire/MM d'une même structure. Le nom diffère par
l'ÉLIMINATION. Séparés, le treillis paraît NON factoriel — 10 paires pour 16 structures — et une
factorisation n'y est pas définie ; unifiés, c'est 4 × 2 × 2 = 16.
`test/axes_du_treillis.jl` compare cette fonction à celle du Python sur les seize noms : une
troisième implémentation de la même règle ne vaut que surveillée.
"""
function _m2_decomposer(nom::AbstractString)
    n = String(nom)
    cpt = startswith(n, "2cmt") ? "2cmt" : "1cmt"
    elim = (occursin("_mm_", n) || endswith(n, "_mm")) ? "mm" : "lineaire"
    m = match(r"^\dcmt_([a-z]+?)(?:_mm)?_Ffix(?:_n\d+)?$", n)
    abso = m === nothing ? "?" : String(m.captures[1])
    (abso == "fo" || abso == "oral") && (abso = "premier_ordre")
    return (cpt, abso, elim)
end

"""
    _m2_sonde_eta_km(engine, nm, subjects, init, opts, f, s) -> (fit, enregistrement)

UN ajustement de plus, avec η sur `Km`, pour un candidat MM — retenu SEULEMENT s'il CONVERGE et
améliore le BIC à structure fixe. Décision du propriétaire via O (gel du 2026-11-02).

POURQUOI LE FILTRE DE CONVERGENCE N'EST PAS DÉCORATIF. `adapter.jl` ne met PAS d'η sur `Km` par
défaut, et la mesure qui l'a décidé est sévère : à 4 graines par structure, η_Km libre donne des RSE
de 59,5 %, 5 444,3 % et 78 647,1 % contre 48,3 %, 160,8 % et 416,4 % sans — et la convergence tombe
à **7/16 contre 15/16**. `Km` individuel n'est quasiment jamais estimable : population et individus
s'échangent la valeur le long d'une crête que ni le solveur, ni le MCMC, ni l'étape M ne touchent.
La sonde s'attend donc à ÉCHOUER le plus souvent, et c'est le résultat normal, pas une panne.

⚠️ LE BIAIS QU'ELLE INTRODUIT, DÉCLARÉ ET ACCEPTÉ (O, 2026-11-02). Un candidat MM se voit offrir le
MEILLEUR de deux modèles EMBOÎTÉS — dont l'un a un ω de plus, que le BIC facture — là où un candidat
sans Km n'en a qu'un. C'est l'optimisme ordinaire de toute sélection de modèle, celui que M4 fait
déjà pour l'IIV ; ce qui est particulier ici, c'est qu'il n'est offert QU'AUX candidats MM, et c'est
ce déséquilibre qu'on déclare. La convergence à 7/16 le borne. L'enregistrement par candidat permet
de le voir plutôt que de le supposer.
"""
function _m2_sonde_eta_km(engine, nm::AbstractString, subjects, init, opts, f, s::ModelState;
                          ajusteur=nothing)
    rec = Dict{String,Any}("candidat" => String(nm), "tentee" => false, "retenue" => false)
    (f === nothing || !isfinite(f.bic)) && return (f, rec)
    occursin("_mm", String(nm)) || return (f, rec)          # pas de Km : règle vide
    i = findfirst(==("Km"), f.param_names)
    i === nothing && return (f, rec)
    length(f.iiv_mask) == length(f.param_names) || return (f, rec)
    f.iiv_mask[i] && return (f, rec)                        # η_Km déjà posé : rien à sonder
    masque = copy(f.iiv_mask); masque[i] = true
    rec["tentee"] = true
    rec["bic_sans_eta_km"] = f.bic
    t0 = time()
    # `ajusteur` n'existe QUE pour épingler la RÈGLE DE RÉTENTION sans payer un optimiseur : ce qui
    # doit être témoigné ici est « convergé ET meilleur BIC, sinon on garde l'ancien », pas la
    # qualité d'un ajustement. Défaut `nothing` = le vrai moteur, donc aucun appelant ne change.
    # ⚠️ `engine_fit` NE PREND PAS DE KWARG `fichier` : il veut `source_dataset` /
    # `source_dv_scale` à plat, donc le namedtuple SPLATTÉ. Le `fichier=` est l'idiome de
    # `fit_with_iiv_ladder` (lignes 579 et 590), recopié ici sur la signature du moteur : la sonde
    # levait un `MethodError(Core.kwcall)` à CHAQUE appel. Mesuré le 2026-11-03 sur la campagne
    # v1.6.4 — 12 tentatives sur les quatre bras, 12 échecs, `candidats_evalues = 0` —, invisible
    # au témoin parce que ses six cas injectent `ajusteur=` et n'exercent jamais cette branche.
    # ⚠️ ET LE CALCUL RESTE DANS LA BRANCHE. Sorti du ternaire (ma première version, 03/11), il
    # s'évaluait AUSSI quand un `ajusteur` est injecté — où `engine` vaut `nothing` et n'a aucune
    # méthode `fichier_source_kw` : quatre cas de ce fichier passaient de PASS à ERROR.
    # ET L'ÉCHÉANCE EST ARMÉE, au même budget par candidat que les autres : la sonde appelle
    # `engine_fit` directement, donc sans l'horloge de `fit_with_iiv_ladder`. Non armée, elle
    # offrait un ajustement SANS PLAFOND dans un étage qui en a un partout ailleurs.
    _budget_km = ajusteur === nothing ? _fit_budget_seconds() : 0.0
    _budget_km > 0 && set_fit_deadline!(_budget_km)
    fk = try
        ajusteur === nothing ?
            engine_fit(engine, nm, subjects, init; opts=opts, iiv_mask=masque,
                       _m2_fichier_kw(engine, s)...) :
            ajusteur(nm, masque)
    catch err
        rec["erreur"] = string(err)
        nothing
    end
    _tronque_km = _budget_km > 0 && fit_deadline_expired()
    set_fit_deadline!(0)
    rec["duree_s"] = round(time() - t0, digits=1)
    rec["budget_s"] = _budget_km
    # Les trois états séparés : coupé n'est pas échoué, et un BIC tronqué n'est pas comparable.
    if _tronque_km
        rec["coupe"] = true
        rec["motif"] = "NON ÉVALUÉE dans le budget par candidat ($(round(Int, _budget_km)) s) — " *
                       "un BIC tronqué n'est pas comparable à celui d'une optimisation convergée"
        noter_candidat!("M2_eta_km"; coupe=true, echec=false, budget_arme=true)
        return (f, rec)
    end
    # ⚠️ L'ÉCHÉANCE EST ARMÉE DEPUIS LE 2026-11-03 (décision du couloir O après la campagne
    # v1.6.4), au même budget par candidat que le reste de M2. Ce commentaire disait l'inverse et
    # préférait MESURER avant de décider : la mesure est tombée, et elle a tranché deux fois. La
    # sonde n'avait jamais abouti un seul ajustement sur données réelles (12 sur 12 en échec), donc
    # le « on verra ce qu'elle décide » n'avait aucun contenu ; et un appel non plafonné dans un
    # étage qui plafonne partout ailleurs est ce qui avait coûté 28 h de nœud. `budget_arme` suit
    # désormais le budget réel, de sorte qu'un « 0 coupé » se lise comme une horloge qui n'a pas
    # mordu — et non comme une horloge absente.
    noter_candidat!("M2_eta_km"; coupe=false, echec=(fk === nothing), budget_arme=(_budget_km > 0))
    if fk === nothing
        rec["motif"] = "ajustement avec η_Km échoué"
        return (f, rec)
    end
    rec["converge"] = fk.converged
    rec["bic_avec_eta_km"] = isfinite(fk.bic) ? fk.bic : nothing
    rec["delta_bic_emboite"] = isfinite(fk.bic) ? round(fk.bic - f.bic, digits=3) : nothing
    if !fk.converged
        rec["motif"] = "non convergé — c'est le cas ATTENDU (7/16 mesuré)"
        return (f, rec)
    end
    if !(isfinite(fk.bic) && fk.bic < f.bic)
        rec["motif"] = "convergé mais n'améliore pas le BIC"
        return (f, rec)
    end
    rec["retenue"] = true
    rec["motif"] = "convergé ET améliore le BIC : η_Km retenu"
    return (fk, rec)
end

"""Dit l'issue de la sonde — TOUTES les issues, pas seulement la victoire.

⚠️ Écrite pour ne parler qu'en cas de RÉTENTION, la sonde était MUETTE sur son issue la plus
fréquente : « ran and lost » devenait indistinguable de « n'a pas tourné ». Mesuré le 2026-11-02 sur
son propre témoin de bout en bout — le journal ne portait aucune trace de la sonde, et le point de
reprise M2 n'ayant pas été écrit (job tué par sa limite de temps), rien sur le disque ne permettait
de dire si elle avait tourné. C'est la discipline des trois états, que j'applique au code des autres
et que j'avais manquée dans le mien : l'ÉCHEC ATTENDU est précisément celui qu'il faut voir, puisque
`adapter.jl` le mesure à 9 fois sur 16."""
function _m2_dire_sonde_eta_km(rec::Dict{String,Any})
    get(rec, "tentee", false) || return
    etat = get(rec, "retenue", false) ? "RETENU" : "écarté"
    println("[M2] ", get(rec, "candidat", "?"), " : η_Km ", etat,
            " · ", get(rec, "motif", "?"),
            " · ΔBIC ", something(get(rec, "delta_bic_emboite", nothing), "n/a"),
            " · ", get(rec, "duree_s", "?"), " s")
    flush(stdout)
end

"""
    _m2_produit(loi, p_elim) -> Union{Dict{String,Float64},Nothing}

Le PRODUIT de la conception factorisée, isolé de tout appel extérieur pour être épinglable :
`P(s) ∝ marge_politique(compartiments(s), absorption(s)) × p_elim(élimination(s))`, renormalisé.

Rend `nothing` si la masse totale n'est pas finie et strictement positive — un produit dégénéré se
REFUSE, il ne se rattrape pas par un uniforme qui aurait l'air d'une loi.

⚠️ La marginale se prend sur la loi REÇUE, pas sur les seize structures du treillis : la politique
peut n'en noter qu'une partie, et sommer sur des clés absentes mettrait de la masse là où elle n'a
rien dit."""
function _m2_produit(loi::Dict{String,Float64}, p_elim::Dict{String,Float64})
    marge = Dict{Tuple{String,String},Float64}()
    for (nm, p) in loi
        cpt, ab, _ = _m2_decomposer(nm)
        cle = (cpt, ab)
        marge[cle] = get(marge, cle, 0.0) + p
    end
    out = Dict{String,Float64}()
    for (nm, _) in loi
        cpt, ab, el = _m2_decomposer(nm)
        out[nm] = get(marge, (cpt, ab), 0.0) * get(p_elim, el, 0.0)
    end
    tot = sum(values(out))
    (isfinite(tot) && tot > 0) || return nothing
    for k in keys(out); out[k] /= tot; end
    return out
end

"""Remplace la MARGE élimination de la loi de la politique par celle du classeur dédié.

`P(structure) ∝ P_politique(compartiments, absorption) × P_élimination(élim)`, renormalisé.

La politique n'est pas réentraînée : on ne lit que sa marginale. Si le classeur refuse — traits
d'exposition absents de la ligne, modèle introuvable — la loi de la politique est rendue INCHANGÉE
et l'origine le dit. Un refus explicite vaut mieux qu'un produit calculé sur des sentinelles : la
pente de l'exposition vaut 0,63 en médiane sur les MM contre 0,016 sur les linéaires, donc une
sentinelle ne dirait pas « je ne sais pas » mais « linéaire », très fort."""
function _m2_factoriser(loi::Dict{String,Float64}, csvp::String, profp::String, respp::String,
                        outdir::String, python_exe::String)
    isempty(loi) && return (loi, "repair_policy")
    pont = joinpath(@isdefined(PB_BRIDGES) ? PB_BRIDGES : joinpath(@__DIR__, "..", "..", "bridges"),
                    "xgb_elimination_bridge.py")
    isfile(pont) || return (loi, "repair_policy_sans_classeur_elim")
    rep = joinpath(outdir, "M2_elimination_response.json")
    try
        cmd = isfile(profp) ?
            `$python_exe $pont --candidates $csvp --profile $profp --response $rep` :
            `$python_exe $pont --candidates $csvp --response $rep`
        run(cmd)
    catch err
        @warn "M2 : classeur d'élimination injoignable — la politique seule décide" err
        return (loi, "repair_policy_classeur_injoignable")
    end
    isfile(rep) || return (loi, "repair_policy_classeur_sans_reponse")
    rr = try JSON3.read(read(rep, String)) catch; nothing end
    rr === nothing && return (loi, "repair_policy_classeur_json_illisible")
    if String(get(rr, :status, "error")) != "ok"
        @info "M2 : classeur d'élimination indisponible — la politique seule décide" statut=String(get(rr, :status, "?")) note=String(get(rr, :note, ""))
        return (loi, "repair_policy_classeur_" * String(get(rr, :status, "inconnu")))
    end
    lg = get(rr, :rows, [])
    isempty(lg) && return (loi, "repair_policy_classeur_sans_lignes")
    pe = get(first(lg), :proba, Dict())
    p_elim = Dict{String,Float64}(String(k) => Float64(v) for (k, v) in pairs(pe))
    (haskey(p_elim, "lineaire") && haskey(p_elim, "mm")) ||
        return (loi, "repair_policy_classeur_classes_inattendues")

    out = _m2_produit(loi, p_elim)
    out === nothing && return (loi, "repair_policy_produit_degenere")
    println("[M2] loi FACTORISÉE : politique (compartiments × absorption) × classeur d'élimination ",
            "(linéaire ", round(p_elim["lineaire"], digits=4), " · MM ",
            round(p_elim["mm"], digits=4), ")")
    return (out, "repair_policy_factorise")
end

"""
    _m2_next_unvisited(probs, visites, disponibles) -> Union{String,Nothing}

Structure suivante à ajuster : la mieux notée par la politique PARMI CELLES QUI RESTENT.

Trois règles, chacune payée par une mesure :

1. **Ne jamais reproposer ce qui a été ajusté.** Sans mémoire des visites, 130 jeux sur 320
   partaient en cycle et l'exactitude y tombait à 0,138 contre 0,505. La politique note un
   ajustement, pas un historique : c'est à l'appelant de tenir la liste.
2. **Ne jamais sortir du treillis disponible.** La politique note les seize structures ; M1 en
   a peut-être écarté certaines comme non calculables sur ces données. En proposer une ferait
   échouer l'ajustement suivant sans raison lisible dans le journal.
3. **Départager les ex æquo par l'ordre de M1.** Une structure absente de `probs` reçoit `-Inf`
   et non zéro : si la politique est indisponible, TOUTES le sont, et l'ordre de M1 décide seul.
   C'est le repli qu'on veut — perdre la priorisation, jamais un candidat.

Rend `nothing` quand le treillis est épuisé : la boucle s'arrête, elle ne recommence pas.
"""
function _m2_next_unvisited(probs::AbstractDict, visites, disponibles)
    vus = Set(String(v) for v in visites)
    reste = [String(nm) for nm in disponibles if !(String(nm) in vus)]
    isempty(reste) && return nothing
    # `rang` : la position dans l'ordre de M1, qui tranche à note égale (et donc partout quand la
    # politique est muette). Négatif parce qu'on maximise.
    rang = Dict(nm => -i for (i, nm) in enumerate(reste))
    return argmax(nm -> (Float64(get(probs, nm, -Inf)), rang[nm]), reste)
end

"""
    _m2_arbitre(pool, sel, bic_winner, runner_up, adj, adj_status) -> (sel, runner_up, basis, pick, dbic)

L'arbitrage entre le choix BIC (`sel`, déjà départagé par le gate dans la fenêtre d'égalité) et le
choix de l'adjudicateur (`adj` : structure → score). L'adjudicateur ne choisit que parmi les candidats
RÉELLEMENT ajustés — et, comme le gate, il n'arbitre que DANS LA FENÊTRE D'ÉGALITÉ `BIC_TIE_TOL`.
Hors de cette fenêtre le BIC a tranché, et un score appris ne renverse pas une différence de
vraisemblance.

Mesuré (roadmap §3, 08-28, 480 groupes KB v8) : « BIC des visitées » 0,4313 exact contre 0,4042
pour le score propre du fit — la règle qui décidait ici sans fenêtre. Et sur la v15, en une journée :
`sim_1cmt_iv_cov`, l'adjudicateur retient `1cmt_zero_mm` (−1432,0) contre `1cmt_zero` (−1445,8, la
vérité linéaire) ; `sim_2cmt_lag_cov`, il retient `2cmt_lag_mm` (−3980,1, RSE 78 %) contre
`2cmt_lag` (−4001,6, RSE 17 %, la vérité). Deux vérités perdues à 13,8 et 21,5 points, et M7 les
confirmait. Son choix reste TRACÉ (`adjudicator_pick`, `adjudicator_dbic_vs_bic_pick`) : le Pilier C
peut le lire, il ne peut plus le subir."""
function _m2_arbitre(pool, sel, bic_winner, runner_up, adj::AbstractDict, adj_status::AbstractString)
    basis = "bic"; pick = ""; dbic = NaN
    notes = [c.mname for c in pool if isfinite(Float64(get(adj, c.mname, NaN)))]
    if adj_status == "ok" && !isempty(notes)
        # Un adjudicateur qui n'a noté AUCUN candidat du pool n'est pas « d'accord avec le BIC » :
        # il s'est tu, et le repli le dit.
        best = argmax(k -> Float64(get(adj, k, -Inf)), notes)
        pick = String(best)
        if best != sel.mname
            i = findfirst(c -> c.mname == best, pool)
            if i !== nothing
                dbic = pool[i].bic - bic_winner.bic
                if dbic <= BIC_TIE_TOL
                    runner_up = sel; sel = pool[i]; basis = "adjudicator"
                    @info "M2 : l'adjudicateur départage dans la fenêtre d'égalité" retenu=best bic_pick=bic_winner.mname Δbic=round(dbic, digits=2)
                else
                    basis = "bic_adjudicator_overruled"
                    @info "M2 : l'adjudicateur voulait écarter le choix BIC hors de la fenêtre d'égalité — le BIC tient" voulu=best retenu=sel.mname Δbic=round(dbic, digits=2) fenetre=BIC_TIE_TOL
                end
            end
        else
            basis = "adjudicator_agrees_bic"
        end
    else
        basis = adj_status == "disabled" ? "bic" : "bic_fallback"
    end
    return sel, runner_up, basis, pick, dbic
end

"""Les kwargs « fichier » de M2, avec la forme d'erreur quand elle est IMPOSÉE.

`fichier_source_kw` ne porte que le jeu et son échelle. Sous `--residual-error`, la forme est
décidée avant toute étape et doit accompagner CHAQUE ajustement de criblage : sinon M2 compare
seize BIC sous `combined` pour retenir un modèle d'une autre erreur. Quand l'origine n'est pas
`imposed`, rien n'est ajouté et le moteur garde son défaut — c'est le criblage normal, où la forme
n'est pas encore tranchée."""
function _m2_fichier_kw(engine, s::ModelState)
    base = fichier_source_kw(engine, s.dataset, s.dv_scale)
    lowercase(strip(s.residual_error_origin)) == "imposed" || return base
    return merge(base, (residual_error=Symbol(lowercase(strip(s.residual_error))),))
end

"""M2 — ajuste les candidats dans l'ordre de M1, puis tranche."""
function run_m2(s::ModelState, subjects; opts, engine::PKEngine=engine_from_name(s.engine),
                python_exe::String="python", budget::Int=-1)
    isempty(s.proposer_ranking) &&
        error("M2 : aucun candidat — M1 doit avoir tourné (et au moins une structure être disponible)")
    # ⚠️ UN BUDGET NON DÉCLARÉ EST REFUSÉ. Le défaut était **0**, que ce même étage lit comme le
    # BALAYAGE EXHAUSTIF — un mode de DÉVELOPPEMENT qui vaut 43 à 96 % du temps de calcul du pilier.
    # Un appelant qui ne disait rien obtenait donc le mode le plus cher en croyant obtenir la
    # méthode. Mesuré le 2026-10-13 : la base AADAPT y a perdu **14 h 40** sans finir M2, et la
    # répétition générale APOD a tourné en exhaustif (1,4 h par run IV, 5,6 h par run oral).
    # ⚠️ ET C'EST MOI QUI AI CONSEILLÉ « laisse le défaut pour la boucle séquentielle » : le conseil
    # supposait l'inverse de ce que le code fait. D'où un refus et non un nouveau défaut — un défaut,
    # quel qu'il soit, laisse l'appelant croire qu'il a choisi.
    budget >= 0 || error(
        "M2 : BUDGET NON DÉCLARÉ. `budget = 0` signifie ici le balayage EXHAUSTIF des " *
        "$(length(s.proposer_ranking)) candidats, un mode de DÉVELOPPEMENT à 43–96 % du temps du " *
        "pilier ; un budget > 0 est la BOUCLE SÉQUENTIELLE, qui est la méthode (0,4313 d'exactitude " *
        "pour 3,17 ajustements contre 0,3833 pour le minimum de BIC sur les seize, cinq fois plus " *
        "cher). Les deux sont légitimes et ne se devinent pas : passer `--budget 5` pour la boucle, " *
        "ou `--budget 0` pour demander l'exhaustif EXPRÈS.")

    init_ov = try auto_init_natural(subjects) catch; Dict{String,Float64}() end
    # L'ANCRE DE VOLUME du 2-cmt vient du fit 1-cmt de M0, jamais du Vz de la NCA (mesuré : Vz≈96
    # contre V≈988, ce qui écrasait V1 sous la vérité).
    ref_v = get(s.nca, "V_from_base_fit", get(s.nca, "V", NaN))
    if isfinite(ref_v) && ref_v > 0
        init_ov = merge(init_ov, Dict("V1" => max(0.65 * ref_v, get(init_ov, "V1", 0.0)),
                                      "V2" => max(0.45 * ref_v, get(init_ov, "V2", 0.0))))
    end

    # ── BUDGET : une troncature, et elle doit se VOIR ──────────────────────────
    # `budget > 0` réintroduit exactement la troncature top-k que le §2 du roadmap désigne comme le
    # mécanisme le plus coûteux de l'étage structure : avec une vérité-dans-le-top-3 mesurée à 0,36,
    # tronquer retire la vraie structure 2 fois sur 3. Ce n'est pas interdit — on peut vouloir
    # borner le calcul — mais l'état doit dire que l'espace a été AMPUTÉ, sinon un lecteur en aval
    # (le Pilier C, ou nous-mêmes dans six mois) croira que les 16 structures ont été examinées.
    tous = s.proposer_ranking
    # `budget > 0` : BOUCLE SÉQUENTIELLE — la politique choisit le CHEMIN, le BIC arbitre les
    # finalistes. `budget = 0` (ou ≥ 16) : balayage exhaustif, un MODE DE DÉVELOPPEMENT, qui
    # représente 43 à 96 % du temps de calcul du pilier.
    #
    # Mesuré sur le KB v8 (480 groupes) : la boucle donne 0,4313 d'exactitude exacte et 0,6042
    # d'acceptable pour 3,17 ajustements, contre 0,3833 pour le minimum de BIC sur les seize —
    # meilleure ET cinq fois moins chère. Ablations : chemin aléatoire 0,2354, ordre du treillis
    # 0,1562. Le chemin n'est donc pas un détail, c'est ce que la politique apporte.
    boucle = budget > 0 && budget < length(tous)
    ordre = tous
    cands = NamedTuple[]; rows = NamedTuple[]; iiv_levels = Dict{String,String}()
    # L'ajustement de chaque candidat AVANT sa sonde η_Km, quand la sonde a été retenue. C'est ce
    # qui rend la règle (b) gratuite : revenir en arrière ne demande aucun ré-ajustement.
    fits_sans_km = Dict{String,Any}()
    # Les candidats que le BUDGET a tronqués : ni retenus, ni échoués, ni muets.
    tronques = NamedTuple[]
    # ⚠️ LA LIMITE EST ENREGISTRÉE ICI, PAS RELUE À L'EXPORT. C'est la leçon de `n_transit` :
    # M10 tourne souvent dans un AUTRE process, où `PKDT_B_FIT_BUDGET_S` peut valoir autre chose
    # — ou rien. Relire l'environnement à l'export étiquetterait le run avec une limite qui n'est
    # pas celle qui l'a produit. 0 signifie ILLIMITÉ, et c'est une valeur, pas une absence.
    # ⚠️ ET ELLE VA DANS `verification`, PAS DANS `diagnostics` : mesuré le 2026-10-17, la ligne
    # `appliquer_diagnostics!` de la fin de cet étage REMPLACE le dict entier,
    # donc toute clé posée avant y est EFFACÉE. C'est déjà le sort de `m2_chemin`, absent des cinq
    # états lus sur disque. Et on ne peut pas y fusionner : ce dict EST la ligne de
    # caractéristiques que XGBoost consomme, et le modèle est entraîné sur un jeu de colonnes donné.
    s.verification["m2_budget_par_candidat_s"] = _fit_budget_seconds()

    # ── `--iiv KA,CL` : LE MASQUE D'IIV EST IMPOSÉ, PAS DÉCOUVERT ───────────────────────────────
    # Lu dans `verification`, comme `m2_structure_imposee` : seul l'ÉTAT franchit la frontière entre
    # deux étages, puisque `run_stage.jl` lance un étage PAR PROCESS. Les noms sont ceux de la
    # structure PUBLIÉE ; `masque_iiv_depuis_noms` les projette sur chaque candidat, et un candidat
    # qu'ils ne touchent pas n'est pas ajusté (il ne porterait pas la spécification).
    _iiv_imp = let v = get(s.verification, "iiv_imposee", nothing)
        v === nothing ? String[] :
        v isa AbstractString ? [String(strip(x)) for x in split(v, ",") if !isempty(strip(x))] :
        [String(x) for x in v]
    end
    isempty(_iiv_imp) || (s.verification["m2_iiv_imposee_noms"] = copy(_iiv_imp))

    # ── UN CANDIDAT ET SA LIGNE DE TABLE, CONSTRUITS EN UN SEUL ENDROIT ─────────────────────────
    # Extrait de `ajuster!` pour la RÈGLE (b) de v1.6.6, qui doit pouvoir REFAIRE l'un et l'autre à
    # partir de l'ajustement SANS η_Km. Si deux endroits les construisaient, la ligne de
    # `M2_candidates.csv` et le candidat de l'arbitrage pourraient dire deux choses différentes —
    # et c'est précisément en LISANT cette table que la bascule de structure d'apod_drug_08 a pu
    # être établie le 2026-11-03 : une table qui ne décrit plus l'arbitrage ne vaut rien.
    #
    # ── LIGNE 9 (a) : L'ADMISSIBILITÉ DE CHAQUE CANDIDAT, LUE SUR SA LIGNE DE TRAITS ─────
    # Même geste qu'en M5 (`ligne = fit_feature_row_engine(...)` puis `admissibilite(ligne)`) :
    # un seul endroit décide ce qui est admissible, et les deux étages l'appellent. Le verdict
    # est calculé POUR CHAQUE candidat, pas seulement pour le retenu — sans cela la décision ne
    # se relit pas, et c'est la leçon que la table de M5 a coûtée.
    #
    # ── L'OFV À CÔTÉ DU BIC DANS LA LIGNE, ET IL N'Y ÉTAIT PAS ──────────────────────────────
    # Suggestion du couloir A (31/10), et c'est un contrôle GRATUIT : quand une structure EMBOÎTE
    # une autre (2cmt ⊃ 1cmt par Q→0, lag ⊃ oral par TLAG→0), l'optimum de la riche ne peut pas
    # avoir un OFV PIRE que celui de la réduite. Une violation n'est pas un verdict de modèle :
    # c'est un optimum MANQUÉ, et elle se lit sans rien relancer. La borne porte sur l'OFV, PAS sur
    # le BIC, dont la pénalité dépend du nombre de paramètres — qui diffère justement entre les deux
    # membres de la paire. Sans cette colonne, le contrôle est inapplicable depuis la table.
    # `bic_arbitrage` : le BIC sur lequel l'arbitrage porte, quand il DIFFÈRE de celui de
    # l'ajustement — c'est-à-dire pour le candidat transit dont la longueur a été cherchée et qui
    # paie `+1 × log(nobs)`. Il est un ARGUMENT plutôt qu'un `merge` au site d'appel, et c'est
    # délibéré : un `push!(rows, merge(ligne, (bic = …,)))` fait DEUX endroits où une ligne se
    # construit, et le témoin de schéma (`tests/test_pillar_b_m2_schema_uniforme.py`) a justement
    # rougi sur ce merge en le lisant comme une ligne à deux champs. Un seul producteur, un seul
    # littéral de tuple.
    function _candidat_et_ligne(nm::AbstractString, f, level::AbstractString; bic_arbitrage=nothing)
        m = PK_MODELS[nm]
        cm = empty_covmodel_g(length(subjects))
        sc = scorecard_engine(subjects, m, f, cm; dbic=NaN)
        core = core_max_rse_engine(m, f)
        vpc = try vpc_coverage_engine(subjects, m, f, cm; level=0.90, seed=opts.seed) catch; NaN end
        ligne_adm = fit_feature_row_engine(subjects, m, f, cm)
        v_adm = admissibilite(ligne_adm)
        # `bic_brut` existe sur TOUT candidat et vaut `bic` par defaut. Il n'est different que pour
        # le candidat transit dont la LONGUEUR a ete cherchee avant l'arbitrage, qui paie
        # +1 × log(nobs) dans `bic` (regle du proprietaire, 02/11, etendue le 04/11) : un champ
        # present sur certains candidats seulement est le defaut mesure le 2026-10-04, ou
        # `concentration_units` n'etait pose que par un producteur sur deux.
        _bic_arb = bic_arbitrage === nothing ? f.bic : Float64(bic_arbitrage)
        c = (mname=nm, m=m, res=f.native, bic=_bic_arb, bic_brut=f.bic, rse=sc["max_rse_pct"],
             bic_interpretable=_bic_interpretable(f),
             core_rse=core, iwres=sc["iwres_frac_within_2"], vpc=vpc,
             converged=f.converged, fit=f, iiv_level=level,
             ligne_adm=ligne_adm, adm=v_adm)
        ligne = (model=nm, status=f.converged ? "convergé" : "non convergé",
                 bic=round(_bic_arb, digits=2), bic_brut=round(f.bic, digits=2),
                 ofv=round(f.ofv, digits=2), iiv_level=level,
                 core_rse=core === missing ? NaN : round(core, digits=1),
                 iwres=round(sc["iwres_frac_within_2"], digits=3),
                 vpc=isfinite(vpc) ? round(vpc, digits=3) : NaN, converged=f.converged,
                 admissible=v_adm.admissible, motifs=join(v_adm.motifs, " · "))
        return (c, ligne)
    end

    """Ajuste UNE structure et enregistre tout ce qui en découle. Rend le candidat, ou `nothing`."""
    function ajuster!(nm::AbstractString; fit_pret=nothing, niveau_pret::String="full",
                      init=nothing)
        # M2 relit le FICHIER comme M3+ (2026-10-02). Sans cela, la décision de STRUCTURE se prenait sur
        # le régime résumé : sur vancomycine, l'égalité 1-cmt/2-cmt (3,1 points) devenait une décision
        # de 23,9 points (docs/pillar_b_measurements/m2_deux_lectures_2026-10-02.json).
        # ⚠️ UNE FORME D'ERREUR IMPOSÉE DOIT ARRIVER JUSQU'ICI. M2 ajuste AVANT que M5 ne choisisse,
        # donc il employait `combined`, le défaut du moteur — ce qui est le bon comportement en
        # criblage, puisque personne n'a encore tranché. Mais sous `--residual-error`, la forme EST
        # tranchée : cribler seize structures sous `combined` pour retenir ensuite un modèle
        # `proportional` compare des BIC qui ne portent pas l'erreur du modèle final, et la décision
        # de structure se prend alors sous une erreur que la campagne a explicitement écartée.
        # Projection du masque imposé SUR CE CANDIDAT. Un masque nommé pour la structure publiée
        # ne nomme pas les paramètres des quinze autres : `{CL, V1}` n'a pas de `V1` sur un
        # `1cmt_iv`, dont le volume s'appelle `V`.
        _masque_cand = nothing
        if !isempty(_iiv_imp)
            _mk, _ret, _ = masque_iiv_depuis_noms(PK_MODELS[nm], _iiv_imp)
            if isempty(_ret)
                # Un faux nu ne distingue pas « jugé et rejeté » de « jamais ajusté » : le motif le dit.
                push!(rows, (model=nm, status="iiv_imposee_sans_projection",
                             bic=NaN, bic_brut=NaN, ofv=NaN, iiv_level="-", core_rse=NaN,
                             iwres=NaN, vpc=NaN,
                             converged=false, admissible=false,
                             motifs="NON AJUSTÉ — le masque d'IIV imposé ($(join(_iiv_imp, ", "))) ne " *
                                    "nomme aucun paramètre de cette structure " *
                                    "($(join(PK_MODELS[nm].params, ", "))) ; aucune admissibilité calculée"))
                push!(get!(s.verification, "m2_iiv_imposee_sans_projection", String[]), nm)
                return nothing
            end
            _masque_cand = _mk
        end
        _t_cand = time()
        # `init` : l'init de CE candidat, quand l'appelant en impose un — le θ d'un ajustement relu
        # du journal, qu'on doit repayer. Vide = l'init de l'étage, le comportement de toujours.
        _init_cand = init === nothing ? init_ov : init
        # `fit_pret` : un ajustement DÉJÀ PAYÉ par un autre chemin (la recherche de longueur de
        # chaîne). Le refaire ici coûterait un ajustement complet pour reconstruire des
        # diagnostics qu'on peut calculer sur celui qu'on a — et un second ajustement à graine
        # identique n'est pas garanti identique, donc le pool porterait un BIC différent de celui
        # sur lequel la décision a été prise.
        f, level, trace = fit_pret !== nothing ? (fit_pret, niveau_pret, "ajustement fourni") :
            fit_with_iiv_ladder(engine, nm, subjects, _init_cand; opts=opts,
                                fichier=_m2_fichier_kw(engine, s), iiv_impose=_masque_cand)
        # ── LA REPRISE D'UN CANDIDAT COUPÉ, À BUDGET FIXE DE 4 H (`budget_de_reprise`, iiv_ladder.jl) ──
        # Une seule, et ÉCRITE : sans elle, l'horloge excluait le MM en silence (O, 31/10).
        _b1 = _fit_budget_seconds(); _b2 = budget_de_reprise(_b1); _dt_1 = time() - _t_cand
        _repris = false
        if fit_pret === nothing && _M2_TRONQUE_PAR_BUDGET[] && _b2 > 0
            _repris = true
            println("[M2] candidat ", nm, " : coupé par l'horloge après ", round(Int, _dt_1),
                    " s (budget ", round(Int, _b1), " s) — REPRISE avec ", round(Int, _b2), " s")
            flush(stdout)
            f, level, trace = fit_with_iiv_ladder(engine, nm, subjects, _init_cand; opts=opts,
                                                  fichier=_m2_fichier_kw(engine, s), budget_s=_b2,
                                                  iiv_impose=_masque_cand)
            push!(get!(s.verification, "m2_reprises", Dict{String,Any}[]),
                  Dict{String,Any}("candidat" => nm, "budget_s" => _b1, "budget_reprise_s" => _b2,
                                   "duree_1_s" => round(_dt_1, digits=1),
                                   "duree_reprise_s" => round(time() - _t_cand - _dt_1, digits=1),
                                   "encore_coupe" => _M2_TRONQUE_PAR_BUDGET[]))
        end
        # ── L'ISSUE DU CANDIDAT ENTRE DANS LE COMPTE PAR ÉTAGE ──────────────────────────────────
        # M2 arme son échéance lui-même, dans `fit_with_iiv_ladder` : il ne peut donc pas passer par
        # `ajuster_candidat` sans l'armer deux fois, et c'est pourquoi il était ABSENT de
        # `candidats_par_etage` — mesuré sur trois manifestes le 2026-11-02, où seuls M3/M4/M5/M6
        # figuraient, tous à « 0 coupé ». On note donc l'issue FINALE, après la reprise : un candidat
        # coupé puis récupéré par la reprise a bien été ÉVALUÉ, et le compter coupé serait faux.
        # `fit_pret` ne compte pas — aucun ajustement n'a été payé ici.
        # `_b1` est le budget LU juste au-dessus : s'il est nul, aucune horloge n'a été armée et
        # le « 0 coupé » de cet étage ne dit rien d'elle. Omettre `budget_arme` ici laissait le
        # défaut `true` — donc un étage SANS budget annonçait « 0 coupé sous horloge ».
        fit_pret === nothing &&
            noter_candidat!("M2"; coupe=_M2_TRONQUE_PAR_BUDGET[], echec=(f === nothing),
                            budget_arme=(_b1 > 0), repris=_repris)
        # ── CORRECTION 2 : la règle `full_km_si_converge`, appliquée à TOUS les candidats ────────
        # Vide pour ceux qui n'ont pas de Km, donc l'étiquette est la même pour tous : c'est ce qui
        # garde le pool comparable AU SENS DE LA RÈGLE, et non au sens d'un compte d'η.
        # ⚠️ L'AJUSTEMENT D'AVANT LA SONDE EST GARDÉ. La règle (b) de v1.6.6 (décision d'O,
        # 2026-11-03) le REMET quand une sonde de la même arbitrage a été coupée : sans lui, le
        # seul moyen de revenir en arrière serait de ré-ajuster, c'est-à-dire de payer un
        # ajustement pour défaire une décision — et la règle doit coûter ZÉRO ajustement.
        _f_avant_km = f
        # La sonde réajuste LE MÊME candidat : elle part donc du même init que lui — y compris
        # l'init imposé d'un repaiement depuis le journal. Lui laisser `init_ov` ferait partir la
        # sonde d'un point que l'ajustement qu'elle corrige n'a pas employé.
        f, _rec_km = _m2_sonde_eta_km(engine, nm, subjects, _init_cand, opts, f, s)
        _m2_dire_sonde_eta_km(_rec_km)
        # `applique` existe sur TOUTE ligne, y compris celles qui n'ont pas tenté : un consommateur
        # qui compte les applications ne doit pas avoir à distinguer une clé absente d'un faux.
        _rec_km["applique"] = get(_rec_km, "retenue", false) === true
        get(_rec_km, "retenue", false) === true && (fits_sans_km[String(nm)] = _f_avant_km)
        push!(get!(s.verification, "m2_eta_km", Dict{String,Any}[]), _rec_km)
        level = level == "full" ? "full_km_si_converge" : level
        _dt_cand = time() - _t_cand
        # ── UN CANDIDAT TRONQUÉ N'EST NI RETENU NI ÉCARTÉ EN SILENCE ────────────────────────
        # Il était jusqu'ici indistinguable d'un ÉCHEC : les deux rendaient « échec ». Ce sont
        # deux choses OPPOSÉES — l'un n'a pas été évalué, l'autre l'a été et a échoué —, et les
        # confondre fait lire « la meilleure des 16 » là où on a « la meilleure des ÉVALUÉES ».
        # ⚠️ ET IL SORT DE L'ARBITRAGE DU BIC, MÊME S'IL A RENDU UN AJUSTEMENT. Le BIC d'une
        # optimisation TRONQUÉE n'est pas comparable à celui d'une convergée : l'opposer aux
        # autres serait pire que de l'exclure, puisqu'il paraîtrait simplement mauvais. C'est la
        # même règle que le POOL COMPARABLE applique aux niveaux d'IIV différents.
        if fit_pret === nothing && _M2_TRONQUE_PAR_BUDGET[]
            push!(tronques, (model=nm, secondes=round(_dt_cand, digits=1),
                             a_rendu_un_ajustement=(f !== nothing)))
            # ⚠️ TOUTES LES LIGNES PORTENT LES MÊMES CHAMPS. `DataFrame` prend le schéma de la
            # PREMIÈRE ligne : une table mêlant une ligne à dix champs et une à huit lève
            # « type NamedTuple has no field admissible » au moment de l'écriture, après que tous
            # les ajustements ont été payés. Mesuré le 2026-10-27 sur `aadapt_iov` (job 1702328_1) :
            # 1 h 20 de nœud perdue à l'écriture de la table, pas au calcul. Et `admissible=false`
            # avec un motif qui dit NON ÉVALUÉ, parce qu'un faux nu ne distingue pas « jugé et
            # rejeté » de « jamais jugé ».
            push!(rows, (model=nm, status="not_evaluated_within_budget",
                         bic=NaN, bic_brut=NaN, ofv=NaN, iiv_level="-", core_rse=NaN,
                         iwres=NaN, vpc=NaN,
                         converged=false, admissible=false,
                         motifs=(_repris ? "NON LISIBLE (budget) : coupé, puis coupé à la reprise ($(round(Int, _b2)) s) — " :
                                 "NON ÉVALUÉ DANS LE BUDGET — ") * "aucune admissibilité calculée"))
            println(_m2_ligne_non_evaluee(nm, _repris, _dt_1, _dt_cand, _b2))
            flush(stdout)
            return nothing
        end
        if f === nothing
            push!(rows, (model=nm, status="échec", bic=NaN, bic_brut=NaN, ofv=NaN,
                         iiv_level="-",
                         core_rse=NaN, iwres=NaN, vpc=NaN, converged=false, admissible=false,
                         motifs="ÉCHEC D'AJUSTEMENT — aucune admissibilité calculée"))
            return nothing
        end
        iiv_levels[nm] = level
        c, _ligne_cand = _candidat_et_ligne(nm, f, level)
        push!(cands, c)
        # ── L'OFV À CÔTÉ DU BIC, ET IL N'Y ÉTAIT PAS ───────────────────────────────────────────
        # Suggestion du couloir A (31/10), et c'est un contrôle GRATUIT : quand une structure
        # EMBOÎTE une autre (2cmt ⊃ 1cmt par Q→0, lag ⊃ oral par TLAG→0), l'optimum de la riche ne
        # peut pas avoir un OFV PIRE que celui de la réduite. Une violation n'est pas un verdict de
        # modèle : c'est un optimum MANQUÉ, et elle se lit sans rien relancer. A l'a mesuré sur
        # nlmixr2 — 1394,52 contre 1181,93 sur une paire emboîtée, donc 708 points d'optimum manqué
        # qui se présentaient comme un désaccord entre moteurs.
        # La borne porte sur l'OFV, PAS sur le BIC : la pénalité du BIC dépend du nombre de
        # paramètres, qui diffère justement entre les deux membres de la paire. Sans cette colonne,
        # le contrôle est inapplicable depuis la table.
        push!(rows, _ligne_cand)
        _niveau_comparable(level) == "full" || startswith(level, "imposed") ||
            @info "M2 : structure ajustée avec une IIV RÉDUITE" structure=nm niveau=level trace=trace
        startswith(level, "imposed") &&
            @info "M2 : structure ajustée à l'IIV IMPOSÉE — l'échelle n'a pas été descendue" structure=nm niveau=level trace=trace
        level == "full_pruned" && @info "M2 : IIV élaguée de ses η dilatés" structure=nm trace=trace
        return c
    end

    """Remplace un candidat DÉJÀ dans le pool par un meilleur ajustement du MÊME modèle.

    Dans `cands` ET dans `rows` : laisser les deux ferait arbitrer un modèle contre lui-même, et
    publier une table où la même structure porte deux BIC. `pen` est la pénalité de longueur déjà
    facturée à ce candidat (`nothing` pour une structure sans transit), de sorte que le `bic` de
    l'arbitrage reste construit par le MÊME producteur — `_candidat_et_ligne` — et non par un
    `merge` au site d'appel, qui est le défaut qu'on a fermé le 2026-11-04."""
    function _remplacer_candidat!(nm::AbstractString, f, level::AbstractString, pen)
        c, ligne = _candidat_et_ligne(nm, f, level;
                                      bic_arbitrage = pen === nothing ? nothing : f.bic + pen)
        for i in length(cands):-1:1
            cands[i].mname == nm && deleteat!(cands, i)
        end
        push!(cands, c)
        for j in length(rows):-1:1
            rows[j].model == nm && deleteat!(rows, j)
        end
        push!(rows, ligne)
        return c
    end

    # ⚠️ DÉCLARÉ AVANT LE `if`, et pas dedans. Un `if` n'ouvre pas de portée en Julia, mais une
    # branche NON PRISE laisse la variable INDÉFINIE — et celle-ci est relue bien plus loin, dans
    # les détails de l'enregistrement, où le chemin sans boucle passe aussi. C'est la forme de la
    # portée douce qui a déjà coûté trois sondes : tout dans une fonction, et déclaré sur le chemin
    # que TOUS les cas empruntent.
    _origines_politique = String[]

    # ── LE SORTANT : LA BASE DE M0 ENTRE TOUJOURS DANS LA COMPARAISON ───────────────────────────
    # Défaut 3 du propriétaire (via O, 2026-10-31), confirmé sur le code ET sur un chiffre.
    #
    # CE QUI SE PASSAIT. La boucle part de `first(ordre)`, la tête de M1, et RIEN n'amorçait
    # `s.structure` — la base que M0 a ajustée — comme sortant. Elle n'entrait donc dans la
    # comparaison que si le proposeur la classait première ou si la politique la proposait en
    # chemin. Mesuré sur les journaux : absente des candidats sur 3 des 5 bras lisibles.
    #
    # CE QUE ÇA A COÛTÉ, sur `apod_drug_04` : base `1cmt_oral_Ffix` à BIC 1506,31 contre
    # `1cmt_lag_Ffix` retenue à 1521,1 — la retenue est PIRE de 14,79, et la vérité du jeu EST
    # `1cmt_oral`. Les deux BIC sont comparables (tous deux « IIV full », convergés, non réduits)
    # et la décomposition le confirme : OFV 1456,92 contre 1459,33, et deux paramètres de plus.
    # Ajouter TLAG a donc DÉGRADÉ la vraisemblance *et* coûté deux paramètres : un modèle dominé
    # sur les deux axes, retenu faute d'avoir comparé.
    #
    # POURQUOI ON RÉAJUSTE AU LIEU DE RELIRE LE BIC DE M0. Deux raisons, toutes deux mesurées :
    #   · `run_m2` ne reçoit que l'ÉTAT, et `run_stage.jl` exécute chaque étage dans un PROCESSUS
    #     séparé : l'objet d'ajustement de M0 n'existe plus ici. `ajuster!` accepte bien un
    #     `fit_pret` « déjà payé », mais il n'y a rien à lui passer ;
    #   · les RECETTES diffèrent — M0 ajuste par `engine_fit` avec une init NCA et SANS échelle
    #     d'IIV, M2 par `fit_with_iiv_ladder`. Relire le BIC de M0 comparerait deux estimateurs,
    #     ce que la règle du POOL COMPARABLE de cet étage interdit déjà pour les niveaux d'IIV.
    #
    # ET IL EST HORS BUDGET, parce qu'un SORTANT N'EST PAS UN CANDIDAT (O, 2026-10-31) : c'est la
    # référence que la politique doit battre. Lui faire consommer un créneau échangerait ce défaut
    # contre une exploration plus courte. Le surcoût est l'ajustement de la structure la plus
    # SIMPLE, donc le moins cher du lot : 3 s sur apod_drug_04, 6 s sur tobramycine, contre 31 à
    # 360 s pour les autres candidats.
    #
    # Les motifs de NON-ajustement sont tous nommés : « déjà en tête » n'est pas « indisponible »,
    # qui n'est pas « inconnue du treillis ».
    _hors_budget = String[]
    _sortant = String(s.structure)
    _sortant_motif = ""
    # ⚠️ EN MODE IMPOSÉ, AUCUN SORTANT — et c'est une CAMPAGNE qui l'a montré, pas une relecture.
    # Mesuré le 2026-11-01 sur `repl_monolix_tobramycin` (bras 22 du tag) : la structure imposée
    # était `2cmt_iv`, le sortant injecté `1cmt_iv`, et le BIC a tranché pour le SORTANT — 713,11
    # (admissible) contre 726,77 (non admissible). La garde d'imposition de `run_all.jl` a refusé,
    # à juste titre : un résultat étiqueté « réplication » obtenu par comparaison n'est pas une
    # réplication. Mais la cause était NOTRE correctif du défaut 3, pas un défaut de transport.
    #
    # LE PRÉDICAT EXACT, mesuré sur les cinq bras de réplication démarrés : un bras meurt SI ET
    # SEULEMENT SI la base de M0 bat la structure imposée au BIC.
    #   drug_01            sortant EST l'imposée                      → accord
    #   theophylline_demo  idem                                        → accord
    #   warfarin           sortant battu                               → accord
    #   drug_02            sortant a CONCOURU et perdu (2801,8 / 2505,1) → accord
    #   tobramycine        sortant a GAGNÉ (713,1 / 726,8)             → MORT
    #
    # POURQUOI C'EST LA BONNE CORRECTION, et non un relâchement de la garde : un sortant est « la
    # RÉFÉRENCE QUE LA POLITIQUE DOIT BATTRE » (O, 31/10). Quand la structure est IMPOSÉE il n'y a
    # pas de politique, donc rien à battre — le sortant n'a pas d'objet, et l'injecter transforme
    # une réplication en criblage à deux candidats. La découverte, elle, le garde : c'est là qu'il
    # a été mesuré utile (apod_drug_04, 14,79 points de BIC perdus faute d'avoir comparé).
    _imposee = String(get(s.verification, "m2_structure_imposee", ""))
    if !isempty(_imposee)
        _sortant_motif = "mode IMPOSÉ (« $_imposee ») : aucun sortant — un sortant est la " *
                         "référence que la politique doit battre, et une structure imposée " *
                         "n'arbitre contre rien"
    elseif isempty(_sortant)
        _sortant_motif = "aucune structure dans l'état à l'entrée de M2"
    elseif !haskey(PK_MODELS, _sortant)
        _sortant_motif = "« $_sortant » est inconnue du treillis"
    elseif boucle && !isempty(ordre) && String(first(ordre)) == _sortant
        _sortant_motif = "déjà en tête de l'ordre de M1 — pas de second ajustement"
    elseif !boucle && _sortant in String.(ordre)
        _sortant_motif = "déjà dans le balayage exhaustif"
    else
        ok_s, why_s = structure_available(_sortant, subjects)
        if !ok_s
            _sortant_motif = "indisponible sur ces données : $why_s"
        else
            println("[M2] SORTANT (base de M0, hors budget) : $_sortant")
            flush(stdout)
            _c_sortant = ajuster!(_sortant)
            push!(_hors_budget, _sortant)
            println("[M2] SORTANT : $_sortant · " *
                    (_c_sortant === nothing ? "ÉCHEC" :
                     "BIC $(round(_c_sortant.bic, digits=1)) · " *
                     "$(_c_sortant.converged ? "convergé" : "non convergé") · " *
                     "IIV $(_c_sortant.iiv_level)"))
            flush(stdout)
            _sortant_motif = _c_sortant === nothing ? "ajusté, ÉCHEC" : "ajusté"
        end
    end
    s.verification["m2_sortant"] = Dict{String,Any}(
        "structure" => _sortant, "statut" => _sortant_motif,
        "hors_budget" => !isempty(_hors_budget),
        "pourquoi" => "la base de M0 entre dans la comparaison comme SORTANT, réajustée sous la " *
                      "recette de M2 pour que le BIC soit comparable, et EN SUS du budget parce " *
                      "qu'un sortant n'est pas un candidat (défaut 3, O, 2026-10-31)",
    )

    if boucle
        # DÉPART = LA TÊTE DE M1, jamais un nom en dur. La version précédente partait toujours de
        # `1cmt_oral_Ffix` : sur warfarin, M1 avait classé `1cmt_lag_Ffix` — LA VÉRITÉ — en première
        # position, et la boucle ne l'a jamais ajustée. Le classement était calculé puis jeté.
        chemin = String[]
        courant = first(ordre)
        t_boucle = time()
        # ── UN TOUR DE BOUCLE, NOMMÉ UNE SEULE FOIS ────────────────────────────────────────────
        # La PROLONGATION ci-dessous doit faire EXACTEMENT ce que fait un tour ordinaire. Dupliquer
        # ce corps serait la faute des « deux producteurs », que ce pilier a déjà payée quatre fois
        # sur un seul réglage (un champ passé par un chemin et pas par l'autre). Un seul corps, donc,
        # et une étiquette qui dit dans quel régime on est.
        function un_tour!(nm_courant, etiquette::AbstractString)
            push!(chemin, nm_courant)
            # Une ligne AVANT et une APRÈS chaque candidat, avec l'heure : c'est ce qui manquait
            # pour lire un journal de M2 — on y voyait « budget 5 » (l'intention du sbatch) et plus
            # rien pendant des heures. Le journal doit montrer l'état du destinataire.
            println("[M2] candidat $(length(chemin))/$(budget)$(etiquette) : $(nm_courant) · départ t+$(round(Int, time() - t_boucle)) s")
            flush(stdout)
            t_c = time()
            c = ajuster!(nm_courant)
            println("[M2] candidat $(length(chemin))/$(budget)$(etiquette) : $(nm_courant) · " *
                    (c === nothing ? "ÉCHEC" : "BIC $(round(c.bic, digits=1)) · $(c.converged ? "convergé" : "non convergé") · IIV $(c.iiv_level)" *
                     " · " * (c.adm.admissible ? "ADMISSIBLE" : "inadmissible")) *
                    " · $(round(Int, time() - t_c)) s")
            flush(stdout)
            probs, _origine_pol, _sha_pol = c === nothing ?
                (Dict{String,Float64}(), "fallback_ajustement_echoue", "") :
                _m2_politique(c, subjects, s.outdir, python_exe; expo=s.exposure_features)
            push!(_origines_politique, _origine_pol)
            # ⚠️ REFUS IMMÉDIAT en mode reproductible : lever ici évite de payer les candidats
            # suivants dans un ordre qui n'est plus celui de la méthode. L'échec d'AJUSTEMENT
            # est la seule cause tolérée (voir `REPLI_TOLERE_EN_REPRODUCTIBLE`).
            refus_si_reproductible("M2/politique", _origine_pol)
            isempty(_sha_pol) || (s.modeles_sha256["policy"] = _sha_pol)
            # ON N'INTERROMPT PAS SUR « ACCORD ». Laisser la politique décider seule via son propre
            # score est la règle de la v0.7.8.2 : mesurée à 0,4042, la DEUXIÈME PIRE des six règles
            # de décision essayées. Le budget s'épuise, puis le BIC arbitre le pool obtenu.
            # `vcat(chemin, _hors_budget)` : le sortant compte comme VISITÉ (pas de second
            # ajustement) sans compter dans `length(chemin)`, qui borne le budget.
            return _m2_next_unvisited(probs, vcat(chemin, _hors_budget), ordre)
        end
        while courant !== nothing && length(chemin) < budget
            courant = un_tour!(courant, "")
        end

        # ── PROLONGATION : LE BUDGET S'ÉPUISE SANS AUCUN CANDIDAT ADMISSIBLE ───────────────────
        # Décision du propriétaire avec JB Woillard le 2026-11-02, relayée par O (protocole
        # a76bfbad), ACCEPTÉE DÈS LA v1.6 : quand le budget est épuisé et qu'AUCUN candidat visité
        # n'est admissible, la boucle de la politique CONTINUE jusqu'au premier admissible, avec un
        # plafond de TROIS candidats en sus.
        #
        # POURQUOI, ET CE QUE ÇA A COÛTÉ UNE FOIS. Sur `aadapt_f3`, le chemin s'est arrêté sur son
        # budget de 5 propositions alors que les SIX fits (sortant compris) étaient inadmissibles,
        # et la politique mettait `2cmt_transit_Ffix` EN TÊTE des non visitées (0,09143 contre
        # 0,05330 pour la suivante). Mesuré après coup en l'imposant : BIC −7068,89 à l'étape
        # structure contre −6952,28 pour la retenue, soit **116,61 points**, et une RSE maximale de
        # 11,7 % en modèle final contre des effets fixes à 58 %. La structure ne pouvait pas revenir
        # non plus : M7 ne relit que la structure courante, le chemin de M2 et l'homologue saturable
        # de la courante (`_m7_recheck_structure!`).
        #
        # PORTÉE MESURÉE AVANT D'ÉCRIRE, sur les `M2_candidates.csv` des 16 bras de DÉCOUVERTE de la
        # portée du tag v1.6 : DEUX finissent sans aucun admissible — `aadapt_f3` et `apod_drug_04`.
        # Les quatorze autres sont inchangés PAR CONSTRUCTION, puisque la condition d'entrée de
        # cette boucle est « aucun admissible parmi les candidats ajustés ». (Hors portée du tag,
        # trois bras de plus la déclencheraient : `aadapt_iov`, `pccp_woillard2011_iov` et
        # `pccp_ferx_sans_iov` — ils partent en v1.7 et c'est la même décision.)
        #
        # DEUX CHOIX QUI SE LISENT ICI :
        #   · le déclencheur est « AUCUN admissible », et non « le meilleur est inadmissible ». Sur
        #     F3 les deux coïncident parce que les six le sont ; ailleurs ils se sépareraient, et
        #     c'est la formulation d'O qui est appliquée ;
        #   · les candidats ajoutés entrent dans la MÊME comparaison (BIC + adjudicateur) et dans le
        #     chemin que M7 relit — ils ne forment pas un pool à part. Rien à faire pour cela : ils
        #     passent par `ajuster!` et par `chemin`, exactement comme les autres.
        #
        # ⚠️ ET LA PROLONGATION NE GARANTIT PAS DE TROUVER UN ADMISSIBLE. Sur F3, `2cmt_transit_Ffix`
        # est elle-même inadmissible en M2 (σ `projected_spd`) : la boucle paiera donc ses trois
        # candidats et s'arrêtera sans en trouver. C'est ATTENDU, et ce n'est pas un échec de la
        # règle : le BIC arbitre ensuite le pool obtenu, qui contient désormais la structure qui
        # gagne 116 points. Un plafond est un plafond, pas une promesse.
        # ⚠️ PAS de `const` ici : Julia refuse une déclaration `const` sur une variable
        # LOCALE, et `Meta.parseall` ne le voit pas — il PARSE, il ne LOWERE pas. C'est la
        # même famille que « jamais entre une docstring et sa fonction » : le contrôle qui
        # tranche est le CHARGEMENT du module, pas l'analyse syntaxique.
        _M2_PROLONGATION_MAX = 3
        _prolonges = String[]
        _aucun_admissible = isempty(cands) || !any(x -> x.adm.admissible, cands)
        if _aucun_admissible && courant !== nothing
            println("[M2] BUDGET ÉPUISÉ SANS AUCUN CANDIDAT ADMISSIBLE — prolongation jusqu'au " *
                    "premier admissible, plafond $(_M2_PROLONGATION_MAX)")
            flush(stdout)
        end
        while courant !== nothing && length(_prolonges) < _M2_PROLONGATION_MAX &&
              (isempty(cands) || !any(x -> x.adm.admissible, cands))
            push!(_prolonges, String(courant))
            courant = un_tour!(courant, " (prolongation $(length(_prolonges))/$(_M2_PROLONGATION_MAX))")
        end
        s.verification["m2_prolongation_sans_admissible"] = Dict{String,Any}(
            "declenchee" => !isempty(_prolonges),
            "pourquoi_pas_declenchee" => isempty(_prolonges) ?
                (!_aucun_admissible ? "au moins un candidat du budget est ADMISSIBLE" :
                 "aucun admissible, mais le treillis est épuisé : rien à prolonger") : nothing,
            "plafond" => _M2_PROLONGATION_MAX,
            "candidats_ajoutes" => copy(_prolonges),
            "un_admissible_a_ete_trouve" => any(x -> x.adm.admissible, cands),
            "regle" => "budget épuisé sans aucun candidat admissible → la boucle continue jusqu'au " *
                       "premier admissible, plafond 3 (propriétaire et JB Woillard, 2026-11-02, " *
                       "protocole a76bfbad). Les candidats ajoutés entrent dans la MÊME comparaison " *
                       "et dans le chemin que M7 relit.",
        )
        # ── CE QUI A GUIDÉ LA BOUCLE, DIT PLATEMENT (ligne 3 du gel) ───────────────────────────
        # `repair_policy` seulement si TOUS les tours ont été guidés : un seul repli et la boucle a
        # avancé, pour ce tour-là, dans l'ordre de M1. On nomme alors la PREMIÈRE cause — celle qui
        # a été rencontrée d'abord est celle qu'un lecteur doit aller voir — et le compte des tours
        # repliés va dans les détails de l'enregistrement.
        s.policy_origin = isempty(_origines_politique) ? "not_decided" :
            (all(==("repair_policy"), _origines_politique) ? "repair_policy" :
             first(filter(!=("repair_policy"), _origines_politique)))
        non_visitees = [nm for nm in ordre if !(String(nm) in chemin) && !(String(nm) in _hors_budget)]
        @info "M2 : boucle séquentielle terminée" chemin=chemin ajustements=length(chemin) budget=budget politique=s.policy_origin
        isempty(non_visitees) || push!(s.warnings,
            "M2 : BOUCLE SÉQUENTIELLE — $(length(chemin)) structure(s) ajustée(s) sur " *
            "$(length(ordre)) disponibles ; $(length(non_visitees)) n'ont PAS été essayées " *
            "($(join(non_visitees, ", "))). La structure retenue est la meilleure du CHEMIN " *
            "parcouru, pas le meilleur des 16 — la fiabilité du proposeur (vérité dans le top-3 : " *
            "0,36) rend cette distinction matérielle.")
        # Dans `verification`, qui survit : `diagnostics` est remplacé en fin d'étage.
        s.verification["m2_chemin"] = vcat(_hors_budget, chemin)
    else
        for nm in ordre
            ajuster!(nm)
        end
        s.verification["m2_chemin"] = vcat(_hors_budget, collect(String.(ordre)))
        # ⚠️ LE PROCÈS-VERBAL DE LA PROLONGATION S'ÉCRIT ICI AUSSI, ET SON ABSENCE ÉTAIT UN DÉFAUT.
        # Mesuré le 2026-11-02 (job 1715312_0, `apod_drug_03`) : ce bras a un treillis plus COURT
        # que son budget (`boucle = budget > 0 && budget < length(tous)` est donc FAUX), il part en
        # balayage EXHAUSTIF, et le champ n'existait pas du tout dans son état. Un consommateur ne
        # pouvait pas distinguer « la règle n'a pas eu d'objet » de « la règle n'a pas tourné » —
        # c'est exactement la faute « une garde conditionnée à une déclaration est désarmée par son
        # absence ». Trois états, nommés, et le champ est TOUJOURS là.
        s.verification["m2_prolongation_sans_admissible"] = Dict{String,Any}(
            "declenchee" => false,
            "pourquoi_pas_declenchee" => "balayage EXHAUSTIF : le treillis est plus court que le " *
                "budget, donc TOUTES les structures disponibles sont ajustées et une prolongation " *
                "n'a aucun objet (il n'y a rien de non visité à prolonger)",
            "plafond" => 3,
            "candidats_ajoutes" => String[],
            "un_admissible_a_ete_trouve" => any(x -> x.adm.admissible, cands),
            "regle" => "budget épuisé sans aucun candidat admissible → la boucle continue jusqu'au " *
                       "premier admissible, plafond 3 (propriétaire et JB Woillard, 2026-11-02, " *
                       "protocole a76bfbad). Sans boucle séquentielle, la règle est SANS OBJET.",
        )
    end

    # ── LES CANDIDATS NON ÉVALUÉS DANS LE BUDGET, REMONTÉS DANS L'ÉTAT ──────────────────────
    # Le code avertissait déjà pour les structures NON VISITÉES par la boucle séquentielle. Il
    # n'avait RIEN pour celles qui ont été visitées puis TRONQUÉES : elles disparaissaient dans
    # « échec ». Sans cette liste, le texte ne peut pas dire « la meilleure des ÉVALUÉES ».
    if !isempty(tronques)
        # Dans `verification` ET dans `structural_rescued` : le premier survit à l'étage, le second
        # est le canal que le Pilier C lit déjà pour « conservé, mais BIC non opposable ».
        s.verification["m2_non_evalues_dans_le_budget"] =
            [Dict{String,Any}("model" => t.model, "secondes" => t.secondes,
                              "a_rendu_un_ajustement" => t.a_rendu_un_ajustement) for t in tronques]
        push!(s.warnings,
              "M2 : $(length(tronques)) candidat(s) NON ÉVALUÉ(S) DANS LE BUDGET par candidat " *
              "($(join([string(t.model, " (", t.secondes, " s)") for t in tronques], ", "))). " *
              "Ils sont EXCLUS de l'arbitrage du BIC — le BIC d'une optimisation tronquée n'est " *
              "pas comparable à celui d'une convergée. La structure retenue est donc la meilleure " *
              "des candidates ÉVALUÉES, et non des essayées. ⚠️ Une limite de temps n'est pas " *
              "neutre vis-à-vis des structures : une famille dont le coût est intrinsèquement plus " *
              "élevé — Michaelis-Menten sur les jeux mesurés — est exclue par toute limite " *
              "inférieure à son coût, ce qui est un choix de modèle obtenu par le chronomètre.")
    end
    isempty(cands) && error("M2 : aucun candidat n'a pu être ajusté sur $(length(ordre)) essayés" *
                            (isempty(tronques) ? "" :
                             " — dont $(length(tronques)) NON ÉVALUÉ(S) dans le budget par " *
                             "candidat. Relever `PKDT_B_FIT_BUDGET_S`, ou lire ce résultat comme " *
                             "« aucune structure n'a pu être évaluée », qui n'est pas « aucune " *
                             "structure ne convient »."))
    # ── RÈGLE (b) : UNE SONDE η_Km COUPÉE DÉSARME LA SONDE SUR TOUTE L'ARBITRAGE ─────────────────
    #
    # POURQUOI, et c'est mesuré à l'octet sur apod_drug_08 (2026-11-03). La sonde η_Km est appliquée
    # PAR CANDIDAT, chacune sous l'horloge du budget par candidat. Elle peut donc ABOUTIR sur l'un et
    # être COUPÉE sur l'autre — et alors la comparaison de BIC qui choisit la structure oppose un
    # candidat qu'on a laissé s'améliorer à un candidat auquel on l'a refusé. Les deux tables de
    # candidats du même bras le disent sans ambiguïté :
    #
    #                    v1.6.4 (sonde en échec)   v1.6.5 (sonde réparée, budget 900 s)
    #   1cmt_iv_mm             1284,09                    656,24   ← η_Km retenu, ΔBIC −627,86
    #   2cmt_iv_mm              844,44                    844,44   ← IDENTIQUE : sa sonde COUPÉE à 900,7 s
    #   structure retenue    2cmt_iv_mm                1cmt_iv_mm
    #
    # Le 844,44 inchangé au centième EST la preuve que ce candidat n'a jamais été sondé. L'avance du
    # 2cmt valait 439,65 points et η_Km en valait 627,86 au 1cmt : la bascule tient entièrement à
    # l'asymétrie. Le BIC n'est pas en cause — il facture bien l'ω supplémentaire — c'est
    # l'EXPLORATION qui est asymétrique, et la structure retenue est celle du candidat qu'on a
    # laissé s'améliorer.
    #
    # LA RÈGLE, décidée par O le 2026-11-03 après cette mesure : si UNE sonde de l'arbitrage est
    # coupée, η_Km n'est appliqué à AUCUN candidat de cette arbitrage. Elle coûte ZÉRO ajustement —
    # l'ajustement d'avant la sonde est gardé (`fits_sans_km`) — et elle est symétrique PAR
    # CONSTRUCTION, là où un budget plus grand ne fait que rendre l'asymétrie plus rare.
    #
    # ⚠️ ELLE NE S'APPLIQUE QU'À L'ARBITRAGE DE CET ÉTAGE. Un budget par bras reste nécessaire :
    # cette règle rend la comparaison juste, elle ne rend pas la sonde utile. Un bras où elle se
    # déclenche souvent perd la sonde, et c'est le budget qui doit l'éviter.
    #
    # ⚠️ ET ELLE SE LIT DANS L'ENREGISTREMENT, PAS SEULEMENT DANS LE RÉSULTAT : chaque ligne de
    # `m2_eta_km` porte `applique` (une clé TOUJOURS présente, pour qu'un consommateur n'ait pas à
    # distinguer une clé absente d'un faux), et les lignes désarmées nomment la sonde coupée qui a
    # déclenché le retrait.
    let _km = get(s.verification, "m2_eta_km", Dict{String,Any}[])
        _des = _m2_desarmement_eta_km(_km)
        _retires = String[]
        for nm in _des["candidats_a_retirer"]
            if !haskey(fits_sans_km, nm)
                # L'ajustement d'avant la sonde manque : on ne retire RIEN plutôt que de
                # ré-ajuster. Une règle qui paierait un ajustement pour défaire une décision
                # n'est plus gratuite, et son coût serait invisible dans l'enregistrement.
                push!(s.warnings,
                      "M2/η_Km : règle (b) NON appliquée à $(nm) — l'ajustement d'avant la sonde " *
                      "n'a pas été gardé, et le refaire coûterait un ajustement que cette règle " *
                      "ne doit pas payer.")
                continue
            end
            _f0 = fits_sans_km[nm]
            _lvl = get(iiv_levels, nm, "full_km_si_converge")
            _c0, _l0 = _candidat_et_ligne(nm, _f0, _lvl)
            _i = findfirst(x -> x.mname == nm, cands)
            _j = findfirst(x -> x.model == nm, rows)
            # Si l'un des deux manque, on ne retire rien sur ce candidat : remplacé dans
            # l'arbitrage mais pas dans la table, il ferait dire deux choses à l'étage.
            if _i === nothing || _j === nothing
                push!(s.warnings,
                      "M2/η_Km : règle (b) NON appliquée à $(nm) — présent dans " *
                      "$(_i === nothing ? "la table seule" : "l'arbitrage seul"). Retirer η_Km " *
                      "d'un seul des deux ferait dire deux choses à l'étage.")
                continue
            end
            cands[_i] = _c0
            rows[_j] = _l0
            push!(_retires, nm)
            for r in _km
                String(r["candidat"]) == nm || continue
                r["applique"] = false
                r["retire_pour_symetrie"] = true
                r["sondes_coupees_qui_ont_declenche"] = copy(_des["sondes_coupees"])
                r["bic_applique"] = _f0.bic
                r["motif_du_retrait"] = _des["motif"]
            end
        end
        _des["candidats_effectivement_retires"] = copy(_retires)
        s.verification["m2_eta_km_desarme_pour_symetrie"] = _des
        isempty(_retires) || push!(s.warnings,
            "M2/η_Km : règle (b) APPLIQUÉE — " * _des["motif"] * ". Mesuré sur apod_drug_08 " *
            "(03/11) : une sonde coupée sur deux avait fait basculer la structure retenue de " *
            "2cmt_iv_mm à 1cmt_iv_mm. ⚠️ CONSÉQUENCE À LIRE : ce bras perd la sonde η_Km sur TOUS " *
            "ses candidats — c'est le budget par candidat qui doit l'éviter, pas cette règle.")
    end

    # ── LA LONGUEUR DU MEILLEUR CANDIDAT TRANSIT EST CHERCHÉE *AVANT* L'ARBITRAGE ────────────────
    #
    # POURQUOI (décision du propriétaire via O, 2026-11-04, après la mesure de pccp_woillard2011).
    # L'étage améliorait ses candidats ASYMÉTRIQUEMENT : la sonde η_Km s'applique à chaque candidat
    # MM AVANT l'arbitrage, tandis que le transit linéaire n'obtenait sa recherche de longueur
    # qu'APRÈS, et seulement s'il était retenu. Mesuré sur Woillard : η_Km améliore
    # `2cmt_lag_mm_Ffix` de 178,90 points avant l'arbitrage, pendant que `2cmt_transit_Ffix` est
    # opposé à sa longueur PAR DÉFAUT (n=3) et perd — alors que la même structure à n=5 vaut
    # 51,9 points de mieux que la latence MM retenue. Un candidat a le droit de s'améliorer, l'autre
    # non : c'est la même forme que la sonde coupée sur un candidat et pas sur l'autre (drug_08).
    #
    # LA PÉNALITÉ. La longueur est UN paramètre estimé : le candidat la paie `+1 × log(nobs)` dans
    # le BIC SUR LEQUEL L'ARBITRAGE PORTE (règle du propriétaire du 02/11, étendue ici à l'arbitrage
    # général). La règle du 13/10 — `n × log(nobs)`, une pénalité PAR TRANSFERT — reste celle du
    # choix ENTRE longueurs, à l'intérieur de la recherche. Les deux BIC sont publiés : `bic_brut`
    # est l'ajustement, `bic` est ce que l'arbitrage compare. ⚠️ Le `bic` de ce candidat change donc
    # de sens, et c'est dit ici, dans la colonne `bic_brut` de `M2_candidates.csv`, dans la fiche
    # qui part vers C, et dans `m2_longueur_avant_arbitrage`.
    #
    # AUCUN AJUSTEMENT N'EST PAYÉ DEUX FOIS : la longueur de départ entre par `fit_depart`, donc la
    # recherche ne la ré-ajuste pas, et le candidat RETENU remplace celui du départ dans `cands` et
    # dans `rows` — laisser les deux ferait arbitrer entre un transit pénalisé et le même transit
    # non pénalisé, ce qui annulerait la règle.
    #
    # ET LES DEUX CHEMINS FRÈRES NE SONT PAS OUBLIÉS (les trois cas, explicitement) :
    #   · L1 (recherche sur la structure RETENUE si elle porte un transit) : SAUTÉE si la retenue
    #     est exactement le candidat déjà cherché ici — sinon l'arbitrage a retenu un AUTRE transit
    #     (l'admissibilité peut écarter le meilleur au BIC), et sa longueur n'a jamais été cherchée :
    #     L1 garde alors tout son rôle.
    #   · L2 (latence opposée à son jumeau transit) : le jumeau est RÉUTILISÉ s'il est le candidat
    #     cherché ici, au lieu d'être re-cherché ; sinon L2 le cherche comme avant — le jumeau n'est
    #     pas forcément dans le treillis, et dans ce cas personne d'autre ne l'aurait fait.
    #   · un bras à longueur DÉCLARÉE (`operator_declared`) reste DÉSARMÉ, ici comme ailleurs.
    #
    # SI L'HORLOGE COUPE LA RECHERCHE, le candidat reste à sa longueur de DÉPART et c'est
    # enregistré — même traitement que la sonde η_Km coupée. Et la pénalité n'est alors PAS
    # appliquée si AUCUNE longueur autre que le départ n'a été évaluée : une longueur qui n'a pas
    # été cherchée n'est pas une longueur estimée. ⚠️ Cette dernière clause est une LECTURE de la
    # règle du propriétaire, qui ne tranche pas ce cas : elle est écrite ici pour être corrigée.
    _longueur_avant_cherchee = ""
    let _tr = [c for c in cands if occursin("transit", c.mname) && isfinite(c.bic)]
        _k0_av = s.n_transit > 0 ? s.n_transit : n_transit_pk()
        _src0_av = isempty(s.n_transit_source) ? "default" : s.n_transit_source
        _rec = Dict{String,Any}("exercee" => false, "n_candidats_transit" => length(_tr))
        if isempty(_tr)
            _rec["motif"] = "aucun candidat transit au BIC fini dans l'arbitrage : rien à chercher"
        elseif !_chaine_recherche_active()
            _rec["motif"] = "recherche de longueur ÉTEINTE (PKDT_B_CHAINE_RECHERCHE=0)"
            push!(s.warnings,
                "M2 : la longueur du meilleur candidat transit n'a PAS été cherchée avant " *
                "l'arbitrage — la recherche est éteinte. Le transit est donc opposé aux autres " *
                "familles à sa longueur par DÉFAUT, ce qui est l'asymétrie corrigée le 04/11.")
        elseif _src0_av == "operator_declared"
            _rec["motif"] = "longueur DÉCLARÉE par l'opérateur (n=$(_k0_av)) : la recherche ne " *
                            "passe pas devant une déclaration"
        elseif (let _m = match(r"_n(\d+)$", _tr[argmin([c.bic for c in _tr])].mname)
                    (_m === nothing ? _k0_av : parse(Int, _m.captures[1])) < _M2_CHAINE_K_MIN
                end)
            # Le départ est SOUS le plancher : la recherche lèverait (bornes), et ce serait un
            # plantage de l'étage là où il n'y a aucune erreur d'orchestration. On saute, on le dit.
            _rec["motif"] = "le meilleur candidat transit part d'une longueur SOUS le plancher " *
                            "$(_M2_CHAINE_K_MIN) (n=1 duplique l'absorption d'ordre premier, déjà " *
                            "dans le treillis) : la recherche est sautée et le candidat reste à sa " *
                            "longueur de départ"
        else
            _c_av = _tr[argmin([c.bic for c in _tr])]
            _mk_av = match(r"_n(\d+)$", _c_av.mname)
            _kd_av = _mk_av === nothing ? _k0_av : parse(Int, _mk_av.captures[1])
            _kwf_av = _m2_fichier_kw(engine, s)
            _nom_av, _fit_av, _chem_av = chercher_longueur_de_chaine(
                engine, _c_av.mname, subjects, init_ov; opts=opts, k_depart=_kd_av,
                fit_depart=_c_av.fit, max_fits=_chaine_max_fits(), k_min=_M2_CHAINE_K_MIN,
                journal=joinpath(s.outdir, "M2_longueur_avant_arbitrage"),
                iiv_mask=copy(_c_av.fit.iiv_mask), n_perturb=2, _kwf_av...)
            _mr_av = match(r"_n(\d+)$", _nom_av)
            _kr_av = _mr_av === nothing ? _kd_av : parse(Int, _mr_av.captures[1])
            # Une longueur AUTRE que le départ a-t-elle été ÉVALUÉE ? C'est ce qui distingue une
            # longueur ESTIMÉE d'une longueur par défaut que l'horloge a empêché de remettre en
            # cause, et c'est ce qui décide de la pénalité.
            _evaluees = [cc.k for cc in _chem_av if cc.k != _kd_av && isfinite(cc.bic)]
            _coupee = any(cc -> occursin("NON ÉVALUÉE", cc.raison) ||
                                occursin("budget d'ajustements épuisé", cc.raison), _chem_av)
            _pen_av = log(sum(length(sj.y) for sj in subjects))
            _rec["exercee"] = true
            _rec["candidat"] = String(_c_av.mname)
            _rec["n_depart"] = _kd_av
            _rec["n_retenu"] = _kr_av
            _rec["retenu"] = String(_nom_av)
            _rec["longueurs_autres_evaluees"] = _evaluees
            _rec["coupee_par_l_horloge"] = _coupee
            # ⚠️ NON ARRONDIE, ET C'EST UN TÉMOIN QUI L'A EXIGÉ. Arrondie à 4 décimales, elle ne
            # BOUCLAIT PAS avec les deux BIC publiés : `bic_arbitrage - bic_brut` valait la pénalité
            # EXACTE (celle qui est appliquée) et non celle qui est écrite, d'où 3,4e-5 d'écart —
            # assez pour faire tomber une assertion à 1e-6, et assez pour qu'un relecteur qui
            # refait l'addition trouve un reste. Un artefact dont l'arithmétique ne ferme pas invite
            # une rederivation, et c'est la tolérance du témoin qu'on serait tenté de relâcher.
            _rec["penalite_longueur"] = _pen_av
            _rec["regle"] = "+1 × log(nobs) sur le BIC de l'arbitrage dès qu'un transit est " *
                            "opposé à une structure sans transit (propriétaire, 02/11, étendu le " *
                            "04/11) ; la règle du 13/10 (n × log(nobs)) reste celle du choix " *
                            "ENTRE longueurs, à l'intérieur de la recherche"
            _rec["chemin"] = [Dict{String,Any}((kk === :k ? "n" : String(kk)) =>
                                               (getfield(cc, kk) isa Real && !isfinite(getfield(cc, kk)) ?
                                                nothing : getfield(cc, kk)) for kk in keys(cc))
                              for cc in _chem_av]
            if _fit_av === nothing
                _rec["applique"] = false
                _rec["motif"] = "la recherche n'a rendu aucun ajustement : le candidat reste tel quel"
            else
                # Le candidat RETENU remplace celui du départ. Un ajustement RELU du journal est un
                # enregistrement RÉDUIT (ni RSE, ni η) que le pool ne peut pas porter : dans ce cas
                # SEULEMENT on le repaie, et on le DIT — c'est l'idiome de L1.
                _relu_av = !(_fit_av isa EngineFit) ||
                           (_fit_av isa NamedTuple && get(_fit_av, :depuis_le_journal, false))
                # ⚠️ LE REPAIEMENT PART DU θ DU JOURNAL, PAS DE L'INIT DE L'APPELANT. L'init de
                # l'appelant est le départ (a), celui que la règle des deux départs a précisément
                # ÉCARTÉ quand le départ chaud a gagné : repayer depuis lui rendait, au bit, le BIC
                # du perdant (drug_07 : −1018,8092 au lieu de −1027,3813 ; drug_06 : 239,33 points).
                # Voir `_m2_init_depuis_journal`, qui REFUSE plutôt que d'apparier par position.
                _bic_decide_av = _relu_av && hasproperty(_fit_av, :bic) ? Float64(_fit_av.bic) : NaN
                _init_relu_av, _mot_relu_av = (_relu_av && hasproperty(_fit_av, :theta)) ?
                    _m2_init_depuis_journal(_nom_av, _fit_av.theta) :
                    (nothing, _relu_av ? "l'enregistrement relu ne porte pas de θ" : "")
                _relu_av && (_rec["init_du_repaiement"] = _mot_relu_av)
                _relu_av && isfinite(_bic_decide_av) && (_rec["bic_decide"] = _bic_decide_av)
                _relu_av && push!(s.warnings,
                    "M2 : la longueur du candidat « $(_c_av.mname) » a été RELUE du journal " *
                    "(reprise) — son ajustement est REPAYÉ, depuis le θ du journal " *
                    "($(_mot_relu_av)). Le BIC publié peut encore différer de celui qui a décidé " *
                    "$(isfinite(_bic_decide_av) ? "($(round(_bic_decide_av, digits=4)))" : "") : " *
                    "l'écart est dans `ecart_bic_adopte_vs_decide`.")
                _c_new = _relu_av ? ajuster!(_nom_av; init=_init_relu_av) :
                         (_kr_av == _kd_av && _nom_av == _c_av.mname ? _c_av :
                          ajuster!(_nom_av; fit_pret=_fit_av, niveau_pret=_c_av.iiv_level))
                if _c_new === nothing
                    _rec["applique"] = false
                    _rec["motif"] = "le candidat de la longueur retenue n'a pas pu être construit " *
                                    "— le départ est gardé, et cet axe n'est PAS tranché pour ce run"
                    push!(s.warnings,
                        "M2 : la longueur retenue pour « $(_c_av.mname) » n'a pas pu être " *
                        "construite en candidat — le transit entre dans l'arbitrage à sa longueur " *
                        "de départ, donc l'asymétrie n'est pas corrigée pour ce run.")
                else
                    # LA PÉNALITÉ, et la condition qui la retient.
                    _paye = !isempty(_evaluees)
                    _bb = _c_new.bic_brut
                    _c_fin, _l_fin = _candidat_et_ligne(
                        _c_new.mname, _c_new.fit,
                        get(iiv_levels, _c_new.mname, _c_av.iiv_level);
                        bic_arbitrage = _paye ? _bb + _pen_av : nothing)
                    # Remplacement DANS `cands` et DANS `rows` : laisser les deux ferait arbitrer un
                    # transit pénalisé contre le même transit non pénalisé.
                    for _i in length(cands):-1:1
                        (cands[_i].mname == _c_fin.mname || cands[_i].mname == _c_av.mname) &&
                            deleteat!(cands, _i)
                    end
                    push!(cands, _c_fin)
                    for _j in length(rows):-1:1
                        (rows[_j].model == _c_fin.mname || rows[_j].model == _c_av.mname) &&
                            deleteat!(rows, _j)
                    end
                    push!(rows, _l_fin)
                    _longueur_avant_cherchee = String(_c_fin.mname)
                    _rec["applique"] = true
                    _rec["penalite_payee"] = _paye
                    _rec["bic_brut"] = _bb
                    _rec["bic_arbitrage"] = _c_fin.bic
                    _rec["ajustement_repaye_a_froid"] = _relu_av
                    # Le BIC EMPORTÉ à côté de celui qui a DÉCIDÉ : sans les deux, un relecteur ne
                    # peut pas voir qu'un repaiement n'est pas retombé au même endroit, et c'est
                    # exactement ce qui a dormi sur drug_06 et drug_07.
                    _relu_av && isfinite(_bic_decide_av) &&
                        (_rec["ecart_bic_adopte_vs_decide"] = round(_bb - _bic_decide_av, digits=4))
                    _paye || (_rec["motif"] = "AUCUNE longueur autre que le départ n'a été " *
                        "évaluée (horloge ou budget d'ajustements) : la longueur n'a pas été " *
                        "ESTIMÉE sur ces données, donc elle n'est pas facturée. Le candidat reste " *
                        "à sa longueur de départ.")
                    println("[M2] longueur avant arbitrage : ", _c_av.mname, " n", _kd_av, " → ",
                            _nom_av, " · BIC brut ", round(_bb, digits=4),
                            _paye ? " + pénalité $(round(_pen_av, digits=4)) = $(round(_c_fin.bic, digits=4))" :
                                    " (pénalité NON payée : aucune autre longueur évaluée)")
                    flush(stdout)
                end
            end
        end
        s.verification["m2_longueur_avant_arbitrage"] = _rec
        record!(s, "M2", get(_rec, "applique", false) === true ?
                "longueur cherchée AVANT l'arbitrage : $(get(_rec, "candidat", "?")) → $(get(_rec, "retenu", "?"))" :
                "longueur AVANT l'arbitrage non appliquée : $(get(_rec, "motif", "?"))",
                "bic"; details=_rec)
    end

    CSV.write(joinpath(s.outdir, "M2_candidates.csv"), DataFrame(rows))

    pool_level, pool, rescapes = comparable_pool(cands)

    # ── UN CANDIDAT ADOPTÉ APRÈS L'ARBITRAGE REJOINT LE POOL PUBLIÉ ──────────────────────────────
    # `comparable_pool` est calculé ICI, AVANT les deux passes qui peuvent adopter un candidat neuf
    # (la recherche de longueur de chaîne, puis la latence opposée au transit). Un candidat adopté
    # ENSUITE n'était donc jamais dans `pool` : la publication le versait dans `structural_rescued`
    # avec « son BIC n'est pas opposable », alors que le Pilier C calcule `bic_pick = min(bic)` sur
    # `structural_candidates`. B et C annonçaient deux structures DIFFÉRENTES.
    #
    # MESURÉ LE 2026-11-03 sur les 140 états des campagnes du disque : SEPT portent une structure
    # retenue absente de `structural_candidates`, dont TROIS avec un manifeste, donc publiables —
    # `campagne_v16_tag/pccp_woillard2011` (2cmt_transit_Ffix_n5, BIC de l'état −17672,65 quand C
    # aurait pris −17294,73), `campagne_v16/pccp_woillard2011` (−17677,64 contre −17294,73) et
    # `campagne_v164_tag/aadapt_f3` (−7126,70 contre −7067,92, c'est-à-dire la LATENCE). Onze AUTRES
    # états ont `structural_candidates` vide et c'est une autre cause — des runs morts à M1 —,
    # ventilée plutôt qu'additionnée au même total.
    #
    # ⚠️ ET LE MOTIF DU RESCAPAGE ÉTAIT FAUX : « ajusté à un niveau d'IIV (full_km_si_converge)
    # différent du pool (full) », alors que `_niveau_comparable("full_km_si_converge")` VAUT "full".
    # Le candidat n'était pas hors du pool par son niveau, mais parce qu'il arrivait après le calcul
    # du pool. Un motif inventé, sur un artefact publié.
    #
    # Cette correction ne déplace AUCUN ajustement et AUCUN BIC : à ce stade `pool` n'est plus lu
    # qu'à la publication — tous ses autres usages sont en amont de ces deux passes. Elle change la
    # LISTE que C reçoit, pas le modèle.
    function _rejoindre_le_pool!(c)
        c === nothing && return
        findfirst(p -> p.mname == c.mname, pool) === nothing || return
        _niv = _niveau_comparable(get(iiv_levels, c.mname, "full"))
        if pool_level == "aucun" || _niv == pool_level
            push!(pool, c)
        else
            # Le FAUX de cette garde a une direction, et on l'écrit : le candidat RESTE rescapé, donc
            # C ne le verra pas comme candidat alors que B l'a retenu. C'est un désaccord B/C sur la
            # structure, et ça ne doit pas se lire comme un candidat simplement absent.
            push!(s.warnings,
                "M2 : « $(c.mname) » a été ADOPTÉ après l'arbitrage, mais son niveau d'IIV " *
                "($(_niv)) diffère de celui du pool ($(pool_level)) — il reste donc RESCAPÉ, et le " *
                "Pilier C ne le verra pas parmi les candidats alors que B l'a retenu. À lire comme " *
                "un DÉSACCORD B/C sur la structure, pas comme un candidat manquant.")
        end
    end
    isempty(rescapes) ||
        @info "M2 : candidats HORS du pool comparable (niveau d'IIV différent) — conservés pour C, \
mais exclus de l'arbitrage BIC" pool_level=pool_level rescapes=rescapes

    # ── LIGNE 9 (a) : SEULS LES ADMISSIBLES CONCOURENT À L'ARBITRAGE ─────────────────────────
    # « Un modèle n'est candidat à l'arbitrage que si les RSE de ses effets fixes sont ≤ 30 %,
    # celles de ses ω et de ses paramètres d'erreur ≤ 50 %, et sa FIM est définie positive sans
    # ridge ; si aucun finaliste n'est admissible, le moins mauvais est retenu ET étiqueté comme
    # tel. » (propriétaire, 2026-10-26 ; seuils posés avant toute mesure.)
    #
    # CE QUE CELA CHANGE, mesuré sur un cas et non supposé : `apod_drug_04` retient une LATENCE que
    # la vérité simulée n'a pas, et son ajustement porte `fixed_rse_max_pct = 278,18 %` contre un
    # seuil à 30 %. Ce candidat sort donc de l'arbitrage, et c'est la RSE des EFFETS FIXES qui
    # porte — pas celle des ω, qui est une fonction du compte de sujets (voir `admissibilite`).
    #
    # LE REPLI N'EST PAS UN ÉCHEC : il est ÉTIQUETÉ. Un étage qui refuserait de choisir laisserait
    # la chaîne sans structure, et « aucun candidat admissible » n'est pas « aucune structure ne
    # convient » — c'est une information d'estimabilité, à transmettre à C.
    # ⚠️ UN SEUL CRITÈRE FILTRE, LES AUTRES DÉPARTAGENT — ET C'EST UNE MESURE QUI L'A DÉCIDÉ.
    # La première version filtrait sur les CINQ critères. Évaluée sur KB v8 (480 groupes) elle fait
    # passer la récupération exacte de 0,3833 à 0,3167 : 48 paires discordantes, 8 gagnées,
    # p = 3,3e-06, puissance 0,93. La règle DÉGRADAIT, et la décomposition dit par quoi — la RSE
    # des effets fixes seule coûte 5,2 points, la covariance utilisable seule en rend +0,2.
    # Décision du propriétaire (2026-10-27) : la covariance FILTRE, le reste ÉTIQUETTE et DÉPARTAGE
    # dans la fenêtre indécidable du BIC. Mesuré ainsi : 0,3875 contre 0,3833, 3 gains contre 1
    # perte — NON DÉGRADANT, et publié comme tel, jamais comme un gain (puissance nulle à 4 paires).
    pool_filtre = [c for c in pool if verdict_filtre(c.ligne_adm).admissible]
    pool_admissible = [c for c in pool if c.adm.admissible]
    statut_admissibilite = if isempty(pool)
        "pool_vide"
    elseif isempty(pool_filtre)
        "aucun_passe_le_filtre_covariance_repli_etiquete"
    elseif length(pool_filtre) == length(pool)
        "tous_passent_le_filtre_covariance"
    else
        "restreint_par_le_filtre_covariance"
    end
    pool_arbitrage = isempty(pool_filtre) ? pool : pool_filtre
    if statut_admissibilite == "aucun_passe_le_filtre_covariance_repli_etiquete"
        # ⚠️ LA CAUSE EST SÉPARÉE EN DEUX, et c'est une exigence du propriétaire : un repli dû à la
        # TAILLE DE LA COHORTE ne doit jamais se lire « ces modèles sont mauvais ». Les deux listes
        # sont donc nommées distinctement, et un pool où SEULE la taille bloque le dit en un mot.
        motifs_q = join([string(c.mname, " : ", join(c.adm.motifs_qualite, " · "))
                         for c in pool if !isempty(c.adm.motifs_qualite)], " | ")
        motifs_t = join([string(c.mname, " : ", join(c.adm.motifs_taille, " · "))
                         for c in pool if !isempty(c.adm.motifs_taille)], " | ")
        seule_la_taille = all(c -> isempty(c.adm.motifs_qualite), pool)
        entete = seule_la_taille ?
            "AUCUN candidat admissible, et la SEULE cause est la TAILLE DE L'ÉTUDE — aucun défaut " *
            "de modèle n'est constaté" :
            "AUCUN candidat admissible sur $(length(pool))"
        println("[M2] ⚠️ $entete — repli ÉTIQUETÉ.")
        isempty(motifs_q) || println("[M2]   qualité : $motifs_q")
        isempty(motifs_t) || println("[M2]   taille  : $motifs_t")
        push!(s.warnings,
            "M2/ligne 9 : $entete ; le moins mauvais au BIC est retenu et ÉTIQUETÉ comme tel. Ce " *
            "n'est pas un verdict « aucune structure ne convient » : c'est une information " *
            "d'estimabilité." *
            (isempty(motifs_q) ? "" : " QUALITÉ — $motifs_q.") *
            (isempty(motifs_t) ? "" : " TAILLE D'ÉTUDE — $motifs_t."))
    elseif statut_admissibilite == "restreint_aux_admissibles"
        exclus = [c.mname for c in pool if !c.adm.admissible]
        println("[M2] ligne 9 : $(length(pool_admissible))/$(length(pool)) admissibles · " *
                "exclus de l'arbitrage : $(join(exclus, ", "))")
    end
    s.verification["m2_admissibilite"] = Dict{String,Any}(
        "statut" => statut_admissibilite,
        "n_comparables" => length(pool),
        "n_passent_le_filtre_covariance" => length(pool_filtre),
        "n_admissibles_toutes_etiquettes" => length(pool_admissible),
        "n_admissibles" => length(pool_admissible),
        "filtre" => "covariance_status == ok, et lui seul (mesure KB v8 du 27/10)",
        # Pas de cle « fenetre de departage » au premier niveau : il n'y a PAS de departage.
        # Le mecanisme a ete mesure puis REFUSE, et c'est `departage_mesure_puis_refuse` qui
        # porte la fenetre envisagee — une cle qui annonce un mecanisme absent est pire
        # qu'aucune cle.
        "convergence" => "ETIQUETTE publiee par candidat, PAS un filtre (ligne 12 du gel) : " *
                         "le repli de `_utilisable` est desormais `isfinite(bic)`",
        "seuils" => Dict{String,Any}("rse_effets_fixes_pct" => SEUIL_RSE_EFFETS_FIXES,
                                     "rse_omega_et_erreur_pct" => SEUIL_RSE_OMEGA_ERREUR,
                                     "conditionnement_correlation" => SEUIL_COND_CORRELATION),
        # QUATRE critères de qualité, PLUS une condition de taille d'étude — compté ici pour qu'un
        # lecteur ne lise pas « cinq critères de qualité ».
        "n_criteres_de_qualite" => 4,
        "condition_de_taille_etude" => "rse_omega_max_pct (fonction du seul nombre de sujets sur " *
                                       "une Ω diagonale ; équivaut à n ≥ 9)",
        "par_candidat" => Dict{String,Any}(
            c.mname => Dict{String,Any}("admissible" => c.adm.admissible,
                                        "motifs" => c.adm.motifs,
                                        "motifs_qualite" => c.adm.motifs_qualite,
                                        "motifs_taille_etude" => c.adm.motifs_taille,
                                        "lu" => c.adm.lu) for c in pool))

    # ── Arbitrage ────────────────────────────────────────────────────────────
    adj, adj_status, _sha_adj = adjudicate_structure(cands, s.outdir; python_exe=python_exe,
                                                     subjects=subjects)
    isempty(_sha_adj) || (s.modeles_sha256["adjudicator"] = _sha_adj)
    sel, bic_winner, runner_up, aucun_utilisable, aucun_converge = _select_structure(pool_arbitrage)

    # ── LE DÉPARTAGE PAR L'ADMISSIBILITÉ A ÉTÉ MESURÉ, PUIS REFUSÉ — ET LE REFUS EST CONSIGNÉ ───
    # Le propriétaire avait décidé (2026-10-27) que les critères devenus étiquette DÉPARTAGERAIENT
    # dans la fenêtre indécidable du BIC (4,194 points, 2σ entre graines), à condition que CHAQUE
    # arbitre rende au moins autant de gains que de pertes — critère écrit AVANT la mesure.
    # MESURÉ SUR KB v8, et les deux arbitres se contredisent :
    #   · arbitre (i), BIC sur les 16 : 0,3875 contre 0,3833 · 27 décisions changées ·
    #     4 paires discordantes, 3 gagnées — adoptable ;
    #   · arbitre (ii), CHEMIN DE PRODUCTION (BIC sur les visitées, contrôle 0,43125 retrouvé) :
    #     0,4271 contre 0,43125 · 9 décisions changées · 4 paires discordantes, 1 gagnée,
    #     3 perdues — DÉFAVORABLE.
    # À quatre paires discordantes de chaque côté, la puissance est NULLE : la donnée ne distingue
    # pas le départage de son absence, et c'est la règle pré-enregistrée qui tranche. Elle tranche
    # NON, et c'est l'issue conservatrice : on n'ajoute pas un mécanisme dont le bénéfice n'est pas
    # mesurable et dont l'arbitre le plus proche de la production est défavorable.
    # L'admissibilité reste donc une ÉTIQUETTE publiée par candidat, qui traverse jusqu'à C.
    s.verification["m2_admissibilite"]["departage_mesure_puis_refuse"] = Dict{String,Any}(
        "fenetre_envisagee_bic" => FENETRE_INDECIDABLE_BIC,
        "arbitre_i_bic_sur_les_16" => Dict{String,Any}(
            "exactitude_sans" => 0.3833, "exactitude_avec" => 0.3875,
            "paires_discordantes" => 4, "gagnees" => 3, "verdict" => "adoptable"),
        "arbitre_ii_chemin_de_production" => Dict{String,Any}(
            "exactitude_sans" => 0.43125, "exactitude_avec" => 0.4270833333333333,
            "paires_discordantes" => 4, "gagnees" => 1, "verdict" => "defavorable"),
        "critere_ecrit_avant_la_mesure" =>
            "adopte si CHAQUE arbitre rend au moins autant de gains que de pertes",
        "decision" => "REFUSE — les RSE restent une etiquette seule dans M2",
        "puissance" => "nulle a 4 paires discordantes : la donnee ne distingue pas le departage de " *
                       "son absence, c'est la regle pre-enregistree qui tranche",
        "mesure_dans" => "docs/pillar_b_measurements/f3_ligne9_evaluation_kb_v8_2026-10-27.json")

    # L'adjudicateur départage DANS le pool d'arbitrage, pas dans le pool comparable : lui laisser
    # élever un candidat écarté par le filtre annulerait la restriction qu'on vient de poser.
    sel, runner_up, basis, adjudicator_pick, adjudicator_dbic =
        _m2_arbitre(pool_arbitrage, sel, bic_winner, runner_up, adj, adj_status)
    statut_admissibilite == "aucun_passe_le_filtre_covariance_repli_etiquete" &&
        (basis = basis * "_repli_aucun_admissible")

    # ⚠️ CE BLOC ÉTAIT PLACÉ JUSTE APRÈS `_select_structure`, ET C'ÉTAIT FAUX DEUX FOIS.
    # Mesuré le 2026-11-04 sur apod_drug_06 et 07 (jobs 1730350_8 et _9) : `UndefVarError: basis not
    # defined`, l'étage mort en M2 à la passe 1. `basis` ET `sel` ne sont créés dans CETTE portée
    # qu'à la ligne du `_m2_arbitre` ci-dessus, et mon bloc les lisait AVANT.
    # ⚠️ ET LA SECONDE FAUTE EST PIRE QUE LE PLANTAGE : même sans l'erreur, mon `sel = _rival` aurait
    # été ÉCRASÉ par l'affectation de `_m2_arbitre` trois lignes plus bas. Le seuil aurait été
    # calculé, enregistré, et SANS EFFET. La règle du propriétaire doit porter sur la structure
    # FINALEMENT retenue — celle que l'adjudicateur a pu changer —, pas sur le seul minimum de BIC.
    # La suite Julia était à 101/101 : aucun témoin ne conduisait la branche « seuil non franchi »
    # de bout en bout. Elle en a un maintenant (`test/transit_seuil_non_franchi.jl`).
    # ── LE SEUIL DE CHANGEMENT DE STRUCTURE S'APPLIQUE À LA PAIRE, ET IL NE SE PERD PAS ──────────
    #
    # ⚠️ DÉFAUT DE MA PREMIÈRE VERSION DE LA SYMÉTRISATION, relevé par O le 2026-11-04. En faisant
    # entrer le transit dans l'arbitrage à sa longueur cherchée, je rendais L2 inutile — et avec
    # elle disparaissait la règle du propriétaire du 02/11 : le transit ne remplace une structure
    # SANS transit que si son gain dépasse `MIN_BIC_GAIN_STRUCTURE` = 10, pénalité comprise.
    # `_select_structure` arbitre au minimum de BIC avec une fenêtre d'ÉGALITÉ de 10 — ce n'est pas
    # la même chose : la fenêtre départage par un critère secondaire, elle ne préfère pas le
    # sortant. Un transit qui gagnait d'UN point remplaçait donc la structure sans transit, et
    # personne ne l'avait vu. La symétrie porte sur l'EXPLORATION ; elle ne doit pas relâcher la
    # règle de DÉCISION.
    #
    # LA RÈGLE EST APPLIQUÉE PAR LA MÊME FONCTION, SANS NOUVELLE FORMULE, et sur le BIC **BRUT** :
    # `_m2_decision_transit_contre_latence` ajoute `+1 × log(nobs)` à ce qu'on lui donne, donc lui
    # passer `bic_brut` facture la longueur EXACTEMENT UNE FOIS — alors que lui passer le `bic` de
    # l'arbitrage, qui la porte déjà, la facturerait deux fois.
    #
    # ET LA COMPARAISON PORTE SUR LA MEILLEURE STRUCTURE **SANS TRANSIT**, pas seulement sur une
    # latence : la règle du propriétaire dit « dès qu'un transit est opposé à une structure sans
    # transit ». Une latence est le cas le plus fréquent (c'est un transit dégénéré), pas le seul.
    if !isempty(_longueur_avant_cherchee) && sel !== nothing &&
       sel.mname == _longueur_avant_cherchee
        _sans_tr = [c for c in pool_arbitrage
                    if !occursin("transit", c.mname) && isfinite(c.bic)]
        _av2 = get(s.verification, "m2_longueur_avant_arbitrage", Dict{String,Any}())
        _bb2 = get(_av2, "bic_brut", nothing)
        if isempty(_sans_tr)
            s.verification["m2_seuil_transit_contre_sans_transit"] = Dict{String,Any}(
                "exercee" => false,
                "motif" => "aucune structure SANS transit au BIC fini dans l'arbitrage : il n'y a " *
                           "pas de paire à qui opposer le seuil, et le transit n'a donc rien " *
                           "remplacé — la règle est sans objet, pas relâchée.")
        elseif _bb2 === nothing
            s.verification["m2_seuil_transit_contre_sans_transit"] = Dict{String,Any}(
                "exercee" => false,
                "motif" => "le BIC BRUT du transit cherché n'est pas disponible : la règle n'est " *
                           "PAS appliquée, et c'est dit plutôt que appliquée sur le BIC pénalisé, " *
                           "ce qui facturerait la longueur deux fois.")
            push!(s.warnings,
                "M2 : le seuil de changement de structure n'a PAS pu être opposé au transit " *
                "« $(sel.mname) » faute de son BIC brut — la décision reste celle du minimum de " *
                "BIC, sans le seuil de $(MIN_BIC_GAIN_STRUCTURE) points.")
        else
            _rival = _sans_tr[argmin([c.bic for c in _sans_tr])]
            _nobs_s = sum(length(sj.y) for sj in subjects)
            # ── LE REDÉMARRAGE SUR PLACE DES DEUX CÔTÉS, AVANT DE LIRE LE SEUIL ─────────────
            # Décision du propriétaire via O (2026-11-04), DERNIER changement de règle de la v1.6.
            # Mesuré sur F3 : le transit retenu gagne 4,4384 points en repartant de son propre θ,
            # et ce gain fait passer la décision de 9,3322 (latence gardée) à 13,7706 (le transit
            # remplace). La structure publiée dépendait d'un optimum manqué. Les DEUX côtés sont
            # relancés — la structure sans transit peut gagner aussi, et ne relancer que le transit
            # recréerait l'asymétrie que la symétrisation vient de fermer.
            _f_rt, _rec_rt = _m2_redemarrage_sur_place(engine, sel.mname, subjects, opts, sel.fit, s)
            _f_rl, _rec_rl = _m2_redemarrage_sur_place(engine, _rival.mname, subjects, opts,
                                                       _rival.fit, s)
            _dec_rd = _m2_redemarrage_paire(_rec_rt, _rec_rl)
            _pen_deja = Float64(sel.bic) - Float64(_bb2)
            if _dec_rd["applique"] === true
                sel = _remplacer_candidat!(String(sel.mname), _f_rt,
                                           get(iiv_levels, sel.mname, "full"), _pen_deja)
                _rival = _remplacer_candidat!(String(_rival.mname), _f_rl,
                                              get(iiv_levels, _rival.mname, "full"), nothing)
                _bb2 = _f_rt.bic
                _dec_rd["bic_brut_transit_apres"] = Float64(_bb2)
                _dec_rd["bic_sans_transit_apres"] = Float64(_rival.bic)
                _dec_rd["penalite_de_longueur_conservee"] = _pen_deja
            end
            _dec_rd["cote_transit"] = _rec_rt
            _dec_rd["cote_sans_transit"] = _rec_rl
            _dec_rd["site"] = "m2_seuil_transit_contre_sans_transit"
            s.verification["m2_redemarrage_sur_place"] = _dec_rd
            # Le gain est publié même quand la règle ne s'applique pas : c'est une mesure de
            # NON-CONVERGENCE, et une mesure qu'on jette parce qu'elle n'a pas servi à décider est
            # une mesure perdue.
            for (_cote, _r) in (("transit", _rec_rt), ("sans transit", _rec_rl))
                get(_r, "gain_ofv", 0.0) isa Real && get(_r, "gain_ofv", 0.0) > 1e-6 &&
                    push!(s.warnings,
                        "M2 : le redémarrage sur place du côté $(_cote) « $(_r["candidat"]) » a " *
                        "gagné $(round(Float64(_r["gain_ofv"]), digits=4)) point(s) d'OFV — " *
                        "l'ajustement de départ n'était donc PAS un optimum. " *
                        (_dec_rd["applique"] === true ? "Le redémarrage EST appliqué." :
                         "Il n'est PAS appliqué : $(_dec_rd["motif"])"))
            end
            _dec2 = _m2_decision_transit_contre_latence(Float64(_rival.bic), Float64(_bb2),
                                                        _nobs_s, MIN_BIC_GAIN_STRUCTURE)
            _dec2["redemarrage_sur_place_applique"] = _dec_rd["applique"]
            _dec2["exercee"] = true
            _dec2["transit"] = String(sel.mname)
            _dec2["sans_transit"] = String(_rival.mname)
            _dec2["bic_transit_dans_l_arbitrage"] = sel.bic
            _dec2["penalite_facturee_une_seule_fois"] =
                "la fonction ajoute log(nobs) au BIC BRUT qu'on lui passe ; le `bic` de " *
                "l'arbitrage la porte déjà et n'est PAS utilisé ici"
            if _dec2["remplace"] === true
                _dec2["remplace_applique"] = true
            else
                # Sous le seuil : la structure SANS transit est retenue. Ce n'est pas un échec de la
                # recherche — c'est la règle du propriétaire qui tient, et l'état doit le dire.
                _dec2["remplace_applique"] = false
                sel = _rival
                basis = basis * "+seuil_transit_non_franchi"
                push!(s.warnings,
                    "M2 : « $(_dec2["transit"]) » avait le meilleur BIC de l'arbitrage, mais son " *
                    "gain sur « $(_rival.mname) » ne vaut que $(_dec2["gain"]) point(s) " *
                    "(BIC brut $(round(Float64(_bb2), digits=4)) + pénalité de longueur " *
                    "$(_dec2["penalite_longueur"])) contre un seuil de " *
                    "$(MIN_BIC_GAIN_STRUCTURE) : la structure SANS transit est RETENUE. Un transit " *
                    "qui gagne de peu ne remplace pas une autre famille (propriétaire, 02/11).")
            end
            s.verification["m2_seuil_transit_contre_sans_transit"] = _dec2
            record!(s, "M2", _dec2["remplace"] === true ?
                    "le transit « $(_dec2["transit"]) » franchit le seuil contre « $(_rival.mname) »" :
                    "seuil NON franchi : « $(_rival.mname) » est retenue contre le transit " *
                    "« $(_dec2["transit"]) »", "bic"; details=_dec2)
        end
    end

    # ── LA LONGUEUR DE LA CHAÎNE DE TRANSIT : CHOISIE, OU DÉCLARÉE NON CHOISIE ───────────────
    #
    # LE DÉFAUT, mesuré le 18/10 sur la base de l'article
    # (`artifacts/pillar_b_f3_aadapt/base_v11/model_state.json`) : `structure = 2cmt_transit_Ffix`,
    # `n_transit = 3`, `n_transit_source = "default"`. La longueur de la chaîne — un axe de PREMIER
    # ORDRE, mesuré à 305 points d'OFV entre 3 et 4 le 2026-10-11, et à 168 points entre 4 et 7 par
    # le couloir O le 2026-10-06 — n'avait pas été CHOISIE. `chercher_longueur_de_chaine` existait,
    # était éprouvée par trois témoins (`test/chaine_recherche_locale.jl`) et facturait log(nobs)
    # par transfert comme le propriétaire l'a tranché le 13/10 : RIEN NE L'APPELAIT. Une fonction
    # juste que personne n'appelle laisse l'état parmi les 52/53 que la mesure du 10-11 a comptés.
    #
    # ELLE EST ALLUMÉE PAR DÉFAUT, ET MA PREMIÈRE RAISON DE NE PAS LE FAIRE ÉTAIT FAUSSE.
    # J'avais posé la recherche en opt-in au motif que l'évaluation APOD en cours (array 1619293)
    # ajustait des structures de transit en lisant M2 « EN PLACE depuis l'arbre partagé ». Le
    # couloir O l'a corrigé et la mesure lui donne raison : `scontrol show job` rend
    # `WorkDir=/scratch/berrap03/wt_tag_v11` pour 1619293, 1619380 et 1619361 — les trois tournent
    # depuis un worktree DÉTACHÉ, et leurs journaux le signent (« sed: can't read .git/HEAD: Not a
    # directory », parce que `.git` y est un FICHIER). Un commit dans l'arbre principal ne les
    # atteint pas. Le défaut est donc ALLUMÉ : la longueur se cherche, et une campagne qui la veut
    # fixée l'éteint EXPLICITEMENT (`PKDT_B_CHAINE_RECHERCHE=0`).
    #
    # ET QUAND ELLE EST ÉTEINTE, L'ÉTAT LE DIT. Sans l'avertissement ci-dessous, « la longueur vaut
    # 3 » et « la longueur a été cherchée et vaut 3 » se lisent exactement pareil — c'est la réserve
    # que le couloir O a posée sur la base v1.1, et elle tenait à l'absence d'une phrase. Elle sert
    # maintenant aux campagnes « longueur fixée », qui sont une SENSIBILITÉ déclarée et non un
    # oubli : la base v11 en est une.
    # ⚠️ L1 EST SAUTÉE SI LA RETENUE EST LE CANDIDAT DÉJÀ CHERCHÉ AVANT L'ARBITRAGE. Sinon la même
    # recherche serait relancée sur le même candidat : le journal la rendrait peu coûteuse, mais elle
    # ré-adopterait et RE-PÉNALISERAIT, donc le BIC de l'arbitrage porterait deux fois log(nobs).
    # ⚠️ ET ELLE N'EST PAS SAUTÉE SI LA RETENUE EST UN *AUTRE* TRANSIT : l'arbitrage peut retenir un
    # transit que la recherche n'a pas vu — on cherche le meilleur au BIC, et l'admissibilité ou le
    # pool comparable peuvent écarter celui-là. La longueur de l'autre n'a alors jamais été cherchée,
    # et L1 garde tout son rôle. C'est le « chemin frère » qu'il ne faut pas oublier.
    if occursin("transit", sel.mname) && sel.mname == _longueur_avant_cherchee
        s.verification["m2_chaine"] = Dict{String,Any}(
            "exercee" => false,
            "motif" => "la longueur de « $(sel.mname) » a déjà été cherchée AVANT l'arbitrage " *
                       "(voir `m2_longueur_avant_arbitrage`) : la relancer ici re-pénaliserait le " *
                       "même candidat une seconde fois.",
            "retenu" => String(sel.mname))
        s.n_transit = let _m = match(r"_n(\d+)$", sel.mname)
            _m === nothing ? s.n_transit : parse(Int, _m.captures[1])
        end
        s.n_transit_source = "estimated"
        basis = basis * "+chain_length_searched_before"
    elseif occursin("transit", sel.mname)
        _niv_sel = _niveau_comparable(get(iiv_levels, sel.mname, "full"))
        _k0 = s.n_transit > 0 ? s.n_transit : n_transit_pk()
        _src0 = isempty(s.n_transit_source) ? "default" : s.n_transit_source
        if !_chaine_recherche_active()
            push!(s.warnings,
                "M2 : la LONGUEUR de la chaîne de transit n'a PAS été cherchée — $(sel.mname) a " *
                "été ajustée à n=$(_k0), source « $(_src0) ». La recherche est allumée par " *
                "défaut : elle a donc été ÉTEINTE explicitement " *
                "(PKDT_B_CHAINE_RECHERCHE=0, ou --chaine-recherche false), ce qui fait de ce run " *
                "une campagne À LONGUEUR FIXÉE. C'est un axe de premier ordre (305 points d'OFV " *
                "entre n=3 et n=4, mesuré le 2026-10-11) : la structure retenue est la meilleure " *
                "À CETTE LONGUEUR, et non la meilleure.")
        elseif _src0 == "operator_declared"
            push!(s.warnings,
                "M2 : longueur de chaîne DÉCLARÉE par l'opérateur (n=$(_k0)) — la recherche est " *
                "allumée mais elle ne passe pas devant une déclaration. Retirer PKDT_B_N_TRANSIT " *
                "pour la laisser chercher.")
        elseif _k0 < _M2_CHAINE_K_MIN
            # Même garde que L1 : un départ sous le plancher ferait LEVER la recherche sur ses
            # bornes, là où il n'y a aucune erreur d'orchestration. On saute, et on l'écrit.
            s.verification["m2_chaine"] = Dict{String,Any}(
                "exercee" => false,
                "motif" => "départ n=$(_k0) SOUS le plancher $(_M2_CHAINE_K_MIN) : la recherche " *
                           "est sautée et la longueur de départ est gardée",
                "retenu" => String(sel.mname))
        else
            # ── RÈGLE 1 : LA COMPARAISON EST À L'IDENTIQUE — ET ON LA REND IDENTIQUE ─────────
            # Première version : une porte qui SAUTAIT la recherche quand le niveau d'IIV du
            # gagnant n'était pas « full », au motif que les pas, eux, s'ajustent par `engine_fit`
            # à masque plein. Mesuré le 18/10 sur le témoin du pipeline : le niveau vaut
            # `full_not_converged` dès qu'un ajustement ne converge pas et `full_pruned` dès qu'un
            # η dilaté est élagué — la porte sautait donc la recherche dans les cas les plus
            # COURANTS, et pour un motif qu'on peut supprimer au lieu de le subir.
            # Le MASQUE d'IIV du gagnant, sa forme d'erreur et sa source de lecture sont donc
            # passés à la recherche. Chaque pas s'ajuste exactement comme le départ : même masque,
            # même nombre de départs, même fichier relu, même forme d'erreur. Seule la longueur
            # change — ce que la règle 1 demande, et qu'une porte ne faisait que CONSTATER.
            _kwf = _m2_fichier_kw(engine, s)
            _nom_k, _fit_k, _chemin_k = chercher_longueur_de_chaine(
                engine, sel.mname, subjects, init_ov; opts=opts, k_depart=_k0,
                fit_depart=sel.fit, max_fits=_chaine_max_fits(), k_min=_M2_CHAINE_K_MIN,
                journal=joinpath(s.outdir, "M2_chaine"),
                iiv_mask=copy(sel.fit.iiv_mask), n_perturb=2, _kwf...)
            # ⚠️ UN DÉPART NON CONVERGÉ AFFAIBLIT LA DÉCISION, SANS L'INTERDIRE. Le ΔBIC reste une
            # comparaison à l'identique — les deux côtés portent le même défaut — mais une longueur
            # choisie depuis un point qui n'a pas convergé est une preuve plus faible, et l'état
            # doit le dire plutôt que de rendre un `estimated` qui se lit comme les autres.
            _niv_sel == "full" || push!(s.warnings,
                "M2 : longueur de chaîne cherchée depuis un départ à IIV « $(_niv_sel) » — la " *
                "comparaison reste à l'identique (même masque passé à chaque pas), mais une " *
                "longueur choisie depuis un point non convergé est une preuve plus faible.")
            # Le chemin part dans l'état : une décision de longueur ne se relit pas sans les BIC
            # qu'elle a comparés NI la pénalité qu'elle facturait. `NaN` devient `nothing`, parce
            # qu'un BIC absent n'est pas un BIC nul.
            _pur(x) = x isa Real ? (isfinite(x) ? x : nothing) : x
            s.verification["m2_chaine"] = Dict{String,Any}(
                "n_depart" => _k0, "source_depart" => _src0, "retenu" => _nom_k,
                "iiv_level_depart" => _niv_sel,
                "max_fits" => _chaine_max_fits(),
                "penalite" => "log(nobs) par transfert (propriétaire, 13/10)",
                # ⚠️ LE CHAMP `k` DU NamedTuple S'ÉCRIT `n` SUR LE DISQUE, et ce n'est pas un
                # détail de style : `artifacts/s1_chaine_woillard/CHAINE_RECHERCHE.json`, l'artefact
                # de la mesure Bchaine citée par l'article, écrit déjà `n`. Deux noms pour la même
                # quantité sur le disque m'ont fait conclure le 18/10 qu'un pas ne consignait PAS sa
                # longueur — j'ai cherché `k`, le fichier portait `n` — et j'ai failli signaler un
                # défaut de provenance inexistant. Une seule convention, celle qui existe déjà.
                "chemin" => [Dict{String,Any}((kk === :k ? "n" : String(kk)) => _pur(getfield(p, kk))
                                              for kk in keys(p)) for p in _chemin_k])
            # ⚠️ ON COMPARE LA LONGUEUR, PAS LE NOM. La recherche rend toujours un nom SUFFIXÉ
            # (`1cmt_transit_Ffix_n3`) alors que le gagnant du treillis porte le nom NU
            # (`1cmt_transit_Ffix`, dont la longueur est le défaut). Comparer les noms ferait
            # croire à un changement là où il n'y en a aucun, et paierait un ajustement de plus
            # pour reconstruire un candidat identique.
            _mk = match(r"_n(\d+)$", _nom_k)
            _k_ret = _mk === nothing ? _k0 : parse(Int, _mk.captures[1])
            if _k_ret != _k0 && _fit_k !== nothing
                # Un ajustement RELU du journal est un enregistrement RÉDUIT : il n'a ni RSE, ni η,
                # ni diagnostics, et le pool en a besoin. Dans ce cas seulement, on le repaie.
                _relu = !(_fit_k isa EngineFit) ||
                        (_fit_k isa NamedTuple && get(_fit_k, :depuis_le_journal, false))
                # Le repaiement part du θ DU JOURNAL (2026-11-04) : l'init de l'étage est le départ
                # que la règle des deux départs a pu écarter. Même correctif que L1, même motif.
                _init_relu_k, _mot_relu_k = (_relu && hasproperty(_fit_k, :theta)) ?
                    _m2_init_depuis_journal(_nom_k, _fit_k.theta) :
                    (nothing, _relu ? "l'enregistrement relu ne porte pas de θ" : "")
                if _relu
                    s.verification["m2_chaine"]["init_du_repaiement"] = _mot_relu_k
                    hasproperty(_fit_k, :bic) && isfinite(_fit_k.bic) &&
                        (s.verification["m2_chaine"]["bic_decide"] = Float64(_fit_k.bic))
                end
                _c2 = _relu ? ajuster!(_nom_k; init=_init_relu_k) :
                              ajuster!(_nom_k; fit_pret=_fit_k, niveau_pret="full")
                if _relu && _c2 !== nothing && hasproperty(_fit_k, :bic) && isfinite(_fit_k.bic)
                    s.verification["m2_chaine"]["ecart_bic_adopte_vs_decide"] =
                        round(_c2.bic - Float64(_fit_k.bic), digits=4)
                end
                if _c2 === nothing
                    push!(s.warnings,
                        "M2 : la longueur $(_nom_k) gagnait sur le BIC pénalisé, mais son candidat " *
                        "n'a pas pu être construit — la longueur de départ est gardée, et la " *
                        "décision de longueur de ce run est donc SANS EFFET.")
                else
                    sel = _c2
                    _rejoindre_le_pool!(_c2)
                    basis = basis * "+chain_length_searched"
                    s.n_transit = _k_ret
                    s.n_transit_source = "estimated"
                end
            else
                # Cherchée, et la longueur de départ a gagné. C'est un RÉSULTAT, pas un défaut :
                # `estimated` sans changement de nom dit « on a payé pour le savoir ».
                s.n_transit = _k0
                s.n_transit_source = "estimated"
                basis = basis * "+chain_length_searched"
            end
        end
    # ── CORRECTION 4 DU GEL : UNE LATENCE EST OPPOSÉE AU TRANSIT (propriétaire via O, 02/11) ──────
    #
    # POURQUOI. Une latence est un transit DÉGÉNÉRÉ (`_m2_jumeau_transit`), et le treillis leur donne
    # deux noms qu'aucune comparaison ne rapproche : `2cmt_lag_Ffix` gagne, et le transit n'est plus
    # jamais revu, alors qu'il décrit la MÊME absorption avec une longueur au lieu d'un délai. Le
    # treillis les départageait donc par leur seul BIC NU — sans facturer au transit la longueur
    # qu'il faut CHERCHER, et sans lui donner la chance de cette recherche.
    #
    # ⚠️ ET CETTE PASSE NE PEUT PAS EXISTER SANS LA RECHERCHE DE LONGUEUR : opposer la latence au
    # transit à sa longueur PAR DÉFAUT serait l'opposer à un candidat qu'on n'a pas choisi. Quand la
    # recherche est éteinte, la comparaison est donc SAUTÉE et l'état le dit — une garde conditionnée
    # à une déclaration est désarmée par l'absence de cette déclaration, et un silence ici se lirait
    # comme « le transit a perdu ».
    elseif (_jumeau = _m2_jumeau_transit(sel.mname)) !== nothing
        _nobs_l = sum(length(sj.y) for sj in subjects)
        # ⚠️ L2 EST SAUTÉE SI LE JUMEAU A DÉJÀ ÉTÉ OPPOSÉ DANS L'ARBITRAGE, À SA LONGUEUR CHERCHÉE,
        # ET POUR DEUX RAISONS QUI SE CUMULENT. (1) La comparaison A DÉJÀ EU LIEU : le jumeau est
        # entré dans l'arbitrage avec sa longueur choisie et sa pénalité, et il a perdu — la refaire
        # ici ne pose pas une question neuve. (2) Elle DOUBLERAIT LA PÉNALITÉ :
        # `_m2_decision_transit_contre_latence` ajoute `+1 × log(nobs)` au BIC qu'on lui donne, et
        # ce BIC porte déjà la pénalité depuis la recherche avant arbitrage. Facturer deux fois la
        # même longueur ferait perdre le transit par une règle appliquée en double.
        # Le jumeau est comparé par sa BASE : la recherche rend un nom SUFFIXÉ (`…_n5`) quand le
        # jumeau du treillis ne l'est pas.
        _base_cherchee = replace(_longueur_avant_cherchee, r"_n\d+$" => "")
        if !isempty(_longueur_avant_cherchee) && _base_cherchee == replace(String(_jumeau), r"_n\d+$" => "")
            _av = get(s.verification, "m2_longueur_avant_arbitrage", Dict{String,Any}())
            s.verification["m2_transit_contre_latence"] = Dict{String,Any}(
                "exercee" => false, "latence" => String(sel.mname),
                "jumeau" => String(_longueur_avant_cherchee),
                "motif" => "le jumeau transit a été opposé à la latence DANS l'arbitrage, à sa " *
                           "longueur cherchée et avec sa pénalité (voir " *
                           "`m2_longueur_avant_arbitrage`), et il a perdu. Refaire la comparaison " *
                           "ici facturerait log(nobs) une SECONDE fois sur le même candidat.",
                "bic_latence" => sel.bic,
                "bic_jumeau_brut" => get(_av, "bic_brut", nothing),
                "bic_jumeau_dans_l_arbitrage" => get(_av, "bic_arbitrage", nothing),
                "penalite_deja_payee" => get(_av, "penalite_payee", nothing))
            record!(s, "M2", "latence « $(sel.mname) » gardée : le jumeau transit a perdu DANS " *
                             "l'arbitrage, à sa longueur cherchée", "bic";
                    details=s.verification["m2_transit_contre_latence"])
        elseif !_chaine_recherche_active()
            push!(s.warnings,
                "M2 : la latence « $(sel.mname) » n'a PAS été opposée au transit « $(_jumeau) » — " *
                "la comparaison exige la recherche de longueur, qui est ÉTEINTE " *
                "(PKDT_B_CHAINE_RECHERCHE=0). Une latence est un transit dégénéré : ce run n'a " *
                "donc pas tranché cet axe, il a gardé la latence par défaut.")
            s.verification["m2_transit_contre_latence"] = Dict{String,Any}(
                "exercee" => false, "latence" => sel.mname, "jumeau" => _jumeau,
                "motif" => "recherche de longueur éteinte")
        else
            _kwf_l = _m2_fichier_kw(engine, s)
            # ⚠️ LE MASQUE D'IIV ET L'INIT SE TRADUISENT PAR RÔLE — ET C'EST CE QUI MANQUAIT.
            # Première version : `iiv_mask=copy(sel.fit.iiv_mask)`, recopié de la branche transit
            # ci-dessus, où toutes les longueurs d'une même chaîne portent les MÊMES paramètres. Ici
            # non : `1cmt_lag_Ffix` a [KA, TLAG, CL, V] et `1cmt_transit_Ffix` a [KTR, CL, V]. Un
            # masque de 4 passé à un modèle de 3 faisait LEVER chaque ajustement, et la passe
            # consignait honnêtement « un BIC manque » — donc une comparaison qui n'avait jamais
            # lieu, sous un enregistrement qui se lisait comme exercé. Mesuré sur le témoin de bout
            # en bout (job 1719376) : `bic_transit_brut = null` aux deux longueurs.
            # On réutilise la règle du gel déjà éprouvée en M7 (`_m7_masque_traduit`, témoin
            # `m7_iiv_traduite.jl`) plutôt que d'en écrire une seconde : η traduit par rôle
            # (KA↔KTR, V↔V1), AUCUN η sur un paramètre nouveau, et le TLAG — qui n'a pas de rôle
            # chez le transit — perd le sien.
            _cibles_t = collect(String, PK_MODELS[_jumeau].params)
            # ⚠️ LES NOMS VIENNENT DE L'AJUSTEMENT SÉLECTIONNÉ, JAMAIS DE `s.param_names`.
            # En M7 l'idiome `(s.param_names, s.iiv_mask)` est juste, parce que `s` EST le modèle
            # courant. En M2, `s.param_names` n'est réécrit qu'à la fin de l'étage (ligne ~1400) :
            # ici il porte encore la structure d'ENTRÉE. Mesuré le 2026-11-03 sur `aadapt_f3`
            # (v1.6.4) — entrée `1cmt_oral_Ffix` [KA, CL, V] contre la latence `2cmt_lag_Ffix` à
            # 6 paramètres — le transit était opposé avec 3 η au lieu de 5, soit 2 ω de pénalité
            # BIC en moins, sur une décision gagnée de 15,76 points. `sel.fit.param_names` est la
            # même face que `sel.fit.iiv_mask`, donc les deux ne peuvent plus se désaccorder.
            _mask_t, _ne_lat, _ne_tra, _eta_perdus_t, _ = _m7_masque_traduit(
                collect(String, sel.fit.param_names), sel.fit.iiv_mask, _cibles_t)
            _init_t = Dict{String,Float64}()
            for (pn, vv) in init_ov
                _t = _m7_traduit_param(String(pn), _cibles_t)
                _t === nothing || (_init_t[_t] = Float64(vv))
            end
            _nom_t, _fit_t, _chemin_t = chercher_longueur_de_chaine(
                engine, _jumeau, subjects, _init_t; opts=opts,
                k_depart=_M2_LATENCE_K_MIN, k_min=_M2_LATENCE_K_MIN, k_max=_M2_LATENCE_K_MAX,
                max_fits=4, journal=joinpath(s.outdir, "M2_latence_transit"),
                iiv_mask=_mask_t, n_perturb=2, _kwf_l...)
            _mt = match(r"_n(\d+)$", _nom_t)
            _k_t = _mt === nothing ? _M2_LATENCE_K_MIN : parse(Int, _mt.captures[1])
            _bic_t = _fit_t === nothing ? NaN : Float64(_fit_t.bic)
            # ── LE REDÉMARRAGE SUR PLACE DES DEUX CÔTÉS, AVANT DE LIRE LE SEUIL ─────────────
            # Même règle qu'au site L1 (propriétaire via O, 2026-11-04) : les DEUX côtés de la
            # paire, ou aucun. Ici la LATENCE est `sel` et le transit est `_nom_t`. ⚠️ Le masque du
            # transit est FOURNI (`_mask_t`, traduit par rôle) : un `_fit_t` relu du journal n'en
            # porte pas, et sans cela la paire serait bloquée à chaque reprise — une garde
            # conditionnée à une pièce absente est désarmée par son absence.
            _f_rt2, _rec_rt2 = _m2_redemarrage_sur_place(engine, _nom_t, subjects, opts, _fit_t, s;
                                                         masque=_mask_t)
            _f_rl2, _rec_rl2 = _m2_redemarrage_sur_place(engine, sel.mname, subjects, opts,
                                                         sel.fit, s)
            _dec_rd2 = _m2_redemarrage_paire(_rec_rt2, _rec_rl2)
            if _dec_rd2["applique"] === true
                # `_fit_t` est RÉAFFECTÉ : tout l'aval (l'adoption par `fit_pret`, le test `_relu_t`)
                # transporte alors l'ajustement redémarré, et non celui que la décision a dépassé.
                _fit_t = _f_rt2
                _bic_t = Float64(_f_rt2.bic)
                sel = _remplacer_candidat!(String(sel.mname), _f_rl2,
                                           get(iiv_levels, sel.mname, "full"), nothing)
                _dec_rd2["bic_transit_apres"] = _bic_t
                _dec_rd2["bic_latence_apres"] = Float64(sel.bic)
            end
            _dec_rd2["cote_transit"] = _rec_rt2
            _dec_rd2["cote_sans_transit"] = _rec_rl2
            _dec_rd2["site"] = "m2_transit_contre_latence"
            s.verification["m2_redemarrage_sur_place"] = _dec_rd2
            for (_cote2, _r2) in (("transit", _rec_rt2), ("latence", _rec_rl2))
                get(_r2, "gain_ofv", 0.0) isa Real && get(_r2, "gain_ofv", 0.0) > 1e-6 &&
                    push!(s.warnings,
                        "M2 : le redémarrage sur place du côté $(_cote2) « $(_r2["candidat"]) » a " *
                        "gagné $(round(Float64(_r2["gain_ofv"]), digits=4)) point(s) d'OFV — " *
                        "l'ajustement de départ n'était donc PAS un optimum. " *
                        (_dec_rd2["applique"] === true ? "Le redémarrage EST appliqué." :
                         "Il n'est PAS appliqué : $(_dec_rd2["motif"])"))
            end
            _dec = _m2_decision_transit_contre_latence(Float64(sel.bic), _bic_t, _nobs_l,
                                                       MIN_BIC_GAIN_STRUCTURE)
            _dec["redemarrage_sur_place_applique"] = _dec_rd2["applique"]
            _dec["exercee"] = true
            _dec["latence"] = sel.mname
            _dec["transit_retenu"] = _nom_t
            _dec["n_transit"] = _k_t
            _dec["fenetre"] = [_M2_LATENCE_K_MIN, _M2_LATENCE_K_MAX]
            # ⚠️ LA BORNE ATTEINTE EST DITE. Un optimum sur le bord de la fenêtre signifie qu'une
            # chaîne au-delà n'a PAS été essayée : c'est la fenêtre qui a décidé, pas les données, et
            # un `n_transit = 5` muet se lirait comme un optimum.
            _dec["n_eta_latence"] = _ne_lat
            _dec["n_eta_transit"] = _ne_tra
            _dec["eta_sans_role_chez_le_transit"] = _eta_perdus_t
            _dec["borne_atteinte"] = _k_t == _M2_LATENCE_K_MIN ? "k_min" :
                                     _k_t == _M2_LATENCE_K_MAX ? "k_max" : ""
            isempty(_dec["borne_atteinte"]) || push!(s.warnings,
                "M2 : la longueur retenue pour opposer le transit à la latence est au BORD de la " *
                "fenêtre [$(_M2_LATENCE_K_MIN), $(_M2_LATENCE_K_MAX)] (n=$(_k_t), bord " *
                "« $(_dec["borne_atteinte"]) ») — une chaîne au-delà n'a pas été essayée.")
            s.verification["m2_transit_contre_latence"] = _dec
            if _dec["remplace"] === true
                # ⚠️ ON ADOPTE L'AJUSTEMENT QUI A DÉCIDÉ, PAS UN AUTRE — et cette ligne était un
                # `ajuster!(_nom_t)` nu, donc un RÉ-AJUSTEMENT À FROID depuis `init_ov`.
                #
                # MESURÉ LE 2026-11-03 sur l'A/B apparié de v1.6.6 (job 1727274_36, aadapt_f3) : le
                # journal `CHAINE_FIT_n5` qui a emporté la décision portait OFV −7174,6182 / BIC
                # −7093,6050 / ω₁ 0,3413, et l'état de M2 a reçu OFV −6914,5407 / BIC −6833,5275 /
                # ω₁ 2,4419 — 260,08 points d'écart, et ω₁ = 2,44 est la signature du bassin
                # effondré que la recherche venait justement d'éviter. L'état aurait donc publié un
                # transit 234,39 points PIRE que la latence qu'il remplace : une RÉGRESSION produite
                # par une décision JUSTE dont la pièce n'est pas transportée.
                #
                # Le commentaire de `fit_pret` dans `ajuster!` décrivait déjà ce défaut : « un second
                # ajustement à graine identique n'est pas garanti identique, donc le pool porterait
                # un BIC différent de celui sur lequel la décision a été prise ». L1 (la recherche de
                # longueur, ligne ~1242) applique l'idiome ; cette passe-ci, écrite le 02/11 avec la
                # correction 4 du gel, ne l'avait pas reprise. Un refus sur un chemin est un silence
                # sur son frère.
                #
                # Le défaut PRÉEXISTE au correctif des deux départs : il dormait parce que le transit
                # ne gagnait jamais, l'ajustement effondré lui faisant perdre la comparaison. Réparer
                # l'ajustement a réveillé la branche.
                _relu_t = !(_fit_t isa EngineFit) ||
                          (_fit_t isa NamedTuple && get(_fit_t, :depuis_le_journal, false))
                # Le niveau d'IIV du jumeau est le SIEN, lu sur le masque traduit, et il appartient
                # au pool « full » (voir `_niveau_comparable`) : hors du pool, son BIC ne serait pas
                # opposable à celui de la latence et le remplacement ne s'appliquerait pas.
                _niv_t = all(_mask_t) ? "full" : "full_traduit_par_role"
                if _relu_t
                    # ⚠️ UNE REPRISE REPART À FROID, ET ON LE DIT AU LIEU DE LE SUBIR. Un ajustement
                    # RELU du journal est un enregistrement RÉDUIT (ni RSE, ni η, ni diagnostics) que
                    # le pool ne peut pas porter : il faut le repayer, et rien ne garantit qu'il
                    # retombe au même endroit. Les deux BIC sont NOMMÉS pour que l'écart se lise.
                    push!(s.warnings,
                        "M2 : le transit « $(_nom_t) » a été RELU du journal (reprise) — son " *
                        "ajustement est donc REPAYÉ, depuis le θ du journal, et le BIC publié peut " *
                        "encore différer de celui qui a décidé " *
                        "($(round(_dec["bic_transit_brut"], digits=4))). " *
                        "Comparer les deux avant de citer ce modèle.")
                end
                # Le repaiement part du θ DU JOURNAL (2026-11-04) : voir `_m2_init_depuis_journal`.
                _init_relu_t, _mot_relu_t = (_relu_t && hasproperty(_fit_t, :theta)) ?
                    _m2_init_depuis_journal(_nom_t, _fit_t.theta) :
                    (nothing, _relu_t ? "l'enregistrement relu ne porte pas de θ" : "")
                _relu_t && (_dec["init_du_repaiement"] = _mot_relu_t)
                _c_t = _relu_t ? ajuster!(_nom_t; init=_init_relu_t) :
                                 ajuster!(_nom_t; fit_pret=_fit_t, niveau_pret=_niv_t)
                # Le BIC effectivement EMPORTÉ, à côté de celui qui a décidé : un écart ici n'est
                # pas une donnée manquante, c'est un ré-ajustement qui n'est pas retombé au même
                # endroit, et il doit se lire dans l'enregistrement de la décision.
                _c_t === nothing || (_dec["bic_adopte"] = _c_t.bic)
                _c_t === nothing || (_dec["ecart_bic_adopte_vs_decide"] =
                    round(_c_t.bic - _dec["bic_transit_brut"], digits=4))
                _c_t === nothing || (_dec["ajustement_repaye_a_froid"] = _relu_t)
                if _c_t === nothing
                    push!(s.warnings,
                        "M2 : le transit « $(_nom_t) » battait la latence « $(sel.mname) » de " *
                        "$(_dec["gain"]) point(s), mais son candidat n'a pas pu être construit — " *
                        "la latence est gardée, et cet axe est donc NON TRANCHÉ pour ce run.")
                    _dec["remplace_applique"] = false
                else
                    sel = _c_t
                    _rejoindre_le_pool!(_c_t)
                    basis = basis * "+transit_vs_lag"
                    s.n_transit = _k_t
                    s.n_transit_source = "estimated"
                    _dec["remplace_applique"] = true
                end
            else
                _dec["remplace_applique"] = false
            end
            record!(s, "M2", _dec["remplace"] === true ?
                    "transit « $(_nom_t) » remplace la latence « $(_dec["latence"]) »" :
                    "latence « $(_dec["latence"]) » gardée contre le transit « $(_nom_t) »",
                    "bic"; details=_dec)
        end
    end

    # ── Étiquette d'estimabilité — elle ne doit pas mentir à C ────────────────
    periph = peripheral_max_rse_engine(sel.m, sel.fit)
    statut, raisons, inconnu = _struct_gate_verdict(sel.core_rse, sel.iwres, sel.vpc)
    estim = !sel.converged ? "not_converged" :
            statut === :fail ? "weak_or_collapsed" :
            statut === :unknown ? "undetermined_diagnostics" :
            (!ismissing(periph) && periph > STRUCT_RSE_MAX_PCT) ? "core_identified_periphery_weak" :
            "identified"

    # ── Mise à jour de l'état ────────────────────────────────────────────────
    f = sel.fit
    s.structure = sel.mname
    s.structure_parallel = runner_up === nothing ? "" : runner_up.mname

    # ── TOUS les candidats, pas seulement les deux premiers ───────────────────
    # Le Pilier C calcule `bic_pick = min(bic)` sur `structural_candidates`
    # (`reconciliation/engine.py:95-99`). Cette liste était VIDE, donc C rendait
    # `chosen_structure = null` : le handover était cassé en production.
    # Ne verser QUE le pool comparable : C prend le minimum sans savoir que des BIC à niveaux d'IIV
    # différents ne se comparent pas, et lui donner tout le monde réintroduirait chez lui le biais
    # que `comparable_pool` corrige ici. Les rescapés partent à côté, sans BIC opposable.
    fiche(c) = Dict{String,Any}(
        "model_id" => c.mname,
        "bic" => isfinite(c.bic) ? c.bic : nothing,
        # ⚠️ `bic` EST LA QUANTITÉ DE L'ARBITRAGE, `bic_brut` EST L'AJUSTEMENT, et ils ne diffèrent
        # que pour le candidat transit dont la longueur a été cherchée (+1 × log(nobs)). Les DEUX
        # traversent, parce que les consommateurs n'en veulent pas le même : le Pilier C re-choisit
        # au minimum de BIC et doit voir la pénalité ; `scripts/pillar_b/score_apod.py` compare le
        # BIC du modèle RETENU au BIC du candidat GÉNÉRATEUR et doit voir le brut — sans quoi son
        # `delta_bic_choisi_moins_generateur`, qui est la métrique APOD de l'article, serait faux de
        # log(nobs). Un champ qui n'existerait que d'un côté est le défaut du 2026-10-04.
        "bic_brut" => isfinite(c.bic_brut) ? c.bic_brut : nothing,
        "iiv_level" => get(iiv_levels, c.mname, "full"),
        "converged" => c.converged,
        "core_rse_pct" => (c.core_rse === missing || !isfinite(_num(c.core_rse))) ? nothing : _num(c.core_rse),
        "iwres_frac_within_2" => isfinite(_num(c.iwres)) ? _num(c.iwres) : nothing,
        "vpc90_coverage" => isfinite(_num(c.vpc)) ? _num(c.vpc) : nothing,
        "is_primary" => c.mname == sel.mname,
        "is_parallel" => runner_up !== nothing && c.mname == runner_up.mname,
        # LIGNE 9 (a) : le Pilier C prend `min(bic)` sur cette liste. Sans l'admissibilité, il
        # reprendrait un candidat que M2 vient d'exclure de son propre arbitrage.
        "admissible" => c.adm.admissible,
        "admissibilite_motifs" => c.adm.motifs)
    s.structural_candidates = [fiche(c) for c in pool]
    s.structural_rescued = [merge(fiche(c), Dict{String,Any}(
        "bic_comparable" => false,
        "raison" => "ajusté à un niveau d'IIV ($(get(iiv_levels, c.mname, "?"))) différent du pool " *
                    "($(pool_level)) — conservé pour C, mais son BIC n'est pas opposable"))
        for c in cands if !(c.mname in [p.mname for p in pool])]
    # ── LES TRONQUÉS REJOIGNENT LE MÊME CANAL, pour la même raison ───────────────────────────
    # `structural_rescued` existe exactement pour « conservé pour C, mais BIC non opposable ». Un
    # candidat tronqué par le budget est ce cas-là, et il doit traverser la frontière : sans lui, le
    # Pilier C lit `structural_candidates` comme la liste de ce qui a été essayé.
    # ⚠️ Son `bic` est `nothing`, et ce n'est pas une donnée manquante : c'est « non évalué ». La
    # distinction est dans `raison`, parce qu'un consommateur qui ne lit que `bic` ne doit pas
    # pouvoir confondre un candidat tronqué avec un candidat mauvais.
    for t in tronques
        push!(s.structural_rescued, Dict{String,Any}(
            "model_id" => t.model, "bic" => nothing, "iiv_level" => "-",
            "converged" => false, "core_rse_pct" => nothing,
            "iwres_frac_within_2" => nothing, "vpc90_coverage" => nothing,
            "is_primary" => false, "is_parallel" => false, "bic_comparable" => false,
            "status" => "not_evaluated_within_budget",
            "secondes_consommees" => t.secondes,
            "raison" => "NON ÉVALUÉ dans le budget par candidat " *
                        "($(_fit_budget_seconds()) s) après $(t.secondes) s — exclu de " *
                        "l'arbitrage du BIC parce que le BIC d'une optimisation tronquée n'est pas " *
                        "comparable à celui d'une convergée. « Non évalué » n'est pas « mauvais »."))
    end
    s.structure_basis = basis
    s.estimability = estim
    # Par paramètre (`parameter_estimability`, adaptateur) : le drapeau ci-dessus est modèle-entier
    # et C bloque une covariable sur le paramètre qu'elle touche. Même seuil de RSE que la porte.
    s.estimability_by_parameter = parameter_estimability(sel.fit; rse_max=STRUCT_RSE_MAX_PCT,
                                                         converged=sel.converged)
    s.param_names = copy(f.param_names)
    s.theta = copy(f.theta); s.omega = copy(f.omega); s.iiv_mask = copy(f.iiv_mask)
    s.rse_pct = f.rse === missing ? Float64[] : copy(f.rse)
    s.sigma_add = f.sigma_add; s.sigma_prop = f.sigma_prop
    _poser_erreur_residuelle!(s, f.err_model, "M2")
    s.bic = f.bic; s.ofv = f.ofv; s.converged = f.converged
    # ⚠️ « RÉDUITE POUR CONVERGER » EST UNE CAUSE, PAS UN COMPTE D'η. Sous `--iiv`, le niveau n'est
    # pas "full" et l'IIV n'a pourtant été réduite par RIEN — c'est la publication qui l'a fixée.
    # `scripts/pillar_b/rapport_run.py` (ligne ~1522) imprime ce champ tel quel : le laisser vrai
    # ferait dire au rapport, donc à l'article, que notre moteur a rogné l'IIV là où la publication
    # l'avait spécifiée. Le compte d'η se lit sur le masque ; ce champ ne porte que la CAUSE.
    _niv_final = _niveau_comparable(get(iiv_levels, sel.mname, "full"))
    s.iiv_reduced_for_convergence = _niv_final != "full" && !startswith(_niv_final, "imposed")
    cm = empty_covmodel_g(length(subjects))
    appliquer_diagnostics!(s, fit_feature_row_engine(subjects, sel.m, f, cm), f)

    s.iiv_reduced_for_convergence &&
        push!(s.warnings, "M2 : « $(sel.mname) » n'a convergé qu'avec une IIV $(iiv_levels[sel.mname]) " *
                          "— information d'estimabilité, à transmettre à C")
    isempty(rescapes) ||
        push!(s.warnings, "M2 : $(join(rescapes, ", ")) rescapé(s) par l'échelle IIV à un autre " *
                          "niveau que le pool ($(pool_level)) — conservé(s) pour C, exclu(s) de " *
                          "l'arbitrage BIC (leur BIC n'est pas comparable)")
    estim in ("identified",) ||
        push!(s.warnings, "M2/estimabilité : $estim" * (isempty(raisons) ? "" : " ($(join(raisons, ", ")))"))

    record!(s, "M2", "structure = $(sel.mname)" *
            (isempty(s.structure_parallel) ? "" : " (parallèle : $(s.structure_parallel))"),
            basis; delta_bic=runner_up === nothing ? NaN : round(runner_up.bic - sel.bic, digits=2),
            details=Dict{String,Any}(
                # Les BIC de cette décision ont été calculés sur CETTE lecture : deux étapes ne se
                # comparent que si elles la partagent (§5.6). Un fichier sans ce champ est antérieur au correctif.
                "lecture_source" => lecture_source_etiquette(fichier_source_kw(engine, s.dataset, s.dv_scale)),
                "n_candidats_ajustes" => length(cands),
                "n_candidats_proposes" => length(ordre),
                # `boucle` remplace l'ancien `espace_tronque` : la boucle séquentielle n'est pas
                # une troncature du classement (qui garderait le top-k), c'est un CHEMIN choisi
                # ajustement par ajustement par la politique. Les structures non essayées ne sont
                # donc pas « la queue du classement », et le lecteur doit voir lesquelles.
                "mode" => boucle ? "boucle_sequentielle" : "exhaustif",
                "espace_tronque" => boucle,
                "chemin" => get(s.diagnostics, "m2_chemin", String[]),
                "n_structures_disponibles" => length(tous),
                "structures_non_ajustees" =>
                    [nm for nm in tous if !(nm in [c.mname for c in cands])],
                "bic_pick" => bic_winner.mname,
                "adjudicateur" => adj_status,
                "policy_origin" => s.policy_origin,
                "policy_tours_replies" => count(!=("repair_policy"), _origines_politique),
                "adjudicator_pick" => adjudicator_pick,
                "adjudicator_dbic_vs_bic_pick" => isfinite(adjudicator_dbic) ? adjudicator_dbic : nothing,
                "bic_tie_tol" => BIC_TIE_TOL,
                "estimabilite" => estim,
                "niveau_iiv" => get(iiv_levels, sel.mname, "full"),
                "niveaux_iiv" => iiv_levels,
                # DEUX champs, parce que ce sont deux faits : `aucun_converge` est l'ÉTIQUETTE de
                # convergence (ce que ce nom a toujours promis), `aucun_utilisable` est l'état du
                # pool d'arbitrage. Ils coïncidaient avant le retrait du repli `converged` ; ils ne
                # coïncident plus, et le champ portait la seconde valeur sous le premier nom.
                "aucun_converge" => aucun_converge,
                "aucun_utilisable" => aucun_utilisable,
                "pool_niveau_iiv" => pool_level,
                "pool_taille" => length(pool),
                "hors_pool_non_comparables" => rescapes,
                "gate_raisons" => raisons,
                "gate_non_calcules" => inconnu))
    save_state(s)
    return s
end

# ═════════════════════════════════════════════════════════════════════════════════════════════════
# Bchaine (a) — « ALLONGER OU RACCOURCIR », UNE ACTION ET NON UNE MULTIPLICATION DU TREILLIS
# ═════════════════════════════════════════════════════════════════════════════════════════════════

"""
    _m2_jumeau_transit(nom) -> String | nothing

Le TRANSIT qui correspond à une absorption par LATENCE, ou `nothing` si `nom` n'en porte pas.

Une latence est un transit DÉGÉNÉRÉ : un TLAG est la limite d'une chaîne de transferts dont la
longueur tend vers l'infini à temps moyen fixé (mémoire du propriétaire, « lag = transit dégénéré »).
Les deux ne sont donc pas deux familles à départager par goût, mais DEUX POINTS DU MÊME AXE — et
c'est pourquoi il faut les opposer explicitement, ce qu'aucun treillis à noms distincts ne fait.

⚠️ `nothing` pour un nom de transit, pour un nom déjà suffixé, et pour une latence dont le jumeau
n'existe pas dans `PK_MODELS` : c'est une ABSENCE DE JUMEAU, pas un refus de comparer, et l'appelant
ne doit pas pouvoir confondre les deux avec un nom fabriqué.
"""
function _m2_jumeau_transit(nom::AbstractString)
    n = String(nom)
    occursin("_lag_", n) || return nothing
    j = replace(n, "_lag_" => "_transit_")
    haskey(PK_MODELS, j) ? j : nothing
end

# La fenêtre de longueurs essayée quand une LATENCE est en place (propriétaire via O, 2026-11-02).
# Une latence est la limite d'une chaîne LONGUE : l'opposer à n=1 ou n=2 serait l'opposer à une forme
# qu'elle ne prétend pas approcher. La borne atteinte est SIGNALÉE — une fenêtre de deux longueurs a
# deux bords, et un optimum sur un bord dit que la fenêtre, et non les données, a décidé.
# Le seuil d'un CHANGEMENT DE FAMILLE structurale, en points de BIC. Nommé une fois et partagé avec
# M7 (`min_bic_gain_structure`), parce que deux littéraux pour une même règle dérivent en silence.
const MIN_BIC_GAIN_STRUCTURE = 10.0

const _M2_LATENCE_K_MIN = 4
const _M2_LATENCE_K_MAX = 5

# ── LE PLANCHER DE LA RECHERCHE DE LONGUEUR : n ≥ 2 (décision d'O, 2026-11-04) ──────────────────
# Une chaîne de transit de longueur 1 EST l'absorption d'ordre premier, et ce n'est pas un argument
# de forme : mesuré sur apod_drug_07, `2cmt_transit_Ffix_n1` et `2cmt_oral_Ffix` rendent, à effets
# égaux dans la re-vérification de M7, −485,955991021 et −485,955990895 — 1,26e−7 d'écart, et le même
# compte de paramètres (en M2 leur écart de BIC brut, 0,31, est exactement leur écart d'OFV).
# La conséquence était concrète : en descendant à n=1, la recherche faisait entrer dans la FENÊTRE
# D'ÉGALITÉ de l'arbitrage (`BIC_TIE_TOL`, 10 points) un modèle que le treillis contenait déjà sous
# un autre nom — et l'adjudicateur choisissait alors entre un modèle et lui-même. Le plancher retire
# le doublon, il ne retire aucune forme : `*_oral_Ffix` reste dans le treillis et reste candidat.
const _M2_CHAINE_K_MIN = 2

"""
    _m2_init_depuis_journal(nm, theta) -> (Dict | nothing, motif)

LES θ D'UN AJUSTEMENT RELU DU JOURNAL, EN INIT POUR LE REPAIEMENT.

POURQUOI. Un ajustement relu du journal est un enregistrement RÉDUIT (ni RSE, ni η, ni diagnostics)
que le pool ne peut pas porter : il faut le REPAYER. Jusqu'au 2026-11-04 le repaiement partait de
l'init de l'APPELANT — c'est-à-dire du seul départ que la règle des deux départs de v1.6.6 venait
d'ÉCARTER. Ce n'est donc pas « un ajustement qui peut retomber ailleurs » : c'est, systématiquement
dès que le départ chaud gagne, le retour au point perdant. Mesuré sur les deux bras REPRIS de la
campagne symétrie, où le BIC remis à l'arbitrage est celui du départ rejeté AU BIT :

    drug_07   journal −1027,3813 (gagnant : theta_n2)  →  arbitrage −1018,8092   coût   8,57
              et le SIGNE du gain contre `2cmt_oral_Ffix` s'inverse (−1,86 devient +6,71)
    drug_06   journal −6188,5933 (gagnant : theta_n5)  →  arbitrage −5949,2617   coût 239,33
              à son fit retenu, le transit serait devenu le `bic_pick` ; il ne l'est pas

Portée mesurée le 2026-11-04 : 2 bras sur les 9 qui ont exercé la recherche, exactement les deux
qui avaient planté puis repris. Un départ à neuf ne passe pas par ici.

Le journal porte `theta` : le repaiement part de LÀ. Il reste un ajustement — il peut encore tomber
ailleurs, et l'écart est publié — mais il part du point que la décision a RETENU.

Les noms viennent du REGISTRE pour cette structure, et les comptes sont CONFRONTÉS : apparier des θ
par position à un jeu de noms venu d'ailleurs est la faute qui a coûté trois η sur cinq en M7. Si
les comptes ne bouclent pas, l'init est REFUSÉ avec son motif — jamais apparié quand même, car un
init faux est pire qu'un init absent : il a l'air d'un départ chaud.
"""
function _m2_init_depuis_journal(nm::AbstractString, theta; noms=nothing)
    th = collect(Float64, theta)
    # Les noms viennent de l'AJUSTEMENT quand il les porte (un `EngineFit` a `param_names`), du
    # registre sinon (un enregistrement relu du journal n'a que des θ). L'origine est DITE, parce
    # qu'une traduction ne se relit pas sans savoir d'où venaient les clés.
    _du_fit = noms !== nothing && length(collect(noms)) == length(th)
    if !_du_fit
        haskey(PK_MODELS, String(nm)) || return (nothing, "« $nm » absent du registre")
    end
    noms = _du_fit ? collect(String, noms) : collect(String, PK_MODELS[String(nm)].params)
    _origine = _du_fit ? "noms de l'ajustement" : "noms du registre"
    length(noms) == length(th) || return (nothing,
        "$(length(noms)) nom(s) ($(_origine)) pour $(length(th)) θ sur « $nm » — apparier par " *
        "position serait une faute, l'init du journal est REFUSÉ")
    d = Dict{String,Float64}()
    for (pp, v) in zip(noms, th)
        isfinite(v) && (d[pp] = v)
    end
    isempty(d) && return (nothing, "aucun θ fini dans le journal de « $nm »")
    return (d, "$(length(d)) θ repris du journal de « $nm » ($(_origine))")
end

"""
    _m2_redemarrage_sur_place(engine, nm, subjects, opts, f, s; ajusteur=nothing) -> (fit, rec)

LE REDÉMARRAGE SUR PLACE : UN AJUSTEMENT RELANCÉ DEPUIS SES PROPRES θ (décision du propriétaire via
O, 2026-11-04 — DERNIER changement de règle de la v1.6).

POURQUOI. Un vrai optimum ne s'améliore pas quand on repart de lui-même. Le contrôle ne coûte qu'UN
ajustement et il dit si la décision qu'on s'apprête à prendre repose sur un point convergé. Mesuré
sur F3/AADAPT (jobs 1731756 et 1731794, commit 7038c44a) : le `2cmt_transit_Ffix_n5` que la chaîne
retient vaut BIC −7083,9995 ; relancé à son PROPRE θ il rend **−7088,4379**, soit **4,4384 points
gagnés**. Et ce gain franchit le seuil — le gain du transit sur la latence passe de 9,3322 (≤ 10, la
latence est gardée) à 13,7706 (> 10, le transit remplace). La structure PUBLIÉE de F3 dépendait donc
d'un optimum manqué, pas des données.

LES BORNES DE LA RÈGLE, telles qu'elles ont été posées :
- elle s'applique aux **DEUX** côtés de la paire soumise au seuil de $(MIN_BIC_GAIN_STRUCTURE)
  points — le transit à sa longueur retenue ET la meilleure structure sans transit. Ne relancer que
  le transit recréerait l'asymétrie que la symétrisation vient de fermer ;
- on garde l'OFV la plus BASSE de chaque côté, **à masque et k inchangés** ;
- si une relance est coupée par l'horloge d'un côté, **aucune des deux n'est appliquée** (même forme
  que la règle (b) du désarmement η_Km) ;
- **pas ailleurs** : ni sur les autres candidats de M2, ni à chaque longueur essayée.

POURQUOI `engine_fit` ET PAS `ajuster!`. « k inchangé » est une exigence, et `fit_with_iiv_ladder`
peut DESCENDRE l'échelle d'IIV — ce qui change le masque, donc k, donc la pénalité du BIC, donc la
comparabilité des deux BIC qu'on veut opposer. En appelant le moteur avec le masque DU FIT, k est
inchangé par construction. Et l'échéance est armée au même budget par candidat que le reste de
l'étage : un appel non plafonné dans un étage qui plafonne partout ailleurs est ce qui a coûté 28 h
de nœud le 2026-11-03.

LA GARDE SUR k EST QUAND MÊME VÉRIFIÉE, sur la quantité et non sur le masque : `BIC − OFV` compte
les paramètres libres, et si elle bouge les deux BIC ne mesurent pas la même chose. Dans ce cas le
redémarrage est REFUSÉ avec son motif, parce qu'un gain mesuré sur deux pénalités différentes n'est
pas un gain.

Rend l'ajustement RETENU et un ENREGISTREMENT, jamais un booléen : le gain du redémarrage est une
mesure de NON-CONVERGENCE qui doit être publiée, et `tentee = false` a plusieurs causes qu'un
booléen confondrait.
"""
function _m2_redemarrage_sur_place(engine, nm::AbstractString, subjects, opts, f, s::ModelState;
                                   ajusteur=nothing, masque=nothing)
    rec = Dict{String,Any}("candidat" => String(nm), "tentee" => false, "retenu" => "avant")
    if f === nothing || !isfinite(f.bic)
        rec["motif"] = "aucun ajustement au BIC fini : rien à redémarrer"
        return (f, rec)
    end
    _mq = masque !== nothing ? collect(Bool, masque) :
          (hasproperty(f, :iiv_mask) ? collect(Bool, f.iiv_mask) : nothing)
    if !hasproperty(f, :theta) || _mq === nothing
        rec["motif"] = "l'ajustement ne porte pas de θ, et aucun masque n'est fourni : le " *
                       "redémarrage est impossible"
        return (f, rec)
    end
    rec["masque_fourni_par_l_appelant"] = masque !== nothing
    init, motif = _m2_init_depuis_journal(String(nm), f.theta;
                      noms = hasproperty(f, :param_names) ? f.param_names : nothing)
    if init === nothing
        rec["motif"] = "init du redémarrage REFUSÉ : " * motif
        return (f, rec)
    end
    rec["tentee"] = true
    rec["init"] = motif
    rec["ofv_avant"] = f.ofv
    rec["bic_avant"] = f.bic
    t0 = time()
    _b = ajusteur === nothing ? _fit_budget_seconds() : 0.0
    _b > 0 && set_fit_deadline!(_b)
    f2 = try
        ajusteur === nothing ?
            engine_fit(engine, nm, subjects, init; opts=opts, iiv_mask=_mq,
                       _m2_fichier_kw(engine, s)...) :
            ajusteur(nm, init, _mq)
    catch err
        rec["erreur"] = string(err)
        nothing
    end
    _tronque = _b > 0 && fit_deadline_expired()
    set_fit_deadline!(0)
    rec["duree_s"] = round(time() - t0, digits=1)
    rec["budget_s"] = _b
    if _tronque
        rec["coupe"] = true
        rec["motif"] = "NON ÉVALUÉ dans le budget par candidat ($(round(Int, _b)) s) — un BIC " *
                       "tronqué n'est pas comparable à celui d'une optimisation convergée"
        noter_candidat!("M2_redemarrage"; coupe=true, echec=false, budget_arme=true)
        return (f, rec)
    end
    noter_candidat!("M2_redemarrage"; coupe=false, echec=(f2 === nothing), budget_arme=(_b > 0))
    if f2 === nothing
        rec["motif"] = "ajustement du redémarrage échoué"
        return (f, rec)
    end
    rec["ofv_apres"] = f2.ofv
    rec["bic_apres"] = f2.bic
    _pen_av = f.bic - f.ofv
    _pen_ap = f2.bic - f2.ofv
    rec["penalite_avant"] = _pen_av
    rec["penalite_apres"] = _pen_ap
    if !isfinite(_pen_ap) || abs(_pen_ap - _pen_av) > 1e-6
        rec["k_a_change"] = true
        rec["motif"] = "k a CHANGÉ (pénalité BIC − OFV $(round(_pen_av, digits=4)) → " *
                       "$(round(_pen_ap, digits=4))) : les deux BIC ne mesurent pas la même " *
                       "chose, le redémarrage est REFUSÉ"
        return (f, rec)
    end
    # Le gain est publié dans les DEUX unités : l'OFV décide (c'est l'objectif), le BIC est ce que
    # la règle du seuil oppose. À k inchangé les deux gains sont égaux, et l'écrire permet de le
    # VÉRIFIER plutôt que de le supposer.
    rec["gain_ofv"] = f.ofv - f2.ofv
    rec["gain_bic"] = f.bic - f2.bic
    if isfinite(f2.ofv) && f2.ofv < f.ofv
        rec["retenu"] = "apres"
        rec["motif"] = "le redémarrage a trouvé une OFV plus basse : l'ajustement de départ " *
                       "n'était pas un optimum"
        return (f2, rec)
    end
    # À égalité, (avant) reste — même convention que la règle des deux départs de v1.6.6.
    rec["motif"] = "le redémarrage n'a pas trouvé mieux : l'ajustement de départ est gardé"
    return (f, rec)
end

"""
    _m2_redemarrage_paire(rec_transit, rec_sans_transit) -> Dict

LA DÉCISION SUR LA PAIRE : les deux redémarrages s'appliquent, ou AUCUN.

POURQUOI UNE FONCTION PURE. La décision ne dépend que des deux enregistrements, et l'éprouver à
travers l'étage demanderait deux SAEM pour tester une condition sur deux dictionnaires.

LA RÈGLE. « Une relance coupée par l'horloge d'un côté : aucune des deux n'est appliquée »
(propriétaire via O, 2026-11-04), parce qu'appliquer un seul côté oppose un candidat qu'on a laissé
s'améliorer à un candidat auquel on l'a refusé — exactement l'asymétrie que la règle (b) ferme sur
la sonde η_Km.

⚠️ CECI ÉTEND LA RÈGLE AU-DELÀ DE L'HORLOGE, ET C'EST ÉCRIT POUR ÊTRE CORRIGÉ. Le propriétaire a
nommé la COUPURE. Un redémarrage qui ÉCHOUE, ou qui est refusé parce que k a changé, laisse la même
asymétrie : un côté amélioré, l'autre non, pour une raison technique. On traite donc les trois
causes de la même façon et le motif les SÉPARE, de sorte qu'une décision contraire se lise sur
l'enregistrement sans relancer quoi que ce soit.
"""
function _m2_redemarrage_paire(rec_t, rec_l)
    _evalue(r) = get(r, "tentee", false) === true && get(r, "coupe", false) !== true &&
                 get(r, "k_a_change", false) !== true && !haskey(r, "erreur") &&
                 haskey(r, "ofv_apres")
    _coupes = String[]
    _non_evalues = String[]
    for (cote, r) in (("transit", rec_t), ("sans_transit", rec_l))
        get(r, "coupe", false) === true && push!(_coupes, cote)
        _evalue(r) || push!(_non_evalues, cote)
    end
    applique = isempty(_non_evalues)
    d = Dict{String,Any}(
        "applique" => applique,
        "cotes_coupes" => _coupes,
        "cotes_non_evalues" => _non_evalues,
        "gain_ofv_transit" => get(rec_t, "gain_ofv", nothing),
        "gain_ofv_sans_transit" => get(rec_l, "gain_ofv", nothing),
        "regle" => "le redémarrage s'applique aux DEUX côtés de la paire ou à AUCUN " *
                   "(propriétaire via O, 2026-11-04) ; le gain est une mesure de non-convergence " *
                   "et il est publié même quand la règle ne s'applique pas")
    if applique
        d["motif"] = "les deux côtés ont été redémarrés et évalués : la décision du seuil se lit " *
                     "APRÈS les deux"
    elseif !isempty(_coupes)
        d["motif"] = "relance COUPÉE par l'horloge du côté " * join(_coupes, " et ") *
                     " : aucun des deux redémarrages n'est appliqué, et la décision du seuil se " *
                     "lit sur les ajustements d'avant"
    else
        d["motif"] = "côté(s) non évalué(s) : " * join(_non_evalues, ", ") *
                     " — aucun des deux redémarrages n'est appliqué. Ce n'est PAS une coupure " *
                     "d'horloge ; voir le motif de chaque côté"
    end
    return d
end

"""
    _m2_desarmement_eta_km(km) -> Dict

LA RÈGLE (b) DE v1.6.6 : si UNE sonde η_Km de l'arbitrage a été COUPÉE par l'horloge, η_Km n'est
appliqué à AUCUN candidat de cette arbitrage (décision d'O, 2026-11-03).

POURQUOI, mesuré à l'octet sur apod_drug_08. La sonde est appliquée PAR CANDIDAT, chacune sous
l'horloge du budget par candidat : elle peut donc ABOUTIR sur l'un et être COUPÉE sur l'autre. Les
deux tables de candidats du même bras :

                   v1.6.4 (sonde en échec)   v1.6.5 (sonde réparée, budget 900 s)
  1cmt_iv_mm             1284,09                    656,24   ← η_Km retenu, ΔBIC −627,86
  2cmt_iv_mm              844,44                    844,44   ← IDENTIQUE : sa sonde COUPÉE à 900,7 s
  structure retenue    2cmt_iv_mm                1cmt_iv_mm

Le 844,44 inchangé au centième EST la preuve que ce candidat n'a jamais été sondé. L'avance du 2cmt
valait 439,65 points, η_Km en valait 627,86 au 1cmt : la bascule tient entièrement à l'asymétrie. Le
BIC n'est pas en cause — il facture bien l'ω supplémentaire — c'est l'EXPLORATION qui est
asymétrique, et la structure retenue est celle du candidat qu'on a laissé s'améliorer.

La règle coûte ZÉRO ajustement : l'ajustement d'avant la sonde est gardé par l'étage.

⚠️ ELLE REND LA COMPARAISON JUSTE, ELLE NE REND PAS LA SONDE UTILE. Un bras où elle se déclenche
perd la sonde sur tous ses candidats ; c'est au budget par candidat de l'éviter, pas à cette règle.

Rend un ENREGISTREMENT, jamais un booléen : une décision qui retire un effet d'une arbitrage ne se
relit pas sans la liste des sondes coupées NI celle des candidats visés. Et `declenche = false` a
deux causes qu'un booléen confondrait — aucune sonde coupée, ou aucune sonde appliquée — donc le
motif les sépare.
"""
function _m2_desarmement_eta_km(km)
    coupees = String[String(r["candidat"]) for r in km if get(r, "coupe", false) === true]
    appliquees = String[String(r["candidat"]) for r in km if get(r, "applique", false) === true]
    declenche = !isempty(coupees) && !isempty(appliquees)
    return Dict{String,Any}(
        "sondes_coupees" => coupees,
        "candidats_avec_eta_km_applique" => appliquees,
        "n_candidats_vus_par_la_sonde" => length(km),
        "declenche" => declenche,
        "candidats_a_retirer" => declenche ? copy(appliquees) : String[],
        "regle" => "si UNE sonde η_Km de l'arbitrage est coupée, η_Km n'est appliqué à AUCUN " *
                   "candidat de cette arbitrage (O, 2026-11-03) ; coût zéro ajustement",
        "motif" => declenche ?
            "sonde(s) coupée(s) : " * join(coupees, ", ") * " — η_Km retiré de " *
            join(appliquees, ", ") * " pour que l'arbitrage compare des candidats explorés de la " *
            "même façon" :
            isempty(coupees) ?
            "aucune sonde coupée : l'arbitrage est déjà symétrique, rien à retirer" :
            "sonde(s) coupée(s) : " * join(coupees, ", ") * " — mais AUCUN candidat n'avait η_Km " *
            "appliqué, donc il n'y a rien à retirer et l'arbitrage est déjà symétrique")
end

"""
    _m2_decision_transit_contre_latence(bic_latence, bic_transit, nobs, seuil) -> Dict

L'ARBITRAGE LATENCE/TRANSIT (correction 4 du gel, propriétaire via O, 2026-11-02).

LA RÈGLE, et le pourquoi de chacun de ses trois termes :

  BIC_comparé = BIC_transit + 1 × log(nobs)        puis   remplace ⟺ BIC_latence − BIC_comparé > seuil

1. **UN log(nobs), pas `n`.** La LONGUEUR de la chaîne est UN paramètre estimé — on a cherché sa
   valeur sur ces données, et on la paie une fois, comme n'importe quelle constante de découverte.
   Ce n'est PAS la règle du 13/10, qui facture `n × log(nobs)` : celle-là arbitre ENTRE DEUX
   LONGUEURS, où la pénalité par transfert est précisément ce qui départage, et elle reste la règle
   à l'intérieur de `chercher_longueur_de_chaine`. Ici on compare deux FAMILLES, et la quantité
   estimée de plus est une seule : laquelle des longueurs.
2. **Le BIC du transit est son BIC BRUT**, celui que la recherche rend — ses transferts ne sont pas
   des paramètres libres, seule leur COMPTE l'est.
3. **Le seuil est celui d'un changement de structure**, pas zéro. Un transit qui gagne 0,006 point
   ne remplace pas une latence : les deux décrivent la même absorption et le BIC ne les sépare pas.
   Mesuré sur F3 (AADAPT) : +0,006 — la latence RESTE, et c'est le résultat, non un échec.

Rend un enregistrement complet plutôt qu'un booléen : une décision de famille ne se relit pas sans
les deux BIC, la pénalité et le seuil qu'elle a opposés.
"""
function _m2_decision_transit_contre_latence(bic_latence::Float64, bic_transit::Float64,
                                             nobs::Int, seuil::Float64)
    nobs > 0 || error("_m2_decision_transit_contre_latence : nobs = $nobs, donc aucune pénalité " *
                      "log(nobs) calculable. Un appel sur un jeu vide est une erreur " *
                      "d'orchestration, pas un cas limite à absorber.")
    pen = log(nobs)
    cmp_ = isfinite(bic_transit) ? bic_transit + pen : NaN
    gain = (isfinite(bic_latence) && isfinite(cmp_)) ? bic_latence - cmp_ : NaN
    # ⚠️ UN GAIN NON FINI NE REMPLACE RIEN. Le défaut d'un `>` sur NaN est `false`, donc la latence
    # est gardée — mais on l'écrit, parce que le FAUX d'une garde a une direction et qu'un BIC absent
    # ne doit pas se lire comme un transit qui a perdu.
    remplace = isfinite(gain) && gain > seuil
    return Dict{String,Any}(
        "bic_latence" => isfinite(bic_latence) ? bic_latence : nothing,
        "bic_transit_brut" => isfinite(bic_transit) ? bic_transit : nothing,
        "penalite_longueur" => round(pen, digits=4),
        "nobs" => nobs,
        "bic_transit_compare" => isfinite(cmp_) ? round(cmp_, digits=4) : nothing,
        "gain" => isfinite(gain) ? round(gain, digits=4) : nothing,
        "seuil" => seuil,
        "remplace" => remplace,
        "regle" => "BIC_transit + 1×log(nobs) ; la longueur est UN paramètre estimé " *
                   "(propriétaire via O, 02/11). La règle du 13/10 (n×log(nobs)) reste celle du " *
                   "choix ENTRE longueurs.",
        "motif" => remplace ? "le transit gagne au-delà du seuil de structure" :
                   !isfinite(gain) ? "comparaison impossible : un BIC manque — la latence est GARDÉE" :
                   "gain $(round(gain, digits=4)) ≤ seuil $(seuil) : la latence est gardée")
end

"""
    chercher_longueur_de_chaine(engine, structure, subjects, init; …) -> (nom, fit, chemin)

La longueur de la chaîne de transit cherchée par RECHERCHE LOCALE : `n ± 1` tant que le BIC
s'améliore. Rend le nom retenu (`2cmt_transit_Ffix_n5`), son ajustement, et le CHEMIN parcouru.

POURQUOI UNE ACTION ET NON SEIZE CANDIDATS DE PLUS. La première idée était de multiplier le treillis
par les longueurs possibles — douze fois plus d'ajustements pour un axe. Le couloir O l'a écartée, et
il avait raison : la longueur n'est pas une structure de plus, c'est un RÉGLAGE de l'absorption, et
un réglage se cherche localement. Quelques ajustements suffisent, et la politique décide quand les
payer.

POURQUOI ELLE COMPTE. La longueur façonne le modèle d'absorption et vivait UNIQUEMENT dans
⚠️ LE PLANCHER EST n = 2 EN PRODUCTION (`_M2_CHAINE_K_MIN`, décision d'O du 2026-11-04). Une chaîne
de longueur 1 EST l'absorption d'ordre premier : mesuré sur apod_drug_07, `2cmt_transit_Ffix_n1` et
`2cmt_oral_Ffix` diffèrent de 1,26e−7 de BIC à effets égaux, et du même compte de paramètres. En
descendant à n=1, la recherche faisait entrer dans la fenêtre d'égalité de l'arbitrage un modèle que
le treillis portait déjà sous un autre nom, et l'adjudicateur choisissait entre un modèle et
lui-même. Le défaut par mot-clé reste franchissable pour les témoins de frontière, qui doivent
pouvoir éprouver le bord — et le chemin DIT qu'on est passé sous le plancher.

`PKDT_B_N_TRANSIT`, une variable d'environnement. Mesuré le 2026-10-11 : sur les 53 états à structure
de transit du disque, **37 n'ont pas le champ qui la consigne, 15 l'ont à 0, UN SEUL porte une vraie
longueur** — et reconstruire un modèle sous le défaut 3 au lieu de la chaîne 4 de la campagne a
déplacé l'OFV de **305 points**. Le couloir O avait mesuré le 2026-10-06 qu'une chaîne à 7 bat celle
à 4 de l'article de 168 points en échantillonnage d'importance. Un axe de premier ordre, décidé par
une variable d'environnement que personne ne consignait.

Cette fonction le décide PAR LE BIC et l'écrit DANS LE NOM, de sorte que l'état se décrive lui-même :
tout run qui passe par ici cesse d'être dans les 52/53.

⚠️ TROIS RÈGLES QUI NE SE NÉGOCIENT PAS.

1. **La comparaison est à l'identique.** Seule la longueur change : mêmes données, même niveau
   d'IIV, même erreur résiduelle, mêmes covariables, même budget, même graine. Un ΔBIC qui
   compare aussi autre chose ne mesure pas l'axe.

2. **Une amélioration inférieure à la tolérance n'est PAS une amélioration.** Mesuré le même jour
   sur warfarine : deux ajustements du MÊME modèle à graines indépendantes diffèrent de ~4 points
   d'OFV, et `BIC_TIE_TOL` vaut 10. Allonger la chaîne pour gagner 2 points, c'est suivre le bruit
   — et comme chaque pas en appelle un autre, c'est y marcher longtemps. Le seuil est donc
   `BIC_TIE_TOL`, le même qui départage les structures, et non zéro.

3. **Le coût est BORNÉ** (`max_fits`). Une recherche locale sans borne sur un axe de douze valeurs
   peut coûter les douze ajustements qu'on voulait éviter.

Le chemin est rendu pour que la décision soit relisible : chaque pas y porte sa longueur, son BIC et
la raison pour laquelle il a été retenu ou non.

⚠️ `journal` REND L'ÉTAPE REPRENABLE, et change ce que l'appelant reçoit. Avec un répertoire de
journal, chaque ajustement est écrit dès qu'il tombe et RELU au lieu d'être refait à la reprise — ce
qui est indispensable sur données réelles, où cinq pas valent onze heures dans UNE SEULE étape que le
checkpoint par étape du pipeline ne protège pas de l'intérieur.

Mais un ajustement RELU n'est pas un `EngineFit` : c'est un enregistrement RÉDUIT portant `bic`,
`ofv`, `converged`, `theta`, `omega` et `depuis_le_journal = true`. Un `EngineFit` complet ne se
sérialise pas, et prétendre le relire rendrait un objet amputé qui passerait pour entier. Un appelant
qui a besoin d'autre chose (RSE, η, diagnostics) doit donc tester `depuis_le_journal` et réajuster
la longueur retenue — ou ne pas passer de journal.
"""
function chercher_longueur_de_chaine(engine, structure::AbstractString, subjects, init;
                                     opts, k_depart::Int, fit_depart=nothing,
                                     k_min::Int=_M2_CHAINE_K_MIN, k_max::Int=12, max_fits::Int=6,
                                     tolerance::Float64=BIC_TIE_TOL, journal::String="",
                                     penalite_transfert::Float64=NaN, kw...)
    occursin("transit", String(structure)) || error(
        "chercher_longueur_de_chaine : « $structure » n'a pas de chaîne de transit. Cette action " *
        "ne s'applique qu'à l'absorption par transit, et l'appeler ailleurs est une erreur " *
        "d'orchestration, pas un cas limite à absorber.")
    base = replace(String(structure), r"_n\d+$" => "")
    (k_min >= 1 && k_max <= 12 && k_min <= k_max) ||
        error("bornes de longueur hors de [1, 12] : [$k_min, $k_max]")
    # Le plancher de production est 2 (`_M2_CHAINE_K_MIN`) : n=1 duplique `*_oral_Ffix`, déjà dans le
    # treillis. Un appelant qui descend en dessous le fait donc EXPRÈS, et on l'écrit dans le chemin
    # plutôt que de le refuser — les témoins de frontière en ont besoin, la production non.
    k_min < _M2_CHAINE_K_MIN && println(
        "[M2] ⚠️ recherche de longueur sous le plancher de production : k_min = ", k_min,
        " < ", _M2_CHAINE_K_MIN, " — n=1 est l'absorption d'ordre premier, déjà dans le treillis",
        haskey(PK_MODELS, replace(base, "transit" => "oral")) ?
            " sous « " * replace(base, "transit" => "oral") * " »" : "")
    (k_min <= k_depart <= k_max) ||
        error("longueur de départ $k_depart hors des bornes [$k_min, $k_max]")

    # ── LA LONGUEUR EST PÉNALISÉE : chaque transfert est facturé comme un paramètre ───────────────
    # Décision du propriétaire (13/10, protocole §9, S1, 17963d8), qui REMPLACE l'argument
    # « complexité égale » : BIC comparé = BIC_n + n×log(nobs), la règle de nos constantes de
    # découverte. Facturer n UNE SEULE fois (NTR estimé, à la Savic) ajouterait la même constante à
    # toutes les longueurs et ne changerait AUCUNE comparaison — c'est la pénalité PAR TRANSFERT qui
    # arbitre. `penalite_transfert=0.0` rétablit la comparaison brute, et le journal dit laquelle a
    # servi : une décision de longueur ne se relit pas sans savoir ce qu'elle facturait.
    nobs_pen = sum(length(s.y) for s in subjects)
    nobs_pen > 0 || error("chercher_longueur_de_chaine : aucune observation dans `subjects`, donc " *
                          "aucune pénalité log(nobs) calculable. Un appel sur un jeu vide est une " *
                          "erreur d'orchestration.")
    const_pen = isnan(penalite_transfert) ? log(nobs_pen) : penalite_transfert
    println("[M2] longueur de chaîne : pénalité de ", round(const_pen, digits=3),
            " par transfert (", isnan(penalite_transfert) ? "log(nobs), nobs=$(nobs_pen)" : "imposée",
            ") — BIC comparé = BIC_n + n×pénalité")
    flush(stdout)

    nom(k) = "$(base)_n$(k)"
    chemin = Vector{NamedTuple}()
    fits = Dict{Int,Any}()
    n_fits = Ref(0)
    # Quel départ a gagné chaque longueur, et de combien. Le chemin le porte PAR PAS : une longueur
    # retenue ne se relit pas sans savoir d'où elle part — c'est exactement ce qui manquait pour
    # voir, le 2026-11-03, que l'effondrement de n=5 sur F3 était un DÉPART et pas une règle.
    departs_par_k = Dict{Int,Any}()
    _dep_de(k) = get(departs_par_k, k, (depart="", ecart=NaN))

    # ── CHAQUE AJUSTEMENT EST PERSISTÉ DÈS QU'IL TOMBE, ET RELU À LA REPRISE ──────────────────────
    # Sur données réelles, un ajustement de cette classe coûte ~2 h : une recherche de cinq pas,
    # c'est onze heures dans UNE SEULE étape. Si elle meurt au quatrième pas sans journal, les trois
    # premiers sont perdus — et le checkpoint par étape du pipeline ne protège pas l'INTÉRIEUR d'une
    # étape. C'est la leçon du job 1468948, qui a passé une heure sur un ajustement et a expiré sans
    # rien écrire : un job long est soit reprenable, soit il tourne là où rien ne le préempte.
    #
    # Le journal n'est pas un cache de commodité : c'est ce qui rend l'étape REPRENABLE. Un fichier
    # par longueur, écrit après l'ajustement, relu avant de le refaire.
    journal_f(k) = isempty(journal) ? "" : joinpath(journal, "CHAINE_FIT_n$(k).json")
    function lire_journal(k)
        f = journal_f(k)
        (isempty(f) || !isfile(f)) && return nothing
        d = try JSON3.read(read(f, String)) catch; return nothing end
        # On ne relit QUE ce qui sert à décider : le BIC et la convergence. Un `EngineFit` complet ne
        # se sérialise pas, et prétendre le relire rendrait un objet amputé qui passerait pour entier.
        return (bic=Float64(d.bic), ofv=Float64(d.ofv), converged=Bool(d.converged),
                theta=Vector{Float64}(d.theta), omega=Vector{Float64}(d.omega),
                depuis_le_journal=true)
    end
    # ⚠️ LE JOURNAL PORTE LES DEUX DÉPARTS, ET SA RACINE RESTE CELLE DU RETENU. `lire_journal` lit
    # `bic`/`ofv`/`converged`/`theta`/`omega` à la racine : les journaux déjà sur le disque (les
    # campagnes v1.6.x) restent relisibles sans conversion, et les nouveaux disent EN PLUS d'où part
    # chaque ajustement, lequel a gagné et de combien. Les deux départs sont dans le MÊME fichier :
    # un rejeu veut les entrées PAR PAS, et un fichier écrasé ne garde que le dernier.
    function ecrire_journal(k, f, essais, retenu_etiq, ecart_ofv, ecart_bic)
        jf = journal_f(k)
        isempty(jf) && return
        mkpath(dirname(jf))
        _fini(x) = (x isa Real && isfinite(x)) ? Float64(x) : nothing
        open(jf, "w") do io
            JSON3.pretty(io, Dict("n_transit" => k, "structure" => nom(k),
                                  "bic" => f.bic, "ofv" => f.ofv, "converged" => f.converged,
                                  "theta" => collect(f.theta), "omega" => collect(f.omega),
                                  "depart_retenu" => retenu_etiq,
                                  "n_ajustements" => length(essais),
                                  "ecart_ofv_entre_departs" => _fini(ecart_ofv),
                                  "ecart_bic_entre_departs" => _fini(ecart_bic),
                                  "departs" => essais,
                                  "correctif" => "v1.6.6 : meilleur de deux départs par longueur",
                                  "clinical_use" => false, "research_poc_only" => true))
            write(io, "\n")
        end
    end

    # ── UN AJUSTEMENT D'UNE LONGUEUR, DEPUIS UN DÉPART NOMMÉ ─────────────────────────────────────
    # Séparé de `ajuster` parce que chaque longueur en paie maintenant DEUX : la borne de temps,
    # l'exclusion par troncature et le chronomètre sont les mêmes pour les deux, et un seul endroit
    # les arme. L'étiquette entre dans le journal : un départ anonyme ne se rejoue pas.
    #
    # ── UNE BORNE DE TEMPS PAR AJUSTEMENT, et l'exclusion qui va avec ────────────────────────
    # ⚠️ ELLE MANQUAIT, et c'est moi qui ai branché cette recherche dans M2 sans elle (18/10).
    # `fit_with_iiv_ladder` arme `set_fit_deadline!(budget_candidat)` autour de CHAQUE candidat,
    # et M3 arme une échéance d'étage ; cette recherche n'armait NI l'une NI l'autre, puisqu'elle
    # appelle `engine_fit` directement. Elle pouvait donc payer jusqu'à `max_fits` ajustements
    # SANS borne de temps — alors que `max_fits` borne le NOMBRE, pas la DURÉE. Mesuré le même
    # jour sur la base F3 : un seul candidat de Michaelis-Menten a consommé 5 876 s, soit 86 %
    # du temps de M2, et il n'a tenu dans le job que PARCE QU'une borne l'a tronqué.
    # Et un ajustement tronqué est EXCLU de la comparaison, pas seulement noté : le BIC d'une
    # optimisation tronquée n'est pas comparable à celui d'une convergée, exactement comme pour
    # les candidats de structure (`_M2_TRONQUE_PAR_BUDGET`). L'opposer aux autres serait pire
    # que de l'exclure, puisqu'il paraîtrait simplement mauvais.
    # ⚠️ ET LA BORNE EST PAR AJUSTEMENT, DONC LE MUR PAR LONGUEUR A DOUBLÉ avec le second départ :
    # une longueur peut consommer 2 × `PKDT_B_FIT_BUDGET_S`. C'est le coût assumé du correctif, et
    # c'est pourquoi le budget par candidat des bras au défaut de 900 s a été déclaré (v1.6.6).
    function _ajuster_depuis(k, init_k, etiquette)
        _budget_k = _fit_budget_seconds()
        set_fit_deadline!(0)
        _budget_k > 0 && set_fit_deadline!(_budget_k)
        _t0 = time()
        _f = nothing
        _err = ""
        try
            _f = engine_fit(engine, nom(k), subjects, init_k; opts=opts, kw...)
        catch err
            _err = string(err)
        end
        _dt = round(time() - _t0, digits=1)
        _tronque = _budget_k > 0 && fit_deadline_expired()
        set_fit_deadline!(0)
        rec = Dict{String,Any}("depart" => etiquette, "duree_s" => _dt,
                               "budget_s" => _budget_k, "tronque" => _tronque, "retenu" => false)
        if !isempty(_err)
            # ⚠️ UN DÉPART QUI LÈVE NE FAIT PAS TOMBER LA LONGUEUR : l'autre reste, et c'est tout
            # l'intérêt d'en avoir deux. L'exception est ÉCRITE, jamais avalée.
            rec["echec"] = "exception : " * _err
            println("[M2] longueur n$(k) · départ $(etiquette) : EXCEPTION après $(_dt) s — ", _err)
            flush(stdout)
            return (nothing, rec)
        end
        if _tronque
            rec["echec"] = "NON ÉVALUÉ dans le budget par candidat ($(_budget_k) s)"
            println("[M2] longueur n$(k) · départ $(etiquette) : NON ÉVALUÉ dans le budget (",
                    _budget_k, " s) — exclu de la comparaison")
            flush(stdout)
            return (nothing, rec)
        end
        rec["ofv"] = isfinite(_f.ofv) ? _f.ofv : nothing
        rec["bic"] = isfinite(_f.bic) ? _f.bic : nothing
        rec["converged"] = _f.converged
        println("[M2] longueur n$(k) · départ $(etiquette) : OFV ",
                isfinite(_f.ofv) ? round(_f.ofv, digits=4) : "—", " · BIC ",
                isfinite(_f.bic) ? round(_f.bic, digits=4) : "—",
                " · converged=", _f.converged, " · ", _dt, " s")
        flush(stdout)
        return (_f, rec)
    end

    # ── LA MEILLEURE LONGUEUR DÉJÀ AJUSTÉE, au critère de la recherche elle-même ──────────────────
    # « Meilleure » ne se décide pas sur le BIC BRUT, qui ne facture pas la longueur : le critère est
    # celui qui départage les longueurs ici, `BIC + n × pénalité`. Égalité départagée par la
    # PROXIMITÉ en n. Les clés sont PARCOURUES TRIÉES : l'ordre d'itération d'un `Dict` ne fait pas
    # partie du contrat, et une décision qui en dépend n'est pas rejouable.
    function _meilleure_deja_ajustee(k_cible)
        best_k, best_f, best_c = 0, nothing, Inf
        for k_s in sort(collect(keys(fits)))
            k_s == k_cible && continue
            f_s = fits[k_s]
            f_s === nothing && continue
            (hasproperty(f_s, :theta) && hasproperty(f_s, :bic)) || continue
            isfinite(f_s.bic) || continue
            c = f_s.bic + k_s * const_pen
            if c < best_c || (c == best_c && abs(k_s - k_cible) < abs(best_k - k_cible))
                best_k, best_f, best_c = k_s, f_s, c
            end
        end
        best_f === nothing ? nothing : (best_k, best_f)
    end

    # ── LE DÉPART (b) : LES θ D'UNE LONGUEUR DÉJÀ AJUSTÉE, TRADUITS PAR RÔLE ─────────────────────
    # ⚠️ LA TRADUCTION EST PAR NOM, PAS PAR POSITION, et les deux jeux de clés sont CONFRONTÉS.
    # Toutes les longueurs d'une même base partagent leurs paramètres (`pk_engine.jl` les enregistre
    # par `copy(_m.params)`), donc la traduction est aujourd'hui l'IDENTITÉ — mais un `zip` tronque
    # en SILENCE, et apparier des θ par position à un jeu de noms venu d'un autre étage est la faute
    # qui a coûté trois η sur cinq en M7. Les noms viennent de l'ajustement LUI-MÊME quand il les
    # porte, du registre sinon, et le journal dit lequel a servi. Si les comptes ne bouclent pas, le
    # départ (b) est REFUSÉ avec son motif — jamais apparié quand même.
    function _init_depuis(k_src, f_src, k_cible)
        (haskey(PK_MODELS, nom(k_src)) && haskey(PK_MODELS, nom(k_cible))) ||
            return (nothing, "modèle absent du registre", "")
        th = collect(Float64, f_src.theta)
        du_fit = hasproperty(f_src, :param_names) && f_src.param_names !== nothing &&
                 length(f_src.param_names) == length(th)
        noms_src = du_fit ? collect(String, f_src.param_names) :
                            collect(String, PK_MODELS[nom(k_src)].params)
        origine = du_fit ? "noms de l'ajustement n$(k_src)" : "noms du registre pour $(nom(k_src))"
        length(noms_src) == length(th) || return (nothing,
            "$(length(noms_src)) nom(s) ($(origine)) pour $(length(th)) θ sur n$(k_src) — " *
            "apparier par position serait une faute, le départ (b) est refusé", origine)
        cibles = collect(String, PK_MODELS[nom(k_cible)].params)
        d = Dict{String,Float64}()
        perdus = String[]
        for (p, v) in zip(noms_src, th)
            isfinite(v) || continue
            t = _m7_traduit_param(p, cibles)
            t === nothing ? push!(perdus, p) : (d[t] = v)
        end
        isempty(d) && return (nothing, "aucun θ traduisible de n$(k_src) vers n$(k_cible)", origine)
        # Le temps de transit moyen n/KTR de la voisine est tenu : un KTR recopié l'allonge avec n
        # (propriétaire, 06/11 ; écart entre départs de 972 à 7,6 points sur Woillard à n = 7).
        haskey(d, "KTR") && (d["KTR"] *= k_cible / k_src)
        return (d, isempty(perdus) ? "$(length(d)) θ traduits ($(origine))" :
                   "$(length(d)) θ traduits ($(origine)) · sans rôle cible : " * join(perdus, ", "),
                origine)
    end

    # ── CHAQUE LONGUEUR APRÈS LA PREMIÈRE EST AJUSTÉE DEPUIS DEUX DÉPARTS, ET ON GARDE LA PLUS
    #    BASSE OFV (correctif v1.6.6, propriétaire via O, 2026-11-03) ──────────────────────────────
    #
    # POURQUOI (mesuré le 2026-11-03 sur F3/AADAPT, `docs/pillar_b_measurements/
    # f3_transit_sous_le_masque_2026-11-03.json`). La recherche passait le MÊME `init` à CHAQUE
    # longueur, alors qu'elle les ajuste EN SÉQUENCE et tient déjà l'ajustement de la voisine. Sur
    # F3, l'init de la NCA menait n=5 dans un bassin qui PERDAIT 231,89 points d'OFV contre n=4 — en
    # LIBÉRANT deux paramètres, ce qui est impossible à un vrai optimum puisque les deux modèles sont
    # emboîtés — et l'ajustement portait `converged: true`. La recherche est donc tombée sur n=4, la
    # latence a été gardée de 0,98 point, et la STRUCTURE PUBLIÉE est tombée sur l'autre branche par
    # défaut d'optimisation. Depuis un départ chaud, n=5 converge et le transit REMPLACE la latence
    # de 18,94 à 19,96 points contre un seuil de 10 — vérifié par un rejeu bit-pour-bit de l'init du
    # site d'appel, donc l'effondrement est le BASSIN de cet init et non un tirage malheureux.
    # Une comparaison dont tous les bras partent d'un init COMMUN mesure l'init autant que les
    # candidats. Le précédent existait déjà dans le pilier : le 2-cmt est ancré sur l'ajustement
    # 1-cmt informé, pas sur la Vz de la NCA.
    #
    # ⚠️ CE N'EST PAS L'ANCRAGE SEUL, C'EST LE MEILLEUR DE DEUX, et la différence est une mesure.
    # Un départ chaud SEUL est un changement À ÉTAT qui peut DÉGRADER : mesuré le 25/10 (E14,
    # roadmap), trois redémarrages d'un même état rendaient des OFV pires de 170 à 4 000 points, et
    # l'amplitude mesurée de là où un redémarrage atterrit est de 62 points de BIC. On garde donc la
    # plus basse des deux OFV : le résultat n'est JAMAIS pire que le départ (a) sur l'objectif, par
    # construction, et le journal dit lequel a gagné et de combien.
    #
    # ⚠️ À OFV ÉGALE, LE DÉPART (a) RESTE. Le départ chaud doit GAGNER pour être retenu : sans cela
    # la recherche changerait de comportement sans rien gagner sur l'objectif, et un A/B apparié ne
    # saurait plus ce qu'il mesure.
    #
    # `max_fits` continue de borner le nombre de LONGUEURS, pas d'ajustements — le coût par longueur
    # est de deux ajustements depuis ce correctif, et la prose du chemin le dit.
    function ajuster(k)
        haskey(fits, k) && return fits[k]
        rel = lire_journal(k)
        if rel !== nothing
            push!(chemin, (k=k, bic=rel.bic, retenu=false, depart="journal", ecart_departs=NaN,
                           raison="relu du journal (ajustement déjà payé)"))
            fits[k] = rel
            departs_par_k[k] = (depart="journal", ecart=NaN)
            return rel
        end
        if n_fits[] >= max_fits
            push!(chemin, (k=k, bic=NaN, retenu=false, depart="", ecart_departs=NaN,
                           raison="budget d'ajustements épuisé ($max_fits longueurs, deux départs " *
                                  "chacune) — NON essayée"))
            return nothing
        end
        n_fits[] += 1

        # KTR de la NCA = log(4)/tmax à toute longueur : le temps de transit moyen est tenu à tmax.
        _init_k = Dict{String,Float64}(String(p) => Float64(v) for (p, v) in init)
        haskey(_init_k, "KTR") && (_init_k["KTR"] *= k / log(4))
        fa, reca = _ajuster_depuis(k, _init_k, "init_appelant")
        essais = Dict{String,Any}[reca]

        fb, recb = nothing, nothing
        src = _meilleure_deja_ajustee(k)
        if src === nothing
            push!(essais, Dict{String,Any}("depart" => "theta_voisine", "retenu" => false,
                "echec" => "aucune longueur déjà ajustée — c'est la PREMIÈRE longueur de la " *
                           "recherche, elle n'a qu'un départ par construction"))
        else
            k_src, f_src = src
            init_b, motif_b, _origine = _init_depuis(k_src, f_src, k)
            if init_b === nothing
                push!(essais, Dict{String,Any}("depart" => "theta_n$(k_src)", "retenu" => false,
                    "source_n" => k_src, "echec" => "départ (b) REFUSÉ : " * motif_b))
                println("[M2] longueur n$(k) : départ (b) refusé — ", motif_b)
                flush(stdout)
            else
                fb, recb = _ajuster_depuis(k, init_b, "theta_n$(k_src)")
                recb["source_n"] = k_src
                recb["traduction"] = motif_b
                push!(essais, recb)
            end
        end

        ok = Tuple{Any,Dict{String,Any}}[]
        (fa !== nothing && isfinite(fa.ofv)) && push!(ok, (fa, reca))
        (fb !== nothing && isfinite(fb.ofv)) && push!(ok, (fb, recb))
        if isempty(ok)
            _motifs = join([get(r, "echec", "OFV non finie") for r in essais], " | ")
            push!(chemin, (k=k, bic=NaN, retenu=false, depart="aucun", ecart_departs=NaN,
                           raison="les DEUX départs ont échoué — longueur EXCLUE de la " *
                                  "comparaison [" * _motifs * "]"))
            fits[k] = nothing
            departs_par_k[k] = (depart="aucun", ecart=NaN)
            return nothing
        end

        f_ret, r_ret = ok[1]
        ecart_ofv, ecart_bic = NaN, NaN
        if length(ok) == 2
            (f1, r1), (f2, r2) = ok[1], ok[2]
            (f_ret, r_ret) = f2.ofv < f1.ofv ? (f2, r2) : (f1, r1)
            f_perd = f2.ofv < f1.ofv ? f1 : f2
            ecart_ofv = round(f_perd.ofv - f_ret.ofv, digits=4)
            (isfinite(f_perd.bic) && isfinite(f_ret.bic)) &&
                (ecart_bic = round(f_perd.bic - f_ret.bic, digits=4))
        end
        reca["retenu"] = (r_ret === reca)
        recb === nothing || (recb["retenu"] = (r_ret === recb))
        etiq = String(r_ret["depart"])
        ecrire_journal(k, f_ret, essais, etiq, ecart_ofv, ecart_bic)
        fits[k] = f_ret
        departs_par_k[k] = (depart=etiq, ecart=ecart_ofv)
        println("[M2] longueur n$(k) : départ RETENU « ", etiq, " » · ",
                isfinite(ecart_ofv) ? "l'autre départ perd $(ecart_ofv) points d'OFV" :
                                      "un seul départ évalué")
        flush(stdout)
        return f_ret
    end

    # Le point de départ : fourni par l'appelant (la boucle séquentielle l'a déjà payé) ou ajusté.
    f0 = fit_depart === nothing ? ajuster(k_depart) : (fits[k_depart] = fit_depart)
    f0 === nothing && return (nom(k_depart), nothing, chemin)
    isfinite(f0.bic) || return (nom(k_depart), f0, chemin)
    push!(chemin, (k=k_depart, bic=f0.bic, retenu=true,
                   depart=_dep_de(k_depart).depart, ecart_departs=_dep_de(k_depart).ecart,
                   raison=fit_depart === nothing ? "point de départ, ajusté ici" :
                          "point de départ, ajustement fourni par l'appelant"))

    k_best, f_best = k_depart, f0

    # ── Premier pas : les DEUX directions, pour choisir la pente ───────────────────────────────────
    # Essayer une seule direction ferait dépendre le résultat du sens choisi : une chaîne trop
    # longue ne serait jamais raccourcie si l'on ne regarde que vers le haut.
    candidats = [k for k in (k_best - 1, k_best + 1) if k_min <= k <= k_max]
    meilleur_pas, gain_pas = 0, 0.0
    for k in candidats
        f = ajuster(k)
        (f === nothing || !isfinite(f.bic)) && continue
        gain_brut = f_best.bic - f.bic                    # > 0 = amélioration
        cout_pen = (k - k_best) * const_pen               # un transfert de plus coûte la pénalité
        gain = gain_brut - cout_pen                       # LA décision se prend sur celui-ci
        retenu = gain > tolerance
        push!(chemin, (k=k, bic=f.bic, bic_pen=f.bic + k * const_pen, retenu=retenu,
                       gain_brut=gain_brut, gain_penalise=gain,
                       depart=_dep_de(k).depart, ecart_departs=_dep_de(k).ecart,
                       raison=(retenu ? "gain pénalisé $(round(gain, digits=2)) > tolérance $tolerance" :
                               "gain pénalisé $(round(gain, digits=2)) ≤ tolérance $tolerance — bruit") *
                              " [brut $(round(gain_brut, digits=2)) · pénalité $(round(cout_pen, digits=2))]"))
        if retenu && gain > gain_pas
            meilleur_pas, gain_pas = k - k_best, gain
        end
    end
    if meilleur_pas == 0
        push!(chemin, (k=k_best, bic=f_best.bic, retenu=true,
                       depart=_dep_de(k_best).depart, ecart_departs=_dep_de(k_best).ecart,
                       raison="aucune des deux directions ne gagne plus que la tolérance — " *
                              "la longueur de départ est gardée"))
        return (nom(k_best), f_best, chemin)
    end

    # ── On continue DANS LA MÊME DIRECTION tant que le gain dépasse la tolérance ───────────────────
    k_best += meilleur_pas
    f_best = fits[k_best]
    while true
        k = k_best + meilleur_pas
        (k_min <= k <= k_max) || (push!(chemin, (k=k, bic=NaN, retenu=false, depart="",
            ecart_departs=NaN,
            raison="hors des bornes [$k_min, $k_max] — la recherche s'arrête à la frontière")); break)
        f = ajuster(k)
        (f === nothing || !isfinite(f.bic)) && break
        gain_brut = f_best.bic - f.bic
        cout_pen = (k - k_best) * const_pen
        gain = gain_brut - cout_pen
        retenu = gain > tolerance
        push!(chemin, (k=k, bic=f.bic, bic_pen=f.bic + k * const_pen, retenu=retenu,
                       gain_brut=gain_brut, gain_penalise=gain,
                       depart=_dep_de(k).depart, ecart_departs=_dep_de(k).ecart,
                       raison=(retenu ? "gain pénalisé $(round(gain, digits=2)) > tolérance — on continue" :
                               "gain pénalisé $(round(gain, digits=2)) ≤ tolérance — on s'arrête ici") *
                              " [brut $(round(gain_brut, digits=2)) · pénalité $(round(cout_pen, digits=2))]"))
        retenu || break
        k_best, f_best = k, f
    end
    return (nom(k_best), f_best, chemin)
end

"""Le chemin d'une recherche de longueur de chaîne, en une ligne par pas — pour le journal et pour
`record!`. Une recherche dont on ne lit pas le chemin ne se relit pas : on ne saurait pas si la
longueur retenue a gagné de 200 points ou de 11."""
function resumer_chemin_chaine(chemin)
    isempty(chemin) && return "aucun pas"
    # Le BIC PÉNALISÉ est celui sur lequel la décision a été prise : un chemin qui n'afficherait que
    # le brut laisserait croire qu'un pas a été retenu pour un gain qu'on n'a pas facturé.
    return join([hasproperty(c, :bic_pen) && isfinite(c.bic_pen) ?
                 @sprintf("n%d : BIC %s (pén. %s) %s", c.k,
                          isfinite(c.bic) ? string(round(c.bic, digits=2)) : "—",
                          string(round(c.bic_pen, digits=2)), c.retenu ? "✓" : "✗") :
                 @sprintf("n%d : BIC %s %s", c.k,
                          isfinite(c.bic) ? string(round(c.bic, digits=2)) : "—",
                          c.retenu ? "✓" : "✗") for c in chemin], " · ")
end

# La ligne de journal d'un candidat que l'horloge exclut. ⚠️ SON PRÉFIXE EST UN CONTRAT DE LECTURE :
# `scripts/pillar_b/tableau_resultats_campagne.py` (RE_COUPE_M2) compte les coupures de M2 sur
# « [M2] candidat <nom> : NON ÉVALUÉ DANS LE BUDGET ». Du 31/10 (751d5ba6, reprise ×4 par défaut) à ce
# correctif, un candidat coupé APRÈS reprise s'imprimait « NON LISIBLE (budget), coupé à la reprise après
# <total> s » : la prose du tableau ne le retrouvait plus (son repli structuré, lui, lit l'état ou le
# manifeste, qui ne portent que le dernier passage — B, 5944544c), et la durée affichée était le CUMUL des deux
# essais, lue comme celle de la reprise (4 604 s sur drug_09, soit 956 + 3 648, lu comme 1 000 s de
# dépassement). Le préfixe reste donc le même, et la reprise dit ses deux durées.
function _m2_ligne_non_evaluee(nm, repris::Bool, dt_1::Real, dt_cand::Real, b2::Real)
    tete = "[M2] candidat " * String(nm) * " : NON ÉVALUÉ DANS LE BUDGET"
    repris || return tete * " après " * string(round(Int, dt_cand)) * " s — exclu de l'arbitrage du BIC"
    return tete * ", NON LISIBLE : coupé à " * string(round(Int, dt_1)) * " s, puis à la reprise après " *
           string(round(Int, dt_cand - dt_1)) * " s pour un budget de " * string(round(Int, b2)) * " s (" *
           string(round(Int, dt_cand)) * " s au total) — exclu de l'arbitrage du BIC"
end
