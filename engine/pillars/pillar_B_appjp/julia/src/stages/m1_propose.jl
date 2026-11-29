# ─────────────────────────────────────────────────────────────────────────────
# M1 — LE PROPOSEUR : ordre de priorité des 16 structures, découplé du fit.
#
# CE QUE M1 DÉCIDE : un ORDRE, jamais une sélection.
# Fiabilité mesurée du proposeur actuel (279 features de profil, aucun fit) sur les 11 simulations à
# vérité connue : exact **0,09**, absorption 0,64, distribution 0,73, élimination 0,45, et surtout
# **vérité-dans-le-top-3 = 0,36**. Un composant à ce niveau n'a pas le droit de retirer des candidats
# de l'espace de recherche : tronquer au top-k retirerait la vraie structure 2 fois sur 3 — c'est ce
# que faisait le code, et cela *fabriquait* le symptôme « la bonne réponse n'était pas dans l'espace
# de recherche ». Le classement PRIORISE, tous les candidats restent.
#
# LES TROIS RÉGIMES DE FEATURES (et pourquoi celui du milieu est le bon)
#   régime          | fits payés | exactitude top-1 mesurée
#   profil seul     |  0         | 0,09   ← le modèle persisté d'aujourd'hui
#   profil + M0     |  1         | à MESURER  ← ce que M1 assemble ici
#   tous candidats  | 16         | 0,6125 ← l'adjudicateur v0.7.8.2, mais c'est M2, pas M1
# Le régime du milieu est le bon pour un PROPOSEUR : un seul fit payé, et des features que la forme
# des données ne contient pas — ce que le modèle simple ÉCHOUE à expliquer.
#
# ⚠️ Le modèle persisté n'accepte QUE les 279 `prof_`. Le vecteur enrichi assemblé ici ne peut donc
# pas encore être scoré : il est PERSISTÉ pour le réentraînement (le KB doit porter les mêmes
# colonnes) et pour la mesure d'apport par axe. Tant que le réentraînement n'a pas eu lieu, le
# classement vient du régime « profil seul » — et on le dit.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

# Chemin résolu depuis PB_BRIDGES (défini dans pillar_b.jl) : un `../..` recopié depuis un
# fichier de `src/` pointe dans le vide depuis `src/stages/`.
const _M1_BRIDGE = joinpath(PB_BRIDGES, "xgb_profile_structure_bridge.py")

"""Cette structure est-elle seulement CALCULABLE sur ce jeu, à son initialisation automatique ?

Répond au problème E10 signalé par la file estimateur : **6 des 20 structures rendent NaN dès
l'init**, sur les deux régimes de dose. Une structure non initialisable n'est pas une structure mal
ajustée — les confondre produit deux erreurs opposées :
  · côté pipeline, on paie 16 fits dont certains ne pouvaient rien donner ;
  · côté KB, la branche MM se remplit d'échecs qui ressemblent à des rejets, et la politique apprend
    que MM « perd » alors que MM n'a jamais été essayée.
Cette vérification coûte une prédiction (quelques µs à ~300 µs), contre plusieurs secondes de SAEM.

**MESURE (2026-07-21, 11 sims à vérité connue).** Le filtre n'est PAS un gain net sur le classement :

| | brut | filtré |
|---|---|---|
| exact top-1 | 0,09 | **0,18** |
| axe absorption | 0,64 | 0,55 ↓ |
| axe distribution | 0,73 | 0,55 ↓ |
| axe élimination | 0,45 | **0,73** ↑ |
| vérité dans top-3 | 0,36 | 0,36 |

Il double l'exact et redresse l'élimination (les `mm` inajustables disparaissent), mais dégrade
absorption et distribution, et **laisse le top-3 inchangé**. Sa justification n'est donc pas la
qualité du classement — c'est (a) ne pas payer de fits qui ne pouvaient rien donner, et (b) ne pas
empoisonner le KB avec des échecs d'initialisation déguisés en rejets.

**Le vrai chiffre à retenir : la vérité n'est initialisable que dans 91 % des cas.** Sur
`sim_1cmt_mm`, `1cmt_fo_mm_Ffix` rend NaN à l'init : le jeu est inajustable **par construction**.
C'est le second symptôme du §2 du roadmap, désormais chiffré."""
function structure_available(name::AbstractString, subjects; init_overrides=nothing)
    haskey(PK_MODELS, name) || return (false, "absente de PK_MODELS")
    m = PK_MODELS[String(name)]
    ov = init_overrides === nothing ?
         (try auto_init_natural(subjects) catch; Dict{String,Float64}() end) : init_overrides
    raw0 = try init_raw_for(m; overrides=ov) catch err; return (false, "init impossible : $err") end
    theta = [link_to_theta(raw0[p], m.links[p]) for p in eachindex(m.params)]
    s = first(subjects)
    y = try
        safe_predict_model(m, theta, s)
    catch err
        return (false, "prédiction impossible : $err")
    end
    any(!isfinite, y) && return (false, "profil NaN/Inf à l'initialisation (E10)")
    all(y .<= 0) && return (false, "profil nul ou négatif à l'initialisation")
    maximum(y) - minimum(y) <= 1e-12 * max(maximum(abs.(y)), 1e-12) &&
        return (false, "profil PLAT à l'initialisation — un paramètre n'est pas câblé")
    return (true, "")
end

"""Interroge le proposeur (pont Python) : classement des 16 structures + les 279 features de profil.
Renvoie `(ranking, probs, prof_features, design_geometry, status, sha256_modele)`.

⚠️ L'EMPREINTE VOYAGE AVEC LE STATUT, pas à côté. Le modèle `.joblib` n'est pas suivi par git :
deux arbres de travail présentent le même chemin et deux contenus possibles, et un classement ne
nommait pas le modèle qui l'a produit. Elle est vide sur tout chemin de repli — on ne sait pas quel
modèle N'a pas répondu, et inventer un chemin par défaut serait pire que le vide."""
function call_proposer(dataset::String, dv_scale::Float64, outdir::String; python_exe::String="python")
    isfile(_M1_BRIDGE) || return (String[], Dict{String,Float64}(), Dict{String,Any}(), Dict{String,Any}(), Dict{String,Float64}(), "skipped", "")
    respp = joinpath(outdir, "XGB_structural_response.json")
    mkpath(outdir)
    try
        run(`$python_exe $_M1_BRIDGE --dataset $dataset --dv_scale $dv_scale --response $respp`)
    catch err
        @warn "M1 : pont proposeur échoué" err=err
        return (String[], Dict{String,Float64}(), Dict{String,Any}(), Dict{String,Any}(), Dict{String,Float64}(), "error", "")
    end
    isfile(respp) || return (String[], Dict{String,Float64}(), Dict{String,Any}(), Dict{String,Any}(), Dict{String,Float64}(), "error", "")
    r = JSON3.read(read(respp, String))
    status = String(get(r, :status, "error"))
    if status != "ok"
        @info "[M1] proposeur indisponible" status=status note=String(get(r, :note, ""))
        return (String[], Dict{String,Float64}(), Dict{String,Any}(), Dict{String,Any}(), Dict{String,Float64}(), status, "")
    end
    ranking = String[]; probs = Dict{String,Float64}()
    for e in get(r, :ranking, [])
        nm = String(get(e, :structure, ""))
        isempty(nm) && continue
        push!(ranking, nm)
        probs[nm] = Float64(get(e, :prob, NaN))
    end
    pf = Dict{String,Any}(string(k) => v for (k, v) in get(r, :profile_features, Dict()))
    dg = Dict{String,Any}(string(k) => v for (k, v) in get(r, :design_geometry, Dict()))
    # L'exposition : seuls les flottants finis, et le bloc d'erreur du pont est écarté ici — un
    # `exposure_error` n'est pas un trait, et le laisser passer le ferait entrer dans le vecteur.
    ex = Dict{String,Float64}()
    for (k, v) in get(r, :exposure_linearity, Dict())
        nom = string(k)
        startswith(nom, "exposure_") || continue
        nom == "exposure_error" && continue
        x = try Float64(v) catch; NaN end
        isfinite(x) && (ex[nom] = x)
    end
    return (ranking, probs, pf, dg, ex, "ok", String(get(r, :model_sha256, "")))
end

"""Le VECTEUR ENRICHI du régime « 1 fit » : profil + NCA + signature résiduelle de M0.

Persisté même s'il n'est pas encore scorable : c'est le contrat que le KB devra porter pour que le
réentraînement puisse exploiter ce régime. Les préfixes séparent les provenances (`prof_`, `nca_`,
`base_` pour M0) afin qu'aucune collision de noms ne se produise au moment de la jointure."""
function m1_enriched_features(s::ModelState, prof::Dict{String,Any}, geom::Dict{String,Any})
    d = Dict{String,Any}()
    merge!(d, prof)
    merge!(d, geom)
    for (k, v) in s.nca
        d["nca_" * k] = v
    end
    for (k, v) in s.base_fit_diagnostics
        # `base_*` porte déjà son préfixe ; le reste vient de M0 et le reçoit ici.
        d[startswith(k, "base_") || startswith(k, "hint_") ? k : "base_" * k] = v
    end
    return d
end

"""M1 — établit l'ordre de priorité et persiste le vecteur enrichi."""
function run_m1(s::ModelState, subjects; python_exe::String="python", dataset::String="",
                df=nothing, voie::AbstractString="")
    ds = isempty(dataset) ? s.dataset : dataset
    ranking, probs, prof, geom, expo, status, sha = call_proposer(ds, s.dv_scale, s.outdir;
                                                            python_exe=python_exe)
    # ── QUI A DÉCIDÉ L'ORDRE, DIT PLATEMENT (ligne 3 du gel) ────────────────────────────────────
    # `status` était tracé dans les DÉTAILS de l'enregistrement et dans un avertissement ; aucun
    # champ plat ne le portait, donc le manifeste ne disait pas si l'ordre venait du proposeur ou
    # du treillis. Mesuré deux fois le 2026-10-26 : modèle absent d'un worktree → `skipped` → ordre
    # du treillis, préflight au vert.
    s.proposer_origin = status == "ok" ? "data_shape" : "fallback_" * status
    isempty(sha) || (s.modeles_sha256["proposer"] = sha)
    # ⚠️ EN MODE REPRODUCTIBLE, UN PROPOSEUR ABSENT EST UN REFUS, pas un repli : voir `repli.jl`.
    # Posé APRÈS le champ plat, pour que l'état sauvegardé porte la cause même si on lève ici.
    refus_si_reproductible("M1/proposeur", s.proposer_origin)

    # ⚠️ LE TREILLIS DÉPEND DE CE QUE LA DONNÉE DIT DE L'ENTRÉE DU PRODUIT.
    #
    # `LATTICE_16` ne contient AUCUNE structure intraveineuse : seulement de l'oral (`oral`, `lag`,
    # `transit`) et de l'ordre zéro. Or M0 démarre bien sur `1cmt_iv` quand les données ressemblent à
    # une IV (`m0_base.jl`) — la boucle M2 ne pouvait donc JAMAIS y revenir, et n'avait pour tout
    # recours que les variantes `zero`.
    #
    # Cela compte dès que la donnée porte une PERFUSION RÉELLE (`RATE` ou `TINF` renseignés). Une
    # structure `zero` estime alors un `DUR` que le protocole DONNE : un paramètre fantôme, qui
    # dépense un degré de liberté pour retrouver un nombre déjà connu et déplace l'erreur sur `CL` et
    # `V` — mesuré à −27 % et +33 %. La structure juste est alors `iv`, dont l'équation est la même,
    # l'entrée venant des événements et non d'un paramètre.
    #
    # Règle : perfusion documentée → on ajoute les structures `iv` et on retire les `zero`, qui
    # doubleraient le même modèle sous un autre nom. Sinon, le treillis historique, inchangé.
    perfusion_donnee = any(s -> (hasproperty(s, :rate) && Float64(getfield(s, :rate)) > 0) ||
                                (hasproperty(s, :duration) && Float64(getfield(s, :duration)) > 0),
                           subjects)

    # ⚠️ LA VOIE D'ADMINISTRATION EST UNE DONNÉE, PAS UNE INCONNUE À CHERCHER.
    #
    # Quand le compartiment de DOSE est celui qu'on OBSERVE (`looks_iv_bolus`), le produit entre
    # directement dans la circulation : il n'y a pas de phase d'absorption, et l'axe absorption n'a
    # rien à départager. Le chercher quand même a deux conséquences, toutes deux mesurées :
    #
    #   · M0 démarrait bien sur `1cmt_iv`, mais `LATTICE_16` ne contient AUCUNE structure IV — la
    #     recherche quittait donc la bonne famille dès le premier pas et ne pouvait plus y revenir.
    #     Sur la tobramycine (aminoside intraveineux), elle a retenu `2cmt_transit_Ffix` : une
    #     chaîne de transit orale pour un produit injecté.
    #   · le proposeur XGBoost est entraîné sur un corpus **100 % oral** (KB v8). Lui demander de
    #     classer un jeu IV est hors-domaine par construction, et sa réponse n'a pas de sens à y
    #     être. Le diagnostic M0 le disait déjà autrement : « plan aveugle à l'absorption ».
    #
    # On restreint donc le treillis aux entrées compatibles avec une administration intraveineuse :
    # bolus (`iv`) et entrée d'ordre zéro (`zero`, durée estimée). Les deux sont physiologiquement
    # possibles — une injection lente non documentée est une entrée d'ordre zéro. Ce qui disparaît, ce
    # sont les absorptions extravasculaires : `oral`, `lag`, `transit`, qui n'ont pas de sens ici.
    # ⚠️ CE COMMENTAIRE DISAIT que « le modèle de référence de la tobramycine, `2cmt_zero_Ffix` » faisait
    # partie de ce treillis. C'est FAUX : la référence de Monolix est un 2-cmt IV BOLUS. Et c'est ce
    # treillis inféré qui a retenu `2cmt_zero` sur la tobramycine, RSE 1147 % (O, 31/10). D'où la voie
    # DÉCLARÉE, ci-dessous : la règle inférée ne joue plus que quand la voie n'est ni lue ni déclarée.
    intraveineux = try looks_iv_bolus(df, subjects) catch; false end
    rv = resoudre_voie(df === nothing ? CSV.read(ds, DataFrame) : df, voie)
    treillis = treillis_pour_voie(rv.voie, intraveineux, perfusion_donnee)
    s.verification["voie_administration"] = merge(Dict{String,Any}(
        "voie" => isempty(rv.voie) ? "inferee" : rv.voie, "origine" => rv.origine,
        "intraveineux_lu_dans_la_donnee" => intraveineux, "perfusion_documentee" => perfusion_donnee,
        "n_structures_du_treillis" => length(treillis),
        "structures_zero" => count(nm -> occursin("zero", nm), treillis)), rv.detail)
    println("[M1] voie d'administration : ", isempty(rv.voie) ? "INFÉRÉE (ni colonne ni --voie)" : rv.voie,
            " · origine ", rv.origine, " · treillis de ", length(treillis), " structure(s)")
    (intraveineux || perfusion_donnee) &&
        @info "M1 : voie lue dans les données — axe absorption contraint" intraveineux perfusion_donnee n=length(treillis)

    # Disponibilité réelle des structures (E10) — AVANT de payer le moindre fit.
    dispo = String[]; indispo = Dict{String,String}()
    for nm in treillis
        ok, why = structure_available(nm, subjects)
        ok ? push!(dispo, nm) : (indispo[nm] = why)
    end
    isempty(indispo) ||
        @warn "M1 : structures NON CALCULABLES à l'initialisation — elles ne seront pas ajustées" n=length(indispo) detail=indispo

    # L'ORDRE : les priorisées d'abord, puis TOUTES les autres. Jamais de troncature.
    ordered = [nm for nm in ranking if nm in dispo]
    append!(ordered, [nm for nm in dispo if !(nm in ordered)])

    if status != "ok"
        # Repli assumé et tracé : sans proposeur, l'ordre est celui du treillis. On ne PERD aucun
        # candidat — on perd seulement la priorisation, c'est-à-dire du temps de calcul, pas une
        # possibilité de résultat.
        ordered = copy(dispo)
        push!(s.warnings, "M1 : proposeur indisponible ($status) — ordre du treillis par défaut")
    end

    s.proposer_ranking = ordered
    s.proposer_probs = probs
    # Posés ici, transportés par le point de reprise, lus par M2. Vides si le pont n'a pas répondu.
    s.exposure_features = expo
    isempty(expo) || println("[M1] exposition normalisée : ", length(expo),
                             " trait(s) · pente AUC/dose = ",
                             round(get(expo, "exposure_auc_over_dose_logslope", NaN), digits=4))

    feats = m1_enriched_features(s, prof, geom)
    fp = joinpath(s.outdir, "M1_features.json")
    open(fp, "w") do io
        JSON3.pretty(io, Dict{String,Any}(k => (v isa Float64 && !isfinite(v) ? nothing : v)
                                          for (k, v) in feats))
    end

    details = Dict{String,Any}(
        "status" => status,
        "n_disponibles" => length(dispo),
        "n_indisponibles" => length(indispo),
        "indisponibles" => indispo,
        "n_features_profil" => length(prof),
        "n_features_enrichies" => length(feats),
        "top3" => ordered[1:min(3, length(ordered))],
        # Le régime effectivement utilisé pour CLASSER, à ne pas confondre avec celui qui est
        # persisté : le modèle déployé n'accepte encore que les 279 `prof_`.
        "regime_de_scoring" => "profil_seul (279 prof_) — le vecteur enrichi est persisté, pas scoré",
        "fiabilite_connue" => "exact 0.09 / verite-dans-top3 0.36 sur 11 sims (hors distribution)")

    record!(s, "M1", isempty(ordered) ? "aucune structure disponible" :
            "ordre de priorité établi ($(length(ordered)) candidats, tête = $(first(ordered)))",
            status == "ok" ? "data_shape" : "fallback"; details=details)
    save_state(s)
    return s
end
