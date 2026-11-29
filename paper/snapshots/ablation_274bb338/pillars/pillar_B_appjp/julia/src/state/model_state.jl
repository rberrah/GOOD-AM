# ─────────────────────────────────────────────────────────────────────────────
# model_state.jl — L'ÉTAT PARTAGÉ entre les étapes M0 → M10 du Pilier B.
#
# POURQUOI CE FICHIER EST LA CLÉ DE VOÛTE
# Le Pilier B est une BOUCLE, pas une ligne (cf. docs/PILLAR_B_PIPELINE.md). Une étape doit donc
# pouvoir être rejouée seule, relancée après une autre, ou déclenchée en retour par M7/M9. Cela
# n'est possible que si l'état du modèle vit AILLEURS que dans les variables locales d'une grande
# fonction — c'est précisément le défaut de `pipeline.jl::main2`, une passe unique de 900 lignes où
# une décision prise en M4 ne peut plus être révisée quand M6 change le modèle.
#
# Chaque étape : lit un `ModelState` → travaille → écrit un `ModelState` enrichi + ses artefacts.
#
# CE QUE CE FICHIER APPORTE EN PLUS D'UN SIMPLE SAC DE DONNÉES
#   1. `ComparabilityKey` rend l'invariant « comparer comme avec comme » **EXÉCUTABLE**. C'était
#      jusqu'ici une règle de documentation (roadmap §5.6), donc violée en silence : des ΔBIC ont
#      opposé un modèle IOV à un modèle non-IOV, et des candidats ajustés avec des budgets de
#      convergence différents. Ici, `assert_comparable` lève.
#   2. `iiv_mask` est un CHAMP DE PREMIÈRE CLASSE, pas un détail du fit. Retirer un η n'est pas
#      seulement de la parcimonie : c'est parfois ce qui **rend la convergence possible** (un
#      paramètre sans variabilité réelle à qui on impose un η donne une vraisemblance plate, et le
#      SAEM erre). L'IIV est donc un degré de liberté présent dès M2, pas seulement en M4 — et le
#      niveau d'IIV auquel un candidat a convergé doit voyager jusqu'au Pilier C.
#   3. `history` trace CHAQUE décision avec l'empreinte du modèle sur lequel elle a été prise. C'est
#      ce qui permet à M7 de détecter qu'une décision est **périmée** (« M4 a statué sur un modèle
#      qui n'existe plus depuis que M6 a changé la forme d'une covariable ») et de la rejouer.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

"""Une covariable retenue, avec sa PREUVE individuelle.

Le Pilier C doit pouvoir arbitrer « statistique contre biologie » **effet par effet** ; il ne le
peut pas si B lui transmet une liste d'effets sans leur score (défaut H6 de l'audit : le manifeste
mettait `delta_bic_vs_base` et `bic` à `nothing` pour chaque effet retenu). Chaque champ ci-dessous
est donc destiné à traverser le contrat B→C."""
Base.@kwdef mutable struct CovariateEffect
    covariate::String
    parameter::String
    beta::Float64 = NaN
    rse_pct::Float64 = NaN
    shape::String = "linear"          # linear | power | exp | emax  (M6)
    delta_bic::Float64 = NaN          # gain vs le modèle SANS cet effet
    source::String = "blind_screen"   # blind_screen | appu_prior | exact_form | nn_lasso |
                                      # imposed_replication | discovered_nn_pysr
    # ── CE QUE COÛTE UNE FORME DÉCOUVERTE, ET DE QUOI ELLE EST FAITE ──────────────────────────────
    # `k_constants` : le nombre de constantes AJUSTÉES SUR CES DONNÉES que porte l'expression
    # réinsérée. 0 pour toute covariable ordinaire — une transformation (zscore, log-ratio) ne coûte
    # aucun degré de liberté, ses constantes étant des STATISTIQUES des données et non des
    # paramètres estimés.
    #
    # ⚠️ IL N'EST PAS DÉCORATIF : il est FACTURÉ AU BIC (`extra_bic_params` du noyau). Une forme
    # rendue par PySR — `WT·0,0429 + HT_M/(0,110·SEX − 0,581)` — a ajusté trois constantes sur ces
    # données. Ne charger que le β du lien offrirait à la découverte tous ses degrés de liberté
    # gratuitement, et le ΔBIC la retiendrait par construction : on comparerait un modèle à un
    # paramètre de plus à un modèle qui en a réellement k+1.
    #
    # `expression` : la forme elle-même, en clair. Sans elle, un β réinséré n'est pas simulable sur
    # un patient nouveau — même raison que `center`/`scale`/`reference` ci-dessous, qui sont ce sans
    # quoi une transformation ne se rejoue pas.
    k_constants::Int = 0
    expression::String = ""
    prior_supported::Bool = false     # le prior biologique A confirme-t-il ? (départage SEUL)
    permutation_p::Float64 = NaN      # test de permutation sur β — NaN tant que non implémenté
    # La RÉFÉRENCE DE TRANSFORMATION : ce sans quoi β ne se simule pas sur un patient nouveau
    # (`covariate_transform_reference`). `center`/`scale` pour zscore-linear (médiane, écart-type),
    # `reference` pour power/exp/emax (médiane > 0). NaN quand la forme ne l'emploie pas — ou
    # quand l'étage qui a posé l'effet ne l'a pas mesuré : un consommateur le voit.
    center::Float64 = NaN
    scale::Float64 = NaN
    reference::Float64 = NaN
end

"""Ce qui rend deux BIC comparables. Deux ajustements ne peuvent être opposés que si cette clé est
IDENTIQUE — sinon le ΔBIC compare aussi autre chose que le modèle.

Ce qui entre dans la clé (différences ILLÉGITIMES) :
  · `dataset_fingerprint`, `n_subjects`, `n_obs` — comparer sur des données différentes n'a aucun sens ;
  · `iov` — le BIC de Laplace IOV repose sur une hessienne par différences finies de dimension
    np·(1+occasions), bien plus fragile ; mélanger IOV et non-IOV a déjà INVERSÉ un classement de
    structures (1-cmt préféré à 2-cmt+transit) ;
  · `n_burnin` / `n_conv` — un modèle qui a tourné deux fois plus longtemps a une vraisemblance
    mieux optimisée, pas un meilleur modèle ;
  · `engine` — les conventions de pénalité diffèrent d'un moteur à l'autre. **Ne JAMAIS comparer un
    BIC absolu entre moteurs** ; seuls les ΔBIC intra-moteur ont un sens.

Ce qui n'y entre PAS (différences LÉGITIMES que le BIC est justement là pour arbitrer) : le masque
d'IIV, le modèle d'erreur résiduelle (depuis que `sigma_npar` est compté correctement), la structure
et les covariables."""
struct ComparabilityKey
    dataset_fingerprint::String
    n_subjects::Int
    n_obs::Int
    iov::Bool
    n_burnin::Int
    n_conv::Int
    engine::String
end

function Base.show(io::IO, k::ComparabilityKey)
    print(io, "ComparabilityKey(", k.engine, ", n=", k.n_subjects, "/", k.n_obs,
          ", iov=", k.iov, ", budget=", k.n_burnin, "/", k.n_conv, ")")
end

_key_equal(a::ComparabilityKey, b::ComparabilityKey) =
    a.dataset_fingerprint == b.dataset_fingerprint && a.n_subjects == b.n_subjects &&
    a.n_obs == b.n_obs && a.iov == b.iov && a.n_burnin == b.n_burnin &&
    a.n_conv == b.n_conv && a.engine == b.engine

"""Lève si deux BIC ne sont pas comparables. À appeler AVANT tout ΔBIC qui porte une décision.
`contexte` sert à identifier l'appelant dans le message d'erreur."""
function assert_comparable(a::ComparabilityKey, b::ComparabilityKey, contexte::String)
    _key_equal(a, b) && return nothing
    diffs = String[]
    a.dataset_fingerprint == b.dataset_fingerprint || push!(diffs, "dataset")
    a.n_subjects == b.n_subjects && a.n_obs == b.n_obs || push!(diffs, "effectif ($(a.n_subjects)/$(a.n_obs) vs $(b.n_subjects)/$(b.n_obs))")
    a.iov == b.iov || push!(diffs, "IOV ($(a.iov) vs $(b.iov))")
    a.n_burnin == b.n_burnin && a.n_conv == b.n_conv || push!(diffs, "budget de convergence ($(a.n_burnin)/$(a.n_conv) vs $(b.n_burnin)/$(b.n_conv))")
    a.engine == b.engine || push!(diffs, "MOTEUR ($(a.engine) vs $(b.engine)) — les BIC absolus ne se comparent jamais entre moteurs")
    error("[$contexte] ΔBIC entre deux ajustements NON COMPARABLES ; diffèrent par : $(join(diffs, ", ")). " *
          "Réajuster au même niveau avant de comparer (invariant §5.6 du roadmap).")
end

"""Vrai si comparables, sans lever — pour les chemins où l'on préfère dégrader que planter."""
comparable(a::ComparabilityKey, b::ComparabilityKey) = _key_equal(a, b)

"""Une décision prise par une étape, avec l'empreinte du modèle sur lequel elle l'a été.

`model_digest` est ce qui permet à M7 de repérer une décision **périmée** : si le modèle a changé
depuis (covariable ajoutée, forme modifiée, structure corrigée), la décision d'IIV ou d'erreur
résiduelle prise plus tôt a statué sur un modèle qui n'existe plus."""
Base.@kwdef struct StageDecision
    stage::String                       # "M0".."M10"
    decision::String                    # résumé lisible
    basis::String                       # bic | adjudicator | data_shape | gate | fallback | forced
    model_digest::String                # empreinte du modèle À CE MOMENT
    # V17-8 (O, 10/11) : `model_digest` + `n_transit` À CE MOMENT — la clé que la PÉREMPTION compare.
    # Vide dans un état écrit avant le champ : la péremption s'y rabat sur `model_digest`.
    cle_specification::String = ""
    delta_bic::Float64 = NaN
    details::Dict{String,Any} = Dict{String,Any}()
end

"""L'état du modèle qui circule entre les étapes M0 → M10."""
Base.@kwdef mutable struct ModelState
    # ── identité et provenance ───────────────────────────────────────────────
    dataset::String = ""
    dataset_fingerprint::String = ""
    dv_scale::Float64 = 1.0
    # L'unité de dose DÉCLARÉE, et l'autorité dont elle vient. Vide = `mg`, le défaut historique.
    # `mg/kg` change la bande du volume implicite de M0 et l'unité de V et CL que M10 publie —
    # aucune donnée n'est convertie. Un dosage par kilo revient à IMPOSER V et CL proportionnels au
    # poids, donc le modèle n'est pas celui de la chaîne en mg : le manifeste doit le DIRE.
    # Le nombre d'observations ECARTEES parce que `DV = 0` exactement, et son motif. Un -1 dit
    # « non compte » : zero est une mesure, et on ne les confond pas.
    dv_zero_ecartees::Int = -1
    dose_units::String = ""
    dose_units_source::String = ""
    outdir::String = ""
    engine::String = "legacy"           # legacy | saemude
    engine_commit::String = ""
    stage::String = "init"              # dernière étape ACHEVÉE
    schema_version::Int = 1

    # ── taille du problème ───────────────────────────────────────────────────
    n_subjects::Int = 0
    n_obs::Int = 0
    n_burnin::Int = 0
    n_conv::Int = 0

    # ── M0 : repères ─────────────────────────────────────────────────────────
    nca::Dict{String,Float64} = Dict{String,Float64}()      # CL, V, KA, λz issus de la NCA
    base_fit_diagnostics::Dict{String,Any} = Dict{String,Any}()  # diagnostics RÉSIDUELS du fit simple
    data_quality::String = "unknown"    # ok | sparse | no_terminal_window | no_absorption_window

    # ── M1/M2 : structure ────────────────────────────────────────────────────
    proposer_ranking::Vector{String} = String[]   # ORDRE de priorité, jamais une troncature
    proposer_probs::Dict{String,Float64} = Dict{String,Float64}()
    # ── EXPOSITION NORMALISÉE PAR LA DOSE, calculée UNE FOIS en M1 et transportée ───────────────
    # Ces huit traits sont une propriété du JEU, pas d'un ajustement, et le classeur d'élimination
    # de la conception factorisée les lit à l'inférence. Ils voyagent DANS L'ÉTAT parce que la
    # campagne tourne en ÉTAGES : M2 relancé `--from M1` ne retrouverait pas
    # `XGB_structural_response.json`, que le lanceur ne copie pas. Un champ absent d'un ancien
    # point de reprise reste au défaut (`load_state` saute les clés qu'il ne trouve pas), donc
    # aucun état déjà sur le disque ne casse.
    # ⚠️ ILS NE SONT PAS RECALCULÉS EN JULIA, et c'est le fond de l'affaire : `Subject.times` est le
    # temps DEPUIS LA DERNIÈRE DOSE, donc un trapèze y intègre un profil REPLIÉ, là où
    # l'entraînement a intégré le TIME brut du CSV. Les deux coïncident en dose unique et divergent
    # à l'équilibre — la moitié du corpus. Une seule implémentation, celle du pont de M1.
    exposure_features::Dict{String,Float64} = Dict{String,Float64}()
    structure::String = ""                        # structure PRIMAIRE
    structure_parallel::String = ""               # conservée pour C, jamais éliminée en silence
    # TOUS les candidats ajustés, pas seulement les deux premiers. Le Pilier C calcule
    # `bic_pick = min(bic)` sur cette liste (`reconciliation/engine.py:95-99`) : si elle est vide, il
    # rend `chosen_structure = null` et le handover est cassé — ce qui était le cas.
    # ⚠️ N'y mettre QUE des candidats au MÊME niveau d'IIV. C prend le minimum sans savoir que des
    # BIC à niveaux d'IIV différents ne se comparent pas ; y verser tout le monde réintroduirait chez
    # lui exactement le biais que `comparable_pool` corrige ici (310 points d'écart mesurés).
    # Les rescapés hors pool vont dans `structural_rescued`, séparément et sans BIC opposable.
    structural_candidates::Vector{Dict{String,Any}} = Dict{String,Any}[]
    structural_rescued::Vector{Dict{String,Any}} = Dict{String,Any}[]
    structure_basis::String = ""                  # bic | adjudicator | data_shape | bic_fallback
    # Par paramètre (noms AppJP) — `parameter_estimability` : ce que le drapeau modèle-entier ne
    # peut pas dire à C, qui bloque une covariable sur le paramètre qu'elle touche. Vide tant que
    # M2 n'a pas tourné.
    estimability_by_parameter::Dict{String,String} = Dict{String,String}()
    estimability::String = "unknown"              # identified | core_identified_periphery_weak |
                                                  # weak_or_collapsed | undetermined_diagnostics |
                                                  # not_converged

    # ── paramètres courants ──────────────────────────────────────────────────
    param_names::Vector{String} = String[]
    theta::Vector{Float64} = Float64[]            # échelle naturelle
    omega::Vector{Float64} = Float64[]            # variances (Ω diagonale)
    rse_pct::Vector{Float64} = Float64[]

    # ── LES MODES CONDITIONNELS, POSITIONNELS ET SANS IDENTIFIANT (V17-7, décision d'O du 10/11) ──
    #
    # POURQUOI L'ÉTAT DOIT LES PORTER. Sous `evaluate_only` le noyau fait zéro itération, donc `s1`
    # — le départ de la recherche de Newton dans la marginale finale — reste à ZÉRO et la recherche
    # part du prior (`SaemUDE.jl:5295`). Réévaluer une estimation part alors froid et ne retrouve pas
    # ses modes sur les sujets peu informatifs : 406,84 points d'écart sur 170 sujets à 3 obs
    # (2026-10-25), et 5 906 contre 378 sur `F4a_r01`. Le remède EXISTE déjà de bout en bout —
    # `eta_init` dans `adapter.jl` et le noyau, qui fait `s1 .= eta_init` — et son propre commentaire
    # nomme la pièce qui manquait : « l'appelant qui a persisté `eta_map` le repose ici ». La voici.
    #
    # ⚠️ POSITIONNEL, ET SANS AUCUN IDENTIFIANT. Un vecteur par sujet, DANS L'ORDRE de `subjects`.
    # Le noyau n'a pas besoin des NOMS : il parcourt `subjects` dans son propre ordre. Écrire des
    # `subject_id` ici ferait porter à l'état une clé de RÉ-IDENTIFICATION — c'est ce que fait
    # `S0_eta_map.csv`, dont la première colonne est `subject_id`.
    # ⚠️ ET CE N'EST PAS « ANONYME » : c'est **non ré-identifiant SANS LES DONNÉES**. Pour qui
    # possède le jeu, l'ordre suffit à réattribuer chaque η à son sujet. La protection reste
    # `.gitignore` (tout `artifacts/` y est, ligne 19).
    #
    # ⚠️ UN VECTEUR POSITIONNEL EST MUET SUR SON APPARIEMENT, d'où l'empreinte. Si l'ordre des
    # sujets changeait entre l'écriture et la lecture, les η iraient au mauvais sujet EN SILENCE —
    # et un départ chaud faux est pire qu'un départ froid, parce qu'il a l'air d'une amélioration.
    # L'empreinte porte sur la liste ORDONNÉE des identifiants telle que le JEU la donne ; elle est
    # calculée à l'écriture comme à la lecture, et un désaccord REFUSE en nommant les deux. Jamais
    # de réappariement.
    #
    # ⚠️ ET LES MODES S'AUTO-INVALIDENT, SANS TOUCHER AUX HUIT SITES QUI ÉCRIVENT θ. Huit étages
    # font `s.theta = copy(fit.theta)` (M3 ×3, M4, M5 ×2, M6, M7) : y ajouter l'écriture des modes
    # serait huit occasions d'en oublier une, et un oubli laisserait des modes PÉRIMÉS — calculés à
    # un autre θ — qu'un départ chaud emploierait sans le savoir. Un départ chaud faux est pire
    # qu'un départ froid. On garde donc le θ AUQUEL les modes ont été calculés, et la lecture refuse
    # si `theta` a bougé, au bit. Aucun étage n'a à se souvenir de rien : qui réajuste invalide.
    #
    # ⚠️ ET LA CLÉ N'EST PAS LE SEUL θ (correction d'O, 10/11). Un mode conditionnel dépend de θ,
    # mais AUSSI de Ω, de σ et de la spécification du modèle. Le cas qui passerait sous une clé
    # réduite à θ n'est pas hypothétique, il est MESURÉ sur la tobramycine v1.6.8 : « en passe 2, M5
    # rebascule l'erreur résiduelle de proportionnelle à combinée » — à θ inchangé au bit. Des modes
    # calculés sous l'ancien σ seraient alors acceptés, et un départ chaud faux a l'air d'une
    # amélioration. La clé porte donc θ, Ω, σ_add, σ_prop ET `cle_specification` (model_digest +
    # n_transit), et un seul qui bouge REFUSE.
    eta_modes::Vector{Vector{Float64}} = Vector{Float64}[]
    n_sujets_modes::Int = 0                       # 0 = aucun mode persisté (état d'avant ce champ)
    empreinte_ordre_sujets::String = ""           # "" = pas d'empreinte, donc pas de départ chaud
    modes_cle::String = ""                        # la clé complète à laquelle les modes ont été calculés

    # ── M4 : IIV / IOV ───────────────────────────────────────────────────────
    # `iiv_mask[i]` = le paramètre i porte-t-il un η ? Champ de première classe : retirer un η peut
    # être ce qui REND LA CONVERGENCE POSSIBLE, donc c'est un levier dès M2, pas seulement en M4.
    iiv_mask::Vector{Bool} = Bool[]
    iiv_reduced_for_convergence::Bool = false     # l'IIV a-t-elle été réduite pour faire converger ?
    iov::Bool = false
    omega_k::Vector{Float64} = Float64[]          # variances inter-occasions

    # ── M5 : erreur résiduelle ───────────────────────────────────────────────
    residual_error::String = "combined"           # additive | proportional | combined
    # QUI A DÉCIDÉ CETTE FORME : `discovered` (M5 l'a choisie par BIC sur les résidus) |
    # `imposed` (l'opérateur l'a déclarée par `--residual-error`) | `not_decided` (M5 n'a pas
    # tourné, et la valeur ci-dessus n'est que le défaut du champ).
    #
    # ⚠️ POURQUOI UN TROISIÈME ÉTAT ET NON UN BOOLÉEN. `residual_error` vaut "combined" dès la
    # construction de l'état : un consommateur qui lit ce champ seul ne peut pas distinguer « M5 a
    # comparé les trois formes et retenu combined » de « personne n'a rien décidé et c'est le défaut
    # du champ ». Le défaut de `covariate_model_origin` était le même, et celui des cinq booléens du
    # fit aussi : l'absence d'une décision n'est pas la décision par défaut. `not_decided` le dit.
    #
    # ⚠️ ET `imposed` N'EST PAS UN RÉSULTAT DE CRIBLAGE. Une forme imposée éprouve le moteur contre
    # une spécification donnée — même statut que `--covariates` pour les covariables, et le
    # manifeste le dit en haut, pour qu'un consommateur n'ait pas à parcourir les artefacts pour le
    # découvrir.
    residual_error_origin::String = "not_decided"  # imposed | discovered | not_decided
    # ── QUI A DÉCIDÉ L'ORDRE, ET AVEC QUEL MODÈLE (lignes 3 et 4 de la liste de gel) ─────────
    # ⚠️ LE REPLI ÉTAIT MUET. `_m2_politique` avait NEUF sorties anticipées rendant un dictionnaire
    # vide — pas d'outdir, pont absent, traits indisponibles, appel échoué, réponse absente, JSON
    # illisible, statut non `ok`, aucune ligne, et l'ajustement lui-même échoué — et la boucle
    # suivait alors l'ordre de M1 SANS que rien ne le dise au consommateur. Mesuré deux fois le
    # 2026-10-26 : des modèles absents d'un worktree ont fait répondre `skipped` à M1 puis se
    # replier la politique, préflight AU VERT les deux fois. `not_decided` et jamais le défaut du
    # champ : l'absence d'une décision n'est pas la décision par défaut.
    #   `proposer_origin` : `data_shape` | `fallback_<statut>` | `not_decided`
    #   `policy_origin`   : `repair_policy` | `fallback_<cause>` | `not_decided`
    proposer_origin::String = "not_decided"
    policy_origin::String = "not_decided"
    # L'EMPREINTE DU FICHIER .joblib RÉELLEMENT CHARGÉ, par rôle (`proposer`, `policy`,
    # `adjudicator`). Les trois ne sont PAS suivis par git : deux arbres de travail peuvent
    # présenter le MÊME chemin et deux contenus, et un résultat ne nommait alors pas le modèle qui
    # l'a produit. Le 2026-10-24, le code de KB v8 lui-même s'est révélé perdu faute d'avoir été
    # commité — un artefact qui ne porte pas l'empreinte de son producteur est la même classe.
    modeles_sha256::Dict{String,String} = Dict{String,String}()
    # ── LA LONGUEUR DE LA CHAÎNE DE TRANSIT, ET QUI L'A DÉCIDÉE ──────────────────────────────
    # ⚠️ HYPOTHÈSE CACHÉE jusqu'au 2026-10-06. `PKDT_B_N_TRANSIT` (défaut **3**) façonne le modèle
    # d'absorption, n'est écrite par AUCUN étage, et n'apparaissait nulle part dans le manifeste
    # B→C : toute campagne qui ne l'avait pas déclarée a tourné avec une chaîne à 3 sans que son
    # consommateur puisse le savoir. C'est le défaut des unités du 04/10 — un réglage qui façonne
    # le modèle et que le consommateur ne voit pas.
    # `n_transit_source` : `default` | `operator_declared` | `estimated`. Lu de l'ENVIRONNEMENT au
    # moment de M0 et ENREGISTRÉ ICI, parce que M10 tourne souvent dans un AUTRE process où la
    # variable peut avoir une autre valeur — relire l'environnement à l'export étiquetterait le
    # modèle avec un réglage qui n'est pas celui qui l'a produit.
    n_transit::Int = 0                            # 0 = non renseigné (état d'avant ce champ)
    n_transit_source::String = ""
    sigma_add::Float64 = NaN
    sigma_prop::Float64 = NaN

    # ── M3/M6 : covariables ──────────────────────────────────────────────────
    covariates::Vector{CovariateEffect} = CovariateEffect[]

    # ── M8 : correction structurelle ─────────────────────────────────────────
    flux_correction::Dict{String,Any} = Dict{String,Any}()   # forme distillée, ΔBIC, réinjecté ?

    # ── qualité courante ─────────────────────────────────────────────────────
    bic::Float64 = NaN
    ofv::Float64 = NaN
    converged::Bool = false
    # ── LE COMPTE D'ITÉRATIONS, PAR PHASE — ET POURQUOI IL FALLAIT LE FAIRE REMONTER ─────────
    # `completed_iterations` est calculé par le noyau (`SaemUDE.jl:6362`, dans ses diagnostics) et
    # n'atteignait NI l'état NI le journal : mesuré le 2026-10-11, grep à zéro dans les deux. Même
    # classe que `_mstep_closed_form_only`, une mesure calculée puis jetée.
    #
    # CE QU'ON NE POUVAIT PAS DIRE SANS LUI. Les trois conditions du critère d'arrêt portent sur des
    # VARIATIONS ENTRE ITÉRATIONS, et avec γ = 1/(it−K₁) la dérive passe sous le seuil PAR
    # ARITHMÉTIQUE en quelques dizaines d'itérations. La règle mesure donc la décroissance de γ et
    # non la convergence de la moyenne stochastique — mais sans le compte, impossible de dire À
    # QUELLE itération elle est tombée, donc impossible de savoir si le lissage a eu lieu.
    #
    # La phase est ce qui compte : un arrêt pendant le BURN-IN et un arrêt pendant le LISSAGE n'ont
    # pas le même sens. `-1` = non renseigné, jamais confondu avec zéro itération.
    # ── LES CINQ FAITS QUE `converged` CONFONDAIT ────────────────────────────────────────────
    # `converged` vaut vrai si et seulement si la règle d'arrêt a tiré ET la marginale est finie ET
    # Michaelis-Menten est identifié ET aucun paramètre ne bute. Son complément mélange donc « allé
    # au bout de son budget » avec trois échecs distincts, et M2 filtrait sa sélection de structure
    # là-dessus. Démontré sur un cas : tolérance par défaut → arrêt à 60/70, `converged = true` ;
    # tolérance 0 → 70/70, `converged = FALSE`. Le second est strictement mieux conduit.
    #
    # `converged` est CONSERVÉ tel quel : Pillar C le lit (I-C4), et le changer est un changement
    # de contrat `B_TO_C`. Ces cinq-ci s'ajoutent, et `bic_interpretable` est celui que la
    # sélection de structure doit lire.
    stopped_by_rule::Bool = false
    completed_budget::Bool = false
    at_bound::Bool = false
    marginal_truncated::Bool = false
    mm_not_identified::Bool = false
    bic_interpretable::Bool = true
    iterations_total::Int = -1
    iterations_burnin::Int = -1
    iterations_lissage::Int = -1
    arret_anticipe::Bool = false
    diagnostics::Dict{String,Any} = Dict{String,Any}()       # le contrat ~39 de fit_diagnostics.jl

    # ── M9 : vérification ────────────────────────────────────────────────────
    verification::Dict{String,Any} = Dict{String,Any}()      # pcVPC, bootstrap, conditionnement
    # Stabilité bootstrap du modèle primaire ET du modèle parallèle, sur les MÊMES rééchantillons.
    # Exporté tel quel par M10 : le Pilier C y lit `parallel.convergence_rate` pour décider s'il élève
    # le prior de forme XGBoost au-dessus du choix BIC (`reconciliation/engine.py:104`, seuil 0,8).
    # Vide, ce seuil est TOUJOURS manqué et le modèle parallèle ne peut jamais être promu — l'invariant
    # « le BIC n'est pas le seul critère » se retrouve désactivé sans que rien ne le dise.
    bootstrap_stability::Dict{String,Any} = Dict{String,Any}()

    # ── traçabilité ──────────────────────────────────────────────────────────
    history::Vector{StageDecision} = StageDecision[]
    # ── L29 : LES CANDIDATS ÉVALUÉS, COUPÉS ET EN ÉCHEC, PAR ÉTAGE ──────────────────────────────
    # Exigence d'O (2026-10-31) : « le manifeste porte, par étage, le nombre de candidats évalués et
    # le nombre de candidats coupés ». Un étage qui annonce une structure ou un jeu de covariables
    # sans dire combien de candidats l'horloge lui a retirés laisse lire une comparaison complète là
    # où elle ne l'est pas.
    # ⚠️ IL EST SUR L'ÉTAT ET NON LU DIRECTEMENT PAR M10, parce que `run_stage.jl` exécute chaque
    # étape dans un PROCESSUS SÉPARÉ : des compteurs en mémoire y seraient vides au moment de M10.
    # L'état, lui, traverse les processus par le point de reprise.
    candidats_par_etage::Dict{String,Any} = Dict{String,Any}()
    warnings::Vector{String} = String[]
    loop_pass::Int = 0                  # numéro de passe dans la boucle M3→M7 / M8→M3
end

"""La clé de comparabilité de l'état courant."""
comparability_key(s::ModelState) = ComparabilityKey(
    s.dataset_fingerprint, s.n_subjects, s.n_obs, s.iov, s.n_burnin, s.n_conv, s.engine)

"""Clé de SPÉCIFICATION : `model_digest` + `n_transit`. C'est elle que la péremption (`stale_stages`) et
la détection de cycle de M7 (`_m7_cle_cycle`) comparent (V17-8, O le 10/11). `model_digest` reste ce
qu'il est : il sert ailleurs, et changer sa valeur réécrirait les empreintes de tous les états passés."""
cle_specification(s::ModelState) = string(model_digest(s), "|n_transit=", s.n_transit)

"""
    cle_des_modes(s::ModelState) -> String

LA CLÉ À LAQUELLE DES MODES CONDITIONNELS SONT VALIDES : θ, Ω, σ_add, σ_prop ET la spécification.

Un mode conditionnel est l'argmax d'une densité qui dépend de TOUT le point, pas seulement de θ.
Une clé réduite à θ laisserait passer le cas mesuré sur la tobramycine v1.6.8 — « en passe 2, M5
rebascule l'erreur résiduelle de proportionnelle à combinée », à θ inchangé au bit : les modes
calculés sous l'ancien σ seraient acceptés (correction d'O, 2026-11-10).

Elle est écrite en clair, comme `model_digest`, et non hachée : un refus doit NOMMER ce qui a bougé,
et une empreinte opaque ferait écrire « la clé diffère » sans dire laquelle des cinq pièces.
"""
cle_des_modes(s::ModelState) = string(
    "theta=", join(repr.(s.theta), ","),
    "|omega=", join(repr.(s.omega), ","),
    "|sadd=", repr(s.sigma_add), "|sprop=", repr(s.sigma_prop),
    "|", cle_specification(s))

"""Empreinte du MODÈLE (pas des données) : ce qui, s'il change, périme les décisions prises avant.

Volontairement construite sur la SPÉCIFICATION et non sur les valeurs estimées : deux ajustements du
même modèle qui diffèrent à la 6ᵉ décimale ne périment rien, alors qu'une covariable ajoutée si."""
function model_digest(s::ModelState)
    cov = sort([string(c.covariate, "->", c.parameter, ":", c.shape) for c in s.covariates])
    return string(s.structure, "|iiv=", join(Int.(s.iiv_mask), ""), "|iov=", s.iov,
                  "|err=", s.residual_error, "|cov=", join(cov, ","),
                  "|flux=", get(s.flux_correction, "reinjected", false))
end

"""Pose la forme d'erreur rendue par un ajustement — en REFUSANT d'écraser une forme imposée.

`s.residual_error = String(fit.err_model)` est juste en criblage : l'ajustement rapporte la forme
sous laquelle il a tourné. Mais si l'opérateur a IMPOSÉ une forme et qu'un ajustement en rapporte
une autre, écrire silencieusement celle de l'ajustement ferait sortir une campagne qui annonce
valider une spécification sous une erreur qu'elle n'a pas demandée — et personne ne le verrait,
puisque le champ final serait cohérent avec lui-même.

Le désaccord est donc une ERREUR, pas un avertissement : il signifie que la forme n'a pas été
transportée jusqu'au moteur, c'est-à-dire que les ajustements déjà faits ne portent pas l'erreur
annoncée. Continuer, ce serait publier des BIC sous une erreur inconnue."""
function _poser_erreur_residuelle!(s::ModelState, rendue, etage::AbstractString)
    r = lowercase(strip(String(rendue)))
    if lowercase(strip(s.residual_error_origin)) == "imposed"
        attendue = lowercase(strip(s.residual_error))
        r == attendue || error(
            "$etage : l'erreur résiduelle est IMPOSÉE à « $attendue » et l'ajustement a rendu " *
            "« $r ». La forme n'a donc pas atteint le moteur, et les ajustements de cet étage ne " *
            "portent pas l'erreur annoncée — leurs BIC ne sont pas ceux de la spécification " *
            "validée. Refus plutôt qu'un champ cohérent avec lui-même et faux.")
        return s
    end
    s.residual_error = String(rendue)
    return s
end

"""Enregistre une décision d'étape et fait avancer l'état. Toute étape DOIT passer par ici : c'est
ce qui garantit qu'aucune décision n'est prise sans être traçable jusqu'au Pilier C."""
function record!(s::ModelState, stage::String, decision::String, basis::String;
                 delta_bic::Float64=NaN, details::Dict{String,Any}=Dict{String,Any}())
    push!(s.history, StageDecision(stage=stage, decision=decision, basis=basis,
                                   model_digest=model_digest(s),
                                   cle_specification=cle_specification(s), delta_bic=delta_bic,
                                   details=details))
    s.stage = stage
    # ── L29 — LES COMPTEURS DE CANDIDATS REMONTENT ICI, et pas à quatorze endroits ──────────────
    # `record!` est LE point que chaque étage traverse à sa décision : y fusionner les compteurs les
    # fait arriver sur l'état — donc dans le point de reprise, donc jusqu'à M10 — sans qu'aucun
    # étage ait à y penser. On FUSIONNE au lieu d'écraser : M7 rejoue M3 et M5, et deux passes du
    # même étage doivent s'additionner plutôt que la seconde effacer la première.
    isdefined(@__MODULE__, :fusionner_compteurs_candidats!) &&
        fusionner_compteurs_candidats!(s.candidats_par_etage)
    return s
end

"""Les décisions PÉRIMÉES : prises sur un modèle qui n'est plus le modèle courant.

C'est le moteur de M7. Si M4 (IIV) et M5 (erreur résiduelle) ont statué avant que M3/M6 ne modifient
les covariables, leurs verdicts portent sur un modèle qui n'existe plus — et un pipeline en une seule
passe les fige quand même. `stale_stages` répond à « que faut-il rejouer ? »."""
function stale_stages(s::ModelState, watched::Vector{String}=["M3", "M4", "M5", "M6"])
    cur = model_digest(s)
    cle = cle_specification(s)
    out = String[]
    for w in watched
        idx = findlast(d -> d.stage == w, s.history)
        idx === nothing && continue
        d = s.history[idx]
        # V17-8 (O, 10/11) : la clé porte `n_transit`, que `model_digest` ne voit que si le nom de
        # structure la porte. Sans elle, un étage décidé sous n = 3 passait pour COURANT sous n = 4,
        # et `m7_replay` disait « clean » : le défaut faisait MANQUER un rejeu. Une décision écrite
        # avant le champ n'a pas de clé : on s'y rabat sur `model_digest`, comme avant.
        courant = isempty(d.cle_specification) ? d.model_digest == cur : d.cle_specification == cle
        courant || push!(out, w)
    end
    return out
end

"""Empreinte stable d'un jeu de données : ce qui identifie les DONNÉES, indépendamment du modèle.
Volontairement bon marché (taille + agrégats), pas un hachage cryptographique : le but est de
détecter qu'on a changé de jeu ou filtré des sujets, pas de résister à un adversaire."""
function dataset_fingerprint(subjects)::String
    n = length(subjects)
    nobs = sum(length(s.y) for s in subjects; init=0)
    tsum = 0.0; ysum = 0.0
    for s in subjects
        tsum += sum(s.times; init=0.0)
        ysum += sum(s.y; init=0.0)
    end
    return string("n", n, "_o", nobs, "_t", round(tsum, digits=3), "_y", round(ysum, digits=3))
end

# ── Sérialisation ────────────────────────────────────────────────────────────
# JSON plutôt qu'un format binaire : l'état doit être LISIBLE et diffable à la main. C'est un
# artefact de recherche que l'utilisateur doit pouvoir ouvrir pour comprendre une décision, pas un
# détail d'implémentation.

_ser(x::CovariateEffect) = Dict{String,Any}(
    "covariate" => x.covariate, "parameter" => x.parameter, "beta" => _jn(x.beta),
    "rse_pct" => _jn(x.rse_pct), "shape" => x.shape, "delta_bic" => _jn(x.delta_bic),
    "source" => x.source, "prior_supported" => x.prior_supported,
    "permutation_p" => _jn(x.permutation_p),
    "center" => _jn(x.center), "scale" => _jn(x.scale), "reference" => _jn(x.reference),
    # ⚠️ UN CHAMP AJOUTÉ À LA STRUCTURE ET OUBLIÉ ICI NE TRAVERSE PAS : `_ser` est écrit à la main,
    # donc il n'hérite pas des nouveaux champs comme `state_to_dict` le fait pour l'état. Un
    # `k_constants` absent du manifeste laisserait le Pilier C lire un effet découvert comme un effet
    # ordinaire, sans voir ce qu'il a coûté.
    "k_constants" => x.k_constants, "expression" => x.expression)

# ⚠️ `details` PASSE PAR `_jn`, ET IL NE LE FAISAIT PAS. Mesuré le 2026-11-04 : un bras de 8 h 27
# (pccp_woillard2011, jobs 1727267_0 et 1727274_0) est mort dans `save_state` sur « -Inf not allowed
# to be written in JSON spec », APRÈS avoir payé tous ses ajustements. `_jn` est récursif depuis le
# 31/10 et `state_to_dict` le câble dans chaque branche qu'il possède — mais `_ser` est écrit À LA
# MAIN, exactement comme l'avertissement de `_ser(::CovariateEffect)` ci-dessus le dit, et son
# `details` était le champ qui n'avait pas hérité. La valeur venait de M7 : `"gain_vs_courante" =>
# gain` avec `gain == -Inf` quand aucun candidat n'a de gain fini (m7_reloop.jl:396 → 479 → 527).
# Le chemin de la pile le nommait : état → Vector{Dict} (`history`) → Dict → Dict → Float64.
_ser(x::StageDecision) = Dict{String,Any}(
    "stage" => x.stage, "decision" => x.decision, "basis" => x.basis,
    "model_digest" => x.model_digest, "cle_specification" => x.cle_specification,
    "delta_bic" => _jn(x.delta_bic),
    "details" => _jn(x.details))

# NaN/Inf ne sont pas du JSON valide : on les sérialise en `null` plutôt que d'écrire un fichier
# que le consommateur Python ne saura pas relire.
# ─────────────────────────────────────────────────────────────────────────────────────────────────
# `_jn` — UN NON-FINI DEVIENT `null`, ET IL LE DEVIENT À TOUTE PROFONDEUR
#
# CE QUI ÉTAIT FAUX, mesuré le 2026-10-31 (demande d'O sur la tâche 19 de L16, job 1706571, qui
# levait « Inf not allowed to be written in JSON spec » depuis `save_state`). `_jn` ne couvrait
# qu'une PROFONDEUR DE UN : `state_to_dict` l'appliquait aux `Float64`, aux `Vector{Float64}` et aux
# VALEURS d'un `Dict`, mais `_jn(x) = x` renvoyait tel quel tout conteneur imbriqué. Trois formes
# échappaient, et les trois ont été reproduites :
#     `diagnostics["x"] = Inf`                                      -> OK (couvert)
#     `diagnostics["v"] = [1.0, Inf]`                               -> LEVAIT
#     `diagnostics["multistart_seeds"] = [Dict("objective" => Inf)]` -> LEVAIT
#     `diagnostics["a"] = Dict("b" => Inf)`                          -> LEVAIT
#
# ET L22 A RENDU CE CHEMIN ATTEIGNABLE. `multistart_seeds` porte `"objective" => Float64(f.objective)`
# par graine, et depuis L22 l'objectif d'une graine coupée par l'horloge vaut `Inf` DÉLIBÉRÉMENT
# (« ce que l'horloge a coupé n'est pas évalué »). Un run dont une graine est coupée écrivait donc un
# état que JSON3 refuse, et mourait à la sauvegarde — après avoir payé tous ses ajustements. Ce n'est
# pas un défaut de L22 : c'est une valeur légitime qu'un sérialiseur par liste de types ne voyait pas.
#
# ⚠️ CE CORRECTIF NE PEUT RIEN CHANGER À UN ÉTAT QUI S'ÉCRIVAIT DÉJÀ. Tout non-fini imbriqué faisait
# LEVER `JSON3.pretty` : son rayon d'action est donc exactement l'ensemble des runs qui mouraient.
# Il convertit des plantages en `null`, jamais une valeur en une autre.
#
# `_jn_compte` est remis à zéro par `state_to_dict` et publié à côté du résultat : un `null` dont
# rien ne dit s'il y en avait un ou mille ne se relit pas (exigence d'O : « écrire null avec un état
# explicite »).
# ─────────────────────────────────────────────────────────────────────────────────────────────────
# DEUX COMPTES, PARCE QUE LE PREMIER A UNE BASE NON NULLE. `_non_finis_remplaces_par_null` compte
# TOUT, et un `ModelState` neuf en porte déjà QUATRE : `ofv`, `bic`, `sigma_add` et `sigma_prop`
# valent `NaN` par défaut. Un lecteur qui verrait « 5 » ne saurait pas s'il lit un vrai `Inf` ou du
# bruit de champs non renseignés — un compte dont la base n'est pas zéro ne se relit pas.
# `_non_finis_imbriques` compte ceux qu'atteignent les méthodes de CONTENEUR ci-dessous, c'est-à-dire
# exactement ceux qui faisaient LEVER `JSON3.pretty` avant ce correctif. Lui, sa base EST zéro : à 0,
# l'état se serait écrit tel quel ; au-delà, il mourait.
const _JN_COMPTE = Ref(0)
const _JN_IMBRIQUE = Ref(0)
const _JN_PROF = Ref(0)
function _jn(x::Float64)
    isfinite(x) && return x
    _JN_COMPTE[] += 1
    _JN_PROF[] >= 1 && (_JN_IMBRIQUE[] += 1)
    return nothing
end
_jn(x::AbstractFloat) = _jn(Float64(x))
function _jn(d::AbstractDict)
    _JN_PROF[] += 1
    r = Dict{String,Any}(string(k) => _jn(v) for (k, v) in d)
    _JN_PROF[] -= 1
    return r
end
function _jn(v::AbstractVector)
    _JN_PROF[] += 1
    r = Any[_jn(x) for x in v]
    _JN_PROF[] -= 1
    return r
end
_jn(t::Tuple) = _jn(collect(t))
_jn(x) = x

function state_to_dict(s::ModelState)
    _JN_COMPTE[] = 0; _JN_IMBRIQUE[] = 0; _JN_PROF[] = 0
    d = Dict{String,Any}()
    for f in fieldnames(ModelState)
        v = getfield(s, f)
        d[String(f)] = if v isa Vector{Dict{String,Any}}
            [Dict{String,Any}(k => _jn(x) for (k, x) in e) for e in v]
        elseif v isa Vector{CovariateEffect} || v isa Vector{StageDecision}
            [_ser(x) for x in v]
        elseif v isa Vector{Float64}
            [_jn(x) for x in v]
        elseif v isa Float64
            _jn(v)
        elseif v isa Dict
            Dict{String,Any}(string(k) => _jn(x) for (k, x) in v)
        else
            v
        end
    end
    # Le COMPTE des non-finis remplaces par `null`, publie a cote de l'etat : un `null` dont rien
    # ne dit s'il y en avait un ou mille ne se relit pas. `load_state` ignore les cles qu'il ne
    # connait pas (il itere `fieldnames(ModelState)`), donc ce champ ne casse aucun chargement.
    d["_non_finis_remplaces_par_null"] = _JN_COMPTE[]
    d["_non_finis_imbriques"] = _JN_IMBRIQUE[]
    return d
end

"""Écrit l'état COURANT (`<outdir>/model_state.json`) **et** son point de reprise d'étape.

Le point de reprise est ce qui permet de ne rejouer QUE l'étape qui a échoué. Sans lui, un seul
fichier est écrasé à chaque étape : si M5 tombe, l'état d'après M4 n'existe plus et il faut repayer
M0→M4 — c'est-à-dire l'essentiel des fits SAEM, la partie coûteuse.

Un point de reprise n'est écrit que par une étape qui **s'est terminée**. Une étape qui lève ne
touche à rien : le dernier point de reprise reste celui de l'étape précédente, donc valide."""
function save_state(s::ModelState, path::String="")
    p = isempty(path) ? joinpath(s.outdir, "model_state.json") : path
    mkpath(dirname(p))
    d = state_to_dict(s)
    open(p, "w") do io
        JSON3.pretty(io, d)
    end
    # Point de reprise, nommé par l'étape achevée. `loop_pass` est dans le nom : M7 peut rejouer M3
    # ou M5 plusieurs fois, et écraser le point de reprise de la passe 1 par celui de la passe 2
    # rendrait la boucle non reprenable.
    if !isempty(s.outdir) && !isempty(s.stage) && s.stage != "init"
        cp = checkpoint_path(s.outdir, s.stage, s.loop_pass)
        mkpath(dirname(cp))
        open(cp, "w") do io
            JSON3.pretty(io, d)
        end
    end
    return p
end

"""Chemin d'un point de reprise. `pass > 0` suffixe la passe de boucle (M7 rejoue des étapes)."""
checkpoint_path(outdir::AbstractString, stage::AbstractString, pass::Int=0) =
    joinpath(outdir, "checkpoints", pass > 0 ? "$(stage)_pass$(pass).json" : "$(stage).json")

"""L'ORDRE des étapes. Sert à répondre à « quelle est l'étape précédente ? » et « qu'est-ce qui est
déjà fait ? ». M4 est après M3 : les covariables expliquent de la variabilité, donc élaguer les η
avant de les avoir posées supprimerait un η qui n'est que le reflet d'une covariable non modélisée."""
# L'ORDRE D'EXÉCUTION, PAS L'ORDRE DES NUMÉROS. `run_all.jl` enchaîne M3 → M6 → M4 → M5 : les formes
# de covariables (M6) se décident avant l'IIV/IOV (M4) et l'erreur résiduelle (M5), qui les
# supposent fixées. `invalidate_from!` parcourt cette liste ; quand elle suivait les numéros,
# `--redo M6` effaçait M7…M10 et laissait M4 et M5 intacts — et M5, rechargé de son point de
# reprise, remettait dans l'état final les covariables d'AVANT le rejeu. Mesuré le 2026-09-20 sur
# `sim_2cmt_lag_cov` : M6 rejoué retenait `WT->V`, le résumé final disait `WT->CL: -0,212`, au
# dixième de millième le β de l'exécution précédente. Un point de reprise qui survit à
# l'invalidation de ce qui le précède n'est pas une reprise, c'est un fantôme.
const STAGE_ORDER = ["M0", "M1", "M2", "M3", "M6", "M4", "M5", "M7", "M8", "M9", "M10"]

stage_index(stage::AbstractString) = findfirst(==(uppercase(String(stage))), STAGE_ORDER)

"""Les étapes déjà franchies, dans l'ordre — lues sur le DISQUE, pas déduites de l'état courant.

C'est la réponse à « où en suis-je et que puis-je reprendre ? » après un échec ou une interruption."""
function available_checkpoints(outdir::AbstractString)
    dir = joinpath(outdir, "checkpoints")
    isdir(dir) || return String[]
    faits = String[]
    for st in STAGE_ORDER
        isfile(checkpoint_path(outdir, st)) && push!(faits, st)
    end
    return faits
end

"""Charge le point de reprise d'une étape donnée."""
function load_checkpoint(outdir::AbstractString, stage::AbstractString, pass::Int=0)
    p = checkpoint_path(outdir, stage, pass)
    isfile(p) || error("point de reprise absent : $p\nDisponibles : " *
                       (isempty(available_checkpoints(outdir)) ? "aucun" :
                        join(available_checkpoints(outdir), ", ")))
    return load_state(p)
end

"""L'état tel qu'il était AVANT `stage` — le point de départ pour rejouer cette étape seule.

Remonte au point de reprise de l'étape précédente RÉELLEMENT présente : si M4 n'a jamais tourné,
rejouer M5 repart de M3. Renvoie `nothing` pour M0 (aucun état antérieur) ou si rien n'existe."""
function state_before(outdir::AbstractString, stage::AbstractString)
    i = stage_index(stage)
    i === nothing && error("étape inconnue : $stage (attendu $(join(STAGE_ORDER, ", ")))")
    for j in (i - 1):-1:1
        isfile(checkpoint_path(outdir, STAGE_ORDER[j])) &&
            return (load_checkpoint(outdir, STAGE_ORDER[j]), STAGE_ORDER[j])
    end
    return (nothing, "")
end

"""Efface les points de reprise de `stage` et de TOUTES les étapes suivantes.

À appeler quand on rejoue une étape : les points de reprise en aval décrivent un modèle qui n'existe
plus. Les laisser ferait croire qu'un M9 déjà passé qualifie le nouveau modèle."""
function invalidate_from!(outdir::AbstractString, stage::AbstractString)
    i = stage_index(stage)
    i === nothing && return String[]
    efface = String[]
    for j in i:length(STAGE_ORDER)
        dir = joinpath(outdir, "checkpoints")
        isdir(dir) || break
        for f in readdir(dir)
            (f == "$(STAGE_ORDER[j]).json" || startswith(f, "$(STAGE_ORDER[j])_pass")) || continue
            rm(joinpath(dir, f); force=true); push!(efface, f)
        end
    end
    return efface
end

"""
    empreinte_ordre_sujets(subjects) -> String

L'EMPREINTE DE L'ORDRE DES SUJETS, qui rend un vecteur positionnel vérifiable.

`eta_modes` est positionnel et sans identifiant, pour ne pas faire porter à l'état une clé de
ré-identification. Le prix de ce choix est qu'il est MUET sur son appariement : si l'ordre de
`subjects` changeait entre l'écriture et la lecture, les η iraient au mauvais sujet EN SILENCE, et
un départ chaud faux est pire qu'un départ froid parce qu'il a l'air d'une amélioration.

L'empreinte porte sur la liste ORDONNÉE des identifiants TELLE QUE LE JEU LA DONNE — pas sur un tri,
qui masquerait précisément la permutation qu'on veut voir. Elle est calculée à l'écriture comme à la
lecture, et le désaccord se REFUSE en nommant les deux ; on ne réapparie jamais.

⚠️ ELLE NE REND PAS L'ÉTAT ANONYME, et ce n'est pas son rôle : l'empreinte est un contrôle
d'appariement, pas une protection. Un vecteur positionnel reste **non ré-identifiant SANS LES
DONNÉES** — pour qui possède le jeu, l'ordre suffit. La protection est `.gitignore`.
"""
function empreinte_ordre_sujets(subjects)::String
    isempty(subjects) && return ""
    # ⚠️ LE PLIAGE EST ÉCRIT ICI, et ce n'est pas du zèle. `SHA` n'est PAS une dépendance de ce
    # projet Julia (vérifié : aucun appel à `sha256` dans `src/`, rien dans `Project.toml` — les
    # occurrences du mot sont des NOMS DE CHAMPS). Et `Base.hash` n'est pas garanti stable d'une
    # version de Julia à l'autre, alors qu'un état écrit par un run est relu par un autre : une
    # empreinte instable ferait REFUSER des appariements justes, c'est-à-dire éteindrait le départ
    # chaud sans le dire. FNV-1a 64 bits, écrit en clair, ne dépend de rien et ne bouge pas.
    h = 0xcbf29ce484222325
    for (i, sj) in enumerate(subjects)
        i == 1 || (h = (h ⊻ 0x1f) * 0x100000001b3)      # séparateur : "a","bc" ≠ "ab","c"
        for b in codeunits(String(getfield(sj, :id)))
            h = (h ⊻ UInt64(b)) * 0x100000001b3
        end
    end
    return string(h, base=16, pad=16)
end

"""
    verifier_modes_apparies(s::ModelState, subjects) -> (Vector{Vector{Float64}} | nothing, String)

Rend les modes de l'état SI ils s'apparient à ces sujets, et sinon `nothing` AVEC son motif.

Les trois refus sont distincts et le motif les sépare, parce qu'« aucun départ chaud » a des causes
qu'un `nothing` nu confondrait : l'état est d'avant le champ, le compte de sujets ne correspond pas,
ou l'ORDRE a changé. Le troisième est le seul qui soit une alerte — les deux premiers sont des états
normaux.
"""
function poser_modes!(s::ModelState, fit, subjects)
    em = hasproperty(fit, :eta_map) ? getproperty(fit, :eta_map) : nothing
    if em === nothing || isempty(subjects)
        s.eta_modes = Vector{Float64}[]; s.n_sujets_modes = 0
        s.empreinte_ordre_sujets = ""; s.modes_cle = ""
        return "aucun mode à poser (l'ajustement ne porte pas d'`eta_map`)"
    end
    n = length(subjects)
    size(em, 1) == n || error(
        "poser_modes! : `eta_map` a $(size(em, 1)) ligne(s) pour $n sujet(s) — on REFUSE plutôt " *
        "que d'écrire un appariement faux")
    # ⚠️ UN POINT INCOMPLET NE PORTE PAS DE MODES, et ce garde-fou vient d'un TÉMOIN ROUGE.
    # `sigma_add` et `sigma_prop` valent `NaN` à la construction de l'état. Comme la clé compare des
    # `repr`, deux `NaN` sont ÉGAUX : des modes posés sous un σ non renseigné resteraient donc
    # valides au regard de la clé, alors qu'un mode conditionnel calculé sous un σ inconnu ne veut
    # rien dire. On refuse de les poser, plutôt que de les keyer sur un point incomplet.
    if !(isfinite(s.sigma_add) || isfinite(s.sigma_prop)) || isempty(s.theta)
        s.eta_modes = Vector{Float64}[]; s.n_sujets_modes = 0
        s.empreinte_ordre_sujets = ""; s.modes_cle = ""
        return ("aucun mode posé : le point est INCOMPLET (σ_add = $(s.sigma_add), " *
                "σ_prop = $(s.sigma_prop), $(length(s.theta)) θ) — un mode calculé sous un σ " *
                "inconnu ne veut rien dire, et la clé ne distinguerait pas deux NaN")
    end
    s.eta_modes = Vector{Float64}[Float64[em[i, j] for j in axes(em, 2)] for i in 1:n]
    s.n_sujets_modes = n
    s.empreinte_ordre_sujets = empreinte_ordre_sujets(subjects)
    s.modes_cle = cle_des_modes(s)
    return "$n sujet(s) × $(size(em, 2)) paramètre(s), empreinte $(s.empreinte_ordre_sujets)"
end

function verifier_modes_apparies(s::ModelState, subjects)
    isempty(s.eta_modes) &&
        return (nothing, "l'état ne porte aucun mode (état d'avant le champ, ou ajustement non persisté)")
    n = length(subjects)
    length(s.eta_modes) == n || return (nothing,
        "REFUS : $(length(s.eta_modes)) vecteur(s) de modes pour $n sujet(s) — un vecteur positionnel " *
        "ne se tronque pas, et réapparier serait fausser le départ")
    s.n_sujets_modes == n || return (nothing,
        "REFUS : l'état déclare $(s.n_sujets_modes) sujet(s) de modes et on en présente $n")
    emp = empreinte_ordre_sujets(subjects)
    isempty(s.empreinte_ordre_sujets) && return (nothing,
        "l'état porte des modes SANS empreinte d'ordre : le départ chaud est refusé plutôt que " *
        "risqué sur un appariement qu'on ne peut pas vérifier")
    s.empreinte_ordre_sujets == emp || return (nothing,
        "REFUS : l'ordre des sujets a CHANGÉ — empreinte de l'état « $(s.empreinte_ordre_sujets) », " *
        "empreinte des sujets présentés « $emp ». Les modes iraient au mauvais sujet ; on ne " *
        "réapparie pas.")
    all(v -> length(v) == length(s.eta_modes[1]), s.eta_modes) || return (nothing,
        "REFUS : les vecteurs de modes n'ont pas tous la même longueur")
    all(v -> all(isfinite, v), s.eta_modes) || return (nothing,
        "REFUS : un mode non fini — un départ chaud faux est pire qu'un départ froid")
    # ⚠️ LA CLÉ COMPLÈTE, AU BIT. C'est ce qui rend les huit sites d'écriture de θ inoffensifs : un
    # étage qui réajuste, OU QUI CHANGE σ SANS TOUCHER θ, périme les modes sans avoir à les connaître.
    # Le refus NOMME la pièce qui a bougé — c'est pourquoi la clé est lisible et non hachée.
    if s.modes_cle != cle_des_modes(s)
        _quoi = isempty(s.modes_cle) ? "aucune clé enregistrée" :
            let a = split(s.modes_cle, "|"), b = split(cle_des_modes(s), "|")
                d = [i <= length(b) && a[i] != b[i] ? first(split(a[i], "=")) : "" for i in eachindex(a)]
                join(filter(!isempty, d), ", ")
            end
        return (nothing,
            "REFUS : les modes ont été calculés à un AUTRE point — a changé depuis : $_quoi. " *
            "Un départ chaud périmé a l'air d'une amélioration.")
    end
    return (s.eta_modes, "$(n) sujet(s) × $(length(s.eta_modes[1])) paramètre(s), empreinte $emp")
end

_f64(x, default=NaN) = x === nothing ? default : Float64(x)
_str(x, default="") = x === nothing ? default : String(x)

"""Relit un état écrit par `save_state`. C'est ce qui permet d'invoquer une étape SEULE."""
function load_state(path::String)::ModelState
    isfile(path) || error("état introuvable : $path")
    d = JSON3.read(read(path, String))
    s = ModelState()
    for f in fieldnames(ModelState)
        k = String(f)
        haskey(d, Symbol(k)) || continue
        v = d[Symbol(k)]
        T = fieldtype(ModelState, f)
        try
            if T === Vector{Dict{String,Any}}
                setfield!(s, f, [Dict{String,Any}(string(kk) => vv for (kk, vv) in e) for e in v])
            elseif T === Vector{CovariateEffect}
                setfield!(s, f, [CovariateEffect(
                    covariate=_str(get(e, :covariate, "")), parameter=_str(get(e, :parameter, "")),
                    beta=_f64(get(e, :beta, nothing)), rse_pct=_f64(get(e, :rse_pct, nothing)),
                    shape=_str(get(e, :shape, "linear"), "linear"),
                    delta_bic=_f64(get(e, :delta_bic, nothing)),
                    source=_str(get(e, :source, "blind_screen"), "blind_screen"),
                    prior_supported=Bool(get(e, :prior_supported, false)),
                    permutation_p=_f64(get(e, :permutation_p, nothing)),
                    center=_f64(get(e, :center, nothing)), scale=_f64(get(e, :scale, nothing)),
                    reference=_f64(get(e, :reference, nothing))) for e in v])
            elseif T === Vector{StageDecision}
                setfield!(s, f, [StageDecision(
                    stage=_str(get(e, :stage, "")), decision=_str(get(e, :decision, "")),
                    basis=_str(get(e, :basis, "")), model_digest=_str(get(e, :model_digest, "")),
                    cle_specification=_str(get(e, :cle_specification, "")),
                    delta_bic=_f64(get(e, :delta_bic, nothing)),
                    details=Dict{String,Any}(string(kk) => vv for (kk, vv) in get(e, :details, Dict()))) for e in v])
            elseif T === Vector{Vector{Float64}}
                # ⚠️ AVANT la branche `Vector{Float64}`, qui l'attraperait et lèverait sur les
                # sous-vecteurs. Une ligne non finie n'est PAS rabattue sur NaN : un mode qui
                # n'existe pas doit faire REFUSER le départ chaud, pas le fausser silencieusement.
                setfield!(s, f, Vector{Float64}[Float64[Float64(y) for y in r] for r in v])
            elseif T === Vector{Float64}
                setfield!(s, f, Float64[x === nothing ? NaN : Float64(x) for x in v])
            elseif T === Vector{Bool}
                setfield!(s, f, Bool[Bool(x) for x in v])
            elseif T === Vector{String}
                setfield!(s, f, String[String(x) for x in v])
            elseif T === Float64
                setfield!(s, f, _f64(v))
            elseif T === Dict{String,Float64}
                setfield!(s, f, Dict{String,Float64}(string(kk) => Float64(vv) for (kk, vv) in v if vv !== nothing))
            elseif T === Dict{String,String}
                setfield!(s, f, Dict{String,String}(string(kk) => String(vv) for (kk, vv) in v if vv !== nothing))
            elseif T === Dict{String,Any}
                # Un JSON3.Array ne se redimensionne pas : relu tel quel, un `push!(get!(s.verification, …))`
                # lève à la reprise. Mesuré le 2026-11-07, apod_drug_07 après une panne de nœud.
                setfield!(s, f, Dict{String,Any}(string(kk) => (vv isa JSON3.Array ? collect(Any, vv) : vv)
                                                 for (kk, vv) in v))
            elseif T === Bool
                setfield!(s, f, Bool(v))
            elseif T === Int
                setfield!(s, f, Int(v))
            elseif T === String
                setfield!(s, f, String(v))
            end
        catch err
            @warn "état : champ ignoré à la relecture" champ=k err=err
        end
    end
    # ── LA CHAÎNE DE TRANSIT N'EST ÉCRITE QUE PAR M0, À LA CONSTRUCTION ──────────────────────
    # Un état qui entre dans le pipeline par COPIE — ce que font les sbatch qui repartent d'un
    # point (`cp .../model_state.json "$OUT"` puis `--stage M3`) — ne passe JAMAIS par ce
    # constructeur, donc il garde `n_transit = 0` et une source vide, et tous les étages suivants
    # héritent du trou EN SILENCE. Mesuré DEUX FOIS le 2026-10-14 : `ferx_reest_g1_noearly` et
    # `ferx_reest_g3` portent tous deux 0, et il a fallu une archéologie de journal
    # (« valeur courante : 4 », garde M0/CMT) pour retrouver la chaîne de chacun — sur une
    # structure `2cmt_transit_Ffix`, où elle façonne le modèle.
    #
    # ON AVERTIT, ON NE TAMPONNE PAS. La raison est écrite dans le champ lui-même : relire
    # l'environnement ICI étiquetterait le modèle avec un réglage qui n'est pas forcément celui
    # qui l'a produit. Un avertissement laisse l'appelant déclarer la bonne valeur ; un tampon
    # silencieux fabriquerait une provenance.
    if occursin("transit", s.structure) && s.n_transit == 0 && isempty(s.n_transit_source)
        _env = get(ENV, "PKDT_B_N_TRANSIT", "")
        @warn("état relu : la structure « $(s.structure) » PORTE une chaîne de transit et l'état " *
              "ne la DÉCLARE PAS (n_transit = 0, source vide). Cet état n'a pas été construit par " *
              "M0 — probablement copié depuis un run antérieur au champ. La chaîne façonne le " *
              "modèle : la déclarer avec PKDT_B_N_TRANSIT, et NE PAS supposer le défaut.",
              etat=path, structure=s.structure,
              PKDT_B_N_TRANSIT_dans_cet_environnement=isempty(_env) ? "NON POSÉE" : _env)
    end
    return s
end
