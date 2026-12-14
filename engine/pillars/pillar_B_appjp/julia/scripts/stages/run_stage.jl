#!/usr/bin/env julia
# ─────────────────────────────────────────────────────────────────────────────
# run_stage.jl — invoque UNE étape du Pilier B, seule.
#
# C'est le point d'entrée qui rend la boucle possible : chaque étape lit l'état laissé par la
# précédente dans `--outdir/model_state.json`, travaille, et réécrit l'état. On peut donc rejouer une
# étape isolée, la relancer après correction, ou la déclencher en retour depuis M7/M9 — ce que la
# passe unique de `pipeline.jl::main2` interdit par construction.
#
#   # première étape : elle a besoin des données
#   julia --project=. scripts/stages/run_stage.jl --stage M0 --dataset data/theo.csv --outdir OUT
#
#   # les suivantes relisent l'état
#   julia --project=. scripts/stages/run_stage.jl --stage M1 --outdir OUT
#   julia --project=. scripts/stages/run_stage.jl --stage M2 --outdir OUT --budget 6
#
#   # voir ce qui est deja fait
#   julia --project=. scripts/stages/run_stage.jl --status --outdir OUT
#
#   # rejouer SEULEMENT l'étape qui a échoué : elle repart du point de reprise d'avant elle,
#   # donc sans repayer les fits SAEM des étapes précédentes
#   julia --project=. scripts/stages/run_stage.jl --stage M5 --outdir OUT
#
#   # repartir d'un point de reprise précis
#   julia --project=. scripts/stages/run_stage.jl --stage M5 --outdir OUT --from M2
#
#   # rejouer une étape après avoir changé quelque chose : même commande, l'état est relu
#   julia --project=. scripts/stages/run_stage.jl --stage M4 --outdir OUT
#
# Options communes : --engine legacy|saemude · --python <exe> · --n_burnin --n_conv --seed
#                    --dv_units / --profile (l'unité des concentrations ; le facteur en DÉCOULE)
#                    --dv_scale (toléré sans unité déclarée, refusé s'il la contredit)
#                    --budget (M2 : nombre de candidats ajustés, 0 = tous)
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

const SRC = normpath(joinpath(@__DIR__, "..", "..", "src"))
include(joinpath(SRC, "pillar_b.jl"))

"""Le composé déclaré, pour lire les priors PAR COMPOSÉ. Même règle que `run_all.jl` : le profil
est l'autorité forte, `--compound` un mandat d'opérateur, rien du tout un criblage aveugle assumé."""
# LES DRAPEAUX QUE CE SCRIPT LIT. Tout autre est REFUSÉ, pas ignoré.
#
# ⚠️ CETTE GARDE MANQUAIT, ET ELLE A COÛTÉ UNE MESURE LE JOUR MÊME OÙ JE L'AI CONSTATÉE.
# `run_all.jl` refuse un argument inconnu depuis toujours (« un réglage qui tombe dans le vide
# produit un résultat que rien n'explique ») ; `run_stage.jl` — le chemin que la chaîne exécute —
# ne le faisait pas. Le 2026-10-04 j'ai lancé une évaluation au point d'un moteur tiers avec
# `--stage M3 --init "KTR=…,CL=…,OM2_…,SIGMA_…"`, et **M3 ne lisait pas `--init`** : seul M0 le
# lisait. Le job a donc évalué un point HYBRIDE — les β du point visé, les θ/ω²/σ du point de
# reprise de M0 — et son chiffre ne disait rien de la question posée. Il a été annulé. Le couloir O
# l'a trouvé en demandant « le journal imprime-t-il les douze valeurs effectivement posées ? ».
#
# C'est la quatrième occurrence de ce défaut de forme en deux semaines (priors de covariables,
# `source_dataset`, `concentration_units`, et celle-ci). Les trois premières ont été réparées une
# par une ; celle-ci se répare à la racine, et c'est cette liste.
"""Lit `--residual-error` UNE SEULE FOIS, pour les deux usages : l'appel à M0 et le bloc qui pose
l'imposition sur l'état. Un second analyseur de la même option est exactement comment les deux
points d'entrée du pilier ont divergé sur `concentration_units` (2026-10-04). Rend la forme en
minuscules, ou une chaîne vide."""
_forme_residuelle_declaree(a) =
    lowercase(strip(get(a, "residual-error", get(a, "residual_error", ""))))

const ARGS_CONNUS = Set([
    "backward",
    "beta-guard",
    "beta_guard",
    "budget",
    "compound",
    "compute-se", "evaluate-only", "evaluate_only",
    "compute_se",
    # La recherche de LONGUEUR de chaîne de transit (ALLUMÉE par défaut depuis le 18/10 ;
    # `--chaine-recherche false` l'éteint) et son budget d'ajustements.
    "chaine-recherche", "chaine_recherche", "chaine-max-fits", "chaine_max_fits",
    "corr-threshold",
    "corr_threshold",
    "dbic-in", "dbic_in", "dbic-out", "dbic_out",
    # L'unité de dose DÉCLARÉE : `mg` (défaut) ou `mg/kg`. Elle change la bande du volume implicite
    # de M0 et l'unité de V et CL que M10 publie ; aucune donnée n'est convertie.
    "dose-unit", "dose_unit",
    "selection",
    # La voie d'administration DÉCLARÉE : oral, iv_bolus, iv_perfusion (lue par M1 ; voie_administration.jl).
    "voie",
    # M3 v2 (`--selection proposition`) : la colonne qui nomme le PATIENT quand un patient porte plusieurs
    # sujets (profils, occasions) — les plis, les tirages et l'agrégation de la proposition s'y alignent.
    "patient",
    "cov-init",
    "cov_init",
    "cov_priors",
    "covariates",
    "dataset",
    "dataset-id",
    "dataset_id",
    "dv_scale",
    "dv_units",
    "engine",
    "fail-on-error",
    "fail-on-unverified",
    "fail_on_error",
    "fail_on_unverified",
    "from",
    "iiv",
    "iiv-shrinkage-threshold",
    "iiv_shrinkage_threshold",
    "init",
    "iov",
    "iov-imposed",
    "iov-init",
    "iov_imposed",
    "iov_init",
    "max-candidates",
    "max-iiv-drop-candidates",
    "max-iov-candidates",
    "max-loops",
    "max-select",
    "max_candidates",
    "max_iiv_drop_candidates",
    "max_iov_candidates",
    "max_loops",
    "max_select",
    "min-bic-gain",
    "min-iiv-bic-gain",
    "min-ipred-abs",
    "min-points",
    "min_bic_gain",
    "min_iiv_bic_gain",
    "min_ipred_abs",
    "min_points",
    "n-boot",
    "n_boot",
    "n_burnin",
    "n_conv",
    # ── TROIS RÉGLAGES QUI N'ÉTAIENT PAS ATTEIGNABLES DEPUIS LA LIGNE DE COMMANDE ───────
    # `n_se` : `n_em = max(1, n_conv + n_se)` avec `n_se = 100` en dur imposait ≥ 101
    #   itérations EM. Mon échelle « 1 et 5 itérations » du 2026-10-11 a donc tourné trois
    #   fois la MÊME expérience, et la réserve du couloir O sur le premier pas est restée
    #   non mesurée faute de pouvoir demander une itération.
    # `mh_per_iter` : le nombre de tirages MCMC par itération (`for _ in 1:mh_per_iter`,
    #   SaemUDE.jl:5893). Le test de l'application EM en exige beaucoup, pour que l'erreur
    #   Monte-Carlo soit négligeable devant le déplacement qu'on mesure.
    # `convergence-tol` : à 0, l'arrêt anticipé est DÉSACTIVÉ (le critère compare une dérive
    #   ≥ 0 à la tolérance). Il le faut parce que les trois conditions du critère portent sur
    #   des VARIATIONS ENTRE ITÉRATIONS : avec γ = 1/(it−K₁), la dérive passe sous le seuil
    #   par ARITHMÉTIQUE en quelques dizaines d'itérations, donc la règle mesure la
    #   décroissance de γ et non la convergence de la moyenne stochastique.
    "n_se",
    "mh-per-iter",
    "convergence-tol",
    "n_perturb",
    "outdir",
    "parameters",
    "profile",
    "python",
    "refine-iiv",
    "refine_iiv",
    "require-m9",
    "require-uncertainty",
    "require-vpc",
    "require_m9",
    "require_uncertainty",
    "require_vpc",
    "resume",
    "rse-beta-max",
    "rse_beta_max",
    "screen-compute-se",
    "screen_compute_se",
    "seed",
    "shapes",
    # `--residual-error additive|proportional|combined` : IMPOSE la forme au lieu de la laisser
    # choisir par M5. Mode VALIDATION contre une spécification publiée, comme `--covariates`.
    "residual-error", "residual_error",
    "stage",
    "status",
    "strict-xgboost",
    "strict_xgboost",
    "structure",
])

function parse_args(argv)
    a = Dict{String,String}()
    i = 1
    while i <= length(argv)
        k = argv[i]
        startswith(k, "--") || (i += 1; continue)
        key = k[3:end]
        if i + 1 <= length(argv) && !startswith(argv[i+1], "--")
            a[key] = argv[i+1]; i += 2
        else
            a[key] = "true"; i += 1
        end
    end
    return a
end

"""Recharge les sujets depuis le jeu enregistré dans l'état — les étapes ≥ M1 n'ont pas besoin qu'on
leur repasse `--dataset`."""
function load_from_state(st::ModelState)
    isfile(st.dataset) || error("jeu de données introuvable : $(st.dataset) (enregistré dans l'état)")
    df = CSV.read(st.dataset, DataFrame)
    subjects, kept_ids = load_subjects(df; dv_scale=st.dv_scale)
    return df, subjects, kept_ids
end

"""Le moteur, avec L'ÉTAT POUR AUTORITÉ (décision d'O, 2026-10-31).

POURQUOI CETTE FONCTION EXISTE. `engine_from_name(get(a, "engine", "legacy"))` mettait « legacy »
par défaut et ne lisait JAMAIS le champ `engine` de l'état — qui vaut « saemude » dans tous les
points de reprise de la campagne. Reprendre une chaîne étagée en oubliant `--engine` changeait
donc l'ESTIMATEUR au milieu de la chaîne, en silence.

Mesuré le 2026-10-31 en relançant M2 depuis les points d'`apod_drug_04` sans `--engine` : les six
structures ont été ajustées par le moteur legacy, AUCUNE ligne ne portait de RSE, l'admissibilité
était « illisible » pour les six, M2 a conclu « AUCUN candidat admissible sur 6 — repli ÉTIQUETÉ »
puis a levé dans `parameter_estimability`. Le symptôme n'était donc pas une erreur franche : il
ressemblait à un défaut du MODÈLE.

LES TROIS CAS :
  · ligne de commande MUETTE et l'état déclare un moteur → on prend celui de l'ÉTAT ;
  · ligne de commande EN DÉSACCORD avec l'état → REFUS, qui nomme les deux. Un estimateur qui
    change au milieu d'une chaîne n'est pas un réglage ;
  · PAS d'état (premier étage) → `saemude`, parce que toute la chaîne étagée tourne en saemude.
    Vérifié avant de changer ce défaut : les NEUF invocations réelles de ce script passent toutes
    `--engine` (les six sbatch, et quatre constructions de chemin dans des tests qui n'appellent
    rien), et aucun test n'épingle « legacy ».

Le champ est lu à PLAT dans le JSON, sans construire un `ModelState` : le moteur doit être connu
AVANT le chargement de l'état (ligne ~327), et un `load_state` ici serait une seconde lecture du
même objet.
"""
function _moteur_avec_etat_pour_autorite(a::AbstractDict, outdir::AbstractString)
    demande = get(a, "engine", "")
    statefile = joinpath(outdir, "model_state.json")
    declare = ""
    if isfile(statefile)
        try
            brut = JSON3.read(read(statefile, String))
            declare = haskey(brut, :engine) ? String(brut[:engine]) : ""
        catch err
            @warn "moteur : l'état est illisible, la ligne de commande décide" statefile err
        end
    end
    if isempty(demande)
        isempty(declare) && return engine_from_name("saemude")
        println("[moteur] pris dans l'ÉTAT : $declare (aucun --engine donné)")
        return engine_from_name(declare)
    end
    if !isempty(declare) && engine_name(engine_from_name(demande)) !=
                            engine_name(engine_from_name(declare))
        error("MOTEUR EN DÉSACCORD : la ligne de commande demande « $demande » et l'état " *
              "($statefile) déclare « $declare ». Un estimateur qui change au milieu d'une " *
              "chaîne n'est pas un réglage : relancez sans --engine pour suivre l'état, ou " *
              "repartez d'un répertoire neuf.")
    end
    return engine_from_name(demande)
end

function main()
    a = parse_args(ARGS)
    inconnus = sort([k for k in keys(a) if !(k in ARGS_CONNUS)])
    isempty(inconnus) || error(
        "run_stage.jl : argument(s) inconnu(s) : " * join(["--" * k for k in inconnus], ", ") *
        ". Connus : " * join(sort(collect(ARGS_CONNUS)), ", ") *
        ". REFUSÉ PLUTÔT QU'IGNORÉ : un réglage qui tombe dans le vide produit un résultat que " *
        "rien n'explique, et c'est arrivé quatre fois en deux semaines.")

    # ── `--iov` SEUL EST MORT ICI, ET SON REMÈDE A DEUX NOMS ────────────────────────────────────
    # Mesuré le 2026-10-27 : `"iov"` est dans ARGS_CONNUS et n'est lu dans aucune ligne qui
    # atteigne `a`. Son seul littéral ailleurs est une CLÉ DE SORTIE du manifeste (`"iov" => …`),
    # pas une lecture du drapeau. Et la recherche d'IOV de M4 part de `--max-iov-candidates`, dont
    # le DÉFAUT EST ZÉRO : un appelant qui passe `--iov` n'allume donc rien du tout, et obtient un
    # ajustement sans κ sous l'étiquette IOV. Refusé plutôt qu'ignoré, et le refus nomme les deux
    # chemins parce qu'ils ne font pas la même chose : l'un DÉCOUVRE, l'autre IMPOSE.
    haskey(a, "iov") && error(
        "--iov n'est lu par aucune étape de ce lanceur. Il y a DEUX réglages, et ils diffèrent : " *
        "`--max-iov-candidates N` fait DÉCOUVRIR à M4 les paramètres qui portent un κ (son défaut " *
        "est 0, c'est-à-dire aucune recherche) ; `--iov-imposed KTR,CL,V1` IMPOSE la " *
        "spécification, mode de validation contre un modèle publié. Refusé plutôt qu'ignoré : " *
        "jusqu'au 2026-10-27 ce drapeau était accepté sans effet, et un ajustement sans κ " *
        "repartait sous l'étiquette IOV.")

    stage = uppercase(get(a, "stage", ""))
    outdir = get(a, "outdir", "")
    isempty(outdir) && error("--outdir requis")

    # ── ÉTAT DES POINTS DE REPRISE ────────────────────────────────────────────
    #   --status         affiche ce qui est déjà fait, et ne fait rien d'autre
    #   --from <étape>   repart du point de reprise de cette étape (au lieu de l'état courant)
    # Sans `--from`, rejouer une étape repart du point de reprise de l'étape PRÉCÉDENTE, pas de
    # l'état courant : rejouer M5 après un M5 raté doit repartir d'avant M5, sinon on empile une
    # deuxième décision d'erreur résiduelle sur la première.
    if haskey(a, "status")
        faits = available_checkpoints(outdir)
        println("Points de reprise dans $outdir :")
        for st in STAGE_ORDER
            marque = st in faits ? "✓" : "·"
            println("  $marque $st")
        end
        println(isempty(faits) ? "\n  (aucun — commencer par --stage M0)" :
                "\n  Reprise possible à partir de : $(last(faits))")
        return 0
    end

    isempty(stage) && error("--stage requis (M0 … M10), ou --status pour voir l'avancement")
    python_exe = get(a, "python", joinpath(PB_ROOT, "..", "..", ".venv", "bin", "python"))
    isfile(python_exe) || (python_exe = "python")

    opts = default_saem_options(n_burnin=parse(Int, get(a, "n_burnin", "60")),
                                n_conv=parse(Int, get(a, "n_conv", "100")),
                                # Les défauts sont ceux de `default_saem_options` : on ne les
                                # recopie pas ici, on ne les remplace que si l'appelant le demande.
                                n_se=parse(Int, get(a, "n_se", string(default_saem_options().n_se))),
                                mh_per_iter=parse(Int, get(a, "mh-per-iter",
                                                  string(default_saem_options().mh_per_iter))),
                                convergence_tol=parse(Float64, get(a, "convergence-tol", "-1.0")),
                                seed=parse(Int, get(a, "seed", "2026")))
    engine = _moteur_avec_etat_pour_autorite(a, outdir)
    statefile = joinpath(outdir, "model_state.json")

    # `--resume` : une étape dont le point de reprise existe n'est PAS rejouée.
    #
    # Les deux partitions CPU du cluster sont en `PreemptMode=REQUEUE`, et le 2026-10-01 trois bras
    # de la réplique Woillard ont été tués en pleine phase M0 (jobs 1242529, 1242550). Avec
    # `--requeue`, SLURM resoumet — et sans ce drapeau l'étage rejouait l'ajustement depuis zéro.
    # `run_all.jl` savait reprendre depuis toujours ; l'étage seul, non, et son absence de validation
    # d'arguments faisait qu'un `--resume` passé par un sbatch tombait DANS LE VIDE en silence.
    if haskey(a, "resume") && stage in available_checkpoints(outdir)
        st0 = load_checkpoint(outdir, stage)
        println("[$stage] ⏩ repris du point de reprise (--resume) — rien n'est rejoué")
        println("[$stage] structure=$(st0.structure) · BIC=$(round(st0.bic, digits=2))")
        return 0
    end

    if stage == "M0"
        dataset = get(a, "dataset", "")
        isempty(dataset) && error("--dataset requis pour M0")
        # `--iiv` est REFUSÉ ici plutôt qu'ignoré. M0 ajuste le modèle de base — la référence que la
        # politique doit battre — avant qu'aucune structure ne soit choisie : il n'y a pas de
        # structure contre laquelle contrôler les noms du masque, et un drapeau accepté puis
        # silencieusement sans effet est pire qu'un refus (un refus sur un chemin est un silence sur
        # son frère : c'est le défaut du sortant, payé le 31/10).
        isempty(strip(get(a, "iiv", ""))) ||
            error("--iiv n'a pas de sens sur M0 : l'étage ajuste le modèle de BASE avant tout choix " *
                  "de structure, donc rien ne contrôle les noms du masque. Le masque s'impose à " *
                  "partir de M2 (`--stage M2 --structure … --iiv …`).")
        # Le facteur se DÉDUIT de l'unité déclarée, comme dans `run_all.jl` : deux points d'entrée
        # qui ne s'accordent pas sur l'origine d'un facteur d'échelle, c'est le défaut de pccp avec
        # une chance sur deux de ne pas être vu.
        unites, unites_source = unites_declarees(a)
        dv, dv_source = dv_scale_declare(a, unites, unites_source)
        println("[unités] DV ×$(dv) → mg/L  (unité : $(isempty(unites) ? "non déclarée" : unites), " *
                "source du facteur : $dv_source)")
        df = CSV.read(dataset, DataFrame)
        subjects, _ = load_subjects(df; dv_scale=dv)
        _du, _dus = unite_dose_declaree(a)
        st = run_m0(subjects, dataset, outdir; opts=opts, engine=engine, dv_scale=dv, df=df,
                    # ⚠️ LU DANS `a`, PAS DANS `iov_imp` : celui-ci n'est calculé qu'au bloc M4,
                    # bien APRÈS cet appel. `--iov` est refusé par ce lanceur (voir plus haut), donc
                    # seuls `--iov-imposed` et `--max-iov-candidates` peuvent rendre l'IOV active.
                    # La garde des occasions de M0 en a besoin : sans IOV rien ne découpe les
                    # occasions superposées (L25, 2026-10-31).
                    iov_active=(!isempty(strip(get(a, "iov-imposed",
                                                   get(a, "iov_imposed", "")))) ||
                                parse(Int, get(a, "max-iov-candidates",
                                               get(a, "max_iov_candidates", "0"))) > 0),
                    structure=get(a, "structure", ""),
                    # ⚠️ MÊME CLASSE DE DÉFAUT QUE `concentration_units` LE 2026-10-04 : une
                    # capacité de `src` dont LE SITE D'APPEL ne passe pas l'argument est une
                    # capacité absente. Les deux lanceurs la passent, et le témoin le vérifie.
                    dose_units=_du, dose_units_source=_dus,
                    dv_zero_ecartees=compter_dv_zero(df; dv_scale=dv),
                    # ⚠️ LA FORME IMPOSÉE DOIT ARRIVER ICI, pas seulement au bloc `--residual-error`
                    # d'en dessous : celui-ci est exécuté APRÈS cet appel, donc M0 ajustait sous le
                    # défaut du moteur pendant que l'état annonçait la forme demandée. Le commentaire
                    # « posé avant toute étape » était vrai pour M1…M10 et FAUX pour M0.
                    residual_error=_forme_residuelle_declaree(a),
                    # `--n_perturb 0` = un seul départ, celui qu'on a DÉCLARÉ. Le défaut 2, combiné
                    # à `PKDT_B_N_GRAINES` (défaut 3), fait jusqu'à NEUF ajustements par M0 : c'est
                    # la robustesse normale du pilier (invariant §5.7, ne pas conclure d'un run
                    # unique), mais pour RÉPLIQUER une spécification depuis un init déclaré, rendre
                    # « le meilleur de neuf départs autour de l'init » n'est pas apparié avec le
                    # SAEM unique d'un autre moteur — et le portillon du cap §10.2 demande apparié.
                    n_perturb=parse(Int, get(a, "n_perturb", "2")),
                    init_overrides=parse_theta_init(get(a, "init", "")))
        println("[M0] $(st.structure) · qualité=$(st.data_quality) · BIC=$(round(st.bic, digits=2)) · convergé=$(st.converged)")
        return 0
    end

    # Choix de l'état de départ, dans cet ordre de priorité :
    #   1. --from <étape>          : le point de reprise demandé explicitement
    #   2. le point de reprise de l'étape PRÉCÉDENTE, s'il existe
    #   3. l'état courant (model_state.json), en dernier recours
    from = uppercase(get(a, "from", ""))
    st = if !isempty(from)
        println("[reprise] depuis le point de reprise $from")
        load_checkpoint(outdir, from)
    else
        prev, prev_stage = try state_before(outdir, stage) catch; (nothing, "") end
        if prev !== nothing
            println("[reprise] depuis le point de reprise $prev_stage (état d'avant $stage)")
            prev
        else
            isfile(statefile) || error("état introuvable : $statefile — lancer d'abord --stage M0")
            println("[reprise] aucun point de reprise antérieur — état courant")
            load_state(statefile)
        end
    end
    st.outdir = outdir     # l'outdir peut avoir été déplacé depuis l'écriture du point de reprise

    # ── `--iiv CL,V1` : LE MASQUE D'IIV EST IMPOSÉ, PAS DÉCOUVERT ─────────────────────────────────
    # Mode de VALIDATION contre un modèle publié, comme `--covariates` pour M3 et `--iov-imposed`
    # pour M4. Les noms sont ceux des paramètres qui portent un η dans la PUBLICATION ; M2 les
    # projette sur chaque candidat et n'élague rien (`fit_with_iiv_ladder`, `iiv_impose`), et M4
    # désarme sa recherche d'IIV.
    #
    # DEUX REFUS, parce qu'un masque mal nommé ne se rabat pas :
    #  1. `--iiv` sans structure imposée. Sans structure déclarée, rien ne contrôle les NOMS : une
    #     faute de frappe deviendrait silencieusement un masque plus court, donc un autre modèle.
    #     Les douze bras de réplication imposent tous leur structure ; les deux qui ne l'imposent
    #     pas sont les deux 3-cmt hors treillis (mesuré le 01/11 sur la table des références).
    #  2. un nom que la structure imposée n'a pas (`verifier_masque_iiv`), qui nomme ses paramètres.
    #
    # L'information passe par l'ÉTAT, pas par un mot-clé : `run_stage.jl` exécute chaque étage dans
    # un PROCESSUS séparé, donc seul l'état — sérialisé dans le point de reprise — traverse.
    iiv_imposee = let t = get(a, "iiv", "")
        isempty(strip(t)) ? String[] : [String(strip(x)) for x in split(t, ",") if !isempty(strip(x))]
    end
    if !isempty(iiv_imposee)
        isempty(st.structure) &&
            error("--iiv $(join(iiv_imposee, ",")) exige une structure imposée : sans elle, aucun " *
                  "contrôle ne porte sur les NOMS, et une faute de frappe deviendrait un masque " *
                  "plus court — donc un autre modèle — sans rien dire.")
        verifier_masque_iiv(iiv_imposee, st.structure)   # lève sur un nom inconnu
        _deja = get(st.verification, "iiv_imposee", nothing)
        (_deja === nothing || Vector{String}(_deja) == iiv_imposee) ||
            error("--iiv $(join(iiv_imposee, ",")) contredit le masque déjà porté par l'état " *
                  "($(join(Vector{String}(_deja), ","))) : un modèle ajusté sous un masque ne se " *
                  "poursuit pas sous un autre.")
        st.verification["iiv_imposee"] = copy(iiv_imposee)
        println("[IIV] masque IMPOSÉ sur $(join(iiv_imposee, ", ")) pour « $st.structure » — " *
                "l'échelle de repli ne descend pas, et M4 ne cherche pas d'IIV")
    end


    # ── `--residual-error` : LA FORME EST IMPOSÉE, ET L'ÉTAT LE DIT ───────────────────────────────
    # Posé ICI, avant toute étape, parce que M2 et M6 ajustent AVANT que M5 ne choisisse : une forme
    # imposée qui n'arriverait qu'à M5 laisserait M2 cribler ses seize structures avec « combined »
    # et comparer leurs BIC sous une erreur qui n'est pas celle du modèle final.
    #
    # ⚠️ ON REFUSE UNE VALEUR INCONNUE AU LIEU DE LA PRENDRE POUR UN DÉFAUT. Une faute de frappe
    # (`--residual-error proportionel`) tomberait sinon silencieusement sur « combined », et la
    # campagne entière mesurerait autre chose que ce que l'opérateur croit avoir demandé.
    let re = _forme_residuelle_declaree(a)
        if !isempty(re)
            r = re
            r in ("additive", "proportional", "combined") || error(
                "--residual-error : « $re » n'est pas une forme connue. Les trois sont " *
                "`additive`, `proportional`, `combined`. Refusé plutôt que replié sur le défaut : " *
                "une faute de frappe ferait tourner la campagne sous une autre erreur que celle " *
                "demandée.")
            st.residual_error = r
            st.residual_error_origin = "imposed"
            println("[CLI] erreur résiduelle IMPOSÉE : $r — mode VALIDATION contre une " *
                    "spécification, pas un criblage. M5 ne la re-choisira pas.")
        end
    end

    # Rejouer une étape PÉRIME tout ce qui la suit : un M9 déjà passé ne qualifie plus le modèle
    # qu'on est en train de reconstruire.
    efface = invalidate_from!(outdir, stage)
    isempty(efface) ||
        println("[reprise] points de reprise invalidés en aval : $(join(efface, ", "))")

    df, subjects, kept_ids = load_from_state(st)

    # Julia bloque stdout quand la sortie n'est pas un terminal, et un étage qui calcule des HEURES
    # sans rien vider laisse un journal vide : c'est le mécanisme de 4b7e1ea, et la 5e fois qu'il
    # coûte une mesure. Ici on vide AVANT d'entrer dans l'étage pour que son contexte soit sur le
    # disque, et chaque étage long vide après ses propres `println`. Un videur PÉRIODIQUE ne
    # marcherait pas : l'ordonnancement de Julia est coopératif et les boucles d'EDO ne rendent
    # jamais la main.
    flush(stdout); flush(stderr)

    if stage == "M1"
        st = run_m1(st, subjects; python_exe=python_exe, df=df, voie=get(a, "voie", ""))
        println("[M1] $(length(st.proposer_ranking)) candidats disponibles · tête = " *
                (isempty(st.proposer_ranking) ? "—" : first(st.proposer_ranking)))
    elseif stage == "M2"
        # ── LES DRAPEAUX DE LA RECHERCHE DE LONGUEUR PASSENT PAR L'ENVIRONNEMENT ────────────
        # M2 lit `PKDT_B_CHAINE_RECHERCHE` / `PKDT_B_CHAINE_MAX_FITS` au moment de DÉCIDER (et les
        # consigne dans l'état, ce qui est l'inverse de la faute `n_transit` : lire l'environnement
        # à l'EXPORT étiquette le run avec un réglage qui n'est pas celui qui l'a produit). Un
        # sbatch peut donc exporter la variable, et une ligne de commande passer le drapeau — sans
        # que deux défauts existent, puisqu'il n'y en a qu'un, dans `_chaine_recherche_active`.
        let cr = lowercase(strip(get(a, "chaine-recherche", get(a, "chaine_recherche", ""))))
            isempty(cr) || (ENV["PKDT_B_CHAINE_RECHERCHE"] = cr in ("1", "true", "oui", "yes") ? "1" : "0")
        end
        let cmf = strip(get(a, "chaine-max-fits", get(a, "chaine_max_fits", "")))
            isempty(cmf) || (ENV["PKDT_B_CHAINE_MAX_FITS"] = String(cmf))
        end
        st = run_m2(st, subjects; opts=opts, engine=engine, python_exe=python_exe,
                    # -1 = NON DÉCLARÉ, et M2 refuse. Le défaut était 0, que M2 lit comme le
                    # balayage EXHAUSTIF : un appelant muet obtenait le mode le plus cher.
                    budget=parse(Int, get(a, "budget", "-1")))
        println("[M2] structure=$(st.structure) · parallèle=$(st.structure_parallel) · " *
                "base=$(st.structure_basis) · estimabilité=$(st.estimability)")
    elseif stage == "M3"
        st = run_m3(st, subjects, df, kept_ids; opts=opts, engine=engine,
                    max_candidates=parse(Int, get(a, "max-candidates", "12")),
                    # LIGNE 11 DU GEL : 6, et c'est un PLAFOND DE BUDGET, pas un choix de
                    # modèle. ⚠️ CE LANCEUR PASSE SON PROPRE DÉFAUT, donc changer celui de `run_m3`
                    # ne l'atteint PAS — c'est la classe de défaut que ce fichier a déjà payée
                    # quatre fois, et O l'a nommée avant que je touche au code.
                    # LA CONSTANTE, pas un littéral : c'est elle que `run_m7` lit aussi, et un
                    # « 6 » écrit ici se désynchroniserait d'elle sans que rien ne le dise.
                    max_select=parse(Int, get(a, "max-select",
                                              string(M3_MAX_SELECT_PAR_DEFAUT))),
                    # ── LE MODE DE SÉLECTION ET SES DEUX SEUILS ──────────────────────────────
                    # `--selection conditional` : avant/arrière dans le modèle JOINT (§5 du
                    # protocole), et c'est le DÉFAUT GELÉ depuis le 2026-10-26 (décision du
                    # propriétaire du 13/10, restée inerte treize jours parce que le défaut du code
                    # était `atomic`). `--selection atomic` reste disponible pour rejouer une
                    # mesure ancienne, et l'état le dit.
                    # LIGNE 30 : le défaut est lu au point unique, jamais recopié (`proposition`).
                    selection=get(a, "selection", M3_SELECTION_PAR_DEFAUT),
                    colonne_patient=get(a, "patient", ""),
                    dbic_threshold=parse(Float64, get(a, "dbic-in",
                                                      get(a, "dbic_in", "2.0"))),
                    dbic_out=parse(Float64, get(a, "dbic-out", get(a, "dbic_out", "1.0"))),
                    # ⚠️ `corr_threshold` N'ÉTAIT PAS PASSÉ ICI : M3 prenait toujours son défaut de
                    # 0,15, et le bras C ne pouvait donc PAS désactiver le pré-écran η comme le §5
                    # l'exige (sinon H1 remesure le filtre au lieu du BIC).
                    corr_threshold=parse(Float64, get(a, "corr-threshold",
                                                      get(a, "corr_threshold", "0.15"))),
                    compound=first(compose_du_profil(a)),
                    cov_priors=get(a, "cov_priors", ""),
                    covariables_imposees=get(a, "covariates", ""),
                    # `--cov-init "HT_on_CL=-1.425,CYP_on_CL=0.7784"` : les β PARTENT de là au lieu
                    # de zéro. Un DÉPART, pas une contrainte — le pas M les estime ensuite. Sert à
                    # éprouver l'optimiseur depuis plusieurs départs (cf. `parse_beta_init`).
                    cov_init=parse_beta_init(get(a, "cov-init", get(a, "cov_init", ""))),
                    # `--init` était lu PAR M0 SEUL : passé à M3, il tombait dans le vide, et une
                    # évaluation « au point d'un moteur tiers » évaluait en fait un point HYBRIDE
                    # (ses β, nos θ/ω²/σ du point de reprise). Mesure annulée le 2026-10-04.
                    init_overrides=parse_theta_init(get(a, "init", "")),
                    # ⚠️ CINQUIÈME OCCURRENCE DU MÊME DÉFAUT, ET ELLE A COÛTÉ CINQ HEURES DE CALCUL.
                    # `compute_se` est dans `ARGS_CONNUS` — donc `--compute-se false` est ACCEPTÉ
                    # par la garde — mais la branche M3 ne le LISAIT PAS : seules M4 et M9 le
                    # faisaient. Le job 1246500_0, une évaluation à ZÉRO itération au point d'un
                    # moteur tiers, a donc calculé la FIM sur 186 profils pendant cinq heures alors
                    # que son sbatch demandait de ne pas la calculer. C'est EXACTEMENT la limite que
                    # le registre nomme depuis la veille : la garde vérifie que le NOM est connu du
                    # LANCEUR, pas qu'il est lu par L'ÉTAGE demandé. Le couloir O l'a vu avant moi.
                    compute_se=lowercase(get(a, "compute-se", get(a, "compute_se", "true"))) in
                               ("1", "true", "yes", "y"),
                    screen_compute_se=lowercase(get(a, "screen-compute-se",
                                                    get(a, "screen_compute_se", "false"))) in
                                      ("1", "true", "yes", "y"),
                    # `--evaluate-only` : ZÉRO itération, pas de FIM, pas de VPC — l'objectif AU
                    # POINT DÉCLARÉ. Impossible par réglage (`n_em = max(1, n_conv + n_se)` avec
                    # `n_se = 100` non réglable), donc c'est un mode et non un budget.
                    evaluate_only=lowercase(get(a, "evaluate-only",
                                                get(a, "evaluate_only", "false"))) in
                                  ("1", "true", "yes", "y"))
        println("[M3] covariables retenues=$(length(st.covariates)) · BIC=$(round(st.bic, digits=2))")
    elseif stage == "M4"
        max_iov = parse(Int, get(a, "max-iov-candidates", get(a, "max_iov_candidates", "0")))
        min_gain = parse(Float64, get(a, "min-bic-gain", get(a, "min_bic_gain", "2.0")))
        refine_iiv = lowercase(get(a, "refine-iiv", get(a, "refine_iiv", "true"))) in
                     ("1", "true", "yes", "y")
        iiv_shrink = parse(Float64, get(a, "iiv-shrinkage-threshold",
                                        get(a, "iiv_shrinkage_threshold", "0.50")))
        min_iiv_gain = parse(Float64, get(a, "min-iiv-bic-gain",
                                          get(a, "min_iiv_bic_gain", "2.0")))
        max_iiv = parse(Int, get(a, "max-iiv-drop-candidates",
                                 get(a, "max_iiv_drop_candidates", "0")))
        compute_se = lowercase(get(a, "compute-se", get(a, "compute_se", "true"))) in ("1", "true", "yes", "y")
        params = get(a, "parameters", "")
        plist = isempty(params) ? String[] : [strip(x) for x in split(params, ",") if !isempty(strip(x))]
        # `--iov-imposed KTR,CL,V1` : la spécification d'IOV est DICTÉE, pas découverte — mode de
        # validation contre un modèle publié, comme `--covariates` pour M3. `--iov-init` déclare les
        # variances de départ (`IOV2_<PARAM>=…`), que seul le chemin IOV du noyau lit.
        iov_imp = let t = get(a, "iov-imposed", get(a, "iov_imposed", ""))
            isempty(strip(t)) ? String[] : [String(strip(x)) for x in split(t, ",") if !isempty(strip(x))]
        end
        iov_ini = parse_theta_init(get(a, "iov-init", get(a, "iov_init", "")))
        st = run_m4(st, subjects, df, kept_ids; opts=opts, engine=engine,
                    iov_imposee=iov_imp, iov_init=iov_ini,
                    max_iov_candidates=max_iov, min_bic_gain=min_gain,
                    refine_iiv=refine_iiv,
                    iiv_shrinkage_threshold=iiv_shrink,
                    min_iiv_bic_gain=min_iiv_gain,
                    max_iiv_drop_candidates=max_iiv,
                    compute_se=compute_se, parameters=plist)
        println("[M4] IOV=$(st.iov) · IIV active=$(count(st.iiv_mask)) · BIC=$(round(st.bic, digits=2))")
    elseif stage == "M5"
        st = run_m5(st, subjects; opts=opts, engine=engine, df=df, kept_ids=kept_ids)
        println("[M5] erreur résiduelle = $(st.residual_error) · σ_add=$(round(st.sigma_add, sigdigits=3)) " *
                "σ_prop=$(round(st.sigma_prop, sigdigits=3)) · BIC=$(round(st.bic, digits=2))")
    elseif stage == "M6"
        shapes_arg = get(a, "shapes", "")
        shapes = isempty(shapes_arg) ? copy(M6_DEFAULT_SHAPES) :
                 String[String(strip(x)) for x in split(shapes_arg, ",") if !isempty(strip(x))]
        params = get(a, "parameters", "")
        plist = isempty(params) ? nothing :
                String[String(strip(x)) for x in split(params, ",") if !isempty(strip(x))]
        compute_se = lowercase(get(a, "compute-se", get(a, "compute_se", "true"))) in
                     ("1", "true", "yes", "y")
        screen_compute_se = lowercase(get(a, "screen-compute-se",
                                          get(a, "screen_compute_se", "false"))) in
                            ("1", "true", "yes", "y")
        backward = lowercase(get(a, "backward", "true")) in ("1", "true", "yes", "y")
        st = run_m6(st, subjects, df, kept_ids; opts=opts, engine=engine,
                    shapes=shapes,
                    parameters=plist,
                    corr_threshold=parse(Float64, get(a, "corr-threshold",
                                                       get(a, "corr_threshold", "0.10"))),
                    min_bic_gain=parse(Float64, get(a, "min-bic-gain",
                                                    get(a, "min_bic_gain", "2.0"))),
                    rse_beta_max=parse(Float64, get(a, "rse-beta-max",
                                                    get(a, "rse_beta_max", "75.0"))),
                    beta_guard=parse(Float64, get(a, "beta-guard",
                                                  get(a, "beta_guard", "4.75"))),
                    max_candidates=parse(Int, get(a, "max-candidates",
                                                  get(a, "max_candidates", "16"))),
                    max_select=parse(Int, get(a, "max-select",
                                              get(a, "max_select", "4"))),
                    backward=backward,
                    compute_se=compute_se,
                    screen_compute_se=screen_compute_se)
        println("[M6] formes covariables retenues=$(length(st.covariates)) · BIC=$(round(st.bic, digits=2))")
    elseif stage == "M7"
        compute_se = lowercase(get(a, "compute-se", get(a, "compute_se", "true"))) in ("1", "true", "yes", "y")
        # ⚠️ LE PLAFOND ET LE MODE SONT TRANSMIS AU REJEU, avec les MÊMES valeurs qu'au premier
        # passage. Sans cela, `--max-select` ne valait que pour le premier et le rejeu retombait
        # sur un défaut séparé (qui valait 1), et `--selection` ne valait que pour le premier
        # tandis que le rejeu prenait le défaut de `run_m3` — un MODE différent, donc un autre
        # algorithme, sans que rien ne le dise (O, 2026-10-31).
        st = run_m7(st, subjects, df, kept_ids; opts=opts, engine=engine,
                    max_loops=parse(Int, get(a, "max-loops", get(a, "max_loops", "3"))),
                    m3_max_select=parse(Int, get(a, "max-select",
                                                 string(M3_MAX_SELECT_PAR_DEFAUT))),
                    m3_selection=get(a, "selection", M3_SELECTION_PAR_DEFAUT),
                    compute_se=compute_se)
        stale = stale_stages(st, _m7_watched_stages(st))
        println("[M7] statut=" * (isempty(stale) ? "clean" : "stale=$(join(stale, ","))") *
                " · BIC=$(round(st.bic, digits=2))")
    elseif stage == "M8"
        compute_se = lowercase(get(a, "compute-se", get(a, "compute_se", "false"))) in
                     ("1", "true", "yes", "y")
        st = run_m8(st, subjects; opts=opts, engine=engine, df=df, kept_ids=kept_ids,
                    compute_se=compute_se,
                    min_points=parse(Int, get(a, "min-points", get(a, "min_points", "6"))),
                    min_ipred_abs=parse(Float64, get(a, "min-ipred-abs",
                                                     get(a, "min_ipred_abs", "1e-6"))))
        status = get(st.flux_correction, "status", "not_run")
        nonlinear = Bool(get(st.flux_correction, "nonlinear_detected", false))
        println("[M8] diagnostic flux=$(status) · nonlinéaire=$(nonlinear) · " *
                "artefact=$(joinpath(st.outdir, "M8_ude_flux.json"))")
    elseif stage == "M9"
        strict_xgb = lowercase(get(a, "strict-xgboost", get(a, "strict_xgboost", "true"))) in
                     ("1", "true", "yes", "y")
        require_uncertainty = lowercase(get(a, "require-uncertainty",
                                            get(a, "require_uncertainty", "true"))) in
                              ("1", "true", "yes", "y")
        require_vpc = lowercase(get(a, "require-vpc", get(a, "require_vpc", "false"))) in
                      ("1", "true", "yes", "y")
        fail_on_error = lowercase(get(a, "fail-on-error", get(a, "fail_on_error", "false"))) in
                        ("1", "true", "yes", "y")
        # `--n_boot 0` désactive la stabilité bootstrap (rééchantillonnage = n_boot refits par
        # modèle) ; sans elle le Pilier C ne peut pas élever le modèle parallèle.
        n_boot = parse(Int, get(a, "n_boot", get(a, "n-boot", "20")))
        st = run_m9(st; strict_xgboost=strict_xgb,
                    require_uncertainty=require_uncertainty,
                    require_vpc=require_vpc,
                    fail_on_error=fail_on_error,
                    subjects=subjects, opts=opts, engine=engine, n_boot=n_boot)
        println("[M9] vérification=$(st.verification["status"]) · " *
                "$(st.verification["n_fail"]) échec(s), " *
                "$(st.verification["n_warn"]) avertissement(s)")
        if !isempty(st.bootstrap_stability)
            for (role, d) in sort(collect(st.bootstrap_stability), by=first)
                println("[M9] bootstrap $role ($(d["model"])) : convergence=$(d["convergence_rate"]) " *
                        "sur $(d["n_boot"]) rééchantillons")
            end
        end
    elseif stage == "M10"
        # Tout l'assemblage est dans `src` (`options_m10_cli`), parce qu'un site d'appel qui
        # n'est pas testable est un site d'appel qui oublie un argument — trois fois déjà.
        o = options_m10_cli(a)
        st = run_m10(st; dataset_id=o.dataset_id,
                     compound=o.compound, compound_source=o.compound_source,
                     concentration_units=o.concentration_units,
                     concentration_units_source=o.concentration_units_source,
                     require_m9=o.require_m9,
                     fail_on_unverified=o.fail_on_unverified)
        println("[M10] manifeste B→C=$(joinpath(st.outdir, "PIPE_V2_B_MODEL_MANIFEST.json"))")
        println("[M10] composé=$(isempty(o.compound) ? "non déclaré" : o.compound) " *
                "($(o.compound_source)) · unité des concentrations=" *
                (isempty(o.concentration_units) ?
                 "NON DÉCLARÉE (le consommateur prendra la sienne en le sachant)" :
                 "$(o.concentration_units) ($(o.concentration_units_source))"))
        o.require_m9 || println("[M10] ⚠️ --require-m9 false : manifeste exporté SANS vérification " *
                                "M9 — `reference_ready=false` et l'avertissement de calibration " *
                                "sont dans le manifeste, c'est là que le consommateur doit lire.")
    else
        error("étape inconnue : $stage (attendu M0 … M10)")
    end

    isempty(st.warnings) || println("[!] " * join(st.warnings, "\n[!] "))
    flush(stdout); flush(stderr)
    return 0
end

main()
