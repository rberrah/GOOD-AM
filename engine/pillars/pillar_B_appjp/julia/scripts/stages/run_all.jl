#!/usr/bin/env julia
# ─────────────────────────────────────────────────────────────────────────────
# run_all.jl — ORCHESTRATEUR : enchaîne M0 → M10, **avec la boucle**.
#
# Le Pilier B n'est pas une ligne. Après M3–M6, le modèle n'est plus celui sur lequel M4 (IIV) et
# M5 (erreur résiduelle) ont statué : les covariables ont absorbé de la variance, donc certains η ne
# sont plus justifiés, et la structure des résidus a changé. Un pipeline en une seule passe — ce que
# fait `pipeline.jl::main2` aujourd'hui — fige des décisions prises sur un modèle périmé.
#
# Cet orchestrateur ne le devine pas : `stale_stages(state)` compare l'empreinte du modèle au moment
# où chaque décision a été prise à l'empreinte courante, et renvoie la liste des étapes à rejouer.
# La boucle s'arrête quand plus rien n'est périmé, ou au bout de `--max-loops` passes.
#
#   julia --project=. scripts/stages/run_all.jl --dataset data/theo.csv --outdir OUT [--max-loops 3]
#
# POINTS DE REPRISE — ne rejouer que l'étape qui pêche.
# Chaque étape qui s'achève écrit `<outdir>/checkpoints/<étape>.json`. Une étape qui lève n'écrit
# rien, donc le dernier point de reprise reste valide.
#   --resume        saute les étapes déjà franchies (après un échec, ne rejoue que ce qui manque)
#   --redo M5       force le rejeu à partir de M5 (invalide M5 et tout l'aval), quand on a corrigé
#                   le code d'une étape déjà passée
# Une étape seule : `scripts/stages/run_stage.jl --stage M5 --outdir OUT` (voir `--status`).
#
# ⚠️ Compute LOURD : à lancer via sbatch, jamais sur le nœud de login (cf. CLAUDE.md).
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

const SRC = normpath(joinpath(@__DIR__, "..", "..", "src"))
include(joinpath(SRC, "pillar_b.jl"))

function parse_args(argv)
    a = Dict{String,String}(); i = 1
    while i <= length(argv)
        k = argv[i]
        startswith(k, "--") || (i += 1; continue)
        key = replace(k[3:end], "-" => "_")
        if i + 1 <= length(argv) && !startswith(argv[i+1], "--")
            a[key] = argv[i+1]; i += 2
        else
            a[key] = "true"; i += 1
        end
    end
    a
end

"""Les étapes actuellement MIGRÉES vers le pipeline par étapes. Les autres tournent encore via
l'ancien chemin ; les annoncer comme faites serait mentir sur ce qui a réellement été décidé."""
const MIGRATED_LEGACY = ["M0", "M1", "M2", "M5"]
const MIGRATED_SAEMUDE = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10"]

"""Arguments que ce lanceur SAIT interpréter. Tout le reste est refusé.

Un argument silencieusement ignoré ne se voit pas dans un journal : il se voit six heures plus
tard, dans un résultat qui n'est pas celui qu'on croit avoir demandé. `--loop_budget` et
`--fit_budget_s` ont été passés pendant des exécutions entières sans être lus — la première
faisait ajuster les seize structures au lieu de cinq, la seconde retirait tout plafond de temps.
Les deux journaux annonçaient pourtant le réglage demandé, parce que c'est le sbatch qui
l'imprimait, pas le lanceur.
"""
# ⚠️ LES DEUX ORTHOGRAPHES, TIRET ET SOULIGNÉ. Trouvé le 2026-10-04 par
# `tests/test_pillar_b_run_stage_flags.py` : TREIZE `scripts/slurm/poc_pillar_b_*.sbatch` passent
# `--max-loops` (tiret), la ligne d'usage de CE FICHIER l'annonce ainsi (ligne 14), et le code ne
# lisait que `max_loops` (souligné). Avant la garde, le budget de boucle de ces treize campagnes
# tombait donc DANS LE VIDE et le défaut de 3 passes s'appliquait ; depuis la garde, le job
# échouerait au démarrage. Un fichier dont la documentation enseigne une orthographe que son code
# ne lit pas fabrique ce défaut à chaque nouvel appelant. Huit drapeaux étaient dans ce cas.
const ARGS_CONNUS = Set([
    "dataset", "outdir", "engine", "python", "seed", "dv_scale",
    "n_burnin", "n_conv", "max_loops", "budget", "loop_budget", "fit_budget_s", "stage_budget_s",
    "resume", "redo", "exhaustive", "iov",
    "profile", "compound", "dv_units",
    # Le plafond de termes et le MODE de sélection de M3, transmis aux DEUX passages (le premier
    # et le rejeu de M7). Ils étaient absents de cette liste, donc inacceptés : ce lanceur ne
    # pouvait pas les déclarer, et les deux passages prenaient chacun leur défaut (O, 31/10).
    "max-select", "max_select", "selection",
    # ⚠️ L'UNITÉ DE DOSE DÉCLARÉE, ET LES DEUX ORTHOGRAPHES. Je l'avais ajoutée à la liste de
    # `run_stage.jl` SEULEMENT : ce lanceur-ci a la SIENNE, et il a refusé `--dose-unit` au
    # démarrage (job 1701633) — refusé plutôt qu'ignoré, donc la garde a fait son travail, mais
    # c'est la quatrième fois que les DEUX points d'entrée du pilier divergent sur un réglage.
    # Mon témoin vérifiait que les deux lanceurs PASSENT la valeur à M0 ; il ne vérifiait pas
    # qu'ils l'ACCEPTENT. Il le fait désormais, sur les deux listes.
    "dose-unit", "dose_unit",
    # Les priors biologiques (lus PAR COMPOSÉ) et le mode RÉPLICATION à covariables imposées.
    "cov_priors", "covariates",
    # ⚠️ LE MODE RÉPLICATION COMPLET, ET LA CINQUIÈME DIVERGENCE ENTRE LES DEUX POINTS D'ENTRÉE.
    # `run_stage.jl` accepte `--structure` et `--residual-error` depuis longtemps ; CE lanceur-ci,
    # celui que la campagne et le test de bout en bout utilisent, ne les connaissait pas — donc
    # `--covariates` seul y était un demi-mode : les covariables de la référence étaient imposées
    # pendant que la STRUCTURE et l'ERREUR restaient découvertes. Un BIC de « réplication » obtenu
    # ainsi ne réplique pas le modèle publié, et le comparer au nôtre comparait deux choses dont
    # une seule était contrainte. Le commentaire sur `dose-unit` ci-dessus raconte le même défaut :
    # il se reproduit parce que chaque lanceur porte SA liste.
    "structure", "residual-error", "residual_error",
    # ⚠️ L'IOV IMPOSEE, SANS QUOI LE MODE REPLICATION NE PEUT PAS REPLIQUER UN MODELE A IOV.
    # Le saut de M4 en replication empeche la DECOUVERTE de l'IOV — c'est voulu — mais la
    # specification de Woillard PORTE une IOV sur trois parametres, et aucun autre etage ne
    # l'ajuste : sautee, elle serait simplement ABSENTE, et le BIC d'un modele sans kappa ne se
    # compare pas a celui d'un modele qui en a trois. `--iov-imposed KTR,CL,V1` fait donc tourner
    # M4 en mode IMPOSE, qui n'est pas de la decouverte.
    "iov-imposed", "iov_imposed", "iov-init", "iov_init",
    # `--iiv CL,V1` : le masque d'IIV IMPOSÉ. Déclaré ICI ET lu (ligne ~310, avant le premier
    # ajustement) — la garde `test_les_appelants_ne_passent_que_des_drapeaux_lus` a attrapé
    # l'oubli le 01/11 : je l'avais ajouté à la liste de `run_stage.jl` et pas à celle-ci, donc
    # ce lanceur aurait REFUSÉ le drapeau que le sbatch de campagne lui passe, et les douze bras
    # de réplication seraient morts à la soumission. Un refus sur un chemin est un silence sur
    # son frère : les deux lanceurs portent la même liste pour une raison.
    "iiv",
    # ⚠️ AJOUTÉ le 2026-10-28 : `max-iov-candidates` n'existait QUE dans `run_stage.jl`, alors que
    # `run_m4` l'accepte et que son défaut est ZÉRO — donc la DÉCOUVERTE d'IOV était inexprimable
    # depuis ce lanceur, et M4 y mourait sur « aucun candidat IOV ajustable ». Mesuré : les 48
    # tâches de la ligne de base L16 ont toutes échoué en ~40 s sur « argument inconnu ».
    "max-iov-candidates", "max_iov_candidates",
    # L'init déclarée : une comparaison de moteurs exige un init déclaré, pas l'heuristique de chacun.
    # `n_perturb` : 0 = un seul départ, celui qu'on a déclaré (portillon du cap §10.2).
    "init", "n_perturb",
    "cov-priors", "fit-budget-s", "loop-budget", "max-loops", "n-burnin", "n-conv", "n-perturb", "stage-budget-s",
    # La voie d'administration DÉCLARÉE : oral, iv_bolus, iv_perfusion (lue par M1 ; voie_administration.jl).
    "voie",
])

# `compose_du_profil` vit dans `src/base_utils.jl` depuis 2026-10-04 : `run_stage.jl` en
# portait une seconde version permissive, et deux résolveurs de composé valent zéro.

function main()
    a = parse_args(ARGS)
    inconnus = sort([k for k in keys(a) if !(k in ARGS_CONNUS)])
    isempty(inconnus) || error(
        "run_all.jl : argument(s) inconnu(s) : " * join(["--" * k for k in inconnus], ", ") *
        ". Connus : " * join(sort(collect(ARGS_CONNUS)), ", ") *
        ". Refusé plutôt qu'ignoré : un réglage qui tombe dans le vide produit un résultat " *
        "différent de celui qu'on croit avoir demandé, et le journal n'en dit rien.")
    dataset = get(a, "dataset", ""); outdir = get(a, "outdir", "")
    isempty(dataset) && error("--dataset requis")
    isempty(outdir) && error("--outdir requis")
    max_loops = parse(Int, get(a, "max-loops", get(a, "max_loops", "3")))
    # Le composé est résolu EN TÊTE : M3 en a besoin pour lire les priors du Pilier A par composé,
    # et M10 pour nommer le manifeste. Résolu dans le bloc M10 seulement, il laissait M3 sans clé.
    cmpd, cmpd_source = compose_du_profil(a)
    unites, unites_source = unites_declarees(a)
    # ── LE MODE RÉPLICATION : structure et erreur IMPOSÉES ──────────────────────────────────────
    # Vides = découverte, le mode normal. Non vides = on ajuste la spécification d'une référence
    # PUBLIÉE avec notre moteur et notre convention de BIC, pour pouvoir dire si notre modèle
    # découvert est le même, semblable, meilleur ou pire. C'est une VALIDATION contre une
    # spécification, jamais une découverte, et l'état le dit (`structure_basis`,
    # `residual_error_origin`, `covariate_model_origin`).
    structure_imposee = String(strip(get(a, "structure", "")))
    erreur_imposee = String(strip(get(a, "residual-error", get(a, "residual_error", ""))))
    covariables_imposees = String(strip(get(a, "covariates", "")))
    iov_imposee = let s = get(a, "iov-imposed", get(a, "iov_imposed", ""))
        isempty(strip(s)) ? String[] : [String(strip(x)) for x in split(s, ",") if !isempty(strip(x))]
    end
    iov_init_impose = parse_theta_init(get(a, "iov-init", get(a, "iov_init", "")))
    # ── LE MODE RÉPLICATION EST UN ÉTAT DU RUN, PAS UN DRAPEAU DE PLUS ──────────────────────────
    # Il est DÉRIVÉ de ce qui est imposé : dès qu'une pièce de la spécification est dictée, les
    # étages de DÉCOUVERTE n'ont plus rien à décider sur elle.
    # ⚠️ POURQUOI CE BLOC EXISTE : mesuré le 2026-10-27 sur le bras `repl_pccp_T4_iov_n3`, M6
    # cherchait des FORMES sur un modèle imposé et les a fait disparaître ; M4 y découvrait sa
    # propre structure d'IIV/IOV par-dessus celle de la référence. Un bras de réplication dont le
    # modèle a été modifié par un étage de découverte ne réplique plus rien, et son
    # `covariate_model_origin` sortait à `none` là où son jumeau disait `imposed_replication` —
    # c'est-à-dire qu'il se relisait comme une DÉCOUVERTE qui n'a rien trouvé.
    # ⚠️ LU UNE SEULE FOIS. Deux `parse(Int, get(a, ...))` separes finiraient par diverger, et
    # celui-ci decide desormais si M4 DECOUVRE sous structure imposee (amendement d'O, 29/10).
    max_iov_demande = parse(Int, get(a, "max-iov-candidates", get(a, "max_iov_candidates", "0")))
    replication = !isempty(structure_imposee) || !isempty(erreur_imposee) ||
                  !isempty(covariables_imposees) || !isempty(iov_imposee)
    replication && println("[réplication] spécification imposée — structure=" *
        (isempty(structure_imposee) ? "—" : structure_imposee) * " · covariables=" *
        (isempty(covariables_imposees) ? "—" : covariables_imposees) * " · erreur=" *
        (isempty(erreur_imposee) ? "—" : erreur_imposee) *
        " ; les étages de DÉCOUVERTE sont SAUTÉS et le disent")
    dv, dv_source = dv_scale_declare(a, unites, unites_source)
    println("[unités] DV ×$(dv) → mg/L  (unité : $(isempty(unites) ? "non déclarée" : unites), " *
            "source du facteur : $dv_source)")
    # `--loop_budget` est le nom que la ligne de commande utilise depuis toujours ; `--budget` est
    # l'ancien. Les deux mènent ici. AVANT ce correctif, seul `--budget` était lu : les sbatch
    # passaient `--loop_budget 5`, la valeur tombait dans le vide, `budget` restait 0, et l'étage
    # structure ajustait LES SEIZE STRUCTURES — le mode de développement, en production, sans que
    # rien ne le dise.
    # Les TROIS orthographes. `--loop-budget` était déclaré dans `ARGS_CONNUS` sans être lu nulle
    # part — donc accepté par la garde et sans effet, c'est-à-dire exactement le défaut que ce
    # commentaire raconte deux lignes plus haut, réintroduit en le corrigeant. Trouvé le 2026-10-04
    # par le contrôle « toute orthographe déclarée est lue ».
    # -1 = NON DÉCLARÉ : M2 refuse plutôt que de tomber sur l'exhaustif (voir `run_m2`).
    budget = parse(Int, get(a, "loop-budget", get(a, "loop_budget", get(a, "budget", "-1"))))
    # `--fit_budget_s` n'était pas lu non plus, et le moteur ne le voit que par cette variable
    # d'environnement. Chaque ajustement tournait donc SANS PLAFOND DE TEMPS, multiplié par les
    # trois graines du multistart : un seul candidat pathologique retenait le jeu entier.
    fit_budget = get(a, "fit-budget-s", get(a, "fit_budget_s", ""))
    isempty(fit_budget) || (ENV["PKDT_B_FIT_BUDGET_S"] = fit_budget)
    # Borne d'ÉTAGE pour M3 et M6, dont le nombre d'ajustements est combinatoire — voir
    # `set_stage_deadline!`. Sans elle, la vancomycine a passé 36 h sur 44 dans ces deux étages.
    stage_budget = get(a, "stage-budget-s", get(a, "stage_budget_s", ""))
    isempty(stage_budget) || (ENV["PKDT_B_STAGE_BUDGET_S"] = stage_budget)
    python_exe = get(a, "python", joinpath(PB_ROOT, "..", "..", ".venv", "bin", "python"))
    isfile(python_exe) || (python_exe = "python")
    opts = default_saem_options(n_burnin=parse(Int, get(a, "n-burnin", get(a, "n_burnin", "60"))),
                                n_conv=parse(Int, get(a, "n-conv", get(a, "n_conv", "100"))),
                                seed=parse(Int, get(a, "seed", "2026")))
    engine = engine_from_name(get(a, "engine", "legacy"))

    df = CSV.read(dataset, DataFrame)
    subjects, kept_ids = load_subjects(df; dv_scale=dv)

    # ── `--iov` ÉTAIT UN DRAPEAU MORT : ACCEPTÉ, LU NULLE PART ──────────────────────────────────
    # Mesuré le 2026-10-27 : `"iov"` figurait dans `ARGS_CONNUS` et n'était lu dans AUCUNE autre
    # ligne de ce fichier. Les cinq bras « IOV » de la campagne diagnostique ont donc tourné SANS
    # IOV — `iov = false`, zéro κ — en croyant l'avoir demandée. C'est exactement le défaut que le
    # commentaire de `--loop_budget` raconte plus haut : « un réglage qui tombe dans le vide produit
    # un résultat différent de celui qu'on croit avoir demandé, et le journal n'en dit rien ».
    # CE LANCEUR NE SAIT PAS AJUSTER UNE IOV : seul `run_stage.jl` porte `--iov-imposed` et
    # `--iov-init`. Plutôt que d'accepter le drapeau sans effet, on REFUSE — et on refuse d'abord
    # sur le fait qui décide, la présence d'une colonne d'occasion que LE NOYAU verra, parce qu'un
    # refus qui nomme le remède vaut mieux qu'un silence.
    # ── `--exhaustive` ÉTAIT MORT LUI AUSSI, et il est plus dangereux que `--iov` ───────────────
    # Déclaré dans `ARGS_CONNUS`, lu nulle part : un appelant qui demandait le balayage exhaustif
    # des seize structures obtenait la BOUCLE SÉQUENTIELLE. L'interrupteur réel est `--budget 0`,
    # comme le refus de `run_m2` le dit déjà.
    # ⚠️ ON REFUSE, ON NE LE CÂBLE PAS. Le câbler ferait passer tout appelant qui le passe
    # aujourd'hui de la boucle (3,17 ajustements) à l'exhaustif (43 à 96 % du temps du pilier) sans
    # qu'il l'ait demandé maintenant — un changement de coût silencieux au moment même où on répare
    # un silence. Un refus qui nomme le remède laisse la décision à l'appelant.
    haskey(a, "exhaustive") && error(
        "--exhaustive n'est pas lu par ce lanceur. Demander le balayage EXHAUSTIF des seize " *
        "structures se fait avec `--budget 0` — un MODE DE DÉVELOPPEMENT qui vaut 43 à 96 % du " *
        "temps de calcul du pilier, contre 3,17 ajustements pour la boucle séquentielle. Refusé " *
        "plutôt qu'ignoré : jusqu'au 2026-10-27 ce drapeau était accepté et sans effet, donc un " *
        "appelant qui croyait payer l'exhaustif obtenait la boucle.")

    if haskey(a, "iov")
        col_occ, n_occ_max, candidats = _m4_occasions_lues_par_le_noyau(df)
        isempty(col_occ) || n_occ_max <= 1 ?
            error("--iov demandée mais LE NOYAU NE VERRA AUCUNE OCCASION sur ce jeu. Son chargeur " *
                  "ne cherche que OCC, OCCASION, OCCID, VISIT, et il faut qu'un même ID en porte " *
                  "PLUSIEURS valeurs. " *
                  (isempty(col_occ) ? "Aucune de ces colonnes n'est présente. " :
                   "La colonne « $col_occ » existe mais aucun ID n'en porte plus d'une valeur. ") *
                  (isempty(candidats) ? "" :
                   "Colonne(s) qui RESSEMBLENT à une étiquette d'occasion : " *
                   join(candidats, ", ") * ". ") *
                  "Avec une occasion par sujet, κ est inidentifiable et l'ajustement rendrait la " *
                  "réponse NON-IOV sous l'étiquette IOV. REMÈDE : un jeu où ID est le PATIENT, la " *
                  "colonne d'occasion s'appelle OCC, le TIME repart à chaque occasion et la " *
                  "première dose de chacune porte EVID = 4 ; " *
                  "`scripts/pillar_b/reconstruire_woillard_ferx.py` en construit un depuis " *
                  "`woillard_2011.csv`.") :
            println("[IOV] colonne d'occasion vue par le noyau : $col_occ " *
                    "(jusqu'à $n_occ_max occasions pour un même ID) — ⚠️ `--iov` N'IMPOSE PAS " *
                    "l'IOV : la sélection reste celle de M4. Pour l'IMPOSER, `--iov-imposed`, que " *
                    "CE LANCEUR LIT AUSSI (en mode réplication). ⚠️ Cette ligne a affirmé pendant " *
                    "des semaines que `--iov-imposed` « n'existe que dans run_stage.jl » : c'est " *
                    "FAUX, elle est dans la liste des arguments connus de ce fichier, lue en " *
                    "`iov_imposee` et appliquée en M4 — et je m'y suis fié le 2026-10-27 pour " *
                    "croire qu'un bras de réplication passait par l'autre lanceur.")

    end

    # ⚠️ LE NOYAU REFUSE L'IOV DÈS QUE K > 1, ET LE DÉCOUVRIR EN M4 COÛTE TOUT CE QUI PRÉCÈDE.
    # `fit_saem` lève « K chaînes (k) non prises en charge sur le chemin IOV (`_fit_saem_iov`) » dès
    # qu'un masque IOV est actif et que K ≠ 1 (SaemUDE.jl). Mesuré le 2026-10-27 sur le bras
    # `aadapt_iov` (job 1702448_1) : N = 34 sujets, donc K = ⌈50/34⌉ = 2 par le défaut « auto », et
    # les SIX candidats IOV de M4 ont levé la MÊME exception. M4 a conclu « aucun candidat IOV
    # ajustable » — littéralement vrai, et la cause était ailleurs : ce qui la portait n'était pas
    # le message d'erreur mais la colonne `note` de `M4_iiv_iov.csv`. 2 h 45 de nœud payées en
    # M0 → M3 pour une réponse décidable ICI.
    #
    # Le défaut n'est pas la valeur de K : c'est que le DÉFAUT de K et le chemin IOV se CONTREDISENT
    # pour tout jeu de moins de `PKDT_B_MIN_SUJETS_CHAINES` sujets. On le dit donc là où rien n'est
    # encore payé, et on nomme les DEUX remèdes sans en choisir un — K est un réglage d'estimateur,
    # le fixer change l'ajustement, et ce n'est pas à un lanceur d'en décider (la règle K vient
    # d'une mesure du couloir MetaPK, 2026-10-26).
    #
    # ⚠️ LA PORTÉE DE CETTE GARDE EST « TOUTE IOV ACTIVE », PAS « LE DRAPEAU --iov ».
    # Écrite d'abord dans le bloc `--iov` ci-dessus, elle manquait `--iov-imposed` — donc les trois
    # bras de réplication pccp, qui imposent κ sans jamais passer par `--iov`. Ils ont N = 73 et
    # K = 1, donc rien n'a cassé ; sur un jeu de moins de 50 sujets, une IOV IMPOSÉE aurait repayé
    # exactement les 2 h 45 que cette garde existe pour éviter. Le refus du noyau ne regarde pas
    # quel drapeau a posé le masque, il regarde le MASQUE : la garde doit viser la même chose.
    if haskey(a, "iov") || !isempty(iov_imposee)
        k_iov = k_chaines_resolu(length(subjects))
        k_iov == 1 || error(
            "IOV demandée (" * (haskey(a, "iov") ? "--iov" : "--iov-imposed " *
            join(iov_imposee, ",")) * ") mais LE NOYAU LA REFUSERA : il résout K = $k_iov " *
            "chaînes pour " *
            "$(length(subjects)) sujets, et `fit_saem` n'ajuste l'IOV qu'à K = 1 (« K chaînes " *
            "non prises en charge sur le chemin IOV »). Refusé MAINTENANT plutôt qu'en M4, où la " *
            "même panne coûte M0 → M3 : 2 h 45 de nœud le 2026-10-27 sur `aadapt_iov`. " *
            "DEUX REMÈDES, et le choix n'appartient pas à ce lanceur parce que K change " *
            "l'ajustement : (1) `PKDT_B_N_CHAINES=1` pour ce run — l'IOV s'ajuste, mais sans la " *
            "réplication de Monolix que le défaut « auto » pose sous " *
            "$(_min_sujets_chaines_env()) sujets ; (2) porter les K chaînes sur `_fit_saem_iov`, " *
            "qui est un travail de NOYAU. Sans l'une des deux, ce jeu ne s'ajuste pas en IOV.")
    end

    # ── REPRISE ───────────────────────────────────────────────────────────────
    # `--resume` saute les étapes déjà franchies et repart du dernier point de reprise. C'est ce qui
    # permet, après un échec en M5, de ne rejouer que M5 → M10 sans repayer M0 → M4, c'est-à-dire
    # l'essentiel des fits SAEM.
    # `--redo <étape>` force le rejeu à partir de cette étape (invalide son point de reprise et les
    # suivants), pour quand on a corrigé le code d'une étape déjà passée.
    resume = haskey(a, "resume")
    redo = uppercase(get(a, "redo", ""))
    if !isempty(redo)
        efface = invalidate_from!(outdir, redo)
        println("[reprise] rejeu forcé à partir de $redo — points de reprise invalidés : " *
                (isempty(efface) ? "aucun" : join(efface, ", ")))
        resume = true
    end
    faits = resume ? available_checkpoints(outdir) : String[]
    done(stage) = stage in faits
    isempty(faits) || println("[reprise] étapes déjà franchies, non rejouées : $(join(faits, ", "))")

    println("═"^78)
    println("PILIER B — pipeline par étapes · jeu = $(basename(dataset)) · moteur = $(engine_name(engine))")
    println("═"^78)

    # ── `--iiv` : LES NOMS SONT CONTRÔLÉS AVANT QUE QUOI QUE CE SOIT NE SOIT AJUSTÉ ─────────────
    # ⚠️ CORRECTIF DE MON PROPRE PLACEMENT, le 01/11 : la vérification était posée après la création
    # de `st`, donc APRÈS `run_m0` — un nom mal écrit coûtait un ajustement SAEM complet avant de
    # lever. Le contrôle ne demande que les noms et la structure, pas l'état : il descend ici.
    # L'ÉCRITURE dans l'état, elle, reste où `st` existe.
    iiv_imposee = let t = get(a, "iiv", "")
        isempty(strip(t)) ? String[] : [String(strip(x)) for x in split(t, ",") if !isempty(strip(x))]
    end
    if !isempty(iiv_imposee)
        isempty(structure_imposee) &&
            error("--iiv $(join(iiv_imposee, ",")) exige une structure imposée : sans elle, aucun " *
                  "contrôle ne porte sur les NOMS, et une faute de frappe deviendrait un masque " *
                  "plus court — donc un autre modèle — sans rien dire.")
        verifier_masque_iiv(iiv_imposee, structure_imposee)   # lève sur un nom inconnu
    end

    st = if done("M0")
        println("[M0] ⏩ repris du point de reprise")
        s0 = load_checkpoint(outdir, "M0"); s0.outdir = outdir; s0
    else
        _du, _dus = unite_dose_declaree(a)
        s0 = run_m0(subjects, dataset, outdir; opts=opts, engine=engine, dv_scale=dv, df=df,
                    # ⚠️ L'ACTIVITÉ IOV DU RUN, pas le drapeau : la garde des occasions de M0 en a
                    # besoin parce que sans IOV rien ne découpe les occasions superposées (L25,
                    # 2026-10-31). `max-iov-candidates > 0` compte comme ACTIVE : M4 ajuste alors
                    # des candidats à κ, et ces ajustements-là passent par `_occasion_slices`.
                    iov_active=(haskey(a, "iov") || !isempty(iov_imposee) || max_iov_demande > 0),
                    n_perturb=parse(Int, get(a, "n-perturb", get(a, "n_perturb", "2"))),
                    dose_units=_du, dose_units_source=_dus,
                    dv_zero_ecartees=compter_dv_zero(df; dv_scale=dv),
                    residual_error=erreur_imposee,
                    init_overrides=parse_theta_init(get(a, "init", "")))
        println("[M0] $(s0.structure) · qualité des données = $(s0.data_quality) · BIC $(round(s0.bic, digits=2))")
        s0
    end

    # ── L'IOV EST DEMANDÉE ? ALORS LE NOYAU DOIT POUVOIR VOIR DES OCCASIONS ─────────────────────
    # Décision d'O, 2026-10-29. Le refus existait déjà — mais SEULEMENT pour l'IOV IMPOSÉE, dans
    # M4. Sur le chemin de DÉCOUVERTE, le même test écrivait silencieusement
    # `status = not_applicable`, et la passe L16 (job 1704354) a consommé des heures de nœud pour
    # rendre ZÉRO IOV sur 39 jeux : le corpus encode UN ID PAR OCCASION (140 ID, une seule valeur
    # d'OCC chacun, le patient dans ORIG_ID), donc κ y était inidentifiable PAR CONSTRUCTION.
    # « Aucune IOV trouvée » et « aucune IOV CHERCHABLE » s'écrivaient pareil.
    # ⚠️ LE CONTRÔLE PORTE SUR LES DONNÉES, PAS SUR LA SORTIE DE M0 : il est donc placé APRÈS le
    # if/else complet, pour s'exercer AUSSI quand M0 est repris d'un point de reprise. Un run
    # repris est le cas où l'on paie le plus cher de ne pas refuser tôt.
    if haskey(a, "iov") || !isempty(iov_imposee) || max_iov_demande > 0
        _col_occ, _n_occ_max, _cands_occ = _m4_occasions_lues_par_le_noyau(df)
        if isempty(_col_occ) || _n_occ_max <= 1
            _quoi = !isempty(iov_imposee) ? "IOV IMPOSEE sur " * join(iov_imposee, ", ") :
                    max_iov_demande > 0 ?
                        "DECOUVERTE d'IOV demandee (--max-iov-candidates=$(max_iov_demande))" :
                        "IOV demandee (--iov)"
            error(message_aucune_occasion(_col_occ, _cands_occ, _quoi; etape="M0"))
        end
        println("[M0] occasions vues par le noyau : colonne `$(_col_occ)`, " *
                "jusqu'à $(_n_occ_max) par sujet — l'IOV est cherchable")
    end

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
    if !isempty(iiv_imposee)
        _deja = get(st.verification, "iiv_imposee", nothing)
        (_deja === nothing || Vector{String}(_deja) == iiv_imposee) ||
            error("--iiv $(join(iiv_imposee, ",")) contredit le masque déjà porté par l'état " *
                  "($(join(Vector{String}(_deja), ","))) : un modèle ajusté sous un masque ne se " *
                  "poursuit pas sous un autre.")
        st.verification["iiv_imposee"] = copy(iiv_imposee)
        println("[IIV] masque IMPOSÉ sur $(join(iiv_imposee, ", ")) pour « $structure_imposee » — " *
                "l'échelle de repli ne descend pas, et M4 ne cherche pas d'IIV")
    end

    if done("M1")
        println("[M1] ⏩ repris du point de reprise")
        st = load_checkpoint(outdir, "M1"); st.outdir = outdir
    else
        st = run_m1(st, subjects; python_exe=python_exe, df=df, voie=get(a, "voie", ""))
        println("[M1] $(length(st.proposer_ranking)) candidats disponibles · tête = " *
                (isempty(st.proposer_ranking) ? "—" : first(st.proposer_ranking)))
    end

    # ── LA STRUCTURE IMPOSÉE PASSE PAR M2, ELLE NE LE CONTOURNE PAS ─────────────────────────────
    # On réduit la LISTE DE CANDIDATS à la structure demandée au lieu de court-circuiter l'étage :
    # M2 pose une quarantaine de champs d'état (candidats versés à C, estimabilité par paramètre,
    # θ/Ω/RSE, diagnostics, avertissements d'IIV réduite). Les reproduire ici en dupliquerait la
    # logique et la ferait dériver au premier changement de M2. Un candidat unique donne donc le
    # même état par le même chemin — et le budget vaut 1, puisqu'il n'y a qu'un candidat à payer.
    if !isempty(structure_imposee) && !done("M2")
        # La proposition de M1 est CONSERVÉE avant d'être écrasée : elle est l'avis de l'étage, et
        # un avis écrasé sans trace ne se relit pas. C'est le « il publie ce qu'il aurait proposé »
        # pour le seul étage dont la sortie était jusqu'ici PERDUE en réplication.
        st.verification["m1_propose_mais_non_suivi"] = Dict{String,Any}(
            "classement" => copy(st.proposer_ranking),
            "structure_imposee" => structure_imposee,
            "rang_de_l_imposee" => something(findfirst(==(structure_imposee),
                                                       st.proposer_ranking), 0))
        structure_imposee in st.proposer_ranking ||
            println("[M2] ⚠️ « $structure_imposee » n'était pas dans le classement du proposeur " *
                    "($(join(st.proposer_ranking, ", "))) — imposée quand même, c'est le sens du mode")
        st.proposer_ranking = [structure_imposee]
        budget = 1
        # ⚠️ ET M2 DOIT LE SAVOIR, PAS SEULEMENT LE JOURNAL. Mesuré le 2026-11-01 sur
        # `repl_monolix_tobramycin` : `budget = 1` et un seul nom dans le classement ne
        # suffisent pas, parce que `run_m2` injecte EN SUS la base de M0 comme SORTANT (défaut 3,
        # 31/10). Le pool devient donc DEUX candidats, le BIC les arbitre, et le sortant a gagné
        # — 1cmt_iv à 713,11 (admissible) contre 2cmt_iv imposée à 726,77 (non admissible). La
        # garde d'imposition a eu raison de refuser, et le journal annonçait « un seul candidat,
        # aucune recherche » pendant qu'il y en avait deux.
        # L'information passe par l'ÉTAT et non par un argument : `run_stage.jl` exécute chaque
        # étage dans un PROCESSUS séparé, donc un mot-clé ne traverserait pas si ce chemin
        # gagnait un jour le mode imposé. L'état, lui, est sérialisé dans le point de reprise.
        st.verification["m2_structure_imposee"] = structure_imposee
        println("[M2] structure IMPOSÉE : $structure_imposee — un seul candidat, aucune recherche")
    end

    if done("M2")
        println("[M2] ⏩ repris du point de reprise")
        st = load_checkpoint(outdir, "M2"); st.outdir = outdir
    else
        st = run_m2(st, subjects; opts=opts, engine=engine, python_exe=python_exe, budget=budget)
        println("[M2] structure = $(st.structure) · base = $(st.structure_basis) · " *
                "estimabilité = $(st.estimability)" *
                (isempty(st.structure_parallel) ? "" : " · parallèle = $(st.structure_parallel)"))
        # Le contrôle qui doit échouer si l'imposition n'a pas pris : une étiquette
        # « imposed_replication » posée sans vérifier le CHAMP affirmerait une contrainte qui
        # n'a peut-être pas atteint l'étage — exactement la forme du défaut que `_m0_garde_unites`
        # et la garde d'erreur imposée de M0 ferment chacune pour leur réglage.
        if !isempty(structure_imposee)
            st.structure == structure_imposee || error(
                "M2 : structure IMPOSÉE à « $structure_imposee » et l'étage a retenu " *
                "« $(st.structure) ». La contrainte n'a pas atteint M2 : refus plutôt qu'un " *
                "résultat étiqueté réplication et obtenu par recherche.")
            st.structure_basis = "imposed_replication"
            push!(st.warnings, "M2 : structure imposée (« $structure_imposee ») — mode RÉPLICATION " *
                               "d'une spécification publiée, pas une découverte")
        end
    end

    if engine isa SaemUDEEngine
        # M3, M6 et M4 ont leurs points de reprise depuis le début ; seuls M0–M2 et M5 les
        # consultaient. Une reprise rejouait donc quinze minutes de covariables à chaque fois — et,
        # M5 les consultant, rechargeait un état M5 antérieur à ce que M3/M6/M4 venaient de
        # recalculer. `--redo` invalide dans l'ordre d'exécution (M3 → M6 → M4 → M5) : reprendre
        # ici est sûr.
        if done("M3")
            println("[M3] ⏩ repris du point de reprise")
            st = load_checkpoint(outdir, "M3"); st.outdir = outdir
        else
            st = run_m3(st, subjects, df, kept_ids; opts=opts, engine=engine,
                        compound=cmpd, cov_priors=get(a, "cov-priors", get(a, "cov_priors", "")),
                        covariables_imposees=get(a, "covariates", ""),
                        max_select=parse(Int, get(a, "max-select",
                                                  get(a, "max_select",
                                                      string(M3_MAX_SELECT_PAR_DEFAUT)))),
                        selection=get(a, "selection", M3_SELECTION_PAR_DEFAUT))
            println("[M3] covariables retenues = $(length(st.covariates)) · BIC = $(round(st.bic, digits=2))")
        end
        if replication
            println("[M6] ⏭️ SAUTÉ — mode réplication : les FORMES font partie de la spécification")
            st.verification["m6_saute_replication"] = Dict{String,Any}(
                "raison" => "mode replication : la forme de chaque effet est dictee par la " *
                            "specification, cet etage n'a rien a decider",
                "mesure_qui_l_a_impose" =>
                    "docs/pillar_b_measurements/f3_ligne8_m6_fausse_reparation_2026-10-27.json",
                "covariables_a_l_entree" =>
                    [string(e.covariate, "->", e.parameter, ":", e.shape) for e in st.covariates])
            push!(st.warnings, "M6 SAUTÉ (réplication) : les formes sont celles de la spécification")
            record!(st, "M6", "SAUTÉ — mode réplication", "operator";
                    details=st.verification["m6_saute_replication"])
            save_state(st)
        elseif done("M6")
            println("[M6] ⏩ repris du point de reprise")
            st = load_checkpoint(outdir, "M6"); st.outdir = outdir
        else
            st = run_m6(st, subjects, df, kept_ids; opts=opts, engine=engine)
            println("[M6] formes covariables retenues = $(length(st.covariates)) · BIC = $(round(st.bic, digits=2))")
        end
        if replication && !isempty(iov_imposee)
            # L'IOV est DICTÉE : M4 tourne, mais il n'a rien à découvrir. C'est le même geste que
            # `--covariates` pour M3 — une VALIDATION contre une spécification publiée.
            println("[M4] IOV IMPOSÉE sur $(join(iov_imposee, ", ")) — aucune découverte")
            st = run_m4(st, subjects, df, kept_ids; opts=opts, engine=engine,
                        iov_imposee=iov_imposee, iov_init=iov_init_impose)
            st.verification["m4_iov_imposee_replication"] = Dict{String,Any}(
                "parametres" => iov_imposee, "iov_rendue" => st.iov,
                "n_omega_k" => length(st.omega_k))
            st.iov || error("M4 : IOV IMPOSÉE sur " * join(iov_imposee, ", ") *
                            " et l'état sort à `iov = false`. Un modèle sans κ ne réplique pas une " *
                            "spécification qui en porte trois, et son BIC ne se compare pas au sien. " *
                            "Refus plutôt qu'un résultat étiqueté réplication et obtenu sans IOV.")
            println("[M4] IOV = $(st.iov) · $(length(st.omega_k)) κ · IIV active = $(count(st.iiv_mask))")
        elseif replication && max_iov_demande > 0
            # ── `--max-iov-candidates N` EST UNE DEMANDE EXPLICITE DE DÉCOUVERTE (O, 29/10) ──────
            # Le mode réplication confondait « structure imposée » et « aucune découverte », alors
            # que la structure et l'IOV sont deux AXES distincts. Mesuré le 29/10 : la ligne de base
            # L16 n'a RIEN mesuré — 48 jeux, `iov = false` partout — parce qu'imposer la structure
            # vraie pour isoler la récupération de l'IOV désactivait l'étage même qu'on mesurait.
            # ⚠️ SANS cet argument, rien ne change : les bras de réplication restent identiques au
            # bit, et un témoin l'exige dans les DEUX sens.
            println("[M4] DÉCOUVERTE d'IOV DEMANDÉE sous structure imposée — $(max_iov_demande) " *
                    "candidat(s) au plus ; la structure reste celle de la spécification")
            st = run_m4(st, subjects, df, kept_ids; opts=opts, engine=engine,
                        max_iov_candidates=max_iov_demande)
            st.verification["m4_decouverte_iov_sous_structure_imposee"] = Dict{String,Any}(
                "max_iov_candidates" => max_iov_demande, "iov_rendue" => st.iov,
                "n_omega_k" => length(st.omega_k),
                "pourquoi" => "demande EXPLICITE : la structure est imposee, l'IOV est DECOUVERTE")
            println("[M4] IOV = $(st.iov) · $(length(st.omega_k)) κ · IIV active = $(count(st.iiv_mask))")
        elseif replication
            println("[M4] ⏭️ SAUTÉ — mode réplication sans IOV imposée : l'IIV fait partie de la " *
                    "spécification, et rien ici n'a d'IOV à ajuster")
            st.verification["m4_saute_replication"] = Dict{String,Any}(
                "raison" => "mode replication : les parametres qui portent une IIV et une IOV sont " *
                            "ceux de la specification ; M4 ecrirait theta, omega, iiv_mask, iov, " *
                            "omega_k, sigma, bic et ofv, donc il REMPLACERAIT le modele impose",
                "iiv_a_l_entree" => copy(st.iiv_mask), "iov_a_l_entree" => st.iov)
            push!(st.warnings, "M4 SAUTÉ (réplication) : l'IIV et l'IOV sont celles de la spécification")
            record!(st, "M4", "SAUTÉ — mode réplication", "operator";
                    details=st.verification["m4_saute_replication"])
            save_state(st)
        elseif done("M4")
            println("[M4] ⏩ repris du point de reprise")
            st = load_checkpoint(outdir, "M4"); st.outdir = outdir
        else
            st = run_m4(st, subjects, df, kept_ids; opts=opts, engine=engine,
                        max_iov_candidates=max_iov_demande)
            println("[M4] IOV = $(st.iov) · IIV active = $(count(st.iiv_mask))" *
                    (st.iov ? " · Ωκ max = $(round(maximum(st.omega_k), sigdigits=3))" : ""))
        end
    else
        println("[M3] non migrée pour legacy staged · utiliser scripts/run_pipeline.jl pour le SCM complet")
        println("[M4] non migrée pour legacy staged · utiliser scripts/run_pipeline.jl pour IIV/IOV complet")
    end

    # ── La boucle. M7 rejoue les décisions périmées pour le sous-ensemble staged migré
    # ── (M6/M4/M5 une fois M6 exécutée). M9 qualifie ensuite le fit courant,
    # ── puis M10 exporte le contrat B→C.
    if done("M5")
        println("[M5] ⏩ repris du point de reprise")
        st = load_checkpoint(outdir, "M5"); st.outdir = outdir
    else
        st = run_m5(st, subjects; opts=opts, engine=engine, df=df, kept_ids=kept_ids)
        println("[M5] erreur résiduelle = $(st.residual_error) · BIC = $(round(st.bic, digits=2))")
    end

    migrated = engine isa SaemUDEEngine ? MIGRATED_SAEMUDE : MIGRATED_LEGACY
    reste = [s for s in ("M3", "M4", "M6", "M7", "M8", "M9", "M10") if !(s in migrated)]
    if !isempty(reste)
        println()
        println("─"^78)
        println("ÉTAPES NON MIGRÉES : $(join(reste, ", "))")
        println("Leur logique existe dans src/stages.jl et tourne via l'ancien chemin " *
                "`scripts/run_pipeline.jl`, qui reste fonctionnel. M7 rejoue maintenant les " *
                "étapes staged migrées (M3/M6/M4/M5), M8 distille le diagnostic de flux, " *
                "M9 vérifie le contrat final, puis M10 exporte le manifeste B→C.")
        println("─"^78)
    end

    watched = engine isa SaemUDEEngine ? _m7_watched_stages(st) : ["M3", "M4", "M5"]
    stale = stale_stages(st, watched)
    # M7 TOURNE TOUJOURS sous SaemUDE, périmées ou non. Il ne se contente plus de rejouer ce qui est
    # périmé : il rejuge d'abord la STRUCTURE avec le modèle final (covariables, IIV/IOV, erreur
    # résiduelle) — le re-contrôle complet demandé le 2026-09-20 — et c'est ce re-contrôle qui
    # décide si quelque chose est périmé. Appelé seulement « si périmé », il ne tournait jamais
    # après un enchaînement M3→M6→M4→M5 propre : le rejeu du 2026-09-20 sur sim_2cmt_lag est
    # passé de M5 à M8 sans une ligne M7.
    if engine isa SaemUDEEngine
        isempty(stale) || println("\n[M7] décisions périmées à rejouer : $(join(stale, ", "))")
        println("[M7] re-contrôle structural avec le modèle final, puis rejeu des décisions périmées")
        # En réplication, M7 ne rejoue RIEN : il rappelle `run_m3` et `run_m6`, donc il
        # réintroduirait exactement ce que les deux sauts ci-dessus empêchent. `max_loops=0`.
        # Les mêmes valeurs qu'au premier passage : un plafond ou un mode qui change entre un
        # passage et son rejeu est un choix de modèle que personne n'a écrit.
        st = run_m7(st, subjects, df, kept_ids; opts=opts, engine=engine,
                    max_loops=replication ? 0 : max_loops,
                    m3_max_select=parse(Int, get(a, "max-select",
                                                 get(a, "max_select",
                                                     string(M3_MAX_SELECT_PAR_DEFAUT)))),
                    m3_selection=get(a, "selection", M3_SELECTION_PAR_DEFAUT))
        replication && (st.verification["m7_sans_rejeu_replication"] = Dict{String,Any}(
            "raison" => "mode replication : M7 rappelle run_m3 et run_m6, qui reintroduiraient la " *
                        "decouverte que les sauts de M4 et M6 empechent",
            "max_loops" => 0))
        final_stale = stale_stages(st, _m7_watched_stages(st))
        println("[M7] structure = $(st.structure) · base = $(st.structure_basis) · statut = " *
                (isempty(final_stale) ? "clean" : "encore périmées : $(join(final_stale, ", "))"))
    elseif !isempty(stale)
        println("\n[M7] décisions périmées à rejouer : $(join(stale, ", "))")
        record!(st, "M7", "détection : $(join(stale, ", ")) périmées", "loop";
                details=Dict{String,Any}("perimees" => stale,
                                         "replay" => "not_available_for_legacy_staged"))
    end

    if engine isa SaemUDEEngine
        st = run_m8(st, subjects; opts=opts, engine=engine, df=df, kept_ids=kept_ids,
                    compute_se=false)
        flux_status = get(st.flux_correction, "status", "not_run")
        flux_note = Bool(get(st.flux_correction, "nonlinear_detected", false)) ? " · nonlinéaire" : ""
        println("[M8] diagnostic flux = $(flux_status)$(flux_note)")

        st = run_m9(st; strict_xgboost=true, require_uncertainty=true,
                    require_vpc=false, fail_on_error=false)
        println("[M9] vérification = $(st.verification["status"]) · " *
                "$(st.verification["n_fail"]) échec(s), " *
                "$(st.verification["n_warn"]) avertissement(s)")
        st = run_m10(st; compound=cmpd, compound_source=cmpd_source,
                     concentration_units=unites, concentration_units_source=unites_source)
        println("[M10] manifeste B→C = $(joinpath(outdir, "PIPE_V2_B_MODEL_MANIFEST.json")) · " *
                "composé = $(isempty(cmpd) ? "deviné sur le radical" : cmpd) ($(cmpd_source)) · " *
                "estimabilité par paramètre = $(st.estimability_by_parameter)")
    else
        println("[M9] non migrée pour legacy staged · utiliser scripts/run_pipeline.jl pour la vérification complète")
        println("[M10] non migrée pour legacy staged · utiliser scripts/run_pipeline.jl pour l'export complet")
    end

    save_state(st)
    println()
    println("═"^78)
    println("ÉTAT : $(joinpath(outdir, "model_state.json"))")
    println("Décisions tracées : " * join([d.stage * "/" * d.basis for d in st.history], " → "))
    isempty(st.warnings) || println("\n[!] " * join(st.warnings, "\n[!] "))
    println("═"^78)
    return 0
end

main()
