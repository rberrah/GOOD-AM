# ─────────────────────────────────────────────────────────────────────────────
# export_ebe.jl — LES EBE SUR DISQUE, POUR LA COUCHE DE DÉCOUVERTE NN + PySR.
#
# POURQUOI CE SCRIPT EXISTE. Aucun EBE n'était écrit sur disque : la couche de découverte du
# couloir O n'avait **aucune entrée lisible depuis un artefact**.
#
# ⚠️ ET `eta_map` N'EST PAS L'EBE, contrairement à ce que ce bloc a affirmé le temps d'une première
# version. Le noyau construit son `SAEMFit` avec `copy(s1)` : la STATISTIQUE SUFFISANTE de
# l'approximation stochastique, c'est-à-dire la moyenne a posteriori approchée, pas le MODE. En
# évaluation seule (zéro itération) `s1` n'est jamais mis à jour, donc `eta_map` ne contient que des
# zéros — et ce script a écrit 32 lignes d'η tous nuls, avec un auto-contrôle de l'OFV VERT, parce
# que les modes avaient bien été calculés : simplement, personne ne les transportait. Seule la
# lecture des colonnes l'a montré. Les vrais modes (`eta_laplace`) sont maintenant publiés par le
# noyau dans ses `diagnostics` et portés par l'`EngineFit`, en ordre AppJP.
#
# IL RECONSTRUIT LE MODÈLE PLUTÔT QUE DE RÉ-AJUSTER, et c'est délibéré : un M3 Woillard coûte deux
# heures, alors que l'évaluation d'un point déclaré coûte des minutes. La reconstruction appelle les
# HELPERS DE M3 (`_m3_subject_rows`, `_m3_transformed_covariates`, `_m3_covariate_map`), donc la
# transformation des covariables est celle de l'ajustement, pas une réimplémentation qui en
# divergerait.
#
# ⚠️ ET ELLE SE VÉRIFIE AU LIEU DE S'ANNONCER. L'objectif recalculé doit retomber sur l'OFV que
# l'état porte, à la troncature près (mesurée −3,30 à +7,37 selon le point, donc ±20 de tolérance).
# S'il ne retombe pas, la reconstruction est FAUSSE et le script REFUSE d'écrire. C'est la même
# discipline que l'auto-contrôle de fidélité de `objectif_seul.sbatch`, qui a refusé le 2026-10-11
# un OFV qui paraissait plausible, et que l'égalité au bit a confirmée en dénonçant l'IOV jamais
# ajustée.
#
# CE QU'IL ÉCRIT, au format convenu avec le couloir O (consommateur : 10363d7, d996865) :
#   · `M3_ebe_patient.csv` — une ligne par sujet : `subject_id`, `eta_<PARAM>` (noms AppJP),
#     covariables BRUTES non transformées, puis la QUALITÉ DU MODE :
#       `grad_inf_norm` — la norme infinie ATTEINTE du gradient. C'est ELLE qui mesure le mode ;
#       `exit_reason`   — `critere` / `plafond` / `pas_non_fini` / `recherche_lineaire_calee` ;
#       `mode_converged` — le booléen historique, conservé pour continuité SEULEMENT.
#   · `M3_ebe.json` — les métadonnées, dont `grad_threshold` et `newton_cap`.
#
# ⚠️ POURQUOI PAS LE BOOLÉEN. Mesuré le 2026-10-11 : le critère est `max|g| < 1e-6` sur un gradient
# par DIFFÉRENCE CENTRÉE de pas `h = 1e-3`, dont l'erreur propre est d'ordre h² ≈ 1e-6 — le seuil
# lui-même. Il est donc quasi inatteignable par construction. Sur 20 sujets : 0/20 « convergés » au
# plafond 4, 10/20 au plafond 50, et **10/20 au plafond 500** — identique, |g| médian compris.
# Multiplier le plafond par dix ne rachète aucun mode, parce que la cause n'est pas le plafond. Mais
# le |g| médian atteint vaut 7,22e-7 et 12 sujets sur 20 sont sous 1e-4 : **les modes sont bons là
# où le drapeau dit le contraire.** Filtrer sur le booléen écarterait des modes sains, et sur
# Woillard laisserait ~45 sujets sur 186.
#
# ET VOICI LE MÉCANISME, qui n'était pas lisible tant que le motif de sortie mentait. Le noyau
# attribuait au PLAFOND toute sortie qui n'était ni le critère ni un pas non fini ; une fois la
# recherche linéaire calée nommée pour ce qu'elle est, les 32 sujets de warfarin se répartissent en
# **10 `critere` et 22 `recherche_lineaire_calee` — et ZÉRO `plafond`**. Aucun sujet n'a jamais
# épuisé ses pas de Newton. C'est pour cela que 50 → 500 ne change rien : le plafond n'a jamais été
# la contrainte active. La boucle s'arrête parce qu'après six divisions par deux aucun pas ne fait
# plus DESCENDRE la nll — ce qu'on attend exactement quand le gradient est au plancher de l'erreur
# de différence centrée : le pas proposé est alors plus petit que le bruit numérique. Un mode qui
# sort ainsi est au fond de ce que l'arithmétique permet de voir, pas en chemin.
#
# ⚠️ SANS IOV. La trace de Laplace vaut `"non_implementee_pour_iov"` sur le chemin IOV : au grain
# patient sous IOV, ni `grad_inf_norm` ni `exit_reason` n'existent. F2 Woillard tourne sans IOV
# (protocole), donc ce n'est pas bloquant pour le premier jet, et le JSON le DIT.
#
# Usage : julia --project=<pillar_B_appjp/julia> scripts/pillar_b/export_ebe.jl <outdir> [seuil]
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────
using CSV, DataFrames, JSON3, Printf, Statistics

const HERE = @__DIR__
# ⚠️ LA RACINE DU DÉPÔT NE SE DÉDUIT PAS DU CHEMIN DU SCRIPT dès qu'on fige celui-ci. Le sbatch copie
# ce fichier dans un répertoire temporaire pour qu'une édition pendant le job ne le change pas sous
# ses pieds (leçon du job 1468890) — et `HERE/../..` pointait alors vers `/tmp`, où il n'y a pas de
# `pillars/`. Le job 1469815 est mort en 7 secondes là-dessus : une protection qui casse ce qu'elle
# protège. Elle a au moins échoué VITE et bruyamment, au lieu de reconstruire autre chose en
# silence.
const RACINE = normpath(get(ENV, "PKDT_B_REPO_RACINE", joinpath(HERE, "..", "..")))
isdir(joinpath(RACINE, "pillars")) || error(
    "racine du dépôt introuvable : « $RACINE » ne contient pas `pillars/`. Si ce script tourne " *
    "depuis une copie figée, déclarer `PKDT_B_REPO_RACINE=/chemin/du/depot`.")
include(normpath(joinpath(RACINE, "pillars", "pillar_B_appjp", "julia", "src", "pillar_b.jl")))

length(ARGS) >= 1 || error("usage : export_ebe.jl <outdir|etat.json> [seuil_gradient] [dest]")
const SEUIL = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1e-4
const PLAFOND = get(ENV, "PKDT_B_MARGINAL_NEWTON_MAX", "50")

# ── UN ÉTAT, PAS SEULEMENT UN RÉPERTOIRE DE RUN ───────────────────────────────────────────────────
# Le premier argument peut être un répertoire (on y lit `model_state.json`) OU un fichier d'état
# directement. La raison n'est pas le confort : les POINTS DE REPRISE sont des états à part entière,
# et c'est dans `checkpoints/M0.json` que vit le MODÈLE DE BASE — celui qui n'a aucune covariable.
#
# ⚠️ ET C'EST LUI QU'IL FAUT POUR DÉCOUVRIR UNE COVARIABLE. Un modèle qui porte déjà `HT -> CL` a
# absorbé l'effet de l'hématocrite dans son β : ses η_CL n'en portent plus la trace, et une couche de
# découverte qui les lirait chercherait un signal qu'on a régressé hors des données. Pour éprouver
# `HT -> CL`, les η doivent venir du modèle SANS cette covariable. Le modèle final sert alors de
# CONTRÔLE NÉGATIF sur données réelles : la même couche ne doit plus rien y trouver.
const ARG1 = ARGS[1]
const ETAT_F = isfile(ARG1) ? ARG1 : joinpath(ARG1, "model_state.json")
const OUT = length(ARGS) >= 3 ? ARGS[3] : (isfile(ARG1) ? dirname(ARG1) : ARG1)
mkpath(OUT)

etat_f = ETAT_F
isfile(etat_f) || error("état absent : $etat_f")
# ⚠️ ON ANNONCE OÙ L'ON ÉCRIRA, PAS QUE L'ON A ÉCRIT. La première version imprimait « export écrit
# dans : … » AVANT toute écriture, et les deux bras du job 1469001 l'ont imprimé puis refusé
# d'écrire : un `grep "écrit dans"` concluait que l'export existait. Même famille que la trace
# « plafond de Newton : 4 (défaut) » codée en dur et que la double expansion de `${TOL}` — l'annonce
# doit SUIVRE le fait, jamais le précéder.
println("état lu : ", etat_f, "\ndestination si l'export est accepté : ", OUT)
st = JSON3.read(read(etat_f, String))

# ── LA LONGUEUR DE LA CHAÎNE DE TRANSIT : DÉCLARÉE, OU RIEN ───────────────────────────────────────
# `PKDT_B_N_TRANSIT` (défaut 3) façonne le modèle d'absorption et vient de l'ENVIRONNEMENT. Le
# 2026-10-11, les deux bras de l'export Woillard ont été REFUSÉS par l'auto-contrôle : 304,96 et
# 267,05 points d'écart entre l'OFV de l'état et son recalcul, parce que la campagne avait tourné
# avec une chaîne de 4 et que la reconstruction employait le défaut 3. Deux modèles différents.
#
# Mesuré le même jour sur les 53 états à structure de transit du disque : **37 n'ont pas le champ,
# 15 l'ont à 0, UN SEUL porte une vraie longueur**. L'état ne peut donc presque jamais le dire.
#
# ⚠️ ON REFUSE DE DEVINER. Se rabattre sur le défaut 3 est précisément ce qui a produit les 305
# points, et l'auto-contrôle ne l'a rattrapé que parce que l'OFV de l'état était connu — sur un état
# sans OFV de référence, l'export aurait écrit 186 lignes d'η parfaitement plausibles issues d'un
# autre modèle d'absorption.
#
# ⚠️ ET LA LONGUEUR EST ÉPINGLÉE PAR LE NOM, pas par la variable d'environnement. `PK_MODELS` porte
# les variantes explicites (`2cmt_transit_Ffix_n4`) : les employer rend le modèle indépendant de
# l'environnement du process, qui peut différer de celui de la campagne — c'est exactement la raison
# pour laquelle M10 lit la longueur de l'ÉTAT et non de l'environnement.
const STRUCT_ETAT = String(st.structure)
const _K_ETAT = (haskey(st, :n_transit) && st.n_transit isa Integer) ? Int(st.n_transit) : 0
const _K_ENV = tryparse(Int, get(ENV, "PKDT_B_N_TRANSIT", ""))
const STRUCTURE, CHAINE, CHAINE_SOURCE = begin
    if !occursin("transit", STRUCT_ETAT) || occursin(r"_n\d+$", STRUCT_ETAT)
        # Pas de chaîne, ou déjà nommée explicitement : rien à décider.
        (STRUCT_ETAT, _K_ETAT > 0 ? _K_ETAT : nothing,
         occursin(r"_n\d+$", STRUCT_ETAT) ? "named_in_structure" : "no_transit_chain")
    else
        k = _K_ETAT > 0 ? _K_ETAT : (_K_ENV === nothing ? 0 : _K_ENV)
        src = _K_ETAT > 0 ? "state" : "operator_declared_at_export"
        k > 0 || error(
            "CHAÎNE DE TRANSIT NON DÉCLARÉE. La structure « $STRUCT_ETAT » porte une chaîne de " *
            "transit, et l'état ne consigne pas sa longueur (`n_transit` = $(_K_ETAT)). Sur les " *
            "53 états à transit du disque, 52 sont dans ce cas : le champ a été ajouté le " *
            "2026-10-06 et un run qui REPREND d'un point de reprise antérieur le laisse à 0.\n" *
            "Rien n'est écrit, et l'export NE DEVINE PAS : se rabattre sur le défaut 3 a produit " *
            "304,96 points d'écart d'OFV sur ce même jeu (job 1469001), c'est-à-dire un autre " *
            "modèle d'absorption.\n" *
            "REMÈDE : déclarer la longueur de la campagne, par exemple " *
            "`PKDT_B_N_TRANSIT=4 julia … export_ebe.jl …`. Elle se lit dans le journal du run " *
            "d'origine. Pour Woillard 2011 c'est 4 (dépôt + 3 transits = 4 transferts).")
        nom = "$(STRUCT_ETAT)_n$(k)"
        haskey(PK_MODELS, nom) || error(
            "la variante explicite « $nom » n'existe pas dans le registre : une chaîne de " *
            "longueur $k n'est pas représentable par un nom, et l'épingler par " *
            "`PKDT_B_N_TRANSIT` seul laisserait le modèle dépendre de l'environnement du process.")
        (nom, k, src)
    end
end
if CHAINE !== nothing
    @printf("chaîne de transit : %d transferts (source : %s) · structure épinglée : %s\n",
            CHAINE, CHAINE_SOURCE, STRUCTURE)
end

isfile(String(st.dataset)) || error("jeu de données absent : $(st.dataset)")
df = CSV.read(String(st.dataset), DataFrame)
subjects, kept_ids = load_subjects(df)
@printf("jeu : %s · %d sujets · structure %s · dv_scale %g\n",
        basename(String(st.dataset)), length(subjects), st.structure, st.dv_scale)

# ── LA RECONSTRUCTION, PAR LES HELPERS DE M3 ─────────────────────────────────────────────────
rows = _m3_subject_rows(df, kept_ids)
cov_cols = candidate_covariate_columns(df, rows)
transformed, _ = _m3_transformed_covariates(rows, cov_cols)

effets = CovariateEffect[]
for c in st.covariates
    push!(effets, CovariateEffect(covariate=String(c.covariate), parameter=String(c.parameter),
                                  shape=String(c.shape), source=String(c.source)))
    _m3_pose_reference!(effets[end], transformed)
end
covmap = isempty(effets) ? Dict{String,Dict{String,Float64}}() :
         _m3_covariate_map(kept_ids, transformed, effets)
println("effets reconstruits : ", isempty(effets) ? "aucun" :
        join(["$(e.covariate)->$(e.parameter) ($(e.shape))" for e in effets], ", "))

# Le point DÉCLARÉ : θ, Ω et σ de l'état, et les β de ses effets.
init = Dict{String,Float64}()
for (n, v) in zip(st.param_names, st.theta); init[String(n)] = Float64(v); end
for (n, v) in zip(st.param_names, st.omega); init["OM2_$(String(n))"] = Float64(v); end
init["SIGMA_ADD"] = Float64(st.sigma_add); init["SIGMA_PROP"] = Float64(st.sigma_prop)
for c in st.covariates; init["$(c.covariate)_on_$(c.parameter)"] = Float64(c.beta); end

# ── LE DÉPART DES MODES : celui de l'ajustement, s'il l'a laissé (2026-11-09) ───────────────────
# `f1_phase_a.jl` écrit `S0_eta_map.csv` à côté de `model_state.json` : les η de l'ajustement qui a
# produit l'état. Sans eux l'évaluation part de η = 0, et sur F4 le mode d'un prématuré en est
# introuvable (F4a_r01 : 5 906 recalculé contre 378 ; voir l'en-tête d'A1 dans f1_phase_a.jl). Le
# noyau garde aussi η = 0 et choisit sur l'objectif MAP : le départ chaud ne choisit pas le mode.
# Absent — tout autre état, dont les points de reprise — rien ne change.
const ETA_DEPART_F = joinpath(dirname(ETAT_F), "S0_eta_map.csv")
eta_depart = nothing
if basename(ETAT_F) == "model_state.json" && isfile(ETA_DEPART_F)
    ed = CSV.read(ETA_DEPART_F, DataFrame; types=Dict(:subject_id => String))
    String.(ed.subject_id) == String.(kept_ids) ||
        error("$(basename(ETA_DEPART_F)) : les sujets ne sont pas ceux du jeu, dans le même ordre")
    eta_depart = Matrix{Float64}(ed[:, ["eta_$(String(n))" for n in st.param_names]])
    println("départ des modes : η de l'ajustement (", basename(ETA_DEPART_F), "), et η = 0")
end

opts = default_saem_options(n_burnin=0, n_conv=0, n_se=0, seed=2026)
fit = withenv("PKDT_B_LAPLACE_TRACE" => "1", "PKDT_B_MARGINAL_NEWTON_MAX" => PLAFOND) do
    engine_fit(SaemUDEEngine(), STRUCTURE, subjects, init; opts=opts,
               iiv_mask=Vector{Bool}(st.iiv_mask), compute_se=false, n_perturb=0,
               residual_error=Symbol(st.residual_error), evaluate_only=true,
               covariate_effects=effets, subject_covariates=covmap,
               source_dataset=String(st.dataset), source_dv_scale=Float64(st.dv_scale),
               eta_init=eta_depart)
end
fit === nothing && error("l'évaluation du point déclaré a échoué : rien n'est écrit")

# ── L'AUTO-CONTRÔLE, AVANT D'ÉCRIRE QUOI QUE CE SOIT ────────────────────────────────────────
ecart = abs(fit.ofv - Float64(st.ofv))
@printf("\n── RECONSTRUCTION ── OFV de l'état %.4f · recalculé %.4f · écart %.4f\n",
        Float64(st.ofv), fit.ofv, ecart)
if ecart > 20.0
    error("RECONSTRUCTION REFUSÉE : écart de $(round(ecart, digits=2)) points, au-delà de la " *
          "troncature connue (±20). Le modèle reconstruit n'est PAS celui que l'état décrit — " *
          "transformation de covariable, masque d'IIV ou σ différents. Rien n'est écrit : un EBE " *
          "issu d'un autre modèle ferait découvrir une forme qui n'existe pas.")
end
println("   VERDICT : reconstruction FIDÈLE (±20) — l'export peut être écrit")

# ── LA TRACE PAR SUJET ───────────────────────────────────────────────────────────────────────
tr = get(fit.native.diagnostics, "laplace_trace", nothing)
qualite = Dict{String,NamedTuple}()
if tr isa Vector
    for r in tr
        qualite[String(r["id"])] = (g=Float64(get(r, "grad_inf_norm", NaN)),
                                    motif=String(get(r, "exit_reason", "inconnu")),
                                    conv=get(r, "mode_converged", false) === true)
    end
else
    @warn "trace de Laplace indisponible ($(tr)) : la qualité des modes ne sera PAS mesurée" 
end

# ⚠️ LES MODES, PAS `eta_map`. `eta_map` reçoit `s1`, la statistique d'approximation stochastique,
# qui vaut ZÉRO en évaluation seule : une première version de ce script a écrit 32 lignes d'η tous
# nuls, et seule la LECTURE des colonnes l'a montré — l'auto-contrôle de l'OFV était vert, parce que
# les modes avaient bien été calculés, simplement pas transportés.
eta = fit.eta_laplace
isempty(eta) && error("`eta_laplace` absent du fit : les modes conditionnels n'ont pas été " *
                      "transportés. Rien n'est écrit — un export d'η nuls ferait découvrir une " *
                      "forme sur du bruit.")
size(eta, 1) == length(kept_ids) || error("eta_laplace a $(size(eta,1)) lignes pour " *
                                          "$(length(kept_ids)) sujets")
iiv = Vector{Bool}(st.iiv_mask)
pnoms = [String(n) for n in st.param_names]
actifs = [pnoms[i] for i in eachindex(pnoms) if iiv[i]]
brutes = sort(collect(keys(transformed)))

lignes = DataFrame()
lignes.subject_id = String.(kept_ids)
for (j, p) in enumerate(pnoms)
    iiv[j] || continue
    lignes[!, "eta_$(p)"] = [eta[i, j] for i in 1:length(kept_ids)]
end
# ⚠️ LES VALEURS BRUTES VIENNENT DE `col_as_float`, PAS DU NAMEDTUPLE TRANSFORMÉ.
# `_m3_transformed_covariates` rend `(z, kind, center, scale)` — il n'y a AUCUN champ `brut`, et
# écrire `transformed[cov].brut` levait. Le couloir O demande les covariables NON transformées :
# c'est la colonne du fichier, lue au même grain sujet que `rows`.
for cov in brutes
    v = col_as_float(rows, cov)
    lignes[!, cov] = [Float64(v[i]) for i in 1:length(kept_ids)]
end
# ── LA CLÉ DE REGROUPEMENT, QUI N'EST PAS UNE COVARIABLE ──────────────────────────────────────────
# Woillard est clé par PROFIL : 186 `ID` pour 73 patients réels, le patient vivant dans `ORIG_ID`.
# Un même patient occupe donc PLUSIEURS lignes de cet export, avec des η différents. Une validation
# croisée qui tire ses plis au hasard met alors le même patient des deux côtés d'un pli, et son R²
# hors pli est optimiste — elle mesure la mémoire, pas la généralisation.
#
# ⚠️ ET CE N'EST SURTOUT PAS UNE COVARIABLE. `ORIG_ID` est dans `STRUCTURAL_COLS`
# (`base_utils.jl:595`), donc `candidate_covariate_columns` ne l'offre JAMAIS comme candidat : le
# moteur ne peut pas poser un effet « identifiant du patient → clairance », qui s'ajusterait
# superbement puisque c'est un index par patient, c'est-à-dire un effet aléatoire déguisé. Cette
# garde existe côté moteur ; elle doit survivre à l'export, et c'est pour cela que la clé sort dans
# sa propre colonne, DÉCLARÉE comme telle dans le JSON (`group_column`) et absente de
# `raw_covariate_columns`. Un consommateur qui lit les covariables ne la verra pas ; un consommateur
# qui groupe ses plis la trouvera nommée.
const CLE_GROUPE = "ORIG_ID"
_a_la_cle = CLE_GROUPE in names(df)
_n_grp = 0
if _a_la_cle
    # ⚠️ UN IDENTIFIANT N'EST PAS UN NOMBRE. La première version lisait cette colonne avec
    # `col_as_float`, et `ORIG_ID` est une chaîne de la forme « patient-occasion » : la conversion rendait NaN sur les 186
    # lignes. Le CSV portait donc une colonne VIDE pendant que le JSON déclarait
    # `group_column: ORIG_ID` et annonçait `n_groups: 1` — car `unique([NaN, NaN, …])` vaut 1.
    # Le couloir O avait lancé sa découverte sur ce fichier et l'a annulée à temps ; sans quoi ses
    # plis auraient été groupés sur une colonne constante, c'est-à-dire pas groupés du tout, et son
    # R² hors pli aurait été optimiste sans que rien ne le signale.
    #
    # C'est la même famille que les η nuls du matin : un en-tête qui annonce ce que le corps ne
    # porte pas. La clé est donc lue comme du TEXTE, et toute valeur manquante fait REFUSER.
    vg = [string(rows[i][CLE_GROUPE]) for i in 1:length(kept_ids)]
    _vides = [i for (i, v) in enumerate(vg) if isempty(strip(v)) || lowercase(strip(v)) in ("nan", "missing", "nothing")]
    isempty(_vides) || error(
        "CLÉ DE REGROUPEMENT INCOMPLÈTE : « $CLE_GROUPE » est vide sur $(length(_vides)) des " *
        "$(length(kept_ids)) sujets (premiers : $(join(first(_vides, 5), ", "))).\n" *
        "Rien n'est écrit. Un JSON qui déclare `group_column` pendant que le CSV ne la remplit " *
        "pas fait grouper les plis sur une colonne constante — c'est-à-dire pas les grouper — et " *
        "le R² hors pli du consommateur devient optimiste sans que rien ne le signale.")
    lignes[!, CLE_GROUPE] = vg
    # ⚠️ COMPTÉ APRÈS LA JOINTURE, sur les valeurs RÉELLEMENT écrites. Compté avant, il décrivait
    # une colonne que le CSV n'avait pas encore reçue.
    _n_grp = length(unique(vg))
    _n_grp >= 2 || error(
        "CLÉ DE REGROUPEMENT DÉGÉNÉRÉE : « $CLE_GROUPE » ne porte qu'UN groupe pour " *
        "$(length(kept_ids)) sujets. Grouper une validation croisée sur une clé constante revient " *
        "à ne pas la grouper, et c'est pire que de ne rien déclarer : le consommateur croit que " *
        "ses plis sont groupés.")
    @printf("clé de regroupement : %s · %d groupes pour %d lignes%s\n", CLE_GROUPE, _n_grp,
            length(kept_ids),
            _n_grp < length(kept_ids) ? " (plusieurs profils par patient : grouper les plis)" : "")
else
    println("clé de regroupement : AUCUNE (`ORIG_ID` absent du jeu) — une ligne par sujet, " *
            "les plis peuvent être tirés au hasard")
end

lignes.grad_inf_norm = [haskey(qualite, id) ? qualite[id].g : NaN for id in String.(kept_ids)]
lignes.exit_reason = [haskey(qualite, id) ? qualite[id].motif : "non_mesure" for id in String.(kept_ids)]
lignes.mode_converged = [haskey(qualite, id) ? qualite[id].conv : false for id in String.(kept_ids)]

csv_f = joinpath(OUT, "M3_ebe_patient.csv")
CSV.write(csv_f, lignes)

g_fini = [x for x in lignes.grad_inf_norm if isfinite(x)]
commit_f = joinpath(dirname(dirname(dirname(HERE))), "COMMIT")
meta = Dict{String,Any}(
  "format" => "M3_ebe_patient v1",
  "depart_des_modes" => eta_depart === nothing ? "eta_nul" : "eta_de_l_ajustement_et_eta_nul",
  "grain" => "patient", "iov" => false,
  # La structure RÉELLEMENT ajustée, épinglée par son nom, et celle que l'état annonçait : les deux,
  # parce qu'elles diffèrent dès que la longueur de chaîne a dû être déclarée à l'export.
  "structure" => STRUCTURE, "structure_declaree_par_l_etat" => STRUCT_ETAT,
  "n_transit" => CHAINE, "n_transit_source" => CHAINE_SOURCE,
  "dataset" => String(st.dataset),
  "dv_scale" => Float64(st.dv_scale), "residual_error" => String(st.residual_error),
  "param_names_appjp" => pnoms, "iiv_parameters" => actifs,
  "omega2" => Dict(pnoms[i] => Float64(st.omega[i]) for i in eachindex(pnoms) if iiv[i]),
  "eta_columns" => ["eta_$(p)" for p in actifs],
  # ── LE RÉTRÉCISSEMENT, PARCE QU'IL DÉCIDE CE QU'ON PEUT APPRENDRE SUR CES η ──────────────────
  # `1 - SD(η)/√ω²`. Il n'est pas décoratif pour la couche de découverte : un η rétréci de moitié
  # porte une forme ATTÉNUÉE de moitié, et une constante que PySR lirait dessus serait biaisée vers
  # zéro. Mesuré sur warfarin le 2026-10-11 : KA 51,7 % (absorption mal informée par sujet),
  # CL 2,7 %, V 14,4 % — donc une pente sur η_CL est lisible, une pente sur η_KA est à moitié
  # effacée avant d'être cherchée.
  #
  # ⚠️ ω EST UNE VARIANCE (`model_state.jl:171`), pas un écart-type — d'où `omega2`. J'ai moi-même
  # divisé par la variance la première fois et lu un rétrécissement de −247 %, qui dénonçait un
  # export faux alors qu'il ne dénonçait que mon unité. La clé le dit, et la valeur est calculée ici
  # une fois pour que le consommateur n'ait pas à refaire le choix.
  "shrinkage_pct" => Dict(p => (let s = std(lignes[!, "eta_$(p)"]), o = sqrt(Float64(st.omega[findfirst(==(p), pnoms)]))
                                    o > 0 ? round(100 * (1 - s / o), digits = 1) : NaN
                                end) for p in actifs),
  "raw_covariate_columns" => brutes,
  # ── CE QUE CHAQUE COVARIABLE BRUTE NE PORTE PAS ───────────────────────────────────────────────
  # ⚠️ UNE COLONNE LISTÉE N'EST PAS UNE COLONNE COMPLÈTE. `CYP` est annoncée parmi les covariables
  # de Woillard et **2 profils sur 186 n'ont pas de génotype CYP3A5** ([GOOD AM : identifiants retirés], 26 lignes
  # vides dans le jeu source) : l'export passe fidèlement des NaN, et un consommateur qui lit
  # `raw_covariate_columns` n'a aucun moyen de le savoir — jusqu'à ce qu'une régression rende NaN,
  # ce qui est arrivé le 2026-10-12 de deux façons différentes dans deux couloirs le même jour.
  #
  # On ne REFUSE pas : une covariable incomplète peut être sans rapport avec la cible, et refuser
  # tout l'export pour elle serait disproportionné. Mais on le DÉCLARE, par covariable, avec les
  # sujets concernés — c'est la différence entre « le consommateur décide » et « le consommateur
  # découvre ». La clé de regroupement, elle, fait toujours REFUSER : sans elle les plis sont faux,
  # ce qui n'est pas réparable en aval.
  "raw_covariate_missing" => Dict(cov => begin
          v = lignes[!, cov]
          manquants = [String(lignes.subject_id[i]) for i in eachindex(v) if !isfinite(v[i])]
          Dict{String,Any}("n" => length(manquants), "n_total" => length(v),
                           "subject_ids" => first(manquants, 20))
      end for cov in brutes if eltype(lignes[!, cov]) <: Real),

  # DÉCLARÉE à part, et jamais dans `raw_covariate_columns` : c'est une clé de regroupement pour
  # les plis, pas une variable explicative. `null` quand le jeu n'en porte pas.
  "group_column" => _a_la_cle ? CLE_GROUPE : nothing,
  "n_groups" => _a_la_cle ? _n_grp : nothing,
  "grain_note" => (_a_la_cle && _n_grp < length(kept_ids)) ?
      ("une ligne par PROFIL, plusieurs profils par patient : grouper la validation croisee sur " *
       "`group_column`, sinon le R2 hors pli est optimiste") :
      "une ligne par sujet",
  "covariates_in_base_model" => [Dict("covariate" => String(c.covariate),
                                      "parameter" => String(c.parameter),
                                      "shape" => String(c.shape),
                                      "beta" => Float64(c.beta)) for c in st.covariates],
  "n_subjects" => length(kept_ids),
  "newton_cap" => parse(Int, PLAFOND),
  "grad_threshold" => SEUIL,
  "n_usable_at_threshold" => count(<(SEUIL), g_fini),
  "mode_quality_measured" => tr isa Vector,
  "reconstruction_ofv_state" => Float64(st.ofv),
  "reconstruction_ofv_recomputed" => fit.ofv,
  "reconstruction_gap" => ecart,
  "engine_commit" => isfile(commit_f) ? strip(read(commit_f, String)) : "inconnu (hors copie figée)",
  "avertissement_booleen" => ("`mode_converged` est conserve pour continuite SEULEMENT. Le critere " *
    "max|g| < 1e-6 porte sur un gradient par difference centree de pas h = 1e-3, dont l'erreur " *
    "propre est d'ordre h^2 ~ 1e-6 : il est quasi inatteignable par construction, et le plafond " *
    "n'y change rien (0/20 a 4, 10/20 a 50, 10/20 a 500) : sur warfarin, 22 sujets sur 32 " *
    "sortent par recherche lineaire calee et AUCUN par le plafond, donc le plafond n'a jamais " *
    "ete la contrainte active. Filtrer dessus ecarte des modes sains. " *
    "Utiliser `grad_inf_norm`."),
  "clinical_use" => false, "research_poc_only" => true)
json_f = joinpath(OUT, "M3_ebe.json")
open(json_f, "w") do io; JSON3.pretty(io, meta); write(io, "\n") end

@printf("\nécrit : %s (%d lignes, %d colonnes)\n", csv_f, nrow(lignes), ncol(lignes))
@printf("écrit : %s\n", json_f)
if !isempty(g_fini)
    @printf("qualité des modes : |g| médian %.3g · max %.3g · sous %g : %d/%d\n",
            median(g_fini), maximum(g_fini), SEUIL, count(<(SEUIL), g_fini), length(g_fini))
    m = Dict{String,Int}(); for r in lignes.exit_reason; m[r] = get(m, r, 0) + 1; end
    println("motifs de sortie : ", m)
    flush(stdout)
end
