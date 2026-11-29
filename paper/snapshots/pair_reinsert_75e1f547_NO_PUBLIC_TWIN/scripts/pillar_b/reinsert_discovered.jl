# ─────────────────────────────────────────────────────────────────────────────
# reinsert_discovered.jl — UNE FORME DÉCOUVERTE REVIENT DANS LE MODÈLE, ET LE BIC DÉCIDE.
#
# CE QUE FAIT CE SCRIPT. La couche de découverte (couloir O) apprend un réseau sur les EBE de B,
# distille sa sortie en une expression par PySR, et écrit par sujet la valeur de cette expression
# (`z_i` dans `NNPYSR_Z_<P>.csv`) plus le nombre de constantes qu'elle a ajustées (`k_constants`
# dans le JSON). Ce script la RÉINSÈRE comme covariable sur le paramètre P, ajuste, et compare au
# modèle sans elle.
#
# POURQUOI LE LIEN EST EXP-LINÉAIRE ET PAS AUTRE CHOSE. Les covariables entrent
# MULTIPLICATIVEMENT sur l'échelle log : `φ_p = θ_p · exp(Σ βₖ zₖ)`. Une expression découverte est
# donc réinsérable LIBREMENT sous cette forme — `θ_P · exp(β · z_i)` — parce que c'est exactement la
# place qu'une covariable occupe déjà. Une forme en `θ·(1 + a·z)` ne l'est PAS : elle demanderait de
# changer le lien du modèle, et la linéariser en silence rendrait un β qui ne veut pas dire ce que
# son nom dit. Ce script REFUSE une forme qui n'est pas réinsérable, au lieu de l'approcher.
#
# ⚠️ ET LE BIC N'EST HONNÊTE QUE SI LES CONSTANTES SONT FACTURÉES. Une expression PySR a ajusté ses
# constantes SUR CES DONNÉES. Ne compter que le β du lien offrirait à la découverte tous ses degrés
# de liberté gratuitement : on comparerait un modèle à UN paramètre de plus à un modèle qui en a
# réellement k+1, et le ΔBIC la retiendrait par construction. `extra_bic_params=k_constants` le
# facture (`test/bic_charge_constantes.jl` mesure la charge à 1e-6 près).
#
# ⚠️ LE z EST CENTRÉ, et ce n'est pas cosmétique : sans centrage, θ_P absorbe la moyenne de z et ne
# se compare plus au θ_P du modèle de base. Le centre est CONSIGNÉ (`center`), sans quoi β ne se
# simule pas sur un patient nouveau — même raison que `center`/`scale`/`reference` pour les autres
# formes. L'échelle est laissée à 1 : elle ne change que l'unité de β.
#
# CE QU'IL NE FAIT PAS. Il ne découvre rien, ne réestime aucune constante de l'expression, et ne
# départage pas deux expressions. Il répond à UNE question : « ce z, réinséré sur P, améliore-t-il le
# modèle d'assez pour payer ses k+1 paramètres ? »
#
# Usage :
#   julia --project=<pillar_B_appjp/julia> scripts/pillar_b/reinsert_discovered.jl \
#       <run_dir> <param> <nnpysr_dir> [--write]
# Sans `--write`, rien n'est modifié : le script rend la décision et le ΔBIC.
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────
using CSV, DataFrames, JSON3, Printf, Statistics

const HERE = @__DIR__
const RACINE = normpath(get(ENV, "PKDT_B_REPO_RACINE", joinpath(HERE, "..", "..")))
isdir(joinpath(RACINE, "pillars")) || error(
    "racine du dépôt introuvable : « $RACINE » ne contient pas `pillars/`. Depuis une copie figée, " *
    "déclarer `PKDT_B_REPO_RACINE=/chemin/du/depot`.")
include(normpath(joinpath(RACINE, "pillars", "pillar_B_appjp", "julia", "src", "pillar_b.jl")))

length(ARGS) >= 3 || error("usage : reinsert_discovered.jl <run_dir> <param> <nnpysr_dir> [--write]")
const RUN = ARGS[1]
const PARAM = uppercase(strip(ARGS[2]))
const NNDIR = ARGS[3]
const ECRIRE = "--write" in ARGS

# ── 1. L'ÉTAT, ET LE MODÈLE QU'IL DÉCRIT ──────────────────────────────────────────────────────────
etat_f = joinpath(RUN, "model_state.json")
isfile(etat_f) || error("état absent : $etat_f")
st = JSON3.read(read(etat_f, String))
println("état : ", etat_f); flush(stdout)   # identifie le run AVANT le chargement :
# si le script meurt en chargeant, c'est la seule ligne qui dit SUR QUOI il mourait.
@printf("  structure %s · %d covariable(s) · OFV %.4f · BIC %.4f\n",
        st.structure, length(st.covariates), st.ofv, st.bic)

# ⚠️ Même garde que `export_ebe.jl` : la longueur de la chaîne de transit vient de
# l'ENVIRONNEMENT et 52 états sur 53 ne la consignent pas. Reconstruire sous une autre chaîne, c'est
# comparer deux modèles d'absorption différents — 305 points d'OFV mesurés le 2026-10-11.
const STRUCT_ETAT = String(st.structure)
const _K_ETAT = (haskey(st, :n_transit) && st.n_transit isa Integer) ? Int(st.n_transit) : 0
const _K_ENV = tryparse(Int, get(ENV, "PKDT_B_N_TRANSIT", ""))
const STRUCTURE = begin
    if !occursin("transit", STRUCT_ETAT) || occursin(r"_n\d+$", STRUCT_ETAT)
        STRUCT_ETAT
    else
        k = _K_ETAT > 0 ? _K_ETAT : (_K_ENV === nothing ? 0 : _K_ENV)
        k > 0 || error("CHAÎNE DE TRANSIT NON DÉCLARÉE pour « $STRUCT_ETAT » : déclarer " *
                       "`PKDT_B_N_TRANSIT=<k>`. Reconstruire sous le défaut a coûté 305 points " *
                       "d'OFV le 2026-10-11 (job 1469001).")
        nom = "$(STRUCT_ETAT)_n$(k)"
        haskey(PK_MODELS, nom) || error("variante « $nom » absente du registre")
        nom
    end
end

# ── 2. CE QUE LA COUCHE DE DÉCOUVERTE A ÉCRIT ─────────────────────────────────────────────────────
z_f = joinpath(NNDIR, "NNPYSR_Z_$(PARAM).csv")
isfile(z_f) || error("colonne découverte absente : $z_f\n" *
                     "La couche de découverte écrit `NNPYSR_Z_<PARAM>.csv` avec une colonne `z_i`.")
zdf = CSV.read(z_f, DataFrame)
"z_i" in names(zdf) || error("$z_f ne porte pas de colonne `z_i` (colonnes : $(join(names(zdf), ", ")))")
_cle = "subject_id" in names(zdf) ? "subject_id" : ("ID" in names(zdf) ? "ID" : "")
isempty(_cle) && error("$z_f ne porte ni `subject_id` ni `ID` : impossible d'apparier les sujets. " *
                       "Un appariement par ORDRE serait une jointure implicite, et une ligne " *
                       "décalée ferait découvrir une forme sur les η d'un autre patient.")

meta_f = joinpath(NNDIR, "NNPYSR_$(PARAM).json")
k_constants, expression, lien = 0, "", "exp_linear"
k_source = "metadata"
_est_oracle = false
if isfile(meta_f)
    md = JSON3.read(read(meta_f, String))
    k_constants = haskey(md, :k_constants) ? Int(md.k_constants) : 0
    # ── LES SUJETS QUE LA COUCHE DÉCLARE AVOIR OMIS ───────────────────────────────────────────────
    # ⚠️ UNE OMISSION DÉCLARÉE N'EST PAS UN z PARTIEL, et la différence est tout. Un z partiel SANS
    # déclaration reste REFUSÉ : un sujet sans valeur porterait implicitement z = 0, soit l'effet
    # moyen après centrage, une imputation déguisée qui atténue l'effet. Mais une omission DÉCLARÉE
    # et NOMMÉE se traite : on écarte ces sujets des DEUX ajustements, avec et sans la forme, donc
    # le ΔBIC compare deux modèles sur les MÊMES sujets.
    #
    # Le cas réel : `log(CYP + c/HT)` est indéfini pour les deux profils sans génotype CYP3A5 ([GOOD AM :
    # identifiants retirés], 26 lignes vides dans le jeu source). Refuser la candidate entière pour deux
    # sujets sur 186 serait disproportionné ; les imputer serait faux ; les écarter en le DISANT est
    # la seule des trois qui se défende.
    _omis = haskey(md, :subjects_without_z) ? String[string(x) for x in md.subjects_without_z] : String[]

    expression = haskey(md, :expression) ? String(md.expression) : ""
    lien = haskey(md, :link) ? String(md.link) : "exp_linear"
    global _est_oracle = haskey(md, :oracle) && md.oracle === true
else
    # ⚠️ ON REFUSE, ON N'AVERTIT PAS. Prendre `k_constants = 0` faute de métadonnées est exactement
    # la SOUS-FACTURATION qui fait gagner une découverte par comptabilité : l'expression entre avec
    # un seul paramètre facturé alors qu'elle en porte k+1, et le ΔBIC la retient. Un avertissement
    # dans un journal de mille lignes ne protège personne — il se perd, et la décision reste prise.
    # (Demande du couloir O, 2026-10-11, et il a raison : c'est la même classe que les traces qui
    # annoncent avant d'agir.)
    #
    # Le cas légitime d'une expression SANS constante ajustée existe, et il se DÉCLARE :
    # `--k-constants 0`. Déclaré, il est tracé dans la sortie, donc relisible.
    _kd = findfirst(==("--k-constants"), ARGS)
    _kd === nothing && error(
        "MÉTADONNÉES ABSENTES : $meta_f\n" *
        "La couche de découverte écrit `NNPYSR_<PARAM>.json` avec `k_constants`, `expression` et " *
        "`link`. Sans ce fichier, le nombre de constantes ajustées est INCONNU, et le prendre à 0 " *
        "sous-facturerait l'expression au BIC : elle entrerait avec un paramètre facturé alors " *
        "qu'elle en porte k+1, et le ΔBIC la retiendrait par comptabilité.\n" *
        "Si l'expression n'a VRAIMENT aucune constante ajustée, le déclarer : `--k-constants 0`. " *
        "La déclaration est tracée dans la sortie (`k_constants_source`).")
    _kd < length(ARGS) || error("`--k-constants` attend une valeur")
    _kv = tryparse(Int, ARGS[_kd + 1])
    _kv === nothing && error("`--k-constants $(ARGS[_kd + 1])` n'est pas un entier")
    k_constants = _kv
    k_constants >= 0 || error("`--k-constants` doit être ≥ 0 : une charge négative créditerait " *
                              "le BIC, qui cesserait d'être un critère")
    k_source = "operator_declared_no_metadata"
    @printf("⚠️  k_constants = %d DÉCLARÉ par l'opérateur (métadonnées absentes) — tracé dans la sortie\n",
            k_constants)
end
# ⚠️ ON REFUSE UN LIEN QU'ON NE SAIT PAS RÉINSÉRER, au lieu de l'approcher.
lien == "exp_linear" || error(
    "lien « $lien » non réinsérable. Les covariables entrent multiplicativement sur l'échelle log " *
    "(`φ_p = θ_p·exp(Σ βₖ zₖ)`), donc seule une forme exp-linéaire se réinsère LIBREMENT. " *
    "Linéariser « $lien » en silence rendrait un β qui ne veut pas dire ce que son nom dit.")
@printf("découverte : %d constante(s) ajustée(s) · lien %s%s\n", k_constants, lien,
        isempty(expression) ? "" : "\n  expression : $expression")

# ── 3. LES SUJETS, ET L'APPARIEMENT EXPLICITE ─────────────────────────────────────────────────────
isfile(String(st.dataset)) || error("jeu absent : $(st.dataset)")
df = CSV.read(String(st.dataset), DataFrame)
subjects, kept_ids = load_subjects(df)
rows = _m3_subject_rows(df, kept_ids)
zmap = Dict{String,Float64}()
for r in eachrow(zdf)
    v = r.z_i
    v === missing && continue
    x = v isa Real ? Float64(v) : something(tryparse(Float64, strip(string(v))), NaN)
    isfinite(x) || continue
    zmap[string(r[_cle])] = x
end
# Un z non fini vaut une absence : la colonne peut porter une cellule vide, un NaN, un Inf.
for (k, v) in collect(zmap)
    isfinite(v) || delete!(zmap, k)
end
manquants = [id for id in String.(kept_ids) if !haskey(zmap, id)]
# Les sujets DÉCLARÉS omis sont écartés ; ceux qui manquent SANS être déclarés font toujours refuser.
JEU_POUR_LE_MOTEUR = String(st.dataset)   # remplacé par un jeu filtré si des sujets sont omis
const OMIS = intersect(Set(_omis), Set(manquants))
_non_declares = setdiff(Set(manquants), OMIS)
isempty(_non_declares) || error(
    "$(length(_non_declares)) sujet(s) du modèle n'ont pas de `z_i` SANS être déclarés : " *
    "$(join(first(sort(collect(_non_declares)), 5), ", "))…\n" *
    "Un z partiel non déclaré ne se réinsère pas : les sujets sans valeur porteraient " *
    "implicitement z = 0, c'est-à-dire l'effet moyen après centrage, ce qui est une imputation " *
    "déguisée qui ATTÉNUE l'effet et le rend plus facile à retenir.\n" *
    "Une omission se DÉCLARE dans `NNPYSR_<P>.json` (`subjects_without_z`) : déclarée, elle est " *
    "écartée des DEUX ajustements et tracée dans la sortie.")
if !isempty(OMIS)
    _garde = [!(id in OMIS) for id in String.(kept_ids)]
    subjects = subjects[_garde]
    kept_ids = kept_ids[_garde]
    rows = _m3_subject_rows(df, kept_ids)
    @printf("⚠️  %d sujet(s) DÉCLARÉS omis par la couche, écartés des DEUX ajustements : %s\n",
            length(OMIS), join(sort(collect(OMIS)), ", "))
    @printf("    %d sujets retenus. ⚠️ Le BIC de cette réinsertion n'est PAS comparable à celui d'une candidate ajustée sur un autre effectif.\n", length(kept_ids))
    flush(stdout)
    # ⚠️ FILTRER `subjects` NE SUFFIT PAS : le moteur RELIT LE FICHIER. `source_dataset` est passé
    # délibérément — M2 et M3+ relisent le fichier plutôt que le régime résumé (`m2_structure.jl`,
    # 2026-10-02 : sans cela la décision de structure se prenait sur un résumé, et l'égalité
    # vancomycine de 3,1 points devenait 23,9). Conséquence mesurée ici : les sujets écartés en
    # mémoire revenaient par la relecture, et le moteur levait « Subject 1 is missing covariate WT ».
    #
    # On écrit donc un jeu FILTRÉ et on le passe à sa place. Le fichier d'origine n'est pas touché.
    _jeu_filtre = joinpath(mktempdir(), "sans_omis_" * basename(String(st.dataset)))
    _dff = CSV.read(String(st.dataset), DataFrame)
    _idcol = "ID" in names(_dff) ? "ID" : first(names(_dff))
    _avant = nrow(_dff)
    _dff = _dff[[!(string(x) in OMIS) for x in _dff[!, _idcol]], :]
    CSV.write(_jeu_filtre, _dff)
    @printf("    jeu filtré écrit : %d lignes sur %d (le fichier d'origine n'est pas touché)\n",
            nrow(_dff), _avant)
    global JEU_POUR_LE_MOTEUR = _jeu_filtre
end
z_brut = [zmap[id] for id in String.(kept_ids)]
std(z_brut) > 1e-10 || error("`z_i` est constant sur les $(length(kept_ids)) sujets : il ne porte " *
                             "aucune information et son β ne serait pas identifiable.")
# Centré, échelle 1 : voir l'en-tête.
const Z_CENTRE = mean(z_brut)
z = z_brut .- Z_CENTRE
@printf("z sur %d sujets : centre %.6g · écart-type %.6g · étendue [%.6g, %.6g]\n",
        length(z), Z_CENTRE, std(z), minimum(z), maximum(z))

# ── 4. LES DEUX AJUSTEMENTS, AU MÊME POINT ET AVEC LES MÊMES OPTIONS ──────────────────────────────
const NOM_COV = "NNPYSR_$(PARAM)"
cov_cols = candidate_covariate_columns(df, rows)
transformed, _ = _m3_transformed_covariates(rows, cov_cols)
transformed[NOM_COV] = (z=Vector{Float64}(z), kind="discovered_nn_pysr",
                        center=Z_CENTRE, scale=1.0)

effets_base = CovariateEffect[]
for c in st.covariates
    e = CovariateEffect(covariate=String(c.covariate), parameter=String(c.parameter),
                        shape=String(c.shape), beta=Float64(c.beta), source=String(c.source))
    _m3_pose_reference!(e, transformed)
    push!(effets_base, e)
end
effet_nouveau = CovariateEffect(covariate=NOM_COV, parameter=PARAM, shape="exp",
                                source="discovered_nn_pysr", k_constants=k_constants,
                                expression=expression, center=Z_CENTRE, scale=1.0)
effets_avec = vcat(effets_base, [effet_nouveau])

init = Dict{String,Float64}(String(n) => Float64(v) for (n, v) in zip(st.param_names, st.theta))
for (i, n) in enumerate(st.param_names)
    i <= length(st.omega) && (init["OM2_$(n)"] = Float64(st.omega[i]))
end
init["SIGMA_PROP"] = Float64(st.sigma_prop); init["SIGMA_ADD"] = Float64(st.sigma_add)
# ⚠️ LES β DÉJÀ AU MODÈLE FONT PARTIE DU POINT DE DÉPART. Les omettre faisait partir les
# covariables existantes de ZÉRO dans les DEUX bras : le ΔBIC restait valable, puisque la
# comparaison reste à l'identique, mais les deux ajustements partaient plus loin de l'optimum que
# le point déclaré, pour rien. (Les chiffres ABSOLUS de la mesure appariée du 2026-10-11 viennent
# de la version sans ces β ; ses ΔBIC, eux, comparaient bien deux bras partis du même endroit.)
for c in st.covariates
    init["$(c.covariate)_on_$(c.parameter)"] = Float64(c.beta)
end
mask = Vector{Bool}(st.iiv_mask)
# ── LA GRAINE EST LA MÊME POUR LES DEUX BRAS, ET C'EST LE POINT ──────────────────────────────────
# `opts` est partagé par `ajuste`, donc le bras AVEC et le bras SANS tirent la même graine : le
# ΔBIC est APPARIÉ par construction. Un ΔBIC dont les deux bras ne partageraient pas la graine
# mélangerait l'effet de la forme et le bruit d'exécution (2,10 points d'écart-type sur ces jeux,
# mis en commun sur 24 ddl) — c'est-à-dire du même ordre que bien des ΔBIC qu'on veut lire.
# `--seed <n>` fait varier LES DEUX ENSEMBLE, pour rejouer une décision limite sur plusieurs
# graines et prendre le verdict sur la MÉDIANE des ΔBIC appariés.
# ⚠️ Écrit sans `something(tryparse(…), error(…))` : cette forme évalue son second argument dans
# TOUS les cas, donc elle lève même quand la valeur est bonne. Elle a déjà coûté `--k-constants`.
const GRAINE = let i = findfirst(==("--seed"), ARGS)
    if i === nothing
        2026
    else
        i < length(ARGS) || error("`--seed` attend une valeur")
        local v = tryparse(Int, ARGS[i + 1])
        v === nothing && error("`--seed $(ARGS[i + 1])` n'est pas un entier")
        v
    end
end
GRAINE == 2026 || @printf("⚠️ graine NON PAR DÉFAUT : %d (défaut 2026) — les deux bras la partagent\n", GRAINE)
opts = default_saem_options(n_burnin=Int(st.n_burnin), n_conv=Int(st.n_conv), n_se=0,
                            seed=GRAINE)

function ajuste(effets, charge)
    cm = _m3_covariate_map(String.(kept_ids), transformed, effets)
    engine_fit(SaemUDEEngine(), STRUCTURE, subjects, init; opts=opts, iiv_mask=mask,
               compute_se=true, residual_error=Symbol(lowercase(String(st.residual_error))),
               covariate_effects=effets, subject_covariates=cm,
               extra_bic_params=charge,
               source_dataset=JEU_POUR_LE_MOTEUR, source_dv_scale=Float64(st.dv_scale))
end

# ⚠️ `flush` APRÈS CHAQUE ANNONCE, et c'est la SIXIÈME fois que ce motif coûte quelque chose dans
# ce pilier. Julia MÉMORISE stdout quand il n'est pas un terminal — et dans un job SLURM il ne l'est
# jamais. Les deux lignes ci-dessous annoncent chacune un ajustement qui dure des MINUTES : sans
# `flush`, le journal reste muet jusqu'à la fin de l'ajustement, et un job qu'on croit bloqué est en
# train de travailler. Un `flush` périodique ailleurs ne peut pas y suppléer : ce qui manque est la
# vidange AU MOMENT de l'annonce.
println("\n── ajustement SANS la forme découverte ──"); flush(stdout)
f_sans = ajuste(effets_base, 0)
@printf("   OFV %.4f · BIC %.4f · convergé %s\n", f_sans.ofv, f_sans.bic, f_sans.converged)
flush(stdout)
println("── ajustement AVEC la forme découverte (charge BIC : $k_constants) ──"); flush(stdout)
f_avec = ajuste(effets_avec, k_constants)
@printf("   OFV %.4f · BIC %.4f · convergé %s\n", f_avec.ofv, f_avec.bic, f_avec.converged)

# ── 5. LA DÉCISION ────────────────────────────────────────────────────────────────────────────────
dbic = f_avec.bic - f_sans.bic
dofv = f_avec.ofv - f_sans.ofv
beta = isempty(f_avec.betas) ? NaN : Float64(f_avec.betas[end])
rse = (f_avec.rse_beta === missing || isempty(f_avec.rse_beta)) ? NaN :
      Float64(f_avec.rse_beta[end])
println()
@printf("ΔOFV = %+.4f (vraisemblance seule) · ΔBIC = %+.4f (vraisemblance ET %d+1 paramètres)\n",
        dofv, dbic, k_constants)
@printf("β = %+.6g · RSE %.1f %%\n", beta, rse)
# ── CE QUE LA COMPARAISON PEUT RÉSOUDRE, ET QUI N'EST PAS ZÉRO ────────────────────────────────────
# ⚠️ UN ΔOFV POSITIF EST UNE INFORMATION SUR LE BRUIT, PAS SUR LE MODÈLE. Ajouter un paramètre ne
# peut pas DÉGRADER la vraisemblance à l'optimum : si elle se dégrade, les deux ajustements ne sont
# pas au même optimum, et l'écart mesure la stochasticité du SAEM entre deux exécutions
# indépendantes. Mesuré sur le leurre warfarine le 2026-10-11 : ΔOFV = +4,00 alors que le z était du
# bruit pur — donc sur ce jeu la comparaison ne résout RIEN de plus fin que ~4 points.
#
# Un ΔBIC dont la VALEUR ABSOLUE est inférieure à ce bruit n'est donc pas une décision, et le dire
# est le minimum : c'est la même règle que `BIC_TIE_TOL` pour les structures, appliquée ici à la
# source de bruit qu'on peut mesurer sans run supplémentaire.
bruit_apparent = max(0.0, dofv)
if bruit_apparent > 0
    @printf("⚠️  ΔOFV POSITIF (%+.4f) : ajouter un paramètre a DÉGRADÉ la vraisemblance, ce qui est impossible à l'optimum. Les deux ajustements ne sont pas au même optimum, et la comparaison ne résout rien de plus fin que ~%.1f points de BIC.\n",
            dofv, bruit_apparent)
end
indecidable = isfinite(dbic) && abs(dbic) < bruit_apparent
if indecidable
    @printf("⚠️  |ΔBIC| = %.4f est INFÉRIEUR à ce bruit : la décision ci-dessous n'est pas tranchée par les données, elle est tirée au sort par la graine. À rejouer sur plusieurs graines avant d'en rien conclure.\n",
            abs(dbic))
end

# ── CE QUI DÉCIDE, ET CE QUI N'EN A PAS LE DROIT ──────────────────────────────────────────────────
# Le BIC décide, et aucun seuil n'est relaxé : un ΔBIC négatif retient, un positif écarte.
#
# ⚠️ MAIS PAS `converged`, ET J'AVAIS FAIT L'ERREUR ICI APRÈS L'AVOIR CORRIGÉE AILLEURS LE MATIN
# MÊME. `converged` vaut vrai si et seulement si la règle d'arrêt a tiré ET la marginale est finie
# ET Michaelis-Menten est identifié ET aucun paramètre ne bute : son complément mélange « allé au
# bout de son budget » avec trois échecs distincts. Et la règle d'arrêt compare des VARIATIONS
# ENTRE ITÉRATIONS, donc avec γ = 1/it elle tire par arithmétique — un ajustement qui paie tout son
# budget, strictement mieux conduit, est marqué non convergé.
#
# Mesuré ici : le CONTRÔLE POSITIF (z = η_CL, le β vrai valant 1,0) rend β = 1,0266 avec RSE 3,7 %
# et ΔBIC = −81,22, et `converged` est FAUX. Mon ancienne règle l'ÉCARTAIT — elle rejetait une forme
# dont le coefficient est juste à 2,7 % près et qui gagne 81 points de BIC, parce qu'une boucle
# avait payé son budget au lieu de s'arrêter tôt.
#
# On lit donc `bic_interpretable`, les trois faits qui disent si le BIC VEUT DIRE quelque chose, et
# qui laissent « la règle a tiré » dehors. Absent, on retombe sur `converged` en le DISANT.
_d_avec = try f_avec.native.diagnostics catch; nothing end
_bi = (_d_avec isa AbstractDict && get(_d_avec, "bic_interpretable", nothing) isa Bool) ?
      Bool(_d_avec["bic_interpretable"]) : nothing
utilisable = _bi === nothing ? Bool(f_avec.converged) : _bi
_base_utilisable = _bi === nothing ? "converged (repli : `bic_interpretable` absent)" :
                   "bic_interpretable"
retenu = isfinite(dbic) && dbic < 0 && utilisable
if retenu
    println("✅ RETENUE : le ΔBIC est négatif APRÈS facturation des $k_constants constante(s).")
    flush(stdout)
else
    if !utilisable
        @printf("⛔ ÉCARTÉE : le BIC de l'ajustement avec la forme n'est pas interprétable (base : %s).\n",
            _base_utilisable)
    else
        @printf("⛔ ÉCARTÉE : ΔBIC = %+.4f ≥ 0 — la forme n'améliore pas assez pour payer ses %d+1 paramètres.\n",
                dbic, k_constants)
    end
end
# ⚠️ Le chiffre qui dit si la facturation a changé la décision : sans elle, aurait-on retenu ?
dbic_sans_charge = dbic - k_constants * log(max(sum(length(x.times) for x in subjects), 1))
# ⚠️ Ce message ne doit tirer que si c'est LA FACTURATION qui a changé la décision — pas la
# convergence, ni quoi que ce soit d'autre. Comparé à `retenu` tout court, il annonçait « la
# facturation a changé la décision » sur un cas écarté pour non-convergence, ce qui était faux et
# aurait fait soupçonner la charge.
if k_constants > 0 && utilisable && (dbic_sans_charge < 0) != (dbic < 0)
    @printf("⚠️  LA FACTURATION A CHANGÉ LA DÉCISION : sans elle, ΔBIC aurait valu %+.4f, donc « %s ». C'est exactement ce que la charge est là pour empêcher.\n",
            dbic_sans_charge, dbic_sans_charge < 0 ? "retenue" : "écartée")
end

sortie = Dict{String,Any}(
  "graine" => GRAINE,
  "format" => "NNPYSR_REINSERTION v1", "parameter" => PARAM, "covariate" => NOM_COV,
  # Le dossier de la candidate et l'état jugés : un verdict déplacé ou recopié reste attribuable, et
  # une notation qui lit le mauvais fichier s'en aperçoit au lieu de le compter.
  "candidate_dir" => NNDIR, "run_dir" => RUN, "etat" => etat_f,
  "structure" => STRUCTURE, "structure_declaree_par_l_etat" => STRUCT_ETAT,
  "link" => lien, "expression" => expression, "k_constants" => k_constants,
  # D'où vient le nombre de constantes facturées : du fichier de la couche de découverte, ou d'une
  # déclaration de l'opérateur faute de fichier. Les deux sont acceptables ; les confondre ne l'est
  # pas, car une déclaration humaine n'a pas la même autorité qu'une mesure.
  "k_constants_source" => k_source,
  # ⚠️ UN ORACLE SE NOMME. Quand la candidate déclare `oracle: true`, la sortie le REPORTE : son
  # `bic_avec` est un PLAFOND D'INTERPRÉTATION — ce qu'atteindrait une découverte parfaite — et non
  # le résultat d'une méthode. Il est INDISPONIBLE À LA COUCHE PAR CONSTRUCTION, puisqu'il vient du
  # fichier de vérité. Confondu avec un concurrent, il transformerait un plafond en défaite.
  "oracle" => _est_oracle,
  "oracle_note" => _est_oracle ?
      ("plafond d'interpretation : z issu du fichier de VERITE, indisponible a la couche de " *
       "decouverte par construction. k_constants = 0 parce que la forme vraie est CONNUE et n'a " *
       "rien ajuste. Ne jamais lire ce BIC comme le resultat d'une methode.") : nothing,
  "z_center" => Z_CENTRE, "z_scale" => 1.0, "n_subjects" => length(kept_ids),
  # ⚠️ L'EFFECTIF EST DÉCLARÉ, ET LA RÉSERVE AVEC LUI. Deux candidates ajustées sur des effectifs
  # DIFFÉRENTS ont des BIC non comparables entre elles : la pénalité est k·log(nobs), et nobs
  # change. Chaque candidate ne se compare qu'à SA référence, ajustée sur les mêmes sujets.
  "n_subjects_omitted" => length(OMIS),
  "subjects_omitted" => sort(collect(OMIS)),
  "bic_comparable_a" => ("uniquement a une reference ajustee sur les MEMES " *
                         "$(length(kept_ids)) sujets ; un BIC issu d'un autre effectif ne se " *
                         "compare pas, la penalite etant k*log(nobs)"),
  "ofv_sans" => f_sans.ofv, "ofv_avec" => f_avec.ofv, "delta_ofv" => dofv,
  "bic_sans" => f_sans.bic, "bic_avec" => f_avec.bic, "delta_bic" => dbic,
  "delta_bic_si_constantes_non_facturees" => dbic_sans_charge,
  "beta" => beta, "beta_rse_pct" => rse,
  "converged_sans" => f_sans.converged, "converged_avec" => f_avec.converged,
  # Sur quelle base l'utilisabilité a été jugée : `bic_interpretable` ou le repli `converged`. Les
  # confondre ferait lire un rejet par règle d'arrêt comme un rejet par vraisemblance.
  "base_utilisable" => _base_utilisable, "bic_interpretable_avec" => _bi,
  "retenue" => retenu, "ecrit_dans_l_etat" => false,
  # Le bruit que la comparaison ne peut pas descendre, mesuré sans run supplémentaire : un ΔOFV
  # positif ne peut venir que de la stochasticité du SAEM entre deux exécutions.
  "bruit_apparent_ofv" => bruit_apparent, "decision_indecidable" => indecidable,
  "clinical_use" => false, "research_poc_only" => true)

if ECRIRE && retenu
    effet_nouveau.beta = beta; effet_nouveau.rse_pct = rse; effet_nouveau.delta_bic = dbic
    st2 = load_state(etat_f)
    push!(st2.covariates, effet_nouveau)
    st2.theta = copy(f_avec.theta); st2.omega = copy(f_avec.omega)
    st2.bic = f_avec.bic; st2.ofv = f_avec.ofv; st2.converged = f_avec.converged
    record!(st2, "M6b", "forme découverte RETENUE sur $PARAM (ΔBIC $(round(dbic, digits=2)), " *
            "$k_constants constante(s) facturée(s))", "bic"; delta_bic=round(dbic, digits=2),
            details=Dict{String,Any}("expression" => expression, "k_constants" => k_constants,
                                     "source" => "discovered_nn_pysr", "z_center" => Z_CENTRE))
    save_state(st2)
    sortie["ecrit_dans_l_etat"] = true
    println("état mis à jour : ", etat_f)
    flush(stdout)
elseif ECRIRE
    println("`--write` demandé mais la forme est ÉCARTÉE : l'état n'est pas touché.")
    flush(stdout)
else
    println("(`--write` absent : rien n'a été modifié)")
    flush(stdout)
end

# ── LE VERDICT VA À CÔTÉ DE LA CANDIDATE QU'IL JUGE ──────────────────────────────────────────────
# ⚠️ Il allait dans le répertoire du RUN, sous un nom FIXE. Avec 2 à 4 candidates par jeu — ce que la
# chaîne F1 produit — chaque réinsertion ÉCRASAIT la précédente, et plus rien ne disait quelle
# expression avait donné quel ΔBIC. Le couloir O l'a vu en écrivant la notation, avant les 80 jeux ;
# c'est le genre de collision qu'on ne découvre autrement qu'en relisant des verdicts qui ne
# concordent plus avec leurs expressions.
#
# Le verdict APPARTIENT à la candidate : il est écrit dans SON dossier (`cand_<i>/`, `transfer_<i>/`),
# où la notation le lit. `--out` surcharge pour un usage hors chaîne.
const F_OUT = let i = findfirst(==("--out"), ARGS)
    (i !== nothing && i < length(ARGS)) ? ARGS[i + 1] :
        joinpath(NNDIR, "NNPYSR_REINSERTION_$(PARAM).json")
end
f_out = F_OUT
# ⚠️ ÉCRITURE ATOMIQUE (course A7). `open(f_out, "w")` TRONQUE d'abord et remplit ensuite : un
# lecteur qui arrive entre les deux lit un JSON vide ou coupé, et la notation conclut « verdict
# absent » sur une candidate qui en a un. Le fichier temporaire est dans le MÊME répertoire, parce
# qu'un `mv` n'est atomique que sur un même système de fichiers — /tmp n'en est pas un ici.
let tmp = f_out * ".tmp." * string(getpid())
    open(tmp, "w") do io; JSON3.pretty(io, sortie); write(io, "\n") end
    mv(tmp, f_out; force=true)
end
println("écrit : ", f_out)

# ── 6. RÉFÉRENCES APPARIÉES — option `--references C1,C2,…`, HORS DÉFAUT ──────────────────────────
# Relecture externe v1.6.8, réserve 2 (PREENREGISTREMENT_paire_appariee_2026-11-12) : la meilleure
# forme fixe UNIQUE (R1) et la meilleure PAIRE (R2 = R1 + le meilleur second effet sur une AUTRE
# covariable) sont ajustées par CE processus, APRÈS les deux bras ci-dessus et sans rien leur changer,
# au MÊME point (θ de l'état), avec les MÊMES `opts` (budget, graine), le MÊME masque, la MÊME erreur
# résiduelle, les MÊMES sujets (`JEU_POUR_LE_MOTEUR`) et `compute_se` comme eux. Deux différences,
# voulues : la forme fixe est APPLIQUÉE par la carte de M6 (`_covariate_map_for_effects`), parce que
# `_m3_covariate_map` ignore `shape` (défaut F1 du 2026-10-12) ; et une forme fixe n'a aucune
# constante à facturer (`extra_bic_params = 0`). Sans l'option, aucune ligne de ce bloc ne s'exécute
# et la sortie ci-dessus est celle du chemin publié.
# ⚠️ R2 EMBOÎTE R1 (β₂ = 0 rend R1) : son OFV ne peut pas dépasser celui de R1 à l'optimum. Chaque
# ajustement à deux effets porte donc un contrôle de convergence gratuit, écrit dans la sortie.
const REFS = let i = findfirst(==("--references"), ARGS)
    i === nothing ? String[] :
    i < length(ARGS) ? [String(strip(c)) for c in split(ARGS[i + 1], ",") if !isempty(strip(c))] :
    error("`--references` attend une liste de covariables, ex. WT,HT_M,SEX")
end
if !isempty(REFS)
    isempty(effets_base) || error("`--references` : l'état porte déjà des covariables ; la référence " *
                                  "appariée part d'une base SANS covariable, comme REF_FIXED et f3")
    _residu = Symbol(lowercase(String(st.residual_error)))
    function _ajuste_formes(es::Vector{Tuple{String,String}})
        effets = [CovariateEffect(covariate=c, parameter=PARAM, shape=s, source="reference_appariee")
                  for (c, s) in es]
        cm_fix = _covariate_map_for_effects(df, String.(kept_ids), effets; context="référence appariée")
        @printf("   %-34s", join(["$(c)/$(s)" for (c, s) in es], " + ")); flush(stdout)
        f = try
            engine_fit(SaemUDEEngine(), STRUCTURE, subjects, init; opts=opts, iiv_mask=mask,
                       compute_se=true, residual_error=_residu,
                       covariate_effects=effets, subject_covariates=cm_fix,
                       extra_bic_params=0,
                       source_dataset=JEU_POUR_LE_MOTEUR, source_dv_scale=Float64(st.dv_scale))
        catch err
            println(" exception : ", first(sprint(showerror, err), 120)); flush(stdout); nothing
        end
        r = Dict{String,Any}("effets" => [Dict("covariate" => c, "shape" => s) for (c, s) in es])
        if f === nothing || !isfinite(f.bic)
            r["bic"] = nothing; r["note"] = "ajustement en échec ou BIC non fini"
            println(" —"); flush(stdout)
            return r
        end
        d = try f.native.diagnostics catch; nothing end
        r["bic"] = f.bic; r["ofv"] = f.ofv; r["converged"] = f.converged
        r["bic_interpretable"] = (d isa AbstractDict && get(d, "bic_interpretable", nothing) isa Bool) ?
                                 Bool(d["bic_interpretable"]) : nothing
        r["betas"] = collect(Float64, f.betas)
        @printf(" BIC %10.4f · OFV %10.4f\n", f.bic, f.ofv); flush(stdout)
        return r
    end
    _valide(r) = r["bic"] !== nothing && get(r, "bic_interpretable", true) !== false
    _meilleur(rs) = (v = filter(_valide, rs); isempty(v) ? nothing : v[argmin([x["bic"] for x in v])])
    simples = Tuple{String,String}[]
    for c in REFS
        haskey(transformed, c) || error("`--references` : covariable $c absente ou constante")
        for s in _m6_shape_candidates(col_as_float(rows, c), copy(M6_DEFAULT_SHAPES))
            push!(simples, (c, s))
        end
    end
    # Le NOMBRE D'AJUSTEMENTS, lu ici et imprimé AVANT le premier (relecture de Pilier B, 12/11) : R1 en
    # paie un par forme unique ; R2 un par forme des AUTRES covariables que celle de R1, donc au plus
    # le total moins les formes de la covariable qui en a le moins.
    _n_formes = Dict(c => count(p -> p[1] == c, simples) for c in REFS)
    n_r1 = length(simples)
    n_r2_max = n_r1 - minimum(values(_n_formes))
    @printf("\n── références appariées : %d ajustement(s) pour R1, au plus %d pour R2 (total ≤ %d), sur %s ──\n",
            n_r1, n_r2_max, n_r1 + n_r2_max, join(REFS, ", "))
    flush(stdout)
    essais_r1 = [_ajuste_formes([p]) for p in simples]
    r1 = _meilleur(essais_r1)
    essais_r2 = Dict{String,Any}[]
    if r1 !== nothing
        c1, s1 = String(r1["effets"][1]["covariate"]), String(r1["effets"][1]["shape"])
        @printf("── R2 : R1 (%s/%s) + un second effet sur une autre covariable : %d ajustement(s) ──\n",
                c1, s1, n_r1 - _n_formes[c1]); flush(stdout)
        for (c, s) in simples
            c == c1 && continue
            r = _ajuste_formes([(c1, s1), (c, s)])
            # Contrôle d'emboîtement : un OFV au-dessus de celui de R1 dit que l'un des deux n'est pas
            # à l'optimum, et l'écart en donne l'ordre de grandeur.
            r["ofv_moins_ofv_R1"] = r["bic"] === nothing ? nothing : r["ofv"] - r1["ofv"]
            push!(essais_r2, r)
        end
    end
    r2 = _meilleur(essais_r2)
    viol = [x for x in essais_r2 if x["bic"] !== nothing && x["ofv_moins_ofv_R1"] > 0]
    refs_out = Dict{String,Any}(
      "format" => "REFERENCES_APPARIEES v1", "parameter" => PARAM, "covariables" => REFS,
      "graine" => GRAINE, "budget" => [Int(st.n_burnin), Int(st.n_conv)],
      "depart" => "theta de l'etat (comme les bras sans et avec)", "residual_error" => String(_residu),
      "n_subjects" => length(kept_ids), "jeu_pour_le_moteur" => JEU_POUR_LE_MOTEUR,
      "expression" => Dict("bic_avec" => f_avec.bic, "ofv_avec" => f_avec.ofv, "bic_sans" => f_sans.bic,
                           "ofv_sans" => f_sans.ofv, "k_constants" => k_constants, "expression" => expression),
      "n_ajustements" => Dict("R1" => n_r1, "R2" => length(essais_r2), "R2_annonce_au_plus" => n_r2_max),
      "essais_R1" => essais_r1, "R1" => r1, "essais_R2" => essais_r2, "R2" => r2,
      "delta_expression_moins_R1" => r1 === nothing ? nothing : f_avec.bic - r1["bic"],
      "delta_expression_moins_R2" => r2 === nothing ? nothing : f_avec.bic - r2["bic"],
      "controle_emboitement" => Dict("n_paires" => count(x -> x["bic"] !== nothing, essais_r2),
                                     "n_ofv_au_dessus_de_R1" => length(viol),
                                     "pire_ecart" => isempty(viol) ? 0.0 : maximum(x["ofv_moins_ofv_R1"] for x in viol)),
      "selection_non_facturee" => true, "clinical_use" => false, "research_poc_only" => true)
    f_refs = joinpath(NNDIR, "REFERENCES_APPARIEES_$(PARAM).json")
    let tmp = f_refs * ".tmp." * string(getpid())
        open(tmp, "w") do io; JSON3.pretty(io, refs_out); write(io, "\n") end
        mv(tmp, f_refs; force=true)
    end
    println("écrit : ", f_refs)
end
