# ─────────────────────────────────────────────────────────────────────────────
# diagnostics_appliques.jl — LE POINT UNIQUE par lequel un étage APPLIQUE un ajustement.
#
# POURQUOI IL A FALLU LE CRÉER, ET NON LE TROUVER. Exigence d'O (2026-10-31) : brancher la
# persistance des sorties de M9 au point unique par lequel tout étage applique un ajustement —
# celui qui remplace `s.diagnostics` — parce qu'une LISTE d'étages se fait reprendre au prochain
# réordonnancement. Mesuré le même jour : ce point N'EXISTAIT PAS. NEUF sites affectaient
# `s.diagnostics` dans six fichiers (m2:827, m3:438, m3:513, m3:1339, m4:247, m5:118, m5:547,
# m6:301, m7:277), et le constructeur commun n'était pas davantage le point : `fit_feature_row_engine`
# est AUSSI appelé pour des candidats jamais appliqués (m0:621, m4:231, m5:312, stages.jl:763), donc
# y brancher la persistance aurait écrit le dernier candidat ÉVALUÉ et non l'ajustement APPLIQUÉ.
#
# Le point unique est donc CRÉÉ ici et EXIGÉ par un témoin, au lieu d'être supposé : plus aucune
# affectation directe de `s.diagnostics` ne doit survivre hors de ce fichier.
#
# ⚠️ UNE EXCLUSION, DÉCLARÉE. `m0_base.jl:621` construit une ligne de traits qu'il range dans
# `base_fit_diagnostics` — l'ajustement de BASE de M0, délibérément distinct de l'ajustement
# courant. Il ne passe pas par ici, et le témoin le déclare plutôt que de l'oublier.
#
# CE QUE LA PERSISTANCE ÉCRIT, et pourquoi M9 ne pouvait pas le calculer. `run_m9` ne reçoit que
# l'ÉTAT, et l'état ne porte NI la table par observation, NI les estimations par sujet, NI la
# matrice de covariance des estimations — mesuré sur ses 65 clés. Ces trois objets vivent dans le
# fit (`residuals`, `individual_estimates`, `covariance_fixed`) et disparaissent avec lui. Ils sont
# donc écrits ICI, à chaque application, en ÉCRASANT les précédents : le dernier ajustement appliqué
# fait autorité, comme pour `covariate_effects` depuis L21.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

"""Les trois fichiers source que M9 compose, plus leur provenance."""
const M9_SRC_OBS = "M9_src_observations.csv"
const M9_SRC_SUJETS = "M9_src_sujets.csv"
const M9_SRC_COVARIANCE = "M9_src_covariance_fixed.csv"
const M9_SRC_ETA_LAPLACE = "M9_src_eta_laplace.csv"
const M9_SRC_PROVENANCE = "M9_src_provenance.json"
# ⚠️ CE NOM EST CELUI QUE LE CONSOMMATEUR CHERCHE DÉJÀ, et c'est pourquoi il n'est pas préfixé
# `M9_src_`. `scripts/pillar_b/rapport_run.py:62` déclare `PCVPC = "M9_pcvpc.csv"` depuis le
# 2026-10-27 et ne l'a jamais trouvé : mesuré le 2026-10-31, ZÉRO fichier de ce nom existait sur
# le disque, et le rapport nommait donc l'absence de la pièce que le propriétaire demande en
# premier. Écrire sous un nouveau nom aurait laissé cette absence en place.
const M9_PCVPC = "M9_pcvpc.csv"
const M9_PCVPC_CLASSES = "M9_pcvpc_classes.csv"
const M9_TRAJECTOIRE = "M9_trajectoire_saem.csv"

"""Le fit NATIF d'un ajustement appliqué, ou `nothing` quand il n'y en a pas d'exploitable.

`EngineFit` porte l'objet du moteur sous `native` ; un résultat LEGACY (`SAEMResultG`) est passé
directement par `m5:118`. On ne devine pas : si l'objet ne porte pas les champs attendus, la
persistance le DÉCLARE au lieu d'écrire une table vide qui se lirait comme un ajustement sans
résidus.
"""
function _m9_natif(fit)
    fit === nothing && return nothing
    if hasproperty(fit, :native) && fit.native !== nothing
        return fit.native
    end
    return fit
end

function _m9_ecrire_observations(nat, chemin::AbstractString)
    (nat !== nothing && hasproperty(nat, :residuals)) || return (0, "pas de champ `residuals`")
    lignes = nat.residuals
    isempty(lignes) && return (0, "`residuals` est vide")
    # L'écriture elle-même est dans `_m9_ecrire_lignes` : la table pcVPC écrivait la MÊME boucle,
    # et deux copies d'une boucle de sérialisation dérivent l'une de l'autre sans que rien ne le
    # dise. Les GARDES restent ici, parce qu'elles sont propres à `residuals`.
    return _m9_ecrire_lignes(lignes, chemin)
end

"""Une cellule CSV : les virgules et les guillemets sont protégés, `missing` sort VIDE et non `NA`.

Un `NA` écrit par le producteur se confondrait avec le `NA` que la règle `cwres` en double doit
produire — et ces deux absences ne veulent pas dire la même chose.
"""
function _m9_cell(v)
    v === missing && return ""
    v === nothing && return ""
    s = v isa AbstractString ? String(v) : string(v)
    (occursin(',', s) || occursin('"', s)) && return '"' * replace(s, '"' => "\"\"") * '"'
    return s
end

function _m9_ecrire_sujets(nat, chemin::AbstractString)
    (nat !== nothing && hasproperty(nat, :individual_estimates)) ||
        return (0, "pas de champ `individual_estimates`")
    est = nat.individual_estimates
    isempty(est) && return (0, "`individual_estimates` est vide")
    ids = hasproperty(nat, :subject_ids) ? String.(nat.subject_ids) : String[]
    cles = String[]
    for L in est, k in keys(L)
        String(k) in cles || push!(cles, String(k))
    end
    open(chemin, "w") do io
        println(io, join(vcat(["subject_id"], cles), ","))
        for (i, L) in enumerate(est)
            id = i <= length(ids) ? ids[i] : string(i)
            println(io, join(vcat([_m9_cell(id)], [_m9_cell(get(L, k, missing)) for k in cles]), ","))
        end
    end
    return (length(est), "")
end

"""La table pcVPC PAR OBSERVATION — les bandes, pas le résumé.

POURQUOI ELLE MANQUAIT, ET CE QU'ELLE DÉBLOQUE. Le noyau CONSTRUIT déjà ces lignes :
`_vpc_diagnostics` (SaemUDE.jl:6572) pose `pcvpc_p05`, `pcvpc_p50` et `pcvpc_p95` par observation
(lignes 6725-6729), les range dans `d["pcvpc_diagnostics"]` (10400) et les fait traverser les
diagnostics natifs (10565). Mais RIEN ne les écrivait : seul le RÉSUMÉ atteignait le disque.
Mesuré le 2026-10-31 sur les 41 manifestes — ils portent `pcvpc_coverage_90`, `pcvpc_nsim` et la
famille `pcvpc_bin_*`, et aucun ne porte une ligne par observation.

Et le résumé ne remplace pas les bandes. La même mesure a montré que `pcvpc_coverage_90` est
IDENTIQUE à `vpc_coverage_90` sur 38 bras sur 41, et que les 3 écarts viennent d'un DÉNOMINATEUR
différent (des observations écartées), jamais d'une observation qui aurait franchi un quantile :
la couverture n'apporte donc aucune information propre, et la FIGURE est la pièce qui en porte.

⚠️ UNE TABLE VIDE N'EST PAS UNE TABLE ABSENTE, et les deux arrivent ici. `pcvpc_diagnostics` est
vide quand la VPC n'a pas tourné — `vpc_nsim` vaut 0 en évaluation seule (adapter.jl:1207), ce qui
est le cas NORMAL de tout étage qui évalue. Le motif est donc rendu et consigné dans `absences`,
plutôt que d'écrire un fichier à en-tête seul qu'un lecteur prendrait pour « modèle sans pcVPC ».
"""
function _m9_ecrire_pcvpc(nat, chemin::AbstractString)
    (nat !== nothing && hasproperty(nat, :diagnostics)) || return (0, "pas de champ `diagnostics`")
    d = nat.diagnostics
    isa(d, AbstractDict) || return (0, "`diagnostics` n'est pas un dictionnaire")
    lignes = get(d, "pcvpc_diagnostics", nothing)
    lignes === nothing && return (0, "pas de clé `pcvpc_diagnostics` dans les diagnostics")
    (isa(lignes, AbstractVector) && !isempty(lignes)) &&
        return _m9_ecrire_lignes(lignes, chemin)
    return (0, "`pcvpc_diagnostics` est vide (vpc_nsim = 0 en évaluation seule)")
end

"""Écrit un vecteur de dictionnaires en CSV, colonnes dans l'ordre de première apparition.

Extrait de `_m9_ecrire_observations`, à l'identique, parce que deux tables écrivaient la MÊME
boucle : une seule copie ne dérive pas de l'autre.
"""
function _m9_ecrire_lignes(lignes, chemin::AbstractString)
    cles = String[]
    for L in lignes, k in keys(L)
        String(k) in cles || push!(cles, String(k))
    end
    open(chemin, "w") do io
        println(io, join(cles, ","))
        for L in lignes
            println(io, join([_m9_cell(get(L, k, missing)) for k in cles], ","))
        end
    end
    return (length(lignes), "")
end

"""L'agrégat pcVPC PAR CLASSE DE TEMPS — et ce qu'il ne peut PAS porter.

Demande d'O (2026-10-31) : « par classe de temps, les quantiles 5/50/95 observés corrigés, et les
IC simulés des mêmes quantiles, avec n_obs par classe et les observations écartées. »

TROIS DES QUATRE SONT CALCULABLES. LE QUATRIÈME NE L'EST PAS, et le dire est la moitié du travail :

· les quantiles 5/50/95 OBSERVÉS CORRIGÉS : oui — ce sont ceux de `pcvpc_dv` dans la classe ;
· `n_obs` par classe : oui ;
· les observations ÉCARTÉES : au TOTAL oui (`vpc_n_obs` − `pcvpc_n_obs` dans le résumé), PAR
  CLASSE non. Les deux découpages sont calculés INDÉPENDAMMENT (`_vpc_bin_summary!` fait un
  `equal_count` sur chaque ensemble de lignes, SaemUDE.jl:6740-6741), donc la classe 3 du VPC et
  la classe 3 du pcVPC ne portent pas les mêmes observations : une différence d'effectifs classe
  par classe ne mesurerait pas ce qui a été écarté ;
· ⚠️ les **IC SIMULÉS DES MÊMES QUANTILES** : NON. Un intervalle de confiance du 50ᵉ percentile
  d'une classe exige, POUR CHAQUE JEU SIMULÉ, le 50ᵉ percentile de cette classe — donc des
  statistiques par réplique et par classe. Le noyau ne retient rien de tel : il garde, PAR
  OBSERVATION, les quantiles des tirages à CETTE observation (`pcvpc_p05/p50/p95`,
  SaemUDE.jl:6701-6705), et jette les tirages. Ce qui est donc écrit ici est la MÉDIANE DANS LA
  CLASSE de ces quantiles par observation : une BANDE de prédiction, et non l'IC d'un quantile.
  Les colonnes le disent dans leur nom (`bande_sim_*`), pour qu'une bande ne soit pas lue comme
  un IC. L'IC demanderait de retenir les tirages par classe dans `_vpc_diagnostics` — un
  changement du NOYAU, hors de ce fichier de persistance.
"""
function _m9_ecrire_pcvpc_classes(lignes, chemin::AbstractString)
    (isa(lignes, AbstractVector) && !isempty(lignes)) || return (0, "aucune ligne pcVPC")
    classes = Dict{Any,Vector{Dict{String,Any}}}()
    sans_classe = 0
    for L in lignes
        b = get(L, "pcvpc_bin", nothing)
        b === nothing ? (sans_classe += 1) : push!(get!(classes, b, Dict{String,Any}[]), L)
    end
    isempty(classes) &&
        return (0, "aucune ligne ne porte `pcvpc_bin` ($(sans_classe) sans classe) — " *
                   "`_vpc_bin_summary!` n'a pas tourné sur ces lignes")
    _q(v, q) = isempty(v) ? NaN : quantile(sort(v), q)
    _col(ls, k) = Float64[x for x in (get(l, k, NaN) for l in ls) if x isa Real && isfinite(x)]
    open(chemin, "w") do io
        println(io, join(["classe", "n_obs", "temps_min", "temps_median", "temps_max",
                          "obs_corrigee_q05", "obs_corrigee_q50", "obs_corrigee_q95",
                          "bande_sim_p05_mediane", "bande_sim_p50_mediane",
                          "bande_sim_p95_mediane",
                          "couverture_90", "couverture_50",
                          "part_sous_la_bande", "part_au_dessus_de_la_bande"], ","))
        for b in sort(collect(keys(classes)), by=string)
            ls = classes[b]
            t = _col(ls, "time"); dvc = _col(ls, "pcvpc_dv")
            p05 = _col(ls, "pcvpc_p05"); p50 = _col(ls, "pcvpc_p50"); p95 = _col(ls, "pcvpc_p95")
            _frac(k) = isempty(ls) ? NaN :
                count(l -> get(l, k, false) === true, ls) / length(ls)
            println(io, join([_m9_cell(b), _m9_cell(length(ls)),
                              _m9_cell(isempty(t) ? NaN : minimum(t)),
                              _m9_cell(_q(t, 0.5)),
                              _m9_cell(isempty(t) ? NaN : maximum(t)),
                              _m9_cell(_q(dvc, 0.05)), _m9_cell(_q(dvc, 0.50)),
                              _m9_cell(_q(dvc, 0.95)),
                              _m9_cell(_q(p05, 0.5)), _m9_cell(_q(p50, 0.5)),
                              _m9_cell(_q(p95, 0.5)),
                              _m9_cell(_frac("pcvpc_in_90")), _m9_cell(_frac("pcvpc_in_50")),
                              _m9_cell(_frac("pcvpc_miss_low")),
                              _m9_cell(_frac("pcvpc_miss_high"))], ","))
        end
    end
    return (length(classes), sans_classe == 0 ? "" :
            "$(sans_classe) ligne(s) pcVPC sans `pcvpc_bin`, écartée(s) de l'agrégat")
end

"""La TRAJECTOIRE SAEM, aplatie PAR PARAMÈTRE — et le nom de sa colonne d'objectif.

POURQUOI ELLE EST BON MARCHÉ, ALORS QUE JE L'AI D'ABORD CRUE ABSENTE. Mon premier balayage
cherchait `iteration_history`, `saem_trace`, `param_trace` : rien. C'était le mauvais vocabulaire.
`SAEMFit` porte un champ `trace` (SaemUDE.jl:318) rempli à `it == 1 || it % trace_every == 0`
(9786), et `trace_every` vaut **10 par défaut** (263) : la trajectoire est donc retenue sans que
personne ne la demande, et il ne manquait que de l'écrire.

⚠️ L'APLATISSEMENT EST LE TRAVAIL. Une ligne de trace porte `theta`, `omega`, `betas` et
`proposal_sd` comme VECTEURS, et `omega_matrix` comme matrice. L'écrivain générique
`_m9_ecrire_lignes` les rendrait dans une seule cellule chacun — illisible pour tracer quoi que ce
soit. Chaque paramètre reçoit donc sa colonne, nommée par son nom.

⚠️ ET LA COLONNE D'OBJECTIF NE S'APPELLE PAS `objective`. La trace calcule `_objective(...)`
(SaemUDE.jl:9801), l'objectif CONDITIONNEL aux EBE, là où `fit.ofv` est la vraisemblance
MARGINALE de Laplace. Ce sont deux quantités différentes : un lecteur qui tracerait « objectif
contre itération » et comparerait le dernier point à l'OFV publié trouverait un écart et y verrait
un défaut de convergence. La colonne s'appelle donc `objectif_conditionnel`, et la provenance le
redit.

CE QUI N'EST PAS ÉCRIT, et il vaut mieux le dire : `omega_matrix` (une matrice par itération n'a
pas sa place dans une table longue) et `proposal_sd` (un réglage de l'échantillonneur, pas un
résultat). Si l'un des deux devient nécessaire, il aura son propre fichier.
"""
function _m9_ecrire_trajectoire(nat, chemin::AbstractString)
    (nat !== nothing && hasproperty(nat, :trace)) || return (0, "pas de champ `trace`")
    tr = nat.trace
    (isa(tr, AbstractVector) && !isempty(tr)) ||
        return (0, "`trace` est vide (trace_every nul, ou évaluation seule sans itération)")
    noms = hasproperty(nat, :param_names) ? String.(nat.param_names) : String[]
    bnoms = String[]
    for L in tr
        b = get(L, "beta_names", nothing)
        b isa AbstractVector && for x in b
            String(x) in bnoms || push!(bnoms, String(x))
        end
    end
    _vec(L, k) = (v = get(L, k, nothing); v isa AbstractVector ? v : nothing)
    entete = vcat(["iter"], ["theta_" * n for n in noms], ["omega_" * n for n in noms],
                  ["sigma_add", "sigma_prop", "acceptance", "stable_steps",
                   "objectif_conditionnel", "residual_error", "omega_structure"],
                  ["beta_" * n for n in bnoms])
    open(chemin, "w") do io
        println(io, join(entete, ","))
        for L in tr
            th = _vec(L, "theta"); om = _vec(L, "omega")
            bs = _vec(L, "betas"); bn = _vec(L, "beta_names")
            # Les β sont appariés PAR LEUR NOM, jamais par leur position : l'ensemble des effets
            # change d'une itération à l'autre dès que M3 entre ou sort un terme, et un
            # appariement par l'ordre rangerait un β sous le nom d'un autre.
            parbeta = Dict{String,Any}()
            if bn !== nothing && bs !== nothing
                for (i, n) in enumerate(bn)
                    i <= length(bs) && (parbeta[String(n)] = bs[i])
                end
            end
            cells = Any[_m9_cell(get(L, "iter", missing))]
            for i in 1:length(noms)
                push!(cells, _m9_cell(th === nothing || i > length(th) ? missing : th[i]))
            end
            for i in 1:length(noms)
                push!(cells, _m9_cell(om === nothing || i > length(om) ? missing : om[i]))
            end
            for k in ("sigma_add", "sigma_prop", "acceptance", "stable_steps",
                      "objective", "residual_error", "omega_structure")
                push!(cells, _m9_cell(get(L, k, missing)))
            end
            for n in bnoms
                push!(cells, _m9_cell(get(parbeta, n, missing)))
            end
            println(io, join(cells, ","))
        end
    end
    return (length(tr), "")
end

"""La matrice de covariance des effets FIXES, écrite avec ses noms de ligne et de colonne.

⚠️ C'EST ELLE QUI PERMET `M9_correlation_estimations.csv`, et j'ai failli conclure qu'elle
n'existait pas : `_cond_correlation` (SaemUDE.jl:8918) construit la matrice de corrélation
LOCALEMENT et ne rend que son conditionnement. Mais le struct `SAEMFit` porte bien
`covariance_fixed` (ligne 308), copiée à la construction (8715). Ma première lecture du struct était
TRONQUÉE à 22 lignes et s'arrêtait juste avant — une absence conclue d'un affichage coupé.
La corrélation se dérive donc en aval : R[a,b] = C[a,b] / sqrt(C[a,a] · C[b,b]).
"""
function _m9_ecrire_covariance(nat, chemin::AbstractString)
    (nat !== nothing && hasproperty(nat, :covariance_fixed)) ||
        return (0, "pas de champ `covariance_fixed`")
    C = nat.covariance_fixed
    (isa(C, AbstractMatrix) && size(C, 1) > 0) || return (0, "`covariance_fixed` est vide")
    noms = String[]
    hasproperty(nat, :param_names) && append!(noms, String.(nat.param_names))
    hasproperty(nat, :beta_names) && append!(noms, String.(nat.beta_names))
    n = size(C, 1)
    length(noms) == n || (noms = ["p$(i)" for i in 1:n])
    open(chemin, "w") do io
        println(io, join(vcat(["parametre"], noms), ","))
        for a in 1:n
            println(io, join(vcat([_m9_cell(noms[a])],
                                  [_m9_cell(C[a, b]) for b in 1:n]), ","))
        end
    end
    return (n, "")
end

"""Les MODES conditionnels, et non la moyenne de l'approximation stochastique.

⚠️ CECI N'EST PAS LA COLONNE `eta` DE `M9_src_sujets.csv`, et la distinction est le motif de ce
fichier. Mesuré le 2026-10-31 : `individual_estimates[i]["eta"]` vaut `eta_mean` — `_posthoc_tables`
pose `eta_i = vec(eta_mean[i, :])` (SaemUDE.jl:9183) —, c'est-à-dire la statistique suffisante de
l'approximation stochastique. Le noyau nomme lui-même les vrais modes : « Les vrais modes
conditionnels sont `eta_laplace`, trouvés par la recherche de Newton » (SaemUDE.jl:8606). La
spécification L20 §9.1 exige le MODE pour `M9_individuels.csv` et met en garde contre exactement
cette confusion (E12). Les deux sont donc écrits, dans DEUX fichiers, et la provenance dit lequel
est lequel.

⚠️ `eta_laplace` VIT DANS LE FIT ET N'ATTEINT PAS L'ÉTAT. Vérifié sur un run réel (job 1713512) :
les 471 clés de `diagnostics` persistées dans `model_state.json` portent `eta_shrinkage_*` et
AUCUN `eta_laplace` — c'est une matrice, elle est perdue à la sérialisation. D'où l'écriture ici.

L'UNITÉ DES LIGNES EST DÉCLARÉE, PAS DEVINÉE. Le noyau dimensionne cette matrice en sujets sur le
chemin sans IOV et en OCCASIONS sur le chemin IOV (`zeros(n_occ, np)`, SaemUDE.jl:8220). Comparer
« 49 sujets » à « 98 occasions » sans le savoir serait une faute de dénominateur, alors la
provenance publie l'unité ET les deux comptes.
"""
function _m9_ecrire_eta_laplace(nat, chemin::AbstractString)
    (nat !== nothing && hasproperty(nat, :diagnostics)) ||
        return (0, "pas de champ `diagnostics`", "aucune")
    E = get(nat.diagnostics, "eta_laplace", nothing)
    E === nothing && return (0, "`eta_laplace` absent des diagnostics du fit", "aucune")
    (isa(E, AbstractMatrix) && size(E, 1) > 0) ||
        return (0, "`eta_laplace` n'est pas une matrice non vide", "aucune")
    np = size(E, 2)
    noms = hasproperty(nat, :param_names) && length(nat.param_names) == np ?
           String.(nat.param_names) : ["p$(j)" for j in 1:np]
    n_suj = hasproperty(nat, :subject_ids) ? length(nat.subject_ids) : -1
    unite = size(E, 1) == n_suj ? "sujet" :
            (n_suj > 0 && size(E, 1) % n_suj == 0 ? "occasion" : "indeterminee")
    ids = unite == "sujet" && n_suj > 0 ? String.(nat.subject_ids) : String[]
    open(chemin, "w") do io
        println(io, join(vcat(["ligne", "unite_de_la_ligne", "id"],
                              ["eta_" * n for n in noms]), ","))
        for i in 1:size(E, 1)
            id = i <= length(ids) ? ids[i] : ""
            println(io, join(vcat([_m9_cell(i), _m9_cell(unite), _m9_cell(id)],
                                  [_m9_cell(E[i, j]) for j in 1:np]), ","))
        end
    end
    return (size(E, 1), "", unite)
end

"""    appliquer_diagnostics!(s, ligne, fit) -> ModelState

LE POINT UNIQUE : un étage qui APPLIQUE un ajustement passe par ici, et par ici seulement.

Il fait deux choses et dans cet ordre : il remplace `s.diagnostics` par la ligne de traits de
l'ajustement appliqué, puis il PERSISTE les trois objets que M9 ne peut pas recalculer. Les
précédents sont ÉCRASÉS — le dernier ajustement appliqué fait autorité.

Le fichier de provenance porte le BIC et l'OFV de l'ajustement persisté, pour qu'un témoin puisse
vérifier que l'artefact est bien celui du DERNIER ajustement et non d'un étage antérieur. Sans lui,
« l'artefact existe » et « l'artefact est à jour » se liraient pareil.
"""

function appliquer_diagnostics!(s::ModelState, ligne::Dict{String,Any}, fit)
    s.diagnostics = ligne
    isempty(s.outdir) && return s
    isdir(s.outdir) || return s
    nat = _m9_natif(fit)
    n_obs, m_obs = _m9_ecrire_observations(nat, joinpath(s.outdir, M9_SRC_OBS))
    n_suj, m_suj = _m9_ecrire_sujets(nat, joinpath(s.outdir, M9_SRC_SUJETS))
    n_cov, m_cov = _m9_ecrire_covariance(nat, joinpath(s.outdir, M9_SRC_COVARIANCE))
    n_etl, m_etl, u_etl = _m9_ecrire_eta_laplace(nat, joinpath(s.outdir, M9_SRC_ETA_LAPLACE))
    n_tra, m_tra = _m9_ecrire_trajectoire(nat, joinpath(s.outdir, M9_TRAJECTOIRE))
    n_pcv, m_pcv = _m9_ecrire_pcvpc(nat, joinpath(s.outdir, M9_PCVPC))
    # L'agrégat par classe part des MÊMES lignes, relues là où elles sont — jamais du fichier
    # qu'on vient d'écrire : deux lectures d'un même objet dérivent, une seule ne dérive pas.
    n_pcc, m_pcc = if n_pcv > 0
        _m9_ecrire_pcvpc_classes(nat.diagnostics["pcvpc_diagnostics"],
                                 joinpath(s.outdir, M9_PCVPC_CLASSES))
    else
        (0, "")                     # le motif de l'absence est déjà porté par `m_pcv`
    end
    prov = Dict{String,Any}(
        "clinical_use" => false, "research_poc_only" => true,
        # ⚠️ CE CHAMP NE NOMME PAS L'ÉTAGE QUI APPLIQUE, et son nom le dit. `s.stage` est posé
        # par `record!`, appelé à la FIN d'un étage : au moment de l'application, il porte
        # donc le DERNIER étage ENREGISTRÉ, soit le précédent. Mesuré le 2026-10-31 : un
        # contrôle sur M5 a produit `M4`. Un champ nommé `etage` aurait envoyé son lecteur
        # chercher au mauvais endroit — le même défaut que j'ai corrigé le matin même sur le
        # message de refus des occasions. Il reste utile : il BORNE l'instant de
        # l'application. Pour savoir QUI a appliqué, lire `bic` et `ofv`, qui identifient
        # l'ajustement lui-même.
        "etage_enregistre_avant_l_application" => s.stage,
        "structure" => s.structure,
        # Le BIC et l'OFV de la LIGNE appliquée : c'est par eux qu'un témoin reconnaît l'ajustement.
        "bic" => get(ligne, "BIC", get(ligne, "bic", nothing)),
        "ofv" => get(ligne, "objective", get(ligne, "ofv", nothing)),
        "n_observations_ecrites" => n_obs,
        "n_sujets_ecrits" => n_suj,
        "n_parametres_covariance" => n_cov,
        "n_lignes_eta_laplace" => n_etl,
        # Le COMPTE des lignes pcVPC, et son motif d'absence à côté : un zéro sans motif ne
        # distingue pas « la VPC n'a pas tourné » de « la clé n'arrive jamais ».
        "n_lignes_pcvpc" => n_pcv,
        "fichier_pcvpc" => M9_PCVPC,
        "n_lignes_trajectoire_saem" => n_tra,
        "fichier_trajectoire_saem" => M9_TRAJECTOIRE,
        "objectif_de_la_trajectoire_est_CONDITIONNEL" =>
            "la colonne `objectif_conditionnel` vient de `_objective` (SaemUDE.jl:9801), " *
            "conditionnel aux EBE — PAS la marginale de Laplace que porte `ofv`. Comparer son " *
            "dernier point à l'OFV publié ferait lire un écart de convention comme un défaut " *
            "de convergence.",
        "trajectoire_non_ecrit" =>
            "`omega_matrix` (une matrice par itération n'a pas sa place dans une table longue) " *
            "et `proposal_sd` (un réglage de l'échantillonneur, pas un résultat)",
        "n_classes_pcvpc" => n_pcc,
        "fichier_pcvpc_classes" => M9_PCVPC_CLASSES,
        # ⚠️ CE QUE L'AGRÉGAT PAR CLASSE NE PORTE PAS, écrit à côté de lui. Les colonnes
        # `bande_sim_*` sont la MÉDIANE DANS LA CLASSE des quantiles PAR OBSERVATION : une bande
        # de prédiction. Ce n'est PAS l'IC du quantile de la classe, qui exigerait le quantile de
        # chaque JEU SIMULÉ — des statistiques par réplique que le noyau ne retient pas.
        "bande_sim_n_est_pas_un_IC_de_quantile" =>
            "médiane dans la classe des quantiles par observation (SaemUDE.jl:6701-6705) ; " *
            "un IC de quantile exigerait de retenir les tirages par classe dans " *
            "`_vpc_diagnostics` — un changement du NOYAU",
        "ecartees_par_classe_non_definissables" =>
            "les découpages VPC et pcVPC sont calculés indépendamment " *
            "(`_vpc_bin_summary!`, SaemUDE.jl:6740-6741) : seul le TOTAL écarté est lisible, " *
            "par `vpc_n_obs` − `pcvpc_n_obs` dans le résumé",
        "unite_des_lignes_eta_laplace" => u_etl,
        # ⚠️ LES DEUX η NE SONT PAS LE MÊME OBJET, ET LE DIRE EST LA MOITIÉ DU TRAVAIL.
        # La spécification L20 §9.1 exige le MODE conditionnel pour `M9_individuels.csv` et met
        # en garde contre cette confusion précise (E12). Un lecteur qui prendrait la colonne
        # `eta` du fichier des sujets pour le mode tracerait des courbes individuelles
        # irreproductibles — et rien dans le nom de la colonne ne l'en avertirait.
        "eta_de_M9_src_sujets" => "eta_mean — la statistique suffisante de l'approximation " *
            "stochastique (`_posthoc_tables` pose `eta_i = vec(eta_mean[i, :])`), PAS le mode " *
            "conditionnel. Le mode est dans " * M9_SRC_ETA_LAPLACE * ".",
        "eta_pour_la_spec_L20_9_1" => M9_SRC_ETA_LAPLACE,
        "absences" => filter(!isempty, [m_obs, m_suj, m_cov, m_etl, m_pcv, m_pcc, m_tra]),
        "⚠️" => "ces fichiers sont ceux du DERNIER ajustement APPLIQUÉ ; chaque application les " *
                "écrase. Un étage qui ÉVALUE un candidat n'écrit rien ici.",
    )
    open(joinpath(s.outdir, M9_SRC_PROVENANCE), "w") do io
        println(io, _jn_dict(prov))
    end
    return s
end

"""Un JSON minimal, sans dépendance : le pilier n'importe pas JSON3 dans ce fichier."""
function _jn_dict(d::Dict{String,Any})
    parties = String[]
    for k in sort(collect(keys(d)))
        push!(parties, "\"" * k * "\": " * _jn_val(d[k]))
    end
    return "{\n  " * join(parties, ",\n  ") * "\n}"
end

function _jn_val(v)
    v === nothing && return "null"
    v isa Bool && return v ? "true" : "false"
    v isa Real && return isfinite(v) ? string(v) : "null"
    v isa AbstractVector && return "[" * join([_jn_val(x) for x in v], ", ") * "]"
    return "\"" * replace(string(v), "\\" => "\\\\", "\"" => "\\\"", "\n" => " ") * "\""
end
