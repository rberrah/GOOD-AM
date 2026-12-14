# ─────────────────────────────────────────────────────────────────────────────
# nlmixr2.jl — LE TROISIÈME CAS DE `PKEngine` (item 2 du cap §9.2, échéance 15/11).
#
# nlmixr2 est déjà dans le dépôt, mais comme un SCRIPT D'ARBITRAGE qu'on lance à la main pour
# opposer deux structures. Ici il devient un MOTEUR : `engine_fit(Nlmixr2Engine(), …)` rend un
# `EngineFit` comme les deux autres, et la boucle M0→M10 peut l'employer sans savoir qu'il y a du R
# derrière. Le cap l'écrit ainsi — « troisième cas de l'union existante, PAS un chemin R parallèle ».
#
# CE QU'IL SAIT FAIRE : ajuster une des structures du catalogue partagé (`nlmixr2_catalogue.R`,
# dix structures), en SAEM, et rendre θ (échelle naturelle ET du lien), ω (variances), σ, OFV/BIC,
# les RSE, le shrinkage et le conditionnement de la covariance.
#
# CE QU'IL REFUSE, AVEC LE MOTIF — parce qu'un moteur qui ajuste « à peu près ce qu'on lui a
# demandé » fait comparer par le BIC deux modèles différents, ce que ce pilier a déjà payé deux fois
# (M6 en v14, l'IIV des barreaux en v13) :
#   · un EFFET DE COVARIABLE : les modèles du catalogue n'en portent pas ;
#   · un MASQUE D'IIV autre que celui du catalogue : l'IIV est écrite dans chaque modèle ;
#   · une IOV ;
#   · un jeu ABSENT : nlmixr2 lit le fichier, pas nos `Subject` déjà analysés ;
#   · une structure hors catalogue.
# Ces refus lèvent. Ils ne rendent pas un fit dégradé silencieusement.
#
# ⚠️ LES JEUX D'OBSERVATIONS NE SONT PAS LES MÊMES, ET LES BIC NE SE COMPARENT DONC PAS.
# `prepare()` du catalogue écarte les observations à `DV <= 0` (convention héritée du script
# d'arbitrage). Sur la théophylline cela fait **123 observations contre 132** pour le moteur maison :
# neuf mesures nulles à t = 0. Conséquence, et elle est dure : `ofv` et `bic` de ce moteur ne sont
# PAS opposables à ceux de `saemude` sur le même jeu — c'est l'invariant « comparer le BIC
# comme-avec-comme » (§5.6), et il s'applique d'abord au nombre d'observations. `EngineFit.n_obs`
# porte le nombre RÉELLEMENT ajusté pour que l'appelant le voie ; un étage qui opposerait deux
# moteurs doit le lire avant de soustraire deux BIC.
#
# MESURÉ LE 2026-09-26 (théophylline, 1cmt oral, même jeu que le spike NoLimits) : θ à moins de 2 %
# des deux autres moteurs (KA 1,4939 contre 1,5296 maison ; CL 2,7959 contre 2,7750 ; V 32,16 contre
# 31,50) et SE(log θ) 0,185 / 0,091 / 0,047 contre nos RSE FIM 19,4 / 7,9 / 4,7 %.
# `docs/pillar_b_measurements/nlmixr2_champs_engineFit_2026-09-26.{R,out}`.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

"""Moteur nlmixr2 (R, SAEM), reconnu en réglementaire. Troisième cas de `PKEngine`."""
struct Nlmixr2Engine <: PKEngine end
engine_name(::Nlmixr2Engine) = "nlmixr2"
# nlmixr2 relit toujours le fichier (`engine_fit` l'exige) : c'est le même contrat que SaemUDE, garde
# comprise. Un jeu vide rend `(;)` : l'erreur « source_dataset requis » sort alors, et non celle d'échelle.
function fichier_source_kw(::Nlmixr2Engine, dataset::AbstractString, dv_scale::Float64)
    isempty(strip(String(dataset))) && return (;)
    return (source_dataset=String(dataset), source_dv_scale=dv_scale)
end

const NLMIXR2_BRIDGE = joinpath(PB_ROOT, "..", "..", "scripts", "pillar_b", "nlmixr2_engine_bridge.R")

"""Le `Rscript` de l'environnement conda qui porte nlmixr2 — et la raison quand il manque.

nlmixr2 COMPILE ses modèles en C : la chaîne conda doit être sur le `PATH` de l'appel, pas
seulement `CXX`/`CC`. Sans elle, nlmixr2 rend « Error building the model », un échec qui ressemble à
un ajustement qui a divergé sans en être un — la confusion qui a coûté la reconstruction du KB v7.
Surchargeable par `PKDT_NLMIXR2_RSCRIPT` (et `PKDT_NLMIXR2_ENV` pour le préfixe du PATH)."""
function nlmixr2_rscript()
    r = get(ENV, "PKDT_NLMIXR2_RSCRIPT", "")
    isempty(r) || return r
    for cand in (joinpath(get(ENV, "PKDT_NLMIXR2_ENV", "/scratch/berrap03/conda_envs/nlmixr2"), "bin", "Rscript"),)
        isfile(cand) && return cand
    end
    return ""
end

"Nom AppJP d'un paramètre nlmixr2. `tv` est le volume CENTRAL : `V` en 1-cmt, `V1` dès deux."
function _nlmixr2_appjp_name(nom::AbstractString, cibles::Vector{String})
    n = lowercase(String(nom))
    n == "tv"  && return "V1" in cibles ? "V1" : "V"
    n == "tvp" && return "V2" in cibles ? "V2" : "VP"
    m = Dict("tka" => "KA", "tktr" => "KTR", "tcl" => "CL", "tvmax" => "Vmax",
             "tkm" => "Km", "tq" => "Q", "tdur" => "DUR", "tlag" => "TLAG")
    haskey(m, n) && return m[n]
    return ""
end

"""Nom nlmixr2 d'un paramètre AppJP, pour l'init. Inverse de `_nlmixr2_appjp_name`, et la valeur
voyage sur l'ÉCHELLE DU LIEN (log) parce que c'est ainsi que les `ini` du catalogue sont écrites."""
function _nlmixr2_ini_name(appjp::AbstractString, cibles::Vector{String})
    a = String(appjp)
    a == "V"    && return "V1" in cibles ? "" : "tv"      # en 2-cmt, « V » n'existe pas
    a == "V1"   && return "tv"
    a in ("V2", "VP") && return "tvp"
    m = Dict("KA" => "tka", "KTR" => "tktr", "CL" => "tcl", "Vmax" => "tvmax",
             "Km" => "tkm", "Q" => "tq", "DUR" => "tdur", "TLAG" => "tlag")
    return get(m, a, "")
end

"""L'init du pilier, rendu en texte pour le pont : `tcl=-1.833,tv=2.390`, sur l'échelle du lien.

⚠️ Une première version de ce moteur recevait `init_overrides` et LES JETAIT. Le pont ajustait donc
avec les inits FIXES du catalogue — `tcl = log(5)` là où la clairance vraie de la warfarine vaut
0,133 — et le SAEM divergeait (CL 307 à 1 419 selon la graine, RSE jusqu'à 50 000 %, aucun message).
Un moteur qui ignore l'init qu'on lui donne n'ajuste pas le modèle qu'on lui a demandé."""
function _nlmixr2_init_txt(init_overrides, structure::AbstractString)
    cibles = collect(String, PK_MODELS[String(structure)].params)
    morceaux = String[]
    for p in cibles
        v = get(init_overrides, p, nothing)
        v === nothing && continue
        (v isa Real && isfinite(v) && v > 0) || continue
        nom = _nlmixr2_ini_name(p, cibles)
        isempty(nom) && continue
        push!(morceaux, string(nom, "=", round(log(Float64(v)), digits=6)))
    end
    return join(morceaux, ",")
end

"Nom AppJP d'un η nlmixr2 (`eta.ka`, `eta.v`, …), même convention de volume que ci-dessus."
_nlmixr2_appjp_eta(nom::AbstractString, cibles::Vector{String}) =
    _nlmixr2_appjp_name("t" * replace(lowercase(String(nom)), "eta." => ""), cibles)

"""
    _nlmixr2_converged(payload, theta) -> Bool

⚠️ **« LE PONT A ABOUTI » N'EST PAS « L'AJUSTEMENT A CONVERGÉ », et la première version de ce moteur
confondait les deux.** Trouvé par la mesure du banc (2026-09-26, warfarine) : nlmixr2 rend
`tka = 0,0179`, `tcl = 307,6`, `tv = 542,2` avec des RSE de **22 000 à 128 000 %** — et le pont, lui,
avait parfaitement abouti. Le manifeste annonçait donc `converged = true` sur un ajustement qui a
explosé. C'est exactement la classe de défaut que ce pilier a chassée ailleurs : un critère qui
récompense la non-identifiabilité.

nlmixr2 en SAEM n'expose pas de drapeau de convergence comparable au nôtre. Le critère employé ici
est donc DÉCLARÉ, pas emprunté : le pont a abouti, nlmixr2 n'a laissé aucun `message`, tous les θ sont
finis et strictement positifs, et la **RSE maximale reste sous 1000 %**. Ce dernier seuil n'est pas un
seuil de qualité — la porte structurale du pilier juge à 60 % — c'est un seuil d'ABSURDITÉ : au-delà,
le paramètre n'est pas mal déterminé, il n'est pas déterminé du tout. La RSE complète voyage dans
`EngineFit.rse`, et la décision de qualité reste à l'étage, pas ici."""
function _nlmixr2_converged(payload::AbstractDict, theta::Vector{Float64})
    String(get(payload, "status", "")) == "ok" || return false
    msg = get(payload, "message", nothing)
    msg === nothing || (msg isa AbstractString && isempty(strip(msg))) || return false
    all(x -> isfinite(x) && x > 0, theta) || return false
    rse = Float64[x === nothing ? NaN : Float64(x) for x in get(payload, "rse_pct", Any[])]
    fini = filter(isfinite, rse)
    isempty(fini) || maximum(fini) < 1000.0 || return false
    return true
end

"""
    nlmixr2_fit_from_json(payload, structure) -> EngineFit

La traduction du JSON du pont vers `EngineFit`. **Pure** : aucun appel à R, donc testable dans le
portillon rapide sur une charge enregistrée. Lève si le pont a rendu un statut d'échec — avec SON
motif, pas un message réécrit ici."""
function nlmixr2_fit_from_json(payload::AbstractDict, structure::AbstractString)
    statut = String(get(payload, "status", "inconnu"))
    statut == "ok" || error("nlmixr2 : $(statut) — $(get(payload, "note", "(sans motif)"))")
    cibles = collect(String, PK_MODELS[String(structure)].params)
    noms_r = collect(String, get(payload, "param_names", String[]))
    est_lien = Float64[x === nothing ? NaN : Float64(x) for x in get(payload, "estimate_link", Any[])]
    theta_nat = Float64[x === nothing ? NaN : Float64(x) for x in get(payload, "theta_natural", Any[])]
    se_lien = Float64[x === nothing ? NaN : Float64(x) for x in get(payload, "se_link", Any[])]

    theta = fill(NaN, length(cibles)); raw = fill(NaN, length(cibles)); rse = fill(NaN, length(cibles))
    sigma_add = NaN; sigma_prop = NaN
    for (i, nr) in enumerate(noms_r)
        n = lowercase(nr)
        if n in ("add.sd", "add_sd")
            sigma_add = i <= length(theta_nat) ? theta_nat[i] : NaN; continue
        elseif n in ("prop.sd", "prop_sd")
            sigma_prop = i <= length(theta_nat) ? theta_nat[i] : NaN; continue
        end
        appjp = _nlmixr2_appjp_name(nr, cibles)
        j = isempty(appjp) ? nothing : findfirst(==(appjp), cibles)
        j === nothing && continue
        i <= length(theta_nat) && (theta[j] = theta_nat[i])
        i <= length(est_lien) && (raw[j] = est_lien[i])
        # RSE d'un paramètre déclaré en log : SE sur l'échelle du LIEN ≈ RSE sur l'échelle naturelle
        # (méthode delta). La colonne `%RSE` de nlmixr2, elle, vaut SE/|estimé| sur l'échelle
        # ESTIMÉE — 46 % pour un tka de 0,40 dont la RSE de KA est 18,5 %. On ne la reprend pas.
        i <= length(se_lien) && isfinite(se_lien[i]) && (rse[j] = 100 * se_lien[i])
    end

    omega = zeros(length(cibles)); iiv = falses(length(cibles))
    for (k, nom) in enumerate(collect(String, get(payload, "omega_names", String[])))
        appjp = _nlmixr2_appjp_eta(nom, cibles)
        j = isempty(appjp) ? nothing : findfirst(==(appjp), cibles)
        j === nothing && continue
        d = get(payload, "omega_diag", Any[])
        k <= length(d) && d[k] !== nothing && (omega[j] = Float64(d[k]); iiv[j] = Float64(d[k]) > 0)
    end
    num(clef) = (v = get(payload, clef, nothing); v === nothing ? NaN : Float64(v))
    return EngineFit(engine = "nlmixr2", model_name = String(structure), param_names = cibles,
                     theta = theta, raw = raw, omega = omega, iiv_mask = collect(Bool, iiv),
                     sigma_add = sigma_add, sigma_prop = sigma_prop, err_model = :combined,
                     ofv = num("objf"), bic = num("bic"), n_par = length(noms_r),
                     n_obs = Int(isnan(num("n_obs")) ? 0 : num("n_obs")),
                     converged = _nlmixr2_converged(payload, theta),
                     rse = any(isfinite, rse) ? rse : missing,
                     se = missing, native = payload)
end

"""Ajuste UNE structure du catalogue nlmixr2 et rend un `EngineFit`. Voir l'en-tête pour ce qui est
REFUSÉ — chaque refus lève avec son motif."""
function engine_fit(::Nlmixr2Engine, structure::AbstractString, subjects, init_overrides;
                    opts, iiv_mask::Union{AbstractVector{Bool},Nothing}=nothing,
                    compute_se::Bool=true, n_perturb::Int=2,
                    residual_error::Symbol=:combined,
                    iov_mask::Union{AbstractVector{Bool},Nothing}=nothing,
                    covariate_effects::AbstractVector=Any[],
                    subject_covariates::AbstractDict=Dict{String,Dict{String,Float64}}(),
                    source_dataset::AbstractString="", source_dv_scale::Float64=1.0, kw...)
    haskey(PK_MODELS, String(structure)) ||
        error("nlmixr2 : structure inconnue du pilier : $structure")
    # UN FACTEUR D'ÉCHELLE ACCEPTÉ PUIS IGNORÉ EST LA MÉCANIQUE DE L'INCIDENT pccp : deux campagnes
    # publiées sur `dv_scale = 1.0` au lieu de 0,001 (CL 0,030823 au lieu de 30,8 L/h, RSE 10 %, « identified »).
    # Le pont R (scripts/pillar_b/nlmixr2_engine_bridge.R) n'applique aucune échelle aux DV : on REFUSE
    # un facteur ≠ 1 plutôt que d'ajuster en silence des concentrations non converties.
    source_dv_scale == 1.0 || error(
        "nlmixr2 : source_dv_scale = $source_dv_scale refusé — le pont R n'applique aucune échelle aux " *
        "DV. Convertir le fichier avant l'ajustement (DV × $source_dv_scale), ou corriger le pont.")
    isempty(covariate_effects) ||
        error("nlmixr2 : les modèles du catalogue ne portent pas d'effet de covariable — " *
              "$(length(covariate_effects)) demandé(s) : " *
              join([string(getfield(e, :covariate), "->", getfield(e, :parameter)) for e in covariate_effects], ", ") *
              ". Ajuster sans eux ferait comparer deux modèles différents par le BIC ; l'étage doit " *
              "employer un moteur qui les porte (saemude) ou le catalogue doit être étendu.")
    iov_mask === nothing || !any(iov_mask) ||
        error("nlmixr2 : IOV demandée, le catalogue n'en porte pas")
    if iiv_mask !== nothing
        m = PK_MODELS[String(structure)]
        attendu = [p in ("Km",) ? false : true for p in m.params]
        iiv_mask == attendu ||
            error("nlmixr2 : masque d'IIV imposé ($(iiv_mask)) — l'IIV est écrite dans chaque modèle " *
                  "du catalogue et ne se pilote pas depuis l'appelant")
    end
    isempty(strip(String(source_dataset))) &&
        error("nlmixr2 : `source_dataset` requis — le pont R relit le FICHIER (régime de dose, " *
              "SS/II/ADDL, RATE/TINF), il ne reçoit pas les `Subject` déjà analysés")
    isfile(String(source_dataset)) || error("nlmixr2 : jeu introuvable : $source_dataset")
    rs = nlmixr2_rscript()
    isempty(rs) &&
        error("nlmixr2 : aucun Rscript trouvé. Attendu " *
              "$(get(ENV, "PKDT_NLMIXR2_ENV", "/scratch/berrap03/conda_envs/nlmixr2"))/bin/Rscript, " *
              "ou `PKDT_NLMIXR2_RSCRIPT`. nlmixr2 compile ses modèles en C : la chaîne conda doit " *
              "être sur le PATH de l'appel, pas seulement CXX/CC.")
    isfile(NLMIXR2_BRIDGE) || error("nlmixr2 : pont introuvable : $(NLMIXR2_BRIDGE)")

    sortie = joinpath(mktempdir(), "nlmixr2_fit.json")
    env = copy(ENV)
    prefix = joinpath(get(ENV, "PKDT_NLMIXR2_ENV", "/scratch/berrap03/conda_envs/nlmixr2"), "bin")
    env["PATH"] = string(prefix, ":", get(ENV, "PATH", ""))
    env["CXX"] = get(ENV, "CXX", "x86_64-conda-linux-gnu-c++")
    env["CC"] = get(ENV, "CC", "x86_64-conda-linux-gnu-cc")
    graine = string(Int(getproperty(opts, :seed)))
    init_txt = _nlmixr2_init_txt(init_overrides, structure)
    cmd = isempty(init_txt) ?
        `$rs $NLMIXR2_BRIDGE --dataset $(String(source_dataset)) --structure $(String(structure))
         --out $sortie --seed $graine` :
        `$rs $NLMIXR2_BRIDGE --dataset $(String(source_dataset)) --structure $(String(structure))
         --out $sortie --seed $graine --init $init_txt`
    try
        run(setenv(cmd, env))
    catch err
        error("nlmixr2 : le pont R n'a pas abouti ($(err)) — voir le journal du job")
    end
    isfile(sortie) || error("nlmixr2 : le pont n'a rien écrit ($sortie)")
    payload = JSON3.read(read(sortie, String), Dict{String,Any})
    return nlmixr2_fit_from_json(payload, structure)
end
