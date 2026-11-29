# ─────────────────────────────────────────────────────────────────────────────
# f3_ref_bibliotheque.jl — bras F3 (protocole §5ter) : la RÉFÉRENCE « bibliothèque seule » sur une
# cible, depuis l'état de base, dans les MÊMES conditions que le bras candidat de
# `reinsert_discovered.jl` (point de l'état, masque, erreur résiduelle, budget, graine, compute_se).
#
#   R1 (critère principal) : la meilleure forme fixe UNIQUE sur la cible — covariables offertes ×
#      formes du moteur (`_m6_shape_candidates` : puissance/exp/emax si positive, linéaire sinon,
#      binaire pour une binaire ; `linear` et `exp` sont deux paramétrages du même modèle et les deux
#      sont gardés, comme dans F1). Sélection NON facturée : conservateur.
#   R2 (sensibilité) : au meilleur effet de R1, on ajoute le meilleur SECOND effet (autre covariable
#      × forme) sur la même cible.
#
# La forme est APPLIQUÉE par la carte de M6 (`_covariate_map_for_effects`), jamais par
# `_m3_covariate_map`, qui l'ignore (défaut F1 du 12/10). Chaque ajustement est écrit dès qu'il tombe
# (reprenable) ; un ajustement déjà écrit n'est pas refait.
#
# Usage : julia --project=<…> f3_ref_bibliotheque.jl <etat_base_dir> <param> <cov1,cov2,…> <graine> <sortie_dir>
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────
using CSV, DataFrames, JSON3, Printf

const HERE = @__DIR__
const RACINE = normpath(get(ENV, "PKDT_B_REPO_RACINE", joinpath(HERE, "..", "..")))
isdir(joinpath(RACINE, "pillars")) || error("racine sans `pillars/` : « $RACINE »")
include(normpath(joinpath(RACINE, "pillars", "pillar_B_appjp", "julia", "src", "pillar_b.jl")))

length(ARGS) >= 5 || error("usage : f3_ref_bibliotheque.jl <etat_base_dir> <param> <covs> <graine> <sortie>")
const JD = ARGS[1]; const PARAM = uppercase(strip(ARGS[2]))
const COVS = [String(strip(c)) for c in split(ARGS[3], ",") if !isempty(strip(c))]
const GRAINE = parse(Int, ARGS[4]); const OUT = ARGS[5]
mkpath(OUT)

st = JSON3.read(read(joinpath(JD, "model_state.json"), String))
isempty(st.covariates) || error("l'état de base porte des covariables : la référence F3 part d'une base SANS covariable")
# Même résolution de la chaîne de transit que `reinsert_discovered.jl` : un candidat et sa référence
# doivent porter la MÊME structure.
const STRUCT_ETAT = String(st.structure)
const _K_ETAT = (haskey(st, :n_transit) && st.n_transit isa Integer) ? Int(st.n_transit) : 0
const _K_ENV = tryparse(Int, get(ENV, "PKDT_B_N_TRANSIT", ""))
const STRUCTURE = begin
    if !occursin("transit", STRUCT_ETAT) || occursin(r"_n\d+$", STRUCT_ETAT)
        STRUCT_ETAT
    else
        k = _K_ETAT > 0 ? _K_ETAT : (_K_ENV === nothing ? 0 : _K_ENV)
        k > 0 || error("CHAÎNE DE TRANSIT NON DÉCLARÉE pour « $STRUCT_ETAT »")
        nom = "$(STRUCT_ETAT)_n$(k)"
        haskey(PK_MODELS, nom) || error("variante « $nom » absente du registre")
        nom
    end
end
PARAM in String.(st.param_names) || error("cible $PARAM absente des paramètres $(st.param_names)")

df = CSV.read(String(st.dataset), DataFrame)
# Comme `reinsert_discovered.jl` et `export_ebe.jl` : chargement SANS facteur. Le moteur reconstruit
# les sujets depuis `source_dataset` avec `source_dv_scale` (adapter.jl, `_saemude_subjects_from_dataset`).
subjects, kept_ids = load_subjects(df)
rows = _m3_subject_rows(df, kept_ids)
init = Dict{String,Float64}(String(n) => Float64(v) for (n, v) in zip(st.param_names, st.theta))
for (i, n) in enumerate(st.param_names)
    i <= length(st.omega) && (init["OM2_$(n)"] = Float64(st.omega[i]))
end
init["SIGMA_PROP"] = Float64(st.sigma_prop); init["SIGMA_ADD"] = Float64(st.sigma_add)
const MASQUE = Vector{Bool}(st.iiv_mask)
const ERR = Symbol(lowercase(String(st.residual_error)))
const FORMES = copy(M6_DEFAULT_SHAPES)

# Les paires (covariable, forme) que le moteur accepte pour CETTE covariable.
paires = Tuple{String,String}[]
for c in COVS
    vals = col_as_float(rows, c)
    for f in _m6_shape_candidates(vals, FORMES)
        push!(paires, (c, f))
    end
end
@printf("état %s · structure %s · cible %s · %d paire(s) covariable × forme · graine %d\n",
        JD, STRUCTURE, PARAM, length(paires), GRAINE)
flush(stdout)

nomfic(es) = joinpath(OUT, "REF_" * join(["$(c)_$(f)" for (c, f) in es], "+") * ".json")

function ajuste(es::Vector{Tuple{String,String}})
    f_out = nomfic(es)
    isfile(f_out) && return JSON3.read(read(f_out, String))
    effets = [CovariateEffect(covariate=c, parameter=PARAM, shape=f, source="reference_bibliotheque_F3")
              for (c, f) in es]
    cm = _covariate_map_for_effects(df, String.(kept_ids), effets; context="F3 référence")
    opts = default_saem_options(n_burnin=Int(st.n_burnin), n_conv=Int(st.n_conv), n_se=0, seed=GRAINE)
    t = time()
    f = try
        engine_fit(SaemUDEEngine(), STRUCTURE, subjects, init; opts=opts, iiv_mask=MASQUE,
                   compute_se=true, residual_error=ERR, covariate_effects=effets,
                   subject_covariates=cm, source_dataset=String(st.dataset),
                   source_dv_scale=Float64(st.dv_scale))
    catch err
        println("   exception : ", first(sprint(showerror, err), 120)); nothing
    end
    d = f === nothing ? nothing : (try f.native.diagnostics catch; nothing end)
    bi = (d isa AbstractDict && get(d, "bic_interpretable", nothing) isa Bool) ? Bool(d["bic_interpretable"]) : nothing
    fini = f !== nothing && isfinite(f.bic)
    r = Dict("format" => "F3_REF v1", "effets" => [Dict("covariate" => c, "shape" => s,
                 "forme_appliquee" => _m6_normalized_shape(s, col_as_float(rows, c))) for (c, s) in es],
             "parameter" => PARAM, "structure" => STRUCTURE, "graine" => GRAINE,
             "bic" => fini ? f.bic : nothing, "ofv" => fini ? f.ofv : nothing,
             "betas" => fini ? Float64.(f.betas) : nothing,
             "converged" => fini ? Bool(f.converged) : nothing, "bic_interpretable" => bi,
             "n_sujets" => length(kept_ids), "bic_base" => Float64(st.bic),
             "duree_s" => round(time() - t; digits=1),
             "clinical_use" => false, "research_poc_only" => true)
    open(f_out, "w") do io; JSON3.pretty(io, r); write(io, "\n"); end
    @printf("   %-34s BIC %s · interprétable %s · %.0f s\n", join(["$c/$s" for (c, s) in es], " + "),
            fini ? @sprintf("%.3f", f.bic) : "—", string(bi), time() - t)
    flush(stdout)
    return JSON3.read(read(f_out, String))
end

valide(r) = r.bic !== nothing && r.bic_interpretable !== false

println("── R1 : une forme fixe")
r1 = [(p, ajuste([p])) for p in paires]
ok1 = [(p, r) for (p, r) in r1 if valide(r)]
isempty(ok1) && error("aucun ajustement R1 interprétable : pas de référence")
best1 = ok1[argmin([Float64(r.bic) for (_, r) in ok1])]
@printf("R1 = %s/%s · BIC %.3f\n", best1[1][1], best1[1][2], Float64(best1[2].bic))

println("── R2 : le meilleur second effet, ajouté à R1")
autres = [p for p in paires if p[1] != best1[1][1]]
r2 = [(p, ajuste([best1[1], p])) for p in autres]
ok2 = [(p, r) for (p, r) in r2 if valide(r)]
best2 = isempty(ok2) ? nothing : ok2[argmin([Float64(r.bic) for (_, r) in ok2])]

res = Dict("format" => "F3_REF_RESUME v1", "parameter" => PARAM, "structure" => STRUCTURE, "graine" => GRAINE,
           "covariables_offertes" => COVS, "n_paires" => length(paires),
           "R1" => Dict("effet" => collect(best1[1]), "bic" => Float64(best1[2].bic),
                        "n_ajustements" => length(r1), "n_interpretables" => length(ok1)),
           "R2" => best2 === nothing ? nothing :
                   Dict("effets" => [collect(best1[1]), collect(best2[1])], "bic" => Float64(best2[2].bic),
                        "n_ajustements" => length(r2), "n_interpretables" => length(ok2)),
           "bic_base" => Float64(st.bic), "selection_non_facturee" => true,
           "clinical_use" => false, "research_poc_only" => true)
open(joinpath(OUT, "REF_BIBLIOTHEQUE_$(PARAM).json"), "w") do io; JSON3.pretty(io, res); write(io, "\n"); end
println("écrit : ", joinpath(OUT, "REF_BIBLIOTHEQUE_$(PARAM).json"))
