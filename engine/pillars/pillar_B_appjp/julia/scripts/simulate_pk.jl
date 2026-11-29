#!/usr/bin/env julia
# ─────────────────────────────────────────────────────────────────────────────
# simulate_pk.jl — génère des jeux de données simulés de DIFFÉRENTS modèles PK,
# avec covariables et vérité connues, pour tester le pipeline.
#
# Scénarios (écrits dans data/) :
#   sim_1cmt_fo       1-cmt 1er ordre      ; vérité CYP→CL
#   sim_2cmt_fo       2-cmt 1er ordre      ; vérité CYP→CL + WT→V1 (allométrie)
#   sim_2cmt_transit  2-cmt transit (Woillard-like) ; vérité ST→KTR + CYP→CL + HT→CL
#   sim_2cmt_mm       2-cmt élim. Michaelis-Menten ; vérité saturable (test UDE)
#
# Tous : DV en unités modèle (mg/L) → utiliser --dv_scale 1.0.
# Usage : julia --project=. julia/scripts/simulate_pk.jl [n_subjects] [seed]
# ─────────────────────────────────────────────────────────────────────────────
const SRC = normpath(joinpath(@__DIR__, "..", "src"))
include(joinpath(SRC, "base_utils.jl"))
include(joinpath(SRC, "pk_engine.jl"))

const DATA = normpath(joinpath(@__DIR__, "..", "..", "data"))
N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 80
SEED = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 2026
TIMES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]

function covariates(rng, n)
    (WT=clamp.(randn(rng,n).*12 .+ 70, 45, 120), CYP=Float64.(rand(rng,n).<0.4),
     ST=Float64.(rand(rng,n).<0.5), HT=clamp.(randn(rng,n).*5 .+ 40, 25, 55),
     SEX=Float64.(rand(rng,n).<0.5), AGE=clamp.(randn(rng,n).*12 .+ 50, 20, 80),
     NOISE=randn(rng,n))
end

# Simule un scénario et écrit le CSV NONMEM-like.
function simulate(name, modelname, base, theta_fn, cov; ii=12.0, dose=5.0,
                  iiv=0.2, sprop=0.1, seed=SEED)
    rng = MersenneTwister(seed); m = PK_MODELS[modelname]; np = length(m.params)
    rows = NamedTuple[]
    for i in 1:N
        eta = randn(rng, np) .* iiv
        th = theta_fn(base, cov, i) .* exp.(eta)
        y = safe_predict_model(m, th, TIMES, dose, ii)
        # ligne de dose
        push!(rows, (ID=i, TIME=0.0, EVID=1, AMT=dose, DV=0.0, CMT=1, SS=1, II=ii, MDV=1,
                     WT=cov.WT[i], CYP=cov.CYP[i], ST=cov.ST[i], HT=cov.HT[i],
                     SEX=cov.SEX[i], AGE=cov.AGE[i], NOISE=cov.NOISE[i]))
        for (k, t) in enumerate(TIMES)
            isfinite(y[k]) || continue
            dv = max(y[k] * (1 + sprop*randn(rng)), 1e-6)
            push!(rows, (ID=i, TIME=t, EVID=0, AMT=0.0, DV=round(dv,digits=6), CMT=2, SS=1, II=0.0, MDV=0,
                         WT=cov.WT[i], CYP=cov.CYP[i], ST=cov.ST[i], HT=cov.HT[i],
                         SEX=cov.SEX[i], AGE=cov.AGE[i], NOISE=cov.NOISE[i]))
        end
    end
    path = joinpath(DATA, "$name.csv"); CSV.write(path, DataFrame(rows))
    println("  écrit $path  (N=$N, modèle=$modelname)")
end

rng = MersenneTwister(SEED); cov = covariates(rng, N)
ensure_dir(DATA)
println("Génération de données simulées (N=$N, seed=$SEED) :")

# 1cmt fo : [KA,CL,V], vérité CYP→CL (×1.5)
simulate("sim_1cmt_fo", "1cmt_transit_Ffix",  # transit avec KTR rapide ≈ 1er ordre
    [3.0, 20.0, 100.0], (b,c,i)->[b[1], b[2]*exp(0.405*c.CYP[i]), b[3]], cov)

# 2cmt fo : [KA,CL,Q,V1,V2], vérité CYP→CL + WT→V1 (allométrie exp 1)
simulate("sim_2cmt_fo", "2cmt_oral_Ffix",
    [2.0, 21.2, 79.0, 486.0, 271.0],
    (b,c,i)->[b[1], b[2]*exp(0.405*c.CYP[i]), b[3], b[4]*(c.WT[i]/70)^1.0, b[5]], cov)

# 2cmt transit (Woillard-like) : [KTR,CL,Q,V1,V2], vérité ST→KTR + CYP→CL + HT→CL
simulate("sim_2cmt_transit", "2cmt_transit_Ffix",
    [3.34, 21.2, 79.0, 486.0, 271.0],
    (b,c,i)->[b[1]*exp(0.425*c.ST[i]), b[2]*exp(0.693*c.CYP[i])*(c.HT[i]/40)^(-1.14), b[3], b[4], b[5]], cov)

# 2cmt MM (élimination saturable) : [KA,Vmax,Km,Q,V1,V2], pour tester la boucle UDE
simulate("sim_2cmt_mm", "2cmt_fo_mm_Ffix",
    [2.0, 8.0, 0.05, 79.0, 300.0, 271.0],
    (b,c,i)->[b[1], b[2]*exp(0.3*c.CYP[i]), b[3], b[4], b[5], b[6]], cov; dose=8.0)

# 1cmt 1er ordre VRAI : [KA,CL,V], vérité CYP→CL
simulate("sim_1cmt_oral", "1cmt_oral_Ffix",
    [1.5, 20.0, 100.0], (b,c,i)->[b[1], b[2]*exp(0.405*c.CYP[i]), b[3]], cov)

# 1cmt MM (élim. saturable, 1 compartiment) : [KA,Vmax,Km,V], vérité CYP→Vmax
simulate("sim_1cmt_mm", "1cmt_fo_mm_Ffix",
    [2.0, 8.0, 0.05, 100.0], (b,c,i)->[b[1], b[2]*exp(0.3*c.CYP[i]), b[3], b[4]], cov; dose=8.0)

println("Terminé. Lancer le pipeline avec --dv_scale 1.0 sur ces fichiers.")
