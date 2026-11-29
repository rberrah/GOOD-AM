# Instantiate and precompile the Julia environment of the GOOD AM engine.
# Usage: julia --project=<engine>/pillars/pillar_B_appjp/julia scripts/instantiate_julia.jl
# The SAEM kernel (engine/engines/saem_ude_julia) declares no package dependency (standard
# library only) and is `include`d by the pillar code, so the pillar project is the only one
# that needs packages.
using Pkg
t0 = time()
Pkg.instantiate()
Pkg.precompile()
using CSV, DataFrames, JSON3, Optim, YAML
println("GOODAM_JULIA_OK julia=", VERSION, " project=", Base.active_project(),
        " seconds=", round(time() - t0; digits=1))
