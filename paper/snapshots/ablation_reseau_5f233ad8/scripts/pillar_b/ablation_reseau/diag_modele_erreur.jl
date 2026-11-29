# ─────────────────────────────────────────────────────────────────────────────
# diag_modele_erreur.jl — règle 1 d'O (12/11), AVANT la pré-inscription de (a) : le modèle d'erreur
# EFFECTIVEMENT ajusté par la référence publiée (REF_FIXED, phase A, `residual_error` non passé) est-il
# celui de l'expression (réinsertion, `residual_error` de l'état passé) ? Lu sur le POINT EMPLOYÉ —
# `err_model`, `sigma_add`, `sigma_prop` et le `residual_error` des diagnostics natifs de chaque
# ajustement — et non sur l'option.
#
# Trois ajustements de F1b_r01 (cible V), chacun recopié de son script avec SES conditions, et chacun
# TÉMOIN de sa recopie : son BIC doit rendre AU BIT la valeur publiée, sinon la ligne est refusée.
#   (1) REF WT/linear      — f1_phase_a.jl A3 : départ NCA, OPTS 150/150 graine 2026, compute_se=false
#   (2) R1 WT/linear       — f3_ref_bibliotheque.jl : départ θ de l'état, residual_error de l'état
#   (3) expression (cand_8) — reinsert_discovered.jl, bras AVEC : départ θ de l'état, k = 3 facturées
# Aucun code de thèse modifié. clinical_use=false · research_poc_only=true
# Usage : PKDT_B_REPO_RACINE=<worktree ff096a8d> julia --project=<…>/julia diag_modele_erreur.jl <sortie.json>
# ─────────────────────────────────────────────────────────────────────────────
using CSV, DataFrames, JSON3, Printf, Statistics

const RACINE = normpath(ENV["PKDT_B_REPO_RACINE"])
include(normpath(joinpath(RACINE, "pillars", "pillar_B_appjp", "julia", "src", "pillar_b.jl")))
const OUT_F = ARGS[1]
const M = "/nfs/scratch/berrap03/pk-digital-twin-thesis"
const RUN = joinpath(M, "artifacts/pillar_b_f1_n120_ff096a8d/F1b_r01")
const JEU = joinpath(M, "data/sim_f1_n120/F1b_r01.csv")
const STRUCTURE = "1cmt_oral_Ffix"
const PUBLIE = Dict("REF_WT_linear" => -95.89724641104416, "R1_WT_linear" => -93.8664908473024,
                    "expression_cand_8" => -131.1276182239157)

st = JSON3.read(read(joinpath(RUN, "model_state.json"), String))
abspath(JEU) == String(st.dataset) || error("le jeu de l'état n'est pas $JEU : $(st.dataset)")
df = CSV.read(JEU, DataFrame)
subjects, kept_ids = load_subjects(df)
rows = _m3_subject_rows(df, kept_ids)
transformed, _ = _m3_transformed_covariates(rows, candidate_covariate_columns(df, rows))

function point(nom, f)
    d = try f.native.diagnostics catch; nothing end
    r = Dict{String,Any}("bic" => f.bic, "ofv" => f.ofv, "bic_publie" => PUBLIE[nom],
                         "au_bit" => f.bic == PUBLIE[nom], "err_model" => String(f.err_model),
                         "sigma_add" => f.sigma_add, "sigma_prop" => f.sigma_prop,
                         "residual_error_natif" => d isa AbstractDict ? get(d, "residual_error", nothing) : nothing)
    @printf("%-18s BIC %.10f (publié %.10f, au bit %s) · err_model %s · σ_add %.6g · σ_prop %.6g · natif %s\n",
            nom, f.bic, PUBLIE[nom], r["au_bit"], r["err_model"], f.sigma_add, f.sigma_prop,
            string(r["residual_error_natif"]))
    flush(stdout)
    return r
end

res = Dict{String,Any}("clinical_use" => false, "research_poc_only" => true, "jeu" => "F1b_r01", "cible" => "V")

# (1) REF_FIXED, recopié de f1_phase_a.jl (A3)
let MASQUE = fill(true, length(PK_MODELS[STRUCTURE].params)),
    OPTS = default_saem_options(n_burnin=150, n_conv=150, n_se=0, seed=2026),
    nca = auto_init_natural(subjects),
    e = CovariateEffect(covariate="WT", parameter="V", shape="linear", source="reference_sweep")
    _m3_pose_reference!(e, transformed)
    cm = _covariate_map_for_effects(df, String.(kept_ids), [e])
    f = engine_fit(SaemUDEEngine(), STRUCTURE, subjects, nca; opts=OPTS, iiv_mask=MASQUE,
                   compute_se=false, covariate_effects=[e], subject_covariates=cm,
                   source_dataset=abspath(JEU), source_dv_scale=1.0)
    res["REF_WT_linear"] = point("REF_WT_linear", f)
end

init = Dict{String,Float64}(String(n) => Float64(v) for (n, v) in zip(st.param_names, st.theta))
for (i, n) in enumerate(st.param_names)
    i <= length(st.omega) && (init["OM2_$(n)"] = Float64(st.omega[i]))
end
init["SIGMA_PROP"] = Float64(st.sigma_prop); init["SIGMA_ADD"] = Float64(st.sigma_add)
const OPTS_ETAT = default_saem_options(n_burnin=Int(st.n_burnin), n_conv=Int(st.n_conv), n_se=0, seed=2026)
const RESIDU = Symbol(lowercase(String(st.residual_error)))
const MASQUE_ETAT = Vector{Bool}(st.iiv_mask)

# (2) R1, recopié de f3_ref_bibliotheque.jl
let e = CovariateEffect(covariate="WT", parameter="V", shape="linear", source="reference_bibliotheque_F3")
    cm = _covariate_map_for_effects(df, String.(kept_ids), [e]; context="F3 référence")
    f = engine_fit(SaemUDEEngine(), STRUCTURE, subjects, init; opts=OPTS_ETAT, iiv_mask=MASQUE_ETAT,
                   compute_se=true, residual_error=RESIDU, covariate_effects=[e],
                   subject_covariates=cm, source_dataset=String(st.dataset),
                   source_dv_scale=Float64(st.dv_scale))
    res["R1_WT_linear"] = point("R1_WT_linear", f)
end

# (3) expression retenue, recopiée du bras AVEC de reinsert_discovered.jl (aucun sujet omis sur F1b_r01)
let nn = joinpath(RUN, "cand_8"),
    md = JSON3.read(read(joinpath(nn, "NNPYSR_V.json"), String)),
    zdf = CSV.read(joinpath(nn, "NNPYSR_Z_V.csv"), DataFrame)
    cle = "subject_id" in names(zdf) ? "subject_id" : "ID"
    zmap = Dict{String,Float64}(string(r[cle]) => Float64(r.z_i) for r in eachrow(zdf) if r.z_i !== missing)
    zb = [zmap[id] for id in String.(kept_ids)]
    zc = mean(zb)
    tr = copy(transformed)
    tr["NNPYSR_V"] = (z=Vector{Float64}(zb .- zc), kind="discovered_nn_pysr", center=zc, scale=1.0)
    k = Int(md.k_constants)
    e = CovariateEffect(covariate="NNPYSR_V", parameter="V", shape="exp", source="discovered_nn_pysr",
                        k_constants=k, expression=String(md.expression), center=zc, scale=1.0)
    cm = _m3_covariate_map(String.(kept_ids), tr, [e])
    f = engine_fit(SaemUDEEngine(), STRUCTURE, subjects, init; opts=OPTS_ETAT, iiv_mask=MASQUE_ETAT,
                   compute_se=true, residual_error=RESIDU, covariate_effects=[e], subject_covariates=cm,
                   extra_bic_params=k, source_dataset=String(st.dataset), source_dv_scale=Float64(st.dv_scale))
    res["expression_cand_8"] = point("expression_cand_8", f)
end

res["meme_modele_d_erreur"] = length(unique(res[k]["err_model"] for k in keys(PUBLIE))) == 1
res["recopies_au_bit"] = all(res[k]["au_bit"] for k in keys(PUBLIE))
open(OUT_F, "w") do io; JSON3.pretty(io, res); write(io, "\n") end
println("même modèle d'erreur : ", res["meme_modele_d_erreur"], " · recopies au bit : ", res["recopies_au_bit"])
println("écrit : ", OUT_F)
