# SAEM-UDE Julia Engine

`clinical_use=false` · `research_poc_only=true`

This directory is intentionally separate from `pillars/pillar_B_appjp/julia`.
It contains a general-purpose SAEM estimator: it receives a fully specified
NLME model and a NONMEM-like dataset, then estimates population parameters,
diagonal or full random-effect covariance, optional diagonal or full
inter-occasion variability, residual error and fixed-effect uncertainty. The
caller can choose which parameters carry interindividual or inter-occasion
random effects. Model selection, Pillar A priors, Pillar C arbitration and the
XGBoost policy are out of scope for this core; fit diagnostics consumable by an
XGBoost adjudicator are exported.

## Current Scope

- NONMEM/Monolix/nlmixr2/Pumas-like CSV input: `ID`, `DV/Y/OBSERVATION` and an
  analysis time column. Numeric `TIME` is preferred; if `TIME` is absent or
  clock-like/non-numeric, `NOMTIME/NOMINAL TIME`, `NTIME`, `ELAPSED` and `TAD`
  are accepted as ordered fallbacks without overwriting a real `TIME` column.
  Absolute `DATETIME` columns, `DATE` + clock `TIME`, and clock-only `TIME`
  profiles are converted per subject to elapsed hours; clock-only profiles
  handle midnight rollover in row order.
  Optional `EVID,AMT,CMT,MDV` are supported, `IGNORE`/`DROP` row filters are
  applied before validation and loading, with deterministic `ADDL/II`
  expansion, `OCC/OCCASION` occasion tags, distinct NONMEM `SS=1` replacement
  and `SS=2` additive-superposition semantics, exact bolus `SS`
  predictions for the built-in analytic 1-cmt models, exact `SS` IV infusion
  predictions for `one_cmt_iv`, iterative generic/UDE `SS` replay for bolus and
  non-overlapping/continuous infusions plus finite `ss_backfill` fallback,
  case-insensitive standard headers/aliases (`id,time,amt,evid,cmt,dv,dvid`,
  `observation`, `obs id`, `admid`),
  quoted CSV fields, comma/semicolon/tab delimiters, decimal-comma numeric
  fields, zero observations, inferred `EVID` from positive `AMT` when `EVID`
  is absent, and simultaneous dose+observation rows when both `AMT` and a
  finite observation are present. Optional `RATE` plus `DUR/DURATION/TINF`
  infusions are supported. NONMEM/nlmixr2 `RATE=-2` is accepted when an
  explicit duration column is present or when the model has a positive duration
  parameter such as `DUR`, `D1` or `TINF`; `RATE=-1` is accepted when the model
  has a positive rate parameter such as `RATE` or `R1`. Built-in oral lag-time
  models expose a positive `TLAG` parameter and replay the same input dose rows
  at the delayed event time.
- NONMEM event semantics:
  - `EVID=1`: dose;
  - `EVID=3`: reset compartments and active infusions;
  - `EVID=4`: reset, then dose at the same time.
- Explicit event replay with RK4 integration, including active infusion rates.
- Built-in fixed-structure models for early benchmarks:
  - `one_cmt_oral`
  - `one_cmt_oral_lag` / `one_cmt_oral_tlag` / `one_cmt_oral_alag` with
    first-order absorption and `TLAG`
  - `one_cmt_iv`
  - `one_cmt_iv_duration` / `one_cmt_iv_dur` for `RATE=-2` model-duration tests
  - `one_cmt_iv_rate` for `RATE=-1` model-rate tests
  - `two_cmt_iv` with central/peripheral distribution (`CL,Q,V,VP`)
  - `two_cmt_oral` with first-order absorption plus central/peripheral
    distribution (`KA,CL,Q,V,VP`)
  - `two_cmt_oral_lag` / `two_cmt_oral_tlag` / `two_cmt_oral_alag` with
    first-order absorption, central/peripheral distribution and `TLAG`
  - Michaelis-Menten elimination variants for the AppJP lattice:
    `one_cmt_oral_mm`, `one_cmt_oral_lag_mm`, `one_cmt_iv_duration_mm`,
    `one_cmt_iv_rate_mm`, `one_cmt_oral_transit_mm`, `two_cmt_oral_mm`,
    `two_cmt_oral_lag_mm`, `two_cmt_iv_duration_mm`,
    `two_cmt_iv_rate_mm` and `two_cmt_oral_transit_mm`, using `Vmax/Km`
    instead of `CL`.
- Optional UDE flux term on elimination:
  - disabled by default;
  - `linear_residual`: `elim = CL*C + ALPHA_UDE*K_UDE*C`.
  - custom `UDEFlux(kind, param_names, flux)` callbacks are accepted; `flux`
    receives `(theta, names, state, time, volume, concentration)` and returns an
    additional elimination flux.
- SAEM with random-walk MH, burn-in proposal adaptation and Robbins-Monro
  smoothing.
- Omega structure:
  - default diagonal Omega;
  - optional full covariance Omega with positive-definite projection via
    `SAEMOptions(omega_structure=:full)`;
  - optional per-parameter IIV mask via `fit_saem(...; iiv_mask=[...])`, so
    inactive parameters keep `eta=0`, zero Omega rows/columns and no Omega BIC
    penalty.
- Optional IOV:
  - `OCC`, `OCCASION`, `OCCID` or `VISIT` columns are preserved on doses and
    observations;
  - `fit_saem(...; iov_mask=[...])` estimates patient-level eta plus
    occasion-level kappa for active parameters;
  - `SAEMOptions(iov_structure=:full)` estimates a full kappa covariance across
    active IOV parameters; the default is diagonal;
  - approximate IOV variance SE/%RSE are exported when `compute_se=true`;
  - IOV currently assumes occasions can be evaluated as separable
    dosing/observation slices.
- Residual error models: additive, proportional or combined
  additive/proportional, estimated by likelihood in the SAEM loop.
- NONMEM-style censoring:
  - `BLQ`/`BQL` marks left-censored observations;
  - `CENS=1/left`, `CENS=-1` or `CENS=2/right`, and `CENS=3/interval` are
    supported;
  - `LLOQ` or `LOQ` supplies the lower censoring limit, and `ULOQ` supplies the
    upper limit for right/interval censoring;
  - Monolix-style limits in the observation column are accepted for left/right
    censoring, and `LIMIT` can provide the second bound for interval censoring;
  - censored observations contribute CDF/survival/interval probabilities to
    the likelihood and are excluded from direct residual-error moment starts.
- Generic covariate effects via `CovariateEffect(covariate, parameter)`;
  covariate values are loaded per subject and betas are estimated in the same
  SAEM M-step as fixed effects. When an occasion column is present, covariate
  medians are also retained per occasion; IOV occasion slices use those
  occasion-level values and the JSON/XGBoost contract exports counters for
  loaded, occasion-level and occasion-varying covariates. When a covariate
  changes within a subject/occasion, NONMEM-style last-observation-carried-
  forward values are used in the generic prediction path and the contract
  exports time-varying covariate counters. More advanced interpolation and
  overlapping multi-occasion timelines remain roadmap work.
- Post-fit population inference:
  - finite-difference Hessian of the conditional objective;
  - raw-scale and natural-scale covariance matrices;
  - SE and `%RSE` for fixed effects and covariate betas;
  - approximate SE and `%RSE` for Omega components using an EBE/Wishart moment
    approximation;
  - approximate SE and `%RSE` for active residual-error sigmas using a
    conditional residual Hessian;
  - `covariance_status` reports `ok`, `projected_spd`, `not_computed` or a
    failure reason; top-level `fit_converged`, `covariance_converged`,
    `covariance_usable`, `diagnostics_converged` and `fim_condition_number`
    separate estimator convergence from uncertainty diagnostics.
- Post-fit diagnostics for benchmark/XGBoost contracts:
  - subject EBEs and individual estimates;
  - `eta_shrinkage` / `eta_shrinkage_pct` top-level JSON diagnostics plus
    XGBoost aliases such as `eta_shrinkage_CL` and `eta_shrinkage_median_pct`;
  - `PRED/IPRED`, `RES/IRES`, `IWRES` and CWRES-like residuals, with `DVID`
    preserved when provided;
  - absorption/distribution/elimination phase residual summaries;
  - data-shape curve features on the median profile: log-linear elimination
    segments/breaks, terminal slope, rise curvature, `Cmax`, `Tmax`, `AUC` and
    `Cmax/AUC`;
  - lightweight parametric VPC and prediction-corrected VPC over the observed
    design, with 50/90% interval coverage, median prediction error, tail miss
    fractions, deterministic equal-count time-bin summaries and stratified
    summaries by `DVID` and occasion;
  - under IOV, VPC/pcVPC simulations draw a shared patient eta and an
    occasion-specific kappa rather than collapsing both levels into one
    per-occasion variance;
  - `xgboost_features` with OFV/BIC/AIC, fixed/Omega/sigma RSE, Omega CV,
    shrinkage, covariance/FIM status flags, IWRES, CWRES, phase diagnostics,
    data-shape features, VPC/pcVPC
    global, bin-wise and DVID/occasion-stratified features, v0.7.x design
    proxies/interactions, availability flags, DVID endpoint counters, IOV counters,
    occasion-varying covariate counters, NONMEM event counters and lag-time
    availability/event counters;
  - compatibility aliases for historical XGBoost bridges: `rse_median`,
    `cwres_abs_median`, `omega_condition`, `sigma`, `vpc_coverage`,
    `pcvpc_coverage`, `delta_bic_vs_best` and `parameter_recovery_error`.
- `DVID` is preserved as an observation/end-point tag in residual, VPC and
  XGBoost outputs. Prediction uses the model's `CMT` state mapping; the 2-cmt
  built-ins can therefore emit central and peripheral concentrations through
  `CMT=1/2` for IV or `CMT=2/3` for oral. Fully separate named-output
  likelihoods remain roadmap work.
- Defaults are benchmark-oriented (`n_burnin=240`, `n_em=760`,
  `mh_per_iter=12`); tests and smoke runs can override them with shorter
  options.

## Estimator Contract

The engine is a library-level estimator, not a Pillar B policy module. The
stable boundary is:

1. caller provides data, a model structure, initial parameters and options;
2. the model may be mechanistic, ODE-based or UDE-augmented, as long as it
   exposes a prediction/RHS contract;
3. SAEM estimates population fixed effects, interindividual variability,
   residual error and subject EBEs;
4. upstream/downstream systems consume the fit but do not alter the estimator
   algorithm.

Pillar A/C can propose model structures, covariates, priors, plausibility
checks or downstream arbitration. They should not be embedded in the SAEM core.
For robust production-style use, call `fit_saem_replicates(...)` and inspect
`theta_rsd_pct`, `n_converged` and the selected seed before accepting the fit.

Minimal custom UDE:

```julia
ude = UDEFlux(:custom_linear_sink, ["K_UDE"]) do theta, names, u, t, v, c
    k = theta[findfirst(==("K_UDE"), names)]
    return k * c
end
model = builtin_model("one_cmt_iv"; ude=ude)
```

Minimal covariate effect:

```julia
subjects = load_nonmem_csv("theophylline.csv"; covariate_columns=["WT"])
effect = CovariateEffect("WT", "CL"; center=70.0, scale=10.0)
fit = fit_saem(builtin_model("one_cmt_oral"), subjects;
               covariate_effects=[effect])
```

Minimal active-IIV declaration:

```julia
fit = fit_saem(builtin_model("one_cmt_oral"), subjects;
               iiv_mask=[true, true, false])  # IIV on KA and CL, no IIV on V
```

Minimal IOV declaration:

```julia
subjects = load_nonmem_csv("multi_occasion.csv")
fit = fit_saem(builtin_model("one_cmt_iv"), subjects;
               iiv_mask=[true, true],
               iov_mask=[true, false])  # IOV on CL only
```

Full IOV covariance:

```julia
fit = fit_saem(builtin_model("one_cmt_iv"), subjects;
               iiv_mask=[true, true],
               iov_mask=[true, true],
               options=SAEMOptions(iov_structure=:full))
```

## nlmixr2 Translation Position

A line-by-line translation of nlmixr2 is not the right path. nlmixr2 is GPL and
is tightly coupled to R/rxode2 code generation and its own model DSL. The safe
and maintainable route is a clean-room Julia implementation of the published
SAEM ideas and observable engine behavior, while benchmarking against nlmixr2,
Monolix and Pumas/DeepPumas.

Useful concepts to mirror without copying implementation:

- burn-in and smoothing phases;
- adaptive MCMC exploration of individual random effects;
- robust residual-error M-step;
- multiple chains or Monte Carlo samples per iteration;
- covariance/RSE estimation after convergence;
- clear diagnostics for convergence, shrinkage, residuals and failed fits.

## Smoke Test

```bash
/scratch/berrap03/opt/julia-1.10.9/bin/julia --project=engines/saem_ude_julia \
  engines/saem_ude_julia/test/runtests.jl
```

## Fit One Benchmark Dataset

```bash
/scratch/berrap03/opt/julia-1.10.9/bin/julia --project=engines/saem_ude_julia \
  engines/saem_ude_julia/scripts/run_fit.jl \
  --dataset pillars/pillar_B_appjp/data/monolix_bench/theophylline.csv \
  --model one_cmt_oral \
  --out artifacts/saem_ude_julia/theophylline_one_cmt_oral.json \
  --ss_backfill 10
```

The CLI also accepts `--vpc_nsim INT` to increase parametric VPC simulations for
benchmark runs.

The JSON/XGBoost contract can be validated and materialized as a schema:

```bash
python engines/saem_ude_julia/scripts/validate_fit_contract.py \
  --fits artifacts/saem_ude_julia/theophylline_one_cmt_oral.json \
  --write-xgb-schema engines/saem_ude_julia/xgb_features_schema.json
```

The benchmark harness in `scripts/benchmark_monolix_datasets.jl` runs the three
Monolix example datasets with fixed structures. `scripts/run_nlmixr2_reference.R`
generates matching nlmixr2 SAEM references when an R environment with
`nlmixr2`/`rxode2` is available. `scripts/summarize_reference_benchmark.py`
then writes `artifacts/saem_ude_julia/BENCHMARK_SUMMARY.md` and a normalized
benchmark manifest at
`artifacts/saem_ude_julia/reference_benchmark_normalized.json`.
The benchmark harness uses explicit per-case residual-error models: the oral
datasets default to `combined` for numerical robustness with zero observations,
and Tobramycin defaults to `proportional` to match the IV reference behavior.
The `--residual_error` flag overrides this when a uniform protocol is needed.

Reference outputs from Monolix, Pumas or another engine can be added without
changing the Julia fit contract. The normalizer accepts Monolix
`populationParameters.txt`, Pumas `coeftable(infer(...))` exports and generic
parameter CSV exports. Residual tables and individual ETA/theta tables can be
attached through `--reference-residual-csv` and `--reference-individual-csv`.
VPC and prediction-corrected VPC diagnostic rows can be attached through
`--reference-vpc-csv` and `--reference-pcvpc-csv`:

```bash
python engines/saem_ude_julia/scripts/normalize_reference_outputs.py \
  --monolix-population theophylline:one_cmt_oral:MONOLIX/populationParameters.txt \
  --pumas-coeftable theophylline:one_cmt_oral:PUMAS/coeftable.csv \
  --reference-residual-csv monolix_saem:theophylline:one_cmt_oral:MONOLIX/residuals.csv \
  --reference-individual-csv monolix_saem:theophylline:one_cmt_oral:MONOLIX/individualParameters.txt \
  --reference-vpc-csv monolix_saem:theophylline:one_cmt_oral:MONOLIX/vpc.csv \
  --require-engine saem_ude_julia --require-engine nlmixr2_saem \
  --require-engine monolix_saem --require-engine pumas_saem \
  --validate
```

Directory-level ingestion is also available through `--monolix-dir` and
`--pumas-dir`; the script searches per-case folders such as
`DATASET__MODEL/populationParameters.txt` and `DATASET__MODEL/coeftable.csv`.
For nlmixr2, `run_nlmixr2_reference.R` writes `*_residuals.csv`, `*_ranef.csv`
and `*_individual.csv` when the fitted object exposes them, and the normalizer
automatically attaches those files next to the existing `*_parFixedDf.csv`
prefix.
Monolix `omega_*` values are treated as standard deviations and normalized to
Omega diagonal variances. Pumas `relative_se` is treated as a fraction and
normalized to `%RSE`. The generic CSV fallback accepts broad column names for
`kind/type`, `parameter/name`, `value/estimate`, `se/std_error` and
`rse_pct/%RSE`. Residual normalization accepts broad `PRED/IPRED/IWRES/CWRES`
aliases and emits summary metrics; individual tables are used to normalize EBEs
and derive ETA shrinkage when Omega is available. VPC/pcVPC normalization accepts
broad percentile aliases (`p05/p25/p50/p75/p95`, interval lower/upper aliases)
and emits coverage, bin-count and median-error summaries.

The normalized comparison gate compares selected observable quantities against a
chosen reference engine. It does not use absolute OFV/BIC for pass/fail:

```bash
python engines/saem_ude_julia/scripts/compare_reference_benchmark.py \
  --reference-engine nlmixr2_saem \
  --target-engine saem_ude_julia \
  --metric theta --metric residual --metric shrinkage \
  --metric residual_table --metric ebe_table --metric individual_theta_table \
  --metric vpc --metric pcvpc --metric vpc_table --metric pcvpc_table \
  --max-theta-rel-pct 8 \
  --require-table-complete
```

The table-level metrics compare matched residual rows and individual estimates
when those exports are present. Residual rows are keyed by the subject, time,
endpoint, occasion and compartment fields shared by both engines; individual
tables are keyed by shared subject and occasion fields. `--require-table-complete`
makes the gate fail when a reference row/value is absent from the target.
VPC/pcVPC table metrics use the same shared-field strategy over subject, time,
endpoint, occasion, compartment and bin identifiers.

Full Omega smoke option:

```julia
fit = fit_saem(model, subjects;
               options=SAEMOptions(omega_structure=:full))
```

CLI IIV mask:

```bash
/scratch/berrap03/opt/julia-1.10.9/bin/julia --project=engines/saem_ude_julia \
  engines/saem_ude_julia/scripts/run_fit.jl \
  --dataset pillars/pillar_B_appjp/data/monolix_bench/theophylline.csv \
  --model one_cmt_oral \
  --iiv KA,CL \
  --out artifacts/saem_ude_julia/theophylline_ka_cl_iiv.json
```

For run-to-run stability:

```bash
/scratch/berrap03/opt/julia-1.10.9/bin/julia --project=engines/saem_ude_julia \
  engines/saem_ude_julia/scripts/benchmark_stability.jl --seeds 2026,2027,2028
```

Validation gate:

```bash
python engines/saem_ude_julia/scripts/validate_benchmark.py
```

Single-fit contract gate for XGBoost/benchmark JSON outputs:

```bash
python engines/saem_ude_julia/scripts/validate_fit_contract.py \
  --fits artifacts/saem_ude_julia/monolix_bench
```

Export fitted-candidate features for an XGBoost adjudicator:

```bash
python engines/saem_ude_julia/scripts/export_xgb_features.py \
  --fits artifacts/saem_ude_julia/monolix_bench \
  --out artifacts/saem_ude_julia/candidate_xgb_features.csv \
  --dataset-id monolix_bench
```

The exporter also emits v0.7.8-compatible `tested_structure_*`,
`tested_absorption_*`, `tested_distribution_*`, `tested_elimination_*` and
`estimator_saem` columns. The 279 `prof_*` profile features remain the
responsibility of `xgb_profile_structure_bridge.py`, because they are computed
from the raw concentration-time profile before any SAEM fit.

End-to-end local validation used for the current benchmark:

```bash
/scratch/berrap03/opt/julia-1.10.9/bin/julia --project=engines/saem_ude_julia \
  engines/saem_ude_julia/test/runtests.jl
/scratch/berrap03/opt/julia-1.10.9/bin/julia --project=engines/saem_ude_julia \
  engines/saem_ude_julia/scripts/benchmark_monolix_datasets.jl \
  --out artifacts/saem_ude_julia/monolix_bench
/scratch/berrap03/opt/julia-1.10.9/bin/julia --project=engines/saem_ude_julia \
  engines/saem_ude_julia/scripts/benchmark_stability.jl --seeds 2026,2027,2028
python engines/saem_ude_julia/scripts/validate_benchmark.py
python engines/saem_ude_julia/scripts/validate_fit_contract.py \
  --fits artifacts/saem_ude_julia/monolix_bench
python engines/saem_ude_julia/scripts/normalize_reference_outputs.py --validate
python engines/saem_ude_julia/scripts/compare_reference_benchmark.py \
  --reference-engine nlmixr2_saem --target-engine saem_ude_julia \
  --max-theta-rel-pct 8
python engines/saem_ude_julia/scripts/summarize_reference_benchmark.py
```

Fast contract-only smoke:

```bash
/scratch/berrap03/opt/julia-1.10.9/bin/julia --project=engines/saem_ude_julia \
  engines/saem_ude_julia/scripts/benchmark_monolix_datasets.jl \
  --out /tmp/saem_ude_bench_smoke --n_burnin 2 --n_em 2 --mh_per_iter 1 \
  --compute_se 0 --vpc_nsim 4
python engines/saem_ude_julia/scripts/validate_fit_contract.py \
  --fits /tmp/saem_ude_bench_smoke
```
