# Symbolic covariate discovery (optional)

This is the optional discovery layer described in the article. It runs separately from the M0–M10
chain and is not started by the interface. Starting from a fitted GOOD AM model:

1. the individual random effects (empirical Bayes estimates) are exported;
2. an ensemble of small neural networks learns them from the covariates, and symbolic regression
   (PySR 1.5.10) approximates the network with explicit expressions;
3. each expression is re-inserted in the model as a covariate, `θ·exp(β·z)`, the model is refitted,
   and BIC decides, with the expression's constants penalised.

The code is in `engine/scripts/pillar_b/` (`export_ebe.jl`, `reinsert_discovered.jl`) and
`engine/src/pkdt/pillar_b/discovery/`. Its comments are in French.

## Environment

PySR needs its own Python 3.10 environment and a Julia package environment, pinned here to the
versions used in the article. After `./install.sh`:

```bash
discovery/setup_pysr_env.sh .venv_pysr      # on a shared cluster, run it on a compute node
```

## Run

Start from a finished GOOD AM run whose model does **not** contain the covariate effect under
investigation. `RUN` is the run's `out/` folder (absolute path), `P` the target parameter.

```bash
set -a; . ./goodam.env; set +a               # GOODAM_JULIA and JULIA_DEPOT_PATH, written by install.sh
RUN=/path/to/goodam/runs/<run>/out; P=CL
cd engine

# 1. Export the individual random effects (writes M3_ebe_patient.csv and M3_ebe.json in $RUN)
"$GOODAM_JULIA" --project=pillars/pillar_B_appjp/julia scripts/pillar_b/export_ebe.jl "$RUN"

# 2. Neural networks + symbolic regression (writes the candidates in $RUN/discovery_$P/cand_<i>/)
PYTHONPATH=src PYTHON_JULIAPKG_EXE="$GOODAM_JULIA" PYTHON_JULIAPKG_OFFLINE=yes \
  ../.venv_pysr/bin/python -m pkdt.pillar_b.discovery.nn_pysr_covariates \
  --ebe-csv "$RUN/M3_ebe_patient.csv" --ebe-json "$RUN/M3_ebe.json" --param "$P" --out "$RUN/discovery_$P"

# 3. Re-insert each candidate, refit, and print the BIC with and without it
for c in "$RUN/discovery_$P"/cand_*/; do
  "$GOODAM_JULIA" --project=pillars/pillar_B_appjp/julia scripts/pillar_b/reinsert_discovered.jl "$RUN" "$P" "$c"
done
```

Step 2 stops without proposing anything when η-shrinkage on `P` exceeds 30 %, when fewer than 30
subjects are available, or when the network does not predict better than a constant out of fold.
Only expressions with at least one covariate and a complexity of 15 or less are kept. In the article,
a discovery required a BIC improvement of more than 6 points over the best predefined covariate
model, and an equation was then checked on independent data before being reported.

Research use only (`clinical_use=false`). A discovered expression is a statistical proposal, not a
physiological mechanism.
