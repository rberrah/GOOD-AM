# GOOD AM

Automated population pharmacokinetic (popPK) model building, with a point-and-click interface.

GOOD AM takes a NONMEM-style table of doses and concentrations and builds a nonlinear mixed-effects
model in eleven stages (M0 to M10). It proposes and fits candidate structural models, selects
covariate effects, between-subject variability and the residual error model, re-checks its earlier
choices, and exports the final model with its estimates, their precision and diagnostics.
Estimation uses a SAEM engine written in Julia. Three small pre-trained XGBoost models choose the
order in which structures are tried; the choice between fitted models is made on BIC.

> **Research use only (`clinical_use=false`).** GOOD AM has not been validated for patient care.
> Do not use it to choose a dose or to make any clinical decision.

## Requirements

- Linux or macOS (Windows is not supported)
- Python 3.10 to 3.12
- About 2.5 GB of disk space, and internet access for the first install
- Julia 1.10: used if present, downloaded by the installer otherwise

## Install

```bash
git clone https://github.com/rberrah/GOOD-AM.git goodam && cd goodam
./install.sh    # Python environment, Julia 1.10, engine packages, model files (SHA-256 checked)
./run_ui.sh     # then open http://localhost:8501
```

`./install.sh` can be run again safely. Options, as environment variables:

| variable | use |
|---|---|
| `GOODAM_PYTHON_BIN=/usr/bin/python3.11` | your default `python3` is older than 3.10 |
| `GOODAM_JULIA=/path/to/julia` | use an existing Julia 1.10 |
| `GOODAM_INSTALL_PREFIX="srun -p <partition> -c 4 --mem=8G -t 0:30:00"` | SLURM cluster: compile the Julia packages on a compute node |
| `GOODAM_LAUNCH_PREFIX="srun -p <partition> -c 4 --mem=8G -t 12:00:00"` | SLURM cluster: start every model run on a compute node |
| `GOODAM_MODELS_DIR=/path/to/folder` | take the model files from another folder (still checked against `models/MODELS.json`) |
| `PORT=8600 ./run_ui.sh` | serve the interface on another port |

**On a remote machine**, the interface listens on that machine's `localhost` only. Forward the port
and open http://localhost:8501 in your local browser:

```bash
ssh -L 8501:localhost:8501 you@remote-machine    # then: cd goodam && ./run_ui.sh
```

**With Docker:**

```bash
docker build -t goodam .
docker run -p 8501:8501 -v "$PWD/runs:/goodam/runs" goodam
```

**Check the installation** (from the repository root):

| command | what it checks | time |
|---|---|---|
| `./install.sh --selftest` | the SAEM kernel's test suite | ~3 min |
| `.venv/bin/python tests/apptest_pages.py` | every page of the interface, headless, no run started | ~15 s |
| `.venv/bin/python tests/test_engine_messages.py` | the translation of engine messages | seconds |
| `.venv/bin/python tests/test_post_checks.py` | the post-run checks of the model files | seconds |
| `.venv/bin/python scripts/smoke_test.py` | the demo dataset end to end (a real model run) | ~1.5 h |

## Quick start

1. **Data.** On page 1, click **Try the demo** (a simulated dataset, see `demo/README.md`), or
   **See an example result** to open a finished demo run without computing anything. With your own
   file, check the role of each column and describe each covariate (type, unit, meaning), then
   click **Check the data**. Errors block the run; warnings do not.
2. **Run options.** Choose **Quick** (about 1.5 h on the demo) or **Article settings** (hours), set
   the concentration unit, the dose unit and the route, then click **Start the run**.
3. **Progress.** Stages are ticked as the engine writes its checkpoints. You can close the browser;
   the run continues. **Resume** restarts an interrupted run from its last completed stage.
4. **Results.** Structural model, parameters (typical value, RSE, between-subject variability),
   covariate effects, residual error and BIC. You can download a summary and the model manifest.

The demo has one true covariate effect (`CYP` on clearance, ×1.5); its true model is in
`demo/PROVENANCE.json`.

## Demo mode (no Julia)

To explore precomputed results only, Python and three packages are enough:

```bash
pip install streamlit plotly pandas
GOODAM_DEMO=1 streamlit run app/streamlit_app.py
```

The interface then shows the Results, Progress and About pages for the shipped runs: the simulated
demo (`demo/example_run`) and the public datasets in [`demo/examples`](demo/examples/README.md)
(theophylline, warfarin), and the article's eight simulated symbolic-discovery scenarios
([`demo/discovery`](demo/discovery), 20 replicates each). Data import and new runs are disabled. The same command serves an online
demo (for example on Streamlit Community Cloud, with `GOODAM_DEMO = "1"` among the app's secrets).

## How long a run takes

Plan for hours on real data. Measured: the demo with *Quick* settings took 1 h 26 min on 4 CPUs;
the article's 16 discovery datasets with *Article* settings took a median of 3.0 h (6 min to
10.7 h).

Runs are slowest with saturable (Michaelis-Menten) or transit-absorption structures at steady state,
and with irregular dosing. *Quick* gives each candidate at most 300 s without retry and caps M3 and
M6 at 30 min each. A candidate cut by the clock is reported as *not evaluated*, so *Quick* can miss
a structure that *Article settings* would find. The settings used are recorded with every run.

## Data format

One CSV file (comma or semicolon), with a header. Each row is a dose or a concentration. Column
names do not matter: you map them in the interface.

| role | required | meaning |
|---|---|---|
| `ID` | yes | subject identifier |
| `TIME` | yes | time in hours since the subject's first record |
| `DV` | yes | concentration; empty or `.` on dose rows |
| `AMT` | yes | dose in mg on dose rows, 0 or empty elsewhere |
| `EVID` | no | 1 = dose, 0 = observation (derived from `AMT` if absent) |
| `MDV` | no | 1 = no measurement on this row |
| `CMT` | no | compartment; doses go to 1 (the depot for oral data) |
| `SS`, `II` | no | steady-state dose (1) and dosing interval in hours |
| `RATE` | no | infusion rate (mg/h) |
| `ADDL` | no | number of additional doses every `II` hours |
| covariates | no | any other column you select; one value per subject |

Doses are in mg and volumes in L. Concentrations may be in mg/L, µg/mL, ng/mL, µg/L, mg/dL, g/L,
mg/mL, ng/L or pg/mL (declared in the interface); molar units are refused. Categorical covariates
are coded 0/1 against the reference level you choose (one indicator per extra level). A covariate
missing for more than 5 % of subjects is refused; below that, missing values are imputed (median or
most frequent value).

```csv
ID,TIME,DV,AMT,EVID,MDV,SS,II,WT,SEX
1,0,.,5,1,1,1,12,79.3,0
1,0.5,0.034,0,0,0,0,0,79.3,0
1,1,0.043,0,0,0,0,0,79.3,0
2,0,.,5,1,1,1,12,64.1,1
```

Not supported: concentrations below the limit of quantification (`DV <= 0` rows are dropped),
inter-occasion variability, time-varying covariates, `RATE = -1/-2`, several analytes (`DVID`), and
several routes in one dataset.

Each run is written to `runs/<date>_<name>/`: the table given to the engine (`data.csv`), the column
descriptions, the settings and model-file hashes (`run_config.json`), the engine log (`run.log`),
and the engine outputs in `out/` (stage checkpoints, `model_state.json`, and the final model manifest
`PIPE_V2_B_MODEL_MANIFEST.json`).

## Model files

The three XGBoost models are in `models/` and listed with their SHA-256 in `models/MODELS.json`.
They were trained on simulated datasets only. `./install.sh` copies them where the engine loads them
and checks each hash (`scripts/install_models.sh` does this step alone). A `.joblib` file is a
Python pickle: load only files whose hash matches.

| file | stage |
|---|---|
| `proposeur_v1_9543f2fa.joblib` | M1, ranks the candidate structures |
| `repair_policy_v8.joblib` | M2, chooses the next structure to fit |
| `adjudicator_julia_kb.joblib` | M2, scores the fitted candidates (BIC decides) |

The interface refuses to start a run if a file is missing or altered: without them, the engine
silently falls back to a fixed order of structures, a weaker search. After each run, any fallback is
shown in red on the Results page. The M1 proposer only orders the candidates: on 336 held-out
simulated datasets it ranked the true structure first in 24 % of cases and in its top three in 48 %.

## Known issues

1. **Residual error is underestimated.** The SAEM step that updates the residual error uses
   residuals at the conditional mean of the random effects instead of over the MCMC draws. This
   biases residual-error estimates downward (7.5–12 % below nlmixr2 in the article's comparisons),
   and covariate decisions with a small BIC margin can depend on it. A fix will come in a later
   release.
2. **Very long half-lives at steady state.** The steady-state superposition stops at 2,000 terms
   without warning. Predicted steady states are too low when the terminal half-life is very long
   compared with the dosing interval (above about 39 days at τ = 12 h).
3. **`ADDL` and irregular dosing.** GOOD AM writes `ADDL` doses out as dose rows before the run, but
   some stages summarise each subject's dosing as one dose and one interval. Changing doses or
   intervals within a subject are then only partly represented; the interface warns about it.
4. **The engine logs in French.** The interface translates the messages it shows; an unknown
   message is shown as is, marked `[untranslated]`. One M2 warning quotes an outdated proposer
   figure (36 %); the current one is given under [Model files](#model-files).

## Symbolic covariate discovery (optional)

The symbolic regression layer described in the article proposes covariate expressions beyond the
predefined functions and tests them in the model. It runs separately from the interface: see
[`discovery/README.md`](discovery/README.md).

## Engine

`engine/` holds the Julia engine at the version used in the article. Its code is unchanged; only
comments were edited. `engine/ENGINE_SOURCE.json` lists every file with its git blob id. The
interface (`app/`) does not import the engine: it writes a run folder and starts the engine as a
separate process.

## Citation and license

If you use GOOD AM, please cite:

> Berrah R, Woillard JB. GOOD-AM: Automated Population Pharmacokinetic Model Building and Covariate
> Discovery Using Machine Learning and Symbolic Regression. *Clinical Pharmacokinetics* (in
> preparation).

License: [PolyForm Noncommercial 1.0.0](LICENSE). Free for research, teaching and any other
noncommercial use. For commercial use, contact the authors.
