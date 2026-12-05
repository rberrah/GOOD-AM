# GOOD AM

**Guided Optimization, Open-source, Data-driven AutoModeler**: an automated population
pharmacokinetic (popPK) model builder with a point-and-click interface.

You give GOOD AM a NONMEM-style table of doses and measured concentrations. It then builds a
nonlinear mixed-effects model in eleven traceable stages (M0 to M10). It proposes and fits
candidate structural models, searches covariate effects, between-subject variability and the
residual error model, re-checks its own earlier decisions, and exports the final model with its
parameters, their precision and diagnostics. The estimation engine is a SAEM implementation
written in Julia. Small pre-trained classifiers (XGBoost) choose the order in which candidate
structures are tried. The choice between fitted candidates is still made on BIC.

> **Research use only — `clinical_use=false`.** GOOD AM is a research prototype from a PhD
> thesis. Its models have not been validated for patient care. Do not use them to choose a dose
> or to make any clinical decision.

---

## Contents

1. [Install (3 steps)](#install-3-steps)
2. [Tutorial on the demo dataset](#tutorial-on-the-demo-dataset)
3. [How long a run takes](#how-long-a-run-takes)
4. [Data format](#data-format)
5. [What the stages do](#what-the-stages-do)
6. [Model files](#model-files)
7. [Known issues](#known-issues)
8. [Where the engine comes from](#where-the-engine-comes-from)
9. [Citation and license](#citation-and-license)

---

## Install (3 steps)

You need Linux or macOS, Python 3.10 to 3.12, about 2.5 GB of disk space (a full install measured
2.2 GB) and an internet connection for the first install. Julia does not need to be installed already: the installer finds Julia 1.10
if you have it, and downloads it otherwise.

```bash
# 1. Get the code
git clone https://github.com/rberrah/GOOD-AM.git goodam && cd goodam

# 2. Install everything: Python environment, Julia 1.10, engine packages, and the three model
#    files shipped in models/ (each one checked against its SHA-256; see "Model files" below)
./install.sh

# 3. Start the interface, then open http://localhost:8501 in your browser
./run_ui.sh
```

The installer is safe to run again: it reuses what is already there. Useful options:

| variable | use |
|---|---|
| `GOODAM_PYTHON_BIN=/usr/bin/python3.11` | your `python3` is older than 3.10 |
| `GOODAM_JULIA=/path/to/julia` | use an existing Julia 1.10 |
| `GOODAM_INSTALL_PREFIX="srun -p cpu -c 4 --mem=8G -t 0:30:00"` | on a SLURM cluster: compile the Julia packages on a compute node, not on the login node |
| `GOODAM_LAUNCH_PREFIX="srun -p cpu -c 4 --mem=8G -t 12:00:00"` | on a SLURM cluster: every model run is started on a compute node |
| `GOODAM_MODELS_DIR=/path/to/folder` | take the three model files from another folder instead of `models/` (still checked against `models/MODELS.json`) |
| `./install.sh --selftest` | also run the SAEM kernel's own test suite (about 3 minutes) |

In the two `srun` examples, `cpu` is the name of a partition on the cluster where GOOD AM was
developed. Use one of your cluster's partitions (`sinfo -s` lists them), and adapt the other
options to its rules.

**On a remote machine** (a server, or a cluster's login node), the interface listens on that
machine's `localhost` only. Forward the port from your own computer, keep that session open, and
open http://localhost:8501 in your local browser:

```bash
ssh -L 8501:localhost:8501 you@remote-machine      # then, in that session: cd goodam && ./run_ui.sh
```

If port 8501 is taken on your computer, use another local port (`ssh -L 8600:localhost:8501 …`,
then http://localhost:8600).

A `Dockerfile` is provided, with a GitHub Actions workflow (`.github/workflows/docker-selftest.yml`)
that builds the image and runs `./install.sh --selftest` inside it on every push. It passed on the
pushes of 30/11/2026: the three model files OK, the SAEM kernel's test suite 473/473. Starting the
interface or a model run inside the image has not been tested.

**Checks after installing**, from the repository root:

- `.venv/bin/python tests/apptest_pages.py` walks through every page of the interface headlessly
  (Streamlit AppTest) and starts no run: about 15 s.
- `.venv/bin/python tests/test_engine_messages.py` and `.venv/bin/python tests/test_post_checks.py`
  check the translation table and the post-run model-bridge checks, in seconds.
- `.venv/bin/python scripts/smoke_test.py` runs the demo dataset end to end through the same code
  as the interface. It is a real model run (about 1.5 h with *Quick* settings, see
  [How long a run takes](#how-long-a-run-takes)); on a cluster, set `GOODAM_LAUNCH_PREFIX` first.
  Its exit code is 0 only if the chain finished, wrote its manifest and no model bridge fell back.

To check the interface by hand, follow `docs/BROWSER_TEST_CHECKLIST.md` (about 10 minutes).

## Tutorial on the demo dataset

The demo dataset is **simulated** (see `demo/README.md`). It has 40 subjects on 5 mg every 12 h
at steady state and a one-compartment model with first-order absorption. One covariate has a real
effect: carriers of `CYP = 1` have a 1.5-fold higher clearance. Weight, hematocrit, age, sex and
another binary trait have no effect. So you know what the right answer is.

**The fastest way in.** Page 1 has two buttons:

- **See an example result** opens the Results page of a finished demo run that ships with GOOD AM
  (`demo/example_run/`). It needs no computation.
- **Try the demo** loads, describes and checks the demo dataset in one click. It then takes you to
  the run options, with *Quick* selected.

The screens below are the same steps done by hand.

**Screen 1 · Data.** Choose *Demo dataset*. The table preview shows the first rows. Under *Which
column is which?* GOOD AM has guessed the role of each column (`ID`, `TIME`, `DV`, `AMT`, …).
Check them. Under *Covariates*, five demo columns are already ticked (WT, CYP, HT, AGE, SEX),
each with a type, a unit and a meaning. These are the five the measured runs used. You can add
`ST`, or `NOISE`, a pure-noise column kept as a negative control. Note that `HT` is described as *hematocrit (not height)*. The engine does not know what a
column means, so this is where you say it. Click **Check the data**. Errors are shown in red and
block the run (for example, a subject with concentrations but no dose). Warnings are shown in
yellow and do not block it (for example, zero concentrations that will be dropped). The
*exact table the engine will read* shows what GOOD AM writes for the engine: standard column
names, categorical covariates coded 0/1, and one value per subject.

**Screen 2 · Run options.** Two choices, with the durations that were measured:
**Quick** (the default; about 1.5 h on this demo, and it may exclude saturable or transit
structures) or **Article settings** (hours: median 3.0 h on the article's datasets). The
screen lists what Quick gives up. Keep **Quick**. Set the concentration unit (`mg/L` for
the demo), the dose unit (`mg`) and the route (`oral`). Each option has a one-line explanation
when you hover over it. *What will be run* shows the exact command. Click **Start the run**.

**Screen 3 · Progress.** The table lists the eleven stages and marks each one *done* as soon as
the engine writes its checkpoint. *Stage reports* shows the engine's one-line summaries, translated
into English. A toggle shows the French originals. A message that the translation table does not
know is shown as it is, marked `[untranslated]`. You can close the browser: the run keeps going, and this
page finds it again. If a run is interrupted, **Resume** restarts from the last completed stage.

**Screen 4 · Results.** For the final model, this screen shows:

- the structural model (for example `1cmt_oral_Ffix` = one compartment, first-order oral
  absorption, bioavailability fixed);
- each parameter with its typical value, its precision (RSE %) and its between-subject
  variability;
- the retained covariate effects, with their size (β), precision and BIC gain;
- the residual error model and the BIC.

Compare them with the true values in `demo/PROVENANCE.json`. What the measured smoke run (Quick
settings) found: the right structure (`1cmt_oral_Ffix`), the right residual error (proportional,
9.3 % against 10 % simulated), KA 1.44 (1.5 simulated) and V 101 L (100 L simulated), with RSE
below 5 %. **It did not retain the true CYP effect on clearance**, although the effect is large in
the data. Clearance differs about 1.7-fold between CYP groups by a simple non-compartmental check,
and the model's own individual random effects on CL differ by 0.54 between the groups. The missed
effect shows up as an inflated between-subject variability on CL (CV about 32 % against 20 %
simulated). This is a property of the frozen engine's covariate step on this dataset, reported to
the authors. It is not explained yet, and it is a good reminder to always look at the covariate
diagnostics yourself. The buttons at the bottom download a
summary (Markdown or HTML) and the model manifest (`PIPE_V2_B_MODEL_MANIFEST.json`), the
machine-readable description of the final model.

If a red box says that *a model bridge did not answer ok*, the run fell back to a weaker search
and its result is not that of the full method. See [Model files](#model-files).

## How long a run takes

Be prepared for **hours**, not minutes, on real data. Every figure below was measured. None of
them is a guarantee for your data or your computer.

| what | measured | where it comes from |
|---|---|---|
| Demo dataset, **Quick** settings (this interface, 4 threads) | **1 h 26 min**: M0+M1 4 min, M2 35 min, M3 to M6 1 min, M7 46 min, M8 to M10 4 s | GOOD AM smoke test, 28/11/2026, one cluster node (Intel, 4 CPUs). Most of the time went into 4 saturable/transit candidates that each ran 300 to 590 s and were then reported as not evaluated |
| Article campaign, 16 discovery datasets (article settings) | median **3.0 h**, range **6 min to 10.7 h** | `chain_wall_s` of the 14 public discovery arms (not the `repl_` arms) in [`paper/published/campaign_v168_public_arms.json`](paper/published/campaign_v168_public_arms.json), with the published times of the two private datasets (Table 1B in [`paper/published/tables_published.json`](paper/published/tables_published.json)) |
| Tobramycin tutorial dataset (article settings) | **6.4 h** | arm `monolix_tobramycin` in the same JSON file (22,976 s); Table 1B |

What makes a run slow:

- **Saturable (Michaelis-Menten) or transit-absorption structures at steady state.** These are
  solved numerically, and one candidate can use its whole time budget.
- **Irregular dosing.** Many different dose times per subject cost more in every fit.
- **The time budgets.** With the *article* settings, a candidate cut by the clock is retried once
  with a fixed **4-hour** budget. The *Quick* preset gives each candidate at most 300 s and does
  not retry it, and it caps stages M3 and M6 at 30 minutes each. The price is that a slow
  candidate may be reported as *not evaluated*, so Quick can miss a structure that the article
  settings would have found.


## Data format

GOOD AM reads one CSV file, comma- or semicolon-separated, with a header line. Each row is either
a **dose** or a **concentration measurement**. The column names do not matter, because you map
them on screen 1.

| role | required | meaning |
|---|---|---|
| `ID` | yes | subject identifier (number or text) |
| `TIME` | yes | time in **hours** since the subject's first record (not negative) |
| `DV` | yes | measured concentration; leave empty or `.` on dose rows |
| `AMT` | yes | dose in **mg** on dose rows, 0 or empty elsewhere |
| `EVID` | no | 1 = dose, 0 = observation (derived from AMT if absent) |
| `MDV` | no | 1 = no measurement on this row (derived from EVID if absent) |
| `CMT` | no | compartment; doses go to 1 (the depot for oral data), observations are read on the candidate's central compartment |
| `SS` | no | 1 = this dose is given at steady state (needs `II`) |
| `II` | no | dosing interval in hours |
| `RATE` | no | infusion rate (mg/h) for IV infusions |
| `ADDL` | no | number of additional identical doses every `II` hours (GOOD AM writes them out as dose rows) |
| covariates | no | any other column you tick: one value per subject (the first one is used) |

Units: doses must be in **mg** and are combined with volumes in **L**. Concentrations can be in
mg/L, µg/mL, ng/mL, µg/L, mg/dL, g/L, mg/mL, ng/L or pg/mL, and you declare which one. The engine
converts them to mg/L. Molar units (nmol/L…) are refused, because converting them needs the molar
mass.

Covariates: say whether each one is *continuous* (weight, age, creatinine clearance…) or
*categorical* (sex, genotype, formulation…). Categorical covariates are recoded for the engine: two
levels become 0/1, with the reference level you choose as 0. More than two levels become one 0/1
indicator column per non-reference level. A covariate missing for more than 5 % of subjects is
refused by the engine. Below that, missing values are filled with the median or the most frequent
value.

Example (oral, steady state, two covariates):

```csv
ID,TIME,DV,AMT,EVID,MDV,SS,II,WT,SEX
1,0,.,5,1,1,1,12,79.3,0
1,0.5,0.034,0,0,0,0,0,79.3,0
1,1,0.043,0,0,0,0,0,79.3,0
2,0,.,5,1,1,1,12,64.1,1
```

**Not supported in this version** (the interface refuses or warns): concentrations below the limit
of quantification (BLQ/censoring columns are ignored and `DV <= 0` rows are dropped),
inter-occasion variability (IOV), time-varying covariates, model-estimated infusion rates
(`RATE = -1/-2`), several measured analytes (`DVID`), and a mixture of routes in one dataset.

## What the stages do

| stage | name | in plain words |
|---|---|---|
| M0 | Base model | a simple one-compartment fit, to check the data and get starting values |
| M1 | Propose structures | a classifier reads the shape of the curves and ranks the 16 oral (or 4 intravenous) candidate structures |
| M2 | Choose the structure | fits up to 5 candidates in that order; a repair policy picks the next one, and BIC arbitrates between the fitted ones |
| M3 | Covariates | stepwise forward/backward search of covariate effects |
| M4 | Variability | which parameters keep a between-subject random effect |
| M5 | Residual error | additive, proportional or combined |
| M6 | Covariate shapes | other shapes (for example power) for retained covariates |
| M7 | Re-check and loop | re-checks the structure with the final model; replays decisions that became outdated |
| M8 | Residual diagnostic | looks for structure left in the residuals (diagnostic only) |
| M9 | Verification | diagnostics, parameter uncertainty and a visual predictive check |
| M10 | Export | writes the final model manifest |

Every run folder (`runs/<date>_<name>/`) contains:

- `data.csv`, the exact table given to the engine;
- `column_mapping.json`, your column descriptions;
- `run_config.json`, the command, the settings and the model-file hashes;
- `run.log`, the full engine log;
- `status.json`;
- `out/`, everything the engine wrote, including `checkpoints/M*.json`, `model_state.json` and
  `PIPE_V2_B_MODEL_MANIFEST.json`.

## Model files

Three small XGBoost models are part of the method. They are **stored in git**, in `models/`
(16.7 MB in total), so a clone already has them. `models/MODELS.json` lists them with their
SHA-256 hashes, which are the hashes published for the article campaign. `./install.sh` copies
them into `engine/artifacts/…`, where the engine loads them, and checks each hash. To do this step
alone, run `scripts/install_models.sh` (or `scripts/install_models.sh <folder>` to take them from
another folder). It refuses any file whose hash differs, and does not copy it.

The model files are covered by the same license as the rest of the repository ([PolyForm
Noncommercial 1.0.0](LICENSE)). A `.joblib` file is a Python pickle: load only files whose SHA-256
matches `models/MODELS.json`, which the install scripts check for you.

| file | stage | trained on |
|---|---|---|
| `proposeur_v1_9543f2fa.joblib` (3.0 MB) | M1 proposer | simulated datasets only |
| `repair_policy_v8.joblib` (11.6 MB) | M2 repair policy | simulated datasets only |
| `adjudicator_julia_kb.joblib` (2.0 MB) | M2 adjudicator | simulated datasets only |

**The interface refuses to start a run if a file is missing or altered.** Without these files the
engine does not stop. It silently falls back to trying the structures in a fixed order, which is a
weaker method. On the thesis' simulated benchmark (KB v8, 480 datasets), the fixed order found the
generating structure in 16 % of datasets, against 43 % for the full method
(`docs/ROADMAP_PILLAR_B.md`, private thesis repository; the figure is quoted, not reproducible from
here). After every run, GOOD AM also reads the status that each of the three model bridges wrote
(`out/XGB_structural_response.json`, `out/M2_policy_response.json`, `out/ADJ_response.json`), and
flags any fallback in red on the Results screen. An adjudicator file that was never written means
that M2 did not call the adjudicator, which is not a fallback, unless `run.log` records that the
call failed.

A fourth model that the engine knows about, the elimination classifier, is **deliberately not
shipped**. The frozen article runs never loaded it, so without it GOOD AM behaves as the article
did.

The M1 proposer orders the candidates; it does not decide. On 336 held-out simulated datasets it
ranked the true structure first in 24 % of cases and in its top three in 48 %
(`docs/pillar_b_measurements/proposeur_corpus_v1_tenus_2026-10-27.json`, private thesis repository;
the figure is quoted, not reproducible from here). Its classes are the 16 oral structures only, so
on intravenous data its ranking carries little information. The sequential fitting loop and BIC
make up for that, at the cost of more fits.

## Known issues

These are known properties of the frozen engine (tag `pillar-b-paper-v1.6.8`). GOOD AM ships that
engine with its code unchanged.

1. **Silent truncation in the steady-state superposition.** For transit-absorption models and
   two-compartment infusions at steady state, the kernel sums the contributions of past doses in
   `_ss_superpose`. That sum stops at **2,000 terms**, with no warning. The cap is reached only
   when the slowest elimination is very slow compared with the dosing interval
   (λ_slow·τ ≲ 0.009, which means a terminal half-life above about 39 days at τ = 12 h, or
   77 days at τ = 24 h). There, the predicted steady state is too low. There is also a
   measure-zero edge case: when a transit rate equals a disposition rate constant to within
   10⁻⁹ h⁻¹, the term silently becomes 0. In the thesis repository this was fixed later as
   **"C1"**: an exact matrix steady state for transit models, plus a counter and a warning
   whenever the cap is hit. That fix is **not** in this engine. Its measured effect on the
   article's results is **null**. No dataset of the article campaign reached the cap: the worst
   case needed 413 terms. At the article's final real-data model, the objective function changes
   by 4.8 × 10⁻⁷ between the old and fixed kernels. On the simulated benchmark used to train the repair policy, the policy's score is
   unchanged under C1 at both a lower and an upper bound. Sources (private thesis repository; the
   figures are quoted, not reproducible from here):
   `docs/pillar_b_measurements/C0_B0_troncature_equilibre_mur_chaine_2026-11-20.md`,
   `plafond_ss_article_resultats_2026-11-23.md`,
   `saem_C1_protocole_b_resultats_2026-11-24.md` and `kb_v8_majorant_resultats_2026-11-24.md`.
   If your drug has a very long half-life compared with its dosing interval, this engine is not
   the right tool.
2. **`ADDL` is ignored by one of the engine's two data readers.** The kernel's reader expands
   ADDL. The pillar's reader (`_dosing_regime`, in
   `engine/pillars/pillar_B_appjp/julia/src/base_utils.jl`) does not, and it summarises each
   subject's dosing as a dose, an interval and a number of doses. To avoid this, GOOD AM writes ADDL
   doses out as explicit dose rows before the run, and removes the column. The summary by the pillar's reader
   remains, so changing dose amounts or irregular intervals within a subject are only partly
   represented in some steps. The interface warns about them (source:
   `docs/pillar_b_measurements/DEFAUT_CHARGEUR_ADDL_2026-11-20.md`, private thesis repository; the
   finding is quoted, not reproducible from here).
3. **Long runs on saturable or transit structures at steady state.** The engine may warn
   *"superposition d'équilibre NON CONVERGÉE … après 500 cycle(s)"*: the numerical steady state
   did not converge for that candidate. Such candidates are also the ones most often cut by the
   clock (see [How long a run takes](#how-long-a-run-takes)).
4. **The engine writes its log and warnings in French.** The interface translates the messages it
   shows (stage reports, warnings, model-bridge notes) with a fixed table of known message patterns
   (`app/engine_messages.py`, checked by `tests/test_engine_messages.py`). Each translation follows
   the engine's wording. Context that GOOD AM adds is labelled *GOOD AM note*. An unknown message
   is shown unchanged and marked `[untranslated]`. The full log (`run.log`) stays in French.
5. **Results depend on settings.** *Quick* and *article* settings can give different models on
   the same data, if a candidate is cut by the clock under Quick. The settings are recorded in
   every run folder and summary.
6. **The covariate step can miss a real effect.** On the demo dataset, M3 (in its default
   "proposition" mode, the article's) proposed no covariate. Yet `CYP` changes clearance about
   1.7-fold, and the fitted individual random effects separate the two groups (see the tutorial
   above). The cause is not established. Check the covariate result against your own diagnostics
   before trusting a "no covariate" answer.
7. **One engine warning quotes an outdated figure.** The M2 warning about the sequential loop says
   that the proposer puts the truth in its top 3 in 36 % of cases. That figure belongs to an
   earlier proposer. For the one shipped here, see [Model files](#model-files) (48 %).
8. **Untested here:** the interface and model runs inside the Docker image (the image build and
   `./install.sh --selftest` inside it are run by the CI workflow, see [Install](#install-3-steps)),
   the macOS Julia download path in `install.sh`, and Windows (not supported).

## Where the engine comes from

`engine/` is an export of the Pillar B code from the thesis repository. It was taken from the
frozen article tag **`pillar-b-paper-v1.6.8`** (commit `59bed89c`) with `git archive`. No line of
code was changed. Four source **comments** that described individual patients of private datasets
were rewritten without those details. `engine/ENGINE_SOURCE.json` lists every file with its git
blob id, and the three redacted files with both blob ids. GOOD AM added two files there:
`engine/pyproject.toml`, an empty root marker the model bridges need to find `engine/artifacts`,
and `ENGINE_SOURCE.json` itself. The interface (`app/`) never imports the engine. It writes a run
folder and starts `engine/pillars/pillar_B_appjp/julia/scripts/stages/run_all.jl` as a separate
process.

Not part of the engine (`engine/`): the symbolic-discovery layer (PySR/neural-network scripts;
`run_all.jl` does not call it) and the nlmixr2 reference engine (R). Both are packaged with the
article's reproduction package instead, under `paper/` (snapshots in `paper/snapshots/`, runners in
`paper/run/`, environment in `paper/env/`; see `paper/README.md`). The
literature-derived covariate priors of the thesis are not included either. Without them the
covariate search is "blind", a mode the engine supports by design, and it is how the article
reports covariate discovery from data alone.

## The article's reproduction package

GOOD AM is also the code repository of the Pillar B article. `paper/` regenerates the article's
tables and figures from public or simulated data, and checks the regenerated numbers against the
published ones. Run `./install.sh` first: `make -C paper smoke` uses the Python environment
(`.venv`) it creates. Start with `make -C paper smoke`, then read [`paper/README.md`](paper/README.md);
[`paper/PROVENANCE.md`](paper/PROVENANCE.md) says where every file comes from.

## Citation and license

If you use GOOD AM, please cite:

> Berrah R, Woillard JB. *GOOD-AM: Automated Population Pharmacokinetic Model Building with Machine Learning and Symbolic Regression*. Clinical
> Pharmacokinetics, in preparation. The final reference and an archived DOI (Zenodo) will be added on
> publication.

License: [PolyForm Noncommercial 1.0.0](LICENSE). Free for research, teaching, personal and any
other noncommercial use, including by universities, hospitals and public research bodies.
Commercial use is not covered by this license; ask the author.
