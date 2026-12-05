# Reproduction package: the Pillar B article

> Berrah R, Woillard JB. *GOOD-AM: Automated Population Pharmacokinetic Model Building with Machine Learning and Symbolic Regression*. Clinical Pharmacokinetics, in
> preparation. The reference and an archived DOI (Zenodo) will be added on publication.

This directory holds what is needed to regenerate the article's tables and figures from public or
simulated data, and to check the regenerated numbers against the published ones. It is
`clinical_use=false`, research use only.

- **What can be reproduced from here**: every result on simulated data (F1, F4, nulls, ablation,
  matched reference, Figure 2), and Figure 1.
- **Partly**: APOD and the Monolix demonstrations. Neither has a written licence, so you fetch them
  yourself and the package checks them.
- **Not reproducible**: the tacrolimus cohorts (Woillard 2011, AADAPT), which are private, and the
  Monolix column of Table 4 (licensed software, projects not tracked).
- Where every file comes from: [`PROVENANCE.md`](PROVENANCE.md).

## The cheap end-to-end check (run first)

```bash
make -C paper smoke
```

This regenerates the 563 files of the three simulated families, with the simulators of the commits
that produced them, and compares each file with the SHA-256 of the file the article used. No
tolerance applies: each file must be identical to the byte. **Measured on 2026-11-29**: PASS, 563/563
identical, in 14 s of wall time on one Intel Xeon Silver 4214R node (job 1799955).

## Results, targets, costs and checks

Cost = allocated CPU-hours of the original runs (CPUs reserved × wall time, read with `sacct`; map
§5). This is what reproducing a result will roughly cost; `make -C paper costs` prints the table.

| result | target | original cost (CPU-h) | check (output files against `published/`) | reproducible here |
| --- | --- | ---: | --- | --- |
| Table 1A, APOD | `fetch-apod`, `table1-apod`, `check-table1` | part of 352.3 (32-arm campaign) | structure, structures visited, covariates exact; BIC ±1.0 | yes, after fetching APOD |
| Table 1B, public rows | `fetch-monolix`, `table1-public`, `check-table1` | part of 352.3 | same | yes, with your Monolix demo copies |
| Table 1B, Woillard and AADAPT | — | part of 352.3 | — | **no** (private) |
| Table 2, F1 at 120 subjects | `data`, `table2-f1`, `check-table2` | 140.9 | counts exact; per replicate ±1e-6 | yes, on Intel 4214R |
| Table 2, F4 | `data`, `table2-f4`, `check-table2` | 59.8 | same | yes, on Intel 4214R |
| Supplementary S4.2, F1 at 60 subjects | `data`, `table2-f1-60` | 107.9 | compare with `published/measurements/f1_iiv_corrigee_table_2026-11-07.json` | yes, on Intel 4214R |
| Supplementary S4.10, matched reference | `table2b-matched`, `check-table2b` | 11.9 | counts exact, p-values ±1e-9 | yes (re-insertion script without a public twin, see PROVENANCE §1) |
| Supplementary S4.10, ablation (raw modes, ridge) | `table2b-ablation`, `check-table2b` | 158.6 | same | yes, on Intel 4214R |
| Table 3, tacrolimus final models | `table3` (prints why) | 103.0 (bootstraps) | — | **no** (private) |
| Table 4, public rows | `table4-public`, `check-table4` | part of 52.2 | −2LL ±0.05 | partly: nlmixr2 and this engine yes, Monolix no |
| Figure 1 | `figure1` | < 0.01 | file present | yes |
| Figure 2 | `figure2`, `check-figures` (after `table2-f1`, `table2-f4`) | — | plotted values ±1e-6, file present | yes, on Intel 4214R |

The numbers of the main text map onto these runs as follows (map §5.3). The discovery counts, transfers,
r, ΔBIC gains, null screens and ablation p-values come from the simulated families above. The APOD
and public-data numbers come from the campaign. The tacrolimus numbers (four effects, 157.8 BIC
points, bootstrap sign stability, importance sampling 173.4 and 170.7, one profile per patient) are on
private data and are not reproducible here. The APOD, mlxModelFinder and BICc ablation rates are
quoted from the APOD paper, not recomputed.

**A check never reads a SLURM state.** `sacct` marked two FOCEi jobs TIMEOUT although their outputs
exist, and several jobs mix COMPLETED and FAILED tasks (map §7). Each check writes
`CHECK_<name>.json` with its verdict, its tolerance and every comparison.

## Architecture: the discovery layer reproduces only on the article's CPU type

The network and PySR are deterministic at a fixed seed **and** a fixed CPU type. Measured on F1b_r01
(`published/measurements/reproductibilite_architecture_F1b_r01_2026-11-10.json`):

- Intel Xeon Silver 4214R, the CPU of the article's runs: 11/11 equations, and the network's CV R² to
  16 digits;
- AMD Milan: the same code is deterministic, but 0/11 equations match.

The tolerances of `check-table2`, `check-table2b` and `check-figures` are bit-level. On another CPU
these checks are EXPECTED to fail, and the runners print a warning. Everything else (simulated data,
the campaign's structures, FOCEi) does not depend on this.

## Setting up

1. Install GOOD AM (`../install.sh`; it also installs the three model files from `models/`, which
   the campaign needs). Then add the extras:
   `.venv/bin/pip install -r paper/env/requirements-paper.txt` (matplotlib, PyYAML, SymPy).
   The Makefile, the runners in `run/` and `env/setup_pysr_env.sh` use the Julia that `install.sh`
   recorded in `goodam.env` (`GOODAM_JULIA`; the runners also take its `JULIA_DEPOT_PATH`), and
   only then `julia` on your PATH. Set `JULIA=/path/to/julia` to override both.
2. For the discovery layer (Table 2, 2B, Figure 2): `paper/env/setup_pysr_env.sh <venv>`. It builds a
   Python 3.10 environment with the exact packages of the article (pysr 1.5.10, juliacall 0.9.26;
   `env/requirements-pysr.lock.txt`) and PySR's pinned Julia environment (SymbolicRegression 1.11.3,
   Julia 1.10.9). Then export `PY_PYSR=<venv>/bin/python` and `PYTHON_JULIAPKG_OFFLINE=yes`.
   **Not tested as a script.**
3. For Table 4: R with nlmixr2 5.0.0 (conda-forge). **Not tested.**
4. Optional: `PARALLEL=n` runs n replicates at a time. `RUN_PREFIX="srun -p cpu -c 4 --mem=12G
   -t 2-00:00:00"` wraps each replicate (on a shared cluster, heavy work must not run on the login
   node; `cpu` is a partition name of the authors' cluster, use one of yours).
5. Optional: `REPS='01 11'` runs a subset of the 20 replicates of `table2-f1`, `table2-f4` and
   `table2-f1-60`. It is honoured by the discovery step only: transfer and scoring read all 20
   replicates, so with a subset they are skipped and the make target says so. Compare the
   replicates it produced with the article's artifacts instead.

Each runner in `run/` repeats the command sequence of the launcher that was actually submitted. The
originals are kept verbatim in `launchers/submitted/`; the excluded ones are listed in
`launchers/EXCLUDED.md`.

## What is not here, and why

- **Private data**: Woillard 2011 (73 recipients, 186 profiles) and AADAPT (34 recipients, 99
  profiles). There are no rows, no identifiers and no per-patient outputs; the FOCEi output on
  Woillard is not included either. The five launchers that ran analyses on them are not included
  (`launchers/EXCLUDED.md`). Only the model specification and the aggregates already published
  are given (`published/tables_published.json`).
- **APOD and Monolix files**: no written redistribution licence. Fetch scripts pin the version and
  check the SHA-256 (`data/`).
- **The demo theophylline file** (Table 1, 12 subjects / 120 observations): no copy is tracked
  anywhere, and the conversion used for the article is not in git either. `data/convert_theophylline_demo.py`
  rebuilds it from the Monolix demo .txt, and the result was measured identical to the byte to the
  campaign input.
- **Sensitivity analyses without a number in the main text** (S4.3, null at 60 subjects, network
  utility B, the AADAPT layer): listed with their cost in the map, not packaged.
- **The Monolix column of Table 4**: Monolix is licensed software, and the projects are not tracked.

Numbering follows the submitted manuscript (Tables 1–4). An earlier draft had a Table 2A, now Table 2 (its
60-subject column is now Supplementary Section S4.2), and a Table 2B (matched reference, ablation), now
reported in Supplementary Section S4.10. The make targets and the keys of `published/tables_published.json`
keep the draft names.

## Known limitations of the package (details in PROVENANCE.md)

- The re-insertion script of the matched reference (Supplementary Section S4.10) has no public twin: it ran at
  75e1f547 (F1) and a63abbde (F4), and no commit reachable from a remote branch or a tag carries
  it. The package uses its copy exported from 75e1f547, with comments redacted,
  `snapshots/pair_reinsert_75e1f547_NO_PUBLIC_TWIN/`. No tag is pushed on those commits.
- The F4 oracle ran on 65a94e1c, not on d180ebc1 as supplementary section S1.4 says (map §3.3).
  Its public twin is 97f6b4b6.
- The 60-subject F1 data come from the simulator of 31b4af17 (public twin 948f7a12), not from
  the v1.6.6 one.
- The Monolix demonstrations have no written licence, so they are not distributed: you supply
  your own copies, and `data/fetch_monolix.sh` checks their SHA-256.
- Several public twins are reachable from remote branches of the thesis repository only, not from
  a tag (PROVENANCE §1 says which).
