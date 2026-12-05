# Provenance of the reproduction package

This file says where every piece of `paper/` comes from. The source is the thesis repository, as
read on 2026-11-29 through the reproduction map
`docs/paper_pillar_b/REPRODUCTION_ARTICLE_B_carte_2026-11-29.md` (thesis commit 32f55ff4).
`clinical_use=false` · `research_poc_only=true`.

## 1. The commits that ran, and their public twins

The article's runs used commits made **before** the history purge of 2026-11-14. None of those commits
is reachable from a remote branch or a tag. Each one has a public **twin**: a reachable commit with the
same engine and the same discovery-layer scripts. All code here is exported from the twins
(`git archive`), never from a working tree.

| commit that ran | what ran on it | public twin | relation | difference on the run path (map §2) |
| --- | --- | --- | --- | --- |
| 3e4cffc4 | the frozen v1.6.8 campaign (Table 1), FOCEi on tobramycin | **59bed89c** = tag `pillar-b-paper-v1.6.8` | parallel histories | 0 file in `pillars/`, `engines/`; 7 files outside the run path differ by 1 to 3 lines (redaction of identifiers) |
| ff096a8d | v1.6.7: F1 at 120 subjects, nulls, bootstraps, FOCEi, external review | **a4bce596** (remote branches; tag `pillar-b-paper-v1.6.7` = cf816395 descends from it) | ancestor of the tag | 0 file in the engine and `scripts/pillar_b` |
| ae591924 | v1.6.6: F1 and null at 60 subjects | **4b685bd8** = tag `pillar-b-paper-v1.6.6` | parallel | 0 file in the engine |
| 28e0751c | v1.6.3: sensitivity S4.3 | de3f1c97 = tag `pillar-b-paper-v1.6.3` | parallel | 0. **Not packaged here** (supplementary analysis, no number in the main text) |
| d180ebc1 | F4 discovery and transfer ("3e4cffc4 plus change 13") | **ee0c5ebf** (3 remote branches) | descends from 3e4cffc4 | 0 in the engine; `export_ebe.jl` and `f1_phase_a.jl` identical to the byte |
| 65a94e1c | the F4 **oracle** (job 1747649; S1.4 says d180ebc1, see map §3.3) | **97f6b4b6** (remote) | descends from d180ebc1 | only `scripts/pillar_b/f1_oracle.py` differs from d180ebc1 |
| cfb49c19 (pushed as 4a7abfc9) | the network ablation (`--surface`) | **274bb338** (remote) | — | 0 between cfb49c19, 4a7abfc9, 274bb338 and da70b12f |

Found while building this package, beyond the map:

- **The 60-subject F1 data were written by a newer simulator than v1.6.6.** `data/sim_f1_iiv` is dated
  2026-11-06 12:10. Two minutes later, commit 31b4af17 corrected the simulator ("F1 tirait des η à la
  variance déclarée au carré"). The v1.6.6 simulator does NOT regenerate those files (1/241 identical,
  measured). The simulator of 31b4af17, whose public twin is **948f7a12** (same blob fc37f7ff31),
  regenerates all 241 files bit for bit. Snapshot: `snapshots/sim_f1_iiv_948f7a12/`.
- **⚠️ The matched-reference re-insertion has NO public twin.** The tracked launcher
  `ablation_reseau/paire_appariee.sbatch` ran from worktrees at **75e1f547** (F1) and **a63abbde** (F4).
  Each adds one change over the family's engine: `reinsert_discovered.jl` gains `--references` (108
  lines, the same blob b62cbe75 in both). No commit reachable from a remote branch or a tag carries
  that blob: the later versions differ (274bb338: −108 lines; 5f233ad8: +8 −109; 32f55ff4: +89 −5).
  The file is exported from 75e1f547 into `snapshots/pair_reinsert_75e1f547_NO_PUBLIC_TWIN/`,
  with its comments redacted like every snapshot (§2). This copy is the package's reference for the
  matched pair, and no tag is pushed on 75e1f547 or a63abbde: the file is published, its commit is
  not. `snapshots/MANIFEST.tsv` gives the blob id of the file at 75e1f547 (b62cbe75), before the
  redaction.

## 2. Snapshots (`paper/snapshots/`)

Each directory holds the repository layout of its commit, restricted to the files the runs execute.
`snapshots/MANIFEST.tsv` lists every exported file with its commit and git blob id.

| snapshot | commit | files | used for |
| --- | --- | ---: | --- |
| `v1.6.8_59bed89c` | 59bed89c | 66 | campaign (Table 1), F4 data simulator, APOD preparation |
| `v1.6.7_a4bce596` | a4bce596 | 60 | F1 at 120 subjects (Table 2), F1 data simulator, engine of the F1 matched pair and ablation re-insertion |
| `v1.6.6_4b685bd8` | 4b685bd8 | 60 | F1 at 60 subjects (Supplementary S4.2) |
| `f4_ee0c5ebf` | ee0c5ebf | 60 | F4 (Table 2), engine of the F4 matched pair and ablation re-insertion |
| `f4_oracle_97f6b4b6` | 97f6b4b6 | 1 | `f1_oracle.py` of the F4 oracle |
| `ablation_274bb338` | 274bb338 | 62 | ablation discovery (`--surface`), `figures_article.py` (Figure 2), `f4_qualification.py` |
| `ablation_reseau_5f233ad8` | 5f233ad8 | 15 | matched-pair, network-utility and ablation launchers and readers (tracked after the runs) |
| `pair_reinsert_75e1f547_NO_PUBLIC_TWIN` | 75e1f547 | 1 | re-insertion with `--references` (see §1) |
| `sim_f1_iiv_948f7a12` | 948f7a12 | 2 | simulator of the 60-subject F1 data |
| `figure1_6c885daa` | 6c885daa | 1 | `figure1_v2.py` (Figure 1) |
| `pysr_env_39686332` | 39686332 | 2 | PySR's pinned Julia environment (Project.toml, Manifest.toml) |
| `focei_submitted_chk` | outside git | 5 | the submitted nlmixr2 FOCEi R code (see §3) |

Changes made by GOOD AM to the exported files:

- the bridge symlink is stored as real files (`pillars/pillar_B_appjp/bridges/`);
- `src/pkdt/pillar_b/__init__.py` is an empty package marker. The original imports
  `pkdt.pillar_b.api` and, through it, the rest of the thesis package. With the marker, the
  discovery module imports nothing from the thesis. This was checked: `pkdt.__file__` resolves
  inside the snapshot.
- an empty `pyproject.toml` root marker is added;
- **comment lines that described individual patients of private data sets are rewritten**
  (`tools/redact_comments.py`). The targets are identified by hash, so the original text is
  stored nowhere in this repository. Seven engine lines, two lines of `export_ebe.jl` and two lines of
  `reinsert_discovered.jl` (both naming the same two profiles) are rewritten in every snapshot: 57
  lines in all. Two lines of the FOCEi catalogue that quoted concentrations of a private data set
  are rewritten too. The scan also joins consecutive comment lines, because one identifier pair was
  split across two of them. Only `#` comment lines are touched.
  After the rewrite, a scan for residual patterns finds 0 hits that have not been reviewed.

## 3. Files from outside git (`_chk/`)

The map shows that most launchers lived in a `_chk/` directory of the authors' scratch space,
outside git. SLURM's
frozen copy of an old job can no longer be read, so the file on disk is the only record.
`tools/copy_from_chk.sh` copied the SUBMITTED versions (the tracked ablation copies differ from them)
and recorded each SHA-256 at the source in `launchers/SUBMITTED_SHA256.tsv` (23 files). The authors'
scratch paths in the copies were then replaced by two variables, and the hash of each published copy
was added beside its source hash (`launchers/README.md`). Before
copying, each file was scanned for the names of the private data sets. Two files had hits, and each
hit was read:

- `paper_b/ablation/bras.sbatch`: the file name `M3_ebe_patient.csv` of the simulated runs;
- `nlmixr2_catalogue.R`: unit notes and published model names, plus two lines quoting
  concentrations of a private data set, which were rewritten.

Five launchers whose analysis is on private data are NOT copied: see `launchers/EXCLUDED.md`. The
FOCEi output on Woillard is not copied. The public FOCEi outputs (`EQUIVALENCE_FOCEI_1742976.json`
for theophylline, `EQUIVALENCE_FOCEI_1747513.json` for tobramycin) are in `published/focei/`, with no
private-name hit.

⚠️ The submitted launchers are kept verbatim, so they contain the cluster paths of the thesis
(`/nfs/scratch/<user>/…`). They are records. The portable runners in `run/` are what the Makefile
uses.

## 4. Published numbers (`paper/published/`)

- `tables_published.json`: the six table blocks of `docs/paper_pillar_b/final_v2/Tables.docx` at
  6c885daa (docx SHA-256 inside). Rows on private data are the aggregates the article publishes.
  Checked on 2026-12-05 against the submitted tables (final_v3 Tables.docx, MD5
  a2878beebd78d53a0243c512a1ff7a81): every number of the submitted Tables 1–4 is present in this file;
  only layout and labels changed (draft Table 2A = Table 2, its 60-subject column now Supplementary S4.2;
  draft Table 2B, matched reference and ablation = Supplementary S4.10).
- `measurements/`: the 12 tracked measurement files that carry Table 2, Supplementary S4.10 and Figure 2, all on
  simulated data, read at 32f55ff4 (`measurements/INDEX.json` gives each file's last commit and
  SHA-256).
- `campaign_v168_public_arms.json`: for each PUBLIC arm of the frozen campaign (job 1745810), the
  structure, number of structures visited, covariate effects, residual error, BIC/OFV, parameters,
  wall time and input SHA-256. Each comes from `artifacts/pillar_b_campagne_v168_3e4cffc4/<arm>/`,
  which is not tracked. No private arm is read.
- `../campaign/arms_public.json`: the campaign's definition of the 28 public arms (of 41), from
  `CAMPAGNE_v16_REFERENCES.json` at 59bed89c. An arm is kept only if its definition names no private
  data set.

## 5. Data

| data | class | here | check |
| --- | --- | --- | --- |
| F1 at 120 subjects (120 sets), F4 (40), F1 at 60 (120) | simulated | **regenerated**, not distributed | bit for bit: 563/563 files identical (measured 2026-11-29, job 1799955, Intel 4214R) |
| APOD drug_01 to drug_10 | public, no written licence | **fetched** by `data/fetch_apod.sh` from APOD's repository at d7ca99b | SHA-256 of the 10 source files and of the 10 prepared inputs. Preparation measured identical, 10/10, from a local clone. The clone step itself was not run (no network contact from this build) |
| theophylline, warfarin, tobramycin (Monolix demonstrations) | public, no written licence | **fetched**: the user supplies their own copies, and `data/fetch_monolix.sh` checks the SHA-256 | measured on the thesis copies: 4/4 |
| theophylline, demo version (Table 1 row, 12/120) | public, no written licence; **no tracked copy exists** | converted from the Monolix .txt by `data/convert_theophylline_demo.py` (written for GOOD AM, because the original conversion is not in git) | output identical to the campaign input, bit for bit (CRLF line ends) |
| Woillard 2011, AADAPT (tacrolimus) | **private** | absent | model specification and published aggregates only (`published/tables_published.json`) |
