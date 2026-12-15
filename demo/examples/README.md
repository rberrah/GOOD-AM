# Precomputed examples

Finished GOOD AM 1.0.1 runs on public datasets, shipped so that their results can be explored without
computing anything (see "Demo mode" in the main README). Quick settings, one 4-CPU cluster node,
15/12/2026. Absolute paths and host names were replaced by `<GOODAM>`, `<julia>` and `<node>`.

| folder | data | covariates offered | result | time |
| --- | --- | --- | --- | --- |
| `theophylline` | 12 subjects, single oral dose | WT | one compartment with lag, no covariate | 8 min |
| `warfarin` | 32 subjects, single oral dose | WT, AGE, SEX | one compartment with lag, WT on V | 12 min |

Data sources and licences: [`../datasets/SOURCES.md`](../datasets/SOURCES.md). Each run was made with
`scripts/smoke_test.py --dataset ... --covariates ...`; its exact command is in its `run_config.json`.
Research use only (clinical_use=false).
