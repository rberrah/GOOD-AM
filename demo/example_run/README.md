# Example run (precomputed)

A finished GOOD AM run on the simulated demo dataset, shipped so that the Results page can be seen
without computing anything. It is the smoke test of 14/12/2026 (version 1.0.1): Quick settings, one
4-CPU cluster node, 1 h 26 min, all eleven stages, and the three model bridges (proposer, repair
policy, adjudicator) answered `ok`.

It replaces the run of 28/11/2026, made before the fix of 1.0.1: the prepared dataset then listed
subjects in text order (1, 10, 11, ...), the engine paired the individual parameters with the wrong
subjects in the covariate stage, and that run retained no covariate. This run retains CYP on CL.

Absolute paths and host names in the files were replaced by `<GOODAM>`, `<julia>` and `<node>`.
Nothing else was changed. Simulated data only (clinical_use=false).
