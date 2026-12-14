# Example run (precomputed)

A finished GOOD AM run on the simulated demo dataset, shipped so that the Results page can be seen
without computing anything. It is the smoke test of 28/11/2026: Quick settings, one 4-CPU cluster
node, 1 h 26 min, all eleven stages, and the three model bridges (proposer, repair policy,
adjudicator) answered `ok`.

Absolute paths and host names in the files were replaced by `<GOODAM>`, `<julia>`, `<node>` and
`<user>`. The `post_checks` block of `status.json` was recomputed on 30/11/2026 from the files in
`out/` by the current `app/goodam_runner.py`, which also reads the adjudicator's
`out/ADJ_response.json`; this added the adjudicator's `ok` line. Nothing else was changed.
Simulated data only (clinical_use=false).
