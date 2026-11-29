# Demo dataset

`demo_sim_1cmt_oral.csv` is **simulated**. It was produced by the engine's own simulator
(`engine/pillars/pillar_B_appjp/julia/scripts/simulate_pk.jl`, unmodified from the frozen tag)
with 40 subjects and seed 2026. `PROVENANCE.json` gives the command, the SHA-256 and the true
model, so you can check what GOOD AM finds against what generated the data.

| column | meaning | unit |
|---|---|---|
| ID | subject | |
| TIME | time | h |
| EVID | 1 = dose, 0 = concentration | |
| AMT | dose | mg |
| DV | concentration | mg/L |
| CMT | 1 = dose depot, 2 = observed (central) | |
| SS, II | steady state (1) with a 12 h dosing interval | h |
| MDV | 1 on dose rows | |
| WT | body weight | kg |
| CYP | genotype carrier, 0/1 (**the only covariate with a true effect: CL x1.5**) | |
| ST, SEX | binary traits, 0/1, no effect | |
| HT | **hematocrit** (not height), no effect | % |
| AGE | age, no effect | years |
| NOISE | pure noise (a negative control; not selected by default in the interface) | |

To regenerate it (on a machine where heavy computing is allowed):

```bash
JULIA_DEPOT_PATH=$PWD/.julia_depot julia --project=engine/pillars/pillar_B_appjp/julia \
  engine/pillars/pillar_B_appjp/julia/scripts/simulate_pk.jl 40 2026
cp engine/pillars/pillar_B_appjp/data/sim_1cmt_oral.csv demo/demo_sim_1cmt_oral.csv
```

`example_run/` is a finished Quick run on this dataset (the smoke test of 28/11/2026), shipped so that
the interface's *See an example result* button works without computing. Absolute paths and host
names in it are anonymised; see `example_run/README.md`.
