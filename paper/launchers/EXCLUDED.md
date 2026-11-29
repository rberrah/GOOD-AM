# Submitted launchers that are NOT in this package

These launchers ran analyses on PRIVATE data (the tacrolimus cohorts: Woillard 2011 and AADAPT).
Neither the data nor anything derived from them at the individual level is distributed. The
launchers themselves are left out as well, because they only make sense with those data and they
name private file locations. The article reports these analyses only as aggregates (Tables 1 B, 3
and 4, and the text). Those aggregates are in `paper/published/tables_published.json`.

| launcher (under `_chk/`) | what it ran |
| --- | --- |
| `v167/lots_woillard_v167_ff096a8d.sbatch` | patient-level bootstrap of the final Woillard model (Table 3 intervals) |
| `v167/lots_f3_v167_ff096a8d.sbatch` | patient-level bootstrap of the final AADAPT model (Table 3 intervals) |
| `v167/focei_v167/woillard.sbatch` | nlmixr2 FOCEi on the Woillard model (Table 4, Woillard row) |
| `v168/is_woillard/run_is.sbatch` | importance sampling on the Woillard models (text: 173.4 and 170.7) |
| `paper_b/iov_un_profil.sbatch` | one-profile-per-patient sensitivity on Woillard (text: 20/20, 19/20, …) |

The FOCEi OUTPUT on Woillard (`VERIF_FOCEI_WOILLARD_*.json`) is not distributed either.
