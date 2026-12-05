# Reproduction package of the Pillar B article (GOOD AM). See paper/README.md first.
#
#   make -C paper smoke          the cheap end-to-end target (regenerate the simulated data, check bit for bit)
#   make -C paper costs          what every target costs, in allocated CPU-hours (from the reproduction map)
#
# Every table and figure has a target and a check. A check reads the OUTPUT FILES and compares them
# with the published numbers in published/, within the tolerance written in the check script. It never
# reads a SLURM state. Heavy targets run one replicate after the other unless you set PARALLEL, and
# each call can be wrapped in RUN_PREFIX (for example "srun -p cpu -c 4 --mem=12G -t 2-00:00:00").
# Research use only (clinical_use=false).

SHELL      := /bin/bash
REPO       := $(abspath ..)
WORK       ?= $(abspath work)
PY_MAIN    ?= $(REPO)/.venv/bin/python
PY_PYSR    ?=
# Julia: the one ../install.sh recorded in goodam.env (GOODAM_JULIA), then julia on PATH.
JULIA_ENV  := $(shell f=$$(sed -n 's/^GOODAM_JULIA=//p' '$(REPO)/goodam.env' 2>/dev/null | tail -1); [ -x "$$f" ] && echo "$$f")
JULIA      ?= $(or $(JULIA_ENV),$(shell command -v julia))
PARALLEL   ?= 1
RUN_PREFIX ?=
export WORK PY_MAIN PY_PYSR JULIA

DATA   := $(WORK)/data
RES    := $(WORK)/results
CHK    := $(WORK)/checks
F1S    := F1a F1b F1bp F1c F1d F1e
F4S    := F4a F4b
ALLREPS := $(shell seq -f '%02g' 1 20)
REPS   := $(ALLREPS)
# Transfer and scoring read ALL 20 replicates of a family: with a subset of REPS they are skipped, not run.
SUBSET_MSG = echo "REPS is a subset ($(strip $(REPS))): discovery replicates only; transfer and scoring need all 20 replicates and were skipped."

.PHONY: help costs smoke data check-data fetch-apod fetch-monolix \
        table1-apod table1-public check-table1 table2-f1 table2-f4 table2-f1-60 check-table2 \
        table2b-matched table2b-ablation check-table2b table3 table4-public check-table4 \
        figure1 figure2 check-figures

help:
	@sed -n '1,12p' Makefile; echo; $(MAKE) -s costs

costs:
	@printf '%-18s %10s  %s\n' target CPU-h "source of the cost (map §5, allocated CPU x wall, sacct)" \
	 smoke "<0.01" "measured 2026-11-29: 14 s on one Intel 4214R node" \
	 table1-apod "part of 352.3" "campaign job 1745810, 32 arms (APOD, public and private)" \
	 table1-public "part of 352.3" "same campaign" \
	 table2-f1 140.9 "jobs 1740803, 1740804 (F1, 120 subjects)" \
	 table2-f4 59.8 "jobs 1747573, 1747574, 1747649 (F4)" \
	 table2-f1-60 107.9 "jobs 1737052, 1737053 (F1, 60 subjects)" \
	 table2b-matched 11.9 "jobs 1752839, 1752851-53, 1752992" \
	 table2b-ablation 158.6 "jobs 1751350-1751357, 1752171" \
	 table3 "n/a" "private data: not reproducible here" \
	 table4-public "part of 52.2" "FOCEi jobs 1742976, 1747513 (1743759 is the private Woillard row)" \
	 figure1 "<0.01" "drawing, no data" \
	 figure2 "after table2-f1/f4" "reads their outputs"

# ── Data ────────────────────────────────────────────────────────────────────────────────────────
data:
	data/regenerate_simulated.sh $(DATA) $(PY_MAIN)
check-data:
	$(PY_MAIN) checks/check_data.py $(DATA)
smoke:
	@test ! -e $(WORK)/smoke || { echo "remove $(WORK)/smoke first (results are never overwritten)"; exit 2; }
	tools/smoke_data.sh $(WORK)/smoke $(PY_MAIN)
fetch-apod:
	data/fetch_apod.sh $(WORK)/inputs/apod $(PY_MAIN)
fetch-monolix:
	@test -n "$(MONOLIX_DIR)" || { echo "set MONOLIX_DIR to the directory holding your Monolix demo copies"; exit 2; }
	data/fetch_monolix.sh $(MONOLIX_DIR) $(WORK)/inputs/monolix $(PY_MAIN)

# ── Table 1 ─────────────────────────────────────────────────────────────────────────────────────
table1-apod:
	printf '%s\n' $(foreach i,01 02 03 04 05 06 07 08 09 10,apod_drug_$(i)) | xargs -P $(PARALLEL) -I{} bash -c \
	  'k={}; $(RUN_PREFIX) run/campaign_arm.sh $$k $(WORK)/inputs/apod/prepared/drug_$${k#apod_drug_}.csv $(RES)/campaign/$$k'
table1-public:
	run/campaign_arm.sh monolix_theophylline_demo $(WORK)/inputs/monolix/theophylline_demo.csv $(RES)/campaign/monolix_theophylline_demo
	run/campaign_arm.sh monolix_warfarin $(WORK)/inputs/monolix/warfarin.csv $(RES)/campaign/monolix_warfarin
	run/campaign_arm.sh monolix_tobramycin $(WORK)/inputs/monolix/tobramycin.csv $(RES)/campaign/monolix_tobramycin
check-table1:
	$(PY_MAIN) checks/check_table1.py $(RES)/campaign

# ── Table 2 ─────────────────────────────────────────────────────────────────────────────────────
table2-f1:
	printf '%s\n' $(foreach s,$(F1S),$(foreach r,$(REPS),$(s)_r$(r))) | xargs -P $(PARALLEL) -I{} \
	  $(RUN_PREFIX) run/discovery_replicate.sh v1.6.7_a4bce596 $(DATA)/sim_f1_n120 $(RES)/f1_n120 {}
	if [ "$(strip $(REPS))" != "$(strip $(ALLREPS))" ]; then $(SUBSET_MSG); else \
	  run/transfer_and_score.sh v1.6.7_a4bce596 $(DATA)/sim_f1_n120 $(RES)/f1_n120 F1b,F1bp,F1d,F1e $(RES)/f1_n120_notation; fi
table2-f4:
	printf '%s\n' $(foreach s,$(F4S),$(foreach r,$(REPS),$(s)_r$(r))) | xargs -P $(PARALLEL) -I{} \
	  $(RUN_PREFIX) run/discovery_replicate.sh f4_ee0c5ebf $(DATA)/sim_f4_n120 $(RES)/f4_n120 {}
	if [ "$(strip $(REPS))" != "$(strip $(ALLREPS))" ]; then $(SUBSET_MSG); else \
	  run/transfer_and_score.sh f4_ee0c5ebf $(DATA)/sim_f4_n120 $(RES)/f4_n120 F4a,F4b $(RES)/f4_n120_notation f4_oracle_97f6b4b6; fi
table2-f1-60:
	printf '%s\n' $(foreach s,$(F1S),$(foreach r,$(REPS),$(s)_r$(r))) | xargs -P $(PARALLEL) -I{} \
	  $(RUN_PREFIX) run/discovery_replicate.sh v1.6.6_4b685bd8 $(DATA)/sim_f1_iiv $(RES)/f1_60 {}
	if [ "$(strip $(REPS))" != "$(strip $(ALLREPS))" ]; then $(SUBSET_MSG); else \
	  run/transfer_and_score.sh v1.6.6_4b685bd8 $(DATA)/sim_f1_iiv $(RES)/f1_60 F1b,F1bp,F1d,F1e $(RES)/f1_60_notation; fi
check-table2:
	$(PY_MAIN) checks/check_table2.py F1 $(RES)/f1_n120_notation_seuil6.json $(RES)/f1_n120_notation_seuil10.json $(CHK)
	$(PY_MAIN) checks/check_table2.py F4 $(RES)/f4_n120_notation_seuil6.json "" $(CHK)

# ── Table 2B ────────────────────────────────────────────────────────────────────────────────────
table2b-matched:
	printf '%s %s\n' $(foreach s,F1b F1bp F1d F1e,$(foreach r,$(REPS),F1 $(s)_r$(r))) | xargs -P $(PARALLEL) -L1 bash -c \
	  '$(RUN_PREFIX) run/matched_pair.sh $$0 $$1 $(RES)/f1_n120 $(DATA)/sim_f1_n120 $(RES)/f1_n120_notation_seuil6.json $(RES)/pair_f1'
	printf '%s %s\n' $(foreach s,$(F4S),$(foreach r,$(REPS),F4 $(s)_r$(r))) | xargs -P $(PARALLEL) -L1 bash -c \
	  '$(RUN_PREFIX) run/matched_pair.sh $$0 $$1 $(RES)/f4_n120 $(DATA)/sim_f4_n120 $(RES)/f4_n120_notation_seuil6.json $(RES)/pair_f4'
	@echo "Then read with snapshots/ablation_reseau_5f233ad8/scripts/pillar_b/ablation_reseau/lecture_paire_appariee.py (its paths are the thesis'; see README)"
table2b-ablation:
	for arm in ridge modes; do \
	  printf '%s %s\n' $(foreach s,$(F1S),$(foreach r,$(REPS),F1 $(s)_r$(r))) $(foreach s,$(F4S),$(foreach r,$(REPS),F4 $(s)_r$(r))) | \
	  xargs -P $(PARALLEL) -L1 bash -c '$(RUN_PREFIX) run/ablation_arm.sh '$$arm' $$0 $$1 $(RES)/$${0,,}_n120 $(DATA)/sim_$${0,,}_n120 $(RES)/ablation_'$$arm'_$${0,,}'; \
	done
	@echo "Then score each arm with score_f1.py and read with ablation_reseau/lecture_ablation.py (see README)"
check-table2b:
	$(PY_MAIN) checks/check_table2b.py ablation $(RES)/ablation_reseau_resultats.json $(CHK)
	$(PY_MAIN) checks/check_table2b.py matched $(RES)/paire_appariee_resultats.json $(CHK)

# ── Tables 3 and 4 ──────────────────────────────────────────────────────────────────────────────
table3:
	@echo "Table 3 (final tacrolimus models, patient-level bootstrap) uses PRIVATE data: not reproducible here."
	@echo "The published aggregates are in published/tables_published.json (block 'Table 3')."
table4-public:
	@echo "Needs the nlmixr2 environment (R, nlmixr2 5.0.0; conda-forge) and the campaign outputs of"
	@echo "monolix_theophylline_demo and monolix_tobramycin (make table1-public). The submitted R code is"
	@echo "snapshots/focei_submitted_chk/; it reads RACINE/artifacts/pillar_b_campagne_v16x_*/<arm>/ (see README)."
check-table4:
	$(PY_MAIN) checks/check_table4.py $(RES)/focei/EQUIVALENCE_FOCEI.json $(CHK)

# ── Figures ─────────────────────────────────────────────────────────────────────────────────────
figure1:
	mkdir -p $(WORK)/figure1_tree/sources $(RES)/figures
	cp snapshots/figure1_6c885daa/docs/paper_pillar_b/final_v2/sources/figure1_v2.py $(WORK)/figure1_tree/sources/
	$(PY_MAIN) $(WORK)/figure1_tree/sources/figure1_v2.py && cp $(WORK)/figure1_tree/Figure1.* $(RES)/figures/
figure2:
	run/figures.sh $(RES)/figures $(RES)/f1_n120_notation_seuil6.json $(RES)/f4_n120_notation_seuil6.json $(RES)/f1_n120 $(DATA)/sim_f1_n120
check-figures:
	$(PY_MAIN) checks/check_figures.py $(RES)/figures $(RES)/f1_n120_notation_seuil6.json $(RES)/f4_n120_notation_seuil6.json
