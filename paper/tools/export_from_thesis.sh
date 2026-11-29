#!/usr/bin/env bash
# How the code under paper/snapshots/ was produced (maintainer tool; it needs the thesis repository).
#
#   paper/tools/export_from_thesis.sh /path/to/pk-digital-twin-thesis
#
# Every snapshot is a `git archive` of the PUBLIC TWIN of the commit that ran (see paper/PROVENANCE.md),
# restricted to the paths below. It is never taken from a working tree. After export:
#   - the bridge symlink of the tag layout is stored as real files (pillars/pillar_B_appjp/bridges/);
#   - src/pkdt/pillar_b/__init__.py is replaced by an EMPTY package marker, so that the discovery
#     module imports nothing else from the thesis package (the original imports pkdt.pillar_b.api);
#   - an empty pyproject.toml root marker is added (the bridges look for it);
#   - comment passages that described individual patients of private data sets are rewritten by
#     paper/tools/redact_comments.py (comments only; it refuses to touch a non-comment line).
# paper/snapshots/MANIFEST.json lists every exported file with its source commit and git blob id.
set -euo pipefail
TH="${1:?usage: export_from_thesis.sh <thesis repo>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$HERE/snapshots"
ENGINE=(
  pillars/pillar_B_appjp/julia/Project.toml pillars/pillar_B_appjp/julia/Manifest.toml
  pillars/pillar_B_appjp/julia/src
  pillars/pillar_B_appjp/julia/scripts/stages/run_all.jl pillars/pillar_B_appjp/julia/scripts/stages/run_stage.jl
  pillars/pillar_B_appjp/structural_discovery/scripts/add_loglinear_profile_features_v078.py
  engines/saem_ude_julia/Project.toml engines/saem_ude_julia/src/SaemUDE.jl engines/saem_ude_julia/xgb_features_schema.json
  src/pkdt/pillar_b/bridges/xgb_profile_structure_bridge.py src/pkdt/pillar_b/bridges/design_geometry.py
  src/pkdt/pillar_b/bridges/xgb_repair_policy_bridge.py src/pkdt/pillar_b/bridges/xgb_elimination_bridge.py
  src/pkdt/pillar_b/bridges/xgb_adjudicator_bridge.py
)
DISCOVERY=(
  scripts/pillar_b/simulate_f1_scenarios.py scripts/pillar_b/simulate_validation_sets.py
  scripts/pillar_b/f1_phase_a.jl scripts/pillar_b/export_ebe.jl scripts/pillar_b/run_f1_discovery.py
  scripts/pillar_b/f1_phase_c.sh scripts/pillar_b/reinsert_discovered.jl scripts/pillar_b/make_f1_transfers.py
  scripts/pillar_b/score_f1.py scripts/pillar_b/f1_oracle.py scripts/pillar_b/f3_ref_bibliotheque.jl
  src/pkdt/__init__.py src/pkdt/pillar_b/discovery/__init__.py src/pkdt/pillar_b/discovery/nn_pysr_covariates.py
)
CAMPAIGN=(
  scripts/slurm/campagne_b_v16.sbatch scripts/pillar_b/campagne_bras.py scripts/pillar_b/campagne_preflight.py
  scripts/pillar_b/campagne_resultat.py scripts/pillar_b/apod_prepare.py scripts/pillar_b/adapt_external_dataset.py
)
# name  commit  extra-path-groups
SNAPS=(
  "v1.6.8_59bed89c 59bed89c ENGINE DISCOVERY CAMPAIGN"
  "v1.6.7_a4bce596 a4bce596 ENGINE DISCOVERY"
  "v1.6.6_4b685bd8 4b685bd8 ENGINE DISCOVERY"
  "f4_ee0c5ebf ee0c5ebf ENGINE DISCOVERY"
  "ablation_274bb338 274bb338 ENGINE DISCOVERY FIGURES"
)
FIGURES=(scripts/pillar_b/figures_article.py scripts/pillar_b/f4_qualification.py)

rm -rf "$OUT"; mkdir -p "$OUT"
manifest="$OUT/MANIFEST.tsv"; : > "$manifest"
export_paths() {   # dest commit paths...
  local dest=$1 c=$2; shift 2
  mkdir -p "$dest"
  git -C "$TH" archive "$c" "$@" | tar -x -C "$dest"
  for p in "$@"; do
    git -C "$TH" ls-tree -r "$c" -- "$p" | while read -r _mode _type blob path; do
      printf '%s\t%s\t%s\t%s\n' "$(basename "$dest")" "$c" "$path" "$blob" >> "$manifest"
    done
  done
}
for s in "${SNAPS[@]}"; do
  read -r name c groups <<< "$s"
  paths=()
  for g in $groups; do eval "paths+=(\"\${${g}[@]}\")"; done
  export_paths "$OUT/$name" "$c" "${paths[@]}"
  d="$OUT/$name"
  mkdir -p "$d/pillars/pillar_B_appjp/bridges"
  cp "$d"/src/pkdt/pillar_b/bridges/*.py "$d/pillars/pillar_B_appjp/bridges/"
  rm -rf "$d/src/pkdt/pillar_b/bridges"
  printf '"""Empty package marker written by GOOD AM (the original imports pkdt.pillar_b.api)."""\n' \
    > "$d/src/pkdt/pillar_b/__init__.py"
  printf '# GOOD AM root marker (empty). The bridges look for it; see engine/pyproject.toml.\n' > "$d/pyproject.toml"
done
# Overlays: single files that differ from their base snapshot.
export_paths "$OUT/f4_oracle_97f6b4b6" 97f6b4b6 scripts/pillar_b/f1_oracle.py
# The matched-pair, network-utility and ablation helpers (tracked after the runs; tree at 5f233ad8).
export_paths "$OUT/ablation_reseau_5f233ad8" 5f233ad8 scripts/pillar_b/ablation_reseau
# ⚠️ NO PUBLIC TWIN: the matched-pair reinsertion ran with reinsert_discovered.jl at 75e1f547 (F1) and
# a63abbde (F4), the same blob (b62cbe75), which adds --references. No commit reachable from a remote
# branch or tag carries that blob. It is exported from 75e1f547 and flagged in PROVENANCE.md.
export_paths "$OUT/pair_reinsert_75e1f547_NO_PUBLIC_TWIN" 75e1f547 scripts/pillar_b/reinsert_discovered.jl
# The simulator that WROTE the 60-subject F1 data (data/sim_f1_iiv, 2026-11-06 12:10): committed two
# minutes later in 31b4af17, public twin 948f7a12 (same blob). The v1.6.6 tag carries an older one.
export_paths "$OUT/sim_f1_iiv_948f7a12" 948f7a12 scripts/pillar_b/simulate_f1_scenarios.py \
  scripts/pillar_b/simulate_validation_sets.py
# Figure 1 and the PySR environment.
export_paths "$OUT/figure1_6c885daa" 6c885daa docs/paper_pillar_b/final_v2/sources/figure1_v2.py
export_paths "$OUT/pysr_env_39686332" 39686332 docs/pillar_b_measurements/pysr_julia_env_2026-11-10/Project.toml \
  docs/pillar_b_measurements/pysr_julia_env_2026-11-10/Manifest.toml
python3 "$HERE/tools/redact_comments.py" "$OUT"
echo "exported: $(wc -l < "$manifest") files into $OUT"
