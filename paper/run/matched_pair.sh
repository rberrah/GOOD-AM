#!/usr/bin/env bash
# One replicate of the matched reference (Supplementary S4.10, draft Table 2B): re-insertion of the retained candidate with
# --references C1,C2, as the tracked scripts/pillar_b/ablation_reseau/paire_appariee.sbatch (snapshot
# ablation_reseau_5f233ad8). The re-insertion script is the 75e1f547 blob, which has NO public twin
# (paper/PROVENANCE.md); it is placed over the family engine for this call only, in a copy.
#   paper/run/matched_pair.sh <F1|F4> <replicate> <source results root> <data dir> <published notation json> <dest root>
source "$(dirname "$0")/common.sh"
FAM="${1:?}"; NOM="${2:?}"; SRCR="${3:?}"; D="${4:?}"; NOTE="${5:?}"; DSTR="${6:?}"
need JULIA; need PY_MAIN; stamp
case "$FAM" in F1) BASE="$SNAP/v1.6.7_a4bce596";; F4) BASE="$SNAP/f4_ee0c5ebf";; *) exit 2;; esac
W="$WORK/engine_pair_$FAM"; [ -d "$W" ] || { mkdir -p "$W"; cp -a "$BASE/." "$W/"; cp "$SNAP/pair_reinsert_75e1f547_NO_PUBLIC_TWIN/scripts/pillar_b/reinsert_discovered.jl" "$W/scripts/pillar_b/"; }
SRC="$SRCR/$NOM"; [ -s "$SRC/model_state.json" ] || { echo "REFUSED: source state absent $SRC"; exit 22; }
read -r P COVS CAND < <("$PY_MAIN" - "$NOTE" "$D/${NOM}_truth.json" "$NOM" <<'PY'
import json, sys
note, truth, nom = sys.argv[1:4]
t = json.load(open(truth))
r = [x for x in json.load(open(note))["replicates"] if x["dataset"] == nom][0]["targets"][0]
print(t["cible"], ",".join(t["covariables_agissantes"]), r["best_candidate"])
PY
)
[ -n "${CAND:-}" ] && [ "$CAND" != None ] || { echo "REFUSED: no retained candidate for $NOM"; exit 23; }
DST="$DSTR/$NOM"; [ -e "$DST" ] && { echo "REFUSED: $DST exists"; exit 24; }
mkdir -p "$DST/cand_$CAND"
rsync -a --exclude 'cand_*' --exclude 'transfer_*' --exclude 'TRANSFER_SOURCE_*' "$SRC/" "$DST/" || exit 25
cp "$SRC/cand_$CAND/NNPYSR_$P.json" "$SRC/cand_$CAND/NNPYSR_Z_$P.csv" "$DST/cand_$CAND/" || exit 25
cd "$W" || exit 9
PKDT_B_REPO_RACINE="$W" "$JULIA" -t 2 --project=pillars/pillar_B_appjp/julia scripts/pillar_b/reinsert_discovered.jl \
  "$DST" "$P" "$DST/cand_$CAND" --references "$COVS" > "$DST/reinsertion.log" 2>&1
rc=$?; echo "EXIT=$rc"; exit $rc
