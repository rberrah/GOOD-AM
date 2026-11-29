#!/usr/bin/env bash
# Figures 1 and 2 from regenerated inputs.
#   paper/run/figures.sh <out dir> <F1 notation seuil6 json> <F4 notation seuil6 json> <F1 results root> <F1 data dir>
# Figure 1 has no data (snapshot figure1_6c885daa, final_v2/sources/figure1_v2.py). Figure 2 is made by
# figures_article.py (snapshot ablation_274bb338), which reads fixed paths under its own root: a work
# tree is laid out with the regenerated files at those paths (links), nothing else.
source "$(dirname "$0")/common.sh"
OUT="${1:?}"; N1="${2:?}"; N4="${3:?}"; R1="${4:?}"; D1="${5:?}"
need PY_MAIN; stamp
T="$WORK/figure_tree"; mkdir -p "$T/scripts/pillar_b" "$T/docs/pillar_b_measurements" "$T/artifacts" "$T/data" "$OUT"
cp "$SNAP/ablation_274bb338/scripts/pillar_b/figures_article.py" "$T/scripts/pillar_b/"
ln -sfn "$(readlink -f "$N1")" "$T/docs/pillar_b_measurements/f1_n120_notation_seuil6_ff096a8d.json"
ln -sfn "$(readlink -f "$N4")" "$T/docs/pillar_b_measurements/f4_n120_notation_seuil6_d180ebc1.json"
ln -sfn "$(readlink -f "$R1")" "$T/artifacts/pillar_b_f1_n120_ff096a8d"
ln -sfn "$(readlink -f "$D1")" "$T/data/sim_f1_n120"
"$PY_MAIN" "$T/scripts/pillar_b/figures_article.py" && cp "$T"/docs/paper_pillar_b/figures/figure2.* "$OUT/" 2>/dev/null
for f in "$OUT"/figure2.*; do [ -e "$f" ] && mv "$f" "$OUT/Figure2.${f##*.}"; done
mkdir -p "$WORK/figure1_tree/sources"; cp "$SNAP/figure1_6c885daa/docs/paper_pillar_b/final_v2/sources/figure1_v2.py" "$WORK/figure1_tree/sources/"
"$PY_MAIN" "$WORK/figure1_tree/sources/figure1_v2.py" && cp "$WORK"/figure1_tree/Figure1.* "$OUT/"
ls "$OUT"
