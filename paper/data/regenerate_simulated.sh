#!/usr/bin/env bash
# Regenerate the simulated data sets of the article (F1 and F4 at 120 subjects, F1 at 60) from the
# simulators of the snapshot that produced them, with their built-in seeds (S6.9: 20261011 +
# 1000*(1 + scenario index) + replicate; eta and error streams offset by 500000 and 900000).
#   paper/data/regenerate_simulated.sh <out dir> [python]
# Then: python paper/checks/check_data.py <out dir>   (bit-for-bit against EXPECTED_SHA256.json)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:?usage: regenerate_simulated.sh <out dir> [python]}"; PY="${2:-python3}"
S="$HERE/snapshots"
mkdir -p "$OUT"
"$PY" "$S/v1.6.7_a4bce596/scripts/pillar_b/simulate_f1_scenarios.py" --outdir "$OUT/sim_f1_n120" --n-sujets 120 --replicates 20
"$PY" "$S/v1.6.8_59bed89c/scripts/pillar_b/simulate_f1_scenarios.py" --outdir "$OUT/sim_f4_n120" --n-sujets 120 --replicates 20 --scenario F4a
"$PY" "$S/v1.6.8_59bed89c/scripts/pillar_b/simulate_f1_scenarios.py" --outdir "$OUT/sim_f4_n120" --n-sujets 120 --replicates 20 --scenario F4b
# F1 at 60 subjects: the simulator committed in 31b4af17 (twin 948f7a12), which wrote data/sim_f1_iiv;
# its subject count is fixed at 60.
"$PY" "$S/sim_f1_iiv_948f7a12/scripts/pillar_b/simulate_f1_scenarios.py" --outdir "$OUT/sim_f1_iiv" --replicates 20
