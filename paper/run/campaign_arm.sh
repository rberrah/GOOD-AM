#!/usr/bin/env bash
# One PUBLIC arm of the frozen campaign (Table 1): the run_all.jl call of
# scripts/slurm/campagne_b_v16.sbatch (snapshot v1.6.8_59bed89c), with the arm's variables rendered by
# that snapshot's campagne_bras.py from paper/campaign/arms_public.json.
#   paper/run/campaign_arm.sh <arm key, e.g. apod_drug_04> <input csv> <out dir>
source "$(dirname "$0")/common.sh"
KEY="${1:?arm}"; IN="${2:?input}"; OUT="${3:?out}"
need JULIA; need PY_MAIN; stamp
S="$SNAP/v1.6.8_59bed89c"; link_models "$S"
IDX=$("$PY_MAIN" -c "import json,sys;b=json.load(open('$PAPER/campaign/arms_public.json'))['bras'];print([x['cle'] for x in b].index('$KEY'))") || { echo "unknown arm $KEY"; exit 2; }
eval "$("$PY_MAIN" "$S/scripts/pillar_b/campagne_bras.py" "$PAPER/campaign/arms_public.json" "$IDX" --shell)"
want=$("$PY_MAIN" -c "import json;print(json.load(open('$PAPER/published/campaign_v168_public_arms.json'))['arms']['$KEY'].get('input_sha256') or '')" 2>/dev/null)
got=$(sha256sum "$IN" | cut -d' ' -f1)
[ -z "$want" ] || [ "$want" = "$got" ] || { echo "REFUSED: input sha256 $got is not the campaign's $want"; exit 24; }
FIT_BUDGET_S=900
case "${ARGS_SUP:-}" in *--fit-budget-s*) FIT_BUDGET_S=$(printf '%s\n' "$ARGS_SUP" | sed -n 's/.*--fit-budget-s[= ]\{1,\}\([0-9]\{1,\}\).*/\1/p');; esac
[ -n "${N_TRANSIT:-}" ] && export PKDT_B_N_TRANSIT="$N_TRANSIT"
ARGS_IOV=""; [ "${IOV:-0}" = "1" ] && ARGS_IOV="--iov"
ARGS_IIV=""; [ -n "${IIV:-}" ] && ARGS_IIV="--iiv $IIV"
mkdir -p "$OUT"; cd "$S/pillars/pillar_B_appjp/julia" || exit 9
T0=$(date +%s)
# shellcheck disable=SC2086
"$JULIA" -t 4 --project=. scripts/stages/run_all.jl --dataset "$IN" --outdir "$OUT" --engine saemude --resume \
  --max-loops 2 --budget 5 --fit-budget-s "$FIT_BUDGET_S" --dv_units "$DV_UNITS" --dose-unit "$DOSE_UNIT" \
  --python "$PY_MAIN" $ARGS_IOV $ARGS_IIV ${ARGS_SUP:-} > "$OUT/chaine.log" 2>&1
rc=$?; echo "{\"cle\": \"$KEY\", \"rc\": $rc, \"duree_s\": $(( $(date +%s) - T0 )), \"host\": \"$(hostname)\", \"cpu\": \"$(cpu_model)\"}" > "$OUT/RUN.json"
echo "EXIT=$rc"; exit $rc
