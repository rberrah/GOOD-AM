#!/usr/bin/env bash
# Copy the SUBMITTED launchers and the submitted FOCEi R code that lived outside git (maintainer tool).
#
#   paper/tools/copy_from_chk.sh /nfs/scratch/berrap03/_chk
#
# SLURM froze these scripts at submission; the copies on disk are the only record left (map §6). The
# tracked copies of the ablation launchers DIFFER from the submitted ones, so the submitted ones are
# used. Each file is copied verbatim (except the comment redactions of redact_comments.py), and its
# SHA-256 at the source is written to paper/launchers/SUBMITTED_SHA256.tsv.
#
# Before a file is copied, it is scanned for the names of the private data sets. A hit stops the copy
# unless the file is in REVIEWED_HITS, where every hit was read and found to be a code path or an
# aggregate, never a row or an identifier. Launchers whose ANALYSIS is on private data are not copied
# at all: they are listed in EXCLUDED with what they are and why they are absent.
set -euo pipefail
K="${1:?usage: copy_from_chk.sh <_chk dir>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
L="$HERE/launchers/submitted"; F="$HERE/snapshots/focei_submitted_chk"
mkdir -p "$L" "$F/scripts/pillar_b"
LAUNCHERS=(
  v167/f1_n120.sbatch v167/f1_n120_transfert.sbatch v167/f1_iiv.sbatch v167/f1_iiv_transfert.sbatch
  v167/f1_permute_decouverte3.sbatch v167/f1_permute_force3.sbatch v167/f1_n120_perm_dec.sbatch
  v167/f1_n120_perm_force.sbatch v167/focei_v167/petits.sbatch
  v168/f4_n120.sbatch v168/f4_n120_transfert.sbatch v168/f4_oracle.sbatch v168/focei_tobra/tobra.sbatch
  paper_b/f1_paire.sbatch paper_b/arb_cov_warfarine.sbatch
  paper_b/ablation/bras.sbatch paper_b/ablation/apres_bras.sbatch paper_b/ablation/apres_bras_reprise.sbatch
)
FOCEI_CODE=(equivalence_focei_deux_jeux.R equivalence_focei_tobra_v168.R nlmixr2_catalogue.R
            nlmixr2_covariables.R regle_dispersion.R)
# Files whose private-name hits were all read: paths, unit notes and published model names, no row,
# no identifier. (nlmixr2_catalogue.R also had two comment lines quoting the range of one private
# data set; redact_comments.py rewrites them.)
REVIEWED_HITS="paper_b/ablation/bras.sbatch nlmixr2_catalogue.R"
PRIVATE='woillard|aadapt|pccp|datapccp|mimic|receveur'
out="$HERE/launchers/SUBMITTED_SHA256.tsv"; printf 'source\tsha256_at_source\tcopied_to\n' > "$out"
copy() {  # src dst label
  local src=$1 dst=$2 label=$3 n
  n=$(grep -ciE "$PRIVATE" "$src" || true)
  if [ "$n" -gt 0 ] && ! grep -qw -- "$label" <<< "$REVIEWED_HITS"; then
    echo "STOP: $src has $n private-name hit(s) and is not in REVIEWED_HITS"; exit 3
  fi
  mkdir -p "$(dirname "$dst")"; cp "$src" "$dst"
  printf '%s\t%s\t%s\n' "${src#$K/}" "$(sha256sum "$src" | cut -d' ' -f1)" "${dst#$HERE/}" >> "$out"
}
for f in "${LAUNCHERS[@]}"; do copy "$K/$f" "$L/$f" "$f"; done
for f in "${FOCEI_CODE[@]}"; do copy "$K/v167/focei_v167/code/scripts/pillar_b/$f" "$F/scripts/pillar_b/$f" "$f"; done
python3 "$HERE/tools/redact_comments.py" "$F"
cat > "$HERE/launchers/EXCLUDED.md" <<'EOF'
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
EOF
echo "copied $(($(wc -l < "$out") - 1)) files; excluded list in launchers/EXCLUDED.md"
