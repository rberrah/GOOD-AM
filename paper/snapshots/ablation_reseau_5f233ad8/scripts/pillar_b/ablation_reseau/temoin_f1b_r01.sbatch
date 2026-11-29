#!/bin/bash
# 11/11 : PYTHON_JULIAPKG_EXE en /nfs/scratch (la chaîne /scratch a fait re-résoudre juliapkg, job 1751145).
# Témoin T1 de l'ablation (PREENREGISTREMENT_ablation_reseau_2026-11-11.json, 3429f363) : le code cfb49c19 au
# DÉFAUT (surface=reseau) doit rendre F1b_r01 publié au bit (équations et nn_cv_r2). Sinon, aucun bras ne part.
#SBATCH --job-name=pb_abl_temoin
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --constraint=cpu_intel_4214r
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs/scratch/berrap03/_chk/paper_b/ablation/logs/temoin_%j.log
set -uo pipefail
M=/nfs/scratch/berrap03/pk-digital-twin-thesis
WT=/nfs/scratch/berrap03/_chk/wt_ablation_surface
ATTENDU=cfb49c19387e54792719f3ce3e51ce0743560ba1
LU=$(cat "$M/.git/$(sed -n 's/^ref: //p' "$(sed -n 's/^gitdir: //p' "$WT/.git")/HEAD")" 2>/dev/null)
[ "$LU" = "$ATTENDU" ] || { echo "REFUS : worktree sur ${LU:-?}"; exit 20; }
J=/scratch/berrap03/opt/julia-1.10.9/bin/julia
PY=$M/.venv_pysr/bin/python
$M/scripts/slurm/garde_env_pysr.sh || exit $?
"$PY" -c "import importlib.metadata as m,sys;v=m.version('pysr');print('pysr',v);sys.exit(v!='1.5.10')" || { echo "REFUS env"; exit 23; }
T=$M/artifacts/pillar_b_ablation_temoin2_cfb49c19
SRC=$M/artifacts/pillar_b_f1_n120_ff096a8d/F1b_r01
mkdir -p "$T/F1b_r01" || exit 24
cp -p "$SRC/model_state.json" "$SRC/M3_ebe.json" "$SRC/M3_ebe_patient.csv" "$T/F1b_r01/" || exit 25
cd "$WT" || exit 9
export PYTHONPATH=$WT/src PYTHON_JULIAPKG_EXE=/nfs/scratch/berrap03/opt/julia-1.10.9/bin/julia OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -c "import pkdt, pkdt.pillar_b.discovery.nn_pysr_covariates as m; print('pkdt:', pkdt.__file__); print('module:', m.__file__)"
echo "### $(hostname) · commit $LU · $(date -Is)"
"$PY" scripts/pillar_b/run_f1_discovery.py F1b_r01 --root "$T" --f1-dir "$M/data/sim_f1_n120" || { echo "EXIT=26"; exit 26; }
if ! cmp -s "$M/.venv_pysr/julia_env/Manifest.toml" "$M/docs/pillar_b_measurements/pysr_julia_env_2026-11-10/Manifest.toml"; then
  echo "⛔ REFUS APRÈS COUP : juliapkg a réécrit le Manifest pendant ce run (incident du 11/11) — résultat non comparable"; exit 31
fi
"$PY" - "$SRC/NNPYSR_CANDIDATES_V.json" "$T/F1b_r01/NNPYSR_CANDIDATES_V.json" <<'PYEOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
ea = [(c["equation"], c.get("k_constants"), c.get("rejected")) for c in a["candidates"]]
eb = [(c["equation"], c.get("k_constants"), c.get("rejected")) for c in b["candidates"]]
same = sum(x == y for x, y in zip(ea, eb))
print(f"nn_cv_r2 publié {a['nn_cv_r2']!r} rejoué {b['nn_cv_r2']!r} · égaux au bit : {a['nn_cv_r2'] == b['nn_cv_r2']}")
print(f"équations identiques : {same}/{len(ea)} (rejoué : {len(eb)}) · clé surface absente : {'surface' not in b}")
ok = a["nn_cv_r2"] == b["nn_cv_r2"] and ea == eb and "surface" not in b
print("TEMOIN T1 :", "TENU" if ok else "ÉCHEC")
sys.exit(0 if ok else 30)
PYEOF
rc=$?
echo "EXIT=$rc"
exit $rc
