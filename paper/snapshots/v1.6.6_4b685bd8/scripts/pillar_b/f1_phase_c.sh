#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# f1_phase_c.sh — PHASE C DE LA CHAÎNE F1 : réinsérer chaque candidate, et le transfert.
#
# CE QU'ELLE FAIT. Pour un jeu de `artifacts/pillar_b_f1/<jeu>/`, elle passe chaque `cand_<i>/`
# écrite par la couche de découverte à `reinsert_discovered.jl`, qui ajuste AVEC et SANS la forme
# depuis S0 et dépose son verdict DANS le dossier de la candidate. Puis les `transfer_<i>/` de la
# même façon.
#
# ⚠️ ELLE NE LIT PAS LE FICHIER DE VÉRITÉ, et c'est délibéré. Le paramètre cible est déduit du NOM
# des fichiers que la découverte a écrits (`NNPYSR_<P>.json`), jamais du sidecar `*_truth.json`.
# Lire la vérité ici ouvrirait une fuite : un jour quelqu'un s'en servirait pour choisir quoi
# réinsérer, et la mesure deviendrait circulaire sans que rien dans le code ne le montre. La phase A
# a le droit de lire la vérité — elle en a besoin pour savoir quelles covariables sont agissantes —
# la phase C n'en a pas besoin, donc elle n'y touche pas.
#
# REPRENABLE PAR CANDIDATE. Une candidate dont le verdict existe est SAUTÉE. Le verdict vivant dans
# le dossier de la candidate, la reprise est naturelle et ne demande aucun registre séparé.
#
# ⚠️ ET ELLE NE DÉCIDE RIEN. Le drapeau `retenue` du verdict répond à « la forme bat-elle le modèle
# SANS elle ? ». Le critère F1 — « bat-elle la meilleure forme FIXE ? » — se calcule par la notation,
# à partir de `bic_avec` et de `REF_FIXED_<P>.json`. Les deux questions sont différentes et cette
# phase ne répond qu'à la première.
#
# Usage : scripts/pillar_b/f1_phase_c.sh <jeu_dir> [--transfer]
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────
set -u
JEU_DIR=${1:?usage : f1_phase_c.sh <jeu_dir> [--transfer]}
MODE=${2:-}
J=/scratch/berrap03/opt/julia-1.10.9/bin/julia
P=pillars/pillar_B_appjp/julia
export PKDT_B_REPO_RACINE=${PKDT_B_REPO_RACINE:-$PWD}

[ -f "$JEU_DIR/model_state.json" ] || { echo "⛔ S0 absent : $JEU_DIR/model_state.json — la phase A n'a pas tourné pour ce jeu"; exit 2; }

PREFIXE=cand_
[ "$MODE" = "--transfer" ] && PREFIXE=transfer_

shopt -s nullglob
DOSSIERS=("$JEU_DIR"/${PREFIXE}*/)
if [ ${#DOSSIERS[@]} -eq 0 ]; then
  echo "ℹ️  aucun dossier ${PREFIXE}* dans $JEU_DIR : la découverte n'a rien proposé, ou n'a pas encore tourné."
  echo "   ⚠️ Ces deux cas ne se confondent pas : « aucune candidate » est un RÉSULTAT (c'est la"
  echo "   réponse attendue de F1c), « pas encore tourné » n'en est pas un. La notation les"
  echo "   distingue par la présence de NNPYSR_CANDIDATES_*.json, que la découverte écrit toujours."
  exit 0
fi

N_FAIT=0; N_SAUTE=0; N_ECHEC=0
for D in "${DOSSIERS[@]}"; do
  D=${D%/}
  # Le paramètre vient du NOM du fichier de la découverte, jamais de la vérité.
  META=("$D"/NNPYSR_*.json)
  PARAM=""
  for M in "${META[@]}"; do
    B=$(basename "$M")
    case "$B" in
      NNPYSR_REINSERTION_*) continue ;;
      NNPYSR_*.json) PARAM=${B#NNPYSR_}; PARAM=${PARAM%.json} ;;
    esac
  done
  if [ -z "$PARAM" ]; then
    echo "⛔ $(basename "$D") : aucun NNPYSR_<P>.json — paramètre cible indéterminable, et le"
    echo "   DEVINER depuis le nom du dossier serait exactement ce que ce pilier refuse ailleurs."
    N_ECHEC=$((N_ECHEC+1)); continue
  fi
  if [ -f "$D/NNPYSR_REINSERTION_$PARAM.json" ]; then
    echo "· $(basename "$D") ($PARAM) : verdict déjà présent — sauté"
    N_SAUTE=$((N_SAUTE+1)); continue
  fi
  echo "· $(basename "$D") ($PARAM) : réinsertion…"
  # ⚠️ LE FILTRE DE CONFORT AVALAIT LA CAUSE DES ÉCHECS. L'ancienne forme passait la sortie de
  # Julia dans un `grep` de LISTE BLANCHE (ΔBIC|β =|RETENUE|ÉCARTÉE|REFUS|écrit :|⚠️) où `ERROR:`
  # ne figure pas : toute exception était donc JETÉE par le filtre censé ranger le journal, et le
  # `if` testait l'état de ce `grep`, pas celui du calcul. Mesuré le 2026-10-12 sur les 60 tâches
  # de la campagne 1475549 : 48 candidates sans verdict, dont SEPT portant de vraies expressions,
  # et le journal n'avait pour elles qu'une ligne « réinsertion… » suivie de la candidate suivante.
  # Aucun message, aucun code. Désormais la sortie est CAPTURÉE : la vue filtrée en cas de succès,
  # la sortie BRUTE en cas d'échec — c'est quand ça casse qu'on a besoin de tout voir.
  BRUT=$(mktemp)
  $J -t 2 --project=$P scripts/pillar_b/reinsert_discovered.jl "$JEU_DIR" "$PARAM" "$D" \
     >"$BRUT" 2>&1
  RC_JL=$?
  grep -vE "^(│|└|┌)" "$BRUT" | grep -E "ΔBIC|β =|RETENUE|ÉCARTÉE|REFUS|écrit :|⚠️" || true
  if [ -f "$D/NNPYSR_REINSERTION_$PARAM.json" ]; then
    N_FAIT=$((N_FAIT+1))
  else
    N_ECHEC=$((N_ECHEC+1))
    echo "  ⛔ $(basename "$D") ($PARAM) : AUCUN VERDICT ÉCRIT · code Julia = $RC_JL"
    echo "     ── sortie brute (20 dernières lignes), parce qu'un filtre a déjà masqué une cause ──"
    grep -vE "^(│|└|┌)" "$BRUT" | tail -20 | sed 's/^/     /'
  fi
  rm -f "$BRUT"
done

echo
echo "phase C ($PREFIXE) sur $(basename "$JEU_DIR") : $N_FAIT fait(s), $N_SAUTE sauté(s), $N_ECHEC échec(s)"
[ $N_ECHEC -gt 0 ] && exit 1 || exit 0
