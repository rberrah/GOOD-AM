#!/bin/bash
#SBATCH --job-name=campagne_b_v16
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=48:00:00
#SBATCH --output=artifacts/ci_gate/logs/campagne_b_v16_%A_%a.log
set -u
# ─────────────────────────────────────────────────────────────────────────────
# campagne_b_v16.sbatch — LA CAMPAGNE DE RÉSULTATS DU PILIER B : un bras par jeu, chaîne M0 → M10
# complète, chacun écrivant son résultat dès qu'il le rend.
#
# QUATRE CHOIX, CHACUN PAYÉ PAR UN DÉFAUT MESURÉ :
#
# (1) LA TABLE DES BRAS N'EST PAS DANS CE FICHIER. Elle est dans
#     docs/pillar_b_measurements/CAMPAGNE_v16_REFERENCES.json, qui est AUSSI la liste des références
#     publiées (modèle, covariables attendues, convention de BIC, jeu par jeu). Une table recopiée
#     ici aurait pu dériver de celle-là ; celle-ci ne peut pas. Si la campagne tourne, c'est que
#     cette liste est celle qui a servi.
#
# (2) LE CODE VIENT D'UN WORKTREE ÉPINGLÉ, LES DONNÉES DE L'ARBRE PRINCIPAL. L'arbre est partagé par
#     tous les couloirs et un autre couloir commite pendant que la campagne tourne : les SOURCES
#     sont lues à l'exécution, donc le commit consigné serait faux. Les JEUX, eux, sont statiques et
#     hors de git ; un worktree frais n'en a aucun. On épingle donc le code et on lit les données à
#     la racine principale — ET on vérifie l'empreinte de chaque jeu contre celle relevée à la
#     soumission, parce que « statique » est une hypothèse, pas un fait.
#
#     ⚠️ CETTE DICHOTOMIE ÉTAIT INCOMPLÈTE, et c'est un défaut mesuré le 2026-10-31. Il existe une
#     TROISIÈME catégorie que ni « code épinglé » ni « données statiques » ne couvrait : les HELPERS
#     PYTHON ET SHELL de ce sbatch, qui étaient lus dans `$PRINCIPAL/scripts/` À L'EXÉCUTION. Dix
#     invocations, étalées sur un job de 48 h : `campagne_bras.py` à la minute 0 et
#     `diag_exhaustif.py` à l'heure 47. Tout couloir commitant entre les deux mélangeait deux
#     versions dans un bras dont `COMMIT_DU_CODE` ne nomme qu'UN commit — celui du worktree, qui ne
#     pinglait que le Julia.
#     Le couloir A a payé exactement ça le même jour : son job est mort après 21 min sur
#     « could not find function "tolerance_ofv" » parce qu'il avait commité pendant qu'il tournait,
#     et son empreinte sha256, relevée à l'étape 0, ne décrivait pas ce qui avait été exécuté.
#     ⚠️ UN JOB QUI MEURT EST LE CAS CHANCEUX : un job qui FINIT avec un mélange de deux versions
#     rend des chiffres qu'aucun commit ne reproduit.
#     Les helpers viennent donc du WORKTREE ÉPINGLÉ, et le job REFUSE si l'un d'eux y manque plutôt
#     que de se replier sur `$PRINCIPAL` — un repli silencieux est précisément comment un mélange
#     se produit.
#
# (3) LE COMMIT EST LU DANS LE HEAD DU WORKTREE, puisque `git` n'existe pas sur les nœuds de calcul
#     (mesuré, job 1209900 : le binaire est absent, pas seulement hors du PATH). Il est AUSSI passé
#     à la soumission, et le job REFUSE si les deux ne concordent pas : deux sources d'un même fait
#     valent mieux qu'une, et leur désaccord est précisément ce qu'on veut apprendre.
#
# (4) `--resume` EST TOUJOURS PASSÉ. Chaque étape franchie écrit son point de reprise ; un bras
#     interrompu (mur, incident) ne rejoue que ce qui manque. C'est ce qui rend la campagne
#     reprenable sans rien perdre, et c'est pour cela que le répertoire de sortie de chaque bras est
#     PERSISTANT et jamais effacé.
#
# Usage :  scripts/slurm/lancer_campagne_b_v16.sh
#          LUI SEUL soumet : il pose COMMIT, TREE et les empreintes, compte les bras DANS la liste
#          des références, et calcule l'exclusion de gold à la soumission. Ce fichier ne porte pas
#          le compte de bras, pas même en exemple d'usage : un compte écrit ici se périmerait
#          silencieusement à l'ajout d'un jeu, et c'est une garde qui l'a trouvé plutôt qu'une
#          relecture.
#   COMMIT   le commit épinglé, relevé à la soumission (obligatoire)
#   TREE     le worktree qui porte ce commit (obligatoire)
#   SORTIE   racine des résultats (défaut artifacts/pillar_b_campagne_v16)
#   PASSE    numéro de passe, pour la resoumission d'un bras inachevé (défaut 1, plafond 4)
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────
PRINCIPAL=/nfs/scratch/berrap03/pk-digital-twin-thesis
PY=$PRINCIPAL/.venv/bin/python
J=${PKDT_JULIA_BIN:-/nfs/scratch/berrap03/opt/julia-1.10.9/bin/julia}
SORTIE=${SORTIE:-$PRINCIPAL/artifacts/pillar_b_campagne_v16}
PASSE=${PASSE:-1}
PLAFOND_PASSES=4
i=${SLURM_ARRAY_TASK_ID:?ce script est un tableau : passer --array}

: "${COMMIT:?COMMIT manquant — soumettre par scripts/slurm/lancer_campagne_b_v16.sh}"
: "${TREE:?TREE manquant — soumettre par scripts/slurm/lancer_campagne_b_v16.sh}"

echo "### bras=$i passe=$PASSE noeud=$(hostname) debut=$(date -Is)"
echo "### commit attendu=$COMMIT worktree=$TREE"

# ── LE COMMIT, LU SUR PLACE ET CONFRONTÉ ────────────────────────────────────────────────────────
# `$TREE/.git` est un FICHIER (« gitdir: … ») pour un worktree ; HEAD vit dans ce gitdir et porte le
# hash brut, le worktree étant détaché. On ne devine ni l'un ni l'autre : on refuse si on ne sait pas.
GITDIR=$(sed -n 's/^gitdir: //p' "$TREE/.git" 2>/dev/null)
[ -n "$GITDIR" ] || { echo "REFUS : $TREE/.git ne declare pas de gitdir — ce n'est pas un worktree"; echo "EXIT=20"; exit 20; }
LU=$(cat "$GITDIR/HEAD" 2>/dev/null)
case "$LU" in
  ref:*) LU=$(cat "$GITDIR/${LU#ref: }" 2>/dev/null) ;;
esac
echo "### commit lu dans $GITDIR/HEAD = $LU"
case "$LU" in
  "$COMMIT"*) : ;;
  *) echo "REFUS : le HEAD du worktree ($LU) n'est pas le commit de la soumission ($COMMIT)."
     echo "        Le resultat porterait une provenance fausse."; echo "EXIT=21"; exit 21 ;;
esac

# ── LE BRAS, LU DANS LA LISTE DES RÉFÉRENCES — CELLE DU WORKTREE ÉPINGLÉ ────────────────────────
# ⚠️ CETTE LISTE SE LIT DANS `$TREE`, PAS DANS L'ARBRE PRINCIPAL, ET C'EST UN CORRECTIF DE MA PROPRE
# CONCEPTION. La première version lisait `$PRINCIPAL/docs/...` : le code était épinglé et la TABLE
# DES BRAS ne l'était pas. Une tâche du tableau encore en attente aurait donc lu une liste modifiée
# après la soumission — j'ai écrit dans le message de commit « si la campagne tourne, c'est que
# cette liste est celle qui a servi », et c'était FAUX tant que cette ligne pointait vers l'arbre
# partagé. Le worktree porte `docs/` (suivi), donc la liste du commit épinglé est lisible là.
REFS=$TREE/docs/pillar_b_measurements/CAMPAGNE_v16_REFERENCES.json
[ -r "$REFS" ] || { echo "REFUS : liste des references illisible dans le worktree -> $REFS"; echo "EXIT=22"; exit 22; }
LIGNE=$("$PY" "$TREE/scripts/pillar_b/campagne_bras.py" "$REFS" "$i" --shell) || {
  echo "REFUS : bras $i illisible dans $REFS"; echo "EXIT=22"; exit 22; }
eval "$LIGNE"
echo "### cle=$CLE jeu=$JEU dv=$DV_UNITS dose=$DOSE_UNIT iov=$IOV n_transit=${N_TRANSIT:-defaut} sha256_attendu=${SHA_ATTENDU:0:12}"
[ "${ARGS_SUP:-}" = "" ] || echo "### args imposes : $ARGS_SUP"

# ── LES HELPERS VIENNENT DU WORKTREE ÉPINGLÉ, ET LEUR ABSENCE REFUSE ───────────────────────────
# Un helper manquant dans le commit épinglé signifie que ce commit ne porte pas le code que ce
# sbatch appelle. C'est un refus, pas un repli : se rabattre sur `$PRINCIPAL` rendrait un bras
# mélangé sous un seul nom de commit.
HELPERS="scripts/pillar_b/campagne_bras.py scripts/pillar_b/campagne_preflight.py \
scripts/pillar_b/campagne_resultat.py scripts/pillar_b/rapport_run.py \
scripts/pillar_b/diag_exhaustif.py scripts/slurm/meme_erreur_que_la_passe_precedente.sh \
scripts/slurm/gold_exclude_busy.sh scripts/slurm/campagne_b_v16.sbatch"
MANQUANTS=""
for h in $HELPERS; do [ -r "$TREE/$h" ] || MANQUANTS="$MANQUANTS $h"; done
if [ -n "$MANQUANTS" ]; then
  echo "REFUS : le commit epingle ne porte pas ces helpers :$MANQUANTS"
  echo "        Ce sbatch les APPELLE a l'execution. Les lire dans \$PRINCIPAL melangerait deux"
  echo "        versions dans un bras dont COMMIT_DU_CODE ne nomme qu'un commit. Resoumettre depuis"
  echo "        un HEAD qui les porte."
  echo "EXIT=37"; exit 37
fi
echo "### helpers lus dans le worktree epingle : $(echo $HELPERS | wc -w) fichier(s) presents"

# ── UN BRAS DÉCLARÉ NON SOUMIS N'EST PAS UN BRAS QUI ÉCHOUE ─────────────────────────────────────
# `drug_09` et `drug_10` d'APOD ont une vérité à TROIS compartiments, que notre treillis de 16 ne
# contient pas : il n'y a rien à imposer. On sort à 0 en le DISANT, pour qu'un tableau complet ne
# porte pas deux échecs qui se liraient comme des défauts.
# ⚠️ ET LE MOTIF SE LIT DANS LA TABLE, IL N'EST PLUS ECRIT ICI. Ce message annoncait « la
# reference est hors de l'espace de modeles du pilier » pour TOUT bras non soumis — vrai de
# `repl_apod_drug_09/10`, dont la verite est a trois compartiments, et FAUX de
# `pccp_ferx_sans_iov`, exclu le 2026-11-03 parce que la garde des occasions superposees le refuse.
# Un motif en dur dans le lanceur devient faux au deuxieme bras qu'on exclut, et il se lirait comme
# une propriete de la reference. Il est donc lu dans `non_soumis_pourquoi` du bras, et le lanceur
# dit quand le champ manque au lieu d'inventer une raison.
if [ "${NON_SOUMIS:-0}" = "1" ]; then
  POURQUOI=$("$PY" -c '
import json, sys
b = [x for x in json.load(open(sys.argv[1]))["bras"] if x["cle"] == sys.argv[2]]
m = (b[0].get("non_soumis_pourquoi") or "").strip() if b else ""
print(m if m else "MOTIF ABSENT de la table (champ non_soumis_pourquoi) : a renseigner")
' "$REFS" "$CLE" 2>/dev/null)
  echo "### bras DECLARE NON SOUMIS : $CLE"
  echo "### motif (lu dans la table des bras) : ${POURQUOI:-MOTIF ILLISIBLE}"
  echo "EXIT=0"; exit 0
fi

JEU_ABS=$PRINCIPAL/$JEU
case "$JEU" in /*) JEU_ABS=$JEU ;; esac
[ -r "$JEU_ABS" ] || { echo "REFUS : jeu illisible -> $JEU_ABS"; echo "EXIT=23"; exit 23; }

# ── L'EMPREINTE DU JEU : « statique » est une hypothèse ─────────────────────────────────────────
SHA_LU=$(sha256sum "$JEU_ABS")
SHA_LU=${SHA_LU%% *}
if [ -n "${SHA_ATTENDU:-}" ] && [ "$SHA_ATTENDU" != "$SHA_LU" ]; then
  echo "REFUS : le jeu a change depuis la soumission."
  echo "        attendu $SHA_ATTENDU"
  echo "        lu      $SHA_LU"
  echo "EXIT=24"; exit 24
fi

# ── PRÉFLIGHT : LES TROIS MODÈLES, ET UN PYTHON QUI LES CHARGE ──────────────────────────────────
# Même motif que pillar_b_e2e_m0m10.sbatch : la liste est DÉRIVÉE DES SOURCES, pas recopiée, et on
# CHARGE au lieu de constater que le fichier existe. Sans eux la chaîne se replie EN SILENCE sur
# l'ordre du treillis (ablation mesurée 0,1562 contre 0,4313) derrière des « ok » rassurants.
MODELES=$(grep -rhoE "artifacts/pillar_b[a-z_0-9/]*\.joblib" \
          "$TREE/pillars/pillar_B_appjp/julia/src" "$TREE/pillars/pillar_B_appjp/julia/scripts" \
          "$TREE/src/pkdt/pillar_b" 2>/dev/null | sort -u)
[ -n "$MODELES" ] || { echo "REFUS : aucun modele reconnu dans les sources"; echo "EXIT=25"; exit 25; }
[ -x "$PY" ] || { echo "REFUS : python introuvable -> $PY"; echo "EXIT=26"; exit 26; }
# ── ET L'EMPREINTE DU MODELE, PAS SEULEMENT SON CHARGEMENT (O, 01/11) ───────────────────────────
# Les .joblib ne sont pas suivis par git : deux arbres presentent le meme chemin et deux contenus.
# `--references` fait REFUSER (14) un modele dont l'empreinte ne correspond pas a celle declaree dans
# la liste des references, et refuser aussi (15) une declaration vide. Le refus nomme les DEUX
# empreintes. $REFS est deja verifie lisible plus haut, et vient du worktree EPINGLE.
if ! "$PY" "$TREE/scripts/pillar_b/campagne_preflight.py" --references "$REFS" "$TREE" $MODELES; then
  echo "EXIT=27"; exit 27
fi

OUT=$SORTIE/$CLE
mkdir -p "$OUT" "$SORTIE/jeux" || { echo "EXIT=28"; exit 28; }

# ── UN RÉPERTOIRE DE REPRISE PORTE LE COMMIT QUI L'A PRODUIT ────────────────────────────────────
# ⚠️ SANS CELA, `--resume` MÉLANGE DEUX VERSIONS DU CODE. Les points de reprise de M0 à M2 écrits
# par un commit, les étages suivants par un autre, et `RESULTAT.json` n'en nomme qu'UN : le
# résultat porterait une provenance fausse, exactement le défaut que l'épinglage existe pour
# fermer. Mesuré le 2026-10-27 : les bras de réplication de 1702018 sont morts en M3 sur un
# `UndefVarError` et leurs points M0–M2 restaient sur le disque, prêts à être repris par la
# version corrigée.
# `FRAIS=1` écarte l'ancien répertoire au lieu de refuser — l'ancien n'est jamais SUPPRIMÉ, il est
# daté et gardé, parce qu'il porte le journal qui explique pourquoi on repart.
# La longueur de chaîne DÉCLARÉE : le moteur ne la lit que là, et `n_transit_source` dira
# `operator_declared` dans l'état. Vide = le défaut du code, et l'état dira `default`.
[ -n "${N_TRANSIT:-}" ] && export PKDT_B_N_TRANSIT="$N_TRANSIT"

# ⚠️ UN COMMIT NE SUFFIT PAS À IDENTIFIER UN AJUSTEMENT, et ça a coûté un job le 2026-10-27.
# L'estampille ne gardait que le commit. `PKDT_B_N_CHAINES` change le pas E de CHAQUE ajustement
# (K chaînes MH par sujet) et ne laisse aucune marque : relancé avec `FRAIS=1` et `K=1`, le bras
# `aadapt_iov` a trouvé le commit CONCORDANT, n'a donc rien écarté, et a repris 5 points de reprise
# produits à K = 2 — un bras dont M0 → M3 vient d'un estimateur et M4 → M10 d'un autre, sans que
# `RESULTAT.json` puisse le dire. `FRAIS=1` ne protège pas de ça : il n'écarte que sur DÉSACCORD,
# et il n'y en avait pas.
# On garde donc TOUT `PKDT_B_*` présent, et non une liste de noms choisis : une liste manque la
# variable qu'on ajoutera demain, alors que le préfixe la prend d'office. Une variable sans effet
# sur les ajustements provoquera au pire un refus de reprise, qui se lève par `FRAIS=1` — le sens
# sûr, puisque l'autre sens publie un bras mélangé.
SIGNATURE_ENV=$(env | /usr/bin/grep -E '^PKDT_B_' | sort | tr '\n' ';')
STAMP=$OUT/COMMIT_DU_CODE
# ⚠️ UNE GARDE AJOUTÉE APRÈS COUP NE COUVRE PAS L'ÉTAT QUI LA PRÉCÈDE, et c'est mesuré sur cette
# garde-ci, deux heures après l'avoir posée. Les répertoires créés par les runs d'avant n'ont PAS
# d'estampille : `[ -r "$STAMP" ]` était donc faux, la branche « premier usage » écrivait
# l'estampille du commit COURANT par-dessus des points de reprise produits par un AUTRE, et
# `--resume` reprenait tranquillement. Mesuré sur `repl_pccp_T4_iov_n4` (27/10) : M2 écrit à
# 01:30:35 par le commit 5a6b5b70, M3 à 01:51 et M4 à 02:01 par 562980a5, et un seul commit nommé
# dans le résultat. La structure avait donc été choisie par un code SANS la ligne 9 (a) pendant que
# les covariables l'étaient AVEC la ligne 9 (c).
# DONC : des points de reprise SANS estampille ne sont pas « neufs », ils sont DE PROVENANCE
# INCONNUE — ce qui est pire qu'un désaccord connu, et se refuse de la même façon.
if [ ! -r "$STAMP" ] && [ -d "$OUT/checkpoints" ] && \
   [ "$(ls -1 "$OUT/checkpoints" 2>/dev/null | wc -l)" -gt 0 ]; then
  if [ "${FRAIS:-0}" = "1" ]; then
    VIEUX=$OUT.sans_estampille.$(date +%Y%m%dT%H%M%S)
    mv "$OUT" "$VIEUX" && mkdir -p "$OUT" || { echo "EXIT=32"; exit 32; }
    echo "### points de reprise SANS estampille ecartes vers $VIEUX (FRAIS=1)"
  else
    echo "REFUS : $OUT porte des points de reprise SANS estampille de commit."
    echo "        Leur provenance est INCONNUE — pire qu'un desaccord connu : une reprise"
    echo "        melangerait un code non identifie avec celui-ci, et RESULTAT.json nommerait"
    echo "        le seul commit courant. Relancer avec FRAIS=1 (l'ancien est garde)."
    echo "EXIT=33"; exit 33
  fi
fi
if [ -r "$STAMP" ]; then
  PREC=$(sed -n 1p "$STAMP")
  ENV_PREC=$(sed -n 2p "$STAMP")
  if [ "$PREC" != "$LU" ]; then
    if [ "${FRAIS:-0}" = "1" ]; then
      VIEUX=$OUT.$PREC.$(date +%Y%m%dT%H%M%S)
      mv "$OUT" "$VIEUX" && mkdir -p "$OUT" || { echo "EXIT=30"; exit 30; }
      echo "### REPRISE REFUSEE mais FRAIS=1 : ancien repertoire ecarte vers $VIEUX"
      printf '%s\n%s\n' "$LU" "$SIGNATURE_ENV" > "$STAMP"
    else
      echo "REFUS : les points de reprise de $OUT ont ete produits par le commit"
      echo "        $PREC"
      echo "        et ce job tourne sur"
      echo "        $LU"
      echo "        Une reprise melangerait deux versions du code et RESULTAT.json n'en nommerait"
      echo "        qu'une. Relancer avec FRAIS=1 pour repartir a neuf (l'ancien est garde)."
      echo "EXIT=31"; exit 31
    fi
  elif [ "$ENV_PREC" != "$SIGNATURE_ENV" ]; then
    if [ "${FRAIS:-0}" = "1" ]; then
      VIEUX=$OUT.env_different.$(date +%Y%m%dT%H%M%S)
      mv "$OUT" "$VIEUX" && mkdir -p "$OUT" || { echo "EXIT=34"; exit 34; }
      echo "### ENVIRONNEMENT DIFFERENT mais FRAIS=1 : ancien repertoire ecarte vers $VIEUX"
      printf '%s\n%s\n' "$LU" "$SIGNATURE_ENV" > "$STAMP"
    else
      echo "REFUS : meme commit, mais l'ENVIRONNEMENT des points de reprise differe de celui-ci."
      echo "        precedent : ${ENV_PREC:-<aucune marque — provenance INCONNUE>}"
      echo "        courant   : ${SIGNATURE_ENV:-<aucun PKDT_B_*>}"
      echo "        Ces variables changent les AJUSTEMENTS (PKDT_B_N_CHAINES change le pas E de"
      echo "        chacun) : reprendre melangerait deux estimateurs sous un seul commit, et"
      echo "        RESULTAT.json n'en nommerait qu'un. Relancer avec FRAIS=1 (l'ancien est garde)."
      echo "EXIT=35"; exit 35
    fi
  fi
else
  printf '%s\n%s\n' "$LU" "$SIGNATURE_ENV" > "$STAMP"
fi
AVANT=$(ls -1 "$OUT/checkpoints" 2>/dev/null | wc -l)
echo "### sortie=$OUT points de reprise deja presents=$AVANT"

ARGS_IOV=""
[ "$IOV" = "1" ] && ARGS_IOV="--iov"
# ── LE MASQUE D'IIV PUBLIÉ, s'il est ÉTABLI ────────────────────────────────────────────────────
# Rendu par `campagne_bras.py` depuis le bloc `iiv` du bras, donc UNE seule source. Vide = la
# source ne l'établit pas et le bras garde l'échelle de repli, ce qui est déclaré dans la liste.
# `run_all.jl` REFUSE un nom que la structure imposée n'a pas, et refuse `--iiv` sans structure —
# avant le premier ajustement, pas après M0.
ARGS_IIV=""
[ -n "${IIV:-}" ] && ARGS_IIV="--iiv $IIV"
# ⚠️ UN MASQUE IMPOSÉ ET LE PASSAGE DIAGNOSTIQUE SUR LE MÊME BRAS SONT REFUSÉS, et c'est une
# incompatibilité LATENTE que je ferme avant qu'elle ne soit vraie. Mesuré le 01/11 : des quatorze
# bras qui paient le diagnostic exhaustif, AUCUN ne déclare de masque — ils sont tous en
# découverte. Mais le diagnostic mesure le RANG de la structure de référence parmi les seize, et il
# appelle `run_stage.jl` SÉPARÉMENT : sans le masque il ajusterait à IIV pleine pendant que la
# chaîne tourne au masque publié, donc à un NIVEAU D'IIV différent — et E11 a mesuré que comparer
# deux niveaux est faux. Le rang ne serait pas opposable au choix de la chaîne. Le jour où un bras
# demandera les deux, il faudra trancher ce que le diagnostic doit imposer, pas le découvrir ici.
if [ -n "${IIV:-}" ] && [ "${DIAG_EXHAUSTIF:-0}" = "1" ]; then
  echo "REFUS : le bras $CLE declare un masque d'IIV ($IIV) ET le passage diagnostique exhaustif."
  echo "        Le diagnostic appelle run_stage.jl separement : il ajusterait a un AUTRE niveau"
  echo "        d'IIV que la chaine, et son rang ne serait pas opposable (E11). A trancher."
  echo "EXIT=37"; exit 37
fi
echo "### masque IIV = ${IIV:-(non etabli — le bras garde l echelle)}"
# ── LE BUDGET PAR CANDIDAT, DÉCLARÉ UNE FOIS ET DÉRIVÉ DU BRAS ─────────────────────────────────
# Sept bras le relèvent dans leur `args_sup` (10 800 s sur pccp, 21 600 et 43 200 s sur les
# réplications à IOV), et ce drapeau-là arrive APRÈS celui-ci sur la ligne de commande, donc il
# gagne. La valeur EFFECTIVE du bras est donc celle de `args_sup` quand il en porte une.
# Elle est extraite ici plutôt que recopiée, parce que le passage diagnostique doit payer LE MÊME
# budget par candidat que la chaîne : un classement obtenu sous une autre horloge ne lui est pas
# opposable, et c'est exactement la faute que `lisibilite_avant_le_verdict` décrit.
FIT_BUDGET_S=900
case "${ARGS_SUP:-}" in
  *--fit-budget-s*) FIT_BUDGET_S=$(printf '%s\n' "$ARGS_SUP" | sed -n 's/.*--fit-budget-s[= ]\{1,\}\([0-9]\{1,\}\).*/\1/p') ;;
esac
[ -n "$FIT_BUDGET_S" ] || { echo "REFUS : --fit-budget-s present dans args_sup mais illisible : $ARGS_SUP"; echo "EXIT=36"; exit 36; }
echo "### budget par candidat effectif = $FIT_BUDGET_S s$(case "${ARGS_SUP:-}" in *--fit-budget-s*) echo " (declare par le bras)";; *) echo " (defaut du sbatch)";; esac)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
T0=$(date +%s)
cd "$TREE/pillars/pillar_B_appjp/julia" || { echo "EXIT=29"; exit 29; }
# Pas de redirection vers un pipe : le code de retour de la chaîne est ce qui compte, et un `| tee`
# rendrait celui de tee (quatre rechutes sur ce defaut).
$J -t 4 --project=. scripts/stages/run_all.jl \
  --dataset "$JEU_ABS" --outdir "$OUT" --engine saemude --resume \
  --max-loops 2 --budget 5 --fit-budget-s "$FIT_BUDGET_S" \
  --dv_units "$DV_UNITS" --dose-unit "$DOSE_UNIT" --python "$PY" \
  $ARGS_IOV $ARGS_IIV ${ARGS_SUP:-} \
  > "$OUT/chaine_passe$PASSE.log" 2>&1
rc=$?
T1=$(date +%s)
echo "### RC_CHAINE=$rc duree=$((T1-T0)) s"
tail -6 "$OUT/chaine_passe$PASSE.log" | sed 's/^/  /'

APRES=$(ls -1 "$OUT/checkpoints" 2>/dev/null | wc -l)
echo "### points de reprise : $AVANT -> $APRES"

# ── LE RÉSULTAT, ÉCRIT DÈS QUE LE BRAS LE REND ──────────────────────────────────────────────────
"$PY" "$TREE/scripts/pillar_b/campagne_resultat.py" \
  --out "$OUT" --cle "$CLE" --jeu "$JEU" --sha256 "$SHA_LU" --commit "$LU" \
  --worktree "$TREE" --dv-units "$DV_UNITS" --dose-unit "$DOSE_UNIT" --iov "$IOV" \
  --rc "$rc" --duree "$((T1-T0))" --passe "$PASSE" \
  --checkpoints-avant "$AVANT" --checkpoints-apres "$APRES" \
  --job "${SLURM_ARRAY_JOB_ID:-0}_${i}" --noeud "$(hostname)"
rc_res=$?

# ── LE RAPPORT HUMAIN DU BRAS, RENDU ICI PLUTÔT QU'À LA MAIN ────────────────────────────────────
# Demande d'O (2026-10-31), relayant le propriétaire : « que le pilier B crée un rapport qui
# explique les choix, les modèles testés avec leurs résultats ». Chaque bras du gel sort donc avec
# son rapport, sans relance manuelle.
#
# ⚠️ UN ÉCHEC DE RENDU NE FAIT PAS ÉCHOUER LE BRAS, et c'est délibéré : le rapport est une LECTURE
# des sorties, il ne produit aucun résultat scientifique. Faire tomber un bras de plusieurs heures
# parce qu'une figure n'a pas pu être tracée serait échanger un résultat contre sa présentation.
# Son code de retour va au journal pour être LU, pas pour décider — et il est consigné, parce
# qu'un rendu qui échoue en silence sur les 26 bras se lirait comme un rendu absent par conception.
#
# La sortie va DANS le répertoire du bras, qui est sous `artifacts/`, donc hors de git : un rapport
# sur un jeu patient (pccp, AADAPT) ne peut pas atterrir dans un fichier suivi.
"$PY" "$TREE/scripts/pillar_b/rapport_run.py" "$OUT" \
  --sortie "$OUT/RAPPORT_B.html" > "$OUT/rapport_rendu.log" 2>&1
rc_rapport=$?
if [ $rc_rapport -eq 0 ]; then
  echo "### RAPPORT_B.html rendu ($(wc -c < "$OUT/RAPPORT_B.html" 2>/dev/null || echo 0) octets)"
else
  echo "### ⚠️ RAPPORT NON RENDU rc=$rc_rapport — le bras n'en échoue PAS ; voir $OUT/rapport_rendu.log"
  tail -3 "$OUT/rapport_rendu.log" 2>/dev/null | sed 's/^/    /'
fi

# ── UNE RESOUMISSION SEULEMENT SUR PROGRÈS MESURÉ, ET JAMAIS SUR LA MÊME ERREUR ────────────────
# Un bras inachevé est resoumis pour qu'il reprenne — mais JAMAIS s'il n'a rien avancé : une
# resoumission sans progrès est une boucle qui consomme la file sans produire un résultat.
#
# ⚠️ « DU PROGRÈS » N'EST PAS « DU PROGRÈS LÀ OÙ ÇA BLOQUE », et ça a coûté trois jobs le 2026-10-27.
# Les bras 17, 18 et 19 ont écrit M0 et M1 (0 → 2 points de reprise, donc PROGRÈS mesuré) puis sont
# morts en M2 sur « 1 candidat NON ÉVALUÉ dans le budget ». La passe 2 reprenait de M2 avec le MÊME
# budget : même erreur, 25 à 41 minutes de nœud chacune, et seule l'absence de progrès à la passe 2
# a arrêté la boucle. On garde donc la SIGNATURE de l'erreur et on refuse de rejouer une panne
# identique — le progrès d'une étape franchie ne dit rien de l'étape qui échoue.
# ⚠️ Pas de pipe avant de lire le code de retour : c'est LUI qui décide (quatre rechutes sur ce motif).
VERDICT_SIG=$("$TREE/scripts/slurm/meme_erreur_que_la_passe_precedente.sh" \
              "$OUT" "$OUT/chaine_passe$PASSE.log")
MEME_ERREUR=$?
if [ "$rc_res" -ne 0 ] && [ "$MEME_ERREUR" = 0 ]; then
  echo "### PAS DE RESOUMISSION : la passe $PASSE est morte sur LA MEME erreur que la precedente."
  echo "###   $VERDICT_SIG"
  echo "###   Reprendre ne la changera pas — corriger la cause, puis resoumettre a la main."
elif [ "$rc_res" -ne 0 ] && [ "$APRES" -gt "$AVANT" ] && [ "$PASSE" -lt "$PLAFOND_PASSES" ]; then
  EX=$("$TREE/scripts/slurm/gold_exclude_busy.sh" 2>/dev/null) || EX=""
  OPT=""
  [ -n "$EX" ] && OPT="--exclude=$EX"
  echo "### bras inachevé mais avancé ($AVANT -> $APRES) : resoumission passe $((PASSE+1)) $OPT"
  # ⚠️ `--chdir` EST OBLIGATOIRE ICI, et son absence rendait la reprise INERTE (mesuré 2026-10-27).
  # Cette resoumission est émise depuis le NŒUD, après le `cd "$TREE/pillars/pillar_B_appjp/julia"`
  # de la ligne 199. SLURM prend alors ce répertoire pour `--chdir` du nouveau job, et l'en-tête
  # `#SBATCH --output=artifacts/ci_gate/logs/...` — un chemin RELATIF — s'y résout. Or
  # `<worktree>/pillars/pillar_B_appjp/julia/artifacts/ci_gate` n'existe pas : un worktree frais
  # n'a aucun des non-suivis, et le préparateur n'y lie que les modèles et les jeux. SLURM ne peut
  # pas créer le fichier de sortie, donc il ANNULE le job au lancement : job 1702607_1, CANCELLED
  # en 2 s, code 53, AUCUN journal — un bras qui se croyait repris n'a jamais démarré. La passe 1
  # marchait parce qu'elle est soumise depuis `$PRINCIPAL` par le lanceur ; on remet donc la passe N
  # dans les conditions EXACTES de la passe 1 plutôt que d'allonger le chemin de `--output`.
  sbatch --parsable --chdir="$PRINCIPAL" --array="$i" $OPT \
    --export=ALL,COMMIT="$COMMIT",TREE="$TREE",SORTIE="$SORTIE",PASSE="$((PASSE+1))",FRAIS=0 \
    "$TREE/scripts/slurm/campagne_b_v16.sbatch" || echo "### la resoumission a échoué"
elif [ "$rc_res" -ne 0 ]; then
  echo "### bras inachevé et SANS progres ($AVANT -> $APRES) ou plafond de passes atteint : pas de resoumission"
fi

# ── LA BORNE D'EMBOÎTEMENT SUR LA TABLE DE LA CHAÎNE — POUR LES 37 BRAS, POUR UN COÛT DE LECTURE ──
# La borne — l'optimum d'une structure RICHE ne peut pas être pire que celui de la RÉDUITE qu'elle
# emboîte — ne dépend PAS du nombre de candidats. Elle est donc vérifiable sur la table M2 du chemin
# SÉQUENTIEL, pas seulement sur un balayage exhaustif, et c'est là qu'elle compte le plus : c'est ce
# chemin qui décide la structure publiée. Mesuré sur un chemin de 6 candidats (`aadapt_f3`) : il
# porte au moins une paire emboîtée (`1cmt_lag_Ffix ⊃ 1cmt_oral_Ffix`).
#
# Le coût est une LECTURE de CSV, pas un ajustement. Elle tourne donc pour TOUS les bras, déclarants
# du diagnostic ou non, et son échec ne fait rien échouer.
#
# ⚠️ LE CONTEXTE EST PASSÉ EXPLICITEMENT (`--contexte chemin_de_la_chaine`). Le même lecteur sert les
# deux tables, et « rang 3 » ne veut pas dire la même chose sur un chemin de 6 candidats et sur un
# treillis de 16 — rien dans la table ne permet de les distinguer, un chemin de 6 et le treillis IV
# de 4 se ressemblant. Sans cette déclaration, un rang se lirait sur le mauvais ensemble.
if [ "$rc_res" -eq 0 ] && [ -r "$OUT/M2_candidates.csv" ]; then
  "$PY" "$TREE/scripts/pillar_b/diag_exhaustif.py" \
    --diag "$OUT" --chaine "$OUT" --cle "$CLE" \
    --voie "$(printf '%s\n' "${ARGS_SUP:-}" | sed -n 's/.*--voie[= ]\{1,\}\([^ ]\{1,\}\).*/\1/p')" \
    --structure-reference "${STRUCTURE_REFERENCE:-}" \
    --contexte chemin_de_la_chaine \
    --sortie "$OUT/EMBOITEMENT_CHAINE.json" \
    || echo "### ⚠️ EMBOITEMENT_CHAINE.json NON RENDU — le bras n'en echoue PAS"
elif [ "$rc_res" -eq 0 ]; then
  echo "### borne d'emboitement NON VERIFIEE : $OUT/M2_candidates.csv absent (M2 n'a pas ecrit sa table)"
fi

# ── LE PASSAGE EXHAUSTIF DIAGNOSTIQUE — DÉCLARÉ PAR LE BRAS, ET JAMAIS DÉCISIF ────────────────
# Demande d'O (2026-10-31) relayant le propriétaire : « chaque bras de DÉCOUVERTE sur un petit jeu
# reçoit un passage --exhaustive DIAGNOSTIQUE », avec le rang et le ΔBIC de la structure de
# référence dans le MÊME run. Trois conditions, et chacune est une ligne de ce bloc :
#
# (1) LE BRAS LE DÉCLARE. `diagnostic_exhaustif` dans la liste des références, pas un indice en dur
#     ni un préfixe de clé : le balayage coûte le treillis ENTIER (43 à 96 % du temps du pilier sur
#     seize structures), et c'est à la table des bras de dire qui le paie. Les trois bras pccp le
#     déclarent FAUX, et leur motif est écrit : la liste mesure déjà que la chaîne n'y évalue pas
#     tous ses candidats dans le budget, donc un balayage exhaustif y serait massivement tronqué.
#
# (2) IL NE FAIT JAMAIS ÉCHOUER LE BRAS. Son `rc` va au journal pour être LU, pas pour décider :
#     `exit $rc_res` est inchangé, et la structure publiée reste celle de la chaîne. Il ne tourne
#     qu'une fois le bras COMPLET (`rc_res = 0`), parce qu'un diagnostic sur une chaîne inachevée
#     classerait un treillis contre une structure qui n'est pas encore la retenue — et parce qu'une
#     passe suivante doit trouver le nœud libre.
#
# (3) ⚠️ CE N'EST PAS `--exhaustive`, ET LE DRAPEAU DE CE NOM EST REFUSÉ. `run_all.jl` lève :
#     « --exhaustive n'est pas lu par ce lanceur […] se fait avec --budget 0 ». Le drapeau a été
#     accepté et sans effet jusqu'au 2026-10-27, donc un appelant qui croyait payer l'exhaustif
#     obtenait la boucle. L'interrupteur réel est `--budget 0`, et c'est lui qui est passé ici.
#
# POURQUOI M2 SEUL, ET DEPUIS LES POINTS DE REPRISE DU BRAS. La question est « le pilier classe-t-il
# la référence en tête », et c'est M2 qui classe. Rejouer M0 et M1 repaierait la lecture des données
# et la proposition pour un résultat identique ; les COPIER garantit en plus que le balayage part du
# MÊME état que la chaîne publiée — mêmes données, mêmes unités, même init, même voie. Un classement
# obtenu depuis un autre état ne serait pas opposable à la structure retenue.
#
# ⚠️ LE BUDGET N'EST PAS EXPORTÉ DANS LE SHELL, il est posé SUR LA COMMANDE. `PKDT_B_FIT_BUDGET_S`
# entre dans la signature d'environnement que l'estampille de provenance compare (`env | grep
# ^PKDT_B_`), et un export ici serait emporté par le `--export=ALL` d'une resoumission : le job
# suivant calculerait sa signature AVANT ce bloc, la trouverait différente, et REFUSERAIT de
# reprendre (EXIT=35) tous les répertoires de la campagne. Une affectation sur la commande ne
# survit pas à la commande.
if [ "${DIAG_EXHAUSTIF:-0}" = "1" ] && [ "$rc_res" -eq 0 ]; then
  DIAG=$OUT/diagnostic_exhaustif
  VOIE=$(printf '%s\n' "${ARGS_SUP:-}" | sed -n 's/.*--voie[= ]\{1,\}\([^ ]\{1,\}\).*/\1/p')
  # `set -u` est actif : la variable doit EXISTER avant toute lecture, et son initialisation avait
  # disparu quand la première affectation est passée dans la branche du temps restant ci-dessous.
  MOTIF_NON_LANCE=""
  # ── LE PLAFOND EST BORNÉ PAR LE TEMPS QU'IL RESTE AU JOB ──────────────────────────────────────
  # ⚠️ SI SLURM TUE LE JOB PENDANT LE DIAGNOSTIC, `exit $rc_res` NE S'EXÉCUTE PAS : le bras sort en
  # TIMEOUT et `sacct` le montre en échec, alors que sa chaîne a réussi et que son résultat est
  # écrit. Un diagnostic qui est une LECTURE ne doit pas pouvoir changer le verdict du bras. On le
  # borne donc par le temps restant moins une marge, de sorte qu'il soit coupé par SON timeout
  # (code 124, consigné dans EXHAUSTIF_DIAG.json) et jamais par le mur du job.
  # `squeue -o %L` est lisible depuis un nœud de calcul (mesuré, job 1714187). S'il ne l'est pas, on
  # GARDE le plafond déclaré et on le DIT : un temps restant illisible ne doit pas lever la borne.
  _restant_s() {
    local t=${1:-} d=0
    [ -n "$t" ] || { echo ""; return; }
    case "$t" in UNLIMITED|INVALID|NOT_SET) echo ""; return ;; esac
    case "$t" in *-*) case "${t%%-*}" in ''|*[!0-9]*) echo ""; return ;; esac
                      d=10#${t%%-*}; t=${t#*-} ;; esac
    case "$t" in *[!0-9:]*) echo ""; return ;; esac
    local IFS=:
    set -- $t
    # `10#` est OBLIGATOIRE : SLURM imprime « 1:05:09 », et $((09)) échoue en base 8.
    case $# in
      3) echo $(( d*86400 + 10#$1*3600 + 10#$2*60 + 10#$3 )) ;;
      2) echo $(( d*86400 + 10#$1*60 + 10#$2 )) ;;
      1) echo $(( d*86400 + 10#$1 )) ;;
      *) echo "" ;;
    esac
  }
  PLAFOND_DIAG=${PLAFOND_DIAG:-21600}
  MARGE_DIAG=${MARGE_DIAG:-300}
  RESTE=$(_restant_s "$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null | head -1)")
  if [ -n "$RESTE" ]; then
    BORNE=$((RESTE - MARGE_DIAG))
    if [ "$BORNE" -le 0 ]; then
      echo "### diagnostic exhaustif NON LANCE : il reste $RESTE s au job, moins que la marge de $MARGE_DIAG s — le lancer ferait sortir le bras en TIMEOUT alors que sa chaine a REUSSI"
      MOTIF_NON_LANCE="il restait $RESTE s de mur au job, moins que la marge de $MARGE_DIAG s : lancer le balayage aurait fait tuer le JOB par SLURM, et la sortie sur rc_res ne se serait pas executee — un bras reussi se serait lu TIMEOUT"
    elif [ "$BORNE" -lt "$PLAFOND_DIAG" ]; then
      echo "### plafond du diagnostic RABAISSE de $PLAFOND_DIAG a $BORNE s (il reste $RESTE s au job, marge $MARGE_DIAG s)"
      PLAFOND_DIAG=$BORNE
    fi
  else
    echo "### temps restant du job ILLISIBLE : plafond du diagnostic GARDE a $PLAFOND_DIAG s (une lecture impossible ne leve pas la borne)"
  fi
  if [ ! -r "$OUT/checkpoints/M1.json" ] && [ -z "${MOTIF_NON_LANCE:-}" ]; then
    MOTIF_NON_LANCE="le point de reprise M1 du bras est absent ($OUT/checkpoints/M1.json) : le balayage ne pourrait pas partir du MEME etat que la chaine publiee, et un classement obtenu d'un autre etat ne lui est pas opposable"
  fi
  if [ -z "$MOTIF_NON_LANCE" ]; then
    rm -rf "$DIAG" && mkdir -p "$DIAG/checkpoints" || MOTIF_NON_LANCE="impossible de creer $DIAG"
  fi
  if [ -z "$MOTIF_NON_LANCE" ]; then
    cp -p "$OUT/checkpoints/M0.json" "$OUT/checkpoints/M1.json" "$DIAG/checkpoints/" ||       MOTIF_NON_LANCE="copie des points M0/M1 impossible"
  fi
  if [ -n "$MOTIF_NON_LANCE" ]; then
    echo "### DIAGNOSTIC EXHAUSTIF NON LANCE : $MOTIF_NON_LANCE"
    "$PY" "$TREE/scripts/pillar_b/diag_exhaustif.py" \
      --diag "$DIAG" --chaine "$OUT" --cle "$CLE" --voie "$VOIE" \
      --structure-reference "${STRUCTURE_REFERENCE:-}" \
      --motif-non-lance "$MOTIF_NON_LANCE" --sortie "$OUT/EXHAUSTIF_DIAG.json" || true
  else
    echo "### DIAGNOSTIC EXHAUSTIF : --budget 0 sur la voie « ${VOIE:-non declaree} », budget par candidat $FIT_BUDGET_S s, plafond $PLAFOND_DIAG s"
    # ⚠️ NI `--dv_units`, NI `--dose-unit`, NI `--voie` : M2 NE LES LIT PAS. Ils sont dans
    # `ARGS_CONNUS` de `run_stage.jl`, donc ACCEPTÉS, et IGNORÉS par la branche M2 — la classe de
    # défaut qui a coûté cinq heures au job 1246500_0, et que
    # `tests/test_pillar_b_run_stage_flags.py` a trouvée sur ce bloc même (porte rapide 1714182).
    # Ce n'est pas une perte : l'unité des concentrations (`dv_scale`), celle des doses
    # (`dose_units` + `dose_units_source`), la forme d'erreur et la décision de VOIE
    # (`verification.voie_administration`) sont TOUTES dans le point de reprise M1 qu'on vient de
    # copier. C'est le point copié qui pose l'état, pas ces drapeaux — et c'est ce que le
    # commentaire ci-dessus affirmait déjà. `--voie` n'est lu que par `run_m1`, qui est derrière nous.
    #
    # ⚠️⚠️ CE COMMENTAIRE ÉTAIT ENTRE LA CONTINUATION ET SA COMMANDE, ET IL CASSAIT LES DEUX GARDES
    # DE CE BLOC. Un `\` en fin de ligne suivi d'une ligne de COMMENTAIRE joint la continuation au
    # commentaire : `timeout "$PLAFOND_DIAG"` s'exécutait SEUL (d'où « Try 'timeout --help' » dans
    # quinze journaux), et la commande Julia partait comme une instruction SÉPARÉE — donc SANS le
    # plafond et SANS `PKDT_B_FIT_BUDGET_S`, qui n'est volontairement pas exporté (voir plus haut).
    # MESURÉ le 2026-11-02 sur les journaux : 15 des 16 bras qui ont lancé ce diagnostic depuis le
    # 2026-10-31 (336a61db) l'ont fait sans plafond ni budget par candidat, et l'un a tourné
    # 101 521 s — 28 h 12, soit 4,7 fois le plafond de 21 600 s — en rapportant RC_DIAGNOSTIC=0,
    # parce que `rc_diag=$?` lit le code de la commande Julia et avale le 125 de `timeout`. La
    # branche `[ $rc_diag -eq 124 ]` qui annonce une troncature ne pouvait donc JAMAIS se déclencher.
    # `bash -n` ne voit rien de tout cela : mesuré, il sort 0 sur la forme fautive.
    # `tests/test_sbatch_continuation_avant_commentaire.py` refuse désormais la forme dans tous les
    # scripts du dépôt.
    TD0=$(date +%s)
    PKDT_B_FIT_BUDGET_S="$FIT_BUDGET_S" timeout "$PLAFOND_DIAG" \
      $J -t 4 --project=. scripts/stages/run_stage.jl \
        --stage M2 --outdir "$DIAG" --from M1 --budget 0 \
        --engine saemude --python "$PY" \
        > "$DIAG/diagnostic.log" 2>&1
    rc_diag=$?
    TD1=$(date +%s)
    echo "### RC_DIAGNOSTIC=$rc_diag duree=$((TD1-TD0)) s$([ $rc_diag -eq 124 ] && echo " (PLAFOND $PLAFOND_DIAG s ATTEINT — le classement est partiel et le fichier le dira)")"
    tail -4 "$DIAG/diagnostic.log" 2>/dev/null | sed 's/^/    /'
    "$PY" "$TREE/scripts/pillar_b/diag_exhaustif.py" \
      --diag "$DIAG" --chaine "$OUT" --cle "$CLE" --voie "$VOIE" \
      --structure-reference "${STRUCTURE_REFERENCE:-}" \
      --rc-du-balayage "$rc_diag" --secondes "$((TD1-TD0))" \
      --sortie "$OUT/EXHAUSTIF_DIAG.json" || echo "### ⚠️ EXHAUSTIF_DIAG.json NON RENDU — le bras n'en echoue PAS"
  fi
elif [ "${DIAG_EXHAUSTIF:-0}" = "1" ]; then
  echo "### diagnostic exhaustif DECLARE mais bras INACHEVE (rc_res=$rc_res) : pas lance — la structure de la chaine n'est pas encore la retenue"
else
  # ⚠️ UNE LIGNE POUR L'ABSENCE, parce qu'un silence ne nomme pas sa racine. Sans elle, le journal
  # d'un bras non declarant est IDENTIQUE a celui d'un bras ou le bloc n'aurait pas ete atteint —
  # et sur 26 bras c'est la difference entre « 12 bras ne le declarent pas » et « le bloc est mort ».
  echo "### diagnostic exhaustif NON DECLARE pour $CLE (diagnostic_exhaustif absent ou faux dans la liste des references) : rien a lancer, et c'est une DECISION de la table des bras"
fi

echo "### fin=$(date -Is)"
# `sacct COMPLETED` n'est pas un succès si le script finit par un écho : on sort sur le code.
echo "EXIT=$rc_res"
exit $rc_res
