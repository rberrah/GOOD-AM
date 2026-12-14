# ─────────────────────────────────────────────────────────────────────────────
# repli.jl — LE VOCABULAIRE DES REPLIS, ET QUAND UN REPLI DEVIENT UN REFUS.
#
# POURQUOI CE FICHIER EXISTE. Deux étapes peuvent avancer SANS leur modèle : M1 sans le proposeur
# (l'ordre devient celui du treillis) et M2 sans la politique de réparation (la boucle suit l'ordre
# de M1). Les deux replis sont LÉGITIMES hors d'un run d'article — ils perdent la priorisation,
# jamais un candidat. Ils sont INACCEPTABLES dans un run reproductible : l'ablation « ordre du
# treillis » vaut 0,1562 d'exactitude contre 0,4313 pour la politique, donc un run replié ne mesure
# pas la méthode qu'il prétend mesurer. Mesuré deux fois : le 2026-10-17 (job 1614902) et le
# 2026-10-26 (job 1699941), DEUX runs d'article perdus parce que les `.joblib` non suivis
# manquaient d'un worktree épinglé et que les trois ponts répondaient `skipped` EN SILENCE.
#
# ⚠️ ET UNE CAUSE EST TOLÉRÉE, DÉLIBÉRÉMENT. `fallback_ajustement_echoue` ne dit rien du modèle :
# c'est l'ajustement du candidat courant qui a échoué, et la boucle doit continuer — refuser là
# transformerait un échec d'ajustement normal en abandon de la chaîne. La distinction est le fond
# de ce fichier : un modèle qu'on ne peut pas CHARGER n'est pas un candidat qu'on ne peut pas
# AJUSTER.
#
# Les causes vivent ICI et nulle part ailleurs, pour que le témoin lise LA MÊME liste que le code —
# la discipline de `ETAPES_PILIER_B`.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

"""Les neuf causes de repli de la politique de réparation, chacune nommée là où elle se produit.

Elles rendaient toutes le MÊME dictionnaire vide avant le 2026-10-26, et la boucle suivait l'ordre
de M1 sans que rien ne le dise."""
const CAUSES_REPLI_POLITIQUE = ("fallback_sans_outdir",
                                "fallback_pont_absent",
                                "fallback_traits_indisponibles",
                                "fallback_appel_echoue",
                                "fallback_reponse_absente",
                                "fallback_json_illisible",
                                "fallback_statut_",
                                "fallback_sans_lignes",
                                "fallback_ajustement_echoue")

"""La seule cause de repli TOLÉRÉE en mode reproductible : elle ne porte pas sur le modèle.

`fallback_ajustement_echoue` est l'échec d'ajustement du candidat courant. La boucle continue, et
c'est voulu. Toute autre cause signifie que le modèle ou son pont n'a pas pu être utilisé."""
const REPLI_TOLERE_EN_REPRODUCTIBLE = ("fallback_ajustement_echoue",)

"""Refuse — avec un motif — un repli de modèle quand le run se déclare reproductible.

`origine` est la valeur d'un champ `*_origin` : `data_shape` / `repair_policy` passent toujours,
`not_decided` aussi (rien n'a encore été décidé, ce n'est pas un repli). Hors mode reproductible,
rien n'est refusé : le repli reste tracé par le champ plat et par l'avertissement de l'étape.

⚠️ LE MESSAGE DIT LA CAUSE ET LE REMÈDE. Un refus qui dit seulement « modèle absent » envoie le
lecteur chercher lequel : les deux runs perdus l'ont été parce que personne ne savait que trois
`.joblib` non suivis manquaient d'un worktree."""
function refus_si_reproductible(role::AbstractString, origine::AbstractString;
                                reproductible::Bool=_mode_deterministe_appjp())
    reproductible || return nothing
    startswith(origine, "fallback_") || return nothing
    any(t -> startswith(origine, t), REPLI_TOLERE_EN_REPRODUCTIBLE) && return nothing
    error("$(role) : REPLI EN MODE REPRODUCTIBLE — origine « $(origine) ». " *
          "PKDT_B_DETERMINISTE est posé, donc ce run prétend mesurer la méthode ; or " *
          "$(role == "M1/proposeur" ? "l'ordre des candidats serait celui du TREILLIS" :
                                      "la boucle suivrait l'ordre de M1") " *
          "(ablation mesurée : 0,1562 d'exactitude contre 0,4313). Vérifier que les trois " *
          ".joblib — pillar_b_profile_multiclass, repair_policy_v8, adjudicator_julia_kb — sont " *
          "LISIBLES depuis la racine du run (ils ne sont PAS suivis par git, donc absents d'un " *
          "worktree frais), et que le python utilisé porte xgboost. Retirer PKDT_B_DETERMINISTE " *
          "pour accepter le repli en connaissance de cause.")
end
