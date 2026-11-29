# LA DISPERSION DU MINIMUM — CE QUI PEUT RENVERSER UN VERDICT, ET PAS L'ÉTENDUE DES DÉPARTS
#
# ⚠️ CORRECTION DU COULOIR O, 2026-11-01, ET ELLE EST JUSTE. Ma règle comparait l'écart de BIC à
# l'ÉTENDUE max−min des départs gardés. Or le verdict compare le MINIMUM de chaque côté : ce qui peut
# le renverser, c'est l'incertitude de CE minimum, pas l'atterrissage du départ le plus mauvais —
# que le multistart écarte précisément. Mesure qui tranche, sur mon propre CSV :
#   theophylline_demo, référence : `nca_g1` rend OFV 3 240,56 (RSE 52,5 %, donc GARDÉ par ma garde
#   d'absurdité à 1 000 %), les cinq autres départs tiennent entre 417,12 et 423,43. L'étendue de
#   3 082 points EST ce seul départ divergent — et elle retirait une concordance dont la marge, lue
#   sur la dispersion du minimum, vaut × 34.
#
# LA RÈGLE (décision d'O) : dispersion du minimum = (2ᵉ meilleur départ gardé − meilleur), de CHAQUE
# côté ; on retient le MAX des deux. Un écart est opposable s'il la dépasse. Elle s'applique AUSSI à
# la borne d'emboîtement, au MÊME facteur que le verdict.
#
# ⚠️ POURQUOI UNE DISPERSION EN OFV SERT À JUGER UN ÉCART DE BIC : à structure et à jeu fixés, BIC −
# OFV est une CONSTANTE (même compte de paramètres, même compte d'observations), donc la dispersion
# se transporte exactement d'une échelle à l'autre À L'INTÉRIEUR d'un côté. Entre les deux côtés la
# constante diffère, mais on ne compare jamais deux dispersions entre elles : on prend la plus grande
# comme tolérance.
#
# ⚠️ ET L'ÉTENDUE max−min RESTE PUBLIÉE À CÔTÉ. Elle mesure autre chose, qui vaut d'être su : la
# fiabilité d'UN départ isolé. Sur la tobramycine un `1cmt_iv` à deux paramètres atterrit à 83,3 /
# 115,3 / 141,5 / 142,0 sur quatre départs gardés — un seul départ y serait une loterie. Les deux
# mesures répondent à deux questions et aucune ne remplace l'autre.
#
# Ce fichier ne dépend de RIEN : la règle est de l'arithmétique, son témoin doit pouvoir tourner sur
# le nœud de connexion en une seconde, sans charger nlmixr2.
# clinical_use=false · research_poc_only=true

# Le facteur vaut UN sur la dispersion du minimum. Le 10 de `FACTEUR_OPPOSABILITE` appartenait à
# l'étendue max−min, qui est une quantité DIFFÉRENTE : transporter le facteur d'une mesure à l'autre
# serait la cinquième faute de la journée de la famille « même nom, autre objet ».
FACTEUR_DISPERSION <- 1

#' La dispersion du minimum : l'écart entre le meilleur départ et le deuxième meilleur.
#'
#' Rend `list(valeur, n, absente_car)`. ⚠️ UN SEUL DÉPART NE DONNE PAS UNE DISPERSION DE ZÉRO, il
#' n'en donne AUCUNE : un zéro se lirait « minimum reproductible » alors que rien ne l'a reproduit.
dispersion_du_minimum <- function(ofvs) {
  o <- sort(ofvs[is.finite(ofvs)])
  if (length(o) < 2)
    return(list(valeur = NA_real_, n = length(o),
                absente_car = sprintf(paste0("%d depart retenu : la dispersion du minimum demande ",
                                             "au moins DEUX atterrissages, et zero n'en est pas une"),
                                      length(o))))
  list(valeur = o[2] - o[1], n = length(o), absente_car = "")
}

#' Le verdict à trois états, la dispersion du minimum servant de tolérance.
#'
#' `ecart` est (pilier − référence) : négatif = le pilier est meilleur.
verdict_par_dispersion <- function(ecart, disp_a, disp_b, quoi = "BIC",
                                   facteur = FACTEUR_DISPERSION) {
  d <- suppressWarnings(max(c(disp_a, disp_b), na.rm = TRUE))
  if (!is.finite(d))
    return(list(etat = "non_conclu", dispersion = NA_real_, marge = NA_real_,
                raison = paste0("aucune dispersion du minimum mesuree des deux cotes : ",
                                "l'incertitude du minimum est INCONNUE")))
  if (!is.finite(ecart))
    return(list(etat = "non_conclu", dispersion = d, marge = NA_real_,
                raison = sprintf("%s illisible d'un cote au moins", quoi)))
  seuil <- facteur * d
  marge <- if (seuil > 0) abs(ecart) / seuil else Inf
  if (abs(ecart) <= seuil)
    return(list(etat = "non_conclu", dispersion = d, marge = marge,
                raison = sprintf(paste0("ecart de %s %.2f sous la dispersion du minimum %.2f ",
                                        "(marge x %.2f) : l'incertitude du minimum suffit a ",
                                        "l'expliquer"), quoi, ecart, seuil, marge)))
  list(etat = if (ecart < 0) "accord" else "desaccord", dispersion = d, marge = marge,
       raison = sprintf("ecart de %s %.2f au-dela de la dispersion du minimum %.2f (marge x %.2f)",
                        quoi, ecart, seuil, marge))
}
