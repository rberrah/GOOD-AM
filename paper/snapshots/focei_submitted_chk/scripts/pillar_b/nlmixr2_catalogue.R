# ─────────────────────────────────────────────────────────────────────────────
# nlmixr2_catalogue.R — LES STRUCTURES nlmixr2, ET LEUR PRÉPARATION DE DONNÉES. UNE SEULE FOIS.
#
# Extrait de `arbitrage_nlmixr2.R` le 2026-09-26 pour l'item 2 du cap (`Nlmixr2Engine` derrière
# `PKEngine`/`EngineFit`). Deux consommateurs le SOURCENT : le script d'arbitrage, qui oppose deux
# structures sur un même jeu, et le pont du moteur, appelé depuis la boucle Julia M0→M10. Aucun des
# deux ne recopie une structure : un modèle nlmixr2 écrit deux fois est un modèle qui divergera.
#
# Le fichier ne charge AUCUNE bibliothèque et ne lit aucun argument : c'est l'appelant qui
# `library(nlmixr2)` avant de sourcer, pour que l'échec d'installation se lise chez lui.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

# ── LES STRUCTURES, ÉCRITES POUR CORRESPONDRE UNE À UNE À CELLES DU MOTEUR ───────────────────
# Chaque modèle déclare exactement les paramètres de la structure Julia homonyme. Les commentaires
# nomment cette correspondance : c'est elle qui rend le duel interprétable.

# 1cmt_oral_Ffix : [KA, CL, V]
m_1cmt_oral <- function() {
  ini({ tka <- log(1.1); tcl <- log(5.0); tv <- log(50)
        eta.ka ~ 0.1; eta.cl ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ ka <- exp(tka + eta.ka); cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v)
          d/dt(depot) <- -ka * depot
          d/dt(centr) <- ka * depot - (cl / v) * centr
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# 1cmt_lag_Ffix : [KA, TLAG, CL, V]
m_1cmt_lag <- function() {
  ini({ tka <- log(1.1); tcl <- log(5.0); tv <- log(50); tlag <- log(0.5)
        eta.ka ~ 0.1; eta.cl ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ ka <- exp(tka + eta.ka); cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v)
          lag(depot) <- exp(tlag)
          d/dt(depot) <- -ka * depot
          d/dt(centr) <- ka * depot - (cl / v) * centr
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# 1cmt_lag_mm_Ffix : [KA, TLAG, Vmax, Km, V] — le choix du pilier sur la théophylline
m_1cmt_lag_mm <- function() {
  ini({ tka <- log(1.1); tvmax <- log(7.0); tkm <- log(0.65); tv <- log(50); tlag <- log(0.5)
        eta.ka ~ 0.1; eta.vmax ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ ka <- exp(tka + eta.ka); vmax <- exp(tvmax + eta.vmax)
          km <- exp(tkm); v <- exp(tv + eta.v)
          lag(depot) <- exp(tlag)
          d/dt(depot) <- -ka * depot
          d/dt(centr) <- ka * depot - vmax * (centr / v) / (km + centr / v)
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# 1cmt_transit_Ffix : [KTR, CL, V] — chaîne de N=3, comme `N_TRANSIT` du moteur
m_1cmt_transit <- function() {
  ini({ tktr <- log(1.15); tcl <- log(5.0); tv <- log(50)
        eta.ktr ~ 0.1; eta.cl ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ ktr <- exp(tktr + eta.ktr); cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v)
          d/dt(depot) <- -ktr * depot
          d/dt(tr1)   <- ktr * depot - ktr * tr1
          d/dt(tr2)   <- ktr * tr1   - ktr * tr2
          d/dt(centr) <- ktr * tr2   - (cl / v) * centr
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# 2cmt_transit_Ffix : [KTR, CL, Q, V1, V2] — la référence du tacrolimus
m_2cmt_transit <- function() {
  ini({ tktr <- log(1.15); tcl <- log(5.0); tv <- log(50); tq <- log(7.0); tvp <- log(120)
        eta.ktr ~ 0.1; eta.cl ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ ktr <- exp(tktr + eta.ktr); cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v)
          q <- exp(tq); vp <- exp(tvp)
          d/dt(depot) <- -ktr * depot
          d/dt(tr1)   <- ktr * depot - ktr * tr1
          d/dt(tr2)   <- ktr * tr1   - ktr * tr2
          d/dt(centr) <- ktr * tr2 - (cl / v) * centr - (q / v) * centr + (q / vp) * peri
          d/dt(peri)  <- (q / v) * centr - (q / vp) * peri
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# 2cmt_zero_Ffix : [DUR, CL, Q, V1, V2] — la référence de la tobramycine.
# La durée est ESTIMÉE (`dur()`), ce qui exige `rate = -2` sur les lignes de dose : le pilote
# l'ajoute pour cette structure et pour elle seule.
m_2cmt_zero <- function() {
  ini({ tdur <- log(1.0); tcl <- log(5.0); tv <- log(50); tq <- log(7.0); tvp <- log(120)
        eta.cl ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v); q <- exp(tq); vp <- exp(tvp)
          dur(centr) <- exp(tdur)
          d/dt(centr) <- -(cl / v) * centr - (q / v) * centr + (q / vp) * peri
          d/dt(peri)  <- (q / v) * centr - (q / vp) * peri
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# 2cmt_oral_Ffix : [KA, CL, Q, V1, V2]
m_2cmt_oral <- function() {
  ini({ tka <- log(1.1); tcl <- log(5.0); tv <- log(50); tq <- log(7.0); tvp <- log(120)
        eta.ka ~ 0.1; eta.cl ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ ka <- exp(tka + eta.ka); cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v)
          q <- exp(tq); vp <- exp(tvp)
          d/dt(depot) <- -ka * depot
          d/dt(centr) <- ka * depot - (cl / v) * centr - (q / v) * centr + (q / vp) * peri
          d/dt(peri)  <- (q / v) * centr - (q / vp) * peri
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# 2cmt_lag_Ffix : [KA, TLAG, CL, Q, V1, V2] — le choix du pilier sur pccp (v14) et la vérité de sim_2cmt_lag
m_2cmt_lag <- function() {
  ini({ tka <- log(1.1); tcl <- log(5.0); tv <- log(50); tq <- log(7.0); tvp <- log(120); tlag <- log(0.5)
        eta.ka ~ 0.1; eta.cl ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ ka <- exp(tka + eta.ka); cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v)
          q <- exp(tq); vp <- exp(tvp)
          lag(depot) <- exp(tlag)
          d/dt(depot) <- -ka * depot
          d/dt(centr) <- ka * depot - (cl / v) * centr - (q / v) * centr + (q / vp) * peri
          d/dt(peri)  <- (q / v) * centr - (q / vp) * peri
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# 1cmt_iv : [CL, V] — dose au central ; la perfusion vient de RATE (données), bolus si RATE = 0
m_1cmt_iv <- function() {
  ini({ tcl <- log(5.0); tv <- log(50)
        eta.cl ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v)
          d/dt(centr) <- -(cl / v) * centr
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# 2cmt_iv : [CL, Q, V1, V2] — la référence de la tobramycine une fois sa perfusion déclarée
m_2cmt_iv <- function() {
  ini({ tcl <- log(5.0); tv <- log(50); tq <- log(7.0); tvp <- log(120)
        eta.cl ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v); q <- exp(tq); vp <- exp(tvp)
          d/dt(centr) <- -(cl / v) * centr - (q / v) * centr + (q / vp) * peri
          d/dt(peri)  <- (q / v) * centr - (q / vp) * peri
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# ── ÉLIMINATION SATURABLE EN IV, ET LA TROISIÈME DISTRIBUTION ────────────────────────────────
# Ajoutées le 2026-10-31 sur demande du propriétaire relayée par O. Ce ne sont pas des structures
# de confort : `1cmt_iv_mm` est la RÉFÉRENCE du bras drug_08 et `2cmt_iv_mm` celle de drug_02
# (CAMPAGNE_v16_REFERENCES.json), donc ces deux bras ne pouvaient PAS être arbitrés du tout — le
# catalogue ne savait pas ajuster leur modèle publié.

# 1cmt_iv_mm : [Vmax, Km, V] — pk_engine.jl:589, predict_1cmt_iv_mm.
# La forme de l'ODE est celle du moteur à l'identique : `dy = -vmax*cc/(km+cc)` avec `cc = y/v`,
# donc Vmax est un DÉBIT MASSIQUE et Km une CONCENTRATION. Écrire `vmax*centr/(km+centr)` serait un
# autre modèle, dont le Km ne serait plus une concentration — et le duel comparerait deux choses.
# L'IIV porte sur Vmax et V, pas sur Km : non identifiable en variabilité, comme pour 1cmt_lag_mm.
m_1cmt_iv_mm <- function() {
  ini({ tvmax <- log(7.0); tkm <- log(0.65); tv <- log(50)
        eta.vmax ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ vmax <- exp(tvmax + eta.vmax); km <- exp(tkm); v <- exp(tv + eta.v)
          d/dt(centr) <- -vmax * (centr / v) / (km + centr / v)
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# 2cmt_iv_mm : [Vmax, Km, Q, V1, V2] — pk_engine.jl:591, predict_2cmt_iv_mm.
m_2cmt_iv_mm <- function() {
  ini({ tvmax <- log(7.0); tkm <- log(0.65); tv <- log(50); tq <- log(7.0); tvp <- log(120)
        eta.vmax ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ vmax <- exp(tvmax + eta.vmax); km <- exp(tkm); v <- exp(tv + eta.v)
          q <- exp(tq); vp <- exp(tvp)
          d/dt(centr) <- -vmax * (centr / v) / (km + centr / v) - (q / v) * centr + (q / vp) * peri
          d/dt(peri)  <- (q / v) * centr - (q / vp) * peri
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# ⚠️ LES DEUX SUIVANTES N'ONT **AUCUN** HOMONYME DANS pk_engine.jl, ET C'EST LEUR RAISON D'ÊTRE.
# Le commentaire d'en-tête de ce fichier dit que chaque modèle correspond un pour un à une structure
# Julia. Ces deux-là sont l'exception DÉLIBÉRÉE : aucun des deux treillis (LATTICE_16, LATTICE_IV)
# ne porte l'axe « trois compartiments », si bien que les vérités de drug_09 (3cmt_iv_linear) et de
# drug_10 (3cmt_iv_mm) sont hors de ce que le pilier peut proposer — les références v16 les
# déclarent `non_replicable` pour cette raison exacte. Elles ne servent donc pas à reproduire un
# choix du pilier : elles servent à demander à un estimateur INDÉPENDANT si la troisième
# distribution bat notre 2cmt. Une réponse « oui » ne serait pas une erreur du pilier mais la mesure
# du coût de l'amputation du treillis ; une réponse « non » dirait que l'axe manquant ne coûte rien
# sur ces jeux. Ni l'une ni l'autre ne se lit comme un rang.
# 3cmt_iv_linear : [CL, Q2, Q3, V1, V2, V3]
m_3cmt_iv_linear <- function() {
  ini({ tcl <- log(5.0); tv <- log(50); tq2 <- log(7.0); tvp2 <- log(120)
        tq3 <- log(1.0); tvp3 <- log(300)
        eta.cl ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v)
          q2 <- exp(tq2); vp2 <- exp(tvp2); q3 <- exp(tq3); vp3 <- exp(tvp3)
          d/dt(centr) <- -(cl / v) * centr - (q2 / v) * centr + (q2 / vp2) * peri2 -
                          (q3 / v) * centr + (q3 / vp3) * peri3
          d/dt(peri2) <- (q2 / v) * centr - (q2 / vp2) * peri2
          d/dt(peri3) <- (q3 / v) * centr - (q3 / vp3) * peri3
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# 3cmt_iv_mm : [Vmax, Km, Q2, Q3, V1, V2, V3] — la vérité de drug_10.
# ⚠️ AJOUTÉE AU-DELÀ DE LA DEMANDE, qui nomme « une 3cmt_iv linéaire ». Sans elle, drug_10 serait
# arbitré contre une 3cmt LINÉAIRE là où sa vérité est saturable : l'écart mesuré mélangerait alors
# l'axe de distribution et l'axe d'élimination, et ne dirait ni l'un ni l'autre.
m_3cmt_iv_mm <- function() {
  ini({ tvmax <- log(7.0); tkm <- log(0.65); tv <- log(50); tq2 <- log(7.0); tvp2 <- log(120)
        tq3 <- log(1.0); tvp3 <- log(300)
        eta.vmax ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ vmax <- exp(tvmax + eta.vmax); km <- exp(tkm); v <- exp(tv + eta.v)
          q2 <- exp(tq2); vp2 <- exp(tvp2); q3 <- exp(tq3); vp3 <- exp(tvp3)
          d/dt(centr) <- -vmax * (centr / v) / (km + centr / v) -
                          (q2 / v) * centr + (q2 / vp2) * peri2 -
                          (q3 / v) * centr + (q3 / vp3) * peri3
          d/dt(peri2) <- (q2 / v) * centr - (q2 / vp2) * peri2
          d/dt(peri3) <- (q3 / v) * centr - (q3 / vp3) * peri3
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}

# ── LA CHAÎNE DE TRANSIT DE LONGUEUR n, PARCE QUE B EN RETIENT UNE DE CINQ ──────────────────────
# Le bras `pccp_woillard2011` du tag retient `2cmt_transit_Ffix_n5`, que ce catalogue n'avait pas :
# arbitrer ses covariables « à structure fixée » exigeait donc une structure que je ne savais pas
# écrire. Troisième trou du catalogue comblé par une demande, après les quatre structures IV.
#
# ⚠️ LA CONVENTION EST CELLE DU MOTEUR, LUE DANS SON SOURCE (`pk_engine.jl:151-168`) ET NON DEVINÉE :
# « n COMPARTIMENTS **ET** n TRANSFERTS À KTR, PARCE QU'IL N'Y A PAS DE DÉPÔT » — la dose entre
# directement dans le premier compartiment de la chaîne, donc MTT = n/ktr. La convention de Savic,
# celle des publications, intercale un dépôt et ses `n` compartiments font `n+1` transferts : le
# même nombre désigne deux modèles. Woillard 2011 (« three transit compartments ») = 3 compartiments
# derrière un dépôt = QUATRE transferts = `n = 4` dans cette convention.
# Le `m_2cmt_transit` écrit à la main plus haut vaut n = 3 : depot→tr1→tr2→centr, la dose entrant
# dans `depot`, qui EST le premier compartiment de la chaîne. Le générateur le reproduit, et un
# témoin l'exige — sinon rien ne dirait que les deux conventions se sont croisées.
m_2cmt_transit_n <- function(n) {
  if (!is.numeric(n) || n < 1 || n != round(n))
    stop(sprintf("REFUS : longueur de chaine de transit '%s' : il faut un entier >= 1", n))
  noms <- c("depot", if (n >= 2) paste0("tr", seq_len(n - 1)))
  # n transferts : depot -> tr1 -> ... -> tr(n-1) -> centr.
  edo <- character(0)
  edo <- c(edo, sprintf("d/dt(%s) <- -ktr * %s", noms[1], noms[1]))
  for (i in seq_len(n - 1))
    edo <- c(edo, sprintf("d/dt(%s) <- ktr * %s - ktr * %s", noms[i + 1], noms[i], noms[i + 1]))
  dernier <- noms[n]
  txt <- sprintf('function() {
  ini({ tktr <- log(1.15); tcl <- log(5.0); tv <- log(50); tq <- log(7.0); tvp <- log(120)
        eta.ktr ~ 0.1; eta.cl ~ 0.1; eta.v ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ ktr <- exp(tktr + eta.ktr); cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v)
          q <- exp(tq); vp <- exp(tvp)
          %s
          d/dt(centr) <- ktr * %s - (cl / v) * centr - (q / v) * centr + (q / vp) * peri
          d/dt(peri)  <- (q / v) * centr - (q / vp) * peri
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}', paste(edo, collapse = "\n          "), dernier)
  eval(parse(text = txt))
}

# ⚠️ LA FONCTION GENEREE, PAS UNE ENVELOPPE QUI L'APPELLE. Ecrit d'abord
# `function() m_2cmt_transit_n(5)()`, ce qui MARCHE pour ajuster mais dont `deparse()` ne rend que
# l'enveloppe : `injecter_covariables` lit le SOURCE du modele pour y poser ses termes, et il a
# trouve zero ligne definissant `ktr`. Le job 1714643 est mort en 18 s sur ce refus — et c'est le
# refus qui a bien fonctionne : sans lui, le modele serait parti SANS les effets demandes, et un
# effet silencieusement absent se lit comme un effet nul.
m_2cmt_transit_n4 <- m_2cmt_transit_n(4)
m_2cmt_transit_n5 <- m_2cmt_transit_n(5)
m_2cmt_transit_n6 <- m_2cmt_transit_n(6)
m_2cmt_transit_n7 <- m_2cmt_transit_n(7)

MODELES <- list(
  "1cmt_oral_Ffix"    = m_1cmt_oral,   "1cmt_lag_Ffix"     = m_1cmt_lag,
  "1cmt_lag_mm_Ffix"  = m_1cmt_lag_mm, "1cmt_transit_Ffix" = m_1cmt_transit,
  "2cmt_transit_Ffix" = m_2cmt_transit,"2cmt_zero_Ffix"    = m_2cmt_zero,
  "2cmt_oral_Ffix"    = m_2cmt_oral,   "2cmt_lag_Ffix"     = m_2cmt_lag,
  "1cmt_iv"           = m_1cmt_iv,     "2cmt_iv"           = m_2cmt_iv,
  "1cmt_iv_mm"        = m_1cmt_iv_mm,  "2cmt_iv_mm"        = m_2cmt_iv_mm,
  "3cmt_iv_linear"    = m_3cmt_iv_linear, "3cmt_iv_mm"     = m_3cmt_iv_mm,
  # n = 4 est le modele PUBLIE de Woillard (3 compartiments derriere un depot) ; n = 5 est
  # celui que B RETIENT sur le tag. Les deux sont la pour que la comparaison soit possible.
  "2cmt_transit_Ffix_n4" = m_2cmt_transit_n4, "2cmt_transit_Ffix_n5" = m_2cmt_transit_n5, "2cmt_transit_Ffix_n6" = m_2cmt_transit_n6, "2cmt_transit_Ffix_n7" = m_2cmt_transit_n7
)
# Le compartiment qui reçoit la dose, par structure. Le nommer plutôt que l'indexer évite qu'un
# ajout de compartiment ne déplace silencieusement la dose.
CMT_DOSE <- list(
  "1cmt_oral_Ffix"="depot", "1cmt_lag_Ffix"="depot", "1cmt_lag_mm_Ffix"="depot",
  "1cmt_transit_Ffix"="depot", "2cmt_transit_Ffix"="depot", "2cmt_zero_Ffix"="centr",
  "2cmt_oral_Ffix"="depot", "2cmt_lag_Ffix"="depot", "1cmt_iv"="centr", "2cmt_iv"="centr",
  "1cmt_iv_mm"="centr", "2cmt_iv_mm"="centr", "3cmt_iv_linear"="centr", "3cmt_iv_mm"="centr",
  "2cmt_transit_Ffix_n4"="depot", "2cmt_transit_Ffix_n5"="depot", "2cmt_transit_Ffix_n6"="depot", "2cmt_transit_Ffix_n7"="depot"
)

# ── L'INIT : CELLE QUE NOTRE MOTEUR CALCULE, OU RIEN ─────────────────────────────────────────
# Relecture de B, 2026-10-31 : « notre moteur initialise DEPUIS LA DONNÉE (`auto_init_natural`),
# nlmixr2 reçoit des constantes réglées sur la THÉOPHYLLINE ; sur un jeu à une autre échelle ça
# nous avantage systématiquement, et c'est une asymétrie plus grande que les structures manquantes. »
# Mesuré sur drug_08 le même jour, et l'ampleur dépasse l'argument : `2cmt_iv_mm` parti des
# constantes du catalogue rend OFV = 1394,52, et parti d'une init tirée des données OFV = 686,10 —
# 708 points, sur un modèle qui EMBOÎTE son adversaire et l'ajustait pourtant plus mal de 212 points.
# Le « désaccord » mesuré par le job 1714195 n'était pas structurel : c'était l'init.
#
# L'init vient de `scripts/pillar_b/dump_auto_init.jl`, qui APPELLE `auto_init_natural` plutôt que
# de le reproduire. Les noms sont ceux du moteur (CL, V, V1, V2, Q, KA, KTR, TLAG, DUR, Vmax, Km) ;
# la correspondance avec les `t*` de nlmixr2 est déclarée ici, structure par structure.
#
# ⚠️ CE QUI N'A PAS D'INIT DU MOTEUR RESTE À LA CONSTANTE DU CATALOGUE, ET LE DIT. Le troisième
# compartiment n'existe pas dans `auto_init_natural` : `V3`/`Q3` gardent donc la valeur écrite dans
# le modèle, et `init_appliquee` nomme les clés posées ET celles laissées. Une init partielle
# annoncée comme complète est pire qu'une init constante, parce qu'elle a l'air mesurée.
CORRESPONDANCE_INIT <- list(
  "1cmt_oral_Ffix"    = list(tka = "KA", tcl = "CL", tv = "V"),
  "1cmt_lag_Ffix"     = list(tka = "KA", tcl = "CL", tv = "V", tlag = "TLAG"),
  "1cmt_lag_mm_Ffix"  = list(tka = "KA", tvmax = "Vmax", tkm = "Km", tv = "V", tlag = "TLAG"),
  "1cmt_transit_Ffix" = list(tktr = "KTR", tcl = "CL", tv = "V"),
  "2cmt_transit_Ffix" = list(tktr = "KTR", tcl = "CL", tv = "V1", tq = "Q", tvp = "V2"),
  "2cmt_transit_Ffix_n4" = list(tktr = "KTR", tcl = "CL", tv = "V1", tq = "Q", tvp = "V2"),
  "2cmt_transit_Ffix_n5" = list(tktr = "KTR", tcl = "CL", tv = "V1", tq = "Q", tvp = "V2"),
  "2cmt_transit_Ffix_n6" = list(tktr = "KTR", tcl = "CL", tv = "V1", tq = "Q", tvp = "V2"),
  "2cmt_transit_Ffix_n7" = list(tktr = "KTR", tcl = "CL", tv = "V1", tq = "Q", tvp = "V2"),
  "2cmt_zero_Ffix"    = list(tdur = "DUR", tcl = "CL", tv = "V1", tq = "Q", tvp = "V2"),
  "2cmt_oral_Ffix"    = list(tka = "KA", tcl = "CL", tv = "V1", tq = "Q", tvp = "V2"),
  "2cmt_lag_Ffix"     = list(tka = "KA", tcl = "CL", tv = "V1", tq = "Q", tvp = "V2", tlag = "TLAG"),
  "1cmt_iv"           = list(tcl = "CL", tv = "V"),
  "2cmt_iv"           = list(tcl = "CL", tv = "V1", tq = "Q", tvp = "V2"),
  "1cmt_iv_mm"        = list(tvmax = "Vmax", tkm = "Km", tv = "V"),
  "2cmt_iv_mm"        = list(tvmax = "Vmax", tkm = "Km", tv = "V1", tq = "Q", tvp = "V2"),
  # 3 compartiments : le moteur n'a ni V3 ni Q3 dans son auto-init. Les deux restent constants.
  "3cmt_iv_linear"    = list(tcl = "CL", tv = "V1", tq2 = "Q", tvp2 = "V2"),
  "3cmt_iv_mm"        = list(tvmax = "Vmax", tkm = "Km", tv = "V1", tq2 = "Q", tvp2 = "V2")
)

# Les parametres d'IIV de chaque structure, pour que le NIVEAU D'IIV soit publie a cote du BIC.
# Relecture de B, point 6 : notre moteur CHERCHE la structure d'IIV (il a mesure un candidat
# `full_pruned`), alors que ces modeles la FIXENT. Un BIC compare entre deux niveaux d'IIV n'est pas
# like-with-like, et un lecteur doit pouvoir voir la paire avant de lire l'ecart.
NIVEAU_IIV <- list(
  "1cmt_oral_Ffix" = c("ka","cl","v"), "1cmt_lag_Ffix" = c("ka","cl","v"),
  "1cmt_lag_mm_Ffix" = c("ka","vmax","v"), "1cmt_transit_Ffix" = c("ktr","cl","v"),
  "2cmt_transit_Ffix" = c("ktr","cl","v"), "2cmt_zero_Ffix" = c("cl","v"),
  "2cmt_oral_Ffix" = c("ka","cl","v"), "2cmt_lag_Ffix" = c("ka","cl","v"),
  "1cmt_iv" = c("cl","v"), "2cmt_iv" = c("cl","v"),
  "1cmt_iv_mm" = c("vmax","v"), "2cmt_iv_mm" = c("vmax","v"),
  "3cmt_iv_linear" = c("cl","v"), "3cmt_iv_mm" = c("vmax","v"),
  "2cmt_transit_Ffix_n4" = c("ktr","cl","v"), "2cmt_transit_Ffix_n5" = c("ktr","cl","v"), "2cmt_transit_Ffix_n6" = c("ktr","cl","v"), "2cmt_transit_Ffix_n7" = c("ktr","cl","v")
)

# ── LIRE UN PARAMETRE AJUSTE : `parFixedDf$Estimate` EST SUR L'ECHELLE `t*`, PAS LA NATURELLE ──
# ⚠️ DEFAUT MESURE LE 2026-11-01, ET IL A INVALIDE TROIS MESURES. J'ai lu `parFixedDf$Estimate` comme
# une valeur NATURELLE et applique `log()` dessus avant de la repasser a `ini()` — donc un log du log.
# Deux preuves par l'impossibilite :
#   · theophylline_demo, oral : Estimate CL = -3,204. Une clairance NEGATIVE est impossible ; sur
#     l'echelle log elle vaut exp(-3,204) = 0,0406 L/h/kg, la valeur de manuel. Et `log(-3,204)` rend
#     NaN, ce qui a fait echouer le controle au meme theta (job 1714433, code 5 — la garde a tenu).
#   · drug_08 : l'init posait `tvmax = log(110,5537) = 4,7055` et l'Estimate lu vaut 5,203. Sur
#     l'echelle log l'ajustement a bouge d'un facteur 1,64 ; sur la naturelle il aurait divise Vmax
#     par 21. La premiere lecture est la seule plausible.
# `Estimate` SE REPASSE DONC TEL QUEL a `ini()`, qui attend la valeur du `t*`.
theta_ajustes <- function(f) {
  pf <- try(f$parFixedDf, silent = TRUE)
  if (inherits(pf, "try-error") || is.null(pf)) return(NULL)
  v <- suppressWarnings(as.numeric(pf$Estimate))
  names(v) <- rownames(pf)
  v <- v[is.finite(v)]
  # ⚠️ Un `t*` non fini n'est pas « absent », c'est un ajustement a ne pas propager : on l'ECARTE et
  # l'appelant verra qu'il manque, plutot que de recevoir un NaN qui fera echouer autre chose.
  if (!length(v)) NULL else as.list(v)
}

appliquer_init <- function(mod, structure, init) {
  corr <- CORRESPONDANCE_INIT[[structure]]
  if (is.null(corr) || is.null(init) || !length(init))
    return(list(modele = mod, posees = character(0), laissees = names(corr),
                note = "aucune init du moteur : les constantes du catalogue restent"))
  vals <- list(); posees <- character(0); laissees <- character(0)
  for (tn in names(corr)) {
    k <- corr[[tn]]
    x <- suppressWarnings(as.numeric(init[[k]]))
    # Une valeur non finie ou <= 0 ne passe PAS sur une echelle log : on la laisse a la constante
    # et on la NOMME, plutot que de propager un NaN qui ferait echouer l'ajustement pour une raison
    # qui n'est pas la structure.
    if (length(x) == 1 && is.finite(x) && x > 0) {
      vals[[tn]] <- log(x); posees <- c(posees, paste0(tn, "=", k))
    } else laissees <- c(laissees, paste0(tn, "(", k, ")"))
  }
  if (!length(vals))
    return(list(modele = mod, posees = character(0), laissees = laissees,
                note = "aucune cle utilisable dans l'init du moteur"))
  m2 <- try(do.call(nlmixr2est::ini, c(list(mod), vals)), silent = TRUE)
  if (inherits(m2, "try-error"))
    return(list(modele = mod, posees = character(0), laissees = names(corr),
                note = paste("ini() a REFUSE :", substr(gsub("\\s+", " ", as.character(m2)), 1, 110))))
  list(modele = m2, posees = posees, laissees = laissees,
       note = sprintf("init du moteur sur %d parametre(s)", length(vals)))
}

# ── LES DEUX SEUILS DE L'ARBITRAGE, ICI ET NULLE PART AILLEURS ───────────────────────────────
# ⚠️ ILS ÉTAIENT DÉFINIS DEUX FOIS, et c'est le couloir B qui m'a fait voir la faute en trouvant la
# sienne : trois de ses tests comparaient TROIS LITTÉRAUX (`@test 1.0 <= 50.0 <= 50_000.0`), donc
# ne pouvaient jamais rougir. La mienne est plus discrète et du même genre : `arbitrage_nlmixr2.R`
# posait `RSE_ABSURDE <- 1000` et `TOL_EMBOITEMENT <- 0.5` DANS sa boucle de verdict, et
# `temoin_nlmixr2_emboitement.R` en reposait sa PROPRE copie. Le témoin épinglait donc sa copie, pas
# la règle appliquée : changer le seuil dans l'arbitrage laissait le témoin VERT. Un témoin qui
# construit sa constante teste la règle, pas le transport.
#
# LE CHOIX DE CHAQUE VALEUR, à côté d'elle, parce qu'un seuil sans sa raison dérive :
#   · RSE_ABSURDE = 1000 % sur les effets fixes. Choisi pour NE PAS être une seconde porte de
#     qualité : l'admissibilité du pilier refuse à 30 % sur les effets fixes et 50 % sur l'erreur,
#     donc 1000 % est deux ordres au-dessus et un ajustement SEULEMENT mauvais reste arbitré. Seul
#     l'absurde est écarté — mesuré : 6,57e7 % sur la tobramycine, 1,06e15 % sur theophylline_demo.
#   · la tolérance d'OFV est MIXTE, et elle l'est parce qu'une tolérance absolue ne tient pas sur
#     deux ordres de grandeur. Part ABSOLUE 0,5 (arrondi d'une table à deux décimales, bruit d'un
#     critère d'arrêt) ; part RELATIVE 1e-4 de |OFV| (le bruit croît avec la magnitude) ; le seuil
#     est le MAX des deux. ⚠️ MA PREMIÈRE ÉCRITURE ÉTAIT ABSOLUE SEULE, et je l'ai appliquée à une
#     quantité à 29 200 : un écart de 0,51 — soit 0,0017 % — y « dépassait » 0,5 et aurait compté
#     comme un désaccord. Le couloir B a mesuré la même faute chez lui et validé la règle mixte sur
#     un cas de CHAQUE côté :
#         sa violation  0,76 sur |OFV| ≈    305  → seuil 0,50  → RESTE VISIBLE
#         mon accord    0,51 sur |OFV| ≈ 29 200  → seuil 2,92  → DÉCLARÉ ACCORD
#     Une règle qui ne tranche que dans un sens ne serait pas validée : il faut les deux.
RSE_ABSURDE <- 1000
TOL_OFV_ABS <- 0.5
TOL_OFV_REL <- 1e-4
tolerance_ofv <- function(ofv_reference) {
  r <- suppressWarnings(abs(as.numeric(ofv_reference)[1]))
  if (!is.finite(r)) return(TOL_OFV_ABS)
  max(TOL_OFV_ABS, TOL_OFV_REL * r)
}

# ── L'ÉTENDUE ENTRE GRAINES, ET POURQUOI LA BORNE NE PEUT PAS CONCLURE SANS ELLE ─────────────
# ⚠️ MESURE DU 2026-10-31 QUI RETIRE MON PROPRE VERDICT (job 1714268, 5 graines sur drug_08) :
#     1cmt_iv_mm (réduite)  OFV ∈ [141,65 ; 210,47]   étendue  68,82
#     2cmt_iv_mm (riche)    OFV ∈ [326,81 ; 488,45]   étendue 161,64
# Ma tolérance vaut 0,50 sur ce jeu : elle est **323 fois SOUS** l'étendue de l'atterrissage de
# SAEM. Une garde qui tranche à 0,5 point quand deux tirages de la MÊME structure sur les MÊMES
# données diffèrent de 161 points n'arbitre rien — elle imprime un verdict qu'elle ne peut pas
# soutenir. Et mon critère PRÉ-ENREGISTRÉ (« opposable si l'écart dépasse dix fois l'étendue »)
# refuse la violation de 279,86 points : facteur 1,73, pas 10.
#
# DONC LA BORNE S'ABSTIENT PAR DÉFAUT. Sans étendue MESURÉE pour le jeu, le verdict d'emboîtement
# est `etendue_non_mesuree` — ni « violé » ni « respecté ». C'est un TROISIÈME état, et le
# confondre avec « respecté » serait exactement l'erreur inverse de celle que je viens de faire.
# L'étendue se mesure avec `scripts/pillar_b/sonde_variabilite_graines.R` et se dépose en
# `<racine des inits>/etendues/<stem>.json`, clé `etendue_max`.
FACTEUR_OPPOSABILITE <- 10   # pré-enregistré avant les résultats du job 1714268, et NON retouché
lire_etendue <- function(dossier, csv) {
  if (!nzchar(dossier)) return(NULL)
  f <- file.path(dossier, "etendues", paste0(tools::file_path_sans_ext(basename(csv)), ".json"))
  if (!file.exists(f)) return(NULL)
  j <- try(jsonlite::fromJSON(f, simplifyVector = TRUE), silent = TRUE)
  if (inherits(j, "try-error")) return(NULL)
  e <- suppressWarnings(as.numeric(j$etendue_max)[1])
  if (!is.finite(e)) NULL else e
}

# ── L'EMBOÎTEMENT, ET CE QU'IL AUTORISE À CONCLURE ───────────────────────────────────────────
# Si A emboîte B, alors OFV(A) <= OFV(B) À L'OPTIMUM, par construction. Un OFV de A PIRE que celui
# de B ne dit donc rien sur les structures : il dit que l'ajustement de A n'a pas atteint l'optimum
# que son propre espace contient. Mesuré le 2026-10-31 (job 1714195) : `2cmt_iv_mm` rendait 1394,52
# contre 1181,93 pour `1cmt_iv_mm` qu'il emboîte, et une autre init a donné 686,10 — l'arbitrage
# avait imprimé « nlmixr2 préfère la référence » pour un ajustement non convergé.
#
# DEUX RÈGLES SEULEMENT, celles qui tiennent sur un optimiseur fini :
#   · un compartiment de plus, même absorption et même élimination : Q -> 0 redonne le réduit ;
#   · la latence en plus, même compartiments et même élimination : TLAG -> 0 redonne le réduit.
# ⚠️ CE QU'ON N'AFFIRME PAS : que `mm` emboîte `linear`. Le linéaire est la LIMITE du MM quand
# Km -> inf avec Vmax/Km -> CL, donc sur une frontière À L'INFINI qu'un optimiseur n'atteint pas.
# L'y inclure ferait crier la garde sur des paires où rien ne garantit l'inégalité.
AXES_STRUCTURE <- function(x) {
  # Les TROIS axes, lus explicitement. ⚠️ UNE COMPARAISON DE NOMS NE SUFFIT PAS, et la premiere
  # ecriture de cette fonction en a fait la demonstration : elle comparait un « noyau » obtenu en
  # retirant `_lag` du nom, si bien que `1cmt_lag_Ffix` rendait `_Ffix` et `1cmt_oral_Ffix`
  # `oral_Ffix` -- differents, donc PAS emboites. La garde etait aveugle sur le couple
  # theophylline, qui est le premier cas de l'arbitrage. Et `3cmt_iv_linear` contre `2cmt_iv`
  # echouait de la meme facon (`iv_linear` contre `iv`), donc aveugle aussi sur drug_09 et drug_10,
  # les deux bras pour lesquels les structures a trois compartiments ont ete ajoutees.
  if (is.null(x) || length(x) != 1 || is.na(x)) return(NULL)
  m <- regmatches(x, regexpr("^[0-9]+", x))
  if (!length(m)) return(NULL)
  n <- as.integer(m)
  reste <- sub("^[0-9]+cmt_?", "", x)
  # ⚠️ LA LONGUEUR DE CHAINE SE LIT ET NE SE JETTE PAS. `2cmt_transit_Ffix_n5` ne finit pas par
  # `_Ffix`, donc la ligne ci-dessous le laissait entier et l'axe d'absorption devenait la CHAINE
  # « transit_Ffix_n5 » par le repli `else reste` -- un axe qui ne vaut aucun autre, donc aucune
  # borne d'emboitement reconnue et aucun message qui le dise.
  m_n <- regmatches(reste, regexpr("_n[0-9]+$", reste))
  n_chaine <- if (length(m_n)) as.integer(sub("_n", "", m_n)) else NA_integer_
  reste <- sub("_n[0-9]+$", "", reste)
  reste <- sub("_Ffix$", "", reste)
  elim <- if (grepl("(^|_)mm$", reste)) "mm" else "linear"
  reste <- sub("(^|_)mm$", "", reste)
  reste <- sub("(^|_)linear$", "", reste)
  abso <- if (reste %in% c("", "iv")) "iv"
          else if (reste %in% c("oral", "fo")) "ordre1"
          else if (reste == "lag") "ordre1_lag"
          else if (reste == "transit") "transit"
          else if (reste == "zero") "zero"
          else reste
  # La longueur IMPLICITE d'une chaine sans suffixe est 3 — `m_2cmt_transit` ecrit
  # depot->tr1->tr2->centr, et le defaut du moteur (`pk_engine.jl::N_TRANSIT`) vaut 3 aussi. La
  # nommer vaut mieux qu'un NA : un NA se lit « inconnu » alors que la valeur est ecrite dans le
  # modele, et il faudrait relire le source pour la retrouver.
  if (identical(abso, "transit") && is.na(n_chaine)) n_chaine <- 3L
  list(n = n, absorption = abso, elimination = elim, n_chaine = n_chaine)
}

EMBOITE <- function(riche, reduit) {
  a <- AXES_STRUCTURE(riche); b <- AXES_STRUCTURE(reduit)
  if (is.null(a) || is.null(b)) return(FALSE)
  if (!identical(a$elimination, b$elimination)) return(FALSE)
  # ⚠️ DEUX LONGUEURS DE CHAINE DE TRANSIT NE S'EMBOITENT PAS, et c'est la MEME raison qui fait que
  # `fo` n'est pas emboite par `transit` : n est un ENTIER DE LA SPECIFICATION, pas un parametre
  # qu'un optimiseur peut amener a la limite. Une borne qu'on ne peut pas defendre produit des faux
  # positifs, et celle-ci porterait sur le bras Woillard, ou B retient n = 5 contre n = 4 publie.
  if (!identical(a$n_chaine, b$n_chaine) &&
      (identical(a$absorption, "transit") || identical(b$absorption, "transit"))) return(FALSE)
  # Un compartiment de plus, meme absorption : Q -> 0 redonne le reduit.
  if (a$n > b$n && identical(a$absorption, b$absorption)) return(TRUE)
  # La latence en plus, memes compartiments : TLAG -> 0 redonne le reduit.
  if (a$n == b$n && identical(a$absorption, "ordre1_lag") &&
      identical(b$absorption, "ordre1")) return(TRUE)
  FALSE
}

# ── L'ÉCHELLE DE DV EST DÉCLARÉE, JAMAIS SUPPOSÉE ──────────────────────────────────────────────
# ⚠️ DÉFAUT MESURÉ LE 2026-11-02, ET IL EXPLIQUE À LUI SEUL L'ÉCHEC DE WOILLARD. `prepare()` ne
# remettait JAMAIS DV à l'échelle. Or le modèle calcule `cp <- centr / v` avec les doses en mg et V
# en L, donc en **mg/L** — et le fichier de Woillard porte des DV en **ng/mL** ([GOOD AM : valeurs retirées]).
# Mesuré à nos propres θ : le modèle prédit `cp max = 0,0595` mg/L (= 59,5 ng/mL, ce qui est JUSTE)
# pendant que la vraisemblance le compare à la valeur observée [GOOD AM : valeur retirée]. nlmixr2 devait donc franchir un facteur 1000, ce
# qui le pousse vers V ≈ 0,5 L — et une chaîne de transit à ktr = 4,5/h dans un demi-litre est
# exactement la région raide où `dop853` épuise ses 70 000 pas. Les trois « leviers de solveur »
# que j'ai éprouvés (maxsteps, maxSS, lsoda) étaient tous EN AVAL d'une erreur d'unité à moi.
#
# PORTÉE MESURÉE sur les 19 bras déclarés : QUATRE sont touchés, tous du tacrolimus en ng/mL
# (woillard_2011, woillard_ferx, aadapt_occ_evid4, aadapt_f3). Les quinze autres sont en mg/L et ne
# bougent pas — donc aucun résultat nlmixr2 déjà publié (drug_08/09/10, les deux théophyllines, la
# tobramycine) n'est affecté, et le seul bras touché est celui qui a échoué.
#
# L'UNITÉ SE LIT SUR LA DÉCLARATION QUI EXISTE DÉJÀ. Elle n'est pas un argument de plus à passer sur
# 16 sites d'appel — un argument oublié redeviendrait ce défaut — ni une supposition tirée de
# l'ordre de grandeur des DV : `CAMPAGNE_v16_REFERENCES.json` déclare `dv_units` par bras, et un jeu
# qui n'y est pas déclaré est REFUSÉ. Même règle que le débit d'entrée : déclaré, ou refusé.
# ⚠️ CE FICHIER DEPENDAIT DE SON APPELANT POUR `RACINE` ET `%||%`, qui n'y sont definis NULLE PART :
# `facteur_dv` aurait leve sur tout appelant qui ne les pose pas. Un catalogue qui refuse un jeu
# declare parce que son lecteur a oublie une variable serait pire que le defaut qu'il corrige.
if (!exists("RACINE")) RACINE <- Sys.getenv("PKDT_RACINE",
                                            "/nfs/scratch/berrap03/pk-digital-twin-thesis")
if (!exists("%||%")) `%||%` <- function(a, b) if (is.null(a) || length(a) == 0) b else a

FACTEUR_VERS_MG_PAR_L <- list("mg/L" = 1, "mg/l" = 1, "ug/mL" = 1, "µg/mL" = 1, "mcg/mL" = 1,
                              "ng/mL" = 1e-3, "ng/ml" = 1e-3, "ug/L" = 1e-3, "µg/L" = 1e-3,
                              "g/L" = 1000)
.unites_dv_cache <- NULL

#' `basename(jeu)` -> unité de DV déclarée, lue sur CAMPAGNE_v16_REFERENCES.json.
unites_dv_declarees <- function() {
  if (!is.null(.unites_dv_cache)) return(.unites_dv_cache)
  f <- file.path(RACINE, "docs/pillar_b_measurements/CAMPAGNE_v16_REFERENCES.json")
  out <- list()
  if (file.exists(f)) {
    d <- jsonlite::fromJSON(f, simplifyVector = FALSE)
    for (b in d$bras) {
      u <- b$dv_units %||% b$dv_unit
      j <- b$jeu
      if (!is.null(u) && !is.null(j) && nzchar(u)) out[[basename(j)]] <- u
    }
  }
  .unites_dv_cache <<- out
  out
}

#' Le facteur qui ramène DV en mg/L pour ce jeu, ou un REFUS.
facteur_dv <- function(csv) {
  tab <- unites_dv_declarees()
  u <- tab[[basename(csv)]]
  if (is.null(u))
    stop(sprintf(paste0("REFUS : aucune unite de concentration declaree pour '%s'. Le modele calcule ",
                        "`centr / v` en <unite de dose>/L ; comparer la vraisemblance a des DV d'une ",
                        "AUTRE unite fait franchir un facteur a l'optimiseur, et c'est le defaut qui ",
                        "a fait rendre `OFV Inf` sur Woillard. Declarer `dv_units` pour ce jeu dans ",
                        "docs/pillar_b_measurements/CAMPAGNE_v16_REFERENCES.json (bras portant ce ",
                        "fichier). Jeux declares : %s"),
                 basename(csv), paste(names(tab), collapse = ", ")))
  k <- FACTEUR_VERS_MG_PAR_L[[u]]
  if (is.null(k))
    stop(sprintf(paste0("REFUS : unite de concentration '%s' declaree pour '%s' et inconnue de ce ",
                        "catalogue (connues : %s). Deviner un facteur serait refaire le defaut."),
                 u, basename(csv), paste(names(FACTEUR_VERS_MG_PAR_L), collapse = ", ")))
  list(facteur = k, unite = u)
}

prepare <- function(csv, structure, covariables = character(0)) {
  d <- suppressMessages(read_csv(csv, show_col_types = FALSE))
  names(d) <- toupper(names(d))
  # Les jeux du KB écrivent `.` (convention NONMEM) dans AMT des observations et DV des doses ;
  # read_csv lit alors la colonne en texte et nlmixr2 refuse (« amt needs to be a number »).
  for (c in intersect(c("AMT", "DV", "RATE", "TINF", "II", "SS", "ADDL"), names(d)))
    d[[c]] <- suppressWarnings(as.numeric(d[[c]]))
  d$EVID <- ifelse(is.na(d$EVID), 0, d$EVID)
  # ⚠️ LA MISE A L'ECHELLE ARRIVE ICI, avant le filtre des DV <= 0 et avant tout usage de DV : un
  # facteur applique plus tard laisserait des lignes filtrees sur l'ancienne echelle. Le facteur est
  # strictement positif, donc le filtre `DV <= 0` selectionne les MEMES lignes des deux cotes.
  ech <- facteur_dv(csv)
  if (ech$facteur != 1) d$DV <- d$DV * ech$facteur
  d <- d %>% filter(!(EVID == 0 & (is.na(DV) | DV <= 0)))
  dose <- d$EVID == 1
  # ⚠️ LES COLONNES DU FICHIER SE LISENT ICI, APRÈS LE FILTRE ET AVANT LA RÉÉCRITURE.
  # Deux pièges, et j'ai mis le second dans ma propre correction :
  #   · lire RATE sur `d` APRÈS que le bloc de débit l'a posée à zéro teste la colonne qu'on vient
  #     d'écrire, et la branche TINF devient inatteignable ;
  #   · copier la table AVANT `filter(...)` donne un vecteur plus long que `d`, donc DÉCALÉ. Le
  #     témoin l'a dit en une ligne : « 9 dose(s) sur 60 a debit > 0 » sur un jeu dont les 60 doses
  #     portent RATE = 130. Un débit aligné sur les mauvaises lignes est pire qu'un débit absent.
  cols_fichier <- names(d)
  rate_fichier <- if ("RATE" %in% cols_fichier) {
    r0 <- suppressWarnings(as.numeric(d$RATE)); r0[is.na(r0)] <- 0; r0 } else NULL
  tinf_fichier <- if ("TINF" %in% cols_fichier) suppressWarnings(as.numeric(d$TINF)) else NULL
  d$CMT <- ifelse(dose, CMT_DOSE[[structure]], "cp")
  # ── LE DÉBIT D'ENTRÉE EST UNE DONNÉE DÉCLARÉE, PAS UNE SUPPOSITION DE LA STRUCTURE ──────────
  # ⚠️ DÉFAUT CORRIGÉ LE 2026-10-31 (demande du propriétaire relayée par O). La règle précédente
  # posait le débit à -2 pour `2cmt_zero_Ffix` et à ZÉRO pour toute autre structure, ÉCRASANT ainsi
  # la colonne RATE du fichier. Mesuré sur les dix jeux d'APOD : les dix portent une colonne RATE
  # non nulle sur leurs doses (130 à 3 000), et `APOD_PREPARATION.json` les documente comme des
  # PERFUSIONS (`debit_perfusion`). Ils étaient donc donnés à nlmixr2 en BOLUS, pendant que le
  # moteur Julia lit le débit — l'arbitrage opposait deux structures sur un jeu que NOTRE moteur
  # n'ajuste pas. Un écart mesuré ainsi ne dit rien.
  #
  # L'ordre est : RATE du fichier, sinon TINF converti, sinon rien. `2cmt_zero_Ffix` est la seule
  # exception, et elle est structurelle.
  regime <- "bolus (aucun debit declare)"
  d$RATE <- 0
  if (structure == "2cmt_zero_Ffix") {
    # Durée ESTIMÉE par le modèle (`dur()`) : convention NONMEM `rate = -2`. Un débit déclaré dans
    # les données ne peut pas coexister avec une durée estimée — on le dit plutôt que de choisir.
    d$RATE[dose] <- -2
    regime <- "duree ESTIMEE par dur() (rate = -2)"
    if ("RATE" %in% cols_fichier) regime <- paste(regime, "- un RATE du fichier a ete IGNORE")
  } else if (!is.null(rate_fichier)) {
    d$RATE <- ifelse(dose, rate_fichier, 0)
    regime <- sprintf("RATE du fichier : %d dose(s) sur %d a debit > 0",
                      sum(dose & d$RATE > 0), sum(dose))
  } else if (!is.null(tinf_fichier)) {
    # Durée DÉCLARÉE en colonne : convertie en débit. ⚠️ Cette branche était la SEULE à honorer une
    # perfusion, et elle est INERTE sur le jeu pour lequel elle a été écrite : il existe DEUX
    # copies de tobramycin.csv, et celle que la campagne v16 désigne
    # (`pillars/pillar_B_appjp/data/monolix_bench/tobramycin.csv`) n'a NI TINF NI RATE, alors que
    # `data/monolix_bench/tobramycin.csv` porte bien TINF. Le commentaire d'origine affirmait que
    # la tobramycine était donnée en perfusion « comme au moteur Julia » : sur la copie lue, non.
    perf <- dose & !is.na(tinf_fichier) & tinf_fichier > 0
    d$RATE[perf] <- d$AMT[perf] / tinf_fichier[perf]
    regime <- sprintf("TINF converti en debit : %d dose(s) sur %d", sum(perf), sum(dose))
  }
  # ⚠️ UN DÉBIT SUR UNE DOSE QUI ENTRE DANS `depot` N'EST PAS CE QUE LA STRUCTURE DÉCRIT. Les
  # structures orales du moteur reçoivent un BOLUS dans le dépôt puis absorbent à l'ordre 1 ; un
  # débit y ferait une absorption d'ordre zéro vers le dépôt, un troisième modèle. Mettre le débit
  # à zéro en silence ajusterait un AUTRE jeu, et c'est le défaut qu'on vient de corriger — donc on
  # REFUSE. Mesuré : les quatre jeux oraux d'APOD portent RATE = 0, donc aucun appelant réel ne
  # tombe ici aujourd'hui ; la garde existe pour que le cas ne passe pas inaperçu demain.
  if (CMT_DOSE[[structure]] == "depot" && any(dose & d$RATE > 0))
    stop(sprintf(paste0("REFUS : %d dose(s) a debit > 0 pour la structure orale '%s', qui dose ",
                        "dans depot. Un debit y serait une absorption d'ordre zero, soit une ",
                        "structure que ce catalogue ne porte pas. Ni l'ignorer ni le garder ne ",
                        "serait loyal : nommer la structure IV correspondante."),
                 sum(dose & d$RATE > 0), structure))
  d$DV[dose] <- NA
  # ⚠️ LE RÉGIME DE DOSE DOIT SURVIVRE. Une première version ne gardait que
  # (ID, TIME, DV, AMT, EVID, CMT, RATE) : `SS` et `II` étaient JETÉS, si bien qu'un jeu à l'état
  # d'équilibre — pccp/tacrolimus porte SS=1 avec II=12 et 24 h — était donné à nlmixr2 comme une
  # suite de doses uniques. L'arbitrage comparait alors deux modèles sur des données que ni l'un ni
  # l'autre ne décrivait, et l'écart mesuré ne voulait rien dire.
  garde <- c("ID","TIME","DV","AMT","EVID","CMT","RATE")
  for (c in c("SS","II","ADDL")) if (c %in% names(d)) garde <- c(garde, c)
  # ⚠️ LES COVARIABLES SONT JETÉES PAR DÉFAUT, ET C'EST LE MÊME DÉFAUT QUE `SS`/`II` CI-DESSUS.
  # Demande du propriétaire relayée par O le 2026-11-01 : arbitrer les COVARIABLES à structure
  # fixée. Elles doivent donc survivre à `prepare`, et l'appelant les NOMME — une liste implicite
  # « toutes les colonnes inconnues » rendrait à nlmixr2 des colonnes qu'il interprète (ORIG_ID,
  # MDV réécrit) et le ferait échouer loin d'ici.
  manquantes <- setdiff(toupper(covariables), names(d))
  if (length(manquantes))
    stop(sprintf(paste0("REFUS : covariable(s) absente(s) du fichier apres preparation : %s. ",
                        "Colonnes disponibles : %s. Une covariable absente ne se remplace pas par ",
                        "une valeur par defaut : un zero fabrique est une donnee fabriquee."),
                 paste(manquantes, collapse = ", "), paste(names(d), collapse = ", ")))
  garde <- c(garde, toupper(covariables))
  d <- d[, garde]
  # ⚠️ LES MANQUANTS SE MESURENT, ILS NE SE COMBLENT PAS. Defaut connu des donnees AADAPT : CORT
  # fabrique a 0 et CYP manquant devenu 0. Le compte voyage avec les donnees ; c'est a l'appelant de
  # decider, pas a `prepare` de choisir en silence.
  if (length(covariables)) {
    nm <- vapply(toupper(covariables), function(cc) sum(is.na(d[[cc]])), integer(1))
    attr(d, "covariables_manquants") <- nm
    # Une covariable manquante sur une LIGNE DE DOSE casse l'ajustement sans le dire : on compte
    # les deux populations separement.
    dose <- d$EVID != 0
    attr(d, "covariables_manquants_sur_dose") <-
      vapply(toupper(covariables), function(cc) sum(is.na(d[[cc]][dose])), integer(1))
  }
  for (c in intersect(c("SS","II","ADDL"), names(d))) d[[c]][is.na(d[[c]])] <- 0
  d <- as.data.frame(d)
  # Le régime VOYAGE avec les données : sans cet attribut, « ce bras a été ajusté en
  # bolus » n'est lisible nulle part, et c'est exactement comment le défaut a tenu.
  attr(d, "regime_entree") <- regime
  # L'ECHELLE VOYAGE AVEC LES DONNEES, pour la meme raison que le regime : sans cet attribut,
  # « ce bras a ete ajuste sur des ng/mL contre une prediction en mg/L » n'est lisible nulle part,
  # et c'est exactement comment le defaut a tenu. ⚠️ Et elle deplace la VRAISEMBLANCE : un -2LL sur
  # mg/L differe d'un -2LL sur ng/mL de n * log(1000) par le jacobien, donc deux moteurs ne se
  # comparent qu'a MEME echelle.
  attr(d, "echelle_dv") <- sprintf("DV declaree en %s, ramenee en mg/L par un facteur %g",
                                   ech$unite, ech$facteur)
  attr(d, "facteur_dv") <- ech$facteur
  d
}
