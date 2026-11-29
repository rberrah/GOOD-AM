# LES COVARIABLES POUR L'ARBITRAGE nlmixr2 — LA MÊME TRANSFORMATION QUE NOTRE MOTEUR, PAS UNE AUTRE
#
# Demande du propriétaire relayée par O le 2026-11-01 : pour chaque bras du gel où B diffère de la
# référence, nlmixr2 doit dire si le choix de B est le bon, sur la structure ET sur les covariables.
#
# ⚠️ POURQUOI LE z EST CALCULÉ ICI ET NON LAISSÉ À nlmixr2. Si je donnais la colonne BRUTE à nlmixr2
# et écrivais `(WT/70)^beta` dans le modèle, trois choses différeraient de notre moteur sans que le
# BIC le dise : le POINT DE CENTRAGE (nous prenons la médiane de NOS données, pas 70), la RÈGLE
# D'IMPUTATION des manquants, et la FORME choisie pour une colonne donnée. Un β ne serait alors
# comparable à celui de B par aucun bout. En calculant z moi-même d'après la règle de notre moteur,
# le terme du modèle devient `+ beta * Z` pour TOUTES les formes, et un β se compare directement.
#
# LA RÈGLE EST PORTÉE DE `base_utils.jl::transform_covariate_full`, LUE DANS LE SOURCE le
# 2026-11-01 (et non prise sur parole — la description d'un pair peut contredire son code) :
#   colonne entièrement vide        -> « aucune_donnee », la covariable est SORTIE des candidates
#   valeurs dans {0,1}, <= 2 modal. -> `binary`,    z = v,              manquant -> MODE
#   toutes > 0 et médiane > 0       -> `log_ratio`,  z = log(v/médiane), manquant -> 0 (= la médiane)
#   sinon                           -> `zscore`,     z = (v-méd)/écart,  manquant -> 0 (= la médiane)
# et `SEUIL_IMPUTATION = 0.05` : au-delà de 5 % de sujets imputés la covariable est REFUSÉE plutôt
# qu'imputée — décision du propriétaire du 2026-10-31, « une colonne dont un sujet sur vingt est
# inventé ne porte plus une mesure ».
#
# ⚠️ L'UNITÉ DE L'IMPUTATION EST LE SUJET, PAS LA LIGNE. Notre moteur lit la PREMIÈRE ligne de
# chaque sujet (`first_subject_covariates`), donc une covariable constante par sujet. Compter les
# manquants sur les LIGNES donnerait un dénominateur de 2 162 là où le moteur en voit 186, et la
# part imputée en serait divisée par dix : le seuil de 5 % ne porterait plus la même chose.
# clinical_use=false · research_poc_only=true

SEUIL_IMPUTATION <- 0.05

mode_fini <- function(v) {
  f <- v[is.finite(v)]
  if (!length(f)) return(NA_real_)
  t <- table(f)
  as.numeric(names(t)[which.max(t)])
}

#' La transformation d'UNE covariable, règle de `transform_covariate_full` portée telle quelle.
transformer_covariable <- function(vals) {
  fini <- vals[is.finite(vals)]
  n_manquants <- length(vals) - length(fini)
  n_total <- length(vals)
  if (!length(fini))
    return(list(z = rep(0, n_total), forme = "aucune_donnee", centre = NA_real_, echelle = 1,
                imputation = list(n = n_manquants, n_total = n_total, valeur = NA_real_,
                                  regle = "aucune_donnee")))
  u <- sort(unique(fini))
  if (length(u) <= 2 && all(u %in% c(0, 1))) {
    md <- mode_fini(fini)
    return(list(z = ifelse(is.finite(vals), vals, md), forme = "binary", centre = 0, echelle = 1,
                imputation = list(n = n_manquants, n_total = n_total, valeur = md, regle = "mode")))
  }
  med <- median(fini)
  if (med > 0 && all(fini > 0))
    return(list(z = ifelse(is.finite(vals) & vals > 0, log(vals / med), 0),
                forme = "log_ratio", centre = med, echelle = 1,
                imputation = list(n = n_manquants, n_total = n_total, valeur = med,
                                  regle = "mediane")))
  sc <- stats::sd(fini); if (!is.finite(sc) || sc <= 0) sc <- 1
  list(z = ifelse(is.finite(vals), (vals - med) / sc, 0), forme = "zscore", centre = med,
       echelle = sc, imputation = list(n = n_manquants, n_total = n_total, valeur = med,
                                       regle = "mediane"))
}

part_imputee <- function(imp) if (imp$n_total > 0) imp$n / imp$n_total else 0
imputation_excessive <- function(imp) part_imputee(imp) > SEUIL_IMPUTATION

#' Ajoute une colonne `Z_<COV>` par covariable, constante par sujet, et REFUSE au-delà du seuil.
#'
#' Rend `list(donnees, formes, imputations)`. La valeur par sujet est celle de sa PREMIÈRE ligne,
#' comme notre moteur.
ajouter_z <- function(d, covariables) {
  covariables <- toupper(covariables)
  manquantes <- setdiff(covariables, names(d))
  if (length(manquantes))
    stop(sprintf("REFUS : colonne(s) de covariable absente(s) : %s", paste(manquantes, collapse = ", ")))
  ids <- unique(d$ID)
  premiere <- match(ids, d$ID)
  formes <- list(); imps <- list(); centres <- list(); echelles <- list()
  for (cv in covariables) {
    par_sujet <- suppressWarnings(as.numeric(d[[cv]][premiere]))
    tr <- transformer_covariable(par_sujet)
    if (tr$forme == "aucune_donnee")
      stop(sprintf("REFUS : la covariable %s est entierement vide sur les %d sujets.", cv, length(ids)))
    if (imputation_excessive(tr$imputation))
      stop(sprintf(paste0("REFUS : %s imputee sur %d sujet(s) de %d (%.1f %%), au-dela du seuil de ",
                          "%.0f %% pose par le proprietaire. Une colonne dont un sujet sur vingt est ",
                          "invente ne porte plus une mesure."),
                   cv, tr$imputation$n, tr$imputation$n_total,
                   100 * part_imputee(tr$imputation), 100 * SEUIL_IMPUTATION))
    # Le z du sujet est recopie sur TOUTES ses lignes : nlmixr2 lit la colonne ligne a ligne.
    z_par_id <- setNames(tr$z, as.character(ids))
    d[[paste0("Z_", cv)]] <- as.numeric(z_par_id[as.character(d$ID)])
    formes[[cv]] <- tr$forme
    imps[[cv]] <- tr$imputation
    centres[[cv]] <- tr$centre
    echelles[[cv]] <- tr$echelle
  }
  # ⚠️ LE CENTRE VOYAGE AVEC LA SORTIE, ET C'EST LUI QUI REND UN β COMPARABLE. Sans le point de
  # centrage publié, « beta = 0,91 » ne se compare à rien : c'est l'exposant d'un rapport à UNE
  # référence, et deux références donnent deux β pour le même phénomène. Ce sont ces cinq nombres
  # (CRCL 65, WT 66,8, AGE 53,68104038, HB 11,2, HT 33,85) qui ont servi de contrôle exact contre
  # les manifestes de notre moteur.
  list(donnees = d, formes = formes, imputations = imps, centres = centres, echelles = echelles)
}

# ── L'INJECTION DANS LE MODÈLE ───────────────────────────────────────────────────────────────
# Le nom de la variable du modèle pour un paramètre du manifeste. V1 et V sont la MÊME variable
# (`v`) dans ce catalogue : le volume central. Le nommer ici plutôt que de le deviner évite
# qu'un effet sur V1 aille silencieusement sur `vp`.
VARIABLE_DU_PARAMETRE <- list(CL = "cl", V = "v", V1 = "v", V2 = "vp", Q = "q", KTR = "ktr",
                              KA = "ka", VMAX = "vmax", KM = "km", TLAG = "tlag", DUR = "dur")

#' Injecte `+ beta * Z_<COV>` dans la ligne du modèle qui définit le paramètre visé.
#'
#' ⚠️ LA SOURCE DU MODÈLE EST SA PROPRE DOCUMENTATION. On ne recopie pas les 14 modèles du
#' catalogue dans une version « à covariables » : on lit le source de la fonction et on réécrit la
#' ligne visée. Une copie dériverait du catalogue le jour où une structure change, et personne ne
#' le verrait — c'est exactement le défaut de `concentration_units`, passé par un producteur sur
#' deux. Un paramètre dont la ligne n'est pas trouvee fait ECHOUER l'injection, jamais un modele
#' sans l'effet demande : un effet silencieusement absent se lirait comme un effet nul.
injecter_covariables <- function(fn, effets) {
  src <- deparse(fn)
  betas <- character(0)
  for (e in effets) {
    par <- toupper(e$parametre)
    var <- VARIABLE_DU_PARAMETRE[[par]]
    if (is.null(var))
      stop(sprintf("REFUS : parametre '%s' inconnu du catalogue (connus : %s)",
                   par, paste(names(VARIABLE_DU_PARAMETRE), collapse = ", ")))
    nom_b <- paste0("b_", tolower(e$covariable), "_", tolower(par))
    terme <- sprintf(" + %s * Z_%s", nom_b, toupper(e$covariable))
    # La ligne cherchée : `<var> <- exp( ... )`, éventuellement au milieu d'une ligne à `;`.
    motif <- sprintf("(\\b%s\\s*<-\\s*exp\\()([^)]*)(\\))", var)
    touchees <- grepl(motif, src)
    if (sum(touchees) != 1)
      stop(sprintf(paste0("REFUS : la ligne definissant '%s' apparait %d fois dans le source du ",
                          "modele, il en faut EXACTEMENT une. Injection non faite."),
                   var, sum(touchees)))
    src[touchees] <- sub(motif, paste0("\\1\\2", terme, "\\3"), src[touchees])
    betas <- c(betas, nom_b)
  }
  # Les `ini` des betas, posés à 0 : un effet part de « aucun effet », jamais de la valeur de B.
  i_ini <- grep("ini\\(\\{", src)
  if (length(i_ini) != 1)
    stop("REFUS : le bloc ini({ n'est pas unique dans le source du modele.")
  src[i_ini] <- sub("ini\\(\\{", paste0("ini({ ", paste(sprintf("%s <- 0", betas), collapse = "; "),
                                        "; "), src[i_ini])
  eval(parse(text = paste(src, collapse = "\n")))
}

#' Les effets au format de ce fichier, depuis une chaîne « COV->PAR,COV->PAR ».
effets_depuis_chaine <- function(x) {
  if (!nzchar(x)) return(list())
  lapply(strsplit(trimws(strsplit(x, ",")[[1]]), "->"), function(p) {
    if (length(p) != 2) stop(sprintf("REFUS : effet mal forme '%s', attendu COV->PARAM", paste(p, collapse = "->")))
    list(covariable = trimws(p[1]), parametre = trimws(p[2]))
  })
}

# ── IMPOSER LE MASQUE D'IIV PUBLIÉ ─────────────────────────────────────────────────────────────
# Demande d'O du 2026-11-02, et elle corrige un verdict que j'avais rendu avec assurance. Mesuré
# dans `docs/pillar_b_measurements/CAMPAGNE_v16_REFERENCES.json` (bloc `bras`, clé
# `reference.iiv.masque_dans_notre_parametrisation`) : repl_apod_drug_08 publie ["V","VMAX","KM"],
# alors que `m_1cmt_iv_mm` et `m_2cmt_iv_mm` ne portent que `eta.vmax` et `eta.v` — `km` y est un
# effet fixe. Mon « nlmixr2 manque l'optimum sur drug_08 » (l'emboîtant 2cmt finit 222,20 points
# d'OFV AU-DESSUS) a donc été mesuré SANS η_Km des deux côtés : ce n'est pas le modèle générateur.
#
# ⚠️ ET LA DEMANDE EST PLUS ÉTROITE QU'ELLE N'EN A L'AIR. O nomme drug_02 et drug_08 ; mesuré sur
# le constructeur de cas, drug_02 N'EST PAS un cas d'arbitrage — sa structure retenue ÉGALE la
# référence, donc il fait partie des 13 bras écartés. Il n'y a qu'un cas à refaire. Et si drug_02
# en devenait un, son masque publié est ["V1","V2","Q","VMAX","KM"] : il lui manquerait TROIS η
# (KM, Q, V2) et non une — O n'en nomme qu'une.
#
# ⚠️ CETTE FONCTION AJOUTE, ELLE NE RETIRE PAS, ET SON NOM LE DIT. Trois des masques publiés sont
# plus COURTS que l'ensemble des paramètres (tobramycine 2/4, drug_06 4/6, drug_07 4/5) : y
# « imposer le masque » demanderait de RETIRER des η, ce que cette fonction ne fait pas. Elle REFUSE
# alors bruyamment plutôt que de rendre un modèle dont le niveau n'est pas celui qu'on annonce —
# un niveau d'IIV faussement étiqueté est exactement ce qui a rendu l'arbitrage de drug_08 faux.
ajouter_iiv <- function(fn, masque) {
  if (!length(masque)) return(fn)
  src <- deparse(fn)
  i_ini <- grep("ini\\(\\{", src)
  if (length(i_ini) != 1)
    stop("REFUS : le bloc ini({ n'est pas unique dans le source du modele.")
  # Les η DÉJÀ portées par le modèle, lues sur le source — jamais sur `NIVEAU_IIV`, qui est une
  # DÉCLARATION et peut avoir dérivé. Une étiquette se lit sur la pièce.
  deja <- unique(sub("^eta\\.", "", regmatches(paste(src, collapse = " "),
                     gregexpr("eta\\.[A-Za-z0-9_.]+", paste(src, collapse = " ")))[[1]]))
  vars_masque <- character(0)
  for (par in toupper(masque)) {
    v <- VARIABLE_DU_PARAMETRE[[par]]
    if (is.null(v))
      stop(sprintf("REFUS : parametre '%s' inconnu du catalogue (connus : %s)",
                   par, paste(names(VARIABLE_DU_PARAMETRE), collapse = ", ")))
    vars_masque <- c(vars_masque, v)
  }
  hors <- setdiff(deja, vars_masque)
  if (length(hors))
    stop(sprintf(paste0("REFUS : le modele porte une IIV sur %s, absent(e) du masque publie (%s). ",
                        "RETIRER une eta n'est pas implemente, et rendre le modele tel quel ",
                        "publierait un niveau d'IIV qui n'est pas celui qu'on annonce."),
                 paste(hors, collapse = ", "), paste(toupper(masque), collapse = "+")))
  ajoutees <- character(0)
  for (v in setdiff(vars_masque, deja)) {
    # ⚠️ LA RECHERCHE VISE LA CONVENTION DU CATALOGUE, PAS UNE FORME D'AFFECTATION. Mesure du
    # 2026-11-02 : `m_1cmt_lag` ecrit `lag(depot) <- exp(tlag)` — le parametre est l'ARGUMENT de
    # l'exponentielle, pas l'assigne. Un motif `tlag <- exp(` n'y trouvait RIEN et la fonction
    # refusait (correctement, mais sans couvrir le cas). Ce que TOUS les modeles du catalogue
    # partagent est `exp(t<nom>` : c'est la que l'effet aleatoire s'ajoute.
    # La frontiere `\b` apres le nom est indispensable : sans elle `exp(tv` matcherait aussi
    # `exp(tvp)`, et l'eta de V1 irait dans V2.
    # ⚠️ L'ORTHOGRAPHE DE L'EFFET FIXE SE MESURE, ELLE NE SE DEDUIT PAS DU NOM DU PARAMETRE.
    # Mesure du 2026-11-02 : la convention est `t<nom>` partout — `exp(tka)`, `exp(tcl)` — SAUF
    # pour le temps de latence, dont l'effet fixe s'appelle `tlag` et NON `ttlag` : le parametre
    # porte deja son `t`. Construire `t` + `tlag` cherchait `exp(ttlag`, absent, et la fonction
    # refusait. Imposer un NOM ne pince pas l'orthographe qu'il encode : on essaie les deux
    # candidats et on exige qu'EXACTEMENT un soit present, sinon on refuse en les nommant.
    candidats <- unique(c(paste0("t", v), v))
    motifs <- vapply(candidats, function(th) sprintf("(exp\\(\\s*%s\\b)([^)]*)(\\))", th),
                     character(1))
    comptes <- vapply(motifs, function(mo) sum(grepl(mo, src)), integer(1))
    if (sum(comptes == 1) != 1)
      stop(sprintf(paste0("REFUS : pour '%s', les candidats d'effet fixe %s apparaissent ",
                          "respectivement %s fois dans `exp(...)` ; il en faut EXACTEMENT un a une ",
                          "occurrence. Masque d'IIV non impose."),
                   v, paste(candidats, collapse = " / "), paste(comptes, collapse = " / ")))
    motif <- motifs[which(comptes == 1)]
    touchees <- grepl(motif, src)
    src[touchees] <- sub(motif, sprintf("\\1\\2 + eta.%s\\3", v), src[touchees])
    ajoutees <- c(ajoutees, v)
  }
  if (!length(ajoutees)) return(fn)
  # ω² = 0,1 comme toutes les η du catalogue : une η ajoutee part du MEME a priori que ses voisines,
  # sinon le niveau d'IIV differe par une valeur de depart et non par sa structure.
  src[i_ini] <- sub("ini\\(\\{",
                    paste0("ini({ ", paste(sprintf("eta.%s ~ 0.1", ajoutees), collapse = "; "),
                           "; "), src[i_ini])
  g <- eval(parse(text = paste(src, collapse = "\n")))
  # ⚠️ VERIFIER SUR UNE PIECE QUE L'AJOUT EST ARRIVE. Une reecriture de source qui ne reecrit rien
  # rend la fonction d'origine et publierait un resultat sous l'etiquette du correctif.
  s2 <- paste(deparse(g), collapse = " ")
  manquantes <- ajoutees[!vapply(ajoutees, function(v)
    grepl(sprintf("eta\\.%s\\s*~", v), s2) &&
    # Les DEUX orthographes de l'effet fixe sont acceptees ici, pour la meme raison qu'au-dessus.
    any(vapply(unique(c(paste0("t", v), v)),
               function(th) grepl(sprintf("exp\\(\\s*%s\\b[^)]*eta\\.%s", th, v), s2),
               logical(1))), logical(1))]
  if (length(manquantes))
    stop(sprintf(paste0("REFUS : eta.%s demandee(s) mais ABSENTE(S) du modele reecrit. ",
                        "L'imposition du masque serait un no-op qui publie un resultat."),
                 paste(manquantes, collapse = ", eta.")))
  g
}

#' Le masque effectivement porté par un modèle, lu sur son SOURCE.
niveau_iiv_lu <- function(fn) {
  s <- paste(deparse(fn), collapse = " ")
  v <- unique(sub("^eta\\.", "", regmatches(s, gregexpr("eta\\.[A-Za-z0-9_.]+", s))[[1]]))
  if (!length(v)) "aucune" else paste(sort(v), collapse = "+")
}

# ── IMPOSER LA FORME DE L'ERREUR RÉSIDUELLE ────────────────────────────────────────────────────
# Demande d'O du 2026-11-02 (équivalence Monolix / nlmixr2 / notre moteur) : la théophylline demo
# est spécifiée avec une erreur PROPORTIONNELLE et la warfarine avec une erreur COMBINÉE. Tous les
# modèles du catalogue portent `add(add.sd) + prop(prop.sd)`.
#
# ⚠️ FIXER `add.sd` À UNE VALEUR QUASI NULLE NE SERAIT PAS LE MÊME MODÈLE : le paramètre resterait
# COMPTÉ, donc le BIC différerait, et un σ_add libre qui s'effondre vaut quand même des points de
# BIC par le CHEMIN d'optimisation (mesuré en octobre : 435 points sur un σ_add à 4,9e-05). La forme
# se change donc dans le SOURCE, et le paramètre inutile sort de l'`ini`.
FORMES_ERREUR <- c("combinee", "proportionnelle", "additive")

imposer_erreur <- function(fn, forme) {
  if (!forme %in% FORMES_ERREUR)
    stop(sprintf("REFUS : forme d'erreur '%s' inconnue (connues : %s)",
                 forme, paste(FORMES_ERREUR, collapse = ", ")))
  if (identical(forme, "combinee")) return(fn)
  src <- deparse(fn)
  i <- grep("~\\s*add\\(add\\.sd\\)\\s*\\+\\s*prop\\(prop\\.sd\\)", src)
  if (length(i) != 1)
    stop(sprintf(paste0("REFUS : la ligne d'erreur `~ add(add.sd) + prop(prop.sd)` apparait %d fois ",
                        "dans le source, il en faut EXACTEMENT une."), length(i)))
  garde <- if (identical(forme, "proportionnelle")) "prop(prop.sd)" else "add(add.sd)"
  retire <- if (identical(forme, "proportionnelle")) "add.sd" else "prop.sd"
  src[i] <- sub("add\\(add\\.sd\\)\\s*\\+\\s*prop\\(prop\\.sd\\)", garde, src[i])
  # Le parametre devenu inutile sort de l'ini, sinon nlmixr2 refuse (« parametres declares et non
  # employes » — 9 erreurs de syntaxe sur un job du 02/11) ET il serait COMPTE dans le BIC.
  j <- grep(sprintf("%s\\s*<-", retire), src)
  if (length(j) != 1)
    stop(sprintf("REFUS : `%s <-` apparait %d fois dans l'ini, il en faut EXACTEMENT une.",
                 retire, length(j)))
  src[j] <- gsub(sprintf("\\s*%s\\s*<-\\s*[0-9.eE+-]+\\s*;?", retire), " ", src[j])
  g <- eval(parse(text = paste(src, collapse = "\n")))
  # VERIFIER SUR LA PIECE : la forme a change ET le parametre a disparu.
  s2 <- paste(deparse(g), collapse = " ")
  if (!grepl(sprintf("~\\s*%s", gsub("([()])", "\\\\\\1", garde)), s2))
    stop(sprintf("REFUS : la forme d'erreur demandee ('%s') n'est pas dans le modele reecrit.", forme))
  if (grepl(sprintf("\\b%s\\b", gsub("\\.", "\\\\.", retire)), s2))
    stop(sprintf(paste0("REFUS : `%s` est encore present dans le modele reecrit : il serait COMPTE ",
                        "dans le BIC alors que la forme ne l'emploie pas."), retire))
  g
}

#' La forme d'erreur portée par un modèle, lue sur son SOURCE.
forme_erreur_lue <- function(fn) {
  s <- paste(deparse(fn), collapse = " ")
  a <- grepl("add\\(add\\.sd\\)", s); p <- grepl("prop\\(prop\\.sd\\)", s)
  if (a && p) "combinee" else if (p) "proportionnelle" else if (a) "additive" else "inconnue"
}
