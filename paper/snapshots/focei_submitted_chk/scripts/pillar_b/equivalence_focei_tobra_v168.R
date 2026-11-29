#!/usr/bin/env Rscript
# ÉQUIVALENCE DES MOTEURS, EN FOCEi, SUR LE MODÈLE EXACT DE NOTRE CHAÎNE — théophylline demo + warfarine.
#
# Demande d'O du 2026-11-02 : l'équivalence Monolix / nlmixr2 / notre moteur est devenue un RÉSULTAT
# de l'article. La tobramycine est faite ; il manque ces deux jeux.
#
# LE TÉMOIN PASSE AVANT TOUT — consigne d'O : « un point connu doit être retrouvé ». Ici le point
# connu est NOTRE PROPRE OFV, lu sur le manifeste du tag : 276,2430 pour la théophylline demo
# (Monolix du propriétaire : 275,25) et 653,2934 pour la warfarine. Le −2LL FOCEi évalué À NOS
# PARAMÈTRES doit y atterrir ; sinon ce n'est pas la même vraisemblance qu'on compare, et les
# ajustements qui suivent ne mesurent rien.
#
# TROIS PRÉCAUTIONS QUI ONT CHACUNE COÛTÉ UNE MESURE AUJOURD'HUI :
#  · `est = "posthoc"` est ÉCARTÉ : il rendait 3 110 et 3 832 pour des ajustements autour de 550
#    (job 1715228, tobramycine). L'évaluation se fait en FOCEi à `maxOuterIterations = 0`.
#  · le NIVEAU D'IIV et la FORME DE L'ERREUR sont imposés depuis le manifeste, pas pris au
#    catalogue : la théophylline demo est PROPORTIONNELLE (σ_add = 0 exactement) et porte une IIV
#    sur les QUATRE paramètres, Tlag compris. Un −2LL comparé à un autre niveau d'IIV ou à une autre
#    forme d'erreur ne mesure pas le même modèle.
#  · chaque paramètre posé est RELU sur le modèle construit avant qu'un −2LL soit calculé. Un ω posé
#    et ignoré en silence rendrait le −2LL faux en ayant l'air juste.
#
# ⚠️ CE QUI EST PUBLIÉ : le −2LL AVEC la constante (`-2 * logLik`) ET l'OFV de nlmixr2 (`objDf$OBJF`,
# sans la constante), parce que les deux circulent et qu'un écart de convention se lirait comme un
# écart de moteur.
#
# Usage : Rscript scripts/pillar_b/equivalence_focei_deux_jeux.R
# clinical_use=false · research_poc_only=true
suppressMessages({ library(nlmixr2); library(dplyr); library(readr); library(jsonlite) })
RACINE <- Sys.getenv("PKDT_RACINE", "/nfs/scratch/berrap03/pk-digital-twin-thesis")
source(file.path(RACINE, "scripts/pillar_b/nlmixr2_catalogue.R"))
source(file.path(RACINE, "scripts/pillar_b/nlmixr2_covariables.R"))
source(file.path(RACINE, "scripts/pillar_b/regle_dispersion.R"))
# v1.6.8 : le modele final de la tobramycine ne porte d'IIV que sur CL (masque publie), et
# `ajouter_iiv` ne sait pas RETIRER une eta. Le 2cmt_iv du catalogue est redefini ICI, dans cette
# copie seulement, sans eta.v : meme structure, meme parametrisation, une eta en moins.
MODELES[["2cmt_iv"]] <- function() {
  ini({ tcl <- log(5.0); tv <- log(50); tq <- log(7.0); tvp <- log(120)
        eta.cl ~ 0.1
        add.sd <- 0.1; prop.sd <- 0.1 })
  model({ cl <- exp(tcl + eta.cl); v <- exp(tv); q <- exp(tq); vp <- exp(tvp)
          d/dt(centr) <- -(cl / v) * centr - (q / v) * centr + (q / vp) * peri
          d/dt(peri)  <- (q / v) * centr - (q / vp) * peri
          cp <- centr / v
          cp ~ add(add.sd) + prop(prop.sd) })
}
`%||%` <- function(a, b) if (is.null(a) || length(a) == 0 || all(is.na(a))) b else a
SORTIE <- Sys.getenv("OUT_ROOT", "."); JOB <- Sys.getenv("SLURM_JOB_ID", "local")
TOL_RECEPTION <- 1e-8

CAS <- list(
  list(cle = "monolix_tobramycin", structure = "2cmt_iv", erreur = "combinee", chaine = "CRCL->CL,WT->V1",
       monolix_m2ll = NA_real_, monolix_source = "aucun projet Monolix pour ce modele de decouverte (v1.6.8)"))

trace <- list(clinical_use = FALSE, research_poc_only = TRUE, job = JOB, date = "2026-11-09",
              methode = paste0("FOCEi (nlmixr2 5.0.0). Evaluation a parametres fixes : ",
                               "maxOuterIterations = 0, covMethod = '', calcTables = FALSE. ",
                               "`est = posthoc` ECARTE (rendait 3110 pour ~550)."),
              cas = list())
ecrire <- function() write_json(trace, file.path(SORTIE, sprintf("EQUIVALENCE_FOCEI_%s.json", JOB)),
                               auto_unbox = TRUE, pretty = TRUE, digits = 12, na = "null")
ecrire()

m2ll_de <- function(f) -2 * as.numeric(logLik(f))
ofv_de <- function(f) { v <- try(as.numeric(f$objDf$OBJF)[1], silent = TRUE)
                        if (inherits(v, "try-error")) NA_real_ else v }

for (cas in CAS) {
  cat(sprintf("\n═══════ %s · %s · erreur %s\n", cas$cle, cas$structure, cas$erreur))
  man <- file.path(RACINE, "artifacts/pillar_b_campagne_v168_3e4cffc4", cas$cle,
                   "PIPE_V2_B_MODEL_MANIFEST.json")
  if (!file.exists(man)) { cat("⛔ manifeste absent, cas saute\n"); next }
  mm <- fromJSON(man, simplifyVector = FALSE)
  f <- mm$selected_models$final
  csv <- mm$source_dataset
  notre_ofv <- as.numeric(f$score$ofv); notre_bic <- as.numeric(f$score$bic)
  theta <- list(); omega <- list(); masque <- character(0)
  for (q in f$parameters) { p <- toupper(q$parameter)
    theta[[p]] <- as.numeric(q$theta)
    if (isTRUE(q$iiv) && is.finite(as.numeric(q$omega %||% NA))) {
      omega[[p]] <- as.numeric(q$omega); masque <- c(masque, p) } }
  betas <- list(); for (e in (f$covariate_effects %||% list()))
    betas[[sprintf("b_%s_%s", tolower(e$raw_covariate), tolower(e$target_parameter))]] <-
      as.numeric(e$beta)
  sig <- f$residual_error
  cat(sprintf("    notre moteur : OFV %.4f · BIC %.4f · masque d'IIV declare %s · erreur %s\n",
              notre_ofv, notre_bic, paste(masque, collapse = "+"), sig$form))

  EFFETS <- effets_depuis_chaine(cas$chaine)
  covs <- unique(vapply(EFFETS, function(e) toupper(e$covariable), character(1)))
  d0 <- prepare(csv, cas$structure, covariables = covs)
  d <- if (length(covs)) ajouter_z(d0, covs)$donnees else d0
  cat(sprintf("    %s · %d ligne(s), %d sujet(s)\n", attr(d0, "echelle_dv"),
              nrow(d), length(unique(d$ID))))
  fn <- MODELES[[cas$structure]]
  if (length(EFFETS)) fn <- injecter_covariables(fn, EFFETS)
  fn <- ajouter_iiv(fn, masque)
  fn <- imposer_erreur(fn, cas$erreur)
  cat(sprintf("    modele construit : IIV %s · erreur %s\n", niveau_iiv_lu(fn), forme_erreur_lue(fn)))

  # Nos parametres, sur l'echelle de l'ini
  init_t <- list()
  for (nm in names(theta)) { v <- VARIABLE_DU_PARAMETRE[[nm]]
    if (!is.null(v)) init_t[[if (identical(v, "tlag")) "tlag" else paste0("t", v)]] <- log(theta[[nm]]) }
  for (nm in names(betas)) init_t[[nm]] <- betas[[nm]]
  for (nm in names(omega)) { v <- VARIABLE_DU_PARAMETRE[[nm]]
    if (!is.null(v)) init_t[[paste0("eta.", v)]] <- omega[[nm]] }
  if (identical(cas$erreur, "combinee")) {
    init_t[["prop.sd"]] <- sig$sigma_prop; init_t[["add.sd"]] <- sig$sigma_add
  } else if (identical(cas$erreur, "proportionnelle")) init_t[["prop.sd"]] <- sig$sigma_prop
  m <- try(do.call(nlmixr2est::ini, c(list(fn()), init_t)), silent = TRUE)
  if (inherits(m, "try-error")) {
    cat(sprintf("⛔ ini() a rejete nos parametres : %s\n",
                substr(gsub("\\s+", " ", as.character(m)), 1, 160)))
    trace$cas[[cas$cle]] <- list(verdict = "ini() a rejete nos parametres"); ecrire(); next }

  # RECEPTION : chaque parametre pose doit se relire
  u <- nlmixr2est::nlmixr2(m)
  th_lu <- tryCatch(u$theta, error = function(e) NULL)
  om_lu <- tryCatch(diag(as.matrix(u$omega)), error = function(e) NULL)
  manques <- character(0)
  for (nm in names(init_t)) {
    att <- init_t[[nm]]
    obt <- if (startsWith(nm, "eta.")) (om_lu %||% numeric(0))[nm] else (th_lu %||% numeric(0))[nm]
    if (!(length(obt) == 1 && is.finite(obt) && abs(obt - att) <= TOL_RECEPTION * max(1, abs(att))))
      manques <- c(manques, sprintf("%s (pose %.8g, relu %s)", nm, att,
                                    if (length(obt) == 1) sprintf("%.8g", obt) else "ABSENT"))
  }
  cat(sprintf("    reception : %d pose(s), %d non relu(s)\n", length(init_t), length(manques)))
  if (length(manques)) {
    cat(sprintf("⛔ %s\n", paste(manques, collapse = " | ")))
    trace$cas[[cas$cle]] <- list(verdict = "des parametres n'ont pas ete recus",
                                 parametres_non_recus = manques); ecrire(); next }

  CTRL_EVAL <- foceiControl(maxOuterIterations = 0L, covMethod = "", calcTables = FALSE, print = 0L)
  CTRL_FIT <- foceiControl(print = 0L)
  res <- list(csv = basename(csv), structure = cas$structure, erreur = cas$erreur,
              masque_iiv = masque, niveau_iiv_construit = niveau_iiv_lu(fn),
              lignes = nrow(d), sujets = length(unique(d$ID)),
              echelle_dv = attr(d0, "echelle_dv"),
              notre_ofv = notre_ofv, notre_bic = notre_bic,
              monolix_m2ll = cas$monolix_m2ll, monolix_source = cas$monolix_source,
              parametres_poses = length(init_t))

  # ── LE TÉMOIN ──
  t0 <- Sys.time()
  ev <- try(suppressWarnings(suppressMessages(nlmixr2(m, d, est = "focei", control = CTRL_EVAL))),
            silent = TRUE)
  dt <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  if (inherits(ev, "try-error")) {
    cat(sprintf("⛔ TÉMOIN : FOCEi a leve a nos parametres (%.1f s) : %s\n", dt,
                substr(gsub("\\s+", " ", as.character(ev)), 1, 140)))
    res$temoin <- list(ok = FALSE, secondes = dt)
    trace$cas[[cas$cle]] <- res; ecrire(); next }
  res$temoin <- list(ok = TRUE, secondes = dt, m2ll_a_nos_parametres = m2ll_de(ev),
                     ofv_nlmixr2_sans_constante = ofv_de(ev),
                     ecart_sur_notre_ofv = m2ll_de(ev) - notre_ofv)
  cat(sprintf("── TÉMOIN ── %.1f s · -2LL FOCEi a NOS parametres %.4f · NOTRE OFV %.4f · ecart %+.4f\n",
              dt, m2ll_de(ev), notre_ofv, m2ll_de(ev) - notre_ofv))
  trace$cas[[cas$cle]] <- res; ecrire()

  # ── LES DEUX DÉPARTS ──
  for (dep in list(list(nom = "nos_estimations", mod = m),
                   list(nom = "neutre", mod = fn()))) {
    t0 <- Sys.time()
    fit <- try(suppressWarnings(suppressMessages(nlmixr2(dep$mod, d, est = "focei",
                                                         control = CTRL_FIT))), silent = TRUE)
    dtf <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
    if (inherits(fit, "try-error")) {
      cat(sprintf("    depart %-16s ⛔ %.1f min · %s\n", dep$nom, dtf,
                  substr(gsub("\\s+", " ", as.character(fit)), 1, 90)))
      res$departs[[dep$nom]] <- list(ok = FALSE, minutes = dtf)
    } else {
      rse <- try(suppressWarnings(max(as.numeric(fit$parFixedDf$`%RSE`), na.rm = TRUE)),
                 silent = TRUE)
      res$departs[[dep$nom]] <- list(ok = TRUE, minutes = dtf, m2ll = m2ll_de(fit),
        ofv_nlmixr2_sans_constante = ofv_de(fit),
        bic = try(as.numeric(fit$objDf$BIC)[1], silent = TRUE),
        rse_max_pct = if (inherits(rse, "try-error")) NA_real_ else rse,
        theta = as.list(fit$theta))
      cat(sprintf("    depart %-16s %.1f min · -2LL %.4f · RSE max %s\n", dep$nom, dtf,
                  m2ll_de(fit), if (is.finite(res$departs[[dep$nom]]$rse_max_pct))
                    sprintf("%.3g %%", res$departs[[dep$nom]]$rse_max_pct) else "illisible"))
    }
    trace$cas[[cas$cle]] <- res; ecrire()
  }
  # La dispersion du minimum entre les deux departs, par la regle d'O
  ok_m2ll <- unlist(lapply(res$departs, function(x) if (isTRUE(x$ok)) x$m2ll else NULL))
  dsp <- dispersion_du_minimum(ok_m2ll)
  res$dispersion_du_minimum <- dsp
  cat(sprintf("    dispersion du minimum entre departs : %s\n",
              if (is.finite(dsp$valeur)) sprintf("%.4f sur %d atterrissage(s)", dsp$valeur, dsp$n)
              else sprintf("ABSENTE (%s)", dsp$absente_car)))
  trace$cas[[cas$cle]] <- res; ecrire()
}
cat("\n✅ termine\n"); ecrire(); quit(status = 0)
