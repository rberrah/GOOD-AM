# ─────────────────────────────────────────────────────────────────────────────
# stages_v2.jl — Étapes du pipeline sur le moteur CONFIGURABLE (pk_engine.jl)
#
#   S0  découverte du modèle structural (1cmt → 2cmt) par BIC
#   M2a covariables BLIND atomiques (β·cov)
#   M2b modules AppPU-Q atomiques (fixe + estimé)
#   M3a formes EXACTES (allométrie/FFM/BMI) — la FORME vient de A, β estimé par B,
#       et l'effet est INTÉGRÉ au pool de sélection finale
#   M_FINAL sélection forward (gain de BIC équitable + garde-fou RSE), F borné
#
# Suppose stage6_v019.jl, pk_engine.jl, appu_bridge_v021.jl, evaluation.jl,
# stages.jl (pour candidate_covariate_columns, _dir_consistency, compute_exact_offset)
# déjà inclus.
# ─────────────────────────────────────────────────────────────────────────────

# ── S0 : découverte du modèle structural ─────────────────────────────────────

# Decision-gate thresholds (BIC is NOT the sole criterion). A structural candidate must
# also be identifiable (max parameter RSE bounded) and describe the data (IWRES coverage
# and VPC 90% PI coverage near nominal). Among candidates passing the gate, the lowest
# BIC wins; if none pass (e.g. very sparse data), fall back to lowest BIC and flag it.
const STRUCT_RSE_MAX_PCT = 60.0      # reject poorly-identified structures
const STRUCT_IWRES_MIN = 0.85        # >=85% of |IWRES|<2
const STRUCT_VPC_LOW = 0.80          # OBSOLÈTE — plancher unilatéral, cf. _struct_gate_verdict
# Bande de couverture ACCEPTABLE de l'IP simulé (`level` de `vpc_coverage_g` = 0.90).
# Théorie : un IP à 90 % couvre 90 %, et Woillard 2011 rapporte 10,8 % de points hors IP,
# IC95 % [9,49 ; 12,3] — soit une bande théorique de ±1,4 pt autour de 0,90.
#
# ⚠️ On N'UTILISE PAS cette bande théorique, et c'est délibéré. Notre `vpc_coverage_g` est
# **non binnée en temps, non corrigée en prédiction, non stratifiée** : c'est une couverture
# par observation, nettement plus bruitée et biaisée VERS LE BAS que la VPC des logiciels de
# référence. Fait mesuré : sur le jeu 2-cmt simulé, la VRAIE structure — gagnante de 725 points
# de BIC, RSE cœur 7,0 %, IWRES 0,982 — a obtenu une couverture de **0,784**. Un plancher fixé
# au-dessus de cette valeur rejette donc la vérité par construction. La borne basse est calée
# SOUS ce fait empirique (0,75), pas sur la théorie.
# La borne haute (0,97) attrape le défaut opposé, que l'ancien plancher unilatéral ignorait :
# la métrique **sature vers 1 quand ω est gonflé** (les 4 candidats théophylline obtiennent un
# 0,976 identique). Une sur-couverture n'est pas un bon modèle, c'est une IIV qui a avalé la
# misspécification structurelle.
# À resserrer vers la bande théorique le jour où la VPC sera binnée et corrigée en prédiction :
# un gate ne doit jamais être plus serré que la précision de la mesure qu'il interroge.
const VPC_NOMINAL = 0.90
const VPC_COVERAGE_LOW = 0.75
const VPC_COVERAGE_HIGH = 0.97

# Nombre de simulations paramétriques par sujet pour la VPC — PARTAGÉ PAR LES DEUX MOTEURS, et
# c'est le fond du sujet : la bande ci-dessus juge une couverture, or cette couverture DÉPEND du
# nombre de simulations. Le legacy en faisait 200 (`vpc_coverage_g`), l'adaptateur saemude passait
# `vpc_nsim=0` — donc pas de VPC du tout côté saemude, gate condamné à `:unknown`. En rallumant, le
# choix du nombre n'est pas libre : juger le second moteur sur un autre nombre que le premier
# reviendrait à lui appliquer un seuil calibré pour l'autre.
#
# Le nombre n'est pas neutre : les percentiles 5/95 estimés sur un petit échantillon sont biaisés
# VERS L'INTÉRIEUR, donc l'intervalle sort trop étroit et la couverture est SOUS-estimée.
# Mesuré le 2026-07-22 (jobs 1130184/1130185, moteur saemude, GRAINE FIXE — seul nsim change, donc
# le fit est identique d'une colonne à l'autre) :
#
#     jeu             40      100     200     500    1000
#     théophylline   0,864   0,871   0,924   0,909   0,902
#     tobramycine    0,888   0,932     —     0,929   0,932
#     warfarine        —     0,849     —     0,876   0,876
#
# Ce que ces chiffres disent, et ce qu'ils NE disent PAS :
#   · nsim=40 sous-estime dans les TROIS jeux (−0,04 environ contre la valeur convergée) ;
#   · 500 et 1000 s'accordent à ≤ 0,007 partout → 500 est CONVERGÉ, d'où la valeur retenue ;
#   · en revanche il n'y a PAS de valeur limite commune : chaque jeu converge vers la sienne
#     (0,902 / 0,932 / 0,876). Sur le seul point n=200 j'avais d'abord conclu à une convergence
#     vers ~0,925 — c'était une extrapolation, et 500/1000 l'ont réfutée. Ne pas la réintroduire.
#
# Réserve honnête sur la VARIANCE : à nsim=40, trois graines donnent un écart-type de 0,014
# (théophylline), 0,004 (tobramycine) et 0,052 (warfarine). Mais `--seed` déplace le fit SAEM ET le
# tirage VPC, donc ce chiffre BORNE la variabilité totale sans l'attribuer à la VPC seule. Il n'est
# pas exploitable pour dimensionner nsim ; seul le tableau ci-dessus (graine fixe) l'est.
#
# Enjeu concret : avec un plancher de gate à 0,75, simuler trop peu ferait échouer un candidat pour
# une raison d'ESTIMATEUR et non de MODÈLE — exactement le travers que le §2 du roadmap désigne.
# Coût : nul à l'échelle du fit (théophylline 37,8 s à nsim=0 contre 37,5 s à nsim=200 — la VPC est
# un post-traitement, pas une boucle SAEM). Aucune raison d'économiser dessus.
const VPC_NSIM = 500
const N_MULTISTART = 2               # perturbed restarts per candidate (Monolix-like robustness)
# BIC difference below which two structures are treated as statistically indistinguishable. Inside
# this window the quality gate arbitrates AND the runner-up is carried forward as the parallel model;
# outside it, BIC decides alone and no diagnostic threshold may veto it.
const BIC_TIE_TOL = 10.0

# Opt-in IOV occasion→patient map, set once in main2 (--iov). Read-only during fits (incl. the
# multithreaded covariate search), so a const Ref is thread-safe here. When set, the covariate
# refits use the IOV SAEM (η_patient + κ_occasion) — needed to identify occasion-varying covariates
# (HT/HCT, steroids) on repeated-occasion data like pccp (Woillard).
const _IOV_OCC = Ref{Union{Vector{Int},Nothing}}(nothing)

# Reconstruct SAEMOptions with a new RNG seed (the struct is immutable).
# ⚠️ TOUT CHAMP AJOUTÉ AU STRUCT DOIT ÊTRE REPORTÉ ICI ET DANS `_screen_opts`. Le struct est
# positionnel : en oublier un ne lève pas, il décale les suivants ou perd le réglage en silence —
# `convergence_tol` perdue ici rendrait l'arrêt anticipé actif dans tout multistart alors qu'on
# vient de le désactiver.
_reseed(o::SAEMOptions, s::Int) = SAEMOptions(o.n_burnin, o.n_conv, o.n_se, o.mh_per_iter, o.sa_exponent,
                                              o.mstep_every, o.mstep_maxiter, o.target_accept, s,
                                              o.convergence_tol)

# Run `fitfn(sopts)` over `n` RNG seeds and keep the best (lowest bic_marginal). Gives each covariate
# refit the same MINIMUM-OVER-RESTARTS advantage that M0 gets from its multistart, so ΔBIC = BIC_M0 −
# BIC_cov is a fair min-vs-min comparison (else M0's ~10-start min beats a single stochastic cov run by
# ~1.5σ of the OFV spread → spurious negative ΔBIC even for real covariates). Warm-started cov fits have
# low OFV spread, so a few seeds suffice.
#
# MODE SELECTION. Taking argmin-BIC over restarts is only safe when the likelihood is unimodal. On a
# ridged one (the 2-cmt V1/V2 trade-off) every restart can land in a collapsed basin and argmin-BIC
# then returns the least-bad collapse — measured on the Woillard data: V1 = 9.2 L retained, because
# nothing better was on offer. A modeller does NOT rank modes by objective function first; the
# objective comes last, after two rejection filters:
#   1. multistart (above);
#   2. reject IMPRECISE modes — explosive RSE, near-singular FIM (condition number), or |corr| → 1
#      between structural estimates, which is how the volume ridge announces itself while each
#      marginal SE still looks survivable;
#   3. reject IMPLAUSIBLE modes — further than `plaus_log_tol` (≈5× at 1.6) on the estimation scale
#      from `anchor_raw`, the NCA/sequential auto-init. That anchor is derived from the data itself,
#      so this filter needs NO external biological prior;
#   4. only then take the best BIC AMONG THE SURVIVORS.
# If nothing survives we still return the best-BIC mode, but warn: the honest reading is that the
# model is over-parameterised on this data, and the caller should pin/fix the offending parameter —
# which is exactly Woillard's own Vp = 500 move.
#
# `anchor_raw` is opt-in: callers that have no meaningful anchor (covariate refits, whose fits are
# warm-started from M0 and run with compute_se=false) pass nothing and keep the old behaviour.
function _best_of_seeds(fitfn, opts::SAEMOptions; n::Int=3,
                        anchor_raw::Union{Vector{Float64},Nothing}=nothing,
                        rse_max::Float64=200.0, cond_max::Float64=1e8,
                        corr_max::Float64=0.995, plaus_log_tol::Float64=1.6)
    cands = SAEMResultG[]
    for k in 0:n-1
        sopts = k == 0 ? opts : _reseed(opts, opts.seed + 7919 * k)
        r = try fitfn(sopts) catch; nothing end
        r !== nothing && push!(cands, r)
    end
    isempty(cands) && return nothing
    ok = filter(r -> _mode_acceptable(r, anchor_raw; rse_max=rse_max, cond_max=cond_max,
                                      corr_max=corr_max, plaus_log_tol=plaus_log_tol), cands)
    if isempty(ok)
        length(cands) > 1 && @warn "aucun mode précis+plausible parmi les restarts — repli sur le \
                                    meilleur BIC (paramètre candidat au pin)" n_modes=length(cands)
        ok = cands
    end
    return reduce((a, b) -> b.bic_marginal < a.bic_marginal ? b : a, ok)
end

# Precision + plausibility gate for ONE mode (criteria 2 and 3 of _best_of_seeds). A criterion that
# was not computed (compute_se=false ⇒ NaN diagnostics) is simply not applied: absence of evidence
# must never reject a mode, otherwise the covariate refits would all be thrown away.
function _mode_acceptable(r::SAEMResultG, anchor_raw::Union{Vector{Float64},Nothing};
                          rse_max::Float64=200.0, cond_max::Float64=1e8,
                          corr_max::Float64=0.995, plaus_log_tol::Float64=1.6)
    finite_rse = filter(isfinite, r.rse)
    !isempty(finite_rse) && maximum(finite_rse) > rse_max && return false
    isfinite(r.fim_cond) && r.fim_cond > cond_max && return false
    isfinite(r.max_abs_corr) && r.max_abs_corr > corr_max && return false
    if anchor_raw !== nothing
        for p in 1:min(length(anchor_raw), length(r.raw_pop))
            isfinite(r.raw_pop[p]) || return false
            abs(r.raw_pop[p] - anchor_raw[p]) > plaus_log_tol && return false
        end
    end
    return true
end

# Multi-seed INSTABILITY DETECTOR. Runs `fitfn` under n distinct seeds and returns the best fit
# (min BIC) plus, per structural param, the LOG-SCALE range of raw_pop across seeds. A param whose
# estimate swings widely (range ≳ 1.1 ⇒ >3× on the natural scale) is NON-IDENTIFIABLE on this data —
# the same signal Woillard read off a bimodal density before FIXING the parameter. fitfn(sopts) may
# read sopts.seed to perturb its own start so the seeds probe different basins (e.g. the 2-cmt V1/V2
# swap). Returns (best::SAEMResultG|nothing, spread::Vector{Float64} length np).
function _seeds_and_spread(fitfn, opts::SAEMOptions, np::Int; n::Int=5)
    best = nothing; raws = Vector{Float64}[]
    for k in 0:n-1
        sopts = k == 0 ? opts : _reseed(opts, opts.seed + 7919 * k)
        r = try fitfn(sopts) catch; nothing end
        r === nothing && continue
        push!(raws, copy(r.raw_pop))
        (best === nothing || r.bic_marginal < best.bic_marginal) && (best = r)
    end
    spread = zeros(np)
    if length(raws) >= 2
        M = reduce(hcat, raws)                      # np × nseeds (raw = log-scale for log-linked params)
        for p in 1:np
            spread[p] = maximum(@view M[p, :]) - minimum(@view M[p, :])
        end
    end
    return best, spread
end

# Apply f(i) for i in 1:n, multithreaded — including under IOV. stochastic_saem_iov_g /
# laplace_bic_iov_g are all-local (per-call MersenneTwister + per-call buffers); test/
# iov_threadsafety.jl ran 8 concurrent IOV fits ×5 with objectives bit-identical to serial and no
# crash, so the historical IOV serial fallback (concurrent calls once segfaulted) is retired.
function _foreach_maybe_threaded(f, n::Int)
    Threads.@threads for i in 1:n
        f(i)
    end
end

"""
    _bic_interpretable(fit) -> Bool
    _utilisable(c) -> Bool

« Le NOMBRE de ce candidat est-il interprétable ? » — et c'est ce que la sélection de structure doit
lire, à la place de `converged`.

⚠️ CE QUE `converged` CONFONDAIT (mesuré le 2026-10-11). Il valait vrai si et seulement si la règle
d'arrêt avait tiré ET la marginale était finie ET Michaelis-Menten était identifié ET aucun paramètre
ne butait. Son complément mélangeait donc « allé au bout de son budget » avec trois échecs distincts.
Et la règle d'arrêt compare des VARIATIONS ENTRE ITÉRATIONS : avec γ = 1/(it−K₁), la dérive passe
sous le seuil par ARITHMÉTIQUE en quelques dizaines d'itérations. Donc un ajustement qui payait tout
son budget — strictement mieux conduit — était marqué non convergé et ÉCARTÉ du pool, tandis qu'un
ajustement arrêté tôt parce que γ avait rétréci y entrait. Démontré sur un cas :

    tolérance par défaut : stopped_by_rule=true  · completed_budget=false · converged=TRUE  (60/70)
    tolérance 0          : stopped_by_rule=false · completed_budget=true  · converged=FALSE (70/70)

`bic_interpretable` ne retient que les trois faits qui disent si le BIC VEUT DIRE quelque chose, et
laisse « la règle a tiré » dehors. Il ne contient AUCUN diagnostic de qualité : RSE, IWRES et VPC
restent au départage des ex æquo, où `_struct_gate_verdict` les documente — une VRAIE structure a
mesuré 0,784 de couverture VPC, donc un seuil diagnostique appliqué hors de la fenêtre d'ex æquo peut
rejeter la vérité.

⚠️ LE REPLI A CHANGÉ LE 2026-10-27, ET CE PARAGRAPHE DISAIT LE CONTRAIRE. Il valait `converged` et
affirmait que c'était « volontaire et sûr » parce que le comportement du moteur legacy n'en bougeait
pas. La stabilité n'était pas le bon critère : un repli n'est acceptable que si sa valeur par défaut
est SIGNIFIANTE, et `converged` ne dit RIEN de la validité d'un BIC — c'est tout l'objet des trois
paragraphes ci-dessus. Le repli est donc `isfinite(bic)`, de la même classe que les conditions que
`bic_interpretable` vérifie.
MESURÉ AVANT D'ÊTRE CHANGÉ (ligne 12 du gel, KB v8, 480 groupes, table sans `bic_interpretable` donc
le repli y gouverne), sur les DEUX arbitres et avec le critère écrit à l'avance :
  · BIC sur les 16        : 0,3458 avec le repli → 0,3833 sans · 30 discordantes, 24 gagnées par le
    retrait · p = 1,4e-03 ;
  · CHEMIN DE PRODUCTION  : 0,3542 avec → 0,4313 sans · 41 discordantes, 39 gagnées, 2 perdues ·
    p = 7,8e-10.
Un ajustement NON CONVERGÉ peut porter la bonne structure, et l'écarter sur ce seul motif retire la
vérité vingt fois plus souvent qu'une erreur. La convergence reste PUBLIÉE par candidat, comme
étiquette. Ce qui n'est PAS mesuré, et qui est déclaré tel quel : l'effet de `bic_interpretable`
lui-même contre la vérité, puisque la table ne porte pas ce champ.
Et la leçon de l'autre `hasproperty` tient toujours : `hasproperty(native_fit, :iov_mask) ? … :
Bool[]` rendait « pas d'IOV » pour un ajustement IOV réussi, et c'est ainsi que l'IOV n'a jamais été
ajustée pendant des mois.
"""
# ── LIGNE 12 DU GEL : LE REPLI N'EST PLUS `converged`, C'EST `isfinite(bic)` ────────────────────
# `bic_interpretable` est publié par le noyau et dit : aucun paramètre à sa borne, marge non
# tronquée, MM non plat — des conditions de VALIDITÉ du BIC, de la classe de `isfinite`. Il RESTE
# le filtre. Ce qui change est son REPLI, quand le noyau ne publie pas le champ : il valait
# `converged`, et la convergence n'est pas une condition de validité du BIC.
#
# MESURÉ SUR KB v8 (480 groupes, table sans `bic_interpretable`, donc le repli y gouverne), sur les
# DEUX arbitres, avec le critère écrit AVANT la mesure (« autant de gains que de pertes pour chaque
# arbitre », test publié à partir de six paires discordantes) :
#   · arbitre (i), BIC sur les 16        : 0,3458 avec le repli → 0,3833 sans · 30 paires
#     discordantes, 24 gagnées par le retrait · p = 1,4e-03 ;
#   · arbitre (ii), CHEMIN DE PRODUCTION : 0,3542 avec → 0,4313 sans · 41 paires discordantes,
#     39 gagnées par le retrait, 2 perdues · p = 7,8e-10.
# Les deux arbitres concordent et le second est écrasant : un ajustement NON CONVERGÉ peut porter la
# bonne structure, et l'écarter sur ce seul motif retire la vérité vingt fois plus souvent qu'il ne
# retire une erreur. La convergence devient une ÉTIQUETTE publiée par candidat.
# ⚠️ CE QUI EST MESURÉ EST LE REPLI, pas la clause principale : KB v8 ne porte pas
# `bic_interpretable`, et son effet contre la vérité reste NON MESURÉ — déclaré tel quel.
function _bic_interpretable(fit)::Bool
    d = try fit.native.diagnostics catch; nothing end
    _repli = isfinite(fit.bic)
    d isa AbstractDict || return _repli
    v = get(d, "bic_interpretable", nothing)
    return v isa Bool ? v : _repli
end

_utilisable(c) = hasproperty(c, :bic_interpretable) ? Bool(c.bic_interpretable) :
                                                      (hasproperty(c, :bic) && isfinite(c.bic))

"""Choose the structural model. The likelihood decides; the quality gate only breaks TIES.

Returns `(selected, bic_winner, tie_runner_up, aucun_utilisable, aucun_converge)` — DEUX faits
distincts depuis la ligne 12 du gel, et non plus un seul sous un nom ambigu. Candidate records need `mname`,
`bic`, `converged`, `core_rse`, `iwres`, `vpc`, et de préférence
`bic_interpretable` — à défaut duquel `converged` sert de repli (cf. `_utilisable`).

The gate used to be a PRE-FILTER, which inverted the hierarchy. Measured on the simulated 2-cmt set
where the truth is known: the true structure won by 725 BIC points (132.8 vs 857.9) and was the
best-identified candidate of the four (core RSE 7.0%, IWRES 0.982) — and was discarded anyway,
because its prediction-interval coverage came in at 0.784 against a 0.80 floor. Exactly ONE
candidate passed the gate, so the "nobody passed → fall back to BIC" escape never armed: a single
admissible candidate silently vetoed hundreds of BIC points. A diagnostic threshold missed by a
fraction of a point must never outrank the likelihood — the more so as that floor is arbitrary
(nominal coverage of a 90% interval is 0.90, and the metric saturates toward 1 whenever ω is large,
which is why all four theophylline candidates score an identical 0.976).

Within `BIC_TIE_TOL` the candidates are statistically indistinguishable, so fit quality arbitrates
there and the runner-up is returned to be carried through the rest of the pipeline rather than
dropped — on tobramycin 1cmt_iv and 2cmt_iv sit 5.3 BIC apart and only the downstream covariate
model and diagnostics can separate them.
"""
function _select_structure(cands)
    # ⚠️ DEUX FAITS, DEUX VALEURS — ET C'EST UN CORRECTIF. Cette fonction ne rendait que
    # `isempty(conv)`, et `conv` signifiait « utilisable » depuis qu'elle a cessé de lire
    # `c.converged`. Le quatrième retour disait donc « rien n'est utilisable » pendant que ses deux
    # consommateurs l'appelaient `none_converged` : un `@warn "no structural candidate converged"`
    # et un champ d'état littéralement nommé `aucun_converge`, publié au manifeste. Le nom disait
    # une chose et la valeur en mesurait une autre, et le retrait du repli `converged` (ligne 12 du
    # gel) a rendu les deux faits RÉELLEMENT différents : un candidat non convergé au BIC fini est
    # désormais utilisable. Trouvé par la suite du pilier, pas par relecture.
    # La convergence devant rester une ÉTIQUETTE publiée (décision du propriétaire), elle est rendue
    # à part et ne se déduit plus de l'autre.
    conv = [c for c in cands if _utilisable(c)]
    aucun_converge = isempty([c for c in cands
                              if hasproperty(c, :converged) && Bool(c.converged)])
    pool = isempty(conv) ? cands : conv
    # ⚠️ UN BIC NON FINI NE DOIT PAS VIDER LA FENÊTRE D'ÉGALITÉ. `minimum` sur un pool dont tous les
    # BIC sont `Inf` ou `NaN` rend `NaN`, et `NaN <= NaN + tol` est FAUX : `tie` sortait vide et
    # `argmin` levait `MethodError: reducing over an empty collection`. Le chemin était inatteignable
    # avant la ligne 12 du gel, parce qu'un candidat CONVERGÉ au BIC infini restait dans `conv` et
    # faisait un pool d'un élément ; depuis que l'utilisabilité EST `isfinite(bic)`, « tous les BIC
    # non finis » implique exactement `conv` vide, donc ce pool-là. Trouvé par le cas limite du
    # témoin, pas par relecture.
    # On arbitre donc sur les BIC FINIS quand il en existe, et sinon la fenêtre est le pool entier —
    # la sélection reste DÉTERMINISTE (le premier par nom) et `aucun_utilisable` dit déjà la
    # situation, ce qui vaut mieux qu'une exception au milieu de l'étage.
    finis = [c for c in pool if isfinite(c.bic)]
    tie = if isempty(finis)
        sort(collect(pool), by=c -> c.mname)
    else
        best_bic = minimum(c.bic for c in finis)
        [c for c in finis if c.bic <= best_bic + BIC_TIE_TOL]
    end
    gated_tie = [c for c in tie if _passes_struct_gate(c.core_rse, c.iwres, c.vpc)]
    sel = isempty(gated_tie) ? tie[argmin([c.bic for c in tie])] :
                               gated_tie[argmin([c.bic for c in gated_tie])]
    bic_winner = isempty(finis) ? tie[1] : finis[argmin([c.bic for c in finis])]
    runner_up = nothing
    if length(tie) > 1
        others = [c for c in tie if c.mname != sel.mname]
        !isempty(others) && (runner_up = others[argmin([c.bic for c in others])])
    end
    return sel, bic_winner, runner_up, isempty(conv), aucun_converge
end

"""Verdict du garde-fou de qualité pour UN candidat : `(:pass | :fail | :unknown, raisons)`.

Trois corrections par rapport à la version booléenne (2026-07-02) :

**1. « Non calculé » n'est plus « réussi ».** L'ancienne règle était `ismissing(x) || x <= seuil`,
donc un critère qu'on n'a PAS pu calculer faisait PASSER le candidat. C'est l'inverse de la bonne
lecture : une absence de diagnostic est une absence de preuve. Un diagnostic manquant produit
maintenant `:unknown`, distinct d'un `:pass` — la couche de décision peut alors traiter les deux
différemment au lieu de les confondre.

**2. La couverture VPC est jugée en BILATÉRAL, sur une bande calée sur la MESURE.** L'ancien
plancher unilatéral à 0.80 ne voyait qu'un seul des deux défauts. En haut, il ne voyait rien : la
métrique **sature vers 1 quand ω est gonflé** (les 4 candidats théophylline obtiennent un 0.976
identique), et une sur-couverture n'est pas un bon modèle mais une IIV qui a avalé la
misspécification — l'ancien gate la récompensait. En bas, il était calé trop haut : une VRAIE
structure a mesuré 0.784 (cf. `VPC_COVERAGE_LOW`), donc tout plancher au-dessus rejette la vérité.
⚠️ À ne pas surinterpréter : ce n'est PAS la bande qui a sauvé ce cas-là — avec 725 points de BIC
d'avance il sortait de `BIC_TIE_TOL`, donc le gate ne le touchait déjà plus. Ce qui protège une
vraie structure d'un veto diagnostique, c'est la restriction du gate au départage des ex æquo
(cf. `_select_structure`), pas le réglage de ses seuils.

**3. Le gate ne peut pas renverser une différence de vraisemblance.** Inchangé et volontaire : il
n'arbitre que dans la fenêtre `BIC_TIE_TOL`. Un seuil diagnostique manqué d'une fraction de point
ne doit jamais l'emporter sur des centaines de points de BIC (cf. `_select_structure`)."""
function _struct_gate_verdict(rse, iwres, vpc)
    raisons = String[]; inconnu = String[]

    if ismissing(rse) || !isfinite(_num(rse))
        push!(inconnu, "rse")
    elseif _num(rse) > STRUCT_RSE_MAX_PCT
        push!(raisons, "rse_coeur=$(round(_num(rse), digits=1))%>$(STRUCT_RSE_MAX_PCT)")
    end

    if ismissing(iwres) || !isfinite(_num(iwres))
        push!(inconnu, "iwres")
    elseif _num(iwres) < STRUCT_IWRES_MIN
        push!(raisons, "iwres_dans_2=$(round(_num(iwres), digits=3))<$(STRUCT_IWRES_MIN)")
    end

    if ismissing(vpc) || !isfinite(_num(vpc))
        push!(inconnu, "vpc")
    else
        v = _num(vpc)
        if v < VPC_COVERAGE_LOW
            push!(raisons, "vpc_sous_couverture=$(round(v, digits=3))<$(VPC_COVERAGE_LOW)")
        elseif v > VPC_COVERAGE_HIGH
            # Sur-couverture = IP trop larges = ω gonflé qui absorbe la misspécification.
            push!(raisons, "vpc_sur_couverture=$(round(v, digits=3))>$(VPC_COVERAGE_HIGH)")
        end
    end

    statut = !isempty(raisons) ? :fail : (isempty(inconnu) ? :pass : :unknown)
    return statut, raisons, inconnu
end

_num(x) = x isa Number ? Float64(x) : NaN

"""Compatibilité : `true` seulement pour un `:pass` FRANC. Un `:unknown` ne passe plus — c'était
la faille silencieuse (un diagnostic non calculé validait le candidat)."""
_passes_struct_gate(rse, iwres, vpc)::Bool = _struct_gate_verdict(rse, iwres, vpc)[1] === :pass

# Peripheral-compartment params are inherently weakly identified on sparse designs; their RSE
# must NOT condemn an otherwise-valid 2-cmt structure. The structure gate judges the CORE
# (CL, central V, absorption) — same lesson as the covariate β-RSE gate.
const _PERIPHERAL_PARAMS = ("Q", "V2", "VP", "Q2", "Q3", "V3")
function _core_max_rse(m::PKStructModel, res)::Union{Float64,Missing}
    vals = Float64[]
    for (i, p) in enumerate(m.params)
        (p in _PERIPHERAL_PARAMS || p == "F") && continue
        i <= length(res.rse) && isfinite(res.rse[i]) && push!(vals, res.rse[i])
    end
    isempty(vals) ? missing : maximum(vals)
end

"""Le pendant de `_core_max_rse` : la RSE max des paramètres PÉRIPHÉRIQUES (Q, V2, VP…).
Elle est exclue du gate à dessein, mais elle ne doit pas être **perdue** — sinon l'étiquette
d'estimabilité transmise au Pilier C annonce `identified` alors que Q est à 921 % de RSE."""
function _peripheral_max_rse(m::PKStructModel, res)::Union{Float64,Missing}
    vals = Float64[]
    for (i, p) in enumerate(m.params)
        p in _PERIPHERAL_PARAMS || continue
        i <= length(res.rse) && isfinite(res.rse[i]) && push!(vals, res.rse[i])
    end
    isempty(vals) ? missing : maximum(vals)
end

# Perturb natural-scale init values multiplicatively (log-normal jitter) for restarts.
function _perturb_overrides(ov::Dict{String,Float64}, rng; sigma::Float64=0.4)
    out = Dict{String,Float64}()
    for (k, v) in ov
        out[k] = k in ("F",) ? v : v * exp(sigma * randn(rng))
    end
    return out
end

# Reduced-iteration options for cheap multi-start SCREENING (just to pick the best init
# basin); the winning init is then refit with the full options.
_screen_opts(opts) = SAEMOptions(min(opts.n_burnin, 40), min(opts.n_conv, 20), opts.n_se,
                                 opts.mh_per_iter, opts.sa_exponent, opts.mstep_every,
                                 opts.mstep_maxiter, opts.target_accept, opts.seed,
                                 opts.convergence_tol)

# Fit one structure from several inits and keep the best. To stay affordable, all but the
# winner are SHORT screening fits; only the winning init gets a full fit (with SE/RSE if
# requested). Rescues poorly-identified 2-cmt models that the shared V1=V2 init + M-step
# clamp would otherwise trap in a collapsed optimum.
function fit_structure_multistart(subjects, m::PKStructModel, base_ov::Dict{String,Float64};
                                  opts, extra_inits::Vector{Dict{String,Float64}}=Dict{String,Float64}[],
                                  n_perturb::Int=N_MULTISTART, compute_se::Bool=true,
                                  n_seeds::Int=3,
                                  occ_pat::Union{Vector{Int},Nothing}=nothing,
                                  iiv_mask::Union{AbstractVector{Bool},Nothing}=nothing)
    rng = MersenneTwister(opts.seed + (hash(m.name) % 997))
    cm = empty_covmodel_g(length(subjects))
    inits = vcat([base_ov], extra_inits, [_perturb_overrides(base_ov, rng) for _ in 1:n_perturb])
    sopts = _screen_opts(opts)
    best_ov = base_ov; best_screen_ofv = Inf
    for ov in inits
        raw0 = init_raw_for(m; overrides=ov)
        res = try
            stochastic_saem_g(subjects, m, cm, raw0, fill(0.04, length(m.params)), 0.01, 0.25;
                              opts=sopts, compute_se=false, iiv_mask=iiv_mask)
        catch err
            @warn "screen fit failed" model=m.name err; nothing
        end
        res === nothing && continue
        if res.ofv_marginal < best_screen_ofv
            best_screen_ofv = res.ofv_marginal; best_ov = ov
        end
    end
    # Full fit STARTS from the winning init but is CLAMPED around the stable base init (the
    # NCA/sequential anchor) so a collapsed perturbation can't lock in a degenerate basin.
    # NB: anchoring the absorption rate on the SCREEN WINNER instead was tried (v13) and REGRESSED
    # well-fitting cases (sim_2cmt_fo core RSE 50%→171%) without rescuing transit+2cmt — the screen
    # winner is itself a noisy basin. The transit+2cmt fit collapse is handled architecturally
    # (data-shape decides structure; estimability is a flag), not by trusting the screen anchor.
    raw0 = init_raw_for(m; overrides=best_ov)
    anchor = init_raw_for(m; overrides=base_ov)
    # Multistart the BASE fit over seeds, keeping the best marginal BIC — the same treatment the
    # covariate candidates already get via _best_of_seeds.
    #
    # Why: the init screen above picks a starting point, but the full SAEM from that point is
    # itself seed-dependent, and on pccp_aadapt it is BIMODAL. Over 8 seeds, 3 land near V1≈200
    # (Woillard Table 2 reports Vc/F = 238) and 5 collapse to V1≈43. The collapse is not silent —
    # M0's own BIC ranks the good basin 100-200 points better (-16004/-15977/-15955 vs
    # -15829..-15917) — so simply letting the existing criterion choose across seeds fixes it.
    # This matters far beyond M0: everything downstream inherits this fit. Seeds in the good basin
    # recover 2.67/4 of Woillard's published covariate effects; seeds in the collapsed basin
    # recover 1.00/4, only ever FORM->V1. Leaving the base model on a single seed while giving the
    # candidates three was the wrong asymmetry.
    # `anchor` is the NCA/sequential auto-init: pass it as the plausibility reference so a collapsed
    # basin is REJECTED outright rather than merely out-scored. Without it, seeds that all collapse
    # leave argmin-BIC no choice but a degenerate mode (measured: V1 = 9.2 L on the Woillard data).
    return _best_of_seeds(opts; n=n_seeds, anchor_raw=anchor) do sopts
        if occ_pat !== nothing   # IOV: η_patient + κ_occasion (occasions share a patient)
            stochastic_saem_iov_g(subjects, occ_pat, m, cm, raw0, fill(0.04, length(m.params)), 0.01, 0.25;
                                  opts=sopts, compute_se=compute_se, anchor_raw=anchor)
        else
            stochastic_saem_g(subjects, m, cm, raw0, fill(0.04, length(m.params)), 0.01, 0.25;
                              opts=sopts, compute_se=compute_se, anchor_raw=anchor,
                              iiv_mask=iiv_mask)
        end
    end
end

"""FINAL stage: choose the residual error model from the SHAPE of the residuals.

Deliberately last. The residual model absorbs whatever the structural model, the IIV structure and
the covariates have not explained, so fitting it earlier lets it soak up misspecification and then
makes that misspecification harder to see. Choosing it first — or worse, fixing it by hand, which is
what the engine did — silently rewrites every likelihood comparison upstream of it.

The shape diagnostic regresses |residual| on the prediction:
  slope ≈ 0, intercept > 0  → error does not grow with concentration      → ADDITIVE
  intercept ≈ 0, slope > 0  → error grows in proportion to concentration  → PROPORTIONAL
  both > 0                  → both regimes present                        → COMBINED
The shape is the pharmacological reading and is always reported; BIC then arbitrates between the
three ML fits, so a shape read off noisy residuals cannot on its own impose a model the likelihood
rejects. Returns `(model, s_add, s_prop, trace)`.
"""
function select_residual_error_g(subjects, m::PKStructModel, res::SAEMResultG, cm::CovModelG)
    np = length(m.params); K = cm.K
    resid = Float64[]; pred = Float64[]
    for (i, s) in enumerate(subjects)
        raw_i = res.raw_pop .+ (K > 0 ? cov_effect_g(cm, res.betas, i, np) : zeros(np)) .+ res.eta_map[i, :]
        theta = [link_to_theta(raw_i[p], m.links[p]) for p in 1:np]
        yhat = safe_predict_model(m, theta, s)
        any(!isfinite, yhat) && continue
        append!(resid, s.y .- yhat); append!(pred, yhat)
    end
    length(resid) < 10 && return (:combined, res.s_add, res.s_prop, DataFrame())

    # Shape: ordinary least squares of |residual| on the prediction.
    ap = abs.(pred); ar = abs.(resid)
    mx = mean(ap); my = mean(ar); sxx = sum((ap .- mx) .^ 2)
    slope = sxx > 0 ? sum((ap .- mx) .* (ar .- my)) / sxx : 0.0
    intercept = my - slope * mx
    # Compare each term against the mean |residual| so the call is scale-free.
    slope_share = my > 0 ? abs(slope) * mx / my : 0.0
    inter_share = my > 0 ? max(intercept, 0.0) / my : 0.0
    shape = slope_share < 0.15 ? :add : (inter_share < 0.15 ? :prop : :combined)

    nobs = length(resid)
    rows = NamedTuple[]
    best = nothing
    for mod in (:prop, :add, :combined)
        sa, sp, nll, npar = fit_residual_error(resid, pred, mod)
        bic = 2 * nll + npar * log(Float64(nobs))
        push!(rows, (model=String(mod), s_add=sa, s_prop=sp, n_par=npar,
                     nll=nll, bic=bic, shape_suggests=String(shape)))
        (best === nothing || bic < best.bic) && (best = (model=mod, s_add=sa, s_prop=sp, bic=bic))
    end
    println("[σ] forme des résidus → $(shape) (pente $(round(slope_share, digits=2)), " *
            "ordonnée $(round(inter_share, digits=2))) ; BIC retient $(best.model) " *
            "(s_add=$(round(best.s_add, sigdigits=3)), s_prop=$(round(best.s_prop, sigdigits=3)))")
    shape != best.model &&
        @info "σ : la forme des résidus et le BIC divergent — les deux sont rapportés" shape=shape bic_pick=best.model
    return (best.model, best.s_add, best.s_prop, DataFrame(rows))
end

"""Refit M_FINAL under the selected residual-error family.

Residual-error selection is a model choice, not an export cosmetic. Once ADD/PROP/COMBINED is
selected, the final SAEM pass must use that likelihood so θ, β, Ω, EBEs, BIC and GOF are coherent.
Warm starts keep this as a refinement of M_FINAL rather than a fresh model search.
"""
function refit_residual_error_final_g(subjects, m::PKStructModel, res::SAEMResultG, cm::CovModelG;
                                      opts::SAEMOptions=default_saem_options(),
                                      err_model::Symbol=res.err_model,
                                      occ_pat::Union{Vector{Int},Nothing}=nothing,
                                      anchor_raw::Union{Vector{Float64},Nothing}=nothing)
    if err_model === res.err_model
        return res, false
    end
    anc = anchor_raw === nothing ? copy(res.raw_pop) : anchor_raw
    np = length(m.params)
    fitted = try
        if occ_pat !== nothing && !isempty(res.omega_k)
            stochastic_saem_iov_g(subjects, occ_pat, m, cm, copy(res.raw_pop), copy(res.omega),
                                  res.s_add, res.s_prop; opts=opts, compute_se=true,
                                  anchor_raw=anc, init_eta=res.eta_map, init_betas=res.betas,
                                  init_omega_k=res.omega_k, omega_floor_frac=0.5,
                                  err_model=err_model)
        else
            iiv_mask = [p <= length(res.omega) && res.omega[p] > 1e-10 for p in 1:np]
            stochastic_saem_g(subjects, m, cm, copy(res.raw_pop), copy(res.omega),
                              res.s_add, res.s_prop; opts=opts, compute_se=true,
                              anchor_raw=anc, init_eta=res.eta_map, init_betas=res.betas,
                              iiv_mask=iiv_mask, omega_floor_frac=0.5, err_model=err_model)
        end
    catch err
        @warn "refit residual-error final failed; keeping previous M_FINAL" err err_model
        nothing
    end
    fitted === nothing && return res, false
    return fitted, true
end

"""Backward elimination of the IIV structure: start with η on every parameter, drop the ones the
data cannot support. Returns `(mask, best_fit, trace)`.

IIV everywhere is the right STARTING point and stays the default. It is not the right ENDING point:
a design that never observes a parameter's between-subject spread still pays a BIC parameter for it
and gets a poorly conditioned fit in exchange. Published models do this routinely — the Monolix
tobramycin reference carries no IIV on its peripheral parameters "due to sparse data", and the
engine's inability to express that cost it the 2-compartment structure outright (dropping those two
ω moves BIC by 3.81, flipping the decision against the published structure).

Two signals, doing two different jobs:
  - SHRINKAGE decides what to TRY. shrinkage = 1 − SD(EBE)/ω: as it approaches 1 the individual
    estimates have collapsed onto the population value, i.e. the data carry no subject-level
    information about that parameter and its ω is being estimated from the prior, not the data.
  - BIC decides what to KEEP. A drop is accepted only if the marginal BIC actually improves, so an
    ω that is genuinely informed is never removed however tidy its shrinkage looks.

Greedy and one at a time, because removing an ω changes the shrinkage of the others. The last
remaining IIV is never dropped: a model with no random effects at all is a different object, and if
the data really support that, it is a finding to report rather than a step to take silently.
"""
function refine_iiv_structure_g(subjects, m::PKStructModel, res0::SAEMResultG, cm::CovModelG,
                                init_raw::Vector{Float64}, init_omega::Vector{Float64};
                                opts::SAEMOptions=default_saem_options(),
                                shrink_thresh::Float64=0.40, anchor_raw=nothing)
    np = length(m.params)
    mask = trues(np)
    best = res0
    trace = NamedTuple[]
    while count(mask) > 1
        shr = [mask[p] ? 1 - std(@view best.eta_map[:, p]) / sqrt(max(best.omega[p], 1e-12)) : -Inf
               for p in 1:np]
        # Try the least-informed ω first; a parameter below the threshold is doing real work.
        improved = false
        for p in sortperm(shr, rev=true)
            (mask[p] && isfinite(shr[p]) && shr[p] >= shrink_thresh) || continue
            trial = copy(mask); trial[p] = false
            r = try
                stochastic_saem_g(subjects, m, cm, init_raw, init_omega, best.s_add, best.s_prop;
                                  opts=opts, compute_se=false, anchor_raw=anchor_raw, iiv_mask=trial,
                                  err_model=best.err_model)
            catch err
                @warn "IIV drop trial failed" parameter=m.params[p] err; nothing
            end
            r === nothing && continue
            keep = r.bic_marginal < best.bic_marginal
            push!(trace, (parameter=m.params[p], shrinkage_pct=round(100 * shr[p], digits=1),
                          bic_with=best.bic_marginal, bic_without=r.bic_marginal,
                          delta_bic=r.bic_marginal - best.bic_marginal, dropped=keep))
            if keep
                println("[IIV] η($(m.params[p])) retirée : shrinkage $(round(100*shr[p], digits=1))%, " *
                        "ΔBIC $(round(r.bic_marginal - best.bic_marginal, digits=2))")
                mask = trial; best = r; improved = true
                break
            end
        end
        improved || break
    end
    return mask, best, DataFrame(trace)
end

# Bootstrap stability of a FITTED model: resample subjects with replacement, refit (short,
# anchored at the NCA init), and report per-parameter CV(θ) + convergence rate. Answers
# "is the final model stable?" — fills the former bootstrap_stability_missing placeholder.
function bootstrap_stability_g(subjects, m::PKStructModel, res0::SAEMResultG, init_overrides;
                               opts, n_boot::Int=20)
    rng = MersenneTwister(opts.seed + 13)
    np = length(m.params); N = length(subjects)
    sopts = _screen_opts(opts)                       # short fits for affordability
    anchor = init_raw_for(m; overrides=init_overrides)
    thetas = [Float64[] for _ in 1:np]; n_conv = 0
    for _ in 1:n_boot
        bs = subjects[rand(rng, 1:N, N)]
        r = try
            stochastic_saem_g(bs, m, empty_covmodel_g(N), copy(res0.raw_pop),
                              copy(res0.omega), res0.s_add, res0.s_prop;
                              opts=sopts, compute_se=false, anchor_raw=anchor,
                              err_model=res0.err_model)
        catch; nothing end
        r === nothing && continue
        r.converged && (n_conv += 1)
        for p in 1:np; push!(thetas[p], r.theta_pop[p]); end
    end
    pstats = Dict{String,Any}()
    for p in 1:np
        v = thetas[p]
        isempty(v) && continue
        mu = mean(v)
        pstats[m.params[p]] = Dict("median"=>round(median(v), digits=3),
                                   "cv_pct"=>round(100 * std(v) / max(abs(mu), 1e-9), digits=1))
    end
    return Dict{String,Any}("model"=>m.name, "n_boot"=>n_boot, "n_converged"=>n_conv,
                            "convergence_rate"=>round(n_conv / max(n_boot, 1), digits=3),
                            "theta_bootstrap"=>pstats)
end

"""Interroge l'ADJUDICATEUR — la politique entraînée qui score des candidats DÉJÀ AJUSTÉS.

Renvoie `(scores::Dict{String,Float64}, status)` avec `status ∈ {"ok","skipped","error","disabled"}`.
Tout ce qui n'est pas `"ok"` ⟹ le repli `_select_structure` (BIC, gate en départage d'ex æquo)
décide, ce qui est le comportement prescrit par l'invariant §5.1 tant qu'aucune politique
déployable n'existe (roadmap étape 3c).

⚠️ Le pont est appelé APRÈS la boucle de fits, à dessein : c'est le seul point du pipeline où les
diagnostics des N candidats coexistent. Le proposeur data-shape, lui, tourne AVANT tout fit et ne
peut que prioriser — les deux ne sont pas interchangeables."""
function adjudicate_structure(cands, outdir::String; python_exe::String="python", subjects=nothing)
    isempty(outdir) && return Dict{String,Float64}(), "disabled", ""
    bridge = joinpath(@isdefined(PB_BRIDGES) ? PB_BRIDGES : joinpath(@__DIR__, "..", "bridges"),
                      "xgb_adjudicator_bridge.py")
    isfile(bridge) || return Dict{String,Float64}(), "skipped", ""
    candp = joinpath(outdir, "ADJ_candidates.csv")
    respp = joinpath(outdir, "ADJ_response.json")
    profp = joinpath(outdir, "XGB_structural_response.json")   # écrit par le proposeur
    rows = Dict{String,Any}[]
    geom = subjects === nothing ? Dict{String,Any}() : design_geometry_kb(subjects)
    for c in cands
        d = candidate_feature_row(c, subjects)
        d === nothing && continue
        push!(rows, merge(geom, d))
    end
    isempty(rows) && return Dict{String,Float64}(), "skipped", ""
    # Colonnes = union des clés, ordre stable : le pont réindexe par NOM, jamais par position.
    cols = sort(collect(reduce(union, (Set(keys(r)) for r in rows); init=Set{String}())))
    rows_df = DataFrame([c => [get(r, c, missing) for r in rows] for c in cols])
    try
        CSV.write(candp, rows_df)
        cmd = `$python_exe $bridge --candidates $candp --response $respp`
        isfile(profp) && (cmd = `$python_exe $bridge --candidates $candp --profile $profp --response $respp`)
        run(cmd)
    catch err
        @warn "adjudicateur: appel échoué" err
        return Dict{String,Float64}(), "error", ""
    end
    isfile(respp) || return Dict{String,Float64}(), "error", ""
    r = JSON3.read(read(respp, String))
    status = String(get(r, :status, "error"))
    if status != "ok"
        @info "[S0/ADJ] adjudicateur indisponible → repli BIC" status=status note=String(get(r, :note, ""))
        return Dict{String,Float64}(), status, ""
    end
    sc = Dict{String,Float64}(String(k) => Float64(v) for (k, v) in pairs(get(r, :scores, Dict())))
    @info "[S0/ADJ] scores de l'adjudicateur" n=length(sc) top=String(get(r, :selected, "?"))
    return sc, "ok", String(get(r, :model_sha256, ""))
end

"""Ligne de features d'UN candidat ajusté, pour l'adjudicateur.

⚠️ **CORRECTION D'UN DÉFAUT BLOQUANT (2026-07-21).** La version précédente (`fit_feature_row_g_safe`)
n'écrivait que **7 colonnes** alors que le KB d'entraînement en produit **76**. Conséquence mesurée :
le pont répondait `35/61 features absentes — repli BIC`, donc **l'adjudicateur ne pouvait JAMAIS
répondre `ok`**, même une fois la politique réentraînée déposée. Le défaut était indétectable — le
pont renvoyait une note plausible (« repli BIC ») et personne n'aurait cherché plus loin.

Le contrat émis ici est désormais le MÊME que celui du KB (`build_kb.jl::fit_candidate`) :
`fit_feature_row_g` (≈39 diagnostics, CWRES compris) + les axes de la structure TESTÉE + la
géométrie de design mesurée. Sans cette identité train/serve, réentraîner ne sert à rien.

Tolérante aux échecs : un candidat qui ne produit pas ses features ne doit pas faire tomber
l'adjudication des autres."""
function candidate_feature_row(c, subjects)
    try
        d = Dict{String,Any}()
        if subjects !== nothing && hasproperty(c, :m) && hasproperty(c, :fit)
            cm = empty_covmodel_g(length(subjects))
            d = fit_feature_row_engine(subjects, c.m, c.fit, cm)
        elseif subjects !== nothing && hasproperty(c, :m) && hasproperty(c, :res)
            cm = empty_covmodel_g(length(subjects))
            d = fit_feature_row_g(subjects, c.m, c.res, cm)
        end
        # Repli minimal si les diagnostics complets ne sont pas calculables : mieux vaut une ligne
        # pauvre — que le pont refusera explicitement — qu'aucune ligne du tout.
        d["candidate"] = c.mname
        d["BIC"] = c.bic
        d["core_rse_pct"] = _num(c.core_rse)
        d["rse_max_pct"] = _num(c.rse)
        d["iwres_frac_within_2"] = _num(c.iwres)
        d["vpc90"] = _num(c.vpc)
        d["converged"] = Int(c.converged)
        # Axes de la structure TESTÉE : propriétés du CANDIDAT (donc déployables), pas de la vérité.
        n = c.mname
        d["tested_structure"] = n
        d["tested_absorption"] = occursin("transit", n) ? "transit" :
                                 occursin("lag", n) ? "lag" :
                                 occursin("zero", n) ? "zero" : "fo"
        d["tested_distribution"] = startswith(n, "2cmt") ? "2cpt" : "1cpt"
        d["tested_elimination"] = occursin("_mm", n) ? "mm" : "linear"
        return d
    catch err
        @warn "adjudicateur : features non calculables pour un candidat" candidat=c.mname err=err
        return nothing
    end
end

"""Conservé pour compatibilité — appelle le contrat complet. Le nom laissait croire que « safe »
signifiait « complet mais tolérant » alors qu'il signifiait « 7 colonnes sur 76 »."""
fit_feature_row_g_safe(c) = candidate_feature_row(c, nothing)

function discover_structure(subjects, candidate_models::Vector{String}, init_overrides; opts, xgb_pick::String="",
                            occ_pat::Union{Vector{Int},Nothing}=nothing,
                            outdir::String="", python_exe::String="python")
    rows_out = NamedTuple[]
    cands = NamedTuple[]
    cm = empty_covmodel_g(length(subjects))

    # Reference 1-cmt fit → sequential init for 2-cmt (V1≈total V, V2 smaller, Q∝CL) so the
    # central volume is anchored sensibly instead of the degenerate shared V1=V2 init.
    ref_v = Float64(get(init_overrides, "V", get(init_overrides, "V1", 100.0)))
    ref_cl = Float64(get(init_overrides, "CL", 20.0))
    one_cmt = filter(c -> !occursin("2cmt", c) && haskey(PK_MODELS, c), candidate_models)
    if !isempty(one_cmt)
        rref = fit_structure_multistart(subjects, PK_MODELS[first(one_cmt)], init_overrides; opts=opts, compute_se=false, occ_pat=occ_pat)
        if rref !== nothing
            rp = PK_MODELS[first(one_cmt)].params
            vi = findfirst(==("V"), rp); ci = findfirst(==("CL"), rp)
            vi !== nothing && (ref_v = rref.theta_pop[vi])
            ci !== nothing && (ref_cl = rref.theta_pop[ci])
        end
    end
    # Anchor CENTRAL/peripheral volume on the physiological FRACTION of the 1-cmt total V `ref_v`
    # (central ≈ 0.65·V, peripheral ≈ 0.45·V — the standard NCA split), NOT the full total: using the
    # full total as V1 over-inflates the central volume (~757 vs true ~486 on sim_2cmt_fo), and the soft
    # prior would then enforce it and drag CL down the V1–CL ridge. Take the max with the NCA auto-init so
    # the anchor stays physiological when the 1-cmt fit itself collapses (PCCP+AADAPT: 1-cmt V collapsed,
    # NCA V1≈320 wins). The soft prior (pk_engine) then holds V1 here without biasing the identified CL.
    av1 = get(init_overrides, "V1", 0.65 * ref_v); av2 = get(init_overrides, "V2", 0.45 * ref_v)
    seq2 = merge(init_overrides, Dict("V1" => max(0.65 * ref_v, av1), "V2" => max(0.45 * ref_v, av2),
                                      "Q" => 3.0 * ref_cl, "CL" => ref_cl))

    for mname in candidate_models
        haskey(PK_MODELS, mname) || continue
        m = PK_MODELS[mname]
        # For 2-cmt, ANCHOR on the 1-cmt-informed sequential init (seq2: V1≈total V from the
        # 1-cmt fit, robust) rather than the raw NCA Vz, which is unreliable on steady-state /
        # truncated data and was clamping V1 below the truth (pccp: NCA Vz≈96 vs true V1≈486).
        # The NCA init stays available as an extra screening start.
        base_ov = occursin("2cmt", mname) ? seq2 : init_overrides
        # Improve 2-cmt identifiability: more restarts + several distinct V1/V2 splits and Q values
        # (the distribution phase is what pins Q/V2) so the multistart can find the identified basin
        # instead of a flat Q optimum (Q RSE 650% → realistic).
        extra = Dict{String,Float64}[]
        n_perturb = N_MULTISTART
        if occursin("2cmt", mname)
            extra = [init_overrides,
                     merge(seq2, Dict("V1" => 0.7 * ref_v, "V2" => 0.7 * ref_v, "Q" => 1.0 * ref_cl)),
                     merge(seq2, Dict("V1" => 1.2 * ref_v, "V2" => 0.3 * ref_v, "Q" => 5.0 * ref_cl)),
                     merge(seq2, Dict("V1" => ref_v, "V2" => 0.25 * ref_v, "Q" => 8.0 * ref_cl))]
            n_perturb = 5
        end
        res = fit_structure_multistart(subjects, m, base_ov; opts=opts, extra_inits=extra, n_perturb=n_perturb, occ_pat=occ_pat)
        res === nothing && continue
        fidx = findfirst(==("F"), m.params)
        sc = scorecard_g(subjects, m, res, cm; dbic=NaN)
        rse = isfinite(sc["max_rse_pct"]) ? round(sc["max_rse_pct"], digits=1) : missing
        core_rse = _core_max_rse(m, res)
        core_rse = ismissing(core_rse) ? missing : round(core_rse, digits=1)
        iwres = isfinite(sc["iwres_frac_within_2"]) ? round(sc["iwres_frac_within_2"], digits=3) : missing
        vpc = vpc_coverage_g(subjects, m, res, cm; level=0.90, seed=opts.seed)
        vpc = isfinite(vpc) ? round(vpc, digits=3) : missing
        push!(rows_out, (model=mname, n_params=length(m.params),
                         ofv=round(res.ofv_marginal, digits=2), bic=round(res.bic_marginal, digits=2),
                         max_rse_pct=rse, core_rse_pct=core_rse, iwres_within2=iwres, vpc90_coverage=vpc,
                         passes_gate=_passes_struct_gate(core_rse, iwres, vpc),
                         acceptance=round(res.acceptance, digits=3), converged=res.converged,
                         F=fidx === nothing ? 1.0 : round(res.theta_pop[fidx], digits=3)))
        push!(cands, (mname=mname, m=m, res=res, bic=res.bic_marginal,
                      rse=rse, core_rse=core_rse, iwres=iwres, vpc=vpc, converged=res.converged))
    end
    # 6 valeurs, pas 4 : l'appelant en déballe 6 (`m, res0, struct_df, parallel, bic_pick,
    # param_estimability`). L'ancien retour à 4 valeurs levait un BoundsError si AUCUN candidat
    # n'avait fitté — c'est-à-dire précisément dans le cas qu'il était censé traiter proprement.
    isempty(cands) && return nothing, nothing, DataFrame(rows_out), nothing, "", "no_candidate_fitted"
    # SELECTION: the likelihood decides; the quality gate only breaks TIES.
    #
    # The gate used to be a pre-filter, and that inverted the hierarchy. On the simulated 2-cmt set
    # the TRUE structure won by 725 BIC points and was the best-identified candidate of the four
    # (core RSE 7.0%, IWRES 0.982) — and was discarded anyway, because its prediction-interval
    # coverage came in at 0.784 against a 0.80 floor. Exactly one candidate passed the gate, so the
    # "nobody passed → fall back to BIC" escape never armed: one admissible candidate silently
    # vetoed a difference of hundreds of BIC points. A diagnostic threshold missed by a fraction of
    # a point must never outrank the likelihood. (Note the floor is arbitrary in the first place:
    # the nominal coverage of a 90% interval is 0.90, and the metric saturates to ~1 whenever ω is
    # large, which is why all four theophylline candidates score an identical 0.976.)
    #
    # Candidates within BIC_TIE_TOL of the best are statistically indistinguishable, and only THERE
    # does fit quality arbitrate. Beyond that window BIC decides alone.
    #
    # ── ADJUDICATEUR (roadmap §5.1 : la politique entraînée arbitre, le gate est un REPLI) ──
    # `adjudicate_structure` interroge une politique entraînée sur les diagnostics des candidats
    # DÉJÀ AJUSTÉS (le seul endroit du pipeline où ils coexistent). Elle est aujourd'hui
    # indisponible et le restera jusqu'à l'étape 3c du roadmap : l'artefact v0.7.8.2 n'est pas
    # déployable (69/522 features de simulation, proxies de design fabriqués par regex,
    # diagnostics nlmixr2 ≠ SAEM Julia). Le repli BIC + gate-en-départage ci-dessous est donc la
    # branche active — assumée et tracée, jamais une dégradation silencieuse.
    adj_scores, adj_status, _ = adjudicate_structure(cands, outdir; python_exe=python_exe)
    sel, bic_pick_c, tie_runner_up, aucun_utilisable, aucun_converge = _select_structure(cands)
    bic_pick = bic_pick_c.mname                            # pure-BIC winner, before any promotion
    # Deux avertissements, parce que ce sont deux faits : l'un porte sur l'ÉTIQUETTE de convergence,
    # l'autre sur le pool d'arbitrage. Un seul message les confondait.
    aucun_converge && @warn "no structural candidate converged (label only; a non-converged fit \
with a finite BIC is usable since the convergence fallback was removed)" n=length(cands)
    aucun_utilisable && @warn "no structural candidate is usable; ranking unusable fits" n=length(cands)
    tie_runner_up !== nothing &&
        @info "structures within $(BIC_TIE_TOL) BIC — tie broken on fit quality, runner-up carried in parallel" selected=sel.mname runner_up=tie_runner_up.mname Δbic=round(tie_runner_up.bic - sel.bic, digits=2)
    # DATA-SHAPE DECIDES the compartment structure — DECOUPLED from the SAEM fit quality. The XGBoost
    # prior (cassures/Tmax/Cmax from the 2560-fit knowledge base; ref v0.7.8.2: distribution axis ~0.95)
    # is independent of the fragile SAEM fit, so it sets the PRIMARY structure even when that fit is
    # poorly identified (transit+2cmt can collapse: core RSE 999%). The fit quality is reported
    # SEPARATELY as an estimability flag (`identified` / `weak_or_collapsed`) for Pillar C, NOT used to
    # reject the structure. The BIC pick is kept as the parallel alternative for review.
    # Default the parallel slot to the BIC near-tie runner-up; an XGBoost data-shape disagreement
    # below takes precedence, since that is a disagreement about the structure itself rather than
    # two structures the data cannot separate.
    parallel = tie_runner_up
    if !isempty(xgb_pick) && xgb_pick != sel.mname
        xi = findfirst(c -> c.mname == xgb_pick, cands)
        if xi !== nothing
            # P6 (fit-decoupled): the data-shape pick sets the PRIMARY structure REGARDLESS of its
            # SAEM `converged` flag — the fit quality flows through `sel_estimability` as a flag for
            # Pillar C, never as a veto (previously gating on `cands[xi].converged` silently reverted
            # a weakly-identified-but-correct 2cmt to the BIC 1cmt pick). The BIC pick → parallel.
            xc = cands[xi]
            estim = xc.converged && _passes_struct_gate(xc.core_rse, xc.iwres, xc.vpc) ? "identified" :
                    (xc.converged ? "weak_or_collapsed" : "not_converged")
            @info "structure: data-shape (XGBoost) pick is PRIMARY (fit-decoupled)" primary=xc.mname estimability=estim converged=xc.converged bic_alt=sel.mname Δbic=round(xc.bic - sel.bic, digits=2)
            parallel = sel; sel = xc
        end
    end
    # ── Étiquette d'estimabilité exportée dans le manifeste B→C, donc lue par le Pilier C ──
    # Elle ne doit PAS mentir. `_core_max_rse` exclut délibérément Q/V2/VP (paramètres
    # périphériques, faiblement identifiés sur design creux : leur RSE ne doit pas condamner une
    # structure 2-cmt par ailleurs valide — c'est pharmacométriquement juste POUR LE GATE). Mais
    # le banc mesure `Q/V2` à **RSE 921–977 % même en échantillonnage riche**
    # (`PILLAR_B_BENCHMARK_2026-07.md` F2) : annoncer `identified` en ayant masqué ce chiffre
    # revient à certifier au Pilier C un paramètre qui n'est pas estimé.
    # ⟹ le gate garde son périmètre « cœur », l'ÉTIQUETTE distingue désormais un modèle
    # entièrement identifié d'un modèle dont seul le cœur l'est.
    periph = _peripheral_max_rse(sel.m, sel.res)
    statut, _, inconnu = _struct_gate_verdict(sel.core_rse, sel.iwres, sel.vpc)
    sel_estimability =
        !sel.converged                                    ? "not_converged" :
        statut === :fail                                  ? "weak_or_collapsed" :
        statut === :unknown                               ? "undetermined_diagnostics" :
        (!ismissing(periph) && periph > STRUCT_RSE_MAX_PCT) ? "core_identified_periphery_weak" :
                                                            "identified"
    isempty(inconnu) || @info "structure: diagnostics non calculés" modele=sel.mname manquants=inconnu
    (!ismissing(periph) && periph > STRUCT_RSE_MAX_PCT) &&
        @info "structure: cœur identifié, périphérie non estimée" modele=sel.mname periph_rse=round(periph, digits=1)
    return sel.m, sel.res, DataFrame(rows_out), parallel, bic_pick, sel_estimability
end

# ── BIC équitable (s_prop commun) ────────────────────────────────────────────

function fair_dbic_g(subjects, m::PKStructModel, res0::SAEMResultG, res_cov::SAEMResultG, cm_cov::CovModelG)
    s = min(res0.s_prop, res_cov.s_prop)
    cm0 = empty_covmodel_g(length(subjects))
    _, b0, _ = laplace_bic_g(subjects, m, res0.raw_pop, Float64[], cm0, res0.omega, res0.s_add, s;
                             sigma_npar=res0.sigma_npar)
    _, bc, _ = laplace_bic_g(subjects, m, res_cov.raw_pop, res_cov.betas, cm_cov, res_cov.omega, res_cov.s_add, s;
                             sigma_npar=res0.sigma_npar)
    return b0 - bc
end

# Note : on FIXE s_prop = celui de M0 pendant le screening → BIC équitable par
# construction (M0 et atomiques au même s_prop), donc ΔBIC = bic_M0 − bic_atomic
# sans recalcul de Laplace. Beaucoup plus rapide que de réévaluer 2 BIC par test.
"""Le masque d'IIV d'un ajustement, DÉDUIT de son ω.

Un paramètre dont l'IIV a été désactivée porte `omega = _IIV_OFF_VAR` (1e-8) : le résultat porte donc
déjà son masque, implicitement. On le relit plutôt que de le faire circuler dans les signatures —
`SAEMResultG` n'a pas de champ pour lui, et le faire remonter depuis chaque appelant multiplierait
les occasions de l'oublier.

POURQUOI C'EST INDISPENSABLE (mesuré 2026-07-21) : `fit_atomic_g`, `_fit_combo_g`, `screen_blind_g`
et `forward_select_g` n'avaient AUCUNE occurrence de `iiv_mask`, donc ajustaient à IIV PLEINE. Or la
référence `res0` sort de `refine_iiv_structure_g`, à IIV RÉDUITE. Chaque ΔBIC de covariable opposait
donc une référence réduite à un candidat plein — le candidat **restaurait** les η retirés, et le ΔBIC
mesurait « effet de la covariable + η restaurés » au lieu de l'effet seul.
Preuve indépendante, dans un seul run (théophylline) : la MÊME covariable WT donne **−219,92** sur le
modèle primaire (référence à 1 η) et **+117,48** sur le modèle parallèle (référence à IIV pleine).
Même jeu, même session, mêmes options : seul le niveau d'IIV de la référence change.

⚠️ Ce correctif est nécessaire INDÉPENDAMMENT de E11. Même une fois le prior dégénéré corrigé
(`pk_engine.jl:700` somme le prior sur les paramètres masqués), comparer une référence à 1 η à un
candidat à 3 η reste comparer deux modèles différents."""
_iiv_mask_of(res::SAEMResultG) = [o > _IIV_PRIOR_MIN for o in res.omega]   # MÊME seuil que le prior (E11)

function fit_atomic_g(subjects, rows, kept_ids, m::PKStructModel, res0::SAEMResultG, pair;
                      opts, extra_cols=Dict{String,Vector{Float64}}(), fix_s_prop=true)
    pair = (String(string(pair[1])), String(string(pair[2])))
    cm = build_covmodel_g(m, rows, kept_ids, [pair]; extra_cols=extra_cols)
    cm.K == 1 || return nothing, cm
    # Screening : pas de SE (Fisher coûteux) — la sélection s'appuie sur ΔBIC ;
    # les SE/RSE sont calculées à la sélection finale (garde-fou d'identifiabilité).
    res = try
        # Anchor the M-step clamp on the stable M0 fit (res0.raw_pop): a covariate refit must not
        # drift the base PK params (esp. 2cmt Q/V2) into a degenerate basin — that, not lack of
        # data, is what inflated RSE >100% on a well-identified 2cmt.
        # Under IOV the candidate is fit with the SAME IOV likelihood as the M0 reference (res0),
        # warm-started from res0 — otherwise ΔBIC = BIC_M0(IOV) − BIC_cov(non-IOV) subtracts an IOV
        # likelihood from a non-IOV one and EVERY covariate looks catastrophic (−85…−437 on pccp).
        # IOV candidate fit is warm-started from res0 (the IOV M0) so ΔBIC subtracts IOV from IOV.
        _best_of_seeds(opts) do sopts   # min-over-restarts → matches M0's multistart → fair ΔBIC
            if _IOV_OCC[] !== nothing
                stochastic_saem_iov_g(subjects, _IOV_OCC[], m, cm, res0.raw_pop, res0.omega, res0.s_add,
                                      res0.s_prop; opts=sopts, fix_s_prop=fix_s_prop, compute_se=false,
                                      anchor_raw=copy(res0.raw_pop), init_eta=res0.eta_map,
                                      init_omega_k=res0.omega_k, omega_floor_frac=0.3,
                                      err_model=res0.err_model)   # cov refit may shrink ω to 0.3·M0 (explains BSV) without collapsing
            else
                # iiv_mask HÉRITÉ de la référence : sans lui le candidat ré-estime les ω des
                # paramètres masqués, restaure les η que M4 avait retirés, et le ΔBIC cesse de
                # mesurer l'effet de la covariable.
                stochastic_saem_g(subjects, m, cm, res0.raw_pop, res0.omega, res0.s_add, res0.s_prop;
                                  opts=sopts, init_eta=res0.eta_map, fix_s_prop=fix_s_prop, compute_se=false,
                                  anchor_raw=copy(res0.raw_pop), omega_floor_frac=0.3,
                                  err_model=res0.err_model, iiv_mask=_iiv_mask_of(res0))
            end
        end
    catch err; @warn "fit_atomic_g échoué" pair err; nothing end
    return res, cm
end

# ── Prédictions/résidus/scorecard (généralisés) ──────────────────────────────

function scorecard_g(subjects, m::PKStructModel, res::SAEMResultG, cm::CovModelG; dbic::Float64=NaN)
    np = length(m.params); iwres = Float64[]
    for (i, s) in enumerate(subjects)
        eff = cm.K > 0 ? cov_effect_g(cm, res.betas, i, np) : zeros(np)
        eta_i = i <= size(res.eta_map,1) ? res.eta_map[i,:] : zeros(np)
        raw_i = res.raw_pop .+ eff .+ eta_i
        theta = [link_to_theta(raw_i[p], m.links[p]) for p in 1:np]
        yi = safe_predict_model(m, theta, s)
        for j in eachindex(s.y)
            isfinite(yi[j]) || continue
            sd = sqrt(residual_var([yi[j]], res.s_add, res.s_prop)[1])
            push!(iwres, (s.y[j]-yi[j])/sd)
        end
    end
    rse_theta = [i<=length(res.rse) ? res.rse[i] : NaN for i in 1:np]
    rse_beta = [np+k<=length(res.rse) ? res.rse[np+k] : NaN for k in 1:cm.K]
    all_rse = filter(isfinite, vcat(rse_theta, rse_beta))
    shrink = [size(res.eta_map,1)>1 ? clamp(1 - std(res.eta_map[:,p])/sqrt(max(res.omega[p],1e-12)),-1,1) : NaN for p in 1:np]
    fshrink = filter(isfinite, shrink)
    return Dict{String,Any}(
        "n_effects"=>cm.K, "effects"=>cm.cov_names,
        "bic_marginal"=>res.bic_marginal, "delta_bic_vs_m0"=>dbic,
        "max_rse_pct"=>isempty(all_rse) ? NaN : maximum(all_rse),
        "n_rse_over_50"=>count(>(50.0), all_rse),
        "frac_rse_under_50"=>isempty(all_rse) ? NaN : mean(all_rse .< 50),
        "frac_shrinkage_under_30"=>isempty(fshrink) ? NaN : mean(fshrink .< 0.30),
        "iwres_frac_within_2"=> isempty(iwres) ? NaN : mean(abs.(iwres) .< 2),
        "iwres_mean_bias"=> isempty(iwres) ? NaN : mean(iwres),
        "mh_acceptance"=>res.acceptance, "converged"=>res.converged,
        "s_prop"=>res.s_prop, "s_add"=>res.s_add,
        "residual_error_model"=>String(res.err_model), "sigma_npar"=>res.sigma_npar,
    )
end

# ── VPC coverage : fraction of observations inside the simulated 90% PI ──────
# Simulation-based check that the structural model describes the data: for each
# observation, simulate n_sim replicate values (population params + IIV eta + residual
# error), and test whether the observed value lies inside the [5%, 95%] simulated PI.
# A well-specified model covers ~`level` (0.90) of observations.
function vpc_coverage_g(subjects, m::PKStructModel, res::SAEMResultG, cm::CovModelG;
                        level::Float64=0.90, n_sim::Int=VPC_NSIM, seed::Int=2026)
    rng = MersenneTwister(seed)
    np = length(m.params)
    alpha = (1 - level) / 2
    inside = 0; total = 0
    for (i, subj) in enumerate(subjects)
        nobs = length(subj.y)
        nobs == 0 && continue
        eff = cm.K > 0 ? cov_effect_g(cm, res.betas, i, np) : zeros(np)
        base = res.raw_pop .+ eff
        sims = fill(NaN, n_sim, nobs)
        for s in 1:n_sim
            raw_i = base .+ sqrt.(max.(res.omega, 1e-12)) .* randn(rng, np)
            theta = [link_to_theta(raw_i[p], m.links[p]) for p in 1:np]
            yhat = safe_predict_model(m, theta, subj)
            any(!isfinite, yhat) && continue
            sd = sqrt.(max.(residual_var(yhat, res.s_add, res.s_prop), 1e-12))
            sims[s, :] = yhat .+ sd .* randn(rng, nobs)
        end
        for j in 1:nobs
            col = filter(isfinite, sims[:, j])
            length(col) < 20 && continue
            lo = quantile(col, alpha); hi = quantile(col, 1 - alpha)
            total += 1
            (lo <= subj.y[j] <= hi) && (inside += 1)
        end
    end
    return total == 0 ? NaN : inside / total
end

# ── M2a : screening blind ────────────────────────────────────────────────────

# Goodness-of-fit per-observation table: DV, population prediction PRED (η=0), individual prediction
# IPRED (η=MAP), IWRES=(DV−IPRED)/σ, population residual RES=DV−PRED. The raw material for the
# standard GOF panel (DV vs PRED/IPRED, IWRES vs TIME/PRED). Written for M0 and M_FINAL; plotted by
# scripts/pillar_b/gof_plots.py. BIC is not the sole criterion — these residual diagnostics are.
function write_gof_g(subjects, m::PKStructModel, res::SAEMResultG, cm::CovModelG, path::String)
    np = length(m.params); out = NamedTuple[]
    for (i, s) in enumerate(subjects)
        eff = cm.K > 0 ? cov_effect_g(cm, res.betas, i, np) : zeros(np)
        eta_i = i <= size(res.eta_map, 1) ? res.eta_map[i, :] : zeros(np)
        th_pop = [link_to_theta((res.raw_pop .+ eff)[p], m.links[p]) for p in 1:np]
        th_ind = [link_to_theta((res.raw_pop .+ eff .+ eta_i)[p], m.links[p]) for p in 1:np]
        yp = safe_predict_model(m, th_pop, s)
        yi = safe_predict_model(m, th_ind, s)
        for j in eachindex(s.y)
            (isfinite(yp[j]) && isfinite(yi[j])) || continue
            sd = sqrt(residual_var([yi[j]], res.s_add, res.s_prop)[1])
            push!(out, (ID=i, TIME=s.times[j], DV=s.y[j], PRED=yp[j], IPRED=yi[j],
                        IWRES=(s.y[j] - yi[j]) / sd, RES=s.y[j] - yp[j]))
        end
    end
    CSV.write(path, DataFrame(out))
    return length(out)
end

function screen_blind_g(subjects, rows, kept_ids, m::PKStructModel, res0::SAEMResultG, cand_cols;
                        opts, corr_threshold=0.15, dbic_threshold=2.0, rse_max=60.0)
    # 1) ATTRIBUTION par corrélation η(paramètre)↔covariable — le screen popPK standard, et sans
    # prior biologique la SEULE chose qui dit sur QUEL paramètre une covariable vit. On attribue
    # chaque covariable au(x) paramètre(s) avec lequel elle corrèle LE PLUS (dans 0.75× du max),
    # pas à celui que le BIC préférera ensuite (typiquement le V2 dégénéré, puits de variance).
    # Le BIC/RSE ne fait que CONFIRMER une attribution déjà justifiée par la corrélation.
    gated = NamedTuple[]
    for cov in cand_cols
        z, kind, _ = transform_covariate(col_as_float(rows, cov))
        std(z) < 1e-10 && continue
        cors = [(pi, par, std(res0.eta_map[:, pi]) < 1e-8 ? NaN :
                          (try cor(z, res0.eta_map[:, pi]) catch; NaN end))
                for (pi, par) in enumerate(m.params)]
        finite = [(pi, par, c) for (pi, par, c) in cors if isfinite(c)]
        isempty(finite) && continue
        cmax = maximum(abs(c) for (_, _, c) in finite)
        cmax < corr_threshold && continue                     # corrèle avec aucun paramètre → écarté
        for (pi, par, c) in finite
            (abs(c) >= corr_threshold && abs(c) >= 0.75 * cmax) || continue
            push!(gated, (cov=cov, par=par, kind=kind, corr=c))
        end
    end
    # 2) fits atomiques EN PARALLÈLE (indépendants)
    out = Vector{Any}(undef, length(gated))
    _foreach_maybe_threaded(length(gated)) do i
        g = gated[i]
        res, cm = fit_atomic_g(subjects, rows, kept_ids, m, res0, (g.cov, g.par); opts=opts)
        out[i] = res
    end
    rows_out = NamedTuple[]; selected = Tuple{String,String}[]
    for (i, g) in enumerate(gated)
        res = out[i]; res === nothing && continue
        dbic = res0.bic_marginal - res.bic_marginal
        rse_beta = length(res.rse) >= length(m.params)+1 ? res.rse[length(m.params)+1] : NaN
        keep = dbic > dbic_threshold && (!isfinite(rse_beta) || rse_beta < rse_max)
        keep && push!(selected, (g.cov, g.par))
        push!(rows_out, (effect="$(g.cov)->$(g.par)", covariate=g.cov, parameter=g.par, transform=g.kind,
            eta_corr=round(g.corr,digits=3), beta=round(res.betas[1],digits=4),
            delta_bic_vs_m0=round(dbic,digits=2),
            rse_beta_pct=isfinite(rse_beta) ? round(rse_beta,digits=1) : missing,
            decision=keep ? "SELECTED_BLIND" : (dbic>0 ? "WEAK" : "NOT_SUPPORTED")))
    end
    return DataFrame(rows_out), selected
end

# ── M2b : modules AppPU atomiques ────────────────────────────────────────────

function test_appu_g(subjects, rows, kept_ids, m::PKStructModel, res0::SAEMResultG, appu::Dict,
                     dataset_stem, outdir; opts, dbic_threshold=2.0, rse_max=60.0)
    cols = [string(c) for c in (isempty(rows) ? Symbol[] : propertynames(first(rows)))]
    mapping = resolve_appu_covariates_v021(appu, cols, dataset_stem, outdir)
    cands_df, candidates = build_appu_module_candidates_v021(appu, mapping, m.params, dataset_stem, outdir)
    rows_out = NamedTuple[]; selected = Tuple{String,String}[]
    covered = Set{String}()
    for r in eachrow(mapping)
        col = string(r.matched_column)
        (string(r.status) != "not_found" && !isempty(col)) && push!(covered, col)
    end
    # Collect non-testable modules for the Pillar C manifest
    not_testable = NamedTuple[]
    for r in eachrow(cands_df)
        status_str = string(r.status)
        startswith(status_str, "not_testable") || continue
        par = string(r.target_parameter); cov = string(r.canonical_covariate)
        reason = if status_str == "not_testable_missing_parameter"
            par == "F" ? "F_fixed_for_identifiability" : "missing_parameter_in_selected_structural_model"
        else
            "covariate_absent_from_dataset"
        end
        push!(not_testable, (module_id=string(r.module_id), raw_covariate=cov,
                              target_parameter=par, status="not_testable", reason=reason))
    end
    for c in sort(candidates, by=x->x.priority)
        eff = "$(c.effect[1])->$(c.effect[2])"
        beta_est = NaN; est_dbic = NaN; rse_beta = NaN
        if c.test_estimated_beta
            res, cm = fit_atomic_g(subjects, rows, kept_ids, m, res0, c.effect; opts=opts)
            if res !== nothing && cm.K == 1
                beta_est = res.betas[1]; est_dbic = (res0.bic_marginal - res.bic_marginal)
                rse_beta = length(res.rse) >= length(m.params)+1 ? res.rse[length(m.params)+1] : NaN
            end
        end
        dirc = _dir_consistency(beta_est, c.expected_direction)
        keep = isfinite(est_dbic) && est_dbic > dbic_threshold &&
               (!isfinite(rse_beta) || rse_beta < rse_max) && !startswith(dirc, "conflict")
        keep && push!(selected, c.effect)
        push!(rows_out, (module_id=c.module_id, effect=eff, covariate=c.covariate, parameter=c.parameter,
            expected_direction=c.expected_direction,
            beta_estimated=isfinite(beta_est) ? round(beta_est,digits=4) : missing,
            estimated_delta_bic_vs_m0=isfinite(est_dbic) ? round(est_dbic,digits=2) : missing,
            rse_beta_pct=isfinite(rse_beta) ? round(rse_beta,digits=1) : missing,
            direction_consistency=dirc,
            decision=keep ? "SELECTED_APPU_ESTIMATED" : (isfinite(est_dbic) && est_dbic>0 ? "WEAK" : "NOT_SUPPORTED")))
    end
    return DataFrame(rows_out), selected, covered, not_testable
end

# ── M3a : formes exactes — la FORME vient de A, β estimé par B, INTÉGRÉ ───────
# Renvoie les colonnes pré-calculées (offset, échelle log) + les tests.

function build_exact_candidates_g(subjects, rows, kept_ids, m::PKStructModel, res0::SAEMResultG, appu;
                                  opts, dbic_threshold=2.0, rse_max=60.0)
    rows_out = NamedTuple[]; extra_cols = Dict{String,Vector{Float64}}(); pairs = Tuple{String,String}[]
    rec(mid, eff, form, beta, dbic, rse, dec) = push!(rows_out, (
        module_id=mid, effect=eff, form=form, beta=beta,
        delta_bic_vs_m0=dbic, rse_beta_pct=rse, decision=dec))
    for mod in get(appu, "exact_formula_modules", Any[])
        mid = string(get(mod, "module_id", "")); form = string(get(mod, "formula", ""))
        par = string(get(mod, "target_parameter", ""))
        if !(par in m.params)
            rec(mid, "$par", form, missing, missing, missing, "NOT_TESTABLE_PARAM_ABSENT"); continue
        end
        z = compute_exact_offset(rows, form, mod)
        if z === nothing || std(z) < 1e-10
            rec(mid, "$par", form, missing, missing, missing, "NOT_TESTABLE_MISSING_COV"); continue
        end
        name = "EXACT_" * mid
        extra_cols[name] = z
        res, cm = fit_atomic_g(subjects, rows, kept_ids, m, res0, (name, par); opts=opts, extra_cols=extra_cols)
        res === nothing && (rec(mid, "$name->$par", form, missing, missing, missing, "FIT_FAILED"); continue)
        dbic = (res0.bic_marginal - res.bic_marginal)
        keep = dbic > dbic_threshold
        keep && push!(pairs, (name, par))
        rec(mid, "$name->$par", form, round(res.betas[1],digits=4), round(dbic,digits=2), missing,
            keep ? "SELECTED_EXACT_INTEGRATED" : "NOT_SUPPORTED")
    end
    return DataFrame(rows_out), extra_cols, pairs
end

# ── M_FINAL : sélection STEPWISE (forward + backward), gain BIC + garde-fou RSE ─
# Helper : fitte une combinaison et renvoie (res, dbic_vs_m0, max_rse) ; s_prop fixé.
function _fit_combo_g(subjects, rows, kept_ids, m, res0, pairs; opts, extra_cols)
    cm = build_covmodel_g(m, rows, kept_ids, pairs; extra_cols=extra_cols)
    cm.K == length(pairs) || return nothing, NaN, NaN, cm
    res = try
        _best_of_seeds(opts) do sopts   # min-over-restarts → matches M0's multistart → fair ΔBIC
            if _IOV_OCC[] !== nothing   # IOV-consistent ΔBIC: same IOV likelihood as the M0 reference
                stochastic_saem_iov_g(subjects, _IOV_OCC[], m, cm, res0.raw_pop, res0.omega, res0.s_add,
                                      res0.s_prop; opts=sopts, fix_s_prop=true, compute_se=false,
                                      anchor_raw=copy(res0.raw_pop), init_eta=res0.eta_map,
                                      init_omega_k=res0.omega_k, omega_floor_frac=0.3,
                                      err_model=res0.err_model)   # cov refit may shrink ω to 0.3·M0 (explains BSV) without collapsing
            else
                # iiv_mask hérité de la référence — cf. `_iiv_mask_of`.
                stochastic_saem_g(subjects, m, cm, res0.raw_pop, res0.omega, res0.s_add, res0.s_prop;
                                  opts=sopts, init_eta=res0.eta_map, fix_s_prop=true,
                                  anchor_raw=copy(res0.raw_pop), omega_floor_frac=0.3,
                                  err_model=res0.err_model, iiv_mask=_iiv_mask_of(res0))
            end
        end
    catch; nothing end   # keep base params near stable M0
    res === nothing && return nothing, NaN, NaN, cm
    dbic = res0.bic_marginal - res.bic_marginal
    sc = scorecard_g(subjects, m, res, cm; dbic=dbic)
    return res, dbic, sc["max_rse_pct"], cm
end

function forward_select_g(subjects, rows, kept_ids, m::PKStructModel, res0::SAEMResultG, candidate_pairs;
                          opts, extra_cols=Dict{String,Vector{Float64}}(),
                          min_bic_gain=2.0, rse_ceiling=75.0, label="", backward=true, max_pool=12,
                          priority=Set{Tuple{String,String}}(), priority_bonus=3.0, tie_tol=2.0,
                          beta_guard=3.5,
                          demote=Set{Tuple{String,String}}(), demote_malus=10.0,
                          prior_confirmed=Set{Tuple{String,String}}(), prior_min_gain=0.0,
                          target_rse_max=100.0)
    # M0 per-parameter identifiability (used to demote covariates loading onto a non-identified
    # target parameter — the root cause of spurious picks like ST->V1). Disabled (no gating) when
    # M0 standard errors are unavailable, so this never blocks all covariates.
    have_m0_rse = any(isfinite, res0.rse)
    cur_pairs = Tuple{String,String}[]; cur_res = res0; cur_dbic = 0.0
    trace = NamedTuple[]; trials = NamedTuple[]; ties = NamedTuple[]
    remaining = unique(candidate_pairs); step = 0
    # ── Plafond du pool : si trop de candidats, pré-classer par ΔBIC atomique
    # (1 fit/effet, parallèle) et garder les top-`max_pool` → évite l'explosion O(K²).
    if length(remaining) > max_pool
        rem = collect(remaining); db = fill(-Inf, length(rem))
        _foreach_maybe_threaded(length(rem)) do i
            res, dbic, _, _ = _fit_combo_g(subjects, rows, kept_ids, m, res0, [rem[i]]; opts=opts, extra_cols=extra_cols)
            db[i] = res === nothing ? -Inf : dbic
        end
        keep = sortperm(db, rev=true)[1:max_pool]
        remaining = rem[keep]
        println("[$label] pool réduit $(length(rem))→$max_pool (top ΔBIC atomique)")
    end
    improved = true
    # ── Phase FORWARD (candidats évalués EN PARALLÈLE multithread) ──
    while improved && !isempty(remaining)
        improved = false; step += 1
        # Chaque candidat est un fit SAEM indépendant → Threads.@threads.
        rem = collect(remaining); nrem = length(rem)
        out = Vector{Any}(undef, nrem)
        _foreach_maybe_threaded(nrem) do idx
            pair = rem[idx]
            res, dbic, mr, _ = _fit_combo_g(subjects, rows, kept_ids, m, res0, vcat(cur_pairs,[pair]); opts=opts, extra_cols=extra_cols)
            out[idx] = (pair=pair, res=res, dbic=dbic, mr=mr)
        end
        # Sélection : éligible si gain BIC > seuil ET RSE OK ; départage par gain
        # EFFECTIF = gain + bonus si l'effet est attribué par le Pilier A (biologie).
        # → quand la donnée ne tranche pas (ex. ST→KTR vs ST→V1), l'attribution A gagne.
        # Collect eligible candidates, then rank LEXICOGRAPHICALLY: primary key = BIC gain; the
        # biological prior is a TIE-BREAK only among candidates within `tie_tol` of the best gain
        # (so an unbounded spurious gain can no longer be beaten by a fixed additive bonus/malus,
        # nor can it win when it merely absorbs the misfit of a non-identified target parameter).
        eligible = NamedTuple[]
        for o in out
            o.res === nothing && continue
            gain = o.dbic - cur_dbic
            # Gate covariate β RSE, not the whole-model max RSE (a weak structural Q/V2 must not
            # block every covariate — structural identifiability is handled separately by bootstrap).
            np_m = length(m.params)
            brses = length(o.res.rse) > np_m ? o.res.rse[np_m+1:end] : Float64[]
            beta_rse = isempty(brses) ? NaN : maximum(brses)
            rse_ok = isempty(brses) || all(r -> !isfinite(r) || r < rse_ceiling, brses)
            # A β at the ±4 clamp is a degenerate effect absorbing misfit — reject regardless of gain.
            beta_ok = isempty(o.res.betas) || maximum(abs, o.res.betas) < beta_guard
            passes = rse_ok && beta_ok
            prio = o.pair in priority
            demoted = o.pair in demote
            # P1 — TARGET-PARAMETER IDENTIFIABILITY GATE: a covariate loading onto a target parameter
            # that M0 cannot identify (rse[par] > target_rse_max) almost always reflects structural
            # misfit, not biology (this is the ST->V1 pathology). Such a candidate is admissible only
            # if a biological prior supports it. Purely data-driven — no prior needed to fire.
            par_idx = findfirst(==(o.pair[2]), m.params)
            par_rse = (par_idx !== nothing && par_idx <= length(res0.rse)) ? res0.rse[par_idx] : NaN
            target_identified = !have_m0_rse || (isfinite(par_rse) && par_rse < target_rse_max)
            admissible = target_identified || prio || (o.pair in prior_confirmed)
            push!(trials, (pool=label, phase="forward", step=step,
                combination=join(["$(c)->$(p)" for (c,p) in vcat(cur_pairs,[o.pair])],"+"),
                candidate="$(o.pair[1])->$(o.pair[2])", delta_bic_vs_m0=round(o.dbic,digits=2),
                bic_gain=round(gain,digits=2), appu_priority=prio,
                max_rse_pct=isfinite(beta_rse) ? round(beta_rse,digits=1) : missing, passes_rse=passes))
            # HYBRID threshold: prior-confirmed pairs use a relaxed floor (relevance > raw
            # significance) but may NOT worsen BIC (prior_min_gain≥0); data-driven pairs need
            # gain>min_bic_gain (≈ SCM p<0.05).
            thr = (o.pair in prior_confirmed) ? prior_min_gain : min_bic_gain
            if passes && gain > thr && admissible
                push!(eligible, (pair=o.pair, res=o.res, dbic=o.dbic, gain=gain, prio=prio, demoted=demoted))
            end
        end
        best = nothing; best_res = nothing; best_dbic = cur_dbic
        if !isempty(eligible)
            maxgain = maximum(e.gain for e in eligible)
            band = filter(e -> (maxgain - e.gain) <= tie_tol, eligible)  # ΔBIC-equivalence band
            # In-band lexicographic preference: prior-supported > non-cross-domain > higher gain.
            sort!(band, by = e -> (e.prio ? 1 : 0, e.demoted ? 0 : 1, e.gain), rev=true)
            best = band[1].pair; best_res = band[1].res; best_dbic = band[1].dbic
        end
        if best !== nothing
            # Détection d'ÉGALITÉS non résolues : un concurrent au même niveau de
            # priorité, dont le gain est à `tie_tol` du meilleur → la donnée (BIC)
            # ne tranche pas et aucune biologie ne départage → on garde l'alternative.
            best_raw = best_dbic - cur_dbic; best_prio = best in priority
            for o in out
                (o.res === nothing || o.pair == best) && continue
                go = o.dbic - cur_dbic; po = o.pair in priority
                passes_o = !isfinite(o.mr) || o.mr < rse_ceiling
                if passes_o && go > min_bic_gain && (po == best_prio) && (best_raw - go) <= tie_tol
                    push!(ties, (step=step, chosen="$(best[1])->$(best[2])",
                                 alternative="$(o.pair[1])->$(o.pair[2])",
                                 chosen_pair=best, alt_pair=o.pair,
                                 gain_chosen=round(best_raw,digits=2), gain_alt=round(go,digits=2)))
                end
            end
            push!(cur_pairs, best); cur_res = best_res; cur_dbic = best_dbic
            filter!(p->p!=best, remaining); improved = true
            push!(trace, (phase="forward", added="$(best[1])->$(best[2])",
                          delta_bic_vs_m0=round(best_dbic,digits=2), n_effects=length(cur_pairs)))
        end
    end
    # ── Phase BACKWARD : retire un effet si sa suppression ne dégrade pas le BIC ─
    if backward
        pruned = true
        while pruned && length(cur_pairs) > 1
            pruned = false
            for pair in copy(cur_pairs)
                # A prior-confirmed effect is kept on relevance grounds even though removing it
                # would IMPROVE BIC (it was admitted under the relaxed floor) → never backward-prune it.
                pair in prior_confirmed && continue
                trial = filter(p->p!=pair, cur_pairs)
                res, dbic, mr, _ = _fit_combo_g(subjects, rows, kept_ids, m, res0, trial; opts=opts, extra_cols=extra_cols)
                res === nothing && continue
                # retirer si le BIC ne se dégrade quasiment pas (effet redondant)
                if dbic >= cur_dbic - min_bic_gain
                    push!(trials, (pool=label, phase="backward", step=0,
                        combination=join(["$(c)->$(p)" for (c,p) in trial],"+"),
                        candidate="remove:$(pair[1])->$(pair[2])", delta_bic_vs_m0=round(dbic,digits=2),
                        bic_gain=round(dbic-cur_dbic,digits=2), appu_priority=false,
                        max_rse_pct=isfinite(mr) ? round(mr,digits=1) : missing, passes_rse=true))
                    cur_pairs = trial; cur_res = res; cur_dbic = dbic; pruned = true
                    push!(trace, (phase="backward", added="removed:$(pair[1])->$(pair[2])",
                                  delta_bic_vs_m0=round(dbic,digits=2), n_effects=length(cur_pairs)))
                    break
                end
            end
        end
    end
    cm_final = build_covmodel_g(m, rows, kept_ids, cur_pairs; extra_cols=extra_cols)
    # ties = ex-aequo non résolus (chosen retenu dans cur_pairs, alternative équivalente).
    ties_final = filter(t -> t.chosen_pair in cur_pairs, ties)
    return cur_res, cm_final, cur_pairs, cur_dbic, DataFrame(trace), DataFrame(trials), ties_final
end
