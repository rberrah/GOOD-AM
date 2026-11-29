# ─────────────────────────────────────────────────────────────────────────────
# pk_engine.jl — Moteur SAEM CONFIGURABLE pour le Pilier B
#
# Forké de stage6_v019.jl (qui reste figé, non modifié) pour permettre :
#   1. plusieurs modèles structuraux (1-cmt linéaire, 2-cmt) → découverte de la
#      structure en partant du plus simple ;
#   2. F borné dans [0,1] via un lien logistique (corrige la confusion F/CL/V) ;
#   3. liens par paramètre : :log (exp, positif) ou :unit (logistique, 0..1).
#
# Suppose que stage6_v019.jl est déjà inclus (réutilise Subject, load_subjects,
# transform_covariate, col_as_float, robust_optimize, residual_var,
# SAEMOptions, default_saem_options, as_float, ensure_dir).
# ─────────────────────────────────────────────────────────────────────────────

using LinearAlgebra, Statistics, Random, Printf

# ── Liens de paramètres ──────────────────────────────────────────────────────
_logit(p) = log(p / (1 - p))
_logistic(x) = 1 / (1 + exp(-x))

# raw (espace non contraint) → theta (échelle naturelle), par lien.
@inline function link_to_theta(raw::Float64, link::Symbol)
    link === :unit ? _logistic(raw) : exp(raw)
end
@inline function theta_to_link(val::Float64, link::Symbol)
    link === :unit ? _logit(clamp(val, 1e-4, 1 - 1e-4)) : log(max(val, 1e-9))
end

# Weak Gaussian prior weight (log-link space) toward the data-derived anchor, added to the SAEM M-step
# objective (MAP / Bayesian-SAEM). Model-AGNOSTIC stabiliser: negligible for data-identified params
# (likelihood curvature ≫ λ), but holds NON-identifiable params (flat likelihood, e.g. 2-cmt V1 on
# steady-state/trough data) at the physiological init instead of collapsing — replaces the fragile
# hard ±2 clamp with a soft prior that self-adapts per parameter. σ≈1.4 (factor ~4 at 1 SD).
const _PRIOR_LAMBDA = 0.4

# Token variance for a parameter whose IIV has been switched off. Not an estimate: it only keeps the
# η prior finite while the η itself is pinned at 0 by a zero-width proposal.
const _IIV_OFF_VAR = 1e-8
# Seuil au-dessus duquel un ω compte comme une VRAIE variabilité inter-individuelle. Les paramètres
# masqués portent exactement `_IIV_OFF_VAR` ; la marge (×2) absorbe un éventuel plancher appliqué en
# aval. Un ω légitime en dessous vaudrait un écart-type < 1,5e-4, soit une variabilité nulle en
# pratique. Utilisé par le prior (E11) et par `_iiv_mask_of` (stages.jl), qui doivent lire le MÊME
# masque — sinon un paramètre serait « actif » pour l'un et « masqué » pour l'autre.
const _IIV_PRIOR_MIN = 2 * _IIV_OFF_VAR

# Paired-protocol switch for the in-loop σ M-step (docs/PILLAR_B_AUDIT §6.2 documents that estimating
# σ in-loop was tried once before and reverted for blowing up CL). Setting this false reproduces the
# pre-660fd11 behaviour — σ frozen at its init — with EVERYTHING else identical, which is what makes
# the A/B genuinely paired. Never flip it outside the protocol.
const _INLOOP_SIGMA = Ref(true)

# ── Modèles structuraux ──────────────────────────────────────────────────────

"""1-cmt oral, absorption 1er ordre (KA), élimination linéaire, état d'équilibre."""
function predict_1cmt_oral(theta, times, dose, ii; n_ss::Int=20)
    ka, cl, v, f = max.(Float64.(theta), 1e-9)
    ke = cl / v
    A = [-ka 0.0; ka -ke]
    E = eigen(A); w = E.values; Vm = E.vectors; Vinv = inv(Vm)
    x0 = ComplexF64[f * dose, 0.0]
    c = Vinv * x0
    ks = collect(0:n_ss-1)
    geom = [sum(exp.(wm .* ii .* ks)) for wm in w]
    coef = Vm[2, :] .* c .* geom
    y = zeros(Float64, length(times))
    for (it, t) in enumerate(times)
        y[it] = max(real(sum(exp.(w .* t) .* coef)) / v, 1e-12)
    end
    return y
end

"""2-cmt oral, absorption 1er ordre (KA) — réutilise predict_ss du moteur v0.19
   (mêmes positions de paramètres : [KA,CL,Q,V1,V2,F])."""
predict_2cmt_oral(theta, times, dose, ii; n_ss::Int=20) = predict_ss(theta, times, dose, ii; n_ss=n_ss)

# Prédiction à l'état d'équilibre pour un système linéaire général dx/dt = A·x,
# dose (×F) injectée dans l'état 1, observation = état `central_idx` / Vc.
function predict_ss_linear(A::Matrix{Float64}, central_idx::Int, Vc::Float64,
                           f_dose::Float64, times, ii; n_ss::Int=20)
    E = eigen(A); w = E.values; Vm = E.vectors; Vinv = inv(Vm)
    n = size(A, 1)
    x0 = zeros(ComplexF64, n); x0[1] = f_dose
    c = Vinv * x0
    ks = collect(0:n_ss-1)
    geom = [sum(exp.(wm .* ii .* ks)) for wm in w]
    coef = Vm[central_idx, :] .* c .* geom
    y = zeros(Float64, length(times))
    for (it, t) in enumerate(times)
        y[it] = max(real(sum(exp.(w .* t) .* coef)) / Vc, 1e-12)
    end
    return y
end

"""1-cmt BOLUS IV, élimination linéaire. params=[CL,V].
   La dose entre directement dans le central (état 1) : aucune phase d'absorption."""
function predict_1cmt_iv(theta, times, dose, ii; n_ss::Int=20)
    cl, v = max.(Float64.(theta), 1e-9)
    A = fill(-cl / v, 1, 1)
    return predict_ss_linear(A, 1, v, dose, times, ii; n_ss=n_ss)
end

"""2-cmt BOLUS IV, élimination linéaire. params=[CL,Q,V1,V2]. États : central(1), périph(2)."""
function predict_2cmt_iv(theta, times, dose, ii; n_ss::Int=20)
    cl, q, v1, v2 = max.(Float64.(theta), 1e-9)
    k10 = cl/v1; k12 = q/v1; k21 = q/v2
    A = zeros(2, 2)
    A[1,1] = -(k10 + k12); A[1,2] = k21
    A[2,1] = k12;          A[2,2] = -k21
    return predict_ss_linear(A, 1, v1, dose, times, ii; n_ss=n_ss)
end

"""1-cmt BOLUS IV, élimination MICHAELIS-MENTEN. params=[Vmax,Km,V]. État : central(1).

⚠️ **CES DEUX STRUCTURES ÉTAIENT NOMMÉES PAR M1 ET N'EXISTAIENT PAS.** Mesuré le 2026-09-26 :
`m1_propose.jl` construit le treillis intraveineux `["1cmt_iv", "2cmt_iv", "1cmt_iv_mm",
"2cmt_iv_mm"]`, `pk_axes_from_name("1cmt_iv_mm")` s'analyse correctement — le NOYAU sait composer ce
modèle — mais `PK_MODELS` ne contenait pas le nom. `structure_available` le rejetait donc avec
« absente de PK_MODELS », un motif de DÉFAUT DE CODE affiché comme une propriété de la donnée, et
**aucune structure saturable n'était atteignable sur un jeu IV**. Cela concerne directement la
tobramycine (IV, où M8 crie `nonlinear_signal`) et la vancomycine.
`LATTICE_16` avait son garde-fou de cohérence ; le treillis IV n'en avait pas. Il en a un maintenant
(`LATTICE_IV`, plus bas)."""
function predict_1cmt_iv_mm(theta, times, dose, ii; n_ss::Int=20)
    vmax, km, v = max.(Float64.(theta), 1e-9)
    f! = function(dy, y)
        @inbounds begin
            cc = y[1]/v
            dy[1] = -vmax*cc/(km+cc)
        end
        return nothing
    end
    return predict_ss_ode(f!, 1, 1, v, dose, times, ii)
end

"""2-cmt BOLUS IV, élimination MICHAELIS-MENTEN. params=[Vmax,Km,Q,V1,V2]. Voir `predict_1cmt_iv_mm`
pour la raison de son absence jusqu'au 2026-09-26."""
function predict_2cmt_iv_mm(theta, times, dose, ii; n_ss::Int=20)
    vmax, km, q, v1, v2 = max.(Float64.(theta), 1e-9)
    k12 = q/v1; k21 = q/v2
    f! = function(dy, y)
        @inbounds begin
            cc = y[1]/v1
            dy[1] = -vmax*cc/(km+cc) - k12*y[1] + k21*y[2]
            dy[2] = k12*y[1] - k21*y[2]
        end
        return nothing
    end
    return predict_ss_ode(f!, 2, 1, v1, dose, times, ii)
end

# Longueur de la chaîne de transit : nombre de transferts à taux ktr avant le central, la dose
# entrant dans le premier compartiment — donc `MTT = n / ktr`. Un « dépôt + 3 transits » vaut n = 4,
# un dépôt vidé au taux ktr étant un compartiment de transit. Pour un MÊME MTT, un ktr estimé sur
# une chaîne de 3 vaut 3/4 de celui estimé sur une chaîne de 4 (constat du couloir O, 2026-10-01).
# Le défaut reste 3 ; `PKDT_B_N_TRANSIT` le règle, et le même bouton sert au noyau SaemUDE.
# ⚠️ `n` COMPARTIMENTS **ET** `n` TRANSFERTS À KTR, PARCE QU'IL N'Y A PAS DE DÉPÔT — et ce
# commentaire disait seulement « nombre de compartiments de transit », ce qui invite à la lecture
# INVERSE dès qu'on le compare à un article. `predict_ss_linear` pose `x0[1] = f_dose` : la dose
# entre DIRECTEMENT dans transit1. La convention de Savic, celle des publications, intercale un
# DÉPÔT avant la chaîne, donc ses `n` compartiments de transit font `n + 1` transferts.
#   Woillard 2011 (« Erlang absorption with three transit compartments ») = 3 compartiments
#   derrière un dépôt = QUATRE transferts à Ktr = `PKDT_B_N_TRANSIT = 4` chez nous.
# LE DÉFAUT CI-DESSOUS N'EST DONC PAS LE MODÈLE PUBLIÉ. Mesuré, et non relu : le temps d'absorption
# moyen rendu par le moteur vaut `n/ktr` exactement, pour n = 1..5, sur le 1-cmt comme sur le 2-cmt
# (`test/longueur_chaine_transit.jl`, job 1702027). Une mesure nlmixr2 indépendante le confirme —
# OFV 6225,1 à 4 transferts contre 6320,7 à 3, à nombre de paramètres égal.
# Un dépôt ajouté un jour ferait sortir `n + 1` du témoin, et il échouerait : c'est la garde, et
# elle vaut mieux que la phrase ci-dessus, qui était vraie de nos états et fausse de la convention.
const N_TRANSIT = 3  # n COMPARTIMENTS = n TRANSFERTS (pas de dépôt) ; voir l'avertissement ci-dessus

function n_transit_pk()
    v = get(ENV, "PKDT_B_N_TRANSIT", "")
    isempty(v) && return N_TRANSIT
    n = tryparse(Int, strip(v))
    n === nothing && error("PKDT_B_N_TRANSIT = « $v » n'est pas un entier")
    (1 <= n <= 12) || error("PKDT_B_N_TRANSIT = $n hors de [1, 12]")
    return n
end

"""2-cmt avec absorption par TRANSIT (3 cmts), F fixé=1. params=[KTR,CL,Q,V1,V2]."""
# Lève la dégénérescence de la chaîne de transit (valeur propre -ktr multiple →
# matrice défective non diagonalisable) par une perturbation infime des taux,
# ce qui rend l'approche par décomposition propre valide (erreur ~1e-3).
_ktr_chain(ktr, nt) = [ktr * (1 + 1e-3 * (j - 1)) for j in 1:nt]

function predict_2cmt_transit_Ffix(theta, times, dose, ii; n_ss::Int=20,
                                   nt::Int=n_transit_pk())
    ktr, cl, q, v1, v2 = max.(Float64.(theta), 1e-9)
    k10 = cl/v1; k12 = q/v1; k21 = q/v2
    n = nt + 2; cidx = nt + 1   # états: transit1..nt, central, périph
    kc = _ktr_chain(ktr, nt)
    A = zeros(n, n)
    A[1,1] = -kc[1]
    for j in 2:nt; A[j, j-1] = kc[j-1]; A[j, j] = -kc[j]; end
    A[cidx, nt] = kc[nt]; A[cidx, cidx] = -(k10 + k12); A[cidx, cidx+1] = k21
    A[cidx+1, cidx] = k12; A[cidx+1, cidx+1] = -k21
    return predict_ss_linear(A, cidx, v1, dose, times, ii; n_ss=n_ss)
end

"""1-cmt avec absorption par TRANSIT (3 cmts), F fixé=1. params=[KTR,CL,V]."""
function predict_1cmt_transit_Ffix(theta, times, dose, ii; n_ss::Int=20,
                                   nt::Int=n_transit_pk())
    ktr, cl, v = max.(Float64.(theta), 1e-9)
    k10 = cl/v; n = nt + 1; cidx = nt + 1
    kc = _ktr_chain(ktr, nt)
    A = zeros(n, n)
    A[1,1] = -kc[1]
    for j in 2:nt; A[j, j-1] = kc[j-1]; A[j, j] = -kc[j]; end
    A[cidx, nt] = kc[nt]; A[cidx, cidx] = -k10
    return predict_ss_linear(A, cidx, v, dose, times, ii; n_ss=n_ss)
end

# ── Intégration ODE à l'état d'équilibre (pour flux non linéaires, ex. MM) ────
# E7 : la version précédente allouait 8 tableaux par pas de RK4 (les 4 étages + les 4 arguments
# d'étage), plus 1 pour le clamp de l'appelant — ~720 B et 9 allocations par pas, soit ~375 ko pour
# un seul predict 2-cmt MM. Les modèles à ODE sortaient 14× plus lents que les analytiques.
#
# Buffers réutilisés, RHS en place, et RK4 déroulé À L'IDENTIQUE : les expressions ci-dessous
# reproduisent terme à terme le broadcast d'origine (`y .+ (dt/2).*k1`, puis
# `y .+ (dt/6).*(k1 .+ 2 .*k2 .+ 2 .*k3 .+ k4)`), associativité comprise, donc les résultats sont
# BIT-À-BIT identiques — vérifié sur une grille de 81 thêta (test/ode_fastpath.jl).
#
# `RK4Work` est alloué UNE FOIS PAR APPEL de predict, jamais au niveau module : un buffer global
# serait une course de données dès que le pipeline tourne en `julia -t auto`.
struct RK4Work
    k1::Vector{Float64}; k2::Vector{Float64}; k3::Vector{Float64}
    k4::Vector{Float64}; yt::Vector{Float64}
end
RK4Work(n::Int) = RK4Work(zeros(n), zeros(n), zeros(n), zeros(n), zeros(n))

# `where {F}` force une spécialisation par RHS. Sans lui Julia ne spécialise pas sur un argument
# fonction simplement transmis et re-boxe la fermeture à chaque pas (64 B/pas mesurés) : à soi seul
# ce paramètre fait passer le gain de 3,66× à 5,94×.
# `args...` transporte le temps pour l'intégrateur à perfusion (`f!(dy, y, t)`) sans qu'une
# fermeture soit reconstruite à chaque pas ; c'est un tuple de Float64, donc sur la pile.
@inline function _rk4!(f!::F, y::Vector{Float64}, dt::Float64, w::RK4Work, args...) where {F}
    k1, k2, k3, k4, yt = w.k1, w.k2, w.k3, w.k4, w.yt
    n = length(y); h2 = dt / 2; h6 = dt / 6
    f!(k1, y, args...)
    @inbounds for i in 1:n; yt[i] = y[i] + h2 * k1[i]; end
    f!(k2, yt, args...)
    @inbounds for i in 1:n; yt[i] = y[i] + h2 * k2[i]; end
    f!(k3, yt, args...)
    @inbounds for i in 1:n; yt[i] = y[i] + dt * k3[i]; end
    f!(k4, yt, args...)
    # Le clamp à 0 était appliqué par chacun des trois appelants ; il est intégré ici pour que le
    # pas reste une seule écriture en place (mêmes valeurs qu'avant).
    @inbounds for i in 1:n
        y[i] = max(y[i] + h6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]), 0.0)
    end
    return y
end

"""Portée d'intégration et nombre de cycles, selon le RÉGIME DE DOSE. (E10(b))

`_dosing_regime` (base_utils.jl) code la DOSE UNIQUE par une sentinelle `ii = 1e6` — l'intervalle
n'y sert qu'à mettre à l'échelle une accumulation qui n'a pas lieu. Mais les intégrateurs à
l'équilibre dimensionnent leur pas sur l'intervalle : `dt = ii/nstep` donne alors **≈ 20 000 h**,
avec deux conséquences mesurées :
  · `predict_ss_ode` : le RK4 diverge sur un système où ka ≈ 1/h ;
  · `predict_ss_ode_infusion` : la porte `t < DUR` (DUR de quelques heures) ne se déclenche JAMAIS,
    donc la perfusion d'ordre zéro n'a jamais lieu et le profil sort **PLAT**. C'est ce qui rendait
    les 4 structures `zero_*` inutilisables en dose unique alors qu'elles sont correctes à
    l'équilibre — vérifié sur théophylline (plates) contre `sim_2cmt_fo`, ii=12 (correctes).

En dose unique, on intègre **une seule dose sur l'horizon réellement observé**, sans cyclage.
Renvoie `(portée, cycles, dose_unique)`."""
# ⚠️ CE CHEMIN N'EST PAS CELUI DE L'OBJECTIF SAEM, et un bouton posé ici ne le mesure pas.
# Mesuré le 2026-11-10 (job 1750448) : un `nstep` réglable de 24 à 384 a rendu le MÊME OFV AU BIT
# (367.8991385970185, quatre bras), parce que `engine_fit(SaemUDEEngine(), …)` intègre dans le
# NOYAU (`engines/saem_ude_julia/src/SaemUDE.jl`, `_advance!`/`_advance_dynamic!`), dont le pas vient
# de l'option `dt_max` (`adapter.jl:756`, `PKDT_B_DT_MAX`, défaut 0,05). `predict_ss_ode` sert le
# criblage de candidats, la NCA et `safe_predict_model` — pas la vraisemblance marginale. Le bouton
# a donc été retiré après la mesure plutôt que laissé inerte dans l'engin canonique.
#
# Reste vrai et non corrigé : les prédicteurs MM ACCEPTENT `n_ss` et le LAISSENT TOMBER
# (`predict_2cmt_fo_mm_Ffix` appelle `predict_ss_ode` sans le transmettre), là où les linéaires font
# `predict_ss_linear(…; n_ss=n_ss)`. Item à traiter avec un contrôle apparié, pas en passant.
@inline function _integration_span(times, ii::Float64, n_cyc::Int)
    horizon = isempty(times) ? ii : maximum(times)
    if ii > 100 * max(horizon, 1e-9)
        return (max(horizon, 1e-9), 1, true)
    end
    return (ii, n_cyc, false)
end

"""Intègre dx/dt = f(x) en régime de dose répétée (bolus dans l'état 1 à chaque
intervalle) jusqu'à l'état d'équilibre, puis renvoie conc(times) = x[cidx]/Vc."""
function predict_ss_ode(f!::F, n::Int, cidx::Int, Vc::Float64, fdose::Float64, times, ii;
                        n_cyc::Int=40, nstep::Int=24, tol::Float64=1e-3) where {F}
    # Cyclage ADAPTATIF jusqu'à l'équilibre. Un n_cyc fixe était faux à deux titres pour l'élimination
    # MICHAELIS-MENTEN : (a) 6 cycles ne suffisent pas dans le régime faisable (22,9 % d'erreur à
    # débit/Vmax = 0,71 ; le linéaire, lui, converge dès 6) ; (b) quand le DÉBIT DE DOSE ≥ Vmax il
    # n'existe AUCUN état d'équilibre — le produit s'accumule sans borne — et l'ancien code renvoyait
    # malgré tout un profil « à l'équilibre » silencieusement faux. On renvoie NaN dans ce cas :
    # safe_predict_model le rejette, donc le SAEM évite cette région infaisable au lieu de s'y ajuster.
    span, ncyc, single = _integration_span(times, Float64(ii), n_cyc)
    y = zeros(n); dt = span / nstep; w = RK4Work(n)
    converged = single      # dose unique : rien à faire converger, une seule dose est intégrée
    for cyc in 1:(single ? 0 : ncyc)
        prev = y[cidx]
        y[1] += fdose
        for _ in 1:nstep; _rk4!(f!, y, dt, w); end
        if cyc > 2 && abs(y[cidx] - prev) <= tol * max(abs(y[cidx]), 1e-9)
            converged = true; break
        end
    end
    converged || return fill(NaN, length(times))
    # dernier cycle : on enregistre la trajectoire de l'intervalle à l'équilibre (t=0 = APRÈS la dose)
    y[1] += fdose
    traj_t = Vector{Float64}(undef, nstep + 1); traj_c = Vector{Float64}(undef, nstep + 1)
    traj_t[1] = 0.0; traj_c[1] = max(y[cidx]/Vc, 1e-12)
    for s in 1:nstep
        _rk4!(f!, y, dt, w)
        traj_t[s+1] = s*dt; traj_c[s+1] = max(y[cidx]/Vc, 1e-12)
    end
    out = zeros(length(times))
    for (i, t) in enumerate(times)
        # dose unique : le temps est ABSOLU depuis la dose, pas replié sur un intervalle.
        tt = single ? t : mod(t, ii)
        idx = clamp(searchsortedfirst(traj_t, tt), 2, length(traj_t))
        t0, t1 = traj_t[idx-1], traj_t[idx]; c0, c1 = traj_c[idx-1], traj_c[idx]
        out[i] = t1 > t0 ? c0 + (c1-c0)*(tt-t0)/(t1-t0) : c1
    end
    return out
end

"""2-cmt, absorption 1er ordre, élimination MICHAELIS-MENTEN (réinjection UDE),
   F fixé=1. params=[KA,Vmax,Km,Q,V1,V2]. CL_apparent ≈ Vmax/Km à basse conc."""
function predict_2cmt_fo_mm_Ffix(theta, times, dose, ii; n_ss::Int=20)
    ka, vmax, km, q, v1, v2 = max.(Float64.(theta), 1e-9)
    k12 = q/v1; k21 = q/v2
    f! = function(dy, y)
        @inbounds begin
            cc = y[2]/v1
            elim = vmax*cc/(km+cc)
            dy[1] = -ka*y[1]
            dy[2] = ka*y[1] - elim - k12*y[2] + k21*y[3]
            dy[3] = k12*y[2] - k21*y[3]
        end
        return nothing
    end
    return predict_ss_ode(f!, 3, 2, v1, dose, times, ii)
end

"""1-cmt, absorption 1er ordre, élimination MICHAELIS-MENTEN. params=[KA,Vmax,Km,V]."""
function predict_1cmt_fo_mm_Ffix(theta, times, dose, ii; n_ss::Int=20)
    ka, vmax, km, v = max.(Float64.(theta), 1e-9)
    f! = function(dy, y)
        @inbounds begin
            cc = y[2]/v
            dy[1] = -ka*y[1]
            dy[2] = ka*y[1] - vmax*cc/(km+cc)
        end
        return nothing
    end
    return predict_ss_ode(f!, 2, 2, v, dose, times, ii)
end

struct PKStructModel
    name::String
    params::Vector{String}
    links::Vector{Symbol}
    predict::Function
end

# Variantes F FIXÉ = 1 (F retiré des paramètres estimés) : standard pharmacométrique
# pour données orales à l'équilibre où F n'est pas identifiable (confusion F/CL/V).
# CL et V deviennent identifiables. predict reçoit theta SANS F → on ajoute F=1.
predict_1cmt_oral_Ffix(theta, times, dose, ii; n_ss::Int=20) =
    predict_1cmt_oral(vcat(Float64.(theta), 1.0), times, dose, ii; n_ss=n_ss)
predict_2cmt_oral_Ffix(theta, times, dose, ii; n_ss::Int=20) =
    predict_2cmt_oral(vcat(Float64.(theta), 1.0), times, dose, ii; n_ss=n_ss)

# ── TREILLIS STRUCTUREL COMPLET (16) ─────────────────────────────────────────
# absorption {fo, lag, transit, zero} × distribution {1cmt, 2cmt} × élimination {linear, mm}.
# Reproduit le treillis canonique de structural_discovery/phase2_structural (config.all_structures)
# sur lequel la politique de réparation XGBoost a été entraînée : sans ces structures la politique ne
# peut pas PROPOSER la réparation qu'elle a apprise (c'est pourquoi les jeux MM ne pouvaient pas être
# ajustés — la bonne réponse n'était pas dans l'espace de recherche).

# LAG : à l'état d'équilibre un temps de latence décale simplement le profil DANS l'intervalle, donc
# le repliage `mod(·, ii)` est correct — un point situé avant la latence appartient à la fin de
# l'intervalle précédent.
#
# ⚠️ E10(c) — EN DOSE UNIQUE ce repliage est FAUX. `_dosing_regime` code alors `ii = 1e6`, et pour
# `t < TLAG` on obtenait `mod(t − TLAG, 1e6) ≈ 999 999,75` : un temps aberrant.
# Deux conséquences très différentes, et c'est ce qui rendait le défaut difficile à voir :
#   · sur les modèles lag LINÉAIRES, la solution analytique à t ≈ 1e6 vaut ≈ 0 — c'est-à-dire la
#     bonne réponse avant la latence. Ils marchaient donc PAR ACCIDENT ;
#   · sur lag + Michaelis-Menten, les temps décalés atteignent ≈ 1e6, ce qui fait croire à
#     `_integration_span` que l'horizon observé vaut 1e6 : le régime « dose unique » n'est plus
#     détecté, `dt = 1e6/24`, et le RK4 diverge. D'où les 2 structures `lag_mm` en NaN alors que les
#     14 autres passaient.
# En dose unique, un temps antérieur à la latence vaut donc 0 (le produit n'est pas encore absorbé).
# ⚠️ E10(d) — `n_ss` DOIT ÊTRE CONSULTÉ, pas seulement `ii`.
# La version précédente déduisait le régime du seul `ii` (`ii > 100·horizon`). Or un appel
# parfaitement licite — `safe_predict_model(..., ii=24.0, n_ss=1)`, c'est-à-dire UNE dose avec un
# intervalle nominal renseigné — tombait alors dans la branche `mod(t − TLAG, ii)`, celle de l'état
# d'équilibre. Conséquence mesurée le 2026-08-02 (TLAG=0,8 h, ii=24 h) : à t=0,1 h la concentration
# valait 0,214 au lieu de 0 — la queue d'une dose précédente QUI N'EXISTE PAS.
# Le prix en a été payé ailleurs : le banc de récupération simulait avec ce chemin puis ajustait
# avec saemude (qui prédit correctement zéro avant la latence), ce qui faisait apparaître un faux
# biais de −27 à −90 % sur KA et TLAG et m'a fait suspecter l'estimateur à tort.
# `n_ss` est disponible chez tous les appelants : on le consulte.
@inline function _lag_shift(times, tlag, ii, n_ss::Int)
    horizon = isempty(times) ? ii : maximum(times)
    single = n_ss <= 1 || ii <= 0 || ii > 100 * max(horizon, 1e-9)
    return single ? [max(t - tlag, 0.0) for t in times] : [mod(t - tlag, ii) for t in times]
end

"""1-cmt absorption 1er ordre + LAG, élimination linéaire. params=[KA,TLAG,CL,V]."""
predict_1cmt_lag_Ffix(theta, times, dose, ii; n_ss::Int=20) =
    predict_1cmt_oral_Ffix(Float64[theta[1], theta[3], theta[4]],
                           _lag_shift(times, max(Float64(theta[2]), 0.0), ii, n_ss), dose, ii; n_ss=n_ss)
"""2-cmt absorption 1er ordre + LAG, élimination linéaire. params=[KA,TLAG,CL,Q,V1,V2]."""
predict_2cmt_lag_Ffix(theta, times, dose, ii; n_ss::Int=20) =
    predict_2cmt_oral_Ffix(Float64[theta[1], theta[3], theta[4], theta[5], theta[6]],
                           _lag_shift(times, max(Float64(theta[2]), 0.0), ii, n_ss), dose, ii; n_ss=n_ss)
"""1-cmt LAG + élimination MM. params=[KA,TLAG,Vmax,Km,V]."""
predict_1cmt_lag_mm_Ffix(theta, times, dose, ii; n_ss::Int=20) =
    predict_1cmt_fo_mm_Ffix(Float64[theta[1], theta[3], theta[4], theta[5]],
                            _lag_shift(times, max(Float64(theta[2]), 0.0), ii, n_ss), dose, ii; n_ss=n_ss)
"""2-cmt LAG + élimination MM. params=[KA,TLAG,Vmax,Km,Q,V1,V2]."""
predict_2cmt_lag_mm_Ffix(theta, times, dose, ii; n_ss::Int=20) =
    predict_2cmt_fo_mm_Ffix(Float64[theta[1], theta[3], theta[4], theta[5], theta[6], theta[7]],
                            _lag_shift(times, max(Float64(theta[2]), 0.0), ii, n_ss), dose, ii; n_ss=n_ss)

"""1-cmt absorption TRANSIT + élimination MM. params=[KTR,Vmax,Km,V]."""
function predict_1cmt_transit_mm_Ffix(theta, times, dose, ii; n_ss::Int=20,
                                      nt::Int=n_transit_pk())
    ktr, vmax, km, v = max.(Float64.(theta), 1e-9)
    kc = _ktr_chain(ktr, nt); n = nt + 1
    # dy est entièrement réécrit (indices 1, 2:nt, n = 1:n) — aucun besoin de le remettre à zéro.
    f! = function(dy, y)
        @inbounds begin
            dy[1] = -kc[1]*y[1]
            for j in 2:nt; dy[j] = kc[j-1]*y[j-1] - kc[j]*y[j]; end
            cc = y[n]/v
            dy[n] = kc[nt]*y[nt] - vmax*cc/(km+cc)
        end
        return nothing
    end
    return predict_ss_ode(f!, n, n, v, dose, times, ii)
end

"""2-cmt absorption TRANSIT + élimination MM. params=[KTR,Vmax,Km,Q,V1,V2]."""
function predict_2cmt_transit_mm_Ffix(theta, times, dose, ii; n_ss::Int=20,
                                      nt::Int=n_transit_pk())
    ktr, vmax, km, q, v1, v2 = max.(Float64.(theta), 1e-9)
    kc = _ktr_chain(ktr, nt); cidx = nt + 1; n = nt + 2
    k12 = q/v1; k21 = q/v2
    # dy est entièrement réécrit (1, 2:nt, cidx, cidx+1 = 1:n) — pas de remise à zéro nécessaire.
    f! = function(dy, y)
        @inbounds begin
            dy[1] = -kc[1]*y[1]
            for j in 2:nt; dy[j] = kc[j-1]*y[j-1] - kc[j]*y[j]; end
            cc = y[cidx]/v1
            dy[cidx] = kc[nt]*y[nt] - vmax*cc/(km+cc) - k12*y[cidx] + k21*y[cidx+1]
            dy[cidx+1] = k12*y[cidx] - k21*y[cidx+1]
        end
        return nothing
    end
    return predict_ss_ode(f!, n, cidx, v1, dose, times, ii)
end

"""Intègre dx/dt = f(x, t) en dose répétée où l'ENTRÉE est portée par f (pas de bolus) — requis pour
l'absorption d'ordre ZÉRO (perfusion de durée DUR dans le compartiment central)."""
function predict_ss_ode_infusion(f!::F, n::Int, cidx::Int, Vc::Float64, times, ii;
                                 n_cyc::Int=6, nstep::Int=48) where {F}
    span, ncyc, single = _integration_span(times, Float64(ii), n_cyc)
    y = zeros(n); dt = span / nstep; w = RK4Work(n)
    traj_t = Vector{Float64}(undef, nstep + 1); traj_c = Vector{Float64}(undef, nstep + 1)
    for cyc in 1:ncyc
        tcur = 0.0
        if cyc == ncyc
            traj_t[1] = 0.0; traj_c[1] = max(y[cidx]/Vc, 1e-12)
        end
        for s in 1:nstep
            tmid = tcur + dt/2                       # entrée évaluée au milieu du pas (2e ordre)
            # La RHS porte le temps elle-même : l'ancienne fermeture `u -> f(u, tmid)` était
            # reconstruite à CHAQUE pas juste pour injecter tmid dans une interface sans temps.
            _rk4!(f!, y, dt, w, tmid)
            tcur += dt
            if cyc == ncyc
                traj_t[s+1] = tcur; traj_c[s+1] = max(y[cidx]/Vc, 1e-12)
            end
        end
    end
    out = zeros(length(times))
    for (i, t) in enumerate(times)
        tt = single ? t : mod(t, ii)
        idx = clamp(searchsortedfirst(traj_t, tt), 2, length(traj_t))
        t0, t1 = traj_t[idx-1], traj_t[idx]; c0, c1 = traj_c[idx-1], traj_c[idx]
        out[i] = t1 > t0 ? c0 + (c1-c0)*(tt-t0)/(t1-t0) : c1
    end
    return out
end

_zero_rate(dur, dose, ii) = (d = min(max(dur, 1e-6), max(ii, 1e-6)); (dose / d, d))

"""1-cmt absorption ZÉRO (perfusion DUR), élimination linéaire. params=[DUR,CL,V]."""
function predict_1cmt_zero_Ffix(theta, times, dose, ii; n_ss::Int=20)
    dur, cl, v = max.(Float64.(theta), 1e-9)
    rate, d = _zero_rate(dur, dose, ii); ke = cl/v
    f! = (dy, y, t) -> (@inbounds dy[1] = (t < d ? rate : 0.0) - ke*y[1]; nothing)
    return predict_ss_ode_infusion(f!, 1, 1, v, times, ii)
end

"""2-cmt absorption ZÉRO (perfusion DUR), élimination linéaire. params=[DUR,CL,Q,V1,V2]."""
function predict_2cmt_zero_Ffix(theta, times, dose, ii; n_ss::Int=20)
    dur, cl, q, v1, v2 = max.(Float64.(theta), 1e-9)
    rate, d = _zero_rate(dur, dose, ii); ke = cl/v1; k12 = q/v1; k21 = q/v2
    f! = function(dy, y, t)
        @inbounds begin
            dy[1] = (t < d ? rate : 0.0) - ke*y[1] - k12*y[1] + k21*y[2]
            dy[2] = k12*y[1] - k21*y[2]
        end
        return nothing
    end
    return predict_ss_ode_infusion(f!, 2, 1, v1, times, ii)
end

"""1-cmt absorption ZÉRO + élimination MM. params=[DUR,Vmax,Km,V]."""
function predict_1cmt_zero_mm_Ffix(theta, times, dose, ii; n_ss::Int=20)
    dur, vmax, km, v = max.(Float64.(theta), 1e-9)
    rate, d = _zero_rate(dur, dose, ii)
    f! = function(dy, y, t)
        @inbounds begin
            cc = y[1]/v
            dy[1] = (t < d ? rate : 0.0) - vmax*cc/(km+cc)
        end
        return nothing
    end
    return predict_ss_ode_infusion(f!, 1, 1, v, times, ii)
end

"""2-cmt absorption ZÉRO + élimination MM. params=[DUR,Vmax,Km,Q,V1,V2]."""
function predict_2cmt_zero_mm_Ffix(theta, times, dose, ii; n_ss::Int=20)
    dur, vmax, km, q, v1, v2 = max.(Float64.(theta), 1e-9)
    rate, d = _zero_rate(dur, dose, ii); k12 = q/v1; k21 = q/v2
    f! = function(dy, y, t)
        @inbounds begin
            cc = y[1]/v1
            dy[1] = (t < d ? rate : 0.0) - vmax*cc/(km+cc) - k12*y[1] + k21*y[2]
            dy[2] = k12*y[1] - k21*y[2]
        end
        return nothing
    end
    return predict_ss_ode_infusion(f!, 2, 1, v1, times, ii)
end

const PK_MODELS = Dict{String,PKStructModel}(
    "1cmt_oral" => PKStructModel("1cmt_oral", ["KA","CL","V","F"],
                                 [:log,:log,:log,:unit], predict_1cmt_oral),
    "2cmt_oral" => PKStructModel("2cmt_oral", ["KA","CL","Q","V1","V2","F"],
                                 [:log,:log,:log,:log,:log,:unit], predict_2cmt_oral),
    "1cmt_oral_Ffix" => PKStructModel("1cmt_oral_Ffix", ["KA","CL","V"],
                                 [:log,:log,:log], predict_1cmt_oral_Ffix),
    "2cmt_oral_Ffix" => PKStructModel("2cmt_oral_Ffix", ["KA","CL","Q","V1","V2"],
                                 [:log,:log,:log,:log,:log], predict_2cmt_oral_Ffix),
    "1cmt_transit_Ffix" => PKStructModel("1cmt_transit_Ffix", ["KTR","CL","V"],
                                 [:log,:log,:log], predict_1cmt_transit_Ffix),
    "2cmt_transit_Ffix" => PKStructModel("2cmt_transit_Ffix", ["KTR","CL","Q","V1","V2"],
                                 [:log,:log,:log,:log,:log], predict_2cmt_transit_Ffix),
    # Bolus IV : pas de compartiment d'absorption. Sans ces structures, des données IV ne peuvent
    # être ajustées que par un modèle oral, qui invente une phase d'absorption inexistante — c'est
    # ce qui s'est produit sur le benchmark tobramycine (un modèle transit retenu pour un bolus IV).
    "1cmt_iv" => PKStructModel("1cmt_iv", ["CL","V"], [:log,:log], predict_1cmt_iv),
    "2cmt_iv" => PKStructModel("2cmt_iv", ["CL","Q","V1","V2"],
                                 [:log,:log,:log,:log], predict_2cmt_iv),
    # Variantes à élimination Michaelis-Menten (réinjection UDE du flux NN(C)).
    "1cmt_fo_mm_Ffix" => PKStructModel("1cmt_fo_mm_Ffix", ["KA","Vmax","Km","V"],
                                 [:log,:log,:log,:log], predict_1cmt_fo_mm_Ffix),
    "2cmt_fo_mm_Ffix" => PKStructModel("2cmt_fo_mm_Ffix", ["KA","Vmax","Km","Q","V1","V2"],
                                 [:log,:log,:log,:log,:log,:log], predict_2cmt_fo_mm_Ffix),
    # ── Complément du treillis 16 : LAG, ZÉRO, et TRANSIT×MM ──────────────────
    "1cmt_lag_Ffix" => PKStructModel("1cmt_lag_Ffix", ["KA","TLAG","CL","V"],
                                 [:log,:log,:log,:log], predict_1cmt_lag_Ffix),
    "2cmt_lag_Ffix" => PKStructModel("2cmt_lag_Ffix", ["KA","TLAG","CL","Q","V1","V2"],
                                 [:log,:log,:log,:log,:log,:log], predict_2cmt_lag_Ffix),
    "1cmt_lag_mm_Ffix" => PKStructModel("1cmt_lag_mm_Ffix", ["KA","TLAG","Vmax","Km","V"],
                                 [:log,:log,:log,:log,:log], predict_1cmt_lag_mm_Ffix),
    "2cmt_lag_mm_Ffix" => PKStructModel("2cmt_lag_mm_Ffix", ["KA","TLAG","Vmax","Km","Q","V1","V2"],
                                 [:log,:log,:log,:log,:log,:log,:log], predict_2cmt_lag_mm_Ffix),
    "1cmt_zero_Ffix" => PKStructModel("1cmt_zero_Ffix", ["DUR","CL","V"],
                                 [:log,:log,:log], predict_1cmt_zero_Ffix),
    "2cmt_zero_Ffix" => PKStructModel("2cmt_zero_Ffix", ["DUR","CL","Q","V1","V2"],
                                 [:log,:log,:log,:log,:log], predict_2cmt_zero_Ffix),
    "1cmt_zero_mm_Ffix" => PKStructModel("1cmt_zero_mm_Ffix", ["DUR","Vmax","Km","V"],
                                 [:log,:log,:log,:log], predict_1cmt_zero_mm_Ffix),
    "2cmt_zero_mm_Ffix" => PKStructModel("2cmt_zero_mm_Ffix", ["DUR","Vmax","Km","Q","V1","V2"],
                                 [:log,:log,:log,:log,:log,:log], predict_2cmt_zero_mm_Ffix),
    "1cmt_transit_mm_Ffix" => PKStructModel("1cmt_transit_mm_Ffix", ["KTR","Vmax","Km","V"],
                                 [:log,:log,:log,:log], predict_1cmt_transit_mm_Ffix),
    "2cmt_transit_mm_Ffix" => PKStructModel("2cmt_transit_mm_Ffix", ["KTR","Vmax","Km","Q","V1","V2"],
                                 [:log,:log,:log,:log,:log,:log], predict_2cmt_transit_mm_Ffix),
    # Bolus IV × élimination saturable — nommées par le treillis IV de M1 depuis le 2026-09-07 et
    # ABSENTES d'ici jusqu'au 2026-09-26 (voir `predict_1cmt_iv_mm`).
    "1cmt_iv_mm" => PKStructModel("1cmt_iv_mm", ["Vmax","Km","V"],
                                 [:log,:log,:log], predict_1cmt_iv_mm),
    "2cmt_iv_mm" => PKStructModel("2cmt_iv_mm", ["Vmax","Km","Q","V1","V2"],
                                 [:log,:log,:log,:log,:log], predict_2cmt_iv_mm),
)

"""Le TREILLIS CANONIQUE des 16 structures — absorption {fo, lag, transit, zero} ×
distribution {1cmt, 2cmt} × élimination {linear, mm}. Définition unique, alignée sur
`structural_discovery/phase2_structural/config.py::all_structures()`.

⚠️ **Invariant §5.2 du roadmap : ne jamais réduire ce treillis.** Un treillis amputé rend
certains jeux inajustables par construction — constaté trois fois (voie IV, IIV périphérique,
MM). Le proposeur data-shape PRIORISE cet ordre, il ne le tronque pas."""
const LATTICE_16 = ["1cmt_oral_Ffix", "2cmt_oral_Ffix", "1cmt_fo_mm_Ffix", "2cmt_fo_mm_Ffix",
                    "1cmt_lag_Ffix", "2cmt_lag_Ffix", "1cmt_lag_mm_Ffix", "2cmt_lag_mm_Ffix",
                    "1cmt_transit_Ffix", "2cmt_transit_Ffix", "1cmt_transit_mm_Ffix",
                    "2cmt_transit_mm_Ffix", "1cmt_zero_Ffix", "2cmt_zero_Ffix",
                    "1cmt_zero_mm_Ffix", "2cmt_zero_mm_Ffix"]

let manquants = [s for s in LATTICE_16 if !haskey(PK_MODELS, s)]
    isempty(manquants) || error("LATTICE_16 référence des modèles absents de PK_MODELS: $manquants")
end

"""Le treillis INTRAVEINEUX, nommé ici et nulle part ailleurs — `m1_propose.jl` le lit.

⚠️ Il était écrit EN DUR dans M1, sans garde-fou de cohérence, et deux de ses quatre noms
n'existaient pas dans `PK_MODELS` (`1cmt_iv_mm`, `2cmt_iv_mm`, mesuré le 2026-09-26) : l'axe
saturable était donc inatteignable sur tout jeu IV, et le motif affiché — « absente de PK_MODELS » —
faisait passer un défaut de code pour une propriété de la donnée. `LATTICE_16` avait son garde-fou
depuis le début ; celui-ci le copie, pour que la même faute ne puisse pas se reproduire en silence."""
const LATTICE_IV = ["1cmt_iv", "2cmt_iv", "1cmt_iv_mm", "2cmt_iv_mm"]

let manquants = [s for s in LATTICE_IV if !haskey(PK_MODELS, s)]
    isempty(manquants) || error("LATTICE_IV référence des modèles absents de PK_MODELS: $manquants")
end

# ── Estimations initiales AUTOMATIQUES (data-driven, molécule-agnostique) ─────
# Aucune valeur hardcodée : CL ≈ Dose/(Css·τ), V ≈ Dose/Cmax, KA ≈ log4/Tmax,
# Q ≈ CL, V2 ≈ V1 (F=1). Pour une molécule inconnue, B s'initialise seul.
# Per-subject non-compartmental analysis: trapezoidal AUC over the observed window and the
# terminal elimination slope λz (log-linear regression of the post-Cmax points). Returns
# `nothing` when the profile is too sparse (<3 positive observations) so the population init
# can fall back to the steady-state Css heuristic.
function _nca_subject(times, y)
    idx = [j for j in eachindex(times) if isfinite(times[j]) && isfinite(y[j]) && y[j] > 0]
    length(idx) < 3 && return nothing
    o = sortperm(times[idx]); tt = times[idx][o]; yy = y[idx][o]
    auc = 0.0
    for j in 2:length(tt)
        auc += (tt[j] - tt[j-1]) * (yy[j] + yy[j-1]) / 2
    end
    imax = argmax(yy); cmax = yy[imax]; tmax = tt[imax]
    clast = yy[end]                     # for the AUC_last → AUC_inf tail, see auto_init_natural
    lam = NaN  # terminal slope from points after Cmax (up to last 4)
    tail = collect((imax+1):length(tt))
    if length(tail) >= 2
        tail = tail[max(1, end-3):end]
        xt = tt[tail]; yl = log.(yy[tail]); n = length(xt)
        mx = sum(xt)/n; my = sum(yl)/n; sxx = sum((xt .- mx).^2)
        sxx > 0 && (lam = -sum((xt .- mx) .* (yl .- my)) / sxx)
    end
    return (auc=auc, lam=lam, cmax=cmax, tmax=tmax, clast=clast)
end

# ROUTE DETECTION. An IV bolus has no ascending phase: the maximum concentration IS the first
# sample after the dose. An oral profile climbs to a Tmax first. Deciding this from the data keeps
# the candidate set honest — offering only oral structures forces IV data to fit an absorption
# phase that does not exist, which is exactly what happened on the Monolix tobramycin benchmark
# (a transit model was selected for an IV-bolus drug, making its structural score meaningless).
# Requires ≥3 usable profiles and `frac` of them peaking at their first observation.
"""Is the administration route intravascular?

The route is RECORDED in the data, not inferred from it: in NONMEM-style tables a dose enters the
compartment named by its CMT, so a dose whose CMT differs from the observation CMT is extravascular
(dose → absorption compartment, samples ← central), while a dose sharing the observation CMT went
straight into the sampled compartment.

Inferring the route from curve shape does not survive sparse sampling, and the failure is concrete:
in the warfarin benchmark a large subset of subjects is first sampled at 24 h, well past Tmax, so
their profiles are pure decay and are indistinguishable from an IV bolus. Shape is therefore only a
FALLBACK, used when CMT is absent or carries no contrast.
"""
function looks_iv_bolus(df::DataFrame, subjects)
    if :CMT in propertynames(df) && :EVID in propertynames(df)
        n = nrow(df)
        ev = [as_float(x, default=0.0) for x in df.EVID]
        cm = [as_float(x, default=NaN) for x in df.CMT]
        amt = :AMT in propertynames(df) ? [as_float(x, default=0.0) for x in df.AMT] : zeros(n)
        dose_cmt = unique([cm[k] for k in 1:n if ev[k] == 1.0 && amt[k] > 0 && isfinite(cm[k])])
        obs_cmt  = unique([cm[k] for k in 1:n if ev[k] == 0.0 && isfinite(cm[k])])
        if !isempty(dose_cmt) && !isempty(obs_cmt)
            return issubset(Set(dose_cmt), Set(obs_cmt))
        end
    end
    return _shape_suggests_iv(subjects)
end

# Fallback only — see looks_iv_bolus. Pooled across subjects rather than per-subject: monitoring data
# gives one subject enough points to show a shape (tobramycin has a median of 2 samples per
# subject), so a per-subject "is the maximum first?" rule reads as noise. Normalising each subject's
# concentrations by that subject's own maximum removes the between-subject dose/clearance spread,
# and the pooled cloud is then binned by time since dose. IV bolus ⇒ the earliest bin carries the
# highest median normalised concentration; an oral profile peaks in a later bin, at Tmax.
function _shape_suggests_iv(subjects; early_frac::Float64=0.15, rel_thresh::Float64=0.8, min_obs::Int=12)
    tad = Float64[]; rel = Float64[]
    for s in subjects
        ymax = maximum(s.y; init=0.0)
        ymax > 0 || continue
        for j in eachindex(s.times)
            (isfinite(s.times[j]) && isfinite(s.y[j]) && s.y[j] > 0) || continue
            push!(tad, s.times[j]); push!(rel, s.y[j] / ymax)
        end
    end
    length(tad) >= min_obs || return false
    o = sortperm(tad); rel = rel[o]
    # The question is NOT "which part of the profile holds the peak?" — on a single-dose oral study
    # followed for days, the earliest quartile of samples contains the ascending limb AND Tmax, so
    # that test calls warfarin an IV bolus. The discriminating question is whether the EARLIEST
    # samples already sit at each subject's own maximum: after an IV bolus they do (normalised ≈ 1),
    # whereas an oral profile's first samples are on the way up, well below Cmax.
    k = max(3, round(Int, early_frac * length(rel)))
    return median(@view rel[1:k]) >= rel_thresh
end

# Automatic initial estimates à la Monolix "run init", from NCA where the data support it
# (CL/F = Dose/AUC, Vz = CL/λz, distinct V1/V2 from Vss), with a steady-state Css fallback for
# sparse/trough-only profiles. Distinct V1≠V2 avoids the degenerate shared-volume 2-cmt init.
function auto_init_natural(subjects)
    isempty(subjects) && return Dict{String,Float64}()
    dose = median([s.dose for s in subjects])
    iis = filter(x->x>0, [s.ii for s in subjects]); ii = isempty(iis) ? 12.0 : median(iis)
    pos = filter(x->x>0, vcat([s.y for s in subjects]...)); css = isempty(pos) ? 1.0 : median(pos)
    cmax = median([isempty(s.y) ? css : maximum(s.y) for s in subjects])
    tm = filter(x->isfinite(x)&&x>0, [isempty(s.y) ? NaN : s.times[argmax(s.y)] for s in subjects])
    tmax = isempty(tm) ? 1.0 : median(tm)

    nca = filter(!isnothing, [_nca_subject(s.times, s.y) for s in subjects])
    lams = [r.lam for r in nca if isfinite(r.lam) && r.lam > 0]
    # E9 — AUC must be extrapolated to infinity on SINGLE-DOSE data. `CL = Dose/AUC` is only exact
    # for AUC_0→∞ (single dose) or AUC_0→τ (steady state). The trapezoid above stops at the last
    # sample, so on single-dose profiles it returned AUC_last and CL_init came out biased HIGH by
    # the missing tail — measured at +18.3 % on sim_2cmt_oral_single (5.916 vs a truth of 5.0), with
    # a median extrapolated fraction of 8.2 %. The SAEM is anchored on that init, so the bias set the
    # DIRECTION the fit drifted in. Standard NCA adds C_last/λz.
    # At STEADY STATE no tail is added: AUC over one interval IS AUCτ, and extrapolating it would
    # double-count the accumulation the interval already contains.
    at_steady_state = any(s.n_ss > 1 for s in subjects)
    aucs = Float64[]
    for r in nca
        (isfinite(r.auc) && r.auc > 0) || continue
        a = r.auc
        if !at_steady_state && isfinite(r.lam) && r.lam > 0 && isfinite(r.clast) && r.clast > 0
            tail = r.clast / r.lam
            # A tail worth more than the observed area means λz is unreliable (too few or too flat
            # terminal points); fall back to AUC_last rather than trusting a wild extrapolation.
            tail <= r.auc && (a += tail)
        end
        push!(aucs, a)
    end
    if length(aucs) >= max(3, div(length(subjects), 4))   # enough rich profiles → NCA init
        auc = median(aucs)
        cl = clamp(dose / max(auc, 1e-9), 0.1, 1000.0)     # AUC_0→∞ (single dose) or AUCτ (steady state)
        lam = isempty(lams) ? cl / max(dose/max(cmax,1e-9), 1.0) : median(lams)
        vz = clamp(cl / max(lam, 1e-6), 1.0, 5000.0)        # Vz = CL/λz
    else                                                    # sparse data → steady-state Css
        cl = clamp(dose/(max(css,1e-9)*max(ii,1.0)), 0.1, 1000.0)
        vz = clamp(dose/max(cmax,1e-9), 1.0, 5000.0)
    end
    ka = clamp(log(4)/max(tmax,0.1), 0.1, 10.0)
    v1 = clamp(0.65*vz, 1.0, 5000.0); v2 = clamp(0.45*vz, 1.0, 5000.0)  # distinct central/peripheral
    # Absorption LAG et ORDRE ZÉRO du treillis 16 : sans ces clés, init_raw_for lève KeyError et les 8
    # structures lag/zero échouent silencieusement (constaté : KB amputé de moitié).
    tlag = clamp(0.25 * tmax, 0.02, 6.0)                 # latence ≈ fraction du temps au pic
    dur  = clamp(tmax, 0.1, min(12.0, max(ii, 0.5)))     # ordre zéro : le pic est en fin de perfusion
    # E10(a) — INIT MICHAELIS-MENTEN : bilan de masse, pas une analogie.
    # Avec `Km = Css`, l'élimination MM au point de fonctionnement `C = Css` vaut
    #     Vmax·Css / (Km + Css) = Vmax·Css / (2·Css) = Vmax/2.
    # Or à l'équilibre la sortie doit égaler l'entrée, soit `CL·Css`. Poser `Vmax = CL·Css` plaçait
    # donc l'élimination à la MOITIÉ du débit requis : le produit s'accumule, le ratio débit/Vmax
    # montait à ~0,86 — trop près de la frontière au-delà de laquelle aucun équilibre n'existe — et
    # le cyclage ne convergeait pas en 40 cycles. Résultat mesuré : les 6 structures
    # `{1cmt,2cmt} × {fo,transit,lag} × mm` rendaient NaN dès l'initialisation, donc le treillis
    # annoncé à 16 n'en délivrait que 10 (E10).
    # `Vmax = 2·CL·Css` rétablit le bilan : 2·CL·Css·Css/(2·Css) = CL·Css, ratio ramené à ~0,43.
    kmi = max(css, 1e-9)
    return Dict("CL"=>cl, "V"=>vz, "V1"=>v1, "V2"=>v2, "Q"=>2.0*cl, "KA"=>ka, "KTR"=>ka,
                "Vmax"=>2.0*cl*kmi, "Km"=>kmi, "F"=>0.9,
                "TLAG"=>tlag, "DUR"=>dur)
end

# Repli si aucune donnée (rarement utilisé : l'auto-init prime).
default_init_natural(m::PKStructModel) = Dict(
    "KA"=>1.0, "KTR"=>1.0, "CL"=>20.0, "V"=>100.0, "Q"=>20.0,
    "V1"=>100.0, "V2"=>100.0, "F"=>0.9, "Vmax"=>0.5, "Km"=>0.02,
    "TLAG"=>0.5, "DUR"=>1.0,
    # Au-delà de deux compartiments les noms sont INDICÉS. Ces valeurs sont posées avant même que la
    # première structure à trois compartiments n'existe, parce que le mode d'échec est muet : sans
    # init, `init_raw_for` lève une KeyError, le candidat est compté comme un ajustement échoué, et
    # la structure disparaît du treillis sans que rien ne la réclame.
    "Q2"=>20.0, "Q3"=>10.0, "Q4"=>5.0, "V3"=>100.0, "V4"=>100.0,
    "VP"=>100.0, "VP2"=>100.0, "VP3"=>100.0, "VP4"=>100.0,          # treillis 16 : lag / ordre zéro (sinon KeyError)
)

# ── LES VARIANTES DE LONGUEUR DE CHAÎNE, ENREGISTRÉES PLUTÔT QUE RÉSOLUES À LA VOLÉE ────────
#
# `Bchaine` a besoin de candidats `…_transit_…_n<k>`. Le NOYAU sait déjà les composer : un nom hors
# de son répertoire tombe sur sa grammaire, et `PKAxes.transit_n` porte la longueur. Mais le PILIER
# garde son propre registre, et **vingt-trois endroits** font `PK_MODELS[nom]` — dont M4, M5, M6,
# `engine/bootstrap`, `engine/nlmixr2` et l'adaptateur, plusieurs sur `s.structure`, c'est-à-dire
# sur la structure RETENUE. Un résolveur appelé à la volée aurait exigé de modifier ces vingt-trois
# sites, et d'en oublier un aurait donné un `KeyError` en plein run — ou pire, un diagnostic calculé
# sur une chaîne de longueur 3 pendant que l'ajustement en utilisait 7, les deux registres n'étant
# pas d'accord. On enregistre donc, et tous les sites existants marchent sans changement.
#
# ⚠️ CELA N'AGRANDIT PAS LE TREILLIS : `LATTICE_16` et `LATTICE_IV` sont des constantes explicites
# (`m1_propose.jl`), pas une itération sur ce registre. Vérifié avant d'ajouter ces entrées.
#
# Le `let` capture `kk` et `pr` : sans lui, les douze fermetures partageraient la variable de boucle
# et rendraient toutes la même longueur — le genre de bogue qui donne douze candidats identiques
# sous douze noms différents, et qu'on ne verrait que dans les BIC.
for (_base, _pred) in (("1cmt_transit_Ffix",    predict_1cmt_transit_Ffix),
                       ("2cmt_transit_Ffix",    predict_2cmt_transit_Ffix),
                       ("1cmt_transit_mm_Ffix", predict_1cmt_transit_mm_Ffix),
                       ("2cmt_transit_mm_Ffix", predict_2cmt_transit_mm_Ffix))
    _m = PK_MODELS[_base]
    for _k in 1:12
        _nom = "$(_base)_n$(_k)"
        haskey(PK_MODELS, _nom) && continue
        PK_MODELS[_nom] = PKStructModel(_nom, copy(_m.params), copy(_m.links),
            let kk = _k, pr = _pred
                (theta, times, dose, ii; n_ss::Int=20) ->
                    pr(theta, times, dose, ii; n_ss=n_ss, nt=kk)
            end)
    end
end

# GARDE-FOU : tout paramètre de tout modèle enregistré doit avoir un init par défaut, sinon
# init_raw_for lève KeyError et le candidat échoue SILENCIEUSEMENT (le KB avait perdu ses 8
# structures lag/zero de cette façon). Échoue au chargement plutôt qu'en plein run.
let _d = default_init_natural(first(values(PK_MODELS)))
    for (_name, _m) in PK_MODELS, _p in _m.params
        haskey(_d, _p) || error("default_init_natural: pas de valeur pour '$(_p)' (modèle $(_name))")
    end
end

function safe_predict_model(m::PKStructModel, theta, times, dose, ii; n_ss::Int=N_SS_STEADY)
    y = try m.predict(theta, times, dose, ii; n_ss=n_ss) catch; fill(NaN, length(times)) end
    (length(y) != length(times) || any(!isfinite, y) || any(<=(0.0), y)) && return fill(NaN, length(times))
    return y
end

# Subject-aware method: carries that subject's OWN dosing regime, so single-dose, explicit
# multi-dose and steady-state data are each predicted under the regime they were collected in.
# Prefer this everywhere — passing (times, dose, ii) loose silently reverts to steady state.
safe_predict_model(m::PKStructModel, theta, s::Subject) =
    safe_predict_model(m, theta, s.times, s.dose, s.ii; n_ss=s.n_ss)

# ── Modèle de covariables (générique sur les paramètres du modèle actif) ──────

struct CovModelG
    Z::Matrix{Float64}
    param_indices::Vector{Int}   # index dans m.params
    cov_names::Vector{String}
    K::Int
end

function build_covmodel_g(m::PKStructModel, rows, kept_ids,
                          pairs::AbstractVector{<:Tuple{<:AbstractString,<:AbstractString}};
                          extra_cols::Dict{String,Vector{Float64}}=Dict{String,Vector{Float64}}())
    pairs = [(String(string(a)), String(string(b))) for (a, b) in pairs]
    pidx = Dict(p => i for (i, p) in enumerate(m.params))
    cols = Vector{Vector{Float64}}(); pis = Int[]; names = String[]
    N = length(rows)
    for (cov, par) in pairs
        haskey(pidx, par) || continue
        # Colonne pré-calculée (ex. forme exacte M3a, déjà sur l'échelle lien) :
        # on l'utilise telle quelle ; sinon on transforme la covariable brute.
        z = haskey(extra_cols, cov) ? extra_cols[cov] : transform_covariate(col_as_float(rows, cov))[1]
        std(z) < 1e-10 && continue
        push!(cols, z); push!(pis, pidx[par]); push!(names, "$(cov)->$(par)")
    end
    Z = isempty(cols) ? zeros(N, 0) : hcat(cols...)
    return CovModelG(Z, pis, names, size(Z, 2))
end

empty_covmodel_g(N) = CovModelG(zeros(N, 0), Int[], String[], 0)

function cov_effect_g(cm::CovModelG, betas, i, np)
    eff = zeros(np)
    for k in 1:cm.K
        eff[cm.param_indices[k]] += cm.Z[i, k] * betas[k]
    end
    return eff
end

# ── Vraisemblance ────────────────────────────────────────────────────────────

function subject_logpost_g(eta, subj::Subject, m::PKStructModel, raw_pop, cm::CovModelG, betas, i,
                           omega, s_add, s_prop)
    np = length(m.params)
    raw_i = raw_pop .+ (cm.K > 0 ? cov_effect_g(cm, betas, i, np) : zeros(np)) .+ eta
    theta = [link_to_theta(raw_i[p], m.links[p]) for p in 1:np]
    yhat = safe_predict_model(m, theta, subj)
    any(!isfinite, yhat) && return -1e30
    var = residual_var(yhat, s_add, s_prop)
    res = subj.y .- yhat
    ll = -0.5 * sum(log.(2π .* var) .+ res .^ 2 ./ var)
    # E11 — le prior ne porte QUE sur les paramètres à IIV active.
    #
    # Un paramètre dont l'IIV est désactivée porte `omega = _IIV_OFF_VAR = 1e-8` (cf. :793). Il n'a
    # PAS d'effet aléatoire : lui attribuer une densité normale de variance 1e-8 revient à ajouter
    # `-0.5·log(2π·1e-8) = +8,2914 nats PAR SUJET` — la normalisation d'une gaussienne dégénérée,
    # pas de la vraisemblance.
    #
    # L'asymétrie que cela créait : `:872` exclut déjà ces paramètres du COMPTAGE du BIC, donc la
    # pénalité était juste pendant que la vraisemblance offrait 8,29 nats/sujet gratuits par η
    # retiré. Mesuré : retirer un η faisait « gagner » 2·N·8,2914 points de BIC — 199 sur
    # théophylline (N=12), pour une pénalité théorique de 4,8. Tout ΔBIC entre deux niveaux d'IIV
    # était donc faux, ce qui contaminait la sélection d'IIV (M4), le ΔBIC des covariables (M3) et
    # l'échelle de repli de M2.
    #
    # Somme séquentielle et non vectorisée : pour un paramètre masqué, `eta²/1e-8` peut être énorme,
    # et un masquage multiplicatif (`… .* w`) produirait `Inf * 0 = NaN`. Ici le terme n'est jamais
    # calculé.
    prior = 0.0
    @inbounds for p in eachindex(eta)
        op = omega[p]
        op > _IIV_PRIOR_MIN || continue
        prior += eta[p]^2 / op + log(2π * op)
    end
    prior *= -0.5
    return ll + prior
end

# ── Résultat ─────────────────────────────────────────────────────────────────

struct SAEMResultG
    model_name::String
    params::Vector{String}
    raw_pop::Vector{Float64}
    theta_pop::Vector{Float64}    # échelle naturelle
    betas::Vector{Float64}
    omega::Vector{Float64}
    s_add::Float64
    s_prop::Float64
    err_model::Symbol
    sigma_npar::Int
    bic_marginal::Float64
    ofv_marginal::Float64
    se::Vector{Float64}
    rse::Vector{Float64}
    eta_map::Matrix{Float64}
    cov_names::Vector{String}
    n_obs::Int
    acceptance::Float64
    converged::Bool
    omega_k::Vector{Float64}   # inter-occasion variance (IOV); empty for non-IOV fits
    # Identifiability diagnostics read off the FIM. They are what tells a degenerate mode apart
    # from a good one *before* the objective function does — see _mode_acceptable in stages.jl.
    fim_cond::Float64          # FIM condition number (Woillard 2011 reports 962 for this check)
    max_abs_corr::Float64      # max |corr| between structural estimates (volume-ridge detector)
end

# Backward-compatible constructor for tests/scripts that only predate the explicit residual-error
# contract. New code should pass `err_model` and `sigma_npar` so BIC/AIC count σ correctly.
SAEMResultG(model_name::String, params::Vector{String}, raw_pop::Vector{Float64},
            theta_pop::Vector{Float64}, betas::Vector{Float64}, omega::Vector{Float64},
            s_add::Float64, s_prop::Float64, bic_marginal::Float64, ofv_marginal::Float64,
            se::Vector{Float64}, rse::Vector{Float64}, eta_map::Matrix{Float64},
            cov_names::Vector{String}, n_obs::Int, acceptance::Float64, converged::Bool,
            omega_k::Vector{Float64}, fim_cond::Float64, max_abs_corr::Float64) =
    SAEMResultG(model_name, params, raw_pop, theta_pop, betas, omega, s_add, s_prop,
                :combined, 2, bic_marginal, ofv_marginal, se, rse, eta_map, cov_names,
                n_obs, acceptance, converged, omega_k, fim_cond, max_abs_corr)

residual_error_npar(model::Symbol)::Int =
    model === :combined ? 2 : (model === :prop || model === :add ? 1 :
    error("unknown residual error model: $model"))

# ── SAEM stochastique (porté de v0.19, généralisé) ───────────────────────────

function stochastic_saem_g(subjects::Vector{Subject}, m::PKStructModel, cm::CovModelG,
                           init_raw::Vector{Float64}, init_omega::Vector{Float64},
                           init_s_add::Float64, init_s_prop::Float64;
                           opts::SAEMOptions=default_saem_options(),
                           init_eta::Union{Matrix{Float64},Nothing}=nothing,
                           fix_s_prop::Bool=false, compute_se::Bool=true,
                           anchor_raw::Union{Vector{Float64},Nothing}=nothing,
                           omega_floor_frac::Float64=1.0,
                           pin_idx::Vector{Int}=Int[], pin_lambda::Float64=25.0,
                           pin_halfwidth::Float64=0.15,
                           iiv_mask::Union{AbstractVector{Bool},Nothing}=nothing,
                           init_betas::Union{Vector{Float64},Nothing}=nothing,
                           err_model::Symbol=:combined)
    # iiv_mask: which parameters carry inter-individual variability. IIV on everything is the
    # DEFAULT (`nothing`), as it should be — but sparse designs cannot support an ω on every
    # parameter, and forcing one there is not neutral: it costs a BIC parameter and it destabilises
    # the fit. The published tobramycin model deliberately carries no IIV on the peripheral
    # parameters for exactly this reason, and being unable to express that cost the engine the
    # 2-compartment structure (removing those two ω moves BIC by 3.81, flipping the decision).
    # A masked-out parameter has its η held at exactly 0 (zero proposal width) and its ω excluded
    # from the M-step and from the BIC parameter count.
    # pin_idx: structural params judged non-identifiable (bimodal across seeds) get a STRONG prior
    # (pin_lambda ≫ _PRIOR_LAMBDA) + a tight ±pin_halfwidth clamp toward the anchor — a soft "fix"
    # that holds them at the physiological init, exactly as Woillard FIXED Vp/F=500 in his base model
    # before releasing it in the final model. Empty ⇒ all params free (current behaviour).
    # omega_floor_frac: during burn-in ω is floored at `omega_floor_frac · init_omega` (anti
    # variance-collapse annealing). 1.0 for the BASE/structure fit. For a COVARIATE refit init_omega
    # is M0's (already data-driven) ω: flooring at 1.0·M0 forbids the covariate from REDUCING the IIV
    # it explains (⇒ every candidate gets a negative ΔBIC — observed on pccp_aadapt, HT→CL β=−1.15
    # correct but ΔBIC −2.9), while removing the floor entirely lets ω collapse (ΔBIC −55). A fraction
    # (<1) lets the covariate shrink ω without collapsing.
    sigma_npar = residual_error_npar(err_model)
    rng = MersenneTwister(opts.seed)  # RNG local -> thread-safe
    N = length(subjects); np = length(m.params); K = cm.K
    raw = copy(init_raw)
    betas = (init_betas !== nothing && length(init_betas) == K) ? copy(init_betas) : zeros(K)
    omega = copy(init_omega)
    s_add = init_s_add; s_prop = init_s_prop
    iiv_on = iiv_mask === nothing ? trues(np) : copy(iiv_mask)
    # A parameter without IIV keeps a token variance so the η prior stays finite (η/ω with η ≡ 0),
    # and gets a ZERO proposal width, which pins its η at its initial 0 for the whole run.
    for p in 1:np
        iiv_on[p] || (omega[p] = _IIV_OFF_VAR)
    end
    eta_cur = init_eta !== nothing ? copy(init_eta) : zeros(N, np)
    for p in 1:np
        iiv_on[p] || (eta_cur[:, p] .= 0.0)
    end
    S1 = zeros(N, np); S2 = fill(0.04, N, np)
    proposal_sd = [iiv_on[p] ? sqrt(init_omega[p]) : 0.0 for p in 1:np]
    adapt_acc = zeros(N, np); adapt_prop = zeros(N, np)
    n_total = opts.n_burnin + opts.n_conv
    total_acc = 0; total_prop = 0
    # Monolix-like automatic stopping: end the convergence phase early once the population
    # parameters stabilise (raw change below tol for `conv_patience` consecutive M-steps).
    raw_prev = copy(raw); stable_steps = 0
    conv_tol = 1e-3; conv_patience = 5; last_it = n_total
    # Convergence is judged by PARAMETER STABILISATION (final M-step drift below tol), not by the
    # MH acceptance band alone — a healthy acceptance on a still-drifting/clamp-riding fit must not
    # be reported as converged (that flag gates param_estimability and the structure decision in C).
    last_delta = Inf; param_stable = false

    for it in 1:n_total
        last_it = it
        gamma = it <= opts.n_burnin ? 1.0 : Float64(it - opts.n_burnin)^(-opts.sa_exponent)
        for _ in 1:opts.mh_per_iter
            for i in 1:N
                old = eta_cur[i, :]; new = old .+ proposal_sd .* randn(rng, np)
                lo = subject_logpost_g(old, subjects[i], m, raw, cm, betas, i, omega, s_add, s_prop)
                ln = subject_logpost_g(new, subjects[i], m, raw, cm, betas, i, omega, s_add, s_prop)
                adapt_prop[i, :] .+= 1; total_prop += 1
                if isfinite(ln) && isfinite(lo) && log(rand(rng)) < ln - lo
                    eta_cur[i, :] .= clamp.(new, -5.0, 5.0)
                    adapt_acc[i, :] .+= 1; total_acc += 1
                end
            end
        end
        if it % 30 == 0
            for p in 1:np
                rate = mean(adapt_acc[:, p] ./ max.(adapt_prop[:, p], 1))
                rate < 0.15 && (proposal_sd[p] = max(proposal_sd[p] * 0.75, 1e-4))
                rate > 0.50 && (proposal_sd[p] = min(proposal_sd[p] * 1.25, 3.0))
                adapt_acc[:, p] .= 0; adapt_prop[:, p] .= 0
            end
        end
        for i in 1:N, p in 1:np
            S1[i, p] += gamma * (eta_cur[i, p] - S1[i, p])
            S2[i, p] += gamma * (eta_cur[i, p]^2 - S2[i, p])
        end
        # E9 — RE-CENTRE η. η is defined N(0, ω) and enters as raw_i = raw + cov_effect + η, so the
        # pair (raw + c, η − c) leaves EVERY individual prediction identical: the shift below is an
        # exact reparameterisation, not an approximation. (Exact in real arithmetic — the round-trip
        # through c still costs an ulp of rounding, so it is not bit-for-bit; test A pins it at
        # rtol 1e-10.) Nothing re-centred the η cloud, while the
        # ω update just below already computes the variance ABOUT the cloud mean
        # (mean(S2) − mean(S1)²) — i.e. it assumes a re-centring that never happened. The two halves
        # were inconsistent: ω was reported as if centred while `raw` kept the drift, leaving a flat
        # direction along which θ_pop and the η mean trade off freely and the optimiser wanders.
        #
        # Measured on sim_2cmt_oral_single: the returned fit sat 9.7 OFV units WORSE than the
        # simulation truth with CL +45.6 %, and folding mean(η) back into raw improved the objective
        # by 13.5 units, to better than truth. 1-cmt was unaffected (3 random effects, the drift
        # stays small); 2-cmt has 5 and it does not.
        for p in 1:np
            iiv_on[p] || continue
            c = mean(@view S1[:, p])
            abs(c) < 1e-12 && continue
            raw[p] += c
            @inbounds for i in 1:N
                S2[i, p] += c^2 - 2 * c * S1[i, p]   # η→η−c so η²→η²−2cη+c² (uses the OLD S1)
                S1[i, p] -= c
            end
        end
        # ω update with simulated annealing (Lavielle): during burn-in ω is held ≥ its init so the
        # η-prior stays broad and the E-step can explore the individual η's; freed afterwards. This
        # prevents the variance death-spiral (ω→floor → sharp η-prior → η pinned at 0 → IIV collapses
        # and the between-subject variability leaks into the residual error) seen on sim data.
        # (S1 is now centred, so `mean(S2) − mean(S1)²` and `mean(S2)` coincide; the expression is
        # kept in its general form so it stays correct if the shift above is ever skipped.)
        for p in 1:np
            if !iiv_on[p]
                omega[p] = _IIV_OFF_VAR   # not estimated; excluded from the BIC parameter count too
                continue
            end
            omega_hat = mean(S2[:, p]) - mean(S1[:, p])^2
            omega[p] = it <= opts.n_burnin ?
                       max(omega_hat, omega_floor_frac * init_omega[p], 1e-5) : max(omega_hat, 1e-5)
        end
        if it > opts.n_burnin ÷ 2 && it % opts.mstep_every == 0
            par0 = vcat(raw, betas)
            anc = anchor_raw === nothing ? init_raw : anchor_raw
            function nll(x)
                rp = x[1:np]; bt = x[np+1:end]; tot = 0.0
                for i in 1:N
                    raw_i = rp .+ (K > 0 ? cov_effect_g(cm, bt, i, np) : zeros(np)) .+ S1[i, :]
                    theta = [link_to_theta(raw_i[p], m.links[p]) for p in 1:np]
                    yhat = safe_predict_model(m, theta, subjects[i])
                    any(!isfinite, yhat) && return 1e30
                    var = residual_var(yhat, s_add, s_prop)
                    tot += sum(log.(var) .+ (subjects[i].y .- yhat) .^ 2 ./ var)
                end
                @inbounds for p in 1:np; tot += (p in pin_idx ? pin_lambda : _PRIOR_LAMBDA) * (rp[p] - anc[p])^2; end  # soft prior; strong on pinned
                return isfinite(tot) ? tot : 1e30
            end
            pn, fn, _ = robust_optimize(nll, par0, opts.mstep_maxiter)
            if isfinite(fn)
                # The soft prior above centres non-identifiable params on the anchor; a ±2 (log-scale,
                # ~7.4x around the anchor) clamp remains as a numerical safety net. NB: empirically ±2
                # is load-bearing here — widening it to ±4 lets weakly-identified params (and CL on
                # sparse data) wander to implausible optima, so the clamp is kept at ±2 by design.
                for p in 1:np
                    hw = p in pin_idx ? pin_halfwidth : 2.0   # pinned (non-identifiable) params held tight to the anchor
                    raw[p] = clamp(pn[p], anc[p] - hw, anc[p] + hw)
                end
                # Garde-fou anti-flip-flop : le taux d'absorption (KA/KTR) doit rester
                # supérieur au taux d'élimination ke=CL/Vc, sinon le SAEM échange leurs rôles.
                ka_i = findfirst(p -> m.params[p] in ("KA", "KTR"), 1:np)
                cl_i = findfirst(==("CL"), m.params)
                vc_i = something(findfirst(==("V1"), m.params), findfirst(==("V"), m.params), 0)
                if ka_i !== nothing && cl_i !== nothing && vc_i > 0 &&
                   m.links[ka_i] === :log && m.links[cl_i] === :log && m.links[vc_i] === :log
                    ke = exp(raw[cl_i] - raw[vc_i])
                    raw[ka_i] < log(1.2 * ke) && (raw[ka_i] = log(1.2 * ke))
                end
                K > 0 && (betas .= clamp.(pn[np+1:end], -4.0, 4.0))
            end
        end
        # σ M-STEP. Freezing σ at its init was the dominant defect in this engine. The E-step then
        # runs at the wrong residual variance and genuine between-subject variability is absorbed as
        # measurement noise: holding σ_prop at the hard-coded 0.25 when the data carry 0.15 collapses
        # ω²(V) from 0.0183 to 0.0046 on sim_1cmt_oral_single — a factor 9 driven by σ alone, monotone
        # across the whole range, and the reason the reported IIV was unusable. Estimating σ inside
        # the loop is what Monolix and NONMEM do, and once σ is right the ω estimator is consistent.
        if _INLOOP_SIGMA[] && !fix_s_prop && it > opts.n_burnin ÷ 2 && it % opts.mstep_every == 0
            rs = Float64[]; ps = Float64[]
            for i in 1:N
                raw_i = raw .+ (K > 0 ? cov_effect_g(cm, betas, i, np) : zeros(np)) .+ S1[i, :]
                th = [link_to_theta(raw_i[q], m.links[q]) for q in 1:np]
                yh = safe_predict_model(m, th, subjects[i])
                any(!isfinite, yh) && continue
                append!(rs, subjects[i].y .- yh); append!(ps, yh)
            end
            if length(rs) >= 10
                sa, sp, _, _ = fit_residual_error(rs, ps, err_model)
                isfinite(sa) && (s_add = sa)
                isfinite(sp) && (s_prop = sp)
            end
        end
        # Early-stop check (convergence phase only).
        if it > opts.n_burnin && it % opts.mstep_every == 0
            delta = maximum(abs.(raw .- raw_prev))
            raw_prev .= raw
            last_delta = delta
            if delta < conv_tol
                stable_steps += 1
                if stable_steps >= conv_patience; param_stable = true; break; end
            else
                stable_steps = 0
            end
        end
    end
    # Parameters counted as stabilised if the final convergence-phase drift is within a (relaxed)
    # tolerance, whether or not the early-stop patience fired.
    param_stable = param_stable || (isfinite(last_delta) && last_delta < 10 * conv_tol)
    # Final residual-error ML update under the selected error model (runs whether we hit n_total or
    # stopped early). This keeps additive/proportional/combined outputs consistent with the declared
    # model instead of always overwriting only s_prop by a relative-residual moment estimator.
    if !fix_s_prop
        rs = Float64[]; ps = Float64[]
        for i in 1:N
            raw_i = raw .+ (K > 0 ? cov_effect_g(cm, betas, i, np) : zeros(np)) .+ S1[i, :]
            theta = [link_to_theta(raw_i[p], m.links[p]) for p in 1:np]
            yhat = safe_predict_model(m, theta, subjects[i])
            any(!isfinite, yhat) && continue
            append!(rs, subjects[i].y .- yhat); append!(ps, yhat)
        end
        if length(rs) >= 3
            sa, sp, _, _ = fit_residual_error(rs, ps, err_model)
            isfinite(sa) && (s_add = sa)
            isfinite(sp) && (s_prop = sp)
        end
    end
    acceptance = total_acc / max(total_prop, 1)
    ofv, bic, eta_map = laplace_bic_g(subjects, m, raw, betas, cm, omega, s_add, s_prop;
                                      iiv_mask=iiv_on, sigma_npar=sigma_npar)
    se, rse, fim_cond, max_abs_corr =
        compute_se ? fisher_se_g(subjects, m, raw, betas, cm, omega, s_add, s_prop, eta_map) :
                     (fill(NaN, np + K), fill(NaN, np + K), NaN, NaN)
    theta_pop = [link_to_theta(raw[p], m.links[p]) for p in 1:np]
    # Converged iff parameters stabilised AND the sampler mixed in a healthy band.
    converged = param_stable && acceptance > 0.05 && acceptance < 0.95
    return SAEMResultG(m.name, m.params, raw, theta_pop, betas, omega, s_add, s_prop,
        err_model, sigma_npar, bic, ofv, se, rse, eta_map, cm.cov_names, sum(length(s.y) for s in subjects),
        acceptance, converged, Float64[], fim_cond, max_abs_corr)
end

# ── SAEM with INTER-OCCASION VARIABILITY (IOV) ───────────────────────────────
# Each occasion i belongs to patient occ_pat[i]; the individual effect is η_patient + κ_occasion
# with TWO variance components Ω (BSV, over patients) and Ω_κ (IOV, over occasions). This is what
# makes occasion-varying covariates (HT, ST on pccp) identifiable — matching Woillard's Monolix model.
# Opt-in path; mirrors stochastic_saem_g (same M-step clamp / anti-flip-flop guards).
function stochastic_saem_iov_g(subjects::Vector{Subject}, occ_pat::Vector{Int}, m::PKStructModel,
                               cm::CovModelG, init_raw::Vector{Float64}, init_omega::Vector{Float64},
                               init_s_add::Float64, init_s_prop::Float64;
                               opts::SAEMOptions=default_saem_options(),
                               fix_s_prop::Bool=false, compute_se::Bool=true,
                               anchor_raw::Union{Vector{Float64},Nothing}=nothing,
                               init_eta::Union{Matrix{Float64},Nothing}=nothing,
                               init_betas::Union{Vector{Float64},Nothing}=nothing,
                               init_omega_k::Union{Vector{Float64},Nothing}=nothing,
                               omega_floor_frac::Float64=1.0,
                               pin_idx::Vector{Int}=Int[], pin_lambda::Float64=25.0,
                               pin_halfwidth::Float64=0.15,
                               err_model::Symbol=:combined)
    sigma_npar = residual_error_npar(err_model)
    rng = MersenneTwister(opts.seed)
    N = length(subjects); np = length(m.params); K = cm.K
    n_pat = maximum(occ_pat)
    pat_occ = [findall(==(p), occ_pat) for p in 1:n_pat]   # occasions of each patient
    raw = copy(init_raw)
    betas = (init_betas !== nothing && length(init_betas) == K) ? copy(init_betas) : zeros(K)
    omega = copy(init_omega)                # BSV (patient)
    omega_k = (init_omega_k !== nothing && length(init_omega_k) == np) ?
              copy(init_omega_k) : max.(copy(init_omega) ./ 2, 1e-4)  # IOV (occasion)
    s_add = init_s_add; s_prop = init_s_prop
    eta_pat = zeros(n_pat, np); kappa = zeros(N, np)
    # Warm-start the random effects from M0 (init_eta = M0's per-occasion η+κ), decomposed into
    # η_patient (mean over that patient's occasions) + κ_occasion (residual): a covariate refit then
    # STARTS at M0's converged state and only refines β, matching M0's tight convergence → a FAIR ΔBIC.
    # (Without this the cov fit re-burns η/κ from zero, drifts to a looser optimum → spurious −ΔBIC.)
    if init_eta !== nothing && size(init_eta) == (N, np)
        for p in 1:n_pat
            occs = pat_occ[p]; isempty(occs) && continue
            eta_pat[p, :] = vec(mean(@view(init_eta[occs, :]), dims=1))
            for i in occs; kappa[i, :] = @view(init_eta[i, :]) .- @view(eta_pat[p, :]); end
        end
    end
    S1e = copy(eta_pat); S2e = eta_pat .^ 2 .+ 0.04
    S1k = copy(kappa);   S2k = kappa .^ 2 .+ 0.04
    psd_e = sqrt.(init_omega); psd_k = sqrt.(omega_k)
    adapt_acc_e = zeros(n_pat, np); adapt_prop_e = zeros(n_pat, np)
    adapt_acc_k = zeros(N, np);     adapt_prop_k = zeros(N, np)
    n_total = opts.n_burnin + opts.n_conv
    total_acc = 0; total_prop = 0
    # Track population-parameter drift so `converged` reflects stabilisation, not just MH acceptance.
    raw_prev = copy(raw); last_delta = Inf; param_stable = false; conv_tol = 1e-3
    # Early stopping, mirroring the non-IOV SAEM. Without it this loop always burned the FULL
    # schedule, so raising the iteration count was prohibitively expensive and every IOV run was in
    # practice terminated by the budget rather than by convergence — which is indistinguishable, in
    # the output, from a genuinely non-identifiable parameter.
    stable_steps = 0; conv_patience = 5
    dll(eta_tot, i) = begin
        raw_i = raw .+ (K > 0 ? cov_effect_g(cm, betas, i, np) : zeros(np)) .+ eta_tot
        theta = [link_to_theta(raw_i[p], m.links[p]) for p in 1:np]
        yhat = safe_predict_model(m, theta, subjects[i])
        any(!isfinite, yhat) && return -1e30
        var = residual_var(yhat, s_add, s_prop)
        -0.5 * sum(log.(2π .* var) .+ (subjects[i].y .- yhat) .^ 2 ./ var)
    end
    for it in 1:n_total
        gamma = it <= opts.n_burnin ? 1.0 : Float64(it - opts.n_burnin)^(-opts.sa_exponent)
        for _ in 1:opts.mh_per_iter
            # κ (occasion) update
            for i in 1:N
                p = occ_pat[i]; old = kappa[i, :]; new = old .+ psd_k .* randn(rng, np)
                lo = dll(eta_pat[p, :] .+ old, i) - 0.5 * sum(old .^ 2 ./ omega_k)
                ln = dll(eta_pat[p, :] .+ new, i) - 0.5 * sum(new .^ 2 ./ omega_k)
                adapt_prop_k[i, :] .+= 1; total_prop += 1
                if isfinite(ln) && isfinite(lo) && log(rand(rng)) < ln - lo
                    kappa[i, :] .= clamp.(new, -5.0, 5.0)
                    adapt_acc_k[i, :] .+= 1; total_acc += 1
                end
            end
            # η (patient) update — likelihood over the patient's occasions
            for p in 1:n_pat
                old = eta_pat[p, :]; new = old .+ psd_e .* randn(rng, np)
                lo = -0.5 * sum(old .^ 2 ./ omega); ln = -0.5 * sum(new .^ 2 ./ omega)
                for i in pat_occ[p]
                    lo += dll(old .+ kappa[i, :], i); ln += dll(new .+ kappa[i, :], i)
                end
                adapt_prop_e[p, :] .+= 1; total_prop += 1
                if isfinite(ln) && isfinite(lo) && log(rand(rng)) < ln - lo
                    eta_pat[p, :] .= clamp.(new, -5.0, 5.0)
                    adapt_acc_e[p, :] .+= 1; total_acc += 1
                end
            end
        end
        if it % 30 == 0
            for q in 1:np
                rk = mean(adapt_acc_k[:, q] ./ max.(adapt_prop_k[:, q], 1))
                re = mean(adapt_acc_e[:, q] ./ max.(adapt_prop_e[:, q], 1))
                rk < 0.15 && (psd_k[q] = max(psd_k[q] * 0.75, 1e-4))
                rk > 0.50 && (psd_k[q] = min(psd_k[q] * 1.25, 3.0))
                re < 0.15 && (psd_e[q] = max(psd_e[q] * 0.75, 1e-4))
                re > 0.50 && (psd_e[q] = min(psd_e[q] * 1.25, 3.0))
                adapt_acc_k[:, q] .= 0; adapt_prop_k[:, q] .= 0
                adapt_acc_e[:, q] .= 0; adapt_prop_e[:, q] .= 0
            end
        end
        for p in 1:n_pat, q in 1:np
            S1e[p, q] += gamma * (eta_pat[p, q] - S1e[p, q]); S2e[p, q] += gamma * (eta_pat[p, q]^2 - S2e[p, q])
        end
        for i in 1:N, q in 1:np
            S1k[i, q] += gamma * (kappa[i, q] - S1k[i, q]); S2k[i, q] += gamma * (kappa[i, q]^2 - S2k[i, q])
        end
        # ω (BSV) and ω_κ (IOV) with the same burn-in annealing floor as the non-IOV path — disabled
        # for covariate refits (anneal_omega=false) so a covariate can REDUCE the IIV it explains.
        for q in 1:np
            omega_hat   = mean(S2e[:, q]) - mean(S1e[:, q])^2
            omega_k_hat = mean(S2k[:, q]) - mean(S1k[:, q])^2
            fl = it <= opts.n_burnin
            omega[q]   = fl ? max(omega_hat, omega_floor_frac * init_omega[q], 1e-5) : max(omega_hat, 1e-5)
            omega_k[q] = fl ? max(omega_k_hat, omega_floor_frac * init_omega[q] / 2, 1e-5) : max(omega_k_hat, 1e-5)
        end
        if it > opts.n_burnin ÷ 2 && it % opts.mstep_every == 0
            par0 = vcat(raw, betas)
            anc = anchor_raw === nothing ? init_raw : anchor_raw
            function nll(x)
                rp = x[1:np]; bt = x[np+1:end]; tot = 0.0
                for i in 1:N
                    et = S1e[occ_pat[i], :] .+ S1k[i, :]
                    raw_i = rp .+ (K > 0 ? cov_effect_g(cm, bt, i, np) : zeros(np)) .+ et
                    theta = [link_to_theta(raw_i[q], m.links[q]) for q in 1:np]
                    yhat = safe_predict_model(m, theta, subjects[i])
                    any(!isfinite, yhat) && return 1e30
                    var = residual_var(yhat, s_add, s_prop)
                    tot += sum(log.(var) .+ (subjects[i].y .- yhat) .^ 2 ./ var)
                end
                @inbounds for q in 1:np; tot += (q in pin_idx ? pin_lambda : _PRIOR_LAMBDA) * (rp[q] - anc[q])^2; end  # soft prior; strong on pinned
                return isfinite(tot) ? tot : 1e30
            end
            pn, fn, _ = robust_optimize(nll, par0, opts.mstep_maxiter)
            if isfinite(fn)
                for q in 1:np
                    hw = q in pin_idx ? pin_halfwidth : 2.0   # pinned (non-identifiable) params held tight to the anchor
                    raw[q] = clamp(pn[q], anc[q] - hw, anc[q] + hw)
                end
                ka_i = findfirst(q -> m.params[q] in ("KA", "KTR"), 1:np)
                cl_i = findfirst(==("CL"), m.params)
                vc_i = something(findfirst(==("V1"), m.params), findfirst(==("V"), m.params), 0)
                if ka_i !== nothing && cl_i !== nothing && vc_i > 0 &&
                   m.links[ka_i] === :log && m.links[cl_i] === :log && m.links[vc_i] === :log
                    ke = exp(raw[cl_i] - raw[vc_i]); raw[ka_i] < log(1.2 * ke) && (raw[ka_i] = log(1.2 * ke))
                end
                K > 0 && (betas .= clamp.(pn[np+1:end], -4.0, 4.0))
            end
            delta = maximum(abs.(raw .- raw_prev)); raw_prev .= raw; last_delta = delta
            if it > opts.n_burnin
                if delta < conv_tol
                    stable_steps += 1
                    if stable_steps >= conv_patience
                        param_stable = true
                        break
                    end
                else
                    stable_steps = 0
                end
            end
        end
    end
    param_stable = param_stable || (isfinite(last_delta) && last_delta < 10 * conv_tol)
    # eta_map per OCCASION = η_patient + κ_occasion (for SE + diagnostics)
    eta_map = zeros(N, np)
    for i in 1:N
        eta_map[i, :] = S1e[occ_pat[i], :] .+ S1k[i, :]
    end
    # Same residual-error contract as the non-IOV path: estimate the selected additive,
    # proportional or combined σ model by ML on the final conditional residuals.
    if !fix_s_prop
        rs = Float64[]; ps = Float64[]
        for i in 1:N
            raw_i = raw .+ (K > 0 ? cov_effect_g(cm, betas, i, np) : zeros(np)) .+ eta_map[i, :]
            theta = [link_to_theta(raw_i[q], m.links[q]) for q in 1:np]
            yhat = safe_predict_model(m, theta, subjects[i])
            any(!isfinite, yhat) && continue
            append!(rs, subjects[i].y .- yhat); append!(ps, yhat)
        end
        if length(rs) >= 3
            sa, sp, _, _ = fit_residual_error(rs, ps, err_model)
            isfinite(sa) && (s_add = sa)
            isfinite(sp) && (s_prop = sp)
        end
    end
    acceptance = total_acc / max(total_prop, 1)
    nobs = sum(length(s.y) for s in subjects)
    # MARGINAL-Laplace BIC (integrates η_patient + κ_occasion) — rewards variance reduction so
    # covariates are selectable under IOV (replaces the conditional-OFV BIC; audit H4).
    cofv, bic = laplace_bic_iov_g(subjects, occ_pat, pat_occ, m, raw, betas, cm, omega, omega_k,
                                  s_add, s_prop, eta_pat, kappa; sigma_npar=sigma_npar)
    se, rse, fim_cond, max_abs_corr =
        compute_se ? fisher_se_g(subjects, m, raw, betas, cm, omega, s_add, s_prop, eta_map) :
                     (fill(NaN, np + K), fill(NaN, np + K), NaN, NaN)
    theta_pop = [link_to_theta(raw[q], m.links[q]) for q in 1:np]
    @info "IOV fit" model=m.name n_pat=n_pat n_occ=N omega=round.(omega, digits=3) omega_kappa=round.(omega_k, digits=3)
    return SAEMResultG(m.name, m.params, raw, theta_pop, betas, omega, s_add, s_prop,
        err_model, sigma_npar, bic, cofv, se, rse, eta_map, cm.cov_names, nobs, acceptance,
        param_stable && acceptance > 0.05 && acceptance < 0.95, copy(omega_k),
        fim_cond, max_abs_corr)
end

"""Maximum-likelihood fit of the residual error parameters under one error model.

`model` is `:prop` (σ = s_prop·ŷ), `:add` (σ = s_add) or `:combined` (σ² = s_add² + s_prop²·ŷ²).
Returns `(s_add, s_prop, nll, n_par)`.

This replaces a moment estimator on RELATIVE residuals that could only ever produce a proportional
term. `s_add` was never estimated anywhere in the engine: it was passed in as the literal 0.01 and
then exported beside fitted parameters as though it had been estimated — on the simulated sets its
exact agreement with the simulator's 0.01 was pure coincidence and carried no information. The
proportional term was estimated, but crudely and with a hard clamp: on theophylline it came out at
exactly 3.0, its own upper bound, which is a boundary artefact rather than an estimate.
"""
function fit_residual_error(resid::Vector{Float64}, pred::Vector{Float64}, model::Symbol)
    n = length(resid)
    n == 0 && return (0.01, 0.25, NaN, 0)
    ap = abs.(pred)
    # Optimise on the log scale so both terms stay strictly positive without a clamp.
    function nll(x)
        sa = model === :prop ? 1e-8 : exp(x[1])
        sp = model === :add  ? 1e-8 : exp(x[2])
        v = sa^2 .+ (sp^2) .* max.(ap, 1e-8) .^ 2
        any(!isfinite, v) && return 1e30
        val = 0.5 * sum(log.(v) .+ (resid .^ 2) ./ v)
        isfinite(val) ? val : 1e30
    end
    # Start from moment estimates: the additive scale from the raw residual SD, the proportional one
    # from the relative residual SD.
    sd_abs = max(std(resid), 1e-6)
    rel = resid ./ max.(ap, 1e-8)
    sd_rel = max(std(rel), 1e-6)
    x0 = [log(sd_abs), log(sd_rel)]
    xh, fh, _ = robust_optimize(nll, x0, 200)
    isfinite(fh) || (xh = x0; fh = nll(x0))
    s_add  = model === :prop ? 0.0 : exp(xh[1])
    s_prop = model === :add  ? 0.0 : exp(xh[2])
    n_par  = residual_error_npar(model)
    return (s_add, s_prop, fh, n_par)
end

# ── BIC marginal Laplace (généralisé) ────────────────────────────────────────

# `iiv_mask` marks which parameters carry inter-individual variability. A parameter without IIV has
# no η to integrate over and no ω to estimate, so it must leave BOTH the Laplace integral and the
# BIC parameter count — otherwise removing an IIV term looks free, or costly, for the wrong reason.
# `nothing` means "IIV on every parameter", which is the historical behaviour bit for bit.
function laplace_bic_g(subjects, m::PKStructModel, raw, betas, cm::CovModelG, omega, s_add, s_prop;
                       full_hessian::Bool=true, iiv_mask::Union{AbstractVector{Bool},Nothing}=nothing,
                       sigma_npar::Int=1)
    N = length(subjects); np = length(m.params); K = cm.K
    act = iiv_mask === nothing ? collect(1:np) : findall(iiv_mask)
    na = length(act)
    logmarg = 0.0; eta_map = zeros(N, np)
    for i in 1:N
        subj = subjects[i]
        obj(eta) = -subject_logpost_g(eta, subj, m, raw, cm, betas, i, omega, s_add, s_prop)
        if na == 0                      # no random effects: the marginal likelihood IS the likelihood
            logmarg += -Float64(obj(zeros(np)))
            continue
        end
        # Optimise and integrate over the ACTIVE η only; inactive coordinates stay pinned at zero.
        expand(z) = (e = zeros(np); @inbounds for (j, p) in enumerate(act); e[p] = z[j]; end; e)
        objr(z) = obj(expand(z))
        res = try optimize(objr, zeros(na), BFGS(), Optim.Options(iterations=300, g_tol=1e-5))
              catch; optimize(objr, zeros(na), NelderMead(), Optim.Options(iterations=600)) end
        zh = clamp.(Optim.minimizer(res), -5.0, 5.0)
        eh = expand(zh); eta_map[i, :] .= eh
        nll_hat = Float64(objr(zh))
        # FULL Hessian of the negative log-posterior at the mode (not just the diagonal):
        # the diagonal approximation ignores inter-eta correlations and biases the marginal
        # likelihood against models with correlated random effects (e.g. 2-cmt Q/V1/V2),
        # which unfairly inflated their BIC. Mixed partials via central finite differences.
        h = 1e-3; H = zeros(na, na)
        for j in 1:na
            ep = copy(zh); ep[j] += h; em = copy(zh); em[j] -= h
            H[j, j] = (objr(ep) - 2nll_hat + objr(em)) / h^2
        end
        if full_hessian
            for j in 1:na, l in (j+1):na
                epp = copy(zh); epp[j] += h; epp[l] += h
                epm = copy(zh); epm[j] += h; epm[l] -= h
                emp = copy(zh); emp[j] -= h; emp[l] += h
                emm = copy(zh); emm[j] -= h; emm[l] -= h
                hpq = (objr(epp) - objr(epm) - objr(emp) + objr(emm)) / (4 * h^2)
                H[j, l] = hpq; H[l, j] = hpq
            end
        end
        # log|H| via Cholesky when SPD, else clamp eigenvalues positive; final diagonal fallback.
        ld = try
            c = cholesky(Symmetric(H)); 2 * sum(log, diag(c.U))
        catch
            try
                ev = eigvals(Symmetric(H)); sum(log, max.(ev, 1e-8))
            catch
                d = diag(H); sum(log, max.(d, 1e-8))
            end
        end
        isfinite(ld) || (ld = na * log(1 / mean(@view omega[act])))
        logmarg += -nll_hat + (na / 2) * log(2π) - 0.5 * ld
    end
    k = np + K + na + sigma_npar        # θ + β + the ω ACTUALLY estimated + σ parameters
    ofv = -2 * logmarg
    bic = ofv + k * log(Float64(N))
    return ofv, bic, eta_map
end

# Marginal-Laplace BIC for the IOV model — integrates over η_patient AND κ_occasion (joint per-patient
# Laplace over v=[η; κ_1..κ_O] at the SAEM's converged EB mode, so no re-optimisation). Unlike the
# conditional-OFV BIC, this REWARDS variance reduction: a covariate that explains BSV/IOV shrinks Ω/Ω_κ
# and lowers the marginal BIC → covariate selection works under IOV (audit H4 fix). Penalty on the
# patient count (marginal convention).
function laplace_bic_iov_g(subjects, occ_pat::Vector{Int}, pat_occ, m::PKStructModel, raw, betas,
                           cm::CovModelG, omega, omega_k, s_add, s_prop,
                           eta_pat::Matrix{Float64}, kappa::Matrix{Float64}; full_hessian::Bool=true,
                           sigma_npar::Int=1)
    np = length(m.params); K = cm.K; n_pat = length(pat_occ)
    logmarg = 0.0
    for p in 1:n_pat
        occ = pat_occ[p]; O = length(occ); d = np * (1 + O)
        function nlp(v)
            eta = @view v[1:np]
            tot = 0.5 * sum(eta .^ 2 ./ omega .+ log.(2π .* omega))            # patient (BSV) prior
            for (jj, i) in enumerate(occ)
                kap = @view v[np*jj+1:np*jj+np]
                tot += 0.5 * sum(kap .^ 2 ./ omega_k .+ log.(2π .* omega_k))   # occasion (IOV) prior
                raw_i = raw .+ (K > 0 ? cov_effect_g(cm, betas, i, np) : zeros(np)) .+ eta .+ kap
                theta = [link_to_theta(raw_i[q], m.links[q]) for q in 1:np]
                yhat = safe_predict_model(m, theta, subjects[i])
                any(!isfinite, yhat) && return 1e30
                var = residual_var(yhat, s_add, s_prop)
                tot += 0.5 * sum(log.(2π .* var) .+ (subjects[i].y .- yhat) .^ 2 ./ var)
            end
            return tot
        end
        vh = vcat(eta_pat[p, :], (kappa[i, :] for i in occ)...)
        nll_hat = nlp(vh)
        h = 1e-3; H = zeros(d, d)
        for a in 1:d
            ep = copy(vh); ep[a] += h; em = copy(vh); em[a] -= h
            H[a, a] = (nlp(ep) - 2nll_hat + nlp(em)) / h^2
        end
        if full_hessian
            for a in 1:d, b in (a+1):d
                epp = copy(vh); epp[a] += h; epp[b] += h; epm = copy(vh); epm[a] += h; epm[b] -= h
                emp = copy(vh); emp[a] -= h; emp[b] += h; emm = copy(vh); emm[a] -= h; emm[b] -= h
                hab = (nlp(epp) - nlp(epm) - nlp(emp) + nlp(emm)) / (4 * h^2)
                H[a, b] = hab; H[b, a] = hab
            end
        end
        ld = try
            c = cholesky(Symmetric(H)); 2 * sum(log, diag(c.U))
        catch
            try; ev = eigvals(Symmetric(H)); sum(log, max.(ev, 1e-8))
            catch; sum(log, max.(diag(H), 1e-8)) end
        end
        isfinite(ld) || (ld = d * log(1 / mean(omega)))
        logmarg += -nll_hat + (d / 2) * log(2π) - 0.5 * ld
    end
    k = np + K + np + np + sigma_npar   # fixed θ + β + Ω(BSV) + Ω_κ(IOV) + σ parameters
    ofv = -2 * logmarg
    return ofv, ofv + k * log(Float64(n_pat))
end

function fisher_se_g(subjects, m::PKStructModel, raw, betas, cm::CovModelG, omega, s_add, s_prop,
                     eta_map::Matrix{Float64})
    np = length(m.params); K = cm.K; nfp = np + K
    nfp == 0 && return Float64[], Float64[], NaN, NaN
    # Gauss-Newton / FOCE observed information from SMOOTH prediction sensitivities at the
    # empirical-Bayes etas — NOT a finite-difference Hessian of the (stochastic, noisy)
    # marginal likelihood, which gives garbage second derivatives.
    # G_i = d yhat_i / d(pop params, betas).
    #
    # E3: this used to accumulate  FIM = sum_ij G_ij G_ij' / var_ij, i.e. weighting by the RESIDUAL
    # variance alone. That conditions on the empirical-Bayes etas as if they were KNOWN, which
    # discards the between-subject uncertainty entirely and inflates the information. Since IIV
    # normally dominates residual error in PK, the inflation is large: RSE came out ~16% where a
    # bootstrap measured 32.5%, and the truth was excluded by up to 15 sigma.
    #
    # The population (marginal) FIM weights by the MARGINAL variance of y_i instead
    # (FO/FOCE, Retout & Mentre; this is what PFIM/PopED compute and what Monolix approximates
    # stochastically):
    #     V_i   = Z_i * Omega * Z_i' + Sigma_i
    #     FIM  += G_i' * V_i^-1 * G_i
    # eta enters the model exactly like the population raw parameters (raw_i = raw + cov + eta),
    # so Z_i = d yhat_i / d eta_i is precisely the STRUCTURAL block G_i[:, 1:np] — no extra
    # sensitivity pass is needed. NOTE: `omega` holds VARIANCES here, not SDs (cf. l.591, l.718),
    # so Omega = Diagonal(omega). Parameters whose IIV was switched off carry _IIV_OFF_VAR and
    # therefore contribute ~0, which is the correct behaviour: for those, conditioning IS exact.
    par0 = vcat(raw, betas); hfd = 1e-4
    om = zeros(np)
    for p in 1:min(np, length(omega))
        o = omega[p]
        om[p] = (isfinite(o) && o > 0) ? o : 0.0
    end
    FIM = zeros(nfp, nfp)
    for i in eachindex(subjects)
        subj = subjects[i]
        nt = length(subj.y); nt == 0 && continue
        eta_i = i <= size(eta_map, 1) ? eta_map[i, :] : zeros(np)
        yhat_of(rp, bt) = begin
            raw_i = rp .+ (K > 0 ? cov_effect_g(cm, bt, i, np) : zeros(np)) .+ eta_i
            theta = [link_to_theta(raw_i[p], m.links[p]) for p in 1:np]
            safe_predict_model(m, theta, subj)
        end
        y0 = yhat_of(raw, betas)
        any(!isfinite, y0) && continue
        var = residual_var(y0, s_add, s_prop)
        G = zeros(nt, nfp)
        for k in 1:np
            rp = copy(raw); rp[k] += hfd
            yk = yhat_of(rp, betas)
            any(!isfinite, yk) && continue
            G[:, k] = (yk .- y0) ./ hfd
        end
        for k in 1:K
            bt = copy(betas); bt[k] += hfd
            yk = yhat_of(raw, bt)
            any(!isfinite, yk) && continue
            G[:, np+k] = (yk .- y0) ./ hfd
        end
        keep = [j for j in 1:nt if isfinite(var[j]) && var[j] > 0 && all(isfinite, @view G[j, :])]
        isempty(keep) && continue
        Gk = G[keep, :]
        Zk = @view Gk[:, 1:np]
        Vi = Zk * Diagonal(om) * Zk'
        for (a, j) in enumerate(keep)
            Vi[a, a] += var[j]
        end
        # V_i is PSD by construction; a Cholesky is the stable solve. Fall back to a jittered
        # symmetric solve rather than dropping the subject, so no information is silently lost.
        sol = try
            cholesky(Symmetric(Vi)) \ Gk
        catch
            jit = 1e-10 * max(tr(Vi) / length(keep), 1.0)
            try Symmetric(Vi + jit * I(length(keep))) \ Gk catch; nothing end
        end
        sol === nothing && continue
        contrib = Gk' * sol
        all(isfinite, contrib) || continue
        FIM .+= contrib
    end
    se = fill(NaN, nfp)
    # B5: near-singular FIM (collinear sensitivities, e.g. 2cmt Q/V2) blows up SE -> absurd RSE.
    # Add a small Tikhonov ridge scaled to the FIM when ill-conditioned so the inverse is stable.
    Fsym = Symmetric(FIM)
    ridge = 0.0
    # Keep the condition number: it is the identifiability signal, not just a ridging trigger. A
    # flat/ridged likelihood (the 2-cmt volume trade-off) yields a near-singular FIM and a huge cond
    # long before the BIC notices anything.
    fim_cond = try cond(Fsym) catch; Inf end
    if !isfinite(fim_cond) || fim_cond > 1e10
        ridge = 1e-6 * (tr(FIM) / max(nfp, 1))
    end
    cov = try
        inv(ridge > 0 ? Symmetric(FIM + ridge * I(nfp)) : Fsym)
    catch
        try inv(Symmetric(FIM) + 1e-8 * I(nfp)) catch; nothing end
    end
    if cov !== nothing
        for j in 1:nfp
            se[j] = (isfinite(cov[j, j]) && cov[j, j] > 0) ? sqrt(cov[j, j]) : NaN
        end
    end
    # Max |correlation| between STRUCTURAL estimates. When V1 trades against V2/Q along the ridge,
    # this reaches ~1 while each marginal SE can still look survivable.
    max_abs_corr = 0.0
    if cov !== nothing
        for i in 1:np, j in i+1:np
            di, dj = cov[i, i], cov[j, j]
            (isfinite(di) && isfinite(dj) && di > 0 && dj > 0) || continue
            r = cov[i, j] / sqrt(di * dj)
            isfinite(r) && (max_abs_corr = max(max_abs_corr, abs(r)))
        end
    end
    rse = fill(NaN, nfp)
    for j in 1:np
        # delta-method : pour lien log, RSE(theta) ≈ SE(raw)·100 ; pour F (unit),
        # SE(F) ≈ SE(raw)·F·(1-F).
        if m.links[j] === :unit
            Fj = link_to_theta(par0[j], :unit)
            rse[j] = isfinite(se[j]) ? se[j] * (1 - Fj) * 100 : NaN
        else
            rse[j] = isfinite(se[j]) ? se[j] * 100 : NaN
        end
    end
    for j in np+1:nfp
        b = abs(par0[j]); rse[j] = (isfinite(se[j]) && b > 1e-6) ? se[j] / b * 100 : NaN
    end
    # B5: cap absurd RSE at a sentinel (parameter effectively non-estimable) — avoids 195848%.
    for j in 1:nfp
        isfinite(rse[j]) && rse[j] > 999.9 && (rse[j] = 999.9)
    end
    return se, rse, fim_cond, max_abs_corr
end

# ── Init raw depuis valeurs naturelles ───────────────────────────────────────

function init_raw_for(m::PKStructModel; overrides::Dict{String,Float64}=Dict{String,Float64}())
    nat = default_init_natural(m)
    return [theta_to_link(get(overrides, p, nat[p]), m.links[i]) for (i, p) in enumerate(m.params)]
end
