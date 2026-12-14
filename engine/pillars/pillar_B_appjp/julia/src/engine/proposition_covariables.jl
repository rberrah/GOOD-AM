# ─────────────────────────────────────────────────────────────────────────────
# M3 v2 — LA PROPOSITION DES COVARIABLES, SANS SAEM (O, 31/10 ; priorité du propriétaire).
#
# Le M3 par étages paie un ajustement SAEM COMPLET par candidat et par pas : sur F3 (1711179_35,
# 2cmt_lag_mm_Ffix, 99 sujets), UN pas a coûté 11 h 40 (12 candidats × 3 graines). La conception
# d'origine (pipeline.jl::main2, M3c) proposait d'abord, sans SAEM, et ne faisait confirmer au SAEM
# que les propositions — c'est aussi le schéma de SAMBA (Prague & Lavielle, CPT:PSP 2022) : régresser
# les paramètres individuels sur les covariables, paramètre par paramètre, puis ajuster le modèle joint.
#
# CE QUE CETTE FONCTION LIT : les MODES conditionnels η̂ (`EngineFit.eta_laplace`) au point du modèle
# de base — jamais `eta_map` (= s1, la moyenne approchée, nulle en évaluation seule) ni `eta_mean`
# (L27 : sur KA, dix sujets sur 49 changent de signe entre les deux).
#
# PAR DOMAINE, tiré des paramètres de la STRUCTURE et non du Pilier A (décision du propriétaire, 98060bf4 : B
# tourne sans A) — `PROPOSITION_DOMAINES` ci-dessous, sur les paramètres à IIV :
#   1. linéaire : par paramètre, pas à pas avant-arrière par moindres carrés et BIC (`pas_a_pas_bic`, la
#      règle de SAMBA) sur les covariables transformées comme M3 (`_m3_transformed_covariates`) ;
#   2. réseau à largeur CROISSANTE (1, 2, 4, 8), η̂ du domaine ~ f(covariables), erreur HORS PLI avec
#      des plis PAR PATIENT. Une largeur n'est retenue que si elle bat le linéaire hors pli avec la marge
#      écrite ci-dessous AVANT toute mesure (A10 : sur F3 le réseau perdait contre le linéaire et émettait
#      quand même onze candidates) ;
#   3. réseau retenu → `lasso_distill` sur la bibliothèque de formes (linéaire, carré, log) propose la
#      forme ; sinon la proposition est celle du lasso linéaire ;
# Le hors-domaine est permis : la sélection d'un paramètre voit toutes les covariables. Un paramètre à IIV
# qu'aucun domaine ne nomme n'est pas tu : il est listé dans `parametres_hors_domaine`.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

# `M3_DOMAIN_PARAMS` (m3_covariates.jl) n'a pas F : un F à IIV y tomberait hors de tout domaine, en silence.
const PROPOSITION_DOMAINES = Dict{String,Vector{String}}(
    "absorption"   => ["KA", "KTR", "MTT", "TLAG", "ALAG", "DUR", "F", "F1"],
    "distribution" => ["V", "V1", "V2", "VP", "Q"],
    "elimination"  => ["CL", "VMAX", "KM"])
const PROPOSITION_LARGEURS = (1, 2, 4, 8)
const PROPOSITION_MARGE = 0.95          # erreur hors pli réseau / linéaire, à atteindre ou passer sous
const PROPOSITION_PART_TIRAGES = 0.95   # part des tirages PAR PATIENT où le réseau fait mieux
const PROPOSITION_K_PLIS = 5
const PROPOSITION_LAMBDA = 1e-3         # pénalité L2 des poids du réseau
const PROPOSITION_GRAINE = 20261031

"""Plis par PATIENT : tous les sujets (profils, occasions) d'un même patient tombent dans le même pli."""
function plis_par_patient(groupes::AbstractVector{<:AbstractString}, k::Int=PROPOSITION_K_PLIS)
    pats = shuffle(MersenneTwister(PROPOSITION_GRAINE), sort(unique(String.(groupes))))
    k = min(k, length(pats))
    pli = Dict(p => mod1(i, k) for (i, p) in enumerate(pats))
    return [pli[String(g)] for g in groupes]
end

_avec_constante(X) = hcat(ones(size(X, 1)), X)

_bic_ols(A, y, n=length(y)) = (r = y .- A * ((A' * A + 1e-10I) \ (A' * y));
                               n * log(sum(abs2, r) / n + 1e-300) + size(A, 2) * log(n))

"""Sélection pas à pas avant-arrière sur η̂ par moindres carrés et BIC (n log(RSS/n) + k log n), la règle de
SAMBA. Un lasso dont le BIC est lu sur les résidus RÉTRÉCIS admet de petits termes (fumée F1a_r01 : trois
coefficients ≤ 0,055 à côté de l'effet vrai) ; le moindre carré sur le support ne le fait pas.
Rend (indices retenus, coefficients des moindres carrés sur ce support)."""
function pas_a_pas_bic(Z::Matrix{Float64}, y::Vector{Float64}; n_eff::Int=length(y))
    S = Int[]
    bic(S) = _bic_ols(_avec_constante(Z[:, S]), y, n_eff)
    b = bic(S)
    while true
        cand = [(bic(vcat(S, j)), j) for j in axes(Z, 2) if !(j in S)]
        retrait = [(bic(setdiff(S, [j])), -j) for j in S]
        best = minimum(vcat(cand, retrait); init=(Inf, 0))
        best[1] < b - 1e-9 || break
        b = best[1]; S = best[2] > 0 ? vcat(S, best[2]) : setdiff(S, [-best[2]])
    end
    sort!(S)
    A = _avec_constante(Z[:, S])
    β = (A' * A + 1e-10I) \ (A' * y)
    return S, β[2:end]
end

"""Prédiction linéaire hors pli (moindres carrés, une colonne par paramètre du domaine)."""
function _oof_lineaire(X::Matrix{Float64}, Y::Matrix{Float64}, plis::Vector{Int})
    P = similar(Y)
    for f in unique(plis)
        tr, te = plis .!= f, plis .== f
        A = _avec_constante(X[tr, :])
        B = (A' * A + 1e-8I) \ (A' * Y[tr, :])
        P[te, :] = _avec_constante(X[te, :]) * B
    end
    return P
end

function _mlp_deplie(p, q, H, m)
    i = 0
    W1 = reshape(view(p, i+1:i+H*q), H, q); i += H*q
    b1 = view(p, i+1:i+H); i += H
    W2 = reshape(view(p, i+1:i+m*H), m, H); i += m*H
    b2 = view(p, i+1:i+m)
    return W1, b1, W2, b2
end

"""Réseau à une couche cachée tanh, sorties multiples, ajusté par L-BFGS (gradient analytique).
`X` : n×q standardisé, `Y` : n×m, `w` : poids par sortie (1/variance). Trois départs, le meilleur gardé."""
function _ajuster_mlp(X::Matrix{Float64}, Y::Matrix{Float64}, w::Vector{Float64}, H::Int)
    n, q = size(X); m = size(Y, 2); Xt = permutedims(X); Yt = permutedims(Y)
    np_ = H*q + H + m*H + m
    function fg!(F, G, p)
        W1, b1, W2, b2 = _mlp_deplie(p, q, H, m)
        Hh = tanh.(W1 * Xt .+ b1); O = W2 * Hh .+ b2
        R = O .- Yt
        if G !== nothing
            dO = (2 / n) .* (w .* R)
            gW1, gb1, gW2, gb2 = _mlp_deplie(G, q, H, m)
            gW2 .= dO * Hh' .+ 2PROPOSITION_LAMBDA .* W2
            gb2 .= vec(sum(dO, dims=2))
            dA = (W2' * dO) .* (1 .- Hh .^ 2)
            gW1 .= dA * Xt' .+ 2PROPOSITION_LAMBDA .* W1
            gb1 .= vec(sum(dA, dims=2))
        end
        return sum(w .* R .^ 2) / n + PROPOSITION_LAMBDA * (sum(abs2, W1) + sum(abs2, W2))
    end
    f(p) = fg!(0.0, nothing, p)
    g!(G, p) = (fg!(nothing, G, p); G)
    rng = MersenneTwister(PROPOSITION_GRAINE + H)
    meilleur, pm = Inf, zeros(np_)
    for _ in 1:3
        r = Optim.optimize(f, g!, 0.3 .* randn(rng, np_), Optim.LBFGS(), Optim.Options(iterations=500))
        Optim.minimum(r) < meilleur && ((meilleur, pm) = (Optim.minimum(r), Optim.minimizer(r)))
    end
    return Xn -> (W = _mlp_deplie(pm, q, H, m);
                  permutedims(W[3] * tanh.(W[1] * permutedims(Xn) .+ W[2]) .+ W[4]))
end

function _oof_mlp(X::Matrix{Float64}, Y::Matrix{Float64}, w::Vector{Float64}, plis::Vector{Int}, H::Int)
    P = similar(Y)
    for f in unique(plis)
        tr, te = plis .!= f, plis .== f
        μ = mean(X[tr, :], dims=1); σ = std(X[tr, :], dims=1); σ[σ .< 1e-12] .= 1.0
        g = _ajuster_mlp((X[tr, :] .- μ) ./ σ, Y[tr, :], w, H)
        P[te, :] = g((X[te, :] .- μ) ./ σ)
    end
    return P
end

"""Rapport d'erreur hors pli réseau/linéaire et part des tirages PAR PATIENT où le réseau fait mieux."""
function _rapport_par_patient(e_nn::Vector{Float64}, e_lin::Vector{Float64}, groupes, B::Int=2000)
    pats = sort(unique(String.(groupes)))
    idx = Dict(p => findall(==(p), String.(groupes)) for p in pats)
    sn = Dict(p => sum(e_nn[idx[p]]) for p in pats); sl = Dict(p => sum(e_lin[idx[p]]) for p in pats)
    rng = MersenneTwister(PROPOSITION_GRAINE)
    mieux = 0
    for _ in 1:B
        t = rand(rng, pats, length(pats))
        mieux += sum(sn[p] for p in t) < sum(sl[p] for p in t)
    end
    return sum(e_nn) / sum(e_lin), mieux / B
end

"""Les colonnes de forme d'un domaine : la bibliothèque de `covariate_shape_features` pour les
covariables continues (valeurs brutes), et la colonne telle quelle pour une binaire."""
function _colonnes_de_forme(brutes::Dict{String,Vector{Float64}}, transformed)
    cont = Dict(c => v for (c, v) in brutes if haskey(transformed, c) && transformed[c].kind != "binary")
    noms, F = covariate_shape_features(cont)
    for c in sort(collect(keys(transformed)))
        transformed[c].kind == "binary" || continue
        push!(noms, c); F = hcat(F, transformed[c].z)
    end
    return noms, F
end

_cov_du_terme(t) = (s = replace(t, r"^log\(" => "", r"\)$" => "", r"\^2$" => ""); s)
_forme_du_terme(t) = startswith(t, "log(") ? "log" : endswith(t, "^2") ? "carre" : "lineaire"

"""Un niveau de lignes (sujets, ou patients après agrégation) : linéaire et réseau par domaine."""
function _proposer_niveau(eta::Matrix{Float64}, param_names::Vector{String}, iiv_mask::Vector{Bool},
                          transformed, brutes::Dict{String,Vector{Float64}},
                          groupes::AbstractVector{<:AbstractString})
    covs = sort(collect(keys(transformed)))
    Z = isempty(covs) ? zeros(size(eta, 1), 0) : reduce(hcat, [transformed[c].z for c in covs])
    plis = plis_par_patient(groupes)
    out = Dict{String,Any}("covariables" => covs, "n_sujets" => size(eta, 1),
                           "n_patients" => length(unique(groupes)), "k_plis" => maximum(plis),
                           "marge" => PROPOSITION_MARGE, "part_tirages" => PROPOSITION_PART_TIRAGES,
                           "largeurs" => collect(PROPOSITION_LARGEURS), "domaines" => Dict{String,Any}())
    propositions = Dict{String,Any}[]
    nommes = Set(vcat(values(PROPOSITION_DOMAINES)...))
    out["parametres_hors_domaine"] = [p for (j, p) in enumerate(param_names)
                                      if iiv_mask[j] && !(uppercase(p) in nommes)]
    for (dom, membres) in sort(collect(PROPOSITION_DOMAINES))
        ps = [p for (j, p) in enumerate(param_names) if uppercase(p) in membres && iiv_mask[j]]
        (isempty(ps) || isempty(covs)) && continue
        J = [findfirst(==(p), param_names) for p in ps]
        Y = eta[:, J]; w = [1 / max(var(Y[:, k]), 1e-12) for k in axes(Y, 2)]
        Pl = _oof_lineaire(Z, Y, plis)
        e_lin = vec(sum(w' .* (Y .- Pl) .^ 2, dims=2))
        larg = Dict{String,Any}[]; retenue = 0
        for H in PROPOSITION_LARGEURS
            Pn = _oof_mlp(Z, Y, w, plis, H)
            e_nn = vec(sum(w' .* (Y .- Pn) .^ 2, dims=2))
            ρ, part = _rapport_par_patient(e_nn, e_lin, groupes)
            passe = ρ <= PROPOSITION_MARGE && part >= PROPOSITION_PART_TIRAGES
            push!(larg, Dict("largeur" => H, "rapport_hors_pli" => ρ, "part_tirages_mieux" => part,
                             "passe" => passe))
            passe && retenue == 0 && (retenue = H)
        end
        d = Dict{String,Any}("parametres" => ps, "erreur_hors_pli_lineaire" => sum(e_lin) / length(e_lin),
                             "reseau" => larg, "largeur_retenue" => retenue,
                             "voie" => retenue == 0 ? "lineaire" : "reseau_distille")
        noms_f, F = retenue == 0 ? (String[], zeros(0, 0)) : _colonnes_de_forme(brutes, transformed)
        for (k, p) in enumerate(ps)
            y = Y[:, k]
            termes = if retenue == 0
                S, β = pas_a_pas_bic(Z, y)
                [(covs[j], "lineaire", β[k]) for (k, j) in enumerate(S)]
            else
                t, _, _ = lasso_distill(y, F, noms_f)
                [(_cov_du_terme(n), _forme_du_terme(n), c) for (n, c) in t]
            end
            for (c, forme, coef) in termes
                push!(propositions, Dict{String,Any}("cov" => c, "par" => p, "domaine" => dom,
                    "forme" => forme, "coef" => coef, "voie" => d["voie"]))
            end
        end
        out["domaines"][dom] = d
    end
    return out, propositions
end

"""La part INTRA-patient d'une covariable qui varie entre les profils d'un même patient : écarts à la
moyenne du patient (estimateur « within »), sur les patients à ≥ 2 profils, BIC à n = Σ(nₚ − 1)."""
function _proposer_intra(eta::Matrix{Float64}, param_names::Vector{String}, iiv_mask::Vector{Bool},
                         transformed, lignes::Vector{Vector{Int}})
    multi = [r for r in lignes if length(r) >= 2]
    covs = sort([c for (c, t) in transformed if any(r -> length(unique(t.z[r])) > 1, multi)])
    props = Dict{String,Any}[]
    (isempty(multi) || isempty(covs)) && return props, covs
    ecart(v) = reduce(vcat, [v[r] .- mean(v[r]) for r in multi])
    X = reduce(hcat, [ecart(transformed[c].z) for c in covs])
    n_eff = sum(length(r) - 1 for r in multi)
    for (j, p) in enumerate(param_names)
        dom = findfirst(m -> uppercase(p) in m, PROPOSITION_DOMAINES)
        (iiv_mask[j] && dom !== nothing) || continue
        S, β = pas_a_pas_bic(X, ecart(eta[:, j]); n_eff=n_eff)
        for (k, i) in enumerate(S)
            push!(props, Dict{String,Any}("cov" => covs[i], "par" => p, "domaine" => dom, "forme" => "lineaire",
                                          "coef" => β[k], "voie" => "intra_patient"))
        end
    end
    return props, covs
end

"""
    proposer_covariables(eta, param_names, iiv_mask, transformed, brutes, groupes)

`eta` : n×np, les MODES (`eta_laplace`), dans l'ordre de `param_names`. `transformed` : la sortie de
`_m3_transformed_covariates`. `brutes` : covariable → valeurs brutes (pour la bibliothèque de formes).
`groupes` : le patient de chaque sujet. Rend un Dict sérialisable.

⚠️ UN PATIENT N'EST PAS PLUSIEURS SUJETS (seconde lecture, O, 31/10). Sur F3, 99 profils pour 34 patients
sans IOV : chaque patient comptait ~3 fois dans la vraisemblance du pas à pas, et la proposition était trop
large (11 paires). Quand un patient porte plusieurs sujets, l'effet ENTRE patients se teste sur UNE ligne par
patient (moyenne de ses modes et de ses covariables, n = n_patients), et l'effet INTRA-patient d'une
covariable qui varie se teste à part (`_proposer_intra`). Un sujet par patient : le chemin est EXACTEMENT
celui de la première lecture (a0b072f4), sans agrégation."""
function proposer_covariables(eta::Matrix{Float64}, param_names::Vector{String}, iiv_mask::Vector{Bool},
                              transformed, brutes::Dict{String,Vector{Float64}},
                              groupes::AbstractVector{<:AbstractString})
    g = String.(groupes)
    pats = unique(g)                                   # ordre de première apparition
    if length(pats) == length(g)
        out, propositions = _proposer_niveau(eta, param_names, iiv_mask, transformed, brutes, g)
        out["agregation"] = "aucune : un sujet par patient"
    else
        lignes = [findall(==(p), g) for p in pats]
        moy(v) = [mean(v[r]) for r in lignes]
        etaP = reduce(vcat, [mean(eta[r, :], dims=1) for r in lignes])
        trP = Dict(c => (z=moy(t.z), kind=t.kind) for (c, t) in transformed)
        out, propositions = _proposer_niveau(etaP, param_names, iiv_mask, trP,
                                             Dict(c => moy(v) for (c, v) in brutes), pats)
        intra, variables = _proposer_intra(eta, param_names, iiv_mask, transformed, lignes)
        append!(propositions, intra)
        out["n_sujets"] = length(g)
        out["agregation"] = "une ligne par patient pour l'effet entre patients ; part intra-patient à part"
        out["covariables_variables_dans_le_patient"] = variables
    end
    sort!(propositions, by=x -> (x["domaine"], -abs(x["coef"])))
    # Une même paire peut sortir sous deux formes : on la compte une fois (le SAEM ajuste la paire).
    vu = Set{Tuple{String,String}}()
    for x in propositions
        x["doublon"] = (x["cov"], x["par"]) in vu; push!(vu, (x["cov"], x["par"]))
    end
    out["propositions"] = propositions
    out["n_paires_proposees"] = length(vu)
    return out
end
