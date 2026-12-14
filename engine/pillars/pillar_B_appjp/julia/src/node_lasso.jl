# ─────────────────────────────────────────────────────────────────────────────
# node_lasso.jl — Automated structural discovery via low-dimensional Neural ODE
# + LASSO (Bräm et al. 2026, CPT:PSP, doi:10.1002/psp4.70285), self-contained in
# Julia (only Optim). SEPARATE from the SAEM core — cannot destabilise it.
#
# Method (4 steps):
#   1. Fit a low-dim NODE  dX/dt = fNNˣ(X) + X0·fNNᵗ(t)  to the data (NN = small MLP).
#   2. Generate DERIVATIVE DATA: evaluate fNNˣ over a grid of X, fNNᵗ over a grid of t.
#   3. LASSO over a PK-plausible candidate library {const, linear, exp(u·I), Emax}
#      → parsimonious set of explicit functions (L1 drops the rest).
#   4. The selected functions ARE the proposed structural ODE (no latent compartment).
#
# For a 2-cmt (bi-exponential) central compartment the method recovers
#   dX/dt = -r·X - q·e^(-p·t)   (linear + time-exponential), whose explicit solution
# equals the standard 2-cmt central compartment — exactly the paper's result.
# Research-only.
# ─────────────────────────────────────────────────────────────────────────────

# ---- tiny MLP: 1 input → H tanh hidden → 1 linear output -------------------
struct MLP
    H::Int
end
nparams(net::MLP) = 3 * net.H + 1   # W1(H), b1(H), W2(H), b2(1)
function (net::MLP)(p::AbstractVector, x::Real)
    H = net.H
    W1 = @view p[1:H]; b1 = @view p[H+1:2H]; W2 = @view p[2H+1:3H]; b2 = p[3H+1]
    s = b2
    @inbounds for j in 1:H
        s += W2[j] * tanh(W1[j] * x + b1[j])
    end
    return s
end

# ---- low-dim NODE state integration (RK4) ---------------------------------
# dX/dt = fX(pX, X) + X0 * fT(pT, t).  Returns X at each t in `times` (sorted, from 0).
function integrate_node(fX::MLP, fT::MLP, pX, pT, X0, times; nsub::Int=4)
    X = X0; out = similar(times); tprev = 0.0
    rhs(Xv, tv) = fX(pX, Xv) + X0 * fT(pT, tv)
    for (k, tk) in enumerate(times)
        h = (tk - tprev) / nsub
        for _ in 1:nsub
            k1 = rhs(X, tprev); k2 = rhs(X + 0.5h*k1, tprev + 0.5h)
            k3 = rhs(X + 0.5h*k2, tprev + 0.5h); k4 = rhs(X + h*k3, tprev + h)
            X += h * (k1 + 2k2 + 2k3 + k4) / 6; tprev += h
        end
        out[k] = X
    end
    return out
end

# ---- step 1: fit the NODE to (times, conc) for one averaged profile --------
# conc is the central concentration; V scales AC=conc*V. We model X=conc directly
# (V folded into the learned dynamics) — adequate for structural discovery.
function fit_node(times::Vector{Float64}, conc::Vector{Float64}; H::Int=5, seed::Int=1, maxit::Int=400)
    fX = MLP(H); fT = MLP(H); nX = nparams(fX); nT = nparams(fT)
    X0 = conc[1] > 0 ? conc[1] : maximum(conc)
    rng = MersenneTwister(seed)
    p0 = 0.1 .* randn(rng, nX + nT)
    sc = maximum(abs, conc) + 1e-9
    function loss(p)
        pX = @view p[1:nX]; pT = @view p[nX+1:end]
        pred = try integrate_node(fX, fT, pX, pT, X0, times) catch; return 1e30 end
        any(!isfinite, pred) && return 1e30
        sum(((pred .- conc) ./ sc) .^ 2) + 1e-4 * sum(p .^ 2)   # tiny ridge on weights
    end
    res = try
        optimize(loss, p0, BFGS(), Optim.Options(iterations=maxit, allow_f_increases=true, g_tol=1e-6))
    catch
        optimize(loss, p0, NelderMead(), Optim.Options(iterations=maxit*3))
    end
    p = Optim.minimizer(res)
    return (fX=fX, fT=fT, pX=p[1:nX], pT=p[nX+1:end], X0=X0, loss=Optim.minimum(res))
end

# ---- candidate function library on an input grid I -------------------------
# Returns (names, design matrix columns) for const, linear, exp(u·I) (grid of u), Emax (grid).
function candidate_library(I::Vector{Float64})
    names = String[]; cols = Vector{Float64}[]
    push!(names, "const"); push!(cols, ones(length(I)))
    push!(names, "linear"); push!(cols, copy(I))
    span = maximum(I) - minimum(I); span = span > 0 ? span : 1.0
    for u in (-2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0) ./ span
        push!(names, "exp(u=$(round(u,digits=3)))"); push!(cols, exp.(u .* I))
    end
    imax = maximum(abs, I) + 1e-9
    for e50 in (0.2, 0.5, 1.0) .* imax
        push!(names, "Emax(E50=$(round(e50,digits=2)))"); push!(cols, abs.(I) ./ (e50 .+ abs.(I)))
    end
    return names, reduce(hcat, cols)
end

# ---- step 3: LASSO (coordinate descent + soft-threshold) over a λ-path -----
soft(z, γ) = sign(z) * max(abs(z) - γ, 0.0)
function lasso_path(Xmat::Matrix{Float64}, y::Vector{Float64}; nλ::Int=40)
    n, p = size(Xmat)
    μ = vec(mean(Xmat, dims=1)); Xc = Xmat .- μ'; yc = y .- mean(y)
    colnorm = vec(sum(Xc .^ 2, dims=1)) .+ 1e-12
    λmax = maximum(abs.(Xc' * yc)) / n
    λs = exp.(range(log(λmax + 1e-9), log(λmax * 1e-3 + 1e-12), length=nλ))
    best = (bic=Inf, β=zeros(p), λ=λmax, k=0)
    β = zeros(p)
    for λ in λs
        for _ in 1:200
            βold = copy(β)
            for j in 1:p
                r = yc .- Xc * β .+ Xc[:, j] .* β[j]
                β[j] = soft(sum(Xc[:, j] .* r) / n, λ) / (colnorm[j] / n)
            end
            maximum(abs.(β .- βold)) < 1e-7 && break
        end
        rss = sum((yc .- Xc * β) .^ 2); k = count(!=(0.0), β)
        bic = n * log(rss / n + 1e-12) + k * log(n)   # paper's adjusted BIC (Eq. 9)
        bic < best.bic && (best = (bic=bic, β=copy(β), λ=λ, k=k))
    end
    return best
end

# ---- distil a residual SIGNAL onto an explicit form over candidate FEATURES -
# Multi-feature LASSO (replaces free PySR). Returns (terms, fitted, expr).
function lasso_distill(signal::Vector{Float64}, feats::Matrix{Float64}, names::Vector{String})
    (isempty(names) || all(!isfinite, signal)) && return (Tuple{String,Float64}[], zeros(length(signal)), "0")
    best = lasso_path(feats, signal)
    μ = vec(mean(feats, dims=1))
    fitted = (feats .- μ') * best.β .+ mean(signal)
    terms = [(names[j], round(best.β[j], digits=4)) for j in eachindex(names) if best.β[j] != 0.0]
    expr = isempty(terms) ? "0" : join(["$(c)*$(n)" for (n, c) in terms], " + ")
    return terms, fitted, expr
end

# Build candidate covariate features for SHAPE discovery (linear vs log vs quadratic). For each
# continuous covariate, emit standardized linear, log-ratio and quadratic columns so LASSO can
# reveal whether the covariate effect is non-linear. `vals[c]` = covariate vector (per subject).
function covariate_shape_features(vals::Dict{String,Vector{Float64}})
    names = String[]; cols = Vector{Float64}[]
    for (c, v) in vals
        fin = filter(isfinite, v)
        length(unique(fin)) > 3 || continue
        med = median(fin); sc = std(fin); sc = sc > 0 ? sc : 1.0
        z = [isfinite(x) ? (x - med) / sc : 0.0 for x in v]
        push!(names, c); push!(cols, z)                          # linear
        push!(names, "$(c)^2"); push!(cols, z .^ 2)              # quadratic (non-linearity probe)
        if all(x -> x > 0, fin)
            push!(names, "log($(c))"); push!(cols, [isfinite(x) && x > 0 ? log(x / med) : 0.0 for x in v])
        end
    end
    isempty(cols) && return names, zeros(length(first(values(vals))), 0)
    return names, reduce(hcat, cols)
end

# ---- full NODE-LASSO on one profile ---------------------------------------
function node_lasso(times::Vector{Float64}, conc::Vector{Float64}; H::Int=5, seed::Int=1)
    nd = fit_node(times, conc; H=H, seed=seed)
    # derivative data for fX over a grid of X, fT over a grid of t
    Xgrid = collect(range(minimum(conc), maximum(conc), length=60))
    tgrid = collect(range(0.0, maximum(times), length=60))
    dX = [nd.fX(nd.pX, x) for x in Xgrid]
    dT = [nd.fT(nd.pT, t) for t in tgrid]
    nX, AX = candidate_library(Xgrid); fitX = lasso_path(AX, dX)
    nT, AT = candidate_library(tgrid); fitT = lasso_path(AT, dT)
    selX = [(nX[j], round(fitX.β[j], digits=4)) for j in 1:length(nX) if fitX.β[j] != 0.0]
    selT = [(nT[j], round(fitT.β[j], digits=4)) for j in 1:length(nT) if fitT.β[j] != 0.0]
    return (node_loss=nd.loss, fX_terms=selX, fT_terms=selT)
end
