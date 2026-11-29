# ─────────────────────────────────────────────────────────────────────────────
# LES TRAITS D'UN AJUSTEMENT DE RÉFÉRENCE que la ligne de diagnostics ne porte pas encore :
# les SÉRIES des CWRES et le SPECTRE de la Fisher. Pour le proposeur L14 B (O, protocole 444334bb).
#
# Le propriétaire demande un classeur qui lise ce qu'un pharmacométricien lit après un 1-cmt et un
# 2-cmt de référence. La ligne `fit_feature_row_engine` porte déjà les pentes des CWRES contre le temps
# par phase, le conditionnement de la Fisher, les rétrécissements ; il manquait deux lectures :
#   · les SÉRIES (test de Wald-Wolfowitz sur le signe des CWRES, dans l'ordre du temps, PAR SUJET puis
#     cumulé) : trop peu de séries = des résidus qui serpentent = une structure qui manque une phase ;
#   · le SPECTRE de la Fisher des effets fixes, valeur propre par valeur propre, et non son seul
#     conditionnement : DEUX directions mal informées ne se voient pas dans un rapport max/min.
#
# UNE SEULE FONCTION, appelée par la chaîne sur ses ajustements de référence ET par le calcul après
# coup du corpus (`scripts/pillar_b/corpus_v1/traits_reference.jl`), qui l'importe : une copie dans un
# script du corpus divergerait de ce que la chaîne sert (O : « sinon on refabrique E17 »).
# Inclus après `engine/adapter.jl` (`EngineFit`).
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

"""Séries de signes des CWRES, par sujet dans l'ordre du temps, cumulées (Wald-Wolfowitz).

Pour un sujet à n₊ résidus positifs et n₋ négatifs (n = n₊ + n₋ ≥ 2, les CWRES nuls ou non finis sont
écartés) : R = 1 + nombre de changements de signe, E = 1 + 2n₊n₋/n,
V = 2n₊n₋(2n₊n₋ − n) / (n²(n − 1)). On somme R, E et V sur les sujets — compter les séries dans une
concaténation inventerait une frontière à chaque changement de sujet. z = (R − E)/√V ; z < 0 : moins de
séries qu'au hasard."""
function series_cwres(records)
    par_sujet = Dict{String,Vector{Tuple{Float64,Float64}}}()
    for r in records
        c = get(r, "cwres", NaN)
        (c isa Real && isfinite(c) && c != 0) || continue
        push!(get!(par_sujet, string(get(r, "id", "")), Tuple{Float64,Float64}[]),
              (Float64(get(r, "time", NaN)), Float64(c)))
    end
    R = E = V = 0.0
    n_signes, n_sujets = 0, 0
    for (_, v) in par_sujet
        sort!(v; by=first)
        s = [x[2] > 0 for x in v]
        n = length(s); n1 = count(s); n2 = n - n1
        n >= 2 || continue
        n_sujets += 1; n_signes += n
        R += 1 + count(i -> s[i] != s[i-1], 2:n)
        E += 1 + 2n1 * n2 / n
        V += 2n1 * n2 * (2n1 * n2 - n) / (n^2 * (n - 1))
    end
    z = V > 0 ? (R - E) / sqrt(V) : NaN
    return Dict{String,Any}("cwres_series_n" => n_sujets == 0 ? NaN : R,
                            "cwres_series_attendues" => n_sujets == 0 ? NaN : E,
                            "cwres_series_z" => z,
                            "cwres_series_rapport" => E > 0 ? R / E : NaN,
                            "cwres_series_n_sujets" => n_sujets, "cwres_series_n_signes" => n_signes)
end

"""Spectre de l'information de Fisher des effets fixes, lu sur la covariance que le noyau a inversée.

`covariance_fixed` = (FIM + rI)⁻¹, r = 0 sauf si le noyau a régularisé (`covariance_status = ridged`) :
les valeurs propres de l'information sont donc 1/μ, μ celles de la covariance — l'information MÊME
dont les erreurs-types publiées sont tirées. Rangées par ordre DÉCROISSANT, en log10. Quand r = 0, le
rapport max/min doit retrouver le `fim_condition_number` du noyau : c'est le témoin de lecture."""
function spectre_fisher(C::AbstractMatrix{<:Real}, statut::AbstractString)
    d = Dict{String,Any}("fim_spectre_statut" => String(statut), "fim_spectre_n" => size(C, 1))
    if isempty(C) || any(!isfinite, C)
        d["fim_spectre_log10_max"] = NaN; d["fim_spectre_log10_min"] = NaN; d["fim_spectre_cond"] = NaN
        return d
    end
    mu = eigvals(Symmetric(Matrix{Float64}(C)))
    lam = sort([m > 0 ? 1 / m : NaN for m in mu]; rev=true)
    for (k, l) in enumerate(lam)
        d["fim_spectre_log10_$k"] = (isfinite(l) && l > 0) ? log10(l) : NaN
    end
    ok = all(l -> isfinite(l) && l > 0, lam)
    d["fim_spectre_log10_max"] = ok ? log10(maximum(lam)) : NaN
    d["fim_spectre_log10_min"] = ok ? log10(minimum(lam)) : NaN
    d["fim_spectre_cond"] = ok ? maximum(lam) / minimum(lam) : NaN
    return d
end

"""Les traits de référence d'un ajustement : séries des CWRES et spectre de la Fisher. Vide (et dit
pourquoi) quand l'ajustement n'a pas d'objet natif du noyau SAEM-UDE."""
function traits_reference(fit::EngineFit)
    n = fit.native
    (n !== nothing && hasproperty(n, :residuals) && hasproperty(n, :covariance_fixed)) ||
        return Dict{String,Any}("traits_reference_statut" => "sans_objet_natif")
    diag = hasproperty(n, :diagnostics) ? n.diagnostics : Dict{String,Any}()
    d = series_cwres(n.residuals)
    merge!(d, spectre_fisher(n.covariance_fixed, string(get(diag, "covariance_status", "inconnu"))))
    d["traits_reference_statut"] = "ok"
    return d
end
