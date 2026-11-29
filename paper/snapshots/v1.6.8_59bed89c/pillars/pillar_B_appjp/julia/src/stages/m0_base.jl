# ─────────────────────────────────────────────────────────────────────────────
# M0 — SAEM DE RECONNAISSANCE sur modèle simple (monocompartimental).
#
# RÔLE. Avant toute décision structurelle, on établit des REPÈRES et on répond à la seule question
# qui précède toutes les autres : *ce jeu de données est-il exploitable, et pour quoi ?*
#
# M0 produit trois choses, chacune consommée en aval :
#
#   1. Les ORDRES DE GRANDEUR (NCA : AUC→CL, λz→Vz, Tmax→KA), molécule-agnostiques. Aucune valeur
#      codée en dur : pour une molécule inconnue, B s'initialise seul.
#
#   2. L'ANCRE DE VOLUME du 2-cmt (M2). Point appris à nos dépens : ancrer V1 sur le Vz de la NCA est
#      FAUX sur données tronquées ou à l'équilibre — mesuré Vz≈96 contre V≈988 au fit 1-cmt, ce qui
#      écrasait V1 sous la vérité. C'est le V du FIT 1-cmt qui sert d'ancre, pas celui de la NCA.
#
#   3. La SIGNATURE RÉSIDUELLE du modèle simple — l'apport le plus important de M0 à M1.
#      C'est de la pharmacométrie classique : on lit les résidus du modèle de base pour décider quoi
#      ajouter. Un CWRES qui dérive en fin de profil dit « compartiment périphérique manquant » ; une
#      sous-prédiction systématique avant Tmax dit « absorption mal spécifiée ». La forme des données
#      seule ne voit rien de tout cela — elle ignore ce que le modèle simple ÉCHOUE à expliquer.
#      C'est ce qui fait passer M1 du régime « 0 fit » au régime « 1 fit ».
#
# PORTE DE QUALITÉ DES DONNÉES. M0 émet un verdict explicite (`data_quality`) transmis jusqu'au
# Pilier C. Un jeu sans fenêtre terminale rend Q/V2 non identifiable PAR CONSTRUCTION : autant le
# dire avant d'ajuster seize structures, et surtout le dire à C plutôt que de lui livrer un RSE de
# 921 % sans explication.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

"""Verdict d'exploitabilité du jeu, et la raison. Purement géométrique : ne dépend d'aucun ajustement,
donc calculable avant le premier SAEM."""
function assess_data_quality(subjects)::Tuple{String,Dict{String,Any}}
    n = length(subjects)
    n == 0 && return ("empty", Dict{String,Any}("reason" => "aucun sujet"))
    nobs = sum(length(s.y) for s in subjects; init=0)
    per_subj = nobs / max(n, 1)

    # Tmax médian par sujet : l'ancre relative, invariante d'unité de temps.
    tmaxs = Float64[]
    for s in subjects
        isempty(s.y) && continue
        push!(tmaxs, s.times[argmax(s.y)])
    end
    tpk = isempty(tmaxs) ? NaN : median(tmaxs)
    horizon = maximum(maximum(s.times) for s in subjects)

    # Fenêtres RELATIVES (pas de seuil en heures : un jeu peut être en minutes ou en jours).
    n_pre_peak = sum(count(<(tpk), s.times) for s in subjects; init=0)
    n_post_2tmax = isfinite(tpk) && tpk > 0 ?
        sum(count(>(2 * tpk), s.times) for s in subjects; init=0) : 0

    d = Dict{String,Any}(
        "n_subjects" => n, "n_obs" => nobs, "obs_per_subject" => per_subj,
        "median_tmax" => tpk, "observation_horizon" => horizon,
        "n_pre_peak_per_subject" => n_pre_peak / max(n, 1),
        "n_post_2tmax_per_subject" => n_post_2tmax / max(n, 1),
        "span_over_tmax" => isfinite(tpk) && tpk > 0 ? horizon / tpk : NaN)

    # Ordre des verdicts : du plus limitant au moins limitant.
    per_subj < 3 && return ("too_sparse", merge(d, Dict{String,Any}(
        "reason" => "moins de 3 observations par sujet : aucun paramètre individuel n'est estimable")))
    n_post_2tmax / max(n, 1) < 1.0 && return ("no_terminal_window", merge(d, Dict{String,Any}(
        "reason" => "pas de phase terminale échantillonnée (< 1 point au-delà de 2·Tmax par sujet) : " *
                    "un compartiment périphérique ne sera PAS identifiable — Q/V2 sortiront avec des RSE énormes")))
    n_pre_peak / max(n, 1) < 1.0 && return ("no_absorption_window", merge(d, Dict{String,Any}(
        "reason" => "pas de phase d'absorption échantillonnée (< 1 point avant Tmax par sujet) : " *
                    "les structures d'absorption (lag/transit/ordre 0) ne seront pas distinguables")))
    per_subj < 5 && return ("sparse", merge(d, Dict{String,Any}(
        "reason" => "design creux (< 5 observations par sujet) : privilégier les structures parcimonieuses")))
    return ("ok", d)
end

"""Le jeu ressemble-t-il à une voie IV ? Sans phase d'absorption, ajuster un modèle oral est absurde.

⚠️ Repli DÉGRADÉ, à n'utiliser que faute de DataFrame. `looks_iv_bolus(df, subjects)` (pipeline.jl)
est plus fiable parce qu'il voit les colonnes du jeu, pas seulement les profils. Mesuré : sur
tobramycine (IV), cette heuristique-ci répond NON — le Cmax n'est pas au premier prélèvement sur une
perfusion — et M0 partait alors sur un modèle oral. Passer `df` à `run_m0` chaque fois que possible."""
function looks_iv_from_subjects(subjects)::Bool
    isempty(subjects) && return false
    n_first_is_max = 0; n_ok = 0
    for s in subjects
        length(s.y) < 3 && continue
        n_ok += 1
        argmax(s.y) == 1 && (n_first_is_max += 1)
    end
    return n_ok > 0 && n_first_is_max / n_ok >= 0.7
end

"""LA SIGNATURE RÉSIDUELLE du fit simple : ce que le modèle de base n'explique pas, et OÙ.

C'est l'entrée de M1 qui n'existe pas dans la forme des données. Chaque quantité a une lecture
pharmacométrique directe :

  · `late_bias`   — CWRES moyen au-delà de 2·Tmax. **Positif = le modèle sous-prédit tardivement**,
    la signature d'un compartiment périphérique manquant (la vraie décroissance est bi-phasique, le
    1-cmt la force mono-exponentielle et retombe trop vite).
  · `early_bias`  — CWRES moyen avant Tmax. Non nul = absorption mal spécifiée (lag, transit ou
    ordre 0 manquant).
  · `peak_bias`   — CWRES moyen autour du pic. Signature d'un Cmax mal reproduit.
  · `time_slope` / `time_curvature` — dérive et courbure du résidu dans le temps : une courbure
    marquée dit qu'une seule exponentielle ne suffit pas.
  · `pred_corr`   — corrélation CWRES↔prédiction. Non nulle = non-linéarité (saturation) ou modèle
    d'erreur résiduelle inadapté. Une CORRÉLATION et non une pente, pour rester comparable entre
    molécules dont les concentrations diffèrent d'ordres de grandeur.

Toutes ces quantités sont SANS ÉCHELLE (le CWRES est standardisé), donc transportables de la
warfarine à la tobramycine au tacrolimus — condition nécessaire pour qu'une politique entraînée
généralise.

⚠️ **RÉSULTAT NÉGATIF MESURÉ (2026-07-21) — ne pas re-supposer que ça marche.**
Sur `sim_2cmt_fo`, dont la vérité EST bi-compartimentale, `late_bias` vaut **−0,135** et
`hint_peripheral_missing` reste à **0** : la signature résiduelle **ne détecte PAS** le compartiment
périphérique manquant. Le fenêtrage n'est pas en cause (240 points au-delà de 2·Tmax sur 720).
Explication : le jeu est à l'ÉQUILIBRE et tronqué (ii=12, prélèvements 0–8 h). L'accumulation aplatit
le profil, la phase de distribution est masquée par le résiduel des doses précédentes, et l'IIV sur
V/CL absorbe le reste. C'est exactement le régime tacrolimus — la cible finale.

Conséquences à respecter :
  · l'axe DISTRIBUTION est mieux servi par les features de PROFIL calculées sur les données brutes
    (`prof_post_loglin_delta_bic_1vs2seg`, `prof_supports_2cpt_proxy`), qui ne demandent aucun fit ;
  · l'apport réel de M0 est ailleurs et il est réel : sur tobramycine, `early_bias = −1,71` signale
    correctement une absorption mal spécifiée. Absorption, non-linéarité et comportement de
    convergence sont les axes où le fit apporte ce que la forme seule ignore ;
  · l'enrichissement de M1 par M0 doit donc être **MESURÉ par axe**, jamais supposé globalement."""
function base_fit_residual_signature(subjects, m::PKStructModel, res::SAEMResultG, cm::CovModelG)
    np = length(m.params)
    om = [max(res.omega[p], 1e-12) for p in 1:np]
    cw = Float64[]; tt = Float64[]; pp = Float64[]; tmax_rel = Float64[]

    for (i, s) in enumerate(subjects)
        isempty(s.y) && continue
        eff = cm.K > 0 ? cov_effect_g(cm, res.betas, i, np) : zeros(np)
        eta_i = i <= size(res.eta_map, 1) ? res.eta_map[i, :] : zeros(np)
        base = res.raw_pop .+ eff
        yhat_of(raw) = safe_predict_model(m, [link_to_theta(raw[p], m.links[p]) for p in 1:np], s)
        y_i = yhat_of(base .+ eta_i)
        any(!isfinite, y_i) && continue
        nt = length(s.y)
        Z = zeros(nt, np); ok = true
        for k in 1:np
            e2 = copy(eta_i); e2[k] += 1e-4
            yk = yhat_of(base .+ e2)
            if any(!isfinite, yk); ok = false; break; end
            @views Z[:, k] = (yk .- y_i) ./ 1e-4
        end
        ok || continue
        var = residual_var(y_i, res.s_add, res.s_prop)
        keep = [j for j in 1:nt if isfinite(var[j]) && var[j] > 0 && isfinite(y_i[j]) &&
                isfinite(s.y[j]) && all(isfinite, @view Z[j, :])]
        isempty(keep) && continue
        Zk = Z[keep, :]
        V = Zk * Diagonal(om) * Zk'
        for (a, j) in enumerate(keep); V[a, a] += var[j]; end
        r = s.y[keep] .- (y_i[keep] .- Zk * eta_i)
        z = try
            cholesky(Symmetric(V)).L \ r
        catch
            jit = 1e-10 * max(tr(V) / length(keep), 1.0)
            try cholesky(Symmetric(V + jit * I(length(keep)))).L \ r catch; nothing end
        end
        z === nothing && continue
        stmax = s.times[argmax(s.y)]
        for (a, j) in enumerate(keep)
            isfinite(z[a]) || continue
            push!(cw, z[a]); push!(tt, s.times[j]); push!(pp, y_i[j])
            push!(tmax_rel, stmax > 0 ? s.times[j] / stmax : NaN)
        end
    end

    isempty(cw) && return Dict{String,Any}("base_residual_error" => "aucun CWRES calculable")

    early = [cw[k] for k in eachindex(cw) if isfinite(tmax_rel[k]) && tmax_rel[k] < 0.9]
    peak  = [cw[k] for k in eachindex(cw) if isfinite(tmax_rel[k]) && 0.9 <= tmax_rel[k] <= 1.5]
    late  = [cw[k] for k in eachindex(cw) if isfinite(tmax_rel[k]) && tmax_rel[k] > 2.0]

    # Courbure : coefficient quadratique du CWRES contre le temps normalisé.
    curv = NaN
    if length(cw) >= 6 && any(isfinite, tmax_rel)
        idx = [k for k in eachindex(cw) if isfinite(tmax_rel[k])]
        if length(idx) >= 6
            x = tmax_rel[idx]; y = cw[idx]
            X = hcat(ones(length(x)), x, x .^ 2)
            curv = try (X \ y)[3] catch; NaN end
        end
    end

    return Dict{String,Any}(
        "base_cwres_mean"       => mean(cw),
        "base_cwres_sd"         => length(cw) > 1 ? std(cw) : NaN,
        "base_cwres_abs_mean"   => mean(abs.(cw)),
        "base_cwres_early_bias" => isempty(early) ? NaN : mean(early),
        "base_cwres_peak_bias"  => isempty(peak) ? NaN : mean(peak),
        "base_cwres_late_bias"  => isempty(late) ? NaN : mean(late),
        "base_cwres_n_early"    => length(early),
        "base_cwres_n_peak"     => length(peak),
        "base_cwres_n_late"     => length(late),
        "base_cwres_time_corr"  => _pearson(tt, cw),
        "base_cwres_pred_corr"  => _pearson(pp, cw),
        "base_cwres_curvature"  => curv,
        # Lecture DÉRIVÉE, explicitement nommée : ce sont des indices, pas des verdicts. M1 les
        # consomme comme features ; personne ne doit s'en servir pour décider seul.
        "hint_peripheral_missing" => (isempty(late) ? 0.0 : Float64(mean(late) > 0.5)),
        "hint_absorption_missing" => (isempty(early) ? 0.0 : Float64(abs(mean(early)) > 0.5)),
        "hint_nonlinearity"       => Float64(abs(_pearson(pp, cw)) > 0.3),
        "base_cwres_n"          => length(cw))
end

# ─────────────────────────────────────────────────────────────────────────────
# LA GARDE D'UNITÉS — CE QUI AURAIT ARRÊTÉ pccp AU PREMIER ÉTAGE
#
# `pccp_final_clean.csv` porte des doses en mg et des concentrations en ng/mL. Les sbatch v14 et
# v15 passaient `--dv_scale 1.0` à la main ; le moteur a donc ajusté un `CL = 0,0308` et un
# `V1 = 0,689` parfaitement convergés, faux d'un facteur 1 000, et je les ai publiés dans deux
# campagnes. Aucun étage ne pouvait le voir : chaque nombre était cohérent avec ses voisins.
#
# La garde ne regarde PAS l'unité déclarée seule — c'est le point du couloir O, et il est juste :
# le profil dira ng/mL, le fichier aussi, et c'est la DOSE en mg qui crée l'écart. Elle regarde le
# RAPPORT dose/concentration, seule quantité où les deux unités se rencontrent.
#
# Elle REFUSE, elle n'avertit pas : un avertissement en tête d'un journal de dix heures n'est lu
# par personne, et c'est précisément comme cela que pccp a tourné deux fois. `APPJP_UNITES_FORCE=1`
# lève le refus pour un jeu légitimement hors bande (préclinique, unité molaire assumée) — et
# l'exception est alors ÉCRITE dans l'état, pas silencieuse.
# ─────────────────────────────────────────────────────────────────────────────
function _m0_garde_unites(subjects, dv_scale::Float64, dose_units::AbstractString="")
    v, dmed, cmed = volume_implicite(subjects)
    # La bande dépend de l'unité de dose DÉCLARÉE : en mg/kg le volume implicite est en L/kg, et la
    # bande en litres le refuse à tort (0,8 L/kg lu comme 0,8 L sur le fichier de Monolix,
    # 2026-10-26). Rien n'est converti : c'est la BANDE qui change, et le manifeste dit l'unité.
    vmin, vmax, unite = bande_volume_implicite(dose_units)
    det = Dict{String,Any}("volume_implicite_L" => v, "dose_mediane" => dmed,
                           "concentration_mediane" => cmed, "dv_scale" => dv_scale,
                           "dose_units" => isempty(dose_units) ? "mg (défaut)" : dose_units,
                           "unite_volume" => unite,
                           "borne_min_L" => vmin, "borne_max_L" => vmax)
    if !isfinite(v)
        det["verdict"] = "non_evaluable"
        return (true, "volume implicite non évaluable (aucune dose ou aucune concentration > 0)", det)
    end
    if vmin <= v <= vmax
        det["verdict"] = "plausible"
        return (true, "", det)
    end
    # Le facteur manquant, nommé : celui qui amène le volume implicite au centre géométrique de la
    # bande, arrondi à la puissance de 10 la plus proche. Sur pccp il rend exactement 0,001.
    centre = sqrt(vmin * vmax)
    k = 10.0 ^ round(log10(v / centre))
    suggestion = ""
    if vmin <= v / k <= vmax
        det["dv_scale_suggere"] = dv_scale * k
        det["volume_corrige_L"] = v / k
        suggestion = " — avec `dv_scale = $(dv_scale * k)` il vaudrait $(round(v / k, sigdigits=3)) L, " *
                     "ce qui est plausible ; vérifier l'unité des concentrations du fichier CONTRE " *
                     "celle des doses avant de l'appliquer"
    end
    det["verdict"] = "hors_bande"
    motif = "volume implicite = dose médiane / concentration médiane = " *
            "$(round(dmed, sigdigits=4)) / $(round(cmed, sigdigits=4)) = $(round(v, sigdigits=3)) $(unite), " *
            "hors de [$(vmin), $(vmax)] $(unite) (unité de dose : " *
            "$(isempty(dose_units) ? "mg, par défaut — la déclarer avec `--dose-unit` si le jeu " *
                                     "est dosé par kilo" : dose_units)). Les doses et les " *
            "concentrations ne sont pas dans des unités cohérentes$suggestion"
    return (false, motif, det)
end

# ─────────────────────────────────────────────────────────────────────────────
# LES OCCASIONS FUSIONNÉES — UN SUJET QUI PORTE CINQ PROFILS EMPILÉS
#
# Mesuré le 2026-10-02 sur `pccp_final_clean.csv`, et signalé par le couloir O. Chaque profil y
# repart à `TIME = 0` et le fichier n'a pas de colonne d'occasion : pour les **32** patients Prograf
# à 2–5 profils, il contient 2 à 5 doses TOUTES AU MÊME INSTANT, puis les observations entrelacées —
# cinq lignes à 0 h, cinq à 0,33 h, et ainsi de suite. L'écart médian entre deux doses d'un même
# patient vaut 0 h.
#
# CE QUE NOTRE LECTEUR EN FAIT, mesuré et non supposé : `SS = 1` l'emporte, donc les 73 sujets sont
# lus à l'état d'équilibre — il n'y a PAS d'accumulation de cinq doses, et `dose = median(AMT)` ne
# les somme pas. Le dégât est ailleurs et il est grave : un patient à plusieurs profils devient UN
# sujet dont toutes les observations sont repliées dans un seul intervalle de 12 h (`mod(tad, ii)`),
# avec la dose MÉDIANE de ses occasions. [GOOD AM : détail individuel retiré de ce commentaire] Le modèle doit alors expliquer plusieurs profils différents avec un seul
# jeu d'η : la variabilité inter-occasion est poussée dans σ, l'IIV est rétrécie, et la dose est
# fausse pour la plupart des observations dès que le protocole l'a adaptée entre deux profils.
#
# LE BON JEU EXISTE : `data/woillard_2011.csv` — 186 identifiants (un par profil), `ORIG_ID` = clé
# patient, `PERI` = occasion. Vérifié le 2026-10-02 : `load_subjects` y lit 186 sujets de 10
# observations médianes, zéro dose simultanée, et `patient_index_for` les regroupe en **73 patients**
# sans rien changer — la machinerie IOV l'attendait déjà sous cette forme.
#
# POURQUOI DEUX CRITÈRES ET PAS UN. Plusieurs doses au même instant, seules, peuvent être une dose
# FRACTIONNÉE légitimement enregistrée en deux lignes. Ce qui distingue des occasions fusionnées,
# c'est que les TEMPS D'OBSERVATION se répètent aussi. La garde exige donc les deux, pour ne pas
# refuser un fichier correct.
# ─────────────────────────────────────────────────────────────────────────────
# ⚠️ `iov_active` A SON DÉFAUT DU CÔTÉ ARMÉ, ET C'EST DÉLIBÉRÉ. Une garde conditionnée à une
# déclaration est désarmée par l'ABSENCE de cette déclaration : un lanceur qui oublie l'argument
# obtiendrait le silence. Ici l'oubli donne le REFUS, qui se voit.
function _m0_garde_occasions(df; iov_active::Bool=false)
    det = Dict{String,Any}()
    df === nothing && (det["statut"] = "pas_de_table"; return (true, "", det))
    (hasproperty(df, :ID) && hasproperty(df, :TIME) && hasproperty(df, :EVID)) ||
        (det["statut"] = "colonnes_absentes"; return (true, "", det))
    coupables = String[]
    n_doses_max = 0
    for sdf in groupby(df, :ID)
        tdose = Float64[]; tobs = Float64[]
        for r in eachrow(sdf)
            e = as_float(r.EVID); t = as_float(r.TIME)
            isfinite(t) || continue
            # ⚠️ `EVID = 4` EST UNE DOSE (remise à zéro + dose), et ne compter que `EVID = 1`
            # est le TROU par lequel `woillard_ferx.csv` est passé : ses 186 lignes de dose portent
            # toutes `EVID = 4`, donc `tdose` restait VIDE et le critère 1 ne s'évaluait jamais.
            # Mesuré le 2026-10-31 sur un patient de ce jeu : plusieurs doses d'équilibre à
            # `TIME = 0.0` et des temps d'observation dupliqués. [GOOD AM : détail individuel retiré]
            (e == 1.0 || e == 4.0) ? push!(tdose, t) : (e == 0.0 && push!(tobs, t))
        end
        length(tdose) > 1 || continue
        # Critère 1 : au moins deux doses au MÊME instant.
        doses_simultanees = length(unique(tdose)) < length(tdose)
        doses_simultanees || continue
        # Critère 2 : des temps d'observation RÉPÉTÉS — la marque de profils empilés.
        obs_repetees = length(unique(tobs)) < length(tobs)
        obs_repetees || continue
        push!(coupables, string(first(sdf.ID)))
        n_doses_max = max(n_doses_max, length(tdose))
    end
    det["n_sujets_fusionnes"] = length(coupables)

    # ── SECOND DÉTECTEUR : une colonne d'OCCASION à plusieurs valeurs DANS un même ID ───────────
    #
    # Le cas que le premier critère ne peut pas voir, parce que les doses n'y sont pas simultanées :
    # un fichier qui met plusieurs occasions sous un seul identifiant et les distingue par une
    # colonne `OCC`. Le chemin de M0 et M2 l'IGNORE — `load_subjects` ne lit pas `OCC` et résume le
    # tout en un régime unique — tandis que M3 et la suite la LISENT, puisqu'ils relisent le fichier
    # par `load_nonmem_csv`. Deux étages liraient donc deux jeux différents du même fichier, et
    # l'étage qui choisit la structure lirait le plus pauvre.
    #
    # ⚠️ AVERTISSEMENT, PAS REFUS, et la distinction est le fond de l'affaire. Ici le fichier est
    # BIEN FORMÉ : il déclare ses occasions, et M3 à M8 les lisent correctement. C'est notre lecteur
    # de M0 qui est sourd. Refuser un fichier correct parce qu'un de nos étages ne sait pas le lire
    # serait une régression — un jeu légitimement organisé par `OCC` deviendrait inajustable. Le
    # vrai correctif est ailleurs et il est mesuré à part : faire lire `OCC` à `load_subjects`, ou
    # passer `source_dataset` dans M0 et M2 (le même chantier, ΔBIC 28,6 mesuré le 2026-10-02).
    #
    # L'empilement de pccp, lui, reste un REFUS : ce fichier-là ne déclare RIEN, l'information
    # d'occasion n'y existe pas, et aucun étage ne peut la retrouver. Fichier malformé contre
    # lecteur incomplet : deux défauts, deux réponses.
    cle_occ = ""
    for c in ("OCC", "OCCASION", "OCCID", "VISIT", "PERI")
        hasproperty(df, Symbol(c)) && (cle_occ = c; break)
    end
    multi_occ = String[]
    if !isempty(cle_occ)
        sym = Symbol(cle_occ)
        for sdf in groupby(df, :ID)
            vals = unique([string(v) for v in sdf[!, sym] if !(v isa Missing)])
            length(vals) > 1 && push!(multi_occ, string(first(sdf.ID)))
        end
    end
    det["colonne_occasion"] = cle_occ
    det["n_sujets_multi_occasion"] = length(multi_occ)
    if !isempty(multi_occ)
        det["sujets_multi_occasion"] = first(sort(multi_occ), 10)
        det["avertissement_occasion"] =
            "$(length(multi_occ)) sujet(s) portent plusieurs valeurs de `$cle_occ` sous un seul " *
            "identifiant. Le fichier est BIEN FORMÉ, mais SEULS M4, M6 et M7 le lisent " *
            "correctement : eux seuls passent un `iov_mask`, et `_occasion_slices` n'est appelée " *
            "que depuis `_fit_saem_iov`. ⚠️ CETTE LIGNE A AFFIRMÉ « M3 à M8 le lisent " *
            "correctement » JUSQU'AU 2026-10-31, et c'est FAUX : mesuré ce jour-là, m0_base, " *
            "m2_structure et m5_residual ne mentionnent `iov_mask` NULLE PART, les appels de M3 " *
            "n'en passent pas (ils le RELISENT seulement), et l'adaptateur le met à `nothing` par " *
            "défaut sans en fabriquer (adapter.jl:1563, 1710). M0, M2, M3 et M5 ajustent donc la " *
            "superposition. S'y ajoute que `load_subjects` — le lecteur de M0 et M2 — ne lit pas " *
            "du tout cette colonne et résume le tout en un régime unique. L'étage qui CHOISIT LA " *
            "STRUCTURE voit donc le plus pauvre des deux. Découper un " *
            "identifiant par occasion avec la clé patient dans `ORIG_ID` (comme " *
            "`data/woillard_2011.csv`) contourne le défaut sans l'attendre."
        @warn "M0/occasions : colonne d'occasion non lue par cet étage" message=det["avertissement_occasion"]
    end

    if isempty(coupables)
        det["statut"] = "ok"
        return (true, "", det)
    end

    # ─────────────────────────────────────────────────────────────────────────────────────────────
    # TROIS CAS, PAS DEUX — mesuré le 2026-10-31, L25
    # (docs/pillar_b_measurements/L25_identite_des_deux_codages_2026-10-31.json)
    #
    # La superposition est détectée. Ce qui décide du refus, c'est si QUELQUE CHOSE peut encore
    # séparer les occasions :
    #
    #   1. aucune colonne d'occasion que le noyau voie  → REFUS. C'est le cas de pccp_final_clean :
    #      l'information n'existe pas dans le fichier, aucun étage ne peut la retrouver.
    #   2. colonne d'occasion + IOV ACTIVE              → on passe, en nommant le prix. Mesuré :
    #      `_occasion_slices` (SaemUDE.jl:4290) filtre événements ET observations sur l'occasion, et
    #      la prédiction d'un profil contre sa tranche est alors identique AU BIT — écart relatif
    #      maximum EXACTEMENT 0.0 sur les 1 976 observations de Woillard, 186 profils appariés
    #      bijectivement. Mais `_occasion_slices` n'est appelée QUE depuis `_fit_saem_iov`, donc
    #      SEULS les étages qui PASSENT un masque en profitent : M4, M6, M7. M0, M2, M3 et M5
    #      ajustent sans masque (mesuré : zéro mention de `iov_mask` dans m0_base/m2_structure/
    #      m5_residual, et les appels de M3 n'en passent pas ; l'adaptateur met `iov_mask=nothing`
    #      par défaut, adapter.jl:1563 et 1710, il n'en fabrique pas). Ces quatre étages voient donc
    #      la superposition même dans un run à IOV. C'est un AVERTISSEMENT et non un refus parce que
    #      c'est le codage que le propriétaire a validé (il rend 6 050,7 contre 6 099 publiés) : le
    #      refuser rendrait inajustable un fichier qui reproduit la référence.
    #   3. colonne d'occasion + AUCUNE IOV              → REFUS. Rien ne découpe à aucun étage, et
    #      l'ajustement porte en entier sur la superposition. Mesuré sur ce même fichier, sujet
    #      entier contre profil : 1 030 des 1 976 observations au-delà de 1e-6, écart relatif
    #      médian 0,143 et maximum 0,835. Les `reset_times` n'y changent RIEN (chiffres identiques
    #      à 16 chiffres après les avoir retirés) : toutes les remises à zéro sont à t = 0.
    #      C'est le cas des bras 33 et 34 de la campagne v16, qui ont tourné ainsi.
    # ─────────────────────────────────────────────────────────────────────────────────────────────
    occ_recuperable = !isempty(cle_occ) && !isempty(multi_occ)
    det["occasion_recuperable_par_decoupage"] = occ_recuperable
    det["iov_active_a_l_appel"] = iov_active
    if occ_recuperable && iov_active
        det["statut"] = "occasions_superposees_mais_decoupees"
        det["etages_qui_decoupent"] = ["M4", "M6", "M7"]
        det["etages_qui_ajustent_la_superposition"] = ["M0", "M2", "M3", "M5"]
        det["avertissement_superposition"] =
            "$(length(coupables)) sujet(s) empilent leurs occasions sur une horloge locale " *
            "(jusqu'à $n_doses_max doses au même instant). L'IOV est active, donc " *
            "`_occasion_slices` les sépare — à l'identique AU BIT, mesuré. MAIS seuls M4, M6 et " *
            "M7 passent un masque : M0, M2, M3 et M5 ajustent la SUPERPOSITION. La structure " *
            "(M2), le criblage de covariables (M3) et la forme d'erreur (M5) sont donc décidés " *
            "sur des horloges superposées. Un jeu à un identifiant PAR PROFIL (woillard_2011.csv) " *
            "n'a pas ce défaut."
        @warn "M0/occasions : superposition découpée par l'IOV, mais pas à tous les étages" message=det["avertissement_superposition"]
        return (true, "", det)
    end
    det["statut"] = occ_recuperable ? "occasions_superposees_sans_iov" : "occasions_fusionnees"
    det["sujets"] = first(sort(coupables), 10)
    det["n_doses_max_par_sujet"] = n_doses_max
    occ = hasproperty(df, :PERI) ? "PERI" : (hasproperty(df, :OCC) ? "OCC" : "")
    pat = hasproperty(df, :ORIG_ID) ? "ORIG_ID" : ""
    conseil = isempty(occ) ?
        "ce fichier n'a pas de colonne d'occasion : il faut un identifiant PAR PROFIL et une clé " *
        "patient (`ORIG_ID`), comme `data/woillard_2011.csv`" :
        "ce fichier a une colonne d'occasion (`$occ`) : découper un identifiant par profil et " *
        "regrouper par `$(isempty(pat) ? "la clé patient" : pat)`"
    if occ_recuperable
        # Le remède qui NOMME ce que le fichier porte déjà : un message qui réclame une colonne
        # existante ne sert à rien (témoin `garde_occasions.jl`, « le conseil s'adapte au fichier »).
        _pat = hasproperty(df, :ORIG_ID) ? "ORIG_ID" : "une clé patient"
        return (false,
            "OCCASIONS SUPERPOSÉES SANS IOV : $(length(coupables)) sujet(s) portent plusieurs " *
            "valeurs de « $cle_occ » avec leurs doses au MÊME instant et des temps d'observation " *
            "répétés — des horloges LOCALES empilées sur un seul identifiant. Le fichier est bien " *
            "formé, mais SEUL le chemin IOV les sépare : `_occasion_slices` n'est appelée que " *
            "depuis `_fit_saem_iov`, et sans IOV aucun étage ne découpe. Mesuré le 2026-10-31 sur " *
            "woillard_ferx.csv : 1 030 des 1 976 prédictions s'écartent de plus de 1e-6 du même " *
            "profil ajusté seul (médiane 0,143, maximum 0,835), et les `reset_times` EVID = 4 n'y " *
            "changent rien puisqu'ils sont tous à t = 0. DEUX REMÈDES : activer l'IOV " *
            "(`--iov` ou `--iov-imposed`), ce qui découpe à partir de M4 — ou découper « $cle_occ » " *
            "en un identifiant PAR PROFIL regroupé par `$_pat`, comme `woillard_2011.csv`, qui " *
            "n'a alors plus besoin d'aucun découpage.",
            det)
    end
    motif = "OCCASIONS FUSIONNÉES : $(length(coupables)) sujet(s) portent plusieurs doses au MÊME " *
            "instant ET des temps d'observation répétés (jusqu'à $n_doses_max doses pour un sujet) " *
            "— ce sont plusieurs profils empilés sur un seul identifiant. Ajustés tels quels, ils " *
            "poussent la variabilité INTER-OCCASION dans l'erreur résiduelle, rétrécissent l'IIV, " *
            "et portent la dose MÉDIANE de leurs occasions. $conseil"
    return (false, motif, det)
end

# ─────────────────────────────────────────────────────────────────────────────
# LE `CMT` DU FICHIER CONTRE L'ÉTAT OBSERVÉ DU MODÈLE
#
# `_saemude_rewrite_observations` redirige le `CMT` du fichier vers l'`obs_state` du candidat. C'est
# JUSTE et mesuré : le `CMT` d'un fichier NONMEM numérote les compartiments du modèle qui a PRODUIT
# les données, et sans cette redirection 48 des 256 paires (jeu × candidat), 18,75 %, étaient
# ajustées en lisant le mauvais compartiment (2026-08-06).
#
# Mais elle est aveugle pour une structure IMPOSÉE : la déclaration du fichier ne peut plus
# contredire le modèle. Mesuré le 2026-10-01 — `pccp_final_clean.csv` porte 186 doses en `CMT = 1`
# et 1 976 observations en `CMT = 5`, donc un central en 5 et une chaîne de QUATRE transferts, et le
# candidat tournait avec un central en 4. Le fichier le disait depuis le début, et la longueur de
# chaîne était débattue sur des ΔBIC.
#
# On ne retire pas la redirection. On la fait PARLER, UNE FOIS, là où la structure est déclarée.
# ─────────────────────────────────────────────────────────────────────────────
function _m0_diagnostic_cmt(df, structure::AbstractString, engine::PKEngine)
    det = Dict{String,Any}("structure" => String(structure))
    df === nothing && (det["statut"] = "pas_de_table"; return (true, "", det))
    cible = engine_obs_state(engine, structure)
    cible === missing && (det["statut"] = "moteur_sans_etat_observe"; return (true, "", det))
    det["obs_state_modele"] = cible
    # Le `CMT` des lignes d'OBSERVATION. Deux compartiments observés distincts sont une vraie
    # multi-sortie : la redirection ne s'applique pas, donc il n'y a rien à diagnostiquer ici.
    cmts = Int[]
    if hasproperty(df, :CMT) && hasproperty(df, :EVID)
        for r in eachrow(df)
            as_float(r.EVID) == 0.0 || continue
            c = as_float(r.CMT)
            isfinite(c) && push!(cmts, Int(c))
        end
    end
    uniq = sort(unique(cmts))
    isempty(uniq) && (det["statut"] = "pas_de_colonne_cmt"; return (true, "", det))
    det["cmt_fichier"] = uniq
    if length(uniq) > 1
        det["statut"] = "multi_sortie"
        return (true, "", det)
    end
    c1 = first(uniq)
    det["cmt_observe_fichier"] = c1
    if c1 == cible
        det["statut"] = "concorde"
        return (true, "", det)
    end
    # ABSTENTION SUR LA CONVENTION GÉNÉRIQUE, et c'est une RECTIFICATION (2026-10-03, couloir O).
    #
    # Un fichier qui observe en `CMT = 1` ou `2` avec ses doses en 1 emploie la convention NONMEM
    # minimale : elle ne porte AUCUNE information sur la structure, et un avertissement y est du
    # bruit. Mesuré sur les quatre bras Woillard — `woillard_2011.csv` observe en 2, l'avertissement
    # sortait sur les quatre et ne disait rien.
    #
    # Ce qui a imposé cette abstention est plus gênant qu'un faux positif : j'avais conclu le 02/10
    # que « la donnée déclarait la longueur de chaîne », sur la foi du `CMT = 5` de
    # `pccp_final_clean.csv`. Or les deux fichiers portent le MÊME export — 2 162 lignes, 186 doses,
    # 1 976 observations — et numérotent différemment : 5 pour l'un, 2 pour l'autre. La colonne est
    # une convention du SCRIPT DE CONSTRUCTION, pas un fait sur le modèle. La chaîne à quatre
    # transferts est prouvée par l'OFV de nlmixr2 (6 225,1 contre 6 320,7), pas par une colonne.
    if c1 <= 2
        det["statut"] = "convention_generique"
        return (true, "", det)
    end
    det["statut"] = "divergent"
    # LA LONGUEUR CONCORDANTE N'EST PAS UNE CONCLUSION — second volet de la rectification. Je
    # l'écrivais comme une suggestion exploitable (« une chaîne de 4 placerait le central en 5 »), et
    # c'était déjà trop : la numérotation d'un fichier reflète le modèle qui a PRODUIT les données,
    # ou la convention de son auteur, et deux fichiers du même export n'ont pas la même. Le message
    # dit donc ce qu'il est — un écart à examiner, dont l'origine est une convention — et la longueur
    # arithmétiquement concordante n'est donnée que comme lecture de cette convention.
    msg = "le fichier observe le compartiment $c1, le modèle « $structure » observe le $cible. " *
          "La numérotation d'un fichier décrit le modèle qui a PRODUIT les données, ou la convention " *
          "de son auteur — ce n'est PAS une preuve sur la structure à retrouver (deux fichiers du " *
          "même export peuvent observer en 5 et en 2). Une longueur de chaîne ne se décide que sur " *
          "un critère ajusté"
    if occursin("transit", lowercase(String(structure)))
        n_ok = c1 - 1
        if 1 <= n_ok <= 12
            det["n_transit_concordant_sous_cette_convention"] = n_ok
            det["n_transit_courant"] = n_transit_pk()
            msg *= " — pour information, SOUS CETTE CONVENTION une chaîne de $n_ok transferts " *
                   "placerait le central en $c1 (valeur courante : $(n_transit_pk()))"
        end
    end
    return (false, msg, det)
end

"""M0 — exécute l'étape et renvoie l'état initial.

`structure` force le modèle simple ; par défaut il est choisi d'après la forme des données
(bolus IV → `1cmt_iv`, sinon `1cmt_oral_Ffix`)."""
function run_m0(subjects, dataset::String, outdir::String;
                opts, engine::PKEngine=LegacyAppJPEngine(), dv_scale::Float64=1.0,
                structure::String="", n_perturb::Int=2, df=nothing,
                init_overrides::Dict{String,Float64}=Dict{String,Float64}(),
                # ⚠️ DÉFAUT CORRIGÉ LE 2026-10-12 (trouvé par le couloir O sur le smoke APOD).
                # `--residual-error` était posé par le CLI APRÈS l'appel à `run_m0` : la forme
                # imposée arrivait donc à M1…M10 mais JAMAIS à M0, dont l'ajustement de base
                # tournait sous le défaut du moteur (`:combined`). L'état enregistrait ensuite
                # `residual_error = String(fit.err_model)`, puis le CLI le réécrivait en
                # « proportional / imposed » — un état COHÉRENT AVEC LUI-MÊME ET FAUX, exactement ce
                # que `_poser_erreur_residuelle!` existe pour empêcher, mais M0 ne l'appelait pas.
                # Mesuré sur drug_04 : `history` M0 portait `err=combined` quand l'état annonçait
                # `proportional / imposed`. L'ajustement de base ancre l'init, les diagnostics et
                # les traits du proposeur de M1 : tout le smoke reposait sur une autre erreur.
                residual_error::String="",
                # ⚠️ L'UNITÉ DE DOSE EST DÉCLARÉE, JAMAIS DEVINÉE. Vide = `mg`, le défaut
                # historique. `mg/kg` change la BANDE du volume implicite (L/kg) et rien d'autre :
                # aucune donnée n'est convertie, et V et CL sortent alors par kilo.
                dose_units::String="",
                # L'autorité vient du CLI (`unite_dose_declaree` : profil de composé ou mandat
                # d'opérateur), pas de M0, qui ne sait pas d'où l'unité lui arrive.
                dose_units_source::String="",
                # Compte par `compter_dv_zero`, au MEME predicat que `load_subjects`. -1 = non
                # compte, a distinguer de 0.
                dv_zero_ecartees::Int=-1,
                # L'IOV est-elle active pour CE run ? Lu par la garde des occasions : sans IOV,
                # rien ne découpe les occasions superposées. DÉFAUT ARMÉ (voir la garde).
                iov_active::Bool=false)
    mkpath(outdir)
    quality, qdetails = assess_data_quality(subjects)
    quality == "empty" && error("M0 : aucun sujet exploitable dans $dataset")

    occ_ok, occ_motif, occ_det = _m0_garde_occasions(df; iov_active=iov_active)
    occ_forcee = !occ_ok && get(ENV, "APPJP_OCCASIONS_FORCE", "0") == "1"
    if !occ_ok && !occ_forcee
        error("M0/occasions : $occ_motif. Rien n'est ajusté sur ce jeu : un fit sur des profils " *
              "empilés est convergé et faux, comme pccp_final_clean l'a été sur deux campagnes. " *
              "Poser APPJP_OCCASIONS_FORCE=1 pour l'ajuster quand même, en sachant ce que cela veut dire.")
    end
    occ_forcee && @warn "M0/occasions : REFUS LEVÉ par APPJP_OCCASIONS_FORCE — $occ_motif"

    unites_ok, unites_motif, unites_det = _m0_garde_unites(subjects, dv_scale, dose_units)
    unites_forcee = !unites_ok && get(ENV, "APPJP_UNITES_FORCE", "0") == "1"
    if !unites_ok && !unites_forcee
        error("M0/unités : $unites_motif. Rien n'est ajusté sur ce jeu : un fit convergé en " *
              "unités incohérentes est indétectable en aval (pccp, deux campagnes). Corriger " *
              "`dv_scale` — il se DÉDUIT de `exposure.concentration_units` du profil de composé — " *
              "ou poser APPJP_UNITES_FORCE=1 si le jeu est légitimement hors bande.")
    end
    unites_forcee && @warn "M0/unités : REFUS LEVÉ par APPJP_UNITES_FORCE — $unites_motif"

    ok, why = engine_supports(engine, subjects)
    ok || error("M0 : le moteur '$(engine_name(engine))' ne convient pas à ce jeu — $why")

    is_iv = df === nothing ? looks_iv_from_subjects(subjects) :
            (try looks_iv_bolus(df, subjects) catch; looks_iv_from_subjects(subjects) end)
    base_struct = isempty(structure) ? (is_iv ? "1cmt_iv" : "1cmt_oral_Ffix") : structure

    # Le `CMT` du fichier contre l'état observé du modèle : un AVERTISSEMENT, pas un refus. Le
    # fichier peut légitimement numéroter selon un autre modèle, et la redirection fait son travail ;
    # ce qui n'est pas acceptable, c'est que la contradiction reste muette.
    cmt_ok, cmt_msg, cmt_det = _m0_diagnostic_cmt(df, base_struct, engine)
    cmt_ok || @warn "M0/CMT : la numérotation du fichier ne concorde pas avec le modèle" message=cmt_msg

    nca = try auto_init_natural(subjects) catch err
        @warn "M0 : auto-init NCA échouée, repli sur les valeurs par défaut" err
        Dict{String,Float64}()
    end
    # L'init DÉCLARÉE écrase la NCA, paramètre par paramètre, et l'écrasement est TRACÉ : l'init est
    # une variable de comparaison (mesuré le 2026-09-26 sur le banc des trois moteurs), donc un run
    # qui ne dit pas d'où part son init n'est pas comparable à un autre.
    init_declaree = String[]
    if !isempty(init_overrides)
        # Une clé réservée doit désigner un paramètre de CETTE structure, sinon elle est refusée.
        # `--init OM2_KTR=0.06` sur un `1cmt_iv` n'a pas de sens, et accepté en silence il ferait
        # croire qu'un Ω a été posé — le défaut du réglage qui tombe dans le vide, une fois de plus.
        pnoms = Set(uppercase.(PK_MODELS[base_struct].params))
        for k in keys(init_overrides)
            for pfx in ("OM2_", "IOV2_")
                startswith(k, pfx) || continue
                cible = k[length(pfx)+1:end]
                cible in pnoms || error(
                    "M0/init : « $k » ne désigne aucun paramètre de la structure « $base_struct » " *
                    "(paramètres : $(join(sort(collect(pnoms)), ", "))). Refusé plutôt qu'ignoré : " *
                    "un init accepté en silence ferait croire qu'un Ω a été posé.")
            end
            # Une clé `IOV2_` est INERTE ici : M0 ajuste un modèle sans IOV, et le noyau ne lit ces
            # clés que sur le chemin `_fit_saem_iov`, qu'un étage ultérieur emprunte avec son propre
            # init. L'accepter en silence ferait croire qu'une IOV a été initialisée.
            startswith(k, "IOV2_") && error(
                "M0/init : « $k » initialise une variance INTER-OCCASION, que M0 n'ajuste pas — " *
                "M0 fit un modèle simple sans IOV, et cette clé n'aurait aucun effet. La passer à " *
                "l'étage qui ajuste l'IOV, pas ici. Refusé plutôt qu'ignoré.")
            # Même raison, pour les β : M0 ajuste le modèle SANS covariable, donc une clé de β y est
            # inerte. Le noyau les nomme `<cov>_on_<param>` ; c'est M3 qui les lit (`--cov-init`).
            # ⚠️ SUR LA CLÉ MAJUSCULISÉE. `parse_theta_init` met les clés en majuscules, donc un
            # `HT_on_CL` arrive ici en `HT_ON_CL` : un test sur « _on_ » ne matcherait JAMAIS, et
            # le refus existerait sans se déclencher — le défaut même qu'il ferme.
            occursin("_ON_", uppercase(k)) && error(
                "M0/init : « $k » initialise un β de COVARIABLE, et M0 ajuste le modèle SANS " *
                "covariable — cette clé n'aurait aucun effet ici. La passer à M3 par `--cov-init`. " *
                "Refusé plutôt qu'ignoré.")
        end
        for (k, v) in init_overrides
            nca[k] = Float64(v); push!(init_declaree, "$k=$v")
        end
        sort!(init_declaree)
        println("[M0/init] $(length(init_declaree)) paramètre(s) DÉCLARÉ(S) écrasent la NCA : " *
                join(init_declaree, ", "))
    end

    # M0 relit le FICHIER comme M3+ (2026-10-02) : le régime résumé de `load_subjects` ne doit pas
    # décider de l'ancre de l'init ni de la structure.
    #
    # Les diagnostics ci-dessous restent calculés sur `subjects` SANS être faux, et la raison compte :
    # les résidus viennent de `fit.native.residuals`, c'est-à-dire de ce que le moteur a calculé pendant
    # l'ajustement — donc sur le fichier relu. `subjects` ne sert qu'à `by_id_tmax` (le temps du maximum
    # OBSERVÉ), propriété des observations, identique dans les deux lectures. Seul `n_subjects` lit le
    # compte du lecteur résumé : la garde de `engine_fit` le surveille. Si un diagnostic RE-PRÉDISAIT
    # depuis `subjects`, il décrirait un modèle évalué sur une posologie qui n'est pas la sienne.
    kw_fichier = fichier_source_kw(engine, dataset, dv_scale)
    # La forme IMPOSÉE atteint le moteur, ou elle n'est pas imposée du tout.
    kw_err = isempty(strip(residual_error)) ? NamedTuple() :
             (residual_error = Symbol(lowercase(strip(residual_error))),)
    fit = engine_fit(engine, base_struct, subjects, nca; opts=opts, n_perturb=n_perturb,
                     kw_err..., kw_fichier...)
    fit === nothing && error("M0 : le modèle simple '$base_struct' n'a pas pu être ajusté — " *
                             "aucune décision structurelle n'est fondée sans ce repère.")
    # LE GARDE QUE M0 N'AVAIT PAS. `_poser_erreur_residuelle!` protège les étages qui l'APPELLENT ;
    # M0 construit un état neuf et ne passait pas par lui, donc rien ne vérifiait que la forme
    # imposée avait atteint le moteur. Même refus, même raison : un BIC sous une erreur qui n'est
    # pas celle annoncée n'est pas celui de la spécification validée.
    if !isempty(strip(residual_error))
        _attendue = lowercase(strip(residual_error))
        _rendue = lowercase(strip(String(fit.err_model)))
        _rendue == _attendue || error(
            "M0 : l'erreur résiduelle est IMPOSÉE à « $_attendue » et l'ajustement de base a rendu " *
            "« $_rendue ». La forme n'a donc pas atteint le moteur, et l'ajustement qui ancre " *
            "l'init, les diagnostics et les traits du proposeur ne porte pas l'erreur annoncée. " *
            "Refus plutôt qu'un état cohérent avec lui-même et faux.")
    end

    m = PK_MODELS[base_struct]
    cm = empty_covmodel_g(length(subjects))
    sig = base_fit_residual_signature_engine(subjects, m, fit, cm)
    diags = fit_feature_row_engine(subjects, m, fit, cm)

    eid = engine_id(engine)
    # La longueur de chaîne et sa source entrent dans l'ÉTAT, pas seulement dans l'historique :
    # c'est l'état que M10 lit, et `history[].details` n'est lu par aucun consommateur.
    _nt = n_transit_pk()
    _nt_src = haskey(ENV, "PKDT_B_N_TRANSIT") ? "operator_declared" : "default"
    s = ModelState(
        dataset=dataset, dataset_fingerprint=dataset_fingerprint(subjects), dv_scale=dv_scale,
        dose_units=dose_units,
        dv_zero_ecartees=dv_zero_ecartees,
        dose_units_source=isempty(dose_units) ? "" :
                          (isempty(dose_units_source) ? "operator_declared" : dose_units_source),
        outdir=outdir, engine=eid.name, engine_commit=eid.commit,
        n_subjects=length(subjects), n_obs=sum(length(x.y) for x in subjects; init=0),
        n_burnin=opts.n_burnin, n_conv=opts.n_conv,
        n_transit=_nt, n_transit_source=_nt_src,
        data_quality=quality,
        nca=Dict{String,Float64}(k => v for (k, v) in nca),
        structure=base_struct, param_names=copy(fit.param_names),
        theta=copy(fit.theta), omega=copy(fit.omega), iiv_mask=copy(fit.iiv_mask),
        rse_pct=fit.rse === missing ? Float64[] : copy(fit.rse),
        sigma_add=fit.sigma_add, sigma_prop=fit.sigma_prop,
        residual_error=String(fit.err_model),
        residual_error_origin=isempty(strip(residual_error)) ? "not_decided" : "imposed",
        bic=fit.bic, ofv=fit.ofv, converged=fit.converged,
        # ⚠️ `base_fit_diagnostics` NE PORTAIT NI LES COMPTEURS D'ÉQUILIBRE NI LA QUALITÉ DES
        # MODES : mesuré le 2026-10-25, ses 20 clés étaient toutes en `base_*` / `hint_*` et aucune
        # ne parlait de l'un ni de l'autre, alors que le noyau les publie. Or c'est cet état que M1
        # recopie dans `M1_features.json`, le vecteur que le réentraînement lira : un BIC calculé à
        # des modes non atteints y était indistinguable d'un BIC calculé à des modes atteints, et le
        # coût d'équilibre de la BOUCLE n'y figurait pas du tout — il est effacé avant publication
        # (cf. `CHAMPS_SS_PAR_ETAGE`). Les deux familles arrivent EN BLOC, depuis leur déclaration
        # unique dans `fit_diagnostics.jl`, pour qu'un champ ajouté demain n'ait pas à être ajouté
        # ici aussi.
        base_fit_diagnostics=merge(sig, diagnostics_etage_base(fit), Dict{String,Any}(
            "base_structure" => base_struct, "base_bic" => fit.bic,
            "base_converged" => fit.converged,
            "base_theta" => Dict(p => v for (p, v) in zip(fit.param_names, fit.theta)))),
        diagnostics=diags)

    # L'ancre de volume pour M2 : le V du FIT, jamais le Vz de la NCA (cf. entête).
    vi = findfirst(p -> p in ("V", "V1"), fit.param_names)
    vi !== nothing && (s.nca["V_from_base_fit"] = fit.theta[vi])
    ci = findfirst(==("CL"), fit.param_names)
    ci !== nothing && (s.nca["CL_from_base_fit"] = fit.theta[ci])

    quality == "ok" ||
        push!(s.warnings, "M0/qualité des données : $quality — $(get(qdetails, "reason", ""))")
    haskey(occ_det, "avertissement_occasion") &&
        push!(s.warnings, "M0/occasions : " * occ_det["avertissement_occasion"])
    occ_forcee &&
        push!(s.warnings, "M0/occasions : garde FORCÉE (APPJP_OCCASIONS_FORCE) — $occ_motif. " *
                          "L'erreur résiduelle de cette campagne absorbe la variabilité " *
                          "inter-occasion, et l'IIV est sous-estimée d'autant.")
    cmt_ok ||
        push!(s.warnings, "M0/CMT : $cmt_msg. La redirection de `_saemude_rewrite_observations` " *
                          "permet l'ajustement, mais sur une structure IMPOSÉE cette divergence est " *
                          "une indication à lire : le fichier numérote les compartiments du modèle " *
                          "qui a produit les données.")
    unites_forcee &&
        push!(s.warnings, "M0/unités : garde FORCÉE (APPJP_UNITES_FORCE) — $unites_motif. " *
                          "Tout paramètre de volume ou de clairance de cette campagne est suspect " *
                          "d'un facteur d'échelle.")

    record!(s, "M0", "modèle simple ajusté : $base_struct (qualité des données : $quality)",
            "data"; details=merge(qdetails, Dict{String,Any}("structure" => base_struct,
                                   "lecture_source" => lecture_source_etiquette(kw_fichier),
                                   "garde_unites" => unites_det, "garde_unites_forcee" => unites_forcee,
                                   "init_source" => isempty(init_declaree) ? "nca_auto" : "operator_declared",
                                   "init_declaree" => init_declaree,
                                   "n_transit" => n_transit_pk(),
                                   "n_transit_source" => haskey(ENV, "PKDT_B_N_TRANSIT") ?
                                                         "operator_declared" : "default",
                                   "diagnostic_cmt" => cmt_det,
                                   "garde_occasions" => occ_det,
                                   "garde_occasions_forcee" => occ_forcee)))
    save_state(s)
    return s
end
