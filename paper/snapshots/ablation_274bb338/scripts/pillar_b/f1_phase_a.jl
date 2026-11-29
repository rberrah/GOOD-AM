# ─────────────────────────────────────────────────────────────────────────────
# f1_phase_a.jl — PHASE A DE LA CHAÎNE F1 : l'ajustement de base, les EBE, et la RÉFÉRENCE FIXE.
#
# CE QU'ELLE PRODUIT, par jeu, sous `artifacts/pillar_b_f1/<jeu>/` :
#   · `model_state.json`      — S0 : la structure vraie (1 cmt oral), AUCUNE covariable ;
#   · `M3_ebe_patient.csv` + `M3_ebe.json` — les EBE que la couche de découverte lira ;
#   · `REF_FIXED_<P>.json`    — la meilleure FORME FIXE sur les covariables AGISSANTES, avec son
#     BIC, sa covariable, sa forme, et `n_fits` : le nombre d'ajustements dont le meilleur a été
#     pris. Ce compte est là pour DÉCLARER la sélection, pas pour décorer.
#
# ⚠️ LA RÉFÉRENCE PORTE SUR LES AGISSANTES SEULEMENT, et c'est une décision, pas une économie. Un
# balayage sur les SEPT covariables × quatre formes prendrait le meilleur de 28 ajustements sans
# jamais payer pour cette sélection, alors que la forme découverte paie ses `k_constants` : on
# comparerait un candidat facturé à un champion non facturé. Restreinte aux agissantes, la sélection
# porte sur 1 (F1a), 12 (F1b) ou 4 (F1bp) ajustements, et l'avantage d'oracle qui reste est DÉCLARÉ
# dans `n_fits`. Il est conservateur pour une conclusion positive — la forme fixe part favorisée.
#
# ⚠️ F1a N'A PAS DE BALAYAGE : sa vérité EST une forme fixe de la liste (Emax sur CRCL), donc la
# référence est cette forme-là, en UN ajustement et sans recherche. Chercher le meilleur de quatre
# formes sur CRCL biaiserait la référence vers le haut et rendrait la non-infériorité bilatérale
# ininterprétable.
#
# ⚠️ F1c N'A PAS DE RÉFÉRENCE : il n'y a aucune covariable agissante. Sa référence est S0 lui-même,
# que la notation lit dans le `bic_sans` de la réinsertion. Écrire un `REF_FIXED` vide pour
# l'uniformité ferait croire à une référence qui n'existe pas.
#
# REPRENABLE AJUSTEMENT PAR AJUSTEMENT. Chaque étape vérifie sa sortie avant de la refaire : une
# remise en file ne coûte que l'ajustement en cours. C'est la condition pour tourner sur `cpu`, où
# `PreemptMode=REQUEUE` fait repartir un job de zéro.
#
# Usage : julia --project=<…> scripts/pillar_b/f1_phase_a.jl <jeu.csv> <sortie_dir>
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────
using CSV, DataFrames, JSON3, Printf, Statistics

const HERE = @__DIR__
const RACINE = normpath(get(ENV, "PKDT_B_REPO_RACINE", joinpath(HERE, "..", "..")))
isdir(joinpath(RACINE, "pillars")) || error("racine sans `pillars/` : « $RACINE »")
include(normpath(joinpath(RACINE, "pillars", "pillar_B_appjp", "julia", "src", "pillar_b.jl")))

length(ARGS) >= 2 || error("usage : f1_phase_a.jl <jeu.csv> <sortie_dir>")
const JEU = ARGS[1]
const OUT = ARGS[2]
isfile(JEU) || error("jeu absent : $JEU")
mkpath(OUT)

const VERITE_F = replace(JEU, r"\.csv$" => "_truth.json")
isfile(VERITE_F) || error("sidecar de vérité absent : $VERITE_F — la phase A a besoin du paramètre " *
                          "cible et des covariables agissantes, et les DEVINER depuis le nom du " *
                          "fichier serait exactement ce que ce pilier refuse ailleurs.")
const V = JSON3.read(read(VERITE_F, String))
const CIBLE = V.cible === nothing ? nothing : String(V.cible)
const AGISSANTES = [String(c) for c in V.covariables_agissantes]
const SCENARIO = String(V.scenario)
const STRUCTURE = "1cmt_oral_Ffix"     # la structure VRAIE du simulateur : F1 isole l'étage covariable
const FORMES = M6_DEFAULT_SHAPES       # linear | power | exp | emax

@printf("jeu %s · scénario %s · cible %s · agissantes [%s]\n",
        basename(JEU), SCENARIO, CIBLE === nothing ? "aucune" : CIBLE, join(AGISSANTES, ", "))

df = CSV.read(JEU, DataFrame)
subjects, kept_ids = load_subjects(df)
rows = _m3_subject_rows(df, kept_ids)
transformed, _ = _m3_transformed_covariates(rows, candidate_covariate_columns(df, rows))
const M = PK_MODELS[STRUCTURE]
const MASQUE = fill(true, length(M.params))
# Budget déclaré ici et nulle part ailleurs : deux ajustements de cette chaîne doivent être
# comparables, et un budget qui change entre la référence et la réinsertion rendrait le ΔBIC faux.
const OPTS = default_saem_options(n_burnin=150, n_conv=150, n_se=0, seed=2026)
nca = auto_init_natural(subjects)

# ── A1. S0 : LA STRUCTURE VRAIE, AUCUNE COVARIABLE ───────────────────────────────────────────────
const S0_F = joinpath(OUT, "model_state.json")
# ⚠️ LES η DE L'AJUSTEMENT S0, POUR QUE L'EXPORT PARTE D'EUX (2026-11-09, couloir O). Mesuré sur
# F4a_r01 : l'export réévalue l'état en partant de η = 0, et le mode d'UN sujet (prématuré, 0,84 kg,
# 25 semaines, η_CL ≈ −3,9) est introuvable de là — la recherche linéaire cale, le sujet pèse 5 552
# points, et l'auto-contrôle refuse l'export (5 906 contre 378). L'ajustement, lui, l'avait trouvé :
# il part des η de sa chaîne. 33 jeux F4 sur 40 refusés ainsi ; aucun jeu F1. L'export repose ces η
# comme départ chaud (`eta_init`), le noyau garde AUSSI η = 0 et choisit sur l'objectif MAP (règle
# a′) : on ne choisit pas un mode, on donne au noyau le départ que son propre ajustement avait.
const ETA_F = joinpath(OUT, "S0_eta_map.csv")
function ecrire_eta_s0(f0)
    em = f0.eta_map
    size(em) == (length(subjects), length(f0.param_names)) ||
        error("eta_map de S0 : $(size(em)) pour $(length(subjects)) sujets × $(length(f0.param_names)) paramètres")
    open(ETA_F, "w") do io
        println(io, join(vcat("subject_id", ["eta_$(p)" for p in f0.param_names]), ","))
        for (i, s) in enumerate(subjects)
            println(io, join(vcat(String(getfield(s, :id)), [repr(em[i, j]) for j in axes(em, 2)]), ","))
        end
    end
    println("A1 · η de S0 écrits — ", basename(ETA_F), " (départ chaud de l'export)")
end
ajuster_s0() = engine_fit(SaemUDEEngine(), STRUCTURE, subjects, nca; opts=OPTS, iiv_mask=MASQUE,
                          compute_se=true, source_dataset=abspath(JEU), source_dv_scale=1.0)
if isfile(S0_F)
    println("A1 · S0 déjà ajusté — relu (", basename(S0_F), ")")
    st0 = JSON3.read(read(S0_F, String))
    bic_s0, ofv_s0 = Float64(st0.bic), Float64(st0.ofv)
    if !isfile(ETA_F)
        # L'état précède le fichier d'η : on RÉAJUSTE (graine et options fixes), et l'on exige le
        # même OFV, faute de quoi les η seraient ceux d'un autre ajustement que l'état.
        f0 = ajuster_s0()
        f0 === nothing && error("A1 : le réajustement de S0 a échoué — aucun η n'est écrit")
        abs(f0.ofv - ofv_s0) <= 1e-6 || error("A1 : S0 réajusté rend l'OFV $(f0.ofv), l'état " *
            "porte $(ofv_s0) — ce ne sont pas les η de l'état, rien n'est écrit")
        ecrire_eta_s0(f0)
    end
else
    print("A1 · S0 (", STRUCTURE, ", aucune covariable)… "); flush(stdout)
    t = time()
    f0 = ajuster_s0()
    f0 === nothing && error("A1 : l'ajustement de S0 a échoué — rien n'est écrit")
    bic_s0, ofv_s0 = f0.bic, f0.ofv
    s = ModelState(outdir=OUT, dataset=abspath(JEU), structure=STRUCTURE,
                   param_names=copy(f0.param_names), theta=copy(f0.theta), omega=copy(f0.omega),
                   iiv_mask=copy(f0.iiv_mask), sigma_add=f0.sigma_add, sigma_prop=f0.sigma_prop,
                   residual_error=String(f0.err_model), residual_error_origin="discovered",
                   bic=f0.bic, ofv=f0.ofv, converged=f0.converged, dv_scale=1.0,
                   n_burnin=Int(OPTS.n_burnin), n_conv=Int(OPTS.n_conv),
                   rse_pct=f0.rse === missing ? Float64[] : collect(f0.rse))
    record!(s, "M0", "S0 F1 : structure VRAIE imposée ($STRUCTURE), aucune covariable", "imposed")
    save_state(s, S0_F)
    @printf("BIC %.2f · OFV %.2f · %.1f min\n", f0.bic, f0.ofv, (time() - t) / 60)
    ecrire_eta_s0(f0)
end

# ── A2. LES EBE, par le script d'export ──────────────────────────────────────────────────────────
const EBE_F = joinpath(OUT, "M3_ebe_patient.csv")
if isfile(EBE_F)
    println("A2 · EBE déjà exportés — ", basename(EBE_F))
else
    print("A2 · export des EBE… "); flush(stdout)
    ENV["PKDT_B_LAPLACE_TRACE"] = "1"
    code = run(ignorestatus(`$(Base.julia_cmd()) --project=$(dirname(Base.active_project()))
                             $(joinpath(RACINE, "scripts", "pillar_b", "export_ebe.jl")) $OUT 1e-4`))
    println(success(code) ? "fait" : "⛔ ÉCHEC (voir ci-dessus) — la phase B n'aura pas d'entrée")
end

# ── A3. LA RÉFÉRENCE FIXE, sur les AGISSANTES seulement ──────────────────────────────────────────
if CIBLE === nothing
    println("A3 · aucune covariable agissante (", SCENARIO, ") : AUCUNE référence fixe n'est écrite.")
    println("     La référence de ce scénario est S0 lui-même, que la notation lit dans le")
    println("     `bic_sans` de la réinsertion. Écrire un `REF_FIXED` vide ferait croire à une")
    println("     référence qui n'existe pas.")
else
    ref_f = joinpath(OUT, "REF_FIXED_$(CIBLE).json")
    if isfile(ref_f)
        println("A3 · référence fixe déjà calculée — ", basename(ref_f))
    else
        # F1a : la vérité EST une forme fixe (Emax sur CRCL) → UN ajustement, sans recherche.
        paires = SCENARIO == "F1a" ? [("CRCL", "emax")] :
                 [(c, f) for c in AGISSANTES for f in FORMES]
        @printf("A3 · référence fixe : %d ajustement(s) (%s)\n", length(paires),
                SCENARIO == "F1a" ? "la forme VRAIE, sans recherche" :
                "$(length(AGISSANTES)) covariable(s) × $(length(FORMES)) forme(s)")
        essais = Dict{String,Any}[]
        for (cov, forme) in paires
            haskey(transformed, cov) || (push!(essais, Dict{String,Any}(
                "covariate" => cov, "shape" => forme, "bic" => nothing,
                "note" => "covariable absente ou constante")); continue)
            e = CovariateEffect(covariate=cov, parameter=CIBLE, shape=forme,
                                source="reference_sweep")
            _m3_pose_reference!(e, transformed)
            # ⚠️ DÉFAUT CORRIGÉ LE 2026-10-12 (trouvé par le couloir O). `_m3_covariate_map` prend
            # `transformed[cov].z[i]` — la transformation PAR DÉFAUT de la covariable — et ne lit
            # JAMAIS `e.shape`. Ce balayage croyait donc comparer linear/power/exp/emax alors qu'il
            # réajustait QUATRE FOIS le même modèle. Mesuré : les quatre formes rendaient le MÊME
            # BIC et le MÊME β à 1e-14, sur **80 groupes (jeu × covariable) sur 80**. La référence
            # « meilleure de 12 » n'était en réalité qu'un modèle par covariable, et l'argument
            # « référence favorisée donc conservatrice » était surévalué d'autant.
            # `_covariate_map_for_effects` applique la forme, ce que l'adaptateur attend.
            cm = _covariate_map_for_effects(df, String.(kept_ids), [e])
            # LE TÉMOIN QUI AURAIT ATTRAPÉ LE DÉFAUT : une forme autre que le défaut DOIT donner une
            # colonne différente de celle du défaut. Sinon elle a été ignorée, et le balayage
            # rendrait des BIC identiques en ayant l'air de comparer des modèles.
            # ⚠️ LES DEUX CÔTÉS SE NORMALISENT AVANT DE SE COMPARER, et c'est un FAUX POSITIF
            # MESURÉ qui l'impose. Écrit autrement, ce témoin comparait un nom NORMALISÉ (`power`)
            # à un `kind` BRUT (`log_ratio`) : deux noms de LA MÊME transformation, puisque
            # `_m6_normalized_shape` replie `log_ratio`, `power` et `allometric_power` sur `power`,
            # et qu'un modèle de puissance sur un lien exp-linéaire EST le log-ratio —
            # θ·(x/ref)^β = θ·exp(β·log(x/ref)). Le témoin exigeait donc une colonne DIFFÉRENTE là
            # où l'identité est la bonne réponse, et tuait le balayage sur toute covariable
            # strictement positive : WT, donc F1b, F1d et F1e.
            # Il ne s'était jamais déclenché parce qu'il n'avait JAMAIS TOURNÉ sur un tel scénario :
            # ajouté le 2026-10-12 à 04 h 17 (962bc8d8), alors que les 60 références archivées ont
            # toutes été écrites entre 00 h 37 et 00 h 54 — aucune phase A depuis. Mon test de fumée
            # du 2026-11-02 (job 1715642) est son premier passage, et il est rouge d'emblée.
            # Que l'identité soit la bonne réponse est MESURÉ, et pas par moi : le couloir O l'a
            # écrit le 12/10 dans `f1_notation_reference_corrigee_2026-10-12.json` sous
            # `temoin_power_egal_campagne` — écart maximal 0,0 sur 80 groupes entre la colonne
            # `power` et celle du balayage de campagne, qui était le défaut.
            # ⚠️ DEUX CELLULES, PAS UNE — la seconde trouvée par la fumée du correctif de la
            # première (job 1715650 : F1d vert à 8 ajustements sur 8, F1e rouge aussitôt). Sur une
            # covariable BINAIRE, `_m6_shape_values` rend la colonne 0/1 et le `kind` « binary »
            # QUELLE QUE SOIT la forme demandée, et c'est juste : il n'y a rien à mettre en forme
            # dans un indicateur. Comparer les NOMS normalisés exemptait `power` sur WT et laissait
            # `linear` sur SEX rouge — donc F1b, dont le résultat est PUBLIÉ, et F1e.
            # Ce qui reste surveillé : sur une covariable continue, `linear`, `exp` et `emax`
            # DOIVENT différer du défaut, et c'étaient elles, les quatre ajustements identiques du
            # défaut du 2026-10-12.
            let _vals = col_as_float(_m3_subject_rows(df, String.(kept_ids)), String(cov)),
                _applique = _m6_shape_values(_vals, String(forme))
                _zd, _kd, _, _ = transform_covariate_full(_vals)
                # LA QUESTION N'EST PAS « quel nom porte la forme » MAIS « en quoi se résout-elle
                # SUR CES DONNÉES » : on la pose au producteur, `_m6_shape_values`, et on compare le
                # `kind` qu'il REND au défaut ramené dans le même vocabulaire. `nothing` = forme
                # inapplicable (une puissance sur une covariable non strictement positive) : il n'y a
                # alors rien à comparer.
                if _applique !== nothing &&
                   _applique[2] != _m6_normalized_shape(String(_kd), _vals)
                    _za = [cm[String(id)][String(cov)] for id in kept_ids]
                    maximum(abs.(_za .- _zd)) > 1e-10 || error(
                        "LA FORME N'A PAS ÉTÉ APPLIQUÉE : « $forme » demandée sur $cov dont le " *
                        "défaut est « $_kd », colonnes IDENTIQUES. C'est le défaut du 2026-10-12.")
                end
            end
            print("     ", rpad("$cov/$forme", 14)); flush(stdout)
            t = time()
            f = try
                engine_fit(SaemUDEEngine(), STRUCTURE, subjects, nca; opts=OPTS, iiv_mask=MASQUE,
                           compute_se=false, covariate_effects=[e], subject_covariates=cm,
                           source_dataset=abspath(JEU), source_dv_scale=1.0)
            catch err
                println(" exception : ", first(sprint(showerror, err), 60)); nothing
            end
            if f === nothing || !isfinite(f.bic)
                push!(essais, Dict{String,Any}("covariate" => cov, "shape" => forme,
                    "forme_appliquee" => _m6_normalized_shape(String(forme),
                        col_as_float(_m3_subject_rows(df, String.(kept_ids)), String(cov))),
                                               "bic" => nothing, "note" => "ajustement non fini"))
                continue
            end
            d = try f.native.diagnostics catch; nothing end
            bi = (d isa AbstractDict && get(d, "bic_interpretable", nothing) isa Bool) ?
                 Bool(d["bic_interpretable"]) : nothing
            @printf(" BIC %10.2f · β %+.4g · %.1f min\n", f.bic,
                    isempty(f.betas) ? NaN : f.betas[1], (time() - t) / 60)
            push!(essais, Dict{String,Any}(
                "covariate" => cov, "shape" => forme, "bic" => f.bic, "ofv" => f.ofv,
                "beta" => isempty(f.betas) ? nothing : f.betas[1],
                "converged" => f.converged, "bic_interpretable" => bi))
        end
        # ⚠️ Le meilleur se prend parmi les BIC INTERPRÉTABLES, pas parmi tous. Un BIC dégénéré
        # gagnerait le balayage et donnerait une référence imbattable — la relaxe de `converged`
        # du matin vaut ici aussi.
        valides = [e for e in essais if e["bic"] !== nothing && get(e, "bic_interpretable", true) !== false]
        if isempty(valides)
            println("     ⛔ AUCUN ajustement de référence interprétable : rien n'est écrit, et la")
            println("        notation comptera ce réplicat INCOMPLET plutôt que de le juger.")
        else
            best = valides[argmin([e["bic"] for e in valides])]
            sortie = Dict{String,Any}(
                "format" => "REF_FIXED v1", "scenario" => SCENARIO, "parameter" => CIBLE,
                "bic" => best["bic"], "covariate" => best["covariate"], "shape" => best["shape"],
                # ⚠️ `n_fits` DÉCLARE LA SÉLECTION : le meilleur de n ajustements ne paie rien pour
                # l'avoir été, alors que la forme découverte paie ses constantes. Le compte permet
                # au lecteur de savoir de quel avantage d'oracle la référence a bénéficié.
                "n_fits" => count(e -> e["bic"] !== nothing, essais),
                "n_fits_interpretables" => length(valides),
                "selection_non_facturee" => true,
                "avantage_oracle" => ("le meilleur de $(length(valides)) ajustements interpretables, " *
                                      "sans penalite pour la selection : la reference part " *
                                      "favorisee, ce qui est CONSERVATEUR pour une conclusion " *
                                      "positive de la decouverte"),
                "covariables_balayees" => SCENARIO == "F1a" ? ["CRCL"] : AGISSANTES,
                "formes_balayees" => SCENARIO == "F1a" ? ["emax"] : FORMES,
                "bic_s0" => bic_s0, "ofv_s0" => ofv_s0,
                "structure" => STRUCTURE, "budget" => [Int(OPTS.n_burnin), Int(OPTS.n_conv)],
                "tous_les_essais" => essais,
                "clinical_use" => false, "research_poc_only" => true)
            open(ref_f, "w") do io; JSON3.pretty(io, sortie); write(io, "\n") end
            @printf("     → référence : %s/%s · BIC %.2f (meilleur de %d) · écrit %s\n",
                    best["covariate"], best["shape"], best["bic"], length(valides), basename(ref_f))
        end
    end
end

println("\nphase A terminée pour ", basename(JEU), " → ", OUT)
