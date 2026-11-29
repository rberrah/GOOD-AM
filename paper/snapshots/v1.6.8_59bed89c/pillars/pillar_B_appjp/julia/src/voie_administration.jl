# ─────────────────────────────────────────────────────────────────────────────
# LA VOIE D'ADMINISTRATION EST UNE DONNÉE, DÉCLARÉE (O, 31/10 ; demande du propriétaire).
#
# Constat : la tobramycine est un bolus IV (référence de Monolix). Son fichier porte CMT=2 sur toutes les
# doses, sans RATE. M1 y lisait « intraveineux, sans perfusion documentée » et ouvrait LATTICE_IV PLUS les
# structures `zero` (une injection lente non documentée) : 2cmt_zero retenu, RSE 1147 %. Une voie que la
# donnée ou l'utilisateur CONNAÎT ne se devine pas sur la courbe.
#
# Règle :
#   · lue d'une colonne ROUTE ou VOIE (texte) si elle existe ; sinon d'un argument déclaré
#     `--voie {oral, iv_bolus, iv_perfusion}` ; les deux en désaccord : REFUS ;
#   · ADM (le code numérique de Monolix) n'est PAS lu : un code sans table de correspondance déclarée n'est
#     pas une voie, et l'état le dit plutôt que de deviner ;
#   · iv_bolus : LATTICE_IV seul, sans `zero` ; iv_perfusion : LATTICE_IV, la durée lue dans RATE/TINF,
#     refus si elle manque ; oral : le treillis oral (`zero` y est une libération d'ordre zéro) ;
#   · non déclarée : le comportement d'avant, et l'état écrit « voie inférée ».
# L'origine va dans `verification["voie_administration"]`, donc dans le manifeste.
#
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

const VOIES_ADMINISTRATION = ("oral", "iv_bolus", "iv_perfusion")
# « iv » seul (une colonne qui ne distingue pas bolus et perfusion) reste « iv » : c'est la donnée de dose
# (RATE/TINF) qui tranche ensuite, pas un synonyme choisi ici.
const _SYNONYMES_VOIE = Dict(
    "oral" => "oral", "po" => "oral", "per_os" => "oral", "orale" => "oral", "extravasculaire" => "oral",
    "iv_bolus" => "iv_bolus", "bolus" => "iv_bolus", "iv" => "iv", "intraveineuse" => "iv",
    "iv_perfusion" => "iv_perfusion", "perfusion" => "iv_perfusion", "infusion" => "iv_perfusion",
    "iv_infusion" => "iv_perfusion")

"""La voie d'un jeu, et d'où on la tient : `(voie, origine, detail)`. `voie` vaut "" quand elle n'est ni
lue ni déclarée (origine `inferee`)."""
function resoudre_voie(df, declaree::AbstractString)
    dec = lowercase(strip(String(declaree)))
    isempty(dec) || dec in VOIES_ADMINISTRATION ||
        error("--voie « $declaree » : attendu oral, iv_bolus ou iv_perfusion. Refusé plutôt qu'ignoré : une " *
              "voie mal orthographiée ferait tourner M1 sur la voie inférée sans le dire.")
    detail = Dict{String,Any}()
    noms = string.(names(df))
    any(==("ADM"), uppercase.(noms)) &&
        (detail["ADM"] = "colonne ADM présente, NON lue : un code numérique sans table de correspondance " *
                         "déclarée n'est pas une voie")
    i = findfirst(n -> uppercase(n) in ("ROUTE", "VOIE"), noms)
    voie_col = ""
    if i !== nothing
        vals = unique([lowercase(replace(strip(string(v)), " " => "_")) for v in df[!, i]
                       if !ismissing(v) && !(strip(string(v)) in ("", "."))])
        vus = unique([get(_SYNONYMES_VOIE, v, "") for v in vals])
        any(isempty, vus) && error("colonne $(noms[i]) : valeur(s) de voie non reconnue(s) $(vals)")
        length(vus) > 1 && error("colonne $(noms[i]) : plusieurs voies dans un même jeu ($(vus)). Un mélange " *
                                 "de voies n'est pas pris en charge : refusé plutôt que réduit à l'une d'elles.")
        voie_col = isempty(vus) ? "" : only(vus)
    end
    if !isempty(voie_col) && !isempty(dec)
        (voie_col == dec || (voie_col == "iv" && startswith(dec, "iv_"))) ||
            error("voie déclarée « $dec » contredite par la colonne $(noms[i]) (« $voie_col ») : refus")
        return (voie=dec, origine="declaree_et_colonne:" * noms[i], detail=detail)
    end
    isempty(voie_col) || return (voie=voie_col, origine="colonne:" * noms[i], detail=detail)
    isempty(dec) || return (voie=dec, origine="declaree", detail=detail)
    return (voie="", origine="inferee", detail=detail)
end

"""Le treillis de M1 pour une voie. `intraveineux` et `perfusion_donnee` sont lus dans la donnée
(`looks_iv_bolus`, RATE/TINF) ; ils ne décident que quand la voie n'est ni lue ni déclarée."""
function treillis_pour_voie(voie::AbstractString, intraveineux::Bool, perfusion_donnee::Bool)
    if voie == "iv_bolus" || voie == "iv"
        return copy(LATTICE_IV)
    elseif voie == "iv_perfusion"
        perfusion_donnee ||
            error("voie iv_perfusion, mais aucune durée de perfusion (RATE ou TINF) dans le jeu : refus. Une " *
                  "perfusion sans durée n'est pas une donnée, et la deviner rouvrirait les structures `zero`.")
        return copy(LATTICE_IV)
    elseif voie == "oral"
        return copy(LATTICE_16)
    end
    # Voie INFÉRÉE : la règle d'avant, inchangée.
    intraveineux && perfusion_donnee && return copy(LATTICE_IV)
    intraveineux && return vcat(copy(LATTICE_IV), [nm for nm in LATTICE_16 if occursin("zero", nm)])
    perfusion_donnee && return vcat([nm for nm in LATTICE_16 if !occursin("zero", nm)], ["1cmt_iv", "2cmt_iv"])
    return copy(LATTICE_16)
end
