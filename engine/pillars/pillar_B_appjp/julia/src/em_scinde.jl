# ── LE CHEMIN SCINDÉ DE L'APPLICATION EM : BLOCS, PERSISTANCE, COORDINATION, AGRÉGATION ──────────
#
# POURQUOI CE FICHIER EXISTE. Le coût d'une itération de chaîne monte sans plafonner sur Woillard
# (~2 min à l'itération 6, jusqu'à 32,9 à la 21 ; ~53 h pour les 160 itérations du budget), et six
# jobs ont expiré avant d'en rendre un seul. À θ fixé l'étape E est indépendante entre sujets, donc
# on la découpe par PROCESSUS — les fils sont exclus, interblocage de saemude sous
# `Threads.@threads` documenté le 26/07.
#
# ⚠️ LE RISQUE QUE CE FICHIER DOIT ÉCARTER, relevé par le couloir O avant le run : le témoin
# d'identité en MÉMOIRE ne dit rien de la FRONTIÈRE ENTRE BLOCS. Le run réel écrit η et les
# compteurs sur disque, un coordinateur somme et adapte `prop_sd`, et le bloc suivant RELIT. Si la
# persistance passe par du JSON décimal, un `round` ou un `Float32`, les bits changent à la
# relecture et l'identité casse EN SILENCE au deuxième bloc — « presque » le même résultat, que
# personne ne verrait.
#
# D'OÙ LE CHOIX DE FORMAT : `Serialization` de la bibliothèque standard, qui écrit les `Float64`
# EXACTEMENT, et jamais une représentation décimale. Le journal lisible par un humain est écrit À
# CÔTÉ, en JSON, et n'est JAMAIS relu par le calcul : c'est une trace, pas un état.
#
# UNE SEULE IMPLÉMENTATION : ce fichier est appelé tel quel par le pilote SLURM et par le témoin
# d'identité de bout en bout. Deux versions divergeraient.

using Serialization

"""Chemin de l'état persisté d'une tranche à la fin d'un bloc."""
_em_f_tranche(dir::AbstractString, bloc::Int, k::Int) =
    joinpath(dir, "bloc$(lpad(bloc, 3, '0'))_tranche$(lpad(k, 3, '0')).jls")

"""Chemin du pas de proposition décidé par le coordinateur à la fin d'un bloc."""
_em_f_prop(dir::AbstractString, bloc::Int) = joinpath(dir, "bloc$(lpad(bloc, 3, '0'))_prop_sd.jls")

"""Écrit l'état d'une tranche. Binaire EXACT — voir l'avertissement en tête de fichier."""
function em_ecrire_tranche(dir, bloc::Int, k::Int, etat::Dict{String,Any})
    mkpath(dir)
    f = _em_f_tranche(dir, bloc, k)
    open(f, "w") do io; serialize(io, etat) end
    return f
end

em_lire_tranche(dir, bloc::Int, k::Int) =
    open(deserialize, _em_f_tranche(dir, bloc, k))

function em_ecrire_prop(dir, bloc::Int, prop_sd::Vector{Float64})
    mkpath(dir)
    open(_em_f_prop(dir, bloc), "w") do io; serialize(io, prop_sd) end
end

em_lire_prop(dir, bloc::Int) = open(deserialize, _em_f_prop(dir, bloc))

"""Les index GLOBAUX des sujets de la tranche `k` sur `K`, en TOURNIQUET.

Le tourniquet, et non des blocs contigus : le coût par sujet varie d'un facteur 15 (mesuré le
13/10), et des blocs contigus mettraient les sujets coûteux dans la même tranche. Le témoin
d'identité vérifie que ce choix ne change que la DURÉE."""
em_tranche_tourniquet(N::Int, K::Int, k::Int) = collect(k:K:N)

"""Un BLOC de `n_iter` itérations de chaîne pour UNE tranche, repris de l'état du bloc précédent.

`phase` vaut `:rodage` (aucune accumulation ; l'adaptation est faite ENTRE les blocs par le
coordinateur) ou `:accumulation` (S1/S2 accumulés, `prop_sd` figé). `iter0` est le numéro de la
DERNIÈRE itération déjà faite : la graine de chaque sujet dérive de l'itération GLOBALE, donc deux
blocs ne peuvent pas recevoir le même flux."""
function em_executer_bloc!(MOD, dir, bloc::Int, k::Int, K::Int, phase::Symbol,
                           NS_tous, NM, raw0, betas0, EF, cov_idx, omega_matrix, iiv,
                           sigma_add, sigma_prop, dt_max, residual_error,
                           mh_per_iter::Int, seed::Int, n_iter::Int, iter0::Int)
    bal = getfield(MOD, :_em_balayage!)
    N = length(NS_tous)
    gidx = em_tranche_tourniquet(N, K, k)
    np = length(raw0)
    if bloc == 1
        eta = zeros(length(gidx), np)
        S1 = zeros(length(gidx), np); S2 = zeros(length(gidx), np, np)
        n_ok = 0
        prop_sd = em_lire_prop(dir, 0)
    else
        e = em_lire_tranche(dir, bloc - 1, k)
        eta = e["eta"]; S1 = e["S1"]; S2 = e["S2"]; n_ok = e["n_ok"]
        prop_sd = em_lire_prop(dir, bloc - 1)
    end
    n_acc = 0; n_prop = 0; n_bord = 0; n_sent = 0
    for t in 1:n_iter
        r = Base.invokelatest(bal, eta, NS_tous[gidx], gidx, NM, raw0, betas0, EF, cov_idx,
                              omega_matrix, iiv, sigma_add, sigma_prop, dt_max, residual_error,
                              prop_sd, mh_per_iter, seed, iter0 + t)
        n_acc += r.n_acc; n_prop += r.n_prop
        n_bord += r.n_bord; n_sent += r.n_sent_cand + r.n_sent_ancien
        if phase === :accumulation
            n_ok += 1
            for i in axes(eta, 1)
                for q in 1:np
                    S1[i, q] += eta[i, q]
                end
                for q in 1:np, r in 1:np
                    S2[i, q, r] += eta[i, q] * eta[i, r]
                end
            end
        end
    end
    etat = Dict{String,Any}("eta" => eta, "S1" => S1, "S2" => S2, "n_ok" => n_ok,
                            "n_acc" => n_acc, "n_prop" => n_prop, "gidx" => gidx,
                            "n_bord" => n_bord, "n_sent" => n_sent,
                            "phase" => String(phase), "iter_fin" => iter0 + n_iter,
                            "bloc" => bloc, "k" => k, "K" => K)
    em_ecrire_tranche(dir, bloc, k, etat)
    return etat
end

"""Le coordinateur : somme les compteurs des K tranches et applique LA MÊME règle d'adaptation que
le chemin non scindé (`_em_adapter!`), puis écrit le `prop_sd` du bloc.

C'est ici que le découpage reste EXACT : la règle ne dépend que des compteurs MIS EN COMMUN, pas de
quelle tranche ils viennent."""
function em_coordonner(MOD, dir, bloc::Int, K::Int, iiv; adapter::Bool=true)
    adapt = getfield(MOD, :_em_adapter!)
    prop_sd = copy(em_lire_prop(dir, bloc - 1))
    acc = 0; pro = 0
    for k in 1:K
        e = em_lire_tranche(dir, bloc, k)
        acc += e["n_acc"]; pro += e["n_prop"]
    end
    adapter && Base.invokelatest(adapt, prop_sd, acc, pro, iiv)
    em_ecrire_prop(dir, bloc, prop_sd)
    return (prop_sd=prop_sd, n_acc=acc, n_prop=pro, taux=pro > 0 ? acc / pro : NaN)
end

"""Assemble η et les statistiques suffisantes des K tranches dans l'ordre GLOBAL des sujets.

Les tranches se concatènent parce que `S1` et `S2` sont indexés par sujet et divisés par un `n_ok`
COMMUN — c'est ce fait du code qui rend le découpage exact, et il est vérifié ici : un `n_ok` qui
différerait entre tranches lève, au lieu de produire une moyenne silencieusement fausse."""
function em_agreger(dir, bloc::Int, K::Int, N::Int, np::Int)
    eta = zeros(N, np); S1 = zeros(N, np); S2 = zeros(N, np, np)
    n_ok = -1; acc = 0; pro = 0; bord = 0; sent = 0
    for k in 1:K
        e = em_lire_tranche(dir, bloc, k)
        n_ok == -1 && (n_ok = e["n_ok"])
        e["n_ok"] == n_ok || error("em_agreger : la tranche $k porte n_ok=$(e["n_ok"]) et une " *
                                   "autre $n_ok. Les statistiques ne se moyennent pas sur des " *
                                   "nombres de tirages différents — refusé plutôt que moyenné.")
        g = e["gidx"]
        eta[g, :] = e["eta"]; S1[g, :] = e["S1"]; S2[g, :, :] = e["S2"]
        acc += e["n_acc"]; pro += e["n_prop"]
        bord += get(e, "n_bord", 0); sent += get(e, "n_sent", 0)
    end
    return (eta=eta, S1=S1, S2=S2, n_ok=n_ok, n_acc=acc, n_prop=pro,
            n_bord=bord, n_sent=sent)
end
