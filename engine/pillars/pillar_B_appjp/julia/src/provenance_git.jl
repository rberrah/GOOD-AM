# ─────────────────────────────────────────────────────────────────────────────
# provenance_git.jl — LE COMMIT, LU SUR LE DISQUE, PARCE QUE `git` N'EST PAS SUR LES NŒUDS.
#
# UN SEUL ENDROIT, parce qu'il y a DEUX consommateurs qui ne partagent rien d'autre : `engine_id`
# (`engine/adapter.jl`), qui grave `engine_commit` dans l'état, et `scripts/pillar_b/
# paire_balayage_mh.jl`, un banc apparié qui n'inclut PAS le pilier — il inclut deux extraits FIGÉS
# de `SaemUDE.jl` dans deux modules. Ce fichier n'a donc aucune dépendance : il s'inclut seul.
#
# ⚠️ POURQUOI AUCUN APPEL À `git`. **Le binaire n'existe pas sur les nœuds de calcul de ce cluster**
# (mesuré le 2026-09-22, job 1209900 : `git: command not found`, et pas de `/usr/bin/git` — ABSENT,
# pas seulement hors du `PATH`). Quatre appelants ont été recensés le 2026-10-18 : les deux
# producteurs du Pilier C (`provenance.py`), `engine_id`, et le banc apparié. Les deux derniers sont
# de ce couloir, et aucun ne PLANTAIT : tous deux avaient un `try` qui rendait « vide » ou
# « INCONNU ». Ils perdaient donc la provenance EN SILENCE à chaque exécution sur un nœud — ce qui
# est pire qu'un échec, surtout pour un banc dont tout l'objet est de dire QUELS DEUX commits ont
# été comparés.
#
# Les quatre cas, les mêmes que `src/pkdt/pillar_c/provenance.py`, dont ceci est le portage Julia :
#   1. `.git` est un DOSSIER → c'est le gitdir ;
#   2. `.git` est un FICHIER `gitdir: …` → le gitdir est celui qu'il nomme (worktree) ;
#   3. `HEAD` porte `ref: refs/heads/x` → résolu dans le gitdir, puis le dossier COMMUN que
#      `commondir` désigne, puis `packed-refs`, où une ref peut être la seule copie ;
#   4. `HEAD` porte un SHA nu → worktree DÉTACHÉ, et c'est la réponse.
#
# Témoin : `test/provenance_sans_git.jl`, qui FABRIQUE les arborescences et n'a donc pas besoin de
# `git` pour éprouver du code qui ne l'appelle pas.
# clinical_use=false · research_poc_only=true
# ─────────────────────────────────────────────────────────────────────────────

"""Le dossier de métadonnées git qui gouverne `depart` — un DOSSIER, ou un FICHIER `gitdir:`."""
function _git_dossier(depart::AbstractString)
    chemin = abspath(depart)
    while true
        c = joinpath(chemin, ".git")
        isdir(c) && return c
        if isfile(c)
            # Worktree : `.git` est un fichier portant `gitdir: /chemin/vers/.git/worktrees/<nom>`.
            txt = try strip(read(c, String)) catch; return nothing end
            startswith(txt, "gitdir:") || return nothing
            nom = strip(split(txt, ":", limit=2)[2])
            return isabspath(nom) ? String(nom) : abspath(joinpath(chemin, nom))
        end
        parent = dirname(chemin)
        parent == chemin && return nothing
        chemin = parent
    end
end

_git_lire(f::AbstractString) =
    try (v = strip(read(f, String)); isempty(v) ? nothing : String(v)) catch; nothing end

"""Un nom de ref vers son SHA : dans le gitdir, puis le dossier COMMUN, puis `packed-refs`.

Les trois sont nécessaires. Dans un worktree, `HEAD` vit dans le gitdir du worktree tandis que les
refs vivent dans le dossier commun que `commondir` désigne ; et une ref peut n'exister QUE dans
`packed-refs`, un dépôt fraîchement cloné n'ayant aucune ref en fichier."""
function _git_resoudre_ref(gitdir::AbstractString, ref::AbstractString)
    racines = String[String(gitdir)]
    commun = _git_lire(joinpath(gitdir, "commondir"))
    commun === nothing ||
        push!(racines, isabspath(commun) ? commun : abspath(joinpath(gitdir, commun)))
    for r in racines
        v = _git_lire(joinpath(r, ref))
        v === nothing || return v
        p = _git_lire(joinpath(r, "packed-refs"))
        p === nothing && continue
        for ligne in split(p, '\n')
            l = strip(ligne)
            (isempty(l) || startswith(l, "#") || startswith(l, "^")) && continue
            morceaux = split(l, ' ', limit=2)
            length(morceaux) == 2 && strip(morceaux[2]) == ref &&
                return String(strip(morceaux[1]))
        end
    end
    return nothing
end

"""Le commit de HEAD, LU SUR LE DISQUE — aucun sous-processus, donc utilisable sur un nœud.

⚠️ POURQUOI CECI N'APPELLE PAS `git`. **`git` n'existe pas sur les nœuds de calcul de ce cluster**
(mesuré le 2026-09-22, job 1209900 : `git: command not found`, et pas de `/usr/bin/git` — le binaire
est ABSENT, pas seulement hors du `PATH`), et `CLAUDE.md` le dit. `engine_id` remplissait pourtant
`engine_commit` par `read(`git -C … rev-parse --short HEAD`, String)` : le `try` rendait `""`, donc
**tout état produit par un job portait un `engine_commit` VIDE**, et le Pilier C en tirait
`estimator_identified = false` avec un message disant que la version de l'estimateur est inconnue.
Un champ qui ne peut être rempli que sur le nœud de connexion n'est pas un champ de provenance.

⚠️ ET J'AI D'ABORD ACCUSÉ LE MAUVAIS MÉCANISME. J'avais annoncé au couloir O que la cause était
« le producteur lit `.git/HEAD`, qui est un FICHIER dans un worktree ». C'est faux : le producteur
n'ouvrait aucun fichier, il appelait un binaire absent. Les messages « sed: can't read .git/HEAD:
Not a directory » que j'avais pris pour la preuve viennent des EN-TÊTES de mes sbatch, un tout autre
code. Lire la trace avant le mécanisme.

Les quatre cas, comme dans `src/pkdt/pillar_c/provenance.py`, dont ceci est le portage Julia (le
relevé qui l'accompagne, « ces deux fichiers étaient les seuls du dépôt à appeler `git` ainsi »,
avait manqué CETTE occurrence, qui est en Julia et en backticks) :
  1. `.git` dossier → c'est le gitdir ;
  2. `.git` fichier `gitdir: …` → le gitdir est celui qu'il nomme ;
  3. `HEAD` porte `ref: refs/heads/x` → résolu dans le gitdir, le dossier commun, puis `packed-refs` ;
  4. `HEAD` porte un SHA nu (worktree DÉTACHÉ, ce que `--detach` produit) → c'est la réponse.

Rend `""` plutôt que de lever : un ajustement ne doit pas échouer parce que sa provenance est
illisible — mais `""` veut alors dire « illisible », et le Pilier C le lit comme tel."""
function git_head_disque(depart::AbstractString; court::Int=8)
    gd = _git_dossier(depart)
    gd === nothing && return ""
    head = _git_lire(joinpath(gd, "HEAD"))
    head === nothing && return ""
    sha = startswith(head, "ref:") ?
          _git_resoudre_ref(gd, String(strip(split(head, ":", limit=2)[2]))) : head
    (sha === nothing || isempty(sha)) && return ""
    return String(first(sha, max(1, court)))
end
