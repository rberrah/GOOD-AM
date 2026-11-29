#!/usr/bin/env python3
"""Les témoins simulés F1 : des vérités CONNUES, dans la famille exp-linéaire, pour scorer la découverte.

CE QUE CES JEUX SERVENT À MESURER. La couche NN+PySR (couloir O) propose une forme `z = f(covariables)`
à partir des EBE d'un modèle de base ; la réinsertion (`reinsert_discovered.jl`) la remet dans B et
laisse le BIC décider. Pour savoir si cette chaîne TROUVE quelque chose, il faut des jeux où la
réponse est écrite d'avance. C'est ce que ces quatre scénarios fournissent.

⚠️ LES VÉRITÉS SONT DANS LA FAMILLE EXP-LINÉAIRE (`φ_p = θ_p·exp(β·z)`), DÉLIBÉRÉMENT. Le lien de
réinsertion est exp-linéaire ; simuler une vérité hors de cette famille mesurerait l'inadéquation du
LIEN et non la capacité à DÉCOUVRIR, et les deux se confondraient dans le même échec. Ce que les
scénarios font varier est la forme de `z`, pas le lien.

LES QUATRE TÉMOINS, et ce que chacun isole (protocole §F1) :

  F1a  — DANS la liste : `z = Emax(CRCL)`, EC50 = médiane. C'est EXACTEMENT la forme fixe de M6.
         La découverte ne doit pas FAIRE MIEUX, elle doit rester à portée : une redécouverte exacte
         porte plus de constantes, donc un BIC légèrement PIRE, et c'est le comportement correct.
         Non-infériorité BILATÉRALE.
  F1b  — composite HORS liste : `z = (FM − FM_réf)/σ_FM`, FM = WT − LBM(WT, taille, sexe) par
         Janmahasatian. Aucune covariable BRUTE ne porte cette forme : il faut la COMPOSER de trois.
         C'est le cas où une découverte a quelque chose à apporter.
  F1b′ — seuil HORS liste : `z = max(0, AGE − 60)/10`. Non lisse, non monotone en dérivée : une
         famille de formes fixes ne l'approche pas, et un réseau peut l'apprendre.
  F1c  — TÉMOIN : leurres seulement, effet EXACTEMENT nul. Le scénario qui mesure le taux de faux
         positifs, et sans lequel les trois autres ne prouvent rien : une chaîne qui retient toujours
         réussirait F1a, F1b et F1b′.

⚠️ CE QUI EST ÉCRIT À CÔTÉ DE CHAQUE JEU, ET POURQUOI. Un sidecar `*_truth.json` porte la forme, ses
constantes, les leurres, ET LE z VRAI PAR SUJET. Sans le z par sujet, scorer « z recouvre-t-elle la
vérité ? » demanderait de re-dériver la formule dans le code du scoreur — donc de la réimplémenter,
donc de pouvoir la réimplémenter autrement. Le z vrai est une DONNÉE, pas une définition à recopier.

⚠️ ET L'EFFET EST MESURÉ, PAS ANNONCÉ. Chaque sidecar porte l'ÉTENDUE RÉALISÉE de `β·z` sur la
population tirée. Un β déclaré ne dit pas l'amplitude de l'effet : avec une covariable peu dispersée,
β = 0,3 ne déplace rien et l'échec de la découverte ne voudrait rien dire. Le scoreur lit l'étendue
réalisée avant de juger un échec.

LES LEURRES SONT PAR SCÉNARIO, parce qu'AGE est la VÉRITÉ de F1b′ et un leurre partout ailleurs.
Déclarer une liste globale de leurres aurait fait compter une découverte juste comme un faux positif.

Usage : python scripts/pillar_b/simulate_f1_scenarios.py [--outdir DIR] [--replicates N] [--scenario S]
clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def _primitives():
    """Les briques du simulateur existant, importées plutôt que recopiées.

    `simulate_validation_sets.py` porte la fonction de Bateman, le tirage des η, l'erreur résiduelle
    et la mise en forme NONMEM. Les recopier ici créerait deux simulateurs qui divergeraient — et
    c'est le défaut de forme que ce pilier répare ailleurs (deux producteurs de manifestes, deux
    lectures de M2). On importe le module par son chemin, puisqu'il vit dans `scripts/`.
    """
    chemin = ROOT / "scripts" / "pillar_b" / "simulate_validation_sets.py"
    spec = importlib.util.spec_from_file_location("_sim_val", chemin)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SV = _primitives()

# ── LE PLAN, celui de drug_04 : 1 cmt oral, 60 sujets, 8 prélèvements ────────────────────────────
N_SUJETS = 60
TIMES = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0])
DOSE = 100.0
THETA = {"CL": 4.0, "V": 50.0, "ka": 1.1}
OMEGA = {"CL": 0.09, "V": 0.04, "ka": 0.16}      # variances sur l'échelle log
# ⚠️ `SV.draw_individual` attend un ÉCART-TYPE. Lui passer OMEGA (une variance) a produit, du 11/10 au
# 06/11/2026, des jeux dont la variance réalisée valait OMEGA² : CL 0,0081, V 0,0016, ka 0,0256, soit
# des CV de 9, 4 et 16 % au lieu de 30, 20 et 40 %, et un fichier de vérité qui le niait. L'ancien jeu
# reste dans data/sim_f1 ; la vérité voulue se simule dans data/sim_f1_iiv.
OMEGA_SD = {k: math.sqrt(v) for k, v in OMEGA.items()}
GRAINE_MERE = 20261011
MAX_CORR_LEURRE = 0.25


def lbm_janmahasatian(wt: np.ndarray, taille_m: np.ndarray, sexe: np.ndarray) -> np.ndarray:
    """Masse maigre, Janmahasatian 2005 (*Clin Pharmacokinet*).

    Hommes   : LBM = 9270·WT / (6680 + 216·IMC)
    Femmes   : LBM = 9270·WT / (8780 + 244·IMC)
    `sexe` : 1 = homme, 0 = femme — la convention du jeu, DÉCLARÉE ici parce qu'une inversion
    silencieuse rendrait une masse grasse plausible et fausse.
    """
    imc = wt / taille_m**2
    num = 9270.0 * wt
    return np.where(sexe == 1, num / (6680.0 + 216.0 * imc), num / (8780.0 + 244.0 * imc))


def tirer_covariables(rng: np.random.Generator, n: int, acting: list[str]) -> pd.DataFrame:
    """Les covariables, avec WT et TAILLE CORRÉLÉS et les leurres quasi orthogonaux aux agissantes.

    La corrélation WT–taille n'est pas un détail : la masse grasse de F1b est une fonction des DEUX,
    et les tirer indépendamment donnerait des IMC absurdes (un sujet de 45 kg pour 1,95 m) dont la
    FM serait dominée par le bruit du tirage.

    Et les leurres sont REDESSINÉS jusqu'à être quasi orthogonaux aux covariables agissantes du
    scénario : à n = 60, un tirage malheureux corrèle un leurre à 0,3 avec la vérité, et le retenir
    devient défendable — ce qui transforme un test de spécificité binaire en appréciation.
    """
    for _ in range(400):
        taille = np.clip(rng.normal(1.70, 0.09, n), 1.45, 1.98)
        # Poids corrélé à la taille par l'IMC : IMC ~ N(25, 4), donc WT = IMC·taille².
        imc = np.clip(rng.normal(25.0, 4.0, n), 17.0, 42.0)
        wt = np.round(imc * taille**2, 1)
        d = pd.DataFrame({
            "WT": wt,
            "HT_M": np.round(taille, 3),
            "SEX": rng.integers(0, 2, n),
            "CRCL": np.round(np.clip(rng.normal(95.0, 28.0, n), 25.0, 170.0), 1),
            "AGE": np.clip(rng.normal(52.0, 16.0, n), 19, 88).astype(int),
            "ALB": np.round(np.clip(rng.normal(40.0, 4.5, n), 25.0, 52.0), 1),
            "GENO": rng.integers(0, 2, n),
        })
        leurres = [c for c in d.columns if c not in acting]
        if not acting:
            return d
        pires = [abs(np.corrcoef(d[a], d[b])[0, 1]) for a in acting for b in leurres]
        if max(pires) <= MAX_CORR_LEURRE:
            return d
    return d


# ── LES QUATRE VÉRITÉS ───────────────────────────────────────────────────────────────────────────
# Chacune rend (z_par_sujet, parametre_cible, beta, description, covariables_agissantes).
# `z` est CENTRÉ quand la forme le permet, pour que θ garde son sens de valeur typique.

def _centre_reduit(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    """z centré-réduit, et les deux constantes qui permettent de le rejouer sur un patient nouveau.

    ⚠️ POURQUOI LES TROIS SCÉNARIOS À EFFET NON NUL SONT STANDARDISÉS, ET β = 0,30 PARTOUT.
    Première passe, avec des β choisis à l'intuition : l'effet réalisé valait **4,0× sur F1b, 2,2×
    sur F1b′ et 1,3× sur F1a**. F1a était donc cinq fois plus faible que F1b, et un échec de la
    découverte y aurait confondu « la forme est dans la liste » avec « l'effet était trop faible ».
    Les scénarios sont censés faire varier la FORME, pas l'amplitude.
    
    En standardisant z, `SD(β·z) = β` par construction : les trois portent le même effet, et le
    protocole fixe déjà β = 0,30 pour F1b. Le scoring n'y perd rien — il se fait par CORRÉLATION
    entre le z retrouvé et le z vrai, qui est invariante d'échelle.
    """
    c = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    sd = sd if sd > 1e-12 else 1.0
    return (x - c) / sd, c, sd


# β COMMUN aux trois scénarios à effet : avec z standardisé, SD(β·z) = β exactement.
BETA_COMMUN = 0.30


def verite_f1a(d: pd.DataFrame) -> dict:
    ec50 = float(np.median(d["CRCL"]))
    emax = d["CRCL"].to_numpy() / (ec50 + d["CRCL"].to_numpy())
    z, c, sd = _centre_reduit(emax)
    return {"z": z, "cible": "CL", "beta": BETA_COMMUN,
            "forme": f"Emax(CRCL) centre-reduit, EC50 = mediane = {ec50:.1f}",
            "agissantes": ["CRCL"],
            "constantes": {"EC50": ec50, "centre": c, "sigma": sd},
            "dans_la_liste_de_m6": True}


def verite_f1b(d: pd.DataFrame) -> dict:
    fm = d["WT"].to_numpy() - lbm_janmahasatian(d["WT"].to_numpy(), d["HT_M"].to_numpy(),
                                                d["SEX"].to_numpy())
    z, ref, sd = _centre_reduit(fm)
    return {"z": z, "cible": "V", "beta": BETA_COMMUN,
            "forme": "(FM - FM_ref)/sigma_FM, FM = WT - LBM_Janmahasatian(WT, HT_M, SEX)",
            "agissantes": ["WT", "HT_M", "SEX"],
            "constantes": {"FM_ref": ref, "sigma_FM": sd},
            "fm_par_sujet": [float(x) for x in fm],
            "dans_la_liste_de_m6": False}


def verite_f1bp(d: pd.DataFrame) -> dict:
    brut = np.maximum(0.0, d["AGE"].to_numpy() - 60.0) / 10.0
    z, c, sd = _centre_reduit(brut)
    return {"z": z, "cible": "CL", "beta": BETA_COMMUN,
            "forme": "max(0, AGE - 60)/10, centre-reduit",
            "agissantes": ["AGE"],
            "constantes": {"seuil": 60.0, "echelle": 10.0, "centre": c, "sigma": sd},
            "z_brut_par_sujet": [float(x) for x in brut],
            "n_au_dessus_du_seuil": int((d["AGE"] > 60).sum()),
            "dans_la_liste_de_m6": False}


def verite_f1c(d: pd.DataFrame) -> dict:
    return {"z": np.zeros(len(d)), "cible": None, "beta": 0.0,
            "forme": "AUCUN effet : temoin de faux positif",
            "agissantes": [], "constantes": {}, "dans_la_liste_de_m6": False}


# ── LES DEUX VÉRITÉS AJOUTÉES LE 2026-11-02 (pré-enregistrées, critères de F1b) ──────────────────
# ⚠️ ELLES SONT AJOUTÉES EN FIN DE `SCENARIOS`, ET CE N'EST PAS UNE QUESTION DE STYLE. La graine
# vaut `GRAINE_MERE + 1000·(1 + index dans SCENARIOS) + replicat` : insérer un scénario AVANT un
# autre décale sa graine, et les 80 jeux déjà sur le disque ne seraient plus reproductibles par le
# code qui prétend les produire. F1d et F1e prennent donc les index 4 et 5, soit +5000 et +6000,
# libres. `tests/test_pillar_b_f1_scenarios.py` REMESURE cette invariance plutôt que de l'affirmer.

def verite_f1d(d: pd.DataFrame) -> dict:
    """F1d — IMC = WT / taille², sur CL.

    CE QUE CE SCÉNARIO MET À L'ÉPREUVE, et qui n'est pas ce que son intitulé suggère. La masse
    grasse de F1b est une DIFFÉRENCE (WT − LBM) ; l'IMC est un RAPPORT (WT/taille²). Mais MESURÉ sur
    20 tirages de cette population, la vérité de F1d est portée par le POIDS SEUL à |r| = 0,831
    [0,727 ; 0,915], contre 0,776 [0,682 ; 0,870] pour F1b, et la taille n'y pèse que 0,081. La
    référence — la meilleure forme fixe sur les covariables AGISSANTES — est donc en pratique une
    forme fixe sur le poids, et elle part de PLUS HAUT que sur F1b.
    Conséquence à lire avec le verdict : un échec de F1d ne dirait pas « la découverte ne trouve pas
    un rapport », il dirait « une puissance du poids suffisait déjà ». Les critères sont ceux de F1b
    parce que le pré-enregistrement le dit ; la difficulté, elle, n'est pas la même.
    """
    imc = d["WT"].to_numpy() / d["HT_M"].to_numpy() ** 2
    z, c, sd = _centre_reduit(imc)
    return {"z": z, "cible": "CL", "beta": BETA_COMMUN,
            "forme": "(IMC - IMC_ref)/sigma_IMC, IMC = WT / HT_M^2",
            "agissantes": ["WT", "HT_M"],
            "constantes": {"IMC_ref": c, "sigma_IMC": sd},
            "imc_par_sujet": [float(x) for x in imc],
            "dans_la_liste_de_m6": False}


def verite_f1e(d: pd.DataFrame) -> dict:
    """F1e — masse maigre de Janmahasatian, sur CL.

    C'est le COMPLÉMENT de F1b : même formule de Janmahasatian, mais la masse MAIGRE au lieu de la
    masse grasse, et sur CL au lieu de V. Mesuré sur 20 tirages, son profil de corrélations brutes
    est proche de celui de F1b — WT 0,782, SEX 0,621, HT_M 0,576, contre 0,776 / 0,562 / 0,281 — la
    différence tenant au poids de la TAILLE, deux fois plus fort ici. Ce que F1e ajoute est donc le
    PARAMÈTRE CIBLE et une taille plus porteuse, pas une nouvelle famille de composite : à dire
    ainsi, et non « un second composite hors bibliothèque ».
    """
    lbm = lbm_janmahasatian(d["WT"].to_numpy(), d["HT_M"].to_numpy(), d["SEX"].to_numpy())
    z, ref, sd = _centre_reduit(lbm)
    return {"z": z, "cible": "CL", "beta": BETA_COMMUN,
            "forme": "(LBM - LBM_ref)/sigma_LBM, LBM = LBM_Janmahasatian(WT, HT_M, SEX)",
            "agissantes": ["WT", "HT_M", "SEX"],
            "constantes": {"LBM_ref": ref, "sigma_LBM": sd},
            "lbm_par_sujet": [float(x) for x in lbm],
            "dans_la_liste_de_m6": False}


# ── F4 (2026-11-08) : UN MODÈLE PUBLIÉ OÙ LE NON-LINÉAIRE EST NETTEMENT MEILLEUR QUE LE LINÉAIRE ──
# Demande du propriétaire, 08/11 : « tester sur des modèles où l'on sait que le modèle avec la ou les
# covariables non linéaires est réellement meilleur que le linéaire ». F1 ne le garantit pas : à
# β = 0,30 par écart-type, ses vérités sont presque linéaires dans la plage tirée (IMC porté par le
# poids à |r| = 0,83), et le réseau ne battait la base linéaire que dans 5 à 15 répliques sur 20.
#
# LA VÉRITÉ EST LE MODÈLE PÉDIATRIQUE DE RÉFÉRENCE, AUX CONSTANTES PUBLIÉES, ET À SON AMPLITUDE :
#   CL = CL_adulte · (WT/70)^0,75 · PMA^γ / (PMA^γ + TM50^γ),  TM50 = 47,7 sem., γ = 3,4
# (allométrie : Anderson & Holford 2008 ; maturation du DFG : Rhodin et al. 2009). Deux covariables
# agissantes, fortement corrélées (r(log WT, log PMA) ≈ 0,95), et une sigmoïde que ni la puissance
# ni l'Emax de M6 ne reproduisent.
#
# ⚠️ L'AMPLITUDE N'EST PAS β = 0,30, ET C'EST LE POINT. Mesuré le 08/11 sur la VÉRITÉ SEULE (aucune
# méthode lancée ; 20 tirages de 120 sujets, PMA log-uniforme de 24 à 976 semaines) : l'effet vrai a
# un écart-type de 1,33 sur l'échelle log ; une forme LINÉAIRE du poids en laisse 0,91, la meilleure
# forme fixe seule 0,28, la meilleure PAIRE de formes fixes (puissance du poids + PMA linéaire) 0,11.
# Ramené à β = 0,30, le résidu de la meilleure forme seule tomberait à 0,06 et ne paierait plus les
# trois constantes de la vérité. F4 porte donc l'amplitude publiée, β = SD(effet brut), et
# `test_tous_les_scenarios_a_effet_portent_le_meme_effet` l'exempte en le disant.
#
# ⚠️ V ∝ WT (allométrie d'exposant 1, mêmes sources) et la dose en mg/kg : sans cela, un nouveau-né
# de 1,7 kg aurait V = 50 L, une constante d'élimination de 0,004 h⁻¹ et une CL non identifiable sur
# 12 h. L'effet sur V n'est modélisé par AUCUN des modèles comparés (base, référence, oracle,
# découverte) : ω_V l'absorbe partout pareil, et la cible reste CL.
TM50_SEMAINES = 47.7
HILL_MATURATION = 3.4
EXPOSANT_ALLOMETRIQUE_CL = 0.75
PMA_MIN_SEMAINES = 24.0
#: La plage d'âge post-menstruel de chaque scénario F4, en semaines : F4a jusqu'à 18 ans, F4b
#: jusqu'à 9 ans, où la sigmoïde pèse davantage. Mesuré sur la vérité seule : la meilleure forme fixe
#: seule laisse 0,28 (F4a) et 0,20 (F4b) d'écart-type d'effet.
PMA_MAX_SEMAINES = {"F4a": 976.0, "F4b": 520.0}
# Poids médian contre l'âge post-menstruel (approximation des courbes de Fenton et de l'OMS, sexes
# confondus), interpolé en log ; la dispersion autour est log-normale d'écart-type 0,12.
_PMA_GRILLE = np.array([24, 28, 32, 36, 40, 44, 48, 57, 66, 79, 92, 144, 196, 248, 300, 352, 456,
                        560, 664, 768, 872, 976.0])
_WT_GRILLE = np.array([0.65, 1.1, 1.7, 2.6, 3.4, 4.3, 5.4, 6.7, 7.6, 8.6, 9.4, 12.0, 14.2, 16.2,
                       18.3, 20.5, 25.6, 31.5, 39.5, 49.0, 56.5, 61.0])


def tirer_covariables_pediatrie(rng: np.random.Generator, n: int, acting: list[str],
                                pma_max: float) -> pd.DataFrame:
    """PMA log-uniforme, poids tiré autour de la médiane pour l'âge ; leurres orthogonaux, comme F1."""
    for _ in range(400):
        pma = np.exp(rng.uniform(np.log(PMA_MIN_SEMAINES), np.log(pma_max), n))
        wt = np.exp(np.interp(np.log(pma), np.log(_PMA_GRILLE), np.log(_WT_GRILLE)))
        wt = wt * np.exp(rng.normal(0.0, 0.12, n))
        d = pd.DataFrame({
            "PMA": np.round(pma, 1),
            "WT": np.round(wt, 2),
            "SEX": rng.integers(0, 2, n),
            "ALB": np.round(np.clip(rng.normal(38.0, 4.5, n), 25.0, 52.0), 1),
            "GENO": rng.integers(0, 2, n),
        })
        leurres = [c for c in d.columns if c not in acting]
        if not acting:
            return d
        pires = [abs(np.corrcoef(d[a], d[b])[0, 1]) for a in acting for b in leurres]
        if max(pires) <= MAX_CORR_LEURRE:
            return d
    return d


def facteur_maturation(pma: np.ndarray) -> np.ndarray:
    return pma ** HILL_MATURATION / (pma ** HILL_MATURATION + TM50_SEMAINES ** HILL_MATURATION)


def _verite_f4(d: pd.DataFrame) -> dict:
    wt, pma = d["WT"].to_numpy(dtype=float), d["PMA"].to_numpy(dtype=float)
    brut = EXPOSANT_ALLOMETRIQUE_CL * np.log(wt / 70.0) + np.log(facteur_maturation(pma))
    z, c, sd = _centre_reduit(brut)
    # β = SD(brut) : β·z = brut − c, donc CL_i = CL_adulte·exp(brut_i) une fois `decalage_log` = c
    # appliqué, exactement le modèle publié.
    return {"z": z, "cible": "CL", "beta": sd, "decalage_log": c,
            "forme": ("0.75*log(WT/70) + log(PMA^3.4/(PMA^3.4 + 47.7^3.4)), centre-reduit ; "
                      "Anderson & Holford 2008, Rhodin et al. 2009"),
            "agissantes": ["WT", "PMA"],
            "constantes": {"exposant_allometrique": EXPOSANT_ALLOMETRIQUE_CL,
                           "TM50_semaines": TM50_SEMAINES, "Hill": HILL_MATURATION,
                           "centre": c, "sigma": sd},
            "n_constantes_publiees": 3,
            "effet_brut_par_sujet": [float(x) for x in brut],
            "facteur_maturation_par_sujet": [float(x) for x in facteur_maturation(pma)],
            "dans_la_liste_de_m6": False}


def verite_f4a(d: pd.DataFrame) -> dict:
    return _verite_f4(d)


def verite_f4b(d: pd.DataFrame) -> dict:
    return _verite_f4(d)


SCENARIOS = {"F1a": verite_f1a, "F1b": verite_f1b, "F1bp": verite_f1bp, "F1c": verite_f1c,
             "F1d": verite_f1d, "F1e": verite_f1e,
             # F4 s'AJOUTE à la fin (règle des graines, plus haut) : index 6 et 7, +7000 et +8000.
             "F4a": verite_f4a, "F4b": verite_f4b}


def tirer_pour(scenario: str, rng: np.random.Generator, n: int, acting: list[str]) -> pd.DataFrame:
    """Le tirage de covariables du scénario : adulte pour F1, pédiatrique pour F4."""
    if scenario in PMA_MAX_SEMAINES:
        return tirer_covariables_pediatrie(rng, n, acting, PMA_MAX_SEMAINES[scenario])
    return tirer_covariables(rng, n, acting)


def simuler_un(scenario: str, replicat: int) -> tuple[pd.DataFrame, dict]:
    # Graine DÉRIVÉE du nom du scénario et du réplicat : deux appels rendent le même jeu, et deux
    # réplicats ne partagent ni covariables ni η. Un simulateur non reproductible ne sert à rien.
    graine = GRAINE_MERE + 1000 * (1 + list(SCENARIOS).index(scenario)) + replicat
    rng = np.random.default_rng(graine)
    # Première passe pour connaître les agissantes, puis tirage sous contrainte d'orthogonalité.
    d0 = tirer_pour(scenario, np.random.default_rng(graine), N_SUJETS, [])
    agissantes = SCENARIOS[scenario](d0)["agissantes"]
    d = tirer_pour(scenario, rng, N_SUJETS, agissantes)
    v = SCENARIOS[scenario](d)
    pediatrique = scenario in PMA_MAX_SEMAINES

    rng_eta = np.random.default_rng(graine + 500_000)
    rng_err = np.random.default_rng(graine + 900_000)
    rows: list[dict] = []
    for i in range(N_SUJETS):
        sid = i + 1
        p = SV.draw_individual(rng_eta, THETA, OMEGA_SD)
        if v["cible"] is not None:
            # ⚠️ LA COVARIABLE MULTIPLIE LA VALEUR TYPIQUE AVANT l'η, pas après. Ainsi ω reste la
            # variabilité RÉSIDUELLE inexpliquée, et un modèle qui trouve la forme doit voir ω
            # DIMINUER. L'appliquer après l'η laisserait ω inchangé et le succès invisible.
            p[v["cible"]] *= math.exp(v["beta"] * float(v["z"][i]) + v.get("decalage_log", 0.0))
        dose = DOSE
        if pediatrique:
            # F4 : V ∝ WT et dose en mg/kg (voir l'en-tête de F4) ; aucun modèle comparé ne pose V ∝ WT.
            echelle = float(d["WT"].iloc[i]) / 70.0
            p["V"] *= echelle
            dose = round(DOSE * echelle, 4)
        ipred = SV.c_1cmt_oral_single(TIMES, dose, p["CL"], p["V"], p["ka"])
        rows.append(SV.dose_row(sid, 0.0, dose, SV.CMT_ORAL_DOSE))
        rows += SV.obs_rows(sid, TIMES, SV.add_residual(rng_err, ipred), SV.CMT_ORAL_OBS)

    covs = {i + 1: {c: (int(d[c].iloc[i]) if c in ("SEX", "AGE", "GENO") else float(d[c].iloc[i]))
                    for c in d.columns} for i in range(N_SUJETS)}
    df = SV.finalise(rows, covs)

    bz = v["beta"] * v["z"]
    verite = {
        "scenario": scenario, "replicat": replicat, "graine": graine,
        "plan": f"1cmt oral, {N_SUJETS} sujets, {len(TIMES)} prelevements, dose {DOSE}",
        "theta": THETA, "omega2": OMEGA, "omega_sd": OMEGA_SD,
        "cible": v["cible"], "beta": v["beta"], "forme": v["forme"],
        "constantes": v["constantes"],
        "covariables_agissantes": v["agissantes"],
        # ⚠️ PAR SCÉNARIO : AGE est la VÉRITÉ de F1b', et un leurre partout ailleurs. Une liste
        # globale ferait compter une découverte juste comme un faux positif.
        "leurres": [c for c in d.columns if c not in v["agissantes"]],
        "dans_la_liste_de_m6": v["dans_la_liste_de_m6"],
        # LE z VRAI PAR SUJET : une donnée, pas une formule à recopier dans le scoreur.
        "z_vrai_par_sujet": [float(x) for x in v["z"]],
        # L'EFFET RÉALISÉ, mesuré sur la population tirée et non annoncé. Un β déclaré ne dit pas
        # l'amplitude : avec une covariable peu dispersée, l'effet est nul et l'echec ne veut rien dire.
        "effet_realise": {
            "beta_z_min": float(np.min(bz)), "beta_z_max": float(np.max(bz)),
            "beta_z_etendue": float(np.max(bz) - np.min(bz)),
            "beta_z_sd": float(np.std(bz, ddof=1)) if len(bz) > 1 else 0.0,
            "facteur_multiplicatif_min": float(np.exp(np.min(bz))),
            "facteur_multiplicatif_max": float(np.exp(np.max(bz))),
            "lecture": ("l'etendue de beta*z est le deplacement en log du parametre cible entre le "
                        "sujet le moins et le plus affecte ; exp() en donne le facteur"),
        },
        "clinical_use": False, "research_poc_only": True,
    }
    if pediatrique:
        # Le θ de CL au CENTRE de z, pour comparer l'estimé à la vérité (CL_adulte = THETA["CL"]).
        verite["theta_cl_au_centre_de_z"] = THETA["CL"] * math.exp(v["decalage_log"])
        verite["v_proportionnel_au_poids"] = True
        verite["dose_mg_par_kg"] = DOSE / 70.0
        verite["plage_pma_semaines"] = [PMA_MIN_SEMAINES, PMA_MAX_SEMAINES[scenario]]
        verite["plan"] = (f"1cmt oral, {N_SUJETS} sujets, {len(TIMES)} prelevements, dose "
                          f"{DOSE / 70.0:.4f} mg/kg, V proportionnel au poids")
    for extra in ("fm_par_sujet", "imc_par_sujet", "lbm_par_sujet", "z_brut_par_sujet",
                  "n_au_dessus_du_seuil", "effet_brut_par_sujet", "facteur_maturation_par_sujet",
                  "n_constantes_publiees", "decalage_log"):
        if extra in v:
            verite[extra] = v[extra]
    return df, verite


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", default=str(ROOT / "data" / "sim_f1_iiv"))
    ap.add_argument("--replicates", type=int, default=20)
    ap.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    ap.add_argument("--n-sujets", type=int, default=60)
    a = ap.parse_args()
    global N_SUJETS
    N_SUJETS = a.n_sujets
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    noms = list(SCENARIOS) if a.scenario == "all" else [a.scenario]

    resume: list[dict] = []
    for sc in noms:
        for r in range(1, a.replicates + 1):
            df, verite = simuler_un(sc, r)
            base = out / f"{sc}_r{r:02d}"
            df.to_csv(f"{base}.csv", index=False)
            Path(f"{base}_truth.json").write_text(
                json.dumps(verite, indent=2, ensure_ascii=True) + "\n")
            resume.append({"scenario": sc, "replicat": r,
                           "etendue_beta_z": verite["effet_realise"]["beta_z_etendue"],
                           "cible": verite["cible"], "n_obs": int((df["MDV"] == 0).sum())})
        et = [x["etendue_beta_z"] for x in resume if x["scenario"] == sc]
        print(f"{sc:5s} · {a.replicates} replicats · cible {resume[-1]['cible'] or '-'} · "
              f"etendue de beta*z : {np.min(et):.3f} a {np.max(et):.3f} "
              f"(facteur {math.exp(np.min(et)):.2f}x a {math.exp(np.max(et)):.2f}x)")

    # ⚠️ L'INDEX SE FUSIONNE, IL NE SE REMPLACE PAS. Écrit tel quel, un appel `--scenario F1d`
    # réécrivait `F1_INDEX.json` avec le SEUL F1d et effaçait de l'index les quatre scénarios
    # restés sur le disque — un index qui décrit moins que le répertoire qu'il indexe, et rien ne
    # l'aurait signalé. Les entrées des scénarios NON regénérés sont donc conservées.
    idx_p = out / "F1_INDEX.json"
    garde_jeux, garde_formes = [], {}
    if idx_p.is_file():
        try:
            vieux = json.loads(idx_p.read_text())
            garde_jeux = [x for x in vieux.get("jeux", []) if x.get("scenario") not in noms]
            garde_formes = {k: v for k, v in (vieux.get("scenarios") or {}).items()
                            if k not in noms}
        except (json.JSONDecodeError, OSError):
            # Un index illisible ne doit pas faire perdre la simulation qui vient de tourner : on
            # repart d'un index neuf, et le compte imprimé ci-dessous le dit.
            garde_jeux, garde_formes = [], {}
    formes = {k: SCENARIOS[k](tirer_pour(k, np.random.default_rng(1), 60, []))["forme"]
              for k in noms}
    idx_p.write_text(json.dumps({
        "mesure": "temoins simules F1 pour scorer la decouverte NN+PySR",
        "date": "2026-10-11", "producteur": "scripts/pillar_b/simulate_f1_scenarios.py",
        "n_sujets": N_SUJETS, "n_prelevements": len(TIMES), "replicats": a.replicates,
        "scenarios": {**garde_formes, **formes},
        "jeux": garde_jeux + resume,
        "scenarios_regeneres_cet_appel": noms,
        "clinical_use": False, "research_poc_only": True,
    }, indent=2, ensure_ascii=True) + "\n")
    if garde_jeux:
        print(f"index fusionne : {len(garde_jeux)} jeu(x) conserve(s) d'un appel anterieur")
    print(f"\necrit : {out} ({len(resume)} jeux + sidecars + F1_INDEX.json)")


if __name__ == "__main__":
    main()
