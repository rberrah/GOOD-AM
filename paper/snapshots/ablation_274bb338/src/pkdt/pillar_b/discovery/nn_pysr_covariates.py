"""Réseau + PySR sur les EBE du pilier B : des expressions de covariables à RÉINSÉRER, pas à croire.

Bras F de `docs/PILLAR_B_PAPER_PROTOCOL.md` (§5bis). Chaîne :

1. le modèle de base de B écrit ses EBE : `M3_ebe_patient.csv` (une ligne par patient, `eta_<P>`,
   covariables brutes, `mode_converged`), `M3_ebe_occasion.csv` sous IOV (une ligne par occasion,
   `kappa_<P>`), et `M3_ebe.json` ;
2. on écarte les modes conditionnels dont le gradient atteint |g|∞ dépasse un seuil déclaré (pas le
   booléen de convergence, qui ne mesure pas la qualité du mode) ; un petit réseau (ensemble de
   perceptrons, graines déclarées) apprend η_p = f(covariables) ;
   s'il ne prédit pas η HORS PLI mieux que la moyenne, on s'arrête : aucune expression ;
3. PySR distille la surface du réseau en expressions z = f(covariables) (front de Pareto) ;
4. chaque expression retenue est écrite comme une COLONNE z par sujet, standardisée sur les données
   d'apprentissage, dans un dossier `cand_<i>/` au format de `reinsert_discovered.jl`, pour que B la
   réinsère par son lien φ = θ·exp(β·z) et la juge au BIC.

Ce module ne décide RIEN : il ne compare pas au BIC, il ne retient aucune forme. Il propose. Le juge
est la réinsertion dans B, avec les constantes de z comptées dans k (`count_constants`) et un test
de transfert hors échantillon où la standardisation et les constantes restent FIGÉES.

Leçon de JaxNN v0.9 qu'on ne reproduit pas : une formule ajustée sur la surface d'un réseau décrit
le réseau, pas les données. Elle ne vaut qu'une fois réajustée dans le modèle et transférée.

clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ORIGIN = "discovered_nn_pysr"
ID_COLUMNS = ("subject_id", "patient_id", "occasion")
CONVERGENCE_COLUMN = "mode_converged"
GRADIENT_COLUMN = "grad_inf_norm"
EXIT_COLUMN = "exit_reason"


# ── EBE ─────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class EBETable:
    """Les EBE d'un modèle de base et les covariables brutes, au grain sujet-moteur."""

    df: pd.DataFrame
    eta_columns: list[str]
    covariate_columns: list[str]
    meta: dict[str, Any] = field(default_factory=dict)

    def target_column(self, param: str) -> str:
        """`CL` → `eta_CL` ; `kappa_CL` (grain occasion) ou `eta_CL` passent tels quels."""
        col = param if param.startswith(("eta_", "kappa_")) else f"eta_{param}"
        if col not in self.eta_columns:
            raise ValueError(f"{col!r} absent : cibles exportées = {self.eta_columns}")
        return col

    def target(self, param: str) -> np.ndarray:
        return self.df[self.target_column(param)].to_numpy(dtype=float)


def load_ebe(csv_path: str | Path, json_path: str | Path | None = None) -> EBETable:
    """Lit l'export de B. Refuse un fichier sans `subject_id`, sans colonne `eta_`, ou dont les
    sujets ne sont pas uniques au grain annoncé : une table mal formée ne doit pas produire de
    formule, elle doit échouer."""
    df = pd.read_csv(csv_path)
    if "subject_id" not in df.columns and "patient_id" not in df.columns:
        raise ValueError("ni `subject_id` ni `patient_id` : ce n'est pas un export d'EBE de B")
    keys = [c for c in ID_COLUMNS if c in df.columns]
    if df.duplicated(subset=keys).any():
        raise ValueError(f"sujets non uniques au grain {keys}")
    # Grain patient : `eta_` ; grain occasion : `kappa_`. Une table porte l'un OU l'autre — un
    # `eta_` répété par occasion surpondérerait les patients à cinq occasions (B, 11/10).
    eta = [c for c in df.columns if c.startswith(("eta_", "kappa_"))]
    if not eta:
        raise ValueError("aucune colonne `eta_` ni `kappa_` : aucune cible exportée")
    if any(c.startswith("eta_") for c in eta) and "occasion" in df.columns:
        raise ValueError("`eta_` au grain occasion : le niveau patient doit être exporté une fois par patient")
    meta: dict[str, Any] = {}
    if json_path is not None:
        meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    group = meta.get("group_column")
    excluded = set(keys) | set(eta) | {CONVERGENCE_COLUMN, GRADIENT_COLUMN, EXIT_COLUMN} | ({group} if group else set())
    cov = [c for c in df.columns if c not in excluded]
    declared = meta.get("covariates") or meta.get("raw_covariate_columns")
    if declared:
        missing = [c for c in declared if c not in df.columns]
        if missing:
            raise ValueError(f"covariables déclarées dans le JSON mais absentes du CSV : {missing}")
        cov = list(declared)
    return EBETable(df=df, eta_columns=eta, covariate_columns=cov, meta=meta)


def _data_digest(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=float).tobytes())
    h.update(np.ascontiguousarray(y, dtype=float).tobytes())
    return h.hexdigest()[:16]


def _complete_rows(table: EBETable, param: str, covariates: Sequence[str], mode_policy: str = "gradient",
                   grad_threshold: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Lignes complètes, et la politique sur la qualité des modes conditionnels.

    Le booléen `mode_converged` NE MESURE PAS la qualité d'un mode (B, 11/10) : son critère
    `max|g| < 1e-6` est de l'ordre du bruit de la différence centrée qui estime le gradient (pas
    h = 1e-3, erreur ~h²). Il est donc quasi inatteignable, et le plafond n'y change rien : de 50 à
    500 pas de Newton, 10 sujets convergés sur 20 dans les deux cas, |g| médian 7,22e-7. Exclure
    sur ce booléen écarterait des modes sains, et ne laisserait qu'environ 45 sujets sur 186 sur
    Woillard.

    Politiques :
    - `gradient` (défaut) : garde |g|∞ < seuil (`grad_inf_norm`, seuil lu dans le JSON ou passé,
      1e-4 sinon). Sans cette colonne, aucune exclusion, et la sortie dit que la qualité des modes
      n'est pas mesurée ;
    - `exclude_flag` : exclut sur le booléen, en sensibilité seulement ;
    - `include` : garde tout."""
    X = table.df[list(covariates)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = table.target(param)
    keep = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    info: dict[str, Any] = {"mode_policy": mode_policy}
    if CONVERGENCE_COLUMN in table.df.columns:
        conv = table.df[CONVERGENCE_COLUMN].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
        info["n_flag_unconverged"] = int((keep & ~conv).sum())
    if mode_policy == "gradient":
        if GRADIENT_COLUMN in table.df.columns:
            thr = float(grad_threshold if grad_threshold is not None else table.meta.get("grad_threshold", 1e-4))
            g = pd.to_numeric(table.df[GRADIENT_COLUMN], errors="coerce").to_numpy(dtype=float)
            good = np.isfinite(g) & (g < thr)
            info.update({"grad_threshold": thr, "n_excluded_gradient": int((keep & ~good).sum())})
            keep = keep & good
        else:
            info["mode_quality"] = "non mesurée : pas de colonne grad_inf_norm (ex. sous IOV) ; aucune exclusion"
    elif mode_policy == "exclude_flag":
        if CONVERGENCE_COLUMN not in table.df.columns:
            raise ValueError("exclude_flag demande la colonne mode_converged")
        keep = keep & conv
    elif mode_policy != "include":
        raise ValueError("mode_policy : 'gradient', 'exclude_flag' ou 'include'")
    return X[keep], y[keep], keep, info


def _shrinkage_of(table: EBETable, target: str) -> float | None:
    """Rétrécissement (%) de la cible, lu dans `M3_ebe.json` (`shrinkage_pct`, calculé par B sur ω²
    — une VARIANCE). Clé acceptée : le nom du paramètre ou la colonne (`CL` ou `eta_CL`)."""
    shr = table.meta.get("shrinkage_pct")
    if not isinstance(shr, dict):
        return None
    bare = target.split("_", 1)[1] if target.startswith(("eta_", "kappa_")) else target
    for k in (target, bare):
        if k in shr and shr[k] is not None:
            return float(shr[k])
    return None


# ── réseau ──────────────────────────────────────────────────────────────────────────────────────


@dataclass
class NNSurface:
    """Ensemble de perceptrons sur covariables standardisées. `cv_r2` est mesuré HORS PLI, par
    validation croisée IMBRIQUÉE : la taille et la régularisation sont choisies DANS chaque pli
    d'apprentissage, donc le R² hors pli n'a pas vu le pli qu'il juge."""

    mean: np.ndarray
    scale: np.ndarray
    models: list[Any]
    cv_r2: float
    seeds: tuple[int, ...]
    config: tuple[tuple[int, ...], float] = ((8,), 1.0)
    inner_scores: dict[str, float] = field(default_factory=dict)

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.scale
        return np.mean([m.predict(Z) for m in self.models], axis=0)


# Grille de taille × régularisation. Elle contient la configuration d'origine, (16, 16) à α = 0,01,
# pour que la sélection PUISSE la reprendre. Sur Woillard (164 profils, 10 covariables), elle
# sur-ajustait jusqu'à R² −1,17 hors pli quand la sélection n'existait pas (12/10, protocole §9).
DEFAULT_GRID: tuple[tuple[tuple[int, ...], float], ...] = (
    ((4,), 1.0), ((4,), 10.0), ((8,), 1.0), ((8,), 10.0), ((8,), 100.0), ((16, 16), 0.01), ((16, 16), 1.0),
)


def _mlp(seed: int, hidden: tuple[int, ...], alpha: float):
    from sklearn.neural_network import MLPRegressor

    return MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, activation="tanh", solver="lbfgs",
                        max_iter=2000, random_state=seed)


def _splits(n_folds: int, Z: np.ndarray, y: np.ndarray, groups: np.ndarray | None, seed: int = 0):
    from sklearn.model_selection import GroupKFold, KFold

    if groups is not None:
        return list(GroupKFold(n_splits=n_folds).split(Z, y, groups))
    return list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(Z))


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - pred) ** 2)) / ss_tot if ss_tot > 0 else float("nan")


def _select(Z: np.ndarray, y: np.ndarray, groups: np.ndarray | None, grid, n_inner: int) -> tuple[Any, dict[str, float]]:
    """Choisit (taille, α) par validation croisée INTERNE, une graine, sur les seules données passées."""
    scores = {}
    for hidden, alpha in grid:
        pred = np.empty_like(y)
        for tr, te in _splits(n_inner, Z, y, groups, seed=1):
            pred[te] = _mlp(0, hidden, alpha).fit(Z[tr], y[tr]).predict(Z[te])
        scores[f"{hidden}|{alpha}"] = _r2(y, pred)
    best = max(grid, key=lambda c: scores[f"{c[0]}|{c[1]}"])
    return best, scores


def fit_nn_surface(X: np.ndarray, y: np.ndarray, *, seeds: Sequence[int] = (0, 1, 2, 3, 4),
                   grid=DEFAULT_GRID, n_folds: int = 5, n_inner: int = 3,
                   groups: np.ndarray | None = None) -> NNSurface:
    """Ajuste l'ensemble, et mesure son R² hors pli par validation croisée imbriquée.

    Le R² hors pli est le garde contre le témoin sans effet : un réseau qui ne prédit pas η mieux
    que la moyenne hors échantillon n'a pas de surface à distiller.

    `groups` : plis GROUPÉS, extérieurs et intérieurs, pour qu'un patient ne tombe jamais des deux
    côtés d'un pli. Woillard est clé par profil, 186 profils pour 73 patients : sans groupes, le R²
    hors pli serait optimiste (B, 11/10)."""
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    Z = (X - mean) / scale
    grid = tuple(grid)
    pred = np.empty_like(y)
    for tr, te in _splits(n_folds, Z, y, groups):
        g_tr = groups[tr] if groups is not None else None
        (hidden, alpha), _ = _select(Z[tr], y[tr], g_tr, grid, n_inner) if len(grid) > 1 else (grid[0], {})
        fold = [_mlp(s, hidden, alpha).fit(Z[tr], y[tr]) for s in seeds]
        pred[te] = np.mean([m.predict(Z[te]) for m in fold], axis=0)
    cv_r2 = _r2(y, pred)
    if len(grid) > 1:
        config, inner = _select(Z, y, groups, grid, n_inner)
    else:
        config, inner = grid[0], {}
    models = [_mlp(s, config[0], config[1]).fit(Z, y) for s in seeds]
    return NNSurface(mean=mean, scale=scale, models=models, cv_r2=cv_r2, seeds=tuple(seeds),
                     config=config, inner_scores=inner)


def linear_baseline_cv_r2(X: np.ndarray, y: np.ndarray, *, groups: np.ndarray | None = None,
                          n_folds: int = 5) -> float:
    """R² hors pli d'une régression ridge sur les covariables ET leurs logarithmes (pour les colonnes
    strictement positives), avec les mêmes plis que le réseau.

    C'est le REPÈRE du réseau. Sur Woillard, une régression linéaire à deux covariables faisait
    +0,28 là où le réseau corrigé faisait +0,13 (B, 12/10) : un réseau sous ce repère n'ajoute rien,
    et la sortie doit le dire au lieu de le laisser calculer par un relecteur."""
    from sklearn.linear_model import RidgeCV

    cols = [X]
    pos = np.all(X > 0, axis=0)
    if pos.any():
        cols.append(np.log(X[:, pos]))
    F = np.hstack(cols)
    pred = np.empty_like(y)
    for tr, te in _splits(n_folds, F, y, groups):
        mu, sd = F[tr].mean(axis=0), F[tr].std(axis=0)
        sd[sd == 0] = 1.0
        m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit((F[tr] - mu) / sd, y[tr])
        pred[te] = m.predict((F[te] - mu) / sd)
    return _r2(y, pred)


SURFACES = ("reseau", "ridge", "modes")


def ridge_surface(X: np.ndarray, y: np.ndarray):
    """La ridge du repère (covariables ET logarithmes des colonnes strictement positives, pénalité par
    validation croisée), ajustée sur TOUS les sujets, comme surface de remplacement du réseau dans
    l'ablation. Rend une fonction de prédiction. Une copie bruitée passée sous le minimum observé d'une
    colonne positive est ramenée à ce minimum avant le logarithme : la surface reste dans le support."""
    from sklearn.linear_model import RidgeCV

    pos = np.all(X > 0, axis=0)
    lo = X[:, pos].min(axis=0) if pos.any() else None

    def feats(A: np.ndarray) -> np.ndarray:
        return np.hstack([A, np.log(np.maximum(A[:, pos], lo))]) if pos.any() else A

    F = feats(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit((F - mu) / sd, y)
    return lambda A: m.predict((feats(A) - mu) / sd)


def densify(X: np.ndarray, *, n_copies: int = 10, jitter: float = 0.05, seed: int = 0) -> np.ndarray:
    """Points observés + copies bruitées DANS le support (bruit = `jitter` × écart-type par colonne).

    Une grille indépendante par covariable romprait les corrélations (poids et taille) et ferait
    extrapoler le réseau dans des régions vides : on reste autour des sujets réels. Une colonne à
    deux valeurs (sexe, génotype) n'est pas bruitée."""
    rng = np.random.default_rng(seed)
    sd = X.std(axis=0)
    binary = np.array([len(np.unique(X[:, j])) <= 2 for j in range(X.shape[1])])
    copies = [X]
    for _ in range(n_copies):
        noise = rng.normal(0.0, 1.0, X.shape) * (jitter * sd)
        noise[:, binary] = 0.0
        copies.append(X + noise)
    return np.vstack(copies)


# ── expressions ─────────────────────────────────────────────────────────────────────────────────


def _symbols(names: Sequence[str]):
    import sympy

    return {n: sympy.Symbol(n) for n in names}


def _parse(expr: str, names: Sequence[str]):
    import sympy

    syms = _symbols(names)
    local = dict(syms)
    local.update({"square": lambda a: a ** 2, "cube": lambda a: a ** 3})
    e = sympy.sympify(expr.replace("^", "**"), locals=local)
    unknown = {str(s) for s in e.free_symbols} - set(names)
    if unknown:
        raise ValueError(f"symboles inconnus dans l'expression : {sorted(unknown)}")
    return e


def count_constants(expr: str, names: Sequence[str]) -> int:
    """Nombre de constantes AJUSTÉES (flottants) dans l'expression : elles comptent dans le k du BIC.

    Compté sans retirer l'éventuel décalage ou facteur d'échelle de tête, que θ et β absorbent :
    c'est conservateur, et cela pénalise la découverte plutôt que de la favoriser."""
    import sympy

    e = _parse(expr, names)
    return sum(1 for a in e.atoms(sympy.Float))


def evaluate_expression(expr: str, df: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    """Évalue z sur une table (sujets d'apprentissage OU d'un autre jeu, pour le transfert)."""
    import sympy

    e = _parse(expr, names)
    f = sympy.lambdify([sympy.Symbol(n) for n in names], e, modules="numpy")
    cols = [pd.to_numeric(df[n], errors="coerce").to_numpy(dtype=float) for n in names]
    with np.errstate(all="ignore"):
        z = np.asarray(f(*cols), dtype=float)
    if z.ndim == 0:
        z = np.full(len(df), float(z))
    return z


# ── distillation ────────────────────────────────────────────────────────────────────────────────


def run_pysr(X: np.ndarray, y: np.ndarray, names: Sequence[str], *, niterations: int = 200,
             maxsize: int = 20, seed: int = 0) -> pd.DataFrame:
    """PySR, déterministe (série, graine fixée), opérateurs déclarés : `max` permet un seuil, `exp`/`log` les
    formes de covariables usuelles. Rend tout le front de Pareto ; le tri est fait ailleurs."""
    import inspect

    from pysr import PySRRegressor

    # Le déterminisme ne s'écrit pas pareil selon la version : PySR ≥ 1 a `parallelism="serial"`,
    # PySR 0.19 a `procs=0, multithreading=False`. On lit la signature au lieu de supposer.
    accepted = inspect.signature(PySRRegressor.__init__).parameters
    serial = {"parallelism": "serial"} if "parallelism" in accepted else {"procs": 0, "multithreading": False}
    model = PySRRegressor(
        niterations=int(niterations), maxsize=int(maxsize),
        binary_operators=["+", "-", "*", "/", "max"],
        unary_operators=["exp", "log", "sqrt", "square"],
        model_selection="best", random_state=int(seed), deterministic=True,
        progress=False, verbosity=0, **serial,
    )
    model.fit(X, y, variable_names=list(names))
    eqs = model.equations_
    return pd.DataFrame({"complexity": eqs["complexity"].astype(int), "loss": eqs["loss"].astype(float),
                         "equation": [str(s) for s in eqs["sympy_format"]]})


def run_poly(X: np.ndarray, y: np.ndarray, names: Sequence[str], **_: Any) -> pd.DataFrame:
    """Substitut DE TEST, sans Julia : un front linéaire en covariables centrées. Il n'est pas une
    découverte — sa sortie porte `engine = poly_test_only` et ne doit servir qu'aux tests."""
    from sklearn.linear_model import LinearRegression

    rows = []
    order = np.argsort([-abs(np.corrcoef(X[:, j], y)[0, 1]) if X[:, j].std() > 0 else 0.0
                        for j in range(X.shape[1])])
    for k in range(1, X.shape[1] + 1):
        idx = list(order[:k])
        reg = LinearRegression().fit(X[:, idx], y)
        terms = " + ".join(f"({float(c)!r})*{names[j]}" for c, j in zip(reg.coef_, idx))
        loss = float(np.mean((reg.predict(X[:, idx]) - y) ** 2))
        rows.append({"complexity": 2 * k + 1, "loss": loss, "equation": f"{float(reg.intercept_)!r} + {terms}"})
    return pd.DataFrame(rows)


# ── chaîne complète ─────────────────────────────────────────────────────────────────────────────


def discover(table: EBETable, param: str, *, covariates: Sequence[str] | None = None,
             engine: str = "pysr", nn_seeds: Sequence[int] = (0, 1, 2, 3, 4), nn_grid=DEFAULT_GRID,
             min_cv_r2: float = 0.0,
             max_complexity: int = 15, n_copies: int = 10, pysr_niterations: int = 200,
             pysr_maxsize: int = 20, seed: int = 0, mode_policy: str = "gradient",
             grad_threshold: float | None = None, min_subjects: int = 30,
             max_shrinkage_pct: float = 30.0, surface: str = "reseau") -> dict[str, Any]:
    """Propose des expressions z pour `eta_<param>`. Ne retient rien : rend des candidats.

    Arrêt explicite, et non silencieux, si le réseau ne bat pas la moyenne hors pli
    (`cv_r2 <= min_cv_r2`) : c'est le comportement attendu sur le témoin sans effet (F1c).

    `surface` (ablation, relecture externe du 10/11) choisit ce que PySR distille, la porte restant
    celle du réseau : `reseau` (défaut, inchangé au bit) ses prédictions sur les copies densifiées ;
    `ridge` celles de `ridge_surface` sur les mêmes copies ; `modes` les modes conditionnels bruts des
    sujets, sans copie. Hors défaut, la sortie porte `surface`."""
    if surface not in SURFACES:
        raise ValueError(f"surface {surface!r} inconnue : {SURFACES}")
    covs = list(covariates) if covariates is not None else list(table.covariate_columns)
    X, y, keep, mode_info = _complete_rows(table, param, covs, mode_policy, grad_threshold)
    target = table.target_column(param)
    out: dict[str, Any] = {
        "clinical_use": False, "research_poc_only": True, "origin": ORIGIN, "param": param,
        "target_column": target, "covariates": covs, "n_subjects": int(len(y)),
        "n_rows_not_used": int((~keep).sum()), "modes": mode_info,
        "newton_cap_of_export": table.meta.get("newton_cap"),
        "engine": engine if engine != "poly" else "poly_test_only", "data_digest": _data_digest(X, y),
        "settings": {"nn_seeds": list(nn_seeds), "nn_grid": [[list(h), a] for h, a in nn_grid],
                     "min_cv_r2": min_cv_r2, "max_complexity": max_complexity,
                     "max_shrinkage_pct": max_shrinkage_pct, "min_subjects": min_subjects,
                     "n_copies": n_copies, "pysr_niterations": pysr_niterations, "pysr_maxsize": pysr_maxsize,
                     "seed": seed},
        "base_model": {k: table.meta.get(k) for k in ("model", "stage", "engine_commit") if k in table.meta},
    }
    # Une covariable déjà dans le modèle de base sur ce paramètre a son effet ABSORBÉ par son β :
    # l'η n'en porte plus la trace. Ce n'est pas une erreur, c'est le contrôle négatif réel (B, 11/10).
    bare = target.split("_", 1)[1]
    out["covariates_already_on_target"] = [c.get("covariate") for c in table.meta.get("covariates_in_base_model", [])
                                           if isinstance(c, dict) and c.get("parameter") == bare]
    shr = _shrinkage_of(table, target)
    out["shrinkage_pct"] = shr
    if shr is not None and shr > max_shrinkage_pct:
        # Un η rétréci porte une forme atténuée d'autant : les constantes internes de z seraient
        # biaisées vers zéro avant même d'être cherchées (warfarin : KA 51,7 %, B, 11/10).
        out["stopped"] = f"rétrécissement de {target} = {shr:.1f} % > {max_shrinkage_pct} % : forme atténuée, pas de découverte"
        out["nn_cv_r2"] = None
        out["candidates"] = []
        return out
    if len(y) < min_subjects:
        out["stopped"] = f"{len(y)} sujets utilisables (< {min_subjects}) : pas de surface à apprendre"
        out["nn_cv_r2"] = None
        out["candidates"] = []
        return out
    group = table.meta.get("group_column")
    groups = None
    if group:
        if group not in table.df.columns:
            raise ValueError(f"group_column {group!r} déclaré dans le JSON mais absent du CSV")
        g = table.df.loc[keep, group]
        # Une clé de groupe vide n'est pas « pas de groupe » : c'est une jointure ratée. Retomber sur
        # des plis non groupés rendrait le R² hors pli optimiste, en silence (export Woillard du
        # 11/10 : ORIG_ID vide sur les 186 lignes).
        if g.isna().any():
            raise ValueError(f"group_column {group!r} a {int(g.isna().sum())} valeur(s) manquante(s) sur {len(g)} : refus")
        if g.nunique() < 5:
            raise ValueError(f"group_column {group!r} n'a que {g.nunique()} groupe(s) : trop peu pour 5 plis groupés")
        groups = g.to_numpy()
    out["cv_groups"] = group if groups is not None else None
    nn = fit_nn_surface(X, y, seeds=nn_seeds, grid=nn_grid, groups=groups)
    out["nn_cv_r2"] = nn.cv_r2
    out["linear_baseline_cv_r2"] = linear_baseline_cv_r2(X, y, groups=groups)
    out["nn_beats_linear_baseline"] = bool(np.isfinite(nn.cv_r2) and nn.cv_r2 > out["linear_baseline_cv_r2"])
    out["nn_config"] = {"hidden": list(nn.config[0]), "alpha": nn.config[1],
                        "selection": "validation croisée interne", "inner_r2": nn.inner_scores}
    if not np.isfinite(nn.cv_r2) or nn.cv_r2 <= min_cv_r2:
        out["stopped"] = f"le réseau ne prédit pas {target} hors pli mieux que la moyenne (R² = {nn.cv_r2:.4f})"
        out["candidates"] = []
        return out
    if surface == "modes":
        Xa, ya = X, y
    else:
        Xa = densify(X, n_copies=n_copies, seed=seed)
        ya = nn.predict(Xa) if surface == "reseau" else ridge_surface(X, y)(Xa)
    if surface != "reseau":
        out["surface"] = surface
    run = run_pysr if engine == "pysr" else run_poly
    front = run(Xa, ya, covs, niterations=pysr_niterations, maxsize=pysr_maxsize, seed=seed)
    sub = table.df.loc[keep, covs]
    cands = []
    for _, r in front.sort_values("complexity").iterrows():
        if int(r["complexity"]) > max_complexity:
            continue
        expr = str(r["equation"])
        try:
            z = evaluate_expression(expr, sub, covs)
        except Exception as exc:  # une expression non évaluable n'est pas une candidate
            cands.append({"equation": expr, "complexity": int(r["complexity"]), "rejected": f"évaluation : {exc}"})
            continue
        # Une expression CONSTANTE n'a pas de covariable. En flottant, l'écart-type d'un tableau
        # constant n'est pas exactement 0 (7e-18 mesuré), et la standardisation fabriquait des z de ±1
        # sans aucun sens (F1, 12/10). Tolérance relative, et refus explicite.
        if not np.all(np.isfinite(z)) or np.std(z) <= 1e-9 * max(1.0, float(np.abs(np.mean(z)))):
            cands.append({"equation": expr, "complexity": int(r["complexity"]),
                          "rejected": "z non fini ou constant sur les sujets"})
            continue
        mu, sd = float(np.mean(z)), float(np.std(z))
        cands.append({
            "equation": expr, "complexity": int(r["complexity"]), "pysr_loss": float(r["loss"]),
            "k_constants": count_constants(expr, covs),
            "standardization": {"mean": mu, "sd": sd, "frozen_for_transfer": True},
            "r_with_eta": float(np.corrcoef(z, y)[0, 1]),
        })
    out["candidates"] = cands
    return out


def write_candidates(result: dict[str, Any], table: EBETable, out_dir: str | Path) -> tuple[Path, Path]:
    """Écrit le front complet, puis UN dossier par candidate au format que lit la réinsertion de B
    (`scripts/pillar_b/reinsert_discovered.jl`) :

    - `NNPYSR_CANDIDATES_<P>.json` : toutes les candidates, rejetées comprises, avec leurs raisons ;
    - `NNPYSR_ZALL_<P>.csv` : identifiants + une colonne `z_<i>` standardisée par candidate retenue ;
    - `cand_<i>/NNPYSR_Z_<P>.csv` (identifiants + `z_i`) et `cand_<i>/NNPYSR_<P>.json`
      (`expression`, `k_constants`, `link`). B les lit sous ces noms exacts, un dossier par appel."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    param = result["param"]
    keys = [c for c in ID_COLUMNS if c in table.df.columns]
    zall = table.df[keys].copy()
    for i, c in enumerate(result["candidates"]):
        if "rejected" in c:
            continue
        z = evaluate_expression(c["equation"], table.df, result["covariates"])
        st = c["standardization"]
        zstd = (z - st["mean"]) / st["sd"]
        zall[f"z_{i}"] = zstd
        c["z_column"] = f"z_{i}"
        d = out / f"cand_{i}"
        d.mkdir(exist_ok=True)
        # Un sujet dont une covariable de l'expression manque n'a PAS de z. On ne l'écrit pas vide, ce
        # qui laisserait le consommateur l'imputer à 0, soit l'effet moyen après centrage : une
        # imputation déguisée qui atténue l'effet (B, 12/10, CYP manquant chez 2 profils Woillard). On
        # l'omet, et on le NOMME, pour que la réinsertion exclue ces sujets des deux ajustements.
        finite = np.isfinite(zstd)
        zi = table.df.loc[finite, keys].copy()
        zi["z_i"] = zstd[finite]
        zi.to_csv(d / f"NNPYSR_Z_{param}.csv", index=False)
        no_z = table.df.loc[~finite, keys[0]].tolist()
        c["subjects_without_z"] = no_z
        (d / f"NNPYSR_{param}.json").write_text(json.dumps({
            "clinical_use": False, "research_poc_only": True, "origin": ORIGIN, "param": param,
            "candidate_index": i, "expression": c["equation"], "k_constants": c["k_constants"],
            "link": "exp_linear", "complexity": c["complexity"], "standardization": st,
            "subjects_without_z": no_z, "n_subjects_without_z": len(no_z),
            "covariates": result["covariates"], "data_digest": result["data_digest"],
            "engine": result["engine"],
        }, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
        c["reinsertion_dir"] = str(d)
    jp = out / f"NNPYSR_CANDIDATES_{param}.json"
    cp = out / f"NNPYSR_ZALL_{param}.csv"
    jp.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    zall.to_csv(cp, index=False)
    return jp, cp


def transfer_candidates(candidates_json: str | Path, table: EBETable, out_dir: str | Path) -> list[Path]:
    """Test de transfert : les candidates d'un jeu, constantes ET standardisation FIGÉES, évaluées sur
    les covariables d'un AUTRE jeu (réplicat r → r + 1, ou apprentissage → validation).

    Rien n'est réappris : ni le réseau, ni PySR, ni la moyenne et l'écart-type de z. Les dossiers
    `transfer_<i>/` ont le format de la réinsertion de B, et leur JSON dit d'où vient l'expression."""
    src = json.loads(Path(candidates_json).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    param = src["param"]
    covs = src["covariates"]
    missing = [c for c in covs if c not in table.df.columns]
    if missing:
        raise ValueError(f"covariables de l'expression absentes du jeu cible : {missing}")
    keys = [c for c in ID_COLUMNS if c in table.df.columns]
    written = []
    for i, c in enumerate(src["candidates"]):
        if "rejected" in c:
            continue
        z = evaluate_expression(c["equation"], table.df, covs)
        if not np.all(np.isfinite(z)):
            raise ValueError(f"candidate {i} : z non fini sur le jeu cible, refus du transfert")
        st = c["standardization"]
        d = out / f"transfer_{i}"
        d.mkdir(exist_ok=True)
        zi = table.df[keys].copy()
        zi["z_i"] = (z - st["mean"]) / st["sd"]
        zi.to_csv(d / f"NNPYSR_Z_{param}.csv", index=False)
        (d / f"NNPYSR_{param}.json").write_text(json.dumps({
            "clinical_use": False, "research_poc_only": True, "origin": ORIGIN, "param": param,
            "transfer": True, "transferred_from": str(candidates_json), "source_data_digest": src["data_digest"],
            "candidate_index": i, "expression": c["equation"], "k_constants": c["k_constants"],
            "link": "exp_linear", "standardization_frozen_from_source": st, "covariates": covs,
        }, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
        written.append(d)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ebe-csv", required=True)
    ap.add_argument("--ebe-json")
    ap.add_argument("--param", required=True, help="CL (lit eta_CL) ou kappa_CL (grain occasion)")
    ap.add_argument("--covariates", help="liste séparée par des virgules ; défaut : celles du JSON")
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", choices=["pysr", "poly"], default="pysr")
    ap.add_argument("--niterations", type=int, default=200)
    ap.add_argument("--maxsize", type=int, default=20)
    ap.add_argument("--max-complexity", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode-policy", choices=["gradient", "exclude_flag", "include"], default="gradient")
    ap.add_argument("--grad-threshold", type=float)
    a = ap.parse_args(argv)
    table = load_ebe(a.ebe_csv, a.ebe_json)
    covs = a.covariates.split(",") if a.covariates else None
    res = discover(table, a.param, covariates=covs, engine=a.engine, pysr_niterations=a.niterations,
                   pysr_maxsize=a.maxsize, max_complexity=a.max_complexity, seed=a.seed,
                   mode_policy=a.mode_policy, grad_threshold=a.grad_threshold)
    jp, cp = write_candidates(res, table, a.out)
    print(json.dumps({"json": str(jp), "csv": str(cp), "nn_cv_r2": res["nn_cv_r2"],
                      "n_candidates": sum(1 for c in res["candidates"] if "rejected" not in c),
                      "stopped": res.get("stopped")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
