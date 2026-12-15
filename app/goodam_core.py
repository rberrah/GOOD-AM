"""GOOD AM core: paths, presets, data checks, dataset preparation, launching and reading runs.

This module never imports the engine. The engine is Julia code under ``engine/`` and is always
called as a separate process (see ``goodam_runner.py``). Research use only: clinical_use=false.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "engine"
JULIA_PROJECT = ENGINE / "pillars" / "pillar_B_appjp" / "julia"
RUN_ALL = JULIA_PROJECT / "scripts" / "stages" / "run_all.jl"
MODELS_MANIFEST = REPO / "models" / "MODELS.json"
ENGINE_SOURCE = ENGINE / "ENGINE_SOURCE.json"
DEMO_CSV = REPO / "demo" / "demo_sim_1cmt_oral.csv"
#: A finished run on the demo, shipped so that a first-time user can see the Results page at once.
EXAMPLE_RUN = REPO / "demo" / "example_run"
EXAMPLE_LABEL = "example_run (precomputed demo result)"
EXAMPLES_DIR = REPO / "demo" / "examples"          # more precomputed runs, one folder each
DEMO_MODE = os.environ.get("GOODAM_DEMO") == "1"   # read-only: precomputed runs, no data import, no run
ENV_FILE = REPO / "goodam.env"          # written by install.sh
RUNNER = Path(__file__).resolve().parent / "goodam_runner.py"

DISCLAIMER = ("Research use only - clinical_use=false. GOOD AM is a research prototype. Its "
              "models must not be used to choose doses or to make any clinical decision.")

# ── Stages, in plain language ───────────────────────────────────────────────────────────────
STAGES = [
    ("M0", "Base model", "Fits a simple one-compartment model to check the data and get starting values."),
    ("M1", "Propose structures", "A pre-trained classifier reads the shape of the curves and ranks the candidate structures."),
    ("M2", "Choose the structure", "Fits candidates in that order (up to the candidate budget); BIC arbitrates between fitted candidates."),
    ("M3", "Covariates", "Stepwise search (forward then backward) for covariate effects on the parameters."),
    ("M4", "Between-subject variability", "Decides which parameters keep a random effect (IIV)."),
    ("M5", "Residual error", "Chooses additive, proportional or combined residual error."),
    ("M6", "Covariate shapes", "Tests other shapes (for example power instead of linear) for retained covariates."),
    ("M7", "Re-check and loop", "Re-checks the structure with the final model and replays decisions that became outdated."),
    ("M8", "Residual diagnostic", "Looks for systematic structure left in the residuals (diagnostic only)."),
    ("M9", "Verification", "Checks diagnostics, parameter uncertainty and a visual predictive check."),
    ("M10", "Export", "Writes the final model manifest (PIPE_V2_B_MODEL_MANIFEST.json)."),
]
STAGE_IDS = [s[0] for s in STAGES]

# ── Run presets ─────────────────────────────────────────────────────────────────────────────
#: "article" reproduces the settings of the frozen article campaign (run_all.jl defaults for the
#: SAEM iterations, 5 candidates, 2 loops, 900 s per candidate, and the engine's fixed 4-hour retry
#: of a candidate cut by the clock). "quick" bounds the run time instead: shorter SAEM, 300 s per
#: candidate, NO retry of a cut candidate (PKDT_B_REPRISE_BUDGET_S=0) and a 30-min cap on the two
#: combinatorial stages (M3, M6). A candidate cut by the clock in "quick" is reported as not
#: evaluated: the result can differ from what the article settings would give.
PRESETS = {
    "quick": dict(n_burnin=30, n_conv=50, budget=5, max_loops=2, fit_budget_s=300,
                  retry_budget_s=0, stage_budget_s=1800),
    "article": dict(n_burnin=60, n_conv=100, budget=5, max_loops=2, fit_budget_s=900,
                    retry_budget_s=None, stage_budget_s=None),
}
PRESET_LABELS = {
    "quick": "Quick (about 1.5 h on the 40-subject demo, measured; may exclude saturable or transit structures)",
    "article": "Article settings (hours: median 3.0 h, up to 10.7 h on the article's datasets)",
}
#: What the Quick preset gives up, shown on screen 2. Each sentence is a setting above or a measurement.
QUICK_TRADEOFFS = [
    "Each candidate structure gets about 300 s (measured overruns up to 591 s) and is NOT retried. A candidate "
    "cut by the clock is reported as 'not evaluated' and left out of the comparison. The article settings give "
    "900 s and then one retry of up to 4 h.",
    "The slow candidates are the ones that get cut: saturable (Michaelis-Menten) elimination and transit "
    "absorption, especially at steady state. On the demo, 4 of the 8 structures tried were cut.",
    "The covariate search (M3) and the covariate-shape stage (M6) are capped at 30 min each.",
    "Shorter SAEM chains: 30 burn-in and 50 convergence iterations instead of 60 and 100.",
    "So the Quick result can differ from the article-settings result on the same data. The settings used are "
    "recorded in the run folder and in the downloadable summary.",
]
#: Measured wall times quoted on screen 2 (sources: README, "How long a run takes").
MEASURED_TIMES = {
    "quick_demo": "1 h 26 min (smoke test of 14/12/2026, one 4-CPU node: M2 30 min, M7 53 min)",
    "article_campaign": "median 3.0 h, from 6 min to 10.7 h over the article's 16 discovery datasets",
}

#: Concentration units the engine converts to mg/L itself (dv_scale_depuis_unite in base_utils.jl).
#: Molar units are refused by the engine (it has no molar mass).
DV_UNITS = ["mg/L", "µg/mL", "ng/mL", "µg/L", "mg/dL", "g/L", "mg/mL", "ng/L", "pg/mL"]
ROUTES = {"oral": "oral (or any extravascular route)", "iv_bolus": "intravenous bolus",
          "iv_perfusion": "intravenous infusion (needs RATE or a duration)", "": "let the engine infer it"}

# ── Column roles ────────────────────────────────────────────────────────────────────────────
ROLES = {
    "ID": ("Subject identifier", True),
    "TIME": ("Time since the first record, in hours", True),
    "DV": ("Measured concentration (dependent variable)", True),
    "AMT": ("Dose amount, in mg, on dose rows", True),
    "EVID": ("Event type: 0 = observation, 1 = dose", False),
    "MDV": ("Missing DV flag: 1 = row has no concentration", False),
    "CMT": ("Compartment number", False),
    "SS": ("Steady-state flag (1 = dose given at steady state)", False),
    "II": ("Dosing interval, in hours (with SS or ADDL)", False),
    "RATE": ("Infusion rate (dose units per hour)", False),
    "ADDL": ("Number of additional identical doses", False),
}
_ALIASES = {"ID": ["ID", "SUBJ", "SUBJECT", "PATIENT"], "TIME": ["TIME", "TAD_ABS", "T"],
            "DV": ["DV", "CONC", "CP", "Y"], "AMT": ["AMT", "DOSE"], "EVID": ["EVID"],
            "MDV": ["MDV"], "CMT": ["CMT", "COMP", "ADM"], "SS": ["SS"], "II": ["II", "TAU"],
            "RATE": ["RATE"], "ADDL": ["ADDL"]}
IGNORED_BY_ENGINE = {"BLQ", "BQL", "CENS", "LLOQ", "LOQ", "ULOQ", "LIMIT", "DVID", "OCC", "OCCASION",
                     "OCCID", "VISIT"}


def demo_covariates() -> list:
    """The covariates the demo run uses, with their meaning. The interface's "Try the demo" button
    and scripts/smoke_test.py both take them from here, so the measured run is the one a user gets.
    ST and NOISE are left out on purpose (NOISE is a pure-noise negative control)."""
    return [CovariateSpec("WT", "continuous", "kg", "body weight"),
            CovariateSpec("CYP", "categorical", "", "CYP genotype carrier (simulated)", "0"),
            CovariateSpec("HT", "continuous", "%", "hematocrit (not height)"),
            CovariateSpec("AGE", "continuous", "years", "age"),
            CovariateSpec("SEX", "categorical", "", "sex (simulated)", "0")]


def guess_roles(columns) -> dict:
    up = {c.upper(): c for c in columns}
    return {r: next((up[a] for a in al if a in up), "") for r, al in _ALIASES.items()}


# ── Environment ─────────────────────────────────────────────────────────────────────────────
def read_env_file() -> dict:
    out = {}
    try:
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"')
    except OSError:
        pass
    return out


def julia_executable() -> str:
    env = read_env_file()
    for cand in (os.environ.get("GOODAM_JULIA"), env.get("GOODAM_JULIA"), shutil.which("julia")):
        if cand and Path(cand).exists():
            return str(cand)
    return ""


def julia_depot() -> str:
    return os.environ.get("JULIA_DEPOT_PATH") or read_env_file().get("JULIA_DEPOT_PATH", "")


def python_for_bridges() -> str:
    """The Python the engine uses for its four model bridges: the one running GOOD AM."""
    return os.environ.get("GOODAM_PYTHON") or sys.executable


def runs_dir() -> Path:
    d = Path(os.environ.get("GOODAM_RUNS_DIR", REPO / "runs"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def launch_prefix() -> list:
    """Optional prefix for the run, e.g. ``srun --partition=cpu --cpus-per-task=4 --time=6:00:00``
    on a SLURM cluster where heavy work must not run on the login node."""
    p = os.environ.get("GOODAM_LAUNCH_PREFIX") or read_env_file().get("GOODAM_LAUNCH_PREFIX", "")
    return shlex.split(p) if p else []


# ── Model files ─────────────────────────────────────────────────────────────────────────────
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_models() -> list:
    """One row per required model file: path, present, hash ok. A missing or altered model file
    makes the engine fall back SILENTLY to a different method, so the interface refuses to run."""
    rows = []
    manifest = json.loads(MODELS_MANIFEST.read_text())
    for m in manifest["required"]:
        p = ENGINE / m["path"]
        present = p.is_file()
        digest = sha256_of(p) if present else ""
        rows.append(dict(name=m["name"], stage=m["stage"], path=str(p), present=present,
                         sha256_ok=(digest == m["sha256"]), expected=m["sha256"], found=digest))
    return rows


def preflight() -> list:
    """Human-readable blocking problems before a run can start (empty list = ready)."""
    problems = []
    jl = julia_executable()
    if not jl:
        problems.append("Julia was not found. Run ./install.sh, or set GOODAM_JULIA to a Julia 1.10 binary.")
    if not RUN_ALL.is_file():
        problems.append(f"The engine is incomplete: {RUN_ALL} is missing.")
    for r in check_models():
        if not r["present"]:
            problems.append(f"Model file missing ({r['name']}, used by {r['stage']}): {r['path']}. "
                            "Run scripts/install_models.sh: it installs the files shipped in models/ "
                            "and checks their SHA-256 (README, section 'Model files').")
        elif not r["sha256_ok"]:
            problems.append(f"Model file {r['name']} does not match its published SHA-256 "
                            f"(expected {r['expected'][:12]}..., found {r['found'][:12]}...). "
                            "Run scripts/install_models.sh to reinstall it from models/.")
    try:
        import joblib  # noqa: F401
        import xgboost  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment problem
        problems.append(f"The Python used for the model bridges cannot import xgboost/joblib: {exc}")
    return problems


# ── Data checks ─────────────────────────────────────────────────────────────────────────────
@dataclass
class CovariateSpec:
    column: str
    kind: str = "continuous"          # continuous | categorical
    unit: str = ""
    meaning: str = ""
    reference: str = ""              # categorical: the level coded 0


@dataclass
class Check:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace({".": None, "": None}), errors="coerce")


def level_str(x) -> str:
    """A categorical level as text: 1.0 and 1 are the same level ("1")."""
    try:
        f = float(x)
        if f.is_integer():
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return str(x).strip()


def _rows(mask: pd.Series, limit: int = 5) -> str:
    idx = list(mask[mask].index[:limit] + 2)       # +2: header line, 1-based
    more = int(mask.sum()) - len(idx)
    return ", ".join(map(str, idx)) + (f" and {more} more" if more > 0 else "")


def validate(df: pd.DataFrame, roles: dict, covs: list) -> Check:
    """Check a dataset against the mapping, with messages a newcomer can act on."""
    c = Check()
    used = [v for v in roles.values() if v]
    for r, (label, required) in ROLES.items():
        if required and not roles.get(r):
            c.errors.append(f"No column is mapped to {r} ({label}). This column is required.")
    dup = {v for v in used if used.count(v) > 1}
    if dup:
        c.errors.append(f"The same column is mapped to several roles: {', '.join(sorted(dup))}.")
    if c.errors:
        return c
    n = len(df)
    col = {r: _num(df[roles[r]]) for r in ROLES if roles.get(r) and r != "ID"}
    for r, s in col.items():
        raw = df[roles[r]]
        bad = s.isna() & raw.notna() & ~raw.astype(str).str.strip().isin([".", ""])
        if bad.any():
            c.errors.append(f"Column {roles[r]} ({r}) has non-numeric values on rows {_rows(bad)} "
                            f"(file line numbers). Example: '{raw[bad].iloc[0]}'.")
    if c.errors:
        return c
    t, amt = col["TIME"], col["AMT"].fillna(0.0)
    evid = col["EVID"] if "EVID" in col else (amt > 0).astype(float)
    mdv = col["MDV"] if "MDV" in col else (evid != 0).astype(float)
    dv = col["DV"]
    if t.isna().any():
        c.errors.append(f"TIME is missing on rows {_rows(t.isna())}.")
    if (t < 0).any():
        c.errors.append(f"TIME is negative on rows {_rows(t < 0)}. Use time since the first record.")
    if (amt < 0).any():
        c.errors.append(f"AMT is negative on rows {_rows(amt < 0)}.")
    bad_evid = ~evid.isin([0, 1, 2, 3, 4])
    if bad_evid.any():
        c.errors.append(f"EVID must be 0, 1, 2, 3 or 4; rows {_rows(bad_evid)} have other values.")
    if evid.isin([2, 3, 4]).any():
        c.warnings.append("Some rows have EVID 2, 3 or 4 (other events / resets). The frozen engine "
                          "handles them only partly; have the results reviewed by an expert.")
    dose = evid.isin([1, 4]) & (amt > 0)
    obs = (evid == 0) & (mdv != 1)
    if (evid.isin([1, 4]) & (amt <= 0)).any():
        c.errors.append(f"Dose rows (EVID=1) without a positive AMT: rows {_rows(evid.isin([1, 4]) & (amt <= 0))}.")
    if (obs & dv.isna()).any():
        c.errors.append(f"Observation rows without a concentration (DV): rows {_rows(obs & dv.isna())}. "
                        "Set MDV=1 on rows that carry no measurement.")
    nonpos = obs & (dv <= 0)
    if nonpos.any():
        c.warnings.append(f"{int(nonpos.sum())} observation(s) have DV <= 0. The engine discards them "
                          "(values below the limit of quantification are not modelled in this version).")
    if "SS" in col:
        ss = col["SS"].fillna(0)
        if not ss.isin([0, 1, 2]).all():
            c.errors.append("SS must be 0, 1 or 2.")
        ii = col["II"].fillna(0) if "II" in col else pd.Series(0.0, index=df.index)
        if (dose & (ss > 0) & (ii <= 0)).any():
            c.errors.append(f"Steady-state doses (SS>0) need a positive II: rows {_rows(dose & (ss > 0) & (ii <= 0))}.")
    if "ADDL" in col:
        addl = col["ADDL"].fillna(0)
        ii = col["II"].fillna(0) if "II" in col else pd.Series(0.0, index=df.index)
        if (dose & (addl > 0) & (ii <= 0)).any():
            c.errors.append(f"ADDL needs a positive II: rows {_rows(dose & (addl > 0) & (ii <= 0))}.")
        if (dose & (addl > 0)).any():
            c.warnings.append("ADDL is used. GOOD AM writes the additional doses out as explicit dose rows "
                              "before the run, because one of the engine's two data readers ignores ADDL "
                              "(see README, Known issues).")
    if "RATE" in col and (col["RATE"].fillna(0) < 0).any():
        c.errors.append("RATE = -1 or -2 (rate or duration estimated by the model) is not supported here.")
    ids = df[roles["ID"]].astype(str)
    has_dose = dose.groupby(ids).any()
    has_obs = (obs & (dv > 0)).groupby(ids).any()
    no_dose = has_obs & ~has_dose.reindex(has_obs.index, fill_value=False)
    if no_dose.any():
        c.errors.append(f"{int(no_dose.sum())} subject(s) have concentrations but no dose record "
                        f"(e.g. ID {', '.join(list(no_dose[no_dose].index[:5]))}).")
    if not has_obs.any():
        c.errors.append("No subject has a positive concentration: nothing to fit.")
    n_drop = int((~has_obs).sum())
    if n_drop:
        c.warnings.append(f"{n_drop} subject(s) have no usable concentration and will be ignored.")
    if 0 < int(has_obs.sum()) < 10:
        c.warnings.append(f"Only {int(has_obs.sum())} subjects with data: population estimates will be uncertain.")
    # Dosing pattern: the frozen engine summarises each subject's dosing in places.
    dd = pd.DataFrame({"id": ids, "t": t, "amt": amt})[dose]
    irregular = False
    for _, g in dd.groupby("id"):
        if g["amt"].nunique() > 1:
            irregular = True
            break
        gaps = g["t"].sort_values().diff().dropna().round(6)
        if gaps.nunique() > 1:
            irregular = True
            break
    if irregular:
        c.warnings.append("Some subjects have changing dose amounts or irregular dosing intervals. Parts of "
                          "the frozen engine summarise a subject's dosing as one regimen (median dose and "
                          "interval); runs on such data can also be much slower. Have the results reviewed.")
    for name in df.columns:
        if name.upper() in IGNORED_BY_ENGINE and name not in used:
            c.warnings.append(f"Column {name} is not used by this version and will not be passed to the engine.")
    # Covariates
    first = df.groupby(ids, sort=False)
    for cv in covs:
        if cv.column in used:
            c.errors.append(f"Column {cv.column} is mapped to a PK role and cannot also be a covariate.")
            continue
        raw = df[cv.column]
        varies = first[cv.column].nunique(dropna=True) > 1
        if varies.any():
            c.warnings.append(f"Covariate {cv.column} changes within {int(varies.sum())} subject(s). Only the "
                              "first value of each subject is used (time-varying covariates are not supported).")
        base = first[cv.column].apply(lambda s: s.dropna().iloc[0] if s.notna().any() else None)
        miss = base.isna().mean()
        if miss > 0.05:
            c.errors.append(f"Covariate {cv.column} is missing for {miss:.0%} of subjects. The engine refuses "
                            "a covariate missing for more than 5 % of subjects: fill it in or untick it.")
        elif miss > 0:
            c.warnings.append(f"Covariate {cv.column} is missing for {miss:.0%} of subjects; the engine fills "
                              "them with the median (continuous) or the most frequent value (categorical).")
        levels = base.dropna().unique()
        if len(levels) < 2:
            c.warnings.append(f"Covariate {cv.column} takes a single value across subjects: it will be ignored.")
        if cv.kind == "continuous":
            if _num(raw).isna().sum() > raw.isna().sum():
                c.errors.append(f"Covariate {cv.column} is declared continuous but has non-numeric values. "
                                "Declare it categorical, or fix the column.")
        else:
            if len(levels) > 10:
                c.errors.append(f"Covariate {cv.column} is declared categorical but has {len(levels)} levels. "
                                "Is it really categorical?")
            if cv.reference and level_str(cv.reference) not in {level_str(x) for x in levels}:
                c.errors.append(f"Reference level '{cv.reference}' of {cv.column} does not occur in the data.")
    nsub = int(has_obs.sum())
    c.summary = dict(rows=n, subjects=nsub, observations=int((obs & (dv > 0)).sum()),
                     dose_records=int(dose.sum()), time_max_h=float(t.max()) if n else 0.0,
                     steady_state=bool("SS" in col and (col["SS"].fillna(0)[dose] > 0).any()),
                     infusion=bool("RATE" in col and (col["RATE"].fillna(0)[dose] > 0).any()))
    return c


# ── Dataset preparation ─────────────────────────────────────────────────────────────────────
def _safe(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(name)).strip("_").upper() or "COV"
    return s if not s[0].isdigit() else "C_" + s


def prepare(df: pd.DataFrame, roles: dict, covs: list) -> tuple:
    """Write the dataset the engine will read: standard NONMEM names, numeric codes, one baseline
    value per subject for each covariate, ADDL written out as explicit dose rows, and nothing else.
    Returns (prepared DataFrame, list of covariate columns actually passed, notes)."""
    notes = []
    out = pd.DataFrame({"ID": df[roles["ID"]].astype(str).str.strip()})
    for r in ROLES:
        if r != "ID" and roles.get(r):
            out[r] = _num(df[roles[r]])
    out["AMT"] = out["AMT"].fillna(0.0)
    if "EVID" not in out:
        out["EVID"] = (out["AMT"] > 0).astype(int)
        notes.append("EVID was absent: rows with AMT > 0 were marked as doses (EVID=1), others as observations.")
    out["EVID"] = out["EVID"].fillna(0).astype(int)
    if "MDV" not in out:
        out["MDV"] = (out["EVID"] != 0).astype(int)
    out["MDV"] = out["MDV"].fillna(0).astype(int)
    out.loc[out["MDV"] == 1, "DV"] = out.loc[out["MDV"] == 1, "DV"].fillna(0.0)
    if "CMT" not in out:
        out["CMT"] = (out["EVID"] == 0).astype(int) + 1
        notes.append("CMT was absent: doses were put in compartment 1 and observations in 2 (the engine "
                     "redirects observations to each candidate structure's central compartment).")
    out["CMT"] = out["CMT"].fillna(1).astype(int)
    for k in ("SS", "II", "RATE", "ADDL"):
        if k in out:
            out[k] = out[k].fillna(0.0)
    # Covariates: one baseline value per subject, numeric coding.
    passed = []
    for cv in covs:
        base = df.groupby(out["ID"], sort=False)[cv.column].apply(
            lambda s: s.dropna().iloc[0] if s.notna().any() else None)
        val = out["ID"].map(base)
        name = _safe(cv.column)
        if cv.kind == "continuous":
            out[name] = pd.to_numeric(val, errors="coerce")
            passed.append(name)
            continue
        levels = sorted({level_str(x) for x in base.dropna()}, key=lambda x: (len(x), x))
        ref = level_str(cv.reference) if cv.reference else levels[0]
        others = [lv for lv in levels if lv != ref]
        if len(others) == 1:
            out[name] = val.map(lambda x: None if x is None else (0 if level_str(x) == ref else 1))
            passed.append(name)
            notes.append(f"{cv.column}: '{ref}' coded 0 and '{others[0]}' coded 1 (column {name}).")
        else:
            for lv in others:
                dn = _safe(f"{cv.column}_{lv}")
                out[dn] = val.map(lambda x, lv=lv: None if x is None else int(level_str(x) == lv))
                passed.append(dn)
            notes.append(f"{cv.column}: {len(others)} indicator columns against reference '{ref}' "
                         f"({', '.join(_safe(f'{cv.column}_{lv}') for lv in others)}); each is tested separately.")
    # ADDL: explicit dose rows, then the column is dropped so no reader expands it twice.
    if "ADDL" in out:
        extra = []
        for _, row in out[(out["EVID"].isin([1, 4])) & (out["ADDL"] > 0)].iterrows():
            for k in range(1, int(row["ADDL"]) + 1):
                r = row.copy()
                r["TIME"] = row["TIME"] + k * row["II"]
                r["EVID"], r["MDV"], r["DV"], r["ADDL"] = 1, 1, 0.0, 0
                if "SS" in r:
                    r["SS"] = 0
                r["II"] = 0.0
                extra.append(r)
        if extra:
            notes.append(f"ADDL: {len(extra)} additional doses written out as explicit rows.")
            out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
        out = out.drop(columns=["ADDL"])
    out["_order"] = range(len(out))
    # Integer IDs are sorted as numbers (1, 2, ..., 10), not as text (1, 10, 2): the engine reads its
    # subjects in file order and groups integer IDs in numeric order, and the two orders must agree.
    num = pd.to_numeric(out["ID"], errors="coerce")
    out["_id"] = num if num.notna().all() else out["ID"]
    out = out.sort_values(["_id", "TIME", "_order"], kind="stable").drop(columns=["_order", "_id"])
    lead = ["ID", "TIME", "DV", "AMT", "EVID", "MDV", "CMT"] + [k for k in ("SS", "II", "RATE") if k in out]
    out = out[lead + passed].reset_index(drop=True)
    return out, passed, notes


# ── Runs ────────────────────────────────────────────────────────────────────────────────────
def new_run_dir(label: str) -> Path:
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", label)[:40] or "run"
    d = runs_dir() / f"{time.strftime('%Y%m%d-%H%M%S')}_{stem}"
    (d / "out").mkdir(parents=True, exist_ok=False)
    return d


def build_command(run_dir: Path, opts: dict) -> tuple:
    """The exact Julia command and environment for one run (also written to run_config.json)."""
    jl = opts.get("julia") or julia_executable()
    cmd = [jl, "-t", str(opts.get("threads", 4)), f"--project={JULIA_PROJECT}", str(RUN_ALL),
           "--dataset", str(run_dir / "data.csv"), "--outdir", str(run_dir / "out"),
           "--engine", "saemude",
           "--max-loops", str(opts["max_loops"]), "--budget", str(opts["budget"]),
           "--fit-budget-s", str(opts["fit_budget_s"]),
           "--n-burnin", str(opts["n_burnin"]), "--n-conv", str(opts["n_conv"]),
           "--seed", str(opts.get("seed", 2026)),
           "--dv_units", opts["dv_units"], "--python", opts.get("python") or python_for_bridges(),
           "--resume"]
    if opts.get("dose_unit"):
        cmd += ["--dose-unit", opts["dose_unit"]]
    if opts.get("route"):
        cmd += ["--voie", opts["route"]]
    if opts.get("compound"):
        cmd += ["--compound", opts["compound"]]
    if opts.get("stage_budget_s"):
        cmd += ["--stage-budget-s", str(opts["stage_budget_s"])]
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if opts.get("retry_budget_s") is not None:
        env["PKDT_B_REPRISE_BUDGET_S"] = str(opts["retry_budget_s"])
    dep = julia_depot()
    if dep:
        env["JULIA_DEPOT_PATH"] = dep
    return cmd, env


def write_run(run_dir: Path, data: pd.DataFrame, opts: dict, mapping: dict) -> dict:
    data.to_csv(run_dir / "data.csv", index=False)
    (run_dir / "column_mapping.json").write_text(json.dumps(mapping, indent=2))
    cmd, env = build_command(run_dir, opts)
    cfg = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), options=opts, command=cmd, env=env,
               cwd=str(JULIA_PROJECT), launch_prefix=launch_prefix(),
               engine_source=json.loads(ENGINE_SOURCE.read_text()) if ENGINE_SOURCE.exists() else {},
               models=[{k: r[k] for k in ("name", "found")} for r in check_models()],
               clinical_use=False, research_poc_only=True)
    (run_dir / "run_config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def launch(run_dir: Path) -> int:
    """Start the run in the background, detached from the interface (it survives a page refresh
    or closing the browser). Returns the PID of the runner process."""
    # A resume goes through the SAME prefix as the original start (recorded in run_config.json):
    # resuming an srun-started run without it would run the engine on this machine instead.
    cfg = read_json(run_dir / "run_config.json") or {}
    prefix = cfg.get("launch_prefix") if isinstance(cfg.get("launch_prefix"), list) else launch_prefix()
    cmd = list(prefix) + [sys.executable, str(RUNNER), str(run_dir)]
    log = open(run_dir / "runner_launch.log", "ab")
    p = subprocess.Popen(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    (run_dir / "status.json").write_text(json.dumps({"state": "starting", "launcher_pid": p.pid,
                                                     "started": time.time()}))
    return p.pid


def read_json(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def can_stop_here(run_dir: Path, st: dict) -> bool:
    """Only a run started WITHOUT a launch prefix, whose runner lives on this machine, can be stopped
    from the interface. A PID recorded on another node means nothing here."""
    import socket
    cfg = read_json(run_dir / "run_config.json") or {}
    return not cfg.get("launch_prefix") and st.get("host") == socket.gethostname() and bool(st.get("pid"))


def run_status(run_dir: Path) -> dict:
    st = read_json(run_dir / "status.json") or {"state": "unknown"}
    if st.get("state") in ("starting", "running"):
        # The launcher (the runner itself, or srun when a launch prefix is set) is a LOCAL child of
        # the interface's machine; the runner may live on another node. Ask the local one.
        pid = st.get("launcher_pid") or st.get("pid")
        if pid and not _pid_alive(pid):
            st["state"] = "failed" if st.get("state") == "starting" else "stopped"
            st["note"] = ("The run never started: see runner_launch.log in the run folder."
                          if st.get("state") == "failed" else
                          "The run process is no longer alive and did not record an end (killed?).")
            st["launch_log"] = tail(run_dir / "runner_launch.log", 8)
    done = []
    ck = run_dir / "out" / "checkpoints"
    if ck.is_dir():
        for f in sorted(ck.glob("M*.json")):
            m = re.match(r"(M\d+)(?:_pass(\d+))?\.json$", f.name)
            if m:
                done.append((m.group(1), int(m.group(2) or 0), f.stat().st_mtime))
    st["checkpoints"] = done
    st["stages_done"] = sorted({d[0] for d in done}, key=lambda s: int(s[1:]))
    return st


def tail(path: Path, n: int = 40) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 200_000))
            lines = f.read().decode("utf-8", "replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return ""


def stage_lines(path: Path) -> list:
    """The engine's one-line stage reports ("[M2] ..."), which are readable progress messages."""
    out = []
    try:
        for line in Path(path).read_text(errors="replace").splitlines():
            if re.match(r"^\[(M\d+|M2|réplication|unités|IOV|reprise)[^\]]*\]", line):
                out.append(line)
    except OSError:
        pass
    return out


def example_runs() -> list:
    """The shipped precomputed runs (read-only): the simulated demo, then demo/examples/*."""
    extra = sorted(EXAMPLES_DIR.iterdir()) if EXAMPLES_DIR.is_dir() else []
    return [d for d in [EXAMPLE_RUN, *extra] if (d / "run_config.json").exists()]


def list_runs() -> list:
    """The user's runs, newest first, then the shipped examples. In demo mode, the examples only."""
    runs = [] if DEMO_MODE else sorted([d for d in runs_dir().iterdir() if (d / "run_config.json").exists()],
                                       key=lambda d: d.name, reverse=True)
    return runs + example_runs()


def run_label(d: Path) -> str:
    d = Path(d).resolve()
    if d == EXAMPLE_RUN.resolve():
        return EXAMPLE_LABEL
    return f"{d.name} (precomputed example)" if d.parent == EXAMPLES_DIR.resolve() else d.name


def run_from_label(label: str) -> Path:
    return {run_label(d): d for d in example_runs()}.get(label, runs_dir() / label)


def is_example(d: Path) -> bool:
    return Path(d).resolve() in {e.resolve() for e in example_runs()}
