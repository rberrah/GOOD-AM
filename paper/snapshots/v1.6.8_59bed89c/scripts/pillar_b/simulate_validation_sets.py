#!/usr/bin/env python3
"""Simulated PK datasets with KNOWN ground truth -- the acceptance gate for the Pillar B engine.

WHY THIS EXISTS. Pillar B's data ingestion was found to fabricate a dosing regime: whenever the
II column was 0 or absent it fell back to a hardcoded 12 h steady-state interval
(`pillars/pillar_B_appjp/julia/src/base_utils.jl:73`, `ii = isempty(ii_pos) ? 12.0 : median(ii_pos)`).
On any dataset carrying an EXPLICIT dose history -- one record per dose, II=0, SS=0, the standard
TDM export -- the engine therefore solved a steady-state problem the data never described, and every
CL/V it reported was biased by an amount nobody could measure, because on real data there is no truth
to measure against. That is the whole point of this file: on real data a wrong answer and a right
answer look identical.

WHAT EACH SCENARIO ISOLATES. The five sets are deliberately nested so a failure localises itself:
  1. sim_1cmt_oral_single  -- can the engine estimate at all? Simplest possible model, rich data.
  2. sim_1cmt_oral_ss      -- SAME true parameters as (1), but delivered as SS=1/II=12. Any
                              difference in the recovered CL/V/ka between (1) and (2) is a
                              steady-state handling bug, not an estimation problem.
  3. sim_2cmt_oral_single  -- does the extra disposition phase get recovered, or collapsed into 1cmt?
  4. sim_1cmt_iv_multi     -- THE REGRESSION CASE. Explicit q8h dose records, II=0, SS=0, sparse
                              peak/trough sampling. Under the old fallback the engine reads these
                              12 real doses as a 12 h steady state and the accumulation is wrong.
                              IV bolus is chosen on purpose: no absorption phase means the profile
                              must peak at the first sample after a dose, so a mis-read regime shows
                              up as a gross concentration-level error rather than a subtle ka shift.
  5. sim_2cmt_oral_cov     -- covariate search: two real effects (continuous power + binary) planted
                              among three distractors that are exactly null by construction. Tests
                              both sensitivity (find CRCL/SEX) and specificity (reject AGE/ALB/GENO).

SIMULATION. These are all linear models, so the concentrations are analytical closed forms (no ODE
solver, no solver tolerance to argue about). Steady state in (2) is the standard superposition of an
infinite dose series; scenario (4) sums an explicit finite dose series instead -- the two are
different on purpose, since conflating them is the bug under test. Inter-individual variability is
log-normal on every parameter, residual error is combined proportional + additive.

UNITS. TIME in h, AMT in mg, DV in mg/L, CL in L/h, V in L, ka in 1/h. Truth values are chosen to sit
in a physiologically ordinary range for a small-molecule drug (t1/2 of a few hours, Vd of tens of L)
so that an implausible fitted value is recognisable as implausible.

The complete truth -- structural model, population parameters, omegas as variance AND %CV, residual
error, covariate effects, dosing regime, seeds -- is written to ground_truth.json next to the CSVs.
Nothing here is fitted; everything is declared.

Usage: python scripts/pillar_b/simulate_validation_sets.py [--outdir data/sim_validation] [--seed N]
"""
from __future__ import annotations

import argparse
import json
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTDIR = ROOT / "data" / "sim_validation"
MASTER_SEED = 20260718

# Column order is the repo's NONMEM-style convention (woillard_2011.csv, monolix_bench/*.csv):
# covariates slot in between MDV and ORIG_ID.
BASE_COLS = ["ID", "TIME", "EVID", "AMT", "DV", "CMT", "SS", "II", "ADDL", "MDV"]
INT_COLS = ["ID", "EVID", "CMT", "SS", "ADDL", "MDV"]

# Oral doses enter the depot (CMT=1) and are observed in central (CMT=2); IV bolus doses go
# straight into the observed compartment, which is why tobramycin.csv doses and samples both
# carry CMT=2. Reproduced here so the engine's compartment mapping is exercised the same way.
CMT_ORAL_DOSE, CMT_ORAL_OBS = 1, 2
CMT_IV = 2

# ── Truth ───────────────────────────────────────────────────────────────────────
# omega is the SD of the log-normal random effect (eta ~ N(0, omega^2)); the JSON also reports
# omega^2 and the equivalent %CV = 100*sqrt(exp(omega^2)-1), because engines disagree about which
# of the three they print and a factor-of-omega confusion is otherwise invisible.
#
# Residual: 15% proportional + 0.01 mg/L additive. The additive term is deliberately an order of magnitude
# below the latest sampled concentration in every scenario, so no simulated DV is ever pushed
# negative and the datasets contain no censoring the truth does not account for.
SIGMA_PROP, SIGMA_ADD = 0.15, 0.01

TRUTH_1CMT_ORAL = {"CL": 5.0, "V": 50.0, "ka": 1.0}          # t1/2 = 6.93 h, Cmax(100 mg) ~ 1.5 mg/L
OMEGA_1CMT_ORAL = {"CL": 0.30, "V": 0.20, "ka": 0.40}
TRUTH_2CMT_ORAL = {"CL": 5.0, "V1": 30.0, "Q": 8.0, "V2": 60.0, "ka": 1.2}   # t1/2,beta = 16.3 h
OMEGA_2CMT_ORAL = {"CL": 0.30, "V1": 0.20, "Q": 0.30, "V2": 0.25, "ka": 0.40}
TRUTH_1CMT_IV = {"CL": 4.0, "V": 30.0}   # t1/2 = 5.2 h; q8h gives peak ~5 / trough ~1.8 mg/L at SS
OMEGA_1CMT_IV = {"CL": 0.30, "V": 0.20}

# Scenario 5 covariates. CRCL and SEX act; AGE, ALB and GENO are drawn independently of both the
# acting covariates and the etas, so their true effect is not merely "small" but exactly zero --
# a covariate search that retains one of them has a specificity problem, not bad luck.
BETA_CRCL_CL = 0.75           # power model on CL, reference 100 mL/min (allometric-renal magnitude)
BETA_SEX_CL = log(0.80)       # SEX=1 clears 20% slower; -0.2231 on the log scale
CRCL_REF = 100.0

DOSE_ORAL = 100.0
# The 2cmt scenarios get a 200 mg dose: their terminal half-life is 16 h, so at the 48 h sample a
# 100 mg dose left the fastest clearers near the 0.01 mg/L additive floor and a handful of draws had
# to be censored. Doubling the dose lifts the whole profile clear of the floor without touching the
# structural truth (these are linear models -- CL, V1, Q, V2 and ka are dose-independent).
DOSE_ORAL_2CMT = 200.0
DOSE_IV = 100.0
TAU_SS = 12.0
TAU_IV = 8.0
N_DOSES_IV = 12
# Sampling stops at ~3.5 t1/2 (1cmt) and ~2.9 t1/2,beta (2cmt): enough terminal slope to identify
# the elimination phase, but not so far out that the last samples sit at the additive error floor
# (a 72 h 2cmt sample sat at ~0.05 mg/L and produced censored draws, so it was dropped).
TIMES_1CMT = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0]
TIMES_SS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]
TIMES_2CMT = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0, 36.0, 48.0]
# Scenario 4 samples only around the 11th dose, the way a TDM service does: draw once the patient is
# demonstrably accumulated, never during the first hours of therapy. The windows are kept well
# separated in time so that residual noise cannot reorder them -- the "first sample is the peak"
# property has to be a statement about the model, not a coin flip.
TDM_DOSE_INDEX = 10                       # 0-based -> the dose at t = 80 h
TDM_WINDOWS = [(0.25, 0.6), (3.5, 4.5), (5.5, 6.5), (7.2, 7.9)]


# ── Analytical concentration models ─────────────────────────────────────────────
def c_1cmt_oral_single(t: np.ndarray, dose: float, cl: float, v: float, ka: float) -> np.ndarray:
    """Bateman function. ka is nudged off ke when they collide, which the flip-flop limit would blow up."""
    ke = cl / v
    if abs(ka - ke) < 1e-6:
        ka = ke * 1.000001
    return (dose * ka) / (v * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))


def c_1cmt_oral_ss(t: np.ndarray, dose: float, cl: float, v: float, ka: float, tau: float) -> np.ndarray:
    """Superposition of an infinite dose series; t is time since the most recent dose, 0 <= t <= tau."""
    ke = cl / v
    if abs(ka - ke) < 1e-6:
        ka = ke * 1.000001
    acc_e = np.exp(-ke * t) / (1.0 - exp(-ke * tau))
    acc_a = np.exp(-ka * t) / (1.0 - exp(-ka * tau))
    return (dose * ka) / (v * (ka - ke)) * (acc_e - acc_a)


def c_2cmt_oral_single(
    t: np.ndarray, dose: float, cl: float, v1: float, q: float, v2: float, ka: float
) -> np.ndarray:
    """Tri-exponential oral 2-cmt solution via the alpha/beta macro-constants."""
    k10, k12, k21 = cl / v1, q / v1, q / v2
    s = k10 + k12 + k21
    disc = sqrt(s * s - 4.0 * k21 * k10)
    beta = 0.5 * (s - disc)
    alpha = k21 * k10 / beta
    a = (k21 - alpha) / ((ka - alpha) * (beta - alpha))
    b = (k21 - beta) / ((ka - beta) * (alpha - beta))
    c = (k21 - ka) / ((alpha - ka) * (beta - ka))
    return (dose * ka / v1) * (a * np.exp(-alpha * t) + b * np.exp(-beta * t) + c * np.exp(-ka * t))


def c_2cmt_iv_bolus(
    t: np.ndarray, dose: float, cl: float, v1: float, q: float, v2: float
) -> np.ndarray:
    """Bi-exponential IV bolus 2-cmt, via the SAME alpha/beta macro-constants as the oral form.

    Added 2026-10-13 for the a2f2bfe validation corpus (protocol §9 (2)), which needs a 2-cmt IV
    configuration with sd = 0 on Q. Two analytic identities check it, and `verifier_primitives()`
    runs them: C(0+) = dose/V1, and AUC(0, inf) = dose/CL. A wrong biexponential would otherwise
    produce a wrong corpus in silence.
    """
    k10, k12, k21 = cl / v1, q / v1, q / v2
    s = k10 + k12 + k21
    disc = sqrt(s * s - 4.0 * k21 * k10)
    beta = 0.5 * (s - disc)
    alpha = k21 * k10 / beta
    a_coef = (alpha - k21) / (alpha - beta)
    b_coef = (k21 - beta) / (alpha - beta)
    return (dose / v1) * (a_coef * np.exp(-alpha * t) + b_coef * np.exp(-beta * t))


def avec_latence(fn, t: np.ndarray, tlag: float, *args, **kw) -> np.ndarray:
    """Shift an absorption profile by a lag time: C(t) = 0 before tlag, fn(t - tlag) after."""
    tt = np.asarray(t, dtype=float)
    out = fn(np.clip(tt - tlag, 0.0, None), *args, **kw)
    return np.where(tt >= tlag, out, 0.0)


def verifier_primitives() -> None:
    """Les identites analytiques des primitives ajoutees, verifiees et non supposees."""
    cl, v1, q, v2, dose = 4.0, 30.0, 8.0, 60.0, 100.0
    c0 = c_2cmt_iv_bolus(np.array([0.0]), dose, cl, v1, q, v2)[0]
    assert abs(c0 - dose / v1) < 1e-9, f"C(0+) = {c0} au lieu de {dose / v1}"
    tt = np.linspace(0.0, 400.0, 400_001)
    auc = np.trapezoid(c_2cmt_iv_bolus(tt, dose, cl, v1, q, v2), tt)
    assert abs(auc - dose / cl) / (dose / cl) < 2e-4, f"AUC = {auc} au lieu de {dose / cl}"
    lag = avec_latence(c_1cmt_oral_single, np.array([0.5, 1.5]), 1.0, dose, cl, v1, 1.0)
    assert lag[0] == 0.0, "la latence ne met pas zero avant tlag"
    direct = c_1cmt_oral_single(np.array([0.5]), dose, cl, v1, 1.0)[0]
    assert abs(lag[1] - direct) < 1e-12, "la latence ne decale pas exactement"
    print(f"primitives verifiees : C(0+) = {c0:.6f} = dose/V1 · AUC = {auc:.4f} vs dose/CL = "
          f"{dose / cl:.4f} · latence exacte")


def c_1cmt_iv_explicit(
    t: np.ndarray, dose_times: np.ndarray, dose: float, cl: float, v: float
) -> np.ndarray:
    """Sum over the doses ACTUALLY given before t -- a finite series, not a steady state.

    The distinction is the regression under test: after 11 q8h doses the accumulation is
    (1-exp(-11*ke*tau))/(1-exp(-ke*tau)) of a single dose, which is close to but not equal to the
    steady-state 1/(1-exp(-ke*tau)) the old fallback assumed, and nowhere near what a 12 h interval
    would give for a drug dosed every 8 h.
    """
    ke = cl / v
    dt = t[:, None] - dose_times[None, :]
    return (dose / v) * np.where(dt >= 0.0, np.exp(-ke * np.clip(dt, 0.0, None)), 0.0).sum(axis=1)


# ── Variability ─────────────────────────────────────────────────────────────────
def draw_individual(rng: np.random.Generator, pop: dict, omega: dict) -> dict:
    """theta_i = theta_pop * exp(eta_i): the log-normal parameterisation every NLME engine assumes."""
    return {k: v * exp(rng.normal(0.0, omega[k])) for k, v in pop.items()}


def add_residual(rng: np.random.Generator, ipred: np.ndarray) -> np.ndarray:
    """Combined error. Clipped at a nominal 0.001 mg/L so no negative concentration reaches the CSV;
    with these truth values the clip is essentially never active (verified below)."""
    dv = ipred * (1.0 + rng.normal(0.0, SIGMA_PROP, ipred.shape)) + rng.normal(0.0, SIGMA_ADD, ipred.shape)
    return np.clip(dv, 0.001, None)


# ── Row builders ────────────────────────────────────────────────────────────────
def dose_row(sid: int, time: float, amt: float, cmt: int, ss: int = 0, ii: float = 0.0, addl: int = 0) -> dict:
    return {"ID": sid, "TIME": time, "EVID": 1, "AMT": amt, "DV": 0.0, "CMT": cmt,
            "SS": ss, "II": ii, "ADDL": addl, "MDV": 1}


def obs_rows(sid: int, times: np.ndarray, dv: np.ndarray, cmt: int) -> list[dict]:
    return [{"ID": sid, "TIME": float(t), "EVID": 0, "AMT": 0.0, "DV": float(round(c, 4)), "CMT": cmt,
             "SS": 0, "II": 0.0, "ADDL": 0, "MDV": 0} for t, c in zip(times, dv)]


def finalise(rows: list[dict], covariates: dict[int, dict] | None = None) -> pd.DataFrame:
    """Attach per-subject covariates to every row (dose rows included) and fix the column order."""
    df = pd.DataFrame(rows)
    cov_cols: list[str] = []
    if covariates:
        cov_cols = list(next(iter(covariates.values())).keys())
        for col in cov_cols:
            df[col] = df["ID"].map(lambda i, c=col: covariates[i][c])
    df["ORIG_ID"] = df["ID"].map(lambda i: f"SIM-{i:03d}")
    df = df[BASE_COLS + cov_cols + ["ORIG_ID"]]
    for col in INT_COLS:
        df[col] = df[col].astype(int)
    return df.sort_values(["ID", "TIME", "EVID"], ascending=[True, True, False]).reset_index(drop=True)


# ── Scenarios ───────────────────────────────────────────────────────────────────
def sim_1cmt_oral_single(rng_eta: np.random.Generator, rng_err: np.random.Generator, n: int = 30) -> pd.DataFrame:
    times = np.array(TIMES_1CMT)
    rows: list[dict] = []
    for sid in range(1, n + 1):
        p = draw_individual(rng_eta, TRUTH_1CMT_ORAL, OMEGA_1CMT_ORAL)
        ipred = c_1cmt_oral_single(times, DOSE_ORAL, p["CL"], p["V"], p["ka"])
        rows.append(dose_row(sid, 0.0, DOSE_ORAL, CMT_ORAL_DOSE))
        rows += obs_rows(sid, times, add_residual(rng_err, ipred), CMT_ORAL_OBS)
    return finalise(rows)


def sim_1cmt_oral_ss(rng_eta: np.random.Generator, rng_err: np.random.Generator, n: int = 30) -> pd.DataFrame:
    """Same truth as scenario 1, expressed as SS=1/II=12 -- the comparison is the diagnostic."""
    times = np.array(TIMES_SS)
    rows: list[dict] = []
    for sid in range(1, n + 1):
        p = draw_individual(rng_eta, TRUTH_1CMT_ORAL, OMEGA_1CMT_ORAL)
        ipred = c_1cmt_oral_ss(times, DOSE_ORAL, p["CL"], p["V"], p["ka"], TAU_SS)
        rows.append(dose_row(sid, 0.0, DOSE_ORAL, CMT_ORAL_DOSE, ss=1, ii=TAU_SS))
        rows += obs_rows(sid, times, add_residual(rng_err, ipred), CMT_ORAL_OBS)
    return finalise(rows)


def sim_2cmt_oral_single(rng_eta: np.random.Generator, rng_err: np.random.Generator, n: int = 40) -> pd.DataFrame:
    times = np.array(TIMES_2CMT)
    rows: list[dict] = []
    for sid in range(1, n + 1):
        p = draw_individual(rng_eta, TRUTH_2CMT_ORAL, OMEGA_2CMT_ORAL)
        ipred = c_2cmt_oral_single(times, DOSE_ORAL_2CMT, p["CL"], p["V1"], p["Q"], p["V2"], p["ka"])
        rows.append(dose_row(sid, 0.0, DOSE_ORAL_2CMT, CMT_ORAL_DOSE))
        rows += obs_rows(sid, times, add_residual(rng_err, ipred), CMT_ORAL_OBS)
    return finalise(rows)


def sim_1cmt_iv_multi(rng_eta: np.random.Generator, rng_err: np.random.Generator, n: int = 60) -> pd.DataFrame:
    """One EVID=1 record per dose, II=0, SS=0 -- the shape that triggered the 12 h fallback."""
    dose_times = np.arange(N_DOSES_IV) * TAU_IV
    anchor = dose_times[TDM_DOSE_INDEX]
    rows: list[dict] = []
    for sid in range(1, n + 1):
        p = draw_individual(rng_eta, TRUTH_1CMT_IV, OMEGA_1CMT_IV)
        # 2-4 samples, always including the immediate post-dose one: with an IV bolus that sample IS
        # the peak, so the sanity check on "no absorption phase" has something to bite on.
        n_obs = int(rng_eta.integers(2, 5))
        windows = TDM_WINDOWS[:1] + TDM_WINDOWS[1:3][: n_obs - 2] + TDM_WINDOWS[-1:]
        offsets = np.sort(np.array([rng_eta.uniform(lo, hi) for lo, hi in windows]))
        times = np.round(anchor + offsets, 3)
        ipred = c_1cmt_iv_explicit(times, dose_times, DOSE_IV, p["CL"], p["V"])
        rows += [dose_row(sid, float(td), DOSE_IV, CMT_IV) for td in dose_times]
        rows += obs_rows(sid, times, add_residual(rng_err, ipred), CMT_IV)
    return finalise(rows)


MAX_COV_CORR = 0.15


def draw_covariates(rng: np.random.Generator, n: int) -> dict[int, dict]:
    """Draw the covariate table, rejecting samples where a distractor is confounded with a real effect.

    Independent draws are not enough: at n=60 an unlucky sample gave AGE-SEX r = -0.31, which lets a
    covariate search retain AGE for a real reason (it proxies SEX) and turns an unambiguous specificity
    test into a judgement call. Redrawing until every distractor is near-orthogonal to CRCL and SEX makes
    the verdict binary -- if the engine keeps AGE/ALB/GENO, it is over-fitting, not tracking a proxy.
    """
    acting, null = ["CRCL", "SEX"], ["AGE", "ALB", "GENO"]
    for _ in range(200):
        cov = {
            "CRCL": np.round(np.clip(rng.normal(95.0, 28.0, n), 25.0, 170.0), 1),
            "SEX": rng.integers(0, 2, n),
            "AGE": np.clip(rng.normal(52.0, 14.0, n), 19, 85).astype(int),
            "ALB": np.round(np.clip(rng.normal(40.0, 4.5, n), 25.0, 52.0), 1),
            "GENO": rng.integers(0, 2, n),
        }
        corr = max(abs(np.corrcoef(cov[a], cov[b])[0, 1]) for a in acting for b in null)
        if corr <= MAX_COV_CORR:
            break
    return {sid: {k: (int(v[sid - 1]) if k in ("SEX", "AGE", "GENO") else float(v[sid - 1]))
                  for k, v in cov.items()} for sid in range(1, n + 1)}


def sim_2cmt_oral_cov(rng_eta: np.random.Generator, rng_err: np.random.Generator, n: int = 60) -> tuple[pd.DataFrame, dict[int, dict]]:
    times = np.array(TIMES_2CMT)
    covariates = draw_covariates(rng_eta, n)
    rows: list[dict] = []
    for sid in range(1, n + 1):
        cov = covariates[sid]
        sex = cov["SEX"]
        p = draw_individual(rng_eta, TRUTH_2CMT_ORAL, OMEGA_2CMT_ORAL)
        # Covariates multiply the typical value BEFORE the eta, so omega_CL stays the true residual
        # unexplained variability -- an engine that finds the covariates must also see omega_CL shrink.
        p["CL"] *= (cov["CRCL"] / CRCL_REF) ** BETA_CRCL_CL * exp(BETA_SEX_CL * sex)
        ipred = c_2cmt_oral_single(times, DOSE_ORAL_2CMT, p["CL"], p["V1"], p["Q"], p["V2"], p["ka"])
        rows.append(dose_row(sid, 0.0, DOSE_ORAL_2CMT, CMT_ORAL_DOSE))
        rows += obs_rows(sid, times, add_residual(rng_err, ipred), CMT_ORAL_OBS)
    return finalise(rows, covariates), covariates


# ── Ground truth ────────────────────────────────────────────────────────────────
def omega_block(omega: dict) -> dict:
    """Report the random effect three ways; %CV = 100*sqrt(exp(omega^2)-1) for a log-normal."""
    return {
        k: {"omega_sd_log": sd, "omega_variance": round(sd**2, 6), "cv_percent": round(100 * sqrt(exp(sd**2) - 1), 2)}
        for k, sd in omega.items()
    }


def residual_block() -> dict:
    return {"model": "combined: DV = IPRED*(1+eps_prop) + eps_add",
            "sigma_proportional": SIGMA_PROP, "sigma_additive_mg_L": SIGMA_ADD}


def build_truth(frames: dict[str, pd.DataFrame], seeds: dict[str, int]) -> dict:
    def counts(name: str) -> dict:
        df = frames[name]
        return {"n_subjects": int(df.ID.nunique()), "n_observations": int((df.EVID == 0).sum()),
                "n_dose_records": int((df.EVID == 1).sum())}

    return {
        "_meta": {
            "generator": "scripts/pillar_b/simulate_validation_sets.py",
            "master_seed": MASTER_SEED,
            "per_scenario_seed": seeds,
            "units": {"TIME": "h", "AMT": "mg", "DV": "mg/L", "CL": "L/h", "V": "L", "Q": "L/h", "ka": "1/h"},
            "purpose": "Validate the Pillar B NLME engine against known truth, in particular the "
                       "dosing-regime ingestion path (hardcoded 12 h steady-state fallback when II=0).",
            "clinical_use": False,
            "research_poc_only": True,
        },
        "sim_1cmt_oral_single": {
            "structural_model": "1-compartment, first-order oral absorption, linear elimination (ka, V, CL)",
            "population_parameters": TRUTH_1CMT_ORAL,
            "iiv": omega_block(OMEGA_1CMT_ORAL),
            "residual_error": residual_block(),
            "covariate_effects": [],
            "dosing": {"regime": "single", "dose_mg": DOSE_ORAL, "interval_h": None, "n_doses": 1,
                       "route": "oral", "dose_cmt": CMT_ORAL_DOSE, "obs_cmt": CMT_ORAL_OBS},
            "sampling_times_h": TIMES_1CMT,
            **counts("sim_1cmt_oral_single"),
        },
        "sim_1cmt_oral_ss": {
            "structural_model": "1-compartment, first-order oral absorption, linear elimination (ka, V, CL)",
            "population_parameters": TRUTH_1CMT_ORAL,
            "iiv": omega_block(OMEGA_1CMT_ORAL),
            "residual_error": residual_block(),
            "covariate_effects": [],
            "dosing": {"regime": "steady_state", "dose_mg": DOSE_ORAL, "interval_h": TAU_SS, "n_doses": "infinite",
                       "route": "oral", "dose_cmt": CMT_ORAL_DOSE, "obs_cmt": CMT_ORAL_OBS,
                       "encoding": "SS=1, II=12 on the single dose record"},
            "sampling_times_h": TIMES_SS,
            "note": "Identical truth AND identical simulated subjects (same eta stream) as "
                    "sim_1cmt_oral_single; only the regime and the measurement noise differ. Any "
                    "parameter difference between the two fits is a steady-state handling defect, "
                    "not an estimation limitation.",
            **counts("sim_1cmt_oral_ss"),
        },
        "sim_2cmt_oral_single": {
            "structural_model": "2-compartment, first-order oral absorption, linear elimination (ka, V1, Q, V2, CL)",
            "population_parameters": TRUTH_2CMT_ORAL,
            "iiv": omega_block(OMEGA_2CMT_ORAL),
            "residual_error": residual_block(),
            "covariate_effects": [],
            "dosing": {"regime": "single", "dose_mg": DOSE_ORAL_2CMT, "interval_h": None, "n_doses": 1,
                       "route": "oral", "dose_cmt": CMT_ORAL_DOSE, "obs_cmt": CMT_ORAL_OBS},
            "sampling_times_h": TIMES_2CMT,
            **counts("sim_2cmt_oral_single"),
        },
        "sim_1cmt_iv_multi": {
            "structural_model": "1-compartment, IV bolus, linear elimination (V, CL); no absorption",
            "population_parameters": TRUTH_1CMT_IV,
            "iiv": omega_block(OMEGA_1CMT_IV),
            "residual_error": residual_block(),
            "covariate_effects": [],
            "dosing": {"regime": "multi_dose_explicit", "dose_mg": DOSE_IV, "interval_h": TAU_IV,
                       "n_doses": N_DOSES_IV, "route": "iv_bolus", "dose_cmt": CMT_IV, "obs_cmt": CMT_IV,
                       "encoding": "one EVID=1 record per dose at t=0,8,...,88 h; SS=0, II=0, ADDL=0",
                       "dose_times_h": list(np.arange(N_DOSES_IV) * TAU_IV)},
            "sampling": "sparse TDM draws, 2-4 per subject, all after the 11th dose (t=80 h)",
            "note": "REGRESSION CASE for the hardcoded 12 h steady-state fallback: the true interval is "
                    "8 h and the regime is a finite 12-dose series, not a steady state.",
            "expected_failure_signature": "Reading these records as a 12 h steady state predicts "
                                          "concentrations ~18% BELOW the truth at the sampled times, so "
                                          "the engine compensates with a CL biased low by roughly 20%. "
                                          "With n=60 and omega_CL=0.30 the standard error on CL_pop is "
                                          "~4%, i.e. the bias is a ~5-sigma effect and cannot be mistaken "
                                          "for estimation noise. Recovering CL near 4.0 L/h is the pass "
                                          "criterion; ~3.2 L/h is the fingerprint of the old fallback.",
            **counts("sim_1cmt_iv_multi"),
        },
        "sim_2cmt_oral_cov": {
            "structural_model": "2-compartment, first-order oral absorption, linear elimination (ka, V1, Q, V2, CL)",
            "population_parameters": TRUTH_2CMT_ORAL,
            "iiv": omega_block(OMEGA_2CMT_ORAL),
            "residual_error": residual_block(),
            "covariate_effects": [
                {"parameter": "CL", "covariate": "CRCL", "model": "power",
                 "coefficient": BETA_CRCL_CL, "reference": CRCL_REF,
                 "equation": "CL_i = CL_pop * (CRCL/100)^0.75 * exp(eta_CL)"},
                {"parameter": "CL", "covariate": "SEX", "model": "exponential_binary",
                 "coefficient": round(BETA_SEX_CL, 6), "reference": 0,
                 "equation": "CL_i = CL_pop * exp(-0.2231*SEX) * exp(eta_CL)  (SEX=1 is 20% slower)"},
            ],
            "null_covariates": ["AGE", "ALB", "GENO"],
            "dosing": {"regime": "single", "dose_mg": DOSE_ORAL_2CMT, "interval_h": None, "n_doses": 1,
                       "route": "oral", "dose_cmt": CMT_ORAL_DOSE, "obs_cmt": CMT_ORAL_OBS},
            "sampling_times_h": TIMES_2CMT,
            "note": "AGE/ALB/GENO are drawn independently of CRCL, SEX and the etas, so their true "
                    "effect is exactly zero -- retaining one is a specificity failure.",
            **counts("sim_2cmt_oral_cov"),
        },
    }


# ── Self-check ──────────────────────────────────────────────────────────────────
def sanity_report(frames: dict[str, pd.DataFrame]) -> None:
    """Re-derive a few quantities from the written observations alone, without the truth values."""
    print("\n-- sanity checks (derived from the simulated DV only) --")
    for name, df in frames.items():
        obs = df[df.EVID == 0]
        print(f"{name:24s} n={df.ID.nunique():3d} obs={len(obs):5d} "
              f"DV [{obs.DV.min():.3f}, {obs.DV.max():.3f}] median={obs.DV.median():.3f}")

    # Scenario 4: an IV bolus has no absorption phase, so the earliest sample after the dose must be
    # the highest one in every subject. A profile that peaks later would mean the simulator injected
    # an absorption delay that the model does not have.
    iv = frames["sim_1cmt_iv_multi"]
    obs = iv[iv.EVID == 0]
    # The argmax count is the direct statement but it is noise-sensitive: with 15% proportional error
    # a subject whose samples are close in time can flip. The log-linear slope over the whole profile
    # is the robust version of the same claim -- an absorption phase would make some slopes positive.
    peaks_first, neg_slope, n = 0, 0, obs.ID.nunique()
    for _, g in obs.groupby("ID"):
        g = g.sort_values("TIME")
        peaks_first += int(g.DV.values.argmax() == 0)
        neg_slope += int(np.polyfit(g.TIME.values, np.log(g.DV.values), 1)[0] < 0)
    print(f"\nsim_1cmt_iv_multi: {peaks_first}/{n} subjects peak at the first post-dose sample; "
          f"{neg_slope}/{n} have a negative log-linear slope (no absorption phase)")

    # Accumulation: after 11 q8h doses the observed peak must exceed the single-dose peak D/V.
    first = obs.sort_values("TIME").groupby("ID").first()
    print(f"sim_1cmt_iv_multi: median first-sample DV = {first.DV.median():.3f} mg/L "
          f"(single-dose D/V at true V=30 would be {DOSE_IV / TRUTH_1CMT_IV['V']:.3f})")

    # Scenarios 1 and 2 are the same 30 subjects, so C(12 h) can be compared subject by subject: the
    # paired ratio must be the accumulation factor, confirming the SS superposition is not silently
    # reproducing a single dose (and, in the other direction, that scenario 1 is not accumulating).
    def c12(name: str) -> pd.Series:
        df = frames[name]
        sel = df[(df.EVID == 0) & (np.isclose(df.TIME, 12.0))]
        return sel.set_index("ID").DV

    # Geometric mean rather than median: the residual error is multiplicative, so it cancels between
    # the two arms in the log domain and the estimate is not at the mercy of 30 noisy ratios.
    log_ratio = np.log(c12("sim_1cmt_oral_ss")) - np.log(c12("sim_1cmt_oral_single"))
    ratio = float(np.exp(log_ratio.mean()))
    t12 = np.array([12.0])
    cl, v, ka = TRUTH_1CMT_ORAL["CL"], TRUTH_1CMT_ORAL["V"], TRUTH_1CMT_ORAL["ka"]
    expected = float(c_1cmt_oral_ss(t12, DOSE_ORAL, cl, v, ka, TAU_SS)[0]
                     / c_1cmt_oral_single(t12, DOSE_ORAL, cl, v, ka)[0])
    print(f"C(12h) steady-state / single-dose, paired per subject: geometric mean {ratio:.2f} "
          f"(analytic accumulation factor at the typical parameters {expected:.2f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    ap.add_argument("--seed", type=int, default=MASTER_SEED)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    # Etas and residuals draw from separate streams so that scenarios 1 and 2 can share a subject
    # population (same eta seed) while still getting independent measurement noise. Sharing the
    # population is what makes the single-dose vs steady-state comparison a clean paired test: any
    # difference in recovered parameters cannot be blamed on having drawn different subjects.
    eta_seeds = {"sim_1cmt_oral_single": args.seed + 1, "sim_1cmt_oral_ss": args.seed + 1,
                 "sim_2cmt_oral_single": args.seed + 2, "sim_1cmt_iv_multi": args.seed + 3,
                 "sim_2cmt_oral_cov": args.seed + 4}
    err_seeds = {name: args.seed + 100 + i for i, name in enumerate(eta_seeds)}
    eta = {k: np.random.default_rng(s) for k, s in eta_seeds.items()}
    err = {k: np.random.default_rng(s) for k, s in err_seeds.items()}

    frames = {
        "sim_1cmt_oral_single": sim_1cmt_oral_single(eta["sim_1cmt_oral_single"], err["sim_1cmt_oral_single"]),
        "sim_1cmt_oral_ss": sim_1cmt_oral_ss(eta["sim_1cmt_oral_ss"], err["sim_1cmt_oral_ss"]),
        "sim_2cmt_oral_single": sim_2cmt_oral_single(eta["sim_2cmt_oral_single"], err["sim_2cmt_oral_single"]),
        "sim_1cmt_iv_multi": sim_1cmt_iv_multi(eta["sim_1cmt_iv_multi"], err["sim_1cmt_iv_multi"]),
    }
    frames["sim_2cmt_oral_cov"], _ = sim_2cmt_oral_cov(eta["sim_2cmt_oral_cov"], err["sim_2cmt_oral_cov"])
    seeds = {"eta_streams": eta_seeds, "residual_streams": err_seeds}

    for name, df in frames.items():
        path = args.outdir / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"wrote {path}  ({len(df)} rows, {df.ID.nunique()} subjects)")

    truth_path = args.outdir / "ground_truth.json"
    truth_path.write_text(json.dumps(build_truth(frames, seeds), indent=2) + "\n")
    print(f"wrote {truth_path}")

    sanity_report(frames)


if __name__ == "__main__":
    main()
