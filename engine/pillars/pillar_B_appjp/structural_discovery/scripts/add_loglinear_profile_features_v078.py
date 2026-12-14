from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

EPS = 1e-12

TIME_CANDIDATES = ["TIME", "time", "Time", "T", "t"]
DV_CANDIDATES = ["DV", "dv", "CONC", "conc", "Concentration", "concentration", "Y", "y"]
ID_CANDIDATES = ["ID", "id", "SUBJ", "subject", "subject_id", "USUBJID"]
EVID_CANDIDATES = ["EVID", "evid"]
MDV_CANDIDATES = ["MDV", "mdv"]




def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Numpy 2.4 removed np.trapz; use trapezoid when available."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))

def _num(x) -> np.ndarray:
    return pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)


def _first_existing(cols: Iterable[str], candidates: list[str]) -> str | None:
    cols_set = set(cols)
    for c in candidates:
        if c in cols_set:
            return c
    return None


def _linear_fit(t: np.ndarray, y: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(t) & np.isfinite(y)
    t = t[ok]
    y = y[ok]
    n = len(y)
    if n < 2:
        return {"n": n, "slope": np.nan, "intercept": np.nan, "rss": np.nan, "r2": np.nan, "aic": np.nan, "bic": np.nan}
    X = np.column_stack([np.ones(n), t])
    try:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    except Exception:
        return {"n": n, "slope": np.nan, "intercept": np.nan, "rss": np.nan, "r2": np.nan, "aic": np.nan, "bic": np.nan}
    yhat = X @ beta
    resid = y - yhat
    rss = float(np.sum(resid**2))
    tss = float(np.sum((y - np.mean(y))**2))
    k = 2
    rss_safe = max(rss, EPS)
    return {
        "n": int(n),
        "slope": float(beta[1]),
        "intercept": float(beta[0]),
        "rss": rss,
        "r2": float(1.0 - rss / max(tss, EPS)),
        "aic": float(n * math.log(rss_safe / n) + 2 * k),
        "bic": float(n * math.log(rss_safe / n) + k * math.log(n)),
    }


def _score_piecewise(t: np.ndarray, y: np.ndarray, cuts: list[int]) -> dict | None:
    idx = [0] + cuts + [len(y)]
    slopes, intercepts, r2s, ns = [], [], [], []
    rss = 0.0
    for a, b in zip(idx[:-1], idx[1:]):
        fit = _linear_fit(t[a:b], y[a:b])
        if not np.isfinite(fit["rss"]):
            return None
        rss += fit["rss"]
        slopes.append(float(fit["slope"]))
        intercepts.append(float(fit["intercept"]))
        r2s.append(float(fit["r2"]))
        ns.append(int(fit["n"]))
    n = len(y)
    n_segments = len(idx) - 1
    n_breaks = n_segments - 1
    # Two parameters per segment plus estimated break locations.
    k = 2 * n_segments + n_breaks
    rss_safe = max(float(rss), EPS)
    return {
        "n_segments": n_segments,
        "n_breaks": n_breaks,
        "cuts": cuts,
        "breaks": [float(t[i]) for i in cuts],
        "rss": float(rss),
        "aic": float(n * math.log(rss_safe / n) + 2 * k),
        "bic": float(n * math.log(rss_safe / n) + k * math.log(n)),
        "slopes": slopes,
        "intercepts": intercepts,
        "r2_segments": r2s,
        "n_per_segment": ns,
    }


def _piecewise_loglin(t: np.ndarray, logc: np.ndarray, n_segments: int, min_points: int = 3) -> dict | None:
    ok = np.isfinite(t) & np.isfinite(logc)
    t = t[ok]
    logc = logc[ok]
    order = np.argsort(t)
    t, logc = t[order], logc[order]
    n = len(logc)
    if n < n_segments * min_points:
        return None

    if n_segments == 1:
        return _score_piecewise(t, logc, [])

    best = None

    def rec(start: int, remaining_segments: int, cuts: list[int]):
        nonlocal best
        if remaining_segments == 1:
            if n - start < min_points:
                return
            cand = _score_piecewise(t, logc, cuts)
            if cand is not None and (best is None or cand["bic"] < best["bic"]):
                best = cand
            return
        # Need min_points for current segment and for each remaining segment.
        max_cut = n - remaining_segments * min_points + 1
        for cut in range(start + min_points, max_cut + 1):
            rec(cut, remaining_segments - 1, cuts + [cut])

    rec(0, n_segments, [])
    return best


def _adjacent_slope_features(t: np.ndarray, logc: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    ok = np.isfinite(t) & np.isfinite(logc)
    t = t[ok]
    logc = logc[ok]
    if len(t) < 3:
        for k in ["n", "mean", "sd", "min", "max", "range", "max_abs_jump", "max_abs_rel_jump", "n_brutal_jumps", "brutal_jump_time"]:
            out[f"adj_log_slope_{k}"] = np.nan
        return out
    order = np.argsort(t)
    t, logc = t[order], logc[order]
    dt = np.diff(t)
    dy = np.diff(logc)
    valid = np.isfinite(dt) & np.isfinite(dy) & (np.abs(dt) > EPS)
    slopes = np.full_like(dy, np.nan, dtype=float)
    slopes[valid] = dy[valid] / dt[valid]
    slopes_f = slopes[np.isfinite(slopes)]
    out["adj_log_slope_n"] = float(len(slopes_f))
    if len(slopes_f) == 0:
        for k in ["mean", "sd", "min", "max", "range", "max_abs_jump", "max_abs_rel_jump", "n_brutal_jumps", "brutal_jump_time"]:
            out[f"adj_log_slope_{k}"] = np.nan
        return out
    out["adj_log_slope_mean"] = float(np.mean(slopes_f))
    out["adj_log_slope_sd"] = float(np.std(slopes_f, ddof=1)) if len(slopes_f) >= 2 else 0.0
    out["adj_log_slope_min"] = float(np.min(slopes_f))
    out["adj_log_slope_max"] = float(np.max(slopes_f))
    out["adj_log_slope_range"] = float(np.max(slopes_f) - np.min(slopes_f))
    jumps = np.diff(slopes)
    jump_ok = np.isfinite(jumps)
    abs_jumps = np.abs(jumps[jump_ok])
    if len(abs_jumps):
        max_pos = np.where(jump_ok)[0][int(np.argmax(abs_jumps))] + 1
        robust_scale = np.nanmedian(np.abs(slopes - np.nanmedian(slopes))) * 1.4826
        if not np.isfinite(robust_scale) or robust_scale < EPS:
            robust_scale = np.nanstd(slopes)
        if not np.isfinite(robust_scale) or robust_scale < EPS:
            robust_scale = 1.0
        rel_jumps = np.abs(jumps) / robust_scale
        out["adj_log_slope_max_abs_jump"] = float(np.nanmax(np.abs(jumps)))
        out["adj_log_slope_max_abs_rel_jump"] = float(np.nanmax(rel_jumps))
        out["adj_log_slope_n_brutal_jumps"] = float(np.nansum(rel_jumps >= 2.5))
        out["adj_log_slope_brutal_jump_time"] = float(t[max_pos]) if 0 <= max_pos < len(t) else np.nan
    else:
        out["adj_log_slope_max_abs_jump"] = np.nan
        out["adj_log_slope_max_abs_rel_jump"] = np.nan
        out["adj_log_slope_n_brutal_jumps"] = 0.0
        out["adj_log_slope_brutal_jump_time"] = np.nan
    # Also record first/last local slopes, useful for absorption and terminal elimination.
    out["adj_log_slope_first"] = float(slopes_f[0])
    out["adj_log_slope_last"] = float(slopes_f[-1])
    out["adj_log_slope_first_last_ratio"] = float(slopes_f[0] / slopes_f[-1]) if abs(slopes_f[-1]) > EPS else np.nan
    return out


def _safe_ratio(a, b):
    return float(a / b) if np.isfinite(a) and np.isfinite(b) and abs(b) > EPS else np.nan


def _extract_one_subject_profile(t: np.ndarray, c: np.ndarray, min_points_segment: int = 3, max_segments_post_tmax: int = 4) -> dict[str, float]:
    out: dict[str, float] = {}
    ok = np.isfinite(t) & np.isfinite(c) & (c > 0)
    t, c = t[ok], c[ok]
    if len(c) == 0:
        return {"prof_n_obs_pos": 0}
    order = np.argsort(t)
    t, c = t[order], c[order]
    logc = np.log(np.maximum(c, EPS))

    imax = int(np.argmax(c))
    tmax = float(t[imax])
    cmax = float(c[imax])
    tlast = float(np.max(t))
    out.update({
        "prof_n_obs_pos": int(len(c)),
        "prof_first_time": float(np.min(t)),
        "prof_last_time": tlast,
        "prof_cmax": cmax,
        "prof_tmax": tmax,
        "prof_tmax_frac": _safe_ratio(tmax, tlast),
        "prof_auc_trapz_raw": float(_trapz(c, t)) if len(c) >= 2 else np.nan,
        "prof_log_auc_trapz_raw": float(_trapz(logc, t)) if len(c) >= 2 else np.nan,
    })

    # Absorption / pre-Tmax features.
    pre = t <= tmax
    tb, cb = t[pre], c[pre]
    logb = np.log(np.maximum(cb, EPS))
    out["abs_n_before_tmax"] = int(len(cb))
    if len(cb) >= 2:
        lf = _linear_fit(tb, cb)
        glf = _linear_fit(tb, logb)
        # Curvature proxy: quadratic coefficient in raw concentration rise.
        if len(cb) >= 3:
            try:
                qcoef = np.polyfit(tb, cb, deg=2)[0]
            except Exception:
                qcoef = np.nan
        else:
            qcoef = np.nan
        out.update({
            "abs_linear_rise_slope": lf["slope"],
            "abs_linear_rise_r2": lf["r2"],
            "abs_log_rise_slope": glf["slope"],
            "abs_log_rise_r2": glf["r2"],
            "abs_raw_curvature_quad": float(qcoef) if np.isfinite(qcoef) else np.nan,
        })
        out.update({f"abs_{k}": v for k, v in _adjacent_slope_features(tb, logb).items()})
    else:
        for nm in ["linear_rise_slope", "linear_rise_r2", "log_rise_slope", "log_rise_r2", "raw_curvature_quad"]:
            out[f"abs_{nm}"] = np.nan

    def time_to_frac(fr: float):
        idx = np.where(c >= fr * cmax)[0]
        return float(t[idx[0]]) if len(idx) else np.nan

    out["abs_time_to_10pct_cmax"] = time_to_frac(0.10)
    out["abs_time_to_25pct_cmax"] = time_to_frac(0.25)
    out["abs_time_to_50pct_cmax"] = time_to_frac(0.50)
    out["abs_time_to_75pct_cmax"] = time_to_frac(0.75)
    out["abs_lag_proxy_time_to_10pct_cmax"] = out["abs_time_to_10pct_cmax"]
    out["abs_rise_duration_10_to_90_proxy"] = time_to_frac(0.90) - out["abs_time_to_10pct_cmax"] if np.isfinite(out["abs_time_to_10pct_cmax"]) else np.nan
    out["abs_zero_like_proxy"] = int(np.isfinite(out.get("abs_linear_rise_r2", np.nan)) and out["abs_linear_rise_r2"] >= 0.90 and out["abs_n_before_tmax"] >= 3)
    out["abs_fo_like_proxy"] = int(np.isfinite(out.get("abs_log_rise_r2", np.nan)) and out["abs_log_rise_r2"] >= 0.90 and out["abs_n_before_tmax"] >= 3)
    out["abs_lag_like_proxy"] = int(np.isfinite(out["abs_lag_proxy_time_to_10pct_cmax"]) and out["abs_lag_proxy_time_to_10pct_cmax"] > 0.25)
    out["abs_transit_like_proxy"] = int(np.isfinite(out.get("abs_raw_curvature_quad", np.nan)) and abs(out["abs_raw_curvature_quad"]) > EPS and out["abs_n_before_tmax"] >= 4)

    # Post-Tmax piecewise log-linear features: 1 break, 2 breaks, 3 breaks = 2/3/4 segments.
    post = t >= tmax
    tp, yp = t[post], logc[post]
    out["elim_n_post_tmax"] = int(len(yp))
    out.update({f"post_{k}": v for k, v in _adjacent_slope_features(tp, yp).items()})

    fits = {}
    for nseg in range(1, max_segments_post_tmax + 1):
        fits[nseg] = _piecewise_loglin(tp, yp, nseg, min_points=min_points_segment)
        if fits[nseg] is not None:
            fit = fits[nseg]
            out[f"post_loglin_{nseg}seg_aic"] = fit["aic"]
            out[f"post_loglin_{nseg}seg_bic"] = fit["bic"]
            out[f"post_loglin_{nseg}seg_rss"] = fit["rss"]
            for j, s in enumerate(fit["slopes"], start=1):
                out[f"post_loglin_{nseg}seg_slope{j}"] = s
            for j, bt in enumerate(fit["breaks"], start=1):
                out[f"post_loglin_{nseg}seg_break{j}_time"] = bt
        else:
            out[f"post_loglin_{nseg}seg_aic"] = np.nan
            out[f"post_loglin_{nseg}seg_bic"] = np.nan
            out[f"post_loglin_{nseg}seg_rss"] = np.nan

    valid = {k: v for k, v in fits.items() if v is not None and np.isfinite(v["bic"])}
    if valid:
        best_n = min(valid, key=lambda k: valid[k]["bic"])
        best = valid[best_n]
        out["post_loglin_best_n_segments"] = int(best_n)
        out["post_loglin_best_n_breaks"] = int(best_n - 1)
        out["post_loglin_best_bic"] = float(best["bic"])
        out["post_loglin_best_aic"] = float(best["aic"])
        slopes = best["slopes"]
        out["post_loglin_terminal_slope"] = float(slopes[-1]) if slopes else np.nan
        out["post_loglin_early_decline_slope"] = float(slopes[0]) if slopes else np.nan
        out["post_loglin_slope_ratio_early_terminal"] = _safe_ratio(out["post_loglin_early_decline_slope"], out["post_loglin_terminal_slope"])
        out["post_loglin_terminal_half_life"] = math.log(2.0) / abs(out["post_loglin_terminal_slope"]) if np.isfinite(out["post_loglin_terminal_slope"]) and out["post_loglin_terminal_slope"] < 0 else np.nan
        for j, bt in enumerate(best.get("breaks", []), start=1):
            out[f"post_loglin_best_break{j}_time"] = float(bt)
        for a, b in [(1, 2), (2, 3), (3, 4), (1, 3), (1, 4)]:
            if a in valid and b in valid:
                out[f"post_loglin_delta_bic_{a}vs{b}seg"] = float(valid[a]["bic"] - valid[b]["bic"])
            else:
                out[f"post_loglin_delta_bic_{a}vs{b}seg"] = np.nan
        out["prof_supports_2cpt_proxy"] = int(np.isfinite(out.get("post_loglin_delta_bic_1vs2seg", np.nan)) and out["post_loglin_delta_bic_1vs2seg"] > 2.0)
        out["prof_supports_3phase_proxy"] = int(np.isfinite(out.get("post_loglin_delta_bic_2vs3seg", np.nan)) and out["post_loglin_delta_bic_2vs3seg"] > 2.0)
        out["prof_supports_4phase_proxy"] = int(np.isfinite(out.get("post_loglin_delta_bic_3vs4seg", np.nan)) and out["post_loglin_delta_bic_3vs4seg"] > 2.0)
    else:
        out["post_loglin_best_n_segments"] = np.nan
        out["post_loglin_best_n_breaks"] = np.nan

    return out


def _aggregate_subject_features(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    out: dict[str, float] = {"profile_n_subjects_used": int(len(df))}
    for col in df.columns:
        if col.startswith("profile_"):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        x = pd.to_numeric(df[col], errors="coerce")
        out[f"{col}_mean"] = float(x.mean(skipna=True)) if x.notna().any() else np.nan
        out[f"{col}_median"] = float(x.median(skipna=True)) if x.notna().any() else np.nan
        out[f"{col}_sd"] = float(x.std(skipna=True)) if x.notna().sum() >= 2 else 0.0 if x.notna().sum() == 1 else np.nan
        # For binary/proxy columns, mean is the prevalence; add max for any-subject signal.
        if col.endswith("_proxy") or col.endswith("_like_proxy"):
            out[f"{col}_any"] = float(x.max(skipna=True)) if x.notna().any() else np.nan
    return out


def extract_dataset_features(df: pd.DataFrame, min_points_segment: int = 3, max_segments_post_tmax: int = 4, per_subject: bool = True) -> dict[str, float]:
    time_col = _first_existing(df.columns, TIME_CANDIDATES)
    dv_col = _first_existing(df.columns, DV_CANDIDATES)
    if time_col is None or dv_col is None:
        return {"profile_feature_error": f"missing TIME/DV columns; cols={list(df.columns)[:20]}"}

    obs = df.copy()
    evid_col = _first_existing(obs.columns, EVID_CANDIDATES)
    if evid_col is not None:
        evid = pd.to_numeric(obs[evid_col], errors="coerce").fillna(0)
        obs = obs[evid == 0].copy()
    mdv_col = _first_existing(obs.columns, MDV_CANDIDATES)
    if mdv_col is not None:
        mdv = pd.to_numeric(obs[mdv_col], errors="coerce").fillna(0)
        obs = obs[mdv == 0].copy()

    if not per_subject:
        t = _num(obs[time_col])
        c = _num(obs[dv_col])
        feat = _extract_one_subject_profile(t, c, min_points_segment, max_segments_post_tmax)
        feat["profile_feature_error"] = ""
        return feat

    id_col = _first_existing(obs.columns, ID_CANDIDATES)
    if id_col is None:
        t = _num(obs[time_col])
        c = _num(obs[dv_col])
        feat = _extract_one_subject_profile(t, c, min_points_segment, max_segments_post_tmax)
        feat["profile_feature_error"] = ""
        return feat

    rows = []
    for _, g in obs.groupby(id_col):
        t = _num(g[time_col])
        c = _num(g[dv_col])
        if np.sum(np.isfinite(t) & np.isfinite(c) & (c > 0)) >= 3:
            rows.append(_extract_one_subject_profile(t, c, min_points_segment, max_segments_post_tmax))
    feat = _aggregate_subject_features(rows)
    feat["profile_feature_error"] = ""
    return feat


def _dataset_id_to_generated_filename(dataset_id: str) -> str:
    """Return the dataset filename used by run_nlme_knowledge_base.py.

    Important: only double underscores separate the semantic fields. Single
    underscores inside scenario names must be preserved. Example:
      truth__fo__1cpt__linear__S01_rich_single_absorption_dense__rep001
    becomes:
      truth--fo--1cpt--linear--S01_rich_single_absorption_dense--rep001.csv
    """
    return "--".join(str(dataset_id).split("__")) + ".csv"


def _build_dataset_file_index(search_roots: list[Path]) -> dict[str, Path]:
    """Index dataset CSVs by exact file name and stem under supplied roots.

    This is intentionally conservative: it only indexes files inside directories
    named 'datasets'. It fixes the common case where the knowledge-base CSVs
    were copied without raw dataset files, while another phase folder still
    contains the original datasets/*.csv.
    """
    index: dict[str, Path] = {}
    seen_roots: set[str] = set()
    for root in search_roots:
        root = Path(root)
        try:
            root = root.resolve()
        except Exception:
            pass
        key = str(root).lower()
        if key in seen_roots or not root.exists():
            continue
        seen_roots.add(key)
        # Direct datasets folder
        candidates = []
        if root.name.lower() == "datasets":
            candidates.append(root)
        direct = root / "datasets"
        if direct.exists():
            candidates.append(direct)
        # Recursive fallback under project root. Limit to folders named datasets.
        try:
            candidates.extend([p for p in root.rglob("datasets") if p.is_dir()])
        except Exception:
            pass
        for d in candidates:
            try:
                for f in d.glob("*.csv"):
                    index.setdefault(f.name, f)
                    index.setdefault(f.stem, f)
            except Exception:
                continue
    return index


def _resolve_dataset_path(kb: Path, manifest_row: pd.Series, dataset_index: dict[str, Path] | None = None) -> Path | None:
    # 1) Prefer explicit path-like columns if present. Some older manifests use
    # different names, so keep this intentionally broad.
    for col in [
        "dataset_file", "dataset_csv", "dataset_path", "data_file",
        "csv_file", "path", "file", "filename"
    ]:
        if col in manifest_row.index and pd.notna(manifest_row[col]):
            raw = str(manifest_row[col]).strip()
            if not raw:
                continue
            p = Path(raw)
            candidates = [p, kb / p, kb / "datasets" / p.name]
            for cand in candidates:
                if cand.exists():
                    return cand

    # 2) Reconstruct the exact generated filename from dataset_id.
    dataset_id = str(manifest_row.get("dataset_id", "")).strip()
    if dataset_id:
        exact = kb / "datasets" / _dataset_id_to_generated_filename(dataset_id)
        if exact.exists():
            return exact

        # 3) Conservative fallbacks. Do NOT replace single underscores, because
        # scenarios use them.
        patterns = [
            f"*{'--'.join(dataset_id.split('__'))}*.csv",
            f"*{dataset_id}*.csv",
        ]
        for pat in patterns:
            matches = list((kb / "datasets").glob(pat))
            if matches:
                return matches[0]

    # 4) Cross-KB/project-wide index fallback. Useful when kb-dir is a
    # CSV-only copy without datasets/*.csv.
    if dataset_id and dataset_index:
        fname = _dataset_id_to_generated_filename(dataset_id)
        for key in [fname, Path(fname).stem, dataset_id]:
            p = dataset_index.get(key)
            if p is not None and Path(p).exists():
                return Path(p)

    return None


def main():
    ap = argparse.ArgumentParser(description="Extract v0.7.8 log-linear profile features from simulated dataset CSVs.")
    ap.add_argument("--kb-dir", required=True, help="Knowledge-base directory containing dataset_manifest.csv and datasets/*.csv")
    ap.add_argument("--out", required=True, help="Output CSV with one row per dataset_id")
    ap.add_argument("--min-points-segment", type=int, default=3)
    ap.add_argument("--max-segments-post-tmax", type=int, default=4, help="4 segments = 3 post-Tmax breaks")
    ap.add_argument("--pooled", action="store_true", help="Use pooled data rather than per-subject aggregation")
    ap.add_argument("--dataset-search-root", action="append", default=[], help="Optional fallback root(s) to recursively search for datasets/*.csv when kb-dir is CSV-only. Can be repeated.")
    args = ap.parse_args()

    kb = Path(args.kb_dir)
    manifest_path = kb / "dataset_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    if "dataset_id" not in manifest.columns:
        raise ValueError("dataset_manifest.csv must contain dataset_id")

    search_roots = [kb] + [Path(x) for x in args.dataset_search_root]
    dataset_index = _build_dataset_file_index(search_roots)
    if dataset_index:
        print(f"Indexed {len(dataset_index)} dataset file keys from fallback roots")

    rows = []
    for _, r in manifest.iterrows():
        dataset_id = str(r["dataset_id"])
        path = _resolve_dataset_path(kb, r, dataset_index=dataset_index)
        if path is None or not path.exists():
            rows.append({"dataset_id": dataset_id, "profile_feature_error": "dataset_not_found"})
            continue
        try:
            df = pd.read_csv(path)
            feat = extract_dataset_features(
                df,
                min_points_segment=args.min_points_segment,
                max_segments_post_tmax=args.max_segments_post_tmax,
                per_subject=not args.pooled,
            )
            feat["dataset_id"] = dataset_id
            rows.append(feat)
        except Exception as e:
            rows.append({"dataset_id": dataset_id, "profile_feature_error": repr(e)})

    out = pd.DataFrame(rows)
    # Put dataset_id first.
    cols = ["dataset_id"] + [c for c in out.columns if c != "dataset_id"]
    out = out[cols]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    meta = {
        "version": "0.7.8.2-profile-loglinear-sequential",
        "kb_dir": str(kb),
        "n_datasets": int(len(out)),
        "n_features": int(out.shape[1] - 1),
        "min_points_segment": args.min_points_segment,
        "max_segments_post_tmax": args.max_segments_post_tmax,
        "pooled": bool(args.pooled),
        "dataset_search_root": [str(x) for x in args.dataset_search_root],
        "dataset_index_size": int(len(dataset_index)),
    }
    Path(str(args.out) + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {args.out} with shape {out.shape}")
    print(f"Wrote {args.out}.json")


if __name__ == "__main__":
    main()
