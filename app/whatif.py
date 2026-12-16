"""'What if?': the final model's typical concentration curve, recomputed as the user moves the covariates.
Teaching aid only: one-compartment oral models with linear elimination. Research use only (clinical_use=false)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui


def _z(tr: dict, x: float):
    kind = (tr or {}).get("kind")
    if kind == "log_ratio" and tr.get("reference") and x > 0:
        return math.log(x / tr["reference"])
    if kind in ("zscore", "linear") and tr.get("scale"):
        return (x - (tr.get("center") or 0.0)) / tr["scale"]
    if kind in ("binary", "categorical", "indicator"):
        return x
    return None


def _curve(t, dose, ka, cl, v, tlag=0.0):
    k = cl / v
    tt = np.clip(t - tlag, 0, None)
    if abs(ka - k) < 1e-9:
        return dose / v * k * tt * np.exp(-k * tt)
    return dose * ka / (v * (ka - k)) * (np.exp(-k * tt) - np.exp(-ka * tt))


def render(run: Path):
    man = run / "out" / "PIPE_V2_B_MODEL_MANIFEST.json"
    if not man.is_file():
        return
    m = json.loads(man.read_text())["models"][0]
    p = ui.parse_structure(m.get("structural_model") or "")
    theta = {q["parameter"]: q["theta"] for q in m.get("parameters", []) if q.get("theta") is not None}
    st.subheader("What if? Move a covariate")
    if p["ncmt"] != 1 or p["mm"] or p["absorption"] not in ("first", "lag") or not {"KA", "CL", "V"} <= set(theta):
        st.caption("This teaching view covers one-compartment oral models with linear elimination only.")
        return
    data = pd.read_csv(run / "data.csv")
    dose = float(data.loc[data["AMT"] > 0, "AMT"].median())
    tmax = float(data["TIME"].max())
    effects = [e for e in m.get("covariate_effects", []) if e.get("beta") is not None]
    if not effects:
        st.caption("No covariate was retained, so every subject gets the same typical curve.")
    values = {}
    cols = st.columns(max(1, len({e['raw_covariate'] for e in effects})))
    for col, cov in zip(cols, dict.fromkeys(e["raw_covariate"] for e in effects)):
        x = pd.to_numeric(data[cov], errors="coerce").dropna() if cov in data else pd.Series(dtype=float)
        if x.nunique() <= 2:
            values[cov] = float(col.select_slider(cov, options=sorted(x.unique().tolist()) or [0.0, 1.0]))
        else:
            lo, hi, med = float(x.min()), float(x.max()), float(x.median())
            values[cov] = col.slider(cov, lo, hi, med, step=(hi - lo) / 50 or 1.0)
    def params(vals):
        q = dict(theta)
        for e in effects:
            z = _z(e.get("transformation"), vals.get(e["raw_covariate"], float("nan")))
            if z is not None and e.get("parameter") in q:
                q[e["parameter"]] *= math.exp(e["beta"] * z)
        return q
    ref = {c: float(pd.to_numeric(data[c], errors="coerce").median()) for c in values}
    t = np.linspace(0, tmax, 300)
    fig = go.Figure()
    for name, vals, style in (("typical subject (median covariates)", ref, dict(color="#94A3B8", dash="dash")),
                              ("your choice", values, dict(color=ui.ACCENT, width=3))):
        q = params(vals)
        fig.add_trace(go.Scatter(x=t, y=_curve(t, dose, q["KA"], q["CL"], q["V"], q.get("TLAG", 0.0)), mode="lines",
                                 name=name, line=style))
    fig.update_layout(xaxis_title="time (h)", yaxis_title="concentration (typical, no random effect)")
    st.plotly_chart(ui.fig_style(fig, 360), width="stretch")
    q = params(values)
    ui.stats([(k, f"{q[k]:.3g}") for k in ("KA", "CL", "V", "TLAG") if k in q])
    st.caption(f"Single dose of {dose:g} (the median dose of the data), typical parameters of the final model, each "
               "multiplied by exp(β·z) for the covariates retained. A teaching view: no between-subject variability, "
               "not a dosing tool.")
