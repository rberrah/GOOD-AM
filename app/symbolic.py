"""Symbolic covariate discovery: the article's simulated scenarios, precomputed (demo/discovery).
Research use only (clinical_use=false)."""
from __future__ import annotations

import json
import statistics as stats
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

import ui

DATA = Path(__file__).resolve().parents[1] / "demo" / "discovery" / "discovery_results.json"
LIGHT, INK = "#CBD5E1", "#1F2937"


def page():
    st.header("Symbolic covariate discovery")
    if not DATA.is_file():
        st.info("The precomputed discovery results are not in this copy (demo/discovery).")
        return
    d = json.loads(DATA.read_text())
    st.markdown("When no predefined covariate function fits, GOOD AM can **propose one**. Neural networks learn "
                "the individual effects from the covariates, symbolic regression (PySR) turns them into explicit "
                "equations, and each equation is put back into the model and refitted. The BIC decides, with the "
                "equation's constants charged.")
    st.markdown('<div class="ga-steps">'
                '<div class="ga-step"><b>1 · Individual effects</b>The fitted model gives each subject a random '
                'effect on the parameter.</div>'
                '<div class="ga-step"><b>2 · Neural networks</b>An ensemble learns those effects from the '
                'covariates, out of fold.</div>'
                '<div class="ga-step"><b>3 · PySR</b>Symbolic regression approximates the networks with short '
                'equations (complexity ≤ 15).</div>'
                '<div class="ga-step"><b>4 · Re-insertion</b>Each equation re-enters the model, which is refitted; '
                'it must beat the best fixed form by more than 6 BIC points.</div></div>', unsafe_allow_html=True)
    st.caption(d.get("source", ""))

    sc = d["scenarios"]
    st.subheader("Eight simulated scenarios, 20 replicates each")
    fig = go.Figure()
    for i, s in enumerate(sc):
        n = len(s["delta_vs_fixed"])
        fig.add_trace(go.Scatter(x=[i + ((k % 5) - 2) * 0.07 for k in range(n)], y=s["delta_vs_fixed"],
                                 mode="markers", showlegend=False,
                                 marker=dict(color=[ui.ACCENT if ok else LIGHT for ok in s["success"]], size=7),
                                 hovertext=[f"{s['id']} · replicate {k + 1} · {'discovery' if ok else 'not retained'}"
                                            for k, ok in enumerate(s["success"])], hoverinfo="text+y"))
        if s["true_function_delta"]:
            fig.add_trace(go.Scatter(x=[i], y=[stats.median(s["true_function_delta"])], mode="markers",
                                     marker=dict(symbol="diamond", size=11, color=INK), name="true function (median)",
                                     showlegend=i == 1))
    fig.update_xaxes(tickvals=list(range(len(sc))), ticktext=[s["id"] for s in sc])
    fig.add_hline(y=-6, line_dash="dash", line_color="#94A3B8", annotation_text="discovery threshold (−6)")
    fig.update_layout(yaxis_title="ΔBIC: retained equation − best fixed form", xaxis_title="")
    st.plotly_chart(ui.fig_style(fig, 440), width="stretch")
    st.caption("Each dot is one replicate (green: a discovery; grey: not retained). Below −6 the equation beats every "
               "predefined form. Diamonds: what the true function itself would achieve, the ceiling.")

    rows = [{"Scenario": s["id"], "What is simulated": s["title"],
             "Discoveries": f"{s['n_success']}/{s['n_replicates']}",
             "Needed to pass": f"{s['pass_threshold']}/{s['n_replicates']}",
             "Median ΔBIC": f"{stats.median([x for x in s['delta_vs_fixed'] if x is not None]):.1f}"
             if any(x is not None for x in s["delta_vs_fixed"]) else "n/a"} for s in sc]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("F1a and F1c are controls: in F1a the true effect is already a predefined form, in F1c there is no "
               "effect; success there means not being fooled. F4b is a declared negative result.")

    st.subheader("One equation, against the truth")
    pick = st.selectbox("Scenario", [f"{s['id']} · {s['title']}" for s in sc], index=1)
    s = sc[[f"{x['id']} · {x['title']}" for x in sc].index(pick)]
    st.markdown(s["text"])
    ex = s.get("example")
    if not ex:
        st.info("No equation was retained in this scenario, as expected for a null control.")
        return
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.markdown(f"**Retained equation** ({ex['replicate']}, on {ex['parameter']}):")
        st.code(ex["equation"], language="text")
        st.markdown(f"**True function**: `{ex.get('true_form') or 'see the article'}`")
        ui.stats([("Correlation with the truth", f"{ex['r_with_true']:.3f}"),
                  ("Discoveries", f"{s['n_success']}/{s['n_replicates']}")])
    with b:
        fig = go.Figure(go.Scatter(x=ex["z_true_std"], y=ex["z_found_std"], mode="markers", name="subjects",
                                   marker=dict(color=ui.ACCENT, size=6, opacity=0.7)))
        lo = min(ex["z_true_std"] + ex["z_found_std"]) - 0.2
        hi = max(ex["z_true_std"] + ex["z_found_std"]) + 0.2
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="#94A3B8"),
                                 name="identity"))
        fig.update_layout(xaxis_title="true effect (standardised)", yaxis_title="equation (standardised)",
                          showlegend=False)
        st.plotly_chart(ui.fig_style(fig, 360), width="stretch")
    st.caption("Each point is a simulated subject. A discovered equation need not look like the true one: it must "
               "rank and scale the subjects the same way.")
