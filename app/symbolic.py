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

    st.subheader("Why 20 replicates, and why the results differ")
    st.markdown('<div class="ga-steps">'
                '<div class="ga-step"><b>🎲 One dataset, one possible study</b>Each replicate simulates 120 virtual '
                'patients drawn at random: their covariates, how each differs from the typical patient, and the '
                'measurement noise. The true covariate relationship is the same in every replicate; only chance '
                'differs.</div>'
                '<div class="ga-step"><b>🔁 Why repeat it 20 times</b>One success could be luck and one failure bad luck. '
                'Each scenario is simulated 20 times with different random seeds, and the whole method (model fit, '
                'networks, PySR, re-insertion) runs on each. The 20 replicates and the pass mark (14 of 20; 18 of 20 '
                'for the two controls) were written down before the runs.</div>'
                '<div class="ga-step"><b>🧩 Why the equations differ</b>With other patients and other noise the evidence '
                'differs, and symbolic regression searches a huge space of formulas. It can land on different formulas '
                'that rank the patients the same way, for instance a sum or a product of the same covariates. What is '
                'judged is the correlation with the true effect and the BIC gain, not the look of the formula. When '
                'the signal is weak (maturation to 9 years), the search can settle for weight alone, and that replicate '
                'fails.</div>'
                '<div class="ga-step"><b>✅ Confirmed on new data</b>Each retained equation is also refitted on the next '
                'replicate, an independent simulated study, to check that its gain holds outside the data it was '
                'found on.</div></div>', unsafe_allow_html=True)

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

    st.subheader("Scenario by scenario: every equation GOOD AM proposed")
    pick = st.selectbox("Scenario", [f"{s['id']} · {s['title']}" for s in sc], index=1)
    s = sc[[f"{x['id']} · {x['title']}" for x in sc].index(pick)]
    st.markdown(s["text"])
    reps = s.get("replicates") or []
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.markdown(f"**Simulated effect on {s.get('parameter') or '?'}**: `{s.get('true_form') or 'see the article'}`  \n"
                    f"**Covariates that act**: {', '.join(s.get('acting') or []) or 'none'}  \n"
                    f"**Decoys offered to the search**: {', '.join(s.get('decoys') or []) or 'none'}")
        tr = (f"{s['transfer_success']}/{s['transfer_done']}" if s.get("transfer_done") else "n/a")
        ui.stats([("Discoveries", f"{s['n_success']}/{s['n_replicates']}"),
                  ("Needed to pass", f"{s['pass_threshold']}/{s['n_replicates']}"),
                  ("Confirmed on new data", tr)])
    with b:
        used = {}
        for r in reps:
            for c in r.get("covariates_used") or []:
                used[c] = used.get(c, 0) + 1
        if used:
            names = sorted(used, key=lambda c: -used[c])
            fig = go.Figure(go.Bar(x=[used[c] for c in names], y=names, orientation="h",
                                   marker_color=[ui.ACCENT if c in (s.get("acting") or []) else LIGHT for c in names]))
            fig.update_layout(xaxis_title="equations using it (of 20)", yaxis=dict(autorange="reversed"))
            st.plotly_chart(ui.fig_style(fig, 260), width="stretch")
            st.caption("Green: covariates that really act. Grey: decoys.")
        else:
            st.info("No equation was proposed in any replicate.")

    def tick(v):
        return "✓" if v else "✗"

    def final(r):
        f = r.get("final_effect") or {}
        if f.get("kind") == "equation":
            rse = f" (RSE {f['rse_pct']:.0f} %)" if f.get("rse_pct") is not None else ""
            return f"the discovered equation · β = {f['beta']:.3g}{rse}"
        if f.get("kind") == "fixed":
            return (f"{f.get('covariate')} → {s.get('parameter')} ({f.get('shape')}) · β = {f['beta']:.3g}"
                    if f.get("beta") is not None else f"{f.get('covariate')} ({f.get('shape')})")
        return "no covariate"

    kinds = [(r.get("final_effect") or {}).get("kind") for r in reps]
    st.markdown(f"**Effect kept in the final model**: the discovered equation in **{kinds.count('equation')}**, a "
                f"predefined form in **{kinds.count('fixed')}**, no covariate in **{kinds.count('none')}** of the "
                f"{len(reps)} replicates.")
    table = [{"Replicate": r["replicate"].split("_")[-1],
              "Equation proposed by GOOD AM": r.get("equation") or f"none: {r.get('stopped', '')}",
              "Covariates": ", ".join(r.get("covariates_used") or []),
              "Complexity": r.get("complexity"),
              "ΔBIC vs best fixed form": None if r.get("delta_vs_fixed") is None else round(r["delta_vs_fixed"], 1),
              "r with truth": None if r.get("r_with_true") is None else round(r["r_with_true"], 3),
              "Effect kept in the final model": final(r),
              "Discovery": tick(r["success"]),
              "Confirmed on new data": "–" if not r.get("transfer") else tick(r["transfer"]["success"])}
             for r in reps]
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Effect kept: GOOD AM keeps the equation when it beats the best predefined form by more than 6 BIC "
               "points, otherwise that predefined form if it improves on no covariate. Discovery: ΔBIC below −6 and r ≥ 0.9. Confirmed on new data: the same equation, refitted on the next "
               "independently simulated replicate, still beats the best fixed form there.")

    with_eq = [r for r in reps if r.get("equation")]
    if not with_eq:
        return
    st.markdown("**Look at one replicate**")
    k = st.select_slider("Replicate", options=[r["replicate"].split("_")[-1] for r in with_eq])
    r = next(x for x in with_eq if x["replicate"].split("_")[-1] == k)
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.latex(r"z = " + (r.get("latex") or r["equation"]))
        ui.stats([("ΔBIC vs best fixed form", f"{r['delta_vs_fixed']:.1f}" if r.get("delta_vs_fixed") is not None else "n/a"),
                  ("r with truth", f"{r['r_with_true']:.3f}" if r.get("r_with_true") is not None else "n/a"),
                  ("Discovery", "yes" if r["success"] else "no")])
        st.markdown(f"**Effect kept in the final model**: {final(r)}")
        st.caption(f"The model uses {s.get('parameter') or 'the parameter'}_i = θ · exp(β · z), with z the "
                   "equation above, standardised; β and θ are refitted.")
    with c2:
        if r.get("z_true_std"):
            fig = go.Figure(go.Scatter(x=r["z_true_std"], y=r["z_found_std"], mode="markers",
                                       marker=dict(color=ui.ACCENT, size=6, opacity=0.7)))
            lo = min(r["z_true_std"] + r["z_found_std"]) - 0.2
            hi = max(r["z_true_std"] + r["z_found_std"]) + 0.2
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="#94A3B8")))
            fig.update_layout(xaxis_title="true effect (standardised)", yaxis_title="equation (standardised)",
                              showlegend=False)
            st.plotly_chart(ui.fig_style(fig, 320), width="stretch")
            st.caption("Each point is a simulated subject: an equation need not look like the true one, it must "
                       "rank and scale the subjects the same way.")
