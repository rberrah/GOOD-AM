"""Build history: how a run built its model, stage by stage, from the files the engine wrote.
Research use only (clinical_use=false)."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine_messages as em
import goodam_core as gc
import ui

GREY, LIGHT = "#94A3B8", "#CBD5E1"


def _csv(out: Path, name: str) -> pd.DataFrame:
    p = out / name
    return pd.read_csv(p) if p.is_file() else pd.DataFrame()


def _bars(labels, values, colors, hover, xtitle, height=None, vline=None, vtext=""):
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                           hovertext=hover, hoverinfo="text+x"))
    fig.update_layout(xaxis_title=xtitle, yaxis=dict(autorange="reversed"), showlegend=False)
    if vline is not None:
        fig.add_vline(x=vline, line_dash="dash", line_color=GREY, annotation_text=vtext)
    st.plotly_chart(ui.fig_style(fig, height or max(220, 46 * len(labels) + 80)), width="stretch")


def _outcomes(run: Path) -> dict:
    """The last engine summary line of each stage, in English."""
    out = {}
    for ln in gc.stage_lines(run / "run.log"):
        m = re.match(r"^\[(M\d+)\]", ln)
        if m:
            t = em.translate_line(ln)
            out[m.group(1)] = t["english"] if t["known"] else ln
    return out


def _timeline(run: Path, done: set):
    oc = _outcomes(run)
    cells = []
    for sid, title, expl in gc.STAGES:
        txt = oc.get(sid, "").split(":", 1)[-1].strip() or ("done" if sid in done else "not reached")
        colour = ui.ACCENT if sid in done else LIGHT
        cells.append(f'<div class="ga-step" style="border-left-color:{colour}"><b>{sid} · {html.escape(title)}</b>'
                     f'<span class="ga-sub">{html.escape(txt[:140])}</span></div>')
    st.markdown('<div class="ga-steps">' + "".join(cells) + "</div>", unsafe_allow_html=True)


def _bic_path(run: Path, cand: pd.DataFrame, m7: pd.DataFrame):
    p = run / "run.log"
    log = p.read_text(errors="replace") if p.is_file() else ""
    pts = []
    if len(cand) and "bic" in cand:
        first = cand.iloc[0]
        pts.append(("start", f"start: {first['model']}", first["bic"]))
        m = re.search(r"^\[M2\] structure = (\S+)", log, re.M)
        row = cand[cand["model"] == m.group(1)] if m else cand.iloc[0:0]
        if len(row):
            pts.append(("M2", f"structure: {m.group(1)}", row["bic"].iloc[0]))
    for sid, label, rx in (("M3", "covariates", r"^\[M3\] covariables retenues = \d+ · BIC = (\S+)"),
                           ("M6", "covariate shapes", r"^\[M6\] formes covariables retenues = \d+ · BIC = (\S+)"),
                           ("M5", "residual error", r"^\[M5\] erreur résiduelle = \S+ · BIC = (\S+)")):
        f = re.findall(rx, log, re.M)
        if f:
            pts.append((sid, label, float(f[0])))
    if len(m7) and "courante" in m7:
        cur = m7[m7["courante"].astype(str).str.lower() == "true"]
        if len(cur):
            pts.append(("M7", "final re-check", cur["bic"].iloc[0]))
    pts = [p for p in pts if pd.notna(p[2])]
    if len(pts) < 2:
        return
    fig = go.Figure(go.Scatter(x=[f"{s} · {lab}" for s, lab, _ in pts], y=[b for *_, b in pts],
                               mode="lines+markers+text", text=[f"{b:.1f}" for *_, b in pts],
                               textposition="top center", line=dict(color=ui.ACCENT, width=2)))
    fig.update_layout(yaxis_title="BIC (lower is better)", xaxis_title="")
    st.plotly_chart(ui.fig_style(fig, 340), width="stretch")
    st.caption(f"From {pts[0][2]:.1f} to {pts[-1][2]:.1f}: each step keeps a change only if the BIC improves "
               "enough for the parameters it adds.")


def _convergence(out: Path):
    t = _csv(out, "M9_trajectoire_saem.csv")
    th = [c for c in t.columns if c.startswith("theta_")]
    if len(t) < 3 or not th:
        return
    st.subheader("How the estimates converged")
    rel = t[th].apply(pd.to_numeric, errors="coerce") / pd.to_numeric(t[th].iloc[-1], errors="coerce")
    it = t["iter"]
    def lines(k):
        return [go.Scatter(x=it[:k + 1], y=rel[c][:k + 1], mode="lines+markers", name=c[6:]) for c in th]
    fig = go.Figure(data=lines(0), frames=[go.Frame(data=lines(k), name=str(k)) for k in range(len(t))])
    lo, hi = float(rel.min().min()), float(rel.max().max())
    fig.update_layout(xaxis=dict(range=[float(it.min()), float(it.max())], title="SAEM iteration"),
                      yaxis=dict(range=[lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)], title="estimate ÷ final value"),
                      updatemenus=[dict(type="buttons", x=0, y=1.18, xanchor="left", showactive=False,
                                        buttons=[dict(label="▶ Play", method="animate",
                                                      args=[None, {"frame": {"duration": 450, "redraw": True},
                                                                   "fromcurrent": True, "transition": {"duration": 0}}])])])
    st.plotly_chart(ui.fig_style(fig, 380), width="stretch")
    st.caption("Press Play. Each line is a typical parameter divided by its final value: the stochastic algorithm "
               "(SAEM) first explores, then settles at 1 as the estimates stabilise.")


def render(run: Path, done: set):
    out = run / "out"
    state = gc.read_json(out / "model_state.json") or {}
    cand, m3, m4 = _csv(out, "M2_candidates.csv"), _csv(out, "M3_covariates.csv"), _csv(out, "M4_iiv_iov.csv")
    m5, m7 = _csv(out, "M5_residual_error.csv"), _csv(out, "M7_structure_recheck_pass2.csv")
    if not len(m7):
        m7 = _csv(out, "M7_structure_recheck_pass1.csv")

    st.subheader("The eleven stages")
    _timeline(run, done)
    st.subheader("BIC as the model was built")
    _bic_path(run, cand, m7)
    _convergence(out)

    final = state.get("structure", "")
    if len(cand):
        st.subheader("1 · Which structure?")
        st.markdown(f"GOOD AM fitted **{len(cand)}** of the 16 candidate structures, in the order a trained "
                    f"classifier proposed, and kept **{html.escape(ui.describe_structure(final).lower())}**.")
        c = cand.copy()
        c["bic"] = pd.to_numeric(c["bic"], errors="coerce")
        c = c.dropna(subset=["bic"]).sort_values("bic")
        adm = c.get("admissible", pd.Series([True] * len(c))).astype(str).str.lower() == "true"
        colors = [ui.ACCENT if m == final else (GREY if a else LIGHT) for m, a in zip(c["model"], adm)]
        hover = [f"{ui.describe_structure(m)}<br>{s}" + (f"<br>not admissible: {mo}" if not a and isinstance(mo, str) else "")
                 for m, s, a, mo in zip(c["model"], c["status"], adm, c.get("motifs", [""] * len(c)))]
        _bars(list(c["model"]), list(c["bic"]), colors, hover, "BIC (lower is better)")
        st.caption("Green: the structure kept. Grey: admissible candidates. Light: candidates whose estimates were "
                   "too imprecise to be admissible (hover for the reason).")

    if len(m3):
        st.subheader("2 · Which covariates?")
        kept = {(c.get("covariate"), c.get("parameter")) for c in state.get("covariates") or []}
        d = m3.drop_duplicates("effect", keep="last").copy()
        d["gain"] = pd.to_numeric(d["delta_bic_vs_current"], errors="coerce")
        d = d.dropna(subset=["gain"]).sort_values("gain", ascending=False)
        is_kept = [(cv, p) in kept for cv, p in zip(d["covariate"], d["parameter"])]
        st.markdown(f"**{len(d)}** covariate effect(s) were proposed; **{sum(is_kept)}** kept: "
                    + (", ".join(f"**{e}**" for e, k in zip(d["effect"], is_kept) if k) or "none") + ".")
        _bars([e.replace("->", " → ") for e in d["effect"]], list(d["gain"]),
              [ui.ACCENT if k else LIGHT for k in is_kept],
              [f"{dec} · β = {b}" for dec, b in zip(d["decision"], d.get("beta", [""] * len(d)))],
              "BIC improvement brought by the effect", vline=2, vtext="entry threshold")
        st.caption("An effect enters when it improves the BIC by more than 2, and leaves in the backward step "
                   "when removing it costs less than 1.")

    if len(m4) or len(m5):
        st.subheader("3 · Variability and residual error")
        a, b = st.columns(2, gap="large")
        with a:
            drops = m4[m4["decision_type"] == "iiv_drop"].copy() if len(m4) else pd.DataFrame()
            if len(drops):
                drops["cost"] = pd.to_numeric(drops["delta_bic_vs_current"], errors="coerce")
                st.markdown("**Between-subject variability**: cost of removing it, per parameter")
                _bars(list(drops["candidate"]), list(drops["cost"]),
                      [ui.ACCENT if x > 0 else LIGHT for x in drops["cost"]], list(drops["status"]),
                      "BIC lost if removed", height=240)
                st.caption("Positive: the variability is needed and is kept.")
            else:
                st.markdown("**Between-subject variability**: kept as fitted.")
        with b:
            if len(m5):
                e = m5.copy()
                e["bic"] = pd.to_numeric(e["bic"], errors="coerce")
                chosen = state.get("residual_error", "")
                st.markdown(f"**Residual error**: **{html.escape(str(chosen))}** kept")
                _bars(list(e["residual_error"]), list(e["bic"]),
                      [ui.ACCENT if r == chosen else GREY for r in e["residual_error"]], list(e["status"]),
                      "BIC (lower is better)", height=240)

    if len(m7):
        st.subheader("4 · Final re-check of the structure")
        alt = m7[m7["courante"].astype(str).str.lower() != "true"].copy()
        alt["gap"] = -pd.to_numeric(alt["gain_vs_courante"], errors="coerce")
        alt = alt.dropna(subset=["gap"]).sort_values("gap")
        if len(alt):
            st.markdown(f"With its covariates in place, the structure was compared again with {len(alt)} "
                        f"alternatives. The closest one is worse by **{alt['gap'].iloc[0]:.1f}** BIC points.")
            _bars(list(alt["structure"]), list(alt["gap"]), [GREY] * len(alt),
                  [ui.describe_structure(s) for s in alt["structure"]], "BIC points worse than the structure kept")

    with st.expander("Every stage report from the engine"):
        for ln in gc.stage_lines(run / "run.log"):
            t = em.translate_line(ln)
            st.text(t["english"] if t["known"] else f"[untranslated] {t['original']}")
    with st.expander("Raw decision trail (JSON)"):
        st.code(json.dumps([{k: h.get(k) for k in ("stage", "basis", "decision")} for h in state.get("history") or []],
                           ensure_ascii=False, indent=1), language="json")
