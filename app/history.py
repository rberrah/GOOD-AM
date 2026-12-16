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


ORDER = ["M0", "M1", "M2", "M3", "M6", "M4", "M5", "M7", "M8", "M9", "M10"]
ICON = {"M0": "🧪", "M1": "🧭", "M2": "🏗️", "M3": "👥", "M6": "〰️", "M4": "🎲", "M5": "🎯", "M7": "🔁", "M8": "🔎",
        "M9": "✅", "M10": "📦"}
TITLE = {sid: t for sid, t, _ in gc.STAGES}


def _f(x, nd=1):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "?"


def _story(run: Path, state: dict, cand, m3, m4, m5, m7) -> dict:
    """One (choice, why) per stage, in plain words, from the files the engine wrote."""
    p = run / "run.log"
    log = p.read_text(errors="replace") if p.is_file() else ""
    def D(name):
        d = ui.describe_structure(name)
        return d[:1].lower() + d[1:]
    out = {}
    hist = state.get("history") or []
    m0 = ((hist[0].get("details") or {}).get("structure") if hist else "") or (cand["model"].iloc[0] if len(cand) else "")
    out["M0"] = (f"Started from a simple model: {D(m0)}.",
                 f"A simple fit first checks the data ({state.get('n_subjects', '?')} subjects, {state.get('n_obs', '?')} "
                 "concentrations) and gives starting values for everything that follows.")
    head = re.search(r"tête = (\S+)", log)
    out["M1"] = (f"Ranked the 16 possible structures; first in line: {D(head.group(1))}." if head else
                 "Ranked the 16 possible structures.",
                 "A classifier trained on thousands of simulated datasets reads the shape of the curves (the rise, the "
                 "peak, the terminal slope) so that the most likely structures are fitted first.")
    m2 = re.search(r"^\[M2\] structure = (\S+) · base = (\S+)", log, re.M)
    if m2 and len(cand):
        c = cand.assign(bic=pd.to_numeric(cand["bic"], errors="coerce")).dropna(subset=["bic"])
        chosen = c[c["model"] == m2.group(1)]
        others = c[c["model"] != m2.group(1)].sort_values("bic")
        gap = (f" The next best was {_f(others['bic'].iloc[0] - chosen['bic'].iloc[0])} BIC points worse."
               if len(chosen) and len(others) else "")
        why_adj = {"adjudicator_agrees_bic": " A second classifier, trained on fit diagnostics, agreed.",
                   "bic_adjudicator_overruled": " A second classifier preferred another structure, but that one was "
                                                "more than 10 BIC points worse, so the BIC choice held.",
                   "adjudicator": " Two structures were within 10 BIC points; a second classifier broke the tie."
                   }.get(m2.group(2), "")
        out["M2"] = (f"Chose {D(m2.group(1))}.",
                     f"{len(cand)} structures were fitted in that order. This one gave the best balance between fit and "
                     f"simplicity (the lowest BIC).{gap}{why_adj}")
    if len(m3):
        m3 = m3.assign(gain=pd.to_numeric(m3["delta_bic_vs_current"], errors="coerce"))
        best_gain = m3.groupby("effect")["gain"].max()
        d = m3.drop_duplicates("effect", keep="last")
        kept, notes = [], []
        for _, r in d.iterrows():
            gv = best_gain.get(r["effect"])
            g, dec, e = _f(gv), str(r.get("decision", "")), str(r["effect"]).replace("->", " → ")
            if "REMOVED" in dec:
                notes.append(f"{e} was dropped (worth only {g} BIC points)")
            elif "KEPT" in dec or "SELECTED" in dec:
                kept.append(e)
                notes.append(f"{e} improves the BIC by {g} points" if pd.notna(gv) else f"{e} was kept")
            else:
                notes.append(f"{e} was not kept ({g} points)")
        out["M3"] = ((f"Kept {', '.join(kept)}." if kept else "Kept no covariate."),
                     f"{len(d)} covariate effect(s) were proposed from how the individual parameters vary with the "
                     "covariates, then fitted one by one: " + "; ".join(notes) + ". An effect must earn more than 2 BIC "
                     "points to enter.")
    if "[M6] ⛔ LIGNE 8" in log:
        out["M6"] = ("Kept the covariate shapes from M3 unchanged.",
                     "Other shapes (power, Emax, …) were tried, but fitted together they did not beat the model received "
                     "from M3, so nothing was changed.")
    else:
        tr = _csv(run / "out", "M6_covariate_shapes_trace.csv")
        added = tr[tr["action"] == "add"] if len(tr) and "action" in tr else pd.DataFrame()
        if len(added):
            eff = ", ".join(str(x).replace("->", " → ").replace(":", " (") + ")" for x in added["effect"])
            out["M6"] = (f"Added {eff}.",
                         "Besides testing other shapes (power, Emax) for the effects already kept, this stage can add an "
                         "effect that only shows with a non-linear shape; here it improved the BIC by "
                         f"{_f(pd.to_numeric(added['bic_gain'], errors='coerce').max())} points (more than 2).")
        else:
            out["M6"] = ("Kept the covariate shapes from M3.",
                         "Each retained effect is tried with other shapes (linear, power, Emax); none fitted better.")
    if len(m4):
        base = m4[m4["decision_type"] == "iiv_baseline"]
        drops = m4[m4["decision_type"] == "iiv_drop"]
        n = int(base["n_iiv_active"].iloc[0]) if len(base) else "?"
        costs = "; ".join(f"removing it on {r['candidate']} would cost {_f(r['delta_bic_vs_current'])} points"
                          for _, r in drops.iterrows())
        out["M4"] = (f"Kept between-subject variability on {n} parameter(s).",
                     "Each patient differs from the typical patient; the model keeps a random effect only where it is "
                     "worth it" + (f": {costs}." if costs else "."))
    if len(m5):
        chosen = state.get("residual_error", "?")
        none_ok = "AUCUN MODÈLE D'ERREUR RÉSIDUELLE ADMISSIBLE" in log
        out["M5"] = (f"Residual error: {chosen}.",
                     "The residual error describes the scatter left around each patient's curve (constant, proportional "
                     "to the concentration, or both). " + ("No candidate met the precision rules, so the model in place "
                     "was kept by default." if none_ok else "This model gave the lowest BIC."))
    if len(m7):
        alt = m7[m7["courante"].astype(str).str.lower() != "true"]
        gaps = -pd.to_numeric(alt["gain_vs_courante"], errors="coerce")
        prec = re.findall(r"^\[M7/précision\] RETIRE (\S+) \(RSE ([\d.]+) %\)", log, re.M)
        extra = "".join(f" {e.replace('->', ' → ')} was then removed: its estimate was too imprecise (RSE {r} %)."
                        for e, r in prec)
        out["M7"] = ("Structure confirmed." if len(gaps.dropna()) else "Structure re-checked.",
                     (f"With the covariates in place, {len(alt)} alternative structures were fitted again; the closest "
                      f"was still {_f(gaps.min())} BIC points worse." if len(gaps.dropna()) else "") + extra)
    m8 = re.search(r"^\[M8\] diagnostic flux = (\S+)", log, re.M)
    if m8:
        out["M8"] = ({"no_signal": "No pattern left in the residuals.",
                      "linear_signal": "A small linear trend was left in the residuals.",
                      "nonlinear_signal": "A nonlinear pattern was left in the residuals."}.get(m8.group(1), m8.group(1)),
                     "A small neural network looks for structure the model missed. It is a diagnostic only: nothing is "
                     "changed here; a saturable alternative is tested by the re-check (M7).")
    m9 = re.search(r"^\[M9\] vérification = (\S+) · (\d+) échec\(s\), (\d+) avertissement", log, re.M)
    if m9:
        out["M9"] = (f"Final checks: {m9.group(1)} ({m9.group(2)} failure(s), {m9.group(3)} warning(s)).",
                     "Diagnostics, parameter precision and a visual predictive check are verified on the final model.")
    if "[M10]" in log:
        out["M10"] = ("Model exported.", "The final model is written with its full decision trail, so every choice "
                      "above can be traced.")
    return out


def _timeline(run: Path, done: set, story: dict):
    cards = []
    for k, sid in enumerate(ORDER):
        choice, why = story.get(sid, ("done" if sid in done else "not reached", ""))
        cards.append(f'<div class="ga-node" style="animation-delay:{0.07 * k:.2f}s"><div class="ga-dot">{ICON[sid]}</div>'
                     f'<div class="ga-body"><div class="ga-tag">{sid} · {html.escape(TITLE.get(sid, ""))}</div>'
                     f'<div class="ga-choice">{html.escape(choice)}</div><div class="ga-why">{html.escape(why)}</div>'
                     "</div></div>")
    st.markdown('<div class="ga-tl">' + "".join(cards) + "</div>", unsafe_allow_html=True)
    st.caption("Stages in the order they ran: covariate shapes (M6) come right after the covariates (M3).")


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

    st.subheader("The eleven stages: what was chosen, and why")
    _timeline(run, done, _story(run, state, cand, m3, m4, m5, m7))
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
