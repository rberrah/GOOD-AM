"""Look and feel of the GOOD AM interface: style, model card, compartment diagram. No engine logic here.
Research use only (clinical_use=false)."""
from __future__ import annotations

import html

import streamlit as st

ACCENT = "#0F766E"
INK = "#1F2937"
MUTED = "#64748B"

_CSS = f"""
<style>
.block-container {{max-width: 1180px; padding-top: 2.2rem;}}
h1, h2, h3 {{letter-spacing: -0.01em; color: {INK};}}
h1 {{font-weight: 700;}}
h3 {{margin-top: 1.6rem;}}
.ga-badge {{display: inline-block; font-size: 0.78rem; color: #92400E; background: #FEF3C7;
  border-radius: 999px; padding: 0.15rem 0.7rem; margin-bottom: 0.8rem;}}
.ga-hero {{padding: 1.6rem 1.8rem; border-radius: 16px; background: linear-gradient(135deg, #F0FDFA, #F8FAFC);
  border: 1px solid #E2E8F0; margin-bottom: 1.4rem;}}
.ga-hero h1 {{margin: 0 0 0.4rem 0; font-size: 2.1rem;}}
.ga-hero p {{color: {MUTED}; font-size: 1.05rem; margin: 0;}}
.ga-card {{border: 1px solid #E2E8F0; border-radius: 14px; padding: 1.1rem 1.2rem; background: #FFFFFF;}}
.ga-stats {{display: flex; gap: 0.8rem; flex-wrap: wrap; margin: 0.4rem 0 0.2rem 0;}}
.ga-stat {{flex: 1 1 140px; border: 1px solid #E2E8F0; border-radius: 12px; padding: 0.7rem 0.9rem; background: #F8FAFC;}}
.ga-stat .k {{font-size: 0.78rem; color: {MUTED}; text-transform: uppercase; letter-spacing: 0.04em;}}
.ga-stat .v {{font-size: 1.15rem; font-weight: 600; color: {INK}; margin-top: 0.15rem;}}
.ga-model {{font-size: 1.25rem; font-weight: 600; color: {INK};}}
.ga-sub {{color: {MUTED}; font-size: 0.92rem;}}
.ga-steps {{display: flex; gap: 0.6rem; flex-wrap: wrap;}}
.ga-step {{flex: 1 1 160px; border-left: 3px solid {ACCENT}; background: #F8FAFC; border-radius: 8px;
  padding: 0.6rem 0.8rem; font-size: 0.9rem; color: {INK};}}
.ga-step b {{display: block; margin-bottom: 0.15rem;}}
.ga-tl {{position: relative; margin: 0.6rem 0 0.4rem 0; padding-left: 0.2rem;}}
.ga-tl:before {{content: ""; position: absolute; left: 1.35rem; top: 0.4rem; bottom: 0.4rem; width: 2px; background: #E2E8F0;}}
.ga-node {{display: flex; gap: 0.9rem; margin-bottom: 0.7rem; opacity: 0; animation: ga-in 0.45s ease forwards;}}
.ga-dot {{flex: 0 0 2.3rem; height: 2.3rem; border-radius: 50%; background: #F0FDFA; border: 2px solid {ACCENT};
  display: flex; align-items: center; justify-content: center; font-size: 1.05rem; z-index: 1;}}
.ga-body {{flex: 1; border: 1px solid #E2E8F0; border-radius: 12px; padding: 0.6rem 0.9rem; background: #FFFFFF;}}
.ga-tag {{font-size: 0.75rem; color: {MUTED}; text-transform: uppercase; letter-spacing: 0.04em;}}
.ga-choice {{font-weight: 600; color: {INK}; margin: 0.1rem 0 0.2rem 0;}}
.ga-why {{color: #334155; font-size: 0.92rem;}}
@keyframes ga-in {{from {{opacity: 0; transform: translateY(6px);}} to {{opacity: 1; transform: none;}}}}
</style>
"""


def style():
    st.markdown(_CSS, unsafe_allow_html=True)


def disclaimer(text: str):
    """Always shown, but as a slim badge rather than a full-width alert."""
    st.markdown(f'<span class="ga-badge">⚠ {html.escape(text)}</span>', unsafe_allow_html=True)


def parse_structure(name: str) -> dict:
    """Read an engine structure name (e.g. 2cmt_transit_mm_Ffix) into its parts."""
    t = (name or "").lower().split("_")
    ncmt = int(t[0][0]) if t and t[0][:1].isdigit() else 1
    absorption = next((a for a in ("iv", "lag", "transit", "zero", "fo", "oral") if a in t), "oral")
    absorption = "first" if absorption in ("fo", "oral") else absorption
    return {"ncmt": ncmt, "absorption": absorption, "mm": "mm" in t}


def describe_structure(name: str) -> str:
    p = parse_structure(name)
    cmt = {1: "One compartment", 2: "Two compartments", 3: "Three compartments"}.get(p["ncmt"], f"{p['ncmt']} compartments")
    absn = {"iv": "intravenous dosing", "lag": "first-order absorption after a lag time",
            "transit": "absorption through a transit chain", "zero": "zero-order absorption",
            "first": "first-order absorption"}[p["absorption"]]
    elim = "saturable (Michaelis-Menten) elimination" if p["mm"] else "linear elimination"
    return f"{cmt} · {absn} · {elim}"


def model_svg(name: str) -> str:
    """A small compartment diagram drawn from the structure name."""
    p = parse_structure(name)
    box = f'fill="#E6F4F1" stroke="{ACCENT}" stroke-width="1.5" rx="10"'
    txt = f'font-family="sans-serif" fill="{INK}" text-anchor="middle"'
    lab = f'font-family="sans-serif" fill="{MUTED}" font-size="12" text-anchor="middle"'
    arr = 'stroke="#475569" stroke-width="1.6" marker-end="url(#a)"'
    s = ['<svg viewBox="0 0 560 190" width="100%" style="max-width:560px" xmlns="http://www.w3.org/2000/svg">',
         '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         '<path d="M0,0 L10,5 L0,10 z" fill="#475569"/></marker></defs>']
    cx = 200                                                   # central compartment, left edge
    if p["absorption"] == "iv":
        s.append(f'<line x1="{cx + 65}" y1="8" x2="{cx + 65}" y2="48" {arr}/>')
        s.append(f'<text x="{cx + 140}" y="26" {lab}>intravenous dose</text>')
    else:
        s.append(f'<rect x="10" y="55" width="110" height="60" {box}/>')
        s.append(f'<text x="65" y="90" {txt} font-size="14">Depot</text>')
        if p["absorption"] == "transit":
            for x in (140, 158, 176):
                s.append(f'<circle cx="{x}" cy="85" r="6" fill="#FFFFFF" stroke="{ACCENT}"/>')
            s.append(f'<line x1="183" y1="85" x2="{cx - 2}" y2="85" {arr}/>')
            s.append(f'<text x="160" y="70" {lab}>transit</text>')
        else:
            dash = ' stroke-dasharray="5,4"' if p["absorption"] == "lag" else ""
            s.append(f'<line x1="122" y1="85" x2="{cx - 2}" y2="85" {arr}{dash}/>')
            s.append(f'<text x="160" y="72" {lab}>' + {"lag": "lag, then ka", "zero": "zero order"}.get(
                p["absorption"], "ka") + '</text>')
    s.append(f'<rect x="{cx}" y="50" width="130" height="70" {box}/>')
    s.append(f'<text x="{cx + 65}" y="82" {txt} font-size="14">Central</text>')
    s.append(f'<text x="{cx + 65}" y="100" {lab}>V</text>')
    if p["ncmt"] >= 2:
        s.append(f'<rect x="420" y="50" width="130" height="70" {box}/>')
        s.append(f'<text x="485" y="90" {txt} font-size="14">Peripheral</text>')
        s.append(f'<line x1="{cx + 132}" y1="76" x2="418" y2="76" {arr}/>')
        s.append(f'<line x1="418" y1="94" x2="{cx + 132}" y2="94" {arr}/>')
        s.append(f'<text x="375" y="68" {lab}>Q</text>')
    s.append(f'<line x1="{cx + 65}" y1="122" x2="{cx + 65}" y2="168" {arr}/>')
    s.append(f'<text x="{cx + 75}" y="182" {lab} text-anchor="start">'
             + ("Vmax, Km (saturable)" if p["mm"] else "CL") + '</text>')
    s.append("</svg>")
    return "".join(s)


def stats(items: list[tuple[str, str]]):
    cells = "".join(f'<div class="ga-stat"><div class="k">{html.escape(k)}</div>'
                    f'<div class="v">{html.escape(v)}</div></div>' for k, v in items)
    st.markdown(f'<div class="ga-stats">{cells}</div>', unsafe_allow_html=True)


def fig_style(fig, height=380):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=30, b=10),
                      colorway=[ACCENT, "#94A3B8", "#F59E0B", "#6366F1"],
                      legend=dict(orientation="h", y=1.08, x=0))
    fig.update_traces(selector=dict(mode="markers"), marker=dict(size=6))
    return fig
