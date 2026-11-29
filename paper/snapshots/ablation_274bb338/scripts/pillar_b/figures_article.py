#!/usr/bin/env python3
"""Figures 1 et 2 de l'article pilier B, depuis les mesures gelées (aucun nouveau calcul de modèle).

Figure 1 : les étapes du constructeur et l'endroit où chaque décision se prend (schéma).
Figure 2 : (A) ΔBIC par réplique à 120 sujets, F1 et F4 ; (B) F1b, réplique 1 : expression retenue
contre la vraie masse grasse, standardisées. Données simulées seulement.

Usage : python scripts/pillar_b/figures_article.py   (écrit docs/paper_pillar_b/figures/figure{1,2}.{pdf,png})
clinical_use=false · research_poc_only=true
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

RAC = Path(__file__).resolve().parents[2]
MES = RAC / "docs/pillar_b_measurements"
OUT = RAC / "docs/paper_pillar_b/figures"
# Palette de référence (dataviz, emplacements 1 et 2) ; gris atténué ; encres de texte.
BLEU, ORANGE, GRIS = "#2a78d6", "#eb6834", "#898781"
ENCRE, ENCRE2, GRILLE = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": GRIS,
                     "axes.labelcolor": ENCRE, "xtick.color": ENCRE2, "ytick.color": ENCRE2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def figure1() -> None:
    etapes = [
        ("M0", "Data checks, units, route;\nnon-compartmental initialisation", None),
        ("M1", "Data-shape features; for oral data, a\nclassifier picks the first candidate", None),
        ("M2", "Structure: oral, a policy proposes the next\ncandidate; IV, all four fitted (3 seeds each);\n"
               "Km variability and chain-length passes", "BIC decides;\nties broken*"),
        ("M3", "Covariates: stepwise on conditional modes,\njoint fit, Wald removal, RSE ≤ 50 %", "BIC decides;\nprecision rule"),
        ("M6", "Shapes of retained covariates (linear,\npower, exponential-linear, Emax)", "BIC decides;\n> 10 to change"),
        ("M4", "Between-subject variability", "BIC decides"),
        ("M5", "Residual error model", "admissibility,\nthen BIC"),
        ("M7", "Re-check: visited structures and the\nsaturable counterpart refitted with the\n"
               "retained effects; final precision check", "BIC decides (> 10);\nprecision rule"),
        ("M8–9", "Residual flux diagnostic;\nverification (pcVPC)", "labels only"),
        ("M10", "Export of the final model", None),
    ]
    n = len(etapes)
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(-0.4, n + 0.2)
    ax.axis("off")
    for i, (code, texte, decision) in enumerate(etapes):
        y = n - i - 0.4
        ax.add_patch(FancyBboxPatch((0.1, y - 0.38), 5.0, 0.76, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#f4f3f0", ec=GRIS, lw=0.6))
        ax.text(0.22, y, code, ha="left", va="center", fontsize=7.5, fontweight="bold", color=ENCRE)
        ax.text(1.0, y, texte, ha="left", va="center", fontsize=6.6, color=ENCRE, linespacing=1.1)
        if decision:
            ax.text(5.25, y, "◆ " + decision, ha="left", va="center", fontsize=6.6, linespacing=1.1,
                    color=ENCRE2 if decision == "labels only" else ENCRE)
        if i < n - 1:
            ax.annotate("", xy=(0.45, y - 0.4), xytext=(0.45, y - 0.6),
                        arrowprops=dict(arrowstyle="<-", color=GRIS, lw=0.6))
    etapes_couche = ["Base model without the\ncovariate under study",
                     "Conditional modes (gate:\nshrinkage ≤ 30 %, ≥ 30 subjects)",
                     "Network, nested CV\n(gate: out-of-fold R² > 0)",
                     "PySR on the network's\npredictions",
                     "Re-insertion, constants\ncharged at log N",
                     "◆ vs best fixed form:\ndiscovery if > 6 points",
                     "Transfer to unseen data,\nconstants frozen"]
    x0, larg, h, haut = 7.25, 3.0, 0.62, n - 1.0
    ax.text(x0 + larg / 2, haut + 0.55, "Covariate discovery layer", ha="center", va="center", fontsize=7.5,
            fontweight="bold", color=ENCRE)
    for k, txt in enumerate(etapes_couche):
        y = haut - k * 1.12
        ax.add_patch(FancyBboxPatch((x0, y - h / 2), larg, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#eef4fc", ec=BLEU, lw=0.6))
        ax.text(x0 + larg / 2, y, txt, ha="center", va="center", fontsize=6.4, color=ENCRE, linespacing=1.1)
        if k < len(etapes_couche) - 1:
            ax.annotate("", xy=(x0 + larg / 2, y - h / 2 - 0.47), xytext=(x0 + larg / 2, y - h / 2 - 0.03),
                        arrowprops=dict(arrowstyle="->", color=BLEU, lw=0.6))
    yc, xc = n - 3 - 0.4, 7.12
    ax.plot([5.12, 5.35, xc, xc], [yc - 0.25, yc - 0.5, yc - 0.5, haut], color=BLEU, lw=0.7, ls=(0, (3, 2)))
    ax.annotate("", xy=(x0 - 0.03, haut), xytext=(xc, haut), arrowprops=dict(arrowstyle="->", color=BLEU, lw=0.7))
    ax.text(0.1, -0.35, "◆ where a decision is taken. * Within 10 BIC points, by a classifier and a gate on precision and residuals;\n"
            "   in the reported runs neither changed a choice.",
            fontsize=6.4, color=ENCRE2)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figure1.{ext}", bbox_inches="tight")
    plt.close(fig)


def donnees_figure2() -> list[dict]:
    blocs = []
    for fichier, scen in (("f1_n120_notation_seuil6_ff096a8d.json", ("F1b", "F1bp", "F1d", "F1e", "F1a")),
                          ("f4_n120_notation_seuil6_d180ebc1.json", ("F4a", "F4b"))):
        n = json.loads((MES / fichier).read_text())
        for sc in scen:
            reps = [r for r in n["replicates"] if r["scenario"] == sc]
            rows = (n["summary"][sc].get("transfer") or {}).get("rows", [])
            blocs.append({
                "sc": sc,
                "reins": [(r["targets"][0]["delta_vs_fixed"], bool(r["success"])) for r in reps],
                "transf": [(x["delta_vs_ref_cible"], bool(x["succes"])) for x in rows if "delta_vs_ref_cible" in x],
                "verite": [r["targets"][0]["oracle_bic"] - r["targets"][0]["bic_ref"] for r in reps
                           if r["targets"][0].get("oracle_bic") is not None],
            })
    return blocs


def figure2() -> None:
    from pkdt.pillar_b.discovery import evaluate_expression

    blocs = donnees_figure2()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [2.3, 1]})
    rng = np.random.default_rng(2026)
    for i, b in enumerate(blocs):
        for dx, cle, coul, marq in ((-0.25, "reins", BLEU, "o"), (0.0, "transf", ORANGE, "^")):
            pts = b[cle]
            if not pts:
                continue
            x = i + dx + rng.uniform(-0.07, 0.07, len(pts))
            y = np.array([p[0] for p in pts])
            ok = np.array([p[1] for p in pts])
            axa.scatter(x[ok], y[ok], s=11, marker=marq, color=coul, linewidths=0.5, edgecolors="white", zorder=3)
            axa.scatter(x[~ok], y[~ok], s=11, marker=marq, facecolors="white", edgecolors=coul, linewidths=0.8, zorder=3)
            axa.plot([i + dx - 0.11, i + dx + 0.11], [np.median(y)] * 2, color=ENCRE, lw=1.4, zorder=4)
        if b["verite"]:
            y = np.array(b["verite"])
            axa.scatter(i + 0.25 + rng.uniform(-0.07, 0.07, len(y)), y, s=10, marker="D", color=GRIS,
                        linewidths=0.5, edgecolors="white", zorder=3)
            axa.plot([i + 0.14, i + 0.36], [np.median(y)] * 2, color=ENCRE, lw=1.4, zorder=4)
    axa.axhline(-6, color=ENCRE2, lw=0.6, ls=(0, (3, 2)))
    axa.axhline(0, color=GRILLE, lw=0.8, zorder=0)
    axa.text(-0.55, -6, "−6", va="bottom", ha="left", fontsize=6.5, color=ENCRE2)
    axa.set_xticks(range(len(blocs)), [b["sc"] for b in blocs])
    axa.set_ylabel("ΔBIC against the best fixed form")
    axa.grid(axis="y", color=GRILLE, lw=0.5)
    axa.set_axisbelow(True)
    axa.axvline(4.5, color=GRILLE, lw=0.8)
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], marker="o", ls="", color=BLEU, label="re-insertion"),
           Line2D([], [], marker="^", ls="", color=ORANGE, label="transfer to r+1"),
           Line2D([], [], marker="D", ls="", color=GRIS, label="true function, uncharged"),
           Line2D([], [], marker="o", ls="", mfc="white", mec=ENCRE2, label="fails the criterion")]
    axa.legend(handles=leg, fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4,
               markerscale=0.6, handletextpad=0.2, columnspacing=0.9)
    axa.set_title("A", loc="left", fontweight="bold", pad=16)

    # (B) F1b_r01
    nom = "F1b_r01"
    note = json.loads((MES / "f1_n120_notation_seuil6_ff096a8d.json").read_text())
    t = next(r for r in note["replicates"] if r["dataset"] == nom)["targets"][0]
    cj = json.loads((RAC / "artifacts/pillar_b_f1_n120_ff096a8d" / nom / f"NNPYSR_CANDIDATES_{t['param']}.json").read_text())
    c = cj["candidates"][t["best_candidate"]]
    verite = json.loads((RAC / "data/sim_f1_n120" / f"{nom}_truth.json").read_text())
    df = pd.read_csv(RAC / "data/sim_f1_n120" / f"{nom}.csv").groupby("ID", sort=True)[cj["covariates"]].first().reset_index(drop=True)
    z = evaluate_expression(c["equation"], df, cj["covariates"])
    zt = np.asarray(verite["z_vrai_par_sujet"], dtype=float)
    zs, zts = (z - z.mean()) / z.std(), (zt - zt.mean()) / zt.std()
    if np.corrcoef(zs, zts)[0, 1] < 0:
        zs = -zs
    axb.scatter(zts, zs, s=9, color=BLEU, linewidths=0.4, edgecolors="white")
    lim = [min(zs.min(), zts.min()) - 0.2, max(zs.max(), zts.max()) + 0.2]
    axb.plot(lim, lim, color=GRIS, lw=0.7, ls=(0, (3, 2)))
    axb.set_xlim(lim)
    axb.set_ylim(lim)
    axb.set_aspect("equal")
    axb.set_xlabel("true fat mass, standardised")
    axb.set_ylabel("retained expression, standardised")
    axb.text(0.03, 0.97, f"F1b, replicate 1\nr = {abs(np.corrcoef(zs, zts)[0, 1]):.3f}", transform=axb.transAxes,
             va="top", fontsize=6.5, color=ENCRE2)
    axb.set_title("B", loc="left", fontweight="bold", pad=16)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figure2.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Figure 2B :", c["equation"], "r =", round(abs(float(np.corrcoef(z, zt)[0, 1])), 4))


if __name__ == "__main__":
    figure1()
    figure2()
