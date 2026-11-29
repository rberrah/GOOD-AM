#!/usr/bin/env python3
"""Figure 1, version envoyée au co-auteur (zip du 18/11), redessinée en VECTORIEL pour la résolution.

Le dessin du propriétaire (`Figure1.png` du zip, 1 448 × 1 086 px, sans dpi : ≈ 207 dpi à 7 pouces) n'a pas
de source vectorielle dans le dépôt. Ce script le reprend à l'identique — panneaux A et B, boîtes, textes,
graisses, couleurs des trois groupes, flèches « replay if switched » et « judged against fixed forms »,
légende — sur la grille de pixels de l'original (1 448 × 1 086). Seuls les pictogrammes du panneau A sont
omis, et ceux du panneau B sont remplacés par des glyphes simples : aucun ne porte d'information.
Sorties : PDF vectoriel, PNG et TIFF à 600 dpi. Aucun calcul. clinical_use=false · research_poc_only=true
Usage : python docs/paper_pillar_b/final_v2/sources/figure1_v2.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
NAVY, TXT = "#17324d", "#1b1b1b"
GROUPES = {  # fond du groupe, fond d'étape, bord d'étape, fond de la pastille
    "structure": ("#dbe9f7", "#f2f7fd", "#5b8fd0", "#cfe0f5"),
    "covariate": ("#e2f0dc", "#f4faf1", "#5f9b53", "#d6ebcd"),
    "diag": ("#fde3cc", "#fff6ee", "#e8945a", "#fbd9bb"),
}
VERT, VERT_FOND, VERT_FLECHE = "#4f8a45", "#f4f9f2", "#2f6f2a"
plt.rcParams.update({"font.family": ["Nimbus Sans", "DejaVu Sans"], "mathtext.fontset": "dejavusans",
                     "savefig.dpi": 600, "pdf.fonttype": 42})
L = 21.5  # interligne, en unités de la grille (≈ 7,4 pt)


def boite(ax, x, y, w, h, fond, bord, lw=1.0, r=10, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fond, ec=bord, lw=lw, ls=ls))


def fleche(ax, x0, y0, x1, y1, couleur, lw=1.0, rad=0.0, ms=8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=couleur,
                                 lw=lw, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def lignes(ax, x, yc, lignes_, fs=8.0, ha="left", couleur=TXT, style="normal"):
    """Écrit des lignes (texte, gras) centrées verticalement sur yc, une par une."""
    y = yc - (len(lignes_) - 1) * L / 2
    for txt, gras in lignes_:
        ax.text(x, y, txt, fontsize=fs, fontweight="bold" if gras else "normal", fontstyle=style, ha=ha,
                va="center", color=couleur)
        y += L


def main() -> None:
    fig = plt.figure(figsize=(7.24, 5.43))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1448)
    ax.set_ylim(1086, 0)
    ax.axis("off")

    # ── Panneau A ─────────────────────────────────────────────────────────────────────────────────
    boite(ax, 22, 18, 795, 56, NAVY, NAVY, r=12)
    ax.text(64, 46, "A", color=NAVY, fontsize=10, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="white"))
    ax.text(106, 45, "Core staged workflow", color="white", fontsize=11, fontweight="bold", va="center")
    for g, y, h, lg in (("structure", 96, 225, [("Structural", 1), ("search", 1), ("(M0–M2)", 0)]),
                        ("covariate", 358, 390, [("Covariate", 1), ("modeling", 1), ("(M3, M6,", 0),
                                                 ("M4, M5, M7)", 0)]),
                        ("diag", 782, 192, [("Diagnostics", 1), ("/ export", 1), ("(M8–M10)", 0)])):
        boite(ax, 14, y, 142, h, GROUPES[g][0], GROUPES[g][0], r=12)
        lignes(ax, 85, y + h / 2, lg, fs=7.6, ha="center")
    etapes = [  # groupe, x, largeur, y, h, code, lignes
        ("structure", 178, 485, 98, 60, "M0", [("Data checks + 1-compartment", 1), ("baseline", 1)]),
        ("structure", 178, 485, 180, 60, "M1", [("Oral structure ranking", 1), ("(gradient-boosted classifier)", 0)]),
        ("structure", 178, 485, 260, 60, "M2", [("Sequential structure proposals", 1),
                                                ("(policy); IV: fit all candidates", 0)]),
        ("covariate", 244, 414, 360, 56, "M3", [("Candidate covariate pairs", 1), ("from conditional modes", 1)]),
        ("covariate", 244, 420, 440, 50, "M6", [("Fixed-shape covariate search", 1)]),
        ("covariate", 244, 424, 511, 50, "M4", [("Random-effect pruning", 1)]),
        ("covariate", 244, 424, 580, 50, "M5", [("Residual error selection", 1)]),
        ("covariate", 244, 424, 650, 96, "M7", [("Structural re-check with", 1),
                                                ("retained covariates; if structure", 0),
                                                ("changes, replay M3–M6–M4–M5", 0), ("(max 2 passes)", 0)]),
        ("diag", 200, 470, 782, 50, "M8", [("LASSO residual-pattern screen", 1)]),
        ("diag", 200, 470, 852, 50, "M9", [("Numerical + residual checks", 1)]),
        ("diag", 200, 470, 922, 50, "M10", [("Export final model + manifest", 1)]),
    ]
    for g, x, w, y, h, code, lg in etapes:
        boite(ax, x, y, w, h, GROUPES[g][1], GROUPES[g][2], lw=1.1, r=9)
        boite(ax, x + 14, y + h / 2 - 15, 58, 30, GROUPES[g][3], GROUPES[g][3], r=6)
        ax.text(x + 43, y + h / 2, code, fontsize=7.6, fontweight="bold", ha="center", va="center", color=TXT)
        lignes(ax, x + 88, y + h / 2, lg, fs=6.9 if len(lg) < 4 else 6.6)
    for (_, _, _, ya, ha, *_), (_, _, _, yb, *_) in zip(etapes, etapes[1:]):
        fleche(ax, 435, ya + ha, 435, yb, "#2b2b2b", lw=0.9, ms=7)
    # accolade M1–M2 et bibliothèque
    ax.plot([668, 678, 678, 668], [182, 182, 318, 318], color=NAVY, lw=1.1)
    ax.plot([678, 690], [222, 222], color=NAVY, lw=1.1)
    boite(ax, 690, 180, 157, 82, GROUPES["structure"][1], GROUPES["structure"][2], lw=1.0, r=8)
    lignes(ax, 700, 221, [("Candidate library:", 0), ("16 oral + 4 IV", 0), ("structures", 0)], fs=6.3)
    # replay if switched
    fleche(ax, 241, 698, 241, 388, VERT_FLECHE, lw=1.7, rad=-0.5, ms=10)
    lignes(ax, 207, 543, [("replay if", 1), ("switched", 1)], fs=5.5, ha="center", couleur=VERT_FLECHE,
           style="italic")

    # ── Panneau B ─────────────────────────────────────────────────────────────────────────────────
    boite(ax, 858, 12, 580, 958, "white", "#8c8c8c", lw=1.0, r=16, ls=(0, (3, 3)))
    boite(ax, 868, 22, 560, 50, NAVY, NAVY, r=12)
    ax.text(908, 47, "B", color=NAVY, fontsize=10, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="white"))
    ax.text(943, 46, "Optional covariate discovery layer", color="white", fontsize=10, fontweight="bold",
            va="center")
    pas = [("▤", [("Model without target covariate", 1)]),
           ("▥", [("Extract individual conditional modes", 1)]),
           ("◎", [("Eligibility gate: N ≥ 30 and", 1), ("η-shrinkage ≤ 30%", 1)]),
           ("⬡", [("Ensemble of 5 multilayer perceptrons", 1), ("with nested cross-validation", 1)]),
           ("✓", [("Proceed only if out-of-fold R² > 0", 1)]),
           ("≡", [("PySR symbolic regression", 1)]),
           ("$f(x)$", [("Candidate composite expression $f(X)$", 1)]),
           ("$z_i$", [("Standardize to $z_i$", 1)]),
           ("$\\phi_i$", [("Re-insert into NLME model:", 1),
                          ("$\\phi_i = \\theta \\cdot \\exp(\\beta \\cdot z_i + \\eta_i)$", 0)]),
           ("⚙", [("Re-estimate model; penalize $k$ symbolic", 1), ("constants by $k \\cdot \\log(N)$", 1)]),
           ("⚖", [("Retain lowest-BIC expression if", 1), ("ΔBIC > 6 vs best fixed form", 1)]),
           ("▣", [("Transfer test on independent simulated data", 1)])]
    y0, hb, gap = 86, 48, 57.5
    for k, (glyphe, lg) in enumerate(pas):
        y = y0 + k * gap
        boite(ax, 898, y, 510, hb, VERT_FOND, VERT, lw=1.1, r=8)
        ax.text(944, y + hb / 2, glyphe, fontsize=9 if glyphe.startswith("$") else 10, ha="center",
                va="center", color="#2d5f27")
        lignes(ax, 995, y + hb / 2, lg, fs=6.8)
        if k < len(pas) - 1:
            fleche(ax, 1168, y + hb, 1168, y + gap, VERT_FLECHE, lw=0.9, ms=7)
    y_fin = y0 + (len(pas) - 1) * gap + hb
    ax.plot([1168, 1168], [y_fin, y_fin + 24], color=VERT_FLECHE, lw=1.1)
    ax.plot([1033, 1293], [y_fin + 24, y_fin + 24], color=VERT_FLECHE, lw=1.1)
    fleche(ax, 1033, y_fin + 24, 1033, 884, VERT_FLECHE, lw=1.1, ms=8)
    fleche(ax, 1293, y_fin + 24, 1293, 884, VERT_FLECHE, lw=1.1, ms=8)
    boite(ax, 890, 884, 284, 56, VERT_FOND, VERT, lw=1.2, r=10)
    ax.text(934, 912, "✓", fontsize=11, fontweight="bold", ha="center", va="center", color="white",
            bbox=dict(boxstyle="circle,pad=0.15", fc="#2e8b3e", ec="none"))
    lignes(ax, 968, 912, [("Accepted off-library", 1), ("covariate equation", 1)], fs=7.0)
    boite(ax, 1198, 884, 218, 56, VERT_FOND, VERT, lw=1.2, r=10)
    ax.text(1254, 912, "✗", fontsize=10.5, fontweight="bold", ha="center", va="center", color="white",
            bbox=dict(boxstyle="circle,pad=0.16", fc="#d9453a", ec="none"))
    lignes(ax, 1292, 912, [("Rejected", 1)], fs=7.0)
    # judged against fixed forms
    fleche(ax, 858, 466, 667, 466, VERT_FLECHE, lw=1.7, ms=10)
    boite(ax, 724, 396, 120, 70, GROUPES["covariate"][1], GROUPES["covariate"][2], lw=1.0, r=8)
    lignes(ax, 784, 431, [("judged", 1), ("against", 1), ("fixed forms", 1)], fs=6.1, ha="center",
           couleur=VERT_FLECHE, style="italic")

    # ── Légende ───────────────────────────────────────────────────────────────────────────────────
    boite(ax, 22, 1010, 1402, 58, "white", "#333333", lw=1.0, r=10)
    ax.text(52, 1039, "Legend:", fontsize=9, fontweight="bold", va="center")
    for x, g, txt in ((250, "structure", "Structural search"), (617, "covariate", "Covariate modeling"),
                      (1010, "diag", "Diagnostics / export")):
        boite(ax, x, 1026, 80, 26, GROUPES[g][1], GROUPES[g][2], lw=1.1, r=6)
        ax.text(x + 100, 1039, txt, fontsize=8.2, va="center")

    for ext in ("pdf", "png", "tif"):
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}
        fig.savefig(OUT / f"Figure1.{ext}", **kw)
    plt.close(fig)


if __name__ == "__main__":
    main()
