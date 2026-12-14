"""Checks of the engine-message translation table. Run with:  .venv/bin/python tests/test_engine_messages.py

1. Every stage line in the shipped example run is known (a real log of the frozen engine).
2. Every warning in its model_state.json is known.
3. Templates printed by run_all.jl but absent from that run translate as expected (stage lines and
   warnings; the η_Km lines are written from the format strings of m2_structure.jl).
4. An unknown message comes back unchanged and marked unknown; nothing is invented.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import engine_messages as em  # noqa: E402
import goodam_core as gc  # noqa: E402

ex = ROOT / "demo" / "example_run"
lines = gc.stage_lines(ex / "run.log")
assert len(lines) > 30, len(lines)
unknown = [ln for ln in lines if not em.translate_line(ln)["known"]]
assert not unknown, unknown
for w in json.loads((ex / "out" / "model_state.json").read_text())["warnings"]:
    assert em.translate_warning(w)["known"], w[:120]

cases = {
    "[M2] ⏩ repris du point de reprise": "M2: resumed from its checkpoint (not recomputed)",
    "[M2] structure = 2cmt_oral_Ffix · base = bic · estimabilité = identified · parallèle = 1cmt_oral_Ffix":
        "M2: STRUCTURE CHOSEN: 2cmt_oral_Ffix · basis: bic · estimability: identified · parallel model: 1cmt_oral_Ffix",
    "[M7] structure = 1cmt_oral_Ffix · base = bic · statut = encore périmées : M4, M6":
        "M7: structure = 1cmt_oral_Ffix · basis: bic · status: still outdated: M4, M6",
    "[M4] IOV = true · 2 κ · IIV active = 3": "M4: inter-occasion variability (IOV) = true · parameters with between-subject variability (IIV): 3",
    "[M8] diagnostic flux = signal · nonlinéaire": "M8: residual flux diagnostic = signal · nonlinear",
    "[M10] manifeste B→C = out/PIPE_V2_B_MODEL_MANIFEST.json · composé = warfarin (operator_declared) · "
    "estimabilité par paramètre = Dict()":
        "M10: model manifest written: out/PIPE_V2_B_MODEL_MANIFEST.json · compound: warfarin (operator_declared) · "
        "estimability by parameter: Dict()",
    "[M3/proposition] itération 1 : 1 paire(s) proposée(s) sans SAEM — CYP->CL":
        "M3 (proposition): iteration 1: 1 covariate→parameter pair(s) proposed without SAEM: CYP->CL",
    "[M3/proposition] itération 2 : RETIRE WT->V · coût 0.41 (forcé)":
        "M3 (proposition): iteration 2: REMOVED WT->V · cost 0.41 (forced)",
    "[M3] ⛔ LIGNE 8 : le modèle de covariables ajusté ENSEMBLE (CYP->CL, WT->V) rend un BIC de 330.5, PIRE que son "
    "modèle de départ (324.12 — reçu de M2 : 324.12 · référence (c1) : 324.2). Les effets passaient chacun leur seuil ; "
    "l'ajustement JOINT, non. Le modèle de base est retenu.":
        "M3: ⛔ LINE 8: the covariate model fitted TOGETHER (CYP->CL, WT->V) gives a BIC of 330.5, WORSE than its "
        "starting model (324.12 — received from M2: 324.12 · reference (c1): 324.2). Each effect passed its own "
        "threshold; the JOINT fit did not. The base model is retained.",
    "[M2] candidat 2cmt_transit_mm_Ffix : coupé par l'horloge après 911 s (budget 900 s) — REPRISE avec 14400 s":
        "M2: candidate 2cmt_transit_mm_Ffix: cut by the clock after 911 s (budget 900 s) — RETRY with 14400 s",
    "[M2] 1cmt_iv_mm_Ffix : η_Km RETENU · convergé ET améliore le BIC : η_Km retenu · ΔBIC -627.86 · 412.3 s":
        "M2: 1cmt_iv_mm_Ffix: η on Km RETAINED · converged AND improves the BIC: η on Km retained · ΔBIC -627.86 · 412.3 s",
    "[M2] 2cmt_iv_mm_Ffix : η_Km écarté · non convergé — c'est le cas ATTENDU (7/16 mesuré) · ΔBIC 3.25 · 118.0 s":
        "M2: 2cmt_iv_mm_Ffix: η on Km set aside · not converged — this is the EXPECTED case (7/16 measured) · ΔBIC 3.25 · 118.0 s",
    "[M2] 2cmt_fo_mm_Ffix : η_Km écarté · ajustement avec η_Km échoué · ΔBIC n/a · 2.1 s":
        "M2: 2cmt_fo_mm_Ffix: η on Km set aside · the fit with η on Km failed · ΔBIC n/a · 2.1 s",
}
warning_cases = {
    "M2/η_Km : règle (b) NON appliquée à 1cmt_iv_mm_Ffix — l'ajustement d'avant la sonde n'a pas été gardé, et le "
    "refaire coûterait un ajustement que cette règle ne doit pas payer.":
        "M2 (η on Km): rule (b) NOT applied to 1cmt_iv_mm_Ffix — the fit from before the probe was not kept, and redoing "
        "it would cost a fit that this rule must not pay for.",
    "M2/η_Km : règle (b) NON appliquée à 2cmt_iv_mm_Ffix — présent dans l'arbitrage seul. Retirer η_Km d'un seul des "
    "deux ferait dire deux choses à l'étage.":
        "M2 (η on Km): rule (b) NOT applied to 2cmt_iv_mm_Ffix — present in the arbitration only. Removing η on Km from only "
        "one of the two would make the stage say two different things.",
    "M2/η_Km : règle (b) APPLIQUÉE — sonde(s) coupée(s) : 2cmt_iv_mm_Ffix — η_Km retiré de 1cmt_iv_mm_Ffix pour que "
    "l'arbitrage compare des candidats explorés de la même façon. Mesuré sur apod_drug_08 (03/11) : une sonde coupée "
    "sur deux avait fait basculer la structure retenue de 2cmt_iv_mm à 1cmt_iv_mm. ⚠️ CONSÉQUENCE À LIRE : ce bras "
    "perd la sonde η_Km sur TOUS ses candidats — c'est le budget par candidat qui doit l'éviter, pas cette règle.":
        "M2 (η on Km): rule (b) APPLIED — probe(s) cut: 2cmt_iv_mm_Ffix — η on Km removed from 1cmt_iv_mm_Ffix so that the "
        "arbitration compares candidates explored in the same way. Measured on apod_drug_08 (03/11): one cut probe "
        "out of two had switched the retained structure from 2cmt_iv_mm to 1cmt_iv_mm. CONSEQUENCE TO READ: this arm "
        "loses the η on Km probe on ALL its candidates — it is the per-candidate budget that must avoid this, not this rule.",
}
for src, want in cases.items():
    got = em.translate_line(src)
    assert got["known"] and got["english"] == want, (src, got["english"])
for src, want in warning_cases.items():
    got = em.translate_warning(src)
    assert got["known"] and got["english"] == want and got["note"].startswith("GOOD AM note"), (src, got["english"])

for odd in ["[M2] une phrase que la table ne connait pas", "texte libre", "[M99] ??"]:
    got = em.translate_line(odd)
    assert not got["known"] and got["english"] == odd and got["original"] == odd, got
assert not em.translate_warning("M5 : un avertissement inconnu")["known"]
assert em.translate_bridge_note("aucune politique en /x/y.joblib — la boucle doit se replier sur le BIC")["known"]
print(f"OK: {len(lines)} real stage lines, {len(cases)} line templates, {len(warning_cases)} warning templates, "
      "unknown messages left untranslated")
