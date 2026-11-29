"""Checks of the engine-message translation table. Run with:  .venv/bin/python tests/test_engine_messages.py

1. Every stage line in the shipped example run is known (a real log of the frozen engine).
2. Every warning in its model_state.json is known.
3. Templates printed by run_all.jl but absent from that run translate as expected.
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
    "[M10] manifeste B→C = out/PIPE_V2_B_MODEL_MANIFEST.json · composé = tacrolimus (operator_declared) · "
    "estimabilité par paramètre = Dict()":
        "M10: model manifest written: out/PIPE_V2_B_MODEL_MANIFEST.json · compound: tacrolimus (operator_declared) · "
        "estimability by parameter: Dict()",
    "[M3/proposition] itération 1 : 1 paire(s) proposée(s) sans SAEM — CYP->CL":
        "M3 (proposition): iteration 1: 1 covariate→parameter pair(s) proposed without SAEM: CYP->CL",
    "[M2] candidat 2cmt_transit_mm_Ffix : coupé par l'horloge après 911 s (budget 900 s) — REPRISE avec 14400 s":
        "M2: candidate 2cmt_transit_mm_Ffix: cut by the clock after 911 s (budget 900 s) — RETRY with 14400 s",
}
for src, want in cases.items():
    got = em.translate_line(src)
    assert got["known"] and got["english"] == want, (src, got["english"])

for odd in ["[M2] une phrase que la table ne connait pas", "texte libre", "[M99] ??"]:
    got = em.translate_line(odd)
    assert not got["known"] and got["english"] == odd and got["original"] == odd, got
assert not em.translate_warning("M5 : un avertissement inconnu")["known"]
assert em.translate_bridge_note("aucune politique en /x/y.joblib — la boucle doit se replier sur le BIC")["known"]
print(f"OK: {len(lines)} real stage lines, {len(cases)} templates, unknown messages left untranslated")
