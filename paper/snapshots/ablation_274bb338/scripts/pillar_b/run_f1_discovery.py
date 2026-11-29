"""Phase « découverte » du bras F1, pour UN jeu : lit l'export d'EBE de B et le fichier de vérité,
cherche sur le ou les paramètres cibles, écrit les candidates au format de la réinsertion.

    python scripts/pillar_b/run_f1_discovery.py <jeu> [--root artifacts/pillar_b_f1] [--f1-dir data/sim_f1]

Le paramètre cible vient du fichier de vérité (CL pour F1a et F1bp, V pour F1b, les deux pour F1c,
où aucun effet n'existe). Une sortie déjà écrite est sautée : le tableau se relance sans refaire.

clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pkdt.pillar_b.discovery import discover, load_ebe
from pkdt.pillar_b.discovery.nn_pysr_covariates import write_candidates


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--root", default="artifacts/pillar_b_f1")
    ap.add_argument("--f1-dir", default="data/sim_f1")
    ap.add_argument("--niterations", type=int, default=200)
    ap.add_argument("--surface", choices=["reseau", "ridge", "modes"], default="reseau",
                    help="ablation : ce que PySR distille (défaut : le réseau, chemin publié)")
    a = ap.parse_args()
    d = Path(a.root) / a.dataset
    truth = json.loads((Path(a.f1_dir) / f"{a.dataset}_truth.json").read_text(encoding="utf-8"))
    cible = truth.get("cible")
    params = [cible] if isinstance(cible, str) else (list(cible) if cible else ["CL", "V"])
    csv, js = d / "M3_ebe_patient.csv", d / "M3_ebe.json"
    if not (csv.exists() and js.exists()):
        print(json.dumps({"dataset": a.dataset, "status": "export absent", "dir": str(d)}))
        return 2
    table = load_ebe(csv, js)
    for p in params:
        if (d / f"NNPYSR_CANDIDATES_{p}.json").exists():
            print(json.dumps({"dataset": a.dataset, "param": p, "status": "déjà fait"}))
            continue
        # Un paramètre sans IIV dans le modèle de base n'a pas d'η : on le dit au lieu d'échouer.
        if f"eta_{p}" not in table.eta_columns:
            print(json.dumps({"dataset": a.dataset, "param": p, "status": f"pas d'eta_{p} dans l'export"}))
            continue
        res = discover(table, p, engine="pysr", pysr_niterations=a.niterations, seed=truth.get("replicat", 0),
                       surface=a.surface)
        write_candidates(res, table, d)
        print(json.dumps({"dataset": a.dataset, "param": p, "nn_cv_r2": res["nn_cv_r2"],
                          "n_candidates": sum(1 for c in res["candidates"] if "rejected" not in c),
                          "stopped": res.get("stopped")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
