"""Test de transfert du bras F1 : la MEILLEURE candidate du réplicat r, constantes et standardisation
FIGÉES, appliquée aux covariables du réplicat r+1 (r20 → r01), pour réinsertion par B sur le S0 de r+1.

    python scripts/pillar_b/make_f1_transfers.py [--root artifacts/pillar_b_f1] [--scenarios F1b,F1bp]

« Meilleure » = `bic_avec` minimal parmi les réinsertions VALIDES de r (`base_utilisable` sans
repli), expressions constantes exclues. Le choix se fait sur r seul : r+1 n'est jamais regardé avant
d'écrire. Le dossier `transfer_<i>/` de r+1 nomme sa source.

clinical_use=false · research_poc_only=true
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pkdt.pillar_b.discovery import load_ebe
from pkdt.pillar_b.discovery.nn_pysr_covariates import transfer_candidates


def best_candidate(d: Path, param: str) -> int | None:
    cj = json.loads((d / f"NNPYSR_CANDIDATES_{param}.json").read_text(encoding="utf-8"))
    best = None
    for i, c in enumerate(cj["candidates"]):
        if "rejected" in c or not any(cov in c["equation"] for cov in cj["covariates"]):
            continue
        f = d / f"cand_{i}" / f"NNPYSR_REINSERTION_{param}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        if "repli" in str(r.get("base_utilisable", "")):
            continue
        if best is None or r["bic_avec"] < best[0]:
            best = (r["bic_avec"], i)
    return None if best is None else best[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/pillar_b_f1")
    ap.add_argument("--f1-dir", default="data/sim_f1")
    ap.add_argument("--scenarios", default="F1b,F1bp")
    a = ap.parse_args()
    root = Path(a.root)
    out = []
    for sc in a.scenarios.split(","):
        for r in range(1, 21):
            src, dst = root / f"{sc}_r{r:02d}", root / f"{sc}_r{(r % 20) + 1:02d}"
            truth = json.loads((Path(a.f1_dir) / f"{sc}_r{r:02d}_truth.json").read_text(encoding="utf-8"))
            param = truth["cible"]
            i = best_candidate(src, param)
            if i is None:
                out.append({"source": src.name, "cible": dst.name, "statut": "aucune candidate valide"})
                continue
            cj = json.loads((src / f"NNPYSR_CANDIDATES_{param}.json").read_text(encoding="utf-8"))
            for j, c in enumerate(cj["candidates"]):
                if j != i and "rejected" not in c:
                    c["rejected"] = "non retenue pour le transfert (pas la meilleure de la source)"
            tmp = src / f"TRANSFER_SOURCE_{param}.json"
            tmp.write_text(json.dumps(cj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
            table = load_ebe(dst / "M3_ebe_patient.csv", dst / "M3_ebe.json")
            dirs = transfer_candidates(tmp, table, dst)
            out.append({"source": src.name, "cible": dst.name, "candidate": i,
                        "expression": cj["candidates"][i]["equation"], "dossier": [str(x) for x in dirs]})
    (root / "TRANSFERTS_F1.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"n": len(out), "ecrits": sum(1 for o in out if "dossier" in o)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
