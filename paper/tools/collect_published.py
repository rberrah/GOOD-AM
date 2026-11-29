#!/usr/bin/env python3
"""Collect the PUBLISHED numbers that the check scripts compare against (maintainer tool).

    python3 paper/tools/collect_published.py /path/to/pk-digital-twin-thesis

Writes, under paper/published/ and paper/campaign/:
  tables_published.json            the six table blocks of Tables.docx, read from git at 6c885daa
                                   (docx SHA-256 recorded); private rows are aggregates already published
  measurements/*.json              tracked measurement files that carry the numbers of Tables 2 and 2B and
                                   Figure 2 (all on SIMULATED data), each with the commit it was read at
  campaign_v168_public_arms.json   per PUBLIC arm of the frozen campaign: structure, structures visited,
                                   covariate effects, residual error, BIC/OFV, parameters, wall time
  ../campaign/arms_public.json     the campaign's definition of each PUBLIC arm (data set, units, extra
                                   arguments), from CAMPAGNE_v16_REFERENCES.json at 59bed89c
No private arm (Woillard, AADAPT, pccp) is read for per-arm output. Research use only (clinical_use=false).
"""
import hashlib
import html
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

TH = Path(sys.argv[1])
HERE = Path(__file__).resolve().parents[1]
PUB = HERE / "published"
(PUB / "measurements").mkdir(parents=True, exist_ok=True)
PRIVATE = re.compile(r"woillard|aadapt|pccp|ferx|private", re.I)


def git_show(commit: str, path: str) -> bytes:
    return subprocess.run(["git", "-C", str(TH), "show", f"{commit}:{path}"], check=True,
                          capture_output=True).stdout


# 1. Tables.docx
docx = git_show("6c885daa", "docs/paper_pillar_b/final_v2/Tables.docx")
x = zipfile.ZipFile(io.BytesIO(docx)).read("word/document.xml").decode("utf-8")
blocks = []
for tbl in re.findall(r"<w:tbl>.*?</w:tbl>", x, re.S):
    rows = [[html.unescape("".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", tc))).strip()
             for tc in re.findall(r"<w:tc>.*?</w:tc>", tr, re.S)]
            for tr in re.findall(r"<w:tr[ >].*?</w:tr>", tbl, re.S)]
    blocks.append({"header": rows[0], "rows": rows[1:]})
names = ["Table 1A APOD", "Table 1B public and clinical", "Table 2A discovery at 120 subjects",
         "Table 2B sensitivity", "Table 3 tacrolimus final models", "Table 4 fidelity (-2LL)"]
(PUB / "tables_published.json").write_text(json.dumps({
    "source": "docs/paper_pillar_b/final_v2/Tables.docx at thesis commit 6c885daa",
    "docx_sha256": hashlib.sha256(docx).hexdigest(),
    "note": "Text of the table cells as published. Rows on private data are the published aggregates only.",
    "blocks": dict(zip(names, blocks)), "clinical_use": False}, indent=1, ensure_ascii=False))

# 2. Tracked measurement files (simulated data only)
MEAS = ["f1_n120_table_2026-11-07.json", "f1_n120_notation_seuil6_ff096a8d.json",
        "f1_n120_notation_seuil10_ff096a8d.json", "f4_n120_qualification_d180ebc1.json",
        "f4_n120_notation_seuil6_d180ebc1.json", "f1_iiv_corrigee_table_2026-11-07.json",
        "paire_appariee_resultats_2026-11-12.json", "ablation_reseau_resultats_2026-11-11.json",
        "nul_permute_n120_ff096a8d.json", "utilite_reseau_resultats_2026-11-12.json",
        "bras_c_notation_ff096a8d.json", "reproductibilite_architecture_F1b_r01_2026-11-10.json"]
read_at = "32f55ff4"
index = {}
for m in MEAS:
    p = f"docs/pillar_b_measurements/{m}"
    try:
        b = git_show(read_at, p)
    except subprocess.CalledProcessError:
        index[m] = "absent at " + read_at
        continue
    if PRIVATE.search(b.decode("utf-8", "replace")):
        index[m] = "NOT COPIED: mentions a private data set"
        continue
    (PUB / "measurements" / m).write_bytes(b)
    last = subprocess.run(["git", "-C", str(TH), "log", "-1", "--format=%h", read_at, "--", p],
                          capture_output=True, text=True).stdout.strip()
    index[m] = {"read_at": read_at, "last_changed_in": last, "sha256": hashlib.sha256(b).hexdigest()}
(PUB / "measurements" / "INDEX.json").write_text(json.dumps(index, indent=1))

# 3. Public arms: definitions and outputs
refs = json.loads(git_show("59bed89c", "docs/pillar_b_measurements/CAMPAGNE_v16_REFERENCES.json"))
public = [b for b in refs["bras"] if not PRIVATE.search(json.dumps(b, ensure_ascii=False))]
(HERE / "campaign").mkdir(exist_ok=True)
(HERE / "campaign" / "arms_public.json").write_text(json.dumps({
    "source": "docs/pillar_b_measurements/CAMPAGNE_v16_REFERENCES.json at 59bed89c (tag pillar-b-paper-v1.6.8)",
    "kept": "the arms whose definition names no private data set", "n_arms_total": len(refs["bras"]),
    "bras": public, "clinical_use": False}, indent=1, ensure_ascii=False))
camp = TH / "artifacts" / "pillar_b_campagne_v168_3e4cffc4"
out = {}
for b in public:
    d = camp / b["cle"]
    if not (d / "model_state.json").is_file():
        out[b["cle"]] = "no output in the frozen campaign directory"
        continue
    s = json.loads((d / "model_state.json").read_text())
    r = json.loads((d / "RESULTAT.json").read_text()) if (d / "RESULTAT.json").is_file() else {}
    out[b["cle"]] = {
        "structure": s.get("structure"), "structure_basis": s.get("structure_basis"),
        "n_structures_visited": len(s.get("structural_candidates") or []),
        "covariates": [{k: c.get(k) for k in ("covariate", "parameter", "beta", "rse_pct", "shape")}
                       for c in s.get("covariates") or []],
        "residual_error": s.get("residual_error"), "bic": s.get("bic"), "ofv": s.get("ofv"),
        "param_names": s.get("param_names"), "theta": s.get("theta"), "rse_pct": s.get("rse_pct"),
        "n_subjects": s.get("n_subjects"), "n_obs": s.get("n_obs"),
        "chain_wall_s": r.get("duree_s"), "input_sha256": r.get("sha256_du_jeu"),
        "engine_commit_run": r.get("commit_lu_dans_le_head_du_worktree"), "job": r.get("job")}
(PUB / "campaign_v168_public_arms.json").write_text(json.dumps({
    "source": "artifacts/pillar_b_campagne_v168_3e4cffc4/<arm>/{model_state,RESULTAT}.json (job 1745810)",
    "arms": out, "clinical_use": False}, indent=1))
print(f"tables: {len(blocks)} blocks; measurements: {sum(isinstance(v, dict) for v in index.values())}/{len(MEAS)}; "
      f"public arms: {len(public)} of {len(refs['bras'])}, outputs for {sum(isinstance(v, dict) for v in out.values())}")
