#!/usr/bin/env python3
"""Rewrite comment lines that describe individual patients of private data sets (maintainer tool).

    python3 paper/tools/redact_comments.py <dir>

Some engine comments cite one patient of a private data set by number, with that patient's doses or
attributes. Such a line is patient data even in prose. It is replaced by a line without the
individual detail. The same passages were redacted in engine/ (see engine/ENGINE_SOURCE.json), and
the thesis repository redacted them too.

The targets are identified by the SHA-256 of the stripped line (first 24 hex digits). The original
text is therefore not stored anywhere in this repository. Only lines whose first non-blank
character is '#' are replaced, and the indentation is kept.

After the rewrite, the directory is scanned for residual patterns: "patient", "sujet" or "subject"
followed by a number, and pairs of IDs. A hit not listed in REVIEWED makes the exit code non-zero.
"""
import hashlib
import re
import sys
from pathlib import Path

REPLACE = {
    "503a66aa7a28ced613258b0e": "# les somme pas. Le dégât est ailleurs et il est grave : un patient à plusieurs profils devient UN",
    "6cc5ebd70a92adc1b5f44b01": "# sujet dont toutes les observations sont repliées dans un seul intervalle de 12 h (`mod(tad, ii)`),",
    "56713d54ef08c1ff9bbc928f": "# avec la dose MÉDIANE de ses occasions. [GOOD AM : détail individuel retiré de ce commentaire] "
                                "Le modèle doit alors expliquer plusieurs profils différents avec un seul",
    "e00e96c682f8f10144b37b7a": "# Mesuré le 2026-10-31 sur un patient de ce jeu : plusieurs doses d'équilibre à",
    "ef28a68d2b1ca803b428444c": "# `TIME = 0.0` et des temps d'observation dupliqués. [GOOD AM : détail individuel retiré]",
    "3ec8099a369cde15146e68a8": "#     [GOOD AM : identifiants retirés] : ils étaient comptés « non-expresseurs » au lieu d'« inconnus ».",
    "dae17f9288ff83a6f783c283": "# n'était pas le modèle : un sujet avait `OBJI = NA` et TOUS ses η nuls (`IPRED = PRED`), donc",
    "b21c794fe5e34aa0685e218b": "# en L, donc en **mg/L** — et le fichier de Woillard porte des DV en **ng/mL** ([GOOD AM : valeurs retirées]).",
    "5887749d10e88831a02017e4": "# pendant que la vraisemblance le compare à la valeur observée [GOOD AM : valeur retirée]. nlmixr2 devait donc franchir un facteur 1000, ce",
    "4fd31164d0dcf812c97a53fc": "# Le cas réel : `log(CYP + c/HT)` est indéfini pour les deux profils sans génotype CYP3A5 ([GOOD AM :",
    "205e11e4679a5f9b07ce156a": "# identifiants retirés], 26 lignes vides dans le jeu source). Refuser la candidate entière pour deux",
    "5b7ff6e3dc8ef74046428e3e": "# de Woillard et **2 profils sur 186 n'ont pas de génotype CYP3A5** ([GOOD AM : identifiants retirés], 26 lignes",
    "9cdfa75d13716d3462db05ec": "# `col_as_float`, et `ORIG_ID` est une chaîne de la forme « patient-occasion » : la conversion rendait NaN sur les 186",
}
#: The same patterns also run on a FLATTENED text, where a comment continued on the next line is joined
#: to it: an identifier pair split over two comment lines ("(11 et" / "18 de ...") is caught too.
SPLIT = re.compile(r"\(\d+ et \d+ de \w+|\b(profils?|sujets?|patients?)\b[^.;]{0,60}\(\d+ et \d+\b", re.I)
RESIDUAL = re.compile(r"\b(patient|sujet|subject|profil|receveur)s? (n°)?\d+\b|\b(ID|ORIG_ID)s? \d+ et \d+\b"
                      r"|\bORIG_ID\b[^\n]{0,30}«\s*\d+-\d+", re.I)
#: Residual hits reviewed by hand, matched on a fragment of the line, with the reason they are not patient data.
REVIEWED = {
    "monolix_warfarin": "a public Monolix demonstration data set",
    "toutes sur le sujet 9) et AUCUNE n'est mixte": "subject 9 of monolix_warfarin, a public Monolix demonstration data set",
    "Subject 1 is missing covariate": "an engine error-message template, not a data value",
    "doublons du sujet 9": "subject 9 of monolix_warfarin, a public Monolix demonstration data set",
    "(sujets 1, 7, 10) que le .txt de Monolix": "theophylline, a public Monolix demonstration data set",
}
CODE = {".jl", ".py", ".sh", ".R", ".sbatch"}


def h(line: str) -> str:
    return hashlib.sha256(line.strip().encode("utf-8")).hexdigest()[:24]


def main(root: Path) -> int:
    n_lines = 0
    for f in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in CODE):
        lines = f.read_text(encoding="utf-8").split("\n")
        hit = False
        for i, line in enumerate(lines):
            k = h(line)
            if k in REPLACE:
                if not line.lstrip().startswith("#"):
                    print(f"STOP: {f}:{i + 1}: target on a non-comment line")
                    return 2
                indent = line[: len(line) - len(line.lstrip())]
                lines[i] = indent + REPLACE[k]
                hit = True
                n_lines += 1
        if hit:
            f.write_text("\n".join(lines), encoding="utf-8")
            print(f"rewritten: {f.relative_to(root)}")
    todo = 0
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if RESIDUAL.search(line):
                ok = any(k in line for k in REVIEWED)
                todo += not ok
                print(f"{'reviewed ' if ok else 'TO REVIEW'} {f.relative_to(root)}:{n}")
        flat = re.sub(r"\n\s*#\s*", " ", text)
        for m in SPLIT.finditer(flat):
            todo += 1
            print(f"TO REVIEW {f.relative_to(root)}: split pattern near offset {m.start()}")
    print(f"{n_lines} line(s) rewritten; {todo} residual hit(s) left to review")
    return 1 if todo else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
