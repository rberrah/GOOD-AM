#!/usr/bin/env python3
"""Convert the Monolix theophylline demonstration file into the campaign's input CSV.

    python3 paper/data/convert_theophylline_demo.py <monolix theophylline .txt> <out.csv>

The Monolix demonstration data (12 subjects, tab-separated: ID AMT TIME CONC WEIGHT SEX) are not
redistributed here: they come with Monolix and carry no written redistribution licence. The
conversion script used for the article is not in git. This one was written for GOOD AM and is
checked bit for bit against the campaign input: it refuses an input or an output whose SHA-256 is
not the expected one. Research use only (clinical_use=false).
"""
import hashlib
import sys

IN_SHA = "b35e336b6ca2678466ddaa909d42c5282c1fe734015a5a3875f94634768d9824"
OUT_SHA = "f7235a234b76ef844108b8a27794e5d05bc62404d86e098fa9cc643990e7c89a"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main(src: str, dst: str) -> int:
    raw = open(src, "rb").read()
    if sha(raw) != IN_SHA:
        print(f"REFUSED: {src} has sha256 {sha(raw)}, expected {IN_SHA} (the Monolix demo file used by the article)")
        return 2
    lines = raw.decode("utf-8").splitlines()
    head = lines[0].split("\t")
    col = {h: i for i, h in enumerate(head)}
    out = ["ID,TIME,DV,AMT,EVID,CMT,MDV,WT,SEX"]
    for ln in lines[1:]:
        if not ln.strip():
            continue
        f = ln.split("\t")
        amt, conc = f[col["AMT"]], f[col["CONC"]]
        dose = amt not in (".", "")
        out.append(",".join([f[col["ID"]], f[col["TIME"]], "." if dose else conc, amt if dose else "0",
                             "1" if dose else "0", "1" if dose else "2", "1" if dose else "0",
                             f[col["WEIGHT"]], f[col["SEX"]]]))
    data = ("\r\n".join(out) + "\r\n").encode("utf-8")   # the campaign file has CRLF line ends
    if sha(data) != OUT_SHA:
        print(f"REFUSED: the converted file has sha256 {sha(data)}, expected {OUT_SHA}; nothing written")
        return 3
    open(dst, "wb").write(data)
    print(f"OK: {dst} (sha256 {OUT_SHA[:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
