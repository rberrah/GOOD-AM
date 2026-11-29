"""Helpers shared by the check scripts. A check reads output FILES, never a SLURM state."""
import json
import math
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
PUB = PAPER / "published"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def close(a, b, tol):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol


class Report:
    def __init__(self, name, tolerance):
        self.name, self.tolerance, self.rows, self.bad = name, tolerance, [], 0

    def add(self, what, published, regenerated, ok):
        self.rows.append({"what": what, "published": published, "regenerated": regenerated, "ok": bool(ok)})
        self.bad += not ok

    def finish(self, out_dir):
        verdict = "PASS" if self.bad == 0 and self.rows else ("NO DATA" if not self.rows else "FAIL")
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        p = Path(out_dir) / f"CHECK_{self.name}.json"
        p.write_text(json.dumps({"check": self.name, "verdict": verdict, "tolerance": self.tolerance,
                                 "n_compared": len(self.rows), "n_outside": self.bad, "rows": self.rows},
                                indent=1, ensure_ascii=False))
        for r in self.rows:
            if not r["ok"]:
                print(f"  OUTSIDE  {r['what']}: published {r['published']} · regenerated {r['regenerated']}")
        print(f"CHECK_{self.name} {verdict}: {len(self.rows) - self.bad}/{len(self.rows)} within tolerance -> {p}")
        sys.exit(0 if verdict == "PASS" else 1)
