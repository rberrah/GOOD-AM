"""Checks of the runner's post-run bridge checks. Run with:  .venv/bin/python tests/test_post_checks.py

1. The shipped example run: the three bridges (proposer, repair policy, adjudicator) answered ok.
2. An adjudicator that answered something else than ok is a fallback.
3. An absent adjudicator file means "not called", not a fallback, unless run.log says the call failed.
4. An absent proposer or repair-policy file is still a fallback.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from goodam_runner import post_checks  # noqa: E402

ex = post_checks(ROOT / "demo" / "example_run" / "out")
assert [ex[r]["status"] for r in ("proposer (M1)", "repair policy (M2)", "adjudicator (M2)")] == ["ok"] * 3, ex
assert ex["manifest_written"] and not ex["fallback_used"], ex


def case(adj=None, log="", drop=()):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "out"
        out.mkdir()
        for name in ("XGB_structural_response.json", "M2_policy_response.json"):
            if name not in drop:
                (out / name).write_text(json.dumps({"status": "ok"}))
        if adj is not None:
            (out / "ADJ_response.json").write_text(json.dumps(adj))
        (Path(d) / "run.log").write_text(log)
        return post_checks(out)


r = case(adj={"status": "skipped", "note": "43/61 features absentes — repli BIC"})
assert r["adjudicator (M2)"]["status"] == "skipped" and r["fallback_used"], r
r = case(adj={"status": "error", "note": "predict_proba échoué: boom"})
assert r["adjudicator (M2)"]["note"].startswith("predict_proba") and r["fallback_used"], r
r = case(adj=None)
assert r["adjudicator (M2)"]["status"] == "not called" and not r["fallback_used"], r
r = case(adj=None, log="┌ Warning: adjudicateur: appel échoué\n│   err = ProcessFailedException\n")
assert r["adjudicator (M2)"]["status"].startswith("call failed") and r["fallback_used"], r
r = case(adj={"status": "ok"}, drop=("M2_policy_response.json",))
assert r["repair policy (M2)"]["status"] == "absent" and r["fallback_used"], r
print("OK: example run 3/3 bridges ok; adjudicator skipped/error = fallback, absent = not called, "
      "absent after a failed call = fallback")
