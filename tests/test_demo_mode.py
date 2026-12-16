"""Demo mode (GOODAM_DEMO=1): precomputed runs only, no data import, no run. Run with:
.venv/bin/python tests/test_demo_mode.py      (from the repository root)
"""
import os
import sys
from pathlib import Path

os.environ["GOODAM_DEMO"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import goodam_core as gc  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

assert gc.DEMO_MODE
runs = gc.list_runs()
assert runs and all(gc.is_example(r) for r in runs), runs
assert all(gc.run_from_label(gc.run_label(r)) == r for r in runs)
at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=90)
at.run()
assert not at.exception, [e.value for e in at.exception]
assert list(at.sidebar.radio[0].options) == ["Overview", "Build history", "Model", "Symbolic discovery", "About"]
assert len([b for b in at.button if b.label == "Open"]) == len(runs)
at.sidebar.radio[0].set_value("Symbolic discovery")
at.run()
assert not at.exception, [e.value for e in at.exception]
assert len(at.get("plotly_chart")) >= 2 and len(at.dataframe) == 2
sel = [x for x in at.selectbox if x.label == "Scenario"][0]
for opt in sel.options:                            # every discovery scenario renders
    sel.set_value(opt)
    at.run()
    assert not at.exception, (opt, [e.value for e in at.exception])
    for ss in [x for x in at.select_slider if x.label == "Replicate"]:   # the replicate inspector too
        ss.set_value(ss.options[-1])
        at.run()
        assert not at.exception, (opt, "replicate", [e.value for e in at.exception])
    sel = [x for x in at.selectbox if x.label == "Scenario"][0]
at.sidebar.radio[0].set_value("Model")
at.run()
for r in runs:                                     # every shipped run renders its Build history page
    at.sidebar.radio[0].set_value("Build history")
    at.run()
    at.selectbox(key="run_pick").set_value(gc.run_label(r))
    at.run()
    assert not at.exception, ("history", r.name, [e.value for e in at.exception])
    assert any(h.value == "BIC as the model was built" for h in at.subheader), r.name
    assert any(h.value == "How the estimates converged" for h in at.subheader), r.name
    at.sidebar.radio[0].set_value("Model")
    at.run()
    assert any(h.value == "What if? Move a covariate" for h in at.subheader), r.name
    for sl in at.slider:                           # moving a covariate recomputes the curve
        sl.set_value(sl.max)
        at.run()
        assert not at.exception, ("what if", r.name, [e.value for e in at.exception])
at.sidebar.radio[0].set_value("Model")
at.run()
assert not [b for b in at.button if b.label == "Start the run"]
for r in runs:                                     # every shipped run renders its Results page
    at.selectbox(key="run_pick").set_value(gc.run_label(r))
    at.run()
    assert not at.exception, (r.name, [e.value for e in at.exception])
print(f"ok: {len(runs)} precomputed run(s), demo pages only")
