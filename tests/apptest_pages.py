"""Headless walk through every page of the interface (Streamlit AppTest): the first-run path,
both presets, the example result, Progress, About and the manual data check. No run is started.
    .venv/bin/python tests/apptest_pages.py      (from the repository root)
"""
import time, sys
from streamlit.testing.v1 import AppTest
T0 = time.time()
def new():
    at = AppTest.from_file("app/streamlit_app.py", default_timeout=90); at.run(); return at
def chk(at, tag):
    exc = [e.value for e in at.exception]
    print(f"[{time.time()-T0:6.1f} s] {tag}: header={[h.value for h in at.header]} exceptions={exc}")
    assert not exc, exc
at = new(); chk(at, "start")
btn = [b for b in at.button if b.label == "Try the demo"][0]; btn.click(); at.run(); chk(at, "after Try the demo")
assert at.header[0].value.startswith("2 ·"), "did not land on page 2"
print("   banner:", [s.value[:90] for s in at.success])
PR = lambda a: [r for r in a.radio if r.label.startswith("How thorough")][0]
print("   preset radio:", PR(at).value, "| options:", [o for o in PR(at).options])
print("   gives-up box:", sum("cut by the clock" in m.value for m in at.markdown), "line(s) mention the clock")
print("   start button enabled:", [(b.label, not b.disabled) for b in at.button if b.label == "Start the run"])
PR(at).set_value("article"); at.run(); chk(at, "article preset")
print("   warning:", [w.value[:110] for w in at.warning if "Article settings" in w.value])
PR(at).set_value("quick"); at.run(); chk(at, "back to quick")
at2 = new(); [b for b in at2.button if b.label == "See an example result"][0].click(); at2.run(); chk(at2, "See an example result")
print("   metrics:", [(m.label, m.value) for m in at2.metric]); print("   subheaders:", [h.value for h in at2.subheader])
print("   warnings shown:", [m.value[:80] for m in at2.markdown if m.value.startswith("• M")][:3])
print("   untranslated:", sum("[untranslated]" in m.value for m in at2.markdown))
at2.sidebar.radio[0].set_value("3 · Progress"); at2.run(); chk(at2, "Progress on example")
txt = [t.value for t in at2.text]; print("   stage lines:", len(txt), "| untranslated:", sum(t.startswith("[untranslated]") for t in txt), "| first:", txt[:2])
at2.sidebar.radio[0].set_value("About"); at2.run(); chk(at2, "About")
at2.sidebar.radio[0].set_value("1 · Data"); at2.run(); chk(at2, "Data")
[b for b in at2.button if b.label == "Check the data"][0].click(); at2.run(); chk(at2, "Check the data (manual demo)")
print("   success:", [s.value[:80] for s in at2.success])
print(f"TOTAL {time.time()-T0:.1f} s")
