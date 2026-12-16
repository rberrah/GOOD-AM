"""GOOD AM - Guided Optimization, Open-source, Data-driven AutoModeler (research prototype).

Start with ./run_ui.sh. The interface never imports the engine: it prepares a run directory and
starts the Julia chain M0 -> M10 as a separate background process (app/goodam_runner.py).
Research use only: clinical_use=false.
"""
from __future__ import annotations

import html
import io
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_messages as em  # noqa: E402
import goodam_core as gc  # noqa: E402
import history  # noqa: E402
import symbolic  # noqa: E402
import whatif  # noqa: E402
import ui  # noqa: E402

st.set_page_config(page_title="GOOD AM", page_icon="💊", layout="wide")
ui.style()

RESULTS, PROGRESS = ("Model", "Build history") if gc.DEMO_MODE else ("4 · Results", "3 · Progress")
PAGES = (["Overview", PROGRESS, RESULTS, "Symbolic discovery", "About"] if gc.DEMO_MODE
         else ["1 · Data", "2 · Run options", PROGRESS, RESULTS, "Symbolic discovery", "About"])


def disclaimer():
    ui.disclaimer(gc.DISCLAIMER)


# ── Sidebar ─────────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("GOOD AM")
    st.caption("Automated population-PK model building (research prototype)")
    if "page" not in st.session_state:          # a refreshed page comes back where it was
        st.session_state["page"] = st.query_params.get("page") if st.query_params.get("page") in PAGES else PAGES[0]
    page = st.radio("Step", PAGES, key="page")
    st.query_params["page"] = page
    st.divider()
    st.caption("clinical_use=false · research use only")


# ── Page 1: data ────────────────────────────────────────────────────────────────────────────
def _load_demo_into_session():
    """'Try the demo': load, map, describe, check and prepare the demo dataset in one click,
    with exactly the inputs the measured smoke test used (gc.demo_covariates)."""
    df = pd.read_csv(gc.DEMO_CSV)
    roles = gc.guess_roles(df.columns)
    covs = gc.demo_covariates()
    chk = gc.validate(df, roles, covs)
    st.session_state["check"] = chk
    if chk.errors:
        st.session_state.pop("dataset", None)
        return
    prepared, passed, notes = gc.prepare(df, roles, covs)
    st.session_state["dataset"] = dict(
        name="demo_sim_1cmt_oral", prepared=prepared, passed=passed, notes=notes, demo=True,
        mapping={"dataset": "demo_sim_1cmt_oral", "roles": roles, "covariates": [c.__dict__ for c in covs],
                 "passed_to_engine": passed, "preparation_notes": notes,
                 "clinical_use": False, "research_poc_only": True})
    st.session_state["first_run"] = True
    st.session_state["page"] = "2 · Run options"


def _open_example():
    st.session_state["page"] = RESULTS
    st.session_state["run_pick"] = gc.EXAMPLE_LABEL


def page_data():
    st.header("1 · Load and describe your data")
    disclaimer()
    with st.container(border=True):
        st.markdown("**First time here?** Try GOOD AM on a simulated dataset where the right answer is known.")
        a, b = st.columns(2)
        a.button("Try the demo", type="primary", on_click=_load_demo_into_session,
                 help="Loads the simulated demo dataset, describes its columns, checks it and takes you to the "
                      "run options with the Quick settings selected.")
        b.button("See an example result", on_click=_open_example,
                 disabled=not (gc.EXAMPLE_RUN / "run_config.json").exists(),
                 help="Opens the Results page of a finished demo run shipped with GOOD AM (no computation).")
    st.markdown(
        "GOOD AM reads a **NONMEM-style CSV**: one row per dose or per concentration measurement, "
        "one column per variable. Start with the demo dataset to see how it works.")
    src = st.radio("Dataset", ["Demo dataset (simulated, 40 subjects)", "Upload my CSV"], horizontal=True)
    if src.startswith("Demo"):
        df = pd.read_csv(gc.DEMO_CSV)
        name = "demo_sim_1cmt_oral"
        st.caption("Simulated with the engine's own simulator (one-compartment oral model, steady state, "
                   "true covariate effect: CYP on clearance). See demo/README.md.")
    else:
        up = st.file_uploader("CSV file (comma-separated, header on the first line)", type=["csv"])
        if up is None:
            st.info("Upload a file to continue.")
            return
        try:
            df = pd.read_csv(io.BytesIO(up.getvalue()))
        except Exception as exc:
            st.error(f"This file could not be read as CSV: {exc}")
            return
        name = Path(up.name).stem
        if df.shape[1] == 1 and ";" in str(df.columns[0]):
            df = pd.read_csv(io.BytesIO(up.getvalue()), sep=";")
            st.info("The file used ';' as separator; it was read accordingly.")
    st.write(f"**{len(df)} rows × {df.shape[1]} columns**")
    st.dataframe(df.head(12), width="stretch")

    st.subheader("Which column is which?")
    st.caption("GOOD AM guessed from the column names. Check every line. Required roles are marked *.")
    guess = gc.guess_roles(df.columns)
    roles = {}
    cols = ["(none)"] + list(df.columns)
    grid = st.columns(3)
    for i, (r, (label, req)) in enumerate(gc.ROLES.items()):
        g = guess.get(r, "")
        roles[r] = grid[i % 3].selectbox(f"{r}{' *' if req else ''} — {label}", cols,
                                         index=cols.index(g) if g in cols else 0, key=f"role_{name}_{r}")
        roles[r] = "" if roles[r] == "(none)" else roles[r]

    st.subheader("Covariates")
    st.caption("Patient characteristics that may explain differences between subjects (weight, age, "
               "genotype...). Say what each one MEANS: for example HT is hematocrit, not height. "
               "Only the first value of each subject is used.")
    free = [c for c in df.columns if c not in roles.values()]
    demo_specs = {c.column: c for c in gc.demo_covariates()} if src.startswith("Demo") else {}
    default_cov = [c for c in free if c in demo_specs]
    chosen = st.multiselect("Columns to test as covariates", free, default=default_cov, key=f"covs_{name}")
    demo_meaning = {k: (v.unit, v.meaning) for k, v in demo_specs.items()}
    demo_meaning.update({"ST": ("", "binary trait (simulated)"), "NOISE": ("", "pure noise (simulated negative control)")})
    covs = []
    for c in chosen:
        n_lev = df[c].nunique(dropna=True)
        is_cat = n_lev <= 2 or not pd.api.types.is_numeric_dtype(df[c])
        u0, m0 = demo_meaning.get(c, ("", "")) if src.startswith("Demo") else ("", "")
        a, b, cc, d = st.columns([1.2, 1.2, 1, 2.4])
        kind = a.selectbox(f"{c}: type", ["continuous", "categorical"], index=1 if is_cat else 0,
                           key=f"kind_{name}_{c}")
        ref = ""
        if kind == "categorical":
            levels = sorted({gc.level_str(x) for x in df[c].dropna()}, key=lambda x: (len(x), x))
            ref = b.selectbox(f"{c}: reference level", levels, key=f"ref_{name}_{c}",
                              help="The level coded 0. Effects are estimated relative to it.")
        else:
            b.caption(f"{n_lev} distinct values")
        unit = cc.text_input(f"{c}: unit", value=u0, key=f"unit_{name}_{c}")
        meaning = d.text_input(f"{c}: meaning", value=m0, key=f"mean_{name}_{c}",
                               placeholder="e.g. hematocrit (not height)")
        covs.append(gc.CovariateSpec(c, kind, unit.strip(), meaning.strip(), ref))
    missing_meaning = [c.column for c in covs if not c.meaning]
    if missing_meaning:
        st.caption("No meaning given for: " + ", ".join(missing_meaning) +
                   ". The search will run, but a result on an unexplained column is hard to interpret.")

    if st.button("Check the data", type="primary"):
        chk = gc.validate(df, roles, covs)
        st.session_state["check"] = chk
        if not chk.errors:
            prepared, passed, notes = gc.prepare(df, roles, covs)
            st.session_state["dataset"] = dict(
                name=name, prepared=prepared, passed=passed, notes=notes,
                mapping={"dataset": name, "roles": roles, "covariates": [c.__dict__ for c in covs],
                         "passed_to_engine": passed, "preparation_notes": notes,
                         "clinical_use": False, "research_poc_only": True})
        else:
            st.session_state.pop("dataset", None)
    chk = st.session_state.get("check")
    if chk is not None:
        for e in chk.errors:
            st.error(e)
        for w in chk.warnings:
            st.warning(w)
        if not chk.errors:
            s = chk.summary
            st.success(f"Data OK: {s['subjects']} subjects, {s['observations']} concentrations, "
                       f"{s['dose_records']} dose records, last time {s['time_max_h']:g} h"
                       f"{', steady-state doses' if s['steady_state'] else ''}"
                       f"{', infusions' if s['infusion'] else ''}. Go to **2 · Run options**.")
            ds = st.session_state.get("dataset")
            if ds:
                for n in ds["notes"]:
                    st.caption("• " + n)
                with st.expander("The exact table the engine will read"):
                    st.dataframe(ds["prepared"].head(30), width="stretch")


# ── Page 2: options and launch ──────────────────────────────────────────────────────────────
def page_options():
    st.header("2 · Run options")
    disclaimer()
    ds = st.session_state.get("dataset")
    if not ds:
        st.info("First load and check a dataset on page **1 · Data**.")
        return
    if st.session_state.pop("first_run", False):
        st.success("Demo loaded and checked: 40 simulated subjects, 5 covariates described (WT, CYP, HT, AGE, "
                   "SEX). The Quick settings are selected. Read what they give up below, then press "
                   "**Start the run**.")
    st.write(f"Dataset: **{ds['name']}** · covariates passed to the engine: "
             f"{', '.join(ds['passed']) or 'none'}")
    preset = st.radio("How thorough should the search be?", list(gc.PRESETS), index=0,
                      format_func=lambda k: gc.PRESET_LABELS[k])
    if preset == "quick":
        with st.container(border=True):
            st.markdown("**What Quick gives up**")
            for t in gc.QUICK_TRADEOFFS:
                st.markdown(f"- {t}")
    else:
        st.warning("Article settings, as in the published campaign. Measured: "
                   f"{gc.MEASURED_TIMES['article_campaign']}. A single slow candidate can take more than 4 hours.")
    p = dict(gc.PRESETS[preset])
    a, b, c = st.columns(3)
    dv_units = a.selectbox("Unit of the concentrations (DV) *", gc.DV_UNITS,
                           help="The engine converts to mg/L and assumes doses in mg and volumes in L.")
    dose_unit = b.text_input("Unit of the doses (AMT)", value="mg",
                             help="Recorded in the results. The engine works in mg: convert other units first.")
    route = c.selectbox("Route of administration", list(gc.ROUTES), format_func=lambda k: gc.ROUTES[k])
    a, b, c = st.columns(3)
    compound = a.text_input("Drug name (optional)", value="",
                            help="The molecule, not the file name. Written into the model manifest.")
    seed = b.number_input("Random seed", value=2026, step=1,
                          help="The same seed and data give the same result.")
    threads = c.number_input("CPU threads", value=min(4, os.cpu_count() or 1), min_value=1, max_value=64)
    with st.expander("Advanced settings (defaults come from the preset)"):
        x, y, z = st.columns(3)
        p["budget"] = x.number_input("Structures to try (M2)", value=p["budget"], min_value=1, max_value=16,
                                     help="5 in the article. 16 tries all oral structures (much slower).")
        p["max_loops"] = y.number_input("Re-check loops (M7)", value=p["max_loops"], min_value=1, max_value=5)
        p["fit_budget_s"] = z.number_input("Seconds per candidate fit", value=p["fit_budget_s"],
                                           min_value=30, step=30)
        x, y, z = st.columns(3)
        p["n_burnin"] = x.number_input("SAEM burn-in iterations", value=p["n_burnin"], min_value=10)
        p["n_conv"] = y.number_input("SAEM convergence iterations", value=p["n_conv"], min_value=10)
        retry = z.selectbox("Retry a candidate cut by the clock", ["no", "yes, up to 4 h (article)"],
                            index=0 if p["retry_budget_s"] == 0 else 1)
        p["retry_budget_s"] = 0 if retry == "no" else None
        sb = st.number_input("Time cap for stages M3 and M6, seconds (0 = none)",
                             value=p["stage_budget_s"] or 0, min_value=0, step=300)
        p["stage_budget_s"] = sb or None
    opts = dict(p, preset=preset, seed=int(seed), dv_units=dv_units, dose_unit=dose_unit.strip(),
                route=route, compound=compound.strip(), threads=int(threads))

    problems = gc.preflight()
    if problems:
        st.error("The engine cannot start yet:\n\n" + "\n".join(f"- {x}" for x in problems))
    with st.expander("What will be run (exact command)"):
        cmd, env = gc.build_command(Path("<run folder>"), opts)
        prefix = gc.launch_prefix()
        st.code(" ".join(prefix + cmd) + ("\n# env: " + json.dumps(env)), language="bash")
    st.info(f"Measured run time of the demo with Quick: {gc.MEASURED_TIMES['quick_demo']}. Larger datasets, "
            "irregular dosing and saturable or transit models take longer. You can close the page: the run "
            "continues, and page 3 finds it again.")
    if st.button("Start the run", type="primary", disabled=bool(problems)):
        run = gc.new_run_dir(ds["name"])
        gc.write_run(run, ds["prepared"], opts, ds["mapping"])
        gc.launch(run)
        st.session_state["run"] = str(run)
        st.session_state["run_pick"] = run.name
        st.success(f"Started: {run.name}. Go to **3 · Progress**.")


# ── Shared: run picker ──────────────────────────────────────────────────────────────────────
def pick_run(label="Run"):
    runs = gc.list_runs()
    if not runs:
        st.info("No run yet. Start one on page **2 · Run options**.")
        return None
    names = [gc.run_label(r) for r in runs]
    if st.session_state.get("run_pick") not in names:
        q = st.query_params.get("run")
        st.session_state["run_pick"] = q if q in names else names[0]
    choice = st.selectbox(label, names, key="run_pick")
    st.query_params["run"] = choice
    if gc.is_example(gc.run_from_label(choice)):
        st.caption("Precomputed example: a finished Quick run shipped with GOOD AM (paths in it are "
                   "anonymised; its dataset and notes are in its folder). It cannot be resumed or stopped.")
    return gc.run_from_label(choice)


STATE_TEXT = {"starting": "starting", "running": "running", "finished": "finished",
              "failed": "stopped with an error", "stopped": "stopped", "unknown": "unknown"}


# ── Page 3: progress ────────────────────────────────────────────────────────────────────────
def page_progress():
    st.header(PROGRESS)
    disclaimer()
    run = pick_run()
    if run is None:
        return
    auto = st.toggle("Refresh every 15 s", value=True)

    @st.fragment(run_every=15 if auto else None)
    def body():
        stt = gc.run_status(run)
        state = stt.get("state", "unknown")
        elapsed = (stt.get("ended") or time.time()) - stt.get("started", time.time())
        st.subheader(f"Status: {STATE_TEXT.get(state, state)} · {elapsed / 60:.0f} min"
                     + (f" · on {stt['host']}" if stt.get("host") and not gc.is_example(run) else ""))
        if stt.get("note"):
            st.warning(stt["note"])
        done = set(stt["stages_done"])
        if state == "finished":
            history.render(run, done)
            return state
        nxt = next((s for s in gc.STAGE_IDS if s not in done), None)
        rows = []
        for sid, title, expl in gc.STAGES:
            mark = "done" if sid in done else ("in progress" if sid == nxt and state in ("running", "starting")
                                               else "waiting")
            rows.append({"Stage": sid, "What it does": f"{title}: {expl}", "State": mark})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.progress(len(done) / len(gc.STAGES))
        lines = gc.stage_lines(run / "run.log")
        if lines:
            with st.expander("Stage reports from the engine", expanded=True):
                show_orig = st.toggle("Show the engine's original messages (French)", key="orig_lines")
                for ln in lines[-25:]:
                    t = em.translate_line(ln)
                    if show_orig:
                        st.text(t["original"])
                    elif t["known"]:
                        st.text(t["english"])
                    else:
                        st.text(f"[untranslated] {t['original']}")
        with st.expander("Last lines of the full log"):
            st.code(gc.tail(run / "run.log", 40))
        if state == "finished":
            st.success("The run is finished: open **4 · Results**.")
        elif state in ("failed", "stopped"):
            st.error("The run did not finish. Read the end of the log above. 'Resume' restarts from the "
                     "last completed stage (completed stages are not redone).")
        return state

    state = body()
    c1, c2 = st.columns(2)
    if gc.is_example(run):
        return
    if state in ("failed", "stopped", "unknown") and c1.button("Resume this run"):
        gc.launch(run)
        st.rerun()
    stt = gc.run_status(run)
    if state in ("running", "starting") and not gc.can_stop_here(run, stt):
        c2.caption("This run was started through a launch prefix or on another machine: stop it there "
                   "(for SLURM, `scancel` the job).")
    if state in ("running", "starting") and gc.can_stop_here(run, stt) and c2.button("Stop this run"):
        try:
            os.kill(int(stt.get("pid")), signal.SIGTERM)
            st.info("Stop requested.")
        except Exception as exc:
            st.error(f"Could not stop it: {exc}")


# ── Page 4: results ─────────────────────────────────────────────────────────────────────────
def _fmt(x, nd=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "" if x is None else str(x)
    if not math.isfinite(x):
        return "not estimated"
    return f"{x:.{nd}g}"


PARAM_TEXT = {"KA": "absorption rate constant (1/h)", "CL": "clearance (L/h)", "V": "volume (L)",
              "V1": "central volume (L)", "V2": "peripheral volume (L)", "Q": "inter-compartmental clearance (L/h)",
              "KTR": "transit rate constant (1/h)", "TLAG": "lag time (h)", "DUR": "zero-order absorption duration (h)",
              "VMAX": "maximum elimination rate (mg/h)", "KM": "Michaelis constant (mg/L)", "F": "bioavailability"}


def results_tables(out: Path):
    s = gc.read_json(out / "model_state.json") or {}
    names = s.get("param_names") or []
    theta, rse = s.get("theta") or [], s.get("rse_pct") or []
    omega, mask = s.get("omega") or [], s.get("iiv_mask") or []
    rows = []
    for i, n in enumerate(names):
        # `omega` is the full diagonal of Ω, one entry per parameter (adapter.jl indexes it as
        # omega[i] for param_names[i]); a parameter without IIV has its mask entry false.
        has_iiv = bool(mask[i]) if i < len(mask) else False
        w = omega[i] if has_iiv and i < len(omega) else None
        rows.append({"Parameter": n, "Meaning": PARAM_TEXT.get(n.upper(), ""),
                     "Typical value": _fmt(theta[i] if i < len(theta) else None),
                     "RSE %": _fmt(rse[i] if i < len(rse) else None, 3),
                     "Between-subject variability": (f"ω² = {_fmt(w, 3)} (CV ≈ {100 * math.sqrt(math.exp(w) - 1):.0f} %)"
                                                     if isinstance(w, (int, float)) and w > 0 else "none")})
    params = pd.DataFrame(rows)
    covs = pd.DataFrame([{"Covariate": c.get("covariate"), "On parameter": c.get("parameter"),
                          "Effect (β)": _fmt(c.get("beta")), "RSE %": _fmt(c.get("rse_pct"), 3),
                          "Shape": c.get("shape"), "BIC gain": _fmt(c.get("delta_bic"), 4),
                          "Found by": c.get("source")} for c in s.get("covariates") or []])
    return s, params, covs


def _md_table(df: pd.DataFrame) -> str:
    if not len(df):
        return ""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v).replace("|", "/") for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def summary_markdown(run: Path, s: dict, params: pd.DataFrame, covs: pd.DataFrame, stt: dict, cfg: dict) -> str:
    o = cfg.get("options", {})
    lines = [f"# GOOD AM result: {run.name}", "", f"> {gc.DISCLAIMER}", "",
             f"- Final structural model: **{s.get('structure', '?')}** (decided by: {s.get('structure_basis') or 'n/a'})",
             f"- Residual error: {s.get('residual_error', '?')}",
             f"- OFV: {_fmt(s.get('ofv'), 8)} · BIC: {_fmt(s.get('bic'), 8)} (engine convention: OFV + k·ln(n_obs))",
             f"- Subjects: {s.get('n_subjects')} · observations: {s.get('n_obs')}",
             f"- Settings: preset {o.get('preset')}, seed {o.get('seed')}, DV unit {o.get('dv_units')}, "
             f"route {o.get('route') or 'inferred'}, {o.get('budget')} structures, {o.get('max_loops')} loops, "
             f"{o.get('fit_budget_s')} s per candidate",
             f"- Wall time: {_fmt((stt.get('wall_s') or 0) / 60, 3)} min · engine: tag "
             f"{cfg.get('engine_source', {}).get('tag', '?')} ({cfg.get('engine_source', {}).get('commit', '?')[:8]})",
             "", "## Parameters", "", _md_table(params) or "(none)", "",
             "## Covariate effects", "", _md_table(covs) or "No covariate effect retained.",
             "", "## Engine warnings", ""]
    lines += [f"- {w}" for w in (s.get("warnings") or [])] or ["- none"]
    pc = stt.get("post_checks") or {}
    lines += ["", "## Checks", "", f"- Model bridges fell back to a weaker method: {pc.get('fallback_used')}",
              f"- Manifest written: {pc.get('manifest_written')}"]
    return "\n".join(lines) + "\n"


def page_results():
    st.header(RESULTS)
    disclaimer()
    run = pick_run()
    if run is None:
        return
    out = run / "out"
    stt = gc.run_status(run)
    cfg = gc.read_json(run / "run_config.json") or {}
    if stt.get("state") != "finished":
        st.info(f"This run is {STATE_TEXT.get(stt.get('state'), stt.get('state'))}. Results below are partial "
                "(the last completed stage).")
    pc = stt.get("post_checks") or {}
    if pc.get("fallback_used"):
        st.error("A model bridge did not answer 'ok' (see Checks below): the engine then falls back to a "
                 "weaker search order. This result was NOT produced by the full method.")
    s, params, covs = results_tables(out)
    if not s:
        st.warning("No model state yet.")
        return
    struct = s.get("structure", "?")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f'<div class="ga-model">{html.escape(ui.describe_structure(struct))}</div>'
                    f'<div class="ga-sub">engine name: <code>{html.escape(struct)}</code> · decided by: '
                    f'{html.escape(str(s.get("structure_basis") or "n/a"))}</div>', unsafe_allow_html=True)
        ui.stats([("Residual error", str(s.get("residual_error", "?"))),
                  ("Covariates kept", str(len(covs))),
                  ("BIC", _fmt(s.get("bic"), 7)),
                  ("Run time", f"{(stt.get('wall_s') or 0) / 60:.0f} min")])
    with right:
        st.html(ui.model_svg(struct))
    whatif.render(run)
    st.subheader("Parameters")
    st.dataframe(params, hide_index=True, width="stretch")
    st.caption("RSE = relative standard error. Above about 50 % the data determine the value poorly.")
    st.subheader("Covariate effects")
    if len(covs):
        for _, r in covs.iterrows():
            st.markdown(f"- **{r['Covariate']} → {r['On parameter']}** · {r['Shape']} · β = {r['Effect (β)']} "
                        f"(RSE {r['RSE %']} %) · BIC gain {r['BIC gain']}")
        st.caption("θ_i = θ · exp(β · z), z the transformed covariate (log-ratio to the median for positive "
                   "continuous covariates, 0/1 for categorical ones).")
    else:
        st.markdown("No covariate effect was retained.")
    # Diagnostics, when the engine wrote them.
    tabs = {}
    obs = out / "M9_src_observations.csv"
    if obs.is_file():
        d = pd.read_csv(obs)
        ycol = next((c for c in d.columns if c.lower() in ("dv", "y", "obs", "observed")), None)
        pcol = next((c for c in d.columns if c.lower() in ("ipred", "pred_ind", "ipre")), None)
        ppcol = next((c for c in d.columns if c.lower() in ("pred", "pred_pop", "ppred")), None)
        if ycol and (pcol or ppcol):
            fig = go.Figure()
            for col, nm in ((ppcol, "population prediction"), (pcol, "individual prediction")):
                if col:
                    fig.add_trace(go.Scatter(x=d[col], y=d[ycol], mode="markers", name=nm, opacity=0.6))
            mx = float(pd.concat([d[ycol]] + [d[c] for c in (pcol, ppcol) if c]).max())
            fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", name="identity",
                                     line=dict(dash="dash", color="#94A3B8")))
            fig.update_layout(xaxis_title="predicted", yaxis_title="observed")
            tabs["Observed vs predicted"] = (fig, "Points should lie along the identity line.")
        if {"id", "time", "dv", "ipred"} <= set(d.columns):
            from plotly.subplots import make_subplots
            ids = list(dict.fromkeys(d["id"]))[:12]
            fig = make_subplots(rows=3, cols=4, shared_xaxes=True, subplot_titles=[f"subject {i}" for i in ids],
                                vertical_spacing=0.08, horizontal_spacing=0.04)
            for k, sid in enumerate(ids):
                g = d[d["id"] == sid].sort_values("time")
                r, c = k // 4 + 1, k % 4 + 1
                fig.add_trace(go.Scatter(x=g["time"], y=g["dv"], mode="markers", name="observed", showlegend=k == 0,
                                         marker=dict(color=ui.INK, size=5)), row=r, col=c)
                fig.add_trace(go.Scatter(x=g["time"], y=g["ipred"], mode="lines", name="individual prediction",
                                         showlegend=k == 0, line=dict(color=ui.ACCENT, width=2)), row=r, col=c)
                if "pred" in g:
                    fig.add_trace(go.Scatter(x=g["time"], y=g["pred"], mode="lines", name="population prediction",
                                             showlegend=k == 0, line=dict(color="#94A3B8", dash="dash")), row=r, col=c)
            fig.update_annotations(font_size=11)
            tabs["Individual fits"] = (fig, "First 12 subjects: observations (dots), the model's individual prediction "
                                            "(solid) and population prediction (dashed), at the sampling times.")
        if "cwres" in d.columns and "time" in d.columns:
            fig = go.Figure(go.Scatter(x=d["time"], y=d["cwres"], mode="markers", opacity=0.6, name="CWRES"))
            fig.add_hline(y=0, line_dash="dash", line_color="#94A3B8")
            fig.update_layout(xaxis_title="time (h)", yaxis_title="CWRES")
            tabs["Residuals (CWRES)"] = (fig, "Points should scatter evenly around 0, mostly between -2 and 2, "
                                              "with no trend.")
    vpc = out / "M9_pcvpc.csv"
    if vpc.is_file():
        v = pd.read_csv(vpc)
        need = {"pcvpc_bin", "time", "pcvpc_dv", "pcvpc_p05", "pcvpc_p50", "pcvpc_p95"}
        if need <= set(v.columns):
            b = v.groupby("pcvpc_bin").agg(t=("time", "median"), p05=("pcvpc_p05", "median"),
                                           p50=("pcvpc_p50", "median"), p95=("pcvpc_p95", "median")).sort_values("t")
            fig = go.Figure(go.Scatter(x=v["time"], y=v["pcvpc_dv"], mode="markers", opacity=0.5, name="observed"))
            for col, nm, dash in (("p05", "5th percentile", "dot"), ("p50", "median", "solid"),
                                  ("p95", "95th percentile", "dot")):
                fig.add_trace(go.Scatter(x=b["t"], y=b[col], mode="lines", name=nm, line=dict(dash=dash)))
            fig.update_layout(xaxis_title="time (h)", yaxis_title="concentration (mg/L)")
            inside = (f" Observations inside the 90 % band: {100 * v['pcvpc_in_90'].astype(bool).mean():.0f} %."
                      if "pcvpc_in_90" in v.columns else "")
            tabs["Visual predictive check"] = (fig, "Dots: prediction-corrected observations. Lines: 5th, 50th and "
                                                    "95th simulated percentiles per time bin." + inside)
    if tabs:
        st.subheader("Diagnostics")
        for tab, (fig, note) in zip(st.tabs(list(tabs)), tabs.values()):
            with tab:
                st.plotly_chart(ui.fig_style(fig, 620 if len(fig.data) > 12 else 380), width="stretch")
                st.caption(note)
    with st.expander("Technical details: engine warnings, checks, files"):
        for w in s.get("warnings") or []:
            t = em.translate_warning(w)
            st.write("• " + (t["english"] if t["known"] else "[untranslated] " + t["original"]))
            if t["note"]:
                st.caption(t["note"])
        for role, v in pc.items():
            if isinstance(v, dict):
                note = v.get("note") or ""
                tn = em.translate_bridge_note(note) if note else None
                shown = "" if not note else (tn["english"] if tn["known"] else "[untranslated] " + note)
                st.write(f"• {role}: status **{v.get('status')}**" + (f" · {shown}" if shown else ""))
        st.write(f"• Manifest written: {pc.get('manifest_written')} · fallback used: {pc.get('fallback_used')}")
        files = sorted(p for p in out.rglob("*") if p.is_file())
        st.caption("Files: " + ", ".join(str(p.relative_to(out)) for p in files))
    md = summary_markdown(run, s, params, covs, stt, cfg)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Summary (Markdown)", md, file_name=f"{run.name}_summary.md")
    c2.download_button("Summary (HTML)", "<!doctype html><meta charset=utf-8><title>GOOD AM result</title>"
                       "<pre style='white-space:pre-wrap;font-family:system-ui'>" + html.escape(md) + "</pre>",
                       file_name=f"{run.name}_summary.html")
    man = out / "PIPE_V2_B_MODEL_MANIFEST.json"
    if man.is_file():
        c3.download_button("Model manifest (JSON)", man.read_bytes(), file_name=f"{run.name}_manifest.json")


# ── About ───────────────────────────────────────────────────────────────────────────────────
def page_about():
    st.header("About GOOD AM")
    disclaimer()
    src = gc.read_json(gc.ENGINE_SOURCE) or {}
    st.markdown(f"""
**GOOD AM** (Guided Optimization, Open-source, Data-driven AutoModeler) builds a population
pharmacokinetic model from your data in eleven traceable stages (M0 to M10): it proposes and
fits candidate structures, searches covariates, variability and residual error, re-checks its
own decisions, and exports the final model.

- Engine: Julia, frozen at tag `{src.get('tag', '?')}` (commit `{src.get('commit', '?')[:8]}`); code unchanged (four comments redacted, see engine/ENGINE_SOURCE.json).
- The engine writes its stage reports in French; this interface explains them in English.
- See README.md for the data format, run times and known issues.
""")
    st.subheader("Model files")
    st.dataframe(pd.DataFrame(gc.check_models())[["name", "stage", "present", "sha256_ok", "path"]],
                 hide_index=True, width="stretch")


# ── Overview (demo mode) ────────────────────────────────────────────────────────────────────
EXAMPLE_TEXT = {"example_run": ("Simulated demo", "40 subjects, five candidate covariates, one true effect (CYP on CL)."),
                "theophylline": ("Theophylline", "12 subjects, single oral dose (Boeckmann, Sheiner and Beal)."),
                "warfarin": ("Warfarin", "32 subjects, single oral dose (O'Reilly et al.).")}


def _open_run(label):
    st.session_state["run_pick"] = label
    st.session_state["page"] = RESULTS


def page_overview():
    st.markdown('<div class="ga-hero"><h1>GOOD AM</h1><p>Guided Optimization, Open-source, Data-driven AutoModeler: '
                'it builds a population pharmacokinetic model from the data, step by step, and explains each '
                'decision. Explore finished runs below; nothing is computed here.</p></div>', unsafe_allow_html=True)
    disclaimer()
    runs = gc.example_runs()
    for col, run in zip(st.columns(len(runs)), runs):
        title, text = EXAMPLE_TEXT.get(run.name, (run.name, ""))
        stt = gc.read_json(run / "out" / "model_state.json") or {}
        wall = (gc.run_status(run).get("wall_s") or 0) / 60
        covs = ", ".join(f"{c.get('covariate')} on {c.get('parameter')}" for c in stt.get("covariates") or []) or "none"
        with col.container(border=True):
            st.markdown(f"#### {title}")
            st.caption(text)
            st.markdown(f"**Model** · {ui.describe_structure(stt.get('structure', ''))}  \n"
                        f"**Covariates kept** · {covs}  \n**Run time** · {wall:.0f} min")
            st.button("Open", key=f"open_{run.name}", on_click=_open_run, args=(gc.run_label(run),),
                      type="primary", width="stretch")
    st.subheader("How a model is built")
    st.markdown('<div class="ga-steps">'
                '<div class="ga-step"><b>Structure</b>NCA start, then a machine-learning proposer and the BIC '
                'choose compartments, absorption and elimination (M0-M2).</div>'
                '<div class="ga-step"><b>Covariates</b>Candidate effects are proposed, fitted and kept only if '
                'they improve the BIC (M3, M6).</div>'
                '<div class="ga-step"><b>Variability and error</b>Between-subject variability and the residual '
                'error model are chosen (M4, M5).</div>'
                '<div class="ga-step"><b>Checks</b>The structure is re-checked with the final model, then '
                'diagnostics and export (M7-M10).</div></div>', unsafe_allow_html=True)
    st.subheader("The article and the code")
    st.markdown("This demo accompanies the manuscript *GOOD-AM: Automated Population Pharmacokinetic Model Building "
                "and Covariate Discovery Using Machine Learning and Symbolic Regression* (R. Berrah, J.-B. Woillard). "
                "The page **Symbolic discovery** shows its simulated covariate-discovery scenarios.  \n"
                "To build models on your own data, install the full tool from "
                "[github.com/rberrah/GOOD-AM](https://github.com/rberrah/GOOD-AM) (Julia, Python, or Docker); "
                "how to cite it is in the repository's `CITATION.cff`.")


{"Overview": page_overview, "Symbolic discovery": symbolic.page, "1 · Data": page_data, "2 · Run options": page_options, PROGRESS: page_progress,
 RESULTS: page_results, "About": page_about}[page]()
