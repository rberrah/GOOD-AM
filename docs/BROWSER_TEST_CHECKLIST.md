# Browser test checklist (about 10 minutes)

For a person testing GOOD AM on their own machine. It assumes `./install.sh` has finished and the
three model files are installed (the installer prints `OK` for each). Tick each line. Write down
your browser, operating system, and anything that looks wrong.

## Start (1 min)

- [ ] `./run_ui.sh`, then open http://localhost:8501.
- [ ] The yellow "Research use only — clinical_use=false" banner is visible. Check it again on every
      page you visit.

## The shipped example, no computation (3 min)

- [ ] Page **1 · Data** → click **See an example result**. You land on **4 · Results**, with
      `example_run (precomputed demo result)` selected.
- [ ] Structural model `1cmt_oral_Ffix`, residual error `proportional`, BIC about −3099.5.
- [ ] Parameter table: KA ≈ 1.44, CL ≈ 24.6, V ≈ 101, each with RSE below 5 %, and a
      between-subject variability column.
- [ ] "No covariate effect was retained." This is expected: see README, Known issues.
- [ ] *Engine warnings* are in English. The toggle shows the French originals, and switching it
      back restores the English.
- [ ] Three plots appear: observed against predicted, CWRES against time, and the pcVPC with the
      caption "Observations inside the 90 % band: 90 %".
- [ ] The three download buttons each give a file: open the HTML summary in the browser.
- [ ] Page **3 · Progress** (same example selected): 11 stages marked *done*, and the stage reports
      are in English. No line starts with `[untranslated]`. The French toggle works.

## First run (4 min)

- [ ] Page **1 · Data** → **Try the demo**. You land on **2 · Run options** with a green "Demo loaded
      and checked" banner.
- [ ] **Quick** is selected, and the "What Quick gives up" box is shown. Switch to **Article
      settings**: a warning gives the measured durations. Switch back to Quick.
- [ ] *What will be run* shows `--fit-budget-s 300` and `PKDT_B_REPRISE_BUDGET_S` set to `0`.
- [ ] **Start the run** → "Started: …". Open **3 · Progress**: the status is *starting* or
      *running*. On the cluster node, M0 and M1 were done 3 min 48 s after the start; allow more on a
      laptop.
- [ ] Refresh the page (F5): you come back to the same page and the same run.
- [ ] Close the tab, open http://localhost:8501 again, go to page 3: the run is still listed and
      still running.
- [ ] Either let it finish (measured 1 h 26 min on a 4-CPU node), or click **Stop this run**, then
      **Resume this run**. The resume must not redo the stages already marked *done*.

## A bad file (2 min)

- [ ] Save the demo CSV without its `AMT` column (or download any CSV that has no dose column) and
      upload it on page 1. Map nothing to AMT and click **Check the data**. A red message must say
      that AMT is required, and page 2 must not let you start.

## Report

Browser and version, operating system, the steps that failed, and a screenshot of any red
"exception" box.
