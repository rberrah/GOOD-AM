#!/usr/bin/env bash
# Start the GOOD AM interface:  ./run_ui.sh   (then open http://localhost:8501)
#   PORT=8600 ./run_ui.sh       another port
# Research use only (clinical_use=false).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
[ -x .venv/bin/streamlit ] || { echo "Run ./install.sh first."; exit 1; }
[ -f goodam.env ] || echo "Warning: goodam.env not found (run ./install.sh); Julia must then be on PATH."
exec .venv/bin/streamlit run app/streamlit_app.py --server.port "${PORT:-8501}" \
     --server.headless true --browser.gatherUsageStats false --server.address "${ADDRESS:-localhost}"
