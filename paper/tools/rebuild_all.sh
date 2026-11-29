#!/usr/bin/env bash
# Maintainer: rebuild everything that came from the thesis repository, in the right order.
#   paper/tools/rebuild_all.sh /path/to/pk-digital-twin-thesis /path/to/_chk
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$HERE/export_from_thesis.sh" "$1"       # snapshots from the public twins (wipes paper/snapshots/)
"$HERE/copy_from_chk.sh" "$2"            # submitted launchers and FOCEi code, after the scan
python3 "$HERE/collect_published.py" "$1"  # published numbers
python3 "$HERE/redact_comments.py" "$HERE/../snapshots"
python3 "$HERE/redact_comments.py" "$HERE/../launchers"
