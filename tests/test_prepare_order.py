"""prepare() writes subjects in numeric order when the IDs are numbers. Run with:
.venv/bin/python tests/test_prepare_order.py

The engine reads its subjects in file order and groups integer IDs in numeric order; a file sorted as
text (1, 10, 11, ..., 2) paired one subject's random effects with another's covariates.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from goodam_core import ROLES, prepare  # noqa: E402

roles = {r: "" for r in ROLES}
roles.update(ID="ID", TIME="TIME", DV="DV", AMT="AMT")


def ids(df):
    return list(dict.fromkeys(prepare(df, roles, [])[0]["ID"]))


rows = []
for i in [3, 12, 1, 10, 2, 11]:
    rows += [{"ID": i, "TIME": 0.0, "DV": None, "AMT": 100.0},
             {"ID": i, "TIME": 1.0, "DV": 1.0, "AMT": 0.0}]
df = pd.DataFrame(rows)
assert ids(df) == ["1", "2", "3", "10", "11", "12"], ids(df)

df_txt = df.assign(ID=df["ID"].map(lambda i: f"S{i}"))
assert ids(df_txt) == ["S1", "S10", "S11", "S12", "S2", "S3"], ids(df_txt)
print("ok")
