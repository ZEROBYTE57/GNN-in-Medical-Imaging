"""Parity check of our ComBat (cxb.combat) against the reference neuroCombat package (CPU only).

Checks that our own ComBat matches a reference implementation. Real ABIDE connectivity, two sites (NYU, UM_1; all subjects), all 6,670
connections. Four versions: with/without empirical Bayes, with/without the diagnosis protected.
Both implementations fit and harmonise the same data; we report how close the outputs are.

    .venv\\Scripts\\python.exe scripts\\23_combat_parity.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from neuroCombat import neuroCombat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cxb import combat  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
d = np.load(ROOT / "data" / "processed" / "abide_rois_aal.npz", allow_pickle=True)
site, dx, fc = d["site"], d["dx"], d["fc"]
keep = np.isin(site, ["NYU", "UM_1"])
iu = np.triu_indices(fc.shape[1], 1)
X = fc[keep][:, iu[0], iu[1]].astype(np.float64)          # (n, 6670)
X = X[:, X.std(0) > 1e-8]                                  # drop constant (zero-signal) connections
batch = (site[keep] == "UM_1").astype(int)
y = (dx[keep] == 1).astype(float)
print(f"subjects {len(X)} (NYU {np.sum(batch == 0)}, UM_1 {np.sum(batch == 1)}), connections {X.shape[1]}")

rows = []
for eb in (False, True):
    for protect in (False, True):
        cov = y[:, None] if protect else None
        ours = combat.harmonise(combat.fit(X, batch, covariates=cov, eb=eb), X, batch, covariates=cov)
        covars = pd.DataFrame({"batch": batch, "dx": y})
        ref = neuroCombat(dat=X.T, covars=covars, batch_col="batch",
                          categorical_cols=["dx"] if protect else None, eb=eb, parametric=True)["data"].T
        corr = np.corrcoef((ours - X).ravel(), (ref - X).ravel())[0, 1]   # agreement of the corrections
        rel = np.abs(ours - ref).max() / np.abs(ref - X).max()
        rows.append({"eb": eb, "protected": protect, "max_abs_diff": np.abs(ours - ref).max(),
                     "max_diff_vs_largest_correction": rel, "corr_of_corrections": corr})
out = pd.DataFrame(rows)
print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
(ROOT / "docs" / "combat_parity.md").write_text(
    "# ComBat parity check (scripts/23_combat_parity.py)\n\n"
    "Our ComBat versus neuroCombat on real ABIDE connectivity (NYU and UM_1, all subjects, all non-constant "
    "connections). `corr_of_corrections`: correlation between the two implementations' corrections "
    "(harmonised minus raw); `max_diff_vs_largest_correction`: largest difference relative to the largest "
    "correction.\n\n| " + " | ".join(out.columns) + " |\n|" + "---|" * len(out.columns) + "\n"
    + "\n".join("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |"
                for r in out.itertuples(index=False)) + "\n", encoding="utf-8")
print("written docs/combat_parity.md")
