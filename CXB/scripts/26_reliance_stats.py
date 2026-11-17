"""Statistics for the reliance and faithfulness tests (scripts/25_reliance.py), written to docs/reliance.md.

Unit of analysis = pseudo-label split (mean over seeds and folds), as in the rest of the project;
95% t-intervals over splits. Accuracy is pooled over test subjects.

    .venv\\Scripts\\python.exe scripts\\26_reliance_stats.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
# splits 0-2 (results/final/reliance) plus 3-9 (results/final/reliance_splits3-9)
df = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "results" / "final").glob("reliance*/reliance.csv"))], ignore_index=True)
ACC = ["acc_given", "acc_all_a", "acc_all_b", "acc_aligned", "acc_reversed",
       "remove_scanner_acc", "remove_planted_acc", "remove_random_acc", "remove_top45_acc"]
OTHER = ["flip_rate", "dprob_b_minus_a", "disease_auprc", "scanner_share", "mass_scanner", "mass_planted",
         "auroc_scanner", "remove_scanner_dprob", "remove_planted_dprob", "remove_random_dprob", "remove_top45_dprob"]


def per_split(g):
    out = {c: float((g[c] * g.n_test).sum() / g.n_test.sum()) for c in ACC}
    out.update({c: float(g[c].mean()) for c in OTHER})
    return pd.Series(out)


s = df.groupby(["model", "frac", "split"]).apply(per_split).reset_index()


def tci(x):
    x = np.asarray(x, float)
    m = x.mean()
    if len(x) < 2 or x.std(ddof=1) == 0:
        return m, m, m
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def fmt(x):
    m, lo, hi = tci(x)
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


lines = ["# Reliance and faithfulness tests (scripts/25_reliance.py, 26_reliance_stats.py)", "",
         "Train-only shortcut at rho = 0.5 (none) and 0.9; x2 planted effect; saliency; "
         f"{df.split.nunique()} splits x {df.seed.nunique()} seeds x {df.fold.nunique()} folds. "
         "Values: mean over splits [95% t-interval over splits]; accuracy pooled over test subjects.", ""]
for model in sorted(s.model.unique()):
    lines += [f"## {model.upper()}", "", "| Metric | rho = 0.5 | rho = 0.9 | Difference (0.9 - 0.5) |", "|---|---|---|---|"]
    a = s[(s.model == model) & (s.frac == 0.5)].set_index("split")
    b = s[(s.model == model) & (s.frac == 0.9)].set_index("split")
    for c in ACC + OTHER:
        lines.append(f"| {c} | {fmt(a[c])} | {fmt(b[c])} | {fmt(b[c] - a[c])} |")
    gap_a, gap_b = a.acc_aligned - a.acc_reversed, b.acc_aligned - b.acc_reversed
    lines += ["", f"Accuracy gap aligned - reversed: rho 0.5 {fmt(gap_a)}; rho 0.9 {fmt(gap_b)}.",
              f"Removal at rho 0.9, |change in patient probability|, scanner minus random: "
              f"{fmt(b.remove_scanner_dprob - b.remove_random_dprob)}; top-45 minus random: "
              f"{fmt(b.remove_top45_dprob - b.remove_random_dprob)}.", ""]
# link between explanation and reliance across runs (fold-averaged runs, rho = 0.9 and 0.5 pooled)
r = df.groupby(["model", "frac", "split", "seed"])[["scanner_share", "flip_rate", "mass_scanner"]].mean().reset_index()
for model in sorted(r.model.unique()):
    x = r[r.model == model]
    rho_s, p_s = stats.spearmanr(x.scanner_share, x.flip_rate)
    lines.append(f"{model.upper()}: Spearman(scanner share, flip rate) over {len(x)} runs = {rho_s:.2f} (p = {p_s:.3g}).")
(ROOT / "docs" / "reliance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
