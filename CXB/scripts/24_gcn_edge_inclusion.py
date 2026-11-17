"""How often the planted and the scanner connections are part of the GCN's graph (CPU only).

Checks whether the GCN's lower scanner share could come from its sparse graph. The GCN's graph keeps, per subject,
the strongest 20% of connections by |r| (models.GCN.adjacency); its node features are the full
connectivity rows, so every connection reaches the model in any case. Here: the share of the 45 planted
and the 45 scanner connections that fall in that graph, at x2, for scanner A and scanner B, splits 0-2
(the drift experiment's data). Same data construction as scripts/05_gate2.py. No model is trained.

    .venv\\Scripts\\python.exe scripts\\24_gcn_edge_inclusion.py
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from cxb.data import load_roi_timeseries
from cxb.decoy import build_decoy
from cxb.planting import build_regions

ROOT = Path(__file__).resolve().parents[1]
DENSITY = 0.2

cfg = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text())
atlas = cfg["abide"]["main_atlas"]
raw = ROOT / cfg["paths"]["raw"] / cfg["abide"]["pipeline"] / cfg["abide"]["strategy"] / atlas
d = np.load(ROOT / "data" / "processed" / f"abide_{atlas}.npz", allow_pickle=True)
fc_all, dx, site, dead, fid = d["fc"], d["dx"], d["site"], d["n_dead_rois"], d["file_id"]
R = fc_all.shape[1]
iu = np.triu_indices(R, 1)


@lru_cache(maxsize=None)
def load_ts(i):
    return load_roi_timeseries(raw / f"{fid[i]}_{atlas}.1D")


def in_graph(fc):
    """(n, R, R) -> (n, R, R) bool: the GCN's per-subject graph (strongest DENSITY share of |r|)."""
    a = np.abs(fc) * (1 - np.eye(R))
    k = int(round(DENSITY * R * (R - 1)))
    thr = -np.sort(-a.reshape(len(a), -1), axis=1)[:, k - 1]
    keep = a >= thr[:, None, None]
    return keep | keep.transpose(0, 2, 1)


rows = []
for split in range(3):
    p = build_regions(fc_all, dx, site, dead, load_ts, m=10, level="x2", split_seed=split, keep_ts=True)
    dec = build_decoy(p, load_ts, fc_all, dx, site, m=10, seed=split)
    for version, fc in (("A", p.fc), ("B", dec.fc_b)):
        g = in_graph(fc)
        for name, mask in (("planted", p.inside), ("scanner", dec.inside)):
            for grp, sel in (("pseudo-patients", p.y == 1), ("pseudo-controls", p.y == 0)):
                rows.append((split, version, name, grp, g[sel][:, mask].mean()))
        rows.append((split, version, "all", "all", g[:, iu[0], iu[1]].mean()))
    print(f"split {split} done", flush=True)

import pandas as pd  # noqa: E402

df = pd.DataFrame(rows, columns=["split", "scanner", "connections", "group", "share_in_graph"])
summary = df.groupby(["scanner", "connections", "group"]).share_in_graph.mean().round(3)
print(summary.to_string())
lines = ["# GCN edge inclusion (scripts/24_gcn_edge_inclusion.py)", "",
         "Share of connections inside the GCN's per-subject graph (strongest 20% by |r|), x2, splits 0-2, "
         "mean over subjects and splits. The node features are full connectivity rows, so every connection "
         "reaches the GCN regardless.", "", "| Scanner version | Connections | Group | Share in graph |", "|---|---|---|---|"]
lines += [f"| {a} | {b} | {c} | {v:.3f} |" for (a, b, c), v in summary.items()]
(ROOT / "docs" / "gcn_edge_inclusion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("written docs/gcn_edge_inclusion.md")
