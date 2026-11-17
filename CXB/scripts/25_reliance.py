"""Reliance and faithfulness tests: does the model use the scanner, and is the explanation faithful?

Same data, scanner assignment, seeds and training as the drift experiment (scripts/05_gate2.py,
train-only design), at rho = 0.5 and 0.9, MLP and GCN, splits 0-2 x seeds 0-2 x 10 folds. For each
trained model, on its test site:

E1, interventional reliance (does the model use the scanner?):
  - accuracy as given (test site 50/50), with every scan at scanner A, at scanner B,
    with the shortcut aligned (pseudo-patients at B, pseudo-controls at A) and reversed (patients at A,
    controls at B; the worst case);
  - flip rate: share of test subjects whose prediction changes when their scan is moved from scanner A
    to scanner B; mean change in the patient probability, p(B) - p(A).
E3, faithfulness of the explanation (removal without retraining): accuracy and mean |change in patient
  probability| after setting a set of 45 connections to their training mean: the scanner connections,
  the planted connections, 45 random untouched connections, and the 45 connections the model's own
  saliency ranks highest.
E4, rank-free explanation metrics: share of the total saliency on the scanner and on the planted
  connections; AUROC of the scanner connections against all others.
Also re-records accuracy, disease AUPRC and scanner share, to check the runs reproduce the drift results.
Group saliency maps are saved (npz) for later subject-level and other analyses.

    .venv\\Scripts\\python.exe -u scripts\\25_reliance.py            (full run)
    .venv\\Scripts\\python.exe -u scripts\\25_reliance.py --quick    (smoke test)
"""
import argparse
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

from cxb.data import load_roi_timeseries
from cxb.decoy import assign_scanner, build_decoy, top_share
from cxb.explain import EXPLAINERS, auprc, edge_scores
from cxb.models import MODELS, train_model
from cxb.planting import build_regions
from cxb.splits import BRAINOOD_FOLDS, site_fold

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=3)
    ap.add_argument("--split-start", type=int, default=0, help="first split (to add splits without rerunning earlier ones)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--fracs", default="0.5,0.9")
    ap.add_argument("--models", default="mlp,gcn")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--folds", type=int, default=len(BRAINOOD_FOLDS))
    ap.add_argument("--out", default="results/final/reliance")
    ap.add_argument("--quick", action="store_true", help="1 split, 1 seed, 2 folds, 40 epochs")
    args = ap.parse_args()
    if args.quick:
        args.splits, args.seeds, args.folds, args.epochs, args.out = 1, "0", 2, 40, "results/reliance_quick"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",")]
    fracs = [float(f) for f in args.fracs.split(",")]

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

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    saliency = EXPLAINERS["saliency"]
    rows, maps, keys = [], [], []
    print(f"reliance | splits {args.splits} | seeds {seeds} | rho {fracs} | {args.models} | {dev}", flush=True)
    t_start = time.time()
    for split in range(args.split_start, args.split_start + args.splits):
        p = build_regions(fc_all, dx, site, dead, load_ts, m=10, level="x2", split_seed=split, keep_ts=True)
        dec = build_decoy(p, load_ts, fc_all, dx, site, m=10, seed=split)
        k = int(p.inside.sum() // 2)
        fc_a = torch.tensor(p.fc, dtype=torch.float32, device=dev)
        fc_b = torch.tensor(dec.fc_b, dtype=torch.float32, device=dev)
        y_t = torch.tensor(p.y, dtype=torch.long, device=dev)
        planted_e = p.inside[iu]                       # edge masks (upper triangle)
        scanner_e = dec.inside[iu]
        untouched_e = ~(p.inside | p.incident | dec.inside | dec.incident)[iu]
        for frac in fracs:
            for seed in seeds:
                for fold in range(args.folds):
                    tr, va, te = site_fold(p.site, fold)
                    # identical scanner assignment to scripts/05_gate2.py (train-only design)
                    rng = np.random.default_rng([split, fold, int(frac * 100), False])
                    b = np.zeros(len(p.y), dtype=bool)
                    for part, f in ((tr, frac), (va, frac), (te, 0.5)):
                        b[part] = assign_scanner(p.y[part], p.site[part], f, rng)
                    bt = torch.tensor(b, device=dev)[:, None, None]
                    fc = torch.where(bt, fc_b, fc_a)
                    yte = y_t[te]
                    for name in args.models.split(","):
                        torch.manual_seed(seed)
                        model = MODELS[name](R, fc[tr].mean(0).cpu().numpy(), fc[tr].std(0).cpu().numpy()).to(dev)
                        model, best_epoch, _ = train_model(model, fc[tr], y_t[tr], fc[va], y_t[va],
                                                           epochs=args.epochs, seed=seed)

                        def prob(x):
                            with torch.no_grad():
                                return torch.softmax(model(x), 1)[:, 1]

                        def acc(x):
                            return float(((prob(x) > 0.5).long() == yte).float().mean())

                        x_given, x_a, x_b = fc[te], fc_a[te], fc_b[te]
                        pat = (yte == 1)[:, None, None]
                        x_aligned = torch.where(pat, x_b, x_a)
                        x_reversed = torch.where(pat, x_a, x_b)
                        pa, pb = prob(x_a), prob(x_b)
                        row = {"split": split, "seed": seed, "fold": fold, "frac": frac, "model": name,
                               "best_epoch": best_epoch, "n_test": len(te),
                               "acc_given": acc(x_given), "acc_all_a": acc(x_a), "acc_all_b": acc(x_b),
                               "acc_aligned": acc(x_aligned), "acc_reversed": acc(x_reversed),
                               "flip_rate": float(((pa > 0.5) != (pb > 0.5)).float().mean()),
                               "dprob_b_minus_a": float((pb - pa).mean())}
                        # explanation (group saliency) and the drift metrics, as in scripts/05_gate2.py
                        s = edge_scores(saliency(model, x_given)).detach().cpu().numpy().mean(0)
                        row.update({"disease_auprc": auprc(s, p.inside, p.incident),
                                    "scanner_share": top_share(s, dec.inside, k)})
                        # E4: rank-free metrics
                        tot = s.sum()
                        row.update({"mass_scanner": float(s[scanner_e].sum() / tot),
                                    "mass_planted": float(s[planted_e].sum() / tot),
                                    "auroc_scanner": float(roc_auc_score(scanner_e, s))})
                        # E3: removal (set to the training mean) without retraining
                        mu = fc[tr].mean(0)
                        top_e = np.zeros_like(scanner_e)
                        top_e[np.argsort(-s)[:k]] = True
                        rnd = np.random.default_rng([split, fold, seed, 99])
                        rand_e = np.zeros_like(scanner_e)
                        rand_e[rnd.choice(np.where(untouched_e)[0], size=k, replace=False)] = True
                        p0 = prob(x_given)
                        for set_name, emask in (("scanner", scanner_e), ("planted", planted_e),
                                                ("random", rand_e), ("top45", top_e)):
                            m2 = np.zeros((R, R), dtype=bool)
                            m2[iu[0][emask], iu[1][emask]] = True
                            m2 = torch.tensor(m2 | m2.T, device=dev)
                            xr = torch.where(m2[None], mu[None], x_given)
                            row[f"remove_{set_name}_acc"] = acc(xr)
                            row[f"remove_{set_name}_dprob"] = float((prob(xr) - p0).abs().mean())
                        rows.append(row)
                        maps.append(s.astype(np.float32))
                        keys.append((split, seed, fold, frac, name))
                print(f"split {split} rho {frac} seed {seed} done | {time.time() - t_start:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(out_dir / "reliance.csv", index=False)   # checkpoint
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "reliance.csv", index=False)
    np.savez_compressed(out_dir / "group_saliency_maps.npz", maps=np.stack(maps),
                        keys=np.array(keys, dtype=object), allow_pickle=True)
    cols = ["acc_given", "acc_aligned", "acc_reversed", "flip_rate", "dprob_b_minus_a", "disease_auprc",
            "scanner_share", "mass_scanner", "mass_planted", "auroc_scanner",
            "remove_scanner_dprob", "remove_planted_dprob", "remove_random_dprob", "remove_top45_dprob"]
    print(df.groupby(["model", "frac"])[cols].mean().round(3).T.to_string())
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
