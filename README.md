# GNN-in-Medical-Imaging

M.Tech dissertation work on graph neural networks for medical imaging. The project is termed as **CXB** refers to Connectome eXplanation Benchmark.

CXB is a ground-truth benchmark for explainable AI on graph neural networks. A known signal is injected into 848 real-world graphs (116 nodes each) from 19 data sources, and a spurious source-specific signal is correlated with the label only durint the training process. This measures whether feature-attribution methods (saliency, Integrated Gradients, learned masks) finds the true signal or a spurious signal under domain shift, and compares fixes: batch-effect correction (ComBat) and counterfactual data augmentation (CF-Site).

**Keywords:** graph neural networks (GCN, BrainNetCNN), explainable AI, feature attribution, shortcut learning, spurious correlations, domain shift, out-of-distribution evaluation, counterfactual data augmentation, leave-one-domain-out cross-validation, statistical testing (bootstrap CIs, Holm correction), PyTorch (models and explainers implemented from scratch), scikit-learn, pytest, CUDA.

## CXB: do GNN explanations find the true signal or a spurious signal?

**Application: brain-network classification.** Explanations of brain-connectome classifiers are rarely checked against a known answer, and multi-site data lets a model learn the scanner instead of the disease. CXB (Connectome eXplanation Benchmark) makes the answer known:

1. **Planted answer:** a known effect is planted into real healthy-control connectomes from ABIDE I (848 subjects, 19 sites, AAL-116), so the 45 "disease" connections are known.
2. **Scanner shortcut:** a scanner effect sized from real site differences is linked to the label in training only.
3. **Scoring:** explanations are scored on whether they point at the planted effect or at the scanner; ComBat versions and counterfactual site training (CF-Site) are compared as fixes.

![The CXB pipeline](CXB/docs/figures/fig15_main_flow.png)

## Key findings

- **Explainers find a planted effect.** Without a shortcut, saliency recovers the planted connections as well as a t-test (AUPRC 0.80–0.81; chance 0.008).
- **Accuracy hides the shortcut; the explanation shows it.** From a 50% to a 90% scanner–label link, the scanner share of the explanation rises by 0.43 (MLP) and 0.22 (GCN) in all 10 splits, while test accuracy falls by only 0.04–0.07.
- **The models really use the scanner.** Reversing the scanner at test time drops the MLP to 0.45 and the GCN to 0.51 accuracy ([reliance tests](CXB/docs/reliance.md)).
- **The ComBat version decides the outcome.** CF-Site beats plain training (+0.15 AUPRC) and matches the best ComBat; with the true other-scanner scan it reaches 0.85–0.90, so the scanner model is the limit.

![Scanner share, disease recovery and accuracy as the shortcut strengthens](CXB/docs/figures/fig2_drift_lncs.png)

More: [all results](CXB/docs/results.md), [data summary](CXB/docs/data-summary.md), [full method flow](CXB/docs/figures/fig14_method_flow.png), [brain views of the drift](CXB/docs/figures/fig6_brain_drift.png).

## Code

```text
CXB/
  src/cxb/   planting, scanner decoy, ComBat, CF-Site, models, explainers and metrics, splits
  scripts/   the pipeline, from data download to figures and statistics
  tests/     unit tests
  docs/      result tables and figures
```

Data and experiment outputs are not included.

## Earlier explorations

[MLFGNN/](MLFGNN/) (head-and-neck cancer survival, synthetic data), [HNC GNN/](HNC%20GNN/), [AD-PopGraph/](AD-PopGraph/) (Alzheimer's disease, protocol only), [Retinal-GNN/](Retinal-GNN/) (retinal vessel robustness).

## Data acknowledgement

ABIDE I via the Preprocessed Connectomes Project. Please cite Di Martino et al., *Molecular Psychiatry* 19 (2014), and Craddock et al., *Frontiers in Neuroinformatics* (2013).
