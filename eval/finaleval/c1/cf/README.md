# C1 paired-image counterfactual evaluation

This directory is self-contained for the new counterfactual experiment: code,
LSF logs, generated images, metrics, frozen protocols, and LaTeX reports stay
under this directory.

The confirmatory comparison is GeneFlowV2 at CFG=2 versus the official GeneFlow
architecture trained with GeneFlowV2 hyperparameters. GeneFlowV2 CFG values 1, 3, and 4
are secondary settings and will be reported in the appendix.

The smoke test uses the first frozen pair by `pair_rank` from each of the ten
cross-category strata in `full_rna_category_control_v1`. It runs only A-to-B,
uses real-image inversion, replaces the complete 282-gene RNA profile, and
generates both global and source-ROI-composited residual counterfactuals.

Submit with:

```bash
mkdir -p eval/finaleval/c1/cf/logs
bsub < eval/finaleval/c1/cf/run_smoke_bsub.sh
```

The smoke gate is an engineering check only. It must not be used as a
confirmatory statistical result or to select favorable pairs. The completed
smoke run passed all engineering gates. Its primary global counterfactual
category-switch margin was `0.0498566` for GeneFlowV2 CFG=2 versus
`-0.00000334` for the GeneFlow baseline; 9/10 paired deltas were positive.
GeneFlowV2 CFG=2 reconstruction L1/SSIM were `0.01481`/`0.97988`.

The full experiment evaluates all 500 frozen pairs in both directions. A single
LSF job reserves one H100 and processes the baseline and GeneFlowV2 CFG=1/2/3/4
sequentially on that node. It stores every reconstruction, raw conditional
decode, global residual counterfactual, ROI residual counterfactual, metric,
hash manifest, and protocol under `results/full`, then performs the statistical
summary and writes the LaTeX report in the same job.

Submit the single-node full run with:

```bash
bsub < eval/finaleval/c1/cf/run_full_single_bsub.sh
```

The summary averages A-to-B and B-to-A within each pair, uses spatial-block
bootstrap confidence intervals and clustered one-sided sign-flip tests, and
macro-averages the ten cross-category combinations. `report/main_results.tex`
contains only the GeneFlow baseline and the preregistered CFG=2 comparison;
CFG=1/3/4 sensitivity results are written to `report/appendix_cfg.tex`.
