<div align="center">

<h1>GeneFlowV2</h1>

<h3>RNA-Controllable Histology Generation and Counterfactual Editing</h3>

<p><b>ICLR 2027</b></p>

<p>
Changlu Guo<sup>1</sup> &nbsp;·&nbsp;
Anders Nymark Christensen<sup>1</sup> &nbsp;·&nbsp;
Anders Dahl<sup>1</sup> &nbsp;·&nbsp;
Lequan Yu<sup>2</sup> &nbsp;·&nbsp;
Morten Rieger Hannemose<sup>1</sup>
</p>

<p><sup>1</sup>Technical University of Denmark (DTU) &nbsp;&nbsp;&nbsp; <sup>2</sup>The University of Hong Kong</p>

<p>
<a href="https://openreview.net/forum?id=UjbhM3TSyJ"><img src="https://img.shields.io/badge/Paper-OpenReview-8C1B13?style=for-the-badge" alt="Paper"></a>
<a href="https://clguo.github.io/GeneFlowV2/"><img src="https://img.shields.io/badge/Project-Page-1F6FEB?style=for-the-badge" alt="Project page"></a>
<a href="https://huggingface.co/ChangluGuo/GeneFlowV2"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-GeneFlowV2-FFB000?style=for-the-badge" alt="Models"></a>
<a href="https://huggingface.co/datasets/ChangluGuo/GeneFlowV2-Xenium-Melanoma"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-Xenium%20C1%20%7C%20C2%20%7C%20P1-FF8A00?style=for-the-badge" alt="Xenium data"></a>
<a href="https://huggingface.co/datasets/ChangluGuo/GeneFlowV2-HEST1K"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-HEST--1K%20%7C%20TENX125-FF8A00?style=for-the-badge" alt="HEST-1K data"></a>
</p>

<p>
<img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
<img src="https://img.shields.io/badge/PyTorch-2.2.2-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.2.2">
<img src="https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white" alt="CUDA 12.1">
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2EA44F" alt="MIT license"></a>
</p>

<img src="assets/teaser.jpg" width="96%" alt="Matched-noise generation from two RNA profiles">

<p><i>Same initial noise, two different single-cell RNA profiles. GeneFlow's output barely changes with the RNA (near-black difference maps), while GeneFlowV2's morphology follows the transcriptome.</i></p>

</div>

---

## Overview

Spatial transcriptomics aligns gene expression with histopathological morphology, which makes it possible to study how molecular states translate into visible phenotypes. RNA-conditioned image generators, however, can produce realistic tissue while largely ignoring their transcriptomic input: under a fixed noise seed, changing the RNA barely changes the image.

**GeneFlowV2** is a rectified-flow framework that turns single-cell RNA into an active control signal for histology. From a single cell's expression profile it generates a 256 × 256 H&E patch, with an auxiliary DAPI channel, and supports three uses of the RNA condition:

- **RNA-conditioned generation** of cell-level H&E histology;
- **targeted *in silico* perturbation** of gene programs, with graded dose;
- **source-anchored counterfactual editing** of real H&E patches, which predicts how an observed patch would look under an alternative RNA profile.

All models are retrained and evaluated under one **spatially guarded protocol** on three 100K-scale Xenium skin-melanoma datasets, a 1M-cell, 8-organ subset of HEST-1K, and the unseen-patient TENX125 slide (zero-shot).

## Highlights

<table>
<tr>
<td align="center" width="25%"><h2>2.54×</h2>image → RNA retrieval<br><sub>MRR@32 on Xenium C1<br>0.125 → 0.318</sub></td>
<td align="center" width="25%"><h2>−50.6%</h2>UNI2-h FID<br><sub>HEST-1K, 1M cells, 8 organs<br>148.21 → 73.18</sub></td>
<td align="center" width="25%"><h2>55.4%</h2>matched-noise RNA Top-1<br><sub>Xenium C1<br>GeneFlow: 20.0%</sub></td>
<td align="center" width="25%"><h2>4.5×</h2>counterfactual target matching<br><sub>RNA Top-1 on Xenium C1<br>7.75% → 35.25%</sub></td>
</tr>
</table>

## Method

<p align="center"><img src="assets/architecture.png" width="100%" alt="GeneFlowV2 architecture"></p>

GeneFlowV2 keeps the conditional rectified-flow formulation of GeneFlow and redesigns how RNA is **represented**, **injected** and **supervised**.

| Component | Design |
|:--|:--|
| **Gene-aware RNA encoder** | One token per gene: a learned gene-identity embedding plus an MLP of its expression value, contextualized by a gene-token Transformer. A learned query attention-pools the tokens into a global RNA embedding. |
| **Dual-path conditioning** | *Global*: block-wise modulation of the U-Net. *Spatial*: gated cross-attention after every U-Net block at 32 × 32 and 16 × 16, where image features attend to a cell-summary token and the tokens of up to *K* = 128 nonzero genes with the largest absolute expression. |
| **RNA-sensitive flow matching** | A matched-versus-shuffled RNA ranking loss: at the same noisy state, the matched RNA must predict the flow velocity better than a deranged batch partner. It is applied for *t* ~ U(0, 0.25) with λ<sub>rank</sub> = 0.5, and its gradients reach only the RNA encoder, global adapters and spatial cross-attention, so the image backbone cannot satisfy it alone. |
| **Counterfactual editing** | A real H&E patch is inverted under its own RNA, and the shared inverted state is decoded once under the source RNA (reconstruction) and once under a target RNA (edit); both directions use 50 explicit-Euler steps. Reconstruction and edit differ only in the RNA condition. |

## Results

### Image quality, paired fidelity and image-to-RNA cycle consistency

<table>
<thead>
<tr><th rowspan="2" align="left">Dataset</th><th rowspan="2" align="left">Method</th><th colspan="3">Distributional quality</th><th colspan="3">Paired morphological fidelity</th><th colspan="3">Image&nbsp;→&nbsp;RNA cycle consistency</th></tr>
<tr><th>Inception FID&nbsp;↓</th><th>UNI2-h FID&nbsp;↓</th><th>Spatial Energy&nbsp;↑</th><th>UNI2-h Cosine&nbsp;↑</th><th>LPIPS&nbsp;↓</th><th>FeatDist&nbsp;↓</th><th>Top-5@32 (%)&nbsp;↑</th><th>MRR@32&nbsp;↑</th><th>Gene Pearson&nbsp;↑</th></tr>
</thead>
<tbody>
<tr><td rowspan="2" align="left"><b>Xenium C1</b></td><td align="left">GeneFlow</td><td align="center">31.11</td><td align="center">65.71</td><td align="center">0.813</td><td align="center">0.444</td><td align="center">0.409</td><td align="center">15.98</td><td align="center">15.40</td><td align="center">0.125</td><td align="center">−0.002</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center"><b>27.33</b></td><td align="center"><b>58.84</b></td><td align="center"><b>0.951</b></td><td align="center"><b>0.526</b></td><td align="center">0.409</td><td align="center"><b>14.75</b></td><td align="center"><b>53.14</b></td><td align="center"><b>0.318</b></td><td align="center"><b>0.222</b></td></tr>
<tr><td rowspan="2" align="left"><b>Xenium C2</b></td><td align="left">GeneFlow</td><td align="center"><b>32.65</b></td><td align="center">43.50</td><td align="center">0.816</td><td align="center">0.633</td><td align="center">0.453</td><td align="center">15.40</td><td align="center">37.65</td><td align="center">0.246</td><td align="center">0.178</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center">32.90</td><td align="center"><b>40.22</b></td><td align="center"><b>0.836</b></td><td align="center"><b>0.645</b></td><td align="center"><b>0.452</b></td><td align="center"><b>15.26</b></td><td align="center"><b>48.52</b></td><td align="center"><b>0.315</b></td><td align="center"><b>0.255</b></td></tr>
<tr><td rowspan="2" align="left"><b>Xenium P1</b></td><td align="left">GeneFlow</td><td align="center">12.92</td><td align="center">35.13</td><td align="center">0.851</td><td align="center">0.475</td><td align="center"><b>0.475</b></td><td align="center">14.47</td><td align="center">15.92</td><td align="center">0.128</td><td align="center">0.000</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center"><b>9.94</b></td><td align="center"><b>31.75</b></td><td align="center"><b>0.881</b></td><td align="center"><b>0.513</b></td><td align="center">0.476</td><td align="center"><b>14.09</b></td><td align="center"><b>34.18</b></td><td align="center"><b>0.227</b></td><td align="center"><b>0.118</b></td></tr>
<tr><td rowspan="2" align="left"><b>HEST-1K</b></td><td align="left">GeneFlow</td><td align="center">46.47</td><td align="center">148.21</td><td align="center">0.865</td><td align="center">0.320</td><td align="center">0.412</td><td align="center">15.99</td><td align="center">15.61</td><td align="center">0.126</td><td align="center">0.000</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center"><b>22.87</b></td><td align="center"><b>73.18</b></td><td align="center"><b>0.879</b></td><td align="center"><b>0.479</b></td><td align="center"><b>0.393</b></td><td align="center"><b>13.93</b></td><td align="center"><b>49.19</b></td><td align="center"><b>0.304</b></td><td align="center"><b>0.224</b></td></tr>
<tr><td rowspan="2" align="left"><b>TENX125<br><sub>zero-shot</sub></b></td><td align="left">GeneFlow</td><td align="center">92.49</td><td align="center">166.23</td><td align="center">0.420</td><td align="center">0.351</td><td align="center">0.375</td><td align="center">15.36</td><td align="center">16.14</td><td align="center">0.126</td><td align="center">−0.001</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center"><b>18.94</b></td><td align="center"><b>92.55</b></td><td align="center"><b>0.932</b></td><td align="center"><b>0.516</b></td><td align="center"><b>0.315</b></td><td align="center"><b>11.98</b></td><td align="center"><b>24.08</b></td><td align="center"><b>0.178</b></td><td align="center"><b>0.085</b></td></tr>
</tbody>
</table>

<sub>Spatially guarded validation splits; every method is retrained on the same partition. GeneFlowV2 at <i>w</i><sub>CFG</sub> = 2. Cycle metrics use dataset-specific UNI2-h H&E-to-RNA predictors that are trained once and then frozen. TENX125 is evaluated zero-shot with the HEST-1K models.</sub>

<p align="center"><img src="assets/qualitative.jpg" width="100%" alt="Qualitative comparison"></p>

### RNA controllability and counterfactual editing

<p align="center"><img src="assets/counterfactual.jpg" width="100%" alt="Matched-noise control and counterfactual editing"></p>

<p align="center"><sub><b>(a)</b> Matched-noise generation from RNA profiles A and B. <b>(b)</b> Source-anchored counterfactual editing: reconstruction under the source RNA versus the edit under a target RNA. The target reference is used for evaluation only and is never an input.</sub></p>

<details>
<summary><b>Full controllability and counterfactual table</b></summary>
<br>

<table>
<thead>
<tr><th rowspan="2" align="left">Dataset</th><th rowspan="2" align="left">Method</th><th rowspan="2"><i>w</i><sub>CFG</sub></th><th colspan="3">Matched-noise RNA control</th><th colspan="4">Source-anchored counterfactual editing</th></tr>
<tr><th>cFID&nbsp;↓</th><th>RNA Top-1 (%)&nbsp;↑</th><th>RNA Alignment&nbsp;↑</th><th>cFID&nbsp;↓</th><th>RNA Top-1 (%)&nbsp;↑</th><th>UNI2-h Top-1 (%)&nbsp;↑</th><th>Source SSIM</th></tr>
</thead>
<tbody>
<tr><td rowspan="3" align="left"><b>Xenium C1</b></td><td align="left">GeneFlow</td><td align="center">–</td><td align="center">163.79</td><td align="center">20.00</td><td align="center">−0.001</td><td align="center">158.58</td><td align="center">7.75</td><td align="center">12.75</td><td align="center">0.969</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center">1</td><td align="center"><b>134.20</b></td><td align="center">46.48</td><td align="center">0.255</td><td align="center"><b>136.43</b></td><td align="center">26.50</td><td align="center">24.00</td><td align="center">0.941</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center">2</td><td align="center">140.93</td><td align="center"><b>55.39</b></td><td align="center"><b>0.293</b></td><td align="center">137.55</td><td align="center"><b>35.25</b></td><td align="center"><b>33.00</b></td><td align="center">0.906</td></tr>
<tr><td rowspan="3" align="left"><b>Xenium C2</b></td><td align="left">GeneFlow</td><td align="center">–</td><td align="center">122.76</td><td align="center">41.02</td><td align="center">0.195</td><td align="center">144.77</td><td align="center">14.86</td><td align="center">17.78</td><td align="center">0.985</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center">1</td><td align="center">116.68</td><td align="center">47.36</td><td align="center">0.267</td><td align="center">130.64</td><td align="center">31.94</td><td align="center">26.53</td><td align="center">0.954</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center">2</td><td align="center"><b>113.86</b></td><td align="center"><b>51.95</b></td><td align="center"><b>0.295</b></td><td align="center"><b>121.23</b></td><td align="center"><b>43.47</b></td><td align="center"><b>37.08</b></td><td align="center">0.918</td></tr>
<tr><td rowspan="3" align="left"><b>Xenium P1</b></td><td align="left">GeneFlow</td><td align="center">–</td><td align="center">134.51</td><td align="center">14.34</td><td align="center">0.001</td><td align="center"><b>128.54</b></td><td align="center">15.08</td><td align="center">20.73</td><td align="center">0.980</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center">1</td><td align="center">111.17</td><td align="center">24.08</td><td align="center">0.107</td><td align="center">130.22</td><td align="center">19.15</td><td align="center">24.01</td><td align="center">0.963</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center">2</td><td align="center"><b>105.86</b></td><td align="center"><b>29.13</b></td><td align="center"><b>0.127</b></td><td align="center">131.21</td><td align="center"><b>20.73</b></td><td align="center"><b>25.40</b></td><td align="center">0.947</td></tr>
<tr><td rowspan="3" align="left"><b>HEST-1K</b></td><td align="left">GeneFlow</td><td align="center">–</td><td align="center">312.91</td><td align="center">25.00</td><td align="center">−0.000</td><td align="center">390.29</td><td align="center">10.62</td><td align="center">0.21</td><td align="center">0.996</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center">1</td><td align="center">228.53</td><td align="center">47.46</td><td align="center">0.204</td><td align="center">358.26</td><td align="center">17.50</td><td align="center">5.62</td><td align="center">0.969</td></tr>
<tr><td align="left"><b>GeneFlowV2</b></td><td align="center">2</td><td align="center"><b>210.38</b></td><td align="center"><b>53.17</b></td><td align="center"><b>0.244</b></td><td align="center"><b>339.76</b></td><td align="center"><b>31.04</b></td><td align="center"><b>12.08</b></td><td align="center">0.936</td></tr>
</tbody>
</table>

<sub>All metrics use complete RGB patches and are macro-averaged over the requested target categories. cFID is computed in UNI2-h feature space. RNA Top-1 and UNI2-h Top-1 measure nearest-centroid target matching in predicted-RNA and image-feature space. Source SSIM measures preservation of the real source patch. "Counterfactual" denotes model-predicted morphology under an alternative observed RNA profile, not an experimentally established causal effect.</sub>

</details>

## Released models and data

| Dataset | Tissue | Genes | Image–gene pairs | Split (train / val / guard) | Checkpoint |
|:--|:--|--:|--:|:--|:--|
| Xenium C1 | skin melanoma | 282 | 100,597 | 80,197 / 20,049 / 351 | `C1/best_checkpoint.pt` |
| Xenium C2 | skin melanoma | 382 | 63,089 | 50,427 / 12,607 / 55 | `C2/best_checkpoint.pt` |
| Xenium P1 | skin melanoma | 5,006 | 91,099 | 68,833 / 18,548 / 3,718 | `P1/best_checkpoint.pt` |
| HEST-1K | 14 FFPE slides, 8 organs | 377 | 1,048,973 | 828,287 / 207,072 / 13,614 | `HEST1K/checkpoint_epoch_12.pt` |
| TENX125 | tonsil, unseen patient | 377 | 8,192 | zero-shot evaluation panel | HEST-1K checkpoint |

- **Weights:** [`ChangluGuo/GeneFlowV2`](https://huggingface.co/ChangluGuo/GeneFlowV2): the four checkpoints with their run configs, and the H&E-to-RNA evaluators (`evaluators/`).
- **Xenium data:** [`ChangluGuo/GeneFlowV2-Xenium-Melanoma`](https://huggingface.co/datasets/ChangluGuo/GeneFlowV2-Xenium-Melanoma): C1, C2 and P1 crops, expression and the spatially guarded splits.
- **HEST-1K data:** [`ChangluGuo/GeneFlowV2-HEST1K`](https://huggingface.co/datasets/ChangluGuo/GeneFlowV2-HEST1K): the HEST-1K subset with its split, and the TENX125 zero-shot panel.

| Split file | Dataset |
|:--|:--|
| `c1_spatial_80_20_seed42.json` | C1 |
| `split_manifest_seed42.json` | C2 |
| `p1_he2rna_outer_multiblock_stratified_80_20_seed424242.json` | P1 |
| `HEST1K/paired_377_fullsamples_v2/split_manifest_seed42.json` | HEST-1K |
| `HEST1K/tenx125_zeroshot_v1/panel/panel_manifest.json` | TENX125 |

## Getting started

### Installation

The paper's results were produced with Python 3.11, PyTorch 2.2.2 and CUDA 12.1. `environment/pip_freeze_server.txt` is the complete package list of that environment:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r environment/pip_freeze_server.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

`requirements.txt` is the shorter dependency list of the original repository.

### Download weights and data

```bash
pip install -U huggingface_hub
hf download ChangluGuo/GeneFlowV2 --local-dir weights
hf download ChangluGuo/GeneFlowV2-Xenium-Melanoma --repo-type dataset --local-dir data/xenium
hf download ChangluGuo/GeneFlowV2-HEST1K --repo-type dataset --local-dir HEST1K   # gated: accept the terms on the dataset page first
python scripts/unpack_xenium.py data/xenium/C1   # repeat for C2 and P1
```

The HEST-1K download fills `HEST1K/paired_377_fullsamples_v2/` and `HEST1K/tenx125_zeroshot_v1/`, next to the code that reads them.

### Inference

`scripts/infer.py` downloads a checkpoint from the Hugging Face Hub and generates one H&E image per cell from its RNA alone, with the paper's sampler (C1 / C2 / P1: DOPRI5; HEST-1K: 50 Euler steps), *w*<sub>CFG</sub> = 2 and generation seed 1000. No real images are needed.

```bash
# C1 / C2 / P1: RNA from the dataset's AnnData, first 16 validation cells
python scripts/infer.py --model C1 --adata data/xenium/C1/adata.h5ad \
  --cell_ids_file data/xenium/C1/c1_spatial_80_20_seed42.json --max_cells 16 --output_dir outputs/c1

# HEST-1K checkpoint on the TENX125 zero-shot panel
python scripts/infer.py --model HEST1K --hest_root HEST1K/tenx125_zeroshot_v1 \
  --cell_ids_file HEST1K/tenx125_zeroshot_v1/panel/panel_manifest.json --output_dir outputs/tenx125

# Your own cells: an AnnData of raw counts with the HEST-1K genes (gene symbols as var_names)
python scripts/infer.py --model HEST1K --adata my_cells.h5ad --output_dir outputs/mine
```

For C1 / C2 / P1 the AnnData must hold expression processed like the released `adata.h5ad`. `--fill_missing_genes` sets genes absent from the input to zero and masks them out. Images are written to `OUTPUT_DIR/generated_rgb/seed_1000/` and listed in `OUTPUT_DIR/generated.csv`.

### Training

`scripts/train_from_config.py` rebuilds the exact training command from a released run config and checks it against that config before starting, so batch size, epochs and early-stopping patience follow each run (C1: 8 / 50 / 15; C2: 8 / 80 / 5; P1: 4 / 50 / 5; HEST-1K: 8 / 50 / 5).

```bash
# Xenium C1 (C2 and P1 likewise, with their own folder and split file)
python scripts/train_from_config.py --config weights/C1/geneflowv4_config.json \
  --adata data/xenium/C1/adata.h5ad \
  --image_paths data/xenium/C1/cell_image_paths_local.json \
  --split_manifest data/xenium/C1/c1_spatial_80_20_seed42.json \
  --output_dir runs/c1

# HEST-1K
python scripts/train_from_config.py --config weights/HEST1K/geneflowv4_config.json \
  --hest_root HEST1K/paired_377_fullsamples_v2 \
  --split_manifest HEST1K/paired_377_fullsamples_v2/split_manifest_seed42.json \
  --output_dir runs/hest1k
```

Add `--dry_run` to print the command without running it.

> [!NOTE]
> In the code the model is called `geneflowv4` / `GeneFlowV4`; it is the model the paper calls GeneFlowV2.

## Reproducing the paper

### Evaluation sets

```bash
# C1 / C2 / P1: seed 1000, DOPRI5, CFG 2.0 (GUIDANCE_SCALE=1.0 for the w = 1 results)
bash scripts/generate_xenium.sh C1 weights/C1/best_checkpoint.pt \
  data/xenium/C1/adata.h5ad data/xenium/C1/cell_image_paths_local.json \
  data/xenium/C1/c1_spatial_80_20_seed42.json outputs/c1_cfg2

# HEST-1K (20 shards) and TENX125 zero-shot (3 shards): seed 1000, 50 Euler steps, CFG 2.0
for i in $(seq 0 19); do bash scripts/generate_hest1k.sh hest1k weights/HEST1K/checkpoint_epoch_12.pt outputs/hest1k $i 20; done
for i in 0 1 2; do bash scripts/generate_hest1k.sh tenx125 weights/HEST1K/checkpoint_epoch_12.pt outputs/tenx125 $i 3; done
```

### Evaluation

The scripts below produced the results in the paper. They read their inputs (generated images, panels, checkpoints) from the paths named at the top of each file or in the `.sh` launcher next to it, and require the frozen UNI2-h encoder and the H&E-to-RNA evaluators described below.

| Experiment | Scripts |
|:--|:--|
| Image quality, paired fidelity, image-to-RNA cycle | C1: `eval/finaleval/c1/evaluate_geneflowv4.py`, `evaluate_geneflow.py` (core in `finaleval_core.py`)<br>P1: `eval/finaleval/p1/evaluate_geneflowv4_k128_multiblock_9metrics.py`, `evaluate_geneflow_multiblock_dopri5_conditional_9metrics.py`<br>HEST-1K: `eval/finaleval/hest1k/evaluate_geneflowv2_fullsamples_9metrics.py`, `evaluate_geneflow_fullsamples_9metrics.py`<br>Cycle metrics with the full-patch evaluators: `eval/finaleval/paper_report/full_patch_he2rna/evaluate_full_patch_rna3.py` |
| RNA controllability and counterfactual editing | C1 / C2 / P1: `eval/finaleval/{c1,c2,p1}/newrnacontrol/` and `newcf/`, one script per stage (panel, generation, evaluation, image quality, summary); C2 and P1 include the numbered `0*_*.sh` stage launchers, C1 `newrnacontrol/05_full_pipeline_h100_bsub.sh`<br>P1 with the released checkpoint: `eval/finaleval/p1/*multiblock*`<br>HEST-1K: `HEST1K/paired_377_fullsamples_v2/newrnacontrol/` and `newcf/` (`run_epoch12_*.sh`) |
| Targeted RNA perturbation (C1) | `eval/finaleval/c1/perturbation/`: `run_best_program_screen.py`, `_pilot.py`, `_confirm.py`, `run_best_program_geneflowv2_cfg1.py`, `run_best_program_geneflow*.py`, then `summarize_best_program_method_comparison.py` (CFG 2) and `summarize_best_program_matched_cfg1_comparison.py` (CFG 1) |
| Within-type control (C1) | `eval/finaleval/c1/withintypecontrol/` |
| Ablations (C1) | `eval/finaleval/c1/evaluate_all_ablations.py`, `evaluate_path_ablation.py`, `eval/finaleval/paper_report/full_patch_he2rna/evaluate_full_patch_ablation_rna3.py` |
| H0-mini evaluator robustness | `eval/finaleval/paper_report/full_patch_he2rna/recompute_top5_at_32.py` |
| Crop overlap under random splits | `rectified/audit_official_geneflow_spatial_leakage.py` |
| GeneFlow baseline images | `eval/geneflow_official_arch_v4_hparams_evaluate_image_quality.py`, `eval/finaleval/{c2,p1}/generate_images.py` |

The GeneFlow baseline checkpoints and the H0-mini evaluator are not part of this release.

### H&E-to-RNA evaluators

The RNA-consistency metrics rely on dataset-specific H&E-to-RNA evaluators built on [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h). Each was fitted on real pairs from the training region of its dataset's released split and then frozen. Because UNI2-h may not be redistributed, `evaluators/` on the Hub holds only the parts trained for the paper (the two fine-tuned last UNI2-h blocks and the linear head). `scripts/build_he2rna_evaluator.py` merges them with the official UNI2-h weights into the exact evaluator used in the paper:

```bash
hf auth login   # with an account that has been granted access to MahmoodLab/UNI2-h
python scripts/build_he2rna_evaluator.py --dataset C1 --output evaluators/C1/best_he2rna_validator.pt   # C2, P1, HEST1K alike
# or from local files: --part weights/evaluators/C1/he2rna_evaluator_finetuned_part.pt --uni2h /path/to/UNI2-h
```

```python
from src.he2rna_validator import load_he2rna_validator
model, checkpoint = load_he2rna_validator("evaluators/C1/best_he2rna_validator.pt", device)
# input: complete 256x256 RGB patches in [0, 1]
# output: genes standardized with checkpoint["gene_mean"] / checkpoint["gene_std"], in the order checkpoint["gene_names"]
```

HEST-1K has two evaluators: the fine-tuned one (RNA control and counterfactual editing) and `uni2h_ridge_readout.npz` (HEST-1K and TENX125 RNA-consistency metrics). The latter is a ridge readout (α = 10) on frozen UNI2-h features and needs no rebuilding: L2-normalize each image's UNI2-h feature, then prediction = feature @ `weight` + `intercept`, in genes standardized with `gene_mean` / `gene_std`.

## Repository structure

```text
GeneFlowV2/
├── src/            model (geneflowv4_model.py), data loaders, spatially guarded splits, H&E-to-RNA evaluator
├── rectified/      training (geneflowv4_train.py), sampling and image-quality evaluation
├── HEST1K/         HEST-1K and TENX125 data preparation, generation and evaluation
├── eval/           evaluation of every experiment in the paper
├── utils/          Xenium data preparation
├── scripts/        portable launchers: inference, training, generation, evaluator rebuild
├── environment/    complete package list of the paper's environment
└── assets/         figures used in this README
```

Outside `scripts/`, `environment/` and `assets/`, every file is the code that trained and evaluated the paper's models, at its original relative path; the `*.sh` files next to the Python scripts are the LSF launchers we used and contain our cluster's absolute paths. `eval/finaleval/c2/finaleval_core.py`, `cf/` and `rna_control/` hold only the shared functions that the C2 `newrnacontrol/` and `newcf/` scripts import.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{guo2027geneflowv2,
  title     = {GeneFlowV2: RNA-Controllable Histology Generation and Counterfactual Editing},
  author    = {Guo, Changlu and Christensen, Anders Nymark and Dahl, Anders and Yu, Lequan and Hannemose, Morten Rieger},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=UjbhM3TSyJ}
}
```

## License

The code is released under the MIT license (see [`LICENSE`](LICENSE)). The HEST-1K checkpoint and data are additionally subject to HEST-1K's CC BY-NC-SA 4.0 license. The H&E-to-RNA evaluators contain weights fine-tuned from UNI2-h and may only be used together with UNI2-h under its license (CC BY-NC-ND 4.0, non-commercial research use).

## Acknowledgements

GeneFlowV2 builds on GeneFlow (Wang et al., NeurIPS 2025). Evaluation uses the [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) pathology foundation model, and the data come from public 10x Genomics Xenium releases and [HEST-1K](https://github.com/mahmoodlab/HEST) (Jaume et al., NeurIPS 2024).
