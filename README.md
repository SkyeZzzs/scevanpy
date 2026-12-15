# scevanpy

**A pure-Python implementation of SCEVAN with the same algorithm and workflow, compatible with Scanpy.**

[![License: GPL-2.0-or-later](https://img.shields.io/badge/License-GPL--2.0--or--later-blue.svg)](LICENSE)
[![Python >=3.11](https://img.shields.io/badge/Python-%3E%3D3.11-blue.svg)](https://www.python.org/)
[![Pure Python Wheel](https://img.shields.io/badge/wheel-py3--none--any-brightgreen.svg)](pyproject.toml)

`scevanpy` is a complete pure-Python re-implementation of **SCEVAN (`v1.0.3`)** (*Single CEll Variational Aneuploidy aNalysis*; De Falco et al., *Nature Communications* 2023) for single-cell RNA-seq copy-number alteration (CNA) inference, unsupervised malignant vs. non-malignant cell classification, clonal and subclonal copy-number substructure discovery, differential expression analysis, Reactome pathway enrichment, and multi-sample clonal comparison.

---

## Core Design Principles

- **Exact algorithmic and workflow parity with R `SCEVAN (v1.0.3)`**: Every formula, statistical test, filtering threshold, step order, and default behavior matches the original R + C source code (`commit 5a49b88`). There are no approximate modes or omitted steps — by default, `scevanpy` runs the complete original workflow including unsupervised `yaGST` normal-cell discovery, `tanh` nonlinear diffusion smoothing, `float32` variational multi-channel segmentation (`vegaMC`), two-pass `ward.D` classification, 5-state truncated-Gaussian EM copy-number calling (retaining `segm.mean`), exact PCA + SNN (`type="number"`) + weighted Louvain subclone discovery, cytoband `OncoHeat` analysis, subclone Welch `t`-test differential expression (`genesDE`), and 10,000-permutation Reactome GSEA (`pathwayAnalysis`).
- **Pure-CPU multi-core execution without approximation**: Performance improvements over R come exclusively from mathematically equivalent BLAS matrix vectorization (`yaGST` rank-sum, exact cross-product PCA, Euclidean Gram distances), in-memory array passing (eliminating intermediate disk I/O), an `O(N log N)` indexed binary max-heap preserving bit-exact `vegaMC.c` merge trajectories, and multi-core Numba JIT compilation (`@njit(parallel=True)`).
- **Zero C compilation (`py3-none-any.whl`) & 100% offline**: Distributes as a pure-Python wheel requiring no `gcc`/Cython toolchain, with all 11 upstream reference tables (`EnsDB_Hsapiens_v86`, `EnsDb_Mmusculus_v79`, `biomartGeneInfo`, human/mouse TME signatures, Reactome cell-cycle genes, Reactome pathways, GRCh38/GRCm39 chromosome sizes) and the `MGH106` glioblastoma dataset bundled offline (`7.0 MB` wheel).
- **Native Scanpy / `AnnData` integration + R-style API + CLI**: Exposes `scevanpy.tl.scevan`, `scevanpy.pl.*`, `scevanpy.datasets`, `scevanpy.pipeline_cna`, `scevanpy.multi_sample_comparison`, and the `scevanpy` command-line tool.

---

## Installation

### Install directly from GitHub (latest development version)
```bash
pip3 install git+https://github.com/SkyeZzzs/scevanpy.git
```

### Install from PyPI (once tagged & published)
```bash
pip3 install scevanpy
```

### Install via Conda / Bioconda (recipe in `conda-recipe/meta.yaml`)
```bash
conda install -c conda-forge -c bioconda scevanpy
```

Requires **Python ≥ 3.11** (tested on Python 3.11, 3.12, and 3.13 with NumPy 2.x on Linux and macOS; no GPU required).

---

## Quickstart

### 1. Scanpy / `AnnData` Single-Sample Workflow (Complete Default Pipeline)

```python
import scevanpy as sv

# Load the bundled MGH106 glioblastoma dataset (GSE131928, 200 cells × 23,686 genes)
adata = sv.datasets.mgh106()

# Run the complete SCEVAN workflow (unsupervised yaGST normal discovery, classification,
# clonal CN, subclone discovery, OncoHeat, Welch DE, and 10,000-perm Reactome GSEA)
sv.tl.scevan(
    adata,
    layer=None,              # Optional layer containing non-negative counts; defaults to adata.X
    batch_key=None,          # Optional adata.obs column for multi-sample cohort mode
    norm_cells=None,         # None runs unsupervised yaGST; or pass barcodes / obs column name
    subclones=True,
    clonal_cn=True,
    beta_vega=0.5,
    organism="human",        # "human" or "mouse" (or custom_gene_pos DataFrame)
    ngenes_chr=5,
    perc_genes=10.0,
    fixed_normal_cells=False,
    do_pathway=True,         # Runs full 10,000-perm Reactome GSEA by default (matches R SCEVAN)
    n_jobs=16,
    key_added="scevan",
)

# Standard Scanpy outputs
print(adata.obs["scevan_class"].value_counts())
print(adata.obs["scevan_subclone"].value_counts())
print(adata.uns["scevan"]["clonal_cn"].head())      # Columns: Chr, Pos, End, CN, segm.mean
print(adata.uns["scevan"]["oncoheat"].shape)

# Publication-ready visualizations
sv.pl.cna_heatmap(adata, save="mgh106_cna_heatmap.png")
sv.pl.oncoheat(adata, save="mgh106_oncoheat.png")
sv.pl.segmentation(adata, which="clonal", save="mgh106_clonal_cn.png")
sv.pl.consensus(adata, save="mgh106_consensus.png")
sv.pl.clone_tree(adata, save="mgh106_clone_tree.png")
sv.pl.de_volcano(adata, save="mgh106_de_volcano.png")
sv.pl.pathway_bar(adata, subclone=1, save="mgh106_pathway_sub1.png")
```

#### `AnnData` Output Schema
| Slot | Content |
| :--- | :--- |
| `adata.obs["scevan_class"]` | Categorical: `"tumor"`, `"normal"`, or `"filtered"` |
| `adata.obs["scevan_confident_normal"]` | Boolean indicator for cells selected by `yaGST` (or provided via `norm_cells`) |
| `adata.obs["scevan_normal_type"]` | Categorical TME normal-cell signature matched by `yaGST` |
| `adata.obs["scevan_subclone"]` | Categorical subclone ID (`"1"`, `"2"`, …; `NaN` for non-tumor cells) |
| `adata.obsm["X_scevan"]` | `(n_cells, n_cnv_genes)` `float32` relative CNA matrix (`NaN` for filtered cells) |
| `adata.uns["scevan"]` | Dict containing `genes_annot`, `clonal_cn` (`Chr, Pos, End, CN, segm.mean`), `subclone_cn`, `diff_subclones`, `oncoheat`, `de_genes`, `pathways`, `onlytumor_prof`, `runtime_sec`, and `params` |

---

### 2. Multi-Sample Cohort Comparison

Via Scanpy `batch_key`:
```python
sv.tl.scevan(adata_cohort, batch_key="sample_id", subclones=False, clonal_cn=True, n_jobs=16)
cohort_oncoheat = adata_cohort.uns["scevan"]["oncoheat"]
sv.pl.oncoheat(adata_cohort, save="cohort_oncoheat.png")
```

Or via the R-style multi-sample function (genes × cells DataFrames or `(matrix, genes, cells)` tuples):
```python
res_ms = sv.multi_sample_comparison(
    {"primary": df_primary, "lymph": df_lymph},
    analysis_name="HNSCC26",
    organism="human",
    n_jobs=16,
)
```

---

### 3. Command-Line Interface (`scevanpy`)

```bash
# Single-sample .h5ad / .tsv(.gz) / .csv(.gz)
scevanpy run input.h5ad -o results/ --organism human --n-jobs 16 --save-h5ad annotated.h5ad

# Multi-sample clonal CN comparison
scevanpy multisample primary=prim.tsv.gz lymph=lymph.tsv.gz -o results_ms/ --analysis-name HNSCC26 --n-jobs 16
```

---

## Regression Validation & CPU Benchmark vs. R `SCEVAN (v1.0.3)`

All benchmarks and item-by-item regression checks were executed on the same CPU server (`2 × AMD EPYC 7H12`, 128 cores / 256 threads, Ubuntu 22.04) comparing upstream R `SCEVAN v1.0.3` (`r45`, R 4.5.3) against `scevanpy v0.1.0` (`sc`, Python 3.12.13). Reproducible scripts are provided in [`validation/`](validation/).

### Item-by-Item Deterministic Module Parity (`MGH106`, GSE131928)

| Pipeline Module | Regression Check vs. R `SCEVAN (v1.0.3)` | Result |
| :--- | :--- | :--- |
| **Module 1**: `preprocess_mtx` (annotation, filtering, FT + centering) | `10,566` genes & `200` cells exact match; `max_abs_err = 2.22 × 10⁻¹⁶` | **PASS** |
| **Module 2**: `yaGST` unsupervised normal-cell discovery | `30 / 30` confident normal cells in exact rank order & TME types | **PASS** |
| **Module 3**: `non_lin_smooth` (100-iteration `tanh` diffusion) | `max_abs_err = 0.00 × 10⁰` (bit-exact) | **PASS** |
| **Module 4**: `vegaMC` joint segmentation (`beta = 0.5`) | `151 / 151` breakpoints bit-exact; `Mean max_err = 5.58 × 10⁻⁷` | **PASS** |
| **Module 4**: `vegaMC` joint segmentation (`beta = 3.0`) | `40 / 40` breakpoints bit-exact; `Mean max_err = 4.83 × 10⁻⁷` | **PASS** |
| **Module 5**: `classify_tumor_cells` (two-pass `ward.D` + recalibration) | `136 / 136` tumor cells (`ARI = 1.0000`), `CNAmat r = 1.000000000000`, `err = 4.44 × 10⁻¹⁶` | **PASS** |
| **Module 6**: `get_cn_call` (5-state truncated-Gaussian EM + `segm.mean`) | `60 / 60` segment CN calls 100% exact; `segm.mean err = 4.83 × 10⁻⁷` | **PASS** |
| **Module 7a**: Exact PCA + SNN graph (`k = 10, type = "number", d = 30`) | `6,469 / 6,469` undirected edges & weights bit-exact | **PASS** |
| **Module 7b**: `diffSubclones` + `annoteBandOncoHeat` | All 5 diff tables & `3 × 106` cytoband `OncoHeat` matrix 100% bit-exact | **PASS** |
| **Module 7c**: `genesDE` (Welch two-sample `t`-test) | `80 / 80` genes; `fc_err = 5.55 × 10⁻¹⁶`, `p_err = 2.11 × 10⁻¹⁵` | **PASS** |
| **Module 7d**: `pathwayAnalysis` (10,000-perm Reactome GSEA vs. `fgsea`) | `639 / 639` pathways; `ES_err = 1.61 × 10⁻¹⁵`, `NES Pearson r = 0.999990` | **PASS** |

### Full-Workflow End-to-End Runtime & Concordance

| Benchmark (Full Original Workflow: `genesDE` + 10,000-Perm GSEA Enabled) | R `SCEVAN v1.0.3` | `scevanpy v0.1.0` | Speedup | CNA Pearson `r` | Tumor/Normal ARI | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`MGH106` Full Pipeline (16 cores)** | `188.33 s` | **`5.55 s`** | **`34.0×`** | **`1.00000000`** | **`1.0000`** | `F1 = 1.0000`, `3` subclones (`sub_ARI = 0.8628`, stochastic Louvain) |
| **`MGH106` Full Pipeline (1 core)** | `249.85 s` | **`51.57 s`** | **`4.8×`** | **`1.00000000`** | **`1.0000`** | `F1 = 1.0000`, `3` subclones |
| **`HNSCC26` Multi-Sample (16 cores)** | `67.16 s` | **`1.38 s`** | **`48.6×`** | — | **`1.0000`** | `primary ARI = 1.0000`, `lymph ARI = 1.0000`, `37` OncoHeat bands |

![Runtime and CNA Parity Benchmark](docs/images/benchmark_runtime_parity.png)

### Example Visualizations on `MGH106` (Glioblastoma, GSE131928)

![MGH106 Single-Cell CNA Heatmap](docs/images/mgh106_cna_heatmap.png)

![MGH106 Clonal Copy Number Profile](docs/images/mgh106_clonal_cn.png)

<details>
<summary>View MGH106 Subclonal Cytoband OncoHeat (3 Subclones × 102 Cytobands)</summary>

![MGH106 Subclonal OncoHeat](docs/images/mgh106_oncoheat.png)

</details>

---

## Citation

If you use `scevanpy` in academic research, please cite the original SCEVAN paper:

> De Falco A, Caruso F, Su X-D, Varone A, Ceccarelli M. *A variational algorithm to detect the clonal copy number substructure of tumors from scRNA-seq data.* **Nature Communications** 14, 1074 (2023). https://doi.org/10.1038/s41467-023-36790-9

---

## License

Distributed under **`GPL-2.0-or-later`** (see [LICENSE](LICENSE)), maintaining license compatibility with upstream R `SCEVAN` (`GPL-2`) and its bundled reference annotation tables.
