"""Module 3 & Module 5: Baseline subtraction, tanh diffusion smoothing, and tumor classification.

Algorithmically aligned line-for-line with SCEVAN v1.0.3:
- `R/classifyTumor.R` (`removeSyntheticBaseline`, `nonLinSmooth`,
  `computeCNAmtx`, `classifyCluster`, `classifyTumorCells`)
- `R/testFunc.R` (`calinsky`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numba
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

from scevanpy._threads import scevan_threads
from scevanpy.vegamc import VegaMCResult, run_vegamc


# ==============================================================================
# 数据结构定义
# ==============================================================================


@dataclass
class ClassifyResult:
    """Output of `classify_tumor_cells`, mirroring SCEVAN's `classifyTumorCells`."""

    tum_cells: list[str]
    normal_cells: list[str]
    cell_class: dict[str, str]  # {cell_name: "malignant" | "non malignant"}
    cna_mat: np.ndarray  # (n_genes, n_cells) float64 final relative CNA matrix (SEGM -> count_mtx_relat)
    cna_segmented: np.ndarray  # (n_genes, n_cells) float64 segmented & normalized matrix (CNA_mtx_relat)
    genes_annot: pd.DataFrame
    cell_names: np.ndarray
    confident_normal: list[str]
    linkage_matrix: np.ndarray  # final Ward.D linkage matrix for heatmap dendrogram
    vega_result: VegaMCResult | None = None


# ==============================================================================
# 模块 3：纯肿瘤合成基线回退 (`calinsky` + `removeSyntheticBaseline`) 与 `tanh` 平滑
# ==============================================================================


def pairwise_cell_distance(X: np.ndarray, distance: str = "euclidean") -> np.ndarray:
    """Compute condensed pairwise distance matrix between columns (cells) of `X`.

    Uses BLAS Gram matrix for Euclidean distance (`10x-30x` faster than `pdist`
    on large gene counts) and matches `parallelDist::parDist` / `1 - cor(...)`.
    """
    X64 = np.ascontiguousarray(X, dtype=np.float64)
    n_cells = X64.shape[1]
    if n_cells < 2:
        return np.zeros(0, dtype=np.float64)

    dist_name = distance.lower().strip()
    if dist_name == "euclidean":
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a^T b (BLAS dgemm)
        gram = X64.T @ X64
        norms = np.einsum("ij,ij->j", X64, X64)
        sq = norms[:, None] + norms[None, :] - 2.0 * gram
        np.maximum(sq, 0.0, out=sq)
        np.fill_diagonal(sq, 0.0)
        d_mat = np.sqrt(sq)
        return squareform(d_mat, checks=False)

    if dist_name == "pearson":
        Xc = X64 - X64.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(Xc, axis=0)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        Xn = Xc / safe_norms[None, :]
        corr = Xn.T @ Xn
        np.clip(corr, -1.0, 1.0, out=corr)
        d_mat = 1.0 - corr
        np.fill_diagonal(d_mat, 0.0)
        return squareform(d_mat, checks=False)

    if dist_name == "spearman":
        R = rankdata(X64, axis=0, method="average")
        return pairwise_cell_distance(R, distance="pearson")

    raise ValueError(f"Unsupported distance metric '{distance}'. Use 'euclidean', 'pearson', or 'spearman'.")


def ward_d_linkage(X: np.ndarray, distance: str = "euclidean") -> np.ndarray:
    """Compute exact R `hclust(d, method = "ward.D")` via Lance-Williams identity.

    Algebraic identity: `hclust(d, method = "ward.D")` is mathematically
    identical to `ward.D2` (`scipy.cluster.hierarchy.linkage(..., method="ward")`)
    evaluated on `sqrt(d)`.
    """
    condensed_d = pairwise_cell_distance(X, distance=distance)
    return linkage(np.sqrt(np.maximum(condensed_d, 0.0)), method="ward")


def calinsky_index(Z: np.ndarray, condensed_dist: np.ndarray, g_max: int = 10) -> np.ndarray:
    """Compute Calinski-Harabasz index for k = 2..g_max (mirrors `testFunc.R:12-50`)."""
    d_sq = squareform(condensed_dist) ** 2
    n = d_sq.shape[0]
    g_upper = min(int(g_max), n - 1)
    ans = np.zeros(g_upper + 1, dtype=np.float64)  # 1-indexed (ans[g] for k=g)
    if g_upper < 2:
        return ans

    total_ss = float(d_sq.sum()) / (2.0 * float(n))
    for g in range(2, g_upper + 1):
        labels = fcluster(Z, t=g, criterion="maxclust")
        within_ss = 0.0
        for k in range(1, g + 1):
            idx = np.flatnonzero(labels == k)
            m = len(idx)
            if m <= 1:
                continue
            within_ss += float(d_sq[np.ix_(idx, idx)].sum()) / (2.0 * float(m))
        between_ss = (total_ss - within_ss) / float(g - 1)
        within_norm = within_ss / float(n - g)
        ans[g] = between_ss / within_norm if within_norm > 0.0 else 0.0
    return ans


def remove_synthetic_baseline(
    count_mtx: np.ndarray,
    n_jobs: int | None = 16,
    random_state: int | None = 1,
) -> np.ndarray:
    """Remove synthetic Gaussian baseline for pure-tumor samples without normal cells.

    Mirrors `removeSyntheticBaseline` (`classifyTumor.R:11-30`), preserving
    original cell column ordering and handling singleton clusters safely.
    """
    X = np.asarray(count_mtx, dtype=np.float64)
    n_genes, n_cells = X.shape
    rng = np.random.default_rng(random_state)

    with scevan_threads(n_jobs):
        condensed_d = pairwise_cell_distance(X, distance="euclidean")
        # R removeSyntheticBaseline uses hclust(d, method = "ward.D2")
        Z = linkage(condensed_d, method="ward")
        ch_scores = calinsky_index(Z, condensed_d, g_max=10)

    k_opt = int(np.argmax(ch_scores))
    if k_opt < 2:
        k_opt = min(2, n_cells)
    labels = fcluster(Z, t=k_opt, criterion="maxclust")

    out = np.empty_like(X)
    for cl in range(1, k_opt + 1):
        idx = np.flatnonzero(labels == cl)
        if len(idx) == 0:
            continue
        sub = X[:, idx]
        if len(idx) >= 2:
            sd_cells = sub.std(axis=1, ddof=1)
        else:
            sd_cells = np.zeros(n_genes, dtype=np.float64)
        syn_norm = rng.normal(loc=0.0, scale=np.maximum(sd_cells, 0.0))
        out[:, idx] = sub - syn_norm[:, None]

    return out


@numba.njit(parallel=True, cache=True)
def _non_lin_smooth_kernel(
    X: np.ndarray,
    niters: int,
    alpha: float,
    delta_t: float,
) -> np.ndarray:
    """Per-cell 1D nonlinear tanh diffusion smoothing (mirrors `nonLinSmooth`)."""
    n_genes, n_cells = X.shape
    out = np.empty((n_genes, n_cells), dtype=np.float64)
    inv_alpha = 1.0 / alpha

    for c in numba.prange(n_cells):
        y = np.empty(n_genes + 1, dtype=np.float64)
        y_next = np.empty(n_genes + 1, dtype=np.float64)
        y[0] = 0.0
        y_next[0] = 0.0
        for g in range(n_genes):
            y[g + 1] = X[g, c]

        for _ in range(niters):
            t_prev = math.tanh((y[1] - y[0]) * inv_alpha)
            for k in range(1, n_genes):
                t_curr = math.tanh((y[k + 1] - y[k]) * inv_alpha)
                y_next[k] = y[k] + delta_t * (t_curr - t_prev)
                t_prev = t_curr
            # Last element: DeltaP[G] = 0 -> tanh(0) = 0
            y_next[n_genes] = y[n_genes] + delta_t * (0.0 - t_prev)
            # Swap buffers
            y, y_next = y_next, y

        for g in range(n_genes):
            out[g, c] = y[g + 1]

    return out


def non_lin_smooth(
    count_mtx_relat: np.ndarray,
    niters: int = 100,
    alpha: float = 0.5,
    delta_t: float = 0.2,
    n_jobs: int | None = 16,
) -> np.ndarray:
    """Apply 1D nonlinear `tanh` diffusion smoothing along genomic gene order."""
    X = np.ascontiguousarray(count_mtx_relat, dtype=np.float64)
    with scevan_threads(n_jobs):
        return _non_lin_smooth_kernel(X, int(niters), float(alpha), float(delta_t))


# ==============================================================================
# 模块 5：分段均值矩阵 (`computeCNAmtx`) 与两轮 `ward.D` 恶/良性分类 (`classifyTumorCells`)
# ==============================================================================


def compute_cna_mtx(
    count_mtx: np.ndarray,
    breaks_1based: np.ndarray,
    segm_alt: Sequence[bool] | np.ndarray,
) -> np.ndarray:
    """Fill segment means for altered segments and 0 elsewhere via O(G*C) prefix sums.

    Matches `computeCNAmtx` (`classifyTumor.R:47-124`) to floating-point precision.
    """
    X = np.asarray(count_mtx, dtype=np.float64)
    n_genes, n_cells = X.shape
    br = np.asarray(breaks_1based, dtype=np.int64)
    if len(br) < 2:
        return np.zeros((n_genes, n_cells), dtype=np.float64)

    # 1-based startBreaks = br[:-1], endBreaks = [*br[1:-1] - 1, n_genes]
    starts_0 = br[:-1] - 1
    ends_0 = np.concatenate((br[1:-1] - 1, [n_genes]))
    alt = np.asarray(segm_alt, dtype=bool)

    # Guard edge case where leading 1-gene segment on chr1 was filtered by bps <= 1000
    if len(starts_0) == len(alt) + 1:
        alt = np.concatenate(([False], alt))
    elif len(starts_0) != len(alt):
        # Fallback: align by clipping/padding False safely
        aligned = np.zeros(len(starts_0), dtype=bool)
        m = min(len(starts_0), len(alt))
        aligned[:m] = alt[:m]
        alt = aligned

    # Prefix sums along gene axis 0
    cs = np.empty((n_genes + 1, n_cells), dtype=np.float64)
    cs[0, :] = 0.0
    np.cumsum(X, axis=0, out=cs[1:, :])

    cna = np.zeros((n_genes, n_cells), dtype=np.float64)
    for i in range(len(starts_0)):
        if alt[i]:
            st = int(starts_0[i])
            en = int(ends_0[i])
            if en > st:
                cna[st:en, :] = (cs[en, :] - cs[st, :]) / float(en - st)
    return cna


def classify_cluster(
    cluster_labels: np.ndarray,
    cell_names: Sequence[str],
    norm_cell_names: Sequence[str],
) -> dict[str, str]:
    """Assign cluster with higher confident-normal fraction to `'non malignant'`."""
    norm_set = set(str(c) for c in norm_cell_names)
    cells_arr = np.asarray(cell_names, dtype=str)
    c1_mask = cluster_labels == 1
    c2_mask = cluster_labels == 2

    c1_cells = cells_arr[c1_mask]
    c2_cells = cells_arr[c2_mask]
    p1 = sum(1 for c in c1_cells if c in norm_set) / float(len(c1_cells)) if len(c1_cells) > 0 else 0.0
    p2 = sum(1 for c in c2_cells if c in norm_set) / float(len(c2_cells)) if len(c2_cells) > 0 else 0.0

    clust_norm = 1 if p1 >= p2 else 2
    return {
        str(c): ("non malignant" if int(lbl) == clust_norm else "malignant")
        for c, lbl in zip(cells_arr.tolist(), cluster_labels.tolist())
    }


def _rebaseline_and_scale(mtx: np.ndarray, non_malig_mask: np.ndarray) -> np.ndarray:
    """Subtract non-malignant gene means, column-center, and scale by half-range."""
    if np.any(non_malig_mask):
        ref = mtx[:, non_malig_mask].mean(axis=1, keepdims=True)
        rel = mtx - ref
    else:
        rel = mtx.copy()
    rel = rel - rel.mean(axis=0, keepdims=True)
    span = float(rel.max() - rel.min())
    if span > 0.0:
        rel = rel / (0.5 * span)
    return rel


def classify_tumor_cells(
    count_mtx_norm: np.ndarray,
    annot_mtx: pd.DataFrame,
    cell_names: Sequence[str],
    norm_cell_names: Sequence[str] | None = None,
    distance: str = "euclidean",
    segmentation_class: bool = True,
    smooth: bool = True,
    beta_vega: float = 0.5,
    fixed_normal_cells: bool = False,
    n_jobs: int | None = 16,
    random_state: int | None = 1,
) -> ClassifyResult:
    """Classify malignant vs. non-malignant cells (mirrors `classifyTumorCells`)."""
    X = np.asarray(count_mtx_norm, dtype=np.float64)
    cells_arr = np.asarray(cell_names, dtype=str)
    cell_set = set(cells_arr.tolist())
    norm_list = [str(c) for c in (norm_cell_names or []) if str(c) in cell_set]

    # Step 7: Baseline subtraction (confident normals or synthetic pure-tumor baseline)
    if len(norm_list) < 1:
        count_mtx_relat = remove_synthetic_baseline(X, n_jobs=n_jobs, random_state=random_state)
    else:
        norm_idx = np.flatnonzero(np.isin(cells_arr, norm_list))
        if len(norm_idx) == 1:
            basel = X[:, norm_idx[0]]
        else:
            basel = np.median(X[:, norm_idx], axis=1)
        count_mtx_relat = X - basel[:, None]

    # Step 8: 1D tanh nonlinear diffusion smoothing
    if smooth:
        count_mtx_relat = non_lin_smooth(count_mtx_relat, n_jobs=n_jobs)

    # Step 9: Joint segmentation via vegaMC (only when confident normal cells exist)
    vega_res: VegaMCResult | None = None
    if segmentation_class and len(norm_list) > 0:
        chrs = annot_mtx["seqnames"].to_numpy(dtype=np.int32)
        pos = annot_mtx["end"].to_numpy(dtype=np.int64)
        vega_res = run_vegamc(
            count_mtx_relat,
            chromosomes=chrs,
            positions=pos,
            beta=beta_vega,
            n_jobs=n_jobs,
            random_state=random_state,
        )
        seg = vega_res.segmentation
        segm_alt = (
            (np.abs(seg["Mean"].to_numpy()) > 0.05)
            | (seg["G.pv"].to_numpy() < 0.01)
            | (seg["L.pv"].to_numpy() < 0.01)
        )
        cna_mtx = compute_cna_mtx(count_mtx_relat, vega_res.breaks_1based, segm_alt)
        did_segm = True
    else:
        did_segm = False
        cna_mtx = count_mtx_relat.copy()

    # Column-center CNA matrix
    cna_mtx = cna_mtx - cna_mtx.mean(axis=0, keepdims=True)

    # Step 10: Two-pass Ward.D clustering & non-malignant baseline recalibration
    with scevan_threads(n_jobs):
        if len(norm_list) < 1:
            Z_final = ward_d_linkage(cna_mtx, distance=distance)
            cell_class = {str(c): "malignant" for c in cells_arr.tolist()}
            tum_cells = cells_arr.tolist()
            normal_cells: list[str] = []
            cna_mat_out = cna_mtx
            cna_seg_out = cna_mtx
        else:
            Z1 = ward_d_linkage(cna_mtx, distance=distance)
            hcc2_pass1 = fcluster(Z1, t=2, criterion="maxclust")

            if fixed_normal_cells:
                norm_set = set(norm_list)
                pred_pass1 = {
                    str(c): ("non malignant" if str(c) in norm_set else "malignant")
                    for c in cells_arr.tolist()
                }
            else:
                pred_pass1 = classify_cluster(hcc2_pass1, cells_arr, norm_list)

            non_malig_mask = np.fromiter(
                (pred_pass1[str(c)] == "non malignant" for c in cells_arr.tolist()),
                dtype=bool,
                count=len(cells_arr),
            )

            # Secondary baseline recalibration & half-range normalization (classifyTumor.R:302-313)
            cna_mtx_relat = _rebaseline_and_scale(cna_mtx, non_malig_mask)
            if did_segm:
                count_mtx_relat = _rebaseline_and_scale(count_mtx_relat, non_malig_mask)

            # Second-pass Ward.D clustering on recalibrated CNA_mtx_relat
            Z_final = ward_d_linkage(cna_mtx_relat, distance=distance)
            hcc2_pass2 = fcluster(Z_final, t=2, criterion="maxclust")

            if fixed_normal_cells:
                cell_class = pred_pass1
            else:
                cell_class = classify_cluster(hcc2_pass2, cells_arr, norm_list)

            tum_cells = [c for c in cells_arr.tolist() if cell_class[c] == "malignant"]
            normal_cells = [c for c in cells_arr.tolist() if cell_class[c] == "non malignant"]
            cna_mat_out = count_mtx_relat if did_segm else cna_mtx_relat
            cna_seg_out = cna_mtx_relat

    return ClassifyResult(
        tum_cells=tum_cells,
        normal_cells=normal_cells,
        cell_class=cell_class,
        cna_mat=cna_mat_out,
        cna_segmented=cna_seg_out,
        genes_annot=annot_mtx.reset_index(drop=True),
        cell_names=cells_arr,
        confident_normal=norm_list,
        linkage_matrix=Z_final,
        vega_result=vega_res,
    )
