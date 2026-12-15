"""Module 1 & Module 2: Gene annotation, preprocessing, and yaGST normal-cell discovery.

Algorithmically aligned line-for-line with SCEVAN v1.0.3:
- `R/preProcessing.R` (`annotateGenes`, `preprocessingMtx`)
- `R/confidentNormal.R` (`top30classification`, `getConfidentNormalCells`)
- `R/mwwFunc.R` (`ssMwwGst`) + `yaGST::mwwGST`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Sequence

import numba
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import ndtr

from scevanpy._threads import scevan_threads
from scevanpy.data_loader import (
    load_cellcycle_genes,
    load_ensdb,
    load_geneset,
    total_autosomes,
)


# ==============================================================================
# 数据结构定义
# ==============================================================================


@dataclass
class PreprocessResult:
    """Structured output of `preprocess_mtx`, mirroring SCEVAN's list output."""

    count_mtx_norm: np.ndarray  # (n_genes_final, n_cells_final) float64
    count_mtx_annot: pd.DataFrame  # columns: seqnames, start, end, gene_id, gene_name
    cell_names: np.ndarray  # (n_cells_final,) str
    norm_cell: Dict[str, str]  # {cell_name: normal_cell_type} surviving final filter
    count_mtx_annotated: np.ndarray | sparse.spmatrix  # post-step-3 annotated counts
    annotated_gene_names: np.ndarray  # rownames of count_mtx_annotated
    annotated_cell_names: np.ndarray  # colnames of count_mtx_annotated
    mww_nes: np.ndarray | None = None
    mww_pval: np.ndarray | None = None
    mww_fdr: np.ndarray | None = None
    mww_geneset_names: list[str] | None = None


# ==============================================================================
# 模块 1：基因坐标注释 (`annotateGenes`)
# ==============================================================================


def _validate_custom_gene_pos(custom_gene_pos: pd.DataFrame) -> pd.DataFrame:
    required = ["seqnames", "start", "end", "gene_id", "gene_name"]
    missing = [c for c in required if c not in custom_gene_pos.columns]
    if missing:
        raise ValueError(
            f"custom_gene_pos is missing required columns {missing}; expected {required}."
        )
    df = custom_gene_pos[required].copy()
    df["seqnames"] = df["seqnames"].astype(int)
    df["start"] = df["start"].astype(np.int64)
    df["end"] = df["end"].astype(np.int64)
    df["gene_id"] = df["gene_id"].astype(str)
    df["gene_name"] = df["gene_name"].astype(str)
    return df


def annotate_genes(
    count_mtx: np.ndarray | sparse.spmatrix | pd.DataFrame,
    gene_names: Sequence[str] | None = None,
    organism: str = "human",
    custom_gene_pos: pd.DataFrame | None = None,
) -> tuple[np.ndarray | sparse.spmatrix, pd.DataFrame]:
    """Annotate autosomal genes with genomic coordinates (mirrors `annotateGenes`).

    Parameters
    ----------
    count_mtx
        Expression matrix in genes × cells orientation (dense, sparse, or DataFrame).
    gene_names
        Gene identifiers matching rows of `count_mtx` (required unless `count_mtx`
        is a DataFrame).
    organism
        `"human"` or `"mouse"`. Ignored if `custom_gene_pos` is supplied.
    custom_gene_pos
        Optional custom annotation table with columns
        `["seqnames", "start", "end", "gene_id", "gene_name"]`.

    Returns
    -------
    (mtx_sub, annot_df)
        Filtered/aligned expression matrix (genes × cells) and corresponding
        5-column annotation DataFrame indexed `0..G-1`.
    """
    if isinstance(count_mtx, pd.DataFrame):
        if gene_names is None:
            gene_arr = count_mtx.index.astype(str).to_numpy()
        else:
            gene_arr = np.asarray(gene_names, dtype=str)
        X = count_mtx.to_numpy(dtype=np.float64, copy=False)
    else:
        if gene_names is None:
            raise ValueError("`gene_names` must be provided when `count_mtx` is not a DataFrame.")
        gene_arr = np.asarray(gene_names, dtype=str)
        X = count_mtx

    if X.shape[0] != len(gene_arr):
        raise ValueError(
            f"Row count mismatch: count_mtx has {X.shape[0]} rows, gene_names has {len(gene_arr)}."
        )

    if custom_gene_pos is not None:
        edb = _validate_custom_gene_pos(custom_gene_pos)
    else:
        edb = load_ensdb(organism=organism)

    # Deduplicate duplicate input gene rows if present (keep first occurrence)
    if len(gene_arr) != len(set(gene_arr.tolist())):
        keep_unique = ~pd.Index(gene_arr).duplicated(keep="first")
        X = X[keep_unique, :]
        gene_arr = gene_arr[keep_unique]

    edb_gene_names = edb["gene_name"].astype(str).to_numpy()
    edb_gene_ids = edb["gene_id"].astype(str).to_numpy()

    edb_name_set = set(edb_gene_names.tolist())
    if any(g in edb_name_set for g in gene_arr.tolist()):
        use_col = "gene_name"
        edb_keys = edb_gene_names
    else:
        use_col = "gene_id"
        edb_keys = edb_gene_ids

    input_set = set(gene_arr.tolist())
    edb_key_set = set(edb_keys.tolist())
    genes_inters = input_set.intersection(edb_key_set)
    if not genes_inters:
        raise ValueError(
            f"No genes matched reference annotation for organism='{organism}'. "
            "Check that row names are HGNC/MGI gene symbols or Ensembl IDs."
        )

    # Subset input matrix preserving original input order
    mtx_mask = np.fromiter((g in genes_inters for g in gene_arr), dtype=bool, count=len(gene_arr))
    X_sub = X[mtx_mask, :]
    genes_sub = gene_arr[mtx_mask]

    # Subset edb preserving original sysdata order
    edb_mask = np.fromiter((k in genes_inters for k in edb_keys), dtype=bool, count=len(edb_keys))
    edb_sub = edb.loc[edb_mask].reset_index(drop=True)

    # Map gene -> position in genes_sub (1st occurrence)
    pos_map = {g: i for i, g in enumerate(genes_sub.tolist())}

    if use_col == "gene_id":
        # Match R preProcessing.R:33-37:
        # 1) reorder edb to input matrix gene order (stable sort)
        # 2) drop duplicated gene_name from BOTH edb and mtx
        order_keys = np.fromiter(
            (pos_map[k] for k in edb_sub["gene_id"].astype(str)),
            dtype=np.int64,
            count=len(edb_sub),
        )
        sort_idx = np.argsort(order_keys, kind="mergesort")
        edb_sub = edb_sub.iloc[sort_idx].reset_index(drop=True)
        # Handle any 1-to-many gene_id duplicates in edb if present by aligning X_sub rows
        matched_rows = order_keys[sort_idx]
        dupl = edb_sub["gene_name"].duplicated(keep="first").to_numpy()
        edb_sub = edb_sub.loc[~dupl].reset_index(drop=True)
        X_sub = X_sub[matched_rows[~dupl], :]
    else:
        # Match R preProcessing.R:38-42:
        # 1) drop duplicated gene_name in edb's original table order FIRST
        # 2) reorder edb to match input matrix gene order
        dupl = edb_sub["gene_name"].duplicated(keep="first").to_numpy()
        edb_sub = edb_sub.loc[~dupl].reset_index(drop=True)
        order_keys = np.fromiter(
            (pos_map[k] for k in edb_sub["gene_name"].astype(str)),
            dtype=np.int64,
            count=len(edb_sub),
        )
        sort_idx = np.argsort(order_keys, kind="mergesort")
        edb_sub = edb_sub.iloc[sort_idx].reset_index(drop=True)
        X_sub = X_sub[order_keys[sort_idx], :]

    return X_sub, edb_sub


# ==============================================================================
# 模块 2：Numba + BLAS 矩阵化 `yaGST::mwwGST` 无监督正常细胞识别
# ==============================================================================


@numba.njit(parallel=True, cache=True)
def _col_avg_ranks_and_ties(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 1-based ascending average ranks and tie variance terms per cell column.

    Matches R's `rank(x, ties.method = "average")` and `sum(t^3 - t)` in
    `stats::wilcox.test(..., exact = FALSE, correct = TRUE)`.
    """
    n_genes, n_cells = Z.shape
    ranks = np.empty((n_genes, n_cells), dtype=np.float64)
    tie_terms = np.zeros(n_cells, dtype=np.float64)

    for c in numba.prange(n_cells):
        col = Z[:, c]
        order = np.argsort(col)
        t_sum = 0.0
        i = 0
        while i < n_genes:
            v = col[order[i]]
            j = i + 1
            while j < n_genes and col[order[j]] == v:
                j += 1
            count = j - i
            avg_rank = 0.5 * ((i + 1) + j)
            for k in range(i, j):
                ranks[order[k], c] = avg_rank
            if count > 1:
                cf = float(count)
                t_sum += cf * (cf * cf - 1.0)
            i = j
        tie_terms[c] = t_sum

    return ranks, tie_terms


def _bh_fdr_columns(pvals: np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg FDR adjustment independently per cell column.

    Exact match with R `apply(pValue, 2, function(x) p.adjust(x, method = "fdr"))`.
    """
    n_sets, n_cells = pvals.shape
    if n_sets == 0:
        return np.empty_like(pvals)
    if n_sets == 1:
        return np.minimum(pvals, 1.0)

    order = np.argsort(pvals, axis=0, kind="mergesort")
    sorted_p = np.take_along_axis(pvals, order, axis=0)
    ranks = np.arange(1, n_sets + 1, dtype=np.float64)[:, None]
    scaled = sorted_p * (float(n_sets) / ranks)
    # Reverse cumulative minimum so adjusted p-values are monotone
    adj_sorted = np.minimum.accumulate(scaled[::-1, :], axis=0)[::-1, :]
    adj_sorted = np.minimum(adj_sorted, 1.0)

    fdr = np.empty_like(pvals)
    col_idx = np.broadcast_to(np.arange(n_cells)[None, :], (n_sets, n_cells))
    fdr[order, col_idx] = adj_sorted
    return fdr


def mww_gst_scores(
    X: np.ndarray | sparse.spmatrix,
    gene_names: Sequence[str],
    cell_names: Sequence[str],
    gene_sets: Mapping[str, Sequence[str]],
    min_len_geneset: int = 5,
    standardize: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Vectorized BLAS + Numba implementation of `yaGST::mwwGST` across all cells.

    Returns `(log_pu, p_val, fdr, active_geneset_names)`, each matrix of shape
    `(n_active_sets, n_cells)` matching `mwwFunc.R` (`NES`, `pValue`, `FDR`).
    """
    if sparse.issparse(X):
        X_dense = X.toarray().astype(np.float64, copy=False)
    else:
        X_dense = np.asarray(X, dtype=np.float64)

    gene_arr = np.asarray(gene_names, dtype=str)
    n_genes_in, n_cells = X_dense.shape
    if len(gene_arr) != n_genes_in or len(cell_names) != n_cells:
        raise ValueError("Shape mismatch between X, gene_names, and cell_names.")

    if standardize:
        means = X_dense.mean(axis=1)
        sds = X_dense.std(axis=1, ddof=1)
        valid_mask = np.isfinite(sds) & (sds > 0.0)
        # Matches R `sort((x - mean)/sd, decreasing=TRUE)` which omits NaN (0/0) rows
        Z = (X_dense[valid_mask, :] - means[valid_mask, None]) / sds[valid_mask, None]
        valid_genes = gene_arr[valid_mask]
    else:
        Z = X_dense
        valid_genes = gene_arr

    N = Z.shape[0]
    gene_to_idx = {g: i for i, g in enumerate(valid_genes.tolist())}

    active_names: list[str] = []
    n1_list: list[int] = []
    n2_list: list[int] = []
    rows_M: list[np.ndarray] = []

    for gs_name, gs_genes in gene_sets.items():
        # Match yaGST::mwwGST: gs <- geneSet[which(geneSet %in% names(rankedList))]
        matched_idx = [gene_to_idx[g] for g in gs_genes if g in gene_to_idx]
        if len(matched_idx) < min_len_geneset:
            continue
        row = np.zeros(N, dtype=np.float64)
        for idx in matched_idx:
            row[idx] += 1.0
        n1 = len(matched_idx)
        n2 = N - len(set(matched_idx))
        if n2 <= 0:
            continue
        active_names.append(str(gs_name))
        n1_list.append(n1)
        n2_list.append(n2)
        rows_M.append(row)

    if not active_names:
        empty = np.zeros((0, n_cells), dtype=np.float64)
        return empty, empty, empty, []

    M = np.vstack(rows_M)  # (S, N)
    n1_arr = np.asarray(n1_list, dtype=np.float64)[:, None]
    n2_arr = np.asarray(n2_list, dtype=np.float64)[:, None]

    # Parallel per-cell 1-based average ranks and tie corrections
    ranks, tie_terms = _col_avg_ranks_and_ties(np.ascontiguousarray(Z))

    # Single BLAS dgemm computes all (S × C) rank sums simultaneously
    R1 = M @ ranks  # (S, C)

    # Mann-Whitney U, NES, pu, log2(pu)
    U = R1 - 0.5 * n1_arr * (n1_arr + 1.0)
    n1n2 = n1_arr * n2_arr
    nes = U / n1n2
    with np.errstate(divide="ignore", invalid="ignore"):
        pu = nes / (1.0 - nes)
        log_pu = np.log2(pu)

    # Exact two-sided normal approximation with tie & continuity corrections
    # Note: when gene set has no duplicates, N_tot = n1 + n2 = N
    N_tot = n1_arr + n2_arr
    var_factor = (N_tot + 1.0) - tie_terms[None, :] / (N_tot * (N_tot - 1.0))
    sigma = np.sqrt(np.maximum((n1n2 / 12.0) * var_factor, 0.0))

    delta = U - 0.5 * n1n2
    z_stat = np.where(sigma > 0.0, (delta - 0.5 * np.sign(delta)) / sigma, 0.0)
    p_val = 2.0 * ndtr(-np.abs(z_stat))
    p_val = np.minimum(p_val, 1.0)

    fdr = _bh_fdr_columns(p_val)
    return log_pu, p_val, fdr, active_names


def top30_classification(
    log_pu: np.ndarray,
    fdr: np.ndarray,
    cell_names: Sequence[str],
    geneset_names: Sequence[str],
    pval_cutoff: float = 1e-10,
    nes_cutoff: float = 1.0,
    max_cells: int = 30,
) -> Dict[str, str]:
    """Select at most top 30 high-confidence normal cells (mirrors `top30classification`)."""
    if log_pu.shape[0] == 0 or log_pu.shape[1] == 0:
        return {}

    fdr_f = np.where(fdr >= pval_cutoff, 1.0, np.maximum(fdr, np.finfo(np.float64).tiny))
    nes_f = np.where(np.isnan(log_pu) | (log_pu < nes_cutoff), 0.0, log_pu)

    comb = nes_f * (-np.log10(fdr_f))
    score_cells = comb.max(axis=0)

    pos_idx = np.flatnonzero(score_cells > 0.0)
    if len(pos_idx) == 0:
        return {}

    # Stable descending sort matching R's `sort(conf_norm_cells, decreasing = TRUE)`
    pos_scores = score_cells[pos_idx]
    top_order = np.argsort(-pos_scores, kind="mergesort")[: min(max_cells, len(pos_idx))]
    chosen_cols = pos_idx[top_order]

    result: Dict[str, str] = {}
    for col in chosen_cols:
        best_gs = int(np.argmax(comb[:, col]))
        result[str(cell_names[col])] = str(geneset_names[best_gs])
    return result


def get_confident_normal_cells(
    X: np.ndarray | sparse.spmatrix,
    gene_names: Sequence[str],
    cell_names: Sequence[str],
    organism: str = "human",
    additional_gene_sets: Mapping[str, Sequence[str]] | None = None,
    scevan_signatures: bool = True,
    min_len_geneset: int = 5,
    n_jobs: int | None = 16,
    return_matrices: bool = False,
) -> Dict[str, str] | tuple[Dict[str, str], np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Unsupervised discovery of up to 30 high-confidence normal TME cells."""
    gene_sets: Dict[str, list[str]] = {}
    if scevan_signatures or not additional_gene_sets:
        gene_sets.update(load_geneset(organism=organism))
    if additional_gene_sets:
        if scevan_signatures:
            for k, v in additional_gene_sets.items():
                gene_sets[str(k)] = [str(g) for g in v]
        else:
            gene_sets = {str(k): [str(g) for g in v] for k, v in additional_gene_sets.items()}

    with scevan_threads(n_jobs):
        log_pu, p_val, fdr, active_names = mww_gst_scores(
            X=X,
            gene_names=gene_names,
            cell_names=cell_names,
            gene_sets=gene_sets,
            min_len_geneset=min_len_geneset,
            standardize=True,
        )

    conf_norm = top30_classification(
        log_pu=log_pu,
        fdr=fdr,
        cell_names=cell_names,
        geneset_names=active_names,
        pval_cutoff=1e-10,
        nes_cutoff=1.0,
        max_cells=30,
    )
    if return_matrices:
        return conf_norm, log_pu, p_val, fdr, active_names
    return conf_norm


# ==============================================================================
# 模块 1 完整预处理流程 (`preprocessingMtx`)
# ==============================================================================


def _nonzero_count_axis(X: np.ndarray | sparse.spmatrix, axis: int) -> np.ndarray:
    """Count entries strictly greater than zero along `axis` (dense or sparse)."""
    if sparse.issparse(X):
        gt0 = X.copy()
        gt0.data = (gt0.data > 0).astype(np.int32)
        return np.asarray(gt0.sum(axis=axis)).ravel()
    return np.count_nonzero(X > 0, axis=axis)


def preprocess_mtx(
    count_mtx: np.ndarray | sparse.spmatrix | pd.DataFrame,
    gene_names: Sequence[str] | None = None,
    cell_names: Sequence[str] | None = None,
    ngenes_chr: int = 5,
    perc_genes: float = 0.10,
    find_confident: bool = True,
    additional_gene_sets: Mapping[str, Sequence[str]] | None = None,
    scevan_signatures: bool = True,
    organism: str = "human",
    custom_gene_pos: pd.DataFrame | None = None,
    n_jobs: int | None = 16,
) -> PreprocessResult:
    """Execute full SCEVAN preprocessing pipeline (mirrors `preprocessingMtx`).

    Parameters
    ----------
    count_mtx
        Non-negative expression matrix in genes × cells orientation.
    gene_names, cell_names
        Gene and cell identifiers (inferred automatically if `count_mtx` is a DataFrame).
    ngenes_chr
        Minimum expressed genes required on every autosome per cell (default `5`).
    perc_genes
        Minimum fraction of cells expressing a gene (`0 < perc_genes <= 1`,
        default `0.10`, i.e., 10%). Note `pipeline_cna` / `tl.scevan` accept
        percentage `10.0` and divide by `100.0` before calling `preprocess_mtx`.
    find_confident
        Whether to run unsupervised `yaGST` discovery of up to 30 confident normal cells.
    """
    if isinstance(count_mtx, pd.DataFrame):
        genes = count_mtx.index.astype(str).to_numpy() if gene_names is None else np.asarray(gene_names, dtype=str)
        cells = count_mtx.columns.astype(str).to_numpy() if cell_names is None else np.asarray(cell_names, dtype=str)
        X: np.ndarray | sparse.spmatrix = count_mtx.to_numpy(dtype=np.float64, copy=False)
    else:
        if gene_names is None or cell_names is None:
            raise ValueError("`gene_names` and `cell_names` are required for array/sparse inputs.")
        genes = np.asarray(gene_names, dtype=str)
        cells = np.asarray(cell_names, dtype=str)
        X = count_mtx

    if X.shape != (len(genes), len(cells)):
        raise ValueError(
            f"Shape mismatch: X is {X.shape}, expected ({len(genes)}, {len(cells)})."
        )

    # Step 1: Cell filtering (exact R preProcessing.R:82-89 rule)
    genes_raw = _nonzero_count_axis(X, axis=0)
    if int(np.sum(genes_raw > 200)) == 0:
        raise ValueError("none cells have more than 200 genes")

    if int(np.sum(genes_raw < 100)) > 1:
        keep_cells = genes_raw >= 200
        X = X[:, keep_cells]
        cells = cells[keep_cells]

    # Step 2: Gene detection-rate filtering (exact R preProcessing.R:91-101 rule)
    der = _nonzero_count_axis(X, axis=1) / float(X.shape[1])
    frac = float(perc_genes)
    if int(np.sum(der > frac)) > 7000:
        keep_genes = der > frac
    else:
        frac = frac - 0.05
        keep_genes = der > frac

    X = X[keep_genes, :]
    genes = genes[keep_genes]

    # Step 3: Annotate autosomal genes (preserving R deduplication order)
    X_annot, annot_df = annotate_genes(
        X, gene_names=genes, organism=organism, custom_gene_pos=custom_gene_pos
    )
    annot_gene_names = annot_df["gene_name"].astype(str).to_numpy()

    # Step 4 (CRITICAL TIMING): Run yaGST normal cell discovery BEFORE coordinate
    # sorting and BEFORE removing HLA- and cell-cycle genes (preProcessing.R:113-117)
    mww_nes = mww_pval = mww_fdr = None
    mww_gs_names: list[str] | None = None
    if find_confident:
        norm_cell, mww_nes, mww_pval, mww_fdr, mww_gs_names = get_confident_normal_cells(
            X=X_annot,
            gene_names=annot_gene_names,
            cell_names=cells,
            organism=organism,
            additional_gene_sets=additional_gene_sets,
            scevan_signatures=scevan_signatures,
            min_len_geneset=5,
            n_jobs=n_jobs,
            return_matrices=True,
        )
    else:
        norm_cell = {}

    # Preserve pre-sort annotated counts (mirrors res_proc$count_mtx in R)
    X_annot_saved = X_annot
    cells_saved = cells.copy()
    genes_saved = annot_gene_names.copy()

    # Step 5a: Stable sort by (seqnames, end) ascending
    sort_idx = np.lexsort(
        (annot_df["end"].to_numpy(dtype=np.int64), annot_df["seqnames"].to_numpy(dtype=np.int64))
    )
    annot_sorted = annot_df.iloc[sort_idx].reset_index(drop=True)
    X_sorted = X_annot[sort_idx, :]

    # Step 5b: Remove HLA- and Reactome cell-cycle genes
    if custom_gene_pos is not None:
        tot_chr = int(annot_sorted["seqnames"].nunique())
        cellcycle_set: set[str] = set()
    else:
        tot_chr = total_autosomes(organism)
        cellcycle_set = set(load_cellcycle_genes(organism))

    sorted_names = annot_sorted["gene_name"].astype(str).to_numpy()
    remove_mask = np.fromiter(
        (g.startswith("HLA-") or (g in cellcycle_set) for g in sorted_names),
        dtype=bool,
        count=len(sorted_names),
    )
    keep_non_cc = ~remove_mask
    annot_sorted = annot_sorted.loc[keep_non_cc].reset_index(drop=True)
    X_sorted = X_sorted[keep_non_cc, :]

    # Step 5c: Vectorized per-cell autosome coverage check (100% equivalent to RLE)
    chr_vals = annot_sorted["seqnames"].to_numpy(dtype=np.int32)
    unique_chrs = np.unique(chr_vals)
    if len(unique_chrs) < tot_chr:
        raise ValueError("all cells are filtered")

    # Indicator matrix C of shape (tot_chr, n_genes) for fast sparse/dense matmul
    chr_to_row = {int(ch): idx for idx, ch in enumerate(unique_chrs.tolist())}
    row_indices = np.fromiter((chr_to_row[int(ch)] for ch in chr_vals), dtype=np.int32, count=len(chr_vals))
    C_ind = sparse.csr_matrix(
        (np.ones(len(chr_vals), dtype=np.int32), (row_indices, np.arange(len(chr_vals), dtype=np.int32))),
        shape=(len(unique_chrs), len(chr_vals)),
    )
    if sparse.issparse(X_sorted):
        nz = X_sorted.copy()
        nz.data = (nz.data != 0).astype(np.int32)
        counts_per_chr = (C_ind @ nz).toarray()
    else:
        nz_dense = (X_sorted != 0).astype(np.int32)
        counts_per_chr = C_ind @ nz_dense

    pass_chr_mask = (counts_per_chr >= int(ngenes_chr)).all(axis=0)
    if not np.any(pass_chr_mask):
        raise ValueError("all cells are filtered")

    X_proc = X_sorted[:, pass_chr_mask]
    cells_final = cells[pass_chr_mask]
    if len(cells_final) < 15:
        raise ValueError(f"Bad sample low cells < 15 (remaining: {len(cells_final)})")

    # Step 6: Log-Freeman–Tukey variance-stabilizing transform & column centering
    if sparse.issparse(X_proc):
        X_proc_dense = X_proc.toarray().astype(np.float64, copy=False)
    else:
        X_proc_dense = np.asarray(X_proc, dtype=np.float64)

    X_ft = np.log(np.sqrt(X_proc_dense) + np.sqrt(X_proc_dense + 1.0))
    X_norm = X_ft - X_ft.mean(axis=0, keepdims=True)

    # Filter confident normal cells to those surviving Step 5c
    final_cell_set = set(cells_final.tolist())
    norm_cell_final = {c: t for c, t in norm_cell.items() if c in final_cell_set}

    return PreprocessResult(
        count_mtx_norm=X_norm,
        count_mtx_annot=annot_sorted,
        cell_names=cells_final,
        norm_cell=norm_cell_final,
        count_mtx_annotated=X_annot_saved,
        annotated_gene_names=genes_saved,
        annotated_cell_names=cells_saved,
        mww_nes=mww_nes,
        mww_pval=mww_pval,
        mww_fdr=mww_fdr,
        mww_geneset_names=mww_gs_names,
    )
