r"""Module 7: Subclone discovery, variant comparison, OncoHeat, Welch DE, and Numba GSEA.

Algorithmically aligned with SCEVAN v1.0.3:
- `R/pipelineCNA.R` (`segmTumorMatrix`, `subcloneAnalysisPipeline`)
- `R/testFunc.R` (`subclonesTumorCells`, `getPossibleSpecAltFromSeg`,
  `diffSubclones`, `testSpecificAlteration`, `testSpecificSubclonesAlteration`,
  `annoteBandOncoHeat`, `genesDE`, `pathwayAnalysis`)

Also fixes two upstream R bugs while preserving exact scientific formulas:
1. When subclone gating fails (`n_subclones <= 1` or `modularity <= 0.13`),
   all classified tumor cells are preserved as `"tumor"` (avoiding upstream's
   `hc.clus <- 0` bug that relabeled all tumor cells as `"normal"`).
2. Subclone IDs are parsed with full-integer regex (`_subclone(\d+)`) rather
   than single-character `substr`, supporting `n_subclones >= 10` everywhere.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Dict, Mapping, Sequence

import igraph
import numba
import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats
from sklearn.neighbors import NearestNeighbors

from scevanpy._threads import scevan_threads
from scevanpy.classify import compute_cna_mtx
from scevanpy.cncall import get_cn_call
from scevanpy.data_loader import load_biomart_gene_info, load_pathways
from scevanpy.preprocess import _bh_fdr_columns
from scevanpy.vegamc import VegaMCResult, run_vegamc


# ==============================================================================
# 数据结构定义
# ==============================================================================


@dataclass
class SubcloneResult:
    """Complete output of `subclone_analysis_pipeline`."""

    found_subclones: bool
    n_subclones: int
    modularity: float
    clusters_sub: dict[str, int]  # {cell_name: 1-based subclone_id}
    reclassified_normal: list[str]  # tumor cells dropped (<2% or falseSubclone) -> "normal"
    subclone_cn: dict[int, pd.DataFrame] = field(default_factory=dict)
    subclone_cna_mtx: np.ndarray | None = None
    subclone_cna_cells: list[str] = field(default_factory=list)
    diff_subclones: dict[str, pd.DataFrame] = field(default_factory=dict)
    oncoheat: pd.DataFrame | None = None
    de_genes: dict[str, pd.DataFrame] = field(default_factory=dict)
    pathways: dict[int, pd.DataFrame] = field(default_factory=dict)


# ==============================================================================
# 1. 纯肿瘤矩阵预分割 (`segmTumorMatrix`)
# ==============================================================================


def segm_tumor_matrix(
    cna_mat: np.ndarray,
    genes_annot: pd.DataFrame,
    cell_names: Sequence[str],
    tum_cells: Sequence[str],
    beta_vega: float = 0.5,
    n_jobs: int | None = 16,
    random_state: int | None = 1,
) -> tuple[np.ndarray, list[str], VegaMCResult]:
    """Pre-segment tumor-only CNA matrix (mirrors `segmTumorMatrix`)."""
    cell_to_idx = {str(c): i for i, c in enumerate(cell_names)}
    tum_list = [str(c) for c in tum_cells if str(c) in cell_to_idx]
    tum_idx = [cell_to_idx[c] for c in tum_list]
    tum_mat = cna_mat[:, tum_idx]

    chrs = genes_annot["seqnames"].to_numpy(dtype=np.int32)
    pos = genes_annot["end"].to_numpy(dtype=np.int64)
    v_res = run_vegamc(
        tum_mat,
        chromosomes=chrs,
        positions=pos,
        beta=beta_vega,
        n_jobs=n_jobs,
        random_state=random_state,
    )
    seg = v_res.segmentation
    segm_alt = (seg["G.pv"].to_numpy() <= 0.5) | (seg["L.pv"].to_numpy() <= 0.5)
    mtx_vega = compute_cna_mtx(tum_mat, v_res.breaks_1based, segm_alt)
    return mtx_vega, tum_list, v_res


# ==============================================================================
# 2. PCA + 精确 SNN (type="number") + Louvain 聚类 (`scran::buildSNNGraph` 对齐)
# ==============================================================================


def _compute_pca_scores(
    mtx_genes_by_cells: np.ndarray,
    d: int,
) -> np.ndarray:
    """Compute exact column-centered top-`d` PCA score matrix `U * S` matching `scran:::.centered_SVD`.

    Uses exact symmetric eigendecomposition on the smaller cross-product
    (`Y_c @ Y_c.T` when `n_cells <= n_genes`, `Y_c.T @ Y_c` otherwise) with zero
    randomized approximation at any dataset size.
    """
    Y = np.asarray(mtx_genes_by_cells, dtype=np.float64).T  # (n_cells, n_genes)
    n_cells, n_genes = Y.shape
    Y_c = Y - Y.mean(axis=0, keepdims=True)
    dd = max(1, min(int(d), n_cells - 1, n_genes - 1))

    if n_cells <= n_genes:
        G = Y_c @ Y_c.T
        eigvals, eigvecs = linalg.eigh(G, subset_by_index=(n_cells - dd, n_cells - 1))
        eigvals = np.maximum(eigvals[::-1], 0.0)
        eigvecs = eigvecs[:, ::-1]
        return eigvecs * np.sqrt(eigvals)[None, :]

    C = Y_c.T @ Y_c
    _, right_vecs = linalg.eigh(C, subset_by_index=(n_genes - dd, n_genes - 1))
    right_vecs = right_vecs[:, ::-1]
    return Y_c @ right_vecs


def build_snn_graph_number(
    mtx_vega: np.ndarray,
    k: int = 10,
    d: int | None = None,
    n_jobs: int | None = 16,
    random_state: int | None = 1,
) -> igraph.Graph:
    """Build exact undirected shared-nearest-neighbor graph (`bluster::neighborsToSNNGraph(..., type='number')`).

    Edge weight between cells `i` and `j` equals `|N_k(i) ∩ N_k(j)|`, where
    `N_k(i) = {i} ∪ kNN(i)` (exact match verified against `r45` `scran` + `bluster`).
    """
    n_genes, n_cells = mtx_vega.shape
    if n_cells < 3:
        return igraph.Graph(n=n_cells, edges=[], directed=False)

    if d is None:
        d = 5 if n_cells <= 50 else 30

    with scevan_threads(n_jobs):
        pcs = _compute_pca_scores(mtx_vega, d=d)
        k_eff = min(int(k), n_cells - 1)
        # Query k_eff + 1 neighbors (includes self at distance 0)
        nbrs = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", algorithm="auto")
        nbrs.fit(pcs)
        _, nn_indices = nbrs.kneighbors(pcs)

    # Ensure each row contains self + exactly k_eff distinct neighbors
    rows = np.empty(n_cells * (k_eff + 1), dtype=np.int32)
    cols = np.empty(n_cells * (k_eff + 1), dtype=np.int32)
    ptr = 0
    for i in range(n_cells):
        neigh = [int(j) for j in nn_indices[i] if int(j) != i][:k_eff]
        rows[ptr] = i
        cols[ptr] = i
        ptr += 1
        for nb in neigh:
            rows[ptr] = i
            cols[ptr] = nb
            ptr += 1

    A = sparse.csr_matrix(
        (np.ones(ptr, dtype=np.float64), (rows[:ptr], cols[:ptr])),
        shape=(n_cells, n_cells),
    )
    W = sparse.triu(A @ A.T, k=1).tocoo()

    edges = list(zip(W.row.tolist(), W.col.tolist()))
    g = igraph.Graph(n=n_cells, edges=edges, directed=False)
    g.es["weight"] = W.data.astype(np.float64).tolist()
    return g


def cluster_snn_louvain(
    mtx_vega: np.ndarray,
    cell_names: Sequence[str],
    k: int = 10,
    n_jobs: int | None = 16,
    random_state: int | None = 1,
) -> tuple[dict[str, int], float, list[str]]:
    """Run SNN + weighted Louvain clustering and `<2%` micro-cluster removal."""
    cells = [str(c) for c in cell_names]
    n_cells = len(cells)
    if n_cells < 4:
        return {c: 1 for c in cells}, 0.0, []

    g = build_snn_graph_number(mtx_vega, k=k, n_jobs=n_jobs, random_state=random_state)
    if g.ecount() == 0:
        return {c: 1 for c in cells}, 0.0, []

    if random_state is not None:
        igraph.set_random_number_generator(random.Random(int(random_state)))
    vc = g.community_multilevel(weights="weight")
    modularity = float(vc.modularity)  # Computed BEFORE <2% filtering (testFunc.R:106)

    raw_labels = np.asarray(vc.membership, dtype=np.int32) + 1
    unique_ids, counts = np.unique(raw_labels, return_counts=True)
    remove_ids = set(int(u) for u, cnt in zip(unique_ids, counts) if (cnt / float(n_cells)) < 0.02)

    kept_mask = np.fromiter((int(lbl) not in remove_ids for lbl in raw_labels), dtype=bool, count=n_cells)
    dropped_cells = [cells[i] for i in range(n_cells) if not kept_mask[i]]

    kept_labels = raw_labels[kept_mask]
    kept_cells = [cells[i] for i in range(n_cells) if kept_mask[i]]

    # Renumber consecutively 1..K matching testFunc.R:103-104
    sorted_u = sorted(set(int(x) for x in kept_labels.tolist()))
    remap = {old: new_id for new_id, old in enumerate(sorted_u, start=1)}
    clusters_sub = {c: remap[int(lbl)] for c, lbl in zip(kept_cells, kept_labels.tolist())}
    return clusters_sub, modularity, dropped_cells


# ==============================================================================
# 3. 逐亚克隆分割与 `falseSubclone` 过滤 (`subclonesTumorCells`)
# ==============================================================================


def _segment_subclones(
    cna_mat: np.ndarray,
    genes_annot: pd.DataFrame,
    cell_names: Sequence[str],
    clusters_sub: dict[str, int],
    organism: str = "human",
    n_jobs: int | None = 16,
    random_state: int | None = 1,
) -> tuple[dict[str, int], dict[int, pd.DataFrame], list[str], np.ndarray | None, list[str]]:
    """Run vegaMC(beta=0.5) + getCNcall(CLONAL=False) per subclone and drop all-diploid subclones."""
    cell_to_idx = {str(c): i for i, c in enumerate(cell_names)}
    chrs = genes_annot["seqnames"].to_numpy(dtype=np.int32)
    pos = genes_annot["end"].to_numpy(dtype=np.int64)

    n_in = len(set(clusters_sub.values()))
    valid_cn: dict[int, pd.DataFrame] = {}
    cna_blocks: list[np.ndarray] = []
    cna_cells: list[str] = []
    false_subs: set[int] = set()
    kept_old_ids: list[int] = []

    next_id = 1
    for old_id in range(1, n_in + 1):
        sub_cells = [c for c, cid in clusters_sub.items() if cid == old_id and c in cell_to_idx]
        if len(sub_cells) < 2:
            false_subs.add(old_id)
            continue
        sub_idx = [cell_to_idx[c] for c in sub_cells]
        sub_mat = cna_mat[:, sub_idx]

        v_res = run_vegamc(
            sub_mat,
            chromosomes=chrs,
            positions=pos,
            beta=0.5,
            n_jobs=n_jobs,
            random_state=random_state,
        )
        cn_df = get_cn_call(
            sub_mat,
            genes_annot,
            v_res.breaks_1based,
            clonal=False,
            organism=organism,
            segm_mean_vega=v_res.segmentation["Mean"].to_numpy(),
        )

        if bool(np.any(cn_df["CN"].to_numpy() != 2)):
            valid_cn[next_id] = cn_df
            kept_old_ids.append(old_id)
            mtx_cna3 = compute_cna_mtx(sub_mat, v_res.breaks_1based, cn_df["CN"].to_numpy() != 2)
            cna_blocks.append(mtx_cna3)
            cna_cells.extend(sub_cells)
            next_id += 1
        else:
            false_subs.add(old_id)

    false_cells = [c for c, cid in clusters_sub.items() if cid in false_subs]
    remap = {old: new for new, old in enumerate(kept_old_ids, start=1)}
    new_clusters = {c: remap[cid] for c, cid in clusters_sub.items() if cid in remap}

    if cna_blocks:
        log_cna = np.hstack(cna_blocks)
        log_cna = log_cna - log_cna.mean(axis=0, keepdims=True)
    else:
        log_cna = None

    return new_clusters, valid_cn, false_cells, log_cna, cna_cells


# ==============================================================================
# 4. 亚克隆变异合并、共有/共享/特异比对与条带 OncoHeat (`testFunc.R:260-751, 921-1028`)
# ==============================================================================


def get_possible_spec_alt_from_seg(seg_df: pd.DataFrame) -> pd.DataFrame:
    """Convert CN `.seg` table to merged alteration intervals (`testFunc.R:260-315`)."""
    if seg_df is None or len(seg_df) == 0:
        return pd.DataFrame(columns=["Chr", "Start", "End", "Alteration"])

    df = seg_df.copy()
    # Handle column naming: Chr, Pos (or Start), End, CN
    cols = list(df.columns)
    pos_col = "Start" if "Start" in cols else cols[1]
    cn_col = "CN" if "CN" in cols else cols[3]

    alt = df[cn_col].to_numpy(dtype=np.int64) - 2
    keep = alt != 0
    if not np.any(keep):
        return pd.DataFrame(columns=["Chr", "Start", "End", "Alteration"])

    work = pd.DataFrame(
        {
            "Chr": df.loc[keep, "Chr"].to_numpy(dtype=np.int64),
            "Start": df.loc[keep, pos_col].to_numpy(dtype=np.int64),
            "End": df.loc[keep, "End"].to_numpy(dtype=np.int64),
            "Alteration": alt[keep],
        }
    )

    merged_rows: list[tuple[int, int, int, int]] = []
    for ch in pd.unique(work["Chr"]):
        sub = work[work["Chr"] == ch]
        rows = [
            [int(r.Chr), int(r.Start), int(r.End), int(r.Alteration)]
            for r in sub.itertuples(index=False)
        ]
        br = 1
        while len(rows) > 1 and br < len(rows):
            prev_r = rows[br - 1]
            curr_r = rows[br]
            if abs(prev_r[2] - curr_r[1]) < 10_000_000 and abs(prev_r[3] - curr_r[3]) < 2:
                if prev_r[3] < 0:
                    new_alt = min(prev_r[3], curr_r[3])
                else:
                    new_alt = max(prev_r[3], curr_r[3])
                prev_r[2] = curr_r[2]
                prev_r[3] = new_alt
                rows.pop(br)
            else:
                br += 1
        merged_rows.extend((r[0], r[1], r[2], r[3]) for r in rows)

    return pd.DataFrame(merged_rows, columns=["Chr", "Start", "End", "Alteration"])


def diff_subclones(
    sample_alter: Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    sample_name: str,
    n_sub: int,
) -> dict[str, pd.DataFrame]:
    """Compare merged alteration tables across `n_sub` subclones (`testFunc.R:361-464`)."""
    alter_list = list(sample_alter.values()) if isinstance(sample_alter, Mapping) else list(sample_alter)
    max_chrs = [int(df["Chr"].max()) for df in alter_list if len(df) > 0]
    tot_chr = max(max_chrs) if max_chrs else 22

    all_diff: dict[str, pd.DataFrame] = {}
    empty_alt = pd.DataFrame(columns=["Chr", "Start", "End", "Alteration"])
    empty_share = pd.DataFrame(columns=["Chr", "Start", "End", "Alteration", "sh_sub"])

    for sub in range(1, n_sub + 1):
        segm_sh: list[dict] = []
        segm_new: list[dict] = []
        segm_sh_sub: list[dict] = []
        cl1 = alter_list[sub - 1]

        for ch in range(1, tot_chr + 1):
            if len(cl1) == 0:
                continue
            cl1_ch = cl1[cl1["Chr"] == ch]
            if len(cl1_ch) == 0:
                continue

            for r1 in cl1_ch.itertuples(index=False):
                s1, e1, a1 = int(r1.Start), int(r1.End), int(r1.Alteration)
                sh_sub: list[int] = []
                found = 0
                found_small = 0
                last_new = {"Chr": ch, "Start": s1, "End": e1, "Alteration": a1}

                for sub2 in range(1, n_sub + 1):
                    if sub2 == sub:
                        continue
                    cl2 = alter_list[sub2 - 1]
                    if len(cl2) == 0:
                        continue
                    cl2_ch = cl2[cl2["Chr"] == ch]
                    for r2 in cl2_ch.itertuples(index=False):
                        s2, e2, a2 = int(r2.Start), int(r2.End), int(r2.Alteration)
                        if abs(a2 - a1) >= 2:
                            continue
                        if abs(s1 - s2) < 1_000_000 or abs(e1 - e2) < 1_000_000:
                            new_alt = min(a1, a2) if a1 < 0 else max(a1, a2)
                            last_new = {
                                "Chr": ch,
                                "Start": max(s1, s2),
                                "End": min(e1, e2),
                                "Alteration": new_alt,
                            }
                            len1 = float(e1 - s1)
                            len2 = float(e2 - s2)
                            if len1 <= 0.0 or len2 <= 0.0 or (len1 / len2 < 0.40) or (len2 / len1 < 0.40):
                                found_small = 1
                            else:
                                sh_sub.append(sub2)
                                found += 1
                                break

                if found == (n_sub - 1):
                    segm_sh.append(dict(last_new))
                elif found > 0:
                    for partner in sh_sub:
                        rec = dict(last_new)
                        rec["sh_sub"] = partner
                        segm_sh_sub.append(rec)
                elif found == 0 or found_small == 1:
                    segm_new.append({"Chr": ch, "Start": s1, "End": e1, "Alteration": a1})

        all_diff[f"{sample_name}_subclone{sub}"] = (
            pd.DataFrame(segm_new) if segm_new else empty_alt.copy()
        )
        all_diff[f"{sample_name}_clone{sub}"] = (
            pd.DataFrame(segm_sh) if segm_sh else empty_alt.copy()
        )
        all_diff[f"{sample_name}_share{sub}"] = (
            pd.DataFrame(segm_sh_sub) if segm_sh_sub else empty_share.copy()
        )

    return all_diff


def _test_specific_subclones_alteration(
    list_alt: dict[str, pd.DataFrame],
    n_sub: int,
    sample_name: str,
) -> pd.DataFrame | None:
    """Consolidate partially shared alterations (`testFunc.R:648-751`)."""
    share_keys = [k for k in list_alt if "share" in k]
    collected: list[pd.DataFrame] = []

    for key in share_keys:
        df = list_alt[key]
        if df is None or len(df) == 0:
            continue
        m = re.search(r"share(\d+)$", key)
        if not m:
            continue
        sub_ind = int(m.group(1))

        # Collapse duplicate (Chr, Start, End) rows by joining unique sh_sub partners
        df = df.copy()
        grouped_rows: list[dict] = []
        seen_coords: dict[tuple[int, int, int], int] = {}
        for r in df.itertuples(index=False):
            coord = (int(r.Chr), int(r.Start), int(r.End))
            if coord not in seen_coords:
                seen_coords[coord] = len(grouped_rows)
                grouped_rows.append(
                    {
                        "Chr": coord[0],
                        "Start": coord[1],
                        "End": coord[2],
                        "Alteration": int(r.Alteration),
                        "partners": [str(r.sh_sub)],
                    }
                )
            else:
                entry = grouped_rows[seen_coords[coord]]
                p_str = str(r.sh_sub)
                if p_str not in entry["partners"]:
                    entry["partners"].append(p_str)

        rows_out = []
        for entry in grouped_rows:
            sh_str = f"{sub_ind}-" + "-".join(entry["partners"])
            rows_out.append(
                {
                    "Chr": entry["Chr"],
                    "Start": entry["Start"],
                    "End": entry["End"],
                    "Alteration": entry["Alteration"],
                    "sh_sub": sh_str,
                    "Mean": 0.0,
                }
            )
        if rows_out:
            collected.append(pd.DataFrame(rows_out))

    if not collected:
        return None

    combined = pd.concat(collected, ignore_index=True)
    combined = combined.sort_values(["Chr", "Start"], kind="mergesort").reset_index(drop=True)
    combined = combined.drop_duplicates(subset=["Chr", "Start", "End", "Alteration"], keep="first").reset_index(drop=True)

    # Merge nearby (< 10 Mb) rows with identical sh_sub and |ΔAlt| < 2
    rows = combined.to_dict("records")
    i = 0
    while i < len(rows):
        ri = rows[i]
        dups = [
            j
            for j in range(len(rows))
            if rows[j]["Chr"] == ri["Chr"]
            and abs(rows[j]["Start"] - ri["Start"]) < 10_000_000
            and abs(rows[j]["End"] - ri["End"]) < 10_000_000
            and rows[j]["sh_sub"] == ri["sh_sub"]
            and abs(rows[j]["Alteration"] - ri["Alteration"]) < 2
        ]
        if len(dups) > 1:
            first_j = dups[0]
            rows[first_j]["Start"] = min(rows[j]["Start"] for j in dups)
            rows[first_j]["End"] = max(rows[j]["End"] for j in dups)
            for j in reversed(dups[1:]):
                rows.pop(j)
            i = first_j + 1
        else:
            i += 1

    return pd.DataFrame(rows) if rows else None


def test_specific_alteration(
    list_alt: dict[str, pd.DataFrame],
    n_sub: int,
    sample_name: str,
) -> dict[str, pd.DataFrame]:
    """Consolidate specific, shared-subclone, and clonal alterations (`testFunc.R:570-645`)."""
    out: dict[str, pd.DataFrame] = {}

    for k, df in list_alt.items():
        m = re.search(r"_subclone(\d+)$", k)
        if m:
            sub_ind = m.group(1)
            sub_df = df[df["Alteration"] != 0].copy() if len(df) > 0 else df.copy()
            if len(sub_df) > 0:
                sub_df = sub_df.iloc[
                    np.argsort(-np.abs(sub_df["Alteration"].to_numpy()), kind="mergesort")
                ].reset_index(drop=True)
            out[f"{sample_name}_subclone{sub_ind}"] = sub_df

    clone_frames = [
        df for k, df in list_alt.items() if "_clone" in k and df is not None and len(df) > 0
    ]
    if clone_frames:
        clone = pd.concat(clone_frames, ignore_index=True)
        clone = clone.drop_duplicates(subset=["Chr", "Start", "End"], keep="first").reset_index(drop=True)
        rows = clone.to_dict("records")
        i = 0
        while i < len(rows):
            ri = rows[i]
            dups = [
                j
                for j in range(len(rows))
                if rows[j]["Chr"] == ri["Chr"]
                and abs(rows[j]["Start"] - ri["Start"]) < 10_000_000
                and abs(rows[j]["End"] - ri["End"]) < 10_000_000
            ]
            if len(dups) > 1:
                first_j = dups[0]
                rows[first_j]["Start"] = min(rows[j]["Start"] for j in dups)
                rows[first_j]["End"] = max(rows[j]["End"] for j in dups)
                for j in reversed(dups[1:]):
                    rows.pop(j)
                i = first_j + 1
            else:
                i += 1
        clone_df = pd.DataFrame(rows)
        clone_df = clone_df[clone_df["Alteration"] != 0].copy()
        clone_df = clone_df.sort_values(["Chr", "Start"], kind="mergesort").reset_index(drop=True)
        clone_df = clone_df.iloc[
            np.argsort(-np.abs(clone_df["Alteration"].to_numpy()), kind="mergesort")
        ].reset_index(drop=True)
        out[f"{sample_name}_clone"] = clone_df

    if n_sub > 2:
        share_df = _test_specific_subclones_alteration(list_alt, n_sub, sample_name)
        if share_df is not None and len(share_df) > 0:
            share_df = share_df[share_df["Alteration"] != 0].reset_index(drop=True)
            out[f"{sample_name}_shareSubclone"] = share_df

    return out


def annote_band_oncoheat(
    mtx_annot: pd.DataFrame,
    diff_sub: Mapping[str, pd.DataFrame],
    n_sub: int,
    organism: str = "human",
) -> pd.DataFrame:
    """Annotate alteration intervals with cytobands and construct OncoHeat matrix (`testFunc.R:921-1028`)."""
    non_empty = {
        k: df.copy() for k, df in diff_sub.items() if df is not None and len(df) > 0
    }
    onco = pd.DataFrame(index=[f"Subclone{i}" for i in range(1, n_sub + 1)])
    if not non_empty:
        return onco

    is_human = organism.strip().lower() in ("human", "hsapiens", "hg38", "grch38")
    band_map: dict[str, str] = {}
    if is_human:
        bm = load_biomart_gene_info()
        for sym, bnd in zip(bm["geneSymbol"].astype(str), bm["band"].astype(str)):
            if sym not in band_map:
                band_map[sym] = bnd

    labeled_tables: dict[str, pd.DataFrame] = {}
    for key, df in non_empty.items():
        labels: list[str] = []
        for r in df.itertuples(index=False):
            ch = int(r.Chr)
            st = int(r.Start)
            en = int(r.End)
            if is_human:
                sub_ann = mtx_annot[mtx_annot["seqnames"] == ch]
                pos_sta = np.flatnonzero(sub_ann["start"].to_numpy() == st)
                pos_end = np.flatnonzero(sub_ann["end"].to_numpy() == en)
                if len(pos_sta) > 0 and len(pos_end) > 0:
                    lo = int(pos_sta[0])
                    hi = int(pos_end[-1])
                    if lo <= hi:
                        genes_span = sub_ann.iloc[lo : hi + 1]["gene_name"].astype(str).tolist()
                    else:
                        genes_span = sub_ann.iloc[hi : lo + 1]["gene_name"].astype(str).tolist()
                else:
                    overlap = sub_ann[(sub_ann["end"] >= st) & (sub_ann["start"] <= en)]
                    genes_span = overlap["gene_name"].astype(str).tolist()
                found = [g for g in genes_span if g in band_map]
                if found:
                    band_str = f"{band_map[found[0]]}-{band_map[found[-1]]}"
                else:
                    band_str = f"{st}-{en}"
                labels.append(f"{ch} ({band_str}) ")
            else:
                labels.append(f"{ch}-{st}-{en}")
        df_l = df.copy()
        df_l["BandLabel"] = labels
        labeled_tables[key] = df_l

    # Build columns in a dict first to avoid pandas DataFrame fragmentation
    cols_dict: dict[str, np.ndarray] = {}

    # 1. Subclone-specific alterations (regex handles n_sub >= 10!)
    for key, df in labeled_tables.items():
        m = re.search(r"_subclone(\d+)$", key)
        if not m:
            continue
        sub_idx = int(m.group(1))
        for r in df.itertuples(index=False):
            vect = np.zeros(n_sub, dtype=np.int64)
            if 1 <= sub_idx <= n_sub:
                vect[sub_idx - 1] = int(r.Alteration)
            cols_dict[r.BandLabel] = vect

    # 2. Clonal alterations shared by all subclones
    for key, df in labeled_tables.items():
        if not key.endswith("_clone"):
            continue
        for r in df.itertuples(index=False):
            cols_dict[r.BandLabel] = np.full(n_sub, int(r.Alteration), dtype=np.int64)

    # 3. Partially shared subclone alterations
    for key, df in labeled_tables.items():
        if "shareSubclone" not in key:
            continue
        for r in df.itertuples(index=False):
            vect = np.zeros(n_sub, dtype=np.int64)
            for tok in str(r.sh_sub).split("-"):
                if tok.isdigit():
                    idx = int(tok)
                    if 1 <= idx <= n_sub:
                        vect[idx - 1] = int(r.Alteration)
            cols_dict[r.BandLabel] = vect

    return pd.DataFrame(cols_dict, index=[f"Subclone{i}" for i in range(1, n_sub + 1)])


# ==============================================================================
# 5. 亚克隆差异表达 (`genesDE`: 向量化 Welch t-test) 与 Numba 多核 GSEA (`pathwayAnalysis`)
# ==============================================================================


def genes_de(
    count_mtx_norm: np.ndarray,
    count_mtx_annot: pd.DataFrame,
    cell_names: Sequence[str],
    clusters_sub: Mapping[str, int],
    diff_subcl: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Vectorized Welch t-test DE for genes inside subclone-specific CNAs (`testFunc.R:753-844`)."""
    cell_to_idx = {str(c): i for i, c in enumerate(cell_names)}
    out: dict[str, pd.DataFrame] = {}

    for key, spec_df in diff_subcl.items():
        m = re.search(r"_subclone(\d+)$", key)
        if not m or spec_df is None or len(spec_df) == 0:
            continue
        sub_id = int(m.group(1))
        idx1 = [cell_to_idx[c] for c, cid in clusters_sub.items() if cid == sub_id and c in cell_to_idx]
        idx2 = [cell_to_idx[c] for c, cid in clusters_sub.items() if cid != sub_id and c in cell_to_idx]
        if len(idx1) < 2 or len(idx2) < 2:
            continue

        for r in spec_df.itertuples(index=False):
            ch = int(r.Chr)
            st = int(r.Start)
            en = int(r.End)
            ch_mask = count_mtx_annot["seqnames"].to_numpy() == ch
            pos_sta = np.flatnonzero(ch_mask & (count_mtx_annot["start"].to_numpy() == st))
            pos_end = np.flatnonzero(ch_mask & (count_mtx_annot["end"].to_numpy() == en))
            if len(pos_sta) > 0 and len(pos_end) > 0:
                lo, hi = int(pos_sta[0]), int(pos_end[-1])
                gene_idx = np.arange(min(lo, hi), max(lo, hi) + 1)
            else:
                gene_idx = np.flatnonzero(
                    ch_mask
                    & (count_mtx_annot["end"].to_numpy() >= st)
                    & (count_mtx_annot["start"].to_numpy() <= en)
                )
            if len(gene_idx) == 0:
                continue

            H1 = count_mtx_norm[np.ix_(gene_idx, idx1)]
            H2 = count_mtx_norm[np.ix_(gene_idx, idx2)]
            fc = H1.mean(axis=1) - H2.mean(axis=1)
            _, pvals = stats.ttest_ind(H1, H2, axis=1, equal_var=False)
            pvals = np.where(np.isnan(pvals), 1.0, pvals)

            # Match testFunc.R:805 zero p-value floor
            nonzero = pvals[pvals > 0.0]
            if len(nonzero) > 0:
                pvals_safe = np.where(pvals == 0.0, 0.1 * float(nonzero.min()), pvals)
            else:
                pvals_safe = np.where(pvals == 0.0, np.finfo(np.float64).tiny, pvals)

            neg_log10_p = -np.log10(pvals_safe)
            de_df = pd.DataFrame(
                {
                    "gene": count_mtx_annot.iloc[gene_idx]["gene_name"].astype(str).to_numpy(),
                    "fc": fc,
                    "p_value": pvals,
                    "neg_log10_p": neg_log10_p,
                }
            ).sort_values(["fc", "neg_log10_p"], key=lambda s: np.abs(s) if s.name == "fc" else s, ascending=False).reset_index(drop=True)
            out[f"subclone{sub_id}_chr{ch}:{st}-{en}"] = de_df

    return out


@numba.njit(inline="always")
def _splitmix64_gsea(x: np.uint64) -> np.uint64:
    z = np.uint64(x + np.uint64(0x9E3779B97F4A7C15))
    z = np.uint64((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    z = np.uint64((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    return np.uint64(z ^ (z >> np.uint64(31)))


@numba.njit(inline="always")
def _gsea_es_from_sorted_hits(abs_scores: np.ndarray, hits_sorted: np.ndarray, n_total: int) -> float:
    """Exact Subramanian weighted KS enrichment score (p = 1) in O(k) given sorted hit indices."""
    k = hits_sorted.shape[0]
    n_miss = float(n_total - k)
    nr = 0.0
    for i in range(k):
        nr += abs_scores[hits_sorted[i]]
    if nr == 0.0:
        inv_nr = 1.0 / float(k)
        use_uniform = True
    else:
        inv_nr = 1.0 / nr
        use_uniform = False
    inv_miss = 1.0 / n_miss

    running = 0.0
    max_es = 0.0
    min_es = 0.0
    prev_pos = -1

    for i in range(k):
        pos = hits_sorted[i]
        misses = pos - prev_pos - 1
        if misses > 0:
            running -= float(misses) * inv_miss
            if running < min_es:
                min_es = running
        if use_uniform:
            running += inv_nr
        else:
            running += abs_scores[pos] * inv_nr
        if running > max_es:
            max_es = running
        prev_pos = pos

    # Trailing misses
    tail = n_total - 1 - prev_pos
    if tail > 0:
        running -= float(tail) * inv_miss
        if running < min_es:
            min_es = running

    if max_es >= -min_es:
        return max_es
    return min_es


@numba.njit(parallel=True, cache=True)
def _gsea_permutation_kernel(
    abs_scores: np.ndarray,
    pw_hits_flat: np.ndarray,
    pw_offsets: np.ndarray,
    n_perm: int,
    seed: np.uint64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(k log k) parallel Numba GSEA kernel across all pathways."""
    n_pw = pw_offsets.shape[0] - 1
    n_total = abs_scores.shape[0]

    es_out = np.empty(n_pw, dtype=np.float64)
    nes_out = np.empty(n_pw, dtype=np.float64)
    pval_out = np.empty(n_pw, dtype=np.float64)

    for p in numba.prange(n_pw):
        st = pw_offsets[p]
        en = pw_offsets[p + 1]
        k = en - st
        hits = pw_hits_flat[st:en]
        obs_es = _gsea_es_from_sorted_hits(abs_scores, hits, n_total)
        es_out[p] = obs_es

        # Fast partial Fisher-Yates sampling of k distinct indices from [0, n_total)
        # Uses sparse swap table to achieve O(k) memory & time per permutation
        state = _splitmix64_gsea(np.uint64(seed + np.uint64(p + 1) * np.uint64(0x9E3779B97F4A7C15)))
        pool = np.arange(n_total, dtype=np.int32)
        sample_idx = np.empty(k, dtype=np.int32)
        swapped_j = np.empty(k, dtype=np.int32)

        pos_sum = 0.0
        pos_cnt = 0
        neg_sum = 0.0
        neg_cnt = 0
        ge_cnt = 0

        for _ in range(n_perm):
            for i in range(k):
                state = _splitmix64_gsea(state)
                rem = n_total - i
                j = i + int(state % np.uint64(rem))
                swapped_j[i] = j
                val = pool[j]
                pool[j] = pool[i]
                pool[i] = val
                sample_idx[i] = val

            # Restore pool in reverse order in O(k)
            for i in range(k - 1, -1, -1):
                j = swapped_j[i]
                tmp = pool[j]
                pool[j] = pool[i]
                pool[i] = tmp

            sample_idx.sort()
            perm_es = _gsea_es_from_sorted_hits(abs_scores, sample_idx, n_total)
            if perm_es >= 0.0:
                pos_sum += perm_es
                pos_cnt += 1
            else:
                neg_sum += perm_es
                neg_cnt += 1

            if obs_es >= 0.0:
                if perm_es >= obs_es:
                    ge_cnt += 1
            else:
                if perm_es <= obs_es:
                    ge_cnt += 1

        if obs_es >= 0.0:
            mean_same = (pos_sum / float(pos_cnt)) if pos_cnt > 0 else 1.0
            nes_out[p] = obs_es / mean_same if mean_same != 0.0 else 0.0
            pval_out[p] = float(ge_cnt + 1) / float(pos_cnt + 1)
        else:
            mean_same = (abs(neg_sum) / float(neg_cnt)) if neg_cnt > 0 else 1.0
            nes_out[p] = obs_es / mean_same if mean_same != 0.0 else 0.0
            pval_out[p] = float(ge_cnt + 1) / float(neg_cnt + 1)

    return es_out, nes_out, pval_out


def pathway_analysis(
    count_mtx_norm: np.ndarray,
    gene_names: Sequence[str],
    cell_names: Sequence[str],
    clusters_sub: Mapping[str, int],
    organism: str = "human",
    min_size: int = 15,
    max_size: int = 500,
    n_perm: int = 10000,
    n_jobs: int | None = 16,
    random_state: int | None = 1,
) -> dict[int, pd.DataFrame]:
    """Multi-core Numba Reactome GSEA per subclone (`testFunc.R:846-908`)."""
    cell_to_idx = {str(c): i for i, c in enumerate(cell_names)}
    genes_arr = np.asarray(gene_names, dtype=str)
    pathways_dict = load_pathways(organism=organism)
    sub_ids = sorted(set(clusters_sub.values()))
    results: dict[int, pd.DataFrame] = {}

    seed_base = np.uint64(1 if random_state is None else (int(random_state) & 0xFFFFFFFFFFFFFFFF))

    with scevan_threads(n_jobs):
        for sub_id in sub_ids:
            idx1 = [cell_to_idx[c] for c, cid in clusters_sub.items() if cid == sub_id and c in cell_to_idx]
            idx2 = [cell_to_idx[c] for c, cid in clusters_sub.items() if cid != sub_id and c in cell_to_idx]
            if len(idx1) == 0 or len(idx2) == 0:
                continue

            rank_data = count_mtx_norm[:, idx1].mean(axis=1) - count_mtx_norm[:, idx2].mean(axis=1)
            order = np.argsort(-rank_data, kind="mergesort")
            sorted_genes = genes_arr[order]
            abs_scores = np.ascontiguousarray(np.abs(rank_data[order]), dtype=np.float64)
            rank_pos = {g: i for i, g in enumerate(sorted_genes.tolist())}

            pw_names: list[str] = []
            pw_sizes: list[int] = []
            flat_hits: list[int] = []
            offsets: list[int] = [0]

            for pw_name, pw_genes in pathways_dict.items():
                hits = sorted({rank_pos[g] for g in pw_genes if g in rank_pos})
                k = len(hits)
                if min_size <= k <= max_size:
                    pw_names.append(pw_name.replace("REACTOME_", ""))
                    pw_sizes.append(k)
                    flat_hits.extend(hits)
                    offsets.append(len(flat_hits))

            if not pw_names:
                results[sub_id] = pd.DataFrame(columns=["pathway", "size", "ES", "NES", "pval", "padj"])
                continue

            es, nes, pval = _gsea_permutation_kernel(
                abs_scores,
                np.asarray(flat_hits, dtype=np.int32),
                np.asarray(offsets, dtype=np.int32),
                int(n_perm),
                np.uint64(seed_base + np.uint64(sub_id * 1009)),
            )
            padj = _bh_fdr_columns(pval[:, None])[:, 0]
            df = pd.DataFrame(
                {
                    "pathway": pw_names,
                    "size": pw_sizes,
                    "ES": es,
                    "NES": nes,
                    "pval": pval,
                    "padj": padj,
                }
            ).sort_values(["padj", "NES"], ascending=[True, False], kind="mergesort").reset_index(drop=True)
            results[sub_id] = df

    return results


# ==============================================================================
# 6. 完整亚克隆分析主管线 (`subcloneAnalysisPipeline`, `pipelineCNA.R:150-274`)
# ==============================================================================


def subclone_analysis_pipeline(
    count_mtx_norm: np.ndarray,
    genes_annot: pd.DataFrame,
    cna_mat: np.ndarray,
    cell_names: Sequence[str],
    tum_cells: Sequence[str],
    mtx_vega: np.ndarray,
    mtx_vega_cells: Sequence[str],
    sample_name: str = "sample",
    organism: str = "human",
    do_pathway: bool = True,
    n_jobs: int | None = 16,
    random_state: int | None = 1,
) -> SubcloneResult:
    """Execute full SCEVAN subclonal discovery, OncoHeat collapse, Welch DE, and Reactome GSEA."""
    # Step 1: PCA + SNN + weighted Louvain clustering
    clusters_sub, modularity, dropped_small = cluster_snn_louvain(
        mtx_vega,
        cell_names=mtx_vega_cells,
        k=10,
        n_jobs=n_jobs,
        random_state=random_state,
    )
    n_sub = len(set(clusters_sub.values()))

    # Gating check: preserve all tumor cells if gating fails (fixes upstream hc.clus <- 0 bug)
    if not (n_sub > 1 and modularity > 0.13):
        return SubcloneResult(
            found_subclones=False,
            n_subclones=0,
            modularity=modularity,
            clusters_sub={},
            reclassified_normal=[],
        )

    # Step 2: Per-subclone vegaMC + getCNcall + falseSubclone filtering
    clusters_sub, subclone_cn, false_cells, sub_cna_mtx, sub_cna_cells = _segment_subclones(
        cna_mat=cna_mat,
        genes_annot=genes_annot,
        cell_names=cell_names,
        clusters_sub=clusters_sub,
        organism=organism,
        n_jobs=n_jobs,
        random_state=random_state,
    )
    reclassified_normal = list(dropped_small) + list(false_cells)
    n_sub = len(subclone_cn)

    if n_sub <= 1:
        return SubcloneResult(
            found_subclones=False,
            n_subclones=0,
            modularity=modularity,
            clusters_sub={},
            reclassified_normal=reclassified_normal,
        )

    # Step 3: Variant merging, comparison & OncoHeat generation
    sample_alter = {
        f"{sample_name}_subclone{sid}": get_possible_spec_alt_from_seg(cn_df)
        for sid, cn_df in sorted(subclone_cn.items())
    }
    diff_raw = diff_subclones(sample_alter, sample_name=sample_name, n_sub=n_sub)
    diff_subcl = test_specific_alteration(diff_raw, n_sub=n_sub, sample_name=sample_name)
    oncoheat = annote_band_oncoheat(genes_annot, diff_subcl, n_sub=n_sub, organism=organism)

    # Step 4: Identical-subclone row collapse in OncoHeat (pipelineCNA.R:183-228)
    if oncoheat.shape[1] > 0 and oncoheat.shape[0] > 1:
        vals = oncoheat.to_numpy()
        merge_map: dict[int, int] = {}
        for i in range(n_sub):
            for j in range(i + 1, n_sub):
                if np.array_equal(vals[i], vals[j]) and (j + 1) not in merge_map:
                    root = i + 1
                    while root in merge_map:
                        root = merge_map[root]
                    merge_map[j + 1] = root

        if merge_map:
            merged_clusters = {
                c: merge_map.get(cid, cid) for c, cid in clusters_sub.items()
            }
            sorted_u = sorted(set(merged_clusters.values()))
            remap = {old: new for new, old in enumerate(sorted_u, start=1)}
            clusters_sub = {c: remap[cid] for c, cid in merged_clusters.items()}
            n_sub = len(sorted_u)

            if n_sub > 1:
                clusters_sub, subclone_cn, false_cells2, sub_cna_mtx, sub_cna_cells = _segment_subclones(
                    cna_mat=cna_mat,
                    genes_annot=genes_annot,
                    cell_names=cell_names,
                    clusters_sub=clusters_sub,
                    organism=organism,
                    n_jobs=n_jobs,
                    random_state=random_state,
                )
                reclassified_normal.extend(false_cells2)
                n_sub = len(subclone_cn)
                if n_sub > 1:
                    sample_alter = {
                        f"{sample_name}_subclone{sid}": get_possible_spec_alt_from_seg(cn_df)
                        for sid, cn_df in sorted(subclone_cn.items())
                    }
                    diff_raw = diff_subclones(sample_alter, sample_name=sample_name, n_sub=n_sub)
                    diff_subcl = test_specific_alteration(diff_raw, n_sub=n_sub, sample_name=sample_name)
                    oncoheat = annote_band_oncoheat(genes_annot, diff_subcl, n_sub=n_sub, organism=organism)

    if n_sub <= 1:
        return SubcloneResult(
            found_subclones=False,
            n_subclones=0,
            modularity=modularity,
            clusters_sub={},
            reclassified_normal=reclassified_normal,
        )

    # Step 5: Subclone differential expression (always run per R pipelineCNA) & Reactome GSEA
    de_res = genes_de(count_mtx_norm, genes_annot, cell_names, clusters_sub, diff_subcl)

    pw_res: dict[int, pd.DataFrame] = {}
    if do_pathway:
        pw_res = pathway_analysis(
            count_mtx_norm=count_mtx_norm,
            gene_names=genes_annot["gene_name"].astype(str).to_numpy(),
            cell_names=cell_names,
            clusters_sub=clusters_sub,
            organism=organism,
            n_perm=10000,
            n_jobs=n_jobs,
            random_state=random_state,
        )

    return SubcloneResult(
        found_subclones=True,
        n_subclones=n_sub,
        modularity=modularity,
        clusters_sub=clusters_sub,
        reclassified_normal=reclassified_normal,
        subclone_cn=subclone_cn,
        subclone_cna_mtx=sub_cna_mtx,
        subclone_cna_cells=sub_cna_cells,
        diff_subclones=diff_subcl,
        oncoheat=oncoheat,
        de_genes=de_res,
        pathways=pw_res,
    )
