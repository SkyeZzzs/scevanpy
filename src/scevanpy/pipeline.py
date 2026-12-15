"""End-to-end single-sample functional pipeline (`pipeline_cna`, mirrors `pipelineCNA.R`)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from scevanpy.classify import ClassifyResult, classify_tumor_cells
from scevanpy.cncall import get_cn_call
from scevanpy.preprocess import PreprocessResult, preprocess_mtx
from scevanpy.subclones import SubcloneResult, segm_tumor_matrix, subclone_analysis_pipeline
from scevanpy.vegamc import run_vegamc


@dataclass
class PipelineResult:
    """Complete result bundle returned by `pipeline_cna`."""

    class_df: pd.DataFrame  # indexed by cell name: class, confidentNormal, normalType, subclone
    cna_mat: np.ndarray  # (n_genes, n_cells_kept) float64 relative CNA matrix
    cna_segmented: np.ndarray  # (n_genes, n_cells_kept) float64 segmented CNA matrix
    genes_annot: pd.DataFrame
    cell_names: np.ndarray
    confident_normal: dict[str, str]
    clonal_cn: pd.DataFrame | None
    onlytumor_prof: pd.DataFrame | None
    subclone_result: SubcloneResult | None
    linkage_matrix: np.ndarray
    runtime_sec: float
    timings: dict[str, float] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)


def _validate_expression_input(X: np.ndarray | sparse.spmatrix) -> None:
    """Validate that input expression matrix is non-negative and finite."""
    if sparse.issparse(X):
        if X.nnz > 0:
            d = X.data
            if not np.all(np.isfinite(d)):
                raise ValueError("Input expression matrix contains NaN or infinite values.")
            if float(d.min()) < 0.0:
                raise ValueError(
                    "Input expression matrix contains negative values. "
                    "Provide non-negative expression counts (e.g., raw UMI counts or uncentered Smart-seq2 expression)."
                )
    else:
        arr = np.asarray(X)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input expression matrix contains NaN or infinite values.")
        if arr.size > 0 and float(arr.min()) < 0.0:
            raise ValueError(
                "Input expression matrix contains negative values. "
                "Provide non-negative expression counts (e.g., raw UMI counts or uncentered Smart-seq2 expression)."
            )


def pipeline_cna(
    count_mtx: np.ndarray | sparse.spmatrix | pd.DataFrame,
    gene_names: Sequence[str] | None = None,
    cell_names: Sequence[str] | None = None,
    sample: str = "sample",
    norm_cells: Sequence[str] | None = None,
    subclones: bool = True,
    clonal_cn: bool = True,
    beta_vega: float = 0.5,
    organism: str = "human",
    custom_gene_pos: pd.DataFrame | None = None,
    ngenes_chr: int = 5,
    perc_genes: float = 10.0,
    fixed_normal_cells: bool = False,
    distance: str = "euclidean",
    additional_gene_sets: Mapping[str, Sequence[str]] | None = None,
    scevan_signatures: bool = True,
    do_pathway: bool = True,
    n_jobs: int | None = 16,
    random_state: int | None = 1,
    output_dir: str | os.PathLike[str] | None = None,
) -> PipelineResult:
    """Run the complete SCEVAN single-sample CNA and subclone analysis pipeline.

    Parameters
    ----------
    count_mtx
        Non-negative expression matrix in **genes × cells** orientation (dense
        array, SciPy sparse matrix, or pandas DataFrame). For Scanpy `AnnData`
        (cells × genes), prefer `scevanpy.tl.scevan(adata, ...)`.
    perc_genes
        Minimum percentage of cells expressing a gene (`0..100`, default `10.0`
        matching R `SCEVAN::pipelineCNA`).
    norm_cells
        Optional list of known normal cell names. When `None`, runs unsupervised
        `yaGST` discovery of up to 30 confident normal cells.
    subclones
        Whether to run subclonal structure discovery (default `True`).
    clonal_cn
        Whether to infer clonal copy-number profile (`beta=3.0` + EM, default `True`).
    do_pathway
        Whether to run Reactome GSEA (`n_perm=10000`) per subclone when valid
        subclones are detected (default `True`, matching R `SCEVAN::pipelineCNA`).
    output_dir
        Optional directory to export `.tsv` / `.seg` result tables.
    """
    t_total_start = time.perf_counter()
    timings: dict[str, float] = {}

    if isinstance(count_mtx, pd.DataFrame):
        all_genes = count_mtx.index.astype(str).to_numpy() if gene_names is None else np.asarray(gene_names, dtype=str)
        all_cells = count_mtx.columns.astype(str).to_numpy() if cell_names is None else np.asarray(cell_names, dtype=str)
        X_in: np.ndarray | sparse.spmatrix = count_mtx.to_numpy(dtype=np.float64, copy=False)
    else:
        if gene_names is None or cell_names is None:
            raise ValueError("`gene_names` and `cell_names` must be provided for non-DataFrame input.")
        all_genes = np.asarray(gene_names, dtype=str)
        all_cells = np.asarray(cell_names, dtype=str)
        X_in = count_mtx

    _validate_expression_input(X_in)

    normal_not_known = norm_cells is None or len(norm_cells) == 0

    # 1. Preprocessing + unsupervised yaGST normal cell discovery
    t0 = time.perf_counter()
    res_proc: PreprocessResult = preprocess_mtx(
        X_in,
        gene_names=all_genes,
        cell_names=all_cells,
        ngenes_chr=ngenes_chr,
        perc_genes=float(perc_genes) / 100.0,
        find_confident=normal_not_known,
        additional_gene_sets=additional_gene_sets,
        scevan_signatures=scevan_signatures,
        organism=organism,
        custom_gene_pos=custom_gene_pos,
        n_jobs=n_jobs,
    )
    timings["preprocess"] = time.perf_counter() - t0

    if normal_not_known:
        norm_cell_dict = dict(res_proc.norm_cell)
        norm_list = list(norm_cell_dict.keys())
    else:
        kept_set = set(res_proc.cell_names.tolist())
        norm_list = [str(c) for c in norm_cells if str(c) in kept_set]  # type: ignore[union-attr]
        norm_cell_dict = {c: "known_normal" for c in norm_list}

    # 2. Baseline removal, tanh smoothing, vegaMC, and 2-pass Ward.D tumor classification
    t0 = time.perf_counter()
    res_class: ClassifyResult = classify_tumor_cells(
        res_proc.count_mtx_norm,
        res_proc.count_mtx_annot,
        res_proc.cell_names,
        norm_cell_names=norm_list,
        distance=distance,
        segmentation_class=True,
        smooth=True,
        beta_vega=beta_vega,
        fixed_normal_cells=fixed_normal_cells,
        n_jobs=n_jobs,
        random_state=random_state,
    )
    timings["classify"] = time.perf_counter() - t0

    # Assemble cell classification table across ALL input cells (filtered / normal / tumor)
    class_df = pd.DataFrame(
        {
            "class": "filtered",
            "confidentNormal": False,
            "normalType": pd.Series([pd.NA] * len(all_cells), dtype="object"),
            "subclone": pd.Series([pd.NA] * len(all_cells), dtype="object"),
        },
        index=pd.Index(all_cells, name="cell"),
    )
    class_df.loc[res_class.cell_names, "class"] = "normal"
    if res_class.tum_cells:
        class_df.loc[res_class.tum_cells, "class"] = "tumor"
    for c, ntype in norm_cell_dict.items():
        if c in class_df.index:
            class_df.loc[c, "confidentNormal"] = True
            class_df.loc[c, "normalType"] = ntype

    # 3. Clonal copy-number profile on all tumor cells (beta = 3.0 + 5-state EM)
    clonal_df: pd.DataFrame | None = None
    if clonal_cn and len(res_class.tum_cells) >= 2:
        t0 = time.perf_counter()
        cell_to_idx = {str(c): i for i, c in enumerate(res_class.cell_names)}
        tum_idx = [cell_to_idx[c] for c in res_class.tum_cells]
        tum_mat = res_class.cna_mat[:, tum_idx]
        v_clonal = run_vegamc(
            tum_mat,
            chromosomes=res_proc.count_mtx_annot["seqnames"].to_numpy(dtype=np.int32),
            positions=res_proc.count_mtx_annot["end"].to_numpy(dtype=np.int64),
            beta=3.0,
            n_jobs=n_jobs,
            random_state=random_state,
        )
        clonal_df = get_cn_call(
            tum_mat,
            res_proc.count_mtx_annot,
            v_clonal.breaks_1based,
            clonal=True,
            organism=organism,
            segm_mean_vega=v_clonal.segmentation["Mean"].to_numpy(),
        )
        timings["clonal_cn"] = time.perf_counter() - t0

    # 4. Tumor-only fine-grain segmentation (always run per pipelineCNA.R:62)
    onlytumor_prof: pd.DataFrame | None = None
    mtx_vega: np.ndarray | None = None
    vega_cells: list[str] = []
    if len(res_class.tum_cells) >= 2:
        t0 = time.perf_counter()
        mtx_vega, vega_cells, v_only = segm_tumor_matrix(
            res_class.cna_mat,
            res_proc.count_mtx_annot,
            res_class.cell_names,
            res_class.tum_cells,
            beta_vega=beta_vega,
            n_jobs=n_jobs,
            random_state=random_state,
        )
        onlytumor_prof = v_only.segmentation[["Chr", "Start", "End", "Mean"]].rename(
            columns={"Start": "Pos"}
        ).reset_index(drop=True)
        timings["segm_tumor"] = time.perf_counter() - t0

    # 5. Subclonal analysis pipeline (includes genesDE and Reactome GSEA by default)
    sub_res: SubcloneResult | None = None
    if subclones and mtx_vega is not None and len(res_class.tum_cells) >= 4:
        t0 = time.perf_counter()
        sub_res = subclone_analysis_pipeline(
            count_mtx_norm=res_proc.count_mtx_norm,
            genes_annot=res_proc.count_mtx_annot,
            cna_mat=res_class.cna_mat,
            cell_names=res_class.cell_names,
            tum_cells=res_class.tum_cells,
            mtx_vega=mtx_vega,
            mtx_vega_cells=vega_cells,
            sample_name=sample,
            organism=organism,
            do_pathway=do_pathway,
            n_jobs=n_jobs,
            random_state=random_state,
        )
        if sub_res.reclassified_normal:
            class_df.loc[sub_res.reclassified_normal, "class"] = "normal"
        if sub_res.found_subclones:
            for c, sid in sub_res.clusters_sub.items():
                class_df.loc[c, "subclone"] = str(sid)
        timings["subclones"] = time.perf_counter() - t0

    runtime_sec = time.perf_counter() - t_total_start
    timings["total"] = runtime_sec

    # Optional file exports
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        class_df.to_csv(out_path / f"{sample}_class.tsv", sep="\t")
        if clonal_df is not None:
            clonal_df.to_csv(out_path / f"{sample}_Clonal_CN.seg", sep="\t", index=False)
        if sub_res is not None and sub_res.found_subclones:
            for sid, sdf in sub_res.subclone_cn.items():
                sdf.to_csv(out_path / f"{sample}_subclone{sid}_CN.seg", sep="\t", index=False)
            if sub_res.oncoheat is not None:
                sub_res.oncoheat.to_csv(out_path / f"{sample}_oncoheat.tsv", sep="\t")

    return PipelineResult(
        class_df=class_df,
        cna_mat=res_class.cna_mat,
        cna_segmented=res_class.cna_segmented,
        genes_annot=res_proc.count_mtx_annot,
        cell_names=res_class.cell_names,
        confident_normal=norm_cell_dict,
        clonal_cn=clonal_df,
        onlytumor_prof=onlytumor_prof,
        subclone_result=sub_res,
        linkage_matrix=res_class.linkage_matrix,
        runtime_sec=runtime_sec,
        timings=timings,
        params={
            "sample": sample,
            "organism": organism,
            "beta_vega": beta_vega,
            "ngenes_chr": ngenes_chr,
            "perc_genes": perc_genes,
            "subclones": subclones,
            "clonal_cn": clonal_cn,
            "fixed_normal_cells": fixed_normal_cells,
            "distance": distance,
            "do_pathway": do_pathway,
            "n_jobs": n_jobs,
            "random_state": random_state,
        },
    )
