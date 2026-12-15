"""Scanpy-native `tl` interface (`scevanpy.tl.scevan`)."""

from __future__ import annotations

import os
from typing import Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from scevanpy.multisample import compare_clonal_profiles
from scevanpy.pipeline import PipelineResult, pipeline_cna


def _resolve_norm_cells(
    adata: ad.AnnData,
    norm_cells: str | Sequence[str] | np.ndarray | None,
) -> list[str] | None:
    """Resolve `norm_cells` from cell list, boolean mask, or `adata.obs` column."""
    if norm_cells is None:
        return None
    if isinstance(norm_cells, str):
        if norm_cells not in adata.obs.columns:
            raise KeyError(
                f"norm_cells='{norm_cells}' not found in adata.obs.columns ({list(adata.obs.columns)})."
            )
        col = adata.obs[norm_cells]
        if pd.api.types.is_bool_dtype(col):
            mask = col.to_numpy(dtype=bool)
        else:
            vals = col.astype(str).str.lower().str.strip()
            mask = vals.isin({"normal", "non malignant", "non-malignant", "non_malignant", "true", "1", "yes"}).to_numpy()
        return adata.obs_names[mask].astype(str).tolist()

    arr = np.asarray(norm_cells)
    if arr.dtype == bool and len(arr) == adata.n_obs:
        return adata.obs_names[arr].astype(str).tolist()
    return [str(c) for c in norm_cells]


def _extract_matrix_gc(adata: ad.AnnData, layer: str | None) -> np.ndarray | sparse.spmatrix:
    """Extract genes × cells expression matrix from `adata.layers[layer]` or `adata.X`."""
    mat = adata.layers[layer] if layer is not None else adata.X
    if sparse.issparse(mat):
        return mat.T.tocsc()
    return np.asarray(mat, dtype=np.float64).T


def scevan(
    adata: ad.AnnData,
    layer: str | None = None,
    batch_key: str | None = None,
    norm_cells: str | Sequence[str] | np.ndarray | None = None,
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
    key_added: str = "scevan",
    output_dir: str | os.PathLike[str] | None = None,
    copy: bool = False,
) -> ad.AnnData | None:
    """Infer single-cell CNA profiles, malignant/normal classes, and tumor subclones.

    Results are stored in standard Scanpy slots:
    - `adata.obs[f"{key_added}_class"]`: Categorical (`"tumor"`, `"normal"`, `"filtered"`)
    - `adata.obs[f"{key_added}_confident_normal"]`: `bool`
    - `adata.obs[f"{key_added}_normal_type"]`: Categorical TME cell type (`NaN` for non-confident)
    - `adata.obs[f"{key_added}_subclone"]`: Categorical subclone ID (`"1"`, `"2"`, ..., `NaN` for non-tumor)
    - `adata.obsm[f"X_{key_added}"]`: `(n_obs, n_cnv_genes)` `float32` relative CNA matrix (`NaN` for filtered cells)
    - `adata.uns[key_added]`: dict with `genes_annot`, `clonal_cn`, `subclone_cn`,
      `diff_subclones`, `oncoheat`, `de_genes`, `pathways`, `runtime_sec`, `params`.
    """
    target = adata.copy() if copy else adata
    resolved_norm = _resolve_norm_cells(target, norm_cells)

    if batch_key is None:
        X_gc = _extract_matrix_gc(target, layer=layer)
        res = pipeline_cna(
            X_gc,
            gene_names=target.var_names.astype(str).to_numpy(),
            cell_names=target.obs_names.astype(str).to_numpy(),
            sample=key_added,
            norm_cells=resolved_norm,
            subclones=subclones,
            clonal_cn=clonal_cn,
            beta_vega=beta_vega,
            organism=organism,
            custom_gene_pos=custom_gene_pos,
            ngenes_chr=ngenes_chr,
            perc_genes=perc_genes,
            fixed_normal_cells=fixed_normal_cells,
            distance=distance,
            additional_gene_sets=additional_gene_sets,
            scevan_signatures=scevan_signatures,
            do_pathway=do_pathway,
            n_jobs=n_jobs,
            random_state=random_state,
            output_dir=output_dir,
        )

        # Write obs columns
        cdf = res.class_df.reindex(target.obs_names)
        target.obs[f"{key_added}_class"] = pd.Categorical(
            cdf["class"].astype(str), categories=["tumor", "normal", "filtered"]
        )
        target.obs[f"{key_added}_confident_normal"] = cdf["confidentNormal"].astype(bool).to_numpy()
        target.obs[f"{key_added}_normal_type"] = pd.Categorical(cdf["normalType"])
        target.obs[f"{key_added}_subclone"] = pd.Categorical(cdf["subclone"])

        # Write obsm (n_obs, n_cnv_genes) float32 with NaN for filtered cells
        n_cnv_genes = res.cna_mat.shape[0]
        X_obsm = np.full((target.n_obs, n_cnv_genes), np.nan, dtype=np.float32)
        obs_pos = {str(c): i for i, c in enumerate(target.obs_names.tolist())}
        kept_obs_idx = np.array([obs_pos[str(c)] for c in res.cell_names.tolist()], dtype=np.int64)
        X_obsm[kept_obs_idx, :] = res.cna_mat.T.astype(np.float32)
        target.obsm[f"X_{key_added}"] = X_obsm

        sub_r = res.subclone_result
        target.uns[key_added] = {
            "params": res.params,
            "organism": organism,
            "genes_annot": res.genes_annot.copy(),
            "clonal_cn": res.clonal_cn,
            "onlytumor_prof": res.onlytumor_prof,
            "found_subclones": bool(sub_r.found_subclones) if sub_r is not None else False,
            "n_subclones": int(sub_r.n_subclones) if sub_r is not None else 0,
            "subclone_modularity": float(sub_r.modularity) if sub_r is not None else 0.0,
            "subclone_cn": sub_r.subclone_cn if sub_r is not None else {},
            "diff_subclones": sub_r.diff_subclones if sub_r is not None else {},
            "oncoheat": sub_r.oncoheat if sub_r is not None else None,
            "de_genes": sub_r.de_genes if sub_r is not None else {},
            "pathways": sub_r.pathways if sub_r is not None else {},
            "runtime_sec": float(res.runtime_sec),
            "timings": dict(res.timings),
        }
    else:
        if batch_key not in target.obs.columns:
            raise KeyError(f"batch_key='{batch_key}' not found in adata.obs.columns.")

        batch_series = target.obs[batch_key].astype(str)
        batches = list(pd.unique(batch_series))
        norm_set = set(resolved_norm) if resolved_norm is not None else None

        batch_results: dict[str, PipelineResult] = {}
        clonal_by_batch: dict[str, pd.DataFrame] = {}

        class_arr = np.full(target.n_obs, "filtered", dtype=object)
        conf_arr = np.zeros(target.n_obs, dtype=bool)
        ntype_arr = np.full(target.n_obs, pd.NA, dtype=object)
        sub_arr = np.full(target.n_obs, pd.NA, dtype=object)
        obs_pos = {str(c): i for i, c in enumerate(target.obs_names.tolist())}

        total_runtime = 0.0
        annot_frames: list[pd.DataFrame] = []

        for b in batches:
            b_mask = (batch_series == b).to_numpy()
            sub_ad = target[b_mask]
            X_gc = _extract_matrix_gc(sub_ad, layer=layer)
            b_norm = (
                [c for c in sub_ad.obs_names.astype(str).tolist() if c in norm_set]
                if norm_set is not None
                else None
            )
            res = pipeline_cna(
                X_gc,
                gene_names=sub_ad.var_names.astype(str).to_numpy(),
                cell_names=sub_ad.obs_names.astype(str).to_numpy(),
                sample=str(b),
                norm_cells=b_norm,
                subclones=subclones,
                clonal_cn=clonal_cn,
                beta_vega=beta_vega,
                organism=organism,
                custom_gene_pos=custom_gene_pos,
                ngenes_chr=ngenes_chr,
                perc_genes=perc_genes,
                fixed_normal_cells=fixed_normal_cells,
                distance=distance,
                additional_gene_sets=additional_gene_sets,
                scevan_signatures=scevan_signatures,
                do_pathway=do_pathway,
                n_jobs=n_jobs,
                random_state=random_state,
                output_dir=output_dir,
            )
            batch_results[b] = res
            total_runtime += res.runtime_sec
            annot_frames.append(res.genes_annot)
            clonal_by_batch[b] = (
                res.clonal_cn
                if res.clonal_cn is not None
                else pd.DataFrame(columns=["Chr", "Pos", "End", "CN", "segm.mean"])
            )

            for c_name, row in res.class_df.iterrows():
                idx = obs_pos[str(c_name)]
                class_arr[idx] = str(row["class"])
                conf_arr[idx] = bool(row["confidentNormal"])
                ntype_arr[idx] = row["normalType"]
                if pd.notna(row["subclone"]):
                    sub_arr[idx] = f"{b}_{row['subclone']}"

        target.obs[f"{key_added}_class"] = pd.Categorical(
            class_arr, categories=["tumor", "normal", "filtered"]
        )
        target.obs[f"{key_added}_confident_normal"] = conf_arr
        target.obs[f"{key_added}_normal_type"] = pd.Categorical(ntype_arr)
        target.obs[f"{key_added}_subclone"] = pd.Categorical(sub_arr)

        # Build aligned union genes_annot and obsm matrix across batches
        union_annot = (
            pd.concat(annot_frames, ignore_index=True)
            .drop_duplicates(subset=["gene_name"], keep="first")
            .sort_values(["seqnames", "end"], kind="mergesort")
            .reset_index(drop=True)
        )
        gene_to_col = {g: i for i, g in enumerate(union_annot["gene_name"].astype(str).tolist())}
        X_obsm = np.full((target.n_obs, len(union_annot)), np.nan, dtype=np.float32)
        for res in batch_results.values():
            col_idx = np.array(
                [gene_to_col[g] for g in res.genes_annot["gene_name"].astype(str).tolist()],
                dtype=np.int64,
            )
            row_idx = np.array([obs_pos[str(c)] for c in res.cell_names.tolist()], dtype=np.int64)
            X_obsm[np.ix_(row_idx, col_idx)] = res.cna_mat.T.astype(np.float32)
        target.obsm[f"X_{key_added}"] = X_obsm

        diff_clones: dict[str, pd.DataFrame] = {}
        cohort_oncoheat: pd.DataFrame | None = None
        if clonal_cn and len(batches) >= 2:
            diff_clones, cohort_oncoheat = compare_clonal_profiles(
                sample_names=batches,
                clonal_cn_by_sample=clonal_by_batch,
                union_genes=target.var_names.astype(str).tolist(),
                analysis_name=key_added,
                organism=organism,
                custom_gene_pos=custom_gene_pos,
            )

        target.uns[key_added] = {
            "batch_key": batch_key,
            "batches": batches,
            "organism": organism,
            "genes_annot": union_annot,
            "clonal_cn": clonal_by_batch,
            "diff_clones": diff_clones,
            "oncoheat": cohort_oncoheat,
            "subclone_cn": {
                b: (r.subclone_result.subclone_cn if r.subclone_result is not None else {})
                for b, r in batch_results.items()
            },
            "runtime_sec": float(total_runtime),
        }

    return target if copy else None
