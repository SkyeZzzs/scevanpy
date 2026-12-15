"""Module 8: Multi-sample / multi-patient clonal CN comparison (`multiSampleComparisonClonalCN`)."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from scevanpy.pipeline import PipelineResult, pipeline_cna
from scevanpy.preprocess import annotate_genes
from scevanpy.subclones import (
    annote_band_oncoheat,
    diff_subclones,
    get_possible_spec_alt_from_seg,
    test_specific_alteration,
)


@dataclass
class MultiSampleResult:
    """Output of `multi_sample_comparison`."""

    sample_results: dict[str, PipelineResult]
    clonal_cn_by_sample: dict[str, pd.DataFrame]
    diff_clones: dict[str, pd.DataFrame]
    oncoheat: pd.DataFrame
    runtime_sec: float


def compare_clonal_profiles(
    sample_names: Sequence[str],
    clonal_cn_by_sample: Mapping[str, pd.DataFrame],
    union_genes: Sequence[str],
    analysis_name: str = "all",
    organism: str = "human",
    custom_gene_pos: pd.DataFrame | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Compare clonal `.seg` profiles across samples as pseudo-subclones.

    Mirrors `multiSampleComparisonClonalCN.R:87-121` while fixing upstream's
    missing `organism` argument in `annotateGenes` and supporting `>= 10` samples.
    """
    names = [str(s) for s in sample_names]
    n_samp = len(names)
    if n_samp < 2:
        empty_oh = pd.DataFrame(index=names)
        return {}, empty_oh

    sample_alter = {
        f"{analysis_name}_subclone{i}": get_possible_spec_alt_from_seg(clonal_cn_by_sample[s])
        for i, s in enumerate(names, start=1)
    }

    diff_raw = diff_subclones(sample_alter, sample_name=analysis_name, n_sub=n_samp)
    diff_list = test_specific_alteration(diff_raw, n_sub=n_samp, sample_name=analysis_name)

    sorted_genes = sorted(set(str(g) for g in union_genes))
    dummy_mtx = np.zeros((len(sorted_genes), 1), dtype=np.float64)
    _, annot_union = annotate_genes(
        dummy_mtx,
        gene_names=sorted_genes,
        organism=organism,
        custom_gene_pos=custom_gene_pos,
    )
    # Sort union annotation by genomic coordinates for band lookup
    sort_idx = np.lexsort(
        (annot_union["end"].to_numpy(dtype=np.int64), annot_union["seqnames"].to_numpy(dtype=np.int64))
    )
    annot_union = annot_union.iloc[sort_idx].reset_index(drop=True)

    oncoheat = annote_band_oncoheat(annot_union, diff_list, n_sub=n_samp, organism=organism)
    oncoheat.index = pd.Index(names, name="sample")

    # Rename keys cleanly: subclone{i} -> sample_name[i-1], clone -> shared
    renamed_diff: dict[str, pd.DataFrame] = {}
    for k, df in diff_list.items():
        m = re.search(r"_subclone(\d+)$", k)
        if m:
            idx = int(m.group(1))
            if 1 <= idx <= n_samp:
                new_key = re.sub(r"_subclone\d+$", f"_{names[idx - 1]}", k)
            else:
                new_key = k
        elif k.endswith("_clone"):
            new_key = re.sub(r"_clone$", "_shared", k)
        elif "shareSubclone" in k:
            df = df.copy()
            if "sh_sub" in df.columns:
                def _map_sh(val: str) -> str:
                    parts = []
                    for tok in str(val).split("-"):
                        if tok.isdigit() and 1 <= int(tok) <= n_samp:
                            parts.append(names[int(tok) - 1])
                        else:
                            parts.append(tok)
                    return "-".join(parts)

                df["sh_sub"] = df["sh_sub"].map(_map_sh)
            new_key = k.replace("shareSubclone", "shareSamples")
        else:
            new_key = k
        renamed_diff[new_key] = df

    return renamed_diff, oncoheat


def multi_sample_comparison(
    list_count_mtx: Mapping[
        str,
        pd.DataFrame | tuple[np.ndarray | sparse.spmatrix, Sequence[str], Sequence[str]],
    ],
    list_norm_cells: Mapping[str, Sequence[str]] | None = None,
    analysis_name: str = "all",
    organism: str = "human",
    custom_gene_pos: pd.DataFrame | None = None,
    beta_vega: float = 0.5,
    ngenes_chr: int = 5,
    perc_genes: float = 10.0,
    fixed_normal_cells: bool = False,
    n_jobs: int | None = 16,
    random_state: int | None = 1,
    output_dir: str | os.PathLike[str] | None = None,
) -> MultiSampleResult:
    """Compare clonal copy-number profiles across multiple samples or patients.

    Parameters
    ----------
    list_count_mtx
        Mapping `{sample_name: DataFrame (genes × cells)}` or
        `{sample_name: (matrix, gene_names, cell_names)}`.
    list_norm_cells
        Optional mapping `{sample_name: [normal_cell_names]}`.
    """
    t0 = time.perf_counter()
    sample_results: dict[str, PipelineResult] = {}
    clonal_by_sample: dict[str, pd.DataFrame] = {}
    union_genes: set[str] = set()

    for s_name, entry in list_count_mtx.items():
        if isinstance(entry, pd.DataFrame):
            mtx = entry
            g_names = None
            c_names = None
            union_genes.update(entry.index.astype(str).tolist())
        else:
            mtx, g_names, c_names = entry
            union_genes.update(str(g) for g in g_names)

        norm_c = None if list_norm_cells is None else list_norm_cells.get(s_name)
        res = pipeline_cna(
            mtx,
            gene_names=g_names,
            cell_names=c_names,
            sample=str(s_name),
            norm_cells=norm_c,
            subclones=False,
            clonal_cn=True,
            beta_vega=beta_vega,
            organism=organism,
            custom_gene_pos=custom_gene_pos,
            ngenes_chr=ngenes_chr,
            perc_genes=perc_genes,
            fixed_normal_cells=fixed_normal_cells,
            n_jobs=n_jobs,
            random_state=random_state,
            output_dir=output_dir,
        )
        sample_results[str(s_name)] = res
        clonal_by_sample[str(s_name)] = (
            res.clonal_cn
            if res.clonal_cn is not None
            else pd.DataFrame(columns=["Chr", "Pos", "End", "CN", "segm.mean"])
        )

    diff_clones, oncoheat = compare_clonal_profiles(
        sample_names=list(sample_results.keys()),
        clonal_cn_by_sample=clonal_by_sample,
        union_genes=list(union_genes),
        analysis_name=analysis_name,
        organism=organism,
        custom_gene_pos=custom_gene_pos,
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        oncoheat.to_csv(out_path / f"{analysis_name}_multiSample_oncoheat.tsv", sep="\t")

    return MultiSampleResult(
        sample_results=sample_results,
        clonal_cn_by_sample=clonal_by_sample,
        diff_clones=diff_clones,
        oncoheat=oncoheat,
        runtime_sec=time.perf_counter() - t0,
    )
