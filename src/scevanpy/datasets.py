"""Bundled example datasets and synthetic CNA generators for scevanpy."""

from __future__ import annotations

from importlib import resources

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from scevanpy.data_loader import load_ensdb, load_geneset


def mgh106() -> ad.AnnData:
    """Load the bundled glioblastoma MGH106 scRNA-seq dataset (GSE131928).

    Returns an `AnnData` object of shape `(200, 23686)` (cells × genes) with
    sparse CSR expression matrix, identical to the official SCEVAN tutorial
    dataset `MGH106_data.RData`.
    """
    npz_ref = resources.files("scevanpy._data").joinpath("mgh106.npz")
    with npz_ref.open("rb") as fh:
        payload = np.load(fh, allow_pickle=False)
        data = payload["data"]
        indices = payload["indices"]
        indptr = payload["indptr"]
        shape = tuple(int(x) for x in payload["shape"])
        obs_names = payload["obs_names"].astype(str)
        var_names = payload["var_names"].astype(str)

    X = csr_matrix((data, indices, indptr), shape=shape)
    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame(index=pd.Index(obs_names, name="cell")),
        var=pd.DataFrame(index=pd.Index(var_names, name="gene")),
    )
    adata.uns["dataset_info"] = {
        "name": "MGH106",
        "accession": "GSE131928",
        "disease": "Glioblastoma",
        "organism": "human",
        "source": "Neftel et al. (Cell 2019) / De Falco et al. (Nat Commun 2023)",
    }
    return adata


def simulate_cna_dataset(
    n_normal: int = 30,
    n_subclone1: int = 40,
    n_subclone2: int = 40,
    genes_per_chr: int = 30,
    organism: str = "human",
    seed: int = 42,
) -> ad.AnnData:
    """Generate a compact synthetic scRNA-seq AnnData with ground-truth CNAs.

    Useful for rapid deterministic unit testing of preprocessing, yaGST normal
    cell discovery, vegaMC segmentation, EM CN calling, and subclone inference.
    """
    rng = np.random.default_rng(seed)
    edb = load_ensdb(organism=organism)
    edb = edb.drop_duplicates(subset=["gene_name"], keep="first")
    edb = edb[~edb["gene_name"].str.startswith("HLA-")]

    # Include known normal signature genes so yaGST identifies normal cells
    gs_dict = load_geneset(organism=organism)
    sig_genes: list[str] = []
    for k in ("immune", "Tcell", "stromal"):
        if k in gs_dict:
            sig_genes.extend(gs_dict[k][:50])
    sig_set = set(sig_genes)

    selected_frames = []
    tot_chr = 22 if organism.lower() == "human" else 19
    for ch in range(1, tot_chr + 1):
        sub = edb[edb["seqnames"] == ch].sort_values("end", kind="mergesort")
        sig_rows = sub[sub["gene_name"].isin(sig_set)]
        other_rows = sub[~sub["gene_name"].isin(sig_set)]
        need_other = max(0, genes_per_chr - len(sig_rows))
        chosen = pd.concat([sig_rows, other_rows.iloc[:need_other]], ignore_index=True)
        selected_frames.append(chosen)

    genes_df = pd.concat(selected_frames, ignore_index=True).drop_duplicates(
        subset=["gene_name"], keep="first"
    )
    genes_df = genes_df.sort_values(["seqnames", "end"], kind="mergesort").reset_index(drop=True)
    gene_names = genes_df["gene_name"].astype(str).to_numpy()
    chrs = genes_df["seqnames"].to_numpy()
    n_genes = len(gene_names)
    n_cells = n_normal + n_subclone1 + n_subclone2

    # Base Poisson UMI counts
    base_rate = rng.uniform(3.0, 8.0, size=(n_genes, 1))
    rates = np.repeat(base_rate, n_cells, axis=1)

    # Boost normal TME signature genes in normal cells
    is_sig = np.isin(gene_names, list(sig_set))
    rates[is_sig, :n_normal] *= 6.0

    # Shared clonal CNAs across both tumor subclones (stronger than subclone-only events)
    rates[chrs == 7, n_normal:] *= 2.8
    rates[chrs == 8, n_normal:] *= 2.5
    rates[chrs == 10, n_normal:] *= 0.25
    rates[chrs == 12, n_normal:] *= 2.5

    # Subclone-specific CNAs: subclone 1 has chr 1 gain, subclone 2 has chr 3 loss
    s1_start, s1_end = n_normal, n_normal + n_subclone1
    s2_start, s2_end = s1_end, n_cells
    rates[chrs == 1, s1_start:s1_end] *= 2.4
    rates[chrs == 3, s2_start:s2_end] *= 0.30

    counts_gc = rng.poisson(rates).astype(np.float32)

    cell_names = (
        [f"norm_{i}" for i in range(n_normal)]
        + [f"sub1_{i}" for i in range(n_subclone1)]
        + [f"sub2_{i}" for i in range(n_subclone2)]
    )
    true_class = (
        ["normal"] * n_normal + ["tumor"] * (n_subclone1 + n_subclone2)
    )
    true_subclone = (
        ["normal"] * n_normal + ["sub1"] * n_subclone1 + ["sub2"] * n_subclone2
    )

    adata = ad.AnnData(
        X=csr_matrix(counts_gc.T),
        obs=pd.DataFrame(
            {"true_class": true_class, "true_subclone": true_subclone},
            index=pd.Index(cell_names, name="cell"),
        ),
        var=pd.DataFrame(index=pd.Index(gene_names, name="gene")),
    )
    return adata
