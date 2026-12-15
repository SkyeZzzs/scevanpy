"""Offline static reference data loader (100% bundled from SCEVAN sysdata.rda).

Reads compressed TSV, JSON, and TXT reference files bundled under
`scevanpy._data` via `importlib.resources` with in-memory caching and zero
external network requests.
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from importlib import resources
from typing import Dict, List

import pandas as pd


def _data_file(filename: str):
    return resources.files("scevanpy._data").joinpath(filename)


def _normalize_organism(organism: str) -> str:
    org = str(organism).strip().lower()
    if org in ("human", "hsapiens", "hg38", "grch38"):
        return "human"
    if org in ("mouse", "mmusculus", "mm10", "grcm39"):
        return "mouse"
    raise ValueError(f"Unsupported organism '{organism}'. Expected 'human' or 'mouse'.")


@lru_cache(maxsize=2)
def _load_ensdb_cached(org: str) -> pd.DataFrame:
    fname = "ensdb_hsapiens_v86.tsv.gz" if org == "human" else "ensdb_mmusculus_v79.tsv.gz"
    with _data_file(fname).open("rb") as raw:
        with gzip.open(raw, "rt", encoding="utf-8") as fh:
            df = pd.read_csv(
                fh,
                sep="\t",
                dtype={
                    "seqnames": "int32",
                    "start": "int64",
                    "end": "int64",
                    "gene_id": "string",
                    "gene_name": "string",
                },
                keep_default_na=False,
            )
    return df


def load_ensdb(organism: str = "human") -> pd.DataFrame:
    """Return Ensembl autosomal gene coordinate table (preserving R sysdata order)."""
    org = _normalize_organism(organism)
    return _load_ensdb_cached(org).copy()


@lru_cache(maxsize=1)
def _load_biomart_cached() -> pd.DataFrame:
    with _data_file("biomart_gene_info.tsv.gz").open("rb") as raw:
        with gzip.open(raw, "rt", encoding="utf-8") as fh:
            df = pd.read_csv(
                fh,
                sep="\t",
                dtype={"geneSymbol": "string", "band": "string"},
                keep_default_na=False,
            )
    return df


def load_biomart_gene_info() -> pd.DataFrame:
    """Return human gene-to-cytoband table (`geneSymbol`, `band`)."""
    return _load_biomart_cached().copy()


@lru_cache(maxsize=2)
def _load_geneset_cached(org: str) -> Dict[str, List[str]]:
    fname = "geneset_human.json.gz" if org == "human" else "geneset_mouse.json.gz"
    with _data_file(fname).open("rb") as raw:
        with gzip.open(raw, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    return {str(k): [str(g) for g in v] for k, v in data.items()}


def load_geneset(organism: str = "human") -> Dict[str, List[str]]:
    """Return tumor microenvironment normal-cell signature gene sets."""
    org = _normalize_organism(organism)
    return {k: list(v) for k, v in _load_geneset_cached(org).items()}


@lru_cache(maxsize=2)
def _load_cellcycle_cached(org: str) -> tuple[str, ...]:
    fname = "reactome_cellcycle_human.txt.gz" if org == "human" else "reactome_cellcycle_mouse.txt.gz"
    with _data_file(fname).open("rb") as raw:
        with gzip.open(raw, "rt", encoding="utf-8") as fh:
            genes = tuple(line.strip() for line in fh if line.strip())
    return genes


def load_cellcycle_genes(organism: str = "human") -> List[str]:
    """Return Reactome cell-cycle gene symbols removed during preprocessing."""
    org = _normalize_organism(organism)
    return list(_load_cellcycle_cached(org))


@lru_cache(maxsize=2)
def _load_pathways_cached(org: str) -> Dict[str, List[str]]:
    fname = "pathways_human.json.gz" if org == "human" else "pathways_mouse.json.gz"
    with _data_file(fname).open("rb") as raw:
        with gzip.open(raw, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    return {str(k): [str(g) for g in v] for k, v in data.items()}


def load_pathways(organism: str = "human") -> Dict[str, List[str]]:
    """Return Reactome pathway gene sets used for subclone GSEA enrichment."""
    org = _normalize_organism(organism)
    return {k: list(v) for k, v in _load_pathways_cached(org).items()}


@lru_cache(maxsize=2)
def _load_chr_sizes_cached(org: str) -> pd.DataFrame:
    fname = "size_grch38.tsv" if org == "human" else "size_grcm39.tsv"
    with _data_file(fname).open("r", encoding="utf-8") as fh:
        df = pd.read_csv(fh, sep="\t", dtype={"Chr": "int32", "Size": "int64"})
    return df


def load_chr_sizes(organism: str = "human") -> pd.DataFrame:
    """Return chromosome lengths (`Chr`, `Size`) for GRCh38 or GRCm39."""
    org = _normalize_organism(organism)
    return _load_chr_sizes_cached(org).copy()


def total_autosomes(organism: str = "human") -> int:
    """Return number of autosomes (22 for human, 19 for mouse)."""
    return 22 if _normalize_organism(organism) == "human" else 19
