"""scevanpy: A pure-Python implementation of SCEVAN with the same algorithm and workflow, compatible with Scanpy."""

from __future__ import annotations

from scevanpy import datasets, pl, tl
from scevanpy.classify import classify_tumor_cells
from scevanpy.multisample import multi_sample_comparison
from scevanpy.pipeline import pipeline_cna
from scevanpy.preprocess import annotate_genes, get_confident_normal_cells

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "tl",
    "pl",
    "datasets",
    "pipeline_cna",
    "multi_sample_comparison",
    "annotate_genes",
    "get_confident_normal_cells",
    "classify_tumor_cells",
]
