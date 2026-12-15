"""Stage 1 unit tests: static reference tables, datasets, and thread control."""

from __future__ import annotations

import os
import unittest

import numba
import numpy as np

from scevanpy import datasets
from scevanpy._threads import resolve_n_jobs, scevan_threads
from scevanpy.data_loader import (
    load_biomart_gene_info,
    load_cellcycle_genes,
    load_chr_sizes,
    load_ensdb,
    load_geneset,
    load_pathways,
    total_autosomes,
)


class TestDataLoaderAndThreads(unittest.TestCase):
    def test_ensdb_tables(self) -> None:
        hs = load_ensdb("human")
        self.assertEqual(len(hs), 55691)
        self.assertEqual(list(hs.columns), ["seqnames", "start", "end", "gene_id", "gene_name"])
        self.assertEqual(int(hs["seqnames"].min()), 1)
        self.assertEqual(int(hs["seqnames"].max()), 22)

        mm = load_ensdb("mouse")
        self.assertEqual(len(mm), 39116)
        self.assertEqual(int(mm["seqnames"].min()), 1)
        self.assertEqual(int(mm["seqnames"].max()), 19)
        self.assertEqual(total_autosomes("human"), 22)
        self.assertEqual(total_autosomes("mouse"), 19)

    def test_biomart_genesets_pathways_sizes(self) -> None:
        bm = load_biomart_gene_info()
        self.assertEqual(len(bm), 30945)
        self.assertEqual(list(bm.columns), ["geneSymbol", "band"])

        gs_h = load_geneset("human")
        gs_m = load_geneset("mouse")
        self.assertEqual(len(gs_h), 12)
        self.assertEqual(len(gs_m), 12)

        cc_h = load_cellcycle_genes("human")
        cc_m = load_cellcycle_genes("mouse")
        self.assertEqual(len(cc_h), 693)
        self.assertEqual(len(cc_m), 580)

        pw_h = load_pathways("human")
        pw_m = load_pathways("mouse")
        self.assertEqual(len(pw_h), 1604)
        self.assertEqual(len(pw_m), 1248)

        sz_h = load_chr_sizes("human")
        sz_m = load_chr_sizes("mouse")
        self.assertEqual(len(sz_h), 22)
        self.assertEqual(len(sz_m), 19)

    def test_mgh106_dataset(self) -> None:
        adata = datasets.mgh106()
        self.assertEqual(adata.shape, (200, 23686))
        self.assertEqual(adata.X.nnz, 1085355)
        self.assertGreaterEqual(float(adata.X.min()), 0.0)
        self.assertGreater(float(adata.X.max()), 14.0)

    def test_simulate_cna_dataset(self) -> None:
        sim = datasets.simulate_cna_dataset(n_normal=15, n_subclone1=20, n_subclone2=20, genes_per_chr=15)
        self.assertEqual(sim.n_obs, 55)
        self.assertGreater(sim.n_vars, 200)
        self.assertTrue(np.all(sim.X.toarray() >= 0))

    def test_thread_context(self) -> None:
        orig = int(numba.get_num_threads())
        upper = max(1, min(int(numba.config.NUMBA_NUM_THREADS), os.cpu_count() or 1))
        expected = min(4, upper)
        self.assertEqual(resolve_n_jobs(1), 1)
        self.assertEqual(resolve_n_jobs(4), expected)
        with scevan_threads(4) as active:
            self.assertEqual(active, expected)
            self.assertEqual(int(numba.get_num_threads()), expected)
        self.assertEqual(int(numba.get_num_threads()), orig)


if __name__ == "__main__":
    unittest.main()
