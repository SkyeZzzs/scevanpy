"""Stage 2 unit tests: annotate_genes, preprocess_mtx, and BLAS yaGST engine."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from scevanpy import datasets
from scevanpy.preprocess import (
    _bh_fdr_columns,
    annotate_genes,
    get_confident_normal_cells,
    mww_gst_scores,
    preprocess_mtx,
)


class TestPreprocessAndYaGST(unittest.TestCase):
    def test_bh_fdr_exact(self) -> None:
        p = np.array([[0.001, 0.2], [0.04, 0.01], [0.03, 0.5], [0.2, 0.02]], dtype=np.float64)
        fdr = _bh_fdr_columns(p)
        # Verify col 0 manually: sorted [0.001, 0.03, 0.04, 0.2] -> [0.004, 0.06, 0.05333, 0.2] -> [0.004, 0.05333, 0.05333, 0.2]
        np.testing.assert_allclose(fdr[:, 0], [0.004, 0.05333333333333334, 0.05333333333333334, 0.2], atol=1e-12)
        np.testing.assert_allclose(fdr[:, 1], [0.26666666666666666, 0.04, 0.5, 0.04], atol=1e-12)

    def test_mww_gst_matches_scipy_mannwhitneyu(self) -> None:
        rng = np.random.default_rng(7)
        n_genes, n_cells = 150, 12
        X = rng.poisson(3.0, size=(n_genes, n_cells)).astype(np.float64)
        # Inject an all-zero constant gene to confirm NaN-row dropping matches R
        X[5, :] = 0.0
        genes = [f"G{i}" for i in range(n_genes)]
        cells = [f"C{j}" for j in range(n_cells)]
        gene_sets = {
            "setA": [f"G{i}" for i in range(0, 12)],
            "setB": [f"G{i}" for i in range(50, 70)],
            "tooSmall": ["G1", "G2", "G3"],
        }
        log_pu, pval, fdr, names = mww_gst_scores(X, genes, cells, gene_sets, min_len_geneset=5)
        self.assertEqual(names, ["setA", "setB"])
        self.assertEqual(log_pu.shape, (2, n_cells))

        # Cross-check against scipy.stats.mannwhitneyu (asymptotic + continuity)
        means = X.mean(axis=1)
        sds = X.std(axis=1, ddof=1)
        valid = sds > 0
        Z = (X[valid] - means[valid, None]) / sds[valid, None]
        vgenes = [g for g, ok in zip(genes, valid) if ok]
        for s_idx, s_name in enumerate(names):
            gs = set(gene_sets[s_name])
            in_mask = np.array([g in gs for g in vgenes])
            for c in range(n_cells):
                res = mannwhitneyu(
                    Z[in_mask, c],
                    Z[~in_mask, c],
                    alternative="two-sided",
                    method="asymptotic",
                    use_continuity=True,
                )
                n1 = int(in_mask.sum())
                n2 = int((~in_mask).sum())
                nes = res.statistic / (n1 * n2)
                expected_log_pu = np.log2(nes / (1.0 - nes))
                self.assertAlmostEqual(log_pu[s_idx, c], expected_log_pu, places=11)
                self.assertAlmostEqual(pval[s_idx, c], res.pvalue, places=11)

    def test_annotate_genes_symbol_and_ensembl(self) -> None:
        custom = pd.DataFrame(
            {
                "seqnames": [1, 1, 2, 2],
                "start": [100, 200, 300, 400],
                "end": [150, 250, 350, 450],
                "gene_id": ["ENSG1", "ENSG2", "ENSG3", "ENSG4"],
                "gene_name": ["DUP", "DUP", "G3", "G4"],
            }
        )
        X = np.arange(12, dtype=np.float64).reshape(4, 3)
        X_sym, annot_sym = annotate_genes(
            X[:3], gene_names=["G4", "DUP", "G3"], custom_gene_pos=custom
        )
        # First occurrence of DUP (ENSG1) kept, ordered to input order ["G4", "DUP", "G3"]
        self.assertEqual(annot_sym["gene_id"].tolist(), ["ENSG4", "ENSG1", "ENSG3"])
        self.assertEqual(X_sym.shape, (3, 3))

        X_ens, annot_ens = annotate_genes(
            X, gene_names=["ENSG2", "ENSG1", "ENSG3", "ENSG4"], custom_gene_pos=custom
        )
        # When matching by gene_id, input order places ENSG2 before ENSG1 -> ENSG2 kept!
        self.assertEqual(annot_ens["gene_id"].tolist(), ["ENSG2", "ENSG3", "ENSG4"])
        np.testing.assert_array_equal(X_ens[0], X[0])

    def test_preprocess_on_simulated_and_mgh106(self) -> None:
        sim = datasets.simulate_cna_dataset(
            n_normal=20, n_subclone1=25, n_subclone2=25, genes_per_chr=25, seed=11
        )
        res = preprocess_mtx(
            sim.X.T,
            gene_names=sim.var_names,
            cell_names=sim.obs_names,
            ngenes_chr=5,
            perc_genes=0.10,
            find_confident=True,
            organism="human",
            n_jobs=4,
        )
        self.assertEqual(res.count_mtx_norm.shape[1], 70)
        # All discovered confident normal cells should come from true normal cells
        self.assertGreaterEqual(len(res.norm_cell), 10)
        self.assertTrue(all(c.startswith("norm_") for c in res.norm_cell))

        # Smoke test on bundled MGH106
        mgh = datasets.mgh106()
        res_mgh = preprocess_mtx(
            mgh.X.T,
            gene_names=mgh.var_names,
            cell_names=mgh.obs_names,
            ngenes_chr=5,
            perc_genes=0.10,
            find_confident=True,
            organism="human",
            n_jobs=4,
        )
        self.assertGreater(res_mgh.count_mtx_norm.shape[0], 5000)
        self.assertGreater(res_mgh.count_mtx_norm.shape[1], 150)
        self.assertGreater(len(res_mgh.norm_cell), 0)


if __name__ == "__main__":
    unittest.main()
