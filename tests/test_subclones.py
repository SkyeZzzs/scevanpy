"""Stage 5 unit tests: SNN-Louvain subclones, OncoHeat, Welch DE, and Numba GSEA."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from scevanpy import datasets
from scevanpy.classify import classify_tumor_cells
from scevanpy.preprocess import preprocess_mtx
from scevanpy.subclones import (
    annote_band_oncoheat,
    build_snn_graph_number,
    diff_subclones,
    get_possible_spec_alt_from_seg,
    pathway_analysis,
    segm_tumor_matrix,
    subclone_analysis_pipeline,
    test_specific_alteration,
)


class TestSubclones(unittest.TestCase):
    def test_snn_graph_weights_exact(self) -> None:
        # 4 cells in two tight pairs -> exact shared neighbor counts with k=2
        X = np.array(
            [
                [0.0, 0.1, 10.0, 10.1],
                [0.0, 0.0, 10.0, 10.0],
                [1.0, 1.1, -5.0, -5.1],
            ],
            dtype=np.float64,
        )
        g = build_snn_graph_number(X, k=2, d=2, n_jobs=2, random_state=1)
        self.assertFalse(g.is_directed())
        self.assertEqual(g.vcount(), 4)
        # No self-loops
        self.assertTrue(all(e.source != e.target for e in g.es))
        # Tight pair (0,1) and (2,3) should have positive shared-neighbor weight >= 2
        w_01 = g.es[g.get_eid(0, 1)]["weight"]
        w_23 = g.es[g.get_eid(2, 3)]["weight"]
        self.assertGreaterEqual(w_01, 2.0)
        self.assertGreaterEqual(w_23, 2.0)

    def test_variant_merge_and_diff_subclones_10plus(self) -> None:
        # Verify n_subclones >= 10 integer parsing and merging works cleanly
        seg_a = pd.DataFrame(
            {
                "Chr": [1, 1, 7],
                "Pos": [1_000_000, 6_000_000, 10_000_000],
                "End": [5_000_000, 12_000_000, 50_000_000],
                "CN": [3, 4, 3],
            }
        )
        merged = get_possible_spec_alt_from_seg(seg_a)
        # Adjacent chr1 intervals < 10 Mb apart with |ΔAlt|=1 merge into one alt=2 interval
        self.assertEqual(len(merged), 2)
        self.assertEqual(int(merged.iloc[0]["Alteration"]), 2)
        self.assertEqual(int(merged.iloc[0]["End"]), 12_000_000)

        # Verify 11 pseudo-subclones parse without single-char substr truncation
        alters = {}
        for i in range(1, 12):
            rows = [{"Chr": 7, "Start": 10_000_000, "End": 50_000_000, "Alteration": 1}]
            if i == 11:
                rows.append({"Chr": 2, "Start": 1_000_000, "End": 20_000_000, "Alteration": -1})
            alters[f"s_subclone{i}"] = pd.DataFrame(rows)
        raw = diff_subclones(alters, "s", n_sub=11)
        spec = test_specific_alteration(raw, n_sub=11, sample_name="s")
        self.assertIn("s_subclone11", spec)
        self.assertEqual(len(spec["s_subclone11"]), 1)
        annot_dummy = pd.DataFrame(
            {
                "seqnames": [2, 7],
                "start": [1_000_000, 10_000_000],
                "end": [20_000_000, 50_000_000],
                "gene_id": ["G1", "G2"],
                "gene_name": ["G1", "G2"],
            }
        )
        onco = annote_band_oncoheat(annot_dummy, spec, n_sub=11, organism="mouse")
        self.assertEqual(onco.shape[0], 11)
        self.assertEqual(int(onco.loc["Subclone11", "2-1000000-20000000"]), -1)
        self.assertEqual(int(onco.loc["Subclone1", "2-1000000-20000000"]), 0)

    def test_subclone_pipeline_and_gsea_on_simulated(self) -> None:
        sim = datasets.simulate_cna_dataset(
            n_normal=25, n_subclone1=40, n_subclone2=40, genes_per_chr=25, seed=99
        )
        proc = preprocess_mtx(
            sim.X.T,
            gene_names=sim.var_names,
            cell_names=sim.obs_names,
            ngenes_chr=5,
            perc_genes=0.10,
            find_confident=True,
            organism="human",
            n_jobs=4,
        )
        cls = classify_tumor_cells(
            proc.count_mtx_norm,
            proc.count_mtx_annot,
            proc.cell_names,
            norm_cell_names=list(proc.norm_cell.keys()),
            n_jobs=4,
            random_state=1,
        )
        mtx_vega, vega_cells, v_res = segm_tumor_matrix(
            cls.cna_mat, proc.count_mtx_annot, proc.cell_names, cls.tum_cells, n_jobs=4, random_state=1
        )
        self.assertGreater(len(v_res.segmentation), 0)
        sub_res = subclone_analysis_pipeline(
            count_mtx_norm=proc.count_mtx_norm,
            genes_annot=proc.count_mtx_annot,
            cna_mat=cls.cna_mat,
            cell_names=proc.cell_names,
            tum_cells=cls.tum_cells,
            mtx_vega=mtx_vega,
            mtx_vega_cells=vega_cells,
            sample_name="sim",
            organism="human",
            do_pathway=False,
            n_jobs=4,
            random_state=1,
        )
        self.assertTrue(sub_res.found_subclones)
        self.assertGreaterEqual(sub_res.n_subclones, 2)
        self.assertIsNotNone(sub_res.oncoheat)
        # Verify segm.mean column is retained on every subclone CN table
        for sid, cn_df in sub_res.subclone_cn.items():
            self.assertEqual(list(cn_df.columns), ["Chr", "Pos", "End", "CN", "segm.mean"])

        # Verify exact PCA branch when n_cells > n_genes matches full SVD
        from scevanpy.subclones import _compute_pca_scores

        rng = np.random.default_rng(7)
        tall_mat = rng.normal(0.0, 1.0, size=(12, 40))  # 12 genes, 40 cells (n_cells > n_genes)
        pcs_exact = _compute_pca_scores(tall_mat, d=5)
        Y_c = tall_mat.T - tall_mat.T.mean(axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(Y_c, full_matrices=False)
        pcs_svd = U[:, :5] * S[:5]
        # Pairwise Euclidean distances must match exact SVD to machine precision
        from scipy.spatial.distance import pdist

        np.testing.assert_allclose(pdist(pcs_exact), pdist(pcs_svd), atol=1e-12)

        # Test Numba GSEA fast run (200 perms) on MGH106 genes
        mgh = datasets.mgh106()
        p_mgh = preprocess_mtx(
            mgh.X.T, mgh.var_names, mgh.obs_names, find_confident=False, n_jobs=4
        )
        fake_clusters = {
            c: (1 if i < 50 else 2) for i, c in enumerate(p_mgh.cell_names[:100])
        }
        pw = pathway_analysis(
            p_mgh.count_mtx_norm,
            p_mgh.count_mtx_annot["gene_name"].to_numpy(),
            p_mgh.cell_names,
            fake_clusters,
            organism="human",
            n_perm=200,
            n_jobs=4,
            random_state=1,
        )
        self.assertIn(1, pw)
        self.assertGreater(len(pw[1]), 100)
        self.assertTrue(np.all((pw[1]["pval"] > 0) & (pw[1]["pval"] <= 1.0)))


if __name__ == "__main__":
    unittest.main()
