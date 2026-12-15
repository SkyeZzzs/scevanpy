"""Stage 4 unit tests: tanh smoothing, synthetic baseline, ward.D classification, and EM CNcall."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from scevanpy import datasets
from scevanpy.classify import (
    classify_tumor_cells,
    compute_cna_mtx,
    non_lin_smooth,
    remove_synthetic_baseline,
    ward_d_linkage,
)
from scevanpy.cncall import get_cn_call
from scevanpy.preprocess import preprocess_mtx


class TestClassifyAndCNCall(unittest.TestCase):
    def test_non_lin_smooth_matches_reference_loop(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(0.0, 1.0, size=(80, 10))
        out = non_lin_smooth(X, niters=20, alpha=0.5, delta_t=0.2, n_jobs=2)

        # Direct pure-NumPy reference mirroring classifyTumor.R:201-214
        ref = np.empty_like(X)
        for c in range(X.shape[1]):
            y = np.concatenate(([0.0], X[:, c]))
            for _ in range(20):
                dp = np.concatenate(((y[1:] - y[:-1]) / 0.5, [0.0]))
                td = np.tanh(dp)
                dm = np.concatenate(([0.0], td[1:] - td[:-1]))
                y = y + 0.2 * dm
            ref[:, c] = y[1:]

        np.testing.assert_allclose(out, ref, atol=1e-14, rtol=1e-14)

    def test_compute_cna_mtx_and_synthetic_baseline(self) -> None:
        X = np.arange(20, dtype=np.float64).reshape(10, 2)
        cna = compute_cna_mtx(X, breaks_1based=np.array([1, 5, 10]), segm_alt=[True, False])
        # Seg 1: rows 0..3 -> mean of [0,2,4,6]=3.0 and [1,3,5,7]=4.0
        np.testing.assert_allclose(cna[:4, 0], 3.0)
        np.testing.assert_allclose(cna[:4, 1], 4.0)
        np.testing.assert_allclose(cna[4:, :], 0.0)

        rng = np.random.default_rng(5)
        Y = rng.normal(0.0, 0.5, size=(50, 25))
        rel = remove_synthetic_baseline(Y, n_jobs=2, random_state=3)
        self.assertEqual(rel.shape, Y.shape)
        self.assertTrue(np.all(np.isfinite(rel)))

    def test_classify_and_cn_call_on_simulated(self) -> None:
        sim = datasets.simulate_cna_dataset(
            n_normal=25, n_subclone1=35, n_subclone2=35, genes_per_chr=25, seed=99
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
        # Simulated tumor/normal should achieve near-100% accuracy
        true_class = sim.obs.loc[proc.cell_names, "true_class"].to_numpy()
        pred_class = np.array(["tumor" if cls.cell_class[c] == "malignant" else "normal" for c in proc.cell_names])
        acc = float(np.mean(true_class == pred_class))
        self.assertGreater(acc, 0.95)

        # Clonal CN calling on tumor cells should call chr 7 gain (>2) and chr 10 loss (<2)
        tum_idx = [i for i, c in enumerate(proc.cell_names) if cls.cell_class[c] == "malignant"]
        tum_mat = cls.cna_mat[:, tum_idx]
        from scevanpy.vegamc import run_vegamc

        v_clonal = run_vegamc(
            tum_mat,
            proc.count_mtx_annot["seqnames"].to_numpy(),
            proc.count_mtx_annot["end"].to_numpy(),
            beta=3.0,
            n_jobs=4,
            random_state=1,
        )
        cn_df = get_cn_call(
            tum_mat,
            proc.count_mtx_annot,
            v_clonal.breaks_1based,
            clonal=True,
            organism="human",
            segm_mean_vega=v_clonal.segmentation["Mean"].to_numpy(),
        )
        self.assertTrue((cn_df.loc[cn_df["Chr"] == 7, "CN"] >= 3).any())
        self.assertTrue((cn_df.loc[cn_df["Chr"] == 10, "CN"] <= 1).any())


if __name__ == "__main__":
    unittest.main()
