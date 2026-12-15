"""Stage 6 integration tests: Scanpy tl.scevan, pl.*, multisample, mouse mode, and CLI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import scevanpy as sv
from scevanpy.cli import main as cli_main


class TestScanpyAPIPlotsAndCLI(unittest.TestCase):
    def test_tl_scevan_full_default_workflow_on_mgh106_and_plots(self) -> None:
        adata = sv.datasets.mgh106()
        # Run full default workflow (subclones=True, clonal_cn=True, do_pathway=True!)
        sv.tl.scevan(adata, n_jobs=8, random_state=1)

        self.assertIn("scevan_class", adata.obs.columns)
        self.assertIn("scevan_confident_normal", adata.obs.columns)
        self.assertIn("scevan_normal_type", adata.obs.columns)
        self.assertIn("scevan_subclone", adata.obs.columns)
        self.assertIn("X_scevan", adata.obsm)
        self.assertEqual(adata.obsm["X_scevan"].dtype, np.float32)

        uns = adata.uns["scevan"]
        self.assertTrue(uns["found_subclones"])
        self.assertGreaterEqual(uns["n_subclones"], 2)
        # Verify segm.mean column is retained on both clonal and subclone CN tables
        self.assertEqual(list(uns["clonal_cn"].columns), ["Chr", "Pos", "End", "CN", "segm.mean"])
        for sid, sdf in uns["subclone_cn"].items():
            self.assertEqual(list(sdf.columns), ["Chr", "Pos", "End", "CN", "segm.mean"])
        # Default do_pathway=True and genes_de must both be populated
        self.assertGreater(len(uns["de_genes"]), 0)
        self.assertGreater(len(uns["pathways"]), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fig1 = sv.pl.cna_heatmap(adata, save=tmp / "heat.png")
            fig2 = sv.pl.oncoheat(adata, save=tmp / "onco.png")
            fig3 = sv.pl.segmentation(adata, which="clonal", save=tmp / "seg.png")
            fig4 = sv.pl.consensus(adata, save=tmp / "cons.png")
            fig5 = sv.pl.de_volcano(adata, save=tmp / "de.png")
            fig6 = sv.pl.pathway_bar(adata, subclone=1, save=tmp / "pw.png")
            for f in ("heat.png", "onco.png", "seg.png", "cons.png", "de.png", "pw.png"):
                self.assertTrue((tmp / f).exists() and (tmp / f).stat().st_size > 1000)
            if uns["n_subclones"] >= 3:
                fig7 = sv.pl.clone_tree(adata, n_grid=20000, save=tmp / "tree.png")
                self.assertTrue((tmp / "tree.png").exists())
                plt.close(fig7)
            for fg in (fig1, fig2, fig3, fig4, fig5, fig6):
                plt.close(fg)

    def test_negative_input_rejected_and_fixed_normal_and_mouse(self) -> None:
        sim = sv.datasets.simulate_cna_dataset(
            n_normal=20, n_subclone1=25, n_subclone2=25, genes_per_chr=25, seed=7
        )
        # Reject negative counts
        bad = sim.copy()
        bad.X = bad.X.toarray() - 1.0
        with self.assertRaises(ValueError):
            sv.tl.scevan(bad, subclones=False, n_jobs=2)

        # Known normal cells passed via obs column + fixed_normal_cells=True
        sim.obs["is_ref"] = sim.obs["true_class"] == "normal"
        sv.tl.scevan(
            sim,
            norm_cells="is_ref",
            fixed_normal_cells=True,
            subclones=False,
            clonal_cn=True,
            n_jobs=4,
            random_state=1,
        )
        self.assertEqual(int((sim.obs["scevan_class"] == "normal").sum()), 20)
        self.assertEqual(int((sim.obs["scevan_class"] == "tumor").sum()), 50)

        # Mouse organism test
        sim_m = sv.datasets.simulate_cna_dataset(
            n_normal=20, n_subclone1=25, n_subclone2=25, genes_per_chr=25, organism="mouse", seed=12
        )
        sv.tl.scevan(sim_m, organism="mouse", subclones=False, clonal_cn=True, n_jobs=4, random_state=1)
        self.assertEqual(int(sim_m.uns["scevan"]["clonal_cn"]["Chr"].max()), 19)

    def test_batch_key_multisample_and_cli(self) -> None:
        s1 = sv.datasets.simulate_cna_dataset(
            n_normal=20, n_subclone1=20, n_subclone2=20, genes_per_chr=20, seed=1
        )
        s2 = sv.datasets.simulate_cna_dataset(
            n_normal=20, n_subclone1=20, n_subclone2=20, genes_per_chr=20, seed=2
        )
        s1.obs_names = [f"S1_{c}" for c in s1.obs_names]
        s2.obs_names = [f"S2_{c}" for c in s2.obs_names]
        s1.obs["sample"] = "S1"
        s2.obs["sample"] = "S2"
        comb = ad.concat([s1, s2], join="inner")

        sv.tl.scevan(
            comb,
            batch_key="sample",
            subclones=False,
            clonal_cn=True,
            n_jobs=4,
            random_state=1,
        )
        self.assertIn("S1", comb.uns["scevan"]["clonal_cn"])
        self.assertIn("S2", comb.uns["scevan"]["clonal_cn"])
        self.assertIsNotNone(comb.uns["scevan"]["oncoheat"])
        self.assertEqual(list(comb.uns["scevan"]["oncoheat"].index), ["S1", "S2"])

        # CLI test on .h5ad
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_h5 = tmp / "sim.h5ad"
            out_dir = tmp / "out"
            out_h5 = tmp / "out.h5ad"
            s1.write_h5ad(in_h5)
            rc = cli_main([
                "run",
                str(in_h5),
                "-o",
                str(out_dir),
                "--no-subclones",
                "--n-jobs",
                "4",
                "--save-h5ad",
                str(out_h5),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "scevan_class.tsv").exists())
            self.assertTrue((out_dir / "scevan_Clonal_CN.seg").exists())
            self.assertTrue(out_h5.exists())


if __name__ == "__main__":
    unittest.main()
