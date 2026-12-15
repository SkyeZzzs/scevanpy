"""Command-line interface for scevanpy (zero external CLI dependencies; stdlib argparse)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import anndata as ad
import pandas as pd

from scevanpy import __version__
from scevanpy.multisample import multi_sample_comparison
from scevanpy.tl import scevan


def _load_table_as_adata(path: Path) -> ad.AnnData:
    """Read `.h5ad` or delimited genes × cells count table into `AnnData`."""
    suffix = path.name.lower()
    if suffix.endswith(".h5ad"):
        return ad.read_h5ad(path)
    sep = "," if (suffix.endswith(".csv") or suffix.endswith(".csv.gz")) else "\t"
    df = pd.read_csv(path, sep=sep, index_col=0)
    return ad.AnnData(
        X=df.to_numpy(dtype=float).T,
        obs=pd.DataFrame(index=df.columns.astype(str)),
        var=pd.DataFrame(index=df.index.astype(str)),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scevanpy",
        description="A pure-Python implementation of SCEVAN with the same algorithm and workflow, compatible with Scanpy.",
    )
    parser.add_argument("--version", action="version", version=f"scevanpy {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Single-sample or batch_key run
    p_run = subparsers.add_parser("run", help="Run SCEVAN CNA & subclone inference on a dataset.")
    p_run.add_argument("input", type=Path, help="Input .h5ad, .tsv(.gz), or .csv(.gz) count matrix.")
    p_run.add_argument("-o", "--output-dir", type=Path, required=True, help="Output directory.")
    p_run.add_argument("--layer", type=str, default=None, help="AnnData layer containing counts.")
    p_run.add_argument("--batch-key", type=str, default=None, help="obs column for multi-sample mode.")
    p_run.add_argument("--organism", choices=["human", "mouse"], default="human")
    p_run.add_argument("--beta-vega", type=float, default=0.5)
    p_run.add_argument("--ngenes-chr", type=int, default=5)
    p_run.add_argument("--perc-genes", type=float, default=10.0)
    p_run.add_argument("--no-subclones", action="store_true", help="Disable subclone discovery.")
    p_run.add_argument("--no-clonal-cn", action="store_true", help="Disable clonal CN calling.")
    p_run.add_argument(
        "--no-pathway",
        action="store_true",
        help="Disable subclone Reactome GSEA (enabled by default to match R SCEVAN).",
    )
    p_run.add_argument("--n-jobs", type=int, default=16, help="CPU thread limit (default: 16).")
    p_run.add_argument("--random-state", type=int, default=1, help="Optional RNG seed.")
    p_run.add_argument("--save-h5ad", type=Path, default=None, help="Optional path to save annotated .h5ad.")

    # Multi-sample comparison from separate files
    p_ms = subparsers.add_parser("multisample", help="Compare clonal CN across multiple sample files.")
    p_ms.add_argument(
        "inputs",
        nargs="+",
        help="Two or more sample inputs in `NAME=PATH` or `PATH` format.",
    )
    p_ms.add_argument("-o", "--output-dir", type=Path, required=True, help="Output directory.")
    p_ms.add_argument("--analysis-name", type=str, default="all")
    p_ms.add_argument("--organism", choices=["human", "mouse"], default="human")
    p_ms.add_argument("--n-jobs", type=int, default=16)
    p_ms.add_argument("--random-state", type=int, default=1)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        adata = _load_table_as_adata(args.input)
        scevan(
            adata,
            layer=args.layer,
            batch_key=args.batch_key,
            subclones=not args.no_subclones,
            clonal_cn=not args.no_clonal_cn,
            beta_vega=args.beta_vega,
            organism=args.organism,
            ngenes_chr=args.ngenes_chr,
            perc_genes=args.perc_genes,
            do_pathway=not args.no_pathway,
            n_jobs=args.n_jobs,
            random_state=args.random_state,
            output_dir=args.output_dir,
        )
        if args.save_h5ad is not None:
            # Strip None entries & nested DataFrame dicts so HDF5 serialization succeeds cleanly
            out_ad = adata.copy()
            uns_copy = {
                k: v
                for k, v in dict(out_ad.uns.get("scevan", {})).items()
                if v is not None
                and k not in ("subclone_cn", "diff_subclones", "diff_clones", "de_genes", "pathways")
                and not (k == "clonal_cn" and isinstance(v, dict))
            }
            if isinstance(uns_copy.get("params"), dict):
                uns_copy["params"] = {
                    pk: pv for pk, pv in uns_copy["params"].items() if pv is not None
                }
            out_ad.uns["scevan"] = uns_copy
            out_ad.write_h5ad(args.save_h5ad)
        return 0

    if args.command == "multisample":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        sample_dict = {}
        for item in args.inputs:
            if "=" in item:
                name, path_s = item.split("=", 1)
            else:
                path_s = item
                name = Path(path_s).stem
            ad_i = _load_table_as_adata(Path(path_s))
            X_gc = ad_i.X.T.tocsc() if hasattr(ad_i.X, "tocsc") else ad_i.X.T
            sample_dict[name] = (X_gc, ad_i.var_names.astype(str).to_numpy(), ad_i.obs_names.astype(str).to_numpy())

        multi_sample_comparison(
            sample_dict,
            analysis_name=args.analysis_name,
            organism=args.organism,
            n_jobs=args.n_jobs,
            random_state=args.random_state,
            output_dir=args.output_dir,
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
