"""Scanpy-style `pl` visualization module for scevanpy (`matplotlib` + `seaborn`).

All plotting functions are headless-server safe, return a `matplotlib.figure.Figure`,
support saving to `.png`/`.pdf`/`.svg` via `save=`, and reproduce SCEVAN's core
visualizations:
- `cna_heatmap`: cell × genome relative CNA heatmap with Ward.D ordering & tracks
- `oncoheat`: cytoband × subclone/sample discrete AMP/GAIN/LOSS/DEL OncoPrint matrix
- `segmentation`: genome-wide chromosome-scaled CN profile polygon plot
- `consensus`: compact multi-subclone consensus CN track heatmap
- `clone_tree`: Neighbor-Joining phylogenetic clone tree (`ape::nj` equivalent)
- `de_volcano`: subclone-specific CNA region differential expression volcano plot
- `pathway_bar`: subclone Reactome GSEA top upregulated pathway bar chart
"""

from __future__ import annotations

import os
import re
from typing import Mapping, Sequence

import anndata as ad
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list

from scevanpy.classify import ward_d_linkage
from scevanpy.data_loader import load_chr_sizes, total_autosomes


# ==============================================================================
# 内部绘图辅助工具
# ==============================================================================


def _scevan_cna_cmap_and_norm() -> tuple[mcolors.Colormap, mcolors.Normalize]:
    """Build SCEVAN's RdBu diverging palette with non-uniform contrast around 0."""
    # Mirrors plotHeatmap.R:459,472 col_breaks concentrating detail in [-0.4, 0.4]
    nodes = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
    base = plt.get_cmap("RdBu_r")
    colors = [base(0.02), base(0.18), base(0.36), "#FFFFFF", base(0.64), base(0.82), base(0.98)]
    cmap = mcolors.LinearSegmentedColormap.from_list("scevan_rdbu", list(zip(nodes, colors)), N=512)
    cmap = cmap.with_extremes(bad="#EEEEEE")
    return cmap, mcolors.Normalize(vmin=-1.0, vmax=1.0)


def _finalize_fig(fig: plt.Figure, save: str | os.PathLike[str] | None, show: bool, dpi: int) -> plt.Figure:
    if save is not None:
        fig.savefig(save, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def _get_scevan_uns(adata: ad.AnnData, key: str) -> dict:
    if key not in adata.uns:
        raise KeyError(f"'{key}' not found in adata.uns. Run `scevanpy.tl.scevan(adata, key_added='{key}')` first.")
    return adata.uns[key]


def _sort_oncoheat_columns(oncoheat_df: pd.DataFrame, organism: str = "human") -> pd.DataFrame:
    """Sort OncoHeat columns by chromosome, p-arm descending / q-arm ascending (plotHeatmap.R:1058-1071)."""
    cols = list(oncoheat_df.columns)
    if not cols:
        return oncoheat_df

    is_human = organism.strip().lower() in ("human", "hsapiens", "hg38", "grch38")
    keys = []
    for col in cols:
        if is_human:
            m = re.match(r"^\s*(\d+)\s*\(([pq])(\d+(?:\.\d+)?)", str(col))
            if m:
                ch = int(m.group(1))
                arm = m.group(2)
                pos = float(m.group(3))
                pos_key = -pos if arm == "p" else pos
                keys.append((ch, 0 if arm == "p" else 1, pos_key, str(col)))
            else:
                m2 = re.match(r"^\s*(\d+)", str(col))
                keys.append((int(m2.group(1)) if m2 else 99, 2, 0.0, str(col)))
        else:
            parts = str(col).split("-")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                keys.append((int(parts[0]), 0, float(parts[1]), str(col)))
            else:
                keys.append((99, 0, 0.0, str(col)))

    order = [i for i, _ in sorted(enumerate(keys), key=lambda kv: kv[1])]
    return oncoheat_df.iloc[:, order]


def _seg_to_genome_step(
    seg_df: pd.DataFrame,
    organism: str = "human",
    use_cn: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float, float]]]:
    """Convert a `.seg` table into genome-wide cumulative Mb step coordinates."""
    sizes = load_chr_sizes(organism)
    tot_chr = total_autosomes(organism)
    chr_len_kb = {int(r.Chr): float(r.Size) / 1000.0 for r in sizes.itertuples(index=False)}

    pos_col = "Pos" if "Pos" in seg_df.columns else "Start"
    if use_cn and "CN" in seg_df.columns:
        val_col = "CN"
        ref = 2.0
    else:
        val_col = "segm.mean" if "segm.mean" in seg_df.columns else "Mean"
        ref = 0.0

    xs: list[float] = []
    ys: list[float] = []
    chr_spans: list[tuple[int, float, float]] = []
    offset = 0.0

    for ch in range(1, tot_chr + 1):
        clen = chr_len_kb.get(ch, 0.0)
        sub = seg_df[seg_df["Chr"] == ch].sort_values(pos_col, kind="mergesort")
        chr_spans.append((ch, offset, offset + clen))
        if len(sub) == 0:
            xs.extend([offset, offset + clen])
            ys.extend([ref, ref])
        else:
            cursor = 0.0
            st_arr = sub[pos_col].to_numpy(dtype=np.float64) / 1000.0
            en_arr = sub["End"].to_numpy(dtype=np.float64) / 1000.0
            val_arr = sub[val_col].to_numpy(dtype=np.float64)
            for st_kb, en_kb, val in zip(st_arr.tolist(), en_arr.tolist(), val_arr.tolist()):
                if st_kb > cursor:
                    xs.extend([offset + cursor, offset + st_kb])
                    ys.extend([ref, ref])
                xs.extend([offset + st_kb, offset + en_kb])
                ys.extend([val, val])
                cursor = en_kb
            if cursor < clen:
                xs.extend([offset + cursor, offset + clen])
                ys.extend([ref, ref])
        offset += clen

    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), chr_spans


def _neighbor_joining(dist_matrix: np.ndarray, labels: Sequence[str]) -> tuple[list[tuple[int, int, float]], dict[int, str]]:
    """Exact Saitou-Nei Neighbor-Joining algorithm (mirrors `ape::nj`).

    Returns `(edges, node_labels)` where `edges` is a list of `(u, v, length)`.
    """
    n = dist_matrix.shape[0]
    D = np.asarray(dist_matrix, dtype=np.float64).copy()
    active = list(range(n))
    node_labels = {i: str(lbl) for i, lbl in enumerate(labels)}
    edges: list[tuple[int, int, float]] = []
    next_node = n

    while len(active) > 2:
        m = len(active)
        r = D.sum(axis=1)
        Q = (m - 2) * D - r[:, None] - r[None, :]
        np.fill_diagonal(Q, np.inf)
        flat_min = int(np.argmin(Q))
        i, j = divmod(flat_min, m)
        if i > j:
            i, j = j, i

        d_ij = D[i, j]
        limb_i = max(0.0, 0.5 * d_ij + (r[i] - r[j]) / (2.0 * (m - 2)))
        limb_j = max(0.0, d_ij - limb_i)

        u = next_node
        next_node += 1
        edges.append((u, active[i], limb_i))
        edges.append((u, active[j], limb_j))

        keep = [k for k in range(m) if k != i and k != j]
        d_new = np.array([max(0.0, 0.5 * (D[i, k] + D[j, k] - d_ij)) for k in keep], dtype=np.float64)

        D_next = np.zeros((m - 1, m - 1), dtype=np.float64)
        D_next[: m - 2, : m - 2] = D[np.ix_(keep, keep)]
        D_next[m - 2, : m - 2] = d_new
        D_next[: m - 2, m - 2] = d_new

        active = [active[k] for k in keep] + [u]
        D = D_next

    if len(active) == 2:
        edges.append((active[0], active[1], max(0.0, float(D[0, 1]))))
    return edges, node_labels


# ==============================================================================
# 1. CNA 细胞 × 基因组热图 (`cna_heatmap`)
# ==============================================================================


def cna_heatmap(
    adata: ad.AnnData,
    key: str = "scevan",
    subclone_only: bool = False,
    obs_keys: Sequence[str] | None = None,
    figsize: tuple[float, float] = (14.0, 6.8),
    dpi: int = 200,
    title: str | None = None,
    save: str | os.PathLike[str] | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot cell × genome CNA heatmap with Ward.D clustering and annotation sidebars."""
    uns = _get_scevan_uns(adata, key)
    obsm_key = f"X_{key}"
    if obsm_key not in adata.obsm:
        raise KeyError(f"'{obsm_key}' not found in adata.obsm.")

    X = np.asarray(adata.obsm[obsm_key], dtype=np.float64)
    genes_annot: pd.DataFrame = uns["genes_annot"]
    chr_lab = genes_annot["seqnames"].to_numpy(dtype=np.int32)

    class_col = f"{key}_class"
    sub_col = f"{key}_subclone"
    valid_mask = adata.obs[class_col].astype(str).to_numpy() != "filtered"
    if subclone_only:
        valid_mask &= pd.notna(adata.obs[sub_col]).to_numpy()

    idx_cells = np.flatnonzero(valid_mask)
    if len(idx_cells) < 2:
        raise ValueError("Need at least 2 valid cells to plot CNA heatmap.")

    mat = X[idx_cells, :]  # (n_cells, n_genes)
    mat_filled = np.nan_to_num(mat, nan=0.0)

    # Order cells by Ward.D clustering (matching SCEVAN's plotCNA / plotSubclones)
    Z = ward_d_linkage(mat_filled.T, distance="euclidean")
    row_order = leaves_list(Z)
    mat_ord = mat[row_order, :]
    obs_ord = adata.obs.iloc[idx_cells[row_order]]

    # Choose sidebar tracks
    tracks: list[str] = []
    if obs_keys is not None:
        tracks = [str(k) for k in obs_keys if k in adata.obs.columns]
    else:
        tracks = [class_col]
        if sub_col in adata.obs.columns and pd.notna(obs_ord[sub_col]).any():
            tracks.append(sub_col)

    n_tracks = len(tracks)
    fig = plt.figure(figsize=figsize, dpi=dpi)
    gs = gridspec.GridSpec(
        2,
        2,
        width_ratios=[0.025 * max(n_tracks, 1) + 0.01, 1.0],
        height_ratios=[0.045, 1.0],
        wspace=0.015,
        hspace=0.02,
    )

    ax_chr = fig.add_subplot(gs[0, 1])
    ax_tracks = fig.add_subplot(gs[1, 0])
    ax_heat = fig.add_subplot(gs[1, 1])

    # Top chromosome bar (alternating black / lightgrey)
    chr_strip = (chr_lab % 2)[None, :]
    ax_chr.imshow(chr_strip, aspect="auto", cmap=mcolors.ListedColormap(["#9E9E9E", "#212121"]), interpolation="nearest")
    ax_chr.set_xticks([])
    ax_chr.set_yticks([])
    for sp in ax_chr.spines.values():
        sp.set_visible(False)

    # Main heatmap
    cmap, norm = _scevan_cna_cmap_and_norm()
    im = ax_heat.imshow(mat_ord, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")

    # Chromosome vertical boundaries & tick labels
    unique_chrs = np.unique(chr_lab)
    centers = []
    labels = []
    for ch in unique_chrs:
        pos = np.flatnonzero(chr_lab == ch)
        centers.append(0.5 * (pos[0] + pos[-1]))
        labels.append(str(ch))
        if pos[-1] < len(chr_lab) - 1:
            ax_heat.axvline(pos[-1] + 0.5, color="black", linewidth=0.8, alpha=0.8)
    ax_heat.set_xticks(centers)
    ax_heat.set_xticklabels(labels, fontsize=8)
    ax_heat.set_xlabel("Chromosome", fontsize=10, fontweight="bold")
    ax_heat.set_yticks([])

    # Left annotation sidebars
    track_rgb = np.ones((len(obs_ord), n_tracks, 3), dtype=np.float64)
    legend_handles = []
    paired = plt.get_cmap("Paired")
    tab10 = plt.get_cmap("tab10")

    for t_i, t_name in enumerate(tracks):
        vals = obs_ord[t_name]
        if t_name == class_col:
            cmap_dict = {"tumor": "#D95F02", "normal": "#1B9E77", "filtered": "#CCCCCC"}
        elif t_name == sub_col:
            uniq = sorted([str(v) for v in pd.unique(vals) if pd.notna(v)], key=lambda x: (len(x), x))
            cmap_dict = {u: mcolors.to_hex(paired(i % 12)) for i, u in enumerate(uniq)}
        else:
            uniq = sorted([str(v) for v in pd.unique(vals) if pd.notna(v)])
            cmap_dict = {u: mcolors.to_hex(tab10(i % 10)) for i, u in enumerate(uniq)}

        for r_i, v in enumerate(vals):
            if pd.isna(v):
                track_rgb[r_i, t_i, :] = mcolors.to_rgb("#F0F0F0")
            else:
                track_rgb[r_i, t_i, :] = mcolors.to_rgb(cmap_dict.get(str(v), "#CCCCCC"))

        for cat_lbl, hex_c in cmap_dict.items():
            if t_name == class_col and cat_lbl == "filtered":
                continue
            prefix = "Subclone " if t_name == sub_col else ""
            legend_handles.append(
                matplotlib.patches.Patch(facecolor=hex_c, edgecolor="none", label=f"{prefix}{cat_lbl}")
            )

    ax_tracks.imshow(track_rgb, aspect="auto", interpolation="nearest")
    ax_tracks.set_xticks(np.arange(n_tracks))
    short_names = [t.replace(f"{key}_", "") for t in tracks]
    ax_tracks.set_xticklabels(short_names, rotation=90, fontsize=8)
    ax_tracks.set_yticks([])

    # Colorbar & legend
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.022, pad=0.015)
    cbar.set_label("Relative CNA", fontsize=9)
    if legend_handles:
        ax_heat.legend(
            handles=legend_handles,
            loc="upper left",
            bbox_to_anchor=(1.08, 1.0),
            frameon=False,
            fontsize=8,
            title="Annotation",
            title_fontsize=9,
        )

    fig.suptitle(title or f"SCEVANpy CNA Heatmap ({len(obs_ord)} cells × {mat_ord.shape[1]} genes)", fontsize=12, y=0.98)
    return _finalize_fig(fig, save=save, show=show, dpi=dpi)


# ==============================================================================
# 2. 亚克隆/多样本染色体条带 OncoHeat (`oncoheat`)
# ==============================================================================


def oncoheat(
    adata: ad.AnnData,
    key: str = "scevan",
    figsize: tuple[float, float] | None = None,
    dpi: int = 200,
    title: str | None = None,
    save: str | os.PathLike[str] | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot OncoPrint-like discrete cytoband alteration matrix (`plotOncoHeat`)."""
    uns = _get_scevan_uns(adata, key)
    oh = uns.get("oncoheat")
    if oh is None or oh.empty:
        raise ValueError("No OncoHeat matrix available in adata.uns (no subclones or multi-sample comparison found).")

    organism = str(uns.get("organism", "human"))
    oh_sorted = _sort_oncoheat_columns(oh, organism=organism)
    mat = oh_sorted.T.to_numpy(dtype=np.float64)  # (n_bands, n_groups)
    n_bands, n_groups = mat.shape

    if figsize is None:
        figsize = (max(4.5, 1.4 * n_groups + 2.5), max(4.5, 0.24 * n_bands + 1.5))

    # Build row labels including subclone cell percentages when single-sample
    col_labels = list(oh_sorted.index.astype(str))
    sub_col = f"{key}_subclone"
    if "batch_key" not in uns and sub_col in adata.obs.columns:
        sub_s = adata.obs[sub_col].dropna().astype(str)
        if len(sub_s) > 0:
            pcts = sub_s.value_counts(normalize=True) * 100.0
            new_labels = []
            for lbl in col_labels:
                m = re.search(r"(\d+)$", lbl)
                if m and m.group(1) in pcts.index:
                    new_labels.append(f"{lbl}\n({pcts.loc[m.group(1)]:.1f}%)")
                else:
                    new_labels.append(lbl)
            col_labels = new_labels

    # Exact SCEVAN discrete palette: -2 DEL (blue), -1 LOSS (lightblue), 0 white, +1 GAIN (salmon), +2 AMP (red)
    cmap = mcolors.ListedColormap(["#08519C", "#9ECAE1", "#FFFFFF", "#FC9272", "#CB181D"])
    bounds = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")

    ax.set_xticks(np.arange(n_groups))
    ax.set_xticklabels(col_labels, fontsize=9, fontweight="bold")
    ax.set_yticks(np.arange(n_bands))
    ax.set_yticklabels([str(c).strip() for c in oh_sorted.columns], fontsize=7.5)

    # Subtle grid lines between cells
    ax.set_xticks(np.arange(-0.5, n_groups, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_bands, 1), minor=True)
    ax.grid(which="minor", color="#D9D9D9", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(im, ax=ax, ticks=[-2, -1, 0, 1, 2], fraction=0.05, pad=0.03)
    cbar.ax.set_yticklabels(["DEL (-2)", "LOSS (-1)", "Neutral (0)", "GAIN (+1)", "AMP (+2)"], fontsize=8)
    ax.set_title(title or "SCEVANpy Cytoband OncoHeat", fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    return _finalize_fig(fig, save=save, show=show, dpi=dpi)


# ==============================================================================
# 3. 基因组拷贝数分段图与多亚克隆共识图 (`segmentation`, `consensus`)
# ==============================================================================


def segmentation(
    adata: ad.AnnData,
    key: str = "scevan",
    which: str = "clonal",
    subclone: int | None = None,
    sample: str | None = None,
    use_cn: bool = True,
    figsize: tuple[float, float] = (13.0, 3.2),
    dpi: int = 200,
    title: str | None = None,
    save: str | os.PathLike[str] | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot chromosome-scaled genome-wide CN segmentation profile (`plotSegmentation`)."""
    uns = _get_scevan_uns(adata, key)
    organism = str(uns.get("organism", "human"))

    if which == "clonal":
        cl = uns.get("clonal_cn")
        if isinstance(cl, dict):
            if sample is None:
                sample = next(iter(cl.keys()))
            seg_df = cl[sample]
            default_title = f"Clonal CN Profile — {sample}"
        else:
            seg_df = cl
            default_title = "Clonal CN Profile"
    elif which == "subclone":
        sc_map = uns.get("subclone_cn", {})
        sid = 1 if subclone is None else int(subclone)
        if sid not in sc_map:
            raise KeyError(f"Subclone {sid} not found in adata.uns['{key}']['subclone_cn'].")
        seg_df = sc_map[sid]
        default_title = f"Subclone {sid} CN Profile"
    elif which == "onlytumor":
        seg_df = uns.get("onlytumor_prof")
        use_cn = False
        default_title = "Fine-Grain Tumor CNA Profile"
    else:
        raise ValueError("`which` must be 'clonal', 'subclone', or 'onlytumor'.")

    if seg_df is None or len(seg_df) == 0:
        raise ValueError(f"No segmentation data available for which='{which}'.")

    xs, ys, chr_spans = _seg_to_genome_step(seg_df, organism=organism, use_cn=use_cn)
    ref = 2.0 if (use_cn and "CN" in seg_df.columns) else 0.0

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.plot(xs, ys, color="#222222", linewidth=1.0)
    ax.fill_between(xs, ref, ys, where=(ys >= ref), color="#D73027", alpha=0.80, interpolate=True)
    ax.fill_between(xs, ref, ys, where=(ys <= ref), color="#4575B4", alpha=0.80, interpolate=True)
    ax.axhline(ref, color="#777777", linewidth=0.9, linestyle="--")

    centers = []
    labels = []
    for ch, st, en in chr_spans:
        centers.append(0.5 * (st + en))
        labels.append(str(ch))
        ax.axvline(en, color="#333333", linewidth=0.7, alpha=0.6)

    ax.set_xlim(chr_spans[0][1], chr_spans[-1][2])
    if use_cn and "CN" in seg_df.columns:
        ax.set_ylim(-0.2, 4.3)
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_ylabel("Copy Number", fontsize=10, fontweight="bold")
    else:
        ax.set_ylabel("Relative CNA", fontsize=10, fontweight="bold")

    ax.set_xticks(centers)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("Chromosome", fontsize=10, fontweight="bold")
    ax.set_title(title or default_title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _finalize_fig(fig, save=save, show=show, dpi=dpi)


def consensus(
    adata: ad.AnnData,
    key: str = "scevan",
    n_grid: int = 10000,
    figsize: tuple[float, float] = (13.0, 3.6),
    dpi: int = 200,
    title: str | None = None,
    save: str | os.PathLike[str] | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot compact multi-subclone (or multi-sample) consensus CN heatmap (`plotConsensusCNA`)."""
    uns = _get_scevan_uns(adata, key)
    organism = str(uns.get("organism", "human"))

    if "batch_key" in uns and isinstance(uns.get("clonal_cn"), dict):
        profiles = {str(k): v for k, v in uns["clonal_cn"].items() if v is not None and len(v) > 0}
    else:
        profiles = {f"Subclone {k}": v for k, v in sorted(uns.get("subclone_cn", {}).items())}

    if len(profiles) < 1:
        raise ValueError("No subclone or multi-sample profiles found for consensus plot.")

    sizes = load_chr_sizes(organism)
    max_kb = float(sizes["Size"].sum()) / 1000.0
    grid = np.linspace(0.0, max_kb, n_grid)

    rows = []
    row_labels = []
    chr_spans = []
    for name, seg_df in profiles.items():
        # Mask neutral CN==2 segments to 0 matching plotConsensusCNA (plotHeatmap.R:981)
        df_m = seg_df.copy()
        if "CN" in df_m.columns and "segm.mean" in df_m.columns:
            df_m.loc[df_m["CN"] == 2, "segm.mean"] = 0.0
        xs, ys, chr_spans = _seg_to_genome_step(df_m, organism=organism, use_cn=False)
        rows.append(np.interp(grid, xs, ys, left=0.0, right=0.0))
        row_labels.append(name)

    mat = np.vstack(rows)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    cmap, _ = _scevan_cna_cmap_and_norm()
    vmax = max(0.3, float(np.max(np.abs(mat))))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")

    centers = []
    labels = []
    for ch, st, en in chr_spans:
        centers.append(0.5 * (st + en) / max_kb * (n_grid - 1))
        labels.append(str(ch))
        if en < max_kb:
            ax.axvline(en / max_kb * (n_grid - 1), color="black", linewidth=0.8)

    ax.set_xticks(centers)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9, fontweight="bold")
    ax.set_xlabel("Chromosome", fontsize=10, fontweight="bold")
    ax.set_title(title or "SCEVANpy Subclonal Consensus CNA", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015, label="Segment Mean CNA")
    fig.tight_layout()
    return _finalize_fig(fig, save=save, show=show, dpi=dpi)


# ==============================================================================
# 4. 克隆进化树 (`clone_tree`: 纯 NumPy Neighbor-Joining)
# ==============================================================================


def clone_tree(
    adata: ad.AnnData,
    key: str = "scevan",
    n_grid: int = 100000,
    figsize: tuple[float, float] = (6.5, 5.0),
    dpi: int = 200,
    title: str | None = None,
    save: str | os.PathLike[str] | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot Neighbor-Joining phylogenetic clone tree from genome-interpolated CN profiles."""
    uns = _get_scevan_uns(adata, key)
    organism = str(uns.get("organism", "human"))

    if "batch_key" in uns and isinstance(uns.get("clonal_cn"), dict):
        profiles = {str(k): v for k, v in uns["clonal_cn"].items() if v is not None and len(v) > 0}
    else:
        profiles = {f"Subclone {k}": v for k, v in sorted(uns.get("subclone_cn", {}).items())}

    if len(profiles) < 3:
        raise ValueError(f"Neighbor-Joining clone tree requires >= 3 subclones/samples (found {len(profiles)}).")

    sizes = load_chr_sizes(organism)
    max_kb = float(sizes["Size"].sum()) / 1000.0
    grid = np.linspace(0.0, max_kb, n_grid)

    names = list(profiles.keys())
    vecs = []
    for nm in names:
        xs, ys, _ = _seg_to_genome_step(profiles[nm], organism=organism, use_cn=False)
        vecs.append(np.interp(grid, xs, ys, left=0.0, right=0.0))
    M = np.vstack(vecs)

    # Pairwise Euclidean distance matrix across interpolated profiles (plotHeatmap.R:1187)
    diff = M[:, None, :] - M[None, :, :]
    D = np.sqrt(np.sum(diff * diff, axis=2))
    edges, leaf_labels = _neighbor_joining(D, names)

    # Compute unrooted equal-angle radial layout from internal root
    adj: dict[int, list[tuple[int, float]]] = {}
    for u, v, w in edges:
        adj.setdefault(u, []).append((v, max(w, 1e-3)))
        adj.setdefault(v, []).append((u, max(w, 1e-3)))

    root = max(adj.keys())
    # Count descendant leaves for equal-angle allocation
    visited: set[int] = set()
    children: dict[int, list[tuple[int, float]]] = {}

    def _dfs_build(node: int) -> int:
        visited.add(node)
        children[node] = []
        if node in leaf_labels:
            return 1
        cnt = 0
        for nb, w in adj.get(node, []):
            if nb not in visited:
                children[node].append((nb, w))
                cnt += _dfs_build(nb)
        return max(cnt, 1)

    total_leaves = _dfs_build(root)
    coords: dict[int, tuple[float, float]] = {root: (0.0, 0.0)}

    def _layout(node: int, angle_start: float, angle_span: float) -> None:
        x0, y0 = coords[node]
        cur_angle = angle_start
        for child, length in children.get(node, []):
            # Count leaves in subtree
            stack = [child]
            sub_leaves = 0
            while stack:
                nd = stack.pop()
                if nd in leaf_labels:
                    sub_leaves += 1
                else:
                    for ch_nd, _ in children.get(nd, []):
                        stack.append(ch_nd)
            span = angle_span * (sub_leaves / float(total_leaves))
            mid = cur_angle + 0.5 * span
            coords[child] = (x0 + length * np.cos(mid), y0 + length * np.sin(mid))
            _layout(child, cur_angle, span)
            cur_angle += span

    _layout(root, 0.0, 2.0 * np.pi)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    paired = plt.get_cmap("Paired")
    for u, v, _ in edges:
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        ax.plot([x1, x2], [y1, y2], color="#444444", linewidth=2.0, zorder=1)

    for node, (x, y) in coords.items():
        if node in leaf_labels:
            col = paired(node % 12)
            ax.scatter([x], [y], s=140, color=col, edgecolor="black", linewidth=0.9, zorder=3)
            ax.text(
                x,
                y,
                f"  {leaf_labels[node]}  ",
                fontsize=9.5,
                fontweight="bold",
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=col, edgecolor="#333333", alpha=0.85),
                zorder=4,
            )
        else:
            ax.scatter([x], [y], s=60, color="#888888", alpha=0.5, zorder=2)

    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.22)
    ax.axis("off")
    ax.set_title(title or "SCEVANpy Clonal Phylogenetic Tree (NJ)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _finalize_fig(fig, save=save, show=show, dpi=dpi)


# ==============================================================================
# 5. 亚克隆特异区段 DE 火山图 (`de_volcano`) 与 Reactome 通路富集柱状图 (`pathway_bar`)
# ==============================================================================


def de_volcano(
    adata: ad.AnnData,
    region_key: str | None = None,
    key: str = "scevan",
    fc_thresh: float = 0.5,
    p_thresh: float = 0.05,
    top_labels: int = 15,
    figsize: tuple[float, float] = (6.8, 5.2),
    dpi: int = 200,
    save: str | os.PathLike[str] | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot volcano plot for genes inside a subclone-specific CNA region (`genesDE`)."""
    uns = _get_scevan_uns(adata, key)
    de_map: Mapping[str, pd.DataFrame] = uns.get("de_genes", {})
    if not de_map:
        raise ValueError(f"No DE gene tables found in adata.uns['{key}']['de_genes'].")

    r_key = next(iter(de_map.keys())) if region_key is None else region_key
    df = de_map[r_key]
    p_cut = -np.log10(p_thresh)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    up = (df["fc"] > fc_thresh) & (df["neg_log10_p"] > p_cut)
    down = (df["fc"] < -fc_thresh) & (df["neg_log10_p"] > p_cut)
    ns = ~(up | down)

    ax.scatter(df.loc[ns, "fc"], df.loc[ns, "neg_log10_p"], c="#888888", s=16, alpha=0.6, label="NS")
    ax.scatter(df.loc[up, "fc"], df.loc[up, "neg_log10_p"], c="#1F78B4", s=24, alpha=0.85, label="Up")
    ax.scatter(df.loc[down, "fc"], df.loc[down, "neg_log10_p"], c="#E31A1C", s=24, alpha=0.85, label="Down")

    sig_df = df[up | down].head(top_labels)
    for r in sig_df.itertuples(index=False):
        ax.annotate(
            str(r.gene),
            (float(r.fc), float(r.neg_log10_p)),
            fontsize=7.5,
            xytext=(3, 3),
            textcoords="offset points",
        )

    ax.axvline(fc_thresh, color="#AAAAAA", linestyle="--", linewidth=0.8)
    ax.axvline(-fc_thresh, color="#AAAAAA", linestyle="--", linewidth=0.8)
    ax.axhline(p_cut, color="#AAAAAA", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Mean Expression Difference (Subclone vs. Others)", fontsize=10)
    ax.set_ylabel("-log10(p-value)", fontsize=10)
    ax.set_title(f"Subclone DE — {r_key}", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    return _finalize_fig(fig, save=save, show=show, dpi=dpi)


def pathway_bar(
    adata: ad.AnnData,
    subclone: int = 1,
    top_n: int = 20,
    padj_cutoff: float = 0.05,
    key: str = "scevan",
    figsize: tuple[float, float] = (9.0, 6.2),
    dpi: int = 200,
    save: str | os.PathLike[str] | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot top upregulated Reactome pathways for a subclone (`pathwayAnalysis`)."""
    uns = _get_scevan_uns(adata, key)
    pw_map: Mapping[int, pd.DataFrame] = uns.get("pathways", {})
    sid = int(subclone)
    if sid not in pw_map:
        raise KeyError(f"Subclone {sid} not found in adata.uns['{key}']['pathways'].")

    df = pw_map[sid]
    sig = df[(df["padj"] < padj_cutoff) & (df["ES"] > 0)].sort_values("padj").head(top_n)
    sig = sig.sort_values("NES", ascending=True)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    if len(sig) == 0:
        ax.text(0.5, 0.5, f"No upregulated pathways with padj < {padj_cutoff}", ha="center", va="center")
        ax.axis("off")
    else:
        paired = plt.get_cmap("Paired")
        base_color = paired((sid - 1) % 12)
        labels = [p[:60] + ("..." if len(p) > 60 else "") for p in sig["pathway"].astype(str)]
        ax.barh(np.arange(len(sig)), sig["NES"].to_numpy(), color=base_color, edgecolor="#333333", linewidth=0.5)
        ax.set_yticks(np.arange(len(sig)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Normalized Enrichment Score (NES)", fontsize=10, fontweight="bold")

    ax.set_title(f"Subclone {sid} Reactome Pathway Enrichment (padj < {padj_cutoff})", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _finalize_fig(fig, save=save, show=show, dpi=dpi)
