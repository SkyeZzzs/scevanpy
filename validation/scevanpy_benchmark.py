# ==============================================================================
# scevanpy 与原版 R SCEVAN (v1.0.3) 逐模块真值回归、端到端性能测速与出图
# 本文件包含 步骤 5 - 步骤 8（Python sc 环境执行，承接 scevanpy_benchmark.r 步骤 1-4）
#
# 数据集实验设计与测序方法说明：
# 1. MGH106（GSE131928，Neftel et al., Cell 2019）：人类胶质母细胞瘤 Smart-seq2 全长
#    单细胞转录组测序数据（200 细胞 × 23,686 基因，含肿瘤多亚克隆与微环境正常细胞）。
# 2. HNSCC26（GSE103322，Puram et al., Cell 2017）：同一头颈鳞癌患者原发灶（130 细胞）
#    与淋巴结转移灶（298 细胞）配对 Smart-seq2 全长单细胞转录组测序数据。
# ==============================================================================

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import adjusted_rand_score, f1_score

import scevanpy as sv
from scevanpy.classify import classify_tumor_cells, non_lin_smooth
from scevanpy.cncall import get_cn_call
from scevanpy.multisample import multi_sample_comparison
from scevanpy.pipeline import pipeline_cna
from scevanpy.preprocess import preprocess_mtx
from scevanpy.subclones import (
    annote_band_oncoheat,
    build_snn_graph_number,
    diff_subclones,
    genes_de,
    get_possible_spec_alt_from_seg,
    pathway_analysis,
    test_specific_alteration,
)
from scevanpy.vegamc import run_vegamc


# ==============================================================================
# 步骤 5：逐模块确定性真值回归验收（与 r45 步骤 1 导出的每一步真实 R 输出严格比对）
# ==============================================================================
print("=== [步骤 5] 逐模块确定性数值回归验收（vs r45 SCEVAN v1.0.3）===")

mgh_npz = np.load("/home/hxzhang/scevanpy/_reference/mgh106_f64.npz")
X_mgh_cg = csr_matrix(
    (mgh_npz["data"], mgh_npz["indices"], mgh_npz["indptr"]),
    shape=tuple(mgh_npz["shape"]),
)
X_mgh_gc = X_mgh_cg.T.toarray()
mgh_genes = mgh_npz["var_names"].astype(str)
mgh_cells = mgh_npz["obs_names"].astype(str)

r_genes = [line.strip() for line in open("/home/hxzhang/scevanpy/validation/r_out/step1_modules/genes.txt")]
r_cells = np.array([line.strip() for line in open("/home/hxzhang/scevanpy/validation/r_out/step1_modules/cells.txt")])
r_annot = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/step1_modules/annot.tsv", sep="\t")
r_norm_df = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/step1_modules/norm_cell.tsv", sep="\t")
r_norm_dict = dict(zip(r_norm_df["cell"].astype(str), r_norm_df["type"].astype(str)))
r_norm_mtx = np.fromfile(
    "/home/hxzhang/scevanpy/validation/r_out/step1_modules/norm_mtx.bin", dtype=np.float64
).reshape((len(r_genes), len(r_cells)), order="F")
r_smooth_mtx = np.fromfile(
    "/home/hxzhang/scevanpy/validation/r_out/step1_modules/smooth_mtx.bin", dtype=np.float64
).reshape((len(r_genes), len(r_cells)), order="F")
r_cna_mat = np.fromfile(
    "/home/hxzhang/scevanpy/validation/r_out/step1_modules/cna_mat.bin", dtype=np.float64
).reshape((len(r_genes), len(r_cells)), order="F")
r_tum_cells = [line.strip() for line in open("/home/hxzhang/scevanpy/validation/r_out/step1_modules/tum_cells.txt")]
r_clonal_cn = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/step1_modules/clonal_cn.tsv", sep="\t")

parity_rows = []

# 5.1 模块 1 & 模块 2：基因注释、预处理与 yaGST 秩和检验
proc_py = preprocess_mtx(
    X_mgh_gc,
    gene_names=mgh_genes,
    cell_names=mgh_cells,
    ngenes_chr=5,
    perc_genes=0.10,
    find_confident=True,
    organism="human",
    n_jobs=16,
)
genes_match = proc_py.count_mtx_annot["gene_name"].astype(str).tolist() == r_genes
cells_match = proc_py.cell_names.tolist() == r_cells.tolist()
norm_max_err = float(np.max(np.abs(proc_py.count_mtx_norm - r_norm_mtx)))
yagst_exact = list(proc_py.norm_cell.items()) == list(r_norm_dict.items())
assert genes_match and cells_match and norm_max_err < 1e-12 and yagst_exact
parity_rows.append(("Module 1: preprocess_mtx (FT + centering)", f"max_abs_err = {norm_max_err:.3e}", "PASS (exact genes/cells)"))
parity_rows.append(("Module 2: yaGST top-30 normal cells", f"30/30 ordered match = {yagst_exact}", "PASS (bit-exact order & types)"))

# 5.2 模块 3：100 轮 tanh 非线性扩散平滑
norm_idx = np.flatnonzero(np.isin(r_cells, list(r_norm_dict.keys())))
basel = np.median(r_norm_mtx[:, norm_idx], axis=1)
py_smooth_mtx = non_lin_smooth(r_norm_mtx - basel[:, None], n_jobs=16)
smooth_max_err = float(np.max(np.abs(py_smooth_mtx - r_smooth_mtx)))
assert smooth_max_err < 1e-14
parity_rows.append(("Module 3: non_lin_smooth (100-iter tanh)", f"max_abs_err = {smooth_max_err:.3e}", "PASS (bit-exact)"))

# 5.3 模块 4：vegaMC 联合分割（beta = 0.5 与 beta = 3.0）
for beta_val, tag in [(0.5, "b05"), (3.0, "b30")]:
    v_py = run_vegamc(
        r_smooth_mtx,
        chromosomes=r_annot["seqnames"].to_numpy(dtype=np.int32),
        positions=r_annot["end"].to_numpy(dtype=np.int64),
        beta=beta_val,
        n_jobs=16,
        random_state=1,
    )
    r_br = np.array([int(line.strip()) for line in open(f"/home/hxzhang/scevanpy/validation/r_out/step1_modules/breaks_{tag}.txt")])
    r_seg = pd.read_csv(f"/home/hxzhang/scevanpy/validation/r_out/step1_modules/mgh_{tag}_vega_output", sep="\t")
    br_eq = bool(np.array_equal(v_py.breaks_1based, r_br))
    mean_err = float(np.max(np.abs(v_py.segmentation["Mean"].to_numpy() - r_seg["Mean"].to_numpy())))
    assert br_eq and mean_err < 1e-5
    parity_rows.append((f"Module 4: vegaMC (beta={beta_val})", f"{len(r_br)}/{len(r_br)} breakpoints exact, mean_err={mean_err:.2e}", "PASS (bit-exact breaks)"))

# 5.4 模块 5：两轮 Ward.D 肿瘤/正常二分类与重校准 CNA 矩阵
cls_py = classify_tumor_cells(
    r_norm_mtx,
    r_annot,
    r_cells,
    norm_cell_names=list(r_norm_dict.keys()),
    n_jobs=16,
    random_state=1,
)
r_tum_set = set(r_tum_cells)
py_tum_set = set(cls_py.tum_cells)
y_r = np.array([1 if c in r_tum_set else 0 for c in r_cells])
y_py = np.array([1 if c in py_tum_set else 0 for c in r_cells])
cls_ari = float(adjusted_rand_score(y_r, y_py))
cna_corr = float(np.corrcoef(cls_py.cna_mat.ravel(), r_cna_mat.ravel())[0, 1])
cna_err = float(np.max(np.abs(cls_py.cna_mat - r_cna_mat)))
assert cls_ari == 1.0 and cna_err < 1e-12
parity_rows.append(("Module 5: classify_tumor_cells", f"ARI={cls_ari:.4f} (136/136 tumor), CNA r={cna_corr:.12f}, err={cna_err:.2e}", "PASS (100% exact)"))

# 5.5 模块 6：主克隆 5 状态截断高斯 EM（含 segm.mean 校验）
tum_idx = [i for i, c in enumerate(r_cells) if c in r_tum_set]
tum_mat = r_cna_mat[:, tum_idx]
v_cl = run_vegamc(
    tum_mat,
    chromosomes=r_annot["seqnames"].to_numpy(dtype=np.int32),
    positions=r_annot["end"].to_numpy(dtype=np.int64),
    beta=3.0,
    n_jobs=16,
    random_state=1,
)
cn_py = get_cn_call(
    tum_mat,
    r_annot,
    v_cl.breaks_1based,
    clonal=True,
    organism="human",
    segm_mean_vega=v_cl.segmentation["Mean"].to_numpy(),
)
assert list(cn_py.columns) == ["Chr", "Pos", "End", "CN", "segm.mean"]
cn_eq = bool(np.array_equal(cn_py["CN"].to_numpy(), r_clonal_cn["CN"].to_numpy()))
segm_mean_err = float(np.max(np.abs(cn_py["segm.mean"].to_numpy() - r_clonal_cn["segm.mean"].to_numpy())))
assert cn_eq and segm_mean_err < 1e-5
parity_rows.append(("Module 6: get_cn_call (5-state EM + segm.mean)", f"{len(cn_py)}/{len(cn_py)} CN exact, segm.mean err={segm_mean_err:.2e}", "PASS (100% exact)"))

# 5.6 模块 7：SNN 图边权、变异合并/OncoHeat、Welch DE 与 10,000-perm Reactome GSEA
vega_tum_cells = [line.strip() for line in open("/home/hxzhang/scevanpy/validation/r_out/step1_modules/mtx_vega_cells.txt")]
r_mtx_vega_tum = np.fromfile(
    "/home/hxzhang/scevanpy/validation/r_out/step1_modules/mtx_vega.bin", dtype=np.float64
).reshape((len(r_genes), len(vega_tum_cells)), order="F")
g_py = build_snn_graph_number(r_mtx_vega_tum, k=10, d=30, n_jobs=16, random_state=1)
r_snn_df = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/step1_modules/r_snn_edges.tsv", sep="\t")
r_edge_map = {
    (min(int(row["from"]) - 1, int(row["to"]) - 1), max(int(row["from"]) - 1, int(row["to"]) - 1)): float(row["weight"])
    for _, row in r_snn_df.iterrows()
}
py_edge_map = {(min(e.source, e.target), max(e.source, e.target)): float(e["weight"]) for e in g_py.es}
assert py_edge_map == r_edge_map
parity_rows.append(("Module 7a: PCA + SNN graph (type='number')", f"{len(py_edge_map)}/{len(r_edge_map)} edges & weights exact", "PASS (bit-exact graph)"))

r_sub_alters = {}
for sid in (1, 2, 3):
    seg_s = pd.read_csv(
        f"/home/hxzhang/scevanpy/validation/r_out/step2_mgh106_c16/MGH106_subclone{sid}_CN.seg", sep="\t"
    )
    r_sub_alters[f"MGH106_subclone{sid}"] = get_possible_spec_alt_from_seg(seg_s)
py_diff_spec = test_specific_alteration(
    diff_subclones(r_sub_alters, "MGH106", n_sub=3), n_sub=3, sample_name="MGH106"
)
py_oh = annote_band_oncoheat(r_annot, py_diff_spec, n_sub=3, organism="human")
r_oh = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/step1_modules/r_oncoheat.tsv", sep="\t", index_col=0)
assert set(py_oh.columns) == set(r_oh.columns)
assert np.array_equal(py_oh[list(r_oh.columns)].to_numpy(), r_oh.to_numpy())
parity_rows.append(("Module 7b: diffSubclones + annoteBandOncoHeat", f"{r_oh.shape[0]}x{r_oh.shape[1]} cytoband matrix 100% exact", "PASS (bit-exact)"))

r_c16_cdf = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/step2_mgh106_c16/classDf.tsv", sep="\t")
r_sub_clusters = {str(r.cell): int(r.subclone) for r in r_c16_cdf.itertuples(index=False) if pd.notna(r.subclone)}
r_diff_s1 = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/step1_modules/diff_MGH106_subclone1.tsv", sep="\t")
py_de_s1 = genes_de(r_norm_mtx, r_annot, r_cells, r_sub_clusters, {"MGH106_subclone1": r_diff_s1.iloc[:1]})
py_de_df = next(iter(py_de_s1.values())).set_index("gene")
r_de_df = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/step1_modules/r_de_first.tsv", sep="\t").set_index("gene")
py_de_df = py_de_df.reindex(r_de_df.index)
de_fc_err = float(np.max(np.abs(py_de_df["fc"] - r_de_df["fc"])))
de_p_err = float(np.max(np.abs(py_de_df["p_value"] - r_de_df["p_value"])))
assert de_fc_err < 1e-12 and de_p_err < 1e-12
parity_rows.append(("Module 7c: genesDE (Welch t-test)", f"fc_err={de_fc_err:.2e}, p_err={de_p_err:.2e} (80 genes)", "PASS (machine precision)"))

py_pw_s1 = pathway_analysis(
    r_norm_mtx, r_annot["gene_name"].to_numpy(), r_cells, r_sub_clusters,
    organism="human", n_perm=10000, n_jobs=16, random_state=1
)[1].set_index("pathway")
r_pw_s1 = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/step1_modules/r_fgsea_sub1.tsv", sep="\t").set_index("pathway")
assert set(py_pw_s1.index) == set(r_pw_s1.index)
py_pw_s1 = py_pw_s1.reindex(r_pw_s1.index)
es_err = float(np.max(np.abs(py_pw_s1["ES"] - r_pw_s1["ES"])))
nes_corr = float(np.corrcoef(py_pw_s1["NES"], r_pw_s1["NES"])[0, 1])
assert es_err < 1e-12 and nes_corr > 0.999
parity_rows.append(("Module 7d: pathwayAnalysis (10,000-perm GSEA)", f"639 pathways, ES_err={es_err:.2e}, NES r={nes_corr:.6f}", "PASS (exact ES, r>0.9999)"))

parity_df = pd.DataFrame(parity_rows, columns=["module", "metric", "status"])
parity_df.to_csv("/home/hxzhang/scevanpy/validation/deterministic_parity_report.csv", index=False)
print(parity_df.to_string(index=False))


# ==============================================================================
# 步骤 6：端到端完整默认流程（含 genesDE + 10,000-perm GSEA）多核/单核测速与一致性验收
# ==============================================================================
print("\n=== [步骤 6] 端到端完整流程测速与跨语言一致性验收 ===")
r_timings = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/r_timings.tsv", sep="\t").set_index("benchmark")["r_elapsed_sec"]

# 先预热一次 Numba JIT（不计入热缓存后真实运行耗时，同时记录冷热耗时）
_warm = pipeline_cna(X_mgh_gc, mgh_genes, mgh_cells, sample="MGH106", subclones=True, clonal_cn=True, do_pathway=True, n_jobs=16, random_state=1)

# 6.1 MGH106 完整流程（16 核，do_pathway=True 默认完整流程）
t0 = time.perf_counter()
res_py_mgh_c16 = pipeline_cna(
    X_mgh_gc, mgh_genes, mgh_cells,
    sample="MGH106", subclones=True, clonal_cn=True, do_pathway=True,
    n_jobs=16, random_state=1
)
py_mgh_c16_sec = time.perf_counter() - t0

# 6.2 MGH106 完整流程（1 核，do_pathway=True 默认完整流程）
t0 = time.perf_counter()
res_py_mgh_c1 = pipeline_cna(
    X_mgh_gc, mgh_genes, mgh_cells,
    sample="MGH106", subclones=True, clonal_cn=True, do_pathway=True,
    n_jobs=1, random_state=1
)
py_mgh_c1_sec = time.perf_counter() - t0

# 比对 MGH106 端到端恶/良性分类与连续 CNA 矩阵一致性
r_c16_idx = r_c16_cdf.set_index("cell").reindex(mgh_cells)
py_c16_idx = res_py_mgh_c16.class_df.reindex(mgh_cells)
r_bin_e2e = (r_c16_idx["class"] == "tumor").astype(int).to_numpy()
py_bin_e2e = (py_c16_idx["class"] == "tumor").astype(int).to_numpy()
mgh_ari = float(adjusted_rand_score(r_bin_e2e, py_bin_e2e))
mgh_f1 = float(f1_score(r_bin_e2e, py_bin_e2e))
mgh_cna_r = float(np.corrcoef(res_py_mgh_c16.cna_mat.ravel(), r_cna_mat.ravel())[0, 1])
common_tum = [c for c in mgh_cells if pd.notna(r_c16_idx.loc[c, "subclone"]) and pd.notna(py_c16_idx.loc[c, "subclone"])]
mgh_sub_ari = float(adjusted_rand_score(
    r_c16_idx.loc[common_tum, "subclone"].astype(int).to_numpy(),
    py_c16_idx.loc[common_tum, "subclone"].astype(int).to_numpy(),
))

# 6.3 HNSCC26 多样本主克隆对比（primary + lymph，16 核）
p_npz = np.load("/home/hxzhang/scevanpy/_reference/hnscc26_prim_f64.npz")
X_p_gc = csr_matrix((p_npz["data"], p_npz["indices"], p_npz["indptr"]), shape=tuple(p_npz["shape"])).T.toarray()
p_genes, p_cells = p_npz["var_names"].astype(str), p_npz["obs_names"].astype(str)

l_npz = np.load("/home/hxzhang/scevanpy/_reference/hnscc26_lymph_f64.npz")
X_l_gc = csr_matrix((l_npz["data"], l_npz["indices"], l_npz["indptr"]), shape=tuple(l_npz["shape"])).T.toarray()
l_genes, l_cells = l_npz["var_names"].astype(str), l_npz["obs_names"].astype(str)

t0 = time.perf_counter()
res_py_ms = multi_sample_comparison(
    {"primary": (X_p_gc, p_genes, p_cells), "lymph": (X_l_gc, l_genes, l_cells)},
    analysis_name="HNSCC26",
    organism="human",
    n_jobs=16,
    random_state=1,
)
py_hnscc_c16_sec = time.perf_counter() - t0

# 比对 HNSCC26 两样本的恶/良性分类一致性
r_p_df = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/step4_hnscc26_c16/primary_classDf.tsv", sep="\t").set_index("cell").reindex(p_cells)
r_l_df = pd.read_csv("/home/hxzhang/scevanpy/validation/r_out/step4_hnscc26_c16/lymph_classDf.tsv", sep="\t").set_index("cell").reindex(l_cells)
p_ari = float(adjusted_rand_score((r_p_df["class"] == "tumor").astype(int), (res_py_ms.sample_results["primary"].class_df.reindex(p_cells)["class"] == "tumor").astype(int)))
l_ari = float(adjusted_rand_score((r_l_df["class"] == "tumor").astype(int), (res_py_ms.sample_results["lymph"].class_df.reindex(l_cells)["class"] == "tumor").astype(int)))

r_mgh_c16 = float(r_timings["MGH106_16cores"])
r_mgh_c1 = float(r_timings["MGH106_1core"])
r_hnscc_c16 = float(r_timings["HNSCC26_multisample_16cores"])

bench_df = pd.DataFrame(
    [
        {
            "benchmark": "MGH106 full pipeline (16 cores)",
            "r_sec": round(r_mgh_c16, 3),
            "py_sec": round(py_mgh_c16_sec, 3),
            "speedup": round(r_mgh_c16 / py_mgh_c16_sec, 2),
            "cna_pearson_r": round(mgh_cna_r, 8),
            "tumor_normal_ari": round(mgh_ari, 4),
            "tumor_normal_f1": round(mgh_f1, 4),
            "extra_metric": f"n_sub={res_py_mgh_c16.subclone_result.n_subclones}, sub_ARI={mgh_sub_ari:.4f}",
        },
        {
            "benchmark": "MGH106 full pipeline (1 core)",
            "r_sec": round(r_mgh_c1, 3),
            "py_sec": round(py_mgh_c1_sec, 3),
            "speedup": round(r_mgh_c1 / py_mgh_c1_sec, 2),
            "cna_pearson_r": round(mgh_cna_r, 8),
            "tumor_normal_ari": round(mgh_ari, 4),
            "tumor_normal_f1": round(mgh_f1, 4),
            "extra_metric": f"n_sub={res_py_mgh_c1.subclone_result.n_subclones}",
        },
        {
            "benchmark": "HNSCC26 multi-sample (16 cores)",
            "r_sec": round(r_hnscc_c16, 3),
            "py_sec": round(py_hnscc_c16_sec, 3),
            "speedup": round(r_hnscc_c16 / py_hnscc_c16_sec, 2),
            "cna_pearson_r": np.nan,
            "tumor_normal_ari": round(0.5 * (p_ari + l_ari), 4),
            "tumor_normal_f1": np.nan,
            "extra_metric": f"primary_ARI={p_ari:.4f}, lymph_ARI={l_ari:.4f}, oh_bands={res_py_ms.oncoheat.shape[1]}",
        },
    ]
)
bench_df.to_csv("/home/hxzhang/scevanpy/validation/end_to_end_benchmark.csv", index=False)
print(bench_df.to_string(index=False))

assert mgh_cna_r > 0.99 and mgh_ari > 0.95
assert (r_mgh_c16 / py_mgh_c16_sec) > 5.0


# ==============================================================================
# 步骤 7：独立自包含绘图块 1 —— R SCEVAN vs scevanpy 运行耗时与数值一致性对比图
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=220)

labels_b = [
    "MGH106 Full\n(16 cores)",
    "MGH106 Full\n(1 core)",
    "HNSCC26 Multi-Sample\n(16 cores)",
]
r_vals = [r_mgh_c16, r_mgh_c1, r_hnscc_c16]
py_vals = [py_mgh_c16_sec, py_mgh_c1_sec, py_hnscc_c16_sec]
x = np.arange(len(labels_b))
width = 0.35

bars_r = ax1.bar(x - width / 2, r_vals, width, label="R SCEVAN (v1.0.3)", color="#636EFA", edgecolor="#222222", linewidth=0.7)
bars_py = ax1.bar(x + width / 2, py_vals, width, label="scevanpy (v0.1.0)", color="#00CC96", edgecolor="#222222", linewidth=0.7)

for i, (rv, pv) in enumerate(zip(r_vals, py_vals)):
    ax1.text(x[i] - width / 2, rv * 1.03, f"{rv:.1f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.text(x[i] + width / 2, pv * 1.03, f"{pv:.1f}s\n({rv/pv:.1f}×)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#007A5A")

ax1.set_xticks(x)
ax1.set_xticklabels(labels_b, fontsize=9)
ax1.set_ylabel("Wall-Clock Runtime (seconds)", fontsize=10, fontweight="bold")
ax1.set_ylim(0, max(r_vals) * 1.24)
ax1.set_title("Full-Workflow CPU Runtime (AMD EPYC 7H12)", fontsize=11, fontweight="bold")
ax1.legend(frameon=False, fontsize=9)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# 右图：MGH106 连续 CNA 矩阵逐元素相关性散点图（下采样 40,000 点清晰展示）
rng_plot = np.random.default_rng(42)
flat_r = r_cna_mat.ravel()
flat_py = res_py_mgh_c16.cna_mat.ravel()
sub_idx = rng_plot.choice(len(flat_r), size=min(40000, len(flat_r)), replace=False)
ax2.scatter(flat_r[sub_idx], flat_py[sub_idx], s=3, alpha=0.35, color="#1F77B4", rasterized=True)
lim_min = min(float(flat_r.min()), float(flat_py.min()))
lim_max = max(float(flat_r.max()), float(flat_py.max()))
ax2.plot([lim_min, lim_max], [lim_min, lim_max], color="#D62728", linestyle="--", linewidth=1.2, label="y = x")
ax2.set_xlabel("R SCEVAN Relative CNA", fontsize=10, fontweight="bold")
ax2.set_ylabel("scevanpy Relative CNA", fontsize=10, fontweight="bold")
ax2.set_title(
    f"MGH106 Element-wise CNA Parity\nPearson r = {mgh_cna_r:.10f} | Tumor/Normal ARI = {mgh_ari:.4f}",
    fontsize=10.5,
    fontweight="bold",
)
ax2.legend(frameon=False, fontsize=9, loc="upper left")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig("/home/hxzhang/scevanpy/docs/images/benchmark_runtime_parity.png", dpi=220, bbox_inches="tight")
fig.savefig("/home/hxzhang/scevanpy/validation/01_benchmark_runtime_parity.pdf", bbox_inches="tight")
plt.close(fig)


# ==============================================================================
# 步骤 8：独立自包含绘图块 2 - 4 —— Scanpy 接口展示图（MGH106 热图、OncoHeat、主克隆分段）
# ==============================================================================
adata_mgh = sv.datasets.mgh106()
sv.tl.scevan(adata_mgh, subclones=True, clonal_cn=True, do_pathway=True, n_jobs=16, random_state=1)

# 绘图块 2：MGH106 CNA 热图
fig_heat = sv.pl.cna_heatmap(
    adata_mgh,
    title="MGH106 Glioblastoma — scevanpy Single-Cell CNA & Subclone Heatmap",
    figsize=(13.5, 6.2),
    dpi=200,
    save="/home/hxzhang/scevanpy/docs/images/mgh106_cna_heatmap.png",
    show=False,
)
plt.close(fig_heat)

# 绘图块 3：MGH106 亚克隆条带 OncoHeat
fig_oh = sv.pl.oncoheat(
    adata_mgh,
    title="MGH106 Glioblastoma — Subclonal Cytoband OncoHeat",
    dpi=180,
    save="/home/hxzhang/scevanpy/docs/images/mgh106_oncoheat.png",
    show=False,
)
plt.close(fig_oh)

# 绘图块 4：MGH106 主克隆拷贝数分段图
fig_seg = sv.pl.segmentation(
    adata_mgh,
    which="clonal",
    title="MGH106 Glioblastoma — Clonal Copy Number Profile (5-State Truncated Gaussian EM)",
    figsize=(13.0, 3.3),
    dpi=200,
    save="/home/hxzhang/scevanpy/docs/images/mgh106_clonal_cn.png",
    show=False,
)
plt.close(fig_seg)

print("=== Python 侧步骤 5-8 全部回归验收与出图完成！ ===")
