# ==============================================================================
# scevanpy 与原版 R SCEVAN (v1.0.3) 逐模块真值回归及端到端多核性能基准测试
# 本文件包含 步骤 1 - 步骤 4（R r45 环境执行）
#
# 数据集实验设计与测序方法说明：
# 1. MGH106（来源：GSE131928，Neftel et al., Cell 2019；SCEVAN 官方单样本示例数据）
#    - 实验设计：人类成人 IDH 野生型胶质母细胞瘤（Glioblastoma, GBM）临床活检样本，
#      同时包含恶性肿瘤细胞（含多个遗传亚克隆）与肿瘤微环境非恶性细胞（巨噬/小胶质细胞、
#      少突胶质细胞、T 细胞等），共 200 个单细胞 × 23,686 个基因。
#    - 测序方法：基于流式分选的 Smart-seq2 全长单细胞转录组测序（表达矩阵为 log2(TPM/10 + 1)
#      非负连续表达值，原版 SCEVAN 直接将其作为输入矩阵）。
# 2. HNSCC26（来源：GSE103322，Puram et al., Cell 2017；SCEVAN 官方多样本配对示例数据）
#    - 实验设计：同一头颈鳞状细胞癌（Head and Neck Squamous Cell Carcinoma）患者的
#      原发灶（primary，130 细胞）与淋巴结转移灶（lymph，298 细胞）配对临床活检样本，
#      用于评估跨样本/跨病灶主克隆拷贝数演化对比（multiSampleComparisonClonalCN）。
#    - 测序方法：Smart-seq2 全长单细胞转录组测序（23,686 基因，非负表达矩阵）。
# ==============================================================================

suppressPackageStartupMessages({
  library(SCEVAN)
  library(scran)
  library(igraph)
  library(fgsea)
})

dir.create("/home/hxzhang/scevanpy/validation/r_out/step1_modules", showWarnings = FALSE, recursive = TRUE)
dir.create("/home/hxzhang/scevanpy/validation/r_out/step2_mgh106_c16", showWarnings = FALSE, recursive = TRUE)
dir.create("/home/hxzhang/scevanpy/validation/r_out/step3_mgh106_c1", showWarnings = FALSE, recursive = TRUE)
dir.create("/home/hxzhang/scevanpy/validation/r_out/step4_hnscc26_c16", showWarnings = FALSE, recursive = TRUE)


# ==============================================================================
# 步骤 1：在 MGH106 上逐模块导出原版 R SCEVAN 的确定性与中间真值结果
# ==============================================================================
cat("=== [步骤 1] 导出 MGH106 逐模块 R 真值 ===\n")
load("/home/hxzhang/scevanpy/_reference/MGH106_data.RData")

# 1.1 预处理 + yaGST 无监督正常细胞识别
res_proc <- SCEVAN:::preprocessingMtx(
  count_mtx,
  sample = "MGH106",
  ngenes_chr = 5,
  perc_genes = 0.10,
  par_cores = 16,
  findConfident = TRUE,
  organism = "human",
  output_dir = "/home/hxzhang/scevanpy/validation/r_out/step1_modules"
)
writeLines(rownames(res_proc$count_mtx_norm), "/home/hxzhang/scevanpy/validation/r_out/step1_modules/genes.txt")
writeLines(colnames(res_proc$count_mtx_norm), "/home/hxzhang/scevanpy/validation/r_out/step1_modules/cells.txt")
write.table(
  res_proc$count_mtx_annot,
  "/home/hxzhang/scevanpy/validation/r_out/step1_modules/annot.tsv",
  sep = "\t", row.names = FALSE, quote = FALSE
)
write.table(
  data.frame(cell = names(res_proc$norm_cell), type = as.character(res_proc$norm_cell)),
  "/home/hxzhang/scevanpy/validation/r_out/step1_modules/norm_cell.tsv",
  sep = "\t", row.names = FALSE, quote = FALSE
)
con_norm <- file("/home/hxzhang/scevanpy/validation/r_out/step1_modules/norm_mtx.bin", "wb")
writeBin(as.numeric(res_proc$count_mtx_norm), con_norm, size = 8)
close(con_norm)

# 1.2 基线扣除 + 100 轮 tanh 非线性平滑
basel <- apply(res_proc$count_mtx_norm[, which(colnames(res_proc$count_mtx_norm) %in% names(res_proc$norm_cell))], 1, median)
relat_mtx <- res_proc$count_mtx_norm - basel
smooth_list <- parallel::mclapply(1:ncol(relat_mtx), function(c_idx) {
  y <- append(0, relat_mtx[, c_idx])
  for (it in 1:100) {
    DeltaP <- c((y[2:length(y)] - y[1:(length(y) - 1)]) / 0.5, 0)
    tD <- tanh(DeltaP)
    DeltaM <- c(0, tD[2:length(y)] - tD[1:(length(y) - 1)])
    y <- y + 0.2 * DeltaM
  }
  y[2:length(y)]
}, mc.cores = 16)
smooth_mtx <- matrix(unlist(smooth_list), ncol = ncol(relat_mtx), byrow = FALSE)
con_sm <- file("/home/hxzhang/scevanpy/validation/r_out/step1_modules/smooth_mtx.bin", "wb")
writeBin(as.numeric(smooth_mtx), con_sm, size = 8)
close(con_sm)

# 1.3 vegaMC 联合分割（beta = 0.5 与 beta = 3.0）
mtx_vega_in <- cbind(res_proc$count_mtx_annot[, c(4, 1, 3)], smooth_mtx)
colnames(mtx_vega_in)[1:3] <- c("Name", "Chr", "Position")
br05 <- SCEVAN::getBreaksVegaMC(
  mtx_vega_in, res_proc$count_mtx_annot[, 3],
  sample = "mgh_b05_", beta_vega = 0.5,
  output_dir = "/home/hxzhang/scevanpy/validation/r_out/step1_modules"
)
writeLines(as.character(br05), "/home/hxzhang/scevanpy/validation/r_out/step1_modules/breaks_b05.txt")

br30 <- SCEVAN::getBreaksVegaMC(
  mtx_vega_in, res_proc$count_mtx_annot[, 3],
  sample = "mgh_b30_", beta_vega = 3.0,
  output_dir = "/home/hxzhang/scevanpy/validation/r_out/step1_modules"
)
writeLines(as.character(br30), "/home/hxzhang/scevanpy/validation/r_out/step1_modules/breaks_b30.txt")

# 1.4 肿瘤/正常二分类 + 主克隆 5 状态 EM 拷贝数判别
res_class <- SCEVAN::classifyTumorCells(
  res_proc$count_mtx_norm,
  res_proc$count_mtx_annot,
  sample = "MGH106",
  par_cores = 16,
  ground_truth = NULL,
  norm_cell_names = names(res_proc$norm_cell),
  SEGMENTATION_CLASS = TRUE,
  SMOOTH = TRUE,
  beta_vega = 0.5,
  FIXED_NORMAL_CELLS = FALSE,
  output_dir = "/home/hxzhang/scevanpy/validation/r_out/step1_modules"
)
writeLines(res_class$tum_cells, "/home/hxzhang/scevanpy/validation/r_out/step1_modules/tum_cells.txt")
cna_mat_step1 <- as.matrix(res_class$CNAmat[, -(1:3)])
con_cna <- file("/home/hxzhang/scevanpy/validation/r_out/step1_modules/cna_mat.bin", "wb")
writeBin(as.numeric(cna_mat_step1), con_cna, size = 8)
close(con_cna)

cn_clonal <- SCEVAN:::getClonalCNProfile(
  res_class, res_proc, sample = "MGH106", par_cores = 16,
  organism = "human", output_dir = "/home/hxzhang/scevanpy/validation/r_out/step1_modules"
)
write.table(
  cn_clonal,
  "/home/hxzhang/scevanpy/validation/r_out/step1_modules/clonal_cn.tsv",
  sep = "\t", row.names = FALSE, quote = FALSE
)

# 1.5 纯肿瘤预分割 + SNN 构图真值
mtx_vega_tum <- SCEVAN:::segmTumorMatrix(
  res_proc, res_class, sample = "MGH106", par_cores = 16, beta_vega = 0.5,
  output_dir = "/home/hxzhang/scevanpy/validation/r_out/step1_modules"
)
writeLines(colnames(mtx_vega_tum), "/home/hxzhang/scevanpy/validation/r_out/step1_modules/mtx_vega_cells.txt")
con_vt <- file("/home/hxzhang/scevanpy/validation/r_out/step1_modules/mtx_vega.bin", "wb")
writeBin(as.numeric(mtx_vega_tum), con_vt, size = 8)
close(con_vt)

set.seed(1)
g_snn <- scran::buildSNNGraph(mtx_vega_tum, k = 10, type = "number", d = 30)
write.table(
  igraph::as_data_frame(g_snn, what = "edges"),
  "/home/hxzhang/scevanpy/validation/r_out/step1_modules/r_snn_edges.tsv",
  sep = "\t", row.names = FALSE, quote = FALSE
)


# ==============================================================================
# 步骤 2：端到端完整 pipelineCNA 基准测试（MGH106，16 核，含完整亚克隆/DE/GSEA）
# ==============================================================================
cat("=== [步骤 2] 运行 MGH106 完整 pipelineCNA (par_cores = 16) ===\n")
t_start_c16 <- proc.time()
res_c16 <- SCEVAN::pipelineCNA(
  count_mtx,
  sample = "MGH106",
  par_cores = 16,
  SUBCLONES = TRUE,
  beta_vega = 0.5,
  ClonalCN = TRUE,
  plotTree = FALSE,
  organism = "human",
  output_dir = "/home/hxzhang/scevanpy/validation/r_out/step2_mgh106_c16"
)
t_end_c16 <- proc.time()
elapsed_mgh106_c16 <- as.numeric((t_end_c16 - t_start_c16)[["elapsed"]])
cat(sprintf("R pipelineCNA MGH106 (16 cores) elapsed: %.3f s\n", elapsed_mgh106_c16))

write.table(
  cbind(cell = rownames(res_c16), res_c16),
  "/home/hxzhang/scevanpy/validation/r_out/step2_mgh106_c16/classDf.tsv",
  sep = "\t", row.names = FALSE, quote = FALSE
)

# 导出步骤 2 产生的 diffSubcl、oncoHeat 以及同亚克隆划分下的精确 genesDE 和 fgsea 真值
e_diff <- new.env()
load("/home/hxzhang/scevanpy/validation/r_out/step2_mgh106_c16/MGH106_SubcloneDiffAnalysis.RData", envir = e_diff)
for (nm in names(e_diff$diffSubcl)) {
  write.table(
    e_diff$diffSubcl[[nm]],
    paste0("/home/hxzhang/scevanpy/validation/r_out/step1_modules/diff_", nm, ".tsv"),
    sep = "\t", row.names = FALSE, quote = FALSE
  )
}
e_oh <- new.env()
load("/home/hxzhang/scevanpy/validation/r_out/step2_mgh106_c16/MGH106PlotOncoHeat.RData", envir = e_oh)
write.table(
  e_oh$oncoHeat,
  "/home/hxzhang/scevanpy/validation/r_out/step1_modules/r_oncoheat.tsv",
  sep = "\t", quote = FALSE
)

# 导出亚克隆 1 首个特异区域的 Welch t-test 真值及全部 Reactome 通路 fgsea 真值
sub1_cells <- rownames(res_c16)[!is.na(res_c16$subclone) & res_c16$subclone == 1]
sub_other_cells <- rownames(res_c16)[!is.na(res_c16$subclone) & res_c16$subclone != 1]
first_alt <- e_diff$diffSubcl[["MGH106_subclone1"]][1, ]
idx_start <- which(res_proc$count_mtx_annot$seqnames == first_alt$Chr & res_proc$count_mtx_annot$start == first_alt$Start)
idx_end <- which(res_proc$count_mtx_annot$seqnames == first_alt$Chr & res_proc$count_mtx_annot$end == first_alt$End)
de_genes_vec <- res_proc$count_mtx_annot$gene_name[idx_start:idx_end]
de_rows <- lapply(de_genes_vec, function(g) {
  h1 <- as.numeric(res_proc$count_mtx_norm[g, sub1_cells])
  h2 <- as.numeric(res_proc$count_mtx_norm[g, sub_other_cells])
  tt <- t.test(h1, h2)
  data.frame(gene = g, fc = mean(h1) - mean(h2), p_value = tt$p.value)
})
write.table(
  do.call(rbind, de_rows),
  "/home/hxzhang/scevanpy/validation/r_out/step1_modules/r_de_first.tsv",
  sep = "\t", row.names = FALSE, quote = FALSE
)

e_sys <- new.env()
load("/home/hxzhang/scevanpy/_reference/SCEVAN/R/sysdata.rda", envir = e_sys)
rank_sub1 <- rowMeans(res_proc$count_mtx_norm[, sub1_cells]) - rowMeans(res_proc$count_mtx_norm[, sub_other_cells])
names(rank_sub1) <- rownames(res_proc$count_mtx_norm)
set.seed(1)
fg_sub1 <- fgsea::fgseaMultilevel(e_sys$pathwaysH, rank_sub1, minSize = 15, maxSize = 500, nproc = 1, nPermSimple = 10000, eps = 0)
fg_sub1$pathway <- gsub("REACTOME_", "", fg_sub1$pathway)
write.table(
  fg_sub1[, c("pathway", "size", "ES", "NES", "pval", "padj")],
  "/home/hxzhang/scevanpy/validation/r_out/step1_modules/r_fgsea_sub1.tsv",
  sep = "\t", row.names = FALSE, quote = FALSE
)


# ==============================================================================
# 步骤 3：端到端完整 pipelineCNA 单核基准测试（MGH106，par_cores = 1）
# ==============================================================================
cat("=== [步骤 3] 运行 MGH106 完整 pipelineCNA (par_cores = 1) ===\n")
t_start_c1 <- proc.time()
res_c1 <- SCEVAN::pipelineCNA(
  count_mtx,
  sample = "MGH106_c1",
  par_cores = 1,
  SUBCLONES = TRUE,
  beta_vega = 0.5,
  ClonalCN = TRUE,
  plotTree = FALSE,
  organism = "human",
  output_dir = "/home/hxzhang/scevanpy/validation/r_out/step3_mgh106_c1"
)
t_end_c1 <- proc.time()
elapsed_mgh106_c1 <- as.numeric((t_end_c1 - t_start_c1)[["elapsed"]])
cat(sprintf("R pipelineCNA MGH106 (1 core) elapsed: %.3f s\n", elapsed_mgh106_c1))


# ==============================================================================
# 步骤 4：多样本配对队列主克隆对比基准测试（HNSCC26 原发灶 vs 淋巴结转移灶，16 核）
# ==============================================================================
cat("=== [步骤 4] 运行 HNSCC26 多样本主克隆对比 (par_cores = 16) ===\n")
load("/home/hxzhang/scevanpy/_reference/HNSCC26_data.RData")
listCountMtx <- list(primary = count_mtx_prim, lymph = count_mtx_lymph)

# 注：原版 R multiSampleComparisonClonalCN 内部个别函数硬编码了 "./output"，
# 需在独立临时工作目录内运行以保持工作区整洁
old_wd <- getwd()
setwd("/home/hxzhang/scevanpy/validation/r_out/step4_hnscc26_c16")
t_start_ms <- proc.time()
res_ms <- SCEVAN::multiSampleComparisonClonalCN(
  listCountMtx,
  analysisName = "HNSCC26",
  organism = "human",
  par_cores = 16,
  plotTree = FALSE,
  output_dir = "./output"
)
t_end_ms <- proc.time()
setwd(old_wd)
elapsed_hnscc26_c16 <- as.numeric((t_end_ms - t_start_ms)[["elapsed"]])
cat(sprintf("R multiSampleComparisonClonalCN HNSCC26 (16 cores) elapsed: %.3f s\n", elapsed_hnscc26_c16))

write.table(
  cbind(cell = rownames(res_ms[[1]]$primary), res_ms[[1]]$primary),
  "/home/hxzhang/scevanpy/validation/r_out/step4_hnscc26_c16/primary_classDf.tsv",
  sep = "\t", row.names = FALSE, quote = FALSE
)
write.table(
  cbind(cell = rownames(res_ms[[1]]$lymph), res_ms[[1]]$lymph),
  "/home/hxzhang/scevanpy/validation/r_out/step4_hnscc26_c16/lymph_classDf.tsv",
  sep = "\t", row.names = FALSE, quote = FALSE
)

# 汇总并保存全部 R 端运行耗时
timings_df <- data.frame(
  benchmark = c("MGH106_16cores", "MGH106_1core", "HNSCC26_multisample_16cores"),
  r_elapsed_sec = c(elapsed_mgh106_c16, elapsed_mgh106_c1, elapsed_hnscc26_c16)
)
write.table(
  timings_df,
  "/home/hxzhang/scevanpy/validation/r_out/r_timings.tsv",
  sep = "\t", row.names = FALSE, quote = FALSE
)
cat("=== R 侧步骤 1-4 全部执行完成！ ===\n")
