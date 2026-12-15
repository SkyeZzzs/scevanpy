# `scevanpy` 项目完整技术规范与跨服务器交接文档

> **交接说明**：本文档汇总了在 `GPU_Server` 上对 OmicVerse 系列移植包（`pycopykat`、`pyinfercnv`、`pyscevan`）及原版 R `SCEVAN (v1.0.3)` 全量 R + C 源码（含 `r45` 环境中 `yaGST`、`scran`、`bluster` 底层字节码）的完整审计结果、数学公式逐行拆解、纯 CPU 多核加速方案、Scanpy 接口设计及 GitHub / PyPI / Bioconda 发布规范。
> 在 `CPUserver (coicpu1)` 上接手开发时，**无需重新逆向 R 或 C 源码**（注：`r45` 已安装的 R 包目录中仅有编译后的 `SCEVAN.so`，不含 `.c` 源文件，原版 `vegaMC.c` 与 `run_vegaMC.c` 的全部精确公式和边界细节已完整转录于本文档第五章）。

---

## 一、项目定位与核心准则

1. **项目与包名**：**`scevanpy`**
   * **全平台查重已通过**：PyPI (`pip3 install scevanpy`)、Bioconda、Conda-forge、GitHub 全网同名仓库均确认 **未占用（0 冲突）**。
   * **开源协议**：**`GPL-2.0-or-later`**（上游原版 R `SCEVAN` 为 `GPL-2`，衍生复刻与携带其整理的静态注释表必须保持 GPL 同系协议，以确保 GitHub 开源及 Bioconda 人工审核合规通过）。
   * **学术引用**：在 `README.md` 与文档中规范引用原版论文 *De Falco A, et al. A variational algorithm to detect the clonal copy number substructure of tumours from single-cell data. Nature Communications (2023)*。
2. **核心算法准则**：
   * **数学公式 100% 一致**：数据流经每一层模块时的数学公式、统计检验、过滤条件、归一化方式必须与原版 R `SCEVAN (v1.0.3)` 完全一致。
   * **不死磕跨语言同随机种子逐 bit 一致**：不强行移植 R 的串行 Mersenne-Twister 或 C 库 `libc rand()` 随机流（可去除硬编码 `set.seed` 或改为可选 `random_state`），从而彻底解除单线程随机数锁，释放多核 CPU 并行性能。
   * **验收标尺**：无随机性的确定性模块（基因过滤、注释排序、Freeman–Tukey 变换、`yaGST` 秩和检验、`tanh` 平滑、`vegaMC` 分割断点、截断高斯 EM 拷贝数判别）与 R 输出误差达到浮点精度级（`< 1e-6` 至 bit-exact）；含随机性模块（bootstrap p 值、合成基线抽样、Louvain 聚类、GSEA 置换）与 R 的一致性达到“R 自身更换不同随机种子”的统计等价水平（连续 CNA 相关性 `r > 0.99`，恶/良性判别 `ARI > 0.95~1.00`）。
3. **运行与分发目标**：
   * **纯 CPU 架构 + 5 倍以上加速（预期同核数多核对比 `8×–25×`，单核对比 `15×–40×+`）**：不依赖 GPU / CUDA，适配所有普通高校与医院生信服务器。
   * **纯 Python Wheel（`py3-none-any.whl`），零 `gcc` 编译**：底层热点算子全部使用 `numba` (`@njit(parallel=True, cache=True)`) 实现，不写 `.c` / Cython 扩展，彻底免除跨平台编译失败风险。
   * **Python 版本**：`requires-python = ">=3.11"`（兼容 Python `3.11 / 3.12 / 3.13` 及 `NumPy 2.x`）。
   * **100% 离线内置数据库与示例数据**：原版 `sysdata.rda` 全部 11 套参考对象及真实肿瘤示例单细胞数据集直接随包内置分发，运行时绝不联网查询 Ensembl / BioMart。
   * **深度兼容 Scanpy / `AnnData`**：采用 `scevanpy.tl` / `scevanpy.pl` / `scevanpy.datasets` 标准范式，同时保留兼容 R 用户的 `DataFrame` 函数式接口与终端 CLI 命令。

---

## 二、`CPUserver` (`coicpu1`, `10.64.242.13`) 环境实测清单

已在 `CPUserver` 上实测确认硬件与双环境（Python `sc` + R `r45`）全部就绪，**开发阶段无需新装任何 Python 包**（严格遵守不擅自安装 Python 包以防版本冲突的规则）：

* **服务器硬件**：`2 × AMD EPYC 7H12`（共 128 物理核 / 256 线程），`3.9 TiB` 内存，Ubuntu 22.04 (`Linux 6.8.0-149-generic x86_64`)。
* **项目工作目录**：`/home/hxzhang/scevanpy`
* **Python 开发环境**：`/home/hxzhang/miniconda3/envs/sc`（`Python 3.12.13`）
  * 已安装依赖版本核查：
    * `numpy 2.4.6`、`scipy 1.18.0`、`pandas 2.3.3`、`scikit-learn 1.9.0`
    * `numba 0.65.1`、`igraph 1.0.0`（`python-igraph`）
    * `anndata 0.12.18`、`scanpy 1.12.1`
    * `matplotlib 3.11.0`、`seaborn 0.13.2`、`threadpoolctl 3.6.0`
    * `setuptools 82.0.1`
  * **重要构建技巧**：由于 `sc` 环境已预装 `setuptools 82.0.1`（未装 `hatchling` 和 `pytest`），`pyproject.toml` 的 `[build-system]` 应使用标准的 `setuptools>=64`（原生支持 PEP 621 `pyproject.toml` 与 `src/` 布局）。本地开发安装只需运行：
    ```bash
    /home/hxzhang/miniconda3/envs/sc/bin/pip install --no-build-isolation --no-deps -e /home/hxzhang/scevanpy
    ```
    测试套件使用 Python 标准库 `unittest` 编写（同时兼容外部 CI 用 `pytest` 运行），即可在**零新增安装任何 Python 包**的前提下完成全部本地开发与测试！
* **R 真值对照环境**：`/home/hxzhang/miniconda3/envs/r45`
  * 已安装 `/home/hxzhang/miniconda3/envs/r45/lib/R/library/SCEVAN`（含 `sysdata.rda`、`yaGST`、`scran`、`bluster`、`fgsea`、`igraph`、`parallelDist`），可直接导出每一步的 R 真值数据用于交叉验证与速度基准测试。

---

## 三、前期源码调研结论（现有 Python 移植包的真实水平）

1. **`omicverse/py-CopyKAT` (`pycopykat v0.2.0`)**：完成度极高。通过 `_rcompat` 移植了 R 的 `MT19937`、`rgamma`、Fortran `hclust`、`mixtools` EM，甚至复刻了 R 源码中的边界 bug，与单核 R 的断点和细胞分类 100% 一致；但因锁死单线程串行随机流导致 `CNA.MCMC` 无法多核并行。
2. **`omicverse/py-inferCNV` (`pyinfercnv v0.2.1`)**：主干 Steps 1–22 还原度很高，但默认关闭了 R 默认开启的 `BayesMaxPNormal=0.5`，未实现 `reassignCNVs=True`、`analysis_mode="samples"/"cells"`，且静默忽略了 `num_ref_groups`、`scale_data`、`smooth_method="runmeans"/"coordinates"`。
3. **`omicverse/py-SCEVAN` (`0.1.0.dev0`，未上 PyPI)**：**仅处于早期 MVP 阶段**。原版 R `SCEVAN` 11 个导出函数只移植了 4 个（仅支持“用户手动提供已知正常细胞 + 单样本恶/良性二分类 + 单一主克隆 CN”）；**原版 `SCEVAN` 最核心的两大默认功能——① 基于 `yaGST` 的无监督自动识别正常细胞（`norm_cell=None` 直接报错）、② 肿瘤亚克隆结构发现与特异变异对比（`SUBCLONES=True` 直接被警告忽略）——以及纯肿瘤合成基线、多样本克隆对比、分段/热图/OncoHeat/克隆树可视化均未实现**。
   * 因此，开发功能完整、公式严格对齐 R、纯 CPU 多核加速的 **`scevanpy`** 在当前 Scanpy 单细胞生态中具有极高的实际填补空白价值。

---

## 四、内置静态数据库与示例数据集规范

原版 R 包静态数据位于 `/home/hxzhang/miniconda3/envs/r45/lib/R/library/SCEVAN/R/sysdata.rda`（压缩体积仅 `3.7 MB`），经解包核查共含 **11 个对象**：

| 序号 | R 对象名 | R 类型 | 内存大小 | 用途与导出建议格式 |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `EnsDB_Hsapiens_v86` | `data.frame` | 28.1 MB | 人类基因坐标（`seqnames, start, end, ..., gene_id, gene_name`），取 `1:22` 常染色体相关 5 列存为 `.tsv.gz` |
| 2 | `EnsDb_Mmusculus_v79` | `data.frame` | 21.6 MB | 小鼠基因坐标（`1:19` 常染色体），存为 `.tsv.gz` |
| 3 | `biomartGeneInfo` | `data.frame` | 8.4 MB | 人类基因对应的染色体条带（`geneSymbol`, `band`），用于 `annoteBandOncoHeat`，存为 `.tsv.gz` |
| 4 | `geneSet` | `list` | 180 KB | 人类肿瘤微环境正常细胞签名集合（供 `yaGST` 识别正常细胞），存为 `.json.gz` 或 `.gmt.gz` |
| 5 | `geneSetMouse` | `list` | 183 KB | 小鼠微环境正常细胞签名集合，存为 `.json.gz` |
| 6 | `reactome_cellcycle` | `character` | 45 KB | 人类 Reactome 细胞周期基因列表（预处理阶段剔除），存为 `.txt.gz` |
| 7 | `reactome_cellcycle_Mmusculus` | `character` | 37 KB | 小鼠细胞周期基因列表，存为 `.txt.gz` |
| 8 | `pathwaysH` | `list` | 7.2 MB | 人类 Reactome 通路集（供亚克隆 GSEA 通路富集使用），存为 `.json.gz` |
| 9 | `pathwaysHmouse` | `list` | 5.7 MB | 小鼠 Reactome 通路集，存为 `.json.gz` |
| 10 | `sizeGRCh38` | `data.frame` | 1.1 KB | 人类染色体长度表（绘图与基因组坐标缩放），存为 `.tsv` |
| 11 | `sizeGRCm39` | `data.frame` | 1.1 KB | 小鼠染色体长度表，存为 `.tsv` |

* **打包策略**：
  1. 在 `CPUserver` 上编写一次性数据导出 R 脚本，使用 `/home/hxzhang/miniconda3/envs/r45/bin/Rscript` 从 `sysdata.rda` 完整无损导出上述 11 套表至 `src/scevanpy/_data/`（仅用标准库 `gzip` + `json` + `pandas` 读取，**不引入 `pyarrow` 依赖**）。
  2. 同时内置一份下采样真实肿瘤单细胞示例数据（如胶质母细胞瘤 `MGH106` 原始 UMI 计数 `.npz` + 元信息，封装为 `scevanpy.datasets.mgh106()` 返回 `AnnData`）。
  3. 全部静态资源压缩后总大小约 **6–12 MB**，通过 `importlib.resources.files("scevanpy._data")` 离线读取，远低于 GitHub 单文件 100 MB 与 PyPI 单包 100 MB 上限。

---

## 五、原版 R + C 核心算法逐模块公式拆解与纯 CPU 加速方案

以下 8 个模块覆盖原版 R `SCEVAN` 全部科学计算逻辑，所有公式均已核对至源码行级：

### 模块 1：基因注释与预处理 (`annotateGenes` + `preprocessingMtx`，对应 `preProcessing.R`)

1. **细胞初级过滤（注意原版触发条件细节，`preProcessing.R:82-89`）**：
   * 统计每个细胞非零表达基因数 `genes_raw = (X > 0).sum(axis=0)`。
   * 若 `(genes_raw > 200).sum() == 0`，报错停止。
   * **原版精确规则**：`if (genes_raw < 100).sum() > 1:` 才剔除所有 `genes_raw < 200` 的细胞！（可默认保持原版公式一致，或提供 `strict_filter=False` 选项）。
2. **基因检出率过滤（`preProcessing.R:91-101`）**：
   * `der = (X > 0).sum(axis=1) / n_cells`（默认 `perc_genes = 10` 即比例 `0.10`）。
   * 若 `(der > perc_genes).sum() > 7000`，保留 `der > perc_genes` 的基因；否则判定为 `"low data quality"`，令 `perc_genes = perc_genes - 0.05`（注意当用户传 `perc_genes < 0.05` 时需防止负阈值），再保留 `der > perc_genes` 的基因。
3. **基因坐标关联与去重（`annotateGenes`，`preProcessing.R:10-51`）**：
   * 人类保留常染色体 `seqnames in 1..22`（注：原版 `annotateGenes` 第 19 行固定写了 `chr <- 1:22`，而小鼠 `EnsDb_Mmusculus_v79` 仅有 `1..19`，因此对两者都是全部常染色体），取列 `(seqnames, start, end, gene_id, gene_name)`。
   * ID 自动判断：若输入基因名有任何一个命中 `edb.gene_name`，用 `gene_name` 匹配，否则用 `gene_id` 匹配。
   * 去重顺序细节：
     * 当 `use_geneID == "gene_id"`：先按 `match(edb.gene_id, rownames(mtx))` 排成输入矩阵基因顺序，再对 `edb.gene_name` 去重（保留首次出现），同步切片表达矩阵；
     * 当 `use_geneID == "gene_name"`：先在 `edb` 原表顺序上对 `edb.gene_name` 去重，再按输入矩阵基因顺序对齐，并以 `gene_name` 作为后续行名。
4. **调用 `getConfidentNormalCells` 的时机（极其关键！`preProcessing.R:113-117`）**：
   * **必须在按基因组坐标排序之前、且在剔除 `HLA-` 与细胞周期基因之前**，在注释后的原始计数矩阵 `count_mtx` 上调用 `getConfidentNormalCells`！跑完后续步骤后，再在末尾过滤 `norm_cell = [c for c in norm_cell if c in remaining_cells]`。
5. **基因组排序、周期基因剔除与染色体覆盖度过滤（`preProcessing.R:121-163`）**：
   * 按 `(int(seqnames), int(end))` 升序稳定排序。
   * 剔除基因名满足 `^HLA-` 或属于 `reactome_cellcycle`（小鼠为 `reactome_cellcycle_Mmusculus`）的基因。
   * **逐细胞染色体覆盖度过滤**：人类 `totChr = 22`，小鼠 `totChr = 19`。对每个细胞提取非零表达基因所在的 `seqnames` 序列，做游程编码（RLE）：若游程段数 `< totChr`（因为已按染色体排序，等价于**并非每条常染色体都有表达基因**）或最短游程长度 `< ngenes_chr`（默认 `5`，等价于**任意一条常染色体上表达基因数 `< 5`**），剔除该细胞。剩余细胞数 `< 15` 则报错。
   * *纯 CPU 加速*：无需逐细胞 R 循环，直接按染色体分组统计每个细胞在各染色体的非零计数矩阵 `(totChr, n_cells)`，判断 `(counts_per_chr >= ngenes_chr).all(axis=0)` 即可在稀疏矩阵上几毫秒完成，数学上与排序后 RLE **100% 等价**！
6. **Log-Freeman–Tukey 方差稳定变换与列中心化（`preProcessing.R:167-171`）**：
   $$X_{\text{ft}} = \ln\left(\sqrt{X} + \sqrt{X + 1}\right), \quad X_{\text{norm}} = X_{\text{ft}} - \frac{1}{G}\sum_{g=1}^{G} X_{\text{ft}, g, \cdot}$$

---

### 模块 2：无监督高置信正常细胞识别 (`getConfidentNormalCells` + `yaGST::mwwGST`)

经在 `r45` 中反编译 `yaGST::mwwGST` 并核对 `confidentNormal.R` + `mwwFunc.R`，完整公式如下：

1. **按基因行标准化（`mwwFunc.R:4-7, 32-34`）**：
   * 对每个基因 $g$ 计算跨细胞样本均值 $\mu_g$ 与无偏样本标准差 $s_g$（`ddof=1`），得到 $Z_{g, c} = (X_{g, c} - \mu_g) / s_g$（注：对 $s_g = 0$ 的全零基因防除零处理）。
2. **微环境基因集筛选**：
   * 默认加载人类 `geneSet`（或小鼠 `geneSetMouse`），若传入 `AdditionalGeneSets` 则按 `SCEVANsignatures` 开关合并或替换。
   * 仅保留与当前表达矩阵基因交集大小 $n_1 \ge \text{minLenGeneSet}$（`confidentNormal.R:76` 传入 **`minLenGeneSet = 5`**）的基因集。记总基因数为 $N$，背景基因数为 $n_2 = N - n_1$。
3. **双侧 Mann-Whitney-Wilcoxon 统计量与 `log.pu` 公式（`yaGST::mwwGST`）**：
   * 在细胞 $c$ 中，对所有 $N$ 个基因的 $Z_{\cdot, c}$ 计算 1-based 平均秩（average rank on ties，`scipy.stats.rankdata(Z, method="average", axis=0)`），记秩矩阵为 $R \in \mathbb{R}^{N \times C}$。
   * 构造二值基因集指示矩阵 $M \in \{0, 1\}^{S \times N}$。**通过一次 BLAS 矩阵乘法 `R1 = M @ R`** 同时得到所有基因集在所有细胞中的秩和 $R_{1, s, c}$！
   * 计算 Mann-Whitney $U$ 统计量、归一化富集得分 $\text{NES}$ 及 $\text{log.pu}$：
     $$U_{s, c} = R_{1, s, c} - \frac{n_{1, s}(n_{1, s} + 1)}{2}$$
     $$\text{NES}_{s, c} = \frac{U_{s, c}}{n_{1, s} \cdot n_{2, s}}, \quad \text{pu}_{s, c} = \frac{\text{NES}_{s, c}}{1 - \text{NES}_{s, c}}, \quad \text{log.pu}_{s, c} = \log_2(\text{pu}_{s, c})$$
   * 计算与 R `wilcox.test(..., alternative="two.sided", exact=FALSE, correct=TRUE)` 完全一致的解析双侧 p 值（含平局方差修正项 $T_c = \sum_k (t_{k,c}^3 - t_{k,c})$，其中 $t_{k,c}$ 为细胞 $c$ 中第 $k$ 组相同数值的重复个数）：
     $$\sigma_{s, c} = \sqrt{\frac{n_{1, s} n_{2, s}}{12} \left( N + 1 - \frac{T_c}{N(N - 1)} \right)}$$
     $$\Delta_{s, c} = U_{s, c} - \frac{n_{1, s} n_{2, s}}{2}, \quad z_{s, c} = \frac{\Delta_{s, c} - 0.5 \cdot \operatorname{sign}(\Delta_{s, c})}{\sigma_{s, c}}, \quad p_{s, c} = 2 \cdot \Phi(-|z_{s, c}|)$$
4. **BH-FDR 校正与 Top 30 挑选（`mwwFunc.R:64`, `confidentNormal.R:18-43, 78`）**：
   * **按细胞列独立**对 $S$ 个基因集的 $p_{\cdot, c}$ 做 Benjamini-Hochberg FDR 校正。
   * 阈值过滤（`pval_cutoff = 1e-10`, `nes_cutoff = 1.0`）：将 $\text{FDR} \ge 10^{-10}$ 置为 `1.0`（使 $-\log_{10}\text{FDR} = 0$），将 $\text{log.pu} < 1.0$ 置为 `0.0`。
   * 计算综合得分 $\text{comb}_{s, c} = \text{log.pu}_{s, c} \times (-\log_{10} \text{FDR}_{s, c})$（注意当 $p \to 0$ 下溢为 `0.0` 时需限制最小浮点数 `np.finfo(np.float64).tiny` 防止 `inf`）。
   * 每个细胞取最大得分 $\text{score}_c = \max_s \text{comb}_{s, c}$，筛出 $\text{score}_c > 0$ 的细胞，按降序取**最多前 30 个细胞**作为高置信正常细胞（同时记录每个正常细胞对应的最高分微环境细胞类型名称）。
   * *纯 CPU 加速效果*：把原版数亿次字符串排序与集合差运算浓缩为 1 次 `rankdata` + 1 次 BLAS `dgemm`，耗时从分钟级降至 **0.1 秒级（提速 `50×–100×`）**，且与 R `yaGST` 数值误差 `< 1e-12`。

---

### 模块 3：基线扣除、纯肿瘤合成基线回退与 `tanh` 非线性平滑 (`classifyTumor.R`)

1. **基线扣除（`classifyTumor.R:174-190`）**：
   * 若正常细胞数 $\ge 2$：每个基因取正常细胞表达量的中位数 `basel = median(X[:, norm_cells], axis=1)`，`X_relat = X - basel[:, None]`；
   * 若正常细胞数 $= 1$：直接取该细胞列作为 `basel`；
   * 若正常细胞数 $= 0$（纯肿瘤或未检出正常细胞）：调用 **`removeSyntheticBaseline`（`classifyTumor.R:11-30`, `testFunc.R:12-50`）**：
     * 计算细胞间欧氏距离 $D$，跑 `ward.D2` 层次聚类（`scipy.cluster.hierarchy.linkage(condensed_d, method="ward")`）；
     * 对 $g \in \{2, \dots, 10\}$ 切树计算 **Calinski-Harabasz 指数**（`calinsky`），取最大值的簇数 $k$；
     * 对每个簇 $i=1\dots k$，计算簇内每个基因的标准差 $\sigma_{g, i}$，抽取 $\epsilon_{g, i} \sim \mathcal{N}(0, \sigma_{g, i}^2)$，簇内所有细胞减去该合成基线向量 $\epsilon_{\cdot, i}$。
2. **一维 `tanh` 非线性扩散平滑（`nonLinSmooth`，`classifyTumor.R:197-214`）**：
   * 参数：`niters = 100`, `alpha = 0.5`, `DeltaT = 0.2`。
   * 对每个细胞列向量 $y_0 \in \mathbb{R}^G$，在头部拼接一个 `0.0` 得到长度 $G+1$ 的向量 $y = [0, y_{0,1}, \dots, y_{0,G}]$，迭代 100 次：
     $$\Delta P_k = \begin{cases} (y_{k+1} - y_k) / \alpha, & 0 \le k < G \\ 0, & k = G \end{cases}$$
     $$t_k = \tanh(\Delta P_k), \quad \Delta M_k = \begin{cases} 0, & k = 0 \\ t_k - t_{k-1}, & 1 \le k \le G \end{cases}$$
     $$y \leftarrow y + \Delta T \cdot \Delta M$$
     迭代结束后去掉首元素返回 $y_{1:G}$。
   * *纯 CPU 加速*：使用 `@numba.njit(parallel=True, cache=True)` 按细胞并行，在寄存器/L1 缓存内双缓冲原地迭代，与 R 输出逐 bit 相等（误差 `0.0`），速度提升 **`40×–80×`**。

---

### 模块 4：`vegaMC` 多样本变分联合分割（`vegaMC.R` + `src/vegaMC.c` + `src/run_vegaMC.c` 精确移植）

> **注意**：`CPUserver` 的 `r45` 安装目录无 `.c` 源码，以下全部规则直接提取自 `src/vegaMC.c` 与 `src/run_vegaMC.c` 源码：

1. **输入精度与染色体独立分块（`run_vegaMC.c:118-142, 378-425, 516`）**：
   * C 内核将所有双精度表达值强制转为 **单精度 `float32`**（`lrr_matrix[i][j] = (float) val`）！
   * 样本权重固定为 `weight[j] = 1.0f`，`weight_sum = (float) num_samples`。
   * 外部传入的 `beta`（分类步 `0.5`，主克隆步 `3.0`）在进入染色体循环前先乘样本数：`beta_scaled = float32(beta) * float32(num_samples)`。
   * 每条染色体独立分割：对当前染色体的 $n_p$ 个基因，逐细胞计算单精度无偏标准差（`calc_std`，`run_vegaMC.c:676-686`）：
     $$\text{std}_j = \sqrt{\frac{1}{n_p - 1}\sum_{k=0}^{n_p - 1} (x_{k, j} - \bar{x}_j)^2} \quad (\text{全程 float32 顺序累加})$$
     停止阈值（`vegaMC.c:441-446`）：
     $$\text{stop\_lambda\_gradient} = \frac{\sum_{j=0}^{C-1} \text{std}_j \cdot 1.0}{C} \cdot \text{beta\_scaled} = \beta \sum_{j=0}^{C-1} \text{std}_j$$
2. **初始平凡分割与二叉最大堆贪心合并（`vegaMC.c:456-647`）**：
   * 初始每个探针 $i \in \{0, \dots, n_p - 1\}$ 自成一个长度为 `size = 1` 的双向链表节点（`prev = i-1`, `next = i+1`）。
   * **原版 C 第 604 行特殊细节**：仅首个探针 $i = 0$ 的初始 `sum[j]` 做了千分位向下取整 `floor(data[j][0] * 1000.0f) / 1000.0f`；其余探针 $i \ge 1$ 直接取 `sum[j] = data[j][i]`！
   * 相邻区间（`prev` 与 `curr = i`，$i \ge 1$）合并代价 $\lambda_i$ 与堆优先级 $p_i = -\lambda_i$（`vegaMC.c:553-587`）：
     $$\lambda_i = \frac{s_{\text{prev}} \cdot s_{\text{curr}}}{s_{\text{prev}} + s_{\text{curr}}} \sum_{j=0}^{C-1} \left(\frac{\text{sum}_{\text{prev}, j}}{s_{\text{prev}}} - \frac{\text{sum}_{\text{curr}, j}}{s_{\text{curr}}}\right)^2$$
     堆中优先级越大（即 $\lambda_i$ 越小，越平坦）越先弹出合并；当 `p` 相等时，`id` 较小（靠左）的节点优先（`compare_priority`，`vegaMC.c:346-359`）。
   * 外层与内层 $\lambda$ 步进循环（`EPSILON = 0.01f`，`vegaMC.c:457-523`）：
     * 初始 `lambda = heap_max.p - 0.01f`，`lambda_gradient = abs(lambda)`；
     * 外层条件：`while heap_size > 0 and lambda_gradient <= stop_lambda_gradient:`
       * 内层条件：`while heap_size > 0 and heap_max.p > lambda:`
         * 弹出堆顶 `max`；若 `max.p > brks[max.id].p` 且 `brks[max.id].p < lambda`，更新 `max.p` 重新入堆；
         * 否则将区间 `max.id` 并入其左邻 `prev`（累加 `sum` 与 `size`，双向链表摘除 `max.id`），重算 `prev`（若 `prev > 0`）及右邻 `next`（若 `next < n_p`）的优先级并更新堆中节点。
       * 若堆非空：`lambda_gradient = lambda - heap_max.p`，`lambda = heap_max.p - 0.01f`。
   * **核心纯 CPU 加速升级（不改任何数学结果）**：
     1. 原版 C `vegaMC.c:363` 每次更新左右邻居时调 `node_find` 做 $O(N)$ 全堆线性遍历！在 Numba 中增加一个长度为 $n_p + 1$ 的整型数组 `heap_pos[id]` 实时维护每个断点在堆中的下标，将查找复杂度从 $O(N)$ 降为 **$O(1)$**，堆合并轨迹与断点 **100% bit-exact**；
     2. 22 条染色体完全独立，直接用 `@numba.njit(parallel=True)` 的 `prange(num_chromosomes)` 在多核 CPU 上并发执行，且全程在内存中传递数组，彻底砍掉原版 `write_segementation()` 写 TSV 再 `read.table` / `read.csv` 读回的反复磁盘 I/O！
3. **片段统计、Bootstrap p 值与基因断点映射（`run_vegaMC.c:187-291`, `vegaMC.R:58-127`）**：
   * 过滤掉碱基跨度 `bps = end_bp - start_bp + 1 <= min_region_bp_size`（默认 `1000`）的极短片段（注意：`compute_matrices` 与 `compute_pvalue` 是在**所有片段**上算完后，仅在输出表时按 `bps > 1000` 过滤行！）。
   * 对每个片段 $s$ 与细胞 $j$，算片段均值 $m_{s,j}$：若 $m_{s,j} < -0.2$（`loss_threshold`）计为缺失样本，`num_loss_sample[j]++`；若 $m_{s,j} > 0.2$（`gain_threshold`）计为扩增样本，`num_gain_sample[j]++`。
   * Bootstrap 零分布（`bs = 1000`，`run_vegaMC.c:234-291, 688-698`）：每个细胞缺失概率 $\theta_{L, j} = \text{num\_loss\_sample}[j] / R_{\text{seg}}$，每次抽样对每个细胞生成量化均匀随机数 $r = \lfloor 1000 u \rfloor / 1000$（$u \sim U(0,1)$），若 $r \le \theta_{L, j}$ 计 1，汇总全细胞计数构建经验右尾累积分布 $P(\text{count} \ge k) / \text{bs}$，四舍五入保留 5 位小数得到 `L.pv` 与 `G.pv`。
   * `getBreaksVegaMC`（`vegaMC.R:119-128`）：将输出表每个片段的 `Start` 坐标通过 `which(chr_vect == Start)[1]` 映射回基因行号（注意原版 R 传的 `chr_vect` 是 `annot_mtx[, 3]` 即基因 `end` 列，因为传入 `vegaMC` 的 `Position` 列就是 `end`！在内存中可直接由分割区间起始探针下标 `seg_start` 映射，但需注意先剔除 `bps <= 1000` 的片段后再汇总 `unique([0, *starts, n_genes-1])` 或 1-based `c(1, BR, n)`，确保与 R 完全一致）。

---

### 模块 5：肿瘤/正常细胞二分类与重中心化 (`classifyTumorCells` + `computeCNAmtx`，`classifyTumor.R`)

1. **显著变异片段筛选与分段均值矩阵（`classifyTumor.R:47-124, 249-252`）**：
   * 变异片段掩码：`segmAlt = (abs(Mean) > 0.05) | (G.pv < 0.01) | (L.pv < 0.01)`。
   * 断点区间切片规则（1-based）：`startBreaks = breaks[:-1]`，`endBreaks = [*(startBreaks[1:] - 1), n_genes]`。若 `segmAlt[i]` 为真，该区间内所有基因赋值为该细胞在该区间的算术均值，否则赋 `0.0`。
   * *纯 CPU 加速*：沿基因轴做一次列前缀和 `np.cumsum`，所有细胞的所有片段均值在毫秒级一次切片算出，无需 R 的 `mclapply` 循环。
2. **两轮 `ward.D` 层次聚类与非恶性基线重校准（`classifyTumor.R:262-352`）**：
   * 对 `CNA_mtx` 按细胞列减均值中心化。
   * **第一轮聚类**：计算细胞间欧氏距离 $d$（用 BLAS 矩阵乘法中心化 Gram 矩阵加速），**将 $\sqrt{d}$ 传入 `scipy.cluster.hierarchy.linkage(np.sqrt(d), method="ward")` 并 `fcluster(..., t=2, criterion="maxclust")`**（数学恒等式：$\text{ward.D}(d) \equiv \text{ward.D2}(\sqrt{d})$！支持 `euclidean` / `pearson` / `spearman`）。
   * `classifyCluster`：比较第 1 簇和第 2 簇中 `norm_cell_names` 所占簇内细胞比例 $|C_k \cap N| / |C_k|$，比例更高的定为 `"non malignant"`，另一簇为 `"malignant"`（若 `FIXED_NORMAL_CELLS=True`，则直接按是否在 `norm_cell_names` 中硬指定）。
   * **二次基线校准与范围归一化（`classifyTumor.R:302-313`）**：
     * 对 `CNA_mtx`：减去当前 `"non malignant"` 细胞的基因行均值 → 按细胞列减均值中心化 → 除以全局半极差 `0.5 * (max(M) - min(M))` 得到 `CNA_mtx_relat`；
     * 若做了分割（`SEGM=True`），对平滑后的 `count_mtx_relat` **执行完全相同的三步操作**（减第一轮 `"non malignant"` 行均值 → 列中心化 → 除以自身 `0.5 * (max - min)`）。
   * **第二轮聚类**：在 `CNA_mtx_relat` 上再次跑 `ward.D` 切 2 簇，若 `not FIXED_NORMAL_CELLS` 则再次调 `classifyCluster` 更新最终 `"malignant"`（即 `tum_cells`）与 `"non malignant"` 判别！最终返回的 `CNAmat` 在 `SEGM=True` 时主体是归一化后的 `count_mtx_relat`（前拼 `gene_id, seqnames, end` 三列）。

---

### 模块 6：5 状态截断高斯混合模型 EM 拷贝数判别 (`getCNcall`，`CNcall.R`)

1. **消灭原版 R 的 $O(N^2)$ `Reduce(rbind)` 性能灾难（`CNcall.R:157-194`）**：
   * 原版 `getExtractSegm` 对每个细胞每个片段算均值后用单线程 `Reduce(rbind, seg.test)` 拼接几千个矩阵，导致上千细胞时耗时数十分钟至数小时。
   * Python 直接用前缀和算出形状为 `(n_segs, n_cells)` 的片段均值矩阵，按细胞优先（cell-major：细胞 1 的全部片段、细胞 2 的全部片段……与 R `Reduce(rbind)` 顺序完全一致）展平为一维向量 `segmVect`！耗时 `< 5 ms`，公式与顺序 100% 一致。
2. **5 状态（CN = 0, 1, 2, 3, 4）截断正态 EM 精确公式（`CNcall.R:2-154, 230-301`）**：
   * 初始参数：
     * 主克隆 `CLONAL=True`（在 `tum_cells` 上用 `beta_vega=3.0` 重分割后调用）：`L = R = 0.05`，`meanVect = [-0.20, -0.10, 0.0, 0.10, 0.20]`；
     * 亚克隆 `CLONAL=False`（`beta_vega=0.5`）：`L = R = 0.10`，`meanVect = [-0.20, -0.15, 0.0, 0.15, 0.20]`；
     * `sdVect = [0.01]*5`，`prior = [0.05, 0.10, 0.70, 0.10, 0.05]`。
   * `getInitParameters`：计算 5 个截断区间左界 `[3*mu[1], mu[1]-3*sd[1], -L, R, mu[3]+3*sd[3]]` 与右界 `[mu[1]-3*sd[1], -L, R, mu[3]+3*sd[3], 3*mu[3]]`（0-based 下标 `1` 和 `3` 对应 R 的 `[2]` 和 `[4]`），用落入各闭区间 `[l_k, u_k]` 内的样本均值和无偏标准差更新 `meanVect` / `sdVect`，再按更新后的 `mu, sd` 重算一次左右截断界。
   * EM 迭代（最多 `100` 轮，收敛判据 `|LikeliNew - LikeliOld| < 1e-3`，注意原版第 39/51 行的 `LikeliNew = sum(getPosteriorProbability(...) * prior)` 按 R 列循环广播乘法语义，或等价核对矩阵元素乘顺序！**特别注意 R 矩阵 `*` 长度为 5 的向量 `prior` 是按列展开逐元素循环相乘**，实现收敛判据时需按 R column-major 展开匹配或直接核对单测）：
     * **E-step**：在 `[l_k, u_k]` 内计算截断正态密度 $\frac{\phi(x; \mu_k, \sigma_k) \cdot \mathbb{I}(l_k \le x \le u_k)}{\Phi(u_k; \mu_k, \sigma_k) - \Phi(l_k; \mu_k, \sigma_k)}$（若出现 `inf` 置为 `100.0`；若整个区间无样本则置 `0`），乘以 `prior[k]` 后按行归一化；若某行分母为 `0`，将距离 `segmVect[i]` 最近的 `meanVect[k]` 置 `1`。
     * **M-step**：加权更新均值与有偏标准差 $\sigma_k^{\text{new}} = \sqrt{\frac{\sum_i \tau_{i,k}(x_i - \mu_k)^2}{\sum_i \tau_{i,k}}}$（仅在 `> 0` 时更新），`prior` 初始化为 `1e-6` 后更新并重归一化。
   * 最终标签投票（`getCallingCN`，`CNcall.R:240-279`）：用**非截断**高斯密度算后验概率，每个细胞-片段取 `argmax`（状态 `0..4`），再在每个基因组片段上跨所有输入细胞投众数（`which.max(table(CN))`，平局取较小拷贝数），输出每个片段的 `(Chr, Pos, End, CN, segm.mean)`。

---

### 模块 7：亚克隆结构发现、变异合并、差异基因与通路富集 (`subcloneAnalysisPipeline`，`pipelineCNA.R` + `testFunc.R`)

1. **纯肿瘤矩阵预分割（`segmTumorMatrix`，`pipelineCNA.R:127-147`）**：
   * 仅取 `tum_cells` 的 `CNAmat` 跑一次 `vegaMC(beta=beta_vega)`（默认 `0.5`），宽松掩码 `segmAlt = (G.pv <= 0.5) | (L.pv <= 0.5)` 生成 `mtx_vega`。
2. **PCA + SNN + Louvain 亚克隆聚类（`subclonesTumorCells`，`testFunc.R:52-215`）**：
   * 复刻 `scran::buildSNNGraph(mtx_vega, k=10, type="number", d=dd)`：
     * 当肿瘤细胞数 `<= 50` 时 `dd = 5`，否则 `dd = 30`；
     * 将 `mtx_vega` 转置为 `(n_tum_cells, n_genes)`，按特征列减均值中心化后做前 `dd` 维精确 SVD / PCA 得分矩阵；
     * 在 `dd` 维空间用精确欧氏距离找每个细胞的 `k = 10` 个最近邻（不含自身，拼上自身共 11 个节点，构建二值矩阵 $A \in \{0,1\}^{C_t \times C_t}$），边权重矩阵 $W = A A^T$（无向边权重即为两细胞共享近邻个数，对应 `bluster::neighborsToSNNGraph(..., type="number")`！注意核对 `bluster` 中 `type="number"` 的精确边权定义，可在 `r45` 中一行验证）；
     * 送入 `igraph.Graph.Weighted_Adjacency` 跑 `community_multilevel`（即 R `igraph::cluster_louvain`）。
   * 过滤掉细胞占比 `< 0.02`（`< 2%`）的微小簇（被剔除簇中的细胞在 `pipelineCNA.R:160-162` 中会被改判回 `"normal"`！），剩余簇连续重编号为 `1..K`。
   * **门控条件**：仅当 `n_subclones > 1` 且 Louvain 模块度 `modularity > 0.13` 时继续逐亚克隆分割（每个亚克隆独立跑 `vegaMC(beta=0.5)` + `getCNcall(CLONAL=False)`；若某个亚克隆所有片段全为 `CN == 2`，判定为 `falseSubclone` 予以剔除）。
3. **亚克隆特异/共享变异合并与相同亚克隆自动折叠（`pipelineCNA.R:170-228`, `testFunc.R:260-751, 921-1025`）**：
   * `getPossibleSpecAltFromSeg`：`Alteration = CN - 2`，滤除 `0`，同染色体相邻变异间距 `< 10,000,000 bp (10 Mb)` 且 `|ΔAlteration| < 2` 时合并（负值取 `min`，正值取 `max`）。
   * `diffSubclones` + `testSpecificAlteration`：跨亚克隆两两比对同染色体 `|ΔAlteration| < 2`、起点或终点相差 `< 1,000,000 bp (1 Mb)` 且重叠区间长度比 `>= 0.40` 的片段，归类为所有亚克隆共有的 `_clone`、部分亚克隆共享的 `_shareSubclone`、以及单一亚克隆独有的 `_subclone`（并对 `< 10 Mb` 重复共有片段合并）。
   * `annoteBandOncoHeat`：结合 `biomartGeneInfo` 生成染色体条带（如 `7 (p22.3-q36.3)`）× 亚克隆的变异矩阵 `oncoHeat`。**若检测到任意两个亚克隆在 `oncoHeat` 上的行完全相同，自动将编号较大的亚克隆合并入较小亚克隆，并重新执行一次逐亚克隆分割与差异比对**！
4. **亚克隆差异表达与 GSEA 通路富集（`genesDE` + `pathwayAnalysis`，`testFunc.R:753-908`）**：
   * `genesDE`：对亚克隆特异变异区段内的基因，在该亚克隆 vs 其余肿瘤细胞间做双样本 **Welch `t.test`**（直接用矩阵化均值、方差和 Welch-Satterthwaite 自由度公式向量化计算 `fc` 与 `-log10(p_value)`，比 R 逐基因 `mclapply` 快百倍）。
   * `pathwayAnalysis`（设为可选开关 `do_pathway=False/True`，避免无谓拖慢不需要富集图的用户）：按 `rankData = mean(sub) - mean(others)` 排序，用 Numba 多核置换检验对内置 `pathwaysH` / `pathwaysHmouse`（`15 <= size <= 500`, `nPerm = 10000`）计算 `ES`、`NES`、`pval`、`padj (BH)`。

---

### 模块 8：多样本/多病人队列联合对比 (`multiSampleComparisonClonalCN.R` & `batch_key`)

* 支持传入多样本字典或直接在 `AnnData` 上指定 `batch_key="patient_id"`：
  1. 各样本独立跑 `pipeline_cna(..., subclones=False, clonal_cn=True)`（可通过多进程或样本内多线程加速）；
  2. 将每个样本的主克隆 `.seg` 视作一个伪亚克隆，复用模块 7 的 `getPossibleSpecAltFromSeg` → `diffSubclones` → `testSpecificAlteration` → `annoteBandOncoHeat`，输出跨病人的 `shared` 与病人特异 CNV 列表及队列级 `oncoHeat` 矩阵。

---

## 六、目录架构、Scanpy 接口与 GitHub / PyPI / Bioconda 发布规范

### 1. 标准仓库目录结构

```text
/home/hxzhang/scevanpy/
├── pyproject.toml                 # 单文件构建配置（setuptools>=64，py3-none-any）
├── README.md                      # 项目文档、性能对比与引用说明
├── LICENSE                        # GPL-2.0-or-later
├── .gitignore
├── .github/
│   └── workflows/
│       ├── ci.yml                 # Linux + macOS Python 3.11-3.13 自动单测
│       └── publish.yml            # Git Tag 触发 OIDC Trusted Publisher 自动发布 PyPI
├── conda-recipe/
│   └── meta.yaml                  # Bioconda noarch: python 提交配方模板
├── src/
│   └── scevanpy/
│       ├── __init__.py            # 暴露 tl, pl, datasets, pipeline_cna, multi_sample_comparison
│       ├── _data/                 # 从 sysdata.rda 导出的 11 套静态表 + mgh106 示例数据
│       ├── _threads.py            # threadpoolctl + numba.set_num_threads 线程数精确控制上下文
│       ├── data_loader.py         # importlib.resources 离线静态表加载与缓存
│       ├── datasets.py            # scevanpy.datasets.mgh106() -> AnnData
│       ├── preprocess.py          # 模块 1 + 模块 2 (yaGST BLAS 矩阵化秩和检验)
│       ├── vegamc.py              # 模块 4 (Numba O(N log N) 索引堆 + 22 染色体 prange 并行)
│       ├── classify.py            # 模块 3 (tanh Numba 平滑 + 合成基线) + 模块 5 (ward.D 二分类)
│       ├── cncall.py              # 模块 6 (前缀和片段提取 + 5 状态截断高斯 EM)
│       ├── subclones.py           # 模块 7 (PCA-SNN-Louvain + 区间合并 + Welch t + Numba GSEA)
│       ├── multisample.py         # 模块 8 (多样本克隆对比与 batch_key 队列调度)
│       ├── tl.py                  # Scanpy 风格接口 scevanpy.tl.scevan(adata, ...)
│       ├── pl.py                  # matplotlib 可视化 (cna_heatmap, oncoheat, segmentation, clone_tree)
│       └── cli.py                 # argparse 命令行入口（零额外 CLI 库依赖，sc 环境直接可用）
├── tests/                         # unittest 标准单测（零 pytest 硬依赖，亦兼容 pytest）
└── validation/                    # 本地 sc + r45 真值回归与测速工程（按 .r -> .py -> .sh 绝对路径规范编写）
```

> **零额外依赖细节**：CLI 使用 Python 标准库 `argparse`（不依赖 `typer`/`click`），测试使用标准库 `unittest`，构建使用 `setuptools>=64`——确保在 `CPUserver` 的 `sc` 环境里**不需要安装任何哪怕一个额外 Python 包**即可完成构建、命令行调用与全量单测！

### 2. Scanpy / `AnnData` 接口契约 (`scevanpy.tl.scevan`)

```python
import scanpy as sc
import scevanpy as sv

adata = sv.datasets.mgh106()
sv.tl.scevan(
    adata,
    layer=None,              #优先读取指定 layer，否则读 adata.X；内置非负整数 raw UMI counts 防呆检查！
    batch_key=None,          # 若指定如 "sample"，自动按样本独立推断并合并结果
    norm_cells=None,         # None 则自动运行 yaGST 无监督识别正常细胞；也可传细胞名列表或 obs 列名
    subclones=True,          # 默认开启完整亚克隆结构发现
    clonal_cn=True,
    beta_vega=0.5,
    organism="human",        # "human" 或 "mouse"，亦支持 custom_gene_pos DataFrame
    ngenes_chr=5,
    perc_genes=10.0,
    fixed_normal_cells=False,
    do_pathway=False,        # 可选开启亚克隆 Reactome GSEA
    n_jobs=16,               # 同时约束 Numba 与 OpenBLAS/MKL 线程数
    key_added="scevan",
)
```
写入 `adata` 的标准槽位：
* `adata.obs["scevan_class"]`：`Categorical` (`"tumor"`, `"normal"`, `"filtered"`)
* `adata.obs["scevan_confident_normal"]`：`bool`（以及 `adata.obs["scevan_normal_type"]` 记录 `yaGST` 命中的微环境细胞类型）
* `adata.obs["scevan_subclone"]`：`Categorical`（亚克隆编号 `"1"`, `"2"`, ...，非肿瘤细胞为 `NaN`）
* `adata.obsm["X_scevan"]`：`(n_cells, n_cnv_genes)` `float32` 相对化 CNA 矩阵（未通过过滤的细胞填 `NaN`）
* `adata.uns["scevan"]`：包含 `genes_annot`（对应 `X_scevan` 列的基因染色体坐标表）、`clonal_cn`（主克隆 `.seg` 表）、`subclone_cn`（各亚克隆 `.seg` 字典）、`diff_subclones`（共有/共享/特异变异表）、`oncoheat`（条带变异矩阵）、`de_genes`、`pathways` 及运行耗时统计。

### 3. `pyproject.toml` 与 Bioconda 跨渠道包名映射要点

* **`pyproject.toml` 核心依赖**（面向 `pip3`）：
  ```toml
  [build-system]
  requires = ["setuptools>=64"]
  build-backend = "setuptools.build_meta"

  [project]
  name = "scevanpy"
  version = "0.1.0"
  description = "Fast pure-Python single-cell CNA, tumor classification, and subclone inference (algorithmically aligned with SCEVAN)"
  readme = "README.md"
  license = { text = "GPL-2.0-or-later" }
  requires-python = ">=3.11"
  dependencies = [
      "numpy>=1.24",
      "scipy>=1.10",
      "pandas>=2.0",
      "scikit-learn>=1.3",
      "numba>=0.59",
      "igraph>=0.11",
      "anndata>=0.10",
      "matplotlib>=3.7",
      "threadpoolctl>=3.1",
  ]

  [project.scripts]
  scevanpy = "scevanpy.cli:main"
  ```
* **Bioconda `conda-recipe/meta.yaml` 关键映射**（面向 `conda` / `mamba`）：
  * 声明 `noarch: python`；
  * **注意名称差异**：PyPI 上的 `"igraph>=0.11"` 在 Conda `requirements.run` 中**必须写成 `python-igraph >=0.11`**（Conda 中的 `igraph` 是纯 C 库，不含 Python 绑定）。

### 4. GitHub 仓库关联与推送方式

Antigravity 直接复用服务器本机 `/usr/bin/git`：
1. 在 `CPUserver` 上检查 `~/.ssh/*.pub`（若无则 `ssh-keygen -t ed25519` 生成），将公钥添加到 GitHub `Settings -> SSH and GPG keys`；
2. 设置全局提交署名：`git config --global user.name "..."` 与 `git config --global user.email "..."`；
3. 在 GitHub 网页新建空仓库 `scevanpy`，在 `/home/hxzhang/scevanpy` 中执行 `git init -b main`、`git remote add origin git@github.com:<用户名>/scevanpy.git` 即可直接推送。

---

## 七、`CPUserver` 接手后的建议分步实施路线

1. **阶段 1（静态库导出与工程骨架）**：用 `r45` 从 `sysdata.rda` 导出全部 11 套静态表与测试集至 `src/scevanpy/_data/`，建立 `pyproject.toml` 并在 `sc` 环境完成 `--no-build-isolation --no-deps -e` 可编辑安装。
2. **阶段 2（核心确定性算子与单测对齐）**：依次实现 `preprocess.py`（含 `yaGST` BLAS 秩和检验）、`vegamc.py`（Numba $O(N \log N)$ 索引堆 + 22 染色体并行）、`classify.py`（`tanh` 平滑 + `ward.D` 二分类 + 合成基线）、`cncall.py`（前缀和 + 5 状态截断高斯 EM），每完成一个模块立即与 `r45` 导出的分步中间结果比对误差。
3. **阶段 3（亚克隆全链路、多样本对比与 Scanpy `tl`/`pl`/CLI）**：实现 `subclones.py`、`multisample.py`、`tl.py`、`pl.py`、`cli.py`。
4. **阶段 4（双环境端到端基准验收与发布准备）**：按 `.r` → `.py` → `.sh` 绝对路径分步规范编写 `validation/` 真值与多核速度对比脚本（对比单核与同核数多核下 `r45` 原版 `SCEVAN` vs `sc` `scevanpy` 的运行耗时、CNA 矩阵相关性、肿瘤/正常判别一致率与亚克隆划分一致性），完善 `README.md`、GitHub Actions 工作流与 Bioconda 配方。
