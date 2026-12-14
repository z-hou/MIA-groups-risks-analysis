# AGENT.MD：用因果树自动发现 ACSEmployment 上 MIA 泄露最大的子群体（初步验证，online RMIA 版）

> 定位：proof-of-concept。目标是用最少的实现验证"因果树能否在不预设子群体、不需要因果图的情况下，找到比预定义子群体泄露更大且稳定的子群体"。不追求完整论文实验。
> 攻击方法：**online RMIA**（Zarifzadeh et al., ICML 2024, "Low-Cost High-Power Membership Inference Attacks"）。LiRA 仅作可选交叉验证。

---

## 1. 研究问题与假设

**问题**：成员推断攻击（MIA）的泄露在人群中不均匀。现有工作通常预先定义子群体（如 性别×种族）再逐一测量，容易漏掉交叉群体，也容易在小群体上高估风险（Kulynych et al.）。

**核心思路**：把"样本是否在训练集中"当成一个**随机化处理（treatment）**，把 RMIA 对该样本给出的成员分数当成**结果（outcome）**。
- 处理 T ∈ {0,1}：样本是否被选入某个模型的训练集（通过 shadow/reference 模型随机抽样实现，等价于随机对照实验，倾向得分已知 = 0.5）
- 结果 Y：以该模型为目标模型时，样本的 online RMIA 分数 Score_RMIA(x; θ)（定义见第 4 节）
- 个体成员效应 τ(x) = E[Y | T=1, X=x] − E[Y | T=0, X=x]，即"被训练"使 RMIA 分数提高多少，也就是该样本的泄露量
- 因果树按人口学属性 X 划分，使叶内 τ 差异最大 → 叶子即"高泄露子群体"

因为 T 是我们自己随机分配的，识别 τ(x) **不需要因果图**，也没有混杂问题。

**假设**
- H1：因果树找到的 top 叶子的 RMIA 泄露（AUC、TPR@低 FPR）显著高于预定义子群体基线中最差的组。
- H2：在不同随机种子下，top 叶子的定义（划分规则/成员）基本稳定。
- H3（对照）：打乱 T 后，因果树不应找到显著异质性（排除"树自己造出来的"假象）。

---

## 2. 数据

- 数据集：folktables `ACSEmployment`，加州（CA），2018 年，1-Year，person survey
- 标签：ESR（是否就业，二分类）
- 模型输入特征（folktables 默认全部 16 个）：AGEP, SCHL, MAR, RELP, DIS, ESP, CIT, MIG, MIL, ANC, NATIVITY, DEAR, DEYE, DREM, SEX, RAC1P
- 子群体划分属性 X_g（因果树只能用这些切分，保证结果可解释）：
  - AGEP（年龄，可分箱或连续）、SEX、RAC1P、MAR、SCHL（教育）、DIS（残疾）、NATIVITY / CIT
- 预处理：类别变量 one-hot（喂给模型），连续变量标准化；X_g 保留原始编码供树使用

**数据切分（初步验证规模）**
- 实验池 D：随机抽 N_pool = 40,000，用于随机化训练（每个模型从中按 0.5 抽训练集）
- 总体样本集 Z：另抽 N_z = 5,000，**不进入任何模型的训练集**，只用作 RMIA 的总体参照样本 z
- 每个样本有唯一 id，后续分析以 id 为单位
- 与现有项目约定对齐：如果项目里已有 `data/<Dataset>/data.npz`（member / nonmember / ref0 / ref1 / calibration 切分），可按同样格式另存为 `data/ACSEmployment/data.npz`，Z 对应 calibration/population 切分；但本实验的核心是下面的随机掩码矩阵

---

## 3. 模型训练（shadow / reference 模型 = 随机实验）

- 训练 K 个模型（初步验证 K = 64，算力紧张可降到 32）
- 对每个模型 k，每个池内样本 i 独立以 0.5 概率入选训练集：T_ik ~ Bernoulli(0.5)，保存掩码矩阵 `in_mask[K, N_pool]`
  - 这同时满足 online RMIA 的要求：对任一样本 x，参考模型中约一半是 IN、一半是 OUT
- 模型：2 层 MLP（如 256-256，ReLU），足够过拟合以产生可测的泄露；不加正则化/早停（或固定 epoch）。备选：XGBoost（较深树）作为第二种模型族
- 记录每个模型的 train/test 准确率，确认存在泛化差（否则泄露信号太弱）
- 划分模型：K_fit = 56 个用于构造结果变量和拟合因果树；K_eval = 8 个**不参与因果树拟合**，只作为独立目标模型做最终评估（见第 6 节）

输出：`probs[K, N_pool + N_z]`（真实标签上的概率 Pr(x|θ_k) = p_k(y|x)）、`in_mask[K, N_pool]`

---

## 4. online RMIA 打分（结果变量）

**4.1 基本量**
- Pr(x | θ) = 模型 θ 对 x 真实标签的 softmax 概率（二分类即 p_y；可选温度缩放，初步不做）
- Pr(x) = 参考模型上的平均：Pr(x) = mean_{r ∈ R} Pr(x | θ_r)
  - online：R 包含 x 的 IN 和 OUT 模型（我们的随机掩码天然近似各半；可选择强制取相同数量的 IN/OUT 以严格平衡）
- 似然比：LR_θ(x, z) = [Pr(x|θ) / Pr(x)] / [Pr(z|θ) / Pr(z)]
- RMIA 分数：Score(x; θ) = Pr_{z ∈ Z} [ LR_θ(x, z) ≥ γ ]，即 x 相对于总体样本"支配"的比例，取值 [0,1]
  - γ 固定取 1

**4.2 在本框架中的具体做法（每个 (i, k)）**
- 目标模型 = θ_k（k ∈ K_fit）
- 参考模型 R_k = K_fit 中除 k 以外的所有模型（leave-one-out，避免目标模型参与 Pr(x) 的估计）
- 对 x_i 和每个 z ∈ Z 都用 R_k 计算 Pr(·)
- Y_ik = Score(x_i; θ_k)
- 计算技巧：对固定 k，先算所有 z 的比值 r_z = Pr(z|θ_k)/Pr(z) 并排序，则 Score(x_i; θ_k) = #{z : r_z ≤ r_{x_i}/γ} / |Z|，用 `np.searchsorted` 即可，复杂度 O((N_pool + N_z) log N_z) 每个模型
- 计算 Pr(x) 的 leave-one-out 平均：先算全体 K_fit 的和，再减去模型 k 自身，代价很小

**4.3 个体成员效应**
- τ̂_i = mean_k(Y_ik | T_ik=1) − mean_k(Y_ik | T_ik=0)，k ∈ K_fit
- 由于 RMIA 分数已经相对总体样本校准且有界于 [0,1]，不同难度样本的尺度差异比 LiRA 的原始 logit 小，**主结果直接用 τ̂_i**，不做额外标准化
- 辅助量：每个样本的 RMIA 单样本 AUC（以该样本在 K_fit 个模型上的 IN/OUT 分数区分），作为 τ̂_i 的稳健性检查

**4.4（可选）LiRA 交叉验证**
- φ_ik = log(p_y / (1 − p_y))，用相同模型和掩码计算 online LiRA，重复第 5、6 节，检查 top 叶子是否一致

---

## 5. 因果树设定

**方案 A（主方案，最简单）：两阶段 honest 回归树**
1. 用第 4 节得到每个样本的 τ̂_i（每个样本在 K_fit 个随机实验中既当过处理组也当过对照组，τ̂_i 是 τ(x_i) 的近似无偏估计）
2. 按样本把池子随机分成两半：S_split（找切分）和 S_est（估计叶子效应），即 honest 估计
3. 在 S_split 上用 X_g 拟合回归树（`sklearn.tree.DecisionTreeRegressor`），目标 τ̂_i
   - `min_samples_leaf = 100`（依据：ACSIncome CA 2018 上的子群体计数分析显示 ≥100 样本的格子 MIA 估计才可靠）
   - `max_depth = 4`（可解释性 + 避免过度切分）
   - 可选 `ccp_alpha` 剪枝，用 S_split 内部 CV 选
4. 用 S_est 的样本重新计算每个叶子的平均效应和 95% CI（按样本 bootstrap）

**方案 B（对照，更"正统"的因果树）**
- 把 (i, k) 堆叠成长表：(X_g,i, T_ik, Y_ik)，用 `econml` 的 `CausalForestDML`（少量树、`honest=True`）或 `econml.grf.CausalForest`
- 注意：同一样本的 K_fit 条记录相关，必须**按样本分组**做 honest 切分/bootstrap（`groups=id`），叶子大小按样本数（≥100 个不同 id）控制
- 倾向得分已知为 0.5，可直接指定，不必估计

初步验证先跑方案 A；若时间允许再用方案 B 验证 top 叶子是否一致。

**输出**：每个叶子的规则路径（如 `AGEP>67 & SCHL<16 & DIS=1`）、样本数、τ̂ 均值与 CI。

---

## 6. 评估

所有评估都在 **K_eval 个未参与拟合的目标模型** 上进行，避免"在同一数据上找子群体又测子群体"的选择偏差。

**6.1 叶子级攻击指标（online RMIA）**
- 对每个评估目标模型 θ_e（e ∈ K_eval）：用全部 K_fit 模型作参考模型（online，x 的 IN/OUT 各约一半），Z 作总体样本，计算池内全部样本的 Score(x; θ_e)
- 成员标签 = in_mask[e, i]
- 对每个叶子（以及每个基线组）汇总 K_eval 个目标模型的结果，计算：
  - RMIA AUC
  - TPR@FPR=1%、5%（叶子仅 ~100 样本时，每个目标模型上 1% FPR 只对应约 0.5 个负样本，噪声很大；以 5% 为主，1% 仅在 ≥500 样本的组上或汇总全部 8 个目标模型后报告）
  - 两种阈值口径：全局阈值（用整体数据定）和组内阈值（Kulynych 建议，避免跨组比较失真）
  - 按样本 bootstrap 给 95% CI

**6.2 与预定义子群体基线比较**
- 基线：AGEP 分箱（<25, 25–44, 45–64, ≥65）× SEX × SCHL 分箱（<高中、高中、大学及以上）= 24 组，同样过滤 <100 样本的组
- 补充基线：单属性分组（仅 SEX、仅 RAC1P、仅 AGEP）
- 比较量：
  - 最差组泄露：max_leaf AUC vs max_baseline AUC（以及 TPR@5%FPR）
  - 异质性：组间 AUC 方差 / 最大最小差
  - 覆盖：top-3 叶子覆盖的样本数，以及它们与基线最差组的重叠（Jaccard）

**6.3 稳定性**
- 5 个随机种子（种子改变：shadow 掩码、Z 抽样、S_split/S_est 划分、模型初始化）
- 指标：top-1 叶子成员的两两 Jaccard、全部叶子划分的 ARI、top 叶子规则中出现的属性频次

**6.4 负对照（必须做）**
- 置换检验：在每个模型内随机打乱 T_ik，重新计算 τ̂_i（Y_ik 不变）并重复拟合树，记录 top 叶子效应；重复 20 次得到零分布，真实 top 叶子效应应显著高于该分布
- 这一步直接回应"因果树在噪声上也会找到看似极端的叶子"的质疑

**判定初步验证成功的标准**
- top 叶子在独立目标模型上的 RMIA AUC（或 TPR@5%FPR）CI 下界 > 基线最差组点估计
- 置换检验 p < 0.05
- 5 个种子中 top 叶子规则至少 3 次共享主要切分属性

---

## 7. 最小实施步骤

1. `prepare_data.py`：用 folktables 下载 CA 2018 ACSEmployment，抽 40k 池 + 5k Z，保存特征、标签、X_g、id
2. `train_shadows.py`：生成 `in_mask[K, N_pool]`，训练 K 个 MLP，保存 `probs[K, N_pool + N_z]`、train/test acc
3. `rmia.py`：实现 online RMIA（leave-one-out Pr(x)、z 比值排序、searchsorted），输出 `Y[K_fit, N_pool]` 和 K_eval 模型上的分数
4. `effects.py`：计算 τ̂_i 和单样本 AUC
5. `fit_tree.py`：方案 A honest 树，导出叶子规则和效应
6. `evaluate.py`：叶子 vs 基线的 RMIA AUC/TPR + bootstrap CI，置换检验
7. `stability.py`：多种子稳定性汇总
8. （可选）`lira.py` 交叉验证；`fit_causal_forest.py` 方案 B

所有脚本参数通过 config（yaml 或 argparse）传入，固定随机种子，结果写到 `outputs/causal_tree_mia/seed_<s>/`。

---

## 8. 预期输出

- `leaves.csv`：叶子 id、规则、样本数、τ̂ 均值 ± CI、独立评估 RMIA AUC、TPR@1%/5%FPR
- `baseline_groups.csv`：同样格式，预定义子群体
- `tree.png`：树结构图（节点上标注 τ̂ 和样本数）
- `leaf_vs_baseline.png`：按 AUC 排序的叶子与基线组，带 CI 的点图
- `permutation_null.png`：置换零分布与真实值
- `stability.json`：跨种子 Jaccard / ARI / 属性频次
- `summary.md`：一页结论（H1–H3 是否成立，top 3 高风险子群体描述）

---

## 9. 已知风险与注意事项

- **小组高估**：叶子 ≥100 是底线；报告 CI，不只报点估计
- **选择偏差**：用找子群体的同一批模型去评估会夸大效应，所以必须留 K_eval 个独立目标模型
- **Z 的代表性**：RMIA 分数是相对 Z 的分布定义的，Z 必须从同一总体随机抽取且从不参与训练；若 Z 太小，分数离散化严重（|Z|=5000 时分辨率 0.0002，足够）
- **Pr(x) 的估计**：必须 leave-one-out 排除目标模型；参考模型 IN/OUT 不平衡会使 Pr(x) 偏移，可在 4.2 中强制平衡
- **泄露信号太弱**：若模型泛化差很小，τ 接近 0，树切不出东西。先检查整体 RMIA AUC，若 <0.55 可减小训练集或增加 epoch
- **结果与标签相关**：ESR 本身和年龄等强相关，叶子可能主要反映"少数类/难分类样本"。报告时附上叶子的标签分布和模型在该叶子上的准确率，帮助解释
- **伦理**：子群体结果描述用于隐私风险审计，避免对人群作价值判断

---

## 10. 依赖

python ≥3.10, folktables, numpy, pandas, scikit-learn, torch（MLP）, econml（可选，方案 B）, matplotlib
