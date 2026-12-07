# 交付清单：从终稿图号找到文件、公式和复现入口

本文给接手本项目的同学。盘点基准是 [Git 提交 16405d2](https://github.com/limingself/taming-epilepsy-mfc/tree/16405d2899e048393c732b472236b53e0de8a2dc) 的 **279 个受版本控制的文件**；本清单是随后新增的第 280 项。原始 EDF、本机私有训练目录、编辑器缓存不属于交付物。相对链接从本文件所在的 docs 目录出发，在完整克隆中可直接打开。

**怎么读：** 想复现实验，先读[操作报告](METHODS_ZH.md)；想知道“某个文件是什么”，在下方按文件名搜索；想改算法，先看本清单的数学说明，再跳到相应实现。上面的文件计数是历史快照；[论文图 9](../publication/figures/Figure_9.pdf) 及其绘图入口已按 2026-12-07 定稿更新。请按 publication 清单中的论文图号查找，不按历史 Python 文件名猜图号。

快捷定位：[每例结果](#patients) · [数学方法](#math) · [逐文件字典](#files)；若只关心某张图，搜索 `Figure_S4.pdf` 或 `Figure_6.pdf` 即可。

<a id="patients"></a>

## 1. 每位患者交付了什么

三例共享同一实验路线，而不是共享一个已训练模型。**run-01**：按本人数据建图、拟合动力学、构造发作前参考；**run-02**：同一预选规则，在 133.85546875 s 起的一秒比较。未来 256 帧实测信号用来评价预测，不能作为回放中的逐步纠偏信号。对照和受控使用相同初态与 32 条配对模拟路径。结果度量单位是按 run-01 标准化的振幅，不是微伏。

| 病例及终稿范围 | 本人特有参数：直接输入/总数；PCA；噪声尺度；输入尺度；入选更新 | 从哪里看结果 | 逐时 / 占据距离：无控制 → Full |
|---|---|---|---|
| HUP060，主要机制、控制与对照 | 13/36；13；0.79451175；0.50；700 | [36 通道最终数值](../publication/tables/hup060_contact_moments_and_distances.csv)；[全通道受控图 5](../publication/figures/Figure_5.pdf)。图 2–4 展示 RPFa3、RPFa2、RAFa4，代表图不决定总体数值。 | 0.3471 → 0.1211 / 0.3138 → 0.0788 |
| HUP065，仅附图 S4 全通道受控分布 | 32/64；19；1.25 × 0.79451175；1.00；600 | [逐通道指标](../patient_extensions/single_window_replay/publication/HUP065/contact_metrics.csv)；[S4](../publication/figures/Figure_S4.pdf) | 0.3376 → 0.1943 / 0.2065 → 0.0794 |
| HUP080，仅附图 S5 全通道受控分布 | 76/96；24；1.25 × 0.79451175；1.00；200 | [逐通道指标](../patient_extensions/single_window_replay/publication/HUP080/contact_metrics.csv)；[S5](../publication/figures/Figure_S5.pdf) | 0.3862 → 0.1212 / 0.3503 → 0.0408 |

65/80 通过同一套代码按病例参数运行，不是两个算法分支。两例的逐通道 CSV 区分 *observed → reference*（实测发作到参考）、*free → reference*（无控制预测到参考）、*controlled → reference*（受控仿真到参考）和 *forecast → observed*（预测保真度）。例如 HUP065 的占据距离分别为 **0.160050、0.206547、0.079409**，而 free 与 observed 之间为 **0.158358**；这四个量不能互相替代。HUP060 的公共主表主要给出 free/Full，不能把它的 free 列当成 observed。

<a id="math"></a>

## 2. 数学方法与代码怎样对应

### 2.1 为什么要用两张图？

选输入位置回答“能直接向哪些接触点发命令”，预测图回答“已知各通道信号，怎样预测下一步”。对频带 $b$、时间窗 $w$ 内的 $n$ 个相位样本，选点图从

$$
\operatorname{PLV}_{ij}^{b,w}
=\left|n^{-1}\sum_{\ell=1}^{n}
\exp\!\big(i[\phi_i^b(\ell)-\phi_j^b(\ell)]\big)\right|
$$

开始。相位差稳定时这些单位向量指向相近方向，平均长度大；方向分散时相互抵消。各带取窗间中位数、五带等权平均，以最大生成树保持连通，再用强边补足约 10% 密度。三个中心性量在患者内分别归一化，得分 $s_i=0.30c_i^{\rm strength}+0.60c_i^{\rm betweenness}+0.10c_i^{\rm eigenvector}$。HUP060 取严格高于 0.65 分位者；65/80 以同一排序取指定预算。临床标签不参与该排序。见 [Part I 配置](../part1_network/config.yaml)、[扩展病例实际拟合程序](../patient_extensions/single_window_replay/dynamics/fit_run01.py)。相位同步的原始方法见 [Lachaux 等，1999](https://pmc.ncbi.nlm.nih.gov/articles/PMC6873296/)；这篇论文不决定本项目的三项权重。

预测器则用单独构建的宽带图 $A_{\rm II}$，形成下一节的 $g_k$。控制中另有输入热核 $K$。**图 3** 的嵌套预测特征、**图 6** 的控制组件移除、**图 7** 的策略/基线比较是不同实验；单独把输入热核时间置零，不会删除预测图特征。

### 2.2 无控制动力学：训练的是两种不同的量

令 $x_k\in\mathbb R^N$ 是标准化通道输出，$P$ 为保留主成分的投影，$c$ 为投影中心，$z_k=P(x_k-c)$。把 $z_k$、宽带图特征 $g_k=PA_{\rm II}x_k$ 及延迟 1/8/32 帧的潜变量拼成输入 $v_k$。储备池的记忆更新为

$$
r_k=(1-a)r_{k-1}+a\tanh(W_{\rm in}v_k+W_{\rm res}r_{k-1}).
$$

储备池权重固定。对由 $r_k,v_k$ 得到的标准化特征，**第一只岭回归头**拟合 $\Delta z_{k+1}=z_{k+1}-z_k$，给出平均增量 $d_k$；**第二只头**拟合增量残差的对数平方，经数值限幅和尺度还原得到条件标准差矩阵 $D_k$。分别学习“往哪里走”和“此处随机波动有多大”，避免把状态依赖的波动当成固定误差。记收缩残差相关矩阵为 $R$、有效噪声尺度为 $s$，示意一步为

$$ z_{k+1}^{0}=z_k+d_k+sD_kR^{1/2}\epsilon_k. $$

这是采样步长对应的增量模型，不能在实际更新外再乘一次 $\Delta t$ 或 $\sqrt{\Delta t}$。修改增量或扩散，看 [ResidualGraphRCSDE](../mfc_pipeline/part2_state_dependent_rc_sde.py)；检查无控制保真度，看图 2、S1、S2，并与实测发作波形/分布比较，而不是与发作前参考比较。

### 2.3 控制是怎样进入通道的？

设 $S_{\mathcal A}$ 是直接通道选择矩阵，$L_{\rm rw}$ 为相应随机游走拉普拉斯。按列向量记法，有效输入映射为

$$ K=\alpha_u\exp(-\tau_G L_{\rm rw}^{\mathsf T})S_{\mathcal A}^{\mathsf T}. $$

$K$ 的列数是直接执行器数，行数是全部通道数。对同一状态、同一噪声样本，一步潜状态加 $PKu$；输出除 PCA 反投影外还补 $(I-P^{\mathsf T}P)Ku$。两项相加恰好得到 $Ku$。少写第二项会把实际输入错误地限制在 PCA 子空间。非选中通道没有专用命令，但可通过热核或随后网络动力学受到影响。可据此检查[批量递推代码](../mfc_pipeline/causal_ltv_particle_rollout.py)。这是一种模型内的有效映射，不是对组织电流分布的实测。

### 2.4 为什么必须把均值场控制和普通均值跟踪分开？

$m$ 指**同一模型的随机粒子**，不是患者或电极。时刻 $k$ 的经验状态律为 $\nu_k^M=M^{-1}\sum_m\delta_{S_k^{(m)}}$。策略既使用本粒子状态，也使用整个粒子群的均值、方差等统计量。命令分解为 $u_m=\bar u+v_m$。先对偏差提案去均值，再在每个执行器上以共同尺度缩放，使 $\sum_m v_m=0$ 且 $|u_{m,j}|\leq1.8$。逐粒子独立剪裁通常不能同时维持零均值。实现见 [StructuredSplineCovarianceActor](../mfc_pipeline/sequential_covariance_hjb.py)。

**一步命题及推导。** 固定当前粒子状态及下一步所有创新，$X_m^0$ 是本步去掉输入的下一输出，$X_m^c=X_m^0+K(\bar u+v_m)$。对粒子求均值，得到 $\overline X^c-\overline X^0=K\bar u$。再减去各自均值，得到 $X_m^c-\overline X^c=(X_m^0-\overline X^0)+Kv_m$。两边取外积并以 $M$ 为分母求平均，即

$$
\mathrm{Cov}_M(X^c)=\mathrm{Cov}_M(X^0)
+K\mathrm{Cov}_M(v)K^{\mathsf T}
+\mathrm{Cov}_M(X^0,v)K^{\mathsf T}
+K\mathrm{Cov}_M(v,X^0).
$$

所以共享命令可在这一步移动中心，却不能单靠统一平移改变这一步的离散度。偏差反馈能否收窄分布，取决于与原状态的交叉协方差，而不是“加入反馈就一定收窄”。**算例（非病例数据）**：两粒子输出为 −1、1，取 $K=1$。共享命令 0.5 给出 −0.5、1.5，均值变成 0.5、方差仍为 1；若再加中心化偏差 +0.25、−0.25，输出变成 −0.25、1.25，均值仍为 0.5，方差降到 0.5625。交叉项为负，正好解释了差异。这个作为代码单元测试也成立，不要求粒子独立。

### 2.5 学的是策略，不是把真实脑电“生成得像预测”

固定动力学后，用离散粒子滚动计算策略损失：均值、对数方差、逐时/占据分位数、跨通道投影等约束输出律；输入幅度/能量与一、二阶差分惩罚过大或过快的命令。辅助的时间条件 critic 给出参考样本与受控样本的区分信号。典型 critic 最小化项为 $\mathbb E f_\psi(X^c)-\mathbb E f_\psi(X^R)+\lambda_{\rm GP}\mathbb E(\|\nabla_{\hat x}f_\psi(\hat x)\|_2-1)^2$，$\hat x$ 是插值样本；actor 还含使受控样本获得更高 critic 分数的项。具体归一化、系数与正则请以 [train_full_wgangp.py](../part3_mfc/train_full_wgangp.py) 和 [model_core.py](../part3_mfc/model_core.py) 为准。WGAN 距离代理来自 [Arjovsky 等，2017](https://proceedings.mlr.press/v70/arjovsky17a.html)，梯度惩罚来自 [Gulrajani 等，2017](https://papers.nips.cc/paper_files/paper/2017/hash/892c3b1c6dccd52936e27cbd0ff683d6-Abstract.html)；二者既不是本项目全部训练目标，也不是最终报告的 $W_1$ 数值。

### 2.6 两个距离分别检验什么？

一维 $W_1(F,G)=\int_0^1|F^{-1}(p)-G^{-1}(p)|\,dp$，见 [Peyré 与 Cuturi，2019](https://doi.org/10.1561/2200000073)。对于通道 $j$，令 $\mu_{kj}$ 为 32 条模拟路径在第 $k$ 帧的样本律，$\rho_{kj}$ 为 15 段发作前参考在同一帧的样本律。若窗口共 $H=256$ 帧：

$$
d^{\rm time}_j=\frac1H\sum_k W_1(\mu_{kj},\rho_{kj}),\qquad
d^{\rm occ}_j=W_1\left(\frac1H\sum_k\mu_{kj},\,\frac1H\sum_k\rho_{kj}\right).
$$

前者保留帧次序；后者只问“这一秒内各振幅出现得多不多”。例如两条路径按相反次序经过同一组振幅，它们的占据距离可为零，但逐时距离不一定为零。先对通道等权求平均 $\bar d$，再计算 $100(1-\bar d_{\rm Full}/\bar d_{\rm free})$；“改善通道数”只统计本通道 Full 严格小于 free 的情况。KDE 密度线用于展示，不用于从图片反算距离。若要研究未选通道，用同一固定掩码对子集作配对比较，勿按代表通道效果推断所有未选通道。

### 2.7 连续理论、收敛性与这次验收各说明什么？

终稿先写一般的含记忆增广状态：$dS_t=[b(S_t,\nu_t)+B_Gu_t]dt+\Sigma(S_t,\nu_t)dW_t,\ X_t=CS_t,\ \nu_t=\operatorname{Law}(S_t)$。令 $u=0$ 得自然动力学；令 $u=\pi(t,S_t,\nu_t)$ 得均值场闭环。没有共同噪声、系数和解有相应正则性、控制不进入扩散，且输入代价为 $\rho\|u\|^2/2,\ \rho>0$ 时，设 $g=\nabla_s(\delta V/\delta\nu)$，与输入有关的 Hamiltonian 是 $\rho\|u\|^2/2+u^{\mathsf T}B_G^{\mathsf T}g$（已将连续输入系数吸收到 $B_G$）。配方后是常数加 $\rho\|u+B_G^{\mathsf T}g/\rho\|^2/2$，故最优点是将 $-B_G^{\mathsf T}g/\rho$ 投影到允许输入盒。均值场控制与分布空间的理论背景见 [Carmona 与 Delarue，2018](https://link.springer.com/book/10.1007/978-3-319-58920-6)。数值 actor 使用有限粒子优化，**不等于**求出了这个连续方程的解析解。

可以直接验收的分别是命令限幅、上面的一步等式、固定一秒窗内到参考的距离；三者不是同一件事。若新课题要证明长期跟踪误差有界，可先以某个误差能量 $V$ 为对象，验证闭环确实满足 $\dot V\le-\lambda V+\delta$ 且 $\lambda>0,\delta\ge0$；积分才得到 $V(t)\le e^{-\lambda t}V(0)+\delta(1-e^{-\lambda t})/\lambda$。这是**后续要验证的条件与证明路线**，不是本次三病例数据已识别的 $\lambda,\delta$。同样，S3 的 1,000 步损失图记录训练过程，并不证明全局最优收敛。

**数值实现提示。** 最终评价用精确一维经验距离（按经验分位阶梯积分，允许 32 和 15 两边样本数不同）；训练时为可微、可计算，用离散分位点等代理量，不要直接把 S3 的训练损失与论文结果表的距离作比较。同一时刻只有一条实测值时，它到参考经验律的距离就是到参考样本的平均绝对差。两者分别可在 [HUP060 控制内核](../part3_mfc/model_core.py) 和[扩展病例评分实现](../patient_extensions/single_window_replay/render.py)中核对。

<a id="files"></a>

## 3. 逐文件字典

以下按使用场景编排。PDF/PNG/SVG 分开列出：PDF 对照终稿，PNG 预览，SVG 供检查矢量元素；同一图的不同格式不是独立实验。冻结工件尽量只验指纹，需反序列化时仅使用可信来源。

### 入口、配置与发布身份

| 文件 | 用途与使用时机 |
|---|---|
| [README.md](../README.md) | 三种入口的区别与三病例验收表。先读它，再决定是核验、导出图，还是运行模型。 |
| [docs/METHODS_ZH.md](../docs/METHODS_ZH.md) | 操作手册：环境安装、分段与数据角色、拟合/回放/重训命令、验证边界和后续实验。 |
| [reproduce_all.py](../reproduce_all.py) | 总入口。verify 检查文件和数值；export 复制投稿原件；redraw 才从数值源重新绘图，--compare-render 可比较同页文本和像素。 |
| [run_all_figures.ps1](../run_all_figures.ps1) | PowerShell 包装器；切到仓库根目录，将参数转交给 Python 总入口，并返回其退出码。 |
| [verify_outputs.py](../verify_outputs.py) | 综合验收入口，支持按流水线部分核对；不是训练器，也不根据图像估计数值。 |
| [CURRENT_RELEASE.json](../CURRENT_RELEASE.json) | 发布身份：主文档指纹、病例顺序、运行入口和公开范围。先确认手里是否同一版。 |
| [CURRENT_PROJECT_MANIFEST.json](../CURRENT_PROJECT_MANIFEST.json) | 41 项选定科学内核、表、图等的完整性记录。不是整个工作区的文件目录。 |
| [PAPER_FINAL_VERSION.json](../PAPER_FINAL_VERSION.json) | 记录模型、扩散、控制器权重指纹、选中更新等；区分各 part 的内部槽号与实际论文图号。 |
| [paper_figures.json](../paper_figures.json) | 物理文件名、内部出图槽号、生成器与终稿图号的对应关系；追查 figure_05 等老脚本名时查它。 |
| [CITATION.cff](../CITATION.cff) | 软件引用元数据；引用该代码版本时使用，不是论文参考文献库。 |
| [DATA_NOTICE.md](../DATA_NOTICE.md) | 数据来源、版本、公开边界与独立取得原始记录的说明；不是下载后的数据本身。 |
| [LICENSE](../LICENSE) | 软件许可原文；原始数据的独立使用条件要另查 DATA_NOTICE。 |
| [.gitattributes](../.gitattributes) | 约定 Git 文本换行和部分冻结文件的字节保存方式；跨机器核对 SHA 时很重要。 |
| [.gitignore](../.gitignore) | 规定默认不纳入版本控制的目录和格式；不是授权公开患者级数据的白名单。 |
| [pyproject.toml](../pyproject.toml) | 分发名称、版本和 Python 要求；不是作者机器的完整依赖锁。 |
| [requirements-lock.txt](../requirements-lock.txt) | 主要科学计算依赖的固定版本；不是新实验的参数文件。 |
| [docs/requirements-win-py312.txt](../docs/requirements-win-py312.txt) | 作者 Windows / Python 3.12 CPU 环境的更完整版本清单；精确重画优先使用它。 |
| [config_v2.yaml](../config_v2.yaml) | HUP060 基础读取、预处理和分段配置；基础候选项不等于最后采用的全部模型参数。 |
| [part2_hup060_state_dependent_optimized.yaml](../part2_hup060_state_dependent_optimized.yaml) | HUP060 拟合状态依赖随机预测器使用的专用配置；与基础数据配置配合阅读。 |
| [figure_repro_utils.py](../figure_repro_utils.py) | Matplotlib 样式、格式导出和文件核验辅助函数；不拟合预测器，不算控制收益。 |
| [tools/build_science_manifest.py](../tools/build_science_manifest.py) | 对受保护的科学文件重新计算指纹。默认比较清单；--write 仅用于有意发布新版本。 |
| [tools/prepare_hup060.py](../tools/prepare_hup060.py) | 在可信输入中按 SHA 查找 HUP060 工件；区分新训练、配对评估和已发表 actor 回放，只在显式要求时准备新的私有工作目录。 |

### 终稿归档、绘图与公开分数

| 文件 | 用途与使用时机 |
|---|---|
| [publication/README.md](../publication/README.md) | 终稿图包使用说明，包括哪些面板可从公开分数重画、哪些需要授权评价包。 |
| [publication/.gitattributes](../publication/.gitattributes) | 终稿 PDF 和数值表的字节/换行约定，防止校验因 Git 自动转换而失效。 |
| [publication/.gitignore](../publication/.gitignore) | 该图包的局部忽略规则，避免临时输出混进正式发布目录。 |
| [publication/manifest.json](../publication/manifest.json) | 正式图 1–9、S1–S5 和五张公开表的顺序、来源与哈希；是核对终稿的首选依据。 |
| [publication/reproduce.py](../publication/reproduce.py) | 只用 Python 标准库核验归档、图表、三病例改善率和通道数；支持安全导出新目录。 |
| [publication/test_reproduce.py](../publication/test_reproduce.py) | 为图序、文件损坏、错误源压缩包和意外覆盖等情况设置的自动测试。 |
| [publication/redraw_supplement.py](../publication/redraw_supplement.py) | 重画附图 S3/S4/S5；S3 读公开标量，S4/S5 需对应病例的评价包，还可与原稿比图。 |
| [publication/s3_model_log_figure.py](../publication/s3_model_log_figure.py) | 把实际训练日志标量排成 S3 的八面板。用途是读训练过程，不是新跑 1,000 步。 |
| [publication/fig9/primary.csv](../publication/fig9/primary.csv) | 四种排序各一行：13 个直接输入、SOZ/切除标签的重叠与并集计数、主噪声组的逐时及占据距离和命令 RMS。 |
| [publication/fig9/paired_banks.csv](../publication/fig9/paired_banks.csv) | 四种排序 × 三组配对噪声的 12 行评价；面板 (b) 的黑线取同一排序、同一距离在三组中的最小至最大值，不是置信区间。 |
| [publication/fig9/replot.py](../publication/fig9/replot.py) | 从两张公开表直接绘制 (a) 临床覆盖、(b) 到参考的分布距离、(c) 命令 RMS 的横排单页图。 |
| [publication/fig9/rescore.py](../publication/fig9/rescore.py) | 从授权的冻结配对轨迹重算图 9 分数，与已发布 4+12 行表对账，不重新训练排序策略。 |
| [publication/tables/controller_checkpoints_and_metrics.csv](../publication/tables/controller_checkpoints_and_metrics.csv) | 可发布的 HUP060 控制组件比较及选中检查点摘要；并非权重本体或扩展病例消融。 |
| [publication/tables/hup060_baseline_results_by_seed.csv](../publication/tables/hup060_baseline_results_by_seed.csv) | 基准输入按随机种子分列的评价记录；需要了解随机基准的离散程度时读。 |
| [publication/tables/hup060_baseline_summary.csv](../publication/tables/hup060_baseline_summary.csv) | HUP060 基准输入的汇总统计，和前一张明细一起使用。 |
| [publication/tables/hup060_contact_moments_and_distances.csv](../publication/tables/hup060_contact_moments_and_distances.csv) | 36 通道最终矩、位置/尺度误差与两种 W1。复核 Full 相对 free 和逐通道改善数时首选。 |
| [publication/tables/hup060_training_losses.csv](../publication/tables/hup060_training_losses.csv) | HUP060 训练更新记录的标量数据，用于复核论文训练曲线，不可还原单条脑电轨迹。 |

### 最终发表图，按论文顺序

| 文件 | 用途与使用时机 |
|---|---|
| [publication/figures/Figure_1.pdf](../publication/figures/Figure_1.pdf) | 概念框架：三个阶段如何连接；是原始静态设计稿，不是数值重画。 |
| [publication/figures/Figure_2.pdf](../publication/figures/Figure_2.pdf) | 三个代表通道的一秒无控制预测：轨迹、密度和误差。 |
| [publication/figures/Figure_3.pdf](../publication/figures/Figure_3.pdf) | 同一窗下四个嵌套预测模型的对照；中列为 RPFa2。 |
| [publication/figures/Figure_4.pdf](../publication/figures/Figure_4.pdf) | 同三个通道的控制结果；与图 3 的预测器消融分开阅读。 |
| [publication/figures/Figure_5.pdf](../publication/figures/Figure_5.pdf) | HUP060 的 36 通道受控分布；检查代表通道以外的总体效果。 |
| [publication/figures/Figure_6.pdf](../publication/figures/Figure_6.pdf) | HUP060 控制器组件消融；检查偏差反馈、辅助 critic 及输入传播的作用。 |
| [publication/figures/Figure_7.pdf](../publication/figures/Figure_7.pdf) | 其他控制策略、MPC、噪声与初态对照；不是移除预测图特征的实验。 |
| [publication/figures/Figure_8.pdf](../publication/figures/Figure_8.pdf) | HUP060 功能图、中心性与 13 个直接输入位置。 |
| [publication/figures/Figure_9.pdf](../publication/figures/Figure_9.pdf) | 2026-12-07 定稿：HUP060 四种中心性排序各选 13 个输入；按同一行比较临床覆盖、与参考的距离和命令幅度。 |
| [publication/figures/Figure_S1.pdf](../publication/figures/Figure_S1.pdf) | HUP060 36 通道无控制预测分布，全通道保真度的图形检查。 |
| [publication/figures/Figure_S2.pdf](../publication/figures/Figure_S2.pdf) | HUP060 全通道预测分布误差，补充 S1 的目视对比。 |
| [publication/figures/Figure_S3.pdf](../publication/figures/Figure_S3.pdf) | Full 控制器 1,000 步训练曲线，不是全局收敛证明。 |
| [publication/figures/Figure_S4.pdf](../publication/figures/Figure_S4.pdf) | HUP065 64 通道无控制与受控分布，终稿只展示这一全通道图。 |
| [publication/figures/Figure_S5.pdf](../publication/figures/Figure_S5.pdf) | HUP080 96 通道无控制与受控分布，终稿只展示这一全通道图。 |

### `mfc_pipeline/`：公共数值内核：改算法时查，不把模块名当作最终的实验方案

| 文件 | 用途与使用时机 |
|---|---|
| [__init__.py](../mfc_pipeline/__init__.py) | Python 包标记。开头保留早期项目描述；终稿病例范围以发布清单为准。 |
| [actor_wgan.py](../mfc_pipeline/actor_wgan.py) | 把时间条件 critic 接到既有 actor：配平反向噪声样本、计算 critic 的梯度惩罚和 actor 的对抗项；比较经验分布损失与对抗损失时看这里。 |
| [causal_ltv_particle_rollout.py](../mfc_pipeline/causal_ltv_particle_rollout.py) | 提供冻结模型的批量步进器、配对仿真与噪声重建。相同起点和噪声下比较无控制与受控，是终稿控制内核对它的主要依赖。 |
| [causal_ltv_riccati.py](../mfc_pipeline/causal_ltv_riccati.py) | 用适配器打包模型的完整 Markov 状态，并含线性化、可达性投影及有限时域 Riccati 工具。终稿 Full 会用适配器，不能依据文件名把 Full 说成 Riccati 控制器。 |
| [data.py](../mfc_pipeline/data.py) | 从 BIDS/病例 ZIP 读取元数据、按因果流程滤波/重采样并生成分段缓存；核对采样时钟、通道交集和发作起止修订时使用。 |
| [full_markov_hjb_fp_wgan.py](../mfc_pipeline/full_markov_hjb_fp_wgan.py) | 提供时间条件 critic、经验粒子推进等工具，也保留另一个带价值网络的实现。终稿借用前者，不用后者来求解一套 HJB–FP 方程。 |
| [metrics.py](../mfc_pipeline/metrics.py) | 预测/分布通用指标，包括相关系数、标准化 RMSE、切片 Wasserstein、协方差和频谱距离。终稿两个逐通道 W1 的具体聚合另查控制内核与病例评分函数。 |
| [network.py](../mfc_pipeline/network.py) | 功能图工具：PLV、相似矩阵、最大生成树加权边、中心性、输入掩码与临床重合度。用于追查“电极如何选”，不负责策略训练。 |
| [neural_hjb_fp.py](../mfc_pipeline/neural_hjb_fp.py) | 含有界均值/偏差反馈、样条和历史价值网络等构件；粒子推进可复用其中的反馈函数。单独运行该模块不是终稿 Full。 |
| [part2_data_pipeline.py](../mfc_pipeline/part2_data_pipeline.py) | 被动力学拟合复用的加载器、训练/测试切分契约与邻接构造，同时保留早期多时域流程。确认数据泄漏边界时看加载与切分函数，HUP060 重训从 Part II 命令进入。 |
| [part2_state_dependent_rc_sde.py](../mfc_pipeline/part2_state_dependent_rc_sde.py) | 定义 HUP060 的残差 Graph–RC、状态依赖扩散及逐步预测等；改漂移、扩散形式或检查冻结模型定义时读。 |
| [part2_training.py](../mfc_pipeline/part2_training.py) | HUP060 动力学训练实现：按训练内验证网格选择参数、做滚动窗口预测/扩散检验并记录结果；上层入口是 part2_model.py train。 |
| [rc_koopman.py](../mfc_pipeline/rc_koopman.py) | 训练段专用标准化/PCA、储备池和岭读出等基础实现；理解降维与创新协方差的底层运算时查，不单列为终稿比较组。 |
| [rc_v2.py](../mfc_pipeline/rc_v2.py) | 多时域岭读出与验证切分工具，并提供病例重拟合用的潜空间维数选择；用于区分“训练集学出的投影”与“测试时沿用的投影”。 |
| [sequential_covariance_hjb.py](../mfc_pipeline/sequential_covariance_hjb.py) | 定义结构化样条协方差 actor 及粒子推进；是终稿策略表示的来源。改共享均值分支、个体偏差分支和时变反馈时优先查。 |
| [square_wave_mfc.py](../mfc_pipeline/square_wave_mfc.py) | 提供终稿使用的可微 TorchGraphRCSDE 等基础算子，同时保留早期方波策略。终稿借用冻结动力学实现，并不使用文件名中的方波作为 Full。 |
| [statistics.py](../mfc_pipeline/statistics.py) | 汇总与配对推断工具，包括置换、Bootstrap 和 Holm 校正；用于理解底层统计函数，不代表论文将三病例的单窗结果作群体推断。 |

### `part1_network/`：网络建图与输入位置

| 文件 | 用途与使用时机 |
|---|---|
| [README.md](../part1_network/README.md) | HUP060 建图、源表、只重画与重建网络的用法；先区分模型入口和绘图入口。 |
| [config.yaml](../part1_network/config.yaml) | 记录五频带、等权汇总、图密度、三种中心性权重、分位阈值和数据位置；HUP065/080 的预算另由单窗病例配置约束。 |
| [figure_01_plv_network_selection.py](../part1_network/figure_01_plv_network_selection.py) | 读节点/边表、邻接与 Laplacian 矩阵，生成终稿图 8 的网络、排序及矩阵面板；历史编号 01 不是终稿图 1。 |
| [hup060_clinical_labels.csv](../part1_network/hup060_clinical_labels.csv) | HUP060 各电极的 SOZ、切除等外部标注。建图入口将其用于事后比对/着色，不作为中心性选点的输入标签。 |
| [part1_model.py](../part1_network/part1_model.py) | 从配置指定的冻结多频带网络计算连通骨架、中心性分数及输入掩码，写节点/边/矩阵等源表；本身不画图。 |

### `part2_rc_sde/`：HUP060 自由动力学、预测与预测器消融

| 文件 | 用途与使用时机 |
|---|---|
| [README.md](../part2_rc_sde/README.md) | 说明无控制支与 Part III 如何保持一致、代表通道如何选、哪些源码可公开重画以及独立重拟合所需条件。 |
| [figure_02_rc_sde_prediction.py](../part2_rc_sde/figure_02_rc_sde_prediction.py) | 读取三通道的轨迹、分布与误差表，按固定例窗绘制终稿图 2；不重新挑粒子/通道。 |
| [figure_03_all36_distributions.py](../part2_rc_sde/figure_03_all36_distributions.py) | 从公开曲线绘制全部 36 个通道的自由预测分布，终稿附图 S1；不是主图 3。 |
| [figure_04_distribution_errors.py](../part2_rc_sde/figure_04_distribution_errors.py) | 把全 36 通道的分布偏差、均值/宽度误差画成终稿附图 S2；不是主图 4。 |
| [figure_05_input_ablation.py](../part2_rc_sde/figure_05_input_ablation.py) | 从配对预测器的既定源数据画终稿图 3，对比四种输入/模型配置；不是控制器消融。 |
| [nested_ablation_source.py](../part2_rc_sde/nested_ablation_source.py) | 默认核验图 3 的公开逐通道得分与代表通道曲线；亦可从获授权的配对预测重新导出两表。 |
| [part2_model.py](../part2_rc_sde/part2_model.py) | HUP060 Part II 面向用户的入口：inspect 查看冻结模型，source-data 从冻结结果构建表，train 调用共同的验证选择与拟合代码；与只重画区分。 |
| [refit_nested_ablation.py](../part2_rc_sde/refit_nested_ablation.py) | 在同一训练缓存、例窗和配对创新上重拟合/对比状态、延迟、图及完整储备池四臂；运行需匹配的输入，输出粒子结果应留在私有目录。 |
| [supplementary_layout.py](../part2_rc_sde/supplementary_layout.py) | S1/S2 共用的标题、字体、页面位置及导出设置；改版面而不动数值时看此处。 |
| [verify_physicad_fig234.py](../part2_rc_sde/verify_physicad_fig234.py) | 不加载训练模型，校验终稿图 2–4 图件、展示顺序和源表数值；换图或更新展示后用它防止代表通道错位。 |

### `part3_mfc/`：HUP060 均值场策略、消融及对照

| 文件 | 用途与使用时机 |
|---|---|
| [README.md](../part3_mfc/README.md) | 区分冻结结果核验、公开重画、私有回放和中性起点重训，并给出脚本编号与终稿图号。 |
| [TRACKING_MPC.md](../part3_mfc/TRACKING_MPC.md) | 说明图 7 的跟踪 MPC 求解、配对评价、输入约束和指标口径；用它区分“同幅值约束”和“相同实际能量”。 |
| [aggregate_matched_ablation.py](../part3_mfc/aggregate_matched_ablation.py) | 读取完整训练后的匹配消融结果，检查各臂训练/冻结条件后汇总；不训练，显式启用评价才进入相应步骤。 |
| [current_controller.py](../part3_mfc/current_controller.py) | 当前 Part III 命令分发与冻结结果验收；训练转交执行脚本，默认验证不读取信号，画图由当前绘图分发处理。 |
| [figure_06_actor_wgan_control.py](../part3_mfc/figure_06_actor_wgan_control.py) | 从三个代表通道的公开源表重画终稿图 4：轨迹、占据分布及输入；校验通道顺序，不从模型重新采样。 |
| [figure_07_mfc_ablation.py](../part3_mfc/figure_07_mfc_ablation.py) | 终稿图 6 的控制器成分消融入口；Full 对照固定为选中的 update 700，带重画参数才从源表渲染。 |
| [figure_08_all36_controlled_distributions.py](../part3_mfc/figure_08_all36_controlled_distributions.py) | 终稿图 5 入口：HUP060 全部 36 通道四种分布，把输入位置与控制前后距离列在图上。 |
| [figure_09_trivial_baselines.py](../part3_mfc/figure_09_trivial_baselines.py) | 终稿图 7 的六面板对照入口，含通用输入、阻尼、跟踪 MPC、噪声敏感性与初始失配；不是图特征消融。 |
| [figure_10_training_losses.py](../part3_mfc/figure_10_training_losses.py) | 核对真实 1,000 次训练的损失曲线与选中更新；对应 S3，公开数据直接重画请用根目录 redraw --fig S3。 |
| [model_core.py](../part3_mfc/model_core.py) | 锁定的 HUP060 科学内核，含粒子/参考分布、经验律损失、逐时及占据 W1 定义。新版训练导入这里的函数，复核公式与统计口径时优先查；旧分支函数不等于发布入口。 |
| [part3_model.py](../part3_mfc/part3_model.py) | 终稿控制命令入口，main 转给 current_controller；保留可导入的旧函数是为兼容，不要绕过分发器手动调用旧训练流程。 |
| [plot_ablation_original_style.py](../part3_mfc/plot_ablation_original_style.py) | 读四臂汇总/逐通道指标，按原六面板布局画终稿图 6；移除的是 critic 辅助项、输入热核或偏差反馈，不重拟合预测器。 |
| [plot_baselines_original_style.py](../part3_mfc/plot_baselines_original_style.py) | 保留的早期五轴对照版式，用于理解旧分析图，不是终稿图 7；终稿使用六面板绘图脚本。 |
| [plot_control_original_style.py](../part3_mfc/plot_control_original_style.py) | 从冻结评价结果读取轨迹、估计密度并导出控制图/表的原始版式工具；终稿代表通道已固定，公开重画请走图 4/图 5 入口。 |
| [plot_control_original_style_executed.py](../part3_mfc/plot_control_original_style_executed.py) | 保留执行时的控制图/源表绘图实现，供对照历史导出方式；并非另一种控制器，也不是代表通道的终稿选择入口。 |
| [plot_current_source_data.py](../part3_mfc/plot_current_source_data.py) | 对接历史管线编号和当前绘图器；用公开表重画全 36 通道受控图，并转发控制消融及图 7 的重画，不执行模型。 |
| [plot_loss_approved.py](../part3_mfc/plot_loss_approved.py) | 从指定训练运行的实际日志绘制八面板损失并校验；若只有公开标量，用 publication 下的 S3 入口即可。 |
| [plot_physicad_controller_baselines.py](../part3_mfc/plot_physicad_controller_baselines.py) | 图 7 的实际六面板绘图与数值检查；只读公开汇总表，不调用 MPC 求解器或重新训练 Full。 |
| [recompute_full_baselines.py](../part3_mfc/recompute_full_baselines.py) | 针对冻结策略重新计算输入匹配基线；按命令 RMS 匹配基线设置，不据终点误差选最优阻尼，不用于训练 Full。 |
| [run_component_ablation.py](../part3_mfc/run_component_ablation.py) | 对每个控制部件消融臂分别从头训练、再在配对条件下评价；用于科学复现实验，而不是仅隐藏图中的某条线。 |
| [test_tracking_mpc.py](../part3_mfc/test_tracking_mpc.py) | 用人为构造的标量系统测试 MPC，不接触病例数据；改求解器时可先做快速回归测试。 |
| [tracking_mpc.py](../part3_mfc/tracking_mpc.py) | 四步名义滚动跟踪器和回放；基于当前状态优化短时输入，不访问未来随机增量，用于图 7 独立策略对照。 |
| [tracking_mpc_metrics.py](../part3_mfc/tracking_mpc_metrics.py) | 从授权配对轨迹计算图 7/表格所用通道距离、矩和输入表现；输出汇总，不能仅凭已发表柱图反推轨迹。 |
| [train_full_wgangp.py](../part3_mfc/train_full_wgangp.py) | HUP060 当前 Full 的训练/评价执行程序：冻结动力学、actor 新初始化、按开发验证选更新，再单独评价。改训练次数、损失配方或验证流程时查此处。 |
| [trivial_baseline_experiment.py](../part3_mfc/trivial_baseline_experiment.py) | 实现无策略/简单策略对照、随机输入库、线性阻尼及扩散强度敏感性，输出配对评价；与学习 Full 的训练分开。 |

### `patient_extensions/`：外部病例：与 HUP060 同路线，不复制出两套算法

| 文件 | 用途与使用时机 |
|---|---|
| [.gitignore](../patient_extensions/.gitignore) | 病例扩展的 Git 排除规则，防止本地训练缓存/派生运行文件误入版本管理；不是实验配置。 |
| [README.md](../patient_extensions/README.md) | 病例扩展总入口，指向终稿单窗流程和两个病例的全通道结果。 |
| [single_window_replay/README.md](../patient_extensions/single_window_replay/README.md) | 从原始 BIDS 或本地分段缓存到 S4/S5 的具体命令，列输入角色、时钟、训练/验证边界及阶段验收要求。 |
| [single_window_replay/control_calibration.py](../patient_extensions/single_window_replay/control_calibration.py) | 在 run-01 的短试训练上选择输入步长尺度；用于区分病人特异调参和控制结构改变，不读取 run-02。 |
| [single_window_replay/control_core.py](../patient_extensions/single_window_replay/control_core.py) | 将病例自己的模型、掩码、参考样本和噪声接入锁定的 HUP060 训练实现；按指纹绑定代码，核查控制方法一致性时优先读。 |
| [single_window_replay/control_stages.py](../patient_extensions/single_window_replay/control_stages.py) | 执行输入尺度校准、Full 训练、冻结策略评价与数值核验等阶段；是 run.py 的后台，不是第二套控制器。 |
| [single_window_replay/dynamics/fit_run01.py](../patient_extensions/single_window_replay/dynamics/fit_run01.py) | 使用选定病例自己的 run-01 重拟合既定 Graph–RC–SDE 规格及配套训练内变换/图；不给两病例直接共用 HUP060 权重。 |
| [single_window_replay/dynamics/run01_noise_grid.py](../patient_extensions/single_window_replay/dynamics/run01_noise_grid.py) | 固定候选尺度和验证起点，在 run-01 筛选扩散倍率；不通过 run-02 图面反调噪声。 |
| [single_window_replay/prepare_inputs.py](../patient_extensions/single_window_replay/prepare_inputs.py) | 从独立取得的本地 BIDS 树或病例 ZIP，按因果预处理生成三个本地分段缓存和输入映射；是从原始数据起步的入口。 |
| [single_window_replay/publication/HUP065/HUP065_run02_full_all64.pdf](../patient_extensions/single_window_replay/publication/HUP065/HUP065_run02_full_all64.pdf) | 终稿 S4 的单病例公开 PDF：HUP065、64 通道、run-02 的受控全通道分布；非消融。 |
| [single_window_replay/publication/HUP065/HUP065_run02_full_all64.png](../patient_extensions/single_window_replay/publication/HUP065/HUP065_run02_full_all64.png) | S4 的便捷预览，不提供计算模型重新拟合所需的输入；提交原件见同名 PDF。 |
| [single_window_replay/publication/HUP065/contact_metrics.csv](../patient_extensions/single_window_replay/publication/HUP065/contact_metrics.csv) | HUP065 每行一个电极（64 行）：是否直接输入、预测与观测指标、记录/无控制/受控到参考的两类 W1；用于复算 S4 的通道均值和改善个数。 |
| [single_window_replay/publication/HUP080/HUP080_run02_full_all96.pdf](../patient_extensions/single_window_replay/publication/HUP080/HUP080_run02_full_all96.pdf) | 终稿 S5 的单病例公开 PDF：HUP080、96 通道、run-02 的受控全通道分布；非消融。 |
| [single_window_replay/publication/HUP080/HUP080_run02_full_all96.png](../patient_extensions/single_window_replay/publication/HUP080/HUP080_run02_full_all96.png) | S5 的便捷预览；适合快速浏览，精确版式核验和引用用同名 PDF。 |
| [single_window_replay/publication/HUP080/contact_metrics.csv](../patient_extensions/single_window_replay/publication/HUP080/contact_metrics.csv) | HUP080 的 96 行逐通道数据，与 HUP065 同列定义；用来复算 S5，两病例必须分别汇总。 |
| [single_window_replay/render.py](../patient_extensions/single_window_replay/render.py) | 从本地已生成的单窗配对评价数组计分、画全通道分布并导出逐通道 CSV；默认结果对应 S4 或 S5，诊断图另行开启。 |
| [single_window_replay/replay_config.py](../patient_extensions/single_window_replay/replay_config.py) | 固定两病例的通道数、输入数和分段元数据契约，检查单位、时间、通道顺序等；换病人不能只改图名。 |
| [single_window_replay/reported_results.json](../patient_extensions/single_window_replay/reported_results.json) | 两病例终稿汇总，列输入和噪声尺度、选中更新步数、观测/无控制/受控到参考的距离及预测基线；与逐通道 CSV 对照使用。 |
| [single_window_replay/run.py](../patient_extensions/single_window_replay/run.py) | HUP065/080 共用的单窗主程序；按 --subject 与 --through 串联输入校验、拟合、噪声、输入尺度、Full 训练及评价，输出留在新私有目录。 |
| [single_window_replay/tests/check_private_dynamics.py](../patient_extensions/single_window_replay/tests/check_private_dynamics.py) | 有授权缓存和本地拟合结果时对照参考指纹、PCA 维数、图结构与各候选噪声得分；这是实数据集成检查，不是公开无输入测试。 |
| [single_window_replay/tests/test_input_contract.py](../patient_extensions/single_window_replay/tests/test_input_contract.py) | 用人工构造的输入测试病例/阶段、预处理元数据和通道排列错误能否被拒绝；无需真实 EEG。 |
| [single_window_replay/tests/test_metrics.py](../patient_extensions/single_window_replay/tests/test_metrics.py) | 无需真实数据，独立测试两类 W1 的计算实现；改评分函数后先运行。 |
| [single_window_replay/verify_publication.py](../patient_extensions/single_window_replay/verify_publication.py) | 从公开文件核验 S4/S5 的 PDF、PNG 和逐通道得分，对照病例顺序、降幅与改善数；不训练、不读原始记录。 |

### 冻结输入、模型与历史来源（artifacts/）


#### `artifacts/framework_goal/networks/HUP060/`

| 文件 | 用途与适用范围 |
|---|---|
| [network.npz](../artifacts/framework_goal/networks/HUP060/network.npz) | HUP060 Part I 选点网络的冻结来源；用于核对邻接、节点及通道顺序。勿把它当作 Part II 拟合的宽带图，也不要用它替换受控递推的热核输入。 |

#### `artifacts/part2_hup060_context3_window_contract_v1/`

| 文件 | 用途与适用范围 |
|---|---|
| [README.md](../artifacts/part2_hup060_context3_window_contract_v1/README.md) | 旧 context-3 窗口契约的读法；仍可追溯样本坐标，不采用旧自由分支作终稿基线。 |
| [manifest.json](../artifacts/part2_hup060_context3_window_contract_v1/manifest.json) | 记录原点、步长、粒子、通道与数组指纹，并标记原扩散乘子 1.0 已被替代；当作窗坐标审计。 |
| [representative_nodes.csv](../artifacts/part2_hup060_context3_window_contract_v1/representative_nodes.csv) | 旧展示通道与选中/SOZ/切除身份的对照；不是终稿三个代表通道的选择表。 |
| [same_window_legal_inputs.npz](../artifacts/part2_hup060_context3_window_contract_v1/same_window_legal_inputs.npz) | 旧审计包把 run-01 参考、run-02 仅评价观测及封存自由轨迹分列；记录未来不能用来训练。 |
| [sample_coordinates.csv](../artifacts/part2_hup060_context3_window_contract_v1/sample_coordinates.csv) | 逐采样点的窗内时刻、裁段索引、距发作起始时间和 EDF 时钟，供跨代码核对同一秒。 |

#### `artifacts/part2_hup060_fixed_free_input_ablation/`

| 文件 | 用途与适用范围 |
|---|---|
| [fixed_context_ablation_rollouts.npz](../artifacts/part2_hup060_fixed_free_input_ablation/fixed_context_ablation_rollouts.npz) | 旧固定窗预测消融轨迹（state_only、state_delay、state_delay_graph 等）；不是当前图 3 四臂的最终源表。 |

#### `artifacts/part2_hup060_state_dependent_optimized/`

| 文件 | 用途与适用范围 |
|---|---|
| [constant_diffusion_validation_screen.csv](../artifacts/part2_hup060_state_dependent_optimized/constant_diffusion_validation_screen.csv) | 常扩散对照：不同扩散尺度在验证窗相对持续性预测的 SWD（切片 Wasserstein 距离）。 |
| [diffusion_validation_screen.csv](../artifacts/part2_hup060_state_dependent_optimized/diffusion_validation_screen.csv) | 状态相关扩散的正则系数和倍率扫描：逐组列出验证 SWD 与改善窗数。 |
| [direct_validation_grid.csv](../artifacts/part2_hup060_state_dependent_optimized/direct_validation_grid.csv) | 动力学候选网格：储备池大小、谱半径、泄漏率、延迟、岭正则等与验证得分，用于追溯选参。 |
| [fixed_eight_context_rollout.npz](../artifacts/part2_hup060_state_dependent_optimized/fixed_eight_context_rollout.npz) | 早期八起点模型评估的样本、通道、位置及参考数组；不是终稿单窗 Full 结果。 |
| [hup060_state_dependent_rc.joblib](../artifacts/part2_hup060_state_dependent_optimized/hup060_state_dependent_rc.joblib) | 冻结的 HUP060 状态相关 Graph-RC 动力学模型；图 3 重拟合核对以及 Full 回放都需匹配其哈希。不是控制器。 |
| [rolling_horizon_test_screen.csv](../artifacts/part2_hup060_state_dependent_optimized/rolling_horizon_test_screen.csv) | 不同滚动块长在测试窗的 nRMSE 与相关系数中位数；用于诊断，不作验证集。 |
| [rolling_horizon_validation_screen.csv](../artifacts/part2_hup060_state_dependent_optimized/rolling_horizon_validation_screen.csv) | 验证窗下块长（样本、毫秒）与预测 nRMSE、相关系数的对应表。 |
| [summary.json](../artifacts/part2_hup060_state_dependent_optimized/summary.json) | 原始动力学拟合与选参摘要，保存模型选择和当时的扩散标定；终稿零输入分支的实际倍率另见统一协议。 |
| [test_distribution_metrics.csv](../artifacts/part2_hup060_state_dependent_optimized/test_distribution_metrics.csv) | 各测试窗中状态相关扩散、常扩散、持续性基线的分布 SWD；不是终稿控制到发作前参考的 W1。 |
| [test_open_loop_metrics.csv](../artifacts/part2_hup060_state_dependent_optimized/test_open_loop_metrics.csv) | 各预测窗、各时间跨度的开环 nRMSE、相关、MAE、SWD 及持续性对照。 |

#### `artifacts/part3_hup060_actor_wgan_v1/ablation_full_seed20261011_v1/`

| 文件 | 用途与适用范围 |
|---|---|
| [frozen_actor_wgan.pt](../artifacts/part3_hup060_actor_wgan_v1/ablation_full_seed20261011_v1/frozen_actor_wgan.pt) | 旧短训“完整”臂：该臂的冻结参数，不是终稿 1,000 步训练选出的权重。 |
| [training_history.csv](../artifacts/part3_hup060_actor_wgan_v1/ablation_full_seed20261011_v1/training_history.csv) | 旧短训“完整”臂：训练和验证各步的损失等标量记录；不用来画终稿 S3。 |
| [training_summary.json](../artifacts/part3_hup060_actor_wgan_v1/ablation_full_seed20261011_v1/training_summary.json) | 旧短训“完整”臂：记录此旧臂的开关、选择步数和训练状态，可用来核对其身份。 |

#### `artifacts/part3_hup060_actor_wgan_v1/ablation_no_deviation_seed20261011_v1/`

| 文件 | 用途与适用范围 |
|---|---|
| [frozen_actor_wgan.pt](../artifacts/part3_hup060_actor_wgan_v1/ablation_no_deviation_seed20261011_v1/frozen_actor_wgan.pt) | 旧短训“去粒子偏差反馈”臂：该臂的冻结参数，不是终稿 1,000 步训练选出的权重。 |
| [training_history.csv](../artifacts/part3_hup060_actor_wgan_v1/ablation_no_deviation_seed20261011_v1/training_history.csv) | 旧短训“去粒子偏差反馈”臂：训练和验证各步的损失等标量记录；不用来画终稿 S3。 |
| [training_summary.json](../artifacts/part3_hup060_actor_wgan_v1/ablation_no_deviation_seed20261011_v1/training_summary.json) | 旧短训“去粒子偏差反馈”臂：记录此旧臂的开关、选择步数和训练状态，可用来核对其身份。 |

#### `artifacts/part3_hup060_actor_wgan_v1/ablation_no_graph_spread_seed20261011_v1/`

| 文件 | 用途与适用范围 |
|---|---|
| [frozen_actor_wgan.pt](../artifacts/part3_hup060_actor_wgan_v1/ablation_no_graph_spread_seed20261011_v1/frozen_actor_wgan.pt) | 旧短训“去控制热核传播”臂：该臂的冻结参数，不是终稿 1,000 步训练选出的权重。 |
| [training_history.csv](../artifacts/part3_hup060_actor_wgan_v1/ablation_no_graph_spread_seed20261011_v1/training_history.csv) | 旧短训“去控制热核传播”臂：训练和验证各步的损失等标量记录；不用来画终稿 S3。 |
| [training_summary.json](../artifacts/part3_hup060_actor_wgan_v1/ablation_no_graph_spread_seed20261011_v1/training_summary.json) | 旧短训“去控制热核传播”臂：记录此旧臂的开关、选择步数和训练状态，可用来核对其身份。 |

#### `artifacts/part3_hup060_actor_wgan_v1/ablation_no_wgan_seed20261011_v1/`

| 文件 | 用途与适用范围 |
|---|---|
| [frozen_actor_wgan.pt](../artifacts/part3_hup060_actor_wgan_v1/ablation_no_wgan_seed20261011_v1/frozen_actor_wgan.pt) | 旧短训“去 WGAN”臂：该臂的冻结参数，不是终稿 1,000 步训练选出的权重。 |
| [training_history.csv](../artifacts/part3_hup060_actor_wgan_v1/ablation_no_wgan_seed20261011_v1/training_history.csv) | 旧短训“去 WGAN”臂：训练和验证各步的损失等标量记录；不用来画终稿 S3。 |
| [training_summary.json](../artifacts/part3_hup060_actor_wgan_v1/ablation_no_wgan_seed20261011_v1/training_summary.json) | 旧短训“去 WGAN”臂：记录此旧臂的开关、选择步数和训练状态，可用来核对其身份。 |

#### `artifacts/part3_hup060_actor_wgan_v1/matched_ablation_run02_development_v1/`

| 文件 | 用途与适用范围 |
|---|---|
| [ablation_contrasts_vs_full.csv](../artifacts/part3_hup060_actor_wgan_v1/matched_ablation_run02_development_v1/ablation_contrasts_vs_full.csv) | 旧短训消融，各通道相对该版本 Full 的两类 W1 增量；不能替代终稿图 6。 |
| [ablation_per_channel.csv](../artifacts/part3_hup060_actor_wgan_v1/matched_ablation_run02_development_v1/ablation_per_channel.csv) | 旧短训消融逐通道两类 W1 与通道身份，用于旧评价追溯。 |
| [ablation_rollouts.npz](../artifacts/part3_hup060_actor_wgan_v1/matched_ablation_run02_development_v1/ablation_rollouts.npz) | 旧短训消融各臂的配对模拟轨迹、参考和控制输入；不能用于重建终稿 Full700。 |
| [ablation_summary.csv](../artifacts/part3_hup060_actor_wgan_v1/matched_ablation_run02_development_v1/ablation_summary.csv) | 旧短训消融的自由、Full 与各去组件臂的全通道/分组均值和输入代价。 |
| [evaluation_summary.json](../artifacts/part3_hup060_actor_wgan_v1/matched_ablation_run02_development_v1/evaluation_summary.json) | 旧短训消融的模型与权重指纹、公平比较规则、噪声重构和评价摘要。 |

#### `artifacts/part3_hup060_actor_wgan_v1/seed20261011_adv050_anchor020/`

| 文件 | 用途与适用范围 |
|---|---|
| [frozen_actor_wgan.pt](../artifacts/part3_hup060_actor_wgan_v1/seed20261011_adv050_anchor020/frozen_actor_wgan.pt) | 较早候选控制器的冻结权重；该文件不是终稿 HUP060 的 update 700 权重。 |

#### `artifacts/part3_hup060_actor_wgan_v1/seed20261011_adv050_anchor020/run02_development_evaluation/`

| 文件 | 用途与适用范围 |
|---|---|
| [evaluation_summary.json](../artifacts/part3_hup060_actor_wgan_v1/seed20261011_adv050_anchor020/run02_development_evaluation/evaluation_summary.json) | 封存的原策略/候选比较的评价窗口与权重指纹，不是终稿 Full700 的评价报告。 |
| [paired_comparison.npz](../artifacts/part3_hup060_actor_wgan_v1/seed20261011_adv050_anchor020/run02_development_evaluation/paired_comparison.npz) | 配对评估包：run-02 实测、自由分支、旧受控分支和参考。自由分支用于终稿图 2/3 的对齐和 HUP060 配对回放；旧受控分支不代表新 Full。 |

#### `artifacts/part3_hup060_actor_wgan_v1/seed20261011_adv050_anchor020/`

| 文件 | 用途与适用范围 |
|---|---|
| [training_history.csv](../artifacts/part3_hup060_actor_wgan_v1/seed20261011_adv050_anchor020/training_history.csv) | 较早候选策略的逐步 critic、actor、验证日志；终稿训练曲线另用 S3 源表。 |
| [training_summary.json](../artifacts/part3_hup060_actor_wgan_v1/seed20261011_adv050_anchor020/training_summary.json) | 较早候选策略的训练状态、选择规则及选中步数，用于追溯该候选。 |

#### `artifacts/part3_hup060_causal_synthesis_contract_v1/`

| 文件 | 用途与适用范围 |
|---|---|
| [manifest.json](../artifacts/part3_hup060_causal_synthesis_contract_v1/manifest.json) | 列出因果合成输入的来源、允许/禁止键与过去上下文出处，把训练信息同评价未来分开。 |
| [synthesis_only_inputs.npz](../artifacts/part3_hup060_causal_synthesis_contract_v1/synthesis_only_inputs.npz) | 给训练用的过去上下文、run-01 参考、选中列和窗起点等；作为模型和控制器共同的因果输入契约。 |

#### `artifacts/part3_hup060_neural_hjb_fp/physical_residual_identity_run02_context3_frozen_e5_v1/`

| 文件 | 用途与适用范围 |
|---|---|
| [per_node_metrics.csv](../artifacts/part3_hup060_neural_hjb_fp/physical_residual_identity_run02_context3_frozen_e5_v1/per_node_metrics.csv) | 早期神经 HJB/FP 实验的逐节点指标及方差；不是终稿 Full 的通道结论。 |
| [summary.json](../artifacts/part3_hup060_neural_hjb_fp/physical_residual_identity_run02_context3_frozen_e5_v1/summary.json) | 早期 HJB/FP 数值方案、输入、优化目标与评价的历史说明；终稿 actor 不能按该方案解释。 |
| [test_rollout.npz](../artifacts/part3_hup060_neural_hjb_fp/physical_residual_identity_run02_context3_frozen_e5_v1/test_rollout.npz) | 封存模拟的多臂数据；图 3 重拟合指定读取经哈希验证的 uncontrolled_scaled 分支以重构同一噪声，不使用旧策略作终稿 Full。 |

#### `artifacts/part3_hup060_sequential_covariance_v1/run02_context3_markov_precision_joint_v1/`

| 文件 | 用途与适用范围 |
|---|---|
| [frozen_actor.pt](../artifacts/part3_hup060_sequential_covariance_v1/run02_context3_markov_precision_joint_v1/frozen_actor.pt) | 旧顺序协方差控制器权重；新训练只核对其指纹用于来源保护，不以其初始化。 |
| [paired_rollout.npz](../artifacts/part3_hup060_sequential_covariance_v1/run02_context3_markov_precision_joint_v1/paired_rollout.npz) | 旧控制器配对轨迹，作为新流程的指纹保护输入；不是终稿受控评价包。 |
| [summary.json](../artifacts/part3_hup060_sequential_covariance_v1/run02_context3_markov_precision_joint_v1/summary.json) | 旧顺序协方差控制的配置、建模范围、验证损失和输入诊断。 |
| [training_history.csv](../artifacts/part3_hup060_sequential_covariance_v1/run02_context3_markov_precision_joint_v1/training_history.csv) | 旧策略按 epoch 记录均值、对数方差、分位数等训练项，仅供历史追溯。 |

#### `artifacts/v2/qc/`

| 文件 | 用途与适用范围 |
|---|---|
| [patient_split_proposal.csv](../artifacts/v2/qc/patient_split_proposal.csv) | 受试者/发作文件的拆分 QC 表：训练/测试 run、内验证折和时间间隔。HUP060 入口按配置仅选本病人 run-01/run-02。 |

### 图源表与流水线导出（output/）


#### `output/`

| 文件 | 用途与适用范围 |
|---|---|
| [README.md](../output/README.md) | 流水线输出索引，说明旧目录号与新图号的关系；真正的投稿图按 publication/manifest.json 排序。 |

#### `output/part1/figure_01/`

| 文件 | 用途与适用范围 |
|---|---|
| [hup060_part1_plv_network_selection.pdf](../output/part1/figure_01/hup060_part1_plv_network_selection.pdf) | 终稿图 8：HUP060 网络、中心性、邻接矩阵与拉普拉斯；PDF 排版输出，可阅读或核对；提交原件统一在 publication/figures/。 |
| [hup060_part1_plv_network_selection.png](../output/part1/figure_01/hup060_part1_plv_network_selection.png) | 终稿图 8：HUP060 网络、中心性、邻接矩阵与拉普拉斯；PNG 位图预览，用于屏幕和幻灯片。 |
| [hup060_part1_plv_network_selection.svg](../output/part1/figure_01/hup060_part1_plv_network_selection.svg) | 终稿图 8：HUP060 网络、中心性、邻接矩阵与拉普拉斯；SVG 矢量版本，可查看线条、分组和文字。 |
| [hup060_part1_plv_network_selection_legend.md](../output/part1/figure_01/hup060_part1_plv_network_selection_legend.md) | 网络图图例的文字版本，说明颜色、节点身份和连边含义。 |

#### `output/part1/source_data/figure_01/`

| 文件 | 用途与适用范围 |
|---|---|
| [hup060_adjacency_matrix.csv](../output/part1/source_data/figure_01/hup060_adjacency_matrix.csv) | 有序通道 × 通道的加权邻接矩阵 A；行列按同一电极顺序。 |
| [hup060_connected_plv_edges.csv](../output/part1/source_data/figure_01/hup060_connected_plv_edges.csv) | 保留边的端点与多频段 PLV 权重；用于图 8 的已连通骨架。 |
| [hup060_laplacian_matrix.csv](../output/part1/source_data/figure_01/hup060_laplacian_matrix.csv) | 与邻接表同序的图拉普拉斯 L=D−A，可用于核验图算子。 |
| [hup060_plv_nodes_and_selection.csv](../output/part1/source_data/figure_01/hup060_plv_nodes_and_selection.csv) | 每个接触点的坐标、三种中心性、综合得分、阈值、选点及临床注释，供重画图 8。 |
| [method_and_results_zh.md](../output/part1/source_data/figure_01/method_and_results_zh.md) | HUP060 构图、中心性与选点统计的中文背景说明。 |
| [summary.json](../output/part1/source_data/figure_01/summary.json) | 构图结果摘要：节点和连边数量、网络密度、选择阈值及选点重叠情况。 |

#### `output/part2/figure_02/`

| 文件 | 用途与适用范围 |
|---|---|
| [hup060_fixed_context3_particle0_prediction_distribution_error_3x3.pdf](../output/part2/figure_02/hup060_fixed_context3_particle0_prediction_distribution_error_3x3.pdf) | 终稿图 2：代表通道自由预测、分布与轨迹误差；PDF 排版输出，可阅读或核对；提交原件统一在 publication/figures/。 |
| [hup060_fixed_context3_particle0_prediction_distribution_error_3x3.png](../output/part2/figure_02/hup060_fixed_context3_particle0_prediction_distribution_error_3x3.png) | 终稿图 2：代表通道自由预测、分布与轨迹误差；PNG 位图预览，用于屏幕和幻灯片。 |
| [hup060_fixed_context3_particle0_prediction_distribution_error_3x3.svg](../output/part2/figure_02/hup060_fixed_context3_particle0_prediction_distribution_error_3x3.svg) | 终稿图 2：代表通道自由预测、分布与轨迹误差；SVG 矢量版本，可查看线条、分组和文字。 |
| [selection_and_caption.json](../output/part2/figure_02/selection_and_caption.json) | 图 2 展示三通道、固定粒子/时间窗及其预测误差；是显示规则和图注数据，不改变模型。 |

#### `output/part2/figure_03/`

| 文件 | 用途与适用范围 |
|---|---|
| [hup060_context3_all36_distribution_plate_6x6.pdf](../output/part2/figure_03/hup060_context3_all36_distribution_plate_6x6.pdf) | 终稿图 S1：全 36 通道的预测与实测幅度分布；PDF 排版输出，可阅读或核对；提交原件统一在 publication/figures/。 |
| [hup060_context3_all36_distribution_plate_6x6.png](../output/part2/figure_03/hup060_context3_all36_distribution_plate_6x6.png) | 终稿图 S1：全 36 通道的预测与实测幅度分布；PNG 位图预览，用于屏幕和幻灯片。 |
| [hup060_context3_all36_distribution_plate_6x6.svg](../output/part2/figure_03/hup060_context3_all36_distribution_plate_6x6.svg) | 终稿图 S1：全 36 通道的预测与实测幅度分布；SVG 矢量版本，可查看线条、分组和文字。 |

#### `output/part2/figure_04/`

| 文件 | 用途与适用范围 |
|---|---|
| [hup060_context3_all36_distribution_w1_summary.pdf](../output/part2/figure_04/hup060_context3_all36_distribution_w1_summary.pdf) | 终稿图 S2：36 通道的预测分布距离、均值和标准差误差；PDF 排版输出，可阅读或核对；提交原件统一在 publication/figures/。 |
| [hup060_context3_all36_distribution_w1_summary.png](../output/part2/figure_04/hup060_context3_all36_distribution_w1_summary.png) | 终稿图 S2：36 通道的预测分布距离、均值和标准差误差；PNG 位图预览，用于屏幕和幻灯片。 |
| [hup060_context3_all36_distribution_w1_summary.svg](../output/part2/figure_04/hup060_context3_all36_distribution_w1_summary.svg) | 终稿图 S2：36 通道的预测分布距离、均值和标准差误差；SVG 矢量版本，可查看线条、分组和文字。 |

#### `output/part2/figure_05/`

| 文件 | 用途与适用范围 |
|---|---|
| [hup060_context3_1s_free_state_delay_graph_ablation.pdf](../output/part2/figure_05/hup060_context3_1s_free_state_delay_graph_ablation.pdf) | 终稿图 3：三通道上四个嵌套预测模型的分布比较；PDF 排版输出，可阅读或核对；提交原件统一在 publication/figures/。 |
| [hup060_context3_1s_free_state_delay_graph_ablation.png](../output/part2/figure_05/hup060_context3_1s_free_state_delay_graph_ablation.png) | 终稿图 3：三通道上四个嵌套预测模型的分布比较；PNG 位图预览，用于屏幕和幻灯片。 |
| [hup060_context3_1s_free_state_delay_graph_ablation.svg](../output/part2/figure_05/hup060_context3_1s_free_state_delay_graph_ablation.svg) | 终稿图 3：三通道上四个嵌套预测模型的分布比较；SVG 矢量版本，可查看线条、分组和文字。 |

#### `output/part2/source_data/figure_05/`

| 文件 | 用途与适用范围 |
|---|---|
| [fixed_context_ablation_density_curves.csv](../output/part2/source_data/figure_05/fixed_context_ablation_density_curves.csv) | 图 3 三个通道的幅度网格和分布密度曲线，比较嵌套预测器与记录。 |
| [fixed_context_ablation_metrics.csv](../output/part2/source_data/figure_05/fixed_context_ablation_metrics.csv) | 图 3 嵌套预测器的逐通道指标；从全 36 个通道复算各臂平均占据 W1。 |
| [selected_w1.csv](../output/part2/source_data/figure_05/selected_w1.csv) | 图 3 三个展示通道 × 四臂的占据 W1 小表，供逐图快速对读。 |
| [unified_ablation_summary.json](../output/part2/source_data/figure_05/unified_ablation_summary.json) | 固定预测消融的配置、分支对齐和源数据核验信息；四臂共享窗和噪声。 |

#### `output/part2/source_data/figures_02_04/`

| 文件 | 用途与适用范围 |
|---|---|
| [all36_distribution_curves.csv](../output/part2/source_data/figures_02_04/all36_distribution_curves.csv) | S1 全 36 通道的标准化幅度网格与自由预测、实测密度，不等同于原始 EDF。 |
| [all36_distribution_metrics.csv](../output/part2/source_data/figures_02_04/all36_distribution_metrics.csv) | S2 全 36 通道预测对记录的占据 W1、均值/标准差和绝对误差，以及选点属性。 |
| [representative_distribution_curves.csv](../output/part2/source_data/figures_02_04/representative_distribution_curves.csv) | 图 2 的三通道实测/预测分布曲线；粒子群与整窗共同构成预测占据律。 |
| [representative_metrics.csv](../output/part2/source_data/figures_02_04/representative_metrics.csv) | 图 2 的通道误差与排序：MAE、RMSE、归一化误差、相关系数、占据 W1 等。 |
| [representative_trajectory_and_error.csv](../output/part2/source_data/figures_02_04/representative_trajectory_and_error.csv) | 图 2 的固定粒子逐时实测、预测、有符号差和绝对差，用于轨迹与误差面板。 |
| [unified_protocol_summary.json](../output/part2/source_data/figures_02_04/unified_protocol_summary.json) | 当前零输入分支的窗、采样率、粒子数与来源；预测与控制比较用它对齐。 |

#### `output/part3/figure_06/`

| 文件 | 用途与适用范围 |
|---|---|
| [figure_contract.json](../output/part3/figure_06/figure_contract.json) | 图 4 的作图契约：窗口、通道、对照、图元和版式，防止重画时换窗换通道。 |
| [hup060_actor_wgan_mfc_preview.pdf](../output/part3/figure_06/hup060_actor_wgan_mfc_preview.pdf) | 终稿图 4：RPFa3、RPFa2、RAFa4 的控制轨迹、分布与输入；PDF 排版输出，可阅读或核对；提交原件统一在 publication/figures/。 |
| [hup060_actor_wgan_mfc_preview.png](../output/part3/figure_06/hup060_actor_wgan_mfc_preview.png) | 终稿图 4：RPFa3、RPFa2、RAFa4 的控制轨迹、分布与输入；PNG 位图预览，用于屏幕和幻灯片。 |
| [hup060_actor_wgan_mfc_preview.svg](../output/part3/figure_06/hup060_actor_wgan_mfc_preview.svg) | 终稿图 4：RPFa3、RPFa2、RAFa4 的控制轨迹、分布与输入；SVG 矢量版本，可查看线条、分组和文字。 |

#### `output/part3/figure_07/`

| 文件 | 用途与适用范围 |
|---|---|
| [figure_contract_v2.json](../output/part3/figure_07/figure_contract_v2.json) | 终稿图 6 的组件消融面板说明、统计口径和数据来源；没有重新训练模型。 |
| [hup060_matched_mfc_ablation_summary_v2.pdf](../output/part3/figure_07/hup060_matched_mfc_ablation_summary_v2.pdf) | 终稿图 6：同预算下去掉控制器组件后的指标对比；PDF 排版输出，可阅读或核对；提交原件统一在 publication/figures/。 |
| [hup060_matched_mfc_ablation_summary_v2.png](../output/part3/figure_07/hup060_matched_mfc_ablation_summary_v2.png) | 终稿图 6：同预算下去掉控制器组件后的指标对比；PNG 位图预览，用于屏幕和幻灯片。 |
| [hup060_matched_mfc_ablation_summary_v2.svg](../output/part3/figure_07/hup060_matched_mfc_ablation_summary_v2.svg) | 终稿图 6：同预算下去掉控制器组件后的指标对比；SVG 矢量版本，可查看线条、分组和文字。 |

#### `output/part3/figure_08/`

| 文件 | 用途与适用范围 |
|---|---|
| [hup060_actor_wgan_all36_distribution_grid.pdf](../output/part3/figure_08/hup060_actor_wgan_all36_distribution_grid.pdf) | 终稿图 5：HUP060 全 36 通道受控分布图；PDF 排版输出，可阅读或核对；提交原件统一在 publication/figures/。 |
| [hup060_actor_wgan_all36_distribution_grid.png](../output/part3/figure_08/hup060_actor_wgan_all36_distribution_grid.png) | 终稿图 5：HUP060 全 36 通道受控分布图；PNG 位图预览，用于屏幕和幻灯片。 |
| [hup060_actor_wgan_all36_distribution_grid.svg](../output/part3/figure_08/hup060_actor_wgan_all36_distribution_grid.svg) | 终稿图 5：HUP060 全 36 通道受控分布图；SVG 矢量版本，可查看线条、分组和文字。 |

#### `output/part3/figure_09/`

| 文件 | 用途与适用范围 |
|---|---|
| [HUP060_controller_baselines_mpc_complete.pdf](../output/part3/figure_09/HUP060_controller_baselines_mpc_complete.pdf) | 终稿图 7：Full、MPC、常规输入及噪声/失配比较；PDF 排版输出，可阅读或核对；提交原件统一在 publication/figures/。 |
| [HUP060_controller_baselines_mpc_complete.png](../output/part3/figure_09/HUP060_controller_baselines_mpc_complete.png) | 终稿图 7：Full、MPC、常规输入及噪声/失配比较；PNG 位图预览，用于屏幕和幻灯片。 |
| [HUP060_controller_baselines_mpc_complete.svg](../output/part3/figure_09/HUP060_controller_baselines_mpc_complete.svg) | 终稿图 7：Full、MPC、常规输入及噪声/失配比较；SVG 矢量版本，可查看线条、分组和文字。 |
| [figure_contract.json](../output/part3/figure_09/figure_contract.json) | 图 7 的面板、格式、共享条件和适用数据范围；固定对照口径。 |

#### `output/part3/figure_10/`

| 文件 | 用途与适用范围 |
|---|---|
| [HUP060_WGANGP_loss_original_style_e1000.pdf](../output/part3/figure_10/HUP060_WGANGP_loss_original_style_e1000.pdf) | 终稿图 S3：Full 的训练过程与损失记录；PDF 排版输出，可阅读或核对；提交原件统一在 publication/figures/。 |
| [HUP060_WGANGP_loss_original_style_e1000.png](../output/part3/figure_10/HUP060_WGANGP_loss_original_style_e1000.png) | 终稿图 S3：Full 的训练过程与损失记录；PNG 位图预览，用于屏幕和幻灯片。 |
| [HUP060_WGANGP_loss_original_style_e1000.svg](../output/part3/figure_10/HUP060_WGANGP_loss_original_style_e1000.svg) | 终稿图 S3：Full 的训练过程与损失记录；SVG 矢量版本，可查看线条、分组和文字。 |

#### `output/part3/source_data/figure_06/`

| 文件 | 用途与适用范围 |
|---|---|
| [source_data_control_densities.csv](../output/part3/source_data/figure_06/source_data_control_densities.csv) | 按面板、通道、角色及轨迹组给出的标准化信号幅度密度；这里的 density 不是刺激命令密度。 |
| [source_data_representative_controls.csv](../output/part3/source_data/figure_06/source_data_representative_controls.csv) | 按代表通道、时间、输入定义（命令或有效输入）及固定粒子列出的控制序列。 |
| [source_data_representative_densities.csv](../output/part3/source_data/figure_06/source_data_representative_densities.csv) | 代表通道各比较组的幅度网格与密度，用于比较相同窗口的占据分布。 |
| [source_data_representative_trajectories.csv](../output/part3/source_data/figure_06/source_data_representative_trajectories.csv) | 代表通道各比较组的固定粒子时间轨迹、标准化幅值与通道角色。 |

#### `output/part3/source_data/figure_07/`

| 文件 | 用途与适用范围 |
|---|---|
| [ablation_aggregation_qa.json](../output/part3/source_data/figure_07/ablation_aggregation_qa.json) | 终稿图 6 汇总所依赖的四臂权重指纹、选中轮次、起始参数与更新预算审计；与图源 CSV 联查。 |
| [ablation_contrasts_vs_full.csv](../output/part3/source_data/figure_07/ablation_contrasts_vs_full.csv) | 图 6：每个去组件臂在每通道相对于终稿 Full 的逐时/占据 W1 差值。 |
| [ablation_per_channel.csv](../output/part3/source_data/figure_07/ablation_per_channel.csv) | 图 6：各臂 × 各通道的逐时/占据 W1 和是否直接输入，支持独立统计通道数。 |
| [ablation_rollouts.npz](../output/part3/source_data/figure_07/ablation_rollouts.npz) | 历史短训轨迹副本，不是本目录三张终稿 CSV 的底层完整重训评价包；不要用它重算 Full700。 |
| [ablation_summary.csv](../output/part3/source_data/figure_07/ablation_summary.csv) | 图 6：终稿四臂与自由基线的全网/分组 W1、恢复率、输入幅值和选中步数。 |
| [evaluation_summary.json](../output/part3/source_data/figure_07/evaluation_summary.json) | 历史短训消融评价说明，旧 Full 权重以 684af6… 开头。终稿图 6 请读同目录的三张汇总/对照 CSV 与 ablation_aggregation_qa.json。 |

#### `output/part3/source_data/figure_08/`

| 文件 | 用途与适用范围 |
|---|---|
| [source_data_actor_wgan_all36_densities.csv](../output/part3/source_data/figure_08/source_data_actor_wgan_all36_densities.csv) | 全 36 通道下四组幅度分布的绘图点；图 5 以同名通道配到指标表。 |
| [source_data_all36_metrics.csv](../output/part3/source_data/figure_08/source_data_all36_metrics.csv) | 图 5 的通道标注：直接输入标志、自由/Full 到参考的占据 W1 及参考/两臂的均值和标准差。 |
| [source_data_control_densities.csv](../output/part3/source_data/figure_08/source_data_control_densities.csv) | 按面板、通道、角色及轨迹组给出的标准化信号幅度密度；这里的 density 不是刺激命令密度。 |
| [source_data_effective_control_map.csv](../output/part3/source_data/figure_08/source_data_effective_control_map.csv) | 直接输入通道 → 目标通道的单步映射系数，区分命令位置与传播后受影响的节点。 |

#### `output/part3/source_data/figure_09_trivial_baselines/`

| 文件 | 用途与适用范围 |
|---|---|
| [diffusion_scale_sensitivity.csv](../output/part3/source_data/figure_09_trivial_baselines/diffusion_scale_sensitivity.csv) | 图 7 噪声敏感性：不同自由扩散尺度下的全网与分组指标，不是新控制器。 |
| [experiment_summary.json](../output/part3/source_data/figure_09_trivial_baselines/experiment_summary.json) | 基线比较的窗、粒子、扩散尺度、配对噪声及阻尼参数等实验口径。 |
| [linear_damping_gain_screen.csv](../output/part3/source_data/figure_09_trivial_baselines/linear_damping_gain_screen.csv) | 各阻尼增益的距离、恢复率和输入负担，支持审计阻尼基线的增益选择。 |
| [location_scale_moment_audit.csv](../output/part3/source_data/figure_09_trivial_baselines/location_scale_moment_audit.csv) | 按通道将自由律相对参考的初始差异分析为位置、尺度和剩余形状部分；不是治疗结局。 |

#### `output/part3/source_data/figure_09_trivial_baselines/physicad/`

| 文件 | 用途与适用范围 |
|---|---|
| [README.md](../output/part3/source_data/figure_09_trivial_baselines/physicad/README.md) | 图 7 最终六面板的输入表、参数口径和重画方法；旧目录编号 09 不是终稿图 9。 |
| [controller_endpoints.csv](../output/part3/source_data/figure_09_trivial_baselines/physicad/controller_endpoints.csv) | 图 7：各比较臂的逐时 W1、占据 W1 和命令 RMS 三列核心终点。 |
| [damping_scan.csv](../output/part3/source_data/figure_09_trivial_baselines/physicad/damping_scan.csv) | 图 7 精简阻尼扫描：增益、输入 RMS、平均占据 W1。 |
| [diffusion_scan.csv](../output/part3/source_data/figure_09_trivial_baselines/physicad/diffusion_scan.csv) | 图 7 精简噪声扫描：尺度对应到发作前目标及实测发作窗的两种占据距离。 |
| [initial_mismatch.csv](../output/part3/source_data/figure_09_trivial_baselines/physicad/initial_mismatch.csv) | 图 7 初始失配：通道到参考的距离、位置/尺度/剩余形状贡献及标准差比。 |
| [pooled_width_errors.csv](../output/part3/source_data/figure_09_trivial_baselines/physicad/pooled_width_errors.csv) | 图 7 分布宽度面板：36 个通道分别在无输入、Full、MPC 下的标准差误差。 |
| [primary_contact_endpoints.csv](../output/part3/source_data/figure_09_trivial_baselines/physicad/primary_contact_endpoints.csv) | 图 7 各控制臂逐通道的逐时/占据 W1、标准差差距和均值差距。 |

#### `output/part3/source_data/figure_09_trivial_baselines/`

| 文件 | 用途与适用范围 |
|---|---|
| [primary_baselines_per_channel.csv](../output/part3/source_data/figure_09_trivial_baselines/primary_baselines_per_channel.csv) | 基线比较的逐通道距离及是否直接输入，支持分组选中/未选中通道。 |
| [random_input_per_channel.csv](../output/part3/source_data/figure_09_trivial_baselines/random_input_per_channel.csv) | 不同随机输入、技术随机种子及通道的 W1；种子不视为额外患者。 |
| [random_input_seed_metrics.csv](../output/part3/source_data/figure_09_trivial_baselines/random_input_seed_metrics.csv) | 随机输入按技术种子汇总的全网及分组距离/恢复率，报告随机性波动。 |
| [trivial_baseline_summary.csv](../output/part3/source_data/figure_09_trivial_baselines/trivial_baseline_summary.csv) | 各基线的选择规则、全网/分组距离、降幅与输入代价；含传统对照。 |

#### `output/part3/source_data/figure_10_loss/`

| 文件 | 用途与适用范围 |
|---|---|
| [HUP060_WGANGP_loss_source.csv](../output/part3/source_data/figure_10_loss/HUP060_WGANGP_loss_source.csv) | S3 的逐更新损失、critic、学习率与开发验证标量；可直接重画，不需要加载策略权重。 |
| [training_contract.json](../output/part3/source_data/figure_10_loss/training_contract.json) | 终稿 HUP060 训练预算、种子、学习率、critic 与验证频率等配置和科学内核指纹。 |
| [training_summary.json](../output/part3/source_data/figure_10_loss/training_summary.json) | 终稿 HUP060 Full 的摘要：训练 1,000 步、选中第 700 步、验证分数及是否加载 teacher。 |

#### `output/part3/source_data/figures_06_08/`

| 文件 | 用途与适用范围 |
|---|---|
| [HISTORICAL_INPUT_NOTICE.json](../output/part3/source_data/figures_06_08/HISTORICAL_INPUT_NOTICE.json) | 指出本目录旧 paired_comparison.npz 与 training_history.csv 不能当作当前受控结果；列明新权重和 S3 源表。 |
| [channel_metrics.csv](../output/part3/source_data/figures_06_08/channel_metrics.csv) | 终稿 HUP060 的 36 行主验收表：自由用 free，当前 Full 用 fresh，paper 为旧比较列；逐时与占据 W1 分开汇总。 |
| [current_results.json](../output/part3/source_data/figures_06_08/current_results.json) | HUP060 终稿指标的单位、权重哈希、指标列与目标值，以及 HUP065/080 的独立结果索引。 |
| [evaluation_summary.json](../output/part3/source_data/figures_06_08/evaluation_summary.json) | 终稿模型 Full700 的单窗冻结评价摘要，记录所选权重、噪声重构、零输入回放误差及总体 W1。 |
| [figure_metrics.csv](../output/part3/source_data/figures_06_08/figure_metrics.csv) | HUP060 的逐通道绘图指标副本，含 free/paper/fresh 三套字段；验收以 channel_metrics.csv 为入口。 |
| [paired_comparison.npz](../output/part3/source_data/figures_06_08/paired_comparison.npz) | 既有配对数据：为自由分支/配对噪声提供依据，不得把旧 candidate_controlled_scaled 当终稿 Full。 |
| [source_data_actor_wgan_all36_densities.csv](../output/part3/source_data/figures_06_08/source_data_actor_wgan_all36_densities.csv) | 全 36 通道下四组幅度分布的绘图点；图 5 以同名通道配到指标表。 |
| [source_data_representative_controls.csv](../output/part3/source_data/figures_06_08/source_data_representative_controls.csv) | 早期展示通道（含 RA3）的源表；按代表通道、时间、输入定义（命令或有效输入）及固定粒子列出的控制序列。 终稿图 4 要用 figure_06/ 的 RPFa2 版。 |
| [source_data_representative_densities.csv](../output/part3/source_data/figures_06_08/source_data_representative_densities.csv) | 早期展示通道（含 RA3）的源表；代表通道各比较组的幅度网格与密度，用于比较相同窗口的占据分布。 终稿图 4 要用 figure_06/ 的 RPFa2 版。 |
| [source_data_representative_trajectories.csv](../output/part3/source_data/figures_06_08/source_data_representative_trajectories.csv) | 早期展示通道（含 RA3）的源表；代表通道各比较组的固定粒子时间轨迹、标准化幅值与通道角色。 终稿图 4 要用 figure_06/ 的 RPFa2 版。 |
| [training_history.csv](../output/part3/source_data/figures_06_08/training_history.csv) | 历史控制器日志，不能画终稿 S3；S3 使用 figure_10_loss/HUP060_WGANGP_loss_source.csv。 |
| [training_summary.json](../output/part3/source_data/figures_06_08/training_summary.json) | 终稿 HUP060 Full 的摘要：训练 1,000 步、选中第 700 步、验证分数及是否加载 teacher。 |

#### `output/physicad/`

| 文件 | 用途与适用范围 |
|---|---|
| [Figures_2-4_RPFa2.pdf](../output/physicad/Figures_2-4_RPFa2.pdf) | 终稿图 2、3、4 的连续三页预览，依次是预测、预测器消融与控制；中间通道 RPFa2。 |
