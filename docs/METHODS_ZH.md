# 从终稿结果到下一次实验：GR-MFC 代码与方法交接

**目标**：先在新环境中核对论文，再有控制地改变算法。这个项目预测的是发作期信号，控制的却是模拟输出相对发作前参考的**分布**。控制器不是要复现下一秒真实发作波形，更没有任何实测“刺激后”轨迹。把这两种任务分开，是读代码的第一步。

基础版本是 2026-11-30 的 Overleaf 项目导出，主文档为 `main_physicaD_elsarticle.tex`。图 9 按 2026-12-07 的定稿更新；请在[图表清单](../publication/manifest.json)核对各 PDF 与来源。下文的图号均为**论文图号**，不是历史 Python 文件名中的数字。

## 1. 第一天先跑什么

以下命令均在仓库根目录执行。不要把新实验指向论文图目录。路径例子是占位符；PowerShell 中先切换到实际克隆目录。

```powershell
# 不需要 EEG 或训练环境：核验图和公开表，并从逐通道数据重新汇总论文主指标
python publication/reproduce.py verify
# 另装 Poppler 且 pdfinfo、pdftotext 在 PATH 时，附加图面核对
python publication/reproduce.py verify --layout
# 导出终稿图和精简公开表；上一级须已存在，目标目录须尚不存在
python publication/reproduce.py export --out ../paper-figures-and-tables
```

通过这三步，证明的是**终稿字节一致、公开数字内部一致**，不是从原始记录重新训练。若要重画或动模型，另建虚拟环境。下例使用[作者 Windows CPU / Python 3.12 的实测依赖锁](requirements-win-py312.txt)；仓库根的 [requirements-lock.txt](../requirements-lock.txt) 列主要科学计算包，不是所有平台的完整环境锁。图 9 用 Matplotlib 从两张公开表直接绘制；PDF 检查和下文的像素比对使用 PyMuPDF（作者版本 1.27.2.3），不要误装名称相近的 `fitz` 包。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r docs/requirements-win-py312.txt PyMuPDF==1.27.2.3
.\.venv\Scripts\Activate.ps1
python -B part3_mfc/test_tracking_mpc.py
python -B -m unittest discover -s patient_extensions/single_window_replay/tests -p "test_*.py"
```

两个测试用的是合成数据/输入契约，不读取病人轨迹。记录 Python、科学计算库、操作系统、线程数和 Git 提交。切换 BLAS、设备或库版本后，先核对误差与通道次序，再谈是否逐位相等。

## 2. 一次实验中的数据流

| 何时 | 可以使用什么 | 用途 |
|---|---|---|
| run-01，发作后 EDF 时间 [120,152) s | 本人 32 秒记录；256 Hz、8,192 帧 | 估计标准化参数、PCA、图和动力学。先用前 22 秒内拟合、留 2 秒间隔、末 8 秒内验证；最终用完整 32 秒重拟合。|
| run-01，发作前 [30,60) s | 30 段不重叠的一秒路径 | 前 15 段训练参考；后 15 段用于控制器选择，也作为报告距离的参考。这后半池不是独立于选择的最终检验集。|
| run-02，事先确定的一秒起点之前 | 紧邻预测边界的一秒真实历史 | 初始化状态、延迟缓冲和储备池；该窗口已知的过去可参与控制器合成。预先选定的是窗口，不是按结果选窗口。|
| run-02，从 EDF 133.85546875 s 起的 256 帧 | 隐藏的下一秒只在评估打开 | 无控制与受控各 32 条轨迹（16 对反向抽样），使用相同初态及创新；窗口中途不用实测状态重置。真实未来只用于评价预测。|

公开数据版本为 [OpenNeuro ds004100 v1.1.3](https://doi.org/10.18112/openneuro.ds004100.v1.1.3)，按项目 [DATA_NOTICE](../DATA_NOTICE.md) 独立取得。使用 EDF 实体及配套通道、坐标、事件等 sidecar，不是 Git-annex 指针。扩展病例脚本在两份记录中取 status=good ECoG 的交集并保持 run-01 通道顺序；因果 1–50 Hz 四阶带通、20 秒滤波预热、共平均参考、因果 FIR 将 512 Hz 降为 256 Hz。离线用于选点的分频/相位计算与在线预测预处理不是同一个滤波操作；不可对 run-02 未来做零相位滤波后再喂给控制器。

## 3. 动力学和反馈如何接起来

**第一步：定直接输入位置。** 五个频带（1–4、4–8、8–13、13–30、30–50 Hz）的 Hilbert 相位差产生每窗 PLV；每频带取窗间中位数，再跨带等权平均。用最大生成树保证连接，以强边补齐目标密度 0.10。节点强度、加权介数、特征向量中心性分别归一化后，以 0.30、0.60、0.10 加权。HUP060 严格选大于第 65 百分位的节点，得到 13/36；HUP065、HUP080 保持同一排名算法，代码按固定预算取前 32/64、76/96，并非三个病例都阈值截取同一百分比。SOZ/切除标签只做事后对照，不参与拟合或排序。入口：[HUP060 选点配置](../part1_network/config.yaml)、[扩展病例的 fit_run01.py](../patient_extensions/single_window_replay/dynamics/fit_run01.py)。

**第二步：拟合未来一步如何随机演化。** 给定标准化电极输出 $x_k$，在 run-01 学得 PCA 坐标 $z_k=P(x_k-c)$。输入特征包括当前坐标、1/8/32 帧延迟、来自**另一张宽带 PLV 图**的投影特征，以及 96 维泄漏型储备池记忆。固定随机储备池，训练两个岭回归头：一个拟合下一步增量，另一个由增量残差的对数平方学习条件噪声尺度。创新不是各坐标共用一条白噪声；用收缩后的残差相关矩阵保留横向依赖。实现见 [ResidualGraphRCSDE.fit 和扩散读出](../mfc_pipeline/part2_state_dependent_rc_sde.py) 以及 [宽带图构建](../mfc_pipeline/part2_data_pipeline.py)。

忽略批次下标，一步的读法是：

$$
z_{k+1}=z_k+\widehat{\Delta z}_k+s_\epsilon D_k R^{1/2}\epsilon_k+PKu_k,\quad
x_{k+1}=P^\top z_{k+1}+c+(I-P^\top P)Ku_k .
$$

$D_k$ 由条件噪声头给出；$K=\alpha_u\exp(-\tau_G L_{\rm rw}^{\top})S_{\mathcal A}^{\top}$ 把有限个直接命令送到所有电极。输出方程的最后一项恢复落在 PCA 子空间外的输入，不能在重构时随手丢掉。**动力学图特征**决定在无输入时怎样预测；**控制热核**决定命令当步送到哪里。将 $\tau_G$ 置零只会取消输入的即时图扩散，不等于移除了图特征或所有后续通道耦合。

| 冻结参数 | HUP060 | HUP065 | HUP080 |
|---|---:|---:|---:|
| PCA 维数 / 储备池单元 | 13 / 96 | 19 / 96 | 24 / 96 |
| 谱半径 / 泄漏率 / 图热核时间 | 0.40 / 0.10 / 0.50 | 同左 | 同左 |
| 有效创新尺度（代码；表中四舍五入为 0.8/1.0/1.0） | 0.79451175 | 1.25 × 0.79451175 | 1.25 × 0.79451175 |
| 每步输入尺度 $\alpha_u$ | 0.50 | 1.00 | 1.00 |
| 1,000 次更新中入选的 Full actor | 700 | 600 | 200 |

扩展病例固定 HUP060 的储备池结构与超参数（随机种子 11），重新拟合本人数据上的标准化、PCA、宽带图及两个读出头。用 run-01 做创新尺度网格验证和输入尺度短试；完整 actor 再从中性输出启动。HUP080 的 PCA 达到 24 维上限：0.95 是目标阈值，不是对三例都已解释至少 95% 方差的承诺。

**第三步：冻结动力学，只训练控制策略。** 第 $m$ 条粒子的命令写为 $u^{(m)}=\bar u+v^{(m)}$。共享分支读群体均值、对数方差、平均内部状态及前一命令；偏差分支另读本粒子相对群体的偏离。实现先把偏差提案中心化，使 $\sum_m v^{(m)}=0$，再按每个执行器的剩余幅度统一缩放偏差，保证每条命令 $|u_j^{(m)}|\le1.8$。共享输入在同一步移动中心；偏差反馈可通过与状态的交叉协方差改变宽度。这是均值场控制的核心：**粒子彼此通过经验分布相关，不能拆成 32 个独立单轨控制器**。入口：[StructuredSplineCovarianceActor](../mfc_pipeline/sequential_covariance_hjb.py)、[冻结批量递推](../mfc_pipeline/causal_ltv_particle_rollout.py)。

训练不是只靠 GAN：损失同时包括均值、对数方差、分位数（逐时、占据、跨通道投影）差异和命令能量、一二阶差分等惩罚；时间条件 critic 另提供带梯度惩罚的对抗梯度。默认 HUP060 actor/critic 学习率分别为 $3\times10^{-4}$、$10^{-4}$，24 次 critic 预热，此后每次 actor 更新配 3 次 critic 更新，共 1,000 / 3,024 次。固定初始化种子 20261011；验证采用固定噪声库，按三项相对初始化的加权分数选 checkpoint（经验损失 0.5、逐时及占据距离各 0.25），不直接拿训练最后一步。参见 [train_full_wgangp.py 的 setup/train](../part3_mfc/train_full_wgangp.py)、[law_objective 及距离函数](../part3_mfc/model_core.py)。

## 4. 数值怎样对账

预测时把 **free 与实测发作** 比；控制时把 **free、controlled 分别与同一患者的发作前参考池** 比。对第 $j$ 个通道，逐时 $W_1$ 是每一帧将 32 粒子与 15 参考段在同一帧的经验分布比较，再平均 256 帧；占据 $W_1$ 先在该通道分别合并所有帧与路径，再比较两份经验分布。两者均按通道等权平均，不把所有通道的电压直接混成一个分布。KDE 只画曲线，不用于距离。改善率用未舍入的均值计算 $100(1-D_{\rm controlled}/D_{\rm free})$，不是对逐通道百分比取平均。

| 病例 | 逐时 $W_1$：free → controlled | 占据 $W_1$：free → controlled | 改善率（逐时 / 占据） | 改善通道数（逐时 / 占据） | free 对实测的占据 $W_1$ |
|---|---|---|---|---|---:|
| HUP060 | 0.347 → 0.121 | 0.314 → 0.079 | 65.1% / 74.9% | 36 / 36（共 36） | 0.110 |
| HUP065 | 0.338 → 0.194 | 0.207 → 0.079 | 42.4% / 61.6% | 64 / 54（共 64） | 0.158 |
| HUP080 | 0.386 → 0.121 | 0.350 → 0.041 | 68.6% / 88.4% | 96 / 96（共 96） | 0.232 |

通道数是严格改善（相等不计）。HUP060 图 2 用固定粒子 0 画波形和绝对误差；HUP065/080 的波形 RMSE 则先取 32 条轨迹的均值。对于后两例，模型均值的 RMSE 优于末值保持，但前一秒实测分布比预测的占据分布更接近下一秒（0.101 对 0.158；0.135 对 0.232）。因此“把输出控制得更接近参考”并不意味着“波形预测更准”。

**按问题找图，而不是照文件名前缀猜图号**：

| 读者的问题 | 终稿图号及比较 |
|---|---|
| 管线与选点 | 1 是流程图，8 是 36 通道 PLV 与 13 个直接输入位置。9 比较四种排序各选 13 个输入时的临床覆盖、分布距离与命令 RMS。覆盖以 10 个带 SOZ 或切除标签的触点为分母。|
| 动力学是否忠实于记录 | 2 是三个示例通道；3 在相同窗/噪声下比较状态、加延迟、加图、再加储备池；S1/S2 是全 36 通道预测和误差。图 3 四臂的全通道平均占据 $W_1$ 依次为 0.178、0.144、0.158、0.110。|
| 控制改变了什么 | 4 是相同三通道的控制，5 是 HUP060 全 36 通道，S4/S5 分别是 HUP065 全 64、HUP080 全 96 通道，仅展示全通道受控分布。|
| 哪个组件重要，和什么比较 | 6 是分别去除偏差反馈、输入热核或 critic 的等预算控制消融；7 是替代策略、跟踪 MPC、噪声/尺度比较，并非新的联合去图特征实验；S3 是训练损失曲线及 checkpoint 选择记录。|

图 2–4 的代表通道固定为 RPFa3、RPFa2、RAFa4；其中 RPFa2 是事后选出的展示通道，不参与全通道统计。图 7 中 Full 与 MPC 的占据 $W_1$ 四舍五入后均为 0.079，命令 RMS 却分别为 0.673、0.518。不要将 MPC 错称为能量匹配；仅看一项舍入后的指标也不能判定两种策略等效。

## 5. 自己重画、重算或重训

**一键选择绘图范围。** 直接用根入口的论文图号。下列三种输入依赖不能互换；每条命令使用新的目标目录，在公开仓库之外生成结果。

| 你手上的材料 | 能完成什么 | 示例命令 |
|---|---|---|
| 仅完整仓库、无需科学计算包 | 取回全部 14 张投稿图；图 1 是概念框架，不是数值模型输出 | `python reproduce_all.py export --out ../submitted` |
| 仓库公开的逐通道评分、曲线、训练标量等 | 重新运算绘图程序：主图 2–9、附图 S1–S3；无须病人 EDF 或 Full 权重 | `python reproduce_all.py redraw --out ../redraw`；只画指定图用 `--fig S1 S2` 等 |
| HUP065/080 各自完整的单窗评估 NPZ | 重算每通道四种分布和 16 个指标，重画 S4 和 S5，不能仅用一行病例平均数反推曲线 | `python publication/redraw_supplement.py --figure S4 --input PATH/TO/eval_all64.npz --out ../check-S4 --compare-render`；S5 换病例、输入及目录 |

数值核验、像素核验、原文件哈希是三个不同标准。11 月 30 日交付时，主图 2–8、附图 S1–S3 从公开数据重画后，其文本和 144 dpi 像素均与当时终稿一致；其中图 5–8、S1–S3 的 PDF 原始字节也一致。S4/S5 从各自授权评估包重画，文本和 144 dpi 像素与终稿一致。12 月 7 日替换的图 9 应与仓库当前的 `publication/figures/Figure_9.pdf` 比较：`python -B reproduce_all.py redraw --fig 9 --compare-render --out ../checked-fig9`。其四种排序的 12 组配对噪声结果另有[独立重算入口](../publication/fig9/rescore.py)；原冻结评估中，与公开分数的最大绝对差为 $9.71\times10^{-17}$。全部图的输入和复现范围见[图表使用说明](../publication/README.md)。个体级派生曲线、采样轨迹、权重和日志仅在授权环境使用。

**只需重画 HUP060 的特征对照（图 3）**：从公共 source data 出发，不需要 EEG 或权重。使用新的输出目录，避免无意覆盖终稿。

```powershell
python part2_rc_sde/nested_ablation_source.py
python part2_rc_sde/figure_05_input_ablation.py --out ../my-fig3-redraw
```

PDF 哈希用于核对冻结稿件，不要求新版本绘图库输出的 PDF 元数据也一样。重画比较通道顺序、曲线、柱高和显示精度。若要从头生成四套预测的样本，另需匹配的 run-01 缓存、冻结模型、上下文和成对评估文件；见 [Part II 指南](../part2_rc_sde/README.md)。不可把“由汇总数重画”写成“重新拟合”。

**从数据跑 HUP065/HUP080**：准备 ds004100 v1.1.3 原始 BIDS 树，用两个独立的空结果目录。下面是完整 PowerShell 例子。先改数据根与私有工作目录，后者不得放在公开仓库内。

```powershell
$bidsRoot = 'D:/private/ds004100'
$workRoot = 'D:/private/grmfc-replay'
foreach ($subject in @('HUP065','HUP080')) {
    python patient_extensions/single_window_replay/prepare_inputs.py --subject $subject --bids-root $bidsRoot --output "$workRoot/$subject-inputs"
    if ($LASTEXITCODE) { throw "输入准备失败: $subject" }
    python patient_extensions/single_window_replay/run.py --subject $subject --input-map "$workRoot/$subject-inputs/input_map.json" --output "$workRoot/$subject-run" --through full
    if ($LASTEXITCODE) { throw "复跑失败: $subject" }
    python patient_extensions/single_window_replay/tests/check_private_dynamics.py --subject $subject --input-map "$workRoot/$subject-inputs/input_map.json" --output "$workRoot/$subject-run"
    if ($LASTEXITCODE) { throw "动力学核验失败: $subject" }
}
```

支持已有受信任的同格式分段 NPZ 或 `--zip-root`；见[输入约定与阶段说明](../patient_extensions/single_window_replay/README.md)。若报错，先跑 `--through check` 检查数据角色、通道顺序、单位、采样率与时钟，再看 `dynamics/fit_manifest.json`、噪声/输入尺度候选得分、选中 update 及通道指标。阶段运行不支持在非空输出目录上盲目“续训”。该适配器还校验 HUP060 核心脚本的哈希；新的模型或控制器应有新的实验配置与测试，不能靠取消校验伪装成原实验。

**本次扩展病例验证到哪里？** 从三份符合契约的预处理分段分别重拟合了两例的动力学和噪声校准；每例均有 8,127 对样本，PCA 为 19/24 维，所核对的图与选点数组一致，4 个候选噪声系数的验证分数最大差为 0。终稿 S4/S5 则另外从评价 NPZ 重画、逐通道比较。二者不等价于此次又从 EDF 预处理并重新训练了两例各 1,000 步。

**HUP060：精确回放 vs. 新训练。** 实测完整 Git 工作副本已具有 `train` / `paired` 模式的全部 4 / 5 个输入；只依靠该副本即可中性初始化、训练新控制器，并在冻结后评估。直接回放论文的 update 700 时，完整副本还缺**该次确切的 Full 权重和训练摘要**，两者须另行取得；不要误用旧实验的同名文件。用[输入准备工具](../tools/prepare_hup060.py)先核对：默认只做本地 SHA-256 检查，不下载、反序列化、训练或改动工程。稀疏克隆缺少实体时，请先取得完整副本，或提供有权使用的相同哈希文件。`--apply` 只写**新的库外私有目录**，不覆盖现有文件；准备完后由你显式启动训练/评估。

```powershell
$inputs = 'D:/private/trusted-project' # 保留 artifacts/... 的目录结构；不是 BIDS 根
$newRun = 'D:/private/060-new-training'
$replay = 'D:/private/060-published-replay'
python tools/prepare_hup060.py --mode paired
# 准备中性启动的新训练与训练后配对评估；只有准备返回 0 才执行后续命令
python tools/prepare_hup060.py --mode paired --apply $newRun
if ($LASTEXITCODE) { throw '新训练的输入不齐' }
python -B "$newRun/part3_mfc/train_full_wgangp.py" train --tag my_full_01 --epochs 1000 --seed 20261011 --threads 4
if ($LASTEXITCODE) { throw '训练未完成，不能评估' }
python -B "$newRun/part3_mfc/train_full_wgangp.py" evaluate --tag my_full_01 --threads 4

# 不重训，直接回放论文 Full；额外需要确切的 update 700 权重和原训练摘要
python tools/prepare_hup060.py --mode published --assets-root $inputs --apply $replay
if ($LASTEXITCODE) { throw '论文冻结回放的输入不齐' }
python -B "$replay/part3_mfc/train_full_wgangp.py" evaluate --tag fresh_seed20261011_e1000 --threads 4
if ($LASTEXITCODE) { throw '回放未完成' }
python tools/prepare_hup060.py --verify-replay "$replay/artifacts/part3_hup060_actor_wgan_v1/current_full_wgangp/runs/fresh_seed20261011_e1000/evaluation/evaluation_summary.json"
```

三种模式的区别：`train` 只需冻结动力学、合成契约和两个指纹哨兵（旧 actor/旧 rollout **只算哈希，不作训练或初始化输入**）；`paired` 再加入配对评估库，训练阶段不使用它；`published` 不训练，需正式 Full 权重（SHA-256 以 `98095248` 开头）及原始摘要。旧结果中同名的 actor 不可替代该权重。若只想用已获配对轨迹重算 MPC 等指标而不加载模型，见 [MPC 指南](../part3_mfc/TRACKING_MPC.md)。要重训 HUP060 **动力学本身**，另备原始数据、配置 `config_v2.yaml` 数据根，在独立私有副本运行 `python part2_rc_sde/part2_model.py train`。不要在来源不明的 joblib 或 Torch 文件上执行加载。

**此次实际验收（不是估计）：** 在两套独立的库外工作目录，用受信任的匹配输入运行：(1) 中性初始化一次 actor 更新、27 次 critic 更新，训练正常结束且冻结输入指纹未变；这只是训练通路冒烟检查，**没有从零重训 1,000 步**。(2) 用论文的 update 700 权重逐步回放，重新得到逐时 $W_1$ 0.3471287785 → 0.1210506060、占据 $W_1$ 0.3137938320 → 0.0788465386，两个指标均 36/36 改善。零输入路径重构最大绝对差为 $7.55\times10^{-15}$。读回放 JSON 时看 `*_fresh`（本次实际执行的控制器）而非 `*_paper`（此历史 runner 保存的更早比较臂）。这条核验验证的是受控仿真实现与论文数值，不是再次确认临床效果。

## 6. 接手后优先做的两个实验

1. **验证未选通道是否受益于图。** 先锁定患者、直接选点掩码、分组（直接/未直接选中）、窗口、初态和噪声库；做“有/无动力学图特征”×“有/无控制热核”的 2×2 对照。图特征切换后须重拟合受影响的动力学读出，再按相同训练预算为相应环境训练 actor；只切热核时固定动力学。预测看 free→实测的占据 $W_1$/RMSE，控制看 controlled→参考以及相对同臂 free 的改善，同时记录命令 RMS、饱和率。分别列出未选通道的配对差、改善数及分布，不从代表通道外推，也不要把“未直接选中”误解成“完全没有受网络影响”。
2. **验证泛化与长期性质。** 把这版视为每病例一个固定窗口的基线。下一版先登记新窗口/记录和主指标；训练、调参、最终报告三组数据分开，重复多种训练种子与成对噪声库，按患者/记录汇总。16 对反向粒子用于降低模拟方差，不是 32 个独立患者。若要声称稳定性，先定义要证明的是有界二阶矩、误差收缩还是不变分布，再验证相应漂移/增益条件。终稿给出的是条件性的连续时间刻画、输入限幅及一步均值/协方差恒等式；这些不自动推出闭环全局渐近稳定、训练收敛到最优或临床干预有效。

每次改动留存：Git 提交、输入数据版本/哈希、通道顺序和掩码、窗的绝对时间与样本边界、随机种子、模型/控制器选择准则、最终 checkpoint 与未舍入的逐通道指标。这样即使一个改动没有改善，也能区分是算法差异，还是输入和评估不再相同。
