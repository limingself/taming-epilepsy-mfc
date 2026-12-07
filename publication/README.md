# 从终稿核对图表

这里是已提交图表的基准。从仓库根目录运行以下命令；前两条只用 Python 标准库（3.10 或更新版）。

```console
python publication/reproduce.py verify
python publication/reproduce.py export --out ../physicad-final-figures
python publication/reproduce.py verify --layout
python -B -m unittest discover -s publication -p test_reproduce.py -v
```

`export` 产生 14 个单页矢量或原始栅格嵌入 PDF、5 个公开 CSV，只接受**尚不存在**的输出目录；它逐字节复制终稿图件，不是重画、仿真或重训。`--layout` 额外需要 Poppler 的 `pdfinfo` 与 `pdftotext`：核验各图页数、图 2–4 三列标签 RPFa3/RPFa2/RAFa4、图 3 无旧底句、图 7 含 MPC 和比例阻尼、S4/S5 覆盖 64/96 个通道。图 9 已按 2026-12-07 定稿更新为单页横排三面板，三列自左向右分别为覆盖、距离和命令 RMS。

| 终稿图号 | 内容 |
|---|---|
| 1 | 三步框架原图；不是数值重训产物 |
| 2 / 3 / 4 | HUP060 三个展示通道：自由预测 / 预测输入逐项对照 / 受控结果 |
| 5 | HUP060 全 36 通道的受控与未受控分布 |
| 6 / 7 | 控制器三项消融 / 控制策略、MPC 与噪声水平比较 |
| 8 / 9 | HUP060 网络与直接输入位置 / 四个固定 13 输入的中心性排序 |
| S1 / S2 / S3 | HUP060 全 36 通道的自由预测 / 预测误差 / 1,000 步训练诊断 |
| S4 / S5 | HUP065 的 64 个通道 / HUP080 的 96 个通道受控分布 |

`verify` 按清单对比文件 SHA-256，并从 HUP060 的终稿通道表及仓库自带 HUP065、HUP080 的通道级分数，独立重算通道等权均值、百分比降幅与严格改善数。它从未舍入数计算降幅，而不是用论文表里三位小数反推；这项核验不从 EEG 重新估计模型。图 2–4 的展示通道不参与定义全通道指标。三病例都是每例一个固定 run-02 窗，获取同一个人的其他窗口并不自动构成终稿复现。

**来源。** `manifest.json` 区分 2026-11-30 基准 ZIP 中的源成员和仓库当前发布的图表。图 9 单独采用 2026-12-07 的定稿；旧 ZIP 中的图 9 与当前图件哈希不同是预期结果。`related_source` 指相关计算或出图入口。用原基准 ZIP（须自备，整包及稿件未上传）审计来源并导出：

```console
python publication/reproduce.py from-archive --archive PATH/TO/final-source.zip --out ../physicad-from-original
```

此命令核对基准主稿哈希及主图 1–9、附图 S1–S5 的首次放置顺序。图 9 会先按基准 ZIP 校验旧成员，再采用仓库中单独锁定的 12 月 7 日 PDF 作为发布输出。其余图表维持原口径：四个 HUP060 表（通道间距与矩、按种子的基线结果、基线汇总、训练损失）保留原始字节；`controller_checkpoints_and_metrics.csv` 只保留对应的四行 HUP060 控制器和 13 个公开字段。不能用原始混合表的其他病例行代替 HUP065/HUP080 的最终单窗实验。只导出白名单图表，不导出主稿、参考文献、原始记录、个体波形或权重。

**补充图 S3–S5：从数值重新生成 PDF。** 每次指定仓库外的新目录，避免把患者衍生文件放入 Git。比较 PDF 需 PyMuPDF；不使用 `--compare-render` 不需要它。使用仓库指定的 Python 绘图/科学计算环境。

```console
python publication/redraw_supplement.py --figure S3 --out ../loss-figure --compare-render
python publication/redraw_supplement.py --figure S4 --input PATH/TO/eval_all64.npz --out ../hup065-local --compare-render
python publication/redraw_supplement.py --figure S5 --input PATH/TO/eval_all96.npz --out ../hup080-local --compare-render
```

S3 使用公开的 1,000 行训练标量表（包括有符号的 critic 项、梯度罚项、梯度范数和真实验证检查点），并与终稿 actor 分量表交叉核对。g 面板使用原验证记录中 0 步的初始化实测值 1.0 及之后 21 个实际评估时刻，第 700 步取得最小值；不把未评估的时刻填成零。移动中位线仅用于展示。S4/S5 调用原 `single_window_replay/render.py` 对有权使用的 run-02 最终评估 NPZ 重算四条 KDE 和每个通道的 16 个数值字段；训练输入与论文主源文件都不是这个重画接口的输入。KDE 和其他局部衍生资料保留在新目录，不应提交。原作者环境下三幅重画分别与终稿 PDF 在 144 dpi 的 951468、4199040、5459328 个像素完全一致，文本一致；两例通道表最大绝对差均为 0。换字体或 Matplotlib 版本可能产生非零像素差，应查看 JSON 核验回执并与数值核验分开解释。

此外，两例按 `patient_extensions/single_window_replay/run.py --through noise` **从正确的三段处理后记录重新拟合**：每例 8,127 对训练样本，最终 PCA 维度 19、24。相对下游历史归档，网络邻接、32/76 输入选择及排序等 9 个数组完全相同，4 个候选噪声系数的交叉验证分数最大差为 0。两例均选相对系数 1.25（有效尺度 0.9931396875，表中取一位小数为 1.0）。本次未以此验证从 EDF 重新预处理或从零完成各 1,000 步控制器训练。

**图 9 的重画与读图（2026-12-07 定稿）。** 绘图程序直接从 `fig9/primary.csv` 的 4 行主结果和 `fig9/paired_banks.csv` 的 12 行配对评价绘制单页，不使用个体波形。四种排序在 HUP060 均选 13 个输入，三列共用相同的排序行：(a) 浅蓝为仅有切除标签，深蓝为兼有切除和 SOZ 标签；每行的分数是所选触点覆盖的标签并集数 / 全部 10 个带标签触点。(b) 蓝、橙条分别为主评估中 36 个触点的平均逐时和占据距离，黑线是该排名在三组配对噪声下的最小值至最大值，不是置信区间。(c) 给出主评估的命令 RMS。每种排序分别训练一个策略；三组噪声不是三次训练。用下面的第一条命令将重画结果与当前仓库原图比较。

```console
python publication/fig9/replot.py --out ../fig9-redrawn --compare-render
python publication/fig9/rescore.py --archive-dir PATH/TO/authorized-centrality-archive
```

第二条仅在得到作者授权的冻结评估包时适用。它只读取每组 NPZ 的模拟输出、验证参考及控制输入三项数值，不读取 EEG 记录，不导出数组、不加载 pickle；用经验分位函数的精确积分重新计算两种 W1 与命令 RMS。要求每组为 32 条模拟、15 条参考、256 时刻、36 通道、13 个输入；逐组与发布表比较，绝对容差 `1e-10`。本地实际重新计算的 12 组最大绝对差为 `9.71e-17`。这与照着摘要抄数、也与重新训练控制器不同。

图 9 来源可按以下 SHA 对原授权包审计。`fig9/primary.csv` 是原 `primary_comparison.csv`（SHA-256 `409e684dd4cda19e027778cb18cdaf1f1bbcdaab6ef0a7e4e5a5e7458f3dbbc7`）的公开列投影。`fig9/paired_banks.csv` 来自 `all_bank_metrics.csv`（`c4e75acbac56993c19bf7f76282a8d73dfc027cfe431e2f02facfdef53c0449d`）。完整原训练程序为授权包的 `reproduce.py`（`d148ff77b108fb9b3314f2c71056d9f5876de7eafd6b689c25ea692107b025ab`）与 `run_comparison.py`（`41b29856672e3325efe5754829d438e7b62cfac7c7b560c95df744fe37b31c29`），入口为 `python reproduce.py --output NEW_DIR --workers 2 --threads 2`，还需其 `inputs/`、`frozen_bundle/`、`protocol.json` 和临床覆盖表等完整配套文件。每种排名单独从中性初始化训练 1,000 步，seed=20261011；另外两个评估噪声种子是 202611011、202611012。已核对冻结输出，不代表本次重新训练了这四个控制器。
