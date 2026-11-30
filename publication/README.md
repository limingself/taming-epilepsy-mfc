# 从终稿核对图表

这里是已提交图表的基准。从仓库根目录运行以下命令；前两条只用 Python 标准库（3.10 或更新版）。

```console
python publication/reproduce.py verify
python publication/reproduce.py export --out ../physicad-final-figures
python publication/reproduce.py verify --layout
python -B -m unittest discover -s publication -p test_reproduce.py -v
```

`export` 产生 14 个单页矢量或原始栅格嵌入 PDF、5 个公开 CSV，只接受**尚不存在**的输出目录；它逐字节复制终稿图件，不是重画、仿真或重训。`--layout` 额外需要 Poppler 的 `pdfinfo` 与 `pdftotext`：核验各图页数、图 2–4 三列标签 RPFa3/RPFa2/RAFa4、图 3 无旧底句、图 7 含 MPC 和比例阻尼、S4/S5 覆盖 64/96 个通道。图 9 的原始 PDF 是单页，终稿通过两个上方视口及一个下方视口显示三个子图；不能把第三个视口误作第二组实验。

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

**来源。** `manifest.json` 记录终稿 ZIP、其中的主文件和每个源成员的 SHA，以及实际发布文件的 SHA； `related_source` 指相关计算/出图入口，不承诺这些程序导出与排版后的原图逐字节相同。对比原始 ZIP（自备，整包及稿件未上传）：

```console
python publication/reproduce.py from-archive --archive PATH/TO/final-source.zip --out ../physicad-from-original
```

此命令核对主稿的哈希和图 1–9、S1–S5 在正文中的首次放置顺序。只导出白名单图表，不导出论文、参考文献、原始记录、个体波形数组或模型权重。四个 HUP060 表（通道间距与矩、按种子的基线结果、基线汇总、训练损失）与源文件的字节相同；另外一个 `controller_checkpoints_and_metrics.csv` 从作者表中只选取终稿实际涉及的四行 HUP060 控制器和 13 个公开字段，排除历史实验与绝对路径。不能用原始混合表中的 HUP065/HUP080 行来代替这两例最终的单窗实验。图中原有的已提交展示信息保留完整。

**补充图 S3–S5：从数值重新生成 PDF。** 每次指定仓库外的新目录，避免把患者衍生文件放入 Git。比较 PDF 需 PyMuPDF；不使用 `--compare-render` 不需要它。使用仓库指定的 Python 绘图/科学计算环境。

```console
python publication/redraw_supplement.py --figure S3 --out ../loss-figure --compare-render
python publication/redraw_supplement.py --figure S4 --input PATH/TO/eval_all64.npz --out ../hup065-local --compare-render
python publication/redraw_supplement.py --figure S5 --input PATH/TO/eval_all96.npz --out ../hup080-local --compare-render
```

S3 使用公开的 1,000 行训练标量表（包括有符号的 critic 项、梯度罚项、梯度范数和真实验证检查点），并与终稿 actor 分量表交叉核对。g 面板使用原验证记录中 0 步的初始化实测值 1.0 及之后 21 个实际评估时刻，第 700 步取得最小值；不把未评估的时刻填成零。移动中位线仅用于展示。S4/S5 调用原 `single_window_replay/render.py` 对有权使用的 run-02 最终评估 NPZ 重算四条 KDE 和每个通道的 16 个数值字段；训练输入与论文主源文件都不是这个重画接口的输入。KDE 和其他局部衍生资料保留在新目录，不应提交。原作者环境下三幅重画分别与终稿 PDF 在 144 dpi 的 951468、4199040、5459328 个像素完全一致，文本一致；两例通道表最大绝对差均为 0。换字体或 Matplotlib 版本可能产生非零像素差，应查看 JSON 核验回执并与数值核验分开解释。

此外，两例按 `patient_extensions/single_window_replay/run.py --through noise` **从正确的三段处理后记录重新拟合**：每例 8,127 对训练样本，最终 PCA 维度 19、24。相对下游历史归档，网络邻接、32/76 输入选择及排序等 9 个数组完全相同，4 个候选噪声系数的交叉验证分数最大差为 0。两例均选相对系数 1.25（有效尺度 0.9931396875，表中取一位小数为 1.0）。本次未以此验证从 EDF 重新预处理或从零完成各 1,000 步控制器训练。

**图 9 的数值重画与独立核验。** 标准库 `verify` 不需要绘图环境；下述重画基于 4 行主结果和 12 行“方法 × 噪声组”汇总，不使用个体波形。Matplotlib 按原代码生成 763.2×255.6 bp 三联图（原图绘制指令 SHA-256 为 `2e3c648ecb9337e81bf68211b96b9734eec7649b66f84a0a51061d99aaf6ead0`），PyMuPDF 随后按已提交图的三个剪裁和平移操作排成 493×451 bp 页面，导出 PDF、SVG、PNG。没有读终稿 PDF 来冒充绘图；可选比对在新 PDF 落盘后才读取原件。在作者环境下，144 dpi 的 889372 个像素均相同、文本一致。三个面板分别给出 SOZ 覆盖数、两种距离、距离相对于输入 RMS。每法一个训练种子，三组噪声仅是配对技术评估。

```console
python publication/fig9/replot.py --out ../fig9-redrawn --compare-render
python publication/fig9/rescore.py --archive-dir PATH/TO/authorized-centrality-archive
```

第二条仅在得到作者授权的冻结评估包时适用。它只读取每组 NPZ 的模拟输出、验证参考及控制输入三项数值，不读取 EEG 记录，不导出数组、不加载 pickle；用经验分位函数的精确积分重新计算两种 W1 与命令 RMS。要求每组为 32 条模拟、15 条参考、256 时刻、36 通道、13 个输入；逐组与发布表比较，绝对容差 `1e-10`。本地实际重新计算的 12 组最大绝对差为 `9.71e-17`。这与照着摘要抄数、也与重新训练控制器不同。

图 9 来源可按以下 SHA 对原授权包审计。`fig9/primary.csv` 是原 `primary_comparison.csv`（SHA-256 `409e684dd4cda19e027778cb18cdaf1f1bbcdaab6ef0a7e4e5a5e7458f3dbbc7`）的公开列投影。`fig9/paired_banks.csv` 来自 `all_bank_metrics.csv`（`c4e75acbac56993c19bf7f76282a8d73dfc027cfe431e2f02facfdef53c0449d`）。完整原训练程序为授权包的 `reproduce.py`（`d148ff77b108fb9b3314f2c71056d9f5876de7eafd6b689c25ea692107b025ab`）与 `run_comparison.py`（`41b29856672e3325efe5754829d438e7b62cfac7c7b560c95df744fe37b31c29`），入口为 `python reproduce.py --output NEW_DIR --workers 2 --threads 2`，还需其 `inputs/`、`frozen_bundle/`、`protocol.json` 和临床覆盖表等完整配套文件。每种排名单独从中性初始化训练 1,000 步，seed=20261011；另外两个评估噪声种子是 202611011、202611012。已核对冻结输出，不代表本次重新训练了这四个控制器。
