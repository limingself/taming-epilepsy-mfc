# Mean-Field Control of Amplitude Distributions in Stochastic Brain Networks

[交付清单：逐文件用途、三例结果与数学原理](docs/DELIVERY_ZH.md)。第一次接手建议先读清单的前两节，再按图号查代码。

**从这里开始：[中文代码与方法交接报告](docs/METHODS_ZH.md)**。本仓库的基准是 2026-11-30 的 Physica D 终稿；论文图 9 已跟随 2026-12-07 定稿更新。[图表清单](publication/manifest.json)逐项对应主图 1–9、附图 S1–S5 和公开数值表。论文不随代码重新发布。

## 第一次运行

在完整 Git 克隆的根目录运行。第一条只需要 Python，不需要下载 EEG、权重或安装绘图库。

```console
python -B reproduce_all.py verify
python -B reproduce_all.py export --out ../physicad-figures
```

第一条校验终稿图件并从通道记录重算三病例的降幅和改善数；第二条将投稿时的 PDF 和核对后的 CSV 导出到**不存在的新目录**。这不是重新训练。若已安装 Poppler，可加 `verify --layout` 核对图 3 底注、三个展示通道、图 7 和两幅附图。

## 从数据重画、改模型

计算工作使用 Python 3.12；Windows CPU 环境的实测版本见 [依赖锁](docs/requirements-win-py312.txt)。在隔离环境安装后，可直接从公开源数据生成新图，不改动锁定结果：

```console
python -m pip install -r docs/requirements-win-py312.txt
python -B reproduce_all.py redraw --compare-render --out ../physicad-redraw
```

不传 `--fig` 时从公开数值重画主图 2–9 和附图 S1–S3；`export` 则保留投稿 PDF 的原始字节。图 1 是概念示意图，不是模型输出。对于 S4/S5，完整克隆包含最终图和逐通道指标；要重画每条分布曲线，需要对应的授权单窗仿真评价包。以 S4 为例：

```console
python -B publication/redraw_supplement.py --figure S4 --input PATH/TO/HUP065_eval.npz --out ../S4-redraw --compare-render
```

若要从 HUP060 的冻结模型回放控制器或开始新的配对训练，请先运行 `python -B tools/prepare_hup060.py --mode paired` 检查输入，并按[交接报告](docs/METHODS_ZH.md)选择对应模式及新的私有输出目录。

| 想做什么 | 从哪里开始 |
|---|---|
| 修改通道选择（多频段 PLV、连通骨架、中心性和输入预算） | [网络代码](part1_network/part1_model.py)，[阈值和权重](part1_network/config.yaml)，[论文图 9：四种中心性排序的临床覆盖、分布距离和命令 RMS](publication/fig9/replot.py) |
| 修改 HUP060 动力学或复查 4 个嵌套预测器 | [拟合与输入说明](part2_rc_sde/README.md)，[消融重拟合](part2_rc_sde/refit_nested_ablation.py) |
| 修改均值场控制器、偏差反馈、辅助 critic 或 MPC | [控制入口](part3_mfc/part3_model.py)，[科学内核](part3_mfc/model_core.py)，[训练程序](part3_mfc/train_full_wgangp.py)，[MPC](part3_mfc/TRACKING_MPC.md) |
| 从独立获取的记录准备 HUP065/HUP080、重训并评估 | [病例复现实验](patient_extensions/single_window_replay/README.md)，[数据获取与范围](DATA_NOTICE.md) |
| 查每幅图的来源、复算或重新设计实验 | [图表使用说明](publication/README.md)，[中文方法及交接](docs/METHODS_ZH.md) |

## 验收数值

都是患者自身模型中，同一起点、配对噪声下 **Full 相对无控制** 到同一发作前参考的距离降幅；不是对实测刺激效果的估计。HUP065/S4 与 HUP080/S5 仅展示全通道分布，不另设病例消融。

| 病例 | 直接输入 / 通道 | 同时刻 W1 降幅（改善通道数） | 占据 W1 降幅（改善通道数） |
|---|---:|---:|---:|
| HUP060 | 13 / 36 | 65.1%（36/36） | 74.9%（36/36） |
| HUP065 | 32 / 64 | 42.4%（64/64） | 61.6%（54/64） |
| HUP080 | 76 / 96 | 68.6%（96/96） | 88.4%（96/96） |

For an English entry point: run `python reproduce_all.py verify` to check the submitted figures and numerical endpoints; `export` copies the approved artwork; `redraw` runs the public plotting code. These modes are distinct from patient-level replay or retraining. Obtain the original recordings independently. Do not commit raw recordings, private training caches, or locally generated trajectory arrays.
