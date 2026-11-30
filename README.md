# TGAP：刻蚀 CD bias 与晶圆位置

本版保留现有 U-Net 和自动标签方法，扩展坐标追踪、逐图像比例换算、相同设计跨芯片比较及组会图表。
原始输入和训练准备文件集中在项目的 `data/` 目录。模型和报告写入 `output/`。

## 本地数据目录

```text
data/
  TGAP_PreEtch_W1-W9/       W1–W9 的 pre-etch 图像与 cond.txt
  TGAP.zip                post-etch 原始图像与 Hitachi MSR
  reference/W1/
    masks/pre/             W1 历史预测掩膜
    masks/post/
    unet.pt                W1 pilot 初始权重
  prepared/
    w1_w9_full/            全量样本、配对记录和清单
    w1_w9_pilot/           pilot 样本、配对记录和清单
```

仓库包含代码和测试。请将原始数据与模型放入上述本地目录。`data/` 和 `output/` 都在 Git 忽略列表中。

## 使用 W1–W9 全部图像训练

准备脚本从 `data/TGAP_PreEtch_W1-W9/` 读取每片晶圆的 pre-etch TIFF 和 `cond.txt`，从 `data/TGAP.zip` 读取 post-etch 图像和 MSR。`--data-root` 可更换总数据目录，`--pre-root` 可单独更换 pre-etch 目录。

从此文件所在目录运行：

```powershell
python tools/prepare_wafer_experiment.py --all-images
python tools/train_all_wafers.py --out output/w1_w9_full/model --steps 2400
python tools/measure_global_unet.py --checkpoint output/w1_w9_full/model/unet.pt --out output/w1_w9_full/experiment
python tools/summarize_global_experiment.py --out output/w1_w9_full/experiment
```

标签准备包括所有有元数据的 `-02MS.tif`，不要求前后配对。训练使用通过自动质量检查的标签，每批读取 4 张 pre 和 4 张 post 图像。同一阶段的图像在洗牌前会各读取一次。训练默认从头开始，可用 `--checkpoint` 指定现有权重进行微调。模型、训练日志和数据来源记录写入模型输出目录。

全量训练使用 W1–W9，不包含独立测试晶圆。之前保留 W8、W9 的 pilot 结果仍可用于比较对未见晶圆的表现。
已有 pilot 清单可以引用全量目录中相同的图像和自动标签。清单仍单独记录 pilot 的训练和测试划分。

运行 pilot 时省略 `--all-images`，准备文件写入 `data/prepared/w1_w9_pilot/`：

```powershell
python tools/prepare_wafer_experiment.py
python tools/run_wafer_experiment.py --out output/w1_w9_pilot
python tools/plot_wafer_experiment.py --out output/w1_w9_pilot
```

## TTGAP 迁移实验

把 `TTGAP_PreEtch.zip`、`TTGAP_PostEtch.zip` 放在 `data/`，并使用原 TGAP 全量训练的 U-Net 权重。

```powershell
python tools/run_dtgap_experiment.py --structure TTGAP --batch-size 8 --threads 8
python tools/summarize_dtgap_experiment.py --structure TTGAP --hitachi-archive ../TGAP_Experiment/cleanroomFiltering_erl75-main.zip
python tools/estimate_multitip_position.py --structure TTGAP
```

`output/ttgap_global/` 保存掩膜、逐位点 CD-bias、Hitachi 对照和位置比较。三处间隙分别测量横臂尖端到竖线的距离。仅对前后均为开口的间隙计算差值。中心与外围的比较匹配完整五芯片设计，X/Y 方向各自匹配相对两颗芯片。

### 三种结构的结果图

| 结构 | CD-bias 与 Hitachi 对照 | 中心与 X/Y 方向的线宽 CD-bias |
|---|---|---|
| TGAP | [线宽及单间隙](docs/results/tgap/cd_bias_comparison.png) | [位置比较](docs/results/tgap/linewidth_by_position.png) |
| DTGAP | [线宽及双间隙](docs/results/dtgap/cd_bias_comparison.png) | [位置比较](docs/results/dtgap/linewidth_by_position.png) |
| TTGAP | [线宽及三间隙](docs/results/ttgap/cd_bias_comparison.png) | [位置比较](docs/results/ttgap/linewidth_by_position.png) |

图中对照使用 U-Net 和 Hitachi 都有前后读数的位点。DTGAP 和 TTGAP 的间隙图使用 U-Net 的多间隙平均值与 Hitachi 导出的单项间隙读数。位置图在同一片晶圆内匹配设计。

## 用现有资料直接复现 W1

从此文件所在目录运行：

```powershell
python src/run_reference.py --out output/w1_position
```

这条命令**复用已有 U-Net 预测掩膜，按当前测量代码重测**，不重新训练或重新推理。输入如下：

- `data/TGAP_PreEtch_W1-W9/`：W1 pre 图像元数据。
- `data/TGAP.zip`：内部 W1P1 post ZIP 的元数据及 W1P1 `.msr`。
- `data/reference/W1/masks/{pre,post}/`：已有预测掩膜。

不会将全部 post 图像解压出来。临时读取嵌套 ZIP 所用文件在输出目录下，关闭后自动清理。
新图与表均来自重算结果；旧版 CSV 不会被伪装成新版输出。

## 结果怎么读

优先阅读 `output/w1_position/meeting_brief_zh.md`：三页组会建议、数值、图表顺序和解释。

| 输出 | 内容 |
|---|---|
| `metrics.csv` | 每个位置的 Pre、Post、差值（nm）、前后坐标、各自像素比例、测量状态及来源 |
| `work/sites.csv`, `work/pairs.csv` | 从原始元数据恢复的图像位置及前后配对，保留未匹配状态 |
| `spatial_sites.csv` | 各观测的 bias、共同设计基线及调整后偏移 |
| `spatial_by_chip.csv` | 按芯片的原始均值、共同设计均值、调整后偏移及条件区间 |
| `spatial_by_design.csv` | 每种网格设计的平均 bias、有效芯片数及是否进入共同设计面板 |
| `spatial_model.csv` | X/Y 梯度（nm/mm）、拟合误差和留出芯片验证误差 |
| `summary_width_by_grid.csv`, `summary_gap_by_grid.csv` | 两个标准矩形 CSV，取代旧版拼接不同表头的汇总表 |
| `hitachi_agreement.csv` | 相对 Hitachi 的平均偏差、SD、MAE、RMSE、相关系数和有效数量 |
| `meeting_report.md` | 完整英文说明、数值表和模型公式 |
| `provenance.json` | 输入来源、掩膜/MSR/代码哈希、比例和重采样设置 |

图表输出 PNG 与可缩放 SVG：

1. `01_sampling`：实际配对位置，不能当作完整晶圆覆盖。
2. `02_bias_by_position`：同设计比较后的芯片位置差异，是主结果图。
3. `03_design_bias`：原始 bias 的网格表，展示几何设计依赖，不是纯位置效应。
4. `04_gradient_check`：X/Y 平面拟合和留出一个芯片验证；训练拟合好不等于能预测新位置。

原有 `width.png`, `gap.png`, `hitachi.png` 仍输出。均值 ± SD 表示样本离散性，不是 95% 置信区间。

## 分析定义与边界

- Etch CD bias = `post_width - pre_width`，Width 是垂直线外轮廓宽度。
- Gap bias = `post_gap - pre_gap`，位置关系仅使用前后都未连接的结构。
- Pre、Post 的 nm/pixel 分别由各图 `Field_Size / Pixel` 计算，不强制二者相同。
- 使用 pre 的 `Wafer_coordinate` 作为统一位置参照，保留 post 坐标但不混用重装片后的坐标系。
- 以 `(grid_col, grid_row)` 表示重复设计，取所有芯片共同有效的设计，避免缺失样本导致设计混杂。
- 先从每个观测的 bias 中减去该设计的跨芯片均值，再按芯片平均；因此调整后偏移是相对位置差异，不是总刻蚀量。
- 平面模型仅拟合芯片级偏移，每个芯片权重相同，不把 180 个结构当成 180 个独立空间位置。
- 留出一个芯片时，在其余芯片上重新估计设计基线和模型，避免测试值泄漏。
- 95% bootstrap 区间以整组网格设计为重采样块，跨芯片同步抽样；只表示这些芯片条件下跨设计的变化，不是计量精度，也不是独立晶圆重复的置信度。
- 五个位置不足以确定普适空间规律，不做高阶曲面、全晶圆插值或自动 bias 补偿。
- 缺少可信的晶圆中心/方向标定时，不把坐标均值假定为晶圆中心，不作径向中心到边缘结论。

按同设计分组消除几何混杂的背景可参考 [NIST：分块设计](https://www.itl.nist.gov/div898/handbook/pri/section3/pri332.htm)。本项目是现有数据的探索性分组比较，并非随机化因果实验。

## 原始图像完整流程

需要已解压的图像目录、各图 `cond.txt` 和 post `.msr`：

```powershell
python src/run.py --pre-dir PATH_TO_PRE --post-dir PATH_TO_POST --msr PATH_TO_MSR --out output/fresh
```

按 `pairs → labels → train → analyze → summarize → spatial` 运行。训练和推理方法不变。
上游步骤重跑时会重跑选中范围内的后续步骤。输入路径或输入文件改变时请使用新输出目录或 `--force`。
可以单独重绘已有新版结果：

```powershell
python src/run.py summarize spatial --out output/w1_position
```

主要依赖：Python 3.10+、NumPy、SciPy、Matplotlib、OpenCV、tifffile；训练/推理另需 PyTorch。

## 验证

```powershell
python -m unittest discover -s tests -v
```

测试覆盖位置配对、坐标量化、像素标定、缺失数据、已知空间梯度、设计不平衡和留出芯片无泄漏。

## 仍需确认的外部信息

现有两文件夹已经提供本次 W1 重算需要的原始 pre/post 元数据、MSR 和缓存掩膜。更强结论仍需：

- 晶圆中心与方向标定；网格到实际版图设计的对应文档。
- 独立边缘/尺寸验证、重复拍摄和完整 Hitachi 边缘/ROI 配置。
- 同配方独立晶圆重复。其他配方晶圆需要分层分析，不能当作同条件重复。
