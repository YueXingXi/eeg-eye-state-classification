# 双通道前额脑电睁闭眼识别

使用 Fp1、Fp2 两路前额脑电，对同一状态下连续 8 秒的信号进行离线分类。项目比较三种频谱特征组合在新被试上的识别效果，并评估个人阈值校准的作用。

**[下载 Windows x64 桌面版（v1.0.0）](https://github.com/YueXingXi/eeg-eye-state-classification/releases/download/v1.0.0/EEG-Eye-State-v1.0.0-Windows-x64.zip)**，解压后可直接使用自带示例，详见[桌面版操作说明](#windows-桌面版)。

**直接运行 [main.py](main.py)** 即可从原始数据训练模型、评估并显示三张 Matplotlib 图。完整实验使用仓库内的[脑电数据](../data/)，预测自备 CSV 只需项目内的 [M2 权重](weights/) 和运行环境。

## 快速运行

1. 在 PyCharm 中打开 `Code` 目录。按下方环境配置创建虚拟环境，或使用已安装[项目依赖](requirements.txt)的 Python 3.12 解释器。
2. 保持仓库内的 `data` 与 `Code` 目录并列。若自行添加了 `Code/data`，程序会优先读取其中的数据。
3. 保持 `CSV_PATH = ""` 和脚本参数为空，运行 `main.py`。控制台输出评估指标，**Plots** 面板显示三张独立的图，可逐张切换查看。

| 图表 | 内容 |
| --- | --- |
| 零校准模型对比 | M0、M1、M2 的准确率、睁眼识别率与闭眼识别率 |
| 睁闭眼识别混淆矩阵 | 每个模型各一张矩阵，行是真实状态，列是预测状态。格内标出样本数和行占比 |
| M2 个人校准效果 | 校准 0、16、32、48 秒后的准确率折线图与两类误判数表 |

Plots 和导出的 PNG 使用同一张图，保留标题、图例、坐标与数值。实验设置、指标解释和统计结论见控制台与 `结果总览.html`。若 PyCharm 未启用图形工具窗口，Matplotlib 将使用当前图形后端的独立窗口。命令行运行时，关闭图窗后程序退出。

### 环境配置

在新电脑上使用 Python 3.12 创建环境。以下 PowerShell 命令均从 `Code` 目录执行。已有可用环境时可跳过前两行。

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -B -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -B -X utf8 main.py
```

显示图表需要可交互的 Matplotlib 后端以及中文字体，如微软雅黑或思源黑体。无图形界面时使用 `--no-show`，程序仍会导出结果。

### 数据与目录

```text
项目目录/
├── Code/
│   ├── main.py              # 训练、评估与单窗预测
│   ├── eye_model.py         # 班级数据读取、模型训练与权重加载
│   ├── model/               # 信号处理、分类、评估与可视化
│   ├── weights/             # 单窗预测用的模型参数
│   ├── requirements.txt     # 依赖及版本
│   ├── results/             # 运行后自动创建
│   ├── prediction_api.py    # 桌面程序的预测接口
│   └── demo/_internal/ui/   # 桌面程序前端模板和脚本
└── data/
    ├── data_raw/            # 例如 S0001/session2/eeg_data.csv
    └── data_processed/      # 轮次与采集备注核对
```

完整实验需要同时保留两个数据子目录。程序核对两版数据的被试编号、采集轮次和异常备注，训练与测试所用的电压均来自 `data_raw`。班级采样率为 250 Hz，每窗包含 2,000 行双通道电压。

### 模型源码

| 模块 | 职责 |
| --- | --- |
| [paths.py](model/paths.py)、[eeg_data.py](model/eeg_data.py)、[csv_window.py](model/csv_window.py) | 定位数据和输出目录，核对纳入名单，按连续状态切窗并检查信号质量 |
| [spectrum.py](model/spectrum.py)、[inference.py](model/inference.py) | 计算频谱特征，使用训练参数对窗口打分 |
| [classifier.py](model/classifier.py) | 逐人留出，拟合标准化参数和逻辑回归，计算个人校准阈值 |
| [evaluate.py](model/evaluate.py)、[report.py](model/report.py)、[figures.py](model/figures.py) | 计算指标与置信区间，生成结果表、图和离线报告 |

完整实验只使用 8 秒窗口，运行时无需跨库研究模块、EDF 读取库或历史实验结果。各模块的调用顺序见 [main.py](main.py) 中的 `run_experiment`。

## 实验设计与复现

- **训练**使用第一轮记录。58 人中有 46 人符合纳入条件。每人 4 个状态段，每段从第 3、11、19 秒各取 8 秒，共 552 窗。每折留出一人，仅用其余 45 人的 540 窗拟合标准化参数和逻辑回归。
- **测试**使用留出者的第二轮记录，每段抽取一窗。三组模型使用完全相同的窗口。质控或频谱拟合失败时三组共同跳过该窗，不补抽。
- **特征提取**采用 Welch 法估计功率谱，计算各频带对数功率和 FOOOF 拟合的 α 频带峰贡献。零校准条件下，得分达到 0 判为闭眼。

默认抽窗种子为 **`3395704897`**。在相同数据和环境下，重复运行使用相同的 184 个测试窗，睁眼、闭眼各 92 窗。

| 模型 | 输入特征 | 正确数 | 零校准准确率 |
| --- | --- | ---: | ---: |
| M0 | α 对数功率 | 122 / 184 | 66.30% |
| M1 | θ、α、β 对数功率 | 154 / 184 | 83.70% |
| M2 | 三频带对数功率与 α 峰贡献 | 157 / 184 | 85.33% |

M2 将 13 个睁眼窗判为闭眼，将 14 个闭眼窗判为睁眼。与 M1 相比，M2 多判对 3 窗。按人比较平衡准确率，差值的 95% 置信区间为 −0.54 至 +3.80 个百分点，尚不能确认增加 α 峰贡献能稳定提升表现。

补充实验使用留出者第一轮的已知状态调整 M2 判断阈值，保持模型权重不变。使用睁眼、闭眼各 16 秒校准后，M2 在相同测试窗上判对 164 窗，准确率为 89.13%。

### 运行参数与结果文件

| 可选参数 | 功能 |
| --- | --- |
| `--seed 20261221` | 使用另一组可复现的抽窗起点 |
| `--fixed` | 每段从第 3、11、19 秒分别取窗，共 552 窗。不能与 `--seed` 同用 |
| `--details` | 在控制台展开各折系数、逐窗预测和个人成绩 |
| `--no-show` | 只保存结果，跳过图窗显示 |

每次运行在 `results/` 下创建以时间戳和种子或 `fixed` 命名的子目录。程序在显示图表前写入以下文件。

- `01_模型对比.png`、`02_混淆矩阵.png` 和 `03_个人校准.png` 为 1920 × 1080 的独立图片。`结果总览.html` 可离线查看全部图表与指标。
- `模型指标.csv`、`配对比较.csv` 和 `个人成绩.csv` 用于核对总体和逐人指标。
- `预测明细.csv`、`模型参数.csv`、`个人校准.csv` 和 `校准阈值.csv` 保存逐窗结果、各折参数及校准记录。若有窗口被排除，另存 `未纳入原因.txt`。

## 单窗预测

```powershell
# 选择本地 CSV，默认采样率为 250 Hz
& .\.venv\Scripts\python.exe -B -X utf8 main.py --choose

# 使用班级记录，选第 4 个状态段内第 3.704 秒开始的 8 秒
& .\.venv\Scripts\python.exe -B -X utf8 main.py ..\data\data_raw\S0001\session2\eeg_data.csv --block 4 --start 3.704
```

- 普通 CSV 使用 [通用模型](weights/universal.json)。纳入实验且保留原路径的班级记录使用[留出该被试的参数](weights/folds.csv)。参数 `--one` 可从班级第二轮直接抽取一窗。
- 电压单位为微伏。表头可用 `Fp1,Fp2` 或 `channel1,channel2`。无表头时仅接受按 Fp1、Fp2 排列的两列数值。250 Hz 至少需要 2,000 行。160 Hz 至少需要 1,280 行，并指定 `--fs 160`。
- 无标签文件应为连续的同一状态。原始 `label` 中 1 表示睁眼，0 表示闭眼。输出表中的 `y` 和预测列以 1 表示闭眼。段号从 1 开始，起点按段内秒数计，省略起点时按种子抽窗。

## Windows 桌面版

[下载桌面版 ZIP](https://github.com/YueXingXi/eeg-eye-state-classification/releases/download/v1.0.0/EEG-Eye-State-v1.0.0-Windows-x64.zip) · [版本说明和校验值](https://github.com/YueXingXi/eeg-eye-state-classification/releases/tag/v1.0.0) · [界面模板与脚本](demo/_internal/ui/) · [预测接口](prediction_api.py)

1. 在 Windows x64 上完整解压 ZIP，保留 `_internal` 和 `data` 目录。双击同级的 `睁闭眼识别.exe`。程序需要 [WebView2 运行时](https://developer.microsoft.com/microsoft-edge/webview2/)，无需单独安装 Python。
2. 选择「示例 A」或「示例 B」，点击「开始识别」。点击「核对标签」查看真实状态，点击「查看计算」查看特征和得分。
3. 从示例切换到完整数据时，点击「选择目录」，打开仓库中的 `data/data_raw`。桌面版按被试编号和轮次查找 `S*/session*/eeg_data.csv`。单独的双通道 CSV 请使用上面的 `--choose` 命令。

桌面版使用已训练的 M2 模型，按 8 秒逐窗预测。长选区的末窗可能与前窗重叠。本项目评估的是同一状态段内的分类效果，未评估连续信号中的状态切换检测。
