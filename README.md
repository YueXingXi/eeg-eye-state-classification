# 双通道前额脑电睁闭眼识别

使用 Fp1、Fp2 两路脑电，判断连续 8 秒内的睁眼或闭眼状态。项目比较三组频谱特征，并检验少量个人校准对新被试分类效果的影响。

**[下载 Windows x64 桌面版（v1.0.0，ZIP，97 MiB）](https://github.com/YueXingXi/eeg-eye-state-classification/releases/download/v1.0.0/EEG-Eye-State-v1.0.0-Windows-x64.zip)** · [版本说明与 SHA-256 校验值](https://github.com/YueXingXi/eeg-eye-state-classification/releases/tag/v1.0.0)

## 用桌面版试一次识别

压缩包已包含 M2 模型和两名受试者的四份示例记录，无需安装 Python 或下载完整仓库。

1. 右键点击 ZIP，选择「全部解压」。保持 `睁闭眼识别.exe`、`_internal` 和 `data` 在同一目录。
2. 双击 `睁闭眼识别.exe`。波形载入后点击「开始识别」，再点「核对标签」查看预测是否正确。
3. 切换「示例 A」和「示例 B」试试另一段信号。点击「查看计算」可查看模型如何得出分数。

若要浏览全部记录，请[下载并解压完整仓库](https://github.com/YueXingXi/eeg-eye-state-classification/archive/refs/tags/v1.0.0.zip)，在程序中点击「选择目录」，选中仓库的 `data/data_raw` 文件夹。详见[脑电数据说明](data/README.md)。

程序使用 [Microsoft Edge WebView2 运行时](https://developer.microsoft.com/microsoft-edge/webview2/)。本版可执行文件未签名，Windows 可能提示发布者未知。可在[发布页](https://github.com/YueXingXi/eeg-eye-state-classification/releases/tag/v1.0.0)核对 ZIP 的 SHA-256。

## 用 Python 复现实验

完整训练和评估使用仓库中的两套脑电记录。请在仓库根目录打开终端，激活 Python 3.12 虚拟环境后运行以下命令。

```sh
python -m pip install -r Code/requirements.txt
python Code/main.py --no-show
```

程序从第一轮信号训练，使用第二轮信号评估，把图表、逐窗预测与离线报告写入 `Code/results/`。省略 `--no-show` 可显示图窗。只想试一次预测时，运行 `python Code/main.py --one` 即可加载现成权重。

[运行参数与模型说明](Code/README.md) · [预测自己的 CSV](Code/README.md#单窗预测) · [模型权重](Code/weights/)

## 如何读结果

58 人中有 46 人符合纳入条件。每折留出一人，仅用其他 45 人的记录训练。默认种子为 `3395704897`，每人测试 4 个窗口，睁眼和闭眼各 2 个。三个模型共用相同的 184 个测试窗口。

| 模型 | 频谱特征 | 正确窗口数 | 零校准准确率 |
| --- | --- | ---: | ---: |
| M0 | α 对数功率 | 122 / 184 | 66.30% |
| M1 | θ、α、β 对数功率 | 154 / 184 | 83.70% |
| M2 | M1 特征与 FOOOF 拟合的 α 峰贡献 | 157 / 184 | 85.33% |

M2 比 M1 多判对 3 个窗口。按人比较，两者平衡准确率之差的 95% 置信区间为 −0.54 至 +3.80 个百分点，仍包含零。使用第一轮睁眼、闭眼各 16 秒的记录校准个人阈值后，M2 判对 164 个窗口，准确率为 89.13%。

## 许可

项目源码和配套文档采用 [MIT 许可证](LICENSE)。[脑电记录](data/)单独提供，MIT 许可证不涵盖这些数据。使用记录前请阅读[数据说明](data/README.md)。
