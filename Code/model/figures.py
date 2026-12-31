"""绘制主实验的三张 Matplotlib 图，图窗和 PNG 使用同一组数据。"""

import numpy as np
from matplotlib import font_manager, pyplot as plt, rc_context
from matplotlib.ticker import MaxNLocator, PercentFormatter

INK = "#153456"
TEXT = "#395571"
BLUE = "#175AC4"
COLORS = ["#70839F", "#087F78", BLUE]
LABELS = {"M0": "α 功率", "M1": "三频带功率", "M2": "三频带功率 + α 峰贡献"}
STATES = ["睁眼", "闭眼"]


def canvas(title):
    fig = plt.figure(figsize=(16, 9), dpi=72, facecolor="white")
    fig.canvas.manager.set_window_title(title)
    fig.suptitle(title, y=.94, size=26, weight="bold", color=INK)
    return fig


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE5EF", linewidth=1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(length=0, pad=10, labelsize=16, colors=TEXT)
    ax.spines[:].set_visible(False)


def model_chart(summary):
    fig = canvas("零校准模型对比")
    ax = fig.add_axes([.09, .12, .875, .64])
    grid(ax)
    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.arange(0, 1.01, .2))
    x = np.arange(3)
    ax.set_xticks(x, ["总体准确率", "睁眼识别率", "闭眼识别率"])
    ax.set_xlim(-.5, 2.5)
    for i, (name, row) in enumerate(summary.iterrows()):
        values = [row.accuracy, row.open_recall, row.closed_recall]
        bars = ax.bar(x + (i - 1) * .25, values, width=.215, color=COLORS[i],
                      label=f"{name}  {LABELS[name]}")
        ax.bar_label(bars, labels=[f"{v:.2%}" for v in values], padding=6,
                     size=15, color=INK, weight="bold")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.47, 1.01), frameon=False,
              fontsize=16, columnspacing=2.5, handlelength=1.3, labelcolor=INK)
    return fig


def confusion_chart(matrices):
    fig = canvas("睁闭眼识别混淆矩阵")
    for i, (name, cm) in enumerate(matrices.items()):
        ax = fig.add_axes([.083 + i * .318, .225, .246, .44])
        frac = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(frac, vmin=0, vmax=1, cmap="Blues", interpolation="none")
        ax.set_title(f"{name}  {LABELS[name]}", fontsize=17, pad=20, weight="bold", color=INK)
        ax.set_xticks([0, 1], ["判为" + s for s in STATES], fontsize=15, color=TEXT)
        ax.set_yticks([0, 1], ["实际" + s for s in STATES], fontsize=15, color=TEXT)
        ax.tick_params(length=0, pad=10)
        ax.spines[:].set_visible(False)
        ax.axhline(.5, color="white", lw=3)
        ax.axvline(.5, color="white", lw=3)
        for row, col in np.ndindex(2, 2):
            color = "white" if frac[row, col] > .56 else INK
            ax.text(col, row - .11, str(cm[row, col]), ha="center", va="center",
                    weight="bold", size=32, color=color)
            ax.text(col, row + .18, f"{frac[row, col]:.2%}", ha="center", va="center",
                    size=17, color=color)
    return fig


def calibration_chart(cal):
    fig = canvas("M2 个人校准效果")
    ax = fig.add_axes([.11, .17, .47, .61])
    grid(ax)
    x = np.arange(len(cal))
    y = cal.accuracy
    labels = [f"{seconds} 秒" if seconds else "未校准" for seconds in cal.index]
    low = max(0, np.floor((y.min() - .026) * 50) / 50)
    high = min(1.02, np.ceil((y.max() + .035) * 50) / 50)
    ax.set_ylim(low, high)
    ax.set_xlim(-.32, len(cal) - .68)
    ax.set_ylabel("准确率", size=17, color=INK, labelpad=12)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.plot(x, y, color=BLUE, lw=3, marker="o", markersize=12, markeredgecolor="white", markeredgewidth=2)
    ax.set_xticks(x, labels)
    for i, v in zip(x, y):
        dy, align = (12, "bottom") if high - v > .15 * (high - low) else (-15, "top")
        ax.annotate(f"{v:.2%}", (i, v), xytext=(0, dy), textcoords="offset points",
                    ha="center", va=align, fontsize=17, color=INK, weight="bold")

    right = fig.add_axes([.625, .235, .34, .48])
    right.axis("off")
    rows = [[label, int(row.open_errors), int(row.closed_errors)]
            for label, row in zip(labels, cal.itertuples())]
    table = right.table(cellText=rows, colLabels=["校准时长", "睁眼误判", "闭眼误判"],
                        cellLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(16)
    for (row, col), cell in table.get_celld().items():
        cell.set_facecolor(INK if not row else ("#E5EFFB" if row % 2 else "#F4F8FC"))
        cell.set_edgecolor("white")
        cell.set_text_props(color="white" if not row else INK, weight="bold" if not row or not col else "normal")
    return fig


def render(folder, summary, matrices, cal, *, show=True):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((s for s in ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                                "PingFang SC", "SimHei", "WenQuanYi Zen Hei"] if s in fonts), None)
    if family is None:
        raise ValueError("绘制中文结果图需要微软雅黑或思源黑体等中文字体。")
    with rc_context({"font.family": family, "axes.unicode_minus": False}):
        charts = [("01_模型对比", model_chart(summary)),
                  ("02_混淆矩阵", confusion_chart(matrices)),
                  ("03_个人校准", calibration_chart(cal))]
        files = []
        for name, fig in charts:
            path = folder / (name + ".png")
            fig.savefig(path, dpi=120, facecolor="white")
            if not show:
                plt.close(fig)
            files.append(path)
    return files
