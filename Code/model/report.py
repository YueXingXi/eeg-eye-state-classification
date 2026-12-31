"""将一次测试的预测汇总成控制台、可独立打开的网页、图片和可复核表格。"""

from base64 import b64encode
from datetime import datetime
from html import escape

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from . import classifier, evaluate, inference


def prediction_table(results):
    rows = []
    for r in results:
        row = dict(subject=r["subject"], block=r["block"], start_sec=r["start_sec"],
                   y=1 - r["label"], actual=r["actual"], **r["features"])
        for name, prediction in r["predictions"].items():
            row[name] = prediction["pred"]
            row[name + "_score"] = prediction["score"]
        rows.append(row)
    return pd.DataFrame(rows)


def compare(data, people):
    """总体指标使用所有可判记录，BA 与 AUC 在每人内部计算后再平均。"""
    stats = evaluate.summarize_scores(people).set_index("model")
    matrices, rows = {}, []
    for name in classifier.FEATURES:
        cm = confusion_matrix(data.y, data[name], labels=[0, 1])
        matrices[name] = cm
        hits = int(cm.trace())
        row = stats.loc[name]
        rows.append(dict(model=name, correct=hits, total=len(data), accuracy=hits/len(data),
                         open_recall=cm[0, 0]/cm[0].sum(), closed_recall=cm[1, 1]/cm[1].sum(),
                         macro_f1=f1_score(data.y, data[name], average="macro", zero_division=0),
                         ba=row["mean"], ba_low=row.low, ba_high=row.high, auc=row.auc))
    summary = pd.DataFrame(rows).set_index("model")
    scores = people.pivot(index="subject", columns="model", values="ba")
    differences = []
    for before, after in [("M0", "M1"), ("M1", "M2"), ("M0", "M2")]:
        row = evaluate.paired_gain(scores[after], scores[before], after + " - " + before)
        a, b = data[before].eq(data.y), data[after].eq(data.y)
        row.update(corrected=int((~a & b).sum()), new_errors=int((a & ~b).sum()),
                   accuracy_gain_pp=100 * (summary.loc[after, "accuracy"] - summary.loc[before, "accuracy"]))
        differences.append(row)
    return summary, matrices, pd.DataFrame(differences).set_index("comparison")


def calibration(data, features, folds):
    """补充实验只移动 M2 阈值。每人只用本人的第一轮数据，第二轮只负责打分。"""
    cutoffs = []
    for subject, first in features.groupby("subject"):
        params = dict(folds.loc[(subject, "M2")], model="M2")
        scored = first.copy()
        scored["score"] = [inference.predict_features(r, params)["score"] for r in first.to_dict("records")]
        for seconds in (0, 16, 32, 48):
            threshold, fallback = classifier.personal_threshold(scored, seconds)
            cutoffs.append(dict(subject=subject, seconds=seconds, threshold=threshold, fallback=fallback))
    cutoffs = pd.DataFrame(cutoffs)
    rows = []
    baseline = data.M2.eq(data.y)
    for seconds, group in cutoffs.groupby("seconds"):
        threshold = data.subject.map(group.set_index("subject").threshold)
        if not np.isfinite(threshold).all():
            raise ValueError("缺少个人校准阈值")
        pred = (data.M2_score >= threshold).astype(int)
        ok = pred.eq(data.y)
        delta = (ok.astype(int) - baseline.astype(int)).groupby(data.subject).sum()
        rows.append(dict(seconds=seconds, accuracy=ok.mean(), correct=ok.sum(),
                         open_errors=((data.y == 0) & ~ok).sum(), closed_errors=((data.y == 1) & ~ok).sum(),
                         corrected=(~baseline & ok).sum(), new_errors=(baseline & ~ok).sum(),
                         better=(delta > 0).sum(), same=(delta == 0).sum(), worse=(delta < 0).sum(),
                         fallbacks=group.fallback.sum()))
    return pd.DataFrame(rows).set_index("seconds"), cutoffs


def comparison_text(summary, differences):
    gain = differences.loc["M2 - M1"]
    leaders = "、".join(summary.index[summary.accuracy == summary.accuracy.max()])
    lead = f"总体准确率最高的模型为 {leaders}（{summary.accuracy.max():.2%}）。"
    effect = (f"与 M1 相比，M2 的准确率变化为 {gain.accuracy_gain_pp:+.2f} 个百分点。"
              f"纠正 {int(gain.corrected)} 次误判，新增 {int(gain.new_errors)} 次误判。")
    uncertainty = (f"按人比较平衡准确率，{int(gain.better)} 人提高，{int(gain.same)} 人持平，"
                   f"{int(gain.worse)} 人下降。平均变化 {gain['mean']:+.2f} 个百分点，"
                   f"95% 置信区间为 [{gain.low:+.2f}, {gain.high:+.2f}] 个百分点。")
    if gain.low <= 0 <= gain.high:
        uncertainty += "区间包含零，尚不能确认稳定差异。"
    return lead, effect, uncertainty


def print_table(summary, matrices, sentences, cal):
    print("\n零校准对比    睁眼、闭眼两列为各自的识别率")
    print("模型   准确率    睁眼      闭眼     宏 F1   平均 AUC   按人平均 BA（95% 置信区间）")
    for name, r in summary.iterrows():
        print(f"{name}    {r.accuracy:7.2%}   {r.open_recall:7.2%}   {r.closed_recall:7.2%}   "
              f"{r.macro_f1:.3f}    {r.auc:.3f}      {r.ba:.2%}（{r.ba_low:.2%} 至 {r.ba_high:.2%}）")
    print()
    print(*sentences, sep="\n")
    cm = matrices["M2"]
    print(f"M2 将 {cm[0,1]} 次睁眼判为闭眼，将 {cm[1,0]} 次闭眼判为睁眼。")
    print("\n补充实验    仅对 M2 做个人校准，使用相同的第二轮测试数据")
    print("    ".join(f"{s} 秒  {r.accuracy:.2%}" for s, r in cal.iterrows()))


def web_report(path, summary, sentences, charts, setting, n_people, rejected):
    """图片嵌入 HTML，离线单独复制这个文件也可以查看。"""
    table = pd.DataFrame({
        "模型": ["M0  基线", "M1  三频带", "M2  三频带 + FOOOF"],
        "准确率": summary.accuracy.map("{:.2%}".format),
        "睁眼识别率": summary.open_recall.map("{:.2%}".format),
        "闭眼识别率": summary.closed_recall.map("{:.2%}".format),
        "宏 F1": summary.macro_f1.map("{:.3f}".format),
        "平均 AUC": summary.auc.map("{:.3f}".format),
        "按人平均 BA（95% 置信区间）": [f"{r.ba:.2%}（{r.ba_low:.2%} 至 {r.ba_high:.2%}）"
                                        for r in summary.itertuples()]
    }).to_html(index=False, border=0, justify="right")
    graphs = "".join(f'<img alt="{escape(p.stem)}" src="data:image/png;base64,'
                     f'{b64encode(p.read_bytes()).decode()}">' for p in charts)
    notes = "".join(f"<p>{escape(t)}</p>" for t in sentences)
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>睁闭眼识别 · {setting}</title>
<style>
body{{margin:0 auto;padding:4vw;max-width:1120px;font:17px/1.7 'Microsoft YaHei',sans-serif;color:#142f53}}
h1{{font-size:clamp(26px,4vw,38px);line-height:1.2;margin:.25em 0}} h2{{font-size:22px}}
header{{border-bottom:3px solid #1755bd;margin-bottom:30px;padding-bottom:16px}}
p{{margin:.45em 0}} small{{color:#48627c}} div{{overflow:auto}} table{{border-collapse:collapse;width:100%;white-space:nowrap}}
th,td{{padding:12px 10px;text-align:right;border-bottom:1px solid #dae3ed;font-variant-numeric:tabular-nums}}
th{{background:#103664;color:white;font-size:15px}} th:first-child,td:first-child{{text-align:left}}
tr:last-child td{{background:#ecf5ff;font-weight:bold}} img{{display:block;width:100%;margin-top:36px;border-top:1px solid #dae3ed}}
</style><header><small>双通道前额脑电　/　跨人测试　/　{setting}</small>
<h1>睁闭眼识别结果</h1>
<small>每人轮流留出，第一轮训练，第二轮测试。共 {int(summary.total.iloc[0])} 次有效判断，排除 {rejected} 次。</small></header>
<h2>三种特征组合的零校准表现</h2><div>{table}</div>
<p><small>准确率、两类识别率和宏 F1 根据全部有效判断计算。BA 为两类识别率的平均值。
BA 和 AUC 先按人计算，再对符合每类最少观测次数的 {n_people} 人取平均。
置信区间按人重采样 5,000 次。蓝色行标记预选主模型。</small></p>
{notes}{graphs}</html>"""
    path.write_text(page, encoding="utf-8")


def publish(root, seed, results, rejected, features, folds, people, *, show=True):
    from .figures import render
    data = prediction_table(results)
    summary, matrices, differences = compare(data, people)
    cal, thresholds = calibration(data, features, folds)
    sentences = comparison_text(summary, differences)
    print_table(summary, matrices, sentences, cal)
    setting = "固定起点 3、11、19 秒" if seed is None else f"随机种子 {seed}"
    suffix = "fixed" if seed is None else str(seed)
    folder = root / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{suffix}"
    folder.mkdir(parents=True, exist_ok=False)
    for name, frame in [("模型指标", summary), ("配对比较", differences), ("个人校准", cal),
                        ("模型参数", folds), ("预测明细", data), ("个人成绩", people), ("校准阈值", thresholds)]:
        frame.to_csv(folder / (name + ".csv"), encoding="utf-8-sig", index=not isinstance(frame.index, pd.RangeIndex))
    if rejected:
        (folder / "未纳入原因.txt").write_text("\n".join(rejected), encoding="utf-8")
    charts = render(folder, summary, matrices, cal, show=show)
    path = folder / "结果总览.html"
    web_report(path, summary, sentences, charts, setting, people.subject.nunique(), len(rejected))
    print(f"\n结果总览    {path}")
    print(f"独立图片与数据表    {folder}")
    if show:
        # 先写完报告，再一次性展示三幅图。独立窗口模式下关闭窗口后程序退出。
        from matplotlib import pyplot as plt
        plt.show()
    return path
