"""第 3 步：先在每个被试内部算差值或准确率，最后才对人求平均。"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEED = 20261213


def mean_interval(values):
    """以人作单位进行 5000 次有放回抽样。不把相邻窗口看作独立的人。"""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("按人重采样需要至少一项数据，且每人的指标必须是有限数值")
    rng = np.random.default_rng(SEED)
    samples = rng.choice(values, size=(5000, len(values)), replace=True)
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return {"people": len(values), "mean": values.mean(), "low": low, "high": high}


def score_people(predictions, *, min_per_class=3):
    """按人评分。原实验每类至少 3 窗，随机抽查显式指定每类至少 1 窗。"""
    if not isinstance(min_per_class, int) or min_per_class < 1:
        raise ValueError("每类至少需要一个可判窗口")
    rows = []
    keys = ["subject", "session", "model", "seconds"]
    if predictions[keys].isna().any().any():
        raise ValueError("逐窗预测缺少被试、轮次、模型或校准时长")
    if not predictions[["y", "pred"]].isin([0, 1]).all().all():
        raise ValueError("真实标签和预测类别必须是 0 或 1")
    if not np.isfinite(predictions["score"].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("预测分数含缺失或非有限值")
    # 班级用 block，公开库用 run。重复同一窗会虚增可评分窗数。
    segment = "block" if "block" in predictions else "run"
    if {segment, "start_sec"}.issubset(predictions):
        if predictions.duplicated(keys + [segment, "start_sec"]).any():
            raise ValueError("同一窗口有重复预测，请按模型和校准方案分别评分")
    for key, group in predictions.groupby(keys):
        opened = group[group["y"] == 0]
        closed = group[group["y"] == 1]
        if min(len(opened), len(closed)) < min_per_class:
            continue
        open_recall = (opened["pred"] == 0).mean()
        closed_recall = (closed["pred"] == 1).mean()
        row = dict(zip(keys, key))
        row.update(
            windows=len(group), open_recall=open_recall, closed_recall=closed_recall,
            ba=(open_recall + closed_recall) / 2,
            auc=roc_auc_score(group["y"], group["score"]),
            fallback=group["fallback"].iloc[0],
        )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_scores(scores):
    rows = []
    keys = ["session", "model", "seconds"]
    if scores.duplicated(keys + ["subject"]).any():
        raise ValueError("同一方案中每名被试只能计入一次")
    for key, group in scores.groupby(keys):
        row = dict(zip(keys, key))
        row.update(mean_interval(group["ba"]))
        row["windows"] = group["windows"].sum()
        row["open_recall"] = group["open_recall"].mean()
        row["closed_recall"] = group["closed_recall"].mean()
        row["auc"] = group["auc"].mean()
        row["fallbacks"] = group["fallback"].sum()
        rows.append(row)
    return pd.DataFrame(rows)


def paired_gain(after, before, name):
    """两个 Series 都以被试编号为索引。只比较同一人，数值单位为百分点。"""
    if not after.index.is_unique or not before.index.is_unique:
        raise ValueError("配对比较要求每种方案中每人只有一个指标")
    difference = 100 * (after - before).dropna().round(12)
    if difference.empty:
        raise ValueError(f"{name} 没有可配对的被试")
    row = mean_interval(difference)
    row.update(comparison=name, better=(difference > 0).sum(),
               same=(difference == 0).sum(), worse=(difference < 0).sum())
    return row
