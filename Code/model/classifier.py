"""第 2 步：逻辑回归、留一被试验证和个人阈值校准。只从 8 秒特征表取数。"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# 三组采用同一分类器。M1 对照相邻频带的作用，M2 对照 FOOOF 峰贡献的增量。
FEATURES = {
    "M0": ["L_alpha"],
    "M1": ["L_theta", "L_alpha", "L_beta"],
    "M2": ["L_theta", "L_alpha", "L_beta", "G_alpha"],
}
REGULARIZATION = 0.05


def check_windows(data):
    """班级和跨库训练共享的检查。分组前先拦截缺失编号，避免被 pandas 静默略过。"""
    if data.empty or data["subject"].isna().any():
        raise ValueError("需要非空的窗口表和完整的被试编号")
    if not data["session"].isin([1, 2]).all() or not data["y"].isin([0, 1]).all():
        raise ValueError("轮次须为 1 或 2，睁闭眼标签须为 0 或 1")
    if "condition" in data and (data["condition"].isna().any() or data["condition"].nunique() != 1):
        raise ValueError("每次只比较一种处理条件")
    if "duration" in data and not data["duration"].isin([8]).all():
        raise ValueError("分类只用 8 秒窗口")
    if "fit_ok" in data and not data["fit_ok"].isin([True]).all():
        raise ValueError("请在建模前排除质控或特征提取失败的窗口")
    if {"block", "start_sec"}.issubset(data):
        keys = ["subject", "session", "block", "start_sec"]
        if data[["block", "start_sec"]].isna().any().any() or data.duplicated(keys).any():
            raise ValueError("窗口位置缺失或重复，请检查切窗和处理条件")


def train_model(train, columns):
    """只用训练人的 S1。每个人权重相同，每个人的睁眼、闭眼各占一半。"""
    check_windows(train)
    if not train["session"].eq(1).all():
        raise ValueError("只允许用非空的第一轮数据训练")
    if (train.groupby("subject")["y"].nunique() < 2).any():
        raise ValueError("每名训练者都应包含睁眼和闭眼两类")
    if {"subject", "session", "block", "run", "label", "y"}.intersection(columns):
        raise ValueError("被试、轮次、段号和标签不能作为模型特征")
    missing = set(columns) - set(train.columns)
    if missing:
        raise ValueError(f"缺少训练特征 {sorted(missing)}，请重新提取特征")
    x = train[columns]
    if not np.isfinite(x.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("训练特征含缺失或非有限值")
    y = train["y"]
    counts = train.groupby(["subject", "y"])["y"].transform("size")
    n_people = train["subject"].nunique()
    weights = 1 / (2 * n_people * counts)

    # 先学会训练集的各列均值和标准差，测试时原样复用。
    scaler = StandardScaler()
    scaler.fit(x, sample_weight=weights)
    z = scaler.transform(x)

    # 权重之和为 1，在这里 C = 1/λ。截距不惩罚。
    classifier = LogisticRegression(C=1 / REGULARIZATION, solver="lbfgs",
                                    max_iter=500, tol=1e-8)
    classifier.fit(z, y, sample_weight=weights)
    return scaler, classifier


def personal_threshold(first_session, seconds, pair=1):
    """返回阈值和是否因校准窗不全而回退。输入表必须已有 score 列。"""
    if seconds == 0:
        return 0.0, False
    if seconds not in (16, 32, 48):
        raise ValueError("校准时长只能为 0、16、32 或 48 秒")
    if pair not in (1, 2):
        raise ValueError("只可使用第一对或第二对睁闭眼段")
    if (not first_session["session"].isin([1]).all() or first_session["subject"].isna().any()
            or first_session["subject"].nunique() > 1):
        raise ValueError("校准输入只能来自同一人的第一轮")
    if "duration" in first_session and not first_session["duration"].isin([8]).all():
        raise ValueError("个人校准只使用 8 秒窗口")
    if "model" in first_session and first_session["model"].nunique(dropna=False) > 1:
        raise ValueError("校准分数只能来自同一个模型")

    # 一对睁闭眼窗共 16 秒。32 秒校准时每类取前两窗。
    m = int(seconds) // 16
    starts = [3, 11, 19][:m]
    first_block = 2 * pair - 1
    in_pair = first_session["block"].isin([first_block, first_block + 1])
    chosen = first_session[in_pair & first_session["start_sec"].isin(starts)]
    opened = chosen[chosen["block"] == first_block]
    closed = chosen[chosen["block"] == first_block + 1]
    if opened["start_sec"].duplicated().any() or closed["start_sec"].duplicated().any():
        raise ValueError("校准窗口重复，请检查切窗或是否混入其他模型")
    if len(opened) != m or len(closed) != m:
        return 0.0, True  # 不能用后面的窗凑够时长
    if not opened["y"].isin([0]).all() or not closed["y"].isin([1]).all():
        raise ValueError("校准段应按睁眼、闭眼排列")
    if not np.isfinite(chosen["score"].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("校准分数包含无效值")

    # 两类窗数相等，中点也等于这 2m 个分数的总体均值。
    midpoint = (opened["score"].mean() + closed["score"].mean()) / 2
    threshold = m / (m + 2) * midpoint
    return threshold, False


def enough_windows(data):
    """只用于训练人筛选。每类至少 3 窗，测试人数留到评分时再统计。"""
    counts = data.groupby(["subject", "y"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[0, 1], fill_value=0)
    keep = counts.index[(counts[0] >= 3) & (counts[1] >= 3)]
    return data[data["subject"].isin(keep)]


def fit_fold(train, subject, name):
    """拟合一折，导出预测所需的均值、标准差、系数和截距。"""
    if train["subject"].eq(subject).any():
        raise ValueError("留出者不能参与该折训练")
    columns = FEATURES[name]
    scaler, classifier = train_model(train, columns)
    # 保存后可以手算某个窗口的分数：截距 + 各项标准化特征 × 相应系数。
    params = {"subject": subject, "model": name,
              "train_people": train["subject"].nunique(), "train_windows": len(train),
              "intercept": classifier.intercept_[0]}
    for j, feature in enumerate(columns):
        params["mean_" + feature] = scaler.mean_[j]
        params["scale_" + feature] = scaler.scale_[j]
        params["coef_" + feature] = classifier.coef_[0, j]
    return scaler, classifier, params


def train_folds(data, models):
    """在第一轮逐人留出，只训练分类器。第二轮单独取窗并测试。"""
    check_windows(data)
    if not data["session"].eq(1).all():
        raise ValueError("留一被试训练只允许第一轮数据")
    models = tuple(models)
    if not models or len(set(models)) != len(models) or not set(models).issubset(FEATURES):
        raise ValueError("请选择至少一个已定义的模型，且名称不能重复")
    eligible = enough_windows(data)
    folds = []
    for subject in sorted(data["subject"].unique()):
        train = eligible[eligible["subject"] != subject]
        if train.empty:
            raise ValueError(f"留出 {subject} 后，其他人第一轮没有每类至少 3 窗的可用训练数据")
        for name in models:
            _, _, params = fit_fold(train, subject, name)
            folds.append(params)
    return pd.DataFrame(folds)
