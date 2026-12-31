"""对同一个 8 秒窗计算一次特征，按各模型自己的标准化参数和系数打分。"""

import numpy as np

from .classifier import FEATURES
from .eeg_data import FS, FS_PUBLIC, quality_reason
from .spectrum import mean_psd, model_features


def band_features(signal, fs):
    """在同一个 Welch 功率谱上计算 M0、M1、M2 需要的频带特征。"""
    freq, power = mean_psd(signal, fs)
    return model_features(freq, power)


def predict_features(bands, params, *, threshold=0.0):
    """只使用当前模型需要的特征和训练参数，不从测试数据学习均值或标准差。"""
    model = params.get("model")
    if model not in FEATURES or not np.isfinite(threshold):
        raise ValueError("请提供有效的模型参数和有限的判断阈值")
    required = ["intercept"] + [p + key for key in FEATURES[model] for p in ("mean_", "scale_", "coef_")]
    if any(k not in params or not np.isfinite(params[k]) for k in required):
        raise ValueError(f"{model} 参数无效或缺失，请使用匹配当前特征的模型重新训练")
    score = float(params["intercept"])
    for name in FEATURES[model]:
        if name not in bands:
            raise ValueError(f"{model} 缺少输入 {name}，请重新提取特征")
        scale = float(params["scale_" + name])
        if scale <= 0:
            raise ValueError(f"{name} 训练标准差无效")
        z = (bands[name] - params["mean_" + name]) / scale
        score += z * params["coef_" + name]
    if not np.isfinite(score):
        raise ValueError(f"{model} 分数无效，请核对参数和输入单位")
    return {"score": float(score), "threshold": float(threshold), "pred": int(score >= threshold)}


def predict_window(signal, fs, params, *, threshold=0.0, return_features=False):
    """单独预测一窗 Fp1、Fp2 原始电压（微伏），分数达到阈值判闭眼。"""
    signal = np.asarray(signal, dtype=float)
    if fs not in (FS, FS_PUBLIC) or signal.shape != (8 * fs, 2):
        raise ValueError("需要 250 Hz 或 160 Hz 的完整 8 秒窗，按采样点 × 两通道排列")
    reason = quality_reason(signal, None, fs)
    if reason:
        raise ValueError(reason)
    bands = band_features(signal, fs)
    result = predict_features(bands, params, threshold=threshold)
    if return_features:
        result["features"] = bands
    return result
