"""从双通道 Welch 功率谱提取频带功率和 FOOOF 的 α 频带峰贡献。"""

import warnings

import numpy as np
from scipy.signal import welch

from .eeg_data import FS

# FOOOF 1.1.1 在导入时会调整全局警告设置。只过滤它本身的迁移提示。
with warnings.catch_warnings(record=True) as notices:
    from fooof import FOOOF
    from fooof.core.errors import FOOOFError
for notice in notices:
    if not (notice.category is DeprecationWarning and "The `fooof` package" in str(notice.message)):
        warnings.warn_explicit(notice.message, notice.category, notice.filename, notice.lineno)

FIT_OPTIONS = dict(aperiodic_mode="fixed", peak_width_limits=(1.0, 6.0), max_n_peaks=3,
                   min_peak_height=0.10, peak_threshold=2.0)


def mean_psd(signal, fs=FS):
    """signal 的形状是 (采样点数, 2)。每列先求功率谱，再平均功率。"""
    if signal.ndim != 2 or signal.shape[1] != 2 or len(signal) < 2 * fs:
        raise ValueError("频谱估计需要至少 2 秒、两列电压")
    # 按时间定窗。班级 250 Hz 和外部 160 Hz 的频点间隔均为 0.5 Hz。
    freq, power = welch(
        signal, fs=fs, axis=0, window="hann", nperseg=2 * fs,
        noverlap=fs, nfft=2 * fs, detrend="linear", scaling="density",
    )
    return freq, power.mean(axis=1)


def band_power(freq, psd, low, high):
    """频带功率 = 每个频点的谱密度之和 × 频率间隔。右端点留给下一频带。"""
    in_band = (freq >= low) & (freq < high)
    step = freq[1] - freq[0]
    return psd[in_band].sum() * step


def traditional_features(freq, psd):
    theta = band_power(freq, psd, 4, 8)
    alpha = band_power(freq, psd, 8, 13)
    beta = band_power(freq, psd, 13, 30)
    total = band_power(freq, psd, 3, 30)
    if not np.isfinite(psd).all() or min(theta, alpha, beta, total) <= 0:
        raise ValueError("传统频带功率无效")

    # r_alpha 保留给描述性分析，三个分类器均不使用它。
    return {
        "L_theta": float(10 * np.log10(theta)),
        "L_alpha": float(10 * np.log10(alpha)),
        "L_beta": float(10 * np.log10(beta)),
        "r_alpha": float(alpha / total),
    }


def alpha_peak_contribution(freq, psd):
    """用 3–30 Hz 线性功率谱拟合，再对 8 ≤ f < 13 Hz 内的峰贡献取平均，单位 dB。"""
    use = (freq >= 3) & (freq <= 30)
    f, power = freq[use], psd[use]
    if not np.array_equal(f, np.arange(3, 30.5, 0.5)):
        raise ValueError("FOOOF 需覆盖 3–30 Hz，频率间隔为 0.5 Hz")
    if not np.isfinite(power).all() or np.any(power <= 0):
        raise ValueError("FOOOF 需要有限、正值的线性谱密度")

    model = FOOOF(**FIT_OPTIONS, verbose=False)
    try:
        model.fit(f, power)
    except (FOOOFError, FloatingPointError, RuntimeError, ValueError) as exc:
        raise ValueError(f"FOOOF 拟合失败，{exc}") from exc
    if (not model.has_model or not np.isfinite(model.aperiodic_params_).all()
            or not np.isfinite(model.gaussian_params_).all()):
        raise ValueError("FOOOF 未能得到有效的拟合参数")

    # 所有峰落入 α 频带的部分都计入，包括相邻峰的尾部。拟合成功但无峰时贡献为 0。
    alpha = f[(f >= 8) & (f < 13)]
    periodic = np.zeros_like(alpha)
    for center, height, sigma in model.gaussian_params_:
        if sigma <= 0:
            raise ValueError("FOOOF 拟合峰宽无效")
        periodic += 10 * height * np.exp(-0.5 * ((alpha - center) / sigma) ** 2)
    return float(periodic.mean())

def model_features(freq, psd):
    """每个窗口只拟合一次。拟合失败时整组跳过，保证三组测试样本相同。"""
    features = traditional_features(freq, psd)
    features["G_alpha"] = alpha_peak_contribution(freq, psd)
    return features
