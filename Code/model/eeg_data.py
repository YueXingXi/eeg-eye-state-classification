"""读取班级脑电。所有样本位置从 0 开始，区间包含左端、不包含右端。"""

from pathlib import Path

import numpy as np
import pandas as pd


FS = 250                   # 每秒 250 个采样点
MAX_TIME_JUMP = 0.5        # 设置明显时间跳变界限 0.5s，仅把明显大于分包抖动的跳变视作断点
FS_PUBLIC = 160           # 兼容 160 Hz 的双通道 CSV
TRAIN_STARTS = (3, 11, 19)  # 每个状态段内 8 秒训练窗的起点


def make_manifest(data_dir):
    """合并两版数据的被试清单"""
    rows = {}
    for version in ["raw", "processed"]:
        folder = Path(data_dir) / ("data_" + version)
        if not folder.is_dir():
            raise FileNotFoundError(f"找不到数据目录 {folder}")
        for person in sorted(folder.glob("S*")):
            if not person.is_dir():
                continue
            subject = person.name.rstrip("#")
            if subject not in rows:
                rows[subject] = {
                    "subject": subject, "raw_sessions": 0, "processed_sessions": 0,
                    "reason": "",
                }
            row = rows[subject]
            row[version + "_sessions"] = len(list(person.glob("session*/*.csv")))
            note = person / "readme.txt"
            if note.exists():
                # 略去标题，把采集异常和使用建议保留在清单的一行中。
                lines = note.read_text(encoding="utf-8-sig").splitlines()
                row["reason"] = " ".join(line for line in lines[1:] if line)
            elif person.name.endswith("#") and not row["reason"]:
                row["reason"] = "特殊采集记录，需人工核查"

    for row in rows.values():
        if not row["reason"] and (row["raw_sessions"] != 2 or row["processed_sessions"] != 2):
            row["reason"] = "原始版或预处理版的轮次数不为 2"
        row["included"] = row["reason"] == ""
    return pd.DataFrame(list(rows.values()))


def run_edges(values):
    """找到相同取值的连续段。"""
    values = np.asarray(values)
    changes = np.flatnonzero(values[1:] != values[:-1]) + 1
    return np.r_[0, changes, len(values)]


def quality_reason(signal, times, fs=FS):
    """仅检查本窗口。有限的大幅波动留给后面的敏感性分析。"""
    if not np.isfinite(signal).all():
        return "电压含非有限值"
    if times is not None:
        if not np.isfinite(times).all():
            return "时间戳含非有限值"
        if np.any(np.abs(np.diff(times)) > MAX_TIME_JUMP):
            return "时间戳跳变超过 0.5 秒"

    for channel in signal.T:
        run_lengths = np.diff(run_edges(channel))
        if np.any(run_lengths >= 0.5 * fs):
            return "通道连续至少 0.5 秒完全相同"
    return ""
