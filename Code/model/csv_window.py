"""从单一状态 CSV 或班级原始记录中选取连续 8 秒，不拼接、不补点。"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from .eeg_data import FS, FS_PUBLIC, MAX_TIME_JUMP, quality_reason, run_edges


def read_recording(path):
    """允许两列纯数值无表头。带表头时按名称找电极，避免误把时间列当成电压。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        first = next(csv.reader(stream), [])
    if not first:
        raise ValueError("CSV 为空或第一行为空")
    try:
        for value in first:
            float(value)
    except ValueError:
        names = [name.strip().lower() for name in first]
        header = 0
    else:
        if len(first) != 2:
            raise ValueError("无表头时只接收 Fp1、Fp2 两列原始微伏电压，请勿使用预处理文件")
        names = ["fp1", "fp2"]
        header = None

    pairs = [pair for pair in (["fp1", "fp2"], ["channel1", "channel2"])
             if set(pair) <= set(names)]
    if len(pairs) != 1 or len(set(names)) != len(names):
        raise ValueError("请提供唯一的 Fp1,Fp2 或 channel1,channel2 两列电压")
    frame = pd.read_csv(path, header=header, names=names, encoding="utf-8-sig",
                        skip_blank_lines=False, float_precision="round_trip")
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("CSV 数据列数与表头不一致")
    if frame.empty:
        raise ValueError("CSV 没有电压数据")
    return frame, pairs[0]


def state_blocks(frame):
    if "label" not in frame:
        # 无标记时由使用者保证整份文件在同一状态下连续录制。
        return [(0, len(frame), None)]
    labels = pd.to_numeric(frame["label"], errors="coerce").to_numpy()
    edges = run_edges(labels)
    # 缺失标签、无任务(2)、视频(3)等都划断当前段，不能删行后再拼接。
    blocks = [(int(a), int(b), int(labels[a])) for a, b in zip(edges[:-1], edges[1:])
              if labels[a] in (0, 1)]
    if not blocks:
        raise ValueError("找不到班级 label=1 或 0 的状态段。自己的单一状态文件只需两列电压")
    return blocks


def csv_quality_reason(signal, times, fs):
    """沿用原始质控。另查首尾时差，避免按错误采样率截取整窗。"""
    reason = quality_reason(signal, times, fs)
    if reason:
        return reason
    if times is not None and abs((times[-1] - times[0]) - (len(signal) - 1) / fs) > MAX_TIME_JUMP:
        return "窗口的时间跨度与 8 秒不符，请核对采样率和时间戳单位（秒）"
    return ""


def select_window(frame, channels, blocks, fs, *, block=None, start=None, rng=None):
    """段号从 1 开始，每个能容纳 8 秒的起点等可能。start_sec 为段内秒，start_sample 为文件内零基行号。"""
    if fs not in (FS, FS_PUBLIC):
        raise ValueError("只支持 250 Hz 或 160 Hz")
    length = 8 * fs
    if block is None and len(blocks) == 1:
        block = 1
    if block is not None and not 1 <= block <= len(blocks):
        raise ValueError(f"段号应为 1 至 {len(blocks)}")
    if start is not None and block is None:
        raise ValueError("文件有多个状态段，指定起点时请同时用 --block 选择段号")

    if start is None:
        # 长度恰为 8 秒时也有一个合法起点。抽到有质量问题的窗会报错，不重抽。
        counts = [max(0, b - a - length + 1) if block in (None, i) else 0
                  for i, (a, b, _) in enumerate(blocks, 1)]
        if not sum(counts):
            raise ValueError(f"所选范围不足连续 8 秒，{fs} Hz 需要至少 {length} 行")
        rng = np.random.default_rng(rng)
        offset = int(rng.integers(sum(counts)))
        for block, count in enumerate(counts, 1):
            if offset < count:
                break
            offset -= count
    else:
        left, right, _ = blocks[block - 1]
        last = (right - left - length) / fs
        if last < 0:
            raise ValueError(f"第 {block} 段不足 8 秒，{fs} Hz 需要至少 {length} 行")
        if not np.isfinite(start) or not 0 <= start <= last:
            raise ValueError(f"起点超出第 {block} 段，请输入 0 至 {last:g} 秒")
        offset = round(start * fs)

    left, _, label = blocks[block - 1]
    first = left + offset
    rows = frame.iloc[first:first + length]
    signal = rows[channels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    times = None
    if "timestamp" in rows:
        times = pd.to_numeric(rows["timestamp"], errors="coerce").to_numpy(dtype=float)
    reason = csv_quality_reason(signal, times, fs)
    if reason:
        raise ValueError(f"第 {block} 段从 {offset / fs:.8g} 秒起的窗口未通过检查，{reason}")
    position = dict(block=block, start_sample=first, start_sec=offset / fs,
                    block_sec=(blocks[block - 1][1] - left) / fs, label=label)
    return signal, position


def read_window(path, fs, *, block=None, start=None, rng=None):
    """读一份 CSV，抽一个窗。批量测试时复用同一份记录，直接调用 select_window。"""
    frame, channels = read_recording(path)
    return select_window(frame, channels, state_blocks(frame), fs, block=block, start=start, rng=rng)
