"""只读的班级预测接口。无界面依赖，不训练、不导出实验结果。时间位置一律用段内采样点。"""

import json
import re
from pathlib import Path

import pandas as pd

from eye_model import BATCH, PROTOCOL, STATES, predict_window
from model.classifier import FEATURES
from model.csv_window import read_recording, select_window, state_blocks
from model.eeg_data import FS

WINDOW = 8 * FS


def window_starts(start, length, total):
    """完整覆盖 [start, start + length)。余量不足一窗时，最后一窗贴右侧，绝不越界。"""
    if any(type(x) is not int for x in (start, length, total)):
        raise ValueError("请按整数采样点选择区间")
    if length < WINDOW:
        raise ValueError("每次预测至少需要连续 8 秒")
    if start < 0 or start + length > total:
        raise ValueError("所选区间超出当前状态段，请缩短时长或提前起点")
    last = start + length - WINDOW
    starts = list(range(start, last + 1, WINDOW))
    if starts[-1] != last:
        starts.append(last)
    return starts


def load_models(folder):
    """用同一批存档参数。独立于原始数据所在盘符，按同学编号选择对应留人折。"""
    folds = pd.read_csv(folder / "folds.csv", float_precision="round_trip")
    saved = json.loads((folder / "universal.json").read_text(encoding="utf-8"))
    common = saved["model"]
    if not (len(folds) == 46 and folds.model.eq("M2").all() and folds.protocol.eq(PROTOCOL).all()
            and folds.train_people.eq(45).all() and folds.train_windows.eq(540).all()
            and saved["protocol"] == PROTOCOL and saved["features"] == FEATURES["M2"]
            and common["model"] == "M2" and common["train_people"] == 46 and common["train_windows"] == 552):
        raise ValueError("需要 bands-fooof-v2 的原版 M2 参数，请检查程序文件")
    return folds.set_index("subject", verify_integrity=True).to_dict("index"), common


class LocalEEG:
    """一份已选目录、一份正在查看的原始记录，以及只读 M2 权重。"""

    def __init__(self, weights=BATCH):
        self.folds, self.common = load_models(Path(weights))
        self.files = {}
        self.current = None

    def scan(self, directory):
        """只枚举班级目录结构。也接受项目根、data 和只含部分同学的目录。"""
        base = Path(directory)
        for root in (base / "data" / "data_raw", base / "data_raw", base):
            files = {}
            for path in sorted(root.glob("S*/session*/eeg_data.csv")):
                person = path.parent.parent.name
                session = re.fullmatch(r"session([1-9]\d*)", path.parent.name)
                if re.fullmatch(r"S\d+#?", person) and session and path.is_file():
                    files.setdefault(person, {})[int(session[1])] = path
            if files:
                break
        if not files:
            raise ValueError("未找到班级记录，请选择包含 S0001 等同学文件夹的 data_raw 目录。")
        self.files, self.current = files, None
        people = [dict(id=name, held_out=name in self.folds, sessions=sorted(files[name]))
                  for name in sorted(files, key=lambda n: (n not in self.folds, n))]
        return dict(path=str(root), people=people, fs=FS, window=WINDOW)

    def recording(self, person, session):
        """读取一轮，按原始标签划段。预览仅发送两路电压，不把真实答案传给界面。"""
        self.current = None
        if session not in self.files.get(person, {}):
            raise ValueError("该同学没有这轮记录，请重新选择")
        frame, channels = read_recording(self.files[person][session])
        if "label" not in frame:
            raise ValueError("班级原始 CSV 缺少 label 列，请检查目录")
        blocks = state_blocks(frame)
        self.current = person, frame, channels, blocks
        return [b - a for a, b, _ in blocks]

    def _block(self, block):
        if self.current is None:
            raise ValueError("请先加载一轮有效记录")
        blocks = self.current[3]
        if type(block) is not int or not 1 <= block <= len(blocks):
            raise ValueError("请选择有效的状态段")
        return blocks[block - 1]

    def waveform(self, block):
        """只对绘图数据做 JSON 转换，异常值在波形中留空，不回填模型输入。"""
        left, right, _ = self._block(block)
        _, frame, channels, _ = self.current
        values = frame.iloc[left:right][channels].apply(pd.to_numeric, errors="coerce")
        return json.loads(values.T.to_json(orient="values", double_precision=12))

    def predict(self, block, start, length):
        """始终将原始连续 8 秒交给既有函数，逐窗保留分数以及未通过检查的原因。"""
        left, right, label = self._block(block)
        person, frame, channels, blocks = self.current
        params = self.folds.get(person, self.common)
        rows = []
        for offset in window_starts(start, length, right - left):
            try:
                signal, info = select_window(frame, channels, blocks, FS, block=block, start=offset / FS)
                result = predict_window(signal, FS, params)
            except ValueError as error:
                rows.append(dict(start=offset, error=str(error)))
                continue
            # 仅供“查看计算”展示。分类和原始分数均来自 predict_window。
            terms = []
            for key in FEATURES["M2"]:
                value = result["features"][key]
                mean, scale, weight = (params[prefix + key] for prefix in ("mean_", "scale_", "coef_"))
                z = (value - mean) / scale
                terms.append(dict(key=key, value=value, mean=mean, scale=scale, z=z,
                                  weight=weight, contribution=z * weight))
            rows.append(dict(start=offset, sample=info["start_sample"], predicted=result["predicted"],
                             score=result["score"], intercept=params["intercept"], terms=terms))
        return dict(windows=rows, actual=STATES[1 - label])
