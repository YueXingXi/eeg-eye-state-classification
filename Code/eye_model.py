"""从班级原始脑电提取共用特征并训练 M0、M1、M2。独立单窗预测使用存档 M2。"""

import json

import pandas as pd

from model import classifier, inference
from model.csv_window import read_recording, select_window, state_blocks
from model.eeg_data import FS, TRAIN_STARTS, make_manifest
from model.paths import CODE, DATA

ROOT = CODE.parent
RAW = DATA / "data_raw"
PROTOCOL = "bands-fooof-v2"
BATCH = CODE / "weights"
STATES = ("睁眼", "闭眼")
MODELS = tuple(classifier.FEATURES)
band_features = inference.band_features


def read_class_session(subject, session):
    """只打开指定轮次的原始 CSV。两轮使用相同的分段和标签约定。"""
    path = RAW / subject / f"session{session}" / "eeg_data.csv"
    frame, channels = read_recording(path)
    blocks = state_blocks(frame)
    if [label for _, _, label in blocks] != [1, 0, 1, 0]:
        raise ValueError(f"{subject} 第 {session} 轮的四段睁闭眼标记不完整")
    return path, frame, channels, blocks


def extract_training_features():
    """第一轮每段取三个不重叠的 8 秒窗，计算三频带对数功率及 FOOOF 的 α 峰贡献。"""
    # 沿用研究的纳入规则。有些排除标记仅在预处理目录，电压始终取自原始版。
    manifest = make_manifest(RAW.parent)
    subjects = manifest.loc[manifest["included"], "subject"].sort_values()
    if len(subjects) < 2:
        raise ValueError("留一人训练至少需要两名记录完整的同学")
    print(f"      纳入 {len(subjects)} 人，排除 {len(manifest) - len(subjects)} 人。"
          f"Fp1、Fp2，{FS} Hz，每次取 8 秒。", flush=True)
    rows = []
    for subject in subjects:
        path, frame, channels, blocks = read_class_session(subject, 1)
        for block in range(1, len(blocks) + 1):
            for start in TRAIN_STARTS:
                try:
                    signal, info = select_window(frame, channels, blocks, FS, block=block, start=start)
                    bands = band_features(signal, FS)
                except ValueError as error:
                    raise ValueError(f"{path} 第 {block} 段第 {start} 秒训练窗异常，{error}") from error
                rows.append(dict(subject=subject, session=1, block=block, start_sec=start,
                                 duration=8, condition="raw", y=1 - info["label"], **bands))
    return pd.DataFrame(rows)


def train_class_models(features):
    """每次留出一人，三种模型都在其余同学的同一批第一轮窗口上训练。"""
    table = classifier.train_folds(features, MODELS)
    folds = table.set_index(["subject", "model"], verify_integrity=True).sort_index()
    subjects = sorted(features["subject"].unique())
    expected = pd.MultiIndex.from_product([subjects, MODELS])
    if not folds.index.equals(expected) or not folds.train_people.eq(len(subjects) - 1).all():
        raise ValueError("留一人训练不完整，请核对每个人的三个模型及第一轮有效窗口数")
    return folds


def class_models():
    """加载单窗预测所用的 M2 留一被试参数。"""
    table = pd.read_csv(BATCH / "folds.csv", float_precision="round_trip")
    folds = table[table.model == "M2"].set_index("subject", verify_integrity=True).sort_index()
    if ("protocol" not in folds or not folds.protocol.eq(PROTOCOL).all()
            or len(folds) != 46 or not folds.train_people.eq(45).all()
            or not folds.train_windows.eq(540).all() or "coef_G_alpha" not in folds):
        raise ValueError("班级留一人模型参数不完整，请检查训练记录或 folds.csv")
    return folds


def parameters(path, fs):
    """项目原始记录使用留人参数，普通 CSV 使用全班第一轮训练的通用参数。"""
    if path.is_relative_to(RAW):
        parts = path.relative_to(RAW).parts
        if len(parts) == 3 and parts[1] in ("session1", "session2") and path.name == "eeg_data.csv":
            if fs != FS:
                raise ValueError("项目的班级原始记录固定为 250 Hz")
            folds = class_models()
            if parts[0] in folds.index:
                return folds.loc[parts[0]].to_dict(), f"留出 {parts[0]}，用其余 45 人训练"
    saved = json.loads((BATCH / "universal.json").read_text(encoding="utf-8"))
    params = saved["model"]
    if (saved.get("protocol") != PROTOCOL or saved.get("features") != classifier.FEATURES["M2"]
            or params.get("model") != "M2" or "coef_G_alpha" not in params):
        raise ValueError("单次预测需要带 FOOOF 峰贡献的四特征 M2 参数，请检查 universal.json")
    return params, "通用模型，班级 46 人第一轮训练"


def predict_window(signal, fs, params):
    """复用原单窗推理，附上控制台显示所需的三频带功率、峰贡献和中文类别。"""
    result = inference.predict_window(signal, fs, params, return_features=True)
    return dict(result, predicted=STATES[result["pred"]])
