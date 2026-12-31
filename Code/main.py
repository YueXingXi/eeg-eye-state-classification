"""直接运行会重新训练三个睁闭眼模型，显示 Matplotlib 结果图并保存到 results 目录。
只测自己的 CSV，可填写下面的 CSV_PATH，或把文件路径作为脚本参数。
输入为 Fp1,Fp2 两列原始微伏电压，整份无标签记录应保持同一状态。
"""

import argparse
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True

# 在 PyCharm 直接运行即可。仅在单独预测自己的文件时填写路径，例如 r"D:\EEG.csv"。
CSV_PATH = ""
SAMPLE_RATE = 250
DEFAULT_SEED = 3395704897  # 汇报批次的抽窗种子，可用 --seed 覆盖。

import numpy as np
import pandas as pd

from model import evaluate, inference, report
from model.csv_window import read_window, select_window
from model.eeg_data import FS, FS_PUBLIC, TRAIN_STARTS
from model.paths import RESULTS
from eye_model import (MODELS, RAW, STATES, class_models, extract_training_features, parameters,
                       predict_window, read_class_session, train_class_models)


def classify(path, fs, window, params, source):
    """先用电压打分，再用原始标签核对。班级原始标签 1 为睁眼，0 为闭眼。"""
    signal, info = window
    result = predict_window(signal, fs, params)
    actual = None if info["label"] is None else STATES[1 - info["label"]]
    return dict(path=path, fs=fs, source=source, **info, **result, actual=actual)


def predict_csv(path=None, *, fs=FS, block=None, start=None, seed=DEFAULT_SEED):
    """从一份 CSV 取一个窗。默认按种子抽窗，指定起点时按段内秒数截取。"""
    rng = np.random.default_rng(seed)
    if path is None:
        subject = rng.choice(class_models().index)
        path = RAW / subject / "session2" / "eeg_data.csv"
    path = Path(path).expanduser().resolve()
    params, source = parameters(path, fs)
    window = read_window(path, fs, block=block, start=start, rng=rng)
    return classify(path, fs, window, params, source)


def test_class(seed, folds, *, fixed=False):
    """随机时每段只抽一次，固定时三个模型均评估同一组互不重叠的起点。"""
    rng = np.random.default_rng(seed)
    results, rejected = [], []
    subjects = folds.index.unique("subject")
    starts = TRAIN_STARTS if fixed else (None,)
    for subject in subjects:
        path, frame, channels, blocks = read_class_session(subject, 2)
        params = {model: dict(row, model=model) for model, row in folds.loc[subject].iterrows()}
        source = f"留出 {subject}，用其余 {len(subjects) - 1} 人训练"
        for block, start in product(range(1, 5), starts):
            try:
                signal, info = select_window(frame, channels, blocks, FS, block=block, start=start, rng=rng)
                bands = inference.band_features(signal, FS)
            except ValueError as error:
                rejected.append(f"{subject} 第 {block} 段 {start if fixed else '随机起点'}  {error}")
                continue
            # 模型只接收相同的频带特征，各自选择输入列。标签仅用于分段和事后核对。
            predictions = {model: inference.predict_features(bands, params[model]) for model in MODELS}
            results.append(dict(subject=subject, path=path, fs=FS, source=source, **info,
                                features=bands, predictions=predictions, actual=STATES[1 - info["label"]]))
    if not results:
        raise ValueError("所有窗口都未通过质控，请检查数据质量")
    example = results[0] if fixed else results[int(rng.integers(len(results)))]
    return results, rejected, example


def evaluate_class(results, *, min_per_class=1):
    """将每个窗口的三个预测展开为三行，按模型、按人评分。"""
    rows = []
    for r in results:
        # 原始 label=1 指睁眼，评估使用的 y=1 指闭眼。
        for model in MODELS:
            prediction = r["predictions"][model]
            rows.append(dict(subject=r["subject"], session=2, block=r["block"], start_sec=r["start_sec"],
                             model=model, seconds=0, fallback=False, y=1 - r["label"],
                             pred=prediction["pred"], score=prediction["score"]))
    people = evaluate.score_people(pd.DataFrame(rows), min_per_class=min_per_class)
    if people.empty:
        raise ValueError("没有同时可评估两类状态的同学，请检查数据质量")
    return people


OUTPUT_ROOT = RESULTS


def print_predictions(results, rejected):
    print("逐窗预测    时间为段内秒数，功率单位为 dB。每行共用一个窗口，分数达到 0 判闭眼。")
    print("被试   段   起点    终点       θ      α      β   α峰贡献   真实  | M0 分数  预测 核对 | M1 分数  预测 核对 | M2 分数  预测 核对")
    for r in results:
        start, f = r["start_sec"], r["features"]
        cells = []
        for model in MODELS:
            prediction = r["predictions"][model]
            state = STATES[prediction["pred"]]
            check = "正确" if state == r["actual"] else "误判"
            cells.append(f"{prediction['score']:+8.5f} {state} {check}")
        print(f"{r['subject']}  {r['block']}  {start:6.3f}  {start + 8:6.3f}  "
              f"{f['L_theta']:6.2f} {f['L_alpha']:6.2f} {f['L_beta']:6.2f} {f['G_alpha']:7.2f}   "
              f"{r['actual']}  | " + " | ".join(cells))
    for message in rejected:
        print(f"未判定    {message}")


def run_experiment(seed=DEFAULT_SEED, *, details=False, fixed=False, show=True):
    """每次从原始记录训练。在相同测试数据上比较三组，不按结果挑选起点。"""
    print("双通道前额脑电  |  睁闭眼识别")
    print("M0  基线    α 对数功率")
    print("M1  对照    θ、α、β 三个频带的对数功率")
    print("M2  主模型  在 M1 上加入 FOOOF 估计的 α 峰贡献\n")
    print("[1/4] 从第一轮原始脑电提取频带功率和峰贡献", flush=True)
    features = extract_training_features()
    print(f"[2/4] 在 {len(features)} 条训练数据上逐人留出，各折独立标准化并拟合逻辑回归", flush=True)
    folds = train_class_models(features)
    print(f"      每个模型 {len(folds.index.unique('subject'))} 折，共 {len(folds)} 次拟合。")
    setting = "固定起点 3、11、19 秒" if fixed else f"随机种子 {seed}"
    print(f"[3/4] 第二轮测试，三个模型共用相同起点。{setting}", flush=True)
    results, rejected, example = test_class(seed, folds, fixed=fixed)
    print(f"[4/4] 统计结果并生成图表。有效 {len(results)} 次，排除 {len(rejected)} 次。", flush=True)
    people = evaluate_class(results, min_per_class=3 if fixed else 1)
    if details:
        print("\n各折系数与截距（未使用的特征列留空）")
        print(folds.filter(regex="^coef_|^intercept$").to_string(na_rep=""))
        print_predictions(results, rejected)
        print_result(example)
        print("\n个人成绩")
        print(people.to_string(index=False))
    return report.publish(OUTPUT_ROOT, None if fixed else seed, results, rejected, features, folds, people,
                          show=show)


def print_result(result):
    t, fs, first = result["start_sec"], result["fs"], result["start_sample"]
    f = result["features"]
    print(f"输入文件    {result['path']}")
    print(f"选中窗口    第 {result['block']} 段（共 {result['block_sec']:.8g} 秒），"
          f"段内 {t:.8g} 至 {t + 8:.8g} 秒")
    print(f"采样信息    Fp1、Fp2    {fs} Hz    {8 * fs} 行    signal[{first}:{first + 8 * fs}]")
    print(f"频带功率    θ {f['L_theta']:.2f} dB    α {f['L_alpha']:.2f} dB    β {f['L_beta']:.2f} dB")
    print(f"FOOOF 估计的 α 峰贡献    {f['G_alpha']:.3f} dB")
    if "predictions" in result:
        print(f"零校准，{result['source']}")
        print(f"核对标签    实际为{result['actual']}")
        for model, prediction in result["predictions"].items():
            state = STATES[prediction["pred"]]
            check = "判断正确" if state == result["actual"] else "判断错误"
            print(f"{model} 预测结果    {state}（分数 {prediction['score']:+.5f}）    {check}")
        return
    print(f"模型        M2 零校准，{result['source']}")
    print(f"预测结果    {result['predicted']}（分数 {result['score']:+.5f}，达到 0 判闭眼）")
    if result["actual"] is not None:
        check = "判断正确" if result["predicted"] == result["actual"] else "判断错误"
        print(f"核对标签    实际为{result['actual']}，{check}")
    else:
        print("真实状态    文件未提供标签，无法核对对错")


def choose_csv():
    """只有主动选择 --choose 才打开系统文件选择框。"""
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        return filedialog.askopenfilename(parent=root, title="选择脑电 CSV（原始微伏）",
                                          filetypes=[("脑电 CSV", "*.csv")])
    finally:
        root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("csv", nargs="?", help="一份双通道脑电 CSV 的路径")
    inputs.add_argument("--choose", action="store_true", help="选择一份 CSV")
    parser.add_argument("--fs", type=int, choices=(FS, FS_PUBLIC), default=SAMPLE_RATE, help="采样率 Hz")
    parser.add_argument("--block", type=int, help="睁闭眼段号，从 1 开始")
    parser.add_argument("--start", type=float, help="段内起点秒数，省略时按种子抽取")
    parser.add_argument("--seed", type=int, help=f"抽窗随机种子，默认 {DEFAULT_SEED}（汇报批次）")
    parser.add_argument("--fixed", action="store_true", help="以每段第 3、11、19 秒作为测试起点")
    parser.add_argument("--details", action="store_true", help="展开训练系数、每次预测与个人成绩")
    parser.add_argument("--no-show", action="store_true", help="只保存报告和图片，不显示 Matplotlib 图窗")
    parser.add_argument("--one", action="store_true", help="按种子抽取一个班级窗口，仅用 M2 预测")
    # 兼容之前保存的运行配置。班级实验现在每次都从原始 CSV 重新训练。
    parser.add_argument("--retrain", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    path = args.csv or CSV_PATH
    single = bool(path or args.choose or args.one or args.block is not None or args.start is not None)
    if args.fixed and (single or args.seed is not None):
        parser.error("--fixed 用于全班固定起点测试，不能同时指定随机种子或单次预测")
    if args.retrain and single:
        parser.error("--retrain 只用于班级整体测试，请留空 CSV_PATH 并去掉单窗选项")
    if args.choose:
        path = choose_csv()
        if not path:
            print("已取消选择，未进行预测。")
            return 0
    if not path and args.fs != FS:
        parser.error("班级记录为 250 Hz。请指定自己的 CSV 后再使用 --fs 160")
    seed = args.seed if args.seed is not None else DEFAULT_SEED
    try:
        if single:
            result = predict_csv(path or None, fs=args.fs, block=args.block, start=args.start, seed=seed)
            if args.start is None:
                print(f"随机 8 秒预测    随机种子 {seed}")
            print_result(result)
        else:
            run_experiment(seed, details=args.details, fixed=args.fixed, show=not args.no_show)
    except (OSError, ValueError, KeyError) as error:
        print(f"无法预测，{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
