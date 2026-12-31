"""按源码位置定位数据和输出，运行时不依赖当前工作目录。"""

from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
DATA = CODE / "data" if (CODE / "data" / "data_raw").is_dir() else CODE.parent / "data"
RESULTS = CODE / "results"
