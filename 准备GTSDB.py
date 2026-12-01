# -*- coding: utf-8 -*-
r"""把 GTSDB / IJCNN 2013 交通标识数据集转换成项目使用的目录结构。

GTSDB 是「整张路景图 + 标注文件 gt.txt」，一张图里可能有 0~n 个标志；
本脚本按 gt.txt 的边框把每个标志裁剪出来，保存为：

    data/train/<中文类别名>/<图片名>_<序号>.jpg
    data/test/<中文类别名>/<图片名>_<序号>.jpg

支持两种用法：

1) 只用 FullIJCNN2013（900 张，按比例自动切分训练/测试）：
       python 准备GTSDB.py "D:\datasets\FullIJCNN2013" --split 0.8

2) 用官方的 Train / Test 两个压缩包（推荐，划分固定）：
       python 准备GTSDB.py --train "D:\datasets\TrainIJCNN2013" --test "D:\datasets\TestIJCNN2013"

可选参数：
    --limit 100     每个类别最多取 100 张（调试用）

下载地址：https://benchmark.ini.rub.de/gtsdb_dataset.html
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

from 配置 import DATA_DIR, IMG_SIZE, SEED
from 准备GTSRB import GTSRB_CLASSES


def find_gt(root: Path) -> Path:
    """在解压目录里找到 gt.txt（不同压缩包层级可能不同）。"""
    candidates = sorted(root.rglob("gt.txt"))
    if not candidates:
        raise SystemExit(f"在 {root} 下没找到 gt.txt，请确认解压后的目录结构")
    return candidates[0]


def read_annotations(gt_path: Path):
    """读取 gt.txt，返回 (图片文件名, x1, y1, x2, y2, 类别号) 列表。

    GTSDB 的 gt.txt 用分号分隔：00000.ppm;123;45;200;150;1
    """
    rows = []
    for line in gt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split(";")
        if len(parts) < 6:
            continue
        name = parts[0].strip()
        try:
            x1, y1, x2, y2, cls = (int(float(v)) for v in parts[1:6])
        except ValueError:
            continue
        if 0 <= cls < len(GTSRB_CLASSES):
            rows.append((name, x1, y1, x2, y2, cls))
    return rows


def convert_rows(rows, images_dir: Path, split: str, limit: int | None):
    """按行裁剪并保存，返回每个类别的数量。"""
    counts = defaultdict(int)
    total = 0
    for name, x1, y1, x2, y2, cls in rows:
        name = Path(name).name
        cls_name = GTSRB_CLASSES[cls]
        if limit and counts[cls_name] >= limit:
            continue

        img_path = images_dir / name
        if not img_path.exists():
            alt = images_dir / (Path(name).stem + ".ppm")
            img_path = alt if alt.exists() else img_path
        if not img_path.exists():
            continue

        try:
            image = Image.open(img_path).convert("RGB").crop((x1, y1, x2, y2))
        except OSError:
            continue
        if image.width < 4 or image.height < 4:
            continue

        out_dir = DATA_DIR / split / cls_name
        out_dir.mkdir(parents=True, exist_ok=True)
        image.resize((IMG_SIZE, IMG_SIZE)).save(
            out_dir / f"{img_path.stem}_{counts[cls_name]:04d}.jpg", quality=95)
        counts[cls_name] += 1
        total += 1
    return counts, total


def convert_split_dir(root: Path, split: str, limit: int | None):
    gt = find_gt(root)
    rows = read_annotations(gt)
    counts, total = convert_rows(rows, gt.parent, split, limit)
    print(f"[{split}] 标注 {len(rows)} 个，实际保存 {total} 张，类别 {len(counts)} 个")
    return counts, total


def convert_full(root: Path, ratio: float, limit: int | None):
    gt = find_gt(root)
    rows = read_annotations(gt)
    if not rows:
        raise SystemExit("gt.txt 里没有解析到标注")

    images = sorted({Path(r[0]).name for r in rows})
    rng = random.Random(SEED)
    rng.shuffle(images)
    n_train = int(len(images) * ratio)
    train_names = set(images[:n_train])

    train_rows = [r for r in rows if Path(r[0]).name in train_names]
    test_rows = [r for r in rows if Path(r[0]).name not in train_names]

    c1, t1 = convert_rows(train_rows, gt.parent, "train", limit)
    c2, t2 = convert_rows(test_rows, gt.parent, "test", limit)
    print(f"[full] 训练图 {len(train_names)} 张 -> 裁剪 {t1} 个；测试图 {len(images) - len(train_names)} 张 -> 裁剪 {t2} 个")
    print(f"       训练类别 {len(c1)} 个，测试类别 {len(c2)} 个")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", help="FullIJCNN2013 解压目录")
    parser.add_argument("--train", help="TrainIJCNN2013 解压目录")
    parser.add_argument("--test", help="TestIJCNN2013 解压目录")
    parser.add_argument("--split", type=float, default=0.8, help="只用 Full 时训练集比例（默认 0.8）")
    parser.add_argument("--limit", type=int, default=None, help="每个类别最多取多少张")
    args = parser.parse_args()

    if args.train and args.test:
        convert_split_dir(Path(args.train).expanduser().resolve(), "train", args.limit)
        convert_split_dir(Path(args.test).expanduser().resolve(), "test", args.limit)
    elif args.root:
        convert_full(Path(args.root).expanduser().resolve(), args.split, args.limit)
    else:
        parser.error("请提供 root（FullIJCNN2013）或同时提供 --train 和 --test")

    print("\n完成。接下来运行：标签文件制作.py -> 文数互转.py -> 模型训练.py")


if __name__ == "__main__":
    main()


