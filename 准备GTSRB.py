# -*- coding: utf-8 -*-
"""把 GTSRB 原始数据集（ppm + CSV）转换成项目使用的目录结构：

    data/train/<中文类别名>/*.jpg
    data/test/<中文类别名>/*.jpg

用法：
    python 准备GTSRB.py GTSRB目录 [--limit 每类最多张数]

GTSRB 下载：https://benchmark.ini.rub.de/gtsrb_dataset.html
解压后目录应包含 Final_Training/Images 和 Final_Test/Images。
"""
import argparse
import csv
from pathlib import Path

from PIL import Image

from 配置 import DATA_DIR, IMG_SIZE

# GTSRB 43 个类别（中文名用于文件夹和显示）
GTSRB_CLASSES = [
    "限速20", "限速30", "限速50", "限速60", "限速70", "限速80", "解除限速80",
    "限速100", "限速120", "禁止超车", "禁止3.5吨以上车辆超车", "前方路口优先通行",
    "优先通行道路", "让行", "停车让行", "禁止一切车辆通行", "禁止3.5吨以上车辆通行",
    "禁止驶入", "注意危险", "注意左侧急弯", "注意右侧急弯", "连续弯路", "路面不平",
    "路面湿滑", "右侧变窄", "施工路段", "注意信号灯", "注意行人", "注意儿童",
    "注意非机动车", "注意冰雪", "注意野生动物", "解除限速与超车限制", "前方右转",
    "前方左转", "只准直行", "直行或右转", "直行或左转", "靠右行驶", "靠左行驶",
    "环岛行驶", "解除禁止超车", "解除3.5吨以上车辆超车禁令",
]


def save_cropped(src: Path, box, dst: Path, name: str):
    image = Image.open(src).convert("RGB")
    if box is not None and all(v is not None for v in box):
        image = image.crop(box)
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image.save(dst / f"{name}.jpg", quality=95)


def convert_train(src_root: Path, dst_root: Path, limit: int | None):
    images_dir = src_root / "Final_Training" / "Images"
    if not images_dir.exists():
        raise SystemExit(f"找不到 {images_dir}")

    total = 0
    for class_id, name in enumerate(GTSRB_CLASSES):
        class_dir = images_dir / f"{class_id:05d}"
        gt_csv = class_dir / f"GT-{class_id:05d}.csv"

        if not gt_csv.exists():
            print(f"[跳过] 缺少 {gt_csv.name}")
            continue

        out_dir = dst_root / "train" / name
        out_dir.mkdir(parents=True, exist_ok=True)

        with gt_csv.open(newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f)):
                if limit and i >= limit:
                    break
                box = (int(row["Roi.X1"]), int(row["Roi.Y1"]),
                       int(row["Roi.X2"]), int(row["Roi.Y2"]))
                save_cropped(class_dir / row["Filename"], box, out_dir,
                             Path(row["Filename"]).stem)
                total += 1
        print(f"训练集 {name}: {min(limit, i + 1) if limit else i + 1} 张")
    return total


def convert_test(src_root: Path, dst_root: Path, limit: int | None):
    images_dir = src_root / "Final_Test" / "Images"
    gt_csv = src_root / "Final_Test" / "GT-final_test.csv"
    if not images_dir.exists() or not gt_csv.exists():
        print("未找到测试集，跳过")
        return 0

    total = 0
    with gt_csv.open(newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if limit and i >= limit:
                break
            class_id = int(row["ClassId"])
            name = GTSRB_CLASSES[class_id]
            out_dir = dst_root / "test" / name
            out_dir.mkdir(parents=True, exist_ok=True)
            box = (int(row["Roi.X1"]), int(row["Roi.Y1"]),
                   int(row["Roi.X2"]), int(row["Roi.Y2"]))
            save_cropped(images_dir / row["Filename"], box, out_dir,
                         Path(row["Filename"]).stem)
            total += 1
    print(f"测试集共转换 {total} 张")
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src", help="GTSRB 解压目录")
    parser.add_argument("--limit", type=int, default=None, help="每个类别最多取多少张（调试用）")
    args = parser.parse_args()

    src_root = Path(args.src).expanduser().resolve()
    dst_root = DATA_DIR
    print(f"源目录: {src_root}\n输出目录: {dst_root}\n")

    n_train = convert_train(src_root, dst_root, args.limit)
    n_test = convert_test(src_root, dst_root, args.limit)
    print(f"\n完成：训练 {n_train} 张，测试 {n_test} 张")
    print("接下来运行：标签文件制作.py -> 文数互转.py -> 模型训练.py")


if __name__ == "__main__":
    main()
