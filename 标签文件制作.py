# -*- coding: utf-8 -*-
"""扫描训练集 / 测试集目录，生成标签 JSON。

目录约定：
    data/train/<类别名>/xxx.jpg
    data/test/<类别名>/xxx.jpg

输出格式（与课程示例一致）：
    {"0": {"path": "...", "label": "限速50"}, "1": {...}}
"""
import json
import os
from pathlib import Path

from 配置 import TEST_DIR, TEST_JSON, TRAIN_DIR, TRAIN_JSON

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm"}


def build_labels(split_dir: Path, out_json: Path) -> int:
    if not split_dir.exists():
        print(f"[跳过] 目录不存在：{split_dir}")
        return 0

    labels = {}
    index = 0
    with os.scandir(split_dir) as classes:
        for class_dir in sorted(classes, key=lambda e: e.name):
            if not class_dir.is_dir():
                continue
            with os.scandir(class_dir.path) as files:
                for f in sorted(files, key=lambda e: e.name):
                    if f.is_file() and Path(f.name).suffix.lower() in IMG_EXTS:
                        labels[str(index)] = {"path": f.path, "label": class_dir.name}
                        index += 1

    out_json.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{split_dir.name}: {len(labels)} 张 -> {out_json.name}")
    return len(labels)


def main():
    n_train = build_labels(TRAIN_DIR, TRAIN_JSON)
    n_test = build_labels(TEST_DIR, TEST_JSON)
    if n_train == 0:
        print("\n提示：请先把数据集放到 data/train 和 data/test 下（每个类别一个文件夹）。")


if __name__ == "__main__":
    main()
