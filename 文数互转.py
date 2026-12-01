# -*- coding: utf-8 -*-
"""生成「文本 -> 数字」和「数字 -> 文本」两个映射表。

类别名取自 训练集标签.json 中出现的 label（按名称排序后编号），
保证训练、测试、预测三处的编号完全一致。
"""
import json

from 配置 import ID2TEXT_JSON, TEST_JSON, TEXT2ID_JSON, TRAIN_JSON


def load_labels(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    train = load_labels(TRAIN_JSON)
    test = load_labels(TEST_JSON)
    names = {v["label"] for v in train.values()} | {v["label"] for v in test.values()}

    if not names:
        print("没有读到标签，请先运行 标签文件制作.py")
        return

    classes = sorted(names)
    text2id = {name: i for i, name in enumerate(classes)}
    id2text = {str(i): name for name, i in text2id.items()}

    TEXT2ID_JSON.write_text(json.dumps(text2id, ensure_ascii=False, indent=2), encoding="utf-8")
    ID2TEXT_JSON.write_text(json.dumps(id2text, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"共 {len(classes)} 个类别：")
    for name, i in text2id.items():
        print(f"  {i:>2}  {name}")


if __name__ == "__main__":
    main()
