# -*- coding: utf-8 -*-
"""在测试集上评估 module.pt，并输出每个类别的准确率。"""
import json
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from 配置 import BATCH_SIZE, ID2TEXT_JSON, MODEL_PATH, NUM_WORKERS, TEST_JSON
from 数据集类 import TrafficSignDataset, build_transform
from 神经网络 import TrafficSignCNN


def main():
    if not MODEL_PATH.exists():
        print("找不到 module.pt，请先运行 模型训练.py")
        return
    if not TEST_JSON.exists():
        print("找不到 测试集标签.json，请先运行 标签文件制作.py")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)

    id2text = json.loads(ID2TEXT_JSON.read_text(encoding="utf-8"))
    model = TrafficSignCNN(ckpt["num_classes"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    test_set = TrafficSignDataset(TEST_JSON, build_transform(train=False))
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    correct = total = 0
    per_class = defaultdict(lambda: [0, 0])   # label -> [正确, 总数]

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            pred = model(images).argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.numel()
            for t, p in zip(labels.tolist(), pred.tolist()):
                per_class[t][1] += 1
                if t == p:
                    per_class[t][0] += 1

    print(f"测试样本: {total} | 总体准确率: {correct / max(total, 1) * 100:.2f}%")

    rows = []
    for label_id, (ok, n) in per_class.items():
        name = id2text.get(str(label_id), str(label_id))
        rows.append((ok / n, n, name))
    rows.sort()

    print("\n准确率最低的 10 个类别：")
    for acc, n, name in rows[:10]:
        print(f"  {name:<20} {acc * 100:6.2f}%  ({n} 张)")


if __name__ == "__main__":
    main()
