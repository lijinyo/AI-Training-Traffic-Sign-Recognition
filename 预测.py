# -*- coding: utf-8 -*-
"""对单张图片做预测。

用法：
    python 预测.py 图片路径
不给路径时，自动取测试集里的第一张图做演示。
"""
import json
import sys
from pathlib import Path

import torch
from PIL import Image

from 配置 import ID2TEXT_JSON, MODEL_PATH, TEST_JSON
from 数据集类 import build_transform
from 神经网络 import TrafficSignCNN


def load_model(device):
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model = TrafficSignCNN(ckpt["num_classes"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def main():
    if not MODEL_PATH.exists():
        print("找不到 module.pt，请先运行 模型训练.py")
        return

    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
    else:
        data = json.loads(TEST_JSON.read_text(encoding="utf-8"))
        image_path = Path(data[sorted(data, key=lambda x: int(x))[0]]["path"])
        print(f"未指定图片，使用测试集样例：{image_path}")

    if not image_path.exists():
        print(f"图片不存在：{image_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    id2text = json.loads(ID2TEXT_JSON.read_text(encoding="utf-8"))

    image = Image.open(image_path).convert("RGB")
    x = build_transform(train=False)(image).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]

    top = torch.topk(probs, k=min(3, probs.numel()))
    print(f"\n图片：{image_path.name}")
    for rank, (p, idx) in enumerate(zip(top.values.tolist(), top.indices.tolist()), start=1):
        print(f"  Top{rank}: {id2text.get(str(idx), idx):<20} 置信度 {p * 100:.2f}%")


if __name__ == "__main__":
    main()
