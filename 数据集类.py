# -*- coding: utf-8 -*-
"""交通标识数据集类：读取标签 JSON + 图片，返回 (Tensor, 类别编号)。"""
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from 配置 import IMG_SIZE, TEXT2ID_JSON


class TrafficSignDataset(Dataset):
    def __init__(self, json_file, transform=None):
        self.json_file = Path(json_file)
        data = json.loads(self.json_file.read_text(encoding="utf-8"))
        # 按数字下标排序，保证第 i 条就是第 i 条
        self.samples = [data[k] for k in sorted(data, key=lambda x: int(x))]
        self.text2id = json.loads(Path(TEXT2ID_JSON).read_text(encoding="utf-8"))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image = Image.open(sample["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = sample["label"]
        if label not in self.text2id:
            raise KeyError(f"标签「{label}」不在 文本转数字.json 中，请重新运行 文数互转.py")
        return image, self.text2id[label]


def build_transform(train: bool = False):
    """训练集做轻度增广；验证/测试集只做缩放和归一化。

    交通标识左右并不对称（如禁止左转/右转），所以不做水平翻转。
    """
    if train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


if __name__ == "__main__":
    from 配置 import TRAIN_JSON

    ds = TrafficSignDataset(TRAIN_JSON, build_transform(train=True))
    print("样本数:", len(ds))
    if len(ds):
        image, label = ds[0]
        print("图片张量:", tuple(image.shape), "取值范围:", float(image.min()), float(image.max()))
        print("类别编号:", label, "路径:", ds.samples[0]["path"])
