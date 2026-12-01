# -*- coding: utf-8 -*-
"""交通标识分类网络：3 个卷积块 + 全局平均池化 + 全连接。

输入 3×64×64，输出 num_classes 维 logits。
AdaptiveAvgPool 让网络对输入尺寸不敏感，换 IMG_SIZE 也不用改结构。
"""
import torch.nn as nn


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class TrafficSignCNN(nn.Module):
    def __init__(self, num_classes: int = 43):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),      # 64 -> 32
            conv_block(32, 64),     # 32 -> 16
            conv_block(64, 128),    # 16 -> 8
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":
    import torch

    model = TrafficSignCNN(43)
    out = model(torch.randn(2, 3, 64, 64))
    print("输出形状:", tuple(out.shape))
    print("参数量:", sum(p.numel() for p in model.parameters()))
