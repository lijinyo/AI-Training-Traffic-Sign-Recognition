# -*- coding: utf-8 -*-
"""训练交通标识分类模型，最优结果保存为 module.pt。

运行前请依次执行：
    标签文件制作.py
    文数互转.py
"""
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from 配置 import (BATCH_SIZE, EPOCHS, LR, MODEL_PATH, NUM_WORKERS, SEED,
                 TEST_JSON, TEXT2ID_JSON, TRAIN_JSON)
from 数据集类 import TrafficSignDataset, build_transform
from 神经网络 import TrafficSignCNN


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            pred = model(images).argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.numel()
    return correct / total if total else 0.0


def main():
    torch.manual_seed(SEED)

    if not TRAIN_JSON.exists() or not TEXT2ID_JSON.exists():
        print("缺少 训练集标签.json 或 文本转数字.json，请先运行 标签文件制作.py 和 文数互转.py")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text2id = json.loads(TEXT2ID_JSON.read_text(encoding="utf-8"))
    num_classes = len(text2id)

    train_set = TrafficSignDataset(TRAIN_JSON, build_transform(train=True))
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))

    test_loader = None
    if TEST_JSON.exists():
        test_set = TrafficSignDataset(TEST_JSON, build_transform(train=False))
        test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False,
                                 num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))

    model = TrafficSignCNN(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(EPOCHS, 1))

    print(f"设备: {device} | 类别数: {num_classes} | 训练样本: {len(train_set)}"
          + (f" | 测试样本: {len(test_set)}" if test_loader else ""))

    best_acc = 0.0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        start = time.time()

        for step, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss={loss.item():.4f}")

        scheduler.step()
        avg_loss = running_loss / max(seen, 1)
        acc = evaluate(model, test_loader, device) if test_loader else 0.0
        print(f"Epoch {epoch:02d}/{EPOCHS} loss={avg_loss:.4f} "
              f"test_acc={acc * 100:.2f}% 用时 {time.time() - start:.1f}s")
        history.append({"epoch": epoch, "loss": avg_loss, "acc": acc})

        if test_loader and acc > best_acc:
            best_acc = acc
            torch.save({
                "model": model.state_dict(),
                "num_classes": num_classes,
                "classes": list(text2id.keys()),
            }, MODEL_PATH)
            print(f"  ↑ 新的最佳模型已保存 -> {MODEL_PATH.name}")

    if not test_loader:
        torch.save({"model": model.state_dict(), "num_classes": num_classes,
                    "classes": list(text2id.keys())}, MODEL_PATH)
        print(f"已保存 -> {MODEL_PATH.name}")

    print(f"训练结束，最佳测试准确率: {best_acc * 100:.2f}%")

    (MODEL_PATH.parent / "训练记录.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
