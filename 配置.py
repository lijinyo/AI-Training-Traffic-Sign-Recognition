# -*- coding: utf-8 -*-
"""全局配置：路径、类别、训练超参数。

所有脚本都从这里读取路径，改目录只改这一处。
"""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent

# 数据目录：data/train/<类别名>/*.jpg、data/test/<类别名>/*.jpg
DATA_DIR = BASE / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

# 生成的文件
TRAIN_JSON = BASE / "训练集标签.json"
TEST_JSON = BASE / "测试集标签.json"
TEXT2ID_JSON = BASE / "文本转数字.json"
ID2TEXT_JSON = BASE / "数字转文本.json"
MODEL_PATH = BASE / "module.pt"

# 训练超参数（可用环境变量临时覆盖，方便快速试跑）
IMG_SIZE = 64
BATCH_SIZE = int(os.getenv("TRAFFIC_BATCH", "64"))
EPOCHS = int(os.getenv("TRAFFIC_EPOCHS", "15"))
LR = float(os.getenv("TRAFFIC_LR", "0.001"))
NUM_WORKERS = 0          # Windows 下建议 0，避免多进程报错
SEED = 42
