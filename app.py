# -*- coding: utf-8 -*-
"""交通标志识别系统 —— Flask 后端。

启动方式：
    python app.py
或双击 启动.bat（自动选解释器、开浏览器）。
"""
import json
import os
import random
import threading
import webbrowser
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image

from 配置 import ID2TEXT_JSON, MODEL_PATH, TEST_JSON
from 数据集类 import build_transform
from 神经网络 import TrafficSignCNN

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 单张图片最大 8MB

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRANSFORM = build_transform(train=False)

MODEL = None
ID2TEXT = {}
LOAD_ERROR = ""


def load_model():
    global MODEL, ID2TEXT, LOAD_ERROR
    if not MODEL_PATH.exists():
        LOAD_ERROR = "未找到 module.pt，请先运行 模型训练.py"
        print("[警告]", LOAD_ERROR)
        return
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model = TrafficSignCNN(ckpt["num_classes"]).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    MODEL = model
    ID2TEXT = json.loads(ID2TEXT_JSON.read_text(encoding="utf-8"))
    print(f"[就绪] 模型已加载，类别数 {len(ID2TEXT)}，设备 {DEVICE}")


@app.route("/")
def index():
    return render_template("index.html", num_classes=len(ID2TEXT), ready=MODEL is not None,
                           error=LOAD_ERROR)


@app.route("/api/health")
def health():
    return jsonify({"ok": True, "device": str(DEVICE), "classes": len(ID2TEXT),
                    "model_loaded": MODEL is not None})


@app.post("/predict")
def predict():
    if MODEL is None:
        return jsonify({"ok": False, "error": LOAD_ERROR or "模型未加载"}), 503

    file = request.files.get("file")
    if file is None or file.filename == "":
        return jsonify({"ok": False, "error": "没有收到图片文件"}), 400

    try:
        image = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"ok": False, "error": "图片无法识别，请换一张 jpg/png 图片"}), 400

    x = TRANSFORM(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(MODEL(x), dim=1)[0]

    k = min(3, probs.numel())
    top = torch.topk(probs, k=k)
    items = []
    for p, idx in zip(top.values.tolist(), top.indices.tolist()):
        items.append({
            "label": ID2TEXT.get(str(idx), str(idx)),
            "prob": round(float(p), 6),
        })
    return jsonify({"ok": True, "top": items, "width": image.width, "height": image.height})


@app.get("/sample")
def sample():
    """返回一张测试集图片，供页面“试试示例”按钮使用。"""
    if not TEST_JSON.exists():
        return jsonify({"ok": False, "error": "没有测试集"}), 404
    data = json.loads(TEST_JSON.read_text(encoding="utf-8"))
    item = random.choice(list(data.values()))
    return send_file(item["path"], mimetype="image/jpeg")


def open_browser():
    webbrowser.open("http://127.0.0.1:5000")


if __name__ == "__main__":
    load_model()
    if os.getenv("AUTO_OPEN") == "1":
        threading.Timer(1.2, open_browser).start()
    print("=" * 52)
    print("  交通标志识别系统  http://127.0.0.1:5000")
    print("=" * 52)
    app.run(host="127.0.0.1", port=5000, debug=False)
