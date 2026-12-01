# 交通标志识别系统

基于 PyTorch 的交通标志分类 + Flask 网页端演示：上传（或拖拽）一张交通标志图片，网页返回最可能的类别与 Top-3 置信度。

## 数据集来源
https://cg.cs.tsinghua.edu.cn/traffic-sign/
## 功能

- 8 类交通标志识别（限速 40/60、禁止通行、停车让行、注意行人、注意信号灯、直行、右转）
- 网页支持拖拽上传、点击选择、粘贴图片、实时预览
- 展示 Top-3 概率进度条，响应式布局
- 后端一键启动（`启动.bat` 自动选解释器、开浏览器）
- 训练脚本可替换为 GTSRB / GTSDB 真实数据集

## 目录

```
交通标志识别系统/
├─ 启动.bat            # 一键启动（自动选 Python、打开浏览器）
├─ app.py              # Flask 后端
├─ templates/index.html
├─ static/style.css    # 页面样式
├─ static/main.js      # 拖拽 / 上传 / 渲染
├─ 生成示例数据.py      # 生成 8 类示例数据（演示用）
├─ 标签文件制作.py / 文数互转.py
├─ 数据集类.py / 神经网络.py
├─ 模型训练.py / 模型测试.py / 预测.py
├─ 准备GTSRB.py / 准备GTSDB.py   # 换真实数据集时用
├─ module.pt           # 训练好的模型
├─ 训练记录.json / 训练曲线.png / 系统架构.png
└─ data/train|test/<类别>/*.jpg
```
## 模块包下载，先安装依赖

```bash
pip install -r requirements.txt
## 一键启动

双击 **启动.bat**。脚本会：

1. 优先使用项目内 `.venv`，其次使用 `D:\pycharm\.venv`；
2. 都没有时自动创建 `.venv` 并安装 `requirements.txt`；
3. 启动 Flask 并自动打开 <http://127.0.0.1:5000>。

## 手动启动

```bash
python app.py
# 浏览器访问 http://127.0.0.1:5000
```

## 重新训练

```bash
python 生成示例数据.py     # 已有 data/ 可跳过
python 标签文件制作.py
python 文数互转.py
python 模型训练.py         # 生成 module.pt
python 模型测试.py
```

换真实数据：把 GTSRB / GTSDB 解压后运行 `准备GTSRB.py` 或 `准备GTSDB.py`，再执行上面后三步。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 识别页面 |
| POST | `/predict` | 表单字段 `file`，返回 Top-3 JSON |
| GET | `/sample` | 返回一张测试集示例图片 |
| GET | `/api/health` | 健康检查（设备、类别数） |

```bash
curl -F "file=@data/test/限速40/0000.jpg" http://127.0.0.1:5000/predict
```

## 说明

仓库内 `data/` 为程序生成的示例数据（每类 120 张训练、30 张测试），用于演示完整流程；正式使用请替换为真实交通标志数据集并重新训练，模型文件会随数据自动更新类别数。
